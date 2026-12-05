// Copyright (c) CrowdTrainer LLC. All rights reserved.
// The fused SwiGLU mixture-of-experts layer (MixtureOfExperts.SwiGluExperts), written once in WinogradF23KernelTemplate's
// body conventions and emitted as OpenCL C, HIP/CUDA C++, Vulkan GLSL and Metal Shading Language. WGSL keeps its own
// restatement (WebGpu/WebGpuMoeKernels.cs).
using System.Collections.Generic;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// The kernels of the fused mixture-of-experts layer. Every index rides in a float buffer (exact below 2^24); a slot is
/// <c>token * topK + j</c>, the j-th expert a token picked; rows of the expert-sorted layout are positions
/// <c>0 .. N*topK-1</c>, grouped by expert through <c>ends</c> (inclusive prefix counts, written by <see cref="Sort"/>).
/// <list type="bullet">
/// <item><see cref="Route"/> (a thread per token): top-k of <c>scores + bias</c>, gates = the picked scores over their sum.</item>
/// <item><see cref="Sort"/> (a group per expert): a stable counting sort of the slots by expert, every expert's offsets
/// and its per-sequence load; deterministic, no atomics.</item>
/// <item><see cref="Up"/>: <c>h13[r] = x[token(r)] [w1 | w3][expert(r)]</c>, the input rows read through the sort (no
/// gathered copy of x).</item>
/// <item><see cref="Down"/>: <c>o[r] = (silu(h1) * h3)[r] w2[expert(r)]</c>, the activation formed as the operand
/// loads (never stored).</item>
/// <item><see cref="Combine"/> (a thread per output): <c>y[t] = sum_j gate[t, j] o[pos(t, j)]</c> in slot order:
/// deterministic, no scatter-add.</item>
/// <item><see cref="DScores"/>, <see cref="DAct"/>, <see cref="DX"/>, <see cref="WUp"/>, <see cref="WDown"/>: the
/// backward (the gate gradient and the scores' gradient through the gate normalization; the SwiGLU derivative in the
/// down-projection's input-gradient epilogue; the input gradient, then <see cref="Combine"/> without gates; the weight
/// gradients reading their operands through the sort).</item>
/// </list>
/// The GEMM kernels own a 64 x 64 output tile per 256-thread group (4 x 4 values per thread, operands staged 16 deep);
/// a row tile that straddles experts runs once per expert it meets, each thread accumulating only its own expert's rows.
/// </summary>
internal static class MoeKernelTemplate
{
    internal const int GroupSize = 256;
    internal const int Tile = 64;

    /// <summary>The largest top-k the route and score-gradient kernels hold in registers.</summary>
    internal const int MaxTopK = 16;

    internal const string Route = "moe_route";
    internal const string Sort = "moe_sort";
    internal const string Up = "moe_up";
    internal const string Down = "moe_down";
    internal const string Combine = "moe_combine";
    internal const string DScores = "moe_dscores";
    internal const string DAct = "moe_dact";
    internal const string DX = "moe_dx";
    internal const string WUp = "moe_wup";
    internal const string WDown = "moe_wdown";

    /// <summary>The suffix of a GEMM kernel's tensor-core variant (<see cref="TensorCoreKernels"/>).</summary>
    internal const string TensorCoreSuffix = "_tc";

    /// <summary>
    /// The suffix of a forward GEMM's variant whose expert weights are bf16 (<see cref="TensorCoreKernels"/>): two values
    /// per 32-bit word, the lower-addressed in the low half, widened as the operand loads, so no fp32 copy of the weights
    /// is made.
    /// </summary>
    internal const string Bf16WeightSuffix = "_bf16w";

    // Element e of a bf16 array packed two per 32-bit word, as fp32 (exact). UBITS/UFLOAT are the template's dialect-neutral
    // unsigned bit casts (WinogradF23KernelTemplate.Spell).
    private static string Bf16At(string buffer, string index) =>
        "UFLOAT(((UBITS(" + buffer + "[(" + index + ") >> 1]) >> (((" + index + ") & 1) * 16)) & 0xFFFFu) << 16)";

    /// <summary>Shared floats of a tensor-core GEMM group: A 64 x (16 + 4) and B 16 x (64 + 8).</summary>
    // One staged slice of the tensor-core GEMM: A 64 x 16 (rows padded to 20) and B 16 x 64 (rows padded to 72).
    private const int TensorCoreStageFloats = 64 * 20 + 16 * 72;


    // GEMM over expert-grouped rows: rows [0, M), columns [0, N), reduction [0, Kd). loadA(arow, acol), loadB(brow, bcol)
    // (b's expert is g) and store(row, col, v) are expressions/statements in the body conventions; transposedB stages b
    // so that consecutive threads read consecutive reduction indices (b stored [.., n, k]).
    private static string GroupedRowsBody(string loadA, string loadB, string store, bool transposedB, bool prefetch) => @"
    int tid = lid;
    int t = grp + tileBase;
    int rt = t / tilesN;
    int ct = t - rt * tilesN;
    int row0 = rt * 64, col0 = ct * 64;
    int rowHi = row0 + 64 < M ? row0 + 64 : M;
    int tr = tid / 16, tc = tid - (tid / 16) * 16;
    float acc[16];
    for (int i = 0; i < 16; i++) acc[i] = 0.0f;
    int lo = 0, hi = G;
    while (lo < hi)
    {
        int mid = (lo + hi) / 2;
        if (TOINT(ends[mid]) > row0) hi = mid; else lo = mid + 1;
    }
    int g = lo;
    while (g < G)
    {
        int gs = g == 0 ? 0 : TOINT(ends[g - 1]);
        if (gs >= rowHi) break;
        int ge = TOINT(ends[g]);
        int r0 = gs > row0 ? gs : row0;
        int r1 = ge < rowHi ? ge : rowHi;
        if (r1 > r0)
        {
" + (prefetch ? @"
            // Register-prefetched double buffering (one barrier per slice); same operands and k order as single buffering.
            float va[4], vb[4];
            {
                int k0 = 0;
                for (int q = 0; q < 4; q++)
                {
                    int idx = tid + q * 256;
                    int ar = idx / 16;
                    int ak = idx - ar * 16;
                    int arow = row0 + ar, acol = k0 + ak;
                    va[q] = (arow >= r0 && arow < r1 && acol < Kd) ? (" + loadA + @") : 0.0f;
                    int bc = 0, bk = 0;
                    " + (transposedB ? "bc = idx / 16; bk = idx - bc * 16;" : "bk = idx / 64; bc = idx - bk * 64;") + @"
                    int bcol = col0 + bc, brow = k0 + bk;
                    vb[q] = (bcol < N && brow < Kd) ? (" + loadB + @") : 0.0f;
                }
                for (int q = 0; q < 4; q++)
                {
                    int idx = tid + q * 256;
                    int bc = 0, bk = 0;
                    " + (transposedB ? "bc = idx / 16; bk = idx - bc * 16;" : "bk = idx / 64; bc = idx - bk * 64;") + @"
                    sm[0 + idx] = va[q];
                    sm[0 + 1024 + bk * 64 + bc] = vb[q];
                }
            }
            BARRIER();
            int sb = 0;
            for (int k0 = 0; k0 < Kd; k0 += 16)
            {
                bool more = k0 + 16 < Kd;
                if (more)
                {
                    for (int q = 0; q < 4; q++)
                    {
                        int idx = tid + q * 256;
                        int ar = idx / 16;
                        int ak = idx - ar * 16;
                        int arow = row0 + ar, acol = (k0 + 16) + ak;
                        va[q] = (arow >= r0 && arow < r1 && acol < Kd) ? (" + loadA + @") : 0.0f;
                        int bc = 0, bk = 0;
                        " + (transposedB ? "bc = idx / 16; bk = idx - bc * 16;" : "bk = idx / 64; bc = idx - bk * 64;") + @"
                        int bcol = col0 + bc, brow = (k0 + 16) + bk;
                        vb[q] = (bcol < N && brow < Kd) ? (" + loadB + @") : 0.0f;
                    }
                }
                for (int kk = 0; kk < 16; kk++)
                {
                    for (int i = 0; i < 4; i++)
                    {
                        int orow = row0 + tr * 4 + i;
                        if (orow < r0 || orow >= r1) continue;
                        float av = sm[sb + (tr * 4 + i) * 16 + kk];
                        for (int j = 0; j < 4; j++)
                            acc[i * 4 + j] = FMA(av, sm[sb + 1024 + kk * 64 + tc * 4 + j], acc[i * 4 + j]);
                    }
                }
                if (more)
                {
                    for (int q = 0; q < 4; q++)
                    {
                        int idx = tid + q * 256;
                        int bc = 0, bk = 0;
                        " + (transposedB ? "bc = idx / 16; bk = idx - bc * 16;" : "bk = idx / 64; bc = idx - bk * 64;") + @"
                        sm[(2048 - sb) + idx] = va[q];
                        sm[(2048 - sb) + 1024 + bk * 64 + bc] = vb[q];
                    }
                }
                BARRIER();
                sb = 2048 - sb;
            }
        }
" : @"
            for (int k0 = 0; k0 < Kd; k0 += 16)
            {
                for (int q = 0; q < 4; q++)
                {
                    int idx = tid + q * 256;
                    int ar = idx / 16;
                    int ak = idx - ar * 16;
                    int arow = row0 + ar, acol = k0 + ak;
                    sm[idx] = (arow >= r0 && arow < r1 && acol < Kd) ? (" + loadA + @") : 0.0f;
                    int bc = 0, bk = 0;
                    " + (transposedB ? "bc = idx / 16; bk = idx - bc * 16;" : "bk = idx / 64; bc = idx - bk * 64;") + @"
                    int bcol = col0 + bc, brow = k0 + bk;
                    sm[1024 + bk * 64 + bc] = (bcol < N && brow < Kd) ? (" + loadB + @") : 0.0f;
                }
                BARRIER();
                for (int kk = 0; kk < 16; kk++)
                {
                    for (int i = 0; i < 4; i++)
                    {
                        int orow = row0 + tr * 4 + i;
                        if (orow < r0 || orow >= r1) continue;
                        float av = sm[(tr * 4 + i) * 16 + kk];
                        for (int j = 0; j < 4; j++)
                            acc[i * 4 + j] = FMA(av, sm[1024 + kk * 64 + tc * 4 + j], acc[i * 4 + j]);
                    }
                }
                BARRIER();
            }
        }
") + @"
        g++;
    }
    for (int i = 0; i < 4; i++)
    {
        int row = row0 + tr * 4 + i;
        for (int j = 0; j < 4; j++)
        {
            int col = col0 + tc * 4 + j;
            if (row < M && col < N)
            {
                float v = acc[i * 4 + j];
                " + store + @"
            }
        }
    }
";

    // GroupedRowsBody's GEMM on the tensor cores (CUDA, compute capability 8.0+): the same 64 x 64 tile, operands staged
    // 16 deep and the same expert walk, but each of the 8 warps owns a 32 x 16 block of the tile as 2 x 2 m16n8k8 TF32
    // mma.sync products (fp32 accumulate). Rows of other experts are staged as zeros; each pass starts from a zero
    // accumulator and stores only its own expert's rows, so a non-finite weight of one expert (0 * Inf is NaN) never
    // reaches another expert's rows, as in GroupedRowsBody. Shared rows are padded (A by 4, B by 8) so the fragment reads hit 32 distinct banks.
    private static string GroupedRowsTensorCoreBody(string loadA, string loadB, string store, bool transposedB, bool prefetch) => @"
    int tid = lid;
    int t = grp + tileBase;
    int rt = t / tilesN;
    int ct = t - rt * tilesN;
    int row0 = rt * 64, col0 = ct * 64;
    int rowHi = row0 + 64 < M ? row0 + 64 : M;
    int warp = tid / 32, lane = tid - (tid / 32) * 32;
    int wr = warp / 4, wc = warp - (warp / 4) * 4;
    int fg = lane / 4, ft = lane - (lane / 4) * 4;
    float acc[16];
    int lo = 0, hi = G;
    while (lo < hi)
    {
        int mid = (lo + hi) / 2;
        if (TOINT(ends[mid]) > row0) hi = mid; else lo = mid + 1;
    }
    int g = lo;
    while (g < G)
    {
        int gs = g == 0 ? 0 : TOINT(ends[g - 1]);
        if (gs >= rowHi) break;
        int ge = TOINT(ends[g]);
        int r0 = gs > row0 ? gs : row0;
        int r1 = ge < rowHi ? ge : rowHi;
        if (r1 > r0)
        {
            for (int i = 0; i < 16; i++) acc[i] = 0.0f;
" + (prefetch ? @"
            // Register-prefetched double buffering: the next slice's global loads are in flight while the tensor cores
            // run on the current one, with one barrier per slice. Same operands and k order as single buffering.
            float pa[4], pb[4];
            {
                int k0 = 0;
                    for (int q = 0; q < 4; q++)
                    {
                        int idx = tid + q * 256;
                        int ar = idx / 16;
                        int ak = idx - ar * 16;
                        int arow = row0 + ar, acol = k0 + ak;
                        pa[q] = (arow >= r0 && arow < r1 && acol < Kd) ? (" + loadA + @") : 0.0f;
                        int bc = 0, bk = 0;
                        " + (transposedB ? "bc = idx / 16; bk = idx - bc * 16;" : "bk = idx / 64; bc = idx - bk * 64;") + @"
                        int bcol = col0 + bc, brow = k0 + bk;
                        pb[q] = (bcol < N && brow < Kd) ? (" + loadB + @") : 0.0f;
                    }
                    for (int q = 0; q < 4; q++)
                    {
                        int idx = tid + q * 256;
                        int ar = idx / 16;
                        int ak = idx - ar * 16;
                        int bc = 0, bk = 0;
                        " + (transposedB ? "bc = idx / 16; bk = idx - bc * 16;" : "bk = idx / 64; bc = idx - bk * 64;") + @"
                        sm[0 + ar * 20 + ak] = pa[q];
                        sm[0 + 1280 + bk * 72 + bc] = pb[q];
                    }
            }
            BARRIER();
            int sb = 0;
            for (int k0 = 0; k0 < Kd; k0 += 16)
            {
                bool more = k0 + 16 < Kd;
                if (more)
                {
                    for (int q = 0; q < 4; q++)
                    {
                        int idx = tid + q * 256;
                        int ar = idx / 16;
                        int ak = idx - ar * 16;
                        int arow = row0 + ar, acol = (k0 + 16) + ak;
                        pa[q] = (arow >= r0 && arow < r1 && acol < Kd) ? (" + loadA + @") : 0.0f;
                        int bc = 0, bk = 0;
                        " + (transposedB ? "bc = idx / 16; bk = idx - bc * 16;" : "bk = idx / 64; bc = idx - bk * 64;") + @"
                        int bcol = col0 + bc, brow = (k0 + 16) + bk;
                        pb[q] = (bcol < N && brow < Kd) ? (" + loadB + @") : 0.0f;
                    }
                }
                for (int ks = 0; ks < 16; ks += 8)
                {
                    for (int mi = 0; mi < 2; mi++)
                    {
                        int ra = (wr * 32 + mi * 16 + fg) * 20 + ks + ft;
                        unsigned int a0, a1, a2, a3;
                        asm(""cvt.rna.tf32.f32 %0, %1;"" : ""=r""(a0) : ""f""(sm[sb + ra]));
                        asm(""cvt.rna.tf32.f32 %0, %1;"" : ""=r""(a1) : ""f""(sm[sb + ra + 160]));
                        asm(""cvt.rna.tf32.f32 %0, %1;"" : ""=r""(a2) : ""f""(sm[sb + ra + 4]));
                        asm(""cvt.rna.tf32.f32 %0, %1;"" : ""=r""(a3) : ""f""(sm[sb + ra + 164]));
                        for (int ni = 0; ni < 2; ni++)
                        {
                            int rb = 1280 + (ks + ft) * 72 + wc * 16 + ni * 8 + fg;
                            unsigned int b0, b1;
                            asm(""cvt.rna.tf32.f32 %0, %1;"" : ""=r""(b0) : ""f""(sm[sb + rb]));
                            asm(""cvt.rna.tf32.f32 %0, %1;"" : ""=r""(b1) : ""f""(sm[sb + rb + 288]));
                            float* d = acc + (mi * 2 + ni) * 4;
                            asm volatile(""mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};""
                                : ""+f""(d[0]), ""+f""(d[1]), ""+f""(d[2]), ""+f""(d[3])
                                : ""r""(a0), ""r""(a1), ""r""(a2), ""r""(a3), ""r""(b0), ""r""(b1));
                        }
                    }
                }
                if (more)
                {
                    for (int q = 0; q < 4; q++)
                    {
                        int idx = tid + q * 256;
                        int ar = idx / 16;
                        int ak = idx - ar * 16;
                        int bc = 0, bk = 0;
                        " + (transposedB ? "bc = idx / 16; bk = idx - bc * 16;" : "bk = idx / 64; bc = idx - bk * 64;") + @"
                        sm[(" + TensorCoreStageFloats + @" - sb) + ar * 20 + ak] = pa[q];
                        sm[(" + TensorCoreStageFloats + @" - sb) + 1280 + bk * 72 + bc] = pb[q];
                    }
                }
                BARRIER();
                sb = " + TensorCoreStageFloats + @" - sb;
            }
" : @"
            for (int k0 = 0; k0 < Kd; k0 += 16)
            {
                for (int q = 0; q < 4; q++)
                {
                    int idx = tid + q * 256;
                    int ar = idx / 16;
                    int ak = idx - ar * 16;
                    int arow = row0 + ar, acol = k0 + ak;
                    sm[ar * 20 + ak] = (arow >= r0 && arow < r1 && acol < Kd) ? (" + loadA + @") : 0.0f;
                    int bc = 0, bk = 0;
                    " + (transposedB ? "bc = idx / 16; bk = idx - bc * 16;" : "bk = idx / 64; bc = idx - bk * 64;") + @"
                    int bcol = col0 + bc, brow = k0 + bk;
                    sm[1280 + bk * 72 + bc] = (bcol < N && brow < Kd) ? (" + loadB + @") : 0.0f;
                }
                BARRIER();
                for (int ks = 0; ks < 16; ks += 8)
                {
                    for (int mi = 0; mi < 2; mi++)
                    {
                        int ra = (wr * 32 + mi * 16 + fg) * 20 + ks + ft;
                        unsigned int a0, a1, a2, a3;
                        asm(""cvt.rna.tf32.f32 %0, %1;"" : ""=r""(a0) : ""f""(sm[ra]));
                        asm(""cvt.rna.tf32.f32 %0, %1;"" : ""=r""(a1) : ""f""(sm[ra + 160]));
                        asm(""cvt.rna.tf32.f32 %0, %1;"" : ""=r""(a2) : ""f""(sm[ra + 4]));
                        asm(""cvt.rna.tf32.f32 %0, %1;"" : ""=r""(a3) : ""f""(sm[ra + 164]));
                        for (int ni = 0; ni < 2; ni++)
                        {
                            int rb = 1280 + (ks + ft) * 72 + wc * 16 + ni * 8 + fg;
                            unsigned int b0, b1;
                            asm(""cvt.rna.tf32.f32 %0, %1;"" : ""=r""(b0) : ""f""(sm[rb]));
                            asm(""cvt.rna.tf32.f32 %0, %1;"" : ""=r""(b1) : ""f""(sm[rb + 288]));
                            float* d = acc + (mi * 2 + ni) * 4;
                            asm volatile(""mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};""
                                : ""+f""(d[0]), ""+f""(d[1]), ""+f""(d[2]), ""+f""(d[3])
                                : ""r""(a0), ""r""(a1), ""r""(a2), ""r""(a3), ""r""(b0), ""r""(b1));
                        }
                    }
                }
                BARRIER();
            }
") + @"
            // This expert's rows only: the mma ran over the whole tile, so the other rows hold 0 * this expert's
            // weights, which is NaN where a weight is not finite.
            for (int mi = 0; mi < 2; mi++)
            {
                for (int ni = 0; ni < 2; ni++)
                {
                    for (int e = 0; e < 4; e++)
                    {
                        int row = row0 + wr * 32 + mi * 16 + fg + (e >= 2 ? 8 : 0);
                        int col = col0 + wc * 16 + ni * 8 + ft * 2 + (e & 1);
                        if (row >= r0 && row < r1 && col < N)
                        {
                            float v = acc[(mi * 2 + ni) * 4 + e];
                            " + store + @"
                        }
                    }
                }
            }
        }
        g++;
    }
";

    /// <summary>The suffix of a bf16-weight forward GEMM's cp.async-staged tensor-core variant (<see cref="TensorCoreKernels"/>).</summary>
    internal const string AsyncStagedSuffix = "_tca";

    /// <summary>
    /// The suffix (after <see cref="AsyncStagedSuffix"/>) of the cp.async-staged forward GEMMs that pass the SwiGLU
    /// activation between them: the up-projection's tile holds matching columns of w1 and w3, so its epilogue writes
    /// <c>silu(h1) * h3</c> ([rows, F]) instead of h13 ([rows, 2F]), and the down-projection reads that activation as a
    /// plain operand. The activation is formed once per element, with the same expression the register-staged
    /// down-projection uses, so the output is bit-identical.
    /// </summary>
    internal const string SwiGluActSuffix = "_act";

    // Async-staged layout, per stage: A [64 x 20 floats], then B [16 x 36 words of packed bf16]; three stages. The up
    // epilogue reuses the stages as one 64 x 68 float tile of the accumulators.
    private const int AsyncStageFloats = 64 * 20 + 16 * 36;
    private const int AsyncSharedFloats = 3 * AsyncStageFloats;
    private const int EpilogueStride = 68;

    // One stage's copies (16 bytes each, zero-filled outside the expert's rows and past the columns): A row ar,
    // k0 + ak .. + 3 per thread; B row bk, packed words bw .. bw + 3 (8 bf16 columns) for the first 128 threads.
    // up: tile columns lb < 32 come from w1, the rest from w3, both at weight column c0 + (lb & 31).
    // down: A is the activation [rows, F], B is w2.
    private static string AsyncIssue(bool down, string stageOffset, string k0)
    {
        const int b = 64 * 20;
        string cp = "asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16, %2;\" :: \"r\"(";
        string a = down
            ? cp + "st + (unsigned int)(ar * 20 + ak) * 4u), \"l\"(h13 + abase + " + k0 + " + ak), \"r\"(aok ? 16 : 0));\n"
            : cp + "st + (unsigned int)(ar * 20 + ak) * 4u), \"l\"(xin + abase + " + k0 + " + ak), \"r\"(aok ? 16 : 0));\n";
        string be = down
            ? "long long be = ((long long)g * Kd + " + k0 + " + bk) * N + bcol;"
            : "long long be = ((long long)g * Kd + " + k0 + " + bk) * F + bcol;";
        string src = down ? "w2" : "(lb < 32 ? w1 : w3)";
        return @"
        {
            unsigned int st = smBase + (unsigned int)(" + stageOffset + @") * 4u;
            " + a + @"
            if (tid < 128)
            {
                " + be + @"
                const float* gb = " + src + @" + (bok ? (be >> 1) : 0);
                " + cp + "st + (unsigned int)(" + b + @" + bk * 36 + bw) * 4u), ""l""(gb), ""r""(bok ? 16 : 0));
            }
        }";
    }

    // The bf16-weight forward GEMMs of GroupedRowsTensorCoreBody with the operands staged by cp.async in a 3-stage
    // pipeline and the SwiGLU activation passed between them (SwiGluActSuffix). Every output element sees the same
    // mma.sync sequence on the same TF32 operands as GroupedRowsTensorCoreBody (the same expert passes, k ascending in
    // steps of 8, the same fragments and cvt.rna of A; B is packed bf16, exact in TF32, widened at the fragment read),
    // and the activation is the same fp32 expression of the same h1 and h3, so the results are bit-identical.
    // up: N = 2F (the grid's column tiles), each tile 32 activation columns; writes act[row * F + c] into h13.
    // down: reads act from h13 with row stride F.
    // Requires Kd % 16 == 0 and N % 8 == 0 (up: F % 32 == 0); AsyncStagingApplies checks it.
    private static string GroupedRowsAsyncBody(bool down)
    {
        const int stage = AsyncStageFloats, bOff = 64 * 20;
        return @"
    int tid = lid;
    int t = grp + tileBase;
    int rt = t / tilesN;
    int ct = t - rt * tilesN;
    int row0 = rt * 64, col0 = ct * 64;
    int rowHi = row0 + 64 < M ? row0 + 64 : M;
    int warp = tid / 32, lane = tid - (tid / 32) * 32;
    int wr = warp / 4, wc = warp - (warp / 4) * 4;
    int fg = lane / 4, ft = lane - (lane / 4) * 4;
    float acc[16];
    unsigned int smBase = (unsigned int)__cvta_generic_to_shared(sm);
    int ar = tid / 4, ak = (tid - (tid / 4) * 4) * 4;
    int bk = (tid & 127) / 8, bw = ((tid & 127) - ((tid & 127) / 8) * 8) * 4;
    int lb = bw * 2;" + (down ? @"
    int bcol = col0 + lb;
    int bok = bcol < N;" : @"
    int c0 = ct * 32;
    int bcol = c0 + (lb & 31);
    int bok = bcol < F;") + @"
    int nk = Kd / 16;
    int lo = 0, hi = G;
    while (lo < hi)
    {
        int mid = (lo + hi) / 2;
        if (TOINT(ends[mid]) > row0) hi = mid; else lo = mid + 1;
    }
    int g = lo;
    while (g < G)
    {
        int gs = g == 0 ? 0 : TOINT(ends[g - 1]);
        if (gs >= rowHi) break;
        int ge = TOINT(ends[g]);
        int r0 = gs > row0 ? gs : row0;
        int r1 = ge < rowHi ? ge : rowHi;
        if (r1 > r0)
        {
            for (int i = 0; i < 16; i++) acc[i] = 0.0f;
            int arow = row0 + ar;
            int aok = arow >= r0 && arow < r1;
            " + (down
                ? "long long abase = aok ? (long long)arow * F : 0;"
                : "long long abase = aok ? (long long)(TOINT(perm[arow]) / TOPK) * Kd : 0;") + @"
            for (int s = 0; s < 3; s++)
            {
                if (s < nk)" + AsyncIssue(down, "s * " + stage, "s * 16") + @"
                asm volatile(""cp.async.commit_group;"");
            }
            for (int kt = 0; kt < nk; kt++)
            {
                asm volatile(""cp.async.wait_group 2;"");
                BARRIER();
                int so = (kt - (kt / 3) * 3) * " + stage + @";
                for (int ks = 0; ks < 16; ks += 8)
                {
                    for (int mi = 0; mi < 2; mi++)
                    {
                        int ra = so + (wr * 32 + mi * 16 + fg) * 20 + ks + ft;
                        unsigned int a0, a1, a2, a3;
                        asm(""cvt.rna.tf32.f32 %0, %1;"" : ""=r""(a0) : ""f""(sm[ra]));
                        asm(""cvt.rna.tf32.f32 %0, %1;"" : ""=r""(a1) : ""f""(sm[ra + 160]));
                        asm(""cvt.rna.tf32.f32 %0, %1;"" : ""=r""(a2) : ""f""(sm[ra + 4]));
                        asm(""cvt.rna.tf32.f32 %0, %1;"" : ""=r""(a3) : ""f""(sm[ra + 164]));
                        for (int ni = 0; ni < 2; ni++)
                        {
                            int bc = wc * 16 + ni * 8 + fg;
                            int rb = so + " + bOff + @" + (ks + ft) * 36 + (bc >> 1);
                            int sh = (bc & 1) * 16;
                            unsigned int b0 = ((__float_as_uint(sm[rb]) >> sh) & 0xFFFFu) << 16;
                            unsigned int b1 = ((__float_as_uint(sm[rb + 144]) >> sh) & 0xFFFFu) << 16;
                            float* d = acc + (mi * 2 + ni) * 4;
                            asm volatile(""mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};""
                                : ""+f""(d[0]), ""+f""(d[1]), ""+f""(d[2]), ""+f""(d[3])
                                : ""r""(a0), ""r""(a1), ""r""(a2), ""r""(a3), ""r""(b0), ""r""(b1));
                        }
                    }
                }
                BARRIER();
                if (kt + 3 < nk)" + AsyncIssue(down, "so", "(kt + 3) * 16") + @"
                asm volatile(""cp.async.commit_group;"");
            }
            asm volatile(""cp.async.wait_group 0;"");" + (down ? @"
            // This expert's rows only (GroupedRowsTensorCoreBody).
            for (int mi = 0; mi < 2; mi++)
            {
                for (int ni = 0; ni < 2; ni++)
                {
                    for (int e = 0; e < 4; e++)
                    {
                        int row = row0 + wr * 32 + mi * 16 + fg + (e >= 2 ? 8 : 0);
                        int col = col0 + wc * 16 + ni * 8 + ft * 2 + (e & 1);
                        if (row >= r0 && row < r1 && col < N)
                            o[row * N + col] = acc[(mi * 2 + ni) * 4 + e];
                    }
                }
            }" : @"
            // The tile's h1 (columns 0..31) and h3 (32..63) through shared memory, then this expert's rows of
            // silu(h1) * h3 (the expression of the register-staged down-projection's operand).
            BARRIER();
            for (int mi = 0; mi < 2; mi++)
                for (int ni = 0; ni < 2; ni++)
                    for (int e = 0; e < 4; e++)
                        sm[(wr * 32 + mi * 16 + fg + (e >= 2 ? 8 : 0)) * " + EpilogueStride + @" + wc * 16 + ni * 8 + ft * 2 + (e & 1)]
                            = acc[(mi * 2 + ni) * 4 + e];
            BARRIER();
            for (int q = 0; q < 8; q++)
            {
                int idx = tid + q * 256;
                int er = idx / 32, ec = idx - (idx / 32) * 32;
                int row = row0 + er, col = c0 + ec;
                if (row >= r0 && row < r1 && col < F)
                {
                    float h = sm[er * " + EpilogueStride + @" + ec];
                    h13[row * F + col] = (h / (1.0f + EXP(-h))) * sm[er * " + EpilogueStride + @" + 32 + ec];
                }
            }
            BARRIER();") + @"
        }
        g++;
    }
";
    }

    /// <summary>
    /// Whether the bf16-weight forward GEMMs take their cp.async-staged variant on eligible shapes (default true; the
    /// register-staged kernel is the fallback). Internal A/B hook for tests and timing, bit-identical either way.
    /// </summary>
    internal static bool AsyncStagingEnabled { get; set; } = true;

    /// <summary>
    /// Whether a bf16-weight forward GEMM runs its cp.async-staged variant: <see cref="AsyncStagingEnabled"/> and a shape
    /// that keeps every 16-byte copy whole and aligned. The up and down variants pass the activation between them, so
    /// both must apply (<see cref="PortableMoe"/> checks the pair).
    /// </summary>
    internal static bool AsyncStagingApplies(bool up, int n, int kd, int f) =>
        AsyncStagingEnabled && kd % 16 == 0 && n % 8 == 0 && f % 32 == 0;

    // Per-expert weight gradient W[g][p][n] = sum over g's rows of A(row, p) C(row, n): P x Nn per expert, tiles of 64.
    private static string WeightGradBody(string loadA, string loadC, string store, bool prefetch) => @"
    int tid = lid;
    int t = grp + tileBase;
    int per = tilesP * tilesN;
    int g = t / per;
    int rem = t - g * per;
    int pt = rem / tilesN;
    int nt = rem - pt * tilesN;
    int p0 = pt * 64, n0 = nt * 64;
    int gs = g == 0 ? 0 : TOINT(ends[g - 1]);
    int ge = TOINT(ends[g]);
    int tr = tid / 16, tc = tid - (tid / 16) * 16;
    float acc[16];
    for (int i = 0; i < 16; i++) acc[i] = 0.0f;
" + (prefetch ? @"
    // Register-prefetched double buffering: the next 16 rows' global loads are in flight while this chunk's FMAs run,
    // with one barrier per chunk. Same operands and row order as single buffering, so the sums are unchanged.
    float va[4], vc[4];
    if (gs < ge)
    {
            for (int q = 0; q < 4; q++)
            {
                int idx = tid + q * 256;
                int rr = idx / 64;
                int cc = idx - rr * 64;
                int row = gs + rr;
                int pa = p0 + cc, nc = n0 + cc;
                va[q] = (row < ge && pa < P) ? (" + loadA + @") : 0.0f;
                vc[q] = (row < ge && nc < Nn) ? (" + loadC + @") : 0.0f;
            }
            for (int q = 0; q < 4; q++)
            {
                int idx = tid + q * 256;
                sm[0 + idx] = va[q];
                sm[0 + 1024 + idx] = vc[q];
            }
    }
    BARRIER();
    int sb = 0;
    for (int r0 = gs; r0 < ge; r0 += 16)
    {
        bool more = r0 + 16 < ge;
        if (more)
        {
            for (int q = 0; q < 4; q++)
            {
                int idx = tid + q * 256;
                int rr = idx / 64;
                int cc = idx - rr * 64;
                int row = (r0 + 16) + rr;
                int pa = p0 + cc, nc = n0 + cc;
                va[q] = (row < ge && pa < P) ? (" + loadA + @") : 0.0f;
                vc[q] = (row < ge && nc < Nn) ? (" + loadC + @") : 0.0f;
            }
        }
        for (int rr = 0; rr < 16; rr++)
        {
            for (int i = 0; i < 4; i++)
            {
                float av = sm[sb + rr * 64 + tr * 4 + i];
                for (int j = 0; j < 4; j++)
                    acc[i * 4 + j] = FMA(av, sm[sb + 1024 + rr * 64 + tc * 4 + j], acc[i * 4 + j]);
            }
        }
        if (more)
        {
            for (int q = 0; q < 4; q++)
            {
                int idx = tid + q * 256;
                sm[(2048 - sb) + idx] = va[q];
                sm[(2048 - sb) + 1024 + idx] = vc[q];
            }
        }
        BARRIER();
        sb = 2048 - sb;
    }
" : @"
    for (int r0 = gs; r0 < ge; r0 += 16)
    {
        for (int q = 0; q < 4; q++)
        {
            int idx = tid + q * 256;
            int rr = idx / 64;
            int cc = idx - rr * 64;
            int row = r0 + rr;
            int pa = p0 + cc, nc = n0 + cc;
            sm[idx] = (row < ge && pa < P) ? (" + loadA + @") : 0.0f;
            sm[1024 + idx] = (row < ge && nc < Nn) ? (" + loadC + @") : 0.0f;
        }
        BARRIER();
        for (int rr = 0; rr < 16; rr++)
        {
            for (int i = 0; i < 4; i++)
            {
                float av = sm[rr * 64 + tr * 4 + i];
                for (int j = 0; j < 4; j++)
                    acc[i * 4 + j] = FMA(av, sm[1024 + rr * 64 + tc * 4 + j], acc[i * 4 + j]);
            }
        }
        BARRIER();
    }
") + @"
    for (int i = 0; i < 4; i++)
    {
        int p = p0 + tr * 4 + i;
        for (int j = 0; j < 4; j++)
        {
            int n = n0 + tc * 4 + j;
            if (p < P && n < Nn)
            {
                float v = acc[i * 4 + j];
                " + store + @"
            }
        }
    }
";

    // The SwiGLU activation of row r, column c, from the stored pre-activations h13 = [h1 | h3] ([rows, 2F]).
    private const string Act = "(h13[arow * F2 + acol] / (1.0f + EXP(-h13[arow * F2 + acol]))) * h13[arow * F2 + F + acol]";

    private const string RouteBody = @"
    if (gid < N - baseOffset)
    {
        int t = baseOffset + gid;
        float bv[16];
        int bi[16];
        for (int j = 0; j < 16; j++) { bv[j] = -3.0e38f; bi[j] = 0; }
        for (int e = 0; e < G; e++)
        {
            float v = scores[t * G + e] + (biasMode != 0 ? bias[e] : 0.0f);
            if (v > bv[TOPK - 1])
            {
                int p = TOPK - 1;
                while (p > 0 && bv[p - 1] < v) { bv[p] = bv[p - 1]; bi[p] = bi[p - 1]; p--; }
                bv[p] = v;
                bi[p] = e;
            }
        }
        float s = 0.0f;
        for (int j = 0; j < TOPK; j++) s += scores[t * G + bi[j]];
        for (int j = 0; j < TOPK; j++)
        {
            ids[t * TOPK + j] = TOFLOAT(bi[j]);
            gates[t * TOPK + j] = scores[t * G + bi[j]] / s;
        }
        ssum[t] = s;
    }
";

    // One group per expert e: bounded slices over [slotStart, slotEnd) so no launch exceeds WDDM/GPU timeout budgets.
    // phase == 3 runs single-slice count + scatter + sequence loads (NK <= 65,536).
    // Multi-slice runs Pass 1 (phase == 0 initializes ends[e] = start_slice, phase == 1 accumulates start_slice, and
    // both compute overlapping per-sequence loads) followed by Pass 2 (phase == 2 scatters e's slots starting at ends[e]
    // and advances ends[e] to start + totalCount after the final slice).
    private const string SortBody = @"
    int e = grp + groupBase;
    int tid = lid;
    if (phase != 2)
    {
        float less = 0.0f, mine = 0.0f;
        for (int b0 = slotStart; b0 < slotEnd; b0 += 256)
        {
            int s = b0 + tid;
            if (s < slotEnd)
            {
                int v = TOINT(ids[s]);
                if (v < e) less += 1.0f;
                if (v == e) mine += 1.0f;
            }
        }
        sm[tid] = less;
        sm[256 + tid] = mine;
        BARRIER();
        for (int o = 128; o > 0; o = o / 2)
        {
            if (tid < o) { sm[tid] += sm[tid + o]; sm[256 + tid] += sm[256 + tid + o]; }
            BARRIER();
        }
        if (phase == 3)
        {
            float start = sm[0];
            float count = sm[256];
            BARRIER();
            if (tid == 0) ends[e] = start + count;
            float running = start;
            for (int b0 = slotStart; b0 < slotEnd; b0 += 256)
            {
                int s = b0 + tid;
                float flag = (s < slotEnd && TOINT(ids[s]) == e) ? 1.0f : 0.0f;
                sm[tid] = flag;
                BARRIER();
                for (int off = 1; off < 256; off = off * 2)
                {
                    float add = tid >= off ? sm[tid - off] : 0.0f;
                    BARRIER();
                    sm[tid] += add;
                    BARRIER();
                }
                if (flag != 0.0f)
                {
                    float p = running + sm[tid] - 1.0f;
                    perm[TOINT(p)] = TOFLOAT(s);
                    pos[s] = p;
                }
                running += sm[255];
                BARRIER();
            }
        }
        else
        {
            if (tid == 0) ends[e] = (phase == 0) ? sm[0] : (ends[e] + sm[0]);
            BARRIER();
        }
        if (SPS <= 256)
        {
            int bFirst = slotStart / SPS;
            int bEnd = slotEnd / SPS;
            for (int b = bFirst + tid; b < bEnd; b += 256)
            {
                float c = 0.0f;
                int bs = b * SPS;
                int be = bs + SPS;
                for (int s = bs; s < be; s++)
                    if (TOINT(ids[s]) == e) c += 1.0f;
                loads[b * G + e] = c;
            }
        }
        else
        {
            int bFirst = slotStart / SPS;
            int bLast = (slotEnd - 1) / SPS;
            for (int b = bFirst; b <= bLast; b++)
            {
                int bs = b * SPS;
                int be = (b + 1) * SPS;
                int segStart = bs > slotStart ? bs : slotStart;
                int segEnd = be < slotEnd ? be : slotEnd;
                float c = 0.0f;
                for (int s = segStart + tid; s < segEnd; s += 256)
                    if (TOINT(ids[s]) == e) c += 1.0f;
                sm[tid] = c;
                BARRIER();
                for (int o = 128; o > 0; o = o / 2)
                {
                    if (tid < o) sm[tid] += sm[tid + o];
                    BARRIER();
                }
                if (tid == 0) loads[b * G + e] = (segStart == bs) ? sm[0] : (loads[b * G + e] + sm[0]);
                BARRIER();
            }
        }
    }
    else
    {
        if (tid == 0) sm[0] = ends[e];
        BARRIER();
        float running = sm[0];
        BARRIER();
        for (int b0 = slotStart; b0 < slotEnd; b0 += 256)
        {
            int s = b0 + tid;
            float flag = (s < slotEnd && TOINT(ids[s]) == e) ? 1.0f : 0.0f;
            sm[tid] = flag;
            BARRIER();
            for (int off = 1; off < 256; off = off * 2)
            {
                float add = tid >= off ? sm[tid - off] : 0.0f;
                BARRIER();
                sm[tid] += add;
                BARRIER();
            }
            if (flag != 0.0f)
            {
                float p = running + sm[tid] - 1.0f;
                perm[TOINT(p)] = TOFLOAT(s);
                pos[s] = p;
            }
            running += sm[255];
            BARRIER();
        }
        if (tid == 0) ends[e] = running;
    }
";

    private const string CombineBody = @"
    int total = N * D;
    if (gid < total - baseOffset)
    {
        int i = baseOffset + gid;
        int t = i / D;
        int c = i - t * D;
        float acc = 0.0f;
        for (int j = 0; j < TOPK; j++)
        {
            int sl = t * TOPK + j;
            float w = useGates != 0 ? gates[sl] : 1.0f;
            acc = FMA(w, src[TOINT(pos[sl]) * D + c], acc);
        }
        y[i] = acc;
    }
";

    // d gates[t, j] = o[pos(t, j)] . dy[t]; gates = sel / sum(sel), so d sel_j = (d gate_j - sum_i d gate_i gate_i) / sum.
    // One workgroup per token: each slot's <o, dy> is a coalesced strided sum and a tree reduction (sm[256 + j] keeps
    // it), then the [G] row is written in parallel, zero where the token did not route. GROUP_SIZE and GROUP_HALF are
    // replaced with GroupSize and GroupSize / 2 (DScoresSource), the width every kernel of this template is built with.
    private const string DScoresBody = @"
    int tid = lid;
    int t = grp + baseOffset;
    for (int j = 0; j < TOPK; j++)
    {
        int p = TOINT(pos[t * TOPK + j]);
        float a = 0.0f;
        for (int c = tid; c < D; c += GROUP_SIZE) a = FMA(o[p * D + c], dy[t * D + c], a);
        sm[tid] = a;
        BARRIER();
        for (int h = GROUP_HALF; h > 0; h = h / 2)
        {
            if (tid < h) sm[tid] += sm[tid + h];
            BARRIER();
        }
        if (tid == 0) sm[GROUP_SIZE + j] = sm[0];
        BARRIER();
    }
    float dot = 0.0f;
    for (int j = 0; j < TOPK; j++) dot = FMA(sm[GROUP_SIZE + j], gates[t * TOPK + j], dot);
    for (int e = tid; e < G; e += GROUP_SIZE)
    {
        float v = 0.0f;
        for (int j = 0; j < TOPK; j++)
            if (TOINT(ids[t * TOPK + j]) == e) v = (sm[GROUP_SIZE + j] - dot) / ssum[t];
        ds[t * G + e] = v;
    }
";

    /// <summary>The routing-score gradient body with its work-group width filled in from <see cref="GroupSize"/>.</summary>
    internal static string DScoresSource(string body) => body
        .Replace("GROUP_SIZE", GroupSize.ToString(System.Globalization.CultureInfo.InvariantCulture))
        .Replace("GROUP_HALF", (GroupSize / 2).ToString(System.Globalization.CultureInfo.InvariantCulture));

    private static readonly string[] GemmInts = { "M", "N", "Kd", "G", "tilesN", "tileBase", "TOPK", "F" };
    private static readonly string[] WgradInts = { "P", "Nn", "G", "tilesP", "tilesN", "tileBase", "TOPK", "F" };

    // h13 holds 2F floats per row; F2 is spelled out so every kernel keeps the same int list.
    private static string WithF2(string body) => body.Replace("F2", "(2 * F)");

    /// <summary>
    /// What a grouped GEMM kernel reads and writes, in the body conventions: its buffers (binding order), the A operand at
    /// (arow, acol), the B operand at (brow, bcol) of expert g, the epilogue storing v at (row, col), whether B is staged
    /// reduction-index-fastest (stored [.., n, k]), and the buffers it writes. Every variant of a grouped GEMM (FMA,
    /// tensor-core, matrix-core) is built from these.
    /// </summary>
    internal sealed class GemmOperands
    {
        internal GemmOperands(string[] buffers, string loadA, string loadB, string store, bool transposedB, int[] written)
        {
            Buffers = buffers; LoadA = loadA; LoadB = loadB; Store = store; TransposedB = transposedB; Written = written;
        }

        internal string[] Buffers { get; }
        internal string LoadA { get; }
        internal string LoadB { get; }
        internal string Store { get; }
        internal bool TransposedB { get; }
        internal int[] Written { get; }
    }

    /// <summary>The operands of the grouped GEMM <paramref name="name"/> (<see cref="Up"/>, <see cref="Down"/>,
    /// <see cref="DAct"/>, <see cref="DX"/>); <paramref name="bf16Weights"/> reads the forward's weights as packed bf16.</summary>
    internal static GemmOperands Operands(string name, bool bf16Weights = false)
    {
        if (bf16Weights && name != Up && name != Down)
            throw new System.ArgumentException($"'{name}' has no bf16-weight variant.", nameof(name));
        switch (name)
        {
            case Up:
                return new(new[] { "xin", "perm", "w1", "w3", "ends", "h13" },
                    "xin[(TOINT(perm[arow]) / TOPK) * Kd + acol]",
                    bf16Weights
                        ? "bcol < F ? " + Bf16At("w1", "(g * Kd + brow) * F + bcol") + " : " + Bf16At("w3", "(g * Kd + brow) * F + bcol - F")
                        : "bcol < F ? w1[(g * Kd + brow) * F + bcol] : w3[(g * Kd + brow) * F + bcol - F]",
                    "h13[row * F2 + col] = v;", false, new[] { 5 });
            case Down:
                return new(new[] { "h13", "w2", "ends", "o" }, Act,
                    bf16Weights ? Bf16At("w2", "(g * Kd + brow) * N + bcol") : "w2[(g * Kd + brow) * N + bcol]",
                    "o[row * N + col] = v;", false, new[] { 3 });
            case DAct:
                return new(new[] { "dy", "perm", "gates", "w2", "ends", "h13", "dh13" },
                    "gates[TOINT(perm[arow])] * dy[(TOINT(perm[arow]) / TOPK) * Kd + acol]",
                    "w2[(g * N + bcol) * Kd + brow]",
                    "float h = h13[row * F2 + col]; float u = h13[row * F2 + F + col]; float sg = 1.0f / (1.0f + EXP(-h)); "
                    + "dh13[row * F2 + col] = v * u * sg * (1.0f + h * (1.0f - sg)); dh13[row * F2 + F + col] = v * h * sg;",
                    true, new[] { 6 });
            case DX:
                return new(new[] { "dh13", "w1", "w3", "ends", "dxs" },
                    "dh13[arow * Kd + acol]",
                    "brow < F ? w1[(g * N + bcol) * F + brow] : w3[(g * N + bcol) * F + brow - F]",
                    "dxs[row * N + col] = v;", true, new[] { 4 });
            default:
                throw new System.ArgumentException($"'{name}' is not a grouped GEMM kernel.", nameof(name));
        }
    }

    /// <summary>
    /// The grouped GEMMs a backend's matrix-core variants replace, as (kernel name with <see cref="TensorCoreSuffix"/>,
    /// base GEMM, bf16 weights): the four expert-grouped GEMMs and the forward's two over bf16 expert weights. The
    /// weight-gradient GEMMs stay fp32 FMA everywhere.
    /// </summary>
    internal static readonly (string Name, string Gemm, bool Bf16Weights)[] MatrixCoreGemms =
    {
        (Up + TensorCoreSuffix, Up, false),
        (Down + TensorCoreSuffix, Down, false),
        (DAct + TensorCoreSuffix, DAct, false),
        (DX + TensorCoreSuffix, DX, false),
        (Up + TensorCoreSuffix + Bf16WeightSuffix, Up, true),
        (Down + TensorCoreSuffix + Bf16WeightSuffix, Down, true),
    };

    /// <summary>
    /// A backend's matrix-core variant of a grouped GEMM in the body conventions: the body <paramref name="body"/> builds
    /// from the operands of <paramref name="gemm"/>, under the GEMM kernels' int list, named <paramref name="name"/>.
    /// </summary>
    internal static WinogradF23KernelTemplate.Spec MatrixCoreSpec(string name, string gemm, bool bf16Weights,
        System.Func<GemmOperands, string> body, int sharedFloats)
    {
        var ops = Operands(gemm, bf16Weights);
        return new(name, ops.Buffers, GemmInts, WithF2(body(ops)), sharedFloats, ops.Written);
    }

    // The four expert-grouped GEMMs (the forward's up/down projections, the backward's activation and input gradients),
    // as the portable FMA kernel or its tensor-core variant (named with TensorCoreSuffix).
    private static WinogradF23KernelTemplate.Spec GroupedGemm(string name, bool tensorCores, bool bf16Weights = false)
    {
        var ops = Operands(name, bf16Weights);
        string kernel = name + (tensorCores ? TensorCoreSuffix : "") + (bf16Weights ? Bf16WeightSuffix : "");
        // Double buffering pays where the A operand is a plain (or gathered) load; the down-projection and the
        // activation gradient compute theirs (SwiGLU, gated dy), and the extra registers cost them more than it hides.
        bool prefetch = name == Up || name == DX;
        return tensorCores
            ? new(kernel, ops.Buffers, GemmInts, WithF2(GroupedRowsTensorCoreBody(ops.LoadA, ops.LoadB, ops.Store, ops.TransposedB,
                    prefetch)), prefetch ? 2 * TensorCoreStageFloats : TensorCoreStageFloats, ops.Written)
            : new(kernel, ops.Buffers, GemmInts, WithF2(GroupedRowsBody(ops.LoadA, ops.LoadB, ops.Store, ops.TransposedB,
                    prefetch)), prefetch ? 4096 : 2048, ops.Written);
    }

    /// <summary>
    /// The CUDA-only grouped GEMM variants: the tensor-core GEMMs (TF32 inputs, fp32 accumulate; HIP-dialect C++ with PTX
    /// mma.sync, compute capability 8.0+), and the forward GEMMs over bf16 expert weights on the tensor cores (a bf16
    /// value is exact in TF32, so only the activations are rounded). The bf16-weight forward GEMMs on fp32 FMA are in
    /// <see cref="Kernels"/>, built on every backend.
    /// </summary>
    internal static readonly WinogradF23KernelTemplate.Spec[] TensorCoreKernels =
    {
        GroupedGemm(Up, tensorCores: true),
        GroupedGemm(Down, tensorCores: true),
        GroupedGemm(DAct, tensorCores: true),
        GroupedGemm(DX, tensorCores: true),
        GroupedGemm(Up, tensorCores: true, bf16Weights: true),
        GroupedGemm(Down, tensorCores: true, bf16Weights: true),
        AsyncStagedGemm(Up),
        AsyncStagedGemm(Down),
    };

    // The cp.async-staged bf16-weight tensor-core forward GEMMs that pass the SwiGLU activation between them (bit-identical
    // to their GroupedRowsTensorCoreBody variants).
    private static WinogradF23KernelTemplate.Spec AsyncStagedGemm(string name)
    {
        bool down = name == Down;
        var buffers = down ? new[] { "h13", "w2", "ends", "o" } : new[] { "xin", "perm", "w1", "w3", "ends", "h13" };
        return new(name + AsyncStagedSuffix + SwiGluActSuffix + Bf16WeightSuffix, buffers, GemmInts, GroupedRowsAsyncBody(down),
            AsyncSharedFloats, new[] { down ? 3 : 5 });
    }

    internal static string[] GetTensorCoreKernelNames()
    {
        var names = new List<string>();
        foreach (var spec in TensorCoreKernels) names.Add(spec.Name);
        return names.ToArray();
    }

    internal static string GetTensorCoreModuleSource() => WinogradF23KernelTemplate.EmitModule(TensorCoreKernels, WinogradKernelDialect.Hip);

    internal static readonly WinogradF23KernelTemplate.Spec[] Kernels =
    {
        new(Route, new[] { "scores", "bias", "ids", "gates", "ssum" }, new[] { "N", "G", "TOPK", "biasMode", "baseOffset" },
            RouteBody, 0, new[] { 2, 3, 4 }),
        new(Sort, new[] { "ids", "perm", "pos", "ends", "loads" },
            new[] { "NK", "G", "B", "SPS", "slotStart", "slotEnd", "phase", "groupBase" },
            SortBody, 512, new[] { 1, 2, 3, 4 }),
        GroupedGemm(Up, tensorCores: false),
        GroupedGemm(Down, tensorCores: false),
        new(Combine, new[] { "src", "pos", "gates", "y" }, new[] { "N", "D", "TOPK", "useGates", "baseOffset" },
            CombineBody, 0, new[] { 3 }),
        new(DScores, new[] { "o", "dy", "pos", "gates", "ssum", "ids", "ds" }, new[] { "N", "D", "G", "TOPK", "baseOffset" },
            DScoresSource(DScoresBody), GroupSize + MaxTopK, new[] { 6 }),
        GroupedGemm(DAct, tensorCores: false),
        GroupedGemm(DX, tensorCores: false),
        GroupedGemm(Up, tensorCores: false, bf16Weights: true),
        GroupedGemm(Down, tensorCores: false, bf16Weights: true),
        new(WUp, new[] { "xin", "perm", "dh13", "ends", "dw1", "dw3" }, WgradInts, WithF2(WeightGradBody(
            "xin[(TOINT(perm[row]) / TOPK) * P + pa]",
            "dh13[row * Nn + nc]",
            "if (n < F) dw1[(g * P + p) * F + n] = v; else dw3[(g * P + p) * F + n - F] = v;", prefetch: true)), 4096, new[] { 4, 5 }),
        new(WDown, new[] { "h13", "perm", "gates", "dy", "ends", "dw2" }, WgradInts, WithF2(WeightGradBody(
            "(h13[row * F2 + pa] / (1.0f + EXP(-h13[row * F2 + pa]))) * h13[row * F2 + F + pa]",
            "gates[TOINT(perm[row])] * dy[(TOINT(perm[row]) / TOPK) * Nn + nc]",
            "dw2[(g * P + p) * Nn + n] = v;", prefetch: false)), 2048, new[] { 5 }),
    };

    internal static string[] GetKernelNames()
    {
        var names = new List<string>();
        foreach (var spec in Kernels) names.Add(spec.Name);
        return names.ToArray();
    }

    internal static string GetModuleSource(WinogradKernelDialect dialect) => WinogradF23KernelTemplate.EmitModule(Kernels, dialect);

    internal static string GetGlslSource(string name)
    {
        foreach (var spec in Kernels)
            if (spec.Name == name) return WinogradF23KernelTemplate.EmitGlsl(spec);
        throw new System.ArgumentException($"No MoE kernel named '{name}'.", nameof(name));
    }
}
