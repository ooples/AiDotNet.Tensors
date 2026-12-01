// Copyright (c) CrowdTrainer LLC. All rights reserved.
// The matrix-unit variants of the fused MoE layer's expert-grouped GEMMs for the backends other than CUDA (whose tensor-
// core variants are in MoeKernelTemplate) and HIP (HipMatrixCoreMoeAttentionKernels): Metal simdgroup matrices, OpenCL
// cl_intel_subgroup_matrix_multiply_accumulate and Vulkan cooperative matrices (GL_KHR_cooperative_matrix). The WGSL
// restatement (chromium_experimental_subgroup_matrix) is WebGpu/WebGpuMatrixCoreMoeKernels.cs.
using System;
using System.Globalization;
using System.Text;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Matrix-unit versions of <see cref="MoeKernelTemplate.Up"/>, <see cref="MoeKernelTemplate.Down"/>,
/// <see cref="MoeKernelTemplate.DAct"/>, <see cref="MoeKernelTemplate.DX"/> and the forward's two bf16-weight GEMMs,
/// with exactly their arguments, launch geometry and semantics (one 256-wide group per 64 x 64 output tile, a row tile
/// that straddles experts run once per expert it meets).
/// </summary>
/// <remarks>
/// <para>Expert isolation (as the FMA kernels and, since 7aebe6a1, CUDA's tensor-core kernels): the matrix products run
/// over the whole 64-row tile with the other experts' rows staged as zeros, so each expert's pass starts from zero
/// accumulators and stores only its own rows. A non-finite weight of one expert (0 * Inf is NaN) never reaches another
/// expert's rows.</para>
/// <para>Precision (<see cref="MatrixCorePolicy"/>): every accumulator is fp32. The fp32-input variants (Metal
/// <c>simdgroup_float8x8</c>, an fp32 cooperative matrix) form fp32 products; the fp16-input ones (named with
/// <see cref="Fp16Suffix"/>) round both operands to fp16 as they are staged and run only when reduced precision is opted
/// into.</para>
/// </remarks>
internal static class MatrixCoreMoeKernels
{
    /// <summary>The suffix of a matrix-core GEMM's fp16-input variant, after its <see cref="MoeKernelTemplate.TensorCoreSuffix"/> name.</summary>
    internal const string Fp16Suffix = "_f16";

    /// <summary>The kernel that runs the matrix-core GEMM <paramref name="tensorCoreName"/> at <paramref name="precision"/>.</summary>
    internal static string KernelName(string tensorCoreName, MatrixCorePrecision precision) =>
        precision == MatrixCorePrecision.Fp16 ? tensorCoreName + Fp16Suffix : tensorCoreName;

    /// <summary>
    /// The kernel a backend launches for <paramref name="kernelName"/>: a matrix-core GEMM's variant at
    /// <paramref name="precision"/>, or, should the policy have turned the matrix units off between PortableMoe's choice
    /// and the launch, the FMA kernel with the same arguments; any other kernel as named.
    /// </summary>
    internal static string ResolveLaunch(string kernelName, MatrixCorePrecision precision)
    {
        foreach (var (name, gemm, bf16) in MoeKernelTemplate.MatrixCoreGemms)
            if (name == kernelName)
                return precision == MatrixCorePrecision.None
                    ? gemm + (bf16 ? MoeKernelTemplate.Bf16WeightSuffix : "")
                    : KernelName(kernelName, precision);
        return kernelName;
    }

    private static string I(int v) => v.ToString(CultureInfo.InvariantCulture);

    // The pieces a backend supplies to Body: declarations at kernel scope, the accumulators' reset at the start of each
    // expert pass, the matrix products of one staged KS-deep slab (A at smA[r * KS + k], B at smB[k * 64 + c]), and the
    // epilogue: either Epilogue (stores straight from the accumulators, which hold row/col/v) or StoreC, which writes the
    // accumulators of pass `pass` (rows pass * RowsPerPass .. + RowsPerPass of the tile) to the staging array read by LoadC.
    private sealed class Hooks
    {
        public string Decl = "";
        public string Zero = "";
        public string Mma = "";
        public Func<string, string, string> StageA = (i, v) => "";
        public Func<string, string, string> StageB = (i, v) => "";
        public string? Epilogue;
        public string StoreC = "";
        public Func<string, string> LoadC = i => "";
        public int Ks = 16;
        public int RowsPerPass = 64;
    }

    // GroupedRowsBody's tile, expert walk and staging, with a backend's matrix products and epilogue.
    private static string Body(MoeKernelTemplate.GemmOperands ops, Hooks h)
    {
        string ks = I(h.Ks);
        var sb = new StringBuilder();
        sb.Append(@"
    int tid = lid;
    int t = grp + tileBase;
    int rt = t / tilesN;
    int ct = t - rt * tilesN;
    int row0 = rt * 64, col0 = ct * 64;
    int rowHi = row0 + 64 < M ? row0 + 64 : M;
").Append(h.Decl).Append(@"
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
").Append(h.Zero).Append(@"
            for (int k0 = 0; k0 < Kd; k0 += " + ks + @")
            {
                for (int q = 0; q < " + I(64 * h.Ks / 256) + @"; q++)
                {
                    int idx = tid + q * 256;
                    int ar = idx / " + ks + @";
                    int ak = idx - ar * " + ks + @";
                    int arow = row0 + ar, acol = k0 + ak;
                    " + h.StageA("ar * " + ks + " + ak", "(arow >= r0 && arow < r1 && acol < Kd) ? (" + ops.LoadA + ") : 0.0f") + @"
                    int bc = 0, bk = 0;
                    " + (ops.TransposedB ? "bc = idx / " + ks + "; bk = idx - bc * " + ks + ";" : "bk = idx / 64; bc = idx - bk * 64;") + @"
                    int bcol = col0 + bc, brow = k0 + bk;
                    " + h.StageB("bk * 64 + bc", "(bcol < N && brow < Kd) ? (" + ops.LoadB + ") : 0.0f") + @"
                }
                BARRIER();
").Append(h.Mma).Append(@"
                BARRIER();
            }
");
        if (h.Epilogue is not null)
        {
            sb.Append(h.Epilogue.Replace("STORE", ops.Store));
        }
        else
        {
            int rows = h.RowsPerPass;
            sb.Append(@"
            for (int pass = 0; pass < " + I(64 / rows) + @"; pass++)
            {
").Append(h.StoreC).Append(@"
                BARRIER();
                for (int q = 0; q < " + I(rows * 64 / 256) + @"; q++)
                {
                    int idx = tid + q * 256;
                    int rr = idx / 64;
                    int cc = idx - rr * 64;
                    int row = row0 + pass * " + I(rows) + @" + rr, col = col0 + cc;
                    if (row >= r0 && row < r1 && col < N)
                    {
                        float v = " + h.LoadC("rr * 64 + cc") + @";
                        " + ops.Store + @"
                    }
                }
                BARRIER();
            }
");
        }
        sb.Append(@"
        }
        g++;
    }
");
        return sb.ToString();
    }

    // ---- Metal: simdgroup_matrix ---------------------------------------------------------------------------------

    /// <summary>Threadgroup floats of a Metal matrix-core GEMM: the 64 x 64 fp32 result tile, which the staged A
    /// (64 x 16) and B (16 x 64) operands share (they are dead once it is written).</summary>
    internal const int MetalSharedFloats = 64 * 64;

    // Each of the 8 simdgroups (32 threads; Apple GPUs' SIMD width) owns a 32 x 16 block of the tile as 4 x 2 8 x 8
    // matrices: rows wr * 32, columns wc * 16.
    private static Hooks MetalHooks(bool fp16)
    {
        string t = fp16 ? "half" : "float";
        return new Hooks
        {
            Decl = @"
    threadgroup " + t + @"* smA = (threadgroup " + t + @"*)sm;
    threadgroup " + t + @"* smB = smA + 1024;
    int sgi = tid / 32;
    int wr = sgi / 4, wc = sgi - (sgi / 4) * 4;
    simdgroup_float8x8 acc[8];
",
            Zero = @"
            for (int i = 0; i < 8; i++) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
",
            StageA = (i, v) => "smA[" + i + "] = (" + t + ")(" + v + ");",
            StageB = (i, v) => "smB[" + i + "] = (" + t + ")(" + v + ");",
            Mma = @"
                for (int kk = 0; kk < 16; kk += 8)
                {
                    simdgroup_" + t + @"8x8 ma[4];
                    simdgroup_" + t + @"8x8 mb[2];
                    for (int i = 0; i < 4; i++) simdgroup_load(ma[i], smA + (wr * 32 + i * 8) * 16 + kk, 16);
                    for (int j = 0; j < 2; j++) simdgroup_load(mb[j], smB + kk * 64 + wc * 16 + j * 8, 64);
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 2; j++)
                            simdgroup_multiply_accumulate(acc[i * 2 + j], ma[i], mb[j], acc[i * 2 + j]);
                }
",
            StoreC = @"
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 2; j++)
                        simdgroup_store(acc[i * 2 + j], sm + (wr * 32 + i * 8) * 64 + wc * 16 + j * 8, 64);
",
            LoadC = i => "sm[" + i + "]",
        };
    }

    /// <summary>The Metal matrix-core GEMMs (fp32 inputs, or fp16 inputs named with <see cref="Fp16Suffix"/>).</summary>
    internal static WinogradF23KernelTemplate.Spec[] MetalSpecs(bool fp16)
    {
        var specs = new WinogradF23KernelTemplate.Spec[MoeKernelTemplate.MatrixCoreGemms.Length];
        for (int i = 0; i < specs.Length; i++)
        {
            var (name, gemm, bf16) = MoeKernelTemplate.MatrixCoreGemms[i];
            specs[i] = MoeKernelTemplate.MatrixCoreSpec(name + (fp16 ? Fp16Suffix : ""), gemm, bf16,
                ops => Body(ops, MetalHooks(fp16)), MetalSharedFloats);
        }
        return specs;
    }

    /// <summary>
    /// The Metal library of the matrix-core GEMMs, both precisions (<c>simdgroup_matrix</c>: Apple7+ and Mac2 GPUs,
    /// Metal 2.3+). A separate library from the portable kernels, so a device that cannot build it keeps those.
    /// </summary>
    internal static string GetMetalSource()
    {
        var specs = new System.Collections.Generic.List<WinogradF23KernelTemplate.Spec>(MetalSpecs(false));
        specs.AddRange(MetalSpecs(true));
        return WinogradF23KernelTemplate.EmitModule(specs, WinogradKernelDialect.Metal)
            .Replace("#include <metal_stdlib>\n", "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\n");
    }

    /// <summary>Every kernel name in <see cref="GetMetalSource"/>.</summary>
    internal static string[] GetMetalKernelNames()
    {
        var names = new System.Collections.Generic.List<string>();
        foreach (var (name, _, _) in MoeKernelTemplate.MatrixCoreGemms)
        {
            names.Add(name);
            names.Add(name + Fp16Suffix);
        }
        return names.ToArray();
    }

    // ---- OpenCL: cl_intel_subgroup_matrix_multiply_accumulate ----------------------------------------------------

    /// <summary>The OpenCL extension whose sub-group matrix multiply-accumulate the OpenCL variants call.</summary>
    internal const string IntelMatrixExtension = "cl_intel_subgroup_matrix_multiply_accumulate";

    /// <summary>
    /// <c>CL_DEVICE_SUB_GROUP_SIZES_INTEL</c> (cl_intel_required_subgroup_size): the sub-group sizes a kernel may require.
    /// </summary>
    internal const uint ClDeviceSubGroupSizesIntel = 0x4108;

    /// <summary>
    /// The sub-group size the Intel matrix functions run at on a device that offers <paramref name="sizes"/>: 8 where it
    /// is offered (Xe-HPG: DG2/Arc, Meteor Lake; DPAS is 8 wide), else 16 (Xe-HPC Ponte Vecchio and Xe2), else 0.
    /// </summary>
    internal static int IntelSubGroupSize(System.Collections.Generic.IEnumerable<int> sizes)
    {
        bool has16 = false;
        foreach (int s in sizes)
        {
            if (s == 8) return 8;
            if (s == 16) has16 = true;
        }
        return has16 ? 16 : 0;
    }

    // Each sub-group of SG work-items owns an 8-row block of the tile and two SG-wide column blocks (SG8: 32 sub-groups,
    // 4 per row block; SG16: 16, 2 per row block): two float8 accumulators per work-item, column (first column + lane),
    // rows 0..7 in the components. One k16 multiply-accumulate per block per staged 16-deep slab. Operands (fp16, round to
    // nearest even) per the extension: SG8: a is int8, component m the halves of A[m][2 lane], A[m][2 lane + 1] (low,
    // high); SG16: a is short8, component m A[m][lane]; b is int8, component j the halves of B[2j][n], B[2j + 1][n] for the
    // work-item's column n. Sub-groups are consecutive work-items of the 1-D group (lid / SG).
    private static Hooks IntelHooks(int sg)
    {
        int perRow = 64 / (2 * sg);
        var a = new StringBuilder(sg == 8 ? "int8 ma = (int8)(" : "short8 ma = (short8)(");
        for (int m = 0; m < 8; m++)
        {
            if (m > 0) a.Append(", ");
            string rowBase = "ar0 + " + I(m * 16);
            a.Append(sg == 8
                ? "aidn_h2(sm[" + rowBase + " + 2 * lane], sm[" + rowBase + " + 2 * lane + 1])"
                : "aidn_h(sm[" + rowBase + " + lane])");
        }
        a.Append(");");
        string B(string n)
        {
            var b = new StringBuilder("(int8)(");
            for (int j = 0; j < 8; j++)
            {
                if (j > 0) b.Append(", ");
                b.Append("aidn_h2(sm[1024 + " + I(2 * j * 64) + " + " + n + "], sm[1024 + " + I((2 * j + 1) * 64) + " + " + n + "])");
            }
            return b.Append(')').ToString();
        }
        return new Hooks
        {
            Decl = @"
    int sgid = tid / " + I(sg) + @", lane = tid - (tid / " + I(sg) + @") * " + I(sg) + @";
    int mrb = sgid / " + I(perRow) + @";
    int mc0 = (sgid - mrb * " + I(perRow) + @") * " + I(2 * sg) + @";
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
#ifdef AIDN_MMA_EMULATE
    __local int aidn_xch[2048];
#endif
",
            Zero = @"
            acc0 = (float8)(0.0f);
            acc1 = (float8)(0.0f);
",
            StageA = (i, v) => "sm[" + i + "] = " + v + ";",
            StageB = (i, v) => "sm[1024 + " + i + "] = " + v + ";",
            Mma = @"
                {
                    int ar0 = mrb * 8 * 16;
                    " + a + @"
                    int8 mb0 = " + B("mc0 + lane") + @";
                    int8 mb1 = " + B("mc0 + " + I(sg) + " + lane") + @";
                    acc0 = AIDN_MAD(ma, mb0, acc0);
                    acc1 = AIDN_MAD(ma, mb1, acc1);
                }
",
            Epilogue = @"
            {
                float av0[8];
                float av1[8];
                vstore8(acc0, 0, av0);
                vstore8(acc1, 0, av1);
                for (int blk = 0; blk < 2; blk++)
                {
                    for (int m = 0; m < 8; m++)
                    {
                        int row = row0 + mrb * 8 + m;
                        int col = col0 + mc0 + blk * " + I(sg) + @" + lane;
                        if (row >= r0 && row < r1 && col < N)
                        {
                            float v = blk == 0 ? av0[m] : av1[m];
                            STORE
                        }
                    }
                }
            }
",
        };
    }

    // The helpers the OpenCL bodies call. AIDN_MAD is the extension's fp16 k16 multiply-accumulate, or, with
    // AIDN_MMA_EMULATE defined (tests on devices without the extension), a work-group-uniform emulation of it written
    // from the extension's operand layout: lane i's a supplies A's k-columns, each lane's b its own column.
    private static string IntelPrelude(int sg, bool emulate)
    {
        var sb = new StringBuilder();
        sb.Append("#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n");
        if (emulate) sb.Append("#define AIDN_MMA_EMULATE 1\n");
        else sb.Append("#pragma OPENCL EXTENSION " + IntelMatrixExtension + " : enable\n");
        sb.Append(@"
short aidn_h(float x) { return as_short((half)x); }
int aidn_h2(float lo, float hi) { return (int)((uint)as_ushort((half)lo) | ((uint)as_ushort((half)hi) << 16)); }
");
        if (!emulate)
        {
            sb.Append("#define AIDN_MAD(a, b, acc) intel_sub_group_f16_f16_matrix_mad_k16(a, b, acc)\n");
            return sb.ToString();
        }
        sb.Append(@"
float aidn_lo(int w) { return (float)as_half((ushort)(w & 0xFFFF)); }
float aidn_hi(int w) { return (float)as_half((ushort)((w >> 16) & 0xFFFF)); }
");
        if (sg == 8)
            sb.Append(@"
float8 aidn_emulated_mad(int8 a, int8 b, float8 acc, __local int* xch, int lid)
{
    int av[8];
    int bv[8];
    float r[8];
    vstore8(a, 0, av);
    vstore8(b, 0, bv);
    vstore8(acc, 0, r);
    for (int m = 0; m < 8; m++) xch[lid * 8 + m] = av[m];
    barrier(CLK_LOCAL_MEM_FENCE);
    int first = (lid / 8) * 8;
    for (int i = 0; i < 8; i++)
        for (int m = 0; m < 8; m++)
        {
            int w = xch[(first + i) * 8 + m];
            r[m] = fma(aidn_lo(w), aidn_lo(bv[i]), r[m]);
            r[m] = fma(aidn_hi(w), aidn_hi(bv[i]), r[m]);
        }
    barrier(CLK_LOCAL_MEM_FENCE);
    return vload8(0, r);
}
");
        else
            sb.Append(@"
float8 aidn_emulated_mad(short8 a, int8 b, float8 acc, __local int* xch, int lid)
{
    short av[8];
    int bv[8];
    float r[8];
    vstore8(a, 0, av);
    vstore8(b, 0, bv);
    vstore8(acc, 0, r);
    for (int m = 0; m < 8; m++) xch[lid * 8 + m] = (int)(ushort)av[m];
    barrier(CLK_LOCAL_MEM_FENCE);
    int first = (lid / 16) * 16;
    for (int k = 0; k < 16; k++)
    {
        float bk = (k & 1) == 0 ? aidn_lo(bv[k / 2]) : aidn_hi(bv[k / 2]);
        for (int m = 0; m < 8; m++) r[m] = fma(aidn_lo(xch[(first + k) * 8 + m]), bk, r[m]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    return vload8(0, r);
}
");
        sb.Append("#define AIDN_MAD(a, b, acc) aidn_emulated_mad(a, b, acc, aidn_xch, lid)\n");
        return sb.ToString();
    }

    /// <summary>
    /// The OpenCL C module of the fp16-input matrix-core GEMMs (named with <see cref="Fp16Suffix"/>) at sub-group size
    /// <paramref name="subGroupSize"/> (8 or 16), each kernel requiring it (<c>intel_reqd_sub_group_size</c>).
    /// <paramref name="emulate"/> replaces the extension's function with an emulation (tests).
    /// </summary>
    internal static string GetIntelOpenClSource(int subGroupSize, bool emulate = false)
    {
        if (subGroupSize != 8 && subGroupSize != 16)
            throw new ArgumentOutOfRangeException(nameof(subGroupSize), subGroupSize, "The Intel matrix functions run at sub-group size 8 or 16.");
        var specs = new WinogradF23KernelTemplate.Spec[MoeKernelTemplate.MatrixCoreGemms.Length];
        for (int i = 0; i < specs.Length; i++)
        {
            var (name, gemm, bf16) = MoeKernelTemplate.MatrixCoreGemms[i];
            specs[i] = MoeKernelTemplate.MatrixCoreSpec(name + Fp16Suffix, gemm, bf16, ops => Body(ops, IntelHooks(subGroupSize)), 2048);
        }
        string module = WinogradF23KernelTemplate.EmitModule(specs, WinogradKernelDialect.OpenCl);
        if (!emulate)
            module = module.Replace("__kernel void ", "__kernel __attribute__((intel_reqd_sub_group_size(" + I(subGroupSize) + "))) void ");
        return IntelPrelude(subGroupSize, emulate) + module;
    }

    /// <summary>Every kernel name in <see cref="GetIntelOpenClSource"/>.</summary>
    internal static string[] GetIntelOpenClKernelNames()
    {
        var names = new string[MoeKernelTemplate.MatrixCoreGemms.Length];
        for (int i = 0; i < names.Length; i++) names[i] = MoeKernelTemplate.MatrixCoreGemms[i].Name + Fp16Suffix;
        return names;
    }

    // ---- Vulkan: GL_KHR_cooperative_matrix -----------------------------------------------------------------------

    /// <summary>
    /// A cooperative-matrix shape the Vulkan GEMMs run at: <c>M x K</c> A, <c>K x N</c> B, an fp32 <c>M x N</c>
    /// accumulator at subgroup scope, A and B fp16 (<see cref="Fp16Inputs"/>) or fp32; and the device's subgroup size.
    /// </summary>
    internal readonly struct CoopShape
    {
        internal CoopShape(int m, int n, int k, bool fp16Inputs, int subgroupSize)
        {
            M = m; N = n; K = k; Fp16Inputs = fp16Inputs; SubgroupSize = subgroupSize;
        }

        internal int M { get; }
        internal int N { get; }
        internal int K { get; }
        internal bool Fp16Inputs { get; }
        internal int SubgroupSize { get; }

        /// <summary>The staged slab depth: 16, or K when K is larger.</summary>
        internal int Ks => Math.Max(16, K);

        /// <summary>
        /// Whether the 64 x 64 tile and 256-wide group can be split into this shape: M and N divide 64 (and M at most 32,
        /// so a result block never straddles a 32-row staging pass), K divides the slab, and the subgroup divides the group.
        /// </summary>
        internal bool Usable =>
            M is 8 or 16 or 32 && N is 8 or 16 or 32 or 64 && K is 8 or 16 or 32
            && SubgroupSize is >= 4 and <= 256 && 256 % SubgroupSize == 0;

        /// <summary>Shared bytes: A and B staged in their input type, the fp32 result tile.</summary>
        internal int SharedBytes => 2 * 64 * Ks * (Fp16Inputs ? 2 : 4) + 64 * 64 * 4;

        public override string ToString() =>
            I(M) + "x" + I(N) + "x" + I(K) + (Fp16Inputs ? " f16" : " f32") + "->f32, subgroup " + I(SubgroupSize);
    }

    // Each subgroup owns result blocks b = subgroup + i * subgroups (i < perSg) of the (64 / M) x (64 / N) grid, held in a
    // fixed array of accumulators; loads and stores use row-major layout with element offsets and strides that are
    // multiples of 8 (16 bytes of fp16, 32 of fp32).
    private static Hooks CoopHooks(CoopShape s)
    {
        string t = s.Fp16Inputs ? "float16_t" : "float";
        int ks = s.Ks;
        int bc = 64 / s.N, blocks = (64 / s.M) * bc;
        int subgroups = 256 / s.SubgroupSize;
        int perSg = (blocks + subgroups - 1) / subgroups;
        string acc = "coopmat<float, gl_ScopeSubgroup, " + I(s.M) + ", " + I(s.N) + ", gl_MatrixUseAccumulator>";
        string Owned(string inner) => @"
                for (int i = 0; i < " + I(perSg) + @"; i++)
                {
                    int b = sgid + i * " + I(subgroups) + @";
                    if (b < " + I(blocks) + @")
                    {
                        int br = b / " + I(bc) + @", bcb = b - (b / " + I(bc) + ") * " + I(bc) + @";
" + inner + @"
                    }
                }
";
        return new Hooks
        {
            Ks = ks,
            Decl = @"
    int sgid = int(gl_SubgroupID);
    " + acc + " acc[" + I(perSg) + @"];
",
            Zero = @"
            for (int i = 0; i < " + I(perSg) + @"; i++) acc[i] = " + acc + @"(0.0);
",
            StageA = (i, v) => "smA[" + i + "] = " + t + "(" + v + ");",
            StageB = (i, v) => "smB[" + i + "] = " + t + "(" + v + ");",
            Mma = @"
                for (int kk = 0; kk < " + I(ks) + "; kk += " + I(s.K) + @")
                {" + Owned(@"
                        coopmat<" + t + ", gl_ScopeSubgroup, " + I(s.M) + ", " + I(s.K) + @", gl_MatrixUseA> ma;
                        coopmat<" + t + ", gl_ScopeSubgroup, " + I(s.K) + ", " + I(s.N) + @", gl_MatrixUseB> mb;
                        coopMatLoad(ma, smA, uint(br * " + I(s.M * ks) + @" + kk), " + I(ks) + @"u, gl_CooperativeMatrixLayoutRowMajor);
                        coopMatLoad(mb, smB, uint(kk * 64 + bcb * " + I(s.N) + @"), 64u, gl_CooperativeMatrixLayoutRowMajor);
                        acc[i] = coopMatMulAdd(ma, mb, acc[i]);") + @"
                }
",
            StoreC = Owned(@"
                        coopMatStore(acc[i], smC, uint(br * " + I(s.M * 64) + " + bcb * " + I(s.N) + @"), 64u, gl_CooperativeMatrixLayoutRowMajor);"),
            LoadC = i => "smC[" + i + "]",
            RowsPerPass = 64,
        };
    }

    /// <summary>
    /// The Vulkan compute shader of the matrix-core GEMM <paramref name="tensorCoreName"/> (an entry of
    /// <see cref="MoeKernelTemplate.MatrixCoreGemms"/>) at <paramref name="shape"/>: the template's bindings and push
    /// constants, SPIR-V 1.3+ (subgroup ids), compiled for a Vulkan 1.1 target.
    /// </summary>
    internal static string GetVulkanSource(string tensorCoreName, CoopShape shape)
    {
        if (!shape.Usable) throw new ArgumentException($"The cooperative-matrix shape {shape} cannot tile the GEMM.", nameof(shape));
        foreach (var (name, gemm, bf16) in MoeKernelTemplate.MatrixCoreGemms)
        {
            if (name != tensorCoreName) continue;
            var spec = MoeKernelTemplate.MatrixCoreSpec(name, gemm, bf16, ops => Body(ops, CoopHooks(shape)), 0);
            string t = shape.Fp16Inputs ? "float16_t" : "float";
            var sb = new StringBuilder("#version 450\n");
            sb.Append("#extension GL_KHR_cooperative_matrix : require\n");
            sb.Append("#extension GL_KHR_memory_scope_semantics : require\n");
            sb.Append("#extension GL_KHR_shader_subgroup_basic : require\n");
            if (shape.Fp16Inputs) sb.Append("#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n");
            sb.Append("layout(local_size_x = 256) in;\n");
            for (int i = 0; i < spec.Buffers.Length; i++)
                sb.Append("layout(set=0, binding=").Append(i).Append(") buffer B").Append(i).Append(" { float ")
                    .Append(spec.Buffers[i]).Append("[]; };\n");
            sb.Append("layout(push_constant) uniform PC { ");
            foreach (var p in spec.Ints) sb.Append("int ").Append(p).Append("; ");
            sb.Append("};\n");
            sb.Append("shared ").Append(t).Append(" smA[").Append(64 * shape.Ks).Append("];\n");
            sb.Append("shared ").Append(t).Append(" smB[").Append(64 * shape.Ks).Append("];\n");
            sb.Append("shared float smC[4096];\n");
            sb.Append("void main()\n{\n    int lid = int(gl_LocalInvocationID.x), grp = int(gl_WorkGroupID.x);\n");
            sb.Append(WinogradF23KernelTemplate.Spell(spec.Body, WinogradKernelDialect.Glsl)).Append("}\n");
            return sb.ToString();
        }
        throw new ArgumentException($"'{tensorCoreName}' is not a matrix-core MoE GEMM.", nameof(tensorCoreName));
    }
}
