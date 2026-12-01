// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Globalization;
using System.Text;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

/// <summary>
/// A subgroup-matrix configuration a WebGPU adapter reports (<c>adapter.info.subgroupMatrixConfigs</c>, Dawn's
/// <c>chromium-experimental-subgroup-matrix</c>): an <c>M x K</c> left and <c>K x N</c> right matrix of
/// <see cref="Fp16Inputs"/> (f16) or f32 components, an f32 <c>M x N</c> result, and the adapter's largest subgroup size.
/// </summary>
internal readonly struct WebGpuSubgroupMatrixShape
{
    internal WebGpuSubgroupMatrixShape(int m, int n, int k, bool fp16Inputs, int maxSubgroupSize)
    {
        M = m; N = n; K = k; Fp16Inputs = fp16Inputs; MaxSubgroupSize = maxSubgroupSize;
    }

    internal int M { get; }
    internal int N { get; }
    internal int K { get; }
    internal bool Fp16Inputs { get; }
    internal int MaxSubgroupSize { get; }

    /// <summary>The staged slab depth: 16, or K when K is larger.</summary>
    internal int Ks => Math.Max(16, K);

    /// <summary>
    /// Whether the 64 x 64 tile and 256-wide group split into this shape: M divides 32 (a result block never straddles a
    /// 32-row staging pass), N divides 64, K divides the slab, and the largest subgroup divides the group.
    /// </summary>
    internal bool Usable =>
        M is 8 or 16 or 32 && N is 8 or 16 or 32 or 64 && K is 8 or 16 or 32
        && MaxSubgroupSize is >= 4 and <= 256 && 256 % MaxSubgroupSize == 0;

    /// <summary>
    /// Workgroup bytes: A and B staged in their component type, a 32 x 64 f32 result half-tile (with f32 inputs it reuses
    /// the A/B staging, which is idle by then), and wgStart and wgEnd, each an i32 that WebGPU rounds up to 16 bytes.
    /// </summary>
    internal int WorkgroupBytes => 2 * 64 * Ks * (Fp16Inputs ? 2 : 4) + (Fp16Inputs ? 32 * 64 * 4 : 0) + 2 * 16;

    public override string ToString() =>
        M.ToString(CultureInfo.InvariantCulture) + "x" + N.ToString(CultureInfo.InvariantCulture) + "x"
        + K.ToString(CultureInfo.InvariantCulture) + (Fp16Inputs ? " f16" : " f32") + "->f32, subgroups up to "
        + MaxSubgroupSize.ToString(CultureInfo.InvariantCulture);
}

/// <summary>
/// The WGSL matrix-core variants of the fused MoE layer's expert-grouped GEMMs (MatrixCoreMoeKernels' restatement) on
/// Dawn's <c>chromium_experimental_subgroup_matrix</c>: <c>subgroupMatrixLoad</c> from workgroup memory,
/// <c>subgroupMatrixMultiplyAccumulate</c> into f32 result matrices, <c>subgroupMatrixStore</c> back. Same arguments,
/// bindings, uniforms and geometry as <see cref="WebGpuMoeKernels"/>' GEMMs.
/// </summary>
/// <remarks>
/// Each subgroup (<c>subgroup_id</c>, <c>num_subgroups</c>) owns result blocks <c>subgroup + i * subgroups</c> of the
/// tile, in an accumulator array sized for the fewest subgroups the adapter can form (256 over its largest subgroup).
/// Each expert pass starts from zero accumulators and stores only its own rows, through a 32-row f32 half-tile in two
/// passes so every configuration fits the default 16 KB of workgroup storage. Loads and stores are row-major with offsets
/// and strides that are multiples of 8 components.
/// </remarks>
internal static class WebGpuMatrixCoreMoeKernels
{
    private static string I(int v) => v.ToString(CultureInfo.InvariantCulture);

    /// <summary>
    /// The WGSL module of the matrix-core GEMM <paramref name="tensorCoreName"/> (an entry of
    /// <see cref="MoeKernelTemplate.MatrixCoreGemms"/>) at <paramref name="shape"/>, its entry point named
    /// <paramref name="entryPoint"/>. <paramref name="legacyMajorness"/> spells the loads and stores with the
    /// <c>col_major</c> bool argument that Dawn builds before the majorness template argument accept.
    /// </summary>
    internal static string Source(string tensorCoreName, WebGpuSubgroupMatrixShape shape, string entryPoint, bool legacyMajorness)
    {
        if (!shape.Usable) throw new ArgumentException($"The subgroup-matrix shape {shape} cannot tile the GEMM.", nameof(shape));
        foreach (var (name, gemm, bf16) in MoeKernelTemplate.MatrixCoreGemms)
        {
            if (name != tensorCoreName) continue;
            var spec = MoeKernelTemplate.Operands(gemm, bf16);
            var ops = WebGpuMoeKernels.Operands(gemm, bf16);
            return Emit(spec, ops, shape, entryPoint, legacyMajorness);
        }
        throw new ArgumentException($"'{tensorCoreName}' is not a matrix-core MoE GEMM.", nameof(tensorCoreName));
    }

    private static string Emit(MoeKernelTemplate.GemmOperands spec, (string LoadA, string LoadB, string Store, bool TransposedB) ops,
        WebGpuSubgroupMatrixShape s, string entryPoint, bool legacy)
    {
        string t = s.Fp16Inputs ? "f16" : "f32";
        int ks = s.Ks;
        int bc = 64 / s.N, blocks = (64 / s.M) * bc;
        int perSg = (blocks + (256 / s.MaxSubgroupSize) - 1) / (256 / s.MaxSubgroupSize);
        string left = "subgroup_matrix_left<" + t + ", " + I(s.K) + ", " + I(s.M) + ">";
        string right = "subgroup_matrix_right<" + t + ", " + I(s.N) + ", " + I(s.K) + ">";
        string result = "subgroup_matrix_result<f32, " + I(s.N) + ", " + I(s.M) + ">";
        string Load(string type, string array, string offset, string stride) => legacy
            ? "subgroupMatrixLoad<" + type + ">(&" + array + ", " + offset + ", false, " + stride + ")"
            : "subgroupMatrixLoad<" + type + ", row_major>(&" + array + ", " + offset + ", " + stride + ")";
        string Store(string array, string offset, string value, string stride) => legacy
            ? "subgroupMatrixStore(&" + array + ", " + offset + ", " + value + ", false, " + stride + ");"
            : "subgroupMatrixStore<row_major>(&" + array + ", " + offset + ", " + value + ", " + stride + ");";
        string Owned(string inner) => @"
            for (var i = 0u; i < " + I(perSg) + @"u; i = i + 1u) {
                let b = sgid + i * nsg;
                if (b < " + I(blocks) + @"u) {
                    let br = b / " + I(bc) + @"u;
                    let bcb = b - br * " + I(bc) + @"u;
" + inner + @"
                }
            }";

        var sb = new StringBuilder();
        if (s.Fp16Inputs) sb.Append("enable f16;\n");
        sb.Append("enable subgroups;\nenable chromium_experimental_subgroup_matrix;\n");
        sb.Append(WebGpuMoeKernels.Header(spec.Buffers, spec.Written, GemmInts, 0));
        // With f16 inputs: smA, smB and an f32 smC. With f32 inputs one array holds A (from 0) and B (from bOff), and
        // the result half-tile reuses it from 0 once the slab loop is done, so f32 K = 16 fits 16 KB.
        string smA = "smA", smB = "smB", smC = "smC";
        int bOff = 0;
        if (s.Fp16Inputs)
        {
            sb.Append("var<workgroup> smA: array<f16, ").Append(64 * ks).Append(">;\n");
            sb.Append("var<workgroup> smB: array<f16, ").Append(64 * ks).Append(">;\n");
            sb.Append("var<workgroup> smC: array<f32, 2048>;\n");
        }
        else
        {
            smA = smB = smC = "smAB";
            bOff = 64 * ks;
            sb.Append("var<workgroup> smAB: array<f32, ").Append(2 * 64 * ks).Append(">;\n");
        }
        string BOff(string index) => bOff == 0 ? index : I(bOff) + " + " + index;
        sb.Append(@"var<workgroup> wgStart: i32;
var<workgroup> wgEnd: i32;
fn first_group_past(row: i32) -> i32 {
    var lo = 0;
    var hi = pm.G;
    loop {
        if (lo >= hi) { break; }
        let mid = (lo + hi) / 2;
        if (i32(ends[mid]) > row) { hi = mid; } else { lo = mid + 1; }
    }
    return lo;
}
@compute @workgroup_size(256)
fn ").Append(entryPoint).Append(@"(@builtin(local_invocation_index) lidx: u32, @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(subgroup_id) sgid: u32, @builtin(num_subgroups) nsg: u32) {
    let tid = i32(lidx);
    let grp = i32(wid.x);
    let F2 = 2 * pm.F;
    let t = grp + pm.tileBase;
    let rt = t / pm.tilesN;
    let ct = t - rt * pm.tilesN;
    let row0 = rt * 64;
    let col0 = ct * 64;
    let rowHi = min(row0 + 64, pm.M);
    var acc: array<").Append(result).Append(", ").Append(perSg).Append(@">;
    if (tid == 0) { wgStart = first_group_past(row0); }
    var g = workgroupUniformLoad(&wgStart);
    loop {
        if (g >= pm.G) { break; }
        if (tid == 0) {
            var s0 = 0;
            if (g > 0) { s0 = i32(ends[g - 1]); }
            wgStart = s0;
            wgEnd = i32(ends[g]);
        }
        let gs = workgroupUniformLoad(&wgStart);
        let ge = workgroupUniformLoad(&wgEnd);
        if (gs >= rowHi) { break; }
        let r0 = max(gs, row0);
        let r1 = min(ge, rowHi);
        if (r1 > r0) {
            for (var i = 0u; i < ").Append(perSg).Append("u; i = i + 1u) { acc[i] = ").Append(result).Append(@"(); }
            for (var k0 = 0; k0 < pm.Kd; k0 = k0 + ").Append(ks).Append(@") {
                for (var q = 0; q < ").Append(64 * ks / 256).Append(@"; q = q + 1) {
                    let idx = tid + q * 256;
                    let ar = idx / ").Append(ks).Append(@";
                    let ak = idx - ar * ").Append(ks).Append(@";
                    let arow = row0 + ar;
                    let acol = k0 + ak;
                    var av = 0.0;
                    if (arow >= r0 && arow < r1 && acol < pm.Kd) { av = ").Append(ops.LoadA).Append(@"; }
                    ").Append(smA).Append("[ar * ").Append(ks).Append(" + ak] = ").Append(t).Append(@"(av);
                    ").Append(ops.TransposedB
                        ? "let bc = idx / " + I(ks) + "; let bk = idx - bc * " + I(ks) + ";"
                        : "let bk = idx / 64; let bc = idx - bk * 64;").Append(@"
                    let bcol = col0 + bc;
                    let brow = k0 + bk;
                    var bv = 0.0;
                    if (bcol < pm.N && brow < pm.Kd) { bv = ").Append(ops.LoadB).Append(@"; }
                    ").Append(smB).Append("[").Append(BOff("bk * 64 + bc")).Append("] = ").Append(t).Append(@"(bv);
                }
                workgroupBarrier();
                for (var kk = 0u; kk < ").Append(ks).Append("u; kk = kk + ").Append(s.K).Append("u) {");
        sb.Append(Owned(@"
                    let l = " + Load(left, smA, "br * " + I(s.M * ks) + "u + kk", I(ks) + "u") + @";
                    let r = " + Load(right, smB, (bOff == 0 ? "" : I(bOff) + "u + ") + "kk * 64u + bcb * " + I(s.N) + "u", "64u") + @";
                    acc[i] = subgroupMatrixMultiplyAccumulate(l, r, acc[i]);"));
        sb.Append(@"
                }
                workgroupBarrier();
            }
            for (var sp = 0; sp < 2; sp = sp + 1) {");
        sb.Append(Owned(@"
                    let rr0 = i32(br * " + I(s.M) + @"u) - sp * 32;
                    if (rr0 >= 0 && rr0 < 32) {
                        " + Store(smC, "u32(rr0) * 64u + bcb * " + I(s.N) + "u", "acc[i]", "64u") + @"
                    }"));
        sb.Append(@"
                workgroupBarrier();
                for (var q = 0; q < 8; q = q + 1) {
                    let idx = tid + q * 256;
                    let rr = idx / 64;
                    let cc = idx - rr * 64;
                    let row = row0 + sp * 32 + rr;
                    let col = col0 + cc;
                    if (row >= r0 && row < r1 && col < pm.N) {
                        let v = " + smC + @"[rr * 64 + cc];
                        ").Append(ops.Store).Append(@"
                    }
                }
                workgroupBarrier();
            }
        }
        g = g + 1;
    }
}
");
        return sb.ToString();
    }

    private static readonly string[] GemmInts = { "M", "N", "Kd", "G", "tilesN", "tileBase", "TOPK", "F" };
}
