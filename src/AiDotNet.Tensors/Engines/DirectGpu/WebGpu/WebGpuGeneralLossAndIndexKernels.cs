#if NET7_0_OR_GREATER
// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

/// <summary>
/// WGSL compute shaders for fused soft-target softmax cross-entropy, mean-squared-error loss,
/// class-index gather/scatter, and float-ID embedding lookup/backward.
/// Every shader uses a 16-byte uniform Params struct (4 i32 words) and uniform-control-flow workgroup barriers.
/// </summary>
internal static class WebGpuGeneralLossAndIndexKernels
{
    public const int GroupSize = 256;
    public const int UniformWords = 4;

    private const string ParamsDecl = "struct Params { a: i32, b: i32, c: i32, d: i32, }";

    private const string IndexHelpers = @"
fn gli_idx(f: f32, bound: i32) -> i32 {
    let bits = bitcast<u32>(f);
    if ((bits & 0x7fffffffu) > 0x7f800000u || f < -0.5 || f >= 2147483520.0) {
        return -1;
    }
    let idx = i32(round(f));
    return select(-1, idx, idx >= 0 && idx < bound);
}

fn gli_id(f: f32) -> i32 {
    let bits = bitcast<u32>(f);
    if ((bits & 0x7fffffffu) > 0x7f800000u || f < -0.5 || f >= 2147483520.0) {
        return -1;
    }
    return i32(round(f));
}
";

    private static readonly string SoftmaxXentRowsSource = @"
@group(0) @binding(0) var<storage, read> z_buf: array<f32>;
@group(0) @binding(1) var<storage, read> t_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> st_buf: array<f32>;
" + ParamsDecl + @"
@group(0) @binding(3) var<uniform> pm: Params;
var<workgroup> sm: array<f32, 256>;
@compute @workgroup_size(256)
fn softmax_xent_rows(
    @builtin(local_invocation_id) lidv: vec3<u32>,
    @builtin(workgroup_id) widv: vec3<u32>,
    @builtin(num_workgroups) nwgv: vec3<u32>) {
    let tid = lidv.x;
    let grp = tid >> 5u;
    let lane = tid & 31u;
    let baseSlot = grp << 5u;
    let rows = pm.a;
    let cols = pm.b;
    let totalGroups = (rows + 7) >> 3;
    // A constant -inf bitcast is a shader-creation error in Tint; route the bits through a var.
    var negInfBits = 0xff800000u;
    let negInf = bitcast<f32>(negInfBits);

    for (var g = i32(widv.x); g < totalGroups; g = g + i32(nwgv.x)) {
        let row = (g << 3) + i32(grp);
        let isRowValid = row < rows;
        let rowOff = select(0u, u32(row) * u32(cols), isRowValid);

        var m = negInf;
        if (isRowValid) {
            for (var c = i32(lane); c < cols; c = c + 32) {
                m = max(m, z_buf[rowOff + u32(c)]);
            }
        }
        sm[tid] = m;
        workgroupBarrier();
        for (var o = 16u; o > 0u; o = o >> 1u) {
            if (lane < o) { sm[tid] = max(sm[tid], sm[tid + o]); }
            workgroupBarrier();
        }
        let rowMax = sm[baseSlot];
        workgroupBarrier();

        var s = 0.0;
        if (isRowValid) {
            for (var c = i32(lane); c < cols; c = c + 32) {
                s = s + exp(z_buf[rowOff + u32(c)] - rowMax);
            }
        }
        sm[tid] = s;
        workgroupBarrier();
        for (var o = 16u; o > 0u; o = o >> 1u) {
            if (lane < o) { sm[tid] = sm[tid] + sm[tid + o]; }
            workgroupBarrier();
        }
        let logS = log(sm[baseSlot]);
        let invS = 1.0 / sm[baseSlot];
        workgroupBarrier();

        var tsum = 0.0;
        var dotv = 0.0;
        var mass = 0.0;
        if (isRowValid) {
            for (var c = i32(lane); c < cols; c = c + 32) {
                let tv = t_buf[rowOff + u32(c)];
                tsum = tsum + tv;
                if (tv != 0.0) { dotv = dotv + tv * ((z_buf[rowOff + u32(c)] - rowMax) - logS); }
                mass = mass + abs(tv);
            }
        }
        sm[tid] = tsum;
        workgroupBarrier();
        for (var o = 16u; o > 0u; o = o >> 1u) {
            if (lane < o) { sm[tid] = sm[tid] + sm[tid + o]; }
            workgroupBarrier();
        }
        let rowSum = sm[baseSlot];
        workgroupBarrier();

        sm[tid] = dotv;
        workgroupBarrier();
        for (var o = 16u; o > 0u; o = o >> 1u) {
            if (lane < o) { sm[tid] = sm[tid] + sm[tid + o]; }
            workgroupBarrier();
        }
        let rowDot = sm[baseSlot];
        workgroupBarrier();

        sm[tid] = mass;
        workgroupBarrier();
        for (var o = 16u; o > 0u; o = o >> 1u) {
            if (lane < o) { sm[tid] = sm[tid] + sm[tid + o]; }
            workgroupBarrier();
        }
        let rowMass = sm[baseSlot];
        workgroupBarrier();

        if (isRowValid && lane == 0u) {
            let ur = u32(row);
            let urows = u32(rows);
            st_buf[ur] = rowMax;
            st_buf[urows + ur] = select(0.0, rowSum * invS, rowMass > 0.0);
            st_buf[2u * urows + ur] = rowDot;
            st_buf[3u * urows + ur] = select(0.0, 1.0, rowMass > 0.0);
        }
    }
}
";

    private static readonly string SoftmaxXentTotalSource = @"
@group(0) @binding(0) var<storage, read> st_buf: array<f32>;
@group(0) @binding(1) var<storage, read_write> loss_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> cnt_buf: array<f32>;
" + ParamsDecl + @"
@group(0) @binding(3) var<uniform> pm: Params;
var<workgroup> sd: array<f32, 256>;
var<workgroup> ss: array<f32, 256>;
@compute @workgroup_size(256)
fn softmax_xent_total(@builtin(local_invocation_id) lidv: vec3<u32>) {
    let tid = lidv.x;
    let urows = u32(pm.a);
    var d = 0.0;
    var s = 0.0;
    for (var r = tid; r < urows; r = r + 256u) {
        d = d + st_buf[2u * urows + r];
        s = s + st_buf[3u * urows + r];
    }
    sd[tid] = d;
    ss[tid] = s;
    workgroupBarrier();
    for (var w = 128u; w > 0u; w = w >> 1u) {
        if (tid < w) {
            sd[tid] = sd[tid] + sd[tid + w];
            ss[tid] = ss[tid] + ss[tid + w];
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        let cnt = max(ss[0], 1.0);
        cnt_buf[0] = cnt;
        loss_buf[0] = -(sd[0] / cnt);
    }
}
";

    private static readonly string SoftmaxXentBackwardSource = @"
@group(0) @binding(0) var<storage, read> z_buf: array<f32>;
@group(0) @binding(1) var<storage, read> t_buf: array<f32>;
@group(0) @binding(2) var<storage, read> st_buf: array<f32>;
@group(0) @binding(3) var<storage, read> cnt_buf: array<f32>;
@group(0) @binding(4) var<storage, read> go_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> dz_buf: array<f32>;
" + ParamsDecl + @"
@group(0) @binding(6) var<uniform> pm: Params;
@compute @workgroup_size(256)
fn softmax_xent_backward(
    @builtin(global_invocation_id) gidv: vec3<u32>,
    @builtin(num_workgroups) nwgv: vec3<u32>) {
    let urows = u32(pm.a);
    let ucols = u32(pm.b);
    let addFlag = pm.c;
    let n = urows * ucols;
    let stride = nwgv.x * 256u;
    let g = go_buf[0] / cnt_buf[0];
    for (var i = gidv.x; i < n; i = i + stride) {
        let row = i / ucols;
        let w = st_buf[urows + row];
        let v = g * (select(0.0, exp(z_buf[i] - st_buf[row]) * w, w != 0.0) - t_buf[i]);
        dz_buf[i] = select(v, dz_buf[i] + v, addFlag != 0);
    }
}
";

    private static readonly string MseLossMeanSource = @"
@group(0) @binding(0) var<storage, read> p_buf: array<f32>;
@group(0) @binding(1) var<storage, read> y_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> loss_buf: array<f32>;
" + ParamsDecl + @"
@group(0) @binding(3) var<uniform> pm: Params;
var<workgroup> sm: array<f32, 256>;
@compute @workgroup_size(256)
fn mse_loss_mean(@builtin(local_invocation_id) lidv: vec3<u32>) {
    let tid = lidv.x;
    let n = u32(pm.a);
    var sum = 0.0;
    for (var i = tid; i < n; i = i + 256u) {
        let d = p_buf[i] - y_buf[i];
        sum = sum + d * d;
    }
    sm[tid] = sum;
    workgroupBarrier();
    for (var w = 128u; w > 0u; w = w >> 1u) {
        if (tid < w) { sm[tid] = sm[tid] + sm[tid + w]; }
        workgroupBarrier();
    }
    if (tid == 0u) {
        loss_buf[0] = sm[0] / f32(pm.a);
    }
}
";

    private static readonly string MseLossBackwardSource = @"
@group(0) @binding(0) var<storage, read> p_buf: array<f32>;
@group(0) @binding(1) var<storage, read> y_buf: array<f32>;
@group(0) @binding(2) var<storage, read> go_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> dp_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> dy_buf: array<f32>;
" + ParamsDecl + @"
@group(0) @binding(5) var<uniform> pm: Params;
@compute @workgroup_size(256)
fn mse_loss_backward_fused(
    @builtin(global_invocation_id) gidv: vec3<u32>,
    @builtin(num_workgroups) nwgv: vec3<u32>) {
    let n = u32(pm.a);
    let hasDy = pm.b;
    let stride = nwgv.x * 256u;
    let scale = 2.0 * go_buf[0] / f32(pm.a);
    for (var i = gidv.x; i < n; i = i + stride) {
        let g = scale * (p_buf[i] - y_buf[i]);
        dp_buf[i] = g;
        if (hasDy != 0) { dy_buf[i] = -g; }
    }
}
";

    private static readonly string GatherClassValuesSource = @"
@group(0) @binding(0) var<storage, read> v_buf: array<f32>;
@group(0) @binding(1) var<storage, read> cls_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
" + ParamsDecl + @"
@group(0) @binding(3) var<uniform> pm: Params;
" + IndexHelpers + @"
@compute @workgroup_size(256)
fn gather_class_values(
    @builtin(global_invocation_id) gidv: vec3<u32>,
    @builtin(num_workgroups) nwgv: vec3<u32>) {
    let urows = u32(pm.a);
    let ucls = u32(pm.b);
    let stride = nwgv.x * 256u;
    for (var r = gidv.x; r < urows; r = r + stride) {
        let c = gli_idx(cls_buf[r], pm.b);
        if (c >= 0) {
            out_buf[r] = v_buf[r * ucls + u32(c)];
        } else {
            out_buf[r] = 0.0;
        }
    }
}
";

    private static readonly string ScatterClassGradSource = @"
@group(0) @binding(0) var<storage, read> go_buf: array<f32>;
@group(0) @binding(1) var<storage, read> cls_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> g_buf: array<f32>;
" + ParamsDecl + @"
@group(0) @binding(3) var<uniform> pm: Params;
" + IndexHelpers + @"
@compute @workgroup_size(256)
fn scatter_class_grad(
    @builtin(global_invocation_id) gidv: vec3<u32>,
    @builtin(num_workgroups) nwgv: vec3<u32>) {
    let ucls = u32(pm.b);
    let total = u32(pm.a) * ucls;
    let stride = nwgv.x * 256u;
    for (var i = gidv.x; i < total; i = i + stride) {
        let r = i / ucls;
        let c = i32(i - r * ucls);
        let t = gli_idx(cls_buf[r], pm.b);
        g_buf[i] = select(0.0, go_buf[r], t == c);
    }
}
";

    private static readonly string EmbeddingForwardFloatIdsSource = @"
@group(0) @binding(0) var<storage, read> ids_buf: array<f32>;
@group(0) @binding(1) var<storage, read> tbl_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
" + ParamsDecl + @"
@group(0) @binding(3) var<uniform> pm: Params;
" + IndexHelpers + @"
@compute @workgroup_size(256)
fn embedding_forward_float_ids(
    @builtin(global_invocation_id) gidv: vec3<u32>,
    @builtin(num_workgroups) nwgv: vec3<u32>) {
    let udim = u32(pm.b);
    let total = u32(pm.a) * udim;
    let stride = nwgv.x * 256u;
    for (var i = gidv.x; i < total; i = i + stride) {
        let row = i / udim;
        let d = i - row * udim;
        let id = gli_idx(ids_buf[row], pm.c);
        if (id >= 0) {
            out_buf[i] = tbl_buf[u32(id) * udim + d];
        } else {
            out_buf[i] = 0.0;
        }
    }
}
";

    private static readonly string EmbeddingBackwardFloatIdsSource = @"
@group(0) @binding(0) var<storage, read> go_buf: array<f32>;
@group(0) @binding(1) var<storage, read> ids_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> gt_buf: array<atomic<u32>>;
" + ParamsDecl + @"
@group(0) @binding(3) var<uniform> pm: Params;
" + IndexHelpers + @"
@compute @workgroup_size(256)
fn embedding_backward_float_ids(
    @builtin(global_invocation_id) gidv: vec3<u32>,
    @builtin(num_workgroups) nwgv: vec3<u32>) {
    let udim = u32(pm.b);
    let total = u32(pm.a) * udim;
    let stride = nwgv.x * 256u;
    for (var i = gidv.x; i < total; i = i + stride) {
        let row = i / udim;
        let d = i - row * udim;
        let id = gli_idx(ids_buf[row], pm.c);
        if (id >= 0) {
            let dst = u32(id) * udim + d;
            let val = go_buf[i];
            var expected = atomicLoad(&gt_buf[dst]);
            loop {
                let desired = bitcast<u32>(bitcast<f32>(expected) + val);
                let res = atomicCompareExchangeWeak(&gt_buf[dst], expected, desired);
                if (res.exchanged) { break; }
                expected = res.old_value;
            }
        }
    }
}
";

    // Deterministic float-ID embedding backward, pass 1: bitonic-sort positions by (id, position) into
    // perm = lnk_buf[2N, 2N + P) (P = next power of two >= N), then link each id's run. O(N log^2 N) rather than an
    // all-pairs scan; positions are distinct, so the order is total and deterministic.
    private static readonly string EmbeddingFloatIdsSortInitSource = @"
@group(0) @binding(0) var<storage, read_write> lnk_buf: array<i32>;
" + ParamsDecl + @"
@group(0) @binding(1) var<uniform> pm: Params;
@compute @workgroup_size(256)
fn embedding_float_ids_sort_init(
    @builtin(global_invocation_id) gidv: vec3<u32>,
    @builtin(num_workgroups) nwgv: vec3<u32>) {
    let permBase = 2u * u32(pm.a);
    let p = u32(pm.b);
    let stride = nwgv.x * 256u;
    for (var s = gidv.x; s < p; s = s + stride) {
        lnk_buf[permBase + s] = i32(s);
    }
}
";

    // One bitonic compare-exchange step (a = N, b = P, c = j, d = k); each pair is owned by its lower slot. Padding
    // slots (pos >= N) sort after every real slot.
    private static readonly string EmbeddingFloatIdsSortStepSource = @"
@group(0) @binding(0) var<storage, read> ids_buf: array<f32>;
@group(0) @binding(1) var<storage, read_write> lnk_buf: array<i32>;
" + ParamsDecl + @"
@group(0) @binding(2) var<uniform> pm: Params;
" + IndexHelpers + @"
fn sort_before(a: i32, b: i32) -> bool {
    let padA = a >= pm.a;
    let padB = b >= pm.a;
    if (padA != padB) { return padB; }
    if (!padA) {
        let ia = gli_id(ids_buf[u32(a)]);
        let ib = gli_id(ids_buf[u32(b)]);
        if (ia != ib) { return ia < ib; }
    }
    return a < b;
}
@compute @workgroup_size(256)
fn embedding_float_ids_sort_step(
    @builtin(global_invocation_id) gidv: vec3<u32>,
    @builtin(num_workgroups) nwgv: vec3<u32>) {
    let permBase = 2u * u32(pm.a);
    let p = u32(pm.b);
    let uj = u32(pm.c);
    let uk = u32(pm.d);
    let stride = nwgv.x * 256u;
    for (var t = gidv.x; t < p; t = t + stride) {
        let partner = t ^ uj;
        if (partner <= t) { continue; }
        let a = lnk_buf[permBase + t];
        let b = lnk_buf[permBase + partner];
        var doSwap = false;
        if ((t & uk) == 0u) { doSwap = sort_before(b, a); } else { doSwap = sort_before(a, b); }
        if (doSwap) {
            lnk_buf[permBase + t] = b;
            lnk_buf[permBase + partner] = a;
        }
    }
}
";

    // links[i] = next position with i's id (or -1); links[N + i] = 1 when i is the id's first position.
    private static readonly string EmbeddingFloatIdsLinksFromSortedSource = @"
@group(0) @binding(0) var<storage, read> ids_buf: array<f32>;
@group(0) @binding(1) var<storage, read_write> lnk_buf: array<i32>;
" + ParamsDecl + @"
@group(0) @binding(2) var<uniform> pm: Params;
" + IndexHelpers + @"
@compute @workgroup_size(256)
fn embedding_float_ids_links_from_sorted(
    @builtin(global_invocation_id) gidv: vec3<u32>,
    @builtin(num_workgroups) nwgv: vec3<u32>) {
    let n = u32(pm.a);
    let permBase = 2u * n;
    let stride = nwgv.x * 256u;
    for (var s = gidv.x; s < n; s = s + stride) {
        let i = u32(lnk_buf[permBase + s]);
        let id = gli_id(ids_buf[i]);
        var nextPos = -1;
        if (s + 1u < n) {
            let cand = lnk_buf[permBase + s + 1u];
            if (gli_id(ids_buf[u32(cand)]) == id) { nextPos = cand; }
        }
        var firstFlag = 1;
        if (s > 0u) {
            if (gli_id(ids_buf[u32(lnk_buf[permBase + s - 1u])]) == id) { firstFlag = 0; }
        }
        lnk_buf[i] = nextPos;
        lnk_buf[n + i] = firstFlag;
    }
}
";

    private static readonly string EmbeddingBackwardFloatIdsDetSource = @"
@group(0) @binding(0) var<storage, read> go_buf: array<f32>;
@group(0) @binding(1) var<storage, read> ids_buf: array<f32>;
@group(0) @binding(2) var<storage, read> lnk_buf: array<i32>;
@group(0) @binding(3) var<storage, read_write> gt_buf: array<f32>;
" + ParamsDecl + @"
@group(0) @binding(4) var<uniform> pm: Params;
" + IndexHelpers + @"
@compute @workgroup_size(256)
fn embedding_backward_float_ids_det(
    @builtin(global_invocation_id) gidv: vec3<u32>,
    @builtin(num_workgroups) nwgv: vec3<u32>) {
    let n = u32(pm.a);
    let udim = u32(pm.b);
    let total = n * udim;
    let stride = nwgv.x * 256u;
    for (var t = gidv.x; t < total; t = t + stride) {
        let i = t / udim;
        let d = t - i * udim;
        if (lnk_buf[n + i] == 0) { continue; }
        let id = gli_idx(ids_buf[i], pm.c);
        if (id < 0) { continue; }
        var sum = 0.0;
        var j = i32(i);
        while (j >= 0) {
            sum = sum + go_buf[u32(j) * udim + d];
            j = lnk_buf[u32(j)];
        }
        gt_buf[u32(id) * udim + d] = sum;
    }
}
";

    internal static string[] GetKernelNames() => new[]
    {
        "softmax_xent_rows",
        "softmax_xent_total",
        "softmax_xent_backward",
        "mse_loss_mean",
        "mse_loss_backward_fused",
        "gather_class_values",
        "scatter_class_grad",
        "embedding_forward_float_ids",
        "embedding_backward_float_ids",
        "embedding_float_ids_sort_init",
        "embedding_float_ids_sort_step",
        "embedding_float_ids_links_from_sorted",
        "embedding_backward_float_ids_det",
    };

    internal static string SourceFor(string name) => name switch
    {
        "softmax_xent_rows" => SoftmaxXentRowsSource,
        "softmax_xent_total" => SoftmaxXentTotalSource,
        "softmax_xent_backward" => SoftmaxXentBackwardSource,
        "mse_loss_mean" => MseLossMeanSource,
        "mse_loss_backward_fused" => MseLossBackwardSource,
        "gather_class_values" => GatherClassValuesSource,
        "scatter_class_grad" => ScatterClassGradSource,
        "embedding_forward_float_ids" => EmbeddingForwardFloatIdsSource,
        "embedding_backward_float_ids" => EmbeddingBackwardFloatIdsSource,
        "embedding_float_ids_sort_init" => EmbeddingFloatIdsSortInitSource,
        "embedding_float_ids_sort_step" => EmbeddingFloatIdsSortStepSource,
        "embedding_float_ids_links_from_sorted" => EmbeddingFloatIdsLinksFromSortedSource,
        "embedding_backward_float_ids_det" => EmbeddingBackwardFloatIdsDetSource,
        _ => throw new System.Collections.Generic.KeyNotFoundException(name),
    };
}
#endif
