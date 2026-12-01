#if NET7_0_OR_GREATER
namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

public static class WebGpuRoiKernels
{
    public static string[] GetKernelNames() => new[]
    {
        "roi_align", "roi_pool", "ps_roi_align", "ps_roi_pool",
    };

    // a / b rounded as IEEE division on the CPU. WGSL's division may be off by a few ulps (some drivers compute
    // a * (1 / b)), and a floor or ceil of a bin edge then crosses an integer: 3.0 / 3.0 came back 0.99999994 on Dawn
    // and moved an RoIPool window a row up. The approximate quotient moves to whichever neighbour leaves the smallest
    // exact residual a - q * b (Dekker's split product, which needs no fma). The quotient of two floats is never a
    // midpoint between floats, so the nearest is unique. Non-positive or non-finite operands keep the plain quotient.
    private const string DivRn = @"
fn div_rn_split(x: f32) -> f32 { let c = 4097.0 * x; return c - (c - x); }
fn div_rn_residual(a: f32, b: f32, q: f32) -> f32 {
    let p = q * b;
    let qh = div_rn_split(q); let ql = q - qh;
    let bh = div_rn_split(b); let bl = b - bh;
    let e = ((qh * bh - p) + qh * bl + ql * bh) + ql * bl;
    return abs((a - p) - e);
}
fn div_rn(a: f32, b: f32) -> f32 {
    var q = a / b;
    if (!(a > 0.0) || !(b > 0.0) || !(q > 0.0) || q > 1e30) { return q; }
    for (var i = 0; i < 4; i = i + 1) {
        let r = div_rn_residual(a, b, q);
        let up = bitcast<f32>(bitcast<u32>(q) + 1u);
        let down = bitcast<f32>(bitcast<u32>(q) - 1u);
        if (div_rn_residual(a, b, up) < r) { q = up; }
        else if (div_rn_residual(a, b, down) < r) { q = down; }
        else { break; }
    }
    return q;
}
";

    public static string RoIAlign => DivRn + @"
@group(0) @binding(0) var<storage, read> input_ : array<f32>;
@group(0) @binding(1) var<storage, read> boxes : array<f32>;
@group(0) @binding(2) var<storage, read_write> output_ : array<f32>;
struct P {
    N: i32, C: i32, H: i32, W: i32, K: i32, outH: i32, outW: i32,
    spatialScale: f32, samplingRatio: i32, aligned: i32
};
@group(0) @binding(3) var<uniform> p : P;

fn bilinear_sample(planeBase: i32, y_in: f32, x_in: f32) -> f32 {
    var y = y_in; var x = x_in;
    if (p.H <= 0 || p.W <= 0) { return 0.0; }
    if (y < -1.0 || y > f32(p.H) || x < -1.0 || x > f32(p.W)) { return 0.0; }
    if (y <= 0.0) { y = 0.0; }
    if (x <= 0.0) { x = 0.0; }
    var y0 = i32(y);
    var x0 = i32(x);
    var y1 = select(y0 + 1, p.H - 1, y0 + 1 >= p.H);
    var x1 = select(x0 + 1, p.W - 1, x0 + 1 >= p.W);
    if (y0 >= p.H - 1) { y0 = p.H - 1; y1 = p.H - 1; y = f32(y0); }
    if (x0 >= p.W - 1) { x0 = p.W - 1; x1 = p.W - 1; x = f32(x0); }
    let ly = y - f32(y0); let lx = x - f32(x0);
    let hy = 1.0 - ly; let hx = 1.0 - lx;
    return hy * hx * input_[planeBase + y0 * p.W + x0]
         + hy * lx * input_[planeBase + y0 * p.W + x1]
         + ly * hx * input_[planeBase + y1 * p.W + x0]
         + ly * lx * input_[planeBase + y1 * p.W + x1];
}

@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id : vec3<u32>) {
    let gid = i32(id.x);
    let total = p.K * p.C * p.outH * p.outW;
    if (gid >= total) { return; }
    let pw = gid % p.outW; let t1 = gid / p.outW;
    let ph = t1 % p.outH; let t2 = t1 / p.outH;
    let c = t2 % p.C; let k = t2 / p.C;
    let n = i32(boxes[k * 5]);
    if (n < 0 || n >= p.N) { output_[gid] = 0.0; return; }
    var offset : f32 = 0.0;
    if (p.aligned != 0) { offset = 0.5; }
    let x1 = boxes[k * 5 + 1] * p.spatialScale - offset;
    let y1 = boxes[k * 5 + 2] * p.spatialScale - offset;
    let x2 = boxes[k * 5 + 3] * p.spatialScale - offset;
    let y2 = boxes[k * 5 + 4] * p.spatialScale - offset;
    var roiW = select(max(x2 - x1, 1.0), x2 - x1, p.aligned != 0);
    var roiH = select(max(y2 - y1, 1.0), y2 - y1, p.aligned != 0);
    let binH = div_rn(roiH, f32(p.outH));
    let binW = div_rn(roiW, f32(p.outW));
    let ry = select(i32(ceil(div_rn(roiH, f32(p.outH)))), p.samplingRatio, p.samplingRatio > 0);
    let rx = select(i32(ceil(div_rn(roiW, f32(p.outW)))), p.samplingRatio, p.samplingRatio > 0);
    // torchvision: an aligned RoI of zero or negative size has an empty sampling grid and averages to 0.
    let planeBase = (n * p.C + c) * p.H * p.W;
    var acc : f32 = 0.0;
    for (var iy : i32 = 0; iy < ry; iy = iy + 1) {
        let sy = y1 + f32(ph) * binH + (f32(iy) + 0.5) * binH / f32(ry);
        for (var ix : i32 = 0; ix < rx; ix = ix + 1) {
            let sx = x1 + f32(pw) * binW + (f32(ix) + 0.5) * binW / f32(rx);
            acc = acc + bilinear_sample(planeBase, sy, sx);
        }
    }
    output_[gid] = acc / f32(max(ry * rx, 1));
}
";

    public static string RoIPool => DivRn + @"
@group(0) @binding(0) var<storage, read> input_ : array<f32>;
@group(0) @binding(1) var<storage, read> boxes : array<f32>;
@group(0) @binding(2) var<storage, read_write> output_ : array<f32>;
struct P {
    N: i32, C: i32, H: i32, W: i32, K: i32, outH: i32, outW: i32, spatialScale: f32
};
@group(0) @binding(3) var<uniform> p : P;

// roundf: halves away from zero, as the CUDA/HIP/OpenCL/Metal kernels and the CpuEngine round box corners. WGSL's
// round() rounds a half to even. v - trunc(v) is exact, so no addition can carry a value just below a half up to it.
fn round_away(v: f32) -> i32 {
    let t = trunc(v);
    return i32(select(t, t + sign(v), abs(v - t) >= 0.5));
}

@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id : vec3<u32>) {
    let gid = i32(id.x);
    let total = p.K * p.C * p.outH * p.outW;
    if (gid >= total) { return; }
    let pw = gid % p.outW; let t1 = gid / p.outW;
    let ph = t1 % p.outH; let t2 = t1 / p.outH;
    let c = t2 % p.C; let k = t2 / p.C;
    let n = i32(boxes[k * 5]);
    if (n < 0 || n >= p.N) { output_[gid] = 0.0; return; }
    let x1 = round_away(boxes[k * 5 + 1] * p.spatialScale);
    let y1 = round_away(boxes[k * 5 + 2] * p.spatialScale);
    let x2 = round_away(boxes[k * 5 + 3] * p.spatialScale);
    let y2 = round_away(boxes[k * 5 + 4] * p.spatialScale);
    var roiW = x2 - x1 + 1; if (roiW < 1) { roiW = 1; }
    var roiH = y2 - y1 + 1; if (roiH < 1) { roiH = 1; }
    let binH = div_rn(f32(roiH), f32(p.outH));
    let binW = div_rn(f32(roiW), f32(p.outW));
    var hstart = i32(floor(f32(ph) * binH)) + y1;
    var hend = i32(ceil(f32(ph + 1) * binH)) + y1;
    var wstart = i32(floor(f32(pw) * binW)) + x1;
    var wend = i32(ceil(f32(pw + 1) * binW)) + x1;
    if (hstart < 0) { hstart = 0; } if (hstart > p.H) { hstart = p.H; }
    if (hend < 0) { hend = 0; } if (hend > p.H) { hend = p.H; }
    if (wstart < 0) { wstart = 0; } if (wstart > p.W) { wstart = p.W; }
    if (wend < 0) { wend = 0; } if (wend > p.W) { wend = p.W; }
    let planeBase = (n * p.C + c) * p.H * p.W;
    if (hend <= hstart || wend <= wstart) { output_[gid] = 0.0; return; }
    var best : f32 = -3.402823466e+38;
    for (var yy : i32 = hstart; yy < hend; yy = yy + 1) {
        for (var xx : i32 = wstart; xx < wend; xx = xx + 1) {
            let v = input_[planeBase + yy * p.W + xx];
            if (v > best) { best = v; }
        }
    }
    output_[gid] = best;
}
";

    public static string PsRoIAlign => DivRn + @"
@group(0) @binding(0) var<storage, read> input_ : array<f32>;
@group(0) @binding(1) var<storage, read> boxes : array<f32>;
@group(0) @binding(2) var<storage, read_write> output_ : array<f32>;
struct P {
    N: i32, C: i32, H: i32, W: i32, K: i32, outH: i32, outW: i32, outputChannels: i32,
    spatialScale: f32, samplingRatio: i32
};
@group(0) @binding(3) var<uniform> p : P;

fn ps_bilinear_sample(planeBase: i32, y_in: f32, x_in: f32) -> f32 {
    var y = y_in; var x = x_in;
    if (p.H <= 0 || p.W <= 0) { return 0.0; }
    if (y < -1.0 || y > f32(p.H) || x < -1.0 || x > f32(p.W)) { return 0.0; }
    if (y <= 0.0) { y = 0.0; }
    if (x <= 0.0) { x = 0.0; }
    var y0 = i32(y);
    var x0 = i32(x);
    var y1 = select(y0 + 1, p.H - 1, y0 + 1 >= p.H);
    var x1 = select(x0 + 1, p.W - 1, x0 + 1 >= p.W);
    if (y0 >= p.H - 1) { y0 = p.H - 1; y1 = p.H - 1; y = f32(y0); }
    if (x0 >= p.W - 1) { x0 = p.W - 1; x1 = p.W - 1; x = f32(x0); }
    let ly = y - f32(y0); let lx = x - f32(x0);
    let hy = 1.0 - ly; let hx = 1.0 - lx;
    return hy * hx * input_[planeBase + y0 * p.W + x0]
         + hy * lx * input_[planeBase + y0 * p.W + x1]
         + ly * hx * input_[planeBase + y1 * p.W + x0]
         + ly * lx * input_[planeBase + y1 * p.W + x1];
}

@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id : vec3<u32>) {
    let gid = i32(id.x);
    let total = p.K * p.outputChannels * p.outH * p.outW;
    if (gid >= total) { return; }
    let pw = gid % p.outW; let t1 = gid / p.outW;
    let ph = t1 % p.outH; let t2 = t1 / p.outH;
    let co = t2 % p.outputChannels; let k = t2 / p.outputChannels;
    let n = i32(boxes[k * 5]);
    if (n < 0 || n >= p.N) { output_[gid] = 0.0; return; }
    let x1 = boxes[k * 5 + 1] * p.spatialScale;
    let y1 = boxes[k * 5 + 2] * p.spatialScale;
    let x2 = boxes[k * 5 + 3] * p.spatialScale;
    let y2 = boxes[k * 5 + 4] * p.spatialScale;
    let roiW = max(x2 - x1, 0.1);
    let roiH = max(y2 - y1, 0.1);
    let binH = div_rn(roiH, f32(p.outH));
    let binW = div_rn(roiW, f32(p.outW));
    var ry = select(i32(ceil(div_rn(roiH, f32(p.outH)))), p.samplingRatio, p.samplingRatio > 0);
    var rx = select(i32(ceil(div_rn(roiW, f32(p.outW)))), p.samplingRatio, p.samplingRatio > 0);
    if (ry < 1) { ry = 1; }
    if (rx < 1) { rx = 1; }
    let c = (co * p.outH + ph) * p.outW + pw;
    if (c >= p.C) { output_[gid] = 0.0; return; }
    let planeBase = (n * p.C + c) * p.H * p.W;
    var acc : f32 = 0.0;
    for (var iy : i32 = 0; iy < ry; iy = iy + 1) {
        let sy = y1 + f32(ph) * binH + (f32(iy) + 0.5) * binH / f32(ry);
        for (var ix : i32 = 0; ix < rx; ix = ix + 1) {
            let sx = x1 + f32(pw) * binW + (f32(ix) + 0.5) * binW / f32(rx);
            acc = acc + ps_bilinear_sample(planeBase, sy, sx);
        }
    }
    output_[gid] = acc / f32(ry * rx);
}
";

    public static string PsRoIPool => DivRn + @"
@group(0) @binding(0) var<storage, read> input_ : array<f32>;
@group(0) @binding(1) var<storage, read> boxes : array<f32>;
@group(0) @binding(2) var<storage, read_write> output_ : array<f32>;
struct P {
    N: i32, C: i32, H: i32, W: i32, K: i32, outH: i32, outW: i32, outputChannels: i32,
    spatialScale: f32
};
@group(0) @binding(3) var<uniform> p : P;

@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id : vec3<u32>) {
    let gid = i32(id.x);
    let total = p.K * p.outputChannels * p.outH * p.outW;
    if (gid >= total) { return; }
    let pw = gid % p.outW; let t1 = gid / p.outW;
    let ph = t1 % p.outH; let t2 = t1 / p.outH;
    let co = t2 % p.outputChannels; let k = t2 / p.outputChannels;
    let n = i32(boxes[k * 5]);
    if (n < 0 || n >= p.N) { output_[gid] = 0.0; return; }
    let x1 = boxes[k * 5 + 1] * p.spatialScale;
    let y1 = boxes[k * 5 + 2] * p.spatialScale;
    let x2 = boxes[k * 5 + 3] * p.spatialScale;
    let y2 = boxes[k * 5 + 4] * p.spatialScale;
    let binH = div_rn(max(y2 - y1, 0.1), f32(p.outH));
    let binW = div_rn(max(x2 - x1, 0.1), f32(p.outW));
    let c = (co * p.outH + ph) * p.outW + pw;
    var hs = i32(max(0.0, floor(y1 + f32(ph) * binH)));
    var he = i32(min(f32(p.H), ceil(y1 + f32(ph + 1) * binH)));
    var ws = i32(max(0.0, floor(x1 + f32(pw) * binW)));
    var we = i32(min(f32(p.W), ceil(x1 + f32(pw + 1) * binW)));
    let planeBase = (n * p.C + c) * p.H * p.W;
    var acc : f32 = 0.0; var cnt : i32 = 0;
    for (var yy : i32 = hs; yy < he; yy = yy + 1) {
        for (var xx : i32 = ws; xx < we; xx = xx + 1) {
            acc = acc + input_[planeBase + yy * p.W + xx];
            cnt = cnt + 1;
        }
    }
    if (cnt > 0) { output_[gid] = acc / f32(cnt); } else { output_[gid] = 0.0; }
}
";
}
#endif
