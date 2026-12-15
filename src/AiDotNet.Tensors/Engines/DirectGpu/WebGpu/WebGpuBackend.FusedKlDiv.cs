#if NET7_0_OR_GREATER
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

public sealed partial class WebGpuBackend : IFusedKlDivLossBackend
{
    private const string FusedKlDivSource = @"
struct KlDivParams {
    size: u32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
}

@group(0) @binding(0) var<uniform> kl_params: KlDivParams;
@group(0) @binding(1) var<storage, read> kl_input: array<f32>;
@group(0) @binding(2) var<storage, read> kl_target: array<f32>;
@group(0) @binding(3) var<storage, read_write> kl_out: array<f32>;

var<workgroup> kl_sdata: array<f32, 256>;

@compute @workgroup_size(256)
fn kl_div_reduce_sum(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(num_workgroups) numWg: vec3<u32>) {
    let tid = lid.x;
    let stride = numWg.x * 256u;
    var sum: f32 = 0.0;
    var idx = wgid.x * 256u + tid;
    while (idx < kl_params.size) {
        let t = kl_target[idx];
        if (t > 0.0) {
            sum = sum + t * (log(t) - kl_input[idx]);
        }
        idx = idx + stride;
    }
    kl_sdata[tid] = sum;
    workgroupBarrier();
    var s: u32 = 128u;
    while (s > 0u) {
        if (tid < s) {
            kl_sdata[tid] = kl_sdata[tid] + kl_sdata[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (tid == 0u) {
        kl_out[wgid.x] = kl_sdata[0];
    }
}
";

    void IFusedKlDivLossBackend.KlDivLossMean(IGpuBuffer input, IGpuBuffer target, IGpuBuffer scalarOutput, int size)
    {
        if (size <= 0)
            throw new ArgumentOutOfRangeException(nameof(size), size, "Size must be positive.");

        const int localSize = 256;
        int gridSize = Math.Min((size + localSize - 1) / localSize, 1024);
        var uniforms = MakeUniform4(size, 0f, 0f, 0f);
        if (gridSize == 1)
        {
            Dispatch3BufferAsync("FusedKlDiv", FusedKlDivSource, "kl_div_reduce_sum",
                input, target, scalarOutput, uniforms, localSize).GetAwaiter().GetResult();
            Scale(scalarOutput, scalarOutput, 1.0f / size, 1);
            return;
        }

        using var partials = AllocateBuffer(gridSize);
        Dispatch3BufferAsync("FusedKlDiv", FusedKlDivSource, "kl_div_reduce_sum",
            input, target, partials, uniforms, gridSize * localSize).GetAwaiter().GetResult();
        SumAxis(partials, scalarOutput, outerSize: 1, reduceSize: gridSize);
        Scale(scalarOutput, scalarOutput, 1.0f / size, 1);
    }
}
#endif
