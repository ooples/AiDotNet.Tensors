// Copyright (c) CrowdTrainer LLC. All rights reserved.
#if NET7_0_OR_GREATER
namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

internal static partial class WebGpuBatchExecutionKernels
{
    // The WGSL port of BatchExecutionCudaKernels.FastWalshHadamardSource.
    internal static readonly string FastWalshHadamardStage = Shader(new[] { "rw:data" },
        "outer: i32, axisLen: i32, inner: i32, blockSize: i32, h: i32, scale: f32", Main + @"
    let halfAxis = p.axisLen / 2;
    if (i >= p.outer * halfAxis * p.inner) { return; }
    let s = i % p.inner; let rest = i / p.inner; let pair = rest % halfAxis; let o = rest / halfAxis;
    let halfBlock = p.blockSize / 2; let blk = pair / halfBlock; let q = pair % halfBlock;
    let a = blk * p.blockSize + (q / p.h) * 2 * p.h + (q % p.h);
    let ia = (o * p.axisLen + a) * p.inner + s; let ib = ia + p.h * p.inner;
    let u = data[ia]; let v = data[ib];
    data[ia] = (u + v) * p.scale; data[ib] = (u - v) * p.scale;
}");

    internal const string FastWalshHadamardFusedInPlaceName = "bx_fwht_fused_block_in_place";

    // The WGSL port of BatchExecutionCudaKernels.FastWalshHadamardFusedBlockSource: one 256-lane workgroup per block,
    // every stage in workgroup memory. WebGPU never binds one buffer twice with a write, so the in-place transform has
    // its own single-binding module.
    internal static readonly string FastWalshHadamardFused = Shader(new[] { "r:x", "rw:y" },
        "numBlocks: i32, blockSize: i32, scale: f32", @"
var<workgroup> fwhtTile: array<f32, 512>;
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) lane3: vec3<u32>) {
    let blk = i32(group.x); let lane = i32(lane3.x);
    // A folded dispatch keeps workgroup_id flat; its surplus groups leave together, so barriers stay uniform.
    if (blk >= p.numBlocks) { return; }
    let halfBlock = p.blockSize / 2; let baseIdx = blk * p.blockSize;
    for (var j = lane; j < p.blockSize; j += 256) { fwhtTile[j] = x[baseIdx + j]; }
    workgroupBarrier();
    for (var h = 1; h < halfBlock; h = h * 2) {
        for (var q = lane; q < halfBlock; q += 256) {
            let a = (q / h) * 2 * h + (q % h); let b = a + h;
            let u = fwhtTile[a]; let v = fwhtTile[b];
            fwhtTile[a] = u + v; fwhtTile[b] = u - v;
        }
        workgroupBarrier();
    }
    for (var q = lane; q < halfBlock; q += 256) {
        let u = fwhtTile[q]; let v = fwhtTile[q + halfBlock];
        y[baseIdx + q] = (u + v) * p.scale; y[baseIdx + q + halfBlock] = (u - v) * p.scale;
    }
}");

    internal static readonly string FastWalshHadamardFusedInPlace = Shader(new[] { "rw:data" },
        "numBlocks: i32, blockSize: i32, scale: f32", @"
var<workgroup> fwhtTile: array<f32, 512>;
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) lane3: vec3<u32>) {
    let blk = i32(group.x); let lane = i32(lane3.x);
    // A folded dispatch keeps workgroup_id flat; its surplus groups leave together, so barriers stay uniform.
    if (blk >= p.numBlocks) { return; }
    let halfBlock = p.blockSize / 2; let baseIdx = blk * p.blockSize;
    for (var j = lane; j < p.blockSize; j += 256) { fwhtTile[j] = data[baseIdx + j]; }
    workgroupBarrier();
    for (var h = 1; h < halfBlock; h = h * 2) {
        for (var q = lane; q < halfBlock; q += 256) {
            let a = (q / h) * 2 * h + (q % h); let b = a + h;
            let u = fwhtTile[a]; let v = fwhtTile[b];
            fwhtTile[a] = u + v; fwhtTile[b] = u - v;
        }
        workgroupBarrier();
    }
    for (var q = lane; q < halfBlock; q += 256) {
        let u = fwhtTile[q]; let v = fwhtTile[q + halfBlock];
        data[baseIdx + q] = (u + v) * p.scale; data[baseIdx + q + halfBlock] = (u - v) * p.scale;
    }
}");
}

public sealed partial class WebGpuBackend : IFastWalshHadamardBackend
{
    void IFastWalshHadamardBackend.FastWalshHadamard(IGpuBuffer data, int outer, int axisLen, int inner, int blockSize)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        if (TryFastWalshHadamardFused(data, data, outer, axisLen, inner, blockSize))
            return;
        FastWalshHadamardStages.Run(data, outer, axisLen, inner, blockSize, (threads, h, scale) =>
            LaunchBatch(BatchExecutionCudaKernels.FastWalshHadamardStage, threads, data, outer, axisLen, inner, blockSize, h, scale));
    }

    bool IFastWalshHadamardBackend.TryFastWalshHadamardOutOfPlace(IGpuBuffer input, IGpuBuffer output, int outer, int axisLen, int inner, int blockSize)
        => TryFastWalshHadamardFused(input, output, outer, axisLen, inner, blockSize);

    // One 256-lane workgroup per block (LaunchBatch sizes 256-wide groups); the in-place form binds the buffer once.
    private bool TryFastWalshHadamardFused(IGpuBuffer input, IGpuBuffer output, int outer, int axisLen, int inner, int blockSize)
    {
        if (!FastWalshHadamardStages.TryGetFusedLaunch(input, output, outer, axisLen, inner, blockSize, out var launch))
            return false;
        int threads = checked(launch.NumBlocks * FastWalshHadamardStages.FusedMaxLanes);
        if (ReferenceEquals(input, output))
            LaunchBatch(WebGpuBatchExecutionKernels.FastWalshHadamardFusedInPlaceName, threads, input, launch.NumBlocks, blockSize, launch.Scale);
        else
            LaunchBatch(BatchExecutionCudaKernels.FastWalshHadamardFusedBlock, threads, input, output, launch.NumBlocks, blockSize, launch.Scale);
        return true;
    }
}
#endif
