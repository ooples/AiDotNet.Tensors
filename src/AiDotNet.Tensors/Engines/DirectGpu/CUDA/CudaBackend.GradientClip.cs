// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

// The clip of each gradient on its own, over the multi-tensor gradient table: eager here, captured by CudaGraphStepIo.
public sealed partial class CudaBackend : IGradientClipKernels
{
    // Grow-only scratch: one double per chunk, one coefficient per tensor. Launches on this stream are ordered, so the
    // next call may reuse it.
    private IGpuBuffer? _tensorNormPartials, _tensorClipScales;

    void IGradientClipKernels.ClipEachTensorByNorm(IReadOnlyList<IGpuBuffer> tensors, IReadOnlyList<int> sizes, double limit)
    {
        if (tensors is null) throw new ArgumentNullException(nameof(tensors));
        if (tensors.Count == 0) return;
        lock (_gradientTableSync)
        {
            using var _ = PushContext();
            var table = GetGradientTable(tensors, sizes);
            LaunchTensorNormClip(table, GrowTo(ref _tensorNormPartials, 2 * table.TotalChunks),
                GrowTo(ref _tensorClipScales, tensors.Count), limit);
        }
    }

    void IGradientClipKernels.ClipElements(IReadOnlyList<IGpuBuffer> tensors, IReadOnlyList<int> sizes, float limit)
    {
        if (tensors is null) throw new ArgumentNullException(nameof(tensors));
        if (tensors.Count == 0) return;
        lock (_gradientTableSync)
        {
            using var _ = PushContext();
            LaunchElementClip(GetGradientTable(tensors, sizes), limit);
        }
    }

    private IGpuBuffer GrowTo(ref IGpuBuffer? buffer, int size)
    {
        if (buffer is not null && buffer.Size >= size) return buffer;
        var grown = AllocateBuffer(size);
        buffer?.Dispose();
        buffer = grown;
        return grown;
    }

    private static (IntPtr Pointers, IntPtr Sizes, IntPtr ChunkTensor, IntPtr ChunkStart) TableHandles(MultiTensorTable table)
        => table is { Pointers: { } pointers, SizesBuffer: { } sizes, ChunkTensor: { } chunkTensor, ChunkStart: { } chunkStart }
            ? (pointers.Handle, sizes.Handle, chunkTensor.Handle, chunkStart.Handle)
            : throw new ObjectDisposedException(nameof(MultiTensorTable));

    private IntPtr GradientClipKernel(string name)
        => _kernelCache.TryGetValue(name, out var kernel)
            ? kernel
            : throw new GpuCapabilityUnavailableException("CUDA kernel not found: " + name);

    /// <summary>Three launches for any number of tensors: the chunks' sums of squares, each tensor's coefficient, the scale.</summary>
    private unsafe void LaunchTensorNormClip(MultiTensorTable table, IGpuBuffer partials, IGpuBuffer scales, double limit)
    {
        var (pH, sH, ctH, csH) = TableHandles(table);
        IntPtr partH = partials.Handle, scH = scales.Handle;
        int total = table.TotalChunks;
        uint blocks = (uint)Math.Min(total, MultiTensorScaleMaxBlocks);

        void** a = stackalloc void*[6];
        a[0] = &pH; a[1] = &sH; a[2] = &ctH; a[3] = &csH; a[4] = &total; a[5] = &partH;
        LaunchKernel(GradientClipKernel("multi_tensor_chunk_sum_squares"), blocks, 256, a);

        void** b = stackalloc void*[7];
        b[0] = &sH; b[1] = &ctH; b[2] = &csH; b[3] = &total; b[4] = &partH; b[5] = &limit; b[6] = &scH;
        LaunchKernel(GradientClipKernel("multi_tensor_clip_scales"), blocks, 256, b);

        void** c = stackalloc void*[6];
        c[0] = &pH; c[1] = &sH; c[2] = &ctH; c[3] = &csH; c[4] = &total; c[5] = &scH;
        LaunchKernel(GradientClipKernel("multi_tensor_scale_each"), blocks, 256, c);
    }

    private unsafe void LaunchElementClip(MultiTensorTable table, float limit)
    {
        var (pH, sH, ctH, csH) = TableHandles(table);
        int total = table.TotalChunks;
        void** a = stackalloc void*[6];
        a[0] = &pH; a[1] = &sH; a[2] = &ctH; a[3] = &csH; a[4] = &total; a[5] = &limit;
        LaunchKernel(GradientClipKernel("multi_tensor_clip_elements"), (uint)Math.Min(total, MultiTensorScaleMaxBlocks), 256, a);
    }
}
