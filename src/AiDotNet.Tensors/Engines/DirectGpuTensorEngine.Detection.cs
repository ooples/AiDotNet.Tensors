// Copyright (c) CrowdTrainer LLC. All rights reserved.
// GPU dispatch for the vision detection ops added by Issue #217.
// Pattern matches DirectGpuTensorEngine.Parity210.cs:
//   - if active backend implements IDetectionBackend, dispatch to its
//     native kernel
//   - otherwise (or on any failure) fall through to the inherited
//     CpuEngine implementation
// The CpuEngine fallback gives correct (slower) results on every
// non-OpenCL backend until they ship their own kernels.

using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    /// <inheritdoc/>
    public override Tensor<T> BoxIou<T>(Tensor<T> boxesA, Tensor<T> boxesB)
        => TryGpuBoxIou(boxesA, boxesB, "BoxIou", static (b, a, x, o, n, m) => b.BoxIou(a, x, o, n, m), Autodiff.BackwardFunctions<T>.BoxIouBackward)
           ?? base.BoxIou(boxesA, boxesB);

    /// <inheritdoc/>
    public override Tensor<T> GeneralizedBoxIou<T>(Tensor<T> boxesA, Tensor<T> boxesB)
        => TryGpuBoxIou(boxesA, boxesB, "GeneralizedBoxIou",
                        static (b, a, x, o, n, m) => b.GeneralizedBoxIou(a, x, o, n, m), Autodiff.BackwardFunctions<T>.GeneralizedBoxIouBackward)
           ?? base.GeneralizedBoxIou(boxesA, boxesB);

    /// <inheritdoc/>
    public override Tensor<T> DistanceBoxIou<T>(Tensor<T> boxesA, Tensor<T> boxesB)
        => TryGpuBoxIou(boxesA, boxesB, "DistanceBoxIou",
                        static (b, a, x, o, n, m) => b.DistanceBoxIou(a, x, o, n, m), Autodiff.BackwardFunctions<T>.DistanceBoxIouBackward)
           ?? base.DistanceBoxIou(boxesA, boxesB);

    /// <inheritdoc/>
    public override Tensor<T> CompleteBoxIou<T>(Tensor<T> boxesA, Tensor<T> boxesB)
        => TryGpuBoxIou(boxesA, boxesB, "CompleteBoxIou",
                        static (b, a, x, o, n, m) => b.CompleteBoxIou(a, x, o, n, m), Autodiff.BackwardFunctions<T>.CompleteBoxIouBackward)
           ?? base.CompleteBoxIou(boxesA, boxesB);

    /// <inheritdoc/>
    public override Tensor<T> BoxArea<T>(Tensor<T> boxes)
    {
        // Restrict GPU dispatch to float (the kernel surface) and rank-2
        // boxes so the [N,4] → [N] reshape stays trivially correct.
        if (typeof(T) != typeof(float) || boxes.Rank != 2 || boxes._shape[1] != 4)
            return base.BoxArea(boxes);
        try
        {
            using var __gpuOp = EnterGpuOp();
            if (TryGetBackend(out var backend) && backend is IDetectionBackend det)
            {
                int n = boxes._shape[0];
                if (n == 0) return base.BoxArea(boxes);
                OwnedBuffer inBuf = default, outBuf = default;
                try
                {
                    inBuf = GetOrAllocateBuffer(backend, boxes);
                    outBuf = AllocateFullyWrittenOutputBuffer(backend, n);
                    det.BoxArea(inBuf.Buffer, outBuf.Buffer, n);
                    var result = DeferTensorResult<T>(backend, outBuf.Buffer, n, new[] { n });
                    outBuf.RelinquishOwnership();
                    return result;
                }
                finally
                {
                    outBuf.DisposeAfterQueuedUse(backend);
                    inBuf.DisposeAfterQueuedUse(backend);
                }
            }
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback("BoxArea", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
        }
        return base.BoxArea(boxes);
    }

    /// <inheritdoc/>
    public override Tensor<T> BoxConvert<T>(Tensor<T> boxes, BoxFormat from, BoxFormat to)
    {
        if (from == to) return base.BoxConvert(boxes, from, to);
        if (typeof(T) != typeof(float) || boxes.Rank < 1 || boxes._shape[boxes.Rank - 1] != 4)
            return base.BoxConvert(boxes, from, to);
        try
        {
            using var __gpuOp = EnterGpuOp();
            if (TryGetBackend(out var backend) && backend is IDetectionBackend det)
            {
                int n = boxes.Length / 4;
                if (n == 0) return base.BoxConvert(boxes, from, to);
                OwnedBuffer inBuf = default, outBuf = default;
                try
                {
                    inBuf = GetOrAllocateBuffer(backend, boxes);
                    outBuf = AllocateFullyWrittenOutputBuffer(backend, boxes.Length);
                    det.BoxConvert(inBuf.Buffer, outBuf.Buffer, n, (int)from, (int)to);
                    var result = DeferTensorResult<T>(backend, outBuf.Buffer, boxes.Length, (int[])boxes._shape.Clone());
                    outBuf.RelinquishOwnership();
                    return result;
                }
                finally
                {
                    outBuf.DisposeAfterQueuedUse(backend);
                    inBuf.DisposeAfterQueuedUse(backend);
                }
            }
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback("BoxConvert", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
        }
        return base.BoxConvert(boxes, from, to);
    }

    /// <inheritdoc/>
    public override (Tensor<T> gradA, Tensor<T> gradB) BoxIouBackward<T>(
        Tensor<T> gradOutput, Tensor<T> boxesA, Tensor<T> boxesB)
        => TryGpuIouBackward(gradOutput, boxesA, boxesB, 0) ?? base.BoxIouBackward(gradOutput, boxesA, boxesB);

    /// <inheritdoc/>
    public override (Tensor<T> gradA, Tensor<T> gradB) GeneralizedBoxIouBackward<T>(
        Tensor<T> gradOutput, Tensor<T> boxesA, Tensor<T> boxesB)
        => TryGpuIouBackward(gradOutput, boxesA, boxesB, 1) ?? base.GeneralizedBoxIouBackward(gradOutput, boxesA, boxesB);

    /// <inheritdoc/>
    public override (Tensor<T> gradA, Tensor<T> gradB) DistanceBoxIouBackward<T>(
        Tensor<T> gradOutput, Tensor<T> boxesA, Tensor<T> boxesB)
        => TryGpuIouBackward(gradOutput, boxesA, boxesB, 2) ?? base.DistanceBoxIouBackward(gradOutput, boxesA, boxesB);

    /// <inheritdoc/>
    public override (Tensor<T> gradA, Tensor<T> gradB) CompleteBoxIouBackward<T>(
        Tensor<T> gradOutput, Tensor<T> boxesA, Tensor<T> boxesB)
        => TryGpuIouBackward(gradOutput, boxesA, boxesB, 3) ?? base.CompleteBoxIouBackward(gradOutput, boxesA, boxesB);

    /// <summary>
    /// GPU dispatch for the shared IouFamilyBackward kernel. <paramref name="variant"/>
    /// matches the kernel's int code (0 IoU, 1 GIoU, 2 DIoU, 3 CIoU).
    /// Returns null to fall through to the CPU reference on any failure
    /// or when the backend doesn't implement <see cref="IDetectionBackend"/>.
    /// </summary>
    private (Tensor<T> gradA, Tensor<T> gradB)? TryGpuIouBackward<T>(
        Tensor<T> gradOutput, Tensor<T> boxesA, Tensor<T> boxesB, int variant)
    {
        if (typeof(T) != typeof(float)) return null;
        if (boxesA.Rank != 2 || boxesA._shape[1] != 4) return null;
        if (boxesB.Rank != 2 || boxesB._shape[1] != 4) return null;
        int n = boxesA._shape[0];
        int m = boxesB._shape[0];
        if (gradOutput.Rank != 2 || gradOutput._shape[0] != n || gradOutput._shape[1] != m) return null;
        if (n == 0 || m == 0) return null;
        try
        {
            using var __gpuOp = EnterGpuOp();
            if (TryGetBackend(out var backend) && backend is IDetectionBackend det)
            {
                OwnedBuffer goBuf = default, aBuf = default, bBuf = default, gABuf = default, gBBuf = default;
                try
                {
                    goBuf = GetOrAllocateBuffer(backend, gradOutput);
                    aBuf = GetOrAllocateBuffer(backend, boxesA);
                    bBuf = GetOrAllocateBuffer(backend, boxesB);
                    gABuf = AllocateFullyWrittenOutputBuffer(backend, n * 4);
                    gBBuf = AllocateFullyWrittenOutputBuffer(backend, m * 4);
                    det.IouFamilyBackward(goBuf.Buffer, aBuf.Buffer, bBuf.Buffer,
                        gABuf.Buffer, gBBuf.Buffer, n, m, variant);
                    var gradA = DeferTensorResult<T>(backend, gABuf.Buffer, n * 4, new[] { n, 4 });
                    gABuf.RelinquishOwnership();
                    var gradB = DeferTensorResult<T>(backend, gBBuf.Buffer, m * 4, new[] { m, 4 });
                    gBBuf.RelinquishOwnership();
                    return (gradA, gradB);
                }
                finally
                {
                    gBBuf.DisposeAfterQueuedUse(backend);
                    gABuf.DisposeAfterQueuedUse(backend);
                    bBuf.DisposeAfterQueuedUse(backend);
                    aBuf.DisposeAfterQueuedUse(backend);
                    goBuf.DisposeAfterQueuedUse(backend);
                }
            }
        }
        catch (NotSupportedException capabilityGap)
        {
            string opName = variant switch
            {
                0 => "BoxIouBackward",
                1 => "GeneralizedBoxIouBackward",
                2 => "DistanceBoxIouBackward",
                3 => "CompleteBoxIouBackward",
                _ => "IouFamilyBackward"
            };
            GpuLaunchProbe.OnFallback(opName, capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
        }
        return null;
    }

    /// <summary>
    /// Shared dispatch for the four pairwise IoU variants — they only
    /// differ in which IDetectionBackend method handles the kernel
    /// launch, so factor out the buffer plumbing.
    /// Returns null on any GPU-eligible failure so the caller can fall
    /// back to the CPU implementation.
    /// </summary>
    private Tensor<T>? TryGpuBoxIou<T>(
        Tensor<T> boxesA, Tensor<T> boxesB, string opName,
        System.Action<IDetectionBackend, IGpuBuffer, IGpuBuffer, IGpuBuffer, int, int> kernel,
        Autodiff.BackwardFunction<T> backward)
    {
        // Under GraphMode the CpuEngine op records the compiled node; each replay re-enters here outside graph mode.
        if (Compilation.GraphMode.IsActive) return null;
        if (typeof(T) != typeof(float)) return null;
        if (boxesA.Rank != 2 || boxesA._shape[1] != 4) return null;
        if (boxesB.Rank != 2 || boxesB._shape[1] != 4) return null;
        try
        {
            using var __gpuOp = EnterGpuOp();
            if (TryGetBackend(out var backend) && backend is IDetectionBackend det)
            {
                int n = boxesA._shape[0];
                int m = boxesB._shape[0];
                if (n == 0 || m == 0) return null;
                OwnedBuffer aBuf = default, bBuf = default, outBuf = default;
                try
                {
                    aBuf = GetOrAllocateBuffer(backend, boxesA);
                    bBuf = GetOrAllocateBuffer(backend, boxesB);
                    outBuf = AllocateFullyWrittenOutputBuffer(backend, n * m);
                    kernel(det, aBuf.Buffer, bBuf.Buffer, outBuf.Buffer, n, m);
                    var result = DeferTensorResult<T>(backend, outBuf.Buffer, n * m, new[] { n, m });
                    outBuf.RelinquishOwnership();
                    // The CPU op's tape edge: without it every box got a zero gradient on the GPU engine.
                    BindTapeIfRecording<T>();
                    Autodiff.DifferentiableOps.RecordBinary(opName, result, boxesA, boxesB, backward);
                    return result;
                }
                finally
                {
                    outBuf.DisposeAfterQueuedUse(backend);
                    bBuf.DisposeAfterQueuedUse(backend);
                    aBuf.DisposeAfterQueuedUse(backend);
                }
            }
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback(opName, capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
        }
        return null;
    }
}
