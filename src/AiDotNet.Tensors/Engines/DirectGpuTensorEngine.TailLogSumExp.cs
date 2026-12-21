// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

// The masked row logsumexp on the device (ITailLogSumExpBackend), forward and backward, for any K. Element types other
// than float and GraphMode route as for every other op. Autocast runs the kernel too: it is an exact FP32 reduction (an
// FP32-policy op, as logsumexp is under PyTorch autocast), and the alternative was the host loop over device logits. A float call on a GPU backend that cannot run the
// kernel is never computed on the host quietly: it throws under ThrowOnGpuKernelFallback, and otherwise counts the
// fallback in GpuLaunchProbe (and AIDOTNET_GPU_FALLBACK_LOG) and writes a trace warning before the CPU loop runs.
public partial class DirectGpuTensorEngine
{
    internal override Tensor<T> TailLogSumExp<T>(Tensor<T> logProbs, Tensor<int> topIndices)
        => TryTailLogSumExpGpu(logProbs, topIndices) ?? base.TailLogSumExp(logProbs, topIndices);

    internal override Tensor<T> TailLogSumExpGradient<T>(Tensor<T> logProbs, Tensor<int> topIndices, Tensor<T> tail, Tensor<T> gradTail)
        => TryTailLogSumExpGradientGpu(logProbs, topIndices, tail, gradTail)
            ?? base.TailLogSumExpGradient(logProbs, topIndices, tail, gradTail);

    private bool TryGetTailLogSumExpBackend<T>(
        string op,
        Tensor<T> logProbs, Tensor<int> topIndices, out IDirectGpuBackend? backend, out ITailLogSumExpBackend? tailBackend,
        out int rows, out int cols, out int k)
    {
        backend = null;
        tailBackend = null;
        rows = cols = k = 0;
        if (typeof(T) != typeof(float)
            || GraphMode.IsActive
            || logProbs is null
            || topIndices is null
            || logProbs.Rank != 2
            || topIndices.Rank != 2
            || topIndices._shape[0] != logProbs._shape[0])
        {
            return false;
        }
        rows = logProbs._shape[0];
        cols = logProbs._shape[1];
        k = topIndices._shape[1];
        if (rows < 1 || k < 1 || k > cols)
            return false;
        if (!TryGetBackend(out var found))
            return false;
        if (found is not ITailLogSumExpBackend cap)
        {
            DeclineTailLogSumExp(op, found, null);
            return false;
        }
        backend = found;
        tailBackend = cap;
        return true;
    }

    // A GPU backend that cannot run the kernel: loud, never a quiet host computation.
    internal static void DeclineTailLogSumExp(string op, IDirectGpuBackend backend, Exception? reason)
        => DeclineTailLogSumExp(op, backend.GetType().Name, reason);

    internal static void DeclineTailLogSumExp(string op, string backendName, Exception? reason)
    {
        string message = $"{op}: the {backendName} backend declined the masked logsumexp kernel; computing it on the CPU.";
        if (ThrowOnGpuKernelFallback)
            throw new NotSupportedException(message, reason);
        GpuLaunchProbe.OnFallback(op, reason ?? new NotSupportedException(message));
        System.Diagnostics.Trace.TraceWarning(reason is null ? message : message + " " + reason.Message);
    }

    private Tensor<T>? TryTailLogSumExpGpu<T>(Tensor<T> logProbs, Tensor<int> topIndices)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryGetTailLogSumExpBackend("TailLogSumExp", logProbs, topIndices, out var backend, out var cap, out int rows, out int cols, out int k)
            || backend is null
            || cap is null)
        {
            return null;
        }

        var xContig = logProbs.IsContiguous ? logProbs : logProbs.Contiguous();
        var idxContig = topIndices.IsContiguous ? topIndices : topIndices.Contiguous();
        Tensor<int>? snapIdx = null;
        bool published = false;
        try
        {
            using var xBuf = new QueuedLease(backend, GetOrAllocateBuffer(backend, xContig));
            using var idxBuf = new QueuedLease(backend, GetOrAllocateInt32IndexBuffer(backend, idxContig, originalIndices: topIndices, upperBound: cols));
            var tailBuf = AllocateFullyWrittenOutputBuffer(backend, rows);
            try
            {
                if (!cap.TryTailLogSumExpForward(xBuf.Buffer, idxBuf.Buffer, tailBuf.Buffer, rows, cols, k))
                {
                    DeclineTailLogSumExp("TailLogSumExp", backend, null);
                    return null;
                }

                var result = DeferTensorResult<T>(backend, tailBuf.Buffer, rows, new[] { rows, 1 });
                tailBuf.RelinquishOwnership();
                if (DifferentiableOps.IsRecording<T>())
                {
                    snapIdx = SnapshotIndices(backend, idxContig);
                    DifferentiableOps.RecordIfActive(
                        "TailLogSumExp", result, new[] { logProbs }, TailLogSumExpBackward<T>, new object[] { snapIdx });
                    published = true;
                }
                return result;
            }
            finally
            {
                tailBuf.DisposeAfterQueuedUse(backend);
            }
        }
        catch (Exception ex) when (ex is not OutOfMemoryException && !ThrowOnGpuKernelFallback)
        {
            DeclineTailLogSumExp("TailLogSumExp", backend, ex);
            return null;
        }
        finally
        {
            if (!published)
                snapIdx?.Dispose();
        }
    }

    private Tensor<T>? TryTailLogSumExpGradientGpu<T>(Tensor<T> logProbs, Tensor<int> topIndices, Tensor<T> tail, Tensor<T> gradTail)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryGetTailLogSumExpBackend("TailLogSumExpGradient", logProbs, topIndices, out var backend, out var cap, out int rows, out int cols, out int k)
            || backend is null
            || cap is null
            || tail is null
            || gradTail is null
            || tail.Length != rows
            || gradTail.Length != rows)
        {
            return null;
        }

        var xContig = logProbs.IsContiguous ? logProbs : logProbs.Contiguous();
        var idxContig = topIndices.IsContiguous ? topIndices : topIndices.Contiguous();
        var tContig = tail.IsContiguous ? tail : tail.Contiguous();
        var gContig = gradTail.IsContiguous ? gradTail : gradTail.Contiguous();
        try
        {
            using var xBuf = new QueuedLease(backend, GetOrAllocateBuffer(backend, xContig));
            using var idxBuf = new QueuedLease(backend, GetOrAllocateInt32IndexBuffer(backend, idxContig, originalIndices: topIndices, upperBound: cols));
            using var tBuf = new QueuedLease(backend, GetOrAllocateBuffer(backend, tContig));
            using var gBuf = new QueuedLease(backend, GetOrAllocateBuffer(backend, gContig));
            var dxBuf = AllocateFullyWrittenOutputBuffer(backend, logProbs.Length);
            try
            {
                if (!cap.TryTailLogSumExpBackward(xBuf.Buffer, idxBuf.Buffer, tBuf.Buffer, gBuf.Buffer, dxBuf.Buffer, rows, cols, k))
                {
                    DeclineTailLogSumExp("TailLogSumExpGradient", backend, null);
                    return null;
                }

                var grad = DeferTensorResult<T>(backend, dxBuf.Buffer, logProbs.Length, new[] { rows, cols });
                dxBuf.RelinquishOwnership();
                return grad;
            }
            finally
            {
                dxBuf.DisposeAfterQueuedUse(backend);
            }
        }
        catch (Exception ex) when (ex is not OutOfMemoryException && !ThrowOnGpuKernelFallback)
        {
            DeclineTailLogSumExp("TailLogSumExpGradient", backend, ex);
            return null;
        }
    }
}
