// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

// The masked row logsumexp on the device (ITailLogSumExpBackend), forward and backward; the CPU loop when the backend
// declines or the element type is not float.
public partial class DirectGpuTensorEngine
{
    internal override Tensor<T> TailLogSumExp<T>(Tensor<T> logProbs, Tensor<int> topIndices)
        => TryTailLogSumExpGpu(logProbs, topIndices) ?? base.TailLogSumExp(logProbs, topIndices);

    internal override Tensor<T> TailLogSumExpGradient<T>(Tensor<T> logProbs, Tensor<int> topIndices, Tensor<T> tail, Tensor<T> gradTail)
        => TryTailLogSumExpGradientGpu(logProbs, topIndices, tail, gradTail)
            ?? base.TailLogSumExpGradient(logProbs, topIndices, tail, gradTail);

    private bool TryGetTailLogSumExpBackend<T>(
        Tensor<T> logProbs, Tensor<int> topIndices, out IDirectGpuBackend? backend, out ITailLogSumExpBackend? tailBackend,
        out int rows, out int cols, out int k)
    {
        backend = null;
        tailBackend = null;
        rows = cols = k = 0;
        if (typeof(T) != typeof(float)
            || Gpu.AutocastScope.IsEnabled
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
        if (rows < 1 || k < 1 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK)
            return false;
        if (!TryGetBackend(out var found) || found is not ITailLogSumExpBackend cap)
            return false;
        backend = found;
        tailBackend = cap;
        return true;
    }

    private Tensor<T>? TryTailLogSumExpGpu<T>(Tensor<T> logProbs, Tensor<int> topIndices)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryGetTailLogSumExpBackend(logProbs, topIndices, out var backend, out var cap, out int rows, out int cols, out int k)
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
            using var xBuf = GetOrAllocateBuffer(backend, xContig);
            using var idxBuf = GetOrAllocateInt32IndexBuffer(backend, idxContig, originalIndices: topIndices, upperBound: cols);
            using var tailBuf = AllocateFullyWrittenOutputBuffer(backend, rows);
            if (!cap.TryTailLogSumExpForward(xBuf.Buffer, idxBuf.Buffer, tailBuf.Buffer, rows, cols, k))
                return null;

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
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            if (ThrowOnGpuKernelFallback) throw;
            GpuLaunchProbe.OnFallback("TailLogSumExp", ex);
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
        if (!TryGetTailLogSumExpBackend(logProbs, topIndices, out var backend, out var cap, out int rows, out int cols, out int k)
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
            using var xBuf = GetOrAllocateBuffer(backend, xContig);
            using var idxBuf = GetOrAllocateInt32IndexBuffer(backend, idxContig, originalIndices: topIndices, upperBound: cols);
            using var tBuf = GetOrAllocateBuffer(backend, tContig);
            using var gBuf = GetOrAllocateBuffer(backend, gContig);
            using var dxBuf = AllocateFullyWrittenOutputBuffer(backend, logProbs.Length);
            if (!cap.TryTailLogSumExpBackward(xBuf.Buffer, idxBuf.Buffer, tBuf.Buffer, gBuf.Buffer, dxBuf.Buffer, rows, cols, k))
                return null;

            var grad = DeferTensorResult<T>(backend, dxBuf.Buffer, logProbs.Length, new[] { rows, cols });
            dxBuf.RelinquishOwnership();
            return grad;
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            if (ThrowOnGpuKernelFallback) throw;
            GpuLaunchProbe.OnFallback("TailLogSumExpGradient", ex);
            return null;
        }
    }
}
