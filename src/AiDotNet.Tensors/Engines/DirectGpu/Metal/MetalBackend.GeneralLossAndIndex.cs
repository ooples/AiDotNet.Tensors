// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using static AiDotNet.Tensors.Engines.DirectGpu.Metal.MetalNativeBindings;

namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

// Fused soft-target softmax cross-entropy (ISoftmaxCrossEntropyBackend) and fused MSE loss (IFusedMseLossBackend),
// plus the lazily compiled strict-FP Metal library shared with IFusedIndexKernels (MetalBackend.FusedIndexKernels.cs).
public sealed partial class MetalBackend : ISoftmaxCrossEntropyBackend, IFusedMseLossBackend
{
    private const string GeneralLossAndIndexLibraryName = "GeneralLossAndIndex";
    private const int GeneralOpsMaxGroups = 65535;
    private const int MetalMseLossMaxLength = 1 << 22;

    private IntPtr _generalLossAndIndexLibrary;
    private bool? _generalLossAndIndexReady;

    private bool GeneralLossAndIndexReady
    {
        get
        {
            if (_generalLossAndIndexReady is { } ready) return ready;
            lock (_tunedSlotsLock)
            {
                if (_generalLossAndIndexReady is null)
                {
                    bool ok = false;
                    if (IsAvailable)
                    {
                        try
                        {
                            _generalLossAndIndexLibrary = _shaderLibrary.CompileLibrary(GeneralLossAndIndexLibraryName,
                                MetalGeneralLossAndIndexKernels.GetSource(), requireStrictFloatingPoint: true);
                            ok = _generalLossAndIndexLibrary != IntPtr.Zero;
                            if (ok)
                                foreach (var name in MetalGeneralLossAndIndexKernels.GetKernelNames())
                                    ok &= GetPipeline(GeneralLossAndIndexLibraryName, _generalLossAndIndexLibrary, name)
                                        .MaxTotalThreadsPerThreadgroup >= MetalGeneralLossAndIndexKernels.GroupSize;
                        }
                        catch (Exception ex)
                        {
                            System.Diagnostics.Trace.TraceWarning($"Metal general loss/index kernels unavailable: {ex.Message}");
                            ok = false;
                        }
                    }
                    _generalLossAndIndexReady = ok;
                }
                return _generalLossAndIndexReady.Value;
            }
        }
    }

    private static ulong GeneralOpsGroups1D(long totalElements)
        => (ulong)Math.Min(GeneralOpsMaxGroups, Math.Max(1L,
            (totalElements + MetalGeneralLossAndIndexKernels.GroupSize - 1) / MetalGeneralLossAndIndexKernels.GroupSize));

    private void DispatchGeneralLossAndIndex(string kernelName, ulong groups, IGpuBuffer[] buffers, int[] ints)
    {
        var pipeline = GetPipeline(GeneralLossAndIndexLibraryName, _generalLossAndIndexLibrary, kernelName);
        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        for (int i = 0; i < buffers.Length; i++) encoder.SetBuffer((MetalGpuBuffer)buffers[i], i);
        for (int i = 0; i < ints.Length; i++) encoder.SetBytes(ints[i], (uint)(buffers.Length + i));
        encoder.DispatchThreadgroups(new MTLSize(groups, 1, 1),
            new MTLSize((ulong)MetalGeneralLossAndIndexKernels.GroupSize, 1, 1));
    }

    bool ISoftmaxCrossEntropyBackend.TrySoftmaxCrossEntropyForward(IGpuBuffer logits, IGpuBuffer target,
        IGpuBuffer rowStats, IGpuBuffer loss, IGpuBuffer count, int rows, int cols)
    {
        long n = (long)rows * cols;
        if (!IsAvailable || rows <= 0 || cols <= 0 || logits.Size < n || target.Size < n || rowStats.Size < 4L * rows
            || loss.Size < 1 || count.Size < 1 || !GeneralLossAndIndexReady)
            return false;

        ulong rowGroups = (ulong)Math.Min(GeneralOpsMaxGroups, Math.Max(1L, ((long)rows + 7) / 8));
        DispatchGeneralLossAndIndex("softmax_xent_rows", rowGroups,
            new[] { logits, target, rowStats }, new[] { rows, cols });
        DispatchGeneralLossAndIndex("softmax_xent_total", 1UL,
            new[] { rowStats, loss, count }, new[] { rows });
        return true;
    }

    bool ISoftmaxCrossEntropyBackend.TrySoftmaxCrossEntropyBackward(IGpuBuffer logits, IGpuBuffer target,
        IGpuBuffer rowStats, IGpuBuffer count, IGpuBuffer gradOutput, IGpuBuffer gradLogits, int rows, int cols, bool add)
    {
        long n = (long)rows * cols;
        if (!IsAvailable || rows <= 0 || cols <= 0 || logits.Size < n || target.Size < n || gradLogits.Size < n
            || rowStats.Size < 4L * rows || count.Size < 1 || gradOutput.Size < 1 || !GeneralLossAndIndexReady)
            return false;

        DispatchGeneralLossAndIndex("softmax_xent_backward", GeneralOpsGroups1D(n),
            new[] { logits, target, rowStats, count, gradOutput, gradLogits }, new[] { rows, cols, add ? 1 : 0 });
        return true;
    }

    bool IFusedMseLossBackend.TryMseLoss(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer loss, int length)
    {
        if (!IsAvailable || length <= 0 || length > MetalMseLossMaxLength || predictions.Size < length
            || targets.Size < length || loss.Size < 1 || !GeneralLossAndIndexReady)
            return false;

        DispatchGeneralLossAndIndex("mse_loss_mean", 1UL,
            new[] { predictions, targets, loss }, new[] { length });
        return true;
    }

    bool IFusedMseLossBackend.TryMseLossBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradLoss,
        IGpuBuffer gradPredictions, IGpuBuffer? gradTargets, int length)
    {
        if (!IsAvailable || length <= 0 || predictions.Size < length || targets.Size < length || gradLoss.Size < 1
            || gradPredictions.Size < length || (gradTargets is not null && gradTargets.Size < length)
            || !GeneralLossAndIndexReady)
            return false;

        DispatchGeneralLossAndIndex("mse_loss_backward_fused", GeneralOpsGroups1D(length),
            new[] { predictions, targets, gradLoss, gradPredictions, gradTargets ?? gradPredictions },
            new[] { length, gradTargets is not null ? 1 : 0 });
        return true;
    }
}
