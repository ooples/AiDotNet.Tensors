// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

// Fused soft-target softmax cross-entropy (ISoftmaxCrossEntropyBackend) and fused MSE loss (IFusedMseLossBackend),
// plus the lazily compiled Vulkan GLSL pipelines shared with IFusedIndexKernels (VulkanBackend.FusedIndexKernels.cs).
public sealed unsafe partial class VulkanBackend : ISoftmaxCrossEntropyBackend, IFusedMseLossBackend
{
    private const int GeneralOpsMaxGroups = 65535;
    private const int VulkanMseLossMaxLength = 1 << 22;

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
                    bool ok = IsAvailable;
                    if (ok)
                    {
                        try
                        {
                            foreach (var (shader, bindings, pushInts) in VulkanGeneralLossAndIndexKernels.GetAllSpecs())
                            {
                                if (GetOrCreateGlslPipeline(shader, bindings, (uint)(pushInts * sizeof(uint))) is null)
                                {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        catch (Exception ex)
                        {
                            System.Diagnostics.Trace.TraceWarning($"Vulkan general loss/index kernels unavailable: {ex.Message}");
                            ok = false;
                        }
                    }
                    _generalLossAndIndexReady = ok;
                }
                return _generalLossAndIndexReady.Value;
            }
        }
    }

    private void DispatchVulkanGeneral1D(string shader, uint[] push, long totalElements, params IGpuBuffer[] buffers)
    {
        int groups = (int)Math.Min(GeneralOpsMaxGroups, Math.Max(1L,
            (totalElements + VulkanGeneralLossAndIndexKernels.GroupSize - 1) / VulkanGeneralLossAndIndexKernels.GroupSize));
        TryDispatchConvPoolGlsl(shader, push, groups * VulkanGeneralLossAndIndexKernels.GroupSize, buffers);
    }

    bool ISoftmaxCrossEntropyBackend.TrySoftmaxCrossEntropyForward(IGpuBuffer logits, IGpuBuffer target,
        IGpuBuffer rowStats, IGpuBuffer loss, IGpuBuffer count, int rows, int cols)
    {
        long n = (long)rows * cols;
        if (!IsAvailable || rows <= 0 || cols <= 0 || n > int.MaxValue || logits.Size < n || target.Size < n
            || rowStats.Size < 4L * rows || loss.Size < 1 || count.Size < 1 || !GeneralLossAndIndexReady)
            return false;

        int rowGroups = (int)Math.Min(GeneralOpsMaxGroups, Math.Max(1L, ((long)rows + 7) / 8));
        TryDispatchConvPoolGlsl(VulkanGeneralLossAndIndexKernels.SoftmaxXentRows,
            new[] { unchecked((uint)rows), unchecked((uint)cols) },
            rowGroups * VulkanGeneralLossAndIndexKernels.GroupSize, logits, target, rowStats);
        TryDispatchConvPoolGlsl(VulkanGeneralLossAndIndexKernels.SoftmaxXentTotal,
            new[] { unchecked((uint)rows) },
            VulkanGeneralLossAndIndexKernels.GroupSize, rowStats, loss, count);
        return true;
    }

    bool ISoftmaxCrossEntropyBackend.TrySoftmaxCrossEntropyBackward(IGpuBuffer logits, IGpuBuffer target,
        IGpuBuffer rowStats, IGpuBuffer count, IGpuBuffer gradOutput, IGpuBuffer gradLogits, int rows, int cols, bool add)
    {
        long n = (long)rows * cols;
        if (!IsAvailable || rows <= 0 || cols <= 0 || n > int.MaxValue || logits.Size < n || target.Size < n
            || gradLogits.Size < n || rowStats.Size < 4L * rows || count.Size < 1 || gradOutput.Size < 1
            || !GeneralLossAndIndexReady)
            return false;

        DispatchVulkanGeneral1D(VulkanGeneralLossAndIndexKernels.SoftmaxXentBackward,
            new[] { unchecked((uint)rows), unchecked((uint)cols), add ? 1u : 0u },
            n, logits, target, rowStats, count, gradOutput, gradLogits);
        return true;
    }

    bool IFusedMseLossBackend.TryMseLoss(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer loss, int length)
    {
        if (!IsAvailable || length <= 0 || length > VulkanMseLossMaxLength || predictions.Size < length
            || targets.Size < length || loss.Size < 1 || !GeneralLossAndIndexReady)
            return false;

        TryDispatchConvPoolGlsl(VulkanGeneralLossAndIndexKernels.MseLossMean,
            new[] { unchecked((uint)length) },
            VulkanGeneralLossAndIndexKernels.GroupSize, predictions, targets, loss);
        return true;
    }

    bool IFusedMseLossBackend.TryMseLossBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradLoss,
        IGpuBuffer gradPredictions, IGpuBuffer? gradTargets, int length)
    {
        if (!IsAvailable || length <= 0 || predictions.Size < length || targets.Size < length || gradLoss.Size < 1
            || gradPredictions.Size < length || (gradTargets is not null && gradTargets.Size < length)
            || !GeneralLossAndIndexReady)
            return false;

        DispatchVulkanGeneral1D(VulkanGeneralLossAndIndexKernels.MseLossBackward,
            new[] { unchecked((uint)length), gradTargets is not null ? 1u : 0u },
            length, predictions, targets, gradLoss, gradPredictions, gradTargets ?? gradPredictions);
        return true;
    }
}
