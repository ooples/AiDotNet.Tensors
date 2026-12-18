#if NET7_0_OR_GREATER
// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

// Fused soft-target softmax cross-entropy (ISoftmaxCrossEntropyBackend) and fused MSE loss (IFusedMseLossBackend),
// plus the lazily compiled WebGPU WGSL pipelines shared with IFusedIndexKernels (WebGpuBackend.FusedIndexKernels.cs).
public sealed partial class WebGpuBackend : ISoftmaxCrossEntropyBackend, IFusedMseLossBackend
{
    private const string GeneralLossAndIndexModulePrefix = "GeneralLossAndIndex_";
    private const int GeneralOpsMaxGroups = 65535;
    private const int WebGpuMseLossMaxLength = 1 << 22;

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
                            foreach (var name in WebGpuGeneralLossAndIndexKernels.GetKernelNames())
                                GetOrCreatePipelineAsync(GeneralLossAndIndexModulePrefix + name,
                                    WebGpuGeneralLossAndIndexKernels.SourceFor(name), name).GetAwaiter().GetResult();
                        }
                        catch (Exception ex)
                        {
                            System.Diagnostics.Trace.TraceWarning($"WebGPU general loss/index kernels unavailable: {ex.Message}");
                            ok = false;
                        }
                    }
                    _generalLossAndIndexReady = ok;
                }
                return _generalLossAndIndexReady.Value;
            }
        }
    }

    private void DispatchWebGpuGeneralGroups(string kernelName, int groups, IGpuBuffer[] buffers, int a, int b = 0, int c = 0, int d = 0)
    {
        var uniforms = new float[WebGpuGeneralLossAndIndexKernels.UniformWords];
        uniforms[0] = BitConverter.Int32BitsToSingle(a);
        uniforms[1] = BitConverter.Int32BitsToSingle(b);
        uniforms[2] = BitConverter.Int32BitsToSingle(c);
        uniforms[3] = BitConverter.Int32BitsToSingle(d);
        DispatchNBufferAsync(GeneralLossAndIndexModulePrefix + kernelName,
            WebGpuGeneralLossAndIndexKernels.SourceFor(kernelName), kernelName,
            buffers, uniforms, groups * WebGpuGeneralLossAndIndexKernels.GroupSize).GetAwaiter().GetResult();
    }

    /// <summary>One dispatch of <see cref="DispatchWebGpuGeneralChain"/>.</summary>
    private readonly record struct WebGpuGeneralStage(string KernelName, int Groups, IGpuBuffer[] Buffers, int A, int B = 0, int C = 0, int D = 0);

    /// <summary>
    /// Dependent dispatches recorded in order in one compute pass and submitted once. Each dispatch keeps its own
    /// uniform buffer, and the pass orders their storage writes, so a stage reads the writes of the stages before it
    /// without a host wait between them.
    /// </summary>
    private void DispatchWebGpuGeneralChain(System.Collections.Generic.IReadOnlyList<WebGpuGeneralStage> stages)
        => DispatchWebGpuGeneralChainAsync(stages).GetAwaiter().GetResult();

    private async System.Threading.Tasks.Task DispatchWebGpuGeneralChainAsync(System.Collections.Generic.IReadOnlyList<WebGpuGeneralStage> stages)
    {
        ThrowIfNotInitialized();
        int count = stages.Count;
        var pipelines = new int[count];
        var groups = new int[count];
        var uniformIds = new int[count];
        var workgroups = new int[count];
        var held = new System.Collections.Generic.List<IDisposable>(2 * count);
        try
        {
            for (int i = 0; i < count; i++)
            {
                var stage = stages[i];
                string module = GeneralLossAndIndexModulePrefix + stage.KernelName;
                string source = WebGpuGeneralLossAndIndexKernels.SourceFor(stage.KernelName);
                var uniforms = new float[WebGpuGeneralLossAndIndexKernels.UniformWords];
                uniforms[0] = BitConverter.Int32BitsToSingle(stage.A);
                uniforms[1] = BitConverter.Int32BitsToSingle(stage.B);
                uniforms[2] = BitConverter.Int32BitsToSingle(stage.C);
                uniforms[3] = BitConverter.Int32BitsToSingle(stage.D);
                int pipeline = await GetOrCreatePipelineAsync(module, source, stage.KernelName);
                var wbufs = new WebGpuBuffer[stage.Buffers.Length];
                for (int b = 0; b < wbufs.Length; b++) wbufs[b] = (WebGpuBuffer)stage.Buffers[b];
                var uniformBuffer = new WebGpuBuffer(uniforms, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
                held.Add(uniformBuffer);
                var bindGroup = new WebGpuBindGroup(pipeline, wbufs);
                held.Add(bindGroup);
                pipelines[i] = pipeline;
                groups[i] = bindGroup.BindGroupId;
                uniformIds[i] = uniformBuffer.BufferId;
                workgroups[i] = _device.CalculateWorkgroups1D(stage.Groups * WebGpuGeneralLossAndIndexKernels.GroupSize,
                    WebGpuShaderModule.WorkgroupSizeX(module, source, stage.KernelName)).Workgroups;
            }
            await WebGpuNativeBindings.DispatchComputeChainWithUniformsAsync(pipelines, groups, uniformIds, workgroups);
            await WebGpuNativeBindings.SubmitAndWaitAsync();
        }
        finally
        {
            foreach (var resource in held) resource.Dispose();
        }
    }

    private static int WebGpuGeneralGroups1D(long totalElements)
        => (int)Math.Min(GeneralOpsMaxGroups, Math.Max(1L,
            (totalElements + WebGpuGeneralLossAndIndexKernels.GroupSize - 1) / WebGpuGeneralLossAndIndexKernels.GroupSize));

    bool ISoftmaxCrossEntropyBackend.TrySoftmaxCrossEntropyForward(IGpuBuffer logits, IGpuBuffer target,
        IGpuBuffer rowStats, IGpuBuffer loss, IGpuBuffer count, int rows, int cols)
    {
        long n = (long)rows * cols;
        if (!IsAvailable || rows <= 0 || cols <= 0 || n > int.MaxValue || logits.Size < n || target.Size < n
            || rowStats.Size < 4L * rows || loss.Size < 1 || count.Size < 1 || !GeneralLossAndIndexReady)
            return false;

        int rowGroups = (int)Math.Min(GeneralOpsMaxGroups, Math.Max(1L, ((long)rows + 7) / 8));
        DispatchWebGpuGeneralGroups("softmax_xent_rows", rowGroups,
            new[] { logits, target, rowStats }, rows, cols);
        DispatchWebGpuGeneralGroups("softmax_xent_total", 1,
            new[] { rowStats, loss, count }, rows);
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

        DispatchWebGpuGeneralGroups("softmax_xent_backward", WebGpuGeneralGroups1D(n),
            new[] { logits, target, rowStats, count, gradOutput, gradLogits }, rows, cols, add ? 1 : 0);
        return true;
    }

    bool IFusedMseLossBackend.TryMseLoss(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer loss, int length)
    {
        if (!IsAvailable || length <= 0 || length > WebGpuMseLossMaxLength || predictions.Size < length
            || targets.Size < length || loss.Size < 1 || !GeneralLossAndIndexReady)
            return false;

        DispatchWebGpuGeneralGroups("mse_loss_mean", 1,
            new[] { predictions, targets, loss }, length);
        return true;
    }

    bool IFusedMseLossBackend.TryMseLossBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradLoss,
        IGpuBuffer gradPredictions, IGpuBuffer? gradTargets, int length)
    {
        if (!IsAvailable || length <= 0 || predictions.Size < length || targets.Size < length || gradLoss.Size < 1
            || gradPredictions.Size < length || (gradTargets is not null && gradTargets.Size < length)
            || !GeneralLossAndIndexReady)
            return false;

        // WebGPU rejects one buffer bound to two read-write storage slots, so an absent target gradient gets its own
        // placeholder (never written: hasDy == 0) instead of aliasing gradPredictions.
        using var placeholder = gradTargets is null ? AllocateBuffer(1) : null;
        DispatchWebGpuGeneralGroups("mse_loss_backward_fused", WebGpuGeneralGroups1D(length),
            new[] { predictions, targets, gradLoss, gradPredictions, gradTargets ?? placeholder! },
            length, gradTargets is not null ? 1 : 0);
        return true;
    }
}
#endif
