// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;

namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>
/// Process-wide behaviour switches of compiled training (<see cref="CompiledTrainingPlan{T}"/>): which fusions,
/// memory-pooling schemes and step-execution modes a plan uses. The defaults are what the library ships tested; the
/// switches exist for A/B comparisons and to turn off a scheme that misbehaves on a particular model.
/// </summary>
/// <remarks>
/// <para>Each switch is read when the plan decides what it governs: most at compile time, so set them before the plan
/// is compiled. <see cref="CudaGraphStep"/>, <see cref="ResidentStep"/>, <see cref="SgdPingPong"/> and
/// <see cref="ZeroAccumulatingGradientsOnly"/> are read as a step runs.</para>
/// <para>Each switch replaces an <c>AIDOTNET_*</c> environment variable, now deprecated: the variable is read only while
/// its switch has never been set, with a warning the first time, and a set switch always wins over it.</para>
/// </remarks>
public static class CompiledTrainingOptions
{
    private const string Owner = nameof(CompiledTrainingOptions) + ".";

    internal static readonly LegacyEnvironmentOption<bool> AnalyticForwardOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_ANALYTIC_FORWARD", Owner + nameof(AnalyticForward), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> ExactGradientWritesOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_COMPILED_EXACT_GRAD_WRITES", Owner + nameof(ExactGradientWrites), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> PoolForwardOutputsOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_COMPILED_FORWARD_POOL", Owner + nameof(PoolForwardOutputs), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> PoolBackwardGradientsOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_COMPILED_GRAD_POOL", Owner + nameof(PoolBackwardGradients), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> GradientViewsOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_COMPILED_GRAD_VIEWS", Owner + nameof(GradientViews), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> InputGradientsOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_COMPILED_INPUT_GRADS", Owner + nameof(InputGradients), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> ResidentStepOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_COMPILED_RESIDENT_STEP", Owner + nameof(ResidentStep), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> ZeroAccumulatingGradientsOnlyOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_COMPILED_ZERO_ACCUMULATING_ONLY", Owner + nameof(ZeroAccumulatingGradientsOnly), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> ConvEpilogueFusionOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CONV_EPILOGUE_FUSION", Owner + nameof(ConvEpilogueFusion), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> ConvPoolBackwardFusionOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CONV_POOL_BACKWARD_FUSION", Owner + nameof(ConvPoolBackwardFusion), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> ConvShortcutFusionOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CONV_SHORTCUT_FUSION", Owner + nameof(ConvShortcutFusion), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> CpuPoolAliasGradientsOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CPU_POOL_ALIAS_GRADS", Owner + nameof(CpuPoolAliasGradients), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> CrossLayerFusionOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_CROSS_LAYER_FUSION", Owner + nameof(CrossLayerFusion), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> CudaGraphStepOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CUDA_GRAPH_STEP", Owner + nameof(CudaGraphStep), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> GpuForwardLeasesOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_GPU_FORWARD_LEASES", Owner + nameof(GpuForwardLeases), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> GpuLendForwardSlotsOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_GPU_LEND_FORWARD_SLOTS", Owner + nameof(GpuLendForwardSlots), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> GpuActivationOffloadOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_GPU_OFFLOAD", Owner + nameof(GpuActivationOffload), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> GpuPoolAliasGradientsOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_GPU_POOL_ALIAS_GRADS", Owner + nameof(GpuPoolAliasGradients), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> GpuPreferGenericOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_GPU_PREFER_GENERIC", Owner + nameof(GpuPreferGeneric), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> GpuReleaseBeforeCaptureOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_GPU_RELEASE_BEFORE_CAPTURE", Owner + nameof(GpuReleaseBeforeCapture), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> GpuScratchLeasesOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_GPU_SCRATCH_LEASES", Owner + nameof(GpuScratchLeases), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> SgdPingPongOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_SGD_PINGPONG", Owner + nameof(SgdPingPong), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> SlicePrefixFusionOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_SLICE_PREFIX_FUSION", Owner + nameof(SlicePrefixFusion), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> GpuWeightNormWorkspaceOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_GPU_WEIGHTNORM_WORKSPACE", Owner + nameof(GpuWeightNormWorkspace), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> CpuWeightNormWorkspaceOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_CPU_WEIGHTNORM_WORKSPACE", Owner + nameof(CpuWeightNormWorkspace), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> OwnedLeafInputReuseOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_COMPILED_OWNED_LEAF_INPUT_REUSE", Owner + nameof(OwnedLeafInputReuse), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> InferencePrivateGradientReturnOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_INFERENCE_PRIVATE_GRADIENT_RETURN", Owner + nameof(InferencePrivateGradientReturn), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> WeightNormForwardSharingOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_COMPILED_WEIGHTNORM_FORWARD_SHARE", Owner + nameof(WeightNormForwardSharing), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> WeightedGradientPackingOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_COMPILED_WEIGHTED_GRADIENT_PACKING", Owner + nameof(WeightedGradientPacking), readEveryTime: true);

    internal static readonly LegacyEnvironmentOption<bool> InferenceCudaGraphOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_INFERENCE_CUDA_GRAPH", Owner + nameof(InferenceCudaGraph), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> FusedOptimizerParallelOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_FUSED_OPT_PARALLEL", Owner + nameof(FusedOptimizerParallel), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> DeferGpuTraceOutputsOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_GPU_DEFER_TRACE_OUTPUTS", Owner + nameof(DeferGpuTraceOutputs), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> DeferCpuTraceOutputsOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_CPU_DEFER_TRACE_OUTPUTS", Owner + nameof(DeferCpuTraceOutputs), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> Fp16PagingOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_FP16_PAGING", Owner + nameof(Fp16Paging), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> Fp16GpuPagingCacheOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_FP16_GPU_CACHE", Owner + nameof(Fp16GpuPagingCache), readEveryTime: true);
    // The two below were "1 turns it off" switches: on unless the variable is 1.
    internal static readonly LegacyEnvironmentOption<bool> Fp16FreeActivationsOption = new(
        "AIDOTNET_FP16_NO_FREE", Owner + nameof(Fp16FreeActivations), true, static v => v != "1", readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> Fp16FreeScratchOption = new(
        "AIDOTNET_FP16_NO_SCRATCH_FREE", Owner + nameof(Fp16FreeScratch), true, static v => v != "1", readEveryTime: true);
    private const long DefaultMinCompiledForwardElements = 1_000_000L;
    internal static readonly LegacyEnvironmentOption<long> MinCompiledForwardElementsOption = new(
        "AIDOTNET_COMPILE_MIN_ELEMENTS", Owner + nameof(MinCompiledForwardElements), DefaultMinCompiledForwardElements,
        static v => long.TryParse(v, out long n) && n > 0 ? n : DefaultMinCompiledForwardElements, readEveryTime: false);
    private const int DefaultFusedOptimizerParallelMinElements = 1 << 15;
    internal static readonly LegacyEnvironmentOption<int> FusedOptimizerParallelMinElementsOption = new(
        "AIDOTNET_FUSED_OPT_PARALLEL_MIN", Owner + nameof(FusedOptimizerParallelMinElements),
        DefaultFusedOptimizerParallelMinElements,
        static v => int.TryParse(v, out int n) && n > 0 ? n : DefaultFusedOptimizerParallelMinElements, readEveryTime: false);

    /// <summary>Every switch, for tests that cover each one.</summary>
    internal static IReadOnlyList<LegacyEnvironmentOption<bool>> All { get; } = new[]
    {
        AnalyticForwardOption, ExactGradientWritesOption, PoolForwardOutputsOption, PoolBackwardGradientsOption,
        GradientViewsOption, InputGradientsOption, ResidentStepOption, ZeroAccumulatingGradientsOnlyOption,
        ConvEpilogueFusionOption, ConvPoolBackwardFusionOption, ConvShortcutFusionOption, CpuPoolAliasGradientsOption,
        CrossLayerFusionOption, CudaGraphStepOption, GpuForwardLeasesOption, GpuLendForwardSlotsOption,
        GpuActivationOffloadOption, GpuPoolAliasGradientsOption, GpuPreferGenericOption, GpuReleaseBeforeCaptureOption,
        GpuScratchLeasesOption, SgdPingPongOption, SlicePrefixFusionOption, GpuWeightNormWorkspaceOption,
        CpuWeightNormWorkspaceOption, OwnedLeafInputReuseOption, InferencePrivateGradientReturnOption,
        WeightNormForwardSharingOption, WeightedGradientPackingOption, InferenceCudaGraphOption,
        FusedOptimizerParallelOption, DeferGpuTraceOutputsOption, DeferCpuTraceOutputsOption, Fp16PagingOption,
        Fp16GpuPagingCacheOption, Fp16FreeActivationsOption, Fp16FreeScratchOption,
    };

    /// <summary>
    /// Compiled inference plans on CUDA capture their op sequence as a CUDA graph and replay it. Default: off. Read once.
    /// Replaces <c>AIDOTNET_INFERENCE_CUDA_GRAPH=1</c>.
    /// </summary>
    public static bool InferenceCudaGraph { get => InferenceCudaGraphOption.Value; set => InferenceCudaGraphOption.Set(value); }

    /// <summary>The fused optimizer updates large parameters in parallel chunks. Default: on. Replaces
    /// <c>AIDOTNET_FUSED_OPT_PARALLEL=0</c> (off).</summary>
    public static bool FusedOptimizerParallel { get => FusedOptimizerParallelOption.Value; set => FusedOptimizerParallelOption.Set(value); }

    /// <summary>
    /// The smallest parameter, in elements, the fused optimizer splits into parallel chunks. Default: 32768. Replaces
    /// <c>AIDOTNET_FUSED_OPT_PARALLEL_MIN</c>.
    /// </summary>
    public static int FusedOptimizerParallelMinElements
    {
        get => FusedOptimizerParallelMinElementsOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "At least one element.");
            FusedOptimizerParallelMinElementsOption.Set(value);
        }
    }

    /// <summary>
    /// The smallest total forward-activation element count of a training step that the automatic compiler compiles;
    /// smaller steps run eagerly. Default: 1,000,000. Replaces <c>AIDOTNET_COMPILE_MIN_ELEMENTS</c>.
    /// </summary>
    public static long MinCompiledForwardElements
    {
        get => MinCompiledForwardElementsOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "At least one element.");
            MinCompiledForwardElementsOption.Set(value);
        }
    }

    /// <summary>GPU training traces allocate an output's host array only when the host reads it. Default: on.
    /// Replaces <c>AIDOTNET_GPU_DEFER_TRACE_OUTPUTS=0</c> (off).</summary>
    public static bool DeferGpuTraceOutputs { get => DeferGpuTraceOutputsOption.Value; set => DeferGpuTraceOutputsOption.Set(value); }

    /// <summary>CPU training traces allocate an output's array only when its value is used. Default: off. Replaces
    /// <c>AIDOTNET_CPU_DEFER_TRACE_OUTPUTS=1</c>.</summary>
    public static bool DeferCpuTraceOutputs { get => DeferCpuTraceOutputsOption.Value; set => DeferCpuTraceOutputsOption.Set(value); }

    /// <summary>Mixed-precision plans page FP32 activations out between forward and backward. Default: off. Replaces
    /// <c>AIDOTNET_FP16_PAGING=1</c>.</summary>
    public static bool Fp16Paging { get => Fp16PagingOption.Value; set => Fp16PagingOption.Set(value); }

    /// <summary>With <see cref="Fp16Paging"/> on a GPU engine, paged activations stay in a device-side FP16 cache.
    /// Default: off. Replaces <c>AIDOTNET_FP16_GPU_CACHE=1</c>.</summary>
    public static bool Fp16GpuPagingCache { get => Fp16GpuPagingCacheOption.Value; set => Fp16GpuPagingCacheOption.Set(value); }

    /// <summary>Mixed-precision GPU plans free each activation after its last use. Default: on. Replaces
    /// <c>AIDOTNET_FP16_NO_FREE=1</c> (off).</summary>
    public static bool Fp16FreeActivations { get => Fp16FreeActivationsOption.Value; set => Fp16FreeActivationsOption.Set(value); }

    /// <summary>With <see cref="Fp16FreeActivations"/>, backward sub-op scratch is freed too. Default: on. Replaces
    /// <c>AIDOTNET_FP16_NO_SCRATCH_FREE=1</c> (off).</summary>
    public static bool Fp16FreeScratch { get => Fp16FreeScratchOption.Value; set => Fp16FreeScratchOption.Set(value); }

    /// <summary>
    /// CPU float plans: fuses a matmul feeding a summed loss into an analytic forward that skips materializing the
    /// product. Default: off. Replaces <c>AIDOTNET_ANALYTIC_FORWARD=1</c>.
    /// </summary>
    public static bool AnalyticForward { get => AnalyticForwardOption.Value; set => AnalyticForwardOption.Set(value); }

    /// <summary>
    /// GPU float plans on the generic path: gradient-producing kernels write only the gradients something reads, rather
    /// than every one. Default: off. Replaces <c>AIDOTNET_COMPILED_EXACT_GRAD_WRITES=1</c>.
    /// </summary>
    public static bool ExactGradientWrites { get => ExactGradientWritesOption.Value; set => ExactGradientWritesOption.Set(value); }

    /// <summary>
    /// Forward outputs only the forward reads share pooled storage by liveness instead of each keeping its own.
    /// Default: on. Replaces <c>AIDOTNET_COMPILED_FORWARD_POOL=0</c> (off).
    /// </summary>
    public static bool PoolForwardOutputs { get => PoolForwardOutputsOption.Value; set => PoolForwardOutputsOption.Set(value); }

    /// <summary>
    /// CPU plans: backward gradient buffers share pooled storage by liveness (also turned on by
    /// <see cref="Optimization.TensorCodecOptions.EnableBackwardGradientPooling"/>). Default: off. Replaces
    /// <c>AIDOTNET_COMPILED_GRAD_POOL=1</c>.
    /// </summary>
    public static bool PoolBackwardGradients { get => PoolBackwardGradientsOption.Value; set => PoolBackwardGradientsOption.Set(value); }

    /// <summary>
    /// Gradients of reshape and slice views alias their source's gradient storage instead of being copied. Default: on.
    /// Replaces <c>AIDOTNET_COMPILED_GRAD_VIEWS=0</c> (off).
    /// </summary>
    public static bool GradientViews { get => GradientViewsOption.Value; set => GradientViewsOption.Set(value); }

    /// <summary>
    /// The plan also computes the gradients of its external input leaves (published through their <c>Grad</c>).
    /// Default: off, which skips the first layer's input-gradient computation. Replaces
    /// <c>AIDOTNET_COMPILED_INPUT_GRADS=1</c>.
    /// </summary>
    public static bool InputGradients { get => InputGradientsOption.Value; set => InputGradientsOption.Set(value); }

    /// <summary>
    /// CUDA plans: when the captured step graph is not in use, the step body runs device-resident as ordinary
    /// launches. Default: on. Replaces <c>AIDOTNET_COMPILED_RESIDENT_STEP=0</c> (off).
    /// </summary>
    public static bool ResidentStep { get => ResidentStepOption.Value; set => ResidentStepOption.Set(value); }

    /// <summary>
    /// The step's gradient zeroing clears only the buffers a backward accumulates into. Off clears every gradient
    /// buffer. Default: on. Replaces <c>AIDOTNET_COMPILED_ZERO_ACCUMULATING_ONLY=0</c> (off).
    /// </summary>
    public static bool ZeroAccumulatingGradientsOnly
    {
        get => ZeroAccumulatingGradientsOnlyOption.Value;
        set => ZeroAccumulatingGradientsOnlyOption.Set(value);
    }

    /// <summary>CPU float plans: fuses a convolution with its bias and activation epilogue. Default: on. Replaces
    /// <c>AIDOTNET_CONV_EPILOGUE_FUSION=0</c> (off).</summary>
    public static bool ConvEpilogueFusion { get => ConvEpilogueFusionOption.Value; set => ConvEpilogueFusionOption.Set(value); }

    /// <summary>Fuses a convolution chain's backward with the backward of the max pool that follows it. Default: on.
    /// Replaces <c>AIDOTNET_CONV_POOL_BACKWARD_FUSION=0</c> (off).</summary>
    public static bool ConvPoolBackwardFusion { get => ConvPoolBackwardFusionOption.Value; set => ConvPoolBackwardFusionOption.Set(value); }

    /// <summary>GPU float plans: runs a residual block's main and shortcut convolutions as one pair. Default: on.
    /// Replaces <c>AIDOTNET_CONV_SHORTCUT_FUSION=0</c> (off).</summary>
    public static bool ConvShortcutFusion { get => ConvShortcutFusionOption.Value; set => ConvShortcutFusionOption.Set(value); }

    /// <summary>CPU plans: gradients of alias targets (the inputs of an elementwise add) share pooled storage.
    /// Default: on. Replaces <c>AIDOTNET_CPU_POOL_ALIAS_GRADS=0</c> (off).</summary>
    public static bool CpuPoolAliasGradients { get => CpuPoolAliasGradientsOption.Value; set => CpuPoolAliasGradientsOption.Set(value); }

    /// <summary>Float plans: fuses consecutive matmuls across layers. Default: off. Replaces
    /// <c>AIDOTNET_CROSS_LAYER_FUSION=1</c>.</summary>
    public static bool CrossLayerFusion { get => CrossLayerFusionOption.Value; set => CrossLayerFusionOption.Set(value); }

    /// <summary>
    /// CUDA float plans: the whole training step (forward, gradient zeroing, backward, optimizer) is captured once as a
    /// CUDA graph and replayed with one launch. Default: on. Replaces <c>AIDOTNET_CUDA_GRAPH_STEP=0</c> (off).
    /// </summary>
    public static bool CudaGraphStep { get => CudaGraphStepOption.Value; set => CudaGraphStepOption.Set(value); }

    /// <summary>GPU plans: forward outputs lease step scratch for their live span instead of a slot for the plan's
    /// life. Default: on. Replaces <c>AIDOTNET_GPU_FORWARD_LEASES=0</c> (off).</summary>
    public static bool GpuForwardLeases { get => GpuForwardLeasesOption.Value; set => GpuForwardLeasesOption.Set(value); }

    /// <summary>GPU float plans: forward slots dead after their last backward read are lent to later backward
    /// actions. Default: on. Replaces <c>AIDOTNET_GPU_LEND_FORWARD_SLOTS=0</c> (off).</summary>
    public static bool GpuLendForwardSlots { get => GpuLendForwardSlotsOption.Value; set => GpuLendForwardSlotsOption.Set(value); }

    /// <summary>
    /// GPU engines: lets the engine evict cached activations to host memory during an eager compiled step under memory
    /// pressure, at the cost of a sync. Default: off (the whole step stays resident). Replaces
    /// <c>AIDOTNET_GPU_OFFLOAD=1</c>.
    /// </summary>
    public static bool GpuActivationOffload { get => GpuActivationOffloadOption.Value; set => GpuActivationOffloadOption.Set(value); }

    /// <summary>GPU plans: gradients of alias targets share pooled device storage. Default: on. Replaces
    /// <c>AIDOTNET_GPU_POOL_ALIAS_GRADS=0</c> (off).</summary>
    public static bool GpuPoolAliasGradients { get => GpuPoolAliasGradientsOption.Value; set => GpuPoolAliasGradientsOption.Set(value); }

    /// <summary>
    /// GPU plans: prefer the generic (device-resident, capturable) forward and backward over host-specialized fusions.
    /// Default: on. Replaces <c>AIDOTNET_GPU_PREFER_GENERIC=0</c> (off).
    /// </summary>
    public static bool GpuPreferGeneric { get => GpuPreferGenericOption.Value; set => GpuPreferGenericOption.Set(value); }

    /// <summary>GPU plans: frees device memory nothing uses before a plan's first capture. Default: on. Replaces
    /// <c>AIDOTNET_GPU_RELEASE_BEFORE_CAPTURE=0</c> (off).</summary>
    public static bool GpuReleaseBeforeCapture { get => GpuReleaseBeforeCaptureOption.Value; set => GpuReleaseBeforeCaptureOption.Set(value); }

    /// <summary>GPU plans: backward outputs lease step scratch for their live span. Default: on. Replaces
    /// <c>AIDOTNET_GPU_SCRATCH_LEASES=0</c> (off).</summary>
    public static bool GpuScratchLeases { get => GpuScratchLeasesOption.Value; set => GpuScratchLeasesOption.Set(value); }

    /// <summary>Captured SGD steps update into a second weight buffer and swap (ping-pong) instead of in place.
    /// Default: on. Replaces <c>AIDOTNET_SGD_PINGPONG=0</c> (off).</summary>
    public static bool SgdPingPong { get => SgdPingPongOption.Value; set => SgdPingPongOption.Set(value); }

    /// <summary>Float plans: fuses a matmul whose output is only read through a leading slice into a smaller matmul.
    /// Default: off. Replaces <c>AIDOTNET_SLICE_PREFIX_FUSION=1</c>.</summary>
    public static bool SlicePrefixFusion { get => SlicePrefixFusionOption.Value; set => SlicePrefixFusionOption.Set(value); }

    /// <summary>GPU plans: weight-norm forwards and backwards share one device workspace. Default: off. Replaces
    /// <c>AIDOTNET_GPU_WEIGHTNORM_WORKSPACE=1</c>.</summary>
    public static bool GpuWeightNormWorkspace { get => GpuWeightNormWorkspaceOption.Value; set => GpuWeightNormWorkspaceOption.Set(value); }

    /// <summary>CPU plans: weight-norm forwards and backwards share one host workspace. Default: off. Replaces
    /// <c>AIDOTNET_CPU_WEIGHTNORM_WORKSPACE=1</c>.</summary>
    public static bool CpuWeightNormWorkspace { get => CpuWeightNormWorkspaceOption.Value; set => CpuWeightNormWorkspaceOption.Set(value); }

    /// <summary>GPU plans: an owned leaf input's device buffer is reused across steps instead of uploaded afresh.
    /// Default: off. Replaces <c>AIDOTNET_COMPILED_OWNED_LEAF_INPUT_REUSE=1</c>.</summary>
    public static bool OwnedLeafInputReuse { get => OwnedLeafInputReuseOption.Value; set => OwnedLeafInputReuseOption.Set(value); }

    /// <summary>GPU plans: private gradient memory is returned to the inference workspace between steps. Default: on.
    /// Replaces <c>AIDOTNET_INFERENCE_PRIVATE_GRADIENT_RETURN=0</c> (off).</summary>
    public static bool InferencePrivateGradientReturn
    {
        get => InferencePrivateGradientReturnOption.Value;
        set => InferencePrivateGradientReturnOption.Set(value);
    }

    /// <summary>Weight-normalized parameters used by several forward steps share one normalized weight. Default: on.
    /// Replaces <c>AIDOTNET_COMPILED_WEIGHTNORM_FORWARD_SHARE=0</c> (off).</summary>
    public static bool WeightNormForwardSharing { get => WeightNormForwardSharingOption.Value; set => WeightNormForwardSharingOption.Set(value); }

    /// <summary>Pooled gradient buffers are packed by a size-weighted interval assignment that lowers their total
    /// storage. Default: off. Replaces
    /// <c>AIDOTNET_COMPILED_WEIGHTED_GRADIENT_PACKING=1</c>.</summary>
    public static bool WeightedGradientPacking { get => WeightedGradientPackingOption.Value; set => WeightedGradientPackingOption.Set(value); }

    /// <summary>Tests: every switch back to never set, forgetting the deprecated variables' readings and warnings.</summary>
    internal static void ResetForTests()
    {
        foreach (var option in All) option.ResetForTests();
        MinCompiledForwardElementsOption.ResetForTests();
        FusedOptimizerParallelMinElementsOption.ResetForTests();
    }
}
