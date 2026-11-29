// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Process-wide behaviour and diagnostic switches of <see cref="DirectGpuTensorEngine"/>: reduced-precision paths,
/// inference fusions, the activation cache's host bound and engine traces. The defaults are what the library ships
/// tested; the switches exist for A/B comparisons and to turn off a path that misbehaves on a particular model.
/// </summary>
/// <remarks>
/// Each switch replaces an <c>AIDOTNET_*</c> environment variable, now deprecated: the variable is read only while its
/// switch has never been set, with a warning the first time, and a set switch always wins over it. Switches marked
/// "read once" were read when the engine type was first used and keep that behaviour for the variable; the typed
/// switch is read where it applies.
/// </remarks>
public static class DirectGpuEngineOptions
{
    private const string Owner = nameof(DirectGpuEngineOptions) + ".";
    private const long DefaultActivationCacheHostMegabytes = 8192;

    internal static readonly LegacyEnvironmentOption<bool> AutocastConvolutionOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_AUTOCAST_CONV", Owner + nameof(AutocastConvolution), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> InferenceChannelBiasLeakyFusionOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_GPU_INFERENCE_CHANNEL_BIAS_LEAKY", Owner + nameof(InferenceChannelBiasLeakyFusion), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> InferenceChannelBiasResidualFusionOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_GPU_INFERENCE_CHANNEL_BIAS_RESIDUAL", Owner + nameof(InferenceChannelBiasResidualFusion), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> InferenceConvBiasResidualFusionOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_GPU_INFERENCE_CONV_BIAS_RESIDUAL", Owner + nameof(InferenceConvBiasResidualFusion), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> DecomposeScaledDotProductAttentionOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_SDPA_DECOMPOSE", Owner + nameof(DecomposeScaledDotProductAttention), readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> Fp16ConvolutionOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_FP16_CONV", Owner + nameof(Fp16Convolution), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> Fp16ActivationsOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_FP16_ACT", Owner + nameof(Fp16Activations), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> Fp16ForwardStoreOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_FP16_FWD_STORE", Owner + nameof(Fp16ForwardStore), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> ResidentInPlaceOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_RESIDENT_INPLACE", Owner + nameof(ResidentInPlace), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<long> ActivationCacheHostMegabytesOption = new(
        "AIDOTNET_ACT_CACHE_MANAGED_MB", Owner + nameof(ActivationCacheHostMegabytes), DefaultActivationCacheHostMegabytes,
        static value => long.TryParse(value, out long mb) && mb >= 0 ? mb : DefaultActivationCacheHostMegabytes,
        readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> TraceAttentionTapeOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_MHA_DIAG", Owner + nameof(TraceAttentionTape), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> TraceStaleDropsOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_STALE_DROP_TRACE", Owner + nameof(TraceStaleDrops), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> TraceResidentSyncsOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_RESIDENT_SYNC_DEBUG", Owner + nameof(TraceResidentSyncs), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> CountTapeBailsOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_TAPE_BAIL_STATS", Owner + nameof(CountTapeBails), readEveryTime: false);

    /// <summary>The on/off switches, for tests that cover each one.</summary>
    internal static IReadOnlyList<LegacyEnvironmentOption<bool>> Switches { get; } = new[]
    {
        AutocastConvolutionOption, InferenceChannelBiasLeakyFusionOption, InferenceChannelBiasResidualFusionOption,
        InferenceConvBiasResidualFusionOption, DecomposeScaledDotProductAttentionOption, Fp16ConvolutionOption,
        Fp16ActivationsOption, Fp16ForwardStoreOption, ResidentInPlaceOption, TraceAttentionTapeOption,
        TraceStaleDropsOption, TraceResidentSyncsOption, CountTapeBailsOption,
    };

    /// <summary>Convolutions inside an autocast scope run in reduced precision. Default: on. Replaces
    /// <c>AIDOTNET_AUTOCAST_CONV=0</c> (off).</summary>
    public static bool AutocastConvolution { get => AutocastConvolutionOption.Value; set => AutocastConvolutionOption.Set(value); }

    /// <summary>Inference: a channel bias followed by a leaky ReLU runs as one kernel. Default: on. Replaces
    /// <c>AIDOTNET_GPU_INFERENCE_CHANNEL_BIAS_LEAKY=0</c> (off).</summary>
    public static bool InferenceChannelBiasLeakyFusion
    {
        get => InferenceChannelBiasLeakyFusionOption.Value;
        set => InferenceChannelBiasLeakyFusionOption.Set(value);
    }

    /// <summary>Inference: a channel bias, residual add and activation run as one kernel. Default: on. Replaces
    /// <c>AIDOTNET_GPU_INFERENCE_CHANNEL_BIAS_RESIDUAL=0</c> (off).</summary>
    public static bool InferenceChannelBiasResidualFusion
    {
        get => InferenceChannelBiasResidualFusionOption.Value;
        set => InferenceChannelBiasResidualFusionOption.Set(value);
    }

    /// <summary>Inference: a convolution with its bias, residual add and activation runs as one composition.
    /// Default: off. Replaces <c>AIDOTNET_GPU_INFERENCE_CONV_BIAS_RESIDUAL=1</c>.</summary>
    public static bool InferenceConvBiasResidualFusion
    {
        get => InferenceConvBiasResidualFusionOption.Value;
        set => InferenceConvBiasResidualFusionOption.Set(value);
    }

    /// <summary>Scaled dot-product attention runs as its separate matmul, softmax and matmul instead of the fused
    /// kernel. Default: off. Replaces <c>AIDOTNET_SDPA_DECOMPOSE=1</c>.</summary>
    public static bool DecomposeScaledDotProductAttention
    {
        get => DecomposeScaledDotProductAttentionOption.Value;
        set => DecomposeScaledDotProductAttentionOption.Set(value);
    }

    /// <summary>Large convolutions use the FP16 im2col path where the backend has it. Default: on. Replaces
    /// <c>AIDOTNET_FP16_CONV=0</c> (off).</summary>
    public static bool Fp16Convolution { get => Fp16ConvolutionOption.Value; set => Fp16ConvolutionOption.Set(value); }

    /// <summary>Resident activations may be stored as FP16 between FP16-aware ops. Default: off. Replaces
    /// <c>AIDOTNET_FP16_ACT=1</c>.</summary>
    public static bool Fp16Activations { get => Fp16ActivationsOption.Value; set => Fp16ActivationsOption.Set(value); }

    /// <summary>A matmul's forward output activation is kept as a half-precision GPU buffer. Default: off. Replaces
    /// <c>AIDOTNET_FP16_FWD_STORE=1</c>.</summary>
    public static bool Fp16ForwardStore { get => Fp16ForwardStoreOption.Value; set => Fp16ForwardStoreOption.Set(value); }

    /// <summary>Experimental: the resident in-place binary path for gradient accumulation (known to fault under
    /// capture; kept for investigation). Default: off. Replaces <c>AIDOTNET_RESIDENT_INPLACE=1</c>.</summary>
    public static bool ResidentInPlace { get => ResidentInPlaceOption.Value; set => ResidentInPlaceOption.Set(value); }

    /// <summary>
    /// The activation cache's bound on host (managed) memory, in megabytes; 0 leaves only the device-memory bound.
    /// Default: 8192. Read when an engine is created. Replaces <c>AIDOTNET_ACT_CACHE_MANAGED_MB</c>.
    /// </summary>
    public static long ActivationCacheHostMegabytes
    {
        get => ActivationCacheHostMegabytesOption.Value;
        set
        {
            if (value < 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Megabytes, at least 0.");
            ActivationCacheHostMegabytesOption.Set(value);
        }
    }

    /// <summary>Diagnostic: counts tape-active and tapeless attention forwards. Replaces <c>AIDOTNET_MHA_DIAG=1</c>.</summary>
    public static bool TraceAttentionTape { get => TraceAttentionTapeOption.Value; set => TraceAttentionTapeOption.Set(value); }

    /// <summary>Diagnostic: traces activations the cache drops as stale. Replaces <c>AIDOTNET_STALE_DROP_TRACE=1</c>.</summary>
    public static bool TraceStaleDrops { get => TraceStaleDropsOption.Value; set => TraceStaleDropsOption.Set(value); }

    /// <summary>Diagnostic: traces host synchronizations on the resident path. Replaces
    /// <c>AIDOTNET_RESIDENT_SYNC_DEBUG=1</c>.</summary>
    public static bool TraceResidentSyncs { get => TraceResidentSyncsOption.Value; set => TraceResidentSyncsOption.Set(value); }

    /// <summary>Diagnostic: counts, per op, why a taped op bailed off the GPU path. Read when the engine type is first
    /// used. Replaces <c>AIDOTNET_TAPE_BAIL_STATS=1</c>.</summary>
    public static bool CountTapeBails { get => CountTapeBailsOption.Value; set => CountTapeBailsOption.Set(value); }

    /// <summary>Tests: every switch back to never set, forgetting the deprecated variables' readings and warnings.</summary>
    internal static void ResetForTests()
    {
        foreach (var option in Switches) option.ResetForTests();
        ActivationCacheHostMegabytesOption.ResetForTests();
    }
}
