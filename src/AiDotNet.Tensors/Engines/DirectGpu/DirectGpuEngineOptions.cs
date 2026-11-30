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
    internal static readonly LegacyEnvironmentOption<bool> ResidentParametersOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_GPU_RESIDENT_PARAMS", Owner + nameof(ResidentParameters), readEveryTime: true);

    /// <summary>The fused GPU training steps (DP-SGD, multi-slot, WGAN-GP) keep parameters resident on the device between
    /// steps. Default: on. Replaces <c>AIDOTNET_GPU_RESIDENT_PARAMS=0</c> (off).</summary>
    public static bool ResidentParameters { get => ResidentParametersOption.Value; set => ResidentParametersOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ShareStepScratchOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_GPU_SHARE_STEP_SCRATCH", Owner + nameof(ShareStepScratch), readEveryTime: false);

    /// <summary>Compiled plans on one engine co-own their step scratch, so two plans whose steps never overlap (a GAN's
    /// discriminator and generator) hold the larger working set, not the sum. Default: on. Replaces
    /// <c>AIDOTNET_GPU_SHARE_STEP_SCRATCH=0</c> (off).</summary>
    public static bool ShareStepScratch { get => ShareStepScratchOption.Value; set => ShareStepScratchOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> InferenceBestFitIdleBuffersOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_INFERENCE_BEST_FIT_IDLE_BUFFERS", Owner + nameof(InferenceBestFitIdleBuffers), readEveryTime: false);

    /// <summary>A prediction may rent a larger idle device buffer from the pool when none of the exact size is free.
    /// Default: off. Replaces <c>AIDOTNET_INFERENCE_BEST_FIT_IDLE_BUFFERS=1</c>.</summary>
    public static bool InferenceBestFitIdleBuffers
    {
        get => InferenceBestFitIdleBuffersOption.Value;
        set => InferenceBestFitIdleBuffersOption.Set(value);
    }

    internal static readonly LegacyEnvironmentOption<bool> InferenceWorkspaceHandoffOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_INFERENCE_WORKSPACE_HANDOFF", Owner + nameof(InferenceWorkspaceHandoff), readEveryTime: false);

    /// <summary>Each prediction first returns the engine's idle compiled-plan workspace to the allocator cache, so the
    /// prediction can reuse that memory. Default: off.
    /// Replaces <c>AIDOTNET_INFERENCE_WORKSPACE_HANDOFF=1</c>.</summary>
    public static bool InferenceWorkspaceHandoff
    {
        get => InferenceWorkspaceHandoffOption.Value;
        set => InferenceWorkspaceHandoffOption.Set(value);
    }

    internal static IReadOnlyList<LegacyEnvironmentOption<bool>> Switches { get; } = new[]
    {
        AutocastConvolutionOption, InferenceChannelBiasLeakyFusionOption, InferenceChannelBiasResidualFusionOption,
        InferenceConvBiasResidualFusionOption, DecomposeScaledDotProductAttentionOption, Fp16ConvolutionOption,
        Fp16ActivationsOption, Fp16ForwardStoreOption, ResidentInPlaceOption, TraceAttentionTapeOption,
        TraceStaleDropsOption, TraceResidentSyncsOption, CountTapeBailsOption, ResidentParametersOption,
        ShareStepScratchOption, InferenceBestFitIdleBuffersOption, InferenceWorkspaceHandoffOption,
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
    /// kernel, on the GPU engine and the CPU engine. Default: off. Replaces <c>AIDOTNET_SDPA_DECOMPOSE=1</c>.</summary>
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

    internal static readonly LegacyEnvironmentOption<bool> AuditResidencyOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_RESIDENT_AUDIT", "DirectGpuEngineOptions.AuditResidency", readEveryTime: true);

    /// <summary>Diagnostic: records every non-resident access on the resident path (and in inference-graph capture) to <see cref="ResidentAuditFile"/>. Default: off. Replaces <c>AIDOTNET_RESIDENT_AUDIT</c>.</summary>
    public static bool AuditResidency { get => AuditResidencyOption.Value; set => AuditResidencyOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<string?> ResidentAuditFileOption = new(
        "AIDOTNET_RESIDENT_AUDIT_PATH", "DirectGpuEngineOptions.ResidentAuditFile", null,
        LegacyEnvironmentParse.Text, readEveryTime: false);

    /// <summary>Where <see cref="AuditResidency"/> writes, or null for a per-process file under the temp directory. Replaces <c>AIDOTNET_RESIDENT_AUDIT_PATH</c>.</summary>
    public static string? ResidentAuditFile { get => ResidentAuditFileOption.Value; set => ResidentAuditFileOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> TraceBufferAllocationsOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_BUFFER_ALLOC_DIAG", "DirectGpuEngineOptions.TraceBufferAllocations", readEveryTime: false);

    /// <summary>Diagnostic: records every buffer allocation request by size and site. Default: off. Replaces <c>AIDOTNET_BUFFER_ALLOC_DIAG</c>.</summary>
    public static bool TraceBufferAllocations { get => TraceBufferAllocationsOption.Value; set => TraceBufferAllocationsOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<string?> KernelDiagnosticsDumpFileOption = new(
        "AIDOTNET_GPU_DIAGNOSTICS_DUMP", "DirectGpuEngineOptions.KernelDiagnosticsDumpFile", null,
        LegacyEnvironmentParse.Text, readEveryTime: true);

    /// <summary>Diagnostic: where the GPU kernel diagnostics are dumped, or null for no dump. Read once, when the library loads (a module initializer installs the journal so crashes before any GPU use are still recorded), so set it before then; a later set has no effect and warns once. Replaces <c>AIDOTNET_GPU_DIAGNOSTICS_DUMP</c>.</summary>
    public static string? KernelDiagnosticsDumpFile { get => KernelDiagnosticsDumpFileOption.Value; set => KernelDiagnosticsDumpFileOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<string?> FallbackLogFileOption = new(
        "AIDOTNET_GPU_FALLBACK_LOG", "DirectGpuEngineOptions.FallbackLogFile", null,
        LegacyEnvironmentParse.Text, readEveryTime: false);

    /// <summary>Diagnostic: a file every GPU-to-CPU fallback is appended to, or null for none. Replaces <c>AIDOTNET_GPU_FALLBACK_LOG</c>.</summary>
    public static string? FallbackLogFile { get => FallbackLogFileOption.Value; set => FallbackLogFileOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> StrictGpuLeasesOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_GPU_LEASE_STRICT", "DirectGpuEngineOptions.StrictGpuLeases", readEveryTime: false);

    /// <summary>Diagnostic: an op that runs without leasing the GPU fails instead of racing a release. Default: off. Replaces <c>AIDOTNET_GPU_LEASE_STRICT</c>.</summary>
    public static bool StrictGpuLeases { get => StrictGpuLeasesOption.Value; set => StrictGpuLeasesOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ValidateSparseIndicesOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_VALIDATE_SPARSE_INDICES", "DirectGpuEngineOptions.ValidateSparseIndices", readEveryTime: false);

    /// <summary>Sparse optimizer updates check their indices are unique (a sync). Default: off. Replaces <c>AIDOTNET_VALIDATE_SPARSE_INDICES</c>.</summary>
    public static bool ValidateSparseIndices { get => ValidateSparseIndicesOption.Value; set => ValidateSparseIndicesOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ExactTypesSpeedFirstOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_DIRECTGPU_EXACT_TYPES_SPEED_FIRST", "DirectGpuEngineOptions.ExactTypesSpeedFirst", readEveryTime: false);

    /// <summary>The default precision policy runs exact element types speed-first. Default: off. Replaces <c>AIDOTNET_DIRECTGPU_EXACT_TYPES_SPEED_FIRST</c>.</summary>
    public static bool ExactTypesSpeedFirst { get => ExactTypesSpeedFirstOption.Value; set => ExactTypesSpeedFirstOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> TimeInferenceGraphOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_INFGRAPH_TIMING", "DirectGpuEngineOptions.TimeInferenceGraph", readEveryTime: true);

    /// <summary>Diagnostic: times resident inference-graph replays. Default: off. Replaces <c>AIDOTNET_INFGRAPH_TIMING</c>.</summary>
    public static bool TimeInferenceGraph { get => TimeInferenceGraphOption.Value; set => TimeInferenceGraphOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> TimeInferenceGraphBreakdownOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_INFGRAPH_TIMING_BREAKDOWN", "DirectGpuEngineOptions.TimeInferenceGraphBreakdown", readEveryTime: true);

    /// <summary>Diagnostic: with <see cref="TimeInferenceGraph"/>, splits each replay's time by phase. Default: off. Replaces <c>AIDOTNET_INFGRAPH_TIMING_BREAKDOWN</c>.</summary>
    public static bool TimeInferenceGraphBreakdown { get => TimeInferenceGraphBreakdownOption.Value; set => TimeInferenceGraphBreakdownOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> VerifyGraphReplayOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_REPLAY_VERIFY", "DirectGpuEngineOptions.VerifyGraphReplay", readEveryTime: true);

    /// <summary>Diagnostic: checks each inference-graph replay against an eager run. Default: off. Replaces <c>AIDOTNET_REPLAY_VERIFY</c>.</summary>
    public static bool VerifyGraphReplay { get => VerifyGraphReplayOption.Value; set => VerifyGraphReplayOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> VerifyResidentGraphOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_RESIDENT_VERIFY", "DirectGpuEngineOptions.VerifyResidentGraph", readEveryTime: true);

    /// <summary>Diagnostic: checks the resident inference graph against a reference forward before capture. Default: off. Replaces <c>AIDOTNET_RESIDENT_VERIFY</c>.</summary>
    public static bool VerifyResidentGraph { get => VerifyResidentGraphOption.Value; set => VerifyResidentGraphOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<int?> InferenceGraphWarmupRunsOption = new(
        "AIDOTNET_INFGRAPH_WARMUP", "DirectGpuEngineOptions.InferenceGraphWarmupRuns", null,
        static v => int.TryParse(v, out int n) && n >= 1 ? n : (int?)null, readEveryTime: true);

    /// <summary>Eager runs before a resident inference graph captures, or null for the caller's count. Replaces <c>AIDOTNET_INFGRAPH_WARMUP</c>.</summary>
    public static int? InferenceGraphWarmupRuns
    {
        get => InferenceGraphWarmupRunsOption.Value;
        set
        {
            if (value < 1) throw new ArgumentOutOfRangeException(nameof(value), value, "At least 1.");
            InferenceGraphWarmupRunsOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<Gpu.PrecisionMode?> AutocastPrecisionOption = new(
        "AIDOTNET_AUTOCAST", "DirectGpuEngineOptions.AutocastPrecision", null,
        static v => Gpu.AutocastScope.TryParsePrecision(v, out var p) ? p : (Gpu.PrecisionMode?)null, readEveryTime: true);

    /// <summary>The autocast precision <see cref="Gpu.AutocastScope.EnableFromEnvironment"/> enables, or null for none. Replaces <c>AIDOTNET_AUTOCAST</c>.</summary>
    public static Gpu.PrecisionMode? AutocastPrecision { get => AutocastPrecisionOption.Value; set => AutocastPrecisionOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> VerboseInitializationOption = new(
        "AIDOTNET_VERBOSE_INIT", "DirectGpuEngineOptions.VerboseInitialization", false,
        static v => true, readEveryTime: false);

    /// <summary>GPU auto-detection logs its steps (the deprecated variable turned it on when set to anything). Read at assembly load, so only the variable can affect that first detection. Default: off. Replaces <c>AIDOTNET_VERBOSE_INIT</c>.</summary>
    public static bool VerboseInitialization { get => VerboseInitializationOption.Value; set => VerboseInitializationOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<int?> SimulatedGpuCountOption = new(
        "AIDOTNET_GPU_COUNT", "DirectGpuEngineOptions.SimulatedGpuCount", null,
        static v => int.TryParse(v, out int n) ? n : (int?)null, readEveryTime: true);

    /// <summary>Testing: the GPU count the multi-GPU manager reports where it cannot enumerate devices, or null. Replaces <c>AIDOTNET_GPU_COUNT</c>.</summary>
    public static int? SimulatedGpuCount { get => SimulatedGpuCountOption.Value; set => SimulatedGpuCountOption.Set(value); }

    /// <summary>Tests: every switch back to never set, forgetting the deprecated variables' readings and warnings.</summary>
    internal static void ResetForTests()
    {
        foreach (var option in Switches) option.ResetForTests();
        ActivationCacheHostMegabytesOption.ResetForTests();
    }
}
