// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Threading;

namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>
/// Process-wide diagnostic traces of compiled training. All are off by default; each writes to
/// <see cref="System.Diagnostics.Trace"/> (or, for the graph-step trace, to files under the temp directory) and costs
/// time, so turn them on only while investigating.
/// </summary>
/// <remarks>
/// Each switch replaces an <c>AIDOTNET_*</c> environment variable, now deprecated (the older
/// <c>AIDOTNET_GRAPHSTEP_DIAG=1</c> for <see cref="TraceGraphSteps"/>): a variable is read only while its switch has
/// never been set, with a warning the first time, and a set switch always wins over it.
/// </remarks>
public static class CompiledTrainingDiagnostics
{
    private const string LegacyGraphStepVariable = "AIDOTNET_GRAPHSTEP_DIAG";
    private static int _traceGraphSteps = -1;   // -1: never set, the deprecated variable decides
    private static int _legacyGraphSteps = -1;  // -1: not read yet
    private static int _legacyWarned;
    private static int _traceIdleLoans;
    private static int _recordCaptureAllocationStacks;
    private const string Owner = nameof(CompiledTrainingDiagnostics) + ".";

    internal static readonly LegacyEnvironmentOption<bool> MeasureGradientPoolOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_COMPILED_GRAD_POOL_MEASURE", Owner + nameof(MeasureGradientPool), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> TraceGradientPoolOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_GRAD_POOL_DIAG", Owner + nameof(TraceGradientPool), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> TraceGraphCaptureOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_GRAPH_CAPTURE_DEBUG", Owner + nameof(TraceGraphCapture), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> TraceOptimizerOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_OPT_DIAG", Owner + nameof(TraceOptimizer), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> DumpOpHistogramOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_PLAN_HISTOGRAM", Owner + nameof(DumpOpHistogram), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<string?> OpHistogramFileOption = LegacyEnvironmentParse.Path(
        "AIDOTNET_PLAN_HISTOGRAM_FILE", Owner + nameof(OpHistogramFile), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> ProfileStepsOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_PROFILE_STEP", Owner + nameof(ProfileSteps), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> DumpStepProfileOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_STEP_PROF", Owner + nameof(DumpStepProfile), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<string?> StepProfileFileOption = LegacyEnvironmentParse.Path(
        "AIDOTNET_STEP_PROF_PATH", Owner + nameof(StepProfileFile), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> SynchronizeProfiledStepsOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_STEP_PROF_SYNC", Owner + nameof(SynchronizeProfiledSteps), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> TimeStepsOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_STEP_TIMING", Owner + nameof(TimeSteps), readEveryTime: false);

    internal static readonly LegacyEnvironmentOption<bool> TraceInferenceGraphOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_INFGRAPH_DIAG", Owner + nameof(TraceInferenceGraph), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> TraceFp16FusedBackwardOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_FP16_FUSED_DIAG", Owner + nameof(TraceFp16FusedBackward), readEveryTime: false);

    /// <summary>The on/off diagnostics with a deprecated variable, for tests that cover each one.</summary>
    internal static System.Collections.Generic.IReadOnlyList<LegacyEnvironmentOption<bool>> Switches { get; } = new[]
    {
        MeasureGradientPoolOption, TraceGradientPoolOption, TraceGraphCaptureOption, TraceOptimizerOption,
        DumpOpHistogramOption, ProfileStepsOption, DumpStepProfileOption, SynchronizeProfiledStepsOption, TimeStepsOption,
        TraceInferenceGraphOption, TraceFp16FusedBackwardOption,
    };

    /// <summary>Traces why a compiled inference plan's CUDA graph captured or replayed, to the graph-capture
    /// diagnostics file. Replaces <c>AIDOTNET_INFGRAPH_DIAG=1</c>.</summary>
    public static bool TraceInferenceGraph { get => TraceInferenceGraphOption.Value; set => TraceInferenceGraphOption.Set(value); }

    /// <summary>Traces the mixed-precision graph backward's fused paths. Replaces <c>AIDOTNET_FP16_FUSED_DIAG=1</c>.</summary>
    public static bool TraceFp16FusedBackward { get => TraceFp16FusedBackwardOption.Value; set => TraceFp16FusedBackwardOption.Set(value); }

    /// <summary>The file diagnostics with a deprecated variable, for tests that cover each one.</summary>
    internal static System.Collections.Generic.IReadOnlyList<LegacyEnvironmentOption<string?>> Files { get; } = new[]
    {
        OpHistogramFileOption, StepProfileFileOption,
    };

    /// <summary>
    /// Measures, once per compile, how much gradient storage the backward gradient pool saves, and traces it.
    /// Replaces <c>AIDOTNET_COMPILED_GRAD_POOL_MEASURE=1</c>.
    /// </summary>
    public static bool MeasureGradientPool { get => MeasureGradientPoolOption.Value; set => MeasureGradientPoolOption.Set(value); }

    /// <summary>
    /// Traces the storage a compiled plan retains (gradient pools, workspaces) and the first run of host kernels whose
    /// storage it pools. Replaces <c>AIDOTNET_GRAD_POOL_DIAG=1</c>.
    /// </summary>
    public static bool TraceGradientPool { get => TraceGradientPoolOption.Value; set => TraceGradientPoolOption.Set(value); }

    /// <summary>
    /// Writes why CUDA-graph capture of a step, an op or an inference graph engaged or fell back, to
    /// <c>aidotnet_graphcapture_diag.txt</c> under the temp directory and to <see cref="System.Diagnostics.Trace"/>.
    /// Replaces <c>AIDOTNET_GRAPH_CAPTURE_DEBUG=1</c>.
    /// </summary>
    public static bool TraceGraphCapture { get => TraceGraphCaptureOption.Value; set => TraceGraphCaptureOption.Set(value); }

    /// <summary>Traces the compiled optimizer's first parameter updates. Replaces <c>AIDOTNET_OPT_DIAG=1</c>.</summary>
    public static bool TraceOptimizer { get => TraceOptimizerOption.Value; set => TraceOptimizerOption.Set(value); }

    /// <summary>
    /// Writes the op histogram of the first compiled plan replayed to <see cref="OpHistogramFile"/>. Replaces
    /// <c>AIDOTNET_PLAN_HISTOGRAM=1</c>.
    /// </summary>
    public static bool DumpOpHistogram { get => DumpOpHistogramOption.Value; set => DumpOpHistogramOption.Set(value); }

    /// <summary>
    /// Where <see cref="DumpOpHistogram"/> writes, or null for <c>aidotnet_plan_histogram.txt</c> under the temp
    /// directory. Replaces <c>AIDOTNET_PLAN_HISTOGRAM_FILE</c>.
    /// </summary>
    public static string? OpHistogramFile { get => OpHistogramFileOption.Value; set => OpHistogramFileOption.Set(value); }

    /// <summary>Times each forward action and backward delegate of a step (a per-op split, traced). Replaces
    /// <c>AIDOTNET_PROFILE_STEP=1</c>.</summary>
    public static bool ProfileSteps { get => ProfileStepsOption.Value; set => ProfileStepsOption.Set(value); }

    /// <summary>
    /// Profiles steps as <see cref="ProfileSteps"/> does and also writes the profile to <see cref="StepProfileFile"/>
    /// every few steps. Replaces <c>AIDOTNET_STEP_PROF=1</c>.
    /// </summary>
    public static bool DumpStepProfile { get => DumpStepProfileOption.Value; set => DumpStepProfileOption.Set(value); }

    /// <summary>
    /// Where <see cref="DumpStepProfile"/> writes, or null for <c>aidotnet_stepprof.txt</c> under the temp directory.
    /// Replaces <c>AIDOTNET_STEP_PROF_PATH</c>.
    /// </summary>
    public static string? StepProfileFile { get => StepProfileFileOption.Value; set => StepProfileFileOption.Set(value); }

    /// <summary>
    /// With step profiling on and an uncaptured step: synchronizes the stream after each timed action, so a per-op time
    /// is that op's device time rather than its enqueue time (the step's total then means little). Replaces
    /// <c>AIDOTNET_STEP_PROF_SYNC=1</c>.
    /// </summary>
    public static bool SynchronizeProfiledSteps
    {
        get => SynchronizeProfiledStepsOption.Value;
        set => SynchronizeProfiledStepsOption.Set(value);
    }

    /// <summary>Records each step's forward, backward and optimizer wall time. Replaces <c>AIDOTNET_STEP_TIMING=1</c>.</summary>
    public static bool TimeSteps { get => TimeStepsOption.Value; set => TimeStepsOption.Set(value); }

    /// <summary>
    /// Traces each captured training step: the graph's segments, the memory a capture pinned (allocated during the
    /// capture vs existing before it), and the checkpoint schedule.
    /// </summary>
    public static bool TraceGraphSteps
    {
        get => GraphStepTraceEnabled;
        set => Volatile.Write(ref _traceGraphSteps, value ? 1 : 0);
    }

    /// <summary>Traces idle step-memory loans: what is lent between steps, and where a loan had to be moved.</summary>
    public static bool TraceIdleLoans
    {
        get => Volatile.Read(ref _traceIdleLoans) != 0;
        set => Volatile.Write(ref _traceIdleLoans, value ? 1 : 0);
    }

    /// <summary>
    /// Records the call stack of every device allocation made while a CUDA graph is being captured, so a capture that
    /// pins memory can be traced to its allocation site. Expensive: one stack trace per allocation.
    /// </summary>
    public static bool RecordCaptureAllocationStacks
    {
        get => Volatile.Read(ref _recordCaptureAllocationStacks) != 0;
        set => Volatile.Write(ref _recordCaptureAllocationStacks, value ? 1 : 0);
    }

    internal static bool GraphStepTraceEnabled
    {
        get
        {
            int set = Volatile.Read(ref _traceGraphSteps);
            if (set >= 0) return set != 0;
            int legacy = Volatile.Read(ref _legacyGraphSteps);
            if (legacy < 0)
            {
                legacy = Environment.GetEnvironmentVariable(LegacyGraphStepVariable) == "1" ? 1 : 0;
                Volatile.Write(ref _legacyGraphSteps, legacy);
            }
            if (legacy == 0) return false;
            if (Interlocked.Exchange(ref _legacyWarned, 1) == 0)
                System.Diagnostics.Trace.TraceWarning(
                    $"{LegacyGraphStepVariable} is deprecated and will be removed: set {nameof(CompiledTrainingDiagnostics)}."
                    + $"{nameof(TraceGraphSteps)} instead, which wins over it once set.");
            return true;
        }
    }

    /// <summary>Tests: back to never set, and forgets the deprecated variable's cached reading and the warning.</summary>
    internal static void ResetForTests()
    {
        Volatile.Write(ref _traceGraphSteps, -1);
        Volatile.Write(ref _legacyGraphSteps, -1);
        Volatile.Write(ref _legacyWarned, 0);
        Volatile.Write(ref _traceIdleLoans, 0);
        Volatile.Write(ref _recordCaptureAllocationStacks, 0);
        foreach (var option in Switches) option.ResetForTests();
        foreach (var option in Files) option.ResetForTests();
    }
}
