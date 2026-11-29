// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Reflection;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DevicePrimitives;
using AiDotNet.Tensors.Engines.DirectGpu;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>Serializes the tests that set process-wide switches and the environment variables they replace.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class LegacyEnvironmentSwitchCollection
{
    public const string Name = "LegacyEnvironmentSwitches";
}

/// <summary>
/// #1838: every runtime switch of compiled training and the direct GPU engine that was read from an <c>AIDOTNET_*</c>
/// environment variable is a typed option now. The variable is a deprecated fallback: it applies while the option has
/// never been set, warns exactly once, and a set option always wins over it. One row per variable, through the public
/// property that replaces it.
/// </summary>
[Collection(LegacyEnvironmentSwitchCollection.Name)]
public sealed class LegacyEnvironmentSwitchTests
{
    // Every switch #1838 lists, plus the compiled-training switches beside them it did not list, and #1803's threshold.
    public static IEnumerable<object[]> Variables() => new[]
    {
        // Compiled-training behaviour (#1838's list).
        "AIDOTNET_ANALYTIC_FORWARD", "AIDOTNET_COMPILED_EXACT_GRAD_WRITES", "AIDOTNET_COMPILED_FORWARD_POOL",
        "AIDOTNET_COMPILED_GRAD_POOL", "AIDOTNET_COMPILED_GRAD_VIEWS", "AIDOTNET_COMPILED_INPUT_GRADS",
        "AIDOTNET_COMPILED_RESIDENT_STEP", "AIDOTNET_COMPILED_ZERO_ACCUMULATING_ONLY", "AIDOTNET_CONV_EPILOGUE_FUSION",
        "AIDOTNET_CONV_POOL_BACKWARD_FUSION", "AIDOTNET_CONV_SHORTCUT_FUSION", "AIDOTNET_CPU_POOL_ALIAS_GRADS",
        "AIDOTNET_CROSS_LAYER_FUSION", "AIDOTNET_CUDA_GRAPH_STEP", "AIDOTNET_GPU_FORWARD_LEASES",
        "AIDOTNET_GPU_LEND_FORWARD_SLOTS", "AIDOTNET_GPU_OFFLOAD", "AIDOTNET_GPU_POOL_ALIAS_GRADS",
        "AIDOTNET_GPU_PREFER_GENERIC", "AIDOTNET_GPU_RELEASE_BEFORE_CAPTURE", "AIDOTNET_GPU_SCRATCH_LEASES",
        "AIDOTNET_SGD_PINGPONG", "AIDOTNET_SLICE_PREFIX_FUSION",
        // Compiled-training behaviour read the same way in the plan's other files.
        "AIDOTNET_GPU_WEIGHTNORM_WORKSPACE", "AIDOTNET_CPU_WEIGHTNORM_WORKSPACE", "AIDOTNET_COMPILED_OWNED_LEAF_INPUT_REUSE",
        "AIDOTNET_INFERENCE_PRIVATE_GRADIENT_RETURN", "AIDOTNET_COMPILED_WEIGHTNORM_FORWARD_SHARE",
        "AIDOTNET_COMPILED_WEIGHTED_GRADIENT_PACKING",
        // Direct GPU engine behaviour.
        "AIDOTNET_DIRECTGPU_BACKENDS", "AIDOTNET_DIRECTGPU_STRICT_FP64", "AIDOTNET_GEMM_VALIDATE",
        // Diagnostics.
        "AIDOTNET_COMPILED_GRAD_POOL_MEASURE", "AIDOTNET_GPU_CAPTURE_TRACE", "AIDOTNET_GPU_DOWNLOAD_TRACE",
        "AIDOTNET_GPU_DOWNLOAD_TRACE_FILE", "AIDOTNET_GPU_MEMTRACK", "AIDOTNET_GPU_MEMTRACK_DEPTH",
        "AIDOTNET_GPU_MEMTRACK_FILE", "AIDOTNET_GPU_MEMTRACK_PEAKDUMP", "AIDOTNET_GRAD_POOL_DIAG",
        "AIDOTNET_GRAPH_CAPTURE_DEBUG", "AIDOTNET_OPT_DIAG", "AIDOTNET_PLAN_HISTOGRAM", "AIDOTNET_PLAN_HISTOGRAM_FILE",
        "AIDOTNET_PROFILE_STEP", "AIDOTNET_STEP_PROF", "AIDOTNET_STEP_PROF_PATH", "AIDOTNET_STEP_PROF_SYNC",
        "AIDOTNET_STEP_TIMING",
        // The rest of compiled training (inference graphs, fused optimizer, auto-compile, trace outputs, FP16 plans).
        "AIDOTNET_INFERENCE_CUDA_GRAPH", "AIDOTNET_INFGRAPH_DIAG", "AIDOTNET_FUSED_OPT_PARALLEL",
        "AIDOTNET_FUSED_OPT_PARALLEL_MIN", "AIDOTNET_COMPILE_MIN_ELEMENTS", "AIDOTNET_GPU_DEFER_TRACE_OUTPUTS",
        "AIDOTNET_CPU_DEFER_TRACE_OUTPUTS", "AIDOTNET_FP16_PAGING", "AIDOTNET_FP16_GPU_CACHE", "AIDOTNET_FP16_NO_FREE",
        "AIDOTNET_FP16_NO_SCRATCH_FREE", "AIDOTNET_FP16_FUSED_DIAG",
        // The rest of the direct GPU tensor engine.
        "AIDOTNET_AUTOCAST_CONV", "AIDOTNET_GPU_INFERENCE_CHANNEL_BIAS_LEAKY", "AIDOTNET_GPU_INFERENCE_CHANNEL_BIAS_RESIDUAL",
        "AIDOTNET_GPU_INFERENCE_CONV_BIAS_RESIDUAL", "AIDOTNET_SDPA_DECOMPOSE", "AIDOTNET_FP16_CONV", "AIDOTNET_FP16_ACT",
        "AIDOTNET_FP16_FWD_STORE", "AIDOTNET_RESIDENT_INPLACE", "AIDOTNET_ACT_CACHE_MANAGED_MB", "AIDOTNET_MHA_DIAG",
        "AIDOTNET_STALE_DROP_TRACE", "AIDOTNET_RESIDENT_SYNC_DEBUG", "AIDOTNET_TAPE_BAIL_STATS",
        // #1803 (and the older megabyte form of the same threshold).
        "AIDOTNET_GPU_POOL_RELEASE_THRESHOLD_BYTES", "AIDOTNET_CUDA_MEMPOOL_RELEASE_THRESHOLD_MB",
    }.Select(v => new object[] { v });

    // A switch under test: its option, a value the variable sets (not the default) as text and as the option's value,
    // and a different value for the typed option to win with.
    private sealed record Row(object Option, string Variable, string Replacement, string LegacyText, object? LegacyValue,
        object? TypedValue, Action Reset);

    private static IEnumerable<Row> Rows()
    {
        foreach (var o in CompiledTrainingOptions.All) yield return Bool(o);
        foreach (var o in CompiledTrainingDiagnostics.Switches) yield return Bool(o);
        foreach (var o in CompiledTrainingDiagnostics.Files) yield return Text(o);
        foreach (var o in GpuMemoryTracker.Switches) yield return Bool(o);
        foreach (var o in GpuMemoryTracker.Files) yield return Text(o);
        foreach (var o in DirectGpuEngineOptions.Switches) yield return Bool(o);
        var cacheMb = DirectGpuEngineOptions.ActivationCacheHostMegabytesOption;
        yield return new Row(cacheMb, cacheMb.Variable, cacheMb.Replacement, "512", 512L, 0L, cacheMb.ResetForTests);
        var minElements = CompiledTrainingOptions.MinCompiledForwardElementsOption;
        yield return new Row(minElements, minElements.Variable, minElements.Replacement, "4096", 4096L, 77L,
            minElements.ResetForTests);
        var parallelMin = CompiledTrainingOptions.FusedOptimizerParallelMinElementsOption;
        yield return new Row(parallelMin, parallelMin.Variable, parallelMin.Replacement, "1024", 1024, 2048,
            parallelMin.ResetForTests);
        yield return Bool(GpuBackendOptions.StrictFp64FallbackOption);
        yield return Bool(GpuBackendOptions.ValidateGemmOption);
        var depth = GpuMemoryTracker.StackDepthOption;
        yield return new Row(depth, depth.Variable, depth.Replacement, "12", 12, 3, depth.ResetForTests);
        var order = GpuBackendOptions.BackendOrderOption;
        yield return new Row(order, order.Variable, order.Replacement, "none", Array.Empty<GpuBackendType>(),
            new[] { GpuBackendType.OpenCl }, GpuBackendOptions.ResetForTests);
        Action resetThreshold = () =>
        {
            GpuMemoryBudget.ResetPoolReleaseThresholdForTests();
            // The typed set reached the live CUDA backends: put their pools back on their own thresholds. That reads
            // the threshold, so forget the reading again: the next read must see the variable as the test sets it.
            AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.ApplyPoolReleaseThresholdToLiveBackends();
            GpuMemoryBudget.ResetPoolReleaseThresholdForTests();
        };
        var threshold = GpuMemoryBudget.PoolReleaseThresholdOption;
        yield return new Row(threshold, threshold.Variable, threshold.Replacement, "1048576", (long?)1048576, null,
            resetThreshold);
        var thresholdMb = GpuMemoryBudget.PoolReleaseThresholdMegabytesOption;
        yield return new Row(thresholdMb, thresholdMb.Variable, thresholdMb.Replacement, "64", (long?)(64L << 20), null,
            resetThreshold);
    }

    // The variable's text that turns the switch away from its default ("0" or "1", whichever the switch reads so).
    private static Row Bool(LegacyEnvironmentOption<bool> o)
        => new(o, o.Variable, o.Replacement, new[] { "0", "1" }.First(t => o.Parse(t) != o.Default), !o.Default,
            o.Default, o.ResetForTests);

    private static Row Text(LegacyEnvironmentOption<string?> o)
        => new(o, o.Variable, o.Replacement, "legacy-" + o.Variable + ".txt", "legacy-" + o.Variable + ".txt",
            "typed.txt", o.ResetForTests);

    [Theory]
    [MemberData(nameof(Variables))]
    public void The_typed_option_overrides_the_deprecated_variable_which_warns_once(string variable)
    {
        var row = Rows().SingleOrDefault(r => r.Variable == variable);
        Assert.True(row is not null, $"{variable} has no typed option.");
        var property = PublicProperty(row!.Replacement);
        string? previous = Environment.GetEnvironmentVariable(variable);
        using var warnings = new WarningRecorder(variable);
        row.Reset();
        try
        {
            // The variable decides while the option is unset, and warns the first time only.
            Environment.SetEnvironmentVariable(variable, row.LegacyText);
            AssertValue(row.LegacyValue, property.GetValue(null));
            AssertValue(row.LegacyValue, property.GetValue(null));
            Assert.Equal(1, warnings.Count);
            Assert.Contains(row.Replacement, warnings.Messages.Single());

            // A set option wins over the variable, which is not read (nor warned about) again.
            property.SetValue(null, row.TypedValue);
            AssertValue(row.TypedValue, property.GetValue(null));
            Environment.SetEnvironmentVariable(variable, null);
            AssertValue(row.TypedValue, property.GetValue(null));
            Assert.Equal(1, warnings.Count);
        }
        finally
        {
            Environment.SetEnvironmentVariable(variable, previous);
            row.Reset();
        }
    }

    [Fact]
    public void Every_option_with_a_deprecated_variable_is_covered()
    {
        var covered = new HashSet<string>(Variables().Select(v => (string)v[0]));
        var missing = Rows().Select(r => r.Variable).Where(v => !covered.Contains(v)).ToList();
        Assert.True(missing.Count == 0, "Not covered: " + string.Join(", ", missing));
    }

    [Fact]
    public void Without_the_option_or_the_variable_the_default_applies_without_a_warning()
    {
        var option = CompiledTrainingOptions.CudaGraphStepOption;
        string? previous = Environment.GetEnvironmentVariable(option.Variable);
        using var warnings = new WarningRecorder(option.Variable);
        option.ResetForTests();
        try
        {
            Environment.SetEnvironmentVariable(option.Variable, null);
            Assert.True(CompiledTrainingOptions.CudaGraphStep);
            Assert.Equal(0, warnings.Count);
        }
        finally
        {
            Environment.SetEnvironmentVariable(option.Variable, previous);
            option.ResetForTests();
        }
    }

    [Fact]
    public void An_empty_backend_order_disables_the_direct_gpu_backends_with_a_warning()
    {
        using var warnings = new WarningRecorder("Direct GPU backends are disabled");
        GpuBackendOptions.ResetForTests();
        try
        {
            GpuBackendOptions.BackendOrder = Array.Empty<GpuBackendType>();
            using var engine = new DirectGpuEngine();
            Assert.False(engine.IsAvailable);
            Assert.Equal(1, warnings.Count);
            Assert.Contains("GpuBackendOptions.BackendOrder is empty", warnings.Messages.Single());
        }
        finally
        {
            GpuBackendOptions.ResetForTests();
        }
    }

    [Fact]
    public void A_backend_order_lists_each_backend_once_and_only_gpu_backends()
    {
        GpuBackendOptions.ResetForTests();
        try
        {
            GpuBackendOptions.BackendOrder = new[] { GpuBackendType.Vulkan, GpuBackendType.Cuda, GpuBackendType.Vulkan };
            Assert.Equal(new[] { GpuBackendType.Vulkan, GpuBackendType.Cuda }, GpuBackendOptions.BackendOrder);
            Assert.Throws<ArgumentOutOfRangeException>(() => GpuBackendOptions.BackendOrder = new[] { GpuBackendType.None });
        }
        finally
        {
            GpuBackendOptions.ResetForTests();
        }
    }

    private static PropertyInfo PublicProperty(string replacement)
    {
        int dot = replacement.LastIndexOf('.');
        string typeName = replacement.Substring(0, dot), propertyName = replacement.Substring(dot + 1);
        var type = typeof(CompiledTrainingOptions).Assembly.GetTypes()
            .Single(t => t.IsPublic && t.Name == typeName);
        var property = type.GetProperty(propertyName, BindingFlags.Public | BindingFlags.Static);
        Assert.True(property is not null && property.CanWrite, $"{replacement} is not a settable public property.");
        return property!;
    }

    private static void AssertValue(object? expected, object? actual)
    {
        if (expected is System.Collections.IEnumerable e && expected is not string)
            Assert.Equal(e.Cast<object>(), ((System.Collections.IEnumerable)actual!).Cast<object>());
        else
            Assert.Equal(expected, actual);
    }

    /// <summary>Records the trace warnings that mention a text, for as long as it is not disposed.</summary>
    internal sealed class WarningRecorder : TraceListener
    {
        private readonly string _filter;
        private readonly List<string> _messages = new();

        internal WarningRecorder(string filter)
        {
            _filter = filter;
            Trace.Listeners.Add(this);
        }

        internal IReadOnlyList<string> Messages { get { lock (_messages) return _messages.ToList(); } }

        internal int Count => Messages.Count;

        public override void TraceEvent(TraceEventCache? eventCache, string source, TraceEventType eventType, int id,
            string? message)
        {
            if (eventType == TraceEventType.Warning && message is not null && message.Contains(_filter))
                lock (_messages) _messages.Add(message);
        }

        public override void TraceEvent(TraceEventCache? eventCache, string source, TraceEventType eventType, int id,
            string? format, params object?[]? args)
            => TraceEvent(eventCache, source, eventType, id, args is null || format is null ? format : string.Format(format, args));

        public override void Write(string? message) { }

        public override void WriteLine(string? message) { }

        protected override void Dispose(bool disposing)
        {
            Trace.Listeners.Remove(this);
            base.Dispose(disposing);
        }
    }
}
