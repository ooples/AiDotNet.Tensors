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
        // #1803.
        "AIDOTNET_GPU_POOL_RELEASE_THRESHOLD_BYTES",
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
        yield return Bool(GpuBackendOptions.StrictFp64FallbackOption);
        yield return Bool(GpuBackendOptions.ValidateGemmOption);
        var depth = GpuMemoryTracker.StackDepthOption;
        yield return new Row(depth, depth.Variable, depth.Replacement, "12", 12, 3, depth.ResetForTests);
        var order = GpuBackendOptions.BackendOrderOption;
        yield return new Row(order, order.Variable, order.Replacement, "none", Array.Empty<GpuBackendType>(),
            new[] { GpuBackendType.OpenCl }, GpuBackendOptions.ResetForTests);
        var threshold = GpuMemoryBudget.PoolReleaseThresholdOption;
        yield return new Row(threshold, threshold.Variable, threshold.Replacement, "1048576", (long?)1048576, null,
            () =>
            {
                threshold.ResetForTests();
                // The typed set reached the live CUDA backends: put their pools back on their own thresholds.
                AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.ApplyPoolReleaseThresholdToLiveBackends();
            });
    }

    private static Row Bool(LegacyEnvironmentOption<bool> o)
        => new(o, o.Variable, o.Replacement, o.Default ? "0" : "1", !o.Default, o.Default, o.ResetForTests);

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
