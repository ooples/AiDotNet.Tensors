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
        // CUDA backend and its code generation (CudaBackendOptions).
        "AIDOTNET_ALLOW_VENDOR_LIBRARIES", "AIDOTNET_CODEGEN_AUTOTUNE_CACHE", "AIDOTNET_REDUCTION_UNROLL",
        "AIDOTNET_FUSION_TILE_CACHE_DIR", "AIDOTNET_DECLARED_KERNELS_ARCH", "AIDOTNET_CUDNN_FWD_HEURISTIC",
        "AIDOTNET_CUBLASLT_AUTOTUNE", "AIDOTNET_CUBLASLT_FUSED", "AIDOTNET_BN_MASK_FROM_INPUT", "AIDOTNET_BN_SPLIT",
        "AIDOTNET_DISABLE_CUBLAS", "AIDOTNET_CONV_ENGINE_FPROP", "AIDOTNET_CONV_ENGINE_BACKWARD",
        "AIDOTNET_CE_WGRAD_BLOCKS_PER_SM", "AIDOTNET_CONV_TENSOR_CORES", "AIDOTNET_CONV_IMPLICIT_WGRAD",
        "AIDOTNET_CONV_IMPLICIT_DGRAD", "AIDOTNET_CONV_TRANSPOSE_GEMM", "AIDOTNET_CONV_GEMM_BACKWARD",
        "AIDOTNET_CUDNN_EXECUTION_DIAGNOSTICS", "AIDOTNET_CUDNN_NHWC_EPILOGUE", "AIDOTNET_TRANSPOSE_AS_CONV",
        "AIDOTNET_DECLARED_CSR_SPMM", "AIDOTNET_DECLARED_KERNELS", "AIDOTNET_DECLARED_SCRATCH_BUDGET_MB",
        "AIDOTNET_DECLARED_SCATTER_ROWS", "AIDOTNET_DECLARED_STRIDED", "AIDOTNET_CONV_S2K3_DGRAD", "AIDOTNET_CONV_S2K1_DGRAD",
        "AIDOTNET_GEMM_ROUTES", "AIDOTNET_MMA_RATE_SOURCE", "AIDOTNET_FP16_ACCUMULATE", "AIDOTNET_CONV_R8_FPROP",
        "AIDOTNET_CONV_R8_WGRAD", "AIDOTNET_CUDA_FUSED_GRU", "AIDOTNET_IMPLICIT_CONV", "AIDOTNET_SKINNY_GEMM",
        "AIDOTNET_SORTED_SCATTER", "AIDOTNET_GRAPH_STEP_IO", "AIDOTNET_CONV_PREACTIVATION", "AIDOTNET_TUNE_CAPTURED",
        "AIDOTNET_CUDA_GRAPH_PROBE", "AIDOTNET_CUDA_INCLUDE", "AIDOTNET_CUDA_DIR", "AIDOTNET_FP16_SETUP_DIAG",
        "AIDOTNET_GPU_POISON_UNINITIALIZED", "AIDOTNET_NO_VEC4", "AIDOTNET_CUBLAS_WORKSPACE", "AIDOTNET_CUBLAS_PREWARM",
        "AIDOTNET_KERNEL_LAUNCH_CHECK", "AIDOTNET_CUDA_ASYNC_ALLOC", "AIDOTNET_DISABLE_TF32", "AIDOTNET_CONV_TF32",
        "AIDOTNET_CONV_WINOGRAD_F4",
        // The other GPU backends (GpuBackendOptions).
        "AIDOTNET_KERNEL_CACHE_DIR", "AIDOTNET_METAL_BUFFER_POOL", "AIDOTNET_VULKAN_BUFFER_POOL",
        "AIDOTNET_WEBGPU_BUFFER_POOL", "AIDOTNET_GPU_PEAK_GFLOPS", "AIDOTNET_GPU_BANDWIDTH_GBS",
        "AIDOTNET_GPU_COMPUTE_UNITS", "AIDOTNET_GEMM_MIN_SWIZZLE_SIZE", "AIDOTNET_GEMM_MIN_DYNAMIC_SIZE",
        "AIDOTNET_GEMM_VARIANT", "AIDOTNET_GEMM_TRACE", "AIDOTNET_FORCE_DIRECT", "AIDOTNET_GEMM_TIMING",
        "AIDOTNET_GPU_VERBOSE", "AIDOTNET_GPU_PRECISE_MATH", "AIDOTNET_OPENCL_ALLOW_CPU", "AIDOTNET_DISABLE_OPENCL",
        "AIDOTNET_OPENCL_TRACE_CONTEXTS",
        // Direct GPU engine diagnostics and resident inference graphs (DirectGpuEngineOptions).
        "AIDOTNET_RESIDENT_AUDIT", "AIDOTNET_RESIDENT_AUDIT_PATH", "AIDOTNET_BUFFER_ALLOC_DIAG",
        "AIDOTNET_GPU_DIAGNOSTICS_DUMP", "AIDOTNET_GPU_FALLBACK_LOG", "AIDOTNET_GPU_LEASE_STRICT",
        "AIDOTNET_VALIDATE_SPARSE_INDICES", "AIDOTNET_DIRECTGPU_EXACT_TYPES_SPEED_FIRST", "AIDOTNET_INFGRAPH_TIMING",
        "AIDOTNET_INFGRAPH_TIMING_BREAKDOWN", "AIDOTNET_REPLAY_VERIFY", "AIDOTNET_RESIDENT_VERIFY",
        "AIDOTNET_INFGRAPH_WARMUP", "AIDOTNET_AUTOCAST", "AIDOTNET_VERBOSE_INIT", "AIDOTNET_GPU_COUNT",
        // Direct GPU engine residency and inference workspaces (DirectGpuEngineOptions).
        "AIDOTNET_GPU_RESIDENT_PARAMS", "AIDOTNET_GPU_SHARE_STEP_SCRATCH", "AIDOTNET_INFERENCE_BEST_FIT_IDLE_BUFFERS",
        "AIDOTNET_INFERENCE_WORKSPACE_HANDOFF",
        // Licensing (LicensingOptions).
        "AIDOTNET_LICENSE_KEY", "AIDOTNET_LICENSE_TOKEN", "AIDOTNET_LICENSE_SCOPE", "AIDOTNET_LICENSE_OFFLINE",
        // CPU parallelism (CpuParallelOptions).
        "AIDOTNET_CPU_CORES", "AIDOTNET_CPU_SPAN_GROUPS", "AIDOTNET_CPU_THREADS", "AIDOTNET_PIN_WORKERS",
        "AIDOTNET_POOL_THREADS", "AIDOTNET_ELEMENTWISE_GRAIN", "AIDOTNET_PFOS_CHUNK_CAP", "AIDOTNET_COOP_POOL",
        "AIDOTNET_PPE_SPINCOUNT", "AIDOTNET_PPE_COMPLETION_SPIN_US", "AIDOTNET_PPE_WARMWINDOW_US",
        "AIDOTNET_PPE_WARM_FULL_WIDTH", "AIDOTNET_PPE_STEAL_AFTER_US",
        // Tensor memory: pools, arenas, result recycling (TensorMemoryOptions).
        "AIDOTNET_AUTOTENSORCACHE_MAX_BYTES", "AIDOTNET_ALLOC_DIAG", "AIDOTNET_TAPE_ARENA_COLLECT",
        "AIDOTNET_ARENA_DIAG", "AIDOTNET_DISABLE_RESULT_RECYCLING", "AIDOTNET_RESULT_RECYCLE_MIN_BYTES",
        "AIDOTNET_RESULT_RECYCLE_COLLECT_BYTES", "AIDOTNET_RESULT_RECYCLE_CAP_BYTES",
        "AIDOTNET_RESULT_RECYCLE_FREE_BYTES", "AIDOTNET_RECYCLE_STRESS", "AIDOTNET_RECYCLE_TRACE_ESCAPES",
        "AIDOTNET_DISABLE_TENSOR_POOL", "AIDOTNET_ARENA_IDLE_RETENTION_MB", "AIDOTNET_STREAMING_POOL_NO_SWEEP",
        "AIDOTNET_DEBUG_CONTIG", "AIDOTNET_COW_CLONE", "AIDOTNET_FORCE_FRESH_ALLOCATIONS",
        // Autotuning and the tuned-kernel registry (AutotuneCache, TunedKernelPolicy, TunedKernelRegistry).
        "AIDOTNET_AUTOTUNE_CACHE_PATH", "AIDOTNET_KERNEL_REGISTRY", "AIDOTNET_KERNEL_REGISTRY_PERSIST",
        "AIDOTNET_KERNEL_TUNE_BUDGET_MS", "AIDOTNET_KERNEL_REGISTRY_LOG",
        // CPU engine kernels (CpuEngineOptions).
        "AIDOTNET_CACHEDB_MAXM", "AIDOTNET_ONEDNN_GEMM", "AIDOTNET_JIT_GEMM", "AIDOTNET_LAYERNORM_FUSED_FS64",
        "AIDOTNET_LN_FUSED_MAXBATCH", "AIDOTNET_LN_PARALLEL_MINWORK", "AIDOTNET_LN_PARALLEL_MINROWS",
        "AIDOTNET_LSTM_PARALLEL", "AIDOTNET_LSTM_PARALLEL_MINROWS", "AIDOTNET_MLP_ROW_STRIPES",
        "AIDOTNET_MHA_BATCH_FUSED", "AIDOTNET_MKL_RFFT", "AIDOTNET_MKL_RFFT_LIBRARY", "AIDOTNET_CPU_FUSED_OUTPUT_BIAS",
        "AIDOTNET_GROUPED_CONV2D", "AIDOTNET_FAST_MATH", "AIDOTNET_CONV1X1_GEMM", "AIDOTNET_DW_AVX512",
        "AIDOTNET_DIRECT_CONV_FWD_TASKS", "AIDOTNET_DIRECT_CONV_ROW512", "AIDOTNET_DIRECT_CONV_IL512",
        "AIDOTNET_DIRECT_CONV_AVX512", "AIDOTNET_JIT_GEMM_GRAIN", "AIDOTNET_GEMM_SMALLM_TILING", "AIDOTNET_JIT_SMALLK",
        "AIDOTNET_JIT_SMALLK_MAXK", "AIDOTNET_JIT_SMALLK_MINWORK", "AIDOTNET_JIT_SMALLK_MAXWORK",
        "AIDOTNET_JIT_SMALLK_MAXM", "AIDOTNET_JIT_SMALLK_MAXBTRAFFIC", "AIDOTNET_JIT_SPLITK",
        "AIDOTNET_GEMM_PARALLEL_MINWORK", "AIDOTNET_GEMM_MIN_FMAS_PER_CHUNK", "AIDOTNET_TRANSA_PACK_A",
        "AIDOTNET_NARROW512", "AIDOTNET_V512_DIRECT", "AIDOTNET_GEMM_PACK_STRIP", "AIDOTNET_SMALL_OUT_CONV",
        "AIDOTNET_SMALL_OUT_CONV_AVX512", "AIDOTNET_CONV_WINOGRAD",
        "AIDOTNET_CONV_TRANSPOSE_BATCHED_GEMM",
        "AIDOTNET_CONV_TRANSPOSE_COL_CAP", "AIDOTNET_CONV3X3_VARIANT", "AIDOTNET_DISABLE_ONEDNN",
        "AIDOTNET_ONEDNN_TRACE", "AIDOTNET_MATMUL_BLOCK_SIZE", "AIDOTNET_MATMUL_BLAS_THRESHOLD",
        "AIDOTNET_MATMUL_BLOCKED_THRESHOLD", "AIDOTNET_MATMUL_PARALLEL_THRESHOLD", "AIDOTNET_MATMUL_TRACE",
        // Engine selection (EngineOptions).
        "AIDOTNET_DISABLE_GPU", "AIDOTNET_QUIET",
        // Direct-PTX kernels (DirectPtxOptions).
        "AIDOTNET_DIRECT_PTX", "AIDOTNET_DIRECT_PTX_AUTOTUNE", "AIDOTNET_DIRECT_PTX_CACHE_CAPACITY",
        "AIDOTNET_DIRECT_PTX_CACHE_PATH", "AIDOTNET_KERNEL_ARTIFACTS_DIR",
        // The other GPU backends, continued (GpuBackendOptions).
        "AIDOTNET_DISABLE_KERNEL_CACHE", "AIDOTNET_VULKAN_SYNC_SUBMIT",
        // GPU GEMM selection and tuning (GpuGemmOptions).
        "AIDOTNET_GPU_GEMM_IMPL", "AIDOTNET_GPU_GEMM_VENDOR_THRESHOLD", "AIDOTNET_GPU_TUNE", "AIDOTNET_GPU_TUNE_TRIALS",
        "AIDOTNET_GPU_TUNE_DIAG", "AIDOTNET_GPU_TUNE_LOG", "AIDOTNET_GPU_TUNE_CSV", "AIDOTNET_GPU_TUNE_PROGRESS",
        "AIDOTNET_GPU_TUNE_HEARTBEAT", "AIDOTNET_GPU_TUNE_RESET", "AIDOTNET_GEMM_PROFILE",
        // Host waits, kernel diagnostics, telemetry, memory budget, graph-step tracing.
        "AIDOTNET_CUDA_CONTEXT_SCHEDULING", "AIDOTNET_GPU_KERNEL_DIAGNOSTICS", "AIDOTNET_GPU_SYNC_LAUNCHES",
        "AIDOTNET_TELEMETRY", "AIDOTNET_TELEMETRY_URL", "AIDOTNET_TELEMETRY_KEY", "AIDOTNET_TELEMETRY_NOTICE_SUPPRESS",
        "AIDOTNET_GPU_MEMORY_FRACTION", "AIDOTNET_GRAPHSTEP_DIAG",
        // Managed BLAS GEMM (BlasGemmOptions).
        "AIDOTNET_BLAS_AUTOTUNE_MEASURE", "AIDOTNET_AUTOTUNE_OFFLINE", "AIDOTNET_FORCE_MK", "AIDOTNET_DISABLE_GOTO",
        "AIDOTNET_GEMM_DETERMINISTIC_GOTO", "AIDOTNET_GEMM_BF16", "AIDOTNET_GEMM_FORWARD_PACKBOTH",
        "AIDOTNET_GEMM_WAVE_MC", "AIDOTNET_GEMM_MC", "AIDOTNET_GEMM_NC", "AIDOTNET_GEMM_KC", "AIDOTNET_THINM_GOTO_512",
        "AIDOTNET_AVX512_GEMM_TILE", "AIDOTNET_DISABLE_CCX", "AIDOTNET_CCX_1D", "AIDOTNET_CCX_KC", "AIDOTNET_CCX_MINM",
        "AIDOTNET_GEMM_HISTOGRAM", "AIDOTNET_GEMM_PF_DIST", "AIDOTNET_GEMM_PREFETCH", "AIDOTNET_GEMM_SINGLE_REGION",
        "AIDOTNET_AVX512_STREAMING",
        // Autodiff (AutodiffOptions).
        "AIDOTNET_BWD_MIN_WORK", "AIDOTNET_BWD_MAX_DOP", "AIDOTNET_BACKWARD_RECYCLE",
        "AIDOTNET_BACKWARD_RECYCLE_STRESS", "AIDOTNET_BACKWARD_RECYCLE_DIRTY", "AIDOTNET_COMPILED_BACKWARD",
        "AIDOTNET_BWD_TIMING", "AIDOTNET_GRAD_DEFER", "AIDOTNET_TAPE_OWNED_ARENA",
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

    // All rows: the ones above, then one for each other deprecated variable, found through the option fields themselves
    // so that a new option cannot go untested.
    private static IEnumerable<Row> AllRows()
    {
        var rows = Rows().ToList();
        var seen = new HashSet<string>(rows.Select(r => r.Variable));
        foreach (var option in OptionFields())
        {
            string variable = (string)option.GetType()
                .GetProperty("Variable", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(option)!;
            if (seen.Add(variable)) rows.Add(Generic(option));
        }
        return rows;
    }

    // Every static LegacyEnvironmentOption field of the library.
    private static IEnumerable<object> OptionFields()
        => typeof(CompiledTrainingOptions).Assembly.GetTypes()
            .SelectMany(t => t.GetFields(BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
            .Where(f => f.FieldType.IsGenericType && f.FieldType.GetGenericTypeDefinition() == typeof(LegacyEnvironmentOption<>))
            .Select(f => f.GetValue(null)!);

    // Any option: the first of these texts the option reads as something other than its default, and the default as the
    // typed value that must win over it.
    private static readonly string[] s_legacyCandidates =
        { "0", "1", "3", "12", "64", "128", "512", "2048", "auto", "driver", "probe", "fp16", "bf16", "vendor", "true", "pinned", "legacy-text" };

    private static Row Generic(object option)
    {
        var type = option.GetType();
        T Get<T>(string name) => (T)type.GetProperty(name, BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(option)!;
        var parse = type.GetMethod("Parse", BindingFlags.Instance | BindingFlags.NonPublic)!;
        object? defaultValue = type.GetProperty("Default", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(option);
        string variable = Get<string>("Variable");
        // A candidate the option rejects (a parser that throws on a malformed value, as the variable always did) is not
        // a value it can be set to: try the next.
        bool Differs(string t)
        {
            try { return !Equals(parse.Invoke(option, new object[] { t }), defaultValue); }
            catch (TargetInvocationException e) when (e.InnerException is InvalidOperationException) { return false; }
        }
        string? text = s_legacyCandidates.FirstOrDefault(Differs);
        Assert.True(text is not null, $"No test text sets {variable} away from its default.");
        var reset = type.GetMethod("ResetForTests", BindingFlags.Instance | BindingFlags.NonPublic)!;
        return new Row(option, variable, Get<string>("Replacement"), text!, parse.Invoke(option, new object[] { text! }),
            defaultValue, () => reset.Invoke(option, null));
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
        var row = AllRows().SingleOrDefault(r => r.Variable == variable);
        Assert.True(row is not null, $"{variable} has no typed option.");
        var property = PublicProperty(row!.Replacement);
        string? previous = Environment.GetEnvironmentVariable(variable);
        // Load the option's owner first, as an earlier test or a training run would: a value captured when the type
        // initializes would then miss the variable set below.
        _ = property.GetValue(null);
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
        var missing = AllRows().Select(r => r.Variable).Where(v => !covered.Contains(v)).ToList();
        Assert.True(missing.Count == 0, "Not covered: " + string.Join(", ", missing));
    }

    // Files that read variables through a computed name, all of them the platform's (PATH, LD_LIBRARY_PATH, VIRTUAL_ENV,
    // CONDA_PREFIX, ROCM_PATH, HIP_PATH), none of the library's.
    private static readonly HashSet<string> s_platformVariableReaders = new(StringComparer.Ordinal)
    {
        "src/AiDotNet.Tensors/Engines/DirectGpu/CUDA/NvrtcNativeBindings.cs",
        "src/AiDotNet.Tensors/Engines/DirectGpu/HIP/HipBlasNative.cs",
    };

    /// <summary>
    /// Direct AIDOTNET_* reads per source file: <c>GetEnvironmentVariable</c> with an <c>"AIDOTNET_</c> literal or with
    /// any constant declared anywhere in src as an <c>"AIDOTNET_</c> string (qualified or not), plus one for a file that
    /// enumerates the environment (<c>GetEnvironmentVariables()</c>) for an <c>"AIDOTNET_</c> prefix, plus every read
    /// through a computed name outside the platform-variable readers.
    /// </summary>
    internal static Dictionary<string, int> CountDirectAidotnetReads(string repositoryRoot)
    {
        var files = System.IO.Directory.EnumerateFiles(System.IO.Path.Combine(repositoryRoot, "src"), "*.cs",
                System.IO.SearchOption.AllDirectories)
            .Where(f => !f.Contains(System.IO.Path.DirectorySeparatorChar + "bin" + System.IO.Path.DirectorySeparatorChar)
                        && !f.Contains(System.IO.Path.DirectorySeparatorChar + "obj" + System.IO.Path.DirectorySeparatorChar))
            .ToDictionary(f => f, System.IO.File.ReadAllText);
        var constantPattern = new System.Text.RegularExpressions.Regex(@"const\s+string\s+(\w+)\s*=\s*""AIDOTNET_");
        var constants = files.Values.SelectMany(t => constantPattern.Matches(t).Cast<System.Text.RegularExpressions.Match>())
            .Select(m => m.Groups[1].Value).Distinct().OrderBy(n => n, StringComparer.Ordinal).ToList();
        string alternatives = constants.Count == 0 ? "(?!)" : string.Join("|", constants);
        var readPattern = new System.Text.RegularExpressions.Regex(
            @"GetEnvironmentVariable\(\s*(?:""AIDOTNET_|(?:[\w.]+\.)?(?:" + alternatives + @")\b)");
        // A read through a computed name (a helper taking the variable as a parameter) hides which variable it reads, so
        // it counts too, except in the files that read only the platform's own variables that way.
        var dynamicPattern = new System.Text.RegularExpressions.Regex(@"GetEnvironmentVariable\(\s*(?!"")([^)]*)\)");
        // A string constant names its variable (the AIDOTNET_ ones are counted above), so it is not a computed name.
        var anyConstantPattern = new System.Text.RegularExpressions.Regex(@"const\s+string\s+(\w+)\s*=\s*""");
        string anyConstant = string.Join("|", files.Values
            .SelectMany(t => anyConstantPattern.Matches(t).Cast<System.Text.RegularExpressions.Match>())
            .Select(m => m.Groups[1].Value).Distinct().DefaultIfEmpty("(?!)"));
        var constantArgument = new System.Text.RegularExpressions.Regex(@"^\s*(?:[\w.]+\.)?(?:" + anyConstant + @")\s*$");
        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var pair in files)
        {
            string relative = pair.Key.Substring(repositoryRoot.Length + 1).Replace('\\', '/');
            if (relative == "src/AiDotNet.Tensors/Engines/LegacyEnvironmentOption.cs") continue;
            int n = readPattern.Matches(pair.Value).Count;
            if (!s_platformVariableReaders.Contains(relative))
                n += dynamicPattern.Matches(pair.Value).Cast<System.Text.RegularExpressions.Match>()
                    .Count(m => !constantArgument.IsMatch(m.Groups[1].Value));
            if (pair.Value.Contains("GetEnvironmentVariables(") && pair.Value.Contains("\"AIDOTNET_")) n++;
            if (n > 0) counts[relative] = n;
        }
        return counts;
    }

    [Fact]
    public void No_source_file_reads_an_AIDOTNET_variable_outside_the_legacy_option_helper()
    {
        var root = new System.IO.DirectoryInfo(AppContext.BaseDirectory);
        while (root is not null && !System.IO.Directory.Exists(System.IO.Path.Combine(root.FullName, "src", "AiDotNet.Tensors")))
            root = root.Parent;
        Assert.True(root is not null, "The repository root was not found above " + AppContext.BaseDirectory);
        var readers = CountDirectAidotnetReads(root!.FullName);
        var direct = readers.Select(r => r.Key + " (" + r.Value + ")").OrderBy(f => f, StringComparer.Ordinal).ToList();
        Assert.True(direct.Count == 0, "Read AIDOTNET_* directly; use LegacyEnvironmentOption: " + string.Join(", ", direct));
    }

    [Fact]
    public void The_read_scan_sees_literal_constant_and_qualified_constant_reads()
    {
        string root = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "aidotnet-scan-" + Guid.NewGuid().ToString("N"));
        string dir = System.IO.Path.Combine(root, "src", "X");
        System.IO.Directory.CreateDirectory(dir);
        try
        {
            System.IO.File.WriteAllText(System.IO.Path.Combine(dir, "A.cs"),
                "class A { const string V = \"AIDOTNET_A\"; void F() { System.Environment.GetEnvironmentVariable(\"AIDOTNET_B\"); System.Environment.GetEnvironmentVariable(V); } }");
            System.IO.File.WriteAllText(System.IO.Path.Combine(dir, "B.cs"),
                "class B { void F() { System.Environment.GetEnvironmentVariable(A.V); System.Environment.GetEnvironmentVariable(\"PATH\"); } }");
            System.IO.File.WriteAllText(System.IO.Path.Combine(dir, "C.cs"),
                "class C { static string? R(string name) => System.Environment.GetEnvironmentVariable(name); bool F() => R(\"AIDOTNET_C\") == \"1\"; }");
            var counts = CountDirectAidotnetReads(root);
            Assert.Equal(2, counts["src/X/A.cs"]);
            Assert.Equal(1, counts["src/X/B.cs"]);
            Assert.Equal(1, counts["src/X/C.cs"]);
        }
        finally { System.IO.Directory.Delete(root, recursive: true); }
    }

    [Fact]
    public void Direct_ptx_feature_set_wins_over_its_deprecated_variable_even_when_empty()
    {
        string suffix = "TESTFEATURE_" + Guid.NewGuid().ToString("N").ToUpperInvariant();
        string variable = "AIDOTNET_DIRECT_PTX_" + suffix;
        var previous = DirectPtxOptions.EnabledFeatures;
        Environment.SetEnvironmentVariable(variable, "1");
        try
        {
            DirectPtxOptions.ResetFeaturesForTests();
            Assert.True(DirectPtxOptions.IsFeatureEnabled(variable));    // unset: the deprecated variable decides

            DirectPtxOptions.EnabledFeatures = Array.Empty<string>();
            Assert.False(DirectPtxOptions.IsFeatureEnabled(variable));   // a set collection, even empty, wins

            DirectPtxOptions.EnabledFeatures = new[] { " " + suffix.ToLowerInvariant() + " " };
            Assert.True(DirectPtxOptions.IsFeatureEnabled(variable));    // trimmed, case-insensitive
            Assert.False(DirectPtxOptions.IsFeatureEnabled("AIDOTNET_DIRECT_PTX_OTHER_" + suffix));

            Assert.Throws<ArgumentException>(() => DirectPtxOptions.IsFeatureEnabled("AIDOTNET_GPU_OFFLOAD"));
        }
        finally
        {
            Environment.SetEnvironmentVariable(variable, null);
            DirectPtxOptions.ResetFeaturesForTests();
            DirectPtxOptions.EnabledFeatures = previous;
        }
    }

    [Fact]
    public void A_read_once_option_set_after_it_was_first_read_takes_effect_at_once()
    {
        var option = new LegacyEnvironmentOption<bool>("AIDOTNET_TEST_LATE_SET_" + Guid.NewGuid().ToString("N"),
            "Test.LateSet", false, LegacyEnvironmentParse.OnlyIfOne, readEveryTime: false);
        Assert.False(option.Value);   // resolves (and caches) the unset reading
        option.Set(true);
        Assert.True(option.Value);
        option.SetOrClear(false);    // restoring the unset value leaves the option unset, not pinned
        Assert.False(option.IsSet);
        Assert.False(option.Value);
    }

    [Fact]
    public void A_set_after_a_one_time_consumer_took_the_value_warns_once()
    {
        var option = new LegacyEnvironmentOption<bool>("AIDOTNET_TEST_CONSUMED_" + Guid.NewGuid().ToString("N"),
            "Test.Consumed", false, LegacyEnvironmentParse.OnlyIfOne, readEveryTime: false);
        option.Set(true);
        Assert.Equal(0, option.LateSetWarningCount);
        Assert.True(option.Consume("the test consumer"));
        option.Set(false);
        option.Set(true);
        Assert.Equal(1, option.LateSetWarningCount);
    }

    [Fact]
    public void Released_codegen_architectures_follow_a_late_set_of_the_option()
    {
        var option = AiDotNet.Tensors.Engines.DirectGpu.CudaBackendOptions.DeclaredKernelArchitecturesOption;
        bool wasSet = option.IsSet;
        var saved = option.Value;
        try
        {
            // 8.9 has the codegen conveyor (>= 7.5) but is not on the documented default lanes (7.5, GA102 8.6).
            option.Set("all");
            Assert.True(AiDotNet.Tensors.Engines.DirectGpu.CUDA.Ptx.DirectPtxArchitecture.HasReleasedCodegenKernels(8, 9));
            option.Set("75");
            Assert.False(AiDotNet.Tensors.Engines.DirectGpu.CUDA.Ptx.DirectPtxArchitecture.HasReleasedCodegenKernels(8, 9));
            option.Set("89");
            Assert.True(AiDotNet.Tensors.Engines.DirectGpu.CUDA.Ptx.DirectPtxArchitecture.HasReleasedCodegenKernels(8, 9));
        }
        finally
        {
            if (wasSet) option.Set(saved); else option.Clear();
        }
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

    [Theory]
    [InlineData("webgpu")]
    [InlineData("cuda,wgpu")]
    [InlineData("metal")]
    public void A_deprecated_backend_order_naming_webgpu_or_metal_fails_instead_of_running_elsewhere(string value)
    {
        // These are real backends the typed setter refuses; skipping them as unknown words ran another backend (or the
        // CPU) than the one asked for. The engine factories that fall back to the CPU on a creation failure must not
        // swallow it either.
        var option = GpuBackendOptions.BackendOrderOption;
        string? previous = Environment.GetEnvironmentVariable(option.Variable);
        GpuBackendOptions.ResetForTests();
        try
        {
            Environment.SetEnvironmentVariable(option.Variable, value);
            var ex = Assert.Throws<GpuBackendConfigurationException>(() => GpuBackendOptions.BackendOrder);
            Assert.Contains("CUDA, OpenCL, HIP or Vulkan", ex.Message);
            Assert.Throws<GpuBackendConfigurationException>(() => new DirectGpuEngine());
            Assert.True(GpuBackendOptions.IsConfigurationError(ex));
            // An unrecognised word is still skipped with a warning, not an error.
            Environment.SetEnvironmentVariable(option.Variable, "cuda,bogus");
            Assert.Equal(new[] { GpuBackendType.Cuda }, GpuBackendOptions.BackendOrder);
        }
        finally
        {
            Environment.SetEnvironmentVariable(option.Variable, previous);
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
