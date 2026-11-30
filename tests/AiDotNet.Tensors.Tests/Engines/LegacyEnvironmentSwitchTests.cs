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
        // #1803 (and the older megabyte form of the same threshold).
        "AIDOTNET_GPU_POOL_RELEASE_THRESHOLD_BYTES", "AIDOTNET_CUDA_MEMPOOL_RELEASE_THRESHOLD_MB",
        // CPU convolution 512-bit tiles (CpuConvolutionOptions).
        "AIDOTNET_DIRECT_CONV_AVX512",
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
        { "0", "1", "3", "12", "64", "128", "512", "2048", "auto", "driver", "probe", "fp16", "bf16", "legacy-text" };

    private static Row Generic(object option)
    {
        var type = option.GetType();
        T Get<T>(string name) => (T)type.GetProperty(name, BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(option)!;
        var parse = type.GetMethod("Parse", BindingFlags.Instance | BindingFlags.NonPublic)!;
        object? defaultValue = type.GetProperty("Default", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(option);
        string variable = Get<string>("Variable");
        string? text = s_legacyCandidates.FirstOrDefault(t => !Equals(parse.Invoke(option, new object[] { t }), defaultValue));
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

    // The files that still read AIDOTNET_* variables directly, with how many reads each has: subsystems outside the GPU
    // engine and compiled training (CPU kernels, BLAS, autodiff, helpers, licensing) plus GPU-side reads through named
    // constants, not converted yet. The counts may only fall: a new read in a listed file fails as a new file does.
    private static readonly Dictionary<string, int> s_notYetConverted = new(StringComparer.Ordinal)
    {
        ["src/AiDotNet.Tensors/Engines/AiDotNetEngine.cs"] = 3,
        ["src/AiDotNet.Tensors/Engines/Autodiff/BackwardParallel.cs"] = 2,
        ["src/AiDotNet.Tensors/Engines/Autodiff/BackwardRecycler.cs"] = 3,
        ["src/AiDotNet.Tensors/Engines/Autodiff/CompiledBackwardWalk.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/Autodiff/CompiledDelegateChain.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/Autodiff/GradientDeferral.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/Autodiff/GradientTape.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/BlasManaged/Autotune/AutotuneDispatcher.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/BlasManaged/Autotune/BlockSizeSweep.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/BlasManaged/BlasManaged.cs"] = 8,
        ["src/AiDotNet.Tensors/Engines/BlasManaged/CcxGemmPool.cs"] = 4,
        ["src/AiDotNet.Tensors/Engines/BlasManaged/CpuTopology.cs"] = 2,
        ["src/AiDotNet.Tensors/Engines/BlasManaged/GemmShapeHistogram.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/BlasManaged/Microkernels/Avx2/Avx2Fp32_6x16.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/BlasManaged/Strategies/PackBothStrategy.cs"] = 3,
        ["src/AiDotNet.Tensors/Engines/BlasManaged/Strategies/StreamingStrategy.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/Compilation/CompiledTrainingDiagnostics.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/CpuEngine.LstmSequence.cs"] = 2,
        ["src/AiDotNet.Tensors/Engines/CpuEngine.Mlp.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/CpuEngine.MultiHeadAttention.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/CpuEngine.RfftMagnitude.Mkl.cs"] = 2,
        ["src/AiDotNet.Tensors/Engines/CpuEngine.SingleOutputConvBias.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/CpuEngine.cs"] = 8,
        ["src/AiDotNet.Tensors/Engines/DevicePrimitives/GpuMemoryBudget.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/DirectGpu/CUDA/CudaBackend.ExternalKernels.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/DirectGpu/CUDA/CudaContextScheduling.cs"] = 2,
        ["src/AiDotNet.Tensors/Engines/DirectGpu/CUDA/Ptx/DirectPtxCubinArtifact.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/DirectGpu/CUDA/Ptx/DirectPtxFeatureGate.cs"] = 2,
        ["src/AiDotNet.Tensors/Engines/DirectGpu/HIP/HipBackend.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/DirectGpu/OpenCL/OpenClBackend.cs"] = 5,
        ["src/AiDotNet.Tensors/Engines/DirectGpu/Telemetry/SupabaseGpuTuningExchange.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/DirectGpu/Telemetry/SupabaseTelemetryClient.cs"] = 2,
        ["src/AiDotNet.Tensors/Engines/DirectGpu/Vulkan/VulkanBackend.DeferredSubmit.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/Gpu/GpuExecutionOptions.cs"] = 4,
        ["src/AiDotNet.Tensors/Engines/GroupedConvolution.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/InferenceWorkspaceDemandScope.cs"] = 2,
        ["src/AiDotNet.Tensors/Engines/SharedStepScratch.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/Simd/AdamMomentKernels.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/Simd/Conv1x1Gemm.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/Simd/DepthwiseConv3x3.Avx512.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/Simd/DirectConvAvx2.cs"] = 3,
        ["src/AiDotNet.Tensors/Engines/Simd/JitGemmAvx2.cs"] = 2,
        ["src/AiDotNet.Tensors/Engines/Simd/SimdGemm.NarrowN512.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/Simd/SimdGemm.Vector512Direct.cs"] = 3,
        ["src/AiDotNet.Tensors/Engines/Simd/SimdGemm.cs"] = 13,
        ["src/AiDotNet.Tensors/Engines/Simd/SmallOutConv.cs"] = 2,
        ["src/AiDotNet.Tensors/Engines/Simd/WinogradF43.Blocked.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/Simd/WinogradF43.FewPatches.cs"] = 2,
        ["src/AiDotNet.Tensors/Engines/Simd/WinogradF43.Gemm512.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/Simd/WinogradF43.cs"] = 6,
        ["src/AiDotNet.Tensors/Engines/Training/DpSgdFusedStep.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/Training/MultiSlotFusedStep.cs"] = 1,
        ["src/AiDotNet.Tensors/Engines/Training/WganGpFusedStep.cs"] = 1,
        ["src/AiDotNet.Tensors/Helpers/AutoTensorCache.cs"] = 1,
        ["src/AiDotNet.Tensors/Helpers/Autotune/AutotuneCache.cs"] = 1,
        ["src/AiDotNet.Tensors/Helpers/Autotune/TunedKernels/TunedKernelRegistry.cs"] = 5,
        ["src/AiDotNet.Tensors/Helpers/CpuParallelSettings.cs"] = 6,
        ["src/AiDotNet.Tensors/Helpers/Im2ColHelper.cs"] = 2,
        ["src/AiDotNet.Tensors/Helpers/PersistentParallelExecutor.cs"] = 5,
        ["src/AiDotNet.Tensors/Helpers/SimdConvHelper.cs"] = 1,
        ["src/AiDotNet.Tensors/Helpers/TensorAllocator.cs"] = 1,
        ["src/AiDotNet.Tensors/Helpers/TensorArena.cs"] = 2,
        ["src/AiDotNet.Tensors/Licensing/AsymmetricEntitlementVerifier.cs"] = 2,
        ["src/AiDotNet.Tensors/Licensing/PersistenceGuard.cs"] = 1,
        ["src/AiDotNet.Tensors/Licensing/SignedEntitlement.cs"] = 2,
        ["src/AiDotNet.Tensors/LinearAlgebra/StreamingTensorPool.cs"] = 1,
        ["src/AiDotNet.Tensors/LinearAlgebra/Tensor.cs"] = 1,
        ["src/AiDotNet.Tensors/LinearAlgebra/TensorBase.cs"] = 1,
    };

    /// <summary>
    /// Direct AIDOTNET_* reads per source file: <c>GetEnvironmentVariable</c> with an <c>"AIDOTNET_</c> literal or with
    /// any constant declared anywhere in src as an <c>"AIDOTNET_</c> string (qualified or not), plus one for a file that
    /// enumerates the environment (<c>GetEnvironmentVariables()</c>) for an <c>"AIDOTNET_</c> prefix.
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
        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var pair in files)
        {
            string relative = pair.Key.Substring(repositoryRoot.Length + 1).Replace('\\', '/');
            if (relative == "src/AiDotNet.Tensors/Engines/LegacyEnvironmentOption.cs") continue;
            int n = readPattern.Matches(pair.Value).Count;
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
        var grown = readers.Where(r => !s_notYetConverted.TryGetValue(r.Key, out int allowed) || r.Value > allowed)
            .Select(r => r.Key + " (" + r.Value + ")").OrderBy(f => f, StringComparer.Ordinal).ToList();
        Assert.True(grown.Count == 0, "Read AIDOTNET_* directly; use LegacyEnvironmentOption: " + string.Join(", ", grown));
        var shrunk = s_notYetConverted.Where(l => !readers.TryGetValue(l.Key, out int now) || now < l.Value)
            .Select(l => l.Key).OrderBy(f => f, StringComparer.Ordinal).ToList();
        Assert.True(shrunk.Count == 0, "Fewer direct AIDOTNET_* reads now; lower or drop their entries: " + string.Join(", ", shrunk));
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
            var counts = CountDirectAidotnetReads(root);
            Assert.Equal(2, counts["src/X/A.cs"]);
            Assert.Equal(1, counts["src/X/B.cs"]);
        }
        finally { System.IO.Directory.Delete(root, recursive: true); }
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
