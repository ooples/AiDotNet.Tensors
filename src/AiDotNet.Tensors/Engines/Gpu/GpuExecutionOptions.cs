namespace AiDotNet.Tensors.Engines.Gpu;

/// <summary>
/// Configuration options for GPU execution behavior.
/// Can be configured via code or environment variables.
/// </summary>
public sealed class GpuExecutionOptions
{
    /// <summary>
    /// Environment variable prefix for configuration.
    /// </summary>
    private const string EnvPrefix = "AIDOTNET_GPU_";

    /// <summary>
    /// Gets or sets the minimum number of elements for GPU to be used.
    /// Operations with fewer elements will use CPU for lower overhead.
    /// Default: 4096. Environment variable: AIDOTNET_GPU_MIN_ELEMENTS
    /// </summary>
    public int MinGpuElements { get; set; } = 4096;

    /// <summary>
    /// Gets or sets the maximum number of compute streams to use.
    /// More streams enable more parallelism but use more resources.
    /// Default: 3. Environment variable: AIDOTNET_GPU_STREAMS
    /// </summary>
    public int MaxComputeStreams { get; set; } = 3;

    /// <summary>
    /// Gets or sets whether to force GPU execution regardless of size.
    /// Useful for benchmarking. Default: false. Environment variable: AIDOTNET_GPU_FORCE_GPU
    /// </summary>
    public bool ForceGpu { get; set; }

    /// <summary>
    /// Gets or sets whether to force CPU execution regardless of size.
    /// Useful for debugging. Default: false. Environment variable: AIDOTNET_GPU_FORCE_CPU
    /// </summary>
    public bool ForceCpu { get; set; }

    /// <summary>
    /// Gets or sets whether to enable execution graph compilation.
    /// Graphs enable operation fusion and scheduling optimization.
    /// Default: true. Environment variable: AIDOTNET_GPU_ENABLE_GRAPH
    /// </summary>
    public bool EnableGraphCompilation { get; set; } = true;

    /// <summary>
    /// Gets or sets whether to enable automatic kernel fusion.
    /// Fused kernels reduce launch overhead for common patterns (GEMM+Bias+ReLU).
    /// Default: true. Environment variable: AIDOTNET_GPU_ENABLE_FUSION
    /// </summary>
    public bool EnableAutoFusion { get; set; } = true;

    /// <summary>
    /// Gets or sets the fraction of device memory available for GPU buffers, from 0 to 1.
    /// Defaults to 0.8. <see cref="FromEnvironment"/> reads <c>AIDOTNET_GPU_MAX_MEMORY</c>.
    /// </summary>
    /// <remarks>
    /// Explicit context allocations use the context's allowance. A model engine also shares one
    /// allowance across operations and contexts, including concurrent requests. Native buffer leases
    /// count at their physical capacity until returned or freed. A live view can extend that lifetime.
    /// A request that cannot fit throws <see cref="OutOfMemoryException"/> without evicting live data.
    /// If device capacity is unknown, only an explicit zero imposes a limit.
    /// This setting does not change the process limit or bound driver-private allocations.
    /// </remarks>
    public double MaxMemoryUsage { get; set; } = 0.8;

    /// <summary>
    /// Gets or sets whether to enable tensor prefetching.
    /// Prefetch uploads data before it's needed.
    /// Default: true. Environment variable: AIDOTNET_GPU_ENABLE_PREFETCH
    /// </summary>
    public bool EnablePrefetch { get; set; } = true;

    /// <summary>
    /// Gets or sets whether to enable compute/transfer overlap.
    /// Uses separate streams for compute and data transfer.
    /// Default: true. Environment variable: AIDOTNET_GPU_ENABLE_OVERLAP
    /// </summary>
    public bool EnableComputeTransferOverlap { get; set; } = true;

    /// <summary>
    /// Gets or sets the execution mode.
    /// Default: Auto (selects best mode based on capabilities).
    /// Environment variable: AIDOTNET_GPU_EXECUTION_MODE
    /// </summary>
    public GpuExecutionMode ExecutionMode { get; set; } = GpuExecutionMode.Auto;

    /// <summary>
    /// Gets or sets whether to keep tensors GPU-resident between operations.
    /// Reduces upload/download overhead for chained operations.
    /// Default: true. Environment variable: AIDOTNET_GPU_RESIDENT
    /// </summary>
    public bool EnableGpuResidency { get; set; } = true;

    /// <summary>
    /// Gets or sets the number of transfer streams to use.
    /// Separate streams for H2D and D2H transfers.
    /// Default: 2. Environment variable: AIDOTNET_GPU_TRANSFER_STREAMS
    /// </summary>
    public int TransferStreams { get; set; } = 2;

    /// <summary>
    /// Gets or sets whether to enable profiling/timing.
    /// Adds overhead but provides detailed performance data.
    /// Default: false. Environment variable: AIDOTNET_GPU_PROFILING
    /// </summary>
    public bool EnableProfiling { get; set; }

    /// <summary>
    /// Gets or sets the batch size for graph execution.
    /// Larger batches allow more optimization but use more memory.
    /// Default: 32. Environment variable: AIDOTNET_GPU_BATCH_SIZE
    /// </summary>
    public int GraphBatchSize { get; set; } = 32;

    /// <summary>
    /// Gets or sets whether to cache compiled graphs.
    /// Avoids recompilation for repeated execution patterns.
    /// Default: true. Environment variable: AIDOTNET_GPU_CACHE_GRAPHS
    /// </summary>
    public bool CacheCompiledGraphs { get; set; } = true;

    /// <summary>
    /// When true, the <see cref="RecordingGpuBackend"/> EXECUTES each operation eagerly at
    /// record time (in addition to recording it into the graph), and <see cref="DeferredScope.Execute"/>
    /// does NOT replay the graph (it would re-run already-executed ops, double-computing and corrupting
    /// any in-place/accumulate op). Default: false (pure deferral — ops execute only at graph-execute time).
    /// <para>
    /// Pure deferral is only correct when EVERY op in the recorded region routes through a deferrable
    /// primitive (the ~28 overridden in <see cref="RecordingGpuBackend"/>). A forward that also uses
    /// non-overridden ops (GroupNorm, reductions, upsample, concat, …) or an already-compiled plan
    /// (the diffusion UNet's <c>PredictCompiledForward</c>) has those ops fall through to the inner
    /// backend and execute EAGERLY mid-record — reading buffers whose deferred producers have not run
    /// yet (garbage). Setting this true makes recording a faithful trace-by-execution (the same contract
    /// as CUDA-graph stream capture): the forward runs correctly on the GPU and a graph is still recorded.
    /// </para>
    /// </summary>
    public bool ExecuteEagerlyWhileRecording { get; set; } = false;

    /// <summary>
    /// Creates options with default values.
    /// </summary>
    public GpuExecutionOptions()
    {
    }

    private static readonly Lazy<GpuExecutionOptions> _cachedEnvironmentOptions =
        new Lazy<GpuExecutionOptions>(() => BuildFromEnvironment(), System.Threading.LazyThreadSafetyMode.PublicationOnly);

    private static GpuExecutionOptions? s_default;

    /// <summary>
    /// The options a GPU engine, execution context or deferred scope uses when it is given none. Default: null, which
    /// means the deprecated <c>AIDOTNET_GPU_*</c> environment variables (see <see cref="FromEnvironment"/>), else the
    /// defaults of a new <see cref="GpuExecutionOptions"/>. Set it (validated, and copied) to configure them in code;
    /// an engine or context already created keeps the options it took.
    /// </summary>
    public static GpuExecutionOptions? Default
    {
        get => System.Threading.Volatile.Read(ref s_default)?.Clone();
        set
        {
            value?.Validate();
            System.Threading.Volatile.Write(ref s_default, value?.Clone());
        }
    }

    /// <summary>
    /// The options in effect when none are given: <see cref="Default"/> once it has been set, else the deprecated
    /// environment variables. Each call returns a copy.
    /// </summary>
    /// <remarks>
    /// The <c>AIDOTNET_GPU_*</c> variables this reads are deprecated (a warning names each one that is set, never its
    /// value): set <see cref="Default"/> instead, which wins over them. They are read once, on first use.
    /// </remarks>
    /// <returns>Options configured from <see cref="Default"/> or the environment variables.</returns>
    public static GpuExecutionOptions FromEnvironment()
    {
        return System.Threading.Volatile.Read(ref s_default)?.Clone() ?? _cachedEnvironmentOptions.Value.Clone();
    }

    // The deprecated variables, one per setting; read once, through the option so each warns that it is deprecated.
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, LegacyEnvironmentOption<string?>> s_legacy = new();

    private static string? ReadLegacy(string name) => s_legacy.GetOrAdd(name, static n => LegacyEnvironmentParse.Path(
        EnvPrefix + n, nameof(GpuExecutionOptions) + "." + nameof(Default), readEveryTime: true)).Value;

    private static GpuExecutionOptions BuildFromEnvironment()
    {
        var options = new GpuExecutionOptions();

        if (TryGetEnvInt("MIN_ELEMENTS", out int minElements))
        {
            options.MinGpuElements = minElements;
        }

        if (TryGetEnvInt("STREAMS", out int streams))
        {
            options.MaxComputeStreams = streams;
        }

        if (TryGetEnvBool("FORCE_GPU", out bool forceGpu))
        {
            options.ForceGpu = forceGpu;
        }

        if (TryGetEnvBool("FORCE_CPU", out bool forceCpu))
        {
            options.ForceCpu = forceCpu;
        }

        if (TryGetEnvBool("ENABLE_GRAPH", out bool enableGraph))
        {
            options.EnableGraphCompilation = enableGraph;
        }

        if (TryGetEnvBool("ENABLE_FUSION", out bool enableFusion))
        {
            options.EnableAutoFusion = enableFusion;
        }

        if (TryGetEnvDouble("MAX_MEMORY", out double maxMemory))
        {
            options.MaxMemoryUsage = Math.Max(0.0, Math.Min(1.0, maxMemory));
        }

        if (TryGetEnvBool("ENABLE_PREFETCH", out bool enablePrefetch))
        {
            options.EnablePrefetch = enablePrefetch;
        }

        if (TryGetEnvBool("ENABLE_OVERLAP", out bool enableOverlap))
        {
            options.EnableComputeTransferOverlap = enableOverlap;
        }

        if (TryGetEnvEnum<GpuExecutionMode>("EXECUTION_MODE", out var mode))
        {
            options.ExecutionMode = mode;
        }

        if (TryGetEnvBool("RESIDENT", out bool resident))
        {
            options.EnableGpuResidency = resident;
        }

        if (TryGetEnvInt("TRANSFER_STREAMS", out int transferStreams))
        {
            options.TransferStreams = transferStreams;
        }

        if (TryGetEnvBool("PROFILING", out bool profiling))
        {
            options.EnableProfiling = profiling;
        }

        if (TryGetEnvInt("BATCH_SIZE", out int batchSize))
        {
            options.GraphBatchSize = batchSize;
        }

        if (TryGetEnvBool("CACHE_GRAPHS", out bool cacheGraphs))
        {
            options.CacheCompiledGraphs = cacheGraphs;
        }

        return options;
    }

    /// <summary>
    /// Creates a copy of these options.
    /// </summary>
    /// <returns>A new options instance with the same values.</returns>
    public GpuExecutionOptions Clone()
    {
        return new GpuExecutionOptions
        {
            MinGpuElements = MinGpuElements,
            MaxComputeStreams = MaxComputeStreams,
            ForceGpu = ForceGpu,
            ForceCpu = ForceCpu,
            EnableGraphCompilation = EnableGraphCompilation,
            EnableAutoFusion = EnableAutoFusion,
            MaxMemoryUsage = MaxMemoryUsage,
            EnablePrefetch = EnablePrefetch,
            EnableComputeTransferOverlap = EnableComputeTransferOverlap,
            ExecutionMode = ExecutionMode,
            EnableGpuResidency = EnableGpuResidency,
            TransferStreams = TransferStreams,
            EnableProfiling = EnableProfiling,
            GraphBatchSize = GraphBatchSize,
            CacheCompiledGraphs = CacheCompiledGraphs,
            ExecuteEagerlyWhileRecording = ExecuteEagerlyWhileRecording
        };
    }

    /// <summary>
    /// Validates the options and throws if invalid.
    /// </summary>
    public void Validate()
    {
        if (MinGpuElements < 0)
        {
            throw new ArgumentException("MinGpuElements must be non-negative.", nameof(MinGpuElements));
        }

        if (MaxComputeStreams < 1)
        {
            throw new ArgumentException("MaxComputeStreams must be at least 1.", nameof(MaxComputeStreams));
        }

        if (double.IsNaN(MaxMemoryUsage) || MaxMemoryUsage < 0 || MaxMemoryUsage > 1)
        {
            throw new ArgumentException("MaxMemoryUsage must be between 0 and 1.", nameof(MaxMemoryUsage));
        }

        if (TransferStreams < 1)
        {
            throw new ArgumentException("TransferStreams must be at least 1.", nameof(TransferStreams));
        }

        if (GraphBatchSize < 1)
        {
            throw new ArgumentException("GraphBatchSize must be at least 1.", nameof(GraphBatchSize));
        }

        if (ExecutionMode is not (GpuExecutionMode.Auto or GpuExecutionMode.Deferred
            or GpuExecutionMode.ScopedDeferred or GpuExecutionMode.Eager))
        {
            throw new ArgumentOutOfRangeException(nameof(ExecutionMode), ExecutionMode, "Unknown GPU execution mode.");
        }

        if (ForceGpu && ForceCpu)
        {
            throw new ArgumentException("Cannot set both ForceGpu and ForceCpu.");
        }
    }

    // Invariant culture: an environment variable is machine configuration, not localized text (#1557).
    internal static bool TryGetEnvInt(string name, out int value)
    {
        var envValue = ReadLegacy(name);
        if (!string.IsNullOrEmpty(envValue) && int.TryParse(envValue, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out value))
        {
            return true;
        }
        value = 0;
        return false;
    }

    internal static bool TryGetEnvDouble(string name, out double value)
    {
        var envValue = ReadLegacy(name);
        if (!string.IsNullOrEmpty(envValue) && double.TryParse(envValue, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out value))
        {
            return true;
        }
        value = 0;
        return false;
    }

    private static bool TryGetEnvBool(string name, out bool value)
    {
        var envValue = ReadLegacy(name);
        if (!string.IsNullOrEmpty(envValue))
        {
            value = envValue!.Equals("true", StringComparison.OrdinalIgnoreCase) ||
                    envValue.Equals("1", StringComparison.Ordinal) ||
                    envValue.Equals("yes", StringComparison.OrdinalIgnoreCase);
            return true;
        }
        value = false;
        return false;
    }

    private static bool TryGetEnvEnum<TEnum>(string name, out TEnum value) where TEnum : struct, Enum
    {
        var envValue = ReadLegacy(name);
        if (!string.IsNullOrEmpty(envValue) && Enum.TryParse<TEnum>(envValue, ignoreCase: true, out value))
        {
            return true;
        }
        value = default;
        return false;
    }
}
