// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Process-wide switches of the CPU engine's kernels: GEMM routes and thresholds, convolution, LayerNorm, LSTM,
/// attention and Winograd kernels. The defaults are what the library ships tested; the switches exist for A/B
/// comparisons and to turn off a kernel that misbehaves on a particular machine.
/// </summary>
/// <remarks>
/// Each switch replaces an <c>AIDOTNET_*</c> environment variable, now deprecated: the variable is read only while its
/// switch has never been set, with a warning (naming the variable, never its value) the first time, and a set switch
/// always wins over it. The variable is read once; a set switch applies from the next kernel call.
/// </remarks>
public static class CpuEngineOptions
{
    internal static readonly LegacyEnvironmentOption<int> CachedBMaxMOption = new(
        "AIDOTNET_CACHEDB_MAXM", "CpuEngineOptions.CachedBMaxM", 1024,
        static v => int.TryParse(v, out int n) && n >= 0 ? n : 1024, readEveryTime: false);

    /// <summary>Largest M at which a float matmul with a cached packed B takes the managed packed kernel instead of native BLAS. Default: 1024. Replaces <c>AIDOTNET_CACHEDB_MAXM</c>.</summary>
    public static int CachedBMaxM
    {
        get => CachedBMaxMOption.Value;
        set
        {
            if (value < 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Not negative.");
            CachedBMaxMOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> OneDnnGemmOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_ONEDNN_GEMM", "CpuEngineOptions.OneDnnGemm", readEveryTime: false);

    /// <summary>Float 2D matmuls run through oneDNN's JIT GEMM instead of the managed kernel (head-to-head comparisons). Default: off. Replaces <c>AIDOTNET_ONEDNN_GEMM</c>.</summary>
    public static bool OneDnnGemm { get => OneDnnGemmOption.Value; set => OneDnnGemmOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> JitGemmOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_JIT_GEMM", "CpuEngineOptions.JitGemm", readEveryTime: false);

    /// <summary>Float matmuls run through the runtime-JIT AVX2 GEMM kernel. Default: off. Replaces <c>AIDOTNET_JIT_GEMM</c>.</summary>
    public static bool JitGemm { get => JitGemmOption.Value; set => JitGemmOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> LayerNormFusedFs64Option = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_LAYERNORM_FUSED_FS64", "CpuEngineOptions.LayerNormFusedFs64", readEveryTime: false);

    /// <summary>LayerNorm over 64 features takes the register-resident single-pass kernel at small batch. Default: on. Replaces <c>AIDOTNET_LAYERNORM_FUSED_FS64</c>.</summary>
    public static bool LayerNormFusedFs64 { get => LayerNormFusedFs64Option.Value; set => LayerNormFusedFs64Option.Set(value); }

    internal static readonly LegacyEnvironmentOption<int> LayerNormFusedMaxBatchOption = new(
        "AIDOTNET_LN_FUSED_MAXBATCH", "CpuEngineOptions.LayerNormFusedMaxBatch", 8192,
        static v => int.TryParse(v, out int n) && n > 0 ? n : 8192, readEveryTime: false);

    /// <summary>Largest batch the single-pass 64-feature LayerNorm takes. Default: 8192. Replaces <c>AIDOTNET_LN_FUSED_MAXBATCH</c>.</summary>
    public static int LayerNormFusedMaxBatch
    {
        get => LayerNormFusedMaxBatchOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            LayerNormFusedMaxBatchOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<long> LayerNormParallelMinWorkOption = new(
        "AIDOTNET_LN_PARALLEL_MINWORK", "CpuEngineOptions.LayerNormParallelMinWork", 524_288,
        static v => long.TryParse(v, out long n) && n > 0 ? n : 524_288, readEveryTime: false);

    /// <summary>Fewest elements a LayerNorm runs in parallel for. Default: 524288. Replaces <c>AIDOTNET_LN_PARALLEL_MINWORK</c>.</summary>
    public static long LayerNormParallelMinWork
    {
        get => LayerNormParallelMinWorkOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            LayerNormParallelMinWorkOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<int> LayerNormParallelMinRowsOption = new(
        "AIDOTNET_LN_PARALLEL_MINROWS", "CpuEngineOptions.LayerNormParallelMinRows", 2048,
        static v => int.TryParse(v, out int n) && n > 0 ? n : 2048, readEveryTime: false);

    /// <summary>Fewest rows that make a LayerNorm parallel below the element threshold. Default: 2048. Replaces <c>AIDOTNET_LN_PARALLEL_MINROWS</c>.</summary>
    public static int LayerNormParallelMinRows
    {
        get => LayerNormParallelMinRowsOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            LayerNormParallelMinRowsOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> LstmParallelOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_LSTM_PARALLEL", "CpuEngineOptions.LstmParallel", readEveryTime: false);

    /// <summary>The fused LSTM sequence splits its batch across threads. Default: on. Replaces <c>AIDOTNET_LSTM_PARALLEL</c>.</summary>
    public static bool LstmParallel { get => LstmParallelOption.Value; set => LstmParallelOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<int> LstmParallelMinRowsPerChunkOption = new(
        "AIDOTNET_LSTM_PARALLEL_MINROWS", "CpuEngineOptions.LstmParallelMinRowsPerChunk", 8,
        static v => int.TryParse(v, out int n) && n > 0 ? n : 8, readEveryTime: false);

    /// <summary>Fewest batch rows per parallel chunk of the fused LSTM sequence. Default: 8. Replaces <c>AIDOTNET_LSTM_PARALLEL_MINROWS</c>.</summary>
    public static int LstmParallelMinRowsPerChunk
    {
        get => LstmParallelMinRowsPerChunkOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            LstmParallelMinRowsPerChunkOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> MlpRowStripesOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_MLP_ROW_STRIPES", "CpuEngineOptions.MlpRowStripes", readEveryTime: false);

    /// <summary>The fused MLP forward runs as row stripes. Default: on. Replaces <c>AIDOTNET_MLP_ROW_STRIPES</c>.</summary>
    public static bool MlpRowStripes { get => MlpRowStripesOption.Value; set => MlpRowStripesOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> MultiHeadAttentionBatchFusedOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_MHA_BATCH_FUSED", "CpuEngineOptions.MultiHeadAttentionBatchFused", readEveryTime: false);

    /// <summary>Multi-head attention runs fused per batch element where its weights fit the cache. Default: on. Replaces <c>AIDOTNET_MHA_BATCH_FUSED</c>.</summary>
    public static bool MultiHeadAttentionBatchFused { get => MultiHeadAttentionBatchFusedOption.Value; set => MultiHeadAttentionBatchFusedOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> MklRfftMagnitudeOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_MKL_RFFT", "CpuEngineOptions.MklRfftMagnitude", readEveryTime: false);

    /// <summary>RFFT magnitude rows run through MKL (needs <see cref="MklRfftLibrary"/>). Default: off. Replaces <c>AIDOTNET_MKL_RFFT</c>.</summary>
    public static bool MklRfftMagnitude { get => MklRfftMagnitudeOption.Value; set => MklRfftMagnitudeOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<string?> MklRfftLibraryOption = new(
        "AIDOTNET_MKL_RFFT_LIBRARY", "CpuEngineOptions.MklRfftLibrary", null,
        LegacyEnvironmentParse.Text, readEveryTime: true);

    /// <summary>The absolute path of the MKL library <see cref="MklRfftMagnitude"/> loads. Replaces <c>AIDOTNET_MKL_RFFT_LIBRARY</c>.</summary>
    public static string? MklRfftLibrary { get => MklRfftLibraryOption.Value; set => MklRfftLibraryOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> SingleOutputConvBiasOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_CPU_FUSED_OUTPUT_BIAS", "CpuEngineOptions.SingleOutputConvBias", readEveryTime: false);

    /// <summary>Single-output convolutions with a bias take the fused waveform kernel. Default: off. Replaces <c>AIDOTNET_CPU_FUSED_OUTPUT_BIAS</c>.</summary>
    public static bool SingleOutputConvBias { get => SingleOutputConvBiasOption.Value; set => SingleOutputConvBiasOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> GroupedConvolution2DOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_GROUPED_CONV2D", "CpuEngineOptions.GroupedConvolution2D", readEveryTime: true);

    /// <summary>Grouped 2D convolutions take the dedicated grouped kernels. Default: on. Replaces <c>AIDOTNET_GROUPED_CONV2D</c>.</summary>
    public static bool GroupedConvolution2D { get => GroupedConvolution2DOption.Value; set => GroupedConvolution2DOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> FastMathOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_FAST_MATH", "CpuEngineOptions.FastMath", readEveryTime: false);

    /// <summary>Adam moment updates use fused multiply-adds (faster, not bit-exact with the eager optimizer). Default: off. Replaces <c>AIDOTNET_FAST_MATH</c>.</summary>
    public static bool FastMath { get => FastMathOption.Value; set => FastMathOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> Conv1x1GemmOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CONV1X1_GEMM", "CpuEngineOptions.Conv1x1Gemm", readEveryTime: false);

    /// <summary>1x1 convolutions run as GEMMs. Default: on. Replaces <c>AIDOTNET_CONV1X1_GEMM</c>.</summary>
    public static bool Conv1x1Gemm { get => Conv1x1GemmOption.Value; set => Conv1x1GemmOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> DepthwiseConvAvx512Option = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_DW_AVX512", "CpuEngineOptions.DepthwiseConvAvx512", readEveryTime: false);

    /// <summary>Depthwise 3x3 convolutions use the sixteen-channel AVX-512 kernels where the hardware has them. Default: on. Replaces <c>AIDOTNET_DW_AVX512</c>.</summary>
    public static bool DepthwiseConvAvx512 { get => DepthwiseConvAvx512Option.Value; set => DepthwiseConvAvx512Option.Set(value); }

    internal static readonly LegacyEnvironmentOption<int?> DirectConvForwardTasksOption = new(
        "AIDOTNET_DIRECT_CONV_FWD_TASKS", "CpuEngineOptions.DirectConvForwardTasks", null,
        static v => int.TryParse(v, out int n) && n > 0 ? n : (int?)null, readEveryTime: false);

    /// <summary>Forward tasks of the direct convolution when the caller names none, or null for the built-in count. Replaces <c>AIDOTNET_DIRECT_CONV_FWD_TASKS</c>.</summary>
    public static int? DirectConvForwardTasks
    {
        get => DirectConvForwardTasksOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            DirectConvForwardTasksOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> DirectConvRowKernel512Option = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_DIRECT_CONV_ROW512", "CpuEngineOptions.DirectConvRowKernel512", readEveryTime: false);

    /// <summary>The AVX-512 direct convolution forward takes the row-run kernel for row-contiguous positions. Default: on. Replaces <c>AIDOTNET_DIRECT_CONV_ROW512</c>.</summary>
    public static bool DirectConvRowKernel512 { get => DirectConvRowKernel512Option.Value; set => DirectConvRowKernel512Option.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> DirectConvInterleave512Option = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_DIRECT_CONV_IL512", "CpuEngineOptions.DirectConvInterleave512", readEveryTime: false);

    /// <summary>The 512-bit direct convolution forward packs its weights tile-interleaved. Default: on. Replaces <c>AIDOTNET_DIRECT_CONV_IL512</c>.</summary>
    public static bool DirectConvInterleave512 { get => DirectConvInterleave512Option.Value; set => DirectConvInterleave512Option.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> DirectConvAvx512Option = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_DIRECT_CONV_AVX512", "CpuEngineOptions.DirectConvAvx512", readEveryTime: false);

    /// <summary>The direct convolution uses its 512-bit kernels where the hardware has them. Default: on. Replaces <c>AIDOTNET_DIRECT_CONV_AVX512</c>.</summary>
    public static bool DirectConvAvx512 { get => DirectConvAvx512Option.Value; set => DirectConvAvx512Option.Set(value); }

    internal static readonly LegacyEnvironmentOption<long> JitGemmParallelGrainOption = new(
        "AIDOTNET_JIT_GEMM_GRAIN", "CpuEngineOptions.JitGemmParallelGrain", 512 * 1024,
        static v => long.TryParse(v, out long n) && n > 0 ? n : 512 * 1024, readEveryTime: false);

    /// <summary>Multiply-adds per parallel chunk of the JIT GEMM. Default: 524288. Replaces <c>AIDOTNET_JIT_GEMM_GRAIN</c>.</summary>
    public static long JitGemmParallelGrain
    {
        get => JitGemmParallelGrainOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            JitGemmParallelGrainOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> GemmSmallMTilingOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_GEMM_SMALLM_TILING", "CpuEngineOptions.GemmSmallMTiling", readEveryTime: false);

    /// <summary>Small-M GEMMs shrink their row block to use every core. Default: off. Replaces <c>AIDOTNET_GEMM_SMALLM_TILING</c>.</summary>
    public static bool GemmSmallMTiling { get => GemmSmallMTilingOption.Value; set => GemmSmallMTilingOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> JitSmallKOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_JIT_SMALLK", "CpuEngineOptions.JitSmallK", readEveryTime: false);

    /// <summary>Small-K GEMMs take the JIT panel kernel. Default: on. Replaces <c>AIDOTNET_JIT_SMALLK</c>.</summary>
    public static bool JitSmallK { get => JitSmallKOption.Value; set => JitSmallKOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<int> JitSmallKMaxKOption = new(
        "AIDOTNET_JIT_SMALLK_MAXK", "CpuEngineOptions.JitSmallKMaxK", 128,
        static v => int.TryParse(v, out int n) && n > 0 ? n : 128, readEveryTime: false);

    /// <summary>Largest K the small-K panel kernel takes. Default: 128. Replaces <c>AIDOTNET_JIT_SMALLK_MAXK</c>.</summary>
    public static int JitSmallKMaxK
    {
        get => JitSmallKMaxKOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            JitSmallKMaxKOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<long> JitSmallKMinWorkOption = new(
        "AIDOTNET_JIT_SMALLK_MINWORK", "CpuEngineOptions.JitSmallKMinWork", 4_000_000,
        static v => long.TryParse(v, out long n) && n > 0 ? n : 4_000_000, readEveryTime: false);

    /// <summary>Fewest multiply-adds the small-K panel kernel takes. Default: 4000000. Replaces <c>AIDOTNET_JIT_SMALLK_MINWORK</c>.</summary>
    public static long JitSmallKMinWork
    {
        get => JitSmallKMinWorkOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            JitSmallKMinWorkOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<long> JitSmallKMaxWorkOption = new(
        "AIDOTNET_JIT_SMALLK_MAXWORK", "CpuEngineOptions.JitSmallKMaxWork", 16_000_000,
        static v => long.TryParse(v, out long n) && n > 0 ? n : 16_000_000, readEveryTime: false);

    /// <summary>Most multiply-adds the small-K panel kernel takes. Default: 16000000. Replaces <c>AIDOTNET_JIT_SMALLK_MAXWORK</c>.</summary>
    public static long JitSmallKMaxWork
    {
        get => JitSmallKMaxWorkOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            JitSmallKMaxWorkOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<int> JitSmallKMaxMOption = new(
        "AIDOTNET_JIT_SMALLK_MAXM", "CpuEngineOptions.JitSmallKMaxM", 2048,
        static v => int.TryParse(v, out int n) && n > 0 ? n : 2048, readEveryTime: false);

    /// <summary>Largest M the small-K panel kernel takes. Default: 2048. Replaces <c>AIDOTNET_JIT_SMALLK_MAXM</c>.</summary>
    public static int JitSmallKMaxM
    {
        get => JitSmallKMaxMOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            JitSmallKMaxMOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<long> JitSmallKMaxBTrafficBytesOption = new(
        "AIDOTNET_JIT_SMALLK_MAXBTRAFFIC", "CpuEngineOptions.JitSmallKMaxBTrafficBytes", 16L * 1024 * 1024,
        static v => long.TryParse(v, out long n) && n > 0 ? n : 16L * 1024 * 1024, readEveryTime: false);

    /// <summary>Most bytes of B the small-K panel kernel may re-read. Default: 16 MiB. Replaces <c>AIDOTNET_JIT_SMALLK_MAXBTRAFFIC</c>.</summary>
    public static long JitSmallKMaxBTrafficBytes
    {
        get => JitSmallKMaxBTrafficBytesOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            JitSmallKMaxBTrafficBytesOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> JitSplitKOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_JIT_SPLITK", "CpuEngineOptions.JitSplitK", readEveryTime: false);

    /// <summary>Weight-gradient GEMMs may take the split-K small-K route. Default: on. Replaces <c>AIDOTNET_JIT_SPLITK</c>.</summary>
    public static bool JitSplitK { get => JitSplitKOption.Value; set => JitSplitKOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<long?> GemmParallelMinWorkOption = new(
        "AIDOTNET_GEMM_PARALLEL_MINWORK", "CpuEngineOptions.GemmParallelMinWork", null,
        static v => long.TryParse(v, out long n) && n > 0 ? n : (long?)null, readEveryTime: false);

    /// <summary>Fewest multiply-adds a GEMM runs in parallel for, or null for the value measured for this machine. Replaces <c>AIDOTNET_GEMM_PARALLEL_MINWORK</c>.</summary>
    public static long? GemmParallelMinWork
    {
        get => GemmParallelMinWorkOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            GemmParallelMinWorkOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<long> GemmMinFmasPerChunkOption = new(
        "AIDOTNET_GEMM_MIN_FMAS_PER_CHUNK", "CpuEngineOptions.GemmMinFmasPerChunk", 1L * 1024 * 1024,
        static v => long.TryParse(v, out long n) && n > 0 ? n : 1L * 1024 * 1024, readEveryTime: false);

    /// <summary>Fewest multiply-adds per parallel GEMM chunk. Default: 1048576. Replaces <c>AIDOTNET_GEMM_MIN_FMAS_PER_CHUNK</c>.</summary>
    public static long GemmMinFmasPerChunk
    {
        get => GemmMinFmasPerChunkOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            GemmMinFmasPerChunkOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> TransposedAPackAOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_TRANSA_PACK_A", "CpuEngineOptions.TransposedAPackA", readEveryTime: false);

    /// <summary>The 512-bit transposed-A GEMM tile reads A from a contiguous copy (bit-identical either way). Default: on. Replaces <c>AIDOTNET_TRANSA_PACK_A</c>.</summary>
    public static bool TransposedAPackA { get => TransposedAPackAOption.Value; set => TransposedAPackAOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> NarrowGemm512Option = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_NARROW512", "CpuEngineOptions.NarrowGemm512", readEveryTime: false);

    /// <summary>Narrow GEMMs take the 512-bit kernel where the hardware has it. Default: on. Replaces <c>AIDOTNET_NARROW512</c>.</summary>
    public static bool NarrowGemm512 { get => NarrowGemm512Option.Value; set => NarrowGemm512Option.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> Vector512DirectGemmOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_V512_DIRECT", "CpuEngineOptions.Vector512DirectGemm", readEveryTime: false);

    /// <summary>GEMMs may take the 512-bit direct tiles on AVX-512 hosts. Default: on. Replaces <c>AIDOTNET_V512_DIRECT</c>.</summary>
    public static bool Vector512DirectGemm { get => Vector512DirectGemmOption.Value; set => Vector512DirectGemmOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> PackStrip512Option = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_GEMM_PACK_STRIP", "CpuEngineOptions.PackStrip512", readEveryTime: false);

    /// <summary>The 512-bit direct GEMM packs each B strip into a contiguous copy (bit-identical either way). Default: on. Replaces <c>AIDOTNET_GEMM_PACK_STRIP</c>.</summary>
    public static bool PackStrip512 { get => PackStrip512Option.Value; set => PackStrip512Option.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> SmallOutputConvolutionOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_SMALL_OUT_CONV", "CpuEngineOptions.SmallOutputConvolution", readEveryTime: false);

    /// <summary>Convolutions with one to three outputs take the dedicated kernel. Default: on. Replaces <c>AIDOTNET_SMALL_OUT_CONV</c>.</summary>
    public static bool SmallOutputConvolution { get => SmallOutputConvolutionOption.Value; set => SmallOutputConvolutionOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> SmallOutputConvolutionAvx512Option = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_SMALL_OUT_CONV_AVX512", "CpuEngineOptions.SmallOutputConvolutionAvx512", readEveryTime: false);

    /// <summary>The small-output convolution takes its AVX-512 run where the hardware has it. Default: on. Replaces <c>AIDOTNET_SMALL_OUT_CONV_AVX512</c>.</summary>
    public static bool SmallOutputConvolutionAvx512 { get => SmallOutputConvolutionAvx512Option.Value; set => SmallOutputConvolutionAvx512Option.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> WinogradOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CONV_WINOGRAD", "CpuEngineOptions.Winograd", readEveryTime: false);

    /// <summary>3x3 convolutions may take the Winograd F(4x4, 3x3) kernels. Default: on. Replaces <c>AIDOTNET_CONV_WINOGRAD</c>.</summary>
    public static bool Winograd { get => WinogradOption.Value; set => WinogradOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool?> WinogradBlockedOption = new(
        "AIDOTNET_WINOGRAD_BLOCKED", "CpuEngineOptions.WinogradBlocked", null,
        static v => v == "1" ? true : v == "0" ? false : (bool?)null, readEveryTime: false);

    /// <summary>Winograd's blocked form: null (the default) for the shapes it suits, true for every shape, false for none (narrow layers keep the direct kernel). Replaces <c>AIDOTNET_WINOGRAD_BLOCKED</c>.</summary>
    public static bool? WinogradBlocked { get => WinogradBlockedOption.Value; set => WinogradBlockedOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<int?> WinogradMinPatchesOption = new(
        "AIDOTNET_WINOGRAD_MIN_PATCHES", "CpuEngineOptions.WinogradMinPatches", null,
        static v => int.TryParse(v, out int n) && n > 0 ? n : (int?)null, readEveryTime: false);

    /// <summary>Fewest patches the Winograd forward takes, or null for the built-in floor. Replaces <c>AIDOTNET_WINOGRAD_MIN_PATCHES</c>.</summary>
    public static int? WinogradMinPatches
    {
        get => WinogradMinPatchesOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            WinogradMinPatchesOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<int?> WinogradMinBackwardPatchesOption = new(
        "AIDOTNET_WINOGRAD_MIN_BACKWARD_PATCHES", "CpuEngineOptions.WinogradMinBackwardPatches", null,
        static v => int.TryParse(v, out int n) && n > 0 ? n : (int?)null, readEveryTime: false);

    /// <summary>Fewest patches the Winograd input and weight gradients take, or null for the built-in floors. Replaces <c>AIDOTNET_WINOGRAD_MIN_BACKWARD_PATCHES</c>.</summary>
    public static int? WinogradMinBackwardPatches
    {
        get => WinogradMinBackwardPatchesOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            WinogradMinBackwardPatchesOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> WinogradFewPatches512Option = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_WINOGRAD_FEW512", "CpuEngineOptions.WinogradFewPatches512", readEveryTime: false);

    /// <summary>Winograd's few-patch form runs 512-bit tiles where the hardware has them. Default: on. Replaces <c>AIDOTNET_WINOGRAD_FEW512</c>.</summary>
    public static bool WinogradFewPatches512 { get => WinogradFewPatches512Option.Value; set => WinogradFewPatches512Option.Set(value); }

    internal static readonly LegacyEnvironmentOption<int> WinogradFewMaxPatchesOption = new(
        "AIDOTNET_WINOGRAD_FEW_MAX_PATCHES", "CpuEngineOptions.WinogradFewMaxPatches", 32,
        static v => int.TryParse(v, out int n) && n >= 0 ? n : 32, readEveryTime: false);

    /// <summary>Most patches Winograd's few-patch form takes. Default: 32. Replaces <c>AIDOTNET_WINOGRAD_FEW_MAX_PATCHES</c>.</summary>
    public static int WinogradFewMaxPatches
    {
        get => WinogradFewMaxPatchesOption.Value;
        set
        {
            if (value < 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Not negative.");
            WinogradFewMaxPatchesOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> WinogradGemm512Option = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_WINOGRAD_GEMM512", "CpuEngineOptions.WinogradGemm512", readEveryTime: false);

    /// <summary>Winograd's blocked GEMM uses the 512-bit tile where the hardware has it. Default: on. Replaces <c>AIDOTNET_WINOGRAD_GEMM512</c>.</summary>
    public static bool WinogradGemm512 { get => WinogradGemm512Option.Value; set => WinogradGemm512Option.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ConvTransposeBatchedGemmOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CONV_TRANSPOSE_BATCHED_GEMM", "CpuEngineOptions.ConvTransposeBatchedGemm", readEveryTime: false);

    /// <summary>Transposed convolutions run as one batched GEMM. Default: on. Replaces <c>AIDOTNET_CONV_TRANSPOSE_BATCHED_GEMM</c>.</summary>
    public static bool ConvTransposeBatchedGemm { get => ConvTransposeBatchedGemmOption.Value; set => ConvTransposeBatchedGemmOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<long> ConvTransposeColumnCapOption = new(
        "AIDOTNET_CONV_TRANSPOSE_COL_CAP", "CpuEngineOptions.ConvTransposeColumnCap", 4L << 20,
        static v => long.TryParse(v, out long n) && n > 0 ? n : 4L << 20, readEveryTime: false);

    /// <summary>Floats of the batched transposed convolution's column buffer, beyond which the batch runs in chunks. Default: 4194304. Replaces <c>AIDOTNET_CONV_TRANSPOSE_COL_CAP</c>.</summary>
    public static long ConvTransposeColumnCap
    {
        get => ConvTransposeColumnCapOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            ConvTransposeColumnCapOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<string?> Conv3x3VariantOption = new(
        "AIDOTNET_CONV3X3_VARIANT", "CpuEngineOptions.Conv3x3Variant", null,
        LegacyEnvironmentParse.Text, readEveryTime: false);

    /// <summary>The 3x3 convolution kernel variant (<c>per-channel</c>, <c>block2</c>, <c>block4</c>, case-insensitive), or null to choose by shape. Replaces <c>AIDOTNET_CONV3X3_VARIANT</c>.</summary>
    public static string? Conv3x3Variant { get => Conv3x3VariantOption.Value; set => Conv3x3VariantOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> OneDnnOption = new(
        "AIDOTNET_DISABLE_ONEDNN", "CpuEngineOptions.OneDnn", true,
        static v => !(string.Equals(v, "1", StringComparison.OrdinalIgnoreCase) || string.Equals(v, "true", StringComparison.OrdinalIgnoreCase)), readEveryTime: true);

    /// <summary>oneDNN may be loaded where it is present; false keeps the managed kernels. Default: on. (The deprecated variable turned it off with <c>1</c> or <c>true</c>.) Replaces <c>AIDOTNET_DISABLE_ONEDNN</c>.</summary>
    public static bool OneDnn { get => OneDnnOption.Value; set => OneDnnOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> TraceOneDnnOption = new(
        "AIDOTNET_ONEDNN_TRACE", "CpuEngineOptions.TraceOneDnn", false,
        static v => string.Equals(v, "1", StringComparison.OrdinalIgnoreCase) || string.Equals(v, "true", StringComparison.OrdinalIgnoreCase)
            || string.Equals(v, "yes", StringComparison.OrdinalIgnoreCase), readEveryTime: true);

    /// <summary>Diagnostic: traces oneDNN loading and dispatch to the console. Default: off. Replaces <c>AIDOTNET_ONEDNN_TRACE</c>.</summary>
    public static bool TraceOneDnn { get => TraceOneDnnOption.Value; set => TraceOneDnnOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<int?> MatMulBlockSizeOption = new(
        "AIDOTNET_MATMUL_BLOCK_SIZE", "CpuEngineOptions.MatMulBlockSize", null,
        static v => int.TryParse(v, out int n) && n > 0 ? n : (int?)null, readEveryTime: false);

    /// <summary>The generic matmul's block size, or null for its own choice. Replaces <c>AIDOTNET_MATMUL_BLOCK_SIZE</c>.</summary>
    public static int? MatMulBlockSize
    {
        get => MatMulBlockSizeOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            MatMulBlockSizeOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<long?> MatMulBlasThresholdOption = new(
        "AIDOTNET_MATMUL_BLAS_THRESHOLD", "CpuEngineOptions.MatMulBlasThreshold", null,
        static v => long.TryParse(v, out long n) && n > 0 ? n : (long?)null, readEveryTime: false);

    /// <summary>Work at which the generic matmul hands over to BLAS, or null for its own choice. Replaces <c>AIDOTNET_MATMUL_BLAS_THRESHOLD</c>.</summary>
    public static long? MatMulBlasThreshold
    {
        get => MatMulBlasThresholdOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            MatMulBlasThresholdOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<long?> MatMulBlockedThresholdOption = new(
        "AIDOTNET_MATMUL_BLOCKED_THRESHOLD", "CpuEngineOptions.MatMulBlockedThreshold", null,
        static v => long.TryParse(v, out long n) && n > 0 ? n : (long?)null, readEveryTime: false);

    /// <summary>Work at which the generic matmul blocks, or null for its own choice. Replaces <c>AIDOTNET_MATMUL_BLOCKED_THRESHOLD</c>.</summary>
    public static long? MatMulBlockedThreshold
    {
        get => MatMulBlockedThresholdOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            MatMulBlockedThresholdOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<long?> MatMulParallelThresholdOption = new(
        "AIDOTNET_MATMUL_PARALLEL_THRESHOLD", "CpuEngineOptions.MatMulParallelThreshold", null,
        static v => long.TryParse(v, out long n) && n > 0 ? n : (long?)null, readEveryTime: false);

    /// <summary>Work at which the generic matmul runs in parallel, or null for its own choice. Replaces <c>AIDOTNET_MATMUL_PARALLEL_THRESHOLD</c>.</summary>
    public static long? MatMulParallelThreshold
    {
        get => MatMulParallelThresholdOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            MatMulParallelThresholdOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> TraceMatMulOption = new(
        "AIDOTNET_MATMUL_TRACE", "CpuEngineOptions.TraceMatMul", false,
        static v => string.Equals(v, "1", StringComparison.OrdinalIgnoreCase) || string.Equals(v, "true", StringComparison.OrdinalIgnoreCase) || string.Equals(v, "yes", StringComparison.OrdinalIgnoreCase), readEveryTime: false);

    /// <summary>Diagnostic: traces the generic matmul's route choices. Default: off. Replaces <c>AIDOTNET_MATMUL_TRACE</c>.</summary>
    public static bool TraceMatMul { get => TraceMatMulOption.Value; set => TraceMatMulOption.Set(value); }
}
