// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Process-wide switches of the CUDA backend and its kernel code generation: kernel and library routes (convolution
/// engines, declared codegen programs, cuBLAS/cuBLASLt/cuDNN use), precision choices, toolkit discovery and backend
/// diagnostics. The defaults are what the library ships tested; the switches exist for A/B comparisons, deployment
/// and to turn off a route that misbehaves on a particular device.
/// </summary>
/// <remarks>
/// Each switch replaces an <c>AIDOTNET_*</c> environment variable, now deprecated: the variable is read only while its
/// switch has never been set, with a warning the first time, and a set switch always wins over it. Most are read when a
/// backend or kernel route is first used, so set them before creating a GPU engine.
/// </remarks>
public static class CudaBackendOptions
{
    internal static readonly LegacyEnvironmentOption<bool> AllowVendorLibrariesOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_ALLOW_VENDOR_LIBRARIES", "CudaBackendOptions.AllowVendorLibraries", readEveryTime: true);

    /// <summary>Direct-PTX autotuning may time vendor libraries (cuBLAS, cuDNN) as candidates. Default: on. Replaces <c>AIDOTNET_ALLOW_VENDOR_LIBRARIES</c>.</summary>
    public static bool AllowVendorLibraries { get => AllowVendorLibrariesOption.Value; set => AllowVendorLibrariesOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<string?> CodegenAutotuneCacheFileOption = new(
        "AIDOTNET_CODEGEN_AUTOTUNE_CACHE", "CudaBackendOptions.CodegenAutotuneCacheFile", null,
        LegacyEnvironmentParse.Text, readEveryTime: true);

    /// <summary>The codegen autotune cache file, or null for <c>artifacts/autotune.tsv</c>. Replaces <c>AIDOTNET_CODEGEN_AUTOTUNE_CACHE</c>.</summary>
    public static string? CodegenAutotuneCacheFile { get => CodegenAutotuneCacheFileOption.Value; set => CodegenAutotuneCacheFileOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<int> PtxReductionUnrollOption = new(
        "AIDOTNET_REDUCTION_UNROLL", "CudaBackendOptions.PtxReductionUnroll", 16,
        static v => int.TryParse(v, out int n) && n >= 1 ? n : 16, readEveryTime: false);

    /// <summary>Unroll factor of generated PTX reductions. Default: 16. Replaces <c>AIDOTNET_REDUCTION_UNROLL</c>.</summary>
    public static int PtxReductionUnroll
    {
        get => PtxReductionUnrollOption.Value;
        set
        {
            if (value < 1) throw new ArgumentOutOfRangeException(nameof(value), value, "At least 1.");
            PtxReductionUnrollOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<string?> FusionTileCacheDirectoryOption = new(
        "AIDOTNET_FUSION_TILE_CACHE_DIR", "CudaBackendOptions.FusionTileCacheDirectory", null,
        LegacyEnvironmentParse.Text, readEveryTime: true);

    /// <summary>Where compiled fusion-tile artifacts are cached, or null for the default location. Replaces <c>AIDOTNET_FUSION_TILE_CACHE_DIR</c>.</summary>
    public static string? FusionTileCacheDirectory { get => FusionTileCacheDirectoryOption.Value; set => FusionTileCacheDirectoryOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<string?> DeclaredKernelArchitecturesOption = new(
        "AIDOTNET_DECLARED_KERNELS_ARCH", "CudaBackendOptions.DeclaredKernelArchitectures", null,
        LegacyEnvironmentParse.Text, readEveryTime: false);

    /// <summary>Compute capabilities (comma-separated, such as <c>86,89</c>, or <c>all</c>) the declared codegen kernels are released for; null keeps the documented lanes. Replaces <c>AIDOTNET_DECLARED_KERNELS_ARCH</c>.</summary>
    public static string? DeclaredKernelArchitectures { get => DeclaredKernelArchitecturesOption.Value; set => DeclaredKernelArchitecturesOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> CudnnForwardHeuristicOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CUDNN_FWD_HEURISTIC", "CudaBackendOptions.CudnnForwardHeuristic", readEveryTime: false);

    /// <summary>cuDNN forward convolutions pick their algorithm by heuristic. Default: on. Replaces <c>AIDOTNET_CUDNN_FWD_HEURISTIC</c>.</summary>
    public static bool CudnnForwardHeuristic { get => CudnnForwardHeuristicOption.Value; set => CudnnForwardHeuristicOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> CublasLtAutotuneOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CUBLASLT_AUTOTUNE", "CudaBackendOptions.CublasLtAutotune", readEveryTime: false);

    /// <summary>cuBLASLt GEMMs time the heuristic candidates and keep the fastest. Default: on. Replaces <c>AIDOTNET_CUBLASLT_AUTOTUNE</c>.</summary>
    public static bool CublasLtAutotune { get => CublasLtAutotuneOption.Value; set => CublasLtAutotuneOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> CublasLtFusedEpilogueOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_CUBLASLT_FUSED", "CudaBackendOptions.CublasLtFusedEpilogue", readEveryTime: false);

    /// <summary>GEMM bias/activation epilogues run fused in cuBLASLt. Default: off. Replaces <c>AIDOTNET_CUBLASLT_FUSED</c>.</summary>
    public static bool CublasLtFusedEpilogue { get => CublasLtFusedEpilogueOption.Value; set => CublasLtFusedEpilogueOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> BatchNormMaskFromInputOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_BN_MASK_FROM_INPUT", "CudaBackendOptions.BatchNormMaskFromInput", readEveryTime: false);

    /// <summary>The fused BatchNorm+ReLU backward rebuilds the ReLU mask from its input instead of reading the output. Default: on. Replaces <c>AIDOTNET_BN_MASK_FROM_INPUT</c>.</summary>
    public static bool BatchNormMaskFromInput { get => BatchNormMaskFromInputOption.Value; set => BatchNormMaskFromInputOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> BatchNormSplitOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_BN_SPLIT", "CudaBackendOptions.BatchNormSplit", readEveryTime: false);

    /// <summary>BatchNorm runs its split-reduction variant on the slices it suits. Default: on. Replaces <c>AIDOTNET_BN_SPLIT</c>.</summary>
    public static bool BatchNormSplit { get => BatchNormSplitOption.Value; set => BatchNormSplitOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> DisableCublasOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_DISABLE_CUBLAS", "CudaBackendOptions.DisableCublas", readEveryTime: false);

    /// <summary>Never loads cuBLAS; GEMMs take the library's own kernels. Default: off. Replaces <c>AIDOTNET_DISABLE_CUBLAS</c>.</summary>
    public static bool DisableCublas { get => DisableCublasOption.Value; set => DisableCublasOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ConvEngineForwardOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CONV_ENGINE_FPROP", "CudaBackendOptions.ConvEngineForward", readEveryTime: false);

    /// <summary>Forward convolutions may use the implicit-GEMM convolution engine. Default: on. Replaces <c>AIDOTNET_CONV_ENGINE_FPROP</c>.</summary>
    public static bool ConvEngineForward { get => ConvEngineForwardOption.Value; set => ConvEngineForwardOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ConvEngineBackwardOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CONV_ENGINE_BACKWARD", "CudaBackendOptions.ConvEngineBackward", readEveryTime: false);

    /// <summary>Convolution backwards may use the implicit-GEMM convolution engine. Default: on. Replaces <c>AIDOTNET_CONV_ENGINE_BACKWARD</c>.</summary>
    public static bool ConvEngineBackward { get => ConvEngineBackwardOption.Value; set => ConvEngineBackwardOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<int> ConvEngineWgradBlocksPerSmOption = new(
        "AIDOTNET_CE_WGRAD_BLOCKS_PER_SM", "CudaBackendOptions.ConvEngineWgradBlocksPerSm", 4,
        static v => int.TryParse(v, out int n) && n > 0 ? n : 4, readEveryTime: false);

    /// <summary>Blocks per multiprocessor of the convolution engine's weight-gradient split. Default: 4. Replaces <c>AIDOTNET_CE_WGRAD_BLOCKS_PER_SM</c>.</summary>
    public static int ConvEngineWgradBlocksPerSm
    {
        get => ConvEngineWgradBlocksPerSmOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "At least 1.");
            ConvEngineWgradBlocksPerSmOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> ConvTensorCoresOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CONV_TENSOR_CORES", "CudaBackendOptions.ConvTensorCores", readEveryTime: false);

    /// <summary>The convolution engine uses tensor-core mainloops where the device has them. Default: on. Replaces <c>AIDOTNET_CONV_TENSOR_CORES</c>.</summary>
    public static bool ConvTensorCores { get => ConvTensorCoresOption.Value; set => ConvTensorCoresOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ImplicitConvWgradOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CONV_IMPLICIT_WGRAD", "CudaBackendOptions.ImplicitConvWgrad", readEveryTime: false);

    /// <summary>Weight gradients may use the implicit-GEMM kernels. Default: on. Replaces <c>AIDOTNET_CONV_IMPLICIT_WGRAD</c>.</summary>
    public static bool ImplicitConvWgrad { get => ImplicitConvWgradOption.Value; set => ImplicitConvWgradOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ImplicitConvDgradOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CONV_IMPLICIT_DGRAD", "CudaBackendOptions.ImplicitConvDgrad", readEveryTime: false);

    /// <summary>Input gradients may use the implicit-GEMM kernels. Default: on. Replaces <c>AIDOTNET_CONV_IMPLICIT_DGRAD</c>.</summary>
    public static bool ImplicitConvDgrad { get => ImplicitConvDgradOption.Value; set => ImplicitConvDgradOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ConvTransposeGemmOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CONV_TRANSPOSE_GEMM", "CudaBackendOptions.ConvTransposeGemm", readEveryTime: false);

    /// <summary>Transposed convolutions run forward as a single GEMM (CUDA and the portable backends). Default: on.
    /// Replaces <c>AIDOTNET_CONV_TRANSPOSE_GEMM</c>.</summary>
    public static bool ConvTransposeGemm { get => ConvTransposeGemmOption.Value; set => ConvTransposeGemmOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ConvGemmBackwardOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CONV_GEMM_BACKWARD", "CudaBackendOptions.ConvGemmBackward", readEveryTime: false);

    /// <summary>Convolution backwards may use the im2col GEMM routes. Default: on. Replaces <c>AIDOTNET_CONV_GEMM_BACKWARD</c>.</summary>
    public static bool ConvGemmBackward { get => ConvGemmBackwardOption.Value; set => ConvGemmBackwardOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> CudnnExecutionDiagnosticsOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_CUDNN_EXECUTION_DIAGNOSTICS", "CudaBackendOptions.CudnnExecutionDiagnostics", readEveryTime: false);

    /// <summary>Diagnostic: counts cuDNN convolution executions per direction. Default: off. Replaces <c>AIDOTNET_CUDNN_EXECUTION_DIAGNOSTICS</c>.</summary>
    public static bool CudnnExecutionDiagnostics { get => CudnnExecutionDiagnosticsOption.Value; set => CudnnExecutionDiagnosticsOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> CudnnChannelsLastEpilogueOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CUDNN_NHWC_EPILOGUE", "CudaBackendOptions.CudnnChannelsLastEpilogue", readEveryTime: false);

    /// <summary>Channels-last cuDNN forward candidates use the fused epilogue route. Default: on. Replaces <c>AIDOTNET_CUDNN_NHWC_EPILOGUE</c>.</summary>
    public static bool CudnnChannelsLastEpilogue { get => CudnnChannelsLastEpilogueOption.Value; set => CudnnChannelsLastEpilogueOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> TransposeAsConvolutionOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_TRANSPOSE_AS_CONV", "CudaBackendOptions.TransposeAsConvolution", readEveryTime: false);

    /// <summary>Transposed convolutions may run as a declared convolution variant. Default: on. Replaces <c>AIDOTNET_TRANSPOSE_AS_CONV</c>.</summary>
    public static bool TransposeAsConvolution { get => TransposeAsConvolutionOption.Value; set => TransposeAsConvolutionOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> DeclaredCsrSpMMOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_DECLARED_CSR_SPMM", "CudaBackendOptions.DeclaredCsrSpMM", readEveryTime: false);

    /// <summary>CSR sparse-dense matmuls use the declared codegen kernel. Default: off. Replaces <c>AIDOTNET_DECLARED_CSR_SPMM</c>.</summary>
    public static bool DeclaredCsrSpMM { get => DeclaredCsrSpMMOption.Value; set => DeclaredCsrSpMMOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> DeclaredKernelsOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_DECLARED_KERNELS", "CudaBackendOptions.DeclaredKernels", readEveryTime: false);

    /// <summary>Ops with a declared codegen program use it. Default: on. Replaces <c>AIDOTNET_DECLARED_KERNELS</c>.</summary>
    public static bool DeclaredKernels { get => DeclaredKernelsOption.Value; set => DeclaredKernelsOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<long?> DeclaredScratchBudgetMegabytesOption = new(
        "AIDOTNET_DECLARED_SCRATCH_BUDGET_MB", "CudaBackendOptions.DeclaredScratchBudgetMegabytes", null,
        static v => long.TryParse(v, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out long mb) && mb > 0 ? mb : (long?)null, readEveryTime: true);

    /// <summary>Scratch budget of declared programs, in megabytes, or null for an eighth of the device (at least 256 MB). Read when a backend first needs it. Replaces <c>AIDOTNET_DECLARED_SCRATCH_BUDGET_MB</c>.</summary>
    public static long? DeclaredScratchBudgetMegabytes
    {
        get => DeclaredScratchBudgetMegabytesOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "At least 1 MB.");
            DeclaredScratchBudgetMegabytesOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> DeclaredScatterRowsOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_DECLARED_SCATTER_ROWS", "CudaBackendOptions.DeclaredScatterRows", readEveryTime: false);

    /// <summary>Row scatters use the declared codegen kernel. Default: off. Replaces <c>AIDOTNET_DECLARED_SCATTER_ROWS</c>.</summary>
    public static bool DeclaredScatterRows { get => DeclaredScatterRowsOption.Value; set => DeclaredScatterRowsOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> DeclaredStridedOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_DECLARED_STRIDED", "CudaBackendOptions.DeclaredStrided", readEveryTime: false);

    /// <summary>Strided copies use the declared codegen kernel. Default: off. Replaces <c>AIDOTNET_DECLARED_STRIDED</c>.</summary>
    public static bool DeclaredStrided { get => DeclaredStridedOption.Value; set => DeclaredStridedOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ConvStride2K3DgradOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CONV_S2K3_DGRAD", "CudaBackendOptions.ConvStride2K3Dgrad", readEveryTime: false);

    /// <summary>The 3x3 stride-2 input-gradient kernel is a candidate (CUDA and the portable backends). Default: on. Replaces <c>AIDOTNET_CONV_S2K3_DGRAD</c>.</summary>
    public static bool ConvStride2K3Dgrad { get => ConvStride2K3DgradOption.Value; set => ConvStride2K3DgradOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ConvStride2K1DgradOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CONV_S2K1_DGRAD", "CudaBackendOptions.ConvStride2K1Dgrad", readEveryTime: false);

    /// <summary>The 1x1 stride-2 input-gradient kernel is a candidate (CUDA and the portable backends). Default: on. Replaces <c>AIDOTNET_CONV_S2K1_DGRAD</c>.</summary>
    public static bool ConvStride2K1Dgrad { get => ConvStride2K1DgradOption.Value; set => ConvStride2K1DgradOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> GemmRoutesOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_GEMM_ROUTES", "CudaBackendOptions.GemmRoutes", readEveryTime: false);

    /// <summary>Direct-PTX GEMM routes are active. Default: on. Replaces <c>AIDOTNET_GEMM_ROUTES</c>.</summary>
    public static bool GemmRoutes { get => GemmRoutesOption.Value; set => GemmRoutesOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<string?> MmaRateSourceOption = new(
        "AIDOTNET_MMA_RATE_SOURCE", "CudaBackendOptions.MmaRateSource", null,
        LegacyEnvironmentParse.Text, readEveryTime: false);

    /// <summary>Where the FP16-accumulate decision reads the tensor-core rate: <c>driver</c>, <c>probe</c>, or null/<c>auto</c>. Read when a backend is created. Replaces <c>AIDOTNET_MMA_RATE_SOURCE</c>.</summary>
    public static string? MmaRateSource { get => MmaRateSourceOption.Value; set => MmaRateSourceOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool?> Fp16AccumulateOption = new(
        "AIDOTNET_FP16_ACCUMULATE", "CudaBackendOptions.Fp16Accumulate", null,
        static v => v == "0" ? false : v == "1" ? true : (bool?)null, readEveryTime: false);

    /// <summary>FP16-accumulate GEMMs: null (the default) where they pay off, true always, false never. Replaces <c>AIDOTNET_FP16_ACCUMULATE</c>.</summary>
    public static bool? Fp16Accumulate { get => Fp16AccumulateOption.Value; set => Fp16AccumulateOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ConvR8ForwardOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CONV_R8_FPROP", "CudaBackendOptions.ConvR8Forward", readEveryTime: false);

    /// <summary>The 8x8 micro-tile forward convolution kernels are candidates. Default: on. Replaces <c>AIDOTNET_CONV_R8_FPROP</c>.</summary>
    public static bool ConvR8Forward { get => ConvR8ForwardOption.Value; set => ConvR8ForwardOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ConvR8WgradOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CONV_R8_WGRAD", "CudaBackendOptions.ConvR8Wgrad", readEveryTime: false);

    /// <summary>The 8x8 micro-tile weight-gradient kernels are candidates. Default: on. Replaces <c>AIDOTNET_CONV_R8_WGRAD</c>.</summary>
    public static bool ConvR8Wgrad { get => ConvR8WgradOption.Value; set => ConvR8WgradOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> FusedGruOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CUDA_FUSED_GRU", "CudaBackendOptions.FusedGru", readEveryTime: false);

    /// <summary>GRU sequences use the fused CUDA kernels. Default: on. Replaces <c>AIDOTNET_CUDA_FUSED_GRU</c>.</summary>
    public static bool FusedGru { get => FusedGruOption.Value; set => FusedGruOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ImplicitConvolutionOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_IMPLICIT_CONV", "CudaBackendOptions.ImplicitConvolution", readEveryTime: false);

    /// <summary>Convolutions may use the implicit (no im2col) kernel. Default: on. Replaces <c>AIDOTNET_IMPLICIT_CONV</c>.</summary>
    public static bool ImplicitConvolution { get => ImplicitConvolutionOption.Value; set => ImplicitConvolutionOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> SkinnyGemmOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_SKINNY_GEMM", "CudaBackendOptions.SkinnyGemm", readEveryTime: false);

    /// <summary>Skinny GEMMs use the dedicated kernel. Default: on. Replaces <c>AIDOTNET_SKINNY_GEMM</c>.</summary>
    public static bool SkinnyGemm { get => SkinnyGemmOption.Value; set => SkinnyGemmOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> SortedScatterOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_SORTED_SCATTER", "CudaBackendOptions.SortedScatter", readEveryTime: false);

    /// <summary>Deterministic scatters use the sorted kernels instead of the scanning ones. Default: on. Replaces <c>AIDOTNET_SORTED_SCATTER</c>.</summary>
    public static bool SortedScatter { get => SortedScatterOption.Value; set => SortedScatterOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> GraphStepIoOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_GRAPH_STEP_IO", "CudaBackendOptions.GraphStepIo", readEveryTime: true);

    /// <summary>Captured steps copy their inputs with the step-I/O kernel. Default: on. Replaces <c>AIDOTNET_GRAPH_STEP_IO</c>.</summary>
    public static bool GraphStepIo { get => GraphStepIoOption.Value; set => GraphStepIoOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ConvPreActivationOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CONV_PREACTIVATION", "CudaBackendOptions.ConvPreActivation", readEveryTime: false);

    /// <summary>Tuned convolutions may fuse a preceding activation. Default: on. Replaces <c>AIDOTNET_CONV_PREACTIVATION</c>.</summary>
    public static bool ConvPreActivation { get => ConvPreActivationOption.Value; set => ConvPreActivationOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> TuneInCapturedGraphOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_TUNE_CAPTURED", "CudaBackendOptions.TuneInCapturedGraph", readEveryTime: false);

    /// <summary>Tuned kernel candidates are timed inside a captured graph where the driver has graphs. Default: on. Replaces <c>AIDOTNET_TUNE_CAPTURED</c>.</summary>
    public static bool TuneInCapturedGraph { get => TuneInCapturedGraphOption.Value; set => TuneInCapturedGraphOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> CudaGraphProbeOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_CUDA_GRAPH_PROBE", "CudaBackendOptions.CudaGraphProbe", readEveryTime: true);

    /// <summary>Diagnostic: probes CUDA-graph capture when a backend is created and traces the result. Default: off. Replaces <c>AIDOTNET_CUDA_GRAPH_PROBE</c>.</summary>
    public static bool CudaGraphProbe { get => CudaGraphProbeOption.Value; set => CudaGraphProbeOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<string?> CudaIncludeDirectoryOption = new(
        "AIDOTNET_CUDA_INCLUDE", "CudaBackendOptions.CudaIncludeDirectory", null,
        LegacyEnvironmentParse.Text, readEveryTime: true);

    /// <summary>The CUDA headers directory NVRTC compiles against, checked before toolkit discovery; null to discover. Replaces <c>AIDOTNET_CUDA_INCLUDE</c>.</summary>
    public static string? CudaIncludeDirectory { get => CudaIncludeDirectoryOption.Value; set => CudaIncludeDirectoryOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<string?> CudaRuntimeDirectoriesOption = new(
        "AIDOTNET_CUDA_DIR", "CudaBackendOptions.CudaRuntimeDirectories", null,
        LegacyEnvironmentParse.Text, readEveryTime: true);

    /// <summary>Directories (path-separator separated) searched first for the CUDA runtime libraries; null to discover. Replaces <c>AIDOTNET_CUDA_DIR</c>.</summary>
    public static string? CudaRuntimeDirectories { get => CudaRuntimeDirectoriesOption.Value; set => CudaRuntimeDirectoriesOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> TraceFp16SetupOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_FP16_SETUP_DIAG", "CudaBackendOptions.TraceFp16Setup", readEveryTime: true);

    /// <summary>Diagnostic: writes the FP16 kernel setup to <c>aidotnet_fp16_setup.txt</c> under the temp directory. Default: off. Replaces <c>AIDOTNET_FP16_SETUP_DIAG</c>.</summary>
    public static bool TraceFp16Setup { get => TraceFp16SetupOption.Value; set => TraceFp16SetupOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> PoisonUninitializedBuffersOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_GPU_POISON_UNINITIALIZED", "CudaBackendOptions.PoisonUninitializedBuffers", readEveryTime: false);

    /// <summary>Diagnostic: fills uninitialized allocations with NaN so a read before a write shows. Default: off. Replaces <c>AIDOTNET_GPU_POISON_UNINITIALIZED</c>.</summary>
    public static bool PoisonUninitializedBuffers { get => PoisonUninitializedBuffersOption.Value; set => PoisonUninitializedBuffersOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> DisableVec4KernelsOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_NO_VEC4", "CudaBackendOptions.DisableVec4Kernels", readEveryTime: false);

    /// <summary>Diagnostic: never uses the float4-vectorized elementwise kernels. Default: off. Replaces <c>AIDOTNET_NO_VEC4</c>.</summary>
    public static bool DisableVec4Kernels { get => DisableVec4KernelsOption.Value; set => DisableVec4KernelsOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> CublasWorkspaceOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CUBLAS_WORKSPACE", "CudaBackendOptions.CublasWorkspace", readEveryTime: true);

    /// <summary>cuBLAS handles get a library-owned workspace (capture-safe GEMMs). Default: on. Replaces <c>AIDOTNET_CUBLAS_WORKSPACE</c>.</summary>
    public static bool CublasWorkspace { get => CublasWorkspaceOption.Value; set => CublasWorkspaceOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> CublasPrewarmOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CUBLAS_PREWARM", "CudaBackendOptions.CublasPrewarm", readEveryTime: true);

    /// <summary>cuBLAS is loaded and warmed in the background when a backend is created. Default: on. Replaces <c>AIDOTNET_CUBLAS_PREWARM</c>.</summary>
    public static bool CublasPrewarm { get => CublasPrewarmOption.Value; set => CublasPrewarmOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> KernelLaunchCheckOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_KERNEL_LAUNCH_CHECK", "CudaBackendOptions.KernelLaunchCheck", readEveryTime: false);

    /// <summary>Diagnostic: synchronizes and checks after every kernel launch. Default: off. Replaces <c>AIDOTNET_KERNEL_LAUNCH_CHECK</c>.</summary>
    public static bool KernelLaunchCheck { get => KernelLaunchCheckOption.Value; set => KernelLaunchCheckOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool?> StreamOrderedAllocationOption = new(
        "AIDOTNET_CUDA_ASYNC_ALLOC", "CudaBackendOptions.StreamOrderedAllocation", null,
        static v => v != "0", readEveryTime: true);

    /// <summary>The stream-ordered allocator: null (the default) uses it and falls back with a warning where the driver lacks it; true requires it (a backend without it throws); false uses the synchronous allocator. Read when a backend is created. Replaces <c>AIDOTNET_CUDA_ASYNC_ALLOC</c>.</summary>
    public static bool? StreamOrderedAllocation { get => StreamOrderedAllocationOption.Value; set => StreamOrderedAllocationOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> AllowTf32Option = new(
        "AIDOTNET_DISABLE_TF32", "CudaBackendOptions.AllowTf32", true,
        static v => false, readEveryTime: true);

    /// <summary>TF32 GEMMs on Ampere and later. Default: on. The deprecated variable turned it off when set to anything. Replaces <c>AIDOTNET_DISABLE_TF32</c>.</summary>
    public static bool AllowTf32 { get => AllowTf32Option.Value; set => AllowTf32Option.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ConvTf32Option = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CONV_TF32", "CudaBackendOptions.ConvTf32", readEveryTime: true);

    /// <summary>TF32 convolutions in the implicit-GEMM engine on Ampere and later. Default: on. Replaces <c>AIDOTNET_CONV_TF32</c>.</summary>
    public static bool ConvTf32 { get => ConvTf32Option.Value; set => ConvTf32Option.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ConvWinogradF4Option = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_CONV_WINOGRAD_F4", "CudaBackendOptions.ConvWinogradF4", readEveryTime: true);

    /// <summary>Winograd F(4x4, 3x3) convolution candidates (reduced precision). Default: off. Replaces <c>AIDOTNET_CONV_WINOGRAD_F4</c>.</summary>
    public static bool ConvWinogradF4 { get => ConvWinogradF4Option.Value; set => ConvWinogradF4Option.Set(value); }

}
