// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;

namespace AiDotNet.Tensors.Engines.BlasManaged;

/// <summary>
/// Process-wide switches of the managed BLAS: GEMM routes, blocking and autotuning. The defaults are what the
/// library ships tested; the switches exist for A/B comparisons and tuning.
/// </summary>
/// <remarks>
/// Each switch replaces an <c>AIDOTNET_*</c> environment variable, now deprecated: the variable is read only while its
/// switch has never been set, with a warning (naming the variable, never its value) the first time, and a set switch
/// always wins over it. The variable is read once; a set switch applies from the next GEMM.
/// </remarks>
public static class BlasGemmOptions
{
    internal static readonly LegacyEnvironmentOption<bool> AutotuneMeasurementOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_BLAS_AUTOTUNE_MEASURE", "BlasGemmOptions.AutotuneMeasurement", readEveryTime: false);

    /// <summary>GEMM block sizes are measured on first use of a shape (for production warm-up). Default: off. Replaces <c>AIDOTNET_BLAS_AUTOTUNE_MEASURE</c>.</summary>
    public static bool AutotuneMeasurement { get => AutotuneMeasurementOption.Value; set => AutotuneMeasurementOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> AutotuneOfflineOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_AUTOTUNE_OFFLINE", "BlasGemmOptions.AutotuneOffline", readEveryTime: false);

    /// <summary>Requests offline block-size autotuning (<see cref="Autotune.BlockSizeSweep"/>). Default: off. Replaces <c>AIDOTNET_AUTOTUNE_OFFLINE</c>.</summary>
    public static bool AutotuneOffline { get => AutotuneOfflineOption.Value; set => AutotuneOfflineOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ForceMachineKernelOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_FORCE_MK", "BlasGemmOptions.ForceMachineKernel", readEveryTime: false);

    /// <summary>Diagnostic: every float GEMM takes the machine-code kernel (A/B comparisons). Default: off. Replaces <c>AIDOTNET_FORCE_MK</c>.</summary>
    public static bool ForceMachineKernel { get => ForceMachineKernelOption.Value; set => ForceMachineKernelOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> GotoGemmOption = new(
        "AIDOTNET_DISABLE_GOTO", "BlasGemmOptions.GotoGemm", true,
        static v => v != "1", readEveryTime: false);

    /// <summary>Large float GEMMs take the GotoBLAS-style parallel path. Default: on. (The deprecated variable turned it off with <c>1</c>.) Replaces <c>AIDOTNET_DISABLE_GOTO</c>.</summary>
    public static bool GotoGemm { get => GotoGemmOption.Value; set => GotoGemmOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> DeterministicGotoGemmOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_GEMM_DETERMINISTIC_GOTO", "BlasGemmOptions.DeterministicGotoGemm", readEveryTime: false);

    /// <summary>Deterministic GEMMs may take the GotoBLAS-style path. Default: on. Replaces <c>AIDOTNET_GEMM_DETERMINISTIC_GOTO</c>.</summary>
    public static bool DeterministicGotoGemm { get => DeterministicGotoGemmOption.Value; set => DeterministicGotoGemmOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> GemmBf16Option = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_GEMM_BF16", "BlasGemmOptions.GemmBf16", readEveryTime: false);

    /// <summary>Large GEMMs pack their operands as bfloat16 (reduced precision). Default: off. Replaces <c>AIDOTNET_GEMM_BF16</c>.</summary>
    public static bool GemmBf16 { get => GemmBf16Option.Value; set => GemmBf16Option.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ForwardPackBothBlockingOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_GEMM_FORWARD_PACKBOTH", "BlasGemmOptions.ForwardPackBothBlocking", readEveryTime: false);

    /// <summary>The forward GEMM takes the PackBoth blocking optimizations. Default: on. Replaces <c>AIDOTNET_GEMM_FORWARD_PACKBOTH</c>.</summary>
    public static bool ForwardPackBothBlocking { get => ForwardPackBothBlockingOption.Value; set => ForwardPackBothBlockingOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> WaveQuantizedMcOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_GEMM_WAVE_MC", "BlasGemmOptions.WaveQuantizedMc", readEveryTime: false);

    /// <summary>The M-axis GEMM shrinks its row block to split work into even waves across cores. Default: off. Replaces <c>AIDOTNET_GEMM_WAVE_MC</c>.</summary>
    public static bool WaveQuantizedMc { get => WaveQuantizedMcOption.Value; set => WaveQuantizedMcOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<int?> GemmMcOption = new(
        "AIDOTNET_GEMM_MC", "BlasGemmOptions.GemmMc", null,
        static v => int.TryParse(v, out int n) && n > 0 ? n : (int?)null, readEveryTime: false);

    /// <summary>The PackBoth GEMM's row block (mc), or null for the computed value. Replaces <c>AIDOTNET_GEMM_MC</c>.</summary>
    public static int? GemmMc
    {
        get => GemmMcOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            GemmMcOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<int?> GemmNcOption = new(
        "AIDOTNET_GEMM_NC", "BlasGemmOptions.GemmNc", null,
        static v => int.TryParse(v, out int n) && n > 0 ? n : (int?)null, readEveryTime: false);

    /// <summary>The PackBoth GEMM's column block (nc), or null for the computed value. Replaces <c>AIDOTNET_GEMM_NC</c>.</summary>
    public static int? GemmNc
    {
        get => GemmNcOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            GemmNcOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<int?> GemmKcOption = new(
        "AIDOTNET_GEMM_KC", "BlasGemmOptions.GemmKc", null,
        static v => int.TryParse(v, out int n) && n >= 0 ? n : (int?)null, readEveryTime: false);

    /// <summary>The GEMMs' depth block (kc), or null for the computed value; 0 turns the 512-bit direct GEMM's strip blocking off. Replaces <c>AIDOTNET_GEMM_KC</c>.</summary>
    public static int? GemmKc
    {
        get => GemmKcOption.Value;
        set
        {
            if (value < 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Not negative.");
            GemmKcOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> ThinMGotoOn512Option = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_THINM_GOTO_512", "BlasGemmOptions.ThinMGotoOn512", readEveryTime: false);

    /// <summary>Thin-M GEMMs take the GotoBLAS-style path on AVX-512 hosts too. Default: off. Replaces <c>AIDOTNET_THINM_GOTO_512</c>.</summary>
    public static bool ThinMGotoOn512 { get => ThinMGotoOn512Option.Value; set => ThinMGotoOn512Option.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> Avx512GemmTileOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_AVX512_GEMM_TILE", "BlasGemmOptions.Avx512GemmTile", readEveryTime: false);

    /// <summary>AVX-512 hosts pack for the 16x16 GEMM tile (off: the AVX2 tiles). Default: on. Replaces <c>AIDOTNET_AVX512_GEMM_TILE</c>.</summary>
    public static bool Avx512GemmTile { get => Avx512GemmTileOption.Value; set => Avx512GemmTileOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> CcxGemmOption = new(
        "AIDOTNET_DISABLE_CCX", "BlasGemmOptions.CcxGemm", true,
        static v => v != "1", readEveryTime: false);

    /// <summary>Large GEMMs split across CPU complexes (CCX). Default: on. (The deprecated variable turned it off with <c>1</c>.) Replaces <c>AIDOTNET_DISABLE_CCX</c>.</summary>
    public static bool CcxGemm { get => CcxGemmOption.Value; set => CcxGemmOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> Ccx1DOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_CCX_1D", "BlasGemmOptions.Ccx1D", readEveryTime: false);

    /// <summary>The CCX GEMM takes its 1D-N split where the strip fits (A/B comparisons). Default: off. Replaces <c>AIDOTNET_CCX_1D</c>.</summary>
    public static bool Ccx1D { get => Ccx1DOption.Value; set => Ccx1DOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<int> CcxKcOption = new(
        "AIDOTNET_CCX_KC", "BlasGemmOptions.CcxKc", 0,
        static v => int.TryParse(v, out int n) ? n : 0, readEveryTime: false);

    /// <summary>The CCX GEMM's 2D-path depth block, or 0 for the computed value. Replaces <c>AIDOTNET_CCX_KC</c>.</summary>
    public static int CcxKc { get => CcxKcOption.Value; set => CcxKcOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<int> CcxMinMOption = new(
        "AIDOTNET_CCX_MINM", "BlasGemmOptions.CcxMinM", 512,
        static v => int.TryParse(v, out int n) && n > 0 ? n : 512, readEveryTime: false);

    /// <summary>Smallest M the CCX GEMM takes. Default: 512. Replaces <c>AIDOTNET_CCX_MINM</c>.</summary>
    public static int CcxMinM
    {
        get => CcxMinMOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            CcxMinMOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> GemmShapeHistogramOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_GEMM_HISTOGRAM", "BlasGemmOptions.GemmShapeHistogram", readEveryTime: false);

    /// <summary>Diagnostic: records every GEMM's shape and time (<see cref="AiDotNet.Tensors.Engines.BlasManaged.GemmShapeHistogram"/>). Default: off. Replaces <c>AIDOTNET_GEMM_HISTOGRAM</c>.</summary>
    public static bool GemmShapeHistogram
    {
        get => AiDotNet.Tensors.Engines.BlasManaged.GemmShapeHistogram.IsRecording;
        set
        {
            GemmShapeHistogramOption.Set(value);
            AiDotNet.Tensors.Engines.BlasManaged.GemmShapeHistogram.Enabled = value;
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> GemmTraceOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_GEMM_TRACE", "BlasGemmOptions.GemmTrace", readEveryTime: false);

    /// <summary>Diagnostic: traces the parallel path each packed GEMM takes. Default: off. Replaces <c>AIDOTNET_GEMM_TRACE</c>.</summary>
    public static bool GemmTrace { get => GemmTraceOption.Value; set => GemmTraceOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<int> GemmPrefetchDistanceOption = new(
        "AIDOTNET_GEMM_PF_DIST", "BlasGemmOptions.GemmPrefetchDistance", 8,
        static v => int.TryParse(v, out int n) && n > 0 ? Math.Min(n, 1024) : 8, readEveryTime: false);

    /// <summary>K-steps the AVX2 6x16 GEMM kernel prefetches ahead (at most 1024). Default: 8. Replaces <c>AIDOTNET_GEMM_PF_DIST</c>.</summary>
    public static int GemmPrefetchDistance
    {
        get => GemmPrefetchDistanceOption.Value;
        set
        {
            if (value <= 0 || value > 1024) throw new ArgumentOutOfRangeException(nameof(value), value, "In 1..1024.");
            GemmPrefetchDistanceOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> GemmPrefetchOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_GEMM_PREFETCH", "BlasGemmOptions.GemmPrefetch", readEveryTime: false);

    /// <summary>The PackBoth 6x16 tile prefetches its panels. Default: off. Replaces <c>AIDOTNET_GEMM_PREFETCH</c>.</summary>
    public static bool GemmPrefetch { get => GemmPrefetchOption.Value; set => GemmPrefetchOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> GemmSingleRegionOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_GEMM_SINGLE_REGION", "BlasGemmOptions.GemmSingleRegion", readEveryTime: false);

    /// <summary>The M-axis PackBoth GEMM runs one persistent parallel region. Default: on. Replaces <c>AIDOTNET_GEMM_SINGLE_REGION</c>.</summary>
    public static bool GemmSingleRegion { get => GemmSingleRegionOption.Value; set => GemmSingleRegionOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> Avx512StreamingOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_AVX512_STREAMING", "BlasGemmOptions.Avx512Streaming", readEveryTime: false);

    /// <summary>AVX-512 hosts run the 512-bit streaming kernels ahead of the AVX2 ones. Default: off. Replaces <c>AIDOTNET_AVX512_STREAMING</c>.</summary>
    public static bool Avx512Streaming { get => Avx512StreamingOption.Value; set => Avx512StreamingOption.Set(value); }
}
