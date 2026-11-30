// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Process-wide settings of the CPU convolution kernels.
/// </summary>
/// <remarks>
/// The older <c>AIDOTNET_DIRECT_CONV_AVX512</c> environment variable (<c>0</c> turns the 512-bit direct-convolution
/// tiles off) is deprecated: it is read only while <see cref="UseAvx512Convolution"/> has never been set, with a
/// warning, and a set <see cref="UseAvx512Convolution"/> always wins over it. It turns off the direct convolution's
/// 512-bit tiles only, as it always did; the typed option covers every 512-bit convolution tile.
/// </remarks>
public static class CpuConvolutionOptions
{
    internal const string DeprecatedAvx512EnvironmentVariable = "AIDOTNET_DIRECT_CONV_AVX512";

    /// <summary>The typed setting and its deprecated variable (read once, warned once by name).</summary>
    internal static readonly LegacyEnvironmentOption<bool> UseAvx512ConvolutionOption = LegacyEnvironmentParse.DefaultOn(
        DeprecatedAvx512EnvironmentVariable, nameof(CpuConvolutionOptions) + "." + nameof(UseAvx512Convolution),
        readEveryTime: false);

    /// <summary>
    /// Whether the CPU convolutions run their 512-bit tiles: the direct convolution (forward, input gradient, weight
    /// gradient), the small-output convolution and the 3x3 depthwise convolution's sixteen-channel blocks. Default:
    /// <c>true</c>. The tiles run only where the hardware accelerates 512-bit vectors (.NET 9+ and
    /// <c>Vector512.IsHardwareAccelerated</c>, which on x64 means AVX-512F); elsewhere this setting changes nothing.
    /// Their results are bit-identical to the 256-bit tiles', so <c>false</c> is a speed setting only: it keeps an
    /// AVX-512 host on the AVX2 tiles. Reading it returns the setting in effect: the typed value once set, else the
    /// deprecated environment variable (which reaches the direct convolution only), else <c>true</c>.
    /// </summary>
    public static bool UseAvx512Convolution
    {
        get => UseAvx512ConvolutionOption.Value;
        set => UseAvx512ConvolutionOption.Set(value);
    }

    /// <summary>The typed setting alone (<c>true</c> until set): the convolutions the deprecated variable never reached
    /// (small-output, depthwise) follow this.</summary>
    internal static bool TypedUseAvx512Convolution => !UseAvx512ConvolutionOption.IsSet || UseAvx512ConvolutionOption.Value;

    /// <summary>
    /// The direct convolution's setting: <see cref="UseAvx512Convolution"/> once it has been set; before that, false when
    /// the deprecated environment variable is <c>0</c> (warned once), else true.
    /// </summary>
    internal static bool EffectiveUseAvx512DirectConvolution => UseAvx512ConvolutionOption.Value;

    /// <summary>Whether <see cref="UseAvx512Convolution"/> has been set (tests save and restore it).</summary>
    internal static bool? SetUseAvx512Convolution
    {
        get => UseAvx512ConvolutionOption.IsSet ? UseAvx512ConvolutionOption.Value : null;
        set
        {
            if (value is null) UseAvx512ConvolutionOption.Clear();
            else UseAvx512ConvolutionOption.Set(value.Value);
        }
    }

    /// <summary>Tests: forgets the environment variable's cached reading and the warning (a typed setting stays).</summary>
    internal static void ResetEnvironmentCacheForTests()
    {
        bool? set = SetUseAvx512Convolution;
        UseAvx512ConvolutionOption.ResetForTests();
        SetUseAvx512Convolution = set;
    }
}
