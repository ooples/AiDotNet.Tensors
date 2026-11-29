// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Threading;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Process-wide settings of the CPU convolution kernels.
/// </summary>
/// <remarks>
/// The older <c>AIDOTNET_DIRECT_CONV_AVX512</c> environment variable (<c>0</c> turns the 512-bit direct-convolution
/// tiles off) is deprecated: it is read only while <see cref="UseAvx512DirectConvolution"/> has never been set, with a
/// warning, and a set <see cref="UseAvx512DirectConvolution"/> always wins over it.
/// </remarks>
public static class CpuConvolutionOptions
{
    internal const string DeprecatedAvx512EnvironmentVariable = "AIDOTNET_DIRECT_CONV_AVX512";

    // 0 unset, 1 set false, 2 set true.
    private static int s_useAvx512DirectConvolution;
    // The deprecated environment variable, read once: 0 unread, 1 unset (or anything but "0"), 2 "0".
    private static int s_environment;
    private static int s_warned;

    /// <summary>
    /// Whether the direct convolution (forward, input gradient and weight gradient) runs its 512-bit tiles. Default:
    /// <c>true</c>. The tiles run only where the hardware accelerates 512-bit vectors (.NET 9+ and
    /// <c>Vector512.IsHardwareAccelerated</c>, which on x64 means AVX-512F); elsewhere this setting changes nothing.
    /// Their results are bit-identical to the 256-bit tiles', so <c>false</c> is a speed setting only: it keeps an
    /// AVX-512 host on the AVX2 tiles.
    /// </summary>
    public static bool UseAvx512DirectConvolution
    {
        get => EffectiveUseAvx512DirectConvolution;
        set => Volatile.Write(ref s_useAvx512DirectConvolution, value ? 2 : 1);
    }

    /// <summary>
    /// The setting in effect: <see cref="UseAvx512DirectConvolution"/> once it has been set; before that, false when the
    /// deprecated environment variable is <c>0</c> (warned once), else true.
    /// </summary>
    internal static bool EffectiveUseAvx512DirectConvolution
    {
        get
        {
            int set = Volatile.Read(ref s_useAvx512DirectConvolution);
            if (set != 0) return set == 2;
            int state = Volatile.Read(ref s_environment);
            if (state == 0)
            {
                state = Environment.GetEnvironmentVariable(DeprecatedAvx512EnvironmentVariable) == "0" ? 2 : 1;
                Volatile.Write(ref s_environment, state);
            }
            if (state == 1) return true;
            if (Interlocked.Exchange(ref s_warned, 1) == 0)
                System.Diagnostics.Trace.TraceWarning(
                    $"{DeprecatedAvx512EnvironmentVariable} is deprecated and will be removed: set "
                    + $"{nameof(CpuConvolutionOptions)}.{nameof(UseAvx512DirectConvolution)} instead, which wins over it once set.");
            return false;
        }
    }

    /// <summary>Whether <see cref="UseAvx512DirectConvolution"/> has been set (tests save and restore it).</summary>
    internal static bool? SetUseAvx512DirectConvolution
    {
        get
        {
            int set = Volatile.Read(ref s_useAvx512DirectConvolution);
            return set == 0 ? null : set == 2;
        }
        set => Volatile.Write(ref s_useAvx512DirectConvolution, value is null ? 0 : value.Value ? 2 : 1);
    }

    /// <summary>Tests: forgets the environment variable's cached reading and the warning.</summary>
    internal static void ResetEnvironmentCacheForTests()
    {
        Volatile.Write(ref s_environment, 0);
        Volatile.Write(ref s_warned, 0);
    }
}
