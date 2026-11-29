// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Tensors.Tests.Parity;

/// <summary>
/// The parity workflow's ISA A/B (parity.yml, isa_ab) times the networks once with every 512-bit convolution tile switched
/// to its AVX2 counterpart. The library takes that switch only as the typed
/// <see cref="CpuConvolutionOptions.UseAvx512Convolution"/> (its environment variable is deprecated), so a test host started
/// with <c>AIDOTNET_TEST_CPU_CONV_AVX512=0</c> sets the option before any test runs. A test-host switch, not library
/// configuration.
/// </summary>
internal static class ParityCpuConvolutionSwitch
{
    internal const string Variable = "AIDOTNET_TEST_CPU_CONV_AVX512";

    [ModuleInitializer]
    internal static void Apply()
    {
        if (Environment.GetEnvironmentVariable(Variable) == "0") CpuConvolutionOptions.UseAvx512Convolution = false;
    }
}
