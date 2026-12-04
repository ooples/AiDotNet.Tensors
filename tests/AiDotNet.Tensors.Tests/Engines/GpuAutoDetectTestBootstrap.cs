using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// The library starts on the CPU engine unless the process opts in to GPU auto-detection
/// (<see cref="EngineOptions.AutoDetectGpu"/>). This suite opts in when it loads, so on a GPU lane every test that
/// reads <see cref="AiDotNetEngine.Current"/> keeps exercising the GPU engine, as it did while detection was the
/// default. The default itself is pinned by <see cref="DeferredGpuDetectionTests"/>, which turns the switch off.
/// </summary>
internal static class GpuAutoDetectTestBootstrap
{
#if NET6_0_OR_GREATER
    // The library's own startup check exists only on .NET 6+; the .NET Framework lanes never auto-detected.
    [ModuleInitializer]
    internal static void OptIn() => EngineOptions.AutoDetectGpu = true;
#endif
}
