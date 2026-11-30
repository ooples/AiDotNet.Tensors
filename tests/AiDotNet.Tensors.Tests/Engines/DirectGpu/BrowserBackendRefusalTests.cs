using System;
using System.Reflection;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// #1811: in a browser both places that create a synchronous backend for an engine refuse before attempting one, a
/// required backend included. <see cref="BrowserNoSynchronousWaitTests"/> leaves the native backends out of its scan on
/// this guarantee. The browser branch runs here under <see cref="BrowserPlatform.OverrideForTests"/>, and the CUDA
/// creation hooks count every attempt: CUDA is the first backend either path tries, and the one a required backend
/// names below.
/// </summary>
[Collection(GpuBackendSelectionGlobalStateCollection.Name)]
public class BrowserBackendRefusalTests
{
    private static readonly MethodInfo FactoryCreate = typeof(DirectGpuBackendFactory).GetMethod("CreateInternal",
        BindingFlags.NonPublic | BindingFlags.Static)!;

    private static readonly MethodInfo EngineCreate = typeof(DirectGpuEngine).GetMethod("TryCreateBackend",
        BindingFlags.NonPublic | BindingFlags.Static)!;

    [Theory]
    [InlineData(GpuBackendType.None)]
    [InlineData(GpuBackendType.Cuda)]
    public void In_a_browser_no_synchronous_backend_is_attempted(GpuBackendType required)
    {
        int attempts = 0;
        IDirectGpuBackend Count() => throw new InvalidOperationException($"backend creation attempted ({++attempts})");
        var previousRequired = GpuBackendOptions.RequiredBackend;
        DirectGpuEngine.CudaBackendFactoryForTests = Count;
        DirectGpuBackendFactory.CudaBackendFactoryForTests = _ => Count();
        GpuBackendOptions.RequiredBackend = required;
        try
        {
            using (BrowserPlatform.OverrideForTests(true))
            {
                if (required == GpuBackendType.None)
                {
                    Assert.Null(FactoryCreate.Invoke(null, new object?[] { GpuBackendPreference.Auto, 0, null }));
                }
                else
                {
                    var thrown = Assert.Throws<TargetInvocationException>(
                        () => FactoryCreate.Invoke(null, new object?[] { GpuBackendPreference.Auto, 0, null }));
                    var refused = Assert.IsType<InvalidOperationException>(thrown.InnerException);
                    Assert.Contains("browser", refused.Message);
                }

                var arguments = new object?[] { "cuda", null };
                Assert.Null(EngineCreate.Invoke(null, arguments));
                var reason = Assert.IsType<string>(arguments[1]);
                Assert.Contains("browser", reason);
            }
            Assert.Equal(0, attempts);

            // The same calls off the browser do reach the hook, so a zero above is the guard's doing.
            var outside = new object?[] { "cuda", null };
            Assert.Null(EngineCreate.Invoke(null, outside));
            Assert.True(attempts > 0, "the CUDA hook was not reached off the browser either");
        }
        finally
        {
            GpuBackendOptions.RequiredBackend = previousRequired;
            DirectGpuEngine.CudaBackendFactoryForTests = null;
            DirectGpuBackendFactory.CudaBackendFactoryForTests = null;
        }
    }
}
