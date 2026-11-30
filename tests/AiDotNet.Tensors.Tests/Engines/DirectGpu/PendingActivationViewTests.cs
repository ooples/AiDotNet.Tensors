#nullable enable
#if NETCOREAPP
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// A view into an array whose current values live on the device (a host download is pending, as for a compiled GPU
/// plan's activations and gradients) must read those values. The parameter-view resolver uploaded or sliced the stale
/// host copy when the array had no persistent device buffer of its own, so compiled GPU training read zeros or stale
/// values through such views (wrong first-step gradients in the staleness probes, the autocast dense stack and the
/// weight-tied loop).
/// </summary>
public class PendingActivationViewTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ViewsOfAnArrayWithAPendingDownload_ReadTheDownloadedValues(bool viewsAreFreeAtAnyOffset)
    {
        var (engine, _, _) = TestBufferViewsMockBackend.CreateEngine(viewsAreFreeAtAnyOffset);
        using (engine)
        {
            const int Rows = 4, Cols = 8;
            var current = new float[Rows * Cols];
            for (int i = 0; i < current.Length; i++) current[i] = (i % 7) - 3f + 0.5f;
            // The host copy is stale (zeros, as for a freshly rented array); the pending download brings the
            // current values, as the device-to-host copy of a device-resident buffer would.
            var y = new Tensor<float>(new[] { Rows, Cols });
            var host = Assert.IsType<float[]>(y.GetBackingArrayForCacheLookupUnsafe());
            AiDotNet.Tensors.Helpers.HostSync.Register(host, array => current.CopyTo((float[])array, 0));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(host));

            var prefix = y.Slice(0, 0, 2);    // rows 0-1: offset 0, shorter than the array
            var offset = y.Slice(0, 1, 3);    // rows 1-2: nonzero offset
            var prefixTwice = engine.TensorAdd(prefix, prefix).ToArray();
            var offsetTwice = engine.TensorAdd(offset, offset).ToArray();

            for (int i = 0; i < prefixTwice.Length; i++)
                Assert.Equal(2f * current[i], prefixTwice[i]);
            for (int i = 0; i < offsetTwice.Length; i++)
                Assert.Equal(2f * current[Cols + i], offsetTwice[i]);
        }
    }
}
#endif
