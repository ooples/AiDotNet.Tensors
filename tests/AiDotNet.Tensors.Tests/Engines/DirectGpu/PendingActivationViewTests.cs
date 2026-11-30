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
    private const int Rows = 4, Cols = 8;

    [Theory]
    [InlineData(true, 0, 2)]    // rows 0-1: offset 0, shorter than the array
    [InlineData(false, 0, 2)]
    [InlineData(true, 1, 3)]    // rows 1-2: nonzero offset
    [InlineData(false, 1, 3)]
    public void AViewOfAnArrayWithAPendingDownload_ReadsTheDownloadedValues(bool viewsAreFreeAtAnyOffset, int startRow, int endRow)
    {
        var (engine, _, _) = TestBufferViewsMockBackend.CreateEngine(viewsAreFreeAtAnyOffset);
        using (engine)
        {
            var current = new float[Rows * Cols];
            for (int i = 0; i < current.Length; i++) current[i] = (i % 7) - 3f + 0.5f;
            // The host copy is stale (zeros, as for a freshly rented array); the pending download brings the
            // current values, as the device-to-host copy of a device-resident buffer would.
            var y = new Tensor<float>(new[] { Rows, Cols });
            var host = Assert.IsType<float[]>(y.GetBackingArrayForCacheLookupUnsafe());
            AiDotNet.Tensors.Helpers.HostSync.Register(host, array => current.CopyTo((float[])array, 0));

            var view = y.Slice(0, startRow, endRow);
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(host));
            var twice = engine.TensorAdd(view, view).ToArray();

            Assert.Equal((endRow - startRow) * Cols, twice.Length);
            for (int i = 0; i < twice.Length; i++)
                Assert.Equal(2f * current[startRow * Cols + i], twice[i]);
        }
    }
}
#endif
