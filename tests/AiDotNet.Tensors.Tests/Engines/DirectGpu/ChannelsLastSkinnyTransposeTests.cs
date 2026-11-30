using System;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// #1751: the channels-last conversions of a plane with a short side (a filter's 3x3 window against its channels, a 1- or
/// 3-channel image) run on one-thread-per-row kernels instead of 32x32 tiles that left most threads idle. They must give
/// the tiled kernels' bits exactly, both ways, for FP16 and BF16, and be the ones taken for such planes.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class ChannelsLastSkinnyTransposeTests
{
    // batch, channels, spatial: short channels, short spatial, both at the 16 boundary, one past it (tiled), odd counts.
    private static readonly int[][] Shapes =
    {
        new[] { 2, 3, 1025 }, new[] { 1, 512, 9 }, new[] { 3, 16, 16 }, new[] { 2, 17, 9 }, new[] { 2, 1, 7 },
        new[] { 1, 40, 17 },
    };

    [SkippableFact]
    public void Short_side_conversions_match_the_tiled_kernels_bit_for_bit()
    {
        Skip.IfNot(CudaBackend.IsCudaAvailable, "CUDA is not available.");
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "The CUDA backend did not initialize.");
        var layout = (IChannelsLastMixedConvBackend)backend;
        Skip.IfNot(layout.SupportsChannelsLastMixedConv(GpuMixedPrecisionDataType.Half),
            "Needs CUDA with cuDNN tensor-core Float16 convolution (the channels-last conversions).");
        bool prior = CudaBackend.s_skinnyTransposes;
        try
        {
            foreach (var type in new[] { GpuMixedPrecisionDataType.Half, GpuMixedPrecisionDataType.BFloat16 })
            {
                if (!layout.SupportsChannelsLastMixedConv(type)) continue;
                foreach (var s in Shapes)
                {
                    int batch = s[0], channels = s[1], spatial = s[2];
                    int count = batch * channels * spatial, packed = (count + 1) / 2;
                    var rng = new Random(count);
                    var values = new float[count];
                    for (int i = 0; i < count; i++) values[i] = (float)(rng.NextDouble() * 8 - 4);
                    using var source = backend.AllocateBuffer(values);
                    bool skinny = Math.Min(channels, spatial) <= 16;

                    int[] Narrow(bool useSkinny)
                    {
                        CudaBackend.s_skinnyTransposes = useSkinny;
                        using var narrowed = backend.AllocateBuffer(new float[packed]);
                        long before = CudaBackend.SkinnyTransposeLaunches;
                        layout.NarrowToChannelsLast(source, narrowed, batch, channels, spatial, type);
                        backend.Synchronize();
                        Assert.Equal(useSkinny && skinny ? 1 : 0, CudaBackend.SkinnyTransposeLaunches - before);
                        return Bits(backend.DownloadBuffer(narrowed), packed);
                    }

                    var tiledNarrow = Narrow(false);
                    Assert.Equal(tiledNarrow, Narrow(true));

                    // Widen the channels-last data back, both ways.
                    CudaBackend.s_skinnyTransposes = false;
                    using var channelsLast = backend.AllocateBuffer(new float[packed]);
                    layout.NarrowToChannelsLast(source, channelsLast, batch, channels, spatial, type);
                    int[] Widen(bool useSkinny)
                    {
                        CudaBackend.s_skinnyTransposes = useSkinny;
                        using var widened = backend.AllocateBuffer(new float[count]);
                        layout.WidenFromChannelsLast(channelsLast, widened, batch, channels, spatial, type);
                        backend.Synchronize();
                        return Bits(backend.DownloadBuffer(widened), count);
                    }

                    Assert.Equal(Widen(false), Widen(true));
                }
            }
        }
        finally { CudaBackend.s_skinnyTransposes = prior; }
    }

    private static int[] Bits(float[] data, int count)
    {
        var bits = new int[count];
        for (int i = 0; i < count; i++) bits[i] = BitConverter.ToInt32(BitConverter.GetBytes(data[i]), 0);
        return bits;
    }
}
