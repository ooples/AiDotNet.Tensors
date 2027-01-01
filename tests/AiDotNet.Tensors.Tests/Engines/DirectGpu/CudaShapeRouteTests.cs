using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// CUDA operations that pick a kernel by shape. Each test runs shapes on both sides of a switch-over, so every route is
/// compared with the same plain reference.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class CudaShapeRouteTests
{
    private static (DirectGpuTensorEngine Gpu, CudaBackend Cuda) Cuda()
    {
        DirectGpuTensorEngine? gpu = null;
        try { gpu = new DirectGpuTensorEngine(); } catch (Exception ex) when (ex is PlatformNotSupportedException or DllNotFoundException) { }
        if (gpu is null || !gpu.IsGpuAvailable || gpu.GetBackend() is not CudaBackend cuda)
        {
            gpu?.Dispose();
            Skip.If(true, "CUDA backend did not resolve.");
            throw new InvalidOperationException("Unreachable after Skip.If.");
        }
        return (gpu, cuda);
    }

    private static float[] Values(int count, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => (float)(rng.NextDouble() * 4 - 2)).ToArray();
    }

    private static void Close(double expected, float actual, double tolerance, string where)
        => Assert.True(Math.Abs(expected - actual) <= tolerance * Math.Max(1, Math.Abs(expected)),
            $"{where}: expected {expected}, got {actual}");

    /// <summary>The radix route fills unsorted results in scheduling order, so deterministic calls must not take it.</summary>
    [SkippableFact]
    public void UnsortedTopK_KeepsOneOrder_WhenDeterministic()
    {
        var (gpu, cuda) = Cuda();
        bool before = AiDotNetEngine.DeterministicMode;
        using (gpu)
        {
            try
            {
                AiDotNetEngine.SetDeterministicMode(true);
                const int rows = 4, width = 4096, k = 64;
                float[] data = Values(rows * width, 11);
                using var input = cuda.AllocateBuffer(data);
                float[]? first = null;
                for (int run = 0; run < 5; run++)
                {
                    using var values = cuda.AllocateBuffer(rows * k);
                    using var indices = cuda.AllocateBuffer(rows * k);
                    cuda.TopK(input, values, indices, rows, width, k, sorted: false);
                    float[] got = cuda.DownloadBuffer(values);
                    for (int r = 0; r < rows; r++)
                        Assert.Equal(data.Skip(r * width).Take(width).OrderByDescending(v => v).Take(k),
                            got.Skip(r * k).Take(k).OrderByDescending(v => v));
                    first ??= got;
                    Assert.Equal(first, got);
                }
            }
            finally { AiDotNetEngine.SetDeterministicMode(before); }
        }
    }

    /// <summary>The tiled route needs one grid step per eight rows, and a grid side stops at 65,535.</summary>
    [SkippableTheory]
    [InlineData(6, 5)]
    [InlineData(524_275, 1)]
    public void Pad2D_MatchesTheReference(int inH, int inW)
    {
        var (gpu, cuda) = Cuda();
        using (gpu)
        {
            const int top = 2, left = 0;
            int outH = inH + 6, outW = inW + (inW == 1 ? 0 : 3);
            float[] data = Values(inH * inW, 5);
            var expected = Enumerable.Repeat(7f, outH * outW).ToArray();
            for (int y = 0; y < inH; y++) Array.Copy(data, y * inW, expected, (y + top) * outW + left, inW);
            using var input = cuda.AllocateBuffer(data);
            using var output = cuda.AllocateBuffer(outH * outW);
            cuda.Pad2D(input, output, 1, 1, inH, inW, outH, outW, top, left, 7f);
            Assert.Equal(expected, cuda.DownloadBuffer(output));
        }
    }

    [SkippableTheory]
    [InlineData(1, 40)]
    [InlineData(3, 2_500)]
    [InlineData(20, 2_500)]
    [InlineData(20, 7)]
    [InlineData(1, 70_000)]
    public void CumSumAxis_MatchesTheReference(int rows, int width)
    {
        var (gpu, cuda) = Cuda();
        using (gpu)
        {
            float[] data = Values(rows * width, rows + width);
            using var input = cuda.AllocateBuffer(data);
            using var output = cuda.AllocateBuffer(rows * width);
            cuda.CumSumAxis(input, output, rows, width);
            float[] got = cuda.DownloadBuffer(output);
            for (int r = 0; r < rows; r++)
            {
                double sum = 0;
                for (int i = 0; i < width; i++) Close(sum += data[r * width + i], got[r * width + i], 1e-3, $"row {r} item {i}");
            }
        }
    }

    /// <summary>A NaN anywhere in a row makes that row NaN, also when ordinary values follow it.</summary>
    [SkippableTheory]
    [InlineData(4, 20)]
    [InlineData(40, 300)]
    [InlineData(4, 70_000)]
    public void LogSumExpAxis_MatchesTheReference_AndKeepsNaN(int rows, int width)
    {
        var (gpu, cuda) = Cuda();
        using (gpu)
        {
            float[] data = Values(rows * width, width);
            data[width] = float.NaN;
            using var input = cuda.AllocateBuffer(data);
            using var output = cuda.AllocateBuffer(rows);
            cuda.LogSumExpAxis(input, output, rows, width);
            float[] got = cuda.DownloadBuffer(output);
            Assert.True(float.IsNaN(got[1]), $"row 1 has a NaN but gave {got[1]}");
            for (int r = 0; r < rows; r++)
                if (r != 1) Close(Math.Log(data.Skip(r * width).Take(width).Sum(v => Math.Exp(v))), got[r], 1e-4, $"row {r}");
        }
    }

    [SkippableTheory]
    [InlineData(3, 32)]
    [InlineData(100, 768)]
    [InlineData(3, 2_048)]
    [InlineData(3, 2_050)]
    public void RmsNorm_MatchesTheReference(int rows, int width)
    {
        var (gpu, cuda) = Cuda();
        using (gpu)
        {
            float[] data = Values(rows * width, 3), scale = Values(width, 4);
            using var input = cuda.AllocateBuffer(data);
            using var gamma = cuda.AllocateBuffer(scale);
            using var output = cuda.AllocateBuffer(rows * width);
            using var rms = cuda.AllocateBuffer(rows);
            cuda.RmsNorm(input, output, gamma, rms, rows, width, 1e-5f);
            float[] got = cuda.DownloadBuffer(output);
            for (int r = 0; r < rows; r++)
            {
                double root = Math.Sqrt(data.Skip(r * width).Take(width).Sum(v => (double)v * v) / width + 1e-5);
                for (int i = 0; i < width; i++) Close(data[r * width + i] / root * scale[i], got[r * width + i], 1e-4, $"row {r} item {i}");
            }
        }
    }

    /// <summary>A row without a positive target has no loss, and a NaN target makes its row NaN on every route.</summary>
    [SkippableTheory]
    [InlineData(20, 768)]
    [InlineData(20, 1_000)]
    [InlineData(5, 50)]
    [InlineData(5, 2_048)]
    public void CrossEntropyLoss_MatchesTheReference_AndKeepsNaN(int rows, int width)
    {
        var (gpu, cuda) = Cuda();
        using (gpu)
        {
            float[] logits = Values(rows * width, 6), targets = new float[rows * width];
            for (int r = 0; r < rows; r++) targets[r * width + (r * 7) % width] = 1f;
            Array.Clear(targets, width, width);
            targets[2 * width + 3] = float.NaN;
            using var input = cuda.AllocateBuffer(logits);
            using var target = cuda.AllocateBuffer(targets);
            using var output = cuda.AllocateBuffer(rows);
            cuda.CrossEntropyLoss(input, target, output, rows, width);
            float[] got = cuda.DownloadBuffer(output);
            Assert.Equal(0f, got[1]);
            Assert.True(float.IsNaN(got[2]), $"row 2 has a NaN target but gave {got[2]}");
            for (int r = 3; r < rows; r++)
            {
                double logSum = Math.Log(logits.Skip(r * width).Take(width).Sum(v => Math.Exp(v)));
                Close(logSum - logits[r * width + (r * 7) % width], got[r], 1e-4, $"row {r}");
            }
        }
    }

    [SkippableTheory]
    [InlineData(64, 64)]
    [InlineData(100, 37)]
    [InlineData(37, 300)]
    public void Transpose_MatchesTheReference(int rows, int cols)
    {
        var (gpu, cuda) = Cuda();
        using (gpu)
        {
            float[] data = Values(rows * cols, 8);
            using var input = cuda.AllocateBuffer(data);
            using var output = cuda.AllocateBuffer(rows * cols);
            cuda.Transpose(input, output, rows, cols);
            float[] got = cuda.DownloadBuffer(output);
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < cols; c++) Assert.Equal(data[r * cols + c], got[c * rows + r]);
        }
    }

    [SkippableTheory]
    [InlineData(5, 8, 12)]
    [InlineData(5, 7, 12)]
    public void ConcatAxis_MatchesTheReference(int rows, int aWidth, int bWidth)
    {
        var (gpu, cuda) = Cuda();
        using (gpu)
        {
            float[] a = Values(rows * aWidth, 1), b = Values(rows * bWidth, 2);
            using var aBuffer = cuda.AllocateBuffer(a);
            using var bBuffer = cuda.AllocateBuffer(b);
            using var output = cuda.AllocateBuffer(rows * (aWidth + bWidth));
            cuda.ConcatAxis(aBuffer, bBuffer, output, rows, aWidth, bWidth);
            Assert.Equal(Enumerable.Range(0, rows).SelectMany(r => a.Skip(r * aWidth).Take(aWidth).Concat(b.Skip(r * bWidth).Take(bWidth))),
                cuda.DownloadBuffer(output));
        }
    }
}
