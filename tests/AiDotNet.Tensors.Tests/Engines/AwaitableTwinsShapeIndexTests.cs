// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// #1811: the async twins of the shape, scan and index operations (cumulative scans, flip, roll, triu/tril,
/// diag_embed, take, take_along_dim, index_fill/index_copy, cdist, cosine similarity, layer norm, pad, AÂ·Báµ€, strided
/// gather/scatter, FFT) on the host-array backend: each runs its backend kernel and gives the CPU's answer, and every
/// case the kernel does not cover goes to the CPU.
/// </summary>
public sealed class AwaitableTwinsShapeIndexTests
{
    internal static Tensor<float> Signed(int seed, params int[] shape)
    {
        int n = shape.Aggregate(1, (x, y) => x * y);
        return new Tensor<float>(Enumerable.Range(0, n).Select(i => 2f * MathF.Sin(seed + 0.61f * i)).ToArray(), shape);
    }

    internal static Tensor<int> Indices(int[] values, params int[] shape) => new(values, shape);

    internal static void AssertClose(Tensor<float> expected, Tensor<float> actual, float relative, string name)
    {
        Assert.True(expected.Shape.ToArray().SequenceEqual(actual.Shape.ToArray()),
            $"{name}: shape [{string.Join(",", expected.Shape.ToArray())}] expected, [{string.Join(",", actual.Shape.ToArray())}] given");
        var e = expected.ToArray();
        var a = actual.ToArray();
        Assert.Equal(e.Length, a.Length);
        for (int i = 0; i < e.Length; i++)
            Assert.True(e[i].Equals(a[i]) || MathF.Abs(e[i] - a[i]) <= relative * MathF.Max(1f, MathF.Abs(e[i])),
                $"{name} element {i}: expected {e[i]:R}, got {a[i]:R}");
    }

    // A radix-2 FFT of n points accumulates log2(n) butterfly roundings and its twiddles' error (WGSL sin/cos are not
    // correctly rounded) on every output; each is a sum of n inputs, so the error is bounded relative to the row's
    // magnitude Î£|x|, not the output element's.
    internal static void AssertFft(Tensor<float> expected, Tensor<float> actual, string name)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var e = expected.ToArray();
        var a = actual.ToArray();
        int n = expected.Shape[expected.Rank - 1];
        for (int row = 0; row < e.Length / n; row++)
        {
            float scale = 0f;
            for (int k = 0; k < n; k++) scale = MathF.Max(scale, MathF.Abs(e[row * n + k]));
            for (int k = 0; k < n; k++)
            {
                int i = row * n + k;
                Assert.True(MathF.Abs(e[i] - a[i]) <= 1e-5f * MathF.Max(1f, scale) * MathF.Log2(n),
                    $"{name} element {i}: expected {e[i]:R}, got {a[i]:R}");
            }
        }
    }

    // Every twin whose device route is one kernel launch, with the CPU's synchronous answer.
    internal static (string Name, Func<IAsyncEngine, Task<Tensor<float>>> Run, Tensor<float> Expected)[] SingleKernelCases(
        int[] scanShape, int[] matrixShape, int takeCount)
    {
        var cpu = new CpuEngine();
        var x = Signed(1, scanShape);
        var positive = new Tensor<float>(x.ToArray().Select(v => 0.5f + 0.25f * MathF.Abs(v)).ToArray(), scanShape);
        var m = Signed(2, matrixShape);
        int rows = matrixShape[matrixShape.Length - 2], cols = matrixShape[matrixShape.Length - 1];
        var flat = Enumerable.Range(0, takeCount).Select(i => (i * 7919 + 3) % x.Length).ToArray();
        var take = Indices(flat, takeCount);
        // take_along_dim over axis 1 of the scan tensor, with a longer index axis than the source's.
        var alongShape = (int[])scanShape.Clone();
        alongShape[1] = scanShape[1] + 3;
        int alongCount = alongShape.Aggregate(1, (p, q) => p * q);
        var along = Indices(Enumerable.Range(0, alongCount).Select(i => (i * 31 + 5) % scanShape[1]).ToArray(), alongShape);
        var fillIndices = Indices(new[] { 0, scanShape[1] - 1, 1, 0 }, 4);
        var copyIndices = Indices(new[] { scanShape[1] - 1, 0, 2 }, 3);
        var copyShape = (int[])scanShape.Clone();
        copyShape[1] = 3;
        var copySource = Signed(9, copyShape);
        var diagonal = Signed(3, 4, rows);
        var x1 = Signed(4, rows, cols);
        var x2 = Signed(5, rows + 3, cols);
        var vector = Signed(6, cols);
        var vector2 = Signed(7, cols);
        var image = Signed(8, 2, 3, rows, cols);
        // A first row whose norm is below eps (1e-8): each norm is clamped on its own, as torch and the CPU do.
        var tiny = new Tensor<float>(Signed(13, rows, cols).ToArray().Select((v, i) => i < cols ? 1e-9f * v : v).ToArray(),
            new[] { rows, cols });
        var re = Signed(10, 3, 64);
        var im = Signed(11, 3, 64);
        cpu.FFT(re, im, out var fftRe, out var fftIm);
        cpu.IFFT(re, im, out var ifftRe, out var ifftIm);

        return new (string, Func<IAsyncEngine, Task<Tensor<float>>>, Tensor<float>)[]
        {
            ("cumsum", e => e.TensorCumSumAsync(x, 1).AsTask(), cpu.TensorCumSum(x, 1)),
            ("cumsum last", e => e.TensorCumSumAsync(x, -1).AsTask(), cpu.TensorCumSum(x, -1)),
            ("cumprod", e => e.TensorCumProdAsync(positive, 1).AsTask(), cpu.TensorCumProd(positive, 1)),
            ("cummax", e => e.TensorCumMaxAsync(x, 0).AsTask(), cpu.TensorCumMax(x, 0)),
            ("cummin", e => e.TensorCumMinAsync(x, 2).AsTask(), cpu.TensorCumMin(x, 2)),
            ("logcumsumexp", e => e.TensorLogCumSumExpAsync(x, 1).AsTask(), cpu.TensorLogCumSumExp(x, 1)),
            ("flip", e => e.TensorFlipAsync(x, new[] { 1 }).AsTask(), cpu.TensorFlip(x, new[] { 1 })),
            ("roll", e => e.TensorRollAsync(x, new[] { -5 }, new[] { 1 }).AsTask(), cpu.TensorRoll(x, new[] { -5 }, new[] { 1 })),
            ("triu", e => e.TensorTriuAsync(m, 1).AsTask(), cpu.TensorTriu(m, 1)),
            ("tril", e => e.TensorTrilAsync(m, -2).AsTask(), cpu.TensorTril(m, -2)),
            ("diag_embed", e => e.TensorDiagEmbedAsync(diagonal, 2).AsTask(), cpu.TensorDiagEmbed(diagonal, 2)),
            ("diag_embed below", e => e.TensorDiagEmbedAsync(diagonal, -1).AsTask(), cpu.TensorDiagEmbed(diagonal, -1)),
            ("take", e => e.TensorTakeAsync(x, take).AsTask(), cpu.TensorTake(x, take)),
            ("take_along_dim", e => e.TensorTakeAlongDimAsync(x, along, 1).AsTask(), cpu.TensorTakeAlongDim(x, along, 1)),
            ("index_fill", e => e.TensorIndexFillAsync(x, 1, fillIndices, -7.5f).AsTask(), cpu.TensorIndexFill(x, 1, fillIndices, -7.5f)),
            ("index_copy", e => e.TensorIndexCopyAsync(x, 1, copyIndices, copySource).AsTask(),
                cpu.TensorIndexCopy(x, 1, copyIndices, copySource)),
            ("cdist", e => e.TensorCDistAsync(x1, x2).AsTask(), cpu.TensorCDist(x1, x2)),
            ("cosine", e => e.TensorCosineSimilarityAsync(x1, Signed(12, rows, cols)).AsTask(),
                cpu.TensorCosineSimilarity(x1, Signed(12, rows, cols))),
            ("cosine small norm", e => e.TensorCosineSimilarityAsync(tiny, x1).AsTask(), cpu.TensorCosineSimilarity(tiny, x1)),
            ("cosine vector", e => e.TensorCosineSimilarityAsync(vector, vector2, 0).AsTask(), cpu.TensorCosineSimilarity(vector, vector2, 0)),
            ("pad", e => e.PadAsync(image, 1, 2, 0, 3, -1.25f).AsTask(), cpu.Pad(image, 1, 2, 0, 3, -1.25f)),
            ("padNd constant", e => e.PadNdAsync(image, new[] { 2, 1, 0, 3, 1, 0 }, PadMode.Constant, 0.5f).AsTask(),
                cpu.PadNd(image, new[] { 2, 1, 0, 3, 1, 0 }, PadMode.Constant, 0.5f)),
            ("padNd reflect", e => e.PadNdAsync(image, new[] { 2, 1, 1, 2 }, PadMode.Reflect).AsTask(),
                cpu.PadNd(image, new[] { 2, 1, 1, 2 }, PadMode.Reflect)),
            ("padNd replicate", e => e.PadNdAsync(image, new[] { 3, 0, 0, 2, 1, 1 }, PadMode.Replicate).AsTask(),
                cpu.PadNd(image, new[] { 3, 0, 0, 2, 1, 1 }, PadMode.Replicate)),
            ("padNd circular", e => e.PadNdAsync(image, new[] { 1, 2, 2, 1 }, PadMode.Circular).AsTask(),
                cpu.PadNd(image, new[] { 1, 2, 2, 1 }, PadMode.Circular)),
            ("matmul transposed", e => e.TensorMatMulTransposedAsync(x1, x2).AsTask(), cpu.TensorMatMulTransposed(x1, x2)),
            ("fft real", async e => (await e.FFTAsync(re, im)).Real, fftRe),
            ("fft imaginary", async e => (await e.FFTAsync(re, im)).Imaginary, fftIm),
            ("ifft real", async e => (await e.IFFTAsync(re, im)).Real, ifftRe),
            ("ifft imaginary", async e => (await e.IFFTAsync(re, im)).Imaginary, ifftIm),
        };
    }

    [Fact]
    public async Task Every_twin_runs_its_kernel_once_and_matches_the_cpu()
    {
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        foreach (var (name, run, expected) in SingleKernelCases(new[] { 3, 6, 4 }, new[] { 2, 5, 7 }, 20))
        {
            int before = backend.Kernels;
            var actual = await run(engine);
            Assert.True(backend.Kernels == before + 1, $"{name} ran {backend.Kernels - before} kernels");
            // The FFT's host reference is a direct DFT in double; everything else computes what the CPU computes.
            if (name.StartsWith("fft", StringComparison.Ordinal) || name.StartsWith("ifft", StringComparison.Ordinal))
                AssertFft(expected, actual, name);
            else
                AssertClose(expected, actual, 2e-6f, name);
        }
        Assert.Equal(0, backend.LiveBuffers);
    }

    [Fact]
    public async Task Several_axes_chain_the_single_axis_kernel()
    {
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        var cpu = new CpuEngine();
        var x = Signed(1, 3, 4, 5);

        // Axis 2 named twice flips once; three distinct axes run three kernels.
        AssertClose(cpu.TensorFlip(x, new[] { 0, 2, 1, 2 }), await engine.TensorFlipAsync(x, new[] { 0, 2, 1, 2 }), 0f, "flip");
        Assert.Equal(3, backend.Kernels);
        // The shifts of an axis add up (2 + 3 = 5 = no shift on axis 2); axes 0 and 1 roll.
        AssertClose(cpu.TensorRoll(x, new[] { 1, 2, 3, -6 }, new[] { 0, 2, 2, 1 }),
            await engine.TensorRollAsync(x, new[] { 1, 2, 3, -6 }, new[] { 0, 2, 2, 1 }), 0f, "roll");
        Assert.Equal(5, backend.Kernels);
        Assert.Equal(0, backend.LiveBuffers);
    }

    [Fact]
    public async Task Layer_norm_returns_the_output_and_the_row_statistics_from_the_device()
    {
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        var cpu = new CpuEngine();
        var x = Signed(1, 2, 3, 10);
        var gamma = Signed(2, 10);
        var beta = Signed(3, 10);
        var expected = cpu.LayerNorm(x, gamma, beta, 1e-5, out var mean, out var variance);

        var (output, deviceMean, deviceVariance) = await engine.LayerNormAsync(x, gamma, beta, 1e-5);

        AssertClose(expected, output, 1e-5f, "output");
        AssertClose(mean, deviceMean, 1e-6f, "mean");
        AssertClose(variance, deviceVariance, 1e-6f, "variance");
        // The kernel, a row sum for the mean, the centring product, the squares and a row sum for the variance.
        Assert.Equal(1, backend.LayerNormLaunches);
        Assert.Equal(5, backend.Kernels);
        Assert.Equal(0, backend.LiveBuffers);

        // Normalized over two axes, with no leading axis: one row, statistics of shape [1].
        var single = Signed(4, 3, 10);
        var gamma2 = Signed(5, 3, 10);
        var beta2 = Signed(6, 3, 10);
        var expected2 = cpu.LayerNorm(single, gamma2, beta2, 1e-3, out var mean2, out var variance2);
        int beforeLayerNorm = backend.LayerNormLaunches;
        var actual2 = await engine.LayerNormAsync(single, gamma2, beta2, 1e-3);
        Assert.Equal(beforeLayerNorm + 1, backend.LayerNormLaunches);
        Assert.Equal(0, backend.LiveBuffers);
        AssertClose(expected2, actual2.Output, 1e-5f, "output 2");
        AssertClose(mean2, actual2.Mean, 1e-6f, "mean 2");
        AssertClose(variance2, actual2.Variance, 1e-6f, "variance 2");
    }

    [Fact]
    public async Task Strided_gather_and_scatter_run_their_kernels()
    {
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        var cpu = new CpuEngine();
        var source = new Vector<float>(Enumerable.Range(0, 23).Select(i => 0.5f * i - 3f));

        Assert.Equal(cpu.StridedGather(source, 2, 3).ToArray(), (await engine.StridedGatherAsync(source, 2, 3)).ToArray());
        Assert.Equal(cpu.StridedGather(source, 1, 4, 5).ToArray(), (await engine.StridedGatherAsync(source, 1, 4, 5)).ToArray());
        Assert.Equal(2, backend.Kernels);

        var expected = new Vector<float>(Enumerable.Range(0, 20).Select(i => -1f * i));
        var actual = new Vector<float>(Enumerable.Range(0, 20).Select(i => -1f * i));
        var values = new Vector<float>(new[] { 9f, 8f, 7f, 6f });
        cpu.StridedScatter(expected, values, 3, 5);
        await engine.StridedScatterAsync(actual, values, 3, 5);
        Assert.Equal(expected.ToArray(), actual.ToArray());
        Assert.Equal(3, backend.Kernels);
        Assert.Equal(0, backend.LiveBuffers);
    }

    [Fact]
    public async Task What_the_kernels_do_not_cover_is_computed_on_the_cpu()
    {
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        var cpu = new CpuEngine();
        var x = Signed(1, 3, 4, 5);

        // Doubles (the backend has no Float64 here).
        var d = new Tensor<double>(Enumerable.Range(0, 12).Select(i => Math.Sin(i)).ToArray(), new[] { 3, 4 });
        Assert.Equal(cpu.TensorCumSum(d, 1).ToArray(), (await engine.TensorCumSumAsync(d, 1)).ToArray());
        Assert.Equal(cpu.TensorTriu(d).ToArray(), (await engine.TensorTriuAsync(d)).ToArray());
        // Repeated index_copy targets: the CPU's last copy wins, where the kernel's writes would race.
        var repeated = Indices(new[] { 1, 3, 1 }, 3);
        var source = Signed(2, 3, 3, 5);
        AssertClose(cpu.TensorIndexCopy(x, 1, repeated, source), await engine.TensorIndexCopyAsync(x, 1, repeated, source), 0f, "copy");
        // A similarity along another axis, a p-norm other than 2, batched cdist, a non-power-of-two FFT, rank-5 padding.
        AssertClose(cpu.TensorCosineSimilarity(x, x, 1), await engine.TensorCosineSimilarityAsync(x, x, 1), 0f, "cosine");
        var a = Signed(3, 4, 5);
        AssertClose(cpu.TensorCDist(a, a, 1.0), await engine.TensorCDistAsync(a, a, 1.0), 0f, "cdist p1");
        AssertClose(cpu.TensorCDist(x, x), await engine.TensorCDistAsync(x, x), 0f, "cdist batched");
        var six = Signed(4, 2, 6);
        cpu.FFT(six, six, out var re, out var im);
        var fft = await engine.FFTAsync(six, six);
        AssertClose(re, fft.Real, 0f, "fft re");
        AssertClose(im, fft.Imaginary, 0f, "fft im");
        var rank5 = Signed(5, 1, 2, 1, 2, 3);
        AssertClose(cpu.PadNd(rank5, new[] { 1, 1 }, PadMode.Constant, 0f),
            await engine.PadNdAsync(rank5, new[] { 1, 1 }, PadMode.Constant, 0f), 0f, "pad rank 5");
        // No net shift, no axis to flip: copies.
        AssertClose(cpu.TensorRoll(x, new[] { 5 }, new[] { 2 }), await engine.TensorRollAsync(x, new[] { 5 }, new[] { 2 }), 0f, "roll");
        AssertClose(cpu.TensorFlip(x, Array.Empty<int>()), await engine.TensorFlipAsync(x, Array.Empty<int>()), 0f, "flip");
        Assert.Equal(0, backend.Kernels);
        Assert.Equal(0, backend.Allocations);

        // What the CPU rejects reaches the caller as the CPU's exception, without a kernel.
        await Assert.ThrowsAsync<IndexOutOfRangeException>(() => engine.TensorTakeAsync(x, Indices(new[] { 0, 60 }, 2)).AsTask());
        await Assert.ThrowsAsync<IndexOutOfRangeException>(
            () => engine.TensorIndexFillAsync(x, 2, Indices(new[] { -1 }, 1), 1f).AsTask());
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => engine.TensorFlipAsync(x, new[] { 3 }).AsTask());
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => engine.StridedGatherAsync(new Vector<float>(4), 0, 0).AsTask());
        Assert.Equal(0, backend.Kernels);
    }

    [Fact]
    public async Task A_device_without_the_capability_hands_every_twin_to_the_cpu()
    {
        var backend = new HostAwaitableBackend { Unsupported = true };
        using var engine = new AwaitableGpuTensorEngine(backend);
        foreach (var (name, run, expected) in SingleKernelCases(new[] { 2, 5, 3 }, new[] { 4, 6 }, 7))
            AssertClose(expected, await run(engine), 0f, name);
        var cpu = new CpuEngine();
        var x = Signed(1, 2, 8);
        var g = Signed(2, 8);
        var expectedNorm = cpu.LayerNorm(x, g, g, 1e-5, out var mean, out _);
        var norm = await engine.LayerNormAsync(x, g, g, 1e-5);
        AssertClose(expectedNorm, norm.Output, 0f, "layer norm");
        AssertClose(mean, norm.Mean, 0f, "mean");
        Assert.Equal(0, backend.LiveBuffers);
    }

    [Fact]
    public async Task Under_a_gradient_tape_the_cpu_records_the_twin()
    {
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        var cpu = new CpuEngine();
        var x = Signed(1, 4);
        float[] gradient;
        using (var tape = new GradientTape<float>())
        {
            var scan = await engine.TensorCumSumAsync(x, 0);
            gradient = tape.ComputeGradients(cpu.ReduceSum(scan, null), new[] { x })[x].ToArray();
        }
        // d/dx_i sum_j cumsum_j = number of prefixes containing x_i.
        Assert.Equal(new[] { 4f, 3f, 2f, 1f }, gradient);
        Assert.Equal(0, backend.Kernels);
    }
}

/// <summary>The CPU engine's shape, scan and index twins: the synchronous result, already complete.</summary>
public sealed class CpuAsyncShapeIndexTests
{
    [Fact]
    public async Task Every_twin_returns_the_synchronous_result_already_complete()
    {
        IAsyncEngine engine = new CpuEngine();
        foreach (var (name, run, expected) in AwaitableTwinsShapeIndexTests.SingleKernelCases(new[] { 2, 4, 3 }, new[] { 3, 5 }, 9))
        {
            var task = run(engine);
            Assert.True(task.IsCompleted, $"{name} is not complete");
            AwaitableTwinsShapeIndexTests.AssertClose(expected, await task, 0f, name);
        }

        var cpu = new CpuEngine();
        var x = AwaitableTwinsShapeIndexTests.Signed(1, 2, 6);
        var g = AwaitableTwinsShapeIndexTests.Signed(2, 6);
        var expectedNorm = cpu.LayerNorm(x, g, g, 1e-5, out var mean, out var variance);
        var norm = engine.LayerNormAsync(x, g, g, 1e-5);
        Assert.True(norm.IsCompleted);
        AwaitableTwinsShapeIndexTests.AssertClose(expectedNorm, norm.Result.Output, 0f, "layer norm");
        AwaitableTwinsShapeIndexTests.AssertClose(mean, norm.Result.Mean, 0f, "mean");
        AwaitableTwinsShapeIndexTests.AssertClose(variance, norm.Result.Variance, 0f, "variance");

        var source = new Vector<float>(Enumerable.Range(0, 10).Select(i => (float)i));
        var gather = engine.StridedGatherAsync(source, 1, 3);
        Assert.True(gather.IsCompleted);
        Assert.Equal(new[] { 1f, 4f, 7f }, gather.Result.ToArray());
        var scatter = engine.StridedScatterAsync(source, new Vector<float>(new[] { -1f, -2f }), 0, 5);
        Assert.True(scatter.IsCompleted);
        await scatter; // a faulted task is complete too
        Assert.Equal(new[] { -1f, 1f, 2f, 3f, 4f, -2f, 6f, 7f, 8f, 9f }, source.ToArray());

        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        Assert.Throws<OperationCanceledException>(() => { _ = engine.TensorCumSumAsync(x, 0, cancelled.Token); });
    }
}

internal sealed partial class CountingAsyncEngine
{
    public ValueTask<Tensor<T>> TensorCumSumAsync<T>(Tensor<T> t, int axis, CancellationToken ct = default) => Next().TensorCumSumAsync(t, axis, ct);
    public ValueTask<Tensor<T>> TensorCumProdAsync<T>(Tensor<T> t, int axis, CancellationToken ct = default) => Next().TensorCumProdAsync(t, axis, ct);
    public ValueTask<Tensor<T>> TensorCumMaxAsync<T>(Tensor<T> t, int axis, CancellationToken ct = default) => Next().TensorCumMaxAsync(t, axis, ct);
    public ValueTask<Tensor<T>> TensorCumMinAsync<T>(Tensor<T> t, int axis, CancellationToken ct = default) => Next().TensorCumMinAsync(t, axis, ct);
    public ValueTask<Tensor<T>> TensorLogCumSumExpAsync<T>(Tensor<T> t, int axis, CancellationToken ct = default) => Next().TensorLogCumSumExpAsync(t, axis, ct);
    public ValueTask<Tensor<T>> TensorFlipAsync<T>(Tensor<T> t, int[] axes, CancellationToken ct = default) => Next().TensorFlipAsync(t, axes, ct);
    public ValueTask<Tensor<T>> TensorRollAsync<T>(Tensor<T> t, int[] shifts, int[] axes, CancellationToken ct = default) => Next().TensorRollAsync(t, shifts, axes, ct);
    public ValueTask<Tensor<T>> TensorTriuAsync<T>(Tensor<T> t, int diagonal = 0, CancellationToken ct = default) => Next().TensorTriuAsync(t, diagonal, ct);
    public ValueTask<Tensor<T>> TensorTrilAsync<T>(Tensor<T> t, int diagonal = 0, CancellationToken ct = default) => Next().TensorTrilAsync(t, diagonal, ct);
    public ValueTask<Tensor<T>> TensorDiagEmbedAsync<T>(Tensor<T> t, int offset = 0, CancellationToken ct = default) => Next().TensorDiagEmbedAsync(t, offset, ct);
    public ValueTask<Tensor<T>> TensorTakeAsync<T>(Tensor<T> t, Tensor<int> indices, CancellationToken ct = default) => Next().TensorTakeAsync(t, indices, ct);
    public ValueTask<Tensor<T>> TensorTakeAlongDimAsync<T>(Tensor<T> t, Tensor<int> indices, int dim, CancellationToken ct = default)
        => Next().TensorTakeAlongDimAsync(t, indices, dim, ct);
    public ValueTask<Tensor<T>> TensorIndexFillAsync<T>(Tensor<T> t, int axis, Tensor<int> indices, T value, CancellationToken ct = default)
        => Next().TensorIndexFillAsync(t, axis, indices, value, ct);
    public ValueTask<Tensor<T>> TensorIndexCopyAsync<T>(Tensor<T> t, int axis, Tensor<int> indices, Tensor<T> source, CancellationToken ct = default)
        => Next().TensorIndexCopyAsync(t, axis, indices, source, ct);
    public ValueTask<Tensor<T>> TensorCDistAsync<T>(Tensor<T> x1, Tensor<T> x2, double p = 2.0, CancellationToken ct = default) => Next().TensorCDistAsync(x1, x2, p, ct);
    public ValueTask<Tensor<T>> TensorCosineSimilarityAsync<T>(Tensor<T> x1, Tensor<T> x2, int dim = -1, double eps = 1e-8, CancellationToken ct = default)
        => Next().TensorCosineSimilarityAsync(x1, x2, dim, eps, ct);
    public ValueTask<(Tensor<T> Output, Tensor<T> Mean, Tensor<T> Variance)> LayerNormAsync<T>(Tensor<T> input, Tensor<T> gamma, Tensor<T> beta,
        double epsilon, CancellationToken ct = default) => Next().LayerNormAsync(input, gamma, beta, epsilon, ct);
    public ValueTask<Tensor<T>> PadAsync<T>(Tensor<T> t, int padTop, int padBottom, int padLeft, int padRight, T padValue, CancellationToken ct = default)
        => Next().PadAsync(t, padTop, padBottom, padLeft, padRight, padValue, ct);
    public ValueTask<Tensor<T>> PadNdAsync<T>(Tensor<T> t, int[] pad, PadMode mode, T value = default!, CancellationToken ct = default)
        => Next().PadNdAsync(t, pad, mode, value, ct);
    public ValueTask<Tensor<T>> TensorMatMulTransposedAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken ct = default) => Next().TensorMatMulTransposedAsync(a, b, ct);
    public ValueTask<Vector<T>> StridedGatherAsync<T>(Vector<T> source, int offset, int stride, int count = -1, CancellationToken ct = default)
        => Next().StridedGatherAsync(source, offset, stride, count, ct);
    public ValueTask StridedScatterAsync<T>(Vector<T> destination, Vector<T> source, int offset, int stride, CancellationToken ct = default)
        => Next().StridedScatterAsync(destination, source, offset, stride, ct);
    public ValueTask<(Tensor<T> Real, Tensor<T> Imaginary)> FFTAsync<T>(Tensor<T> re, Tensor<T> im, CancellationToken ct = default) => Next().FFTAsync(re, im, ct);
    public ValueTask<(Tensor<T> Real, Tensor<T> Imaginary)> IFFTAsync<T>(Tensor<T> re, Tensor<T> im, CancellationToken ct = default) => Next().IFFTAsync(re, im, ct);
}

internal sealed partial class HostAwaitableBackend
{
    private int _layerNormLaunches;

    /// <summary>How many times the layer-norm kernel ran.</summary>
    public int LayerNormLaunches => Volatile.Read(ref _layerNormLaunches);

    public IGpuBuffer AllocateIntBuffer(int[] data)
    {
        RequireUnderCap(data.Length);
        Interlocked.Increment(ref _allocations);
        Interlocked.Increment(ref _live);
        return new HostIntBuffer((int[])data.Clone(), () => Interlocked.Decrement(ref _live));
    }

    private static int[] Ints(IGpuBuffer buffer)
        => buffer is HostIntBuffer host ? host.Data : throw new ArgumentException("Not an Int32 buffer of this backend.", nameof(buffer));

    // A running fold along the axis, from start or (when null) from the first element.
    private Task Scan(IGpuBuffer input, IGpuBuffer output, int outer, int axis, int inner, Func<float, float, float> step,
        float? start)
        => Run(() =>
        {
            float[] x = Data(input), o = Data(output);
            for (int a = 0; a < outer; a++)
                for (int n = 0; n < inner; n++)
                {
                    int first = a * axis * inner + n;
                    float acc = start ?? x[first];
                    for (int k = start is null ? 1 : 0; k < axis; k++)
                        o[first + k * inner] = acc = step(acc, x[first + k * inner]);
                    if (start is null) o[first] = x[first];
                }
        });

    public Task Parity210CumSumAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize)
        => Scan(input, output, outerSize, axisSize, innerSize, (acc, v) => acc + v, 0f);

    public Task Parity210CumProdAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize)
        => Scan(input, output, outerSize, axisSize, innerSize, (acc, v) => acc * v, 1f);

    public Task Parity210CumMaxAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize)
        => Scan(input, output, outerSize, axisSize, innerSize, (acc, v) => v > acc ? v : acc, null);

    public Task Parity210CumMinAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize)
        => Scan(input, output, outerSize, axisSize, innerSize, (acc, v) => v < acc ? v : acc, null);

    public Task Parity210LogCumSumExpAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize)
        => Run(() =>
        {
            float[] x = Data(input), o = Data(output);
            for (int a = 0; a < outerSize; a++)
                for (int n = 0; n < innerSize; n++)
                {
                    int first = a * axisSize * innerSize + n;
                    double max = x[first], sum = 1.0;
                    o[first] = x[first];
                    for (int k = 1; k < axisSize; k++)
                    {
                        double v = x[first + k * innerSize];
                        if (v > max) { sum = sum * Math.Exp(max - v) + 1.0; max = v; }
                        else sum += Math.Exp(v - max);
                        o[first + k * innerSize] = (float)(max + Math.Log(sum));
                    }
                }
        });

    private Task Permute(IGpuBuffer input, IGpuBuffer output, int outer, int axis, int inner, Func<int, int> source)
        => Run(() =>
        {
            float[] x = Data(input), o = Data(output);
            for (int a = 0; a < outer; a++)
                for (int k = 0; k < axis; k++)
                    for (int n = 0; n < inner; n++)
                        o[(a * axis + k) * inner + n] = x[(a * axis + source(k)) * inner + n];
        });

    public Task Parity210FlipAxisAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize)
        => Permute(input, output, outerSize, axisSize, innerSize, k => axisSize - 1 - k);

    public Task Parity210Roll1DAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize, int shift)
        => Permute(input, output, outerSize, axisSize, innerSize, k => ((k - shift) % axisSize + axisSize) % axisSize);

    private Task Mask(IGpuBuffer input, IGpuBuffer output, int batch, int rows, int cols, Func<int, int, bool> keep)
        => Run(() =>
        {
            float[] x = Data(input), o = Data(output);
            for (int i = 0; i < batch * rows * cols; i++)
                o[i] = keep(i / cols % rows, i % cols) ? x[i] : 0f;
        });

    public Task Parity210TriuAsync(IGpuBuffer input, IGpuBuffer output, int batchSize, int rows, int cols, int diagonal)
        => Mask(input, output, batchSize, rows, cols, (r, c) => c - r >= diagonal);

    public Task Parity210TrilAsync(IGpuBuffer input, IGpuBuffer output, int batchSize, int rows, int cols, int diagonal)
        => Mask(input, output, batchSize, rows, cols, (r, c) => c - r <= diagonal);

    public Task Parity210DiagEmbedAsync(IGpuBuffer input, IGpuBuffer output, int batchSize, int diagLen, int matSize, int offset)
        => Run(() =>
        {
            float[] x = Data(input), o = Data(output);
            Array.Clear(o, 0, batchSize * matSize * matSize);
            for (int b = 0; b < batchSize; b++)
                for (int i = 0; i < diagLen; i++)
                {
                    int row = offset >= 0 ? i : i - offset, col = offset >= 0 ? i + offset : i;
                    o[(b * matSize + row) * matSize + col] = x[b * diagLen + i];
                }
        });

    public Task Parity210TakeLinearAsync(IGpuBuffer input, IGpuBuffer indicesInt32, IGpuBuffer output, int outSize, int inputLinearLen)
        => Run(() =>
        {
            float[] x = Data(input), o = Data(output);
            int[] idx = Ints(indicesInt32);
            for (int i = 0; i < outSize; i++) o[i] = idx[i] >= 0 && idx[i] < inputLinearLen ? x[idx[i]] : 0f;
        });

    public Task Parity210TakeAlongDimAsync(IGpuBuffer input, IGpuBuffer indicesInt32, IGpuBuffer output,
        int outerSize, int idxAxis, int innerSize, int srcAxis)
        => Run(() =>
        {
            float[] x = Data(input), o = Data(output);
            int[] idx = Ints(indicesInt32);
            for (int g = 0; g < outerSize * idxAxis * innerSize; g++)
            {
                int n = g % innerSize, a = g / innerSize / idxAxis, t = idx[g];
                o[g] = t >= 0 && t < srcAxis ? x[(a * srcAxis + t) * innerSize + n] : 0f;
            }
        });

    public Task Parity210IndexCopyAsync(IGpuBuffer output, IGpuBuffer indicesInt32, IGpuBuffer source,
        int outerSize, int dstAxis, int innerSize, int idxLen)
        => Run(() =>
        {
            float[] o = Data(output), s = Data(source);
            int[] idx = Ints(indicesInt32);
            for (int a = 0; a < outerSize; a++)
                for (int i = 0; i < idxLen; i++)
                    for (int n = 0; n < innerSize; n++)
                        if (idx[i] >= 0 && idx[i] < dstAxis)
                            o[(a * dstAxis + idx[i]) * innerSize + n] = s[(a * idxLen + i) * innerSize + n];
        });

    public Task Parity210IndexFillAsync(IGpuBuffer output, IGpuBuffer indicesInt32, float fillValue,
        int outerSize, int dstAxis, int innerSize, int idxLen)
        => Run(() =>
        {
            float[] o = Data(output);
            int[] idx = Ints(indicesInt32);
            for (int a = 0; a < outerSize; a++)
                for (int i = 0; i < idxLen; i++)
                    for (int n = 0; n < innerSize; n++)
                        if (idx[i] >= 0 && idx[i] < dstAxis) o[(a * dstAxis + idx[i]) * innerSize + n] = fillValue;
        });

    public Task Parity210CdistL2Async(IGpuBuffer x1, IGpuBuffer x2, IGpuBuffer output, int n, int m, int d)
        => Run(() =>
        {
            float[] a = Data(x1), b = Data(x2), o = Data(output);
            for (int i = 0; i < n; i++)
                for (int j = 0; j < m; j++)
                {
                    float sum = 0f;
                    for (int k = 0; k < d; k++)
                    {
                        float diff = a[i * d + k] - b[j * d + k];
                        sum += diff * diff;
                    }
                    o[i * m + j] = MathF.Sqrt(sum);
                }
        });

    public Task Parity210CosineSimilarityLastAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int n, int d, float eps)
        => Run(() =>
        {
            float[] x = Data(a), y = Data(b), o = Data(output);
            for (int r = 0; r < n; r++)
            {
                float dot = 0f, na = 0f, nb = 0f;
                for (int k = 0; k < d; k++)
                {
                    float u = x[r * d + k], v = y[r * d + k];
                    dot += u * v;
                    na += u * u;
                    nb += v * v;
                }
                o[r] = dot / (MathF.Max(MathF.Sqrt(na), eps) * MathF.Max(MathF.Sqrt(nb), eps));
            }
        });

    public Task LayerNormAsync(IGpuBuffer input, IGpuBuffer gamma, IGpuBuffer beta, IGpuBuffer output, int batchSize, int featureSize,
        float epsilon = 1e-5f)
    {
        Interlocked.Increment(ref _layerNormLaunches);
        return Run(() =>
        {
            float[] x = Data(input), g = Data(gamma), b = Data(beta), o = Data(output);
            for (int r = 0; r < batchSize; r++)
            {
                float mean = 0f, variance = 0f;
                for (int k = 0; k < featureSize; k++) mean += x[r * featureSize + k];
                mean /= featureSize;
                for (int k = 0; k < featureSize; k++)
                {
                    float c = x[r * featureSize + k] - mean;
                    variance += c * c;
                }
                variance /= featureSize;
                float inverse = 1f / MathF.Sqrt(variance + epsilon);
                for (int k = 0; k < featureSize; k++)
                    o[r * featureSize + k] = g[k] * ((x[r * featureSize + k] - mean) * inverse) + b[k];
            }
        });
    }

    private static int Boundary(int index, int extent, int mode)
    {
        if (mode == (int)PadMode.Replicate) return Math.Min(Math.Max(index, 0), extent - 1);
        if (mode == (int)PadMode.Reflect)
        {
            if (extent == 1) return 0;
            int period = 2 * (extent - 1), r = (index % period + period) % period;
            return r < extent ? r : period - r;
        }
        return (index % extent + extent) % extent;
    }

    public Task Pad4DAsync(IGpuBuffer input, IGpuBuffer output, int N, int C, int Hin, int Win,
        int padN0, int padN1, int padC0, int padC1, int padH0, int padH1, int padW0, int padW1, int mode, float padValue)
        => Run(() =>
        {
            float[] x = Data(input), o = Data(output);
            int[] extent = { N, C, Hin, Win }, before = { padN0, padC0, padH0, padW0 };
            int[] size = { N + padN0 + padN1, C + padC0 + padC1, Hin + padH0 + padH1, Win + padW0 + padW1 };
            var at = new int[4];
            for (int g = 0; g < size[0] * size[1] * size[2] * size[3]; g++)
            {
                int rest = g;
                bool inside = true;
                for (int axis = 3; axis >= 0; axis--)
                {
                    at[axis] = rest % size[axis] - before[axis];
                    rest /= size[axis];
                    if (at[axis] < 0 || at[axis] >= extent[axis])
                    {
                        inside = false;
                        at[axis] = Boundary(at[axis], extent[axis], mode);
                    }
                }
                o[g] = !inside && mode == (int)PadMode.Constant ? padValue : x[((at[0] * C + at[1]) * Hin + at[2]) * Win + at[3]];
            }
        });

    public Task MatMulTransposedAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        => Run(() =>
        {
            float[] a = Data(A), b = Data(B), c = Data(C);
            for (int i = 0; i < M; i++)
                for (int j = 0; j < N; j++)
                {
                    float sum = 0f;
                    for (int k = 0; k < K; k++) sum += a[i * K + k] * b[j * K + k];
                    c[i * N + j] = alpha * sum + beta * c[i * N + j];
                }
        });

    public Task StridedGatherAsync(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count)
        => Run(() =>
        {
            float[] s = Data(src), d = Data(dst);
            for (int i = 0; i < count; i++) d[i] = s[offset + i * stride];
        });

    public Task StridedScatterAsync(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count)
        => Run(() =>
        {
            float[] s = Data(src), d = Data(dst);
            for (int i = 0; i < count; i++) d[offset + i * stride] = s[i];
        });

    // A direct DFT in double: a reference for the radix-2 kernel, not a copy of it.
    public Task LaunchFftAsync(IGpuBuffer buffer, int batchCount, int n, bool inverse)
        => Run(() =>
        {
            float[] data = Data(buffer);
            double sign = inverse ? 1.0 : -1.0;
            for (int b = 0; b < batchCount; b++)
            {
                var re = new double[n];
                var im = new double[n];
                for (int k = 0; k < n; k++)
                    for (int t = 0; t < n; t++)
                    {
                        double angle = sign * 2.0 * Math.PI * ((long)k * t % n) / n;
                        double xr = data[2 * (b * n + t)], xi = data[2 * (b * n + t) + 1];
                        re[k] += xr * Math.Cos(angle) - xi * Math.Sin(angle);
                        im[k] += xr * Math.Sin(angle) + xi * Math.Cos(angle);
                    }
                for (int k = 0; k < n; k++)
                {
                    data[2 * (b * n + k)] = (float)(inverse ? re[k] / n : re[k]);
                    data[2 * (b * n + k) + 1] = (float)(inverse ? im[k] / n : im[k]);
                }
            }
        });

    private sealed class HostIntBuffer : IGpuBuffer
    {
        private Action? _released;

        public HostIntBuffer(int[] data, Action released)
        {
            Data = data;
            _released = released;
        }

        public int[] Data { get; }
        public int Size => Data.Length;
        public long SizeInBytes => (long)Data.Length * sizeof(int);
        public GpuElementType ElementType => GpuElementType.Int32;
        public IntPtr Handle => IntPtr.Zero;

        public void Dispose() => Interlocked.Exchange(ref _released, null)?.Invoke();
    }
}

internal sealed partial class CountingAwaitableBackend
{
    private int _layerNormLaunches;

    /// <summary>How many times the layer-norm kernel ran.</summary>
    public int LayerNormLaunches => Volatile.Read(ref _layerNormLaunches);

    public IGpuBuffer AllocateIntBuffer(int[] data) => _inner.AllocateIntBuffer(data);
    public Task Parity210CumSumAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize)
        => Count(_inner.Parity210CumSumAsync(input, output, outerSize, axisSize, innerSize));
    public Task Parity210CumProdAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize)
        => Count(_inner.Parity210CumProdAsync(input, output, outerSize, axisSize, innerSize));
    public Task Parity210CumMaxAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize)
        => Count(_inner.Parity210CumMaxAsync(input, output, outerSize, axisSize, innerSize));
    public Task Parity210CumMinAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize)
        => Count(_inner.Parity210CumMinAsync(input, output, outerSize, axisSize, innerSize));
    public Task Parity210LogCumSumExpAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize)
        => Count(_inner.Parity210LogCumSumExpAsync(input, output, outerSize, axisSize, innerSize));
    public Task Parity210FlipAxisAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize)
        => Count(_inner.Parity210FlipAxisAsync(input, output, outerSize, axisSize, innerSize));
    public Task Parity210Roll1DAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize, int shift)
        => Count(_inner.Parity210Roll1DAsync(input, output, outerSize, axisSize, innerSize, shift));
    public Task Parity210TriuAsync(IGpuBuffer input, IGpuBuffer output, int batchSize, int rows, int cols, int diagonal)
        => Count(_inner.Parity210TriuAsync(input, output, batchSize, rows, cols, diagonal));
    public Task Parity210TrilAsync(IGpuBuffer input, IGpuBuffer output, int batchSize, int rows, int cols, int diagonal)
        => Count(_inner.Parity210TrilAsync(input, output, batchSize, rows, cols, diagonal));
    public Task Parity210DiagEmbedAsync(IGpuBuffer input, IGpuBuffer output, int batchSize, int diagLen, int matSize, int offset)
        => Count(_inner.Parity210DiagEmbedAsync(input, output, batchSize, diagLen, matSize, offset));
    public Task Parity210TakeLinearAsync(IGpuBuffer input, IGpuBuffer indicesInt32, IGpuBuffer output, int outSize, int inputLinearLen)
        => Count(_inner.Parity210TakeLinearAsync(input, indicesInt32, output, outSize, inputLinearLen));
    public Task Parity210TakeAlongDimAsync(IGpuBuffer input, IGpuBuffer indicesInt32, IGpuBuffer output, int outerSize, int idxAxis,
        int innerSize, int srcAxis)
        => Count(_inner.Parity210TakeAlongDimAsync(input, indicesInt32, output, outerSize, idxAxis, innerSize, srcAxis));
    public Task Parity210IndexCopyAsync(IGpuBuffer output, IGpuBuffer indicesInt32, IGpuBuffer source, int outerSize, int dstAxis,
        int innerSize, int idxLen)
        => Count(_inner.Parity210IndexCopyAsync(output, indicesInt32, source, outerSize, dstAxis, innerSize, idxLen));
    public Task Parity210IndexFillAsync(IGpuBuffer output, IGpuBuffer indicesInt32, float fillValue, int outerSize, int dstAxis,
        int innerSize, int idxLen)
        => Count(_inner.Parity210IndexFillAsync(output, indicesInt32, fillValue, outerSize, dstAxis, innerSize, idxLen));
    public Task Parity210CdistL2Async(IGpuBuffer x1, IGpuBuffer x2, IGpuBuffer output, int n, int m, int d)
        => Count(_inner.Parity210CdistL2Async(x1, x2, output, n, m, d));
    public Task Parity210CosineSimilarityLastAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int n, int d, float eps)
        => Count(_inner.Parity210CosineSimilarityLastAsync(a, b, output, n, d, eps));
    public Task LayerNormAsync(IGpuBuffer input, IGpuBuffer gamma, IGpuBuffer beta, IGpuBuffer output, int batchSize, int featureSize,
        float epsilon = 1e-5f)
    {
        Interlocked.Increment(ref _layerNormLaunches);
        return Count(_inner.LayerNormAsync(input, gamma, beta, output, batchSize, featureSize, epsilon));
    }
    public Task Pad4DAsync(IGpuBuffer input, IGpuBuffer output, int N, int C, int Hin, int Win, int padN0, int padN1, int padC0,
        int padC1, int padH0, int padH1, int padW0, int padW1, int mode, float padValue)
        => Count(_inner.Pad4DAsync(input, output, N, C, Hin, Win, padN0, padN1, padC0, padC1, padH0, padH1, padW0, padW1, mode, padValue));
    public Task MatMulTransposedAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        => Count(_inner.MatMulTransposedAsync(A, B, C, M, N, K, alpha, beta));
    public Task StridedGatherAsync(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count)
        => Count(_inner.StridedGatherAsync(src, dst, offset, stride, count));
    public Task StridedScatterAsync(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count)
        => Count(_inner.StridedScatterAsync(src, dst, offset, stride, count));
    public Task LaunchFftAsync(IGpuBuffer buffer, int batchCount, int n, bool inverse)
        => Count(_inner.LaunchFftAsync(buffer, batchCount, n, inverse));
}

#if NET7_0_OR_GREATER
/// <summary>
/// The shape, scan and index twins on the real WebGPU backend (Dawn): each runs its kernel on the device (the counter
/// proves it) and matches the CPU, over sizes that leave ragged tails past the 256-wide workgroups.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class AwaitableGpuShapeIndexParityTests
{
    private static async Task<(AwaitableGpuTensorEngine Engine, CountingAwaitableBackend Counter)> StartAsync()
    {
        DirectGpu.DawnHostedWebGpu.BackendOrSkip();
        var backend = new AiDotNet.Tensors.Engines.DirectGpu.WebGpu.WebGpuAwaitableBackend();
        Assert.True(await backend.InitializeAsync());
        var counter = new CountingAwaitableBackend(backend);
        return (new AwaitableGpuTensorEngine(counter, ownsBackend: true), counter);
    }

    // Exact: the kernel moves, masks or compares elements, or adds/multiplies in the CPU's order (WGSL +, -, * on f32
    // are correctly rounded). The rest round differently from the CPU, by the bound given.
    private static float Tolerance(string name) => name switch
    {
        // The CPU's last-axis prefix sum is a SIMD scan (another association): a few ulps of the running sums' magnitude.
        "cumsum last" => 2e-6f,
        // WGSL exp and log are accurate to a few ulps, not correctly rounded.
        "logcumsumexp" => 4e-6f,
        // A sum of d squares then sqrt (WGSL sqrt: 2.5 ulp; division 2.5 ulp); d is small here.
        "cdist" or "cosine" or "cosine small norm" or "cosine vector" => 2e-6f,
        // A dot product of K terms whose order and fusing (FMA) the driver picks: K ulps of Î£|aÂ·b| â‰ˆ KÂ² ulps of |aÂ·b|.
        "matmul transposed" => 1e-5f,
        _ => 0f,
    };

    [SkippableFact]
    public async Task Every_twin_runs_on_the_device_and_matches_the_cpu()
    {
        var (engine, counter) = await StartAsync();
        using var _ = engine;
        // 3 x 37 x 7 = 777 elements and 300 take indices: ragged tails past 256; 9 x 37 matrices.
        foreach (var (name, run, expected) in AwaitableTwinsShapeIndexTests.SingleKernelCases(new[] { 3, 37, 7 }, new[] { 2, 9, 37 }, 300))
        {
            int before = counter.Kernels;
            var actual = await run(engine);
            Assert.True(counter.Kernels == before + 1, $"{name} ran {counter.Kernels - before} kernels on the device");
            if (name.StartsWith("fft", StringComparison.Ordinal) || name.StartsWith("ifft", StringComparison.Ordinal))
                AwaitableTwinsShapeIndexTests.AssertFft(expected, actual, name);
            else
                AwaitableTwinsShapeIndexTests.AssertClose(expected, actual, Tolerance(name), name);
        }
    }

    [SkippableFact]
    public async Task Several_axes_chain_the_single_axis_kernels_on_the_device()
    {
        var (engine, counter) = await StartAsync();
        using var _ = engine;
        var cpu = new CpuEngine();
        var x = AwaitableTwinsShapeIndexTests.Signed(1, 5, 17, 9);
        AwaitableTwinsShapeIndexTests.AssertClose(cpu.TensorFlip(x, new[] { 0, 1, 2 }), await engine.TensorFlipAsync(x, new[] { 0, 1, 2 }), 0f, "flip");
        Assert.Equal(3, counter.Kernels);
        AwaitableTwinsShapeIndexTests.AssertClose(cpu.TensorRoll(x, new[] { 7, -3 }, new[] { 1, 2 }),
            await engine.TensorRollAsync(x, new[] { 7, -3 }, new[] { 1, 2 }), 0f, "roll");
        Assert.Equal(5, counter.Kernels);
    }

    [SkippableFact]
    public async Task Layer_norm_and_its_statistics_match_the_cpu_on_the_device()
    {
        var (engine, counter) = await StartAsync();
        using var _ = engine;
        var cpu = new CpuEngine();
        // 300 features: past one 256-wide workgroup per row; 37 rows.
        var x = AwaitableTwinsShapeIndexTests.Signed(1, 37, 300);
        var gamma = AwaitableTwinsShapeIndexTests.Signed(2, 300);
        var beta = AwaitableTwinsShapeIndexTests.Signed(3, 300);
        var expected = cpu.LayerNorm(x, gamma, beta, 1e-5, out var mean, out var variance);
        var actual = await engine.LayerNormAsync(x, gamma, beta, 1e-5);
        Assert.Equal(1, counter.LayerNormLaunches);
        Assert.Equal(5, counter.Kernels);
        // Row sums of 300 terms in another association than the CPU's: a few ulps of Î£|x| / n for the mean.
        AwaitableTwinsShapeIndexTests.AssertClose(mean, actual.Mean, 2e-6f, "mean");
        AwaitableTwinsShapeIndexTests.AssertClose(variance, actual.Variance, 2e-6f, "variance");
        // The normalized value carries those relative errors times |gamma| â‰¤ 2, plus the kernel's 1/sqrt.
        AwaitableTwinsShapeIndexTests.AssertClose(expected, actual.Output, 1e-5f, "output");
    }

    [SkippableFact]
    public async Task Strided_gather_and_scatter_are_exact_on_the_device()
    {
        var (engine, counter) = await StartAsync();
        using var _ = engine;
        var cpu = new CpuEngine();
        var source = new Vector<float>(Enumerable.Range(0, 1000).Select(i => MathF.Sin(i)));
        Assert.Equal(cpu.StridedGather(source, 3, 3).ToArray(), (await engine.StridedGatherAsync(source, 3, 3)).ToArray());
        Assert.Equal(1, counter.Kernels);
        var expected = new Vector<float>(Enumerable.Range(0, 1000).Select(i => MathF.Cos(i)));
        var actual = new Vector<float>(Enumerable.Range(0, 1000).Select(i => MathF.Cos(i)));
        var values = new Vector<float>(Enumerable.Range(0, 300).Select(i => -1f * i));
        cpu.StridedScatter(expected, values, 1, 3);
        await engine.StridedScatterAsync(actual, values, 1, 3);
        Assert.Equal(expected.ToArray(), actual.ToArray());
        Assert.Equal(2, counter.Kernels);
    }
}
#endif
