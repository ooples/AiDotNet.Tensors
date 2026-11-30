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

/// <summary>Inputs shared by the geometry, detection, RoI and audio twin tests (#1811).</summary>
internal static class VisionAudioInputs
{
    public static Tensor<float> Values(int seed, params int[] shape)
    {
        int n = shape.Aggregate(1, (x, y) => x * y);
        return new Tensor<float>(Enumerable.Range(0, n).Select(i => 0.25f + MathF.Abs(MathF.Sin(seed + 0.37f * i))).ToArray(), shape);
    }

    public static Tensor<float> Signed(int seed, float scale, params int[] shape)
    {
        int n = shape.Aggregate(1, (x, y) => x * y);
        return new Tensor<float>(Enumerable.Range(0, n).Select(i => scale * MathF.Sin(seed + 0.61f * i)).ToArray(), shape);
    }

    /// <summary>[n, 4] xyxy boxes with positive extent inside a 0..40 canvas.</summary>
    public static Tensor<float> Boxes(int seed, int n)
    {
        var data = new float[n * 4];
        for (int i = 0; i < n; i++)
        {
            float x = 20f + 18f * MathF.Sin(seed + 0.71f * i), y = 20f + 18f * MathF.Cos(seed + 0.53f * i);
            float w = 2f + 9f * MathF.Abs(MathF.Sin(seed + 1.3f * i)), h = 2f + 9f * MathF.Abs(MathF.Cos(seed + 0.9f * i));
            data[i * 4] = x - w / 2; data[i * 4 + 1] = y - h / 2; data[i * 4 + 2] = x + w / 2; data[i * 4 + 3] = y + h / 2;
        }
        return new Tensor<float>(data, new[] { n, 4 });
    }

    /// <summary>[k, 5] RoIs (batch index, x1, y1, x2, y2) over a batch of <paramref name="batch"/> images of the given size.</summary>
    public static Tensor<float> Rois(int seed, int k, int batch, int height, int width)
    {
        var data = new float[k * 5];
        for (int i = 0; i < k; i++)
        {
            float x1 = (width - 2) * MathF.Abs(MathF.Sin(seed + 0.83f * i)) * 0.6f;
            float y1 = (height - 2) * MathF.Abs(MathF.Cos(seed + 0.47f * i)) * 0.6f;
            data[i * 5] = i % batch;
            data[i * 5 + 1] = x1; data[i * 5 + 2] = y1;
            data[i * 5 + 3] = x1 + 1.5f + (width - x1 - 1.5f) * 0.7f * MathF.Abs(MathF.Sin(seed + 1.7f * i));
            data[i * 5 + 4] = y1 + 1.5f + (height - y1 - 1.5f) * 0.7f * MathF.Abs(MathF.Cos(seed + 1.1f * i));
        }
        return new Tensor<float>(data, new[] { k, 5 });
    }

    public static void AssertClose(Tensor<float> expected, Tensor<float> actual, float relative, string name)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var e = expected.ToArray();
        var a = actual.ToArray();
        for (int i = 0; i < e.Length; i++)
            Assert.True(MathF.Abs(e[i] - a[i]) <= relative * MathF.Max(1f, MathF.Abs(e[i])),
                $"{name} element {i}: expected {e[i]:R}, got {a[i]:R}");
    }

    /// <summary>
    /// One case per twin: the async call, the synchronous CPU answer it must match, and the relative tolerance. A
    /// tuple-valued operation contributes its two gradients as two cases sharing one call.
    /// </summary>
    public static List<(string Name, Func<IAsyncEngine, Task<Tensor<float>[]>> Run, Tensor<float>[] Expected, float Tolerance)>
        Cases(float geometryTolerance, float audioTolerance, float iouTolerance, bool ragged)
    {
        var cpu = new CpuEngine();
        int n = 2, c = 3, h = ragged ? 13 : 5, w = ragged ? 17 : 6;
        var image = Values(1, n, c, h, w);
        var sizes = ragged ? new[] { 19, 23 } : new[] { 7, 4 };
        var grid = Signed(2, 1.1f, n, ragged ? 11 : 3, ragged ? 9 : 4, 2);
        var sampled = Signed(3, 1f, n, c, grid.Shape[1], grid.Shape[2]);
        var theta = Signed(4, 1f, n, 3, 4);
        int nb = ragged ? 37 : 5, mb = ragged ? 29 : 3;
        var boxesA = Boxes(5, nb);
        var boxesB = Boxes(6, mb);
        var iouGrad = Signed(7, 1f, nb, mb);
        var rois = Rois(8, ragged ? 7 : 3, n, h, w);
        var psImage = Values(9, n, 2 * 3 * 3, h, w);
        var amplitude = Values(10, 3, ragged ? 517 : 40);
        var wave = Signed(11, 1.2f, 3, ragged ? 517 : 40);
        var codes = cpu.MuLawEncoding(Signed(12, 0.9f, 2, ragged ? 300 : 20), 256);
        int timeAxis = ragged ? 301 : 20;
        var features = Signed(13, 1f, 4, timeAxis);

        Func<IAsyncEngine, Task<Tensor<float>[]>> One(Func<IAsyncEngine, ValueTask<Tensor<float>>> run)
            => async e => new[] { await run(e) };
        Func<IAsyncEngine, Task<Tensor<float>[]>> Two(Func<IAsyncEngine, ValueTask<(Tensor<float>, Tensor<float>)>> run)
            => async e => { var (a, b) = await run(e); return new[] { a, b }; };
        Tensor<float>[] Pair((Tensor<float> A, Tensor<float> B) p) => new[] { p.A, p.B };

        var cases = new List<(string, Func<IAsyncEngine, Task<Tensor<float>[]>>, Tensor<float>[], float)>();
        foreach (var mode in new[] { InterpolateMode.Nearest, InterpolateMode.Bilinear, InterpolateMode.Bicubic, InterpolateMode.Area })
            foreach (bool align in new[] { false, true })
            {
                if (align && (mode == InterpolateMode.Nearest || mode == InterpolateMode.Area)) continue;
                cases.Add(($"Interpolate {mode} align={align}", One(e => e.InterpolateAsync(image, sizes, mode, align)),
                    new[] { cpu.Interpolate(image, sizes, mode, align) }, geometryTolerance));
            }
        cases.Add(("GridSample", One(e => e.GridSampleAsync(image, grid)), new[] { cpu.GridSample(image, grid) }, geometryTolerance));
        cases.Add(("GridSampleBackwardInput", One(e => e.GridSampleBackwardInputAsync(sampled, grid, image.Shape.ToArray())),
            new[] { cpu.GridSampleBackwardInput(sampled, grid, image.Shape.ToArray()) }, geometryTolerance));
        cases.Add(("GridSampleBackwardGrid", One(e => e.GridSampleBackwardGridAsync(sampled, image, grid)),
            new[] { cpu.GridSampleBackwardGrid(sampled, image, grid) }, geometryTolerance));
        foreach (var mode in new[] { GridSampleMode.Bilinear, GridSampleMode.Nearest, GridSampleMode.Bicubic })
            foreach (var padding in new[] { GridSamplePadding.Zeros, GridSamplePadding.Border, GridSamplePadding.Reflection })
                foreach (bool align in new[] { false, true })
                {
                    string tag = $"{mode}/{padding}/align={align}";
                    cases.Add(($"GridSample {tag}", One(e => e.GridSampleAsync(image, grid, mode, padding, align)),
                        new[] { cpu.GridSample(image, grid, mode, padding, align) }, geometryTolerance));
                    if (mode == GridSampleMode.Nearest) continue; // Piecewise constant: no gradient worth comparing.
                    cases.Add(($"GridSampleBackwardInput {tag}",
                        One(e => e.GridSampleBackwardInputAsync(sampled, grid, image.Shape.ToArray(), mode, padding, align)),
                        new[] { cpu.GridSampleBackwardInput(sampled, grid, image.Shape.ToArray(), mode, padding, align) }, geometryTolerance));
                    cases.Add(($"GridSampleBackwardGrid {tag}",
                        One(e => e.GridSampleBackwardGridAsync(sampled, image, grid, mode, padding, align)),
                        new[] { cpu.GridSampleBackwardGrid(sampled, image, grid, mode, padding, align) }, geometryTolerance));
                }
        foreach (bool align in new[] { false, true })
            cases.Add(($"AffineGrid3D align={align}", One(e => e.AffineGrid3DAsync(theta, ragged ? 5 : 2, ragged ? 7 : 3, ragged ? 9 : 4, align)),
                new[] { cpu.AffineGrid3D(theta, ragged ? 5 : 2, ragged ? 7 : 3, ragged ? 9 : 4, align) }, geometryTolerance));

        cases.Add(("BoxIou", One(e => e.BoxIouAsync(boxesA, boxesB)), new[] { cpu.BoxIou(boxesA, boxesB) }, iouTolerance));
        cases.Add(("GeneralizedBoxIou", One(e => e.GeneralizedBoxIouAsync(boxesA, boxesB)),
            new[] { cpu.GeneralizedBoxIou(boxesA, boxesB) }, iouTolerance));
        cases.Add(("DistanceBoxIou", One(e => e.DistanceBoxIouAsync(boxesA, boxesB)),
            new[] { cpu.DistanceBoxIou(boxesA, boxesB) }, iouTolerance));
        cases.Add(("CompleteBoxIou", One(e => e.CompleteBoxIouAsync(boxesA, boxesB)),
            new[] { cpu.CompleteBoxIou(boxesA, boxesB) }, iouTolerance));
        cases.Add(("BoxIouBackward", Two(e => e.BoxIouBackwardAsync(iouGrad, boxesA, boxesB)),
            Pair(cpu.BoxIouBackward(iouGrad, boxesA, boxesB)), iouTolerance));
        cases.Add(("GeneralizedBoxIouBackward", Two(e => e.GeneralizedBoxIouBackwardAsync(iouGrad, boxesA, boxesB)),
            Pair(cpu.GeneralizedBoxIouBackward(iouGrad, boxesA, boxesB)), iouTolerance));
        cases.Add(("DistanceBoxIouBackward", Two(e => e.DistanceBoxIouBackwardAsync(iouGrad, boxesA, boxesB)),
            Pair(cpu.DistanceBoxIouBackward(iouGrad, boxesA, boxesB)), iouTolerance));
        cases.Add(("CompleteBoxIouBackward", Two(e => e.CompleteBoxIouBackwardAsync(iouGrad, boxesA, boxesB)),
            Pair(cpu.CompleteBoxIouBackward(iouGrad, boxesA, boxesB)), iouTolerance));
        cases.Add(("BoxArea", One(e => e.BoxAreaAsync(boxesA)), new[] { cpu.BoxArea(boxesA) }, iouTolerance));
        foreach (var from in new[] { BoxFormat.XYXY, BoxFormat.XYWH, BoxFormat.CXCYWH })
            foreach (var to in new[] { BoxFormat.XYXY, BoxFormat.XYWH, BoxFormat.CXCYWH })
                if (from != to)
                    cases.Add(($"BoxConvert {from}->{to}", One(e => e.BoxConvertAsync(boxesA, from, to)),
                        new[] { cpu.BoxConvert(boxesA, from, to) }, iouTolerance));

        foreach (bool aligned in new[] { false, true })
            cases.Add(($"RoIAlign aligned={aligned}", One(e => e.RoIAlignAsync(image, rois, 3, 4, 0.75f, 2, aligned)),
                new[] { cpu.RoIAlign(image, rois, 3, 4, 0.75f, 2, aligned) }, geometryTolerance));
        cases.Add(("RoIAlign adaptive sampling", One(e => e.RoIAlignAsync(image, rois, 2, 3, 1f, 0, true)),
            new[] { cpu.RoIAlign(image, rois, 2, 3, 1f, 0, true) }, geometryTolerance));
        cases.Add(("RoIPool", One(e => e.RoIPoolAsync(image, rois, 3, 2, 0.75f)), new[] { cpu.RoIPool(image, rois, 3, 2, 0.75f) },
            geometryTolerance));
        cases.Add(("PsRoIAlign", One(e => e.PsRoIAlignAsync(psImage, rois, 3, 3, 2, 0.75f, 2)),
            new[] { cpu.PsRoIAlign(psImage, rois, 3, 3, 2, 0.75f, 2) }, geometryTolerance));
        cases.Add(("PsRoIPool", One(e => e.PsRoIPoolAsync(psImage, rois, 3, 3, 2, 0.75f)),
            new[] { cpu.PsRoIPool(psImage, rois, 3, 3, 2, 0.75f) }, geometryTolerance));

        cases.Add(("AmplitudeToDB", One(e => e.AmplitudeToDBAsync(amplitude, 1e-3f)), new[] { cpu.AmplitudeToDB(amplitude, 1e-3f) },
            audioTolerance));
        cases.Add(("MuLawDecoding", One(e => e.MuLawDecodingAsync<float>(codes, 256)), new[] { cpu.MuLawDecoding<float>(codes, 256) },
            audioTolerance));
        foreach (int window in new[] { 3, 5, 9 })
            cases.Add(($"ComputeDeltas win={window}", One(e => e.ComputeDeltasAsync(features, window)),
                new[] { cpu.ComputeDeltas(features, window) }, audioTolerance));
        foreach (var (from, to) in new[] { (16000, 8000), (8000, 16000), (44100, 16000), (3, 5) })
            cases.Add(($"Resample {from}->{to}", One(e => e.ResampleAsync(wave, from, to)), new[] { cpu.Resample(wave, from, to) },
                audioTolerance));
        return cases;
    }
}

/// <summary>
/// The geometry, detection, RoI and audio twins (#1811) on a host-array backend: each runs exactly one backend kernel
/// with the synchronous GPU engine's argument geometry, and every shape or type the kernel does not cover goes to the CPU.
/// </summary>
public sealed class AwaitableTwinsVisionAudioTests
{
    [Fact]
    public async Task Every_twin_runs_one_backend_kernel_and_matches_the_cpu()
    {
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        // The host kernels compute in float like the device, so the answers agree to float rounding.
        foreach (var (name, run, expected, _) in VisionAudioInputs.Cases(1e-4f, 1e-4f, 1e-4f, ragged: false))
        {
            int before = backend.Kernels;
            var actual = await run(engine);
            Assert.True(backend.Kernels == before + 1, $"{name} ran {backend.Kernels - before} kernels");
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++) VisionAudioInputs.AssertClose(expected[i], actual[i], 1e-4f, name);
        }

        var cpu = new CpuEngine();
        var wave = VisionAudioInputs.Signed(1, 1.2f, 3, 50);
        int kernels = backend.Kernels;
        Assert.Equal(cpu.MuLawEncoding(wave, 256).ToArray(), (await engine.MuLawEncodingAsync(wave, 256)).ToArray());
        Assert.Equal(cpu.MuLawEncoding(wave, 16).ToArray(), (await engine.MuLawEncodingAsync(wave, 16)).ToArray());
        Assert.Equal(kernels + 2, backend.Kernels);
        Assert.Equal(0, backend.LiveBuffers);
    }

    // Size-only device allocations are not zeroed. The accumulating kernels (grid-sample backward-input, and any other)
    // must get a zeroed output from the engine, so the answers still match with dirty allocations.
    [Fact]
    public async Task Every_twin_matches_the_cpu_when_new_device_buffers_hold_garbage()
    {
        var backend = new HostAwaitableBackend { SizeOnlyFill = 12345f };
        using var engine = new AwaitableGpuTensorEngine(backend);
        foreach (var (name, run, expected, _) in VisionAudioInputs.Cases(1e-4f, 1e-4f, 1e-4f, ragged: false))
        {
            var actual = await run(engine);
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++) VisionAudioInputs.AssertClose(expected[i], actual[i], 1e-4f, name);
        }
    }

    [Fact]
    public async Task Grid_sample_backward_input_zeroes_the_accumulation_buffer()
    {
        var backend = new HostAwaitableBackend { SizeOnlyFill = 12345f };
        using var engine = new AwaitableGpuTensorEngine(backend);
        var gradient = new Tensor<float>(new[] { 4f }, new[] { 1, 1, 1, 1 });
        var grid = new Tensor<float>(new[] { 0f, 0f }, new[] { 1, 1, 1, 2 });
        var result = await engine.GridSampleBackwardInputAsync(gradient, grid, new[] { 1, 1, 2, 2 });
        Assert.Equal(new[] { 1f, 1f, 1f, 1f }, result.ToArray());
        Assert.Equal(1, backend.Kernels);
    }

    [Fact]
    public async Task Shapes_types_and_options_the_kernels_do_not_cover_go_to_the_cpu()
    {
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        var cpu = new CpuEngine();
        var image = VisionAudioInputs.Values(1, 1, 2, 4, 5);
        var boxes = VisionAudioInputs.Boxes(2, 4);
        var amplitude = VisionAudioInputs.Values(3, 2, 30);
        var wave = VisionAudioInputs.Signed(4, 1f, 2, 30);
        var line = VisionAudioInputs.Values(5, 1, 2, 9);

        // An option the kernel has no form of: a peak-relative floor, linear (1D) resizing, the same box format, equal rates.
        VisionAudioInputs.AssertClose(cpu.AmplitudeToDB(amplitude, 1e-3f, 40f), await engine.AmplitudeToDBAsync(amplitude, 1e-3f, 40f), 0f, "topDb");
        VisionAudioInputs.AssertClose(cpu.Interpolate(line, new[] { 13 }, InterpolateMode.Linear),
            await engine.InterpolateAsync(line, new[] { 13 }, InterpolateMode.Linear), 0f, "linear");
        VisionAudioInputs.AssertClose(cpu.BoxConvert(boxes, BoxFormat.XYWH, BoxFormat.XYWH),
            await engine.BoxConvertAsync(boxes, BoxFormat.XYWH, BoxFormat.XYWH), 0f, "same format");
        VisionAudioInputs.AssertClose(cpu.Resample(wave, 8000, 8000), await engine.ResampleAsync(wave, 8000, 8000), 0f, "equal rates");

        // Doubles: no Float64 kernel in this family.
        var doubles = new Tensor<double>(image.ToArray().Select(v => (double)v).ToArray(), image.Shape.ToArray());
        Assert.Equal(cpu.Interpolate(doubles, new[] { 3, 7 }, InterpolateMode.Bilinear).ToArray(),
            (await engine.InterpolateAsync(doubles, new[] { 3, 7 }, InterpolateMode.Bilinear)).ToArray());
        var doubleCodes = cpu.MuLawEncoding(new Tensor<double>(wave.ToArray().Select(v => (double)v).ToArray(), wave.Shape.ToArray()));
        Assert.Equal(doubleCodes.ToArray(),
            (await engine.MuLawEncodingAsync(new Tensor<double>(wave.ToArray().Select(v => (double)v).ToArray(), wave.Shape.ToArray()))).ToArray());

        // Recording on a tape: the CPU records the edge.
        using (var tape = new GradientTape<float>())
        {
            var watched = VisionAudioInputs.Values(6, 1, 2, 4, 5);
            var result = await engine.InterpolateAsync(watched, new[] { 6, 3 }, InterpolateMode.Bilinear);
            VisionAudioInputs.AssertClose(cpu.Interpolate(watched, new[] { 6, 3 }, InterpolateMode.Bilinear), result, 0f, "taped");
            // The edge is on the tape: the gradient of the sum reaches the input, as through the synchronous call.
            var gradient = tape.ComputeGradients(cpu.ReduceSum(result, null), new[] { watched })[watched];
            Tensor<float> expectedGradient;
            using (var reference = new GradientTape<float>())
            {
                var direct = cpu.Interpolate(watched, new[] { 6, 3 }, InterpolateMode.Bilinear);
                expectedGradient = reference.ComputeGradients(cpu.ReduceSum(direct, null), new[] { watched })[watched];
            }
            Assert.Contains(expectedGradient.ToArray(), g => g != 0f);
            VisionAudioInputs.AssertClose(expectedGradient, gradient, 0f, "taped gradient");
        }
        Assert.Equal(0, backend.Kernels);

        // A capability gap: the CPU answers the same.
        backend.Unsupported = true;
        var a = VisionAudioInputs.Boxes(7, 6);
        VisionAudioInputs.AssertClose(cpu.BoxIou(a, boxes), await engine.BoxIouAsync(a, boxes), 0f, "unsupported");
        var codes = cpu.MuLawEncoding(wave);
        VisionAudioInputs.AssertClose(cpu.MuLawDecoding<float>(codes), await engine.MuLawDecodingAsync<float>(codes), 0f, "unsupported decode");
        var go = VisionAudioInputs.Signed(8, 1f, 6, 4);
        var (gA, gB) = await engine.BoxIouBackwardAsync(go, a, boxes);
        var (eA, eB) = cpu.BoxIouBackward(go, a, boxes);
        VisionAudioInputs.AssertClose(eA, gA, 0f, "unsupported gradA");
        VisionAudioInputs.AssertClose(eB, gB, 0f, "unsupported gradB");
        Assert.Equal(0, backend.LiveBuffers);
    }

    [Fact]
    public async Task Cancellation_is_checked_before_work_is_queued()
    {
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        var boxes = VisionAudioInputs.Boxes(1, 3);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => engine.BoxAreaAsync(boxes, cancelled.Token).AsTask());
        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => engine.MuLawEncodingAsync(VisionAudioInputs.Signed(1, 1f, 8), 256, cancelled.Token).AsTask());
        Assert.Equal(0, backend.Kernels);
    }
}

/// <summary>The CPU engine's twins: the synchronous result, in a task that is already complete.</summary>
public sealed class CpuAsyncEngineVisionAudioTwinsTests
{
    [Fact]
    public async Task Each_twin_returns_the_synchronous_result_already_complete()
    {
        IAsyncEngine engine = new CpuEngine();
        foreach (var (name, run, expected, _) in VisionAudioInputs.Cases(0f, 0f, 0f, ragged: false))
        {
            var task = run(engine);
            Assert.True(task.IsCompleted, name);
            var actual = await task;
            for (int i = 0; i < expected.Length; i++) VisionAudioInputs.AssertClose(expected[i], actual[i], 0f, name);
        }
        var wave = VisionAudioInputs.Signed(1, 1.2f, 3, 50);
        var encoding = engine.MuLawEncodingAsync(wave);
        Assert.True(encoding.IsCompletedSuccessfully);
        Assert.Equal(new CpuEngine().MuLawEncoding(wave).ToArray(), encoding.Result.ToArray());

        var counting = new CountingAsyncEngine(engine);
        await counting.BoxAreaAsync(VisionAudioInputs.Boxes(1, 3));
        await counting.MuLawEncodingAsync(wave);
        Assert.Equal(2, counting.Calls);
    }
}

#if NET7_0_OR_GREATER
/// <summary>
/// The twins on the real WebGPU backend (Dawn), against the CPU's synchronous answer, with ragged shapes whose element
/// counts end part-way through the 256-wide workgroups.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class AwaitableTwinsVisionAudioGpuTests
{
    private static async Task<(AwaitableGpuTensorEngine Engine, CountingAwaitableBackend Counter)> StartAsync()
    {
        DirectGpu.DawnHostedWebGpu.BackendOrSkip();
        var backend = new AiDotNet.Tensors.Engines.DirectGpu.WebGpu.WebGpuAwaitableBackend();
        Assert.True(await backend.InitializeAsync());
        var counter = new CountingAwaitableBackend(backend);
        return (new AwaitableGpuTensorEngine(counter, ownsBackend: true), counter);
    }

    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Area_resize_preserves_the_last_pixel_near_the_integer_limit(bool vertical)
    {
        var (engine, counter) = await StartAsync();
        using var _ = engine;
        const int sourceSize = 46340;
        const int targetSize = sourceSize + 1;
        var shape = vertical ? new[] { 1, 1, sourceSize, 1 } : new[] { 1, 1, 1, sourceSize };
        var sizes = vertical ? new[] { targetSize, 1 } : new[] { 1, targetSize };
        var input = new Tensor<float>(Enumerable.Repeat(1f, sourceSize).ToArray(), shape);
        var actual = await engine.InterpolateAsync(input, sizes, InterpolateMode.Area);
        Assert.Equal(1, counter.Kernels);
        Assert.Equal(1f, actual.ToArray()[targetSize - 1]);
    }

    [SkippableFact]
    public async Task Deltas_normalize_large_windows_without_integer_overflow()
    {
        var (engine, counter) = await StartAsync();
        using var _ = engine;
        const int window = 66001;
        var input = new Tensor<float>(new[] { 0f, 1f }, new[] { 2 });
        var actual = await engine.ComputeDeltasAsync(input, window);
        Assert.Equal(1, counter.Kernels);
        // For two samples, edge replication makes each difference one at either position.
        // The ratio of sum(k) to twice sum(k^2) is 3 / (2 * window).
        double expected = 3.0 / (2 * window);
        Assert.All(actual.ToArray(), value => Assert.InRange(Math.Abs(value / expected - 1), 0.0, 1e-4));
    }

    [SkippableFact]
    public async Task Every_twin_runs_on_the_device_and_matches_the_cpu()
    {
        var (engine, counter) = await StartAsync();
        using var _ = engine;
        // Geometry and RoI: float32 bilinear/bicubic weights and sums against the CPU's, a few float roundings per term
        // (1e-4 relative). IoU: a handful of float operations per pair, atan for CIoU (1e-4). Audio: float log/pow/sinc
        // sums of up to 2*256+1 taps against the CPU's double accumulation (2e-4 relative, dB values reach ~-60).
        foreach (var (name, run, expected, tolerance) in VisionAudioInputs.Cases(1e-4f, 2e-4f, 1e-4f, ragged: true))
        {
            int before = counter.Kernels;
            var actual = await run(engine);
            Assert.True(counter.Kernels == before + 1, $"{name} ran {counter.Kernels - before} device kernels");
            for (int i = 0; i < expected.Length; i++) VisionAudioInputs.AssertClose(expected[i], actual[i], tolerance, name);
        }

        // Sizes whose shader arithmetic passed i32: an Area window bound of in * out + out - 1 (46340 * 46341 fits, the
        // ceiling's addend did not, and the last column averaged nothing), and a delta denominator term 2 i^2 at
        // i = 32768 (a window of 65537).
        var ones = new Tensor<float>(Enumerable.Repeat(1f, 46340).ToArray(), new[] { 1, 1, 1, 46340 });
        int launched = counter.Kernels;
        var area = (await engine.InterpolateAsync(ones, new[] { 1, 46341 }, InterpolateMode.Area)).ToArray();
        Assert.Equal(launched + 1, counter.Kernels);
        Assert.Equal(46341, area.Length);
        for (int i = 0; i < area.Length; i++) Assert.True(MathF.Abs(area[i] - 1f) <= 1e-5f, $"Area column {i}: {area[i]:R}");
        var ramp = VisionAudioInputs.Signed(22, 1f, 2, 40);
        launched = counter.Kernels;
        var deltas = await engine.ComputeDeltasAsync(ramp, 65537);
        Assert.Equal(launched + 1, counter.Kernels);
        // The deltas are ~1e-5 here, so the check is relative to each value: the wrapped term moved them by 1.8e-4.
        var expectedDeltas = new CpuEngine().ComputeDeltas(ramp, 65537).ToArray();
        var actualDeltas = deltas.ToArray();
        double worst = 0;
        for (int i = 0; i < expectedDeltas.Length; i++)
            if (expectedDeltas[i] != 0) worst = Math.Max(worst, Math.Abs((actualDeltas[i] - expectedDeltas[i]) / (double)expectedDeltas[i]));
        Assert.True(worst <= 5e-5, $"ComputeDeltas win=65537: relative error {worst:R}");

        // Î¼-law codes are integers: the device's float32 companding agrees with the CPU's double one except where the
        // scaled value lands within float rounding of a .5 tie, which moves the code by one.
        var cpu = new CpuEngine();
        var wave = VisionAudioInputs.Signed(21, 1.2f, 3, 517);
        foreach (int channels in new[] { 256, 16 })
        {
            int before = counter.Kernels;
            var actual = (await engine.MuLawEncodingAsync(wave, channels)).ToArray();
            Assert.Equal(before + 1, counter.Kernels);
            var expected = cpu.MuLawEncoding(wave, channels).ToArray();
            var samples = wave.ToArray();
            Assert.Equal(expected.Length, actual.Length);
            double mu = channels - 1;
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(actual[i] >= 0 && actual[i] <= channels - 1, $"qc={channels} element {i}: code {actual[i]} out of range");
                if (actual[i] == expected[i]) continue;
                // Off by one only at a tie: the CPU's unrounded code, (y + 1) mu / 2 + 0.5, within float rounding of an integer.
                double x = Math.Max(-1, Math.Min(1, (double)samples[i]));
                double y = Math.Sign(x) * Math.Log(1 + mu * Math.Abs(x)) / Math.Log(1 + mu);
                double scaled = (y + 1) * 0.5 * mu + 0.5;
                double fromTie = Math.Abs(scaled - Math.Round(scaled));
                Assert.True(Math.Abs(expected[i] - actual[i]) == 1 && fromTie < 1e-3,
                    $"qc={channels} element {i}: expected {expected[i]}, got {actual[i]} ({fromTie:R} of a code from a tie)");
            }
        }
    }
}
#endif

internal sealed partial class HostAwaitableBackend
{
    private static readonly CpuEngine Reference = new();

    private static Tensor<float> Read(IGpuBuffer buffer, params int[] shape)
    {
        int n = shape.Aggregate(1, (x, y) => x * y);
        var data = new float[n];
        Array.Copy(Data(buffer), data, n);
        return new Tensor<float>(data, shape);
    }

    private static void Write(Tensor<float> result, IGpuBuffer output, bool accumulate = false)
    {
        var src = result.ToArray();
        var dst = Data(output);
        for (int i = 0; i < src.Length; i++) dst[i] = accumulate ? dst[i] + src[i] : src[i];
    }

    public Task Interpolate2DAsync(IGpuBuffer input, IGpuBuffer output, int N, int C, int Hin, int Win, int Hout, int Wout,
        int mode, bool alignCorners)
        => Run(() => Write(Reference.Interpolate(Read(input, N, C, Hin, Win), new[] { Hout, Wout }, (InterpolateMode)mode, alignCorners), output));

    public Task GridSample2DAsync(IGpuBuffer input, IGpuBuffer grid, IGpuBuffer output, int N, int H, int W, int C,
        int outH, int outW, int mode, int padding, bool alignCorners)
        => Run(() => Write(Reference.GridSample(Read(input, N, C, H, W), Read(grid, N, outH, outW, 2),
            (GridSampleMode)mode, (GridSamplePadding)padding, alignCorners), output));

    public Task GridSample2DBackwardInputAsync(IGpuBuffer gradOutput, IGpuBuffer grid, IGpuBuffer gradInput, int N, int H, int W,
        int C, int outH, int outW, int mode, int padding, bool alignCorners)
        // Accumulates, as the device kernel does.
        => Run(() => Write(Reference.GridSampleBackwardInput(Read(gradOutput, N, C, outH, outW), Read(grid, N, outH, outW, 2),
            new[] { N, C, H, W }, (GridSampleMode)mode, (GridSamplePadding)padding, alignCorners), gradInput, accumulate: true));

    public Task GridSample2DBackwardGridAsync(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer grid, IGpuBuffer gradGrid,
        int N, int H, int W, int C, int outH, int outW, int mode, int padding, bool alignCorners)
        => Run(() => Write(Reference.GridSampleBackwardGrid(Read(gradOutput, N, C, outH, outW), Read(input, N, C, H, W),
            Read(grid, N, outH, outW, 2), (GridSampleMode)mode, (GridSamplePadding)padding, alignCorners), gradGrid));

    public Task AffineGrid3DAsync(IGpuBuffer theta, IGpuBuffer grid, int N, int D, int H, int W, bool alignCorners)
        => Run(() => Write(Reference.AffineGrid3D(Read(theta, N, 3, 4), D, H, W, alignCorners), grid));

    public Task BoxIouAsync(IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer output, int n, int m)
        => Run(() => Write(Reference.BoxIou(Read(boxesA, n, 4), Read(boxesB, m, 4)), output));

    public Task GeneralizedBoxIouAsync(IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer output, int n, int m)
        => Run(() => Write(Reference.GeneralizedBoxIou(Read(boxesA, n, 4), Read(boxesB, m, 4)), output));

    public Task DistanceBoxIouAsync(IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer output, int n, int m)
        => Run(() => Write(Reference.DistanceBoxIou(Read(boxesA, n, 4), Read(boxesB, m, 4)), output));

    public Task CompleteBoxIouAsync(IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer output, int n, int m)
        => Run(() => Write(Reference.CompleteBoxIou(Read(boxesA, n, 4), Read(boxesB, m, 4)), output));

    public Task BoxAreaAsync(IGpuBuffer boxes, IGpuBuffer output, int n)
        => Run(() =>
        {
            float[] b = Data(boxes), o = Data(output);
            for (int i = 0; i < n; i++) o[i] = (b[i * 4 + 2] - b[i * 4]) * (b[i * 4 + 3] - b[i * 4 + 1]);
        });

    public Task BoxConvertAsync(IGpuBuffer boxes, IGpuBuffer output, int n, int fromFormat, int toFormat)
        => Run(() => Write(Reference.BoxConvert(Read(boxes, n, 4), (BoxFormat)fromFormat, (BoxFormat)toFormat), output));

    public Task IouFamilyBackwardAsync(IGpuBuffer gradOutput, IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer gradA,
        IGpuBuffer gradB, int n, int m, int variant)
        => Run(() =>
        {
            Tensor<float> go = Read(gradOutput, n, m), a = Read(boxesA, n, 4), b = Read(boxesB, m, 4);
            var (ga, gb) = variant switch
            {
                0 => Reference.BoxIouBackward(go, a, b),
                1 => Reference.GeneralizedBoxIouBackward(go, a, b),
                2 => Reference.DistanceBoxIouBackward(go, a, b),
                _ => Reference.CompleteBoxIouBackward(go, a, b),
            };
            Write(ga, gradA);
            Write(gb, gradB);
        });

    public Task RoIAlignAsync(IGpuBuffer input, IGpuBuffer boxes, IGpuBuffer output, int N, int C, int H, int W, int K,
        int outH, int outW, float spatialScale, int samplingRatio, bool aligned)
        => Run(() => Write(Reference.RoIAlign(Read(input, N, C, H, W), Read(boxes, K, 5), outH, outW, spatialScale, samplingRatio,
            aligned), output));

    public Task RoIPoolAsync(IGpuBuffer input, IGpuBuffer boxes, IGpuBuffer output, int N, int C, int H, int W, int K,
        int outH, int outW, float spatialScale)
        => Run(() => Write(Reference.RoIPool(Read(input, N, C, H, W), Read(boxes, K, 5), outH, outW, spatialScale), output));

    public Task PsRoIAlignAsync(IGpuBuffer input, IGpuBuffer boxes, IGpuBuffer output, int N, int C, int H, int W, int K,
        int outH, int outW, int outputChannels, float spatialScale, int samplingRatio)
        => Run(() => Write(Reference.PsRoIAlign(Read(input, N, C, H, W), Read(boxes, K, 5), outH, outW, outputChannels,
            spatialScale, samplingRatio), output));

    public Task PsRoIPoolAsync(IGpuBuffer input, IGpuBuffer boxes, IGpuBuffer output, int N, int C, int H, int W, int K,
        int outH, int outW, int outputChannels, float spatialScale)
        => Run(() => Write(Reference.PsRoIPool(Read(input, N, C, H, W), Read(boxes, K, 5), outH, outW, outputChannels,
            spatialScale), output));

    public Task AmplitudeToDBAsync(IGpuBuffer input, IGpuBuffer output, int length, float minAmplitude, float topDb, bool clipTopDb)
        => Run(() =>
        {
            float[] x = Data(input), o = Data(output);
            for (int i = 0; i < length; i++)
            {
                float db = 20f * MathF.Log10(MathF.Max(x[i], minAmplitude));
                o[i] = clipTopDb && db < topDb ? topDb : db;
            }
        });

    public Task MuLawEncodingAsync(IGpuBuffer input, IGpuBuffer output, int length, int qc)
        => Run(() =>
        {
            float[] x = Data(input), o = Data(output);
            double mu = qc - 1;
            for (int i = 0; i < length; i++)
            {
                double v = Math.Max(-1.0, Math.Min(1.0, x[i]));
                double y = Math.Sign(v) * Math.Log(1 + mu * Math.Abs(v)) / Math.Log(1 + mu);
                o[i] = (float)Math.Max(0, Math.Min(mu, Math.Floor((y + 1) * 0.5 * mu + 0.5)));
            }
        });

    public Task MuLawDecodingAsync(IGpuBuffer input, IGpuBuffer output, int length, int qc)
        => Run(() =>
        {
            // The codes come from AllocateIntBuffer (the ShapeIndex part of this fake): an Int32 host buffer.
            int[] codes = Ints(input);
            float[] o = Data(output);
            double mu = qc - 1;
            for (int i = 0; i < length; i++)
            {
                double y = codes[i] / mu * 2 - 1;
                o[i] = (float)(Math.Sign(y) * (Math.Pow(1 + mu, Math.Abs(y)) - 1) / mu);
            }
        });

    public Task ComputeDeltasAsync(IGpuBuffer input, IGpuBuffer output, int leading, int timeAxis, int winLength)
        => Run(() => Write(Reference.ComputeDeltas(Read(input, leading, timeAxis), winLength), output));

    public Task ResampleAsync(IGpuBuffer input, IGpuBuffer output, int leading, int inLen, int outLen, int up, int down, int halfWidth)
        => Run(() =>
        {
            // up/down are coprime, so the reference reduces them to themselves and builds the same filter.
            var result = Reference.Resample(Read(input, leading, inLen), down, up);
            Assert.Equal(new[] { leading, outLen }, result.Shape.ToArray());
            Assert.Equal(Math.Max(8, Math.Min(256, up * 8)), halfWidth);
            Write(result, output);
        });
}

internal sealed partial class CountingAsyncEngine
{
    public ValueTask<Tensor<T>> InterpolateAsync<T>(Tensor<T> input, int[] sizes, InterpolateMode mode, bool alignCorners = false, CancellationToken ct = default)
        => Next().InterpolateAsync(input, sizes, mode, alignCorners, ct);
    public ValueTask<Tensor<T>> GridSampleAsync<T>(Tensor<T> input, Tensor<T> grid, CancellationToken ct = default)
        => Next().GridSampleAsync(input, grid, ct);
    public ValueTask<Tensor<T>> GridSampleAsync<T>(Tensor<T> input, Tensor<T> grid, GridSampleMode mode, GridSamplePadding padding, bool alignCorners, CancellationToken ct = default)
        => Next().GridSampleAsync(input, grid, mode, padding, alignCorners, ct);
    public ValueTask<Tensor<T>> GridSampleBackwardInputAsync<T>(Tensor<T> gradOutput, Tensor<T> grid, int[] inputShape, CancellationToken ct = default)
        => Next().GridSampleBackwardInputAsync(gradOutput, grid, inputShape, ct);
    public ValueTask<Tensor<T>> GridSampleBackwardInputAsync<T>(Tensor<T> gradOutput, Tensor<T> grid, int[] inputShape, GridSampleMode mode, GridSamplePadding padding, bool alignCorners, CancellationToken ct = default)
        => Next().GridSampleBackwardInputAsync(gradOutput, grid, inputShape, mode, padding, alignCorners, ct);
    public ValueTask<Tensor<T>> GridSampleBackwardGridAsync<T>(Tensor<T> gradOutput, Tensor<T> input, Tensor<T> grid, CancellationToken ct = default)
        => Next().GridSampleBackwardGridAsync(gradOutput, input, grid, ct);
    public ValueTask<Tensor<T>> GridSampleBackwardGridAsync<T>(Tensor<T> gradOutput, Tensor<T> input, Tensor<T> grid, GridSampleMode mode, GridSamplePadding padding, bool alignCorners, CancellationToken ct = default)
        => Next().GridSampleBackwardGridAsync(gradOutput, input, grid, mode, padding, alignCorners, ct);
    public ValueTask<Tensor<T>> AffineGrid3DAsync<T>(Tensor<T> theta, int outputDepth, int outputHeight, int outputWidth, bool alignCorners = false, CancellationToken ct = default)
        => Next().AffineGrid3DAsync(theta, outputDepth, outputHeight, outputWidth, alignCorners, ct);
    public ValueTask<Tensor<T>> BoxIouAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken ct = default) => Next().BoxIouAsync(a, b, ct);
    public ValueTask<Tensor<T>> GeneralizedBoxIouAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken ct = default) => Next().GeneralizedBoxIouAsync(a, b, ct);
    public ValueTask<Tensor<T>> DistanceBoxIouAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken ct = default) => Next().DistanceBoxIouAsync(a, b, ct);
    public ValueTask<Tensor<T>> CompleteBoxIouAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken ct = default) => Next().CompleteBoxIouAsync(a, b, ct);
    public ValueTask<(Tensor<T> gradA, Tensor<T> gradB)> BoxIouBackwardAsync<T>(Tensor<T> g, Tensor<T> a, Tensor<T> b, CancellationToken ct = default)
        => Next().BoxIouBackwardAsync(g, a, b, ct);
    public ValueTask<(Tensor<T> gradA, Tensor<T> gradB)> GeneralizedBoxIouBackwardAsync<T>(Tensor<T> g, Tensor<T> a, Tensor<T> b, CancellationToken ct = default)
        => Next().GeneralizedBoxIouBackwardAsync(g, a, b, ct);
    public ValueTask<(Tensor<T> gradA, Tensor<T> gradB)> DistanceBoxIouBackwardAsync<T>(Tensor<T> g, Tensor<T> a, Tensor<T> b, CancellationToken ct = default)
        => Next().DistanceBoxIouBackwardAsync(g, a, b, ct);
    public ValueTask<(Tensor<T> gradA, Tensor<T> gradB)> CompleteBoxIouBackwardAsync<T>(Tensor<T> g, Tensor<T> a, Tensor<T> b, CancellationToken ct = default)
        => Next().CompleteBoxIouBackwardAsync(g, a, b, ct);
    public ValueTask<Tensor<T>> BoxAreaAsync<T>(Tensor<T> boxes, CancellationToken ct = default) => Next().BoxAreaAsync(boxes, ct);
    public ValueTask<Tensor<T>> BoxConvertAsync<T>(Tensor<T> boxes, BoxFormat from, BoxFormat to, CancellationToken ct = default)
        => Next().BoxConvertAsync(boxes, from, to, ct);
    public ValueTask<Tensor<T>> RoIAlignAsync<T>(Tensor<T> input, Tensor<T> boxes, int outputHeight, int outputWidth, float spatialScale, int samplingRatio, bool aligned, CancellationToken ct = default)
        => Next().RoIAlignAsync(input, boxes, outputHeight, outputWidth, spatialScale, samplingRatio, aligned, ct);
    public ValueTask<Tensor<T>> RoIPoolAsync<T>(Tensor<T> input, Tensor<T> boxes, int outputHeight, int outputWidth, float spatialScale, CancellationToken ct = default)
        => Next().RoIPoolAsync(input, boxes, outputHeight, outputWidth, spatialScale, ct);
    public ValueTask<Tensor<T>> PsRoIAlignAsync<T>(Tensor<T> input, Tensor<T> boxes, int outputHeight, int outputWidth, int outputChannels, float spatialScale, int samplingRatio, CancellationToken ct = default)
        => Next().PsRoIAlignAsync(input, boxes, outputHeight, outputWidth, outputChannels, spatialScale, samplingRatio, ct);
    public ValueTask<Tensor<T>> PsRoIPoolAsync<T>(Tensor<T> input, Tensor<T> boxes, int outputHeight, int outputWidth, int outputChannels, float spatialScale, CancellationToken ct = default)
        => Next().PsRoIPoolAsync(input, boxes, outputHeight, outputWidth, outputChannels, spatialScale, ct);
    public ValueTask<Tensor<T>> AmplitudeToDBAsync<T>(Tensor<T> input, float minAmplitude = 1e-10f, float? topDb = null, CancellationToken ct = default)
        => Next().AmplitudeToDBAsync(input, minAmplitude, topDb, ct);
    public ValueTask<Tensor<int>> MuLawEncodingAsync<T>(Tensor<T> input, int quantizationChannels = 256, CancellationToken ct = default)
        => Next().MuLawEncodingAsync(input, quantizationChannels, ct);
    public ValueTask<Tensor<T>> MuLawDecodingAsync<T>(Tensor<int> input, int quantizationChannels = 256, CancellationToken ct = default)
        => Next().MuLawDecodingAsync<T>(input, quantizationChannels, ct);
    public ValueTask<Tensor<T>> ComputeDeltasAsync<T>(Tensor<T> input, int winLength = 5, CancellationToken ct = default)
        => Next().ComputeDeltasAsync(input, winLength, ct);
    public ValueTask<Tensor<T>> ResampleAsync<T>(Tensor<T> waveform, int origRate, int newRate, CancellationToken ct = default)
        => Next().ResampleAsync(waveform, origRate, newRate, ct);
}

#if NET7_0_OR_GREATER
internal sealed partial class CountingAwaitableBackend
{

    public Task Interpolate2DAsync(IGpuBuffer input, IGpuBuffer output, int N, int C, int Hin, int Win, int Hout, int Wout, int mode, bool alignCorners)
        => Count(_inner.Interpolate2DAsync(input, output, N, C, Hin, Win, Hout, Wout, mode, alignCorners));
    public Task GridSample2DAsync(IGpuBuffer input, IGpuBuffer grid, IGpuBuffer output, int N, int H, int W, int C, int outH, int outW, int mode, int padding, bool alignCorners)
        => Count(_inner.GridSample2DAsync(input, grid, output, N, H, W, C, outH, outW, mode, padding, alignCorners));
    public Task GridSample2DBackwardInputAsync(IGpuBuffer gradOutput, IGpuBuffer grid, IGpuBuffer gradInput, int N, int H, int W, int C, int outH, int outW, int mode, int padding, bool alignCorners)
        => Count(_inner.GridSample2DBackwardInputAsync(gradOutput, grid, gradInput, N, H, W, C, outH, outW, mode, padding, alignCorners));
    public Task GridSample2DBackwardGridAsync(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer grid, IGpuBuffer gradGrid, int N, int H, int W, int C, int outH, int outW, int mode, int padding, bool alignCorners)
        => Count(_inner.GridSample2DBackwardGridAsync(gradOutput, input, grid, gradGrid, N, H, W, C, outH, outW, mode, padding, alignCorners));
    public Task AffineGrid3DAsync(IGpuBuffer theta, IGpuBuffer grid, int N, int D, int H, int W, bool alignCorners)
        => Count(_inner.AffineGrid3DAsync(theta, grid, N, D, H, W, alignCorners));
    public Task BoxIouAsync(IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer output, int n, int m) => Count(_inner.BoxIouAsync(boxesA, boxesB, output, n, m));
    public Task GeneralizedBoxIouAsync(IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer output, int n, int m) => Count(_inner.GeneralizedBoxIouAsync(boxesA, boxesB, output, n, m));
    public Task DistanceBoxIouAsync(IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer output, int n, int m) => Count(_inner.DistanceBoxIouAsync(boxesA, boxesB, output, n, m));
    public Task CompleteBoxIouAsync(IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer output, int n, int m) => Count(_inner.CompleteBoxIouAsync(boxesA, boxesB, output, n, m));
    public Task BoxAreaAsync(IGpuBuffer boxes, IGpuBuffer output, int n) => Count(_inner.BoxAreaAsync(boxes, output, n));
    public Task BoxConvertAsync(IGpuBuffer boxes, IGpuBuffer output, int n, int fromFormat, int toFormat) => Count(_inner.BoxConvertAsync(boxes, output, n, fromFormat, toFormat));
    public Task IouFamilyBackwardAsync(IGpuBuffer gradOutput, IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer gradA, IGpuBuffer gradB, int n, int m, int variant)
        => Count(_inner.IouFamilyBackwardAsync(gradOutput, boxesA, boxesB, gradA, gradB, n, m, variant));
    public Task RoIAlignAsync(IGpuBuffer input, IGpuBuffer boxes, IGpuBuffer output, int N, int C, int H, int W, int K, int outH, int outW, float spatialScale, int samplingRatio, bool aligned)
        => Count(_inner.RoIAlignAsync(input, boxes, output, N, C, H, W, K, outH, outW, spatialScale, samplingRatio, aligned));
    public Task RoIPoolAsync(IGpuBuffer input, IGpuBuffer boxes, IGpuBuffer output, int N, int C, int H, int W, int K, int outH, int outW, float spatialScale)
        => Count(_inner.RoIPoolAsync(input, boxes, output, N, C, H, W, K, outH, outW, spatialScale));
    public Task PsRoIAlignAsync(IGpuBuffer input, IGpuBuffer boxes, IGpuBuffer output, int N, int C, int H, int W, int K, int outH, int outW, int outputChannels, float spatialScale, int samplingRatio)
        => Count(_inner.PsRoIAlignAsync(input, boxes, output, N, C, H, W, K, outH, outW, outputChannels, spatialScale, samplingRatio));
    public Task PsRoIPoolAsync(IGpuBuffer input, IGpuBuffer boxes, IGpuBuffer output, int N, int C, int H, int W, int K, int outH, int outW, int outputChannels, float spatialScale)
        => Count(_inner.PsRoIPoolAsync(input, boxes, output, N, C, H, W, K, outH, outW, outputChannels, spatialScale));
    public Task AmplitudeToDBAsync(IGpuBuffer input, IGpuBuffer output, int length, float minAmplitude, float topDb, bool clipTopDb)
        => Count(_inner.AmplitudeToDBAsync(input, output, length, minAmplitude, topDb, clipTopDb));
    public Task MuLawEncodingAsync(IGpuBuffer input, IGpuBuffer output, int length, int qc) => Count(_inner.MuLawEncodingAsync(input, output, length, qc));
    public Task MuLawDecodingAsync(IGpuBuffer input, IGpuBuffer output, int length, int qc) => Count(_inner.MuLawDecodingAsync(input, output, length, qc));
    public Task ComputeDeltasAsync(IGpuBuffer input, IGpuBuffer output, int leading, int timeAxis, int winLength)
        => Count(_inner.ComputeDeltasAsync(input, output, leading, timeAxis, winLength));
    public Task ResampleAsync(IGpuBuffer input, IGpuBuffer output, int leading, int inLen, int outLen, int up, int down, int halfWidth)
        => Count(_inner.ResampleAsync(input, output, leading, inLen, outLen, up, down, halfWidth));
}
#endif
