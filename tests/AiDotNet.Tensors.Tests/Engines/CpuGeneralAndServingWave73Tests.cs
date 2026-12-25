using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.BlasManaged;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Pure-CPU parity and regression tests for Wave 73 optimizations:
/// DynamicShape, StreamingRestoreBuffers, CpuEngine.GraphCapture,
/// BackgroundAutotuner/SightingTracker, CompiledBackwardGraph, and CpuEngine.GroupedConv2D.
/// </summary>
public sealed class CpuGeneralAndServingWave73Tests
{
    private sealed class TestCaptureCpuEngine : CpuEngine
    {
        public Tensor<float> CallCaptureInferenceKernel(Tensor<float>[] inputs, Func<IEngine, Tensor<float>> execute)
            => CaptureInferenceKernel(inputs, execute, "TestOp");

        public Tensor<float>[] CallCaptureInferenceKernelOutputs(Tensor<float>[] inputs, Func<IEngine, Tensor<float>[]> execute)
            => CaptureInferenceKernelOutputs(inputs, execute, "TestMultiOp");

        public void CallCaptureInferenceIntoKernel(Tensor<float> destination, Tensor<float>[] inputs, Action<IEngine, Tensor<float>> execute)
            => CaptureInferenceIntoKernel(destination, inputs, execute, "TestIntoOp");
    }

    [Fact]
    public void DynamicShape_FromFixed_ComputeSize_And_ToString_MatchExpected()
    {
        var fixedShape = DynamicShape.FromFixed(new[] { 4, 16, 8, 8 });
        Assert.Equal(4, fixedShape.Rank);
        Assert.False(fixedShape.HasSymbolicDims);
        Assert.Equal(4 * 16 * 8 * 8, fixedShape.ComputeSize(new Dictionary<string, int>()));
        Assert.Equal("[4, 16, 8, 8]", fixedShape.ToString());

        var emptyShape = DynamicShape.FromFixed(Array.Empty<int>());
        Assert.Equal(0, emptyShape.Rank);
        Assert.False(emptyShape.HasSymbolicDims);
        Assert.Equal(1, emptyShape.ComputeSize(new Dictionary<string, int>()));
        Assert.Equal("[]", emptyShape.ToString());

        var symShape = new DynamicShape(
            DynamicDim.Symbolic("batch"),
            DynamicDim.Fixed(32),
            DynamicDim.Symbolic("seq"));
        Assert.True(symShape.HasSymbolicDims);
        Assert.Equal("[batch, 32, seq]", symShape.ToString());

        var bindings = new Dictionary<string, int> { ["batch"] = 3, ["seq"] = 12 };
        Assert.Equal(3 * 32 * 12, symShape.ComputeSize(bindings));
        Assert.Equal(new[] { 3, 32, 12 }, symShape.Resolve(bindings));
        Assert.Equal(new[] { 3, 32, 12 }, symShape.TryResolve(bindings));
        Assert.Null(symShape.TryResolve(new Dictionary<string, int> { ["batch"] = 3 }));
        Assert.Throws<InvalidOperationException>(() => symShape.ComputeSize(new Dictionary<string, int> { ["batch"] = 3 }));
    }

    [Fact]
    public void StreamingRestoreBuffers_RentParkRelease_And_PruneFastPath()
    {
        StreamingRestoreBuffers<float>.Clear();
        try
        {
            var a1 = StreamingRestoreBuffers<float>.Rent(256, out bool recycled1);
            Assert.False(recycled1);
            Assert.Equal(256, a1.Length);

            var a2 = StreamingRestoreBuffers<float>.Rent(512, out bool recycled2);
            Assert.False(recycled2);

            StreamingRestoreBuffers<float>.Park(a1);
            StreamingRestoreBuffers<float>.Park(a2);
            StreamingRestoreBuffers<float>.ReleaseParked();

            // Trigger ReleaseParked again with another buffer so PruneCollected fast-path runs over live stacks.
            var a3 = StreamingRestoreBuffers<float>.Rent(128, out bool recycled3);
            Assert.False(recycled3);
            StreamingRestoreBuffers<float>.Park(a3);
            StreamingRestoreBuffers<float>.ReleaseParked();

            // Renting length 256 should recycle a1 (while a1 is kept alive by local ref until Park).
            var a1Again = StreamingRestoreBuffers<float>.Rent(256, out bool recycled1Again);
            Assert.True(recycled1Again);
            Assert.Same(a1, a1Again);

            GC.KeepAlive(a2);
            GC.KeepAlive(a3);
        }
        finally
        {
            StreamingRestoreBuffers<float>.Clear();
        }
    }

    [Fact]
    public void CpuEngine_GraphCapture_SingleMultiAndInto_ParityAndValidation()
    {
        var engine = new TestCaptureCpuEngine();
        var x = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f }, new[] { 2, 2 });
        var y = new Tensor<float>(new float[] { 5f, 6f, 7f, 8f }, new[] { 2, 2 });

        using (GraphMode.EnableInference())
        {
            var inputsWithNull = new Tensor<float>[2];
            inputsWithNull[0] = x;
            Assert.Throws<ArgumentException>(() =>
                engine.CallCaptureInferenceKernel(inputsWithNull, e => e.TensorAdd(x, y)));

            var single = engine.CallCaptureInferenceKernel(new[] { x, y }, e => e.TensorAdd(x, y));
            Assert.Equal(new[] { 6f, 8f, 10f, 12f }, single.ToArray());

            var multi = engine.CallCaptureInferenceKernelOutputs(
                new[] { x, y },
                e => new[] { e.TensorAdd(x, y), e.TensorSubtract(y, x) });
            Assert.Equal(2, multi.Length);
            Assert.Equal(new[] { 6f, 8f, 10f, 12f }, multi[0].ToArray());
            Assert.Equal(new[] { 4f, 4f, 4f, 4f }, multi[1].ToArray());
            var n0 = Assert.IsType<LazyNode<float>>(multi[0].LazySource);
            var n1 = Assert.IsType<LazyNode<float>>(multi[1].LazySource);
            Assert.Same(multi[0], n0.PrimaryOutput);
            Assert.Same(multi[0], n1.PrimaryOutput);

            var dest = new Tensor<float>(new[] { 2, 2 });
            engine.CallCaptureInferenceIntoKernel(dest, new[] { x, y }, (e, d) =>
            {
                var r = e.TensorMultiply(x, y);
                r.AsSpan().CopyTo(d.AsWritableSpan());
            });
            Assert.Equal(new[] { 5f, 12f, 21f, 32f }, dest.ToArray());
        }
    }

    [Fact]
    public void SightingTracker_And_BackgroundAutotuner_EvictionAndMeasureParity()
    {
        var tracker = new SightingTracker(capacity: 2);
        var s1 = new SightingTracker.ShapeId(16, 16, 16, false, false, false);
        var s2 = new SightingTracker.ShapeId(32, 16, 16, false, false, false);
        var s3 = new SightingTracker.ShapeId(16, 32, 16, false, false, false);

        // 1st sighting never measures; 2nd sighting triggers measurement and marks in-flight.
        Assert.False(tracker.RecordAndShouldMeasure(s1));
        Assert.True(tracker.RecordAndShouldMeasure(s1));
        Assert.False(tracker.RecordAndShouldMeasure(s1)); // already in-flight
        tracker.MarkDone(s1);
        Assert.True(tracker.RecordAndShouldMeasure(s1));
        tracker.MarkDone(s1);

        // Fill capacity and trigger LRU eviction + LinkedListNode reuse.
        Assert.False(tracker.RecordAndShouldMeasure(s2));
        Assert.False(tracker.RecordAndShouldMeasure(s3)); // evicts s1 (oldest)
        Assert.False(tracker.RecordAndShouldMeasure(s1)); // s1 was evicted so count restarts at 1

        // Synchronous measurement smoke test for both FP32 and FP64 small shapes.
        BackgroundAutotuner.MeasureNowForTest(new SightingTracker.ShapeId(16, 16, 16, false, false, false));
        BackgroundAutotuner.MeasureNowForTest(new SightingTracker.ShapeId(16, 16, 16, true, false, true));
    }

    [Fact]
    public void CompiledBackwardGraph_RepeatedExecute_MatchesAnalyticalGradients()
    {
        var engine = new CpuEngine();
        var x = new Tensor<float>(new float[] { 1.5f, -2.0f, 3.0f, 0.5f }, new[] { 2, 2 });
        var w = new Tensor<float>(new float[] { 2.0f, -1.0f, 0.5f, 4.0f }, new[] { 2, 2 });

        using var tape = new GradientTape<float>(new GradientTapeOptions { Persistent = true });
        var prod = engine.TensorMultiply(x, w);
        var shifted = engine.TensorAdd(prod, x);
        var loss = engine.ReduceSum(shifted, null, keepDims: false);

        var compiled = tape.CompileBackward(loss, new[] { x, w });
        Assert.True(compiled.ReachableEntryCount >= 3);

        // Execute 4 times to exercise cached _sourceSet, pooled indexedGrads, and reusable _intermediatesScratch.
        for (int iter = 0; iter < 4; iter++)
        {
            var grads = compiled.Execute();
            Assert.Equal(2, grads.Count);
            Assert.True(grads.TryGetValue(x, out var gx));
            Assert.True(grads.TryGetValue(w, out var gw));

            // d(x*w + x)/dx = w + 1; d(x*w + x)/dw = x
            var gxArr = gx.ToArray();
            var gwArr = gw.ToArray();
            var expectedGx = new float[] { 3.0f, 0.0f, 1.5f, 5.0f };
            var expectedGw = new float[] { 1.5f, -2.0f, 3.0f, 0.5f };
            for (int i = 0; i < 4; i++)
            {
                Assert.True(Math.Abs(gxArr[i] - expectedGx[i]) < 1e-5f, $"iter={iter} gx[{i}]={gxArr[i]} expected={expectedGx[i]}");
                Assert.True(Math.Abs(gwArr[i] - expectedGw[i]) < 1e-5f, $"iter={iter} gw[{i}]={gwArr[i]} expected={expectedGw[i]}");
            }
        }

        // Also test sources=null path with scalar loss.
        using var tape2 = new GradientTape<float>(new GradientTapeOptions { Persistent = true });
        var prod2 = engine.TensorMultiply(x, w);
        var loss2 = engine.ReduceSum(prod2, null, keepDims: false);
        var compiled2 = tape2.CompileBackward(loss2);
        var grads2 = compiled2.Execute();
        Assert.True(grads2.TryGetValue(x, out var gx2));
        Assert.Equal(w.ToArray(), gx2.ToArray());
    }

    [Theory]
    [InlineData(1, 4, 6, 7, 4, 3, 3, 1, 1, 1, 1, 1, 1, 2)]
    [InlineData(2, 8, 5, 6, 12, 3, 2, 2, 1, 1, 0, 1, 2, 4)]
    public void CpuEngine_GroupedConv2D_ForwardAndBackward_MatchReference(
        int batch, int inC, int inH, int inW, int outC,
        int kH, int kW, int sH, int sW, int pH, int pW, int dH, int dW, int groups)
    {
        var engine = new CpuEngine();
        var rng = new Random(12345 + groups);
        int ciPerGroup = inC / groups;
        int coPerGroup = outC / groups;

        var xData = new float[batch * inC * inH * inW];
        var wData = new float[outC * ciPerGroup * kH * kW];
        for (int i = 0; i < xData.Length; i++) xData[i] = (float)(rng.NextDouble() * 2 - 1);
        for (int i = 0; i < wData.Length; i++) wData[i] = (float)(rng.NextDouble() * 2 - 1);

        var input = new Tensor<float>(xData, new[] { batch, inC, inH, inW });
        var kernel = new Tensor<float>(wData, new[] { outC, ciPerGroup, kH, kW });
        var geom = GroupedConvolution.Validate(input, kernel, new[] { sH, sW }, new[] { pH, pW }, new[] { dH, dW }, groups);

        var output = new Tensor<float>(geom.OutputShape);
        engine.GroupedConv2DInto(output, input, kernel, in geom);

        // Reference forward
        var refOut = new float[output.Length];
        for (int n = 0; n < batch; n++)
            for (int g = 0; g < groups; g++)
                for (int oc = 0; oc < coPerGroup; oc++)
                    for (int oh = 0; oh < geom.OutHeight; oh++)
                        for (int ow = 0; ow < geom.OutWidth; ow++)
                        {
                            float sum = 0f;
                            for (int ic = 0; ic < ciPerGroup; ic++)
                                for (int kh = 0; kh < kH; kh++)
                                    for (int kw = 0; kw < kW; kw++)
                                    {
                                        int ih = oh * sH - pH + kh * dH;
                                        int iw = ow * sW - pW + kw * dW;
                                        if ((uint)ih >= (uint)inH || (uint)iw >= (uint)inW) continue;
                                        int xi = ((n * inC + g * ciPerGroup + ic) * inH + ih) * inW + iw;
                                        int wi = (((g * coPerGroup + oc) * ciPerGroup + ic) * kH + kh) * kW + kw;
                                        sum += xData[xi] * wData[wi];
                                    }
                            refOut[((n * outC + g * coPerGroup + oc) * geom.OutHeight + oh) * geom.OutWidth + ow] = sum;
                        }

        var actualOut = output.ToArray();
        for (int i = 0; i < refOut.Length; i++)
            Assert.True(Math.Abs(actualOut[i] - refOut[i]) < 1e-4f, $"fwd[{i}]={actualOut[i]} ref={refOut[i]}");

        // Backward parity (both dX and dW, accumulate=false)
        var dyData = new float[output.Length];
        for (int i = 0; i < dyData.Length; i++) dyData[i] = (float)(rng.NextDouble() * 2 - 1);
        var gradOutput = new Tensor<float>(dyData, geom.OutputShape);
        var gradInput = new Tensor<float>(geom.InputShape);
        var gradKernel = new Tensor<float>(geom.KernelShape);

        engine.GroupedConv2DBackwardInto(gradOutput, input, kernel, gradInput, gradKernel, in geom, addInput: false, addKernel: false);

        var refDx = new float[xData.Length];
        var refDw = new float[wData.Length];
        for (int n = 0; n < batch; n++)
            for (int g = 0; g < groups; g++)
                for (int oc = 0; oc < coPerGroup; oc++)
                    for (int oh = 0; oh < geom.OutHeight; oh++)
                        for (int ow = 0; ow < geom.OutWidth; ow++)
                        {
                            float dy = dyData[((n * outC + g * coPerGroup + oc) * geom.OutHeight + oh) * geom.OutWidth + ow];
                            for (int ic = 0; ic < ciPerGroup; ic++)
                                for (int kh = 0; kh < kH; kh++)
                                    for (int kw = 0; kw < kW; kw++)
                                    {
                                        int ih = oh * sH - pH + kh * dH;
                                        int iw = ow * sW - pW + kw * dW;
                                        if ((uint)ih >= (uint)inH || (uint)iw >= (uint)inW) continue;
                                        int xi = ((n * inC + g * ciPerGroup + ic) * inH + ih) * inW + iw;
                                        int wi = (((g * coPerGroup + oc) * ciPerGroup + ic) * kH + kh) * kW + kw;
                                        refDx[xi] += dy * wData[wi];
                                        refDw[wi] += dy * xData[xi];
                                    }
                        }

        var actualDx = gradInput.ToArray();
        var actualDw = gradKernel.ToArray();
        for (int i = 0; i < refDx.Length; i++)
            Assert.True(Math.Abs(actualDx[i] - refDx[i]) < 1e-4f, $"dx[{i}]={actualDx[i]} ref={refDx[i]}");
        for (int i = 0; i < refDw.Length; i++)
            Assert.True(Math.Abs(actualDw[i] - refDw[i]) < 1e-4f, $"dw[{i}]={actualDw[i]} ref={refDw[i]}");
    }
}
