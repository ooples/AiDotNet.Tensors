using System;
using System.Collections.Generic;
using System.Diagnostics;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

[Collection("DirectGpuSerial")]
public sealed class GpuGeneralAndServingWave15Tests : IClassFixture<DirectGpuTensorEngineTestFixture>
{
    private readonly DirectGpuTensorEngineTestFixture _fixture;
    private readonly ITestOutputHelper _output;

    public GpuGeneralAndServingWave15Tests(DirectGpuTensorEngineTestFixture fixture, ITestOutputHelper output)
    {
        _fixture = fixture;
        _output = output;
    }

    private DirectGpuTensorEngine RequireGpu()
    {
        Skip.If(!_fixture.IsAvailable || _fixture.Engine is null, "No DirectGpu backend available.");
        var gpu = _fixture.Engine;
        if (gpu is null) throw new SkipException("No DirectGpu backend available.");
        return gpu;
    }

    private static Tensor<float> RandomTensor(Random rng, int[] shape, float min = -1f, float max = 1f)
    {
        var t = new Tensor<float>(shape);
        var arr = t.GetDataArray();
        float span = max - min;
        for (int i = 0; i < arr.Length; i++)
            arr[i] = min + (float)rng.NextDouble() * span;
        return t;
    }

    private static void AssertClose(Tensor<float> expected, Tensor<float> actual, float absTol, string label)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var e = expected.ToArray();
        var a = actual.ToArray();
        for (int i = 0; i < e.Length; i++)
        {
            float diff = MathF.Abs(e[i] - a[i]);
            if (diff > absTol || float.IsNaN(a[i]))
                Assert.Fail($"{label} mismatch at [{i}]: expected {e[i]}, actual {a[i]}, diff {diff} > {absTol}.");
        }
    }

    private static void AssertCloseDouble(Tensor<double> expected, Tensor<double> actual, double absTol, string label)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var e = expected.ToArray();
        var a = actual.ToArray();
        for (int i = 0; i < e.Length; i++)
        {
            double diff = Math.Abs(e[i] - a[i]);
            if (diff > absTol || double.IsNaN(a[i]))
                Assert.Fail($"{label} mismatch at [{i}]: expected {e[i]}, actual {a[i]}, diff {diff} > {absTol}.");
        }
    }

    private static void AssertResident<T>(Tensor<T> tensor, string label)
    {
        Assert.True(tensor.IsGpuResident || tensor.HasPendingGpuData, $"{label} was not kept GPU-resident.");
    }

    [SkippableFact]
    public void ChannelBiasLeakyInference_StaysResident_ZeroReadbacks_MatchesCpu()
    {
        var gpu = RequireGpu();
        using (gpu.EnterGpuOp())
        {
            Skip.If(gpu.GetBackend() is not IChannelBiasLeakyBackend, "Backend lacks IChannelBiasLeakyBackend.");
        }
        Skip.If(!DirectGpuEngineOptions.InferenceChannelBiasLeakyFusion, "InferenceChannelBiasLeakyFusion disabled.");

        var rng = new Random(1501);
        const int batch = 2, channels = 8, height = 6, width = 6;
        const float alpha = 0.2f;
        var input = RandomTensor(rng, new[] { batch, channels, height, width }, -1.5f, 1.5f);
        var bias = RandomTensor(rng, new[] { channels }, -0.5f, 0.5f);

        var expected = new Tensor<float>(new[] { batch, channels, height, width });
        var inArr = input.ToArray();
        var bArr = bias.ToArray();
        var expArr = expected.GetDataArray();
        int spatial = height * width;
        for (int n = 0; n < batch; n++)
        for (int c = 0; c < channels; c++)
        for (int s = 0; s < spatial; s++)
        {
            int idx = (n * channels + c) * spatial + s;
            float v = inArr[idx] + bArr[c];
            expArr[idx] = v >= 0f ? v : v * alpha;
        }

        // Warmup
        Assert.True(gpu.TryChannelBiasLeakyInference(input, bias, alpha, out var warm));
        warm?.Dispose();

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;
        Tensor<float>? output = null;
        long readbacks;
        IReadOnlyList<string> fallbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            bool ok = gpu.TryChannelBiasLeakyInference(input, bias, alpha, out output);
            sw.Stop();
            Assert.True(ok);
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        Assert.NotNull(output);
        if (output is null) return;
        try
        {
            _output.WriteLine($"ChannelBiasLeakyInference: {sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
            Assert.Equal(0L, readbacks);
            Assert.Empty(fallbacks);
            AssertResident(output, "ChannelBiasLeaky output");
            AssertClose(expected, output, 1e-5f, "ChannelBiasLeakyInference");
        }
        finally
        {
            output.Dispose();
        }
    }

    [SkippableFact]
    public void ChannelBiasResidualInference_BothModes_StayResident_ZeroReadbacks_MatchesCpu()
    {
        var gpu = RequireGpu();
        using (gpu.EnterGpuOp())
        {
            Skip.If(gpu.GetBackend() is not IChannelBiasResidualBackend, "Backend lacks IChannelBiasResidualBackend.");
        }
        Skip.If(!DirectGpuEngineOptions.InferenceChannelBiasResidualFusion, "InferenceChannelBiasResidualFusion disabled.");

        var rng = new Random(1502);
        const int batch = 2, channels = 6, height = 5, width = 5;
        const float alpha = 0.1f;
        var input = RandomTensor(rng, new[] { batch, channels, height, width }, -1.5f, 1.5f);
        var bias = RandomTensor(rng, new[] { channels }, -0.4f, 0.4f);
        var residual = RandomTensor(rng, new[] { batch, channels, height, width }, -1.0f, 1.0f);

        var expectedSum = new Tensor<float>(new[] { batch, channels, height, width });
        var expectedAct = new Tensor<float>(new[] { batch, channels, height, width });
        var inArr = input.ToArray();
        var bArr = bias.ToArray();
        var resArr = residual.ToArray();
        var sumArr = expectedSum.GetDataArray();
        var actArr = expectedAct.GetDataArray();
        int spatial = height * width;
        for (int n = 0; n < batch; n++)
        for (int c = 0; c < channels; c++)
        for (int s = 0; s < spatial; s++)
        {
            int idx = (n * channels + c) * spatial + s;
            float v = inArr[idx] + bArr[c] + resArr[idx];
            sumArr[idx] = v;
            actArr[idx] = v >= 0f ? v : v * alpha;
        }

        // Warmup
        Assert.True(gpu.TryChannelBiasResidualInference(input, bias, residual, alpha, writeActivation: false, out var w0, out var wa0));
        w0?.Dispose();
        wa0?.Dispose();
        Assert.True(gpu.TryChannelBiasResidualInference(input, bias, residual, alpha, writeActivation: true, out var w1, out var wa1));
        w1?.Dispose();
        wa1?.Dispose();

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;
        Tensor<float>? sumOnly = null, sumBoth = null, actBoth = null;
        long readbacks;
        IReadOnlyList<string> fallbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            Assert.True(gpu.TryChannelBiasResidualInference(input, bias, residual, alpha, writeActivation: false, out sumOnly, out var noneAct));
            Assert.Null(noneAct);
            Assert.True(gpu.TryChannelBiasResidualInference(input, bias, residual, alpha, writeActivation: true, out sumBoth, out actBoth));
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        try
        {
            Assert.NotNull(sumOnly);
            Assert.NotNull(sumBoth);
            Assert.NotNull(actBoth);
            if (sumOnly is null || sumBoth is null || actBoth is null) return;
            _output.WriteLine($"ChannelBiasResidualInference: {sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
            Assert.Equal(0L, readbacks);
            Assert.Empty(fallbacks);
            AssertResident(sumOnly, "sumOnly");
            AssertResident(sumBoth, "sumBoth");
            AssertResident(actBoth, "actBoth");
            AssertClose(expectedSum, sumOnly, 1e-5f, "ChannelBiasResidual sumOnly");
            AssertClose(expectedSum, sumBoth, 1e-5f, "ChannelBiasResidual sumBoth");
            AssertClose(expectedAct, actBoth, 1e-5f, "ChannelBiasResidual actBoth");
        }
        finally
        {
            sumOnly?.Dispose();
            sumBoth?.Dispose();
            actBoth?.Dispose();
        }
    }

    [SkippableFact]
    public void ShortcutPair_StaysResident_ZeroReadbacks_MatchesCpu()
    {
        var gpu = RequireGpu();
        var inputShape = new[] { 2, 4, 8, 8 };
        var k3Shape = new[] { 8, 4, 3, 3 };
        var k1Shape = new[] { 8, 4, 1, 1 };
        const int outH = 4, outW = 4;
        Skip.If(!gpu.SupportsConv2DBackwardInputShortcutPair(inputShape, k3Shape, k1Shape, outH, outW),
            "Backend does not support Conv2DBackwardInputShortcutPair.");

        var rng = new Random(1503);
        var dy3 = RandomTensor(rng, new[] { 2, 8, outH, outW }, -0.5f, 0.5f);
        var w3 = RandomTensor(rng, k3Shape, -0.5f, 0.5f);
        var dy1 = RandomTensor(rng, new[] { 2, 8, outH, outW }, -0.5f, 0.5f);
        var w1 = RandomTensor(rng, k1Shape, -0.5f, 0.5f);

        var cpu = new CpuEngine();
        var ref3 = cpu.Conv2DBackwardInput(dy3, w3, inputShape, stride: new[] { 2, 2 }, padding: new[] { 1, 1 }, dilation: new[] { 1, 1 });
        var ref1 = cpu.Conv2DBackwardInput(dy1, w1, inputShape, stride: new[] { 2, 2 }, padding: new[] { 0, 0 }, dilation: new[] { 1, 1 });
        var expected = cpu.TensorAdd(ref3, ref1);

        var warm = gpu.TryConv2DBackwardInputShortcutPair(dy3, w3, dy1, w1, inputShape);
        warm?.Dispose();

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;
        Tensor<float>? actual = null;
        long readbacks;
        IReadOnlyList<string> fallbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            actual = gpu.TryConv2DBackwardInputShortcutPair(dy3, w3, dy1, w1, inputShape);
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        Assert.NotNull(actual);
        if (actual is null) return;
        try
        {
            _output.WriteLine($"ShortcutPair: {sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
            Assert.Equal(0L, readbacks);
            Assert.Empty(fallbacks);
            AssertResident(actual, "ShortcutPair output");
            AssertClose(expected, actual, 1e-4f, "ShortcutPair");
        }
        finally
        {
            actual.Dispose();
        }
    }

    [SkippableFact]
    public void DataTransform_RngGatherLinearFilter_StayResident_ZeroReadbacks_MatchesCpu()
    {
        var gpu = RequireGpu();
        using (gpu.EnterGpuOp())
        {
            Skip.If(gpu.GetBackend() is not IDataTransformBackend, "Backend lacks IDataTransformBackend.");
        }

        var cpu = new CpuEngine();
        var variant = new BoxMullerVariant(BoxMullerFirstUniform.OneMinus, 0.0, BoxMullerSecondUniform.Raw, BoxMullerBranch.Cosine);
        var shape = new[] { 4, 16 };
        var probs = RandomTensor(new Random(1504), shape, 0.05f, 0.95f);

        var tableHost = RandomTensor(new Random(1505), new[] { 12, 8 }, -1f, 1f);
        var rows = new Tensor<long>(new long[] { 0, 5, 11, 2, 5, 1 }, new[] { 2, 3 });

        var b = new Tensor<float>(new float[] { 0.25f, 0.5f, 0.25f }, new[] { 3 });
        var a = new Tensor<float>(new float[] { 1.0f, -0.4f, 0.1f }, new[] { 3 });
        var x = RandomTensor(new Random(1506), new[] { 2, 24 }, -1f, 1f);
        var zi = RandomTensor(new Random(1507), new[] { 2, 2 }, -0.5f, 0.5f);

        // CPU references
        var refNorm = cpu.TensorTruncatedNormalFromRng<float>(new Random(1510), shape, variant, 0.5, 1.2, -1.5, 2.5);
        var refBern = cpu.TensorBernoulliFromRng(new Random(1511), probs, UniformDrawComparison.DrawBelowThreshold);
        var refGather = cpu.TensorGatherRows(tableHost, rows);
        var refFilter = cpu.TensorLinearFilter(b, a, x, zi: null);
        var refFilterZi = cpu.TensorLinearFilter(b, a, x, zi);

        // Move table onto GPU so TensorGatherRows takes the device path.
        var tableGpu = gpu.TensorAddScalar(tableHost, 0f);
        AssertResident(tableGpu, "tableGpu");

        // Warmup
        _ = gpu.TensorTruncatedNormalFromRng<float>(new Random(1510), shape, variant, 0.5, 1.2, -1.5, 2.5);
        _ = gpu.TensorBernoulliFromRng(new Random(1511), probs, UniformDrawComparison.DrawBelowThreshold);
        _ = gpu.TensorGatherRows(tableGpu, rows);
        _ = gpu.TensorLinearFilter(b, a, x, zi: null);
        _ = gpu.TensorLinearFilter(b, a, x, zi);

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;
        Tensor<float> norm, bern, gather, filter, filterZi;
        long readbacks;
        IReadOnlyList<string> fallbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            norm = gpu.TensorTruncatedNormalFromRng<float>(new Random(1510), shape, variant, 0.5, 1.2, -1.5, 2.5);
            bern = gpu.TensorBernoulliFromRng(new Random(1511), probs, UniformDrawComparison.DrawBelowThreshold);
            gather = gpu.TensorGatherRows(tableGpu, rows);
            filter = gpu.TensorLinearFilter(b, a, x, zi: null);
            filterZi = gpu.TensorLinearFilter(b, a, x, zi);
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"DataTransform (5 ops): {sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        Assert.Equal(0L, readbacks);
        Assert.Empty(fallbacks);
        AssertResident(norm, "TruncatedNormal");
        AssertResident(bern, "Bernoulli");
        AssertResident(gather, "GatherRows");
        AssertResident(filter, "LinearFilter");
        AssertResident(filterZi, "LinearFilter (zi)");

        AssertClose(refNorm, norm, 1e-4f, "TruncatedNormalFromRng");
        AssertClose(refBern, bern, 0f, "BernoulliFromRng");
        AssertClose(refGather, gather, 0f, "TensorGatherRows");
        AssertClose(refFilter, filter, 1e-4f, "TensorLinearFilter");
        AssertClose(refFilterZi, filterZi, 1e-4f, "TensorLinearFilter (zi)");
    }

    [SkippableFact]
    public void Float64Residency_MatMul_StaysResident_ZeroReadbacks_MatchesCpu()
    {
        var gpu = RequireGpu();
        using (gpu.EnterGpuOp())
        {
            var backend = gpu.GetBackend();
            Skip.If(backend is not IGpuFloat64MatrixMultiply { SupportsFloat64MatrixMultiply: true }
                || !backend.SupportsElementType(GpuElementType.Float64)
                || !GpuPrecisionPlanner.Float64DeviceRouteAllowed(backend),
                "Backend lacks Float64 matmul support.");
        }

        var rng = new Random(1520);
        const int m = 16, k = 12, n = 10;
        var a = new Tensor<double>(new[] { m, k });
        var b = new Tensor<double>(new[] { k, n });
        var aArr = a.GetDataArray();
        var bArr = b.GetDataArray();
        for (int i = 0; i < aArr.Length; i++) aArr[i] = rng.NextDouble() * 2.0 - 1.0;
        for (int i = 0; i < bArr.Length; i++) bArr[i] = rng.NextDouble() * 2.0 - 1.0;

        var cpu = new CpuEngine();
        var expected = cpu.TensorMatMul(a, b);

        bool? prevForce = DirectGpuTensorEngine.Float64MatMulForceDevice;
        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.Float64MatMulForceDevice = true;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;
        Tensor<double> actual;
        IReadOnlyList<string> fallbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            _ = gpu.TensorMatMul(a, b);
            GpuLaunchProbe.Reset();
            actual = gpu.TensorMatMul(a, b);
            sw.Stop();
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.Float64MatMulForceDevice = prevForce;
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"Float64Residency MatMul: {sw.Elapsed.TotalMilliseconds:F3} ms");
        Assert.Empty(fallbacks);
        Assert.True(gpu.IsTypedResident(actual), "Float64 MatMul output was not kept typed-resident.");
        AssertCloseDouble(expected, actual, 1e-12, "Float64 TensorMatMul");
    }

    [SkippableFact]
    public void IntegerResidency_AddNegateAndDivByZeroUnderStrictFallback_MatchesCpu()
    {
        var gpu = RequireGpu();
        using (gpu.EnterGpuOp())
        {
            var backend = gpu.GetBackend();
            Skip.If(backend is not IGpuIntegerElementwise elementwise
                || !backend.SupportsElementType(GpuElementType.Int32)
                || !elementwise.SupportsIntegerElementwise(GpuElementType.Int32),
                "Backend lacks Int32 elementwise support.");
        }

        const int length = DirectGpuTensorEngine.IntegerElementwiseMinLength; // 131072 ints = 512 KB
        var a = new Tensor<int>(new[] { length });
        var b = new Tensor<int>(new[] { length });
        var aArr = a.GetDataArray();
        var bArr = b.GetDataArray();
        for (int i = 0; i < length; i++)
        {
            aArr[i] = (i % 97) - 48;
            bArr[i] = (i % 53) - 26;
        }

        var cpu = new CpuEngine();
        var expectedAdd = cpu.TensorAdd(a, b);
        var expectedNeg = cpu.TensorNegate(a);

        // Register persistent so uploads <= downloads and device path is taken.
        gpu.RegisterPersistentTensor(a, PersistentTensorRole.Weights);
        gpu.RegisterPersistentTensor(b, PersistentTensorRole.Weights);

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;
        try
        {
            var add = gpu.TensorAdd(a, b);
            var neg = gpu.TensorNegate(a);
            Assert.True(gpu.IsTypedResident(add), "Int32 TensorAdd output was not kept typed-resident.");
            Assert.True(gpu.IsTypedResident(neg), "Int32 TensorNegate output was not kept typed-resident.");
            Assert.Equal(expectedAdd.ToArray(), add.ToArray());
            Assert.Equal(expectedNeg.ToArray(), neg.ToArray());

            // Division by zero must still raise DivideByZeroException (IntegerHostRaisesException must NOT be masked as a NotSupportedException fallback failure).
            var zero = new Tensor<int>(new[] { length });
            gpu.RegisterPersistentTensor(zero, PersistentTensorRole.Weights);
            try
            {
                Assert.Throws<DivideByZeroException>(() => gpu.TensorDivide(a, zero));
            }
            finally
            {
                gpu.UnregisterPersistentTensor(zero);
            }
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
            gpu.UnregisterPersistentTensor(a);
            gpu.UnregisterPersistentTensor(b);
        }
    }
}
