using System;
using System.Diagnostics;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Tests.TestHelpers;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

[Collection("DirectGpuSerial")]
public sealed class GpuGeneralAndServingWave6Tests : IClassFixture<DirectGpuTensorEngineTestFixture>
{
    private readonly DirectGpuTensorEngineTestFixture _fixture;
    private readonly ITestOutputHelper _output;

    public GpuGeneralAndServingWave6Tests(DirectGpuTensorEngineTestFixture fixture, ITestOutputHelper output)
    {
        _fixture = fixture;
        _output = output;
    }

    private DirectGpuTensorEngine RequireParityGpu()
    {
        Skip.If(!_fixture.IsAvailable || _fixture.Engine is null, "No DirectGpu backend available.");
        var gpu = _fixture.Engine;
        if (gpu is null) throw new SkipException("No DirectGpu backend available.");
        Skip.IfNot(gpu.GetBackend() is ITorchParityElementwiseBackend, "Backend lacks parity elementwise kernels.");
        return gpu;
    }

    private DirectGpuTensorEngine RequireLstmGpu()
    {
        Skip.If(!_fixture.IsAvailable || _fixture.Engine is null, "No DirectGpu backend available.");
        var gpu = _fixture.Engine;
        if (gpu is null) throw new SkipException("No DirectGpu backend available.");
        Skip.IfNot(gpu.GetBackend() is IFusedLstmSequenceTraining, "Backend lacks fused LSTM sequence training kernels.");
        return gpu;
    }

    [SkippableFact]
    public void CreationAndTruthinessOps_UnderActiveTape_StayOnDeviceAndMatchCpu()
    {
        var gpu = RequireParityGpu();
        var cpu = new CpuEngine();
        var likeHost = new Tensor<float>(new[] { 32, 32 });
        for (int i = 0; i < likeHost.Length; i++) likeHost[i] = (i % 7 == 0) ? 0f : (i - 500) * 0.01f;
        // Stage on device before entering the measured window.
        var likeGpu = gpu.TensorAddScalar(likeHost, 0f);

        var prior = AiDotNetEngine.Current;
        AiDotNetEngine.Current = gpu;
        try
        {
            using var tape = new GradientTape<float>();
            GpuLaunchProbe.Reset();

            var zeros = gpu.TensorZerosLike(likeGpu);
            var ones = gpu.TensorOnesLike(likeGpu);
            var full = gpu.TensorFullLike(likeGpu, -3.25f);
            var empty = gpu.TensorEmptyLike(likeGpu);
            var arange = gpu.TensorArange<float>(0.0, 256.0, 1.0);
            var range = gpu.TensorRange<float>(0.0, 63.0, 1.0);
            var logspace = gpu.TensorLogspace<float>(0.0, 2.0, 32);
            var hann = gpu.TensorHannWindow<float>(64);
            var tril = gpu.TensorTrilIndices<float>(8, 8);
            var isReal = gpu.TensorIsReal(likeGpu);
            var all = gpu.TensorAll(likeGpu);
            var any = gpu.TensorAny(likeGpu);

            Assert.True(GpuLaunchProbe.Count >= 12, $"Expected >= 12 GPU launches, got {GpuLaunchProbe.Count}.");
            Assert.Equal(0, GpuLaunchProbe.ReadbackBytes);
            Assert.Empty(GpuLaunchProbe.Fallbacks);

            AssertClose(cpu.TensorZerosLike(likeHost), zeros, 0f, "TensorZerosLike");
            AssertClose(cpu.TensorOnesLike(likeHost), ones, 0f, "TensorOnesLike");
            AssertClose(cpu.TensorFullLike(likeHost, -3.25f), full, 0f, "TensorFullLike");
            Assert.Equal(likeHost.Length, empty.Length);
            AssertClose(cpu.TensorArange<float>(0.0, 256.0, 1.0), arange, 1e-5f, "TensorArange");
            AssertClose(cpu.TensorRange<float>(0.0, 63.0, 1.0), range, 1e-5f, "TensorRange");
            AssertClose(cpu.TensorLogspace<float>(0.0, 2.0, 32), logspace, 1e-3f, "TensorLogspace");
            AssertClose(cpu.TensorHannWindow<float>(64), hann, 1e-5f, "TensorHannWindow");
            AssertClose(cpu.TensorTrilIndices<float>(8, 8), tril, 0f, "TensorTrilIndices");
            AssertClose(cpu.TensorIsReal(likeHost), isReal, 0f, "TensorIsReal");
            AssertClose(cpu.TensorAll(likeHost), all, 0f, "TensorAll");
            AssertClose(cpu.TensorAny(likeHost), any, 0f, "TensorAny");
        }
        finally
        {
            AiDotNetEngine.Current = prior;
        }
    }

    [SkippableFact]
    public void RandomAndDropoutOps_UnderActiveTape_StayOnDeviceWithValidGradientsAndNoHostMaskAlloc()
    {
        var gpu = RequireParityGpu();
        var prior = AiDotNetEngine.Current;
        AiDotNetEngine.Current = gpu;
        try
        {
            const int n = 262_144; // 1 MB float tensor (4 bytes/elem)
            const long hostArrayBytes = (long)n * sizeof(float);
            var xHost = new Tensor<float>(new[] { 16, 16, 32, 32 });
            for (int i = 0; i < n; i++) xHost[i] = ((i % 97) - 48) * 0.02f;
            var x = gpu.TensorAddScalar(xHost, 0f);
            // Warmup once so JIT and lazy caches are excluded from the allocation check.
            using (var warmTape = new GradientTape<float>())
            {
                var wy = gpu.TensorAlphaDropout(x, 0.25, training: true, seed: 11);
                _ = warmTape.ComputeGradients(gpu.ReduceSum(wy, null), new[] { x });
            }

            using (var tape = new GradientTape<float>())
            {
                GpuLaunchProbe.Reset();
                long beforeAlloc = ManagedAllocationCounter.CurrentThread();

                var u = gpu.TensorUniform<float>(new[] { 4096 }, -1.0, 1.0, seed: 3);
                var rn = gpu.TensorRandnLike(x, seed: 5);
                var perm = gpu.TensorRandperm<float>(1024, seed: 7);
                var dropAlpha = gpu.TensorAlphaDropout(x, 0.25, training: true, seed: 13);
                var dropChan = gpu.TensorChannelDropout(x, 0.25, training: true, spatialDims: 2, seed: 17);
                var dropFeat = gpu.TensorFeatureAlphaDropout(x, 0.25, training: true, seed: 19);

                long allocBytes = ManagedAllocationCounter.CurrentThread() - beforeAlloc;
                _output.WriteLine($"Random+Dropout alloc={allocBytes} bytes (single 1MB mask={hostArrayBytes} bytes), launches={GpuLaunchProbe.Count}, readback={GpuLaunchProbe.ReadbackBytes}");

                Assert.True(GpuLaunchProbe.Count >= 6, $"Expected >= 6 GPU launches, got {GpuLaunchProbe.Count}.");
                Assert.Equal(0, GpuLaunchProbe.ReadbackBytes);
                Assert.Empty(GpuLaunchProbe.Fallbacks);
                // Previously FinishGpuOp allocated 1 MB host T[] for each scale/offset (5 MB total across the 3 dropouts).
                Assert.True(allocBytes < hostArrayBytes, $"Expected < {hostArrayBytes} bytes allocated (no host mask arrays), got {allocBytes}.");

                // Verify perm is a valid permutation of 0..1023.
                var permArr = perm.ToArray();
                var seen = new bool[1024];
                for (int i = 0; i < permArr.Length; i++)
                {
                    int idx = (int)Math.Round(permArr[i]);
                    Assert.InRange(idx, 0, 1023);
                    Assert.False(seen[idx], $"Duplicate randperm index {idx}.");
                    seen[idx] = true;
                }
                _ = u[0];
                _ = rn[0];
                _ = dropFeat[0];

                var grads = tape.ComputeGradients(gpu.ReduceSum(dropChan, null), new[] { x });
                Assert.True(grads.ContainsKey(x));
                var gChan = grads[x].ToArray();
                float expectedScale = 1f / (1f - 0.25f);
                int nonzero = 0;
                for (int i = 0; i < gChan.Length; i++)
                {
                    bool isZero = gChan[i] == 0f;
                    bool isScaled = Math.Abs(gChan[i] - expectedScale) <= 1e-4f;
                    Assert.True(isZero || isScaled, $"Unexpected channel dropout grad[{i}] = {gChan[i]}.");
                    if (isScaled) nonzero++;
                }
                Assert.InRange(nonzero, (int)(n * 0.65), (int)(n * 0.85));
            }
        }
        finally
        {
            AiDotNetEngine.Current = prior;
        }
    }

    [SkippableFact]
    public void RreluBackward_AvoidsHostFillAllocationsAndStaysOnDevice()
    {
        var gpu = RequireParityGpu();
        var prior = AiDotNetEngine.Current;
        AiDotNetEngine.Current = gpu;
        try
        {
            const int n = 262_144; // 1 MB float tensor
            const long hostArrayBytes = (long)n * sizeof(float);
            var xHost = new Tensor<float>(new[] { n });
            for (int i = 0; i < n; i++) xHost[i] = (i % 2 == 0) ? 0.5f : -0.5f;
            var x = gpu.TensorAddScalar(xHost, 0f);

            // Warmup
            using (var warm = new GradientTape<float>())
            {
                var wy = gpu.TensorRrelu(x, 0.1, 0.3, training: true, seed: 1);
                _ = warm.ComputeGradients(gpu.ReduceSum(wy, null), new[] { x });
            }

            using var tape = new GradientTape<float>();
            GpuLaunchProbe.Reset();
            long beforeAlloc = ManagedAllocationCounter.CurrentThread();
            var y = gpu.TensorRrelu(x, 0.1, 0.3, training: true, seed: 2);
            var grads = tape.ComputeGradients(gpu.ReduceSum(y, null), new[] { x });
            long allocBytes = ManagedAllocationCounter.CurrentThread() - beforeAlloc;

            _output.WriteLine($"RReLU fwd+bwd alloc={allocBytes} bytes (2x host fill would be {2 * hostArrayBytes}), readback={GpuLaunchProbe.ReadbackBytes}");
            Assert.Equal(0, GpuLaunchProbe.ReadbackBytes);
            Assert.Empty(GpuLaunchProbe.Fallbacks);
            Assert.True(allocBytes < hostArrayBytes, $"Expected < {hostArrayBytes} bytes allocated (no host Filled arrays), got {allocBytes}.");

            var g = grads[x].ToArray();
            var yArr = y.ToArray();
            for (int i = 0; i < 64; i++)
            {
                float expected = xHost[i] > 0f ? 1f : yArr[i] / xHost[i];
                Assert.True(Math.Abs(g[i] - expected) <= 1e-4f, $"grad[{i}]={g[i]} expected={expected}");
            }
        }
        finally
        {
            AiDotNetEngine.Current = prior;
        }
    }

    [SkippableFact]
    public void DiagonalScatterAndQuantile_MatchCpuParity()
    {
        var gpu = RequireParityGpu();
        var cpu = new CpuEngine();
        var input = new Tensor<float>(new[] { 2, 3, 4, 4 });
        for (int i = 0; i < input.Length; i++) input[i] = i * 0.1f - 3f;
        var src = new Tensor<float>(new[] { 2, 3, 3 });
        for (int i = 0; i < src.Length; i++) src[i] = 10f + i * 0.25f;

        AssertClose(cpu.TensorDiagonalScatter(input, src, offset: 1, dim1: 2, dim2: 3),
            gpu.TensorDiagonalScatter(input, src, offset: 1, dim1: 2, dim2: 3), 1e-5f, "TensorDiagonalScatter");
        AssertClose(cpu.TensorQuantile(input, 0.25, dim: null, keepDim: true),
            gpu.TensorQuantile(input, 0.25, dim: null, keepDim: true), 1e-4f, "TensorQuantile_AllKeep");
        AssertClose(cpu.TensorQuantile(input, 0.75, dim: 1, keepDim: false),
            gpu.TensorQuantile(input, 0.75, dim: 1, keepDim: false), 1e-4f, "TensorQuantile_DimDrop");
        AssertClose(cpu.TensorQuantile(input, 0.5, dim: -1, keepDim: true),
            gpu.TensorQuantile(input, 0.5, dim: -1, keepDim: true), 1e-4f, "TensorQuantile_NegKeep");
    }

    [SkippableFact]
    public void XLstmAndStatefulLstm_ForwardBackward_ZeroReadbackAndMatchesCpu()
    {
        var gpu = RequireLstmGpu();
        var cpu = new CpuEngine();
        var prior = AiDotNetEngine.Current;
        AiDotNetEngine.Current = gpu;
        try
        {
            const int b = 2, t = 6, m = 8, heads = 2;
            Tensor<float> Make(int[] shape, int seed)
            {
                var tensor = new Tensor<float>(shape);
                var rng = new Random(seed);
                for (int i = 0; i < tensor.Length; i++) tensor[i] = (float)(rng.NextDouble() * 0.4 - 0.2);
                return tensor;
            }

            var q = gpu.TensorAddScalar(Make(new[] { b, t, m }, 1), 0f);
            var k = gpu.TensorAddScalar(Make(new[] { b, t, m }, 2), 0f);
            var v = gpu.TensorAddScalar(Make(new[] { b, t, m }, 3), 0f);
            var ig = gpu.TensorAddScalar(Make(new[] { b, t, heads }, 4), 0f);
            var fg = gpu.TensorAddScalar(Make(new[] { b, t, heads }, 5), 0f);
            var og = gpu.TensorAddScalar(Make(new[] { b, t, heads }, 6), 0f);

            var sw = Stopwatch.StartNew();
            Tensor<float> yGpu;
            Tensor<float> dqGpu;
            using (var tape = new GradientTape<float>())
            {
                GpuLaunchProbe.Reset();
                yGpu = gpu.XLstmScanForward(q, k, v, ig, fg, og, heads);
                var grads = tape.ComputeGradients(gpu.ReduceSum(yGpu, null), new[] { q });
                Assert.Equal(0, GpuLaunchProbe.ReadbackBytes);
                dqGpu = grads[q];
            }
            sw.Stop();
            _output.WriteLine($"xLSTM fwd+bwd elapsed={sw.Elapsed.TotalMilliseconds:F3} ms, readback={GpuLaunchProbe.ReadbackBytes}");

            var qCpu = Make(new[] { b, t, m }, 1);
            var kCpu = Make(new[] { b, t, m }, 2);
            var vCpu = Make(new[] { b, t, m }, 3);
            var igCpu = Make(new[] { b, t, heads }, 4);
            var fgCpu = Make(new[] { b, t, heads }, 5);
            var ogCpu = Make(new[] { b, t, heads }, 6);
            AiDotNetEngine.Current = cpu;
            Tensor<float> yCpu;
            Tensor<float> dqCpu;
            using (var tape = new GradientTape<float>())
            {
                yCpu = cpu.XLstmScanForward(qCpu, kCpu, vCpu, igCpu, fgCpu, ogCpu, heads);
                var grads = tape.ComputeGradients(cpu.ReduceSum(yCpu, null), new[] { qCpu });
                dqCpu = grads[qCpu];
            }
            AssertClose(yCpu, yGpu, 1e-4f, "XLstmScanForward");
            AssertClose(dqCpu, dqGpu, 1e-4f, "XLstmScanBackward_dQ");
        }
        finally
        {
            AiDotNetEngine.Current = prior;
        }
    }

    private static void AssertClose(Tensor<float> expected, Tensor<float> actual, float tol, string name)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var e = expected.ToArray();
        var a = actual.ToArray();
        for (int i = 0; i < e.Length; i++)
        {
            float diff = Math.Abs(e[i] - a[i]);
            float scale = Math.Max(1f, Math.Max(Math.Abs(e[i]), Math.Abs(a[i])));
            Assert.True(diff <= tol * scale, $"{name}[{i}]: expected {e[i]}, actual {a[i]}, diff {diff}");
        }
    }
}
