using System;
using System.Diagnostics;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Ptx;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Tests.TestHelpers;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

[Collection("DirectGpuSerial")]
public sealed class GpuGeneralAndServingWave8Tests : IClassFixture<DirectGpuTensorEngineTestFixture>
{
    private readonly DirectGpuTensorEngineTestFixture _fixture;
    private readonly ITestOutputHelper _output;

    public GpuGeneralAndServingWave8Tests(DirectGpuTensorEngineTestFixture fixture, ITestOutputHelper output)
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

    private DirectGpuTensorEngine RequireBackend<TInterface>(string capabilityName)
    {
        var gpu = RequireGpu();
        Skip.IfNot(gpu.GetBackend() is TInterface, $"Backend lacks {capabilityName} capability.");
        return gpu;
    }

    private static void AssertClose(Tensor<float> expected, Tensor<float> actual, float absTol, string label)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var e = expected.GetDataArray();
        var a = actual.GetDataArray();
        for (int i = 0; i < e.Length; i++)
        {
            float diff = MathF.Abs(e[i] - a[i]);
            if (diff > absTol || float.IsNaN(a[i]) != float.IsNaN(e[i]))
            {
                Assert.Fail($"{label} mismatch at [{i}]: expected {e[i]}, actual {a[i]}, diff {diff} > {absTol}.");
            }
        }
    }

    private static void AssertResident<T>(Tensor<T> tensor, string label)
    {
        Assert.True(tensor.IsGpuResident || tensor.HasPendingGpuData, $"{label} was not kept GPU-resident.");
    }

    [SkippableFact]
    public void LinalgDecompositions_AvoidLohHostAlloc_StayOnDeviceAndMatchReconstruction()
    {
        var gpu = RequireBackend<ILinalgBackend>("ILinalgBackend");
        var backend = gpu.GetBackend();
        Skip.If(backend is not ILinalgBackend lin || !lin.LinalgKernelsReady, "Backend linalg kernels are not ready.");

        var rng = new Random(801);
        const int batch = 32;
        const int n = 32; // 32 * 32 * 32 = 32,768 floats = 128 KB per matrix tensor (LOH threshold is 85 KB)
        var rawHost = new Tensor<float>(new[] { batch, n, n });
        for (int i = 0; i < rawHost.Length; i++)
            rawHost[i] = (float)(rng.NextDouble() * 0.4 - 0.2);

        // Build SPD batch A = R * R^T + 10 * I on host so both Cholesky and Eigh are well-conditioned.
        var spdHost = new Tensor<float>(new[] { batch, n, n });
        var rawArr = rawHost.GetDataArray();
        var spdArr = spdHost.GetDataArray();
        for (int b = 0; b < batch; b++)
        {
            int off = b * n * n;
            for (int r = 0; r < n; r++)
            {
                for (int c = 0; c <= r; c++)
                {
                    float sum = 0f;
                    for (int k = 0; k < n; k++)
                        sum += rawArr[off + r * n + k] * rawArr[off + c * n + k];
                    if (r == c) sum += 10f;
                    spdArr[off + r * n + c] = sum;
                    spdArr[off + c * n + r] = sum;
                }
            }
        }

        var rawGpu = gpu.TensorAddScalar(rawHost, 0f);
        var spdGpu = gpu.TensorAddScalar(spdHost, 0f);

        // Warmup
        var warmChol = gpu.TryGpuCholesky(spdGpu, upper: false, readInfo: false);
        Skip.If(warmChol.Factor is null, "Backend declined TryGpuCholesky.");
        warmChol.Factor.Dispose();
        var warmQr = gpu.TryGpuQrReduced(rawGpu);
        Skip.If(warmQr.Q is null || warmQr.R is null, "Backend declined TryGpuQrReduced.");
        warmQr.Q.Dispose();
        warmQr.R.Dispose();
        var warmEigh = gpu.TryGpuEigh(spdGpu, upper: true);
        Skip.If(warmEigh.Eigenvalues is null || warmEigh.Eigenvectors is null, "Backend declined TryGpuEigh.");
        warmEigh.Eigenvalues.Dispose();
        warmEigh.Eigenvectors.Dispose();
        backend.Synchronize();

        // Measure Cholesky (readInfo: false, 128 KB), QR (128+128 KB = 256 KB), Eigh (4+128 KB = 132 KB) -> 516 KB prior host allocs.
        GpuLaunchProbe.Reset();
        long allocBefore = ManagedAllocationCounter.CurrentThread();
        var sw = Stopwatch.StartNew();
        var chol = gpu.TryGpuCholesky(spdGpu, upper: false, readInfo: false);
        var qr = gpu.TryGpuQrReduced(rawGpu);
        var eigh = gpu.TryGpuEigh(spdGpu, upper: true);
        sw.Stop();
        long allocBytes = ManagedAllocationCounter.CurrentThread() - allocBefore;
        long readbacks = GpuLaunchProbe.ReadbackBytes;
        string[] fallbacks = GpuLaunchProbe.Fallbacks;

        Assert.NotNull(chol.Factor);
        Assert.NotNull(qr.Q);
        Assert.NotNull(qr.R);
        Assert.NotNull(eigh.Eigenvalues);
        Assert.NotNull(eigh.Eigenvectors);

        var lFactor = chol.Factor;
        var qMat = qr.Q;
        var rMat = qr.R;
        var wVec = eigh.Eigenvalues;
        var vMat = eigh.Eigenvectors;

        AssertResident(lFactor, "TryGpuCholesky factor");
        AssertResident(qMat, "TryGpuQrReduced Q");
        AssertResident(rMat, "TryGpuQrReduced R");
        AssertResident(wVec, "TryGpuEigh eigenvalues");
        AssertResident(vMat, "TryGpuEigh eigenvectors");
        Assert.Equal(0, readbacks);
        Assert.Empty(fallbacks);
        Assert.True(allocBytes < 65536,
            $"Linalg suite allocated {allocBytes} B; expected < 65536 B (vs >= 528384 B eager host arrays prior).");

        // Verify numerical reconstruction on batch slice 0.
        var lArr = lFactor.GetDataArray();
        var qArr = qMat.GetDataArray();
        var rArr = rMat.GetDataArray();
        var wArr = wVec.GetDataArray();
        var vArr = vMat.GetDataArray();
        for (int r = 0; r < n; r++)
        {
            for (int c = 0; c < n; c++)
            {
                float llt = 0f;
                float qrVal = 0f;
                float eigVal = 0f;
                for (int k = 0; k < n; k++)
                {
                    llt += lArr[r * n + k] * lArr[c * n + k];
                    qrVal += qArr[r * n + k] * rArr[k * n + c];
                    eigVal += vArr[r * n + k] * wArr[k] * vArr[c * n + k];
                }
                Assert.True(MathF.Abs(llt - spdArr[r * n + c]) < 1e-3f,
                    $"Cholesky L*L^T mismatch at ({r},{c}): {llt} vs {spdArr[r * n + c]}.");
                Assert.True(MathF.Abs(qrVal - rawArr[r * n + c]) < 1e-3f,
                    $"QR Q*R mismatch at ({r},{c}): {qrVal} vs {rawArr[r * n + c]}.");
                Assert.True(MathF.Abs(eigVal - spdArr[r * n + c]) < 1e-2f,
                    $"Eigh V*diag(w)*V^T mismatch at ({r},{c}): {eigVal} vs {spdArr[r * n + c]}.");
            }
        }

        _output.WriteLine($"Linalg (Chol+QR+Eigh, 32x32x32): alloc={allocBytes} B (vs >=528384 B prior), readbacks={readbacks}, host={sw.Elapsed.TotalMilliseconds * 1000.0:F1} us");
    }

    [SkippableFact]
    public void TriangularSolveVector4x4_StaysResidentWithoutLohAllocAndMatchesBackSubstitution()
    {
        var gpu = RequireBackend<IExtendedLinalgBackend>("IExtendedLinalgBackend");
        var backend = gpu.GetBackend();
        Skip.If(backend is null, "No GPU backend available.");

        bool? priorGate = DirectPtxFeatureGate.Solver4x4ExperimentOverride;
        try
        {
            // On CUDA the 4x4 triangular solve is a feature-gated Direct-PTX specialization (off by default): enable it for
            // this thread and skip only when the device architecture has no implementation. Every other outcome must pass.
            if (backend is CudaBackend cuda)
            {
                DirectPtxFeatureGate.Solver4x4ExperimentOverride = true;
                Skip.IfNot(cuda.IsDirectPtxSolver4x4Enabled(DirectPtxSolver4x4Operation.TriangularSolveVectorUpper),
                    "Direct-PTX 4x4 triangular solve is not implemented for this CUDA architecture.");
            }

            var rng = new Random(803);
            const int b4 = 4096; // 4096 * 16 * 4 = 256 KB
            var m4Host = new Tensor<float>(new[] { b4, 4, 4 });
            var rhsHost = new Tensor<float>(new[] { b4, 4 });
            var m4Arr = m4Host.GetDataArray();
            var rhsArr = rhsHost.GetDataArray();
            for (int b = 0; b < b4; b++)
            {
                for (int r = 0; r < 4; r++)
                {
                    rhsArr[b * 4 + r] = (float)(rng.NextDouble() * 2.0 - 1.0);
                    for (int c = 0; c < 4; c++)
                        m4Arr[b * 16 + r * 4 + c] = r == c
                            ? 2f + (float)rng.NextDouble() * 2f
                            : (c > r ? (float)(rng.NextDouble() * 0.5 - 0.25) : 0f);
                }
            }
            var m4Gpu = gpu.TensorAddScalar(m4Host, 0f);
            var rhsGpu = gpu.TensorAddScalar(rhsHost, 0f);

            // Warmup (JIT and lazy caches). Any exception or decline here fails the test.
            var warmTri = gpu.TryGpuTriangularSolveVector(m4Gpu, rhsGpu, upper: true, unitDiagonal: false);
            Assert.NotNull(warmTri);
            warmTri!.Dispose();
            backend!.Synchronize();

            GpuLaunchProbe.Reset();
            long triBefore = ManagedAllocationCounter.CurrentThread();
            using var tri = gpu.TryGpuTriangularSolveVector(m4Gpu, rhsGpu, upper: true, unitDiagonal: false);
            long triAlloc = ManagedAllocationCounter.CurrentThread() - triBefore;
            long readbacks = GpuLaunchProbe.ReadbackBytes;
            string[] fallbacks = GpuLaunchProbe.Fallbacks;

            Assert.NotNull(tri);
            AssertResident(tri!, "TryGpuTriangularSolveVector");
            Assert.Equal(0, readbacks);
            Assert.Empty(fallbacks);
            Assert.True(triAlloc < 32768,
                $"TryGpuTriangularSolveVector allocated {triAlloc} B; expected < 32768 B (vs >= 65536 B prior).");
            Assert.Equal(new[] { b4, 4 }, tri!.Shape.ToArray());

            // Upper-triangular back substitution reference, in double.
            var xArr = tri.ToArray();
            for (int b = 0; b < b4; b++)
            {
                var x = new double[4];
                for (int r = 3; r >= 0; r--)
                {
                    double acc = rhsArr[b * 4 + r];
                    for (int c = r + 1; c < 4; c++) acc -= m4Arr[b * 16 + r * 4 + c] * x[c];
                    x[r] = acc / m4Arr[b * 16 + r * 4 + r];
                }
                for (int r = 0; r < 4; r++)
                {
                    float got = xArr[b * 4 + r];
                    Assert.True(Math.Abs(got - x[r]) <= 1e-4,
                        $"Triangular solve mismatch at batch {b}, row {r}: {got} vs {x[r]}.");
                }
            }
        }
        finally
        {
            DirectPtxFeatureGate.Solver4x4ExperimentOverride = priorGate;
        }
    }

    [SkippableFact]
    public void GridSample3D_ForwardAndBackward_StayOnDeviceWithoutLohAllocAndMatchCpu()
    {
        var gpu = RequireBackend<ITorchParityElementwiseBackend>("ITorchParityElementwiseBackend");
        var backend = gpu.GetBackend();
        Skip.If(backend is null, "No GPU backend available.");
        var cpu = new CpuEngine();
        var rng = new Random(802);

        // input: 1*2*16*32*32 = 32,768 floats (128 KB), grid: 1*16*32*32*3 = 49,152 floats (192 KB)
        var inHost = new Tensor<float>(new[] { 1, 2, 16, 32, 32 });
        var gridHost = new Tensor<float>(new[] { 1, 16, 32, 32, 3 });
        for (int i = 0; i < inHost.Length; i++) inHost[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < gridHost.Length; i++) gridHost[i] = (float)(rng.NextDouble() * 1.8 - 0.9);

        var inGpu = gpu.TensorAddScalar(inHost, 0f);
        var gridGpu = gpu.TensorAddScalar(gridHost, 0f);

        var prevEngine = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = gpu;
            // Warmup forward + backward
            using (var tape = new GradientTape<float>())
            {
                var y = gpu.TensorGridSample3D(inGpu, gridGpu, GridSampleMode.Bilinear, GridSamplePadding.Zeros, alignCorners: false);
                var loss = gpu.ReduceSum(y, new[] { 0, 1, 2, 3, 4 }, keepDims: false);
                _ = tape.ComputeGradients(loss, sources: new[] { inGpu, gridGpu });
            }
            backend.Synchronize();

            GpuLaunchProbe.Reset();
            long allocBefore = ManagedAllocationCounter.CurrentThread();
            var sw = Stopwatch.StartNew();
            Tensor<float> yGpu;
            Tensor<float> dxGpu;
            Tensor<float> dgGpu;
            using (var tape = new GradientTape<float>())
            {
                yGpu = gpu.TensorGridSample3D(inGpu, gridGpu, GridSampleMode.Bilinear, GridSamplePadding.Zeros, alignCorners: false);
                var loss = gpu.ReduceSum(yGpu, new[] { 0, 1, 2, 3, 4 }, keepDims: false);
                var grads = tape.ComputeGradients(loss, sources: new[] { inGpu, gridGpu });
                dxGpu = grads[inGpu];
                dgGpu = grads[gridGpu];
            }
            sw.Stop();
            long allocBytes = ManagedAllocationCounter.CurrentThread() - allocBefore;
            long readbacks = GpuLaunchProbe.ReadbackBytes;
            string[] fallbacks = GpuLaunchProbe.Fallbacks;

            AssertResident(yGpu, "GridSample3D forward");
            AssertResident(dxGpu, "GridSample3D dx");
            AssertResident(dgGpu, "GridSample3D dg");
            Assert.Equal(0, readbacks);
            Assert.Empty(fallbacks);
            Assert.True(allocBytes < 65536,
                $"GridSample3D fwd+bwd allocated {allocBytes} B; expected < 65536 B (vs >= 327680 B for dx+dg prior).");

            AiDotNetEngine.Current = cpu;
            Tensor<float> yCpu;
            Tensor<float> dxCpu;
            Tensor<float> dgCpu;
            using (var tape = new GradientTape<float>())
            {
                yCpu = cpu.TensorGridSample3D(inHost, gridHost, GridSampleMode.Bilinear, GridSamplePadding.Zeros, alignCorners: false);
                var loss = cpu.ReduceSum(yCpu, new[] { 0, 1, 2, 3, 4 }, keepDims: false);
                var grads = tape.ComputeGradients(loss, sources: new[] { inHost, gridHost });
                dxCpu = grads[inHost];
                dgCpu = grads[gridHost];
            }

            AssertClose(yCpu, yGpu, 1e-4f, "GridSample3D forward");
            AssertClose(dxCpu, dxGpu, 1e-4f, "GridSample3D dx");
            AssertClose(dgCpu, dgGpu, 1e-3f, "GridSample3D dg");

            _output.WriteLine($"GridSample3D fwd+bwd (128+192 KB grads): alloc={allocBytes} B (vs >=327680 B prior), readbacks={readbacks}, host={sw.Elapsed.TotalMilliseconds * 1000.0:F1} us");
        }
        finally
        {
            AiDotNetEngine.Current = prevEngine;
        }
    }

    [SkippableFact]
    public void NonzeroStatic_AvoidsLohHostAlloc_StaysOnDeviceAndMatchesCpu()
    {
        var gpu = RequireBackend<ITorchParityElementwiseBackend>("ITorchParityElementwiseBackend");
        var backend = gpu.GetBackend();
        Skip.If(backend is null, "No GPU backend available.");
        var cpu = new CpuEngine();
        var rng = new Random(803);

        // 256*256 = 65,536 floats; output size = 32,768 * 2 = 65,536 ints = 256 KB
        var host = new Tensor<float>(new[] { 256, 256 });
        for (int i = 0; i < host.Length; i++)
            host[i] = rng.Next(4) == 0 ? 1f : 0f;
        var staged = gpu.TensorAddScalar(host, 0f);
        const int size = 32768;

        using (var warm = gpu.TensorNonzeroStatic(staged, size, fillValue: -1)) { }
        backend.Synchronize();

        GpuLaunchProbe.Reset();
        long allocBefore = ManagedAllocationCounter.CurrentThread();
        var sw = Stopwatch.StartNew();
        using var res = gpu.TensorNonzeroStatic(staged, size, fillValue: -1);
        sw.Stop();
        long allocBytes = ManagedAllocationCounter.CurrentThread() - allocBefore;
        long readbacks = GpuLaunchProbe.ReadbackBytes;
        string[] fallbacks = GpuLaunchProbe.Fallbacks;

        AssertResident(res, "TensorNonzeroStatic");
        Assert.Equal(0, readbacks);
        Assert.Empty(fallbacks);
        Assert.True(allocBytes < 65536,
            $"TensorNonzeroStatic allocated {allocBytes} B; expected < 65536 B (vs >= 262144 B prior).");

        var expected = cpu.TensorNonzeroStatic(host, size, fillValue: -1).GetDataArray();
        var actual = res.GetDataArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], actual[i]);

        _output.WriteLine($"NonzeroStatic (32768x2 ints = 256 KB): alloc={allocBytes} B (vs >=262144 B prior), readbacks={readbacks}, host={sw.Elapsed.TotalMilliseconds * 1000.0:F1} us");
    }

    [SkippableFact]
    public void TorchParityIndexing_ComplexUniqueAndIntOps_StayOnDeviceUnderTape()
    {
        var gpu = RequireBackend<ITorchParityElementwiseBackend>("ITorchParityElementwiseBackend");
        var backend = gpu.GetBackend();
        Skip.If(backend is null, "No GPU backend available.");
        var cpu = new CpuEngine();
        var rng = new Random(804);

        const int n = 16384; // 64 KB
        var reHost = new Tensor<float>(new[] { n });
        var imHost = new Tensor<float>(new[] { n });
        var pairsHost = new Tensor<float>(new[] { n, 2 });
        for (int i = 0; i < n; i++)
        {
            float r = (float)(rng.NextDouble() * 2.0 - 1.0);
            float im = (float)(rng.NextDouble() * 2.0 - 1.0);
            reHost[i] = r;
            imHost[i] = im;
            pairsHost[i, 0] = r;
            pairsHost[i, 1] = im;
        }
        var reGpu = gpu.TensorAddScalar(reHost, 0f);
        var imGpu = gpu.TensorAddScalar(imHost, 0f);
        var pairsGpu = gpu.TensorAddScalar(pairsHost, 0f);

        var uniqHost = new Tensor<float>(new[] { 16, 4 });
        for (int r = 0; r < 16; r++)
            for (int c = 0; c < 4; c++)
                uniqHost[r, c] = (r % 5) * 1.0f + c * 0.25f;
        var uniqGpu = gpu.TensorAddScalar(uniqHost, 0f);

        var a32Host = new Tensor<int>(new[] { n });
        var b32Host = new Tensor<int>(new[] { n });
        var a64Host = new Tensor<long>(new[] { n });
        var b64Host = new Tensor<long>(new[] { n });
        for (int i = 0; i < n; i++)
        {
            a32Host[i] = rng.Next(-10000, 10000);
            b32Host[i] = rng.Next(1, 5000);
            a64Host[i] = rng.Next(-100000, 100000);
            b64Host[i] = rng.Next(1, 50000);
        }

        // Warmup integer resident tensors and complex ops
        var a32Gpu = gpu.TensorBitwiseOr(a32Host, a32Host);
        var b32Gpu = gpu.TensorBitwiseOr(b32Host, b32Host);
        var a64Gpu = gpu.TensorBitwiseOr(a64Host, a64Host);
        var b64Gpu = gpu.TensorBitwiseOr(b64Host, b64Host);
        _ = gpu.TensorComplex(reGpu, imGpu);
        _ = gpu.TensorViewAsComplex(pairsGpu);
        _ = gpu.TensorUniqueDim(uniqGpu, 0);
        backend.Synchronize();

        GpuLaunchProbe.Reset();
        using (var floatTape = new GradientTape<float>())
        using (var intTape = new GradientTape<int>())
        using (var longTape = new GradientTape<long>())
        {
            var c1 = gpu.TensorComplex(reGpu, imGpu);
            var c2 = gpu.TensorViewAsComplex(pairsGpu);
            var i32 = gpu.TensorBitwiseXor(a32Gpu, b32Gpu);
            var i64 = gpu.TensorBitwiseAnd(a64Gpu, b64Gpu);
            long zeroReadbackOps = GpuLaunchProbe.ReadbackBytes;
            Assert.Equal(0, zeroReadbackOps);
            AssertResident(c1, "TensorComplex under tape");
            AssertResident(c2, "TensorViewAsComplex under tape");
            AssertResident(i32, "TensorBitwiseXor(int) under tape");
            AssertResident(i64, "TensorBitwiseAnd(long) under tape");

            // unique_dim reads back 1 scalar count by contract, so measure after the zero-readback ops.
            var u = gpu.TensorUniqueDim(uniqGpu, 0);
            Assert.Empty(GpuLaunchProbe.Fallbacks);

            // Parity check
            Assert.Equal(cpu.TensorBitwiseXor(a32Host, b32Host).GetDataArray(), i32.GetDataArray());
            Assert.Equal(cpu.TensorBitwiseAnd(a64Host, b64Host).GetDataArray(), i64.GetDataArray());
            var c1Arr = c1.GetDataArray();
            var c2Arr = c2.GetDataArray();
            for (int i = 0; i < 16; i++)
            {
                Assert.True(MathF.Abs(c1Arr[i].Real - reHost[i]) < 1e-6f);
                Assert.True(MathF.Abs(c1Arr[i].Imaginary - imHost[i]) < 1e-6f);
                Assert.True(MathF.Abs(c2Arr[i].Real - reHost[i]) < 1e-6f);
                Assert.True(MathF.Abs(c2Arr[i].Imaginary - imHost[i]) < 1e-6f);
            }
            AssertClose(cpu.TensorUniqueDim(uniqHost, 0), u, 1e-6f, "TensorUniqueDim under tape");
        }
    }

    [SkippableFact]
    public void CapsuleOps_ReuseResidentWeightsAndBias_StayOnDeviceAndMatchReference()
    {
        var gpu = RequireGpu();
        var backend = gpu.GetBackend();
        Skip.If(backend is null, "No GPU backend available.");
        var rng = new Random(805);

        // input: [8, 16, 8] (4 KB), weights: [16, 16, 8, 16] (128 KB — above LOH threshold!),
        // transform weights: [16, 8, 16, 16] (128 KB).
        const int batch = 8, inCaps = 16, outCaps = 16, inDim = 8, outDim = 16;
        var inHost = new Tensor<float>(new[] { batch, inCaps, inDim });
        var wHost = new Tensor<float>(new[] { inCaps, outCaps, inDim, outDim });
        var wtHost = new Tensor<float>(new[] { inCaps, inDim, outCaps, outDim });
        for (int i = 0; i < inHost.Length; i++) inHost[i] = (float)(rng.NextDouble() * 0.5 - 0.25);
        for (int i = 0; i < wHost.Length; i++) wHost[i] = (float)(rng.NextDouble() * 0.2 - 0.1);
        for (int i = 0; i < wtHost.Length; i++) wtHost[i] = (float)(rng.NextDouble() * 0.2 - 0.1);

        var inGpu = gpu.TensorAddScalar(inHost, 0f);
        var wGpu = gpu.TensorAddScalar(wHost, 0f);
        var wtGpu = gpu.TensorAddScalar(wtHost, 0f);

        // Warmup
        using (var wp = gpu.CapsulePredictionsGpu(inGpu, wGpu))
        using (var wt = gpu.CapsuleTransformGpu(inGpu, wtGpu))
        using (var ws = gpu.SquashGpu(wp))
        using (var wsb = gpu.SquashBackwardGpu(ws, wp)) { }
        backend.Synchronize();

        GpuLaunchProbe.Reset();
        long allocBefore = ManagedAllocationCounter.CurrentThread();
        var sw = Stopwatch.StartNew();
        using var preds = gpu.CapsulePredictionsGpu(inGpu, wGpu);
        using var xform = gpu.CapsuleTransformGpu(inGpu, wtGpu);
        using var squashed = gpu.SquashGpu(preds);
        using var gradIn = gpu.SquashBackwardGpu(squashed, preds);
        sw.Stop();
        long allocBytes = ManagedAllocationCounter.CurrentThread() - allocBefore;
        long readbacks = GpuLaunchProbe.ReadbackBytes;
        string[] fallbacks = GpuLaunchProbe.Fallbacks;

        AssertResident(preds, "CapsulePredictionsGpu");
        AssertResident(xform, "CapsuleTransformGpu");
        AssertResident(squashed, "SquashGpu");
        AssertResident(gradIn, "SquashBackwardGpu");
        Assert.Equal(0, readbacks);
        Assert.Empty(fallbacks);
        Assert.True(allocBytes < 65536,
            $"Capsule suite allocated {allocBytes} B; expected < 65536 B (vs >= 262144 B weight copies prior).");

        // Verify CapsulePredictionsGpu and CapsuleTransformGpu slice [0, 0, 0, 0] against CPU dot product.
        float expectedPred0 = 0f;
        float expectedXform0 = 0f;
        for (int k = 0; k < inDim; k++)
        {
            expectedPred0 += inHost[0, 0, k] * wHost[0, 0, k, 0];
            expectedXform0 += inHost[0, 0, k] * wtHost[0, k, 0, 0];
        }
        var predsArr = preds.GetDataArray();
        var xformArr = xform.GetDataArray();
        Assert.True(MathF.Abs(predsArr[0] - expectedPred0) < 1e-4f,
            $"CapsulePredictionsGpu[0] mismatch: expected {expectedPred0}, actual {predsArr[0]}.");
        Assert.True(MathF.Abs(xformArr[0] - expectedXform0) < 1e-4f,
            $"CapsuleTransformGpu[0] mismatch: expected {expectedXform0}, actual {xformArr[0]}.");

        _output.WriteLine($"Capsule (Predictions+Transform+Squash+SquashBwd, 2x128 KB weights): alloc={allocBytes} B (vs >=262144 B prior), readbacks={readbacks}, host={sw.Elapsed.TotalMilliseconds * 1000.0:F1} us");
    }
}
