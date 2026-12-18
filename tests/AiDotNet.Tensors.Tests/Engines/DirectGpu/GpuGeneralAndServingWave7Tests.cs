using System;
using System.Diagnostics;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Fft;
using AiDotNet.Tensors.Tests.TestHelpers;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

[Collection("DirectGpuSerial")]
public sealed class GpuGeneralAndServingWave7Tests : IClassFixture<DirectGpuTensorEngineTestFixture>
{
    private readonly DirectGpuTensorEngineTestFixture _fixture;
    private readonly ITestOutputHelper _output;

    public GpuGeneralAndServingWave7Tests(DirectGpuTensorEngineTestFixture fixture, ITestOutputHelper output)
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

    private static void AssertResident(Tensor<float> tensor, string label)
    {
        Assert.True(tensor.IsGpuResident || tensor.HasPendingGpuData, $"{label} was not kept GPU-resident.");
    }

    [SkippableFact]
    public void FftGeneric_PowerOfTwoAndArbitraryLength_StayOnDeviceAndRoundTrip()
    {
        var gpu = RequireBackend<IGenericFftBackend>("IGenericFftBackend");
        Skip.IfNot(gpu.SupportsFftElementType(FftElementType.Float32), "Backend does not support Float32 generic FFT.");

        var rng = new Random(701);
        const int batch = 32;
        const int n = 256; // 32 * 512 * 4 = 64 KB
        var host = new Tensor<float>(new[] { batch, n * 2 });
        for (int i = 0; i < host.Length; i++) host[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        var staged = gpu.TensorAddScalar(host, 0f);

        // Warmup
        using (var w = gpu.FftGeneric(staged, inverse: false, FftElementType.Float32)) { }
        gpu.GetBackend()?.Synchronize();

        GpuLaunchProbe.Reset();
        long allocBefore = ManagedAllocationCounter.CurrentThread();
        var sw = Stopwatch.StartNew();
        var freq = gpu.FftGeneric(staged, inverse: false, FftElementType.Float32);
        var back = gpu.FftGeneric(freq, inverse: true, FftElementType.Float32);
        sw.Stop();
        long allocBytes = ManagedAllocationCounter.CurrentThread() - allocBefore;
        long readbacks = GpuLaunchProbe.ReadbackBytes;
        string[] fallbacks = GpuLaunchProbe.Fallbacks;

        AssertResident(freq, "FftGeneric forward");
        AssertResident(back, "FftGeneric inverse");
        Assert.Equal(0, readbacks);
        Assert.Empty(fallbacks);
        long rawPayloadBytes = (long)host.Length * sizeof(float) * 2;
        Assert.True(allocBytes < rawPayloadBytes / 2,
            $"Expected FftGeneric roundtrip managed alloc ({allocBytes} B) to stay well below payload ({rawPayloadBytes} B).");

        var backData = back.GetDataArray();
        var hostData = host.GetDataArray();
        for (int i = 0; i < hostData.Length; i++)
        {
            Assert.True(MathF.Abs(hostData[i] - backData[i]) < 1e-3f,
                $"FftGeneric roundtrip mismatch at [{i}]: expected {hostData[i]}, actual {backData[i]}.");
        }

        // Non-power-of-two Bluestein path
        var oddHost = new Tensor<float>(new[] { 4, 200 }); // n = 100
        for (int i = 0; i < oddHost.Length; i++) oddHost[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        var oddStaged = gpu.TensorAddScalar(oddHost, 0f);
        GpuLaunchProbe.Reset();
        var oddFreq = gpu.FftGeneric(oddStaged, inverse: false, FftElementType.Float32);
        var oddBack = gpu.FftGeneric(oddFreq, inverse: true, FftElementType.Float32);
        Assert.Equal(0, GpuLaunchProbe.ReadbackBytes);
        Assert.Empty(GpuLaunchProbe.Fallbacks);
        AssertClose(oddHost, oddBack, 1e-3f, "FftGeneric n=100 roundtrip");

        _output.WriteLine($"FftGeneric [{batch},{n*2}] x2: alloc={allocBytes} B (payload={rawPayloadBytes} B), readbacks={readbacks}, host={sw.Elapsed.TotalMilliseconds * 1000.0:F1} us");
    }

    [SkippableFact]
    public void ComplexViews_RealImagViewAsReal_StayOnDeviceAndMatchCpu()
    {
        var gpu = RequireGpu();
        var cpu = new CpuEngine();

        const int count = 16384; // 128 KB complex float
        var reHost = new Tensor<float>(new[] { 128, 128 });
        var imHost = new Tensor<float>(new[] { 128, 128 });
        for (int i = 0; i < count; i++)
        {
            reHost[i] = (i % 97) * 0.125f - 6f;
            imHost[i] = (i % 89) * 0.25f - 10f;
        }
        var complex = gpu.TensorComplex(gpu.TensorAddScalar(reHost, 0f), gpu.TensorAddScalar(imHost, 0f));

        // Warmup
        _ = gpu.TensorReal(complex);
        _ = gpu.TensorImag(complex);
        _ = gpu.TensorViewAsReal(complex);
        gpu.GetBackend()?.Synchronize();

        GpuLaunchProbe.Reset();
        long allocBefore = ManagedAllocationCounter.CurrentThread();
        var sw = Stopwatch.StartNew();
        var reOut = gpu.TensorReal(complex);
        var imOut = gpu.TensorImag(complex);
        var viewOut = gpu.TensorViewAsReal(complex);
        sw.Stop();
        long allocBytes = ManagedAllocationCounter.CurrentThread() - allocBefore;
        long readbacks = GpuLaunchProbe.ReadbackBytes;
        string[] fallbacks = GpuLaunchProbe.Fallbacks;

        AssertResident(reOut, "TensorReal");
        AssertResident(imOut, "TensorImag");
        AssertResident(viewOut, "TensorViewAsReal");
        Assert.Equal(0, readbacks);
        Assert.Empty(fallbacks);
        Assert.True(allocBytes < count * sizeof(float) / 2,
            $"Complex view ops allocated {allocBytes} B (expected no host array backing for {count * sizeof(float)} B outputs).");

        AssertClose(reHost, reOut, 1e-6f, "TensorReal");
        AssertClose(imHost, imOut, 1e-6f, "TensorImag");
        var complexCpu = cpu.TensorComplex(reHost, imHost);
        AssertClose(cpu.TensorViewAsReal(complexCpu), viewOut, 1e-6f, "TensorViewAsReal");

        _output.WriteLine($"ComplexViews [128,128]: alloc={allocBytes} B, readbacks={readbacks}, host={sw.Elapsed.TotalMilliseconds * 1000.0:F1} us");
    }

    [SkippableFact]
    public void DetectionOps_AvoidLohHostAlloc_StayOnDeviceAndMatchCpu()
    {
        var gpu = RequireBackend<IDetectionBackend>("IDetectionBackend");
        var cpu = new CpuEngine();
        var rng = new Random(702);

        const int n = 256;
        const int m = 256; // IoU output is 65536 floats = 256 KB (LOH if materialized)
        var boxesAHost = new Tensor<float>(new[] { n, 4 });
        var boxesBHost = new Tensor<float>(new[] { m, 4 });
        var gradOutHost = new Tensor<float>(new[] { n, m });
        for (int i = 0; i < n; i++)
        {
            float x1 = (float)(rng.NextDouble() * 50.0);
            float y1 = (float)(rng.NextDouble() * 50.0);
            boxesAHost[i, 0] = x1;
            boxesAHost[i, 1] = y1;
            boxesAHost[i, 2] = x1 + 1f + (float)(rng.NextDouble() * 40.0);
            boxesAHost[i, 3] = y1 + 1f + (float)(rng.NextDouble() * 40.0);
        }
        for (int j = 0; j < m; j++)
        {
            float x1 = (float)(rng.NextDouble() * 50.0);
            float y1 = (float)(rng.NextDouble() * 50.0);
            boxesBHost[j, 0] = x1;
            boxesBHost[j, 1] = y1;
            boxesBHost[j, 2] = x1 + 1f + (float)(rng.NextDouble() * 40.0);
            boxesBHost[j, 3] = y1 + 1f + (float)(rng.NextDouble() * 40.0);
        }
        for (int i = 0; i < gradOutHost.Length; i++) gradOutHost[i] = (float)(rng.NextDouble() - 0.5);

        var boxesAGpu = gpu.TensorAddScalar(boxesAHost, 0f);
        var boxesBGpu = gpu.TensorAddScalar(boxesBHost, 0f);
        var gradOutGpu = gpu.TensorAddScalar(gradOutHost, 0f);

        // Warmup
        _ = gpu.BoxArea(boxesAGpu);
        _ = gpu.BoxConvert(boxesAGpu, BoxFormat.XYXY, BoxFormat.CXCYWH);
        _ = gpu.BoxIou(boxesAGpu, boxesBGpu);
        _ = gpu.GeneralizedBoxIou(boxesAGpu, boxesBGpu);
        _ = gpu.DistanceBoxIou(boxesAGpu, boxesBGpu);
        _ = gpu.CompleteBoxIou(boxesAGpu, boxesBGpu);
        _ = gpu.BoxIouBackward(gradOutGpu, boxesAGpu, boxesBGpu);
        gpu.GetBackend()?.Synchronize();

        GpuLaunchProbe.Reset();
        long allocBefore = ManagedAllocationCounter.CurrentThread();
        var sw = Stopwatch.StartNew();
        var area = gpu.BoxArea(boxesAGpu);
        var converted = gpu.BoxConvert(boxesAGpu, BoxFormat.XYXY, BoxFormat.CXCYWH);
        var iou = gpu.BoxIou(boxesAGpu, boxesBGpu);
        var giou = gpu.GeneralizedBoxIou(boxesAGpu, boxesBGpu);
        var diou = gpu.DistanceBoxIou(boxesAGpu, boxesBGpu);
        var ciou = gpu.CompleteBoxIou(boxesAGpu, boxesBGpu);
        var (gA, gB) = gpu.BoxIouBackward(gradOutGpu, boxesAGpu, boxesBGpu);
        sw.Stop();
        long allocBytes = ManagedAllocationCounter.CurrentThread() - allocBefore;
        long readbacks = GpuLaunchProbe.ReadbackBytes;
        string[] fallbacks = GpuLaunchProbe.Fallbacks;

        AssertResident(area, "BoxArea");
        AssertResident(converted, "BoxConvert");
        AssertResident(iou, "BoxIou");
        AssertResident(giou, "GeneralizedBoxIou");
        AssertResident(diou, "DistanceBoxIou");
        AssertResident(ciou, "CompleteBoxIou");
        AssertResident(gA, "BoxIouBackward.gradA");
        AssertResident(gB, "BoxIouBackward.gradB");
        Assert.Equal(0, readbacks);
        Assert.Empty(fallbacks);
        // 4 x 256 KB IoU matrices = 1 MB would have been allocated on LOH before Wave 7.
        Assert.True(allocBytes < 65536,
            $"Detection suite allocated {allocBytes} B; expected < 65536 B (no 256 KB host arrays).");

        AssertClose(cpu.BoxArea(boxesAHost), area, 1e-3f, "BoxArea");
        AssertClose(cpu.BoxConvert(boxesAHost, BoxFormat.XYXY, BoxFormat.CXCYWH), converted, 1e-4f, "BoxConvert");
        AssertClose(cpu.BoxIou(boxesAHost, boxesBHost), iou, 1e-4f, "BoxIou");
        AssertClose(cpu.GeneralizedBoxIou(boxesAHost, boxesBHost), giou, 1e-4f, "GeneralizedBoxIou");
        AssertClose(cpu.DistanceBoxIou(boxesAHost, boxesBHost), diou, 1e-4f, "DistanceBoxIou");
        AssertClose(cpu.CompleteBoxIou(boxesAHost, boxesBHost), ciou, 1e-4f, "CompleteBoxIou");
        var (cpuGa, cpuGb) = cpu.BoxIouBackward(gradOutHost, boxesAHost, boxesBHost);
        AssertClose(cpuGa, gA, 1e-3f, "BoxIouBackward.gradA");
        AssertClose(cpuGb, gB, 1e-3f, "BoxIouBackward.gradB");

        _output.WriteLine($"Detection [256,4]x[256,4] (7 ops): alloc={allocBytes} B (vs >=1048576 B prior), readbacks={readbacks}, host={sw.Elapsed.TotalMilliseconds * 1000.0:F1} us");
    }

    [SkippableFact]
    public void RoiOps_AvoidLohHostAlloc_StayOnDeviceAndMatchCpu()
    {
        var gpu = RequireBackend<IRoiBackend>("IRoiBackend");
        var cpu = new CpuEngine();
        var rng = new Random(703);

        const int n = 1, c = 16, h = 16, w = 16, k = 64, oh = 4, ow = 4; // 64*16*4*4 = 16384 floats (64 KB)
        const int psOutC = 1; // c == psOutC * oh * ow
        var inputHost = new Tensor<float>(new[] { n, c, h, w });
        var boxesHost = new Tensor<float>(new[] { k, 5 });
        for (int i = 0; i < inputHost.Length; i++) inputHost[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
        for (int i = 0; i < k; i++)
        {
            float x1 = (float)(rng.NextDouble() * 8.0);
            float y1 = (float)(rng.NextDouble() * 8.0);
            boxesHost[i, 0] = 0f;
            boxesHost[i, 1] = x1;
            boxesHost[i, 2] = y1;
            boxesHost[i, 3] = x1 + 2f + (float)(rng.NextDouble() * 6.0);
            boxesHost[i, 4] = y1 + 2f + (float)(rng.NextDouble() * 6.0);
        }

        // Larger LOH-sized RoI output (64 * 16 * 7 * 7 = 50176 floats = 200 KB)
        var inputGpu = gpu.TensorAddScalar(inputHost, 0f);
        var boxesGpu = gpu.TensorAddScalar(boxesHost, 0f);

        // Warmup
        _ = gpu.RoIAlign(inputGpu, boxesGpu, 7, 7, 1.0f, 2, true);
        _ = gpu.RoIPool(inputGpu, boxesGpu, 7, 7, 1.0f);
        _ = gpu.PsRoIAlign(inputGpu, boxesGpu, oh, ow, psOutC, 1.0f, 2);
        _ = gpu.PsRoIPool(inputGpu, boxesGpu, oh, ow, psOutC, 1.0f);
        gpu.GetBackend()?.Synchronize();

        GpuLaunchProbe.Reset();
        long allocBefore = ManagedAllocationCounter.CurrentThread();
        var sw = Stopwatch.StartNew();
        var roiAlign = gpu.RoIAlign(inputGpu, boxesGpu, 7, 7, 1.0f, 2, true);
        var roiPool = gpu.RoIPool(inputGpu, boxesGpu, 7, 7, 1.0f);
        var psAlign = gpu.PsRoIAlign(inputGpu, boxesGpu, oh, ow, psOutC, 1.0f, 2);
        var psPool = gpu.PsRoIPool(inputGpu, boxesGpu, oh, ow, psOutC, 1.0f);
        sw.Stop();
        long allocBytes = ManagedAllocationCounter.CurrentThread() - allocBefore;
        long readbacks = GpuLaunchProbe.ReadbackBytes;
        string[] fallbacks = GpuLaunchProbe.Fallbacks;

        AssertResident(roiAlign, "RoIAlign");
        AssertResident(roiPool, "RoIPool");
        AssertResident(psAlign, "PsRoIAlign");
        AssertResident(psPool, "PsRoIPool");
        Assert.Equal(0, readbacks);
        Assert.Empty(fallbacks);
        Assert.True(allocBytes < 65536,
            $"RoI suite allocated {allocBytes} B; expected < 65536 B (no ~200 KB host arrays).");

        AssertClose(cpu.RoIAlign(inputHost, boxesHost, 7, 7, 1.0f, 2, true), roiAlign, 1e-4f, "RoIAlign");
        AssertClose(cpu.RoIPool(inputHost, boxesHost, 7, 7, 1.0f), roiPool, 1e-4f, "RoIPool");
        AssertClose(cpu.PsRoIAlign(inputHost, boxesHost, oh, ow, psOutC, 1.0f, 2), psAlign, 1e-4f, "PsRoIAlign");
        AssertClose(cpu.PsRoIPool(inputHost, boxesHost, oh, ow, psOutC, 1.0f), psPool, 1e-4f, "PsRoIPool");

        // Verify tape edge is still recorded on the deferred GPU result.
        using (var tape = new GradientTape<float>())
        {
            var taped = gpu.RoIAlign(inputGpu, boxesGpu, 2, 2, 1.0f, 1, true);
            Assert.NotNull(taped.GradFn);
        }

        _output.WriteLine($"RoI (4 ops, 64x16x7x7): alloc={allocBytes} B (vs >=409600 B prior), readbacks={readbacks}, host={sw.Elapsed.TotalMilliseconds * 1000.0:F1} us");
    }

    [SkippableFact]
    public void GeometryOps_AvoidLohHostAlloc_StayOnDeviceAndMatchCpu()
    {
        var gpu = RequireBackend<IGeometryBackend>("IGeometryBackend");
        var cpu = new CpuEngine();
        var rng = new Random(704);

        var imgHost = new Tensor<float>(new[] { 1, 4, 64, 64 });
        var gridHost = new Tensor<float>(new[] { 1, 128, 128, 2 });
        var thetaHost = new Tensor<float>(new[] { 1, 3, 4 });
        for (int i = 0; i < imgHost.Length; i++) imgHost[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < gridHost.Length; i++) gridHost[i] = (float)(rng.NextDouble() * 1.8 - 0.9);
        thetaHost[0, 0, 0] = 0.9f; thetaHost[0, 0, 1] = 0.1f; thetaHost[0, 0, 3] = 0.05f;
        thetaHost[0, 1, 1] = 0.95f; thetaHost[0, 1, 2] = -0.05f;
        thetaHost[0, 2, 2] = 1.0f; thetaHost[0, 2, 3] = -0.02f;

        var imgGpu = gpu.TensorAddScalar(imgHost, 0f);
        var gridGpu = gpu.TensorAddScalar(gridHost, 0f);
        var thetaGpu = gpu.TensorAddScalar(thetaHost, 0f);

        // Warmup (Interpolate & GridSample outputs are 1*4*128*128 = 65536 floats = 256 KB each)
        _ = gpu.Interpolate(imgGpu, new[] { 128, 128 }, InterpolateMode.Bilinear, alignCorners: false);
        _ = gpu.GridSample(imgGpu, gridGpu, GridSampleMode.Bilinear, GridSamplePadding.Zeros, alignCorners: false);
        _ = gpu.AffineGrid3D(thetaGpu, 16, 32, 32, alignCorners: false); // 49152 floats = 192 KB
        gpu.GetBackend()?.Synchronize();

        GpuLaunchProbe.Reset();
        long allocBefore = ManagedAllocationCounter.CurrentThread();
        var sw = Stopwatch.StartNew();
        var interp = gpu.Interpolate(imgGpu, new[] { 128, 128 }, InterpolateMode.Bilinear, alignCorners: false);
        var sampled = gpu.GridSample(imgGpu, gridGpu, GridSampleMode.Bilinear, GridSamplePadding.Zeros, alignCorners: false);
        var affine = gpu.AffineGrid3D(thetaGpu, 16, 32, 32, alignCorners: false);
        sw.Stop();
        long allocBytes = ManagedAllocationCounter.CurrentThread() - allocBefore;
        long readbacks = GpuLaunchProbe.ReadbackBytes;
        string[] fallbacks = GpuLaunchProbe.Fallbacks;

        AssertResident(interp, "Interpolate");
        AssertResident(sampled, "GridSample");
        AssertResident(affine, "AffineGrid3D");
        Assert.Equal(0, readbacks);
        Assert.Empty(fallbacks);
        Assert.True(allocBytes < 65536,
            $"Geometry suite allocated {allocBytes} B; expected < 65536 B (no ~704 KB host arrays).");

        AssertClose(cpu.Interpolate(imgHost, new[] { 128, 128 }, InterpolateMode.Bilinear, alignCorners: false), interp, 1e-4f, "Interpolate");
        AssertClose(cpu.GridSample(imgHost, gridHost, GridSampleMode.Bilinear, GridSamplePadding.Zeros, alignCorners: false), sampled, 1e-4f, "GridSample");
        AssertClose(cpu.AffineGrid3D(thetaHost, 16, 32, 32, alignCorners: false), affine, 1e-4f, "AffineGrid3D");

        _output.WriteLine($"Geometry (3 ops, 256+256+192 KB): alloc={allocBytes} B (vs >=720896 B prior), readbacks={readbacks}, host={sw.Elapsed.TotalMilliseconds * 1000.0:F1} us");
    }
}
