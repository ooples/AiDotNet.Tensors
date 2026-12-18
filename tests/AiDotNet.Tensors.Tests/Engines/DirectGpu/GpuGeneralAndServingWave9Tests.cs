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
public sealed class GpuGeneralAndServingWave9Tests : IClassFixture<DirectGpuTensorEngineTestFixture>
{
    private readonly DirectGpuTensorEngineTestFixture _fixture;
    private readonly ITestOutputHelper _output;

    public GpuGeneralAndServingWave9Tests(DirectGpuTensorEngineTestFixture fixture, ITestOutputHelper output)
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
        var e = expected.GetDataArray();
        var a = actual.GetDataArray();
        for (int i = 0; i < e.Length; i++)
        {
            if (float.IsNaN(e[i]))
            {
                Assert.True(float.IsNaN(a[i]), $"{label} mismatch at [{i}]: expected NaN, actual {a[i]}.");
                continue;
            }
            if (float.IsInfinity(e[i]))
            {
                Assert.Equal(e[i], a[i]);
                continue;
            }
            float diff = MathF.Abs(e[i] - a[i]);
            if (diff > absTol || float.IsNaN(a[i]))
                Assert.Fail($"{label} mismatch at [{i}]: expected {e[i]}, actual {a[i]}, diff {diff} > {absTol}.");
        }
    }

    private static void AssertResident<T>(Tensor<T> tensor, string label)
    {
        Assert.True(tensor.IsGpuResident || tensor.HasPendingGpuData, $"{label} was not kept GPU-resident.");
    }

    [SkippableFact]
    public void Parity210Ops_StayResident_ZeroReadbacks_ZeroFallbacks_AndMatchCpu()
    {
        var gpu = RequireBackend<IParity210Backend>("IParity210Backend");
        var backend = gpu.GetBackend();
        Skip.If(backend is null, "No active backend.");
        var cpu = new CpuEngine();

        var rng = new Random(901);
        var aHost = RandomTensor(rng, new[] { 8, 16, 16 }, -2f, 2f); // 8 KB
        var bHost = RandomTensor(rng, new[] { 8, 16, 16 }, -2f, 2f);
        var vHost = RandomTensor(rng, new[] { 4, 16 }, -2f, 2f);
        var specialHost = RandomTensor(rng, new[] { 8, 16, 16 }, -1f, 1f);
        specialHost.GetDataArray()[0] = float.NaN;
        specialHost.GetDataArray()[1] = float.PositiveInfinity;
        specialHost.GetDataArray()[2] = float.NegativeInfinity;

        var aGpu = gpu.TensorAddScalar(aHost, 0f);
        var bGpu = gpu.TensorAddScalar(bHost, 0f);
        var vGpu = gpu.TensorAddScalar(vHost, 0f);
        var sGpu = gpu.TensorAddScalar(specialHost, 0f);

        // Warmup
        _ = gpu.TensorErfc(aGpu);
        _ = gpu.TensorHypot(aGpu, bGpu);
        _ = gpu.TensorTriu(aGpu, 1);
        _ = gpu.TensorTril(aGpu, -1);
        _ = gpu.TensorCumSum(aGpu, -1);
        _ = gpu.TensorRoll(aGpu, new[] { 3 }, new[] { 2 });
        _ = gpu.TensorFlip(aGpu, new[] { 1 });
        _ = gpu.TensorDiagEmbed(vGpu, 1);
        _ = gpu.TensorNanToNum(sGpu, 0.5, 9.0, -9.0);
        backend.Synchronize();

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        Tensor<float> erfc, hypot, triu, tril, cumsum, roll, flip, diag, nanToNum;
        long allocBytes, readbacks;
        string[] fallbacks;
        var sw = new Stopwatch();
        try
        {
            GpuLaunchProbe.Reset();
            long allocBefore = ManagedAllocationCounter.CurrentThread();
            sw.Start();
            erfc = gpu.TensorErfc(aGpu);
            hypot = gpu.TensorHypot(aGpu, bGpu);
            triu = gpu.TensorTriu(aGpu, 1);
            tril = gpu.TensorTril(aGpu, -1);
            cumsum = gpu.TensorCumSum(aGpu, -1);
            roll = gpu.TensorRoll(aGpu, new[] { 3 }, new[] { 2 });
            flip = gpu.TensorFlip(aGpu, new[] { 1 });
            diag = gpu.TensorDiagEmbed(vGpu, 1);
            nanToNum = gpu.TensorNanToNum(sGpu, 0.5, 9.0, -9.0);
            sw.Stop();
            allocBytes = ManagedAllocationCounter.CurrentThread() - allocBefore;
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
        }

        _output.WriteLine($"Parity210 9-op suite: elapsed={sw.Elapsed.TotalMilliseconds:F3} ms, alloc={allocBytes} B, readbacks={readbacks} B");

        AssertResident(erfc, "TensorErfc");
        AssertResident(hypot, "TensorHypot");
        AssertResident(triu, "TensorTriu");
        AssertResident(tril, "TensorTril");
        AssertResident(cumsum, "TensorCumSum");
        AssertResident(roll, "TensorRoll");
        AssertResident(flip, "TensorFlip");
        AssertResident(diag, "TensorDiagEmbed");
        AssertResident(nanToNum, "TensorNanToNum");
        Assert.Equal(0, readbacks);
        Assert.Empty(fallbacks);
        Assert.True(allocBytes < 131072, $"Parity210 suite allocated {allocBytes} B; expected < 131072 B.");

        AssertClose(cpu.TensorErfc(aHost), erfc, 1e-4f, "TensorErfc");
        AssertClose(cpu.TensorHypot(aHost, bHost), hypot, 1e-4f, "TensorHypot");
        AssertClose(cpu.TensorTriu(aHost, 1), triu, 0f, "TensorTriu");
        AssertClose(cpu.TensorTril(aHost, -1), tril, 0f, "TensorTril");
        AssertClose(cpu.TensorCumSum(aHost, -1), cumsum, 1e-4f, "TensorCumSum");
        AssertClose(cpu.TensorRoll(aHost, new[] { 3 }, new[] { 2 }), roll, 0f, "TensorRoll");
        AssertClose(cpu.TensorFlip(aHost, new[] { 1 }), flip, 0f, "TensorFlip");
        AssertClose(cpu.TensorDiagEmbed(vHost, 1), diag, 0f, "TensorDiagEmbed");
        AssertClose(cpu.TensorNanToNum(specialHost, 0.5, 9.0, -9.0), nanToNum, 0f, "TensorNanToNum");
    }

    [SkippableFact]
    public void AudioOps_StayResident_ZeroReadbacks_ZeroFallbacks_AndMatchCpu()
    {
        var gpu = RequireBackend<IAudioBackend>("IAudioBackend");
        var backend = gpu.GetBackend();
        Skip.If(backend is null, "No active backend.");
        var cpu = new CpuEngine();

        var rng = new Random(902);
        var ampHost = RandomTensor(rng, new[] { 4, 256 }, 1e-4f, 2f); // 4 KB
        var waveHost = RandomTensor(rng, new[] { 4, 256 }, -1f, 1f);
        var specHost = RandomTensor(rng, new[] { 2, 16, 64 }, -3f, 3f); // 8 KB

        var ampGpu = gpu.TensorAddScalar(ampHost, 0f);
        var waveGpu = gpu.TensorAddScalar(waveHost, 0f);
        var specGpu = gpu.TensorAddScalar(specHost, 0f);

        // Warmup
        var warmEnc = gpu.MuLawEncoding(waveGpu, 256);
        _ = gpu.MuLawDecoding<float>(warmEnc, 256);
        _ = gpu.AmplitudeToDB(ampGpu, 1e-10f, topDb: null);
        _ = gpu.ComputeDeltas(specGpu, 5);
        _ = gpu.Resample(waveGpu, 16000, 16000);
        _ = gpu.Resample(waveGpu, 16000, 8000);
        backend.Synchronize();

        GpuLaunchProbe.Reset();
        long allocBefore = ManagedAllocationCounter.CurrentThread();
        var sw = Stopwatch.StartNew();
        var db = gpu.AmplitudeToDB(ampGpu, 1e-10f, topDb: null);
        var enc = gpu.MuLawEncoding(waveGpu, 256);
        var dec = gpu.MuLawDecoding<float>(enc, 256);
        var deltas = gpu.ComputeDeltas(specGpu, 5);
        var resampSame = gpu.Resample(waveGpu, 16000, 16000);
        var resampHalf = gpu.Resample(waveGpu, 16000, 8000);
        sw.Stop();
        long allocBytes = ManagedAllocationCounter.CurrentThread() - allocBefore;
        long readbacks = GpuLaunchProbe.ReadbackBytes;
        string[] fallbacks = GpuLaunchProbe.Fallbacks;

        _output.WriteLine($"Audio 6-op suite: elapsed={sw.Elapsed.TotalMilliseconds:F3} ms, alloc={allocBytes} B, readbacks={readbacks} B");

        AssertResident(db, "AmplitudeToDB");
        AssertResident(enc, "MuLawEncoding");
        AssertResident(dec, "MuLawDecoding");
        AssertResident(deltas, "ComputeDeltas");
        AssertResident(resampSame, "Resample(same)");
        AssertResident(resampHalf, "Resample(half)");
        Assert.Equal(0, readbacks);
        Assert.Empty(fallbacks);
        Assert.True(allocBytes < 131072, $"Audio suite allocated {allocBytes} B; expected < 131072 B.");

        var cpuEnc = cpu.MuLawEncoding(waveHost, 256);
        Assert.Equal(cpuEnc.GetDataArray(), enc.GetDataArray());
        AssertClose(cpu.AmplitudeToDB(ampHost, 1e-10f, topDb: null), db, 1e-3f, "AmplitudeToDB");
        AssertClose(cpu.MuLawDecoding<float>(cpuEnc, 256), dec, 1e-4f, "MuLawDecoding");
        AssertClose(cpu.ComputeDeltas(specHost, 5), deltas, 1e-4f, "ComputeDeltas");
        AssertClose(cpu.Resample(waveHost, 16000, 16000), resampSame, 0f, "Resample(same)");
        AssertClose(cpu.Resample(waveHost, 16000, 8000), resampHalf, 1e-3f, "Resample(half)");
    }

    [SkippableFact]
    public void FastWalshHadamard_StaysResident_ZeroReadbacks_ZeroFallbacks_AndMatchesCpu()
    {
        var gpu = RequireBackend<IFastWalshHadamardBackend>("IFastWalshHadamardBackend");
        var backend = gpu.GetBackend();
        Skip.If(backend is null, "No active backend.");
        var cpu = new CpuEngine();

        var rng = new Random(903);
        var xHost = RandomTensor(rng, new[] { 16, 64, 4 }, -2f, 2f); // 16 KB
        var xGpu = gpu.TensorAddScalar(xHost, 0f);

        _ = gpu.TensorFastWalshHadamard(xGpu, blockSize: 64, axis: 1);
        backend.Synchronize();

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        Tensor<float> y;
        long allocBytes, readbacks;
        string[] fallbacks;
        var sw = new Stopwatch();
        try
        {
            GpuLaunchProbe.Reset();
            long allocBefore = ManagedAllocationCounter.CurrentThread();
            sw.Start();
            y = gpu.TensorFastWalshHadamard(xGpu, blockSize: 64, axis: 1);
            sw.Stop();
            allocBytes = ManagedAllocationCounter.CurrentThread() - allocBefore;
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
        }

        _output.WriteLine($"FWHT: elapsed={sw.Elapsed.TotalMilliseconds:F3} ms, alloc={allocBytes} B, readbacks={readbacks} B");

        AssertResident(y, "TensorFastWalshHadamard");
        Assert.Equal(0, readbacks);
        Assert.Empty(fallbacks);
        Assert.True(allocBytes < 65536, $"FWHT allocated {allocBytes} B; expected < 65536 B.");
        AssertClose(cpu.TensorFastWalshHadamard(xHost, blockSize: 64, axis: 1), y, 1e-4f, "TensorFastWalshHadamard");
    }

    [SkippableFact]
    public void GruSequence_NullOptionalInputs_ForwardAndBackwardStayResident_AndMatchCpu()
    {
        var gpu = RequireBackend<IFusedLstmSequenceTraining>("IFusedLstmSequenceTraining");
        var backend = gpu.GetBackend();
        Skip.If(backend is null, "No active backend.");
        var cpu = new CpuEngine();

        const int batch = 4, seqLen = 6, inSize = 8, hidden = 12;
        var rng = new Random(904);
        var xHost = RandomTensor(rng, new[] { batch, seqLen, inSize }, -0.5f, 0.5f);
        var wIhHost = RandomTensor(rng, new[] { 3 * hidden, inSize }, -0.3f, 0.3f);
        var wHhHost = RandomTensor(rng, new[] { 3 * hidden, hidden }, -0.3f, 0.3f);

        var xGpu = gpu.TensorAddScalar(xHost, 0f);
        var wIhGpu = gpu.TensorAddScalar(wIhHost, 0f);
        var wHhGpu = gpu.TensorAddScalar(wHhHost, 0f);

        // Warmup inference & backward
        _ = gpu.GruSequenceForward(xGpu, null, wIhGpu, wHhGpu, null, null, out _, returnSequences: true, resetAfter: true);
        backend.Synchronize();

        // CPU reference forward + backward
        Tensor<float> cpuSeq;
        Tensor<float> cpuDx, cpuDwi, cpuDwh;
        using (var cpuTape = new GradientTape<float>())
        {
            var prevEngine = AiDotNetEngine.Current;
            AiDotNetEngine.Current = cpu;
            try
            {
                cpuSeq = cpu.GruSequenceForward(xHost, null, wIhHost, wHhHost, null, null, out _, returnSequences: true, resetAfter: true);
                var loss = cpu.ReduceSum(cpuSeq, new[] { 0, 1, 2 }, keepDims: false);
                var grads = cpuTape.ComputeGradients(loss, new[] { xHost, wIhHost, wHhHost });
                cpuDx = grads[xHost];
                cpuDwi = grads[wIhHost];
                cpuDwh = grads[wHhHost];
            }
            finally
            {
                AiDotNetEngine.Current = prevEngine;
            }
        }

        // GPU forward + backward under tape with null h0, bIh, bHh
        Tensor<float> gpuSeq, gpuDx, gpuDwi, gpuDwh;
        long allocBytes, readbacks;
        string[] fallbacks;
        var sw = new Stopwatch();
        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        var prevCur = AiDotNetEngine.Current;
        AiDotNetEngine.Current = gpu;
        try
        {
            using var gpuTape = new GradientTape<float>();
            GpuLaunchProbe.Reset();
            long allocBefore = ManagedAllocationCounter.CurrentThread();
            sw.Start();
            gpuSeq = gpu.GruSequenceForward(xGpu, null, wIhGpu, wHhGpu, null, null, out _, returnSequences: true, resetAfter: true);
            var loss = gpu.ReduceSum(gpuSeq, new[] { 0, 1, 2 }, keepDims: false);
            var grads = gpuTape.ComputeGradients(loss, new[] { xGpu, wIhGpu, wHhGpu });
            gpuDx = grads[xGpu];
            gpuDwi = grads[wIhGpu];
            gpuDwh = grads[wHhGpu];
            sw.Stop();
            allocBytes = ManagedAllocationCounter.CurrentThread() - allocBefore;
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            AiDotNetEngine.Current = prevCur;
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
        }

        _output.WriteLine($"GRU fwd+bwd (null optionals): elapsed={sw.Elapsed.TotalMilliseconds:F3} ms, alloc={allocBytes} B, readbacks={readbacks} B");

        AssertResident(gpuSeq, "GruSequenceForward");
        AssertResident(gpuDx, "GruSequence dX");
        AssertResident(gpuDwi, "GruSequence dWih");
        AssertResident(gpuDwh, "GruSequence dWhh");
        Assert.Equal(0, readbacks);
        Assert.Empty(fallbacks);
        Assert.True(allocBytes < 131072, $"GRU fwd+bwd allocated {allocBytes} B; expected < 131072 B.");

        AssertClose(cpuSeq, gpuSeq, 1e-4f, "GruSequence output");
        AssertClose(cpuDx, gpuDx, 1e-4f, "GruSequence dX");
        AssertClose(cpuDwi, gpuDwi, 1e-4f, "GruSequence dWih");
        AssertClose(cpuDwh, gpuDwh, 1e-4f, "GruSequence dWhh");
    }

    [SkippableFact]
    public void StateAssignAndInt32Copy_AvoidExtraHostArrayAlloc_AndStayResident()
    {
        var gpu = RequireGpu();
        var backend = gpu.GetBackend();
        Skip.If(backend is null, "No active backend.");

        var rng = new Random(905);
        var s0 = gpu.TensorAddScalar(RandomTensor(rng, new[] { 64, 64 }), 0f);
        var s1 = gpu.TensorAddScalar(RandomTensor(rng, new[] { 64, 64 }), 0f);
        var n0Host = RandomTensor(rng, new[] { 64, 64 }, -3f, 3f);
        var n1Host = RandomTensor(rng, new[] { 64, 64 }, -3f, 3f);
        var n0 = gpu.TensorAddScalar(n0Host, 0f);
        var n1 = gpu.TensorAddScalar(n1Host, 0f);
        var states = new[] { s0, s1 };
        var nexts = new[] { n0, n1 };

        // 256 KB int32 tensor (above LOH 85 KB threshold) into a numeric-pinned destination. The raw-int32 destination
        // path is covered by Int32CopyIntoRawInt32ResidentDestination_AvoidsHostArrayAlloc_AndKeepsRawRepresentation.
        const int intLen = 65536;
        var intSrc = new Tensor<int>(new[] { intLen });
        var intArr = intSrc.GetDataArray();
        for (int i = 0; i < intLen; i++) intArr[i] = (i * 17) & 1023;
        var intDstNumeric = new Tensor<int>(new[] { intLen });
        gpu.PinLeafResident(intDstNumeric);

        // Warmup
        gpu.AssignStateInPlace(s0, n0);
        gpu.AssignStatesInPlace(states, nexts);
        gpu.TensorCopy(intSrc, intDstNumeric);
        backend.Synchronize();

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        long assignAlloc, intCopyNumericAlloc, readbacks;
        string[] fallbacks;
        try
        {
            GpuLaunchProbe.Reset();
            long b1 = ManagedAllocationCounter.CurrentThread();
            gpu.AssignStateInPlace(s0, n0);
            gpu.AssignStatesInPlace(states, nexts);
            assignAlloc = ManagedAllocationCounter.CurrentThread() - b1;

            long b2 = ManagedAllocationCounter.CurrentThread();
            gpu.TensorCopy(intSrc, intDstNumeric);
            intCopyNumericAlloc = ManagedAllocationCounter.CurrentThread() - b2;

            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
        }

        _output.WriteLine($"StateAssign alloc={assignAlloc} B; Int32 TensorCopy numeric={intCopyNumericAlloc} B; readbacks={readbacks} B");

        AssertResident(s0, "state0");
        AssertResident(s1, "state1");
        Assert.Equal(0, readbacks);
        Assert.Empty(fallbacks);
        Assert.True(assignAlloc < 8192, $"AssignState/AssignStates allocated {assignAlloc} B; expected < 8192 B.");
        // Numeric upload still converts int[] -> float[] (262,144 B), avoiding the extra 262,144 B ToArray() copy (was ~524 KB).
        Assert.True(intCopyNumericAlloc < 327680,
            $"Int32 numeric TensorCopy of 262144 B allocated {intCopyNumericAlloc} B; expected < 327680 B (avoiding extra ToArray LOH copy).");
        Assert.False(intDstNumeric._gpuBufferContainsRawInt32, "Numeric-pinned destination must stay float-encoded.");

        AssertClose(n0Host, s0, 0f, "state0");
        AssertClose(n1Host, s1, 0f, "state1");
        Assert.Equal(intArr, intDstNumeric.GetDataArray());
    }

    [SkippableFact]
    public void Int32CopyIntoRawInt32ResidentDestination_AvoidsHostArrayAlloc_AndKeepsRawRepresentation()
    {
        // TryCopyFloatIndicesToInt32OnDevice is the engine path that binds a genuinely raw-int32 device buffer
        // (bufferContainsRawInt32) to a Tensor<int>; it needs the resident index-conversion kernel.
        var gpu = RequireBackend<IResidentIndexBackend>("IResidentIndexBackend");
        var backend = gpu.GetBackend();
        Skip.If(backend is null, "No active backend.");

        const int intLen = 65536; // 256 KB int32 (above the 85 KB LOH threshold)
        var seedHost = new Tensor<float>(new[] { intLen });
        for (int i = 0; i < intLen; i++) seedHost[i] = (i * 31) & 2047;
        var seedGpu = gpu.TensorAddScalar(seedHost, 0f);
        var intDstRaw = new Tensor<int>(new[] { intLen });
        Assert.True(gpu.TryCopyFloatIndicesToInt32OnDevice(seedGpu, intDstRaw),
            "TryCopyFloatIndicesToInt32OnDevice must bind a raw-int32 device buffer on an IResidentIndexBackend.");
        Assert.True(intDstRaw._gpuBufferContainsRawInt32, "Destination must hold a raw-int32 device buffer before the copy.");
        var seedExpected = new int[intLen];
        for (int i = 0; i < intLen; i++) seedExpected[i] = (i * 31) & 2047;
        Assert.Equal(seedExpected, intDstRaw.ToArray());

        var intSrc = new Tensor<int>(new[] { intLen });
        var intArr = intSrc.GetDataArray();
        for (int i = 0; i < intLen; i++) intArr[i] = (i * 17) & 1023;

        // Warmup (JIT and lazy caches), then restore the raw binding with fresh seed content for the measured copy.
        gpu.TensorCopy(intSrc, intDstRaw);
        backend!.Synchronize();
        Assert.True(gpu.TryCopyFloatIndicesToInt32OnDevice(seedGpu, intDstRaw));
        Assert.True(intDstRaw._gpuBufferContainsRawInt32, "Destination must hold a raw-int32 device buffer before the measured copy.");
        backend.Synchronize();

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        long rawAlloc, readbacks;
        string[] fallbacks;
        try
        {
            GpuLaunchProbe.Reset();
            long before = ManagedAllocationCounter.CurrentThread();
            gpu.TensorCopy(intSrc, intDstRaw);
            rawAlloc = ManagedAllocationCounter.CurrentThread() - before;
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
        }

        _output.WriteLine($"Int32 raw TensorCopy alloc={rawAlloc} B; readbacks={readbacks} B");

        Assert.True(intDstRaw._gpuBufferContainsRawInt32, "Destination must keep its raw-int32 device representation after the copy.");
        Assert.Equal(0, readbacks);
        Assert.Empty(fallbacks);
        Assert.True(rawAlloc < 65536,
            $"Int32 raw TensorCopy of 262144 B allocated {rawAlloc} B; expected < 65536 B (avoiding ToArray LOH copy).");
        Assert.Equal(intArr, intDstRaw.ToArray());
    }
}
