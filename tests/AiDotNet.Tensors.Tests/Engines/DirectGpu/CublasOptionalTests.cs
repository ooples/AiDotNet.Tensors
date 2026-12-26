#if NETCOREAPP
using System;
using System.Linq;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.Gpu;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// #1265: cuBLAS is optional. With cuBLAS forced off, every public GEMM entry point that used to call cuBLAS runs the
/// generated kernels instead and reproduces its cuBLAS result (taken on the same backend with cuBLAS on): FP32 in every
/// transpose form, batched, on a caller's stream, and FP16 / BF16 / FP64. The dispatch counter proves the fallback, not
/// cuBLAS, produced each result.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class CublasOptionalTests
{
    private readonly ITestOutputHelper _output;

    public CublasOptionalTests(ITestOutputHelper output) => _output = output;

    private static CudaBackend RequireBackend()
    {
        var backend = new CudaBackend();
        if (!backend.IsAvailable || !backend.IsCublasAvailable)
        {
            backend.Dispose();
            Skip.If(true, "Needs CUDA with cuBLAS installed, to compare the fallback against.");
        }
        return backend;
    }

    private static float[] Values(int count, int seed)
    {
        var random = new Random(seed);
        var values = new float[count];
        for (int i = 0; i < values.Length; i++) values[i] = (float)(random.NextDouble() * 2 - 1);
        return values;
    }

    // Halves (or doubles) packed bit-for-bit into a float buffer, padded to whole floats.
    private static IGpuBuffer HalfBuffer(CudaBackend backend, float[] values)
    {
        var halves = values.Select(v => (Half)v).ToArray();
        var packed = new float[(halves.Length + 1) / 2];
        MemoryMarshal.Cast<Half, byte>(halves.AsSpan()).CopyTo(MemoryMarshal.Cast<float, byte>(packed.AsSpan()));
        return backend.AllocateBuffer(packed);
    }

    private static float[] DownloadHalves(CudaBackend backend, IGpuBuffer buffer, int count) =>
        MemoryMarshal.Cast<float, Half>(backend.DownloadBuffer(buffer)).Slice(0, count).ToArray().Select(h => (float)h).ToArray();

    private static IGpuBuffer DoubleBuffer(CudaBackend backend, double[] values) =>
        backend.AllocateBuffer(MemoryMarshal.Cast<double, float>(values).ToArray());

    private static double[] DownloadDoubles(CudaBackend backend, IGpuBuffer buffer, int count) =>
        MemoryMarshal.Cast<float, double>(backend.DownloadBuffer(buffer)).Slice(0, count).ToArray();

    private static double Relative(float[] expected, float[] actual) =>
        Relative(expected.Select(v => (double)v).ToArray(), actual.Select(v => (double)v).ToArray());

    private static double Relative(double[] expected, double[] actual)
    {
        double largest = 1e-300, worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            largest = Math.Max(largest, Math.Abs(expected[i]));
            double difference = Math.Abs(actual[i] - expected[i]);
            worst = Math.Max(worst, double.IsNaN(difference) ? double.PositiveInfinity : difference);
        }
        return worst / largest;
    }

    // Runs `run` with cuBLAS on, then off, from the same initial output, and returns both outputs; asserts the second
    // went through the fallback.
    private (T[] Cublas, T[] Fallback) Both<T>(CudaBackend backend, Func<IGpuBuffer> freshOutput,
        Action<IGpuBuffer> run, Func<IGpuBuffer, T[]> read, string what)
    {
        backend.CublasEnabledOverride = true;
        T[] cublas;
        using (var c = freshOutput())
        {
            run(c);
            cublas = read(c);
        }
        backend.CublasEnabledOverride = false;
        long before = backend.FallbackGemmDispatchCount;
        T[] fallback;
        using (var c = freshOutput())
        {
            run(c);
            fallback = read(c);
        }
        Assert.True(backend.FallbackGemmDispatchCount > before, $"{what}: the fallback did not run");
        backend.CublasEnabledOverride = null;
        return (cublas, fallback);
    }

    // The thread's cuBLAS handle exists, but the only workspace is lent to an op on another thread.
    [SkippableFact]
    public void TightModelBudgetUsesTheWorkspaceFreeGemmWhenAnotherOpHoldsTheOnlyWorkspace()
    {
        using var backend = RequireCuda();
        Skip.IfNot(backend.IsCublasAvailable, "Needs cuBLAS.");
        const int budget = 2 * 1024 * 1024;
        var tight = new GpuOpGate { ModelMemory = ModelGpuMemory.Create(backend, (double)budget / backend.GlobalMemoryBytes)! };
        var unlimited = new GpuOpGate();
        var wait = TimeSpan.FromSeconds(60);
        using (unlimited.Enter(backend)) Assert.True(backend.CublasBindingForTests.HasScratch);
        Assert.Equal((1, 1), backend.CublasScratchCountsForTests);

        using var held = new System.Threading.ManualResetEventSlim();
        using var release = new System.Threading.ManualResetEventSlim();
        var other = System.Threading.Tasks.Task.Factory.StartNew(() =>
        {
            using var op = unlimited.Enter(backend);
            bool borrowed = backend.CublasBindingForTests.HasScratch;
            held.Set();
            return borrowed && release.Wait(wait);
        }, System.Threading.CancellationToken.None, System.Threading.Tasks.TaskCreationOptions.LongRunning,
            System.Threading.Tasks.TaskScheduler.Default);
        try
        {
            Assert.True(held.Wait(wait));
            Assert.Equal((1, 0), backend.CublasScratchCountsForTests);
            Assert.Equal(new float[] { 50, 122 }, TightGemm());
            Assert.Equal(CudaGemmDispatchPath.GeneratedFallback, backend.LastGemmDispatchPath);
            Assert.Equal((1, 0), backend.CublasScratchCountsForTests);
        }
        finally { release.Set(); }
        Assert.True(other.Wait(wait) && other.Result);

        // Returned, the same workspace serves the tight model: it allocates nothing.
        long fallbacks = backend.FallbackGemmDispatchCount;
        Assert.Equal(new float[] { 50, 122 }, TightGemm());
        Assert.Equal(fallbacks, backend.FallbackGemmDispatchCount);
        Assert.Equal((1, 1), backend.CublasScratchCountsForTests);

        float[] TightGemm()
        {
            using var op = tight.Enter(backend);
            using var a = backend.AllocateBuffer(new float[] { 1, 2, 3, 4, 5, 6 });
            using var b = backend.AllocateBuffer(new float[] { 7, 8, 9 });
            using var c = backend.AllocateBuffer(new float[] { 1, 3 });
            backend.Gemm(a, b, c, 2, 1, 3);
            return backend.DownloadBuffer(c);
        }
    }

    // Room for the workspace when the GEMM asks, and none when it is allocated: another op of the model took it meanwhile.
    [SkippableTheory]
    [InlineData(0, false)]
    [InlineData(1, false)]
    [InlineData(0, true)]
    [InlineData(1, true)]
    public void AWorkspaceRefusedAfterTheBudgetCheck_LeavesTheOpWithoutOne(int refusedAllocation, bool capture)
    {
        // Asked of another backend: asking makes a handle and its workspace, which this one must not have yet.
        using (var probe = RequireCuda()) Skip.IfNot(probe.IsCublasAvailable, "Needs cuBLAS.");
        using var backend = new CudaBackend();
        const int budget = 24 * 1024 * 1024, n = 160;
        var memory = ModelGpuMemory.Create(backend, (double)budget / backend.GlobalMemoryBytes)!;
        var gate = new GpuOpGate { ModelMemory = memory };
        IGpuBuffer? other = null;
        backend.BeforeCublasScratchAllocationForTests = allocation =>
        {
            if (allocation != refusedAllocation) return;
            other = TakeTheRest(backend, memory);
        };
        using (gate.Enter(backend))
        {
            if (capture) CudaBackend.PrepareForExternalCapture(backend);
            else
            {
                using var a = backend.AllocateBuffer(Enumerable.Repeat(1f, n * n).ToArray());
                using var b = backend.AllocateBuffer(Enumerable.Repeat(2f, n * n).ToArray());
                using var c = backend.AllocateBuffer(Enumerable.Repeat(3f, n * n).ToArray());
                backend.Gemm(a, b, c, n, n, n, alpha: 0.5f, beta: 2f);
                Assert.All(backend.DownloadBuffer(c), value => Assert.Equal(n + 6f, value));
                Assert.Equal(CudaGemmDispatchPath.GeneratedFallback, backend.LastGemmDispatchPath);
            }
        }   // a refusal noted inside the op would be thrown here
        Assert.NotNull(other);
        Assert.Equal(0, backend.CublasScratchCountsForTests.Total);
        other!.Dispose();
        Assert.Equal(0L, memory.AllocatedBytes + memory.ReservedBytes);
    }

    // A missing prerequisite skips; a backend that fails to start with both present is a fault.
    private static CudaBackend RequireCuda()
    {
        Skip.IfNot(CudaBackend.IsCudaAvailable, "The CUDA driver or NVRTC is unavailable.");
        var backend = new CudaBackend();
        if (backend.IsAvailable) return backend;
        backend.Dispose();
        throw new InvalidOperationException("CUDA and NVRTC were detected, but the CUDA backend failed to initialize.");
    }

    // A route chosen while the model had no room to try them all serves that model until it has, and nobody else.
    [SkippableFact]
    public void ARouteChosenWithoutRoomForSplitKIsMeasuredAgainOnceThereIsRoom()
    {
        using var backend = RequireCuda();
        Skip.IfNot(backend.IsCublasAvailable && CuBlasLtMatmul.IsAvailable, "Needs cuBLAS and cuBLASLt.");
        const int budget = 24 * 1024 * 1024, n = 56, k = 8192, asDispatched = -1;
        var tight = ModelGpuMemory.Create(backend, (double)budget / backend.GlobalMemoryBytes)!;
        string? previousCache = AiDotNet.Tensors.Helpers.Autotune.AutotuneCache.CachePath;
        string cache = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "route-" + Guid.NewGuid().ToString("N"));
        AiDotNet.Tensors.Helpers.Autotune.AutotuneCache.CachePath = cache;   // no choice recorded by an earlier run
        try
        {
            using var a = backend.AllocateBuffer(Enumerable.Repeat(1f, n * k).ToArray());
            using var b = backend.AllocateBuffer(Enumerable.Repeat(0.5f, n * k).ToArray());
            using var c = backend.AllocateBuffer(new float[n * n]);
            void Run(int measurements)
            {
                Assert.True(backend.RunAutocastGemmRouteForTest(asDispatched, 0, false, false, n, n, k, a, n, b, k, c, n, 1f, 0f,
                    PrecisionMode.Float16));
                Assert.All(backend.DownloadBuffer(c), value => Assert.Equal(k * 0.5f, value));
                Assert.Equal(measurements, backend.AutocastRouteMeasurementsForTest);
            }
            var gate = new GpuOpGate { ModelMemory = tight };
            using (gate.Enter(backend))
            {
                Assert.True(backend.CublasBindingForTests.HasScratch);
                using (TakeTheRest(backend, tight))
                {
                    Run(1);
                    Run(1);   // not timed again at every GEMM while there is still no room
                }
                Run(2);
            }
            using (new GpuOpGate().Enter(backend)) Run(2);   // every route was tried: the choice now serves all models
        }
        finally
        {
            AiDotNet.Tensors.Helpers.Autotune.AutotuneCache.CachePath = previousCache;
            if (System.IO.Directory.Exists(cache)) System.IO.Directory.Delete(cache, recursive: true);
        }
    }

    private static BufferGroup TakeTheRest(CudaBackend backend, ModelGpuMemory memory)
    {
        int free = 1;
        while (memory.CanFit(2L * free * sizeof(float))) free *= 2;
        var taken = new System.Collections.Generic.List<IGpuBuffer>();
        for (; free > 0; free /= 2)
            if (memory.CanFit((long)free * sizeof(float))) taken.Add(backend.AllocateBuffer(free));
        return new BufferGroup(taken);
    }

    // The split-K route is one of several that compute the same product, and only it needs buffers of its own.
    [SkippableFact]
    public void AnAutocastGemmTakesAnotherRouteWhenTheSplitKBuffersDoNotFitTheBudget()
    {
        using var backend = RequireCuda();
        Skip.IfNot(backend.IsCublasAvailable, "Needs cuBLAS.");
        const int budget = 24 * 1024 * 1024, n = 64, k = 8192, splitK = 2, classic = 1;
        var memory = ModelGpuMemory.Create(backend, (double)budget / backend.GlobalMemoryBytes)!;
        var gate = new GpuOpGate { ModelMemory = memory };
        using (gate.Enter(backend))
        {
            Assert.True(backend.CublasBindingForTests.HasScratch);
            using var a = backend.AllocateBuffer(Enumerable.Repeat(1f, n * k).ToArray());
            using var b = backend.AllocateBuffer(Enumerable.Repeat(0.5f, n * k).ToArray());
            using var c = backend.AllocateBuffer(new float[n * n]);
            bool Run(int route) => backend.RunAutocastGemmRouteForTest(route, 8, false, false, n, n, k, a, n, b, k, c, n,
                1f, 0f, PrecisionMode.Float16);
            using (TakeTheRest(backend, memory))
            {
                Assert.False(Run(splitK));
                Assert.True(Run(classic));
                Assert.All(backend.DownloadBuffer(c), value => Assert.Equal(k * 0.5f, value));
            }
            Assert.True(Run(splitK));   // there is room again
            Assert.All(backend.DownloadBuffer(c), value => Assert.Equal(k * 0.5f, value));
        }   // a refusal noted inside the op would be thrown here
    }

    // A device that refused a workspace is not asked again for a while; that must not hide that this model has no room.
    [SkippableFact]
    public void ATightModelBudgetIsSeenDuringThePauseAfterTheDeviceRefusedAWorkspace()
    {
        using (var probe = RequireCuda()) Skip.IfNot(probe.IsCublasAvailable, "Needs cuBLAS.");
        using var backend = new CudaBackend { FailCublasScratchForTests = true };
        using (new GpuOpGate().Enter(backend)) Assert.False(backend.CublasBindingForTests.HasScratch);
        Assert.Equal(1, backend.CublasScratchAttemptsForTests);   // the pause began

        var tight = new GpuOpGate { ModelMemory = ModelGpuMemory.Create(backend, 1024.0 * 1024 / backend.GlobalMemoryBytes)! };
        using (tight.Enter(backend)) Assert.True(backend.WorksWithoutScratchForBudget());
        var roomy = new GpuOpGate { ModelMemory = ModelGpuMemory.Create(backend, 1)! };
        using (roomy.Enter(backend)) Assert.False(backend.WorksWithoutScratchForBudget());
        Assert.Equal(1, backend.CublasScratchAttemptsForTests);
    }

    private sealed class BufferGroup(System.Collections.Generic.List<IGpuBuffer> buffers) : IGpuBuffer
    {
        public int Size => buffers.Count;
        public long SizeInBytes => buffers.Sum(buffer => buffer.SizeInBytes);
        public IntPtr Handle => IntPtr.Zero;
        public GpuElementType ElementType => GpuElementType.Float32;
        public void Dispose() => buffers.ForEach(buffer => buffer.Dispose());
    }

    [SkippableFact]
    public void PreparingACaptureDoesNotRefuseAModelWithoutRoomForAWorkspace()
    {
        using var backend = RequireCuda();
        const int budget = 2 * 1024 * 1024;
        var memory = ModelGpuMemory.Create(backend, (double)budget / backend.GlobalMemoryBytes)!;
        var gate = new GpuOpGate { ModelMemory = memory };
        // A refusal inside the op would be thrown again as the op ends.
        using (gate.Enter(backend)) CudaBackend.PrepareForExternalCapture(backend);
        Assert.Equal(0, backend.CublasScratchCountsForTests.Total);
        Assert.Equal(0L, memory.AllocatedBytes + memory.ReservedBytes);

        // Another model is not kept from having one. Asked only now: it creates a handle, which the budget above must see.
        Skip.IfNot(backend.IsCublasAvailable, "Needs cuBLAS.");
        using (new GpuOpGate().Enter(backend)) CudaBackend.PrepareForExternalCapture(backend);
        Assert.True(backend.CublasScratchCountsForTests.Total > 0);
    }

    [SkippableFact]
    public void TightModelBudgetUsesWorkspaceFreeFp32GemmAndStillRejectsOversizedInput()
    {
        // Do not probe IsCublasAvailable first. That would allocate a handle before the model
        // budget applies, hiding the first-use failure that this test guards against.
        using var backend = RequireCuda();
        const int budget = 2 * 1024 * 1024;
        Assert.True(backend.GlobalMemoryBytes > budget);
        var memory = ModelGpuMemory.Create(backend, (double)budget / backend.GlobalMemoryBytes)!;
        var gate = new GpuOpGate { ModelMemory = memory };
        using (gate.Enter(backend))
        {
            using var a = backend.AllocateBuffer(new float[] { 1, 2, 3, 4, 5, 6 });
            using var b = backend.AllocateBuffer(new float[] { 7, 8, 9 });
            long before = backend.FallbackGemmDispatchCount;
            for (int i = 0; i < 2; i++)
            {
                using var c = backend.AllocateBuffer(new float[] { 1, 3 });
                long live = memory.AllocatedBytes;
                backend.Gemm(a, b, c, 2, 1, 3, alpha: 2, beta: -1);
                Assert.Equal(new float[] { 99, 241 }, backend.DownloadBuffer(c));
                Assert.Equal(live, memory.AllocatedBytes);
            }
            Assert.Equal(before + 2, backend.FallbackGemmDispatchCount);
        }
        Assert.Equal(0L, memory.AllocatedBytes);
        Assert.Throws<OutOfMemoryException>(() =>
        {
            using var op = gate.Enter(backend);
            using var unexpected = backend.AllocateBuffer(budget);
        });
        Assert.Equal(0L, memory.ReservedBytes);
    }

    [SkippableFact]
    public void Fp32Entries_ReproduceCublas_WithoutIt()
    {
        using var backend = RequireBackend();
        bool? previous = AiDotNet.Tensors.Helpers.BlasProvider.GetThreadLocalDeterministicMode();
        try
        {
            // Strict FP32 on both sides, so the fallback is compared like for like.
            AiDotNet.Tensors.Helpers.BlasProvider.SetThreadLocalDeterministicMode(true);
            foreach (var (m, n, k) in new[] { (67, 129, 95), (128, 256, 64), (1, 300, 33) })
            {
                float[] hostC = Values(m * n, 9);
                using var a = backend.AllocateBuffer(Values(m * k, 1));
                using var b = backend.AllocateBuffer(Values(k * n, 2));
                using var bT = backend.AllocateBuffer(Values(n * k, 3));   // B stored N x K for MatMulTransposed
                using var aT = backend.AllocateBuffer(Values(k * m, 4));   // A stored K x M for MatMulTransposedA
                Func<IGpuBuffer> output = () => backend.AllocateBuffer(hostC);
                float[] Read(IGpuBuffer c) => backend.DownloadBuffer(c);
                void Expect((float[] Cublas, float[] Fallback) r, string what)
                {
                    double relative = Relative(r.Cublas, r.Fallback);
                    _output.WriteLine($"{what} M{m} N{n} K{k}: {relative:G3}");
                    Assert.True(relative <= 1e-4, $"{what} M{m} N{n} K{k}: fallback differs from cuBLAS by {relative:G3}");
                }

                backend.GemmRoutingEnabled = false;   // keep routing out of it: this compares cuBLAS and the fallback
                // Likewise the small-shape kernels (#1410): they would serve the smaller shapes before either side.
                backend.SmallGemmRoutesEnabled = false;
                // And the declared GEMM slot: it takes alpha = 1, beta = 0 calls (MatMulTransposedA here) on both sides.
                backend.DeclaredKernelsSwitch = false;
                Expect(Both(backend, output, c => backend.Gemm(a, b, c, m, n, k, 0.5f, 2f), Read, "Gemm"), "Gemm");
                Expect(Both(backend, output, c => backend.MatMulTransposed(a, bT, c, m, n, k, 1.5f, -1f), Read, "MatMulTransposed"),
                    "MatMulTransposed");
                Expect(Both(backend, output, c => backend.MatMulTransposedA(aT, b, c, m, n, k), Read, "MatMulTransposedA"),
                    "MatMulTransposedA");
                Expect(Both(backend, output, c => backend.GemmAsync(a, b, c, m, n, k, 1f, 0.5f, backend.DefaultStream), c =>
                {
                    backend.Synchronize();
                    return Read(c);
                }, "GemmAsync"), "GemmAsync");
            }

            const int batch = 3, bm = 40, bn = 36, bk = 52;
            using var ba = backend.AllocateBuffer(Values(batch * bm * bk, 5));
            using var bb = backend.AllocateBuffer(Values(batch * bk * bn, 6));
            var batched = Both(backend, () => backend.AllocateBuffer(Values(batch * bm * bn, 7)),
                c => backend.BatchedGemm(ba, bb, c, bm, bn, bk, batch, -1.5f, 0.25f), c => backend.DownloadBuffer(c), "BatchedGemm");
            Assert.True(Relative(batched.Cublas, batched.Fallback) <= 1e-4);
        }
        finally
        {
            AiDotNet.Tensors.Helpers.BlasProvider.SetThreadLocalDeterministicMode(previous);
        }
    }

    [SkippableFact]
    public void UseCublasFalse_RunsTheGeneratedKernels_EvenWithCublasInstalled()
    {
        using var backend = RequireBackend();
        backend.GemmRoutingEnabled = false;
        // The small-shape kernels (#1410) are generated too, but they are not the fallback GEMM this test counts.
        backend.SmallGemmRoutesEnabled = false;
        // Nor is the declared GEMM slot, which serves alpha = 1, beta = 0 calls before either.
        backend.DeclaredKernelsSwitch = false;
        const int m = 33, n = 65, k = 17;
        using var a = backend.AllocateBuffer(Values(m * k, 1));
        using var b = backend.AllocateBuffer(Values(k * n, 2));
        using var c = backend.AllocateBuffer(m * n);
        // Push, not Current + SetCurrent(prior): that "restore" leaves a determinism override on this thread (#1221),
        // which made every later test on it ignore SetDeterministicMode(false).
        bool? priorOverride = AiDotNet.Tensors.Helpers.BlasProvider.GetThreadLocalDeterministicMode();
        long before = backend.FallbackGemmDispatchCount;
        using (AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Push(
                   new AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions { UseCublas = false }))
        {
            backend.Gemm(a, b, c, m, n, k);
            Assert.Equal(before + 1, backend.FallbackGemmDispatchCount);
            // The reported route is the one that ran, not the cuBLAS slot it ran in.
            Assert.Equal(CudaGemmDispatchPath.GeneratedFallback, backend.LastGemmDispatchPath);
        }
        using (AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Push(
                   new AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions { UseCublas = true }))
        {
            backend.Gemm(a, b, c, m, n, k);
            Assert.Equal(before + 1, backend.FallbackGemmDispatchCount);   // cuBLAS again
            Assert.Equal(CudaGemmDispatchPath.Cublas, backend.LastGemmDispatchPath);
        }
        Assert.Equal(priorOverride, AiDotNet.Tensors.Helpers.BlasProvider.GetThreadLocalDeterministicMode());
    }

    [SkippableFact]
    public void HalfAndDoubleEntries_ReproduceCublas_WithoutIt()
    {
        using var backend = RequireBackend();
        Skip.IfNot(backend.SupportsHgemm, "Needs FP16 GEMM support.");
        const int m = 48, n = 72, k = 40;
        float[] hostA = Values(m * k, 1), hostB = Values(k * n, 2);
        using var a16 = HalfBuffer(backend, hostA);
        using var b16 = HalfBuffer(backend, hostB);

        // FP16 in / FP32 out: both accumulate in FP32.
        var fp32Out = Both(backend, () => backend.AllocateBuffer(m * n),
            c => backend.GemmFp16In32fOut(a16, b16, c, m, n, k), c => backend.DownloadBuffer(c), "GemmFp16In32fOut");
        Assert.True(Relative(fp32Out.Cublas, fp32Out.Fallback) <= 1e-4);

        var gemmFp16 = Both(backend, () => backend.AllocateBuffer(Values(m * n, 3)),
            c => backend.GemmFp16(a16, b16, c, m, n, k, 0.5f, 2f), c => backend.DownloadBuffer(c), "GemmFp16");
        Assert.True(Relative(gemmFp16.Cublas, gemmFp16.Fallback) <= 1e-4);

        // FP16 out: one FP16 rounding each side (cuBLAS's Hgemm also accumulates in FP16).
        var hgemm = Both(backend, () => HalfBuffer(backend, new float[m * n]),
            c => backend.Hgemm(a16, b16, c, m, n, k), c => DownloadHalves(backend, c, m * n), "Hgemm");
        double hgemmRelative = Relative(hgemm.Cublas, hgemm.Fallback);
        _output.WriteLine($"Hgemm: {hgemmRelative:G3}");
        Assert.True(hgemmRelative <= 1e-2);

        var halfOut = Both(backend, () => HalfBuffer(backend, Values(m * n, 4)),
            c => backend.GemmFp16HalfOut(a16, b16, c, m, n, k, 0.5f, 2f), c => DownloadHalves(backend, c, m * n), "GemmFp16HalfOut");
        Assert.True(Relative(halfOut.Cublas, halfOut.Fallback) <= 5e-3);

        // FP64 batched fanout.
        const int batch = 2;
        var random = new Random(11);
        double[] da = Enumerable.Range(0, batch * m * k).Select(_ => random.NextDouble() - 0.5).ToArray();
        double[] db = Enumerable.Range(0, batch * k * n).Select(_ => random.NextDouble() - 0.5).ToArray();
        using var a64 = DoubleBuffer(backend, da);
        using var b64 = DoubleBuffer(backend, db);
        using var streamPool = new AiDotNet.Tensors.Engines.Gpu.GpuStreamPool(backend);
        using var scheduler = new AiDotNet.Tensors.Engines.Gpu.GpuStreamScheduler(streamPool);
        var dgemm = Both(backend, () => DoubleBuffer(backend, new double[batch * m * n]),
            c => backend.BatchedDgemmFanout(a64, b64, c, m, n, k, batch, scheduler, 1.25, 0),
            c => DownloadDoubles(backend, c, batch * m * n), "BatchedDgemmFanout");
        double dgemmRelative = Relative(dgemm.Cublas, dgemm.Fallback);
        _output.WriteLine($"BatchedDgemmFanout: {dgemmRelative:G3}");
        Assert.True(dgemmRelative <= 1e-12);
    }
}
#endif
