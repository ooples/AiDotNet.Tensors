// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.IO;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Helpers.Autotune;
using CublasStatus = AiDotNet.Tensors.Engines.DirectGpu.CUDA.CublasStatus;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// cuBLASLt's measured algorithm choice is made per tuning class, not per exact problem: a GEMM whose row count changes
/// from call to call (a grouped GEMM's per-group rows) used to time eight candidates and write one autotune record for
/// every new row count -- thousands per training run, each with a disk lookup and a file write on the GEMM's thread.
/// </summary>
[Collection("VulkanGlobalState")]
public sealed class CuBlasLtTuningClassTests : IClassFixture<DirectGpuTensorEngineTestFixture>
{
    private readonly DirectGpuTensorEngineTestFixture _fixture;

    public CuBlasLtTuningClassTests(DirectGpuTensorEngineTestFixture fixture) => _fixture = fixture;

    private static float[] Data(int n, double a, double b)
    {
        var v = new float[n];
        for (int i = 0; i < n; i++) v[i] = (float)Math.Sin(a * i + b);
        return v;
    }

    private sealed class TunedScope : IDisposable
    {
        private readonly bool _autotune = CudaBackendOptions.CublasLtAutotune;
        // The option's own state, not CachePath's effective value: restoring that value with the setter would pin it (or
        // null, the default root) over AIDOTNET_AUTOTUNE_CACHE_PATH for every later test in the process.
        private readonly bool _pathWasSet = AutotuneCache.CachePathOption.IsSet;
        private readonly string? _path = AutotuneCache.CachePathOption.IsSet ? AutotuneCache.CachePath : null;
        public string Root { get; } = Path.Combine(Path.GetTempPath(), "lt-class-" + Guid.NewGuid().ToString("N"));

        public TunedScope()
        {
            Directory.CreateDirectory(Root);
            AutotuneCache.CachePath = Root;
            CudaBackendOptions.CublasLtAutotune = true;
        }

        public int Records => Directory.GetFiles(Root, "*.json", SearchOption.AllDirectories).Length;

        public void Dispose()
        {
            CudaBackendOptions.CublasLtAutotune = _autotune;
            if (_pathWasSet) AutotuneCache.CachePath = _path;
            else AutotuneCache.CachePathOption.Clear();
            try { Directory.Delete(Root, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
        }
    }

    private CudaBackend? Backend()
    {
        if (!_fixture.IsAvailable || !CuBlasLtMatmul.IsAvailable) return null;
        return TestRequire.NotNull(_fixture.Engine, "the fixture's engine").GetBackend() as CudaBackend;
    }

    // C[m, rows] = A[m, k] * B[k, rows] (column-major), m = 66 and k = 256 as in a small grouped GEMM's per-group projection, for row
    // counts 1..maxRows.
    private const int M = 66, K = 256;

    private static float[] Run(CudaBackend backend, CuBlasLtMatmul lt, int rows, float[] ha, float[] hb)
    {
        using var da = backend.AllocateBuffer(ha);
        using var db = backend.AllocateBuffer(hb);
        using var dd = backend.AllocateBuffer(new float[M * rows]);
        Assert.Equal(CublasStatus.Success, backend.RunLtMatmulForTest(lt, false, false, M, rows, K, da, M, db, K, dd, M));
        return backend.DownloadBuffer(dd);
    }

    [SkippableFact]
    public void VaryingRowCounts_AreTimedAndRecordedOncePerClass()
    {
        var backend = Backend();
        Skip.If(backend is null, "No CUDA backend with cuBLASLt.");
        if (backend is null) return;
        using var scope = new TunedScope();
        using var lt = new CuBlasLtMatmul { DeviceIdentity = "test-" + Guid.NewGuid().ToString("N") };
        const int maxRows = 300;
        var ha = Data(M * K, 0.37, 0.1);
        var hb = Data(K * maxRows, 0.53, 0.7);
        for (int rows = 1; rows <= maxRows; rows++) Run(backend, lt, rows, ha, hb);

        // 300 row counts fall in 16 exact classes (1..16) and 20 quarter-octave classes up to 320; one record each at
        // most, where every row count used to get its own.
        Assert.True(scope.Records <= 36, $"{scope.Records} autotune records for {maxRows} row counts");
        Assert.True(lt.MeasuredClassCount <= 36, $"{lt.MeasuredClassCount} classes timed for {maxRows} row counts");
    }

    [SkippableFact]
    public void ClassChoice_IsCorrectAndReproducedByALaterWrapper()
    {
        var backend = Backend();
        Skip.If(backend is null, "No CUDA backend with cuBLASLt.");
        if (backend is null) return;
        using var scope = new TunedScope();
        string device = "test-" + Guid.NewGuid().ToString("N");
        int[] rowCounts = { 1, 17, 19, 66, 129, 300 };
        var ha = Data(M * K, 0.37, 0.1);
        var hb = Data(K * 300, 0.53, 0.7);
        var first = new float[rowCounts.Length][];
        using (var lt = new CuBlasLtMatmul { DeviceIdentity = device })
        {
            for (int t = 0; t < rowCounts.Length; t++)
            {
                int rows = rowCounts[t];
                var got = first[t] = Run(backend, lt, rows, ha, hb);
                for (int j = 0; j < rows; j++)
                    for (int i = 0; i < M; i++)
                    {
                        double exact = 0, abs = 0;
                        for (int kk = 0; kk < K; kk++) { double p = (double)ha[kk * M + i] * hb[j * K + kk]; exact += p; abs += Math.Abs(p); }
                        Assert.True(Math.Abs(got[j * M + i] - exact) <= 2.0 * K * Math.Pow(2, -24) * abs + 1e-6,
                            $"rows {rows}: D[{i},{j}] = {got[j * M + i]}, want {exact}");
                    }
            }
        }

        // A later wrapper (a later process) reads the recorded classes: it times nothing and runs the same algorithms.
        using var again = new CuBlasLtMatmul { DeviceIdentity = device };
        for (int t = 0; t < rowCounts.Length; t++)
            Assert.Equal(first[t], Run(backend, again, rowCounts[t], ha, hb));
        Assert.Equal(0, again.MeasuredClassCount);
    }

    [SkippableFact]
    public void ClassIsTimedAtItsGridPoint_WhicheverProblemArrivesFirst()
    {
        var backend = Backend();
        Skip.If(backend is null, "No CUDA backend with cuBLASLt.");
        if (backend is null) return;
        var ha = Data(M * K, 0.37, 0.1);
        var hb = Data(K * 20, 0.53, 0.7);
        // 17 and 19 rows share the class whose grid point is 20 rows; m = 66 rounds up to 80, k = 256 is on the grid.
        var expected = (CuBlasLtMatmul.TuningBucket(M), CuBlasLtMatmul.TuningBucket(17), CuBlasLtMatmul.TuningBucket(K));
        Assert.Equal((80, 20, 256), expected);
        foreach (var order in new[] { new[] { 17, 19 }, new[] { 19, 17 } })
        {
            using var scope = new TunedScope();
            using var lt = new CuBlasLtMatmul { DeviceIdentity = "test-" + Guid.NewGuid().ToString("N") };
            Run(backend, lt, order[0], ha, hb);
            Assert.Equal(expected, lt.LastTimedShape);
            Run(backend, lt, order[1], ha, hb);
            Assert.Equal(1, lt.MeasuredClassCount);
            Assert.Equal(1, scope.Records);
        }
    }

    [Theory]
    [InlineData(68, 80, 80)]    // aligned, rounded up to the grid
    [InlineData(66, 80, 81)]    // unaligned stays unaligned
    [InlineData(12, 12, 12)]    // exact below 16
    [InlineData(13, 13, 13)]
    [InlineData(68, 96, 96)]    // never below the grid problem's rows
    [InlineData(65, 96, 97)]
    public void GridLeadingDimension_RoundsUpAndKeepsAlignment(int ld, int gridRows, int expected)
        => Assert.Equal(expected, CuBlasLtMatmul.GridLeadingDimension(ld, gridRows));

    [Theory]
    [InlineData(1_879_048_193)] // the first size whose grid point passes int.MaxValue
    [InlineData(int.MaxValue)]
    public void HugeDimensions_CapTheClassInsteadOfThrowing(int size)
    {
        Assert.Equal(int.MaxValue, CuBlasLtMatmul.TuningBucket(size));
    }

    [Fact]
    public void AnAlignedLeadingDimensionPastIntMaxValue_IsAGridProblemThatCannotBeSetUp()
    {
        // Rounding int.MaxValue rows up to a multiple of four passes int.MaxValue: -1, so the arriving problem is timed.
        Assert.Equal(-1, CuBlasLtMatmul.GridLeadingDimension(int.MaxValue - 3, int.MaxValue));
        Assert.Equal(int.MaxValue, CuBlasLtMatmul.GridLeadingDimension(5, int.MaxValue));
    }
}
