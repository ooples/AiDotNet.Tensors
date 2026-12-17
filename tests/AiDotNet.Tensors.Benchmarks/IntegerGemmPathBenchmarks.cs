#if NET8_0_OR_GREATER
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using AiDotNet.Tensors.Engines.Simd;
using BenchmarkDotNet.Attributes;
using BenchmarkDotNet.Jobs;

namespace AiDotNet.Tensors.Benchmarks;

/// <summary>
/// #1622 K1/K2: the int4 group-scaled GEMM on each instruction set this host supports, against the fp32
/// weight-only int4 kernel the dispatcher used before on hosts without AVX-VNNI. The int8×int8 kernel at both
/// widths is benchmarked too. Shapes are a decoder projection at batch 1 and at batch 8.
///
/// Run:
///   dotnet run -c Release --project tests/AiDotNet.Tensors.Benchmarks -- --integer-gemm-paths
///   dotnet run -c Release --project tests/AiDotNet.Tensors.Benchmarks -- --integer-gemm-paths-abba
/// The BenchmarkDotNet run reports means and allocations. The ABBA run times each pair as A, B, B, A
/// (<see cref="RunAbba"/>), which cancels first-order clock and thermal drift, and prints the median ratio.
/// </summary>
[SimpleJob(RuntimeMoniker.Net10_0, launchCount: 1, warmupCount: 3, iterationCount: 10)]
[MemoryDiagnoser]
[MarkdownExporterAttribute.GitHub]
public class IntegerGemmPathBenchmarks
{
    private const int K = 4096, N = 4096, GroupSize = 128;

    [Params(1, 8)]
    public int M { get; set; }

    private float[] _a = Array.Empty<float>();
    private sbyte[] _w4 = Array.Empty<sbyte>();
    private float[] _scales = Array.Empty<float>();
    private float[] _c = Array.Empty<float>();
    private byte[] _aU8 = Array.Empty<byte>();
    private sbyte[] _w8 = Array.Empty<sbyte>();
    private int[] _rowSum = Array.Empty<int>();
    private float[] _actScale = Array.Empty<float>();
    private float[] _wScale = Array.Empty<float>();

    [GlobalSetup]
    public void Setup()
    {
        var problem = Problem.Create(M);
        _a = problem.A; _w4 = problem.W4; _scales = problem.Scales; _c = new float[M * N];
        _aU8 = problem.AU8; _w8 = problem.W8; _rowSum = problem.RowSum; _actScale = problem.ActScale; _wScale = problem.WScale;
    }

    [Benchmark(Baseline = true, Description = "int4 fp32 weight-only (previous non-VNNI fallback)")]
    public void Int4Fp32WeightOnly() => SimdGemm.SgemmWithInt4GroupScaled(_a, _w4, _scales, GroupSize, _c, M, K, N);

    [Benchmark(Description = "int4 integer, scalar")]
    public void Int4Scalar() => RunInt4(SimdGemm.Int4IntegerPath.Scalar);

    [Benchmark(Description = "int4 integer, AVX2 (K1)")]
    public void Int4Avx2() => RunInt4(SimdGemm.Int4IntegerPath.Avx2);

    [Benchmark(Description = "int4 integer, AVX-512BW (K2)")]
    public void Int4Avx512BW() => RunInt4(SimdGemm.Int4IntegerPath.Avx512BW);

    [Benchmark(Description = "int4 integer, AVX-VNNI")]
    public void Int4AvxVnni() => RunInt4(SimdGemm.Int4IntegerPath.AvxVnni);

    [Benchmark(Description = "int8 x int8, AVX2")]
    public void Int8Avx2() => SimdGemm.MatMulInt8Int8Avx2(_aU8, _w8, _rowSum, _actScale, _wScale, _c, M, K, N);

    [Benchmark(Description = "int8 x int8, AVX-512BW (K2)")]
    public void Int8Avx512BW()
    {
        // Not supported here: the kernel falls back to AVX2, so its time equals the AVX2 row.
        SimdGemm.MatMulInt8Int8Avx512BW(_aU8, _w8, _rowSum, _actScale, _wScale, _c, M, K, N);
    }

    private void RunInt4(SimdGemm.Int4IntegerPath path)
    {
        // An unsupported path is skipped (BenchmarkDotNet then reports a near-zero time; ignore that row).
        if (!SimdGemm.IsInt4IntegerPathSupported(path)) return;
        SimdGemm.SgemmWithInt4GroupScaledInteger(_a, _w4, _scales, GroupSize, _c, M, K, N, path);
    }

    /// <summary>
    /// ABBA comparison of every supported integer path (B) against the fp32 weight-only int4 kernel (A), and of the
    /// AVX-512BW int8 kernel against the AVX2 one. Each window times A, B, B, A for <paramref name="iterations"/> calls
    /// each. The reported ratio is the median over <paramref name="windows"/> windows of A / B, so above 1 means B is
    /// faster.
    /// </summary>
    public static void RunAbba(int windows = 7, int iterations = 20)
    {
        Console.WriteLine($"ABBA, K={K} N={N} group={GroupSize}, {windows} windows of {iterations} calls; "
            + $"AVX2={SimdGemm.Int4Avx2Available} AVX-512BW={SimdGemm.Int4Avx512BWAvailable} AVX-VNNI={SimdGemm.Int4VnniAvailable}");
        foreach (int m in new[] { 1, 8 })
        {
            var p = Problem.Create(m);
            var c = new float[m * N];
            Action fp32 = () => SimdGemm.SgemmWithInt4GroupScaled(p.A, p.W4, p.Scales, GroupSize, c, m, K, N);
            foreach (SimdGemm.Int4IntegerPath path in Enum.GetValues(typeof(SimdGemm.Int4IntegerPath)))
            {
                if (path == SimdGemm.Int4IntegerPath.Scalar || !SimdGemm.IsInt4IntegerPathSupported(path)) continue;
                var captured = path;
                Action integer = () => SimdGemm.SgemmWithInt4GroupScaledInteger(p.A, p.W4, p.Scales, GroupSize, c, m, K, N, captured);
                Report($"M={m} int4 {path} vs fp32 weight-only", fp32, integer, windows, iterations);
            }

            if (SimdGemm.Int8Int8Avx512BWAvailable)
            {
                Action avx2 = () => SimdGemm.MatMulInt8Int8Avx2(p.AU8, p.W8, p.RowSum, p.ActScale, p.WScale, c, m, K, N);
                Action avx512 = () => SimdGemm.MatMulInt8Int8Avx512BW(p.AU8, p.W8, p.RowSum, p.ActScale, p.WScale, c, m, K, N);
                Report($"M={m} int8 AVX-512BW vs AVX2", avx2, avx512, windows, iterations);
            }
        }
    }

    private static void Report(string label, Action a, Action b, int windows, int iterations)
    {
        for (int i = 0; i < 3; i++) { a(); b(); }
        var ratios = new List<double>(windows);
        var aTimes = new List<double>(windows);
        var bTimes = new List<double>(windows);
        for (int w = 0; w < windows; w++)
        {
            double a1 = Time(a, iterations), b1 = Time(b, iterations), b2 = Time(b, iterations), a2 = Time(a, iterations);
            double aMean = (a1 + a2) / 2, bMean = (b1 + b2) / 2;
            aTimes.Add(aMean); bTimes.Add(bMean); ratios.Add(aMean / bMean);
        }
        Console.WriteLine($"{label}: A {Median(aTimes):F1} us, B {Median(bTimes):F1} us, "
            + $"A/B median {Median(ratios):F2} [min {ratios.Min():F2}, max {ratios.Max():F2}]");
    }

    private static double Time(Action action, int iterations)
    {
        long start = Stopwatch.GetTimestamp();
        for (int i = 0; i < iterations; i++) action();
        return (Stopwatch.GetTimestamp() - start) * 1e6 / Stopwatch.Frequency / iterations;
    }

    private static double Median(List<double> values)
    {
        var sorted = values.OrderBy(v => v).ToList();
        return sorted[sorted.Count / 2];
    }

    private sealed class Problem
    {
        public float[] A = Array.Empty<float>();
        public sbyte[] W4 = Array.Empty<sbyte>();
        public float[] Scales = Array.Empty<float>();
        public byte[] AU8 = Array.Empty<byte>();
        public sbyte[] W8 = Array.Empty<sbyte>();
        public int[] RowSum = Array.Empty<int>();
        public float[] ActScale = Array.Empty<float>();
        public float[] WScale = Array.Empty<float>();

        public static Problem Create(int m)
        {
            var rng = new Random(1622 + m);
            var p = new Problem
            {
                A = new float[m * K],
                W4 = new sbyte[N * K],
                Scales = new float[N * K / GroupSize],
                AU8 = new byte[m * K],
                W8 = new sbyte[N * K],
                RowSum = new int[N],
                ActScale = new float[m],
                WScale = new float[N],
            };
            for (int i = 0; i < p.A.Length; i++) p.A[i] = (float)(rng.NextDouble() * 2 - 1);
            for (int i = 0; i < p.W4.Length; i++) p.W4[i] = (sbyte)rng.Next(-8, 8);
            for (int i = 0; i < p.Scales.Length; i++) p.Scales[i] = 0.01f;
            for (int i = 0; i < p.AU8.Length; i++) p.AU8[i] = (byte)rng.Next(0, 256);
            for (int i = 0; i < p.W8.Length; i++) p.W8[i] = (sbyte)rng.Next(-127, 128);
            for (int j = 0; j < N; j++)
                for (int t = 0; t < K; t++) p.RowSum[j] += p.W8[j * K + t];
            for (int i = 0; i < m; i++) p.ActScale[i] = 0.01f;
            for (int j = 0; j < N; j++) p.WScale[j] = 0.01f;
            return p;
        }
    }
}
#endif
