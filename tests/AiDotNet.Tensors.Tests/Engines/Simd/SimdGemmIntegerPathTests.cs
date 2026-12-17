// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Simd;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.Simd;

/// <summary>
/// #1622 K1/K2: the AVX2 and AVX-512BW integer paths of the int4 group-scaled GEMM, and the AVX-512BW int8×int8
/// kernel. Every SIMD path is checked for exact equality with the scalar integer path on the same host. A
/// path the host cannot run is reported in the test output and not checked here; CI runners with AVX2 (all of them)
/// and with AVX-512 (the Zen 4/5 and Xeon pools) cover the rest.
/// </summary>
public class SimdGemmIntegerPathTests
{
    private readonly ITestOutputHelper _output;

    public SimdGemmIntegerPathTests(ITestOutputHelper output) => _output = output;

    private struct Rng
    {
        private ulong _s;
        public Rng(ulong seed) { _s = seed | 1UL; }
        public ulong Next() { ulong x = _s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; _s = x; return x; }
        public int NextInt(int lo, int hiInclusive) => lo + (int)(Next() % (ulong)(hiInclusive - lo + 1));
        public float NextSigned() => (float)((Next() >> 11) * (1.0 / (1UL << 53)) * 2.0 - 1.0);
    }

    public static IEnumerable<object[]> Int4Cases()
    {
        // The path travels as an int: SimdGemm.Int4IntegerPath is internal and cannot appear in a public test signature.
        var paths = new[] { (int)SimdGemm.Int4IntegerPath.Avx2, (int)SimdGemm.Int4IntegerPath.Avx512BW, (int)SimdGemm.Int4IntegerPath.AvxVnni };
        // (m, k, n, groupSize): batch=1; group runs shorter than 32 lanes; runs of 64 + 32 + a scalar tail (96, 100);
        // K not a multiple of the group (runs split across rows); a group larger than K.
        var shapes = new[]
        {
            new[] { 1, 256, 64, 128 },
            new[] { 3, 130, 37, 128 },
            new[] { 2, 96, 40, 96 },
            new[] { 2, 300, 21, 100 },
            new[] { 1, 200, 33, 64 },
            new[] { 2, 17, 9, 8 },
            new[] { 1, 40, 5, 256 },
        };
        foreach (var path in paths)
            foreach (var s in shapes)
                yield return new object[] { path, s[0], s[1], s[2], s[3] };
    }

    [Theory]
    [MemberData(nameof(Int4Cases))]
    public void Int4IntegerPath_IsBitIdenticalToScalar(int pathId, int m, int k, int n, int groupSize)
    {
        var path = (SimdGemm.Int4IntegerPath)pathId;
        if (!SimdGemm.IsInt4IntegerPathSupported(path))
        {
            _output.WriteLine($"{path} is not supported on this host; not checked here.");
            return;
        }

        var rng = new Rng((ulong)(m * 131 + k * 17 + n * 7 + groupSize));
        var (a, w, scales) = RandomInt4Problem(ref rng, m, k, n, groupSize);

        var expected = new float[m * n];
        SimdGemm.SgemmWithInt4GroupScaledInteger(a, w, scales, groupSize, expected, m, k, n, SimdGemm.Int4IntegerPath.Scalar);
        var actual = new float[m * n];
        SimdGemm.SgemmWithInt4GroupScaledInteger(a, w, scales, groupSize, actual, m, k, n, path);

        AssertBitIdentical(expected, actual, path.ToString());
    }

    [Theory]
    [InlineData(1)] // Avx2
    [InlineData(2)] // Avx512BW
    [InlineData(3)] // AvxVnni
    public void Int4IntegerPath_AtTheExtremes_IsBitIdenticalToScalar(int pathId)
    {
        var path = (SimdGemm.Int4IntegerPath)pathId;
        if (!SimdGemm.IsInt4IntegerPathSupported(path))
        {
            _output.WriteLine($"{path} is not supported on this host; not checked here.");
            return;
        }

        // Activations at ±the row maximum quantize to uint8 0 and 255, and weights at -8 and 7 are the int4 extremes:
        // the largest VPMADDUBSW pair, 2·255·8, must still come out exact.
        const int m = 2, k = 256, n = 16, groupSize = 128;
        var a = new float[m * k];
        for (int i = 0; i < a.Length; i++) a[i] = (i % 3 == 0) ? 1f : -1f;
        var w = new sbyte[n * k];
        for (int i = 0; i < w.Length; i++) w[i] = (sbyte)((i % 5 == 0) ? 7 : -8);
        var scales = new float[(n * k + groupSize - 1) / groupSize];
        for (int g = 0; g < scales.Length; g++) scales[g] = 0.01f * (g + 1);

        var expected = new float[m * n];
        SimdGemm.SgemmWithInt4GroupScaledInteger(a, w, scales, groupSize, expected, m, k, n, SimdGemm.Int4IntegerPath.Scalar);
        var actual = new float[m * n];
        SimdGemm.SgemmWithInt4GroupScaledInteger(a, w, scales, groupSize, actual, m, k, n, path);

        AssertBitIdentical(expected, actual, path.ToString());
    }

    [Fact]
    public void Int4Dispatch_UsesTheBestIntegerPath_ElseTheFp32Kernel()
    {
        const int m = 2, k = 192, n = 24, groupSize = 64;
        var rng = new Rng(77);
        var (a, w, scales) = RandomInt4Problem(ref rng, m, k, n, groupSize);

        var dispatched = new float[m * n];
        SimdGemm.SgemmWithInt4GroupScaledDispatch(a, w, scales, groupSize, dispatched, m, k, n);

        var expected = new float[m * n];
        var best = SimdGemm.BestInt4IntegerPath;
        _output.WriteLine($"Best int4 integer path on this host: {best}.");
        if (best == SimdGemm.Int4IntegerPath.Scalar)
            SimdGemm.SgemmWithInt4GroupScaled(a, w, scales, groupSize, expected, m, k, n);
        else
            SimdGemm.SgemmWithInt4GroupScaledInteger(a, w, scales, groupSize, expected, m, k, n, SimdGemm.Int4IntegerPath.Scalar);

        AssertBitIdentical(expected, dispatched, "dispatch");
    }

    [Fact]
    public void Int4IntegerPath_ThatTheHostCannotRun_Throws()
    {
        foreach (SimdGemm.Int4IntegerPath path in Enum.GetValues(typeof(SimdGemm.Int4IntegerPath)))
        {
            if (SimdGemm.IsInt4IntegerPathSupported(path)) continue;
            Assert.Throws<PlatformNotSupportedException>(() => SimdGemm.SgemmWithInt4GroupScaledInteger(
                new float[4], new sbyte[4], new float[1], 4, new float[1], 1, 4, 1, path));
        }
    }

#if NET8_0_OR_GREATER
    public static IEnumerable<object[]> Int8Lengths()
    {
        foreach (int k in new[] { 1, 31, 32, 63, 64, 95, 127, 128, 129, 200, 300 })
            yield return new object[] { k };
    }

    [Theory]
    [MemberData(nameof(Int8Lengths))]
    public void Int8Avx512BW_IsBitIdenticalToAvx2_OverTheFullRange(int k)
    {
        if (!SimdGemm.Int8Int8Avx512BWAvailable)
        {
            _output.WriteLine("AVX-512BW is not supported on this host; not checked here.");
            return;
        }

        // Full-range operands, so VPMADDUBSW saturates some pairs: both widths must saturate the same pairs.
        const int m = 3, n = 7;
        var rng = new Rng((ulong)(k * 31 + 5));
        var (aU8, bI8, rowSum, actScale, wScale) = RandomInt8Problem(ref rng, m, k, n, weightBound: 127);

        var expected = new float[m * n];
        SimdGemm.MatMulInt8Int8Avx2(aU8, bI8, rowSum, actScale, wScale, expected, m, k, n);
        var actual = new float[m * n];
        SimdGemm.MatMulInt8Int8Avx512BW(aU8, bI8, rowSum, actScale, wScale, actual, m, k, n);

        AssertBitIdentical(expected, actual, "AVX-512BW vs AVX2");
    }

    [Theory]
    [MemberData(nameof(Int8Lengths))]
    public void Int8Avx512BW_WithoutSaturation_IsBitIdenticalToScalar(int k)
    {
        if (!SimdGemm.Int8Int8Avx512BWAvailable)
        {
            _output.WriteLine("AVX-512BW is not supported on this host; not checked here.");
            return;
        }

        // |w| <= 64 keeps every pair within int16 (2·255·64 = 32640), so the exact scalar sum is the reference.
        const int m = 2, n = 5;
        var rng = new Rng((ulong)(k * 17 + 3));
        var (aU8, bI8, rowSum, actScale, wScale) = RandomInt8Problem(ref rng, m, k, n, weightBound: 64);

        var expected = new float[m * n];
        SimdGemm.MatMulInt8Int8Scalar(aU8, bI8, rowSum, actScale, wScale, expected, m, k, n);
        var actual = new float[m * n];
        SimdGemm.MatMulInt8Int8Avx512BW(aU8, bI8, rowSum, actScale, wScale, actual, m, k, n);

        AssertBitIdentical(expected, actual, "AVX-512BW vs scalar");
    }

    private static (byte[] aU8, sbyte[] bI8, int[] rowSum, float[] actScale, float[] wScale) RandomInt8Problem(
        ref Rng rng, int m, int k, int n, int weightBound)
    {
        var aU8 = new byte[m * k];
        for (int i = 0; i < aU8.Length; i++) aU8[i] = (byte)rng.NextInt(0, 255);
        var bI8 = new sbyte[n * k];
        for (int i = 0; i < bI8.Length; i++) bI8[i] = (sbyte)rng.NextInt(-weightBound, weightBound);
        var rowSum = new int[n];
        for (int j = 0; j < n; j++)
            for (int t = 0; t < k; t++) rowSum[j] += bI8[j * k + t];
        var actScale = new float[m];
        for (int i = 0; i < m; i++) actScale[i] = 0.001f * (i + 1);
        var wScale = new float[n];
        for (int j = 0; j < n; j++) wScale[j] = 0.002f * (j + 1);
        return (aU8, bI8, rowSum, actScale, wScale);
    }
#endif

    private static (float[] a, sbyte[] w, float[] scales) RandomInt4Problem(ref Rng rng, int m, int k, int n, int groupSize)
    {
        var a = new float[m * k];
        for (int i = 0; i < a.Length; i++) a[i] = rng.NextSigned();
        var w = new sbyte[n * k];
        for (int i = 0; i < w.Length; i++) w[i] = (sbyte)rng.NextInt(-8, 7);
        var scales = new float[(n * k + groupSize - 1) / groupSize];
        for (int g = 0; g < scales.Length; g++) scales[g] = 0.001f + 0.01f * (float)Math.Abs(rng.NextSigned());
        return (a, w, scales);
    }

    private static void AssertBitIdentical(float[] expected, float[] actual, string label)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            // float.Equals is exact equality (no tolerance); the integer paths never produce -0 or NaN differently.
            Assert.True(expected[i].Equals(actual[i]),
                $"{label}: element {i} is {actual[i]:R}, the reference path gives {expected[i]:R}.");
        }
    }
}
