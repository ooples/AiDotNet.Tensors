// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Simd;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.Simd;

/// <summary>
/// #1622 K1/K2: the AVX2 and AVX-512BW integer paths of the int4 group-scaled GEMM. Every SIMD path is checked for
/// exact equality with the scalar integer path on the same host. A
/// path the host cannot run is reported as skipped; CI runners with AVX2 (all of them)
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

    [SkippableTheory]
    [MemberData(nameof(Int4Cases))]
    public void Int4IntegerPath_IsBitIdenticalToScalar(int pathId, int m, int k, int n, int groupSize)
    {
        var path = (SimdGemm.Int4IntegerPath)pathId;
        Skip.IfNot(SimdGemm.IsInt4IntegerPathSupported(path), $"{path} is not supported on this host.");

        var rng = new Rng((ulong)(m * 131 + k * 17 + n * 7 + groupSize));
        var (a, w, scales) = RandomInt4Problem(ref rng, m, k, n, groupSize);

        var expected = new float[m * n];
        SimdGemm.SgemmWithInt4GroupScaledInteger(a, w, scales, groupSize, expected, m, k, n, SimdGemm.Int4IntegerPath.Scalar);
        var actual = new float[m * n];
        SimdGemm.SgemmWithInt4GroupScaledInteger(a, w, scales, groupSize, actual, m, k, n, path);

        AssertBitIdentical(expected, actual, path.ToString());
    }

    [SkippableTheory]
    [InlineData(1)] // Avx2
    [InlineData(2)] // Avx512BW
    [InlineData(3)] // AvxVnni
    public void Int4IntegerPath_AtTheExtremes_IsBitIdenticalToScalar(int pathId)
    {
        var path = (SimdGemm.Int4IntegerPath)pathId;
        Skip.IfNot(SimdGemm.IsInt4IntegerPathSupported(path), $"{path} is not supported on this host.");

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

    [Theory]
    [InlineData(float.NaN)]
    [InlineData(float.PositiveInfinity)]
    [InlineData(float.NegativeInfinity)]
    public void Dispatch_WithANonFiniteActivation_MatchesTheFp32Path(float bad)
    {
        // Rounding a NaN or an infinity to uint8 would give a finite code and a finite output; the dispatch sends such
        // activations to the fp32 path, which propagates them as IEEE arithmetic does.
        const int m = 3, k = 192, n = 24, groupSize = 64;
        var rng = new Rng(91);
        var (a, w, scales) = RandomInt4Problem(ref rng, m, k, n, groupSize);
        a[1 * k + 5] = bad;
        for (int j = 0; j < n; j++) w[j * k + 5] = 3; // a nonzero weight meets it in every column

        var dispatched = new float[m * n];
        SimdGemm.SgemmWithInt4GroupScaledDispatch(a, w, scales, groupSize, dispatched, m, k, n);
        var expected = new float[m * n];
        SimdGemm.SgemmWithInt4GroupScaled(a, w, scales, groupSize, expected, m, k, n);

        AssertBitIdentical(expected, dispatched, $"dispatch with {bad}");
        for (int j = 0; j < n; j++)
            Assert.True(float.IsNaN(dispatched[1 * n + j]) || float.IsInfinity(dispatched[1 * n + j]), $"row 1, column {j} is finite: {dispatched[1 * n + j]:R}.");
    }

    [Theory]
    [InlineData(1e-37f, 5e-38f)]     // max|x|/127 is subnormal, so 1/scale overflows to infinity
    [InlineData(1e-44f, 4e-45f)]     // max|x|/127 rounds to 0
    public void Dispatch_WithTinyActivations_MatchesTheFp32Path(float big, float small)
    {
        // Every path rounds the activations with the same per-row scale; a reciprocal that overflowed used to clamp
        // every code to 127 and inflate the output by a third.
        const int m = 1, k = 128, n = 2, groupSize = 128;
        var a = new float[m * k];
        for (int i = 0; i < k; i++) a[i] = i < 64 ? big : small;
        var w = new sbyte[n * k];
        for (int i = 0; i < w.Length; i++) w[i] = 7;
        var scales = new[] { 1e36f, 1e36f };

        var expected = new float[m * n];
        SimdGemm.SgemmWithInt4GroupScaled(a, w, scales, groupSize, expected, m, k, n);
        foreach (SimdGemm.Int4IntegerPath path in Enum.GetValues(typeof(SimdGemm.Int4IntegerPath)))
        {
            if (!SimdGemm.IsInt4IntegerPathSupported(path)) continue;
            var actual = new float[m * n];
            SimdGemm.SgemmWithInt4GroupScaledInteger(a, w, scales, groupSize, actual, m, k, n, path);
            for (int j = 0; j < n; j++)
                Assert.True(Math.Abs(actual[j] - expected[j]) <= 0.02 * Math.Abs(expected[j]),
                    $"{path}, column {j}: {actual[j]:R}, the fp32 path gives {expected[j]:R}.");
        }
        var dispatched = new float[m * n];
        SimdGemm.SgemmWithInt4GroupScaledDispatch(a, w, scales, groupSize, dispatched, m, k, n);
        for (int j = 0; j < n; j++)
            Assert.True(Math.Abs(dispatched[j] - expected[j]) <= 0.02 * Math.Abs(expected[j]),
                $"dispatch, column {j}: {dispatched[j]:R}, the fp32 path gives {expected[j]:R}.");
    }

    [Fact]
    public void ContainsNonFinite_FindsEachKindAtEveryPosition()
    {
        var a = new float[37];
        for (int i = 0; i < a.Length; i++) a[i] = i - 18.5f;
        Assert.False(SimdGemm.ContainsNonFinite(a, a.Length));
        foreach (var bad in new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity })
        {
            for (int pos = 0; pos < a.Length; pos++)
            {
                float keep = a[pos];
                a[pos] = bad;
                Assert.True(SimdGemm.ContainsNonFinite(a, a.Length), $"{bad} at {pos} was not found.");
                Assert.Equal(pos < 10, SimdGemm.ContainsNonFinite(a, 10));
                a[pos] = keep;
            }
        }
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
