using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.BlasManaged;
using AiDotNet.Tensors.Engines.Gpu;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Reduced-precision CPU GEMM kernels against an fp64 reference. Every kernel this machine runs is exercised;
/// CI also runs this class under Intel SDE (Sapphire Rapids), where the AVX-512-BF16, AVX-512F FP16 and AMX
/// kernels execute (the class name matches the SDE step's <c>Avx512</c> filter).
/// </summary>
public class ReducedPrecisionGemmAvx512AmxTests
{
    private static readonly ReducedPrecisionKernelKind[] AllKinds =
        (ReducedPrecisionKernelKind[])Enum.GetValues(typeof(ReducedPrecisionKernelKind));

    private static IEnumerable<ReducedPrecisionKernelKind> Available(ReducedPrecisionFormat format)
        => AllKinds.Where(kind => ReducedPrecisionGemm.IsAvailable(kind, format));

    private static ushort Round(ReducedPrecisionFormat format, float value) => format == ReducedPrecisionFormat.BFloat16
        ? ReducedPrecisionGemm.ToBFloat16Bits(value) : ReducedPrecisionGemm.ToHalfBits(value);

    private static float[] RandomValues(Random random, int length)
        => Enumerable.Range(0, length).Select(_ => (float)(random.NextDouble() * 4 - 2)).ToArray();

    // A[i, p] and B[p, j] from storage under the transpose flags.
    private static double Element(float[] values, bool trans, int rows, int cols, int r, int c)
        => trans ? values[c * rows + r] : values[r * cols + c];

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void EveryAvailableKernelMatchesTheFp64ReferenceForEveryTransposeAndShape(bool bfloat16)
    {
        var format = bfloat16 ? ReducedPrecisionFormat.BFloat16 : ReducedPrecisionFormat.Float16;
        var kinds = Available(format).ToList();
        Assert.Contains(ReducedPrecisionKernelKind.Portable, kinds);
        Assert.Contains(ReducedPrecisionGemm.BestVectorKernel(format), kinds);
        double unit = format == ReducedPrecisionFormat.BFloat16 ? Math.Pow(2, -8) : Math.Pow(2, -11);
        var random = new Random(1234);
        var shapes = new[] { (1, 1, 1), (7, 13, 5), (35, 17, 31), (6, 16, 1), (64, 64, 64), (97, 130, 301), (130, 70, 600), (5, 40, 4500) }; // the last spans two K chunks
        foreach (var (m, n, k) in shapes)
        foreach (var (transA, transB) in new[] { (false, false), (false, true), (true, false) })
        {
            var a = RandomValues(random, m * k);
            var b = RandomValues(random, k * n);
            var a16 = a.Select(v => Round(format, v)).ToArray();
            var b16 = b.Select(v => Round(format, v)).ToArray();
            var exactA = a16.Select(v => (double)ReducedPrecisionGemm.Widen(format, v)).ToArray();
            var exactB = b16.Select(v => (double)ReducedPrecisionGemm.Widen(format, v)).ToArray();
            float[]? portable = null;
            foreach (var kind in kinds)
            {
                var c = new float[m * n];
                ReducedPrecisionGemm.Gemm(format, a16, transA, b16, transB, c, m, n, k, kind);
                for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                {
                    double onRounded = 0, onOriginal = 0, magnitude = 0;
                    for (int p = 0; p < k; p++)
                    {
                        double x = transA ? exactA[p * m + i] : exactA[i * k + p];
                        double y = transB ? exactB[j * k + p] : exactB[p * n + j];
                        onRounded += x * y;
                        onOriginal += Element(a, transA, m, k, i, p) * Element(b, transB, k, n, p, j);
                        magnitude += Math.Abs(x * y);
                    }
                    double got = c[i * n + j];
                    // FP32 accumulation of exact products: |error| <= k·2^-24·Σ|xy|.
                    double accumulation = k * Math.Pow(2, -24) * magnitude + 1e-30;
                    Assert.True(Math.Abs(got - onRounded) <= accumulation,
                        $"{kind} {format} {m}x{n}x{k} tA={transA} tB={transB} C[{i},{j}]={got} fp64={onRounded}");
                    // Against the unrounded FP32 operands: within the 16-bit format's rounding (2u per product).
                    Assert.True(Math.Abs(got - onOriginal) <= (2.01 * unit) * magnitude + accumulation,
                        $"{kind} {format} {m}x{n}x{k}: {got} vs fp64 of FP32 operands {onOriginal}");
                }
                // Every kernel except AMX accumulates in K order, so it reproduces the managed kernel bit for bit.
                if (kind == ReducedPrecisionKernelKind.Portable) portable = c;
                else if (kind != ReducedPrecisionKernelKind.Amx) Assert.Equal(portable, c);
            }
        }
    }

    [Fact]
    public void AmxRunsForLargeBFloat16ProductsWhereTheCpuAndOsGrantTiles()
    {
        var selected = ReducedPrecisionGemm.Select(ReducedPrecisionFormat.BFloat16, 256, 256, 256);
        Assert.Equal(ReducedPrecisionIsa.Amx ? ReducedPrecisionKernelKind.Amx
            : ReducedPrecisionGemm.BestVectorKernel(ReducedPrecisionFormat.BFloat16), selected);
        Assert.NotEqual(ReducedPrecisionKernelKind.Amx, ReducedPrecisionGemm.Select(ReducedPrecisionFormat.BFloat16, 16, 256, 256));
        Assert.NotEqual(ReducedPrecisionKernelKind.Amx, ReducedPrecisionGemm.Select(ReducedPrecisionFormat.Float16, 256, 256, 256));
    }

    [Fact]
    public void KernelsPropagateInfinityAndNaNAndPaddingStaysInert()
    {
        foreach (var format in new[] { ReducedPrecisionFormat.BFloat16, ReducedPrecisionFormat.Float16 })
        foreach (var kind in Available(format))
        {
            // k = 3 is odd (the AVX-512-BF16 pair padding) and n = 3 leaves 13+ zero-padded columns.
            int m = 2, n = 3, k = 3;
            var a = new[] { float.PositiveInfinity, 1f, 2f, float.NaN, 0f, 1f }.Select(v => Round(format, v)).ToArray();
            var b = new[] { 1f, 0f, 2f, 1f, 1f, 1f, 1f, 1f, -1f }.Select(v => Round(format, v)).ToArray();
            var c = new float[m * n];
            ReducedPrecisionGemm.Gemm(format, a, false, b, false, c, m, n, k, kind);
            Assert.Equal(float.PositiveInfinity, c[0]);
            Assert.True(float.IsNaN(c[1]), $"{kind}: inf·0 must be NaN");
            Assert.Equal(float.PositiveInfinity, c[2]);
            Assert.True(c.Skip(3).All(float.IsNaN), $"{kind}: NaN must propagate");
        }
    }

    [Fact]
    public void ConversionsRoundToNearestEvenLikeTheReferenceTypes()
    {
        var values = new List<float> { 0f, -0f, 1f, -1f, 65504f, 65519.99f, 65520f, 1e-8f, 5.96e-8f, 2.98e-8f, 6.1e-5f,
            1.00048828125f, 1.000732421875f, 3.14159265f, float.PositiveInfinity, float.NegativeInfinity, 1e30f, -7.25e-6f };
        var random = new Random(7);
        for (int i = 0; i < 4000; i++) values.Add((float)((random.NextDouble() - 0.5) * Math.Pow(2, random.Next(-30, 20))));
        var source = values.ToArray();
        var bf16 = new ushort[source.Length];
        var fp16 = new ushort[source.Length];
        ReducedPrecisionGemm.Convert(ReducedPrecisionFormat.BFloat16, source, bf16);
        ReducedPrecisionGemm.Convert(ReducedPrecisionFormat.Float16, source, fp16);
        for (int i = 0; i < source.Length; i++)
        {
            Assert.Equal(AiDotNet.Tensors.NumericOperations.BFloat16.FromFloat(source[i]).RawValue, bf16[i]);
            Assert.Equal(ReducedPrecisionGemm.ToBFloat16Bits(source[i]), bf16[i]);
            Assert.Equal(ReducedPrecisionGemm.ToHalfBits(source[i]), fp16[i]);
#if NET5_0_OR_GREATER
            Assert.Equal(BitConverter.HalfToUInt16Bits((Half)source[i]), fp16[i]);
            Assert.Equal((float)(Half)source[i], ReducedPrecisionGemm.HalfBitsToSingle(fp16[i]));
#endif
        }
        var nan = new ushort[16];
        ReducedPrecisionGemm.Convert(ReducedPrecisionFormat.Float16, Enumerable.Repeat(float.NaN, 16).ToArray(), nan);
        Assert.All(nan, bits => Assert.True(float.IsNaN(ReducedPrecisionGemm.HalfBitsToSingle(bits))));
    }

    [Fact]
    public void PublicApiReportsTheSelectedKernelsAndWhetherTheyBeatFp32()
    {
        var bf16 = CpuReducedPrecision.GetKernel(PrecisionMode.BFloat16);
        var fp16 = CpuReducedPrecision.GetKernel(PrecisionMode.Float16);
        Assert.Equal(CpuReducedPrecisionKernel.None, CpuReducedPrecision.GetKernel(PrecisionMode.Float32));
        bool nativeAvx512 = CpuReducedPrecision.HasAvx512Bf16
            && ReducedPrecisionGemm.IsAvailable(ReducedPrecisionKernelKind.Avx512, ReducedPrecisionFormat.BFloat16);
        Assert.Equal(ReducedPrecisionIsa.Amx || nativeAvx512, CpuReducedPrecision.IsFasterThanFloat32(PrecisionMode.BFloat16));
        if (!CpuReducedPrecision.HasAmxBf16) Assert.False(ReducedPrecisionIsa.Amx);
        Assert.False(CpuReducedPrecision.IsFasterThanFloat32(PrecisionMode.Float16));
        Assert.False(CpuReducedPrecision.IsFasterThanFloat32(PrecisionMode.Float32));
        var expectedBf16 = ReducedPrecisionIsa.Amx ? CpuReducedPrecisionKernel.AmxBf16
            : nativeAvx512 ? CpuReducedPrecisionKernel.Avx512Bf16
            : ReducedPrecisionGemm.IsAvailable(ReducedPrecisionKernelKind.Avx2, ReducedPrecisionFormat.BFloat16)
                ? CpuReducedPrecisionKernel.Avx2Bf16 : CpuReducedPrecisionKernel.Managed;
        Assert.Equal(expectedBf16, bf16);
        Assert.Contains(fp16, new[] { CpuReducedPrecisionKernel.Avx512F16c, CpuReducedPrecisionKernel.Avx2F16c, CpuReducedPrecisionKernel.Managed });
        Assert.Contains("BF16 kernel=", CpuReducedPrecision.Describe());
#if NET5_0_OR_GREATER
        if (ReducedPrecisionIsa.X64 && ReducedPrecisionIsa.DynamicCode && System.Runtime.Intrinsics.X86.Avx2.IsSupported)
            Assert.NotEqual(CpuReducedPrecisionKernel.Managed, bf16);
#else
        Assert.Equal(CpuReducedPrecisionKernel.Managed, bf16);
#endif
    }
}
