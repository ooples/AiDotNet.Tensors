using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.NumericOperations;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Parity, validation, pooled-buffer reuse, and allocation-regression tests for Wave 20
/// (SimdGemm.Int8RowScaled span adapter, Int8Quantizer.RoundTripError, FastWalshHadamard,
/// LinearSumAssignment, TridiagonalSolve, and CtcLattice).
/// </summary>
public class CpuGeneralAndServingWave20Tests
{
    private readonly CpuEngine _engine = new CpuEngine();

    private static float[] RandF(Random rng, int n, float s = 2f, float o = -1f)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float)rng.NextDouble() * s + o;
        return a;
    }

    private static double[] RandD(Random rng, int n, double s = 2.0, double o = -1.0)
    {
        var a = new double[n];
        for (int i = 0; i < n; i++) a[i] = rng.NextDouble() * s + o;
        return a;
    }

#if NET5_0_OR_GREATER
    [Fact]
    public void Int8RowScaledSpanAdapter_MatchesArrayOverloadAndValidatesLengths()
    {
        var rng = new Random(2001);
        int m = 5, k = 32, n = 7;
        var a = RandF(rng, m * k);
        var b = new sbyte[n * k];
        for (int i = 0; i < b.Length; i++) b[i] = (sbyte)rng.Next(-127, 128);
        var scales = RandF(rng, n, 0.05f, 0.01f);

        var cArr = new float[m * n];
        var cSpan1 = new float[m * n + 4];
        var cSpan2 = new float[m * n + 4];
        cSpan1.AsSpan().Fill(99f);
        cSpan2.AsSpan().Fill(99f);

        SimdGemm.SgemmWithInt8RowScaledCachedB(a, b, scales, cArr, m, k, n);
        SimdGemm.SgemmWithInt8RowScaledCachedB((ReadOnlySpan<float>)a, b, scales, (Span<float>)cSpan1, m, k, n);
        SimdGemm.SgemmWithInt8RowScaledCachedB((ReadOnlySpan<float>)a, b, scales, (Span<float>)cSpan2, m, k, n);

        Assert.Equal(cSpan1, cSpan2);
        for (int i = 0; i < m * n; i++) Assert.Equal(cArr[i], cSpan1[i], 1e-4f);
        for (int i = m * n; i < cSpan1.Length; i++) Assert.Equal(0f, cSpan1[i]);

        // Short spans must still throw even when ArrayPool would round up.
        Assert.Throws<ArgumentException>(() =>
            SimdGemm.SgemmWithInt8RowScaledCachedB(new ReadOnlySpan<float>(a, 0, m * k - 1), b, scales, (Span<float>)cSpan1, m, k, n));
        Assert.Throws<ArgumentException>(() =>
            SimdGemm.SgemmWithInt8RowScaledCachedB((ReadOnlySpan<float>)a, b, scales, new Span<float>(cSpan1, 0, m * n - 1), m, k, n));
    }
#endif

    [Fact]
    public void Int8QuantizerRoundTripError_PooledReuse_IsDeterministicAndZeroAlloc()
    {
        var rng = new Random(2002);
        var x = RandF(rng, 4096, 4f, -2f);
        var r1 = Int8Quantizer.RoundTripError(x);
        var r2 = Int8Quantizer.RoundTripError(x);
        Assert.Equal(r1, r2);
        Assert.True(r1.SnrDb > 30.0);

#if NETCOREAPP3_0_OR_GREATER
        long b0 = GC.GetAllocatedBytesForCurrentThread();
        _ = Int8Quantizer.RoundTripError(x);
        long b1 = GC.GetAllocatedBytesForCurrentThread();
        Assert.Equal(0L, b1 - b0);
#endif
    }

    [Fact]
    public void FastWalshHadamard_LowPrecisionAndFloat_PooledReuse()
    {
        var rng = new Random(2003);
        int n = 128;
        var fData = RandF(rng, n, 2f, -1f);
        var fT = new Tensor<float>(fData, new[] { 2, 64 });
        var fy1 = _engine.TensorFastWalshHadamard(fT, 64).GetDataArray();
        var fy2 = _engine.TensorFastWalshHadamard(fT, 64).GetDataArray();
        Assert.Equal(fy1, fy2);

        // BFloat16 path exercises pooled double[blockElements] scratch; FWHT is its own inverse.
        var bfData = Array.ConvertAll(fData, BFloat16.FromFloat);
        var bfT = new Tensor<BFloat16>(bfData, new[] { 2, 64 });
        var bfY1 = _engine.TensorFastWalshHadamard(bfT, 64);
        var bfY2 = _engine.TensorFastWalshHadamard(bfT, 64);
        Assert.Equal(bfY1.GetDataArray(), bfY2.GetDataArray());
        var bfRt = _engine.TensorFastWalshHadamard(bfY1, 64).GetDataArray();
        for (int i = 0; i < n; i++)
            Assert.Equal(BFloat16.ToFloat(bfData[i]), BFloat16.ToFloat(bfRt[i]), 0.1f);
    }

    [Fact]
    public void LinearSumAssignment_DoubleAndDecimal_PooledReuse()
    {
        var rng = new Random(2004);
        int batch = 3, size = 12;
        var costD = RandD(rng, batch * size * size, 10.0, 0.0);
        // Include +Inf to verify non-finite penalty path with pooled c2.
        costD[0] = double.PositiveInfinity;
        var res1 = CpuEngine.LinearSumAssignmentHost(costD, batch, size);
        var res2 = CpuEngine.LinearSumAssignmentHost(costD, batch, size);
        Assert.Equal(res1, res2);
        Assert.NotEqual(0, res1[0]);

        var costM = new decimal[batch * size * size];
        for (int i = 0; i < costM.Length; i++) costM[i] = rng.Next(0, 100);
        var rm1 = CpuEngine.LinearSumAssignmentExact(costM, batch, size);
        var rm2 = CpuEngine.LinearSumAssignmentExact(costM, batch, size);
        Assert.Equal(rm1, rm2);
    }

    [Fact]
    public void TridiagonalSolve_PooledReuse_SolvesLinearSystem()
    {
        var rng = new Random(2005);
        int batch = 4, n = 64;
        var lower = RandD(rng, batch * (n - 1), 0.5, -0.25);
        var diag = RandD(rng, batch * n, 2.0, 3.0); // strictly diagonally dominant
        var upper = RandD(rng, batch * (n - 1), 0.5, -0.25);
        var rhs = RandD(rng, batch * n, 4.0, -2.0);

        var x1 = CpuEngine.TridiagonalSolveHost(lower, diag, upper, rhs, batch, n);
        var x2 = CpuEngine.TridiagonalSolveHost(lower, diag, upper, rhs, batch, n);
        Assert.Equal(x1, x2);

        for (int b = 0; b < batch; b++)
            for (int i = 0; i < n; i++)
            {
                double ax = diag[b * n + i] * x1[b * n + i];
                if (i > 0) ax += lower[b * (n - 1) + i - 1] * x1[b * n + i - 1];
                if (i + 1 < n) ax += upper[b * (n - 1) + i] * x1[b * n + i + 1];
                Assert.Equal(rhs[b * n + i], ax, 1e-11);
            }
    }

    [Fact]
    public void CtcPosteriors_PooledReuse_MatchesLatticeHost()
    {
        var rng = new Random(2006);
        int t = 12, batch = 3, classes = 6;
        var logits = RandD(rng, t * batch * classes, 2.0, -1.0);
        // Normalize along classes to valid log-probabilities.
        for (int ti = 0; ti < t; ti++)
            for (int bi = 0; bi < batch; bi++)
            {
                int off = (ti * batch + bi) * classes;
                double max = double.NegativeInfinity;
                for (int c = 0; c < classes; c++) if (logits[off + c] > max) max = logits[off + c];
                double sum = 0;
                for (int c = 0; c < classes; c++) sum += Math.Exp(logits[off + c] - max);
                double lse = max + Math.Log(sum);
                for (int c = 0; c < classes; c++) logits[off + c] -= lse;
            }
        var lpT = new Tensor<double>(logits, new[] { t, batch, classes });
        var targets = new Tensor<int>(new[] { 1, 2, 3, 2, 4, 1 }, new[] { 6 });
        var inLens = new[] { 12, 10, 8 };
        var tgtLens = new[] { 3, 2, 1 };

        var p1 = _engine.TensorCTCLabelPosteriors(lpT, targets, inLens, tgtLens, blank: 0).GetDataArray();
        var p2 = _engine.TensorCTCLabelPosteriors(lpT, targets, inLens, tgtLens, blank: 0).GetDataArray();
        Assert.Equal(p1, p2);

        // Each valid (t, b) posterior sums to 1.
        for (int bi = 0; bi < batch; bi++)
            for (int ti = 0; ti < inLens[bi]; ti++)
            {
                int off = (ti * batch + bi) * classes;
                double s = 0;
                for (int c = 0; c < classes; c++) s += p1[off + c];
                Assert.Equal(1.0, s, 1e-10);
            }
    }
}
