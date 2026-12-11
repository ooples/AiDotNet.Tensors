using System;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>
/// The blocked Cholesky factorization (n >= 128) and the triangular-solve-plus-GEMM Cholesky inverse, against
/// double-precision references: reconstruction, the inverse, the opposite triangle, batching and the failure index.
/// </summary>
public class BlockedCholeskyTests
{
    // A = M·Mᵀ/n + I for a seeded M: well conditioned and SPD.
    private static double[] Spd(int n, int seed)
    {
        var random = new Random(seed);
        var m = new double[n * n];
        for (int i = 0; i < m.Length; i++) m[i] = random.NextDouble() * 2 - 1;
        var a = new double[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
            {
                double sum = 0;
                for (int k = 0; k < n; k++) sum += m[i * n + k] * m[j * n + k];
                a[i * n + j] = sum / n + (i == j ? 1 : 0);
            }
        return a;
    }

    private static double[] MatMul(double[] a, bool transA, double[] b, bool transB, int n)
    {
        var c = new double[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
            {
                double sum = 0;
                for (int k = 0; k < n; k++)
                    sum += (transA ? a[k * n + i] : a[i * n + k]) * (transB ? b[j * n + k] : b[k * n + j]);
                c[i * n + j] = sum;
            }
        return c;
    }

    private static double[] ToDouble<T>(Tensor<T> t, int start, int length)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var values = t.ToArray();
        var result = new double[length];
        for (int i = 0; i < length; i++) result[i] = Convert.ToDouble(values[start + i]);
        return result;
    }

    private static Tensor<T> FromDouble<T>(double[] values, params int[] shape)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var data = new T[values.Length];
        for (int i = 0; i < values.Length; i++) data[i] = (T)Convert.ChangeType(values[i], typeof(T));
        return new Tensor<T>(data, shape);
    }

    private static void AssertClose(double[] expected, double[] actual, double tolerance, string what)
    {
        double worst = 0;
        for (int i = 0; i < expected.Length; i++) worst = Math.Max(worst, Math.Abs(expected[i] - actual[i]));
        Assert.True(worst <= tolerance, $"{what}: max |difference| {worst:E3} > {tolerance:E1}");
    }

    private static void FactorAndInvert<T>(int n, bool upper, double tolerance)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var a = Spd(n, seed: n);
        var (factor, info) = Linalg.CholeskyEx(FromDouble<T>(a, n, n), upper);
        Assert.Equal(0, info.ToArray()[0]);
        var f = ToDouble(factor, 0, n * n);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                if (upper ? i > j : i < j) Assert.Equal(0.0, f[i * n + j]);
        AssertClose(a, upper ? MatMul(f, true, f, false, n) : MatMul(f, false, f, true, n), tolerance, "reconstruction");

        var inverse = ToDouble(Linalg.CholeskyInverse(factor, upper), 0, n * n);
        var identity = new double[n * n];
        for (int i = 0; i < n; i++) identity[i * n + i] = 1;
        AssertClose(identity, MatMul(a, false, inverse, false, n), 50 * tolerance, "A·A⁻¹");
    }

    [Theory]
    [InlineData(128, false)]
    [InlineData(200, false)]
    [InlineData(257, true)]
    [InlineData(300, true)]
    public void Double_FactorsAndInverts(int n, bool upper) => FactorAndInvert<double>(n, upper, 1e-11);

    [Theory]
    [InlineData(192, false)]
    [InlineData(257, true)]
    public void Float_FactorsAndInverts(int n, bool upper) => FactorAndInvert<float>(n, upper, 2e-5);

    [Fact]
    public void Batched_FactorsEachMatrix()
    {
        const int n = 150;
        var first = Spd(n, 1);
        var second = Spd(n, 2);
        var both = new double[2 * n * n];
        Array.Copy(first, both, n * n);
        Array.Copy(second, 0, both, n * n, n * n);
        var (factor, info) = Linalg.CholeskyEx(FromDouble<double>(both, 2, n, n), false);
        Assert.Equal(new[] { 0, 0 }, info.ToArray());
        AssertClose(second, MatMul(ToDouble(factor, n * n, n * n), false, ToDouble(factor, n * n, n * n), true, n), 1e-11,
            "second matrix");
        var inverse = Linalg.CholeskyInverse(factor);
        var identity = new double[n * n];
        for (int i = 0; i < n; i++) identity[i * n + i] = 1;
        AssertClose(identity, MatMul(first, false, ToDouble(inverse, 0, n * n), false, n), 1e-9, "first inverse");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void NotPositiveDefinite_ReportsTheMinorPastTheFirstBlock(bool upper)
    {
        const int n = 160, bad = 100;
        var a = Spd(n, 7);
        // Make the leading minor of order bad+1 indefinite: zero row/column `bad` and put -1 on its diagonal.
        for (int k = 0; k < n; k++) { a[bad * n + k] = 0; a[k * n + bad] = 0; }
        a[bad * n + bad] = -1;
        var (_, info) = Linalg.CholeskyEx(FromDouble<double>(a, n, n), upper);
        Assert.Equal(bad + 1, info.ToArray()[0]);
        var (_, floatInfo) = Linalg.CholeskyEx(FromDouble<float>(a, n, n), upper);
        Assert.Equal(bad + 1, floatInfo.ToArray()[0]);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Float_PivotPositiveOnlyBelowAFloatUlp_StillFactors(bool upper)
    {
        // A[64,64] exceeds A[64,0]^2 by ~2.6e-8: the blocked float update rounds 0.8f^2 to the stored diagonal and
        // would report minor 65; the double-accumulating retry keeps the positive residual.
        const int n = 128;
        var a = new float[n * n];
        for (int i = 0; i < n; i++) a[i * n + i] = 1f;
        a[64 * n] = a[64] = 0.8f;
        a[64 * n + 64] = 0.64000005f;
        var (factor, info) = Linalg.CholeskyEx(new Tensor<float>(a, new[] { n, n }), upper);
        Assert.Equal(0, info.ToArray()[0]);
        foreach (var v in factor.ToArray()) Assert.False(float.IsNaN(v) || float.IsInfinity(v));
    }
    // d/dL sum(CholeskyInverse(L)) at L = diag(2, 3): the diagonal is -1/4 and -2/27 (torch's cholesky_inverse_backward).
    [Fact]
    public void CholeskyInverse_RecordsItsGradient()
    {
        var l = new Tensor<float>(new[] { 2f, 0f, 0f, 3f }, new[] { 2, 2 });
        using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<float>();
        var loss = new AiDotNet.Tensors.Engines.CpuEngine().ReduceSum(Linalg.CholeskyInverse(l), null);
        var g = tape.ComputeGradients(loss, new[] { l })[l].ToArray();
        Assert.Equal(-0.25f, g[0], 5);
        Assert.Equal(-2f / 27f, g[3], 5);
    }

    // A tiny factor: X = 1/L^2 = 1e24 and d sum(X)/dL = -2/L^3 = -2e36 are both finite in float, though X·2·X is not.
    [Fact]
    public void CholeskyInverse_TinyFactor_HasAFiniteGradient()
    {
        var l = new Tensor<float>(new[] { 1e-12f }, new[] { 1, 1 });
        using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<float>();
        var loss = new AiDotNet.Tensors.Engines.CpuEngine().ReduceSum(Linalg.CholeskyInverse(l), null);
        float g = tape.ComputeGradients(loss, new[] { l })[l].ToArray()[0];
        Assert.False(float.IsNaN(g) || float.IsInfinity(g), $"gradient {g}");
        Assert.InRange(g, -2.0001e36f, -1.9999e36f);
    }

    // Against central differences on a general lower and upper factor (double).
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CholeskyInverse_GradientMatchesFiniteDifferences(bool upper)
    {
        const int n = 4;
        var random = new Random(3);
        var f = new double[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                if (upper ? j >= i : j <= i) f[i * n + j] = i == j ? 2 + random.NextDouble() : random.NextDouble() - 0.5;
        var r = new double[n * n];
        for (int i = 0; i < r.Length; i++) r[i] = random.NextDouble() * 2 - 1;
        var engine = new AiDotNet.Tensors.Engines.CpuEngine();
        double Loss(double[] values)
        {
            var x = Linalg.CholeskyInverse(new Tensor<double>(values, new[] { n, n }), upper).ToArray();
            double s = 0;
            for (int i = 0; i < x.Length; i++) s += x[i] * r[i];
            return s;
        }
        var factor = new Tensor<double>((double[])f.Clone(), new[] { n, n });
        double[] analytic;
        using (var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<double>())
        {
            var loss = engine.ReduceSum(engine.TensorMultiply(Linalg.CholeskyInverse(factor, upper), new Tensor<double>(r, new[] { n, n })), null);
            analytic = tape.ComputeGradients(loss, new[] { factor })[factor].ToArray();
        }
        for (int k = 0; k < f.Length; k++)
        {
            if (f[k] == 0) continue;   // entries outside the factor's triangle
            var plus = (double[])f.Clone(); plus[k] += 1e-6;
            var minus = (double[])f.Clone(); minus[k] -= 1e-6;
            double numeric = (Loss(plus) - Loss(minus)) / 2e-6;
            Assert.True(Math.Abs(numeric - analytic[k]) <= 1e-5 * (1 + Math.Abs(numeric)), $"[{k}]: {numeric} vs {analytic[k]}");
        }
    }
}
