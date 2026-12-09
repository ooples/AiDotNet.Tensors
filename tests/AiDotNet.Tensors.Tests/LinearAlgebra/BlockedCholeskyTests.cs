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
    }
}
