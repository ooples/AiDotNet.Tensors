using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>
/// <see cref="Linalg.QR"/> against NumPy (LAPACK). The reference values come from
/// tools/reference-data/generate_qr_reference.py.
/// </summary>
public class QrReferenceTests
{
    public static IEnumerable<object[]> FactorCases => QrReferenceData.Factors.Keys.Select(name => new object[] { name });

    [Theory]
    [MemberData(nameof(FactorCases))]
    public void Factors_MatchLapack_Double(string name)
    {
        var (a, q, r) = QrReferenceData.Factors[name];
        var (actualQ, actualR) = Linalg.QR(ToTensor(a, x => x));
        AssertClose(q, actualQ, x => x, 1e-13);
        AssertClose(r, actualR, x => x, 1e-13);
        AssertClose(r, Linalg.QR(ToTensor(a, x => x), "r").R, x => x, 1e-13);
    }

    [Theory]
    [MemberData(nameof(FactorCases))]
    public void Factors_MatchLapack_Float(string name)
    {
        // 1e-200 and 1e200 are not floats; the same matrices at 1e-30 and 1e30 are, and their squares are not.
        double scale = name == "TinyEntries" ? 1e170 : name == "HugeEntries" ? 1e-170 : 1.0;
        var (a, q, r) = QrReferenceData.Factors[name];
        var (actualQ, actualR) = Linalg.QR(ToTensor(a, x => (float)(x * scale)));
        AssertClose(q, actualQ, x => x, 1e-6);
        AssertClose(r, actualR, x => x / scale, 1e-6);
    }

    [Theory]
    [InlineData("Tall")]
    [InlineData("Square")]
    [InlineData("Wide")]
    [InlineData("Identity")]
    [InlineData("UpperTriangular")]
    [InlineData("ZeroLeadingEntry")]
    [InlineData("ZeroFirstColumn")]
    [InlineData("OneByOne")]
    public void Factors_MatchLapack_Decimal(string name)
    {
        var (a, q, r) = QrReferenceData.Factors[name];
        var (actualQ, actualR) = Linalg.QR(ToTensor(a, x => (decimal)x));
        AssertClose(q, actualQ, x => (double)x, 1e-13);
        AssertClose(r, actualR, x => (double)x, 1e-13);
    }

    [Fact]
    public void BadlyScaledRows_GiveOrthogonalFactorsOfTheInput()
    {
        // Q's digits depend on rounding here (LAPACK's own are off by 2e-8), so only its defining properties are tested.
        double[] rowScale = { 1e-9, 1.0, 1e9, 1e-3, 1e3 };
        var a = (double[,])QrReferenceData.Factors["Tall"].A.Clone();
        for (int i = 0; i < 5; i++)
            for (int j = 0; j < 3; j++) a[i, j] *= rowScale[i];
        var (q, r) = Linalg.QR(ToTensor(a, x => x));
        double[] qD = q.GetDataArray(), rD = r.GetDataArray();
        for (int j = 0; j < 3; j++)
        {
            double largest = Enumerable.Range(0, 5).Max(row => Math.Abs(a[row, j]));
            for (int i = 0; i < 5; i++)
            {
                double product = 0;
                for (int k = 0; k < 3; k++) product += qD[i * 3 + k] * rD[k * 3 + j];
                Assert.True(Math.Abs(product - a[i, j]) <= 1e-14 * largest, $"QR differs from A at [{i}, {j}]");
            }

            for (int other = 0; other < 3; other++)
            {
                double dot = 0;
                for (int row = 0; row < 5; row++) dot += qD[row * 3 + j] * qD[row * 3 + other];
                Assert.Equal(j == other ? 1.0 : 0.0, dot, 13);
            }
        }
    }

    [Fact]
    public void Complete_ExtendsTheReducedFactors()
    {
        var (a, q, r) = QrReferenceData.Factors["Tall"];
        var (actualQ, actualR) = Linalg.QR(ToTensor(a, x => x), "complete");
        double[] full = actualQ.GetDataArray(), upper = actualR.GetDataArray();
        for (int i = 0; i < 5; i++)
            for (int j = 0; j < 5; j++)
            {
                double dot = 0;
                for (int row = 0; row < 5; row++) dot += full[row * 5 + i] * full[row * 5 + j];
                Assert.Equal(i == j ? 1.0 : 0.0, dot, 12);
                if (j < 3) Assert.Equal(q[i, j], full[i * 5 + j], 12);
                if (j < 3) Assert.Equal(i < 3 ? r[i, j] : 0.0, upper[i * 3 + j], 12);
            }
    }

    private static Tensor<T> ToTensor<T>(double[,] a, Func<double, T> convert)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        int m = a.GetLength(0), n = a.GetLength(1);
        var result = new Tensor<T>(new[] { m, n });
        T[] data = result.GetDataArray();
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) data[i * n + j] = convert(a[i, j]);
        return result;
    }

    /// <summary>Every entry within <paramref name="tolerance"/> of the reference, relative to the largest entry.</summary>
    private static void AssertClose<T>(double[,] expected, Tensor<T> actual, Func<T, double> toDouble, double tolerance)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        Assert.Equal(new[] { expected.GetLength(0), expected.GetLength(1) }, actual.Shape.ToArray());
        double largest = expected.Cast<double>().Max(Math.Abs);
        T[] data = actual.GetDataArray();
        for (int i = 0; i < data.Length; i++)
        {
            double wanted = expected[i / expected.GetLength(1), i % expected.GetLength(1)];
            double got = toDouble(data[i]);
            Assert.True(Math.Abs(got - wanted) <= tolerance * largest, $"entry {i}: expected {wanted:R}, got {got:R}");
        }
    }
}
