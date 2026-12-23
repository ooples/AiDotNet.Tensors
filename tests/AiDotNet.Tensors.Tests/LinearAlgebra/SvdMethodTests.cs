using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>
/// The choice of SVD method in every operation that has one, against NumPy. The reference values come from
/// tools/reference-data/generate_svd_reference.py.
/// </summary>
public class SvdMethodTests
{
    [Fact]
    public void LiteralZeroIsANumericOrderOrCutoff()
    {
        var v = new Tensor<double>(new[] { 2 });
        v.GetDataArray()[0] = 3;
        v.GetDataArray()[1] = 4;
        Assert.Equal(2.0, Linalg.Norm(v, 0).GetDataArray()[0]);
        var a = new Tensor<double>(new[] { 2, 2 });
        a.GetDataArray()[0] = 1;
        a.GetDataArray()[3] = 1e-20;
        Assert.Equal(2, Linalg.MatrixRank(a, 0, 0).GetDataArray()[0]);
        Assert.Equal(Linalg.MatrixRank(a, atol: 0).GetDataArray()[0], Linalg.MatrixRank(a, 0).GetDataArray()[0]);
        Assert.Equal(1.0, Linalg.Pinv(a, 0).GetDataArray()[3] / 1e20, 13);
    }

    public static IEnumerable<object[]> Cases =>
        from index in Enumerable.Range(0, SvdReferenceData.Cases.Count)
        from method in new[] { SvdMethod.Auto, SvdMethod.Jacobi, SvdMethod.DivideAndConquer }
        select new object[] { index, method };

    [Theory]
    [MemberData(nameof(Cases))]
    public void ValuesRankNormsAndCondition_MatchNumPy_Double(int index, SvdMethod method)
    {
        var expected = SvdReferenceData.Cases[index];
        var a = Matrix<double>(index);
        double[] values = Linalg.SvdVals(a, method).GetDataArray();
        double tolerance = 1e-13 * expected.Two;
        for (int i = 0; i < expected.Values.Length; i++)
        {
            Close(expected.Values[i], values[i], tolerance);
        }

        Assert.Equal(expected.Rank, Linalg.MatrixRank(method, a).GetDataArray()[0]);
        Close(expected.Two, Linalg.MatrixNorm(method, a, 2.0).GetDataArray()[0], tolerance);
        Close(expected.MinusTwo, Linalg.MatrixNorm(method, a, -2).GetDataArray()[0], tolerance);
        Close(expected.Nuclear, Linalg.Norm(method, a, "nuc").GetDataArray()[0], 1e-13 * expected.Nuclear);
        if (expected.Condition != 0.0)
        {
            Close(expected.Condition, Linalg.Cond(method, a).GetDataArray()[0], 1e-13 * expected.Condition * expected.Condition);
        }
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void ValuesAndRank_MatchNumPy_Float(int index, SvdMethod method)
    {
        var expected = SvdReferenceData.Cases[index];
        var a = Matrix<float>(index);
        float[] values = Linalg.SvdVals(a, method).GetDataArray();
        for (int i = 0; i < expected.Values.Length; i++)
        {
            Close(expected.Values[i], values[i], 1e-6 * expected.Two);
        }

        Assert.Equal(expected.Rank, Linalg.MatrixRank(method, a).GetDataArray()[0]);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Vectors_AreOrthonormalAndReproduceTheMatrix(int index, SvdMethod method)
    {
        var a = Matrix<double>(index);
        int m = a.Shape[0], n = a.Shape[1], k = Math.Min(m, n);
        double largest = SvdReferenceData.Cases[index].Two;
        foreach (bool full in new[] { false, true })
        {
            var (u, s, vh) = Linalg.Svd(a, method, full);
            int left = full ? m : k, right = full ? n : k;
            Assert.Equal(new[] { m, left }, u.Shape.ToArray());
            Assert.Equal(new[] { right, n }, vh.Shape.ToArray());
            double[] uD = u.GetDataArray(), sD = s.GetDataArray(), vD = vh.GetDataArray();
            for (int i = 0; i < m; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    double sum = 0.0;
                    for (int r = 0; r < k; r++) sum += uD[i * left + r] * sD[r] * vD[r * n + j];
                    Close(a.GetDataArray()[i * n + j], sum, 1e-13 * largest);
                }
            }

            for (int x = 0; x < left; x++)
                for (int y = 0; y <= x; y++)
                    Close(x == y ? 1.0 : 0.0, Enumerable.Range(0, m).Sum(i => uD[i * left + x] * uD[i * left + y]), 1e-12);
            for (int x = 0; x < right; x++)
                for (int y = 0; y <= x; y++)
                    Close(x == y ? 1.0 : 0.0, Enumerable.Range(0, n).Sum(j => vD[x * n + j] * vD[y * n + j]), 1e-12);
        }
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Pinv_IsThePseudoinverse(int index, SvdMethod method)
    {
        // P is the pseudoinverse exactly when A P A = A, P A P = P, and A P and P A are symmetric.
        var a = Matrix<double>(index);
        var p = Linalg.Pinv(method, a);
        var ap = Product(a, p);
        var pa = Product(p, a);
        double largest = SvdReferenceData.Cases[index].Two;
        double inverse = Linalg.SvdVals(p, SvdMethod.Jacobi).GetDataArray()[0];
        double tolerance = 1e-13 * largest * inverse;
        Same(a, Product(ap, a), tolerance * largest);
        Same(p, Product(pa, p), tolerance * inverse);
        Same(ap, ap.Transpose(), tolerance);
        Same(pa, pa.Transpose(), tolerance);
    }

    [Theory]
    [InlineData(16, 16)]
    [InlineData(17, 17)]
    [InlineData(200, 16)]
    [InlineData(17, 200)]
    public void Auto_IsJacobiUpTo16AndDivideAndConquerAbove(int m, int n)
    {
        var a = Pattern<double>(m, n, 17, 1, 5);
        var expected = Math.Min(m, n) <= 16 ? SvdMethod.Jacobi : SvdMethod.DivideAndConquer;
        Assert.Equal(Linalg.Svd(a, expected).S.GetDataArray(), Linalg.Svd(a, SvdMethod.Auto).S.GetDataArray());
        Assert.Equal(Linalg.Svd(a, expected).U.GetDataArray(), Linalg.Svd(a, SvdMethod.Auto).U.GetDataArray());
    }

    [Fact]
    public void Jacobi_KeepsTinyValuesOfABadlyScaledMatrix()
    {
        // Columns scaled by 1, 1e-10, 1e-20, ...: the rank at a relative tolerance of 1e-70 is full.
        const int n = 7;
        var a = Pattern<double>(n, n, 11, 1, 5);
        for (int i = 0; i < n * n; i++) a.GetDataArray()[i] *= Math.Pow(10, -10 * (i % n));

        Assert.Equal(n, Linalg.MatrixRank(SvdMethod.Jacobi, a, rtol: 1e-70).GetDataArray()[0]);
        double jacobi = Linalg.Cond(SvdMethod.Jacobi, a).GetDataArray()[0];
        Assert.InRange(jacobi, 1e58, 1e64);

        // At the default tolerance both count the same values.
        int rank = Linalg.MatrixRank(SvdMethod.DivideAndConquer, a).GetDataArray()[0];
        Assert.Equal(rank, Linalg.MatrixRank(SvdMethod.Jacobi, a).GetDataArray()[0]);
    }

    [Fact]
    public void MatrixRank_OfASymmetricMatrix_ReadsTheLowerTriangle()
    {
        // As numpy.linalg.matrix_rank(a, hermitian=True): the entry above the diagonal is not used.
        var a = new Tensor<double>(new[] { 2, 2 });
        new double[] { 1, 9, 1, 1 }.CopyTo(a.GetDataArray(), 0);
        Assert.Equal(1, Linalg.MatrixRank(a, hermitian: true).GetDataArray()[0]);
        Assert.Equal(2, Linalg.MatrixRank(a).GetDataArray()[0]);
        Assert.Throws<ArgumentException>(() => Linalg.MatrixRank(new Tensor<double>(new[] { 2, 3 }), hermitian: true));

        // Negative eigenvalues count with their size.
        new double[] { 0, 1, 1, 0 }.CopyTo(a.GetDataArray(), 0);
        Assert.Equal(2, Linalg.MatrixRank(a, hermitian: true).GetDataArray()[0]);
    }

    [Fact]
    public void MatrixRank_WithAnAbsoluteTolerance_IgnoresTheRelativeDefault()
    {
        var a = new Tensor<double>(new[] { 2, 2 });
        new double[] { 1, 0, 0, 1e-17 }.CopyTo(a.GetDataArray(), 0);
        Assert.Equal(1, Linalg.MatrixRank(a).GetDataArray()[0]);
        Assert.Equal(2, Linalg.MatrixRank(a, atol: 1e-20).GetDataArray()[0]);
        Assert.Equal(1, Linalg.MatrixRank(a, atol: 1e-20, rtol: 1e-10).GetDataArray()[0]);
    }

    [Fact]
    public void MatrixNorm_ReducesTheGivenDimensions()
    {
        // B[k] = [[1, 2], [3, 4]] + k stored with the matrix dimensions first.
        var a = new Tensor<double>(new[] { 2, 2, 3 });
        for (int i = 0; i < 4; i++)
            for (int k = 0; k < 3; k++) a.GetDataArray()[i * 3 + k] = i + 1 + k;
        foreach (object order in new object[] { "fro", "nuc", 1.0, 2.0, -2.0, double.PositiveInfinity })
        {
            double[] norms = Linalg.MatrixNorm(a, order, new[] { 0, 1 }).GetDataArray();
            for (int k = 0; k < 3; k++)
            {
                var single = new Tensor<double>(new[] { 2, 2 });
                for (int i = 0; i < 4; i++) single.GetDataArray()[i] = i + 1 + k;
                Close(Linalg.MatrixNorm(single, order).GetDataArray()[0], norms[k], 1e-14);
            }
        }

        Assert.Equal(new[] { 1, 1, 3 }, Linalg.MatrixNorm(a, "fro", new[] { 0, 1 }, true).Shape.ToArray());
        Assert.Throws<ArgumentException>(() => Linalg.MatrixNorm(a, "fro", new[] { 1, 1 }));

        // Without an order and dimensions: all entries, as numpy.linalg.norm.
        Close(Math.Sqrt(a.GetDataArray().Sum(x => x * x)), Linalg.Norm(a).GetDataArray().Single(), 1e-14);
    }

    [Fact]
    public void DivideAndConquer_RefusesOtherElementTypes()
    {
        var a = new Tensor<decimal>(new[] { 2, 2 });
        Assert.Throws<NotSupportedException>(() => Linalg.Svd(a, SvdMethod.DivideAndConquer));
        Assert.Throws<ArgumentOutOfRangeException>(() => Linalg.Svd(a, (SvdMethod)7));
        Assert.Equal(2, Linalg.Svd(a, SvdMethod.Auto).S.Length);
    }

    [Theory]
    [InlineData(SvdMethod.Jacobi)]
    [InlineData(SvdMethod.DivideAndConquer)]
    public void Batch_GivesEachMatrixItsOwnResult(SvdMethod method)
    {
        var first = Pattern<double>(70, 66, 11, 1, 5);
        var second = Pattern<double>(70, 66, 13, 2, 0);
        var batch = new Tensor<double>(new[] { 2, 70, 66 });
        first.GetDataArray().CopyTo(batch.GetDataArray(), 0);
        second.GetDataArray().CopyTo(batch.GetDataArray(), first.Length);
        double[] values = Linalg.SvdVals(batch, method).GetDataArray();
        Assert.Equal(Linalg.SvdVals(first, method).GetDataArray(), values.Take(66).ToArray());
        Assert.Equal(Linalg.SvdVals(second, method).GetDataArray(), values.Skip(66).ToArray());
        Assert.Equal(first.GetDataArray(), batch.GetDataArray().Take(first.Length).ToArray());
    }

    private static Tensor<T> Matrix<T>(int index)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var c = SvdReferenceData.Cases[index];
        return Pattern<T>(c.Rows, c.Columns, c.Modulus, c.Step, c.Shift);
    }

    private static Tensor<T> Pattern<T>(int m, int n, int modulus, int step, int shift)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var a = new Tensor<T>(new[] { m, n });
        T[] data = a.GetDataArray();
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                data[i * n + j] = (T)Convert.ChangeType((7 * i + 3 * (j / step)) % modulus + (i == j ? shift : 0), typeof(T));
        return a;
    }

    private static Tensor<double> Product(Tensor<double> a, Tensor<double> b)
    {
        int m = a.Shape[0], k = a.Shape[1], n = b.Shape[1];
        var c = new Tensor<double>(new[] { m, n });
        double[] x = a.GetDataArray(), y = b.GetDataArray(), z = c.GetDataArray();
        for (int i = 0; i < m; i++)
            for (int r = 0; r < k; r++)
                for (int j = 0; j < n; j++) z[i * n + j] += x[i * k + r] * y[r * n + j];
        return c;
    }

    private static void Same(Tensor<double> expected, Tensor<double> actual, double tolerance)
    {
        double[] x = expected.Contiguous().GetDataArray(), y = actual.Contiguous().GetDataArray();
        Assert.Equal(x.Length, y.Length);
        for (int i = 0; i < x.Length; i++) Close(x[i], y[i], tolerance);
    }

    private static void Close(double expected, double actual, double tolerance)
        => Assert.True(Math.Abs(expected - actual) <= tolerance, $"expected {expected:R}, got {actual:R}, tolerance {tolerance:E1}");
}
