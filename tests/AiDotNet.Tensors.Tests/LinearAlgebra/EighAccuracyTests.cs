using System;
using System.Linq;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>
/// Eigenvalues and eigenvectors of matrices whose spectrum is known in closed form, over many scales.
/// </summary>
/// <remarks>
/// The convergence test used to be an absolute 1e-12, so [[2,1],[1,2]] * 1e-13 was taken for a diagonal
/// matrix: eigenvalues 2e-13 and 2e-13 instead of 1e-13 and 3e-13, with the identity as eigenvectors.
/// </remarks>
public class EighAccuracyTests
{
    [Fact]
    public void TinyIndependentBlock_KeepsItsOffDiagonalCoupling()
    {
        var matrix = FromValues(3, new[] { 1e-140, 0, 0, 0, 2e-300, 1e-300, 0, 1e-300, 2e-300 });
        var values = Linalg.Eigh(matrix).Eigenvalues.GetDataArray();
        Assert.Equal(1.0, values[0] / 1e-300, 13);
        Assert.Equal(3.0, values[1] / 1e-300, 13);
        Assert.Equal(1e-140, values[2]);
    }

    [Theory]
    [InlineData(1e-318)]
    [InlineData(1e-312)]
    public void SubnormalBlock_RetainsOrthonormalEigenvectors(double tiny)
    {
        var a = FromValues(3, new[] { 1.0, 0, 0, 0, 2 * tiny, tiny, 0, tiny, 2 * tiny });
        var (values, vectors) = Linalg.Eigh(a);
        Assert.True(values[0] < values[1]);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j <= i; j++)
                Assert.Equal(i == j ? 1.0 : 0.0, Enumerable.Range(0, 3).Sum(k => vectors[k, i] * vectors[k, j]), 13);
    }

    [Theory]
    [InlineData(48)]
    [InlineData(96)]
    public void TinyIndependentBlock_StraddlesTheDivideAndConquerSplit(int n)
    {
        var entries = new double[n * n];
        for (int i = 0; i < n; i++) entries[i * n + i] = 1e-140;
        int left = n / 2 - 1;
        int right = left + 1;
        entries[left * n + left] = entries[right * n + right] = 2e-300;
        entries[left * n + right] = entries[right * n + left] = 1e-300;
        var values = Linalg.Eigh(FromValues(n, entries)).Eigenvalues.GetDataArray();
        Assert.Equal(1.0, values[0] / 1e-300, 13);
        Assert.Equal(3.0, values[1] / 1e-300, 13);
        Assert.Equal(1e-140, values[2]);
    }

    [Theory]
    [InlineData(1e-20)]
    [InlineData(1e-13)]
    [InlineData(1e-7)]
    [InlineData(1.0)]
    [InlineData(1e8)]
    [InlineData(1e-200)]
    [InlineData(1e200)]
    public void Double_ValuesAndVectors_AreRightAtEveryScale(double scale)
    {
        foreach (int n in new[] { 2, 3, 16, 17, 40, 150 })
        {
            CheckPath(n, scale, upper: false, value => value, value => value, 1e-13);
            CheckPath(n, scale, upper: true, value => value, value => value, 1e-13);
        }
    }

    [Theory]
    [InlineData(1e-20)]
    [InlineData(1e-13)]
    [InlineData(1e-7)]
    [InlineData(1.0)]
    [InlineData(1e8)]
    public void Float_ValuesAndVectors_AreRightAtEveryScale(double scale)
    {
        foreach (int n in new[] { 2, 17, 150 })
        {
            CheckPath(n, scale, upper: false, value => (float)value, value => value, 1e-6);
        }
    }

    /// <summary>
    /// A^T A for A[i, j] = (7 i + 3 (j / step)) mod modulus, which has only a few nonzero eigenvalues. The sweeps used
    /// to run for ever on the rounding noise of the others.
    /// </summary>
    [Theory]
    [InlineData(80, 11, 1)]
    [InlineData(96, 13, 1)]
    [InlineData(96, 17, 2)]
    [InlineData(100, 13, 1)]
    [InlineData(300, 11, 1)]
    public void Double_SingularMatrix_Converges(int n, int modulus, int step)
    {
        double Entry(int i, int j) => (7 * i + j / step * 3) % modulus;
        var a = new double[n * n];
        for (int x = 0; x < n; x++)
        {
            for (int y = 0; y < n; y++)
            {
                a[x * n + y] = Enumerable.Range(0, n).Sum(i => Entry(i, x) * Entry(i, y));
            }
        }

        var input = new Tensor<double>(new[] { n, n });
        a.CopyTo(input.GetDataArray(), 0);
        var (values, vectors) = Linalg.Eigh(input);
        double[] w = values.GetDataArray();
        double[] v = vectors.GetDataArray();
        for (int x = 0; x < n; x++)
        {
            for (int y = 0; y <= x; y++)
            {
                double product = 0.0;
                double dot = 0.0;
                for (int k = 0; k < n; k++)
                {
                    product += v[x * n + k] * w[k] * v[y * n + k];
                    dot += v[x * n + k] * v[y * n + k];
                }

                Assert.True(Math.Abs(product - a[x * n + y]) <= 1e-12 * w[n - 1], $"V diag(w) V^T differs from A at [{x}, {y}]");
                Assert.True(Math.Abs(dot - (x == y ? 1.0 : 0.0)) <= 1e-12, $"rows {x} and {y} of V are not orthonormal");
            }
        }
    }

    /// <summary>I - 2 q q^T for a unit vector q is dense, with eigenvalue -1 once and 1 n-1 times.</summary>
    [Theory]
    [InlineData(5)]
    [InlineData(120)]
    public void Double_RepeatedEigenvalues_KeepAnOrthonormalBasis(int n)
    {
        double norm = Math.Sqrt(Enumerable.Range(1, n).Sum(i => (double)i * i));
        var a = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                a[i * n + j] = (i == j ? 1.0 : 0.0) - 2.0 * ((i + 1) / norm) * ((j + 1) / norm);
            }
        }

        var expected = Enumerable.Range(0, n).Select(i => i == 0 ? -1.0 : 1.0).ToArray();
        Check(n, a, expected, a, upper: false, 1.0, value => value, value => value, 1e-13);
    }

    /// <summary>
    /// The orders at which the matrix is divided once, twice and three times, all with distinct values,
    /// so that every part of the secular equation is used.
    /// </summary>
    [Theory]
    [InlineData(47)]
    [InlineData(48)]
    [InlineData(65)]
    [InlineData(130)]
    [InlineData(200)]
    public void Double_DividedMatrix_MatchesClosedForm(int n)
        => CheckPath<double>(n, 1.0, upper: false, value => value, value => value, 1e-13);

    [Fact]
    public void Double_OnlyTheSelectedTriangleIsRead()
    {
        // Lower triangle: [[2,1],[1,2]], eigenvalues 1 and 3. Upper triangle: [[2,0],[0,2]].
        var a = FromValues(2, new[] { 2.0, 0.0, 1.0, 2.0 });

        double[] lower = Linalg.Eigh(a, upper: false).Eigenvalues.GetDataArray();
        double[] upper = Linalg.Eigh(a, upper: true).Eigenvalues.GetDataArray();

        Assert.Equal(1.0, lower[0], 14);
        Assert.Equal(3.0, lower[1], 14);
        Assert.Equal(2.0, upper[0], 14);
        Assert.Equal(2.0, upper[1], 14);
    }

    [Theory]
    [InlineData(1e300, 1e-100)]
    [InlineData(1e100, 1e-200)]
    public void Double_ASeparateSmallEigenvalue_IsNotLostNextToALargeOne(double large, double small)
    {
        double[] values = Linalg.Eigh(FromValues(2, new[] { large, 0, 0, small })).Eigenvalues.GetDataArray();
        Assert.Equal(1.0, values[0] / small, 14);
        Assert.Equal(1.0, values[1] / large, 14);
    }

    [Theory]
    [InlineData(1e100)]
    [InlineData(1e300)]
    public void Double_NonzeroCouplings_DoNotEraseSmallEigenvaluesDuringNormalization(double large)
    {
        const int n = 48;
        var a = new double[n * n];
        for (int i = 0; i < n - 1; i++)
        {
            a[i * n + i] = 2e-250;
            a[i * n + i + 1] = a[(i + 1) * n + i] = 1e-270;
        }
        a[n * n - 1] = large;
        double[] values = Linalg.Eigh(FromValues(n, a)).Eigenvalues.GetDataArray();
        for (int i = 0; i < n - 1; i++) Assert.Equal(1.0, values[i] / 2e-250, 13);
        Assert.Equal(1.0, values[n - 1] / large, 13);
    }

    [Fact]
    public void Double_InputIsNotModified()
    {
        double[] values = { 4.0, 2.0, 2.0, 5.0 };
        var a = FromValues(2, values);

        Linalg.Eigh(a);

        Assert.Equal(values, a.GetDataArray());
    }

    [Fact]
    public void Double_ZeroMatrix_HasZeroValuesAndOrthonormalVectors()
        => Check(4, new double[16], new double[4], new double[16], upper: false, 1.0, value => value, value => value, 1e-15);

    /// <summary>
    /// The second-difference matrix (2 on the diagonal, -1 beside it), scaled and similarity-transformed
    /// by a reflection so that it is dense. Its eigenvalues are 2 - 2 cos(k pi / (n + 1)).
    /// </summary>
    private static void CheckPath<T>(
        int n, double scale, bool upper, Func<double, T> convert, Func<T, double> read, double tolerance)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // H = I - (2/n) 1 1^T, so (H A H)[i,j] = A[i,j] - (2/n)(r_i + r_j) + (4/n^2) sum(r), r = A 1.
        var rowSum = Enumerable.Range(0, n).Select(i => 2.0 - (i > 0 ? 1.0 : 0.0) - (i < n - 1 ? 1.0 : 0.0)).ToArray();
        double total = rowSum.Sum();
        var a = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double entry = i == j ? 2.0 : Math.Abs(i - j) == 1 ? -1.0 : 0.0;
                a[i * n + j] = scale * (entry - 2.0 / n * (rowSum[i] + rowSum[j]) + 4.0 / n / n * total);
            }
        }

        var expected = Enumerable.Range(1, n).Select(k => scale * (2.0 - 2.0 * Math.Cos(k * Math.PI / (n + 1)))).ToArray();

        // The other triangle holds NaN: it must not be read.
        var input = (double[])a.Clone();
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < i; j++)
            {
                input[upper ? i * n + j : j * n + i] = double.NaN;
            }
        }

        Check(n, input, expected, a, upper, scale, convert, read, tolerance);
    }

    private static void Check<T>(
        int n, double[] input, double[] expected, double[] full, bool upper, double scale,
        Func<double, T> convert, Func<T, double> read, double tolerance)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var (w, v) = Linalg.Eigh(FromValues(n, input.Select(convert).ToArray()), upper);
        double[] values = w.GetDataArray().Select(read).ToArray();
        double[] vectors = v.GetDataArray().Select(read).ToArray();
        for (int k = 0; k < n; k++)
        {
            Assert.True(Math.Abs(values[k] - expected[k]) <= tolerance * scale * 4,
                $"n = {n}, scale {scale:R}: eigenvalue {k} is {values[k]:R}, expected {expected[k]:R}");
            for (int i = 0; i < n; i++)
            {
                double residual = -values[k] * vectors[i * n + k];
                for (int j = 0; j < n; j++) residual += full[i * n + j] * vectors[j * n + k];
                Assert.True(Math.Abs(residual) <= tolerance * scale * 4,
                    $"n = {n}, scale {scale:R}: (A v - w v)[{i}] = {residual:R} for eigenvalue {k}");
            }

            for (int other = 0; other <= k; other++)
            {
                double dot = 0.0;
                for (int i = 0; i < n; i++) dot += vectors[i * n + k] * vectors[i * n + other];
                Assert.True(Math.Abs(dot - (k == other ? 1.0 : 0.0)) <= tolerance,
                    $"n = {n}, scale {scale:R}: v{k} . v{other} = {dot:R}");
            }
        }
    }

    private static Tensor<T> FromValues<T>(int n, T[] values)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var tensor = new Tensor<T>(new[] { n, n });
        Array.Copy(values, tensor.GetDataArray(), values.Length);
        return tensor;
    }
}
