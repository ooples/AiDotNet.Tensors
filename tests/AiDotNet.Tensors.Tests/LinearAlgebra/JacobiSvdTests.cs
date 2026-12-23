using System;
using System.Linq;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>
/// The preconditioned Jacobi SVD on matrices with known singular values, including sizes that use the
/// parallel and the preconditioned paths, and on badly scaled matrices.
/// </summary>
public class JacobiSvdTests
{
    private static readonly double[] Mixed =
    {
        4, 1, -2, 3,
        1, 5, 2, -1,
        -3, 2, 6, 1,
        2, -1, 1, 7,
        1, 3, -1, 2,
    };

    // Singular values of Mixed with its columns multiplied by 1, 1e-8, 1e-16 and 1e-24, computed with
    // mpmath 80-digit arithmetic (mp.svd_r). NumPy's bidiagonal method is only accurate to about 1e-16
    // times the largest value, which is larger than the last two.
    private static readonly double[] MixedValues =
    {
        5.5677643628300219, 6.2836192570637136e-8, 4.4523622282744143e-16, 4.3392972351015364e-24,
    };

    [Theory]
    [InlineData(new[] { 0, 1, 2, 3 }, false)]
    [InlineData(new[] { 3, 2, 1, 0 }, false)]
    [InlineData(new[] { 2, 0, 3, 1 }, false)]
    [InlineData(new[] { 0, 1, 2, 3 }, true)]
    [InlineData(new[] { 3, 2, 1, 0 }, true)]
    public void Double_BadlyScaled_EveryValueIsAccurateRelativeToItself(int[] columnOrder, bool transpose)
    {
        var a = new double[20];
        for (int i = 0; i < 5; i++)
        {
            for (int j = 0; j < 4; j++)
            {
                int source = columnOrder[j];
                a[transpose ? j * 5 + i : i * 4 + j] = Mixed[i * 4 + source] * Math.Pow(10.0, -8 * source);
            }
        }

        double[] values = Linalg.Svd(transpose ? FromValues(4, 5, a) : FromValues(5, 4, a), SvdMethod.Jacobi, false).S.GetDataArray();

        for (int k = 0; k < 4; k++)
        {
            Assert.True(Math.Abs(values[k] / MixedValues[k] - 1.0) < 1e-13, $"value {k} is {values[k]:R}, expected {MixedValues[k]:R}");
        }
    }

    // Singular values of the matrix below, whose columns span the range of double, by mpmath with 1400 digits (mp.svd_r).
    private static readonly double[] FullRangeValues =
    {
        3.8729833462074171e+294, 3.9097900625651668e+210, 3.1562517394196294e+126, 3.3987978623478387e+42,
        2.5316134943519356e-42, 2.2670649772380585e-126, 1.5082904565434951e-210, 1.5253077566878116e-294,
    };

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Double_OverTheWholeRange_EveryValueIsAccurateRelativeToItself(bool transpose)
    {
        const int n = 8;
        double[] powers = { 1e294, 1e210, 1e126, 1e42, 1e-42, 1e-126, 1e-210, 1e-294 };
        var a = new double[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
            {
                int column = 7 - j; // The smallest first.
                a[transpose ? j * n + i : i * n + j] =
                    ((13 * i * i + 7 * column * column * column + 5 * i * column) % 17 - 8) / 4.0 * powers[column];
            }

        var (u, s, vh) = Linalg.Svd(FromValues(n, n, a), SvdMethod.Jacobi, false);
        for (int k = 0; k < n; k++)
            Assert.True(Math.Abs(s.GetDataArray()[k] / FullRangeValues[k] - 1.0) < 1e-13, $"value {k} is {s.GetDataArray()[k]:R}");
        foreach (var vectors in new[] { u, vh })
        {
            double[] v = vectors.GetDataArray();
            for (int p = 0; p < n; p++)
                for (int q = 0; q < n; q++)
                {
                    double rows = Enumerable.Range(0, n).Sum(i => v[p * n + i] * v[q * n + i]);
                    Assert.InRange(rows - (p == q ? 1.0 : 0.0), -1e-14, 1e-14);
                }
        }

        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
            {
                double product = Enumerable.Range(0, n)
                    .Sum(k => u.GetDataArray()[i * n + k] * (s.GetDataArray()[k] / FullRangeValues[0]) * vh.GetDataArray()[k * n + j]);
                Assert.InRange(product - a[i * n + j] / FullRangeValues[0], -1e-14, 1e-14);
            }
    }

    [Theory]
    [InlineData(1e300, 1e-300)]
    [InlineData(1e-300, 1e300)]
    [InlineData(1.7e308, 1e-300)]
    public void Double_Diagonal_KeepsBothValues(double first, double second)
    {
        double[] s = Linalg.Svd(FromValues(2, 2, new[] { first, 0.0, 0.0, second }), SvdMethod.Jacobi, false).S.GetDataArray();
        Assert.InRange(s[0] / Math.Max(first, second), 1.0 - 1e-14, 1.0 + 1e-14);
        Assert.InRange(s[1] / Math.Min(first, second), 1.0 - 1e-14, 1.0 + 1e-14);
    }

    [Theory]
    [InlineData(1, 1, 1.0)]
    [InlineData(1, 7, 1.0)]
    [InlineData(7, 1, 1.0)]
    [InlineData(20, 5, 1.0)]
    [InlineData(5, 20, 1.0)]
    [InlineData(33, 33, 1.0)]
    [InlineData(150, 150, 1.0)]
    [InlineData(200, 40, 1.0)]
    [InlineData(40, 200, 1.0)]
    [InlineData(50, 50, 1e-200)]
    [InlineData(50, 50, 1e200)]
    public void Double_KnownSpectrum_ValuesAndVectorsAreRight(int m, int n, double scale)
    {
        // Every third value is zero and values repeat, so the matrix is rank deficient.
        int k = Math.Min(m, n);
        var expected = Enumerable.Range(0, k).Select(i => i % 3 == 2 ? 0.0 : 1.0 + i / 6).ToArray();
        double[] a = Known(m, n, expected);
        var ordered = expected.OrderByDescending(value => value).ToArray();
        foreach (bool full in new[] { false, true })
        {
            var (u, s, vh) = Linalg.Svd(FromValues(m, n, a.Select(value => value * scale).ToArray()), SvdMethod.Jacobi, full);
            Check(m, n, a, ordered, u.GetDataArray(), s.GetDataArray().Select(value => value / scale).ToArray(),
                vh.GetDataArray(), full, 1e-13);
        }
    }

    /// <summary>
    /// A[i, j] = (7 i + 3 (j / step)) mod modulus has a low rank. Rounding errors in the dependent columns shrank to
    /// numbers with almost no digits, on which the rotations never converged. When the lengths of
    /// those columns differ greatly, a tiny rotation can also stop refinement too early.
    /// </summary>
    [Theory]
    [InlineData(96, 2, 2)]
    [InlineData(100, 2, 2)]
    [InlineData(100, 11, 2)]
    [InlineData(128, 5, 3)]
    [InlineData(160, 11, 1)]
    [InlineData(168, 5, 4)]
    [InlineData(200, 2, 1)]
    public void Double_LowRankPattern_Converges(int n, int modulus, int step)
    {
        var a = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                a[i * n + j] = (7 * i + 3 * (j / step)) % modulus;
            }
        }

        var (u, s, vh) = Linalg.Svd(FromValues(n, n, a), SvdMethod.Jacobi, false);
        double[] values = s.GetDataArray();
        Check(n, n, a.Select(value => value / values[0]).ToArray(), values.Select(value => value / values[0]).ToArray(),
            u.GetDataArray(), values.Select(value => value / values[0]).ToArray(), vh.GetDataArray(), false, 1e-13);
    }

    [Theory]
    [InlineData(20, 5)]
    [InlineData(5, 20)]
    [InlineData(60, 60)]
    public void Float_KnownSpectrum_ValuesAndVectorsAreRight(int m, int n)
    {
        int k = Math.Min(m, n);
        var expected = Enumerable.Range(0, k).Select(i => k - (double)i).ToArray();
        double[] a = Known(m, n, expected);
        foreach (bool full in new[] { false, true })
        {
            var (u, s, vh) = Linalg.Svd(FromValues(m, n, a.Select(value => (float)value).ToArray()), SvdMethod.Jacobi, full);
            Check(m, n, a, expected, Widen(u), Widen(s), Widen(vh), full, 1e-6);
        }
    }

    [Theory]
    [InlineData(4, 3)]
    [InlineData(3, 4)]
    public void Double_ZeroMatrix_HasZeroValuesAndOrthonormalVectors(int m, int n)
    {
        var (u, s, vh) = Linalg.Svd(FromValues(m, n, new double[m * n]), SvdMethod.Jacobi, true);

        Check(m, n, new double[m * n], new double[3], u.GetDataArray(), s.GetDataArray(), vh.GetDataArray(), true, 1e-15);
    }

    [Fact]
    public void Double_InputIsNotModified()
    {
        double[] values = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.5 };
        var a = FromValues(3, 2, values);

        Linalg.Svd(a);

        Assert.Equal(values, a.GetDataArray());
    }

    /// <summary>H_x diag(values) H_y with two reflections, whose singular values are the given ones.</summary>
    private static double[] Known(int m, int n, double[] values)
    {
        double[] x = Unit(m), y = Unit(n);
        var a = new double[m * n];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double sum = 0.0;
                for (int k = 0; k < values.Length; k++)
                {
                    sum += ((i == k ? 1.0 : 0.0) - 2.0 * x[i] * x[k]) * values[k] * ((j == k ? 1.0 : 0.0) - 2.0 * y[j] * y[k]);
                }

                a[i * n + j] = sum;
            }
        }

        return a;
    }

    private static double[] Unit(int length)
    {
        var x = Enumerable.Range(0, length).Select(i => 1.0 + i % 5).ToArray();
        double norm = Math.Sqrt(x.Sum(value => value * value));
        return x.Select(value => value / norm).ToArray();
    }

    private static void Check(
        int m, int n, double[] a, double[] expected, double[] u, double[] s, double[] vh, bool full, double tolerance)
    {
        int k = Math.Min(m, n);
        int uColumns = full ? m : k;
        int vRows = full ? n : k;
        double scale = Math.Max(1.0, expected.Max());
        for (int i = 0; i < k; i++)
        {
            Assert.True(Math.Abs(s[i] - expected[i]) <= tolerance * scale, $"{m}x{n}: value {i} is {s[i]:R}, expected {expected[i]:R}");
        }

        AssertOrthonormal(uColumns, m, (row, column) => u[row * uColumns + column], tolerance);
        AssertOrthonormal(vRows, n, (row, column) => vh[column * n + row], tolerance);
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double sum = 0.0;
                for (int r = 0; r < k; r++) sum += u[i * uColumns + r] * s[r] * vh[r * n + j];
                Assert.True(Math.Abs(sum - a[i * n + j]) <= tolerance * scale, $"{m}x{n}: entry ({i},{j}) is {sum:R}, expected {a[i * n + j]:R}");
            }
        }
    }

    private static void AssertOrthonormal(int count, int length, Func<int, int, double> entry, double tolerance)
    {
        for (int i = 0; i < count; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double dot = 0.0;
                for (int row = 0; row < length; row++) dot += entry(row, i) * entry(row, j);
                Assert.True(Math.Abs(dot - (i == j ? 1.0 : 0.0)) <= tolerance, $"vectors {i} and {j}: {dot:R}");
            }
        }
    }

    private static double[] Widen(Tensor<float> tensor) => tensor.GetDataArray().Select(value => (double)value).ToArray();

    private static Tensor<T> FromValues<T>(int m, int n, T[] values)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var tensor = new Tensor<T>(new[] { m, n });
        Array.Copy(values, tensor.GetDataArray(), values.Length);
        return tensor;
    }
}
