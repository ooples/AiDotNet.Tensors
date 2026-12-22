using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Engines.BlasManaged;
using AiDotNet.Tensors.Helpers;
using VectorD = System.Numerics.Vector<double>;

namespace AiDotNet.Tensors.LinearAlgebra.Decompositions;

/// <summary>
/// Building blocks of the dense double decompositions: vector loops, matrix products and Householder
/// reflectors. Matrices are stored by column.
/// </summary>
internal static class DenseKernels
{
    internal const double Epsilon = 2.220446049250313e-16;

    // Outside this range the square of an entry may leave the range of double.
    internal const double SafeSmall = 1e-120;
    internal const double SafeLarge = 1e120;

    /// <summary>Reflectors that are collected into one matrix product.</summary>
    internal const int ReflectorBlock = 32;

    // Columns updated together: a tile of a matrix of order 1000 fits in the second-level cache.
    private const int TileColumns = 48;

    // Entries touched below which a loop runs on the calling thread.
    private const long ParallelWork = 1_000_000;

    /// <summary>a b + c, rounded once where the runtime offers it.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static VectorD MultiplyAdd(VectorD a, VectorD b, VectorD c)
#if NET9_0_OR_GREATER
        => System.Numerics.Vector.FusedMultiplyAdd(a, b, c);
#else
        => a * b + c;
#endif

    /// <summary>Runs the body for 0..count-1; pieces write to separate memory, so the order does not matter.</summary>
    internal static void ForEach(int count, long workPerItem, Action<int> body)
    {
        // These loops run once per column of a factorization, so waking and joining the other threads has
        // to be far cheaper than the loop itself.
        if (count * workPerItem < ParallelWork)
        {
            for (int i = 0; i < count; i++)
            {
                body(i);
            }

            return;
        }

        CpuParallelSettings.ParallelForOrSerial(0, count, count * workPerItem, body, deterministicSafe: true);
    }

    /// <summary>C = op(A) op(B), where op(A) is m x k and op(B) is k x n.</summary>
    internal static void Multiply(
        int m, int n, int k,
        double[] a, int aOffset, int lda, bool transposeA,
        double[] b, int bOffset, int ldb, bool transposeB,
        double[] c, int cOffset, int ldc)
    {
        if (m == 0 || n == 0)
        {
            return;
        }

        if (k == 0)
        {
            for (int j = 0; j < n; j++)
            {
                Array.Clear(c, cOffset + j * ldc, m);
            }

            return;
        }

        // The kernel works by row: C by column is C^T = op(B)^T op(A)^T by row.
        BlasManaged.Gemm<double>(
            b.AsSpan(bOffset), ldb, transposeB, a.AsSpan(aOffset), lda, transposeA, c.AsSpan(cOffset), ldc, n, m, k);
    }

    /// <summary>C becomes C - A B^T (or C - A B).</summary>
    internal static void SubtractProduct(
        int m, int n, int k,
        double[] a, int aOffset, int lda,
        double[] b, int bOffset, int ldb, bool transposeB,
        double[] c, int cOffset, int ldc)
    {
        if (m == 0 || n == 0 || k == 0)
        {
            return;
        }

        ForEachTile(n, 2L * m * k, m * TileColumns, (first, columns, scratch) => SubtractTile(
            m, columns, k, a, aOffset, lda, b, bOffset + (transposeB ? first : first * ldb), ldb, transposeB,
            c, cOffset + first * ldc, ldc, scratch));
    }

    private static void SubtractTile(
        int m, int n, int k,
        double[] a, int aOffset, int lda,
        double[] b, int bOffset, int ldb, bool transposeB,
        double[] c, int cOffset, int ldc, double[] scratch)
    {
        Multiply(m, n, k, a, aOffset, lda, false, b, bOffset, ldb, transposeB, scratch, 0, m);
        for (int j = 0; j < n; j++)
        {
            AddScaled(-1.0, scratch, j * m, c, cOffset + j * ldc, m);
        }
    }

    /// <summary>
    /// Runs the body on neighbouring groups of columns, which stay in cache, with a scratch array each.
    /// </summary>
    private static void ForEachTile(int columns, long workPerColumn, int scratchLength, Action<int, int, double[]> body)
        => ForEach((columns + TileColumns - 1) / TileColumns, workPerColumn * TileColumns, tile =>
        {
            int first = tile * TileColumns;
            double[] scratch = ArrayPool<double>.Shared.Rent(scratchLength);
            try
            {
                body(first, Math.Min(TileColumns, columns - first), scratch);
            }
            finally
            {
                ArrayPool<double>.Shared.Return(scratch);
            }
        });

    /// <summary>
    /// The columns of X become H_0 H_1 ... H_(count-1) times themselves.
    /// </summary>
    /// <param name="a">Reflector k is in column k from row k + shift + 1 on; the 1 above it is implied.</param>
    /// <param name="lda">The leading dimension of a.</param>
    /// <param name="shift">0 for QR factors, 1 for a tridiagonal reduction.</param>
    /// <param name="tau">The factors of the reflectors.</param>
    /// <param name="count">The number of reflectors.</param>
    /// <param name="x">The matrix to transform.</param>
    /// <param name="m">Its number of rows.</param>
    /// <param name="columns">Its number of columns.</param>
    internal static void ApplyReflectors(
        double[] a, int lda, int shift, double[] tau, int count, double[] x, int m, int columns)
    {
        if (count == 0 || columns == 0)
        {
            return;
        }

        if ((long)m * columns * count < 60_000)
        {
            for (int j = 0; j < columns; j++)
            {
                for (int k = count - 1; k >= 0; k--)
                {
                    int head = k + shift;
                    int below = m - head - 1;
                    if (tau[k] == 0.0)
                    {
                        continue;
                    }

                    double dot = x[j * m + head] + Dot(a, k * lda + head + 1, x, j * m + head + 1, below);
                    x[j * m + head] -= tau[k] * dot;
                    AddScaled(-tau[k] * dot, a, k * lda + head + 1, x, j * m + head + 1, below);
                }
            }

            return;
        }

        const int b = ReflectorBlock;
        int blocks = (count + b - 1) / b;
        var v = new double[blocks][];
        var t = new double[blocks][];
        ForEach(blocks, 2L * m * b * b, block =>
        {
            int first = block * b;
            int size = Math.Min(b, count - first);
            v[block] = new double[(m - first - shift) * size];
            t[block] = new double[size * size];
            BuildBlock(a, lda, first, shift, size, m - first - shift, tau, v[block], t[block]);
        });

        ForEachTile(columns, 4L * m * count, (m + 2 * b) * TileColumns, (column, width, scratch) =>
        {
            for (int block = blocks - 1; block >= 0; block--)
            {
                int top = block * b + shift;
                int size = Math.Min(b, count - block * b);
                ApplyTile(v[block], t[block], false, m - top, size, x, column * m + top, m, width, scratch);
            }
        });
    }

    /// <summary>C becomes C - V op(T) V^T C for a narrow matrix C.</summary>
    private static void ApplyTile(
        double[] v, double[] t, bool transposeT, int rows, int size, double[] c, int cOffset, int ldc, int width, double[] scratch)
    {
        int second = size * width;
        int third = 2 * second;
        Multiply(size, width, rows, v, 0, rows, true, c, cOffset, ldc, false, scratch, 0, size);
        Multiply(size, width, size, t, 0, size, transposeT, scratch, 0, size, false, scratch, second, size);
        Multiply(rows, width, size, v, 0, rows, false, scratch, second, size, false, scratch, third, rows);
        for (int j = 0; j < width; j++)
        {
            AddScaled(-1.0, scratch, third + j * rows, c, cOffset + j * ldc, rows);
        }
    }

    /// <summary>
    /// Applies H_(first+size-1) ... H_first to the given columns of x: the update of a QR factorization.
    /// </summary>
    internal static void ApplyBlockTransposed(
        double[] a, int m, int first, int size, double[] tau, double[] x, int column, int columns)
    {
        if (columns == 0)
        {
            return;
        }

        int rows = m - first;
        var v = new double[rows * size];
        var t = new double[size * size];
        BuildBlock(a, m, first, 0, size, rows, tau, v, t);
        ForEachTile(columns, 4L * rows * size, (rows + 2 * size) * TileColumns, (offset, width, scratch) =>
            ApplyTile(v, t, true, rows, size, x, (column + offset) * m + first, m, width, scratch));
    }

    /// <summary>V and the upper triangular T with H_first ... H_(first+size-1) = I - V T V^T.</summary>
    private static void BuildBlock(
        double[] a, int lda, int first, int shift, int size, int rows, double[] tau, double[] v, double[] t)
    {
        var gram = new double[size * size];
        int top = first + shift;
        Array.Clear(v, 0, rows * size);
        for (int k = 0; k < size; k++)
        {
            v[k * rows + k] = 1.0;
            Array.Copy(a, (first + k) * lda + top + k + 1, v, k * rows + k + 1, rows - k - 1);
        }

        Multiply(size, size, rows, v, 0, rows, true, v, 0, rows, false, gram, 0, size);
        Array.Clear(t, 0, t.Length);
        for (int k = 0; k < size; k++)
        {
            double factor = tau[first + k];
            t[k * size + k] = factor;
            for (int i = 0; i < k; i++)
            {
                double sum = 0.0;
                for (int p = i; p < k; p++)
                {
                    sum += t[p * size + i] * gram[k * size + p];
                }

                t[k * size + i] = -factor * sum;
            }
        }
    }

    /// <summary>
    /// Replaces x by the vector v of H = I - tau v v^T, v[0] = 1, with H x = (beta, 0, ..., 0).
    /// </summary>
    internal static (double Beta, double Tau) MakeReflector(double[] x, int offset, int length)
    {
        double alpha = x[offset];
        double below = Norm(x, offset + 1, length - 1);
        x[offset] = 1.0;
        if (below == 0.0)
        {
            return (alpha, 0.0);
        }

        double norm = Hypot(alpha, below);
        double beta = alpha >= 0.0 ? -norm : norm;
        double head = alpha - beta;
        for (int i = 1; i < length; i++)
        {
            x[offset + i] /= head;
        }

        return (beta, (beta - alpha) / beta);
    }

    /// <summary>x becomes x - tau (v . x) v.</summary>
    internal static void Reflect(double[] v, int vOffset, double tau, double[] x, int xOffset, int length)
    {
        if (tau == 0.0)
        {
            return;
        }

        double dot = Dot(v, vOffset, x, xOffset, length);
        if (dot != 0.0)
        {
            AddScaled(-tau * dot, v, vOffset, x, xOffset, length);
        }
    }

    /// <summary>The Euclidean norm, without overflow or underflow of the squares.</summary>
    internal static double Norm(double[] x, int offset, int length)
    {
        double sum = Dot(x, offset, x, offset, length);
        if (sum > SafeSmall && sum < SafeLarge)
        {
            return Math.Sqrt(sum);
        }

        double largest = 0.0;
        for (int i = 0; i < length; i++)
        {
            largest = Math.Max(largest, Math.Abs(x[offset + i]));
        }

        if (largest == 0.0)
        {
            return 0.0;
        }

        sum = 0.0;
        for (int i = 0; i < length; i++)
        {
            double ratio = x[offset + i] / largest;
            sum += ratio * ratio;
        }

        return largest * Math.Sqrt(sum);
    }

    internal static double Hypot(double a, double b)
    {
        double large = Math.Max(Math.Abs(a), Math.Abs(b));
        double small = Math.Min(Math.Abs(a), Math.Abs(b));
        if (small == 0.0)
        {
            return large;
        }

        double ratio = small / large;
        return large * Math.Sqrt(1.0 + ratio * ratio);
    }

    internal static double Dot(double[] x, int xOffset, double[] y, int yOffset, int length)
    {
        int width = VectorD.Count;
        var sum = VectorD.Zero;
        var sum2 = VectorD.Zero;
        int i = 0;
        for (; i <= length - 2 * width; i += 2 * width)
        {
            sum = MultiplyAdd(new VectorD(x, xOffset + i), new VectorD(y, yOffset + i), sum);
            sum2 = MultiplyAdd(new VectorD(x, xOffset + i + width), new VectorD(y, yOffset + i + width), sum2);
        }

        double dot = System.Numerics.Vector.Dot(sum + sum2, VectorD.One);
        for (; i < length; i++)
        {
            dot += x[xOffset + i] * y[yOffset + i];
        }

        return dot;
    }

    /// <summary>The products of four neighbouring columns with y, written to four neighbouring entries.</summary>
    private static void DotFour(
        double[] a, int column, int lda, double[] y, int yOffset, int length, double[] result, int target)
    {
        int width = VectorD.Count;
        VectorD s0 = VectorD.Zero, s1 = VectorD.Zero, s2 = VectorD.Zero, s3 = VectorD.Zero;
        int c1 = column + lda, c2 = c1 + lda, c3 = c2 + lda;
        int i = 0;
        for (; i <= length - width; i += width)
        {
            var v = new VectorD(y, yOffset + i);
            s0 = MultiplyAdd(v, new VectorD(a, column + i), s0);
            s1 = MultiplyAdd(v, new VectorD(a, c1 + i), s1);
            s2 = MultiplyAdd(v, new VectorD(a, c2 + i), s2);
            s3 = MultiplyAdd(v, new VectorD(a, c3 + i), s3);
        }

        double d0 = System.Numerics.Vector.Dot(s0, VectorD.One), d1 = System.Numerics.Vector.Dot(s1, VectorD.One);
        double d2 = System.Numerics.Vector.Dot(s2, VectorD.One), d3 = System.Numerics.Vector.Dot(s3, VectorD.One);
        for (; i < length; i++)
        {
            double v = y[yOffset + i];
            d0 += v * a[column + i];
            d1 += v * a[c1 + i];
            d2 += v * a[c2 + i];
            d3 += v * a[c3 + i];
        }

        result[target] = d0;
        result[target + 1] = d1;
        result[target + 2] = d2;
        result[target + 3] = d3;
    }

    /// <summary>result = A^T y for a rows x columns matrix A.</summary>
    internal static void TransposeTimesVector(
        double[] a, int aOffset, int lda, int rows, int columns, double[] y, int yOffset, double[] result, int target)
    {
        const int chunk = 16;
        ForEach((columns + chunk - 1) / chunk, (long)chunk * rows, block =>
        {
            int j = block * chunk;
            int end = Math.Min(columns, j + chunk);
            for (; j <= end - 4; j += 4)
            {
                DotFour(a, aOffset + j * lda, lda, y, yOffset, rows, result, target + j);
            }

            for (; j < end; j++)
            {
                result[target + j] = Dot(a, aOffset + j * lda, y, yOffset, rows);
            }
        });
    }

    /// <summary>y becomes y + factor x.</summary>
    internal static void AddScaled(double factor, double[] x, int xOffset, double[] y, int yOffset, int length)
    {
        int width = VectorD.Count;
        var scale = new VectorD(factor);
        int i = 0;
        for (; i <= length - width; i += width)
        {
            MultiplyAdd(scale, new VectorD(x, xOffset + i), new VectorD(y, yOffset + i)).CopyTo(y, yOffset + i);
        }

        for (; i < length; i++)
        {
            y[yOffset + i] += factor * x[xOffset + i];
        }
    }

    /// <summary>y becomes y + factor x, and the result is x . z.</summary>
    internal static double AddScaledAndDot(
        double factor, double[] x, int xOffset, double[] y, int yOffset, double[] z, int zOffset, int length)
    {
        int width = VectorD.Count;
        var scale = new VectorD(factor);
        var sum = VectorD.Zero;
        int i = 0;
        for (; i <= length - width; i += width)
        {
            var column = new VectorD(x, xOffset + i);
            MultiplyAdd(scale, column, new VectorD(y, yOffset + i)).CopyTo(y, yOffset + i);
            sum = MultiplyAdd(column, new VectorD(z, zOffset + i), sum);
        }

        double dot = System.Numerics.Vector.Dot(sum, VectorD.One);
        for (; i < length; i++)
        {
            y[yOffset + i] += factor * x[xOffset + i];
            dot += x[xOffset + i] * z[zOffset + i];
        }

        return dot;
    }

    /// <summary>y becomes y + a x + b z.</summary>
    internal static void AddTwoScaled(
        double a, double[] x, int xOffset, double b, double[] z, int zOffset, double[] y, int yOffset, int length)
    {
        int width = VectorD.Count;
        var first = new VectorD(a);
        var second = new VectorD(b);
        int i = 0;
        for (; i <= length - width; i += width)
        {
            var partial = MultiplyAdd(first, new VectorD(x, xOffset + i), new VectorD(y, yOffset + i));
            MultiplyAdd(second, new VectorD(z, zOffset + i), partial).CopyTo(y, yOffset + i);
        }

        for (; i < length; i++)
        {
            y[yOffset + i] += a * x[xOffset + i] + b * z[zOffset + i];
        }
    }

    internal static double[] Filled(int length, double value)
    {
        var result = new double[length];
        for (int i = 0; i < length; i++)
        {
            result[i] = value;
        }

        return result;
    }
}
