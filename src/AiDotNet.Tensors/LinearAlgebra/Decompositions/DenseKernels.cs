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

    // Below this a vector may have denormal entries; 2^300 lifts the smallest double, 5e-324, to 1e-233.
    private const double NearlyDenormal = 1e-280;
    private const double DenormalScale = 2.037035976334486e90;

    // From here on the sum of two numbers can overflow.
    private const double NearlyInfinite = 1e300;

    /// <summary>Reflectors that are collected into one matrix product.</summary>
    internal const int ReflectorBlock = 32;

    // Entries of a group of columns that is updated together: it fits in the second-level cache.
    private const int TileEntries = 48_000;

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

        ForEachTile(m, n, 2L * m * k, m, (first, columns, scratch) => SubtractTile(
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
    private static void ForEachTile(
        int rows, int columns, long workPerColumn, int scratchPerColumn, Action<int, int, double[]> body)
    {
        int width = Math.Min(columns, Math.Max(32, Math.Min(192, TileEntries / Math.Max(1, rows) / 8 * 8)));
        ForEach((columns + width - 1) / width, workPerColumn * width, tile =>
        {
            int first = tile * width;
            double[] scratch = ArrayPool<double>.Shared.Rent(scratchPerColumn * width);
            try
            {
                body(first, Math.Min(width, columns - first), scratch);
            }
            finally
            {
                ArrayPool<double>.Shared.Return(scratch);
            }
        });
    }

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

        ForEachTile(m, columns, 4L * m * count, m + 2 * b, (column, width, scratch) =>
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
        ForEachTile(rows, columns, 4L * rows * size, rows + 2 * size, (offset, width, scratch) =>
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
        x[offset] = alpha;
        bool nearlyInfinite = norm > NearlyInfinite && AreFinite(x, offset, length);
        if (norm < NearlyDenormal || nearlyInfinite)
        {
            // Denormal numbers have few digits and the largest ones overflow, so the vector is formed from a scaled copy.
            double scale = nearlyInfinite ? 1.0 / DenormalScale : DenormalScale;
            for (int i = 0; i < length; i++)
            {
                x[offset + i] *= scale;
            }

            var (scaledBeta, factor) = MakeReflector(x, offset, length);
            return (scaledBeta / scale, factor);
        }

        x[offset] = 1.0;

        double beta = alpha >= 0.0 ? -norm : norm;
        double head = alpha - beta;
        for (int i = 1; i < length; i++)
        {
            x[offset + i] /= head;
        }

        return (beta, (beta - alpha) / beta);
    }

    private static bool AreFinite(double[] x, int offset, int length)
    {
        for (int i = 0; i < length; i++)
        {
            if (double.IsNaN(x[offset + i]) || double.IsInfinity(x[offset + i]))
            {
                return false;
            }
        }

        return true;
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
        if (length >= width)
        {
            ref double xStart = ref x.AsSpan(xOffset, length)[0];
            ref double yStart = ref y.AsSpan(yOffset, length)[0];
            for (; i <= length - 2 * width; i += 2 * width)
            {
                sum = MultiplyAdd(Load(ref xStart, i), Load(ref yStart, i), sum);
                sum2 = MultiplyAdd(Load(ref xStart, i + width), Load(ref yStart, i + width), sum2);
            }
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
        if (length >= width)
        {
            ref double yStart = ref y.AsSpan(yOffset, length)[0];
            ref double start0 = ref a.AsSpan(column, length)[0];
            ref double start1 = ref a.AsSpan(c1, length)[0];
            ref double start2 = ref a.AsSpan(c2, length)[0];
            ref double start3 = ref a.AsSpan(c3, length)[0];
            for (; i <= length - width; i += width)
            {
                var v = Load(ref yStart, i);
                s0 = MultiplyAdd(v, Load(ref start0, i), s0);
                s1 = MultiplyAdd(v, Load(ref start1, i), s1);
                s2 = MultiplyAdd(v, Load(ref start2, i), s2);
                s3 = MultiplyAdd(v, Load(ref start3, i), s3);
            }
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

    /// <summary>result = A y for a symmetric matrix A of which only the lower triangle is read.</summary>
    /// <remarks>
    /// Every entry is used for its own row and for the mirrored one, so half as much memory is read as by a
    /// plain product. The columns are split at fixed places, so the sum does not depend on the threads.
    /// </remarks>
    internal static void SymmetricTimesVector(
        double[] a, int aOffset, int lda, int n, double[] y, int yOffset, double[] result, int target, double[] partial)
    {
        Array.Clear(result, target, n);
        if ((long)n * n / 2 < ParallelWork)
        {
            SymmetricColumns(a, aOffset, lda, n, 0, n, y, yOffset, result, target);
            return;
        }

        // Equal areas of the triangle.
        const int parts = SymmetricParts;
        int Start(int part) => part == parts ? n : (int)(n * (1.0 - Math.Sqrt(1.0 - (double)part / parts))) / 4 * 4;
        ForEach(parts, (long)n * n / 2 / parts, part =>
        {
            Array.Clear(partial, part * n, n);
            SymmetricColumns(a, aOffset, lda, n, Start(part), Start(part + 1), y, yOffset, partial, part * n);
        });
        for (int part = 0; part < parts; part++)
        {
            AddScaled(1.0, partial, part * n, result, target, n);
        }
    }

    /// <summary>Partial sums of <see cref="SymmetricTimesVector"/>.</summary>
    internal const int SymmetricParts = 8;

    private static void SymmetricColumns(
        double[] a, int aOffset, int lda, int n, int from, int to, double[] y, int yOffset, double[] result, int target)
    {
        int j = from;
        for (; j <= to - 4; j += 4)
        {
            // The 4 x 4 block on the diagonal, then the four columns below it together.
            for (int q = 0; q < 4; q++)
            {
                int column = aOffset + (j + q) * lda;
                result[target + j + q] += a[column + j + q] * y[yOffset + j + q];
                for (int p = q + 1; p < 4; p++)
                {
                    double entry = a[column + j + p];
                    result[target + j + p] += entry * y[yOffset + j + q];
                    result[target + j + q] += entry * y[yOffset + j + p];
                }
            }

            FourColumns(a, aOffset + j * lda + j + 4, lda, n - j - 4, y, yOffset + j, result, target + j);
        }

        for (; j < to; j++)
        {
            int diagonal = aOffset + j * lda + j;
            result[target + j] += a[diagonal] * y[yOffset + j] + AddScaledAndDot(
                y[yOffset + j], a, diagonal + 1, result, target + j + 1, y, yOffset + j + 1, n - j - 1);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static VectorD Load(ref double start, int index)
        => Unsafe.ReadUnaligned<VectorD>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref start, index)));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store(ref double start, int index, VectorD value)
        => Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref start, index)), value);

    private static void FourColumns(
        double[] a, int c0, int lda, int length, double[] y, int yOffset, double[] result, int target)
    {
        int width = VectorD.Count;
        int c1 = c0 + lda, c2 = c1 + lda, c3 = c2 + lda;
        double y0 = y[yOffset], y1 = y[yOffset + 1], y2 = y[yOffset + 2], y3 = y[yOffset + 3];
        VectorD v0 = new(y0), v1 = new(y1), v2 = new(y2), v3 = new(y3);
        VectorD s0 = VectorD.Zero, s1 = VectorD.Zero, s2 = VectorD.Zero, s3 = VectorD.Zero;
        int i = 0;
        if (length >= width)
        {
            // The spans check the ranges once; the loop then runs without a check per load.
            ref double p0 = ref a.AsSpan(c0, length)[0];
            ref double p1 = ref a.AsSpan(c1, length)[0];
            ref double p2 = ref a.AsSpan(c2, length)[0];
            ref double p3 = ref a.AsSpan(c3, length)[0];
            ref double x0 = ref y.AsSpan(yOffset + 4, length)[0];
            ref double r0 = ref result.AsSpan(target + 4, length)[0];
            for (; i <= length - width; i += width)
            {
                VectorD a0 = Load(ref p0, i), a1 = Load(ref p1, i), a2 = Load(ref p2, i), a3 = Load(ref p3, i);
                VectorD x = Load(ref x0, i);
                VectorD sum = MultiplyAdd(v3, a3, MultiplyAdd(v2, a2, MultiplyAdd(v1, a1, MultiplyAdd(v0, a0, Load(ref r0, i)))));
                Store(ref r0, i, sum);
                s0 = MultiplyAdd(a0, x, s0);
                s1 = MultiplyAdd(a1, x, s1);
                s2 = MultiplyAdd(a2, x, s2);
                s3 = MultiplyAdd(a3, x, s3);
            }
        }

        double d0 = System.Numerics.Vector.Dot(s0, VectorD.One), d1 = System.Numerics.Vector.Dot(s1, VectorD.One);
        double d2 = System.Numerics.Vector.Dot(s2, VectorD.One), d3 = System.Numerics.Vector.Dot(s3, VectorD.One);
        for (; i < length; i++)
        {
            double a0 = a[c0 + i], a1 = a[c1 + i], a2 = a[c2 + i], a3 = a[c3 + i];
            double x = y[yOffset + 4 + i];
            result[target + 4 + i] += y0 * a0 + y1 * a1 + y2 * a2 + y3 * a3;
            d0 += a0 * x;
            d1 += a1 * x;
            d2 += a2 * x;
            d3 += a3 * x;
        }

        result[target] += d0;
        result[target + 1] += d1;
        result[target + 2] += d2;
        result[target + 3] += d3;
    }

    /// <summary>The lower triangle of C becomes that of C - A B^T for a symmetric result.</summary>
    internal static void SubtractSymmetricProduct(
        int n, int k, double[] a, int lda, double[] b, int ldb, double[] c, int cOffset, int ldc)
        => ForEachTile(n, n, (long)n * k, n, (first, columns, scratch) => SubtractTile(
            n - first, columns, k, a, first, lda, b, first, ldb, true, c, cOffset + first * ldc + first, ldc, scratch));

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

    /// <summary>result = A y for a rows x columns matrix A.</summary>
    internal static void MatrixTimesVector(
        double[] a, int aOffset, int lda, int rows, int columns, double[] y, int yOffset, double[] result, int target)
    {
        // A slice of rows stays in the first-level cache; the sums do not depend on how the slices are shared out.
        const int slice = 512;
        ForEach((rows + slice - 1) / slice, (long)slice * columns, part =>
        {
            int from = part * slice;
            int length = Math.Min(slice, rows - from);
            Array.Clear(result, target + from, length);
            int j = 0;
            for (; j <= columns - 4; j += 4)
            {
                AddFourScaled(a, aOffset + j * lda + from, lda, y, yOffset + j, result, target + from, length);
            }

            for (; j < columns; j++)
            {
                AddScaled(y[yOffset + j], a, aOffset + j * lda + from, result, target + from, length);
            }
        });
    }

    /// <summary>result becomes result plus four neighbouring columns of A times four entries of y.</summary>
    private static void AddFourScaled(
        double[] a, int column, int lda, double[] y, int yOffset, double[] result, int target, int length)
    {
        int width = VectorD.Count;
        double y0 = y[yOffset], y1 = y[yOffset + 1], y2 = y[yOffset + 2], y3 = y[yOffset + 3];
        int c1 = column + lda, c2 = c1 + lda, c3 = c2 + lda;
        int i = 0;
        if (length >= width)
        {
            VectorD v0 = new(y0), v1 = new(y1), v2 = new(y2), v3 = new(y3);
            ref double p0 = ref a.AsSpan(column, length)[0];
            ref double p1 = ref a.AsSpan(c1, length)[0];
            ref double p2 = ref a.AsSpan(c2, length)[0];
            ref double p3 = ref a.AsSpan(c3, length)[0];
            ref double r = ref result.AsSpan(target, length)[0];
            for (; i <= length - width; i += width)
            {
                Store(ref r, i, MultiplyAdd(v3, Load(ref p3, i), MultiplyAdd(
                    v2, Load(ref p2, i), MultiplyAdd(v1, Load(ref p1, i), MultiplyAdd(v0, Load(ref p0, i), Load(ref r, i))))));
            }
        }

        for (; i < length; i++)
        {
            result[target + i] += y0 * a[column + i] + y1 * a[c1 + i] + y2 * a[c2 + i] + y3 * a[c3 + i];
        }
    }

    /// <summary>y becomes y + factor x.</summary>
    internal static void AddScaled(double factor, double[] x, int xOffset, double[] y, int yOffset, int length)
    {
        int width = VectorD.Count;
        var scale = new VectorD(factor);
        int i = 0;
        if (length >= width)
        {
            ref double xStart = ref x.AsSpan(xOffset, length)[0];
            ref double yStart = ref y.AsSpan(yOffset, length)[0];
            for (; i <= length - width; i += width)
            {
                Store(ref yStart, i, MultiplyAdd(scale, Load(ref xStart, i), Load(ref yStart, i)));
            }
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
        if (length >= width)
        {
            ref double xStart = ref x.AsSpan(xOffset, length)[0];
            ref double yStart = ref y.AsSpan(yOffset, length)[0];
            ref double zStart = ref z.AsSpan(zOffset, length)[0];
            for (; i <= length - width; i += width)
            {
                var column = Load(ref xStart, i);
                Store(ref yStart, i, MultiplyAdd(scale, column, Load(ref yStart, i)));
                sum = MultiplyAdd(column, Load(ref zStart, i), sum);
            }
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
        if (length >= width)
        {
            ref double xStart = ref x.AsSpan(xOffset, length)[0];
            ref double zStart = ref z.AsSpan(zOffset, length)[0];
            ref double yStart = ref y.AsSpan(yOffset, length)[0];
            for (; i <= length - width; i += width)
            {
                var partial = MultiplyAdd(first, Load(ref xStart, i), Load(ref yStart, i));
                Store(ref yStart, i, MultiplyAdd(second, Load(ref zStart, i), partial));
            }
        }

        for (; i < length; i++)
        {
            y[yOffset + i] += a * x[xOffset + i] + b * z[zOffset + i];
        }
    }

    /// <summary>Columns x and y become c x + s y and c y - s x.</summary>
    internal static void Rotate(double[] q, int x, int y, double c, double s, int length)
    {
        int width = VectorD.Count;
        int i = 0;
        if (length >= width)
        {
            VectorD cosine = new(c), sine = new(s), minus = new(-s);
            ref double first = ref q.AsSpan(x, length)[0];
            ref double second = ref q.AsSpan(y, length)[0];
            for (; i <= length - width; i += width)
            {
                VectorD p = Load(ref first, i), r = Load(ref second, i);
                Store(ref first, i, MultiplyAdd(cosine, p, sine * r));
                Store(ref second, i, MultiplyAdd(cosine, r, minus * p));
            }
        }

        for (; i < length; i++)
        {
            double p = q[x + i];
            double r = q[y + i];
            q[x + i] = c * p + s * r;
            q[y + i] = c * r - s * p;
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
