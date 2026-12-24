using System;
using static AiDotNet.Tensors.LinearAlgebra.Decompositions.DenseKernels;

namespace AiDotNet.Tensors.LinearAlgebra.Decompositions;

/// <summary>
/// Singular values, and optionally vectors, of an upper bidiagonal matrix by implicitly shifted QR sweeps
/// (Golub and Van Loan, Matrix Computations, 8.6.2).
/// </summary>
internal static class BidiagonalQr
{
    // Below Epsilon times the largest entry, which callers scale to about 1: absorbs denormal leftovers.
    private const double Negligible = 1e-290;

    // LAPACK allows 6 n sweeps per value; about two are typical.
    private const int MaxSweepsPerValue = 75;

    /// <summary>
    /// Replaces d[start..start+size-1] by the singular values, which are not sorted, and overwrites e.
    /// </summary>
    /// <param name="d">The diagonal.</param>
    /// <param name="e">The superdiagonal; e[k] is in row k, column k + 1.</param>
    /// <param name="start">The first row and column.</param>
    /// <param name="size">The number of rows.</param>
    /// <param name="extraColumn">True when there is one column more than rows.</param>
    /// <param name="u">Gets the left vectors by column in its block at (start, start); null for values only.</param>
    /// <param name="v">Gets the right vectors, with the vector mapped to zero last when there is an extra column.</param>
    /// <param name="stride">The leading dimension of u and v.</param>
    /// <exception cref="ArithmeticException">Thrown when the sweeps do not converge.</exception>
    internal static void Solve(
        double[] d, double[] e, int start, int size, bool extraColumn, double[]? u, double[]? v, int stride)
    {
        int columns = extraColumn ? size + 1 : size;
        int end = start + size - 1;
        if (u is not null)
        {
            for (int i = start; i <= end; i++)
            {
                u[i * stride + i] = 1.0;
            }
        }

        if (v is not null)
        {
            for (int i = start; i < start + columns; i++)
            {
                v[i * stride + i] = 1.0;
            }
        }

        // x and y become c x + s y and c y - s x.
        void Left(int x, int y, double c, double s)
        {
            if (u is not null)
            {
                Rotate(u, x * stride + start, y * stride + start, c, s, size);
            }
        }

        void Right(int x, int y, double c, double s)
        {
            if (v is not null)
            {
                Rotate(v, x * stride + start, y * stride + start, c, s, columns);
            }
        }

        if (extraColumn)
        {
            // Rotate the last column into the others, from the bottom up.
            double bulge = e[end];
            for (int k = end; k >= start && bulge != 0.0; k--)
            {
                double r = Hypot(d[k], bulge);
                double c = d[k] / r;
                double s = bulge / r;
                d[k] = r;
                Right(k, end + 1, c, s);
                if (k > start)
                {
                    bulge = -s * e[k - 1];
                    e[k - 1] *= c;
                }
            }
        }

        double largest = 0.0;
        for (int i = start; i <= end; i++)
        {
            largest = Math.Max(largest, Math.Max(Math.Abs(d[i]), i < end ? Math.Abs(e[i]) : 0.0));
        }

        for (int last = end; last >= start; last--)
        {
            for (int sweep = 0; ; sweep++)
            {
                // The matrix splits at a negligible e; a negligible d is made to split it.
                int first = last;
                bool restart = false;
                while (first > start)
                {
                    if (Math.Abs(e[first - 1]) <= Negligible + Epsilon * (Math.Abs(d[first - 1]) + Math.Abs(d[first])))
                    {
                        e[first - 1] = 0.0;
                        break;
                    }

                    if (Math.Abs(d[first - 1]) <= Epsilon * largest)
                    {
                        // Row first - 1 is a multiple of its neighbour's column: rotate its e away through the rows below.
                        double f = e[first - 1];
                        d[first - 1] = 0.0;
                        e[first - 1] = 0.0;
                        for (int k = first; k <= last && f != 0.0; k++)
                        {
                            double r = Hypot(d[k], f);
                            double c = d[k] / r;
                            double s = f / r;
                            d[k] = r;
                            Left(k, first - 1, c, s);
                            if (k < last)
                            {
                                f = -s * e[k];
                                e[k] *= c;
                            }
                        }

                        restart = true;
                        break;
                    }

                    first--;
                }

                if (restart)
                {
                    continue;
                }

                if (first == last)
                {
                    break;
                }

                if (sweep >= MaxSweepsPerValue)
                {
                    throw new ArithmeticException(
                        $"SVD: singular value {last - start} of {size} did not converge in {MaxSweepsPerValue} sweeps (LAPACK info > 0).");
                }

                if (Math.Abs(d[last]) <= Epsilon * largest)
                {
                    // The last column depends on the others: rotate its e away through the columns before.
                    double f = e[last - 1];
                    d[last] = 0.0;
                    e[last - 1] = 0.0;
                    for (int k = last - 1; k >= first && f != 0.0; k--)
                    {
                        double r = Hypot(d[k], f);
                        double c = d[k] / r;
                        double s = f / r;
                        d[k] = r;
                        Right(k, last, c, s);
                        if (k > first)
                        {
                            f = -s * e[k - 1];
                            e[k - 1] *= c;
                        }
                    }

                    continue;
                }

                Sweep(d, e, first, last, Left, Right);
            }
        }

        for (int k = start; k <= end; k++)
        {
            if (d[k] < 0.0)
            {
                d[k] = -d[k];
                for (int i = 0; v is not null && i < columns; i++)
                {
                    v[k * stride + start + i] = -v[k * stride + start + i];
                }
            }
        }
    }

    private static void Sweep(
        double[] d, double[] e, int first, int last, Action<int, int, double, double> left, Action<int, int, double, double> right)
    {
        // The shift is the eigenvalue of the last 2 x 2 block of B^T B nearest to its last entry; entries are
        // taken relative to the largest, so the squares are safe.
        double scale = Math.Max(Math.Abs(d[last]), Math.Max(Math.Abs(d[last - 1]), Math.Abs(e[last - 1])));
        scale = Math.Max(scale, Math.Max(Math.Abs(d[first]), Math.Abs(e[first])));
        double dl = d[last] / scale;
        double dp = d[last - 1] / scale;
        double ep = e[last - 1] / scale;
        double eq = last - 1 > first ? e[last - 2] / scale : 0.0;
        if (Math.Abs(eq) > 1e100)
        {
            eq = 0.0;
        }

        double corner = dl * dl + ep * ep;
        double coupling = dp * ep;
        double half = 0.5 * (dp * dp + eq * eq - corner);
        double shift = corner;
        if (coupling != 0.0)
        {
            double root = Hypot(half, coupling);
            shift = corner - coupling * coupling / (half >= 0.0 ? half + root : half - root);
        }

        double top = d[first] / scale;
        double y = top * top - shift;
        double z = top * (e[first] / scale);
        for (int k = first; k < last; k++)
        {
            // Rotate columns k and k + 1, then rows k and k + 1 to push the bulge down.
            double r = Hypot(y, z);
            double c = r == 0.0 ? 1.0 : y / r;
            double s = r == 0.0 ? 0.0 : z / r;
            if (k > first)
            {
                e[k - 1] = r;
            }

            y = c * d[k] + s * e[k];
            e[k] = c * e[k] - s * d[k];
            z = s * d[k + 1];
            d[k + 1] *= c;
            right(k, k + 1, c, s);

            r = Hypot(y, z);
            c = r == 0.0 ? 1.0 : y / r;
            s = r == 0.0 ? 0.0 : z / r;
            d[k] = r;
            y = c * e[k] + s * d[k + 1];
            d[k + 1] = c * d[k + 1] - s * e[k];
            left(k, k + 1, c, s);
            if (k < last - 1)
            {
                z = s * e[k + 1];
                e[k + 1] *= c;
            }
        }

        e[last - 1] = y;
    }
}
