using System;
using System.Linq;
using System.Numerics;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;
using static AiDotNet.Tensors.LinearAlgebra.Decompositions.DenseKernels;

namespace AiDotNet.Tensors.LinearAlgebra;

// Gradients of the LU family, the products of reflectors, the general eigenproblem and the truncated SVD.
internal static partial class LinalgBackward
{
    /// <summary>Gradient of L or U; saved state: P with P A = L U, and the other factor.</summary>
    internal static BackwardFunction<T> LuBackward<T>(bool lower) where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            var size = new LuSize(inputs[0].Shape[inputs[0].Rank - 2], inputs[0].Shape[inputs[0].Rank - 1]);
            int m = size.M, n = size.N, k = size.K;
            double[] permutation = ToDoubles((Tensor<T>)savedState[0]), own = ToDoubles(output), other = ToDoubles((Tensor<T>)savedState[1]);
            double[] l = lower ? own : other, u = lower ? other : own, incoming = ToDoubles(gradOutput);
            Accumulate(grads, inputs[0], ForEachMatrix(inputs[0], (b, target) =>
            {
                double[] packed = new double[m * n], g = new double[m * n];
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                    {
                        packed[i * n + j] = i > j ? l[(b * m + i) * k + j] : u[(b * k + i) * n + j];
                        if (i > j == lower) g[i * n + j] = lower ? incoming[(b * m + i) * k + j] : incoming[(b * k + i) * n + j];
                    }

                var order = new int[m];
                for (int i = 0; i < m; i++) order[i] = Array.FindIndex(permutation, (b * m + i) * m, m, v => v != 0.0) - (b * m + i) * m;
                LuGradient(packed, order, g, size, b, target);
            }));
        };

    /// <summary>Gradient of the packed factors; saved state: the row exchanges.</summary>
    internal static BackwardFunction<T> LuFactorBackward<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            var size = new LuSize(inputs[0].Shape[inputs[0].Rank - 2], inputs[0].Shape[inputs[0].Rank - 1]);
            int length = size.M * size.N;
            double[] packed = ToDoubles(output), incoming = ToDoubles(gradOutput);
            int[] pivots = ReadOnlyKernelArray.Of(((Tensor<int>)savedState[0]).ReadFlattened());
            Accumulate(grads, inputs[0], ForEachMatrix(inputs[0], (b, target) => LuGradient(
                packed.AsSpan(b * length, length).ToArray(), RowOrder(pivots, b, size.M, size.K),
                incoming.AsSpan(b * length, length).ToArray(), size, b, target)));
        };

    /// <summary>Gradient of L or U taken out of the packed factors: the entries go back to their places.</summary>
    internal static BackwardFunction<T> LuPartBackward<T>(bool lower) where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            int m = inputs[0].Shape[inputs[0].Rank - 2], n = inputs[0].Shape[inputs[0].Rank - 1], k = Math.Min(m, n);
            double[] incoming = ToDoubles(gradOutput);
            Accumulate(grads, inputs[0], ForEachMatrix(inputs[0], (b, target) =>
            {
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                        if (i > j == lower) target[i * n + j] = incoming[lower ? (b * m + i) * k + j : (b * k + i) * n + j];
            }));
        };

    /// <summary>
    /// Gradient of X with Pᵀ L U X = B: with Z = U⁻ᵀ G and Y = L⁻ᵀ Z, gradB = Pᵀ Y, gradU = -Z Xᵀ and gradL = -Y (U X)ᵀ.
    /// </summary>
    internal static BackwardFunction<T> LuSolveBackward<T>(Tensor<int> pivots) where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            int n = inputs[0].Shape[inputs[0].Rank - 1], columns = inputs[1].Rank < inputs[0].Rank ? 1 : inputs[1].Shape[inputs[1].Rank - 1];
            int length = n * columns;
            double[] lu = ToDoubles(inputs[0]), x = ToDoubles(output), incoming = ToDoubles(gradOutput), gradB = new double[incoming.Length];
            int[] exchanges = ReadOnlyKernelArray.Of(pivots.ReadFlattened());
            Accumulate(grads, inputs[0], ForEachMatrix(inputs[0], (b, target) =>
            {
                var packed = lu.AsSpan(b * n * n, n * n).ToArray();
                double[] z = incoming.AsSpan(b * length, length).ToArray(), ux = new double[length];
                var solution = x.AsSpan(b * length, length);
                Triangular(packed, n, n, true, true, z, columns);
                double[] y = (double[])z.Clone();
                Triangular(packed, n, n, false, true, y, columns);
                int[] order = RowOrder(exchanges, b, n, n);
                for (int i = 0; i < n; i++) Array.Copy(y, i * columns, gradB, b * length + order[i] * columns, columns);

                double[] upper = (double[])packed.Clone(), forL = new double[n * n], forU = new double[n * n];
                for (int i = 0; i < n; i++) Array.Clear(upper, i * n, i);
                Product(upper, n, false, solution, columns, false, ux, n, columns, n);
                Product(z, columns, false, solution, columns, true, forU, n, n, columns);
                Product(y, columns, false, ux, columns, true, forL, n, n, columns);
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < n; j++) target[i * n + j] = i > j ? -forL[i * n + j] : -forU[i * n + j];
            }));
            Accumulate(grads, inputs[1], ToTensor<T>(gradB, inputs[1]._shape));
        };

    /// <summary>Gradient for the right side: the matrix is symmetric, so it is solved for once more. The factors have none.</summary>
    internal static BackwardFunction<T> LdlSolveBackward<T>(Tensor<int> pivots, bool upper, GradientTape<T>? tape)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            if (DependsOnTrainedTensor(new[] { inputs[0] }, tape))
                throw new NotSupportedException(
                    "Linalg.LdlSolve has no gradient for the factors, only for the right side, as in PyTorch. Use Linalg.Solve to train the " +
                    "matrix, or compute its factors inside a NoGradScope.");
            Accumulate(grads, inputs[1], LdlDecomposition.Solve(inputs[0], pivots, gradOutput, upper));
        };

    /// <summary>Gradient of the first columns of a product of reflectors for their vectors and factors.</summary>
    internal static BackwardFunction<T> HouseholderProductBackward<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            int m = output.Shape[output.Rank - 2], n = output.Shape[output.Rank - 1], k = inputs[1].Shape[inputs[1].Rank - 1];
            double[] a = ToDoubles(inputs[0]), tau = ToDoubles(inputs[1]), q = ToDoubles(output), incoming = ToDoubles(gradOutput);
            var gradTau = new double[tau.Length];
            Accumulate(grads, inputs[0], ForEachMatrix(inputs[0], (b, target) =>
            {
                int start = b * m * n;
                var (vectors, factors) = new Reflectors(a.AsSpan(start, m * n), m, n, tau.AsSpan(b * k, k)).Backward(
                    Reflectors.Identity(m, n), q.AsSpan(start, m * n).ToArray(), incoming.AsSpan(start, m * n).ToArray(), n, false, n);
                Array.Copy(vectors, target, target.Length);
                Array.Copy(factors, 0, gradTau, b * k, k);
            }));
            Accumulate(grads, inputs[1], ToTensor<T>(gradTau, inputs[1]._shape));
        };

    /// <summary>Gradient of a product with Q or Qᵀ for the vectors, the factors and the other matrix.</summary>
    internal static BackwardFunction<T> OrmqrBackward<T>(bool left, bool transpose) where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            int m = inputs[0].Shape[inputs[0].Rank - 2], n = inputs[0].Shape[inputs[0].Rank - 1], k = inputs[1].Shape[inputs[1].Rank - 1];
            int rows = output.Shape[output.Rank - 2], columns = output.Shape[output.Rank - 1], length = rows * columns;
            double[] a = ToDoubles(inputs[0]), tau = ToDoubles(inputs[1]), other = ToDoubles(inputs[2]);
            double[] result = ToDoubles(output), incoming = ToDoubles(gradOutput), gradTau = new double[tau.Length], gradOther = new double[other.Length];
            Accumulate(grads, inputs[0], ForEachMatrix(inputs[0], (b, target) =>
            {
                // C Q is the transposed Qᵀ Cᵀ.
                double[] Block(double[] x) => left
                    ? x.AsSpan(b * length, length).ToArray()
                    : Reflectors.Transpose(x.AsSpan(b * length, length), rows, columns);
                double[] g = Block(incoming);
                var (vectors, factors) = new Reflectors(a.AsSpan(b * m * n, m * n), m, n, tau.AsSpan(b * k, k)).Backward(
                    Block(other), Block(result), g, left ? columns : rows, transpose == left, n);
                Array.Copy(vectors, target, target.Length);
                Array.Copy(factors, 0, gradTau, b * k, k);
                Array.Copy(left ? g : Reflectors.Transpose(g, columns, rows), 0, gradOther, b * length, length);
            }));
            Accumulate(grads, inputs[1], ToTensor<T>(gradTau, inputs[1]._shape));
            Accumulate(grads, inputs[2], ToTensor<T>(gradOther, inputs[2]._shape));
        };

    /// <summary>
    /// Gradient of the first singular values (part 1) or vectors (parts 0 and 2), from the whole decomposition: the vectors
    /// that were cut off matter too.
    /// </summary>
    internal static BackwardFunction<T> SvdLowRankBackward<T>(int part) where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            var (u, s, vh) = SvdWrapper.Full(inputs[0], false);
            var whole = part == 0 ? u : part == 1 ? s : vh;
            int[] shape = whole._shape;
            // The vectors are the columns of U and the rows of Vh; each computed one may have the other sign.
            int axis = part == 2 ? shape.Length - 2 : shape.Length - 1, kept = output.Shape[axis], count = shape[axis], step = Step(shape, axis);
            double[] full = ToDoubles(whole), cut = ToDoubles(output), incoming = ToDoubles(gradOutput), padded = new double[full.Length];
            int rows = axis == 0 || part != 0 ? 1 : shape[axis - 1], blocks = full.Length / (count * step * rows);
            for (int b = 0; b < blocks; b++)
                for (int v = 0; v < kept; v++)
                {
                    double along = 0.0;
                    for (int pass = 0; pass < 2; pass++)
                        for (int r = 0; r < rows; r++)
                            for (int i = 0; i < step; i++)
                            {
                                int from = ((b * rows + r) * kept + v) * step + i, to = ((b * rows + r) * count + v) * step + i;
                                if (pass == 0) along += full[to] * cut[from];
                                else padded[to] = along < 0.0 ? -incoming[from] : incoming[from];
                            }
                }

            var gradient = ToTensor<T>(padded, shape);
            var (backward, saved) = part switch
            {
                0 => (SvdLeftBackward<T>(kept), new object[] { s, vh }),
                1 => (SvdValuesBackward<T>(), new object[] { u, vh }),
                _ => (SvdRightBackward<T>(kept), new object[] { u, s }),
            };
            backward(gradient, inputs, whole, saved, engine, grads);
        };

    /// <summary>
    /// Gradient of the eigenvalues or the eigenvectors of A = V diag(λ) V⁻¹ (Boeddeker et al. 2017), with the vectors kept at
    /// unit length: gradA = V⁻ᴴ X Vᴴ, where X has the gradient of λ on its diagonal and
    /// (Vᴴ gradV - VᴴV Re diag(Vᴴ gradV))ᵢⱼ / conj(λⱼ - λᵢ) beside it. Saved state: the other of the two results, or nothing.
    /// </summary>
    internal static BackwardFunction<T> EigBackward<T>(bool ofVectors) where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            int n = inputs[0].Shape[inputs[0].Rank - 1];
            var other = savedState.Length > 0 ? (Tensor<T>)savedState[0] : EigDecomposition.Compute(inputs[0]).EigenvectorsReIm;
            Complex[] vectors = ToComplex(ofVectors ? output : other), incoming = ToComplex(gradOutput);
            Complex[]? values = ofVectors ? ToComplex(other) : null;
            Accumulate(grads, inputs[0], ForEachMatrix(inputs[0], (b, target) =>
            {
                Complex[] v = vectors.AsSpan(b * n * n, n * n).ToArray(), x = new Complex[n * n];
                if (values is null)
                    for (int i = 0; i < n; i++) x[i * n + i] = incoming[b * n + i];
                else
                    VectorPart<T>(v, values.AsSpan(b * n, n).ToArray(), incoming.AsSpan(b * n * n, n * n).ToArray(), n, b, x);

                // X := V⁻ᴴ X.
                var adjoint = new Complex[n * n];
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < n; j++) adjoint[i * n + j] = Complex.Conjugate(v[j * n + i]);
                if (!SolveComplex(adjoint, x, n, EqualWithin * n * Rounding<T>()))
                    throw new InvalidOperationException(
                        $"The gradient of Linalg.Eig does not exist for matrix {b} of the batch: its eigenvectors are linearly dependent up " +
                        "to rounding, so the matrix cannot be diagonalized and its eigenvalues change infinitely fast.");
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < n; j++)
                    {
                        double sum = 0.0;
                        for (int k = 0; k < n; k++) sum += (x[i * n + k] * Complex.Conjugate(v[j * n + k])).Real;
                        target[i * n + j] = sum;
                    }
            }));
        };

    private static void VectorPart<T>(Complex[] v, Complex[] values, Complex[] g, int n, int block, Complex[] x)
    {
        double largest = values.Max(Complex.Abs), tolerance = EqualWithin * Rounding<T>() * largest;
        for (int j = 0; j < n; j++)
        {
            // The vector of a real eigenvalue stays real.
            if (values[j].Imaginary == 0.0)
                for (int i = 0; i < n; i++) g[i * n + j] = g[i * n + j].Real;
            for (int i = 0; i < j; i++)
                if (Complex.Abs(values[i] - values[j]) <= tolerance)
                    throw new InvalidOperationException(
                        $"The gradient of the vectors of Linalg.Eig does not exist for matrix {block} of the batch: its eigenvalues {i} and {j} " +
                        "are equal up to rounding, so their vectors are not determined. Train on the eigenvalues only.");
        }

        Complex[] along = AdjointProduct(v, g, n), overlap = AdjointProduct(v, v, n);
        for (int j = 0; j < n; j++)
        {
            Complex own = along[j * n + j];
            double size = 0.0;
            for (int i = 0; i < n; i++) size += Complex.Abs(v[i * n + j]) * Complex.Abs(g[i * n + j]);
            if (Math.Abs(own.Imaginary) > Math.Max(1e-10, 100.0 * Rounding<T>()) * size)
                throw new InvalidOperationException(
                    $"The gradient of the vectors of Linalg.Eig does not exist for matrix {block} of the batch: the loss depends on the phase of " +
                    $"vector {j}, and an eigenvector times any number of size 1 is an eigenvector as well. Use a loss that does not change " +
                    "then, for example one of the absolute values.");
            for (int i = 0; i < n; i++)
                if (i != j) x[i * n + j] = (along[i * n + j] - overlap[i * n + j] * own.Real) / Complex.Conjugate(values[j] - values[i]);
        }
    }

    private static Complex[] AdjointProduct(Complex[] a, Complex[] b, int n)
    {
        var result = new Complex[n * n];
        for (int k = 0; k < n; k++)
            for (int i = 0; i < n; i++)
            {
                Complex factor = Complex.Conjugate(a[k * n + i]);
                for (int j = 0; j < n; j++) result[i * n + j] += factor * b[k * n + j];
            }

        return result;
    }

    // B becomes A⁻¹ B; false when a pivot is not larger than the tolerance times the largest one.
    private static bool SolveComplex(Complex[] a, Complex[] b, int n, double tolerance)
    {
        double largest = 0.0;
        for (int k = 0; k < n; k++)
        {
            int pivot = k;
            for (int i = k + 1; i < n; i++)
                if (Complex.Abs(a[i * n + k]) > Complex.Abs(a[pivot * n + k])) pivot = i;
            double size = Complex.Abs(a[pivot * n + k]);
            largest = Math.Max(largest, size);
            if (!(size > tolerance * largest)) return false;
            for (int j = 0; j < n && pivot != k; j++)
            {
                (a[k * n + j], a[pivot * n + j]) = (a[pivot * n + j], a[k * n + j]);
                (b[k * n + j], b[pivot * n + j]) = (b[pivot * n + j], b[k * n + j]);
            }

            for (int i = 0; i < n; i++)
            {
                // Above the diagonal as well, so that only the diagonal is left.
                if (i == k) continue;
                Complex factor = a[i * n + k] / a[k * n + k];
                if (factor == Complex.Zero) continue;
                for (int j = k; j < n; j++) a[i * n + j] -= factor * a[k * n + j];
                for (int j = 0; j < n; j++) b[i * n + j] -= factor * b[k * n + j];
            }
        }

        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) b[i * n + j] /= a[i * n + i];
        return true;
    }

    private static Complex[] ToComplex<T>(Tensor<T> pairs) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var data = ReadOnlyKernelArray.Of(pairs.ReadFlattened());
        var result = new Complex[pairs.Length / 2];
        for (int i = 0; i < result.Length; i++) result[i] = new Complex(ToD(data[2 * i]), ToD(data[2 * i + 1]));
        return result;
    }

    private readonly struct LuSize
    {
        internal LuSize(int m, int n) => (M, N) = (m, n);

        internal int M { get; }

        internal int N { get; }

        internal int K => Math.Min(M, N);
    }

    // Row i of P A is row order[i] of A.
    private static int[] RowOrder(int[] pivots, int block, int m, int k)
    {
        int[] order = Enumerable.Range(0, m).ToArray();
        for (int i = 0; i < k; i++)
        {
            int other = pivots[block * k + i];
            (order[i], order[other]) = (order[other], order[i]);
        }

        return order;
    }

    // With the leading k x k blocks L₁ and U₁, the rest L₂ below or U₂ to the right, and P A split in the same way:
    // grad₁₁ = L₁⁻ᵀ X U₁⁻ᵀ, where X is the lower part of L₁ᵀ gradL₁ - gradU₂ U₂ᵀ and the upper part of gradU₁ U₁ᵀ - L₂ᵀ gradL₂,
    // grad₂₁ = gradL₂ U₁⁻ᵀ and grad₁₂ = L₁⁻ᵀ gradU₂.
    private static void LuGradient(double[] packed, int[] order, double[] g, LuSize size, int block, double[] target)
    {
        int m = size.M, n = size.N, k = size.K;
        for (int i = 0; i < k; i++)
            if (packed[i * n + i] == 0.0)
                throw new InvalidOperationException(
                    $"The gradient of the LU factors does not exist for matrix {block} of the batch: entry {i} on the diagonal of U is zero, so " +
                    $"its first {i + 1} columns are linearly dependent.");

        double[] l = new double[k * k], u = new double[k * k], gl = new double[k * k], gu = new double[k * k];
        for (int i = 0; i < k; i++)
            for (int j = 0; j < k; j++)
            {
                (i > j ? l : u)[i * k + j] = packed[i * n + j];
                (i > j ? gl : gu)[i * k + j] = g[i * n + j];
                if (i == j) l[i * k + j] = 1.0;
            }

        double[] below = new double[k * k], above = new double[k * k], rest = new double[k * k];
        Product(l, k, true, gl, k, false, below, k, k, k);
        Product(gu, k, false, u, k, true, above, k, k, k);
        if (n > k)
        {
            Product(g.AsSpan(k), n, false, packed.AsSpan(k), n, true, rest, k, k, n - k);
            AddScaled(-1.0, rest, 0, below, 0, rest.Length);
        }
        else if (m > k)
        {
            Product(packed.AsSpan(k * n), n, true, g.AsSpan(k * n), n, false, rest, k, k, m - k);
            AddScaled(-1.0, rest, 0, above, 0, rest.Length);
        }

        // The rows of P A, k x n first and then the others; the right factor is applied to the transposed matrix.
        var top = new double[k * n];
        for (int i = 0; i < k; i++)
            for (int j = 0; j < n; j++) top[i * n + j] = j >= k ? g[i * n + j] : i > j ? below[i * k + j] : above[i * k + j];
        Triangular(packed, n, k, false, true, top, n);
        var left = new double[k * m];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < k; j++) left[j * m + i] = i < k ? top[i * n + j] : g[i * n + j];
        Triangular(packed, n, k, true, false, left, m);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) target[order[i] * n + j] = j < k ? left[j * m + i] : top[i * n + j];
    }

    // X becomes T⁻¹ X or T⁻ᵀ X, with T the upper part of a, or the part below its diagonal and ones on it; X is k x columns by row.
    private static void Triangular(double[] a, int lda, int k, bool upper, bool transpose, double[] x, int columns)
    {
        bool forward = upper == transpose;
        for (int step = 0; step < k; step++)
        {
            int i = forward ? step : k - 1 - step;
            for (int j = forward ? 0 : i + 1; j < (forward ? i : k); j++)
                AddScaled(-(transpose ? a[j * lda + i] : a[i * lda + j]), x, j * columns, x, i * columns, columns);
            if (!upper) continue;
            double diagonal = a[i * lda + i];
            for (int c = 0; c < columns; c++) x[i * columns + c] /= diagonal;
        }
    }
}
