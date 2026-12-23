using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra.Solvers;

namespace AiDotNet.Tensors.LinearAlgebra;

// Gradients of products, rearrangements and functions of matrices.
internal static partial class LinalgBackward
{
    /// <summary>Gradient of the diagonal between two dimensions: the entries go back to their places.</summary>
    internal static BackwardFunction<T> DiagonalBackward<T>(int offset, int dim1, int dim2) where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            int[] shape = inputs[0]._shape;
            int rank = shape.Length, d1 = dim1 < 0 ? dim1 + rank : dim1, d2 = dim2 < 0 ? dim2 + rank : dim2;
            double[] incoming = ToDoubles(gradOutput), result = new double[inputs[0].Length];
            int down = Step(shape, d1), along = Step(shape, d2), length = output.Shape[output.Rank - 1];
            int first = Math.Max(0, -offset) * down + Math.Max(0, offset) * along;
            int[] starts = Starts(shape, d1, d2);
            for (int b = 0; b < starts.Length; b++)
                for (int i = 0; i < length; i++) result[starts[b] + first + i * (down + along)] = incoming[b * length + i];
            Accumulate(grads, inputs[0], ToTensor<T>(result, shape));
        };

    /// <summary>Gradient of the dot products along a dimension.</summary>
    internal static BackwardFunction<T> VecDotBackward<T>(int dim) where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            double[] a = ToDoubles(inputs[0]), b = ToDoubles(inputs[1]), incoming = ToDoubles(gradOutput);
            double[] gradA = new double[a.Length], gradB = new double[b.Length];
            ForEachEntry(inputs[0]._shape, new[] { dim }, (i, product) =>
            {
                gradA[i] = incoming[product] * b[i];
                gradB[i] = incoming[product] * a[i];
            });
            Accumulate(grads, inputs[0], ToTensor<T>(gradA, inputs[0]._shape));
            Accumulate(grads, inputs[1], ToTensor<T>(gradB, inputs[1]._shape));
        };

    /// <summary>Gradient of the cross product: gradA = b x G and gradB = G x a.</summary>
    internal static BackwardFunction<T> CrossBackward<T>(int dim) where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            Accumulate(grads, inputs[0], LinalgStructural.Cross(inputs[1], gradOutput, dim));
            Accumulate(grads, inputs[1], LinalgStructural.Cross(gradOutput, inputs[0], dim));
        };

    /// <summary>Gradient of the Vandermonde matrix.</summary>
    internal static BackwardFunction<T> VanderBackward<T>(bool increasing) where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            double[] x = ToDoubles(inputs[0]), incoming = ToDoubles(gradOutput), result = new double[x.Length];
            int columns = output.Shape[1];
            for (int i = 0; i < x.Length; i++)
            {
                double power = 1.0;
                for (int k = 1; k < columns; k++)
                {
                    result[i] += k * power * incoming[i * columns + (increasing ? k : columns - 1 - k)];
                    power *= x[i];
                }
            }

            Accumulate(grads, inputs[0], ToTensor<T>(result, inputs[0]._shape));
        };

    /// <summary>Gradient of a product of matrices: (A₁ … Aᵢ₋₁)ᵀ G (Aᵢ₊₁ … Aₙ)ᵀ for factor i.</summary>
    internal static BackwardFunction<T> MultiDotBackward<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            int count = inputs.Length;
            if (count == 1)
            {
                // The result is the only factor, which may be a vector.
                Accumulate(grads, inputs[0], gradOutput);
                return;
            }

            double[][] factors = inputs.Select(ToDoubles).ToArray();
            int[] rows = inputs.Select(x => x.Shape[x.Rank - 2]).ToArray(), columns = inputs.Select(x => x.Shape[x.Rank - 1]).ToArray();
            int m = rows[0], n = columns[count - 1];
            double[] incoming = ToDoubles(gradOutput);
            double[][] results = factors.Select(x => new double[x.Length]).ToArray();
            for (int b = 0; b < incoming.Length / Math.Max(1, m * n); b++)
            {
                // after[i] = A(i+1) ... A(n), and left = Gᵀ A(1) ... A(i-1), kept transposed.
                var after = new double[count][];
                for (int i = count - 2; i >= 0; i--)
                {
                    var next = factors[i + 1].AsSpan(b * rows[i + 1] * columns[i + 1], rows[i + 1] * columns[i + 1]);
                    if (i == count - 2)
                    {
                        after[i] = next.ToArray();
                        continue;
                    }

                    after[i] = new double[rows[i + 1] * n];
                    Product(next, columns[i + 1], false, after[i + 1], n, false, after[i], rows[i + 1], n, columns[i + 1]);
                }

                var left = new double[n * m];
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++) left[j * m + i] = incoming[(b * m + i) * n + j];
                for (int i = 0; i < count; i++)
                {
                    int r = rows[i], c = columns[i];
                    var gradient = new double[r * c];
                    if (i == count - 1)
                    {
                        for (int row = 0; row < r; row++)
                            for (int column = 0; column < c; column++) gradient[row * c + column] = left[column * r + row];
                    }
                    else
                    {
                        Product(left, r, true, after[i], n, true, gradient, r, c, n);
                        var advanced = new double[n * c];
                        Product(left, r, false, factors[i].AsSpan(b * r * c, r * c), c, false, advanced, n, c, r);
                        left = advanced;
                    }

                    Array.Copy(gradient, 0, results[i], b * r * c, gradient.Length);
                }
            }

            for (int i = 0; i < count; i++) Accumulate(grads, inputs[i], ToTensor<T>(results[i], inputs[i]._shape));
        };

    /// <summary>Gradient of the matrix exponential: its derivative at Aᵀ in the direction G.</summary>
    internal static BackwardFunction<T> MatrixExpBackward<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            int n = inputs[0].Shape[inputs[0].Rank - 1];
            double[] a = ToDoubles(inputs[0]), incoming = ToDoubles(gradOutput);
            Accumulate(grads, inputs[0], ForEachMatrix(inputs[0], (b, target) =>
            {
                // Stored by column: the rows of A are the columns of Aᵀ.
                double[] transposed = a.AsSpan(b * n * n, n * n).ToArray(), direction = new double[n * n];
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < n; j++) direction[j * n + i] = incoming[(b * n + i) * n + j];
                double[]? derivative = MatrixExponential.Compute(transposed, n, direction).Derivative;
                for (int i = 0; i < target.Length; i++) target[i] = derivative?[i % n * n + i / n] ?? 0.0;
            }));
        };

    /// <summary>Gradient of the inverse of a tensor seen as a square matrix: gradA = -Bᵀ G Bᵀ with B the inverse.</summary>
    internal static BackwardFunction<T> TensorInvBackward<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            int n = (int)Math.Round(Math.Sqrt(output.Length));
            double[] inverse = ToDoubles(output), half = new double[n * n], result = new double[n * n];
            Product(inverse, n, true, ToDoubles(gradOutput), n, false, half, n, n, n);
            Product(half, n, false, inverse, n, true, result, n, n, n);
            Accumulate(grads, inputs[0], ToTensor<T>(result.Select(v => -v).ToArray(), inputs[0]._shape));
        };

    /// <summary>
    /// Gradient of the solution of one square system, however it was computed: gradB = A⁻ᵀ gradX, gradA = -gradB xᵀ.
    /// </summary>
    internal static BackwardFunction<T> VectorSolveBackward<T>(double? tolerance = null) where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            int n = output.Length;
            double[] a = ToDoubles(inputs[0]), x = ToDoubles(output), transposed = new double[n * n], result = new double[n * n];
            if (tolerance is double tol)
                RequireConvergence<T>(a, x, ToDoubles(inputs[1]), tol);
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++) transposed[j * n + i] = a[i * n + j];
            double[] w = ToDoubles(LinearSolvers.Solve(
                new Tensor<double>(transposed, new[] { n, n }), new Tensor<double>(ToDoubles(gradOutput), new[] { n })));
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++) result[i * n + j] = -w[i] * x[j];
            Accumulate(grads, inputs[0], ToTensor<T>(result, inputs[0]._shape));
            Accumulate(grads, inputs[1], ToTensor<T>(w, inputs[1]._shape));
        };

    // Recheck the original system, including after preconditioning, breakdown or early
    // termination. Inference may use the last iterate, but its derivative is not A^-1.
    private static void RequireConvergence<T>(double[] a, double[] x, double[] b, double tolerance)
    {
        int n = x.Length;
        double residual = 0, norm = 0;
        double epsilon = typeof(T) == typeof(float) ? LinalgScalars.FloatEpsilon : LinalgScalars.DoubleEpsilon;
        for (int i = 0; i < n; i++)
        {
            double sum = 0, magnitude = 0;
            for (int j = 0; j < n; j++)
            {
                double term = a[i * n + j] * x[j];
                sum += term;
                magnitude += Math.Abs(term);
            }
            // Account for rounding the double iterate to T and evaluating the dot product.
            double rounding = (epsilon + n * LinalgScalars.DoubleEpsilon) * magnitude;
            double error = Math.Max(0, Math.Abs(sum - b[i]) - rounding);
            residual = Decompositions.DenseKernels.Hypot(residual, error);
            norm = Decompositions.DenseKernels.Hypot(norm, b[i]);
        }
        if (!(residual <= tolerance * norm) || double.IsInfinity(residual))
            throw new InvalidOperationException("The iterative solver did not converge. Increase maxIter before differentiating the solution.");
    }
}
