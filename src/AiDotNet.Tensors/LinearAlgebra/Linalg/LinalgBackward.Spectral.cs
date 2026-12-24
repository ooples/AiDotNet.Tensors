using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.BlasManaged;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;

namespace AiDotNet.Tensors.LinearAlgebra;

// Gradients of the symmetric eigendecomposition A = V diag(w) Vᵀ and of the singular value decomposition
// A = U diag(s) Vᵀ, as torch.linalg.eigh and torch.linalg.svd. Every formula is linear in the gradients of the outputs,
// so each output is recorded on its own and the contributions add up.
//
//   w:  gradA = V diag(gradW) Vᵀ
//   V:  gradA = V K Vᵀ,  K[i,j] = (M - Mᵀ)[i,j] / (2 (w[j] - w[i])),  M = Vᵀ gradV
//   s:  gradA = U diag(gradS) Vᵀ
//   U:  gradA = U K Vᵀ + (I - U Uᵀ) gradU diag(1/s) Vᵀ,  K[i,j] = (X - Xᵀ)[i,j] s[j] / (s[j]² - s[i]²),  X = Uᵀ gradU
//   V:  gradA = U K Vᵀ + U diag(1/s) gradVᵀ (I - V Vᵀ),  K[i,j] = s[i] (Y - Yᵀ)[i,j] / (s[j]² - s[i]²),  Y = Vᵀ gradV
//
// The values have these gradients also when some are equal: exact for a loss that treats equal values alike, and one of
// several valid choices otherwise, as in PyTorch. A singular value of zero has a kink, and gets one of its slopes. The vectors of equal values are not
// functions of A. The loss may still be one, but its gradient cannot be recovered from gradV: for the loss
// tr(C V diag(w) Vᵀ) the numerators above cancel and the missing entries are those of C. So that case throws.
internal static partial class LinalgBackward
{
    // Two values closer than this many units of rounding of the largest one count as equal.
    private const double EqualWithin = 10.0;

    /// <summary>Gradient of the eigenvalues; saved state: the eigenvectors.</summary>
    internal static BackwardFunction<T> EighValuesBackward<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            var v = (Tensor<T>)savedState[0];
            int n = v.Shape[v.Rank - 1];
            double[] vectors = ToDoubles(v), gradW = ToDoubles(gradOutput);
            Accumulate(grads, inputs[0], ForEachMatrix(inputs[0], (b, target) =>
            {
                var scaled = ScaleColumns(vectors.AsSpan(b * n * n), n, n, n, gradW.AsSpan(b * n));
                Product(scaled, n, false, vectors.AsSpan(b * n * n), n, true, target, n, n, n);
            }));
        };

    /// <summary>Gradient of the eigenvectors; saved state: the eigenvalues.</summary>
    internal static BackwardFunction<T> EighVectorsBackward<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            int n = output.Shape[output.Rank - 1];
            double[] vectors = ToDoubles(output), gradV = ToDoubles(gradOutput), values = ToDoubles((Tensor<T>)savedState[0]);
            Accumulate(grads, inputs[0], ForEachMatrix(inputs[0], gradV, (b, target) =>
            {
                var v = vectors.AsSpan(b * n * n);
                var w = values.AsSpan(b * n, n);
                RequireDistinct<T>("Linalg.Eigh", "eigenvalues", w, b);
                var inner = new double[n * n];
                Product(v, n, true, gradV.AsSpan(b * n * n), n, false, inner, n, n, n);
                for (int i = 0; i < n; i++)
                {
                    inner[i * n + i] = 0.0;
                    for (int j = i + 1; j < n; j++)
                        inner[i * n + j] = inner[j * n + i] = 0.5 * (inner[i * n + j] - inner[j * n + i]) / (w[j] - w[i]);
                }

                var left = new double[n * n];
                Product(v, n, false, inner, n, false, left, n, n, n);
                Product(left, n, false, v, n, true, target, n, n, n);
            }));
        };

    /// <summary>Gradient of the singular values; saved state: U and Vh.</summary>
    internal static BackwardFunction<T> SvdValuesBackward<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            Tensor<T> u = (Tensor<T>)savedState[0], vh = (Tensor<T>)savedState[1];
            var size = SvdSize.Of(inputs[0], u, vh);
            double[] left = ToDoubles(u), right = ToDoubles(vh), gradS = ToDoubles(gradOutput);
            Accumulate(grads, inputs[0], ForEachMatrix(inputs[0], (b, target) =>
            {
                var scaled = ScaleColumns(left.AsSpan(b * size.M * size.UColumns), size.UColumns, size.M, size.K, gradS.AsSpan(b * size.K));
                Product(scaled, size.K, false, right.AsSpan(b * size.VRows * size.N), size.N, false, target, size.M, size.N, size.K);
            }));
        };

    /// <summary>Gradient of U; saved state: S and Vh. Only the kept first vectors may have a gradient, and only they must be unique.</summary>
    internal static BackwardFunction<T> SvdLeftBackward<T>(int kept = int.MaxValue) where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            var size = SvdSize.Of(inputs[0], output, (Tensor<T>)savedState[1]);
            int m = size.M, n = size.N, k = size.K, columns = size.UColumns;
            double[] left = ToDoubles(output), gradU = ToDoubles(gradOutput);
            double[] values = ToDoubles((Tensor<T>)savedState[0]), right = ToDoubles((Tensor<T>)savedState[1]);
            Accumulate(grads, inputs[0], ForEachMatrix(inputs[0], gradU, (b, target) =>
            {
                var u = left.AsSpan(b * m * columns);
                var gu = gradU.AsSpan(b * m * columns, m * columns);
                var s = values.AsSpan(b * k, k);
                RequireDistinct<T>("Linalg.Svd", "singular values", s, b, kept);
                for (int i = 0; i < m; i++)
                    for (int j = k; j < columns; j++)
                        if (gu[i * columns + j] != 0.0) throw UndeterminedVectors(b, "column", j, "U");

                var x = new double[k * k];
                Product(u, columns, true, gu, columns, false, x, k, k, m);
                var sum = new double[m * k];
                if (m > k)
                {
                    RequireNonzero<T>(s.Slice(0, Math.Min(k, kept)), b, "rows than columns", "U");
                    Product(u, columns, false, x, k, false, sum, m, k, k);
                    for (int i = 0; i < m; i++)
                        for (int j = 0; j < Math.Min(k, kept); j++) sum[i * k + j] = (gu[i * columns + j] - sum[i * k + j]) / s[j];
                }

                var inner = new double[k * k];
                for (int i = 0; i < k; i++)
                    for (int j = 0; j < k; j++)
                        if (i != j && Math.Min(i, j) < kept) inner[i * k + j] = (x[i * k + j] - x[j * k + i]) * (s[j] / (s[j] + s[i])) / (s[j] - s[i]);
                var product = new double[m * k];
                Product(u, columns, false, inner, k, false, product, m, k, k);
                for (int i = 0; i < sum.Length; i++) sum[i] += product[i];
                Product(sum, k, false, right.AsSpan(b * size.VRows * n), n, false, target, m, n, k);
            }));
        };

    /// <summary>Gradient of Vh; saved state: U and S. Only the kept first vectors may have a gradient, and only they must be unique.</summary>
    internal static BackwardFunction<T> SvdRightBackward<T>(int kept = int.MaxValue) where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            var size = SvdSize.Of(inputs[0], (Tensor<T>)savedState[0], output);
            int m = size.M, n = size.N, k = size.K, rows = size.VRows;
            double[] right = ToDoubles(output), gradVh = ToDoubles(gradOutput);
            double[] left = ToDoubles((Tensor<T>)savedState[0]), values = ToDoubles((Tensor<T>)savedState[1]);
            Accumulate(grads, inputs[0], ForEachMatrix(inputs[0], gradVh, (b, target) =>
            {
                var vh = right.AsSpan(b * rows * n);
                var gv = gradVh.AsSpan(b * rows * n, rows * n);
                var s = values.AsSpan(b * k, k);
                RequireDistinct<T>("Linalg.Svd", "singular values", s, b, kept);
                for (int i = k * n; i < gv.Length; i++)
                    if (gv[i] != 0.0) throw UndeterminedVectors(b, "row", i / n, "Vh");

                var y = new double[k * k];
                Product(vh, n, false, gv, n, true, y, k, k, n);
                var sum = new double[k * n];
                if (n > k)
                {
                    RequireNonzero<T>(s.Slice(0, Math.Min(k, kept)), b, "columns than rows", "Vh");
                    Product(y, k, true, vh, n, false, sum, k, n, k);
                    for (int i = k; i-- > kept;) Array.Clear(sum, i * n, n);
                    for (int i = 0; i < Math.Min(k, kept); i++)
                        for (int j = 0; j < n; j++) sum[i * n + j] = (gv[i * n + j] - sum[i * n + j]) / s[i];
                }

                var inner = new double[k * k];
                for (int i = 0; i < k; i++)
                    for (int j = 0; j < k; j++)
                        if (i != j && Math.Min(i, j) < kept) inner[i * k + j] = (y[i * k + j] - y[j * k + i]) * (s[i] / (s[j] + s[i])) / (s[j] - s[i]);
                var product = new double[k * n];
                Product(inner, k, false, vh, n, false, product, k, n, k);
                for (int i = 0; i < sum.Length; i++) sum[i] += product[i];
                Product(left.AsSpan(b * m * size.UColumns), size.UColumns, false, sum, n, false, target, m, n, k);
            }));
        };

    private readonly struct SvdSize
    {
        private SvdSize(int m, int n, int uColumns, int vRows) => (M, N, UColumns, VRows) = (m, n, uColumns, vRows);

        internal int M { get; }

        internal int N { get; }

        internal int K => Math.Min(M, N);

        internal int UColumns { get; }

        internal int VRows { get; }

        internal static SvdSize Of<T>(Tensor<T> a, Tensor<T> u, Tensor<T> vh)
            => new(a.Shape[a.Rank - 2], a.Shape[a.Rank - 1], u.Shape[u.Rank - 1], vh.Shape[vh.Rank - 2]);
    }

    private delegate void MatrixGradient(int block, double[] target);

    /// <summary>A gradient with the shape of <paramref name="input"/>, whose matrices <paramref name="body"/> fills in turn.</summary>
    private static Tensor<T> ForEachMatrix<T>(Tensor<T> input, MatrixGradient body)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var result = new Tensor<T>((int[])input._shape.Clone());
        int size = input.Shape[input.Rank - 2] * input.Shape[input.Rank - 1];
        if (result.Length == 0) return result;
        using var lease = result.LeaseArray();
        var target = new double[size];
        for (int b = 0; b < result.Length / size; b++)
        {
            Array.Clear(target, 0, size);
            body(b, target);
            for (int i = 0; i < size; i++) lease.Array[b * size + i] = FromD<T>(target[i]);
        }

        return result;
    }

    /// <summary>
    /// The same, with zeros for every matrix whose part of <paramref name="incoming"/> is zero: the loss does not use its
    /// result, so it does not matter whether the derivative exists.
    /// </summary>
    private static Tensor<T> ForEachMatrix<T>(Tensor<T> input, double[] incoming, MatrixGradient body)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        int batch = 1;
        for (int i = 0; i < input.Rank - 2; i++) batch *= input.Shape[i];
        int length = incoming.Length / Math.Max(1, batch);
        return ForEachMatrix(input, (b, target) =>
        {
            if (!IsZero(incoming.AsSpan(b * length, length))) body(b, target);
        });
    }

    internal static bool IsZero(ReadOnlySpan<double> values)
    {
        foreach (double value in values)
            if (value != 0.0) return false;
        return true;
    }

    private static double[] ToDoubles<T>(Tensor<T> source) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var data = ReadOnlyKernelArray.Of(source.ReadFlattened());
        var copy = new double[source.Length];
        for (int i = 0; i < copy.Length; i++) copy[i] = ToD(data[i]);
        return copy;
    }

    // The first columns of a, each times its factor, without gaps between the rows.
    private static double[] ScaleColumns(ReadOnlySpan<double> a, int lda, int rows, int columns, ReadOnlySpan<double> factors)
    {
        var result = new double[rows * columns];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < columns; j++) result[i * columns + j] = a[i * lda + j] * factors[j];
        return result;
    }

    // C = op(A) op(B) by row, with op(A) m x k and op(B) k x n.
    private static void Product(
        ReadOnlySpan<double> a, int lda, bool transposeA, ReadOnlySpan<double> b, int ldb, bool transposeB,
        double[] c, int m, int n, int k)
        => BlasManaged.Gemm<double>(a, lda, transposeA, b, ldb, transposeB, c.AsSpan(), n, m, n, k);

    // The distance from 1 to the next number of the element type, at least that of double, which the factors are computed in.
    internal static double Rounding<T>()
    {
        double distance = 1.0;
        while (distance > 2.3e-16 && ToD(FromD<T>(1.0 + distance / 2)) != 1.0) distance /= 2;
        return distance;
    }

    private static double Largest(ReadOnlySpan<double> values)
    {
        double largest = 0.0;
        foreach (double value in values) largest = Math.Max(largest, Math.Abs(value));
        return largest;
    }

    // The values are sorted, so equal ones are neighbours.
    private static void RequireDistinct<T>(string method, string kind, ReadOnlySpan<double> values, int block, int kept = int.MaxValue)
    {
        double tolerance = EqualWithin * Rounding<T>() * Largest(values);
        for (int i = 1; i < values.Length && i <= kept; i++)
            if (Math.Abs(values[i] - values[i - 1]) <= tolerance)
                throw new InvalidOperationException(
                    $"The gradient of the vectors of {method} does not exist for matrix {block} of the batch: its {kind} {i - 1} " +
                    $"and {i} are equal up to rounding, so their vectors can be rotated into each other. Train on the values only, or " +
                    "make them distinct before the call, for example by adding a small different amount to each diagonal entry.");
    }

    private static void RequireNonzero<T>(ReadOnlySpan<double> s, int block, string shape, string factor)
    {
        double tolerance = EqualWithin * Rounding<T>() * Largest(s);
        for (int i = 0; i < s.Length; i++)
            if (s[i] <= tolerance)
                throw new InvalidOperationException(
                    $"The gradient of {factor} of Linalg.Svd does not exist for matrix {block} of the batch: it has more {shape} and its " +
                    $"singular value {i} is zero up to rounding, so the vector of that value is not determined by the input. " +
                    "Train on the singular values only, or on a matrix of full rank.");
    }

    private static InvalidOperationException UndeterminedVectors(int block, string line, int index, string factor)
        => new($"The gradient of Linalg.Svd does not exist for matrix {block} of the batch: the loss depends on {line} {index} of " +
               $"{factor}, which is not determined by the input. Pass fullMatrices: false, or use only the first min(rows, columns) vectors.");
}
