using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;
using static AiDotNet.Tensors.LinearAlgebra.Decompositions.DenseKernels;
using WideNumber = AiDotNet.Tensors.LinearAlgebra.Decompositions.JacobiSvd.WideNumber;

namespace AiDotNet.Tensors.LinearAlgebra.Solvers;

/// <summary>
/// Least squares with LAPACK's four drivers. All of them return the solution of smallest norm among those with the
/// smallest residual; gels needs a matrix of full rank for that.
/// </summary>
/// <remarks>
/// gels takes a QR factorization, gelsy a complete orthogonal factorization (QR with column pivoting, then QR of what is
/// left of R), gelsd a singular value decomposition by divide and conquer, and gelss one by QR sweeps. float, Half and
/// BFloat16 are computed in double and rounded at the end. Matrices are stored by column here.
/// </remarks>
internal static class LeastSquares
{
    private readonly struct Problem
    {
        internal Problem(int m, int n, int columns) => (M, N, Columns) = (m, n, columns);

        internal int M { get; }

        internal int N { get; }

        internal int Columns { get; }

        internal int K => Math.Min(M, N);
    }

    internal static (Tensor<T> Solution, Tensor<T> Residuals, Tensor<int> Rank, Tensor<T> SingularValues) Solve<T>(
        Tensor<T> a, Tensor<T> b, double? rcond, string driver, bool computeResiduals = true)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        bool vector = Check(a, b, out var size, out int[] batchShape);
        if (typeof(T) == typeof(decimal))
            throw new NotSupportedException("Linalg.Lstsq supports float, double, Half and BFloat16, not decimal.");

        int batch = batchShape.Aggregate(1, (x, y) => x * y);
        bool values = driver == "gelsd" || driver == "gelss";
        var solution = new Tensor<T>(vector ? Append(batchShape, size.N) : Append(batchShape, size.N, size.Columns));
        var ranks = new Tensor<int>(batchShape.Length == 0 ? new[] { 1 } : batchShape);
        var singular = new Tensor<T>(values ? Append(batchShape, size.K) : new[] { 0 });
        var squares = computeResiduals && size.M > size.N ? new double[batch * size.Columns] : null;

        double[] matrices = ToDoubles(a, nameof(a)), targets = ToDoubles(b, nameof(b));
        double cutoff = rcond ?? Math.Max(size.M, size.N) * Rounding<T>();
        // As LAPACK: a negative one stands for the rounding of the type.
        if (cutoff < 0.0) cutoff = Rounding<T>();

        using var solutionLease = solution.LeaseArray();
        using var rankLease = ranks.LeaseArray();
        using var singularLease = singular.LeaseArray();
        bool fullRank = true;
        for (int index = 0; index < batch; index++)
        {
            double[] matrix = ByColumn(matrices, index, size.M, size.N), target = ByColumn(targets, index, size.M, size.Columns);
            var (x, rank, s) = size.K == 0
                ? (new double[size.N * size.Columns], 0, new double[0])
                : driver switch
                {
                    "gels" => (FullRank(matrix, target, size, index), size.K, Array.Empty<double>()),
                    "gelsy" => Pivoted(matrix, target, size, cutoff),
                    _ => ByValues(matrix, target, size, cutoff, divide: driver == "gelsd"),
                };
            rankLease.Array[index] = rank;
            fullRank &= rank == size.N;
            for (int i = 0; i < size.N; i++)
                for (int c = 0; c < size.Columns; c++)
                    solutionLease.Array[(index * size.N + i) * size.Columns + c] = LinalgBackward.FromD<T>(x[c * size.N + i]);
            for (int i = 0; values && i < size.K; i++) singularLease.Array[index * size.K + i] = LinalgBackward.FromD<T>(s[i]);
            if (squares is not null) SquaredResiduals(matrices, targets, index, x, size, squares);
        }

        // As NumPy and PyTorch: no residuals unless every matrix has more rows than columns and full rank.
        if (squares is null || !fullRank) return (solution, new Tensor<T>(new[] { 0 }), ranks, singular);
        var residuals = new Tensor<T>(vector ? (batchShape.Length == 0 ? new[] { 1 } : batchShape) : Append(batchShape, size.Columns));
        using var residualLease = residuals.LeaseArray();
        for (int i = 0; i < squares.Length; i++) residualLease.Array[i] = LinalgBackward.FromD<T>(squares[i]);
        return (solution, residuals, ranks, singular);
    }

    /// <summary>
    /// Gradient of the solution, from the differential of the pseudoinverse at constant rank (Golub and Pereyra 1973):
    /// with W = A⁺ᵀ gradX, gradB = W and gradA = -W Xᵀ + (B - A X)(A⁺ W)ᵀ + (A⁺ᵀ X)((I - A⁺A) gradX)ᵀ.
    /// Saved state: the rank.
    /// </summary>
    internal static BackwardFunction<T> Backward<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            Check(inputs[0], inputs[1], out var size, out int[] batchShape);
            int batch = batchShape.Aggregate(1, (x, y) => x * y);
            int[] ranks = ReadOnlyKernelArray.Of(((Tensor<int>)savedState[0]).ReadFlattened());
            double[] incoming = ToDoubles(gradOutput, "gradient");
            int length = size.N * size.Columns;
            for (int index = 0; index < batch; index++)
                if (ranks[index] < size.K && !LinalgBackward.IsZero(incoming.AsSpan(index * length, length)))
                    throw new InvalidOperationException(
                        $"The gradient of Linalg.Lstsq does not exist for matrix {index} of the batch: its rank is {ranks[index]}, less than " +
                        $"{size.K}, and the solution jumps when the rank changes. Remove dependent columns, or train through Linalg.Solve on a " +
                        "regularized system instead.");

            var gradA = new Tensor<T>(inputs[0].Shape.ToArray());
            var gradB = new Tensor<T>(inputs[1].Shape.ToArray());
            double[] matrices = ToDoubles(inputs[0], "a"), targets = ToDoubles(inputs[1], "b");
            double[] solutions = ToDoubles(output, "solution");
            using var aLease = gradA.LeaseArray();
            using var bLease = gradB.LeaseArray();
            for (int index = 0; index < batch; index++)
            {
                if (LinalgBackward.IsZero(incoming.AsSpan(index * length, length))) continue;
                double[] matrix = ByColumn(matrices, index, size.M, size.N);
                double[] x = ByColumn(solutions, index, size.N, size.Columns), g = ByColumn(incoming, index, size.N, size.Columns);
                var (ga, gb) = Gradient(matrix, ByColumn(targets, index, size.M, size.Columns), x, g, size);
                for (int i = 0; i < size.M; i++)
                {
                    for (int j = 0; j < size.N; j++) aLease.Array[(index * size.M + i) * size.N + j] = LinalgBackward.FromD<T>(ga[j * size.M + i]);
                    for (int c = 0; c < size.Columns; c++) bLease.Array[(index * size.M + i) * size.Columns + c] = LinalgBackward.FromD<T>(gb[c * size.M + i]);
                }
            }

            LinalgBackward.AddGradient(grads, inputs[0], gradA);
            LinalgBackward.AddGradient(grads, inputs[1], gradB);
        };

    private static (double[] A, double[] B) Gradient(double[] a, double[] b, double[] x, double[] g, Problem size)
    {
        int m = size.M, n = size.N, k = size.K, columns = size.Columns;
        var ga = new double[m * n];
        if (k == 0) return (ga, new double[m * columns]);
        var tau = new double[k];
        double[] qr, w, left, right;
        if (m >= n)
        {
            // A = Q R: W = Q R⁻ᵀ gradX and A⁺ W = R⁻¹ R⁻ᵀ gradX.
            qr = (double[])a.Clone();
            JacobiSvd.PlainQr(qr, m, n, tau);
            right = (double[])g.Clone();
            SolveUpper(qr, m, n, right, n, columns, transpose: true);
            w = Resize(right, n, m, columns);
            ApplyReflectors(qr, m, 0, tau, n, w, m, columns);
            left = (double[])b.Clone();
            SubtractProduct(m, columns, n, a, 0, m, x, 0, n, false, left, 0, m);
        }
        else
        {
            // Aᵀ = Q R: W = R⁻¹ Qᵀ gradX, and the residual is zero.
            qr = JacobiSvd.Transpose(a, m, n);
            JacobiSvd.PlainQr(qr, n, m, tau);
            double[] along = (double[])g.Clone();
            ApplyTransposed(qr, n, m, tau, along, columns);
            w = Resize(along, n, m, columns);
            SolveUpper(qr, n, m, w, m, columns, transpose: false);
            for (int c = 0; c < columns; c++) Array.Clear(along, c * n, m);
            ApplyReflectors(qr, n, 0, tau, m, along, n, columns);
            right = along;
            double[] turned = (double[])x.Clone();
            ApplyTransposed(qr, n, m, tau, turned, columns);
            left = Resize(turned, n, m, columns);
        }

        int stride = Math.Max(m, n);
        double[] rhs = m >= n ? right : left;
        // The second solve can produce a factor of size 1/sigma^2 even when
        // the product with the residual (or projected gradient) is finite.
        // Back substitution can amplify even moderate entries in an ill-conditioned
        // triangle. Keep the original right side available for an extended-range retry.
        bool wide = Array.Exists(qr, Extreme) || Array.Exists(rhs, Extreme);
        double[] factor = wide ? rhs : (double[])rhs.Clone();
        if (!wide)
        {
            SolveUpper(qr, stride, k, factor, k, columns, transpose: false);
            wide = !Array.TrueForAll(factor, Finite);
        }
        if (wide
            && Array.TrueForAll(qr, Finite) && Array.TrueForAll(left, Finite) && Array.TrueForAll(right, Finite)
            && Array.TrueForAll(w, Finite) && Array.TrueForAll(x, Finite))
        {
            var solved = Array.ConvertAll(rhs, WideNumber.From);
            for (int c = 0; c < columns; c++)
                for (int i = k - 1; i >= 0; i--)
                {
                    WideNumber value = solved[c * k + i];
                    for (int j = i + 1; j < k; j++)
                        value -= WideNumber.From(qr[j * stride + i]) * solved[c * k + j];
                    solved[c * k + i] = value / WideNumber.From(qr[i * stride + i]);
                }
            for (int j = 0; j < n; j++)
                for (int i = 0; i < m; i++)
                {
                    WideNumber sum = default;
                    for (int c = 0; c < columns; c++)
                    {
                        int row = c * m + i, col = c * n + j;
                        WideNumber l = m >= n ? WideNumber.From(left[row]) : solved[row];
                        WideNumber r = m >= n ? solved[col] : WideNumber.From(right[col]);
                        sum += l * r - WideNumber.From(w[row]) * WideNumber.From(x[col]);
                    }
                    ga[j * m + i] = sum.ToDouble();
                }
            return (ga, w);
        }

        if (ReferenceEquals(factor, rhs)) SolveUpper(qr, stride, k, factor, k, columns, transpose: false);
        if (m >= n) right = factor;
        else left = factor;
        Multiply(m, n, columns, left, 0, m, false, right, 0, n, true, ga, 0, m);
        SubtractProduct(m, n, columns, w, 0, m, x, 0, n, true, ga, 0, m);
        return (ga, w);

        static bool Extreme(double value) => value != 0 && (Math.Abs(value) < SafeSmall || Math.Abs(value) > SafeLarge);
        static bool Finite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);
    }

    /// <summary>LAPACK's gels.</summary>
    private static double[] FullRank(double[] a, double[] b, Problem size, int index)
    {
        int m = size.M, n = size.N, k = size.K, columns = size.Columns;
        bool tall = m >= n;
        double[] qr = tall ? a : JacobiSvd.Transpose(a, m, n);
        int rows = Math.Max(m, n);
        var tau = new double[k];
        JacobiSvd.PlainQr(qr, rows, k, tau);
        for (int i = 0; i < k; i++)
            if (qr[i * rows + i] == 0.0)
                throw new ArgumentException(
                    $"Linalg.Lstsq with driver \"gels\" needs a matrix of full rank, and matrix {index} of the batch is not. Use the driver " +
                    "\"gelsd\", \"gelss\" or \"gelsy\".", nameof(a));

        if (tall)
        {
            ApplyTransposed(qr, m, n, tau, b, columns);
            double[] solution = Resize(b, m, n, columns);
            SolveUpper(qr, m, n, solution, n, columns, transpose: false);
            return solution;
        }

        SolveUpper(qr, n, m, b, m, columns, transpose: true);
        double[] x = Resize(b, m, n, columns);
        ApplyReflectors(qr, n, 0, tau, m, x, n, columns);
        return x;
    }

    /// <summary>LAPACK's gelsd (divide and conquer) and gelss (QR sweeps).</summary>
    private static (double[] X, int Rank, double[] Values) ByValues(double[] a, double[] b, Problem size, double cutoff, bool divide)
    {
        int m = size.M, n = size.N, k = size.K, columns = size.Columns;
        // The reduction to bidiagonal form keeps the digits of small columns only when the large ones come first. With more
        // columns than rows it reduces the transposed matrix, so the rows are sorted then.
        bool tall = m >= n;
        int[] order = LargestFirst(a, m, n, tall);
        a = Reorder(a, m, n, order, tall);
        if (!tall) b = Reorder(b, m, columns, order, false);
        var (u, s, v) = DivideAndConquerSvd.Compute(a, m, n, full: false, divide);
        int rank = 0;
        double limit = cutoff * s[0];
        while (rank < k && s[rank] > limit) rank++;
        var x = new double[n * columns];
        if (rank == 0) return (x, 0, s);
        var along = new double[rank * columns];
        Multiply(rank, columns, m, u, 0, m, true, b, 0, m, false, along, 0, rank);
        for (int c = 0; c < columns; c++)
            for (int i = 0; i < rank; i++) along[c * rank + i] /= s[i];
        Multiply(n, columns, rank, v, 0, n, false, along, 0, rank, false, x, 0, n);
        if (!tall) return (x, rank, s);
        var restored = new double[n * columns];
        for (int c = 0; c < columns; c++)
            for (int j = 0; j < n; j++) restored[c * n + order[j]] = x[c * n + j];
        return (restored, rank, s);
    }

    // The columns, or rows, by decreasing largest entry.
    private static int[] LargestFirst(double[] a, int m, int n, bool columns)
    {
        var largest = new double[columns ? n : m];
        for (int j = 0; j < n; j++)
            for (int i = 0; i < m; i++)
            {
                int line = columns ? j : i;
                largest[line] = Math.Max(largest[line], Math.Abs(a[j * m + i]));
            }

        return Enumerable.Range(0, largest.Length).OrderByDescending(line => largest[line]).ToArray();
    }

    private static double[] Reorder(double[] a, int m, int n, int[] order, bool columns)
    {
        var result = new double[a.Length];
        for (int j = 0; j < n; j++)
            for (int i = 0; i < m; i++) result[j * m + i] = columns ? a[order[j] * m + i] : a[j * m + order[i]];
        return result;
    }

    /// <summary>LAPACK's gelsy.</summary>
    private static (double[] X, int Rank, double[] Values) Pivoted(double[] a, double[] b, Problem size, double cutoff)
    {
        int m = size.M, n = size.N, k = size.K, columns = size.Columns;
        bool tall = m >= n;
        int rows = Math.Max(m, n);
        DivideAndConquerSvd.Scale(a, out double scale);
        // For more columns than rows, pivoting the rows of A gives the same kind of factorization with less work.
        double[] qr = tall ? a : JacobiSvd.Transpose(a, m, n);
        var tau = new double[k];
        var permutation = new int[k];
        int found = JacobiSvd.PivotedQr(qr, rows, k, tau, permutation);
        int rank = RankOfTriangle(qr, rows, found, cutoff);
        var x = new double[n * columns];
        if (rank == 0) return (x, 0, Array.Empty<double>());

        var tauInner = new double[rank];
        if (tall)
        {
            // The first rank rows of R, transposed, are Q₂ R₂, so the solution of least norm is Q₂ R₂⁻ᵀ (Qᵀ b).
            ApplyTransposed(qr, m, rank, tau, b, columns);
            var inner = new double[n * rank];
            for (int i = 0; i < rank; i++)
                for (int j = i; j < n; j++) inner[i * n + j] = qr[j * m + i];
            JacobiSvd.PlainQr(inner, n, rank, tauInner);
            double[] along = Resize(b, m, rank, columns);
            SolveUpper(inner, n, rank, along, rank, columns, transpose: true);
            double[] turned = Resize(along, rank, n, columns);
            ApplyReflectors(inner, n, 0, tauInner, rank, turned, n, columns);
            for (int c = 0; c < columns; c++)
                for (int j = 0; j < n; j++) x[c * n + permutation[j]] = turned[c * n + j] / scale;
        }
        else
        {
            // The rows of A in pivoted order are L Qᵀ with rank columns in L = Q₂ R₂.
            var inner = new double[m * rank];
            for (int j = 0; j < rank; j++)
                for (int i = j; i < m; i++) inner[j * m + i] = qr[i * n + j];
            JacobiSvd.PlainQr(inner, m, rank, tauInner);
            var ordered = new double[m * columns];
            for (int c = 0; c < columns; c++)
                for (int i = 0; i < m; i++) ordered[c * m + i] = b[c * m + permutation[i]] / scale;
            ApplyTransposed(inner, m, rank, tauInner, ordered, columns);
            double[] along = Resize(ordered, m, rank, columns);
            SolveUpper(inner, m, rank, along, rank, columns, transpose: false);
            x = Resize(along, rank, n, columns);
            ApplyReflectors(qr, n, 0, tau, rank, x, n, columns);
        }

        return (x, rank, Array.Empty<double>());
    }

    /// <summary>
    /// The order of the largest leading block of R whose condition number is below 1 / cutoff, by the incremental
    /// estimate of its extreme singular values in LAPACK's gelsy (Bischof 1990).
    /// </summary>
    private static int RankOfTriangle(double[] r, int stride, int n, double cutoff)
    {
        if (n == 0 || r[0] == 0.0) return 0;
        var small = new double[n];
        var large = new double[n];
        small[0] = large[0] = 1.0;
        double smallest = Math.Abs(r[0]), largest = smallest;
        for (int k = 1; k < n; k++)
        {
            double corner = r[k * stride + k];
            var (low, lowSine, lowCosine) = Extend(smallest, Dot(small, 0, r, k * stride, k), corner, wantLargest: false);
            var (high, highSine, highCosine) = Extend(largest, Dot(large, 0, r, k * stride, k), corner, wantLargest: true);
            if (!(high * cutoff <= low) || low == 0.0) return k;
            for (int i = 0; i < k; i++)
            {
                small[i] *= lowSine;
                large[i] *= highSine;
            }

            (small[k], large[k], smallest, largest) = (lowCosine, highCosine, low, high);
        }

        return n;
    }

    /// <summary>
    /// An extreme singular value of [[value, along], [0, corner]] and its left vector, which extends the one that has the
    /// given value in the leading block.
    /// </summary>
    private static (double Value, double Sine, double Cosine) Extend(double value, double along, double corner, bool wantLargest)
    {
        double scale = Math.Max(value, Math.Max(Math.Abs(along), Math.Abs(corner)));
        if (scale == 0.0) return (0.0, 1.0, 0.0);
        double p = value / scale, q = along / scale, r = corner / scale;
        double first = p * p + q * q, second = r * r, cross = q * r;
        double half = 0.5 * (first - second);
        double root = Hypot(half, cross);
        double largest = Math.Sqrt(0.5 * (first + second) + root);
        // The vector of the larger eigenvalue of [[first, cross], [cross, second]], without cancellation.
        double x = half >= 0.0 ? half + root : cross, y = half >= 0.0 ? cross : root - half;
        double length = Hypot(x, y);
        if (length == 0.0) (x, y, length) = (1.0, 0.0, 1.0);
        x /= length;
        y /= length;
        return wantLargest ? (largest * scale, x, y) : (p * Math.Abs(r) / largest * scale, -y, x);
    }

    // b becomes Qᵀ b for the reflectors below the diagonal of qr.
    private static void ApplyTransposed(double[] qr, int rows, int count, double[] tau, double[] b, int columns)
    {
        for (int first = 0; first < count; first += ReflectorBlock)
            ApplyBlockTransposed(qr, rows, first, Math.Min(ReflectorBlock, count - first), tau, b, 0, columns);
    }

    // Solves R x = b, or Rᵀ x = b, in place for the leading n x n upper triangle.
    private static void SolveUpper(double[] r, int stride, int n, double[] x, int ldx, int columns, bool transpose)
        => ForEach(columns, (long)n * n, c =>
        {
            int start = c * ldx;
            if (transpose)
            {
                for (int i = 0; i < n; i++) x[start + i] = (x[start + i] - Dot(r, i * stride, x, start, i)) / r[i * stride + i];
                return;
            }

            for (int i = n - 1; i >= 0; i--)
            {
                x[start + i] /= r[i * stride + i];
                AddScaled(-x[start + i], r, i * stride, x, start, i);
            }
        });

    // The first rows of each column, or the column followed by zeros.
    private static double[] Resize(double[] x, int rows, int newRows, int columns)
    {
        var result = new double[newRows * columns];
        for (int c = 0; c < columns; c++) Array.Copy(x, c * rows, result, c * newRows, Math.Min(rows, newRows));
        return result;
    }

    private static void SquaredResiduals(double[] a, double[] b, int index, double[] x, Problem size, double[] squares)
    {
        for (int i = 0; i < size.M; i++)
            for (int c = 0; c < size.Columns; c++)
            {
                double difference = b[(index * size.M + i) * size.Columns + c]
                    - Dot(a, (index * size.M + i) * size.N, x, c * size.N, size.N);
                squares[index * size.Columns + c] += difference * difference;
            }
    }

    private static double[] ByColumn(double[] source, int index, int rows, int columns)
    {
        var result = new double[rows * columns];
        int start = index * rows * columns;
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < columns; j++) result[j * rows + i] = source[start + i * columns + j];
        return result;
    }

    private static double[] ToDoubles<T>(Tensor<T> source, string name) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var data = ReadOnlyKernelArray.Of(source.ReadFlattened());
        var result = new double[source.Length];
        for (int i = 0; i < result.Length; i++)
        {
            result[i] = LinalgBackward.ToD(data[i]);
            if (double.IsNaN(result[i]) || double.IsInfinity(result[i]))
                throw new ArgumentException("Linalg.Lstsq needs finite numbers, and its input contains NaN or infinity.", name);
        }

        return result;
    }

    private static double Rounding<T>() => LinalgBackward.Rounding<T>();

    // True when b holds one vector for each matrix.
    private static bool Check<T>(Tensor<T> a, Tensor<T> b, out Problem size, out int[] batchShape)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (a.Rank < 2) throw new ArgumentException("Linalg.Lstsq needs a matrix, or a batch of them.", nameof(a));
        int m = a.Shape[a.Rank - 2], n = a.Shape[a.Rank - 1];
        batchShape = a.Shape.ToArray().Take(a.Rank - 2).ToArray();
        int[] shape = b.Shape.ToArray();
        bool vector = b.Rank == a.Rank - 1;
        if ((!vector && b.Rank != a.Rank) || !shape.Take(a.Rank - 1).SequenceEqual(batchShape.Concat(new[] { m })))
            throw new ArgumentException(
                $"b of shape [{string.Join(", ", shape)}] does not fit a of shape [{string.Join(", ", a.Shape.ToArray())}]: it needs " +
                $"the same batch and {m} rows.", nameof(b));
        size = new Problem(m, n, vector ? 1 : shape[shape.Length - 1]);
        return vector;
    }

    private static int[] Append(int[] shape, params int[] more) => shape.Concat(more).ToArray();
}
