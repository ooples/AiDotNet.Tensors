using System;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// torch.linalg / torch functions over the existing decompositions: logdet, the Cholesky solve and inverse, the LU
/// unpacking, and the LAPACK-style Householder pair geqrf / ormqr. Matrices are the last two axes; leading axes batch.
/// </summary>
public static partial class Linalg
{
    /// <summary>log(det(A)): NaN where the determinant is negative, -∞ where it is zero (<c>torch.logdet</c>).</summary>
    public static Tensor<T> Logdet<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => AiDotNetEngine.Current.TensorLog(Det(input));

    /// <summary>
    /// Solves A·X = B given A's Cholesky factor (<c>torch.cholesky_solve</c>): A = L·Lᵀ for the lower factor, or Uᵀ·U
    /// when <paramref name="upper"/>.
    /// </summary>
    public static Tensor<T> CholeskySolve<T>(Tensor<T> b, Tensor<T> factor, bool upper = false)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (b == null) throw new ArgumentNullException(nameof(b));
        if (factor == null) throw new ArgumentNullException(nameof(factor));
        var transposed = TransposeMatrices(factor);
        // Lower: L·y = b, then Lᵀ·x = y. Upper: Uᵀ·y = b, then U·x = y.
        var y = SolveTriangular(upper ? transposed : factor, b, upper: false);
        return SolveTriangular(upper ? factor : transposed, y, upper: true);
    }

    /// <summary>A⁻¹ given A's Cholesky factor (<c>torch.cholesky_inverse</c>).</summary>
    public static Tensor<T> CholeskyInverse<T>(Tensor<T> factor, bool upper = false)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (factor == null) throw new ArgumentNullException(nameof(factor));
        Tensor<T> inverse;
        // One tape entry for the whole op, whichever path computes it: the device and BLAS paths produce a fresh tensor
        // with no edge to the factor, and the fallback's own ops must not add a second gradient.
        using (new NoGradScope<T>())
            inverse = CholeskyInverseUnrecorded(factor, upper);
        DifferentiableOps.RecordUnary("Linalg.CholeskyInverse", inverse, factor, LinalgBackward.CholeskyInverseBackward<T>(),
            savedState: new object[] { upper });
        return inverse;
    }

    private static Tensor<T> CholeskyInverseUnrecorded<T>(Tensor<T> factor, bool upper)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (typeof(T) == typeof(float) && AiDotNetEngine.Current.TryGet<DirectGpuTensorEngine>(out var gpu)
            && gpu.TryGpuCholeskyInverse((Tensor<float>)(object)factor, upper) is { } onDevice)
            return (Tensor<T>)(object)onDevice;
        if ((typeof(T) == typeof(float) || typeof(T) == typeof(double)) && factor.Rank >= 2
            && factor.Shape[factor.Rank - 1] == factor.Shape[factor.Rank - 2])
            return CholeskyInverseBlas(factor, upper);
        return CholeskySolve(Identity<T>(factor), factor, upper);
    }

    // A⁻¹ = Mᵀ·M with M = L⁻¹ for the lower factor (an upper factor U is Lᵀ), as LAPACK potri. M is inverted recursively
    // (trtri): ~n³/3 flops, nearly all of them in GEMMs, where a triangular solve against the identity spent n³ in the
    // solver's scalar diagonal blocks. The product is symmetric: one SYRK on the lower triangle (~n³ flops) mirrored,
    // instead of a GEMM's 2n³.
    private const int CholeskyInverseBlock = 64;

    private static Tensor<T> CholeskyInverseBlas<T>(Tensor<T> factor, bool upper)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var ops = MathHelper.GetNumericOperations<T>();
        T one = ops.One, zero = ops.Zero;
        int n = factor.Shape[factor.Rank - 1], matrix = n * n;
        var source = ReadOnlyKernelArray.Of(factor.ReadFlattened());
        var result = new Tensor<T>(factor.Shape.ToArray());
        using var resultLease = result.LeaseArray();
        var output = resultLease.Array;
        var lower = upper ? new T[matrix] : null;
        var inverse = new T[matrix];
        for (int start = 0; start < factor.Length; start += matrix)
        {
            ReadOnlySpan<T> l;
            if (lower is null)
            {
                l = new ReadOnlySpan<T>(source, start, matrix);
            }
            else
            {
                for (int i = 0; i < n; i++)
                    for (int j = 0; j <= i; j++)
                        lower[i * n + j] = source[start + j * n + i];
                l = lower;
            }
            Array.Clear(inverse, 0, matrix);
            InvertLowerTriangular(l, n, inverse, n, n);
            var c = new Span<T>(output, start, matrix);
            Engines.BlasManaged.BlasManaged.Syrk(Engines.BlasManaged.Uplo.Lower, true, n, n, one, inverse, n, zero, c, n);
            for (int i = 0; i < n; i++)
                for (int j = i + 1; j < n; j++)
                    c[i * n + j] = c[j * n + i];
        }
        return result;
    }

    // M = L⁻¹ for an n×n lower-triangular L (row-major, leading dimensions ld / ldm); writes M's lower triangle and
    // leaves its strict upper triangle as it was (zero). [L11 0; L21 L22]⁻¹ = [M11 0; -M22·L21·M11 M22]. float and
    // double only (the element types CholeskyInverseBlas serves).
    internal static void InvertLowerTriangular<T>(ReadOnlySpan<T> l, int ld, Span<T> m, int ldm, int n) where T : unmanaged
    {
        if (n <= CholeskyInverseBlock)
        {
            if (typeof(T) == typeof(float))
                InvertLowerTriangularBlock(MemoryMarshal.Cast<T, float>(l), ld, MemoryMarshal.Cast<T, float>(m), ldm, n);
            else
                InvertLowerTriangularBlock(MemoryMarshal.Cast<T, double>(l), ld, MemoryMarshal.Cast<T, double>(m), ldm, n);
            return;
        }
        int n1 = (n / 2 + CholeskyInverseBlock - 1) / CholeskyInverseBlock * CholeskyInverseBlock, n2 = n - n1;
        InvertLowerTriangular(l, ld, m, ldm, n1);
        InvertLowerTriangular(l.Slice(n1 * ld + n1), ld, m.Slice(n1 * ldm + n1), ldm, n2);
        // M21 = -M22·(L21·M11)
        var product = new T[n2 * n1];
        Engines.BlasManaged.BlasManaged.Gemm<T>(l.Slice(n1 * ld), ld, false, m, ldm, false, product, n1, n2, n1, n1);
        var m21 = m.Slice(n1 * ldm);
        Engines.BlasManaged.BlasManaged.Gemm<T>(m.Slice(n1 * ldm + n1), ldm, false, product, n1, false, m21, ldm, n2, n1, n2);
        for (int i = 0; i < n2; i++)
        {
            if (typeof(T) == typeof(float))
                Negate(MemoryMarshal.Cast<T, float>(m21.Slice(i * ldm, n1)));
            else
                Negate(MemoryMarshal.Cast<T, double>(m21.Slice(i * ldm, n1)));
        }
    }

    private static void Negate(Span<float> values)
    {
        for (int i = 0; i < values.Length; i++) values[i] = -values[i];
    }

    private static void Negate(Span<double> values)
    {
        for (int i = 0; i < values.Length; i++) values[i] = -values[i];
    }

    // Forward substitution against the identity, one column of M at a time (accumulated in double).
    private static void InvertLowerTriangularBlock(ReadOnlySpan<float> l, int ld, Span<float> m, int ldm, int n)
    {
        for (int j = 0; j < n; j++)
        {
            m[j * ldm + j] = 1f / l[j * ld + j];
            for (int i = j + 1; i < n; i++)
            {
                double sum = 0;
                for (int k = j; k < i; k++) sum += (double)l[i * ld + k] * m[k * ldm + j];
                m[i * ldm + j] = (float)(-sum / l[i * ld + i]);
            }
        }
    }

    private static void InvertLowerTriangularBlock(ReadOnlySpan<double> l, int ld, Span<double> m, int ldm, int n)
    {
        for (int j = 0; j < n; j++)
        {
            m[j * ldm + j] = 1.0 / l[j * ld + j];
            for (int i = j + 1; i < n; i++)
            {
                double sum = 0;
                for (int k = j; k < i; k++) sum += l[i * ld + k] * m[k * ldm + j];
                m[i * ldm + j] = -sum / l[i * ld + i];
            }
        }
    }

    // The [..., n, n] identity matching a [..., n, n] tensor.
    private static Tensor<T> Identity<T>(Tensor<T> like)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int n = like.Shape[like.Rank - 1];
        var identity = new Tensor<T>(like.Shape.ToArray());
        using var spanLease = identity.LeaseWritable();
        var span = spanLease.Span;
        for (int start = 0; start < span.Length; start += n * n)
            for (int i = 0; i < n; i++) span[start + i * n + i] = ops.One;
        return identity;
    }

    private static Tensor<T> TransposeMatrices<T>(Tensor<T> t)
    {
        var perm = new int[t.Rank];
        for (int i = 0; i < perm.Length; i++) perm[i] = i;
        perm[t.Rank - 1] = t.Rank - 2;
        perm[t.Rank - 2] = t.Rank - 1;
        return AiDotNetEngine.Current.TensorPermute(t, perm);
    }

    /// <summary>
    /// (P, L, U) from a factorization in <see cref="LuFactor{T}"/>'s packed form (<c>torch.lu_unpack</c>), so that
    /// A = P·L·U. The pivots are LuFactor's 0-based row swaps (PyTorch's are 1-based).
    /// </summary>
    public static (Tensor<T> P, Tensor<T> L, Tensor<T> U) LuUnpack<T>(Tensor<T> lu, Tensor<int> pivots)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (lu == null) throw new ArgumentNullException(nameof(lu));
        if (pivots == null) throw new ArgumentNullException(nameof(pivots));
        var ops = MathHelper.GetNumericOperations<T>();
        int m = lu.Shape[lu.Rank - 2], n = lu.Shape[lu.Rank - 1], k = Math.Min(m, n);
        int batch = lu.Length / (m * n);
        var lead = System.Linq.Enumerable.ToArray(System.Linq.Enumerable.Take(lu.Shape.ToArray(), lu.Rank - 2));
        var source = (lu.IsContiguous ? lu : lu.Contiguous()).AsSpan().ToArray();
        var piv = (pivots.IsContiguous ? pivots : pivots.Contiguous()).AsSpan().ToArray();
        var p = new Tensor<T>([.. lead, m, m]);
        var l = new Tensor<T>([.. lead, m, k]);
        var u = new Tensor<T>([.. lead, k, n]);
        using var psLease = p.LeaseWritable();
        var ps = psLease.Span;
        using var lsLease = l.LeaseWritable();
        var ls = lsLease.Span;
        using var usLease = u.LeaseWritable();
        var us = usLease.Span;
        for (int b = 0; b < batch; b++)
        {
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                {
                    var v = source[b * m * n + i * n + j];
                    if (j < k && i > j) ls[b * m * k + i * k + j] = v;
                    if (i < k && j >= i) us[b * k * n + i * n + j] = v;
                }
            for (int i = 0; i < k; i++) ls[b * m * k + i * k + i] = ops.One;
            // Apply the row swaps to the identity, then P is its transpose (A = P·L·U).
            var order = new int[m];
            for (int i = 0; i < m; i++) order[i] = i;
            for (int i = 0; i < k; i++)
            {
                int swap = piv[b * k + i];
                (order[i], order[swap]) = (order[swap], order[i]);
            }
            for (int i = 0; i < m; i++) ps[b * m * m + order[i] * m + i] = ops.One;
        }
        return (p, l, u);
    }

    /// <summary>
    /// Householder QR in LAPACK's packed form (<c>torch.geqrf</c>): R on and above the diagonal, the Householder
    /// vectors (implicit unit head) below it, and their scaling factors τ, so that Q = H₀·H₁·…·Hₖ₋₁ with
    /// Hᵢ = I - τᵢ·vᵢ·vᵢᵀ.
    /// </summary>
    public static (Tensor<T> A, Tensor<T> Tau) Geqrf<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (input == null) throw new ArgumentNullException(nameof(input));
        var ops = MathHelper.GetNumericOperations<T>();
        int m = input.Shape[input.Rank - 2], n = input.Shape[input.Rank - 1], k = Math.Min(m, n);
        int batch = input.Length / (m * n);
        var a = ToDoubles(input);
        var tau = new double[batch * k];
        for (int b = 0; b < batch; b++)
        {
            int o = b * m * n;
            for (int j = 0; j < k; j++)
            {
                double norm = 0;
                for (int i = j; i < m; i++) norm += a[o + i * n + j] * a[o + i * n + j];
                norm = Math.Sqrt(norm);
                double alpha = a[o + j * n + j];
                if (norm == 0) continue;
                double beta = alpha >= 0 ? -norm : norm;
                double scale = 1 / (alpha - beta);
                for (int i = j + 1; i < m; i++) a[o + i * n + j] *= scale;
                double t = (beta - alpha) / beta;
                tau[b * k + j] = t;
                a[o + j * n + j] = beta;
                // A[j:, j+1:] -= τ·v·(vᵀ·A[j:, j+1:]), v = (1, a[j+1:, j]).
                for (int c = j + 1; c < n; c++)
                {
                    double dot = a[o + j * n + c];
                    for (int i = j + 1; i < m; i++) dot += a[o + i * n + j] * a[o + i * n + c];
                    dot *= t;
                    a[o + j * n + c] -= dot;
                    for (int i = j + 1; i < m; i++) a[o + i * n + c] -= dot * a[o + i * n + j];
                }
            }
        }
        var shape = input.Shape.ToArray();
        var tauShape = System.Linq.Enumerable.ToArray(System.Linq.Enumerable.Take(shape, input.Rank - 2));
        return (FromDoubles<T>(a, shape), FromDoubles<T>(tau, [.. tauShape, k]));
    }

    /// <summary>
    /// Multiplies <paramref name="other"/> by Q (or Qᵀ) from <see cref="Geqrf{T}"/>'s output, on the left or right
    /// (<c>torch.ormqr</c>).
    /// </summary>
    public static Tensor<T> Ormqr<T>(Tensor<T> a, Tensor<T> tau, Tensor<T> other, bool left = true, bool transpose = false)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (a == null) throw new ArgumentNullException(nameof(a));
        if (tau == null) throw new ArgumentNullException(nameof(tau));
        if (other == null) throw new ArgumentNullException(nameof(other));
        // torch.ormqr's shape contract: matching batch dimensions, Q's order m matching other's multiplied side,
        // and k ≤ min(m, n) reflectors.
        if (a.Rank < 2 || other.Rank != a.Rank || tau.Rank != a.Rank - 1)
            throw new ArgumentException($"ormqr needs a and other of the same rank ≥ 2 and tau one rank lower; got {a.Rank}, {other.Rank} and {tau.Rank}.");
        for (int axis = 0; axis < a.Rank - 2; axis++)
            if (other.Shape[axis] != a.Shape[axis] || tau.Shape[axis] != a.Shape[axis])
                throw new ArgumentException("a, tau and other must have the same batch dimensions.");
        int m = a.Shape[a.Rank - 2], n = a.Shape[a.Rank - 1], k = tau.Shape[tau.Rank - 1];
        int rows = other.Shape[other.Rank - 2], cols = other.Shape[other.Rank - 1];
        if ((left ? rows : cols) != m)
            throw new ArgumentException($"Q is {m}x{m}, but other's {(left ? "rows" : "columns")} number {(left ? rows : cols)}.", nameof(other));
        if (k > Math.Min(m, n)) throw new ArgumentException($"tau holds {k} reflectors, more than min(m, n) = {Math.Min(m, n)}.", nameof(tau));
        int batch = rows * cols == 0 ? 0 : other.Length / (rows * cols);
        var av = ToDoubles(a);
        var tv = ToDoubles(tau);
        var c = ToDoubles(other);
        for (int b = 0; b < batch; b++)
        {
            int ao = b * m * n, co = b * rows * cols;
            // Q·C applies H_{k-1} first; Qᵀ·C applies H₀ first; on the right the orders flip.
            bool forward = left == transpose;
            for (int step = 0; step < k; step++)
            {
                int j = forward ? step : k - 1 - step;
                double t = tv[b * k + j];
                if (t == 0) continue;
                double V(int i) => i == j ? 1 : i > j ? av[ao + i * n + j] : 0;
                if (left)
                {
                    for (int col = 0; col < cols; col++)
                    {
                        double dot = 0;
                        for (int i = j; i < rows; i++) dot += V(i) * c[co + i * cols + col];
                        dot *= t;
                        for (int i = j; i < rows; i++) c[co + i * cols + col] -= dot * V(i);
                    }
                }
                else
                {
                    for (int row = 0; row < rows; row++)
                    {
                        double dot = 0;
                        for (int i = j; i < cols; i++) dot += c[co + row * cols + i] * V(i);
                        dot *= t;
                        for (int i = j; i < cols; i++) c[co + row * cols + i] -= dot * V(i);
                    }
                }
            }
        }
        return FromDoubles<T>(c, other.Shape.ToArray());
    }

    private static double[] ToDoubles<T>(Tensor<T> t)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var span = (t.IsContiguous ? t : t.Contiguous()).AsSpan();
        var result = new double[span.Length];
        for (int i = 0; i < span.Length; i++) result[i] = ops.ToDouble(span[i]);
        return result;
    }

    private static Tensor<T> FromDoubles<T>(double[] values, int[] shape)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var result = new Tensor<T>(shape);
        using var spanLease = result.LeaseWritable();
        var span = spanLease.Span;
        for (int i = 0; i < values.Length; i++) span[i] = ops.FromDouble(values[i]);
        return result;
    }
}
