using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;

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
        if (GraphMode.IsActive)
        {
            var (b0, factor0, upper0) = (b, factor, upper);
            if (Traced("Linalg.CholeskySolve", _ => CholeskySolve(b0, factor0, upper0), out var traced, b0, factor0)) return traced;
        }

        var solution = CholeskySolveCore(Computed(b), Computed(factor), upper);
        NoteOutsideTrace("Linalg.CholeskySolve", solution, b, factor);
        if (DifferentiableOps.IsRecording<T>())
            DifferentiableOps.RecordBinary("Linalg.CholeskySolve", solution, b, factor, LinalgBackward.FirstOrder("Linalg.CholeskySolve", LinalgBackward.CholeskySolveBackward<T>(upper)));
        return solution;
    }

    private static Tensor<T> CholeskySolveCore<T>(Tensor<T> b, Tensor<T> factor, bool upper)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        using var noGradient = new NoGradScope<T>();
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
        if (GraphMode.IsActive)
        {
            var (factor0, upper0) = (factor, upper);
            if (Traced("Linalg.CholeskyInverse", _ => CholeskyInverse(factor0, upper0), out var traced, factor0)) return traced;
        }

        if (factor == null) throw new ArgumentNullException(nameof(factor));
        Tensor<T> inverse;
        // One tape entry for the whole op, whichever path computes it: the device and BLAS paths produce a fresh tensor
        // with no edge to the factor, and the fallback's own ops must not add a second gradient.
        using (new NoGradScope<T>())
            inverse = CholeskyInverseUnrecorded(Computed(factor), upper);
        NoteOutsideTrace("Linalg.CholeskyInverse", inverse, factor);
        DifferentiableOps.RecordUnary("Linalg.CholeskyInverse", inverse, factor, LinalgBackward.FirstOrder("Linalg.CholeskyInverse", LinalgBackward.CholeskyInverseBackward<T>()),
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
        T[]? lower = upper ? ArrayPool<T>.Shared.Rent(matrix) : null;
        T[] inverse = ArrayPool<T>.Shared.Rent(matrix);
        try
        {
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
                    l = new ReadOnlySpan<T>(lower, 0, matrix);
                }
                Array.Clear(inverse, 0, matrix);
                InvertLowerTriangular(l, n, new Span<T>(inverse, 0, matrix), n, n);
                var c = new Span<T>(output, start, matrix);
                Engines.BlasManaged.BlasManaged.Syrk(Engines.BlasManaged.Uplo.Lower, true, n, n, one, new ReadOnlySpan<T>(inverse, 0, matrix), n, zero, c, n);
                for (int i = 0; i < n; i++)
                    for (int j = i + 1; j < n; j++)
                        c[i * n + j] = c[j * n + i];
            }
            return result;
        }
        finally
        {
            if (lower is not null) ArrayPool<T>.Shared.Return(lower);
            ArrayPool<T>.Shared.Return(inverse);
        }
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
        int prodLen = n2 * n1;
        T[] product = ArrayPool<T>.Shared.Rent(prodLen);
        try
        {
            var prodSpan = new Span<T>(product, 0, prodLen);
            Engines.BlasManaged.BlasManaged.Gemm<T>(l.Slice(n1 * ld), ld, false, m, ldm, false, prodSpan, n1, n2, n1, n1);
            var m21 = m.Slice(n1 * ldm);
            Engines.BlasManaged.BlasManaged.Gemm<T>(m.Slice(n1 * ldm + n1), ldm, false, prodSpan, n1, false, m21, ldm, n2, n1, n2);
            for (int i = 0; i < n2; i++)
            {
                if (typeof(T) == typeof(float))
                    Negate(MemoryMarshal.Cast<T, float>(m21.Slice(i * ldm, n1)));
                else
                    Negate(MemoryMarshal.Cast<T, double>(m21.Slice(i * ldm, n1)));
            }
        }
        finally
        {
            ArrayPool<T>.Shared.Return(product);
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
        if (GraphMode.IsActive)
        {
            var (input0, pivots0) = (lu, pivots);
            if (Traced("Linalg.LuUnpack", engine =>
                {
                    var (p0, l0, u0) = LuUnpack(input0, pivots0);
                    return Packed(engine, p0, l0, u0);
                }, out var traced, input0))
            {
                int offset = 0;
                int m = input0.Shape[input0.Rank - 2], n = input0.Shape[input0.Rank - 1], k = Math.Min(m, n);
                return (Next(traced, ref offset, Like(input0, m, m)), Next(traced, ref offset, Like(input0, m, k)), Next(traced, ref offset, Like(input0, k, n)));
            }
        }

        var (p, l, u) = LuUnpackCore(Computed(lu), Computed(pivots));
        // The order of the rows stays the same for small changes.
        RecordWhereItExists("Linalg.LuUnpack", l, lu, LinalgBackward.LuPartBackward<T>(lower: true));
        RecordWhereItExists("Linalg.LuUnpack", u, lu, LinalgBackward.LuPartBackward<T>(lower: false));
        return (p, l, u);
    }

    private static (Tensor<T> P, Tensor<T> L, Tensor<T> U) LuUnpackCore<T>(Tensor<T> lu, Tensor<int> pivots)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (lu == null) throw new ArgumentNullException(nameof(lu));
        if (pivots == null) throw new ArgumentNullException(nameof(pivots));
        var ops = MathHelper.GetNumericOperations<T>();
        int m = lu.Shape[lu.Rank - 2], n = lu.Shape[lu.Rank - 1], k = Math.Min(m, n);
        int batch = lu.Length / (m * n);
        int leadRank = lu.Rank - 2;
        var pShape = new int[lu.Rank];
        var lShape = new int[lu.Rank];
        var uShape = new int[lu.Rank];
        for (int d = 0; d < leadRank; d++) { pShape[d] = lu._shape[d]; lShape[d] = lu._shape[d]; uShape[d] = lu._shape[d]; }
        pShape[leadRank] = m; pShape[leadRank + 1] = m;
        lShape[leadRank] = m; lShape[leadRank + 1] = k;
        uShape[leadRank] = k; uShape[leadRank + 1] = n;

        var luContig = lu.IsContiguous ? lu : lu.Contiguous();
        var pivContig = pivots.IsContiguous ? pivots : pivots.Contiguous();
        using var srcLease = luContig.Lease();
        using var pivLease = pivContig.Lease();
        var source = srcLease.Span;
        var piv = pivLease.Span;
        var p = new Tensor<T>(pShape);
        var l = new Tensor<T>(lShape);
        var u = new Tensor<T>(uShape);
        using var psLease = p.LeaseWritable();
        var ps = psLease.Span;
        using var lsLease = l.LeaseWritable();
        var ls = lsLease.Span;
        using var usLease = u.LeaseWritable();
        var us = usLease.Span;
        T one = ops.One;
        int[] order = ArrayPool<int>.Shared.Rent(m);
        try
        {
            for (int b = 0; b < batch; b++)
            {
                int srcBase = b * m * n;
                int lBase = b * m * k;
                int uBase = b * k * n;
                for (int i = 0; i < m; i++)
                {
                    int srcRow = srcBase + i * n;
                    int lRow = lBase + i * k;
                    int jLim = Math.Min(i, k);
                    for (int j = 0; j < jLim; j++) ls[lRow + j] = source[srcRow + j];
                    if (i < k)
                    {
                        ls[lRow + i] = one;
                        int uRow = uBase + i * n;
                        for (int j = i; j < n; j++) us[uRow + j] = source[srcRow + j];
                    }
                }
                for (int i = 0; i < m; i++) order[i] = i;
                int pivBase = b * k;
                for (int i = 0; i < k; i++)
                {
                    int swap = piv[pivBase + i];
                    (order[i], order[swap]) = (order[swap], order[i]);
                }
                int pBase = b * m * m;
                for (int i = 0; i < m; i++) ps[pBase + order[i] * m + i] = one;
            }
            return (p, l, u);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
        }
    }

    /// <summary>
    /// Householder QR in LAPACK's packed form (<c>torch.geqrf</c>): R on and above the diagonal, the Householder
    /// vectors (implicit unit head) below it, and their scaling factors τ, so that Q = H₀·H₁·…·Hₖ₋₁ with
    /// Hᵢ = I - τᵢ·vᵢ·vᵢᵀ.
    /// </summary>
    public static (Tensor<T> A, Tensor<T> Tau) Geqrf<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var input0 = input;
            if (TracedWithoutGradient("Linalg.Geqrf", engine =>
                {
                    var (a, tau) = Geqrf(input0);
                    return Packed(engine, a, tau);
                }, out var traced, input0))
            {
                int offset = 0;
                int m = input0.Shape[input0.Rank - 2], n = input0.Shape[input0.Rank - 1], k = Math.Min(m, n);
                return (Next(traced, ref offset, Like(input0, m, n)), Next(traced, ref offset, Like(input0, k)));
            }
        }

        return WithoutGradient("Linalg.Geqrf", GeqrfCore(Computed(input)), input);
    }

    private static (Tensor<T> A, Tensor<T> Tau) GeqrfCore<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (input == null) throw new ArgumentNullException(nameof(input));
        int m = input.Shape[input.Rank - 2], n = input.Shape[input.Rank - 1], k = Math.Min(m, n);
        int batch = input.Length / (m * n);
        int aLen = input.Length;
        int tauLen = batch * k;
        double[] a = ArrayPool<double>.Shared.Rent(aLen > 0 ? aLen : 1);
        double[] tau = ArrayPool<double>.Shared.Rent(tauLen > 0 ? tauLen : 1);
        try
        {
            ToDoublesInto(input, a);
            Array.Clear(tau, 0, tauLen);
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
            var shape = (int[])input._shape.Clone();
            var tauShape = new int[input.Rank - 1];
            for (int d = 0; d < input.Rank - 2; d++) tauShape[d] = input._shape[d];
            tauShape[input.Rank - 2] = k;
            return (FromDoublesCount<T>(a, aLen, shape), FromDoublesCount<T>(tau, tauLen, tauShape));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(a);
            ArrayPool<double>.Shared.Return(tau);
        }
    }

    /// <summary>
    /// Multiplies <paramref name="other"/> by Q (or Qᵀ) from <see cref="Geqrf{T}"/>'s output, on the left or right
    /// (<c>torch.ormqr</c>).
    /// </summary>
    public static Tensor<T> Ormqr<T>(Tensor<T> a, Tensor<T> tau, Tensor<T> other, bool left = true, bool transpose = false)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (a0, tau0, other0, left0, transpose0) = (a, tau, other, left, transpose);
            if (Traced("Linalg.Ormqr", _ => Ormqr(a0, tau0, other0, left0, transpose0), out var traced, a0, tau0, other0)) return traced;
        }

        return WithGradient(
            "Linalg.Ormqr", OrmqrCore(Computed(a), Computed(tau), Computed(other), left, transpose),
            LinalgBackward.OrmqrBackward<T>(left, transpose), a, tau, other);
    }

    private static Tensor<T> OrmqrCore<T>(Tensor<T> a, Tensor<T> tau, Tensor<T> other, bool left, bool transpose)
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
        double[] av = ArrayPool<double>.Shared.Rent(a.Length > 0 ? a.Length : 1);
        double[] tv = ArrayPool<double>.Shared.Rent(tau.Length > 0 ? tau.Length : 1);
        double[] c = ArrayPool<double>.Shared.Rent(other.Length > 0 ? other.Length : 1);
        try
        {
            ToDoublesInto(a, av);
            ToDoublesInto(tau, tv);
            ToDoublesInto(other, c);
            for (int b = 0; b < batch; b++)
            {
                // C Q is the transposed Qᵀ Cᵀ.
                var reflectors = new Reflectors(av.AsSpan(b * m * n, m * n), m, n, tv.AsSpan(b * k, k));
                var block = c.AsSpan(b * rows * cols, rows * cols);
                double[] work = left ? block.ToArray() : Reflectors.Transpose(block, rows, cols);
                reflectors.Apply(work, left ? cols : rows, transpose == left);
                (left ? work : Reflectors.Transpose(work, cols, rows)).AsSpan().CopyTo(block);
            }
            return FromDoublesCount<T>(c, other.Length, (int[])other._shape.Clone());
        }
        finally
        {
            ArrayPool<double>.Shared.Return(av);
            ArrayPool<double>.Shared.Return(tv);
            ArrayPool<double>.Shared.Return(c);
        }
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

    private static void ToDoublesInto<T>(Tensor<T> t, double[] dst) where T : unmanaged
    {
        var srcTensor = t.IsContiguous ? t : t.Contiguous();
        using var lease = srcTensor.Lease();
        var span = lease.Span;
        if (typeof(T) == typeof(float))
        {
            var fs = MemoryMarshal.Cast<T, float>(span);
            for (int i = 0; i < fs.Length; i++) dst[i] = fs[i];
            return;
        }
        if (typeof(T) == typeof(double))
        {
            MemoryMarshal.Cast<T, double>(span).CopyTo(dst);
            return;
        }
        ToDoublesGeneric(span, dst);
    }

    [ScalarKernel("Generic element types convert to double via INumericOperations.")]
    private static void ToDoublesGeneric<T>(ReadOnlySpan<T> span, double[] dst)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        for (int i = 0; i < span.Length; i++) dst[i] = ops.ToDouble(span[i]);
    }

    private static Tensor<T> FromDoublesCount<T>(double[] values, int count, int[] shape) where T : unmanaged
    {
        var result = new Tensor<T>(shape);
        using var lease = result.LeaseWritable();
        var span = lease.Span;
        if (typeof(T) == typeof(float))
        {
            var fs = MemoryMarshal.Cast<T, float>(span);
            for (int i = 0; i < count; i++) fs[i] = (float)values[i];
            return result;
        }
        if (typeof(T) == typeof(double))
        {
            values.AsSpan(0, count).CopyTo(MemoryMarshal.Cast<T, double>(span));
            return result;
        }
        FromDoublesGeneric(values, count, span);
        return result;
    }

    [ScalarKernel("Generic element types convert from double via INumericOperations.")]
    private static void FromDoublesGeneric<T>(double[] values, int count, Span<T> dst)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        for (int i = 0; i < count; i++) dst[i] = ops.FromDouble(values[i]);
    }
}
