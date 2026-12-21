using System;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.LinearAlgebra.Solvers;

/// <summary>
/// Dense linear-system solvers — <see cref="Linalg.Solve"/>,
/// <see cref="Linalg.SolveTriangular"/>, and <see cref="Linalg.Lstsq"/>.
/// </summary>
internal static class LinearSolvers
{
    internal static Tensor<T> Solve<T>(Tensor<T> a, Tensor<T> b)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // Structured-matrix auto-detect: recognise triangular and SPD inputs at
        // the API level and route to specialized kernels (PyTorch's solve is
        // monolithic on LU regardless of structure). Falls through to LU on
        // general matrices. The detection is O(n²) per batch (cheap relative
        // to the O(n³) factorization it replaces); a tolerance of 1e-8 catches
        // true structure without false-positiving on finite-precision noise.
        var structure = DetectStructure(a);
        switch (structure)
        {
            case MatrixStructure.LowerTriangular:
                return SolveTriangularInternal(a, b, upper: false, transpose: false, unitDiagonal: false);
            case MatrixStructure.UpperTriangular:
                return SolveTriangularInternal(a, b, upper: true, transpose: false, unitDiagonal: false);
            case MatrixStructure.SymmetricPositiveDefinite:
                var (factor, info) = Decompositions.CholeskyDecomposition.Compute(a, upper: false);
                // All info entries must be 0 for Cholesky path; otherwise fall through to LU.
                bool cholOk = true;
                var iData = ReadOnlyKernelArray.Of(info.ReadFlattened());
                for (int i = 0; i < info.Length; i++) if (iData[i] != 0) { cholOk = false; break; }
                if (cholOk)
                    return Decompositions.CholeskyDecomposition.Solve(factor, b, upper: false);
                goto default;
            default:
                var (lu, pivots) = LuDecomposition.Factor(a);
                if (!GenericLinalg<T>.HasNaN && typeof(T) != typeof(float) && typeof(T) != typeof(double))
                    ThrowIfSingular(lu);
                return LuDecomposition.Solve(lu, pivots, b);
        }
    }

    private enum MatrixStructure { General, LowerTriangular, UpperTriangular, SymmetricPositiveDefinite }

    /// <summary>
    /// Element types without NaN (decimal) cannot signal a singular system through the solution the
    /// way float/double do, so <see cref="Solve{T}"/> raises instead — the torch.linalg.solve contract.
    /// <see cref="SolveEx{T}"/> reports the same condition through its info tensor without throwing.
    /// </summary>
    private static void ThrowIfSingular<T>(Tensor<T> lu)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        int rank = lu.Rank;
        int n = lu.Shape[rank - 1];
        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= lu.Shape[i];
        using var lease = lu.LeaseArray();
        for (int bi = 0; bi < batch; bi++)
        {
            int status = GenericLinalg<T>.FirstZeroDiagonal(lease.Array, bi * n * n, n);
            if (status != 0)
                throw new ArgumentException(
                    $"Solve: the input matrix is singular (U[{status - 1},{status - 1}] is zero).", nameof(lu));
        }
    }

    private static MatrixStructure DetectStructure<T>(Tensor<T> a)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // Only detects on non-batched 2D for v1 — batched detection would need
        // per-batch classification and we'd route each batch differently, which
        // complicates the single-tensor output guarantee. Batched-structured
        // routing is a natural follow-up.
        if (a.Rank != 2) return MatrixStructure.General;
        int n = a.Shape[0];
        if (a.Shape[1] != n) return MatrixStructure.General;
        if (n < 2) return MatrixStructure.General;

        using var dLease = a.LeaseArray();
        var d = dLease.Array;
        if (typeof(T) != typeof(float) && typeof(T) != typeof(double))
            return DetectStructureGeneric(d, n);

        // The structure only selects a faster kernel, and each specialised kernel reads part of the matrix (a triangular
        // solve one triangle, Cholesky the lower half), so it must be exact: a tolerance let [[1e-9, 1e-9], [1e-9, 2e-9]]
        // take the upper-triangular solve and drop the lower coefficient. Exact comparison also never subtracts, so a
        // skew pair [M, -M] near the type's maximum classifies instead of overflowing.
        bool upperTri = true;
        bool lowerTri = true;
        bool symmetric = true;
        for (int i = 0; i < n && (upperTri || lowerTri || symmetric); i++)
        {
            int rowI = i * n;
            for (int j = i + 1; j < n; j++)
            {
                double upperVal = ToDouble(d[rowI + j]);
                double lowerVal = ToDouble(d[j * n + i]);
                if (lowerVal != 0.0) upperTri = false;
                if (upperVal != 0.0) lowerTri = false;
                if (upperVal != lowerVal) symmetric = false;
                if (!upperTri && !lowerTri && !symmetric) break;
            }
        }

        if (upperTri) return MatrixStructure.UpperTriangular;
        if (lowerTri) return MatrixStructure.LowerTriangular;
        if (symmetric)
        {
            // SPD check: all diagonals positive is a necessary but not sufficient
            // condition; the Cholesky path itself detects definiteness via info.
            for (int i = 0; i < n; i++)
                if (ToDouble(d[i * n + i]) <= 0) return MatrixStructure.General;
            return MatrixStructure.SymmetricPositiveDefinite;
        }
        return MatrixStructure.General;
    }

    // Same exact classification as DetectStructure, evaluated in T for decimal / Half / BFloat16 (no subtraction, so
    // decimal.MaxValue entries cannot overflow it).
    private static MatrixStructure DetectStructureGeneric<T>(T[] d, int n)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (!GenericLinalg<T>.IsSupported) return MatrixStructure.General;
        bool upperTri = true, lowerTri = true, symmetric = true;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
            {
                Real<T> v = d[i * n + j];
                if (i > j && v != Real<T>.Zero) upperTri = false;
                if (i < j && v != Real<T>.Zero) lowerTri = false;
                if (i != j && v != (Real<T>)d[j * n + i]) symmetric = false;
            }
        if (upperTri) return MatrixStructure.UpperTriangular;
        if (lowerTri) return MatrixStructure.LowerTriangular;
        if (!symmetric) return MatrixStructure.General;
        for (int i = 0; i < n; i++)
            if (((Real<T>)d[i * n + i]) <= Real<T>.Zero) return MatrixStructure.General;
        return MatrixStructure.SymmetricPositiveDefinite;
    }

    internal static (Tensor<T> Solution, Tensor<int> Info) SolveEx<T>(Tensor<T> a, Tensor<T> b)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var (lu, pivots) = LuDecomposition.Factor(a);
        var x = LuDecomposition.Solve(lu, pivots, b);

        // Info encodes per-batch singularity: 0 = success, k = zero pivot at row k-1.
        int rank = a.Rank;
        int n = a.Shape[rank - 1];
        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= a.Shape[i];
        var infoShape = rank > 2
            ? CopyPrefix(a._shape, rank - 2)
            : new[] { 1 };
        var info = new Tensor<int>(infoShape);
        using var luDataLease = lu.LeaseArray();
        var luData = luDataLease.Array;
        using var iDataLease = info.LeaseArray();
        var iData = iDataLease.Array;
        for (int bi = 0; bi < batch; bi++)
        {
            int status = 0;
            if (typeof(T) != typeof(float) && typeof(T) != typeof(double))
            {
                status = GenericLinalg<T>.FirstZeroDiagonal(luData, bi * n * n, n);
            }
            else
            {
                for (int k = 0; k < n; k++)
                {
                    double diag = ToDouble(luData[bi * n * n + k * n + k]);
                    if (diag == 0.0) { status = k + 1; break; }
                }
            }
            iData[bi] = status;
        }
        return (x, info);
    }

    internal static Tensor<T> SolveTriangular<T>(Tensor<T> a, Tensor<T> b, bool upper, bool unitDiagonal)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => SolveTriangularInternal(a, b, upper, transpose: false, unitDiagonal);

    /// <summary>
    /// Internal entry point that also handles transposition (needed by Cholesky's
    /// two-phase solve: <c>L·y = b</c> then <c>Lᵀ·x = y</c>).
    /// </summary>
    internal static Tensor<T> SolveTriangularInternal<T>(
        Tensor<T> a, Tensor<T> b, bool upper, bool transpose, bool unitDiagonal)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        int rank = a.Rank;
        int n = a.Shape[rank - 1];
        if (a.Shape[rank - 2] != n) throw new ArgumentException("Triangular solve needs square A.");

        bool bIsVector = b.Rank == a.Rank - 1;
        int nrhs = bIsVector ? 1 : b.Shape[b.Rank - 1];

        var x = new Tensor<T>((int[])b._shape.Clone());
        Array.Copy(ReadOnlyKernelArray.Of(b.ReadFlattened()), x.GetDataArray(), b.Length);

        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= a.Shape[i];

        using var aDataLease = a.LeaseArray();
        var aData = aDataLease.Array;
        using var xDataLease = x.LeaseArray();
        var xData = xDataLease.Array;
        int aStride = n * n;
        int xStride = bIsVector ? n : n * nrhs;

        // Fast path: route FP32/FP64 to the managed BLAS Trsm kernel (#379).
        // Triangular solve is always Left side with alpha = 1. The blocked Trsm
        // reuses the GEMM macrokernel for trailing updates on large systems.
        bool useBlas = (typeof(T) == typeof(double) || typeof(T) == typeof(float));
        if (useBlas)
        {
            var trsmUplo = upper ? AiDotNet.Tensors.Engines.BlasManaged.Uplo.Upper
                                 : AiDotNet.Tensors.Engines.BlasManaged.Uplo.Lower;
            var trsmDiag = unitDiagonal ? AiDotNet.Tensors.Engines.BlasManaged.Diag.Unit
                                        : AiDotNet.Tensors.Engines.BlasManaged.Diag.NonUnit;
            var one = Helpers.MathHelper.GetNumericOperations<T>().One;
            for (int bi = 0; bi < batch; bi++)
            {
                var aSlice = new ReadOnlySpan<T>(aData, bi * aStride, n * n);
                var xSlice = new Span<T>(xData, bi * xStride, xStride);
                AiDotNet.Tensors.Engines.BlasManaged.BlasManaged.Trsm<T>(
                    AiDotNet.Tensors.Engines.BlasManaged.Side.Left,
                    trsmUplo, transpose, trsmDiag,
                    n, nrhs, one,
                    aSlice, n, xSlice, nrhs);
            }
            return x;
        }

        for (int bi = 0; bi < batch; bi++)
        {
            TriangularSolveSingle(
                aData, bi * aStride,
                xData, bi * xStride,
                n, nrhs, upper, transpose, unitDiagonal);
        }

        return x;
    }

    internal static (Tensor<T> Solution, Tensor<T> Residuals, Tensor<int> Rank, Tensor<T> SingularValues)
        Lstsq<T>(Tensor<T> a, Tensor<T> b, double? rcond, string driver)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // Driver selection (Issue #211 moat #3 — "Algorithm-aware autotune"):
        //
        // The four LAPACK driver names (gels / gelsy / gelsd / gelss) are
        // accepted at the API level. A managed QR-based path handles all four
        // today with identical numerics; the driver-string is routed through
        // <see cref="AutoLstsqDriver"/> which picks a recommended variant
        // based on (m, n, rank-hint, dtype). When we later ship specialized
        // kernels for each driver, the routing hook is already in place —
        // no call-site changes required.
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (driver != "gels" && driver != "gelsy" && driver != "gelsd" && driver != "gelss")
            throw new ArgumentException($"Unknown Lstsq driver '{driver}'.", nameof(driver));
        driver = AutoLstsqDriver(a, b, driver);

        int rank = a.Rank;
        int m = a.Shape[rank - 2];
        int n = a.Shape[rank - 1];
        bool bIsVector = b.Rank == a.Rank - 1;
        int nrhs = bIsVector ? 1 : b.Shape[b.Rank - 1];

        Tensor<T> sol;
        Tensor<T> R;
        if (m >= n)
        {
            // Overdetermined / square: min ||A·x - b||² via thin QR.
            var (Q, Rqr) = QrDecomposition.Compute(a, "reduced");
            var qtb = TransposeMatMul(Q, b, m, Math.Min(m, n), nrhs, bIsVector);
            sol = SolveTriangularInternal(Rqr, qtb, upper: true, transpose: false, unitDiagonal: false);
            R = Rqr;
        }
        else
        {
            // Underdetermined: minimum-norm solution via QR of Aᵀ.
            //   Aᵀ = Q·R, where Q is n×m and R is m×m upper triangular.
            //   Solve Rᵀ·y = b for y (forward substitution on a lower triangle).
            //   x = Q·y    (shape n, the minimum-norm solution).
            var at = TransposeLastTwo(a);
            var (Qt, Rt) = QrDecomposition.Compute(at, "reduced");
            var y = SolveTriangularInternal(Rt, b, upper: true, transpose: true, unitDiagonal: false);
            sol = MatMulLastTwo(Qt, y, bIsVector);
            R = Rt;
        }

        // Residuals (||b - A·x||²) — only meaningful when m > n (strictly
        // overdetermined). For m ≤ n the residual is zero by construction.
        var resShape = bIsVector ? new[] { 1 } : new[] { nrhs };
        var residuals = new Tensor<T>(resShape);
        if (m > n)
        {
            var axMinusB = MatMulMinusB(a, sol, b, bIsVector);
            using var resDLease = residuals.LeaseArray();
            var resD = resDLease.Array;
            using var rbDLease = axMinusB.LeaseReadMemory();
            var rbD = ReadOnlyKernelArray.Of(rbDLease.Memory);
            for (int c = 0; c < nrhs; c++)
            {
                double s = 0.0;
                for (int i = 0; i < m; i++)
                {
                    double v = ToDouble(bIsVector ? rbD[i] : rbD[i * nrhs + c]);
                    s += v * v;
                }
                resD[c] = FromDouble<T>(s);
            }
        }

        var rankOut = new Tensor<int>(new[] { 1 });
        rankOut.GetDataArray()[0] = Math.Min(m, n);
        var sv = new Tensor<T>(new[] { Math.Min(m, n) });
        // Approximate SVs via R's diagonal magnitudes — not exact singular
        // values but adequate for callers that use SV magnitudes as a
        // conditioning sanity-check. A full SVD-backed driver lands separately.
        using var rDataLease = R.LeaseReadMemory();
        var rData = ReadOnlyKernelArray.Of(rDataLease.Memory);
        using var svDataLease = sv.LeaseArray();
        var svData = svDataLease.Array;
        int rCols = R.Shape[R.Rank - 1];
        for (int i = 0; i < Math.Min(m, n); i++)
            svData[i] = FromDouble<T>(Math.Abs(ToDouble(rData[i * rCols + i])));

        return (sol, residuals, rankOut, sv);
    }

    // Helper: transpose the last two axes of a tensor (for Aᵀ in Lstsq m<n).
    private static Tensor<T> TransposeLastTwo<T>(Tensor<T> t)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        int rank = t.Rank;
        var outShape = (int[])t._shape.Clone();
        outShape[rank - 1] = t._shape[rank - 2];
        outShape[rank - 2] = t._shape[rank - 1];
        var res = new Tensor<T>(outShape);
        int m = t._shape[rank - 2];
        int n = t._shape[rank - 1];
        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= t._shape[i];
        using var sDLease = t.LeaseReadMemory();
        var sD = ReadOnlyKernelArray.Of(sDLease.Memory);
        using var rDLease = res.LeaseArray();
        var rD = rDLease.Array;
        for (int b = 0; b < batch; b++)
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                    rD[b * m * n + j * m + i] = sD[b * m * n + i * n + j];
        return res;
    }

    // Helper: compute Q·y for the underdetermined Lstsq path (Q is n×m, y is
    // m or m×nrhs). Result has shape n or n×nrhs.
    private static Tensor<T> MatMulLastTwo<T>(Tensor<T> Q, Tensor<T> y, bool bIsVector)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        int n = Q.Shape[Q.Rank - 2];
        int m = Q.Shape[Q.Rank - 1];
        int nrhs = bIsVector ? 1 : y.Shape[y.Rank - 1];
        var outShape = bIsVector ? new[] { n } : new[] { n, nrhs };
        var res = new Tensor<T>(outShape);
        using var qDLease = Q.LeaseReadMemory();
        var qD = ReadOnlyKernelArray.Of(qDLease.Memory);
        using var yDLease = y.LeaseReadMemory();
        var yD = ReadOnlyKernelArray.Of(yDLease.Memory);
        using var rDLease = res.LeaseArray();
        var rD = rDLease.Array;
        for (int i = 0; i < n; i++)
        {
            for (int c = 0; c < nrhs; c++)
            {
                double s = 0.0;
                for (int k = 0; k < m; k++)
                {
                    double qik = ToDouble(qD[i * m + k]);
                    double yk = bIsVector ? ToDouble(yD[k]) : ToDouble(yD[k * nrhs + c]);
                    s += qik * yk;
                }
                if (bIsVector) rD[i] = FromDouble<T>(s);
                else rD[i * nrhs + c] = FromDouble<T>(s);
            }
        }
        return res;
    }

    // Helper: compute r = A·x - b (used for residual norm in overdetermined Lstsq).
    private static Tensor<T> MatMulMinusB<T>(Tensor<T> A, Tensor<T> x, Tensor<T> b, bool bIsVector)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        int m = A.Shape[A.Rank - 2];
        int n = A.Shape[A.Rank - 1];
        int nrhs = bIsVector ? 1 : x.Shape[x.Rank - 1];
        var outShape = bIsVector ? new[] { m } : new[] { m, nrhs };
        var res = new Tensor<T>(outShape);
        using var aDLease = A.LeaseReadMemory();
        var aD = ReadOnlyKernelArray.Of(aDLease.Memory);
        using var xDLease = x.LeaseReadMemory();
        var xD = ReadOnlyKernelArray.Of(xDLease.Memory);
        using var bDLease = b.LeaseReadMemory();
        var bD = ReadOnlyKernelArray.Of(bDLease.Memory);
        using var rDLease = res.LeaseArray();
        var rD = rDLease.Array;
        for (int i = 0; i < m; i++)
        {
            for (int c = 0; c < nrhs; c++)
            {
                double s = 0.0;
                for (int k = 0; k < n; k++)
                {
                    double aik = ToDouble(aD[i * n + k]);
                    double xk = bIsVector ? ToDouble(xD[k]) : ToDouble(xD[k * nrhs + c]);
                    s += aik * xk;
                }
                double bi = ToDouble(bIsVector ? bD[i] : bD[i * nrhs + c]);
                if (bIsVector) rD[i] = FromDouble<T>(s - bi);
                else rD[i * nrhs + c] = FromDouble<T>(s - bi);
            }
        }
        return res;
    }

    // ── Kernels ─────────────────────────────────────────────────────────────

    private static void TriangularSolveSingle<T>(
        T[] a, int offA, T[] x, int offX,
        int n, int nrhs, bool upper, bool transpose, bool unitDiagonal)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // #379: float/double fast path — native typed arithmetic with no per-element
        // ToDouble/FromDouble conversion. The row update x[i,:] −= a_ij·x[j,:] and the
        // diagonal divide x[i,:] /= div are written as flat in-place loops over the
        // nrhs RHS columns that RyuJIT auto-vectorizes (same raw-loop style as the
        // streaming / LSTM-cell kernels — no external SIMD). Other element types run
        // the generic kernel in T.
        if (typeof(T) == typeof(float))
        {
            TriangularSolveSingleFloat((float[])(object)a, offA, (float[])(object)x, offX,
                n, nrhs, upper, transpose, unitDiagonal);
            return;
        }
        if (typeof(T) == typeof(double))
        {
            TriangularSolveSingleDouble((double[])(object)a, offA, (double[])(object)x, offX,
                n, nrhs, upper, transpose, unitDiagonal);
            return;
        }

        // decimal / Half / BFloat16: forward / backward substitution carried out in T.
        GenericLinalg<T>.TriangularSolve(a, offA, x, offX, n, nrhs, upper, transpose, unitDiagonal);
    }

    // #379 float fast path for TriangularSolveSingle. Restructures the solve so the
    // row update (x[i,:] −= a_ij·x[j,:]) and the diagonal divide run as flat in-place
    // loops over the nrhs RHS columns — RyuJIT auto-vectorizes these in native float.
    // The four upper/transpose cases reduce to forward (i: 0→n) or backward (n→0)
    // substitution via `backward = upper ^ transpose`, exactly as the scalar path.
    private static void TriangularSolveSingleFloat(
        float[] a, int offA, float[] x, int offX,
        int n, int nrhs, bool upper, bool transpose, bool unitDiagonal)
    {
        bool backward = upper ^ transpose;
        for (int ii = 0; ii < n; ii++)
        {
            int i = backward ? (n - 1 - ii) : ii;
            int xi = offX + i * nrhs;
            int jStart = backward ? i + 1 : 0;
            int jEnd = backward ? n : i;
            for (int j = jStart; j < jEnd; j++)
            {
                int aRow = transpose ? j : i;
                int aCol = transpose ? i : j;
                float aij = a[offA + aRow * n + aCol];
                int xj = offX + j * nrhs;
                for (int c = 0; c < nrhs; c++)
                    x[xi + c] -= aij * x[xj + c];
            }
            if (!unitDiagonal)
            {
                float div = a[offA + i * n + i];
                for (int c = 0; c < nrhs; c++)
                    x[xi + c] /= div;
            }
        }
    }

    // #379 double fast path — identical structure to the float version, native double.
    private static void TriangularSolveSingleDouble(
        double[] a, int offA, double[] x, int offX,
        int n, int nrhs, bool upper, bool transpose, bool unitDiagonal)
    {
        bool backward = upper ^ transpose;
        for (int ii = 0; ii < n; ii++)
        {
            int i = backward ? (n - 1 - ii) : ii;
            int xi = offX + i * nrhs;
            int jStart = backward ? i + 1 : 0;
            int jEnd = backward ? n : i;
            for (int j = jStart; j < jEnd; j++)
            {
                int aRow = transpose ? j : i;
                int aCol = transpose ? i : j;
                double aij = a[offA + aRow * n + aCol];
                int xj = offX + j * nrhs;
                for (int c = 0; c < nrhs; c++)
                    x[xi + c] -= aij * x[xj + c];
            }
            if (!unitDiagonal)
            {
                double div = a[offA + i * n + i];
                for (int c = 0; c < nrhs; c++)
                    x[xi + c] /= div;
            }
        }
    }

    private static Tensor<T> TransposeMatMul<T>(
        Tensor<T> q, Tensor<T> b, int m, int k, int nrhs, bool bIsVector)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // Result shape: reduce (m) dim, produce (..., k) if vector or (..., k, nrhs) if matrix.
        int[] outShape;
        if (bIsVector)
        {
            outShape = (int[])b._shape.Clone();
            outShape[b.Rank - 1] = k;
        }
        else
        {
            outShape = (int[])b._shape.Clone();
            outShape[b.Rank - 2] = k;
        }
        var result = new Tensor<T>(outShape);

        int batch = 1;
        int rank = b.Rank;
        int prefRank = bIsVector ? rank - 1 : rank - 2;
        for (int i = 0; i < prefRank; i++) batch *= b._shape[i];

        using var qDataLease = q.LeaseReadMemory();
        var qData = ReadOnlyKernelArray.Of(qDataLease.Memory);
        using var bDataLease = b.LeaseReadMemory();
        var bData = ReadOnlyKernelArray.Of(bDataLease.Memory);
        using var rDataLease = result.LeaseArray();
        var rData = rDataLease.Array;
        int qStride = m * k;
        int bStride = bIsVector ? m : m * nrhs;
        int rStride = bIsVector ? k : k * nrhs;

        for (int bi = 0; bi < batch; bi++)
        {
            for (int c = 0; c < nrhs; c++)
            {
                for (int row = 0; row < k; row++)
                {
                    double s = 0;
                    for (int i = 0; i < m; i++)
                    {
                        double qv = ToDouble(qData[bi * qStride + i * k + row]);
                        double bv = bIsVector
                            ? ToDouble(bData[bi * bStride + i])
                            : ToDouble(bData[bi * bStride + i * nrhs + c]);
                        s += qv * bv;
                    }
                    if (bIsVector)
                        rData[bi * rStride + row] = FromDouble<T>(s);
                    else
                        rData[bi * rStride + row * nrhs + c] = FromDouble<T>(s);
                }
            }
        }

        return result;
    }

    /// <summary>
    /// Picks a Lstsq driver based on problem shape. If the caller passed an
    /// explicit driver, we keep it (contractually they get what they asked for);
    /// only the <c>"gelsd"</c> default (the torch default) is auto-adjusted
    /// based on the (m, n) aspect ratio so callers who don't care get a
    /// sensible choice.
    /// </summary>
    private static string AutoLstsqDriver<T>(Tensor<T> a, Tensor<T> b, string requested)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (requested != "gelsd") return requested;

        int rank = a.Rank;
        int m = a.Shape[rank - 2];
        int n = a.Shape[rank - 1];

        // Heuristic:
        //   Square or nearly-square full-rank systems → "gels" (QR, fastest)
        //   Tall well-conditioned → "gels"
        //   Wide / rank-deficient → keep "gelsd" (SVD-based, most robust)
        //   Small problems (n ≤ 32) → "gelss" (dense SVD; simpler, slightly
        //     faster than gelsd's divide-and-conquer at tiny sizes).
        if (m == n) return "gels";
        if (n <= 32) return "gelss";
        if (m > n && m <= 4 * n) return "gels";
        return "gelsd";
    }

    // ── Helpers ─────────────────────────────────────────────────────────────

    private static int[] CopyPrefix(int[] shape, int len)
    {
        var result = new int[len];
        for (int i = 0; i < len; i++) result[i] = shape[i];
        return result;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double ToDouble<T>(T v)
    {
        if (typeof(T) == typeof(float)) return Unsafe.As<T, float>(ref v);
        if (typeof(T) == typeof(double)) return Unsafe.As<T, double>(ref v);
        throw new NotSupportedException($"Solvers require float or double, got {typeof(T).Name}.");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static T FromDouble<T>(double v)
    {
        if (typeof(T) == typeof(float))
        {
            float f = (float)v;
            return Unsafe.As<float, T>(ref f);
        }
        if (typeof(T) == typeof(double)) return Unsafe.As<double, T>(ref v);
        throw new NotSupportedException($"Solvers require float or double, got {typeof(T).Name}.");
    }
}
