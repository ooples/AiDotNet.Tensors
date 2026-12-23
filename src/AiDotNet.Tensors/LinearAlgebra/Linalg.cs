using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;
using AiDotNet.Tensors.LinearAlgebra.Solvers;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// Top-level public API surface for linear algebra operations — the AiDotNet.Tensors
/// analogue of PyTorch's <c>torch.linalg</c> namespace. Every op accepts batched
/// input (leading batch dims) and returns results in the same batched shape.
///
/// <para>
/// See issue #211 for the parity checklist. The managed tier is the primary
/// implementation today; native LAPACK / cuSOLVER bindings are wired through
/// <see cref="Helpers.LapackProvider"/> for future activation without call-site
/// churn.
/// </para>
///
/// <para>
/// Design notes:
/// <list type="bullet">
///   <item>All ops operate on <see cref="Tensor{T}"/> with <c>T = float</c> or
///   <c>T = double</c>. Integer types are not supported (most decompositions are
///   inherently real-valued).</item>
///   <item>Batched ops accept any leading batch-dim count. Shape conventions follow
///   PyTorch: <c>(..., M, N)</c> for matrices, <c>(..., N)</c> for vectors.</item>
///   <item>Differentiable ops are wired through <see cref="Engines.Autodiff.DifferentiableOps"/>
///   when a <see cref="Engines.Autodiff.GradientTape{T}"/> is active.</item>
/// </list>
/// </para>
/// </summary>
public static partial class Linalg
{
    // ═══════════════════════════════════════════════════════════════════════
    // DECOMPOSITIONS
    // ═══════════════════════════════════════════════════════════════════════

    /// <summary>
    /// Symmetric/Hermitian eigendecomposition. Returns (eigenvalues ascending,
    /// eigenvectors as columns). Input is assumed symmetric — the upper or lower
    /// triangle is read based on <paramref name="upper"/>.
    /// </summary>
    /// <param name="input">Batched symmetric matrix of shape <c>(..., N, N)</c>.</param>
    /// <param name="upper">When true, read the upper triangle; otherwise the lower.</param>
    /// <returns>Tuple (eigenvalues <c>(..., N)</c>, eigenvectors <c>(..., N, N)</c>).</returns>
    /// <remarks>
    /// Gradients flow through both results and are symmetric, as in torch.linalg.eigh. Going backwards through the
    /// eigenvectors throws when two eigenvalues are equal up to rounding, because their vectors are then not determined
    /// by the input; for close eigenvalues the gradient grows with the inverse of their distance. The eigenvalues alone
    /// always have a gradient.
    /// </remarks>
    public static (Tensor<T> Eigenvalues, Tensor<T> Eigenvectors) Eigh<T>(Tensor<T> input, bool upper = false)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, upper0) = (input, upper);
            if (Traced("Linalg.Eigh", engine =>
                {
                    var (w, v) = Eigh(input0, upper0);
                    return Packed(engine, w, v);
                }, out var traced, input0))
            {
                int offset = 0;
                int n = input0.Shape[input0.Rank - 1];
                return (Next(traced, ref offset, Like(input0, n)), Next(traced, ref offset, Like(input0, n, n)));
            }
        }

        var (w, v) = EighCore(Computed(input), upper);
        RecordWhereItExists("Linalg.Eigh", w, input, LinalgBackward.EighValuesBackward<T>(), v);
        RecordWhereItExists("Linalg.Eigh", v, input, LinalgBackward.EighVectorsBackward<T>(), w);
        return (w, v);
    }

    private static (Tensor<T> Eigenvalues, Tensor<T> Eigenvectors) EighCore<T>(Tensor<T> input, bool upper)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // GPU fast-path. Established backends cover the upper-triangle mode;
        // the exact direct-PTX 4x4 specialization also has a distinct
        // lower-authoritative entry point. Unsupported contracts fall back.
        if (typeof(T) == typeof(float) && AiDotNetEngine.Current.TryGet<DirectGpuTensorEngine>(out var gpu))
        {
            var (gW, gV) = gpu.TryGpuEigh((Tensor<float>)(object)input, upper);
            if (gW is not null && gV is not null)
                return ((Tensor<T>)(object)gW, (Tensor<T>)(object)gV);
        }
        return EighDecomposition.Compute(input, upper);
    }

    /// <summary>Eigenvalues only of a symmetric/Hermitian matrix.</summary>
    public static Tensor<T> Eigvalsh<T>(Tensor<T> input, bool upper = false)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, upper0) = (input, upper);
            if (Traced("Linalg.Eigvalsh", _ => Eigvalsh(input0, upper0), out var traced, input0)) return traced;
        }

        var (w, v) = EighCore(Computed(input), upper);
        RecordWhereItExists("Linalg.Eigvalsh", w, input, LinalgBackward.EighValuesBackward<T>(), v);
        return w;
    }

    /// <remarks>
    /// Gradients flow through both results, as in PyTorch. Going backwards throws for a matrix that cannot be diagonalized
    /// and, through the vectors, for equal eigenvalues and for a loss that depends on the phase of a complex vector.
    /// </remarks>
    /// <summary>
    /// General (non-symmetric) eigendecomposition. Returns complex eigenvalues
    /// and right eigenvectors packed as interleaved real/imag pairs along a
    /// trailing size-2 axis.
    /// </summary>
    public static (Tensor<T> EigenvaluesReIm, Tensor<T> EigenvectorsReIm) Eig<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var input0 = input;
            if (Traced("Linalg.Eig", engine =>
                {
                    var (w, v) = Eig(input0);
                    return Packed(engine, w, v);
                }, out var traced, input0))
            {
                int offset = 0;
                int n = input0.Shape[input0.Rank - 1];
                return (Next(traced, ref offset, Like(input0, n, 2)), Next(traced, ref offset, Like(input0, n, n, 2)));
            }
        }

        var (values, vectors) = EigCore(Computed(input));
        RecordWhereItExists("Linalg.Eig", values, input, LinalgBackward.EigBackward<T>(ofVectors: false), vectors);
        RecordWhereItExists("Linalg.Eig", vectors, input, LinalgBackward.EigBackward<T>(ofVectors: true), values);
        return (values, vectors);
    }

    private static (Tensor<T> EigenvaluesReIm, Tensor<T> EigenvectorsReIm) EigCore<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => EigDecomposition.Compute(input);

    /// <summary>Eigenvalues only of a general matrix (returned as real/imag pairs).</summary>
    public static Tensor<T> Eigvals<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var input0 = input;
            if (Traced("Linalg.Eigvals", _ => Eigvals(input0), out var traced, input0)) return traced;
        }

        return WithGradient("Linalg.Eigvals", EigvalsCore(Computed(input)), LinalgBackward.EigBackward<T>(ofVectors: false), input);
    }

    private static Tensor<T> EigvalsCore<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => EigDecomposition.Compute(input).EigenvaluesReIm;

    /// <summary>QR factorization. Supports <paramref name="mode"/> = "reduced" | "complete" | "r".</summary>
    /// <remarks>
    /// The signs are LAPACK's, as in numpy.linalg.qr and torch.linalg.qr. Gradients flow through Q and R. Going
    /// backwards throws when the first min(rows, columns) columns are linearly dependent, and in mode "complete"
    /// when there are more rows than columns, because no gradient exists there. When a column is only nearly
    /// dependent on the ones before it, the gradient exists but grows with the inverse of that column's
    /// diagonal entry in R, so it can be very large, as in PyTorch.
    /// </remarks>
    public static (Tensor<T> Q, Tensor<T> R) QR<T>(Tensor<T> input, string mode = "reduced")
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, mode0) = (input, mode);
            if (Traced("Linalg.QR", engine =>
                {
                    var (q, r) = QR(input0, mode0);
                    return Packed(engine, q, r);
                }, out var traced, input0))
            {
                int offset = 0;
                int m = input0.Shape[input0.Rank - 2], n = input0.Shape[input0.Rank - 1], k = mode0 == "complete" ? m : Math.Min(m, n);
                if (mode0 == "r") return (new Tensor<T>(new int[input0.Rank]), Next(traced, ref offset, Like(input0, k, n)));
                return (Next(traced, ref offset, Like(input0, m, k)), Next(traced, ref offset, Like(input0, k, n)));
            }
        }

        var (q, r) = QrFactors(Computed(input), mode);
        if (mode == "complete" && input.Shape[input.Rank - 2] > input.Shape[input.Rank - 1])
        {
            RecordWhereItExists("Linalg.QR", q, input, LinalgBackward.QrBackwardComplete<T>());
            RecordWhereItExists("Linalg.QR", r, input, LinalgBackward.QrBackwardComplete<T>());
        }
        else if (mode == "r")
        {
            RecordWhereItExists("Linalg.QR", r, input, LinalgBackward.QrBackwardFromR<T>());
        }
        else
        {
            RecordWhereItExists("Linalg.QR", q, input, LinalgBackward.QrBackwardFromQ<T>(), r);
            RecordWhereItExists("Linalg.QR", r, input, LinalgBackward.QrBackwardFromR<T>(), q);
        }

        return (q, r);
    }

    private static (Tensor<T> Q, Tensor<T> R) QrFactors<T>(Tensor<T> input, string mode)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // For the admitted square 4x4 specialization complete and reduced QR
        // have identical physical extents. R-only reuses the direct factor and
        // suppresses Q at the public boundary.
        if ((mode == "reduced" || mode == "complete" || mode == "r") &&
            typeof(T) == typeof(float) && AiDotNetEngine.Current.TryGet<DirectGpuTensorEngine>(out var gpu))
        {
            var (gQ, gR) = gpu.TryGpuQrReduced((Tensor<float>)(object)input);
            if (gQ is not null && gR is not null)
            {
                Tensor<T> q = mode == "r"
                    ? new Tensor<T>(new int[input.Rank])
                    : (Tensor<T>)(object)gQ;
                return (q, (Tensor<T>)(object)gR);
            }
        }
        return QrDecomposition.Compute(input, mode);
    }

    /// <summary>Cholesky factorization of a symmetric positive-definite matrix.</summary>
    /// <param name="input">Batched SPD matrix of shape <c>(..., N, N)</c>.</param>
    /// <param name="upper">When true, return the upper triangular factor; otherwise lower.</param>
    public static Tensor<T> Cholesky<T>(Tensor<T> input, bool upper = false)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, upper0) = (input, upper);
            if (Traced("Linalg.Cholesky", _ => Cholesky(input0, upper0), out var traced, input0)) return traced;
        }

        return CholeskyCore(Computed(input), upper, readInfo: false).Factor;
    }

    /// <summary>Cholesky factorization returning both the factor and an <c>info</c> flag.</summary>
    public static (Tensor<T> Factor, Tensor<int> Info) CholeskyEx<T>(Tensor<T> input, bool upper = false)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, upper0) = (input, upper);
            if (TracedWithInfo("Linalg.CholeskyEx", _ => CholeskyEx(input0, upper0), out var traced, out var status, input0)) return (traced, status);
        }

        return CholeskyCore(Computed(input), upper, readInfo: true);
    }

    // readInfo false (Cholesky, which returns only the factor): the GPU path skips the info download, a stream
    // synchronization that would stall the host behind all queued device work. The returned info is then empty.
    private static (Tensor<T> Factor, Tensor<int> Info) CholeskyCore<T>(Tensor<T> input, bool upper, bool readInfo)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // GPU fast-path: when the active engine is DirectGpuTensorEngine + the
        // backend advertises ILinalgBackend, route through the native kernel.
        // Managed CPU reference is the fallback for unsupported types/sizes.
        Tensor<T> factor;
        Tensor<int> info;
        if (typeof(T) == typeof(float) && AiDotNetEngine.Current.TryGet<DirectGpuTensorEngine>(out var gpu))
        {
            var (gFactor, gInfo) = gpu.TryGpuCholesky((Tensor<float>)(object)input, upper, readInfo);
            if (gFactor is not null && gInfo is not null)
            {
                factor = (Tensor<T>)(object)gFactor;
                info = gInfo;
            }
            else
            {
                (factor, info) = CholeskyDecomposition.Compute(input, upper);
            }
        }
        else
        {
            (factor, info) = CholeskyDecomposition.Compute(input, upper);
        }

        // Record autodiff: CholeskyBackward reads savedState[0] for the 'upper'
        // flag (see LinalgBackward.CholeskyBackward for the Stan/Murray 2016
        // rule). Only the factor tensor participates in downstream gradients;
        // `info` is an integer diagnostic and stays out of the graph.
        NoteOutsideTrace("Linalg.Cholesky", factor, input);
        DifferentiableOps.RecordUnary(
            "Linalg.Cholesky", factor, input, LinalgBackward.FirstOrder("Linalg.Cholesky", LinalgBackward.CholeskyBackward<T>()),
            savedState: new object[] { upper });
        return (factor, info);
    }

    /// <summary>LU decomposition. Returns P, L, U such that <c>PA = LU</c> (partial pivoting).</summary>
    public static (Tensor<T> P, Tensor<T> L, Tensor<T> U) LU<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var input0 = input;
            if (Traced("Linalg.LU", engine =>
                {
                    var (p, l, u) = LU(input0);
                    return Packed(engine, p, l, u);
                }, out var traced, input0))
            {
                int offset = 0;
                int m = input0.Shape[input0.Rank - 2], n = input0.Shape[input0.Rank - 1], k = Math.Min(m, n);
                return (Next(traced, ref offset, Like(input0, m, m)), Next(traced, ref offset, Like(input0, m, k)), Next(traced, ref offset, Like(input0, k, n)));
            }
        }

        var (p, l, u) = LUCore(Computed(input));
        // The order of the rows stays the same for small changes.
        RecordWhereItExists("Linalg.LU", l, input, LinalgBackward.LuBackward<T>(lower: true), p, u);
        RecordWhereItExists("Linalg.LU", u, input, LinalgBackward.LuBackward<T>(lower: false), p, l);
        return (p, l, u);
    }

    private static (Tensor<T> P, Tensor<T> L, Tensor<T> U) LUCore<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        using var noGradient = new NoGradScope<T>();
        return LuDecomposition.Compute(input);
    }

    /// <summary>LU factorization returning the packed factor and pivots (<c>getrf</c> form).</summary>
    public static (Tensor<T> LU, Tensor<int> Pivots) LuFactor<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var input0 = input;
            if (TracedWithInfo("Linalg.LuFactor", _ => LuFactor(input0), out var traced, out var status, input0)) return (traced, status);
        }

        var (lu, pivots) = LuFactorCore(Computed(input));
        RecordWhereItExists("Linalg.LuFactor", lu, input, LinalgBackward.LuFactorBackward<T>(), pivots);
        return (lu, pivots);
    }

    private static (Tensor<T> LU, Tensor<int> Pivots) LuFactorCore<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (typeof(T) == typeof(float) && AiDotNetEngine.Current.TryGet<DirectGpuTensorEngine>(out var gpu))
        {
            var (gLu, gPivots) = gpu.TryGpuLuFactor((Tensor<float>)(object)input);
            if (gLu is not null && gPivots is not null)
                return ((Tensor<T>)(object)gLu, gPivots);
        }
        return LuDecomposition.Factor(input);
    }

    /// <summary>Solve <c>AX = B</c> given a precomputed LU factorization.</summary>
    public static Tensor<T> LuSolve<T>(Tensor<T> lu, Tensor<int> pivots, Tensor<T> b)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (lu0, pivots0, b0) = (lu, pivots, b);
            if (Traced("Linalg.LuSolve", _ => LuSolve(lu0, pivots0, b0), out var traced, lu0, b0)) return traced;
        }

        return WithGradient("Linalg.LuSolve", LuSolveCore(Computed(lu), Computed(pivots), Computed(b)), LinalgBackward.LuSolveBackward<T>(pivots), lu, b);
    }

    private static Tensor<T> LuSolveCore<T>(Tensor<T> lu, Tensor<int> pivots, Tensor<T> b)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (typeof(T) == typeof(float) && AiDotNetEngine.Current.TryGet<DirectGpuTensorEngine>(out var gpu))
        {
            Tensor<float>? result = gpu.TryGpuLuSolve(
                (Tensor<float>)(object)lu, pivots, (Tensor<float>)(object)b);
            if (result is not null) return (Tensor<T>)(object)result;
        }
        return LuDecomposition.Solve(lu, pivots, b);
    }

    /// <summary>LDL factorization for symmetric-indefinite systems.</summary>
    public static (Tensor<T> LD, Tensor<int> Pivots) LdlFactor<T>(Tensor<T> input, bool upper = false)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, upper0) = (input, upper);
            if (TracedWithInfoWithoutGradient("Linalg.LdlFactor", _ => LdlFactor(input0, upper0), out var traced, out var status, input0)) return (traced, status);
        }

        return WithoutGradient("Linalg.LdlFactor", LdlFactorCore(Computed(input), upper), input);
    }

    private static (Tensor<T> LD, Tensor<int> Pivots) LdlFactorCore<T>(Tensor<T> input, bool upper)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (typeof(T) == typeof(float) && AiDotNetEngine.Current.TryGet<DirectGpuTensorEngine>(out var gpu))
        {
            var (ld, pivots) = gpu.TryGpuLdlFactor((Tensor<float>)(object)input, upper);
            if (ld is not null && pivots is not null) return ((Tensor<T>)(object)ld, pivots);
        }
        return LdlDecomposition.Factor(input, upper);
    }

    /// <summary>LDL solve.</summary>
    public static Tensor<T> LdlSolve<T>(Tensor<T> ld, Tensor<int> pivots, Tensor<T> b, bool upper = false)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (ld0, pivots0, b0, upper0) = (ld, pivots, b, upper);
            if (TracedLdlSolve(ld0, pivots0, b0, upper0) is { } traced) return traced;
        }

        return WithGradient("Linalg.LdlSolve", LdlSolveCore(Computed(ld), Computed(pivots), Computed(b), upper), LinalgBackward.LdlSolveBackward<T>(pivots, upper, GradientTape<T>.Current), ld, b);
    }

    private static Tensor<T> LdlSolveCore<T>(Tensor<T> ld, Tensor<int> pivots, Tensor<T> b, bool upper)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (typeof(T) == typeof(float) && AiDotNetEngine.Current.TryGet<DirectGpuTensorEngine>(out var gpu))
        {
            Tensor<float>? result = gpu.TryGpuLdlSolve(
                (Tensor<float>)(object)ld, pivots, (Tensor<float>)(object)b, upper);
            if (result is not null) return (Tensor<T>)(object)result;
        }
        return LdlDecomposition.Solve(ld, pivots, b, upper);
    }

    /// <summary>Singular value decomposition with the method <see cref="SvdMethod.Auto"/> takes, on the GPU where available.</summary>
    /// <remarks>
    /// Gradients flow through U, S and Vh. Going backwards through U or Vh throws where the input does not determine the
    /// vectors: for singular values that are equal up to rounding, for one that is zero when the vectors on the longer
    /// side of the matrix are used, and for the vectors that <paramref name="fullMatrices"/> adds. S always has a gradient.
    /// </remarks>
    public static (Tensor<T> U, Tensor<T> S, Tensor<T> Vh) Svd<T>(Tensor<T> input, bool fullMatrices = true)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, fullMatrices0) = (input, fullMatrices);
            if (Traced("Linalg.Svd", engine =>
                {
                    var (u, s, vh) = Svd(input0, fullMatrices0);
                    return Packed(engine, u, s, vh);
                }, out var traced, input0))
            {
                int offset = 0;
                int m = input0.Shape[input0.Rank - 2], n = input0.Shape[input0.Rank - 1], k = Math.Min(m, n);
                return (Next(traced, ref offset, Like(input0, m, fullMatrices0 ? m : k)), Next(traced, ref offset, Like(input0, k)), Next(traced, ref offset, Like(input0, fullMatrices0 ? n : k, n)));
            }
        }

        return RecordSvd(SvdCore(Computed(input), fullMatrices), input);
    }

    private static (Tensor<T> U, Tensor<T> S, Tensor<T> Vh) SvdCore<T>(Tensor<T> input, bool fullMatrices)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (typeof(T) == typeof(float) && AiDotNetEngine.Current.TryGet<DirectGpuTensorEngine>(out var gpu))
        {
            var (u, s, vh) = gpu.TryGpuSvdReduced((Tensor<float>)(object)input, fullMatrices);
            if (u is not null && s is not null && vh is not null)
                return ((Tensor<T>)(object)u, (Tensor<T>)(object)s, (Tensor<T>)(object)vh);
        }
        return SvdWrapper.Full(input, fullMatrices);
    }

    /// <summary>Singular value decomposition A = U diag(S) Vh by the given method, with S in descending order.</summary>
    /// <param name="input">Matrices of shape (..., M, N).</param>
    /// <param name="method">The algorithm, computed on the CPU. <see cref="SvdMethod.Jacobi"/> keeps the digits of singular values far below the largest one.</param>
    /// <param name="fullMatrices">True for square U and Vh, false for min(M, N) vectors in each.</param>
    /// <remarks>
    /// Gradients flow through U, S and Vh. Going backwards through U or Vh throws where the input does not determine the
    /// vectors: for singular values that are equal up to rounding, for one that is zero when the vectors on the longer
    /// side of the matrix are used, and for the vectors that <paramref name="fullMatrices"/> adds. S always has a gradient.
    /// </remarks>
    public static (Tensor<T> U, Tensor<T> S, Tensor<T> Vh) Svd<T>(Tensor<T> input, SvdMethod method, bool fullMatrices = true)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, method0, fullMatrices0) = (input, method, fullMatrices);
            if (Traced("Linalg.Svd", engine =>
                {
                    var (u, s, vh) = Svd(input0, method0, fullMatrices0);
                    return Packed(engine, u, s, vh);
                }, out var traced, input0))
            {
                int offset = 0;
                int m = input0.Shape[input0.Rank - 2], n = input0.Shape[input0.Rank - 1], k = Math.Min(m, n);
                return (Next(traced, ref offset, Like(input0, m, fullMatrices0 ? m : k)), Next(traced, ref offset, Like(input0, k)), Next(traced, ref offset, Like(input0, fullMatrices0 ? n : k, n)));
            }
        }

        return RecordSvd(SvdWrapper.Full(Computed(input), fullMatrices, method), input);
    }

    private static (Tensor<T> U, Tensor<T> S, Tensor<T> Vh) RecordSvd<T>(
        (Tensor<T> U, Tensor<T> S, Tensor<T> Vh) result, Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var (u, s, vh) = result;
        RecordWhereItExists("Linalg.Svd", u, input, LinalgBackward.SvdLeftBackward<T>(), s, vh);
        RecordWhereItExists("Linalg.Svd", s, input, LinalgBackward.SvdValuesBackward<T>(), u, vh);
        RecordWhereItExists("Linalg.Svd", vh, input, LinalgBackward.SvdRightBackward<T>(), u, s);
        return result;
    }

    /// <summary>Singular values only.</summary>
    public static Tensor<T> SvdVals<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var input0 = input;
            if (Traced("Linalg.SvdVals", _ => SvdVals(input0), out var traced, input0)) return traced;
        }

        if (DifferentiableOps.IsRecording<T>())
        {
            // The backward pass needs the vectors.
            var (u, values, vh) = SvdCore(Computed(input), false);
            RecordWhereItExists("Linalg.SvdVals", values, input, LinalgBackward.SvdValuesBackward<T>(), u, vh);
            return values;
        }

        var s = SvdValsCore(Computed(input));
        NoteOutsideTrace("Linalg.SvdVals", s, input);
        return s;
    }

    private static Tensor<T> SvdValsCore<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (typeof(T) == typeof(float) && AiDotNetEngine.Current.TryGet<DirectGpuTensorEngine>(out var gpu))
        {
            var (_, singularValues, _) = gpu.TryGpuSvdReduced((Tensor<float>)(object)input, fullMatrices: false);
            if (singularValues is not null) return (Tensor<T>)(object)singularValues;
        }
        return SvdWrapper.ValuesOnly(input);
    }

    /// <summary>Singular values only, in descending order, by the given method.</summary>
    /// <param name="input">Matrices of shape (..., M, N).</param>
    /// <param name="method">The algorithm, computed on the CPU. <see cref="SvdMethod.Jacobi"/> keeps the digits of singular values far below the largest one.</param>
    public static Tensor<T> SvdVals<T>(Tensor<T> input, SvdMethod method)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, method0) = (input, method);
            if (Traced("Linalg.SvdVals", _ => SvdVals(input0, method0), out var traced, input0)) return traced;
        }

        if (DifferentiableOps.IsRecording<T>())
        {
            var (u, values, vh) = SvdWrapper.Full(Computed(input), false, method);
            RecordWhereItExists("Linalg.SvdVals", values, input, LinalgBackward.SvdValuesBackward<T>(), u, vh);
            return values;
        }

        var s = SvdWrapper.ValuesOnly(Computed(input), method);
        NoteOutsideTrace("Linalg.SvdVals", s, input);
        return s;
    }

    /// <summary>
    /// The <paramref name="rank"/> largest singular values with their vectors, cut out of the complete decomposition. So
    /// they are exact, but cost as much as <see cref="Svd{T}(Tensor{T}, bool)"/>, and <paramref name="q"/> has no effect yet.
    /// </summary>
    public static (Tensor<T> U, Tensor<T> S, Tensor<T> Vh) SvdLowRank<T>(
        Tensor<T> input, int rank, int q = 2)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, rank0, q0) = (input, rank, q);
            if (Traced("Linalg.SvdLowRank", engine =>
                {
                    var (u, s, vh) = SvdLowRank(input0, rank0, q0);
                    return Packed(engine, u, s, vh);
                }, out var traced, input0))
            {
                int offset = 0;
                int m = input0.Shape[input0.Rank - 2], n = input0.Shape[input0.Rank - 1], k = Math.Min(rank0, Math.Min(m, n));
                return (Next(traced, ref offset, Like(input0, m, k)), Next(traced, ref offset, Like(input0, k)), Next(traced, ref offset, Like(input0, k, n)));
            }
        }

        var (u, s, vh) = SvdLowRankCore(Computed(input), rank, q);
        RecordWhereItExists("Linalg.SvdLowRank", u, input, LinalgBackward.SvdLowRankBackward<T>(0));
        RecordWhereItExists("Linalg.SvdLowRank", s, input, LinalgBackward.SvdLowRankBackward<T>(1));
        RecordWhereItExists("Linalg.SvdLowRank", vh, input, LinalgBackward.SvdLowRankBackward<T>(2));
        return (u, s, vh);
    }

    private static (Tensor<T> U, Tensor<T> S, Tensor<T> Vh) SvdLowRankCore<T>(Tensor<T> input, int rank, int q)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (rank < 1) throw new ArgumentException("rank must be positive.", nameof(rank));
        _ = q; // The established implementation also reserves q for future randomized iteration.
        if (typeof(T) == typeof(float) && AiDotNetEngine.Current.TryGet<DirectGpuTensorEngine>(out var gpu))
        {
            var (fullU, fullS, fullVh) = gpu.TryGpuSvdReduced(
                (Tensor<float>)(object)input, fullMatrices: false);
            if (fullU is not null && fullS is not null && fullVh is not null)
            {
                var truncated = TruncateSvd4x4(fullU, fullS, fullVh, Math.Min(rank, 4));
                return ((Tensor<T>)(object)truncated.U, (Tensor<T>)(object)truncated.S,
                    (Tensor<T>)(object)truncated.Vh);
            }
        }
        return SvdWrapper.LowRank(input, rank, q);
    }

    internal static (Tensor<float> U, Tensor<float> S, Tensor<float> Vh) TruncateSvd4x4(
        Tensor<float> fullU, Tensor<float> fullS, Tensor<float> fullVh, int k)
    {
        int rank = fullU.Rank;
        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch = checked(batch * fullU._shape[i]);
        int[] uShape = (int[])fullU._shape.Clone();
        int[] sShape = (int[])fullS._shape.Clone();
        int[] vhShape = (int[])fullVh._shape.Clone();
        uShape[rank - 1] = k;
        sShape[sShape.Length - 1] = k;
        vhShape[rank - 2] = k;
        var u = new Tensor<float>(uShape);
        var s = new Tensor<float>(sShape);
        var vh = new Tensor<float>(vhShape);
        float[] sourceU = ReadOnlyKernelArray.Of(fullU.ReadFlattened()), sourceS = ReadOnlyKernelArray.Of(fullS.ReadFlattened()),
            sourceVh = ReadOnlyKernelArray.Of(fullVh.ReadFlattened());
        float[] targetU = u.GetDataArray(), targetS = s.GetDataArray(),
            targetVh = vh.GetDataArray();
        for (int b = 0; b < batch; b++)
        {
            for (int row = 0; row < 4; row++)
            for (int col = 0; col < k; col++)
                targetU[b * 4 * k + row * k + col] = sourceU[b * 16 + row * 4 + col];
            for (int col = 0; col < k; col++) targetS[b * k + col] = sourceS[b * 4 + col];
            for (int row = 0; row < k; row++)
            for (int col = 0; col < 4; col++)
                targetVh[b * k * 4 + row * 4 + col] = sourceVh[b * 16 + row * 4 + col];
        }
        return (u, s, vh);
    }

    // ═══════════════════════════════════════════════════════════════════════
    // SOLVERS
    // ═══════════════════════════════════════════════════════════════════════

    /// <summary>Solve the general linear system <c>A·X = B</c>.</summary>
    /// <remarks>Throws an <see cref="ArgumentException"/> when a pivot is exactly zero. A matrix that is singular only up to
    /// rounding gives a result without correct digits, as in NumPy and PyTorch; <see cref="Cond{T}(Tensor{T}, object)"/> tells.</remarks>
    public static Tensor<T> Solve<T>(Tensor<T> a, Tensor<T> b)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (a0, b0) = (a, b);
            if (Traced("Linalg.Solve", _ => Solve(a0, b0), out var traced, a0, b0)) return traced;
        }

        Tensor<T> result;
        Computed(a);
        Computed(b);
        if (typeof(T) == typeof(float) && AiDotNetEngine.Current.TryGet<DirectGpuTensorEngine>(out var gpu))
        {
            var (direct, info) = gpu.TryGpuSolveVector(
                (Tensor<float>)(object)a, (Tensor<float>)(object)b);
            if (direct is not null && info is not null) LinearSolvers.ThrowIfSingular(info, a.Rank > 2, "Linalg.Solve");
            result = direct is null ? LinearSolvers.Solve(a, b) : (Tensor<T>)(object)direct;
        }
        else result = LinearSolvers.Solve(a, b);
        NoteOutsideTrace("Linalg.Solve", result, a, b);
        DifferentiableOps.RecordBinary("Linalg.Solve", result, a, b, LinalgBackward.FirstOrder("Linalg.Solve", LinalgBackward.SolveBackward<T>()));
        return result;
    }

    /// <summary>Solve, returning the solution and an <c>info</c> flag per batch element.</summary>
    public static (Tensor<T> Solution, Tensor<int> Info) SolveEx<T>(Tensor<T> a, Tensor<T> b)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (a0, b0) = (a, b);
            if (TracedWithInfo("Linalg.SolveEx", _ => SolveEx(a0, b0), out var traced, out var status, a0, b0)) return (traced, status);
        }

        var (solution, info) = SolveExCore(Computed(a), Computed(b));
        NoteOutsideTrace("Linalg.SolveEx", solution, a, b);
        DifferentiableOps.RecordBinary("Linalg.SolveEx", solution, a, b, LinalgBackward.FirstOrder("Linalg.SolveEx", LinalgBackward.SolveBackward<T>(info)));
        return (solution, info);
    }

    private static (Tensor<T> Solution, Tensor<int> Info) SolveExCore<T>(Tensor<T> a, Tensor<T> b)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (typeof(T) == typeof(float) && AiDotNetEngine.Current.TryGet<DirectGpuTensorEngine>(out var gpu))
        {
            var (solution, info) = gpu.TryGpuSolveVector(
                (Tensor<float>)(object)a, (Tensor<float>)(object)b);
            if (solution is not null && info is not null) return ((Tensor<T>)(object)solution, info);
        }
        return LinearSolvers.SolveEx(a, b);
    }

    /// <summary>Solve a triangular system. <paramref name="upper"/> selects U or L.</summary>
    public static Tensor<T> SolveTriangular<T>(Tensor<T> a, Tensor<T> b, bool upper, bool unitDiagonal = false)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (a0, b0, upper0, unitDiagonal0) = (a, b, upper, unitDiagonal);
            if (Traced("Linalg.SolveTriangular", _ => SolveTriangular(a0, b0, upper0, unitDiagonal0), out var traced, a0, b0)) return traced;
        }

        var solution = SolveTriangularCore(Computed(a), Computed(b), upper, unitDiagonal);
        NoteOutsideTrace("Linalg.SolveTriangular", solution, a, b);
        if (DifferentiableOps.IsRecording<T>())
            DifferentiableOps.RecordBinary(
                "Linalg.SolveTriangular", solution, a, b, LinalgBackward.FirstOrder("Linalg.SolveTriangular", LinalgBackward.SolveTriangularBackward<T>(upper, unitDiagonal)));
        return solution;
    }

    private static Tensor<T> SolveTriangularCore<T>(Tensor<T> a, Tensor<T> b, bool upper, bool unitDiagonal)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (typeof(T) == typeof(float) && AiDotNetEngine.Current.TryGet<DirectGpuTensorEngine>(out var gpu))
        {
            Tensor<float>? solution = gpu.TryGpuTriangularSolveVector(
                (Tensor<float>)(object)a, (Tensor<float>)(object)b, upper, unitDiagonal);
            if (solution is not null) return (Tensor<T>)(object)solution;
        }
        return LinearSolvers.SolveTriangular(a, b, upper, unitDiagonal);
    }

    /// <summary>
    /// The X with the smallest ||A X - B||, and among several the one with the smallest norm, as torch.linalg.lstsq.
    /// </summary>
    /// <param name="a">Matrices of shape (..., M, N).</param>
    /// <param name="b">Right-hand sides of shape (..., M, K), or one vector per matrix, (..., M).</param>
    /// <param name="rcond">
    /// Singular values up to this factor times the largest one count as zero; null for max(M, N) times the machine epsilon.
    /// "gelsy" compares estimates of them, and "gels" does not use it.
    /// </param>
    /// <param name="driver">
    /// "gelsd": singular values by divide and conquer; the default. "gelss": the same by QR sweeps, slower for large
    /// matrices. "gelsy": QR with column pivoting, faster, with an estimated rank. "gels": QR without pivoting, the fastest;
    /// needs a matrix of full rank, throws when it finds a zero on the diagonal of R, and is inaccurate near that.
    /// </param>
    /// <returns>
    /// The solution; the sum of squared residuals for each right-hand side, empty unless M is larger than N and every matrix
    /// has rank N; the rank; and the singular values, which are empty for "gels" and "gelsy".
    /// </returns>
    /// <remarks>
    /// Gradients flow through the solution. Going backwards throws for a matrix that has not full rank, because the solution
    /// jumps there. The residuals and singular values have no gradient; compute them from the solution or with
    /// SvdVals to train on them.
    /// </remarks>
    public static (Tensor<T> Solution, Tensor<T> Residuals, Tensor<int> Rank, Tensor<T> SingularValues)
        Lstsq<T>(Tensor<T> a, Tensor<T> b, double? rcond = null, string driver = "gelsd")
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (a0, b0, rcond0, driver0) = (a, b, rcond, driver);
            if (TracedWithInfo("Linalg.Lstsq", engine =>
                {
                    var (x, squares, ranks, s) = Lstsq(a0, b0, rcond0, driver0);
                    return (Packed(engine, x, squares, s), ranks);
                }, out var traced, out var info, a0, b0))
            {
                int m = a0.Shape[a0.Rank - 2], n = a0.Shape[a0.Rank - 1], offset = 0;
                bool vector = b0.Rank < a0.Rank;
                int columns = vector ? 1 : b0.Shape[b0.Rank - 1], count = driver0 is "gelsd" or "gelss" ? Math.Min(m, n) : 0;
                int[] values = count == 0 ? new[] { 0 } : Like(a0, count);
                var solution = Next(traced, ref offset, vector ? Like(a0, n) : Like(a0, n, columns));
                // Empty unless every matrix has full rank; a later step that differs in this throws.
                bool empty = traced.Length - offset == Size(values);
                var residuals = Next(traced, ref offset, empty ? new[] { 0 } : !vector ? Like(a0, columns) : a0.Rank == 2 ? new[] { 1 } : Like(a0));
                var singularValues = Next(traced, ref offset, values);
                NoteOutsideTrace("Linalg.Lstsq", residuals, a0, b0);
                NoteOutsideTrace("Linalg.Lstsq", singularValues, a0, b0);
                return (solution, residuals, info, singularValues);
            }
        }

        var result = LstsqCore(Computed(a), Computed(b), rcond, driver);
        NoteOutsideTrace("Linalg.Lstsq", result.Solution, a, b);
        if (DifferentiableOps.IsRecording<T>())
            DifferentiableOps.RecordBinary(
                "Linalg.Lstsq", result.Solution, a, b,
                LinalgBackward.WhereItExists("Linalg.Lstsq", GradientTape<T>.Current, LeastSquares.Backward<T>()), new object[] { result.Rank });
        WithoutGradient("Linalg.Lstsq", result.Residuals, a, b);
        WithoutGradient("Linalg.Lstsq", result.SingularValues, a, b);
        return result;
    }

    private static (Tensor<T> Solution, Tensor<T> Residuals, Tensor<int> Rank, Tensor<T> SingularValues)
        LstsqCore<T>(Tensor<T> a, Tensor<T> b, double? rcond, string driver)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (driver != "gels" && driver != "gelsy" && driver != "gelsd" && driver != "gelss")
            throw new ArgumentException($"Unknown Lstsq driver '{driver}'.", nameof(driver));
        // The kernel solves by elimination and does not measure the rank, so it can stand in for gels only.
        if (driver == "gels" && typeof(T) == typeof(float) && AiDotNetEngine.Current.TryGet<DirectGpuTensorEngine>(out var gpu))
        {
            var (solution, info) = gpu.TryGpuSolveVector((Tensor<float>)(object)a, (Tensor<float>)(object)b);
            if (solution is not null && info is not null &&
                Array.TrueForAll(ReadOnlyKernelArray.Of(info.ReadFlattened()), value => value == 0))
            {
                var rank = Tensor<int>.CreateDefault(info.Shape.ToArray(), a.Shape[a.Rank - 1]);
                return ((Tensor<T>)(object)solution, new Tensor<T>(new[] { 0 }), rank, new Tensor<T>(new[] { 0 }));
            }
        }

        return LeastSquares.Solve(a, b, rcond, driver);
    }

    // ═══════════════════════════════════════════════════════════════════════
    // INVERSES
    // ═══════════════════════════════════════════════════════════════════════

    /// <summary>Matrix inverse.</summary>
    /// <remarks>Throws an <see cref="ArgumentException"/> when a pivot is exactly zero. A matrix that is singular only up to
    /// rounding gives a result without correct digits, as in NumPy and PyTorch; <see cref="Cond{T}(Tensor{T}, object)"/> tells.</remarks>
    public static Tensor<T> Inv<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var input0 = input;
            if (Traced("Linalg.Inv", _ => Inv(input0), out var traced, input0)) return traced;
        }

        var result = LinalgInverses.Inv(Computed(input));
        NoteOutsideTrace("Linalg.Inv", result, input);
        DifferentiableOps.RecordUnary("Linalg.Inv", result, input, LinalgBackward.FirstOrder("Linalg.Inv", LinalgBackward.InvBackward<T>()));
        return result;
    }

    /// <summary>Inverse with <c>info</c> per batch element (no throw on singular).</summary>
    public static (Tensor<T> Inverse, Tensor<int> Info) InvEx<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var input0 = input;
            if (TracedWithInfo("Linalg.InvEx", _ => InvEx(input0), out var traced, out var status, input0)) return (traced, status);
        }

        var (inverse, info) = InvExCore(Computed(input));
        NoteOutsideTrace("Linalg.InvEx", inverse, input);
        DifferentiableOps.RecordUnary("Linalg.InvEx", inverse, input, LinalgBackward.FirstOrder("Linalg.InvEx", LinalgBackward.InvBackward<T>(info)));
        return (inverse, info);
    }

    private static (Tensor<T> Inverse, Tensor<int> Info) InvExCore<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => LinalgInverses.InvEx(input);

    /// <summary>Moore–Penrose pseudoinverse via SVD.</summary>
    public static Tensor<T> Pinv<T>(Tensor<T> input, double? rcond = null)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, rcond0) = (input, rcond);
            if (Traced("Linalg.Pinv", _ => Pinv(input0, rcond0), out var traced, input0)) return traced;
        }

        var kept = KeptFactors<T>.WhileRecording();
        return WithGradient(
            "Linalg.Pinv", LinalgInverses.Pinv(Computed(input), rcond, SvdMethod.Auto, kept), LinalgBackward.PinvBackward(rcond, kept), input);
    }

    /// <summary>Moore–Penrose pseudoinverse from the singular value decomposition by the given method.</summary>
    /// <param name="input">Matrices of shape (..., M, N).</param>
    /// <param name="method">The algorithm, computed on the CPU. <see cref="SvdMethod.Jacobi"/> keeps the digits of singular values far below the largest one.</param>
    /// <param name="rcond">Singular values up to this fraction of the largest count as zero; null for max(M, N) times the machine epsilon.</param>
    public static Tensor<T> Pinv<T>(Tensor<T> input, SvdMethod method, double? rcond = null)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, method0, rcond0) = (input, method, rcond);
            if (Traced("Linalg.Pinv", _ => Pinv(input0, method0, rcond0), out var traced, input0)) return traced;
        }

        var kept = KeptFactors<T>.WhileRecording();
        return WithGradient(
            "Linalg.Pinv", LinalgInverses.Pinv(Computed(input), rcond, method, kept), LinalgBackward.PinvBackward(rcond, kept), input);
    }

    // ═══════════════════════════════════════════════════════════════════════
    // SCALAR SUMMARIES
    // ═══════════════════════════════════════════════════════════════════════

    /// <summary>Determinant.</summary>
    public static Tensor<T> Det<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var input0 = input;
            if (Traced("Linalg.Det", _ => Det(input0), out var traced, input0)) return traced;
        }

        var result = LinalgScalars.Det(Computed(input));
        NoteOutsideTrace("Linalg.Det", result, input);
        DifferentiableOps.RecordUnary("Linalg.Det", result, input, LinalgBackward.FirstOrder("Linalg.Det", LinalgBackward.DetBackward<T>()));
        return result;
    }

    /// <summary>(sign, log|det|) decomposition — avoids overflow for ill-conditioned matrices.</summary>
    public static (Tensor<T> Sign, Tensor<T> LogAbsDet) SlogDet<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var input0 = input;
            if (Traced("Linalg.SlogDet", engine =>
                {
                    var (sign, logAbs) = SlogDet(input0);
                    return Packed(engine, sign, logAbs);
                }, out var traced, input0))
            {
                int offset = 0;
                int[] shape = Like(input0);
                if (shape.Length == 0) shape = new[] { 1 };
                return (Next(traced, ref offset, shape), Next(traced, ref offset, shape));
            }
        }

        var (sign, logAbs) = LinalgScalars.SlogDet(Computed(input));
        // Record backward on the log-abs branch (sign has zero gradient).
        NoteOutsideTrace("Linalg.SlogDet", logAbs, input);
        DifferentiableOps.RecordUnary("Linalg.SlogDet", logAbs, input, LinalgBackward.FirstOrder("Linalg.SlogDet", LinalgBackward.SlogDetBackward<T>()));
        return (sign, logAbs);
    }

    /// <summary>The number of singular values above max(atol, rtol times the largest one).</summary>
    /// <param name="input">Matrices of shape (..., M, N).</param>
    /// <param name="atol">Absolute tolerance; null for 0.</param>
    /// <param name="rtol">Relative tolerance; null for max(M, N) times the machine epsilon, or 0 when atol is positive.</param>
    /// <param name="hermitian">True for symmetric matrices: reads the lower triangle and uses the eigenvalues, which is faster.</param>
    public static Tensor<int> MatrixRank<T>(Tensor<T> input, double? atol = null, double? rtol = null, bool hermitian = false)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, atol0, rtol0, hermitian0) = (input, atol, rtol, hermitian);
            if (TracedWithInfoWithoutGradient("Linalg.MatrixRank", _ => (new Tensor<T>(new[] { 1 }), MatrixRank(input0, atol0, rtol0, hermitian0)), out Tensor<T>? _, out var info, input0)) return info;
        }

        return LinalgScalars.MatrixRank(Computed(input), atol, rtol, hermitian);
    }

    /// <summary>The number of singular values above max(atol, rtol times the largest one), by the given method.</summary>
    /// <param name="input">Matrices of shape (..., M, N).</param>
    /// <param name="method">The algorithm, computed on the CPU. <see cref="SvdMethod.Jacobi"/> keeps the digits of singular values far below the largest one.</param>
    /// <param name="atol">Absolute tolerance; null for 0.</param>
    /// <param name="rtol">Relative tolerance; null for max(M, N) times the machine epsilon, or 0 when atol is positive.</param>
    /// <param name="hermitian">True for symmetric matrices: reads the lower triangle and uses the eigenvalues instead of the method.</param>
    public static Tensor<int> MatrixRank<T>(
        Tensor<T> input, SvdMethod method, double? atol = null, double? rtol = null, bool hermitian = false)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, method0, atol0, rtol0, hermitian0) = (input, method, atol, rtol, hermitian);
            if (TracedWithInfoWithoutGradient("Linalg.MatrixRank", _ => (new Tensor<T>(new[] { 1 }), MatrixRank(input0, method0, atol0, rtol0, hermitian0)), out Tensor<T>? _, out var info, input0)) return info;
        }

        return LinalgScalars.MatrixRank(Computed(input), atol, rtol, hermitian, method);
    }

    /// <summary>Condition number. <paramref name="p"/> ∈ {1, 2, ∞, -1, -2, -∞, "fro", "nuc"}.</summary>
    public static Tensor<T> Cond<T>(Tensor<T> input, object p = null!)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, p0) = (input, p);
            if (Traced("Linalg.Cond", _ => Cond(input0, p0), out var traced, input0)) return traced;
        }

        var kept = KeptFactors<T>.WhileRecording();
        return WithGradient(
            "Linalg.Cond", LinalgScalars.Cond(Computed(input), p, SvdMethod.Auto, kept), LinalgBackward.CondBackward(p ?? 2.0, kept), input);
    }

    /// <summary>Condition number, with the singular values of the orders 2, -2, "fro" and "nuc" by the given method.</summary>
    /// <param name="input">Matrices of shape (..., M, N).</param>
    /// <param name="method">The algorithm, computed on the CPU. <see cref="SvdMethod.Jacobi"/> keeps the digits of singular values far below the largest one.</param>
    /// <param name="p">One of 1, 2, ∞, -1, -2, -∞, "fro" and "nuc"; null for 2.</param>
    public static Tensor<T> Cond<T>(Tensor<T> input, SvdMethod method, object p = null!)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, method0, p0) = (input, method, p);
            if (Traced("Linalg.Cond", _ => Cond(input0, method0, p0), out var traced, input0)) return traced;
        }

        var kept = KeptFactors<T>.WhileRecording();
        return WithGradient(
            "Linalg.Cond", LinalgScalars.Cond(Computed(input), p, method, kept), LinalgBackward.CondBackward(p ?? 2.0, kept), input);
    }

    // ═══════════════════════════════════════════════════════════════════════
    // NORMS
    // ═══════════════════════════════════════════════════════════════════════

    /// <summary>
    /// Vector norm for one dimension, matrix norm for two; without order and dimensions the 2-norm of all entries.
    /// </summary>
    public static Tensor<T> Norm<T>(Tensor<T> input, object ord = null!, int[] dim = null!, bool keepDim = false)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, ord0, dim0, keepDim0) = (input, ord, dim, keepDim);
            if (Traced("Linalg.Norm", _ => Norm(input0, ord0, dim0, keepDim0), out var traced, input0)) return traced;
        }

        var kept = KeptFactors<T>.WhileRecording();
        var result = LinalgNorms.Norm(Computed(input), ord, dim, keepDim, SvdMethod.Auto, kept);
        RecordNorm(result, input, ord, dim, kept);
        return result;
    }

    /// <summary>The norm with the singular values of the matrix orders 2, -2 and "nuc" by the given method.</summary>
    /// <param name="input">The tensor.</param>
    /// <param name="method">The algorithm, computed on the CPU. <see cref="SvdMethod.Jacobi"/> keeps the digits of singular values far below the largest one.</param>
    /// <param name="ord">The order; null for the 2-norm of the entries.</param>
    /// <param name="dim">One dimension for a vector norm, two for a matrix norm.</param>
    /// <param name="keepDim">True to keep the reduced dimensions with size 1.</param>
    public static Tensor<T> Norm<T>(
        Tensor<T> input, SvdMethod method, object ord = null!, int[] dim = null!, bool keepDim = false)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, method0, ord0, dim0, keepDim0) = (input, method, ord, dim, keepDim);
            if (Traced("Linalg.Norm", _ => Norm(input0, method0, ord0, dim0, keepDim0), out var traced, input0)) return traced;
        }

        var kept = KeptFactors<T>.WhileRecording();
        var result = LinalgNorms.Norm(Computed(input), ord, dim, keepDim, method, kept);
        RecordNorm(result, input, ord, dim, kept);
        return result;
    }

    private static void RecordNorm<T>(Tensor<T> result, Tensor<T> input, object? ord, int[]? dim, KeptFactors<T>? kept)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (input.Rank == 1 || dim is { Length: 1 } || ord is null && dim is null)
            RecordVectorNorm("Linalg.Norm", result, input, LinalgNorms.ToDoubleOrd(ord, 2.0), dim);
        else
            RecordMatrixNorm("Linalg.Norm", result, input, ord, dim, kept);
    }

    /// <summary>Vector norm along specified dimension(s).</summary>
    public static Tensor<T> VectorNorm<T>(Tensor<T> input, double ord = 2.0, int[] dim = null!, bool keepDim = false)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, ord0, dim0, keepDim0) = (input, ord, dim, keepDim);
            if (Traced("Linalg.VectorNorm", _ => VectorNorm(input0, ord0, dim0, keepDim0), out var traced, input0)) return traced;
        }

        var result = LinalgNorms.VectorNorm(Computed(input), ord, dim, keepDim);
        RecordVectorNorm("Linalg.VectorNorm", result, input, ord, dim);
        return result;
    }

    /// <summary>Matrix norm. <paramref name="ord"/> ∈ {1, 2, ∞, -1, -2, -∞, "fro", "nuc"}.</summary>
    public static Tensor<T> MatrixNorm<T>(Tensor<T> input, object ord = null!, int[] dim = null!, bool keepDim = false)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, ord0, dim0, keepDim0) = (input, ord, dim, keepDim);
            if (Traced("Linalg.MatrixNorm", _ => MatrixNorm(input0, ord0, dim0, keepDim0), out var traced, input0)) return traced;
        }

        var kept = KeptFactors<T>.WhileRecording();
        var result = LinalgNorms.MatrixNorm(Computed(input), ord, dim, keepDim, SvdMethod.Auto, kept);
        RecordMatrixNorm("Linalg.MatrixNorm", result, input, ord, dim, kept);
        return result;
    }

    /// <summary>Matrix norm, with the singular values of the orders 2, -2 and "nuc" by the given method.</summary>
    /// <param name="input">Matrices of shape (..., M, N).</param>
    /// <param name="method">The algorithm, computed on the CPU. <see cref="SvdMethod.Jacobi"/> keeps the digits of singular values far below the largest one.</param>
    /// <param name="ord">One of 1, 2, ∞, -1, -2, -∞, "fro" and "nuc"; null for "fro".</param>
    /// <param name="dim">The two dimensions of the matrices; null for the last two.</param>
    /// <param name="keepDim">True to keep the reduced dimensions with size 1.</param>
    public static Tensor<T> MatrixNorm<T>(
        Tensor<T> input, SvdMethod method, object ord = null!, int[] dim = null!, bool keepDim = false)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, method0, ord0, dim0, keepDim0) = (input, method, ord, dim, keepDim);
            if (Traced("Linalg.MatrixNorm", _ => MatrixNorm(input0, method0, ord0, dim0, keepDim0), out var traced, input0)) return traced;
        }

        var kept = KeptFactors<T>.WhileRecording();
        var result = LinalgNorms.MatrixNorm(Computed(input), ord, dim, keepDim, method, kept);
        RecordMatrixNorm("Linalg.MatrixNorm", result, input, ord, dim, kept);
        return result;
    }

    private static readonly int[] LastTwo = { -2, -1 };

    private static void RecordVectorNorm<T>(string method, Tensor<T> result, Tensor<T> input, double ord, int[]? dim)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => RecordWhereItExists(method, result, input, LinalgBackward.EntryNormBackward<T>(ord, dim));

    // The Frobenius norm of a matrix is the 2-norm of its entries.
    private static void RecordMatrixNorm<T>(
        string method, Tensor<T> result, Tensor<T> input, object? ord, int[]? dim, KeptFactors<T>? kept)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => RecordWhereItExists(method, result, input, ord is null or "fro"
            ? LinalgBackward.EntryNormBackward<T>(2.0, dim ?? LastTwo)
            : LinalgBackward.MatrixNormBackward<T>(ord, dim ?? LastTwo, kept));

    // ═══════════════════════════════════════════════════════════════════════
    // STRUCTURAL
    // ═══════════════════════════════════════════════════════════════════════

    /// <summary>A^n for integer n (including negative via Inv).</summary>
    public static Tensor<T> MatrixPower<T>(Tensor<T> input, int n)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, n0) = (input, n);
            if (Traced("Linalg.MatrixPower", _ => MatrixPower(input0, n0), out var traced, input0)) return traced;
        }

        var result = LinalgStructural.MatrixPower(Computed(input), n);
        NoteOutsideTrace("Linalg.MatrixPower", result, input);
        DifferentiableOps.RecordUnary("Linalg.MatrixPower", result, input,
            LinalgBackward.FirstOrder("Linalg.MatrixPower", LinalgBackward.MatrixPowerBackward<T>()), savedState: new object[] { n });
        return result;
    }

    /// <summary>Matrix exponential via Padé scaling-and-squaring.</summary>
    public static Tensor<T> MatrixExp<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var input0 = input;
            if (Traced("Linalg.MatrixExp", _ => MatrixExp(input0), out var traced, input0)) return traced;
        }

        return WithGradient("Linalg.MatrixExp", MatrixExpCore(Computed(input)), LinalgBackward.MatrixExpBackward<T>(), input);
    }

    private static Tensor<T> MatrixExpCore<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => LinalgStructural.MatrixExp(input);

    /// <summary>Multiple matrix multiplication with optimal parenthesization (dynamic programming).</summary>
    public static Tensor<T> MultiDot<T>(IReadOnlyList<Tensor<T>> matrices)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var matrices0 = ToArray(matrices);
            if (Traced("Linalg.MultiDot", _ => MultiDot(matrices0), out var traced, matrices0)) return traced;
        }

        return WithGradient("Linalg.MultiDot", MultiDotCore(Computed(matrices)), LinalgBackward.MultiDotBackward<T>(), ToArray(matrices));
    }

    private static Tensor<T> MultiDotCore<T>(IReadOnlyList<Tensor<T>> matrices)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => LinalgStructural.MultiDot(matrices);

    /// <summary>3D cross product along <paramref name="dim"/>.</summary>
    public static Tensor<T> Cross<T>(Tensor<T> a, Tensor<T> b, int dim = -1)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (a0, b0, dim0) = (a, b, dim);
            if (Traced("Linalg.Cross", _ => Cross(a0, b0, dim0), out var traced, a0, b0)) return traced;
        }

        return WithGradient("Linalg.Cross", CrossCore(Computed(a), Computed(b), dim), LinalgBackward.CrossBackward<T>(dim), a, b);
    }

    private static Tensor<T> CrossCore<T>(Tensor<T> a, Tensor<T> b, int dim)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => LinalgStructural.Cross(a, b, dim);

    /// <summary>Vandermonde matrix.</summary>
    public static Tensor<T> Vander<T>(Tensor<T> x, int? n = null, bool increasing = false)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (x0, n0, increasing0) = (x, n, increasing);
            if (Traced("Linalg.Vander", _ => Vander(x0, n0, increasing0), out var traced, x0)) return traced;
        }

        return WithGradient("Linalg.Vander", VanderCore(Computed(x), n, increasing), LinalgBackward.VanderBackward<T>(increasing), x);
    }

    private static Tensor<T> VanderCore<T>(Tensor<T> x, int? n, bool increasing)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => LinalgStructural.Vander(x, n, increasing);

    /// <summary>
    /// The first columns of the product of Householder reflections, with the shape of <paramref name="reflectors"/>, as
    /// torch.linalg.householder_product.
    /// </summary>
    public static Tensor<T> HouseholderProduct<T>(Tensor<T> reflectors, Tensor<T> tau)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (reflectors0, tau0) = (reflectors, tau);
            if (Traced("Linalg.HouseholderProduct", _ => HouseholderProduct(reflectors0, tau0), out var traced, reflectors0, tau0)) return traced;
        }

        return WithGradient("Linalg.HouseholderProduct", HouseholderProductCore(Computed(reflectors), Computed(tau)), LinalgBackward.HouseholderProductBackward<T>(), reflectors, tau);
    }

    private static Tensor<T> HouseholderProductCore<T>(Tensor<T> reflectors, Tensor<T> tau)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => LinalgStructural.HouseholderProduct(reflectors, tau);

    /// <summary>Extract diagonal along specified axes.</summary>
    public static Tensor<T> Diagonal<T>(Tensor<T> input, int offset = 0, int dim1 = -2, int dim2 = -1)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, offset0, dim10, dim20) = (input, offset, dim1, dim2);
            if (Traced("Linalg.Diagonal", _ => Diagonal(input0, offset0, dim10, dim20), out var traced, input0)) return traced;
        }

        return WithGradient("Linalg.Diagonal", DiagonalCore(Computed(input), offset, dim1, dim2), LinalgBackward.DiagonalBackward<T>(offset, dim1, dim2), input);
    }

    private static Tensor<T> DiagonalCore<T>(Tensor<T> input, int offset, int dim1, int dim2)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => LinalgStructural.Diagonal(input, offset, dim1, dim2);

    /// <summary>Dot product along a specified dimension.</summary>
    public static Tensor<T> VecDot<T>(Tensor<T> a, Tensor<T> b, int dim = -1)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (a0, b0, dim0) = (a, b, dim);
            if (Traced("Linalg.VecDot", _ => VecDot(a0, b0, dim0), out var traced, a0, b0)) return traced;
        }

        return WithGradient("Linalg.VecDot", VecDotCore(Computed(a), Computed(b), dim), LinalgBackward.VecDotBackward<T>(dim), a, b);
    }

    private static Tensor<T> VecDotCore<T>(Tensor<T> a, Tensor<T> b, int dim)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => LinalgStructural.VecDot(a, b, dim);

    /// <summary>Multilinear-tensor inverse under a specified number of trailing axes.</summary>
    public static Tensor<T> TensorInv<T>(Tensor<T> input, int ind = 2)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (input0, ind0) = (input, ind);
            if (Traced("Linalg.TensorInv", _ => TensorInv(input0, ind0), out var traced, input0)) return traced;
        }

        return WithGradient("Linalg.TensorInv", TensorInvCore(Computed(input), ind), LinalgBackward.TensorInvBackward<T>(), input);
    }

    private static Tensor<T> TensorInvCore<T>(Tensor<T> input, int ind)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        using var noGradient = new NoGradScope<T>();
        return LinalgStructural.TensorInv(input, ind);
    }

    /// <summary>Solve a multilinear-tensor equation.</summary>
    public static Tensor<T> TensorSolve<T>(Tensor<T> a, Tensor<T> b, int[] dims = null!)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (a0, b0, dims0) = (a, b, dims);
            if (Traced("Linalg.TensorSolve", _ => TensorSolve(a0, b0, dims0), out var traced, a0, b0)) return traced;
        }

        return WithGradient("Linalg.TensorSolve", TensorSolveCore(Computed(a), Computed(b), dims), LinalgBackward.VectorSolveBackward<T>(), a, b);
    }

    private static Tensor<T> TensorSolveCore<T>(Tensor<T> a, Tensor<T> b, int[] dims)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        using var noGradient = new NoGradScope<T>();
        return LinalgStructural.TensorSolve(a, b, dims);
    }

    // ═══════════════════════════════════════════════════════════════════════
    // ITERATIVE SOLVERS (bonus — beyond PyTorch)
    // ═══════════════════════════════════════════════════════════════════════

    /// <summary>
    /// Preconditioned conjugate gradient. Solves <c>A·x = b</c> for SPD <c>A</c>.
    /// This ships beyond PyTorch's surface (scipy territory there).
    /// </summary>
    public static Tensor<T> CG<T>(Tensor<T> a, Tensor<T> b, int maxIter = 1000, double tol = 1e-6,
        Func<Tensor<T>, Tensor<T>>? preconditioner = null)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (a0, b0, maxIter0, tol0, preconditioner0) = (a, b, maxIter, tol, preconditioner);
            if (Traced("Linalg.CG", _ => CG(a0, b0, maxIter0, tol0, preconditioner0), out var traced, a0, b0)) return traced;
        }

        return WithGradient("Linalg.CG", CGCore(Computed(a), Computed(b), maxIter, tol, preconditioner), LinalgBackward.VectorSolveBackward<T>(), a, b);
    }

    private static Tensor<T> CGCore<T>(Tensor<T> a, Tensor<T> b, int maxIter, double tol, Func<Tensor<T>, Tensor<T>>? preconditioner)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        using var noGradient = new NoGradScope<T>();
        return IterativeSolvers.CG(a, b, maxIter, tol, preconditioner);
    }

    /// <summary>Generalized Minimum Residual method for general linear systems.</summary>
    public static Tensor<T> GMRES<T>(Tensor<T> a, Tensor<T> b, int maxIter = 1000, int restart = 30, double tol = 1e-6,
        Func<Tensor<T>, Tensor<T>>? preconditioner = null)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (a0, b0, maxIter0, restart0, tol0, preconditioner0) = (a, b, maxIter, restart, tol, preconditioner);
            if (Traced("Linalg.GMRES", _ => GMRES(a0, b0, maxIter0, restart0, tol0, preconditioner0), out var traced, a0, b0)) return traced;
        }

        return WithGradient("Linalg.GMRES", GMRESCore(Computed(a), Computed(b), maxIter, restart, tol, preconditioner), LinalgBackward.VectorSolveBackward<T>(), a, b);
    }

    private static Tensor<T> GMRESCore<T>(Tensor<T> a, Tensor<T> b, int maxIter, int restart, double tol, Func<Tensor<T>, Tensor<T>>? preconditioner)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        using var noGradient = new NoGradScope<T>();
        return IterativeSolvers.GMRES(a, b, maxIter, restart, tol, preconditioner);
    }

    /// <summary>BiConjugate Gradient Stabilized for general linear systems.</summary>
    public static Tensor<T> BiCGSTAB<T>(Tensor<T> a, Tensor<T> b, int maxIter = 1000, double tol = 1e-6,
        Func<Tensor<T>, Tensor<T>>? preconditioner = null)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.IsActive)
        {
            var (a0, b0, maxIter0, tol0, preconditioner0) = (a, b, maxIter, tol, preconditioner);
            if (Traced("Linalg.BiCGSTAB", _ => BiCGSTAB(a0, b0, maxIter0, tol0, preconditioner0), out var traced, a0, b0)) return traced;
        }

        return WithGradient("Linalg.BiCGSTAB", BiCGSTABCore(Computed(a), Computed(b), maxIter, tol, preconditioner), LinalgBackward.VectorSolveBackward<T>(), a, b);
    }

    private static Tensor<T> BiCGSTABCore<T>(Tensor<T> a, Tensor<T> b, int maxIter, double tol, Func<Tensor<T>, Tensor<T>>? preconditioner)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        using var noGradient = new NoGradScope<T>();
        return IterativeSolvers.BiCGSTAB(a, b, maxIter, tol, preconditioner);
    }
}
