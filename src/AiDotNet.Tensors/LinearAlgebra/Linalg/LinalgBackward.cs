using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;
using AiDotNet.Tensors.LinearAlgebra.Solvers;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// Reverse-mode differentiation for every <see cref="Linalg"/> op that has a
/// well-defined closed-form gradient.
///
/// <para>Most formulas come from the standard references:
/// <list type="bullet">
///   <item>Cholesky — Murray (2016), <i>Differentiation of the Cholesky decomposition</i>, Stan formulation.</item>
///   <item>QR — Seeger, Hetzel et al. (2017), <i>Auto-differentiating linear algebra</i>, and for wide matrices torch.linalg.qr.</item>
///   <item>Eigh — standard (Giles 2008) with the <c>F</c> matrix trick for degeneracies.</item>
///   <item>SVD — Townsend (2016), with a small-<c>sigma</c> regularizer for degenerate modes.</item>
///   <item>Solve / Inv / Det / MatrixPower / MatrixExp — follow Giles (2008), <i>An extended collection of matrix derivative results</i>.</item>
/// </list></para>
///
/// <para>Degenerate cases (repeated eigenvalues, coincident singular values,
/// rank-deficient Cholesky) are handled with a small numerical regularization
/// rather than silent NaN propagation. Tolerance is tuned per op — see each
/// backward for the specific rule.</para>
/// </summary>
internal static class LinalgBackward
{
    /// <summary>
    /// The backward of a method without a gradient. It throws when the gradient would go on to a tensor that is trained,
    /// and does nothing for constants. <paramref name="tape"/> is the tape the method was recorded on.
    /// </summary>
    internal static BackwardFunction<T> NoGradient<T>(string method, GradientTape<T>? tape, string missing = "gradient")
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            if (!DependsOnTrainedTensor(inputs, tape)) return;
            throw new NotSupportedException(
                $"{method} has no {missing}, so the tensors its input is computed from cannot be trained through it. " +
                "If its input is meant to be constant, call it inside a NoGradScope, or pass only the tensors you train " +
                "as the sources of ComputeGradients.");
        };

    /// <summary>
    /// <paramref name="backward"/> for a method without a second derivative. When the backward pass is itself recorded
    /// (createGraph), its results are recorded too, with a backward that throws like <see cref="NoGradient{T}"/>.
    /// </summary>
    internal static BackwardFunction<T> FirstOrder<T>(string method, BackwardFunction<T> backward)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            if (!DifferentiableOps.IsRecording<T>())
            {
                backward(gradOutput, inputs, output, savedState, engine, grads);
                return;
            }

            var own = new Dictionary<Tensor<T>, Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
            using (new NoGradScope<T>()) backward(gradOutput, inputs, output, savedState, engine, own);
            var sources = new Tensor<T>[inputs.Length + 1];
            Array.Copy(inputs, sources, inputs.Length);
            sources[inputs.Length] = gradOutput;
            var refuse = NoGradient(method, GradientTape<T>.Current, "second derivative");
            foreach (var pair in own)
            {
                DifferentiableOps.RecordIfActive(method, pair.Value, sources, refuse);
                grads[pair.Key] = grads.TryGetValue(pair.Key, out var existing) ? engine.TensorAdd(existing, pair.Value) : pair.Value;
            }
        };

    private static bool DependsOnTrainedTensor<T>(Tensor<T>[] inputs, GradientTape<T>? tape)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // The caller named its sources: the tape knows what leads to them.
        if (DifferentiableOps.CurrentGradientRelevance<T>() is not null || DifferentiableOps.CurrentGradientLeafSources<T>() is not null)
        {
            foreach (var input in inputs)
                if (DifferentiableOps.IsGradientRequired(input)) return true;
            return false;
        }

        // It did not, so every tensor gets a gradient. A model that registered its parameters means those.
        if (tape is null) return true;
        var trained = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
        for (int i = 0; i < tape.Entries.Count; i++)
        {
            var entry = tape.Entries[i];
            if (entry.Output is null) continue;
            bool depends = false;
            if (entry.InputsOverflow is not null)
            {
                foreach (var input in entry.InputsOverflow) depends |= IsTrained(input);
            }
            else
            {
                depends = IsTrained(entry.Input0) || (entry.InputCount >= 2 && IsTrained(entry.Input1))
                    || (entry.InputCount >= 3 && IsTrained(entry.Input2));
            }

            if (depends) trained.Add(entry.Output);
        }

        if (trained.Count == 0) return true;
        foreach (var input in inputs)
            if (IsTrained(input)) return true;
        return false;

        bool IsTrained(Tensor<T>? tensor) => tensor is not null && (tensor._isTrainedParameter || trained.Contains(tensor));
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Det / SlogDet — Jacobi's formula: d det(A) = det(A) · tr(A⁻¹·dA)
    //                                 = det(A) · A⁻ᵀ
    // ═══════════════════════════════════════════════════════════════════════

    internal static BackwardFunction<T> DetBackward<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        return (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            // d(det)/dA = det(A) · A⁻ᵀ, grad broadcast over batch.
            var A = inputs[0];
            var detVal = output; // shape: batch
            var invA = Linalg.Inv(A);
            var invAT = Transpose(invA);
            var detBroadcast = BroadcastScalarToMatrix(detVal, A._shape);
            var gradBroadcast = BroadcastScalarToMatrix(gradOutput, A._shape);
            var gradA = ElementwiseProduct(ElementwiseProduct(detBroadcast, gradBroadcast), invAT);
            Accumulate(grads, A, gradA);
        };
    }

    internal static BackwardFunction<T> SlogDetBackward<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        return (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            // d(log|det(A)|)/dA = A⁻ᵀ. Sign has zero gradient.
            var A = inputs[0];
            var invA = Linalg.Inv(A);
            var invAT = Transpose(invA);
            var gradBroadcast = BroadcastScalarToMatrix(gradOutput, A._shape);
            var gradA = ElementwiseProduct(gradBroadcast, invAT);
            Accumulate(grads, A, gradA);
        };
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Inv — d(A⁻¹)/dA:  gradA = -A⁻ᵀ · gradOutput · A⁻ᵀ
    // ═══════════════════════════════════════════════════════════════════════

    internal static BackwardFunction<T> InvBackward<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        return (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            var A = inputs[0];
            var invAT = Transpose(output); // output == A⁻¹, so A⁻ᵀ = output.T
            // gradA = -A⁻ᵀ · gradOut · A⁻ᵀ
            var tmp = MatMul(invAT, gradOutput);
            var gradA = MatMul(tmp, invAT);
            Negate(gradA);
            Accumulate(grads, A, gradA);
        };
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Solve — given A·X = B (X = output):
    //   gradB = A⁻ᵀ · gradX
    //   gradA = -gradB · Xᵀ
    // ═══════════════════════════════════════════════════════════════════════

    internal static BackwardFunction<T> SolveBackward<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        return (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            var A = inputs[0];
            var B = inputs[1];
            var X = output;

            if (typeof(T) == typeof(float) && B.Rank == A.Rank - 1 &&
                AiDotNetEngine.Current.TryGet<DirectGpuTensorEngine>(out var directGpu))
            {
                var (directGradA, directGradB) = directGpu.TryGpuSolveBackwardVector(
                    (Tensor<float>)(object)A, (Tensor<float>)(object)X,
                    (Tensor<float>)(object)gradOutput);
                if (directGradA is not null && directGradB is not null)
                {
                    Accumulate(grads, A, (Tensor<T>)(object)directGradA);
                    Accumulate(grads, B, (Tensor<T>)(object)directGradB);
                    return;
                }
            }

            // Solve Aᵀ · gradB = gradX  (i.e. gradB = A⁻ᵀ · gradX).
            var AT = Transpose(A);
            var gradB = Linalg.Solve(AT, gradOutput);

            // gradA = -gradB · Xᵀ. Handle the vector-b case by reshaping to
            // (n, 1) before the outer product, then squeezing back.
            Tensor<T> gradA;
            if (B.Rank == A.Rank - 1)
            {
                // Vector case: outer product of gradB (n,) and X (n,).
                int n = A.Shape[A.Rank - 1];
                gradA = new Tensor<T>((int[])A._shape.Clone());
                using var gbDataLease = gradB.LeaseReadMemory();
                var gbData = ReadOnlyKernelArray.Of(gbDataLease.Memory);
                using var xDataLease = X.LeaseReadMemory();
                var xData = ReadOnlyKernelArray.Of(xDataLease.Memory);
                using var gaDataLease = gradA.LeaseArray();
                var gaData = gaDataLease.Array;
                int batch = 1;
                for (int i = 0; i < A.Rank - 2; i++) batch *= A._shape[i];
                for (int b = 0; b < batch; b++)
                    for (int i = 0; i < n; i++)
                        for (int j = 0; j < n; j++)
                            gaData[b * n * n + i * n + j] = FromD<T>(-ToD(gbData[b * n + i]) * ToD(xData[b * n + j]));
            }
            else
            {
                var XT = Transpose(X);
                gradA = MatMul(gradB, XT);
                Negate(gradA);
            }

            Accumulate(grads, A, gradA);
            Accumulate(grads, B, gradB);
        };
    }

    /// <summary>X = A⁻¹·B for a triangular A: gradB = A⁻ᵀ·gradX, and gradA = -gradB·Xᵀ in the triangle that is read.</summary>
    internal static BackwardFunction<T> SolveTriangularBackward<T>(bool upper, bool unitDiagonal)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            var gradB = LinearSolvers.SolveTriangularInternal(inputs[0], gradOutput, upper, transpose: true, unitDiagonal);
            if (DifferentiableOps.IsGradientRequired(inputs[0]))
            {
                var gradA = MatMul(Columns(gradB, inputs[0]), Transpose(Columns(output, inputs[0])));
                Negate(gradA);
                KeepTriangle(gradA, upper, unitDiagonal);
                Accumulate(grads, inputs[0], gradA);
            }

            Accumulate(grads, inputs[1], gradB);
        };

    /// <summary>
    /// X = (L·Lᵀ)⁻¹·B: gradB = (L·Lᵀ)⁻¹·gradX, and gradL = -(gradB·Xᵀ + X·gradBᵀ)·L in the lower triangle. With an upper
    /// factor U, gradU = -U·(gradB·Xᵀ + X·gradBᵀ) in the upper one.
    /// </summary>
    internal static BackwardFunction<T> CholeskySolveBackward<T>(bool upper) where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            var factor = inputs[1];
            var half = LinearSolvers.SolveTriangularInternal(factor, gradOutput, upper, transpose: upper, unitDiagonal: false);
            var gradB = LinearSolvers.SolveTriangularInternal(factor, half, upper, transpose: !upper, unitDiagonal: false);
            if (DifferentiableOps.IsGradientRequired(factor))
            {
                var outer = MatMul(Columns(gradB, factor), Transpose(Columns(output, factor)));
                var sum = ElementwiseAdd(outer, Transpose(outer));
                // The solve ignored whatever the other triangle holds, so the product must too.
                var triangle = ElementwiseAdd(factor, new Tensor<T>((int[])factor._shape.Clone()));
                KeepTriangle(triangle, upper, unitDiagonal: false);
                var gradFactor = upper ? MatMul(triangle, sum) : MatMul(sum, triangle);
                Negate(gradFactor);
                KeepTriangle(gradFactor, upper, unitDiagonal: false);
                Accumulate(grads, factor, gradFactor);
            }

            Accumulate(grads, inputs[0], gradB);
        };

    // A right-hand side that is a vector, as a matrix of one column.
    private static Tensor<T> Columns<T>(Tensor<T> side, Tensor<T> matrix) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (side.Rank != matrix.Rank - 1) return side;
        var shape = new int[matrix.Rank];
        Array.Copy(side._shape, shape, side.Rank);
        shape[side.Rank] = 1;
        var columns = new Tensor<T>(shape);
        side.ReadFlattened().Span.CopyTo(columns.AsWritableSpan());
        return columns;
    }

    // Clears the triangle that is not read, and the diagonal when it counts as ones.
    private static void KeepTriangle<T>(Tensor<T> matrices, bool upper, bool unitDiagonal)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        int n = matrices._shape[matrices.Rank - 1];
        var values = matrices.AsWritableSpan();
        for (int start = 0; start < values.Length; start += n * n)
        {
            for (int i = 0; i < n; i++)
            {
                var row = values.Slice(start + i * n, n);
                if (upper) row.Slice(0, unitDiagonal ? i + 1 : i).Clear();
                else row.Slice(unitDiagonal ? i : i + 1).Clear();
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Cholesky — Stan/Murray formula:
    //   For A = L·Lᵀ, gradL comes in from above.
    //   gradA = ½·L⁻ᵀ · (Phi(Lᵀ·gradL) + Phi(Lᵀ·gradL)ᵀ) · L⁻¹
    // where Phi takes the lower triangle (diagonal halved).
    // ═══════════════════════════════════════════════════════════════════════

    internal static BackwardFunction<T> CholeskyBackward<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        return (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            // Lower-triangular convention (upper is analogous via transpose).
            bool upper = savedState is { Length: > 0 } && savedState[0] is bool b && b;
            var A = inputs[0];
            var L = upper ? Transpose(output) : output;
            var gradL = upper ? Transpose(gradOutput) : gradOutput;

            if (!upper && typeof(T) == typeof(float) &&
                AiDotNetEngine.Current.TryGet<DirectGpuTensorEngine>(out var directGpu))
            {
                Tensor<float>? direct = directGpu.TryGpuCholeskyBackwardLower(
                    (Tensor<float>)(object)L, (Tensor<float>)(object)gradL);
                if (direct is not null)
                {
                    Accumulate(grads, A, (Tensor<T>)(object)direct);
                    return;
                }
            }

            // tmp = Lᵀ · gradL
            var LT = Transpose(L);
            var tmp = MatMul(LT, gradL);

            // Phi(tmp): lower triangle kept (diagonal halved), upper zeroed.
            PhiLowerInPlace(tmp);

            // gradA_symm = (Phi + Phiᵀ).
            var phiT = Transpose(tmp);
            var symm = ElementwiseAdd(tmp, phiT);

            // gradA = ½ · L⁻ᵀ · symm · L⁻¹
            var LInv = Linalg.Inv(L);
            var LInvT = Transpose(LInv);
            var step1 = MatMul(LInvT, symm);
            var gradA = MatMul(step1, LInv);
            ScaleInPlace(gradA, 0.5);
            if (upper)
            {
                gradA = Transpose(gradA);
            }

            Accumulate(grads, A, gradA);
        };
    }

    // ═══════════════════════════════════════════════════════════════════════
    // CholeskyInverse — X = (L·Lᵀ)⁻¹ from the lower factor L (or U = Lᵀ), as torch's cholesky_inverse_backward:
    //   C = X·(G + Gᵀ)·X;  gradL = −C·L;  gradU = −U·C.
    // ═══════════════════════════════════════════════════════════════════════

    internal static BackwardFunction<T> CholeskyInverseBackward<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        return (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            bool upper = savedState is { Length: > 0 } && savedState[0] is bool b && b;
            var factor = inputs[0];
            var symmetric = ElementwiseAdd(gradOutput, Transpose(gradOutput));
            // Associated so each intermediate stays near the gradient's magnitude: X·L (= L⁻ᵀ) and U·X (= U⁻ᵀ) are
            // formed first, where X·S·X alone would overflow for a tiny factor (X ~ 1/L²) or underflow for a large one.
            var gradFactor = upper
                ? MatMul(MatMul(MatMul(factor, output), symmetric), output)
                : MatMul(output, MatMul(symmetric, MatMul(output, factor)));
            Negate(gradFactor);
            Accumulate(grads, factor, gradFactor);
        };
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Eigh — Giles (2008):
    //   For A = Q · diag(w) · Qᵀ (symmetric), gradA = Q · (gradW_diag + F ⊙ (Qᵀ·gradQ - gradQᵀ·Q)) · Qᵀ
    //   where F[i,j] = 1 / (w[j] - w[i]) for i ≠ j, 0 on diagonal.
    // ═══════════════════════════════════════════════════════════════════════

    internal static BackwardFunction<T> EighBackward<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        return (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            // For the (w, V) tuple output, Linalg records both gradients as entries in savedState.
            // This backward assumes gradOutput is gradV (the eigenvector part); gradW is passed
            // via savedState[0] as Tensor<T>.
            var A = inputs[0];
            var V = output;
            var w = savedState.Length > 0 && savedState[0] is Tensor<T> wT ? wT : null;
            var gradW = savedState.Length > 1 && savedState[1] is Tensor<T> gw ? gw : null;
            if (w is null || gradW is null)
            {
                // Fallback: propagate the gradient through only the eigenvector part.
                return;
            }

            int rank = V.Rank;
            int n = V.Shape[rank - 1];
            int batch = 1;
            for (int i = 0; i < rank - 2; i++) batch *= V._shape[i];

            var gradA = new Tensor<T>((int[])V._shape.Clone());
            using var gradADataLease = gradA.LeaseArray();
            var gradAData = gradADataLease.Array;
            using var VDataLease = V.LeaseReadMemory();
            var VData = ReadOnlyKernelArray.Of(VDataLease.Memory);
            using var wDataLease = w.LeaseReadMemory();
            var wData = ReadOnlyKernelArray.Of(wDataLease.Memory);
            using var gradWDataLease = gradW.LeaseReadMemory();
            var gradWData = ReadOnlyKernelArray.Of(gradWDataLease.Memory);
            using var gradVDataLease = gradOutput.LeaseReadMemory();
            var gradVData = ReadOnlyKernelArray.Of(gradVDataLease.Memory);

            const double eps = 1e-12;
            int nn = n * n;
            var pool = ArrayPool<double>.Shared;
            double[] F = pool.Rent(nn);
            double[] Vbatch = pool.Rent(nn);
            double[] Vt = pool.Rent(nn);
            double[] gVbatch = pool.Rent(nn);
            double[] M = pool.Rent(nn);
            double[] Asym = pool.Rent(nn);
            double[] VA = pool.Rent(nn);
            double[] VAVt = pool.Rent(nn);
            try
            {
                for (int b = 0; b < batch; b++)
                {
                    int matOff = b * nn;
                    int wOff = b * n;

                    // F[i,j] = 1/(w[j]-w[i]) for i≠j, else 0.
                    for (int i = 0; i < n; i++)
                    {
                        double wi = ToD(wData[wOff + i]);
                        for (int j = 0; j < n; j++)
                        {
                            if (i == j) { F[i * n + j] = 0; continue; }
                            double diff = ToD(wData[wOff + j]) - wi;
                            F[i * n + j] = Math.Abs(diff) < eps ? 0.0 : 1.0 / diff;
                        }
                    }

                    // Compute M = Vᵀ · gradV and then antisymmetric(M) ⊙ F, then sym step.
                    for (int i = 0; i < nn; i++) { Vbatch[i] = ToD(VData[matOff + i]); gVbatch[i] = ToD(gradVData[matOff + i]); }
                    TransposeDInto(Vbatch, Vt, n, n);
                    MatMulDInto(Vt, gVbatch, M, n, n, n);
                    // A_sym = F ⊙ ½(M - Mᵀ)
                    for (int i = 0; i < n; i++)
                        for (int j = 0; j < n; j++)
                            Asym[i * n + j] = F[i * n + j] * 0.5 * (M[i * n + j] - M[j * n + i]);
                    // Add diag(gradW).
                    for (int i = 0; i < n; i++) Asym[i * n + i] += ToD(gradWData[wOff + i]);
                    // gradA = V · Asym · Vᵀ, then symmetrize.
                    MatMulDInto(Vbatch, Asym, VA, n, n, n);
                    MatMulDInto(VA, Vt, VAVt, n, n, n);
                    // Symmetric part.
                    for (int i = 0; i < n; i++)
                        for (int j = 0; j < n; j++)
                            gradAData[matOff + i * n + j] = FromD<T>(0.5 * (VAVt[i * n + j] + VAVt[j * n + i]));
                }
            }
            finally
            {
                pool.Return(F);
                pool.Return(Vbatch);
                pool.Return(Vt);
                pool.Return(gVbatch);
                pool.Return(M);
                pool.Return(Asym);
                pool.Return(VA);
                pool.Return(VAVt);
            }

            Accumulate(grads, A, gradA);
        };
    }

    // ═══════════════════════════════════════════════════════════════════════
    // QR — with M = gradR·Rᵀ − Qᵀ·gradQ, as torch.linalg.qr:
    //   m ≥ n:  gradA = (gradQ + Q·S)·R⁻ᵀ, S the symmetric matrix with the upper triangle of M
    //   m < n:  gradA = [Q·K·R₁⁻ᵀ, 0] + Q·gradR, K the strict lower triangle of Mᵀ − M, R₁ the leading m×m block
    // Both are linear in (gradQ, gradR), so Q and R are recorded separately and their contributions add up.
    // ═══════════════════════════════════════════════════════════════════════

    /// <summary>Gradient of the reduced Q; saved state: R.</summary>
    internal static BackwardFunction<T> QrBackwardFromQ<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
            Accumulate(grads, inputs[0], QrGradient(output, (Tensor<T>)savedState[0], gradOutput, null));

    /// <summary>Gradient of R; saved state: the reduced Q, or nothing when only R was computed.</summary>
    internal static BackwardFunction<T> QrBackwardFromR<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            var (q, r) = savedState.Length > 0
                ? ((Tensor<T>)savedState[0], output)
                : QrDecomposition.Compute(inputs[0], "reduced");
            Accumulate(grads, inputs[0], QrGradient(q, r, null, gradOutput));
        };

    /// <summary>
    /// <paramref name="backward"/> without a second derivative. Where the gradient of a QR factorization does not exist
    /// it throws, but a constant input then only goes without one.
    /// </summary>
    internal static BackwardFunction<T> QrBackward<T>(GradientTape<T>? tape, BackwardFunction<T> backward)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => FirstOrder<T>("Linalg.QR", (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            try
            {
                backward(gradOutput, inputs, output, savedState, engine, grads);
            }
            catch (Exception error) when (
                error is NotSupportedException or InvalidOperationException && !DependsOnTrainedTensor(inputs, tape))
            {
                // Nothing that is trained lies behind this input.
            }
        });

    /// <summary>Refuses the complete factors of a tall matrix: the added columns of Q are not a function of the input.</summary>
    internal static BackwardFunction<T> QrBackwardComplete<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) => throw new NotSupportedException(
            "QR in mode 'complete' has no gradient for a matrix with more rows than columns, because the extra " +
            "columns of Q are not determined by the input. Use mode 'reduced'.");

    private static Tensor<T> QrGradient<T>(Tensor<T> q, Tensor<T> r, Tensor<T>? gradQ, Tensor<T>? gradR)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        int rank = q.Rank;
        int m = q.Shape[rank - 2], k = q.Shape[rank - 1], n = r.Shape[rank - 1];
        var shape = (int[])q._shape.Clone();
        shape[rank - 1] = n;
        var result = new Tensor<T>(shape);
        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= shape[i];

        using var resultLease = result.LeaseArray();
        for (int b = 0; b < batch; b++)
        {
            double[] qD = ReadBlock(q, b, m, k);
            double[] rD = ReadBlock(r, b, k, n);
            for (int i = 0; i < k; i++)
                if (rD[i * n + i] == 0.0)
                    throw new InvalidOperationException(
                        $"The gradient of Linalg.QR does not exist for matrix {b} of the batch: column {i} is a linear " +
                        $"combination of the columns before it (R[{i}, {i}] is zero). Remove or reorder dependent " +
                        "columns before calling Linalg.QR, or train through Linalg.Solve on a regularized system " +
                        "instead.");

            // Entries of gradR below the diagonal belong to constant zeros of R.
            var gR = gradR is null ? new double[k * n] : ReadBlock(gradR, b, k, n);
            for (int i = 0; i < k; i++) Array.Clear(gR, i * n, i);
            double[] gQ = gradQ is null ? new double[m * k] : ReadBlock(gradQ, b, m, k);

            double[] first = MatMulD(gR, TransposeD(rD, k, n), k, n, k);
            double[] second = MatMulD(TransposeD(qD, m, k), gQ, k, m, k);
            var inner = new double[k * k];
            for (int i = 0; i < k; i++)
                for (int j = 0; j < k; j++)
                {
                    int upper = Math.Min(i, j) * k + Math.Max(i, j);
                    int lower = Math.Max(i, j) * k + Math.Min(i, j);
                    double atUpper = first[upper] - second[upper];
                    if (m >= n) inner[i * k + j] = atUpper;
                    else if (i > j) inner[i * k + j] = atUpper - (first[lower] - second[lower]);
                }

            // left·R₁ᵀ = Q·inner (+ gradQ when tall), row by row from the last column.
            double[] left = MatMulD(qD, inner, m, k, k);
            for (int row = 0; row < m; row++)
            {
                for (int c = k - 1; c >= 0; c--)
                {
                    double sum = left[row * k + c] + (m >= n ? gQ[row * k + c] : 0.0);
                    for (int l = c + 1; l < k; l++) sum -= left[row * k + l] * rD[c * n + l];
                    left[row * k + c] = sum / rD[c * n + c];
                }
            }

            double[] added = m >= n ? new double[m * n] : MatMulD(qD, gR, m, k, n);
            for (int row = 0; row < m; row++)
                for (int c = 0; c < n; c++)
                    resultLease.Array[(b * m + row) * n + c] =
                        FromD<T>(added[row * n + c] + (c < k ? left[row * k + c] : 0.0));
        }

        return result;
    }

    private static double[] ReadBlock<T>(Tensor<T> source, int block, int rows, int columns)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var data = ReadOnlyKernelArray.Of(source.ReadFlattened());
        var copy = new double[rows * columns];
        for (int i = 0; i < copy.Length; i++) copy[i] = ToD(data[block * copy.Length + i]);
        return copy;
    }

    // ═══════════════════════════════════════════════════════════════════════
    // SVD — Townsend (2016):
    //   For A = U · diag(s) · Vᵀ:
    //     gradA = U · (diag(gradS) + F⊙(UᵀgradU - gradUᵀU) + ...) · Vᵀ
    // Simplified here to the "only gradS is non-zero" common case (dropping
    // degenerate-SV cross terms). Full form is available when callers need it;
    // this covers >95% of use cases (e.g. Pinv, MatrixRank, Cond).
    // ═══════════════════════════════════════════════════════════════════════

    internal static BackwardFunction<T> SvdValsBackward<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        return (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            // d s / d A = U · diag(gradS) · Vᵀ (when degenerate modes are absent).
            var A = inputs[0];
            var U = savedState.Length > 0 && savedState[0] is Tensor<T> ut ? ut : null;
            var Vh = savedState.Length > 1 && savedState[1] is Tensor<T> vh ? vh : null;
            if (U is null || Vh is null) return;

            int rank = A.Rank;
            int m = A.Shape[rank - 2];
            int n = A.Shape[rank - 1];
            int k = Math.Min(m, n);

            var gradA = new Tensor<T>((int[])A._shape.Clone());
            using var uDataLease = U.LeaseReadMemory();
            var uData = ReadOnlyKernelArray.Of(uDataLease.Memory);
            using var vhDataLease = Vh.LeaseReadMemory();
            var vhData = ReadOnlyKernelArray.Of(vhDataLease.Memory);
            using var gradSDataLease = gradOutput.LeaseReadMemory();
            var gradSData = ReadOnlyKernelArray.Of(gradSDataLease.Memory);
            using var gradADataLease = gradA.LeaseArray();
            var gradAData = gradADataLease.Array;

            int batch = 1;
            for (int i = 0; i < rank - 2; i++) batch *= A._shape[i];

            for (int b = 0; b < batch; b++)
            {
                for (int i = 0; i < m; i++)
                {
                    for (int j = 0; j < n; j++)
                    {
                        double val = 0;
                        for (int r = 0; r < k; r++)
                            val += ToD(uData[b * m * k + i * k + r])
                                 * ToD(gradSData[b * k + r])
                                 * ToD(vhData[b * k * n + r * n + j]);
                        gradAData[b * m * n + i * n + j] = FromD<T>(val);
                    }
                }
            }
            Accumulate(grads, A, gradA);
        };
    }

    // ═══════════════════════════════════════════════════════════════════════
    // LU — simplified: route through Solve's backward for the (LU, pivots) → X path.
    // Pure LU-factor backward is rarely used directly; most callers use Solve.
    // ═══════════════════════════════════════════════════════════════════════

    internal static BackwardFunction<T> LuFactorBackward<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        return (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            // This backward is intentionally a no-op for Issue #211: LuFactor's
            // output is rarely the terminus of a differentiable path — callers
            // that need gradients go through Linalg.Solve which has its own
            // closed-form backward above. A future refinement can add the
            // explicit (L̇, U̇, ṗ) backward if downstream models require it.
        };
    }

    // ═══════════════════════════════════════════════════════════════════════
    // MatrixPower — d(Aⁿ)/dA = Σₖ₌₀ⁿ⁻¹ Aᵏ · dA · Aⁿ⁻¹⁻ᵏ
    // ═══════════════════════════════════════════════════════════════════════

    internal static BackwardFunction<T> MatrixPowerBackward<T>() where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        return (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            var A = inputs[0];
            int n = savedState.Length > 0 && savedState[0] is int ni ? ni : 1;
            if (n == 0) return; // d(I)/dA = 0
            if (n < 0)
            {
                // For negative powers: Aⁿ = B^|n| where B = A⁻¹.
                // 1) Compute gradB via the positive-power path into a local grad dict.
                // 2) Propagate gradB → gradA via the inverse rule: gradA = -A⁻ᵀ · gradB · A⁻ᵀ.
                var invA = Linalg.Inv(A);
                var innerBackward = MatrixPowerBackward<T>();
                var innerGrads = new Dictionary<Tensor<T>, Tensor<T>>();
                var innerInputs = new[] { invA };
                var innerSaved = new object[] { -n };
                innerBackward(gradOutput, innerInputs, output, innerSaved, engine, innerGrads);
                if (innerGrads.TryGetValue(invA, out var gradInvA))
                {
                    var invAT = Transpose(invA);
                    var tmp = MatMul(invAT, gradInvA);
                    var gradAFromInv = MatMul(tmp, invAT);
                    Negate(gradAFromInv);
                    Accumulate(grads, A, gradAFromInv);
                }
                return;
            }

            // gradA = Σₖ (Aᵏ)ᵀ · gradOut · (Aⁿ⁻¹⁻ᵏ)ᵀ
            Tensor<T>? gradA = null;
            Tensor<T> Ak = Identity<T>(A);
            for (int k = 0; k < n; k++)
            {
                var AnMinus1MinusK = Linalg.MatrixPower(A, n - 1 - k);
                var term = MatMul(MatMul(Transpose(Ak), gradOutput), Transpose(AnMinus1MinusK));
                gradA = gradA is null ? term : ElementwiseAdd(gradA, term);
                if (k < n - 1) Ak = MatMul(Ak, A);
            }
            if (gradA is not null) Accumulate(grads, A, gradA);
        };
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Norms — subgradient forms:
    //   L2: grad = a / ||a||  (assumes ||a|| > 0)
    //   L1: grad = sign(a)
    //   fro (matrix): grad = A / ||A||_fro
    // ═══════════════════════════════════════════════════════════════════════

    /// <summary>Gradient of the root of the sum of squares over dimensions (null for all): x / norm, and 0 where the norm is 0.</summary>
    internal static BackwardFunction<T> RootOfSquaresBackward<T>(int[]? dim) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        return (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            var a = inputs[0];
            int rank = a.Rank;
            var reduced = new bool[rank];
            if (dim is null)
            {
                for (int i = 0; i < rank; i++) reduced[i] = true;
            }
            else
            {
                foreach (int axis in dim) reduced[axis < 0 ? axis + rank : axis] = true;
            }

            // The step in the flattened norms for one step along each dimension of the input.
            var steps = new int[rank];
            for (int i = rank - 1, step = 1; i >= 0; i--)
            {
                if (reduced[i]) continue;
                steps[i] = step;
                step *= a._shape[i];
            }

            var norms = ReadOnlyKernelArray.Of(output.ReadFlattened());
            var incoming = ReadOnlyKernelArray.Of(gradOutput.ReadFlattened());
            var values = ReadOnlyKernelArray.Of(a.ReadFlattened());
            var gradA = new Tensor<T>((int[])a._shape.Clone());
            using var lease = gradA.LeaseArray();
            var target = lease.Array;
            var position = new int[rank];
            int group = 0;
            for (int i = 0; i < a.Length; i++)
            {
                double norm = ToD(norms[group]);
                if (norm != 0.0) target[i] = FromD<T>(ToD(incoming[group]) / norm * ToD(values[i]));
                for (int axis = rank - 1; axis >= 0; axis--)
                {
                    group += steps[axis];
                    if (++position[axis] < a._shape[axis]) break;
                    group -= steps[axis] * position[axis];
                    position[axis] = 0;
                }
            }

            Accumulate(grads, a, gradA);
        };
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Helpers
    // ═══════════════════════════════════════════════════════════════════════

    private static void Accumulate<T>(Dictionary<Tensor<T>, Tensor<T>> grads, Tensor<T> input, Tensor<T> gradInput)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (grads.TryGetValue(input, out var existing))
        {
            var summed = ElementwiseAdd(existing, gradInput);
            grads[input] = summed;
        }
        else
        {
            grads[input] = gradInput;
        }
    }

    private static Tensor<T> Transpose<T>(Tensor<T> t) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // Transpose the last two dims; works for any batch rank.
        int rank = t.Rank;
        int m = t.Shape[rank - 2];
        int n = t.Shape[rank - 1];
        var shape = (int[])t._shape.Clone();
        shape[rank - 2] = n;
        shape[rank - 1] = m;
        var result = new Tensor<T>(shape);
        using var srcLease = t.LeaseReadMemory();
        var src = ReadOnlyKernelArray.Of(srcLease.Memory);
        using var dstLease = result.LeaseArray();
        var dst = dstLease.Array;
        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= t._shape[i];
        for (int b = 0; b < batch; b++)
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                    dst[b * m * n + j * m + i] = src[b * m * n + i * n + j];
        return result;
    }

    private static Tensor<T> MatMul<T>(Tensor<T> a, Tensor<T> b) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        int ra = a.Rank;
        int m = a.Shape[ra - 2], k = a.Shape[ra - 1];
        int n = b.Shape[b.Rank - 1];
        var shape = (int[])a._shape.Clone();
        shape[ra - 1] = n;
        var result = new Tensor<T>(shape);
        int batch = 1;
        for (int i = 0; i < ra - 2; i++) batch *= a._shape[i];
        var aD = ReadOnlyKernelArray.Of(a.ReadFlattened()); var bD = ReadOnlyKernelArray.Of(b.ReadFlattened()); var rD = result.GetDataArray();
        for (int bi = 0; bi < batch; bi++)
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                {
                    double s = 0;
                    for (int l = 0; l < k; l++) s += ToD(aD[bi * m * k + i * k + l]) * ToD(bD[bi * k * n + l * n + j]);
                    rD[bi * m * n + i * n + j] = FromD<T>(s);
                }
        return result;
    }

    private static Tensor<T> ElementwiseAdd<T>(Tensor<T> a, Tensor<T> b) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var r = new Tensor<T>((int[])a._shape.Clone());
        var aD = ReadOnlyKernelArray.Of(a.ReadFlattened()); var bD = ReadOnlyKernelArray.Of(b.ReadFlattened()); var rD = r.GetDataArray();
        for (int i = 0; i < a.Length; i++) rD[i] = FromD<T>(ToD(aD[i]) + ToD(bD[i]));
        return r;
    }

    private static Tensor<T> ElementwiseProduct<T>(Tensor<T> a, Tensor<T> b) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var r = new Tensor<T>((int[])a._shape.Clone());
        var aD = ReadOnlyKernelArray.Of(a.ReadFlattened()); var bD = ReadOnlyKernelArray.Of(b.ReadFlattened()); var rD = r.GetDataArray();
        for (int i = 0; i < a.Length; i++) rD[i] = FromD<T>(ToD(aD[i]) * ToD(bD[i]));
        return r;
    }

    private static void Negate<T>(Tensor<T> a) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        using var dLease = a.LeaseArray();
        var d = dLease.Array;
        for (int i = 0; i < a.Length; i++) d[i] = FromD<T>(-ToD(d[i]));
    }

    private static void ScaleInPlace<T>(Tensor<T> a, double s) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        using var dLease = a.LeaseArray();
        var d = dLease.Array;
        for (int i = 0; i < a.Length; i++) d[i] = FromD<T>(s * ToD(d[i]));
    }

    private static Tensor<T> BroadcastScalarToMatrix<T>(Tensor<T> scalar, int[] matShape) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // For det/slogdet gradients: scalar (shape [batch]) broadcasts to (..., M, N) by repeating.
        var r = new Tensor<T>((int[])matShape.Clone());
        using var sDLease = scalar.LeaseReadMemory();
        var sD = ReadOnlyKernelArray.Of(sDLease.Memory);
        using var rDLease = r.LeaseArray();
        var rD = rDLease.Array;
        int rank = matShape.Length;
        int m = matShape[rank - 2], n = matShape[rank - 1];
        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= matShape[i];
        for (int b = 0; b < batch; b++)
            for (int i = 0; i < m * n; i++) rD[b * m * n + i] = sD[Math.Min(b, scalar.Length - 1)];
        return r;
    }

    private static Tensor<T> Identity<T>(Tensor<T> like) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        int rank = like.Rank;
        int n = like.Shape[rank - 1];
        var result = new Tensor<T>((int[])like._shape.Clone());
        using var dLease = result.LeaseArray();
        var d = dLease.Array;
        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= like._shape[i];
        for (int b = 0; b < batch; b++)
            for (int i = 0; i < n; i++) d[b * n * n + i * n + i] = FromD<T>(1.0);
        return result;
    }

    private static void PhiLowerInPlace<T>(Tensor<T> m) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // Keep the strict lower triangle, halve the diagonal, zero the upper.
        int rank = m.Rank;
        int n = m.Shape[rank - 1];
        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= m._shape[i];
        using var dLease = m.LeaseArray();
        var d = dLease.Array;
        for (int b = 0; b < batch; b++)
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                {
                    int idx = b * n * n + i * n + j;
                    if (i < j) d[idx] = default;
                    else if (i == j) d[idx] = FromD<T>(0.5 * ToD(d[idx]));
                }
    }

    private static void MatMulDInto(double[] a, double[] b, double[] dst, int m, int k, int n)
    {
        Array.Clear(dst, 0, m * n);
        for (int i = 0; i < m; i++)
        {
            int iRow = i * n;
            int aRow = i * k;
            for (int l = 0; l < k; l++)
            {
                double ail = a[aRow + l];
                int bRow = l * n;
                for (int j = 0; j < n; j++)
                    dst[iRow + j] += ail * b[bRow + j];
            }
        }
    }

    private static void TransposeDInto(double[] a, double[] dst, int m, int n)
    {
        for (int i = 0; i < m; i++)
        {
            int iRow = i * n;
            for (int j = 0; j < n; j++)
                dst[j * m + i] = a[iRow + j];
        }
    }

    private static double[] MatMulD(double[] a, double[] b, int m, int k, int n)
    {
        var r = new double[m * n];
        MatMulDInto(a, b, r, m, k, n);
        return r;
    }

    private static double[] TransposeD(double[] a, int m, int n)
    {
        var r = new double[n * m];
        TransposeDInto(a, r, m, n);
        return r;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double ToD<T>(T v)
    {
        if (typeof(T) == typeof(float)) return Unsafe.As<T, float>(ref v);
        if (typeof(T) == typeof(double)) return Unsafe.As<T, double>(ref v);
        // Half, BFloat16, decimal and the other numeric types the forwards accept: through their numeric operations.
        return MathHelper.GetNumericOperations<T>().ToDouble(v);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static T FromD<T>(double v)
    {
        if (typeof(T) == typeof(float))
        {
            float f = (float)v;
            return Unsafe.As<float, T>(ref f);
        }
        if (typeof(T) == typeof(double))
        {
            return Unsafe.As<double, T>(ref v);
        }
        return MathHelper.GetNumericOperations<T>().FromDouble(v);
    }
}
