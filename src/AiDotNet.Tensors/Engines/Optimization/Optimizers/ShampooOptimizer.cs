using System;
using System.Buffers;
using System.Collections.Generic;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Optimization.Optimizers;

/// <summary>
/// Shampoo (Gupta et al., 2018) — full-matrix preconditioned gradient method.
///
/// For a parameter of shape <c>[d1, d2]</c>, maintains two preconditioner accumulators
/// <c>L (d1×d1)</c> and <c>R (d2×d2)</c>:
///   L_t = L_{t-1} + g · gᵀ
///   R_t = R_{t-1} + gᵀ · g
/// and applies the Kronecker-factored preconditioned update
///   p ← p − lr · L^(-1/4) · g · R^(-1/4)
///
/// Inverse-fourth-root is computed via symmetric eigendecomposition (Jacobi sweep,
/// suitable for the small/medium per-layer matrices typical in transformers).
/// To amortise the cost, the inverse roots are recomputed only every
/// <c>precondition_freq</c> steps and cached. For 1-D parameters or matrices wider
/// than <c>max_precondition_dim</c>, the optimizer falls back to a diagonal AdaGrad-
/// style preconditioner (equivalent to Shampoo on a diagonal matrix), which is the
/// standard Block-Diagonal Shampoo recommendation.
/// </summary>
public sealed class ShampooOptimizer : OptimizerBase
{
    private static readonly Dictionary<string, double> _defaults = new Dictionary<string, double>
    {
        ["lr"] = 1e-2,
        ["momentum"] = 0.9,
        ["weight_decay"] = 0.0,
        ["eps"] = 1e-12,
        ["precondition_freq"] = 10.0,    // recompute L^-1/4, R^-1/4 every N steps
        ["max_precondition_dim"] = 1024.0, // axes wider than this fall back to diagonal
    };
    private static readonly string[] _stateNames = new[] { "step" };
    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, double> Defaults => _defaults;
    /// <inheritdoc />
    protected override IReadOnlyList<string> StateNames => _stateNames;

    /// <summary>
    /// User must declare each parameter's matrix shape <c>[d1, d2]</c> (or 1-D length)
    /// because the wrapper sees flat <see cref="float"/>[] buffers. <see cref="Add2DParameter"/>
    /// records the shape so Shampoo can build correctly-sized preconditioners.
    /// </summary>
    public ParamGroup Add2DParameter(int d1, int d2, float[] parameter, float[] gradient,
                                     IDictionary<string, double>? overrides = null)
    {
        if (d1 * d2 != parameter.Length)
            throw new ArgumentException($"d1 * d2 = {d1 * d2} != parameter.Length = {parameter.Length}.");
        var group = AddParamGroup(overrides);
        group.AddParameter(parameter, gradient);
        _shapes[(ParamGroups.Count - 1, group.Parameters.Count - 1)] = (d1, d2);
        return group;
    }

    /// <summary>
    /// Add a rank-2 parameter tensor ([d1, d2]) for full-matrix preconditioning, updated in place; its gradient comes
    /// from <see cref="OptimizerBase.Step(IReadOnlyDictionary{Tensor{float}, Tensor{float}})"/> (see
    /// <see cref="ParamGroup.AddParameter(Tensor{float})"/>).
    /// </summary>
    public ParamGroup Add2DParameter(Tensor<float> parameter, IDictionary<string, double>? overrides = null)
    {
        if (parameter == null) throw new ArgumentNullException(nameof(parameter));
        if (parameter.Rank != 2)
            throw new ArgumentException($"Expected a rank-2 parameter; got rank {parameter.Rank}.", nameof(parameter));
        var group = AddParamGroup(overrides);
        group.AddParameter(parameter);
        _shapes[(ParamGroups.Count - 1, group.Parameters.Count - 1)] = (parameter.Shape[0], parameter.Shape[1]);
        return group;
    }

    private readonly Dictionary<(int gi, int pi), (int d1, int d2)> _shapes = new();

    /// <inheritdoc />
    public override void Step()
    {
        BeginStep();
        try {
        for (int gi = 0; gi < ParamGroups.Count; gi++)
        {
            var g = ParamGroups[gi];
            float lr = (float)g.LearningRate;
            float momentum = (float)g.GetOption("momentum", 0.9);
            float wd = (float)g.GetOption("weight_decay", 0.0);
            float eps = (float)g.GetOption("eps", 1e-12);
            int preFreq = (int)g.GetOption("precondition_freq", 10.0);
            if (preFreq <= 0)
                throw new ArgumentOutOfRangeException(
                    nameof(preFreq),
                    $"precondition_freq must be > 0 to avoid division-by-zero in step-modulo math; got {preFreq}.");
            int maxDim = (int)g.GetOption("max_precondition_dim", 1024.0);
            if (maxDim <= 0)
                throw new ArgumentOutOfRangeException(
                    nameof(maxDim),
                    $"max_precondition_dim must be > 0; got {maxDim}.");

            for (int pi = 0; pi < g.Parameters.Count; pi++)
            {
                if (!ShouldStep(gi, pi) || StepOnDevice(gi, pi)) continue;
                float[] p = HostParameter(gi, pi);
                var slot = GetOrCreateState(gi, pi, p.Length);
                int step = (slot["step"].IntValue ?? 0) + 1;
                slot["step"].IntValue = step;

                bool has2D = _shapes.TryGetValue((gi, pi), out var shape);
                bool useFull = has2D
                    && shape.d1 <= maxDim && shape.d2 <= maxDim
                    && shape.d1 > 1 && shape.d2 > 1;

                // Sparse fast path for diagonal mode (the dominant case for embedding tables
                // — vocab usually >> max_precondition_dim so Shampoo always falls back to
                // diagonal here). The full-matrix path keeps the dense materialize fallback:
                // sparse outer-product updates to L = Σ g·gᵀ are possible but expensive to
                // implement correctly when sparse indices span multiple matrix columns, and
                // the use case (small param dims that fit under max_precondition_dim) doesn't
                // benefit much from sparse gradients to begin with.
                if (TryGetSparseGradient(gi, pi, out var sIdx, out var sVal, out var sNnz))
                {
                    if (useFull)
                    {
                        // Full-matrix path: scatter sparse values into a pooled dense scratch gradient.
                        float[] dense = ArrayPool<float>.Shared.Rent(p.Length);
                        try
                        {
                            Array.Clear(dense, 0, p.Length);
                            var denseSpan = dense.AsSpan(0, p.Length);
                            for (int k = 0; k < sNnz; k++) denseSpan[sIdx[k]] += sVal[k];
                            if (wd != 0f) for (int i = 0; i < p.Length; i++) denseSpan[i] += wd * p[i];
                            EnsureFullState(slot, shape.d1, shape.d2);
                            UpdateFull(slot, denseSpan, p, shape.d1, shape.d2, step, lr, momentum, preFreq, eps);
                        }
                        finally
                        {
                            ArrayPool<float>.Shared.Return(dense);
                        }
                        continue;
                    }

                    // Diagonal sparse: per-element math, scatter at touched indices.
                    if (sNnz == 0) continue;
                    EnsureDiagonalState(slot, p.Length);
                    var acc = slot["diag_acc"].Tensor!;
                    var mb  = slot["momentum_buffer"].Tensor!;
                    for (int k = 0; k < sNnz; k++)
                    {
                        int i = sIdx[k];
                        float gV = sVal[k];
                        if (wd != 0f) gV += wd * p[i];
                        acc[i] += gV * gV;
                        float invRoot = 1f / MathF.Sqrt(MathF.Sqrt(acc[i] + eps));
                        float pre = gV * invRoot;
                        mb[i] = momentum * mb[i] + pre;
                        p[i] -= lr * mb[i];
                    }
                    continue;
                }

                var grad = DenseGradient(gi, pi, p, wd).Span;

                if (useFull)
                {
                    EnsureFullState(slot, shape.d1, shape.d2);
                    UpdateFull(slot, grad, p, shape.d1, shape.d2, step, lr, momentum, preFreq, eps);
                }
                else
                {
                    EnsureDiagonalState(slot, p.Length);
                    UpdateDiagonal(slot, grad, p, lr, momentum, eps);
                }
            }
        }
        } finally { EndStep(); }
    }

    private static void EnsureFullState(Dictionary<string, OptimizerStateValue> slot, int d1, int d2)
    {
        if (!slot.ContainsKey("L"))         slot["L"]         = OptimizerStateValue.FromTensor(new float[d1 * d1]);
        if (!slot.ContainsKey("R"))         slot["R"]         = OptimizerStateValue.FromTensor(new float[d2 * d2]);
        if (!slot.ContainsKey("L_inv_root")) slot["L_inv_root"] = OptimizerStateValue.FromTensor(IdentityMatrix(d1));
        if (!slot.ContainsKey("R_inv_root")) slot["R_inv_root"] = OptimizerStateValue.FromTensor(IdentityMatrix(d2));
        if (!slot.ContainsKey("momentum_buffer"))
            slot["momentum_buffer"] = OptimizerStateValue.FromTensor(new float[d1 * d2]);
    }

    private static void EnsureDiagonalState(Dictionary<string, OptimizerStateValue> slot, int length)
    {
        if (!slot.ContainsKey("diag_acc"))
            slot["diag_acc"] = OptimizerStateValue.FromTensor(new float[length]);
        if (!slot.ContainsKey("momentum_buffer"))
            slot["momentum_buffer"] = OptimizerStateValue.FromTensor(new float[length]);
    }

    private static void UpdateDiagonal(
        Dictionary<string, OptimizerStateValue> slot, ReadOnlySpan<float> grad, float[] p,
        float lr, float momentum, float eps)
    {
        var acc = slot["diag_acc"].Tensor!;
        var mb  = slot["momentum_buffer"].Tensor!;
        for (int i = 0; i < p.Length; i++)
        {
            acc[i] += grad[i] * grad[i];
            // Inverse 4th root of a scalar: (acc + eps)^(-1/4) = 1 / sqrt(sqrt(acc + eps)).
            // Adding eps INSIDE both roots keeps the diagonal fallback's first-step magnitude
            // consistent with the full-matrix path's regularised eigendecomposition.
            float invRoot = 1f / MathF.Sqrt(MathF.Sqrt(acc[i] + eps));
            float pre = grad[i] * invRoot;
            mb[i] = momentum * mb[i] + pre;
            p[i] -= lr * mb[i];
        }
    }

    private static void UpdateFull(
        Dictionary<string, OptimizerStateValue> slot, ReadOnlySpan<float> grad, float[] p,
        int d1, int d2, int step, float lr, float momentum, int preFreq, float eps)
    {
        var L = slot["L"].Tensor!;
        var R = slot["R"].Tensor!;
        var lInv = slot["L_inv_root"].Tensor!;
        var rInv = slot["R_inv_root"].Tensor!;
        var mb   = slot["momentum_buffer"].Tensor!;

        // L += g · gᵀ   (d1×d1)
        // R += gᵀ · g  (d2×d2)
        // Treat grad as a row-major [d1, d2] matrix g[r*d2+c].
        for (int r = 0; r < d1; r++)
        {
            for (int s = 0; s < d1; s++)
            {
                float acc = 0f;
                for (int c = 0; c < d2; c++) acc += grad[r * d2 + c] * grad[s * d2 + c];
                L[r * d1 + s] += acc;
            }
        }
        for (int a = 0; a < d2; a++)
        {
            for (int b = 0; b < d2; b++)
            {
                float acc = 0f;
                for (int r = 0; r < d1; r++) acc += grad[r * d2 + a] * grad[r * d2 + b];
                R[a * d2 + b] += acc;
            }
        }

        // Refresh the inverse-fourth-roots periodically.
        if (step == 1 || step % preFreq == 0)
        {
            ComputeInverseFourthRoot(L, d1, eps, lInv);
            ComputeInverseFourthRoot(R, d2, eps, rInv);
        }

        // pre = lInv · g · rInv  (d1×d2), fused directly into momentum_buffer and p using a single pooled tmp.
        int total = d1 * d2;
        float[] tmp = ArrayPool<float>.Shared.Rent(total);
        try
        {
            for (int r = 0; r < d1; r++)
            {
                int lRow = r * d1;
                int tRow = r * d2;
                for (int c = 0; c < d2; c++)
                {
                    float acc = 0f;
                    for (int k = 0; k < d1; k++) acc += lInv[lRow + k] * grad[k * d2 + c];
                    tmp[tRow + c] = acc;
                }
            }
            for (int r = 0; r < d1; r++)
            {
                int rowOff = r * d2;
                for (int c = 0; c < d2; c++)
                {
                    float acc = 0f;
                    for (int k = 0; k < d2; k++) acc += tmp[rowOff + k] * rInv[k * d2 + c];
                    int idx = rowOff + c;
                    float mVal = momentum * mb[idx] + acc;
                    mb[idx] = mVal;
                    p[idx] -= lr * mVal;
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(tmp);
        }
    }

    /// <summary>Compute <c>(A + ε·I)^(-1/4)</c> for a symmetric PSD matrix via Jacobi eigendecomposition.</summary>
    private static void ComputeInverseFourthRoot(float[] A, int n, float eps, float[] outRoot)
    {
        int nn = n * n;
        double[] S = ArrayPool<double>.Shared.Rent(nn);
        double[] V = Array.Empty<double>();
        double[] lambda = Array.Empty<double>();
        try
        {
            V = ArrayPool<double>.Shared.Rent(nn);
            lambda = ArrayPool<double>.Shared.Rent(n);
            for (int i = 0; i < nn; i++) S[i] = A[i];
            for (int i = 0; i < n; i++) S[i * n + i] += eps;

            Array.Clear(V, 0, nn);
            for (int i = 0; i < n; i++) V[i * n + i] = 1.0;

            // Cyclic Jacobi rotations until off-diagonal Frobenius norm is small.
            const int maxSweeps = 64;
            for (int sweep = 0; sweep < maxSweeps; sweep++)
            {
                double off = 0;
                for (int p = 0; p < n; p++)
                    for (int q = p + 1; q < n; q++) off += S[p * n + q] * S[p * n + q];
                if (off < 1e-20) break;

                for (int p = 0; p < n; p++)
                {
                    for (int q = p + 1; q < n; q++)
                    {
                        double app = S[p * n + p], aqq = S[q * n + q], apq = S[p * n + q];
                        if (Math.Abs(apq) < 1e-15) continue;
                        double tau = (aqq - app) / (2 * apq);
                        double t = tau >= 0 ? 1 / (tau + Math.Sqrt(1 + tau * tau))
                                            : 1 / (tau - Math.Sqrt(1 + tau * tau));
                        double c = 1 / Math.Sqrt(1 + t * t);
                        double s = t * c;
                        for (int i = 0; i < n; i++)
                        {
                            double Sip = S[i * n + p], Siq = S[i * n + q];
                            S[i * n + p] = c * Sip - s * Siq;
                            S[i * n + q] = s * Sip + c * Siq;
                        }
                        for (int j = 0; j < n; j++)
                        {
                            double Spj = S[p * n + j], Sqj = S[q * n + j];
                            S[p * n + j] = c * Spj - s * Sqj;
                            S[q * n + j] = s * Spj + c * Sqj;
                        }
                        S[p * n + q] = 0; S[q * n + p] = 0;
                        for (int i = 0; i < n; i++)
                        {
                            double Vip = V[i * n + p], Viq = V[i * n + q];
                            V[i * n + p] = c * Vip - s * Viq;
                            V[i * n + q] = s * Vip + c * Viq;
                        }
                    }
                }
            }

            // Eigenvalues are now on the diagonal of S; raise each to -1/4 and reconstruct.
            for (int i = 0; i < n; i++)
                lambda[i] = Math.Pow(Math.Max(S[i * n + i], 1e-30), -0.25);

            // outRoot = V · diag(lambda) · Vᵀ
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                {
                    double acc = 0;
                    for (int k = 0; k < n; k++) acc += V[i * n + k] * lambda[k] * V[j * n + k];
                    outRoot[i * n + j] = (float)acc;
                }
        }
        finally
        {
            if (lambda.Length > 0) ArrayPool<double>.Shared.Return(lambda);
            if (V.Length > 0) ArrayPool<double>.Shared.Return(V);
            ArrayPool<double>.Shared.Return(S);
        }
    }

    private static float[] IdentityMatrix(int n)
    {
        var m = new float[n * n];
        for (int i = 0; i < n; i++) m[i * n + i] = 1f;
        return m;
    }
}
