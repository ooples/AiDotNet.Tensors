// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.NN.Losses;

/// <summary>
/// The "long tail" of <c>torch.nn.functional</c> losses missing from
/// the engine surface. Each entry mirrors PyTorch's reduction semantics:
/// <c>"none"</c> returns the per-element loss tensor, <c>"mean"</c> averages
/// over every element, <c>"sum"</c> sums everything to a scalar.
/// </summary>
public enum LossReduction
{
    /// <summary>Per-element loss; output has the same shape as input.</summary>
    None,
    /// <summary>Average over all elements; scalar output.</summary>
    Mean,
    /// <summary>Sum over all elements; scalar output.</summary>
    Sum,
}

/// <summary>
/// Functional loss surface added by #223. Engine-level losses
/// (HuberLoss, CTCLoss, CosineSimilarityLoss) already exist on
/// <c>IEngine</c> — this file fills in the remainder PyTorch lists in
/// <c>torch.nn.functional</c>.
/// </summary>
public static class Losses
{
    /// <summary>SmoothL1Loss with the configurable <paramref name="beta"/>
    /// transition point. Mirrors <c>F.smooth_l1_loss</c>; matches Huber
    /// when <c>beta == 1</c>.</summary>
    public static Tensor<T> SmoothL1Loss<T>(Tensor<T> input, Tensor<T> target, double beta = 1.0,
        LossReduction reduction = LossReduction.Mean)
    {
        // beta is the Huber transition point — must be non-negative.
        // beta=0 collapses to plain L1; negative beta would silently
        // add a constant offset to every element on both fast paths
        // and the generic path, returning a value that doesn't
        // correspond to any well-defined loss. Reject up front so
        // both branches see only valid inputs.
        if (beta < 0)
            throw new ArgumentOutOfRangeException(nameof(beta), $"beta must be non-negative; got {beta}.");

        EnsureSameShape(input, target);
        if (typeof(T) == typeof(float))
            return SmoothL1LossFloat(input, target, (float)beta, reduction);
        if (typeof(T) == typeof(double))
            return SmoothL1LossDouble(input, target, beta, reduction);

        var ops = MathHelper.GetNumericOperations<T>();
        var output = new Tensor<T>((int[])input._shape.Clone());
        using var inSpanLease = input.Lease();
        var inSpan = inSpanLease.Span;
        using var tgtSpanLease = target.Lease();
        var tgtSpan = tgtSpanLease.Span;
        using var outSpanLease = output.LeaseWritable();
        var outSpan = outSpanLease.Span;

        // beta == 0 is a degenerate case where the quadratic branch
        // would divide by zero. PyTorch documents this as equivalent
        // to plain L1; we special-case it explicitly so neither the
        // primitive fast paths nor the generic path ever evaluate
        // 0.5·diff²/0. Keeping the branch outside the inner loop also
        // lets the JIT hoist the constant comparison.
        bool isPlainL1 = beta == 0.0;

        // #294 NumericFastPath: bypass per-element INumericOperations<T>
        // dispatch for the float / double primitive cases. Audit
        // measured 4× speedup on this exact loop shape (per-element
        // ToDouble + scalar arithmetic + FromDouble). T is unconstrained
        // here so we pattern-match on the concrete data array.
        using var inArrLease = input.LeaseReadMemory();
        var inArr = ReadOnlyKernelArray.Of(inArrLease.Memory);
        using var tgtArrLease = target.LeaseReadMemory();
        var tgtArr = ReadOnlyKernelArray.Of(tgtArrLease.Memory);
        using var outArrLease = output.LeaseArray();
        var outArr = outArrLease.Array;
        if (inArr is double[] iD && tgtArr is double[] tD && outArr is double[] oD)
        {
            int n = inSpan.Length;
            if (isPlainL1)
            {
                for (int i = 0; i < n; i++) oD[i] = Math.Abs(iD[i] - tD[i]);
            }
            else
            {
                double halfBeta = 0.5 * beta;
                for (int i = 0; i < n; i++)
                {
                    double diff = iD[i] - tD[i];
                    double absDiff = Math.Abs(diff);
                    oD[i] = absDiff < beta ? 0.5 * diff * diff / beta : absDiff - halfBeta;
                }
            }
            return Reduce(output, reduction);
        }
        if (inArr is float[] iF && tgtArr is float[] tF && outArr is float[] oF)
        {
            int n = inSpan.Length;
            if (isPlainL1)
            {
                for (int i = 0; i < n; i++) oF[i] = MathF.Abs(iF[i] - tF[i]);
            }
            else
            {
                float betaF = (float)beta;
                float halfBetaF = 0.5f * betaF;
                for (int i = 0; i < n; i++)
                {
                    float diff = iF[i] - tF[i];
                    float absDiff = MathF.Abs(diff);
                    oF[i] = absDiff < betaF ? 0.5f * diff * diff / betaF : absDiff - halfBetaF;
                }
            }
            return Reduce(output, reduction);
        }

        if (isPlainL1)
        {
            for (int i = 0; i < inSpan.Length; i++)
            {
                double diff = ops.ToDouble(ops.Subtract(inSpan[i], tgtSpan[i]));
                outSpan[i] = ops.FromDouble(Math.Abs(diff));
            }
        }
        else
        {
            for (int i = 0; i < inSpan.Length; i++)
            {
                double diff = ops.ToDouble(ops.Subtract(inSpan[i], tgtSpan[i]));
                double absDiff = Math.Abs(diff);
                double loss = absDiff < beta
                    ? 0.5 * diff * diff / beta
                    : absDiff - 0.5 * beta;
                outSpan[i] = ops.FromDouble(loss);
            }
        }
        return Reduce(output, reduction);
    }

    /// <summary>Poisson NLL: <c>input − target · log(input + eps)</c>
    /// when <paramref name="logInput"/> is false; <c>exp(input) − target · input</c>
    /// when true. Matches <c>F.poisson_nll_loss</c>.</summary>
    public static Tensor<T> PoissonNllLoss<T>(Tensor<T> input, Tensor<T> target,
        bool logInput = true, bool full = false, double eps = 1e-8,
        LossReduction reduction = LossReduction.Mean)
    {
        EnsureSameShape(input, target);
        if (typeof(T) == typeof(float))
            return PoissonNllLossFloat(input, target, logInput, full, eps, reduction);
        if (typeof(T) == typeof(double))
            return PoissonNllLossDouble(input, target, logInput, full, eps, reduction);

        var ops = MathHelper.GetNumericOperations<T>();
        var output = new Tensor<T>((int[])input._shape.Clone());
        using var inSpanLease = input.Lease();
        var inSpan = inSpanLease.Span;
        using var tgtSpanLease = target.Lease();
        var tgtSpan = tgtSpanLease.Span;
        using var outSpanLease = output.LeaseWritable();
        var outSpan = outSpanLease.Span;
        for (int i = 0; i < inSpan.Length; i++)
        {
            double xi = ops.ToDouble(inSpan[i]);
            double ti = ops.ToDouble(tgtSpan[i]);
            double loss = logInput
                ? Math.Exp(xi) - ti * xi
                : xi - ti * Math.Log(xi + eps);
            // Stirling approximation for the full target-factorial term.
            if (full && ti > 1)
                loss += ti * Math.Log(ti) - ti + 0.5 * Math.Log(2.0 * Math.PI * ti);
            outSpan[i] = ops.FromDouble(loss);
        }
        return Reduce(output, reduction);
    }

    /// <summary>Gaussian NLL with predicted mean and variance.
    /// <c>0.5 · (log(var) + (target − input)² / var) [+ const]</c>.</summary>
    public static Tensor<T> GaussianNllLoss<T>(Tensor<T> input, Tensor<T> target, Tensor<T> variance,
        bool full = false, double eps = 1e-6,
        LossReduction reduction = LossReduction.Mean)
    {
        // eps is the variance floor before the log() — must be
        // strictly positive. eps<=0 would feed a non-positive value
        // into Math.Log on the primitive fast paths, producing -inf
        // or NaN instead of a meaningful loss. Reject at entry so all
        // branches share consistent input validation.
        if (eps <= 0)
            throw new ArgumentOutOfRangeException(nameof(eps), $"eps must be > 0; got {eps}.");

        EnsureSameShape(input, target);
        EnsureSameShape(input, variance);
        if (typeof(T) == typeof(float))
            return GaussianNllLossFloat(input, target, variance, full, eps, reduction);
        if (typeof(T) == typeof(double))
            return GaussianNllLossDouble(input, target, variance, full, eps, reduction);

        var ops = MathHelper.GetNumericOperations<T>();
        var output = new Tensor<T>((int[])input._shape.Clone());
        using var inSpanLease = input.Lease();
        var inSpan = inSpanLease.Span;
        using var tgtSpanLease = target.Lease();
        var tgtSpan = tgtSpanLease.Span;
        using var varSpanLease = variance.Lease();
        var varSpan = varSpanLease.Span;
        using var outSpanLease = output.LeaseWritable();
        var outSpan = outSpanLease.Span;
        double constTerm = full ? 0.5 * Math.Log(2.0 * Math.PI) : 0.0;

        // #294 NumericFastPath: float / double primitive fast paths
        // bypass INumericOperations<T>'s per-element virtual dispatch
        // via concrete-array pattern match.
        using var inArrLease = input.LeaseReadMemory();
        var inArr = ReadOnlyKernelArray.Of(inArrLease.Memory);
        using var tgtArrLease = target.LeaseReadMemory();
        var tgtArr = ReadOnlyKernelArray.Of(tgtArrLease.Memory);
        using var varArrLease = variance.LeaseReadMemory();
        var varArr = ReadOnlyKernelArray.Of(varArrLease.Memory);
        using var outArrLease = output.LeaseArray();
        var outArr = outArrLease.Array;
        if (inArr is double[] iD && tgtArr is double[] tD && varArr is double[] vD && outArr is double[] oD)
        {
            int n = inSpan.Length;
            for (int i = 0; i < n; i++)
            {
                double xi = iD[i];
                double ti = tD[i];
                double vi = vD[i] > eps ? vD[i] : eps;
                double diff = ti - xi;
                oD[i] = 0.5 * (Math.Log(vi) + diff * diff / vi) + constTerm;
            }
            return Reduce(output, reduction);
        }
        if (inArr is float[] iF && tgtArr is float[] tF && varArr is float[] vF && outArr is float[] oF)
        {
            float epsF = (float)eps;
            float constTermF = (float)constTerm;
            int n = inSpan.Length;
            for (int i = 0; i < n; i++)
            {
                float xi = iF[i];
                float ti = tF[i];
                float vi = vF[i] > epsF ? vF[i] : epsF;
                float diff = ti - xi;
                oF[i] = 0.5f * (MathF.Log(vi) + diff * diff / vi) + constTermF;
            }
            return Reduce(output, reduction);
        }

        for (int i = 0; i < inSpan.Length; i++)
        {
            double xi = ops.ToDouble(inSpan[i]);
            double ti = ops.ToDouble(tgtSpan[i]);
            double vi = Math.Max(eps, ops.ToDouble(varSpan[i]));
            double diff = ti - xi;
            double loss = 0.5 * (Math.Log(vi) + diff * diff / vi) + constTerm;
            outSpan[i] = ops.FromDouble(loss);
        }
        return Reduce(output, reduction);
    }

    /// <summary>
    /// MultiMarginLoss — for each row, sum over j of
    /// <c>max(0, margin − x[y] + x[j])^p</c> for j ≠ y.
    /// Mirrors <c>F.multi_margin_loss</c>.
    /// </summary>
    public static Tensor<T> MultiMarginLoss<T>(Tensor<T> input, Tensor<int> target,
        int p = 1, double margin = 1.0, Tensor<T>? weight = null,
        LossReduction reduction = LossReduction.Mean)
    {
        if (input.Rank != 2)
            throw new ArgumentException("MultiMarginLoss expects rank-2 input [batch, classes].", nameof(input));
        if (target.Rank != 1 || target.Length != input._shape[0])
            throw new ArgumentException("Target must be rank-1 with length = batch.", nameof(target));
        var ops = MathHelper.GetNumericOperations<T>();
        int batch = input._shape[0], classes = input._shape[1];
        if (weight is not null && weight.Length != classes)
            throw new ArgumentException(
                $"weight length {weight.Length} must equal classes {classes}.", nameof(weight));
        var output = new Tensor<T>(new[] { batch });
        using var inSpanLease = input.Lease();
        var inSpan = inSpanLease.Span;
        using var tSpanLease = target.Lease();
        var tSpan = tSpanLease.Span;
        using var weightKeep1 = new KeepAliveScope(weight);
        var wSpan = weight is null ? ReadOnlySpan<T>.Empty : weight.AsSpanUnmarked();
        using var outSpanLease = output.LeaseWritable();
        var outSpan = outSpanLease.Span;
        for (int b = 0; b < batch; b++)
        {
            int yi = tSpan[b];
            if ((uint)yi >= (uint)classes)
                throw new ArgumentException(
                    $"Target class index {yi} out of range [0, {classes}).", nameof(target));
            double loss = 0;
            double xy = ops.ToDouble(inSpan[b * classes + yi]);
            for (int j = 0; j < classes; j++)
            {
                if (j == yi) continue;
                double margin_xj = margin - xy + ops.ToDouble(inSpan[b * classes + j]);
                if (margin_xj > 0)
                {
                    double term = p == 1 ? margin_xj : Math.Pow(margin_xj, p);
                    if (weight is not null) term *= ops.ToDouble(wSpan[yi]);
                    loss += term;
                }
            }
            outSpan[b] = ops.FromDouble(loss / classes);
        }
        return Reduce(output, reduction);
    }

    /// <summary>MultiLabelMarginLoss — multi-label variant where the
    /// target row contains class indices terminated by -1.
    /// Mirrors <c>F.multi_label_margin_loss</c>.</summary>
    public static Tensor<T> MultiLabelMarginLoss<T>(Tensor<T> input, Tensor<int> target,
        LossReduction reduction = LossReduction.Mean)
    {
        if (input.Rank != 2)
            throw new ArgumentException("MultiLabelMarginLoss expects rank-2 input.", nameof(input));
        if (target.Rank != 2 || target._shape[0] != input._shape[0] || target._shape[1] != input._shape[1])
            throw new ArgumentException("target shape must equal input shape.", nameof(target));
        var ops = MathHelper.GetNumericOperations<T>();
        int batch = input._shape[0], classes = input._shape[1];
        var output = new Tensor<T>(new[] { batch });
        using var inSpanLease = input.Lease();
        var inSpan = inSpanLease.Span;
        using var tSpanLease = target.Lease();
        var tSpan = tSpanLease.Span;
        using var outSpanLease = output.LeaseWritable();
        var outSpan = outSpanLease.Span;
        var positive = new bool[classes];
        for (int b = 0; b < batch; b++)
        {
            // Mark every positive class index until -1 sentinel.
            Array.Clear(positive, 0, classes);
            for (int k = 0; k < classes; k++)
            {
                int idx = tSpan[b * classes + k];
                if (idx < 0) break;
                if ((uint)idx >= (uint)classes)
                    throw new ArgumentException($"Target index {idx} out of range.", nameof(target));
                positive[idx] = true;
            }

            double loss = 0;
            for (int pos = 0; pos < classes; pos++)
            {
                if (!positive[pos]) continue;
                for (int neg = 0; neg < classes; neg++)
                {
                    if (positive[neg]) continue;
                    double margin = 1.0 - ops.ToDouble(inSpan[b * classes + pos])
                                        + ops.ToDouble(inSpan[b * classes + neg]);
                    if (margin > 0) loss += margin;
                }
            }
            outSpan[b] = ops.FromDouble(loss / classes);
        }
        return Reduce(output, reduction);
    }

    /// <summary>MultiLabelSoftMarginLoss — element-wise sigmoid
    /// log-likelihood. Mirrors <c>F.multi_label_soft_margin_loss</c>.</summary>
    public static Tensor<T> MultiLabelSoftMarginLoss<T>(Tensor<T> input, Tensor<T> target,
        Tensor<T>? weight = null, LossReduction reduction = LossReduction.Mean)
    {
        EnsureSameShape(input, target);
        // The typed kernels read weight through unchecked refs, so its length is checked here.
        if (weight is not null && input.Rank > 0 && weight.Length < input._shape[input.Rank - 1])
            throw new ArgumentException(
                $"weight has {weight.Length} elements but input has {input._shape[input.Rank - 1]} classes.", nameof(weight));
        if (typeof(T) == typeof(float))
            return MultiLabelSoftMarginLossFloat(input, target, weight, reduction);
        if (typeof(T) == typeof(double))
            return MultiLabelSoftMarginLossDouble(input, target, weight, reduction);

        var ops = MathHelper.GetNumericOperations<T>();
        int classes = input._shape[input.Rank - 1];
        var output = new Tensor<T>(DropLastDim(input._shape));
        using var inSpanLease = input.Lease();
        var inSpan = inSpanLease.Span;
        using var tSpanLease = target.Lease();
        var tSpan = tSpanLease.Span;
        using var weightKeep2 = new KeepAliveScope(weight);
        var wSpan = weight is null ? ReadOnlySpan<T>.Empty : weight.AsSpanUnmarked();
        using var outSpanLease = output.LeaseWritable();
        var outSpan = outSpanLease.Span;
        int rows = output.Length;
        for (int r = 0; r < rows; r++)
        {
            double rowLoss = 0;
            for (int c = 0; c < classes; c++)
            {
                int idx = r * classes + c;
                double xi = ops.ToDouble(inSpan[idx]);
                double ti = ops.ToDouble(tSpan[idx]);
                // log(1 + exp(x)) = softplus, numerically stable.
                double sp = xi >= 0 ? xi + Math.Log(1 + Math.Exp(-xi))
                                    : Math.Log(1 + Math.Exp(xi));
                double term = ti * (xi - sp) + (1 - ti) * (-sp);
                if (weight is not null) term *= ops.ToDouble(wSpan[c]);
                rowLoss -= term;
            }
            outSpan[r] = ops.FromDouble(rowLoss / classes);
        }
        return Reduce(output, reduction);
    }

    /// <summary>Triplet margin loss with L2 distance —
    /// <c>max(0, ||a − p||₂ − ||a − n||₂ + margin)</c>.
    /// Mirrors <c>F.triplet_margin_loss</c>.</summary>
    public static Tensor<T> TripletMarginLoss<T>(
        Tensor<T> anchor, Tensor<T> positive, Tensor<T> negative,
        double margin = 1.0, double p = 2.0, double eps = 1e-6,
        LossReduction reduction = LossReduction.Mean)
    {
        EnsureSameShape(anchor, positive);
        EnsureSameShape(anchor, negative);
        if (p <= 0)
            throw new ArgumentOutOfRangeException(nameof(p), "p must be > 0.");
        if (typeof(T) == typeof(float))
            return TripletMarginLossFloat(anchor, positive, negative, margin, p, eps, reduction);
        if (typeof(T) == typeof(double))
            return TripletMarginLossDouble(anchor, positive, negative, margin, p, eps, reduction);

        var ops = MathHelper.GetNumericOperations<T>();
        int last = anchor._shape[anchor.Rank - 1];
        int rows = anchor.Length / last;
        var output = new Tensor<T>(DropLastDim(anchor._shape));
        using var aSpanLease = anchor.Lease();
        var aSpan = aSpanLease.Span;
        using var pSpanLease = positive.Lease();
        var pSpan = pSpanLease.Span;
        using var nSpanLease = negative.Lease();
        var nSpan = nSpanLease.Span;
        using var outSpanLease = output.LeaseWritable();
        var outSpan = outSpanLease.Span;
        for (int r = 0; r < rows; r++)
        {
            double dPos = 0, dNeg = 0;
            for (int c = 0; c < last; c++)
            {
                double a = ops.ToDouble(aSpan[r * last + c]);
                double pp = ops.ToDouble(pSpan[r * last + c]);
                double n = ops.ToDouble(nSpan[r * last + c]);
                // Standard Lp distance: sum |a-p|^p, then root.
                // Adding eps INSIDE the |·| would inflate negative
                // deltas — eps is a numerical-stability nudge applied
                // AFTER the per-element power so the gradient stays
                // finite at zero.
                dPos += Math.Pow(Math.Abs(a - pp), p);
                dNeg += Math.Pow(Math.Abs(a - n), p);
            }
            double dPosNorm = Math.Pow(dPos + eps, 1.0 / p);
            double dNegNorm = Math.Pow(dNeg + eps, 1.0 / p);
            double loss = Math.Max(0.0, dPosNorm - dNegNorm + margin);
            outSpan[r] = ops.FromDouble(loss);
        }
        return Reduce(output, reduction);
    }

    /// <summary>Triplet margin loss with a custom distance function.
    /// Mirrors <c>F.triplet_margin_with_distance_loss</c>.</summary>
    public static Tensor<T> TripletMarginWithDistanceLoss<T>(
        Tensor<T> anchor, Tensor<T> positive, Tensor<T> negative,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> distanceFn,
        double margin = 1.0, bool swap = false,
        LossReduction reduction = LossReduction.Mean)
    {
        if (distanceFn is null) throw new ArgumentNullException(nameof(distanceFn));
        var dPos = distanceFn(anchor, positive);
        var dNeg = distanceFn(anchor, negative);
        // Reject scalar / mismatched-shape distance fn outputs up
        // front instead of letting them truncate or read past spans
        // in the swap merge / loss loop.
        EnsureSameShape(dPos, dNeg);
        if (swap)
        {
            // PyTorch's "swap" replaces dNeg with min(dNeg, distance(positive, negative)).
            var dPosNeg = distanceFn(positive, negative);
            EnsureSameShape(dNeg, dPosNeg);
            var ops = MathHelper.GetNumericOperations<T>();
            var swapped = new Tensor<T>((int[])dNeg._shape.Clone());
            using var srcNLease = dNeg.Lease();
            var srcN = srcNLease.Span;
            using var srcPnLease = dPosNeg.Lease();
            var srcPn = srcPnLease.Span;
            using var dstLease = swapped.LeaseWritable();
            var dst = dstLease.Span;
            for (int i = 0; i < srcN.Length; i++)
                dst[i] = ops.LessThan(srcPn[i], srcN[i]) ? srcPn[i] : srcN[i];
            dNeg = swapped;
        }
        var loss = new Tensor<T>((int[])dPos._shape.Clone());
        var ops2 = MathHelper.GetNumericOperations<T>();
        using var dPosSpanLease = dPos.Lease();
        var dPosSpan = dPosSpanLease.Span;
        using var dNegSpanLease = dNeg.Lease();
        var dNegSpan = dNegSpanLease.Span;
        using var outSpanLease = loss.LeaseWritable();
        var outSpan = outSpanLease.Span;
        for (int i = 0; i < outSpan.Length; i++)
            outSpan[i] = ops2.FromDouble(Math.Max(0.0,
                ops2.ToDouble(dPosSpan[i]) - ops2.ToDouble(dNegSpan[i]) + margin));
        return Reduce(loss, reduction);
    }

    /// <summary>Margin ranking loss — <c>max(0, −y · (x1 − x2) + margin)</c>
    /// where <paramref name="y"/> is +1 or -1.
    /// Mirrors <c>F.margin_ranking_loss</c>.</summary>
    public static Tensor<T> MarginRankingLoss<T>(Tensor<T> input1, Tensor<T> input2, Tensor<T> y,
        double margin = 0.0, LossReduction reduction = LossReduction.Mean)
    {
        EnsureSameShape(input1, input2);
        EnsureSameShape(input1, y);
        if (typeof(T) == typeof(float))
            return MarginRankingLossFloat(input1, input2, y, margin, reduction);
        if (typeof(T) == typeof(double))
            return MarginRankingLossDouble(input1, input2, y, margin, reduction);

        var ops = MathHelper.GetNumericOperations<T>();
        var output = new Tensor<T>((int[])input1._shape.Clone());
        using var s1Lease = input1.Lease();
        var s1 = s1Lease.Span;
        using var s2Lease = input2.Lease();
        var s2 = s2Lease.Span;
        using var syLease = y.Lease();
        var sy = syLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;
        for (int i = 0; i < s1.Length; i++)
        {
            double a = ops.ToDouble(s1[i]);
            double b = ops.ToDouble(s2[i]);
            double yy = ops.ToDouble(sy[i]);
            dst[i] = ops.FromDouble(Math.Max(0.0, -yy * (a - b) + margin));
        }
        return Reduce(output, reduction);
    }

    /// <summary>Cosine embedding loss with margin.
    /// <c>1 − cos(x1, x2)</c> when <paramref name="y"/> = +1;
    /// <c>max(0, cos(x1, x2) − margin)</c> when <paramref name="y"/> = -1.</summary>
    public static Tensor<T> CosineEmbeddingLoss<T>(Tensor<T> x1, Tensor<T> x2, Tensor<int> y,
        double margin = 0.0, LossReduction reduction = LossReduction.Mean)
    {
        EnsureSameShape(x1, x2);
        if (x1.Rank != 2)
            throw new ArgumentException("CosineEmbeddingLoss expects rank-2 inputs.", nameof(x1));
        var ops = MathHelper.GetNumericOperations<T>();
        int batch = x1._shape[0], features = x1._shape[1];
        if (y.Rank != 1 || y.Length != batch)
            throw new ArgumentException(
                "y must be rank-1 with one label per input row.", nameof(y));
        if (typeof(T) == typeof(float))
            return CosineEmbeddingLossFloat(x1, x2, y, margin, reduction);
        if (typeof(T) == typeof(double))
            return CosineEmbeddingLossDouble(x1, x2, y, margin, reduction);

        var output = new Tensor<T>(new[] { batch });
        using var s1Lease = x1.Lease();
        var s1 = s1Lease.Span;
        using var s2Lease = x2.Lease();
        var s2 = s2Lease.Span;
        using var ySpanLease = y.Lease();
        var ySpan = ySpanLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;
        for (int b = 0; b < batch; b++)
        {
            int yi = ySpan[b];
            if (yi != 1 && yi != -1)
                throw new ArgumentException(
                    $"y values must be +1 or -1; got {yi} at index {b}.", nameof(y));
            double dot = 0, n1 = 0, n2 = 0;
            for (int f = 0; f < features; f++)
            {
                double a = ops.ToDouble(s1[b * features + f]);
                double bb = ops.ToDouble(s2[b * features + f]);
                dot += a * bb;
                n1 += a * a;
                n2 += bb * bb;
            }
            double cos = dot / Math.Max(1e-12, Math.Sqrt(n1 * n2));
            double loss = yi == 1 ? 1.0 - cos : Math.Max(0.0, cos - margin);
            dst[b] = ops.FromDouble(loss);
        }
        return Reduce(output, reduction);
    }

    /// <summary>Hinge embedding loss — <c>x</c> when y=+1, otherwise
    /// <c>max(0, margin − x)</c>. Mirrors <c>F.hinge_embedding_loss</c>.</summary>
    public static Tensor<T> HingeEmbeddingLoss<T>(Tensor<T> input, Tensor<int> y,
        double margin = 1.0, LossReduction reduction = LossReduction.Mean)
    {
        if (input.Length != y.Length)
            throw new ArgumentException("input and y must have the same length.");
        if (typeof(T) == typeof(float))
            return HingeEmbeddingLossFloat(input, y, margin, reduction);
        if (typeof(T) == typeof(double))
            return HingeEmbeddingLossDouble(input, y, margin, reduction);

        var ops = MathHelper.GetNumericOperations<T>();
        var output = new Tensor<T>((int[])input._shape.Clone());
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var ySpanLease = y.Lease();
        var ySpan = ySpanLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;
        for (int i = 0; i < src.Length; i++)
        {
            double xi = ops.ToDouble(src[i]);
            double loss = ySpan[i] == 1 ? xi : Math.Max(0.0, margin - xi);
            dst[i] = ops.FromDouble(loss);
        }
        return Reduce(output, reduction);
    }

    /// <summary>Kullback-Leibler divergence with optional <paramref name="logTarget"/>.
    /// <c>log_target=true</c> means <paramref name="target"/> is in log-space —
    /// the variant PyTorch added to <c>F.kl_div</c> for stable training.</summary>
    public static Tensor<T> KLDiv<T>(Tensor<T> input, Tensor<T> target,
        bool logTarget = false, LossReduction reduction = LossReduction.Mean)
    {
        EnsureSameShape(input, target);
        if (typeof(T) == typeof(float))
            return KLDivFloat(input, target, logTarget, reduction);
        if (typeof(T) == typeof(double))
            return KLDivDouble(input, target, logTarget, reduction);

        var ops = MathHelper.GetNumericOperations<T>();
        var output = new Tensor<T>((int[])input._shape.Clone());
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var tgtLease = target.Lease();
        var tgt = tgtLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;
        for (int i = 0; i < src.Length; i++)
        {
            double inputI = ops.ToDouble(src[i]);
            double targetI = ops.ToDouble(tgt[i]);
            double term = logTarget
                ? Math.Exp(targetI) * (targetI - inputI)
                : targetI * (Math.Log(Math.Max(1e-30, targetI)) - inputI);
            dst[i] = ops.FromDouble(term);
        }
        return Reduce(output, reduction);
    }

    private static Tensor<T> Reduce<T>(Tensor<T> input, LossReduction reduction)
    {
        if (reduction == LossReduction.None) return input;
        var ops = MathHelper.GetNumericOperations<T>();
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        T acc = ops.Zero;
        for (int i = 0; i < src.Length; i++) acc = ops.Add(acc, src[i]);
        if (reduction == LossReduction.Mean)
            acc = ops.Divide(acc, ops.FromDouble(src.Length));
        var result = new Tensor<T>(new[] { 1 });
        using var resultKeep1 = new KeepAliveScope(result);
        result.AsWritableSpanUnmarked()[0] = acc;
        return result;
    }

    private static int[] DropLastDim(int[] shape)
    {
        if (shape.Length <= 1) return new[] { 1 };
        var result = new int[shape.Length - 1];
        Array.Copy(shape, result, shape.Length - 1);
        return result;
    }

    private static void EnsureSameShape<T>(Tensor<T> a, Tensor<T> b)
    {
        if (a.Length != b.Length || a.Rank != b.Rank)
            throw new ArgumentException("Shape mismatch between inputs.");
        for (int i = 0; i < a.Rank; i++)
            if (a._shape[i] != b._shape[i])
                throw new ArgumentException($"Shape mismatch on axis {i}: {a._shape[i]} vs {b._shape[i]}.");
    }

    private static Tensor<T> MakeScalarFloat<T>(float value)
    {
        var result = new Tensor<T>(new[] { 1 });
        using var lease = result.LeaseWritable();
        lease.Span[0] = Unsafe.As<float, T>(ref value);
        return result;
    }

    private static Tensor<T> MakeScalarDouble<T>(double value)
    {
        var result = new Tensor<T>(new[] { 1 });
        using var lease = result.LeaseWritable();
        lease.Span[0] = Unsafe.As<double, T>(ref value);
        return result;
    }

    private static Tensor<T> SmoothL1LossFloat<T>(Tensor<T> input, Tensor<T> target, float beta, LossReduction reduction)
    {
        using var inLease = input.Lease();
        using var tgtLease = target.Lease();
        int n = inLease.Span.Length;
        ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inLease.Span));
        ref float tgtRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tgtLease.Span));
        bool isPlainL1 = beta == 0f;
        float halfBeta = 0.5f * beta;
        float invBeta = isPlainL1 ? 0f : 1f / beta;
        // A subnormal beta has no finite reciprocal (0 * inf = NaN); divide in that case.
        bool divBeta = float.IsInfinity(invBeta);
        if (reduction == LossReduction.None)
        {
            var output = new Tensor<T>((int[])input._shape.Clone());
            using var outLease = output.LeaseWritable();
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outLease.Span));
            if (isPlainL1)
            {
                for (int i = 0; i < n; i++)
                    Unsafe.Add(ref outRef, i) = Math.Abs(Unsafe.Add(ref inRef, i) - Unsafe.Add(ref tgtRef, i));
            }
            else
            {
                for (int i = 0; i < n; i++)
                {
                    float diff = Unsafe.Add(ref inRef, i) - Unsafe.Add(ref tgtRef, i);
                    float absDiff = Math.Abs(diff);
                    Unsafe.Add(ref outRef, i) = absDiff < beta ? (divBeta ? 0.5f * diff * diff / beta : 0.5f * diff * diff * invBeta) : absDiff - halfBeta;
                }
            }
            return output;
        }
        float acc = 0f;
        if (isPlainL1)
        {
            for (int i = 0; i < n; i++)
                acc += Math.Abs(Unsafe.Add(ref inRef, i) - Unsafe.Add(ref tgtRef, i));
        }
        else
        {
            for (int i = 0; i < n; i++)
            {
                float diff = Unsafe.Add(ref inRef, i) - Unsafe.Add(ref tgtRef, i);
                float absDiff = Math.Abs(diff);
                acc += absDiff < beta ? (divBeta ? 0.5f * diff * diff / beta : 0.5f * diff * diff * invBeta) : absDiff - halfBeta;
            }
        }
        return MakeScalarFloat<T>(reduction == LossReduction.Mean ? acc / n : acc);
    }

    private static Tensor<T> SmoothL1LossDouble<T>(Tensor<T> input, Tensor<T> target, double beta, LossReduction reduction)
    {
        using var inLease = input.Lease();
        using var tgtLease = target.Lease();
        int n = inLease.Span.Length;
        ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inLease.Span));
        ref double tgtRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tgtLease.Span));
        bool isPlainL1 = beta == 0.0;
        double halfBeta = 0.5 * beta;
        double invBeta = isPlainL1 ? 0.0 : 1.0 / beta;
        // A subnormal beta has no finite reciprocal (0 * inf = NaN); divide in that case.
        bool divBeta = double.IsInfinity(invBeta);
        if (reduction == LossReduction.None)
        {
            var output = new Tensor<T>((int[])input._shape.Clone());
            using var outLease = output.LeaseWritable();
            ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outLease.Span));
            if (isPlainL1)
            {
                for (int i = 0; i < n; i++)
                    Unsafe.Add(ref outRef, i) = Math.Abs(Unsafe.Add(ref inRef, i) - Unsafe.Add(ref tgtRef, i));
            }
            else
            {
                for (int i = 0; i < n; i++)
                {
                    double diff = Unsafe.Add(ref inRef, i) - Unsafe.Add(ref tgtRef, i);
                    double absDiff = Math.Abs(diff);
                    Unsafe.Add(ref outRef, i) = absDiff < beta ? (divBeta ? 0.5 * diff * diff / beta : 0.5 * diff * diff * invBeta) : absDiff - halfBeta;
                }
            }
            return output;
        }
        double acc = 0.0;
        if (isPlainL1)
        {
            for (int i = 0; i < n; i++)
                acc += Math.Abs(Unsafe.Add(ref inRef, i) - Unsafe.Add(ref tgtRef, i));
        }
        else
        {
            for (int i = 0; i < n; i++)
            {
                double diff = Unsafe.Add(ref inRef, i) - Unsafe.Add(ref tgtRef, i);
                double absDiff = Math.Abs(diff);
                acc += absDiff < beta ? (divBeta ? 0.5 * diff * diff / beta : 0.5 * diff * diff * invBeta) : absDiff - halfBeta;
            }
        }
        return MakeScalarDouble<T>(reduction == LossReduction.Mean ? acc / n : acc);
    }

    private static Tensor<T> PoissonNllLossFloat<T>(Tensor<T> input, Tensor<T> target, bool logInput, bool full, double eps, LossReduction reduction)
    {
        using var inLease = input.Lease();
        using var tgtLease = target.Lease();
        int n = inLease.Span.Length;
        ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inLease.Span));
        ref float tgtRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tgtLease.Span));
        if (reduction == LossReduction.None)
        {
            var output = new Tensor<T>((int[])input._shape.Clone());
            using var outLease = output.LeaseWritable();
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outLease.Span));
            for (int i = 0; i < n; i++)
            {
                double xi = Unsafe.Add(ref inRef, i);
                double ti = Unsafe.Add(ref tgtRef, i);
                double loss = logInput ? Math.Exp(xi) - ti * xi : xi - ti * Math.Log(xi + eps);
                if (full && ti > 1.0) loss += ti * Math.Log(ti) - ti + 0.5 * Math.Log(2.0 * Math.PI * ti);
                Unsafe.Add(ref outRef, i) = (float)loss;
            }
            return output;
        }
        float acc = 0f;
        for (int i = 0; i < n; i++)
        {
            double xi = Unsafe.Add(ref inRef, i);
            double ti = Unsafe.Add(ref tgtRef, i);
            double loss = logInput ? Math.Exp(xi) - ti * xi : xi - ti * Math.Log(xi + eps);
            if (full && ti > 1.0) loss += ti * Math.Log(ti) - ti + 0.5 * Math.Log(2.0 * Math.PI * ti);
            acc += (float)loss;
        }
        return MakeScalarFloat<T>(reduction == LossReduction.Mean ? acc / n : acc);
    }

    private static Tensor<T> PoissonNllLossDouble<T>(Tensor<T> input, Tensor<T> target, bool logInput, bool full, double eps, LossReduction reduction)
    {
        using var inLease = input.Lease();
        using var tgtLease = target.Lease();
        int n = inLease.Span.Length;
        ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inLease.Span));
        ref double tgtRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tgtLease.Span));
        if (reduction == LossReduction.None)
        {
            var output = new Tensor<T>((int[])input._shape.Clone());
            using var outLease = output.LeaseWritable();
            ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outLease.Span));
            for (int i = 0; i < n; i++)
            {
                double xi = Unsafe.Add(ref inRef, i);
                double ti = Unsafe.Add(ref tgtRef, i);
                double loss = logInput ? Math.Exp(xi) - ti * xi : xi - ti * Math.Log(xi + eps);
                if (full && ti > 1.0) loss += ti * Math.Log(ti) - ti + 0.5 * Math.Log(2.0 * Math.PI * ti);
                Unsafe.Add(ref outRef, i) = loss;
            }
            return output;
        }
        double acc = 0.0;
        for (int i = 0; i < n; i++)
        {
            double xi = Unsafe.Add(ref inRef, i);
            double ti = Unsafe.Add(ref tgtRef, i);
            double loss = logInput ? Math.Exp(xi) - ti * xi : xi - ti * Math.Log(xi + eps);
            if (full && ti > 1.0) loss += ti * Math.Log(ti) - ti + 0.5 * Math.Log(2.0 * Math.PI * ti);
            acc += loss;
        }
        return MakeScalarDouble<T>(reduction == LossReduction.Mean ? acc / n : acc);
    }

    private static Tensor<T> GaussianNllLossFloat<T>(Tensor<T> input, Tensor<T> target, Tensor<T> variance, bool full, double eps, LossReduction reduction)
    {
        using var inLease = input.Lease();
        using var tgtLease = target.Lease();
        using var varLease = variance.Lease();
        int n = inLease.Span.Length;
        ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inLease.Span));
        ref float tgtRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tgtLease.Span));
        ref float varRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(varLease.Span));
        float epsF = (float)eps;
        float constTermF = full ? (float)(0.5 * Math.Log(2.0 * Math.PI)) : 0f;
        if (reduction == LossReduction.None)
        {
            var output = new Tensor<T>((int[])input._shape.Clone());
            using var outLease = output.LeaseWritable();
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outLease.Span));
            for (int i = 0; i < n; i++)
            {
                float xi = Unsafe.Add(ref inRef, i);
                float ti = Unsafe.Add(ref tgtRef, i);
                float vi = Unsafe.Add(ref varRef, i);
                if (vi < epsF) vi = epsF;
                float diff = ti - xi;
                Unsafe.Add(ref outRef, i) = 0.5f * ((float)Math.Log(vi) + diff * diff / vi) + constTermF;
            }
            return output;
        }
        float acc = 0f;
        for (int i = 0; i < n; i++)
        {
            float xi = Unsafe.Add(ref inRef, i);
            float ti = Unsafe.Add(ref tgtRef, i);
            float vi = Unsafe.Add(ref varRef, i);
            if (vi < epsF) vi = epsF;
            float diff = ti - xi;
            acc += 0.5f * ((float)Math.Log(vi) + diff * diff / vi) + constTermF;
        }
        return MakeScalarFloat<T>(reduction == LossReduction.Mean ? acc / n : acc);
    }

    private static Tensor<T> GaussianNllLossDouble<T>(Tensor<T> input, Tensor<T> target, Tensor<T> variance, bool full, double eps, LossReduction reduction)
    {
        using var inLease = input.Lease();
        using var tgtLease = target.Lease();
        using var varLease = variance.Lease();
        int n = inLease.Span.Length;
        ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inLease.Span));
        ref double tgtRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tgtLease.Span));
        ref double varRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(varLease.Span));
        double constTerm = full ? 0.5 * Math.Log(2.0 * Math.PI) : 0.0;
        if (reduction == LossReduction.None)
        {
            var output = new Tensor<T>((int[])input._shape.Clone());
            using var outLease = output.LeaseWritable();
            ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outLease.Span));
            for (int i = 0; i < n; i++)
            {
                double xi = Unsafe.Add(ref inRef, i);
                double ti = Unsafe.Add(ref tgtRef, i);
                double vi = Unsafe.Add(ref varRef, i);
                if (vi < eps) vi = eps;
                double diff = ti - xi;
                Unsafe.Add(ref outRef, i) = 0.5 * (Math.Log(vi) + diff * diff / vi) + constTerm;
            }
            return output;
        }
        double acc = 0.0;
        for (int i = 0; i < n; i++)
        {
            double xi = Unsafe.Add(ref inRef, i);
            double ti = Unsafe.Add(ref tgtRef, i);
            double vi = Unsafe.Add(ref varRef, i);
            if (vi < eps) vi = eps;
            double diff = ti - xi;
            acc += 0.5 * (Math.Log(vi) + diff * diff / vi) + constTerm;
        }
        return MakeScalarDouble<T>(reduction == LossReduction.Mean ? acc / n : acc);
    }

    private static Tensor<T> MultiLabelSoftMarginLossFloat<T>(Tensor<T> input, Tensor<T> target, Tensor<T>? weight, LossReduction reduction)
    {
        int classes = input._shape[input.Rank - 1];
        int rows = 1; // from the leading dims, not Length / classes, which is 0 / 0 when classes == 0
        for (int d = 0; d < input.Rank - 1; d++) rows *= input._shape[d];
        using var inLease = input.Lease();
        using var tLease = target.Lease();
        using var wKeep = new KeepAliveScope(weight);
        var wSpan = weight is null ? ReadOnlySpan<T>.Empty : weight.AsSpanUnmarked();
        ref float inRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inLease.Span));
        ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tLease.Span));
        bool hasWeight = weight is not null;
        ref float wRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(wSpan));
        double invClasses = 1.0 / classes;
        if (reduction == LossReduction.None)
        {
            var output = new Tensor<T>(DropLastDim(input._shape));
            using var outLease = output.LeaseWritable();
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outLease.Span));
            for (int r = 0; r < rows; r++)
            {
                double rowLoss = 0.0;
                int baseIdx = r * classes;
                for (int c = 0; c < classes; c++)
                {
                    double xi = Unsafe.Add(ref inRef, baseIdx + c);
                    double ti = Unsafe.Add(ref tRef, baseIdx + c);
                    double sp = xi >= 0.0 ? xi + Math.Log(1.0 + Math.Exp(-xi)) : Math.Log(1.0 + Math.Exp(xi));
                    double term = ti * (xi - sp) + (1.0 - ti) * (-sp);
                    if (hasWeight) term *= Unsafe.Add(ref wRef, c);
                    rowLoss -= term;
                }
                Unsafe.Add(ref outRef, r) = (float)(rowLoss * invClasses);
            }
            return output;
        }
        float acc = 0f;
        for (int r = 0; r < rows; r++)
        {
            double rowLoss = 0.0;
            int baseIdx = r * classes;
            for (int c = 0; c < classes; c++)
            {
                double xi = Unsafe.Add(ref inRef, baseIdx + c);
                double ti = Unsafe.Add(ref tRef, baseIdx + c);
                double sp = xi >= 0.0 ? xi + Math.Log(1.0 + Math.Exp(-xi)) : Math.Log(1.0 + Math.Exp(xi));
                double term = ti * (xi - sp) + (1.0 - ti) * (-sp);
                if (hasWeight) term *= Unsafe.Add(ref wRef, c);
                rowLoss -= term;
            }
            acc += (float)(rowLoss * invClasses);
        }
        return MakeScalarFloat<T>(reduction == LossReduction.Mean ? acc / rows : acc);
    }

    private static Tensor<T> MultiLabelSoftMarginLossDouble<T>(Tensor<T> input, Tensor<T> target, Tensor<T>? weight, LossReduction reduction)
    {
        int classes = input._shape[input.Rank - 1];
        int rows = 1; // from the leading dims, not Length / classes, which is 0 / 0 when classes == 0
        for (int d = 0; d < input.Rank - 1; d++) rows *= input._shape[d];
        using var inLease = input.Lease();
        using var tLease = target.Lease();
        using var wKeep = new KeepAliveScope(weight);
        var wSpan = weight is null ? ReadOnlySpan<T>.Empty : weight.AsSpanUnmarked();
        ref double inRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inLease.Span));
        ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tLease.Span));
        bool hasWeight = weight is not null;
        ref double wRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(wSpan));
        double invClasses = 1.0 / classes;
        if (reduction == LossReduction.None)
        {
            var output = new Tensor<T>(DropLastDim(input._shape));
            using var outLease = output.LeaseWritable();
            ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outLease.Span));
            for (int r = 0; r < rows; r++)
            {
                double rowLoss = 0.0;
                int baseIdx = r * classes;
                for (int c = 0; c < classes; c++)
                {
                    double xi = Unsafe.Add(ref inRef, baseIdx + c);
                    double ti = Unsafe.Add(ref tRef, baseIdx + c);
                    double sp = xi >= 0.0 ? xi + Math.Log(1.0 + Math.Exp(-xi)) : Math.Log(1.0 + Math.Exp(xi));
                    double term = ti * (xi - sp) + (1.0 - ti) * (-sp);
                    if (hasWeight) term *= Unsafe.Add(ref wRef, c);
                    rowLoss -= term;
                }
                Unsafe.Add(ref outRef, r) = rowLoss * invClasses;
            }
            return output;
        }
        double acc = 0.0;
        for (int r = 0; r < rows; r++)
        {
            double rowLoss = 0.0;
            int baseIdx = r * classes;
            for (int c = 0; c < classes; c++)
            {
                double xi = Unsafe.Add(ref inRef, baseIdx + c);
                double ti = Unsafe.Add(ref tRef, baseIdx + c);
                double sp = xi >= 0.0 ? xi + Math.Log(1.0 + Math.Exp(-xi)) : Math.Log(1.0 + Math.Exp(xi));
                double term = ti * (xi - sp) + (1.0 - ti) * (-sp);
                if (hasWeight) term *= Unsafe.Add(ref wRef, c);
                rowLoss -= term;
            }
            acc += rowLoss * invClasses;
        }
        return MakeScalarDouble<T>(reduction == LossReduction.Mean ? acc / rows : acc);
    }

    private static Tensor<T> TripletMarginLossFloat<T>(Tensor<T> anchor, Tensor<T> positive, Tensor<T> negative, double margin, double p, double eps, LossReduction reduction)
    {
        int last = anchor._shape[anchor.Rank - 1];
        int rows = anchor.Length / last;
        using var aLease = anchor.Lease();
        using var pLease = positive.Lease();
        using var nLease = negative.Lease();
        ref float aRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(aLease.Span));
        ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pLease.Span));
        ref float nRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(nLease.Span));
        bool isL2 = p == 2.0;
        double invP = 1.0 / p;
        if (reduction == LossReduction.None)
        {
            var output = new Tensor<T>(DropLastDim(anchor._shape));
            using var outLease = output.LeaseWritable();
            ref float outRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outLease.Span));
            for (int r = 0; r < rows; r++)
            {
                int baseIdx = r * last;
                double dPos = 0.0, dNeg = 0.0;
                if (isL2)
                {
                    for (int c = 0; c < last; c++)
                    {
                        double a = Unsafe.Add(ref aRef, baseIdx + c);
                        double dp = a - Unsafe.Add(ref pRef, baseIdx + c);
                        double dn = a - Unsafe.Add(ref nRef, baseIdx + c);
                        dPos += dp * dp;
                        dNeg += dn * dn;
                    }
                    double loss = Math.Sqrt(dPos + eps) - Math.Sqrt(dNeg + eps) + margin;
                    Unsafe.Add(ref outRef, r) = !(loss <= 0.0) ? (float)loss : 0f;
                }
                else
                {
                    for (int c = 0; c < last; c++)
                    {
                        double a = Unsafe.Add(ref aRef, baseIdx + c);
                        dPos += Math.Pow(Math.Abs(a - Unsafe.Add(ref pRef, baseIdx + c)), p);
                        dNeg += Math.Pow(Math.Abs(a - Unsafe.Add(ref nRef, baseIdx + c)), p);
                    }
                    double loss = Math.Pow(dPos + eps, invP) - Math.Pow(dNeg + eps, invP) + margin;
                    Unsafe.Add(ref outRef, r) = !(loss <= 0.0) ? (float)loss : 0f;
                }
            }
            return output;
        }
        float acc = 0f;
        for (int r = 0; r < rows; r++)
        {
            int baseIdx = r * last;
            double dPos = 0.0, dNeg = 0.0;
            if (isL2)
            {
                for (int c = 0; c < last; c++)
                {
                    double a = Unsafe.Add(ref aRef, baseIdx + c);
                    double dp = a - Unsafe.Add(ref pRef, baseIdx + c);
                    double dn = a - Unsafe.Add(ref nRef, baseIdx + c);
                    dPos += dp * dp;
                    dNeg += dn * dn;
                }
                double loss = Math.Sqrt(dPos + eps) - Math.Sqrt(dNeg + eps) + margin;
                if (!(loss <= 0.0)) acc += (float)loss;
            }
            else
            {
                for (int c = 0; c < last; c++)
                {
                    double a = Unsafe.Add(ref aRef, baseIdx + c);
                    dPos += Math.Pow(Math.Abs(a - Unsafe.Add(ref pRef, baseIdx + c)), p);
                    dNeg += Math.Pow(Math.Abs(a - Unsafe.Add(ref nRef, baseIdx + c)), p);
                }
                double loss = Math.Pow(dPos + eps, invP) - Math.Pow(dNeg + eps, invP) + margin;
                if (!(loss <= 0.0)) acc += (float)loss;
            }
        }
        return MakeScalarFloat<T>(reduction == LossReduction.Mean ? acc / rows : acc);
    }

    private static Tensor<T> TripletMarginLossDouble<T>(Tensor<T> anchor, Tensor<T> positive, Tensor<T> negative, double margin, double p, double eps, LossReduction reduction)
    {
        int last = anchor._shape[anchor.Rank - 1];
        int rows = anchor.Length / last;
        using var aLease = anchor.Lease();
        using var pLease = positive.Lease();
        using var nLease = negative.Lease();
        ref double aRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(aLease.Span));
        ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pLease.Span));
        ref double nRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(nLease.Span));
        bool isL2 = p == 2.0;
        double invP = 1.0 / p;
        if (reduction == LossReduction.None)
        {
            var output = new Tensor<T>(DropLastDim(anchor._shape));
            using var outLease = output.LeaseWritable();
            ref double outRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outLease.Span));
            for (int r = 0; r < rows; r++)
            {
                int baseIdx = r * last;
                double dPos = 0.0, dNeg = 0.0;
                if (isL2)
                {
                    for (int c = 0; c < last; c++)
                    {
                        double a = Unsafe.Add(ref aRef, baseIdx + c);
                        double dp = a - Unsafe.Add(ref pRef, baseIdx + c);
                        double dn = a - Unsafe.Add(ref nRef, baseIdx + c);
                        dPos += dp * dp;
                        dNeg += dn * dn;
                    }
                    double loss = Math.Sqrt(dPos + eps) - Math.Sqrt(dNeg + eps) + margin;
                    Unsafe.Add(ref outRef, r) = !(loss <= 0.0) ? loss : 0.0;
                }
                else
                {
                    for (int c = 0; c < last; c++)
                    {
                        double a = Unsafe.Add(ref aRef, baseIdx + c);
                        dPos += Math.Pow(Math.Abs(a - Unsafe.Add(ref pRef, baseIdx + c)), p);
                        dNeg += Math.Pow(Math.Abs(a - Unsafe.Add(ref nRef, baseIdx + c)), p);
                    }
                    double loss = Math.Pow(dPos + eps, invP) - Math.Pow(dNeg + eps, invP) + margin;
                    Unsafe.Add(ref outRef, r) = !(loss <= 0.0) ? loss : 0.0;
                }
            }
            return output;
        }
        double acc = 0.0;
        for (int r = 0; r < rows; r++)
        {
            int baseIdx = r * last;
            double dPos = 0.0, dNeg = 0.0;
            if (isL2)
            {
                for (int c = 0; c < last; c++)
                {
                    double a = Unsafe.Add(ref aRef, baseIdx + c);
                    double dp = a - Unsafe.Add(ref pRef, baseIdx + c);
                    double dn = a - Unsafe.Add(ref nRef, baseIdx + c);
                    dPos += dp * dp;
                    dNeg += dn * dn;
                }
                double loss = Math.Sqrt(dPos + eps) - Math.Sqrt(dNeg + eps) + margin;
                if (!(loss <= 0.0)) acc += loss;
            }
            else
            {
                for (int c = 0; c < last; c++)
                {
                    double a = Unsafe.Add(ref aRef, baseIdx + c);
                    dPos += Math.Pow(Math.Abs(a - Unsafe.Add(ref pRef, baseIdx + c)), p);
                    dNeg += Math.Pow(Math.Abs(a - Unsafe.Add(ref nRef, baseIdx + c)), p);
                }
                double loss = Math.Pow(dPos + eps, invP) - Math.Pow(dNeg + eps, invP) + margin;
                if (!(loss <= 0.0)) acc += loss;
            }
        }
        return MakeScalarDouble<T>(reduction == LossReduction.Mean ? acc / rows : acc);
    }

    private static Tensor<T> MarginRankingLossFloat<T>(Tensor<T> input1, Tensor<T> input2, Tensor<T> y, double margin, LossReduction reduction)
    {
        using var s1Lease = input1.Lease();
        using var s2Lease = input2.Lease();
        using var syLease = y.Lease();
        int n = s1Lease.Span.Length;
        ref float r1 = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(s1Lease.Span));
        ref float r2 = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(s2Lease.Span));
        ref float ry = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(syLease.Span));
        if (reduction == LossReduction.None)
        {
            var output = new Tensor<T>((int[])input1._shape.Clone());
            using var dstLease = output.LeaseWritable();
            ref float rd = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstLease.Span));
            for (int i = 0; i < n; i++)
            {
                double v = -(double)Unsafe.Add(ref ry, i) * ((double)Unsafe.Add(ref r1, i) - (double)Unsafe.Add(ref r2, i)) + margin;
                Unsafe.Add(ref rd, i) = !(v <= 0.0) ? (float)v : 0f;
            }
            return output;
        }
        float acc = 0f;
        for (int i = 0; i < n; i++)
        {
            double v = -(double)Unsafe.Add(ref ry, i) * ((double)Unsafe.Add(ref r1, i) - (double)Unsafe.Add(ref r2, i)) + margin;
            if (!(v <= 0.0)) acc += (float)v;
        }
        return MakeScalarFloat<T>(reduction == LossReduction.Mean ? acc / n : acc);
    }

    private static Tensor<T> MarginRankingLossDouble<T>(Tensor<T> input1, Tensor<T> input2, Tensor<T> y, double margin, LossReduction reduction)
    {
        using var s1Lease = input1.Lease();
        using var s2Lease = input2.Lease();
        using var syLease = y.Lease();
        int n = s1Lease.Span.Length;
        ref double r1 = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(s1Lease.Span));
        ref double r2 = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(s2Lease.Span));
        ref double ry = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(syLease.Span));
        if (reduction == LossReduction.None)
        {
            var output = new Tensor<T>((int[])input1._shape.Clone());
            using var dstLease = output.LeaseWritable();
            ref double rd = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstLease.Span));
            for (int i = 0; i < n; i++)
            {
                double v = -Unsafe.Add(ref ry, i) * (Unsafe.Add(ref r1, i) - Unsafe.Add(ref r2, i)) + margin;
                Unsafe.Add(ref rd, i) = !(v <= 0.0) ? v : 0.0;
            }
            return output;
        }
        double acc = 0.0;
        for (int i = 0; i < n; i++)
        {
            double v = -Unsafe.Add(ref ry, i) * (Unsafe.Add(ref r1, i) - Unsafe.Add(ref r2, i)) + margin;
            if (!(v <= 0.0)) acc += v;
        }
        return MakeScalarDouble<T>(reduction == LossReduction.Mean ? acc / n : acc);
    }

    private static Tensor<T> CosineEmbeddingLossFloat<T>(Tensor<T> x1, Tensor<T> x2, Tensor<int> y, double margin, LossReduction reduction)
    {
        int batch = x1._shape[0], features = x1._shape[1];
        using var s1Lease = x1.Lease();
        using var s2Lease = x2.Lease();
        using var yLease = y.Lease();
        var ySpan = yLease.Span;
        ref float r1 = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(s1Lease.Span));
        ref float r2 = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(s2Lease.Span));
        if (reduction == LossReduction.None)
        {
            var output = new Tensor<T>(new[] { batch });
            using var dstLease = output.LeaseWritable();
            ref float rd = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstLease.Span));
            for (int b = 0; b < batch; b++)
            {
                int yi = ySpan[b];
                if (yi != 1 && yi != -1)
                    throw new ArgumentException($"y values must be +1 or -1; got {yi} at index {b}.", nameof(y));
                double dot = 0.0, n1 = 0.0, n2 = 0.0;
                int baseIdx = b * features;
                for (int f = 0; f < features; f++)
                {
                    double a = Unsafe.Add(ref r1, baseIdx + f);
                    double bb = Unsafe.Add(ref r2, baseIdx + f);
                    dot += a * bb;
                    n1 += a * a;
                    n2 += bb * bb;
                }
                double cos = dot / Math.Max(1e-12, Math.Sqrt(n1 * n2));
                Unsafe.Add(ref rd, b) = (float)(yi == 1 ? 1.0 - cos : Math.Max(0.0, cos - margin));
            }
            return output;
        }
        float acc = 0f;
        for (int b = 0; b < batch; b++)
        {
            int yi = ySpan[b];
            if (yi != 1 && yi != -1)
                throw new ArgumentException($"y values must be +1 or -1; got {yi} at index {b}.", nameof(y));
            double dot = 0.0, n1 = 0.0, n2 = 0.0;
            int baseIdx = b * features;
            for (int f = 0; f < features; f++)
            {
                double a = Unsafe.Add(ref r1, baseIdx + f);
                double bb = Unsafe.Add(ref r2, baseIdx + f);
                dot += a * bb;
                n1 += a * a;
                n2 += bb * bb;
            }
            double cos = dot / Math.Max(1e-12, Math.Sqrt(n1 * n2));
            acc += (float)(yi == 1 ? 1.0 - cos : Math.Max(0.0, cos - margin));
        }
        return MakeScalarFloat<T>(reduction == LossReduction.Mean ? acc / batch : acc);
    }

    private static Tensor<T> CosineEmbeddingLossDouble<T>(Tensor<T> x1, Tensor<T> x2, Tensor<int> y, double margin, LossReduction reduction)
    {
        int batch = x1._shape[0], features = x1._shape[1];
        using var s1Lease = x1.Lease();
        using var s2Lease = x2.Lease();
        using var yLease = y.Lease();
        var ySpan = yLease.Span;
        ref double r1 = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(s1Lease.Span));
        ref double r2 = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(s2Lease.Span));
        if (reduction == LossReduction.None)
        {
            var output = new Tensor<T>(new[] { batch });
            using var dstLease = output.LeaseWritable();
            ref double rd = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstLease.Span));
            for (int b = 0; b < batch; b++)
            {
                int yi = ySpan[b];
                if (yi != 1 && yi != -1)
                    throw new ArgumentException($"y values must be +1 or -1; got {yi} at index {b}.", nameof(y));
                double dot = 0.0, n1 = 0.0, n2 = 0.0;
                int baseIdx = b * features;
                for (int f = 0; f < features; f++)
                {
                    double a = Unsafe.Add(ref r1, baseIdx + f);
                    double bb = Unsafe.Add(ref r2, baseIdx + f);
                    dot += a * bb;
                    n1 += a * a;
                    n2 += bb * bb;
                }
                double cos = dot / Math.Max(1e-12, Math.Sqrt(n1 * n2));
                Unsafe.Add(ref rd, b) = yi == 1 ? 1.0 - cos : Math.Max(0.0, cos - margin);
            }
            return output;
        }
        double acc = 0.0;
        for (int b = 0; b < batch; b++)
        {
            int yi = ySpan[b];
            if (yi != 1 && yi != -1)
                throw new ArgumentException($"y values must be +1 or -1; got {yi} at index {b}.", nameof(y));
            double dot = 0.0, n1 = 0.0, n2 = 0.0;
            int baseIdx = b * features;
            for (int f = 0; f < features; f++)
            {
                double a = Unsafe.Add(ref r1, baseIdx + f);
                double bb = Unsafe.Add(ref r2, baseIdx + f);
                dot += a * bb;
                n1 += a * a;
                n2 += bb * bb;
            }
            double cos = dot / Math.Max(1e-12, Math.Sqrt(n1 * n2));
            acc += yi == 1 ? 1.0 - cos : Math.Max(0.0, cos - margin);
        }
        return MakeScalarDouble<T>(reduction == LossReduction.Mean ? acc / batch : acc);
    }

    private static Tensor<T> HingeEmbeddingLossFloat<T>(Tensor<T> input, Tensor<int> y, double margin, LossReduction reduction)
    {
        using var srcLease = input.Lease();
        using var yLease = y.Lease();
        int n = srcLease.Span.Length;
        var ySpan = yLease.Span;
        ref float rSrc = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcLease.Span));
        if (reduction == LossReduction.None)
        {
            var output = new Tensor<T>((int[])input._shape.Clone());
            using var dstLease = output.LeaseWritable();
            ref float rDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstLease.Span));
            for (int i = 0; i < n; i++)
            {
                double xi = Unsafe.Add(ref rSrc, i);
                Unsafe.Add(ref rDst, i) = (float)(ySpan[i] == 1 ? xi : Math.Max(0.0, margin - xi));
            }
            return output;
        }
        float acc = 0f;
        for (int i = 0; i < n; i++)
        {
            double xi = Unsafe.Add(ref rSrc, i);
            acc += (float)(ySpan[i] == 1 ? xi : Math.Max(0.0, margin - xi));
        }
        return MakeScalarFloat<T>(reduction == LossReduction.Mean ? acc / n : acc);
    }

    private static Tensor<T> HingeEmbeddingLossDouble<T>(Tensor<T> input, Tensor<int> y, double margin, LossReduction reduction)
    {
        using var srcLease = input.Lease();
        using var yLease = y.Lease();
        int n = srcLease.Span.Length;
        var ySpan = yLease.Span;
        ref double rSrc = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcLease.Span));
        if (reduction == LossReduction.None)
        {
            var output = new Tensor<T>((int[])input._shape.Clone());
            using var dstLease = output.LeaseWritable();
            ref double rDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstLease.Span));
            for (int i = 0; i < n; i++)
            {
                double xi = Unsafe.Add(ref rSrc, i);
                Unsafe.Add(ref rDst, i) = ySpan[i] == 1 ? xi : Math.Max(0.0, margin - xi);
            }
            return output;
        }
        double acc = 0.0;
        for (int i = 0; i < n; i++)
        {
            double xi = Unsafe.Add(ref rSrc, i);
            acc += ySpan[i] == 1 ? xi : Math.Max(0.0, margin - xi);
        }
        return MakeScalarDouble<T>(reduction == LossReduction.Mean ? acc / n : acc);
    }

    private static Tensor<T> KLDivFloat<T>(Tensor<T> input, Tensor<T> target, bool logTarget, LossReduction reduction)
    {
        using var srcLease = input.Lease();
        using var tgtLease = target.Lease();
        int n = srcLease.Span.Length;
        ref float rSrc = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcLease.Span));
        ref float rTgt = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tgtLease.Span));
        if (reduction == LossReduction.None)
        {
            var output = new Tensor<T>((int[])input._shape.Clone());
            using var dstLease = output.LeaseWritable();
            ref float rDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstLease.Span));
            for (int i = 0; i < n; i++)
            {
                double inputI = Unsafe.Add(ref rSrc, i);
                double targetI = Unsafe.Add(ref rTgt, i);
                double term = logTarget
                    ? Math.Exp(targetI) * (targetI - inputI)
                    : targetI * (Math.Log(targetI > 1e-30 ? targetI : 1e-30) - inputI);
                Unsafe.Add(ref rDst, i) = (float)term;
            }
            return output;
        }
        float acc = 0f;
        for (int i = 0; i < n; i++)
        {
            double inputI = Unsafe.Add(ref rSrc, i);
            double targetI = Unsafe.Add(ref rTgt, i);
            double term = logTarget
                ? Math.Exp(targetI) * (targetI - inputI)
                : targetI * (Math.Log(targetI > 1e-30 ? targetI : 1e-30) - inputI);
            acc += (float)term;
        }
        return MakeScalarFloat<T>(reduction == LossReduction.Mean ? acc / n : acc);
    }

    private static Tensor<T> KLDivDouble<T>(Tensor<T> input, Tensor<T> target, bool logTarget, LossReduction reduction)
    {
        using var srcLease = input.Lease();
        using var tgtLease = target.Lease();
        int n = srcLease.Span.Length;
        ref double rSrc = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcLease.Span));
        ref double rTgt = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tgtLease.Span));
        if (reduction == LossReduction.None)
        {
            var output = new Tensor<T>((int[])input._shape.Clone());
            using var dstLease = output.LeaseWritable();
            ref double rDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstLease.Span));
            for (int i = 0; i < n; i++)
            {
                double inputI = Unsafe.Add(ref rSrc, i);
                double targetI = Unsafe.Add(ref rTgt, i);
                double term = logTarget
                    ? Math.Exp(targetI) * (targetI - inputI)
                    : targetI * (Math.Log(targetI > 1e-30 ? targetI : 1e-30) - inputI);
                Unsafe.Add(ref rDst, i) = term;
            }
            return output;
        }
        double acc = 0.0;
        for (int i = 0; i < n; i++)
        {
            double inputI = Unsafe.Add(ref rSrc, i);
            double targetI = Unsafe.Add(ref rTgt, i);
            double term = logTarget
                ? Math.Exp(targetI) * (targetI - inputI)
                : targetI * (Math.Log(targetI > 1e-30 ? targetI : 1e-30) - inputI);
            acc += term;
        }
        return MakeScalarDouble<T>(reduction == LossReduction.Mean ? acc / n : acc);
    }
}
