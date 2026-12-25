using System;
using System.Buffers;
using System.Collections.Generic;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Autodiff;

/// <summary>Backward passes of the model-level ops in <c>CpuEngine.TorchModelOps</c>.</summary>
internal static partial class BackwardFunctions<T>
{
    /// <summary>
    /// Saved state of <see cref="CrfForwardBackward"/>: the forward's inputs as doubles and its log-space forward
    /// variables, so the backward runs the backward recursion once and reads the marginals off both.
    /// </summary>
    internal sealed class CrfForwardState
    {
        internal int Batch, SeqLen, NumTags;
        internal bool HasStart, HasEnd;
        internal double[] Emissions = Array.Empty<double>();   // [batch, seqLen, numTags]
        internal double[] Transitions = Array.Empty<double>(); // [numTags, numTags], [from, to]
        internal double[] Start = Array.Empty<double>();       // [numTags]
        internal double[] End = Array.Empty<double>();         // [numTags]
        internal double[] Alpha = Array.Empty<double>();       // [batch, seqLen, numTags]
        internal double[] LogZ = Array.Empty<double>();        // [batch]
    }

    /// <summary>
    /// Linear-chain CRF log-partition backward (forward-backward): ∂logZ/∂emissions[t, j] = p(y_t = j),
    /// ∂logZ/∂transitions[i, j] = Σ_t p(y_{t-1} = i, y_t = j), ∂logZ/∂start[j] = p(y_0 = j) and
    /// ∂logZ/∂end[j] = p(y_{S-1} = j), each scaled by the batch row's upstream gradient.
    /// </summary>
    internal static void CrfForwardBackward(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var s = (CrfForwardState)savedState[0];
        int batch = s.Batch, seqLen = s.SeqLen, k = s.NumTags;
        var g = RoIAlignPlan.ToDoubles(gradOutput);
        bool needEmit = DifferentiableOps.IsGradientRequired(inputs[0]);
        bool needTrans = DifferentiableOps.IsGradientRequired(inputs[1]);
        bool needStart = s.HasStart && DifferentiableOps.IsGradientRequired(inputs[2]);
        bool needEnd = s.HasEnd;
        var emitGrad = needEmit ? new double[batch * seqLen * k] : null;
        var transGrad = needTrans ? new double[k * k] : null;
        var startGrad = needStart ? new double[k] : null;
        var endGrad = needEnd ? new double[k] : null;
        var beta = ArrayPool<double>.Shared.Rent(seqLen * k);
        var terms = ArrayPool<double>.Shared.Rent(k);
        try
        {
            var transitions = s.Transitions;
            var emissions = s.Emissions;
            var alpha = s.Alpha;
            for (int b = 0; b < batch; b++)
            {
                int baseOffset = b * seqLen * k;
                double logZ = s.LogZ[b], scale = g[b];
                int lastRow = (seqLen - 1) * k;
                for (int j = 0; j < k; j++) beta[lastRow + j] = s.End[j];
                for (int t = seqLen - 2; t >= 0; t--)
                {
                    int nextEmitRow = baseOffset + (t + 1) * k;
                    int nextBetaRow = (t + 1) * k;
                    int curBetaRow = t * k;
                    for (int i = 0; i < k; i++)
                    {
                        int transRow = i * k;
                        for (int j = 0; j < k; j++)
                            terms[j] = transitions[transRow + j] + emissions[nextEmitRow + j] + beta[nextBetaRow + j];
                        beta[curBetaRow + i] = LogSumExpSpan(new ReadOnlySpan<double>(terms, 0, k));
                    }
                }

                if (emitGrad is not null || startGrad is not null || endGrad is not null)
                {
                    for (int t = 0; t < seqLen; t++)
                    {
                        int emitRow = baseOffset + t * k;
                        int betaRow = t * k;
                        bool isFirst = t == 0;
                        bool isLast = t == seqLen - 1;
                        if (emitGrad is null && (!isFirst || startGrad is null) && (!isLast || endGrad is null))
                            continue;
                        for (int j = 0; j < k; j++)
                        {
                            double marginal = Math.Exp(alpha[emitRow + j] + beta[betaRow + j] - logZ) * scale;
                            if (emitGrad is not null) emitGrad[emitRow + j] = marginal;
                            if (isFirst && startGrad is not null) startGrad[j] += marginal;
                            if (isLast && endGrad is not null) endGrad[j] += marginal;
                        }
                    }
                }

                if (transGrad is not null)
                {
                    for (int t = 1; t < seqLen; t++)
                    {
                        int prevAlphaRow = baseOffset + (t - 1) * k;
                        int curEmitRow = baseOffset + t * k;
                        int curBetaRow = t * k;
                        for (int i = 0; i < k; i++)
                        {
                            double from = alpha[prevAlphaRow + i] - logZ;
                            int transRow = i * k;
                            for (int j = 0; j < k; j++)
                                transGrad[transRow + j] += Math.Exp(from + transitions[transRow + j]
                                    + emissions[curEmitRow + j] + beta[curBetaRow + j]) * scale;
                        }
                    }
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(beta);
            ArrayPool<double>.Shared.Return(terms);
        }

        if (emitGrad is not null) DifferentiableOps.AccumulateGrad(grads, inputs[0], RoIAlignPlan.FromDoubles<T>(emitGrad, (int[])inputs[0]._shape.Clone()), engine);
        if (transGrad is not null) DifferentiableOps.AccumulateGrad(grads, inputs[1], RoIAlignPlan.FromDoubles<T>(transGrad, (int[])inputs[1]._shape.Clone()), engine);
        int next = 2;
        if (s.HasStart)
        {
            if (startGrad is not null) DifferentiableOps.AccumulateGrad(grads, inputs[next], RoIAlignPlan.FromDoubles<T>(startGrad, (int[])inputs[next]._shape.Clone()), engine);
            next++;
        }
        if (endGrad is not null)
            DifferentiableOps.AccumulateGrad(grads, inputs[next], RoIAlignPlan.FromDoubles<T>(endGrad, (int[])inputs[next]._shape.Clone()), engine);
    }

    /// <summary>log Σ exp(values), shifted by the maximum so it neither overflows nor underflows.</summary>
    internal static double LogSumExp(double[] values) => LogSumExpSpan(new ReadOnlySpan<double>(values));

    private static double LogSumExpSpan(ReadOnlySpan<double> values)
    {
        double max = double.NegativeInfinity;
        for (int i = 0; i < values.Length; i++) if (values[i] > max) max = values[i];
        if (double.IsNegativeInfinity(max) || double.IsNaN(max)) return max;
        double sum = 0;
        for (int i = 0; i < values.Length; i++) sum += Math.Exp(values[i] - max);
        return max + Math.Log(sum);
    }

    /// <summary>
    /// Straight-through backward restricted to a saved pass-through mask (1 where the forward kept the value in range,
    /// 0 where it clamped): dx = dy·mask, as <c>torch.fake_quantize_per_tensor_affine</c> computes it.
    /// </summary>
    internal static void MaskedPassThroughBackward(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var mask = (Tensor<T>)savedState[0];
        DifferentiableOps.AccumulateGrad(grads, inputs[0], engine.TensorMultiply(gradOutput, mask), engine);
    }

    /// <summary>
    /// Backward of a softmax over a subset of the last axis whose other entries are zero: dx = y·(dy - Σ dy·y) per row.
    /// The unselected entries have y = 0, so the full-row sum is the selected-entry sum and their gradient is zero.
    /// Built from engine ops, so it is itself differentiable.
    /// </summary>
    internal static void TopKSoftmaxBackward(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int last = output.Rank - 1;
        var rowDot = engine.ReduceSum(engine.TensorMultiply(gradOutput, output), new[] { last }, keepDims: true);
        var centered = engine.TensorSubtract(gradOutput, engine.TensorBroadcastTo(rowDot, (int[])output._shape.Clone()));
        DifferentiableOps.AccumulateGrad(grads, inputs[0], engine.TensorMultiply(output, centered), engine);
    }

    /// <summary>
    /// Sinusoidal time embedding backward: dt_b = Σ_i f_i·(dy[b, i]·cos(t_b·f_i) - dy[b, i + half]·sin(t_b·f_i)).
    /// </summary>
    internal static void SinusoidalTimeEmbeddingBackward(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var freq = (double[])savedState[0];
        int dim = (int)savedState[1];
        int half = freq.Length;
        if (inputs[0].IsContiguous && gradOutput.IsContiguous)
        {
            if (typeof(T) == typeof(float))
            {
                using var tLease = ((Tensor<float>)(object)inputs[0]).Lease();
                using var gLease = ((Tensor<float>)(object)gradOutput).Lease();
                var tSpan = tLease.Span;
                var gSpan = gLease.Span;
                var dtArr = new float[tSpan.Length];
                for (int b = 0; b < tSpan.Length; b++)
                {
                    double tb = tSpan[b];
                    int gBase = b * dim;
                    double sum = 0;
                    for (int i = 0; i < half; i++)
                    {
                        double fi = freq[i];
                        double angle = tb * fi;
                        sum += fi * (gSpan[gBase + i] * Math.Cos(angle) - gSpan[gBase + i + half] * Math.Sin(angle));
                    }
                    dtArr[b] = (float)sum;
                }
                var dtTensor = (Tensor<T>)(object)new Tensor<float>(dtArr, (int[])inputs[0]._shape.Clone());
                DifferentiableOps.AccumulateGrad(grads, inputs[0], dtTensor, engine);
                return;
            }
            if (typeof(T) == typeof(double))
            {
                using var tLease = ((Tensor<double>)(object)inputs[0]).Lease();
                using var gLease = ((Tensor<double>)(object)gradOutput).Lease();
                var tSpan = tLease.Span;
                var gSpan = gLease.Span;
                var dtArr = new double[tSpan.Length];
                for (int b = 0; b < tSpan.Length; b++)
                {
                    double tb = tSpan[b];
                    int gBase = b * dim;
                    double sum = 0;
                    for (int i = 0; i < half; i++)
                    {
                        double fi = freq[i];
                        double angle = tb * fi;
                        sum += fi * (gSpan[gBase + i] * Math.Cos(angle) - gSpan[gBase + i + half] * Math.Sin(angle));
                    }
                    dtArr[b] = sum;
                }
                var dtTensor = (Tensor<T>)(object)new Tensor<double>(dtArr, (int[])inputs[0]._shape.Clone());
                DifferentiableOps.AccumulateGrad(grads, inputs[0], dtTensor, engine);
                return;
            }
        }
        var t = RoIAlignPlan.ToDoubles(inputs[0]);
        var g = RoIAlignPlan.ToDoubles(gradOutput);
        var dt = new double[t.Length];
        for (int b = 0; b < t.Length; b++)
        {
            double tb = t[b];
            int gBase = b * dim;
            double sum = 0;
            for (int i = 0; i < half; i++)
            {
                double fi = freq[i];
                double angle = tb * fi;
                sum += fi * (g[gBase + i] * Math.Cos(angle) - g[gBase + i + half] * Math.Sin(angle));
            }
            dt[b] = sum;
        }
        DifferentiableOps.AccumulateGrad(grads, inputs[0], RoIAlignPlan.FromDoubles<T>(dt, (int[])inputs[0]._shape.Clone()), engine);
    }
}
