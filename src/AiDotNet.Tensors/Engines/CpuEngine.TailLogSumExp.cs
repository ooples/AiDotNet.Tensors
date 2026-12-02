// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Buffers;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    /// <summary>
    /// The masked row logsumexp <c>tail[r] = log(sum over j not in topIndices[r] of exp(logProbs[r, j]))</c>, as a
    /// <c>[rows, 1]</c> tensor: the log of the probability mass outside each row's top-K classes, summed directly over
    /// the unselected classes (so it stays exact when the top-K hold nearly all of the mass, where <c>1 - sum(top)</c>
    /// cancels). One streaming pass per row skips the K ids; no <c>[rows, vocab]</c> temporary is built. Differentiable
    /// in <paramref name="logProbs"/>: <c>d tail[r] / d logProbs[r, j] = exp(logProbs[r, j] - tail[r])</c> off the
    /// top-K and 0 on them. The indices must be distinct within a row and lie in <c>[0, vocab)</c>.
    /// </summary>
    internal virtual Tensor<T> TailLogSumExp<T>(Tensor<T> logProbs, Tensor<int> topIndices)
    {
        ValidateTailLogSumExp(logProbs, topIndices, out int rows, out int cols, out int k);
        if (GraphMode.IsActive || (typeof(T) != typeof(float) && typeof(T) != typeof(double)))
            return TailLogSumExpComposed(this, logProbs, topIndices);

        var idx = topIndices.IsContiguous ? topIndices : topIndices.Contiguous();
        ValidateHostSparseTopIndices(idx, rows, cols, k);
        var lsm = logProbs.IsContiguous ? logProbs : logProbs.Contiguous();
        var result = new Tensor<T>(new[] { rows, 1 });
        var x = ReadableBacking(lsm, out int xOff);
        var ids = ReadableBacking(idx, out int idOff);
        var outArr = result.GetDataArray();
        if (typeof(T) == typeof(float))
            TailLogSumExpRowsFloat((float[])(object)x, xOff, ids, idOff, (float[])(object)outArr, rows, cols, k);
        else
            TailLogSumExpRowsDouble((double[])(object)x, xOff, ids, idOff, (double[])(object)outArr, rows, cols, k);

        if (DifferentiableOps.IsRecording<T>())
        {
            var snapIdx = new Tensor<int>(idx.ToArray(), new[] { rows, k });
            DifferentiableOps.RecordIfActive("TailLogSumExp", result, new[] { logProbs }, TailLogSumExpBackward<T>, new object[] { snapIdx });
        }
        return result;
    }

    /// <summary>
    /// The gradient of <see cref="TailLogSumExp{T}"/> for an upstream <c>[rows, 1]</c> gradient: <c>[rows, vocab]</c>,
    /// <c>gradTail[r] * exp(logProbs[r, j] - tail[r])</c> off the top-K and 0 on them. Records nothing.
    /// </summary>
    internal virtual Tensor<T> TailLogSumExpGradient<T>(Tensor<T> logProbs, Tensor<int> topIndices, Tensor<T> tail, Tensor<T> gradTail)
    {
        ValidateTailLogSumExp(logProbs, topIndices, out int rows, out int cols, out int k);
        if (typeof(T) != typeof(float) && typeof(T) != typeof(double))
            throw new NotSupportedException("TailLogSumExpGradient computes float and double only; other types differentiate the composed form.");
        var lsm = logProbs.IsContiguous ? logProbs : logProbs.Contiguous();
        var idx = topIndices.IsContiguous ? topIndices : topIndices.Contiguous();
        var t = tail.IsContiguous ? tail : tail.Contiguous();
        var g = gradTail.IsContiguous ? gradTail : gradTail.Contiguous();
        var grad = new Tensor<T>(new[] { rows, cols });
        var x = ReadableBacking(lsm, out int xOff);
        var ids = ReadableBacking(idx, out int idOff);
        var tArr = ReadableBacking(t, out int tOff);
        var gArr = ReadableBacking(g, out int gOff);
        var outArr = grad.GetDataArray();
        if (typeof(T) == typeof(float))
            TailLogSumExpGradRowsFloat((float[])(object)x, xOff, ids, idOff, (float[])(object)tArr, tOff, (float[])(object)gArr, gOff,
                (float[])(object)outArr, rows, cols, k);
        else
            TailLogSumExpGradRowsDouble((double[])(object)x, xOff, ids, idOff, (double[])(object)tArr, tOff, (double[])(object)gArr, gOff,
                (double[])(object)outArr, rows, cols, k);
        return grad;
    }

    private static void ValidateTailLogSumExp<T>(Tensor<T> logProbs, Tensor<int> topIndices, out int rows, out int cols, out int k)
    {
        if (logProbs is null) throw new ArgumentNullException(nameof(logProbs));
        if (topIndices is null) throw new ArgumentNullException(nameof(topIndices));
        if (logProbs.Rank != 2 || topIndices.Rank != 2 || topIndices._shape[0] != logProbs._shape[0])
            throw new ArgumentException(
                $"TailLogSumExp takes [rows, vocab] log-probabilities and [rows, K] indices; got [{string.Join(", ", logProbs._shape)}] and [{string.Join(", ", topIndices._shape)}].");
        rows = logProbs._shape[0];
        cols = logProbs._shape[1];
        k = topIndices._shape[1];
        if (k < 1 || k > cols)
            throw new ArgumentException($"TailLogSumExp needs 1 <= K <= vocab; got K = {k}, vocab = {cols}.", nameof(topIndices));
    }

    // The composed form: the unselected classes as a dense mask. GraphMode and element types other than float and
    // double use it, and a create-graph backward differentiates it.
    internal static Tensor<T> TailLogSumExpComposed<T>(IEngine engine, Tensor<T> logProbs, Tensor<int> topIndices)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int rows = logProbs._shape[0];
        int cols = logProbs._shape[1];
        int k = topIndices._shape[1];
        var rowOffsets = engine.TensorBroadcastTo(
            engine.Reshape(engine.TensorArange<int>(0.0, (double)rows * cols, cols), new[] { rows, 1 }),
            new[] { rows, k });
        var flatIdx = engine.Reshape(engine.TensorAdd(rowOffsets, topIndices), new[] { rows * k });
        var isTopBinary = BuildBinaryTopMask<T>(engine, numOps, flatIdx, rows, cols, k);
        return ComputeUnselectedTailLogProb(engine, numOps, logProbs, isTopBinary, rows, cols);
    }

    internal static void TailLogSumExpBackward<T>(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output, object[] savedState, IEngine engine,
        Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var lsm = inputs[0];
        var idx = (Tensor<int>)savedState[0];
        if (BackwardFunctions<T>.CreatesGraph && TailLogSumExpCreateGraphBackward(gradOutput, inputs, idx, engine, grads))
            return;
        if (!DifferentiableOps.IsGradientRequired(lsm))
            return;
        var cpu = engine.As<CpuEngine>()
            ?? throw new InvalidOperationException("TailLogSumExp needs a CpuEngine-derived engine for its gradient.");
        Tensor<T> grad;
        using (new NoGradScope<T>())
            grad = cpu.TailLogSumExpGradient(lsm, idx, output, gradOutput);
        DifferentiableOps.AccumulateGrad(grads, lsm, grad, engine);
    }

    // Its own method so a first-order backward allocates no closure.
    private static bool TailLogSumExpCreateGraphBackward<T>(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<int> idx, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var lsm = inputs[0];
        return BackwardFunctions<T>.TryCompositeBackward(gradOutput, inputs, engine, grads, e => TailLogSumExpComposed(e, lsm, idx));
    }

    // Each row's K ids, sorted, so one walk over the row skips them.
    private static int[] SortedRowIds(int[] ids, int idOff, int r, int k, int[] scratch)
    {
        Array.Copy(ids, idOff + r * k, scratch, 0, k);
        Array.Sort(scratch, 0, k);
        return scratch;
    }

    private static void TailLogSumExpRowsFloat(float[] x, int xOff, int[] ids, int idOff, float[] output, int rows, int cols, int k)
    {
        CpuParallelSettings.ParallelForOrSerial(0, rows, 2L * rows * cols, r =>
        {
            var sorted = ArrayPool<int>.Shared.Rent(k);
            try
            {
                SortedRowIds(ids, idOff, r, k, sorted);
                int rowBase = xOff + r * cols;
                float max = float.NegativeInfinity;
                bool nan = false;
                for (int j = 0, p = 0; j < cols; j++)
                {
                    if (p < k && sorted[p] == j) { p++; continue; }
                    float v = x[rowBase + j];
                    if (float.IsNaN(v)) nan = true;
                    else if (v > max) max = v;
                }
                if (nan) { output[r] = float.NaN; return; }
                if (float.IsNegativeInfinity(max)) { output[r] = float.NegativeInfinity; return; }
                if (float.IsPositiveInfinity(max)) { output[r] = float.PositiveInfinity; return; }
                double sum = 0.0;
                for (int j = 0, p = 0; j < cols; j++)
                {
                    if (p < k && sorted[p] == j) { p++; continue; }
                    sum += Math.Exp(x[rowBase + j] - max);
                }
                output[r] = (float)(max + Math.Log(sum));
            }
            finally
            {
                ArrayPool<int>.Shared.Return(sorted);
            }
        }, deterministicSafe: true);
    }

    private static void TailLogSumExpRowsDouble(double[] x, int xOff, int[] ids, int idOff, double[] output, int rows, int cols, int k)
    {
        CpuParallelSettings.ParallelForOrSerial(0, rows, 2L * rows * cols, r =>
        {
            var sorted = ArrayPool<int>.Shared.Rent(k);
            try
            {
                SortedRowIds(ids, idOff, r, k, sorted);
                int rowBase = xOff + r * cols;
                double max = double.NegativeInfinity;
                bool nan = false;
                for (int j = 0, p = 0; j < cols; j++)
                {
                    if (p < k && sorted[p] == j) { p++; continue; }
                    double v = x[rowBase + j];
                    if (double.IsNaN(v)) nan = true;
                    else if (v > max) max = v;
                }
                if (nan) { output[r] = double.NaN; return; }
                if (double.IsNegativeInfinity(max) || double.IsPositiveInfinity(max)) { output[r] = max; return; }
                double sum = 0.0;
                for (int j = 0, p = 0; j < cols; j++)
                {
                    if (p < k && sorted[p] == j) { p++; continue; }
                    sum += Math.Exp(x[rowBase + j] - max);
                }
                output[r] = max + Math.Log(sum);
            }
            finally
            {
                ArrayPool<int>.Shared.Return(sorted);
            }
        }, deterministicSafe: true);
    }

    // The unselected entries' max (NaN if any is NaN), and their sum of exp(x - max) for a finite max: the forward's two
    // passes, so the backward weights are exactly the forward's.
    private static float TailMax(float[] x, int rowBase, int[] sorted, int k, int cols)
    {
        float max = float.NegativeInfinity;
        for (int j = 0, p = 0; j < cols; j++)
        {
            if (p < k && sorted[p] == j) { p++; continue; }
            float v = x[rowBase + j];
            if (float.IsNaN(v)) return float.NaN;
            if (v > max) max = v;
        }
        return max;
    }

    private static double TailShiftedSum(float[] x, int rowBase, int[] sorted, int k, int cols, float max)
    {
        double sum = 0.0;
        for (int j = 0, p = 0; j < cols; j++)
        {
            if (p < k && sorted[p] == j) { p++; continue; }
            sum += Math.Exp(x[rowBase + j] - max);
        }
        return sum;
    }

    private static double TailMax(double[] x, int rowBase, int[] sorted, int k, int cols)
    {
        double max = double.NegativeInfinity;
        for (int j = 0, p = 0; j < cols; j++)
        {
            if (p < k && sorted[p] == j) { p++; continue; }
            double v = x[rowBase + j];
            if (double.IsNaN(v)) return double.NaN;
            if (v > max) max = v;
        }
        return max;
    }

    private static double TailShiftedSum(double[] x, int rowBase, int[] sorted, int k, int cols, double max)
    {
        double sum = 0.0;
        for (int j = 0, p = 0; j < cols; j++)
        {
            if (p < k && sorted[p] == j) { p++; continue; }
            sum += Math.Exp(x[rowBase + j] - max);
        }
        return sum;
    }

    private static void TailLogSumExpGradRowsFloat(
        float[] x, int xOff, int[] ids, int idOff, float[] tail, int tOff, float[] gradTail, int gOff, float[] output,
        int rows, int cols, int k)
    {
        CpuParallelSettings.ParallelForOrSerial(0, rows, 2L * rows * cols, r =>
        {
            var sorted = ArrayPool<int>.Shared.Rent(k);
            try
            {
                SortedRowIds(ids, idOff, r, k, sorted);
                int rowBase = xOff + r * cols;
                int outBase = r * cols;
                float t = tail[tOff + r];
                float g = gradTail[gOff + r];
                // An empty or -inf tail has no mass to move: its gradient is 0 (exp(x - (-inf)) would be infinite).
                bool none = float.IsNegativeInfinity(t);
                // The weights come from the row's own max and shifted sum, not the rounded tail: where |max| dwarfs
                // log(sum) (the tail of [0, -1e8, -1e8] past class 0), max + log(sum) rounds to max and exp(x - tail)
                // would give every class the whole mass.
                float max = TailMax(x, rowBase, sorted, k, cols);
                bool finite = !float.IsNaN(max) && !float.IsInfinity(max);
                double sum = finite ? TailShiftedSum(x, rowBase, sorted, k, cols, max) : 0.0;
                for (int j = 0, p = 0; j < cols; j++)
                {
                    if (p < k && sorted[p] == j) { p++; output[outBase + j] = 0f; continue; }
                    output[outBase + j] = none ? 0f
                        : finite ? g * (float)(Math.Exp(x[rowBase + j] - max) / sum)
                        : g * (float)Math.Exp(x[rowBase + j] - t);
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(sorted);
            }
        }, deterministicSafe: true);
    }

    private static void TailLogSumExpGradRowsDouble(
        double[] x, int xOff, int[] ids, int idOff, double[] tail, int tOff, double[] gradTail, int gOff, double[] output,
        int rows, int cols, int k)
    {
        CpuParallelSettings.ParallelForOrSerial(0, rows, 2L * rows * cols, r =>
        {
            var sorted = ArrayPool<int>.Shared.Rent(k);
            try
            {
                SortedRowIds(ids, idOff, r, k, sorted);
                int rowBase = xOff + r * cols;
                int outBase = r * cols;
                double t = tail[tOff + r];
                double g = gradTail[gOff + r];
                bool none = double.IsNegativeInfinity(t);
                // The row's own max and shifted sum, as in the float kernel.
                double max = TailMax(x, rowBase, sorted, k, cols);
                bool finite = !double.IsNaN(max) && !double.IsInfinity(max);
                double sum = finite ? TailShiftedSum(x, rowBase, sorted, k, cols, max) : 0.0;
                for (int j = 0, p = 0; j < cols; j++)
                {
                    if (p < k && sorted[p] == j) { p++; output[outBase + j] = 0.0; continue; }
                    output[outBase + j] = none ? 0.0
                        : finite ? g * (Math.Exp(x[rowBase + j] - max) / sum)
                        : g * Math.Exp(x[rowBase + j] - t);
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(sorted);
            }
        }, deterministicSafe: true);
    }
}
