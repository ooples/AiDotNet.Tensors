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
        var outArr = result.GetDataArrayForWrite();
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

    // Each row's K ids, sorted, so contiguous unmasked segments can be scanned without per-element masking branches.
    private static void SortRowIds(int[] ids, int idOff, int r, int k, Span<int> dst)
    {
        ids.AsSpan(idOff + r * k, k).CopyTo(dst);
        // Insertion sort for small K (typical top-K <= 32), else Array.Sort via slice
        if (k <= 32)
        {
            for (int i = 1; i < k; i++)
            {
                int key = dst[i];
                int j = i - 1;
                while (j >= 0 && dst[j] > key)
                {
                    dst[j + 1] = dst[j];
                    j--;
                }
                dst[j + 1] = key;
            }
        }
        else
        {
#if NET5_0_OR_GREATER
            dst.Sort();
#else
            int[] tmp = ArrayPool<int>.Shared.Rent(k);
            try
            {
                dst.CopyTo(tmp);
                Array.Sort(tmp, 0, k);
                tmp.AsSpan(0, k).CopyTo(dst);
            }
            finally
            {
                ArrayPool<int>.Shared.Return(tmp);
            }
#endif
        }
    }

    private static float SegmentMaxFloat(float[] x, int start, int end, ref bool nan)
    {
        float max = float.NegativeInfinity;
        int j = start;
        int simdWidth = System.Numerics.Vector<float>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && end - j >= simdWidth)
        {
            var vmax = new System.Numerics.Vector<float>(float.NegativeInfinity);
            int limit = end - simdWidth;
            for (; j <= limit; j += simdWidth)
            {
                var v = new System.Numerics.Vector<float>(x, j);
                if (!System.Numerics.Vector.EqualsAll(v, v))
                {
                    nan = true;
                    return float.NaN;
                }
                vmax = System.Numerics.Vector.Max(vmax, v);
            }
            for (int lane = 0; lane < simdWidth; lane++)
            {
                float lv = vmax[lane];
                if (lv > max) max = lv;
            }
        }
        for (; j < end; j++)
        {
            float v = x[j];
            if (float.IsNaN(v)) { nan = true; return float.NaN; }
            if (v > max) max = v;
        }
        return max;
    }

    private static double SegmentMaxDouble(double[] x, int start, int end, ref bool nan)
    {
        double max = double.NegativeInfinity;
        int j = start;
        int simdWidth = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && end - j >= simdWidth)
        {
            var vmax = new System.Numerics.Vector<double>(double.NegativeInfinity);
            int limit = end - simdWidth;
            for (; j <= limit; j += simdWidth)
            {
                var v = new System.Numerics.Vector<double>(x, j);
                if (!System.Numerics.Vector.EqualsAll(v, v))
                {
                    nan = true;
                    return double.NaN;
                }
                vmax = System.Numerics.Vector.Max(vmax, v);
            }
            for (int lane = 0; lane < simdWidth; lane++)
            {
                double lv = vmax[lane];
                if (lv > max) max = lv;
            }
        }
        for (; j < end; j++)
        {
            double v = x[j];
            if (double.IsNaN(v)) { nan = true; return double.NaN; }
            if (v > max) max = v;
        }
        return max;
    }

    private static void TailLogSumExpRowsFloat(float[] x, int xOff, int[] ids, int idOff, float[] output, int rows, int cols, int k)
    {
        CpuParallelSettings.ParallelForOrSerial(0, rows, 2L * rows * cols, r =>
        {
            int[]? rented = k > 128 ? ArrayPool<int>.Shared.Rent(k) : null;
            Span<int> sorted = rented is not null ? rented.AsSpan(0, k) : stackalloc int[k];
            try
            {
                SortRowIds(ids, idOff, r, k, sorted);
                int rowBase = xOff + r * cols;
                float max = float.NegativeInfinity;
                bool nan = false;
                int segStart = 0;
                for (int p = 0; p <= k; p++)
                {
                    int segEnd = p < k ? sorted[p] : cols;
                    if (segEnd > segStart)
                    {
                        float sm = SegmentMaxFloat(x, rowBase + segStart, rowBase + segEnd, ref nan);
                        if (nan) { output[r] = float.NaN; return; }
                        if (sm > max) max = sm;
                    }
                    segStart = segEnd + 1;
                }
                if (float.IsNegativeInfinity(max)) { output[r] = float.NegativeInfinity; return; }
                if (float.IsPositiveInfinity(max)) { output[r] = float.PositiveInfinity; return; }
                double sum = 0.0;
                segStart = 0;
                for (int p = 0; p <= k; p++)
                {
                    int segEnd = p < k ? sorted[p] : cols;
                    for (int j = segStart; j < segEnd; j++)
                        sum += Math.Exp(x[rowBase + j] - max);
                    segStart = segEnd + 1;
                }
                output[r] = (float)(max + Math.Log(sum));
            }
            finally
            {
                if (rented is not null) ArrayPool<int>.Shared.Return(rented);
            }
        }, deterministicSafe: true);
    }

    private static void TailLogSumExpRowsDouble(double[] x, int xOff, int[] ids, int idOff, double[] output, int rows, int cols, int k)
    {
        CpuParallelSettings.ParallelForOrSerial(0, rows, 2L * rows * cols, r =>
        {
            int[]? rented = k > 128 ? ArrayPool<int>.Shared.Rent(k) : null;
            Span<int> sorted = rented is not null ? rented.AsSpan(0, k) : stackalloc int[k];
            try
            {
                SortRowIds(ids, idOff, r, k, sorted);
                int rowBase = xOff + r * cols;
                double max = double.NegativeInfinity;
                bool nan = false;
                int segStart = 0;
                for (int p = 0; p <= k; p++)
                {
                    int segEnd = p < k ? sorted[p] : cols;
                    if (segEnd > segStart)
                    {
                        double sm = SegmentMaxDouble(x, rowBase + segStart, rowBase + segEnd, ref nan);
                        if (nan) { output[r] = double.NaN; return; }
                        if (sm > max) max = sm;
                    }
                    segStart = segEnd + 1;
                }
                if (double.IsNegativeInfinity(max) || double.IsPositiveInfinity(max)) { output[r] = max; return; }
                double sum = 0.0;
                segStart = 0;
                for (int p = 0; p <= k; p++)
                {
                    int segEnd = p < k ? sorted[p] : cols;
                    for (int j = segStart; j < segEnd; j++)
                        sum += Math.Exp(x[rowBase + j] - max);
                    segStart = segEnd + 1;
                }
                output[r] = max + Math.Log(sum);
            }
            finally
            {
                if (rented is not null) ArrayPool<int>.Shared.Return(rented);
            }
        }, deterministicSafe: true);
    }

    private static void TailLogSumExpGradRowsFloat(
        float[] x, int xOff, int[] ids, int idOff, float[] tail, int tOff, float[] gradTail, int gOff, float[] output,
        int rows, int cols, int k)
    {
        CpuParallelSettings.ParallelForOrSerial(0, rows, 2L * rows * cols, r =>
        {
            int[]? rented = k > 128 ? ArrayPool<int>.Shared.Rent(k) : null;
            Span<int> sorted = rented is not null ? rented.AsSpan(0, k) : stackalloc int[k];
            try
            {
                SortRowIds(ids, idOff, r, k, sorted);
                int rowBase = xOff + r * cols;
                int outBase = r * cols;
                float t = tail[tOff + r];
                float g = gradTail[gOff + r];
                // An empty or -inf tail has no mass to move: its gradient is 0 (exp(x - (-inf)) would be infinite).
                if (float.IsNegativeInfinity(t))
                {
                    Array.Clear(output, outBase, cols);
                    return;
                }
                float max = float.NegativeInfinity;
                bool nan = false;
                int segStart = 0;
                for (int p = 0; p <= k; p++)
                {
                    int segEnd = p < k ? sorted[p] : cols;
                    if (segEnd > segStart)
                    {
                        float sm = SegmentMaxFloat(x, rowBase + segStart, rowBase + segEnd, ref nan);
                        if (nan) { max = float.NaN; break; }
                        if (sm > max) max = sm;
                    }
                    segStart = segEnd + 1;
                }

                bool finite = !float.IsNaN(max) && !float.IsInfinity(max);
                if (finite)
                {
                    // Single Math.Exp pass: write exp(x - max) into output while accumulating sum,
                    // then scale unmasked entries by (g / sum) in SIMD — cuts Math.Exp calls in half.
                    double sum = 0.0;
                    segStart = 0;
                    for (int p = 0; p <= k; p++)
                    {
                        int segEnd = p < k ? sorted[p] : cols;
                        for (int j = segStart; j < segEnd; j++)
                        {
                            double e = Math.Exp(x[rowBase + j] - max);
                            sum += e;
                            output[outBase + j] = (float)e;
                        }
                        if (p < k) output[outBase + segEnd] = 0f;
                        segStart = segEnd + 1;
                    }
                    float invSumG = (float)(g / sum);
                    int j0 = 0;
                    int simdWidth = System.Numerics.Vector<float>.Count;
                    if (System.Numerics.Vector.IsHardwareAccelerated && cols >= simdWidth)
                    {
                        var vscale = new System.Numerics.Vector<float>(invSumG);
                        int limit = cols - simdWidth;
                        for (; j0 <= limit; j0 += simdWidth)
                        {
                            var vo = new System.Numerics.Vector<float>(output, outBase + j0);
                            (vo * vscale).CopyTo(output, outBase + j0);
                        }
                    }
                    for (; j0 < cols; j0++)
                        output[outBase + j0] *= invSumG;
                    // Re-zero masked slots in case g is NaN/Inf (0 * NaN = NaN)
                    if (float.IsNaN(invSumG) || float.IsInfinity(invSumG))
                    {
                        for (int p = 0; p < k; p++)
                            output[outBase + sorted[p]] = 0f;
                    }
                }
                else
                {
                    segStart = 0;
                    for (int p = 0; p <= k; p++)
                    {
                        int segEnd = p < k ? sorted[p] : cols;
                        for (int j = segStart; j < segEnd; j++)
                            output[outBase + j] = g * (float)Math.Exp(x[rowBase + j] - t);
                        if (p < k) output[outBase + segEnd] = 0f;
                        segStart = segEnd + 1;
                    }
                }
            }
            finally
            {
                if (rented is not null) ArrayPool<int>.Shared.Return(rented);
            }
        }, deterministicSafe: true);
    }

    private static void TailLogSumExpGradRowsDouble(
        double[] x, int xOff, int[] ids, int idOff, double[] tail, int tOff, double[] gradTail, int gOff, double[] output,
        int rows, int cols, int k)
    {
        CpuParallelSettings.ParallelForOrSerial(0, rows, 2L * rows * cols, r =>
        {
            int[]? rented = k > 128 ? ArrayPool<int>.Shared.Rent(k) : null;
            Span<int> sorted = rented is not null ? rented.AsSpan(0, k) : stackalloc int[k];
            try
            {
                SortRowIds(ids, idOff, r, k, sorted);
                int rowBase = xOff + r * cols;
                int outBase = r * cols;
                double t = tail[tOff + r];
                double g = gradTail[gOff + r];
                if (double.IsNegativeInfinity(t))
                {
                    Array.Clear(output, outBase, cols);
                    return;
                }
                double max = double.NegativeInfinity;
                bool nan = false;
                int segStart = 0;
                for (int p = 0; p <= k; p++)
                {
                    int segEnd = p < k ? sorted[p] : cols;
                    if (segEnd > segStart)
                    {
                        double sm = SegmentMaxDouble(x, rowBase + segStart, rowBase + segEnd, ref nan);
                        if (nan) { max = double.NaN; break; }
                        if (sm > max) max = sm;
                    }
                    segStart = segEnd + 1;
                }
                bool finite = !double.IsNaN(max) && !double.IsInfinity(max);
                if (finite)
                {
                    double sum = 0.0;
                    segStart = 0;
                    for (int p = 0; p <= k; p++)
                    {
                        int segEnd = p < k ? sorted[p] : cols;
                        for (int j = segStart; j < segEnd; j++)
                        {
                            double e = Math.Exp(x[rowBase + j] - max);
                            sum += e;
                            output[outBase + j] = e;
                        }
                        if (p < k) output[outBase + segEnd] = 0.0;
                        segStart = segEnd + 1;
                    }
                    double invSumG = g / sum;
                    int j0 = 0;
                    int simdWidth = System.Numerics.Vector<double>.Count;
                    if (System.Numerics.Vector.IsHardwareAccelerated && cols >= simdWidth)
                    {
                        var vscale = new System.Numerics.Vector<double>(invSumG);
                        int limit = cols - simdWidth;
                        for (; j0 <= limit; j0 += simdWidth)
                        {
                            var vo = new System.Numerics.Vector<double>(output, outBase + j0);
                            (vo * vscale).CopyTo(output, outBase + j0);
                        }
                    }
                    for (; j0 < cols; j0++)
                        output[outBase + j0] *= invSumG;
                    if (double.IsNaN(invSumG) || double.IsInfinity(invSumG))
                    {
                        for (int p = 0; p < k; p++)
                            output[outBase + sorted[p]] = 0.0;
                    }
                }
                else
                {
                    segStart = 0;
                    for (int p = 0; p <= k; p++)
                    {
                        int segEnd = p < k ? sorted[p] : cols;
                        for (int j = segStart; j < segEnd; j++)
                            output[outBase + j] = g * Math.Exp(x[rowBase + j] - t);
                        if (p < k) output[outBase + segEnd] = 0.0;
                        segStart = segEnd + 1;
                    }
                }
            }
            finally
            {
                if (rented is not null) ArrayPool<int>.Shared.Return(rented);
            }
        }, deterministicSafe: true);
    }
}
