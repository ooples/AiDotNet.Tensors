// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.NN.Functional;

/// <summary>
/// <c>torch.nn.functional</c> utility surface added by #223. Engine
/// already exposes <c>TensorPDist</c>, <c>TensorCDist</c>, and
/// <c>TensorCosineSimilarity</c>; this file fills in the remaining
/// utility ops PyTorch ships under <c>F.</c>.
/// </summary>
public static class Functional
{
    /// <summary>
    /// L<paramref name="p"/>-normalize <paramref name="input"/> along
    /// <paramref name="dim"/>. Each slice is divided by its L<paramref name="p"/>
    /// norm (clamped at <paramref name="eps"/> to avoid division by zero).
    /// Mirrors <c>F.normalize</c>.
    /// </summary>
    public static Tensor<T> Normalize<T>(Tensor<T> input, double p = 2.0, int dim = 1, double eps = 1e-12)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (double.IsNaN(p) || double.IsInfinity(p) || p <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(p), "p must be finite and > 0.");
        if (double.IsNaN(eps) || double.IsInfinity(eps) || eps <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(eps), "eps must be finite and > 0.");
        int actualDim = dim < 0 ? input.Rank + dim : dim;
        if (actualDim < 0 || actualDim >= input.Rank)
            throw new ArgumentOutOfRangeException(nameof(dim));
        var ops = MathHelper.GetNumericOperations<T>();

        int outer = 1, axisLen = input._shape[actualDim], inner = 1;
        for (int i = 0; i < actualDim; i++) outer *= input._shape[i];
        for (int i = actualDim + 1; i < input.Rank; i++) inner *= input._shape[i];

        var output = new Tensor<T>((int[])input._shape.Clone());
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;

        if (typeof(T) == typeof(float))
        {
            if (src.Length > 0)
                NormalizeFloat(
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(src)),
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dst)),
                    outer, axisLen, inner, p, eps);
        }
        else if (typeof(T) == typeof(double))
        {
            if (src.Length > 0)
                NormalizeDouble(
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(src)),
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dst)),
                    outer, axisLen, inner, p, eps);
        }
        else
        {
            for (int o = 0; o < outer; o++)
            {
                for (int i = 0; i < inner; i++)
                {
                    double normP = 0;
                    for (int a = 0; a < axisLen; a++)
                    {
                        double v = ops.ToDouble(src[(o * axisLen + a) * inner + i]);
                        normP += Math.Pow(Math.Abs(v), p);
                    }
                    double norm = Math.Max(eps, Math.Pow(normP, 1.0 / p));
                    for (int a = 0; a < axisLen; a++)
                    {
                        int idx = (o * axisLen + a) * inner + i;
                        dst[idx] = ops.FromDouble(ops.ToDouble(src[idx]) / norm);
                    }
                }
            }
        }
        return output;
    }

    private static void NormalizeFloat(
        [ReadOnlyOperand] ref float sRef, ref float dRef,
        int outer, int axisLen, int inner, double p, double eps)
    {
        if (inner == 1 && p == 2.0)
        {
            int w = System.Numerics.Vector<float>.Count;
            bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && axisLen >= w;
            for (int o = 0; o < outer; o++)
            {
                int rowOff = o * axisLen;
                double sumSq = 0.0;
                int a = 0;
#if NET5_0_OR_GREATER
                if (useSimd)
                {
                    // Widen to double before squaring, as the scalar tail does (float squares overflow past ~1.8e19).
                    var vSum = System.Numerics.Vector<double>.Zero;
                    for (; a <= axisLen - w; a += w)
                    {
                        var v = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref sRef, rowOff + a)));
                        System.Numerics.Vector.Widen(v, out var lo, out var hi);
                        vSum += lo * lo + hi * hi;
                    }
                    sumSq = System.Numerics.Vector.Dot(vSum, System.Numerics.Vector<double>.One);
                }
#endif
                for (; a < axisLen; a++)
                {
                    double v = Unsafe.Add(ref sRef, rowOff + a);
                    sumSq += v * v;
                }
                double norm = Math.Max(eps, Math.Sqrt(sumSq));
                float invNorm = (float)(1.0 / norm);
                if (float.IsInfinity(invNorm))
                {
                    // Tiny eps: the reciprocal is not representable (0 * inf = NaN), so divide.
                    for (a = 0; a < axisLen; a++)
                        Unsafe.Add(ref dRef, rowOff + a) = (float)(Unsafe.Add(ref sRef, rowOff + a) / norm);
                    continue;
                }
                a = 0;
#if NET5_0_OR_GREATER
                if (useSimd)
                {
                    var vInv = new System.Numerics.Vector<float>(invNorm);
                    for (; a <= axisLen - w; a += w)
                    {
                        var v = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref sRef, rowOff + a)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dRef, rowOff + a)), v * vInv);
                    }
                }
#endif
                for (; a < axisLen; a++)
                    Unsafe.Add(ref dRef, rowOff + a) = Unsafe.Add(ref sRef, rowOff + a) * invNorm;
            }
            return;
        }

        double invP = 1.0 / p;
        for (int o = 0; o < outer; o++)
        {
            for (int i = 0; i < inner; i++)
            {
                double normP = 0.0;
                if (p == 2.0)
                {
                    for (int a = 0; a < axisLen; a++)
                    {
                        double v = Unsafe.Add(ref sRef, (o * axisLen + a) * inner + i);
                        normP += v * v;
                    }
                    double norm = Math.Max(eps, Math.Sqrt(normP));
                    double invNorm = 1.0 / norm;
                    bool divide = double.IsInfinity(invNorm); // subnormal eps: 0 * inf would be NaN
                    for (int a = 0; a < axisLen; a++)
                    {
                        int idx = (o * axisLen + a) * inner + i;
                        Unsafe.Add(ref dRef, idx) = (float)(divide ? Unsafe.Add(ref sRef, idx) / norm : Unsafe.Add(ref sRef, idx) * invNorm);
                    }
                }
                else
                {
                    for (int a = 0; a < axisLen; a++)
                    {
                        double v = Unsafe.Add(ref sRef, (o * axisLen + a) * inner + i);
                        normP += Math.Pow(Math.Abs(v), p);
                    }
                    double norm = Math.Max(eps, Math.Pow(normP, invP));
                    double invNorm = 1.0 / norm;
                    bool divide = double.IsInfinity(invNorm); // subnormal eps: 0 * inf would be NaN
                    for (int a = 0; a < axisLen; a++)
                    {
                        int idx = (o * axisLen + a) * inner + i;
                        Unsafe.Add(ref dRef, idx) = (float)(divide ? Unsafe.Add(ref sRef, idx) / norm : Unsafe.Add(ref sRef, idx) * invNorm);
                    }
                }
            }
        }
    }

    private static void NormalizeDouble(
        [ReadOnlyOperand] ref double sRef, ref double dRef,
        int outer, int axisLen, int inner, double p, double eps)
    {
        if (inner == 1 && p == 2.0)
        {
            int w = System.Numerics.Vector<double>.Count;
            bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && axisLen >= w;
            for (int o = 0; o < outer; o++)
            {
                int rowOff = o * axisLen;
                double sumSq = 0.0;
                int a = 0;
#if NET5_0_OR_GREATER
                if (useSimd)
                {
                    var vSum = System.Numerics.Vector<double>.Zero;
                    for (; a <= axisLen - w; a += w)
                    {
                        var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sRef, rowOff + a)));
                        vSum += v * v;
                    }
                    sumSq = System.Numerics.Vector.Dot(vSum, System.Numerics.Vector<double>.One);
                }
#endif
                for (; a < axisLen; a++)
                {
                    double v = Unsafe.Add(ref sRef, rowOff + a);
                    sumSq += v * v;
                }
                double norm = Math.Max(eps, Math.Sqrt(sumSq));
                double invNorm = 1.0 / norm;
                if (double.IsInfinity(invNorm))
                {
                    // Subnormal eps: the reciprocal is not representable (0 * inf = NaN), so divide.
                    for (a = 0; a < axisLen; a++)
                        Unsafe.Add(ref dRef, rowOff + a) = Unsafe.Add(ref sRef, rowOff + a) / norm;
                    continue;
                }
                a = 0;
#if NET5_0_OR_GREATER
                if (useSimd)
                {
                    var vInv = new System.Numerics.Vector<double>(invNorm);
                    for (; a <= axisLen - w; a += w)
                    {
                        var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sRef, rowOff + a)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dRef, rowOff + a)), v * vInv);
                    }
                }
#endif
                for (; a < axisLen; a++)
                    Unsafe.Add(ref dRef, rowOff + a) = Unsafe.Add(ref sRef, rowOff + a) * invNorm;
            }
            return;
        }

        double invP = 1.0 / p;
        for (int o = 0; o < outer; o++)
        {
            for (int i = 0; i < inner; i++)
            {
                double normP = 0.0;
                if (p == 2.0)
                {
                    for (int a = 0; a < axisLen; a++)
                    {
                        double v = Unsafe.Add(ref sRef, (o * axisLen + a) * inner + i);
                        normP += v * v;
                    }
                    double norm = Math.Max(eps, Math.Sqrt(normP));
                    double invNorm = 1.0 / norm;
                    bool divide = double.IsInfinity(invNorm); // subnormal eps: 0 * inf would be NaN
                    for (int a = 0; a < axisLen; a++)
                    {
                        int idx = (o * axisLen + a) * inner + i;
                        Unsafe.Add(ref dRef, idx) = divide ? Unsafe.Add(ref sRef, idx) / norm : Unsafe.Add(ref sRef, idx) * invNorm;
                    }
                }
                else
                {
                    for (int a = 0; a < axisLen; a++)
                    {
                        double v = Unsafe.Add(ref sRef, (o * axisLen + a) * inner + i);
                        normP += Math.Pow(Math.Abs(v), p);
                    }
                    double norm = Math.Max(eps, Math.Pow(normP, invP));
                    double invNorm = 1.0 / norm;
                    bool divide = double.IsInfinity(invNorm); // subnormal eps: 0 * inf would be NaN
                    for (int a = 0; a < axisLen; a++)
                    {
                        int idx = (o * axisLen + a) * inner + i;
                        Unsafe.Add(ref dRef, idx) = divide ? Unsafe.Add(ref sRef, idx) / norm : Unsafe.Add(ref sRef, idx) * invNorm;
                    }
                }
            }
        }
    }

    /// <summary>
    /// One-hot encode integer indices. Output shape adds a final
    /// <paramref name="numClasses"/> axis. Mirrors <c>F.one_hot</c>.
    /// </summary>
    public static Tensor<int> OneHot(Tensor<int> input, int numClasses)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (numClasses <= 0) throw new ArgumentOutOfRangeException(nameof(numClasses));
        var newShape = new int[input.Rank + 1];
        Array.Copy(input._shape, newShape, input.Rank);
        newShape[input.Rank] = numClasses;
        var output = new Tensor<int>(newShape);
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;
        for (int i = 0; i < src.Length; i++)
        {
            int cls = src[i];
            if ((uint)cls >= (uint)numClasses)
                throw new ArgumentException($"Index {cls} out of range [0, {numClasses}).", nameof(input));
            dst[i * numClasses + cls] = 1;
        }
        return output;
    }

    /// <summary>
    /// Pairwise L<paramref name="p"/> distance between rows of
    /// <paramref name="x1"/> and <paramref name="x2"/>. Both must be
    /// rank-2 with the same shape; output is rank-1 of length
    /// <c>batch</c>. Mirrors <c>F.pairwise_distance</c>.
    /// </summary>
    public static Tensor<T> PairwiseDistance<T>(Tensor<T> x1, Tensor<T> x2, double p = 2.0, double eps = 1e-6)
    {
        if (x1 is null) throw new ArgumentNullException(nameof(x1));
        if (x2 is null) throw new ArgumentNullException(nameof(x2));
        if (double.IsNaN(p) || double.IsInfinity(p) || p <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(p), "p must be finite and > 0.");
        if (double.IsNaN(eps) || double.IsInfinity(eps) || eps < 0.0)
            throw new ArgumentOutOfRangeException(nameof(eps), "eps must be finite and ≥ 0.");
        if (x1.Rank != 2 || x2.Rank != 2)
            throw new ArgumentException("PairwiseDistance expects rank-2 inputs.", nameof(x1));
        if (x1._shape[0] != x2._shape[0] || x1._shape[1] != x2._shape[1])
            throw new ArgumentException("x1 and x2 must have the same shape.");
        var ops = MathHelper.GetNumericOperations<T>();
        int batch = x1._shape[0], features = x1._shape[1];
        var output = new Tensor<T>(new[] { batch });
        using var s1Lease = x1.Lease();
        var s1 = s1Lease.Span;
        using var s2Lease = x2.Lease();
        var s2 = s2Lease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;
        if (typeof(T) == typeof(float))
        {
            if (batch > 0)
                PairwiseDistanceFloat(
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(s1)),
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(s2)),
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dst)),
                    batch, features, p, eps);
        }
        else if (typeof(T) == typeof(double))
        {
            if (batch > 0)
                PairwiseDistanceDouble(
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(s1)),
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(s2)),
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dst)),
                    batch, features, p, eps);
        }
        else
        {
            for (int b = 0; b < batch; b++)
            {
                double accum = 0;
                for (int f = 0; f < features; f++)
                {
                    double diff = ops.ToDouble(s1[b * features + f]) - ops.ToDouble(s2[b * features + f]) + eps;
                    accum += Math.Pow(Math.Abs(diff), p);
                }
                dst[b] = ops.FromDouble(Math.Pow(accum, 1.0 / p));
            }
        }
        return output;
    }

    private static void PairwiseDistanceFloat(
        [ReadOnlyOperand] ref float r1, [ReadOnlyOperand] ref float r2, ref float dst,
        int batch, int features, double p, double eps)
    {
        if (p == 2.0)
        {
            int w = System.Numerics.Vector<float>.Count;
            bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && features >= w;
            var vEps = new System.Numerics.Vector<double>(eps);
            for (int b = 0; b < batch; b++)
            {
                int off = b * features;
                double accum = 0.0;
                int f = 0;
#if NET5_0_OR_GREATER
                if (useSimd)
                {
                    // Widen to double before subtracting and squaring, as the scalar tail does.
                    var vSum = System.Numerics.Vector<double>.Zero;
                    for (; f <= features - w; f += w)
                    {
                        var v1 = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref r1, off + f)));
                        var v2 = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref r2, off + f)));
                        System.Numerics.Vector.Widen(v1, out var a1, out var b1);
                        System.Numerics.Vector.Widen(v2, out var a2, out var b2);
                        var dLo = (a1 - a2) + vEps;
                        var dHi = (b1 - b2) + vEps;
                        vSum += dLo * dLo + dHi * dHi;
                    }
                    accum = System.Numerics.Vector.Dot(vSum, System.Numerics.Vector<double>.One);
                }
#endif
                for (; f < features; f++)
                {
                    double d = (double)Unsafe.Add(ref r1, off + f) - Unsafe.Add(ref r2, off + f) + eps;
                    accum += d * d;
                }
                Unsafe.Add(ref dst, b) = (float)Math.Sqrt(accum);
            }
            return;
        }

        double invP = 1.0 / p;
        for (int b = 0; b < batch; b++)
        {
            int off = b * features;
            double accum = 0.0;
            for (int f = 0; f < features; f++)
            {
                double diff = (double)Unsafe.Add(ref r1, off + f) - Unsafe.Add(ref r2, off + f) + eps;
                accum += Math.Pow(Math.Abs(diff), p);
            }
            Unsafe.Add(ref dst, b) = (float)Math.Pow(accum, invP);
        }
    }

    private static void PairwiseDistanceDouble(
        [ReadOnlyOperand] ref double r1, [ReadOnlyOperand] ref double r2, ref double dst,
        int batch, int features, double p, double eps)
    {
        if (p == 2.0)
        {
            int w = System.Numerics.Vector<double>.Count;
            bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && features >= w;
            var vEps = new System.Numerics.Vector<double>(eps);
            for (int b = 0; b < batch; b++)
            {
                int off = b * features;
                double accum = 0.0;
                int f = 0;
#if NET5_0_OR_GREATER
                if (useSimd)
                {
                    var vSum = System.Numerics.Vector<double>.Zero;
                    for (; f <= features - w; f += w)
                    {
                        var v1 = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref r1, off + f)));
                        var v2 = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref r2, off + f)));
                        var d = (v1 - v2) + vEps;
                        vSum += d * d;
                    }
                    accum = System.Numerics.Vector.Dot(vSum, System.Numerics.Vector<double>.One);
                }
#endif
                for (; f < features; f++)
                {
                    double d = Unsafe.Add(ref r1, off + f) - Unsafe.Add(ref r2, off + f) + eps;
                    accum += d * d;
                }
                Unsafe.Add(ref dst, b) = Math.Sqrt(accum);
            }
            return;
        }

        double invP = 1.0 / p;
        for (int b = 0; b < batch; b++)
        {
            int off = b * features;
            double accum = 0.0;
            for (int f = 0; f < features; f++)
            {
                double diff = Unsafe.Add(ref r1, off + f) - Unsafe.Add(ref r2, off + f) + eps;
                accum += Math.Pow(Math.Abs(diff), p);
            }
            Unsafe.Add(ref dst, b) = Math.Pow(accum, invP);
        }
    }

    /// <summary>
    /// Embedding lookup. Returns <c>weight[input[i]]</c> for every index
    /// in <paramref name="input"/>. Output shape is
    /// <c>input.shape + [embedding_dim]</c>. Optional max-norm rescaling
    /// + scale-grad-by-freq tracking mirror PyTorch's
    /// <c>F.embedding</c>.
    /// </summary>
    public static Tensor<T> Embedding<T>(Tensor<int> input, Tensor<T> weight,
        int? paddingIdx = null, double? maxNorm = null, double normType = 2.0,
        bool scaleGradByFreq = false)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        if (weight.Rank != 2)
            throw new ArgumentException("weight must be rank-2 [num_embeddings, embedding_dim].", nameof(weight));
        var ops = MathHelper.GetNumericOperations<T>();
        int numEmb = weight._shape[0];
        int embDim = weight._shape[1];
        // paddingIdx (if supplied) must be a valid row — silently
        // zero-filling for an invalid index would mask data
        // corruption from upstream tokenizers / vocab fixups.
        if (paddingIdx is int pi && (uint)pi >= (uint)numEmb)
            throw new ArgumentOutOfRangeException(nameof(paddingIdx),
                $"paddingIdx {pi} out of range [0, {numEmb}).");
        if (maxNorm is double mn && (double.IsNaN(mn) || double.IsInfinity(mn) || mn <= 0.0))
            throw new ArgumentOutOfRangeException(nameof(maxNorm), "maxNorm must be finite and > 0.");
        if (maxNorm is not null && (double.IsNaN(normType) || double.IsInfinity(normType) || normType <= 0.0))
            throw new ArgumentOutOfRangeException(nameof(normType),
                "normType must be finite and > 0 when maxNorm is set.");

        // Apply max-norm clipping in-place on the weight rows that are
        // referenced. Matches PyTorch behavior — the clipped rows
        // become the "official" representation that backward sees.
        if (maxNorm is not null)
        {
            using var wSpanLease = weight.LeaseWritable();
            var wSpan = wSpanLease.Span;
            var visited = new bool[numEmb];
            using var inputSpanLease = input.Lease();
            var inputSpan = inputSpanLease.Span;
            for (int i = 0; i < inputSpan.Length; i++)
            {
                int row = inputSpan[i];
                if ((uint)row >= (uint)numEmb)
                    throw new ArgumentException(
                        $"Index {row} out of range [0, {numEmb}).", nameof(input));
                if (visited[row]) continue;
                visited[row] = true;
                double normP = 0;
                for (int e = 0; e < embDim; e++)
                {
                    double v = ops.ToDouble(wSpan[row * embDim + e]);
                    normP += Math.Pow(Math.Abs(v), normType);
                }
                double norm = Math.Pow(normP, 1.0 / normType);
                if (norm > maxNorm.Value)
                {
                    double scale = maxNorm.Value / norm;
                    for (int e = 0; e < embDim; e++)
                    {
                        var wv = wSpan[row * embDim + e];
                        wSpan[row * embDim + e] = ops.FromDouble(ops.ToDouble(wv) * scale);
                    }
                }
            }
        }

        var newShape = new int[input.Rank + 1];
        Array.Copy(input._shape, newShape, input.Rank);
        newShape[input.Rank] = embDim;
        var output = new Tensor<T>(newShape);
        using var inSpanLease = input.Lease();
        var inSpan = inSpanLease.Span;
        using var outSpanLease = output.LeaseWritable();
        var outSpan = outSpanLease.Span;
        using var weightSpanLease = weight.Lease();
        var weightSpan = weightSpanLease.Span;
        for (int i = 0; i < inSpan.Length; i++)
        {
            int row = inSpan[i];
            // Validate row bounds BEFORE the paddingIdx short-circuit
            // so an out-of-range index that happens to equal
            // paddingIdx still raises (otherwise corruption masquerades
            // as padding).
            if ((uint)row >= (uint)numEmb)
                throw new ArgumentException($"Index {row} out of range [0, {numEmb}).", nameof(input));
            if (paddingIdx.HasValue && row == paddingIdx.Value)
            {
                outSpan.Slice(i * embDim, embDim).Clear();
                continue;
            }
            weightSpan.Slice(row * embDim, embDim).CopyTo(outSpan.Slice(i * embDim, embDim));
        }
        _ = scaleGradByFreq; // takes effect during backward; forward path is unchanged.
        return output;
    }

    /// <summary>Bag mode for <see cref="EmbeddingBag{T}"/>.</summary>
    public enum EmbeddingBagMode
    {
        /// <summary>Sum the embeddings in each bag.</summary>
        Sum,
        /// <summary>Average the embeddings in each bag.</summary>
        Mean,
        /// <summary>Element-wise max across the bag.</summary>
        Max,
    }

    /// <summary>
    /// Embedding bag — fetches embeddings, then reduces (sum / mean /
    /// max) within each bag delimited by <paramref name="offsets"/>.
    /// Output shape is <c>[bags, embedding_dim]</c>. Mirrors
    /// <c>F.embedding_bag</c>; sub-byte storage support is a follow-up
    /// gated on the existing <c>PackedInt1/2/3/4</c> codecs.
    /// </summary>
    public static Tensor<T> EmbeddingBag<T>(Tensor<int> input, Tensor<T> weight, int[] offsets,
        EmbeddingBagMode mode = EmbeddingBagMode.Mean)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        if (offsets is null) throw new ArgumentNullException(nameof(offsets));
        if (weight.Rank != 2)
            throw new ArgumentException("weight must be rank-2 [num_embeddings, embedding_dim].", nameof(weight));
        if (input.Rank != 1)
            throw new ArgumentException("input must be rank-1 (flattened indices).", nameof(input));
        if (!Enum.IsDefined(typeof(EmbeddingBagMode), mode))
            throw new ArgumentOutOfRangeException(nameof(mode), mode, "Unsupported EmbeddingBagMode.");

        var ops = MathHelper.GetNumericOperations<T>();
        int numEmb = weight._shape[0];
        int bagCount = offsets.Length;
        int embDim = weight._shape[1];
        var output = new Tensor<T>(new[] { bagCount, embDim });
        using var inSpanLease = input.Lease();
        var inSpan = inSpanLease.Span;
        using var weightSpanLease = weight.Lease();
        var weightSpan = weightSpanLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;

        // Pre-validate offsets: non-negative, monotonic, and within
        // input.Length. Catches malformed inputs deterministically
        // instead of letting them surface as negative counts or
        // IndexOutOfRangeException later.
        int previous = 0;
        for (int b = 0; b < bagCount; b++)
        {
            int off = offsets[b];
            if ((uint)off > (uint)inSpan.Length || off < previous)
                throw new ArgumentException(
                    $"offsets must be non-negative, sorted, and ≤ input.Length (got {off} at bag {b}).",
                    nameof(offsets));
            previous = off;
        }

        if (typeof(T) == typeof(float))
        {
            if (bagCount > 0 && embDim > 0)
                EmbeddingBagFloat(inSpan,
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(weightSpan)),
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dst)),
                    offsets, bagCount, numEmb, embDim, mode);
            return output;
        }
        if (typeof(T) == typeof(double))
        {
            if (bagCount > 0 && embDim > 0)
                EmbeddingBagDouble(inSpan,
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(weightSpan)),
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dst)),
                    offsets, bagCount, numEmb, embDim, mode);
            return output;
        }

        for (int b = 0; b < bagCount; b++)
        {
            int start = offsets[b];
            int end = b + 1 < bagCount ? offsets[b + 1] : inSpan.Length;
            int count = end - start;

            for (int e = 0; e < embDim; e++) dst[b * embDim + e] = ops.Zero;
            if (count == 0) continue;

            if (mode == EmbeddingBagMode.Max)
            {
                for (int e = 0; e < embDim; e++)
                {
                    double best = double.NegativeInfinity;
                    for (int k = start; k < end; k++)
                    {
                        int row = inSpan[k];
                        if ((uint)row >= (uint)numEmb)
                            throw new ArgumentException(
                                $"Index {row} out of range [0, {numEmb}).", nameof(input));
                        double v = ops.ToDouble(weightSpan[row * embDim + e]);
                        if (v > best) best = v;
                    }
                    dst[b * embDim + e] = ops.FromDouble(best);
                }
            }
            else
            {
                for (int k = start; k < end; k++)
                {
                    int row = inSpan[k];
                    if ((uint)row >= (uint)numEmb)
                        throw new ArgumentException(
                            $"Index {row} out of range [0, {numEmb}).", nameof(input));
                    for (int e = 0; e < embDim; e++)
                        dst[b * embDim + e] = ops.Add(dst[b * embDim + e], weightSpan[row * embDim + e]);
                }
                if (mode == EmbeddingBagMode.Mean)
                {
                    T inv = ops.Divide(ops.One, ops.FromDouble(count));
                    for (int e = 0; e < embDim; e++)
                        dst[b * embDim + e] = ops.Multiply(dst[b * embDim + e], inv);
                }
            }
        }
        return output;
    }

    private static void EmbeddingBagFloat(
        ReadOnlySpan<int> inSpan, [ReadOnlyOperand] ref float wRef, ref float dRef,
        int[] offsets, int bagCount, int numEmb, int embDim, EmbeddingBagMode mode)
    {
        int w = System.Numerics.Vector<float>.Count;
        bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && embDim >= w;
        for (int b = 0; b < bagCount; b++)
        {
            int start = offsets[b];
            int end = b + 1 < bagCount ? offsets[b + 1] : inSpan.Length;
            int count = end - start;
            int dOff = b * embDim;
            for (int e = 0; e < embDim; e++) Unsafe.Add(ref dRef, dOff + e) = 0f;
            if (count == 0) continue;

            if (mode == EmbeddingBagMode.Max)
            {
                int firstRow = inSpan[start];
                if ((uint)firstRow >= (uint)numEmb)
                    throw new ArgumentException($"Index {firstRow} out of range [0, {numEmb}).");
                int fOff = firstRow * embDim;
                for (int e = 0; e < embDim; e++) Unsafe.Add(ref dRef, dOff + e) = Unsafe.Add(ref wRef, fOff + e);
                for (int k = start + 1; k < end; k++)
                {
                    int row = inSpan[k];
                    if ((uint)row >= (uint)numEmb)
                        throw new ArgumentException($"Index {row} out of range [0, {numEmb}).");
                    int wOff = row * embDim;
                    int e = 0;
#if NET5_0_OR_GREATER
                    if (useSimd)
                    {
                        for (; e <= embDim - w; e += w)
                        {
                            var vd = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dRef, dOff + e)));
                            var vw = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref wRef, wOff + e)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dRef, dOff + e)), System.Numerics.Vector.Max(vd, vw));
                        }
                    }
#endif
                    for (; e < embDim; e++)
                    {
                        float v = Unsafe.Add(ref wRef, wOff + e);
                        if (v > Unsafe.Add(ref dRef, dOff + e)) Unsafe.Add(ref dRef, dOff + e) = v;
                    }
                }
            }
            else
            {
                for (int k = start; k < end; k++)
                {
                    int row = inSpan[k];
                    if ((uint)row >= (uint)numEmb)
                        throw new ArgumentException($"Index {row} out of range [0, {numEmb}).");
                    int wOff = row * embDim;
                    int e = 0;
#if NET5_0_OR_GREATER
                    if (useSimd)
                    {
                        for (; e <= embDim - w; e += w)
                        {
                            var vd = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dRef, dOff + e)));
                            var vw = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref wRef, wOff + e)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dRef, dOff + e)), vd + vw);
                        }
                    }
#endif
                    for (; e < embDim; e++)
                        Unsafe.Add(ref dRef, dOff + e) += Unsafe.Add(ref wRef, wOff + e);
                }
                if (mode == EmbeddingBagMode.Mean)
                {
                    float inv = 1f / count;
                    int e = 0;
#if NET5_0_OR_GREATER
                    if (useSimd)
                    {
                        var vInv = new System.Numerics.Vector<float>(inv);
                        for (; e <= embDim - w; e += w)
                        {
                            var vd = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dRef, dOff + e)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dRef, dOff + e)), vd * vInv);
                        }
                    }
#endif
                    for (; e < embDim; e++) Unsafe.Add(ref dRef, dOff + e) *= inv;
                }
            }
        }
    }

    private static void EmbeddingBagDouble(
        ReadOnlySpan<int> inSpan, [ReadOnlyOperand] ref double wRef, ref double dRef,
        int[] offsets, int bagCount, int numEmb, int embDim, EmbeddingBagMode mode)
    {
        int w = System.Numerics.Vector<double>.Count;
        bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && embDim >= w;
        for (int b = 0; b < bagCount; b++)
        {
            int start = offsets[b];
            int end = b + 1 < bagCount ? offsets[b + 1] : inSpan.Length;
            int count = end - start;
            int dOff = b * embDim;
            for (int e = 0; e < embDim; e++) Unsafe.Add(ref dRef, dOff + e) = 0.0;
            if (count == 0) continue;

            if (mode == EmbeddingBagMode.Max)
            {
                int firstRow = inSpan[start];
                if ((uint)firstRow >= (uint)numEmb)
                    throw new ArgumentException($"Index {firstRow} out of range [0, {numEmb}).");
                int fOff = firstRow * embDim;
                for (int e = 0; e < embDim; e++) Unsafe.Add(ref dRef, dOff + e) = Unsafe.Add(ref wRef, fOff + e);
                for (int k = start + 1; k < end; k++)
                {
                    int row = inSpan[k];
                    if ((uint)row >= (uint)numEmb)
                        throw new ArgumentException($"Index {row} out of range [0, {numEmb}).");
                    int wOff = row * embDim;
                    int e = 0;
#if NET5_0_OR_GREATER
                    if (useSimd)
                    {
                        for (; e <= embDim - w; e += w)
                        {
                            var vd = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dRef, dOff + e)));
                            var vw = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref wRef, wOff + e)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dRef, dOff + e)), System.Numerics.Vector.Max(vd, vw));
                        }
                    }
#endif
                    for (; e < embDim; e++)
                    {
                        double v = Unsafe.Add(ref wRef, wOff + e);
                        if (v > Unsafe.Add(ref dRef, dOff + e)) Unsafe.Add(ref dRef, dOff + e) = v;
                    }
                }
            }
            else
            {
                for (int k = start; k < end; k++)
                {
                    int row = inSpan[k];
                    if ((uint)row >= (uint)numEmb)
                        throw new ArgumentException($"Index {row} out of range [0, {numEmb}).");
                    int wOff = row * embDim;
                    int e = 0;
#if NET5_0_OR_GREATER
                    if (useSimd)
                    {
                        for (; e <= embDim - w; e += w)
                        {
                            var vd = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dRef, dOff + e)));
                            var vw = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref wRef, wOff + e)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dRef, dOff + e)), vd + vw);
                        }
                    }
#endif
                    for (; e < embDim; e++)
                        Unsafe.Add(ref dRef, dOff + e) += Unsafe.Add(ref wRef, wOff + e);
                }
                if (mode == EmbeddingBagMode.Mean)
                {
                    double inv = 1.0 / count;
                    int e = 0;
#if NET5_0_OR_GREATER
                    if (useSimd)
                    {
                        var vInv = new System.Numerics.Vector<double>(inv);
                        for (; e <= embDim - w; e += w)
                        {
                            var vd = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dRef, dOff + e)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dRef, dOff + e)), vd * vInv);
                        }
                    }
#endif
                    for (; e < embDim; e++) Unsafe.Add(ref dRef, dOff + e) *= inv;
                }
            }
        }
    }
}
