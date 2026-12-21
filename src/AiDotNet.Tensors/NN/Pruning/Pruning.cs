// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.NN.Pruning;

/// <summary>
/// Pruning APIs — <c>torch.nn.utils.prune</c> equivalent. Each entry
/// returns a <see cref="PrunedTensor{T}"/> bundling the original raw
/// values + a binary mask. The masked product
/// <c>raw ⊙ mask</c> is what downstream ops should consume; calling
/// <see cref="Pruning.Remove{T}"/> consolidates the mask into the raw
/// values.
/// </summary>
public static class Pruning
{
    /// <summary>L1-magnitude unstructured pruning — zeros out the
    /// <paramref name="amount"/> fraction of weights with the smallest
    /// absolute value. Mirrors <c>prune.l1_unstructured</c>.</summary>
    public static PrunedTensor<T> L1Unstructured<T>(Tensor<T> raw, double amount)
    {
        if (raw is null) throw new ArgumentNullException(nameof(raw));
        if (amount < 0 || amount > 1) throw new ArgumentOutOfRangeException(nameof(amount));
        var ops = MathHelper.GetNumericOperations<T>();
        int total = raw.Length;
        int toPrune = (int)Math.Round(amount * total);
        var mask = new bool[total];
        if (toPrune == 0)
        {
            for (int i = 0; i < total; i++) mask[i] = true;
            return new PrunedTensor<T>(raw, mask);
        }
        if (toPrune >= total)
            return new PrunedTensor<T>(raw, mask);

        // Threshold-only pruning under-counts when values tie at the
        // cutoff. Switch to the (score, index) sort: take the first
        // `toPrune` indices in ascending magnitude as the prune set.
        // Exact-count regardless of ties; matches PyTorch's
        // prune.l1_unstructured semantics.
        using var srcLease = raw.Lease();
        var src = srcLease.Span;
        for (int i = 0; i < total; i++) mask[i] = true;
        if (typeof(T) == typeof(float))
        {
            L1PruneFloat(ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(src)), total, toPrune, mask);
        }
        else if (typeof(T) == typeof(double))
        {
            L1PruneDouble(ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(src)), total, toPrune, mask);
        }
        else
        {
            var indexed = new (double Mag, int Idx)[total];
            for (int i = 0; i < total; i++) indexed[i] = (Math.Abs(ops.ToDouble(src[i])), i);
            Array.Sort(indexed, (a, b) => a.Mag.CompareTo(b.Mag));
            for (int k = 0; k < toPrune; k++) mask[indexed[k].Idx] = false;
        }
        return new PrunedTensor<T>(raw, mask);
    }

    private static void L1PruneFloat([ReadOnlyOperand] ref float sRef, int total, int toPrune, bool[] mask)
    {
        var mags = ArrayPool<float>.Shared.Rent(total);
        var idx = ArrayPool<int>.Shared.Rent(total);
        try
        {
            for (int i = 0; i < total; i++) { mags[i] = Math.Abs(Unsafe.Add(ref sRef, i)); idx[i] = i; }
#if NET5_0_OR_GREATER
            mags.AsSpan(0, total).Sort(idx.AsSpan(0, total));
#else
            Array.Sort(mags, idx, 0, total);
#endif
            for (int k = 0; k < toPrune; k++) mask[idx[k]] = false;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(mags);
            ArrayPool<int>.Shared.Return(idx);
        }
    }

    private static void L1PruneDouble([ReadOnlyOperand] ref double sRef, int total, int toPrune, bool[] mask)
    {
        var mags = ArrayPool<double>.Shared.Rent(total);
        var idx = ArrayPool<int>.Shared.Rent(total);
        try
        {
            for (int i = 0; i < total; i++) { mags[i] = Math.Abs(Unsafe.Add(ref sRef, i)); idx[i] = i; }
#if NET5_0_OR_GREATER
            mags.AsSpan(0, total).Sort(idx.AsSpan(0, total));
#else
            Array.Sort(mags, idx, 0, total);
#endif
            for (int k = 0; k < toPrune; k++) mask[idx[k]] = false;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(mags);
            ArrayPool<int>.Shared.Return(idx);
        }
    }

    /// <summary>Random unstructured pruning. <paramref name="seed"/>
    /// chooses the random subset.</summary>
    public static PrunedTensor<T> RandomUnstructured<T>(Tensor<T> raw, double amount, int seed = 0)
    {
        if (raw is null) throw new ArgumentNullException(nameof(raw));
        if (amount < 0 || amount > 1) throw new ArgumentOutOfRangeException(nameof(amount));
        int total = raw.Length;
        int toPrune = (int)Math.Round(amount * total);
        var mask = new bool[total];
        for (int i = 0; i < total; i++) mask[i] = true;
        if (toPrune == 0) return new PrunedTensor<T>(raw, mask);

        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var indices = ArrayPool<int>.Shared.Rent(total);
        try
        {
            for (int i = 0; i < total; i++) indices[i] = i;
            // Fisher-Yates shuffle, then pick the first `toPrune` to mask out.
            for (int i = total - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (indices[i], indices[j]) = (indices[j], indices[i]);
            }
            for (int k = 0; k < toPrune; k++) mask[indices[k]] = false;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(indices);
        }
        return new PrunedTensor<T>(raw, mask);
    }

    /// <summary>Ln-norm structured pruning along the dimension
    /// <paramref name="dim"/>. Slices with the smallest L<paramref name="n"/>
    /// norm get the entire slice masked. Mirrors <c>prune.ln_structured</c>.</summary>
    public static PrunedTensor<T> LnStructured<T>(Tensor<T> raw, double amount, int n, int dim)
    {
        if (raw is null) throw new ArgumentNullException(nameof(raw));
        if (amount < 0 || amount > 1) throw new ArgumentOutOfRangeException(nameof(amount));
        if (dim < 0 || dim >= raw.Rank) throw new ArgumentOutOfRangeException(nameof(dim));
        var ops = MathHelper.GetNumericOperations<T>();

        int outer = 1, axisLen = raw._shape[dim], inner = 1;
        for (int i = 0; i < dim; i++) outer *= raw._shape[i];
        for (int i = dim + 1; i < raw.Rank; i++) inner *= raw._shape[i];

        var sliceNorms = ArrayPool<double>.Shared.Rent(axisLen);
        var sliceIdx = ArrayPool<int>.Shared.Rent(axisLen);
        var pruneSlice = ArrayPool<bool>.Shared.Rent(axisLen);
        try
        {
            using var srcLease = raw.Lease();
            var src = srcLease.Span;
            if (typeof(T) == typeof(float) && src.Length > 0)
            {
                ComputeSliceNormsFloat(ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(src)), outer, axisLen, inner, n, sliceNorms);
            }
            else if (typeof(T) == typeof(double) && src.Length > 0)
            {
                ComputeSliceNormsDouble(ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(src)), outer, axisLen, inner, n, sliceNorms);
            }
            else
            {
                for (int a = 0; a < axisLen; a++)
                {
                    double normN = 0;
                    for (int o = 0; o < outer; o++)
                    {
                        for (int i = 0; i < inner; i++)
                        {
                            double v = ops.ToDouble(src[(o * axisLen + a) * inner + i]);
                            normN += Math.Pow(Math.Abs(v), n);
                        }
                    }
                    sliceNorms[a] = Math.Pow(normN, 1.0 / n);
                }
            }

            int toPrune = (int)Math.Round(amount * axisLen);
            for (int a = 0; a < axisLen; a++) sliceIdx[a] = a;
#if NET5_0_OR_GREATER
            sliceNorms.AsSpan(0, axisLen).Sort(sliceIdx.AsSpan(0, axisLen));
#else
            Array.Sort(sliceNorms, sliceIdx, 0, axisLen);
#endif
            Array.Clear(pruneSlice, 0, axisLen);
            for (int k = 0; k < toPrune; k++) pruneSlice[sliceIdx[k]] = true;

            var mask = new bool[raw.Length];
            for (int a = 0; a < axisLen; a++)
            {
                bool keep = !pruneSlice[a];
                for (int o = 0; o < outer; o++)
                    for (int i = 0; i < inner; i++)
                        mask[(o * axisLen + a) * inner + i] = keep;
            }
            return new PrunedTensor<T>(raw, mask);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(sliceNorms);
            ArrayPool<int>.Shared.Return(sliceIdx);
            ArrayPool<bool>.Shared.Return(pruneSlice);
        }
    }

    private static void ComputeSliceNormsFloat([ReadOnlyOperand] ref float sRef, int outer, int axisLen, int inner, int n, double[] sliceNorms)
    {
        int w = System.Numerics.Vector<float>.Count;
        bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && inner >= w;
        if (n == 2)
        {
            for (int a = 0; a < axisLen; a++)
            {
                double sumSq = 0.0;
                for (int o = 0; o < outer; o++)
                {
                    int off = (o * axisLen + a) * inner;
                    int i = 0;
#if NET5_0_OR_GREATER
                    if (useSimd)
                    {
                        // Widen before squaring, as the scalar tail does: float squares under/overflow.
                        var vSum = System.Numerics.Vector<double>.Zero;
                        for (; i <= inner - w; i += w)
                        {
                            var v = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref sRef, off + i)));
                            System.Numerics.Vector.Widen(v, out var lo, out var hi);
                            vSum += lo * lo + hi * hi;
                        }
                        sumSq += System.Numerics.Vector.Dot(vSum, System.Numerics.Vector<double>.One);
                    }
#endif
                    for (; i < inner; i++) { double v = Unsafe.Add(ref sRef, off + i); sumSq += v * v; }
                }
                sliceNorms[a] = Math.Sqrt(sumSq);
            }
            return;
        }
        if (n == 1)
        {
            for (int a = 0; a < axisLen; a++)
            {
                double sum = 0.0;
                for (int o = 0; o < outer; o++)
                {
                    int off = (o * axisLen + a) * inner;
                    int i = 0;
#if NET5_0_OR_GREATER
                    if (useSimd)
                    {
                        var vSum = System.Numerics.Vector<double>.Zero;
                        for (; i <= inner - w; i += w)
                        {
                            var v = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref sRef, off + i)));
                            System.Numerics.Vector.Widen(System.Numerics.Vector.Abs(v), out var lo, out var hi);
                            vSum += lo + hi;
                        }
                        sum += System.Numerics.Vector.Dot(vSum, System.Numerics.Vector<double>.One);
                    }
#endif
                    for (; i < inner; i++) sum += Math.Abs(Unsafe.Add(ref sRef, off + i));
                }
                sliceNorms[a] = sum;
            }
            return;
        }
        double invN = 1.0 / n;
        for (int a = 0; a < axisLen; a++)
        {
            double normN = 0.0;
            for (int o = 0; o < outer; o++)
            {
                int off = (o * axisLen + a) * inner;
                for (int i = 0; i < inner; i++)
                    normN += Math.Pow(Math.Abs(Unsafe.Add(ref sRef, off + i)), n);
            }
            sliceNorms[a] = Math.Pow(normN, invN);
        }
    }

    private static void ComputeSliceNormsDouble([ReadOnlyOperand] ref double sRef, int outer, int axisLen, int inner, int n, double[] sliceNorms)
    {
        int w = System.Numerics.Vector<double>.Count;
        bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && inner >= w;
        if (n == 2)
        {
            for (int a = 0; a < axisLen; a++)
            {
                double sumSq = 0.0;
                for (int o = 0; o < outer; o++)
                {
                    int off = (o * axisLen + a) * inner;
                    int i = 0;
#if NET5_0_OR_GREATER
                    if (useSimd)
                    {
                        var vSum = System.Numerics.Vector<double>.Zero;
                        for (; i <= inner - w; i += w)
                        {
                            var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sRef, off + i)));
                            vSum += v * v;
                        }
                        sumSq += System.Numerics.Vector.Dot(vSum, System.Numerics.Vector<double>.One);
                    }
#endif
                    for (; i < inner; i++) { double v = Unsafe.Add(ref sRef, off + i); sumSq += v * v; }
                }
                sliceNorms[a] = Math.Sqrt(sumSq);
            }
            return;
        }
        if (n == 1)
        {
            for (int a = 0; a < axisLen; a++)
            {
                double sum = 0.0;
                for (int o = 0; o < outer; o++)
                {
                    int off = (o * axisLen + a) * inner;
                    int i = 0;
#if NET5_0_OR_GREATER
                    if (useSimd)
                    {
                        var vSum = System.Numerics.Vector<double>.Zero;
                        for (; i <= inner - w; i += w)
                        {
                            var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sRef, off + i)));
                            vSum += System.Numerics.Vector.Abs(v);
                        }
                        sum += System.Numerics.Vector.Dot(vSum, System.Numerics.Vector<double>.One);
                    }
#endif
                    for (; i < inner; i++) sum += Math.Abs(Unsafe.Add(ref sRef, off + i));
                }
                sliceNorms[a] = sum;
            }
            return;
        }
        double invN = 1.0 / n;
        for (int a = 0; a < axisLen; a++)
        {
            double normN = 0.0;
            for (int o = 0; o < outer; o++)
            {
                int off = (o * axisLen + a) * inner;
                for (int i = 0; i < inner; i++)
                    normN += Math.Pow(Math.Abs(Unsafe.Add(ref sRef, off + i)), n);
            }
            sliceNorms[a] = Math.Pow(normN, invN);
        }
    }

    /// <summary>Random structured pruning along
    /// <paramref name="dim"/>. Same shape as
    /// <see cref="LnStructured{T}"/> but the slice selection is random.</summary>
    public static PrunedTensor<T> RandomStructured<T>(Tensor<T> raw, double amount, int dim, int seed = 0)
    {
        if (raw is null) throw new ArgumentNullException(nameof(raw));
        if (amount < 0 || amount > 1) throw new ArgumentOutOfRangeException(nameof(amount));
        if (dim < 0 || dim >= raw.Rank) throw new ArgumentOutOfRangeException(nameof(dim));

        int outer = 1, axisLen = raw._shape[dim], inner = 1;
        for (int i = 0; i < dim; i++) outer *= raw._shape[i];
        for (int i = dim + 1; i < raw.Rank; i++) inner *= raw._shape[i];

        int toPrune = (int)Math.Round(amount * axisLen);
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var sliceIndices = new int[axisLen];
        for (int i = 0; i < axisLen; i++) sliceIndices[i] = i;
        for (int i = axisLen - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (sliceIndices[i], sliceIndices[j]) = (sliceIndices[j], sliceIndices[i]);
        }
        var prune = new bool[axisLen];
        for (int k = 0; k < toPrune; k++) prune[sliceIndices[k]] = true;

        var mask = new bool[raw.Length];
        for (int a = 0; a < axisLen; a++)
        {
            bool keep = !prune[a];
            for (int o = 0; o < outer; o++)
                for (int i = 0; i < inner; i++)
                    mask[(o * axisLen + a) * inner + i] = keep;
        }
        return new PrunedTensor<T>(raw, mask);
    }

    /// <summary>Global unstructured L1 pruning across multiple
    /// tensors — picks the <paramref name="amount"/> fraction of the
    /// smallest-magnitude weights from the combined pool. Mirrors
    /// <c>prune.global_unstructured</c>.</summary>
    public static PrunedTensor<T>[] GlobalUnstructured<T>(Tensor<T>[] raws, double amount)
    {
        if (raws is null) throw new ArgumentNullException(nameof(raws));
        for (int i = 0; i < raws.Length; i++)
            if (raws[i] is null)
                throw new ArgumentException($"raws[{i}] is null.", nameof(raws));
        if (amount < 0 || amount > 1) throw new ArgumentOutOfRangeException(nameof(amount));
        var ops = MathHelper.GetNumericOperations<T>();
        int total = 0;
        for (int t = 0; t < raws.Length; t++) total += raws[t].Length;
        int toPrune = (int)Math.Round(amount * total);

        var pool = ArrayPool<double>.Shared.Rent(Math.Max(1, total));
        var idx = ArrayPool<int>.Shared.Rent(Math.Max(1, total));
        var pruneSet = ArrayPool<bool>.Shared.Rent(Math.Max(1, total));
        try
        {
            int cursor = 0;
            if (typeof(T) == typeof(float))
            {
                for (int t = 0; t < raws.Length; t++)
                {
                    var span = raws[t].AsSpan();
                    if (span.Length > 0)
                    {
                        ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
                        for (int i = 0; i < span.Length; i++) pool[cursor++] = Math.Abs(Unsafe.Add(ref sRef, i));
                    }
                }
            }
            else if (typeof(T) == typeof(double))
            {
                for (int t = 0; t < raws.Length; t++)
                {
                    var span = raws[t].AsSpan();
                    if (span.Length > 0)
                    {
                        ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
                        for (int i = 0; i < span.Length; i++) pool[cursor++] = Math.Abs(Unsafe.Add(ref sRef, i));
                    }
                }
            }
            else
            {
                for (int t = 0; t < raws.Length; t++)
                {
                    var span = raws[t].AsSpan();
                    for (int i = 0; i < span.Length; i++) pool[cursor++] = Math.Abs(ops.ToDouble(span[i]));
                }
            }
            for (int i = 0; i < total; i++) idx[i] = i;
#if NET5_0_OR_GREATER
            pool.AsSpan(0, total).Sort(idx.AsSpan(0, total));
#else
            Array.Sort(pool, idx, 0, total);
#endif
            Array.Clear(pruneSet, 0, total);
            for (int k = 0; k < toPrune; k++) pruneSet[idx[k]] = true;

            var result = new PrunedTensor<T>[raws.Length];
            cursor = 0;
            for (int t = 0; t < raws.Length; t++)
            {
                int len = raws[t].Length;
                var mask = new bool[len];
                for (int i = 0; i < len; i++) mask[i] = !pruneSet[cursor + i];
                result[t] = new PrunedTensor<T>(raws[t], mask);
                cursor += len;
            }
            return result;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(pool);
            ArrayPool<int>.Shared.Return(idx);
            ArrayPool<bool>.Shared.Return(pruneSet);
        }
    }

    /// <summary>Apply a custom user-supplied mask. Mirrors
    /// <c>prune.custom_from_mask</c>.</summary>
    public static PrunedTensor<T> CustomFromMask<T>(Tensor<T> raw, bool[] mask)
    {
        if (raw is null) throw new ArgumentNullException(nameof(raw));
        if (mask is null) throw new ArgumentNullException(nameof(mask));
        if (mask.Length != raw.Length)
            throw new ArgumentException(
                $"Mask length {mask.Length} doesn't match tensor length {raw.Length}.", nameof(mask));
        return new PrunedTensor<T>(raw, mask);
    }

    /// <summary>Consolidates the mask into the raw values — the
    /// resulting tensor has zeros wherever the mask was false. Mirrors
    /// <c>prune.remove</c>.</summary>
    public static Tensor<T> Remove<T>(PrunedTensor<T> pruned)
    {
        if (pruned is null) throw new ArgumentNullException(nameof(pruned));
        var ops = MathHelper.GetNumericOperations<T>();
        var output = new Tensor<T>((int[])pruned.Raw._shape.Clone());
        using var srcLease = pruned.Raw.Lease();
        var src = srcLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;
        for (int i = 0; i < src.Length; i++)
            dst[i] = pruned.IsKept(i) ? src[i] : ops.Zero;
        return output;
    }
}

/// <summary>Bundle of a raw parameter + a per-element keep/prune mask.
/// <see cref="EffectiveValue"/> returns <c>raw ⊙ mask</c>; the mask
/// can be inspected via <see cref="IsKept"/>.</summary>
public sealed class PrunedTensor<T>
{
    /// <summary>The underlying raw values — unaffected by pruning until
    /// <see cref="Pruning.Remove{T}"/> consolidates.</summary>
    public Tensor<T> Raw { get; }

    private readonly bool[] _mask;

    /// <summary>Number of un-pruned (kept) lanes.</summary>
    public int KeptCount { get; }

    /// <summary>Constructs a pruned tensor with an explicit mask.
    /// <paramref name="mask"/> must have the same length as
    /// <paramref name="raw"/>; mismatched masks would surface as
    /// IndexOutOfRangeException in <see cref="IsKept"/> /
    /// <see cref="Pruning.Remove{T}"/>.
    ///
    /// <para>The mask is cloned on entry so the caller can't mutate
    /// it after construction (which would silently change pruning
    /// behaviour while <see cref="KeptCount"/> stays stale).</para></summary>
    public PrunedTensor(Tensor<T> raw, bool[] mask)
    {
        if (raw is null) throw new ArgumentNullException(nameof(raw));
        if (mask is null) throw new ArgumentNullException(nameof(mask));
        if (mask.Length != raw.Length)
            throw new ArgumentException(
                $"Mask length {mask.Length} doesn't match tensor length {raw.Length}.", nameof(mask));
        Raw = raw;
        _mask = (bool[])mask.Clone();
        int kept = 0;
        for (int i = 0; i < _mask.Length; i++) if (_mask[i]) kept++;
        KeptCount = kept;
    }

    /// <summary>True when lane <paramref name="i"/> survived pruning.</summary>
    public bool IsKept(int i) => _mask[i];

    /// <summary>The raw tensor with masked-out lanes zeroed —
    /// equivalent to calling <see cref="Pruning.Remove{T}"/>.</summary>
    public Tensor<T> EffectiveValue() => Pruning.Remove(this);

    /// <summary>Read-only view of the mask. Wrapped via
    /// <see cref="Array.AsReadOnly{T}"/> so callers can't downcast
    /// back to <c>bool[]</c> and mutate the internal mask
    /// (<c>(IReadOnlyList&lt;bool&gt;)bool[]</c> is the same array
    /// reference; the wrapper breaks that round-trip).</summary>
    public IReadOnlyList<bool> Mask => Array.AsReadOnly(_mask);
}
