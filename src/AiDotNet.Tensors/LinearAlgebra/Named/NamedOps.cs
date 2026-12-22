// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.LinearAlgebra.Named;

/// <summary>
/// Name-aware ops over <see cref="NamedTensor{T}"/>. Element-wise ops
/// align dimensions by name (not position) before computing; reduction
/// ops accept axis names instead of axis indices. Mirrors the named
/// surface PyTorch's <c>named_tensor</c> module exposes.
/// </summary>
public static class NamedOps
{
    private static readonly IEngine Engine = new CpuEngine();

    /// <summary>Element-wise add — broadcasts by name. <paramref name="b"/>'s
    /// names must be a subset of <paramref name="a"/>'s; missing names
    /// are inserted as size-1 broadcast axes. Routes through
    /// <c>TensorAdd</c> so size-1 broadcast dims expand
    /// without an explicit tile copy.</summary>
    public static NamedTensor<T> Add<T>(NamedTensor<T> a, NamedTensor<T> b)
    {
        var (aligned, namesOut) = AlignForBroadcast(a, b, allowLeftSingleton: true);
        var result = Engine.TensorAdd(a.Tensor, aligned);
        return new NamedTensor<T>(result, namesOut);
    }

    /// <summary>Element-wise multiply — same alignment rule as
    /// <see cref="Add{T}"/>.</summary>
    public static NamedTensor<T> Multiply<T>(NamedTensor<T> a, NamedTensor<T> b)
    {
        var (aligned, namesOut) = AlignForBroadcast(a, b, allowLeftSingleton: false);
        // Multiply broadcasts on the same shape rules as add; expand
        // the broadcast axis into a copy first so TensorMultiply
        // (shape-strict) sees matching dims.
        var expanded = ExpandToShape(aligned, a.Tensor._shape);
        var result = Engine.TensorMultiply(a.Tensor, expanded);
        return new NamedTensor<T>(result, namesOut);
    }

    private static Tensor<T> ExpandToShape<T>(Tensor<T> source, int[] targetShape)
    {
        int rank = targetShape.Length;
        // If source already matches, return as-is.
        if (source.Rank == rank)
        {
            bool same = true;
            for (int i = 0; i < rank; i++)
                if (source._shape[i] != targetShape[i]) { same = false; break; }
            if (same) return source;
        }
        // Copy source into a target-shape tensor using an incremental odometer (no per-element % /).
        var result = new Tensor<T>(targetShape);
        int totalLen = result.Length;
        if (totalLen == 0) return result;

        Span<int> srcStrides = rank <= 16 ? stackalloc int[rank] : new int[rank];
        Span<int> effectiveStrides = rank <= 16 ? stackalloc int[rank] : new int[rank];
        Span<int> idx = rank <= 16 ? stackalloc int[rank] : new int[rank];
        int stride = 1;
        for (int d = source.Rank - 1; d >= 0; d--)
        {
            srcStrides[d] = stride;
            stride *= source._shape[d];
        }
        for (int d = 0; d < rank; d++)
        {
            effectiveStrides[d] = (d < source.Rank && source._shape[d] > 1) ? srcStrides[d] : 0;
            idx[d] = 0;
        }

        using var dstSpanLease = result.LeaseWritable();
        var dstSpan = dstSpanLease.Span;
        using var srcSpanLease = source.Lease();
        var srcSpan = srcSpanLease.Span;

        int innerDim = targetShape[rank - 1];
        int innerStride = effectiveStrides[rank - 1];
        int outerCount = totalLen / innerDim;
        int srcBase = 0;
        int dstOffset = 0;

        for (int o = 0; o < outerCount; o++)
        {
            if (innerStride == 1)
            {
                srcSpan.Slice(srcBase, innerDim).CopyTo(dstSpan.Slice(dstOffset, innerDim));
            }
            else if (innerStride == 0)
            {
                dstSpan.Slice(dstOffset, innerDim).Fill(srcSpan[srcBase]);
            }
            else
            {
                for (int i = 0; i < innerDim; i++)
                    dstSpan[dstOffset + i] = srcSpan[srcBase + i * innerStride];
            }
            dstOffset += innerDim;

            for (int d = rank - 2; d >= 0; d--)
            {
                idx[d]++;
                srcBase += effectiveStrides[d];
                if (idx[d] < targetShape[d]) break;
                srcBase -= idx[d] * effectiveStrides[d];
                idx[d] = 0;
            }
        }
        return result;
    }

    /// <summary>
    /// Sums along the axis with name <paramref name="dimName"/>.
    /// Equivalent to <c>tensor.sum(dim="batch")</c> in PyTorch's named
    /// surface — the axis is removed (or kept with size-1 if
    /// <paramref name="keepDim"/> is true) and its label dropped.
    /// </summary>
    public static NamedTensor<T> Sum<T>(NamedTensor<T> a, string dimName, bool keepDim = false)
    {
        int idx = Array.IndexOf(a.Names, dimName);
        if (idx < 0) throw new InvalidOperationException(
            $"Sum: dim '{dimName}' not found in [{string.Join(", ", a.Names)}].");
        var summed = Engine.ReduceSum(a.Tensor, new[] { idx }, keepDim);
        var newNames = BuildNamesAfterReduce(a.Names, idx, keepDim);
        return new NamedTensor<T>(summed, newNames);
    }

    /// <summary>Mean along the named axis.</summary>
    public static NamedTensor<T> Mean<T>(NamedTensor<T> a, string dimName, bool keepDim = false)
    {
        int idx = Array.IndexOf(a.Names, dimName);
        if (idx < 0) throw new InvalidOperationException(
            $"Mean: dim '{dimName}' not found in [{string.Join(", ", a.Names)}].");
        var ops = MathHelper.GetNumericOperations<T>();
        var summed = Engine.ReduceSum(a.Tensor, new[] { idx }, keepDim);
        T scale = ops.Divide(ops.One, ops.FromDouble(a.Tensor._shape[idx]));
        var meaned = Engine.TensorMultiplyScalar(summed, scale);
        var newNames = BuildNamesAfterReduce(a.Names, idx, keepDim);
        return new NamedTensor<T>(meaned, newNames);
    }

    /// <summary>
    /// Aligns <paramref name="b"/> to <paramref name="a"/>'s name layout
    /// for broadcasting. Matching axes retain <paramref name="b"/>'s compatible
    /// size; names absent from <paramref name="b"/> become size-1 axes. Returns
    /// the aligned dense tensor + the result's names array (same as <c>a.Names</c>).
    /// </summary>
    private static (Tensor<T> aligned, string?[] names) AlignForBroadcast<T>(
        NamedTensor<T> a,
        NamedTensor<T> b,
        bool allowLeftSingleton)
    {
        var alignedShape = new int[a.Rank];
        for (int i = 0; i < a.Rank; i++) alignedShape[i] = 1;

        int bRank = b.Rank;
        Span<int> bToA = bRank <= 16 ? stackalloc int[bRank] : new int[bRank];
        for (int i = 0; i < bRank; i++) bToA[i] = -1;

        for (int aIdx = 0; aIdx < a.Rank; aIdx++)
        {
            string? n = a.Names[aIdx];
            if (n is null) continue;
            int bIdx = Array.IndexOf(b.Names, n);
            if (bIdx >= 0)
            {
                int aDim = a.Tensor._shape[aIdx];
                int bDim = b.Tensor._shape[bIdx];
                if (aDim != bDim && aDim != 1 && bDim != 1)
                    throw new InvalidOperationException(
                        $"Broadcast mismatch on axis '{n}': a={aDim} vs b={bDim}.");
                if (!allowLeftSingleton && aDim == 1 && bDim != 1)
                    throw new InvalidOperationException(
                        $"Broadcast mismatch on axis '{n}': a={aDim} vs b={bDim}.");
                alignedShape[aIdx] = bDim;
                bToA[bIdx] = aIdx;
            }
        }
        bool monotonic = true;
        int prevA = -1;
        for (int bIdx = 0; bIdx < bRank; bIdx++)
        {
            if (b.Names[bIdx] is null)
            {
                if (b.Tensor._shape[bIdx] != 1)
                    throw new InvalidOperationException(
                        $"Broadcast: unnamed axis {bIdx} in b must have size 1, got {b.Tensor._shape[bIdx]}.");
                continue;
            }
            int mappedA = bToA[bIdx];
            if (mappedA < 0)
                throw new InvalidOperationException(
                    $"Broadcast: name '{b.Names[bIdx]}' from b is not in a's names.");
            if (b.Tensor._shape[bIdx] > 1)
            {
                if (mappedA < prevA) monotonic = false;
                prevA = mappedA;
            }
        }

        var aligned = new Tensor<T>(alignedShape);
        int bLen = b.Tensor.Length;
        if (bLen == 0)
            return (aligned, (string?[])a.Names.Clone());

        using var bSpanLease = b.Tensor.Lease();
        var bSpan = bSpanLease.Span;
        using var dstLease = aligned.LeaseWritable();
        var dst = dstLease.Span;

        // Fast path: non-singleton axes of b appear in the same relative order as in a,
        // so the flat memory layout is identical — single vectorized CopyTo.
        if (monotonic)
        {
            bSpan.CopyTo(dst);
            return (aligned, (string?[])a.Names.Clone());
        }

        // General permutation path: incremental odometer with zero Dictionary / % / / per element.
        var bShape = b.Tensor._shape;
        Span<int> alignedStrides = a.Rank <= 16 ? stackalloc int[a.Rank] : new int[a.Rank];
        int st = 1;
        for (int d = a.Rank - 1; d >= 0; d--)
        {
            alignedStrides[d] = st;
            st *= alignedShape[d];
        }
        Span<int> dstStep = bRank <= 16 ? stackalloc int[bRank] : new int[bRank];
        Span<int> bIdxBuf = bRank <= 16 ? stackalloc int[bRank] : new int[bRank];
        for (int d = 0; d < bRank; d++)
        {
            int mappedA = bToA[d];
            dstStep[d] = mappedA >= 0 ? alignedStrides[mappedA] : 0;
            bIdxBuf[d] = 0;
        }

        int linearA = 0;
        for (int linearB = 0; linearB < bLen; linearB++)
        {
            dst[linearA] = bSpan[linearB];
            for (int d = bRank - 1; d >= 0; d--)
            {
                bIdxBuf[d]++;
                linearA += dstStep[d];
                if (bIdxBuf[d] < bShape[d]) break;
                linearA -= bIdxBuf[d] * dstStep[d];
                bIdxBuf[d] = 0;
            }
        }
        return (aligned, (string?[])a.Names.Clone());
    }

    private static string?[] BuildNamesAfterReduce(string?[] src, int reducedAxis, bool keepDim)
    {
        if (keepDim)
        {
            var copy = (string?[])src.Clone();
            copy[reducedAxis] = null; // reduced axes lose their label.
            return copy;
        }
        var result = new string?[src.Length - 1];
        int w = 0;
        for (int i = 0; i < src.Length; i++)
            if (i != reducedAxis) result[w++] = src[i];
        return result;
    }
}
