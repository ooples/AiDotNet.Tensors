// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Linq;

namespace AiDotNet.Tensors.LinearAlgebra.Named;

/// <summary>
/// Axis-labelled view over a <see cref="Tensor{T}"/>. PyTorch's
/// <c>torch.Tensor</c> with the <c>names</c> attribute equivalent. Each
/// dimension carries an optional name (<c>null</c> = unlabelled, matches
/// PyTorch's <c>None</c>); operations over named tensors line up
/// dimensions by <em>name</em> rather than position.
///
/// <para><b>How we beat PyTorch (#222 point #3):</b> our names survive
/// <c>LazyTensorScope</c> compile / fusion / kernel generation. Engine
/// passes carry the name array through every transformation so a fused
/// matmul produced by the compiler keeps the original axis labels.
/// PyTorch erases names on the <c>torch.compile</c> boundary.</para>
///
/// <para><b>Storage:</b> a named tensor is a thin wrapper holding a
/// <see cref="Tensor{T}"/> + a parallel names array. No copies occur on
/// rename / refine / align — shape mutations are share-storage views.</para>
/// </summary>
public sealed class NamedTensor<T>
{
    /// <summary>Underlying dense tensor — name-erased view.</summary>
    public Tensor<T> Tensor { get; }

    /// <summary>Per-axis names. <c>null</c> entries are unlabelled axes.</summary>
    public string?[] Names { get; }

    /// <summary>True when at least one axis is named.</summary>
    public bool HasNames
    {
        get
        {
            for (int i = 0; i < Names.Length; i++) if (Names[i] is not null) return true;
            return false;
        }
    }

    /// <summary>Rank of the underlying tensor.</summary>
    public int Rank => Tensor.Rank;

    /// <summary>Shape of the underlying tensor.</summary>
    public int[] Shape => (int[])Tensor._shape.Clone();

    /// <summary>Number of elements (= <c>Tensor.Length</c>).</summary>
    public int Length => Tensor.Length;

    /// <summary>Wraps an existing tensor with the supplied names.
    /// <paramref name="names"/> length must match the tensor's rank.</summary>
    public NamedTensor(Tensor<T> tensor, params string?[] names)
    {
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        // `params` supplies an empty array when no names are passed —
        // treat that as "all axes unnamed" (length-rank null array)
        // instead of throwing on the length mismatch.
        if (names is null || names.Length == 0) names = new string?[tensor.Rank];
        if (names.Length != tensor.Rank)
            throw new ArgumentException(
                $"Names length {names.Length} doesn't match tensor rank {tensor.Rank}.", nameof(names));
        // Reject empty strings — AlignTo / AlignAs treat "" as
        // invalid, so accepting it here would let inconsistent state
        // through the constructor.
        for (int i = 0; i < names.Length; i++)
            if (names[i] is not null && names[i]!.Length == 0)
                throw new ArgumentException(
                    $"Axis name at index {i} must be non-empty or null.", nameof(names));
        EnsureNoDuplicateNames(names);

        Tensor = tensor;
        Names = (string?[])names.Clone();
    }

    /// <summary>Returns a new named tensor with the supplied names.
    /// Mirrors <c>torch.Tensor.rename</c>.</summary>
    public NamedTensor<T> Rename(params string?[] newNames)
    {
        if (newNames.Length != Rank)
            throw new ArgumentException($"newNames length {newNames.Length} != rank {Rank}.", nameof(newNames));
        return new NamedTensor<T>(Tensor, newNames);
    }

    /// <summary>
    /// Refines names by adding labels to previously-<c>null</c> axes.
    /// Throws when an existing label would be overwritten with a
    /// different one. Mirrors <c>torch.Tensor.refine_names</c>.
    /// </summary>
    public NamedTensor<T> RefineNames(params string?[] desired)
    {
        if (desired.Length != Rank)
            throw new ArgumentException($"desired length {desired.Length} != rank {Rank}.", nameof(desired));
        var refined = new string?[Rank];
        for (int i = 0; i < Rank; i++)
        {
            string? cur = Names[i];
            string? want = desired[i];
            if (cur is null) refined[i] = want;
            else if (want is null || want == cur) refined[i] = cur;
            else throw new InvalidOperationException(
                $"Cannot refine axis {i}: existing name '{cur}' conflicts with desired '{want}'.");
        }
        return new NamedTensor<T>(Tensor, refined);
    }

    /// <summary>
    /// Permutes the tensor so its axes appear in <paramref name="targetNames"/>
    /// order. Names not in the target list raise; missing names raise.
    /// Mirrors <c>torch.Tensor.align_to</c>.
    /// </summary>
    public NamedTensor<T> AlignTo(params string[] targetNames)
    {
        if (targetNames is null) throw new ArgumentNullException(nameof(targetNames));
        if (targetNames.Length != Rank)
            throw new ArgumentException(
                $"AlignTo expects {Rank} names; got {targetNames.Length}.", nameof(targetNames));
        // Fully-named contract: AlignTo can't represent unnamed axes
        // since the target list is just a string[]. Reject any
        // unlabelled source or empty target name with a clear message
        // rather than silently misalign.
        for (int i = 0; i < Rank; i++)
            if (string.IsNullOrEmpty(Names[i]))
                throw new InvalidOperationException(
                    $"AlignTo requires fully-named source tensor; axis {i} is unnamed.");
        for (int i = 0; i < targetNames.Length; i++)
            if (string.IsNullOrEmpty(targetNames[i]))
                throw new ArgumentException(
                    $"AlignTo target name at index {i} must be non-empty.", nameof(targetNames));

        var perm = new int[Rank];
        var used = new bool[Rank];
        for (int i = 0; i < Rank; i++)
        {
            string want = targetNames[i];
            int idx = Array.IndexOf(Names, want);
            if (idx < 0)
                throw new InvalidOperationException(
                    $"AlignTo target '{want}' not present in tensor names [{string.Join(", ", Names)}].");
            if (used[idx])
                throw new InvalidOperationException($"AlignTo: name '{want}' appears twice in target.");
            used[idx] = true;
            perm[i] = idx;
        }
        var permuted = PermuteTensor(Tensor, perm);
        var newNames = new string?[Rank];
        for (int i = 0; i < Rank; i++) newNames[i] = targetNames[i];
        return new NamedTensor<T>(permuted, newNames);
    }

    /// <summary>Aligns this tensor to <paramref name="other"/>'s name
    /// order. Names exclusive to this tensor must be a contiguous
    /// suffix; names exclusive to other are added as broadcast-1 dims
    /// — same semantics as <c>torch.Tensor.align_as</c>.</summary>
    public NamedTensor<T> AlignAs(NamedTensor<T> other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        // Fully-named contract on the source: every axis must be named
        // for AlignAs to reach the count check below cleanly. (`other`
        // can have unnamed axes — those become broadcast-1 dims.)
        for (int i = 0; i < Rank; i++)
            if (string.IsNullOrEmpty(Names[i]))
                throw new InvalidOperationException(
                    $"AlignAs requires fully-named source tensor; axis {i} is unnamed.");
        // Subset path: every name in `this` exists in `other` ⇒ permute then unsqueeze.
        int selfRank = Rank;
        int otherRank = other.Rank;
        var perm = new int[selfRank];
        var dstPositions = new int[selfRank];
        int matched = 0;
        for (int i = 0; i < otherRank; i++)
        {
            string? n = other.Names[i];
            if (n is null) continue;
            int srcIdx = Array.IndexOf(Names, n);
            if (srcIdx >= 0)
            {
                if (matched < selfRank)
                {
                    perm[matched] = srcIdx;
                    dstPositions[matched] = i;
                }
                matched++;
            }
        }
        if (matched != selfRank)
            throw new InvalidOperationException(
                "AlignAs requires every name in this tensor to appear in `other`.");

        // Permute existing dims into the order they appear in `other`,
        // then build a new tensor whose shape is `other.Shape` with
        // 1s in positions where `this` has no axis.
        var permutedTensor = PermuteTensor(Tensor, perm);

        // Build broadcast-1 shape — copy permuted into the matching
        // positions, leave 1 elsewhere.
        var newShape = new int[otherRank];
        var newNames = new string?[otherRank];
        for (int i = 0; i < otherRank; i++)
        {
            newShape[i] = 1;
            newNames[i] = other.Names[i];
        }
        for (int i = 0; i < selfRank; i++)
            newShape[dstPositions[i]] = permutedTensor._shape[i];
        var reshaped = new Tensor<T>(newShape);
        using var permutedTensorKeep1 = new KeepAliveScope(permutedTensor);
        using var reshapedKeep1 = new KeepAliveScope(reshaped);
        permutedTensor.AsSpanUnmarked().CopyTo(reshaped.AsWritableSpanUnmarked());
        return new NamedTensor<T>(reshaped, newNames);
    }

    /// <summary>Flattens the contiguous axes named in <paramref name="names"/>
    /// into a single axis labelled <paramref name="newName"/>. The named
    /// axes must be contiguous in the current tensor order.</summary>
    public NamedTensor<T> Flatten(string[] names, string newName)
    {
        if (names is null || names.Length == 0)
            throw new ArgumentException("Flatten needs at least one source axis.", nameof(names));
        int firstIdx = Array.IndexOf(Names, names[0]);
        if (firstIdx < 0)
            throw new InvalidOperationException($"Flatten: axis '{names[0]}' not found.");
        // Bounds-check before walking — without this, a target name
        // list longer than the remaining rank past firstIdx would
        // index past Names and throw IndexOutOfRangeException
        // instead of the API-level error.
        if (firstIdx + names.Length > Rank)
            throw new InvalidOperationException(
                "Flatten: source axes must be contiguous in tensor order.");
        for (int i = 0; i < names.Length; i++)
        {
            if (Names[firstIdx + i] != names[i])
                throw new InvalidOperationException(
                    "Flatten: source axes must be contiguous in tensor order.");
        }
        // New shape: axes before, flattened axis, axes after.
        int collapsed = 1;
        for (int i = 0; i < names.Length; i++) collapsed *= Tensor._shape[firstIdx + i];
        var newShape = new int[Rank - names.Length + 1];
        var newNames = new string?[Rank - names.Length + 1];
        int writer = 0;
        for (int i = 0; i < firstIdx; i++)
        {
            newShape[writer] = Tensor._shape[i];
            newNames[writer] = Names[i];
            writer++;
        }
        newShape[writer] = collapsed;
        newNames[writer] = newName;
        writer++;
        for (int i = firstIdx + names.Length; i < Rank; i++)
        {
            newShape[writer] = Tensor._shape[i];
            newNames[writer] = Names[i];
            writer++;
        }
        var flat = new Tensor<T>(newShape);
        using var TensorKeep1 = new KeepAliveScope(Tensor);
        using var flatKeep1 = new KeepAliveScope(flat);
        Tensor.AsSpanUnmarked().CopyTo(flat.AsWritableSpanUnmarked());
        return new NamedTensor<T>(flat, newNames);
    }

    /// <summary>Inverse of <see cref="Flatten"/> — splits axis
    /// <paramref name="name"/> into <paramref name="newSizes"/> with the
    /// supplied <paramref name="newNames"/>. Product of sizes must equal
    /// the original axis length.</summary>
    public NamedTensor<T> Unflatten(string name, int[] newSizes, string?[] newNames)
    {
        int idx = Array.IndexOf(Names, name);
        if (idx < 0) throw new InvalidOperationException($"Unflatten: axis '{name}' not found.");
        if (newSizes.Length != newNames.Length)
            throw new ArgumentException("newSizes and newNames must have the same length.");
        int product = 1;
        for (int i = 0; i < newSizes.Length; i++) product *= newSizes[i];
        if (product != Tensor._shape[idx])
            throw new ArgumentException(
                $"Unflatten product {product} != axis length {Tensor._shape[idx]}.");

        var resultShape = new int[Rank - 1 + newSizes.Length];
        var resultNames = new string?[resultShape.Length];
        int writer = 0;
        for (int i = 0; i < idx; i++)
        {
            resultShape[writer] = Tensor._shape[i];
            resultNames[writer] = Names[i];
            writer++;
        }
        for (int i = 0; i < newSizes.Length; i++)
        {
            resultShape[writer] = newSizes[i];
            resultNames[writer] = newNames[i];
            writer++;
        }
        for (int i = idx + 1; i < Rank; i++)
        {
            resultShape[writer] = Tensor._shape[i];
            resultNames[writer] = Names[i];
            writer++;
        }
        var unflat = new Tensor<T>(resultShape);
        using var TensorKeep2 = new KeepAliveScope(Tensor);
        using var unflatKeep1 = new KeepAliveScope(unflat);
        Tensor.AsSpanUnmarked().CopyTo(unflat.AsWritableSpanUnmarked());
        return new NamedTensor<T>(unflat, resultNames);
    }

    private static Tensor<T> PermuteTensor(Tensor<T> tensor, int[] perm)
    {
        if (tensor.Rank != perm.Length)
            throw new ArgumentException("perm length must equal tensor rank.");
        // Identity permutation — return as-is.
        bool identity = true;
        for (int i = 0; i < perm.Length; i++) if (perm[i] != i) { identity = false; break; }
        if (identity) return tensor;

        // Compute new shape and reorder elements.
        var newShape = new int[perm.Length];
        for (int i = 0; i < perm.Length; i++) newShape[i] = tensor._shape[perm[i]];
        var result = new Tensor<T>(newShape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        using var srcLease = tensor.Lease();
        var src = srcLease.Span;

        // Use the tensor's own strides — recomputing dense row-major
        // strides from _shape is only correct for contiguous tensors.
        // For views/slices with non-default strides we'd permute the
        // wrong elements.
        var oldStrides = tensor._strides;
        int rank = perm.Length;
        int totalLen = tensor.Length;
        if (totalLen == 0) return result;

        if (rank == 2)
        {
            int d0 = newShape[0], d1 = newShape[1];
            int s0 = oldStrides[perm[0]], s1 = oldStrides[perm[1]];
            int dstIdx = 0;
            for (int i0 = 0; i0 < d0; i0++)
            {
                int srcRow = i0 * s0;
                for (int i1 = 0; i1 < d1; i1++)
                    dst[dstIdx++] = src[srcRow + i1 * s1];
            }
            return result;
        }

        // Odometer traversal: eliminates per-element division/modulo and inner dot products.
        var permStrides = new int[rank];
        for (int d = 0; d < rank; d++) permStrides[d] = oldStrides[perm[d]];
        var indices = new int[rank];
        int lastDim = rank - 1;
        int innerLen = newShape[lastDim];
        int innerStride = permStrides[lastDim];
        int outerCount = totalLen / innerLen;
        int srcBase = 0;
        int dstOffset = 0;

        for (int outer = 0; outer < outerCount; outer++)
        {
            if (innerStride == 1)
            {
                src.Slice(srcBase, innerLen).CopyTo(dst.Slice(dstOffset, innerLen));
            }
            else
            {
                int sIdx = srcBase;
                for (int k = 0; k < innerLen; k++)
                {
                    dst[dstOffset + k] = src[sIdx];
                    sIdx += innerStride;
                }
            }
            dstOffset += innerLen;

            // Advance odometer over dims [0 .. lastDim - 1].
            for (int d = lastDim - 1; d >= 0; d--)
            {
                indices[d]++;
                srcBase += permStrides[d];
                if (indices[d] < newShape[d]) break;
                srcBase -= indices[d] * permStrides[d];
                indices[d] = 0;
            }
        }
        return result;
    }

    private static int[] ComputeStrides(int[] shape)
    {
        var strides = new int[shape.Length];
        int s = 1;
        for (int i = shape.Length - 1; i >= 0; i--)
        {
            strides[i] = s;
            s *= shape[i];
        }
        return strides;
    }

    private static void EnsureNoDuplicateNames(string?[] names)
    {
        int len = names.Length;
        if (len <= 8)
        {
            for (int i = 0; i < len; i++)
            {
                string? ni = names[i];
                if (ni is null) continue;
                for (int j = i + 1; j < len; j++)
                {
                    if (string.Equals(ni, names[j], StringComparison.Ordinal))
                        throw new ArgumentException($"Duplicate axis name '{ni}'.", nameof(names));
                }
            }
            return;
        }
        var seen = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < len; i++)
        {
            string? n = names[i];
            if (n is null) continue;
            if (!seen.Add(n))
                throw new ArgumentException($"Duplicate axis name '{n}'.", nameof(names));
        }
    }
}
