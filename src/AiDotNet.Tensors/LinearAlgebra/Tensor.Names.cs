using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// Named dimensions (torch named tensors): a name per dimension, and the operations that set, check and use them —
/// <see cref="Rename(string?[])"/>, <see cref="RenameInPlace(string?[])"/>, <see cref="RefineNames"/>,
/// <see cref="AlignTo"/>, <see cref="AlignAs"/> and <see cref="AlignTensors"/>.
/// </summary>
/// <remarks>
/// <para>Names are metadata of the tensor object. The naming operations return views that share the storage (and are
/// tracked by the gradient tape), as torch's do. Other operations return unnamed results: names are not propagated
/// through arithmetic, reductions or layers the way torch's prototype named-tensor support propagates them.</para>
/// <para>"..." in a name list stands for the dimensions not otherwise listed, in order.</para>
/// </remarks>
public partial class Tensor<T>
{
    private const string Ellipsis = "...";
    private string?[]? _names;

    /// <summary>The name of each dimension; null entries are unnamed (torch <c>Tensor.names</c>). A read-only view of
    /// the tensor's own copy: changing the array a caller passed in, or casting this back, cannot change the names.</summary>
    public IReadOnlyList<string?> Names => Array.AsReadOnly(_names ?? new string?[Rank]);

    /// <summary>True when any dimension has a name (torch <c>has_names</c>).</summary>
    public bool HasNames()
    {
        var names = _names;
        if (names is null) return false;
        for (int i = 0; i < names.Length; i++)
            if (names[i] is not null) return true;
        return false;
    }

    /// <summary>
    /// A view of this tensor with its dimensions named <paramref name="names"/> (torch <c>rename</c>); no names, or a
    /// single null, removes them. "..." keeps the names of the dimensions it covers.
    /// </summary>
    public Tensor<T> Rename(params string?[] names)
    {
        var alias = NamedAlias();
        alias._names = ResolveRename(names);
        return alias;
    }

    /// <summary>A view of this tensor with names renamed through <paramref name="mapping"/> (torch <c>rename(**rename_map)</c>).</summary>
    public Tensor<T> Rename(IReadOnlyDictionary<string, string> mapping)
    {
        var alias = NamedAlias();
        alias._names = ResolveMapping(mapping);
        return alias;
    }

    /// <summary>Names this tensor's dimensions in place and returns it (torch <c>rename_</c>); see <see cref="Rename(string?[])"/>.</summary>
    public Tensor<T> RenameInPlace(params string?[] names)
    {
        _names = ResolveRename(names);
        return this;
    }

    /// <summary>Renames this tensor's dimensions in place through <paramref name="mapping"/> and returns it (torch <c>rename_(**rename_map)</c>).</summary>
    public Tensor<T> RenameInPlace(IReadOnlyDictionary<string, string> mapping)
    {
        _names = ResolveMapping(mapping);
        return this;
    }

    /// <summary>
    /// A view with unnamed dimensions given names (torch <c>refine_names</c>): a named dimension must keep its name,
    /// so refining checks the names already there.
    /// </summary>
    public Tensor<T> RefineNames(params string[] names)
    {
        int rank = Rank;
        var current = _names;
        var inputNullable = new string?[names.Length];
        for (int i = 0; i < names.Length; i++) inputNullable[i] = names[i];
        var currentArr = current ?? new string?[rank];
        var refined = ExpandEllipsis(inputNullable, currentArr);
        if (current is not null)
        {
            for (int d = 0; d < rank; d++)
                if (current[d] is not null && current[d] != refined[d])
                    throw new InvalidOperationException($"Cannot refine dimension {d} from '{current[d]}' to '{refined[d]}': a named dimension keeps its name.");
        }
        var alias = NamedAlias();
        alias._names = CheckNames(refined);
        return alias;
    }

    /// <summary>
    /// This tensor with its dimensions permuted to the order of <paramref name="names"/>, a size-1 dimension inserted
    /// for each name it lacks (torch <c>align_to</c>). Every dimension must be named; "..." places the remaining ones.
    /// </summary>
    public Tensor<T> AlignTo(params string[] names)
    {
        if (names is null) throw new ArgumentNullException(nameof(names));
        int ellipsisIdx = -1;
        for (int i = 0; i < names.Length; i++)
        {
            var n = names[i];
            if (n is null || n.Length == 0)
                throw new ArgumentException("align_to names must be non-null and non-empty.", nameof(names));
            if (n == Ellipsis)
            {
                if (ellipsisIdx >= 0)
                    throw new ArgumentException("At most one \"...\" per name list.", nameof(names));
                ellipsisIdx = i;
            }
        }
        int rank = Rank;
        // A rank-0 tensor has no dimensions to name, so its null name list counts as fully named.
        var current = _names ?? (rank == 0 ? Array.Empty<string?>() : null);
        if (current is null)
            throw new InvalidOperationException("align_to needs every dimension of the tensor named.");
        for (int d = 0; d < rank; d++)
            if (current[d] is null)
                throw new InvalidOperationException("align_to needs every dimension of the tensor named.");

        // Expand "..." into the tensor's dimensions not explicitly listed, in their order.
        int orderLen;
        string?[] order;
        if (ellipsisIdx < 0)
        {
            orderLen = names.Length;
            order = new string?[orderLen];
            for (int i = 0; i < orderLen; i++) order[i] = names[i];
        }
        else
        {
            int extraCount = 0;
            for (int d = 0; d < rank; d++)
            {
                var c = current[d];
                if (c is not null && Array.IndexOf(names, c) < 0) extraCount++;
            }
            orderLen = names.Length - 1 + extraCount;
            order = new string?[orderLen];
            int pos = 0;
            for (int i = 0; i < names.Length; i++)
            {
                if (i == ellipsisIdx)
                {
                    for (int d = 0; d < rank; d++)
                    {
                        var c = current[d];
                        if (c is not null && Array.IndexOf(names, c) < 0)
                            order[pos++] = c;
                    }
                }
                else
                {
                    order[pos++] = names[i];
                }
            }
        }

        // Verify no current dimension was dropped.
        for (int d = 0; d < rank; d++)
        {
            var c = current[d];
            if (Array.IndexOf(order, c) < 0)
                throw new InvalidOperationException($"align_to would drop dimension '{c}'; list it or use \"...\".");
        }
        // Verify distinctness (typical tensor rank <= 8: O(R^2) beats HashSet alloc).
        for (int i = 0; i < orderLen; i++)
        {
            var oi = order[i];
            for (int j = i + 1; j < orderLen; j++)
                if (oi == order[j])
                    throw new ArgumentException("align_to names must be distinct.", nameof(names));
        }

        var perm = new int[rank];
        int permPos = 0;
        bool isIdentityPerm = orderLen == rank;
        for (int i = 0; i < orderLen; i++)
        {
            int src = Array.IndexOf(current, order[i]);
            if (src >= 0)
            {
                if (src != permPos) isIdentityPerm = false;
                perm[permPos++] = src;
            }
        }

        if (isIdentityPerm)
        {
            var same = NamedAlias();
            same._names = order;
            return same;
        }
        if (IsSparse)
        {
            // A sparse tensor has no strided storage to view: permute and reshape through the engine (recorded ops).
            IEngine engine = AiDotNetEngine.Current;
            var permuted = engine.TensorPermute(this, perm);
            var sparseShape = new int[orderLen];
            bool shapeMatches = orderLen == permuted._shape.Length;
            for (int i = 0; i < orderLen; i++)
            {
                int src = Array.IndexOf(current, order[i]);
                int dim = src >= 0 ? _shape[src] : 1;
                sparseShape[i] = dim;
                if (shapeMatches && permuted._shape[i] != dim) shapeMatches = false;
            }
            var sparseAligned = shapeMatches ? permuted : engine.Reshape(permuted, sparseShape);
            sparseAligned._names = order;
            return sparseAligned;
        }

        // One strided view over the same storage (host and device): each listed dimension keeps its stride, each
        // inserted size-1 dimension takes stride 0. A permute followed by a reshape would materialize the
        // non-contiguous permutation, so writes through the result would not reach this tensor.
        var shape = new int[orderLen];
        var strides = new int[orderLen];
        for (int i = 0; i < orderLen; i++)
        {
            int source = Array.IndexOf(current, order[i]);
            shape[i] = source >= 0 ? _shape[source] : 1;
            strides[i] = source >= 0 ? _strides[source] : 0;
        }
        var result = CreateStorageView(shape, strides, _storageOffset);
        if (DifferentiableOps.IsRecording<T>())
        {
            var permutedShape = new int[rank];
            for (int i = 0; i < rank; i++) permutedShape[i] = _shape[perm[i]];
            DifferentiableOps.RecordUnary("AlignTo", result, this, AlignToBackward,
                new object[] { perm, permutedShape });
        }
        result._names = order;
        return result;
    }

    // The gradient of AlignTo: drop the inserted size-1 dimensions, then undo the permutation.
    private static void AlignToBackward(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output, object[] savedState,
        IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var perm = (int[])savedState[0];
        var permutedShape = (int[])savedState[1];
        var squeezed = engine.Reshape(gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous(), permutedShape);
        var inverse = new int[perm.Length];
        for (int i = 0; i < perm.Length; i++) inverse[perm[i]] = i;
        var back = engine.TensorPermute(squeezed, inverse);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], back.IsContiguous ? back : back.Contiguous(), engine);
    }

    /// <summary><see cref="AlignTo"/> the names of <paramref name="other"/> (torch <c>align_as</c>).</summary>
    public Tensor<T> AlignAs(Tensor<T> other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        var otherNames = other._names ?? (other.Rank == 0 ? Array.Empty<string?>() : null);
        if (otherNames is null)
            throw new InvalidOperationException("align_as needs every dimension of the other tensor named.");
        var order = new string[otherNames.Length];
        for (int i = 0; i < otherNames.Length; i++)
        {
            var n = otherNames[i];
            if (n is null)
                throw new InvalidOperationException("align_as needs every dimension of the other tensor named.");
            order[i] = n;
        }
        return AlignTo(order);
    }

    /// <summary>
    /// Aligns every tensor to the names of the one with the most dimensions (torch <c>align_tensors</c>); each
    /// tensor's names must appear among them.
    /// </summary>
    public static Tensor<T>[] AlignTensors(params Tensor<T>[] tensors)
    {
        if (tensors is null || tensors.Length == 0) throw new ArgumentException("align_tensors needs at least one tensor.", nameof(tensors));
        var widest = tensors[0];
        for (int i = 1; i < tensors.Length; i++)
            if (tensors[i].Rank > widest.Rank) widest = tensors[i];
        var widestNames = widest._names ?? (widest.Rank == 0 ? Array.Empty<string?>() : null);
        if (widestNames is null)
            throw new InvalidOperationException("align_tensors needs every dimension named.");
        var order = new string[widestNames.Length];
        for (int i = 0; i < widestNames.Length; i++)
        {
            var n = widestNames[i];
            if (n is null)
                throw new InvalidOperationException("align_tensors needs every dimension named.");
            order[i] = n;
        }
        var aligned = new Tensor<T>[tensors.Length];
        for (int i = 0; i < tensors.Length; i++)
            aligned[i] = tensors[i].AlignTo(order);
        return aligned;
    }

    // A tape-tracked view over the same storage, the result of every naming operation. Dense tensors -- contiguous or
    // not, host or device -- get a storage view (CreateStorageView carries a device buffer as a non-owning alias, so a
    // write through either side reaches the other); a sparse tensor has no strided storage to view and is copied.
    private Tensor<T> NamedAlias()
    {
        var alias = IsSparse
            ? (Tensor<T>)Clone()
            : CreateStorageView((int[])_shape.Clone(), (int[])_strides.Clone(), _storageOffset);
        if (DifferentiableOps.IsRecording<T>())
            DifferentiableOps.RecordUnary("Rename", alias, this, BackwardFunctions<T>.InPlaceAssignBackward);
        return alias;
    }

    private string?[]? ResolveRename(string?[]? names)
    {
        if (names is null || names.Length == 0 || names.Length == 1 && names[0] is null && Rank != 1) return null;
        return CheckNames(ExpandEllipsis(names, _names ?? new string?[Rank]));
    }

    private string?[] ResolveMapping(IReadOnlyDictionary<string, string> mapping)
    {
        if (mapping is null) throw new ArgumentNullException(nameof(mapping));
        var current = _names ?? new string?[Rank];
        foreach (var key in mapping.Keys)
            if (Array.IndexOf(current, key) < 0) throw new ArgumentException($"No dimension is named '{key}'.", nameof(mapping));
        var mapped = new string?[current.Length];
        for (int i = 0; i < current.Length; i++)
        {
            var n = current[i];
            mapped[i] = n is not null && mapping.TryGetValue(n, out var to) ? to : n;
        }
        return CheckNames(mapped);
    }

    // Expands "..." to the dimensions it stands for, keeping their current names.
    private string?[] ExpandEllipsis(string?[] names, string?[] current)
    {
        int at = Array.IndexOf(names, Ellipsis);
        if (at < 0)
        {
            if (names.Length != Rank) throw new ArgumentException($"{names.Length} names for a tensor of rank {Rank}.", nameof(names));
            return names;
        }
        if (Array.IndexOf(names, Ellipsis, at + 1) >= 0) throw new ArgumentException("At most one \"...\" per name list.", nameof(names));
        int covered = Rank - (names.Length - 1);
        if (covered < 0) throw new ArgumentException($"{names.Length - 1} names for a tensor of rank {Rank}.", nameof(names));
        var r = new string?[Rank];
        for (int i = 0; i < at; i++) r[i] = names[i];
        for (int i = 0; i < covered; i++) r[at + i] = current[at + i];
        for (int i = at + 1; i < names.Length; i++) r[covered + i - 1] = names[i];
        return r;
    }

    // Validates names and returns the tensor's own copy of them.
    private static string?[] CheckNames(string?[] names)
    {
        int len = names.Length;
        var copy = new string?[len];
        for (int i = 0; i < len; i++)
        {
            var n = names[i];
            if (n is not null)
            {
                if (n.Length == 0 || n == Ellipsis) throw new ArgumentException($"'{n}' is not a dimension name.");
                for (int j = 0; j < i; j++)
                    if (names[j] == n) throw new ArgumentException($"The name '{n}' is used for two dimensions.");
            }
            copy[i] = n;
        }
        return copy;
    }
}
