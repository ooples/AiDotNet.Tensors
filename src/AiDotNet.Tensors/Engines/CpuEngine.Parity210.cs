using System;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Reduction modes for <see cref="IEngine.TensorScatterReduce{T}"/>.
/// Mirrors the PyTorch string arg set of <c>torch.scatter_reduce</c>:
/// "sum", "prod", "mean", "amin", "amax".
/// </summary>
public enum ScatterReduceMode
{
    /// <summary>Sum values mapped to the same target slot.</summary>
    Sum,
    /// <summary>Multiply values mapped to the same target slot.</summary>
    Prod,
    /// <summary>Arithmetic mean over values mapped to the same target slot.</summary>
    Mean,
    /// <summary>Minimum over values mapped to the same target slot.</summary>
    AMin,
    /// <summary>Maximum over values mapped to the same target slot.</summary>
    AMax
}

/// <summary>
/// Parity-210 op additions — movement, cumulative, comparison, clamp,
/// special math, element-wise binary, indexing completeness. Kept in a
/// separate partial to avoid bloating CpuEngine.cs.
/// </summary>
public partial class CpuEngine
{
    // ==================================================================
    // Movement ops
    // ==================================================================

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorRoll<T>(Tensor<T> tensor, int[] shifts, int[] axes)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (shifts == null) throw new ArgumentNullException(nameof(shifts));
        if (axes == null) throw new ArgumentNullException(nameof(axes));
        if (shifts.Length != axes.Length)
            throw new ArgumentException("shifts and axes must have the same length");

        if (GraphMode.IsActive)
        {
            var scope = GraphMode.Current; scope?.BindEngineIfUnset(this);
            if (scope != null)
            {
                var ct = tensor;
                var cs = (int[])shifts.Clone();
                var ca = (int[])axes.Clone();
                return scope.RecordUnary(LazyNodeType.Custom, "TensorRoll", tensor, (int[])tensor._shape.Clone(),
                    (eng, output) => { var r = eng.TensorRoll(ct, cs, ca); AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output); },
                    BackwardFunctions<T>.RollBackward, new object[] { cs, ca });
            }
        }

        int rank = tensor.Rank;
        var shape = tensor._shape;

        // Per-axis effective shift, normalised into [0, dim).
        var effShift = new int[rank];
        foreach (var a in axes) if (a < 0 || a >= rank)
            throw new ArgumentOutOfRangeException(nameof(axes), $"axis {a} out of range [0, {rank})");
        for (int i = 0; i < axes.Length; i++)
        {
            int a = axes[i];
            int d = shape[a];
            if (d == 0) continue;
            int s = shifts[i] % d;
            if (s < 0) s += d;
            effShift[a] = (effShift[a] + s) % d;
        }

        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        using var srcLease = tensor.LeaseReadMemory();
        var src = ReadOnlyKernelArray.Of(srcLease.Memory);
        var result = AutoTensorCache.RentOrAllocate<T>(shape);
        using var dstLease = result.LeaseArray();
        var dst = dstLease.Array;
        var strides = ComputeRowMajorStrides(shape);

        // A rolled axis falls into two blocks: the part that moves up, and the part that comes back in at the start.
        void CopyBlocks(int axis, int from, int to, int[] extents)
        {
            while (axis < rank && effShift[axis] == 0) axis++;
            if (axis == rank)
            {
                StridedCopy.Copy(src, from, strides, dst, to, strides, extents);
                return;
            }

            int shift = effShift[axis], stay = shape[axis] - shift;
            var block = (int[])extents.Clone();
            block[axis] = stay;
            CopyBlocks(axis + 1, from, to + shift * strides[axis], block);
            block[axis] = shift;
            CopyBlocks(axis + 1, from + stay * strides[axis], to, block);
        }

        if (tensor.Length != 0) CopyBlocks(0, 0, 0, shape);

        DifferentiableOps.RecordUnary(
            "TensorRoll", result, tensor,
            BackwardFunctions<T>.RollBackward,
            savedState: new object[] { (int[])shifts.Clone(), (int[])axes.Clone() });
        return result;
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorFlip<T>(Tensor<T> tensor, int[] axes)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (axes == null) throw new ArgumentNullException(nameof(axes));

        if (GraphMode.IsActive)
        {
            var scope = GraphMode.Current; scope?.BindEngineIfUnset(this);
            if (scope != null)
            {
                var ct = tensor;
                var ca = (int[])axes.Clone();
                return scope.RecordUnary(LazyNodeType.Custom, "TensorFlip", tensor, (int[])tensor._shape.Clone(),
                    (eng, output) => { var r = eng.TensorFlip(ct, ca); AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output); },
                    BackwardFunctions<T>.FlipBackward, new object[] { ca });
            }
        }

        int rank = tensor.Rank;
        foreach (var a in axes) if (a < 0 || a >= rank)
            throw new ArgumentOutOfRangeException(nameof(axes), $"axis {a} out of range");
        var flipSet = new System.Collections.Generic.HashSet<int>(axes);

        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        var shape = tensor._shape;
        using var srcLease = tensor.LeaseReadMemory();
        var result = AutoTensorCache.RentOrAllocate<T>(shape);
        using var dstLease = result.LeaseArray();

        var strides = ComputeRowMajorStrides(shape);
        var backwards = (int[])strides.Clone();
        int last = 0;
        foreach (int a in flipSet)
        {
            backwards[a] = -strides[a];
            last += (shape[a] - 1) * strides[a];
        }

        StridedCopy.Copy(ReadOnlyKernelArray.Of(srcLease.Memory), 0, strides, dstLease.Array, last, backwards, shape);

        DifferentiableOps.RecordUnary(
            "TensorFlip", result, tensor,
            BackwardFunctions<T>.FlipBackward,
            savedState: new object[] { (int[])axes.Clone() });
        return result;
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorRepeatInterleave<T>(Tensor<T> tensor, int repeats, int dim)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (repeats < 1) throw new ArgumentOutOfRangeException(nameof(repeats), "repeats must be >= 1");
        int rank = tensor.Rank;
        if (dim < 0 || dim >= rank) throw new ArgumentOutOfRangeException(nameof(dim));

        if (GraphMode.IsActive)
        {
            var scope = GraphMode.Current; scope?.BindEngineIfUnset(this);
            if (scope != null)
            {
                var ct = tensor;
                var cr = repeats;
                var cd = dim;
                var graphShape = (int[])tensor._shape.Clone();
                graphShape[dim] = checked(tensor._shape[dim] * repeats);
                return scope.RecordUnary(LazyNodeType.TensorRepeatInterleave, "TensorRepeatInterleave", tensor, graphShape,
                    (eng, output) =>
                    {
                        if (eng.Unwrap().GetType() == typeof(CpuEngine) && ReferenceEquals(eng, eng.Unwrap())
                            && ct.IsContiguous && output.IsContiguous)
                        {
                            RepeatContiguousBlocks(ct, output, cr, cd);
                        }
                        else
                        {
                            var r = eng.TensorRepeatInterleave(ct, cr, cd);
                            DirectGpuTensorEngine.CopyResultInto(eng, r, output);
                        }
                    },
                    BackwardFunctions<T>.RepeatInterleaveBackward, new object[] { cr, cd });
            }
        }

        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        var inShape = tensor._shape;
        var outShape = (int[])inShape.Clone();
        outShape[dim] = checked(inShape[dim] * repeats);

        using var srcLease = tensor.LeaseReadMemory();
        var result = AutoTensorCache.RentOrAllocate<T>(outShape);
        using var dstLease = result.LeaseArray();

        // The repeats are an axis of their own, right behind the repeated one, along which the source stands still.
        int outerSize = 1; for (int k = 0; k < dim; k++) outerSize *= inShape[k];
        int innerSize = 1; for (int k = dim + 1; k < rank; k++) innerSize *= inShape[k];
        int axisLen = inShape[dim];
        StridedCopy.Copy(
            ReadOnlyKernelArray.Of(srcLease.Memory), 0, new[] { axisLen * innerSize, innerSize, 0, 1 },
            dstLease.Array, 0, new[] { axisLen * repeats * innerSize, repeats * innerSize, innerSize, 1 },
            new[] { outerSize, axisLen, repeats, innerSize });

        DifferentiableOps.RecordUnary(
            "TensorRepeatInterleave", result, tensor,
            BackwardFunctions<T>.RepeatInterleaveBackward,
            savedState: new object[] { repeats, dim });
        return result;
    }

    // A row-major slice along dim is a contiguous block of all its trailing axes.
    // Copy that block repeatedly, preserving the source bit pattern even for NaNs.
    [MethodImpl(Hot)]
    private static void RepeatContiguousBlocks<T>(Tensor<T> source, Tensor<T> output, int repeats, int dim)
    {
        if (source.Length == 0) return;
        using var srcLease = source.Lease();
        using var dstLease = output.LeaseWritable();
        var src = srcLease.Span;
        var dst = dstLease.Span;
        if (repeats == 1)
        {
            src.CopyTo(dst);
            return;
        }

        int width = 1;
        for (int i = dim + 1; i < source.Rank; i++) width = checked(width * source._shape[i]);
        int write = 0;
        if (width == 1)
        {
            for (int i = 0; i < src.Length; i++)
            {
                T value = src[i];
                for (int copy = 0; copy < repeats; copy++) dst[write++] = value;
            }
        }
        else
        {
            for (int i = 0; i < src.Length; i += width)
            {
                var slice = src.Slice(i, width);
                for (int copy = 0; copy < repeats; copy++, write += width)
                    slice.CopyTo(dst.Slice(write, width));
            }
        }
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorFliplr<T>(Tensor<T> tensor)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (tensor.Rank < 2) throw new ArgumentException("Fliplr requires a tensor with at least 2 dimensions");
        // Flip along the last axis ("left/right" in matrix-convention).
        return TensorFlip(tensor, new[] { tensor.Rank - 1 });
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorFlipud<T>(Tensor<T> tensor)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (tensor.Rank < 1) throw new ArgumentException("Flipud requires a tensor with at least 1 dimension");
        // Flip along the first axis ("up/down").
        return TensorFlip(tensor, new[] { 0 });
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorRot90<T>(Tensor<T> tensor, int k = 1, int[]? axes = null)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        axes ??= new[] { 0, 1 };
        if (axes.Length != 2) throw new ArgumentException("Rot90 requires exactly 2 axes");
        // torch.rot90 takes negative axes from the end; anything outside the rank has no plane to rotate.
        axes = new[] { axes[0] < 0 ? axes[0] + tensor.Rank : axes[0], axes[1] < 0 ? axes[1] + tensor.Rank : axes[1] };
        if (axes[0] < 0 || axes[0] >= tensor.Rank || axes[1] < 0 || axes[1] >= tensor.Rank)
            throw new ArgumentOutOfRangeException(nameof(axes), $"Rot90 axes must lie in a rank-{tensor.Rank} tensor.");
        if (axes[0] == axes[1]) throw new ArgumentException("Rot90 axes must be different");

        // k mod 4; if k<0, adjust to positive rotation count.
        int steps = ((k % 4) + 4) % 4;
        if (steps == 0) return (Tensor<T>)tensor.Clone();

        // Canonical rotation: k=1 ≡ transpose(axes) then flip(axes[0]);
        //                    k=2 ≡ flip(axes[0]) then flip(axes[1]);
        //                    k=3 ≡ flip(axes[0]) then transpose(axes).
        var result = tensor;
        int a0 = axes[0], a1 = axes[1];

        for (int s = 0; s < steps; s++)
        {
            // One 90° rotation = swap the two axes + flip the (new) axes[1].
            var perm = new int[result.Rank];
            for (int i = 0; i < result.Rank; i++) perm[i] = i;
            perm[a0] = a1;
            perm[a1] = a0;
            result = result.Transpose(perm);
            result = TensorFlip(result, new[] { a0 });
        }
        return result;
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorSwapAxes<T>(Tensor<T> tensor, int axis1, int axis2)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        int rank = tensor.Rank;
        if (axis1 < 0) axis1 += rank;
        if (axis2 < 0) axis2 += rank;
        if (axis1 < 0 || axis1 >= rank) throw new ArgumentOutOfRangeException(nameof(axis1));
        if (axis2 < 0 || axis2 >= rank) throw new ArgumentOutOfRangeException(nameof(axis2));
        var perm = new int[rank];
        for (int i = 0; i < rank; i++) perm[i] = i;
        perm[axis1] = axis2;
        perm[axis2] = axis1;
        return tensor.Transpose(perm);
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorMoveDim<T>(Tensor<T> tensor, int source, int destination)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        int rank = tensor.Rank;
        if (source < 0) source += rank;
        if (destination < 0) destination += rank;
        if (source < 0 || source >= rank) throw new ArgumentOutOfRangeException(nameof(source));
        if (destination < 0 || destination >= rank) throw new ArgumentOutOfRangeException(nameof(destination));

        // Build permutation that "pulls out" source and inserts at destination.
        var perm = new int[rank];
        int w = 0;
        for (int i = 0; i < rank; i++)
        {
            if (w == destination) { perm[w++] = source; }
            if (i != source)
            {
                if (w == destination) { perm[w++] = source; }
                perm[w++] = i;
            }
        }
        if (w < rank) perm[w++] = source;
        return tensor.Transpose(perm);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorAtLeast1D<T>(Tensor<T> tensor)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (GraphMode.IsInferenceTrace)
            return Reshape(tensor, tensor.Rank >= 1 ? tensor._shape : new[] { 1 });
        return tensor.Rank >= 1 ? tensor : tensor.Reshape(new[] { 1 });
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorAtLeast2D<T>(Tensor<T> tensor)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (tensor.Rank >= 2) return tensor;
        if (tensor.Rank == 0) return tensor.Reshape(new[] { 1, 1 });
        // Rank 1: make it a row vector [1, N].
        return tensor.Reshape(new[] { 1, tensor._shape[0] });
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorAtLeast3D<T>(Tensor<T> tensor)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (tensor.Rank >= 3) return tensor;
        if (tensor.Rank == 0) return tensor.Reshape(new[] { 1, 1, 1 });
        if (tensor.Rank == 1) return tensor.Reshape(new[] { 1, tensor._shape[0], 1 });
        // Rank 2: insert leading 1.
        return tensor.Reshape(new[] { 1, tensor._shape[0], tensor._shape[1] });
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorHStack<T>(Tensor<T>[] tensors)
    {
        if (tensors == null || tensors.Length == 0) throw new ArgumentNullException(nameof(tensors));
        // torch.hstack: concat along axis 0 for 1-D, axis 1 for higher ranks.
        int axis = tensors[0].Rank == 1 ? 0 : 1;
        return TensorConcatenate(tensors, axis);
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorVStack<T>(Tensor<T>[] tensors)
    {
        if (tensors == null || tensors.Length == 0) throw new ArgumentNullException(nameof(tensors));
        // torch.vstack: promote 1-D to 2-D rows and concat along axis 0.
        var promoted = new Tensor<T>[tensors.Length];
        for (int i = 0; i < tensors.Length; i++)
            promoted[i] = tensors[i].Rank == 1
                ? tensors[i].Reshape(new[] { 1, tensors[i]._shape[0] })
                : tensors[i];
        return TensorConcatenate(promoted, 0);
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorDStack<T>(Tensor<T>[] tensors)
    {
        if (tensors == null || tensors.Length == 0) throw new ArgumentNullException(nameof(tensors));
        // torch.dstack: concat along axis 2 after promoting each tensor to at-least-3D.
        var promoted = new Tensor<T>[tensors.Length];
        for (int i = 0; i < tensors.Length; i++)
            promoted[i] = TensorAtLeast3D(tensors[i]);
        return TensorConcatenate(promoted, 2);
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorColumnStack<T>(Tensor<T>[] tensors)
    {
        if (tensors == null || tensors.Length == 0) throw new ArgumentNullException(nameof(tensors));
        // torch.column_stack: 1-D tensors become columns of a 2-D matrix;
        // ≥2-D tensors concat along axis 1.
        var promoted = new Tensor<T>[tensors.Length];
        for (int i = 0; i < tensors.Length; i++)
            promoted[i] = tensors[i].Rank == 1
                ? tensors[i].Reshape(new[] { tensors[i]._shape[0], 1 })
                : tensors[i];
        return TensorConcatenate(promoted, 1);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorRowStack<T>(Tensor<T>[] tensors)
        => TensorVStack(tensors);  // torch.row_stack is an alias for vstack.

    /// <inheritdoc/>
    public virtual Tensor<T>[] TensorHSplit<T>(Tensor<T> tensor, int sections)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        int axis = tensor.Rank == 1 ? 0 : 1;
        return TensorSplit(tensor, sections, axis);
    }

    /// <inheritdoc/>
    public virtual Tensor<T>[] TensorVSplit<T>(Tensor<T> tensor, int sections)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (tensor.Rank < 2) throw new ArgumentException("VSplit requires rank >= 2");
        return TensorSplit(tensor, sections, 0);
    }

    /// <inheritdoc/>
    public virtual Tensor<T>[] TensorDSplit<T>(Tensor<T> tensor, int sections)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (tensor.Rank < 3) throw new ArgumentException("DSplit requires rank >= 3");
        return TensorSplit(tensor, sections, 2);
    }

    // TensorBroadcastTo moved to CpuEngine.cs (Tier-1/2/3 fast path landed
    // in #231 — identity → reshape-for-rank-pad → broadcast). The older
    // implementation that used to live here has been removed to avoid the
    // partial-class duplicate-definition error.

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorTake<T>(Tensor<T> tensor, Tensor<int> indices)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (indices == null) throw new ArgumentNullException(nameof(indices));
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        if (GraphMode.IsActive)
        {
            var scope = GraphMode.Current; scope?.BindEngineIfUnset(this);
            if (scope != null)
            {
                var refreshIndices = CaptureIndexProducers(indices, "TensorTake");
                var ct = tensor; var ci = indices;
                return scope.RecordUnary(LazyNodeType.Custom, "TensorTake", tensor, (int[])indices._shape.Clone(),
                    (eng, output) => { refreshIndices?.Invoke(eng); var r = eng.TensorTake(ct, ci); AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output); },
                    BackwardFunctions<T>.TakeBackward, new object[] { ci, (int[])ct._shape.Clone() });
            }
        }
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        using var srcLease = tensor.Lease();
        var src = srcLease.Span;
        using var idxLease = indices.Lease();
        var idx = idxLease.Span;
        var result = new Tensor<T>(indices._shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        int total = src.Length;
        for (int i = 0; i < idx.Length; i++)
        {
            int pos = idx[i];
            if (pos < 0 || pos >= total)
                throw new IndexOutOfRangeException(
                    $"indices[{i}]={pos} out of range for flattened tensor length {total}");
            dst[i] = src[pos];
        }

        DifferentiableOps.RecordUnary(
            "TensorTake", result, tensor,
            BackwardFunctions<T>.TakeBackward,
            savedState: new object[] { indices, tensor._shape });
        return result;
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorTakeAlongDim<T>(Tensor<T> tensor, Tensor<int> indices, int dim)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (indices == null) throw new ArgumentNullException(nameof(indices));
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        int rank = tensor.Rank;
        if (dim < 0) dim += rank;
        if (dim < 0 || dim >= rank) throw new ArgumentOutOfRangeException(nameof(dim));
        if (indices.Rank != rank)
            throw new ArgumentException("indices must have the same rank as tensor");

        if (GraphMode.IsActive)
        {
            var scope = GraphMode.Current; scope?.BindEngineIfUnset(this);
            if (scope != null)
            {
                var refreshIndices = CaptureIndexProducers(indices, "TensorTakeAlongDim");
                var ct = tensor; var ci = indices; var cd = dim;
                return scope.RecordUnary(LazyNodeType.Custom, "TensorTakeAlongDim", tensor, (int[])indices._shape.Clone(),
                    (eng, output) => { refreshIndices?.Invoke(eng); var r = eng.TensorTakeAlongDim(ct, ci, cd); AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output); },
                    BackwardFunctions<T>.TakeAlongDimBackward, new object[] { ci, cd });
            }
        }
        for (int k = 0; k < rank; k++)
        {
            if (k != dim && indices._shape[k] != tensor._shape[k])
                throw new ArgumentException(
                    $"indices.shape[{k}]={indices._shape[k]} must match tensor.shape[{k}]={tensor._shape[k]}");
        }

        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        using var srcLease = tensor.Lease();
        var src = srcLease.Span;
        using var idxLease = indices.Lease();
        var idx = idxLease.Span;
        var result = new Tensor<T>(indices._shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;

        int outerSize = 1; for (int k = 0; k < dim; k++) outerSize *= tensor._shape[k];
        int innerSize = 1; for (int k = dim + 1; k < rank; k++) innerSize *= tensor._shape[k];
        int srcAxis = tensor._shape[dim];
        int idxAxis = indices._shape[dim];

        for (int outer = 0; outer < outerSize; outer++)
            for (int i = 0; i < idxAxis; i++)
                for (int inner = 0; inner < innerSize; inner++)
                {
                    int idxPos = outer * idxAxis * innerSize + i * innerSize + inner;
                    int target = idx[idxPos];
                    if (target < 0 || target >= srcAxis)
                        throw new IndexOutOfRangeException(
                            $"indices out of range at linear {idxPos}");
                    int srcPos = outer * srcAxis * innerSize + target * innerSize + inner;
                    dst[idxPos] = src[srcPos];
                }
        DifferentiableOps.RecordUnary(
            "TensorTakeAlongDim", result, tensor,
            BackwardFunctions<T>.TakeAlongDimBackward,
            savedState: new object[] { indices, dim });
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorAddMM<T>(Tensor<T> input, Tensor<T> a, Tensor<T> b)
    {
        // Default alpha=beta=1; the compiler can't express that cleanly for
        // unconstrained generic T, so we route through the explicit overload.
        var ops = MathHelper.GetNumericOperations<T>();
        return TensorAddMM(input, a, b, ops.One, ops.One);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorAddMM<T>(
        Tensor<T> input, Tensor<T> a, Tensor<T> b, T alpha, T beta)
    {
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (a == null) throw new ArgumentNullException(nameof(a));
        if (b == null) throw new ArgumentNullException(nameof(b));
        if (a.Rank != 2 || b.Rank != 2)
            throw new ArgumentException("AddMM requires 2-D matrices");
        if (a._shape[1] != b._shape[0])
            throw new ArgumentException("Inner dims must match");
        int m = a._shape[0], n = b._shape[1];
        if (input._shape[0] != m || input._shape[1] != n)
            throw new ArgumentException(
                $"input shape must be [{m}, {n}]; got [{input._shape[0]}, {input._shape[1]}]");

        if (GraphMode.IsActive)
        {
            var scope = GraphMode.Current; scope?.BindEngineIfUnset(this);
            if (scope != null)
            {
                var ci = input; var ca = a; var cb = b; var al = alpha; var be = beta;
                var opsHelper = MathHelper.GetNumericOperations<T>();
                return scope.RecordVariadic(LazyNodeType.Custom, "TensorAddMM", new[] { input, a, b }, new[] { m, n },
                    (eng, output) => { var r = eng.TensorAddMM(ci, ca, cb, al, be); AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output); },
                    BackwardFunctions<T>.AddMMBackward, new object[] { opsHelper.ToDouble(al), opsHelper.ToDouble(be) });
            }
        }

        var ops = MathHelper.GetNumericOperations<T>();
        var matmul = TensorMatMul(a, b);
        var result = AutoTensorCache.RentOrAllocate<T>(new[] { m, n });
        using var mmSrcLease = matmul.Lease();
        var mmSrc = mmSrcLease.Span;
        var inSrc = (input.IsContiguous ? input : input.Contiguous()).AsSpan();
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        for (int i = 0; i < dst.Length; i++)
            dst[i] = ops.Add(ops.Multiply(alpha, mmSrc[i]), ops.Multiply(beta, inSrc[i]));
        // Stash alpha/beta as double so we're robust to T being a reference
        // type — AddMMBackward reconstructs them via ops.FromDouble.
        DifferentiableOps.RecordIfActive<T>(
            "TensorAddMM", result, new[] { input, a, b },
            BackwardFunctions<T>.AddMMBackward,
            savedState: new object[] { ops.ToDouble(alpha), ops.ToDouble(beta) });
        return result;
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorDot<T>(Tensor<T> a, Tensor<T> b, int[] axesA, int[] axesB)
    {
        if (TryRecordCompiledOp("TensorDot", new Tensor<T>?[] { a, b }, e => e.TensorDot(a, b, axesA, axesB), out var compiledNode))
            return compiledNode;
        if (a == null) throw new ArgumentNullException(nameof(a));
        if (b == null) throw new ArgumentNullException(nameof(b));
        if (axesA == null) throw new ArgumentNullException(nameof(axesA));
        if (axesB == null) throw new ArgumentNullException(nameof(axesB));
        if (GraphMode.IsInferenceTrace)
        {
            var capturedAxesA = (int[])axesA.Clone();
            var capturedAxesB = (int[])axesB.Clone();
            return CaptureInferenceKernel(
                new[] { a, b }, engine => engine.TensorDot(a, b, capturedAxesA, capturedAxesB));
        }
        if (axesA.Length != axesB.Length)
            throw new ArgumentException("axesA and axesB must have the same length");

        // Build einsum labels for the two operands. Use distinct chars for
        // each dim, but match labels between a and b on the contraction axes.
        int aRank = a.Rank;
        int bRank = b.Rank;
        if (axesA.Length > aRank || axesB.Length > bRank)
            throw new ArgumentException("axes exceed operand rank");

        var aLabels = new char[aRank];
        var bLabels = new char[bRank];

        // Normalise negative axes and check for duplicates.
        var contractedA = new int[axesA.Length];
        var contractedB = new int[axesB.Length];
        for (int i = 0; i < axesA.Length; i++)
        {
            int ax = axesA[i] < 0 ? axesA[i] + aRank : axesA[i];
            if (ax < 0 || ax >= aRank) throw new ArgumentOutOfRangeException(nameof(axesA));
            contractedA[i] = ax;
            int bx = axesB[i] < 0 ? axesB[i] + bRank : axesB[i];
            if (bx < 0 || bx >= bRank) throw new ArgumentOutOfRangeException(nameof(axesB));
            contractedB[i] = bx;
        }

        // Assign a contraction label (lowercase starting at 'a') for each
        // contracted dim; use uppercase starting at 'A' for free dims.
        char contractCursor = 'a';
        char freeCursor = 'A';
        var freeA = new System.Collections.Generic.List<char>();
        var freeB = new System.Collections.Generic.List<char>();

        // Map contracted a-axis to its label, same label goes to matching b-axis.
        var aIsContracted = new bool[aRank];
        var bIsContracted = new bool[bRank];
        for (int i = 0; i < contractedA.Length; i++)
        {
            char label = contractCursor++;
            aLabels[contractedA[i]] = label;
            bLabels[contractedB[i]] = label;
            aIsContracted[contractedA[i]] = true;
            bIsContracted[contractedB[i]] = true;
        }
        for (int i = 0; i < aRank; i++)
        {
            if (!aIsContracted[i])
            {
                char label = freeCursor++;
                aLabels[i] = label;
                freeA.Add(label);
            }
        }
        for (int i = 0; i < bRank; i++)
        {
            if (!bIsContracted[i])
            {
                char label = freeCursor++;
                bLabels[i] = label;
                freeB.Add(label);
            }
        }

        string aStr = new string(aLabels);
        string bStr = new string(bLabels);
        string outStr = new string(freeA.Concat(freeB).ToArray());
        string eq = $"{aStr},{bStr}->{outStr}";
        return TensorEinsum(eq, a, b);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorCosineSimilarity<T>(
        Tensor<T> x1, Tensor<T> x2, int dim = -1, double eps = 1e-8)
    {
        if (TryRecordCompiledOp("TensorCosineSimilarity", new Tensor<T>?[] { x1, x2 }, e => e.TensorCosineSimilarity(x1, x2, dim, eps), out var compiledNode))
            return compiledNode;
        if (x1 == null) throw new ArgumentNullException(nameof(x1));
        if (x2 == null) throw new ArgumentNullException(nameof(x2));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(
                new[] { x1, x2 }, engine => engine.TensorCosineSimilarity(x1, x2, dim, eps));
        if (!x1._shape.SequenceEqual(x2._shape))
            throw new ArgumentException("CosineSimilarity: shapes must match");

        int rank = x1.Rank;
        if (dim < 0) dim += rank;
        if (dim < 0 || dim >= rank) throw new ArgumentOutOfRangeException(nameof(dim));

        var ops = MathHelper.GetNumericOperations<T>();
        // #257: preserve the user-facing refs before .Contiguous() discards GradFn, so the
        // tape records against the tensors the caller actually holds.
        var x1Orig = x1;
        var x2Orig = x2;
        if (!x1.IsContiguous) x1 = x1.Contiguous();
        if (!x2.IsContiguous) x2 = x2.Contiguous();
        using var aLease = x1.Lease();
        var a = aLease.Span;
        using var bLease = x2.Lease();
        var b = bLease.Span;

        // Output shape drops dim.
        var outShape = new int[rank - 1];
        int w = 0;
        for (int i = 0; i < rank; i++) if (i != dim) outShape[w++] = x1._shape[i];
        var result = new Tensor<T>(outShape);
        // 0-rank result for e.g. 1-D input: treat specially — single scalar.
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;

        int outerSize = 1; for (int k = 0; k < dim; k++) outerSize *= x1._shape[k];
        int innerSize = 1; for (int k = dim + 1; k < rank; k++) innerSize *= x1._shape[k];
        int axisLen = x1._shape[dim];
        var epsV = ops.FromDouble(eps);

        int resCursor = 0;
        for (int outer = 0; outer < outerSize; outer++)
            for (int inner = 0; inner < innerSize; inner++)
            {
                T dot = ops.Zero;
                T na = ops.Zero;
                T nb = ops.Zero;
                for (int i = 0; i < axisLen; i++)
                {
                    int pos = outer * axisLen * innerSize + i * innerSize + inner;
                    T av = a[pos];
                    T bv = b[pos];
                    dot = ops.Add(dot, ops.Multiply(av, bv));
                    na = ops.Add(na, ops.Multiply(av, av));
                    nb = ops.Add(nb, ops.Multiply(bv, bv));
                }
                var denom = ops.Multiply(
                    MaxScalar(ops, ops.Sqrt(na), epsV),
                    MaxScalar(ops, ops.Sqrt(nb), epsV));
                dst[resCursor++] = ops.Divide(dot, denom);
            }

        // For 1-D inputs we produced a length-1 result; flatten to scalar.
        var final = rank == 1 ? result.Reshape(new int[0]) : result;

        // Tape registration. This op recorded NOTHING, so x1/x2 received no gradient despite
        // OpRegistry classifying TensorCosineSimilarity as differentiable. Note this uses
        // CosineSimilarityDimBackward, NOT CosineSimilarityBackward — the latter belongs to
        // TensorCosineSimilarityLoss, which is a whole-tensor SCALAR loss and would be wrong for
        // any input carrying more than one similarity slice. Recorded against `final` (the tensor
        // actually returned) so the tape's output identity matches what the caller receives.
        DifferentiableOps.RecordBinary(
            "TensorCosineSimilarity", final, x1Orig, x2Orig,
            BackwardFunctions<T>.CosineSimilarityDimBackward,
            savedState: new object[] { dim, eps });
        return final;
    }

    private static T MaxScalar<T>(Interfaces.INumericOperations<T> ops, T a, T b)
        => ops.GreaterThan(a, b) ? a : b;

    /// <inheritdoc/>
    public virtual Tensor<T> TensorPDist<T>(Tensor<T> input, double p = 2.0)
    {
        if (TryRecordCompiledOp("TensorPDist", new Tensor<T>?[] { input }, e => e.TensorPDist(input, p), out var compiledNode))
            return compiledNode;
        // Pairwise p-norm distance over the N rows of a 2-D [N, D] input.
        // Output shape: 1-D of length N·(N-1)/2, ordered (0,1),(0,2),...,
        // matching torch.pdist.
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(new[] { input }, engine => engine.TensorPDist(input, p));
        if (input.Rank != 2) throw new ArgumentException("PDist requires rank-2 input");
        ValidateNormOrder(p);
        int n = input._shape[0];
        int d = input._shape[1];
        if (n == 0) return new Tensor<T>(new[] { 0 });

        var ops = MathHelper.GetNumericOperations<T>();
        // #257: preserve the user-facing ref before .Contiguous() discards GradFn.
        var inputOrig = input;
        if (!input.IsContiguous) input = input.Contiguous();
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        int pairs = n * (n - 1) / 2;
        var result = new Tensor<T>(new[] { pairs });
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        int cursor = 0;
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++)
            {
                dst[cursor++] = PNorm(ops, src, i * d, j * d, d, p);
            }

        // Tape registration — this op recorded nothing, so the input received no gradient
        // despite OpRegistry classifying TensorPDist as differentiable.
        DifferentiableOps.RecordUnary(
            "TensorPDist", result, inputOrig,
            BackwardFunctions<T>.PDistBackward,
            savedState: new object[] { p });
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorCDist<T>(Tensor<T> x1, Tensor<T> x2, double p = 2.0)
    {
        // Cross pairwise p-norm: output[i, j] = ‖x1[i] − x2[j]‖_p.
        if (x1 == null) throw new ArgumentNullException(nameof(x1));
        if (x2 == null) throw new ArgumentNullException(nameof(x2));
        if (x1.Rank < 2 || x2.Rank < 2)
            throw new ArgumentException("CDist needs inputs of shape [..., P, M] and [..., R, M].");
        ValidateNormOrder(p);
        if (x1._shape[x1.Rank - 1] != x2._shape[x2.Rank - 1])
            throw new ArgumentException("CDist: feature dim must match");
        // torch.cdist: leading batch dims broadcast; the output is [batch..., P, R].
        var batchShape = CDistBatchLayout(x1._shape, x2._shape, out var base1, out var base2);
        int m = x1._shape[x1.Rank - 2], n = x2._shape[x2.Rank - 2], d = x1._shape[x1.Rank - 1];
        var outShape = new int[batchShape.Length + 2];
        Array.Copy(batchShape, outShape, batchShape.Length);
        outShape[batchShape.Length] = m;
        outShape[batchShape.Length + 1] = n;

        // The order is part of the serialized operation. Keep both input slots
        // even for CDist(x, x), and use the same derivative as the eager tape.
        if (GraphMode.Current is { } scope)
        {
            scope.BindEngineIfUnset(this);
            var left = x1;
            var right = x2;
            return scope.RecordBinary(LazyNodeType.Custom, nameof(TensorCDist), left, right, outShape,
                (engine, output) => DirectGpuTensorEngine.CopyResultInto(engine, engine.TensorCDist(left, right, p), output),
                BackwardFunctions<T>.CDistBackward, new object[] { p });
        }

        var ops = MathHelper.GetNumericOperations<T>();
        // #257: preserve the user-facing refs before .Contiguous() discards GradFn.
        var x1Orig = x1;
        var x2Orig = x2;
        if (!x1.IsContiguous) x1 = x1.Contiguous();
        if (!x2.IsContiguous) x2 = x2.Contiguous();
        using var aLease = x1.Lease();
        var a = aLease.Span;
        using var bLease = x2.Lease();
        var b = bLease.Span;
        var result = new Tensor<T>(outShape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        for (int bi = 0; bi < base1.Length; bi++)
        {
            int o1 = base1[bi] * m * d, o2 = base2[bi] * n * d, oo = bi * m * n;
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                    dst[oo + i * n + j] = PNormCross(ops, a, o1 + i * d, b, o2 + j * d, d, p);
        }

        // Tape registration — this op recorded nothing, so neither input received a gradient
        // despite OpRegistry classifying TensorCDist as differentiable.
        DifferentiableOps.RecordBinary(
            "TensorCDist", result, x1Orig, x2Orig,
            BackwardFunctions<T>.CDistBackward,
            savedState: new object[] { p });
        return result;
    }

    /// <summary>
    /// Batch layout of <c>cdist</c> on [b1..., P, M] and [b2..., R, M]: the broadcast batch shape, and for each
    /// output batch (row-major) the index of the matrix it reads in each input.
    /// </summary>
    internal static int[] CDistBatchLayout(int[] s1, int[] s2, out int[] base1, out int[] base2)
    {
        int r1 = s1.Length - 2, r2 = s2.Length - 2, r = Math.Max(r1, r2);
        var shape = new int[r];
        for (int k = 0; k < r; k++)
        {
            int k1 = k - (r - r1), k2 = k - (r - r2);
            int a = k1 >= 0 ? s1[k1] : 1, b = k2 >= 0 ? s2[k2] : 1;
            if (a != b && a != 1 && b != 1)
                throw new ArgumentException($"CDist: batch dim {k} is {a} vs {b}; they do not broadcast.");
            // A singleton broadcasts to the other size, 0 included: batches 0 and 1 give 0, not Math.Max's 1.
            shape[k] = a == 1 ? b : a;
        }
        int count = 1;
        foreach (var v in shape) count *= v;
        base1 = new int[count];
        base2 = new int[count];
        var idx = new int[r];
        for (int bi = 0; bi < count; bi++)
        {
            int rem = bi;
            for (int k = r - 1; k >= 0; k--) { idx[k] = rem % shape[k]; rem /= shape[k]; }
            int f1 = 0, f2 = 0;
            for (int k = 0; k < r; k++)
            {
                int k1 = k - (r - r1), k2 = k - (r - r2);
                if (k1 >= 0) f1 = f1 * s1[k1] + (s1[k1] == 1 ? 0 : idx[k]);
                if (k2 >= 0) f2 = f2 * s2[k2] + (s2[k2] == 1 ? 0 : idx[k]);
            }
            base1[bi] = f1;
            base2[bi] = f2;
        }
        return shape;
    }

    private static T PNorm<T>(Interfaces.INumericOperations<T> ops, System.ReadOnlySpan<T> s,
        int offA, int offB, int d, double p)
    {
        // ‖a − b‖_p with inputs pulled from the same span (pdist case).
        // Float-typed input → accumulate in FLOAT to match the GPU pdist kernel, mirroring
        // PNormCross (CDist). The library is float-throughout; keeping a double CPU accumulation
        // here diverged from the fp32 GPU kernel by ~1% at d≈129 — the recorded GPU/CPU parity
        // failure (TensorPDist on [129,129]: max_abs_err 1.37e-2 > tol 1e-2). Float-vs-float is
        // bit-consistent (same sequential op order as the kernel).
        var order = ClassifyNormOrder(p);
        if (typeof(T) == typeof(float))
        {
            float sumF = 0f;
            for (int k = 0; k < d; k++)
                sumF = AccumulateNormF(sumF, System.Math.Abs(ops.ToFloat(s[offA + k]) - ops.ToFloat(s[offB + k])), order, p);
            return ops.FromFloat(FinishNormF(sumF, order, p));
        }

        // Non-float T keeps the double path (higher precision; no GPU bit-equivalence committed).
        double acc = 0;
        for (int k = 0; k < d; k++)
        {
            double diff = PNormScalarToDouble(ops, s[offA + k]) - PNormScalarToDouble(ops, s[offB + k]);
            acc = AccumulateNorm(acc, System.Math.Abs(diff), order, p);
        }
        return ops.FromDouble(FinishNorm(acc, order, p));
    }

    private static T PNormCross<T>(Interfaces.INumericOperations<T> ops,
        System.ReadOnlySpan<T> a, int offA, System.ReadOnlySpan<T> b, int offB, int d, double p)
    {
        // Float-typed input → accumulate in float to match parity210_cdist on
        // the GPU (the library uses float across the board for performance;
        // upgrading the CPU to double accumulation would diverge from the GPU
        // by exactly the fp32 rounding noise of d squared-diff terms — ~1% at
        // d=129 — and force every consumer-GPU CDist call to either pay 32-64×
        // FP64 throughput penalty or accept the mismatch).
        var order = ClassifyNormOrder(p);
        if (typeof(T) == typeof(float))
        {
            // Accumulate in float (not double) to match the GPU's fp32 parity210_cdist.
            // The engine keeps T unconstrained on purpose, so MemoryMarshal.Cast<T,float> is
            // unavailable (it needs a value-type constraint, CS0453). Convert through the
            // INumericOperations seam (ops.ToFloat / ops.FromFloat) — the codebase's
            // constraint-free conversion mechanism — which for typeof(T)==float is the exact
            // float value with no precision loss.
            float sumF = 0f;
            for (int k = 0; k < d; k++)
                sumF = AccumulateNormF(sumF, System.Math.Abs(ops.ToFloat(a[offA + k]) - ops.ToFloat(b[offB + k])), order, p);
            return ops.FromFloat(FinishNormF(sumF, order, p));
        }

        // Non-float T (e.g. double, Half, BFloat16) keeps the double-precision path — the
        // library only commits to GPU/CPU bit-equivalence for the float fast
        // path, and non-float callers convert via INumericOperations<T>.
        double acc = 0;
        for (int k = 0; k < d; k++)
        {
            double diff = PNormScalarToDouble(ops, a[offA + k]) - PNormScalarToDouble(ops, b[offB + k]);
            acc = AccumulateNorm(acc, System.Math.Abs(diff), order, p);
        }
        return ops.FromDouble(FinishNorm(acc, order, p));
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static double PNormScalarToDouble<T>(Interfaces.INumericOperations<T> ops, T value)
    {
        if (typeof(T) == typeof(double))
            return System.Runtime.CompilerServices.Unsafe.As<T, double>(ref value);
        if (typeof(T) == typeof(Half))
            return (double)(float)System.Runtime.CompilerServices.Unsafe.As<T, Half>(ref value);
        if (typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.BFloat16))
            return (double)AiDotNet.Tensors.NumericOperations.BFloat16.ToFloat(
                System.Runtime.CompilerServices.Unsafe.As<T, AiDotNet.Tensors.NumericOperations.BFloat16>(ref value));
        return ops.ToDouble(value);
    }

    /// <summary>
    /// The kind of a torch p-norm order, decided once per distance. p = 0 counts differing coordinates and p = +inf
    /// keeps the largest difference; 1 and 2 have their own float arithmetic; any other p sums |diff|^p. The kind is
    /// chosen on the double p, so a positive p that rounds to float 0 or +inf is still the p-norm the backward
    /// differentiates.
    /// </summary>
    internal enum NormOrder { Count, Manhattan, Euclidean, Max, General }

    internal static NormOrder ClassifyNormOrder(double p) =>
        double.IsPositiveInfinity(p) ? NormOrder.Max
        : p == 0 ? NormOrder.Count
        : p == 1 ? NormOrder.Manhattan
        : p == 2 ? NormOrder.Euclidean
        : NormOrder.General;

    // A difference counts when it is not zero; NaN counts too (NaN != 0), as in torch. |diff| is never negative.
    private static bool Differs(double absDiff) => absDiff > 0 || double.IsNaN(absDiff);

    /// <summary>
    /// One coordinate of a double p-norm distance. A NaN difference propagates through the maximum. Orders 1 and 2
    /// take the general |diff|^p form here, as the double path always has.
    /// </summary>
    private static double AccumulateNorm(double acc, double absDiff, NormOrder order, double p) => order switch
    {
        NormOrder.Count => acc + (Differs(absDiff) ? 1 : 0),
        NormOrder.Max => absDiff > acc || double.IsNaN(absDiff) ? absDiff : acc,
        _ => acc + System.Math.Pow(absDiff, p),
    };

    private static double FinishNorm(double acc, NormOrder order, double p) =>
        order is NormOrder.Count or NormOrder.Max ? acc : System.Math.Pow(acc, 1.0 / p);

    /// <summary><see cref="AccumulateNorm"/> in float, the GPU kernels' arithmetic.</summary>
    private static float AccumulateNormF(float sum, float absDiff, NormOrder order, double p) => order switch
    {
        NormOrder.Manhattan => sum + absDiff,
        NormOrder.Euclidean => sum + absDiff * absDiff,
        NormOrder.Count => sum + (Differs(absDiff) ? 1f : 0f),
        NormOrder.Max => absDiff > sum || float.IsNaN(absDiff) ? absDiff : sum,
        _ => sum + (float)System.Math.Pow(absDiff, p),
    };

    private static float FinishNormF(float sum, NormOrder order, double p) => order switch
    {
        NormOrder.Euclidean => (float)System.Math.Sqrt(sum),
        NormOrder.General => (float)System.Math.Pow(sum, 1.0 / p),
        _ => sum,
    };

    /// <summary>torch.cdist / pdist take p in [0, +inf]; a negative or NaN p has no norm.</summary>
    internal static void ValidateNormOrder(double p)
    {
        if (double.IsNaN(p) || p < 0)
            throw new ArgumentOutOfRangeException(nameof(p), $"The p-norm order must be in [0, +inf]; got {p}.");
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorKron<T>(Tensor<T> a, Tensor<T> b)
    {
        if (TryRecordCompiledOp("TensorKron", new Tensor<T>?[] { a, b }, e => e.TensorKron(a, b), out var compiledNode))
            return compiledNode;
        // Kronecker product torch.kron — generalises to arbitrary rank.
        //
        //   output[i0*b0 + j0, i1*b1 + j1, ..., iN*bN + jN]
        //     = a[i0, i1, ..., iN] * b[j0, j1, ..., jN]
        //
        // Implementation: right-align shapes by padding the shorter-rank input
        // with leading ones, then iterate the cartesian product of (a index,
        // b index) pairs and write each into the flat output position derived
        // from i*b_dim + j along each axis.
        if (a == null) throw new ArgumentNullException(nameof(a));
        if (b == null) throw new ArgumentNullException(nameof(b));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(new[] { a, b }, engine => engine.TensorKron(a, b));

        int rankA = a.Rank;
        int rankB = b.Rank;
        int rank = System.Math.Max(rankA, rankB);

        // Pad the smaller-rank input with leading 1s.
        var aShape = new int[rank];
        var bShape = new int[rank];
        for (int k = 0; k < rank; k++)
        {
            aShape[k] = (k >= rank - rankA) ? a._shape[k - (rank - rankA)] : 1;
            bShape[k] = (k >= rank - rankB) ? b._shape[k - (rank - rankB)] : 1;
        }

        var outShape = new int[rank];
        // Counted in 64 bits and refused by name: the product of two operands' sizes overflows an int long before
        // either operand is large, and the raw OverflowException said nothing about which op or how big.
        long outElements = 1;
        for (int k = 0; k < rank; k++)
        {
            long axis = (long)aShape[k] * bShape[k];
            outElements = axis > int.MaxValue || outElements > int.MaxValue ? long.MaxValue : outElements * axis;
            if (outElements > int.MaxValue)
                throw new InvalidOperationException(
                    $"TensorKron of shapes [{string.Join(",", a._shape)}] and [{string.Join(",", b._shape)}] has more than "
                    + $"{int.MaxValue} elements; a tensor holds at most that many.");
            outShape[k] = (int)axis;
        }
        int outTotal = (int)outElements;

        var ops = MathHelper.GetNumericOperations<T>();
        if (!a.IsContiguous) a = a.Contiguous();
        if (!b.IsContiguous) b = b.Contiguous();

        var result = AutoTensorCache.RentOrAllocate<T>(outShape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        using var aSrcLease = a.Lease();
        var aSrc = aSrcLease.Span;
        using var bSrcLease = b.Lease();
        var bSrc = bSrcLease.Span;

        // Row-major strides for a (reshaped), b (reshaped), and output.
        var aStrides = new int[rank];
        var bStrides = new int[rank];
        var outStrides = new int[rank];
        aStrides[rank - 1] = 1; bStrides[rank - 1] = 1; outStrides[rank - 1] = 1;
        for (int k = rank - 2; k >= 0; k--)
        {
            aStrides[k] = aStrides[k + 1] * aShape[k + 1];
            bStrides[k] = bStrides[k + 1] * bShape[k + 1];
            outStrides[k] = outStrides[k + 1] * outShape[k + 1];
        }

        // Row by row: along the last axis every value of a scales one whole row of b.
        var idx = new int[rank];
        int aRow = aShape[rank - 1], bRow = bShape[rank - 1];
        for (int o = 0; o < outTotal; o += aRow * bRow)
        {
            // Decompose flat o into per-axis indices.
            int rem = o;
            for (int k = 0; k < rank; k++)
            {
                idx[k] = rem / outStrides[k];
                rem -= idx[k] * outStrides[k];
            }
            int aFlat = 0, bFlat = 0;
            for (int k = 0; k < rank; k++)
            {
                int i = idx[k] / bShape[k];   // a's index along axis k
                int j = idx[k] % bShape[k];   // b's index along axis k
                aFlat += i * aStrides[k];
                bFlat += j * bStrides[k];
            }
            for (int i = 0; i < aRow; i++)
                ScalarOps.Scale(ops, aSrc[aFlat + i], bSrc.Slice(bFlat, bRow), dst.Slice(o + i * bRow, bRow));
        }

        DifferentiableOps.RecordBinary(
            "TensorKron", result, a, b,
            BackwardFunctions<T>.KronBackward);
        return result;
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorInner<T>(Tensor<T> a, Tensor<T> b)
    {
        if (TryRecordCompiledOp("TensorInner", new Tensor<T>?[] { a, b }, e => e.TensorInner(a, b), out var compiledNode))
            return compiledNode;
        // Inner product over the last axis (torch.inner). Output shape is
        // a.shape[:-1] + b.shape[:-1]; contracts matching last-axis sizes.
        if (a == null) throw new ArgumentNullException(nameof(a));
        if (b == null) throw new ArgumentNullException(nameof(b));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(new[] { a, b }, engine => engine.TensorInner(a, b));
        if (a.Rank < 1 || b.Rank < 1)
            throw new ArgumentException("Inner requires tensors with at least one dimension.");
        if (a._shape[a.Rank - 1] != b._shape[b.Rank - 1])
            throw new ArgumentException(
                $"Inner: last-axis sizes must match ({a._shape[a.Rank - 1]} vs {b._shape[b.Rank - 1]})");

        int ra = a.Rank, rb = b.Rank;
        // Flatten free leading axes to [Ma, K] and [Mb, K] and contract via TensorMatMulTransposed (a2 @ b2^T),
        // matching DirectGpuTensorEngine.TensorInner so 2D+ contractions dispatch to BLAS GEMM rather than O(Ma*Mb*K)
        // scalar index validation in EinsumExecutor. Rank-1 x Rank-1 returns a rank-0 scalar via einsum below.
        if (!(ra == 1 && rb == 1) && !IsLowPrecisionFloat<T>() && a.Length > 0 && b.Length > 0)
        {
            int k = a._shape[ra - 1];
            int ma = a.Length / k;
            int mb = b.Length / k;
            var a2 = ra == 2 ? a : Reshape(a, new[] { ma, k });
            var b2 = rb == 2 ? b : Reshape(b, new[] { mb, k });
            var r2 = TensorMatMulTransposed(a2, b2);
            if (ra == 2 && rb == 2)
                return r2;

            var outShape = new int[(ra - 1) + (rb - 1)];
            for (int i = 0; i < ra - 1; i++) outShape[i] = a._shape[i];
            for (int i = 0; i < rb - 1; i++) outShape[ra - 1 + i] = b._shape[i];
            return Reshape(r2, outShape);
        }
        // Build einsum equation where a's last-dim label and b's last-dim
        // label are equal (contracted). Use two disjoint label alphabets for
        // a's and b's free dims.
        char cursor = 'a';
        var aLabels = new char[a.Rank];
        var bLabels = new char[b.Rank];
        var outLabels = new System.Text.StringBuilder();
        for (int i = 0; i < a.Rank - 1; i++)
        {
            aLabels[i] = cursor;
            outLabels.Append(cursor);
            cursor++;
        }
        char contract = cursor++;
        aLabels[a.Rank - 1] = contract;
        for (int i = 0; i < b.Rank - 1; i++)
        {
            bLabels[i] = cursor;
            outLabels.Append(cursor);
            cursor++;
        }
        bLabels[b.Rank - 1] = contract;

        string eq = $"{new string(aLabels)},{new string(bLabels)}->{outLabels}";
        return TensorEinsum(eq, a, b);
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorCartesianProd<T>(Tensor<T>[] tensors)
    {
        if (TryRecordCompiledOp("TensorCartesianProd", Combine(tensors), e => e.TensorCartesianProd(tensors), out var compiledNode))
            return compiledNode;
        if (tensors == null) throw new ArgumentNullException(nameof(tensors));
        if (tensors.Length == 0)
            throw new ArgumentException("CartesianProd requires at least one tensor");
        if (GraphMode.IsInferenceTrace)
        {
            var capturedTensors = (Tensor<T>[])tensors.Clone();
            return CaptureInferenceKernel(capturedTensors, engine => engine.TensorCartesianProd(capturedTensors));
        }
        foreach (var t in tensors)
        {
            if (t == null) throw new ArgumentNullException(nameof(tensors));
            if (t.Rank != 1) throw new ArgumentException("CartesianProd requires 1-D inputs");
        }

        int d = tensors.Length;
        long totalLong = 1;
        for (int k = 0; k < d; k++) totalLong *= tensors[k]._shape[0];
        if (totalLong > int.MaxValue)
            throw new OverflowException("CartesianProd output size overflows Int32");
        int total = (int)totalLong;

        var result = AutoTensorCache.RentOrAllocate<T>(new[] { total, d });
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;

        var sizes = new int[d];
        for (int k = 0; k < d; k++) sizes[k] = tensors[k]._shape[0];

        // Walk the multi-index row-major.
        var idx = new int[d];
        for (int row = 0; row < total; row++)
        {
            for (int k = 0; k < d; k++)
            {
                dst[row * d + k] = tensors[k][idx[k]];
            }
            // increment
            for (int k = d - 1; k >= 0; k--)
            {
                idx[k]++;
                if (idx[k] < sizes[k]) break;
                idx[k] = 0;
            }
        }

        // Tape registration — recorded nothing, so no input received a gradient despite
        // OpRegistry classifying TensorCartesianProd as differentiable.
        DifferentiableOps.RecordIfActive(
            "TensorCartesianProd", result, tensors,
            BackwardFunctions<T>.CartesianProdBackward);
        return result;
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T>[] TensorMeshgrid<T>(Tensor<T>[] tensors, string indexing = "ij")
    {
        if (tensors == null) throw new ArgumentNullException(nameof(tensors));
        if (tensors.Length == 0) return System.Array.Empty<Tensor<T>>();
        if (GraphMode.IsInferenceTrace)
        {
            var capturedTensors = (Tensor<T>[])tensors.Clone();
            return CaptureInferenceKernelOutputs(
                capturedTensors, engine => engine.TensorMeshgrid(capturedTensors, indexing));
        }
        foreach (var t in tensors)
        {
            if (t == null) throw new ArgumentNullException(nameof(tensors));
            if (t.Rank != 1) throw new ArgumentException("Meshgrid requires 1-D inputs");
        }
        if (indexing != "ij" && indexing != "xy")
            throw new ArgumentException("indexing must be 'ij' or 'xy'");

        int d = tensors.Length;
        // Output shape by indexing rule:
        //   ij: (len(t0), len(t1), ..., len(t{d-1}))
        //   xy: applies only when d >= 2 — first two axes are swapped vs ij.
        var outShape = new int[d];
        for (int i = 0; i < d; i++) outShape[i] = tensors[i]._shape[0];
        if (indexing == "xy" && d >= 2)
        {
            (outShape[0], outShape[1]) = (outShape[1], outShape[0]);
        }

        // WHEN THE TAPE IS RECORDING, BUILD THE GRIDS FROM DIFFERENTIABLE OPS. The element loop
        // below writes into a rented buffer directly, which produces correct VALUES and no gradient
        // whatsoever: the outputs are new tensors with nothing linking them to the inputs they were
        // copied from. Measured: TensorMeshgrid[3;4;xy] recorded ZERO differentiable leaves on CPU
        // against two on GPU, so a model that differentiated through a meshgrid got silent zeros
        // from the CPU engine and real gradients from the GPU one.
        //
        // torch.meshgrid is differentiable, and each output is just the input broadcast along its
        // own axis, so composing reshape + broadcast is both the correct gradient and the same
        // construction the GPU engine already uses for its tape-active path — which is why the two
        // engines now agree by construction rather than by coincidence.
        if (DifferentiableOps.IsTapeActiveForThread<T>() || GraphMode.IsActive)
        {
            var taped = new Tensor<T>[d];
            for (int k = 0; k < d; k++)
            {
                int axis = k;
                if (indexing == "xy" && d >= 2)
                {
                    if (k == 0) axis = 1;
                    else if (k == 1) axis = 0;
                }

                var rshape = new int[d];
                for (int i = 0; i < d; i++) rshape[i] = 1;
                rshape[axis] = tensors[k]._shape[0];
                taped[k] = TensorBroadcastTo(Reshape(tensors[k], rshape), outShape);
            }

            return taped;
        }

        var results = new Tensor<T>[d];
        var strides = ComputeRowMajorStrides(outShape);
        int total = 1; foreach (var s in outShape) total *= s;

        for (int k = 0; k < d; k++)
        {
            // Figure out which axis in the output corresponds to tensor k.
            int axisK = k;
            if (indexing == "xy" && d >= 2)
            {
                if (k == 0) axisK = 1;
                else if (k == 1) axisK = 0;
            }

            results[k] = AutoTensorCache.RentOrAllocate<T>(outShape);
            var dst = results[k].AsWritableSpan();
            var src = (tensors[k].IsContiguous ? tensors[k] : tensors[k].Contiguous()).AsSpan();

            // For each linear index in the output, pick the coordinate along
            // axisK and use src[that coord].
            for (int linear = 0; linear < total; linear++)
            {
                int coord = (linear / strides[axisK]) % outShape[axisK];
                dst[linear] = src[coord];
            }
        }
        return results;
    }

    /// <inheritdoc/>
    public virtual T TensorTrace<T>(Tensor<T> tensor)
    {
        BeginHostScalarRead(tensor);
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (tensor.Rank != 2) throw new ArgumentException("Trace requires a 2-D tensor");
        var ops = MathHelper.GetNumericOperations<T>();
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        using var srcLease = tensor.Lease();
        var src = srcLease.Span;
        int rows = tensor._shape[0];
        int cols = tensor._shape[1];
        int n = System.Math.Min(rows, cols);
        T acc = ops.Zero;
        for (int i = 0; i < n; i++) acc = ops.Add(acc, src[i * cols + i]);
        return acc;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorDiagEmbed<T>(Tensor<T> tensor, int offset = 0)
    {
        // Take a rank-R tensor whose last dim has length L, and embed it as
        // the diagonal of a square R+1-rank tensor whose last two dims are
        // (L + |offset|). Mirrors torch.diag_embed for offset=0.
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (tensor.Rank < 1) throw new ArgumentException("DiagEmbed requires rank >= 1");

        if (GraphMode.IsActive)
        {
            var scope = GraphMode.Current; scope?.BindEngineIfUnset(this);
            if (scope != null)
            {
                var ct = tensor; var co = offset;
                int r = tensor.Rank;
                int dl = tensor._shape[r - 1];
                int ms = dl + System.Math.Abs(co);
                var oShape = new int[r + 1];
                for (int i = 0; i < r - 1; i++) oShape[i] = tensor._shape[i];
                oShape[r - 1] = ms;
                oShape[r] = ms;
                return scope.RecordUnary(LazyNodeType.Custom, "TensorDiagEmbed", tensor, oShape,
                    (eng, output) => { var res = eng.TensorDiagEmbed(ct, co); AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, res, output); },
                    BackwardFunctions<T>.DiagEmbedBackward, new object[] { co });
            }
        }

        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        int rank = tensor.Rank;
        int diagLen = tensor._shape[rank - 1];
        int matSize = diagLen + System.Math.Abs(offset);

        var outShape = new int[rank + 1];
        for (int i = 0; i < rank - 1; i++) outShape[i] = tensor._shape[i];
        outShape[rank - 1] = matSize;
        outShape[rank] = matSize;

        var result = AutoTensorCache.RentOrAllocate<T>(outShape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        var ops = MathHelper.GetNumericOperations<T>();
        var zero = ops.Zero;
        for (int i = 0; i < dst.Length; i++) dst[i] = zero;

        using var srcLease = tensor.Lease();
        var src = srcLease.Span;
        int batchSize = 1; for (int k = 0; k < rank - 1; k++) batchSize *= tensor._shape[k];
        for (int b = 0; b < batchSize; b++)
            for (int i = 0; i < diagLen; i++)
            {
                int row = offset >= 0 ? i : i - offset;
                int col = offset >= 0 ? i + offset : i;
                int dstPos = b * matSize * matSize + row * matSize + col;
                int srcPos = b * diagLen + i;
                dst[dstPos] = src[srcPos];
            }
        DifferentiableOps.RecordUnary(
            "TensorDiagEmbed", result, tensor, BackwardFunctions<T>.DiagEmbedBackward,
            savedState: new object[] { offset });
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorCross<T>(Tensor<T> a, Tensor<T> b, int dim = -1)
    {
        if (a == null) throw new ArgumentNullException(nameof(a));
        if (b == null) throw new ArgumentNullException(nameof(b));
        if (!a._shape.SequenceEqual(b._shape))
            throw new ArgumentException("Cross: shapes must match");
        int rank = a.Rank;
        if (dim < 0) dim += rank;
        if (dim < 0 || dim >= rank) throw new ArgumentOutOfRangeException(nameof(dim));
        if (a._shape[dim] != 3)
            throw new ArgumentException($"Cross requires size 3 along dim {dim}; got {a._shape[dim]}");

        if (GraphMode.IsActive)
        {
            var scope = GraphMode.Current; scope?.BindEngineIfUnset(this);
            if (scope != null)
            {
                var ca = a; var cb = b; var cd = dim;
                return scope.RecordBinary(LazyNodeType.Custom, "TensorCross", a, b, (int[])a._shape.Clone(),
                    (eng, output) => { var r = eng.TensorCross(ca, cb, cd); AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output); },
                    BackwardFunctions<T>.CrossBackward, new object[] { cd });
            }
        }

        var ops = MathHelper.GetNumericOperations<T>();
        if (!a.IsContiguous) a = a.Contiguous();
        if (!b.IsContiguous) b = b.Contiguous();

        var result = AutoTensorCache.RentOrAllocate<T>(a._shape);
        using var avLease = a.Lease();
        var av = avLease.Span;
        using var bvLease = b.Lease();
        var bv = bvLease.Span;
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;

        int outerSize = 1; for (int k = 0; k < dim; k++) outerSize *= a._shape[k];
        int innerSize = 1; for (int k = dim + 1; k < rank; k++) innerSize *= a._shape[k];

        for (int outer = 0; outer < outerSize; outer++)
            for (int inner = 0; inner < innerSize; inner++)
            {
                int b0 = outer * 3 * innerSize + 0 * innerSize + inner;
                int b1 = outer * 3 * innerSize + 1 * innerSize + inner;
                int b2 = outer * 3 * innerSize + 2 * innerSize + inner;
                T ax = av[b0], ay = av[b1], az = av[b2];
                T bx = bv[b0], by = bv[b1], bz = bv[b2];
                // c = a × b = (ay·bz - az·by, az·bx - ax·bz, ax·by - ay·bx)
                dst[b0] = ops.Subtract(ops.Multiply(ay, bz), ops.Multiply(az, by));
                dst[b1] = ops.Subtract(ops.Multiply(az, bx), ops.Multiply(ax, bz));
                dst[b2] = ops.Subtract(ops.Multiply(ax, by), ops.Multiply(ay, bx));
            }
        DifferentiableOps.RecordBinary(
            "TensorCross", result, a, b, BackwardFunctions<T>.CrossBackward,
            savedState: new object[] { dim });
        return result;
    }

    /// <inheritdoc/>
    public virtual T TensorVecDot<T>(Tensor<T> a, Tensor<T> b)
    {
        BeginHostScalarRead(a);
        BeginHostScalarRead(b);
        if (a == null) throw new ArgumentNullException(nameof(a));
        if (b == null) throw new ArgumentNullException(nameof(b));
        if (a.Rank != 1 || b.Rank != 1) throw new ArgumentException("VecDot requires 1-D tensors");
        if (a.Length != b.Length) throw new ArgumentException("vectors must have the same length");
        var ops = MathHelper.GetNumericOperations<T>();
        if (!a.IsContiguous) a = a.Contiguous();
        if (!b.IsContiguous) b = b.Contiguous();
        if (IsLowPrecisionFloat<T>())
        {
            // Float32 products and sums, rounded once (a Half running sum stops growing at 2048).
            return LowPrecisionFromFloat<T>(LowPrecisionDot(ReadOnlyKernelArray.Of(a.ReadFlattened()), 0, ReadOnlyKernelArray.Of(b.ReadFlattened()), 0, a.Length));
        }
        using var avLease = a.Lease();
        var av = avLease.Span;
        using var bvLease = b.Lease();
        var bv = bvLease.Span;
        T acc = ops.Zero;
        for (int i = 0; i < av.Length; i++)
            acc = ops.Add(acc, ops.Multiply(av[i], bv[i]));
        return acc;
    }

    // ==================================================================
    // Cumulative ops
    // ==================================================================

    /// <inheritdoc/>
    public virtual Tensor<T> TensorCumProd<T>(Tensor<T> tensor, int axis)
    {
        if (GraphMode.IsActive)
        {
            var scope = GraphMode.Current; scope?.BindEngineIfUnset(this);
            if (scope != null)
            {
                var ct = tensor; var ca = axis;
                return scope.RecordUnary(LazyNodeType.Custom, "TensorCumProd", tensor, (int[])tensor._shape.Clone(),
                    (eng, output) => { var r = eng.TensorCumProd(ct, ca); AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output); },
                    BackwardFunctions<T>.CumProdBackward, new object[] { ca });
            }
        }
        return CumulativeAlongAxis(tensor, axis,
            CumulativeRule.Product,
            "TensorCumProd", BackwardFunctions<T>.CumProdBackward);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorCumMax<T>(Tensor<T> tensor, int axis)
    {
        if (GraphMode.IsActive)
        {
            var scope = GraphMode.Current; scope?.BindEngineIfUnset(this);
            if (scope != null)
            {
                var ct = tensor; var ca = axis;
                return scope.RecordUnary(LazyNodeType.Custom, "TensorCumMax", tensor, (int[])tensor._shape.Clone(),
                    (eng, output) => { var r = eng.TensorCumMax(ct, ca); AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output); },
                    BackwardFunctions<T>.CumMaxBackward, new object[] { ca });
            }
        }
        // Fp32 contiguous inner-most axis fast path: SIMD-assisted running max.
        if (typeof(T) == typeof(float))
        {
            int r = tensor.Rank;
            int ax = axis < 0 ? axis + r : axis;
            if (ax == r - 1 && tensor.IsContiguous)
            {
                var result = AutoTensorCache.RentOrAllocate<T>(tensor._shape);
                using var srcLease = tensor.LeaseReadMemory();
                var src = (float[])(object)ReadOnlyKernelArray.Of(srcLease.Memory);
                using var dstLease = result.LeaseArray();
                var dst = (float[])(object)dstLease.Array;
                int axisLen = tensor._shape[ax];
                int outer = tensor.Length / axisLen;
                for (int o = 0; o < outer; o++)
                {
                    Simd.ScanKernels.RunningMaxFloat(
                        new ReadOnlySpan<float>(src, o * axisLen, axisLen),
                        new Span<float>(dst, o * axisLen, axisLen));
                }
                DifferentiableOps.RecordUnary("TensorCumMax", result, tensor,
                    BackwardFunctions<T>.CumMaxBackward, new object[] { axis });
                return result;
            }
        }
        return CumulativeAlongAxis(tensor, axis,
            // The running value moves only to a strictly greater element (ScanKernels.RunningMaxFloat's rule): taking
            // the new element unless the running value was greater let a NaN in and handed +0 / -0 ties to the later one.
            CumulativeRule.Maximum,
            "TensorCumMax", BackwardFunctions<T>.CumMaxBackward);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorCumMin<T>(Tensor<T> tensor, int axis)
    {
        if (GraphMode.IsActive)
        {
            var scope = GraphMode.Current; scope?.BindEngineIfUnset(this);
            if (scope != null)
            {
                var ct = tensor; var ca = axis;
                return scope.RecordUnary(LazyNodeType.Custom, "TensorCumMin", tensor, (int[])tensor._shape.Clone(),
                    (eng, output) => { var r = eng.TensorCumMin(ct, ca); AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output); },
                    BackwardFunctions<T>.CumMinBackward, new object[] { ca });
            }
        }
        if (typeof(T) == typeof(float))
        {
            int r = tensor.Rank;
            int ax = axis < 0 ? axis + r : axis;
            if (ax == r - 1 && tensor.IsContiguous)
            {
                var result = AutoTensorCache.RentOrAllocate<T>(tensor._shape);
                using var srcLease = tensor.LeaseReadMemory();
                var src = (float[])(object)ReadOnlyKernelArray.Of(srcLease.Memory);
                using var dstLease = result.LeaseArray();
                var dst = (float[])(object)dstLease.Array;
                int axisLen = tensor._shape[ax];
                int outer = tensor.Length / axisLen;
                for (int o = 0; o < outer; o++)
                {
                    Simd.ScanKernels.RunningMinFloat(
                        new ReadOnlySpan<float>(src, o * axisLen, axisLen),
                        new Span<float>(dst, o * axisLen, axisLen));
                }
                DifferentiableOps.RecordUnary("TensorCumMin", result, tensor,
                    BackwardFunctions<T>.CumMinBackward, new object[] { axis });
                return result;
            }
        }
        return CumulativeAlongAxis(tensor, axis,
            // Only a strictly smaller element replaces the running value (ScanKernels.RunningMinFloat's rule).
            CumulativeRule.Minimum,
            "TensorCumMin", BackwardFunctions<T>.CumMinBackward);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorLogCumSumExp<T>(Tensor<T> tensor, int axis)
    {
        if (TryRecordCompiledOp("TensorLogCumSumExp", new Tensor<T>?[] { tensor }, e => e.TensorLogCumSumExp(tensor, axis), out var compiledNode))
            return compiledNode;
        // log-sum-exp cumulative scan: running m = max, running s = sum exp(x-m)
        // result[i] = m + log(s)
        // Numerically stable across wide dynamic ranges.
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(
                new[] { tensor }, engine => engine.TensorLogCumSumExp(tensor, axis));
        int rank = tensor.Rank;
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank) throw new ArgumentOutOfRangeException(nameof(axis));

        var ops = MathHelper.GetNumericOperations<T>();
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        using var srcLease = tensor.Lease();
        var src = srcLease.Span;
        var shape = tensor._shape;
        var result = AutoTensorCache.RentOrAllocate<T>(shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;

        var strides = ComputeRowMajorStrides(shape);
        int axisLen = shape[axis];
        int outerSize = 1; for (int k = 0; k < axis; k++) outerSize *= shape[k];
        int innerSize = 1; for (int k = axis + 1; k < rank; k++) innerSize *= shape[k];
        int axisStride = strides[axis];

        for (int outer = 0; outer < outerSize; outer++)
        {
            int basePos = outer * axisLen * innerSize;
            for (int inner = 0; inner < innerSize; inner++)
            {
                T runningMax = default!;
                T runningSum = ops.Zero;
                bool first = true;
                for (int i = 0; i < axisLen; i++)
                {
                    int pos = basePos + i * axisStride + inner;
                    T x = src[pos];
                    if (first)
                    {
                        runningMax = x;
                        runningSum = ops.One; // exp(x - x) = 1
                        first = false;
                    }
                    else if (ops.GreaterThan(x, runningMax))
                    {
                        // scale existing sum by exp(old_max - new_max)
                        var scale = ops.Exp(ops.Subtract(runningMax, x));
                        runningSum = ops.Add(ops.Multiply(runningSum, scale), ops.One);
                        runningMax = x;
                    }
                    else
                    {
                        runningSum = ops.Add(runningSum, ops.Exp(ops.Subtract(x, runningMax)));
                    }
                    dst[pos] = ops.Add(runningMax, ops.Log(runningSum));
                }
            }
        }

        DifferentiableOps.RecordUnary(
            "TensorLogCumSumExp", result, tensor,
            BackwardFunctions<T>.LogCumSumExpBackward,
            savedState: new object[] { axis });
        return result;
    }

    // ==================================================================
    // Comparison / predicate ops
    // ==================================================================

    /// <inheritdoc/>
    public virtual Tensor<Bit> TensorIsClose<T>(Tensor<T> a, Tensor<T> b, T rtol, T atol, bool equalNan = false)
    {
        if (a == null) throw new ArgumentNullException(nameof(a));
        if (b == null) throw new ArgumentNullException(nameof(b));
        if (!a._shape.SequenceEqual(b._shape))
            throw new ArgumentException($"IsClose requires matching shapes");

        var ops = MathHelper.GetNumericOperations<T>();
        if (!a.IsContiguous) a = a.Contiguous();
        if (!b.IsContiguous) b = b.Contiguous();
        using var avLease = a.Lease();
        var av = avLease.Span;
        using var bvLease = b.Lease();
        var bv = bvLease.Span;
        var result = new Bit[a.Length];
        for (int i = 0; i < a.Length; i++)
        {
            bool aNan = ops.IsNaN(av[i]);
            bool bNan = ops.IsNaN(bv[i]);
            if (aNan || bNan)
            {
                result[i] = (equalNan && aNan && bNan) ? Bit.True : Bit.False;
                continue;
            }
            var diff = ops.Abs(ops.Subtract(av[i], bv[i]));
            var tol = ops.Add(atol, ops.Multiply(rtol, ops.Abs(bv[i])));
            result[i] = ops.LessThanOrEquals(diff, tol) ? Bit.True : Bit.False;
        }
        return new Tensor<Bit>(result, a._shape);
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual bool TensorAllClose<T>(Tensor<T> a, Tensor<T> b, T rtol, T atol, bool equalNan = false)
    {
        BeginHostScalarRead(a);
        BeginHostScalarRead(b);
        var mask = TensorIsClose(a, b, rtol, atol, equalNan);
        using var spanLease = mask.Lease();
        var span = spanLease.Span;
        for (int i = 0; i < span.Length; i++)
            if (!(bool)span[i]) return false;
        return true;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorNanToNum<T>(
        Tensor<T> tensor, double? nan = null, double? posinf = null, double? neginf = null)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (GraphMode.IsActive)
        {
            var scope = GraphMode.Current; scope?.BindEngineIfUnset(this);
            if (scope != null)
            {
                var ct = tensor; var cn = nan; var cpi = posinf; var cni = neginf;
                return scope.RecordUnary(LazyNodeType.Custom, "TensorNanToNum", tensor, (int[])tensor._shape.Clone(),
                    (eng, output) => { var r = eng.TensorNanToNum(ct, cn, cpi, cni); AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output); },
                    BackwardFunctions<T>.NanToNumBackward);
            }
        }
        var ops = MathHelper.GetNumericOperations<T>();
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        using var srcLease = tensor.Lease();
        var src = srcLease.Span;
        var result = AutoTensorCache.RentOrAllocate<T>(tensor._shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;

        double defaultNan = nan ?? 0.0;
        // PyTorch defaults posinf / neginf to the max/min finite of the dtype
        // when not supplied. We use float.MaxValue / -float.MaxValue which is
        // finite both in fp32 and fp64 (and saturates cleanly for narrower
        // types via FromDouble).
        double defaultPosInf = posinf ?? (double)float.MaxValue;
        double defaultNegInf = neginf ?? -(double)float.MaxValue;

        for (int i = 0; i < src.Length; i++)
        {
            double d = System.Convert.ToDouble(src[i], System.Globalization.CultureInfo.InvariantCulture);
            if (double.IsNaN(d)) dst[i] = ops.FromDouble(defaultNan);
            else if (double.IsPositiveInfinity(d)) dst[i] = ops.FromDouble(defaultPosInf);
            else if (double.IsNegativeInfinity(d)) dst[i] = ops.FromDouble(defaultNegInf);
            else dst[i] = src[i];
        }
        DifferentiableOps.RecordUnary(
            "TensorNanToNum", result, tensor, BackwardFunctions<T>.NanToNumBackward);
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<Bit> TensorIsFinite<T>(Tensor<T> tensor)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        return ClassifyRealValues(tensor, infinityOnly: false);
    }

    /// <inheritdoc/>
    public virtual Tensor<Bit> TensorIsNan<T>(Tensor<T> tensor)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        var ops = MathHelper.GetNumericOperations<T>();
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        using var srcLease = tensor.Lease();
        var src = srcLease.Span;
        var result = new Bit[src.Length];
        for (int i = 0; i < src.Length; i++)
            result[i] = ops.IsNaN(src[i]) ? Bit.True : Bit.False;
        return new Tensor<Bit>(result, tensor._shape);
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<Bit> TensorIsInf<T>(Tensor<T> tensor)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        return ClassifyRealValues(tensor, infinityOnly: true);
    }

    private static Tensor<Bit> ClassifyRealValues<T>(Tensor<T> tensor, bool infinityOnly)
    {
        if (!SupportsRealValuePredicates<T>())
            throw new NotSupportedException($"Real-valued finiteness predicates are not supported for {typeof(T)}.");
        tensor.RealizeLazySource();
        if (tensor is SparseTensor<T> sparse) return ClassifySparseRealValues(sparse, infinityOnly);
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        var result = new Bit[tensor.Length];
        if (typeof(T) == typeof(float))
        {
            using var lease = ((Tensor<float>)(object)tensor).Lease();
            var values = lease.Span;
            for (int i = 0; i < values.Length; i++)
            {
                bool matches = infinityOnly ? float.IsInfinity(values[i])
                    : !float.IsNaN(values[i]) && !float.IsInfinity(values[i]);
                result[i] = matches ? Bit.True : Bit.False;
            }
        }
        else if (typeof(T) == typeof(double))
        {
            using var lease = ((Tensor<double>)(object)tensor).Lease();
            var values = lease.Span;
            for (int i = 0; i < values.Length; i++)
            {
                bool matches = infinityOnly ? double.IsInfinity(values[i])
                    : !double.IsNaN(values[i]) && !double.IsInfinity(values[i]);
                result[i] = matches ? Bit.True : Bit.False;
            }
        }
        else if (typeof(T) == typeof(Half))
        {
            using var lease = ((Tensor<Half>)(object)tensor).Lease();
            var values = lease.Span;
            for (int i = 0; i < values.Length; i++)
            {
                bool matches = infinityOnly ? Half.IsInfinity(values[i])
                    : !Half.IsNaN(values[i]) && !Half.IsInfinity(values[i]);
                result[i] = matches ? Bit.True : Bit.False;
            }
        }
        else if (typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.BFloat16))
        {
            using var lease = ((Tensor<AiDotNet.Tensors.NumericOperations.BFloat16>)(object)tensor).Lease();
            var values = lease.Span;
            for (int i = 0; i < values.Length; i++)
            {
                bool matches = infinityOnly ? AiDotNet.Tensors.NumericOperations.BFloat16.IsInfinity(values[i])
                    : AiDotNet.Tensors.NumericOperations.BFloat16.IsFinite(values[i]);
                result[i] = matches ? Bit.True : Bit.False;
            }
        }
        else if (typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.Float8E4M3))
        {
            using var lease = ((Tensor<AiDotNet.Tensors.NumericOperations.Float8E4M3>)(object)tensor).Lease();
            var values = lease.Span;
            // E4M3 has NaN encodings but no infinity encoding.
            for (int i = 0; i < values.Length; i++)
                result[i] = !infinityOnly && !values[i].IsNaN ? Bit.True : Bit.False;
        }
        else if (typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.Float8E5M2))
        {
            using var lease = ((Tensor<AiDotNet.Tensors.NumericOperations.Float8E5M2>)(object)tensor).Lease();
            var values = lease.Span;
            for (int i = 0; i < values.Length; i++)
            {
                bool matches = infinityOnly ? values[i].IsInfinity : !values[i].IsNaN && !values[i].IsInfinity;
                result[i] = matches ? Bit.True : Bit.False;
            }
        }
        else
        {
            // Supported non-floating element types cannot represent NaN or infinity.
            result.AsSpan().Fill(infinityOnly ? Bit.False : Bit.True);
        }
        return new Tensor<Bit>(result, tensor._shape);
    }

    private static bool SupportsRealValuePredicates<T>()
        => typeof(T) == typeof(float) || typeof(T) == typeof(double) || typeof(T) == typeof(Half)
            || typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.BFloat16)
            || typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.Float8E4M3)
            || typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.Float8E5M2)
            || typeof(T) == typeof(decimal) || typeof(T) == typeof(byte) || typeof(T) == typeof(sbyte)
            || typeof(T) == typeof(short) || typeof(T) == typeof(ushort) || typeof(T) == typeof(int)
            || typeof(T) == typeof(uint) || typeof(T) == typeof(long) || typeof(T) == typeof(ulong)
            || typeof(T) == typeof(Bit) || typeof(T) == typeof(bool);

    private static bool CanRepresentNonFiniteRealValues<T>()
        => typeof(T) == typeof(float) || typeof(T) == typeof(double) || typeof(T) == typeof(Half)
            || typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.BFloat16)
            || typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.Float8E4M3)
            || typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.Float8E5M2);

    private static Tensor<Bit> ClassifySparseRealValues<T>(SparseTensor<T> sparse, bool infinityOnly)
    {
        var result = new Bit[sparse.Length];
        // Implicit zeros are finite and never infinite.
        if (!infinityOnly) result.AsSpan().Fill(Bit.True);
        // Non-floating real types cannot represent NaN or infinity, and coalescing duplicate
        // decimal.MaxValue entries would overflow checked addition.
        if (!CanRepresentNonFiniteRealValues<T>())
            return new Tensor<Bit>(result, sparse._shape);
        var coalesced = sparse.Coalesce();
        if (coalesced.NonZeroCount > 0)
        {
            var stored = new Tensor<T>(new[] { coalesced.NonZeroCount }, coalesced.DataVector);
            var classified = ClassifyRealValues(stored, infinityOnly);
            using var lease = classified.Lease();
            var masks = lease.Span;
            for (int i = 0; i < masks.Length; i++)
                result[coalesced.RowIndices[i] * sparse.Columns + coalesced.ColumnIndices[i]] = masks[i];
        }
        return new Tensor<Bit>(result, sparse._shape);
    }


    /// <inheritdoc/>
    public virtual Tensor<T> TensorTriu<T>(Tensor<T> tensor, int diagonal = 0)
    {
        if (GraphMode.IsActive)
        {
            var scope = GraphMode.Current; scope?.BindEngineIfUnset(this);
            if (scope != null)
            {
                var ct = tensor; var cd = diagonal;
                return scope.RecordUnary(LazyNodeType.Custom, "TensorTriu", tensor, (int[])tensor._shape.Clone(),
                    (eng, output) => { var r = eng.TensorTriu(ct, cd); AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output); },
                    BackwardFunctions<T>.TriuBackward, new object[] { cd });
            }
        }
        var result = TriangularFill(tensor, diagonal, keepUpper: true);
        DifferentiableOps.RecordUnary(
            "TensorTriu", result, tensor, BackwardFunctions<T>.TriuBackward,
            savedState: new object[] { diagonal });
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorTril<T>(Tensor<T> tensor, int diagonal = 0)
    {
        if (GraphMode.IsActive)
        {
            var scope = GraphMode.Current; scope?.BindEngineIfUnset(this);
            if (scope != null)
            {
                var ct = tensor; var cd = diagonal;
                return scope.RecordUnary(LazyNodeType.Custom, "TensorTril", tensor, (int[])tensor._shape.Clone(),
                    (eng, output) => { var r = eng.TensorTril(ct, cd); AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output); },
                    BackwardFunctions<T>.TrilBackward, new object[] { cd });
            }
        }
        var result = TriangularFill(tensor, diagonal, keepUpper: false);
        DifferentiableOps.RecordUnary(
            "TensorTril", result, tensor, BackwardFunctions<T>.TrilBackward,
            savedState: new object[] { diagonal });
        return result;
    }

    private Tensor<T> TriangularFill<T>(Tensor<T> tensor, int diagonal, bool keepUpper)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (tensor.Rank < 2) throw new ArgumentException("Triu/Tril requires rank >= 2");

        var ops = MathHelper.GetNumericOperations<T>();
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();

        int rank = tensor.Rank;
        int rows = tensor._shape[rank - 2];
        int cols = tensor._shape[rank - 1];
        int batchSize = 1; for (int k = 0; k < rank - 2; k++) batchSize *= tensor._shape[k];

        var result = (Tensor<T>)tensor.Clone();
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        var zero = ops.Zero;

        for (int b = 0; b < batchSize; b++)
        {
            int baseIdx = b * rows * cols;
            for (int i = 0; i < rows; i++)
                for (int j = 0; j < cols; j++)
                {
                    // keep cell iff:
                    //   Triu: j - i >= diagonal
                    //   Tril: j - i <= diagonal
                    int offset = j - i;
                    bool keep = keepUpper ? offset >= diagonal : offset <= diagonal;
                    if (!keep) dst[baseIdx + i * cols + j] = zero;
                }
        }
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<int> TensorNonzero<T>(Tensor<T> tensor)
    {
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.DataDependentOutputShape);

        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        var ops = MathHelper.GetNumericOperations<T>();
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        using var srcLease = tensor.Lease();
        var src = srcLease.Span;
        int rank = tensor.Rank;
        var strides = ComputeRowMajorStrides(tensor._shape);

        // First pass: count.
        int n = 0;
        for (int i = 0; i < src.Length; i++) if (!ops.Equals(src[i], ops.Zero)) n++;

        // Second pass: coordinates.
        var result = new Tensor<int>(new[] { n, rank });
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        int row = 0;
        for (int i = 0; i < src.Length; i++)
        {
            if (!ops.Equals(src[i], ops.Zero))
            {
                int rem = i;
                for (int k = 0; k < rank; k++)
                {
                    dst[row * rank + k] = rem / strides[k];
                    rem %= strides[k];
                }
                row++;
            }
        }
        return result;
    }

    /// <inheritdoc/>
    public virtual int TensorCountNonzero<T>(Tensor<T> tensor)
    {
        BeginHostScalarRead(tensor);
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        var ops = MathHelper.GetNumericOperations<T>();
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        using var srcLease = tensor.Lease();
        var src = srcLease.Span;
        int n = 0;
        for (int i = 0; i < src.Length; i++) if (!ops.Equals(src[i], ops.Zero)) n++;
        return n;
    }

    /// <inheritdoc/>
    public virtual Tensor<Bit> TensorLogicalAnd(Tensor<Bit> a, Tensor<Bit> b)
        => BitBinary(a, b, (av, bv) => (bool)av && (bool)bv);

    /// <inheritdoc/>
    public virtual Tensor<Bit> TensorLogicalOr(Tensor<Bit> a, Tensor<Bit> b)
        => BitBinary(a, b, (av, bv) => (bool)av || (bool)bv);

    /// <inheritdoc/>
    public virtual Tensor<Bit> TensorLogicalXor(Tensor<Bit> a, Tensor<Bit> b)
        => BitBinary(a, b, (av, bv) => (bool)av ^ (bool)bv);

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<Bit> TensorLogicalNot(Tensor<Bit> a)
    {
        if (a == null) throw new ArgumentNullException(nameof(a));
        if (!a.IsContiguous) a = a.Contiguous();
        using var srcLease = a.Lease();
        var src = srcLease.Span;
        var dst = new Bit[src.Length];
        for (int i = 0; i < src.Length; i++) dst[i] = (bool)src[i] ? Bit.False : Bit.True;
        return new Tensor<Bit>(dst, a._shape);
    }

    [MethodImpl(Hot)]
    private static Tensor<Bit> BitBinary(
        Tensor<Bit> a, Tensor<Bit> b, Func<Bit, Bit, bool> f)
    {
        if (a == null) throw new ArgumentNullException(nameof(a));
        if (b == null) throw new ArgumentNullException(nameof(b));
        if (!a._shape.SequenceEqual(b._shape))
            throw new ArgumentException("logical op: shape mismatch");
        if (!a.IsContiguous) a = a.Contiguous();
        if (!b.IsContiguous) b = b.Contiguous();
        using var avLease = a.Lease();
        var av = avLease.Span;
        using var bvLease = b.Lease();
        var bv = bvLease.Span;
        var dst = new Bit[av.Length];
        for (int i = 0; i < av.Length; i++) dst[i] = f(av[i], bv[i]) ? Bit.True : Bit.False;
        return new Tensor<Bit>(dst, a._shape);
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<Bit> TensorIsIn<T>(Tensor<T> elements, Tensor<T> testElements, bool invert = false)
    {
        if (elements == null) throw new ArgumentNullException(nameof(elements));
        if (testElements == null) throw new ArgumentNullException(nameof(testElements));

        var set = new System.Collections.Generic.HashSet<T>(testElements.AsSpan().ToArray());
        if (!elements.IsContiguous) elements = elements.Contiguous();
        using var srcLease = elements.Lease();
        var src = srcLease.Span;
        var result = new Bit[elements.Length];
        for (int i = 0; i < src.Length; i++)
        {
            bool contained = set.Contains(src[i]);
            result[i] = (contained ^ invert) ? Bit.True : Bit.False;
        }
        return new Tensor<Bit>(result, elements._shape);
    }

    // ==================================================================
    // Clamp family
    // ==================================================================

    /// <inheritdoc/>
    public virtual Tensor<T> TensorClampMin<T>(Tensor<T> tensor, T min)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(new[] { tensor }, engine => engine.TensorClampMin(tensor, min));
        // Compiled TRAINING trace: record a node that recomputes from the CURRENT input on every Step. Without it
        // the eager result below became a trace-time constant: after the parameters moved, the compiled plan kept
        // clamping the input's old values (measured: a clamped attention normaliser froze, so the compiled
        // model's forward drifted from the real one and training stalled).
        if (GraphMode.IsActive && GraphMode.Current is { } scope)
        {
            var ct = tensor;
            var cb = min;
            return scope.RecordUnary(LazyNodeType.Custom, "TensorClampMin", tensor, (int[])tensor._shape.Clone(),
                (eng, output) => DirectGpuTensorEngine.CopyResultInto(eng, eng.TensorClampMin(ct, cb), output),
                BackwardFunctions<T>.ClampMinBackward, new[] { (object?)cb ?? throw new InvalidOperationException("Clamp bound must not be null") });
        }
        var ops = MathHelper.GetNumericOperations<T>();
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        using var srcLease = tensor.Lease();
        var src = srcLease.Span;
        var result = AutoTensorCache.RentOrAllocate<T>(tensor._shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        for (int i = 0; i < src.Length; i++)
            dst[i] = ScalarOps.Less(ops, src[i], min) ? min : src[i];

        // Box min as object; T can be any numeric here so a direct cast is
        // safe. The backward unboxes via savedState[0].
        var minBox = (object?)min ?? throw new InvalidOperationException(
            "Clamp min must not be null");
        DifferentiableOps.RecordUnary(
            "TensorClampMin", result, tensor,
            BackwardFunctions<T>.ClampMinBackward,
            savedState: new[] { minBox });
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorClampMax<T>(Tensor<T> tensor, T max)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(new[] { tensor }, engine => engine.TensorClampMax(tensor, max));
        // Compiled TRAINING trace: record a node that recomputes from the CURRENT input on every Step. Without it
        // the eager result below became a trace-time constant: after the parameters moved, the compiled plan kept
        // clamping the input's old values (measured: a clamped attention normaliser froze, so the compiled
        // model's forward drifted from the real one and training stalled).
        if (GraphMode.IsActive && GraphMode.Current is { } scope)
        {
            var ct = tensor;
            var cb = max;
            return scope.RecordUnary(LazyNodeType.Custom, "TensorClampMax", tensor, (int[])tensor._shape.Clone(),
                (eng, output) => DirectGpuTensorEngine.CopyResultInto(eng, eng.TensorClampMax(ct, cb), output),
                BackwardFunctions<T>.ClampMaxBackward, new[] { (object?)cb ?? throw new InvalidOperationException("Clamp bound must not be null") });
        }
        var ops = MathHelper.GetNumericOperations<T>();
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        using var srcLease = tensor.Lease();
        var src = srcLease.Span;
        var result = AutoTensorCache.RentOrAllocate<T>(tensor._shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        for (int i = 0; i < src.Length; i++)
            dst[i] = ScalarOps.Greater(ops, src[i], max) ? max : src[i];

        var maxBox = (object?)max ?? throw new InvalidOperationException(
            "Clamp max must not be null");
        DifferentiableOps.RecordUnary(
            "TensorClampMax", result, tensor,
            BackwardFunctions<T>.ClampMaxBackward,
            savedState: new[] { maxBox });
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorClampTensor<T>(Tensor<T> tensor, Tensor<T>? min, Tensor<T>? max)
    {
        if (TryRecordCompiledOp("TensorClampTensor", new Tensor<T>?[] { tensor, min, max }, e => e.TensorClampTensor(tensor, min, max), out var compiledNode))
            return compiledNode;
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (min is null && max is null)
            throw new ArgumentException("At least one of min / max must be supplied");
        if (GraphMode.IsInferenceTrace)
        {
            Tensor<T>[] inputs = min is null
                ? new[] { tensor, max! }
                : max is null ? new[] { tensor, min } : new[] { tensor, min, max };
            return CaptureInferenceKernel(
                inputs, engine => engine.TensorClampTensor(tensor, min, max));
        }

        var ops = MathHelper.GetNumericOperations<T>();
        // #257: preserve the user-facing ref before .Contiguous() discards GradFn. Recording the
        // reassigned local would tape an internal copy the caller never sees, so a non-contiguous
        // argument (a transpose or a slice) would receive no gradient at all.
        var clampTensorOrig = tensor;
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();

        // Broadcast min / max against the tensor shape using NumPy / PyTorch
        // rules: right-align, dims of 1 or missing broadcast freely.
        // ValidateAndComputeBroadcastStride returns null when the shape is
        // exactly compatible (no broadcasting needed) or a stride vector in
        // the tensor's row-major order when broadcasting is active.
        int[]? minStrides = ValidateAndComputeClampBroadcastStrides(tensor._shape, min?._shape);
        int[]? maxStrides = ValidateAndComputeClampBroadcastStrides(tensor._shape, max?._shape);

        using var srcLease = tensor.Lease();
        var src = srcLease.Span;
        var result = AutoTensorCache.RentOrAllocate<T>(tensor._shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        var minSpan = min is null ? default : (min.IsContiguous ? min : min.Contiguous()).AsSpan();
        var maxSpan = max is null ? default : (max.IsContiguous ? max : max.Contiguous()).AsSpan();

        int rank = tensor.Rank;
        var idx = new int[rank];
        bool broadcasts = minStrides is not null || maxStrides is not null;
        for (int i = 0; i < src.Length; i++)
        {
            var v = src[i];
            if (min is not null)
            {
                int mIdx = minStrides == null ? i : BroadcastLookup(idx, minStrides);
                if (ScalarOps.Less(ops, v, minSpan[mIdx])) v = minSpan[mIdx];
            }
            if (max is not null)
            {
                int xIdx = maxStrides == null ? i : BroadcastLookup(idx, maxStrides);
                if (ScalarOps.Greater(ops, v, maxSpan[xIdx])) v = maxSpan[xIdx];
            }
            dst[i] = v;
            if (!broadcasts) continue;
            // Advance row-major index.
            for (int k = rank - 1; k >= 0; k--)
            {
                idx[k]++;
                if (idx[k] < tensor._shape[k]) break;
                idx[k] = 0;
            }
        }

        // Tape registration. This op previously recorded NOTHING while its
        // TensorClampMin / TensorClampMax siblings above both record, so
        // TensorClampTensor silently produced no gradient for the tensor OR for
        // tensor-valued bounds despite being classified differentiable.
        //
        // Gradient routing follows PyTorch's clamp: the output equals exactly one
        // of {tensor, min, max} per element, so the incoming gradient goes wholly
        // to whichever operand supplied it. The backward re-derives that choice
        // with the SAME comparison order used above (min first, then max, so a max
        // bound below the min bound wins — matching this loop), which is why the
        // broadcast strides are saved rather than recomputed from shapes.
        var clampInputs = min is null
            ? (max is null ? new[] { clampTensorOrig } : new[] { clampTensorOrig, max })
            : (max is null ? new[] { clampTensorOrig, min } : new[] { clampTensorOrig, min, max });
        DifferentiableOps.RecordIfActive(
            "TensorClampTensor", result, clampInputs,
            BackwardFunctions<T>.ClampTensorBackward,
            savedState: new object[]
            {
                min is not null, max is not null,
                minStrides!, maxStrides!, tensor._shape,
            });
        return result;
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorSelectScatter<T>(
        Tensor<T> tensor, Tensor<T> source, int dim, int index)
    {
        if (TryRecordCompiledOp("TensorSelectScatter", new Tensor<T>?[] { tensor, source }, e => e.TensorSelectScatter(tensor, source, dim, index), out var compiledNode))
            return compiledNode;
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (source == null) throw new ArgumentNullException(nameof(source));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(
                new[] { tensor, source },
                engine => engine.TensorSelectScatter(tensor, source, dim, index));
        int rank = tensor.Rank;
        if (dim < 0) dim += rank;
        if (dim < 0 || dim >= rank) throw new ArgumentOutOfRangeException(nameof(dim));
        int axisSize = tensor._shape[dim];
        if (index < 0) index += axisSize;
        if (index < 0 || index >= axisSize) throw new ArgumentOutOfRangeException(nameof(index));

        // Source should have rank = tensor.rank - 1, matching tensor shape with
        // dim dropped.
        if (source.Rank != rank - 1)
            throw new ArgumentException($"source rank {source.Rank} must be tensor rank - 1 ({rank - 1})");
        int srcDim = 0;
        for (int k = 0; k < rank; k++)
        {
            if (k == dim) continue;
            if (source._shape[srcDim] != tensor._shape[k])
                throw new ArgumentException(
                    $"source.shape[{srcDim}]={source._shape[srcDim]} must match tensor.shape[{k}]={tensor._shape[k]}");
            srcDim++;
        }

        // #257: preserve the user-facing refs before .Contiguous() discards GradFn.
        var selTensorOrig = tensor;
        var selSourceOrig = source;
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        if (!source.IsContiguous) source = source.Contiguous();

        var result = (Tensor<T>)tensor.Clone();
        using var dstLease = result.LeaseArray();
        using var srcLease = source.LeaseReadMemory();

        int outerSize = 1; for (int k = 0; k < dim; k++) outerSize *= tensor._shape[k];
        int innerSize = 1; for (int k = dim + 1; k < rank; k++) innerSize *= tensor._shape[k];
        StridedCopy.Copy(ReadOnlyKernelArray.Of(srcLease.Memory), 0, new[] { innerSize, 1 },
            dstLease.Array, index * innerSize, new[] { axisSize * innerSize, 1 }, new[] { outerSize, innerSize });

        // Tape registration — recorded nothing, so neither the destination nor the scattered
        // source received a gradient. Surfaced once the sweep could construct valid arguments.
        DifferentiableOps.RecordBinary(
            "TensorSelectScatter", result, selTensorOrig, selSourceOrig,
            BackwardFunctions<T>.SelectScatterBackward,
            savedState: new object[] { dim, index });
        return result;
    }

    /// <inheritdoc/>
    public virtual (T Min, T Max) TensorAminmax<T>(Tensor<T> tensor)
    {
        BeginHostScalarRead(tensor);
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (tensor.Length == 0) throw new ArgumentException("Aminmax requires a non-empty tensor");
        var ops = MathHelper.GetNumericOperations<T>();
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        using var srcLease = tensor.Lease();
        var src = srcLease.Span;
        T min = src[0], max = src[0];
        for (int i = 1; i < src.Length; i++)
        {
            if (ops.LessThan(src[i], min)) min = src[i];
            if (ops.GreaterThan(src[i], max)) max = src[i];
        }
        return (min, max);
    }

    // ==================================================================
    // Indexing family
    // ==================================================================

    /// <inheritdoc/>
    public virtual Tensor<T> TensorIndexAdd<T>(
        Tensor<T> tensor, int axis, Tensor<int> indices, Tensor<T> source)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (indices == null) throw new ArgumentNullException(nameof(indices));
        if (source == null) throw new ArgumentNullException(nameof(source));
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        int rank = tensor.Rank;
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank) throw new ArgumentOutOfRangeException(nameof(axis));
        if (indices.Rank != 1) throw new ArgumentException("indices must be 1-D");
        if (source._shape[axis] != indices._shape[0])
            throw new ArgumentException(
                $"source.shape[{axis}]={source._shape[axis]} must match indices.length={indices._shape[0]}");
        for (int k = 0; k < rank; k++)
        {
            if (k != axis && source._shape[k] != tensor._shape[k])
                throw new ArgumentException(
                    $"source.shape[{k}]={source._shape[k]} must match tensor.shape[{k}]={tensor._shape[k]}");
        }

        if (GraphMode.IsActive)
        {
            var scope = GraphMode.Current; scope?.BindEngineIfUnset(this);
            if (scope != null)
            {
                var refreshIndices = CaptureIndexProducers(indices, "TensorIndexAdd");
                var ct = tensor; var ca = axis; var ci = indices; var cs = source;
                return scope.RecordBinary(LazyNodeType.Custom, "TensorIndexAdd", tensor, source, (int[])tensor._shape.Clone(),
                    (eng, output) => { refreshIndices?.Invoke(eng); var r = eng.TensorIndexAdd(ct, ca, ci, cs); AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output); },
                    BackwardFunctions<T>.IndexAddBackward, new object[] { ca, ci });
            }
        }

        var ops = MathHelper.GetNumericOperations<T>();
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        if (!source.IsContiguous) source = source.Contiguous();

        var result = (Tensor<T>)tensor.Clone();
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        using var srcDataLease = source.Lease();
        var srcData = srcDataLease.Span;
        using var idxDataLease = indices.Lease();
        var idxData = idxDataLease.Span;

        int outerSize = 1; for (int k = 0; k < axis; k++) outerSize *= tensor._shape[k];
        int innerSize = 1; for (int k = axis + 1; k < rank; k++) innerSize *= tensor._shape[k];
        int dstAxis = tensor._shape[axis];
        int srcAxis = source._shape[axis];
        int dstAxisStride = innerSize;
        int srcAxisStride = innerSize;

        if (IsLowPrecisionFloat<T>())
        {
            // Duplicate indices sum in float and round to T once: a Half slot that has reached 2048 no longer grows by 1.
            IndexAddLowPrecision(dst, srcData, idxData, outerSize, innerSize, dstAxis, srcAxis);
        }
        else
        {
            for (int outer = 0; outer < outerSize; outer++)
            {
                int dstOuter = outer * dstAxis * dstAxisStride;
                int srcOuter = outer * srcAxis * srcAxisStride;
                for (int i = 0; i < idxData.Length; i++)
                {
                    int target = idxData[i];
                    if (target < 0 || target >= dstAxis)
                        throw new IndexOutOfRangeException(
                            $"indices[{i}]={target} out of range for axis size {dstAxis}");
                    for (int inner = 0; inner < innerSize; inner++)
                    {
                        int dstPos = dstOuter + target * dstAxisStride + inner;
                        int srcPos = srcOuter + i * srcAxisStride + inner;
                        dst[dstPos] = ops.Add(dst[dstPos], srcData[srcPos]);
                    }
                }
            }
        }
        DifferentiableOps.RecordBinary(
            "TensorIndexAdd", result, tensor, source,
            BackwardFunctions<T>.IndexAddBackward,
            savedState: new object[] { axis, indices });
        return result;
    }

    [ScalarKernel("Widens each low-precision element to float once, sums duplicates there, and narrows each slot once.")]
    private static void IndexAddLowPrecision<T>(Span<T> dst, ReadOnlySpan<T> src, ReadOnlySpan<int> indices,
        int outerSize, int innerSize, int dstAxis, int srcAxis)
    {
        // Only slots an index reaches are widened and narrowed again: a round trip would rewrite an untouched slot's
        // bits (a BFloat16 signaling NaN comes back quiet), where the plain loop leaves it as it was.
        var wide = new float[dst.Length];
        var touched = new bool[dst.Length];
        for (int outer = 0; outer < outerSize; outer++)
        {
            int dstOuter = outer * dstAxis * innerSize;
            int srcOuter = outer * srcAxis * innerSize;
            for (int i = 0; i < indices.Length; i++)
            {
                int target = indices[i];
                if (target < 0 || target >= dstAxis)
                    throw new IndexOutOfRangeException($"indices[{i}]={target} out of range for axis size {dstAxis}");
                for (int inner = 0; inner < innerSize; inner++)
                {
                    int slot = dstOuter + target * innerSize + inner;
                    if (!touched[slot])
                    {
                        touched[slot] = true;
                        wide[slot] = LowPrecisionToFloat(dst[slot]);
                    }
                    wide[slot] += LowPrecisionToFloat(src[srcOuter + i * innerSize + inner]);
                }
            }
        }
        for (int i = 0; i < wide.Length; i++)
            if (touched[i]) dst[i] = LowPrecisionFromFloat<T>(wide[i]);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorIndexPut<T>(
        Tensor<T> tensor, Tensor<int>[] indices, Tensor<T> source, bool accumulate = false)
    {
        if (TryRecordCompiledOp("TensorIndexPut", new Tensor<T>?[] { tensor, source }, e => e.TensorIndexPut(tensor, indices, source, accumulate), out var compiledNode))
            return compiledNode;
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);

        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (indices == null) throw new ArgumentNullException(nameof(indices));
        if (source == null) throw new ArgumentNullException(nameof(source));
        int rank = tensor.Rank;
        if (indices.Length != rank)
            throw new ArgumentException(
                $"IndexPut expects one index tensor per axis ({rank}); got {indices.Length}");

        // Every index tensor must be 1-D and the same length. Source length
        // must match the index length.
        int n = indices[0]?.Length ?? 0;
        for (int k = 0; k < rank; k++)
        {
            if (indices[k] == null) throw new ArgumentNullException(nameof(indices));
            if (indices[k].Rank != 1)
                throw new ArgumentException($"indices[{k}] must be 1-D");
            if (indices[k].Length != n)
                throw new ArgumentException($"indices[{k}].Length={indices[k].Length} must match indices[0].Length={n}");
        }
        if (source.Length != n)
            throw new ArgumentException($"source length {source.Length} must match index length {n}");

        var ops = MathHelper.GetNumericOperations<T>();
        // #257: preserve the user-facing refs before .Contiguous() discards GradFn.
        var putIndexTensorOrig = tensor;
        var putIndexSourceOrig = source;
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        if (!source.IsContiguous) source = source.Contiguous();

        var result = (Tensor<T>)tensor.Clone();
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        using var srcDataLease = source.Lease();
        var srcData = srcDataLease.Span;

        // Contiguous row-major strides over tensor.Shape.
        var strides = ComputeRowMajorStrides(tensor._shape);
        var resolvedPositions = new int[n];
        for (int i = 0; i < n; i++)
        {
            int pos = 0;
            for (int k = 0; k < rank; k++)
            {
                int idx = indices[k][i];
                if (idx < 0 || idx >= tensor._shape[k])
                    throw new IndexOutOfRangeException(
                        $"indices[{k}][{i}]={idx} out of range for axis size {tensor._shape[k]}");
                pos += idx * strides[k];
            }
            resolvedPositions[i] = pos;
            dst[pos] = accumulate ? ops.Add(dst[pos], srcData[i]) : srcData[i];
        }

        // Tape registration — this op recorded nothing, so neither the destination nor the scattered
        // source received a gradient. The RESOLVED flat positions are saved so the backward need not
        // re-derive strides, and the accumulate flag selects between add (destination keeps its full
        // gradient) and overwrite (written positions lose it, last write wins).
        DifferentiableOps.RecordBinary(
            "TensorIndexPut", result, putIndexTensorOrig, putIndexSourceOrig,
            BackwardFunctions<T>.IndexPutBackward,
            savedState: new object[] { resolvedPositions, accumulate });
        return result;
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorIndexCopy<T>(
        Tensor<T> tensor, int axis, Tensor<int> indices, Tensor<T> source)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (indices == null) throw new ArgumentNullException(nameof(indices));
        if (source == null) throw new ArgumentNullException(nameof(source));
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        int rank = tensor.Rank;
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank) throw new ArgumentOutOfRangeException(nameof(axis));
        if (indices.Rank != 1) throw new ArgumentException("indices must be 1-D");
        if (source._shape[axis] != indices._shape[0])
            throw new ArgumentException(
                $"source.shape[{axis}]={source._shape[axis]} must match indices.length={indices._shape[0]}");
        for (int k = 0; k < rank; k++)
        {
            if (k != axis && source._shape[k] != tensor._shape[k])
                throw new ArgumentException(
                    $"source.shape[{k}]={source._shape[k]} must match tensor.shape[{k}]={tensor._shape[k]}");
        }

        if (GraphMode.IsActive)
        {
            var scope = GraphMode.Current; scope?.BindEngineIfUnset(this);
            if (scope != null)
            {
                var refreshIndices = CaptureIndexProducers(indices, "TensorIndexCopy");
                var ct = tensor; var ca = axis; var ci = indices; var cs = source;
                return scope.RecordBinary(LazyNodeType.Custom, "TensorIndexCopy", tensor, source, (int[])tensor._shape.Clone(),
                    (eng, output) => { refreshIndices?.Invoke(eng); var r = eng.TensorIndexCopy(ct, ca, ci, cs); AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output); },
                    BackwardFunctions<T>.IndexCopyBackward, new object[] { ca, ci });
            }
        }

        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        if (!source.IsContiguous) source = source.Contiguous();

        var result = (Tensor<T>)tensor.Clone();
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        using var srcDataLease = source.Lease();
        var srcData = srcDataLease.Span;
        using var idxDataLease = indices.Lease();
        var idxData = idxDataLease.Span;

        int outerSize = 1; for (int k = 0; k < axis; k++) outerSize *= tensor._shape[k];
        int innerSize = 1; for (int k = axis + 1; k < rank; k++) innerSize *= tensor._shape[k];
        int dstAxis = tensor._shape[axis];
        int srcAxis = source._shape[axis];

        for (int outer = 0; outer < outerSize; outer++)
        {
            int dstOuter = outer * dstAxis * innerSize;
            int srcOuter = outer * srcAxis * innerSize;
            for (int i = 0; i < idxData.Length; i++)
            {
                int target = idxData[i];
                if (target < 0 || target >= dstAxis)
                    throw new IndexOutOfRangeException(
                        $"indices[{i}]={target} out of range for axis size {dstAxis}");
                for (int inner = 0; inner < innerSize; inner++)
                {
                    int dstPos = dstOuter + target * innerSize + inner;
                    int srcPos = srcOuter + i * innerSize + inner;
                    dst[dstPos] = srcData[srcPos];
                }
            }
        }
        DifferentiableOps.RecordBinary(
            "TensorIndexCopy", result, tensor, source,
            BackwardFunctions<T>.IndexCopyBackward,
            savedState: new object[] { axis, indices });
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorExpandAs<T>(Tensor<T> tensor, Tensor<T> other)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (other == null) throw new ArgumentNullException(nameof(other));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(
                new[] { tensor, other }, engine => engine.TensorExpandAs(tensor, other));
        return TensorBroadcastTo(tensor, other._shape);
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T>[] TensorBroadcastTensors<T>(Tensor<T>[] tensors)
    {
        if (tensors == null) throw new ArgumentNullException(nameof(tensors));
        if (tensors.Length == 0) return System.Array.Empty<Tensor<T>>();

        // Compute the common broadcast shape: right-align, size-1 ↔ any,
        // mismatch otherwise.
        int maxRank = 0;
        foreach (var t in tensors)
        {
            if (t == null) throw new ArgumentNullException(nameof(tensors));
            if (t.Rank > maxRank) maxRank = t.Rank;
        }
        var broadcast = new int[maxRank];
        for (int i = 0; i < maxRank; i++) broadcast[i] = 1;
        foreach (var t in tensors)
        {
            int offset = maxRank - t.Rank;
            for (int i = 0; i < t.Rank; i++)
            {
                int d = t._shape[i];
                int target = broadcast[offset + i];
                if (target == 1) broadcast[offset + i] = d;
                else if (d != 1 && d != target)
                    throw new ArgumentException(
                        $"Cannot broadcast dim {d} against {target} at position {offset + i}");
            }
        }

        // Broadcast every input to `broadcast`.
        var result = new Tensor<T>[tensors.Length];
        for (int k = 0; k < tensors.Length; k++)
            result[k] = TensorBroadcastTo(tensors[k], broadcast);
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorUniqueConsecutive<T>(Tensor<T> input)
    {
        if (input == null) throw new ArgumentNullException(nameof(input));
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.DataDependentOutputShape);
        if (!input.IsContiguous) input = input.Contiguous();
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        if (src.Length == 0) return new Tensor<T>(new T[0], new[] { 0 });

        var ops = MathHelper.GetNumericOperations<T>();
        var keep = new System.Collections.Generic.List<T>();
        keep.Add(src[0]);
        for (int i = 1; i < src.Length; i++)
        {
            if (!ops.Equals(src[i], src[i - 1])) keep.Add(src[i]);
        }
        var arr = keep.ToArray();
        return new Tensor<T>(arr, new[] { arr.Length });
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorBlockDiag<T>(Tensor<T>[] matrices)
    {
        if (TryRecordCompiledOp("TensorBlockDiag", Combine(matrices), e => e.TensorBlockDiag(matrices), out var compiledNode))
            return compiledNode;
        if (matrices == null) throw new ArgumentNullException(nameof(matrices));
        if (matrices.Length == 0) throw new ArgumentException("BlockDiag requires at least one matrix");
        if (GraphMode.IsInferenceTrace)
        {
            var capturedMatrices = (Tensor<T>[])matrices.Clone();
            return CaptureInferenceKernel(capturedMatrices, engine => engine.TensorBlockDiag(capturedMatrices));
        }

        var ops = MathHelper.GetNumericOperations<T>();
        int totalRows = 0, totalCols = 0;
        foreach (var m in matrices)
        {
            if (m == null) throw new ArgumentNullException(nameof(matrices));
            if (m.Rank != 2) throw new ArgumentException("BlockDiag requires 2-D matrices");
            totalRows += m._shape[0];
            totalCols += m._shape[1];
        }

        var result = AutoTensorCache.RentOrAllocate<T>(new[] { totalRows, totalCols });
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        var zero = ops.Zero;
        for (int i = 0; i < dst.Length; i++) dst[i] = zero;

        int rowOffset = 0, colOffset = 0;
        foreach (var m in matrices)
        {
            var contig = m.IsContiguous ? m : m.Contiguous();
            using var srcLease = contig.Lease();
            var src = srcLease.Span;
            int r = m._shape[0], c = m._shape[1];
            for (int i = 0; i < r; i++)
                for (int j = 0; j < c; j++)
                    dst[(rowOffset + i) * totalCols + (colOffset + j)] = src[i * c + j];
            rowOffset += r;
            colOffset += c;
        }

        // Tape registration — recorded nothing, so no input matrix received a gradient despite
        // OpRegistry classifying TensorBlockDiag as differentiable.
        DifferentiableOps.RecordIfActive(
            "TensorBlockDiag", result, matrices,
            BackwardFunctions<T>.BlockDiagBackward);
        return result;
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorSliceScatter<T>(
        Tensor<T> tensor, Tensor<T> source, int dim, int start, int length)
    {
        if (TryRecordCompiledOp("TensorSliceScatter", new Tensor<T>?[] { tensor, source }, e => e.TensorSliceScatter(tensor, source, dim, start, length), out var compiledNode))
            return compiledNode;
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (source == null) throw new ArgumentNullException(nameof(source));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(
                new[] { tensor, source },
                engine => engine.TensorSliceScatter(tensor, source, dim, start, length));
        int rank = tensor.Rank;
        if (dim < 0) dim += rank;
        if (dim < 0 || dim >= rank) throw new ArgumentOutOfRangeException(nameof(dim));
        if (start < 0 || start + length > tensor._shape[dim])
            throw new ArgumentOutOfRangeException(
                $"slice[{dim}] start={start} length={length} out of range for axis size {tensor._shape[dim]}");
        if (source._shape[dim] != length)
            throw new ArgumentException(
                $"source.shape[{dim}]={source._shape[dim]} must match length={length}");
        for (int k = 0; k < rank; k++)
        {
            if (k != dim && source._shape[k] != tensor._shape[k])
                throw new ArgumentException(
                    $"source.shape[{k}]={source._shape[k]} must match tensor.shape[{k}]={tensor._shape[k]}");
        }

        // #257: preserve the user-facing refs before .Contiguous() discards GradFn.
        var sliceTensorOrig = tensor;
        var sliceSourceOrig = source;
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        if (!source.IsContiguous) source = source.Contiguous();

        var result = (Tensor<T>)tensor.Clone();
        using var dstLease = result.LeaseArray();
        using var srcLease = source.LeaseReadMemory();

        int outerSize = 1; for (int k = 0; k < dim; k++) outerSize *= tensor._shape[k];
        int innerSize = 1; for (int k = dim + 1; k < rank; k++) innerSize *= tensor._shape[k];
        StridedCopy.Copy(ReadOnlyKernelArray.Of(srcLease.Memory), 0, new[] { length * innerSize, 1 },
            dstLease.Array, start * innerSize, new[] { tensor._shape[dim] * innerSize, 1 }, new[] { outerSize, length * innerSize });

        // Tape registration — see TensorSelectScatter above.
        DifferentiableOps.RecordBinary(
            "TensorSliceScatter", result, sliceTensorOrig, sliceSourceOrig,
            BackwardFunctions<T>.SliceScatterBackward,
            savedState: new object[] { dim, start, length });
        return result;
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorIndexFill<T>(
        Tensor<T> tensor, int axis, Tensor<int> indices, T value)
    {
        if (TryRecordCompiledOp("TensorIndexFill", new Tensor<T>?[] { tensor }, e => e.TensorIndexFill(tensor, axis, indices, value), out var compiledNode))
            return compiledNode;
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);

        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (indices == null) throw new ArgumentNullException(nameof(indices));
        int rank = tensor.Rank;
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank) throw new ArgumentOutOfRangeException(nameof(axis));
        if (indices.Rank != 1) throw new ArgumentException("indices must be 1-D");

        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        var result = (Tensor<T>)tensor.Clone();
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        using var idxDataLease = indices.Lease();
        var idxData = idxDataLease.Span;

        int outerSize = 1; for (int k = 0; k < axis; k++) outerSize *= tensor._shape[k];
        int innerSize = 1; for (int k = axis + 1; k < rank; k++) innerSize *= tensor._shape[k];
        int axisSize = tensor._shape[axis];

        for (int outer = 0; outer < outerSize; outer++)
        {
            int outerBase = outer * axisSize * innerSize;
            for (int i = 0; i < idxData.Length; i++)
            {
                int target = idxData[i];
                if (target < 0 || target >= axisSize)
                    throw new IndexOutOfRangeException(
                        $"indices[{i}]={target} out of range for axis size {axisSize}");
                for (int inner = 0; inner < innerSize; inner++)
                    dst[outerBase + target * innerSize + inner] = value;
            }
        }
        DifferentiableOps.RecordUnary(
            "TensorIndexFill", result, tensor,
            BackwardFunctions<T>.IndexFillBackward,
            savedState: new object[] { axis, indices });
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorScatterReduce<T>(
        Tensor<T> tensor, int dim, Tensor<int> indices, Tensor<T> source,
        ScatterReduceMode mode, bool includeSelf = true)
    {
        if (TryRecordCompiledOp("TensorScatterReduce", new Tensor<T>?[] { tensor, source }, e => e.TensorScatterReduce(tensor, dim, indices, source, mode, includeSelf), out var compiledNode))
            return compiledNode;
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);

        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (indices == null) throw new ArgumentNullException(nameof(indices));
        if (source == null) throw new ArgumentNullException(nameof(source));
        int rank = tensor.Rank;
        if (dim < 0) dim += rank;
        if (dim < 0 || dim >= rank) throw new ArgumentOutOfRangeException(nameof(dim));
        if (!indices._shape.SequenceEqual(source._shape))
            throw new ArgumentException("indices and source must have the same shape");
        if (indices.Rank != rank)
            throw new ArgumentException("indices/source must match tensor rank");
        for (int k = 0; k < rank; k++)
        {
            if (k != dim && indices._shape[k] != tensor._shape[k])
                throw new ArgumentException(
                    $"indices.shape[{k}]={indices._shape[k]} must match tensor.shape[{k}]={tensor._shape[k]}");
        }

        var ops = MathHelper.GetNumericOperations<T>();
        // #257: preserve the user-facing ref before .Contiguous() discards GradFn.
        var scatterTensorOrig = tensor;
        // The destination already captured its pre-Contiguous ref; the SOURCE needs the same, or a
        // non-contiguous source operand is taped as an internal copy and receives no gradient.
        var scatterSourceOrig = source;
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        if (!source.IsContiguous) source = source.Contiguous();

        var result = (Tensor<T>)tensor.Clone();
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        using var srcDataLease = source.Lease();
        var srcData = srcDataLease.Span;
        using var idxDataLease = indices.Lease();
        var idxData = idxDataLease.Span;

        // For mean mode, track per-target counts including (optionally) self.
        int[]? counts = mode == ScatterReduceMode.Mean ? new int[result.Length] : null;
        if (counts is not null && includeSelf)
            for (int i = 0; i < counts.Length; i++) counts[i] = 1;

        // If !includeSelf, wipe target positions that any index touches so
        // reduction starts from "no observations yet" at those slots.
        bool[]? touched = !includeSelf ? new bool[result.Length] : null;

        int outerSize = 1; for (int k = 0; k < dim; k++) outerSize *= tensor._shape[k];
        int innerSize = 1; for (int k = dim + 1; k < rank; k++) innerSize *= tensor._shape[k];
        int dstAxis = tensor._shape[dim];
        int srcAxis = source._shape[dim];

        // First pass: when !includeSelf, reset touched positions to identity.
        if (!includeSelf)
        {
            T identity = mode switch
            {
                ScatterReduceMode.Sum or ScatterReduceMode.Mean => ops.Zero,
                ScatterReduceMode.Prod => ops.One,
                ScatterReduceMode.AMin => ops.MaxValue,
                ScatterReduceMode.AMax => ops.MinValue,
                _ => ops.Zero
            };
            for (int outer = 0; outer < outerSize; outer++)
            {
                int outerBase = outer * dstAxis * innerSize;
                for (int i = 0; i < srcAxis; i++)
                {
                    int baseIdx = outer * srcAxis * innerSize + i * innerSize;
                    for (int inner = 0; inner < innerSize; inner++)
                    {
                        int target = idxData[baseIdx + inner];
                        if (target < 0 || target >= dstAxis) continue;
                        int dstPos = outerBase + target * innerSize + inner;
                        if (!touched![dstPos])
                        {
                            dst[dstPos] = identity;
                            touched[dstPos] = true;
                            if (counts is not null) counts[dstPos] = 0;
                        }
                    }
                }
            }
        }

        // Main pass: apply reduction.
        for (int outer = 0; outer < outerSize; outer++)
        {
            int outerBase = outer * dstAxis * innerSize;
            for (int i = 0; i < srcAxis; i++)
            {
                int srcBase = outer * srcAxis * innerSize + i * innerSize;
                for (int inner = 0; inner < innerSize; inner++)
                {
                    int target = idxData[srcBase + inner];
                    if (target < 0 || target >= dstAxis)
                        throw new IndexOutOfRangeException(
                            $"indices out of range at linear {srcBase + inner}");
                    int dstPos = outerBase + target * innerSize + inner;
                    T s = srcData[srcBase + inner];
                    switch (mode)
                    {
                        case ScatterReduceMode.Sum:
                        case ScatterReduceMode.Mean:
                            dst[dstPos] = ops.Add(dst[dstPos], s);
                            if (counts is not null) counts[dstPos]++;
                            break;
                        case ScatterReduceMode.Prod:
                            dst[dstPos] = ops.Multiply(dst[dstPos], s);
                            break;
                        case ScatterReduceMode.AMin:
                            if (ops.LessThan(s, dst[dstPos])) dst[dstPos] = s;
                            break;
                        case ScatterReduceMode.AMax:
                            if (ops.GreaterThan(s, dst[dstPos])) dst[dstPos] = s;
                            break;
                    }
                }
            }
        }

        if (mode == ScatterReduceMode.Mean && counts is not null)
        {
            for (int i = 0; i < dst.Length; i++)
                if (counts[i] > 0)
                    dst[i] = ops.Divide(dst[i], ops.FromDouble(counts[i]));
        }

        // Tape registration — this op recorded nothing, so neither the destination nor the scattered
        // source received a gradient. The index list, mode and includeSelf flag are snapshotted so the
        // backward can replay the forward's per-slot decisions (which contributor won an AMin/AMax
        // slot, each slot's Mean divisor, whether the destination value survived) exactly.
        DifferentiableOps.RecordBinary(
            "TensorScatterReduce", result, scatterTensorOrig, scatterSourceOrig,
            BackwardFunctions<T>.ScatterReduceBackward,
            savedState: new object[] { dim, indices.ReadFlattened().ToArray(), (int)mode, includeSelf });
        return result;
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorMaskedScatter<T>(
        Tensor<T> tensor, Tensor<Bit> mask, Tensor<T> source)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (mask == null) throw new ArgumentNullException(nameof(mask));
        if (source == null) throw new ArgumentNullException(nameof(source));
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        if (!tensor._shape.SequenceEqual(mask._shape))
            throw new ArgumentException(
                $"mask shape [{string.Join(", ", mask._shape)}] must match tensor shape [{string.Join(", ", tensor._shape)}]");

        if (GraphMode.IsActive)
        {
            var scope = GraphMode.Current; scope?.BindEngineIfUnset(this);
            if (scope != null)
            {
                var ct = tensor; var cm = mask; var cs = source;
                return scope.RecordBinary(LazyNodeType.Custom, "TensorMaskedScatter", tensor, source, (int[])tensor._shape.Clone(),
                    (eng, output) => { var r = eng.TensorMaskedScatter(ct, cm, cs); AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output); },
                    BackwardFunctions<T>.MaskedScatterBackward, new object[] { cm });
            }
        }

        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        if (!source.IsContiguous) source = source.Contiguous();

        var result = (Tensor<T>)tensor.Clone();
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        using var maskDataLease = mask.Lease();
        var maskData = maskDataLease.Span;
        using var srcDataLease = source.Lease();
        var srcData = srcDataLease.Span;

        int sourceCursor = 0;
        for (int i = 0; i < maskData.Length; i++)
        {
            if ((bool)maskData[i])
            {
                if (sourceCursor >= srcData.Length)
                    throw new ArgumentException("source has fewer elements than mask-true count");
                dst[i] = srcData[sourceCursor++];
            }
        }
        DifferentiableOps.RecordBinary(
            "TensorMaskedScatter", result, tensor, source,
            BackwardFunctions<T>.MaskedScatterBackward,
            savedState: new object[] { mask });
        return result;
    }

    // ==================================================================
    // Sort / order statistics
    // ==================================================================

    /// <inheritdoc/>
    public virtual (Tensor<T> Values, Tensor<int> Indices) TensorSort<T>(
        Tensor<T> input, int axis = -1, bool descending = false)
    {
        if (input == null) throw new ArgumentNullException(nameof(input));
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HeterogeneousOutput);
        int rank = input.Rank;
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank) throw new ArgumentOutOfRangeException(nameof(axis));
        var valuesOut = AutoTensorCache.RentOrAllocate<T>(input._shape);
        var indicesOut = StableSortAlongAxis(input, axis, descending, valuesOut);
        return (valuesOut, indicesOut);
    }

    /// <summary>
    /// The stable sort behind <see cref="TensorSort{T}"/>, <see cref="TensorArgsort{T}"/> and
    /// <see cref="ArgSort{T}"/> along a validated, non-negative <paramref name="axis"/>: the permutation in PyTorch's
    /// order, equal values in their original index order in both directions (LINQ OrderBy / OrderByDescending), and the
    /// sorted values into <paramref name="valuesOut"/> when one is given.
    /// </summary>
    private static Tensor<int> StableSortAlongAxis<T>(Tensor<T> input, int axis, bool descending, Tensor<T>? valuesOut)
    {
        int rank = input.Rank;
        var numOps = MathHelper.GetNumericOperations<T>();
        var indicesOut = new Tensor<int>(input._shape);

        if (!input.IsContiguous) input = input.Contiguous();

        int axisSize = input._shape[axis];
        int outerSize = 1; for (int k = 0; k < axis; k++) outerSize *= input._shape[k];
        int innerSize = 1; for (int k = axis + 1; k < rank; k++) innerSize *= input._shape[k];

        // PyTorch's order (#1131): NaN after +inf ascending and first descending, -0 equal to +0, equal values in
        // their original order (stable). The CUDA sort uses the same total order, so values and indices agree.
        // Rows are independent, so they are sorted in chunks across threads (each chunk with its own scratch); every
        // row's result is the same at any thread count.
        int rows = outerSize * innerSize;
        // Backing arrays with their offsets (a contiguous view can start inside its array); a non-addressable source
        // is copied once.
        var srcArr = input.GetCpuBackingForStridedRead(out int srcOff);
        if (srcArr is null) { srcArr = input.ToArray(); srcOff = 0; }
        int valOff = 0;
        var valArr = valuesOut is null
            ? null
            : valuesOut.GetCpuBackingForContiguousWrite(out valOff)
              ?? throw new InvalidOperationException("TensorSort needs a host values buffer.");
        var idxArr = indicesOut.GetCpuBackingForContiguousWrite(out int idxOff)
            ?? throw new InvalidOperationException("TensorSort needs a host indices buffer.");
        int dop = CpuParallelSettings.MaxDegreeOfParallelism;
        long work = (long)rows * axisSize;
        int chunks = dop <= 1 || work < 64 * 1024 ? 1 : (int)Math.Min(rows, 4L * dop);
        int perChunk = (rows + chunks - 1) / chunks;
        bool keyed = typeof(T) == typeof(float) || typeof(T) == typeof(double);
        CpuParallelSettings.ParallelForOrSerial(0, chunks, work * 16, chunk =>
        {
            var order = new int[axisSize];
            var keys = keyed ? new ulong[axisSize] : null;
            var column = keyed ? null : new T[axisSize];
            int r1 = Math.Min(rows, (chunk + 1) * perChunk);
            for (int row = chunk * perChunk; row < r1; row++)
            {
                int outer = row / innerSize, inner = row % innerSize;
                int baseIdx = outer * axisSize * innerSize + inner;
                for (int a = 0; a < axisSize; a++) order[a] = a;
                if (keys is not null)
                {
                    for (int a = 0; a < axisSize; a++) keys[a] = TorchSortKey(srcArr[srcOff + baseIdx + a * innerSize], descending);
                    SortStableByKey(keys, order);
                }
                else
                {
                    for (int a = 0; a < axisSize; a++) column![a] = srcArr[srcOff + baseIdx + a * innerSize];
                    var values = column!;
                    Array.Sort(order, (x, y) => TorchSortCompare(numOps, values[x], values[y], x, y, descending));
                }
                for (int a = 0; a < axisSize; a++)
                {
                    int pos = baseIdx + a * innerSize;
                    if (valArr is not null) valArr[valOff + pos] = srcArr[srcOff + baseIdx + order[a] * innerSize];
                    idxArr[idxOff + pos] = order[a];
                }
            }
        }, deterministicSafe: true);
        return indicesOut;
    }

    /// <summary>
    /// An unsigned key whose integer order is PyTorch's sort order for a float or double value: -0 is folded onto +0
    /// and every NaN onto one quiet NaN above +inf; descending complements the key, so NaN comes first. Ties are broken
    /// by original index in <see cref="SortStableByKey"/>.
    /// </summary>
    private static ulong TorchSortKey<T>(T value, bool descending)
    {
        ulong key;
        if (typeof(T) == typeof(float))
        {
            float f = (float)(object)value!;
            uint bits = float.IsNaN(f) ? 0x7FC00000u : f == 0f ? 0u : SingleToUInt32Bits(f);
            key = (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u;   // sign-magnitude -> unsigned order
        }
        else
        {
            double d = (double)(object)value!;
            ulong bits = double.IsNaN(d) ? 0x7FF8000000000000ul : d == 0.0 ? 0ul : (ulong)BitConverter.DoubleToInt64Bits(d);
            key = (bits & 0x8000000000000000ul) != 0 ? ~bits : bits | 0x8000000000000000ul;
        }
        return descending ? ~key : key;
    }

    private static uint SingleToUInt32Bits(float value)
    {
#if NET5_0_OR_GREATER
        return BitConverter.SingleToUInt32Bits(value);
#else
        return unchecked((uint)BitConverter.ToInt32(BitConverter.GetBytes(value), 0));
#endif
    }

    // Sorts `order` (initially 0..n-1) by `keys`, keeping equal keys in increasing index order: Array.Sort on the
    // primitive keys, then each run of equal keys (Array.Sort is not stable) re-sorted by index.
    private static void SortStableByKey(ulong[] keys, int[] order)
    {
        Array.Sort(keys, order);
        for (int start = 0; start < keys.Length;)
        {
            int end = start + 1;
            while (end < keys.Length && keys[end] == keys[start]) end++;
            if (end - start > 1) Array.Sort(order, start, end - start);
            start = end;
        }
    }

    // PyTorch's order for other element types: NaN (where the type has one) above every value, then the type's own
    // comparison, then the original index.
    private static int TorchSortCompare<T>(INumericOperations<T> ops, T x, T y, int ix, int iy, bool descending)
    {
        bool xNaN = ops.IsNaN(x), yNaN = ops.IsNaN(y);
        int c = xNaN || yNaN ? xNaN.CompareTo(yNaN) : ops.Compare(x, y);
        if (descending) c = -c;
        return c != 0 ? c : ix.CompareTo(iy);
    }

    /// <inheritdoc/>
    public virtual Tensor<int> TensorArgsort<T>(Tensor<T> input, int axis = -1, bool descending = false)
    {
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.MixedElementTypes);

        // Argsort is just Sort discarding the values tensor. We share the
        // same kernel path so any future SIMD Sort lands here too.
        var (_, indices) = TensorSort(input, axis, descending);
        return indices;
    }

    /// <inheritdoc/>
    public virtual (Tensor<T> Values, Tensor<int>? Inverse, Tensor<int>? Counts) TensorUniqueWithInfo<T>(
        Tensor<T> input, bool sorted = true, bool returnInverse = false, bool returnCounts = false)
    {
        if (input == null) throw new ArgumentNullException(nameof(input));
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.DataDependentOutputShape);
        if (!input.IsContiguous) input = input.Contiguous();
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        var ops = MathHelper.GetNumericOperations<T>();

        // Collect distinct values preserving first-seen order, track bucket index per element.
        // We can't use Dictionary<T, int> because T lacks a `notnull` constraint;
        // linear scan over the growing list is O(n·k) but fine for typical unique counts.
        var list = new System.Collections.Generic.List<T>();
        var bucketIdx = new int[src.Length];
        var counts = new System.Collections.Generic.List<int>();
        for (int i = 0; i < src.Length; i++)
        {
            int b = -1;
            for (int j = 0; j < list.Count; j++)
            {
                if (ops.Equals(list[j], src[i])) { b = j; break; }
            }
            if (b < 0)
            {
                b = list.Count;
                list.Add(src[i]);
                counts.Add(0);
            }
            bucketIdx[i] = b;
            counts[b] = counts[b] + 1;
        }

        int n = list.Count;
        Tensor<T> values;
        int[] remap = null!;
        if (sorted)
        {
            // Sort unique values and build a remap from old bucket index -> new sorted position.
            var pairs = new (T value, int oldIdx)[n];
            for (int i = 0; i < n; i++) pairs[i] = (list[i], i);
            Array.Sort(pairs, (a, b) => ops.Compare(a.value, b.value));
            var sortedArr = new T[n];
            remap = new int[n];
            for (int i = 0; i < n; i++)
            {
                sortedArr[i] = pairs[i].value;
                remap[pairs[i].oldIdx] = i;
            }
            values = new Tensor<T>(sortedArr, new[] { n });
        }
        else
        {
            values = new Tensor<T>(list.ToArray(), new[] { n });
        }

        Tensor<int>? inverse = null;
        if (returnInverse)
        {
            var invArr = new int[src.Length];
            for (int i = 0; i < src.Length; i++)
                invArr[i] = sorted ? remap[bucketIdx[i]] : bucketIdx[i];
            inverse = new Tensor<int>(invArr, (int[])input._shape.Clone());
        }

        Tensor<int>? countsOut = null;
        if (returnCounts)
        {
            var countsArr = new int[n];
            if (sorted)
                for (int i = 0; i < n; i++) countsArr[remap[i]] = counts[i];
            else
                for (int i = 0; i < n; i++) countsArr[i] = counts[i];
            countsOut = new Tensor<int>(countsArr, new[] { n });
        }

        return (values, inverse, countsOut);
    }

    /// <inheritdoc/>
    public virtual (Tensor<T> Values, Tensor<int>? Inverse, Tensor<int>? Counts) TensorUniqueConsecutiveWithInfo<T>(
        Tensor<T> input, bool returnInverse = false, bool returnCounts = false)
    {
        if (input == null) throw new ArgumentNullException(nameof(input));
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.DataDependentOutputShape);
        if (!input.IsContiguous) input = input.Contiguous();
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        var ops = MathHelper.GetNumericOperations<T>();

        var values = new System.Collections.Generic.List<T>();
        var counts = new System.Collections.Generic.List<int>();
        var inv = returnInverse ? new int[src.Length] : null;

        if (src.Length > 0)
        {
            T last = src[0];
            values.Add(last);
            counts.Add(1);
            if (inv != null) inv[0] = 0;
            for (int i = 1; i < src.Length; i++)
            {
                if (!ops.Equals(src[i], last))
                {
                    last = src[i];
                    values.Add(last);
                    counts.Add(1);
                }
                else
                {
                    counts[counts.Count - 1] = counts[counts.Count - 1] + 1;
                }
                if (inv != null) inv[i] = values.Count - 1;
            }
        }

        var valuesOut = new Tensor<T>(values.ToArray(), new[] { values.Count });
        Tensor<int>? inverseOut = inv != null ? new Tensor<int>(inv, (int[])input._shape.Clone()) : null;
        Tensor<int>? countsOut = returnCounts ? new Tensor<int>(counts.ToArray(), new[] { counts.Count }) : null;
        return (valuesOut, inverseOut, countsOut);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorHistc<T>(Tensor<T> input, int bins, T min, T max)
    {
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(
                new[] { input }, engine => engine.TensorHistc(input, bins, min, max));
        if (bins < 1) throw new ArgumentOutOfRangeException(nameof(bins));

        var ops = MathHelper.GetNumericOperations<T>();
        if (!input.IsContiguous) input = input.Contiguous();
        using var srcLease = input.Lease();
        var src = srcLease.Span;

        // If min == max, auto-detect from input (matches torch.histc).
        T loBound = min, hiBound = max;
        if (ops.Equals(min, max))
        {
            if (src.Length == 0)
            {
                loBound = ops.Zero;
                hiBound = ops.Zero;
            }
            else
            {
                loBound = src[0];
                hiBound = src[0];
                for (int i = 1; i < src.Length; i++)
                {
                    if (ops.LessThan(src[i], loBound)) loBound = src[i];
                    if (ops.GreaterThan(src[i], hiBound)) hiBound = src[i];
                }
            }
            // Degenerate-range guard: torch returns a histogram where all values
            // go into the single bin when min == max and input is non-empty.
            if (ops.Equals(loBound, hiBound))
            {
                var r = new Tensor<T>(new[] { bins });
                using var dLease = r.LeaseWritable();
                var d = dLease.Span;
                d[0] = ops.FromDouble(src.Length);
                for (int b = 1; b < bins; b++) d[b] = ops.Zero;
                return r;
            }
        }
        else if (ops.GreaterThanOrEquals(loBound, hiBound))
        {
            throw new ArgumentException("Histc requires min < max when both are explicit");
        }

        var result = new Tensor<T>(new[] { bins });
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        var width = ops.Divide(ops.Subtract(hiBound, loBound), ops.FromDouble(bins));
        for (int i = 0; i < src.Length; i++)
        {
            var v = src[i];
            // NaN is ignored (matches torch.histc, which drops NaN/out-of-range values).
            if (ops.IsNaN(v) || ops.LessThan(v, loBound) || ops.GreaterThan(v, hiBound)) continue;
            int idx;
            if (ops.Equals(v, hiBound)) idx = bins - 1;
            else
            {
                var f = ops.Divide(ops.Subtract(v, loBound), width);
                idx = ops.ToInt32(ops.Floor(f));
                if (idx >= bins) idx = bins - 1;
                if (idx < 0) idx = 0;
            }
            dst[idx] = ops.Add(dst[idx], ops.One);
        }
        return result;
    }

    /// <inheritdoc/>
    public virtual bool TensorEqual<T>(Tensor<T> a, Tensor<T> b)
    {
        BeginHostScalarRead(a);
        BeginHostScalarRead(b);
        if (a == null) throw new ArgumentNullException(nameof(a));
        if (b == null) throw new ArgumentNullException(nameof(b));
        if (!a._shape.SequenceEqual(b._shape)) return false;
        if (!a.IsContiguous) a = a.Contiguous();
        if (!b.IsContiguous) b = b.Contiguous();
        var ops = MathHelper.GetNumericOperations<T>();
        using var avLease = a.Lease();
        var av = avLease.Span;
        using var bvLease = b.Lease();
        var bv = bvLease.Span;
        for (int i = 0; i < av.Length; i++)
        {
            // NaN != NaN per PyTorch semantics; Equals returns false for NaN.
            if (!ops.Equals(av[i], bv[i])) return false;
        }
        return true;
    }

    /// <inheritdoc/>
    public virtual Tensor<Bit> TensorEq<T>(Tensor<T> a, Tensor<T> b)
    {
        if (a == null) throw new ArgumentNullException(nameof(a));
        if (b == null) throw new ArgumentNullException(nameof(b));
        if (!a._shape.SequenceEqual(b._shape))
            throw new ArgumentException("Eq: tensors must have the same shape (broadcast TBD)");
        if (!a.IsContiguous) a = a.Contiguous();
        if (!b.IsContiguous) b = b.Contiguous();
        var ops = MathHelper.GetNumericOperations<T>();
        using var avLease = a.Lease();
        var av = avLease.Span;
        using var bvLease = b.Lease();
        var bv = bvLease.Span;
        var result = new Tensor<Bit>(a._shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        for (int i = 0; i < av.Length; i++)
            dst[i] = ops.Equals(av[i], bv[i]) ? Bit.True : Bit.False;
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<Bit> TensorEqScalar<T>(Tensor<T> a, T scalar)
    {
        if (a == null) throw new ArgumentNullException(nameof(a));
        if (!a.IsContiguous) a = a.Contiguous();
        var ops = MathHelper.GetNumericOperations<T>();
        using var avLease = a.Lease();
        var av = avLease.Span;
        var result = new Tensor<Bit>(a._shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        for (int i = 0; i < av.Length; i++)
            dst[i] = ops.Equals(av[i], scalar) ? Bit.True : Bit.False;
        return result;
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T>[] TensorTensorSplit<T>(Tensor<T> tensor, int sections, int dim = 0)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (sections <= 0) throw new ArgumentOutOfRangeException(nameof(sections));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernelOutputs(
                new[] { tensor }, engine => engine.TensorTensorSplit(tensor, sections, dim));
        int rank = tensor.Rank;
        if (dim < 0) dim += rank;
        if (dim < 0 || dim >= rank) throw new ArgumentOutOfRangeException(nameof(dim));

        int dimSize = tensor._shape[dim];
        // PyTorch rule: first (dimSize % sections) chunks have ceil(dimSize/sections),
        // remaining chunks have floor(dimSize/sections).
        int baseSize = dimSize / sections;
        int extra = dimSize % sections;

        var indices = new int[sections - 1];
        int cursor = 0;
        for (int i = 0; i < sections - 1; i++)
        {
            cursor += baseSize + (i < extra ? 1 : 0);
            indices[i] = cursor;
        }
        return TensorTensorSplit(tensor, indices, dim);
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T>[] TensorTensorSplit<T>(Tensor<T> tensor, int[] indices, int dim = 0)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (indices == null) throw new ArgumentNullException(nameof(indices));
        if (GraphMode.IsInferenceTrace)
        {
            var capturedIndices = (int[])indices.Clone();
            return CaptureInferenceKernelOutputs(
                new[] { tensor }, engine => engine.TensorTensorSplit(tensor, capturedIndices, dim));
        }
        int rank = tensor.Rank;
        if (dim < 0) dim += rank;
        if (dim < 0 || dim >= rank) throw new ArgumentOutOfRangeException(nameof(dim));
        int dimSize = tensor._shape[dim];

        var result = new Tensor<T>[indices.Length + 1];
        int prev = 0;
        for (int i = 0; i < indices.Length; i++)
        {
            int cur = System.Math.Min(System.Math.Max(indices[i], prev), dimSize);
            result[i] = SliceAlongAxis(tensor, dim, prev, cur);
            prev = cur;
        }
        result[indices.Length] = SliceAlongAxis(tensor, dim, prev, dimSize);
        return result;
    }

    /// <summary>
    /// Slice along <paramref name="dim"/> from start (inclusive) to end (exclusive).
    /// Produces a contiguous tensor; empty-slice (end <= start) returns an
    /// empty tensor with the sliced dim zero.
    /// </summary>
    [MethodImpl(Hot)]
    private static Tensor<T> SliceAlongAxis<T>(Tensor<T> tensor, int dim, int start, int end)
    {
        int rank = tensor.Rank;
        int len = System.Math.Max(0, end - start);
        var outShape = new int[rank];
        for (int k = 0; k < rank; k++) outShape[k] = tensor._shape[k];
        outShape[dim] = len;

        if (len == 0) return new Tensor<T>(outShape);
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();

        using var srcLease = tensor.Lease();
        var src = srcLease.Span;
        var result = new Tensor<T>(outShape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        int outer = 1; for (int k = 0; k < dim; k++) outer *= tensor._shape[k];
        int inner = 1; for (int k = dim + 1; k < rank; k++) inner *= tensor._shape[k];
        int srcStride = tensor._shape[dim] * inner;
        int dstStride = len * inner;
        for (int o = 0; o < outer; o++)
            for (int i = 0; i < len; i++)
                for (int n = 0; n < inner; n++)
                    dst[o * dstStride + i * inner + n] =
                        src[o * srcStride + (start + i) * inner + n];
        return result;
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorUnfold<T>(Tensor<T> tensor, int dim, int size, int step)
    {
        if (TryRecordCompiledOp("TensorUnfold", new Tensor<T>?[] { tensor }, e => e.TensorUnfold(tensor, dim, size, step), out var compiledNode))
            return compiledNode;
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(
                new[] { tensor }, engine => engine.TensorUnfold(tensor, dim, size, step));
        if (size <= 0) throw new ArgumentOutOfRangeException(nameof(size), "size must be positive");
        if (step <= 0) throw new ArgumentOutOfRangeException(nameof(step), "step must be positive");
        int rank = tensor.Rank;
        if (dim < 0) dim += rank;
        if (dim < 0 || dim >= rank) throw new ArgumentOutOfRangeException(nameof(dim));
        int dimSize = tensor._shape[dim];
        if (size > dimSize)
            throw new ArgumentException(
                $"Unfold size {size} exceeds dimension size {dimSize} along axis {dim}");

        int nWindows = (dimSize - size) / step + 1;

        // Output shape: tensor.Shape with shape[dim] replaced by nWindows and
        // a new trailing axis of length 'size'.
        var outShape = new int[rank + 1];
        for (int i = 0; i < rank; i++) outShape[i] = tensor._shape[i];
        outShape[dim] = nWindows;
        outShape[rank] = size;

        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        using var srcLease = tensor.Lease();
        var src = srcLease.Span;
        var result = AutoTensorCache.RentOrAllocate<T>(outShape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;

        int outerSize = 1;
        for (int k = 0; k < dim; k++) outerSize *= tensor._shape[k];
        int innerSize = 1;
        for (int k = dim + 1; k < rank; k++) innerSize *= tensor._shape[k];

        // Source strides for the original tensor.
        int srcDimStride = innerSize;                  // stride of `dim` in source
        int srcOuterStride = dimSize * innerSize;      // stride of axes < dim

        // Destination strides: out shape = outer × nWindows × inner × size
        int dstSizeStride = 1;
        int dstInnerStride = size;
        int dstWindowStride = innerSize * size;
        int dstOuterStride = nWindows * dstWindowStride;

        for (int outer = 0; outer < outerSize; outer++)
        {
            int srcOuterBase = outer * srcOuterStride;
            int dstOuterBase = outer * dstOuterStride;
            for (int w = 0; w < nWindows; w++)
            {
                int windowStart = w * step;
                int dstWindowBase = dstOuterBase + w * dstWindowStride;
                for (int inner = 0; inner < innerSize; inner++)
                {
                    int dstInnerBase = dstWindowBase + inner * dstInnerStride;
                    for (int s = 0; s < size; s++)
                    {
                        int srcPos = srcOuterBase
                                   + (windowStart + s) * srcDimStride
                                   + inner;
                        dst[dstInnerBase + s * dstSizeStride] = src[srcPos];
                    }
                }
            }
        }

        DifferentiableOps.RecordUnary(
            "TensorUnfold", result, tensor, BackwardFunctions<T>.UnfoldParity210Backward,
            savedState: new object[] { dim, size, step, (int[])tensor._shape.Clone() });
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorZeta<T>(Tensor<T> x, Tensor<T> q)
    {
        if (TryRecordCompiledOp("TensorZeta", new Tensor<T>?[] { x, q }, e => e.TensorZeta(x, q), out var compiledNode))
            return compiledNode;
        if (x == null) throw new ArgumentNullException(nameof(x));
        if (q == null) throw new ArgumentNullException(nameof(q));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(new[] { x, q }, engine => engine.TensorZeta(x, q));

        // ζ(x, q) = Σ_{k=0}^∞ (k + q)^{-x}.
        //
        // Strategy: accelerated Euler-Maclaurin summation. For x ≤ 1 the
        // series diverges outside the Re(x) > 1 region; PyTorch returns +Inf
        // at x = 1 and NaN for x < 1 with non-positive-integer q. We mirror
        // that by emitting +Inf at poles and leaving the series to diverge
        // visibly elsewhere (the caller should stay in x > 1).
        //
        // Convergence: sum the first N direct terms, then apply the
        // Euler-Maclaurin correction:
        //   ζ(x, q) ≈ Σ_{k=0}^{N-1} (k+q)^{-x}
        //           + (N+q)^{1-x} / (x-1)
        //           + 0.5 · (N+q)^{-x}
        //           + Σ_{j=1}^M  B_{2j}/(2j)! · (x)(x+1)…(x+2j-2) · (N+q)^{-x-2j+1}
        // with N = 10, M = 8 — single-precision accurate for x ≥ 1 + 1e-3
        // (the gray zone just above x = 1 loses a couple digits, same as
        // torch).
        if (!x._shape.SequenceEqual(q._shape))
            throw new ArgumentException("Zeta: x and q must have the same shape");

        var result = ElementwiseBinary(x, q, (xv, qv) => {
            var ops = MathHelper.GetNumericOperations<T>();
            double xd = System.Convert.ToDouble(xv, System.Globalization.CultureInfo.InvariantCulture);
            double qd = System.Convert.ToDouble(qv, System.Globalization.CultureInfo.InvariantCulture);
            return ops.FromDouble(ZetaScalar(xd, qd));
        }, "TensorZeta");
        DifferentiableOps.RecordBinary("TensorZeta", result, x, q, BackwardFunctions<T>.ZetaBackward);
        return result;
    }

    /// <summary>
    /// Scalar Hurwitz zeta via Euler-Maclaurin with eight Bernoulli corrections.
    /// </summary>
    [MethodImpl(Hot)]
    private static double ZetaScalar(double x, double q)
    {
        // Pole at x = 1.
        if (x == 1.0) return double.PositiveInfinity;
        // ζ(x, q) for q <= 0 hits a pole at every non-positive integer.
        if (q <= 0.0 && q == System.Math.Floor(q)) return double.PositiveInfinity;

        // Direct sum of first N terms.
        const int N = 12;
        double sum = 0.0;
        for (int k = 0; k < N; k++)
            sum += System.Math.Pow(k + q, -x);

        double Nq = N + q;
        double lnNq = System.Math.Log(Nq);
        // Integral + half-correction.
        double cont = System.Math.Exp((1.0 - x) * lnNq) / (x - 1.0);
        double half = 0.5 * System.Math.Exp(-x * lnNq);

        // Euler-Maclaurin Bernoulli corrections.
        // Coefficient for the 2j-th term is B_{2j}/(2j)! · (x)(x+1)…(x+2j-2)
        // multiplied by (N+q)^{-x-2j+1}.
        double[] b2k = { 1.0/6.0, -1.0/30.0, 1.0/42.0, -1.0/30.0,
                         5.0/66.0, -691.0/2730.0, 7.0/6.0, -3617.0/510.0 };
        double[] fact2k = { 2.0, 24.0, 720.0, 40320.0,
                            3628800.0, 479001600.0, 87178291200.0, 20922789888000.0 };
        double corr = 0.0;
        double xPow = System.Math.Exp(-x * lnNq) / Nq;  // (N+q)^(-x-1)
        double invNq2 = 1.0 / (Nq * Nq);
        double rising = x;              // (x)_0 -> (x), will extend to (x)(x+1)…
        for (int j = 1; j <= 8; j++)
        {
            // (x)(x+1)...(x + 2j-2) — 2j-1 terms.
            if (j > 1)
            {
                rising *= (x + 2 * (j - 1) - 2) * (x + 2 * (j - 1) - 1);
                xPow *= invNq2;
            }
            double term = (b2k[j - 1] / fact2k[j - 1]) * rising * xPow;
            corr += term;
            if (System.Math.Abs(term) < 1e-16 * System.Math.Abs(sum + cont + half)) break;
        }

        return sum + cont + half + corr;
    }

    /// <inheritdoc/>
    public virtual (T Value, int Index) TensorKthvalue<T>(Tensor<T> input, int k)
    {
        BeginHostScalarRead(input);
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (k < 1 || k > input.Length) throw new ArgumentOutOfRangeException(nameof(k));

        var numOps = MathHelper.GetNumericOperations<T>();
        if (!input.IsContiguous) input = input.Contiguous();
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        var pairs = new (T value, int index)[src.Length];
        for (int i = 0; i < src.Length; i++) pairs[i] = (src[i], i);
        Array.Sort(pairs, (x, y) => numOps.Compare(x.value, y.value));
        return pairs[k - 1];
    }

    /// <inheritdoc/>
    public virtual T TensorMedian<T>(Tensor<T> input)
    {
        BeginHostScalarRead(input);
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (input.Length == 0) throw new ArgumentException("Median requires a non-empty tensor");
        // PyTorch returns the lower median for even-length; keep the same behaviour.
        int k = (input.Length + 1) / 2;
        var (value, _) = TensorKthvalue(input, k);
        return value;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorUnique<T>(Tensor<T> input, bool sorted = true)
    {
        if (input == null) throw new ArgumentNullException(nameof(input));
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.DataDependentOutputShape);
        if (!input.IsContiguous) input = input.Contiguous();
        using var srcLease = input.Lease();
        var src = srcLease.Span;

        // HashSet<T> preserves first-insertion order in .NET; we sort afterwards if requested.
        var seen = new System.Collections.Generic.HashSet<T>();
        var order = new System.Collections.Generic.List<T>();
        for (int i = 0; i < src.Length; i++)
        {
            if (seen.Add(src[i])) order.Add(src[i]);
        }

        if (sorted)
        {
            var numOps = MathHelper.GetNumericOperations<T>();
            order.Sort((a, b) => numOps.Compare(a, b));
        }

        var outArr = order.ToArray();
        return new Tensor<T>(outArr, new[] { outArr.Length });
    }

    /// <summary>
    /// torch.searchsorted with an N-D sorted sequence [..., S]: values [..., V] share its leading dims, and each
    /// row of values is searched in its own row of the sequence.
    /// </summary>
    private Tensor<int> SearchSortedBatched<T>(Tensor<T> sortedSequence, Tensor<T> values, bool right)
    {
        int rank = sortedSequence.Rank;
        if (values.Rank != rank)
            throw new ArgumentException($"SearchSorted: values must have the sorted sequence's rank {rank}; got {values.Rank}.");
        for (int d = 0; d < rank - 1; d++)
            if (values._shape[d] != sortedSequence._shape[d])
                throw new ArgumentException($"SearchSorted: leading dim {d} is {values._shape[d]} vs {sortedSequence._shape[d]}.");
        int s = sortedSequence._shape[rank - 1], v = values._shape[rank - 1], rows = values.Length / Math.Max(1, v);
        var seq = ReadOnlyKernelArray.Of(sortedSequence.ReadFlattened());
        var vals = ReadOnlyKernelArray.Of(values.ReadFlattened());
        var result = new Tensor<int>(values._shape);
        var dst = result.GetDataArrayUnmarked();
        // torch's comparisons on every row (the count kernels disagree with them when a NaN is involved).
        if (seq is float[] seqF && vals is float[] valsF) SearchSortedRows(seqF, valsF, dst, rows, s, v, right);
        else if (seq is double[] seqD && vals is double[] valsD) SearchSortedRows(seqD, valsD, dst, rows, s, v, right);
        else SearchSortedRowsGeneric(seq, vals, dst, rows, s, v, right);
        return result;
    }

    // The rank-one search's comparisons: right = false splits at x <= seq, right = true at x < seq. Both are false for
    // NaN, so a NaN value lands after every element, as it does at rank one.
    private static void SearchSortedRows([ReadOnlyOperand] float[] seq, [ReadOnlyOperand] float[] vals, int[] dst, int rows, int s, int v, bool right)
    {
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < v; j++)
            {
                float x = vals[r * v + j];
                int lo = 0, hi = s;
                while (lo < hi)
                {
                    int mid = lo + ((hi - lo) >> 1);
                    float e = seq[r * s + mid];
                    if (right ? x < e : x <= e) hi = mid; else lo = mid + 1;
                }
                dst[r * v + j] = lo;
            }
    }

    private static void SearchSortedRows([ReadOnlyOperand] double[] seq, [ReadOnlyOperand] double[] vals, int[] dst, int rows, int s, int v, bool right)
    {
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < v; j++)
            {
                double x = vals[r * v + j];
                int lo = 0, hi = s;
                while (lo < hi)
                {
                    int mid = lo + ((hi - lo) >> 1);
                    double e = seq[r * s + mid];
                    if (right ? x < e : x <= e) hi = mid; else lo = mid + 1;
                }
                dst[r * v + j] = lo;
            }
    }

    [ScalarKernel("A binary search compares one element per step; element types other than float and double have no typed comparison.")]
    private static void SearchSortedRowsGeneric<T>([ReadOnlyOperand] T[] seq, [ReadOnlyOperand] T[] vals, int[] dst, int rows, int s, int v, bool right)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < v; j++)
            {
                var x = vals[r * v + j];
                int lo = 0, hi = s;
                while (lo < hi)
                {
                    int mid = lo + ((hi - lo) >> 1);
                    var e = seq[r * s + mid];
                    bool beforeMid = right ? numOps.LessThan(x, e) : numOps.LessThanOrEquals(x, e);
                    if (beforeMid) hi = mid; else lo = mid + 1;
                }
                dst[r * v + j] = lo;
            }
    }

    private static bool SequenceHasNaN(ReadOnlySpan<float> sequence)
    {
        for (int i = 0; i < sequence.Length; i++)
            if (float.IsNaN(sequence[i])) return true;
        return false;
    }

    /// <inheritdoc/>
    public virtual Tensor<int> TensorSearchSorted<T>(
        Tensor<T> sortedSequence, Tensor<T> values, bool right = false)
    {
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.MixedElementTypes);

        if (sortedSequence == null) throw new ArgumentNullException(nameof(sortedSequence));
        if (values == null) throw new ArgumentNullException(nameof(values));
        if (sortedSequence.Rank == 0)
            throw new ArgumentException("SearchSorted expects a sorted sequence of rank >= 1");
        if (sortedSequence.Rank > 1)
            return SearchSortedBatched(sortedSequence, values, right);

        if (!sortedSequence.IsContiguous) sortedSequence = sortedSequence.Contiguous();
        if (!values.IsContiguous) values = values.Contiguous();
        var result = new Tensor<int>(values._shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;

        // Float32 fast path: route through SortKernels which uses AVX2
        // popcount-masked comparison for short sequences and a branchless
        // binary search for longer ones.
        // The kernels count elements below the value, which is torch's answer only when the sequence holds no NaN:
        // torch's binary search moves right past a NaN element, so such a sequence takes the search loop below.
        if (typeof(T) == typeof(float) && !SequenceHasNaN(((Tensor<float>)(object)sortedSequence).AsSpan()))
        {
            using var seqArrLease = sortedSequence.LeaseReadMemory();
            float[] seqArr = (float[])(object)ReadOnlyKernelArray.Of(seqArrLease.Memory);
            float[] vsArr = (float[])(object)ReadOnlyKernelArray.Of(values.ReadFlattened());
            ReadOnlySpan<float> seqSpan = seqArr;
            // A NaN value lands after every element (torch.searchsorted, and the search loop below); the kernels'
            // comparisons are all false for NaN and would place it first.
            if (right)
                for (int i = 0; i < values.Length; i++)
                    dst[i] = float.IsNaN(vsArr[i]) ? seqSpan.Length : Simd.SortKernels.UpperBoundFloat(seqSpan, vsArr[i]);
            else
                for (int i = 0; i < values.Length; i++)
                    dst[i] = float.IsNaN(vsArr[i]) ? seqSpan.Length : Simd.SortKernels.LowerBoundFloat(seqSpan, vsArr[i]);
            return result;
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        using var seqTLease = sortedSequence.Lease();
        var seqT = seqTLease.Span;
        var vsT = values.AsSpan();
        for (int i = 0; i < vsT.Length; i++)
        {
            // Branchless-ready binary search; returns insertion index.
            int lo = 0, hi = seqT.Length;
            var v = vsT[i];
            while (lo < hi)
            {
                int mid = lo + ((hi - lo) >> 1);
                // right=false → lower bound: split at seq[mid] >= v (v <= seq[mid]).
                // right=true  → upper bound: split at seq[mid] >  v (v <  seq[mid]).
                bool beforeMid = right
                    ? numOps.LessThan(v, seqT[mid])
                    : numOps.LessThanOrEquals(v, seqT[mid]);
                if (beforeMid) hi = mid; else lo = mid + 1;
            }
            dst[i] = lo;
        }
        return result;
    }

    /// <inheritdoc/>
    public virtual T TensorNanMedian<T>(Tensor<T> input)
    {
        BeginHostScalarRead(input);
        if (input == null) throw new ArgumentNullException(nameof(input));
        var ops = MathHelper.GetNumericOperations<T>();
        if (!input.IsContiguous) input = input.Contiguous();
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        // Filter NaNs; take lower-median of the remaining values.
        var kept = new System.Collections.Generic.List<T>(src.Length);
        for (int i = 0; i < src.Length; i++)
            if (!ops.IsNaN(src[i])) kept.Add(src[i]);
        if (kept.Count == 0) return ops.FromDouble(double.NaN);
        kept.Sort((a, b) => ops.Compare(a, b));
        int k = (kept.Count + 1) / 2;
        return kept[k - 1];
    }

    /// <inheritdoc/>
    public virtual (T Value, int Count) TensorMode<T>(Tensor<T> input)
    {
        BeginHostScalarRead(input);
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (input.Length == 0) throw new ArgumentException("Mode requires a non-empty tensor");
        if (!input.IsContiguous) input = input.Contiguous();
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        // Count occurrences; return the most frequent. Ties broken by smallest
        // value. Using a list of (value, count) pairs with linear search
        // avoids the Dictionary<T, …> notnull constraint on generic T — Mode
        // is typically called on small tensors so the O(N·U) cost (U = unique
        // values) is acceptable.
        var numOps = MathHelper.GetNumericOperations<T>();
        var counts = new System.Collections.Generic.List<(T value, int count)>();
        for (int i = 0; i < src.Length; i++)
        {
            int found = -1;
            for (int j = 0; j < counts.Count; j++)
            {
                if (numOps.Equals(counts[j].value, src[i])) { found = j; break; }
            }
            if (found < 0) counts.Add((src[i], 1));
            else counts[found] = (counts[found].value, counts[found].count + 1);
        }

        T bestValue = numOps.Zero;  // guaranteed overwritten below (input is non-empty)
        int bestCount = -1;
        foreach (var kv in counts)
        {
            if (bestCount < 0
                || kv.count > bestCount
                || (kv.count == bestCount && numOps.LessThan(kv.value, bestValue)))
            {
                bestValue = kv.value;
                bestCount = kv.count;
            }
        }
        return (bestValue, bestCount);
    }

    /// <inheritdoc/>
    public virtual Tensor<int> TensorBucketize<T>(Tensor<T> input, Tensor<T> boundaries, bool right = false)
    {
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.MixedElementTypes);
        return TensorSearchSorted(boundaries, input, right);
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<int> TensorBinCount(Tensor<int> input, int? minLength = null)
    {
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.DataDependentOutputShape);

        if (input == null) throw new ArgumentNullException(nameof(input));
        if (input.Rank != 1) throw new ArgumentException("BinCount requires a 1-D int tensor");
        if (!input.IsContiguous) input = input.Contiguous();
        using var srcLease = input.Lease();
        var src = srcLease.Span;

        // Find max; reject negatives (torch.bincount rejects them too).
        int maxV = minLength ?? 0;
        for (int i = 0; i < src.Length; i++)
        {
            if (src[i] < 0)
                throw new ArgumentException($"BinCount requires non-negative ints; got {src[i]}");
            if (src[i] >= maxV) maxV = src[i] + 1;
        }
        if (maxV == 0) return new Tensor<int>(new[] { 0 });

        var result = new Tensor<int>(new[] { maxV });
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        for (int i = 0; i < src.Length; i++) dst[src[i]]++;
        return result;
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorMultiDot<T>(Tensor<T>[] matrices)
    {
        if (TryRecordCompiledOp("TensorMultiDot", Combine(matrices), e => e.TensorMultiDot(matrices), out var compiledNode))
            return compiledNode;
        if (matrices == null) throw new ArgumentNullException(nameof(matrices));
        if (matrices.Length == 0) throw new ArgumentException("MultiDot requires at least one matrix");
        if (GraphMode.IsInferenceTrace)
        {
            var capturedMatrices = (Tensor<T>[])matrices.Clone();
            return CaptureInferenceKernel(capturedMatrices, engine => engine.TensorMultiDot(capturedMatrices));
        }
        if (matrices.Length == 1) return matrices[0];

        // Build einsum equation: "ab,bc,cd,...->a?" — one distinct char per
        // contraction axis. The greedy path optimizer inside TensorEinsum
        // picks an efficient contraction order automatically.
        var labels = new System.Collections.Generic.List<string>(matrices.Length);
        char cursor = 'a';
        string prev = new string(cursor++, 1) + new string(cursor++, 1);
        labels.Add(prev);
        for (int i = 1; i < matrices.Length; i++)
        {
            // The right-side label of prev becomes the left-side label of this.
            char left = prev[1];
            char right = cursor++;
            string cur = new string(new[] { left, right });
            labels.Add(cur);
            prev = cur;
        }
        string outLabels = new string(new[] { labels[0][0], prev[1] });
        string eq = string.Join(",", labels) + "->" + outLabels;
        return TensorEinsum(eq, matrices);
    }

    /// <inheritdoc/>
    public virtual Tensor<int> TensorHistogramDD<T>(
        Tensor<T> samples, int[] bins, T[] mins, T[] maxs)
    {
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.MixedElementTypes);

        if (samples == null) throw new ArgumentNullException(nameof(samples));
        if (bins == null) throw new ArgumentNullException(nameof(bins));
        if (mins == null) throw new ArgumentNullException(nameof(mins));
        if (maxs == null) throw new ArgumentNullException(nameof(maxs));
        if (samples.Rank != 2)
            throw new ArgumentException("HistogramDD expects samples of shape [N, D]");
        int n = samples._shape[0];
        int d = samples._shape[1];
        if (bins.Length != d || mins.Length != d || maxs.Length != d)
            throw new ArgumentException($"bins / mins / maxs must have length D={d}");

        var ops = MathHelper.GetNumericOperations<T>();
        for (int k = 0; k < d; k++)
        {
            if (bins[k] < 1) throw new ArgumentOutOfRangeException(nameof(bins));
            if (ops.GreaterThanOrEquals(mins[k], maxs[k]))
                throw new ArgumentException($"bins[{k}]: mins must be < maxs");
        }

        if (!samples.IsContiguous) samples = samples.Contiguous();
        using var srcLease = samples.Lease();
        var src = srcLease.Span;

        // Output shape is bins[0] × bins[1] × ... × bins[d-1].
        var result = new Tensor<int>(bins);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;

        // Precompute widths and row-major strides of the output.
        var widths = new T[d];
        for (int k = 0; k < d; k++)
            widths[k] = ops.Divide(ops.Subtract(maxs[k], mins[k]), ops.FromDouble(bins[k]));
        var strides = ComputeRowMajorStrides(bins);

        // Walk samples; compute bin index per dim; drop out-of-range samples.
        for (int i = 0; i < n; i++)
        {
            int binIdx = 0;
            bool inRange = true;
            for (int k = 0; k < d; k++)
            {
                var v = src[i * d + k];
                // NaN is ignored (a NaN in any dim drops the whole sample), matching torch.
                if (ops.IsNaN(v) || ops.LessThan(v, mins[k]) || ops.GreaterThan(v, maxs[k]))
                {
                    inRange = false; break;
                }
                int kIdx;
                if (ops.Equals(v, maxs[k])) kIdx = bins[k] - 1;
                else
                {
                    var f = ops.Divide(ops.Subtract(v, mins[k]), widths[k]);
                    kIdx = ops.ToInt32(ops.Floor(f));
                    if (kIdx >= bins[k]) kIdx = bins[k] - 1;
                    if (kIdx < 0) kIdx = 0;
                }
                binIdx += kIdx * strides[k];
            }
            if (inRange) dst[binIdx]++;
        }
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<int> TensorHistogram<T>(Tensor<T> input, int bins, T min, T max)
    {
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.MixedElementTypes);

        if (input == null) throw new ArgumentNullException(nameof(input));
        if (bins < 1) throw new ArgumentOutOfRangeException(nameof(bins));

        var numOps = MathHelper.GetNumericOperations<T>();
        if (numOps.GreaterThanOrEquals(min, max))
            throw new ArgumentException("Histogram requires min < max");
        if (!input.IsContiguous) input = input.Contiguous();

        var result = new Tensor<int>(new[] { bins });
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        using var srcLease = input.Lease();
        var src = srcLease.Span;

        var width = numOps.Divide(numOps.Subtract(max, min), numOps.FromDouble(bins));
        for (int i = 0; i < src.Length; i++)
        {
            var v = src[i];
            // NaN is ignored (matches torch histogram semantics).
            if (numOps.IsNaN(v) || numOps.LessThan(v, min) || numOps.GreaterThan(v, max)) continue;
            // Bin index: floor((v - min) / width). Clamp the last-bin edge so
            // the upper boundary maps into the final bin.
            int idx;
            if (numOps.Equals(v, max)) idx = bins - 1;
            else
            {
                var f = numOps.Divide(numOps.Subtract(v, min), width);
                idx = numOps.ToInt32(numOps.Floor(f));
                if (idx >= bins) idx = bins - 1;
                if (idx < 0) idx = 0;
            }
            dst[idx]++;
        }
        return result;
    }

    // ==================================================================
    // Element-wise binary math
    // ==================================================================

    /// <inheritdoc/>
    public virtual Tensor<T> TensorHypot<T>(Tensor<T> a, Tensor<T> b)
    {
        var lazy = TryRecordLazyBinary("TensorHypot", a, b,
            eng => eng.TensorHypot(a, b), BackwardFunctions<T>.HypotBackward);
        if (lazy != null) return lazy;
        var ops = MathHelper.GetNumericOperations<T>();
        var result = ElementwiseBinaryFast(a, b, ParityBinaryFastKind.Hypot,
            (ax, bx) => ops.Sqrt(ops.Add(ops.Multiply(ax, ax), ops.Multiply(bx, bx))), "TensorHypot");
        DifferentiableOps.RecordBinary("TensorHypot", result, a, b, BackwardFunctions<T>.HypotBackward);
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorCopysign<T>(Tensor<T> a, Tensor<T> b)
    {
        var lazy = TryRecordLazyBinary("TensorCopysign", a, b,
            eng => eng.TensorCopysign(a, b), BackwardFunctions<T>.CopysignBackward);
        if (lazy != null) return lazy;
        var ops = MathHelper.GetNumericOperations<T>();
        var result = ElementwiseBinaryFast(a, b, ParityBinaryFastKind.Copysign, (ax, bx) =>
        {
            var sign = ops.SignOrZero(bx);
            var mag = ops.Abs(ax);
            return ops.LessThan(sign, ops.Zero) ? ops.Negate(mag) : mag;
        }, "TensorCopysign");
        DifferentiableOps.RecordBinary("TensorCopysign", result, a, b, BackwardFunctions<T>.CopysignBackward);
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorFmod<T>(Tensor<T> a, Tensor<T> b)
    {
        var lazy = TryRecordLazyBinary("TensorFmod", a, b,
            eng => eng.TensorFmod(a, b), BackwardFunctions<T>.FmodBackward);
        if (lazy != null) return lazy;
        var ops = MathHelper.GetNumericOperations<T>();
        var result = ElementwiseBinaryFast(a, b, ParityBinaryFastKind.Fmod, (ax, bx) =>
        {
            if (ops.Equals(bx, ops.Zero)) return ops.Zero;
            var q = TruncateTowardZero(ops.Divide(ax, bx));
            return ops.Subtract(ax, ops.Multiply(q, bx));
        }, "TensorFmod");
        DifferentiableOps.RecordBinary("TensorFmod", result, a, b, BackwardFunctions<T>.FmodBackward);
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorRemainder<T>(Tensor<T> a, Tensor<T> b)
    {
        var lazy = TryRecordLazyBinary("TensorRemainder", a, b,
            eng => eng.TensorRemainder(a, b), BackwardFunctions<T>.RemainderBackward);
        if (lazy != null) return lazy;
        var ops = MathHelper.GetNumericOperations<T>();
        var result = ElementwiseBinaryFast(a, b, ParityBinaryFastKind.Remainder, (ax, bx) =>
        {
            if (ops.Equals(bx, ops.Zero)) return ops.Zero;
            var q = ops.Floor(ops.Divide(ax, bx));
            return ops.Subtract(ax, ops.Multiply(q, bx));
        }, "TensorRemainder");
        DifferentiableOps.RecordBinary("TensorRemainder", result, a, b, BackwardFunctions<T>.RemainderBackward);
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorFloatPower<T>(Tensor<T> a, Tensor<T> b)
    {
        var lazy = TryRecordLazyBinary("TensorFloatPower", a, b,
            eng => eng.TensorFloatPower(a, b), BackwardFunctions<T>.FloatPowerBackward);
        if (lazy != null) return lazy;
        var ops = MathHelper.GetNumericOperations<T>();
        var result = ElementwiseBinary(a, b, (ax, bx) => ops.Power(ax, bx), "TensorFloatPower");
        DifferentiableOps.RecordBinary("TensorFloatPower", result, a, b, BackwardFunctions<T>.FloatPowerBackward);
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorLogAddExp<T>(Tensor<T> a, Tensor<T> b)
    {
        var lazy = TryRecordLazyBinary("TensorLogAddExp", a, b,
            eng => eng.TensorLogAddExp(a, b), BackwardFunctions<T>.LogAddExpBackward);
        if (lazy != null) return lazy;
        var ops = MathHelper.GetNumericOperations<T>();
        var result = ElementwiseBinaryFast(a, b, ParityBinaryFastKind.LogAddExp, (av, bv) =>
        {
            var larger = ops.GreaterThan(av, bv) ? av : bv;
            var smaller = ops.GreaterThan(av, bv) ? bv : av;
            var diff = ops.Subtract(smaller, larger);
            var expDiff = ops.Exp(diff);
            return ops.Add(larger, ops.Log(ops.Add(ops.One, expDiff)));
        }, "TensorLogAddExp");
        DifferentiableOps.RecordBinary("TensorLogAddExp", result, a, b, BackwardFunctions<T>.LogAddExpBackward);
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorLogAddExp2<T>(Tensor<T> a, Tensor<T> b)
    {
        var lazy = TryRecordLazyBinary("TensorLogAddExp2", a, b,
            eng => eng.TensorLogAddExp2(a, b), BackwardFunctions<T>.LogAddExp2Backward);
        if (lazy != null) return lazy;
        var ops = MathHelper.GetNumericOperations<T>();
        var ln2 = ops.FromDouble(System.Math.Log(2.0));
        var result = ElementwiseBinaryFast(a, b, ParityBinaryFastKind.LogAddExp2, (av, bv) =>
        {
            var larger = ops.GreaterThan(av, bv) ? av : bv;
            var smaller = ops.GreaterThan(av, bv) ? bv : av;
            var diff = ops.Subtract(smaller, larger);
            var pow2 = ops.Exp(ops.Multiply(diff, ln2));
            var log1p = ops.Log(ops.Add(ops.One, pow2));
            return ops.Add(larger, ops.Divide(log1p, ln2));
        }, "TensorLogAddExp2");
        DifferentiableOps.RecordBinary("TensorLogAddExp2", result, a, b, BackwardFunctions<T>.LogAddExp2Backward);
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorLdexp<T>(Tensor<T> x, Tensor<int> exp)
    {
        if (TryRecordCompiledOp("TensorLdexp", new Tensor<T>?[] { x }, e => e.TensorLdexp(x, exp), out var compiledNode))
            return compiledNode;
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);

        if (x == null) throw new ArgumentNullException(nameof(x));
        if (exp == null) throw new ArgumentNullException(nameof(exp));
        if (!x._shape.SequenceEqual(exp._shape))
            throw new ArgumentException("Ldexp requires matching shapes");
        var ops = MathHelper.GetNumericOperations<T>();
        if (!x.IsContiguous) x = x.Contiguous();
        if (!exp.IsContiguous) exp = exp.Contiguous();
        using var srcLease = x.Lease();
        var src = srcLease.Span;
        using var eLease = exp.Lease();
        var e = eLease.Span;
        var result = AutoTensorCache.RentOrAllocate<T>(x._shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        for (int i = 0; i < src.Length; i++)
        {
            // ldexp(x, n) = x · 2ⁿ. Computing as `Math.Pow(2, n) * x` (the
            // previous body) loses correctness when n exceeds the float
            // exponent range BUT x compensates with a small magnitude: e.g.
            // ldexp(1e-30, 130) is 1.07e9 (finite), but Math.Pow(2.0, 130)
            // overflows the float→+Inf cast and then Inf*1e-30 = +Inf, so
            // the CPU returned +Inf where the GPU's ldexpf returned the
            // correct finite value (GpuCpuAutoDifferential parity bug).
            dst[i] = ops.FromDouble(LdexpScalar(ops.ToDouble(src[i]), e[i]));
        }
        DifferentiableOps.RecordUnary("TensorLdexp", result, x,
            BackwardFunctions<T>.LdexpBackward, new object[] { exp });
        return result;
    }

    /// <summary>
    /// ldexp(x, n) = x · 2ⁿ, computed without a (Math.Pow(2,n) → cast → multiply)
    /// intermediate that overflows independently of x's magnitude.
    /// Uses <see cref="System.Math.ScaleB(double,int)"/> on net6+ (direct exponent
    /// biasing) and a chunked-shift fallback on net471 (where ScaleB is unavailable):
    /// step n in increments of ±1023 so each individual multiply by 2¹⁰²³ stays
    /// inside the double range, then a final multiply for the remainder.
    /// </summary>
    [MethodImpl(Hot)]
    private static double LdexpScalar(double x, int n)
    {
#if NET6_0_OR_GREATER
        return System.Math.ScaleB(x, n);
#else
        if (x == 0.0 || double.IsNaN(x) || double.IsInfinity(x) || n == 0) return x;
        // Iteratively multiply by 2¹⁰²³ (≈8.99e307, just under double.MaxValue)
        // until the remaining n is within [-1023, 1023]. This avoids
        // Math.Pow(2.0, n) overflowing when n alone is too large.
        const double Pow2_1023 = 8.98846567431158e307;       // 2^1023
        const double Pow2_minus1022 = 2.2250738585072014e-308; // 2^-1022 (smallest normal)
        double r = x;
        while (n > 1023) { r *= Pow2_1023; n -= 1023; }
        while (n < -1022) { r *= Pow2_minus1022; n += 1022; }
        if (n != 0) r *= System.Math.Pow(2.0, n);   // n now in [-1022, 1023], safe
        return r;
#endif
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorNextAfter<T>(Tensor<T> a, Tensor<T> b)
    {
        // Bit-level next-after. We dispatch on typeof(T) so fp32 stays in fp32
        // (avoids the trap where "next after 1.0 toward 2.0" in fp64 rounds
        // straight back to 1.0f when cast through T=float).
        var lazy = TryRecordLazyBinary("TensorNextAfter", a, b,
            eng => eng.TensorNextAfter(a, b), BackwardFunctions<T>.NextAfterBackward);
        if (lazy != null) return lazy;
        var result = ElementwiseBinary(a, b, (av, bv) => NextAfterDispatch(av, bv), "TensorNextAfter");
        // This op alone among the ElementwiseBinary family returned its result without recording
        // (its siblings — TensorHypot, TensorLogAddExp, TensorXlogy, … — all wrap the helper with a
        // RecordBinary call), so it produced no gradient despite being classified differentiable.
        DifferentiableOps.RecordBinary("TensorNextAfter", result, a, b,
            BackwardFunctions<T>.NextAfterBackward);
        return result;
    }

    private static T NextAfterDispatch<T>(T av, T bv)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        if (typeof(T) == typeof(float))
        {
            // Convert.ToSingle handles the generic-to-numeric path via
            // IConvertible without tripping nullable-reference warnings.
            float af = System.Convert.ToSingle(av);
            float bf = System.Convert.ToSingle(bv);
            return ops.FromDouble(NextAfterFloat(af, bf));
        }
        if (typeof(T) == typeof(double))
        {
            double ad = System.Convert.ToDouble(av);
            double bd = System.Convert.ToDouble(bv);
            return ops.FromDouble(NextAfterDouble(ad, bd));
        }
        // Integer / decimal / complex: no meaningful ulp; return b.
        return bv;
    }

    private static float NextAfterFloat(float a, float b)
    {
        if (a == b) return b;
        if (float.IsNaN(a) || float.IsNaN(b)) return float.NaN;
        // Reinterpret as int32 via unsafe cast (net471-compatible without
        // BitConverter.SingleToInt32Bits).
        unsafe
        {
            int bits = *(int*)&a;
            bits += (a < b) ? (a >= 0 ? 1 : -1) : (a >= 0 ? -1 : 1);
            return *(float*)&bits;
        }
    }

    private static double NextAfterDouble(double a, double b)
    {
        if (a == b) return b;
        if (double.IsNaN(a) || double.IsNaN(b)) return double.NaN;
        long bits = System.BitConverter.DoubleToInt64Bits(a);
        bits += (a < b) ? (a >= 0 ? 1 : -1) : (a >= 0 ? -1 : 1);
        return System.BitConverter.Int64BitsToDouble(bits);
    }

    /// <inheritdoc/>
    [MethodImpl(Hot)]
    public virtual Tensor<T> TensorPut<T>(Tensor<T> tensor, Tensor<int> indices, Tensor<T> source)
    {
        if (TryRecordCompiledOp("TensorPut", new Tensor<T>?[] { tensor, source }, e => e.TensorPut(tensor, indices, source), out var compiledNode))
            return compiledNode;
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);

        // Flat-indexed scatter. Inverse of Take: tensor[indices.flatten()] = source.
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (indices == null) throw new ArgumentNullException(nameof(indices));
        if (source == null) throw new ArgumentNullException(nameof(source));
        if (indices.Length != source.Length)
            throw new ArgumentException("indices and source must have the same element count");

        // #257: preserve the user-facing ref before .Contiguous() discards GradFn.
        var putTensorOrig = tensor;
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        var result = (Tensor<T>)tensor.Clone();
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        using var idxLease = indices.Lease();
        var idx = idxLease.Span;
        using var srcLease = source.Lease();
        var src = srcLease.Span;
        int total = dst.Length;
        for (int i = 0; i < idx.Length; i++)
        {
            int pos = idx[i];
            if (pos < 0 || pos >= total)
                throw new IndexOutOfRangeException(
                    $"indices[{i}]={pos} out of range for flattened length {total}");
            dst[pos] = src[i];
        }

        // Tape registration — recorded nothing. The index list is snapshotted so the backward can
        // resolve last-write-wins for duplicate indices without re-reading a mutable tensor.
        DifferentiableOps.RecordBinary(
            "TensorPut", result, putTensorOrig, source,
            BackwardFunctions<T>.PutBackward,
            savedState: new object[] { indices.ReadFlattened().ToArray() });
        return result;
    }

    // ==================================================================
    // Special math
    // ==================================================================

    /// <inheritdoc/>
    public virtual Tensor<T> TensorErfc<T>(Tensor<T> tensor)
    {
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (GraphMode.IsActive && GraphMode.Current is { } scope)
        {
            return scope.RecordUnary(LazyNodeType.Custom, "TensorErfc", tensor, (int[])tensor._shape.Clone(),
                (engine, output) =>
                {
                    if (engine.Unwrap().GetType() == typeof(CpuEngine) && !tensor.IsSparse && !output.IsSparse
                        && tensor.IsContiguous && output.IsContiguous && tensor.Length == output.Length
                        && !ReferenceEquals(tensor.StorageIdentity, output.StorageIdentity))
                    {
                        ErfcInto(tensor, output);
                        return;
                    }
                    var computed = engine.TensorErfc(tensor);
                    DirectGpuTensorEngine.CopyResultInto(engine, computed, output);
                }, BackwardFunctions<T>.ErfcBackward);
        }
        Tensor<T> result;
        if (tensor.IsSparse)
            result = ElementwiseUnary(tensor, MathHelper.Erfc, "TensorErfc");
        else
        {
            var source = tensor.IsContiguous ? tensor : tensor.Contiguous();
            result = AutoTensorCache.RentOrAllocate<T>(tensor._shape);
            ErfcInto(source, result);
        }
        DifferentiableOps.RecordUnary("TensorErfc", result, tensor, BackwardFunctions<T>.ErfcBackward);
        return result;
    }

    private static void ErfcInto<T>(Tensor<T> input, Tensor<T> output)
    {
        using var keepInput = new KeepAliveScope(input);
        using var keepOutput = new KeepAliveScope(output);
        var src = input.ReadOnlyDataUnmarked;
        var dst = output.DataUnmarked;
        int chunks = ElementwiseChunks(src.Length);
        if (chunks == 1)
            ErfcRange(src.Span, dst.Span);
        else
        {
            CpuParallelSettings.ParallelForOrSerial(0, chunks, src.Length, chunk =>
            {
                int start = (int)((long)src.Length * chunk / chunks);
                int end = (int)((long)src.Length * (chunk + 1) / chunks);
                ErfcRange(src.Span.Slice(start, end - start), dst.Span.Slice(start, end - start));
            });
        }
        output.IncrementVersion();
    }

    private static void ErfcRange<T>(ReadOnlySpan<T> src, Span<T> dst)
    {
        if (typeof(T) == typeof(float))
        {
            ref float sRef = ref Unsafe.As<T, float>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(src));
            ref float dRef = ref Unsafe.As<T, float>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(dst));
            int len = src.Length;
            int i = 0;
            for (; i < len; i++)
                Unsafe.Add(ref dRef, i) = (float)ErrorFunction.Erfc(Unsafe.Add(ref sRef, i));
        }
        else if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(src));
            ref double dRef = ref Unsafe.As<T, double>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(dst));
            for (int i = 0; i < src.Length; i++)
                Unsafe.Add(ref dRef, i) = ErrorFunction.Erfc(Unsafe.Add(ref sRef, i));
        }
        else
        {
            for (int i = 0; i < src.Length; i++)
                dst[i] = MathHelper.Erfc(src[i]);
        }
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorXlogy<T>(Tensor<T> x, Tensor<T> y)
    {
        var lazy = TryRecordLazyBinary("TensorXlogy", x, y,
            eng => eng.TensorXlogy(x, y), BackwardFunctions<T>.XlogyBackward);
        if (lazy != null) return lazy;
        var ops = MathHelper.GetNumericOperations<T>();
        var result = ElementwiseBinaryFast(x, y, ParityBinaryFastKind.Xlogy,
            (xv, yv) => ops.Equals(xv, ops.Zero) ? ops.Zero : ops.Multiply(xv, ops.Log(yv)), "TensorXlogy");
        DifferentiableOps.RecordBinary("TensorXlogy", result, x, y, BackwardFunctions<T>.XlogyBackward);
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorXlog1py<T>(Tensor<T> x, Tensor<T> y)
    {
        var lazy = TryRecordLazyBinary("TensorXlog1py", x, y,
            eng => eng.TensorXlog1py(x, y), BackwardFunctions<T>.Xlog1pyBackward);
        if (lazy != null) return lazy;
        var ops = MathHelper.GetNumericOperations<T>();
        var result = ElementwiseBinaryFast(x, y, ParityBinaryFastKind.Xlog1py,
            (xv, yv) => ops.Equals(xv, ops.Zero) ? ops.Zero : ops.Multiply(xv, ops.Log(ops.Add(ops.One, yv))), "TensorXlog1py");
        DifferentiableOps.RecordBinary("TensorXlog1py", result, x, y, BackwardFunctions<T>.Xlog1pyBackward);
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorLgamma<T>(Tensor<T> tensor)
    {
        var lazy = TryRecordLazyUnary("TensorLgamma", tensor,
            eng => eng.TensorLgamma(tensor), BackwardFunctions<T>.LgammaBackward);
        if (lazy != null) return lazy;
        var result = ElementwiseUnary(tensor, x => {
            var ops = MathHelper.GetNumericOperations<T>();
            return ops.Log(ops.Abs(MathHelper.Gamma(x)));
        }, "TensorLgamma");
        DifferentiableOps.RecordUnary("TensorLgamma", result, tensor, BackwardFunctions<T>.LgammaBackward);
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorPolygamma<T>(int n, Tensor<T> tensor)
    {
        if (TryRecordCompiledOp("TensorPolygamma", new Tensor<T>?[] { tensor }, e => e.TensorPolygamma(n, tensor), out var compiledNode))
            return compiledNode;
        if (n < 0) throw new ArgumentOutOfRangeException(nameof(n), "Polygamma order must be >= 0");
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(
                new[] { tensor }, engine => engine.TensorPolygamma(n, tensor));
        if (n == 0) return TensorDigamma(tensor);

        var result = ElementwiseUnary(tensor, x => {
            var ops = MathHelper.GetNumericOperations<T>();
            double xd = System.Convert.ToDouble(x, System.Globalization.CultureInfo.InvariantCulture);
            return ops.FromDouble(PolygammaScalar(n, xd));
        }, "TensorPolygamma");

        DifferentiableOps.RecordUnary(
            "TensorPolygamma", result, tensor, BackwardFunctions<T>.PolygammaBackward,
            savedState: new object[] { n });
        return result;
    }

    /// <summary>
    /// Scalar polygamma for arbitrary order n ≥ 1. Uses shift-up recurrence to
    /// push the argument into the stable asymptotic regime, then sums the
    /// general asymptotic series in terms of Bernoulli numbers:
    /// <para>
    ///   ψ^(n)(x) = (-1)^(n+1) · [ (n-1)!/x^n + n!/(2 x^(n+1))
    ///                             + Σ_{k≥1} B_{2k} · (2k+n-1)!/(2k)! / x^(2k+n) ]
    /// </para>
    /// </summary>
    [MethodImpl(Hot)]
    private static double PolygammaScalar(int n, double x)
    {
        // For non-positive integer arguments polygamma has poles at x = 0, -1, -2, ...
        if (x <= 0.0 && x == System.Math.Floor(x))
            return double.PositiveInfinity;

        // Reflection for x < 0.5 to put x in the forward-recurrence-friendly region.
        // PyTorch uses the same split; the reflection uses higher-order cotangent
        // derivatives, which cost more than a handful of recurrence steps, so we
        // prefer to just recurrence-up for x < shift threshold.
        double recurrence = 0.0;
        double xd = x;
        int signN = (n & 1) == 1 ? 1 : -1;  // (-1)^(n+1)

        // Shift up until xd ≥ 10 so the asymptotic tail converges in ≤ 8 terms.
        while (xd < 10.0)
        {
            // ψ^(n)(x) = ψ^(n)(x+1) + (-1)^n · n! / x^(n+1)
            // Accumulate -(-1)^n · n! / x^(n+1) in `recurrence` so that
            // result = recurrence + asymptotic(xd_shifted).
            recurrence += signN * System.Math.Exp(FactorialLogD(n) - (n + 1) * System.Math.Log(xd));
            xd += 1.0;
        }

        // Asymptotic:  ψ^(n)(xd) = (-1)^(n+1) · [ (n-1)!/xd^n + n!/(2·xd^(n+1)) + Σ ... ]
        double lnX = System.Math.Log(xd);
        double leading = System.Math.Exp(FactorialLogD(n - 1) - n * lnX);
        double half    = 0.5 * System.Math.Exp(FactorialLogD(n) - (n + 1) * lnX);
        double asympt = leading + half;

        // B_{2k} (Bernoulli), k = 1..8 — sufficient for xd ≥ 10, n ≤ ~20.
        // B_2 = 1/6, B_4 = -1/30, B_6 = 1/42, B_8 = -1/30, B_10 = 5/66,
        // B_12 = -691/2730, B_14 = 7/6, B_16 = -3617/510.
        double[] b2k = { 1.0/6.0, -1.0/30.0, 1.0/42.0, -1.0/30.0,
                         5.0/66.0, -691.0/2730.0, 7.0/6.0, -3617.0/510.0 };
        double invX2 = 1.0 / (xd * xd);
        double xPow = 1.0 / System.Math.Pow(xd, n);  // xd^-n
        for (int k = 1; k <= 8; k++)
        {
            // term = B_{2k} · (2k+n-1)! / (2k)! · xd^-(2k+n)
            xPow *= invX2;  // xd^-(n+2k)
            double logTerm = FactorialLogD(2 * k + n - 1) - FactorialLogD(2 * k);
            double term = b2k[k - 1] * System.Math.Exp(logTerm) * xPow;
            asympt += term;
            if (System.Math.Abs(term) < 1e-16 * System.Math.Abs(asympt)) break;
        }

        return recurrence + signN * asympt;
    }

    /// <summary>Natural log of k! via lgamma(k+1). Safe for k up to 170.</summary>
    [MethodImpl(Hot)]
    private static double FactorialLogD(int k)
    {
        if (k <= 1) return 0.0;
        // Direct log-sum for small k; Stirling for larger. Use MathHelper.Gamma
        // would overflow for k > 170 so we take logs all the way through.
        double s = 0.0;
        for (int i = 2; i <= k; i++) s += System.Math.Log(i);
        return s;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorErfinv<T>(Tensor<T> tensor)
    {
        var lazy = TryRecordLazyUnary("TensorErfinv", tensor,
            eng => eng.TensorErfinv(tensor), BackwardFunctions<T>.ErfinvBackward);
        if (lazy != null) return lazy;
        var ops = MathHelper.GetNumericOperations<T>();
        // torch.erfinv: +-inf at +-1, NaN outside [-1, 1] (and for NaN input).
        var result = ElementwiseUnary(tensor, x => ops.FromDouble(SpecialFunctions.ErfInv(ops.ToDouble(x))), "TensorErfinv");
        DifferentiableOps.RecordUnary("TensorErfinv", result, tensor, BackwardFunctions<T>.ErfinvBackward);
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorI0<T>(Tensor<T> tensor)
    {
        var lazy = TryRecordLazyUnary("TensorI0", tensor,
            eng => eng.TensorI0(tensor), BackwardFunctions<T>.I0Backward);
        if (lazy != null) return lazy;
        var ops = MathHelper.GetNumericOperations<T>();
        var result = ElementwiseUnary(tensor, x => ops.FromDouble(SpecialFunctions.BesselI(0, ops.ToDouble(x))), "TensorI0");
        DifferentiableOps.RecordUnary("TensorI0", result, tensor, BackwardFunctions<T>.I0Backward);
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorI1<T>(Tensor<T> tensor)
    {
        var lazy = TryRecordLazyUnary("TensorI1", tensor,
            eng => eng.TensorI1(tensor), BackwardFunctions<T>.I1Backward);
        if (lazy != null) return lazy;
        var ops = MathHelper.GetNumericOperations<T>();
        var result = ElementwiseUnary(tensor, x => ops.FromDouble(SpecialFunctions.BesselI(1, ops.ToDouble(x))), "TensorI1");
        DifferentiableOps.RecordUnary("TensorI1", result, tensor, BackwardFunctions<T>.I1Backward);
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorI0e<T>(Tensor<T> tensor)
    {
        var lazy = TryRecordLazyUnary("TensorI0e", tensor,
            eng => eng.TensorI0e(tensor), BackwardFunctions<T>.I0eBackward);
        if (lazy != null) return lazy;
        var ops = MathHelper.GetNumericOperations<T>();
        var result = ElementwiseUnary(tensor, x => ops.FromDouble(SpecialFunctions.BesselIScaled(0, ops.ToDouble(x))), "TensorI0e");
        DifferentiableOps.RecordUnary("TensorI0e", result, tensor, BackwardFunctions<T>.I0eBackward);
        return result;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorI1e<T>(Tensor<T> tensor)
    {
        var lazy = TryRecordLazyUnary("TensorI1e", tensor,
            eng => eng.TensorI1e(tensor), BackwardFunctions<T>.I1eBackward);
        if (lazy != null) return lazy;
        var ops = MathHelper.GetNumericOperations<T>();
        var result = ElementwiseUnary(tensor, x => ops.FromDouble(SpecialFunctions.BesselIScaled(1, ops.ToDouble(x))), "TensorI1e");
        DifferentiableOps.RecordUnary("TensorI1e", result, tensor, BackwardFunctions<T>.I1eBackward);
        return result;
    }

    /// <inheritdoc/>
    public virtual (Tensor<T> Mantissa, Tensor<int> Exponent) TensorFrexp<T>(Tensor<T> tensor)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HeterogeneousOutput);
        var ops = MathHelper.GetNumericOperations<T>();
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        using var srcLease = tensor.Lease();
        var src = srcLease.Span;
        var mant = AutoTensorCache.RentOrAllocate<T>(tensor._shape);
        var exp = new Tensor<int>(tensor._shape);
        using var mdstLease = mant.LeaseWritable();
        var mdst = mdstLease.Span;
        using var edstLease = exp.LeaseWritable();
        var edst = edstLease.Span;
        for (int i = 0; i < src.Length; i++)
        {
            double xd = System.Convert.ToDouble(src[i], System.Globalization.CultureInfo.InvariantCulture);
            if (xd == 0.0)
            {
                mdst[i] = ops.Zero;
                edst[i] = 0;
                continue;
            }
            // frexp preserves non-finite values and reports no meaningful exponent. Without
            // this guard +Infinity reached the normalization loop below and never terminated.
            if (System.Double.IsNaN(xd) || System.Double.IsInfinity(xd))
            {
                mdst[i] = src[i];
                edst[i] = 0;
                continue;
            }
            int e = (int)System.Math.Floor(System.Math.Log(System.Math.Abs(xd), 2.0)) + 1;
            double m = xd * System.Math.Pow(2.0, -e);
            // Normalise into [0.5, 1) — adjust by one step if floating error
            // pushes us to the edge.
            while (System.Math.Abs(m) >= 1.0) { m *= 0.5; e++; }
            while (System.Math.Abs(m) < 0.5) { m *= 2.0; e--; }
            mdst[i] = ops.FromDouble(m);
            edst[i] = e;
        }
        return (mant, exp);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorDigamma<T>(Tensor<T> tensor)
    {
        if (TryRecordCompiledOp("TensorDigamma", new Tensor<T>?[] { tensor }, e => e.TensorDigamma(tensor), out var compiledNode))
            return compiledNode;
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (GraphMode.IsInferenceTrace)
            return CaptureInferenceKernel(new[] { tensor }, engine => engine.TensorDigamma(tensor));

        var result = ElementwiseUnary(tensor, x => {
            var ops = MathHelper.GetNumericOperations<T>();
            double xd = ToDoubleSafe(x);
            double acc = 0;
            while (xd < 10.0)
            {
                acc -= 1.0 / xd;
                xd += 1.0;
            }
            double xinv = 1.0 / xd;
            double xinv2 = xinv * xinv;
            acc += System.Math.Log(xd) - 0.5 * xinv
                     - xinv2 * (1.0 / 12.0 - xinv2 * (1.0 / 120.0 - xinv2 * (1.0 / 252.0 - xinv2 * (1.0 / 240.0
                         - xinv2 * (1.0 / 132.0 - xinv2 * (691.0 / 32760.0 - xinv2 / 12.0))))));
            return ops.FromDouble(acc);
        }, "TensorDigamma");
        DifferentiableOps.RecordUnary("TensorDigamma", result, tensor, BackwardFunctions<T>.DigammaBackward);
        return result;
    }

    private static double ToDoubleSafe<T>(T value)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        // Common numeric types (float, double, decimal) go cleanly through
        // Convert. For complex this is best-effort.
        return System.Convert.ToDouble(value, System.Globalization.CultureInfo.InvariantCulture);
    }

    // ==================================================================
    // Helpers
    // ==================================================================

    [MethodImpl(Hot)]
    internal static int[] ComputeRowMajorStrides(int[] shape)
    {
        var strides = new int[shape.Length];
        int acc = 1;
        for (int i = shape.Length - 1; i >= 0; i--)
        {
            strides[i] = acc;
            acc *= shape[i];
        }
        return strides;
    }

    private enum CumulativeRule { Product, Maximum, Minimum }

    [MethodImpl(Hot)]
    private Tensor<T> CumulativeAlongAxis<T>(
        Tensor<T> tensor,
        int axis,
        CumulativeRule rule,
        string opName,
        BackwardFunction<T> backward)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        int rank = tensor.Rank;
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank) throw new ArgumentOutOfRangeException(nameof(axis));

        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        using var srcLease = tensor.Lease();
        var src = srcLease.Span;
        var shape = tensor._shape;
        var result = AutoTensorCache.RentOrAllocate<T>(shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;

        int axisLen = shape[axis];
        int outerSize = 1; for (int k = 0; k < axis; k++) outerSize *= shape[k];
        int innerSize = 1; for (int k = axis + 1; k < rank; k++) innerSize *= shape[k];
        var ops = MathHelper.GetNumericOperations<T>();

        // The first values start the run; every later value combines with the one innerSize places before it.
        for (int outer = 0; outer < outerSize && axisLen > 0; outer++)
        {
            int start = outer * axisLen * innerSize, end = start + axisLen * innerSize;
            src.Slice(start, innerSize).CopyTo(dst.Slice(start, innerSize));
            for (int pos = start + innerSize; pos < end; pos++)
            {
                T acc = dst[pos - innerSize], x = src[pos];
                dst[pos] = rule switch
                {
                    CumulativeRule.Product => ScalarOps.Multiply(ops, acc, x),
                    CumulativeRule.Maximum => ScalarOps.Greater(ops, x, acc) ? x : acc,
                    _ => ScalarOps.Less(ops, x, acc) ? x : acc,
                };
            }
        }

        DifferentiableOps.RecordUnary(
            opName, result, tensor,
            backward,
            savedState: new object[] { axis });
        return result;
    }

    /// <summary>
    /// Validates that <paramref name="bounds"/> can broadcast against
    /// <paramref name="target"/> (NumPy / PyTorch semantics) and returns the
    /// per-axis stride vector (in <paramref name="target"/>'s row-major
    /// order) to convert a target index to a bounds flat index. Returns null
    /// when the shapes match exactly (linear index works verbatim).
    /// Throws when they can't broadcast.
    /// </summary>
    [MethodImpl(Hot)]
    private static int[]? ValidateAndComputeClampBroadcastStrides(int[] target, int[]? bounds)
    {
        if (bounds == null) return null;
        if (target.SequenceEqual(bounds)) return null;

        int tr = target.Length, br = bounds.Length;
        if (br > tr)
            throw new ArgumentException(
                $"clamp bounds shape [{string.Join(",", bounds)}] has higher rank than tensor [{string.Join(",", target)}]");

        // Right-align shapes: walk from the trailing axis back.  Each axis
        // must be 1 or equal to the target axis size.
        var strides = new int[tr];
        int bStride = 1;
        for (int k = tr - 1; k >= 0; k--)
        {
            int boundsAxis = k - (tr - br);        // index into bounds, or -1 if padded
            int boundsDim = boundsAxis >= 0 ? bounds[boundsAxis] : 1;
            if (boundsDim != 1 && boundsDim != target[k])
                throw new ArgumentException(
                    $"clamp bounds shape [{string.Join(",", bounds)}] not broadcastable against tensor [{string.Join(",", target)}]");
            // Stride is 0 when broadcasting (dim size 1 in bounds), else the
            // physical stride of that axis in the bounds' contiguous layout.
            strides[k] = boundsDim == 1 ? 0 : bStride;
            if (boundsDim != 1) bStride *= boundsDim;
        }
        return strides;
    }

    /// <summary>Flat-index lookup into a broadcast-strided bounds tensor.</summary>
    [MethodImpl(Hot)]
    private static int BroadcastLookup(int[] idx, int[] strides)
    {
        int pos = 0;
        for (int k = 0; k < idx.Length; k++) pos += idx[k] * strides[k];
        return pos;
    }

    [MethodImpl(Hot)]
    private static Tensor<T> ElementwiseUnary<T>(
        Tensor<T> tensor, Func<T, T> f, string opName)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();
        using var srcLease = tensor.Lease();
        var src = srcLease.Span;
        var result = AutoTensorCache.RentOrAllocate<T>(tensor._shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        for (int i = 0; i < src.Length; i++) dst[i] = f(src[i]);
        return result;
    }

    /// <summary>
    /// LazyTensorScope capture helper for unary element-wise parity-210 ops.
    /// Returns null if graph mode is not active; callers fall through to the
    /// eager implementation when null is returned.
    /// </summary>
    private static Tensor<T>? TryRecordLazyUnary<T>(
        string opName, Tensor<T> input, Func<IEngine, Tensor<T>> execute,
        BackwardFunction<T>? backward = null, object[]? savedState = null)
    {
        if (!GraphMode.IsActive) return null;
        var scope = GraphMode.Current;
        if (scope == null) return null;
        return scope.RecordUnary(LazyNodeType.Custom, opName, input, (int[])input._shape.Clone(),
            (eng, output) => { var r = execute(eng); AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output); },
            backward, savedState);
    }

    /// <summary>
    /// LazyTensorScope capture helper for binary element-wise parity-210 ops.
    /// Output shape is inferred from operand a (callers ensure a and b broadcast
    /// to a.Shape).  Returns null when graph mode is not active.
    /// </summary>
    private static Tensor<T>? TryRecordLazyBinary<T>(
        string opName, Tensor<T> a, Tensor<T> b, Func<IEngine, Tensor<T>> execute,
        BackwardFunction<T>? backward = null, object[]? savedState = null)
    {
        if (!GraphMode.IsActive) return null;
        var scope = GraphMode.Current;
        if (scope == null) return null;
        return scope.RecordBinary(LazyNodeType.Custom, opName, a, b, (int[])a._shape.Clone(),
            (eng, output) => { var r = execute(eng); AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output); },
            backward, savedState);
    }

    private enum ParityBinaryFastKind : byte
    {
        Hypot,
        Copysign,
        Fmod,
        Remainder,
        LogAddExp,
        LogAddExp2,
        Xlogy,
        Xlog1py
    }

    [MethodImpl(Hot)]
    private static unsafe Tensor<T> ElementwiseBinaryFast<T>(
        Tensor<T> a, Tensor<T> b, ParityBinaryFastKind kind, Func<T, T, T> fallback, string opName)
    {
        if (a == null) throw new ArgumentNullException(nameof(a));
        if (b == null) throw new ArgumentNullException(nameof(b));
        if (!a._shape.SequenceEqual(b._shape))
            throw new ArgumentException(
                $"{opName}: shape mismatch [{string.Join(", ", a._shape)}] vs [{string.Join(", ", b._shape)}]");
        if (!a.IsContiguous) a = a.Contiguous();
        if (!b.IsContiguous) b = b.Contiguous();

        var result = AutoTensorCache.RentOrAllocate<T>(a._shape);
        int len = a.Length;
        if (len == 0) return result;

        if (typeof(T) == typeof(float))
        {
            using var aLease = a.Lease();
            using var bLease = b.Lease();
            using var dstLease = result.LeaseWritable();
            fixed (float* aPtr = &Unsafe.As<T, float>(ref MemoryMarshal.GetReference(aLease.Span)))
            fixed (float* bPtr = &Unsafe.As<T, float>(ref MemoryMarshal.GetReference(bLease.Span)))
            fixed (float* dstPtr = &Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstLease.Span)))
            {
                int parallelThreshold = (kind == ParityBinaryFastKind.LogAddExp
                    || kind == ParityBinaryFastKind.LogAddExp2
                    || kind == ParityBinaryFastKind.Xlogy
                    || kind == ParityBinaryFastKind.Xlog1py) ? 4096 : 16384;
                if (len >= parallelThreshold)
                {
                    const int chunkSize = 4096;
                    int chunks = (len + chunkSize - 1) / chunkSize;
                    nint aAddr = (nint)aPtr;
                    nint bAddr = (nint)bPtr;
                    nint dAddr = (nint)dstPtr;
                    CpuParallelSettings.ParallelForOrSerial(0, chunks, len, c =>
                    {
                        int start = c * chunkSize;
                        int count = Math.Min(chunkSize, len - start);
                        DispatchParityBinaryFloat(kind, (float*)aAddr + start, (float*)bAddr + start, (float*)dAddr + start, count);
                    });
                }
                else
                {
                    DispatchParityBinaryFloat(kind, aPtr, bPtr, dstPtr, len);
                }
            }
            return result;
        }

        if (typeof(T) == typeof(double))
        {
            using var aLease = a.Lease();
            using var bLease = b.Lease();
            using var dstLease = result.LeaseWritable();
            fixed (double* aPtr = &Unsafe.As<T, double>(ref MemoryMarshal.GetReference(aLease.Span)))
            fixed (double* bPtr = &Unsafe.As<T, double>(ref MemoryMarshal.GetReference(bLease.Span)))
            fixed (double* dstPtr = &Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstLease.Span)))
            {
                int parallelThreshold = (kind == ParityBinaryFastKind.LogAddExp
                    || kind == ParityBinaryFastKind.LogAddExp2
                    || kind == ParityBinaryFastKind.Xlogy
                    || kind == ParityBinaryFastKind.Xlog1py) ? 4096 : 16384;
                if (len >= parallelThreshold)
                {
                    const int chunkSize = 4096;
                    int chunks = (len + chunkSize - 1) / chunkSize;
                    nint aAddr = (nint)aPtr;
                    nint bAddr = (nint)bPtr;
                    nint dAddr = (nint)dstPtr;
                    CpuParallelSettings.ParallelForOrSerial(0, chunks, len, c =>
                    {
                        int start = c * chunkSize;
                        int count = Math.Min(chunkSize, len - start);
                        DispatchParityBinaryDouble(kind, (double*)aAddr + start, (double*)bAddr + start, (double*)dAddr + start, count);
                    });
                }
                else
                {
                    DispatchParityBinaryDouble(kind, aPtr, bPtr, dstPtr, len);
                }
            }
            return result;
        }

        using var avLease = a.Lease();
        var av = avLease.Span;
        using var bvLease = b.Lease();
        var bv = bvLease.Span;
        using var dLease = result.LeaseWritable();
        var dst = dLease.Span;
        for (int i = 0; i < av.Length; i++) dst[i] = fallback(av[i], bv[i]);
        return result;
    }

    [MethodImpl(Hot)]
    private static unsafe void DispatchParityBinaryFloat(
        ParityBinaryFastKind kind,
        [ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* dst, int count)
    {
        int i = 0;
        switch (kind)
        {
            case ParityBinaryFastKind.Hypot:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    for (; i + 32 <= count; i += 32)
                    {
                        var a0 = Avx.LoadVector256(a + i);
                        var b0 = Avx.LoadVector256(b + i);
                        var a1 = Avx.LoadVector256(a + i + 8);
                        var b1 = Avx.LoadVector256(b + i + 8);
                        var a2 = Avx.LoadVector256(a + i + 16);
                        var b2 = Avx.LoadVector256(b + i + 16);
                        var a3 = Avx.LoadVector256(a + i + 24);
                        var b3 = Avx.LoadVector256(b + i + 24);
                        Avx.Store(dst + i, Avx.Sqrt(Avx.Add(Avx.Multiply(a0, a0), Avx.Multiply(b0, b0))));
                        Avx.Store(dst + i + 8, Avx.Sqrt(Avx.Add(Avx.Multiply(a1, a1), Avx.Multiply(b1, b1))));
                        Avx.Store(dst + i + 16, Avx.Sqrt(Avx.Add(Avx.Multiply(a2, a2), Avx.Multiply(b2, b2))));
                        Avx.Store(dst + i + 24, Avx.Sqrt(Avx.Add(Avx.Multiply(a3, a3), Avx.Multiply(b3, b3))));
                    }
                    for (; i + 8 <= count; i += 8)
                    {
                        var va = Avx.LoadVector256(a + i);
                        var vb = Avx.LoadVector256(b + i);
                        Avx.Store(dst + i, Avx.Sqrt(Avx.Add(Avx.Multiply(va, va), Avx.Multiply(vb, vb))));
                    }
                }
                if (Sse.IsSupported)
                {
                    for (; i + 4 <= count; i += 4)
                    {
                        var va = Sse.LoadVector128(a + i);
                        var vb = Sse.LoadVector128(b + i);
                        Sse.Store(dst + i, Sse.Sqrt(Sse.Add(Sse.Multiply(va, va), Sse.Multiply(vb, vb))));
                    }
                }
#endif
                for (; i < count; i++)
                {
                    float ax = a[i], bx = b[i];
#if NET5_0_OR_GREATER
                    dst[i] = MathF.Sqrt(ax * ax + bx * bx);
#else
                    dst[i] = (float)Math.Sqrt(ax * ax + bx * bx);
#endif
                }
                return;
            }
            case ParityBinaryFastKind.Copysign:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vSignMask = Vector256.Create(-0.0f);
                    for (; i + 32 <= count; i += 32)
                    {
                        Avx.Store(dst + i, Avx.Or(Avx.AndNot(vSignMask, Avx.LoadVector256(a + i)), Avx.And(vSignMask, Avx.LoadVector256(b + i))));
                        Avx.Store(dst + i + 8, Avx.Or(Avx.AndNot(vSignMask, Avx.LoadVector256(a + i + 8)), Avx.And(vSignMask, Avx.LoadVector256(b + i + 8))));
                        Avx.Store(dst + i + 16, Avx.Or(Avx.AndNot(vSignMask, Avx.LoadVector256(a + i + 16)), Avx.And(vSignMask, Avx.LoadVector256(b + i + 16))));
                        Avx.Store(dst + i + 24, Avx.Or(Avx.AndNot(vSignMask, Avx.LoadVector256(a + i + 24)), Avx.And(vSignMask, Avx.LoadVector256(b + i + 24))));
                    }
                    for (; i + 8 <= count; i += 8)
                        Avx.Store(dst + i, Avx.Or(Avx.AndNot(vSignMask, Avx.LoadVector256(a + i)), Avx.And(vSignMask, Avx.LoadVector256(b + i))));
                }
                if (Sse.IsSupported)
                {
                    var vSignMask128 = Vector128.Create(-0.0f);
                    for (; i + 4 <= count; i += 4)
                        Sse.Store(dst + i, Sse.Or(Sse.AndNot(vSignMask128, Sse.LoadVector128(a + i)), Sse.And(vSignMask128, Sse.LoadVector128(b + i))));
                }
#endif
                for (; i < count; i++)
                {
                    int aBits = Unsafe.As<float, int>(ref a[i]);
                    int bBits = Unsafe.As<float, int>(ref b[i]);
                    int rBits = (aBits & 0x7FFFFFFF) | (bBits & unchecked((int)0x80000000));
                    dst[i] = Unsafe.As<int, float>(ref rBits);
                }
                return;
            }
            case ParityBinaryFastKind.Fmod:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vZero = Vector256<float>.Zero;
                    for (; i + 32 <= count; i += 32)
                    {
                        var a0 = Avx.LoadVector256(a + i);
                        var b0 = Avx.LoadVector256(b + i);
                        var a1 = Avx.LoadVector256(a + i + 8);
                        var b1 = Avx.LoadVector256(b + i + 8);
                        var a2 = Avx.LoadVector256(a + i + 16);
                        var b2 = Avx.LoadVector256(b + i + 16);
                        var a3 = Avx.LoadVector256(a + i + 24);
                        var b3 = Avx.LoadVector256(b + i + 24);
                        var r0 = Avx.Subtract(a0, Avx.Multiply(Avx.RoundToZero(Avx.Divide(a0, b0)), b0));
                        var r1 = Avx.Subtract(a1, Avx.Multiply(Avx.RoundToZero(Avx.Divide(a1, b1)), b1));
                        var r2 = Avx.Subtract(a2, Avx.Multiply(Avx.RoundToZero(Avx.Divide(a2, b2)), b2));
                        var r3 = Avx.Subtract(a3, Avx.Multiply(Avx.RoundToZero(Avx.Divide(a3, b3)), b3));
                        Avx.Store(dst + i, Avx.BlendVariable(r0, vZero, Avx.CompareEqual(b0, vZero)));
                        Avx.Store(dst + i + 8, Avx.BlendVariable(r1, vZero, Avx.CompareEqual(b1, vZero)));
                        Avx.Store(dst + i + 16, Avx.BlendVariable(r2, vZero, Avx.CompareEqual(b2, vZero)));
                        Avx.Store(dst + i + 24, Avx.BlendVariable(r3, vZero, Avx.CompareEqual(b3, vZero)));
                    }
                    for (; i + 8 <= count; i += 8)
                    {
                        var va = Avx.LoadVector256(a + i);
                        var vb = Avx.LoadVector256(b + i);
                        var rem = Avx.Subtract(va, Avx.Multiply(Avx.RoundToZero(Avx.Divide(va, vb)), vb));
                        Avx.Store(dst + i, Avx.BlendVariable(rem, vZero, Avx.CompareEqual(vb, vZero)));
                    }
                }
                if (Sse41.IsSupported)
                {
                    var vZero128 = Vector128<float>.Zero;
                    for (; i + 4 <= count; i += 4)
                    {
                        var va = Sse.LoadVector128(a + i);
                        var vb = Sse.LoadVector128(b + i);
                        var rem = Sse.Subtract(va, Sse.Multiply(Sse41.RoundToZero(Sse.Divide(va, vb)), vb));
                        Sse.Store(dst + i, Sse41.BlendVariable(rem, vZero128, Sse.CompareEqual(vb, vZero128)));
                    }
                }
#endif
                for (; i < count; i++)
                {
                    float bx = b[i];
                    if (bx == 0.0f) { dst[i] = 0.0f; continue; }
                    float ax = a[i];
#if NET5_0_OR_GREATER
                    dst[i] = ax - MathF.Truncate(ax / bx) * bx;
#else
                    dst[i] = ax - (float)Math.Truncate(ax / bx) * bx;
#endif
                }
                return;
            }
            case ParityBinaryFastKind.Remainder:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vZero = Vector256<float>.Zero;
                    for (; i + 32 <= count; i += 32)
                    {
                        var a0 = Avx.LoadVector256(a + i);
                        var b0 = Avx.LoadVector256(b + i);
                        var a1 = Avx.LoadVector256(a + i + 8);
                        var b1 = Avx.LoadVector256(b + i + 8);
                        var a2 = Avx.LoadVector256(a + i + 16);
                        var b2 = Avx.LoadVector256(b + i + 16);
                        var a3 = Avx.LoadVector256(a + i + 24);
                        var b3 = Avx.LoadVector256(b + i + 24);
                        var r0 = Avx.Subtract(a0, Avx.Multiply(Avx.Floor(Avx.Divide(a0, b0)), b0));
                        var r1 = Avx.Subtract(a1, Avx.Multiply(Avx.Floor(Avx.Divide(a1, b1)), b1));
                        var r2 = Avx.Subtract(a2, Avx.Multiply(Avx.Floor(Avx.Divide(a2, b2)), b2));
                        var r3 = Avx.Subtract(a3, Avx.Multiply(Avx.Floor(Avx.Divide(a3, b3)), b3));
                        Avx.Store(dst + i, Avx.BlendVariable(r0, vZero, Avx.CompareEqual(b0, vZero)));
                        Avx.Store(dst + i + 8, Avx.BlendVariable(r1, vZero, Avx.CompareEqual(b1, vZero)));
                        Avx.Store(dst + i + 16, Avx.BlendVariable(r2, vZero, Avx.CompareEqual(b2, vZero)));
                        Avx.Store(dst + i + 24, Avx.BlendVariable(r3, vZero, Avx.CompareEqual(b3, vZero)));
                    }
                    for (; i + 8 <= count; i += 8)
                    {
                        var va = Avx.LoadVector256(a + i);
                        var vb = Avx.LoadVector256(b + i);
                        var rem = Avx.Subtract(va, Avx.Multiply(Avx.Floor(Avx.Divide(va, vb)), vb));
                        Avx.Store(dst + i, Avx.BlendVariable(rem, vZero, Avx.CompareEqual(vb, vZero)));
                    }
                }
                if (Sse41.IsSupported)
                {
                    var vZero128 = Vector128<float>.Zero;
                    for (; i + 4 <= count; i += 4)
                    {
                        var va = Sse.LoadVector128(a + i);
                        var vb = Sse.LoadVector128(b + i);
                        var rem = Sse.Subtract(va, Sse.Multiply(Sse41.Floor(Sse.Divide(va, vb)), vb));
                        Sse.Store(dst + i, Sse41.BlendVariable(rem, vZero128, Sse.CompareEqual(vb, vZero128)));
                    }
                }
#endif
                for (; i < count; i++)
                {
                    float bx = b[i];
                    if (bx == 0.0f) { dst[i] = 0.0f; continue; }
                    float ax = a[i];
#if NET5_0_OR_GREATER
                    dst[i] = ax - MathF.Floor(ax / bx) * bx;
#else
                    dst[i] = ax - (float)Math.Floor(ax / bx) * bx;
#endif
                }
                return;
            }
            case ParityBinaryFastKind.LogAddExp:
            {
                for (; i < count; i++)
                {
                    float av = a[i], bv = b[i];
                    float larger = av > bv ? av : bv;
                    float smaller = av > bv ? bv : av;
#if NET5_0_OR_GREATER
                    dst[i] = larger + MathF.Log(1.0f + MathF.Exp(smaller - larger));
#else
                    dst[i] = larger + (float)Math.Log(1.0 + Math.Exp(smaller - larger));
#endif
                }
                return;
            }
            case ParityBinaryFastKind.LogAddExp2:
            {
#if NET5_0_OR_GREATER
                const float ln2f = 0.6931471805599453f;
                const float invLn2f = 1.4426950408889634f;
#endif
                for (; i < count; i++)
                {
                    float av = a[i], bv = b[i];
                    float larger = av > bv ? av : bv;
                    float smaller = av > bv ? bv : av;
#if NET5_0_OR_GREATER
                    dst[i] = larger + MathF.Log(1.0f + MathF.Exp((smaller - larger) * ln2f)) * invLn2f;
#else
                    dst[i] = larger + (float)(Math.Log(1.0 + Math.Exp((smaller - larger) * Ln2)) / Ln2);
#endif
                }
                return;
            }
            case ParityBinaryFastKind.Xlogy:
            {
                for (; i < count; i++)
                {
                    float xv = a[i];
#if NET5_0_OR_GREATER
                    dst[i] = xv == 0.0f ? 0.0f : xv * MathF.Log(b[i]);
#else
                    dst[i] = xv == 0.0f ? 0.0f : xv * (float)Math.Log(b[i]);
#endif
                }
                return;
            }
            case ParityBinaryFastKind.Xlog1py:
            {
                for (; i < count; i++)
                {
                    float xv = a[i];
#if NET5_0_OR_GREATER
                    dst[i] = xv == 0.0f ? 0.0f : xv * MathF.Log(1.0f + b[i]);
#else
                    dst[i] = xv == 0.0f ? 0.0f : xv * (float)Math.Log(1.0 + b[i]);
#endif
                }
                return;
            }
        }
    }

    [MethodImpl(Hot)]
    private static unsafe void DispatchParityBinaryDouble(
        ParityBinaryFastKind kind,
        [ReadOnlyOperand] double* a, [ReadOnlyOperand] double* b, double* dst, int count)
    {
        int i = 0;
        switch (kind)
        {
            case ParityBinaryFastKind.Hypot:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    for (; i + 16 <= count; i += 16)
                    {
                        var a0 = Avx.LoadVector256(a + i);
                        var b0 = Avx.LoadVector256(b + i);
                        var a1 = Avx.LoadVector256(a + i + 4);
                        var b1 = Avx.LoadVector256(b + i + 4);
                        var a2 = Avx.LoadVector256(a + i + 8);
                        var b2 = Avx.LoadVector256(b + i + 8);
                        var a3 = Avx.LoadVector256(a + i + 12);
                        var b3 = Avx.LoadVector256(b + i + 12);
                        Avx.Store(dst + i, Avx.Sqrt(Avx.Add(Avx.Multiply(a0, a0), Avx.Multiply(b0, b0))));
                        Avx.Store(dst + i + 4, Avx.Sqrt(Avx.Add(Avx.Multiply(a1, a1), Avx.Multiply(b1, b1))));
                        Avx.Store(dst + i + 8, Avx.Sqrt(Avx.Add(Avx.Multiply(a2, a2), Avx.Multiply(b2, b2))));
                        Avx.Store(dst + i + 12, Avx.Sqrt(Avx.Add(Avx.Multiply(a3, a3), Avx.Multiply(b3, b3))));
                    }
                    for (; i + 4 <= count; i += 4)
                    {
                        var va = Avx.LoadVector256(a + i);
                        var vb = Avx.LoadVector256(b + i);
                        Avx.Store(dst + i, Avx.Sqrt(Avx.Add(Avx.Multiply(va, va), Avx.Multiply(vb, vb))));
                    }
                }
                if (Sse2.IsSupported)
                {
                    for (; i + 2 <= count; i += 2)
                    {
                        var va = Sse2.LoadVector128(a + i);
                        var vb = Sse2.LoadVector128(b + i);
                        Sse2.Store(dst + i, Sse2.Sqrt(Sse2.Add(Sse2.Multiply(va, va), Sse2.Multiply(vb, vb))));
                    }
                }
#endif
                for (; i < count; i++)
                {
                    double ax = a[i], bx = b[i];
                    dst[i] = Math.Sqrt(ax * ax + bx * bx);
                }
                return;
            }
            case ParityBinaryFastKind.Copysign:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vSignMask = Vector256.Create(-0.0);
                    for (; i + 16 <= count; i += 16)
                    {
                        Avx.Store(dst + i, Avx.Or(Avx.AndNot(vSignMask, Avx.LoadVector256(a + i)), Avx.And(vSignMask, Avx.LoadVector256(b + i))));
                        Avx.Store(dst + i + 4, Avx.Or(Avx.AndNot(vSignMask, Avx.LoadVector256(a + i + 4)), Avx.And(vSignMask, Avx.LoadVector256(b + i + 4))));
                        Avx.Store(dst + i + 8, Avx.Or(Avx.AndNot(vSignMask, Avx.LoadVector256(a + i + 8)), Avx.And(vSignMask, Avx.LoadVector256(b + i + 8))));
                        Avx.Store(dst + i + 12, Avx.Or(Avx.AndNot(vSignMask, Avx.LoadVector256(a + i + 12)), Avx.And(vSignMask, Avx.LoadVector256(b + i + 12))));
                    }
                    for (; i + 4 <= count; i += 4)
                        Avx.Store(dst + i, Avx.Or(Avx.AndNot(vSignMask, Avx.LoadVector256(a + i)), Avx.And(vSignMask, Avx.LoadVector256(b + i))));
                }
                if (Sse2.IsSupported)
                {
                    var vSignMask128 = Vector128.Create(-0.0);
                    for (; i + 2 <= count; i += 2)
                        Sse2.Store(dst + i, Sse2.Or(Sse2.AndNot(vSignMask128, Sse2.LoadVector128(a + i)), Sse2.And(vSignMask128, Sse2.LoadVector128(b + i))));
                }
#endif
                for (; i < count; i++)
                {
                    long aBits = BitConverter.DoubleToInt64Bits(a[i]);
                    long bBits = BitConverter.DoubleToInt64Bits(b[i]);
                    dst[i] = BitConverter.Int64BitsToDouble((aBits & 0x7FFFFFFFFFFFFFFFL) | (bBits & long.MinValue));
                }
                return;
            }
            case ParityBinaryFastKind.Fmod:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vZero = Vector256<double>.Zero;
                    for (; i + 16 <= count; i += 16)
                    {
                        var a0 = Avx.LoadVector256(a + i);
                        var b0 = Avx.LoadVector256(b + i);
                        var a1 = Avx.LoadVector256(a + i + 4);
                        var b1 = Avx.LoadVector256(b + i + 4);
                        var a2 = Avx.LoadVector256(a + i + 8);
                        var b2 = Avx.LoadVector256(b + i + 8);
                        var a3 = Avx.LoadVector256(a + i + 12);
                        var b3 = Avx.LoadVector256(b + i + 12);
                        var r0 = Avx.Subtract(a0, Avx.Multiply(Avx.RoundToZero(Avx.Divide(a0, b0)), b0));
                        var r1 = Avx.Subtract(a1, Avx.Multiply(Avx.RoundToZero(Avx.Divide(a1, b1)), b1));
                        var r2 = Avx.Subtract(a2, Avx.Multiply(Avx.RoundToZero(Avx.Divide(a2, b2)), b2));
                        var r3 = Avx.Subtract(a3, Avx.Multiply(Avx.RoundToZero(Avx.Divide(a3, b3)), b3));
                        Avx.Store(dst + i, Avx.BlendVariable(r0, vZero, Avx.CompareEqual(b0, vZero)));
                        Avx.Store(dst + i + 4, Avx.BlendVariable(r1, vZero, Avx.CompareEqual(b1, vZero)));
                        Avx.Store(dst + i + 8, Avx.BlendVariable(r2, vZero, Avx.CompareEqual(b2, vZero)));
                        Avx.Store(dst + i + 12, Avx.BlendVariable(r3, vZero, Avx.CompareEqual(b3, vZero)));
                    }
                    for (; i + 4 <= count; i += 4)
                    {
                        var va = Avx.LoadVector256(a + i);
                        var vb = Avx.LoadVector256(b + i);
                        var rem = Avx.Subtract(va, Avx.Multiply(Avx.RoundToZero(Avx.Divide(va, vb)), vb));
                        Avx.Store(dst + i, Avx.BlendVariable(rem, vZero, Avx.CompareEqual(vb, vZero)));
                    }
                }
                if (Sse41.IsSupported)
                {
                    var vZero128 = Vector128<double>.Zero;
                    for (; i + 2 <= count; i += 2)
                    {
                        var va = Sse2.LoadVector128(a + i);
                        var vb = Sse2.LoadVector128(b + i);
                        var rem = Sse2.Subtract(va, Sse2.Multiply(Sse41.RoundToZero(Sse2.Divide(va, vb)), vb));
                        Sse2.Store(dst + i, Sse41.BlendVariable(rem, vZero128, Sse2.CompareEqual(vb, vZero128)));
                    }
                }
#endif
                for (; i < count; i++)
                {
                    double bx = b[i];
                    if (bx == 0.0) { dst[i] = 0.0; continue; }
                    double ax = a[i];
                    dst[i] = ax - Math.Truncate(ax / bx) * bx;
                }
                return;
            }
            case ParityBinaryFastKind.Remainder:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vZero = Vector256<double>.Zero;
                    for (; i + 16 <= count; i += 16)
                    {
                        var a0 = Avx.LoadVector256(a + i);
                        var b0 = Avx.LoadVector256(b + i);
                        var a1 = Avx.LoadVector256(a + i + 4);
                        var b1 = Avx.LoadVector256(b + i + 4);
                        var a2 = Avx.LoadVector256(a + i + 8);
                        var b2 = Avx.LoadVector256(b + i + 8);
                        var a3 = Avx.LoadVector256(a + i + 12);
                        var b3 = Avx.LoadVector256(b + i + 12);
                        var r0 = Avx.Subtract(a0, Avx.Multiply(Avx.Floor(Avx.Divide(a0, b0)), b0));
                        var r1 = Avx.Subtract(a1, Avx.Multiply(Avx.Floor(Avx.Divide(a1, b1)), b1));
                        var r2 = Avx.Subtract(a2, Avx.Multiply(Avx.Floor(Avx.Divide(a2, b2)), b2));
                        var r3 = Avx.Subtract(a3, Avx.Multiply(Avx.Floor(Avx.Divide(a3, b3)), b3));
                        Avx.Store(dst + i, Avx.BlendVariable(r0, vZero, Avx.CompareEqual(b0, vZero)));
                        Avx.Store(dst + i + 4, Avx.BlendVariable(r1, vZero, Avx.CompareEqual(b1, vZero)));
                        Avx.Store(dst + i + 8, Avx.BlendVariable(r2, vZero, Avx.CompareEqual(b2, vZero)));
                        Avx.Store(dst + i + 12, Avx.BlendVariable(r3, vZero, Avx.CompareEqual(b3, vZero)));
                    }
                    for (; i + 4 <= count; i += 4)
                    {
                        var va = Avx.LoadVector256(a + i);
                        var vb = Avx.LoadVector256(b + i);
                        var rem = Avx.Subtract(va, Avx.Multiply(Avx.Floor(Avx.Divide(va, vb)), vb));
                        Avx.Store(dst + i, Avx.BlendVariable(rem, vZero, Avx.CompareEqual(vb, vZero)));
                    }
                }
                if (Sse41.IsSupported)
                {
                    var vZero128 = Vector128<double>.Zero;
                    for (; i + 2 <= count; i += 2)
                    {
                        var va = Sse2.LoadVector128(a + i);
                        var vb = Sse2.LoadVector128(b + i);
                        var rem = Sse2.Subtract(va, Sse2.Multiply(Sse41.Floor(Sse2.Divide(va, vb)), vb));
                        Sse2.Store(dst + i, Sse41.BlendVariable(rem, vZero128, Sse2.CompareEqual(vb, vZero128)));
                    }
                }
#endif
                for (; i < count; i++)
                {
                    double bx = b[i];
                    if (bx == 0.0) { dst[i] = 0.0; continue; }
                    double ax = a[i];
                    dst[i] = ax - Math.Floor(ax / bx) * bx;
                }
                return;
            }
            case ParityBinaryFastKind.LogAddExp:
            {
                for (; i < count; i++)
                {
                    double av = a[i], bv = b[i];
                    double larger = av > bv ? av : bv;
                    double smaller = av > bv ? bv : av;
                    dst[i] = larger + Math.Log(1.0 + Math.Exp(smaller - larger));
                }
                return;
            }
            case ParityBinaryFastKind.LogAddExp2:
            {
                const double invLn2 = 1.44269504088896340736;
                for (; i < count; i++)
                {
                    double av = a[i], bv = b[i];
                    double larger = av > bv ? av : bv;
                    double smaller = av > bv ? bv : av;
                    dst[i] = larger + Math.Log(1.0 + Math.Exp((smaller - larger) * Ln2)) * invLn2;
                }
                return;
            }
            case ParityBinaryFastKind.Xlogy:
            {
                for (; i < count; i++)
                {
                    double xv = a[i];
                    dst[i] = xv == 0.0 ? 0.0 : xv * Math.Log(b[i]);
                }
                return;
            }
            case ParityBinaryFastKind.Xlog1py:
            {
                for (; i < count; i++)
                {
                    double xv = a[i];
                    dst[i] = xv == 0.0 ? 0.0 : xv * Math.Log(1.0 + b[i]);
                }
                return;
            }
        }
    }

    [MethodImpl(Hot)]
    private static Tensor<T> ElementwiseBinary<T>(
        Tensor<T> a, Tensor<T> b, Func<T, T, T> f, string opName)
    {
        if (a == null) throw new ArgumentNullException(nameof(a));
        if (b == null) throw new ArgumentNullException(nameof(b));
        if (!a._shape.SequenceEqual(b._shape))
            throw new ArgumentException(
                $"{opName}: shape mismatch [{string.Join(", ", a._shape)}] vs [{string.Join(", ", b._shape)}]");
        if (!a.IsContiguous) a = a.Contiguous();
        if (!b.IsContiguous) b = b.Contiguous();
        using var avLease = a.Lease();
        var av = avLease.Span;
        using var bvLease = b.Lease();
        var bv = bvLease.Span;
        var result = AutoTensorCache.RentOrAllocate<T>(a._shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        for (int i = 0; i < av.Length; i++) dst[i] = f(av[i], bv[i]);
        return result;
    }

    private static T TruncateTowardZero<T>(T value)
    {
        // Truncate toward zero: floor for positive, ceil for negative.
        var ops = MathHelper.GetNumericOperations<T>();
        return ops.LessThan(value, ops.Zero) ? ops.Ceiling(value) : ops.Floor(value);
    }
}
