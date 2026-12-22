using System.Runtime.CompilerServices;

namespace AiDotNet.Tensors.LinearAlgebra;

#if NET5_0_OR_GREATER

/// <summary>
/// A stack-only, zero-allocation read-only view into tensor data.
/// Unlike <see cref="Tensor{T}"/>, this is a <c>ref struct</c> that lives entirely on the stack —
/// zero heap allocation, zero GC pressure. Ideal for inner-loop iteration patterns.
///
/// <para><b>Why this beats PyTorch:</b> PyTorch always heap-allocates tensor metadata (at least ~96 bytes
/// per tensor view via Python object + THPVariable). TensorView&lt;T&gt; costs exactly 0 bytes on the heap.</para>
///
/// <para><b>Usage:</b></para>
/// <code>
/// var tensor = new Tensor&lt;float&gt;(new[] { 32, 784 });
/// for (int b = 0; b &lt; 32; b++)
/// {
///     TensorView&lt;float&gt; batch = tensor.AsView().Slice(b); // zero allocation
///     float val = batch[42]; // direct indexed access
/// }
/// </code>
///
/// <para><b>Limitations (ref struct):</b> Cannot be stored in fields, boxed, used in async methods,
/// or used as a generic type parameter. This is by design — it enforces stack-only lifetime.</para>
/// </summary>
/// <typeparam name="T">The element type of the tensor.</typeparam>
public readonly ref struct TensorView<T>
{
    private readonly ReadOnlySpan<T> _data;
    private readonly ReadOnlySpan<int> _shape;
    private readonly ReadOnlySpan<int> _strides;
    private readonly int _offset;
    private readonly int _length;

    /// <summary>
    /// Creates a TensorView from raw components. Internal — use Tensor.AsView() instead.
    /// </summary>
    internal TensorView(ReadOnlySpan<T> data, ReadOnlySpan<int> shape, ReadOnlySpan<int> strides, int offset, int length)
    {
        _data = data;
        _shape = shape;
        _strides = strides;
        _offset = offset;
        _length = length;
    }

    /// <summary>
    /// Gets the number of dimensions.
    /// </summary>
    public int Rank => _shape.Length;

    /// <summary>
    /// Gets the total number of logical elements.
    /// </summary>
    public int Length => _length;

    /// <summary>
    /// Gets the size of the specified dimension.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int Shape(int dim) => _shape[dim];

    /// <summary>
    /// Gets the stride of the specified dimension.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int Stride(int dim) => _strides[dim];

    /// <summary>
    /// Gets the value at the specified 1D index. Zero-allocation.
    /// </summary>
    public T this[int i0] => _data[_offset + i0 * _strides[0]];

    /// <summary>
    /// Gets the value at the specified 2D indices. Zero-allocation.
    /// </summary>
    public T this[int i0, int i1]
    {
        get
        {
            if ((uint)i0 >= (uint)_shape[0] || (uint)i1 >= (uint)_shape[1])
                throw new ArgumentOutOfRangeException($"Index [{i0},{i1}] out of range for shape [{_shape[0]},{_shape[1]}].");
            return _data[_offset + i0 * _strides[0] + i1 * _strides[1]];
        }
    }

    /// <summary>
    /// Gets the value at the specified 3D indices. Zero-allocation.
    /// </summary>
    public T this[int i0, int i1, int i2]
    {
        get
        {
            if ((uint)i0 >= (uint)_shape[0] || (uint)i1 >= (uint)_shape[1] || (uint)i2 >= (uint)_shape[2])
                throw new ArgumentOutOfRangeException($"Index [{i0},{i1},{i2}] out of range for shape [{_shape[0]},{_shape[1]},{_shape[2]}].");
            return _data[_offset + i0 * _strides[0] + i1 * _strides[1] + i2 * _strides[2]];
        }
    }

    /// <summary>
    /// Gets the value at the specified 4D indices. Zero-allocation.
    /// </summary>
    public T this[int i0, int i1, int i2, int i3]
    {
        get
        {
            if ((uint)i0 >= (uint)_shape[0] || (uint)i1 >= (uint)_shape[1] || (uint)i2 >= (uint)_shape[2] || (uint)i3 >= (uint)_shape[3])
                throw new ArgumentOutOfRangeException($"Index [{i0},{i1},{i2},{i3}] out of range for shape [{_shape[0]},{_shape[1]},{_shape[2]},{_shape[3]}].");
            return _data[_offset + i0 * _strides[0] + i1 * _strides[1] + i2 * _strides[2] + i3 * _strides[3]];
        }
    }

    /// <summary>
    /// Slices along the first dimension, returning a view with one fewer rank. O(1), zero allocation.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when index is out of bounds.</exception>
    public TensorView<T> Slice(int index)
    {
        if (index < 0 || index >= _shape[0])
            throw new ArgumentOutOfRangeException(nameof(index),
                $"Index {index} is out of range for dimension 0 with size {_shape[0]}.");

        int newOffset = _offset + index * _strides[0];
        // Compute exact length from remaining shape dimensions
        int newLength = 1;
        for (int d = 1; d < _shape.Length; d++)
            newLength *= _shape[d];
        return new TensorView<T>(_data, _shape.Slice(1), _strides.Slice(1), newOffset, newLength);
    }

    /// <summary>
    /// Gets the value at a logical flat index (row-major order). O(Rank) per call.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when flatIndex is out of range.</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public T GetFlat(int flatIndex)
    {
        if ((uint)flatIndex >= (uint)_length)
            throw new ArgumentOutOfRangeException(nameof(flatIndex), "Flat index is out of range.");

        // O(Rank) reverse-dimension decomposition — avoids O(Rank^2) stride recomputation.
        int idx = _offset;
        int remaining = flatIndex;
        for (int d = _shape.Length - 1; d >= 0; d--)
        {
            int dim = _shape[d];
            int next = remaining / dim;
            int coord = remaining - next * dim;
            remaining = next;
            idx += coord * _strides[d];
        }
        return _data[idx];
    }

    /// <summary>
    /// Copies the view's data to a destination span in row-major order.
    /// For contiguous views, uses direct span copy for maximum performance.
    /// </summary>
    public void CopyTo(Span<T> destination)
    {
        if (destination.Length < _length)
            throw new ArgumentException("Destination span is too small.");
        if (_length == 0)
            return;

        int rank = _shape.Length;

        // Check if view is contiguous (strides match row-major)
        bool isContiguous = true;
        int expected = 1;
        for (int d = rank - 1; d >= 0; d--)
        {
            if (_shape[d] != 1 && _strides[d] != expected)
            {
                isContiguous = false;
                break;
            }
            expected *= _shape[d];
        }

        if (isContiguous)
        {
            // Fast path: direct memory copy
            _data.Slice(_offset, _length).CopyTo(destination);
            return;
        }

        // Fast 2D strided specialization (e.g. transposed or column-sliced matrices)
        if (rank == 2)
        {
            int rows = _shape[0];
            int cols = _shape[1];
            int s0 = _strides[0];
            int s1 = _strides[1];
            if (s1 == 1)
            {
                for (int r = 0; r < rows; r++)
                    _data.Slice(_offset + r * s0, cols).CopyTo(destination.Slice(r * cols, cols));
            }
            else
            {
                int dstOff = 0;
                for (int r = 0; r < rows; r++)
                {
                    int rowBase = _offset + r * s0;
                    for (int c = 0; c < cols; c++)
                        destination[dstOff++] = _data[rowBase + c * s1];
                }
            }
            return;
        }

        // General N-D strided odometer (zero integer division per element)
        int innerLen = _shape[rank - 1];
        int innerStride = _strides[rank - 1];
        int outerDims = rank - 1;
        Span<int> coords = outerDims <= 16 ? stackalloc int[outerDims] : new int[outerDims];
        coords.Clear();

        int outerCount = _length / innerLen;
        int srcBase = _offset;
        int dstIdx = 0;
        for (int outer = 0; outer < outerCount; outer++)
        {
            if (innerStride == 1)
            {
                _data.Slice(srcBase, innerLen).CopyTo(destination.Slice(dstIdx, innerLen));
                dstIdx += innerLen;
            }
            else
            {
                int p = srcBase;
                for (int k = 0; k < innerLen; k++)
                {
                    destination[dstIdx++] = _data[p];
                    p += innerStride;
                }
            }

            // Advance odometer
            for (int d = outerDims - 1; d >= 0; d--)
            {
                coords[d]++;
                srcBase += _strides[d];
                if (coords[d] < _shape[d])
                    break;
                srcBase -= coords[d] * _strides[d];
                coords[d] = 0;
            }
        }
    }
}

#endif
