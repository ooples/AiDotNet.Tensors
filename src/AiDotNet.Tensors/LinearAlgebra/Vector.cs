global using System.Collections;

using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Runtime.Intrinsics.Arm;
#endif
using AiDotNet.Tensors.Helpers;
using VA = AiDotNet.Tensors.Helpers.VectorAllocator;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// Represents a mathematical vector with generic type elements.
/// </summary>
/// <typeparam name="T">The type of elements in the vector.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> A vector is a list of numbers arranged in a specific order.
/// Think of it as a one-dimensional array or a list of values. In machine learning,
/// vectors are commonly used to represent features or _data points.</para>
/// </remarks>
public class Vector<T> : VectorBase<T>, IEnumerable<T>
{
    /// <summary>
    /// Gets whether CPU SIMD acceleration is available for vector operations.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> SIMD (Single Instruction Multiple Data) allows the CPU
    /// to perform the same operation on multiple values simultaneously.
    ///
    /// When IsCpuAccelerated is true, operations like Add, Multiply, etc. can be
    /// hardware-accelerated using instructions like SSE, AVX, or NEON, making them
    /// significantly faster.
    /// </para>
    /// </remarks>
    public static bool IsCpuAccelerated => DetectCpuAcceleration();

    /// <summary>
    /// Gets whether GPU acceleration is available for vector operations.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> GPU acceleration uses the graphics card to perform
    /// many calculations in parallel, which can be much faster than CPU for large datasets.
    ///
    /// When IsGpuAccelerated is true, large vector operations may be offloaded to the GPU.
    /// </para>
    /// </remarks>
    public static bool IsGpuAccelerated => MathHelper.SupportsGpuAcceleration<T>();

    /// <summary>
    /// Gets the number of elements that fit in a SIMD register for the current type.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This tells you how many numbers can be processed
    /// at once using SIMD instructions. For example, with AVX and float, this is typically 8
    /// (256 bits / 32 bits per float = 8 floats).
    /// </para>
    /// </remarks>
    public static int SimdVectorCount => GetSimdVectorCount();

    /// <summary>
    /// Detects whether CPU SIMD acceleration is available.
    /// </summary>
    private static bool DetectCpuAcceleration()
    {
        // Check for type-specific CPU acceleration support
        if (!MathHelper.SupportsCpuAcceleration<T>())
            return false;

#if NET6_0_OR_GREATER
        // Check for actual hardware SIMD support
        return Sse.IsSupported || AdvSimd.IsSupported;
#else
        // .NET Framework doesn't have hardware intrinsics
        return false;
#endif
    }

    /// <summary>
    /// Gets the SIMD vector count based on hardware capabilities and type size.
    /// </summary>
    private static int GetSimdVectorCount()
    {
        if (!IsCpuAccelerated)
            return 1;

        var typeSize = GetTypeSizeInBytes();
        if (typeSize == 0)
            return 1;

#if NET6_0_OR_GREATER
        // Determine max vector width in bytes based on hardware
        int maxVectorWidth;
        if (Avx512F.IsSupported)
            maxVectorWidth = 64; // 512 bits
        else if (Avx.IsSupported)
            maxVectorWidth = 32; // 256 bits
        else if (Sse.IsSupported || AdvSimd.IsSupported)
            maxVectorWidth = 16; // 128 bits
        else
            return 1;

        return maxVectorWidth / typeSize;
#else
        // .NET Framework doesn't have hardware intrinsics
        return 1;
#endif
    }

    /// <summary>
    /// Gets the size in bytes of the element type T.
    /// </summary>
    private static int GetTypeSizeInBytes()
    {
        return typeof(T) switch
        {
            var t when t == typeof(float) => sizeof(float),
            var t when t == typeof(double) => sizeof(double),
            var t when t == typeof(int) => sizeof(int),
            var t when t == typeof(long) => sizeof(long),
            var t when t == typeof(short) => sizeof(short),
            var t when t == typeof(byte) => sizeof(byte),
            var t when t == typeof(Half) => 2,
            _ => 0
        };
    }

    /// <summary>
    /// Initializes a new instance of the Vector class with the specified length.
    /// </summary>
    /// <param name="length">The length of the vector.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates an empty vector with the given size.
    /// All elements will be initialized to their default values (0 for numeric types).</para>
    /// </remarks>
    public Vector(int length) : base(length)
    {
    }

    /// <summary>
    /// Internal constructor that optionally skips zero-initialization for performance.
    /// Only use when the caller will immediately overwrite all elements.
    /// </summary>
    internal Vector(int length, bool skipZeroInit) : base(length, skipZeroInit)
    {
    }

    /// <summary>
    /// Creates a vector by copying data from a span, avoiding the intermediate .ToArray() allocation.
    /// </summary>
    /// <param name="span">The span of data to copy into the new vector.</param>
    /// <returns>A new vector containing a copy of the span data.</returns>
    public static Vector<T> FromSpan(ReadOnlySpan<T> span)
    {
        var vec = new Vector<T>(span.Length, skipZeroInit: true);
        using var vecKeep1 = new KeepAliveScope(vec);
        span.CopyTo(vec.AsWritableSpanUnmarked());
        return vec;
    }

    /// <summary>
    /// Creates a GPU-resident vector with zero CPU allocation.
    /// The backing array is allocated lazily when CPU code first accesses data.
    /// </summary>
    internal static Vector<T> CreateGpuResident(int length)
    {
        return new Vector<T>(length, TensorDevice.CUDA);
    }

    private Vector(int length, TensorDevice gpuDevice) : base(length, gpuDevice)
    {
    }

    /// <summary>
    /// Zero-copy factory from Memory&lt;T&gt;. Preserves array identity for GPU deferred materialization.
    /// </summary>
    internal static Vector<T> WrapMemory(Memory<T> memory) => new Vector<T>(memory, false);

    /// <summary>
    /// Initializes a new instance of the Vector class with the specified values.
    /// </summary>
    /// <param name="values">The collection of values to initialize the vector with.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a vector containing the values you provide.
    /// For example, new Vector&lt;double&gt;(new[] {1.0, 2.0, 3.0}) creates a vector with three elements.</para>
    /// </remarks>
    public Vector(IEnumerable<T> values) : base(values)
    {
    }

    /// <summary>
    /// Initializes a new instance of the Vector class with the specified memory backing.
    /// </summary>
    /// <param name="memory">The memory to use as the vector's backing store.</param>
    /// <param name="_">Dummy parameter to disambiguate from IEnumerable constructor.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a vector that uses existing memory without copying.
    /// This is useful for zero-copy operations and integration with memory pooling.</para>
    /// <para><b>Note:</b> This constructor is private to avoid ambiguity with the IEnumerable constructor
    /// when passing arrays. Use <see cref="FromMemory"/> for public access.</para>
    /// </remarks>
    private Vector(Memory<T> memory, bool _) : base(memory)
    {
    }

    /// <summary>
    /// Creates a new vector from an existing Memory&lt;T&gt; backing store.
    /// </summary>
    /// <param name="memory">The memory to use as the vector's backing store.</param>
    /// <returns>A new vector using the provided memory.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a vector that uses existing memory without copying.
    /// This is useful for zero-copy operations and integration with memory pooling.</para>
    /// </remarks>
    public static Vector<T> FromMemory(Memory<T> memory)
    {
        return new Vector<T>(memory, false);
    }

    /// <summary>
    /// Returns a new <see cref="Vector{T}"/> that shares storage with this
    /// vector over the slice <c>[offset, offset + length)</c>. Mutations
    /// to the returned vector are visible through the original vector and
    /// vice versa — true zero-copy view, not a copy. Used by
    /// <see cref="ParameterBuffer{T}"/>'s sparse-leaf <c>CreateView</c>
    /// to hand out a <see cref="SparseTensor{T}"/> whose <c>Values</c>
    /// stay live with the buffer.
    /// </summary>
    /// <param name="offset">First element index of the slice.</param>
    /// <param name="length">Length of the slice.</param>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when <paramref name="offset"/> or <paramref name="length"/>
    /// is negative, or when the slice extends beyond this vector.
    /// </exception>
    public Vector<T> CreateSlice(int offset, int length)
    {
        if (offset < 0)
            throw new ArgumentOutOfRangeException(nameof(offset), "Offset must be non-negative.");
        if (length < 0)
            throw new ArgumentOutOfRangeException(nameof(length), "Length must be non-negative.");
        // Overflow-safe end check: with offset>=0 and length>=0, computing
        // `offset + length` may wrap past int.MaxValue and silently pass
        // the comparison. Phrase it as `length > Length - offset` so both
        // sides stay in [0, int.MaxValue] for any valid offset.
        if (length > Length - offset)
            throw new ArgumentOutOfRangeException(nameof(length),
                $"Slice [offset={offset}, length={length}) extends beyond vector length {Length}.");
        // GPU-resident / lazy vectors leave _memory empty until CPU
        // access. Slicing _memory directly would silently slice
        // Memory<T>.Empty and throw on subsequent reads. Force
        // materialisation through AsWritableMemory() so the slice is
        // backed by real CPU storage. Mirrors the behaviour AsSpan() /
        // AsMemory() use on the same lazy-allocation path.
        var slice = new Vector<T>(AsWritableMemory().Slice(offset, length), false);
        ShareWriteObserver(slice);
        return slice;
    }

    /// <summary>
    /// Creates a vector from pooled memory. The pooled array is tracked for return to the pool.
    /// </summary>
    /// <param name="memory">The sliced memory (exact size) to use as backing store.</param>
    /// <param name="pooledArray">The original array rented from ArrayPool (may be larger than memory).</param>
    /// <returns>A vector backed by pooled memory.</returns>
    // track: false for an array that came back from the thread cache; see Tensor<T>.FromPooledMemory.
    internal static Vector<T> FromPooledMemory(Memory<T> memory, T[] pooledArray, bool track = true)
    {
        var vector = new Vector<T>(memory, false);
        vector.SetPooledArray(pooledArray);
        // This result owns the pooled array: if it is never returned explicitly, the tracker hands the array back to the
        // cache once this result (and every zero-copy view of it) has been collected.
        if (track) vector.ResultOwner = Helpers.ResultBufferTracker.Track(pooledArray);
        return vector;
    }

    #region Sealed SIMD-Inlined Overrides

    /// <summary>
    /// Multiplies each element by a scalar in-place using inline SIMD.
    /// Sealed override eliminates virtual dispatch; inline AVX2 eliminates method call overhead.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    public sealed override void MultiplyInPlace(T scalar)
    {
#if NET5_0_OR_GREATER
        var arr = _cachedArray;
        if (arr is not null && typeof(T) == typeof(double) && Avx.IsSupported)
        {
            var dArr = Unsafe.As<T[], double[]>(ref arr);
            int length = dArr.Length;
            int i = 0;
            var vs = Vector256.Create(Unsafe.As<T, double>(ref scalar));
            int simdLength = length & ~15;
            for (; i < simdLength; i += 16)
            {
                ref double r = ref dArr[i];
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref r),
                    Avx.Multiply(Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref r)), vs));
                ref double r4 = ref dArr[i + 4];
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref r4),
                    Avx.Multiply(Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref r4)), vs));
                ref double r8 = ref dArr[i + 8];
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref r8),
                    Avx.Multiply(Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref r8)), vs));
                ref double r12 = ref dArr[i + 12];
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref r12),
                    Avx.Multiply(Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref r12)), vs));
            }
            for (; i + 4 <= length; i += 4)
            {
                ref double r = ref dArr[i];
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref r),
                    Avx.Multiply(Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref r)), vs));
            }
            for (; i < length; i++)
                dArr[i] *= Unsafe.As<T, double>(ref scalar);
            NotifyWritten(); // the fast path writes the array directly; the base fallback notifies itself
            return;
        }
        if (arr is not null && typeof(T) == typeof(float) && Avx.IsSupported)
        {
            var fArr = Unsafe.As<T[], float[]>(ref arr);
            int length = fArr.Length;
            int i = 0;
            var vs = Vector256.Create(Unsafe.As<T, float>(ref scalar));
            int simdLength = length & ~31;
            for (; i < simdLength; i += 32)
            {
                ref float r = ref fArr[i];
                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref r),
                    Avx.Multiply(Unsafe.ReadUnaligned<Vector256<float>>(ref Unsafe.As<float, byte>(ref r)), vs));
                ref float r8 = ref fArr[i + 8];
                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref r8),
                    Avx.Multiply(Unsafe.ReadUnaligned<Vector256<float>>(ref Unsafe.As<float, byte>(ref r8)), vs));
                ref float r16 = ref fArr[i + 16];
                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref r16),
                    Avx.Multiply(Unsafe.ReadUnaligned<Vector256<float>>(ref Unsafe.As<float, byte>(ref r16)), vs));
                ref float r24 = ref fArr[i + 24];
                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref r24),
                    Avx.Multiply(Unsafe.ReadUnaligned<Vector256<float>>(ref Unsafe.As<float, byte>(ref r24)), vs));
            }
            for (; i + 8 <= length; i += 8)
            {
                ref float r = ref fArr[i];
                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref r),
                    Avx.Multiply(Unsafe.ReadUnaligned<Vector256<float>>(ref Unsafe.As<float, byte>(ref r)), vs));
            }
            for (; i < length; i++)
                fArr[i] *= Unsafe.As<T, float>(ref scalar);
            NotifyWritten();
            return;
        }
#endif
        base.MultiplyInPlace(scalar);
    }

    /// <summary>
    /// Adds another vector in-place using inline SIMD.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    public sealed override void AddInPlace(VectorBase<T> other)
    {
        if (Length != other.Length)
            throw new ArgumentException("Vectors must have the same length");

#if NET5_0_OR_GREATER
        var arr = _cachedArray;
        var otherArr = other.CachedArrayEscaping;
        if (arr is not null && otherArr is not null && typeof(T) == typeof(double) && Avx.IsSupported)
        {
            var dArr = Unsafe.As<T[], double[]>(ref arr);
            var dOther = Unsafe.As<T[], double[]>(ref otherArr);
            int length = dArr.Length;
            int i = 0;
            int simdLength = length & ~15;
            for (; i < simdLength; i += 16)
            {
                ref double r = ref dArr[i]; ref double o = ref dOther[i];
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref r),
                    Avx.Add(Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref r)),
                            Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref o))));
                ref double r4 = ref dArr[i+4]; ref double o4 = ref dOther[i+4];
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref r4),
                    Avx.Add(Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref r4)),
                            Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref o4))));
                ref double r8 = ref dArr[i+8]; ref double o8 = ref dOther[i+8];
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref r8),
                    Avx.Add(Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref r8)),
                            Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref o8))));
                ref double r12 = ref dArr[i+12]; ref double o12 = ref dOther[i+12];
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref r12),
                    Avx.Add(Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref r12)),
                            Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref o12))));
            }
            for (; i + 4 <= length; i += 4)
            {
                ref double r = ref dArr[i]; ref double o = ref dOther[i];
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref r),
                    Avx.Add(Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref r)),
                            Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref o))));
            }
            for (; i < length; i++)
                dArr[i] += dOther[i];
            NotifyWritten();
            return;
        }
#endif
        base.AddInPlace(other);
    }

    /// <summary>
    /// Subtracts another vector in-place using inline SIMD.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    public sealed override void SubtractInPlace(VectorBase<T> other)
    {
        if (Length != other.Length)
            throw new ArgumentException("Vectors must have the same length");

#if NET5_0_OR_GREATER
        var arr = _cachedArray;
        var otherArr = other.CachedArrayEscaping;
        if (arr is not null && otherArr is not null && typeof(T) == typeof(double) && Avx.IsSupported)
        {
            var dArr = Unsafe.As<T[], double[]>(ref arr);
            var dOther = Unsafe.As<T[], double[]>(ref otherArr);
            int length = dArr.Length;
            int i = 0;
            int simdLength = length & ~15;
            for (; i < simdLength; i += 16)
            {
                ref double r = ref dArr[i]; ref double o = ref dOther[i];
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref r),
                    Avx.Subtract(Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref r)),
                                 Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref o))));
                ref double r4 = ref dArr[i+4]; ref double o4 = ref dOther[i+4];
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref r4),
                    Avx.Subtract(Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref r4)),
                                 Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref o4))));
                ref double r8 = ref dArr[i+8]; ref double o8 = ref dOther[i+8];
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref r8),
                    Avx.Subtract(Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref r8)),
                                 Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref o8))));
                ref double r12 = ref dArr[i+12]; ref double o12 = ref dOther[i+12];
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref r12),
                    Avx.Subtract(Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref r12)),
                                 Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref o12))));
            }
            for (; i + 4 <= length; i += 4)
            {
                ref double r = ref dArr[i]; ref double o = ref dOther[i];
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref r),
                    Avx.Subtract(Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref r)),
                                 Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref o))));
            }
            for (; i < length; i++)
                dArr[i] -= dOther[i];
            NotifyWritten();
            return;
        }
#endif
        base.SubtractInPlace(other);
    }

    #endregion

    /// <summary>
    /// Returns an enumerator that iterates through the vector.
    /// </summary>
    /// <returns>An enumerator that can be used to iterate through the vector.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This allows you to use the vector in foreach loops,
    /// making it easy to process each element one by one.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public IEnumerator<T> GetEnumerator()
    {
        // Use Memory<T>.Span for efficient iteration
        for (int i = 0; i < Length; i++)
        {
            yield return _memory.Span[i];
        }
    }

    /// <summary>
    /// Returns an enumerator that iterates through the vector.
    /// </summary>
    /// <returns>An enumerator that can be used to iterate through the vector.</returns>
    IEnumerator IEnumerable.GetEnumerator()
    {
        return GetEnumerator();
    }

    /// <summary>
    /// Performs element-wise division of this vector by another vector.
    /// </summary>
    /// <param name="other">The vector to divide by.</param>
    /// <returns>A new vector containing the results of dividing each element of this vector by the corresponding element in the other vector.</returns>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    /// <exception cref="ArgumentException">Thrown when vectors have different lengths.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This divides each element in your vector by the corresponding element
    /// in another vector. For example, [10, 20, 30] divided by [2, 4, 5] gives [5, 5, 6].</para>
    /// <para><b>Performance:</b> This method uses SIMD-accelerated operations for float/double types
    /// via TensorPrimitives, providing 5-10x speedup for large vectors.</para>
    /// </remarks>
    public Vector<T> ElementwiseDivide(Vector<T> other)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        using var keepOtherAlive = new KeepAliveScope(other); // reads other's storage directly below
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        if (this.Length != other.Length)
        {
            throw new ArgumentException("Vectors must have the same length for element-wise division.", nameof(other));
        }

        var result = VA.RentUninitialized<T>(this.Length);
        _numOps.Divide(_memory.Span, other._memory.Span, result.AsWritableSpanUnmarked());

        return result;
    }

    /// <summary>
    /// Calculates the variance of the vector elements.
    /// </summary>
    /// <returns>The variance of the vector elements.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Variance measures how spread out the values in your vector are.
    /// A high variance means the values are widely spread; a low variance means they're clustered together.
    /// It's calculated by finding the average of the squared differences from the mean.</para>
    /// </remarks>
    public T Variance()
    {
        using var keepThis = new KeepAliveScope(this);
        int len = Length;
        if (len == 0)
            throw new InvalidOperationException("Cannot calculate variance of an empty vector.");

#if NET5_0_OR_GREATER
        var span = _memory.Span;
        if (typeof(T) == typeof(float))
        {
            var fSpan = System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(
                ref Unsafe.As<T, float>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(span)), len);
            float sum = 0f;
            int i = 0;
            if (System.Runtime.Intrinsics.X86.Avx.IsSupported && len >= 8)
            {
                var vSum = System.Runtime.Intrinsics.Vector256<float>.Zero;
                ref float r = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(fSpan);
                int simdLen = len & ~7;
                for (; i < simdLen; i += 8)
                    vSum = System.Runtime.Intrinsics.X86.Avx.Add(vSum, System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref r, (nuint)i));
                sum = System.Runtime.Intrinsics.Vector256.Sum(vSum);
            }
            for (; i < len; i++) sum += fSpan[i];
            float meanF = sum / len;

            float varSum = 0f;
            i = 0;
            if (System.Runtime.Intrinsics.X86.Avx.IsSupported && len >= 8)
            {
                var vMean = System.Runtime.Intrinsics.Vector256.Create(meanF);
                var vVar = System.Runtime.Intrinsics.Vector256<float>.Zero;
                ref float r = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(fSpan);
                int simdLen = len & ~7;
                if (System.Runtime.Intrinsics.X86.Fma.IsSupported)
                {
                    for (; i < simdLen; i += 8)
                    {
                        var d = System.Runtime.Intrinsics.X86.Avx.Subtract(System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref r, (nuint)i), vMean);
                        vVar = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(d, d, vVar);
                    }
                }
                else
                {
                    for (; i < simdLen; i += 8)
                    {
                        var d = System.Runtime.Intrinsics.X86.Avx.Subtract(System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref r, (nuint)i), vMean);
                        vVar = System.Runtime.Intrinsics.X86.Avx.Add(vVar, System.Runtime.Intrinsics.X86.Avx.Multiply(d, d));
                    }
                }
                varSum = System.Runtime.Intrinsics.Vector256.Sum(vVar);
            }
            for (; i < len; i++)
            {
                float d = fSpan[i] - meanF;
                varSum += d * d;
            }
            float resF = varSum / len;
            return Unsafe.As<float, T>(ref resF);
        }

        if (typeof(T) == typeof(double))
        {
            var dSpan = System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(
                ref Unsafe.As<T, double>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(span)), len);
            double sum = 0.0;
            int i = 0;
            if (System.Runtime.Intrinsics.X86.Avx.IsSupported && len >= 4)
            {
                var vSum = System.Runtime.Intrinsics.Vector256<double>.Zero;
                ref double r = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(dSpan);
                int simdLen = len & ~3;
                for (; i < simdLen; i += 4)
                    vSum = System.Runtime.Intrinsics.X86.Avx.Add(vSum, System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref r, (nuint)i));
                sum = System.Runtime.Intrinsics.Vector256.Sum(vSum);
            }
            for (; i < len; i++) sum += dSpan[i];
            double meanD = sum / len;

            double varSum = 0.0;
            i = 0;
            if (System.Runtime.Intrinsics.X86.Avx.IsSupported && len >= 4)
            {
                var vMean = System.Runtime.Intrinsics.Vector256.Create(meanD);
                var vVar = System.Runtime.Intrinsics.Vector256<double>.Zero;
                ref double r = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(dSpan);
                int simdLen = len & ~3;
                if (System.Runtime.Intrinsics.X86.Fma.IsSupported)
                {
                    for (; i < simdLen; i += 4)
                    {
                        var d = System.Runtime.Intrinsics.X86.Avx.Subtract(System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref r, (nuint)i), vMean);
                        vVar = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(d, d, vVar);
                    }
                }
                else
                {
                    for (; i < simdLen; i += 4)
                    {
                        var d = System.Runtime.Intrinsics.X86.Avx.Subtract(System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref r, (nuint)i), vMean);
                        vVar = System.Runtime.Intrinsics.X86.Avx.Add(vVar, System.Runtime.Intrinsics.X86.Avx.Multiply(d, d));
                    }
                }
                varSum = System.Runtime.Intrinsics.Vector256.Sum(vVar);
            }
            for (; i < len; i++)
            {
                double d = dSpan[i] - meanD;
                varSum += d * d;
            }
            double resD = varSum / len;
            return Unsafe.As<double, T>(ref resD);
        }
#endif

        T mean = Mean();
        return this.Select(x => _numOps.Square(_numOps.Subtract(x, mean))).Mean();
    }

    /// <summary>
    /// Filters the vector elements based on a condition.
    /// </summary>
    /// <param name="predicate">A function that determines whether an element should be included.</param>
    /// <returns>A new vector containing only the elements that satisfy the condition.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This lets you keep only certain elements from your vector
    /// that meet a condition you specify. For example, you could keep only positive numbers
    /// or only values above a certain threshold.</para>
    /// </remarks>
    public Vector<T> Where(Func<T, bool> predicate)
    {
        if (predicate == null)
            throw new ArgumentNullException(nameof(predicate));
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        var span = _memory.Span;
        int len = span.Length;
        if (len == 0)
            return new Vector<T>(0);

        T[] scratch = System.Buffers.ArrayPool<T>.Shared.Rent(len);
        try
        {
            int count = 0;
            for (int i = 0; i < len; i++)
            {
                T item = span[i];
                if (predicate(item))
                    scratch[count++] = item;
            }
            var result = VA.RentUninitialized<T>(count);
            scratch.AsSpan(0, count).CopyTo(result.AsWritableSpanUnmarked());
            return result;
        }
        finally
        {
#if NET5_0_OR_GREATER
            System.Buffers.ArrayPool<T>.Shared.Return(scratch, clearArray: RuntimeHelpers.IsReferenceOrContainsReferences<T>());
#else
            System.Buffers.ArrayPool<T>.Shared.Return(scratch, clearArray: !typeof(T).IsPrimitive);
#endif
        }
    }

    /// <summary>
    /// Projects each element of the vector into a new form.
    /// </summary>
    /// <typeparam name="TResult">The type of the elements in the resulting vector.</typeparam>
    /// <param name="selector">A function that transforms each element.</param>
    /// <returns>A new vector containing the transformed elements.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This transforms each element in your vector using a function you provide.
    /// For example, you could multiply each element by 2, or convert each number to its absolute value.</para>
    /// </remarks>
    public Vector<TResult> Select<TResult>(Func<T, TResult> selector)
    {
        if (selector == null)
            throw new ArgumentNullException(nameof(selector));
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        var span = _memory.Span;
        int len = span.Length;
        var result = VA.RentUninitialized<TResult>(len);
        var dst = result.AsWritableSpanUnmarked();
        for (int i = 0; i < len; i++)
            dst[i] = selector(span[i]);
        return result;
    }

    /// <summary>
    /// Creates a deep copy of this vector.
    /// </summary>
    /// <returns>A new vector with the same values as this vector.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates an exact duplicate of your vector.
    /// Changes to the copy won't affect the original vector, and vice versa.</para>
    /// </remarks>
    public new Vector<T> Clone()
    {
        // One block copy, wrapped without a second copy. The collection expression it replaces walked the
        // enumerator element by element (~35x slower on 64K floats) and read storage without materializing it.
        return new Vector<T>(AsSpan().ToArray().AsMemory(), true);
    }

    /// <summary>
    /// Creates a vector of the specified size with all elements set to zero.
    /// </summary>
    /// <param name="size">The size of the vector.</param>
    /// <returns>A new vector with all elements set to zero.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a vector filled with zeros.
    /// It's often used as a starting point for calculations.</para>
    /// </remarks>
    public override VectorBase<T> Zeros(int size)
    {
        return new Vector<T>(size);
    }

    /// <summary>
    /// Creates a vector of the specified size with all elements set to the default value.
    /// </summary>
    /// <param name="size">The size of the vector.</param>
    /// <param name="defaultValue">The default value for all elements.</param>
    /// <returns>A new vector with all elements set to the default value.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a vector where every element has the same value
    /// that you specify.</para>
    /// </remarks>
    public override VectorBase<T> Default(int size, T defaultValue)
    {
        return base.Default(size, defaultValue);
    }

    /// <summary>
    /// Applies a transformation function to each element of the vector.
    /// </summary>
    /// <typeparam name="TResult">The type of the elements in the resulting vector.</typeparam>
    /// <param name="function">The transformation function to apply to each element.</param>
    /// <returns>A new vector containing the transformed elements.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is similar to Select, but specifically designed for
    /// mathematical transformations. It applies a function to each element in your vector.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public new Vector<TResult> Transform<TResult>(Func<T, TResult> function)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        var resultArray = new TResult[Length];
        var span = _memory.Span;
        for (int i = 0; i < Length; i++)
        {
            resultArray[i] = function(span[i]);
        }
        return new Vector<TResult>(resultArray);
    }

    /// <summary>
    /// Applies a transformation function to each element of the vector, also providing the element's index.
    /// </summary>
    /// <typeparam name="TResult">The type of the elements in the resulting vector.</typeparam>
    /// <param name="function">The transformation function to apply to each element and its index.</param>
    /// <returns>A new vector containing the transformed elements.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Like Transform, but your function also receives the position (index)
    /// of each element. This is useful when the transformation depends on where the element is located
    /// in the vector.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public new Vector<TResult> Transform<TResult>(Func<T, int, TResult> function)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        var resultArray = new TResult[Length];
        var span = _memory.Span;
        for (int i = 0; i < Length; i++)
        {
            resultArray[i] = function(span[i], i);
        }
        return new Vector<TResult>(resultArray);
    }

    /// <summary>
    /// Creates a vector of the specified size with all elements set to one.
    /// </summary>
    /// <param name="size">The size of the vector.</param>
    /// <returns>A new vector with all elements set to one.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a vector filled with ones.
    /// It's commonly used in various mathematical operations and algorithms.</para>
    /// <para><b>Performance:</b> Uses SIMD-accelerated Fill operation.</para>
    /// </remarks>
    public override VectorBase<T> Ones(int size)
    {
        var result = new Vector<T>(size);
        _numOps.Fill(result.AsWritableSpanUnmarked(), _numOps.One);
        return result;
    }

    /// <summary>
    /// Creates an empty vector with zero elements.
    /// </summary>
    /// <returns>A new empty vector.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a vector with no elements (length of 0).
    /// It's useful as a starting point when you need to build a vector by adding elements.</para>
    /// </remarks>
    public new static Vector<T> Empty()
    {
        return new Vector<T>(0);
    }

    /// <summary>
    /// Extracts a portion of the vector as a new vector.
    /// </summary>
    /// <param name="startIndex">The zero-based index at which to start extraction.</param>
    /// <param name="length">The number of elements to extract.</param>
    /// <returns>A new vector containing the extracted elements.</returns>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when startIndex is negative or greater than or equal to the vector's length,
    /// or when length is negative or would extend beyond the end of the vector.
    /// </exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method lets you take a slice of your vector.
    /// For example, if you have a vector [1,2,3,4,5] and call GetSubVector(1,3),
    /// you'll get a new vector [2,3,4].</para>
    /// </remarks>
    public new Vector<T> GetSubVector(int startIndex, int length)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        // startIndex == Length is the empty slice at the end, as VectorBase.GetSubVector and Span.Slice allow;
        // rejecting it broke "everything after the first" on a one-element vector (GetSubVector(1, Length - 1)).
        if (startIndex < 0 || startIndex > this.Length)
            throw new ArgumentOutOfRangeException(nameof(startIndex), "Start index must be between 0 and the vector length (inclusive).");
        if (length < 0)
            throw new ArgumentOutOfRangeException(nameof(length), "Length cannot be negative.");
        if (startIndex + length > this.Length)
            throw new ArgumentOutOfRangeException(nameof(length), "The subvector would extend beyond the end of the vector.");

        Vector<T> subVector = new Vector<T>(length);
        // Use vectorized copy via Span slicing
        using var subVectorKeep1 = new KeepAliveScope(subVector);
        _numOps.Copy(_memory.Span.Slice(startIndex, length), subVector.AsWritableSpanUnmarked());
        return subVector;
    }

    /// <summary>
    /// Creates a new vector with a single value changed.
    /// </summary>
    /// <param name="index">The zero-based index of the element to change.</param>
    /// <param name="value">The new value to set.</param>
    /// <returns>A new vector with the specified element changed.</returns>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when index is negative or greater than or equal to the vector's length.
    /// </exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a copy of your vector with just one value changed.
    /// It's useful when you want to keep your original vector unchanged while working with a modified version.</para>
    /// </remarks>
    public new Vector<T> SetValue(int index, T value)
    {
        if (index < 0 || index >= this.Length)
            throw new ArgumentOutOfRangeException(nameof(index));

        Vector<T> newVector = new([.. this])
        {
            [index] = value
        };

        return newVector;
    }

    /// <summary>
    /// Computes the dot product (inner product) of this vector with another vector.
    /// </summary>
    /// <param name="other">The vector to compute the dot product with.</param>
    /// <returns>The scalar result of the dot product operation.</returns>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    /// <exception cref="ArgumentException">Thrown when vectors have different lengths.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> The dot product multiplies corresponding elements of two vectors
    /// and then adds all the results. For example, the dot product of [1, 2, 3] and [4, 5, 6]
    /// is (1*4) + (2*5) + (3*6) = 4 + 10 + 18 = 32. This is fundamental in machine learning for
    /// calculating similarities between vectors, projections, and in neural network operations.</para>
    /// <para><b>Performance:</b> This method uses SIMD-accelerated operations for float/double types
    /// via TensorPrimitives, providing 5-10x speedup for large vectors.</para>
    /// </remarks>
    public T DotProduct(Vector<T> other)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        using var keepOtherAlive = new KeepAliveScope(other); // reads other's storage directly below
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        if (this.Length != other.Length)
            throw new ArgumentException("Vectors must have the same length for dot product.", nameof(other));

        return _numOps.Dot(_memory.Span, other._memory.Span);
    }

    /// <summary>
    /// Calculates the Euclidean norm (magnitude) of the vector.
    /// </summary>
    /// <returns>The Euclidean norm of the vector.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> The norm is the "length" of a vector in multi-dimensional space.
    /// For a 2D vector [x,y], the norm is sqrt(x^2 + y^2), which is the same as the Pythagorean theorem.
    /// For higher dimensions, it's the square root of the sum of all squared components.</para>
    /// <para><b>Performance:</b> This method uses SIMD-accelerated dot product for float/double types
    /// via TensorPrimitives, providing 5-10x speedup for large vectors.</para>
    /// </remarks>
    public T Norm()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        // Use vectorized dot product: ||x|| = sqrt(x . x)
        var span = _memory.Span;
        T sumOfSquares = _numOps.Dot(span, span);
        return _numOps.Sqrt(sumOfSquares);
    }

    /// <summary>
    /// Divides each element of the vector by a scalar value.
    /// </summary>
    /// <param name="scalar">The scalar value to divide by.</param>
    /// <returns>A new vector with each element divided by the scalar.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This divides every number in your vector by the same value.
    /// For example, [10,20,30] divided by 10 gives [1,2,3].</para>
    /// <para><b>Performance:</b> This method uses SIMD-accelerated operations for float/double types
    /// via TensorPrimitives, providing 5-10x speedup for large vectors.</para>
    /// </remarks>
    public new Vector<T> Divide(T scalar)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        var result = VA.RentUninitialized<T>(this.Length);
        _numOps.DivideScalar(_memory.Span, scalar, result.AsWritableSpanUnmarked());
        return result;
    }

    /// <summary>
    /// Creates a new instance of the vector type with the specified size.
    /// </summary>
    /// <param name="size">The size of the new vector.</param>
    /// <returns>A new vector instance of the specified size.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is an internal method that helps create new vectors
    /// of the right type when performing operations.</para>
    /// </remarks>
    protected override VectorBase<T> CreateInstance(int size)
    {
        // Skip zero-init since callers always overwrite all elements (Add, Subtract, Multiply, etc.)
        return VA.RentUninitialized<T>(size);
    }

    /// <summary>
    /// Converts the vector to a byte array for storage or transmission.
    /// </summary>
    /// <returns>A byte array representing the serialized vector.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Serialization converts your vector into a format that can be
    /// saved to a file or sent over a network. This is useful when you want to save your
    /// trained model for later use.</para>
    /// </remarks>
    public byte[] Serialize()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        int len = Length;
        var bytes = new byte[checked(sizeof(int) + len * sizeof(double))];
        System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(0, sizeof(int)), len);

        var span = _memory.Span;
#if NET5_0_OR_GREATER
        if (typeof(T) == typeof(double) && BitConverter.IsLittleEndian)
        {
            var dSpan = System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(
                ref Unsafe.As<T, double>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(span)), len);
            System.Runtime.InteropServices.MemoryMarshal.AsBytes(dSpan).CopyTo(bytes.AsSpan(sizeof(int)));
            return bytes;
        }

        if (typeof(T) == typeof(float))
        {
            var fSpan = System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(
                ref Unsafe.As<T, float>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(span)), len);
            var dst = bytes.AsSpan(sizeof(int));
            for (int i = 0; i < len; i++)
                System.Buffers.Binary.BinaryPrimitives.WriteInt64LittleEndian(
                    dst.Slice(i * sizeof(double), sizeof(double)),
                    BitConverter.DoubleToInt64Bits((double)fSpan[i]));
            return bytes;
        }
#endif

        var dstGeneric = bytes.AsSpan(sizeof(int));
        for (int i = 0; i < len; i++)
        {
            double value = _numOps.ToDouble(span[i]);
            System.Buffers.Binary.BinaryPrimitives.WriteInt64LittleEndian(
                dstGeneric.Slice(i * sizeof(double), sizeof(double)),
                BitConverter.DoubleToInt64Bits(value));
        }
        return bytes;
    }

    /// <summary>
    /// Creates a vector from a previously serialized byte array.
    /// </summary>
    /// <param name="data">The byte array containing the serialized vector data.</param>
    /// <returns>A new vector created from the serialized data.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This converts a previously serialized vector back into
    /// a usable vector object. Use this when loading a saved model from a file.</para>
    /// </remarks>
    public static Vector<T> Deserialize(byte[] data)
    {
        if (data == null)
            throw new ArgumentNullException(nameof(data));
        if (data.Length < sizeof(int))
            throw new EndOfStreamException("Serialized vector data is too short to contain length header.");

        int length = System.Buffers.Binary.BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(0, sizeof(int)));
        int requiredBytes = checked(sizeof(int) + length * sizeof(double));
        if (data.Length < requiredBytes)
            throw new EndOfStreamException("Serialized vector data is truncated.");

        var result = new Vector<T>(length);
        var srcBytes = data.AsSpan(sizeof(int), length * sizeof(double));

#if NET5_0_OR_GREATER
        var dstSpan = result.AsWritableSpanUnmarked();
        if (typeof(T) == typeof(double) && BitConverter.IsLittleEndian)
        {
            var dDst = System.Runtime.InteropServices.MemoryMarshal.CreateSpan(
                ref Unsafe.As<T, double>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(dstSpan)), length);
            srcBytes.CopyTo(System.Runtime.InteropServices.MemoryMarshal.AsBytes(dDst));
            return result;
        }

        if (typeof(T) == typeof(float))
        {
            var fDst = System.Runtime.InteropServices.MemoryMarshal.CreateSpan(
                ref Unsafe.As<T, float>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(dstSpan)), length);
            for (int i = 0; i < length; i++)
            {
                long bits = System.Buffers.Binary.BinaryPrimitives.ReadInt64LittleEndian(
                    srcBytes.Slice(i * sizeof(double), sizeof(double)));
                fDst[i] = (float)BitConverter.Int64BitsToDouble(bits);
            }
            return result;
        }
#endif

        for (int i = 0; i < length; i++)
        {
            long bits = System.Buffers.Binary.BinaryPrimitives.ReadInt64LittleEndian(
                srcBytes.Slice(i * sizeof(double), sizeof(double)));
            result[i] = _numOps.FromDouble(BitConverter.Int64BitsToDouble(bits));
        }
        return result;
    }

    /// <summary>
    /// Multiplies each element of this vector with the corresponding element of another vector.
    /// </summary>
    /// <param name="other">The vector to multiply with.</param>
    /// <returns>A new vector containing the element-wise product.</returns>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    /// <exception cref="ArgumentException">
    /// Thrown when the vectors have different lengths.
    /// </exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This multiplies corresponding elements together.
    /// For example, [1,2,3] element-wise multiplied by [4,5,6] gives [4,10,18].
    /// This is different from dot product, which would give a single number (1*4 + 2*5 + 3*6 = 32).</para>
    /// <para><b>Performance:</b> This method uses SIMD-accelerated operations for float/double types
    /// via TensorPrimitives, providing 5-10x speedup for large vectors.</para>
    /// </remarks>
    public Vector<T> ElementwiseMultiply(Vector<T> other)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        using var keepOtherAlive = new KeepAliveScope(other); // reads other's storage directly below
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        if (this.Length != other.Length)
            throw new ArgumentException("Vectors must have the same length for element-wise multiplication.", nameof(other));

        var result = VA.RentUninitialized<T>(this.Length);
        _numOps.Multiply(_memory.Span, other._memory.Span, result.AsWritableSpanUnmarked());

        return result;
    }

    /// <summary>
    /// Creates a vector with sequential values starting from a specified value.
    /// </summary>
    /// <param name="start">The starting value.</param>
    /// <param name="count">The number of elements in the vector.</param>
    /// <returns>A new vector with sequential values.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a vector with evenly spaced values.
    /// For example, Range(1, 5) creates [1,2,3,4,5]. This is useful for creating
    /// indices or x-values for plotting.</para>
    /// </remarks>
    public static Vector<T> Range(int start, int count)
    {
        Vector<T> result = new Vector<T>(count);
        for (int i = 0; i < count; i++)
        {
            result[i] = _numOps.FromDouble(start + i);
        }

        return result;
    }

    /// <summary>
    /// Extracts a portion of the vector as a new vector.
    /// </summary>
    /// <param name="startIndex">The zero-based index at which to start extraction.</param>
    /// <param name="length">The number of elements to extract.</param>
    /// <returns>A new vector containing the extracted elements.</returns>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when startIndex is negative, length is negative, or the subvector would extend beyond the end of the vector.
    /// </exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method delegates to GetSubVector and provides the same functionality.
    /// It lets you extract a portion of your vector as a new vector.</para>
    /// </remarks>
    public Vector<T> Subvector(int startIndex, int length)
    {
        return GetSubVector(startIndex, length);
    }

    /// <summary>
    /// Searches for a specified value in a sorted vector.
    /// </summary>
    /// <param name="value">The value to search for.</param>
    /// <returns>
    /// The index of the specified value if found; otherwise, a negative number that is the bitwise
    /// complement of the index of the next element that is larger than value or the bitwise complement
    /// of the vector's length if there is no larger element.
    /// </returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method quickly finds a value in a sorted vector.
    /// It returns the position if found. If not found, it returns a negative number that tells
    /// you where the value would be if it were in the vector. The vector must be sorted
    /// for this to work correctly.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public int BinarySearch(T value)
    {
        IComparer<T> comparer = Comparer<T>.Default;
        int low = 0;
        int high = Length - 1;

        while (low <= high)
        {
            int mid = low + ((high - low) >> 1);
            int comparison = comparer.Compare(this[mid], value);

            if (comparison == 0)
                return mid;
            else if (comparison < 0)
                low = mid + 1;
            else
                high = mid - 1;
        }

        return ~low;
    }

    /// <summary>
    /// Extracts a portion of the vector as a new vector.
    /// </summary>
    /// <param name="startIndex">The zero-based index at which to start extraction.</param>
    /// <param name="count">The number of elements to extract.</param>
    /// <returns>A new vector containing the extracted elements.</returns>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when startIndex is negative or beyond the vector's bounds,
    /// or when count is negative or would extend beyond the end of the vector.
    /// </exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method delegates to GetSubVector and provides the same functionality.
    /// For example, if you have a vector [1,2,3,4,5] and call GetRange(1,3), you'll get a new vector [2,3,4].</para>
    /// </remarks>
    public Vector<T> GetRange(int startIndex, int count)
    {
        return GetSubVector(startIndex, count);
    }

    /// <summary>
    /// Finds the index of the maximum value in the vector.
    /// </summary>
    /// <returns>The zero-based index of the maximum value in the vector.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the vector is empty.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method tells you the position of the largest number in your vector.
    /// For example, in the vector [3,8,2,5], the maximum value is 8, which is at index 1.</para>
    /// </remarks>
    public int IndexOfMax()
    {
        if (this.Length == 0)
            throw new InvalidOperationException("Vector is empty");

        int maxIndex = 0;
        T maxValue = this[0];
        var _numOps = MathHelper.GetNumericOperations<T>();

        for (int i = 1; i < this.Length; i++)
        {
            if (_numOps.GreaterThan(this[i], maxValue))
            {
                maxValue = this[i];
                maxIndex = i;
            }
        }

        return maxIndex;
    }

    /// <summary>
    /// Computes the outer product of two vectors.
    /// </summary>
    /// <param name="other">The second vector for the outer product.</param>
    /// <returns>A matrix representing the outer product of the two vectors.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> The outer product creates a matrix by multiplying each element of the first vector
    /// with every element of the second vector. For example, if you have vectors [1,2] and [3,4,5], 
    /// the result will be a 2ÃƒÆ’Ã‚Â¯Ãƒâ€šÃ‚Â¿Ãƒâ€šÃ‚Â½3 matrix:
    /// [1ÃƒÆ’Ã‚Â¯Ãƒâ€šÃ‚Â¿Ãƒâ€šÃ‚Â½3, 1ÃƒÆ’Ã‚Â¯Ãƒâ€šÃ‚Â¿Ãƒâ€šÃ‚Â½4, 1ÃƒÆ’Ã‚Â¯Ãƒâ€šÃ‚Â¿Ãƒâ€šÃ‚Â½5]
    /// [2ÃƒÆ’Ã‚Â¯Ãƒâ€šÃ‚Â¿Ãƒâ€šÃ‚Â½3, 2ÃƒÆ’Ã‚Â¯Ãƒâ€šÃ‚Â¿Ãƒâ€šÃ‚Â½4, 2ÃƒÆ’Ã‚Â¯Ãƒâ€šÃ‚Â¿Ãƒâ€šÃ‚Â½5]
    /// which equals:
    /// [3, 4, 5]
    /// [6, 8, 10]</para>
    /// </remarks>
    public Matrix<T> OuterProduct(Vector<T> other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));
        using var keepThis = new KeepAliveScope(this);
        using var keepOther = new KeepAliveScope(other);
        int m = this.Length;
        int n = other.Length;

        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
        {
            Matrix<T> fastResult = MatrixAllocator.RentUninitialized<T>(m, n);
            var thisSpan = _memory.Span;
            var otherSpan = other.AsSpanUnmarked();
            for (int i = 0; i < m; i++)
                _numOps.MultiplyScalar(otherSpan, thisSpan[i], fastResult.GetRowSpan(i));
            return fastResult;
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        Matrix<T> result = new(m, n);

        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                result[i, j] = numOps.Multiply(this[i], other[j]);
            }
        }

        return result;
    }

    /// <summary>
    /// Extracts a segment of the vector using LINQ operations.
    /// </summary>
    /// <param name="startIndex">The zero-based index at which to start extraction.</param>
    /// <param name="length">The number of elements to extract.</param>
    /// <returns>A new vector containing the extracted elements.</returns>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when startIndex is negative or beyond the vector's bounds,
    /// or when length is negative or would extend beyond the end of the vector.
    /// </exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method delegates to GetSubVector and provides the same functionality.
    /// It extracts a portion of your vector starting at a specific position and taking a certain number of elements.</para>
    /// </remarks>
    public Vector<T> GetSegment(int startIndex, int length)
    {
        return GetSubVector(startIndex, length);
    }

    /// <summary>
    /// Creates a new instance of the vector class with the specified _data.
    /// </summary>
    /// <param name="_data">The array of _data to initialize the vector with.</param>
    /// <returns>A new vector containing the specified _data.</returns>
    protected override VectorBase<T> CreateInstance(T[] _data)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        return new Vector<T>(_data);
    }

    /// <summary>
    /// Creates a new instance of the vector class with the specified size and default values.
    /// </summary>
    /// <typeparam name="TResult">The type of elements in the new vector.</typeparam>
    /// <param name="size">The size of the new vector.</param>
    /// <returns>A new vector of the specified size.</returns>
    protected override VectorBase<TResult> CreateInstance<TResult>(int size)
    {
        return new Vector<TResult>(size);
    }

    /// <summary>
    /// Creates a new vector of the specified size filled with cryptographically secure random values between 0 and 1.
    /// Uses SIMD-accelerated bulk crypto RNG for high throughput.
    /// </summary>
    /// <param name="size">The size of the vector to create.</param>
    /// <returns>A new vector filled with random values.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a vector of a specific size where each element
    /// is a random number between 0 and 1. This is useful for initializing vectors for machine learning algorithms.</para>
    /// <para>For maximum speed without crypto guarantees, use <see cref="CreateFastRandom(int)"/>.</para>
    /// </remarks>
    public static Vector<T> CreateRandom(int size)
    {
        var vector = new Vector<T>(size);
        using var vectorKeep1 = new KeepAliveScope(vector);
        Helpers.SimdRandom.SecureFillUniform(vector.AsWritableSpanUnmarked());

        return vector;
    }

    /// <summary>
    /// Creates a new vector filled with non-cryptographic random values between 0 and 1.
    /// Uses SimdRandom (xoshiro256** PRNG) for maximum throughput on ML hot paths.
    /// Not cryptographically secure — use <see cref="CreateRandom(int)"/> for security-sensitive applications.
    /// </summary>
    /// <param name="size">The size of the vector to create.</param>
    /// <returns>A new vector filled with random values.</returns>
    public static Vector<T> CreateFastRandom(int size)
    {
        var vector = new Vector<T>(size);
        var rng = new Helpers.SimdRandom();
        using var vectorKeep2 = new KeepAliveScope(vector);
        rng.FillUniform(vector.AsWritableSpanUnmarked());

        return vector;
    }

    /// <summary>
    /// Creates a new vector filled with cryptographically secure random values between 0 and 1.
    /// Use this when security guarantees are required (tokens, keys, salts).
    /// For ML weight initialization, prefer <see cref="CreateRandom(int)"/> which is faster.
    /// </summary>
    /// <param name="size">The size of the vector to create.</param>
    /// <returns>A new vector filled with cryptographically secure random values.</returns>
    public static Vector<T> CreateSecureRandom(int size)
    {
        var vector = new Vector<T>(size);
        using var vectorKeep3 = new KeepAliveScope(vector);
        Helpers.SimdRandom.SecureFillUniform(vector.AsWritableSpanUnmarked());

        return vector;
    }

    /// <summary>
    /// Creates a new vector of the specified size filled with random values using the specified random number generator.
    /// </summary>
    /// <param name="random">The random number generator to use. Pass a seeded Random for reproducible results.</param>
    /// <param name="size">The size of the vector to create.</param>
    /// <returns>A new vector filled with random values between 0 and 1.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This overload lets you control the random source for reproducible results.
    /// Use <c>new Random(42)</c> to always get the same vector values.</para>
    /// </remarks>
    public static Vector<T> CreateRandom(Random random, int size)
    {
        if (random == null)
            throw new ArgumentNullException(nameof(random));

        Vector<T> vector = new(size);
        for (int i = 0; i < size; i++)
        {
            vector[i] = _numOps.FromDouble(random.NextDouble());
        }

        return vector;
    }

    /// <summary>
    /// Creates a new vector of the specified size filled with random values between the specified minimum and maximum values.
    /// </summary>
    /// <param name="size">The size of the vector to create.</param>
    /// <param name="min">The minimum value for the random numbers (default is -1.0).</param>
    /// <param name="max">The maximum value for the random numbers (default is 1.0).</param>
    /// <returns>A new vector filled with random values within the specified range.</returns>
    /// <exception cref="ArgumentException">Thrown when min is greater than or equal to max.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a vector of a specific size where each element
    /// is a random number between the minimum and maximum values you specify. For example, CreateRandom(3, 0, 10)
    /// might create a vector like [2.7, 9.1, 4.3] with random values between 0 and 10.</para>
    /// </remarks>
    public static Vector<T> CreateRandom(int size, double min = -1.0, double max = 1.0)
    {
        if (min >= max)
            throw new ArgumentException("Minimum value must be less than maximum value");

        var vector = new Vector<T>(size);
        var rng = new Helpers.SimdRandom();
        using var vectorKeep4 = new KeepAliveScope(vector);
        rng.FillUniformRange(vector.AsWritableSpanUnmarked(), min, max);

        return vector;
    }

    /// <summary>
    /// Creates a standard basis vector of the specified size with a 1 at the specified index and 0s elsewhere.
    /// </summary>
    /// <param name="size">The size of the vector to create.</param>
    /// <param name="index">The index at which to place the value 1.</param>
    /// <returns>A new standard basis vector.</returns>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when size is negative or when index is negative or greater than or equal to size.
    /// </exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> A standard basis vector has a 1 at one position and 0s everywhere else.
    /// For example, CreateStandardBasis(3, 1) creates the vector [0,1,0]. These vectors are important in
    /// linear algebra and are used to represent directions in space.</para>
    /// </remarks>
    public static Vector<T> CreateStandardBasis(int size, int index)
    {
        if (size < 0)
            throw new ArgumentOutOfRangeException(nameof(size), "Size must be non-negative.");
        if (index < 0 || index >= size)
            throw new ArgumentOutOfRangeException(nameof(index), "Index must be within the bounds of the vector.");

        var vector = new Vector<T>(size)
        {
            [index] = _numOps.One
        };

        return vector;
    }

    /// <summary>
    /// Creates a unit vector in the same direction as this vector.
    /// </summary>
    /// <returns>A new vector with length 1 in the same direction as this vector.</returns>
    /// <exception cref="InvalidOperationException">Thrown when trying to normalize a zero vector.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Normalizing a vector means changing its length to 1 while keeping its direction.
    /// This is useful in many algorithms where only the direction matters, not the magnitude.
    /// For example, normalizing [3,4] gives [0.6,0.8] because 0.6ÃƒÆ’Ã‚Â¯Ãƒâ€šÃ‚Â¿Ãƒâ€šÃ‚Â½ + 0.8ÃƒÆ’Ã‚Â¯Ãƒâ€šÃ‚Â¿Ãƒâ€šÃ‚Â½ = 1.</para>
    /// </remarks>
    public Vector<T> Normalize()
    {
        T norm = this.Norm();
        if (_numOps.Equals(norm, _numOps.Zero))
        {
            throw new InvalidOperationException("Cannot normalize a zero vector.");
        }

        return this.Divide(norm);
    }

    /// <summary>
    /// Normalizes the vector, or returns a zero vector if the norm is zero.
    /// </summary>
    /// <returns>A normalized vector or a zero vector.</returns>
    public Vector<T> SafeNormalize()
    {
        T norm = this.Norm();
        if (_numOps.Equals(norm, _numOps.Zero))
        {
            return new Vector<T>(Length);
        }

        return this.Divide(norm);
    }

    /// <summary>
    /// Returns the indices of all non-zero elements in the vector.
    /// </summary>
    /// <returns>An enumerable collection of indices where the vector has non-zero values.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method finds the positions of all elements in your vector that are not zero.
    /// For example, in the vector [0,5,0,3,0], this would return the indices 1 and 3, since those are the positions
    /// of the non-zero values (5 and 3).</para>
    /// </remarks>
    public IEnumerable<int> NonZeroIndices()
    {
        var _numOps = MathHelper.GetNumericOperations<T>();
        for (int i = 0; i < Length; i++)
        {
            if (!_numOps.Equals(this[i], _numOps.Zero))
            {
                yield return i;
            }
        }
    }

    /// <summary>
    /// Transposes this vector into an nx1 column matrix.
    /// </summary>
    /// <returns>A matrix with n rows and 1 column, where n is the length of this vector.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method transforms your vector into a column matrix.
    /// A vector [1,2,3] becomes the matrix:
    /// [[1],
    ///  [2],
    ///  [3]]
    /// This is the standard mathematical interpretation of transposing a row vector to a column vector.
    /// Useful when you need to perform matrix operations that require column vectors.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public Matrix<T> Transpose()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
        {
            var fast = MatrixAllocator.RentUninitialized<T>(Length, 1);
            _memory.Span.CopyTo(fast.AsWritableSpanUnmarked());
            return fast;
        }
        var result = new Matrix<T>(Length, 1);
        var span = _memory.Span;
        for (int i = 0; i < Length; i++)
        {
            result[i, 0] = span[i];
        }
        return result;
    }

    /// <summary>
    /// Creates a row matrix by appending a value to this vector.
    /// </summary>
    /// <param name="value">The value to append at the end of the vector.</param>
    /// <returns>A 1×(N+1) row matrix containing the vector elements followed by the appended value.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a row matrix from your vector with an extra value at the end.
    /// For example, if your vector is [1,2,3] and the value is 5, the result will be:
    /// [[1, 2, 3, 5]]
    /// This is particularly useful in machine learning when adding a bias term to feature vectors.
    /// A feature vector [x1, x2, x3] becomes [x1, x2, x3, 1] for linear regression with bias.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public Matrix<T> AppendAsMatrix(T value)
    {
        using var keepThis = new KeepAliveScope(this);
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
        {
            var fast = MatrixAllocator.RentUninitialized<T>(1, Length + 1);
            var dst = fast.AsWritableSpanUnmarked();
            _memory.Span.CopyTo(dst);
            dst[Length] = value;
            return fast;
        }
        var result = new Matrix<T>(1, Length + 1);
        for (int i = 0; i < Length; i++)
        {
            result[0, i] = this[i];
        }
        result[0, Length] = value;

        return result;
    }

    /// <summary>
    /// Creates a new vector containing only the elements at the specified indices.
    /// </summary>
    /// <param name="indices">The indices of elements to include in the new vector.</param>
    /// <returns>A new vector containing only the elements at the specified indices.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method lets you pick specific elements from your vector by their positions.
    /// For example, if your vector is [10,20,30,40,50] and you specify indices [1,3], the result will be [20,40].</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public Vector<T> GetElements(IEnumerable<int> indices)
    {
        var indexList = indices.ToList();
        var newVector = new T[indexList.Count];
        for (int i = 0; i < indexList.Count; i++)
        {
            newVector[i] = this[indexList[i]];
        }

        return new Vector<T>(newVector);
    }

    /// <summary>
    /// Creates a new vector with one element removed at the specified index.
    /// </summary>
    /// <param name="index">The zero-based index of the element to remove.</param>
    /// <returns>A new vector with the element at the specified index removed.</returns>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when the index is negative or greater than or equal to the vector's length.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a new vector that's identical to your original vector,
    /// but with one element removed. For example, if your vector is [1,2,3,4] and you remove the element at index 1,
    /// the result will be [1,3,4].</para>
    /// </remarks>
    public Vector<T> RemoveAt(int index)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (index < 0 || index >= Length)
            throw new ArgumentOutOfRangeException(nameof(index));

        var newData = new T[Length - 1];
        var sourceSpan = _memory.Span;
        sourceSpan.Slice(0, index).CopyTo(newData.AsSpan());
        sourceSpan.Slice(index + 1).CopyTo(newData.AsSpan(index));

        return new Vector<T>(newData);
    }

    /// <summary>
    /// Counts the number of non-zero elements in the vector.
    /// </summary>
    /// <returns>The count of non-zero elements.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method tells you how many elements in your vector are not zero.
    /// For example, in the vector [0,5,0,3,0], there are 2 non-zero elements (5 and 3).</para>
    /// </remarks>
    public int NonZeroCount()
    {
        return NonZeroIndices().Count();
    }

    /// <summary>
    /// Sets all elements of the vector to the specified value.
    /// </summary>
    /// <param name="value">The value to set for all elements.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method changes every element in your vector to the same value.
    /// For example, if your vector is [1,2,3] and you call Fill(5), your vector will become [5,5,5].</para>
    /// <para><b>Performance:</b> This method uses SIMD-accelerated fill operation for float/double types,
    /// providing 5-10x speedup for large vectors.</para>
    /// </remarks>
    public void Fill(T value)
    {
        _numOps.Fill(AsWritableSpan(), value);
    }

    /// <summary>
    /// Combines multiple vectors into a single vector by placing them one after another.
    /// </summary>
    /// <param name="vectors">The vectors to concatenate.</param>
    /// <returns>A new vector containing all elements from the input vectors in sequence.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method joins multiple vectors together end-to-end.
    /// For example, if you concatenate [1,2] and [3,4,5], the result will be [1,2,3,4,5].</para>
    /// </remarks>
    public static Vector<T> Concatenate(params Vector<T>[] vectors)
    {
        using var keepVectorsAlive = new KeepAliveScope(vectors); // the loop below reads each vector's storage directly
        int totalSize = vectors.Sum(v => v.Length);
        Vector<T> result = new(totalSize);

        int offset = 0;
        foreach (var vector in vectors)
        {
            // Use vectorized copy for each vector segment
            _numOps.Copy(vector._memory.Span, result._memory.Span.Slice(offset, vector.Length));
            offset += vector.Length;
        }

        return result;
    }

    /// <summary>
    /// Combines a list of vectors into a single vector by placing them one after another.
    /// </summary>
    /// <param name="vectors">The list of vectors to concatenate.</param>
    /// <returns>A new vector containing all elements from the input vectors in sequence.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method is similar to the other Concatenate method but accepts
    /// a list of vectors instead of individual parameters. It joins all vectors in the list together end-to-end.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public static Vector<T> Concatenate(List<Vector<T>> vectors)
    {
        if (vectors.Count == 0)
            return new Vector<T>(0);

        Vector<T> result = vectors[0];
        for (int i = 1; i < vectors.Count; i++)
        {
            result = Vector<T>.Concatenate(result, vectors[i]);
        }

        return result;
    }

    /// <summary>
    /// Adds another vector to this vector.
    /// </summary>
    /// <param name="other">The vector to add.</param>
    /// <returns>A new vector that is the sum of this vector and the other vector.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method adds two vectors together element by element.
    /// For example, adding [1,2,3] and [4,5,6] gives [5,7,9].</para>
    /// <para><b>Performance:</b> Uses SIMD-accelerated operations with single allocation.</para>
    /// </remarks>
    public new Vector<T> Add(VectorBase<T> other)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (Length != other.Length)
            throw new ArgumentException("Vectors must have the same length");

        var result = VA.RentUninitialized<T>(Length);
        using var otherKeep1 = new KeepAliveScope(other);
        _numOps.Add(_memory.Span, other.AsSpanUnmarked(), result.AsWritableSpanUnmarked());
        return result;
    }

    /// <summary>
    /// Subtracts another vector from this vector.
    /// </summary>
    /// <param name="other">The vector to subtract.</param>
    /// <returns>A new vector that is the difference of this vector and the other vector.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method subtracts one vector from another element by element.
    /// For example, subtracting [4,5,6] from [10,10,10] gives [6,5,4].</para>
    /// <para><b>Performance:</b> Uses SIMD-accelerated operations with single allocation.</para>
    /// </remarks>
    public new Vector<T> Subtract(VectorBase<T> other)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (Length != other.Length)
            throw new ArgumentException("Vectors must have the same length");

        var result = VA.RentUninitialized<T>(Length);
        using var otherKeep2 = new KeepAliveScope(other);
        _numOps.Subtract(_memory.Span, other.AsSpanUnmarked(), result.AsWritableSpanUnmarked());
        return result;
    }

    /// <summary>
    /// Multiplies this vector by a scalar value.
    /// </summary>
    /// <param name="scalar">The scalar value to multiply by.</param>
    /// <returns>A new vector with each element multiplied by the scalar.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method multiplies every element in your vector by the same number.
    /// For example, multiplying [1,2,3] by 2 gives [2,4,6].</para>
    /// <para><b>Performance:</b> Uses SIMD-accelerated operations with single allocation.</para>
    /// </remarks>
    public new Vector<T> Multiply(T scalar)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        var result = VA.RentUninitialized<T>(Length);
        _numOps.MultiplyScalar(_memory.Span, scalar, result.AsWritableSpanUnmarked());
        return result;
    }

    /// <summary>
    /// Adds two vectors together.
    /// </summary>
    /// <param name="left">The first vector.</param>
    /// <param name="right">The second vector.</param>
    /// <returns>A new vector that is the sum of the two vectors.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This operator lets you use the + symbol to add two vectors together.
    /// For example, you can write "result = vectorA + vectorB" instead of "result = vectorA.Add(vectorB)".</para>
    /// </remarks>
    public static Vector<T> operator +(Vector<T> left, Vector<T> right)
    {
        return left.Add(right);
    }

    /// <summary>
    /// Adds a scalar value to each element of the vector.
    /// </summary>
    /// <param name="vector">The vector to add the scalar to.</param>
    /// <param name="scalar">The scalar value to add to each element.</param>
    /// <returns>A new vector with the scalar added to each element.</returns>
    /// <exception cref="ArgumentNullException">Thrown when the vector is null.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This operator lets you add a single number to every element in your vector.
    /// For example, if your vector is [1,2,3] and you add 5, the result will be [6,7,8].</para>
    /// <para><b>Performance:</b> This operator uses SIMD-accelerated operations for float/double types
    /// via TensorPrimitives, providing 5-10x speedup for large vectors.</para>
    /// </remarks>
    public static Vector<T> operator +(Vector<T> vector, T scalar)
    {
        using var keepVectorAlive = new KeepAliveScope(vector); // reads vector's storage directly below
        if (vector == null)
            throw new ArgumentNullException(nameof(vector));

        var result = VA.RentUninitialized<T>(vector.Length);
        _numOps.AddScalar(vector._memory.Span, scalar, result.AsWritableSpanUnmarked());
        return result;
    }

    /// <summary>
    /// Subtracts a scalar value from each element of the vector.
    /// </summary>
    /// <param name="vector">The vector to subtract the scalar from.</param>
    /// <param name="scalar">The scalar value to subtract from each element.</param>
    /// <returns>A new vector with the scalar subtracted from each element.</returns>
    /// <exception cref="ArgumentNullException">Thrown when the vector is null.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This operator lets you subtract a single number from every element in your vector.
    /// For example, if your vector is [5,7,9] and you subtract 2, the result will be [3,5,7].</para>
    /// <para><b>Performance:</b> This operator uses SIMD-accelerated operations for float/double types
    /// via TensorPrimitives, providing 5-10x speedup for large vectors.</para>
    /// </remarks>
    public static Vector<T> operator -(Vector<T> vector, T scalar)
    {
        using var keepVectorAlive = new KeepAliveScope(vector); // reads vector's storage directly below
        if (vector == null)
            throw new ArgumentNullException(nameof(vector));

        var result = VA.RentUninitialized<T>(vector.Length);
        _numOps.SubtractScalar(vector._memory.Span, scalar, result.AsWritableSpanUnmarked());
        return result;
    }

    /// <summary>
    /// Subtracts one vector from another.
    /// </summary>
    /// <param name="left">The vector to subtract from (minuend).</param>
    /// <param name="right">The vector to subtract (subtrahend).</param>
    /// <returns>A new vector that is the difference of the two vectors.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This operator lets you use the - symbol to subtract one vector from another.
    /// For example, you can write "result = vectorA - vectorB" instead of "result = vectorA.Subtract(vectorB)".
    /// The subtraction happens element by element, so [10,20,30] - [1,2,3] gives [9,18,27].</para>
    /// </remarks>
    public static Vector<T> operator -(Vector<T> left, Vector<T> right)
    {
        return left.Subtract(right);
    }

    /// <summary>
    /// Multiplies each element of the vector by a scalar value.
    /// </summary>
    /// <param name="vector">The vector to multiply.</param>
    /// <param name="scalar">The scalar value to multiply by.</param>
    /// <returns>A new vector with each element multiplied by the scalar.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This operator lets you use the * symbol to multiply every element in your vector by a number.
    /// For example, you can write "result = vector * 2" to double every value in your vector.
    /// So [1,2,3] * 2 gives [2,4,6].</para>
    /// </remarks>
    public static Vector<T> operator *(Vector<T> vector, T scalar)
    {
        return vector.Multiply(scalar);
    }

    /// <summary>
    /// Multiplies a scalar value by each element of the vector.
    /// </summary>
    /// <param name="scalar">The scalar value to multiply by.</param>
    /// <param name="vector">The vector to multiply.</param>
    /// <returns>A new vector with each element multiplied by the scalar.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This operator is the same as the previous one, but allows you to write the scalar first.
    /// For example, you can write "result = 2 * vector" instead of "result = vector * 2".
    /// Both will give the same result, like [2,4,6] for a vector [1,2,3].</para>
    /// </remarks>
    public static Vector<T> operator *(T scalar, Vector<T> vector)
    {
        return vector * scalar;
    }

    /// <summary>
    /// Divides each element of the vector by a scalar value.
    /// </summary>
    /// <param name="vector">The vector to divide.</param>
    /// <param name="scalar">The scalar value to divide by.</param>
    /// <returns>A new vector with each element divided by the scalar.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This operator lets you divide every element in your vector by a number.
    /// For example, if your vector is [10,20,30] and you divide by 10, the result will be [1,2,3].</para>
    /// </remarks>
    public static Vector<T> operator /(Vector<T> vector, T scalar)
    {
        return vector.Divide(scalar);
    }

    /// <summary>
    /// Implicitly converts a vector to an array of its elements.
    /// </summary>
    /// <param name="vector">The vector to convert.</param>
    /// <returns>An array containing the vector's elements.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This operator allows a vector to be used anywhere an array is expected.
    /// For example, if you have a method that takes an array as a parameter, you can pass a vector directly
    /// without having to manually convert it to an array first.</para>
    /// </remarks>
    public static implicit operator T[](Vector<T> vector)
    {
        return vector.ToArray();
    }

    /// <summary>
    /// Creates a new vector from an array of values.
    /// </summary>
    /// <param name="array">The array of values to create the vector from.</param>
    /// <returns>A new vector containing the values from the array.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a vector from an existing array of numbers.
    /// For example, if you have an array [1,2,3], you can create a vector with the same values
    /// by calling Vector.FromArray([1,2,3]).</para>
    /// </remarks>
    public static Vector<T> FromArray(T[] array)
    {
        return new Vector<T>(array);
    }

    /// <summary>
    /// Creates a vector that wraps an existing array without copying.
    /// The vector shares the same memory as the array — mutations to either are visible to both.
    /// </summary>
    /// <param name="array">The array to wrap. Must not be null.</param>
    /// <returns>A new Vector{T} backed by the same memory as the input array.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Unlike <see cref="FromArray"/> which copies the data, Wrap shares
    /// the same memory. Changes to the array will be reflected in the vector and vice versa.
    /// Use this for zero-copy integration when you already have data in an array.</para>
    /// <para><b>Writes to the array:</b> after changing the array directly while a tensor uses this vector, call
    /// <see cref="TensorBase{T}.MarkModified"/> on that tensor; until then an operation can use the old values.</para>
    /// </remarks>
    public static Vector<T> Wrap(T[] array)
    {
        if (array == null)
            throw new ArgumentNullException(nameof(array));
        return FromMemory(new Memory<T>(array));
    }

    /// <summary>
    /// Creates a vector that wraps a slice of an existing array without copying.
    /// </summary>
    /// <param name="array">The array to wrap.</param>
    /// <param name="offset">The starting index within the array.</param>
    /// <param name="length">The number of elements to include.</param>
    /// <returns>A Vector{T} backed by the specified region of the array.</returns>
    public static Vector<T> Wrap(T[] array, int offset, int length)
    {
        if (array == null)
            throw new ArgumentNullException(nameof(array));
        return FromMemory(new Memory<T>(array, offset, length));
    }

    /// <summary>
    /// Creates a new vector from any collection of values.
    /// </summary>
    /// <param name="enumerable">The collection of values to create the vector from.</param>
    /// <returns>A new vector containing the values from the collection.</returns>
    /// <exception cref="ArgumentNullException">Thrown when the collection is null.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a vector from any collection of numbers.
    /// It's more flexible than FromArray or FromList because it works with any type of collection.
    /// For example, you could use it with a Queue, Stack, or any other collection type in C#.</para>
    /// <para>The method is smart enough to use the most efficient approach based on what type of collection you provide.</para>
    /// </remarks>
    public static Vector<T> FromEnumerable(IEnumerable<T> enumerable)
    {
        if (enumerable == null)
            throw new ArgumentNullException(nameof(enumerable));
        if (enumerable is T[] arr)
            return FromArray(arr);
        if (enumerable is List<T> list)
            return FromList(list);
        var tempList = enumerable.ToList();
        return FromList(tempList);
    }

    /// <summary>
    /// Creates a new vector from a list of values.
    /// </summary>
    /// <param name="list">The list of values to create the vector from.</param>
    /// <returns>A new vector containing the values from the list.</returns>
    /// <exception cref="ArgumentNullException">Thrown when the list is null.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a vector from a List collection.
    /// Lists are one of the most common collection types in C#, so this method provides
    /// a convenient and efficient way to convert your list _data into a vector for mathematical operations.</para>
    /// </remarks>
    public static Vector<T> FromList(List<T> list)
    {
        if (list == null)
            throw new ArgumentNullException(nameof(list));
        return new Vector<T>(list);
    }

    /// <summary>
    /// Returns a rank-1 <see cref="Tensor{T}"/> that shares the same backing
    /// memory as this vector — zero-copy. Mutations to either are visible in
    /// the other. The returned tensor has shape <c>[Length]</c>.
    /// Forces CPU materialization for deferred vectors if needed.
    /// </summary>
    public Tensor<T> AsTensor()
    {
        return Tensor<T>.FromMemory(AsWritableMemory(), [Length]);
    }
}
