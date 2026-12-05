using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// The single hand-off from read-only tensor memory to the array a SIMD leaf kernel takes.
/// </summary>
/// <remarks>
/// <para>
/// Leaf kernels keep <c>T[]</c> operands because <c>System.Numerics.Vector&lt;T&gt;(T[], int)</c> loads are the fastest
/// form on every target, including net471 and netstandard2.0 (measured: read-only spans matched arrays on vector loads
/// and were 17-37% slower on strided and scalar loops). The array this returns is the tensor's live storage whenever the
/// memory starts at the start of its array, so it must never be written: the read-only analyzer (TENS0050) allows the
/// result only into a <see cref="ReadOnlyOperandAttribute"/> parameter, a local it then tracks, a <c>fixed</c> pointer it
/// limits to loads, or an allowlisted read.
/// </para>
/// <para>
/// The returned array can be longer than the memory (a pooled bucket): index by the tensor's length, never by the array's.
/// Memory that starts partway into its array, or that is not array-backed, is copied.
/// </para>
/// </remarks>
internal static class ReadOnlyKernelArray
{
    /// <summary>The array behind <paramref name="memory"/> for reading, or a copy when no array starts where it does.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static T[] Of<T>(ReadOnlyMemory<T> memory)
    {
        if (MemoryMarshal.TryGetArray(memory, out var segment) && segment.Array is { } array && segment.Offset == 0)
            return array;
        return memory.ToArray();
    }

    /// <summary>
    /// The array behind <paramref name="memory"/> for reading when it is exactly that long, or a copy of exactly its
    /// length. For consumers that take the array's length as the element count (a device upload sizes its buffer by it).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static T[] OfExact<T>(ReadOnlyMemory<T> memory)
    {
        if (MemoryMarshal.TryGetArray(memory, out var segment) && segment.Array is { } array && segment.Offset == 0
            && segment.Count == array.Length)
            return array;
        return memory.ToArray();
    }

    /// <summary>
    /// The array behind <paramref name="memory"/> for reading, with the memory's start in it as
    /// <paramref name="offset"/>; null (offset 0) when the memory is not array-backed. Never copies: for consumers that
    /// index from an offset, and for identity lookups of the backing array.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static T[]? Backing<T>(ReadOnlyMemory<T> memory, out int offset)
    {
        if (MemoryMarshal.TryGetArray(memory, out var segment) && segment.Array is { } array)
        {
            offset = segment.Offset;
            return array;
        }
        offset = 0;
        return null;
    }

    /// <summary>True when <paramref name="memory"/> is exactly the whole of its backing array.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool IsExact<T>(ReadOnlyMemory<T> memory)
        => MemoryMarshal.TryGetArray(memory, out var segment) && segment.Array is { } array && segment.Offset == 0
           && segment.Count == array.Length;
}
