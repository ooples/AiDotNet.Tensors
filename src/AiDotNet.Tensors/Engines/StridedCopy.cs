using System;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Copies a box of values between two flat buffers. Every operation that only moves values (padding, slicing, flipping,
/// repeating, writing a slice, and their gradients) is one or more such boxes.
/// </summary>
/// <remarks>
/// The offsets are worked out once per row and a row of neighboring values is one block copy. Working them out for every
/// value costs 20 to 600 times a plain copy.
/// </remarks>
internal static class StridedCopy
{
    // Values one parallel chunk moves at least.
    private const int ChunkValues = 16384;

    // Below this length a loop over the last axis costs more per row than its values do.
    private const int ShortRow = 8;

    /// <summary>
    /// Copies the box of the given extents. A stride may be negative (that axis runs backwards) and a source stride may be
    /// zero (that axis repeats a value). No two values of the box may land on the same place in <paramref name="dst"/>.
    /// </summary>
    internal static void Copy<T>(
        [ReadOnlyOperand] T[] src, int srcOffset, int[] srcStrides, T[] dst, int dstOffset, int[] dstStrides, int[] extents)
    {
        // Leave out axes of length one and join neighbors that continue each other in both buffers.
        var ext = new int[extents.Length];
        var from = new int[extents.Length];
        var to = new int[extents.Length];
        int axes = 0;
        for (int k = 0; k < extents.Length; k++)
        {
            int n = extents[k];
            if (n <= 0) return;
            if (n == 1) continue;
            if (axes > 0 && from[axes - 1] == srcStrides[k] * n && to[axes - 1] == dstStrides[k] * n)
            {
                ext[axes - 1] *= n;
                from[axes - 1] = srcStrides[k];
                to[axes - 1] = dstStrides[k];
                continue;
            }

            ext[axes] = n;
            from[axes] = srcStrides[k];
            to[axes] = dstStrides[k];
            axes++;
        }

        if (axes == 0)
        {
            dst[dstOffset] = src[srcOffset];
            return;
        }

        int last = axes - 1;
        if (last > 0 && ext[last] < ShortRow && ext[last - 1] > ext[last])
        {
            (ext[last], ext[last - 1]) = (ext[last - 1], ext[last]);
            (from[last], from[last - 1]) = (from[last - 1], from[last]);
            (to[last], to[last - 1]) = (to[last - 1], to[last]);
        }

        int run = ext[last], runFrom = from[last], runTo = to[last];
        int rows = 1;
        for (int k = 0; k < last; k++) rows *= ext[k];
        if (rows == 1)
        {
            CopyRun(src, srcOffset, runFrom, dst, dstOffset, runTo, run);
            return;
        }

        int rowsPerChunk = Math.Max(1, ChunkValues / run);
        int chunks = (rows + rowsPerChunk - 1) / rowsPerChunk;
        CpuParallelSettings.ParallelForOrSerial(0, chunks, (long)rows * run, chunk =>
        {
            int first = chunk * rowsPerChunk, count = Math.Min(rowsPerChunk, rows - first);
            var index = new int[last];
            int s = srcOffset, d = dstOffset;
            for (int k = last - 1, rest = first; k >= 0; k--)
            {
                index[k] = rest % ext[k];
                rest /= ext[k];
                s += index[k] * from[k];
                d += index[k] * to[k];
            }

            while (true)
            {
                CopyRun(src, s, runFrom, dst, d, runTo, run);
                if (--count == 0) return;
                for (int k = last - 1; k >= 0; k--)
                {
                    s += from[k];
                    d += to[k];
                    if (++index[k] < ext[k]) break;
                    index[k] = 0;
                    s -= from[k] * ext[k];
                    d -= to[k] * ext[k];
                }
            }
        }, deterministicSafe: true);
    }

    /// <summary>Writes one value into the whole box.</summary>
    internal static void Fill<T>(T value, T[] dst, int dstOffset, int[] dstStrides, int[] extents)
        => Copy(new[] { value }, 0, new int[extents.Length], dst, dstOffset, dstStrides, extents);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void CopyRun<T>([ReadOnlyOperand] T[] src, int s, int from, T[] dst, int d, int to, int count)
    {
        if (to == 1 && from == 1)
        {
            Array.Copy(src, s, dst, d, count);
        }
        else if (to == 1 && from == 0)
        {
            dst.AsSpan(d, count).Fill(src[s]);
        }
        else if (to == 1 && from == -1)
        {
            Array.Copy(src, s - count + 1, dst, d, count);
            dst.AsSpan(d, count).Reverse();
        }
        else if (to == -1 && from == 1)
        {
            Array.Copy(src, s, dst, d - count + 1, count);
            dst.AsSpan(d - count + 1, count).Reverse();
        }
        else
        {
            for (int i = 0; i < count; i++, s += from, d += to) dst[d] = src[s];
        }
    }
}

/// <summary>
/// Single-value arithmetic for loops over many values: float and double run as plain instructions, every other type through
/// its <see cref="INumericOperations{T}"/>, whose interface call per value is what makes such a loop slow.
/// </summary>
internal static class ScalarOps
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Less<T>(INumericOperations<T> ops, T a, T b)
    {
        if (typeof(T) == typeof(float)) return Unsafe.As<T, float>(ref a) < Unsafe.As<T, float>(ref b);
        if (typeof(T) == typeof(double)) return Unsafe.As<T, double>(ref a) < Unsafe.As<T, double>(ref b);
        return ops.LessThan(a, b);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Greater<T>(INumericOperations<T> ops, T a, T b)
    {
        if (typeof(T) == typeof(float)) return Unsafe.As<T, float>(ref a) > Unsafe.As<T, float>(ref b);
        if (typeof(T) == typeof(double)) return Unsafe.As<T, double>(ref a) > Unsafe.As<T, double>(ref b);
        return ops.GreaterThan(a, b);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static T Add<T>(INumericOperations<T> ops, T a, T b)
    {
        if (typeof(T) == typeof(float))
        {
            float sum = Unsafe.As<T, float>(ref a) + Unsafe.As<T, float>(ref b);
            return Unsafe.As<float, T>(ref sum);
        }

        if (typeof(T) == typeof(double))
        {
            double sum = Unsafe.As<T, double>(ref a) + Unsafe.As<T, double>(ref b);
            return Unsafe.As<double, T>(ref sum);
        }

        return ops.Add(a, b);
    }

    /// <summary>Writes <paramref name="factor"/> times every value, with the factor on the left: for octonions and the like the
    /// order counts, and <see cref="INumericOperations{T}.MultiplyScalar"/> has the factor on the right.</summary>
    internal static void Scale<T>(INumericOperations<T> ops, T factor, ReadOnlySpan<T> values, Span<T> destination)
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
        {
            ops.MultiplyScalar(values, factor, destination);
            return;
        }

        destination.Fill(factor);
        ops.Multiply(destination, values, destination);
    }

    /// <summary>Whether a product of two numbers is neither infinite nor lost to underflow.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool KeepsRange<T>(INumericOperations<T> ops, T a, T b, T product)
    {
        if (typeof(T) == typeof(float))
        {
            float size = Math.Abs(Unsafe.As<T, float>(ref product));
            return size >= 1.17549435E-38f ? size <= float.MaxValue : Unsafe.As<T, float>(ref a) == 0f || Unsafe.As<T, float>(ref b) == 0f;
        }

        if (typeof(T) == typeof(double))
        {
            double size = Math.Abs(Unsafe.As<T, double>(ref product));
            return size >= 2.2250738585072014E-308 ? size <= double.MaxValue : Unsafe.As<T, double>(ref a) == 0.0 || Unsafe.As<T, double>(ref b) == 0.0;
        }

        return !ops.IsNaN(product) && !ops.IsInfinity(product)
            && (!ops.Equals(product, ops.Zero) || ops.Equals(a, ops.Zero) || ops.Equals(b, ops.Zero));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static T Multiply<T>(INumericOperations<T> ops, T a, T b)
    {
        if (typeof(T) == typeof(float))
        {
            float product = Unsafe.As<T, float>(ref a) * Unsafe.As<T, float>(ref b);
            return Unsafe.As<float, T>(ref product);
        }

        if (typeof(T) == typeof(double))
        {
            double product = Unsafe.As<T, double>(ref a) * Unsafe.As<T, double>(ref b);
            return Unsafe.As<double, T>(ref product);
        }

        return ops.Multiply(a, b);
    }
}
