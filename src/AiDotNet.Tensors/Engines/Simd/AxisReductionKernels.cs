using System.Numerics;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Helpers;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Engines.Simd;

/// <summary>
/// Reductions over a strided axis for a narrow range of columns: dst[j] = reduce over a in [0, count) of
/// src[a * stride + j], for j in [0, length). Each column is reduced in increasing <c>a</c> (the serial order), so the
/// result is the same bits as a scalar loop over the axis. The columns are held in registers for the whole axis, four
/// vectors at a time, instead of in a memory accumulator that every row loads and stores: a thread can then take a
/// narrow range (128 bytes of each row) and a column reduction splits across every core, not only one per 256-column
/// block.
/// </summary>
internal static class AxisReductionKernels
{
    /// <summary>The column sums, each started at zero and added in axis order.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void SumColumns([ReadOnlyOperand] float* src, int stride, int count, float* dst, int length)
    {
        int j = 0;
        if (Vector.IsHardwareAccelerated)
        {
            int w = Vector<float>.Count;
            for (; j + 4 * w <= length; j += 4 * w)
            {
                Vector<float> a0 = Vector<float>.Zero, a1 = a0, a2 = a0, a3 = a0;
                float* p = src + j;
                for (int a = 0; a < count; a++, p += stride)
                {
                    a0 += Unsafe.ReadUnaligned<Vector<float>>(p);
                    a1 += Unsafe.ReadUnaligned<Vector<float>>(p + w);
                    a2 += Unsafe.ReadUnaligned<Vector<float>>(p + 2 * w);
                    a3 += Unsafe.ReadUnaligned<Vector<float>>(p + 3 * w);
                }
                Unsafe.WriteUnaligned(dst + j, a0);
                Unsafe.WriteUnaligned(dst + j + w, a1);
                Unsafe.WriteUnaligned(dst + j + 2 * w, a2);
                Unsafe.WriteUnaligned(dst + j + 3 * w, a3);
            }
            for (; j + w <= length; j += w)
            {
                Vector<float> a0 = Vector<float>.Zero;
                float* p = src + j;
                for (int a = 0; a < count; a++, p += stride)
                    a0 += Unsafe.ReadUnaligned<Vector<float>>(p);
                Unsafe.WriteUnaligned(dst + j, a0);
            }
        }
        for (; j < length; j++)
        {
            float s = 0f;
            float* p = src + j;
            for (int a = 0; a < count; a++, p += stride) s += *p;
            dst[j] = s;
        }
    }

    /// <summary>The double counterpart of <see cref="SumColumns(float*, int, int, float*, int)"/>.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void SumColumns([ReadOnlyOperand] double* src, int stride, int count, double* dst, int length)
    {
        int j = 0;
        if (Vector.IsHardwareAccelerated)
        {
            int w = Vector<double>.Count;
            for (; j + 4 * w <= length; j += 4 * w)
            {
                Vector<double> a0 = Vector<double>.Zero, a1 = a0, a2 = a0, a3 = a0;
                double* p = src + j;
                for (int a = 0; a < count; a++, p += stride)
                {
                    a0 += Unsafe.ReadUnaligned<Vector<double>>(p);
                    a1 += Unsafe.ReadUnaligned<Vector<double>>(p + w);
                    a2 += Unsafe.ReadUnaligned<Vector<double>>(p + 2 * w);
                    a3 += Unsafe.ReadUnaligned<Vector<double>>(p + 3 * w);
                }
                Unsafe.WriteUnaligned(dst + j, a0);
                Unsafe.WriteUnaligned(dst + j + w, a1);
                Unsafe.WriteUnaligned(dst + j + 2 * w, a2);
                Unsafe.WriteUnaligned(dst + j + 3 * w, a3);
            }
            for (; j + w <= length; j += w)
            {
                Vector<double> a0 = Vector<double>.Zero;
                double* p = src + j;
                for (int a = 0; a < count; a++, p += stride)
                    a0 += Unsafe.ReadUnaligned<Vector<double>>(p);
                Unsafe.WriteUnaligned(dst + j, a0);
            }
        }
        for (; j < length; j++)
        {
            double s = 0d;
            double* p = src + j;
            for (int a = 0; a < count; a++, p += stride) s += *p;
            dst[j] = s;
        }
    }

    /// <summary>
    /// The column maxima, each started at <paramref name="seed"/>. As the scalar scan: a value replaces the held one
    /// when it is greater, or when it is the first NaN (a held NaN is never replaced), so a column holding a NaN gives
    /// its first NaN bit for bit and equal maxima (-0 and +0) keep the first.
    /// </summary>
    [MethodImpl(Hot)]
    internal static unsafe void MaxColumns([ReadOnlyOperand] float* src, int stride, int count, float* dst, int length, float seed)
    {
        int j = 0;
        if (Vector.IsHardwareAccelerated)
        {
            int w = Vector<float>.Count;
            var init = new Vector<float>(seed);
            for (; j + 4 * w <= length; j += 4 * w)
            {
                Vector<float> h0 = init, h1 = init, h2 = init, h3 = init;
                float* p = src + j;
                for (int a = 0; a < count; a++, p += stride)
                {
                    h0 = Take(h0, Unsafe.ReadUnaligned<Vector<float>>(p));
                    h1 = Take(h1, Unsafe.ReadUnaligned<Vector<float>>(p + w));
                    h2 = Take(h2, Unsafe.ReadUnaligned<Vector<float>>(p + 2 * w));
                    h3 = Take(h3, Unsafe.ReadUnaligned<Vector<float>>(p + 3 * w));
                }
                Unsafe.WriteUnaligned(dst + j, h0);
                Unsafe.WriteUnaligned(dst + j + w, h1);
                Unsafe.WriteUnaligned(dst + j + 2 * w, h2);
                Unsafe.WriteUnaligned(dst + j + 3 * w, h3);
            }
            for (; j + w <= length; j += w)
            {
                Vector<float> h0 = init;
                float* p = src + j;
                for (int a = 0; a < count; a++, p += stride)
                    h0 = Take(h0, Unsafe.ReadUnaligned<Vector<float>>(p));
                Unsafe.WriteUnaligned(dst + j, h0);
            }
        }
        for (; j < length; j++)
        {
            float h = seed;
            float* p = src + j;
            for (int a = 0; a < count; a++, p += stride)
            {
                float v = *p;
                if (v > h || (float.IsNaN(v) && !float.IsNaN(h))) h = v;
            }
            dst[j] = h;
        }
    }

    /// <summary>The double counterpart of <see cref="MaxColumns(float*, int, int, float*, int, float)"/>.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void MaxColumns([ReadOnlyOperand] double* src, int stride, int count, double* dst, int length, double seed)
    {
        int j = 0;
        if (Vector.IsHardwareAccelerated)
        {
            int w = Vector<double>.Count;
            var init = new Vector<double>(seed);
            for (; j + 4 * w <= length; j += 4 * w)
            {
                Vector<double> h0 = init, h1 = init, h2 = init, h3 = init;
                double* p = src + j;
                for (int a = 0; a < count; a++, p += stride)
                {
                    h0 = Take(h0, Unsafe.ReadUnaligned<Vector<double>>(p));
                    h1 = Take(h1, Unsafe.ReadUnaligned<Vector<double>>(p + w));
                    h2 = Take(h2, Unsafe.ReadUnaligned<Vector<double>>(p + 2 * w));
                    h3 = Take(h3, Unsafe.ReadUnaligned<Vector<double>>(p + 3 * w));
                }
                Unsafe.WriteUnaligned(dst + j, h0);
                Unsafe.WriteUnaligned(dst + j + w, h1);
                Unsafe.WriteUnaligned(dst + j + 2 * w, h2);
                Unsafe.WriteUnaligned(dst + j + 3 * w, h3);
            }
            for (; j + w <= length; j += w)
            {
                Vector<double> h0 = init;
                double* p = src + j;
                for (int a = 0; a < count; a++, p += stride)
                    h0 = Take(h0, Unsafe.ReadUnaligned<Vector<double>>(p));
                Unsafe.WriteUnaligned(dst + j, h0);
            }
        }
        for (; j < length; j++)
        {
            double h = seed;
            double* p = src + j;
            for (int a = 0; a < count; a++, p += stride)
            {
                double v = *p;
                if (v > h || (double.IsNaN(v) && !double.IsNaN(h))) h = v;
            }
            dst[j] = h;
        }
    }

    // Lane by lane: v where v > held (an ordered compare, false for a NaN) or v is a NaN and held is not; else held.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<float> Take(Vector<float> held, Vector<float> v)
        => Vector.ConditionalSelect(
            Vector.GreaterThan(v, held) | Vector.AndNot(Vector.Equals(held, held), Vector.Equals(v, v)), v, held);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<double> Take(Vector<double> held, Vector<double> v)
        => Vector.ConditionalSelect(
            Vector.GreaterThan(v, held) | Vector.AndNot(Vector.Equals(held, held), Vector.Equals(v, v)), v, held);
}
