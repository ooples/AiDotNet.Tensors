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
    /// The column maxima, each started at <paramref name="seed"/>, as the scalar scan gives them: a value replaces the
    /// held one when it is greater, or when it is the first NaN (a held NaN is never replaced), so a column holding a
    /// NaN gives its first NaN bit for bit and equal maxima (-0 and +0) keep the first. The scan runs on the native
    /// vector maximum, one instruction an element, and remembers whether any NaN was read; the native maximum differs
    /// from the rule only for a NaN or between -0 and +0, so a range that read a NaN is scanned again by the rule and a
    /// column whose maximum is zero is scanned again alone. Ranges up to 256 columns keep their maxima in registers for
    /// the whole axis; wider ones (one thread's whole width) run row by row over 2048-column ranges held in
    /// <paramref name="dst"/>, reading each row contiguously.
    /// </summary>
    [MethodImpl(Hot)]
    internal static unsafe void MaxColumns([ReadOnlyOperand] float* src, int stride, int count, float* dst, int length, float seed)
    {
        if (!Vector.IsHardwareAccelerated || length < Vector<float>.Count)
        {
            MaxColumnsExact(src, stride, count, dst, length, seed);
            return;
        }
        int w = Vector<float>.Count;
        int vecLen = length - length % w;
        var init = new Vector<float>(seed);
        // Every value read is also added into a running sum, which is NaN if a NaN was read (or if the sum overflowed
        // or met infinities of both signs: then the rule rescans a range it need not have, which is still exact). One
        // add an element instead of a compare and two logic ops.
        Vector<float> s0 = Vector<float>.Zero, s1 = s0, s2 = s0, s3 = s0;
        if (vecLen <= 256)
        {
            int j = 0;
            for (; j + 4 * w <= vecLen; j += 4 * w)
            {
                Vector<float> h0 = init, h1 = init, h2 = init, h3 = init;
                float* p = src + j;
                for (int a = 0; a < count; a++, p += stride)
                {
                    var v0 = Unsafe.ReadUnaligned<Vector<float>>(p);
                    var v1 = Unsafe.ReadUnaligned<Vector<float>>(p + w);
                    var v2 = Unsafe.ReadUnaligned<Vector<float>>(p + 2 * w);
                    var v3 = Unsafe.ReadUnaligned<Vector<float>>(p + 3 * w);
                    h0 = NativeMax(h0, v0); h1 = NativeMax(h1, v1); h2 = NativeMax(h2, v2); h3 = NativeMax(h3, v3);
                    s0 += v0; s1 += v1; s2 += v2; s3 += v3;
                }
                Unsafe.WriteUnaligned(dst + j, h0);
                Unsafe.WriteUnaligned(dst + j + w, h1);
                Unsafe.WriteUnaligned(dst + j + 2 * w, h2);
                Unsafe.WriteUnaligned(dst + j + 3 * w, h3);
            }
            for (; j < vecLen; j += w)
            {
                Vector<float> h0 = init;
                float* p = src + j;
                for (int a = 0; a < count; a++, p += stride)
                {
                    var v0 = Unsafe.ReadUnaligned<Vector<float>>(p);
                    h0 = NativeMax(h0, v0);
                    s0 += v0;
                }
                Unsafe.WriteUnaligned(dst + j, h0);
            }
        }
        else
        {
            for (int j0 = 0; j0 < vecLen; j0 += 2048)
            {
                int j1 = Math.Min(vecLen, j0 + 2048);
                for (int j = j0; j < j1; j += w) Unsafe.WriteUnaligned(dst + j, init);
                float* row = src;
                for (int a = 0; a < count; a++, row += stride)
                {
                    int j = j0;
                    for (; j + 4 * w <= j1; j += 4 * w)
                    {
                        var v0 = Unsafe.ReadUnaligned<Vector<float>>(row + j);
                        var v1 = Unsafe.ReadUnaligned<Vector<float>>(row + j + w);
                        var v2 = Unsafe.ReadUnaligned<Vector<float>>(row + j + 2 * w);
                        var v3 = Unsafe.ReadUnaligned<Vector<float>>(row + j + 3 * w);
                        Unsafe.WriteUnaligned(dst + j, NativeMax(Unsafe.ReadUnaligned<Vector<float>>(dst + j), v0));
                        Unsafe.WriteUnaligned(dst + j + w, NativeMax(Unsafe.ReadUnaligned<Vector<float>>(dst + j + w), v1));
                        Unsafe.WriteUnaligned(dst + j + 2 * w, NativeMax(Unsafe.ReadUnaligned<Vector<float>>(dst + j + 2 * w), v2));
                        Unsafe.WriteUnaligned(dst + j + 3 * w, NativeMax(Unsafe.ReadUnaligned<Vector<float>>(dst + j + 3 * w), v3));
                        s0 += v0; s1 += v1; s2 += v2; s3 += v3;
                    }
                    for (; j < j1; j += w)
                    {
                        var v = Unsafe.ReadUnaligned<Vector<float>>(row + j);
                        Unsafe.WriteUnaligned(dst + j, NativeMax(Unsafe.ReadUnaligned<Vector<float>>(dst + j), v));
                        s0 += v;
                    }
                }
            }
        }
        var all = (s0 + s1) + (s2 + s3);
        if (!Vector.EqualsAll(all, all))
        {
            MaxColumnsExact(src, stride, count, dst, length, seed);
            return;
        }
        // No NaN: only a zero maximum can differ from the rule (which of -0 and +0 came first).
        for (int j = 0; j < vecLen; j++)
            if ((*(uint*)(dst + j) & 0x7FFF_FFFFu) == 0) MaxColumnsExact(src + j, stride, count, dst + j, 1, seed);
        if (vecLen < length) MaxColumnsExact(src + vecLen, stride, count, dst + vecLen, length - vecLen, seed);
    }

    /// <summary>
    /// The column maxima, each started at <paramref name="seed"/>, as the scalar scan gives them: a value replaces the
    /// held one when it is greater, or when it is the first NaN (a held NaN is never replaced), so a column holding a
    /// NaN gives its first NaN bit for bit and equal maxima (-0 and +0) keep the first. The scan runs on the native
    /// vector maximum, one instruction an element, and remembers whether any NaN was read; the native maximum differs
    /// from the rule only for a NaN or between -0 and +0, so a range that read a NaN is scanned again by the rule and a
    /// column whose maximum is zero is scanned again alone. Ranges up to 256 columns keep their maxima in registers for
    /// the whole axis; wider ones (one thread's whole width) run row by row over 2048-column ranges held in
    /// <paramref name="dst"/>, reading each row contiguously.
    /// </summary>
    [MethodImpl(Hot)]
    internal static unsafe void MaxColumns([ReadOnlyOperand] double* src, int stride, int count, double* dst, int length, double seed)
    {
        if (!Vector.IsHardwareAccelerated || length < Vector<double>.Count)
        {
            MaxColumnsExact(src, stride, count, dst, length, seed);
            return;
        }
        int w = Vector<double>.Count;
        int vecLen = length - length % w;
        var init = new Vector<double>(seed);
        // Every value read is also added into a running sum, which is NaN if a NaN was read (or if the sum overflowed
        // or met infinities of both signs: then the rule rescans a range it need not have, which is still exact). One
        // add an element instead of a compare and two logic ops.
        Vector<double> s0 = Vector<double>.Zero, s1 = s0, s2 = s0, s3 = s0;
        if (vecLen <= 256)
        {
            int j = 0;
            for (; j + 4 * w <= vecLen; j += 4 * w)
            {
                Vector<double> h0 = init, h1 = init, h2 = init, h3 = init;
                double* p = src + j;
                for (int a = 0; a < count; a++, p += stride)
                {
                    var v0 = Unsafe.ReadUnaligned<Vector<double>>(p);
                    var v1 = Unsafe.ReadUnaligned<Vector<double>>(p + w);
                    var v2 = Unsafe.ReadUnaligned<Vector<double>>(p + 2 * w);
                    var v3 = Unsafe.ReadUnaligned<Vector<double>>(p + 3 * w);
                    h0 = NativeMax(h0, v0); h1 = NativeMax(h1, v1); h2 = NativeMax(h2, v2); h3 = NativeMax(h3, v3);
                    s0 += v0; s1 += v1; s2 += v2; s3 += v3;
                }
                Unsafe.WriteUnaligned(dst + j, h0);
                Unsafe.WriteUnaligned(dst + j + w, h1);
                Unsafe.WriteUnaligned(dst + j + 2 * w, h2);
                Unsafe.WriteUnaligned(dst + j + 3 * w, h3);
            }
            for (; j < vecLen; j += w)
            {
                Vector<double> h0 = init;
                double* p = src + j;
                for (int a = 0; a < count; a++, p += stride)
                {
                    var v0 = Unsafe.ReadUnaligned<Vector<double>>(p);
                    h0 = NativeMax(h0, v0);
                    s0 += v0;
                }
                Unsafe.WriteUnaligned(dst + j, h0);
            }
        }
        else
        {
            for (int j0 = 0; j0 < vecLen; j0 += 2048)
            {
                int j1 = Math.Min(vecLen, j0 + 2048);
                for (int j = j0; j < j1; j += w) Unsafe.WriteUnaligned(dst + j, init);
                double* row = src;
                for (int a = 0; a < count; a++, row += stride)
                {
                    int j = j0;
                    for (; j + 4 * w <= j1; j += 4 * w)
                    {
                        var v0 = Unsafe.ReadUnaligned<Vector<double>>(row + j);
                        var v1 = Unsafe.ReadUnaligned<Vector<double>>(row + j + w);
                        var v2 = Unsafe.ReadUnaligned<Vector<double>>(row + j + 2 * w);
                        var v3 = Unsafe.ReadUnaligned<Vector<double>>(row + j + 3 * w);
                        Unsafe.WriteUnaligned(dst + j, NativeMax(Unsafe.ReadUnaligned<Vector<double>>(dst + j), v0));
                        Unsafe.WriteUnaligned(dst + j + w, NativeMax(Unsafe.ReadUnaligned<Vector<double>>(dst + j + w), v1));
                        Unsafe.WriteUnaligned(dst + j + 2 * w, NativeMax(Unsafe.ReadUnaligned<Vector<double>>(dst + j + 2 * w), v2));
                        Unsafe.WriteUnaligned(dst + j + 3 * w, NativeMax(Unsafe.ReadUnaligned<Vector<double>>(dst + j + 3 * w), v3));
                        s0 += v0; s1 += v1; s2 += v2; s3 += v3;
                    }
                    for (; j < j1; j += w)
                    {
                        var v = Unsafe.ReadUnaligned<Vector<double>>(row + j);
                        Unsafe.WriteUnaligned(dst + j, NativeMax(Unsafe.ReadUnaligned<Vector<double>>(dst + j), v));
                        s0 += v;
                    }
                }
            }
        }
        var all = (s0 + s1) + (s2 + s3);
        if (!Vector.EqualsAll(all, all))
        {
            MaxColumnsExact(src, stride, count, dst, length, seed);
            return;
        }
        // No NaN: only a zero maximum can differ from the rule (which of -0 and +0 came first).
        for (int j = 0; j < vecLen; j++)
            if ((*(ulong*)(dst + j) & 0x7FFF_FFFF_FFFF_FFFFul) == 0) MaxColumnsExact(src + j, stride, count, dst + j, 1, seed);
        if (vecLen < length) MaxColumnsExact(src + vecLen, stride, count, dst + vecLen, length - vecLen, seed);
    }

    /// <summary>
    /// The scan rule itself, lane by lane (<see cref="Take(Vector{float}, Vector{float})"/>): the fallback for a range
    /// holding a NaN.
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void MaxColumnsExact([ReadOnlyOperand] float* src, int stride, int count, float* dst, int length, float seed)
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

    /// <summary>The double counterpart of <see cref="MaxColumnsExact(float*, int, int, float*, int, float)"/>.</summary>
    [MethodImpl(Hot)]
    private static unsafe void MaxColumnsExact([ReadOnlyOperand] double* src, int stride, int count, double* dst, int length, double seed)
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

    // The hardware maximum (maxps / maxpd on x86): exact for ordered, distinct values; for a NaN or -0 against +0 it
    // may return either operand, which MaxColumns checks for afterwards.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<float> NativeMax(Vector<float> a, Vector<float> b)
#if NET9_0_OR_GREATER
        => Vector.MaxNative(a, b);
#else
        => Vector.Max(a, b);
#endif

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<double> NativeMax(Vector<double> a, Vector<double> b)
#if NET9_0_OR_GREATER
        => Vector.MaxNative(a, b);
#else
        => Vector.Max(a, b);
#endif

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
