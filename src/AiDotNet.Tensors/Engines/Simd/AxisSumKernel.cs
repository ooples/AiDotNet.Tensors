using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Helpers;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Engines.Simd;

/// <summary>
/// The sum of a float or double tensor over any set of its axes, for any strides (a slice, a transposed or an expanded
/// view is read in place).
/// </summary>
/// <remarks>
/// <para>
/// The loop order is the one NumPy's iterator and PyTorch's TensorIterator use: axes sorted by stride, largest outside,
/// and neighbouring axes joined when they are both kept or both summed and lie next to each other in memory. The
/// innermost loop then runs along memory whatever the order of the axes. It is one of two kernels: a summed run
/// (<see cref="SimdKernels.FixedTreeSum(float*, int)"/>), or a run of kept columns to which whole rows are added.
/// </para>
/// <para>
/// Threads share the outputs, so one thread sums each output. With few outputs, or rows longer than
/// <see cref="SimdKernels.FixedTreeSegment"/>, the summed axis is cut into parts whose sums are added in order. The cut
/// depends only on the shape and the strides, so the result has the same bits at any thread count.
/// </para>
/// </remarks>
internal static class AxisSumKernel
{
    /// <summary>With at most this many outputs, the summed axis is cut into parts: too few outputs to share out.</summary>
    private const int FewOutputs = 32;

    /// <summary>The largest number of parts the summed axis is cut into for <see cref="FewOutputs"/>.</summary>
    private const int MaxParts = 32;

    /// <summary>The least work worth a chunk of its own.</summary>
    private const int MinChunkWork = 64 * 1024;

    /// <summary>Column sums are held in a buffer of this many elements, which stays in the first-level cache.</summary>
    private const int ColumnRange = 2048;

    /// <summary>Up to this many columns are summed in registers for a block of rows.</summary>
    private const int RegisterColumns = 256;

    /// <summary>
    /// Rows are added to a sum of their own in blocks of this many, and the blocks' sums to each other, so the rounding
    /// errors of a long axis stay small.
    /// </summary>
    private const int RowBlock = 256;

    /// <summary>Columns are shared out in units of this many bytes, so two threads don't write the same cache line.</summary>
    private const int ColumnUnitBytes = 128;

    /// <summary>
    /// Writes the sums over the axes marked in <paramref name="summed"/> to <paramref name="destination"/>, in row-major
    /// order of the kept axes.
    /// </summary>
    internal static unsafe void Sum([ReadOnlyOperand] float[] source, int offset, int[] shape, int[] strides, bool[] summed, float[] destination)
    {
        fixed (float* src = source)
        fixed (float* dst = destination)
            Run(src + offset, shape, strides, summed, dst);
    }

    /// <inheritdoc cref="Sum(float[], int, int[], int[], bool[], float[])"/>
    internal static unsafe void Sum([ReadOnlyOperand] double[] source, int offset, int[] shape, int[] strides, bool[] summed, double[] destination)
    {
        fixed (double* src = source)
        fixed (double* dst = destination)
            Run(src + offset, shape, strides, summed, dst);
    }

    /// <summary>Writes the sum of each row of a [rows, columns] matrix.</summary>
    internal static void SumRows([ReadOnlyOperand] float[] source, float[] destination, int rows, int columns)
        => Sum(source, 0, new[] { rows, columns }, new[] { columns, 1 }, new[] { false, true }, destination);

    /// <inheritdoc cref="SumRows(float[], float[], int, int)"/>
    internal static void SumRows([ReadOnlyOperand] double[] source, double[] destination, int rows, int columns)
        => Sum(source, 0, new[] { rows, columns }, new[] { columns, 1 }, new[] { false, true }, destination);

    /// <summary>The loops of one reduction, outermost first. A summed loop doesn't move the output: its step is 0.</summary>
    private readonly struct Loops
    {
        internal Loops(int[] size, long[] step, long[] outputStep, bool[] summed)
        {
            Size = size;
            Step = step;
            OutputStep = outputStep;
            Summed = summed;
        }

        internal readonly int[] Size;
        internal readonly long[] Step;
        internal readonly long[] OutputStep;
        internal readonly bool[] Summed;

        internal int Last => Size.Length - 1;

        /// <summary>The same loops with <paramref name="size"/> steps in loop <paramref name="loop"/>.</summary>
        internal Loops Narrow(int loop, int size)
        {
            var narrowed = (int[])Size.Clone();
            narrowed[loop] = size;
            return new Loops(narrowed, Step, OutputStep, Summed);
        }
    }

    private static unsafe void Run<T>([ReadOnlyOperand] T* src, int[] shape, int[] strides, bool[] summed, T* dst)
        where T : unmanaged
    {
        long work = 1;
        int outputs = 1;
        for (int d = 0; d < shape.Length; d++)
        {
            work *= shape[d];
            if (!summed[d]) outputs *= shape[d];
        }
        if (outputs == 0) return;
        if (work == 0)
        {
            new Span<T>(dst, outputs).Clear();
            return;
        }

        var loops = Order(shape, strides, summed);
        int last = loops.Last;
        if (last < 0)
        {
            dst[0] = src[0];
            return;
        }

        if (loops.Summed[last] && loops.Step[last] == 1 && last <= 1 && loops.Size[last] > SimdKernels.FixedTreeSegment
            && (last == 0 || !loops.Summed[0]))
        {
            LongRows(src, loops, outputs, work, dst);
            return;
        }

        int parts = (int)Math.Min(MaxParts, work / MinChunkWork);
        if (outputs <= FewOutputs && parts > 1)
        {
            int widest = Widest(loops, summed: true);
            if (widest >= 0 && loops.Size[widest] > 1)
            {
                InParts(src, loops, widest, Math.Min(parts, loops.Size[widest]), outputs, work, dst);
                return;
            }
        }

        ShareOutputs(src, loops, work, dst);
    }

    /// <summary>Sorts the axes by stride, largest first, and joins neighbours that are one run in memory.</summary>
    private static Loops Order(int[] shape, int[] strides, bool[] summed)
    {
        int rank = shape.Length, count = 0;
        var size = new int[rank];
        var step = new long[rank];
        var outputStep = new long[rank];
        var sum = new bool[rank];

        // From the last axis to the first, for the output's row-major steps; an insertion sort, as there are few axes.
        // Axes with equal strides keep their order.
        long outputStride = 1;
        for (int d = rank - 1; d >= 0; d--)
        {
            long outStep = summed[d] ? 0 : outputStride;
            if (!summed[d]) outputStride *= shape[d];
            if (shape[d] == 1) continue;
            int at = 0;
            while (at < count && Math.Abs(step[at]) > Math.Abs((long)strides[d])) at++;
            for (int k = count; k > at; k--)
            {
                size[k] = size[k - 1];
                step[k] = step[k - 1];
                outputStep[k] = outputStep[k - 1];
                sum[k] = sum[k - 1];
            }
            size[at] = shape[d];
            step[at] = strides[d];
            outputStep[at] = outStep;
            sum[at] = summed[d];
            count++;
        }

        int joined = 0;
        for (int k = 0; k < count; k++)
        {
            int p = joined - 1;
            if (p >= 0 && sum[p] == sum[k] && step[p] == step[k] * size[k] && outputStep[p] == outputStep[k] * size[k])
            {
                size[p] *= size[k];
                step[p] = step[k];
                outputStep[p] = outputStep[k];
                continue;
            }
            size[joined] = size[k];
            step[joined] = step[k];
            outputStep[joined] = outputStep[k];
            sum[joined] = sum[k];
            joined++;
        }
        Array.Resize(ref size, joined);
        return new Loops(size, step, outputStep, sum);
    }

    /// <summary>The loop with the most steps among the summed or the kept ones; -1 if there is none.</summary>
    private static int Widest(Loops loops, bool summed)
    {
        int widest = -1;
        for (int k = 0; k <= loops.Last; k++)
        {
            if (loops.Summed[k] == summed && (widest < 0 || loops.Size[k] > loops.Size[widest])) widest = k;
        }
        return widest;
    }

    private static int Chunks(long units, long work)
    {
        int threads = CpuParallelSettings.MaxDegreeOfParallelism;
        if (threads <= 1 || units <= 1) return 1;
        return (int)Math.Max(1, Math.Min(Math.Min(units, 4L * threads), work / MinChunkWork));
    }

    /// <summary>
    /// Shares the kept loop out over the threads: the outermost one with a step for every thread, or else the longest.
    /// </summary>
    private static unsafe void ShareOutputs<T>([ReadOnlyOperand] T* src, Loops loops, long work, T* dst)
        where T : unmanaged
    {
        int threads = CpuParallelSettings.MaxDegreeOfParallelism;
        int shared = Widest(loops, summed: false);
        for (int k = 0; k <= loops.Last; k++)
        {
            if (loops.Summed[k] || loops.Size[k] < threads) continue;
            shared = k;
            break;
        }
        if (shared < 0)
        {
            Walk(src, loops, 0, dst, first: true);
            return;
        }

        int size = loops.Size[shared];
        int unit = loops.Step[shared] == 1 ? ColumnUnitBytes / sizeof(T) : 1;
        int units = (size + unit - 1) / unit;
        int chunks = Chunks(units, work);
        if (chunks <= 1)
        {
            Walk(src, loops, 0, dst, first: true);
            return;
        }
        int width = (units + chunks - 1) / chunks * unit;
        chunks = (size + width - 1) / width;
        long step = loops.Step[shared], outputStep = loops.OutputStep[shared];
        var source = (IntPtr)src;
        var destination = (IntPtr)dst;
        CpuParallelSettings.ParallelForOrSerial(0, chunks, work, chunk =>
        {
            int from = chunk * width;
            Walk((T*)source + from * step, loops.Narrow(shared, Math.Min(width, size - from)), 0, (T*)destination + from * outputStep, first: true);
        }, deterministicSafe: true);
    }

    /// <summary>Few outputs: sums each part of the longest summed loop on its own, then adds the parts' sums in order.</summary>
    private static unsafe void InParts<T>([ReadOnlyOperand] T* src, Loops loops, int cut, int parts, int outputs, long work, T* dst)
        where T : unmanaged
    {
        int size = loops.Size[cut];
        int width = (size + parts - 1) / parts;
        parts = (size + width - 1) / width;
        long step = loops.Step[cut];
        int unit = ColumnUnitBytes / sizeof(T);
        int room = (outputs + unit - 1) / unit * unit;
        var sums = new T[parts * room];
        var source = (IntPtr)src;
        CpuParallelSettings.ParallelForOrSerial(0, parts, work, part =>
        {
            int from = part * width;
            fixed (T* own = &sums[part * room])
                Walk((T*)source + from * step, loops.Narrow(cut, Math.Min(width, size - from)), 0, own, first: true);
        }, deterministicSafe: true);

        for (int o = 0; o < outputs; o++)
        {
            double total = 0d;
            for (int part = 0; part < parts; part++) total += ToDouble(sums[part * room + o]);
            dst[o] = FromDouble<T>(total);
        }
    }

    /// <summary>
    /// Contiguous rows longer than a tree segment: every segment of every row in parallel, and each row's segment sums
    /// added in order in double, as <see cref="SimdKernels.FixedTreeSum(float*, int)"/> adds them.
    /// </summary>
    private static unsafe void LongRows<T>([ReadOnlyOperand] T* src, Loops loops, int rows, long work, T* dst)
        where T : unmanaged
    {
        const int segment = SimdKernels.FixedTreeSegment;
        int length = loops.Size[loops.Last];
        int segments = (int)(((long)length + segment - 1) / segment);
        long rowStep = loops.Last == 0 ? 0 : loops.Step[0], outputStep = loops.Last == 0 ? 0 : loops.OutputStep[0];
        int units = checked(rows * segments);
        var sums = new double[units];
        int chunks = Chunks(units, work);
        int width = (units + chunks - 1) / chunks;
        var source = (IntPtr)src;
        CpuParallelSettings.ParallelForOrSerial(0, chunks, work, chunk =>
        {
            for (int u = chunk * width, end = Math.Min(units, u + width); u < end; u++)
            {
                int row = u / segments;
                long from = (long)(u - row * segments) * segment;
                sums[u] = SegmentSum((T*)source + row * rowStep + from, (int)Math.Min(segment, length - from));
            }
        }, deterministicSafe: true);

        for (int row = 0; row < rows; row++)
        {
            double total = 0d;
            for (int u = row * segments, end = u + segments; u < end; u++) total += sums[u];
            // Finite double rows can overflow segment by segment and still have a finite sum; the row kernel handles that.
            dst[row * outputStep] = typeof(T) == typeof(double) && (double.IsNaN(total) || double.IsInfinity(total))
                ? RowSum(src + row * rowStep, 1, length)
                : FromDouble<T>(total);
        }
    }

    /// <summary>
    /// Runs the loops from <paramref name="loop"/> inwards. <paramref name="first"/> says that nothing has been added to
    /// these outputs yet, so they are written; otherwise the sums are added to them.
    /// </summary>
    private static unsafe void Walk<T>([ReadOnlyOperand] T* src, Loops loops, int loop, T* dst, bool first)
        where T : unmanaged
    {
        int last = loops.Last;
        int size = loops.Size[loop];
        long step = loops.Step[loop];
        if (loop == last)
        {
            if (loops.Summed[last])
            {
                T sum = RowSum(src, step, size);
                dst[0] = first ? sum : Add(dst[0], sum);
            }
            else
            {
                AddRows(src, 0, 1, step, size, dst, loops.OutputStep[last], first);
            }
            return;
        }
        if (loops.Summed[loop])
        {
            if (loop == last - 1 && !loops.Summed[last])
            {
                AddRows(src, step, size, loops.Step[last], loops.Size[last], dst, loops.OutputStep[last], first);
                return;
            }
            for (int i = 0; i < size; i++) Walk(src + i * step, loops, loop + 1, dst, first && i == 0);
            return;
        }
        long outputStep = loops.OutputStep[loop];
        if (loop == last - 1 && loops.Summed[last])
        {
            int length = loops.Size[last];
            long inner = loops.Step[last];
            for (int i = 0; i < size; i++)
            {
                T sum = RowSum(src + i * step, inner, length);
                dst[i * outputStep] = first ? sum : Add(dst[i * outputStep], sum);
            }
            return;
        }
        for (int i = 0; i < size; i++) Walk(src + i * step, loops, loop + 1, dst + i * outputStep, first);
    }

    /// <summary>
    /// Adds <paramref name="rows"/> rows of <paramref name="columns"/> elements to each other, and the sums to the
    /// outputs (or writes them there, when <paramref name="first"/> is set).
    /// </summary>
    /// <remarks>
    /// The rows are always summed on their own before they reach outputs that already hold a value, whatever the number
    /// of columns, so a thread's share of the columns doesn't change the order of the additions.
    /// </remarks>
    private static unsafe void AddRows<T>([ReadOnlyOperand] T* src, long rowStep, int rows, long columnStep, int columns, T* dst, long outputStep, bool first)
        where T : unmanaged
    {
        if (first && outputStep == 1 && columnStep == 1)
        {
            for (int from = 0; from < columns; from += ColumnRange)
                RowTotals(src + from, rowStep, rows, 1, Math.Min(ColumnRange, columns - from), dst + from);
            return;
        }
        T* totals = stackalloc T[Math.Min(ColumnRange, columns)];
        for (int from = 0; from < columns; from += ColumnRange)
        {
            int count = Math.Min(ColumnRange, columns - from);
            RowTotals(src + from * columnStep, rowStep, rows, columnStep, count, totals);
            T* output = dst + from * outputStep;
            if (first)
            {
                for (int j = 0; j < count; j++) output[j * outputStep] = totals[j];
            }
            else if (outputStep == 1)
            {
                AddTo(output, totals, count);
            }
            else
            {
                for (int j = 0; j < count; j++) output[j * outputStep] = Add(output[j * outputStep], totals[j]);
            }
        }
    }

    /// <summary>Writes the sum of each column over the rows: blocks of <see cref="RowBlock"/> rows, added in order.</summary>
    private static unsafe void RowTotals<T>([ReadOnlyOperand] T* src, long rowStep, int rows, long columnStep, int columns, T* totals)
        where T : unmanaged
    {
        BlockTotals(src, rowStep, Math.Min(RowBlock, rows), columnStep, columns, totals);
        if (rows <= RowBlock) return;
        T* block = stackalloc T[columns];
        for (int from = RowBlock; from < rows; from += RowBlock)
        {
            BlockTotals(src + from * rowStep, rowStep, Math.Min(RowBlock, rows - from), columnStep, columns, block);
            AddTo(totals, block, columns);
        }
    }

    /// <summary>Writes the sum of each column over a block of rows, starting at zero and in the order of the rows.</summary>
    [MethodImpl(Hot)]
    private static unsafe void BlockTotals<T>([ReadOnlyOperand] T* src, long rowStep, int rows, long columnStep, int columns, T* totals)
        where T : unmanaged
    {
        if (columnStep == 1 && columns <= RegisterColumns && rowStep == (int)rowStep)
        {
            if (typeof(T) == typeof(float)) AxisReductionKernels.SumColumns((float*)src, (int)rowStep, rows, (float*)totals, columns);
            else AxisReductionKernels.SumColumns((double*)src, (int)rowStep, rows, (double*)totals, columns);
            return;
        }
        new Span<T>(totals, columns).Clear();
        for (int r = 0; r < rows; r++)
        {
            T* row = src + r * rowStep;
            if (columnStep == 1)
            {
                AddTo(totals, row, columns);
                continue;
            }
            for (int j = 0; j < columns; j++) totals[j] = Add(totals[j], row[j * columnStep]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void AddTo<T>(T* sums, [ReadOnlyOperand] T* values, int count)
        where T : unmanaged
    {
        if (typeof(T) == typeof(float))
        {
            var target = new Span<float>(sums, count);
            SimdKernels.VectorAdd(target, new ReadOnlySpan<float>(values, count), target);
        }
        else
        {
            var target = new Span<double>(sums, count);
            SimdKernels.VectorAdd(target, new ReadOnlySpan<double>(values, count), target);
        }
    }

    /// <summary>One output's run: the fixed tree along memory, or a running double sum across it.</summary>
    [MethodImpl(Hot)]
    private static unsafe T RowSum<T>([ReadOnlyOperand] T* src, long step, int length)
        where T : unmanaged
    {
        if (step == 1)
        {
            if (typeof(T) == typeof(float))
            {
                float sum = SimdKernels.FixedTreeSum((float*)src, length);
                return *(T*)&sum;
            }
            double tree = SimdKernels.FixedTreeSum((double*)src, length);
            return *(T*)&tree;
        }
        double total = 0d;
        for (int i = 0; i < length; i++) total += ToDouble(src[i * step]);
        return FromDouble<T>(total);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe double SegmentSum<T>([ReadOnlyOperand] T* src, int length)
        where T : unmanaged
        => typeof(T) == typeof(float)
            ? SimdKernels.FixedTreeBlock((float*)src, length)
            : SimdKernels.FixedTreeSum((double*)src, length);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe T Add<T>(T a, T b)
        where T : unmanaged
    {
        if (typeof(T) == typeof(float))
        {
            float sum = *(float*)&a + *(float*)&b;
            return *(T*)&sum;
        }
        double total = *(double*)&a + *(double*)&b;
        return *(T*)&total;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe double ToDouble<T>(T value)
        where T : unmanaged
        => typeof(T) == typeof(float) ? *(float*)&value : *(double*)&value;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe T FromDouble<T>(double value)
        where T : unmanaged
    {
        if (typeof(T) == typeof(float))
        {
            float narrow = (float)value;
            return *(T*)&narrow;
        }
        return *(T*)&value;
    }
}
