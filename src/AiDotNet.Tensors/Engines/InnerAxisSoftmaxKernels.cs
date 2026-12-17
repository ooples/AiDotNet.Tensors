using System;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Softmax, log-softmax and softmax backward over an axis that is NOT the last one (<c>innerSize &gt; 1</c>) on the
/// CPU, for the generic paths of <see cref="CpuEngine"/>.
/// </summary>
/// <remarks>
/// <para>
/// The data of one outer index is a row-major <c>[axisSize, innerSize]</c> block, and the reduction runs down its
/// columns. The former loop gave each column its own task and walked it with stride <c>innerSize</c>: every element
/// touched a different cache line, three passes did it three times, and the softmax allocated a fresh
/// <c>axisSize</c>-long array per column. A CI CPU-sampling trace of a kMaX-DeepLab training test (ooples/AiDotNet#1622)
/// put a softmax and a log-softmax over axis 0 of <c>[4096, 256]</c> blocks at 6.4 s of an 11.5 s training step.
/// </para>
/// <para>
/// Here a task owns a tile of adjacent columns and walks the rows: each pass reads <c>tile</c> contiguous elements of
/// row <c>i</c> before row <c>i + 1</c>, keeping the tile's running max, sum or dot product in a small array. Every
/// column still sees the same operations in the same order (max, then <c>exp(x - max)</c> summed in axis order, then
/// the divide or the log subtraction), so the results are bit-identical to the column-at-a-time loop. Float and
/// double take this path; other element types keep the column loop.
/// </para>
/// </remarks>
internal static class InnerAxisSoftmaxKernels
{
    /// <summary>Smallest column tile: one 64-byte cache line of floats.</summary>
    private const int MinTile = 16;

    /// <summary>Largest column tile, so a tile's running values stay in L1.</summary>
    private const int MaxTile = 512;

    /// <summary>
    /// Columns per task: about four tasks per core where the shape allows, between <see cref="MinTile"/> and
    /// <see cref="MaxTile"/> columns.
    /// </summary>
    internal static int TileFor(int outerSize, int innerSize)
    {
        int cores = Math.Max(1, CpuParallelSettings.MaxDegreeOfParallelism);
        long wantedTasks = (long)cores * 4;
        long tilesPerOuter = Math.Max(1, (wantedTasks + outerSize - 1) / Math.Max(1, outerSize));
        long tile = (innerSize + tilesPerOuter - 1) / tilesPerOuter;
        return (int)Math.Max(MinTile, Math.Min(MaxTile, Math.Min(tile, innerSize)));
    }

    /// <summary>Whether <typeparamref name="T"/> takes the tiled path (float and double; other types keep the column loop).</summary>
    internal static bool IsSupported<T>() => typeof(T) == typeof(float) || typeof(T) == typeof(double);

    /// <summary>
    /// <paramref name="output"/> = softmax (or log-softmax when <paramref name="log"/>) of <paramref name="input"/>
    /// over the middle axis of <c>[outerSize, axisSize, innerSize]</c>.
    /// </summary>
    internal static void Forward<T>([ReadOnlyOperand] T[] input, T[] output, int outerSize, int axisSize, int innerSize, bool log)
    {
        if (outerSize <= 0 || axisSize <= 0 || innerSize <= 0) return;
        int tile = TileFor(outerSize, innerSize);
        int tilesPerOuter = (innerSize + tile - 1) / tile;
        long work = (long)outerSize * axisSize * innerSize * 3;
        if (input is float[] xf && output is float[] yf)
        {
            CpuParallelSettings.ParallelForOrSerial(0, outerSize * tilesPerOuter, work,
                task => ForwardFloatTile(xf, yf, Tile.Of(task, tilesPerOuter, tile, axisSize, innerSize), log));
            return;
        }
        if (input is double[] xd && output is double[] yd)
        {
            CpuParallelSettings.ParallelForOrSerial(0, outerSize * tilesPerOuter, work,
                task => ForwardDoubleTile(xd, yd, Tile.Of(task, tilesPerOuter, tile, axisSize, innerSize), log));
            return;
        }
        throw new NotSupportedException("Only float and double take the tiled path; see IsSupported.");
    }

    /// <summary>
    /// <paramref name="gradInput"/> = <c>y * (g - sum_axis(g * y))</c>, the softmax backward over the middle axis of
    /// <c>[outerSize, axisSize, innerSize]</c>.
    /// </summary>
    internal static void Backward<T>([ReadOnlyOperand] T[] gradOutput, [ReadOnlyOperand] T[] output, T[] gradInput, int outerSize, int axisSize, int innerSize)
    {
        if (outerSize <= 0 || axisSize <= 0 || innerSize <= 0) return;
        int tile = TileFor(outerSize, innerSize);
        int tilesPerOuter = (innerSize + tile - 1) / tile;
        long work = (long)outerSize * axisSize * innerSize * 2;
        if (gradOutput is float[] gf && output is float[] yf && gradInput is float[] df)
        {
            CpuParallelSettings.ParallelForOrSerial(0, outerSize * tilesPerOuter, work,
                task => BackwardFloatTile(gf, yf, df, Tile.Of(task, tilesPerOuter, tile, axisSize, innerSize)));
            return;
        }
        if (gradOutput is double[] gd && output is double[] yd && gradInput is double[] dd)
        {
            CpuParallelSettings.ParallelForOrSerial(0, outerSize * tilesPerOuter, work,
                task => BackwardDoubleTile(gd, yd, dd, Tile.Of(task, tilesPerOuter, tile, axisSize, innerSize)));
            return;
        }
        throw new NotSupportedException("Only float and double take the tiled path; see IsSupported.");
    }

    /// <summary>One task's columns: <see cref="Width"/> adjacent columns starting at flat index <see cref="Start"/>.</summary>
    private readonly struct Tile
    {
        public Tile(long start, int width, int axisSize, int innerSize)
        {
            Start = start; Width = width; AxisSize = axisSize; InnerSize = innerSize;
        }

        public long Start { get; }
        public int Width { get; }
        public int AxisSize { get; }
        public int InnerSize { get; }

        /// <summary>Flat index of row <paramref name="i"/> of this tile.</summary>
        public long Row(int i) => Start + (long)i * InnerSize;

        public static Tile Of(int task, int tilesPerOuter, int tile, int axisSize, int innerSize)
        {
            int outer = task / tilesPerOuter, j0 = (task % tilesPerOuter) * tile;
            return new Tile((long)outer * axisSize * innerSize + j0, Math.Min(tile, innerSize - j0), axisSize, innerSize);
        }
    }

    // The float and double tiles spell out FloatOperations / DoubleOperations (a > b, a - b, (float)Math.Exp,
    // (float)Math.Log, a + b, a / b, a * b), so they give the column loop's results without its interface calls.

    private static void ForwardFloatTile([ReadOnlyOperand] float[] x, float[] y, Tile t, bool log)
    {
        var max = ColumnMax(x, t);
        var sum = new float[t.Width];
        for (int i = 0; i < t.AxisSize; i++)
        {
            long row = t.Row(i);
            for (int j = 0; j < t.Width; j++)
            {
                float e = (float)Math.Exp(x[row + j] - max[j]);
                if (!log) y[row + j] = e;
                sum[j] = sum[j] + e;
            }
        }
        if (log) WriteLogSoftmax(x, y, t, max, sum);
        else Normalize(y, t, sum);
    }

    private static float[] ColumnMax([ReadOnlyOperand] float[] x, Tile t)
    {
        var max = new float[t.Width];
        for (int j = 0; j < t.Width; j++) max[j] = float.MinValue;
        for (int i = 0; i < t.AxisSize; i++)
        {
            long row = t.Row(i);
            for (int j = 0; j < t.Width; j++)
            {
                float v = x[row + j];
                if (v > max[j]) max[j] = v;
            }
        }
        return max;
    }

    private static void WriteLogSoftmax([ReadOnlyOperand] float[] x, float[] y, Tile t, float[] max, float[] sum)
    {
        for (int j = 0; j < t.Width; j++) sum[j] = (float)Math.Log(sum[j]);
        for (int i = 0; i < t.AxisSize; i++)
        {
            long row = t.Row(i);
            for (int j = 0; j < t.Width; j++) y[row + j] = (x[row + j] - max[j]) - sum[j];
        }
    }

    private static void Normalize(float[] y, Tile t, float[] sum)
    {
        for (int i = 0; i < t.AxisSize; i++)
        {
            long row = t.Row(i);
            for (int j = 0; j < t.Width; j++) y[row + j] = y[row + j] / sum[j];
        }
    }

    private static void ForwardDoubleTile([ReadOnlyOperand] double[] x, double[] y, Tile t, bool log)
    {
        var max = ColumnMax(x, t);
        var sum = new double[t.Width];
        for (int i = 0; i < t.AxisSize; i++)
        {
            long row = t.Row(i);
            for (int j = 0; j < t.Width; j++)
            {
                double e = Math.Exp(x[row + j] - max[j]);
                if (!log) y[row + j] = e;
                sum[j] = sum[j] + e;
            }
        }
        if (log) WriteLogSoftmax(x, y, t, max, sum);
        else Normalize(y, t, sum);
    }

    private static double[] ColumnMax([ReadOnlyOperand] double[] x, Tile t)
    {
        var max = new double[t.Width];
        for (int j = 0; j < t.Width; j++) max[j] = double.MinValue;
        for (int i = 0; i < t.AxisSize; i++)
        {
            long row = t.Row(i);
            for (int j = 0; j < t.Width; j++)
            {
                double v = x[row + j];
                if (v > max[j]) max[j] = v;
            }
        }
        return max;
    }

    private static void WriteLogSoftmax([ReadOnlyOperand] double[] x, double[] y, Tile t, double[] max, double[] sum)
    {
        for (int j = 0; j < t.Width; j++) sum[j] = Math.Log(sum[j]);
        for (int i = 0; i < t.AxisSize; i++)
        {
            long row = t.Row(i);
            for (int j = 0; j < t.Width; j++) y[row + j] = (x[row + j] - max[j]) - sum[j];
        }
    }

    private static void Normalize(double[] y, Tile t, double[] sum)
    {
        for (int i = 0; i < t.AxisSize; i++)
        {
            long row = t.Row(i);
            for (int j = 0; j < t.Width; j++) y[row + j] = y[row + j] / sum[j];
        }
    }

    private static void BackwardFloatTile([ReadOnlyOperand] float[] g, [ReadOnlyOperand] float[] y, float[] dx, Tile t)
    {
        var dot = new float[t.Width];
        for (int i = 0; i < t.AxisSize; i++)
        {
            long row = t.Row(i);
            for (int j = 0; j < t.Width; j++) dot[j] = dot[j] + g[row + j] * y[row + j];
        }
        for (int i = 0; i < t.AxisSize; i++)
        {
            long row = t.Row(i);
            for (int j = 0; j < t.Width; j++) dx[row + j] = y[row + j] * (g[row + j] - dot[j]);
        }
    }

    private static void BackwardDoubleTile([ReadOnlyOperand] double[] g, [ReadOnlyOperand] double[] y, double[] dx, Tile t)
    {
        var dot = new double[t.Width];
        for (int i = 0; i < t.AxisSize; i++)
        {
            long row = t.Row(i);
            for (int j = 0; j < t.Width; j++) dot[j] = dot[j] + g[row + j] * y[row + j];
        }
        for (int i = 0; i < t.AxisSize; i++)
        {
            long row = t.Row(i);
            for (int j = 0; j < t.Width; j++) dx[row + j] = y[row + j] * (g[row + j] - dot[j]);
        }
    }
}
