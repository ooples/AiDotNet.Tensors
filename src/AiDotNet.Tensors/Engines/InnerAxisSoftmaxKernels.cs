using System;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;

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
/// the divide or the log subtraction), so the results are bit-identical to the column-at-a-time loop for every
/// element type.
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

    /// <summary>
    /// <paramref name="output"/> = softmax (or log-softmax when <paramref name="log"/>) of <paramref name="input"/>
    /// over the middle axis of <c>[outerSize, axisSize, innerSize]</c>.
    /// </summary>
    internal static void Forward<T>(T[] input, T[] output, int outerSize, int axisSize, int innerSize, bool log)
    {
        if (outerSize <= 0 || axisSize <= 0 || innerSize <= 0) return;
        int tile = TileFor(outerSize, innerSize);
        int tilesPerOuter = (innerSize + tile - 1) / tile;
        long work = (long)outerSize * axisSize * innerSize * 3;
        if (typeof(T) == typeof(float))
        {
            var x = (float[])(object)input;
            var y = (float[])(object)output;
            CpuParallelSettings.ParallelForOrSerial(0, outerSize * tilesPerOuter, work,
                task => ForwardFloatTile(x, y, task / tilesPerOuter, (task % tilesPerOuter) * tile, tile, axisSize, innerSize, log));
            return;
        }
        if (typeof(T) == typeof(double))
        {
            var x = (double[])(object)input;
            var y = (double[])(object)output;
            CpuParallelSettings.ParallelForOrSerial(0, outerSize * tilesPerOuter, work,
                task => ForwardDoubleTile(x, y, task / tilesPerOuter, (task % tilesPerOuter) * tile, tile, axisSize, innerSize, log));
            return;
        }
        var numOps = MathHelper.GetNumericOperations<T>();
        CpuParallelSettings.ParallelForOrSerial(0, outerSize * tilesPerOuter, work,
            task => ForwardGenericTile(numOps, input, output, task / tilesPerOuter, (task % tilesPerOuter) * tile, tile, axisSize, innerSize, log));
    }

    /// <summary>
    /// <paramref name="gradInput"/> = <c>y * (g - sum_axis(g * y))</c>, the softmax backward over the middle axis of
    /// <c>[outerSize, axisSize, innerSize]</c>.
    /// </summary>
    internal static void Backward<T>(T[] gradOutput, T[] output, T[] gradInput, int outerSize, int axisSize, int innerSize)
    {
        if (outerSize <= 0 || axisSize <= 0 || innerSize <= 0) return;
        int tile = TileFor(outerSize, innerSize);
        int tilesPerOuter = (innerSize + tile - 1) / tile;
        long work = (long)outerSize * axisSize * innerSize * 2;
        if (typeof(T) == typeof(float))
        {
            var g = (float[])(object)gradOutput;
            var y = (float[])(object)output;
            var dx = (float[])(object)gradInput;
            CpuParallelSettings.ParallelForOrSerial(0, outerSize * tilesPerOuter, work,
                task => BackwardFloatTile(g, y, dx, task / tilesPerOuter, (task % tilesPerOuter) * tile, tile, axisSize, innerSize));
            return;
        }
        if (typeof(T) == typeof(double))
        {
            var g = (double[])(object)gradOutput;
            var y = (double[])(object)output;
            var dx = (double[])(object)gradInput;
            CpuParallelSettings.ParallelForOrSerial(0, outerSize * tilesPerOuter, work,
                task => BackwardDoubleTile(g, y, dx, task / tilesPerOuter, (task % tilesPerOuter) * tile, tile, axisSize, innerSize));
            return;
        }
        var numOps = MathHelper.GetNumericOperations<T>();
        CpuParallelSettings.ParallelForOrSerial(0, outerSize * tilesPerOuter, work,
            task => BackwardGenericTile(numOps, gradOutput, output, gradInput, task / tilesPerOuter, (task % tilesPerOuter) * tile, tile, axisSize, innerSize));
    }

    // The float and double tiles spell out FloatOperations / DoubleOperations (a > b, a - b, (float)Math.Exp,
    // (float)Math.Log, a + b, a / b, a * b), so they give the generic tile's results without its interface calls.

    private static void ForwardFloatTile(float[] x, float[] y, int outer, int j0, int tile, int axisSize, int innerSize, bool log)
    {
        int n = Math.Min(tile, innerSize - j0);
        var max = new float[n];
        var sum = new float[n];
        for (int j = 0; j < n; j++) max[j] = float.MinValue;
        long block = (long)outer * axisSize * innerSize + j0;
        for (int i = 0; i < axisSize; i++)
        {
            long row = block + (long)i * innerSize;
            for (int j = 0; j < n; j++)
            {
                float v = x[row + j];
                if (v > max[j]) max[j] = v;
            }
        }
        for (int i = 0; i < axisSize; i++)
        {
            long row = block + (long)i * innerSize;
            for (int j = 0; j < n; j++)
            {
                float e = (float)Math.Exp(x[row + j] - max[j]);
                if (!log) y[row + j] = e;
                sum[j] = sum[j] + e;
            }
        }
        if (log)
        {
            for (int j = 0; j < n; j++) sum[j] = (float)Math.Log(sum[j]);
            for (int i = 0; i < axisSize; i++)
            {
                long row = block + (long)i * innerSize;
                for (int j = 0; j < n; j++) y[row + j] = (x[row + j] - max[j]) - sum[j];
            }
            return;
        }
        for (int i = 0; i < axisSize; i++)
        {
            long row = block + (long)i * innerSize;
            for (int j = 0; j < n; j++) y[row + j] = y[row + j] / sum[j];
        }
    }

    private static void ForwardDoubleTile(double[] x, double[] y, int outer, int j0, int tile, int axisSize, int innerSize, bool log)
    {
        int n = Math.Min(tile, innerSize - j0);
        var max = new double[n];
        var sum = new double[n];
        for (int j = 0; j < n; j++) max[j] = double.MinValue;
        long block = (long)outer * axisSize * innerSize + j0;
        for (int i = 0; i < axisSize; i++)
        {
            long row = block + (long)i * innerSize;
            for (int j = 0; j < n; j++)
            {
                double v = x[row + j];
                if (v > max[j]) max[j] = v;
            }
        }
        for (int i = 0; i < axisSize; i++)
        {
            long row = block + (long)i * innerSize;
            for (int j = 0; j < n; j++)
            {
                double e = Math.Exp(x[row + j] - max[j]);
                if (!log) y[row + j] = e;
                sum[j] = sum[j] + e;
            }
        }
        if (log)
        {
            for (int j = 0; j < n; j++) sum[j] = Math.Log(sum[j]);
            for (int i = 0; i < axisSize; i++)
            {
                long row = block + (long)i * innerSize;
                for (int j = 0; j < n; j++) y[row + j] = (x[row + j] - max[j]) - sum[j];
            }
            return;
        }
        for (int i = 0; i < axisSize; i++)
        {
            long row = block + (long)i * innerSize;
            for (int j = 0; j < n; j++) y[row + j] = y[row + j] / sum[j];
        }
    }

    private static void ForwardGenericTile<T>(
        INumericOperations<T> numOps, T[] x, T[] y, int outer, int j0, int tile, int axisSize, int innerSize, bool log)
    {
        int n = Math.Min(tile, innerSize - j0);
        var max = new T[n];
        var sum = new T[n];
        for (int j = 0; j < n; j++) { max[j] = numOps.MinValue; sum[j] = numOps.Zero; }
        long block = (long)outer * axisSize * innerSize + j0;
        for (int i = 0; i < axisSize; i++)
        {
            long row = block + (long)i * innerSize;
            for (int j = 0; j < n; j++)
                if (numOps.GreaterThan(x[row + j], max[j])) max[j] = x[row + j];
        }
        for (int i = 0; i < axisSize; i++)
        {
            long row = block + (long)i * innerSize;
            for (int j = 0; j < n; j++)
            {
                T e = numOps.Exp(numOps.Subtract(x[row + j], max[j]));
                if (!log) y[row + j] = e;
                sum[j] = numOps.Add(sum[j], e);
            }
        }
        if (log)
        {
            for (int j = 0; j < n; j++) sum[j] = numOps.Log(sum[j]);
            for (int i = 0; i < axisSize; i++)
            {
                long row = block + (long)i * innerSize;
                for (int j = 0; j < n; j++) y[row + j] = numOps.Subtract(numOps.Subtract(x[row + j], max[j]), sum[j]);
            }
            return;
        }
        for (int i = 0; i < axisSize; i++)
        {
            long row = block + (long)i * innerSize;
            for (int j = 0; j < n; j++) y[row + j] = numOps.Divide(y[row + j], sum[j]);
        }
    }

    private static void BackwardFloatTile(float[] g, float[] y, float[] dx, int outer, int j0, int tile, int axisSize, int innerSize)
    {
        int n = Math.Min(tile, innerSize - j0);
        var dot = new float[n];
        long block = (long)outer * axisSize * innerSize + j0;
        for (int i = 0; i < axisSize; i++)
        {
            long row = block + (long)i * innerSize;
            for (int j = 0; j < n; j++) dot[j] = dot[j] + g[row + j] * y[row + j];
        }
        for (int i = 0; i < axisSize; i++)
        {
            long row = block + (long)i * innerSize;
            for (int j = 0; j < n; j++) dx[row + j] = y[row + j] * (g[row + j] - dot[j]);
        }
    }

    private static void BackwardDoubleTile(double[] g, double[] y, double[] dx, int outer, int j0, int tile, int axisSize, int innerSize)
    {
        int n = Math.Min(tile, innerSize - j0);
        var dot = new double[n];
        long block = (long)outer * axisSize * innerSize + j0;
        for (int i = 0; i < axisSize; i++)
        {
            long row = block + (long)i * innerSize;
            for (int j = 0; j < n; j++) dot[j] = dot[j] + g[row + j] * y[row + j];
        }
        for (int i = 0; i < axisSize; i++)
        {
            long row = block + (long)i * innerSize;
            for (int j = 0; j < n; j++) dx[row + j] = y[row + j] * (g[row + j] - dot[j]);
        }
    }

    private static void BackwardGenericTile<T>(
        INumericOperations<T> numOps, T[] g, T[] y, T[] dx, int outer, int j0, int tile, int axisSize, int innerSize)
    {
        int n = Math.Min(tile, innerSize - j0);
        var dot = new T[n];
        for (int j = 0; j < n; j++) dot[j] = numOps.Zero;
        long block = (long)outer * axisSize * innerSize + j0;
        for (int i = 0; i < axisSize; i++)
        {
            long row = block + (long)i * innerSize;
            for (int j = 0; j < n; j++) dot[j] = numOps.Add(dot[j], numOps.Multiply(g[row + j], y[row + j]));
        }
        for (int i = 0; i < axisSize; i++)
        {
            long row = block + (long)i * innerSize;
            for (int j = 0; j < n; j++) dx[row + j] = numOps.Multiply(y[row + j], numOps.Subtract(g[row + j], dot[j]));
        }
    }
}
