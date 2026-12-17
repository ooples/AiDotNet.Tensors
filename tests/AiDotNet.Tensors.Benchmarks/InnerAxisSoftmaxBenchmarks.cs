#if NET8_0_OR_GREATER
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using BenchmarkDotNet.Attributes;
using BenchmarkDotNet.Jobs;

namespace AiDotNet.Tensors.Benchmarks;

/// <summary>
/// ooples/AiDotNet#1622: float softmax, log-softmax and softmax backward over axis 0 of a <c>[4096, 256]</c> block, the
/// shape of kMaX-DeepLab's instance-discrimination loss. "Before" is the former column-at-a-time loop, reproduced
/// verbatim (one task per column, a stride-256 walk, a fresh array per column); "after" is the engine call, which now
/// walks tiles of adjacent columns row by row.
///
/// Run:
///   dotnet run -c Release --project tests/AiDotNet.Tensors.Benchmarks -- --inner-axis-softmax
///   dotnet run -c Release --project tests/AiDotNet.Tensors.Benchmarks -- --inner-axis-softmax-abba
/// </summary>
[SimpleJob(RuntimeMoniker.Net10_0, launchCount: 1, warmupCount: 3, iterationCount: 10)]
[MemoryDiagnoser]
[MarkdownExporterAttribute.GitHub]
public class InnerAxisSoftmaxBenchmarks
{
    private const int Rows = 4096, Columns = 256;
    private static readonly int[] Shape = { Rows, Columns };

    private readonly CpuEngine _engine = new();
    private Tensor<float> _x = new(new[] { 1 });
    private Tensor<float> _g = new(new[] { 1 });
    private Tensor<float> _y = new(new[] { 1 });
    // The baselines read these copies, taken once here: the engine reads its backing array without copying either.
    private float[] _xa = Array.Empty<float>();
    private float[] _ga = Array.Empty<float>();
    private float[] _ya = Array.Empty<float>();

    [GlobalSetup]
    public void Setup()
    {
        (_x, _g) = Inputs();
        _y = _engine.Softmax(_x, 0);
        _xa = _x.ToArray();
        _ga = _g.ToArray();
        _ya = _y.ToArray();
    }

    [Benchmark(Baseline = true, Description = "softmax axis 0, before (column loop)")]
    public float[] SoftmaxBefore() => ColumnLoopSoftmax(_xa, log: false);

    [Benchmark(Description = "softmax axis 0, after (engine)")]
    public Tensor<float> SoftmaxAfter() => _engine.Softmax(_x, 0);

    [Benchmark(Description = "log-softmax axis 0, before (column loop)")]
    public float[] LogSoftmaxBefore() => ColumnLoopSoftmax(_xa, log: true);

    [Benchmark(Description = "log-softmax axis 0, after (engine)")]
    public Tensor<float> LogSoftmaxAfter() => _engine.TensorLogSoftmax(_x, 0);

    [Benchmark(Description = "softmax backward axis 0, before (column loop)")]
    public float[] BackwardBefore() => ColumnLoopBackward(_ga, _ya);

    [Benchmark(Description = "softmax backward axis 0, after (engine)")]
    public Tensor<float> BackwardAfter() => _engine.SoftmaxBackward(_g, _y, 0);

    /// <summary>
    /// Times each before/after pair in windows of A, B, B, A (cancelling first-order drift) and prints the median of
    /// A / B over the windows, so above 1 means the engine call is faster. Raw <see cref="Stopwatch"/> times.
    /// </summary>
    public static void RunAbba(int windows = 7, int iterations = 10)
    {
        var engine = new CpuEngine();
        var (x, g) = Inputs();
        var y = engine.Softmax(x, 0);
        var xa = x.ToArray(); var ga = g.ToArray(); var ya = y.ToArray();
        Console.WriteLine($"ABBA, float [{Rows}, {Columns}] over axis 0, {windows} windows of {iterations} calls, "
            + $"{Environment.ProcessorCount} logical CPUs");
        Report("softmax", () => ColumnLoopSoftmax(xa, log: false), () => engine.Softmax(x, 0), windows, iterations);
        Report("log-softmax", () => ColumnLoopSoftmax(xa, log: true), () => engine.TensorLogSoftmax(x, 0), windows, iterations);
        Report("softmax backward", () => ColumnLoopBackward(ga, ya), () => engine.SoftmaxBackward(g, y, 0), windows, iterations);
    }

    private static (Tensor<float> X, Tensor<float> G) Inputs()
    {
        var rng = new Random(1622);
        var x = new float[Rows * Columns];
        var g = new float[Rows * Columns];
        for (int i = 0; i < x.Length; i++) { x[i] = (float)(rng.NextDouble() * 12 - 6); g[i] = (float)(rng.NextDouble() * 2 - 1); }
        return (new Tensor<float>(x, Shape), new Tensor<float>(g, Shape));
    }

    // The former generic path of CpuEngine.Softmax / TensorLogSoftmax / SoftmaxBackward for innerSize > 1.
    private static float[] ColumnLoopSoftmax(float[] input, bool log)
    {
        var numOps = MathHelper.GetNumericOperations<float>();
        var output = new float[input.Length];
        const int outerSize = 1, axisSize = Rows, innerSize = Columns;
        CpuParallelSettings.ParallelForOrSerial(0, outerSize * innerSize, (long)outerSize * innerSize * axisSize, idx =>
        {
            int outer = idx / innerSize, inner = idx % innerSize;
            float maxVal = numOps.MinValue;
            for (int i = 0; i < axisSize; i++)
            {
                int k = (outer * axisSize + i) * innerSize + inner;
                if (numOps.GreaterThan(input[k], maxVal)) maxVal = input[k];
            }
            float sumExp = numOps.Zero;
            if (log)
            {
                for (int i = 0; i < axisSize; i++)
                    sumExp = numOps.Add(sumExp, numOps.Exp(numOps.Subtract(input[(outer * axisSize + i) * innerSize + inner], maxVal)));
                float logSumExp = numOps.Log(sumExp);
                for (int i = 0; i < axisSize; i++)
                {
                    int k = (outer * axisSize + i) * innerSize + inner;
                    output[k] = numOps.Subtract(numOps.Subtract(input[k], maxVal), logSumExp);
                }
                return;
            }
            var expVals = new float[axisSize];
            for (int i = 0; i < axisSize; i++)
            {
                expVals[i] = numOps.Exp(numOps.Subtract(input[(outer * axisSize + i) * innerSize + inner], maxVal));
                sumExp = numOps.Add(sumExp, expVals[i]);
            }
            for (int i = 0; i < axisSize; i++)
                output[(outer * axisSize + i) * innerSize + inner] = numOps.Divide(expVals[i], sumExp);
        });
        return output;
    }

    private static float[] ColumnLoopBackward(float[] gradOutput, float[] outputData)
    {
        var numOps = MathHelper.GetNumericOperations<float>();
        var gradInput = new float[gradOutput.Length];
        const int outerSize = 1, axisSize = Rows, innerSize = Columns;
        CpuParallelSettings.ParallelForOrSerial(0, outerSize * innerSize, (long)outerSize * innerSize * axisSize, idx =>
        {
            int outer = idx / innerSize, inner = idx % innerSize;
            float dot = numOps.Zero;
            for (int i = 0; i < axisSize; i++)
            {
                int k = (outer * axisSize + i) * innerSize + inner;
                dot = numOps.Add(dot, numOps.Multiply(gradOutput[k], outputData[k]));
            }
            for (int i = 0; i < axisSize; i++)
            {
                int k = (outer * axisSize + i) * innerSize + inner;
                gradInput[k] = numOps.Multiply(outputData[k], numOps.Subtract(gradOutput[k], dot));
            }
        });
        return gradInput;
    }

    private static void Report(string label, Action before, Action after, int windows, int iterations)
    {
        for (int i = 0; i < 2; i++) { before(); after(); }
        var ratios = new List<double>(windows);
        var a = new List<double>(windows);
        var b = new List<double>(windows);
        for (int w = 0; w < windows; w++)
        {
            double a1 = Time(before, iterations), b1 = Time(after, iterations), b2 = Time(after, iterations), a2 = Time(before, iterations);
            double am = (a1 + a2) / 2, bm = (b1 + b2) / 2;
            a.Add(am); b.Add(bm); ratios.Add(am / bm);
        }
        Console.WriteLine($"{label}: before {Median(a):F0} us, after {Median(b):F0} us, "
            + $"before/after median {Median(ratios):F2} [min {ratios.Min():F2}, max {ratios.Max():F2}]");
    }

    private static double Time(Action action, int iterations)
    {
        long start = Stopwatch.GetTimestamp();
        for (int i = 0; i < iterations; i++) action();
        return (Stopwatch.GetTimestamp() - start) * 1e6 / Stopwatch.Frequency / iterations;
    }

    private static double Median(List<double> values)
    {
        var sorted = values.OrderBy(v => v).ToList();
        return sorted[sorted.Count / 2];
    }
}
#endif
