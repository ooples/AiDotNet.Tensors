using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

/// <summary>
/// #1235: <c>SparseLinearFusionPattern</c> snapshotted a mostly-zero MatMul weight to CSR at compile time and used the
/// snapshot forever, so a weight written after compile (an ONNX graph input fed per call, a fine-tuned or reloaded
/// weight) kept producing the trace-time result. The fused node now re-checks the weight's mutation version each
/// execute: a sparse rewrite rebuilds the CSR, a dense rewrite switches to the dense GEMM.
/// </summary>
public class SparseLinearSnapshotTests
{
    private const int Batch = 3, In = 8, Out = 6;

    private static float[] Reference(float[] x, float[] w)
    {
        var y = new float[Batch * Out];
        for (int b = 0; b < Batch; b++)
            for (int o = 0; o < Out; o++)
            {
                float s = 0;
                for (int i = 0; i < In; i++) s += x[b * In + i] * w[i * Out + o];
                y[b * Out + o] = s;
            }
        return y;
    }

    private static void SetAll(Tensor<float> t, float[] values)
    {
        for (int i = 0; i < values.Length; i++) t[i] = values[i]; // the public indexer bumps the version
    }

    [Theory]
    [InlineData(3, 19, 13)]
    [InlineData(11, 767, 19)]
    [InlineData(63, 767, 19)]
    [InlineData(64, 767, 19)]
    [InlineData(67, 767, 19)]
    [InlineData(47, 1537, 43)]
    public void SparseProjection_PreservesDensePanelAndTailRounding(int rows, int width, int outputs)
    {
        var engine = new CpuEngine();
        using var x = new Tensor<float>(Enumerable.Range(0, rows * width)
            .Select(i => (float)(Math.Sin(3.07 * i) * 1e-6)).ToArray(), new[] { rows, width });
        using var weights = new Tensor<float>(new[] { width, outputs });
        int[] positions = { 0, width / 3, width / 2 + 1, width - 1 };
        for (int j = 0; j < outputs; j++)
            for (int p = 0; p < positions.Length; p++)
                weights[positions[p], j] = (float)Math.Sin(0.3 + 1.21 * j - p * 0.92);

        using var expected = engine.TensorMatMul(x, weights);
        using var scope = GraphMode.EnableInference();
        var projected = engine.TensorMatMul(x, weights);
        using var plan = scope.CompileInference<float>(projected);
        Assert.Contains("FusedSparseLinear", StepNames(plan));
        Assert.Equal(expected.ToArray(), plan.Execute().ToArray());
    }

    [Theory]
    [InlineData(16, false)]
    [InlineData(64, false)]
    [InlineData(16, true)]
    [InlineData(64, true)]
    public void BilinearProjection_PreservesDenseRoundingAndAppliesBiasLast(int rows, bool withBias)
    {
        // The two separable bilinear projections that resize 16x16 mask logits to 64x64.
        // The larger shape also exercises the per-output parallel dispatch.
        const int inputWidth = 16, outputWidth = 64;
        var engine = new CpuEngine();
        var x = new Tensor<float>(Enumerable.Range(0, rows * inputWidth)
            .Select(i => (float)(Math.Sin(3.07 * i) * 1e-6)).ToArray(), new[] { rows, inputWidth });
        var weights = new Tensor<float>(new[] { inputWidth, outputWidth });
        var bias = new Tensor<float>(new[] { outputWidth });
        for (int j = 0; j < outputWidth; ++j)
        {
            float position = Math.Max(0f, (j + 0.5f) * 0.25f - 0.5f);
            int low = (int)position;
            int high = Math.Min(low + 1, inputWidth - 1);
            float t = position - low;
            weights[low, j] += 1 - t;
            weights[high, j] += t;
            bias[j] = (float)(Math.Cos(j * 0.41) * 1e-7);
        }

        var expected = engine.TensorMatMul(x, weights);
        if (withBias) expected = engine.TensorAdd(expected, bias);

        var prior = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current;
        AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.SetCurrent(new AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions
        {
            EnableDataflowFusion = false,
            EnableSpectralDecomposition = false,
        });
        try
        {
            using var scope = GraphMode.EnableInference();
            var y = engine.TensorMatMul(x, weights);
            if (withBias) y = engine.TensorAdd(y, bias);
            using var plan = scope.CompileInference<float>(y);
            Assert.Contains("FusedSparseLinear", StepNames(plan));
            Assert.Equal(expected.ToArray(), plan.Execute().ToArray());
        }
        finally
        {
            AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.SetCurrent(prior);
        }
    }

    [Fact]
    public void WeightWrittenAfterCompile_IsUsed_SparseThenDenseThenSparse()
    {
        var engine = new CpuEngine();
        var xData = Enumerable.Range(0, Batch * In).Select(i => (float)Math.Sin(i + 1)).ToArray();
        var x = new Tensor<float>((float[])xData.Clone(), new[] { Batch, In });
        var w = new Tensor<float>(new float[In * Out], new[] { In, Out });
        w[0] = 1f; // mostly zero at compile time: the sparse fusion takes it

        // The ONNX importer's options: dataflow fusion off, so the sparse-linear pattern sees the MatMul.
        CompiledInferencePlan<float> plan;
        AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.SetCurrent(new AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions
        {
            EnableDataflowFusion = false,
            EnableSpectralDecomposition = false,
        });
        try
        {
            using var scope = GraphMode.EnableInference();
            var y = engine.TensorMatMul(x, w);
            plan = scope.CompileInference<float>(y);
        }
        finally
        {
            AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.SetCurrent(null);
        }
        Assert.Contains("FusedSparseLinear", StepNames(plan)); // the guarded node is what runs

        // Still sparse after the write: the CSR is rebuilt.
        var sparse = new float[In * Out];
        sparse[3 * Out + 2] = 2f; sparse[7 * Out + 5] = -1.5f;
        SetAll(w, sparse);
        Assert.Equal(Reference(xData, sparse), plan.Execute().ToArray());

        // Dense now: the dense path, on the current values.
        var dense = Enumerable.Range(0, In * Out).Select(i => (float)Math.Cos(i) + 0.1f).ToArray();
        SetAll(w, dense);
        var got = plan.Execute().ToArray();
        var want = Reference(xData, dense);
        for (int i = 0; i < want.Length; i++) Assert.True(Math.Abs(got[i] - want[i]) < 1e-4f, $"dense [{i}] {got[i]} vs {want[i]}");

        // Back to sparse.
        SetAll(w, sparse);
        Assert.Equal(Reference(xData, sparse), plan.Execute().ToArray());
    }

    private static string[] StepNames(CompiledInferencePlan<float> plan)
    {
        var steps = typeof(CompiledInferencePlan<float>)
            .GetField("_steps", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
            ?.GetValue(plan) as Array;
        const System.Reflection.BindingFlags all = System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance;
        return steps?.Cast<object>().Select(s => s.GetType().GetField("OpName", all)?.GetValue(s) as string ?? "").ToArray()
            ?? Array.Empty<string>();
    }
}
