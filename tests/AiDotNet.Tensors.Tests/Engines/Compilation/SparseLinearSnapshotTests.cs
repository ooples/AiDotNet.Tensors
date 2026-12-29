using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.BlasManaged;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

/// <summary>
/// #1235: <c>SparseLinearFusionPattern</c> snapshotted a mostly-zero MatMul weight to CSR at compile time and used the
/// snapshot forever, so a weight written after compile (an ONNX graph input fed per call, a fine-tuned or reloaded
/// weight) kept producing the trace-time result. The fused node now re-checks the weight's mutation version each
/// execute: a sparse rewrite rebuilds the CSR, a dense rewrite switches to the dense GEMM.
/// </summary>
[Collection("GemmDeterminismSerial")]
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

    private static Action SaveOption<T>(LegacyEnvironmentOption<T> option)
    {
        if (!option.IsSet) return option.Clear;
        var value = option.Value;
        return () => option.Set(value);
    }

    private static void CheckCancellation(int rows, int width, int outputs, int second, int third)
    {
        using var restore = TensorCodecOptions.Push(new TensorCodecOptions
        {
            EnableDataflowFusion = false,
            EnableSpectralDecomposition = false,
        });
        using var x = new Tensor<float>(new[] { rows, width });
        using var w = new Tensor<float>(new[] { width, outputs });
        for (int row = 0; row < rows; row++)
        {
            x[row, 0] = 16777216f;
            x[row, second] = 1f;
            x[row, third] = 16777216f;
        }
        for (int col = 0; col < outputs; col++)
        {
            w[0, col] = 1f;
            w[second, col] = 1f;
            w[third, col] = -1f;
        }
        var engine = new CpuEngine();
        using var expected = engine.TensorMatMul(x, w);
        using var graph = GraphMode.EnableInference();
        using var plan = graph.CompileInference<float>(engine.TensorMatMul(x, w));
        Assert.Contains("FusedSparseLinear", StepNames(plan));
        Assert.Equal(expected.ToArray(), plan.Execute().ToArray());
    }

    [Theory]
    [InlineData(true, 64)]
    [InlineData(false, 64)]
    [InlineData(true, 1024)]
    public void SparseProjection_RespectsForwardDepthOverride(bool enabled, int depth)
    {
        var restoreDepth = SaveOption(BlasGemmOptions.GemmKcOption);
        var restoreBlocking = SaveOption(BlasGemmOptions.ForwardPackBothBlockingOption);
        try
        {
            BlasGemmOptions.ForwardPackBothBlocking = enabled;
            BlasGemmOptions.GemmKc = depth;
            CheckCancellation(64, 767, 128, 63, 64);
            CheckCancellation(67, 767, 129, 63, 64);
        }
        finally
        {
            restoreDepth();
            restoreBlocking();
        }
    }

    [Fact]
    public void SparseProjection_UnsortedRowsPreserveDuplicateEntryOrder()
    {
        const float large = 18014398509481984f;
        int[] columns = { 2, 2, 1, 2, 3, 1, 3, 3 };
        using var sparse = new Tensor<float>(new[] { large, -large, 1f, 2f, large, 1f, 1f, -large }, new[] { 8 });
        using var x = new Tensor<float>(new[] { 1f, 1f, 1f, 1f }, new[] { 1, 4 });
        using var actual = new Tensor<float>(new[] { 1, 2 });
        AiDotNet.Tensors.Helpers.CpuFusedOperations.FusedSparseLinear(
            x, new[] { 0, 4, 8 }, columns, sparse, null, FusedActivationType.None, actual);
        Assert.Equal(new[] { 2f, 0f }, actual.ToArray());
    }

    [Fact]
    public void SparseProjection_UnsortedColumnsStayInTheirDensePanelsWithoutMutatingCsr()
    {
        var restoreMinWork = SaveOption(CpuEngineOptions.GemmParallelMinWorkOption);
        var restoreChunk = SaveOption(CpuEngineOptions.GemmMinFmasPerChunkOption);
        try
        {
            CpuEngineOptions.GemmParallelMinWork = 4194304;
            CpuEngineOptions.GemmMinFmasPerChunk = 4194304;
            const int rows = 63, width = 1033, outputs = 129;
            // Columns 0 and 1 cancel in the first slice. Moving column 1 into the
            // second slice swallows both unit terms, even with double accumulation.
            const float large = 18014398509481984f;
            int[] columns = { 5, 0, 516, 1, 517, 8, 9 };
            float[] values = { 7f, large, 1f, -large, 1f, -4f, 3f };
            var offsets = Enumerable.Repeat(columns.Length, outputs + 1).ToArray();
            offsets[0] = 0;
            offsets[1] = 1;
            offsets[2] = 1;
            offsets[3] = 5;
            var inputColumns = columns.ToArray();
            using var sparse = new Tensor<float>(values.ToArray(), new[] { values.Length });
            using var x = new Tensor<float>(Enumerable.Repeat(1f, rows * width).ToArray(), new[] { rows, width });
            using var weights = new Tensor<float>(new[] { width, outputs });
            for (int j = 0; j < outputs; j++)
                for (int p = offsets[j]; p < offsets[j + 1]; p++)
                    weights[columns[p], j] = values[p];
            using var expected = new CpuEngine().TensorMatMul(x, weights);
            using var actual = new Tensor<float>(new[] { rows, outputs });
            AiDotNet.Tensors.Helpers.CpuFusedOperations.FusedSparseLinear(x, offsets, inputColumns, sparse, null, FusedActivationType.None, actual);
            Assert.Equal(2f, expected[0, 2]);
            Assert.Equal(expected.ToArray(), actual.ToArray());
            Assert.Equal(columns, inputColumns);
            Assert.Equal(values, sparse.ToArray());
        }
        finally
        {
            restoreMinWork();
            restoreChunk();
        }
    }

    [Fact]
    public void SparseProjection_SplitKChoosesPanelDepthForEachSlice()
    {
        var restoreMinWork = SaveOption(CpuEngineOptions.GemmParallelMinWorkOption);
        var restoreChunk = SaveOption(CpuEngineOptions.GemmMinFmasPerChunkOption);
        try
        {
            CpuEngineOptions.GemmParallelMinWork = 4194304;
            CpuEngineOptions.GemmMinFmasPerChunk = 4194304;
            // The 516- and 517-element slices fall on opposite sides of the direct-2D cutoff.
            CheckCancellation(63, 1033, 129, 512, 513);
        }
        finally
        {
            restoreMinWork();
            restoreChunk();
        }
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

        using var restore = TensorCodecOptions.Push(new TensorCodecOptions
        {
            EnableDataflowFusion = false,
            EnableSpectralDecomposition = false,
        });
        using var scope = GraphMode.EnableInference();
        var y = engine.TensorMatMul(x, weights);
        if (withBias) y = engine.TensorAdd(y, bias);
        using var plan = scope.CompileInference<float>(y);
        Assert.Contains("FusedSparseLinear", StepNames(plan));
        Assert.Equal(expected.ToArray(), plan.Execute().ToArray());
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
        using (TensorCodecOptions.Push(new TensorCodecOptions
        {
            EnableDataflowFusion = false,
            EnableSpectralDecomposition = false,
        }))
        {
            using var scope = GraphMode.EnableInference();
            var y = engine.TensorMatMul(x, w);
            plan = scope.CompileInference<float>(y);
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
