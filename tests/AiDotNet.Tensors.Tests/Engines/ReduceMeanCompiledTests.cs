using System;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// The compiled float single-axis ReduceMean node: forward means and the broadcast dY / axisSize gradient, on every
/// step of a compiled plan, against a double-precision transcription.
/// </summary>
public class ReduceMeanCompiledTests
{
    public static TheoryData<int[], int, bool> Cases => new()
    {
        { new[] { 64, 32, 64 }, 1, false },   // sequence pooling
        { new[] { 3, 5, 7 }, 0, true },       // first axis, keepDims
        { new[] { 3, 5, 7 }, 2, false },      // last axis (inner = 1)
        { new[] { 4, 6, 9 }, -2, true },      // negative axis
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public async Task CompiledPlan_MatchesReference_OnEveryStep(int[] shape, int axis, bool keepDims)
    {
        await Task.Yield();
        var rng = new Random(3);
        int n = 1; foreach (var d in shape) n *= d;
        var xa = new float[n];
        for (int i = 0; i < n; i++) xa[i] = (float)(rng.NextDouble() * 2 - 1);
        var x = new Tensor<float>(xa, shape);
        int ax = axis < 0 ? shape.Length + axis : axis;
        int outer = 1, inner = 1, size = shape[ax];
        for (int d = 0; d < ax; d++) outer *= shape[d];
        for (int d = ax + 1; d < shape.Length; d++) inner *= shape[d];
        var ga = new float[outer * inner];
        for (int i = 0; i < ga.Length; i++) ga[i] = (float)(rng.NextDouble() * 2 - 1);

        var expectedY = new double[outer * inner];
        var expectedDx = new double[n];
        for (int o = 0; o < outer; o++)
            for (int i = 0; i < inner; i++)
            {
                double s = 0;
                for (int a = 0; a < size; a++) s += xa[(o * size + a) * inner + i];
                expectedY[o * inner + i] = s / size;
                for (int a = 0; a < size; a++) expectedDx[(o * size + a) * inner + i] = ga[o * inner + i] / (double)size;
            }

        var engine = new CpuEngine();
        ICompiledTrainingPlan<float> plan;
        Tensor<float> y;
        using (var scope = GraphMode.Enable())
        {
            y = engine.ReduceMean(x, new[] { axis }, keepDims);
            var g = new Tensor<float>(ga, y.Shape.ToArray());
            engine.ReduceSum(engine.TensorMultiply(y, g), null);
            plan = scope.CompileTraining(new[] { x });
        }
        using (plan)
        {
            for (int step = 0; step < 2; step++)
            {
                plan.Step();
                AssertClose(expectedY, y.ToArray(), $"y step {step}");
                AssertClose(expectedDx, plan.Gradients[0].ToArray(), $"dX step {step}");
            }
        }
    }

    [Theory]
    [InlineData(0, 12, false)]
    [InlineData(1, 12, true)]
    [InlineData(2, 12, false)]
    [InlineData(5, 257, true)]
    [InlineData(2, 65537, true)]
    public void ContiguousRowMeansMatchEagerExactlyAndBroadcastTheirGradients(int rows, int width, bool keepDims)
    {
        var engine = new CpuEngine();
        int count = Math.Max(rows, 1);
        int[] shape = rows == 0 ? new[] { width } : new[] { rows, width };
        var data = new float[count * width];
        for (int row = 0; row < count; row++)
            for (int i = 0; i < width; i++)
                data[row * width + i] = (float)Math.Sin(.3 * (12 + row + i));
        var x = new Tensor<float>(data, shape);
        var eager = engine.ReduceMean(x, new[] { -1 }, keepDims);
        using var cache = new CompiledModelCache<float>();
        var prediction = cache.GetOrCompileInference(x, () => engine.ReduceMean(x, new[] { -1 }, keepDims));
        Assert.Equal(eager.ToArray(), prediction.Execute().ToArray());
        ICompiledTrainingPlan<float> plan;
        Tensor<float> means;
        using (var scope = GraphMode.Enable())
        {
            means = engine.ReduceMean(x, new[] { -1 }, keepDims);
            engine.ReduceSum(means, null);
            plan = scope.CompileTraining(new[] { x });
        }

        using (plan)
        {
            for (int step = 0; step < 2; step++)
            {
                plan.Step();
                Assert.Equal(eager.Shape.ToArray(), means.Shape.ToArray());
                Assert.Equal(eager.ToArray(), means.ToArray());
                var dx = plan.Gradients[0].ToArray();
                Assert.Equal(data.Length, dx.Length);
                for (int i = 0; i < dx.Length; i++) Assert.Equal(1f / width, dx[i]);
            }
        }
    }

    [Fact]
    public void ScalarOutputKeepsTheSameSmallTermsAsOneRowOfABatch()
    {
        var engine = new CpuEngine();
        using var cache = new CompiledModelCache<float>();
        // Exact sum 4. A float-only left fold loses the unit between the two large terms.
        var data = new[] { 16777216f, 1f, -16777216f, 3f };
        foreach (int rows in new[] { 1, 2 })
        {
            var values = new float[rows * data.Length];
            data.CopyTo(values, 0);
            var x = new Tensor<float>(values, new[] { rows, data.Length, 1 });
            var plan = cache.GetOrCompileInference(x, () => engine.ReduceMean(x, new[] { 1 }, true));
            var actual = plan.Execute().ToArray();
            Assert.Equal(rows, actual.Length);
            Assert.Equal(1f, actual[0]);
            if (rows == 2) Assert.Equal(0f, actual[1]);
        }
    }

    private static void AssertClose(double[] expected, float[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        double maxErr = 0;
        for (int i = 0; i < expected.Length; i++) maxErr = Math.Max(maxErr, Math.Abs(expected[i] - actual[i]));
        Assert.True(maxErr <= 1e-5, $"{what}: max |error| {maxErr:G4}");
    }
}
