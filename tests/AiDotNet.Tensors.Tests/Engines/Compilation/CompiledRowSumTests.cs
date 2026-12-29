using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

public class CompiledRowSumTests
{
    [Theory]
    [InlineData(4, false, false)]
    [InlineData(12, true, false)]
    [InlineData(65537, false, true)]
    [InlineData(200003, true, true)]
    public void LastAxisSumPreservesCancellationTermsForOneAndTwoRows(int width, bool keepDims, bool rankThree)
    {
        var engine = new CpuEngine();
        using var cache = new CompiledModelCache<float>();
        foreach (int rows in new[] { 1, 2 })
        {
            int[] shape = rankThree ? new[] { 1, rows, width } : new[] { rows, width };
            int[] axes = { keepDims ? -1 : shape.Length - 1 };
            var data = new float[rows * width];
            // The exact first row sum is 4. A float-only left fold loses the unit.
            data[0] = 16777216f;
            data[1] = 1f;
            data[2] = -16777216f;
            data[3] = 3f;
            if (rows > 1) data[width] = -5f;
            var expected = rows == 1 ? new[] { 4f } : new[] { 4f, -5f };
            var input = new Tensor<float>(data, shape);
            var eager = engine.ReduceSum(input, axes, keepDims);
            Assert.Equal(expected, eager.ToArray());
            var inference = cache.GetOrCompileInference(input, () => engine.ReduceSum(input, axes, keepDims));
            var result = inference.Execute();
            Assert.Equal(eager.Shape.ToArray(), result.Shape.ToArray());
            Assert.Equal(expected, result.ToArray());

            ICompiledTrainingPlan<float> plan;
            Tensor<float> sums;
            using (var scope = GraphMode.Enable())
            {
                sums = engine.ReduceSum(input, axes, keepDims);
                engine.ReduceSum(sums, null);
                plan = scope.CompileTraining(new[] { input });
            }

            using (plan)
            {
                plan.Step();
                Assert.Equal(expected, sums.ToArray());
                var gradients = plan.Gradients[0].ToArray();
                Assert.Equal(data.Length, gradients.Length);
                Assert.True(Array.TrueForAll(gradients, g => g == 1f));
            }
        }
    }
}
