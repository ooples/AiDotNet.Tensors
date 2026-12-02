using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

[Collection("CompilationGlobalState")]
public class CpuDeferredTrainingTraceTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Compiled_replay_preserves_views_gradients_and_live_parameter_updates(bool defer)
    {
        bool previous = LazyTensorScope.DeferCpuTrainingOutputs;
        var engine = AiDotNetEngine.Current;
        try
        {
            LazyTensorScope.DeferCpuTrainingOutputs = defer;
            var cpu = new CpuEngine();
            AiDotNetEngine.Current = cpu;
            using var parameter = new Tensor<float>(new[] { 1f, 2f, -3f }, new[] { 1, 3 });
            using var coefficients = new Tensor<float>(new[] { .5f, -1f, 2f }, new[] { 3, 1 });
            using var scope = GraphMode.EnableTraining(new[] { parameter });
            var scaled = cpu.TensorMultiplyScalar(parameter, 2f);
            var view = cpu.Reshape(cpu.Reshape(scaled, new[] { 3 }), new[] { 1, 3 });
            var loss = cpu.TensorMatMul(view, coefficients);
            using var plan = scope.CompileTraining(new[] { parameter }, loss);
            Assert.Equal(-15f, plan.Step().ToArray()[0]);
            Assert.NotNull(parameter.Grad);
            Assert.Equal(new[] { 1f, -2f, 4f }, parameter.Grad!.ToArray());
            parameter[0, 0] = 5f;
            Assert.Equal(-11f, plan.Step().ToArray()[0]);
            Assert.Equal(new[] { 1f, -2f, 4f }, parameter.Grad!.ToArray());
        }
        finally
        {
            LazyTensorScope.DeferCpuTrainingOutputs = previous;
            AiDotNetEngine.Current = engine;
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Host_read_realizes_the_recorded_training_value_and_preserves_its_input(bool defer)
    {
        bool previous = LazyTensorScope.DeferCpuTrainingOutputs;
        var engine = AiDotNetEngine.Current;
        try
        {
            LazyTensorScope.DeferCpuTrainingOutputs = defer;
            var cpu = new CpuEngine();
            AiDotNetEngine.Current = cpu;
            using var input = new Tensor<float>(new[] { 1, 65536 });
            input[0, 0] = 3f;
            input[0, 65535] = -7f;
            using var scope = GraphMode.EnableTraining(new[] { input });
            using var output = cpu.TensorMultiplyScalar(input, 2f);
            Assert.Equal(defer, output.HasDeferredHostStorage);
            Assert.Equal(6f, output[0, 0]);
            Assert.Equal(-14f, output[0, 65535]);
            Assert.False(output.HasDeferredHostStorage);
            Assert.Equal(3f, input[0, 0]);
            Assert.Equal(-7f, input[0, 65535]);
        }
        finally
        {
            LazyTensorScope.DeferCpuTrainingOutputs = previous;
            AiDotNetEngine.Current = engine;
        }
    }

    [Fact]
    public void Compatibility_trace_keeps_its_existing_allocation_contract()
    {
        bool previous = LazyTensorScope.DeferCpuTrainingOutputs;
        var engine = AiDotNetEngine.Current;
        try
        {
            LazyTensorScope.DeferCpuTrainingOutputs = true;
            var cpu = new CpuEngine();
            AiDotNetEngine.Current = cpu;
            using var input = new Tensor<double>(new[] { 32 });
            input[0] = 5d;
            using var scope = GraphMode.Enable();
            using var output = cpu.TensorMultiplyScalar(input, 3d);
            Assert.False(output.HasDeferredHostStorage);
            Assert.Equal(15d, output[0]);
        }
        finally
        {
            LazyTensorScope.DeferCpuTrainingOutputs = previous;
            AiDotNetEngine.Current = engine;
        }
    }

    /// <summary>
    /// An op that fills its output through <c>LeaseArray</c> (the float-index embedding gather) wrote into a throwaway
    /// copy when the output's host storage was deferred: the lease fell back to <c>ToArray()</c> because no backing
    /// array existed yet, so a host read during the trace saw zeros and the compiled loss and gradients diverged from
    /// the eager tape.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void An_output_filled_through_a_leased_array_keeps_its_values_when_its_storage_is_deferred(bool defer)
    {
        bool previous = LazyTensorScope.DeferCpuTrainingOutputs;
        var engine = AiDotNetEngine.Current;
        try
        {
            LazyTensorScope.DeferCpuTrainingOutputs = defer;
            var cpu = new CpuEngine();
            AiDotNetEngine.Current = cpu;
            var table = new float[15];
            for (int i = 0; i < table.Length; i++) table[i] = i + 1;
            using var embeddings = new Tensor<float>(table, new[] { 5, 3 });
            using var ids = new Tensor<float>(new[] { 0f, 3f, 4f, 1f }, new[] { 2, 2 });
            var weights = new float[12];
            for (int i = 0; i < weights.Length; i++) weights[i] = (i % 3) - 1;
            using var coefficients = new Tensor<float>(weights, new[] { 12, 1 });

            // Host reference: loss = sum_i sum_d table[ids[i], d] * w[i*3+d]; d loss / d table[ids[i], d] = w[i*3+d].
            int[] rows = { 0, 3, 4, 1 };
            float expectedLoss = 0;
            var expectedGrad = new float[15];
            for (int i = 0; i < 4; i++)
                for (int d = 0; d < 3; d++)
                {
                    expectedLoss += table[rows[i] * 3 + d] * weights[i * 3 + d];
                    expectedGrad[rows[i] * 3 + d] += weights[i * 3 + d];
                }

            using var scope = GraphMode.EnableTraining(new[] { embeddings });
            var gathered = cpu.TensorEmbeddingLookupFromFloatIndices(embeddings, ids);
            // A layer that reads its gathered rows on the host during the trace (to build a table, pick a branch)
            // realizes the gather there; that read must see the rows, and so must everything traced after it.
            Assert.Equal(table[3 * 3 + 2], gathered[0, 1, 2]);
            var loss = cpu.TensorMatMul(cpu.Reshape(gathered, new[] { 1, 12 }), coefficients);
            using var plan = scope.CompileTraining(new[] { embeddings }, loss);
            Assert.Equal(expectedLoss, plan.Step().ToArray()[0]);
            var grad = embeddings.Grad ?? throw new InvalidOperationException("The plan produced no embedding gradient.");
            Assert.Equal(expectedGrad, grad.ToArray());
        }
        finally
        {
            LazyTensorScope.DeferCpuTrainingOutputs = previous;
            AiDotNetEngine.Current = engine;
        }
    }
}
