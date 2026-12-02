using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Autodiff;

/// <summary>
/// Whether a backward function is told an input needs a gradient must not depend on how many entries the tape holds. A
/// recorded op on a tensor that reaches no requested source (a reshape of a constant target, for instance) has a
/// <c>GradFn</c>; on a tape under 100 entries the reachability walk was skipped and that alone made its gradient
/// "required", so a loss computed a gradient (and its temporaries) for a constant that a longer tape correctly skipped.
/// </summary>
public sealed class GradientRequiredTapeSizeTests
{
    private static bool AskedForConstantTargetGradient(int padding)
    {
        var engine = new CpuEngine();
        var x = new Tensor<float>(new float[] { 0.5f, -1f, 2f, 0.25f, 1f, -0.5f }, new[] { 2, 3 });
        var target = new Tensor<float>(new float[] { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f }, new[] { 6 });
        bool? asked = null;
        using var tape = new GradientTape<float>();
        // Unrelated recorded ops on the source, to vary only the tape's length.
        var h = x;
        for (int i = 0; i < padding; i++) h = engine.TensorMultiplyScalar(h, 1f);
        // A recorded reshape of the constant target: it has a GradFn but no path to the source.
        var targetView = engine.Reshape(target, new[] { 2, 3 });
        var output = new Tensor<float>(new[] { 0f }, new[] { 1 });
        DifferentiableOps.RecordIfActive("Probe", output, new[] { h, targetView },
            (gradOutput, inputs, _, _, _, grads) =>
            {
                asked = DifferentiableOps.IsGradientRequired(inputs[1]);
                if (DifferentiableOps.IsGradientRequired(inputs[0]))
                    grads[inputs[0]] = new Tensor<float>((int[])inputs[0]._shape.Clone());
            });
        var result = tape.ComputeGradients(output, new[] { x });
        Assert.True(result.ContainsKey(x));
        Assert.NotNull(asked);
        return asked == true;
    }

    [Theory]
    [InlineData(1)]     // a 3-entry tape
    [InlineData(121)]   // a 123-entry tape
    public void A_recorded_view_of_a_constant_is_not_required_whatever_the_tape_size(int padding)
        => Assert.False(AskedForConstantTargetGradient(padding),
            "the backward was told a reshape of a constant (no path to the source) needs a gradient");

    [Fact]
    public void Small_and_large_tapes_give_the_same_answer()
        => Assert.Equal(AskedForConstantTargetGradient(121), AskedForConstantTargetGradient(1));
}
