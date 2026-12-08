using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Autodiff;

/// <summary>
/// <see cref="LayerStatisticsCapture{T}"/> records, for a watched weight, sampled rows of the layer input, of the
/// pre-activation and of dLoss/dPre-activation, on every linear op of the family. Each sampled row is checked
/// against the analytic values for loss = sum(act(X·W + b) ⊙ R): pre-activation X·W + b, gradient R ⊙ act'(Z).
/// </summary>
public class LayerStatisticsCaptureTests
{
    private const int Rows = 64, In = 8, Out = 5, Sample = 16;

    public enum Path { MatMul, FusedNone, FusedReLU, FusedSigmoid }

    [Theory]
    [InlineData(Path.MatMul)]
    [InlineData(Path.FusedNone)]
    [InlineData(Path.FusedReLU)]
    [InlineData(Path.FusedSigmoid)]
    public void SampledRows_MatchInputPreActivationAndGradient(Path path)
    {
        var engine = new CpuEngine();
        var x = Rnd(new[] { Rows, In }, 1);
        var w = Rnd(new[] { In, Out }, 2);
        var b = Rnd(new[] { Out }, 3);
        var r = Rnd(new[] { Rows, Out }, 4);
        bool hasBias = path != Path.MatMul;
        using var cap = new LayerStatisticsCapture<float>(Sample, seed: 7);
        cap.Watch(w);
        cap.BeginStep();
        using (var tape = new GradientTape<float>())
        {
            Tensor<float> y = path switch
            {
                Path.MatMul => engine.TensorMatMul(x, w),
                Path.FusedNone => engine.FusedLinear(x, w, b, FusedActivationType.None),
                Path.FusedReLU => engine.FusedLinear(x, w, b, FusedActivationType.ReLU),
                _ => engine.FusedLinear(x, w, b, FusedActivationType.Sigmoid),
            };
            var loss = engine.ReduceSum(engine.TensorMultiply(y, r), null);
            tape.ComputeGradients(loss, new[] { w });
        }

        var st = cap.Statistics[w];
        Assert.Equal(Rows, st.TotalRows);
        Assert.Equal(Sample, st.SampledRows);
        Assert.Equal(Rows / (double)Sample, st.RowScale, 12);
        Assert.Equal(0, st.Step);
        var xs = Arr(st.InputRows);
        var zs = Arr(st.PreActivationRows);
        var gs = Arr(st.PreActivationGradientRows);
        var xa = x.ToArray(); var wa = w.ToArray(); var ba = b.ToArray(); var ra = r.ToArray();
        var seen = new bool[Rows];
        for (int s = 0; s < Sample; s++)
        {
            int i = FindRow(xa, xs, s);
            Assert.True(i >= 0, $"sampled row {s} is not a row of the input");
            Assert.False(seen[i], "rows must be sampled without replacement");
            seen[i] = true;
            for (int o = 0; o < Out; o++)
            {
                double z = hasBias ? ba[o] : 0.0;
                for (int k = 0; k < In; k++) z += xa[i * In + k] * wa[k * Out + o];
                double d = path switch
                {
                    Path.FusedReLU => z > 0 ? 1.0 : 0.0,
                    Path.FusedSigmoid => Sig(z) * (1 - Sig(z)),
                    _ => 1.0,
                };
                Assert.Equal(z, zs[s * Out + o], 4);
                Assert.Equal(ra[i * Out + o] * d, gs[s * Out + o], 4);
            }
        }
    }

    [Fact]
    public void OutputGram_IsFullBatchGtG_OnlyWhenRequested()
    {
        var engine = new CpuEngine();
        var x = Rnd(new[] { Rows, In }, 11);
        var w = Rnd(new[] { In, Out }, 12);
        var r = Rnd(new[] { Rows, Out }, 13);
        using var cap = new LayerStatisticsCapture<float>(Sample);
        cap.Watch(w);
        for (int step = 0; step < 2; step++)
        {
            cap.BeginStep();
            if (step == 1) cap.RequestOutputGram(w);
            using (var tape = new GradientTape<float>())
            {
                var loss = engine.ReduceSum(engine.TensorMultiply(engine.TensorMatMul(x, w), r), null);
                tape.ComputeGradients(loss, new[] { w });
            }
            var gram = cap.Statistics[w].OutputGradientGram;
            if (step == 0)
            {
                Assert.Null(gram);
                continue;
            }
            var ga = Arr(gram); var ra = r.ToArray();  // dL/dZ = R exactly
            for (int p = 0; p < Out; p++)
                for (int q = 0; q < Out; q++)
                {
                    double e = 0;
                    for (int i = 0; i < Rows; i++) e += ra[i * Out + p] * ra[i * Out + q];
                    Assert.Equal(e, ga[p * Out + q], 3);
                }
            cap.EndStep();
        }
    }

    [Fact]
    public void Unwatched_And_Disposed_RecordNothing()
    {
        var engine = new CpuEngine();
        var x = Rnd(new[] { Rows, In }, 21);
        var w = Rnd(new[] { In, Out }, 22);
        var other = Rnd(new[] { In, Out }, 23);
        var cap = new LayerStatisticsCapture<float>(Sample);
        cap.Watch(other);
        cap.BeginStep();
        using (var tape = new GradientTape<float>())
            tape.ComputeGradients(engine.ReduceSum(engine.TensorMatMul(x, w), null), new[] { w });
        Assert.False(cap.Statistics.ContainsKey(w));
        Assert.Null(cap.Statistics[other].InputRows);
        cap.Dispose();
        using var cap2 = new LayerStatisticsCapture<float>(Sample);
        cap2.Watch(other); // a disposed capture releases its weights
        Assert.Throws<InvalidOperationException>(() => new LayerStatisticsCapture<float>(Sample).Watch(other));
    }

    private static double Sig(double z) => 1.0 / (1.0 + Math.Exp(-z));

    private static float[] Arr(Tensor<float>? t)
    {
        Assert.NotNull(t);
        return t is null ? Array.Empty<float>() : t.ToArray();
    }

    private static int FindRow(float[] x, float[] xs, int s)
    {
        for (int i = 0; i < Rows; i++)
        {
            bool eq = true;
            for (int k = 0; k < In && eq; k++) eq = x[i * In + k] == xs[s * In + k];
            if (eq) return i;
        }
        return -1;
    }

    private static Tensor<float> Rnd(int[] shape, int seed)
    {
        var rng = new Random(seed);
        var t = new Tensor<float>(shape);
        var span = t.AsWritableSpan();
        for (int i = 0; i < span.Length; i++) span[i] = (float)(rng.NextDouble() * 2 - 1);
        t.MarkModified();
        return t;
    }
}
