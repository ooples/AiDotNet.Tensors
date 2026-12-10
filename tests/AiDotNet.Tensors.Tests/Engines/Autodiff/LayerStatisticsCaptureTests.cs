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
// Several tests swap the process-wide AiDotNetEngine.Current.
[Collection("EngineCurrentGlobalState")]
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
        using var cap = new LayerStatisticsCapture<float>(Sample, 12345);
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
        var cap = new LayerStatisticsCapture<float>(Sample, 12345);
        cap.Watch(other);
        cap.BeginStep();
        using (var tape = new GradientTape<float>())
            tape.ComputeGradients(engine.ReduceSum(engine.TensorMatMul(x, w), null), new[] { w });
        Assert.False(cap.Statistics.ContainsKey(w));
        Assert.Null(cap.Statistics[other].InputRows);
        cap.Dispose();
        using var cap2 = new LayerStatisticsCapture<float>(Sample, 12345);
        cap2.Watch(other); // a disposed capture releases its weights
        using var third = new LayerStatisticsCapture<float>(Sample, 12345);
        Assert.Throws<InvalidOperationException>(() => third.Watch(other));
        // TryWatch reports the same conflict without throwing, and is idempotent for the owner.
        Assert.False(third.TryWatch(other));
        Assert.False(third.Statistics.ContainsKey(other));
        Assert.True(cap2.TryWatch(other));
        Assert.True(third.TryWatch(w));
        Assert.True(third.Statistics.ContainsKey(w));
    }

    [Theory]
    [InlineData(FusedActivationType.Sigmoid)]
    [InlineData(FusedActivationType.ReLU)]
    [InlineData(FusedActivationType.GELU)]
    public void TwoLayerBlock_PairsFeeder_AndRecordsActivationDerivative(FusedActivationType act)
    {
        var engine = new CpuEngine();
        var x = Rnd(new[] { Rows, In }, 31);
        var w1 = Rnd(new[] { In, Out }, 32);
        var b1 = Rnd(new[] { Out }, 33);
        var w2 = Rnd(new[] { Out, 3 }, 34);
        var r = Rnd(new[] { Rows, 3 }, 35);
        using var cap = new LayerStatisticsCapture<float>(Sample, seed: 3);
        cap.Watch(w1);
        cap.Watch(w2);
        cap.BeginStep();
        using (var tape = new GradientTape<float>())
        {
            var h = engine.FusedLinear(x, w1, b1, act);
            var y = engine.TensorMatMul(h, w2);
            tape.ComputeGradients(engine.ReduceSum(engine.TensorMultiply(y, r), null), new[] { w1, w2 });
        }
        var s1 = cap.Statistics[w1];
        var s2 = cap.Statistics[w2];
        Assert.Same(w1, s2.Feeder);
        Assert.Null(s1.Feeder);
        Assert.Equal(act, s1.Activation);
        var zs = Arr(s1.PreActivationRows);
        var ds = Arr(s1.ActivationDerivativeRows);
        for (int i = 0; i < zs.Length; i++)
        {
            double z = zs[i];
            double e = act switch
            {
                FusedActivationType.Sigmoid => Sig(z) * (1 - Sig(z)),
                FusedActivationType.ReLU => z > 0 ? 1.0 : 0.0,
                _ => (GeluAt(z + 1e-3) - GeluAt(z - 1e-3)) / 2e-3,
            };
            Assert.Equal(e, ds[i], 2);
        }
        // shared sample index: the upper layer's input rows are the activated lower-layer rows
        var xs2 = Arr(s2.InputRows);
        var hs = engine.FusedLinear(s1.InputRows ?? x, w1, b1, act).ToArray();
        for (int i = 0; i < xs2.Length; i++) Assert.Equal(hs[i], xs2[i], 4);
        cap.EndStep();
    }

    [Fact]
    public void SeparateActivationOp_PairsThroughTheActivation()
    {
        var engine = new CpuEngine();
        var x = Rnd(new[] { Rows, In }, 41);
        var w1 = Rnd(new[] { In, Out }, 42);
        var w2 = Rnd(new[] { Out, 3 }, 43);
        var r = Rnd(new[] { Rows, 3 }, 44);
        using var cap = new LayerStatisticsCapture<float>(Sample, 5);
        cap.Watch(w1);
        cap.Watch(w2);
        cap.BeginStep();
        using (var tape = new GradientTape<float>())
        {
            var z = engine.FusedLinear(x, w1, null, FusedActivationType.None);
            var h = engine.Tanh(z);
            var y = engine.TensorMatMul(h, w2);
            tape.ComputeGradients(engine.ReduceSum(engine.TensorMultiply(y, r), null), new[] { w1, w2 });
        }
        var s1 = cap.Statistics[w1];
        Assert.Same(w1, cap.Statistics[w2].Feeder);
        Assert.Equal(FusedActivationType.Tanh, s1.Activation);
        var zs = Arr(s1.PreActivationRows);
        var ds = Arr(s1.ActivationDerivativeRows);
        for (int i = 0; i < zs.Length; i++)
        {
            double t = Math.Tanh(zs[i]);
            Assert.Equal(1 - t * t, ds[i], 4);
        }
        cap.EndStep();
    }


    [Fact]
    public void CompiledTrainingPlan_FusedReluLayer_RecordsTheEagerStatistics()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var x = Rnd(new[] { Rows, In }, 71);
            var w1 = Rnd(new[] { In, Out }, 72);
            var b1 = Rnd(new[] { Out }, 73);
            var w2 = Rnd(new[] { Out, 3 }, 74);
            var r = Rnd(new[] { Rows, 3 }, 75);
            Tensor<float> Loss(IEngine e)
                => e.ReduceSum(e.TensorMultiply(e.TensorMatMul(e.FusedLinear(x, w1, b1, FusedActivationType.ReLU), w2), r), null);

            float[][] Record(LayerStatisticsCapture<float> c) => new[]
            {
                Arr(c.Statistics[w1].InputRows), Arr(c.Statistics[w1].PreActivationRows),
                Arr(c.Statistics[w1].PreActivationGradientRows), Arr(c.Statistics[w2].InputRows),
                Arr(c.Statistics[w2].PreActivationGradientRows),
            };
            float[][] expected;
            using (var eager = new LayerStatisticsCapture<float>(Sample, 9))
            {
                eager.Watch(w1);
                eager.Watch(w2);
                eager.BeginStep();
                using (var tape = new GradientTape<float>())
                    tape.ComputeGradients(Loss(new CpuEngine()), new[] { w1, w2 });
                expected = Record(eager);
                eager.EndStep();
            }

            using var cap = new LayerStatisticsCapture<float>(Sample, 9);
            cap.Watch(w1);
            cap.Watch(w2);
            AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlan<float> plan;
            using (var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.Enable())
            {
                Loss(AiDotNetEngine.Current);
                plan = scope.CompileTraining(new[] { w1, b1, w2 });
            }
            try
            {
                cap.BeginStep();
                plan.Step();
                Assert.Same(w1, cap.Statistics[w2].Feeder);
                Assert.Equal(FusedActivationType.ReLU, cap.Statistics[w1].Activation);
                var actual = Record(cap);
                for (int k = 0; k < expected.Length; k++) AssertClose(expected[k], actual[k]);
                cap.EndStep();
            }
            finally
            {
                plan.Dispose();
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    private static void AssertClose(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-5f * (1 + Math.Abs(expected[i])), $"[{i}]: {expected[i]} vs {actual[i]}");
    }
    [Fact]
    public void CompiledTrainingPlan_Step_RecordsTheEagerStatistics()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var x = Rnd(new[] { Rows, In }, 51);
            var w1 = Rnd(new[] { In, Out }, 52);
            var w2 = Rnd(new[] { Out, 3 }, 53);
            var r = Rnd(new[] { Rows, 3 }, 54);
            Tensor<float> Loss(IEngine e)
            {
                var h = e.Tanh(e.FusedLinear(x, w1, null, FusedActivationType.None));
                return e.ReduceSum(e.TensorMultiply(e.TensorMatMul(h, w2), r), null);
            }

            // The rows an eager tape step records with the same sampling seed.
            var expected = new float[4][];
            using (var eager = new LayerStatisticsCapture<float>(Sample, 5))
            {
                eager.Watch(w1);
                eager.Watch(w2);
                eager.BeginStep();
                using (var tape = new GradientTape<float>())
                    tape.ComputeGradients(Loss(new CpuEngine()), new[] { w1, w2 });
                expected[0] = Arr(eager.Statistics[w1].InputRows);
                expected[1] = Arr(eager.Statistics[w1].PreActivationGradientRows);
                expected[2] = Arr(eager.Statistics[w2].InputRows);
                expected[3] = Arr(eager.Statistics[w2].PreActivationGradientRows);
                eager.EndStep();
            }

            // Watched before compiling, as a training loop attaches its capture.
            using var cap = new LayerStatisticsCapture<float>(Sample, 5);
            cap.Watch(w1);
            cap.Watch(w2);
            AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlan<float> plan;
            using (var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.Enable())
            {
                Loss(AiDotNetEngine.Current);
                plan = scope.CompileTraining(new[] { w1, w2 });
            }
            try
            {
                for (int step = 0; step < 2; step++)
                {
                    cap.BeginStep();
                    plan.Step();
                    Assert.Same(w1, cap.Statistics[w2].Feeder);
                    Assert.Equal(FusedActivationType.Tanh, cap.Statistics[w1].Activation);
                    if (step == 0)
                    {
                        // The plan's specialized backwards accumulate in another order than the eager ones: equal to
                        // rounding, not bit for bit.
                        AssertClose(expected[0], Arr(cap.Statistics[w1].InputRows));
                        AssertClose(expected[1], Arr(cap.Statistics[w1].PreActivationGradientRows));
                        AssertClose(expected[2], Arr(cap.Statistics[w2].InputRows));
                        AssertClose(expected[3], Arr(cap.Statistics[w2].PreActivationGradientRows));
                    }
                    cap.EndStep();
                }
            }
            finally
            {
                plan.Dispose();
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void ZeroWidthWatchedWeight_IsSkippedRatherThanDividingByZero()
    {
        var engine = new CpuEngine();
        var x = new Tensor<float>(new[] { Rows, 0 });
        var w = new Tensor<float>(new[] { 0, Out });
        var r = Rnd(new[] { Rows, Out }, 81);
        using var cap = new LayerStatisticsCapture<float>(Sample, 3);
        cap.Watch(w);
        cap.BeginStep();
        using (var tape = new GradientTape<float>())
            tape.ComputeGradients(engine.ReduceSum(engine.TensorMultiply(engine.TensorMatMul(x, w), r), null), new[] { w });
        Assert.NotEqual(cap.StepIndex, cap.Statistics[w].Step);
        cap.EndStep();
    }

    [Fact]
    public void FeederOutput_ReadByTwoUpperLayers_IsTheFeederOfBoth()
    {
        var engine = new CpuEngine();
        var x = Rnd(new[] { Rows, In }, 82);
        var w1 = Rnd(new[] { In, Out }, 83);
        var w2 = Rnd(new[] { Out, 3 }, 84);
        var w3 = Rnd(new[] { Out, 2 }, 85);
        var r2 = Rnd(new[] { Rows, 3 }, 86);
        var r3 = Rnd(new[] { Rows, 2 }, 87);
        using var cap = new LayerStatisticsCapture<float>(Sample, 4);
        cap.Watch(w1);
        cap.Watch(w2);
        cap.Watch(w3);
        cap.BeginStep();
        using (var tape = new GradientTape<float>())
        {
            var z = engine.TensorMatMul(x, w1);
            var loss = engine.TensorAdd(
                engine.ReduceSum(engine.TensorMultiply(engine.TensorMatMul(z, w2), r2), null),
                engine.ReduceSum(engine.TensorMultiply(engine.TensorMatMul(z, w3), r3), null));
            tape.ComputeGradients(loss, new[] { w1, w2, w3 });
        }
        Assert.Same(w1, cap.Statistics[w2].Feeder);
        Assert.Same(w1, cap.Statistics[w3].Feeder);
        cap.EndStep();
    }

    [Fact]
    public void TransposedView_IsNotPairedWithItsProducer()
    {
        var engine = new CpuEngine();
        // Square output: the transposed view has the producer's width, its storage, offset and length, only other strides.
        var x = Rnd(new[] { Out, In }, 88);
        var w1 = Rnd(new[] { In, Out }, 89);
        var w2 = Rnd(new[] { Out, 3 }, 90);
        var w3 = Rnd(new[] { Out, 2 }, 105);
        var r2 = Rnd(new[] { Out, 3 }, 91);
        var r3 = Rnd(new[] { Out, 2 }, 106);
        using var cap = new LayerStatisticsCapture<float>(Sample, 6);
        cap.Watch(w1);
        cap.Watch(w2);
        cap.Watch(w3);
        cap.BeginStep();
        using (var tape = new GradientTape<float>())
        {
            var z = engine.TensorMatMul(x, w1);
            var view = z.Transpose();
            Assert.False(view.IsContiguous);
            // Directly, and through an activation whose output is contiguous again.
            var y2 = engine.TensorMatMul(view, w2);
            var y3 = engine.TensorMatMul(engine.Tanh(view), w3);
            var loss = engine.TensorAdd(engine.ReduceSum(engine.TensorMultiply(y2, r2), null),
                engine.ReduceSum(engine.TensorMultiply(y3, r3), null));
            tape.ComputeGradients(loss, new[] { w1, w2, w3 });
        }
        Assert.Equal(cap.StepIndex, cap.Statistics[w1].Step);
        Assert.Null(cap.Statistics[w2].Feeder);
        Assert.Null(cap.Statistics[w3].Feeder);
        cap.EndStep();
    }

    [Theory]
    // Sigmoid saves its pre-activation for the backward; ReLU does not, so the capture recomputes X·W + b itself and
    // has to broadcast the [1, 1, out] bias over the rows.
    [InlineData(FusedActivationType.Sigmoid)]
    [InlineData(FusedActivationType.ReLU)]
    public void FeatureOnlyRank3Bias_RecomputesThePreActivation(FusedActivationType activation)
    {
        var engine = new CpuEngine();
        var x = Rnd(new[] { 2, 32, In }, 107);
        var w = Rnd(new[] { In, Out }, 108);
        var b = Rnd(new[] { 1, 1, Out }, 109);
        var r = Rnd(new[] { 2, 32, Out }, 110);
        using var cap = new LayerStatisticsCapture<float>(Sample, 9);
        cap.Watch(w);
        cap.BeginStep();
        cap.RequestOutputGram(w);
        using (var tape = new GradientTape<float>())
        {
            var y = engine.FusedLinear(x, w, b, activation);
            tape.ComputeGradients(engine.ReduceSum(engine.TensorMultiply(y, r), null), new[] { w });
        }
        var st = cap.Statistics[w];
        Assert.Equal(cap.StepIndex, st.Step);
        const int rows = 64;
        // Host reference in double: Z = X·W + b over all 64 rows, dL/dZ = R ⊙ act'(Z).
        var xa = x.ToArray(); var wa = w.ToArray(); var ba = b.ToArray(); var ra = r.ToArray();
        var z = new double[rows * Out];
        var gz = new double[rows * Out];
        for (int i = 0; i < rows; i++)
            for (int o = 0; o < Out; o++)
            {
                double v = ba[o];
                for (int k = 0; k < In; k++) v += xa[i * In + k] * wa[k * Out + o];
                z[i * Out + o] = v;
                double sg = Sig(v);
                double slope = activation == FusedActivationType.ReLU ? (v > 0 ? 1 : 0) : sg * (1 - sg);
                gz[i * Out + o] = ra[i * Out + o] * slope;
            }
        var xs = Arr(st.InputRows);
        var zs = Arr(st.PreActivationRows);
        for (int s2 = 0; s2 < Sample; s2++)
        {
            int row = -1;
            for (int i = 0; i < rows && row < 0; i++)
            {
                bool eq = true;
                for (int k = 0; k < In && eq; k++) eq = xa[i * In + k] == xs[s2 * In + k];
                if (eq) row = i;
            }
            Assert.True(row >= 0, $"sampled row {s2} is not an input row");
            for (int o = 0; o < Out; o++) Assert.Equal(z[row * Out + o], zs[s2 * Out + o], 4);
        }
        var gram = Arr(st.OutputGradientGram);
        for (int p = 0; p < Out; p++)
            for (int q = 0; q < Out; q++)
            {
                double e = 0;
                for (int i = 0; i < rows; i++) e += gz[i * Out + p] * gz[i * Out + q];
                Assert.Equal(e, gram[p * Out + q], 4);
            }
        cap.EndStep();
    }

    [Fact]
    public void ActivationBranchesOfOneOutput_BothReportTheFeeder()
    {
        var engine = new CpuEngine();
        var x = Rnd(new[] { Rows, In }, 111);
        var w1 = Rnd(new[] { In, Out }, 112);
        var w2 = Rnd(new[] { Out, 3 }, 113);
        var w3 = Rnd(new[] { Out, 2 }, 114);
        var r2 = Rnd(new[] { Rows, 3 }, 115);
        var r3 = Rnd(new[] { Rows, 2 }, 116);
        using var cap = new LayerStatisticsCapture<float>(Sample, 10);
        cap.Watch(w1);
        cap.Watch(w2);
        cap.Watch(w3);
        cap.BeginStep();
        using (var tape = new GradientTape<float>())
        {
            var z = engine.FusedLinear(x, w1, null, FusedActivationType.None);
            var loss = engine.TensorAdd(
                engine.ReduceSum(engine.TensorMultiply(engine.TensorMatMul(engine.Tanh(z), w2), r2), null),
                engine.ReduceSum(engine.TensorMultiply(engine.TensorMatMul(engine.ReLU(z), w3), r3), null));
            tape.ComputeGradients(loss, new[] { w1, w2, w3 });
        }
        Assert.Same(w1, cap.Statistics[w2].Feeder);
        Assert.Same(w1, cap.Statistics[w3].Feeder);
        // The branches disagree on the activation, so none is attributed to the layer.
        Assert.Equal(FusedActivationType.None, cap.Statistics[w1].Activation);
        cap.EndStep();
    }

    [Fact]
    public void DisposedCapture_RejectsANewWatchWithoutReservingTheWeight()
    {
        var w = Rnd(new[] { In, Out }, 117);
        var disposed = new LayerStatisticsCapture<float>(Sample, 1);
        disposed.Dispose();
        Assert.Throws<ObjectDisposedException>(() => disposed.TryWatch(w));
        using var live = new LayerStatisticsCapture<float>(Sample, 2);
        Assert.True(live.TryWatch(w));
    }

    [Fact]
    public void BiasedLayer_RecomputesItsPreActivation_UnderAStrictShapePolicy()
    {
        var engine = new CpuEngine();
        var x = Rnd(new[] { Rows, In }, 92);
        var w = Rnd(new[] { In, Out }, 93);
        var b = Rnd(new[] { Out }, 94);
        var r = Rnd(new[] { Rows, Out }, 95);
        using var cap = new LayerStatisticsCapture<float>(Sample, 7);
        cap.Watch(w);
        cap.BeginStep();
        Tensor<float> z;
        using (ShapePolicy.Strict())
        using (var tape = new GradientTape<float>())
        {
            z = engine.TensorAdd(engine.TensorMatMul(x, w), engine.TensorBroadcastTo(b, new[] { Rows, Out }));
            var y = engine.FusedLinear(x, w, b, FusedActivationType.Sigmoid);
            tape.ComputeGradients(engine.ReduceSum(engine.TensorMultiply(y, r), null), new[] { w });
        }
        var st = cap.Statistics[w];
        Assert.Equal(cap.StepIndex, st.Step);
        // Each sampled pre-activation row is the matching row of X·W + b.
        var xs = Arr(st.InputRows);
        var zs = Arr(st.PreActivationRows);
        var xa = x.ToArray();
        var za = z.ToArray();
        for (int s = 0; s < Sample; s++)
        {
            int row = FindRow(xa, xs, s);
            Assert.True(row >= 0);
            for (int o = 0; o < Out; o++) Assert.Equal(za[row * Out + o], zs[s * Out + o], 4);
        }
        cap.EndStep();
    }

    [Fact]
    public void CompiledTrainingPlan_FusedReluLayer_OutputGramIsOfThePreActivationGradient()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var x = Rnd(new[] { Rows, In }, 96);
            var w1 = Rnd(new[] { In, Out }, 97);
            var b1 = Rnd(new[] { Out }, 98);
            var w2 = Rnd(new[] { Out, 3 }, 99);
            var r = Rnd(new[] { Rows, 3 }, 100);
            Tensor<float> Loss(IEngine e)
                => e.ReduceSum(e.TensorMultiply(e.TensorMatMul(e.FusedLinear(x, w1, b1, FusedActivationType.ReLU), w2), r), null);

            float[] expected;
            using (var eager = new LayerStatisticsCapture<float>(Sample, 9))
            {
                eager.Watch(w1);
                eager.BeginStep();
                eager.RequestOutputGram(w1);
                using (var tape = new GradientTape<float>())
                    tape.ComputeGradients(Loss(new CpuEngine()), new[] { w1, w2 });
                expected = Arr(eager.Statistics[w1].OutputGradientGram);
                eager.EndStep();
            }

            using var cap = new LayerStatisticsCapture<float>(Sample, 9);
            cap.Watch(w1);
            AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlan<float> plan;
            using (var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.Enable())
            {
                Loss(AiDotNetEngine.Current);
                plan = scope.CompileTraining(new[] { w1, b1, w2 });
            }
            try
            {
                cap.BeginStep();
                cap.RequestOutputGram(w1);
                plan.Step();
                AssertClose(expected, Arr(cap.Statistics[w1].OutputGradientGram));
                cap.EndStep();
            }
            finally
            {
                plan.Dispose();
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void CompiledTrainingPlan_WeightWatchedAfterAnAnalyticLowering_IsRejected()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var x = Rnd(new[] { Rows, In }, 101);
            var w = Rnd(new[] { In, Out }, 102);
            AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlan<float> plan;
            // MatMul -> ReduceSum-all loss: compiled with nothing watched, the MatMul's backward is analytic and skips
            // the statistics hook.
            using (var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.Enable())
            {
                AiDotNetEngine.Current.ReduceSum(AiDotNetEngine.Current.TensorMatMul(x, w), null);
                plan = scope.CompileTraining(new[] { w });
            }
            try
            {
                plan.Step();
                using var cap = new LayerStatisticsCapture<float>(Sample, 2);
                cap.Watch(w);
                cap.BeginStep();
                var ex = Assert.Throws<InvalidOperationException>(() => plan.Step());
                Assert.Contains("after the plan was compiled", ex.Message);
                cap.EndStep();
            }
            finally
            {
                plan.Dispose();
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void CompiledTrainingPlan_WithGradientPooling_CompilesAWatchedLossMatMul()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            using var options = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Push(
                new AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions { EnableBackwardGradientPooling = true });
            var x = Rnd(new[] { Rows, In }, 103);
            var w = Rnd(new[] { In, Out }, 104);
            using var cap = new LayerStatisticsCapture<float>(Sample, 8);
            cap.Watch(w);
            AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlan<float> plan;
            // MatMul -> ReduceSum-all loss: the pooled-gradient pass must also keep the watched MatMul generic, or its
            // decisions differ from the real pass's and compilation fails.
            using (var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.Enable())
            {
                AiDotNetEngine.Current.ReduceSum(AiDotNetEngine.Current.TensorMatMul(x, w), null);
                plan = scope.CompileTraining(new[] { w });
            }
            try
            {
                cap.BeginStep();
                plan.Step();
                Assert.Equal(cap.StepIndex, cap.Statistics[w].Step);
                cap.EndStep();
            }
            finally
            {
                plan.Dispose();
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    private static double GeluAt(double z) => 0.5 * z * (1 + Tanh(Math.Sqrt(2 / Math.PI) * (z + 0.044715 * z * z * z)));
    private static double Tanh(double v) => Math.Tanh(v);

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
