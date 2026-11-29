using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Autodiff;

/// <summary>
/// Issue #1855: a create-graph backward must skip the gradients of inputs no requested source reaches (a frozen
/// weight, a constant), as a plain backward does, including inside composite backwards
/// (<c>BackwardFunctions.TryCompositeBackward</c>) whose local walk differentiates freshly recorded intermediates.
/// The ops a create-graph backward records are tape entries, so the pruning is counted directly: requesting only the
/// input must record strictly fewer backward ops than requesting the input and every parameter. The pruned gradients
/// of every order must still equal the unpruned (all-sources) composition, including when a later order asks for a
/// parameter an earlier order left out (a gradient penalty's parameter gradient).
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class CreateGraphGradientPruningTests : IDisposable
{
    private readonly IEngine _previous;
    private readonly CpuEngine _e = new();

    public CreateGraphGradientPruningTests()
    {
        _previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = _e;
    }

    public void Dispose() => AiDotNetEngine.Current = _previous;

    public enum Model
    {
        /// <summary>A matmul and a tanh: plain (non-composite) create-graph backwards.</summary>
        MatMulTanh,
        /// <summary>FusedLinear: create-graph backward through TryCompositeBackward.</summary>
        FusedLinearComposite,
        /// <summary>FusedLinear (tanh) then PReLU: two stacked composites.</summary>
        FusedLinearPReluComposite,
    }

    private static Tensor<double> T(int[] shape, int seed, double scale = 1)
    {
        var r = new Random(seed);
        var t = new Tensor<double>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = (r.NextDouble() - 0.4) * scale;
        return t;
    }

    private sealed class Inputs
    {
        public Tensor<double> X = T(new[] { 3, 4 }, 1);
        public Tensor<double> W = T(new[] { 4, 5 }, 2, 0.7);
        public Tensor<double> B = T(new[] { 5 }, 3, 0.3);
        public Tensor<double> Slope = T(new[] { 5 }, 4, 0.5);
        public Tensor<double> U = T(new[] { 3, 5 }, 5);
        public Tensor<double> V = T(new[] { 3, 4 }, 6);
        public Tensor<double> Vw = T(new[] { 4, 5 }, 7);
        public Tensor<double>[] All => new[] { X, W, B, Slope };
    }

    private Tensor<double> Forward(Model model, Inputs p, int padOps)
    {
        // padOps recorded ops on the input push the tape past the size at which the full reachability set is built
        // (small tapes use the walk-free leaf filter instead); both filters must prune under create-graph.
        var x = p.X;
        for (int i = 0; i < padOps; i++) x = _e.TensorMultiplyScalar(x, 1.0);
        Tensor<double> y = model switch
        {
            Model.MatMulTanh => _e.Tanh(_e.TensorMatMul(x, p.W)),
            Model.FusedLinearComposite => _e.FusedLinear(x, p.W, p.B, FusedActivationType.Tanh),
            Model.FusedLinearPReluComposite => _e.TensorPReLU(_e.FusedLinear(x, p.W, p.B, FusedActivationType.Tanh), p.Slope),
            _ => throw new ArgumentOutOfRangeException(nameof(model)),
        };
        return _e.ReduceSum(_e.TensorMultiply(_e.TensorMultiply(y, y), p.U), null);
    }

    private Tensor<double> Dot(Tensor<double> a, Tensor<double> b) => _e.ReduceSum(_e.TensorMultiply(a, b), null);

    private static Tensor<double> Get(Dictionary<Tensor<double>, Tensor<double>> g, Tensor<double> t, string what)
    {
        Assert.True(g.TryGetValue(t, out var gt) && gt is not null, $"no gradient for {what}");
        return gt!;
    }

    private int CreateGraphBackwardEntries(Model model, int padOps, bool onlyInput)
    {
        var p = new Inputs();
        using var tape = new GradientTape<double>();
        var loss = Forward(model, p, padOps);
        int before = tape.EntryCount;
        var g = tape.ComputeGradients(loss, onlyInput ? new[] { p.X } : p.All, createGraph: true);
        Get(g, p.X, "x");
        return tape.EntryCount - before;
    }

    [Theory]
    [InlineData(Model.MatMulTanh, 0)]
    [InlineData(Model.MatMulTanh, 120)]
    [InlineData(Model.FusedLinearComposite, 0)]
    [InlineData(Model.FusedLinearComposite, 120)]
    [InlineData(Model.FusedLinearPReluComposite, 0)]
    [InlineData(Model.FusedLinearPReluComposite, 120)]
    public void CreateGraph_SkipsGradientsOfUnrequestedInputs(Model model, int padOps)
    {
        int full = CreateGraphBackwardEntries(model, padOps, onlyInput: false);
        int pruned = CreateGraphBackwardEntries(model, padOps, onlyInput: true);
        Assert.True(pruned < full,
            $"create-graph backward recorded {pruned} ops for the input alone vs {full} for every input: the frozen "
            + "parameters' gradients were still computed");
    }

    [Theory]
    [InlineData(Model.MatMulTanh, 0)]
    [InlineData(Model.MatMulTanh, 120)]
    [InlineData(Model.FusedLinearComposite, 0)]
    [InlineData(Model.FusedLinearComposite, 120)]
    [InlineData(Model.FusedLinearPReluComposite, 0)]
    [InlineData(Model.FusedLinearPReluComposite, 120)]
    public void PrunedHigherOrderGradients_MatchAllSourcesComposition(Model model, int padOps)
    {
        // Orders 1-3 over x with only x requested, against the same composition requesting every input. Then the
        // gradient-penalty shape: order 1 asks for x alone, order 2 asks for W, reached only through the ops order 1
        // recorded (W was left out of order 1's sources).
        var (h1, k1, third1, pen1) = Orders(model, padOps, onlyInput: true);
        var (h2, k2, third2, pen2) = Orders(model, padOps, onlyInput: false);
        AssertClose(h2, h1, "order 2 value");
        AssertClose(k2, k1, "order 3 value");
        AssertClose(third2, third1, "order 3 gradient");
        AssertClose(pen2, pen1, "penalty gradient in W");
    }

    private (Tensor<double> h, Tensor<double> k, Tensor<double> third, Tensor<double> penalty) Orders(
        Model model, int padOps, bool onlyInput)
    {
        var p = new Inputs();
        Tensor<double>[] Src(params Tensor<double>[] requested) => onlyInput ? requested : p.All;
        Tensor<double> h, k, third, penalty;
        using (var tape = new GradientTape<double>())
        {
            var loss = Forward(model, p, padOps);
            var gx = Get(tape.ComputeGradients(loss, Src(p.X), createGraph: true), p.X, "order 1 x");
            h = Dot(gx, p.V);
            var hx = Get(tape.ComputeGradients(h, Src(p.X), createGraph: true), p.X, "order 2 x");
            k = Dot(hx, p.V);
            third = Get(tape.ComputeGradients(k, Src(p.X), createGraph: true), p.X, "order 3 x").Clone();
        }
        using (var tape = new GradientTape<double>())
        {
            var loss = Forward(model, p, padOps);
            var gx = Get(tape.ComputeGradients(loss, Src(p.X), createGraph: true), p.X, "penalty order 1 x");
            var pen = Dot(gx, gx);
            penalty = Get(tape.ComputeGradients(pen, Src(p.W), createGraph: true), p.W, "penalty order 2 W").Clone();
        }
        return (h, k, third, penalty);
    }

    private static void AssertClose(Tensor<double> expected, Tensor<double> actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-12 + 1e-10 * Math.Abs(expected[i]),
                $"{what}[{i}]: pruned {actual[i]:G17} vs all-sources {expected[i]:G17}");
    }
}
