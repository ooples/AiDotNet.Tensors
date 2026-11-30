using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Autodiff;

/// <summary>
/// Issue #1855: a create-graph backward must skip the gradients of inputs no requested source reaches (a frozen
/// weight, a constant), as a plain backward does — including inside composite backwards
/// (<c>BackwardFunctions.TryCompositeBackward</c>/<c>TryCompositeBackwardFor</c>, whose local walks differentiate freshly
/// recorded intermediates) and the multilinear create-graph paths (convolutions, Kronecker, attention), which record a
/// gradient node per input. The ops a create-graph backward records are tape entries, so the pruning is counted
/// directly: requesting only the input must record strictly fewer backward ops than requesting the input and every
/// parameter. The pruned gradients of orders 2 and 3, and a gradient-penalty parameter gradient reached only through
/// the ops order 1 recorded, are checked against finite differences of the plain first-order backward and against the
/// all-sources composition.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class CreateGraphGradientPruningTests : IDisposable
{
    private readonly IEngine _previous;
    private static readonly CpuEngine E = new();

    public CreateGraphGradientPruningTests()
    {
        _previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = E;
    }

    public void Dispose() => AiDotNetEngine.Current = _previous;

    private static Tensor<double> T(int[] shape, int seed, double scale = 1)
    {
        var r = new Random(seed);
        var t = new Tensor<double>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = (r.NextDouble() - 0.4) * scale;
        return t;
    }

    private sealed class Model
    {
        public Model(int[] x, Func<Tensor<double>[]> parameters, Func<Tensor<double>, Tensor<double>[], Tensor<double>> f)
        {
            XShape = x;
            Parameters = parameters;
            F = f;
        }

        public int[] XShape { get; }
        public Func<Tensor<double>[]> Parameters { get; }
        public Func<Tensor<double>, Tensor<double>[], Tensor<double>> F { get; }
    }

    private static readonly Dictionary<string, Model> Models = new()
    {
        ["MatMulTanh"] = new(new[] { 3, 4 }, () => new[] { T(new[] { 4, 5 }, 2, 0.7) },
            (x, p) => E.Tanh(E.TensorMatMul(x, p[0]))),
        ["FusedLinearTanh"] = new(new[] { 3, 4 }, () => new[] { T(new[] { 4, 5 }, 2, 0.7), T(new[] { 5 }, 3, 0.3) },
            (x, p) => E.FusedLinear(x, p[0], p[1], FusedActivationType.Tanh)),
        ["FusedLinearPRelu"] = new(new[] { 3, 4 },
            () => new[] { T(new[] { 4, 5 }, 2, 0.7), T(new[] { 5 }, 3, 0.3), T(new[] { 5 }, 4, 0.5) },
            (x, p) => E.TensorPReLU(E.FusedLinear(x, p[0], p[1], FusedActivationType.Tanh), p[2])),
        ["Conv1D"] = new(new[] { 1, 2, 7 }, () => new[] { T(new[] { 3, 2, 3 }, 2, 0.4) },
            (x, p) => E.Tanh(E.Conv1D(x, p[0], 1, 1, 1))),
        ["ConvTranspose2D"] = new(new[] { 1, 2, 4, 4 }, () => new[] { T(new[] { 2, 3, 3, 3 }, 2, 0.4) },
            (x, p) => E.Tanh(E.ConvTranspose2D(x, p[0], new[] { 1, 1 }, new[] { 0, 0 }, new[] { 0, 0 }))),
        ["Kron"] = new(new[] { 2, 2 }, () => new[] { T(new[] { 2, 3 }, 2, 0.7) },
            (x, p) => E.Tanh(E.TensorKron(x, p[0]))),
        ["Sdpa"] = new(new[] { 1, 1, 3, 4 }, () => new[] { T(new[] { 1, 1, 3, 4 }, 2, 0.7), T(new[] { 1, 1, 3, 4 }, 3, 0.7) },
            (x, p) => E.ScaledDotProductAttention(x, p[0], p[1], null, null, out _)),
        // The gated delta scan's create-graph backward records one op chain per gradient; the input is the values
        // (the state adjoint is swept, the other chains are not) or the queries (no state adjoint at all).
        ["GatedDeltaNetValues"] = new(new[] { 1, 3, 4 },
            () => new[] { T(new[] { 1, 3, 4 }, 2, 0.7), T(new[] { 1, 3, 4 }, 3, 0.7), T(new[] { 1, 3, 2 }, 4), T(new[] { 1, 3, 2 }, 5) },
            (x, p) => E.Tanh(E.GatedDeltaNetScanForward(p[0], p[1], x, E.Sigmoid(p[2]), E.Sigmoid(p[3]), 2, GatedDeltaRule.Standard))),
        ["GatedDeltaNetQueries"] = new(new[] { 1, 3, 4 },
            () => new[] { T(new[] { 1, 3, 4 }, 2, 0.7), T(new[] { 1, 3, 4 }, 3, 0.7), T(new[] { 1, 3, 2 }, 4), T(new[] { 1, 3, 2 }, 5) },
            (x, p) => E.Tanh(E.GatedDeltaNetScanForward(x, p[0], p[1], E.Sigmoid(p[2]), E.Sigmoid(p[3]), 2, GatedDeltaRule.ScaledKeys))),
    };

    public static IEnumerable<object[]> Cases()
    {
        foreach (var name in Models.Keys)
        {
            yield return new object[] { name, 0 };
            yield return new object[] { name, 120 };
        }
    }

    private static Tensor<double> Loss(Model m, Tensor<double> x, Tensor<double>[] ps, int padOps)
    {
        // padOps recorded ops on the input push the tape past the size at which a plain backward builds the full
        // reachability set (smaller tapes use the walk-free leaf filter); both sizes must prune under create-graph.
        for (int i = 0; i < padOps; i++) x = E.TensorMultiplyScalar(x, 1.0);
        var y = m.F(x, ps);
        return E.ReduceSum(E.TensorMultiply(E.TensorMultiply(y, y), T(y._shape, 99)), null);
    }

    private static Tensor<double> Dot(Tensor<double> a, Tensor<double> b) => E.ReduceSum(E.TensorMultiply(a, b), null);

    private static Tensor<double> Get(Dictionary<Tensor<double>, Tensor<double>> g, Tensor<double> t, string what)
    {
        Assert.True(g.TryGetValue(t, out var gt) && gt is not null, $"no gradient for {what}");
        return gt!;
    }

    /// <summary>The entries one create-graph backward records, requesting the input alone or every input.</summary>
    internal static int RecordedBackwardEntries(string model, int padOps, bool onlyInput)
    {
        var m = Models[model];
        var x = T(m.XShape, 1);
        var ps = m.Parameters();
        using var tape = new GradientTape<double>();
        var loss = Loss(m, x, ps, padOps);
        int before = tape.EntryCount;
        var g = tape.ComputeGradients(loss, onlyInput ? new[] { x } : new[] { x }.Concat(ps).ToArray(), createGraph: true);
        Get(g, x, "x");
        return tape.EntryCount - before;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void CreateGraph_SkipsGradientsOfUnrequestedInputs(string model, int padOps)
    {
        int full = RecordedBackwardEntries(model, padOps, onlyInput: false);
        int pruned = RecordedBackwardEntries(model, padOps, onlyInput: true);
        Assert.True(pruned < full,
            $"create-graph backward recorded {pruned} ops for the input alone vs {full} for every input: the frozen "
            + "parameters' gradients were still computed");
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void PrunedHigherOrderGradients_MatchFiniteDifferencesAndAllSources(string model, int padOps)
    {
        var m = Models[model];
        var pruned = Orders(m, padOps, onlyInput: true);
        var all = Orders(m, padOps, onlyInput: false);
        for (int k = 0; k < pruned.Length; k++)
            AssertClose(all[k], pruned[k], 1e-12, 1e-10, $"{model} result {k} pruned vs all sources");

        // Independent references: finite differences of the plain (non-create-graph) first-order gradient.
        var x0 = T(m.XShape, 1);
        var v = T(m.XShape, 6);
        Tensor<double> Shifted(double eps)
        {
            var x = x0.Clone();
            for (int i = 0; i < x.Length; i++) x[i] += eps * v[i];
            return FirstOrder(m, x, m.Parameters(), padOps);
        }

        // Order 2: ∇⟨∇L, v⟩ = H v ≈ (∇L(x + εv) - ∇L(x - εv)) / 2ε.
        const double e2 = 1e-5;
        var gp = Shifted(e2);
        var gm = Shifted(-e2);
        var hv = new Tensor<double>(m.XShape);
        for (int i = 0; i < hv.Length; i++) hv[i] = (gp[i] - gm[i]) / (2 * e2);
        AssertClose(hv, pruned[0], 1e-6, 1e-5, $"{model} order 2 vs finite differences");

        // Order 3: ∇⟨∇⟨∇L, v⟩, v⟩ = D³L[v, v, ·] ≈ (∇L(x + εv) - 2∇L(x) + ∇L(x - εv)) / ε².
        const double e3 = 1e-3;
        var g3p = Shifted(e3);
        var g30 = Shifted(0);
        var g3m = Shifted(-e3);
        var d3 = new Tensor<double>(m.XShape);
        for (int i = 0; i < d3.Length; i++) d3[i] = (g3p[i] - 2 * g30[i] + g3m[i]) / (e3 * e3);
        AssertClose(d3, pruned[1], 1e-4, 1e-4, $"{model} order 3 vs finite differences");

        // Gradient penalty: ∂‖∇ₓL‖²/∂W, W left out of order 1's sources.
        var w0 = m.Parameters()[0];
        var penalty = new Tensor<double>(w0._shape);
        for (int i = 0; i < w0.Length; i++)
        {
            double P(double eps)
            {
                var ps = m.Parameters();
                ps[0][i] += eps;
                var g = FirstOrder(m, T(m.XShape, 1), ps, padOps);
                double s = 0;
                for (int k = 0; k < g.Length; k++) s += g[k] * g[k];
                return s;
            }
            penalty[i] = (P(e2) - P(-e2)) / (2 * e2);
        }
        AssertClose(penalty, pruned[2], 1e-6, 1e-5, $"{model} penalty gradient vs finite differences");
    }

    private static Tensor<double> FirstOrder(Model m, Tensor<double> x, Tensor<double>[] ps, int padOps)
    {
        using var tape = new GradientTape<double>();
        var loss = Loss(m, x, ps, padOps);
        return Get(tape.ComputeGradients(loss, new[] { x }), x, "first order x").Clone();
    }

    private static Tensor<double>[] Orders(Model m, int padOps, bool onlyInput)
    {
        var x = T(m.XShape, 1);
        var ps = m.Parameters();
        var v = T(m.XShape, 6);
        Tensor<double>[] Src(Tensor<double> requested) => onlyInput ? new[] { requested } : new[] { x }.Concat(ps).ToArray();
        Tensor<double> hx, third, penalty;
        using (var tape = new GradientTape<double>())
        {
            var loss = Loss(m, x, ps, padOps);
            var gx = Get(tape.ComputeGradients(loss, Src(x), createGraph: true), x, "order 1 x");
            hx = Get(tape.ComputeGradients(Dot(gx, v), Src(x), createGraph: true), x, "order 2 x");
            third = Get(tape.ComputeGradients(Dot(hx, v), Src(x), createGraph: true), x, "order 3 x").Clone();
            hx = hx.Clone();
        }
        using (var tape = new GradientTape<double>())
        {
            var loss = Loss(m, x, ps, padOps);
            var gx = Get(tape.ComputeGradients(loss, Src(x), createGraph: true), x, "penalty order 1 x");
            penalty = Get(tape.ComputeGradients(Dot(gx, gx), Src(ps[0]), createGraph: true), ps[0], "penalty W").Clone();
        }
        return new[] { hx, third, penalty };
    }

    private static void AssertClose(Tensor<double> expected, Tensor<double> actual, double abs, double rel, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= abs + rel * Math.Abs(expected[i]),
                $"{what}[{i}]: expected {expected[i]:G17}, got {actual[i]:G17}");
    }
}
