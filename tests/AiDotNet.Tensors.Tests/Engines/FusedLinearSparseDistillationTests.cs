using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// <see cref="IEngine.FusedLinearSparseTopKTailDistillationLoss{T}"/> against its definition: the readout's logits on the
/// tape followed by <see cref="IEngine.TensorSparseTopKTailDistillationLoss{T}(Tensor{T}, Tensor{T}, Tensor{int}, Tensor{T}?, Tensor{int}?, double, double, Tensor{T}?)"/>.
/// Same loss and same gradients for the hidden states, the readout and the teacher probabilities, whatever the row
/// chunking, on the CPU (float and double). The GPU engine's cases are in
/// <see cref="DirectGpu.FusedLinearSparseDistillationGpuTests"/>, which share this collection and these helpers.
/// </summary>
[Collection("FusedLinearSparseDistillation")]
public sealed class FusedLinearSparseDistillationTests
{
    internal sealed class ChunkScope : IDisposable
    {
        private readonly long _previous = CpuEngine.FusedSparseDistillationChunkElements;
        public ChunkScope(long elements) => CpuEngine.FusedSparseDistillationChunkElements = elements;
        public void Dispose() => CpuEngine.FusedSparseDistillationChunkElements = _previous;
    }

    // Classes, not positional records: init-only setters need IsExternalInit, which the net471/net462 test builds must
    // not assume.
    public sealed class Case
    {
        public Case(int n, int d, int v, int k, bool bias, bool labels, double temperature, double alpha, int tailFreeRows,
            int seed)
        {
            N = n; D = d; V = v; K = k; Bias = bias; Labels = labels; Temperature = temperature; Alpha = alpha;
            TailFreeRows = tailFreeRows; Seed = seed;
        }

        public int N { get; }
        public int D { get; }
        public int V { get; }
        public int K { get; }
        public bool Bias { get; }
        public bool Labels { get; }
        public double Temperature { get; }
        public double Alpha { get; }
        public int TailFreeRows { get; }
        public int Seed { get; }

        // The theory's display name.
        public override string ToString() =>
            $"Case {{ N = {N}, D = {D}, V = {V}, K = {K}, Bias = {Bias}, Labels = {Labels}, Temperature = {Temperature}, " +
            $"Alpha = {Alpha}, TailFreeRows = {TailFreeRows}, Seed = {Seed} }}";
    }

    internal sealed class Inputs<T>
    {
        public Inputs(Tensor<T> hidden, Tensor<T> weight, Tensor<T>? bias, Tensor<T> probs, Tensor<int> ids,
            Tensor<int>? labels)
        {
            Hidden = hidden; Weight = weight; Bias = bias; Probs = probs; Ids = ids; Labels = labels;
        }

        public Tensor<T> Hidden { get; }
        public Tensor<T> Weight { get; }
        public Tensor<T>? Bias { get; }
        public Tensor<T> Probs { get; }
        public Tensor<int> Ids { get; }
        public Tensor<int>? Labels { get; }
    }

    internal static Inputs<T> Make<T>(Case c, Func<double, T> from)
    {
        var rng = new Random(c.Seed);
        Tensor<T> Rand(int[] shape, double scale)
        {
            int len = shape.Aggregate(1, (a, b) => a * b);
            var data = new T[len];
            for (int i = 0; i < len; i++) data[i] = from((rng.NextDouble() - 0.5) * 2.0 * scale);
            return new Tensor<T>(data, shape);
        }

        var probs = new T[c.N * c.K];
        var ids = new int[c.N * c.K];
        for (int r = 0; r < c.N; r++)
        {
            var chosen = Enumerable.Range(0, c.V).OrderBy(_ => rng.Next()).Take(c.K).ToArray();
            var raw = chosen.Select(_ => 0.1 + rng.NextDouble()).ToArray();
            // Interior top-K mass in [0.45, 0.9], or exactly 1 (no tail) for the first TailFreeRows rows.
            double mass = r < c.TailFreeRows ? 1.0 : 0.45 + 0.45 * rng.NextDouble();
            double sum = raw.Sum();
            for (int j = 0; j < c.K; j++)
            {
                ids[r * c.K + j] = chosen[j];
                probs[r * c.K + j] = from(raw[j] / sum * mass);
            }
        }

        int[]? labels = null;
        if (c.Labels)
        {
            labels = new int[c.N];
            for (int r = 0; r < c.N; r++) labels[r] = r % 7 == 3 ? -100 : rng.Next(c.V);
        }

        return new Inputs<T>(
            Rand(new[] { c.N, c.D }, 1.0),
            Rand(new[] { c.D, c.V }, 0.8),
            c.Bias ? Rand(new[] { c.V }, 0.5) : null,
            new Tensor<T>(probs, new[] { c.N, c.K }),
            new Tensor<int>(ids, new[] { c.N, c.K }),
            labels is null ? null : new Tensor<int>(labels, new[] { c.N }));
    }

    internal static List<Tensor<T>> Sources<T>(Inputs<T> x, bool readout)
    {
        var s = new List<Tensor<T>> { x.Hidden };
        if (readout)
        {
            s.Add(x.Weight);
            if (x.Bias is not null) s.Add(x.Bias);
        }
        s.Add(x.Probs);
        return s;
    }

    internal static (double Loss, Dictionary<Tensor<T>, Tensor<T>> Grads) Reference<T>(
        IEngine engine, Inputs<T> x, Case c, bool readout)
    {
        using var tape = new GradientTape<T>();
        var w = readout ? x.Weight : engine.StopGradient(x.Weight);
        var logits = engine.TensorMatMul(x.Hidden, w);
        if (x.Bias is not null)
            logits = engine.TensorAdd(logits, engine.TensorBroadcastTo(readout ? x.Bias : engine.StopGradient(x.Bias), new[] { c.N, c.V }));
        var loss = engine.TensorSparseTopKTailDistillationLoss(logits, x.Probs, x.Ids, null, x.Labels, c.Temperature, c.Alpha);
        var grads = tape.ComputeGradients(loss, Sources(x, readout));
        return (Convert.ToDouble(loss.ToArray()[0]), grads);
    }

    internal static (double Loss, Dictionary<Tensor<T>, Tensor<T>> Grads) Fused<T>(
        IEngine engine, Inputs<T> x, Case c, bool readout)
    {
        using var tape = new GradientTape<T>();
        var loss = engine.FusedLinearSparseTopKTailDistillationLoss(
            x.Hidden, x.Weight, x.Bias, x.Probs, x.Ids, x.Labels, c.Temperature, c.Alpha, computeReadoutGrads: readout);
        Assert.Equal(new[] { 1 }, loss.Shape.ToArray());
        // Every source is requested, frozen readout or not, so an op that ignores computeReadoutGrads shows up as
        // weight and bias gradients that AssertClose rejects.
        var grads = tape.ComputeGradients(loss, Sources(x, readout: true));
        return (Convert.ToDouble(loss.ToArray()[0]), grads);
    }

    internal static void AssertClose<T>(
        Inputs<T> x, (double Loss, Dictionary<Tensor<T>, Tensor<T>> Grads) want,
        (double Loss, Dictionary<Tensor<T>, Tensor<T>> Grads) got, bool readout, double rel)
    {
        Assert.True(Math.Abs(want.Loss - got.Loss) <= rel * Math.Max(1.0, Math.Abs(want.Loss)),
            $"loss: reference {want.Loss:R}, fused {got.Loss:R}");
        var named = new List<(string, Tensor<T>)> { ("hidden", x.Hidden), ("probs", x.Probs) };
        if (readout)
        {
            named.Add(("weight", x.Weight));
            if (x.Bias is not null) named.Add(("bias", x.Bias));
        }
        foreach (var (name, t) in named)
        {
            Assert.True(want.Grads.TryGetValue(t, out var gw), $"reference has no {name} gradient");
            Assert.True(got.Grads.TryGetValue(t, out var gf), $"fused has no {name} gradient");
            var a = gw.ToArray().Select(v => Convert.ToDouble(v)).ToArray();
            var b = gf.ToArray().Select(v => Convert.ToDouble(v)).ToArray();
            Assert.Equal(a.Length, b.Length);
            double maxAbs = a.Length == 0 ? 0 : a.Max(Math.Abs);
            double tol = rel * 1e-2 + rel * 10 * maxAbs;
            double worst = 0;
            for (int i = 0; i < a.Length; i++) worst = Math.Max(worst, Math.Abs(a[i] - b[i]));
            Assert.True(worst <= tol, $"{name} gradient differs by {worst:R} (tolerance {tol:R}, max |g| {maxAbs:R})");
        }

        if (!readout)
        {
            Assert.False(got.Grads.ContainsKey(x.Weight), "a frozen readout produced a weight gradient");
            if (x.Bias is not null) Assert.False(got.Grads.ContainsKey(x.Bias), "a frozen readout produced a bias gradient");
        }
    }

    public static IEnumerable<object[]> Cases()
    {
        // N, D, V, K, bias, labels, T, alpha, tail-free rows, seed; then the chunk budget in logit elements.
        yield return new object[] { new Case(37, 8, 50, 5, true, false, 1.0, 0.0, 0, 1), 1L << 25 };   // one chunk
        yield return new object[] { new Case(37, 8, 50, 5, true, false, 1.0, 0.0, 0, 2), 500L };      // 10-row chunks, ragged tail
        yield return new object[] { new Case(37, 8, 50, 5, true, false, 1.0, 0.0, 0, 3), 50L };       // one row per chunk
        yield return new object[] { new Case(37, 8, 50, 5, true, true, 2.0, 0.5, 0, 4), 500L };       // labels (some ignored), T = 2
        yield return new object[] { new Case(37, 8, 50, 5, false, true, 1.5, 0.3, 6, 5), 500L };      // no bias, tail-free rows
        yield return new object[] { new Case(70, 6, 40, 1, true, false, 1.0, 0.0, 0, 6), 1200L };     // K = 1, 30-row chunks
        yield return new object[] { new Case(20, 6, 12, 12, true, true, 1.0, 0.25, 20, 7), 60L };     // K = vocab (no tail)
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Cpu_float_matches_the_unfused_loss_and_gradients(Case c, long chunk)
    {
        var engine = new CpuEngine();
        foreach (bool readout in new[] { true, false })
        {
            var x = Make(c, v => (float)v);
            var want = Reference(engine, x, c, readout);
            using (new ChunkScope(chunk))
                AssertClose(x, want, Fused(engine, x, c, readout), readout, rel: 1e-4);
        }
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Cpu_double_matches_the_unfused_loss_and_gradients(Case c, long chunk)
    {
        var engine = new CpuEngine();
        foreach (bool readout in new[] { true, false })
        {
            var x = Make(c, v => v);
            var want = Reference(engine, x, c, readout);
            using (new ChunkScope(chunk))
                AssertClose(x, want, Fused(engine, x, c, readout), readout, rel: 1e-10);
        }
    }

    [Fact]
    public void Constant_teacher_targets_take_no_gradient_pass()
    {
        var engine = new CpuEngine();
        var c = new Case(37, 8, 50, 5, true, true, 2.0, 0.5, 0, 15);
        var x = Make(c, v => (float)v);
        var reference = Reference(engine, x, c, readout: true);
        using var _ = new ChunkScope(500L);
        int before = CpuEngine.FusedSparseDistillationProbsGradPasses;
        Dictionary<Tensor<float>, Tensor<float>> grads;
        using (var tape = new GradientTape<float>())
        {
            var loss = engine.FusedLinearSparseTopKTailDistillationLoss(
                x.Hidden, x.Weight, x.Bias, x.Probs, x.Ids, x.Labels, c.Temperature, c.Alpha);
            grads = tape.ComputeGradients(loss, new[] { x.Hidden, x.Weight, x.Bias ?? throw new InvalidOperationException() });
        }
        Assert.Equal(before, CpuEngine.FusedSparseDistillationProbsGradPasses);
        Assert.False(grads.ContainsKey(x.Probs));
        foreach (var t in new[] { x.Hidden, x.Weight })
        {
            var a = reference.Grads[t].ToArray();
            var b = grads[t].ToArray();
            double maxAbs = a.Max(v => Math.Abs((double)v));
            for (int i = 0; i < a.Length; i++)
                Assert.True(Math.Abs(a[i] - b[i]) <= 1e-6 + 1e-3 * maxAbs, $"element {i}: {a[i]} vs {b[i]}");
        }
    }

    [Fact]
    public void Value_without_a_tape_equals_the_recorded_value_and_the_unfused_value()
    {
        var engine = new CpuEngine();
        var c = new Case(37, 8, 50, 5, true, true, 2.0, 0.5, 3, 11);
        var x = Make(c, v => (float)v);
        using var _ = new ChunkScope(500L);
        float plain = engine.FusedLinearSparseTopKTailDistillationLoss(
            x.Hidden, x.Weight, x.Bias, x.Probs, x.Ids, x.Labels, c.Temperature, c.Alpha).ToArray()[0];
        float noGrad;
        using (new NoGradScope<float>())
            noGrad = engine.FusedLinearSparseTopKTailDistillationLoss(
                x.Hidden, x.Weight, x.Bias, x.Probs, x.Ids, x.Labels, c.Temperature, c.Alpha).ToArray()[0];
        var taped = Fused(engine, x, c, readout: true).Loss;
        var reference = Reference(engine, x, c, readout: true).Loss;
        Assert.Equal(plain, noGrad);
        Assert.Equal(plain, (float)taped);
        Assert.True(Math.Abs(plain - reference) <= 1e-4 * Math.Max(1.0, Math.Abs(reference)), $"{plain} vs {reference}");
    }

    [Fact]
    public void A_second_backward_over_a_persistent_tape_gives_the_same_gradients()
    {
        var engine = new CpuEngine();
        var c = new Case(37, 8, 50, 5, true, true, 1.0, 0.4, 0, 12);
        var x = Make(c, v => (double)v);
        using var _ = new ChunkScope(500L);
        using var tape = new GradientTape<double>(new GradientTapeOptions { Persistent = true });
        var loss = engine.FusedLinearSparseTopKTailDistillationLoss(
            x.Hidden, x.Weight, x.Bias, x.Probs, x.Ids, x.Labels, c.Temperature, c.Alpha);
        var sources = Sources(x, readout: true);
        var first = tape.ComputeGradients(loss, sources);
        var second = tape.ComputeGradients(loss, sources);
        foreach (var s in sources)
            Assert.Equal(first[s].ToArray(), second[s].ToArray());
    }

    [Fact]
    public void Component_accumulator_matches_the_unfused_loss()
    {
        var engine = new CpuEngine();
        var c = new Case(37, 8, 50, 5, true, true, 2.0, 0.5, 2, 13);
        var x = Make(c, v => (double)v);
        var want = new Tensor<double>(new[] { DistillationLossComponents.Count });
        var got = new Tensor<double>(new[] { DistillationLossComponents.Count });
        var logits = engine.TensorAdd(engine.TensorMatMul(x.Hidden, x.Weight), engine.TensorBroadcastTo(x.Bias ?? throw new InvalidOperationException(), new[] { c.N, c.V }));
        engine.TensorSparseTopKTailDistillationLoss(logits, x.Probs, x.Ids, null, x.Labels, c.Temperature, c.Alpha, want);
        using (new ChunkScope(500L))
            engine.FusedLinearSparseTopKTailDistillationLoss(
                x.Hidden, x.Weight, x.Bias, x.Probs, x.Ids, x.Labels, c.Temperature, c.Alpha, componentAccumulator: got);
        var a = want.ToArray();
        var b = got.ToArray();
        for (int i = 0; i < a.Length; i++)
            Assert.True(Math.Abs(a[i] - b[i]) <= 1e-9 * Math.Max(1.0, Math.Abs(a[i])), $"component {i}: {a[i]:R} vs {b[i]:R}");
    }

    [Fact]
    public void Ids_edited_in_their_array_after_the_forward_do_not_reach_the_teacher_gradient()
    {
        var engine = new CpuEngine();
        var c = new Case(12, 6, 20, 3, true, false, 1.0, 0.0, 0, 21);
        var x = Make(c, v => (double)v);
        using var _ = new ChunkScope(100L);   // 5-row chunks
        var want = Fused(engine, x, c, readout: true).Grads[x.Probs].ToArray();

        // The same ids over an array the test keeps: an edit to it changes neither tensor version.
        int[] idArr = x.Ids.ToArray();
        var ids = new Tensor<int>(idArr, new[] { c.N, c.K });
        int unused = Enumerable.Range(0, c.V).First(v => !idArr.Take(c.K).Contains(v));
        double[] got;
        using (var tape = new GradientTape<double>())
        {
            var loss = engine.FusedLinearSparseTopKTailDistillationLoss(
                x.Hidden, x.Weight, x.Bias, x.Probs, ids, x.Labels, c.Temperature, c.Alpha);
            idArr[0] = unused;
            Assert.Equal(unused, ids.ToArray()[0]);
            got = tape.ComputeGradients(loss, Sources(x, readout: true))[x.Probs].ToArray();
        }
        Assert.Equal(want, got);
    }

    [Fact]
    public void A_later_chunk_that_fails_leaves_the_accumulator_untouched()
    {
        var engine = new CpuEngine();
        var c = new Case(20, 6, 50, 4, true, true, 1.0, 0.5, 0, 22);
        var x = Make(c, v => (float)v);
        using var _ = new ChunkScope(500L);   // 10-row chunks
        var dup = x.Ids.ToArray();
        dup[15 * c.K + 1] = dup[15 * c.K];    // a duplicate id in the second chunk
        var acc = new Tensor<float>(new[] { DistillationLossComponents.Count });
        Assert.ThrowsAny<ArgumentException>(() => engine.FusedLinearSparseTopKTailDistillationLoss(
            x.Hidden, x.Weight, x.Bias, x.Probs, new Tensor<int>(dup, new[] { c.N, c.K }), x.Labels, c.Temperature, c.Alpha,
            componentAccumulator: acc));
        Assert.All(acc.ToArray(), v => Assert.Equal(0f, v));

        // A retry with the ids fixed counts each row once, as the unfused loss does.
        engine.FusedLinearSparseTopKTailDistillationLoss(
            x.Hidden, x.Weight, x.Bias, x.Probs, x.Ids, x.Labels, c.Temperature, c.Alpha, componentAccumulator: acc);
        var want = new Tensor<float>(new[] { DistillationLossComponents.Count });
        var logits = engine.TensorAdd(engine.TensorMatMul(x.Hidden, x.Weight),
            engine.TensorBroadcastTo(x.Bias ?? throw new InvalidOperationException(), new[] { c.N, c.V }));
        engine.TensorSparseTopKTailDistillationLoss(logits, x.Probs, x.Ids, null, x.Labels, c.Temperature, c.Alpha, want);
        var a = want.ToArray();
        var b = acc.ToArray();
        Assert.Equal(a[DistillationLossComponents.Rows], b[DistillationLossComponents.Rows]);
        Assert.Equal(a[DistillationLossComponents.LabeledRows], b[DistillationLossComponents.LabeledRows]);
        for (int i = 0; i < a.Length; i++)
            Assert.True(Math.Abs(a[i] - b[i]) <= 1e-4 * Math.Max(1.0, Math.Abs(a[i])), $"component {i}: {a[i]:R} vs {b[i]:R}");
    }

    [Fact]
    public void Invalid_inputs_are_refused()
    {
        var engine = new CpuEngine();
        var c = new Case(6, 4, 10, 3, true, false, 1.0, 0.0, 0, 14);
        var x = Make(c, v => (float)v);
        Assert.Throws<ArgumentException>(() => engine.FusedLinearSparseTopKTailDistillationLoss(
            x.Hidden, x.Weight, new Tensor<float>(new[] { 9 }), x.Probs, x.Ids));
        Assert.Throws<ArgumentException>(() => engine.FusedLinearSparseTopKTailDistillationLoss(
            x.Hidden, x.Weight, x.Bias, new Tensor<float>(new[] { 6, 11 }), new Tensor<int>(new[] { 6, 11 })));
        Assert.Throws<ArgumentException>(() => engine.FusedLinearSparseTopKTailDistillationLoss(
            x.Hidden, x.Weight, x.Bias, x.Probs, new Tensor<int>(new[] { 6, 2 })));
        Assert.Throws<ArgumentOutOfRangeException>(() => engine.FusedLinearSparseTopKTailDistillationLoss(
            x.Hidden, x.Weight, x.Bias, x.Probs, x.Ids, temperature: 0.0));
        var dup = x.Ids.ToArray();
        dup[1] = dup[0];
        Assert.ThrowsAny<ArgumentException>(() => engine.FusedLinearSparseTopKTailDistillationLoss(
            x.Hidden, x.Weight, x.Bias, x.Probs, new Tensor<int>(dup, new[] { 6, 3 })));
    }

    [Fact]
    public void An_accumulator_sharing_storage_with_an_input_is_refused_and_writes_nothing()
    {
        var engine = new CpuEngine();
        // vocab equal to the accumulator length, so the bias has the accumulator's shape.
        var c = new Case(6, 4, DistillationLossComponents.Count, 2, true, false, 1.0, 0.0, 0, 16);
        var x = Make(c, v => (double)v);
        var bias = x.Bias ?? throw new InvalidOperationException();
        var before = bias.ToArray();
        Assert.Throws<ArgumentException>(() => engine.FusedLinearSparseTopKTailDistillationLoss(
            x.Hidden, x.Weight, bias, x.Probs, x.Ids, componentAccumulator: bias));
        Assert.Equal(before, bias.ToArray());

        // A view of the teacher probabilities (flattened) is refused too.
        var probsRow = engine.Reshape(x.Probs, new[] { c.N * c.K });
        Assert.Throws<ArgumentException>(() => engine.FusedLinearSparseTopKTailDistillationLoss(
            x.Hidden, x.Weight, bias, x.Probs, x.Ids,
            componentAccumulator: engine.TensorNarrow(probsRow, 0, 0, DistillationLossComponents.Count)));
    }

    [Fact]
    public void The_callers_teacher_probabilities_keep_their_version()
    {
        // The op copies the probabilities for its private walk. A copy-on-write clone would join the caller's tensor to
        // an alias family, and the next read leasing its array would advance its version: any later backward through an
        // op that recorded it then reported an in-place mutation.
        var engine = new CpuEngine();
        var c = new Case(6, 4, 10, 3, true, true, 1.0, 0.3, 0, 17);
        var x = Make(c, v => (double)v);
        int version = x.Probs.Version;
        using var tape = new GradientTape<double>();
        var loss = engine.FusedLinearSparseTopKTailDistillationLoss(
            x.Hidden, x.Weight, x.Bias, x.Probs, x.Ids, x.Labels, c.Temperature, c.Alpha);
        tape.ComputeGradients(engine.ReduceSum(engine.TensorMultiply(loss, loss), null), Sources(x, readout: true), createGraph: true);
        engine.ReduceSum(x.Probs, new[] { 0 }, keepDims: false);
        Assert.Equal(version, x.Probs.Version);
    }

    [Fact]
    public void A_create_graph_backward_keeps_the_hidden_gradient_differentiable()
    {
        // The review's case: hidden = [[0]], weight = [[1, 0]], teacher probability 0.7 on class 0, T = 1. The hidden
        // gradient is p0 - 0.7 (p0 = softmax(h, 0)[0]) = -0.2, and its derivative in hidden is p0 (1 - p0) = 0.25.
        var engine = new CpuEngine();
        var hidden = new Tensor<double>(new[] { 0.0 }, new[] { 1, 1 });
        var weight = new Tensor<double>(new[] { 1.0, 0.0 }, new[] { 1, 2 });
        var probs = new Tensor<double>(new[] { 0.7 }, new[] { 1, 1 });
        var ids = new Tensor<int>(new[] { 0 }, new[] { 1, 1 });
        using var tape = new GradientTape<double>();
        var loss = engine.FusedLinearSparseTopKTailDistillationLoss(hidden, weight, null, probs, ids);
        var dHidden = tape.ComputeGradients(loss, new[] { hidden }, createGraph: true)[hidden];
        Assert.Equal(-0.2, dHidden.ToArray()[0], 12);
        var second = tape.ComputeGradients(engine.ReduceSum(dHidden, null), new[] { hidden });
        Assert.True(second.TryGetValue(hidden, out var d2), "the hidden gradient has no dependence on hidden");
        Assert.Equal(0.25, d2.ToArray()[0], 12);
    }
}
