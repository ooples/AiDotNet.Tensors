using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.KnowledgeDistillation;

/// <summary>
/// The decomposed sparse top-K + tail distillation loss (the composition a GPU backward differentiates when the teacher
/// probabilities need a gradient, and the graph-mode path): its tail term must not build dense [rows, vocab] temporaries
/// beyond the log-softmax it already needs, and must keep the values of the fused CPU kernel.
/// </summary>
public sealed class SparseDistillationDecomposedTailTests
{
    private static (Tensor<T> Logits, Tensor<T> Probs, Tensor<int> Ids) Make<T>(
        int rows, int cols, int k, int seed, double peak, Func<double, T> from)
    {
        var rng = new Random(seed);
        var logits = new T[rows * cols];
        var probs = new T[rows * k];
        var ids = new int[rows * k];
        for (int r = 0; r < rows; r++)
        {
            var chosen = Enumerable.Range(0, cols).OrderBy(_ => rng.Next()).Take(k).ToArray();
            for (int c = 0; c < cols; c++) logits[r * cols + c] = from(rng.NextDouble() * 2 - 1);
            // A student that puts most of its mass on the teacher's top-K: the tail shrinks as `peak` grows.
            foreach (int c in chosen) logits[r * cols + c] = from(peak + rng.NextDouble());
            double mass = 0.4 + 0.5 * rng.NextDouble();
            var w = Enumerable.Range(0, k).Select(_ => rng.NextDouble() + 0.05).ToArray();
            double sum = w.Sum();
            for (int j = 0; j < k; j++)
            {
                ids[r * k + j] = chosen[j];
                probs[r * k + j] = from(mass * w[j] / sum);
            }
        }

        return (new Tensor<T>(logits, new[] { rows, cols }), new Tensor<T>(probs, new[] { rows, k }),
            new Tensor<int>(ids, new[] { rows, k }));
    }

    private static (double Loss, double[] DLogits, double[] DProbs) Run<T>(
        bool decomposed, Tensor<T> logits, Tensor<T> probs, Tensor<int> ids, double temperature)
    {
        var engine = new CpuEngine();
        using var tape = new GradientTape<T>();
        var loss = decomposed
            ? CpuEngine.SparseTopKTailDistillationLossDecomposed(engine, logits, probs, ids, null, null, temperature, 0.0)
            : engine.TensorSparseTopKTailDistillationLoss(logits, probs, ids, null, null, temperature, 0.0);
        var grads = tape.ComputeGradients(loss, new[] { logits, probs });
        return (Convert.ToDouble(loss.ToArray()[0]),
            grads[logits].ToArray().Select(v => Convert.ToDouble(v)).ToArray(),
            grads[probs].ToArray().Select(v => Convert.ToDouble(v)).ToArray());
    }

    private static void AssertClose(double[] want, double[] got, double rel, string what)
    {
        Assert.Equal(want.Length, got.Length);
        double scale = Math.Max(1e-30, want.Max(Math.Abs));
        double worst = 0;
        for (int i = 0; i < want.Length; i++) worst = Math.Max(worst, Math.Abs(want[i] - got[i]));
        Assert.True(worst <= rel * scale, $"{what}: max difference {worst:R} against max |value| {scale:R}");
    }

    [Theory]
    [InlineData(0.0, 1.0)]   // a broad student: a large tail
    [InlineData(4.0, 2.0)]   // T = 2
    [InlineData(9.0, 1.0)]   // most mass on the top-K: a tail around 1e-3
    [InlineData(14.0, 1.0)]  // a tail around 1e-5
    public void Double_matches_the_fused_kernel(double peak, double temperature)
    {
        var (z, q, ids) = Make(24, 300, 6, 7, peak, v => v);
        var want = Run(false, z, q, ids, temperature);
        var got = Run(true, z, q, ids, temperature);
        Assert.True(Math.Abs(want.Loss - got.Loss) <= 1e-9 * Math.Max(1, Math.Abs(want.Loss)), $"loss {want.Loss:R} vs {got.Loss:R}");
        AssertClose(want.DLogits, got.DLogits, 1e-8, "logit gradient");
        AssertClose(want.DProbs, got.DProbs, 1e-8, "teacher-probability gradient");
    }

    [Theory]
    [InlineData(0.0, 1.0)]
    [InlineData(4.0, 2.0)]
    [InlineData(9.0, 1.0)]
    public void Float_matches_the_fused_kernel(double peak, double temperature)
    {
        var (z, q, ids) = Make(24, 300, 6, 8, peak, v => (float)v);
        var want = Run(false, z, q, ids, temperature);
        var got = Run(true, z, q, ids, temperature);
        Assert.True(Math.Abs(want.Loss - got.Loss) <= 1e-4 * Math.Max(1, Math.Abs(want.Loss)), $"loss {want.Loss:R} vs {got.Loss:R}");
        AssertClose(want.DLogits, got.DLogits, 1e-3, "logit gradient");
        AssertClose(want.DProbs, got.DProbs, 1e-3, "teacher-probability gradient");
    }

    // The top-K hold all but about 1e-7 .. 1e-9 of the student's mass: 1 - sum(top) cancels in float, so only a sum over
    // the unselected classes keeps the tail. Float against a float64 reference on the same (float) inputs.
    [Theory]
    [InlineData(18.0)]
    [InlineData(22.0)]
    [InlineData(24.0)]
    public void Float_keeps_the_tail_exact_when_the_top_k_hold_nearly_all_the_mass(double peak)
    {
        var (zf, qf, ids) = Make(24, 300, 6, 10, peak, v => (float)v);
        var zd = new Tensor<double>(zf.ToArray().Select(v => (double)v).ToArray(), zf.Shape.ToArray());
        var qd = new Tensor<double>(qf.ToArray().Select(v => (double)v).ToArray(), qf.Shape.ToArray());
        var engine = new CpuEngine();

        // The op itself: the tail of each row's log-softmax, in float against float64.
        var lsmF = engine.TensorLogSoftmax(zf, 1);
        var lsmD = engine.TensorLogSoftmax(zd, 1);
        var tailF = engine.TailLogSumExp(lsmF, ids).ToArray();
        var tailD = engine.TailLogSumExp(lsmD, ids).ToArray();
        for (int r = 0; r < tailF.Length; r++)
        {
            Assert.True(tailD[r] < Math.Log(1e-6), $"row {r}: the case needs a tail below 1e-6, got exp({tailD[r]:R})");
            // The tail mass to 1e-4 relative, i.e. its log to 1e-4 absolute.
            Assert.True(Math.Abs(tailF[r] - tailD[r]) <= 1e-4, $"row {r}: log tail {tailF[r]:R} in float, {tailD[r]:R} in float64");
        }

        // And the loss and gradients through the decomposed loss.
        var want = Run(true, zd, qd, ids, 1.0);
        var got = Run(true, zf, qf, ids, 1.0);
        Assert.True(Math.Abs(want.Loss - got.Loss) <= 1e-4 * Math.Max(1, Math.Abs(want.Loss)), $"loss {want.Loss:R} vs {got.Loss:R}");
        AssertClose(want.DLogits, got.DLogits, 1e-3, "logit gradient");
        AssertClose(want.DProbs, got.DProbs, 1e-3, "teacher-probability gradient");
    }

    /// <summary>The gradient's weights are the row's own max and shifted sum, not exp(x - tail) with a tail rounded to its
    /// max: past class 0, [0, -1e8, -1e8] has tail -1e8 + log 2, which is -1e8 in float (and the same at -1e16 in
    /// double), yet each unselected class carries half the mass.</summary>
    [Fact]
    public void TailLogSumExp_gradient_splits_the_mass_when_the_tail_rounds_to_its_max()
    {
        var engine = new CpuEngine();
        var ids = new Tensor<int>(new[] { 0 }, new[] { 1, 1 });

        var xf = new Tensor<float>(new[] { 0f, -1e8f, -1e8f }, new[] { 1, 3 });
        using (var tape = new GradientTape<float>())
        {
            var tail = engine.TailLogSumExp(xf, ids);
            Assert.Equal(-1e8f, tail.ToArray()[0]);
            var grad = tape.ComputeGradients(engine.ReduceSum(tail, new[] { 0, 1 }, keepDims: false), new[] { xf })[xf];
            Assert.Equal(new[] { 0f, 0.5f, 0.5f }, grad.ToArray());
        }

        var xd = new Tensor<double>(new[] { 0.0, -1e16, -1e16 }, new[] { 1, 3 });
        using (var tape = new GradientTape<double>())
        {
            var tail = engine.TailLogSumExp(xd, ids);
            var grad = tape.ComputeGradients(engine.ReduceSum(tail, new[] { 0, 1 }, keepDims: false), new[] { xd })[xd];
            Assert.Equal(new[] { 0.0, 0.5, 0.5 }, grad.ToArray());
        }
    }

    [Fact]
    public void TailLogSumExp_gradient_matches_finite_differences()
    {
        const int rows = 5, cols = 17, k = 4;
        var rng = new Random(11);
        var x = new double[rows * cols];
        for (int i = 0; i < x.Length; i++) x[i] = rng.NextDouble() * 6 - 3;
        var idArr = new int[rows * k];
        for (int r = 0; r < rows; r++)
        {
            var chosen = Enumerable.Range(0, cols).OrderBy(_ => rng.Next()).Take(k).ToArray();
            for (int j = 0; j < k; j++) idArr[r * k + j] = chosen[j];
        }
        var weights = Enumerable.Range(0, rows).Select(_ => rng.NextDouble() + 0.5).ToArray();
        var ids = new Tensor<int>(idArr, new[] { rows, k });
        var engine = new CpuEngine();

        double Objective(double[] values)
        {
            var tail = engine.TailLogSumExp(new Tensor<double>(values, new[] { rows, cols }), ids).ToArray();
            double sum = 0;
            for (int r = 0; r < rows; r++) sum += weights[r] * tail[r];
            return sum;
        }

        var input = new Tensor<double>((double[])x.Clone(), new[] { rows, cols });
        double[] analytic;
        using (var tape = new GradientTape<double>())
        {
            var tail = engine.TailLogSumExp(input, ids);
            var loss = engine.ReduceSum(engine.TensorMultiply(tail, new Tensor<double>(weights, new[] { rows, 1 })), new[] { 0, 1 }, keepDims: false);
            analytic = tape.ComputeGradients(loss, new[] { input })[input].ToArray();
        }

        const double h = 1e-6;
        for (int i = 0; i < x.Length; i++)
        {
            var plus = (double[])x.Clone(); plus[i] += h;
            var minus = (double[])x.Clone(); minus[i] -= h;
            double numeric = (Objective(plus) - Objective(minus)) / (2 * h);
            Assert.True(Math.Abs(numeric - analytic[i]) <= 1e-7 + 1e-6 * Math.Abs(numeric),
                $"element {i}: analytic {analytic[i]:R}, finite difference {numeric:R}");
        }
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < k; j++)
                Assert.Equal(0.0, analytic[r * cols + idArr[r * k + j]]);
    }

#if NET5_0_OR_GREATER // GC.GetAllocatedBytesForCurrentThread is missing on .NET Framework
    [Fact]
    public void The_tail_builds_no_dense_temporaries()
    {
        const int rows = 128, cols = 8192, k = 8;
        var (z, q, ids) = Make(rows, cols, k, 9, 0.0, v => (float)v);
        Run(true, z, q, ids, 1.0); // warm the code paths
        long before = GC.GetAllocatedBytesForCurrentThread();
        Run(true, z, q, ids, 1.0);
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        long dense = (long)rows * cols * sizeof(float);
        // The temperature-scaled log-softmax and the top-K gather, forward and backward, account for about 15 [rows, vocab]
        // tensors and the tail's own gradient for one more; summing the tail over a dense mask of the unselected classes
        // added about 16 more (31 in all).
        Assert.True(allocated <= 17 * dense,
            $"forward + backward allocated {allocated} bytes, {allocated / (double)dense:F1} dense [rows, vocab] tensors");
    }
#endif
}
