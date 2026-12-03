using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// The sparse top-K tail distillation loss inside a compiled training plan, replayed over steps whose teacher top-K
/// class ids, teacher probabilities, hard labels and inputs are rewritten in place between steps. Each replay's loss and
/// parameter gradient must equal an eager tape step over the same values on the same engine: a replay that kept any
/// index operand from the traced step shows up as a forward (loss) or backward (gradient) gap from the second step on.
/// </summary>
public class CompiledSparseDistillationReplayTests
{
    private const int Rows = 8;
    private const int InDim = 16;
    private const int Vocab = 64;
    private const int K = 8;
    private const int Steps = 6;

    private readonly ITestOutputHelper _output;

    public CompiledSparseDistillationReplayTests(ITestOutputHelper output) => _output = output;

    private sealed class StepInputs
    {
        public readonly Tensor<float> X = new Tensor<float>(new[] { Rows, InDim });
        public readonly Tensor<float> Probs = new Tensor<float>(new[] { Rows, K });
        public readonly Tensor<int> Ids = new Tensor<int>(new[] { Rows, K });
        public readonly Tensor<int> Labels = new Tensor<int>(new[] { Rows });

        /// <summary>Writes step <paramref name="step"/>'s values in place (the plan holds these tensors).</summary>
        public void Fill(int step, bool varyIds, bool spanWrite = false)
        {
            var ids = new int[Rows * K];
            var rng = new Random(1000 + step);
            for (int r = 0; r < Rows; r++)
            {
                for (int c = 0; c < InDim; c++) X[r, c] = (float)((rng.NextDouble() * 2 - 1) * 0.8);
                int idStep = varyIds ? step : 0;
                double sum = 0;
                var raw = new double[K];
                for (int j = 0; j < K; j++) { raw[j] = 0.05 + rng.NextDouble(); sum += raw[j]; }
                for (int j = 0; j < K; j++)
                {
                    ids[r * K + j] = (idStep * 11 + r * 5 + j * 3) % Vocab;   // distinct within a row: 3 and 64 are coprime
                    Probs[r, j] = (float)(raw[j] / sum * 0.9);
                }
                Labels[r] = (step * 7 + r * 13 + 1) % Vocab;
            }
            if (spanWrite)
            {
                // The raw writable span, as a caller refreshing a persistent index buffer in place writes it. The span
                // does not advance the tensor's version (TensorBase.AsWritableSpan remarks), so the writer reports the
                // write with MarkModified; without it a GPU engine keeps reading its device copy of the previous ids.
                ids.AsSpan().CopyTo(Ids.AsWritableSpan());
                Ids.MarkModified();
            }
            else
            {
                for (int i = 0; i < ids.Length; i++) Ids[i / K, i % K] = ids[i];
            }
        }
    }

    private static Tensor<float> Weight()
    {
        var rng = new Random(7);
        return new Tensor<float>(
            Enumerable.Range(0, InDim * Vocab).Select(_ => (float)((rng.NextDouble() * 2 - 1) * 0.2)).ToArray(),
            new[] { InDim, Vocab });
    }

    private static Tensor<float> Loss(IEngine engine, Tensor<float> w, StepInputs s, bool labels, double alpha)
        => engine.TensorSparseTopKTailDistillationLoss(
            engine.TensorMatMul(s.X, w), s.Probs, s.Ids, null, labels ? s.Labels : null, 1.0, alpha);

    private static (float Loss, float[] Grad) Eager(IEngine engine, Tensor<float> w, StepInputs s, bool labels, double alpha)
    {
        using var tape = new GradientTape<float>();
        var loss = Loss(engine, w, s, labels, alpha);
        var grad = tape.ComputeGradients(loss, new[] { w })[w];
        return (loss.ToArray()[0], grad.ToArray());
    }

    private void CompiledMatchesEager(IEngine engine, bool labels, bool varyIds, bool spanWrite = false)
    {
        const double alpha = 0.4;
        var w = Weight();
        var compiledInputs = new StepInputs();
        var eagerInputs = new StepInputs();
        compiledInputs.Fill(0, varyIds, spanWrite);

        using var plan = TensorCodec.CompileTraining<float>(() => Loss(engine, w, compiledInputs, labels, alpha), new[] { w });

        double worstLoss = 0, worstGrad = 0;
        int firstForward = -1, firstBackward = -1;
        for (int step = 0; step < Steps; step++)
        {
            compiledInputs.Fill(step, varyIds, spanWrite);
            eagerInputs.Fill(step, varyIds);
            float compiledLoss = plan.Step().ToArray()[0];
            float[] compiledGrad = plan.Gradients[0].ToArray();
            var (eagerLoss, eagerGrad) = Eager(engine, w, eagerInputs, labels, alpha);

            double lossRel = Math.Abs(compiledLoss - eagerLoss) / Math.Max(1e-12, Math.Abs(eagerLoss));
            double gradDiff = 0;
            for (int i = 0; i < eagerGrad.Length; i++) gradDiff = Math.Max(gradDiff, Math.Abs(compiledGrad[i] - eagerGrad[i]));
            _output.WriteLine($"{engine.GetType().Name} labels={labels} varyIds={varyIds} spanWrite={spanWrite} step {step + 1}: loss compiled " +
                $"{compiledLoss:R} eager {eagerLoss:R} (rel {lossRel:E3}); grad max abs diff {gradDiff:E3}");
            if (!(lossRel <= 1e-5) && firstForward < 0) firstForward = step + 1;
            if (!(gradDiff <= 1e-5) && firstBackward < 0) firstBackward = step + 1;
            worstLoss = Math.Max(worstLoss, lossRel);
            worstGrad = Math.Max(worstGrad, gradDiff);
        }

        Assert.True(firstForward < 0 && firstBackward < 0,
            $"compiled replay differs from eager: loss first at step {firstForward} (worst rel {worstLoss:E3}), " +
            $"gradient first at step {firstBackward} (worst {worstGrad:E3})");
    }

    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void Cpu_CompiledReplay_MatchesEager(bool labels, bool varyIds)
    {
        var cpu = new CpuEngine();
        using (AiDotNetEngine.UseInCurrentContext(cpu))
        {
            CompiledMatchesEager(cpu, labels, varyIds);
        }
    }

    [SkippableTheory]
    [Trait("Category", "GPU")]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void Gpu_CompiledReplay_MatchesEager(bool labels, bool varyIds)
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.If(!gpu.IsGpuAvailable, "Needs a DirectGpu backend.");
        using (AiDotNetEngine.UseInCurrentContext(gpu))
        {
            CompiledMatchesEager(gpu, labels, varyIds);
        }
    }

    [SkippableTheory]
    [Trait("Category", "GPU")]
    [InlineData(true)]
    [InlineData(false)]
    public void Gpu_CompiledReplay_IdsRewrittenThroughWritableSpanThenMarkModified_MatchesEager(bool labels)
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.If(!gpu.IsGpuAvailable, "Needs a DirectGpu backend.");
        using (AiDotNetEngine.UseInCurrentContext(gpu))
        {
            CompiledMatchesEager(gpu, labels, varyIds: true, spanWrite: true);
        }
    }

    /// <summary>
    /// Control without the distillation op: the same compiled MatMul with a mean-squared-error loss and the same in-place
    /// input rewrites. Separates a fault in the distillation node's backward from one in the replayed MatMul backward.
    /// </summary>
    [SkippableFact]
    [Trait("Category", "GPU")]
    public void Gpu_CompiledReplay_MseControl_MatchesEager()
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.If(!gpu.IsGpuAvailable, "Needs a DirectGpu backend.");
        using (AiDotNetEngine.UseInCurrentContext(gpu))
        {
            var w = Weight();
            var compiledInputs = new StepInputs();
            var eagerInputs = new StepInputs();
            var target = new Tensor<float>(new[] { Rows, Vocab });
            Tensor<float> Mse(StepInputs s) => gpu.ReduceMean(
                gpu.TensorSquare(gpu.TensorSubtract(gpu.TensorMatMul(s.X, w), target)), new[] { 0, 1 }, keepDims: false);
            compiledInputs.Fill(0, varyIds: true);
            using var plan = TensorCodec.CompileTraining<float>(() => Mse(compiledInputs), new[] { w });
            int firstForward = -1, firstBackward = -1;
            float[]? prevEagerGrad = null;
            for (int step = 0; step < Steps; step++)
            {
                compiledInputs.Fill(step, varyIds: true);
                eagerInputs.Fill(step, varyIds: true);
                float compiledLoss = plan.Step().ToArray()[0];
                float[] compiledGrad = plan.Gradients[0].ToArray();
                float eagerLoss;
                float[] eagerGrad;
                using (var tape = new GradientTape<float>())
                {
                    var loss = Mse(eagerInputs);
                    eagerGrad = tape.ComputeGradients(loss, new[] { w })[w].ToArray();
                    eagerLoss = loss.ToArray()[0];
                }
                double lossRel = Math.Abs(compiledLoss - eagerLoss) / Math.Max(1e-12, Math.Abs(eagerLoss));
                double gradDiff = 0;
                for (int i = 0; i < eagerGrad.Length; i++) gradDiff = Math.Max(gradDiff, Math.Abs(compiledGrad[i] - eagerGrad[i]));
                double prevDiff = double.NaN;
                if (prevEagerGrad is not null)
                {
                    prevDiff = 0;
                    for (int i = 0; i < eagerGrad.Length; i++) prevDiff = Math.Max(prevDiff, Math.Abs(compiledGrad[i] - prevEagerGrad[i]));
                }
                prevEagerGrad = eagerGrad;
                _output.WriteLine($"mse control step {step + 1}: loss compiled {compiledLoss:R} eager {eagerLoss:R} (rel {lossRel:E3}); grad max abs diff {gradDiff:E3}; vs previous step's eager grad {prevDiff:E3}");
                if (!(lossRel <= 1e-5) && firstForward < 0) firstForward = step + 1;
                if (!(gradDiff <= 1e-5) && firstBackward < 0) firstBackward = step + 1;
            }
            Assert.True(firstForward < 0 && firstBackward < 0,
                $"compiled replay differs from eager: loss first at step {firstForward}, gradient first at step {firstBackward}");
        }
    }
}
