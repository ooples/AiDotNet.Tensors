// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// The optional loss-component accumulator of the fused knowledge-distillation losses: every engine path (CPU float and
/// double, GraphMode replay, the decomposed fallback, and the device engine's fused kernel + device accumulate) must add
/// the same per-row sums as an independent double-precision reference.
/// </summary>
public sealed partial class KnowledgeDistillationFusedKernelTests
{
    private const int C = DistillationLossComponents.Count;

    // Independent reference: per-row [T^2 KL, hard CE, teacher entropy, top-1 agreement, 1, labeled] in double.
    internal static double[] ReferenceFullComponents(
        double[] s, double[] t, double[]? dense, int[]? idx, int rows, int cols, double temperature, double alpha)
    {
        bool hasLabels = alpha > 0.0 && (dense is not null || idx is not null);
        var outRows = new double[rows * C];
        for (int r = 0; r < rows; r++)
        {
            int off = r * cols;
            double maxS = double.NegativeInfinity, maxT = double.NegativeInfinity;
            for (int c = 0; c < cols; c++)
            {
                maxS = Math.Max(maxS, s[off + c]);
                maxT = Math.Max(maxT, t[off + c]);
            }
            double sumS = 0, sumT = 0, sumS1 = 0;
            for (int c = 0; c < cols; c++)
            {
                sumS += Math.Exp((s[off + c] - maxS) / temperature);
                sumT += Math.Exp((t[off + c] - maxT) / temperature);
                sumS1 += Math.Exp(s[off + c] - maxS);
            }
            double kl = 0, ent = 0, agree = 0, hard = 0;
            for (int c = 0; c < cols; c++)
            {
                double u = (t[off + c] - maxT) / temperature - Math.Log(sumT);
                double v = (s[off + c] - maxS) / temperature - Math.Log(sumS);
                double p = Math.Exp(u);
                if (p > 0)
                {
                    kl += p * (u - v);
                    ent -= p * u;
                }
                if (s[off + c] == maxS && t[off + c] == maxT) agree = 1;
                if (hasLabels && dense is not null)
                    hard -= dense[off + c] * (s[off + c] - maxS - Math.Log(sumS1));
            }
            if (hasLabels && dense is null && idx is not null && idx[r] >= 0 && idx[r] < cols)
                hard = -(s[off + idx[r]] - maxS - Math.Log(sumS1));
            WriteRow(outRows, r, temperature * temperature * kl, hasLabels ? hard : 0, ent, agree, hasLabels && (idx is null || (uint)idx[r] < (uint)cols));
        }
        return outRows;
    }

    internal static double[] ReferenceSparseComponents(
        double[] s, double[] q, int[] topIdx, double[]? dense, int[]? idx, int rows, int cols, int k,
        double temperature, double alpha)
    {
        bool hasLabels = alpha > 0.0 && (dense is not null || idx is not null);
        var outRows = new double[rows * C];
        for (int r = 0; r < rows; r++)
        {
            int off = r * cols;
            double maxS = double.NegativeInfinity;
            for (int c = 0; c < cols; c++) maxS = Math.Max(maxS, s[off + c]);
            double sumS = 0, sumS1 = 0;
            for (int c = 0; c < cols; c++)
            {
                sumS += Math.Exp((s[off + c] - maxS) / temperature);
                sumS1 += Math.Exp(s[off + c] - maxS);
            }
            double kl = 0, ent = 0, mass = 0, studentTopMass = 0;
            int best = -1;
            double bestQ = 0;
            for (int j = 0; j < k; j++)
            {
                int c = topIdx[r * k + j];
                double qj = q[r * k + j];
                double v = (s[off + c] - maxS) / temperature - Math.Log(sumS);
                mass += qj;
                studentTopMass += Math.Exp(v);
                if (qj > 0)
                {
                    kl += qj * (Math.Log(qj) - v);
                    ent -= qj * Math.Log(qj);
                }
                if (best < 0 || qj > bestQ) { best = c; bestQ = qj; }
            }
            if (k < cols)
            {
                double tail = Math.Max(0, 1 - mass);
                if (tail > 0)
                {
                    kl += tail * (Math.Log(tail) - Math.Log(1 - studentTopMass));
                    ent -= tail * Math.Log(tail);
                }
            }
            double hard = 0;
            if (hasLabels && dense is not null)
                for (int c = 0; c < cols; c++) hard -= dense[off + c] * (s[off + c] - maxS - Math.Log(sumS1));
            else if (hasLabels && idx is not null && idx[r] >= 0 && idx[r] < cols)
                hard = -(s[off + idx[r]] - maxS - Math.Log(sumS1));
            double agree = s[off + best] == maxS ? 1 : 0;
            WriteRow(outRows, r, temperature * temperature * kl, hard, ent, agree, hasLabels && (idx is null || (uint)idx[r] < (uint)cols));
        }
        return outRows;
    }

    private static void WriteRow(double[] rowsOut, int r, double soft, double hard, double ent, double agree, bool labeled)
    {
        int cb = r * C;
        rowsOut[cb + DistillationLossComponents.SoftKlTemperatureScaled] = soft;
        rowsOut[cb + DistillationLossComponents.HardCrossEntropy] = hard;
        rowsOut[cb + DistillationLossComponents.TeacherEntropy] = ent;
        rowsOut[cb + DistillationLossComponents.Top1Agreement] = agree;
        rowsOut[cb + DistillationLossComponents.Rows] = 1;
        rowsOut[cb + DistillationLossComponents.LabeledRows] = labeled ? 1 : 0;
    }

    private static double[] SumRows(double[] perRow, int rows)
    {
        var sums = new double[C];
        for (int r = 0; r < rows; r++)
            for (int i = 0; i < C; i++)
                sums[i] += perRow[r * C + i];
        return sums;
    }

    private static void AssertComponents(double[] expected, double[] actual, double tol, string what)
    {
        Assert.Equal(C, actual.Length);
        for (int i = 0; i < C; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tol * Math.Max(1.0, Math.Abs(expected[i])),
                $"{what}: component {i} expected {expected[i]} got {actual[i]}");
    }

    private sealed record ComponentCase(
        int Rows, int Cols, int K, double Temperature, double Alpha, bool Dense, bool Indices);

    private static readonly ComponentCase[] ComponentCases =
    {
        new(5, 37, 6, 2.0, 0.0, false, false),
        new(4, 129, 16, 1.0, 0.4, false, true),
        new(3, 300, 300, 3.0, 0.5, true, false),
        new(6, 64, 8, 0.7, 1.0, false, true),
    };

    private static (float[] S, float[] T, float[]? Dense, int[]? Idx) ComponentInputs(ComponentCase cc, int seed)
    {
        var rng = new Random(seed);
        var s = RandomFloats(rng, cc.Rows * cc.Cols, -3f, 3f);
        var t = RandomFloats(rng, cc.Rows * cc.Cols, -3f, 3f);
        // Row 0 shares its arg-max between student and teacher so agreement is exercised both ways.
        int shared = cc.Cols / 2;
        s[shared] = 9f;
        t[shared] = 9f;
        float[]? dense = null;
        int[]? idx = null;
        if (cc.Dense)
        {
            dense = new float[cc.Rows * cc.Cols];
            for (int r = 0; r < cc.Rows; r++) dense[r * cc.Cols + (r * 7 + 3) % cc.Cols] = 1f;
        }
        else if (cc.Indices)
        {
            idx = Enumerable.Range(0, cc.Rows).Select(r => r == 1 ? -1 : (r * 11 + 2) % cc.Cols).ToArray();
        }
        return (s, t, dense, idx);
    }

    private static double[] D(float[] a) => a.Select(v => (double)v).ToArray();

    [Fact]
    public void ComponentAccumulator_CpuFloatAndDouble_FullAndSparse_MatchReferenceAndAccumulate()
    {
        var cpu = new CpuEngine();
        int seed = 400;
        foreach (var cc in ComponentCases)
        {
            var (s, t, dense, idx) = ComponentInputs(cc, seed++);
            var idxT = idx is null ? null : new Tensor<int>(idx, new[] { cc.Rows });

            // ---- full, float ----
            var expectedFull = SumRows(ReferenceFullComponents(D(s), D(t), dense is null ? null : D(dense), idx,
                cc.Rows, cc.Cols, cc.Temperature, cc.Alpha), cc.Rows);
            var accF = new Tensor<float>(new[] { C });
            var sF = new Tensor<float>((float[])s.Clone(), new[] { cc.Rows, cc.Cols });
            var tF = new Tensor<float>((float[])t.Clone(), new[] { cc.Rows, cc.Cols });
            var dF = dense is null ? null : new Tensor<float>((float[])dense.Clone(), new[] { cc.Rows, cc.Cols });
            float lossF = cpu.TensorDistillationKlCrossEntropy(sF, tF, dF, idxT, cc.Temperature, cc.Alpha, accF).ToArray()[0];
            AssertComponents(expectedFull, accF.ToArray().Select(v => (double)v).ToArray(), 2e-4, $"full float {cc}");
            AssertLossConsistent(lossF, accF.ToArray().Select(v => (double)v).ToArray(), cc, 2e-4);
            cpu.TensorDistillationKlCrossEntropy(sF, tF, dF, idxT, cc.Temperature, cc.Alpha, accF);
            AssertComponents(expectedFull.Select(v => 2 * v).ToArray(), accF.ToArray().Select(v => (double)v).ToArray(), 2e-4, $"full float x2 {cc}");

            // ---- full, double ----
            var accD = new Tensor<double>(new[] { C });
            var sD = new Tensor<double>(D(s), new[] { cc.Rows, cc.Cols });
            var tD = new Tensor<double>(D(t), new[] { cc.Rows, cc.Cols });
            var dD = dense is null ? null : new Tensor<double>(D(dense), new[] { cc.Rows, cc.Cols });
            double lossD = cpu.TensorDistillationKlCrossEntropy(sD, tD, dD, idxT, cc.Temperature, cc.Alpha, accD).ToArray()[0];
            AssertComponents(expectedFull, accD.ToArray(), 1e-10, $"full double {cc}");
            AssertLossConsistent(lossD, accD.ToArray(), cc, 1e-10);

            // ---- sparse ----
            var (qF, iF) = cpu.TensorTemperatureSoftmaxTopK(tF, cc.Temperature, cc.K);
            var (qD, iD) = cpu.TensorTemperatureSoftmaxTopK(tD, cc.Temperature, cc.K);
            var expectedSparseF = SumRows(ReferenceSparseComponents(D(s), qF.ToArray().Select(v => (double)v).ToArray(), iF.ToArray(),
                dense is null ? null : D(dense), idx, cc.Rows, cc.Cols, cc.K, cc.Temperature, cc.Alpha), cc.Rows);
            var accSF = new Tensor<float>(new[] { C });
            float sparseLossF = cpu.TensorSparseTopKTailDistillationLoss(sF, qF, iF, dF, idxT, cc.Temperature, cc.Alpha, accSF).ToArray()[0];
            AssertComponents(expectedSparseF, accSF.ToArray().Select(v => (double)v).ToArray(), 2e-4, $"sparse float {cc}");
            AssertLossConsistent(sparseLossF, accSF.ToArray().Select(v => (double)v).ToArray(), cc, 2e-4);

            var expectedSparseD = SumRows(ReferenceSparseComponents(D(s), qD.ToArray(), iD.ToArray(),
                dense is null ? null : D(dense), idx, cc.Rows, cc.Cols, cc.K, cc.Temperature, cc.Alpha), cc.Rows);
            var accSD = new Tensor<double>(new[] { C });
            double sparseLossD = cpu.TensorSparseTopKTailDistillationLoss(sD, qD, iD, dD, idxT, cc.Temperature, cc.Alpha, accSD).ToArray()[0];
            AssertComponents(expectedSparseD, accSD.ToArray(), 1e-9, $"sparse double {cc}");
            AssertLossConsistent(sparseLossD, accSD.ToArray(), cc, 1e-9);
        }
    }

    [Fact]
    public void Top1Agreement_UsesExactMaximaForFullAndSparseLoss()
    {
        var cpu = new CpuEngine();

        void Check<T>(T[] student, T zero, T one, T expected)
        {
            var logits = new Tensor<T>(student, new[] { 1, 2 });
            // Both teachers select column 1. A student tie at that column counts.
            var teacher = new Tensor<T>(new[] { zero, one }, new[] { 1, 2 });
            var full = new Tensor<T>(new[] { C });
            cpu.TensorDistillationKlCrossEntropy(logits, teacher, null, null, 1.0, 0.0, full);
            Assert.Equal(expected, full.ToArray()[DistillationLossComponents.Top1Agreement]);

            var probability = new Tensor<T>(new[] { one }, new[] { 1, 1 });
            var index = new Tensor<int>(new[] { 1 }, new[] { 1, 1 });
            var sparse = new Tensor<T>(new[] { C });
            cpu.TensorSparseTopKTailDistillationLoss(logits, probability, index, null, null, 1.0, 0.0, sparse);
            Assert.Equal(expected, sparse.ToArray()[DistillationLossComponents.Top1Agreement]);
        }

        Check(new[] { 0f, -0f }, 0f, 1f, 1f);
        Check(new[] { 1f, 0.99999994f }, 0f, 1f, 0f); // Immediately below 1 in binary32.
        Check(new[] { 0f, float.NaN }, 0f, 1f, float.NaN);
        Check(new[] { 0d, -0d }, 0d, 1d, 1d);
        Check(new[] { 1d, 0.9999999999999999d }, 0d, 1d, 0d); // Immediately below 1 in binary64.
        Check(new[] { 0d, double.NaN }, 0d, 1d, double.NaN);
    }

    // loss = ((1 - alpha) * softSum + alpha * hardSum) / rows when labels are present, softSum / rows otherwise.
    private static void AssertLossConsistent(double loss, double[] acc, ComponentCase cc, double tol)
    {
        bool hasLabels = cc.Alpha > 0 && (cc.Dense || cc.Indices);
        double rows = acc[DistillationLossComponents.Rows];
        double expected = hasLabels
            ? ((1 - cc.Alpha) * acc[DistillationLossComponents.SoftKlTemperatureScaled] + cc.Alpha * acc[DistillationLossComponents.HardCrossEntropy]) / rows
            : acc[DistillationLossComponents.SoftKlTemperatureScaled] / rows;
        Assert.True(Math.Abs(expected - loss) <= tol * Math.Max(1.0, Math.Abs(loss)), $"loss {loss} vs components {expected} ({cc})");
    }

    [Fact]
    public void ComponentAccumulator_DecomposedFallback_MatchesReference()
    {
        var cpu = new CpuEngine();
        int seed = 900;
        foreach (var cc in ComponentCases)
        {
            var (s, t, dense, idx) = ComponentInputs(cc, seed++);
            var idxT = idx is null ? null : new Tensor<int>(idx, new[] { cc.Rows });
            var sD = new Tensor<double>(D(s), new[] { cc.Rows, cc.Cols });
            var tD = new Tensor<double>(D(t), new[] { cc.Rows, cc.Cols });
            var dD = dense is null ? null : new Tensor<double>(D(dense), new[] { cc.Rows, cc.Cols });

            var acc = new Tensor<double>(new[] { C });
            CpuEngine.DistillationKlCrossEntropyDecomposed(cpu, sD, tD, dD, idxT, cc.Temperature, cc.Alpha, acc);
            var expected = SumRows(ReferenceFullComponents(D(s), D(t), dense is null ? null : D(dense), idx,
                cc.Rows, cc.Cols, cc.Temperature, cc.Alpha), cc.Rows);
            AssertComponents(expected, acc.ToArray(), 1e-9, $"decomposed full {cc}");

            var (qD, iD) = cpu.TensorTemperatureSoftmaxTopK(tD, cc.Temperature, cc.K);
            var accS = new Tensor<double>(new[] { C });
            CpuEngine.SparseTopKTailDistillationLossDecomposed(cpu, sD, qD, iD, dD, idxT, cc.Temperature, cc.Alpha, accS);
            var expectedS = SumRows(ReferenceSparseComponents(D(s), qD.ToArray(), iD.ToArray(),
                dense is null ? null : D(dense), idx, cc.Rows, cc.Cols, cc.K, cc.Temperature, cc.Alpha), cc.Rows);
            AssertComponents(expectedS, accS.ToArray(), 1e-9, $"decomposed sparse {cc}");
        }
    }

    [Fact]
    public void ComponentAccumulator_GraphModeReplay_AddsEachExecution_CpuAndDeviceEngine()
    {
        var cpu = new CpuEngine();
        using var mock = new MockKdGpuFixture();
        var cc = ComponentCases[1];
        foreach (IEngine eng in new IEngine[] { cpu, mock.Engine })
        {
            var (s, t, dense, idx) = ComponentInputs(cc, 77);
            var idxT = idx is null ? null : new Tensor<int>(idx, new[] { cc.Rows });
            var sT = new Tensor<float>((float[])s.Clone(), new[] { cc.Rows, cc.Cols });
            var tT = new Tensor<float>((float[])t.Clone(), new[] { cc.Rows, cc.Cols });
            var acc = new Tensor<float>(new[] { C });

            // Scoped to this context: a process-wide swap would hand the mock engine to tests running in parallel.
            System.IDisposable? engineScope = null;
            try
            {
                engineScope = AiDotNetEngine.UseInCurrentContext(eng);
                AiDotNet.Tensors.Engines.Compilation.ICompiledPlan<float> plan;
                using (var scope = GraphMode.Enable())
                {
                    var loss = eng.TensorDistillationKlCrossEntropy(sT, tT, null, idxT, cc.Temperature, cc.Alpha, acc);
                    plan = scope.CompileInference<float>(loss);
                }

                using (plan)
                {
                    Assert.All(acc.ToArray(), value => Assert.Equal(0f, value));
                    plan.Execute();
                    var afterOne = acc.ToArray().Select(v => (double)v).ToArray();
                    plan.Execute();
                    var afterTwo = acc.ToArray().Select(v => (double)v).ToArray();

                    var expected = SumRows(ReferenceFullComponents(D(s), D(t), null, idx,
                        cc.Rows, cc.Cols, cc.Temperature, cc.Alpha), cc.Rows);
                    AssertComponents(expected, afterOne, 2e-4, $"replay 1 on {eng.GetType().Name}");
                    AssertComponents(expected.Select(value => 2 * value).ToArray(), afterTwo, 2e-4, $"replay 2 on {eng.GetType().Name}");
                }
            }
            finally
            {
                engineScope?.Dispose();
            }
        }
    }

    [Fact]
    public void ComponentAccumulator_DeviceEngine_AccumulatesOnDeviceWithoutPerStepDownload()
    {
        using var fixture = new MockKdGpuFixture();
        var gpu = fixture.Engine;
        int seed = 1300;
        // The mock backend runs the fused kernels only; K above the fused selection budget takes the decomposed device
        // path, which Gpu_LossComponents_MatchCpu covers on real hardware.
        foreach (var cc in ComponentCases.Where(c => c.K <= 256))
        {
            var (s, t, dense, idx) = ComponentInputs(cc, seed++);
            var idxT = idx is null ? null : new Tensor<int>(idx, new[] { cc.Rows });
            var sT = new Tensor<float>((float[])s.Clone(), new[] { cc.Rows, cc.Cols });
            var tT = new Tensor<float>((float[])t.Clone(), new[] { cc.Rows, cc.Cols });
            var dT = dense is null ? null : new Tensor<float>((float[])dense.Clone(), new[] { cc.Rows, cc.Cols });
            var acc = new Tensor<float>(new[] { C });

            int accumulateCalls = fixture.State.AccumulateComponentCalls;
            int downloadCalls = fixture.State.DownloadCalls;
            gpu.TensorDistillationKlCrossEntropy(sT, tT, dT, idxT, cc.Temperature, cc.Alpha, acc);
            gpu.TensorDistillationKlCrossEntropy(sT, tT, dT, idxT, cc.Temperature, cc.Alpha, acc);
            Assert.Equal(accumulateCalls + 2, fixture.State.AccumulateComponentCalls);
            Assert.Equal(downloadCalls, fixture.State.DownloadCalls);
            Assert.NotNull(acc._gpuBuffer);

            var expected = SumRows(ReferenceFullComponents(D(s), D(t), dense is null ? null : D(dense), idx,
                cc.Rows, cc.Cols, cc.Temperature, cc.Alpha), cc.Rows).Select(v => 2 * v).ToArray();
            AssertComponents(expected, acc.ToArray().Select(v => (double)v).ToArray(), 2e-4, $"device full {cc}");

            var (q, i) = gpu.TensorTemperatureSoftmaxTopK(tT, cc.Temperature, cc.K);
            var accS = new Tensor<float>(new[] { C });
            gpu.TensorSparseTopKTailDistillationLoss(sT, q, i, dT, idxT, cc.Temperature, cc.Alpha, accS);
            var expectedS = SumRows(ReferenceSparseComponents(D(s), q.ToArray().Select(v => (double)v).ToArray(), i.ToArray(),
                dense is null ? null : D(dense), idx, cc.Rows, cc.Cols, cc.K, cc.Temperature, cc.Alpha), cc.Rows);
            AssertComponents(expectedS, accS.ToArray().Select(v => (double)v).ToArray(), 2e-4, $"device sparse {cc}");
        }
    }

    [Fact]
    public void OmittedLossArguments_ReachOriginalVirtualOverloads()
    {
        var custom = new OriginalLossOverrides();
        IEngine engine = custom;
        CpuEngine baseEngine = custom;
        var logits = new Tensor<float>(new[] { 1, 1 });
        var topIndices = new Tensor<int>(new[] { 1, 1 });
        Assert.Same(logits, engine.TensorDistillationKlCrossEntropy(logits, logits));
        Assert.Same(logits, engine.TensorSparseTopKTailDistillationLoss(logits, logits, topIndices));
        Assert.Same(logits, baseEngine.TensorDistillationKlCrossEntropy(logits, logits));
        Assert.Same(logits, baseEngine.TensorSparseTopKTailDistillationLoss(logits, logits, topIndices));
    }

    private sealed class OriginalLossOverrides : CpuEngine
    {
        public override Tensor<T> TensorDistillationKlCrossEntropy<T>(
            Tensor<T> studentLogits, Tensor<T> teacherLogits, Tensor<T>? trueTargets = null,
            Tensor<int>? trueTargetIndices = null, double temperature = 1.0, double alpha = 0.0) => studentLogits;

        public override Tensor<T> TensorSparseTopKTailDistillationLoss<T>(
            Tensor<T> studentLogits, Tensor<T> teacherTopProbs, Tensor<int> teacherTopIndices,
            Tensor<T>? trueTargets = null, Tensor<int>? trueTargetIndices = null,
            double temperature = 1.0, double alpha = 0.0) => studentLogits;
    }

    [Fact]
    public void ComponentAccumulator_OnlyCountsValidTargetsAndPreservesHardSumForIgnoredRows()
    {
        var cpu = new CpuEngine();
        foreach (bool sparse in new[] { false, true })
        {
            var logits = new Tensor<float>(new[] { 0f, 0f, float.NaN, 0f }, new[] { 2, 2 });
            var target = new Tensor<int>(new[] { 0, -100 }, new[] { 2 });
            var acc = new Tensor<float>(new[] { C });
            if (sparse)
            {
                var q = new Tensor<float>(new[] { float.NaN, 1f }, new[] { 2, 1 });
                var indices = new Tensor<int>(new[] { 1, 1 }, new[] { 2, 1 });
                cpu.TensorSparseTopKTailDistillationLoss(logits, q, indices, null, target, 1.0, 0.5, acc);
            }
            else
            {
                var teacher = new Tensor<float>(new[] { 2, 2 });
                cpu.TensorDistillationKlCrossEntropy(logits, teacher, null, target, 1.0, 0.5, acc);
            }
            var totals = acc.ToArray();
            Assert.Equal(2f, totals[DistillationLossComponents.Rows]);
            Assert.Equal(1f, totals[DistillationLossComponents.LabeledRows]);
            Assert.Equal(Math.Log(2), totals[DistillationLossComponents.HardCrossEntropy], 5);
        }
        var student = new Tensor<double>(new[] { 1, 2 });
        var probability = new Tensor<double>(new[] { double.NaN }, new[] { 1, 1 });
        var index = new Tensor<int>(new[] { 0 }, new[] { 1, 1 });
        var sparseAcc = new Tensor<double>(new[] { C });
        cpu.TensorSparseTopKTailDistillationLoss(student, probability, index, null, null, 1.0, 0.0, sparseAcc);
        Assert.True(double.IsNaN(sparseAcc.ToArray()[DistillationLossComponents.TeacherEntropy]));
    }

    [Fact]
    public void ComponentAccumulator_FloatCountsIndependentlyReachCapThenStayNaN()
    {
        var cpu = new CpuEngine();
        float cap = DistillationLossComponents.MaxExactFloatCount;
        var logits = new Tensor<float>(new[] { 1, 2 });
        var labels = new Tensor<int>(new[] { 0 }, new[] { 1 });
        var acc = new Tensor<float>(new[] { 0f, 0f, 0f, 0f, cap - 1f, cap - 1f }, new[] { C });
        cpu.TensorDistillationKlCrossEntropy(logits, logits, null, null, 1.0, 0.0, acc);
        Assert.Equal(cap, acc.ToArray()[DistillationLossComponents.Rows]);
        cpu.TensorDistillationKlCrossEntropy(logits, logits, null, labels, 1.0, 1.0, acc);
        Assert.True(float.IsNaN(acc.ToArray()[DistillationLossComponents.Rows]));
        Assert.Equal(cap, acc.ToArray()[DistillationLossComponents.LabeledRows]);
        cpu.TensorDistillationKlCrossEntropy(logits, logits, null, labels, 1.0, 1.0, acc);
        Assert.True(float.IsNaN(acc.ToArray()[DistillationLossComponents.Rows]));
        Assert.True(float.IsNaN(acc.ToArray()[DistillationLossComponents.LabeledRows]));
    }

    [Fact]
    public void ComponentAccumulator_DeviceWriteDetachesSharedClone()
    {
        using var fixture = new MockKdGpuFixture();
        var logits = new Tensor<float>(new[] { 1, 2 });
        using var acc = new Tensor<float>(new[] { C });
        using var peer = (Tensor<float>)acc.CloneShared();
        fixture.Engine.TensorDistillationKlCrossEntropy(logits, logits, null, null, 1.0, 0.0, acc);
        Assert.Equal(1f, acc.ToArray()[DistillationLossComponents.Rows]);
        Assert.All(peer.ToArray(), value => Assert.Equal(0f, value));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ComponentAccumulator_RejectsAliasesBeforeWriting(bool sparse)
    {
        using var fixture = new MockKdGpuFixture();
        foreach (IEngine engine in new IEngine[] { new CpuEngine(), fixture.Engine })
        {
            var student = new Tensor<float>(new[] { 1, C });
            var teacher = new Tensor<float>(new[] { 1, C });
            var indices = new Tensor<int>(Enumerable.Range(0, C).ToArray(), new[] { 1, C });
            var targets = new Tensor<float>(new[] { 1, C });
            foreach (var input in new[] { student, teacher, targets })
            {
                var alias = input.Reshape(new[] { C });
                var error = Assert.Throws<ArgumentException>(() => sparse
                    ? engine.TensorSparseTopKTailDistillationLoss(student, teacher, indices, targets, null, 1, 0.5, alias)
                    : engine.TensorDistillationKlCrossEntropy(student, teacher, targets, null, 1, 0.5, alias));
                Assert.Equal("componentAccumulator", error.ParamName);
                Assert.All(alias.ToArray(), value => Assert.Equal(0f, value));
            }
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ComponentAccumulator_GraphOrdersItsProducerAndReaders(bool sparse)
    {
        using var fixture = new MockKdGpuFixture();
        foreach (IEngine engine in new IEngine[] { new CpuEngine(), fixture.Engine })
        {
            var logits = new Tensor<float>(new[] { 1, 2 });
            var probability = new Tensor<float>(new[] { 1f }, new[] { 1, 1 });
            var index = new Tensor<int>(new[] { 0 }, new[] { 1, 1 });
            var seed = new Tensor<float>(new[] { C });
            using var scope = GraphMode.Enable();
            var two = Tensor<float>.CreateDefault(new[] { C }, 2f);
            var acc = engine.TensorAdd(seed, two);
            var before = engine.TensorMultiplyScalar(acc, 3f);
            if (sparse)
                _ = engine.TensorSparseTopKTailDistillationLoss(logits, probability, index, null, null, 1, 0, acc);
            else
                _ = engine.TensorDistillationKlCrossEntropy(logits, logits, null, null, 1, 0, acc);
            // The only requested result is a metric, so the scalar loss has no consumer.
            var combined = engine.TensorAdd(before, engine.TensorMultiplyScalar(acc, 2f));
            using var plan = scope.CompileInference<float>(combined, new[] { seed });
            Assert.Equal(12f, plan.Execute().ToArray()[DistillationLossComponents.Rows]);
        }
    }

    [Fact]
    public void ComponentAccumulator_WrongShape_IsRejected()
    {
        var cpu = new CpuEngine();
        var s = new Tensor<float>(new float[] { 1, 2, 3, 4 }, new[] { 2, 2 });
        var t = new Tensor<float>(new float[] { 4, 3, 2, 1 }, new[] { 2, 2 });
        Assert.Throws<ArgumentException>(() =>
            cpu.TensorDistillationKlCrossEntropy(s, t, null, null, 1.0, 0.0, new Tensor<float>(new[] { C - 1 })));
        Assert.Throws<ArgumentException>(() =>
            cpu.TensorDistillationKlCrossEntropy(s, t, null, null, 1.0, 0.0, new Tensor<float>(new[] { 2, 3 })));
        using var fixture = new MockKdGpuFixture();
        Assert.Throws<ArgumentException>(() =>
            fixture.Engine.TensorDistillationKlCrossEntropy(s, t, null, null, 1.0, 0.0, new Tensor<float>(new[] { C + 1 })));
    }
}
