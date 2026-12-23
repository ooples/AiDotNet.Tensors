using System;
using System.IO;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Compilation.Serialization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

/// <summary>
/// Every optimizer a compiled <c>double</c> plan runs, against the same update written out one element at a time in
/// double. The loss is sum(c·w²) over two parameters of 11 and 3 elements, so each vectorised kernel runs both its
/// four-wide body and its scalar tail, and the learning rate changes every step.
/// </summary>
[Collection("DirectGpuSerial")]
public class DoublePlanOptimizerParityTests
{
    [Theory]
    [InlineData(-0.5)]
    [InlineData(-0.25)]
    public unsafe void Ftrl_ZeroRatePreservesParametersAndState(double power)
    {
        const int length = 11;
        var parameters = Enumerable.Repeat(1.0, length).ToArray();
        var gradients = Enumerable.Repeat(1.0, length).ToArray();
        var linear = new double[length];
        var accumulator = new double[length];
        linear[1] = 0.5;
        accumulator[1] = 2.0;
        fixed (double* w = parameters, g = gradients, z = linear, n = accumulator)
        {
            FusedOptimizer.FTRLUpdateSimd(w, g, z, n, length, 0, 0, 0, power);
            for (int i = 0; i < length; i++)
            {
                Assert.Equal(1.0, parameters[i]);
                Assert.Equal(i == 1 ? 0.5 : 0.0, linear[i]);
                Assert.Equal(i == 1 ? 2.0 : 0.0, accumulator[i]);
            }
            FusedOptimizer.FTRLUpdateSimd(w, g, z, n, length, 0.25, 0, 0, power);
        }
        Assert.Equal(0.75, parameters[0], 12);
        Assert.Equal(0.75, parameters[length - 1], 12);
    }

    private const double B1 = 0.9, B2 = 0.99, Eps = 1e-8;
    private const int Steps = 7;
    private static readonly int[] Lengths = { 11, 3 };
    private static readonly double[] Init = { 0.9, -0.4, 1.7, -2.3, 0.05, 0.6, -1.1, 0.3, 2.2, -0.7, 0.45, 1.3, -0.8, 0.2 };
    private static readonly double[] Curvature = { 0.5, 1.5, 0.7, 1.1, 2.0, 0.9, 1.3, 0.6, 0.8, 1.7, 1.2, 0.4, 1.9, 1.0 };
    private static readonly LrSchedule Rate = LrSchedule.Exponential(0.03, 0.9);

    private static readonly OptimizerType[] PerParameter =
    {
        OptimizerType.SGD, OptimizerType.SGDMomentum, OptimizerType.Adam, OptimizerType.AdamW, OptimizerType.AMSGrad,
        OptimizerType.Nadam, OptimizerType.RAdam, OptimizerType.LAMB, OptimizerType.RMSprop, OptimizerType.Adagrad,
        OptimizerType.Lion, OptimizerType.AdaMax, OptimizerType.AdaDelta, OptimizerType.LARS, OptimizerType.FTRL,
        OptimizerType.ASGD, OptimizerType.Rprop, OptimizerType.ProximalL1, OptimizerType.ADMM,
    };

    private static readonly OptimizerType[] PlanWide =
    {
        OptimizerType.LBFGS, OptimizerType.TrustRegion, OptimizerType.ConjugateGradient,
        OptimizerType.HypergradientSGD, OptimizerType.DAdaptationSGD, OptimizerType.ScheduleFreeSGD,
    };

    // FTRL's L1/L2, ProximalL1 and ADMM regularise through the extras, and the plan rejects weight decay for some of them.
    private static bool TakesWeightDecay(OptimizerType type) => type is not (OptimizerType.FTRL or OptimizerType.Rprop
        or OptimizerType.ProximalL1 or OptimizerType.ADMM) && !PlanWide.Contains(type);

    public static TheoryData<OptimizerType, double> UngroupedCases()
    {
        var data = new TheoryData<OptimizerType, double>();
        foreach (var type in PerParameter.Concat(PlanWide))
        {
            data.Add(type, 0.0);
            if (TakesWeightDecay(type)) data.Add(type, 0.02);
        }
        return data;
    }

    public static TheoryData<OptimizerType> PerParameterTypes()
    {
        var data = new TheoryData<OptimizerType>();
        foreach (var type in PerParameter) data.Add(type);
        return data;
    }

    public static TheoryData<OptimizerType> AllTypes()
    {
        var data = new TheoryData<OptimizerType>();
        foreach (var type in PerParameter.Concat(PlanWide)) data.Add(type);
        return data;
    }

    private static FusedOptimizerExtras Extras(OptimizerType type, bool nesterov = false, bool velocityHasRate = false) => new()
    {
        L1 = type is OptimizerType.FTRL or OptimizerType.ProximalL1 or OptimizerType.ADMM ? 0.05f : 0f,
        L2 = type == OptimizerType.FTRL ? 0.1f : 0f,
        FtrlBeta = type == OptimizerType.FTRL ? 1f : 0f,
        T0 = 3f,
        TrustCoefficient = 0.1f,
        HyperLr = 1e-4f,
        D0 = 0.01f,
        DGrowthRate = 1.5f,
        LbfgsMemorySize = 3,   // smaller than the step count, so the ring wraps
        TrustRegionRadius = 0.1f,
        LambMaxTrustRatio = 5f,
        Nesterov = nesterov,
        VelocityIncludesLearningRate = velocityHasRate,
    };

    private static (Tensor<double>[] Weights, ICompiledTrainingPlan<double> Plan) Compile(double[] start) => Compile(start, out _);

    private static (Tensor<double>[] Weights, ICompiledTrainingPlan<double> Plan) Compile(double[] start, out Tensor<double>[] curvature)
    {
        var engine = new CpuEngine();
        var weights = new Tensor<double>[Lengths.Length];
        var scales = curvature = new Tensor<double>[Lengths.Length];
        for (int p = 0, at = 0; p < Lengths.Length; at += Lengths[p], p++)
        {
            weights[p] = new Tensor<double>(new[] { Lengths[p] });
            curvature[p] = new Tensor<double>(new[] { Lengths[p] });
            for (int i = 0; i < Lengths[p]; i++) { weights[p][i] = start[at + i]; curvature[p][i] = Curvature[at + i]; }
        }

        using var scope = GraphMode.Enable();
        Tensor<double> Loss(int p) =>
            engine.ReduceSum(engine.TensorMultiply(scales[p], engine.TensorMultiply(weights[p], weights[p])), null);
        engine.TensorAdd(Loss(0), Loss(1));
        return (weights, scope.CompileTraining(weights));
    }

    private static double[] Flat(Tensor<double>[] weights) =>
        weights.SelectMany(w => Enumerable.Range(0, w.Length).Select(i => w[i])).ToArray();

    private static void AssertClose(double[] expected, double[] actual, string what)
    {
        Assert.Contains(Enumerable.Range(0, Init.Length), i => Math.Abs(expected[i] - Init[i]) > 1e-4);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-12 * Math.Max(1, Math.Abs(expected[i])),
                $"{what}: w[{i}] expected {expected[i]:R}, got {actual[i]:R}");
    }

    [Theory]
    [MemberData(nameof(UngroupedCases))]
    public void Double_plan_matches_the_elementwise_update(OptimizerType type, double weightDecay)
    {
        var extras = Extras(type);
        var (weights, plan) = Compile(Init);
        using (plan)
        {
            plan.ConfigureOptimizer(type, Rate, B1, B2, Eps, weightDecay, extras);
            for (int s = 0; s < Steps; s++) plan.Step();
        }
        AssertClose(new Reference(type, weightDecay, extras).Run(Steps), Flat(weights), $"{type}, weight decay {weightDecay}");
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void Double_momentum_variants_match(bool nesterov, bool velocityHasRate)
    {
        var extras = Extras(OptimizerType.SGDMomentum, nesterov, velocityHasRate);
        var (weights, plan) = Compile(Init);
        using (plan)
        {
            plan.ConfigureOptimizer(OptimizerType.SGDMomentum, Rate, B1, B2, Eps, 0.02, extras);
            for (int s = 0; s < Steps; s++) plan.Step();
        }
        AssertClose(new Reference(OptimizerType.SGDMomentum, 0.02, extras).Run(Steps), Flat(weights), "SGDMomentum variant");
    }

    [Theory]
    [MemberData(nameof(PerParameterTypes))]
    public void Grouped_double_plan_matches_with_its_own_decay_per_group(OptimizerType type)
    {
        double[] decays = TakesWeightDecay(type) ? new[] { 0.02, 0.0 } : new[] { 0.0, 0.0 };
        var extras = Extras(type);
        var (weights, plan) = Compile(Init);
        using (plan)
        {
            plan.ConfigureOptimizerGrouped(type, null, new[] { Rate, Rate }, new[] { 0, 1 }, B1, B2, Eps, 0.0, decays, extras);
            for (int s = 0; s < Steps; s++) plan.Step();
        }
        var first = new Reference(type, decays[0], extras).Run(Steps);
        var second = new Reference(type, decays[1], extras).Run(Steps);
        AssertClose(first.Take(Lengths[0]).Concat(second.Skip(Lengths[0])).ToArray(), Flat(weights), $"grouped {type}");
    }

    /// <summary>Saving, loading into a new plan and going on must land exactly where the uninterrupted run does.</summary>
    [Theory]
    [MemberData(nameof(AllTypes))]
    public void Saved_double_state_resumes_exactly(OptimizerType type)
    {
        const int before = 4;
        var (whole, wholePlan) = Compile(Init);
        using (wholePlan)
        {
            wholePlan.ConfigureOptimizer(type, Rate, B1, B2, Eps, 0.0, Extras(type));
            for (int s = 0; s < Steps; s++) wholePlan.Step();
        }

        var (part, partPlan) = Compile(Init);
        byte[] state;
        using (partPlan)
        {
            partPlan.ConfigureOptimizer(type, Rate, B1, B2, Eps, 0.0, Extras(type));
            for (int s = 0; s < before; s++) partPlan.Step();
            state = partPlan.ExportOptimizerState() ?? throw new InvalidOperationException("no state");
        }

        var (resumed, resumedPlan) = Compile(Flat(part));
        using (resumedPlan)
        {
            resumedPlan.ImportOptimizerState(state);
            for (int s = before; s < Steps; s++) resumedPlan.Step();
        }
        Assert.Equal(Flat(whole), Flat(resumed));
    }

    [Theory]
    [InlineData(OptimizerType.LBFGS)]
    [InlineData(OptimizerType.ConjugateGradient)]
    public void Coupled_state_of_a_float_plan_is_rejected_by_a_double_plan(OptimizerType type)
    {
        var engine = new CpuEngine();
        var a = new Tensor<float>(new[] { Lengths[0] });
        var b = new Tensor<float>(new[] { Lengths[1] });
        for (int i = 0; i < a.Length; i++) a[i] = (float)Init[i];
        for (int i = 0; i < b.Length; i++) b[i] = (float)Init[a.Length + i];
        ICompiledTrainingPlan<float> floatPlan;
        using (var scope = GraphMode.Enable())
        {
            engine.TensorAdd(engine.ReduceSum(engine.TensorMultiply(a, a), null), engine.ReduceSum(engine.TensorMultiply(b, b), null));
            floatPlan = scope.CompileTraining(new[] { a, b });
        }
        byte[] state;
        using (floatPlan)
        {
            floatPlan.ConfigureOptimizer(type, Rate, B1, B2, Eps, 0.0, Extras(type));
            floatPlan.Step();
            state = floatPlan.ExportOptimizerState() ?? throw new InvalidOperationException("no state");
        }

        var (_, plan) = Compile(Init);
        using (plan) Assert.Throws<InvalidDataException>(() => plan.ImportOptimizerState(state));
    }

    /// <summary>
    /// The first five steps fill the ring of three pairs; then the curvature turns negative, so each new pair is rejected.
    /// A rejected pair used to overwrite the oldest one in use without its reciprocal.
    /// </summary>
    [Fact]
    public void Lbfgs_a_rejected_pair_leaves_the_history_alone()
    {
        var extras = Extras(OptimizerType.LBFGS);
        var signs = new double[] { 1, 1, 1, 1, 1, -1, -1, 1 };
        var (weights, plan) = Compile(Init, out var curvature);
        using (plan)
        {
            plan.ConfigureOptimizer(OptimizerType.LBFGS, Rate, B1, B2, Eps, 0.0, extras);
            foreach (double sign in signs)
            {
                for (int p = 0, at = 0; p < Lengths.Length; at += Lengths[p], p++)
                    for (int i = 0; i < Lengths[p]; i++) curvature[p][i] = sign * Curvature[at + i];
                plan.Step();
            }
        }
        var reference = new Reference(OptimizerType.LBFGS, 0.0, extras) { Signs = signs };
        AssertClose(reference.Run(signs.Length), Flat(weights), "L-BFGS with rejected pairs");
        Assert.True(reference.RejectedWithFullHistory > 0, "No pair was rejected while the history was full.");
    }

    [Fact]
    public void ScheduleFree_a_skipped_step_restores_the_weights()
    {
        var (weights, plan) = Compile(Init, out var curvature);
        using (plan)
        {
            plan.ConfigureOptimizer(OptimizerType.ScheduleFreeSGD, Rate, B1, B2, Eps, 0.0, Extras(OptimizerType.ScheduleFreeSGD));
            for (int s = 0; s < 3; s++) plan.Step();
            double[] before = Flat(weights);
            double finite = curvature[0][0];
            curvature[0][0] = double.NaN;
            plan.Step();
            Assert.Equal(before, Flat(weights));

            curvature[0][0] = finite;
            plan.Step();
        }
        AssertClose(new Reference(OptimizerType.ScheduleFreeSGD, 0.0, Extras(OptimizerType.ScheduleFreeSGD)).Run(4),
            Flat(weights), "the step after a skipped one");
    }

    [Fact]
    public unsafe void ScheduleFree_a_step_with_rate_zero_changes_nothing()
    {
        double z = 1.5, x = 1.25, g = 2;
        Assert.Equal(0.0, FusedOptimizer.ScheduleFreeSgdUpdateSimd(&z, &x, &g, 1, 0.0, 0.0));
        Assert.Equal((1.5, 1.25), (z, x));
        float zf = 1.5f, xf = 1.25f, gf = 2;
        Assert.Equal(0f, FusedOptimizer.ScheduleFreeSgdUpdateSimd(&zf, &xf, &gf, 1, 0f, 0f));
        Assert.Equal((1.5f, 1.25f), (zf, xf));
    }

    [Fact]
    public unsafe void Ftrl_a_step_with_rate_zero_changes_nothing()
    {
        // Nine values: the vectorized part and the rest, for both types.
        double[] w = new double[9], g = new double[9], z = new double[9], n = new double[9];
        for (int i = 0; i < w.Length; i++) (w[i], g[i], z[i], n[i]) = (0.5 + i, 1.0 - i, 0.25 * i, 2.0 + i);
        float[] wf = Array.ConvertAll(w, v => (float)v), gf = Array.ConvertAll(g, v => (float)v);
        float[] zf = Array.ConvertAll(z, v => (float)v), nf = Array.ConvertAll(n, v => (float)v);
        var before = (W: (double[])w.Clone(), Z: (double[])z.Clone(), N: (double[])n.Clone());
        fixed (double* pw = w, pg = g, pz = z, pn = n)
        fixed (float* pwf = wf, pgf = gf, pzf = zf, pnf = nf)
            foreach (double power in new[] { -0.5, -0.3 })
            {
                FusedOptimizer.FTRLUpdateSimd(pw, pg, pz, pn, w.Length, 0.0, 0.1, 0.1, power);
                FusedOptimizer.FTRLUpdateSimd(pwf, pgf, pzf, pnf, wf.Length, 0f, 0.1f, 0.1f, (float)power);
            }
        Assert.Equal(before.W, w);
        Assert.Equal(before.Z, z);
        Assert.Equal(before.N, n);
        Assert.Equal(Array.ConvertAll(before.W, v => (float)v), wf);
        Assert.Equal(Array.ConvertAll(before.Z, v => (float)v), zf);
        Assert.Equal(Array.ConvertAll(before.N, v => (float)v), nf);
    }

    [Fact]
    public void Lbfgs_RejectsUnstreamableDepthBeforeReplacingAnOptimizer()
    {
        var (_, plan) = Compile(Init);
        using (plan)
        {
            plan.ConfigureOptimizer(OptimizerType.Adam, Rate);
            plan.Step();
            var before = plan.ExportOptimizerState();
            var oversized = new FusedOptimizerExtras { LbfgsMemorySize = 2_097_153 };
            Assert.Throws<ArgumentOutOfRangeException>(() => plan.ConfigureOptimizer(OptimizerType.LBFGS, Rate, extras: oversized));
            Assert.Equal(before, plan.ExportOptimizerState());
        }
    }

    [Theory]
    [InlineData(OptimizerType.LBFGS, 7, 16)]
    [InlineData(OptimizerType.Adam, 6, 15)]
    public async System.Threading.Tasks.Task CheckpointHeaders_IdentifyOnlyDoublePlanWideState(
        OptimizerType type, int stateVersion, int planVersion)
    {
        var (weights, plan) = Compile(Init);
        using (plan)
        using (var stream = new MemoryStream())
        {
            plan.ConfigureOptimizer(type, Rate, B1, B2, Eps, 0.0, Extras(type));
            plan.Step();
            byte[] state = plan.ExportOptimizerState() ?? throw new InvalidOperationException("no state");
            Assert.Equal(stateVersion, BitConverter.ToInt32(state, 4));
            await plan.SaveAsync(stream);
            Assert.Equal(planVersion, (int)BitConverter.ToUInt16(stream.ToArray(), 4));
            stream.Position = 0;
            using var loaded = await CompiledPlanLoader.LoadTrainingAsync<double>(stream, new CpuEngine(), weights);
            Assert.NotNull(loaded);
            Assert.Equal(state, loaded?.ExportOptimizerState());
        }
    }

    [Fact]
    public void Lbfgs_a_history_deeper_than_4096_is_read_back()
    {
        var extras = new FusedOptimizerExtras { LbfgsMemorySize = 5000 };
        var (weights, plan) = Compile(Init);
        using (plan)
        {
            plan.ConfigureOptimizer(OptimizerType.LBFGS, Rate, B1, B2, Eps, 0.0, extras);
            for (int s = 0; s < 3; s++) plan.Step();
            byte[] state = plan.ExportOptimizerState() ?? throw new InvalidOperationException("no state");
            var (resumed, resumedPlan) = Compile(Flat(weights));
            using (resumedPlan)
            {
                resumedPlan.ImportOptimizerState(state);
                resumedPlan.Step();
                plan.Step();
                Assert.Equal(Flat(weights), Flat(resumed));
            }
        }
    }

    /// <summary>The updates one element at a time, from their published rules, with no shared code.</summary>
    private sealed class Reference
    {
        private readonly OptimizerType _type;
        private readonly double _wd;
        private readonly FusedOptimizerExtras _x;
        private readonly int _n = Init.Length;
        private readonly double[] _w = (double[])Init.Clone();
        private readonly double[] _g, _m, _v, _u;
        private readonly System.Collections.Generic.List<(double[] S, double[] Y)> _pairs = new();
        private double[]? _lastW, _lastG;
        private double _scalar, _sum;

        public double[]? Signs { get; set; } // of the curvature, one per step
        public int RejectedWithFullHistory { get; private set; }

        public Reference(OptimizerType type, double weightDecay, FusedOptimizerExtras extras)
        {
            _type = type; _wd = weightDecay; _x = extras;
            _g = new double[_n]; _m = new double[_n]; _v = new double[_n]; _u = new double[_n];
        }

        private static double Dot(double[] a, double[] b)
        {
            double sum = 0;
            for (int i = 0; i < a.Length; i++) sum += a[i] * b[i];
            return sum;
        }

        private static double Shrink(double z, double t) => Math.Sign(z) * Math.Max(Math.Abs(z) - t, 0);

        public double[] Run(int steps)
        {
            if (_type == OptimizerType.ScheduleFreeSGD) return ScheduleFree(steps);
            if (_type == OptimizerType.DAdaptationSGD) _scalar = _x.D0;
            for (int t = 1; t <= steps; t++)
            {
                for (int i = 0; i < _n; i++) _g[i] = 2 * (Signs?[t - 1] ?? 1) * Curvature[i] * _w[i];
                double lr = Rate.GetLr(t);
                if (PlanWide.Contains(_type)) StepAll(lr);
                else
                    for (int p = 0, at = 0; p < Lengths.Length; at += Lengths[p], p++) StepParameter(at, at + Lengths[p], t, lr);
            }
            return _w;
        }

        private void StepParameter(int from, int to, int t, double lr)
        {
            double bc1 = 1 - Math.Pow(B1, t), bc2 = 1 - Math.Pow(B2, t);
            double wNorm = Math.Sqrt(Enumerable.Range(from, to - from).Sum(i => _w[i] * _w[i]));
            double gNorm = Math.Sqrt(Enumerable.Range(from, to - from).Sum(i => _g[i] * _g[i]));
            if (_type == OptimizerType.LAMB)
            {
                var r = new double[to - from];
                for (int i = from; i < to; i++)
                {
                    _m[i] = B1 * _m[i] + (1 - B1) * _g[i];
                    _v[i] = B2 * _v[i] + (1 - B2) * _g[i] * _g[i];
                    r[i - from] = _m[i] / bc1 / (Math.Sqrt(_v[i] / bc2) + Eps) + _wd * _w[i];
                }
                double ratio = Math.Min(wNorm / Math.Sqrt(Dot(r, r)), _x.LambMaxTrustRatio);
                for (int i = from; i < to; i++) _w[i] -= lr * ratio * r[i - from];
                return;
            }

            for (int i = from; i < to; i++)
            {
                bool ownDecay = _type is OptimizerType.AdamW or OptimizerType.Lion or OptimizerType.LARS or OptimizerType.ASGD;
                double w = _w[i], g = _g[i] + (ownDecay ? 0 : _wd * w);
                switch (_type)
                {
                    case OptimizerType.SGD:
                        _w[i] = w - lr * g;
                        break;
                    case OptimizerType.SGDMomentum:
                        _m[i] = B1 * _m[i] + (_x.VelocityIncludesLearningRate ? lr * g : g);
                        _w[i] = w - (_x.VelocityIncludesLearningRate ? _m[i] : lr * (_x.Nesterov ? g + B1 * _m[i] : _m[i]));
                        break;
                    case OptimizerType.Adam:
                    case OptimizerType.AdamW:
                    case OptimizerType.AMSGrad:
                    case OptimizerType.Nadam:
                    case OptimizerType.RAdam:
                        _m[i] = B1 * _m[i] + (1 - B1) * g;
                        _v[i] = B2 * _v[i] + (1 - B2) * g * g;
                        _w[i] = AdamFamily(i, t, lr, w, g, bc1, bc2);
                        break;
                    case OptimizerType.RMSprop:
                        _v[i] = B2 * _v[i] + (1 - B2) * g * g;
                        _w[i] = w - lr * g / (Math.Sqrt(_v[i]) + Eps);
                        break;
                    case OptimizerType.Adagrad:
                        _v[i] += g * g;
                        _w[i] = w - lr * g / (Math.Sqrt(_v[i]) + Eps);
                        break;
                    case OptimizerType.Lion:
                        _w[i] = w - lr * (Math.Sign(B1 * _m[i] + (1 - B1) * g) + _wd * w);
                        _m[i] = B2 * _m[i] + (1 - B2) * g;
                        break;
                    case OptimizerType.AdaMax:
                        _m[i] = B1 * _m[i] + (1 - B1) * g;
                        _v[i] = Math.Max(B2 * _v[i], Math.Abs(g));
                        _w[i] = w - lr * _m[i] / bc1 / (_v[i] + Eps);
                        break;
                    case OptimizerType.AdaDelta:
                        _v[i] = B2 * _v[i] + (1 - B2) * g * g;
                        double delta = Math.Sqrt(_u[i] + Eps) / Math.Sqrt(_v[i] + Eps) * g;
                        _u[i] = B2 * _u[i] + (1 - B2) * delta * delta;
                        _w[i] = w - lr * delta;
                        break;
                    case OptimizerType.LARS:
                        _m[i] = (double)_x.Momentum * _m[i]
                            + lr * _x.TrustCoefficient * wNorm / (gNorm + _wd * wNorm + Eps) * (g + _wd * w);
                        _w[i] = w - _m[i];
                        break;
                    case OptimizerType.FTRL:
                        double rootOld = Math.Sqrt(_u[i]);
                        _u[i] += g * g;
                        _v[i] += g - (Math.Sqrt(_u[i]) - rootOld) / lr * w;
                        _w[i] = -Shrink(_v[i], _x.L1) / ((_x.FtrlBeta + Math.Sqrt(_u[i])) / lr + _x.L2);
                        break;
                    case OptimizerType.ASGD:
                        double eta = lr / Math.Pow(1 + _x.Lambd * lr * t, _x.Alpha);
                        _w[i] = w * (1 - eta * _x.Lambd) - eta * (g + _wd * w);
                        break;
                    case OptimizerType.Rprop:
                        if (t == 1) _v[i] = _x.RpropInitialStep;
                        double agreement = _m[i] * g;
                        if (agreement > 0) _v[i] = Math.Min(_v[i] * _x.RpropEtaPlus, _x.RpropStepMax);
                        if (agreement < 0) { _v[i] = Math.Max(_v[i] * _x.RpropEtaMinus, _x.RpropStepMin); g = 0; }
                        _w[i] = w - Math.Sign(g) * _v[i];
                        _m[i] = g;
                        break;
                    case OptimizerType.ProximalL1:
                        _w[i] = Shrink(w - lr * g, lr * _x.L1);
                        break;
                    case OptimizerType.ADMM:
                        _w[i] = w - lr * (g + _x.AdmmRho * (w - _m[i] + _v[i]));
                        _m[i] = Shrink(_w[i] + _v[i], _x.L1);
                        _v[i] += _w[i] - _m[i];
                        break;
                    default:
                        throw new InvalidOperationException($"no reference for {_type}");
                }
            }
        }

        private double AdamFamily(int i, int t, double lr, double w, double g, double bc1, double bc2)
        {
            double root = Math.Sqrt(_v[i] / bc2) + Eps;
            switch (_type)
            {
                case OptimizerType.AdamW:
                    return w * (1 - lr * _wd) - lr * _m[i] / bc1 / root;
                case OptimizerType.AMSGrad:
                    // The maximum runs over the uncorrected second moment, as in the float plan.
                    _u[i] = Math.Max(_u[i], _v[i]);
                    return w - lr * _m[i] / bc1 / (Math.Sqrt(_u[i] / bc2) + Eps);
                case OptimizerType.Nadam:
                    return w - lr * (B1 * _m[i] / (1 - Math.Pow(B1, t + 1)) + (1 - B1) * g / bc1) / root;
                case OptimizerType.RAdam:
                    double limit = 2 / (1 - B2) - 1, rho = limit - 2 * t * Math.Pow(B2, t) / bc2;
                    if (rho <= 4) return w - lr * _m[i] / bc1;
                    double r = Math.Sqrt((rho - 4) * (rho - 2) * limit / ((limit - 4) * (limit - 2) * rho));
                    return w - lr * r * _m[i] / bc1 / root;
                default:
                    return w - lr * _m[i] / bc1 / root;
            }
        }

        private void StepAll(double lr)
        {
            double gg = Dot(_g, _g);
            switch (_type)
            {
                case OptimizerType.TrustRegion:
                    Move(_g, -Math.Min(_x.TrustRegionRadius / Math.Sqrt(gg), lr));
                    break;
                case OptimizerType.ConjugateGradient:
                    double beta = _scalar > 0 ? gg / _scalar : 0;
                    for (int i = 0; i < _n; i++) _m[i] = beta * _m[i] - _g[i];
                    if (Dot(_m, _g) >= 0) for (int i = 0; i < _n; i++) _m[i] = -_g[i];
                    Move(_m, lr);
                    _scalar = gg;
                    break;
                case OptimizerType.HypergradientSGD:
                    _scalar += _x.HyperLr * Dot(_g, _m);
                    Move(_g, -(lr + _scalar));
                    Array.Copy(_g, _m, _n);
                    break;
                case OptimizerType.DAdaptationSGD:
                    double gamma = _scalar * lr;
                    for (int i = 0; i < _n; i++) _m[i] += gamma * _g[i];
                    _sum += gamma * gamma * gg;
                    double estimate = Dot(_m, _m) / Math.Sqrt(_sum);
                    _scalar = Math.Max(_scalar, Math.Min(estimate, _scalar * _x.DGrowthRate));
                    Move(_g, -_scalar * lr);
                    break;
                case OptimizerType.LBFGS:
                    if (_lastW is { } lastW && _lastG is { } lastG)
                    {
                        var pair = (S: _w.Zip(lastW, (a, b) => a - b).ToArray(), Y: _g.Zip(lastG, (a, b) => a - b).ToArray());
                        if (Dot(pair.S, pair.Y) > 1e-10) _pairs.Add(pair);
                        else if (_pairs.Count == _x.LbfgsMemorySize) RejectedWithFullHistory++;
                        if (_pairs.Count > _x.LbfgsMemorySize) _pairs.RemoveAt(0);
                    }
                    _lastW = (double[])_w.Clone();
                    _lastG = (double[])_g.Clone();
                    Move(TwoLoop((double[])_g.Clone()), -lr);
                    break;
            }
        }

        // Nocedal and Wright, Algorithm 7.4.
        private double[] TwoLoop(double[] q)
        {
            var alpha = new double[_pairs.Count];
            for (int k = _pairs.Count - 1; k >= 0; k--)
            {
                var (s, y) = _pairs[k];
                alpha[k] = Dot(s, q) / Dot(s, y);
                for (int i = 0; i < _n; i++) q[i] -= alpha[k] * y[i];
            }
            if (_pairs.Count > 0)
            {
                var (s, y) = _pairs[_pairs.Count - 1];
                double scale = Dot(s, y) / Dot(y, y);
                for (int i = 0; i < _n; i++) q[i] *= scale;
            }
            for (int k = 0; k < _pairs.Count; k++)
            {
                var (s, y) = _pairs[k];
                double b = Dot(y, q) / Dot(s, y);
                for (int i = 0; i < _n; i++) q[i] += (alpha[k] - b) * s[i];
            }
            return q;
        }

        private void Move(double[] direction, double rate)
        {
            for (int i = 0; i < _n; i++) _w[i] += rate * direction[i];
        }

        private double[] ScheduleFree(int steps)
        {
            var z = (double[])Init.Clone();
            for (int t = 1; t <= steps; t++)
            {
                double lr = Rate.GetLr(t), share = lr * lr / (_sum + lr * lr);
                _sum += lr * lr;
                for (int i = 0; i < _n; i++)
                {
                    double y = (1.0 - _x.SfBeta) * z[i] + (double)_x.SfBeta * _w[i];
                    z[i] -= lr * 2 * Curvature[i] * y;
                    _w[i] = (1 - share) * _w[i] + share * z[i];
                }
            }
            return _w;
        }
    }
}

/// <summary>
/// A plan compiled from one batch replays the next: the fused softmax cross-entropy must be comparable between the two,
/// and must use the labels of the batch it is run on, including rows without a label.
/// </summary>
public class SoftmaxCrossEntropyReplayTests
{
    private const int Rows = 5, Features = 4, Classes = 3;

    private static Tensor<float> Values(int rows, int cols, int seed)
    {
        var random = new Random(seed);
        var values = new float[rows * cols];
        for (int i = 0; i < values.Length; i++) values[i] = (float)(random.NextDouble() * 2 - 1);
        return new Tensor<float>(values, new[] { rows, cols });
    }

    // One-hot rows; a label of -1 leaves the row empty, so it counts neither in the sum nor in the mean.
    private static Tensor<float> Labels(params int[] labels)
    {
        var values = new float[labels.Length * Classes];
        for (int r = 0; r < labels.Length; r++)
            if (labels[r] >= 0) values[r * Classes + labels[r]] = 1f;
        return new Tensor<float>(values, new[] { labels.Length, Classes });
    }

    [Fact]
    public void EachReplay_UsesTheLabelsOfItsOwnBatch()
    {
        var engine = new CpuEngine();
        var weight = Values(Features, Classes, 1);
        var parameters = new[] { weight };
        var x = Values(Rows, Features, 2);
        var target = Labels(0, 1, 2, 0, 1);
        Tensor<float> Objective() => engine.TensorSoftmaxCrossEntropy(engine.TensorMatMul(x, weight), target);

        using var recording = ClosureObjectiveGuard<float>.BeginRecording();
        ICompiledTrainingPlan<float> compiled;
        using (var scope = GraphMode.EnableTraining(parameters))
            compiled = scope.CompileTraining(parameters, Objective());
        using var plan = (CompiledTrainingPlan<float>)compiled;
        var guard = ClosureObjectiveGuard<float>.TakeRecorded(out var reason);
        Assert.True(guard is not null, reason);
        if (guard is null) return;
        guard.AttachTo(plan);

        var batches = new[] { new[] { 0, 1, 2, 0, 1 }, new[] { 2, -1, 0, 1, 1 }, new[] { -1, -1, 2, -1, 0 }, new[] { -1, -1, -1, -1, -1 } };
        for (int step = 0; step < batches.Length; step++)
        {
            x = Values(Rows, Features, 10 + step);
            target = Labels(batches[step]);
            Assert.True(guard.TryRebind(Objective, parameters, out _) == ClosureGuardResult.Matched, guard.LastReason);
            float loss = plan.Step().ToArray()[0];
            var gradient = plan.Gradients[0].ToArray();

            using var tape = new GradientTape<float>();
            var eagerLoss = Objective();
            var eager = tape.ComputeGradients(eagerLoss, parameters)[weight].ToArray();
            Assert.Equal(eagerLoss.ToArray()[0], loss, 5);
            Assert.Equal(eager.Length, gradient.Length);
            for (int i = 0; i < eager.Length; i++) Assert.Equal(eager[i], gradient[i], 5);
        }
    }
}
