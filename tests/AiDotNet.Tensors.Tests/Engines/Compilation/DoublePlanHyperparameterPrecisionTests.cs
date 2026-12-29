using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

/// <summary>
/// A double plan updates in double, so it must use the hyperparameters exactly as the caller configured them.
/// ConfigureOptimizer used to take them as float: a double model trained with lr = 1e-4, betas 0.9 / 0.999 and
/// eps = 1e-8 (none representable in float) drifted from the same update computed in double by the rounding of every
/// one of them, and a checkpoint stored the rounded values. These run the plan against a double reference that uses
/// the unrounded values; the tolerance is double precision, far below what float rounding moves.
/// </summary>
[Collection("DirectGpuSerial")]
public class DoublePlanHyperparameterPrecisionTests
{
    private const double Lr = 1e-4, B1 = 0.9, B2 = 0.999, Eps = 1e-8, Wd = 0.01;
    private const int Steps = 5;
    private const double Tolerance = 1e-15;

    private static readonly double[] Init = { 0.9, -0.4, 1.7, -2.3, 0.05, 0.6, -1.1, 0.3, 2.2, -0.7, 0.45 };

    // f(w) = sum(w^2), so the gradient is 2w, evaluated before each step as the plan's backward does.
    private static double[] Reference(OptimizerType type)
    {
        var w = (double[])Init.Clone();
        var m = new double[w.Length];
        var v = new double[w.Length];
        for (int t = 1; t <= Steps; t++)
        {
            double bc1 = 1 - Math.Pow(B1, t);
            double bc2 = 1 - Math.Pow(B2, t);
            for (int i = 0; i < w.Length; i++)
            {
                double g = 2 * w[i];
                if (type == OptimizerType.SGD)
                {
                    w[i] -= Lr * g;
                    continue;
                }
                if (type == OptimizerType.AdamW) w[i] -= Lr * Wd * w[i];
                m[i] = B1 * m[i] + (1 - B1) * g;
                v[i] = B2 * v[i] + (1 - B2) * g * g;
                w[i] -= Lr * (m[i] / bc1) / (Math.Sqrt(v[i] / bc2) + Eps);
            }
        }
        return w;
    }

    private static (Tensor<double> Weight, ICompiledTrainingPlan<double> Plan) Compile()
    {
        var engine = new CpuEngine();
        var weight = new Tensor<double>(new[] { Init.Length });
        for (int i = 0; i < Init.Length; i++) weight[i] = Init[i];
        using var scope = GraphMode.Enable();
        engine.ReduceSum(engine.TensorMultiply(weight, weight), null);
        return (weight, scope.CompileTraining(new[] { weight }));
    }

    private static void Configure(ICompiledTrainingPlan<double> plan, OptimizerType type) =>
        plan.ConfigureOptimizer(type, Lr, B1, B2, Eps, type == OptimizerType.AdamW ? Wd : 0);

    [Theory]
    [InlineData(OptimizerType.SGD)]
    [InlineData(OptimizerType.Adam)]
    [InlineData(OptimizerType.AdamW)]
    public void A_double_plan_updates_with_the_exact_hyperparameters(OptimizerType type)
    {
        var expected = Reference(type);
        var (weight, plan) = Compile();
        using (plan)
        {
            Configure(plan, type);
            for (int s = 0; s < Steps; s++) plan.Step();
        }

        for (int i = 0; i < Init.Length; i++)
            Assert.True(Math.Abs(expected[i] - weight[i]) <= Tolerance,
                $"{type}: w[{i}] expected {expected[i]:R}, got {weight[i]:R} (float-rounded hyperparameters move it ~1e-9)");
    }

    [Fact]
    public void Exported_optimizer_state_keeps_the_exact_hyperparameters()
    {
        var (_, plan) = Compile();
        using (plan)
        {
            Configure(plan, OptimizerType.AdamW);
            plan.Step();
            var checkpoint = Assert.IsType<CompiledTrainingPlan<double>>(plan).CaptureFusedOptimizerCheckpoint();
            Assert.NotNull(checkpoint);
            Assert.Equal(B1, checkpoint!.Beta1);
            Assert.Equal(B2, checkpoint.Beta2);
            Assert.Equal(Eps, checkpoint.Epsilon);
            Assert.Equal(Wd, checkpoint.WeightDecay);

            // The round trip through the exported bytes keeps them too.
            plan.ImportOptimizerState(plan.ExportOptimizerState() ?? throw new InvalidOperationException("no state"));
            var restored = Assert.IsType<CompiledTrainingPlan<double>>(plan).CaptureFusedOptimizerCheckpoint();
            Assert.NotNull(restored);
            Assert.Equal(B1, restored!.Beta1);
            Assert.Equal(Eps, restored.Epsilon);
            Assert.Equal(Wd, restored.WeightDecay);
        }
    }

    [Fact]
    public void Optimizer_state_exported_with_float_hyperparameters_still_imports()
    {
        var (_, plan) = Compile();
        using (plan)
        {
            Configure(plan, OptimizerType.Adam);
            plan.Step();
            byte[] current = plan.ExportOptimizerState() ?? throw new InvalidOperationException("no state");

            plan.ImportOptimizerState(ToVersion3(current, groupWeightDecays: null));
            var restored = Assert.IsType<CompiledTrainingPlan<double>>(plan).CaptureFusedOptimizerCheckpoint();
            Assert.NotNull(restored);
            Assert.Equal((double)(float)B1, restored!.Beta1);
            Assert.Equal((double)(float)Eps, restored.Epsilon);
            Assert.Equal(1, restored.OptimizerStep);
        }
    }

    [Fact]
    public void Grouped_optimizer_state_exported_with_float_weight_decays_still_imports()
    {
        double[] groupDecays = { 0.01, 0.025 };
        var engine = new CpuEngine();
        var a = new Tensor<double>(new[] { 3 });
        var b = new Tensor<double>(new[] { 2 });
        for (int i = 0; i < 3; i++) a[i] = Init[i];
        for (int i = 0; i < 2; i++) b[i] = Init[3 + i];
        ICompiledTrainingPlan<double> plan;
        using (var scope = GraphMode.Enable())
        {
            engine.TensorAdd(engine.ReduceSum(engine.TensorMultiply(a, a), null),
                engine.ReduceSum(engine.TensorMultiply(b, b), null));
            plan = scope.CompileTraining(new[] { a, b });
        }
        using (plan)
        {
            plan.ConfigureOptimizerGrouped(OptimizerType.AdamW, null,
                new[] { LrSchedule.Constant(Lr), LrSchedule.Constant(Lr) }, new[] { 0, 1 }, B1, B2, Eps, Wd,
                groupDecays);
            plan.Step();
            byte[] current = plan.ExportOptimizerState() ?? throw new InvalidOperationException("no state");

            plan.ImportOptimizerState(ToVersion3(current, groupDecays));
            var restored = Assert.IsType<CompiledTrainingPlan<double>>(plan).CaptureFusedOptimizerCheckpoint();
            Assert.NotNull(restored);
            Assert.True(restored!.IsGrouped);
            Assert.Equal((double)(float)B1, restored.Beta1);
            Assert.Equal((double)(float)Wd, restored.WeightDecay);
            Assert.Equal(new[] { (double)(float)groupDecays[0], (double)(float)groupDecays[1] }, restored.GroupWeightDecays);
        }
    }

    [Fact]
    public void Optimizer_state_exported_before_the_velocity_flag_still_imports()
    {
        var (_, plan) = Compile();
        using (plan)
        {
            Configure(plan, OptimizerType.Adam);
            plan.Step();
            var typed = Assert.IsType<CompiledTrainingPlan<double>>(plan);
            var saved = typed.CaptureFusedOptimizerCheckpoint() ?? throw new InvalidOperationException("no checkpoint");
            byte[] current = plan.ExportOptimizerState() ?? throw new InvalidOperationException("no state");

            // Version 4 is the current layout without the velocity flag. Reading the flag from it would take the first
            // byte of the LR-schedule count, so the import would fail or restore the wrong schedules.
            plan.ImportOptimizerState(WithoutVelocityFlag(current, version: 4));
            var restored = typed.CaptureFusedOptimizerCheckpoint() ?? throw new InvalidOperationException("no checkpoint");
            Assert.Equal(B1, restored.Beta1);
            Assert.Equal(Eps, restored.Epsilon);
            Assert.Equal(1, restored.OptimizerStep);
            Assert.False(restored.Extras.VelocityIncludesLearningRate);
            Assert.Equal(saved.Schedules.Length, restored.Schedules.Length);
            for (int k = 0; k < saved.Schedules.Length; k++)
            {
                Assert.Equal(saved.Schedules[k].Kind, restored.Schedules[k].Kind);
                Assert.Equal(saved.Schedules[k].Doubles, restored.Schedules[k].Doubles);
                Assert.Equal(saved.Schedules[k].Ints, restored.Schedules[k].Ints);
            }
            Assert.Equal(saved.Parameters.Length, restored.Parameters.Length);
        }
    }

    /// <summary>
    /// Offset of MaxGradValue in a version 8 export (immediately after MaxGradNorm).
    /// </summary>
    private const int MaxGradValueOffset = 4 + 4 + 1 + 4 + 1 + 4 + (4 * 8) + 4 + 4 + 4 + 8;

    /// <summary>
    /// Offset of the VelocityIncludesLearningRate flag in a version 5–7 export (without v8 MaxGradValue):
    /// magic, version, hasCheckpoint (bool), type, grouped (bool), step, four double hyperparameters, moment
    /// storage, int8 block, int8 minimum length, max grad norm (double), then the extras: 17 floats, Nesterov (bool),
    /// FTRL beta, L-BFGS memory (int), trust radius, ADMM rho, LAMB clip, LAMB / decoupled / AMSGrad switches
    /// (3 bools), two nullable doubles (bool + double each).
    /// </summary>
    private const int VelocityFlagOffset = MaxGradValueOffset
        + (17 * 4) + 1 + 4 + 4 + 4 + 4 + 4 + 3 + (2 * 9);

    /// <summary>
    /// Transcodes a current (version 8) export into pre-velocity-flag version <paramref name="version"/> (4),
    /// removing the v8 grad-value-clip / RMSprop fields, the v6 enrollment fields (fixed-domain marker,
    /// per-parameter accepted-update ages, L-BFGS presence byte), and the v5 velocity flag.
    /// </summary>
    private static byte[] WithoutVelocityFlag(byte[] current, int version)
    {
        Assert.Equal(8, BitConverter.ToInt32(current, 4));
        Assert.True(current[VelocityFlagOffset + sizeof(double)] <= 1, "the byte at the velocity-flag offset is not a bool");

        using var input = new System.IO.MemoryStream(current, writable: false);
        using var reader = new System.IO.BinaryReader(input);
        using var output = new System.IO.MemoryStream(current.Length);
        using var writer = new System.IO.BinaryWriter(output);

        // Copy everything before MaxGradValue, stamping the requested legacy version at offset 4.
        byte[] prefix = reader.ReadBytes(MaxGradValueOffset);
        BitConverter.GetBytes(version).CopyTo(prefix, 4);
        writer.Write(prefix);

        // Consume and drop v8 MaxGradValue (double), then copy extras up to VelocityIncludesLearningRate.
        _ = reader.ReadDouble();
        writer.Write(reader.ReadBytes(VelocityFlagOffset - MaxGradValueOffset));

        // Consume and drop v5 VelocityIncludesLearningRate plus v8 InitialMeanSquare, EpsilonInsideRoot, HasExplicitMomentum.
        _ = reader.ReadByte();
        _ = reader.ReadSingle();
        _ = reader.ReadByte();
        _ = reader.ReadByte();

        static void CopyLengthPrefixedSection(System.IO.BinaryReader src, System.IO.BinaryWriter dst, int elemBytes)
        {
            int len = src.ReadInt32();
            dst.Write(len);
            if (len > 0) dst.Write(src.ReadBytes(checked(len * elemBytes)));
        }

        // Copy LR schedules.
        int scheduleCount = reader.ReadInt32();
        writer.Write(scheduleCount);
        for (int i = 0; i < scheduleCount; i++)
        {
            writer.Write(reader.ReadInt32()); // Kind
            CopyLengthPrefixedSection(reader, writer, sizeof(double));
            CopyLengthPrefixedSection(reader, writer, sizeof(int));
        }

        // Copy ParamToGroup, GroupOptimizerTypes, GroupWeightDecays, and Scalars (5 floats).
        CopyLengthPrefixedSection(reader, writer, sizeof(int));
        CopyLengthPrefixedSection(reader, writer, sizeof(int));
        CopyLengthPrefixedSection(reader, writer, sizeof(double));
        writer.Write(reader.ReadBytes(5 * sizeof(float)));

        // Consume and drop v6 FixedActiveDomain (-1 for uncoupled optimizers).
        Assert.Equal(-1, reader.ReadInt32());

        // Copy parameter states while stripping each parameter's v6 AcceptedUpdates int64.
        int paramCount = reader.ReadInt32();
        writer.Write(paramCount);
        for (int p = 0; p < paramCount; p++)
        {
            _ = reader.ReadInt64(); // AcceptedUpdates
            CopyLengthPrefixedSection(reader, writer, sizeof(float));  // MFloat
            CopyLengthPrefixedSection(reader, writer, sizeof(float));  // VFloat
            CopyLengthPrefixedSection(reader, writer, sizeof(float));  // VMaxFloat
            CopyLengthPrefixedSection(reader, writer, sizeof(double)); // MDouble
            CopyLengthPrefixedSection(reader, writer, sizeof(double)); // VDouble
            CopyLengthPrefixedSection(reader, writer, sizeof(double)); // VMaxDouble
            CopyLengthPrefixedSection(reader, writer, sizeof(ushort)); // MBFloat16
            CopyLengthPrefixedSection(reader, writer, sizeof(ushort)); // VBFloat16
            CopyLengthPrefixedSection(reader, writer, 1);              // MQuantized
            CopyLengthPrefixedSection(reader, writer, 1);              // VQuantized
            CopyLengthPrefixedSection(reader, writer, sizeof(double)); // MScales
            CopyLengthPrefixedSection(reader, writer, sizeof(double)); // VScales
        }

        // Consume and drop v6 L-BFGS history presence byte (0 for non-LBFGS).
        Assert.Equal(0, reader.ReadByte());
        Assert.Equal(current.Length, input.Position);
        writer.Flush();
        return output.ToArray();
    }

    /// <summary>
    /// Transcodes a current (version 5) optimizer-state export into version 3, which wrote beta1, beta2, epsilon and
    /// weight decay, and the per-group weight decays, as float, and had no velocity flag. The four values follow magic,
    /// version, hasCheckpoint (bool), type (int), grouped (bool) and step (int). The group decays are the
    /// length-prefixed array holding <paramref name="groupWeightDecays"/>, located by its exact bytes; null leaves the -1
    /// marker, which both layouts share.
    /// </summary>
    private static byte[] ToVersion3(byte[] export, double[]? groupWeightDecays)
    {
        const int at = 4 + 4 + 1 + 4 + 1 + 4;
        byte[] current = WithoutVelocityFlag(export, version: 4);
        var legacy = new System.Collections.Generic.List<byte>(current.Length);
        legacy.AddRange(new ArraySegment<byte>(current, 0, at));
        for (int b = 0; b < 4; b++) legacy[4 + b] = BitConverter.GetBytes(3)[b];
        for (int k = 0; k < 4; k++)
            legacy.AddRange(BitConverter.GetBytes((float)BitConverter.ToDouble(current, at + (k * sizeof(double)))));
        int rest = at + (4 * sizeof(double));
        if (groupWeightDecays is null)
        {
            legacy.AddRange(new ArraySegment<byte>(current, rest, current.Length - rest));
            return legacy.ToArray();
        }

        var pattern = new System.Collections.Generic.List<byte>(BitConverter.GetBytes(groupWeightDecays.Length));
        foreach (double wd in groupWeightDecays) pattern.AddRange(BitConverter.GetBytes(wd));
        int found = -1;
        for (int i = rest; i <= current.Length - pattern.Count && found < 0; i++)
        {
            int j = 0;
            while (j < pattern.Count && current[i + j] == pattern[j]) j++;
            if (j == pattern.Count) found = i;
        }
        Assert.True(found >= 0, "the export does not contain the configured group weight decays");
        legacy.AddRange(new ArraySegment<byte>(current, rest, found - rest));
        legacy.AddRange(BitConverter.GetBytes(groupWeightDecays.Length));
        foreach (double wd in groupWeightDecays) legacy.AddRange(BitConverter.GetBytes((float)wd));
        int after = found + pattern.Count;
        legacy.AddRange(new ArraySegment<byte>(current, after, current.Length - after));
        return legacy.ToArray();
    }
}