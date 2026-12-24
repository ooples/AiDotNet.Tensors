using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation.Serialization;

/// <summary>
/// Replays a compiled step through the engine by calling the engine method
/// directly (not via a closure). Under GraphMode the engine records a
/// LazyNode, which is exactly what the training plan compiler needs to
/// build the backward pass. Used by <see cref="TrainingPlanReader"/>.
/// </summary>
internal static class OpReplay
{
    /// <summary>
    /// Calls the engine method that corresponds to <paramref name="opType"/>,
    /// using the deserialized <paramref name="inputs"/> and
    /// <paramref name="savedState"/>. Under active GraphMode the engine
    /// records a LazyNode. Returns the output tensor (lazy or eager) so
    /// the caller can wire it as input to subsequent ops.
    /// </summary>
    internal static Tensor<T>? ReplayThroughEngine<T>(
        IEngine engine,
        OpType opType,
        string opName,
        Tensor<T>[] inputs,
        object[]? savedState,
        int[]? outputShape = null)
    {
        return opType switch
        {
            OpType.StopGradient => ReplayStopGradient(engine, inputs),
            OpType.TensorAddInPlace => ReplayAddInPlace(engine, inputs),
            // ── Parameterless unary ─────────────────────────────────
            OpType.Sigmoid       => engine.Sigmoid(inputs[0]),
            OpType.Tanh          => engine.Tanh(inputs[0]),
            OpType.ReLU          => engine.ReLU(inputs[0]),
            OpType.GELU          => engine.GELU(inputs[0]),
            OpType.Swish         => engine.Swish(inputs[0]),
            OpType.Mish          => engine.Mish(inputs[0]),
            OpType.Softplus      => engine.Softplus(inputs[0]),
            OpType.TensorExp     => engine.TensorExp(inputs[0]),
            OpType.TensorLog     => engine.TensorLog(inputs[0]),
            OpType.TensorSqrt    => engine.TensorSqrt(inputs[0]),
            OpType.TensorAbs     => engine.TensorAbs(inputs[0]),
            OpType.TensorNegate  => engine.TensorNegate(inputs[0]),
            OpType.TensorTranspose => engine.TensorTranspose(inputs[0]),
            OpType.Floor         => engine.TensorFloor(inputs[0]),
            OpType.Ceiling       => engine.TensorCeiling(inputs[0]),
            OpType.Round         => engine.TensorRound(inputs[0]),
            OpType.Sin           => engine.TensorSin(inputs[0]),
            OpType.Cos           => engine.TensorCos(inputs[0]),

            // ── Metadata views ─────────────────────────────────────────
            OpType.Expand        => ReplayExpand(inputs, outputShape),
            OpType.Reshape       => ReplayReshape(engine, inputs, savedState, outputShape),
            OpType.GlaScan       => ReplayGlaScan(engine, inputs, savedState),

            // ── Parameterless binary ────────────────────────────────
            OpType.TensorAdd      => engine.TensorAdd(inputs[0], inputs[1]),
            OpType.TensorSubtract => engine.TensorSubtract(inputs[0], inputs[1]),
            OpType.TensorMultiply => engine.TensorMultiply(inputs[0], inputs[1]),
            OpType.TensorDivide   => engine.TensorDivide(inputs[0], inputs[1]),
            OpType.TensorMax      => engine.TensorMax(inputs[0], inputs[1]),
            OpType.TensorMatMul   => engine.TensorMatMul(inputs[0], inputs[1]),

            // ── Broadcast binary ────────────────────────────────────
            OpType.TensorBroadcastAdd      => engine.TensorAdd(inputs[0], inputs[1]),
            OpType.TensorBroadcastSubtract => engine.TensorSubtract(inputs[0], inputs[1]),
            OpType.TensorBroadcastMultiply => engine.TensorMultiply(inputs[0], inputs[1]),
            OpType.TensorBroadcastDivide => engine.TensorDivide(inputs[0], inputs[1]),
            OpType.RBFKernel => inputs.Length == 3
                ? engine.RBFKernel(inputs[0], inputs[1], inputs[2])
                : throw new InvalidDataException("RBFKernel replay requires input, centers and epsilons."),
            OpType.TensorCDist => inputs.Length == 2
                ? engine.TensorCDist(inputs[0], inputs[1], OpSerializationRegistry<T>.ReadCDistOrder(savedState))
                : throw new InvalidDataException("TensorCDist replay requires exactly two inputs."),
            OpType.TensorMultiplyScalar => inputs.Length == 1 && savedState is { Length: 1 } && savedState[0] is T scalar
                ? engine.TensorMultiplyScalar(inputs[0], scalar)
                : throw new InvalidDataException("TensorMultiplyScalar replay requires one input and its saved scalar."),

            // ── Batch MatMul ────────────────────────────────────────
            OpType.BatchMatMul => engine.TensorBatchMatMul(inputs[0], inputs[1]),

            // ── Parameterized activations ───────────────────────────
            OpType.ELU => engine.ELU(inputs[0],
                savedState is { Length: > 0 } && savedState[0] is double d ? d : 1.0),
            OpType.LeakyReLU => ReplayLeakyReLU(engine, inputs[0], savedState),

            // ── Reduce family ───────────────────────────────────────
            OpType.ReduceSum => engine.ReduceSum(inputs[0],
                savedState is { Length: > 0 } && savedState[0] is int axis ? new[] { axis }
                : savedState is { Length: > 0 } && savedState[0] is int[] axArr ? axArr
                : null),
            OpType.Softmax => engine.Softmax(inputs[0],
                savedState is { Length: > 0 } && savedState[0] is int a ? a : -1),
            OpType.Mean => ReplayMean(engine, inputs[0], savedState),

            // ── Conv family ─────────────────────────────────────────
            OpType.Conv2D => engine.Conv2D(inputs[0], inputs[1],
                savedState is { Length: > 0 } && savedState[0] is int[] s && s.Length > 0 ? s[0] : 1,
                savedState is { Length: > 1 } && savedState[1] is int[] p && p.Length > 0 ? p[0] : 0,
                savedState is { Length: > 2 } && savedState[2] is int[] dd && dd.Length > 0 ? dd[0] : 1),
            OpType.MaxPool2D => engine.MaxPool2D(inputs[0],
                savedState is { Length: > 0 } && savedState[0] is int[] ps && ps.Length > 0 ? ps[0] : 2,
                savedState is { Length: > 1 } && savedState[1] is int[] st && st.Length > 0 ? st[0] :
                    (savedState is { Length: > 0 } && savedState[0] is int[] ps2 && ps2.Length > 0 ? ps2[0] : 2)),
            OpType.AvgPool2D => engine.AvgPool2D(inputs[0],
                savedState is { Length: > 0 } && savedState[0] is int[] aps && aps.Length > 0 ? aps[0] : 2,
                savedState is { Length: > 1 } && savedState[1] is int[] ast && ast.Length > 0 ? ast[0] :
                    (savedState is { Length: > 0 } && savedState[0] is int[] aps2 && aps2.Length > 0 ? aps2[0] : 2)),

            // ── Normalization ───────────────────────────────────────
            OpType.BatchNorm => engine.BatchNorm(inputs[0], inputs[1], inputs[2],
                savedState is { Length: > 2 } && savedState[2] is double be ? be : 1e-5, out _, out _),
            OpType.LayerNorm => engine.LayerNorm(inputs[0], inputs[1], inputs[2],
                savedState is { Length: > 2 } && savedState[2] is double le ? le : 1e-5, out _, out _),
            OpType.TensorWeightNorm => engine.TensorWeightNorm(
                inputs[0],
                inputs[1],
                savedState is { Length: > 0 } && savedState[0] is double wne ? wne : 1e-24),
            OpType.RMSNorm => engine.RMSNorm(inputs[0], inputs[1],
                savedState is { Length: > 1 } && savedState[1] is double re1
                    ? re1
                    : (savedState is { Length: > 0 } && savedState[0] is double re0 ? re0 : 1e-5), out _),
            OpType.FusedRmsNormResidual => engine.RMSNorm(
                engine.TensorAdd(inputs[0], inputs[1]),
                inputs[2],
                savedState is { Length: > 1 } && savedState[1] is double fre1
                    ? fre1
                    : (savedState is { Length: > 0 } && savedState[0] is double fre0 ? fre0 : 1e-5), out _),
            OpType.FusedLayerNormResidual => engine.LayerNorm(
                engine.TensorAdd(inputs[0], inputs[1]),
                inputs[2],
                inputs[3],
                savedState is { Length: > 0 } && savedState[0] is double flne ? flne : 1e-5, out _, out _),
            OpType.FusedSwiGlu => engine.TensorMultiply(engine.Swish(inputs[0]), inputs[1]),
            OpType.FusedGeGlu => engine.TensorMultiply(engine.GELU(inputs[0]), inputs[1]),
            OpType.FusedAddActivation => ReplayAddActivation(engine, inputs, savedState, trailing1D: false),
            OpType.FusedBiasActivation => ReplayAddActivation(engine, inputs, savedState, trailing1D: true),
            OpType.FusedElementwiseChain => ReplayElementwiseChain(engine, inputs, savedState),

            // ── Attention ───────────────────────────────────────────
            // Matches RebuildAttention: scale comes from savedState[0] (nullable
            // double; null means "recompute from d_k"). Mask is not serialized
            // through the current SavedStateSerializer tag set — plans with
            // explicit masks load back with mask=null; see RebuildAttention for
            // the full rationale. Attention weights out-param is discarded —
            // only re-materialized under eager replay if a consumer explicitly
            // records it, which the training replay path does not.
            OpType.ScaledDotProductAttention => engine.ScaledDotProductAttention(
                inputs[0], inputs[1], inputs[2],
                mask: null,
                scale: savedState is { Length: > 0 } && savedState[0] is double attnScale ? attnScale : null,
                attentionWeights: out _),

            // ── FusedLinear: input @ weight (+ bias) ────────────────
            OpType.FusedLinear => ReplayFusedLinear(engine, inputs),

            // ── Loss ────────────────────────────────────────────────
            OpType.CrossEntropyLoss => engine.TensorCrossEntropyLoss(inputs[0], inputs[1]),

            // ── Indexed ops: savedState is { indices, axis } ────────
            OpType.TensorScatter => engine.TensorScatter(inputs[0], SavedIndices(savedState, opName), inputs[1],
                SavedAxis(savedState, opName)),
            OpType.TensorIndexSelect => engine.TensorIndexSelect(inputs[0], SavedIndices(savedState, opName),
                SavedAxis(savedState, opName)),

            _ => throw new NotSupportedException(
                $"OpType {opType} ('{opName}') is not supported for training plan replay."),
        };
    }

    private static Tensor<T> ReplayStopGradient<T>(IEngine engine, Tensor<T>[] inputs)
    {
        if (inputs.Length != 1)
            throw new InvalidDataException($"StopGradient replay requires exactly 1 input, got {inputs.Length}.");
        return engine.StopGradient(inputs[0]);
    }

    private static Tensor<T> ReplayAddInPlace<T>(IEngine engine, Tensor<T>[] inputs)
    {
        if (inputs.Length != 2)
            throw new InvalidDataException($"TensorAddInPlace replay requires exactly 2 inputs, got {inputs.Length}.");
        engine.TensorAddInPlace(inputs[0], inputs[1]);
        return inputs[0];
    }

    private static Tensor<int> SavedIndices(object[]? savedState, string opName) =>
        savedState is { Length: > 1 } && savedState[0] is Tensor<int> indices ? indices
        : throw new System.IO.InvalidDataException($"Training plan op '{opName}' has no saved index tensor. The plan file is corrupt.");

    private static int SavedAxis(object[]? savedState, string opName) =>
        savedState is { Length: > 1 } && savedState[1] is int axis ? axis
        : throw new System.IO.InvalidDataException($"Training plan op '{opName}' has no saved axis. The plan file is corrupt.");

    private static Tensor<T> ReplayLeakyReLU<T>(IEngine engine, Tensor<T> input, object[]? savedState)
    {
        // Alpha is serialized as double (T-erased). Convert back to T via the
        // numeric-ops registry so T=float, double, Half, etc. all round-trip
        // correctly. `default(T)` would collapse LeakyReLU to plain ReLU for
        // numeric types — matches the gap that RebuildLeakyReLU was fixing.
        double alphaDouble = savedState is { Length: > 0 } && savedState[0] is double d ? d : 0.01;
        var alpha = MathHelper.GetNumericOperations<T>().FromDouble(alphaDouble);
        return engine.LeakyReLU(input, alpha);
    }

    private static Tensor<T> ReplayExpand<T>(Tensor<T>[] inputs, int[]? outputShape)
    {
        if (inputs.Length != 1)
            throw new InvalidDataException(
                $"Expand replay requires exactly 1 input, got {inputs.Length}.");
        if (outputShape is null)
            throw new InvalidDataException(
                "Expand replay requires the serialized output shape.");
        return inputs[0].ExpandTo(outputShape);
    }

    private static Tensor<T> ReplayReshape<T>(IEngine engine, Tensor<T>[] inputs, object[]? savedState, int[]? outputShape)
    {
        if (inputs.Length != 1)
            throw new InvalidDataException($"Reshape replay requires 1 input, got {inputs.Length}.");
        var shape = outputShape ?? (savedState is { Length: > 0 } && savedState[0] is int[] s ? s : null);
        if (shape is null)
            throw new InvalidDataException("Reshape replay requires output shape.");
        return engine.Reshape(inputs[0], shape);
    }

    private static Tensor<T> ReplayGlaScan<T>(IEngine engine, Tensor<T>[] inputs, object[]? savedState)
    {
        if (inputs.Length != 4)
            throw new InvalidDataException($"GlaScan replay requires 4 inputs, got {inputs.Length}.");
        if (savedState is not { Length: > 0 } || savedState[0] is not int numHeads || numHeads < 1)
            throw new InvalidDataException("GlaScan replay requires positive int numHeads.");
        return engine.GlaScanForward(inputs[0], inputs[1], inputs[2], inputs[3], numHeads);
    }

    private static Tensor<T> ReplayMean<T>(IEngine engine, Tensor<T> input, object[]? savedState)
    {
        // Parallels RebuildMean: null-axes maps to a scalar TensorMean, wrapped
        // in a rank-0 tensor so downstream consumers see a Tensor<T> regardless
        // of the reduction shape.
        int[]? axes = savedState is { Length: > 0 } && savedState[0] is int axis ? new[] { axis }
                    : savedState is { Length: > 0 } && savedState[0] is int[] axArr ? axArr
                    : null;
        bool keepDims = savedState is { Length: > 1 } && savedState[1] is bool kd && kd;
        if (axes is null)
        {
            var scalar = new Tensor<T>(new[] { 1 });
            using var scalarKeep1 = new KeepAliveScope(scalar);
            scalar.AsWritableSpanUnmarked()[0] = engine.TensorMean(input);
            return scalar;
        }
        return engine.ReduceMean(input, axes, keepDims);
    }

    private static Tensor<T> ReplayAddActivation<T>(IEngine engine, Tensor<T>[] inputs, object[]? savedState, bool trailing1D)
    {
        if (inputs.Length != 2)
            throw new InvalidDataException($"AddActivation replay requires 2 inputs, got {inputs.Length}.");
        var kind = savedState is { Length: > 0 } && savedState[0] is FusedActivationType fat
            ? fat switch
            {
                FusedActivationType.ReLU => GeneratedKernels.CompiledFusedKernels.RowActivationKind.ReLU,
                FusedActivationType.GELU => GeneratedKernels.CompiledFusedKernels.RowActivationKind.GELU,
                FusedActivationType.Swish => GeneratedKernels.CompiledFusedKernels.RowActivationKind.Swish,
                FusedActivationType.Sigmoid => GeneratedKernels.CompiledFusedKernels.RowActivationKind.Sigmoid,
                FusedActivationType.Tanh => GeneratedKernels.CompiledFusedKernels.RowActivationKind.Tanh,
                _ => GeneratedKernels.CompiledFusedKernels.RowActivationKind.None,
            }
            : (GeneratedKernels.CompiledFusedKernels.RowActivationKind)(savedState is { Length: > 0 } && savedState[0] is int ak ? ak : 0);
        Tensor<T> sum;
        if (trailing1D)
        {
            sum = new Tensor<T>(inputs[0]._shape);
            engine.TensorBroadcastAddInto(sum, inputs[0], inputs[1]);
        }
        else
        {
            sum = engine.TensorAdd(inputs[0], inputs[1]);
        }
        return kind switch
        {
            GeneratedKernels.CompiledFusedKernels.RowActivationKind.ReLU => engine.ReLU(sum),
            GeneratedKernels.CompiledFusedKernels.RowActivationKind.GELU => engine.GELU(sum),
            GeneratedKernels.CompiledFusedKernels.RowActivationKind.Swish => engine.Swish(sum),
            GeneratedKernels.CompiledFusedKernels.RowActivationKind.Sigmoid => engine.Sigmoid(sum),
            GeneratedKernels.CompiledFusedKernels.RowActivationKind.Tanh => engine.Tanh(sum),
            _ => sum,
        };
    }

    private static Tensor<T> ReplayElementwiseChain<T>(IEngine engine, Tensor<T>[] inputs, object[]? savedState)
    {
        if (savedState is not { Length: 1 } || savedState[0] is not int[] program)
            throw new InvalidDataException("FusedElementwiseChain saved state is invalid. The plan file is corrupt.");
        ElementwiseChainProgram.Validate(program, inputs.Length);
        return ElementwiseChainProgram.Replay(engine, program, inputs);
    }

    private static Tensor<T> ReplayFusedLinear<T>(IEngine engine, Tensor<T>[] inputs)
    {
        // Decomposes to MatMul + optional BroadcastAdd. Mirror of RebuildFusedLinear.
        var r = engine.TensorMatMul(inputs[0], inputs[1]);
        return inputs.Length > 2 ? engine.TensorAdd(r, inputs[2]) : r;
    }
}
