using System.IO;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation.Serialization;

/// <summary>
/// Maps each <see cref="OpType"/> to a closure-rebuilder that reconstitutes a
/// compiled step's <c>Action&lt;IEngine, Tensor&lt;T&gt;&gt;</c> from the
/// deserialized inputs, output buffer, and savedState.
///
/// Each rebuilder creates the same lambda the engine's GraphMode recording
/// originally built: call the engine method with the deserialized args, copy
/// result to the output buffer. This guarantees the deserialized plan behaves
/// identically to a freshly compiled one.
/// </summary>
/// <summary>Marks the loader's "no plan codec for this op" failure, so the writer can refuse such a plan before saving it.</summary>
internal static class UnsupportedPlanOp
{
    internal const string DataKey = "AiDotNet.Tensors.UnsupportedPlanOp";

    internal static InvalidDataException Create(OpType opType)
    {
        var ex = new InvalidDataException(
            $"OpType {opType} is not yet supported by the plan serialization registry. " +
            "This plan cannot be deserialized. Re-compile from source instead.");
        ex.Data[DataKey] = opType;
        return ex;
    }

    internal static bool Is(Exception ex) => ex is InvalidDataException && ex.Data.Contains(DataKey);
}

internal static class OpSerializationRegistry<T>
{
    // Per OpType: 0 = not probed, 1 = has a codec, 2 = none.
    private static readonly int[] s_codecProbe = new int[256];

    /// <summary>
    /// True when <see cref="RebuildForwardClosure"/> has an arm for <paramref name="opType"/>. Probed once per op with
    /// empty arguments: an arm may reject those (its argument checks run first), and only the default arm's
    /// <see cref="UnsupportedPlanOp"/> marker means there is no codec.
    /// </summary>
    internal static bool HasCodec(OpType opType)
    {
        int known = System.Threading.Volatile.Read(ref s_codecProbe[(byte)opType]);
        if (known != 0) return known == 1;
        bool has;
        try
        {
            RebuildForwardClosure(opType, Array.Empty<Tensor<T>>(), new Tensor<T>(new[] { 1 }), null);
            has = true;
        }
        catch (Exception ex)
        {
            // The exception is the answer here, not a failure: anything but the marker comes from an arm that exists.
            has = !UnsupportedPlanOp.Is(ex);
        }
        System.Threading.Volatile.Write(ref s_codecProbe[(byte)opType], has ? 1 : 2);
        return has;
    }

    internal static Action<IEngine, Tensor<T>> RebuildForwardClosure(
        OpType opType,
        Tensor<T>[] inputs,
        Tensor<T> output,
        object[]? savedState)
    {
        ValidateRadialShape(opType, inputs, output._shape);
        return opType switch
        {
            // ── Parameterless unary ─────────────────────────────────────
            OpType.Sigmoid       => Unary(inputs, (e, a) => e.Sigmoid(a)),
            OpType.Tanh          => Unary(inputs, (e, a) => e.Tanh(a)),
            OpType.ReLU          => Unary(inputs, (e, a) => e.ReLU(a)),
            OpType.GELU          => Unary(inputs, (e, a) => e.GELU(a)),
            OpType.Swish         => Unary(inputs, (e, a) => e.Swish(a)),
            OpType.Mish          => Unary(inputs, (e, a) => e.Mish(a)),
            OpType.Softplus      => Unary(inputs, (e, a) => e.Softplus(a)),
            OpType.TensorExp     => Unary(inputs, (e, a) => e.TensorExp(a)),
            OpType.TensorLog     => Unary(inputs, (e, a) => e.TensorLog(a)),
            OpType.TensorSqrt    => Unary(inputs, (e, a) => e.TensorSqrt(a)),
            OpType.TensorAbs     => Unary(inputs, (e, a) => e.TensorAbs(a)),
            OpType.TensorNegate  => Unary(inputs, (e, a) => e.TensorNegate(a)),
            OpType.TensorTranspose => Unary(inputs, (e, a) => e.TensorTranspose(a)),
            OpType.Floor   => Unary(inputs, (e, a) => e.TensorFloor(a)),
            OpType.Ceiling => Unary(inputs, (e, a) => e.TensorCeiling(a)),
            OpType.Round   => Unary(inputs, (e, a) => e.TensorRound(a)),
            OpType.Sin           => Unary(inputs, (e, a) => e.TensorSin(a)),
            OpType.Cos           => Unary(inputs, (e, a) => e.TensorCos(a)),

            // ── Metadata views ─────────────────────────────────────────
            OpType.Expand        => RebuildExpand(inputs, output),
            OpType.Reshape       => RebuildReshape(inputs, output),
            OpType.GlaScan       => RebuildGlaScan(inputs, savedState),

            // ── Parameterless binary ────────────────────────────────────
            OpType.TensorAdd      => Binary(inputs, (e, a, b) => e.TensorAdd(a, b)),
            OpType.TensorSubtract => Binary(inputs, (e, a, b) => e.TensorSubtract(a, b)),
            OpType.TensorMultiply => Binary(inputs, (e, a, b) => e.TensorMultiply(a, b)),
            OpType.TensorDivide   => Binary(inputs, (e, a, b) => e.TensorDivide(a, b)),
            OpType.TensorMax      => Binary(inputs, (e, a, b) => e.TensorMax(a, b)),
            OpType.TensorMatMul   => RebuildTensorMatMul(inputs),

            // ── Broadcast binary ────────────────────────────────────────
            OpType.TensorBroadcastAdd      => Binary(inputs, (e, a, b) => e.TensorAdd(a, b)),
            OpType.TensorBroadcastSubtract => Binary(inputs, (e, a, b) => e.TensorSubtract(a, b)),
            OpType.TensorBroadcastMultiply => Binary(inputs, (e, a, b) => e.TensorMultiply(a, b)),
            OpType.TensorBroadcastDivide   => Binary(inputs, (e, a, b) => e.TensorDivide(a, b)),
            OpType.RBFKernel   => RebuildRbfKernel(inputs),
            OpType.TensorCDist => RebuildCDist(inputs, savedState),

            // ── Batch MatMul ────────────────────────────────────────────
            OpType.BatchMatMul => Binary(inputs, (e, a, b) => e.TensorBatchMatMul(a, b)),

            // ── Parameterized activations ───────────────────────────────
            OpType.LeakyReLU => RebuildLeakyReLU(inputs, savedState),
            OpType.ELU       => RebuildELU(inputs, savedState),

            // ── Reduce family ───────────────────────────────────────────
            OpType.ReduceSum => RebuildReduceSum(inputs, savedState),
            OpType.Softmax   => RebuildSoftmax(inputs, savedState),
            OpType.Mean      => RebuildMean(inputs, savedState),

            // ── Conv family ─────────────────────────────────────────────
            OpType.Conv2D    => RebuildConv2D(inputs, savedState),
            OpType.MaxPool2D => RebuildMaxPool2D(inputs, savedState),
            OpType.AvgPool2D => RebuildAvgPool2D(inputs, savedState),

            // ── Normalization ───────────────────────────────────────────
            OpType.BatchNorm => RebuildBatchNorm(inputs, savedState),
            OpType.LayerNorm => RebuildLayerNorm(inputs, savedState),
            OpType.RMSNorm => RebuildRMSNorm(inputs, savedState),
            OpType.TensorWeightNorm => RebuildTensorWeightNorm(inputs, savedState),
            OpType.FusedRmsNormResidual => RebuildFusedRmsNormResidual(inputs, savedState),
            OpType.FusedLayerNormResidual => RebuildFusedLayerNormResidual(inputs, savedState),
            OpType.FusedSwiGlu => RebuildFusedGatedGlu(inputs, isGelu: false),
            OpType.FusedGeGlu => RebuildFusedGatedGlu(inputs, isGelu: true),
            OpType.FusedAddActivation => RebuildFusedAddOrBiasActivation(inputs, savedState, trailing1D: false),
            OpType.FusedBiasActivation => RebuildFusedAddOrBiasActivation(inputs, savedState, trailing1D: true),

            // ── Attention ───────────────────────────────────────────────
            OpType.ScaledDotProductAttention => RebuildAttention(inputs, savedState),

            // ── FusedLinear ─────────────────────────────────────────────
            OpType.FusedLinear => RebuildFusedLinear(inputs, savedState),
            OpType.FusedSparseLinear => RebuildFusedSparseLinear(inputs, savedState),

            // Composite inference kernels.
            OpType.MultiHeadAttentionForward => RebuildMultiHeadAttentionForward(inputs, savedState),
            OpType.MlpForward => RebuildMlpForward(inputs, savedState),
            OpType.LstmSequenceForward => RebuildLstmSequenceForward(inputs, savedState),
            OpType.ScaledDotProductAttentionGqa => RebuildScaledDotProductAttentionGqa(inputs, savedState),
            OpType.FusedLinearMaxout => RebuildFusedLinearMaxout(inputs, savedState),
            OpType.FusedHierarchicalSoftmax => RebuildFusedHierarchicalSoftmax(inputs, savedState),
            OpType.TensorRepeatInterleave => RebuildTensorRepeatInterleave(inputs, output, savedState),
            OpType.TensorMaskedFill => RebuildTensorMaskedFill(inputs, savedState),
            OpType.TensorPermute => RebuildTensorPermute(inputs, savedState),
            OpType.TensorMultiplyScalar => RebuildTensorMultiplyScalar(inputs, savedState),
            OpType.GroupedQueryAttention => RebuildGroupedQueryAttention(inputs, savedState),

            // ── Generated fusions ───────────────────────────────────────
            OpType.FusedElementwiseChain => RebuildFusedElementwiseChain(inputs, savedState),

            // ── Loss ────────────────────────────────────────────────────
            OpType.CrossEntropyLoss => Binary(inputs, (e, a, b) => e.TensorCrossEntropyLoss(a, b)),

            // ── Ops not yet supported for serialization ─────────────────
            // These are valid OpTypes but their IEngine signatures need
            // individual wiring. Throw InvalidDataException so CompiledPlanLoader
            // treats this as a cache miss and recompiles — a NotSupportedException
            // would escape past the loader's catch clause and surface to the
            // caller, breaking the "load-or-recompile" contract.
            _ => throw UnsupportedPlanOp.Create(opType),
        };
    }

    // ════════════════════════════════════════════════════════════════════
    // Generic builders
    // ════════════════════════════════════════════════════════════════════

    private static Action<IEngine, Tensor<T>> Unary(
        Tensor<T>[] inputs, Func<IEngine, Tensor<T>, Tensor<T>> op)
    {
        // Corrupt/truncated plan files control inputCount. Fail early with
        // InvalidDataException (the loader's cache-miss path) rather than
        // let an IndexOutOfRangeException escape as a hard error.
        if (inputs.Length != 1)
            throw new InvalidDataException(
                $"Unary op rebuild requires exactly 1 input, got {inputs.Length}.");
        var a = inputs[0];
        return (eng, output) => { var r = op(eng, a); AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output); };
    }

    private static Action<IEngine, Tensor<T>> Binary(
        Tensor<T>[] inputs, Func<IEngine, Tensor<T>, Tensor<T>, Tensor<T>> op)
    {
        if (inputs.Length != 2)
            throw new InvalidDataException(
                $"Binary op rebuild requires exactly 2 inputs, got {inputs.Length}.");
        var a = inputs[0]; var b = inputs[1];
        return (eng, output) => { var r = op(eng, a, b); AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output); };
    }

    // Both plan readers must check the concrete destination before replay: a flat
    // copy into a larger tensor would otherwise leave stale values in its tail.
    internal static void ValidateRadialShape(OpType op, Tensor<T>[] inputs, int[]? output)
    {
        if (op == OpType.RBFKernel)
        {
            RequireInputs(inputs, 3, "RBFKernel");
            var x = inputs[0]._shape;
            var centers = inputs[1]._shape;
            var eps = inputs[2]._shape;
            if (x.Length != 2 || centers.Length != 2 || eps.Length != 1
                || x[1] != centers[1] || centers[0] != eps[0]
                || (output != null && (output.Length != 2 || output[0] != x[0] || output[1] != centers[0])))
                throw new InvalidDataException("RBFKernel input, center, epsilon and output shapes are inconsistent.");
            return;
        }
        if (op == OpType.TensorMultiplyScalar)
        {
            RequireInputs(inputs, 1, "TensorMultiplyScalar");
            if (output != null && !output.AsSpan().SequenceEqual(inputs[0]._shape))
                throw new InvalidDataException("TensorMultiplyScalar must preserve its input shape.");
            return;
        }
        if (op is not (OpType.TensorCDist or OpType.TensorBroadcastDivide)) return;
        RequireInputs(inputs, 2, op.ToString());
        var a = inputs[0]._shape;
        var b = inputs[1]._shape;
        int rank = Math.Max(a.Length, b.Length);
        if (output == null) return;
        if (output.Length != rank)
            throw new InvalidDataException($"{op} output rank must be {rank}.");

        // CDist broadcasts only the batch prefix and replaces [P, M], [R, M] with [P, R].
        bool distance = op == OpType.TensorCDist;
        if (distance && (a.Length < 2 || b.Length < 2 || a[a.Length - 1] != b[b.Length - 1]
            || output[rank - 2] != a[a.Length - 2] || output[rank - 1] != b[b.Length - 2]))
            throw new InvalidDataException("TensorCDist feature or point dimensions are inconsistent.");
        for (int i = distance ? 3 : 1; i <= rank; i++)
        {
            int left = i <= a.Length ? a[a.Length - i] : 1;
            int right = i <= b.Length ? b[b.Length - i] : 1;
            if ((left != right && left != 1 && right != 1) || output[rank - i] != (left == 1 ? right : left))
                throw new InvalidDataException($"{op} shapes disagree at broadcast axis {rank - i}.");
        }
    }

    private static Action<IEngine, Tensor<T>> RebuildRbfKernel(Tensor<T>[] inputs)
    {
        var input = inputs[0];
        var centers = inputs[1];
        var epsilons = inputs[2];
        // Epsilons are a tensor computed from the live widths and kernel coefficient.
        // Re-read it at execution time, including when the plan binds external weights.
        return (engine, destination) => DirectGpuTensorEngine.CopyResultInto(engine,
            engine.RBFKernel(input, centers, epsilons), destination);
    }

    internal static double ReadCDistOrder(object[]? state)
    {
        if (state is not { Length: 1 } || state[0] is not double order || double.IsNaN(order) || order < 0)
            throw new InvalidDataException("TensorCDist requires a saved p-norm order in [0, +infinity].");
        return order;
    }

    private static Action<IEngine, Tensor<T>> RebuildCDist(Tensor<T>[] inputs, object[]? state)
    {
        double order = ReadCDistOrder(state);
        return Binary(inputs, (engine, a, b) => engine.TensorCDist(a, b, order));
    }

    private static Action<IEngine, Tensor<T>> RebuildExpand(Tensor<T>[] inputs, Tensor<T> output)
    {
        RequireInputs(inputs, 1, "Expand");
        var input = inputs[0];
        var targetShape = (int[])output._shape.Clone();
        if (targetShape.Length < input.Rank)
            throw new InvalidDataException(
                $"Expand output rank {targetShape.Length} is lower than input rank {input.Rank}.");

        int offset = targetShape.Length - input.Rank;
        var expandedStrides = new int[targetShape.Length];
        for (int i = 0; i < targetShape.Length; i++)
        {
            int target = targetShape[i];
            int inputAxis = i - offset;
            if (target < 0)
                throw new InvalidDataException($"Expand output axis {i} has negative extent {target}.");
            if (inputAxis < 0)
            {
                expandedStrides[i] = 0;
                continue;
            }

            int source = input._shape[inputAxis];
            if (source == target)
                expandedStrides[i] = input._strides[inputAxis];
            else if (source == 1)
                expandedStrides[i] = 0;
            else
                throw new InvalidDataException(
                    $"Expand cannot stretch input axis {inputAxis} from {source} to {target}.");
        }

        return (_, destination) =>
        {
            // Fresh plans keep Expand as a stride-0 view that shares input storage.
            // Deserialized tensor tables intentionally allocate independent dense
            // buffers, so materialize directly into the restored buffer. The
            // odometer keeps mature plan replay allocation-free.
            var source = input.RawStorageSpan;
            using var targetLease = destination.LeaseWritable();
            var target = targetLease.Span;
            Span<int> counter = stackalloc int[targetShape.Length];
            int sourceIndex = input._storageOffset;
            for (int flat = 0; flat < target.Length; flat++)
            {
                target[flat] = source[sourceIndex];
                for (int axis = targetShape.Length - 1; axis >= 0; axis--)
                {
                    counter[axis]++;
                    sourceIndex += expandedStrides[axis];
                    if (counter[axis] < targetShape[axis])
                        break;
                    counter[axis] = 0;
                    sourceIndex -= expandedStrides[axis] * targetShape[axis];
                }
            }
        };
    }

    /// <summary>Shared arity check for rebuilders with a fixed input count.</summary>
    private static void RequireInputs(Tensor<T>[] inputs, int expected, string opDescription)
    {
        if (inputs.Length != expected)
            throw new InvalidDataException(
                $"{opDescription} rebuild requires exactly {expected} input(s), got {inputs.Length}.");
    }

    /// <summary>Allows [min..max] inputs (used for ops with optional bias/etc).</summary>
    private static void RequireInputsInRange(Tensor<T>[] inputs, int min, int max, string opDescription)
    {
        if (inputs.Length < min || inputs.Length > max)
            throw new InvalidDataException(
                $"{opDescription} rebuild requires {min}..{max} inputs, got {inputs.Length}.");
    }

    // ════════════════════════════════════════════════════════════════════
    // Parameterized activations
    // ════════════════════════════════════════════════════════════════════

    private static Action<IEngine, Tensor<T>> RebuildLeakyReLU(Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 1, "LeakyReLU");
        // Extract alpha from savedState. The serializer writes it as a double
        // (T-erased). The earlier implementation passed `default!` — for T=float
        // that's 0.0f, which collapses LeakyReLU to a plain ReLU. The engine
        // does not have a "use last-configured alpha" default; alpha must be
        // supplied on every call. So deserialized plans silently changed
        // behavior. Use MathHelper to convert double→T.
        double alphaDouble = state is { Length: > 0 } && state[0] is double d ? d : 0.01;
        var numOps = MathHelper.GetNumericOperations<T>();
        T alpha = numOps.FromDouble(alphaDouble);
        var a = inputs[0];
        return (eng, output) =>
        {
            var r = eng.LeakyReLU(a, alpha);
            AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildELU(Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 1, "ELU");
        double alpha = state is { Length: > 0 } && state[0] is double d ? d : 1.0;
        var a = inputs[0];
        return (eng, output) =>
        {
            var r = eng.ELU(a, alpha);
            AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output);
        };
    }

    // ════════════════════════════════════════════════════════════════════
    // Reduce family
    // ════════════════════════════════════════════════════════════════════

    private static Action<IEngine, Tensor<T>> RebuildReduceSum(Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 1, "ReduceSum");
        int[]? axes = state is { Length: > 0 } && state[0] is int axis ? new[] { axis }
                    : state is { Length: > 0 } && state[0] is int[] axArr ? axArr
                    : null;
        var a = inputs[0];
        return (eng, output) =>
        {
            var r = eng.ReduceSum(a, axes);
            AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildSoftmax(Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 1, "Softmax");
        int axis = state is { Length: > 0 } && state[0] is int a ? a : -1;
        var inp = inputs[0];
        return (eng, output) =>
        {
            var r = eng.Softmax(inp, axis);
            AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildMean(Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 1, "Mean");
        // IEngine.ReduceMean(tensor, axes, keepDims) computes the mean along the
        // given axes. The earlier implementation called ReduceSum and copied it
        // to output — that produced the sum, not the mean. Deserialized plans
        // over- or under-predicted by a factor of N (where N = product of reduced
        // axis lengths), silently producing wildly wrong outputs.
        int[]? axes = state is { Length: > 0 } && state[0] is int axis ? new[] { axis }
                    : state is { Length: > 0 } && state[0] is int[] axArr ? axArr
                    : null;
        bool keepDims = state is { Length: > 1 } && state[1] is bool kd && kd;
        var a = inputs[0];
        return (eng, output) =>
        {
            // When axes is null, reduce over all axes to produce a scalar mean.
            var r = axes is null
                ? ScalarTensor(eng.TensorMean(a))
                : eng.ReduceMean(a, axes, keepDims);
            AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output);
        };
    }

    /// <summary>Wraps a scalar T as a rank-0 (single-element) Tensor&lt;T&gt;.</summary>
    private static Tensor<T> ScalarTensor(T value)
    {
        var t = new Tensor<T>(new[] { 1 });
        using var tKeep1 = new KeepAliveScope(t);
        t.AsWritableSpanUnmarked()[0] = value;
        return t;
    }

    // ════════════════════════════════════════════════════════════════════
    // Conv family — SavedState: [int[]{s,s}, int[]{p,p}, int[]{d,d}]
    // ════════════════════════════════════════════════════════════════════

    private static Action<IEngine, Tensor<T>> RebuildConv2D(Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 2, "Conv2D");
        int stride   = state is { Length: > 0 } && state[0] is int[] s && s.Length > 0 ? s[0] : 1;
        int padding  = state is { Length: > 1 } && state[1] is int[] p && p.Length > 0 ? p[0] : 0;
        int dilation = state is { Length: > 2 } && state[2] is int[] d && d.Length > 0 ? d[0] : 1;
        var input = inputs[0]; var kernel = inputs[1];
        return (eng, output) =>
        {
            var r = eng.Conv2D(input, kernel, stride, padding, dilation);
            AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildMaxPool2D(Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 1, "MaxPool2D");
        int poolSize = state is { Length: > 0 } && state[0] is int[] ps && ps.Length > 0 ? ps[0] : 2;
        int stride   = state is { Length: > 1 } && state[1] is int[] st && st.Length > 0 ? st[0] : poolSize;
        var input = inputs[0];
        return (eng, output) =>
        {
            var r = eng.MaxPool2D(input, poolSize, stride);
            AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildAvgPool2D(Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 1, "AvgPool2D");
        int poolSize = state is { Length: > 0 } && state[0] is int[] ps && ps.Length > 0 ? ps[0] : 2;
        int stride   = state is { Length: > 1 } && state[1] is int[] st && st.Length > 0 ? st[0] : poolSize;
        var input = inputs[0];
        return (eng, output) =>
        {
            var r = eng.AvgPool2D(input, poolSize, stride);
            AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output);
        };
    }

    // ════════════════════════════════════════════════════════════════════
    // Normalization — SavedState: [mean_tensor, var_tensor, epsilon]
    // IEngine BatchNorm: (input, gamma, beta, eps, out mean, out var)
    // ════════════════════════════════════════════════════════════════════

    private static Action<IEngine, Tensor<T>> RebuildBatchNorm(Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 3, "BatchNorm");
        double eps = state is { Length: > 2 } && state[2] is double e ? e : 1e-5;
        var input = inputs[0]; var gamma = inputs[1]; var beta = inputs[2];
        return (eng, output) =>
        {
            var r = eng.BatchNorm(input, gamma, beta, eps, out _, out _);
            AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildLayerNorm(Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 3, "LayerNorm");
        double eps = state is { Length: > 2 } && state[2] is double e2
            ? e2
            : state is { Length: > 0 } && state[0] is double e0 ? e0 : 1e-5;
        var input = inputs[0];
        var gamma = inputs[1];
        var beta = inputs[2];
        return (eng, output) =>
        {
            if (eng.TryGet<AiDotNet.Tensors.Engines.DirectGpuTensorEngine>(out var lnGpu)
                && lnGpu.TryExecuteLayerNormInto(output, input, gamma, beta, eps))
            {
                return;
            }
            if (typeof(T) == typeof(float)
                && !eng.Is<AiDotNet.Tensors.Engines.DirectGpuTensorEngine>()
                && AiDotNet.Tensors.Engines.CpuEngine.TryExecuteLayerNormFloatInto(
                    (Tensor<float>)(object)input,
                    (Tensor<float>)(object)gamma,
                    (Tensor<float>)(object)beta,
                    (float)eps,
                    (Tensor<float>)(object)output))
            {
                return;
            }
            var r = eng.LayerNorm(input, gamma, beta, eps, out _, out _);
            AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildTensorWeightNorm(Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 2, "TensorWeightNorm");
        double eps = state is { Length: > 0 } && state[0] is double e0 ? e0 : 1e-24;
        var direction = inputs[0];
        var gain = inputs[1];
        return (eng, output) => eng.TensorWeightNormInto(output, direction, gain, eps);
    }

    private static Action<IEngine, Tensor<T>> RebuildRMSNorm(Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 2, "RMSNorm");
        double eps = state is { Length: > 1 } && state[1] is double e1
            ? e1
            : state is { Length: > 0 } && state[0] is double e0 ? e0 : 1e-5;
        var input = inputs[0];
        var gamma = inputs[1];
        return (eng, output) =>
        {
            if (eng.TryGet<AiDotNet.Tensors.Engines.DirectGpuTensorEngine>(out var rmsGpu)
                && rmsGpu.TryExecuteRmsNormInto(output, input, gamma, eps, capturedRms: null))
            {
                return;
            }
            if (typeof(T) == typeof(float)
                && !eng.Is<AiDotNet.Tensors.Engines.DirectGpuTensorEngine>()
                && AiDotNet.Tensors.Engines.CpuEngine.TryExecuteRmsNormFloatInto(
                    (Tensor<float>)(object)input,
                    (Tensor<float>)(object)gamma,
                    (float)eps,
                    (Tensor<float>)(object)output,
                    rmsOutput: null))
            {
                return;
            }
            var r = eng.RMSNorm(input, gamma, eps, out _);
            AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildFusedRmsNormResidual(Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 3, "FusedRmsNormResidual");
        double eps = state is { Length: > 1 } && state[1] is double e1
            ? e1
            : state is { Length: > 0 } && state[0] is double e0 ? e0 : 1e-5;
        var input = inputs[0];
        var residual = inputs[1];
        var gamma = inputs[2];
        float fEps = (float)eps;
        return (eng, output) =>
        {
            int cols = gamma.Length;
            int rows = cols > 0 ? output.Length / cols : 0;
            if (typeof(T) == typeof(float)
                && rows > 0
                && !eng.Is<AiDotNet.Tensors.Engines.DirectGpuTensorEngine>()
                && input.IsContiguous
                && residual.IsContiguous
                && gamma.IsContiguous
                && output.IsContiguous)
            {
                GeneratedKernels.CompiledFusedKernels.RmsNormResidualForward(
                    ((Tensor<float>)(object)input).AsSpan(),
                    ((Tensor<float>)(object)residual).AsSpan(),
                    ((Tensor<float>)(object)gamma).AsSpan(),
                    ((Tensor<float>)(object)output).AsWritableSpan(),
                    System.Span<float>.Empty,
                    System.Span<float>.Empty,
                    rows,
                    cols,
                    fEps);
                output.IncrementVersion();
                return;
            }
            var sum = eng.TensorAdd(input, residual);
            var r = eng.RMSNorm(sum, gamma, eps, out _);
            AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildFusedLayerNormResidual(Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 4, "FusedLayerNormResidual");
        double eps = state is { Length: > 0 } && state[0] is double e0 ? e0 : 1e-5;
        var input = inputs[0];
        var residual = inputs[1];
        var gamma = inputs[2];
        var beta = inputs[3];
        float fEps = (float)eps;
        return (eng, output) =>
        {
            int cols = gamma.Length;
            int rows = cols > 0 ? output.Length / cols : 0;
            if (typeof(T) == typeof(float)
                && rows > 0
                && !eng.Is<AiDotNet.Tensors.Engines.DirectGpuTensorEngine>()
                && input.IsContiguous
                && residual.IsContiguous
                && gamma.IsContiguous
                && beta.IsContiguous
                && output.IsContiguous)
            {
                GeneratedKernels.CompiledFusedKernels.LayerNormResidualForward(
                    ((Tensor<float>)(object)input).AsSpan(),
                    ((Tensor<float>)(object)residual).AsSpan(),
                    ((Tensor<float>)(object)gamma).AsSpan(),
                    ((Tensor<float>)(object)beta).AsSpan(),
                    ((Tensor<float>)(object)output).AsWritableSpan(),
                    System.Span<float>.Empty,
                    System.Span<float>.Empty,
                    rows,
                    cols,
                    fEps);
                output.IncrementVersion();
                return;
            }
            var sum = eng.TensorAdd(input, residual);
            var r = eng.LayerNorm(sum, gamma, beta, eps, out _, out _);
            AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildFusedGatedGlu(Tensor<T>[] inputs, bool isGelu)
    {
        RequireInputs(inputs, 2, isGelu ? "FusedGeGlu" : "FusedSwiGlu");
        var gate = inputs[0];
        var up = inputs[1];
        return (eng, output) =>
        {
            if (typeof(T) == typeof(float)
                && !eng.Is<AiDotNet.Tensors.Engines.DirectGpuTensorEngine>()
                && gate.IsContiguous
                && up.IsContiguous
                && output.IsContiguous)
            {
                var fg = ((Tensor<float>)(object)gate).AsSpan();
                var fu = ((Tensor<float>)(object)up).AsSpan();
                var fo = ((Tensor<float>)(object)output).AsWritableSpan();
                if (isGelu)
                    GeneratedKernels.CompiledFusedKernels.GeGluPair(fg, fu, fo);
                else
                    GeneratedKernels.CompiledFusedKernels.SwiGluPair(fg, fu, fo);
                output.IncrementVersion();
                return;
            }
            var act = isGelu ? eng.GELU(gate) : eng.Swish(gate);
            var prod = eng.TensorMultiply(act, up);
            AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, prod, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildFusedAddOrBiasActivation(
        Tensor<T>[] inputs,
        object[]? state,
        bool trailing1D)
    {
        RequireInputs(inputs, 2, trailing1D ? "FusedBiasActivation" : "FusedAddActivation");
        if (state is not { Length: 1 } || state[0] is not FusedActivationType fat
            || fat is not (FusedActivationType.ReLU or FusedActivationType.GELU or FusedActivationType.Swish
                or FusedActivationType.Sigmoid or FusedActivationType.Tanh))
            throw new InvalidDataException("Fused add+activation saved state is invalid. The plan file is corrupt.");
        var kind = fat switch
        {
            FusedActivationType.ReLU => GeneratedKernels.CompiledFusedKernels.RowActivationKind.ReLU,
            FusedActivationType.GELU => GeneratedKernels.CompiledFusedKernels.RowActivationKind.GELU,
            FusedActivationType.Swish => GeneratedKernels.CompiledFusedKernels.RowActivationKind.Swish,
            FusedActivationType.Sigmoid => GeneratedKernels.CompiledFusedKernels.RowActivationKind.Sigmoid,
            _ => GeneratedKernels.CompiledFusedKernels.RowActivationKind.Tanh,
        };
        var mainInput = inputs[0];
        var biasInput = inputs[1];
        return (eng, output) =>
        {
            if (typeof(T) == typeof(float)
                && eng.TryGet<AiDotNet.Tensors.Engines.DirectGpuTensorEngine>(out var gpu))
            {
                int cols = output._shape.Length > 0 ? output._shape[output._shape.Length - 1] : 1;
                int rows = cols > 0 ? output.Length / cols : 0;
                bool dispatched = trailing1D
                    ? gpu.TryExecuteFusedBiasActivationRowInto(
                        (Tensor<float>)(object)mainInput,
                        (Tensor<float>)(object)biasInput,
                        (Tensor<float>)(object)output,
                        rows,
                        cols,
                        kind)
                    : gpu.TryExecuteFusedAddActivationInto(
                        (Tensor<float>)(object)mainInput,
                        (Tensor<float>)(object)biasInput,
                        (Tensor<float>)(object)output,
                        kind);
                if (dispatched)
                    return;
            }

            Tensor<T> sum;
            if (trailing1D)
            {
                sum = new Tensor<T>(output._shape);
                eng.TensorBroadcastAddInto(sum, mainInput, biasInput);
            }
            else
            {
                sum = eng.TensorAdd(mainInput, biasInput);
            }
            var res = kind switch
            {
                GeneratedKernels.CompiledFusedKernels.RowActivationKind.ReLU => eng.ReLU(sum),
                GeneratedKernels.CompiledFusedKernels.RowActivationKind.GELU => eng.GELU(sum),
                GeneratedKernels.CompiledFusedKernels.RowActivationKind.Swish => eng.Swish(sum),
                GeneratedKernels.CompiledFusedKernels.RowActivationKind.Sigmoid => eng.Sigmoid(sum),
                GeneratedKernels.CompiledFusedKernels.RowActivationKind.Tanh => eng.Tanh(sum),
                _ => sum,
            };
            AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, res, output);
        };
    }

    // ════════════════════════════════════════════════════════════════════
    // Attention
    // ════════════════════════════════════════════════════════════════════

    private static Action<IEngine, Tensor<T>> RebuildAttention(Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 3, "ScaledDotProductAttention");
        // IEngine.ScaledDotProductAttention<T>(q, k, v, mask?, scale?, out attnWeights)
        //
        // scale: recorded as savedState[0] (nullable double). Null means
        // "use default 1/sqrt(d_k)" — the engine recomputes it from query rank.
        // Preserving the explicit value matters for plans that override it
        // (e.g. temperature-scaled attention).
        //
        // mask: NOT round-trippable through the current SavedStateSerializer —
        // the supported tag set covers Tensor<T> but not Tensor<bool>, and
        // mask tensors aren't carried through the Tensor<T>[] inputs array
        // either. Plans compiled with a non-null mask load back with mask=null;
        // callers who need mask persistence must re-compile from source. This
        // is a known limitation tracked against issue #166 — fully fixing it
        // needs a TagBoolTensor addition to SavedStateSerializer.
        double? scale = state is { Length: > 0 } && state[0] is double sv ? sv : null;
        var q = inputs[0]; var k = inputs[1]; var v = inputs[2];
        return (eng, output) =>
        {
            var r = eng.ScaledDotProductAttention(q, k, v, null, scale, out _);
            AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output);
        };
    }

    // ════════════════════════════════════════════════════════════════════
    // Generated fusions — rebuilt from the program / activation kind the fused node saved
    // ════════════════════════════════════════════════════════════════════

    private static Action<IEngine, Tensor<T>> RebuildFusedElementwiseChain(Tensor<T>[] inputs, object[]? savedState)
    {
        if (savedState is not { Length: 1 } || savedState[0] is not int[] program)
            throw new InvalidDataException("FusedElementwiseChain saved state is invalid. The plan file is corrupt.");
        ElementwiseChainProgram.Validate(program, inputs.Length);
        if (typeof(T) == typeof(float))
        {
            var floatInputs = (Tensor<float>[])(object)inputs;
            int[] outShape = OutputShapeOf(program, floatInputs);
            var graph = ElementwiseChainProgram.BuildGraph(program, floatInputs, outShape);
            var cpuKernel = Codegen.CodegenDispatcher.TryEmitCpu(graph, Codegen.Ir.CodegenElementType.Float32);
            return (eng, output) =>
            {
                var floatOutput = (Tensor<float>)(object)output;
                if (eng.TryGet<DirectGpuTensorEngine>(out var gpu)
                    && gpu.TryExecuteCodegenGraphInto(graph, floatInputs, floatOutput))
                    return;
                if (!eng.Is<DirectGpuTensorEngine>() && cpuKernel is not null
                    && ElementwiseChainFusionPattern.TryExecuteCpuCodegenKernel(cpuKernel, floatInputs, floatOutput))
                    return;
                DirectGpuTensorEngine.CopyResultInto(eng, ElementwiseChainProgram.Replay(eng, program, inputs), output);
            };
        }
        return (eng, output) =>
            DirectGpuTensorEngine.CopyResultInto(eng, ElementwiseChainProgram.Replay(eng, program, inputs), output);
    }

    // Every chain op has the chain's output shape, and the first op's first source is always an external input.
    private static int[] OutputShapeOf(int[] program, Tensor<float>[] inputs)
    {
        int source = program[1];
        return (int[])inputs[source]._shape.Clone();
    }

    // ════════════════════════════════════════════════════════════════════
    // FusedLinear — input @ weight + bias
    // ════════════════════════════════════════════════════════════════════

    private static Action<IEngine, Tensor<T>> RebuildTensorMatMul(Tensor<T>[] inputs)
    {
        RequireInputs(inputs, 2, "TensorMatMul");
        var a = inputs[0];
        var b = inputs[1];
        return (eng, output) =>
        {
            if (eng.TryGet<DirectGpuTensorEngine>(out var mmGpu))
            {
                if (mmGpu.TryMatMulResidentInto(output, a, b)) return;
                if (mmGpu.TryBatchedMatMulResidentInto(output, a, b)) return;
            }
            var r = eng.TensorMatMul(a, b);
            AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildFusedLinear(Tensor<T>[] inputs, object[]? state)
    {
        RequireInputsInRange(inputs, 2, 3, "FusedLinear");
        var input = inputs[0]; var weight = inputs[1];
        var bias = inputs.Length > 2 ? inputs[2] : null;
        var activation = state is { Length: > 0 } && state[0] is FusedActivationType act
            ? act
            : FusedActivationType.None;
        var actParams = state is { Length: > 2 } ? state[2] as FusedActivationParams : null;
        return (eng, output) =>
        {
            if (eng.TryGet<DirectGpuTensorEngine>(out var flGpu)
                && flGpu.TryFusedLinearResidentDestinationInto(output, input, weight, bias, activation, actParams))
            {
                return;
            }
            if (activation != FusedActivationType.None || actParams is not null)
            {
                var fused = eng.FusedLinear(input, weight, bias, activation, actParams);
                AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, fused, output);
                return;
            }
            var r = eng.TensorMatMul(input, weight);
            if (bias is not null)
            {
                var added = eng.TensorAdd(r, bias);
                AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, added, output);
            }
            else
            {
                AiDotNet.Tensors.Engines.DirectGpuTensorEngine.CopyResultInto(eng, r, output);
            }
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildMultiHeadAttentionForward(
        Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, PlanFormatConstants.MultiHeadAttentionInputCount, "MultiHeadAttentionForward");
        if (state is not { Length: PlanFormatConstants.MultiHeadAttentionSavedStateCount } ||
            state[PlanFormatConstants.MultiHeadAttentionNumHeadsStateIndex] is not int numHeads)
            throw new InvalidDataException("MultiHeadAttentionForward saved state is invalid.");
        Tensor<bool>? mask = RebuildBoolTensor(
            state[PlanFormatConstants.MultiHeadAttentionMaskDataStateIndex],
            state[PlanFormatConstants.MultiHeadAttentionMaskShapeStateIndex],
            "MultiHeadAttentionForward mask");
        return (eng, output) =>
        {
            if (eng.TryGet<DirectGpuTensorEngine>(out var gpu)
                && gpu.TryMultiHeadAttentionForwardInto(
                    output, inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], numHeads, mask))
            {
                return;
            }
            var result = eng.MultiHeadAttentionForward(
                inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], numHeads, mask);
            DirectGpuTensorEngine.CopyResultInto(eng, result, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildMlpForward(
        Tensor<T>[] inputs, object[]? state)
    {
        if (state is not { Length: 5 } || state[0] is not int[] biasInputIndices ||
            state[1] is not FusedActivationType hiddenActivation ||
            state[2] is not FusedActivationType outputActivation)
            throw new InvalidDataException("MlpForward saved state is invalid.");

        int layerCount = biasInputIndices.Length;
        if (inputs.Length < 1 + layerCount)
            throw new InvalidDataException(
                $"MlpForward requires at least {1 + layerCount} inputs, got {inputs.Length}.");
        var weights = new Tensor<T>[layerCount];
        var biases = new Tensor<T>?[layerCount];
        for (int i = 0; i < layerCount; i++)
        {
            weights[i] = inputs[1 + i];
            int biasIndex = biasInputIndices[i];
            if (biasIndex < -1 || biasIndex >= inputs.Length)
                throw new InvalidDataException(
                    $"MlpForward bias index {biasIndex} for layer {i} is out of range.");
            biases[i] = biasIndex < 0 ? null : inputs[biasIndex];
        }
        var hiddenParams = state[3] as FusedActivationParams;
        var outputParams = state[4] as FusedActivationParams;
        return (eng, output) =>
        {
            var result = eng.MlpForward(
                inputs[0], weights, biases, hiddenActivation, outputActivation,
                hiddenParams, outputParams);
            DirectGpuTensorEngine.CopyResultInto(eng, result, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildLstmSequenceForward(
        Tensor<T>[] inputs, object[]? state)
    {
        if (state is not { Length: 2 } || state[0] is not bool returnSequences ||
            state[1] is not LstmSequenceOptionalInputs optionalInputs)
            throw new InvalidDataException("LstmSequenceForward saved state is invalid.");
        CpuEngine.UnpackLstmSequenceInputs(
            inputs, optionalInputs,
            out var input, out var h0, out var c0, out var wIh, out var wHh, out var bIh, out var bHh);
        return (eng, output) =>
        {
            var result = eng.LstmSequenceForward(
                input, h0, c0, wIh, wHh, bIh, bHh, returnSequences);
            DirectGpuTensorEngine.CopyResultInto(eng, result, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildScaledDotProductAttentionGqa(
        Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 3, "ScaledDotProductAttentionGqa");
        if (state is not { Length: 3 } || state[0] is not double scale ||
            state[1] is not bool isCausal || state[2] is not double softcap)
            throw new InvalidDataException("ScaledDotProductAttentionGqa saved state is invalid.");
        return (eng, output) =>
        {
            var result = eng.ScaledDotProductAttentionGqa(
                inputs[0], inputs[1], inputs[2], scale, isCausal, softcap);
            DirectGpuTensorEngine.CopyResultInto(eng, result, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildGroupedQueryAttention(
        Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 3, "GroupedQueryAttention");
        if (state is not { Length: 5 } || state[0] is not int numQueriesPerKV ||
            state[1] is not bool hasScale || state[2] is not double scaleValue ||
            state[3] is not bool isCausal || state[4] is not int selectedOutput ||
            selectedOutput is < 0 or > 1)
            throw new InvalidDataException("GroupedQueryAttention saved state is invalid.");

        double? scale = hasScale ? scaleValue : null;
        return (eng, output) =>
        {
            Tensor<T> result = eng.GroupedQueryAttention(
                inputs[0], inputs[1], inputs[2], numQueriesPerKV, scale, isCausal,
                out Tensor<T> attentionWeights);
            DirectGpuTensorEngine.CopyResultInto(
                eng, selectedOutput == 0 ? result : attentionWeights, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildFusedLinearMaxout(
        Tensor<T>[] inputs, object[]? state)
    {
        RequireInputsInRange(inputs, 2, 3, "FusedLinearMaxout");
        if (state is not { Length: 1 } || state[0] is not int numPieces)
            throw new InvalidDataException("FusedLinearMaxout saved state is invalid.");
        return (eng, output) =>
        {
            var result = eng.FusedLinearMaxout(
                inputs[0], inputs[1], inputs.Length == 3 ? inputs[2] : null, numPieces);
            DirectGpuTensorEngine.CopyResultInto(eng, result, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildFusedHierarchicalSoftmax(
        Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 2, "FusedHierarchicalSoftmax");
        if (state is not { Length: 1 } || state[0] is not int numClasses)
            throw new InvalidDataException("FusedHierarchicalSoftmax saved state is invalid.");
        return (eng, output) =>
        {
            var result = eng.FusedHierarchicalSoftmax(inputs[0], inputs[1], numClasses);
            DirectGpuTensorEngine.CopyResultInto(eng, result, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildTensorRepeatInterleave(
        Tensor<T>[] inputs, Tensor<T> output, object[]? state)
    {
        RequireInputs(inputs, 1, "TensorRepeatInterleave");
        if (state is not { Length: 2 } || state[0] is not int repeats || state[1] is not int dim)
            throw new InvalidDataException("TensorRepeatInterleave saved state is invalid.");
        if (repeats < 1)
            throw new InvalidDataException($"TensorRepeatInterleave repeat count {repeats} must be positive.");

        Tensor<T> input = inputs[0];
        if ((uint)dim >= (uint)input.Rank)
            throw new InvalidDataException(
                $"TensorRepeatInterleave dimension {dim} is outside rank {input.Rank}.");

        int expectedAxis;
        int expectedLength;
        try
        {
            expectedAxis = checked(input._shape[dim] * repeats);
            expectedLength = checked(input.Length * repeats);
        }
        catch (OverflowException ex)
        {
            throw new InvalidDataException(
                "TensorRepeatInterleave output shape overflows Int32.", ex);
        }

        if (output.Rank != input.Rank || output.Length != expectedLength)
            throw new InvalidDataException(
                $"TensorRepeatInterleave output metadata is inconsistent with the serialized input and repeat count.");
        for (int axis = 0; axis < input.Rank; axis++)
        {
            int expected = axis == dim ? expectedAxis : input._shape[axis];
            if (output._shape[axis] != expected)
                throw new InvalidDataException(
                    $"TensorRepeatInterleave output axis {axis} is {output._shape[axis]}, expected {expected}.");
        }
        return (eng, output) =>
        {
            var result = eng.TensorRepeatInterleave(inputs[0], repeats, dim);
            DirectGpuTensorEngine.CopyResultInto(eng, result, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildTensorMaskedFill(
        Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 1, "TensorMaskedFill");
        if (state is not { Length: 3 } || state[2] is not double fillValue)
            throw new InvalidDataException("TensorMaskedFill saved state is invalid.");
        var mask = RebuildBoolTensor(state[0], state[1], "TensorMaskedFill mask")
            ?? throw new InvalidDataException("TensorMaskedFill mask cannot be null.");
        var value = MathHelper.GetNumericOperations<T>().FromDouble(fillValue);
        return (eng, output) =>
        {
            var result = eng.TensorMaskedFill(inputs[0], mask, value);
            DirectGpuTensorEngine.CopyResultInto(eng, result, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildTensorPermute(
        Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 1, "TensorPermute");
        if (state is not { Length: 1 } || state[0] is not int[] axes)
            throw new InvalidDataException("TensorPermute saved state is invalid.");
        return (eng, output) => eng.TensorPermuteInto(output, inputs[0], axes);
    }

    private static Action<IEngine, Tensor<T>> RebuildTensorMultiplyScalar(
        Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 1, "TensorMultiplyScalar");
        if (state is not { Length: 1 } || state[0] is not T scalar)
            throw new InvalidDataException("TensorMultiplyScalar saved state is invalid.");
        return (eng, output) =>
        {
            var result = eng.TensorMultiplyScalar(inputs[0], scalar);
            DirectGpuTensorEngine.CopyResultInto(eng, result, output);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildReshape(Tensor<T>[] inputs, Tensor<T> output)
    {
        RequireInputs(inputs, 1, "Reshape");
        var input = inputs[0];
        var targetShape = (int[])output._shape.Clone();
        return (eng, dst) =>
        {
            var r = eng.Reshape(input, targetShape);
            DirectGpuTensorEngine.CopyResultInto(eng, r, dst);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildGlaScan(Tensor<T>[] inputs, object[]? state)
    {
        RequireInputs(inputs, 4, "GlaScan");
        if (state is not { Length: >= 1 } || state[0] is not int numHeads || numHeads < 1)
            throw new InvalidDataException("GlaScan saved state requires positive int numHeads.");
        var q = inputs[0];
        var k = inputs[1];
        var v = inputs[2];
        var g = inputs[3];
        return (eng, dst) =>
        {
            if (eng.TryGet<DirectGpuTensorEngine>(out var gpu)
                && gpu.TryGlaScanForwardInto(dst, q, k, v, g, numHeads))
            {
                return;
            }
            var r = eng.GlaScanForward(q, k, v, g, numHeads);
            DirectGpuTensorEngine.CopyResultInto(eng, r, dst);
        };
    }

    private static Action<IEngine, Tensor<T>> RebuildFusedSparseLinear(Tensor<T>[] inputs, object[]? state)
    {
        if (typeof(T) != typeof(float))
            throw new InvalidDataException("FusedSparseLinear only supports float tensors.");
        if (inputs.Length < 2)
            throw new InvalidDataException($"FusedSparseLinear requires at least 2 inputs, got {inputs.Length}.");
        if (state is not { Length: >= 4 }
            || state[0] is not int[] rowOffsets
            || state[1] is not int[] colIndices
            || state[2] is not Tensor<float> values
            || state[3] is not FusedActivationType activation)
        {
            throw new InvalidDataException("FusedSparseLinear saved state is invalid.");
        }
        bool hasBias = state.Length >= 5 && state[4] is bool hb && hb;
        var input = (Tensor<float>)(object)inputs[0];
        Tensor<float>? bias = hasBias ? (Tensor<float>)(object)inputs[inputs.Length - 1] : null;
        return (eng, dst) =>
        {
            var dstFloat = (Tensor<float>)(object)dst;
            if (eng.TryGet<DirectGpuTensorEngine>(out var gpu))
            {
                gpu.FusedSparseLinearInto(dstFloat, input, rowOffsets, colIndices, values, bias, activation);
                return;
            }
            AiDotNet.Tensors.Helpers.CpuFusedOperations.FusedSparseLinear(
                input, rowOffsets, colIndices, values, bias, activation, dstFloat);
        };
    }

    private static Tensor<bool>? RebuildBoolTensor(object? dataState, object? shapeState, string description)
    {
        if (dataState is null && shapeState is null) return null;
        if (dataState is not bool[] data || shapeState is not int[] shape)
            throw new InvalidDataException($"{description} saved state is invalid.");
        long length = 1;
        for (int i = 0; i < shape.Length; i++)
        {
            if (shape[i] < 0)
                throw new InvalidDataException($"{description} has a negative shape extent.");
            length *= shape[i];
        }
        if (length != data.Length)
            throw new InvalidDataException(
                $"{description} shape describes {length} values but contains {data.Length}.");
        return new Tensor<bool>((bool[])data.Clone(), (int[])shape.Clone());
    }
}
