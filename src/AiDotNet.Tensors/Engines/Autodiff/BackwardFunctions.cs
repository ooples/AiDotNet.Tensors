using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Autodiff;

/// <summary>
/// Mutable holder for a LayerNorm op's mean/variance, used so the lazy/compiled
/// realize-time forward can hand the correctly-shaped statistics to the backward
/// pass by reference. The eager path stores raw <see cref="Tensor{T}"/> directly;
/// the lazy path stores this holder (same instance for both savedState slots) and
/// the realize callback swaps in the fresh tensors each replay. This avoids the
/// trace-vs-replay rank mismatch (compile-time mean sized for [B], replay needs
/// [B,S]) that previously threw "Destination is too short" and silently disabled
/// the fused compiled-training path for every transformer.
/// </summary>
/// <summary>
/// Which one-sided STFT output an analysis adjoint is transposing.
/// </summary>
/// <remarks>
/// Magnitude and phase share every step of the adjoint except the per-bin coefficients that seed
/// the inverse transform, so they share one implementation and differ only by this.
/// </remarks>
internal enum StftAdjointTarget
{
    /// <summary>The magnitude <c>|C[k]|</c>.</summary>
    Magnitude,

    /// <summary>The wrapped phase <c>atan2(Im C[k], Re C[k])</c>.</summary>
    Phase
}

// Forward refreshes these statistics before any backward or statistic consumer reads them.
// Their values are replay scratch; only the immutable row count belongs to the objective signature.
internal sealed class LayerNormStateRef<T> : Compilation.ISignatureScratch
{
    internal LayerNormStateRef(int rows) => SignatureLength = rows;

    public int SignatureLength { get; }
    public Tensor<T>? Mean;
    public Tensor<T>? Variance;
}

// A lazy GroupNorm's per-(sample, group) statistics: the forward replaces them every replay, the backward and the
// statistic consumers read them. Only the immutable statistic count belongs to the objective signature.
internal sealed class GroupNormStateRef<T> : Compilation.ISignatureScratch
{
    private Tensor<T>? _mean;
    private Tensor<T>? _variance;

    internal GroupNormStateRef(int statistics) => SignatureLength = statistics;

    public int SignatureLength { get; }

    internal void Refresh(Tensor<T> mean, Tensor<T> variance)
    {
        if (mean.Length != SignatureLength || variance.Length != SignatureLength)
            throw new InvalidOperationException(
                $"GroupNorm replay produced {mean.Length} means and {variance.Length} variances; the recorded node holds {SignatureLength}.");
        if (_mean is { } previousMean && !ReferenceEquals(previousMean, mean)
            && previousMean._gpuBuffer is null && !previousMean.HasPendingGpuData)
        {
            TensorAllocator.Return(previousMean);
        }
        if (_variance is { } previousVariance && !ReferenceEquals(previousVariance, variance)
            && previousVariance._gpuBuffer is null && !previousVariance.HasPendingGpuData)
        {
            TensorAllocator.Return(previousVariance);
        }
        _mean = mean;
        _variance = variance;
    }

    internal Tensor<T> RequireMean() => _mean ?? throw new InvalidOperationException(
        "GroupNorm statistics were read before the node's forward ran (lazy/compiled-path wiring bug).");

    internal Tensor<T> RequireVariance() => _variance ?? throw new InvalidOperationException(
        "GroupNorm statistics were read before the node's forward ran (lazy/compiled-path wiring bug).");
}

/// <summary>
/// Contains backward function implementations for all differentiable engine operations.
/// Each method is a <see cref="BackwardFunction{T}"/> that computes input gradients
/// and accumulates them into the gradient dictionary.
/// </summary>
internal static partial class BackwardFunctions<T>
{
    /// <summary>
    /// A max pool recorded without indices (a compiled plan's lazy node): on a GPU engine in a resident step, the
    /// non-overlapping pool's input gradient comes from one kernel that finds each window's winner again from the input,
    /// written straight into the input's accumulator on its first contribution
    /// (<see cref="DirectGpuTensorEngine.TryMaxPool2DBackwardRecomputeResident{T}"/>); anything else runs
    /// <paramref name="fallback"/> (replaying the pool under a tape).
    /// </summary>
    internal static BackwardFunction<T> MaxPool2DRecomputeOnDeviceOr(int[] poolSize, int[] stride, BackwardFunction<T> fallback) =>
        (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            if (engine.TryGet<DirectGpuTensorEngine>(out var gpu) && !DifferentiableOps.IsRecording<T>() && !Compilation.GraphMode.IsActive)
            {
                var into = DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[0], engine, out bool add);
                if (gpu.TryMaxPool2DBackwardRecomputeResident(gradOutput, inputs[0], poolSize, stride, add ? null : into,
                        out var grad) && grad is not null)
                {
                    if (!add && into is not null && ReferenceEquals(grad, into))
                        DifferentiableOps.CommitDirectGradWrite(grads, inputs[0], into);
                    else
                        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
                    return;
                }
            }
            fallback(gradOutput, inputs, output, savedState, engine, grads);
        };
    /// <summary>
    /// A backward for a compiled-graph node whose op has a differentiable EAGER implementation but no dedicated graph
    /// backward: re-runs the op under a fresh <see cref="GradientTape{T}"/> and seeds that result with the node's
    /// output gradient, which yields exactly the vector-Jacobian product the tape path would. Graph nodes used to be
    /// recorded with a null backward in this situation, so every gradient through them was silently dropped in a
    /// compiled training plan. Costs one recompute of the op during backward.
    /// </summary>
    /// <param name="compute">Recomputes the op from the SAME input tensors the node records.</param>
    internal static BackwardFunction<T> ReplayUnderTape(Func<IEngine, Tensor<T>> compute)
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            // The tape the enclosing backward records on: the outer tape under createGraph, none otherwise.
            var outer = GradientTape<T>.Current;
            using (var tape = new GradientTape<T>())
            {
                var result = compute(engine);
                var g = tape.ComputeGradients(result, inputs, createGraph: false,
                    seedOverride: new[] { new KeyValuePair<Tensor<T>, Tensor<T>>(result, gradOutput) });
                // Accumulate while the inner tape is alive. Its gradients are GPU intermediates the tape releases on
                // dispose; reading them after the using block read a released buffer (inside a CUDA graph capture that
                // aborted the capture of every CNN training step - the compiled MaxPool backward replays through here).
                // But record the accumulation on the OUTER context: under a createGraph backward, AccumulateGrad's
                // out-of-place add belongs on the tape that survives, not on this one, which is disposed below.
                using (GradientTape<T>.RecordOn(outer))
                {
                    foreach (var input in inputs)
                    {
                        if (input is not null && g.TryGetValue(input, out var gi) && gi is not null)
                            DifferentiableOps.AccumulateGrad(grads, input, gi, engine);
                    }
                }
            }
        };

    // ──────────────────────────────────────────────────────────────
    // Trivial: gradient is grad_output or scaled grad_output
    // ──────────────────────────────────────────────────────────────

    /// <summary>d(a+b)/da = 1, d(a+b)/db = 1</summary>
    internal static void AddBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (DifferentiableOps.IsGradientRequired(inputs[0]))
            DifferentiableOps.AccumulateGrad(grads, inputs[0], gradOutput, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1]))
            DifferentiableOps.AccumulateGrad(grads, inputs[1], gradOutput, engine);
    }

    /// <summary>
    /// y = relu(a + b): dy/da = dy/db = 1 where y &gt; 0. The mask comes from the output (y &gt; 0 exactly where the sum
    /// is), so the forward keeps no pre-activation; one masked gradient serves both inputs.
    /// </summary>
    internal static void AddReluBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        bool needA = DifferentiableOps.IsGradientRequired(inputs[0]);
        bool needB = DifferentiableOps.IsGradientRequired(inputs[1]);
        if (!needA && !needB) return;
        var masked = engine.ReluBackward(gradOutput, output);
        if (needA) DifferentiableOps.AccumulateGrad(grads, inputs[0], masked, engine);
        if (needB) DifferentiableOps.AccumulateGrad(grads, inputs[1], masked, engine);
    }

    /// <summary>d(a-b)/da = 1, d(a-b)/db = -1</summary>
    internal static void SubtractBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (DifferentiableOps.IsGradientRequired(inputs[0]))
            DifferentiableOps.AccumulateGrad(grads, inputs[0], gradOutput, engine);
        if (!DifferentiableOps.IsGradientRequired(inputs[1]))
            return;
        if (!CreatesGraph
            && engine.TryGet<DirectGpuTensorEngine>(out var gpuSub)
            && DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[1], engine, out bool addSub) is { } targetSub
            && gpuSub.TryExecuteNegateInto(targetSub, gradOutput, addSub))
        {
            if (!addSub)
                DifferentiableOps.CommitDirectGradWrite(grads, inputs[1], targetSub);
            return;
        }
        var negGrad = engine.TensorNegate(gradOutput);
        // Phase B.2: pool the negate scratch when accumulation consumed it.
        if (DifferentiableOps.AccumulateGradPoolable(grads, inputs[1], negGrad, engine))
            TensorPool<T>.Return(negGrad);
    }

    /// <summary>d(-x)/dx = -1</summary>
    internal static void NegateBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (!CreatesGraph
            && engine.TryGet<DirectGpuTensorEngine>(out var gpuNeg)
            && DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[0], engine, out bool addNeg) is { } targetNeg
            && gpuNeg.TryExecuteNegateInto(targetNeg, gradOutput, addNeg))
        {
            if (!addNeg)
                DifferentiableOps.CommitDirectGradWrite(grads, inputs[0], targetNeg);
            return;
        }
        var negGrad = engine.TensorNegate(gradOutput);
        if (DifferentiableOps.AccumulateGradPoolable(grads, inputs[0], negGrad, engine))
            TensorPool<T>.Return(negGrad);
    }
    /// <summary>d(x+s)/dx = 1</summary>
    internal static void AddScalarBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        DifferentiableOps.AccumulateGrad(grads, inputs[0], gradOutput, engine);
    }

    /// <summary>d(x-s)/dx = 1</summary>
    internal static void SubtractScalarBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        DifferentiableOps.AccumulateGrad(grads, inputs[0], gradOutput, engine);
    }

    /// <summary>d(x*s)/dx = s (scalar stored in savedState[0])</summary>
    internal static void MultiplyScalarBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var scalar = (T)savedState[0];
        // A compiled first write already has a destination for the entire scaled gradient.
        if (!gradOutput.IsSparse && engine.Unwrap().GetType() == typeof(CpuEngine) &&
            DifferentiableOps.TryGetDirectGradTarget(grads, inputs[0], engine, out _, gradOutput, firstWriteOnly: true) is { } target)
        {
            engine.TensorMultiplyScalarInto(target, gradOutput, scalar);
            target.IncrementVersion();
            return;
        }
        var grad = engine.TensorMultiplyScalar(gradOutput, scalar);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>d(x/s)/dx = 1/s (scalar stored in savedState[0])</summary>
    internal static void DivideScalarBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var scalar = (T)savedState[0];
        var numOps = MathHelper.GetNumericOperations<T>();
        var invScalar = numOps.Divide(numOps.One, scalar);
        var grad = engine.TensorMultiplyScalar(gradOutput, invScalar);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // ──────────────────────────────────────────────────────────────
    // Element-wise: gradient depends on inputs/outputs
    // ──────────────────────────────────────────────────────────────

    /// <summary>d(a*b)/da = grad*b, d(a*b)/db = grad*a</summary>
    internal static void MultiplyBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        bool needA = DifferentiableOps.IsGradientRequired(inputs[0]);
        bool needB = DifferentiableOps.IsGradientRequired(inputs[1]);
        if (!needA && !needB)
            return;

        // See AlignGradRank: a rank-0 operand paired with a rank-1 [1] seed would otherwise throw.
        gradOutput = AlignGradRank(engine, gradOutput, inputs[0]);

        if (ReferenceEquals(inputs[0], inputs[1]))
        {
            var numOps = MathHelper.GetNumericOperations<T>();
            var doubled = engine.TensorMultiplyScalar(engine.TensorMultiply(gradOutput, inputs[0]), numOps.FromDouble(2.0));
            if (DifferentiableOps.AccumulateGradPoolable(grads, inputs[0], doubled, engine))
                TensorPool<T>.Return(doubled);
            return;
        }

        if (!CreatesGraph && engine.TryGet<DirectGpuTensorEngine>(out var gpuMul))
        {
            if (needA && !needB)
            {
                if (DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[0], engine, out bool addA) is { } intoA
                    && gpuMul.TryExecuteMultiplyOneSidedInto(gradOutput, inputs[1], intoA, addA, out var directA)
                    && directA is not null)
                {
                    DifferentiableOps.CommitDirectGradWrite(grads, inputs[0], intoA);
                    return;
                }
            }
            else if (!needA && needB)
            {
                if (DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[1], engine, out bool addB) is { } intoB
                    && gpuMul.TryExecuteMultiplyOneSidedInto(gradOutput, inputs[0], intoB, addB, out var directB)
                    && directB is not null)
                {
                    DifferentiableOps.CommitDirectGradWrite(grads, inputs[1], intoB);
                    return;
                }
            }
        }

        if (needA)
        {
            var gradA = engine.TensorMultiply(gradOutput, inputs[1]);
            if (DifferentiableOps.AccumulateGradPoolable(grads, inputs[0], gradA, engine))
                TensorPool<T>.Return(gradA);
        }
        if (needB)
        {
            var gradB = engine.TensorMultiply(gradOutput, inputs[0]);
            if (DifferentiableOps.AccumulateGradPoolable(grads, inputs[1], gradB, engine))
                TensorPool<T>.Return(gradB);
        }
    }

    /// <summary>d(a/b)/da = grad/b, d(a/b)/db = -grad*a/(b*b)</summary>
    /// <summary>
    /// Reshapes an upstream gradient to an operand's shape when the two describe the SAME number of
    /// elements but different ranks, e.g. a rank-1 <c>[1]</c> seed against a rank-0 <c>[]</c> operand.
    /// </summary>
    /// <remarks>
    /// Elementwise backward functions divide/multiply the upstream gradient by an operand directly,
    /// which requires matching shapes. A rank-0 result (any full reduction with
    /// <c>keepDims: false</c>) receives a rank-1 <c>[1]</c> seed gradient from the tape, so those ops
    /// threw "Tensor shapes must match. Got [1] and []" from inside ComputeGradients -- turning a
    /// perfectly valid loss into an exception mid-training-step. Because the element count is
    /// identical, a reshape is exact and loses nothing; anything that is NOT a pure rank mismatch is
    /// left untouched so genuine shape errors still surface.
    /// </remarks>
    private static Tensor<T> AlignGradRank(IEngine engine, Tensor<T> grad, Tensor<T> operand)
    {
        if (grad.Shape.Length == operand.Shape.Length || grad.Length != operand.Length)
        {
            return grad;
        }

        return engine.Reshape(grad, (int[])operand._shape.Clone());
    }

    internal static void DivideBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // The forward divide requires a and b to share a shape, so aligning against inputs[0] is
        // enough to make every product/quotient below shape-consistent.
        gradOutput = AlignGradRank(engine, gradOutput, inputs[0]);
        bool needA = DifferentiableOps.IsGradientRequired(inputs[0]);
        bool needB = DifferentiableOps.IsGradientRequired(inputs[1]);
        if (!needA || !needB)
        {
            // Only one side is required (issue #1855): form just that gradient.
            if (needA)
            {
                var onlyA = engine.TensorDivide(gradOutput, inputs[1]);
                if (DifferentiableOps.AccumulateGradPoolable(grads, inputs[0], onlyA, engine))
                    TensorPool<T>.Return(onlyA);
            }
            else if (needB)
            {
                var posOnlyB = engine.TensorMultiply(gradOutput, inputs[0]);
                var negOnlyB = engine.TensorNegate(posOnlyB);
                var bSquaredOnlyB = engine.TensorMultiply(inputs[1], inputs[1]);
                var onlyB = engine.TensorDivide(negOnlyB, bSquaredOnlyB);
                // Local intermediates, consumed by the divide: pooled as in the two-gradient path below.
                TensorPool<T>.Return(bSquaredOnlyB);
                TensorPool<T>.Return(posOnlyB);
                TensorPool<T>.Return(negOnlyB);
                if (DifferentiableOps.AccumulateGradPoolable(grads, inputs[1], onlyB, engine))
                    TensorPool<T>.Return(onlyB);
            }
            return;
        }

        var gradA = engine.TensorDivide(gradOutput, inputs[1]);
        var bSquared = engine.TensorMultiply(inputs[1], inputs[1]);
        var posGradA = engine.TensorMultiply(gradOutput, inputs[0]);
        var negGradA = engine.TensorNegate(posGradA);
        // Phase B.2: bSquared, posGradA, negGradA are all local intermediates
        // — pool them after their single use. Their fates after consumption
        // by TensorDivide are not visible to AccumulateGrad.
        var gradB = engine.TensorDivide(negGradA, bSquared);
        TensorPool<T>.Return(bSquared);
        TensorPool<T>.Return(posGradA);
        TensorPool<T>.Return(negGradA);
        if (DifferentiableOps.AccumulateGradPoolable(grads, inputs[0], gradA, engine))
            TensorPool<T>.Return(gradA);
        if (DifferentiableOps.AccumulateGradPoolable(grads, inputs[1], gradB, engine))
            TensorPool<T>.Return(gradB);
    }

    /// <summary>d(exp(x))/dx = grad * exp(x) = grad * output</summary>
    internal static void ExpBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        gradOutput = AlignGradRank(engine, gradOutput, output);
        if (TryHostUnaryBackward(HostUnaryGradient.Exp, gradOutput, inputs[0], output, engine, grads)) return;
        var grad = engine.TensorMultiply(gradOutput, output);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>d(log(x))/dx = grad / x</summary>
    internal static void LogBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        gradOutput = AlignGradRank(engine, gradOutput, inputs[0]);
        if (TryHostUnaryBackward(HostUnaryGradient.Log, gradOutput, inputs[0], output, engine, grads)) return;
        var grad = engine.TensorDivide(gradOutput, inputs[0]);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>d(sqrt(x))/dx = grad / (2 * sqrt(x)) = grad / (2 * output)</summary>
    internal static void SqrtBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TryHostUnaryBackward(HostUnaryGradient.Sqrt, gradOutput, inputs[0], output, engine, grads)) return;
        var numOps = MathHelper.GetNumericOperations<T>();
        var two = numOps.FromDouble(2.0);
        var twoOutput = engine.TensorMultiplyScalar(output, two);
        var grad = engine.TensorDivide(gradOutput, twoOutput);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>d(|x|)/dx = grad * sign(x)</summary>
    internal static void AbsBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TryHostUnaryBackward(HostUnaryGradient.Abs, gradOutput, inputs[0], output, engine, grads)) return;
        var signTensor = engine.TensorSign(inputs[0]);
        var grad = engine.TensorMultiply(gradOutput, signTensor);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>d(x^p)/dx = grad * p * x^(p-1) (exponent stored in savedState[0])</summary>
    internal static void PowerBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var exponent = (T)savedState[0];
        var expMinus1 = numOps.Subtract(exponent, numOps.One);
        var xPowExpMinus1 = engine.TensorPower(inputs[0], expMinus1);
        var scaled = engine.TensorMultiplyScalar(xPowExpMinus1, exponent);
        var grad = engine.TensorMultiply(gradOutput, scaled);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>d(base^exp)/d(base) = grad * exp * base^(exp-1), for element-wise tensor power</summary>
    internal static void PowerTensorBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var bases = inputs[0];
        var exponents = inputs[1];

        if (DifferentiableOps.IsGradientRequired(bases))
        {
            // d/d(base) = grad * exp * base^(exp - 1)
            var expMinus1 = engine.TensorAddScalar(exponents, numOps.FromDouble(-1.0));
            var basePow = engine.TensorPower(bases, expMinus1);
            var scaled = engine.TensorMultiply(exponents, basePow);
            var gradBase = engine.TensorMultiply(gradOutput, scaled);
            DifferentiableOps.AccumulateGrad(grads, bases, gradBase, engine);
        }

        if (DifferentiableOps.IsGradientRequired(exponents))
        {
            // d/d(exp) = grad * base^exp * ln(base)
            var logBase = engine.TensorLog(bases);
            var dExp = engine.TensorMultiply(output, logBase);
            var gradExp = engine.TensorMultiply(gradOutput, dExp);
            DifferentiableOps.AccumulateGrad(grads, exponents, gradExp, engine);
        }
    }

    /// <summary>d(sin(x))/dx = grad * cos(x)</summary>
    internal static void SinBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var cosX = engine.TensorCos(inputs[0]);
        var grad = engine.TensorMultiply(gradOutput, cosX);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>d(cos(x))/dx = -grad * sin(x)</summary>
    internal static void CosBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var sinX = engine.TensorSin(inputs[0]);
        var negSinX = engine.TensorNegate(sinX);
        var grad = engine.TensorMultiply(gradOutput, negSinX);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>d(asin(x))/dx = grad / sqrt(1 - x^2)</summary>
    internal static void AsinBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var grad = engine.TensorMultiply(gradOutput, InverseSqrtOneMinusSquare(inputs[0], engine));
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>d(acos(x))/dx = -grad / sqrt(1 - x^2)</summary>
    internal static void AcosBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var slope = engine.TensorNegate(InverseSqrtOneMinusSquare(inputs[0], engine));
        var grad = engine.TensorMultiply(gradOutput, slope);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>d(atan(x))/dx = grad / (1 + x^2)</summary>
    internal static void AtanBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var x = inputs[0];
        var denominator = engine.TensorAddScalar(engine.TensorMultiply(x, x), numOps.One);
        var grad = engine.TensorDivide(gradOutput, denominator);
        DifferentiableOps.AccumulateGrad(grads, x, grad, engine);
    }

    /// <summary>d(atanh(x))/dx = grad / (1 - x^2)</summary>
    internal static void AtanhBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var x = inputs[0];
        var denominator = engine.ScalarMinusTensor(numOps.One, engine.TensorMultiply(x, x));
        var grad = engine.TensorDivide(gradOutput, denominator);
        DifferentiableOps.AccumulateGrad(grads, x, grad, engine);
    }

    /// <summary>
    /// The write-back of an in-place op: the tensor now holds the op's result, so its gradient is the result's.
    /// </summary>
    internal static void InPlaceAssignBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
        => DifferentiableOps.AccumulateGrad(grads, inputs[0], gradOutput, engine);

    /// <summary>d(acosh(x))/dx = grad / sqrt(x^2 - 1)</summary>
    internal static void AcoshBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var x = inputs[0];
        var denominator = engine.TensorSqrt(engine.TensorAddScalar(engine.TensorMultiply(x, x), numOps.Negate(numOps.One)));
        DifferentiableOps.AccumulateGrad(grads, x, engine.TensorDivide(gradOutput, denominator), engine);
    }

    /// <summary>d(asinh(x))/dx = grad / sqrt(x^2 + 1)</summary>
    internal static void AsinhBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var x = inputs[0];
        var denominator = engine.TensorSqrt(engine.TensorAddScalar(engine.TensorMultiply(x, x), numOps.One));
        DifferentiableOps.AccumulateGrad(grads, x, engine.TensorDivide(gradOutput, denominator), engine);
    }

    /// <summary>d(2^x)/dx = grad * 2^x * ln 2, from the saved output.</summary>
    internal static void Exp2Backward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var slope = engine.TensorMultiplyScalar(output, numOps.FromDouble(0.69314718055994530942));
        DifferentiableOps.AccumulateGrad(grads, inputs[0], engine.TensorMultiply(gradOutput, slope), engine);
    }

    /// <summary>d(e^x - 1)/dx = grad * e^x = grad * (output + 1)</summary>
    internal static void Expm1Backward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var slope = engine.TensorAddScalar(output, numOps.One);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], engine.TensorMultiply(gradOutput, slope), engine);
    }

    /// <summary>d(log10(x))/dx = grad / (x ln 10)</summary>
    internal static void Log10Backward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var x = inputs[0];
        var denominator = engine.TensorMultiplyScalar(x, numOps.FromDouble(2.30258509299404568402));
        DifferentiableOps.AccumulateGrad(grads, x, engine.TensorDivide(gradOutput, denominator), engine);
    }

    /// <summary>d(log(1 + x))/dx = grad / (1 + x)</summary>
    internal static void Log1pBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var x = inputs[0];
        DifferentiableOps.AccumulateGrad(grads, x, engine.TensorDivide(gradOutput, engine.TensorAddScalar(x, numOps.One)), engine);
    }

    /// <summary>d(log2(x))/dx = grad / (x ln 2)</summary>
    internal static void Log2Backward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var x = inputs[0];
        var denominator = engine.TensorMultiplyScalar(x, numOps.FromDouble(0.69314718055994530942));
        DifferentiableOps.AccumulateGrad(grads, x, engine.TensorDivide(gradOutput, denominator), engine);
    }

    /// <summary>d(x^-1/2)/dx = -grad / 2 * x^-3/2 = -grad / 2 * output^3</summary>
    internal static void RsqrtBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (!DifferentiableOps.IsGradientRequired(inputs[0]))
            return;
        var numOps = MathHelper.GetNumericOperations<T>();
        // Associate gradOutput * output first so zero or O(1/output) upstream gradients (e.g. x / sqrt(max(||x||^2, 1e-30f)))
        // never overflow output^3 -> +Infinity in float32 before multiplying by gradOutput.
        var step1 = engine.TensorMultiply(gradOutput, output);
        var step2 = engine.TensorMultiply(step1, output);
        var step3 = engine.TensorMultiply(step2, output);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], engine.TensorMultiplyScalar(step3, numOps.FromDouble(-0.5)), engine);
    }

    /// <summary>d(tan(x))/dx = grad * (1 + tan(x)^2), from the saved output.</summary>
    internal static void TanBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var slope = engine.TensorAddScalar(engine.TensorMultiply(output, output), numOps.One);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], engine.TensorMultiply(gradOutput, slope), engine);
    }

    /// <summary>trunc is piecewise constant: zero gradient, written exactly as <see cref="SignBackward"/> writes it.</summary>
    internal static void TruncBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
        => SignBackward(gradOutput, inputs, output, savedState, engine, grads);

    /// <summary>
    /// d(atan2(y, x))/dy = grad * x / (x^2 + y^2), d/dx = -grad * y / (x^2 + y^2).
    /// </summary>
    /// <remarks>
    /// The four-quadrant form differs from atan(y/x) in its value but not in its derivative, which
    /// is what makes it usable in a loss: the branch cut moves, the slope does not.
    /// </remarks>
    internal static void Atan2Backward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var y = inputs[0];
        var x = inputs[1];

        bool needY = DifferentiableOps.IsGradientRequired(y);
        bool needX = DifferentiableOps.IsGradientRequired(x);
        if (!needY && !needX) return;
        var denominator = engine.TensorAdd(engine.TensorMultiply(x, x), engine.TensorMultiply(y, y));

        if (needY)
        {
            var gradY = engine.TensorDivide(engine.TensorMultiply(gradOutput, x), denominator);
            DifferentiableOps.AccumulateGrad(grads, y, gradY, engine);
        }

        if (needX)
        {
            var gradX = engine.TensorNegate(engine.TensorDivide(engine.TensorMultiply(gradOutput, y), denominator));
            DifferentiableOps.AccumulateGrad(grads, x, gradX, engine);
        }
    }

    /// <summary>
    /// 1 / sqrt(1 - x^2), the slope shared by arcsine and arccosine up to a sign.
    /// </summary>
    private static Tensor<T> InverseSqrtOneMinusSquare(Tensor<T> x, IEngine engine)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        // 1 - x^2 as one-plus-negative-square: the engine has no subtract-from-scalar.
        var oneMinusSquare = engine.TensorAddScalar(engine.TensorNegate(engine.TensorMultiply(x, x)), numOps.One);

        return engine.TensorReciprocal(engine.TensorSqrt(oneMinusSquare));
    }

    /// <summary>d(clamp(x, min, max))/dx = grad where min &lt; x &lt; max, else 0</summary>
    internal static void ClampBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // d/dx clamp(x, min, max) = 1 if min <= x <= max, else 0
        // Compute via: mask = (x >= min) * (x <= max), then grad * mask
        var numOps = MathHelper.GetNumericOperations<T>();
        if (TryHostUnaryBackward(HostUnaryGradient.Clamp, gradOutput, inputs[0], output, engine, grads,
                (double)savedState[0], (double)savedState[1]))
            return;
        double minDouble = (double)savedState[0];
        double maxDouble = (double)savedState[1];
        if (!CreatesGraph && !DifferentiableOps.IsRecording<T>()
            && engine.TryGet<DirectGpuTensorEngine>(out var gpu)
            && gpu.TryClampBackwardOnDevice(gradOutput, inputs[0], output, (float)minDouble, (float)maxDouble) is { } deviceGrad)
        {
            DifferentiableOps.AccumulateGrad(grads, inputs[0], deviceGrad, engine);
            return;
        }
        var min = numOps.FromDouble(minDouble);
        var max = numOps.FromDouble(maxDouble);

        // Clamp the input to [min, max], compare with original — equal means in range
        var clamped = engine.TensorClamp(inputs[0], min, max);
        // Where clamped == input, gradient passes through; otherwise zero
        var diff = engine.TensorSubtract(clamped, inputs[0]);
        var absDiff = engine.TensorAbs(diff);
        // absDiff is 0 where in range, nonzero where clamped — use as mask
        // Create ones tensor and subtract the sign of absDiff
        var ones = engine.TensorAddScalar(engine.TensorMultiplyScalar(absDiff, numOps.Zero), numOps.One);
        var sign = engine.TensorSign(absDiff);
        var mask = engine.TensorSubtract(ones, sign);
        var grad = engine.TensorMultiply(gradOutput, mask);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // ──────────────────────────────────────────────────────────────
    // Activations: delegate to engine backward methods
    // ──────────────────────────────────────────────────────────────

    /// <summary>Uses engine.ReluBackward(gradOutput, input)</summary>
    internal static void ReLUBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        LayerStatisticsCapture<T>.OnActivationBackward(inputs[0], output, FusedActivationType.ReLU);
        // In a resident step a first contribution is written straight into the input's gradient accumulator.
        if (engine.TryGet<DirectGpuTensorEngine>(out var gpu) && !DifferentiableOps.IsRecording<T>() && !Compilation.GraphMode.IsActive
            && DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[0], engine, out bool add) is { } into && !add
            && gpu.TryReluBackwardInto(gradOutput, inputs[0], into))
        {
            DifferentiableOps.CommitDirectGradWrite(grads, inputs[0], into);
            return;
        }
        var x = inputs[0];
        // A fixed mask of the upstream gradient: under create-graph it stays connected to the upstream gradient, and
        // its derivative in x is zero (away from 0), as torch's threshold_backward.
        var grad = CreatesGraph ? ReLUBackwardCreateGraph(gradOutput, engine, x) : engine.ReluBackward(gradOutput, x);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of ReLUBackward, kept out of it so its first-order path allocates no closure.
    private static Tensor<T> ReLUBackwardCreateGraph(Tensor<T> gradOutput, IEngine engine, Tensor<T> x)
        => DiagonalLinearGrad("ReluBackward", gradOutput, engine, (e, w) => e.ReluBackward(w, x));

    /// <summary>Uses engine.SigmoidBackward(gradOutput, output)</summary>
    internal static void SigmoidBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        LayerStatisticsCapture<T>.OnActivationBackward(inputs[0], output, FusedActivationType.Sigmoid);
        // Under create-graph: g·y·(1 - y) from recorded ops, differentiable in g and (through y) in x.
        var grad = CreatesGraph
            ? engine.TensorMultiply(gradOutput, engine.TensorMultiply(output, OneMinus(engine, output)))
            : engine.SigmoidBackward(gradOutput, output);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>Uses engine.TanhBackward(gradOutput, output)</summary>
    internal static void TanhBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        LayerStatisticsCapture<T>.OnActivationBackward(inputs[0], output, FusedActivationType.Tanh);
        // Under create-graph: g·(1 - y²) from recorded ops, differentiable in g and (through y) in x.
        var grad = CreatesGraph
            ? engine.TensorMultiply(gradOutput, OneMinus(engine, engine.TensorMultiply(output, output)))
            : engine.TanhBackward(gradOutput, output);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>Uses engine.GeluBackward(gradOutput, input)</summary>
    internal static void GELUBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        LayerStatisticsCapture<T>.OnActivationBackward(inputs[0], output, FusedActivationType.GELU);
        var grad = CreatesGraph
            ? engine.TensorMultiply(gradOutput, GeluTanhDerivativeRecorded(engine, inputs[0]))
            : engine.GeluBackward(gradOutput, inputs[0]);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>Uses engine.LeakyReluBackward(gradOutput, input, negativeSlope)</summary>
    internal static void LeakyReLUBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var negativeSlope = (double)savedState[0];
        var x = inputs[0];
        var grad = CreatesGraph ? LeakyReLUBackwardCreateGraph(gradOutput, engine, x, negativeSlope) : engine.LeakyReluBackward(gradOutput, x, negativeSlope);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of LeakyReLUBackward, kept out of it so its first-order path allocates no closure.
    private static Tensor<T> LeakyReLUBackwardCreateGraph(
            Tensor<T> gradOutput,
            IEngine engine,
            Tensor<T> x,
            double negativeSlope)
        => DiagonalLinearGrad("LeakyReluBackward", gradOutput, engine, (e, w) => e.LeakyReluBackward(w, x, negativeSlope));

    /// <summary>Swish backward: d(x*sigmoid(x))/dx = sigmoid(x) + x*sigmoid(x)*(1-sigmoid(x))</summary>
    internal static void SwishBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        LayerStatisticsCapture<T>.OnActivationBackward(inputs[0], output, FusedActivationType.Swish);
        if (!DifferentiableOps._isBackwardCreateGraph)
        {
            // One fused kernel (IEngine.SwishBackward) instead of 6 element-wise ops and their temporaries. A create-graph
            // backward keeps the composite below: its ops are recorded so the gradient can be differentiated again.
            DifferentiableOps.AccumulateGrad(grads, inputs[0], engine.SwishBackward(gradOutput, inputs[0]), engine);
            return;
        }
        var numOps = MathHelper.GetNumericOperations<T>();
        var sig = engine.Sigmoid(inputs[0]);
        // 1 - sig as device ops: a host tensor of ones (CreateOnes) forced an upload per step - illegal inside a
        // whole-step capture - and sent the subtract to the CPU engine.
        var oneMinusSig = engine.TensorAddScalar(engine.TensorNegate(sig), numOps.One);
        var xTimesSig = engine.TensorMultiply(inputs[0], sig);
        var xSigOneMinusSig = engine.TensorMultiply(xTimesSig, oneMinusSig);
        var derivative = engine.TensorAdd(sig, xSigOneMinusSig);
        var grad = engine.TensorMultiply(gradOutput, derivative);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>Mish backward: d(x*tanh(softplus(x)))/dx</summary>
    internal static void MishBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (!DifferentiableOps._isBackwardCreateGraph)
        {
            // One fused kernel (IEngine.MishBackward) instead of 11 element-wise ops and their temporaries. A create-graph
            // backward keeps the composite below: its ops are recorded so the gradient can be differentiated again.
            DifferentiableOps.AccumulateGrad(grads, inputs[0], engine.MishBackward(gradOutput, inputs[0]), engine);
            return;
        }
        var numOps = MathHelper.GetNumericOperations<T>();
        // softplus = log(1 + exp(x))
        var expX = engine.TensorExp(inputs[0]);
        var onePlusExp = engine.TensorAddScalar(expX, numOps.One);   // device op; no host tensor of ones
        var softplus = engine.TensorLog(onePlusExp);
        var tanhSp = engine.Tanh(softplus);
        // sigmoid = exp(x) / (1 + exp(x))
        var sigmoid = engine.TensorDivide(expX, onePlusExp);
        // d(tanh(sp))/dx = (1 - tanh(sp)^2) * sigmoid
        var tanhSq = engine.TensorMultiply(tanhSp, tanhSp);
        var oneMinusTanhSq = engine.TensorAddScalar(engine.TensorNegate(tanhSq), numOps.One);
        var dtanhDx = engine.TensorMultiply(oneMinusTanhSq, sigmoid);
        // d(mish)/dx = tanh(sp) + x * dtanh/dx
        var xDtanh = engine.TensorMultiply(inputs[0], dtanhDx);
        var derivative = engine.TensorAdd(tanhSp, xDtanh);
        var grad = engine.TensorMultiply(gradOutput, derivative);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>Uses engine.SoftmaxBackward(gradOutput, output, axis)</summary>
    internal static void SoftmaxBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var axis = (int)savedState[0];
        Tensor<T> grad;
        if (!CreatesGraph
            && engine.TryGet<DirectGpuTensorEngine>(out var gpuSm)
            && DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[0], engine, out bool addSm) is { } targetSm
            && gpuSm.TryExecuteSoftmaxBackwardInto(targetSm, gradOutput, output, axis, addSm))
        {
            if (!addSm)
                DifferentiableOps.CommitDirectGradWrite(grads, inputs[0], targetSm);
            return;
        }
        if (CreatesGraph)
        {
            // y ⊙ (g - Σ_axis g ⊙ y) from recorded ops, differentiable in g and (through y) in x.
            var gy = engine.TensorMultiply(gradOutput, output);
            var s = engine.ReduceSum(gy, new[] { axis < 0 ? axis + output.Rank : axis }, keepDims: true);
            grad = engine.TensorSubtract(gy, engine.TensorMultiply(output, engine.TensorBroadcastTo(s, output._shape)));
        }
        else
        {
            grad = engine.SoftmaxBackward(gradOutput, output, axis);
        }
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>ELU backward: grad * (output > 0 ? 1 : output + alpha)</summary>
    internal static void ELUBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // On the GPU engine use the device kernel: the host loop below reads every output element back
        // (GetFlat on a resident tensor) and re-uploads the derivative for the multiply. All engine kernels now use
        // this function's convention (the alpha branch at exactly x == 0, as PyTorch does). The device kernel
        // is float-only, so every other element type keeps the dtype-generic host path below.
        if (CreatesGraph)
        {
            // Under create-graph: g ⊙ (y > 0 ? 1 : y + α), the branch mask constant and y the recorded output, whose own
            // derivative (α·eˣ = y + α on the negative branch) carries the second order. (The mask reads the output, as
            // the host path below does: y > 0 exactly when x > 0.)
            var positive = ConstantMask(output, v => v > 0);
            var alphaShifted = engine.TensorAddScalar(output, MathHelper.GetNumericOperations<T>().FromDouble((double)savedState[0]));
            var slope = engine.TensorAdd(positive, engine.TensorMultiply(OneMinus(engine, positive), alphaShifted));
            DifferentiableOps.AccumulateGrad(grads, inputs[0], engine.TensorMultiply(gradOutput, slope), engine);
            return;
        }
        if (typeof(T) == typeof(float))
        {
            var eluGrad = engine.EluBackward(gradOutput, inputs[0], output, (double)savedState[0]);
            if (DifferentiableOps.AccumulateGradPoolable(grads, inputs[0], eluGrad, engine))
                TensorPool<T>.Return(eluGrad);
            return;
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        var alpha = numOps.FromDouble((double)savedState[0]);
        var derivative = TensorPool<T>.RentZeroed(output._shape);
        // Phase C.2: derivative computation is per-element independent.
        // Chunk into rows of 1024 elements for parallel dispatch via
        // BackwardParallel.ForRows (gated on MinWorkForParallel = 64K).
        int len = output.Length;
        int chunkSize = Math.Max(1024, (len + 31) / 32);
        int numChunks = (len + chunkSize - 1) / chunkSize;
        BackwardParallel.ForRows(numChunks, chunkSize * 2L, chunk =>
        {
            int start = chunk * chunkSize;
            int end = Math.Min(start + chunkSize, len);
            for (int i = start; i < end; i++)
            {
                var val = output.GetFlat(i);
                if (numOps.GreaterThan(val, numOps.Zero))
                    derivative.SetFlat(i, numOps.One);
                else
                    derivative.SetFlat(i, numOps.Add(val, alpha));
            }
        });
        var grad = engine.TensorMultiply(gradOutput, derivative);
        // Phase B.2: pool the derivative scratch — it was consumed by
        // TensorMultiply and never referenced again. Safe regardless of
        // accumulation outcome (this is a local intermediate, not the
        // grad we're accumulating).
        TensorPool<T>.Return(derivative);
        if (DifferentiableOps.AccumulateGradPoolable(grads, inputs[0], grad, engine))
            TensorPool<T>.Return(grad);
    }

    // ──────────────────────────────────────────────────────────────
    // Matrix operations
    // ──────────────────────────────────────────────────────────────

    // The two GEMMs of a 2-D matmul backward, Y[M,N] = X[M,K]·W[K,N]. SimdGemm.Sgemm carries the backward routes
    // (large-K split for Xᵀ·dY, tall-M for dY·Wᵀ, the direct kernels) that the packed BlasManaged GEMM these used did
    // not. Measured on a 3950X (ms, BlasManaged DisableAutotune vs SimdGemm): dX = dY·Wᵀ 1.55 vs 1.30, 4.26 vs 3.00,
    // 2.77 vs 1.85 at M = 1024-4096, and never slower at those widths; dW = Xᵀ·dY 7.28 vs 2.43 at M = 4096 (the large-K
    // split), but 0.35 vs 0.68 at M = 256, and SimdGemm's transposed-A path without the split was 11x slower on a tied
    // LM head's vocabulary-wide weight gradient, so dW takes SimdGemm only where that split applies.
    private const int BackwardInputGradientSimdMaxN = 4096;

    // dX = dY·Wᵀ through SimdGemm's transposed-B path is a dot-product kernel on AVX2 lanes. Transposing W once
    // (k·n floats, 1/m of the product) and running the plain NN product reaches the direct kernels instead, which
    // are 512-bit where the host has AVX-512. In-process on 4-thread runners, min of 25 (ms, current vs
    // transpose+NN, PyTorch's dY.mm(W.t())):
    // (layers named in -> out, so n is the out width; m = 128, 64 for 3136 -> 128):
    //   EPYC 9V45   784->512 0.458 vs 0.261 (0.530), 512->256 0.163 vs 0.108 (0.179), 3136->128 0.239 vs 0.155 (0.283)
    //   EPYC 9V74   784->512 0.683 vs 0.522 (0.675), 512->256 0.225 vs 0.183 (0.222), 3136->128 0.382 vs 0.332 (0.348)
    //   EPYC 7763 (AVX2) wins only at reduction depth 512 (0.82-0.90 vs 0.61-0.63, PyTorch 0.78) and on narrow
    //   heads (n = 10: 0.0128 vs 0.0114); at depth 128 and 256 it loses (0.355 vs 0.41, 0.235 vs 0.27).
    // The transpose is amortised only over enough rows, hence the m floor.
    private const int BackwardInputGradientTransposeMinM = 64;

    /// <summary>Test observable: input gradients this thread formed through the transposed-W NN product.</summary>
    [ThreadStatic] internal static long t_transposedWInputGradientRuns;

    // The transposed copy of W is rented per call. Above this size the shared pool does not reliably keep it between
    // training steps (a Gen2 collection trims large arrays), so every backward allocated it afresh: FasterRCNN's fc6
    // weight [12544, 1024] cost 51 MB per step in an allocation trace. There the transposed-B kernel is as fast
    // (66 rows: 41.9 vs 44.4 ms; fc7 [1024, 1024]: 1.9 vs 2.5 ms) and needs no buffer.
    private const long BackwardInputGradientTransposeMaxElements = 1L << 20;

    internal static bool BackwardInputGradientPrefersTransposedW(int m, int n, int k)
        => (long)k * n <= BackwardInputGradientTransposeMaxElements && BackwardInputGradientPrefersTransposedW(m, n);

    internal static bool BackwardInputGradientPrefersTransposedW(int m, int n)
    {
#if NET9_0_OR_GREATER
        bool vector512 = SimdGemm.UseVector512Direct;
#else
        const bool vector512 = false;
#endif
        return m >= BackwardInputGradientTransposeMinM
            && (vector512 || n >= 512 || n <= BackwardNarrowWeightGradientMaxN);
    }

    internal static void BackwardGemmInputGradient(float[] dY, float[] w, float[] dX, int m, int k, int n)
    {
        if (n <= BackwardInputGradientSimdMaxN)
        {
#if NET9_0_OR_GREATER
            // AVX-512: the transpose fused into the direct tiles' strip packing (no serial pass over W first).
            if (m >= BackwardInputGradientTransposeMinM
                && SimdGemm.TrySgemmDirectParallel2DTransB(dY.AsSpan(0, m * n), w.AsSpan(0, k * n), dX.AsSpan(0, m * k),
                    m, n, k, allowParallel: SimdGemm.UseParallelGemm))
                return;
#endif
#if NET5_0_OR_GREATER
            if (BackwardInputGradientPrefersTransposedW(m, n, k))
            {
                t_transposedWInputGradientRuns++;
                float[] wT = System.Buffers.ArrayPool<float>.Shared.Rent(n * k);
                try
                {
                    SimdTranspose.Transpose(w.AsSpan(0, k * n), wT.AsSpan(0, n * k), k, n);
                    SimdGemm.Sgemm(dY.AsSpan(0, m * n), n, false, wT.AsSpan(0, n * k), k, false, dX.AsSpan(0, m * k), m, n, k);
                }
                finally
                {
                    System.Buffers.ArrayPool<float>.Shared.Return(wT);
                }
                return;
            }
#endif
            SimdGemm.Sgemm(dY.AsSpan(0, m * n), n, false, w.AsSpan(0, k * n), n, true, dX.AsSpan(0, m * k), m, n, k);
            return;
        }
        Engines.BlasManaged.BlasManaged.Gemm<float>(
            dY, n, false, w, n, true, dX.AsSpan(0, m * k), k, m, k, n,
            new Engines.BlasManaged.BlasOptions<float> { PackingMode = Engines.BlasManaged.PackingMode.DisableAutotune });
    }

    // A narrow output (a classifier head: n <= 16 columns) with little work: dW = Xᵀ·dY is a [k, n] result too thin for
    // either parallel GEMM's tiles, and their dispatch costs more than the product (256 x 512 x 10: 137 us packed, 201 us
    // SimdGemm, PyTorch 34 us). Formed transposed instead - dWᵀ[n, k] = dYᵀ·X - on the calling thread, where X is the
    // wide, contiguous B the direct kernel wants: 41 us. The two transposes move n * (m + k) floats.
    private const int BackwardNarrowWeightGradientMaxN = 16;
    private const long BackwardNarrowWeightGradientMaxWork = 8L << 20;

    internal static void BackwardGemmWeightGradient(float[] x, float[] dY, float[] dW, int m, int k, int n)
    {
#if NET5_0_OR_GREATER
        if (n <= BackwardNarrowWeightGradientMaxN && (long)m * k * n <= BackwardNarrowWeightGradientMaxWork)
        {
            var pool = System.Buffers.ArrayPool<float>.Shared;
            float[] dYT = pool.Rent(n * m), dWT = pool.Rent(n * k);
            try
            {
                SimdTranspose.Transpose(dY.AsSpan(0, m * n), dYT.AsSpan(0, n * m), m, n);
                SimdGemm.SgemmSequential(dYT.AsSpan(0, n * m), x.AsSpan(0, m * k), dWT.AsSpan(0, n * k), n, m, k);
                SimdTranspose.Transpose(dWT.AsSpan(0, n * k), dW.AsSpan(0, k * n), n, k);
            }
            finally
            {
                pool.Return(dYT);
                pool.Return(dWT);
            }
            return;
        }
#endif
        if (SimdGemm.QualifiesForLargeK(transA: true, transB: false, lda: k, m: k, k: m, n: n))
        {
            SimdGemm.Sgemm(x.AsSpan(0, m * k), k, true, dY.AsSpan(0, m * n), n, false, dW.AsSpan(0, k * n), k, m, n);
            return;
        }
        Engines.BlasManaged.BlasManaged.Gemm<float>(
            x, k, true, dY, n, false, dW.AsSpan(0, k * n), n, k, n, m,
            new Engines.BlasManaged.BlasOptions<float> { PackingMode = Engines.BlasManaged.PackingMode.DisableAutotune });
    }

    /// <summary>
    /// Sub-E (#373): backward for <c>C = A · B</c> where B is a frozen weight whose
    /// transpose has been pre-packed by the caller. Used by inference paths that
    /// still want a gradient on A (e.g., feature-extraction with a frozen backbone)
    /// but DON'T need a gradient on B — the B-side computation is skipped.
    ///
    /// <para>
    /// <c>gradA = gradOutput · Bᵀ</c> — computed via <see cref="Engines.BlasManaged.BlasManaged.Gemm{T}"/>
    /// with the pre-packed Bᵀ handle. The handle MUST hold the row-major transpose
    /// of B with shape [N, K] (caller pre-packs with <c>k=N, n=K</c>).
    /// </para>
    /// </summary>
    /// <param name="gradOutput">Upstream gradient, shape [M, N].</param>
    /// <param name="inputA">Forward input A, shape [M, K]. Only its shape is needed.</param>
    /// <param name="bTransposed">Row-major [N, K] transpose of B. Same buffer the caller pre-packed into <paramref name="prePackedBT"/>; used as the live-pack fallback when the handle is dirty.</param>
    /// <param name="prePackedBT">Pre-packed Bᵀ handle (from <see cref="Engines.BlasManaged.BlasManaged.PrePackB{T}"/> with the transpose of B).</param>
    /// <returns>gradA, shape [M, K]. Caller is responsible for accumulating it into the gradient dict.</returns>
    internal static Tensor<T> MatMulBackwardGradAOnly_PrePackedBT(
        Tensor<T> gradOutput, Tensor<T> inputA, Tensor<T> bTransposed,
        Engines.BlasManaged.WeightPackHandle prePackedBT)
    {
        if (gradOutput == null) throw new ArgumentNullException(nameof(gradOutput));
        if (inputA == null) throw new ArgumentNullException(nameof(inputA));
        if (bTransposed == null) throw new ArgumentNullException(nameof(bTransposed));
        if (prePackedBT == null) throw new ArgumentNullException(nameof(prePackedBT));
        if (bTransposed.Rank != 2)
            throw new ArgumentException("bTransposed must be rank-2 [N, K].", nameof(bTransposed));
        // The helper is documented as [M, K] @ [N, K]ᵀ → [M, K]; validate the
        // full 2D shape contract before dispatching. Without these, a rank>2
        // inputA is silently truncated to its first dim and a mismatched
        // inputA[1] returns a gradient that no longer matches inputA's shape.
        if (inputA.Rank != 2)
            throw new ArgumentException("inputA must be rank-2 [M, K].", nameof(inputA));
        if (gradOutput.Rank != 2)
            throw new ArgumentException("gradOutput must be rank-2 [M, N].", nameof(gradOutput));

        int M = inputA._shape[0];
        int N = bTransposed._shape[0];  // rows of Bᵀ = cols of B
        int K = bTransposed._shape[1];  // cols of Bᵀ = rows of B
        if (inputA._shape[1] != K)
            throw new ArgumentException($"inputA cols ({inputA._shape[1]}) must equal K={K} (rows of B).", nameof(inputA));
        if (gradOutput._shape[0] != M || gradOutput._shape[1] != N)
            throw new ArgumentException($"gradOutput shape [{gradOutput._shape[0]},{gradOutput._shape[1]}] doesn't match [M={M}, N={N}].");

        // PR #402 CodeRabbit fix: tape-aware gate. The BLAS fast path below
        // dispatches BlasManaged.Gemm directly, bypassing engine ops — the
        // gradA matmul is invisible to the outer tape, so higher-order AD
        // (`createGraph=true`, HVP) silently loses the inner gradient edge.
        // When a tape is recording we fall back to the engine-driven matmul
        // so the inner op gets recorded onto the outer tape; the BLAS path
        // is reserved for the no-tape inference / first-order training case
        // where the silent recording bypass is observationally equivalent.
        if (GradientTape<T>.Current is not null)
        {
            var engine = AiDotNetEngine.Current;
            return engine.TensorMatMul<T>(gradOutput, bTransposed);
        }

        // Rent gradA only inside the supported-type branches — renting before
        // the dispatch leaked the buffer on the unsupported-type throw below
        // (it never returned to AutoTensorCache).
        if (typeof(T) == typeof(float))
        {
            var gradA = AutoTensorCache.RentOrAllocate<T>(new[] { M, K });
            using var dCLease = gradOutput.LeaseReadMemory();
            var dC = (float[])(object)ReadOnlyKernelArray.Of(dCLease.Memory);
            using var bTLease = bTransposed.LeaseReadMemory();
            var bT = (float[])(object)ReadOnlyKernelArray.Of(bTLease.Memory);
            using var gALease = gradA.LeaseArray();
            var gA = (float[])(object)gALease.Array;
            // gradA[M,K] = dC[M,N] · Bᵀ[N,K]. Bᵀ pre-packed as the "B" of this GEMM,
            // bT is the live-pack fallback when handle is dirty.
            var opts = new Engines.BlasManaged.BlasOptions<float> { PackedB = prePackedBT };
            Engines.BlasManaged.BlasManaged.Gemm<float>(
                dC, N, false, bT, K, false, gA, K, M, K, N, opts);
            return gradA;
        }
        if (typeof(T) == typeof(double))
        {
            var gradA = AutoTensorCache.RentOrAllocate<T>(new[] { M, K });
            using var dCLease = gradOutput.LeaseReadMemory();
            var dC = (double[])(object)ReadOnlyKernelArray.Of(dCLease.Memory);
            using var bTLease = bTransposed.LeaseReadMemory();
            var bT = (double[])(object)ReadOnlyKernelArray.Of(bTLease.Memory);
            using var gALease = gradA.LeaseArray();
            var gA = (double[])(object)gALease.Array;
            var opts = new Engines.BlasManaged.BlasOptions<double> { PackedB = prePackedBT };
            Engines.BlasManaged.BlasManaged.Gemm<double>(
                dC, N, false, bT, K, false, gA, K, M, K, N, opts);
            return gradA;
        }

        throw new NotSupportedException(
            $"MatMulBackwardGradAOnly_PrePackedBT supports float/double only (got {typeof(T).Name}).");
    }

    /// <summary>d(A@B)/dA = grad @ B^T, d(A@B)/dB = A^T @ grad</summary>
    internal static void MatMulBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        bool needsInputGradient = DifferentiableOps.IsGradientRequired(inputs[0]);
        bool needsWeightGradient = DifferentiableOps.IsGradientRequired(inputs[1]);
        if (!needsInputGradient && !needsWeightGradient) return;
        // The pre-activation is recomputed for the sampled rows rather than gathered from `output`: MatMul's backward is
        // classed as not reading its forward output, so a span plan can release that buffer before this runs. `output`
        // serves only as the pairing key (its identity, never its values).
        LayerStatisticsCapture<T>.OnLinearBackward(inputs[1], inputs[0], null, gradOutput, engine, null, output, FusedActivationType.None);

        // Requested-source training commonly crosses a frozen linear projection to reach an
        // earlier activation. The historical kernels still formed BOTH full GEMMs and merely let
        // AccumulateGrad discard the frozen weight result. At foundation scale that materialized
        // tens of GiB of gradients which could never be returned. Run only the requested GEMM.
        if (needsInputGradient != needsWeightGradient
            && TrySelectiveLinearBackward(gradOutput, inputs, engine, grads))
            return;

        // The GPU counterpart: the requested gradient as one transpose-flag GEMM. The paths below form both gradients,
        // through a materialized transpose each on a GPU engine.
        if (needsInputGradient != needsWeightGradient
            && TryGpuSingleGradientMatMulBackward(gradOutput, inputs, needsInputGradient, engine, grads))
            return;

        // Float32 + 2D fast paths (SimdGemm and BLAS): compute transposed GEMMs
        // into pooled buffers, then accumulate. Both bypass engine recording
        // (the kernels write directly to managed arrays without going through
        // any tape-aware op), so they're gated on no-active-tape — when a tape
        // is recording we want createGraph=true and Hvp-style higher-order AD
        // to stay on the engine path so each gradient computation is itself
        // recorded into the outer tape. Rentals also live behind the gate so
        // the recording path doesn't pay AutoTensorCache lookups it won't use.
        // Fast-path gate: at micro-bench scale (FusedLinearGradientTests
        // shapes ≤ 16×32×8 = 4096 MACs) the SimdGemm/BLAS reduction order
        // diverges from the engine.TensorMatMul reduction by ~1 ULP per
        // accumulator. The fused FusedMatMulAdd*Backward functions share
        // the same threshold so fused/unfused gradients stay bit-equal at
        // 3 decimal places. Threshold: 64K MACs, matches
        // FusedReluFastPathMinWork / FusedLinearActivationFastPathMinWork.
        const long MatMulBackwardFastPathMinWork = 1 << 16;
        // Issue #433 phase 1: extend the float fast path to also cover the
        // rank ≥ 2 × rank-2 "collapsed-2D" case where inputs[0] is a
        // contiguous [..batch, M_inner, K] tensor and inputs[1] is a [K, N]
        // weight matrix. Pre-fix this case fell through to the rank-3 path
        // below (lines 506-553) which allocated TWO transpose tensors
        // (bT2, aT2) and dispatched two engine.TensorMatMul calls per
        // backward — both paid alloc + engine-dispatch overhead per MatMul
        // backward. SenseVoice has ~144 such backward MatMuls per training
        // step (24 MHA layers × 3 weight projections × 2 grad gemms);
        // collapsing the leading batch dims into Mflat and dispatching
        // SimdGemm.Sgemm directly with transA/transB flags eliminates the
        // 2 transposes per call and the engine-dispatch overhead.
        // On a GPU engine, SKIP this CPU-BLAS fast path (it runs the backward GEMMs on host .Data arrays,
        // starving the device — downstream-model GPU util ~5-7%). Fall through to the engine-dispatched ND×2D collapsed
        // path below (lines ~683), whose engine.TensorMatMul calls are GPU-resident (2D GPU GEMM path), keeping
        // the dominant backward GEMMs on the device.
        bool rank3FastPathEligible = (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            && !engine.SupportsGpu
            && inputs[1].Rank == 2
            && inputs[0].Rank >= 2
            && inputs[0].IsContiguous
            && inputs[1].IsContiguous
            && gradOutput.IsContiguous
            && GradientTape<T>.Current is null;

        if (rank3FastPathEligible)
        {
            int aRank = inputs[0].Rank;
            int Mflat = 1;
            for (int i = 0; i < aRank - 1; i++) Mflat *= inputs[0]._shape[i];
            int K = inputs[0]._shape[aRank - 1];
            int N = inputs[1]._shape[1];

            if ((long)Mflat * K * N >= MatMulBackwardFastPathMinWork)
            {
                if (typeof(T) == typeof(float))
                {
                    var dCArr = (gradOutput as Tensor<float>)?.GetDataArray();
                    var aArr = (inputs[0] as Tensor<float>)?.GetDataArray();
                    var bArr = (inputs[1] as Tensor<float>)?.GetDataArray();

                    if (dCArr is not null && aArr is not null && bArr is not null)
                    {
                        var gradATensor = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[0]._shape);
                        var gradBTensor = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[1]._shape);
                        using var gradADataLease = gradATensor.LeaseArray();
                        var gradAData = (float[])(object)gradADataLease.Array;
                        using var gradBDataLease = gradBTensor.LeaseArray();
                        var gradBData = (float[])(object)gradBDataLease.Array;

                        // The two backward GEMMs pick SimdGemm or the packed BlasManaged GEMM by shape (see
                        // BackwardGemmInputGradient / BackwardGemmWeightGradient); this branch only requires
                        // MatMulBackwardFastPathMinWork of work.
                        // gradA[Mflat,K] = dC[Mflat,N] · Bᵀ[N,K]. Contiguous leading-dim
                        // collapse lets us treat the rank-3 input as rank-2 [Mflat,K].
                        BackwardGemmInputGradient(dCArr, bArr, gradAData, Mflat, K, N);
                        // gradB[K,N] = Aᵀ[K,Mflat] · dC[Mflat,N].
                        BackwardGemmWeightGradient(aArr, dCArr, gradBData, Mflat, K, N);

                        DifferentiableOps.AccumulateGrad(grads, inputs[0], gradATensor, engine);
                        DifferentiableOps.AccumulateGrad(grads, inputs[1], gradBTensor, engine);
                        return;
                    }
                }
            }
        }

        // ND × 2D collapsed fast path: when inputs[0] is rank >= 2 and
        // inputs[1] is rank-2, BOTH contiguous, we can flatten inputs[0]'s
        // leading dims into M and run a single 2D MatMul backward through
        // the existing parallel TensorMatMul dispatcher. Avoids the
        // TransposeLastTwoDims of inputs[0] (a 3-MB write for our
        // [B,S,D] consumer shape) and the rank-3 × rank-3 batched matmul
        // that the rank-mismatched fallback below would otherwise
        // dispatch into per-batch sequential calls.
        //
        // Math: forward y = A·B where A is [...batch, M_inner, K] and
        // B is [K, N]. Collapsed: A_flat is [M*M_inner, K] (M = product
        // of batch dims). Backward:
        //   gradA_flat = gradOutput_flat · Bᵀ   [M*M_inner, N] @ [N, K]
        //   gradB      = A_flatᵀ · gradOutput_flat   [K, M*M_inner] @ [M*M_inner, N]
        // Both are 2D GEMMs through TensorMatMul's full parallel path.
        // Reshape gradA back to inputs[0]._shape at the end (zero-copy
        // since the data layout is identical for contiguous tensors).
        if (inputs[0].Rank >= 2 && inputs[1].Rank == 2
            && inputs[0].IsContiguous && inputs[1].IsContiguous
            && gradOutput.IsContiguous)
        {
            int aRank0 = inputs[0].Rank;
            int Mflat = 1;
            for (int i = 0; i < aRank0 - 1; i++) Mflat *= inputs[0]._shape[i];
            int Kflat = inputs[0]._shape[aRank0 - 1];
            int Nflat = inputs[1]._shape[1];

            // Reshape A and gradOutput to 2D views (zero-copy on contiguous).
            var a2D = engine.Reshape(inputs[0], new[] { Mflat, Kflat });
            var g2D = engine.Reshape(gradOutput, new[] { Mflat, Nflat });

            // GPU: both gradients as single GEMMs with transpose flags, no materialized transposes (AiDotNet
            // #1804). Only when nothing records these ops (no outer tape, not tracing a graph): the helper writes
            // its outputs directly and does not record a backward of its own.
            if (engine.TryGet<DirectGpuTensorEngine>(out var gpuBackward)
                && !DifferentiableOps.IsRecording<T>()
                && !Compilation.GraphMode.IsActive)
            {
                if (needsInputGradient && needsWeightGradient)
                {
                    // In a resident step the GEMMs write into the gradient accumulators themselves.
                    var intoA = DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[0], engine, out bool addA);
                    var intoB = DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[1], engine, out bool addB);
                    if (gpuBackward.TryMatMulBackward2D(g2D, a2D, inputs[1], out var gpuGradA, out var gpuGradB, intoA, addA, intoB, addB)
                        && gpuGradA is not null && gpuGradB is not null)
                    {
                        if (intoA is not null && ReferenceEquals(gpuGradA, intoA))
                            DifferentiableOps.CommitDirectGradWrite(grads, inputs[0], intoA);
                        else
                            DifferentiableOps.AccumulateGrad(grads, inputs[0], engine.Reshape(gpuGradA, (int[])inputs[0]._shape.Clone()), engine);
                        if (intoB is not null && ReferenceEquals(gpuGradB, intoB))
                            DifferentiableOps.CommitDirectGradWrite(grads, inputs[1], intoB);
                        else
                            DifferentiableOps.AccumulateGrad(grads, inputs[1], gpuGradB, engine);
                        return;
                    }
                }
                else if (!needsInputGradient && needsWeightGradient)
                {
                    var intoB = DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[1], engine, out bool addB);
                    if (gpuBackward.TryMatMulWeightGradient2D(g2D, a2D, Nflat, out var gpuGradBOnly, intoB, addB, null, false, out _)
                        && gpuGradBOnly is not null)
                    {
                        if (intoB is not null && ReferenceEquals(gpuGradBOnly, intoB))
                            DifferentiableOps.CommitDirectGradWrite(grads, inputs[1], intoB);
                        else
                            DifferentiableOps.AccumulateGrad(grads, inputs[1], gpuGradBOnly, engine);
                        return;
                    }
                }
                else if (needsInputGradient && !needsWeightGradient)
                {
                    var intoA = DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[0], engine, out bool addA);
                    if (gpuBackward.TryMatMulInputGradient2D(g2D, inputs[1], out var gpuGradAOnly, intoA, addA)
                        && gpuGradAOnly is not null)
                    {
                        if (intoA is not null && ReferenceEquals(gpuGradAOnly, intoA))
                            DifferentiableOps.CommitDirectGradWrite(grads, inputs[0], intoA);
                        else
                            DifferentiableOps.AccumulateGrad(grads, inputs[0], engine.Reshape(gpuGradAOnly, (int[])inputs[0]._shape.Clone()), engine);
                        return;
                    }
                }
            }

            // Explicit transpose + TensorMatMul. Two earlier alternatives
            // both lost wall time:
            //   1. Direct SimdGemm.Sgemm with trans flags → falls to
            //      single-threaded SgemmTiled. 2.85 active cores.
            //   2. TensorMatMulTransposed (avoids materializing the
            //      weight transpose) → its float fast path is also
            //      SimdGemm.Sgemm with transB=true, same single-thread.
            //      Measured 140 → 210 ms regression.
            // Until SgemmTiled gains parallel-tiles for transposed cases,
            // the explicit-transpose + non-transposed parallel matmul is
            // the fastest path.
            // Issue #338 per-op pooling: bT2 and aT2 are fresh 2D-
            // transpose buffers consumed once each by the following
            // TensorMatMul. Pool after use — the pin flag in
            // TensorPool.Return refuses the return when an outer tape
            // recorded them (createGraph=true Hvp path), and the
            // view-safety guard refuses non-owned layouts. Under
            // normal training (no active tape during backward), both
            // checks pass and the pool recycles the buffer for the
            // next backward pass.
            if (needsInputGradient)
            {
                var bT2 = engine.TensorTranspose(inputs[1]);
                var gradA2D = engine.TensorMatMul(g2D, bT2);
                TensorPool<T>.Return(bT2);
                var gradAReshaped = engine.Reshape(gradA2D, (int[])inputs[0]._shape.Clone());
                DifferentiableOps.AccumulateGrad(grads, inputs[0], gradAReshaped, engine);
            }

            if (needsWeightGradient)
            {
                var aT2 = engine.TensorTranspose(a2D);
                var gradB2 = engine.TensorMatMul(aT2, g2D);
                TensorPool<T>.Return(aT2);
                DifferentiableOps.AccumulateGrad(grads, inputs[1], gradB2, engine);
            }
            return;
        }

        // Generic fallback for rank mismatch or non-contiguous: transpose
        // last two dims (works for all ranks). Slower because it allocates
        // the full ND transpose AND dispatches rank-3+ matmul per-batch.

        // Reduce each gradient back to its operand's shape before accumulating.
        //
        // When one operand is rank-3 and the other rank-2 — e.g. a non-contiguous
        // [1, S, K] narrow times a [K, N] weight — the batched matmul below emits a
        // PER-BATCH [1, K, N] gradient for a [K, N] leaf. Non-contiguity is precisely what
        // lands a caller here: TrySelectiveLinearBackward, the rank-3 fast path and the
        // collapsed-2D path all require IsContiguous, so a Tensor.Slice narrow skips every
        // one of them. AccumulateGrad then adds the unreduced gradient to any correctly
        // shaped contribution to the same leaf and throws
        // "Tensor shapes must match. Got [80, 80] and [1, 80, 80]".
        //
        // This sums away only the leading axes the target does not have — PyTorch's
        // sum_to_size semantics for a shared parameter, matching what
        // FusedLinearBackwardCore's equivalent fallback has done since #234. The gradient
        // VALUES were already correct ([1, K, N] flattens to the same elements as [K, N]),
        // so this is a pure rank reduction, not a numerical change. SumToShape early-returns
        // when the shapes already match, so the common case costs one shape comparison.
        // Only the required gradients (a frozen operand's GEMM is skipped, under create-graph too: issue #1855).
        if (needsInputGradient)
        {
            var bT = TransposeLastTwoDims(inputs[1], engine);
            DifferentiableOps.AccumulateGrad(grads, inputs[0],
                SumToShape(engine.TensorMatMul(gradOutput, bT), inputs[0]._shape, engine), engine);
        }
        if (needsWeightGradient)
        {
            var aT = TransposeLastTwoDims(inputs[0], engine);
            DifferentiableOps.AccumulateGrad(grads, inputs[1],
                SumToShape(engine.TensorMatMul(aT, gradOutput), inputs[1]._shape, engine), engine);
        }
    }

    /// <summary>
    /// Backward for <c>C = A · Bᵀ</c> (i.e. <c>TensorMatMulTransposed</c>).
    /// A is [M,K], B is stored as [N,K] (rows are the K dim), C is [M,N].
    /// Gradients:
    ///   gradA = gradC · B           (no transposes — regular matmul)
    ///   gradB = gradCᵀ · A          (first operand transposed)
    /// Note this is NOT the same as <see cref="MatMulBackward"/>, which
    /// assumes <c>C = A · B</c> — registering the wrong one would silently
    /// emit incorrect gradients for the attention-Q·Kᵀ fast path.
    /// </summary>
    // C = A·Bᵀ backward on the host, float, A [M,K] and B [N,K] contiguous: dA = dC·B and dB = dCᵀ·A, each into one
    // rented array that goes back to the pool once it has been added into the operand's gradient. Reads go through
    // AsSpanUnmarked under KeepAliveScope (no storage is kept), so the operands are not marked escaped.
    //
    // dB contracts over the M rows. With more rows than outputs (M > N: a dense layer's batch against a narrow output)
    // the packed transposed-A GEMM is slow -- 1024 x 784 -> 128: 8.0 ms single-threaded and 1.1 ms on 64 threads -- so
    // dCᵀ is formed once and the product taken untransposed (3.4 ms and 0.45 ms). Otherwise the packed GEMM is kept.
    private static bool TryMatMulTransposedBackwardHost(Tensor<T> gradOutput, Tensor<T>[] inputs, IEngine engine,
        Dictionary<Tensor<T>, Tensor<T>> grads, bool needsInputGradient, bool needsWeightGradient)
    {
        var a = inputs[0];
        var b = inputs[1];
        if (!gradOutput.IsContiguous || !a.IsContiguous || !b.IsContiguous) return false;
        if (gradOutput._gpuBuffer is not null || a._gpuBuffer is not null || b._gpuBuffer is not null
            || gradOutput.HasPendingGpuData || a.HasPendingGpuData || b.HasPendingGpuData)
            return false;
        int M = a._shape[0], K = a._shape[1], N = b._shape[0];
        if (b._shape[1] != K || gradOutput.Length != M * N) return false;

        var dC = (Tensor<float>)(object)gradOutput;
        if (needsInputGradient)
        {
            var gradA = TensorAllocator.RentUninitialized<T>((int[])a._shape.Clone());
            using (new KeepAliveScope(gradOutput))
            using (new KeepAliveScope(b))
            using (new KeepAliveScope(gradA))
            {
                // gradA[M,K] = gradC[M,N] · B[N,K]
                SimdGemm.Sgemm(dC.AsSpanUnmarked(), N, false, ((Tensor<float>)(object)b).AsSpanUnmarked(), K, false,
                    ((Tensor<float>)(object)gradA).AsWritableSpanUnmarked(), M, N, K);
            }
            if (DifferentiableOps.AccumulateGradPoolable(grads, a, gradA, engine))
                ((IScopedHostTensor)gradA).ReleaseHostFromScope();
        }

        if (needsWeightGradient)
        {
            var gradB = TensorAllocator.RentUninitialized<T>((int[])b._shape.Clone());
            using (new KeepAliveScope(gradOutput))
            using (new KeepAliveScope(a))
            using (new KeepAliveScope(gradB))
            {
                ReadOnlySpan<float> dCSpan = dC.AsSpanUnmarked();
                ReadOnlySpan<float> aSpan = ((Tensor<float>)(object)a).AsSpanUnmarked();
                Span<float> dBSpan = ((Tensor<float>)(object)gradB).AsWritableSpanUnmarked();
#if NET5_0_OR_GREATER
                if (M > N)
                {
                    var pool = System.Buffers.ArrayPool<float>.Shared;
                    float[] dCT = pool.Rent(N * M);
                    try
                    {
                        // gradB[N,K] = (gradCᵀ)[N,M] · A[M,K]
                        SimdTranspose.Transpose(dCSpan.Slice(0, M * N), dCT.AsSpan(0, N * M), M, N);
                        SimdGemm.Sgemm(dCT.AsSpan(0, N * M), M, false, aSpan, K, false, dBSpan, N, M, K);
                    }
                    finally
                    {
                        pool.Return(dCT);
                    }
                }
                else
#endif
                {
                    // gradB[N,K] = gradCᵀ[N,M] · A[M,K]   (transA)
                    Engines.BlasManaged.BlasManaged.Gemm<float>(dCSpan, N, true, aSpan, K, false, dBSpan, K, N, K, M,
                        new Engines.BlasManaged.BlasOptions<float> { BetaZero = true });
                }
            }
            if (DifferentiableOps.AccumulateGradPoolable(grads, b, gradB, engine))
                ((IScopedHostTensor)gradB).ReleaseHostFromScope();
        }
        return true;
    }

    internal static void MatMulTransposedBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        bool needsInputGradient = DifferentiableOps.IsGradientRequired(inputs[0]);
        bool needsWeightGradient = DifferentiableOps.IsGradientRequired(inputs[1]);
        if (!needsInputGradient && !needsWeightGradient) return;

        // Float32 + 2D fast paths: A: [M,K], B: [N,K] (stored row-major), gradC: [M,N].
        // CPU-only (!engine.SupportsGpu), like MatMulBackward: on a GPU engine this path called GetDataArray() on
        // device tensors -- a download per operand -- and ran the GEMMs with host SimdGemm, so every eager GPU
        // training step's transposed-matmul backward (e.g. a tied LM head) ran on the CPU. The engine path below
        // keeps it on the device. It used to be skipped only during a resident CUDA-graph step.
        // Same gating story as MatMulBackward — both fast paths bypass engine
        // recording, so they're behind the no-active-tape gate to preserve
        // higher-order AD. Rentals also live inside the gate.
        if (typeof(T) == typeof(float)
            && inputs[0].Rank == 2 && inputs[1].Rank == 2
            && GradientTape<T>.Current is null
            // PR #638 A1: during CUDA-graph capture the CPU fast path's GetDataArray() downloads resident grads
            // (CUDA-900). Skip it so the engine fallback (resident Reshape/Transpose/MatMul) keeps grads resident.
            && !engine.SupportsGpu)
        {
            if (TryMatMulTransposedBackwardHost(gradOutput, inputs, engine, grads, needsInputGradient,
                    needsWeightGradient))
                return;
        }

        if (inputs[0].Rank == 2 && inputs[1].Rank == 2 && gradOutput.Rank == 2
            && engine.TryGet<DirectGpuTensorEngine>(out var gpuTransBwd)
            && !DifferentiableOps.IsRecording<T>()
            && !Compilation.GraphMode.IsActive)
        {
            bool addA = false, addB = false;
            var intoA = needsInputGradient
                ? DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[0], engine, out addA) : null;
            var intoB = needsWeightGradient
                ? DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[1], engine, out addB) : null;
            if (gpuTransBwd.TryMatMulTransposedBackward2D(
                    gradOutput, inputs[0], inputs[1], needsInputGradient, needsWeightGradient,
                    out var gpuGradA, out var gpuGradB, intoA, addA, intoB, addB))
            {
                if (needsInputGradient && gpuGradA is not null)
                {
                    if (intoA is not null && ReferenceEquals(gpuGradA, intoA))
                        DifferentiableOps.CommitDirectGradWrite(grads, inputs[0], intoA);
                    else
                        DifferentiableOps.AccumulateGrad(grads, inputs[0], gpuGradA, engine);
                }
                if (needsWeightGradient && gpuGradB is not null)
                {
                    if (intoB is not null && ReferenceEquals(gpuGradB, intoB))
                        DifferentiableOps.CommitDirectGradWrite(grads, inputs[1], intoB);
                    else
                        DifferentiableOps.AccumulateGrad(grads, inputs[1], gpuGradB, engine);
                }
                return;
            }
        }

        // Generic fallback: gradA = gradOut · B, gradB = gradOutᵀ · A.
        // No transpose on B (it's already in [N,K] form), but we need
        // gradOutᵀ for gradB.
        if (needsInputGradient)
        {
            var gradAFallback = engine.TensorMatMul(gradOutput, inputs[1]);
            DifferentiableOps.AccumulateGrad(grads, inputs[0], gradAFallback, engine);
        }
        if (needsWeightGradient)
        {
            var gradOutT = TransposeLastTwoDims(gradOutput, engine);
            var gradBFallback = engine.TensorMatMul(gradOutT, inputs[0]);
            // Phase B.2: gradOutT is a local transpose buffer, consumed by
            // TensorMatMul. Mirror the MatMulBackward ND×2D path's pool-return.
            TensorPool<T>.Return(gradOutT);
            DifferentiableOps.AccumulateGrad(grads, inputs[1], gradBFallback, engine);
        }
    }

    /// <summary>d(A^T)/dA = transpose(grad)</summary>
    internal static void TransposeBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var grad = TransposeLastTwoDims(gradOutput, engine);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>d(permute(x, axes))/dx = permute(grad, inverse_axes)</summary>
    internal static void PermuteBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var axes = (int[])savedState[0];
        // Compute inverse permutation
        var inverseAxes = new int[axes.Length];
        for (int i = 0; i < axes.Length; i++)
            inverseAxes[axes[i]] = i;
        var grad = engine.TensorPermute(gradOutput, inverseAxes);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>d(reshape(x))/dx = reshape(grad, original_shape)</summary>
    internal static void ReshapeBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var originalShape = (int[])savedState[0];
        var grad = engine.Reshape(gradOutput, originalShape);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // ──────────────────────────────────────────────────────────────
    // Broadcast operations: reduce gradient along broadcast dims
    // ──────────────────────────────────────────────────────────────

    /// <summary>
    /// d(expand(a))/da = sum of the gradient over every axis that was stretched.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This single unary rule replaces the reduction that the four binary broadcast backwards each
    /// perform on their own. An expand is a stride-0 view: one stored element is read once per
    /// position along the stretched axis, so its gradient is the sum of the gradient at all those
    /// positions. Leaving the sum out is the classic broadcasting bug — every forward value stays
    /// correct while the operand's gradient comes back too small by exactly the stretch factor.
    /// </para>
    /// </remarks>
    internal static void ExpandBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var grad = ReduceGradToShape(gradOutput, inputs[0]._shape, engine);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>d(broadcast_add(a,b))/da = reduce_grad(grad, a.shape), d/db = reduce_grad(grad, b.shape)</summary>
    internal static void BroadcastAddBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (DifferentiableOps.IsGradientRequired(inputs[0]))
            DifferentiableOps.AccumulateGrad(grads, inputs[0], ReduceGradToShape(gradOutput, inputs[0]._shape, engine), engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1]))
            DifferentiableOps.AccumulateGrad(grads, inputs[1], ReduceGradToShape(gradOutput, inputs[1]._shape, engine), engine);
    }

    /// <summary>
    /// d(channel_bias_add(input,bias))/dinput = grad and
    /// d/dbias = sum(grad, batch and spatial axes).
    /// </summary>
    internal static void ChannelBiasAddBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (DifferentiableOps.IsGradientRequired(inputs[0]))
            DifferentiableOps.AccumulateGrad(grads, inputs[0], gradOutput, engine);

        // Avoid allocating the axes and reducing the entire activation when the caller only
        // requested gradients that flow through the input branch.
        if (!DifferentiableOps.IsGradientRequired(inputs[1]))
            return;

        int rank = gradOutput.Rank;
        var reductionAxes = new int[rank - 1];
        reductionAxes[0] = 0;
        for (int axis = 2; axis < rank; axis++)
            reductionAxes[axis - 1] = axis;

        var gradBias = engine.ReduceSum(gradOutput, reductionAxes);
        DifferentiableOps.AccumulateGrad(grads, inputs[1], gradBias, engine);
    }

    /// <summary>d(broadcast_sub(a,b))/da = reduce(grad), d/db = -reduce(grad)</summary>
    internal static void BroadcastSubtractBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (DifferentiableOps.IsGradientRequired(inputs[0]))
            DifferentiableOps.AccumulateGrad(grads, inputs[0], ReduceGradToShape(gradOutput, inputs[0]._shape, engine), engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1]))
            DifferentiableOps.AccumulateGrad(grads, inputs[1],
                ReduceGradToShape(engine.TensorNegate(gradOutput), inputs[1]._shape, engine), engine);
    }

    /// <summary>d(broadcast_mul(a,b))/da = reduce(grad*b), d/db = reduce(grad*a)</summary>
    internal static void BroadcastMultiplyBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        bool hasBroadcast = engine.TryGet<CpuEngine>(out var broadcast) && broadcast is not null;
        if (DifferentiableOps.IsGradientRequired(inputs[0]))
        {
            var prod = hasBroadcast && broadcast is not null
                ? broadcast.TensorBroadcastMultiply(gradOutput, inputs[1])
                : engine.TensorMultiply(gradOutput, inputs[1]);
            DifferentiableOps.AccumulateGrad(grads, inputs[0],
                ReduceGradToShape(prod, inputs[0]._shape, engine), engine);
        }
        if (DifferentiableOps.IsGradientRequired(inputs[1]))
        {
            var prod = hasBroadcast && broadcast is not null
                ? broadcast.TensorBroadcastMultiply(gradOutput, inputs[0])
                : engine.TensorMultiply(gradOutput, inputs[0]);
            DifferentiableOps.AccumulateGrad(grads, inputs[1],
                ReduceGradToShape(prod, inputs[1]._shape, engine), engine);
        }
    }

    /// <summary>d(broadcast_div(a,b))/da = reduce(grad/b), d/db = reduce(-grad*a/b^2)</summary>
    internal static void BroadcastDivideBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        bool hasBroadcast = engine.TryGet<CpuEngine>(out var broadcast) && broadcast is not null;
        if (DifferentiableOps.IsGradientRequired(inputs[0]))
        {
            var quot = hasBroadcast && broadcast is not null
                ? broadcast.TensorBroadcastDivide(gradOutput, inputs[1])
                : engine.TensorDivide(gradOutput, inputs[1]);
            DifferentiableOps.AccumulateGrad(grads, inputs[0],
                ReduceGradToShape(quot, inputs[0]._shape, engine), engine);
        }

        if (DifferentiableOps.IsGradientRequired(inputs[1]))
        {
            var bSquared = engine.TensorMultiply(inputs[1], inputs[1]);
            var gradA = hasBroadcast && broadcast is not null
                ? broadcast.TensorBroadcastMultiply(gradOutput, inputs[0])
                : engine.TensorMultiply(gradOutput, inputs[0]);
            var negGradA = engine.TensorNegate(gradA);
            var fullGradB = hasBroadcast && broadcast is not null
                ? broadcast.TensorBroadcastDivide(negGradA, bSquared)
                : engine.TensorDivide(negGradA, bSquared);
            DifferentiableOps.AccumulateGrad(grads, inputs[1], ReduceGradToShape(fullGradB, inputs[1]._shape, engine), engine);
        }
    }

    // ──────────────────────────────────────────────────────────────
    // Neural network layers: delegate to engine backward methods
    // ──────────────────────────────────────────────────────────────

    /// <summary>Conv2D backward: uses engine.Conv2DBackwardInput and Conv2DBackwardKernel</summary>
    internal static void Conv2DBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var stride = (int[])savedState[0];
        var padding = (int[])savedState[1];
        var dilation = (int[])savedState[2];
        bool needsInputGradient = DifferentiableOps.IsGradientRequired(inputs[0]);
        bool needsKernelGradient = DifferentiableOps.IsGradientRequired(inputs[1]);

        if (!needsInputGradient && !needsKernelGradient) return;

        using var _ = DirectGpuTensorEngine.PushBackwardConvPrecision(savedState, engine);

        // Under create-graph the gradients are themselves differentiated, so they have to come from recorded ops.
        // The kernels below record nothing, so a WGAN-GP gradient penalty through a convolution reached none of the
        // critic's weights: the penalty's coefficient changed nothing about training.
        if (DifferentiableOps._isBackwardCreateGraph)
        {
            if (needsInputGradient)
                DifferentiableOps.AccumulateGrad(grads, inputs[0],
                    Conv2DInputGradRecorded(gradOutput, inputs[1], inputs[0]._shape, savedState, engine), engine);
            if (needsKernelGradient)
                DifferentiableOps.AccumulateGrad(grads, inputs[1],
                    Conv2DKernelGradRecorded(gradOutput, inputs[0], inputs[1]._shape, savedState, engine), engine);
            return;
        }

        // #1662 lever #4: route the conv backward OUTPUT gradients through the per-step arena
        // (AutoTensorCache -> TensorAllocator -> TensorArena) instead of the raw `new float[]`
        // the allocating Conv2DBackwardInput/Kernel entries use, which bypassed the arena
        // (~1 MB/step leak measured by `--trainbench --block conv`: only 76.6% recycled vs
        // 98-99.9% for matmul/attention backward). The *Into variants fill a rented buffer and
        // zero it first (accumulate:false -> Array.Clear), so renting uninitialized memory is
        // safe. CPU-only; the GPU engine keeps the allocating path. DirectGpuTensorEngine derives from
        // CpuEngine, so the type test alone sent GPU training down the host path: the kernel gradient came
        // back as a host tensor and the parameter update had to leave the device (#1058).
        if (engine.TryGet<CpuEngine>(out var cpu) && !engine.SupportsGpu)
        {
            if (needsInputGradient)
            {
                var gradInput = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[0]._shape);
                cpu.Conv2DBackwardInputInto(
                    gradInput, gradOutput, inputs[1], inputs[0]._shape, stride, padding, dilation, accumulate: false);
                DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
            }
            if (needsKernelGradient)
            {
                var gradKernel = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[1]._shape);
                cpu.Conv2DBackwardKernelInto(
                    gradKernel, gradOutput, inputs[0], inputs[1]._shape, stride, padding, dilation, accumulate: false);
                DifferentiableOps.AccumulateGrad(grads, inputs[1], gradKernel, engine);
            }
        }
        else
        {
            if (needsInputGradient)
            {
                var gradInput = engine.Conv2DBackwardInput(
                    gradOutput, inputs[1], inputs[0]._shape, stride, padding, dilation);
                DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
            }
            if (needsKernelGradient)
            {
                var gradKernel = engine.Conv2DBackwardKernel(
                    gradOutput, inputs[0], inputs[1]._shape, stride, padding, dilation);
                DifferentiableOps.AccumulateGrad(grads, inputs[1], gradKernel, engine);
            }
        }
    }

    /// <summary>
    /// The convolution's input gradient <c>dX = conv2d_backward_input(dY, W)</c> as a recorded op. It is linear in each
    /// argument: for an upstream <c>U</c> shaped like <c>X</c>, <c>&lt;U, dX&gt; = &lt;conv2d(U, W), dY&gt;</c>, so its
    /// gradients are <c>conv2d(U, W)</c> for <c>dY</c> and <c>conv2d_backward_kernel(dY, U)</c> for <c>W</c>.
    /// </summary>
    internal static Tensor<T> Conv2DInputGradRecorded(
        Tensor<T> gradOutput, Tensor<T> kernel, int[] inputShape, object[] savedState, IEngine engine)
    {
        var gradInput = engine.Conv2DBackwardInput(
            gradOutput, kernel, inputShape, (int[])savedState[0], (int[])savedState[1], (int[])savedState[2]);
        DifferentiableOps.RecordBinary("Conv2DBackwardInput", gradInput, gradOutput, kernel, Conv2DInputGradBackward, savedState);
        return gradInput;
    }

    /// <summary>
    /// The convolution's kernel gradient <c>dW = conv2d_backward_kernel(dY, X)</c> as a recorded op. For an upstream
    /// <c>V</c> shaped like <c>W</c>, <c>&lt;V, dW&gt; = &lt;conv2d(X, V), dY&gt;</c>, so its gradients are
    /// <c>conv2d(X, V)</c> for <c>dY</c> and <c>conv2d_backward_input(dY, V)</c> for <c>X</c>.
    /// </summary>
    internal static Tensor<T> Conv2DKernelGradRecorded(
        Tensor<T> gradOutput, Tensor<T> input, int[] kernelShape, object[] savedState, IEngine engine)
    {
        var gradKernel = engine.Conv2DBackwardKernel(
            gradOutput, input, kernelShape, (int[])savedState[0], (int[])savedState[1], (int[])savedState[2]);
        DifferentiableOps.RecordBinary("Conv2DBackwardKernel", gradKernel, gradOutput, input, Conv2DKernelGradBackward, savedState);
        return gradKernel;
    }

    // Inputs: dY, W; output: dX. Each gradient is itself recorded under create-graph, so any order differentiates.
    internal static void Conv2DInputGradBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        using var _ = DirectGpuTensorEngine.PushBackwardConvPrecision(savedState, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[0]))
            DifferentiableOps.AccumulateGrad(grads, inputs[0],
                engine.Conv2D(gradOutput, inputs[1], (int[])savedState[0], (int[])savedState[1], (int[])savedState[2]), engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1]))
            DifferentiableOps.AccumulateGrad(grads, inputs[1],
                DifferentiableOps._isBackwardCreateGraph
                    ? Conv2DKernelGradRecorded(inputs[0], gradOutput, inputs[1]._shape, savedState, engine)
                    : engine.Conv2DBackwardKernel(inputs[0], gradOutput, inputs[1]._shape,
                        (int[])savedState[0], (int[])savedState[1], (int[])savedState[2]), engine);
    }

    // Inputs: dY, X; output: dW.
    internal static void Conv2DKernelGradBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        using var _ = DirectGpuTensorEngine.PushBackwardConvPrecision(savedState, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[0]))
            DifferentiableOps.AccumulateGrad(grads, inputs[0],
                engine.Conv2D(inputs[1], gradOutput, (int[])savedState[0], (int[])savedState[1], (int[])savedState[2]), engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1]))
            DifferentiableOps.AccumulateGrad(grads, inputs[1],
                DifferentiableOps._isBackwardCreateGraph
                    ? Conv2DInputGradRecorded(inputs[0], gradOutput, inputs[1]._shape, savedState, engine)
                    : engine.Conv2DBackwardInput(inputs[0], gradOutput, inputs[1]._shape,
                        (int[])savedState[0], (int[])savedState[1], (int[])savedState[2]), engine);
    }

    /// <summary>
    /// Backward of the single tape entry <c>FusedConv2D</c> records for <c>act(conv2d(input, kernel) + bias[c])</c>,
    /// <c>act</c> = ReLU or identity (inputs: input, kernel, bias). The ReLU mask and the bias reduction run in one
    /// pass over the output gradient, then the convolution's input and kernel gradients run as
    /// <see cref="Conv2DBackward"/> does. The ReLU mask reads the activation: <c>y &gt; 0</c> exactly when
    /// <c>z &gt; 0</c>, so it matches the separate ReLU entry's mask on the pre-activation.
    /// </summary>
    internal static void FusedConv2DBiasActivationBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        bool relu = (bool)savedState[3];
        // Under create-graph: differentiate act(conv2d(x, k) + b[c]) as recorded ops (the one-pass epilogue backward
        // below runs on the host and records nothing).
        var convIn = inputs[0];
        var convKernel = inputs[1];
        var convBias = inputs[2];
        if (CreatesGraph && FusedConv2DBiasActivationBackwardCreateGraph(gradOutput, inputs, engine, grads, convIn, convKernel, savedState, convBias, relu))
            return;
        Tensor<T> gradPreActivation;
        // The one-pass epilogue reads host arrays. A device-resident output or output gradient (a GPU op's result whose
        // host copy was never read, reaching a CPU engine's backward) has none: the per-op path below reads it through
        // the ordinary accessors, which download it.
        if (typeof(T) == typeof(float) && engine.TryGet<CpuEngine>(out var cpu) && !engine.SupportsGpu
            && gradOutput.IsContiguous && output.IsContiguous
            && gradOutput.GetCpuBackingForStridedRead(out _) is not null && output.GetCpuBackingForStridedRead(out _) is not null)
        {
            gradPreActivation = Helpers.AutoTensorCache.RentOrAllocate<T>(output._shape);
            var gradBias = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[2]._shape);
            cpu.ChannelBiasActivationBackwardInto(
                (Tensor<float>)(object)gradPreActivation, (Tensor<float>)(object)gradBias,
                (Tensor<float>)(object)gradOutput, (Tensor<float>)(object)output, relu, accumulateBias: false);
            if (DifferentiableOps.IsGradientRequired(inputs[2]))
                DifferentiableOps.AccumulateGrad(grads, inputs[2], gradBias, engine);
        }
        else if (engine.TryGet<DirectGpuTensorEngine>(out var gpu)
                 && gpu.TryConvBackwardPrologue(gradOutput, output, relu, DifferentiableOps.IsGradientRequired(inputs[2]),
                     savedState, out var fusedPre, out var fusedBias, out var prologueScope))
        {
            // One pass for the activation's backward, the bias gradient and dY's 16-bit copy, which the convolution's
            // backward passes read while the scope holds it (#1751).
            using (prologueScope)
            {
                if (fusedBias is not null) DifferentiableOps.AccumulateGrad(grads, inputs[2], fusedBias, engine);
                Conv2DBackward(fusedPre!, new[] { inputs[0], inputs[1] }, output, savedState, engine, grads);
            }
            return;
        }
        else
        {
            gradPreActivation = relu ? engine.ReluBackward(gradOutput, output) : gradOutput;
            if (DifferentiableOps.IsGradientRequired(inputs[2]))
                DifferentiableOps.AccumulateGrad(grads, inputs[2], engine.ReduceSum(gradPreActivation, new[] { 0, 2, 3 }, keepDims: false), engine);
        }
        Conv2DBackward(gradPreActivation, new[] { inputs[0], inputs[1] }, output, savedState, engine, grads);
    }

    // The create-graph path of FusedConv2DBiasActivationBackward, kept out of it so its first-order path allocates no closure.
    private static bool FusedConv2DBiasActivationBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T> convIn,
            Tensor<T> convKernel,
            object[] savedState,
            Tensor<T> convBias,
            bool relu)
        => TryCompositeBackward(gradOutput, inputs, engine, grads, e =>
            {
                var z = e.Conv2D(convIn, convKernel, (int[])savedState[0], (int[])savedState[1], (int[])savedState[2]);
                var biasShape = new int[z.Rank];
                for (int i = 0; i < biasShape.Length; i++) biasShape[i] = 1;
                biasShape[1] = convBias.Length;
                z = e.TensorAdd(z, e.TensorBroadcastTo(e.Reshape(convBias, biasShape), z._shape));
                return relu ? e.ReLU(z) : z;
            });

    /// <summary>Conv1D backward: reshapes 3D inputs to 4D, delegates to Conv2DBackward logic, reshapes back</summary>
    internal static void Conv1DBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var stride = (int)savedState[0];
        var padding = (int)savedState[1];
        var dilation = (int)savedState[2];

        // Under create-graph: bilinear in (input, kernel), so each gradient is recorded with the convolution itself
        // (one operand swapped for the cotangent) as its adjoint, which stays differentiable at every order. The
        // backward-input/kernel kernels record a node of their own whose backward is not, so a third derivative
        // through them came out wrong.
        if (CreatesGraph && Conv1DBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, stride, padding, dilation))
            return;

        var gradInput = engine.Conv1DBackwardInput(
            gradOutput, inputs[1], inputs[0]._shape, stride, padding, dilation);
        var gradKernel = engine.Conv1DBackwardKernel(
            gradOutput, inputs[0], inputs[1]._shape, stride, padding, dilation);

        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradKernel, engine);
    }

    // The create-graph path of Conv1DBackward, kept out of it so its first-order path allocates no closure.
    private static bool Conv1DBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int stride,
            int padding,
            int dilation)
        => TryMultilinearBackward("Conv1D", Conv1DBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, x) => e.Conv1D(x[0], x[1], stride, padding, dilation));

    /// <summary>DepthwiseConv1D backward: uses engine.DepthwiseConv1DBackwardInput and DepthwiseConv1DBackwardKernel</summary>
    internal static void DepthwiseConv1DBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var stride = (int)savedState[0];
        var padding = (int)savedState[1];

        if (CreatesGraph && DepthwiseConv1DBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, stride, padding))
            return;

        var gradInput = engine.DepthwiseConv1DBackwardInput(
            gradOutput, inputs[1], inputs[0]._shape, stride, padding);
        var gradKernel = engine.DepthwiseConv1DBackwardKernel(
            gradOutput, inputs[0], inputs[1]._shape, stride, padding);

        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradKernel, engine);
    }

    // The create-graph path of DepthwiseConv1DBackward, kept out of it so its first-order path allocates no closure.
    private static bool DepthwiseConv1DBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int stride,
            int padding)
        => TryMultilinearBackward("DepthwiseConv1D", DepthwiseConv1DBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, x) => e.DepthwiseConv1D(x[0], x[1], stride, padding));

    /// <summary>Conv3D backward: uses engine.Conv3DBackwardInput and Conv3DBackwardKernel</summary>
    internal static void Conv3DBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var stride = (int[])savedState[0];
        var padding = (int[])savedState[1];
        var dilation = (int[])savedState[2];

        if (CreatesGraph && Conv3DBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, stride, padding, dilation))
            return;

        if (DifferentiableOps.IsGradientRequired(inputs[0]))
        {
            var gradInput = engine.Conv3DBackwardInput(
                gradOutput, inputs[1], inputs[0]._shape, stride, padding, dilation);
            DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        }
        if (DifferentiableOps.IsGradientRequired(inputs[1]))
        {
            var gradKernel = engine.Conv3DBackwardKernel(
                gradOutput, inputs[0], inputs[1]._shape, stride, padding, dilation);
            DifferentiableOps.AccumulateGrad(grads, inputs[1], gradKernel, engine);
        }
    }

    // The create-graph path of Conv3DBackward, kept out of it so its first-order path allocates no closure.
    private static bool Conv3DBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int[] stride,
            int[] padding,
            int[] dilation)
        => TryMultilinearBackward("Conv3D", Conv3DBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, x) => e.Conv3D(x[0], x[1], stride, padding, dilation));

    /// <summary>GridSample backward: uses engine.GridSampleBackwardInput and GridSampleBackwardGrid</summary>
    internal static void GridSampleBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // inputs[0] = input, inputs[1] = grid
        // Under create-graph: differentiate the bilinear sample (zeros padding, align_corners=false) as recorded ops.
        if (CreatesGraph && GridSampleBackwardCreateGraph(gradOutput, inputs, engine, grads))
            return;
        var gradInput = engine.GridSampleBackwardInput(gradOutput, inputs[1], inputs[0]._shape);
        var gradGrid = engine.GridSampleBackwardGrid(gradOutput, inputs[0], inputs[1]);

        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradGrid, engine);
    }

    // The create-graph path of GridSampleBackward, kept out of it so its first-order path allocates no closure.
    private static bool GridSampleBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads)
        => TryCompositeBackward(gradOutput, inputs, engine, grads, e =>
            GridSampleRecorded(e, inputs[0], inputs[1], GridSampleMode.Bilinear, GridSamplePadding.Zeros, alignCorners: false));

    /// <summary>
    /// GridSample backward for the (mode, padding, alignCorners) overload.
    /// </summary>
    /// <remarks>
    /// <para>
    /// That overload previously recorded NOTHING, so a mode-aware GridSample silently produced no
    /// gradient for either the input or the grid, while the 2-argument overload produced both.
    /// </para>
    /// <para>
    /// The sampling parameters are forwarded to the mode-aware
    /// <c>GridSampleBackwardInput</c>/<c>GridSampleBackwardGrid</c> entry points, which implement
    /// Bilinear + Zeros + alignCorners=false and raise <see cref="NotSupportedException"/> for anything
    /// else. Deliberately NOT routed to the default kernels unconditionally: Nearest is
    /// piecewise-constant so its grid gradient is 0 rather than bilinear weights, and Border/Reflection
    /// padding changes which source pixels a boundary sample reads. Silently returning the bilinear
    /// gradient for those would be a wrong gradient, which is worse than a loud failure.
    /// </para>
    /// </remarks>
    internal static void GridSampleModeBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        RequireSavedState(nameof(GridSampleModeBackward), savedState, 3);
        var mode = (GridSampleMode)SavedInt(nameof(GridSampleModeBackward), savedState, 0, "mode");
        var padding = (GridSamplePadding)SavedInt(nameof(GridSampleModeBackward), savedState, 1, "padding");
        bool alignCorners = SavedBool(nameof(GridSampleModeBackward), savedState, 2, "alignCorners");

        if (mode != GridSampleMode.Bicubic
            && CreatesGraph && GridSampleModeBackwardCreateGraph(gradOutput, inputs, engine, grads, mode, padding, alignCorners))
            return;
        // Bicubic: the same, with the 4x4 Catmull-Rom taps (PyTorch implements no grid_sampler double backward at all;
        // this one is exact in both the input and the grid).
        if (mode == GridSampleMode.Bicubic && inputs[0].Rank == 4
            && CreatesGraph && GridSampleModeBackwardCreateGraph2(gradOutput, inputs, engine, grads, padding, alignCorners))
            return;

        var gradInput = engine.GridSampleBackwardInput(
            gradOutput, inputs[1], inputs[0]._shape, mode, padding, alignCorners);
        var gradGrid = engine.GridSampleBackwardGrid(
            gradOutput, inputs[0], inputs[1], mode, padding, alignCorners);

        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradGrid, engine);
    }

    // The create-graph path of GridSampleModeBackward, kept out of it so its first-order path allocates no closure.
    private static bool GridSampleModeBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            GridSampleMode mode,
            GridSamplePadding padding,
            bool alignCorners)
        => TryCompositeBackward(gradOutput, inputs, engine, grads, e =>
            GridSampleRecorded(e, inputs[0], inputs[1], mode, padding, alignCorners));

    // The create-graph path of GridSampleModeBackward, kept out of it so its first-order path allocates no closure.
    private static bool GridSampleModeBackwardCreateGraph2(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            GridSamplePadding padding,
            bool alignCorners)
        => TryCompositeBackward(gradOutput, inputs, engine, grads, e =>
            GridSampleBicubicRecorded(e, inputs[0], inputs[1], padding, alignCorners));

    /// <summary>Unfold backward: fold the gradient back to input shape</summary>
    internal static void UnfoldBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var kernelSize = (int[])savedState[0];
        var stride = (int[])savedState[1];
        var padding = (int[])savedState[2];
        var outputSize = new[] { inputs[0]._shape[2], inputs[0]._shape[3] };

        var grad = engine.Fold(gradOutput, outputSize, kernelSize, stride, padding);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>Fold backward: unfold the gradient back to column shape</summary>
    internal static void FoldBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var kernelSize = (int[])savedState[0];
        var stride = (int[])savedState[1];
        var padding = (int[])savedState[2];

        var grad = engine.Unfold(gradOutput, kernelSize, stride, padding);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>MaxPool2D backward: uses engine.MaxPool2DBackward with saved max indices</summary>
    internal static void MaxPool2DBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var maxIndices = (int[,,,,])savedState[0];
        var poolSize = (int[])savedState[1];
        var stride = (int[])savedState[2];

        if (CreatesGraph && TrySelectionBackward("MaxPool2DBackward", gradOutput, inputs[0],
                MaxPool2DGlobalIndices(maxIndices, inputs[0]._shape), engine, grads))
            return;
        var grad = engine.MaxPool2DBackward(gradOutput, maxIndices, inputs[0]._shape, poolSize, stride);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>
    /// MaxPool2D backward for an unpadded pool recorded without indices (savedState: pool size, stride): the CPU engine
    /// re-scans the forward input for each window's winner (<see cref="CpuEngine.MaxPool2DBackwardRecomputeInto{T}"/>,
    /// the same winner rule the indexed pool records); any other engine recovers the winners with its indexed pool.
    /// </summary>
    internal static void MaxPool2DRecomputeBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var poolSize = (int[])savedState[0];
        var stride = (int[])savedState[1];
        Tensor<T> grad;
        if (engine.TryGet<CpuEngine>(out var cpu) && !engine.SupportsGpu)
        {
            grad = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[0]._shape);
            cpu.MaxPool2DBackwardRecomputeInto(grad, gradOutput, inputs[0], poolSize[0], poolSize[1], stride[0], stride[1], accumulate: false);
        }
        else
        {
            // Winners as an index TENSOR, which a GPU engine keeps on the device: the int[,,,,] form is a host array, so
            // recovering it downloaded the indices every step -- inside a captured compiled step that read aborted the
            // capture (CUDA 900) and left the plan on the eager path (measured: the parity CNN's compiled step 27.2 ms
            // against 0.46 ms for PyTorch's CUDA graph).
            Tensor<int> maxIndices;
            using (new NoGradScope<T>())
                engine.MaxPool2DWithTensorIndices(inputs[0], poolSize, stride, out maxIndices);
            grad = engine.MaxPool2DBackwardWithTensorIndices(gradOutput, maxIndices, inputs[0]._shape, poolSize, stride);
        }
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>
    /// MaxPool2D backward for a padded pool recorded without indices (savedState: pool size, stride, padding): the
    /// winners are recovered with the same padded indexed pool the eager tape records
    /// (<see cref="CpuEngine.MaxPool2DPaddedWithTensorIndices{T}"/>), then routed as <see cref="MaxPool2DTensorIndicesBackward"/> does.
    /// </summary>
    internal static void MaxPool2DPaddedRecomputeBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var poolSize = (int[])savedState[0];
        var stride = (int[])savedState[1];
        int padding = (int)savedState[2];
        var cpu = engine.As<CpuEngine>() ?? new CpuEngine();
        Tensor<int> maxIndices;
        using (new NoGradScope<T>())
            cpu.MaxPool2DPaddedWithTensorIndices(inputs[0], poolSize[0], stride[0], padding, out maxIndices);
        var grad = engine.MaxPool2DBackwardWithTensorIndices(gradOutput, maxIndices, inputs[0]._shape, poolSize, stride);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>MaxPool2D backward with tensor-resident flat spatial indices.</summary>
    internal static void MaxPool2DTensorIndicesBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var maxIndices = (Tensor<int>)savedState[0];
        var poolSize = (int[])savedState[1];
        var stride = (int[])savedState[2];
        if (CreatesGraph && TrySelectionBackward("MaxPool2DBackward", gradOutput, inputs[0],
                PlaneTensorIndicesToGlobal(maxIndices, gradOutput._shape, inputs[0]._shape, 2), engine, grads))
            return;
        var grad = engine.MaxPool2DBackwardWithTensorIndices(
            gradOutput, maxIndices, inputs[0]._shape, poolSize, stride);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>AvgPool2D backward: uses engine.AvgPool2DBackward</summary>
    internal static void AvgPool2DBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var poolSize = (int[])savedState[0];
        var stride = (int[])savedState[1];
        // [2] padding and [3] divisor rule. Absent on nodes from the int[] overload, which has no padding, and on
        // plans serialized before they were saved; those replay the old unpadded gradient.
        var padding = savedState.Length > 2 ? savedState[2] as int[] : null;
        bool countIncludePad = savedState.Length > 3 && savedState[3] is true;

        if (CreatesGraph && AvgPool2DBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, padding, poolSize, stride, countIncludePad))
            return;

        var grad = engine.AvgPool2DBackward(gradOutput, inputs[0]._shape, poolSize, stride, padding, countIncludePad);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of AvgPool2DBackward, kept out of it so its first-order path allocates no closure.
    private static bool AvgPool2DBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int[]? padding,
            int[] poolSize,
            int[] stride,
            bool countIncludePad)
        => TryLinearBackward("AvgPool2DBackward", AvgPool2DBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => padding is null
                ? e.AvgPool2D(w, poolSize, stride)
                : e.AvgPool2D(w, poolSize[0], stride[0], padding[0], countIncludePad));

    /// <summary>BatchNorm backward: uses engine.BatchNormBackward</summary>
    internal static void BatchNormBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // inputs[0] = input, inputs[1] = gamma, inputs[2] = beta
        var mean = (Tensor<T>)savedState[0];
        var variance = (Tensor<T>)savedState[1];
        var epsilon = (double)savedState[2];
        if (TrySecondOrderBatchNorm(gradOutput, inputs, engine, grads, epsilon)) return;

        var gradInput = engine.BatchNormBackward(
            gradOutput, inputs[0], inputs[1], mean, variance, epsilon,
            out var gradGamma, out var gradBeta);

        DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        DifferentiableOps.AccumulateGrad(grads, inputs[1], gradGamma, engine);
        DifferentiableOps.AccumulateGrad(grads, inputs[2], gradBeta, engine);
    }

    /// <summary>
    /// Backward of a training BatchNorm followed by ReLU, fused by the compiled plan
    /// (<see cref="Compilation.BatchNormReluFusionPattern"/>): <paramref name="output"/> is the ReLU's output, which masks
    /// the incoming gradient exactly as the ReLU's input would (ReLU(z) &gt; 0 exactly when z &gt; 0); then the BatchNorm
    /// backward. One launch on a backend with the register-resident kernel, else ReluBackward and BatchNormBackward.
    /// </summary>
    // The fused BatchNorm+ReLU node's fourth saved slot says whether its last forward ran the register-resident kernel,
    // the only forward whose ReLU mask the backward kernel can rebuild bit for bit from the input.
    // The second gradient contribution a compiled GPU step parked for this output (GradientDeferral), or null.
    private static Tensor<T>? TakeParkedGradient(IEngine engine, Tensor<T> output)
        => engine.As<DirectGpuTensorEngine>()?.DeferredGradients is { } deferral ? deferral.Take(output) : null;

    // The fallback of a backward that could not sum the parked contribution in its kernel: gradOutput + parked, as the
    // accumulation would have added it.
    private static Tensor<T> AddParked(IEngine engine, Tensor<T> gradOutput, Tensor<T> parked)
    {
        using (new NoGradScope<T>()) engine.TensorAddInPlace(gradOutput, parked);
        return gradOutput;
    }

    private static bool MaskFromInput(object[] savedState)
        => savedState.Length > 3 && savedState[3] is bool[] { Length: 1 } usedKernel && usedKernel[0];

    internal static void BatchNormReluBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var mean = (Tensor<T>)savedState[0];
        var variance = (Tensor<T>)savedState[1];
        var epsilon = (double)savedState[2];
        Tensor<T> gradInput, gradGamma, gradBeta;
        var parked = TakeParkedGradient(engine, output);
        Tensor<T>? intoInput = null;
        bool addInput = false;
        if (engine.TryGet<DirectGpuTensorEngine>(out var gpu) && !DifferentiableOps.IsRecording<T>() && !Compilation.GraphMode.IsActive)
            intoInput = DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[0], engine, out addInput);
        if (gpu is not null
            && gpu.TryBatchNormReluBackwardCore(gradOutput, output, inputs[0], inputs[1], mean, variance, epsilon, false,
                MaskFromInput(savedState) ? inputs[2] : null, parked, intoInput, addInput) is { } fused)
        {
            if (intoInput is not null && ReferenceEquals(fused.GradInput, intoInput))
            {
                // The input gradient landed in (or was added to) its accumulator in the kernel.
                DifferentiableOps.CommitDirectGradWrite(grads, inputs[0], intoInput);
                DifferentiableOps.AccumulateGrad(grads, inputs[1], fused.GradGamma, engine);
                DifferentiableOps.AccumulateGrad(grads, inputs[2], fused.GradBeta, engine);
                return;
            }
            gradInput = fused.GradInput;
            gradGamma = fused.GradGamma;
            gradBeta = fused.GradBeta;
        }
        else
        {
            if (parked is not null) gradOutput = AddParked(engine, gradOutput, parked);
            var masked = engine.ReluBackward(gradOutput, output);
            gradInput = engine.BatchNormBackward(masked, inputs[0], inputs[1], mean, variance, epsilon,
                out gradGamma, out gradBeta);
        }
        DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        DifferentiableOps.AccumulateGrad(grads, inputs[1], gradGamma, engine);
        DifferentiableOps.AccumulateGrad(grads, inputs[2], gradBeta, engine);
    }

    /// <summary>
    /// Backward of a training BatchNorm whose output feeds a LeakyReLU of positive slope -- fused by the compiled plan
    /// (<see cref="Compilation.BatchNormLeakyReluFusionPattern"/>). inputs = x, gamma, beta; <paramref name="output"/> is
    /// the LeakyReLU's output; savedState = mean, variance, epsilon, whether the forward ran the kernel, slope. One launch
    /// where the backend takes it, else LeakyReluBackward (on the output: the same sign as its input) and
    /// BatchNormBackward.
    /// </summary>
    internal static void BatchNormLeakyReluBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var mean = (Tensor<T>)savedState[0];
        var variance = (Tensor<T>)savedState[1];
        var epsilon = (double)savedState[2];
        var slope = (double)savedState[4];
        Tensor<T> gradInput, gradGamma, gradBeta;
        var parked = TakeParkedGradient(engine, output);
        Tensor<T>? intoInput = null;
        bool addInput = false;
        if (engine.TryGet<DirectGpuTensorEngine>(out var gpu) && !DifferentiableOps.IsRecording<T>() && !Compilation.GraphMode.IsActive)
            intoInput = DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[0], engine, out addInput);
        if (gpu is not null
            && gpu.TryBatchNormReluBackwardCore(gradOutput, output, inputs[0], inputs[1], mean, variance, epsilon, false,
                MaskFromInput(savedState) ? inputs[2] : null, parked, intoInput, addInput, (float)slope) is { } fused)
        {
            if (intoInput is not null && ReferenceEquals(fused.GradInput, intoInput))
            {
                DifferentiableOps.CommitDirectGradWrite(grads, inputs[0], intoInput);
                DifferentiableOps.AccumulateGrad(grads, inputs[1], fused.GradGamma, engine);
                DifferentiableOps.AccumulateGrad(grads, inputs[2], fused.GradBeta, engine);
                return;
            }
            gradInput = fused.GradInput;
            gradGamma = fused.GradGamma;
            gradBeta = fused.GradBeta;
        }
        else
        {
            if (parked is not null) gradOutput = AddParked(engine, gradOutput, parked);
            var scaled = engine.LeakyReluBackward(gradOutput, output, slope);
            gradInput = engine.BatchNormBackward(scaled, inputs[0], inputs[1], mean, variance, epsilon,
                out gradGamma, out gradBeta);
        }
        DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        DifferentiableOps.AccumulateGrad(grads, inputs[1], gradGamma, engine);
        DifferentiableOps.AccumulateGrad(grads, inputs[2], gradBeta, engine);
    }

    /// <summary>
    /// Backward of a convolution whose channel bias feeds a training BatchNorm + activation, the bias folded into the
    /// BatchNorm by the compiled plan (<see cref="Compilation.ConvBiasBatchNormFusionPattern"/>). inputs = x, kernel, bias,
    /// gamma, beta; savedState = the convolution's backward and saved state, the BatchNorm + activation's backward and saved
    /// state, and z, the bias-free convolution output the BatchNorm normalized. The BatchNorm + activation backward gives
    /// z's gradient, the convolution's backward takes it to x and the kernel, and the bias gets its exact gradient, zero:
    /// the per-channel sum of a training BatchNorm's input gradient vanishes.
    /// </summary>
    internal static void ConvBiasBatchNormBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (typeof(T) == typeof(float) && savedState.Length > 5
            && savedState[5] is Compilation.ChannelsLastSlot { Any: true } channelsLast)
        {
            Compilation.ChannelsLastBackward.ConvBiasBatchNorm((Tensor<float>)(object)gradOutput,
                (Tensor<float>[])(object)inputs, (Tensor<float>)(object)output, savedState, channelsLast, engine,
                (Dictionary<Tensor<float>, Tensor<float>>)(object)grads);
            return;
        }
        var convBackward = (BackwardFunction<T>)savedState[0];
        var convSaved = (object[])savedState[1];
        var innerBackward = (BackwardFunction<T>)savedState[2];
        var innerSaved = (object[])savedState[3];
        var z = (Tensor<T>)savedState[4];
        innerBackward(gradOutput, new[] { z, inputs[3], inputs[4] }, output, innerSaved, engine, grads);
        if (grads.TryGetValue(z, out var gradZ))
        {
            grads.Remove(z);
            convBackward(gradZ, new[] { inputs[0], inputs[1] }, z, convSaved, engine, grads);
        }
        if (DifferentiableOps.IsGradientRequired(inputs[2]))
            DifferentiableOps.AccumulateGrad(grads, inputs[2], engine.TensorZerosLike(inputs[2]), engine);
    }

    /// <summary>
    /// Backward of a convolution and its per-channel epilogue fused by the compiled plan
    /// (<see cref="Compilation.ConvChannelEpilogueFusionPattern"/>): y = act(((z + bias) * scale) + shift), z the
    /// convolution's output. inputs = x, kernel, then the bias, scale and shift that are present (their indices in
    /// savedState); savedState = the convolution's backward and saved state, z, the activation code, its slope and the
    /// three indices (-1: absent). One pass gives z's gradient act'(y) * dy * scale where no epilogue parameter needs its
    /// own; the scale's and shift's gradients (the sum of the pre-activation gradient times the scaled input, and of the
    /// pre-activation gradient) and the bias's (the sum of z's gradient) are reduced per channel only where required.
    /// </summary>
    internal static void ConvChannelEpilogueBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (typeof(T) == typeof(float) && savedState.Length > 8
            && savedState[8] is Compilation.ChannelsLastSlot { Any: true } channelsLast)
        {
            Compilation.ChannelsLastBackward.ConvChannelEpilogue((Tensor<float>)(object)gradOutput,
                (Tensor<float>[])(object)inputs, (Tensor<float>)(object)output, savedState, channelsLast, engine,
                (Dictionary<Tensor<float>, Tensor<float>>)(object)grads);
            return;
        }
        var convBackward = (BackwardFunction<T>)savedState[0];
        var convSaved = (object[])savedState[1];
        var z = (Tensor<T>)savedState[2];
        int activation = (int)savedState[3];
        double slope = (double)savedState[4];
        int biasIndex = (int)savedState[5], scaleIndex = (int)savedState[6], shiftIndex = (int)savedState[7];
        var bias = biasIndex >= 0 ? inputs[biasIndex] : null;
        var scale = scaleIndex >= 0 ? inputs[scaleIndex] : null;
        var shift = shiftIndex >= 0 ? inputs[shiftIndex] : null;
        bool scaleGrad = scale is not null && DifferentiableOps.IsGradientRequired(scale);
        bool shiftGrad = shift is not null && DifferentiableOps.IsGradientRequired(shift);
        var channelAxes = new[] { 0, 2, 3 };

        Tensor<T>? gradZ = null;
        // One pass to z's gradient when no epilogue parameter needs the pre-activation gradient itself.
        if (typeof(T) == typeof(float) && !scaleGrad && !shiftGrad && engine.TryGet<DirectGpuTensorEngine>(out var gpu))
            gradZ = (Tensor<T>?)(object?)gpu.TryChannelEpilogueBackward((Tensor<float>)(object)gradOutput,
                (Tensor<float>)(object)output, (Tensor<float>?)(object?)scale, activation, (float)slope);
        if (gradZ is null)
        {
            var gradPre = activation == Engines.DirectGpu.ChannelEpilogueActivation.Relu
                ? engine.ReluBackward(gradOutput, output)
                : activation == Engines.DirectGpu.ChannelEpilogueActivation.LeakyRelu
                    ? engine.LeakyReluBackward(gradOutput, output, slope)
                    : gradOutput;
            if (shiftGrad)
                DifferentiableOps.AccumulateGrad(grads, shift!,
                    engine.Reshape(engine.ReduceSum(gradPre, channelAxes, keepDims: false), shift!._shape), engine);
            if (scaleGrad)
            {
                var scaledInput = bias is null ? z : engine.TensorChannelBiasAdd(z, bias);
                DifferentiableOps.AccumulateGrad(grads, scale!,
                    engine.Reshape(engine.ReduceSum(engine.TensorMultiply(gradPre, scaledInput), channelAxes, keepDims: false),
                        scale!._shape), engine);
            }
            gradZ = scale is null ? gradPre
                : engine.TryGet<CpuEngine>(out var host) ? host.TensorBroadcastMultiply(gradPre, scale)
                : throw new System.NotSupportedException("ConvChannelEpilogue backward needs a CpuEngine-derived engine.");
        }
        if (bias is not null && DifferentiableOps.IsGradientRequired(bias))
            DifferentiableOps.AccumulateGrad(grads, bias, engine.ReduceSum(gradZ, channelAxes, keepDims: false), engine);
        convBackward(gradZ, new[] { inputs[0], inputs[1] }, z, convSaved, engine, grads);
    }

    /// <summary>
    /// Backward of a training BatchNorm whose output feeds a ReLU6 -- fused by the compiled plan
    /// (<see cref="Compilation.BatchNormRelu6FusionPattern"/>). inputs = x, gamma, beta; <paramref name="output"/> is the
    /// ReLU6's output. Its mask comes from the output: 0 &lt; ReLU6(z) &lt; 6 exactly when 0 &lt; z &lt; 6, so the
    /// BatchNorm output is never kept for it.
    /// </summary>
    internal static void BatchNormRelu6Backward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var mean = (Tensor<T>)savedState[0];
        var variance = (Tensor<T>)savedState[1];
        var epsilon = (double)savedState[2];
        var parked = TakeParkedGradient(engine, output);
        if (parked is not null) gradOutput = AddParked(engine, gradOutput, parked);
        var masked = engine.Relu6Backward(gradOutput, output);
        var gradInput = engine.BatchNormBackward(masked, inputs[0], inputs[1], mean, variance, epsilon,
            out var gradGamma, out var gradBeta);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        DifferentiableOps.AccumulateGrad(grads, inputs[1], gradGamma, engine);
        DifferentiableOps.AccumulateGrad(grads, inputs[2], gradBeta, engine);
    }

    /// <summary>
    /// Backward of a training BatchNorm whose output, plus a residual, feeds a ReLU -- fused by the compiled plan
    /// (<see cref="Compilation.BatchNormAddReluFusionPattern"/>). inputs = x, gamma, beta, residual; <paramref name="output"/>
    /// is the ReLU's output. The masked gradient is the residual's gradient and the BatchNorm output's. One launch on a
    /// backend with the register-resident kernel, else ReluBackward and BatchNormBackward.
    /// </summary>
    internal static void BatchNormAddReluBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var mean = (Tensor<T>)savedState[0];
        var variance = (Tensor<T>)savedState[1];
        var epsilon = (double)savedState[2];
        Tensor<T> gradInput, gradGamma, gradBeta, gradResidual;
        var parked = TakeParkedGradient(engine, output);
        if (engine.TryGet<DirectGpuTensorEngine>(out var gpu)
            && gpu.TryBatchNormReluBackward(gradOutput, output, inputs[0], inputs[1], mean, variance, epsilon, true,
                out var fusedGamma, out var fusedBeta, out var fusedResidual, gradOutput2: parked) is { } fusedInput)
        {
            gradInput = fusedInput;
            gradGamma = fusedGamma!;
            gradBeta = fusedBeta!;
            gradResidual = fusedResidual!;
        }
        else
        {
            if (parked is not null) gradOutput = AddParked(engine, gradOutput, parked);
            gradResidual = engine.ReluBackward(gradOutput, output);
            gradInput = engine.BatchNormBackward(gradResidual, inputs[0], inputs[1], mean, variance, epsilon,
                out gradGamma, out gradBeta);
        }
        DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        DifferentiableOps.AccumulateGrad(grads, inputs[1], gradGamma, engine);
        DifferentiableOps.AccumulateGrad(grads, inputs[2], gradBeta, engine);
        DifferentiableOps.AccumulateGrad(grads, inputs[3], gradResidual, engine);
    }

    /// <summary>
    /// #639: backward for the AFFINE batch-norm (running-stats inference form), the single
    /// differentiable op that replaces the ~6-primitive batch=1 BN fallback. mean/variance are
    /// CONSTANTS (running stats), so only inputs[0]=x, inputs[1]=gamma, inputs[2]=beta get
    /// gradients. CpuEngine uses a fused typed kernel; other engines use a primitive fallback.
    /// </summary>
    internal static void BatchNormAffineBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var mean = (Tensor<T>)savedState[0];
        var variance = (Tensor<T>)savedState[1];
        var epsilon = (double)savedState[2];
        if (TrySecondOrderBatchNormAffine(gradOutput, inputs, engine, grads, mean, variance, epsilon)) return;

        Tensor<T> gradInput, gradGamma, gradBeta;
        // DirectGpuTensorEngine inherits CpuEngine, so a bare `is CpuEngine` would silently route
        // a GPU engine into the CPU fused backward (host<->device ping-pong, the worst outcome).
        // Only take the CPU fused kernel for a genuine CPU engine; GPU engines use the
        // engine-generic primitive fallback below, which dispatches each op to the GPU backend.
        if (engine.TryGet<CpuEngine>(out var cpu) && !engine.SupportsGpu)
        {
            gradInput = cpu.BatchNormAffineBackward(
                gradOutput, inputs[0], inputs[1], mean, variance, epsilon, out gradGamma, out gradBeta);
        }
        else
        {
            // Engine-generic primitive fallback (NCHW; gamma/mean/var are [C]).
            int C = inputs[1].Length;
            var bshape = new[] { 1, C, 1, 1 };
            var eps = MathHelper.GetNumericOperations<T>().FromDouble(epsilon);
            var std = engine.TensorSqrt(engine.TensorAddScalar(variance, eps)); // [C]
            var inv = engine.TensorReciprocal(std);                             // 1/std [C]
            var scale = engine.TensorMultiply(inputs[1], inv);                  // gamma/std [C]
            gradInput = engine.TensorMultiply(gradOutput, engine.Reshape(scale, bshape));
            var xhat = engine.TensorMultiply(
                engine.TensorSubtract(inputs[0], engine.Reshape(mean, bshape)),
                engine.Reshape(inv, bshape));
            gradGamma = engine.ReduceSum(engine.TensorMultiply(gradOutput, xhat), new[] { 0, 2, 3 }, false);
            gradBeta = engine.ReduceSum(gradOutput, new[] { 0, 2, 3 }, false);
        }

        DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        DifferentiableOps.AccumulateGrad(grads, inputs[1], gradGamma, engine);
        DifferentiableOps.AccumulateGrad(grads, inputs[2], gradBeta, engine);
    }

    /// <summary>LayerNorm backward: uses engine.LayerNormBackward</summary>
    internal static void LayerNormBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // savedState[0]/[1] are either raw Tensor<T> (eager path) or a shared
        // LayerNormStateRef<T> holder (lazy/compiled path). The holder lets the
        // realize-time forward hand correctly-shaped mean/variance to backward by
        // reference, sidestepping the trace-vs-replay rank mismatch that otherwise
        // threw "Destination is too short" and disabled the fused path entirely.
        // Fail FAST when the holder was never populated (a realize-time wiring bug):
        // letting a null flow into engine.LayerNormBackward would crash deeper with
        // far less actionable context.
        var mean = savedState[0] is LayerNormStateRef<T> mref
            ? mref.Mean ?? throw new InvalidOperationException(
                "LayerNorm backward: state holder has no Mean — the realize-time forward " +
                "never populated it before this replay (lazy/compiled-path wiring bug).")
            : (Tensor<T>)savedState[0];
        var variance = savedState[1] is LayerNormStateRef<T> vref
            ? vref.Variance ?? throw new InvalidOperationException(
                "LayerNorm backward: state holder has no Variance — the realize-time forward " +
                "never populated it before this replay (lazy/compiled-path wiring bug).")
            : (Tensor<T>)savedState[1];
        var epsilon = (double)savedState[2];
        if (TrySecondOrderLayerNorm(gradOutput, inputs, engine, grads, epsilon)) return;

        // In a resident step the three gradients land in their accumulators directly (the input's added in the same
        // pass when it is not its first contribution, where the backend can).
        if (engine.TryGet<DirectGpuTensorEngine>(out var gpuNorm)
            && !DifferentiableOps.IsRecording<T>()
            && !Compilation.GraphMode.IsActive)
        {
            var intoInput = DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[0], engine, out bool addInput);
            var intoGamma = DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[1], engine, out bool addGamma);
            var intoBeta = DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[2], engine, out bool addBeta);
            if (gpuNorm.TryLayerNormBackwardResident(gradOutput, inputs[0], inputs[1], mean, variance, epsilon,
                    intoInput, addInput, intoGamma, addGamma, intoBeta, addBeta,
                    out var residentInput, out var residentGamma, out var residentBeta)
                && residentInput is not null && residentGamma is not null && residentBeta is not null)
            {
                void Land(Tensor<T> input, Tensor<T>? into, Tensor<T> grad)
                {
                    if (into is not null && ReferenceEquals(grad, into))
                        DifferentiableOps.CommitDirectGradWrite(grads, input, into);
                    else
                        DifferentiableOps.AccumulateGrad(grads, input, grad, engine);
                }
                Land(inputs[0], intoInput, residentInput);
                Land(inputs[1], intoGamma, residentGamma);
                Land(inputs[2], intoBeta, residentBeta);
                return;
            }
        }

        var gradInput = engine.LayerNormBackward(
            gradOutput, inputs[0], inputs[1], mean, variance, epsilon,
            out var gradGamma, out var gradBeta);

        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradGamma, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[2])) DifferentiableOps.AccumulateGrad(grads, inputs[2], gradBeta, engine);
    }

    /// <summary>GroupNorm backward: uses engine.GroupNormBackward</summary>
    internal static void GroupNormBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numGroups = (int)savedState[0];
        // A lazy training node keeps one holder in both statistic slots; the eager tape keeps the tensors.
        var mean = savedState[1] is GroupNormStateRef<T> meanRef ? meanRef.RequireMean() : (Tensor<T>)savedState[1];
        var variance = savedState[2] is GroupNormStateRef<T> varianceRef ? varianceRef.RequireVariance() : (Tensor<T>)savedState[2];
        var epsilon = (double)savedState[3];
        if (TrySecondOrderGroupNorm(gradOutput, inputs, engine, grads, numGroups, epsilon)) return;

        var gradInput = engine.GroupNormBackward(
            gradOutput, inputs[0], numGroups, inputs[1], mean, variance, epsilon,
            out var gradGamma, out var gradBeta);

        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradGamma, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[2])) DifferentiableOps.AccumulateGrad(grads, inputs[2], gradBeta, engine);
    }

    /// <summary>RMSNorm backward: uses engine.RMSNormBackward</summary>
    internal static void RMSNormBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        bool needInput = DifferentiableOps.IsGradientRequired(inputs[0]);
        bool needGamma = DifferentiableOps.IsGradientRequired(inputs[1]);
        if (!needInput && !needGamma)
            return;

        var rms = (Tensor<T>)savedState[0];
        var epsilon = (double)savedState[1];
        if (TrySecondOrderRMSNorm(gradOutput, inputs, engine, grads, epsilon)) return;

        if (!CreatesGraph && engine.TryGet<DirectGpuTensorEngine>(out var gpuRms))
        {
            bool addIn = false, addGam = false;
            var intoIn = needInput ? DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[0], engine, out addIn) : null;
            var intoGam = needGamma ? DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[1], engine, out addGam) : null;
            if (gpuRms.TryRmsNormBackwardDirect(gradOutput, inputs[0], inputs[1], rms, epsilon,
                    needInput, needGamma, intoIn, addIn, intoGam, addGam, out var gIn, out var gGam))
            {
                if (needInput && gIn is not null)
                {
                    if (intoIn is not null && ReferenceEquals(gIn, intoIn))
                        DifferentiableOps.CommitDirectGradWrite(grads, inputs[0], intoIn);
                    else
                        DifferentiableOps.AccumulateGrad(grads, inputs[0], gIn, engine);
                }
                if (needGamma && gGam is not null)
                {
                    if (intoGam is not null && ReferenceEquals(gGam, intoGam))
                        DifferentiableOps.CommitDirectGradWrite(grads, inputs[1], intoGam);
                    else
                        DifferentiableOps.AccumulateGrad(grads, inputs[1], gGam, engine);
                }
                return;
            }
        }

        var gradInput = engine.RMSNormBackward(
            gradOutput, inputs[0], inputs[1], rms, epsilon, out var gradGamma);

        if (needInput)
            DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        if (needGamma)
            DifferentiableOps.AccumulateGrad(grads, inputs[1], gradGamma, engine);
    }

    /// <summary>
    /// Interleaved-RoPE backward. RoPE is an orthogonal rotation R(θ) applied per (2i, 2i+1) pair, so its
    /// Jacobian is that rotation matrix and the input gradient is R(θ)^T · gradOutput = R(-θ) · gradOutput —
    /// i.e. the same interleaved rotation with the sine negated. Reuses the forward kernel with a negated sin
    /// cache, so it stays float-specialized and matches the forward exactly.
    /// </summary>
    internal static void ApplyRoPEInterleavedBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var cos = (Tensor<T>)savedState[0];
        var sin = (Tensor<T>)savedState[1];
        var startPosition = (int)savedState[2];

        var numOps = MathHelper.GetNumericOperations<T>();
        var negSin = engine.TensorMultiplyScalar(sin, numOps.FromDouble(-1.0));
        var gradInput = engine.ApplyRoPEInterleaved(gradOutput, cos, negSin, startPosition);

        DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
    }

    /// <summary>InstanceNorm backward: uses engine.InstanceNormBackward</summary>
    internal static void InstanceNormBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var mean = (Tensor<T>)savedState[0];
        var variance = (Tensor<T>)savedState[1];
        var epsilon = (double)savedState[2];
        if (TrySecondOrderInstanceNorm(gradOutput, inputs, engine, grads, epsilon)) return;

        var gradInput = engine.InstanceNormBackward(
            gradOutput, inputs[0], inputs[1], mean, variance, epsilon,
            out var gradGamma, out var gradBeta);

        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradGamma, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[2])) DifferentiableOps.AccumulateGrad(grads, inputs[2], gradBeta, engine);
    }

    /// <summary>Dropout backward: uses engine.DropoutBackward with saved mask</summary>
    internal static void DropoutBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var mask = (Tensor<T>)savedState[0];
        var dropoutRate = (double)savedState[1];

        var grad = CreatesGraph ? DropoutBackwardCreateGraph(gradOutput, engine, mask, dropoutRate) : engine.DropoutBackward(gradOutput, mask, dropoutRate);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of DropoutBackward, kept out of it so its first-order path allocates no closure.
    private static Tensor<T> DropoutBackwardCreateGraph(
            Tensor<T> gradOutput,
            IEngine engine,
            Tensor<T> mask,
            double dropoutRate)
        => DiagonalLinearGrad("DropoutBackward", gradOutput, engine, (e, w) => e.DropoutBackward(w, mask, dropoutRate));

    /// <summary>Embedding backward: uses engine.EmbeddingBackward</summary>
    internal static void EmbeddingBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var indices = (Tensor<int>)savedState[0];
        var vocabSize = (int)savedState[1];
        var embeddingDim = (int)savedState[2];

        // Under create-graph: the scatter-add into the table is linear in the upstream gradient; its adjoint is the
        // lookup itself.
        var embeddingGradShape = gradOutput._shape;
        if (CreatesGraph && EmbeddingBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, indices, embeddingGradShape))
            return;

        var grad = engine.EmbeddingBackward(gradOutput, indices, vocabSize, embeddingDim);
        // Gradient flows to the embedding table (inputs[0])
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of EmbeddingBackward, kept out of it so its first-order path allocates no closure.
    private static bool EmbeddingBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<int> indices,
            int[] embeddingGradShape)
        => TryLinearBackward("EmbeddingBackward", EmbeddingBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => ToShape(e, e.Embedding(indices, w), embeddingGradShape));

    /// <summary>
    /// TensorEmbeddingLookup backward: scatter-add gradOutput rows back into
    /// the embedding table at the saved index positions. The forward stores
    /// indices as a snapshotted long[] (widened from whatever TIndex was
    /// originally — typically int or long) + the original index shape so the
    /// savedState array sticks to types the SavedStateSerializer supports
    /// (Tensor&lt;TIndex&gt; for non-T would throw on serialization). long
    /// is used end-to-end so vocabulary sizes above int.MaxValue (large-scale
    /// retrieval embeddings) round-trip losslessly.
    ///
    /// <para>A legacy int[] saved-state slot is still supported on the read
    /// path so plans serialized before the long widening continue to load —
    /// CompiledPlanLoader.LoadTrainingAsync on existing artifacts must not
    /// break. The int[] entries are widened to long[] at materialisation
    /// time.</para>
    /// </summary>
    internal static void TensorEmbeddingLookupBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // savedState[0] is the indices buffer. Accept either the new
        // long[] format (current writers) or the legacy int[] format
        // (plans saved before the widening) so existing serialised
        // artifacts continue to load cleanly.
        long[] indicesData;
        switch (savedState[0])
        {
            case long[] l:
                indicesData = l;
                break;
            case int[] i32:
                indicesData = new long[i32.Length];
                for (int k = 0; k < i32.Length; k++) indicesData[k] = i32[k];
                break;
            default:
                throw new InvalidOperationException(
                    $"TensorEmbeddingLookup backward saved-state[0] must be long[] or int[]; got {savedState[0]?.GetType().FullName ?? "null"}.");
        }
        var indicesShape = (int[])savedState[1];
        var vocabSize = (int)savedState[2];
        var embeddingDim = (int)savedState[3];

        // Under create-graph: the scatter-add as a recorded sparse map (the sparse-gradient record below is no
        // tensor of the graph), so the table's gradient stays differentiable.
        if (CreatesGraph)
        {
            DifferentiableOps.AccumulateGrad(grads, inputs[0], EmbeddingGradRecorded(gradOutput, indicesData, vocabSize, embeddingDim), engine);
            return;
        }

        // Resident step (and so every captured replay): scatter through the forward's stable on-device index buffer,
        // which the plan refreshes before each launch. A host index array here would be uploaded inside the capture
        // and replayed with the capture step's ids, as the float-index sister path documents.
        if (engine.TryGet<AiDotNet.Tensors.Engines.DirectGpuTensorEngine>(out var deEmb) && deEmb.ResidentStepActive
            && deEmb.TryEmbeddingBackwardResident<T>(gradOutput, savedState[0], indicesData.Length, vocabSize, embeddingDim, inputs[0]._shape) is { } residentTableGrad)
        {
            DifferentiableOps.AccumulateGrad(grads, inputs[0], residentTableGrad, engine);
            return;
        }

        var indices = new Tensor<long>(indicesData, indicesShape);

        // Sparse-grad recording: (gradOutput, indices) is everything a
        // sparse-aware optimizer needs to scatter-update only the accessed rows of the
        // embedding table. No allocation here — the Build factory just wraps the existing
        // tensor references. Sparse-aware Adam/AdamW pick this up via
        // DifferentiableOps.GetSparseEmbeddingGradsFor; dense-path optimizers consume the
        // same sparse contribution via SparseEmbeddingGradient.ToDense(engine).
        var sparseGrad = SparseEmbeddingGradient<T>.Build(gradOutput, indices, vocabSize, embeddingDim);
        DifferentiableOps.AccumulateSparseEmbeddingGrad(inputs[0], sparseGrad);

        // Dense fallback ONLY when the tape isn't wired with the sparse-grad array
        // (compiled-plan paths and other non-GradientTape backward drivers that
        // never call SetIndexedSparseGrads). In every other case the sparse-grad
        // array is the single source of truth — the consumer optimizers
        // (sparse-aware Adam/AdamW scatter direct; the 17 dense-path optimizers
        // ToDense internally) cover both representations. Skipping the dense
        // alloc here is the actual perf win — for paper-default LayoutXLM the
        // saved [vocabSize=250002, embeddingDim=768] tensor is 768 MB per
        // backward, against ~16 rows of real signal. Mirrors the
        // TensorEmbeddingLookupFromFloatIndicesBackward sister path.
        if (DifferentiableOps.GetSparseEmbeddingGradsFor(inputs[0]) is null)
        {
            var dense = engine.TensorEmbeddingLookupBackward<T, long>(gradOutput, indices, vocabSize, embeddingDim);
            DifferentiableOps.AccumulateGrad(grads, inputs[0], dense, engine);
        }
    }

    /// <summary>
    /// AiDotNet#1331 companion to <see cref="TensorEmbeddingLookupBackward"/>: scatters
    /// the upstream gradient back to the embedding table using indices read FRESH from
    /// the captured float-indices tensor (savedState[0]). Reading at backward time keeps
    /// gradient routing consistent with the forward replay — both pull from the same
    /// live tensor reference, so a plan.Step() after the user updates the float input's
    /// data in place performs forward gather AND backward scatter against the same row IDs.
    /// </summary>
    internal static void TensorEmbeddingLookupFromFloatIndicesBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var capturedFloatIdx = (Tensor<T>)savedState[0];
        int vocabSize = (int)savedState[1];
        int embeddingDim = (int)savedState[2];

        // Under create-graph: the table's gradient is a scatter-add of the upstream gradient, as a recorded sparse map
        // (its own backward is the lookup), so it stays differentiable. The ids get no gradient.
        if (CreatesGraph)
        {
            var ids = RoIAlignPlan.ToDoubles(capturedFloatIdx);
            var rows = new long[ids.Length];
            for (int i = 0; i < ids.Length; i++) rows[i] = Convert.ToInt64(ids[i]);
            DifferentiableOps.AccumulateGrad(grads, inputs[0], EmbeddingGradRecorded(gradOutput, rows, vocabSize, embeddingDim), engine);
            return;
        }

        // PR #638 A1: resident embedding backward — scatter-add into a resident [vocab,dim] table-grad via the
        // forward's stable on-device index buffer, skipping the capturedFloatIdx.GetDataArray() download (CUDA-900).
        if (engine.TryGet<AiDotNet.Tensors.Engines.DirectGpuTensorEngine>(out var deEmb) && deEmb.ResidentStepActive)
        {
            var residentTableGrad = deEmb.TryEmbeddingBackwardResident<T>(
                gradOutput, capturedFloatIdx, capturedFloatIdx.Length, vocabSize, embeddingDim, inputs[0]._shape);
            if (residentTableGrad is not null)
            {
                DifferentiableOps.AccumulateGrad(grads, inputs[0], residentTableGrad, engine);
                return;
            }
        }

        // Dense device scatter when no sparse-gradient consumer is wired for this parameter (or when the lookup count
        // already meets or exceeds the table's vocabulary size, making dense [V, E] strictly smaller than sparse
        // [N, E] + [N] indices): reads the ids on the device, so neither the ids nor the upstream gradient is
        // downloaded, and the [V, E] result stays resident for accumulation with other uses of a tied table.
        if (engine.TryGet<AiDotNet.Tensors.Engines.DirectGpuTensorEngine>(out var deFloat)
            && (!DifferentiableOps.IsSparseEmbeddingGradWired(inputs[0]) || capturedFloatIdx.Length >= vocabSize)
            && deFloat.TryEmbeddingBackwardFromFloatIds(gradOutput, capturedFloatIdx, vocabSize, embeddingDim) is { } deviceTableGrad)
        {
            DifferentiableOps.AccumulateGrad(grads, inputs[0], deviceTableGrad, engine);
            return;
        }

        // Materialise fresh int indices for this Step. The float input may
        // have been overwritten between forward and backward — that's the
        // whole reason this op exists — so the int[] we build here MUST
        // mirror exactly what the forward Custom op read on the same Step.
        int n = capturedFloatIdx.Length;
        using var floatDataLease = capturedFloatIdx.LeaseReadMemory();
        var floatData = ReadOnlyKernelArray.Of(floatDataLease.Memory);
        var nops = MathHelper.GetNumericOperations<T>();
        var idxLong = new long[n];
        for (int i = 0; i < n; i++)
            idxLong[i] = Convert.ToInt64(nops.ToDouble(floatData[i]));

        var indicesShape = (int[])capturedFloatIdx._shape.Clone();
        var indicesTensor = new Tensor<long>(idxLong, indicesShape);

        // Sparse-grad path (same rationale as TensorEmbeddingLookupBackward above):
        // record (gradOutput, indices) without scattering into [vocabSize, embeddingDim].
        // inputs[0] is the embedding table — the only trainable input.
        // inputs[1] is the float-indices tensor; it carries no gradient.
        var sparseGrad = SparseEmbeddingGradient<T>.Build(gradOutput, indicesTensor, vocabSize, embeddingDim);
        DifferentiableOps.AccumulateSparseEmbeddingGrad(inputs[0], sparseGrad);

        // Dense fallback for callers without the sparse-grad array wired in.
        if (DifferentiableOps.GetSparseEmbeddingGradsFor(inputs[0]) is null)
        {
            var dense = engine.TensorEmbeddingLookupBackward<T, long>(gradOutput, indicesTensor, vocabSize, embeddingDim);
            DifferentiableOps.AccumulateGrad(grads, inputs[0], dense, engine);
        }
    }

    /// <summary>
    /// Backward for the sparse-CE true-class gather (CpuEngine.SparseCEGatherTrueClass): forward returns
    /// out[i] = logP[i, target[i]]; backward scatters gradOutput[i] back to grad_logP[i, target[i]] and 0
    /// elsewhere. Targets are read FRESH from the captured float tensor (savedState[0]) at backward time —
    /// like the #1331 embedding companion — so a plan.Step() after the target was updated in place gathers
    /// AND scatters against the SAME current tokens (no trace-time freeze).
    /// </summary>
    internal static void SparseCEGatherBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var capturedTarget = (Tensor<T>)savedState[0];   // live [B] float targets
        int V = (int)savedState[1];
        var logP = inputs[0];                            // [B, V]
        int B = capturedTarget.Length;
        var nops = MathHelper.GetNumericOperations<T>();
        using var goLease = gradOutput.LeaseReadMemory();
        var go = ReadOnlyKernelArray.Of(goLease.Memory);              // [B]
        using var tgLease = capturedTarget.LeaseReadMemory();
        var tg = ReadOnlyKernelArray.Of(tgLease.Memory);          // [B] live
        var gradLogP = new Tensor<T>(logP._shape);       // zeros [B,V]
        using var glLease = gradLogP.LeaseArray();
        var gl = glLease.Array;
        for (int i = 0; i < B; i++)
        {
            int c = (int)Math.Round(nops.ToDouble(tg[i]));
            if (c >= 0 && c < V) gl[i * V + c] = go[i];   // scatter upstream grad to the true class
        }
        DifferentiableOps.AccumulateGrad(grads, logP, gradLogP, engine);
    }

    /// <summary>
    /// Backward for <see cref="IEngine.TensorGatherClassValues{T}"/>: scatters gradOutput[r] to
    /// grad_values[r, class[r]]. The class indices (savedState[0]) are read at backward time -- the same live tensor
    /// the forward gathered from -- so a compiled replay scatters against the current targets.
    /// </summary>
    internal static void GatherClassValuesBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var classIndices = (Tensor<T>)savedState[0];
        var values = inputs[0];

        // Under create-graph the gradient is itself differentiated (a meta-learner's inner-loop gradient), so it has
        // to come from recorded ops: the scatter kernel below records nothing, and the outer tape lost the edge from
        // the upstream gradient (LEO's meta-gradient through a class-index cross-entropy failed in TransposeBackward).
        // The same scatter as a constant one-hot mask selecting the upstream gradient broadcast over the class axis.
        if (DifferentiableOps._isBackwardCreateGraph)
        {
            DifferentiableOps.AccumulateGrad(grads, values, ClassValuesGradRecorded(gradOutput, classIndices, values._shape, engine), engine);
            return;
        }

        var cpu = engine.As<CpuEngine>() ?? new CpuEngine();
        var gradValues = cpu.ScatterClassValuesGrad(gradOutput, classIndices, values._shape);
        DifferentiableOps.AccumulateGrad(grads, values, gradValues, engine);
    }

    private static Tensor<T> ClassValuesGradRecorded(Tensor<T> gradOutput, Tensor<T> classIndices, int[] valuesShape, IEngine engine)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int numClasses = valuesShape[valuesShape.Length - 1];
        var mask = new Tensor<T>((int[])valuesShape.Clone());
        var classes = classIndices.IsContiguous ? classIndices : classIndices.Contiguous();
        for (int row = 0; row < classes.Length; row++)
        {
            // The forward's rule (CpuEngine.ClassIndexOf): banker's rounding, NaN or out of range ignores the row.
            double value = numOps.ToDouble(classes[row]);
            if (double.IsNaN(value)) continue;
            double rounded = Math.Round(value);
            if (rounded >= 0 && rounded < numClasses)
                mask[row * numClasses + (int)rounded] = numOps.One;
        }

        var rowShape = (int[])valuesShape.Clone();
        rowShape[rowShape.Length - 1] = 1;
        // A recorded select, not mask * gradient: an upstream Inf or NaN would turn 0 * g into NaN at every unselected class,
        // where ScatterClassValuesGrad (the non-create-graph path) writes exactly 0.
        var broadcastGrad = engine.TensorBroadcastTo(engine.Reshape(gradOutput, rowShape), (int[])valuesShape.Clone());
        return engine.TensorWhere(mask, broadcastGrad, new Tensor<T>((int[])valuesShape.Clone()));
    }

    /// <summary>GeGLU backward: dispatches to engine.GeGLUBackward(gradOutput, input, dim).</summary>
    internal static void GeGLUBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var dim = (int)savedState[0];
        if (TryGatedLinearUnitComposite(gradOutput, inputs, engine, grads, dim, (e, b) => e.GELU(b))) return;
        var grad = engine.GeGLUBackward(gradOutput, inputs[0], dim);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>SwiGLU backward: dispatches to engine.SwiGLUBackward.</summary>
    internal static void SwiGLUBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var dim = (int)savedState[0];
        if (TryGatedLinearUnitComposite(gradOutput, inputs, engine, grads, dim, (e, b) => e.Swish(b))) return;
        var grad = engine.SwiGLUBackward(gradOutput, inputs[0], dim);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>ReGLU backward: dispatches to engine.ReGLUBackward.</summary>
    internal static void ReGLUBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var dim = (int)savedState[0];
        if (TryGatedLinearUnitComposite(gradOutput, inputs, engine, grads, dim, (e, b) => e.ReLU(b))) return;
        var grad = engine.ReGLUBackward(gradOutput, inputs[0], dim);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>GumbelSoftmax backward (soft mode): differentiates through the soft sample.</summary>
    internal static void GumbelSoftmaxBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var temperature = (double)savedState[0];
        var axis = (int)savedState[1];
        var grad = engine.GumbelSoftmaxBackward(gradOutput, output, temperature, axis);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>
    /// GumbelSoftmax backward (hard / straight-through): forward returns the
    /// argmax one-hot but backward routes gradient as if it were the soft
    /// sample. Engine kernel uses the soft sample saved in savedState[2].
    /// </summary>
    internal static void GumbelSoftmaxStraightThroughBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var temperature = (double)savedState[0];
        var axis = (int)savedState[1];
        var softSample = (Tensor<T>)savedState[2];
        var grad = engine.GumbelSoftmaxBackward(gradOutput, softSample, temperature, axis);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>
    /// ScaledDotProductAttention backward: engine kernel takes the
    /// pre-softmax attentionWeights (saved from forward) plus the scale
    /// factor and returns gradQ/gradK/gradV via out-params.
    /// </summary>
    internal static void ScaledDotProductAttentionBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // inputs[0]=Q, inputs[1]=K, inputs[2]=V; mask + scale + attn weights in savedState.
        var attentionWeights = (Tensor<T>)savedState[0];
        var scale = (double)savedState[1];
        double softcap = savedState.Length > 2 ? (double)savedState[2] : 0.0;
        if (softcap > 0.0)
        {
            SoftcappedAttentionBackward(gradOutput, inputs, attentionWeights, scale, softcap, engine, grads);
            return;
        }
        if (attentionWeights.Length == checked(gradOutput.Length / Math.Max(1, inputs[2]._shape[inputs[2].Rank - 1]) * inputs[1]._shape[inputs[1].Rank - 2])
            && TrySecondOrderScaledDotProductAttention(gradOutput, inputs, engine, grads, attentionWeights, scale))
            return;
        engine.ScaledDotProductAttentionBackward(
            gradOutput, inputs[0], inputs[1], inputs[2], attentionWeights, scale,
            out var gradQ, out var gradK, out var gradV);
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradQ, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradK, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[2])) DifferentiableOps.AccumulateGrad(grads, inputs[2], gradV, engine);
    }

    /// <summary>
    /// ScaledDotProductAttention backward with an attention-logit soft-cap s = cap * tanh(raw / cap), raw = scale * Q K^T.
    /// The softmax gradient with respect to the capped scores, dS = P * (dP - rowsum(dP * P)), is carried through the
    /// cap's derivative 1 - tanh^2(raw / cap) before dQ = scale * dS_raw K and dK = scale * dS_raw^T Q. The fast engine
    /// backward has no soft-cap input and omitted that factor (its gradients were those of the uncapped scores).
    /// Masked positions have P = 0 and so receive no gradient. Built from engine primitives, so it runs on any engine.
    /// </summary>
    private static void SoftcappedAttentionBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> weights, double scale, double softcap, IEngine engine,
        Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        Tensor<T> query = inputs[0], key = inputs[1], value = inputs[2];
        bool needQuery = DifferentiableOps.IsGradientRequired(query), needKey = DifferentiableOps.IsGradientRequired(key);
        if (DifferentiableOps.IsGradientRequired(value))
        {
            var gradValue = engine.TensorMatMul(engine.TensorPermute(weights, new[] { 0, 1, 3, 2 }), gradOutput);
            DifferentiableOps.AccumulateGrad(grads, value, gradValue, engine);
        }
        // The score derivative serves only the query and key gradients.
        if (!needQuery && !needKey) return;
        var keyT = engine.TensorPermute(key, new[] { 0, 1, 3, 2 });
        var dP = engine.TensorMatMul(gradOutput, engine.TensorPermute(value, new[] { 0, 1, 3, 2 }));
        var rowDot = engine.ReduceSum(engine.TensorMultiply(dP, weights), new[] { 3 }, keepDims: true);
        var dCapped = engine.TensorMultiply(weights, engine.TensorSubtract(dP, engine.TensorBroadcastTo(rowDot, dP._shape)));
        var t = engine.Tanh(engine.TensorMultiplyScalar(engine.TensorMatMul(query, keyT), ops.FromDouble(scale / softcap)));
        var slope = engine.TensorSubtract(engine.TensorOnesLike(t), engine.TensorMultiply(t, t));
        var dRaw = engine.TensorMultiplyScalar(engine.TensorMultiply(dCapped, slope), ops.FromDouble(scale));
        if (needQuery) DifferentiableOps.AccumulateGrad(grads, query, engine.TensorMatMul(dRaw, key), engine);
        if (needKey)
            DifferentiableOps.AccumulateGrad(grads, key,
                engine.TensorMatMul(engine.TensorPermute(dRaw, new[] { 0, 1, 3, 2 }), query), engine);
    }

    /// <summary>Backward for the bounded local correlation volume.</summary>
    internal static void PartialCorrelationVolumeBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        const string op = nameof(PartialCorrelationVolumeBackward);
        RequireSavedState(op, savedState, 1);
        int radius = SavedInt(op, savedState, 0, "radius");
        var first = inputs[0];
        var second = inputs[1];
        int batch = first.Shape[0], channels = first.Shape[1];
        int height = first.Shape[2], width = first.Shape[3];
        int diameter = radius * 2 + 1;
        var numOps = MathHelper.GetNumericOperations<T>();
        T channelCount = numOps.FromDouble(channels);

        Tensor<T>? gradFirst = null;
        Tensor<T>? gradSecond = null;
        // Built from engine ops: under create-graph they record (the scope is skipped), so the gradient is itself
        // differentiable; otherwise recording is suppressed as before.
        using (CreatesGraph ? null : GradientTape<T>.NoGrad())
        {
            var paddedSecond = engine.Pad(
                second, radius, radius, radius, radius, numOps.Zero);
            int offset = 0;
            for (int offsetY = 0; offsetY < diameter; offsetY++)
            for (int offsetX = 0; offsetX < diameter; offsetX++, offset++)
            {
                var gradPlane = engine.TensorSlice(
                    gradOutput,
                    [0, offset, 0, 0],
                    [batch, 1, height, width]);
                var expandedGradient = engine.TensorBroadcastTo(
                    gradPlane, [batch, channels, height, width]);
                expandedGradient = engine.TensorDivideScalar(expandedGradient, channelCount);

                var shiftedSecond = engine.TensorSlice(
                    paddedSecond,
                    [0, 0, offsetY, offsetX],
                    [batch, channels, height, width]);
                var firstContribution = engine.TensorMultiply(expandedGradient, shiftedSecond);
                gradFirst = gradFirst is null
                    ? firstContribution
                    : engine.TensorAdd(gradFirst, firstContribution);

                var unshiftedContribution = engine.TensorMultiply(expandedGradient, first);
                int displacementY = offsetY - radius;
                int displacementX = offsetX - radius;
                int padTop = Math.Max(displacementY, 0);
                int padBottom = Math.Max(-displacementY, 0);
                int padLeft = Math.Max(displacementX, 0);
                int padRight = Math.Max(-displacementX, 0);
                var paddedContribution = engine.Pad(
                    unshiftedContribution,
                    padTop, padBottom, padLeft, padRight, numOps.Zero);
                var secondContribution = engine.TensorSlice(
                    paddedContribution,
                    [0, 0, Math.Max(-displacementY, 0), Math.Max(-displacementX, 0)],
                    [batch, channels, height, width]);
                gradSecond = gradSecond is null
                    ? secondContribution
                    : engine.TensorAdd(gradSecond, secondContribution);
            }
        }

        if (gradFirst is not null)
            DifferentiableOps.AccumulateGrad(grads, first, gradFirst, engine);
        if (gradSecond is not null)
            DifferentiableOps.AccumulateGrad(grads, second, gradSecond, engine);
    }

    /// <summary>Average forward-splat backward for source values and pixel flow.</summary>
    internal static void ForwardSplatBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        const string op = nameof(ForwardSplatBackward);
        RequireSavedState(op, savedState, 1);
        bool normalize = SavedBool(op, savedState, 0, "normalize");

        // Under create-graph: differentiate the splat built from recorded ops.
        if (CreatesGraph && ForwardSplatBackwardCreateGraph(gradOutput, inputs, engine, grads, normalize))
            return;

        Tensor<T> gradInput;
        Tensor<T> gradFlow;
        if (engine.TryGet<CpuEngine>(out var optimized))
        {
            // The normalization field depends only on flow and is identical for both adjoints.
            // Compute it once instead of launching the full splat-weight pass twice.
            Tensor<T>? normalizationWeights = normalize
                ? optimized.GetForwardSplatNormalizationWeights(inputs[1])
                : null;
            gradInput = optimized.ForwardSplatBackwardInputWithWeights(
                gradOutput, inputs[0], inputs[1], normalize, normalizationWeights);
            gradFlow = optimized.ForwardSplatBackwardFlowWithWeights(
                gradOutput, inputs[0], inputs[1], output, normalize, normalizationWeights);
        }
        else
        {
            gradInput = engine.ForwardSplatBackwardInput(
                gradOutput, inputs[0], inputs[1], normalize);
            gradFlow = engine.ForwardSplatBackwardFlow(
                gradOutput, inputs[0], inputs[1], output, normalize);
        }
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradFlow, engine);
    }

    // The create-graph path of ForwardSplatBackward, kept out of it so its first-order path allocates no closure.
    private static bool ForwardSplatBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            bool normalize)
        => TryCompositeBackward(gradOutput, inputs, engine, grads, e => ForwardSplatRecorded(e, inputs[0], inputs[1], normalize));

    /// <summary>
    /// DeformableConv2D backward (DCN v1 / mask=null): routes gradient to
    /// input, kernel, offset. Engine has separate Input/Kernel/Offset
    /// backward kernels — the wrapper calls each and accumulates. The
    /// modulation-mask (DCN v2) variant is not yet wired; tape recording
    /// only runs when mask is null in the forward call.
    /// </summary>
    internal static void DeformableConv2DBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // inputs[0]=input, inputs[1]=kernel, inputs[2]=offset.
        var stride = (int[])savedState[0];
        var padding = (int[])savedState[1];
        var dilation = (int[])savedState[2];
        // Under create-graph: differentiate the sampling as recorded ops (the backward kernels record nothing).
        var deformInputs = inputs;
        if (CreatesGraph && DeformableConv2DBackwardCreateGraph(gradOutput, inputs, engine, grads, deformInputs, savedState))
            return;

        var gradInput = engine.DeformableConv2DBackwardInput(
            gradOutput, inputs[0], inputs[1], inputs[2], null, inputs[0]._shape, stride, padding, dilation);
        var gradKernel = engine.DeformableConv2DBackwardKernel(
            gradOutput, inputs[0], inputs[2], null, inputs[1]._shape, stride, padding, dilation);
        var gradOffset = engine.DeformableConv2DBackwardOffset(
            gradOutput, inputs[0], inputs[1], inputs[2], null, stride, padding, dilation);
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradKernel, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[2])) DifferentiableOps.AccumulateGrad(grads, inputs[2], gradOffset, engine);
    }

    // The create-graph path of DeformableConv2DBackward, kept out of it so its first-order path allocates no closure.
    private static bool DeformableConv2DBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T>[] deformInputs,
            object[] savedState)
        => TryCompositeBackward(gradOutput, inputs, engine, grads, e => DeformableConvRecorded(e, deformInputs[0], deformInputs[1],
            deformInputs[2], null, (int[])savedState[0], (int[])savedState[1], (int[])savedState[2], 1, 1));

    /// <summary>
    /// DeformableConv2D backward WITH modulation mask (DCN v2): routes gradient to input, kernel, offset
    /// AND mask. inputs[0]=input, inputs[1]=kernel, inputs[2]=offset, inputs[3]=mask.
    /// savedState layout: [stride, padding, dilation].
    /// </summary>
    internal static void DeformableConv2DBackwardWithMask(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var stride = (int[])savedState[0];
        var padding = (int[])savedState[1];
        var dilation = (int[])savedState[2];
        var mask = inputs[3];
        // Under create-graph: differentiate the sampling as recorded ops (the backward kernels record nothing).
        var deformInputs = inputs;
        if (CreatesGraph && DeformableConv2DBackwardWithMaskCreateGraph(gradOutput, inputs, engine, grads, deformInputs, savedState))
            return;

        var gradInput = engine.DeformableConv2DBackwardInput(
            gradOutput, inputs[0], inputs[1], inputs[2], mask, inputs[0]._shape, stride, padding, dilation);
        var gradKernel = engine.DeformableConv2DBackwardKernel(
            gradOutput, inputs[0], inputs[2], mask, inputs[1]._shape, stride, padding, dilation);
        var gradOffset = engine.DeformableConv2DBackwardOffset(
            gradOutput, inputs[0], inputs[1], inputs[2], mask, stride, padding, dilation);
        var gradMask = engine.DeformableConv2DBackwardMask(
            gradOutput, inputs[0], inputs[1], inputs[2], mask, stride, padding, dilation);
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradKernel, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[2])) DifferentiableOps.AccumulateGrad(grads, inputs[2], gradOffset, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[3])) DifferentiableOps.AccumulateGrad(grads, inputs[3], gradMask, engine);
    }

    // The create-graph path of DeformableConv2DBackwardWithMask, kept out of it so its first-order path allocates no closure.
    private static bool DeformableConv2DBackwardWithMaskCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T>[] deformInputs,
            object[] savedState)
        => TryCompositeBackward(gradOutput, inputs, engine, grads, e => DeformableConvRecorded(e, deformInputs[0], deformInputs[1],
            deformInputs[2], deformInputs[3], (int[])savedState[0], (int[])savedState[1], (int[])savedState[2], 1, 1));

    /// <summary>
    /// Grouped/depthwise DeformableConv2D backward (DCNv3, DCN v1 / mask=null): routes gradient to
    /// input, kernel, offset via the engine's grouped backward kernels. savedState layout:
    /// [stride, padding, dilation, groups (boxed int), deformGroups (boxed int)].
    /// inputs[0]=input, inputs[1]=kernel, inputs[2]=offset. The modulation-mask (DCN v2) variant is not
    /// yet wired; tape recording only runs when mask is null in the forward call.
    /// </summary>
    internal static void DeformableConv2DGroupedBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var stride = (int[])savedState[0];
        var padding = (int[])savedState[1];
        var dilation = (int[])savedState[2];
        int groups = (int)savedState[3];
        int deformGroups = (int)savedState[4];
        // Under create-graph: differentiate the sampling as recorded ops (the backward kernels record nothing).
        var deformInputs = inputs;
        if (CreatesGraph && DeformableConv2DGroupedBackwardCreateGraph(gradOutput, inputs, engine, grads, deformInputs, savedState))
            return;

        var gradInput = engine.DeformableConv2DGroupedBackwardInput(
            gradOutput, inputs[0], inputs[1], inputs[2], null, inputs[0]._shape, stride, padding, dilation, groups, deformGroups);
        var gradKernel = engine.DeformableConv2DGroupedBackwardKernel(
            gradOutput, inputs[0], inputs[2], null, inputs[1]._shape, stride, padding, dilation, groups, deformGroups);
        var gradOffset = engine.DeformableConv2DGroupedBackwardOffset(
            gradOutput, inputs[0], inputs[1], inputs[2], null, stride, padding, dilation, groups, deformGroups);
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradKernel, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[2])) DifferentiableOps.AccumulateGrad(grads, inputs[2], gradOffset, engine);
    }

    // The create-graph path of DeformableConv2DGroupedBackward, kept out of it so its first-order path allocates no closure.
    private static bool DeformableConv2DGroupedBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T>[] deformInputs,
            object[] savedState)
        => TryCompositeBackward(gradOutput, inputs, engine, grads, e => DeformableConvRecorded(e, deformInputs[0], deformInputs[1],
            deformInputs[2], null, (int[])savedState[0], (int[])savedState[1], (int[])savedState[2], (int)savedState[3], (int)savedState[4]));

    /// <summary>
    /// Grouped DeformableConv2D backward WITH modulation mask (DCN v2 / v3): routes gradient to
    /// input, kernel, offset AND mask. inputs[0]=input, inputs[1]=kernel, inputs[2]=offset, inputs[3]=mask.
    /// savedState layout: [stride, padding, dilation, groups (boxed int), deformGroups (boxed int)].
    /// </summary>
    internal static void DeformableConv2DGroupedBackwardWithMask(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var stride = (int[])savedState[0];
        var padding = (int[])savedState[1];
        var dilation = (int[])savedState[2];
        int groups = (int)savedState[3];
        int deformGroups = (int)savedState[4];
        var mask = inputs[3];
        // Under create-graph: differentiate the sampling as recorded ops (the backward kernels record nothing).
        var deformInputs = inputs;
        if (CreatesGraph && DeformableConv2DGroupedBackwardWithMaskCreateGraph(gradOutput, inputs, engine, grads, deformInputs, savedState))
            return;

        var gradInput = engine.DeformableConv2DGroupedBackwardInput(
            gradOutput, inputs[0], inputs[1], inputs[2], mask, inputs[0]._shape, stride, padding, dilation, groups, deformGroups);
        var gradKernel = engine.DeformableConv2DGroupedBackwardKernel(
            gradOutput, inputs[0], inputs[2], mask, inputs[1]._shape, stride, padding, dilation, groups, deformGroups);
        var gradOffset = engine.DeformableConv2DGroupedBackwardOffset(
            gradOutput, inputs[0], inputs[1], inputs[2], mask, stride, padding, dilation, groups, deformGroups);
        var gradMask = engine.DeformableConv2DGroupedBackwardMask(
            gradOutput, inputs[0], inputs[1], inputs[2], mask, stride, padding, dilation, groups, deformGroups);
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradKernel, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[2])) DifferentiableOps.AccumulateGrad(grads, inputs[2], gradOffset, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[3])) DifferentiableOps.AccumulateGrad(grads, inputs[3], gradMask, engine);
    }

    // The create-graph path of DeformableConv2DGroupedBackwardWithMask, kept out of it so its first-order path allocates no closure.
    private static bool DeformableConv2DGroupedBackwardWithMaskCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T>[] deformInputs,
            object[] savedState)
        => TryCompositeBackward(gradOutput, inputs, engine, grads, e => DeformableConvRecorded(e, deformInputs[0], deformInputs[1],
            deformInputs[2], deformInputs[3], (int[])savedState[0], (int[])savedState[1], (int[])savedState[2], (int)savedState[3], (int)savedState[4]));

    /// <summary>
    /// GraphAttention backward: dL flows to nodeFeatures + the two attention
    /// weight vectors. Edge index tensors are non-trainable and live in
    /// savedState as portable int[] data + int[] shape pairs (so the tape
    /// round-trips through SavedStateSerializer — Tensor&lt;int&gt; would
    /// throw on checkpointing when the tape's T is float/double).
    /// savedState layout: [srcData, srcShape, tgtData, tgtShape, attnCoeffs, alpha].
    /// </summary>
    internal static void GraphAttentionBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var srcData = (int[])savedState[0];
        var srcShape = (int[])savedState[1];
        var tgtData = (int[])savedState[2];
        var tgtShape = (int[])savedState[3];
        var attentionCoeffs = (Tensor<T>)savedState[4];
        var leakyReluAlpha = (double)savedState[5];
        // Under create-graph: differentiate the attention as recorded ops (the backward kernel records nothing).
        var gatInputs = inputs;
        if (CreatesGraph && GraphAttentionBackwardCreateGraph(gradOutput, inputs, engine, grads, gatInputs, srcData, tgtData, leakyReluAlpha))
            return;
        var edgeSrc = new Tensor<int>(srcData, srcShape);
        var edgeTgt = new Tensor<int>(tgtData, tgtShape);
        // inputs[0]=nodeFeatures, inputs[1]=attnWeightSource, inputs[2]=attnWeightTarget
        engine.GraphAttentionBackward(
            gradOutput, inputs[0], edgeSrc, edgeTgt, inputs[1], inputs[2], attentionCoeffs, leakyReluAlpha,
            out var gradNode, out var gradAttnSrc, out var gradAttnTgt);
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradNode, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradAttnSrc, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[2])) DifferentiableOps.AccumulateGrad(grads, inputs[2], gradAttnTgt, engine);
    }

    // The create-graph path of GraphAttentionBackward, kept out of it so its first-order path allocates no closure.
    private static bool GraphAttentionBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T>[] gatInputs,
            int[] srcData,
            int[] tgtData,
            double leakyReluAlpha)
        => TryCompositeBackward(gradOutput, inputs, engine, grads,
            e => GraphAttentionRecorded(e, gatInputs[0], srcData, tgtData, gatInputs[1], gatInputs[2], leakyReluAlpha));

    /// <summary>GroupedQueryAttention backward.</summary>
    internal static void GroupedQueryAttentionBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var attentionWeights = (Tensor<T>)savedState[0];
        var numQueriesPerKV = (int)savedState[1];
        var scale = (double)savedState[2];
        // Under create-graph: differentiate the attention as recorded ops (the fused backward kernel records nothing).
        // The forward saves no causal flag; its masked positions are exactly the zero attention weights, which become
        // a constant additive mask.
        var gqaInputs = inputs;
        if (CreatesGraph
            && CreatesGraph && GroupedQueryAttentionBackwardCreateGraph(gradOutput, inputs, engine, grads, gqaInputs, scale, attentionWeights, numQueriesPerKV))
            return;
        engine.GroupedQueryAttentionBackward(
            gradOutput, inputs[0], inputs[1], inputs[2], attentionWeights, numQueriesPerKV, scale,
            out var gradQ, out var gradK, out var gradV);
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradQ, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradK, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[2])) DifferentiableOps.AccumulateGrad(grads, inputs[2], gradV, engine);
    }

    // The create-graph path of GroupedQueryAttentionBackward, kept out of it so its first-order path allocates no closure.
    private static bool GroupedQueryAttentionBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T>[] gqaInputs,
            double scale,
            Tensor<T> attentionWeights,
            int numQueriesPerKV)
        => TryCompositeBackward(gradOutput, inputs, engine, grads,
            e => AttentionRecorded(e, gqaInputs[0], gqaInputs[1], gqaInputs[2], scale, false,
                MaskFromZeroWeights(attentionWeights), numQueriesPerKV));

    /// <summary>
    /// FlashAttention backward: engine kernel uses softmaxStats (LSE per row)
    /// saved from forward to recompute attention probabilities incrementally.
    /// Output tensor is also passed through to the kernel. The optional
    /// attentionBias is encoded as a variable-length savedState (length 3
    /// when no bias, length 4 when present) — DBNull/null sentinels would
    /// throw on tape serialization, so a missing trailing entry is the
    /// portable encoding.
    /// </summary>
    internal static void FlashAttentionBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var softmaxStats = (Tensor<T>)savedState[0];
        var scale = (double)savedState[1];
        var isCausal = (bool)savedState[2];
        Tensor<T>? attentionBias = savedState.Length > 3 && savedState[3] is Tensor<T> b ? b : null;
        // Fused attention dropout: rate and seed trail the state (see CpuEngine.FlashAttentionSavedState).
        double dropoutRate = 0.0;
        ulong dropoutSeed = 0;
        if (savedState.Length >= 5 && savedState[savedState.Length - 2] is double rate
            && savedState[savedState.Length - 1] is long seed)
        {
            dropoutRate = rate;
            dropoutSeed = unchecked((ulong)seed);
        }
        // Under create-graph: differentiate the attention as recorded ops (the fused backward kernel records nothing).
        var flashInputs = inputs;
        if (CreatesGraph && FlashAttentionBackwardCreateGraph(gradOutput, inputs, engine, grads, flashInputs, scale, isCausal,
                attentionBias, new AttentionDropout(dropoutRate, dropoutSeed)))
            return;
        engine.FlashAttentionBackward(
            gradOutput, inputs[0], inputs[1], inputs[2], output, softmaxStats, scale, isCausal,
            out var gradQ, out var gradK, out var gradV, attentionBias, dropoutRate, dropoutSeed);
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradQ, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradK, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[2])) DifferentiableOps.AccumulateGrad(grads, inputs[2], gradV, engine);
    }

    // The create-graph path of FlashAttentionBackward, kept out of it so its first-order path allocates no closure.
    private static bool FlashAttentionBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T>[] flashInputs,
            double scale,
            bool isCausal,
            Tensor<T>? attentionBias,
            AttentionDropout dropout)
        => TryCompositeBackward(gradOutput, inputs, engine, grads,
            e => AttentionRecorded(e, flashInputs[0], flashInputs[1], flashInputs[2], scale, isCausal, attentionBias, 1, dropout));

    // ──────────────────────────────────────────────────────────────
    // Reduction operations
    // ──────────────────────────────────────────────────────────────

    /// <summary>d(sum(x, axes))/dx = broadcast grad back to input shape along reduced axes</summary>
    internal static void ReduceSumBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var axes = (int[])savedState[0];
        var keepDims = (bool)savedState[1];
        var inputShape = inputs[0]._shape;

        // On a GPU engine, a sum over a leading and/or trailing block of axes broadcasts its gradient on the device; the
        // generic expand-and-tile below took the host path. No axes (a traced full sum records none) means every axis,
        // as the tiling below treats it.
        var reducedAxes = axes.Length == 0 ? Enumerable.Range(0, inputShape.Length).ToArray() : axes;
        if (CreatesGraph)
        {
            // The broadcast of the upstream gradient is linear in it; its adjoint is this same sum. Recorded so a
            // full sum's gradient (a host fill of one scalar below) stays connected under create-graph.
            var gradOutputShape = gradOutput._shape;
            var connected = CreatesGraph ? ReduceSumBackwardCreateGraph(gradOutput, axes, keepDims, inputShape, engine, reducedAxes, gradOutputShape) : BroadcastReducedGradient(gradOutput, axes, keepDims, inputShape, engine);
            DifferentiableOps.AccumulateGrad(grads, inputs[0], connected, engine);
            return;
        }
        if (TryReducedGradientInto(gradOutput, inputs[0], reducedAxes, mean: false, engine, grads)) return;
        if (engine.TryGet<DirectGpuTensorEngine>(out var gpu) && gpu.TryBroadcastReducedGradient(gradOutput, inputShape, reducedAxes, 1f) is { } onDevice)
        {
            DifferentiableOps.AccumulateGrad(grads, inputs[0], onDevice, engine);
            return;
        }

        var grad = BroadcastReducedGradient(gradOutput, axes, keepDims, inputShape, engine);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of ReduceSumBackward, kept out of it so its first-order path allocates no closure.
    private static Tensor<T> ReduceSumBackwardCreateGraph(
            Tensor<T> gradOutput,
            int[] axes,
            bool keepDims,
            int[] inputShape,
            IEngine engine,
            int[] reducedAxes,
            int[] gradOutputShape)
        => LinearGrad("ReduceSumBackward", gradOutput,
            () => BroadcastReducedGradient(gradOutput, axes, keepDims, inputShape, engine),
            (e, w) => ToShape(e, e.ReduceSum(w, reducedAxes, keepDims: true), gradOutputShape));

    // A sum's upstream gradient broadcast back over the reduced axes.
    private static Tensor<T> BroadcastReducedGradient(Tensor<T> gradOutput, int[] axes, bool keepDims, int[] inputShape, IEngine engine)
    {
        // If keepDims was false, we need to reinsert singleton dimensions at the reduced axes
        // so we can broadcast back to the original shape
        var expandedGrad = gradOutput;
        if (!keepDims)
        {
            // Sort axes so we insert in order
            var sortedAxes = axes.OrderBy(a => a).ToArray();
            foreach (var axis in sortedAxes)
            {
                expandedGrad = engine.TensorExpandDims(expandedGrad, axis);
            }
        }

        // Now expandedGrad has the same rank as input with size-1 at reduced dims — tile to match
        return BroadcastGradToShape(expandedGrad, inputShape, engine);
    }

    /// <summary>
    /// A sum's or mean's gradient over one contiguous block of axes, written by the GPU broadcast straight into the
    /// input's gradient accumulator when this is its first contribution of a resident step. False when it was not.
    /// </summary>
    private static bool TryReducedGradientInto(Tensor<T> gradOutput, Tensor<T> input, int[] axes, bool mean,
        IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (!engine.TryGet<DirectGpuTensorEngine>(out var gpu) || DifferentiableOps.IsRecording<T>() || Compilation.GraphMode.IsActive
            || DifferentiableOps.PeekDirectDeviceGradTarget(grads, input, engine, out bool add) is not { } into || add)
            return false;
        float scale = 1f;
        if (mean)
        {
            long count = 1;
            foreach (int axis in axes) count *= input._shape[axis < 0 ? axis + input._shape.Length : axis];
            if (count <= 0) return false;
            scale = 1f / count;
        }
        if (!gpu.TryBroadcastReducedGradientInto(gradOutput, input._shape, axes, scale, into)) return false;
        DifferentiableOps.CommitDirectGradWrite(grads, input, into);
        return true;
    }
    /// <summary>d(mean(x))/dx = grad / N (broadcast and scale)</summary>
    internal static void ReduceMeanBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var axes = (int[])savedState[0];
        if (CreatesGraph)
        {
            // Linear in the upstream gradient; the adjoint of the scaled broadcast is this same mean.
            var inputShape = inputs[0]._shape;
            var meanAxes = axes.Length == 0 ? Enumerable.Range(0, inputShape.Length).ToArray() : axes;
            var gradOutputShape = gradOutput._shape;
            var connected = CreatesGraph ? ReduceMeanBackwardCreateGraph(gradOutput, engine, inputShape, axes, meanAxes, gradOutputShape) : engine.ReduceMeanBackward(gradOutput, inputShape, axes);
            DifferentiableOps.AccumulateGrad(grads, inputs[0], connected, engine);
            return;
        }
        if (TryReducedGradientInto(gradOutput, inputs[0], axes, mean: true, engine, grads)) return;
        var grad = engine.ReduceMeanBackward(gradOutput, inputs[0]._shape, axes);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of ReduceMeanBackward, kept out of it so its first-order path allocates no closure.
    private static Tensor<T> ReduceMeanBackwardCreateGraph(
            Tensor<T> gradOutput,
            IEngine engine,
            int[] inputShape,
            int[] axes,
            int[] meanAxes,
            int[] gradOutputShape)
        => LinearGrad("ReduceMeanBackward", gradOutput,
            () => engine.ReduceMeanBackward(gradOutput, inputShape, axes),
            (e, w) => ToShape(e, e.ReduceMean(w, meanAxes, keepDims: true), gradOutputShape));

    // ──────────────────────────────────────────────────────────────
    // Shape operations
    // ──────────────────────────────────────────────────────────────

    /// <summary>Slice backward: scatter grad into zeros at the sliced positions</summary>
    internal static void SliceBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var start = (int[])savedState[0];
        var inputShape = inputs[0]._shape;

        var sliceLength = (int[])gradOutput._shape.Clone();
        if (gradOutput.Length > 0 && gradOutput.Rank == inputShape.Length
            && CreatesGraph && SliceBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, start, sliceLength))
            return;

        // An empty slice selected no element, so the input's gradient from it is zero everywhere. Handled here so no
        // device or region path is handed a zero-element gradient.
        if (gradOutput.Length == 0)
        {
            DifferentiableOps.AccumulateGrad(grads, inputs[0], new Tensor<T>((int[])inputShape.Clone()), engine);
            return;
        }

        if (engine.TryGet<DirectGpuTensorEngine>(out var gpu) && gpu.TrySliceBackwardOnDevice(gradOutput, inputShape, start) is { } deviceGrad)
        {
            DifferentiableOps.AccumulateGrad(grads, inputs[0], deviceGrad, engine);
            return;
        }
        if (gradOutput.Rank == inputShape.Length
            && DifferentiableOps.TryAccumulateRegion(grads, inputs[0], gradOutput, start, gradOutput._shape, engine))
            return;

        // Issue #327: write directly into a fresh zero-init buffer
        // instead of going through engine.TensorSetSlice (which Rent's
        // a new result tensor and Array.Copy's the zeros input into it
        // before scattering — two passes over the same data).
        // `new T[]` is CLR-zero-init which is faster than
        // TensorPool.RentZeroed's per-element virtual-call zero loop
        // for any tensor over ~10 K elements.
        int total = 1;
        for (int i = 0; i < inputShape.Length; i++) total *= inputShape[i];
        var data = new T[total];
        var grad = new Tensor<T>(data, inputShape);
        var goutData = ReadOnlyKernelArray.Of(gradOutput.ReadFlattened());
        var goutShape = gradOutput._shape;
        int sourceTotal = gradOutput.Length;

        CpuParallelSettings.ParallelForOrSerial(
            0, sourceTotal, sourceTotal, flatIdx =>
            {
                // Map flat source index → flat dest index, applying the
                // per-axis start offset.
                int remaining = flatIdx;
                int destFlat = 0;
                int stride = 1;
                for (int d = inputShape.Length - 1; d >= 0; d--)
                {
                    int srcIdx = remaining % goutShape[d];
                    remaining /= goutShape[d];
                    destFlat += (start[d] + srcIdx) * stride;
                    stride *= inputShape[d];
                }
                data[destFlat] = goutData[flatIdx];
            });

        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of SliceBackward, kept out of it so its first-order path allocates no closure.
    private static bool SliceBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int[] start,
            int[] sliceLength)
        => TryLinearBackward("SliceBackward", SliceBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => e.TensorSlice(w, start, sliceLength));

    /// <summary>Gather backward: scatter grad to source positions</summary>
    internal static void GatherBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var indices = (Tensor<int>)savedState[0];
        var axis = (int)savedState[1];

        // Under create-graph: the scatter-add of the upstream gradient as a recorded sparse map (its own backward is the
        // gather), so the gradient stays differentiable. The sparse-embedding path below records no dense gradient.
        if (CreatesGraph)
        {
            DifferentiableOps.AccumulateGrad(grads, inputs[0], GatherGradRecorded(gradOutput, indices, axis, inputs[0]._shape), engine);
            return;
        }

        // An axis-0 gather with multi-dimensional indices: flatten the indices to [count] and the gradient to
        // [count, source.shape[1..]] before scattering. The forward's own output shape varies by path (the CPU fast
        // path flattens, the general path keeps indices.shape), so the trailing shape is taken from the SOURCE. The
        // device ScatterAdd only swaps axis 0 for the source extent, so an unflattened 2-D index set gave
        // [rows, indices.shape[1..], rest] (180 elements for a 60-element source) instead of the source's shape.
        if (axis == 0 && indices.Rank > 1)
        {
            int count = indices.Length;
            var flatShape = new[] { count }.Concat(inputs[0]._shape.Skip(1)).ToArray();
            gradOutput = engine.Reshape(gradOutput, flatShape);
            indices = indices.Reshape(new[] { count });
        }

        // Sparse-grad fast path mirroring TensorEmbeddingLookupBackward: when the input
        // is a 2-D table (rank-2 axis-0 gather is structurally identical to an embedding
        // lookup over [vocab, dim]), record the gradient as a SparseEmbeddingGradient
        // wrapper instead of scattering into the full [vocab, dim] dense buffer. This
        // covers every Gather-as-embedding pattern (token embeddings, type embeddings,
        // segment embeddings, codebook gathers, MoE routing tables) without the
        // forward op needing to opt-in.
        var inputShape = inputs[0]._shape;
        bool sparseEligible = axis == 0 && inputShape.Length == 2;
        if (sparseEligible)
        {
            int vocabSize = inputShape[0];
            int embeddingDim = inputShape[1];
            // gradOutput shape = indices.shape ⨯ [embeddingDim], same contract as
            // SparseEmbeddingGradient.Build expects.
            var sparseGrad = SparseEmbeddingGradient<T>.Build(gradOutput, indices, vocabSize, embeddingDim);
            DifferentiableOps.AccumulateSparseEmbeddingGrad(inputs[0], sparseGrad);

            if (DifferentiableOps.GetSparseEmbeddingGradsFor(inputs[0]) is null)
            {
                if (TryScatterRowsIntoGrad(gradOutput, indices, inputs[0], engine, grads)) return;
                var dense = engine.ScatterAdd(gradOutput, indices, axis, inputShape[axis]);
                DifferentiableOps.AccumulateGrad(grads, inputs[0], dense, engine);
            }
            return;
        }

        // Non-embedding-shaped Gather (rank > 2 or axis != 0): keep the dense path.
        // Generalizing SparseEmbeddingGradient to N-D / arbitrary-axis gathers is a
        // forward-ledger surface change for a future PR. For now, the perf win we
        // care about (embedding-table lookups) is covered.
        //
        // Uses ScatterAdd (output[indices[i]] += source[i]) and NOT ScatterAddBackward.
        // Despite the name, ScatterAddBackward is the backward of a SCATTER-ADD forward with
        // respect to that op's `src` input, which is a GATHER:
        // gradSource[s] = gradOutput[indices[s]], with `indices` indexed by SOURCE position.
        // Gather's backward is the opposite - it must ACCUMULATE gradOutput[i] into source slice
        // indices[i], because gather indices routinely REPEAT (duplicate tokens in an embedding
        // lookup; relative-position-bias tables where many (i, j) window positions share a
        // bucket), so a slice selected k times must receive k contributions. Borrowing the
        // gather-shaped helper here also read `indices` OUT OF RANGE whenever the source extent
        // exceeded the index count, because it wrapped via `indices[d % indices.Length]`: a 4-row
        // source gathered by 3 indices produced uniform garbage instead of per-occurrence sums,
        // and never-selected slices came back nonzero when they must be exactly 0.
        if (axis == 0 && TryScatterRowsIntoGrad(gradOutput, indices, inputs[0], engine, grads)) return;
        // A GPU engine index-adds on the device along any axis; the dense ScatterAdd below has a device path only for
        // axis 0, so a gather along a later axis (Autoformer's lag roll) downloaded the gradient every step.
        if (engine.TryGet<DirectGpuTensorEngine>(out var gpu)
            && GatherBackwardOnDevice(gpu, gradOutput, indices, axis, inputShape) is { } deviceGrad)
        {
            DifferentiableOps.AccumulateGrad(grads, inputs[0], deviceGrad, engine);
            return;
        }
        var grad = engine.ScatterAdd(gradOutput, indices, axis, inputShape[axis]);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // Gather backward as a device index-add into zeros of the source shape: the indices flattened to [count], the
    // gradient viewed as source[..axis] x [count] x source[axis+1..] (the same contiguous layout). Null when the
    // device route does not take it.
    private static Tensor<T>? GatherBackwardOnDevice(
        DirectGpuTensorEngine gpu, Tensor<T> gradOutput, Tensor<int> indices, int axis, int[] inputShape)
    {
        if (axis < 0 || axis >= inputShape.Length || !gradOutput.IsContiguous) return null;
        int count = indices.Length;
        var flatIndices = indices.Rank == 1 ? indices : indices.Reshape(new[] { count });
        var viewShape = (int[])inputShape.Clone();
        viewShape[axis] = count;
        long viewLength = 1;
        foreach (var d in viewShape) viewLength *= d;
        if (viewLength != gradOutput.Length) return null;
        var view = indices.Rank == 1 && gradOutput.Rank == inputShape.Length ? gradOutput : gradOutput.Reshape(viewShape);
        return gpu.TryIndexSelectBackwardOnDevice(inputShape, axis, flatIndices, view);
    }

    /// <summary>
    /// Axis-0 gather backward straight into the source's existing gradient accumulator: source row indices[r] +=
    /// gradOutput row r. A tied embedding table (also the transposed LM-head weight) already holds the head's
    /// gradient when the gather's backward runs, and the dense route built a fresh [vocab, dim] ScatterAdd result
    /// (100 MB for a 49K x 512 table, per PerfView allocation stacks the largest per-step allocation left in a CPU LM
    /// step) only to add it in. Rows are applied in index order, so duplicate indices accumulate exactly as
    /// ScatterAdd does; out-of-range indices are skipped as ScatterAdd skips them. False when there is no direct
    /// target (first contribution, GPU engine, create-graph) or the layout does not fit -- the caller takes the
    /// dense route.
    /// </summary>
    private static bool TryScatterRowsIntoGrad(
        Tensor<T> gradOutput, Tensor<int> indices, Tensor<T> source, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (source.Rank < 1 || indices.Rank != 1 || !indices.IsContiguous) return false;
        int rowsOut = source._shape[0];
        int inner = rowsOut == 0 ? 0 : source.Length / rowsOut;
        int count = indices.Length;
        if (inner == 0 || gradOutput.Length != (long)count * inner) return false;
        var target = DifferentiableOps.TryGetDirectGradTarget(grads, source, engine, out bool overwrite);
        if (target is null) return false;
        var dst = target.GetCpuBackingForContiguousWrite(out int dOff);
        var g = (gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous()).GetCpuBackingForStridedRead(out int gOff);
        var idx = indices.GetCpuBackingForStridedRead(out int iOff);
        if (dst is null || g is null || idx is null) return false;
        if (overwrite) new Span<T>(dst, dOff, target.Length).Clear();
        var numOps = MathHelper.GetNumericOperations<T>();
        for (int r = 0; r < count; r++)
        {
            int row = idx[iOff + r];
            if ((uint)row >= (uint)rowsOut) continue;
            var d = new Span<T>(dst, dOff + row * inner, inner);
            numOps.Add(d, new ReadOnlySpan<T>(g, gOff + r * inner, inner), d);
        }
        target.IncrementVersion();
        return true;
    }

    /// <summary>ScatterAdd backward: gather grad from destination positions</summary>
    internal static void ScatterAddBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var indices = (Tensor<int>)savedState[0];
        var axis = (int)savedState[1];

        // TWO different ops share this backward, and they have different arities:
        //   TensorScatterAdd(destination, indices, updates, axis) records BINARY  — inputs[0], inputs[1]
        //   ScatterAdd(source, indices, dim, outputSize)          records UNARY   — inputs[0] only
        // Reading inputs[1] unconditionally threw IndexOutOfRangeException on every ScatterAdd backward.
        //
        // The arities also imply different gradients. For the BINARY form the output has the destination's
        // shape, so d/d(destination) is a pass-through and d/d(updates) gathers. For the UNARY form the
        // output is a larger scattered buffer (e.g. [4,8] -> [6,8]), so d/d(source) must GATHER the rows
        // back from the scattered positions — passing gradOutput through would have been both the wrong
        // shape and the wrong value.
        // The UNARY form reads one index per source slice along the axis, index[d % index.Length] (an index shaped like
        // the source, as torch_scatter callers pass, is read by its leading entries). Gathering with the whole index
        // gave a gradient of the index's length instead of the source's along that axis.
        if (inputs.Length == 1)
        {
            int ax = axis < 0 ? axis + inputs[0].Rank : axis;
            int slices = inputs[0]._shape[ax];
            if (indices.Rank != 1 || indices.Length != slices)
            {
                var idx = indices.ReadFlattened().Span;
                var perSlice = new int[slices];
                for (int d = 0; d < slices; d++) perSlice[d] = idx[d % idx.Length];
                indices = new Tensor<int>(perSlice, new[] { slices });
            }
        }
        var gradGathered = engine.TensorGather(gradOutput, indices, axis);

        if (inputs.Length > 1)
        {
            if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradOutput, engine);
            if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradGathered, engine);
        }
        else
        {
            if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradGathered, engine);
        }
    }

    /// <summary>
    /// TensorScatter backward (torch.scatter): the destination's gradient is gradOutput with the overwritten positions
    /// zeroed, and the source's is gradOutput read back at those positions (take-along-dim). When an index repeats
    /// within a fibre the forward keeps only the last write, so only that source element receives the gradient; the
    /// earlier writes were overwritten and get zero.
    /// </summary>
    internal static void TensorScatterBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var indices = (Tensor<int>)savedState[0];
        var axis = (int)savedState[1];
        var gradDestination = engine.TensorScatter(gradOutput, indices, new Tensor<T>(indices._shape), axis);
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradDestination, engine);
        var gradSource = engine.TensorTakeAlongDim(gradOutput, indices, axis);
        // A GPU engine finds the overwritten writes on the device; the host scan is for host engines.
        var lastWrites = engine.TryGet<DirectGpuTensorEngine>(out var gpu)
            ? gpu.TryScatterLastWriteMask<T>(indices, axis, output._shape) ?? ScatterLastWriteMask(indices, axis)
            : ScatterLastWriteMask(indices, axis);
        if (lastWrites is not null)
            gradSource = engine.TensorWhere(lastWrites, gradSource, new Tensor<T>((int[])gradSource._shape.Clone()));
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradSource, engine);
    }

    /// <summary>
    /// For a scatter along <paramref name="axis"/>: 1 where an index entry is the last write to its position within its
    /// fibre and 0 where a later entry overwrites it; null when no fibre repeats an index (every write survives).
    /// </summary>
    private static Tensor<T>? ScatterLastWriteMask(Tensor<int> indices, int axis)
    {
        var shape = indices._shape;
        int count = shape[axis], outer = 1, inner = 1;
        for (int d = 0; d < axis; d++) outer *= shape[d];
        for (int d = axis + 1; d < shape.Length; d++) inner *= shape[d];
        var overwritten = FindOverwrittenWrites(indices.ReadFlattened().Span, indices.Length, outer, count, inner);
        if (overwritten is null) return null;
        var ops = MathHelper.GetNumericOperations<T>();
        var mask = new T[overwritten.Length];
        for (int p = 0; p < mask.Length; p++) mask[p] = overwritten[p] ? ops.Zero : ops.One;
        return new Tensor<T>(mask, (int[])shape.Clone());
    }

    private const int DenseScatterIndexFloor = 1024;
    private const int SparseScatterIndexToWriteRatio = 4;

    /// <summary>
    /// Marks each index entry that a later entry of its fibre overwrites (walking each fibre from its last write back);
    /// null when no fibre repeats an index.
    /// </summary>
    private static bool[]? FindOverwrittenWrites(ReadOnlySpan<int> index, int length, int outer, int count, int inner)
    {
        bool[]? overwritten = null;
        int highest = -1;
        foreach (int position in index) highest = Math.Max(highest, position);
        if (highest < 0) return null;

        // Keep duplicate-detection storage proportional to writes for sparse scatters (e.g. length=1, highest=10M),
        // while keeping the fast dense array for dense index ranges.
        if (highest > DenseScatterIndexFloor && (long)highest + 1 > (long)length * SparseScatterIndexToWriteRatio)
        {
            var seenSparse = new HashSet<int>();
            for (int fibre = 0; fibre < outer * inner; fibre++)
            {
                seenSparse.Clear();
                int o = fibre / inner, i = fibre % inner;
                for (int j = count - 1; j >= 0; j--)
                {
                    int flat = (o * count + j) * inner + i;
                    if (!seenSparse.Add(index[flat]))
                        (overwritten ??= new bool[length])[flat] = true;
                }
            }
            return overwritten;
        }

        // The fibre (from 1) that last wrote each position.
        var seen = new int[highest + 1];
        for (int fibre = 0; fibre < outer * inner; fibre++)
        {
            int o = fibre / inner, i = fibre % inner;
            for (int j = count - 1; j >= 0; j--)
            {
                int flat = (o * count + j) * inner + i;
                if (seen[index[flat]] == fibre + 1)
                    (overwritten ??= new bool[length])[flat] = true;
                seen[index[flat]] = fibre + 1;
            }
        }
        return overwritten;
    }

    /// <summary>
    /// TopK backward: each selected value's gradient flows back to its position along the axis, and the positions that
    /// were not selected get zero. The indices are distinct within a fibre, so a scatter into zeros is exact.
    /// </summary>
    internal static void TopKBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var indices = (Tensor<int>)savedState[0];
        var axis = (int)savedState[1];
        var gradInput = engine.TensorScatter(new Tensor<T>((int[])inputs[0]._shape.Clone()), indices, gradOutput, axis);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
    }

    /// <summary>ExpandDims backward: squeeze the added dimension</summary>
    internal static void ExpandDimsBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var axis = (int)savedState[0];
        var grad = engine.TensorSqueeze(gradOutput, axis);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>Squeeze backward: expand the squeezed dimension</summary>
    internal static void SqueezeBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var axis = (int)savedState[0];
        var grad = engine.TensorExpandDims(gradOutput, axis);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // ──────────────────────────────────────────────────────────────
    // Helper methods
    // ──────────────────────────────────────────────────────────────

    /// <summary>
    /// Reduces a gradient tensor to a target shape by summing along broadcast dimensions.
    /// </summary>
    private static Tensor<T> ReduceGradToShape(Tensor<T> grad, int[] targetShape, IEngine engine)
    {
        var gradShape = grad._shape;

        // If shapes already match, no reduction needed
        if (ShapesEqual(gradShape, targetShape))
            return grad;

        // Pad target shape with leading 1s to match rank
        var paddedTarget = PadShapeToRank(targetShape, gradShape.Length);

        // Find axes where target has size 1 but grad does not (broadcast dims). "Does not" rather
        // than "> 1": an axis stretched from 1 to 0 must be summed too — a sum over no positions,
        // i.e. zero — or the zero-length gradient is later reshaped to the operand's non-empty shape.
        var reduceAxes = new List<int>();
        for (int i = 0; i < gradShape.Length; i++)
        {
            if (paddedTarget[i] == 1 && gradShape[i] != 1)
                reduceAxes.Add(i);
        }

        // Also reduce leading dimensions that were added by broadcasting
        for (int i = 0; i < gradShape.Length - targetShape.Length; i++)
        {
            if (!reduceAxes.Contains(i))
                reduceAxes.Add(i);
        }

        if (reduceAxes.Count == 0)
            return grad;

        var reduced = engine.ReduceSum(grad, reduceAxes.ToArray(), keepDims: true);
        return engine.Reshape(reduced, targetShape);
    }

    /// <summary>
    /// Broadcasts a gradient tensor to a target shape.
    /// </summary>
    private static Tensor<T> BroadcastGradToShape(Tensor<T> grad, int[] targetShape, IEngine engine)
    {
        var gradShape = grad._shape;
        if (ShapesEqual(gradShape, targetShape))
            return grad;

        // If grad is scalar-like (length 1), tile it to target shape.
        // Issue #327: previously used RentZeroed (Array.Clear of 64 MB
        // for [32,64,8192] loss-shape) + TensorFill (another 64 MB
        // write) = 128 MB memory traffic for what should be a single
        // pass. RentUninitialized skips the zero — TensorFill
        // overwrites every element anyway, so the prior zero was pure
        // waste. Measured ReduceSumBackward 106 ms/call → expected
        // ~halved by skipping the redundant clear.
        if (grad.Length == 1)
        {
            // A device-resident scalar (the loss gradient of a GPU training step) is broadcast on the device. Reading it
            // with GetFlat downloaded it - a stream sync per step, and inside a CUDA-graph capture an illegal operation
            // (cuStreamSynchronize 900) that aborted the capture of every plan whose loss ends in a full ReduceSum/Mean -
            // and the host-filled result made the accumulation into the device gradient take the host path. A result
            // whose only copy is still pending on the device counts too.
            if (targetShape.Length > 0 && (grad.HasPendingGpuData || grad.TryGetGpuBuffer() is not null))
            {
                var ones = new int[targetShape.Length];
                for (int i = 0; i < ones.Length; i++) ones[i] = 1;
                return engine.TensorBroadcastTo(engine.Reshape(grad, ones), targetShape);
            }
            var result = TensorAllocator.RentUninitialized<T>(targetShape);
            engine.TensorFill(result, grad.GetFlat(0));
            return result;
        }

        // Reshape and tile as needed
        return engine.TensorTile(engine.Reshape(grad, PadShapeToRank(gradShape, targetShape.Length)),
            ComputeTileMultiples(PadShapeToRank(gradShape, targetShape.Length), targetShape));
    }

    private static bool ShapesEqual(int[] a, int[] b)
    {
        if (a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++)
            if (a[i] != b[i]) return false;
        return true;
    }

    private static int[] PadShapeToRank(int[] shape, int rank)
    {
        if (shape.Length >= rank) return shape;
        var padded = new int[rank];
        var offset = rank - shape.Length;
        for (int i = 0; i < offset; i++) padded[i] = 1;
        Array.Copy(shape, 0, padded, offset, shape.Length);
        return padded;
    }

    private static int[] ComputeTileMultiples(int[] currentShape, int[] targetShape)
    {
        var multiples = new int[targetShape.Length];
        for (int i = 0; i < targetShape.Length; i++)
            multiples[i] = currentShape[i] == 1 ? targetShape[i] : 1;
        return multiples;
    }

    // ──────────────────────────────────────────────────────────────
    // Issue #76: Missing backward functions
    // ──────────────────────────────────────────────────────────────

    /// <summary>d(softplus(x))/dx = sigmoid(beta*x)</summary>
    internal static void SoftplusBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        double beta = savedState.Length > 0 ? (double)savedState[0] : 1.0;
        if (BitConverter.DoubleToInt64Bits(beta) == BitConverter.DoubleToInt64Bits(1.0) && !DifferentiableOps._isBackwardCreateGraph)
        {
            // softplus'(x) = sigmoid(x): one fused kernel instead of a scale, a sigmoid and a multiply.
            DifferentiableOps.AccumulateGrad(grads, inputs[0], engine.SoftplusBackward(gradOutput, inputs[0]), engine);
            return;
        }
        // d(softplus(x))/dx = sigmoid(beta*x)
        var scaled = engine.TensorMultiplyScalar(inputs[0], numOps.FromDouble(beta));
        var sig = engine.TensorSigmoid(scaled);
        var grad = engine.TensorMultiply(gradOutput, sig);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>d(selu(x))/dx = lambda if x >= 0, lambda*alpha*exp(x) if x < 0</summary>
    internal static void SELUBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // Under create-graph: g ⊙ (x > 0 ? λ : λα·eˣ) with the branch mask constant and eˣ recorded.
        var grad = CreatesGraph
            ? engine.TensorMultiply(gradOutput, SeluDerivativeRecorded(engine, inputs[0]))
            : engine.SeluBackward(gradOutput, inputs[0]);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>d(hardsigmoid(x))/dx = 1/6 if -3 < x < 3, else 0</summary>
    internal static void HardSigmoidBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // A fixed (x-dependent) mask of the upstream gradient: self-adjoint, recorded under create-graph.
        var x = inputs[0];
        var grad = CreatesGraph ? HardSigmoidBackwardCreateGraph(gradOutput, engine, x) : engine.HardsigmoidBackward(gradOutput, x);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of HardSigmoidBackward, kept out of it so its first-order path allocates no closure.
    private static Tensor<T> HardSigmoidBackwardCreateGraph(Tensor<T> gradOutput, IEngine engine, Tensor<T> x)
        => DiagonalLinearGrad("HardsigmoidBackward", gradOutput, engine, (e, w) => e.HardsigmoidBackward(w, x));

    /// <summary>
    /// d(hardswish(x))/dx = 0 for x &lt; -3, x/3 + 1/2 for -3 ≤ x ≤ 3, 1 for x &gt; 3 (torch's hardswish_backward).
    /// </summary>
    internal static void HardSwishBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (!DifferentiableOps._isBackwardCreateGraph)
        {
            // One fused kernel (IEngine.HardswishBackward: (2x+3)/6 on [-3, 3], 0 below, 1 above) instead of the
            // element-wise ops and their temporaries. A create-graph backward keeps the recorded form below.
            DifferentiableOps.AccumulateGrad(grads, inputs[0], engine.HardswishBackward(gradOutput, inputs[0]), engine);
            return;
        }
        // The derivative used to be clamp((2x+3)/6, 0, 1), which is wrong on [-3, -1.5) (it gave 0 where the slope is
        // negative) and on (1.5, 3] (1 where it is up to 1.5). Recorded ops with constant region masks, so the
        // second derivative (1/3 inside the ramp) follows under create-graph.
        var grad = engine.TensorMultiply(gradOutput, HardSwishDerivativeRecorded(engine, inputs[0]));
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>d(relu6(x))/dx = 1 if 0 < x < 6, else 0</summary>
    internal static void ReLU6Backward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var x = inputs[0];
        var grad = CreatesGraph ? ReLU6BackwardCreateGraph(gradOutput, engine, x) : engine.Relu6Backward(gradOutput, x);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of ReLU6Backward, kept out of it so its first-order path allocates no closure.
    private static Tensor<T> ReLU6BackwardCreateGraph(Tensor<T> gradOutput, IEngine engine, Tensor<T> x)
        => DiagonalLinearGrad("Relu6Backward", gradOutput, engine, (e, w) => e.Relu6Backward(w, x));

    /// <summary>Concatenate backward: split gradient along concat axis</summary>
    internal static void ConcatenateBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int axis = (int)savedState[0];
        int offset = 0;
        var gradShape = gradOutput._shape;
        for (int i = 0; i < inputs.Length; i++)
        {
            int size = inputs[i].Shape[axis];
            // Build start/length arrays for TensorSlice
            var start = new int[gradShape.Length];
            var length = (int[])gradShape.Clone();
            start[axis] = offset;
            length[axis] = size;
            // In a resident step a first contribution is gathered straight into the input's gradient accumulator.
            if (engine.TryGet<DirectGpuTensorEngine>(out var gpu) && !DifferentiableOps.IsRecording<T>() && !Compilation.GraphMode.IsActive
                && DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[i], engine, out bool add) is { } into && !add
                && gpu.TryRectSliceInto(gradOutput, start, length, into))
            {
                DifferentiableOps.CommitDirectGradWrite(grads, inputs[i], into);
                offset += size;
                continue;
            }
            var sliced = engine.TensorSlice(gradOutput, start, length);
            DifferentiableOps.AccumulateGrad(grads, inputs[i], sliced, engine);
            offset += size;
        }
    }

    /// <summary>ConvTranspose2D backward</summary>
    /// <summary>
    /// The backward of <c>FusedConvTranspose2DBias</c> (ConvTransposeBiasFusionPattern): convTranspose2d(x, k) + b[c]. The
    /// bias gradient is the output gradient summed over batch and space; x and k take the transposed convolution's own
    /// backward with the same output gradient (the bias add passes it through).
    /// </summary>
    internal static void FusedConvTranspose2DBiasBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (DifferentiableOps.IsGradientRequired(inputs[2]))
            DifferentiableOps.AccumulateGrad(grads, inputs[2],
                engine.ReduceSum(gradOutput, new[] { 0, 2, 3 }, keepDims: false), engine);
        ConvTranspose2DBackward(gradOutput, new[] { inputs[0], inputs[1] }, output, savedState, engine, grads);
    }

    internal static void ConvTranspose2DBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int[] stride = (int[])savedState[0];
        int[] padding = (int[])savedState[1];
        // The forward's autocast precision (recorded by the GPU engine's eager path; a compiled step's backward runs in
        // the step's own scope).
        using var precision = DirectGpuTensorEngine.PushBackwardConvPrecision(savedState, engine);

        var outputPadding2D = TransposedConvOutputPadding(gradOutput._shape, inputs[0]._shape, inputs[1]._shape, stride, padding);
        if (CreatesGraph && ConvTranspose2DBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, stride, padding, outputPadding2D))
            return;

        var inputGrad = engine.ConvTranspose2DBackwardInput(gradOutput, inputs[1],
            inputs[0]._shape, stride, padding);
        var kernelGrad = engine.ConvTranspose2DBackwardKernel(gradOutput, inputs[0],
            inputs[1]._shape, stride, padding);

        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGrad, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], kernelGrad, engine);
    }

    // The create-graph path of ConvTranspose2DBackward, kept out of it so its first-order path allocates no closure.
    private static bool ConvTranspose2DBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int[] stride,
            int[] padding,
            int[] outputPadding2D)
        => TryMultilinearBackward("ConvTranspose2D", ConvTranspose2DBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, x) => e.ConvTranspose2D(x[0], x[1], stride, padding, outputPadding2D));

    /// <summary>Mean backward (global): gradient is 1/n for all elements</summary>
    internal static void MeanBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // Under create-graph: the fill of g/n is linear in g (read on the host below); its adjoint is the mean itself.
        var meanOutputShape = gradOutput._shape;
        var meanAxes = Enumerable.Range(0, inputs[0].Rank).ToArray();
        if (CreatesGraph && MeanBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, meanAxes, meanOutputShape))
            return;
        // On the GPU engine build gradOutput/n on the device: gradOutput[0] below is a blocking readback.
        if (engine.TryGet<DirectGpuTensorEngine>(out var gpu)
            && gpu.TryScaleByDeviceScalar<T>(null, inputs[0]._shape, gradOutput, 1f / inputs[0].Length) is { } deviceGrad)
        {
            DifferentiableOps.AccumulateGrad(grads, inputs[0], deviceGrad, engine);
            return;
        }

        if (LowPrecisionGradients.Applies<T>())
        {
            // Half/BFloat16: g/N in float32, rounded once (N is +Inf in Half above 65,504).
            DifferentiableOps.AccumulateGrad(grads, inputs[0],
                LowPrecisionGradients.Filled<T>(inputs[0]._shape, LowPrecisionGradients.Upstream(gradOutput) / inputs[0].Length), engine);
            return;
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        T scale = numOps.Divide(gradOutput[0], numOps.FromDouble(inputs[0].Length));
        // Use RentUninitialized to go through TensorArena (cache-hot reuse)
        // instead of TensorPool (separate pool that misses arena + clears).
        // Use _shape directly to avoid Shape.ToArray() allocation.
        var grad = TensorAllocator.RentUninitialized<T>(inputs[0]._shape);
        engine.TensorFill(grad, scale);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of MeanBackward, kept out of it so its first-order path allocates no closure.
    private static bool MeanBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int[] meanAxes,
            int[] meanOutputShape)
        => TryLinearBackward("MeanBackward", MeanBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => ToShape(e, e.ReduceMean(w, meanAxes, keepDims: false), meanOutputShape));

    // ──────────────────────────────────────────────────────────────
    // Batch 2: Bmm, Upsample, AdaptivePool, Tile, PReLU, Threshold
    // ──────────────────────────────────────────────────────────────

    /// <summary>Batched matmul backward: dA = grad @ B^T, dB = A^T @ grad</summary>
    internal static void BatchMatMulBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // For ND tensors, transpose the last 2 dimensions using TensorPermute
        int rank = inputs[1].Rank;
        if (rank >= 3)
        {
            // Fast path for float on CpuEngine: fused transposed batched GEMM without
            // allocating or copying transposed tensors via TensorPermute.
            if (typeof(T) == typeof(float) && !engine.SupportsGpu
                && GradientTape<T>.Current is null && !Compilation.GraphMode.IsActive
                && engine.TryGet<CpuEngine>(out var cpuEng))
            {
                var gradOutF = (Tensor<float>)(object)gradOutput;
                var aF = (Tensor<float>)(object)inputs[0];
                var bF = (Tensor<float>)(object)inputs[1];
                if (DifferentiableOps.IsGradientRequired(inputs[0]))
                    DifferentiableOps.AccumulateGrad(grads, inputs[0],
                        (Tensor<T>)(object)cpuEng.BatchMatMulFloatTransposed(gradOutF, bF, transA: false, transB: true), engine);
                if (DifferentiableOps.IsGradientRequired(inputs[1]))
                    DifferentiableOps.AccumulateGrad(grads, inputs[1],
                        (Tensor<T>)(object)cpuEng.BatchMatMulFloatTransposed(aF, gradOutF, transA: true, transB: false), engine);
                return;
            }

            // Build permutation that swaps last two dims
            var perm = new int[rank];
            for (int i = 0; i < rank - 2; i++) perm[i] = i;
            perm[rank - 2] = rank - 1;
            perm[rank - 1] = rank - 2;

            if (DifferentiableOps.IsGradientRequired(inputs[0]))
                DifferentiableOps.AccumulateGrad(grads, inputs[0],
                    engine.BatchMatMul(gradOutput, engine.TensorPermute(inputs[1], perm)), engine);
            if (DifferentiableOps.IsGradientRequired(inputs[1]))
                DifferentiableOps.AccumulateGrad(grads, inputs[1],
                    engine.BatchMatMul(engine.TensorPermute(inputs[0], perm), gradOutput), engine);
        }
        else
        {
            // 2D case
            if (DifferentiableOps.IsGradientRequired(inputs[0]))
                DifferentiableOps.AccumulateGrad(grads, inputs[0],
                    engine.TensorMatMul(gradOutput, TransposeLastTwoDims(inputs[1], engine)), engine);
            if (DifferentiableOps.IsGradientRequired(inputs[1]))
                DifferentiableOps.AccumulateGrad(grads, inputs[1],
                    engine.TensorMatMul(TransposeLastTwoDims(inputs[0], engine), gradOutput), engine);
        }
    }

    /// <summary>Upsample (nearest) backward: sum gradients from upsampled positions</summary>
    internal static void UpsampleBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int scaleH = (int)savedState[0];
        int scaleW = (int)savedState[1];
        if (CreatesGraph && UpsampleBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, scaleH, scaleW))
            return;
        var inputGrad = engine.UpsampleBackward(gradOutput, inputs[0]._shape, scaleH, scaleW);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGrad, engine);
    }

    // The create-graph path of UpsampleBackward, kept out of it so its first-order path allocates no closure.
    private static bool UpsampleBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int scaleH,
            int scaleW)
        => TryLinearBackward("UpsampleBackward", UpsampleBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, v) => e.Upsample(v, scaleH, scaleW));

    /// <summary>AdaptiveAvgPool2D backward: distribute gradient evenly over adaptive windows</summary>
    internal static void AdaptiveAvgPool2DBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var inShape = inputs[0]._shape;
        int batch = inShape[0], channels = inShape[1], inH = inShape[2], inW = inShape[3];
        int outH = (int)savedState[0], outW = (int)savedState[1];

        if (CreatesGraph && AdaptiveAvgPool2DBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, outH, outW))
            return;

        if (engine.TryGet<DirectGpuTensorEngine>(out var gpu)
            && gpu.TryAdaptiveAvgPool2DBackwardOnDevice(gradOutput, inShape, outH, outW) is { } deviceGrad)
        {
            DifferentiableOps.AccumulateGrad(grads, inputs[0], deviceGrad, engine);
            return;
        }

        if (LowPrecisionGradients.Applies<T>())
        {
            // Half/BFloat16: the float32 kernel on the widened gradient, rounded once (1/count is subnormal in Half).
            DifferentiableOps.AccumulateGrad(grads, inputs[0],
                LowPrecisionGradients.AdaptiveAvgPool2DBackward(gradOutput, inShape, outH, outW), engine);
            return;
        }

        if (typeof(T) == typeof(float))
        {
            // Native float, parallel over (batch, channel) planes; window bounds computed once. The generic
            // loop below dispatched every element through INumericOperations and ran on one thread.
            // Step-arena tensor (recycled across steps, like AutoTensorCache's backward outputs); TensorPool.Rent
            // would allocate every call because nothing returns these. Each plane clears its own slice below.
            var gradF = TensorAllocator.RentUninitialized<T>(inShape);
            var upstream = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
            var srcAll = upstream.GetCpuBackingForStridedRead(out int srcOff) as float[];
            var dstAll = gradF.GetCpuBackingForContiguousWrite(out int dstOff) as float[];
            if (srcAll is not null && dstAll is not null)
            {
                // Every plane is cleared and written by the kernel, so the uninitialized rental is fully defined.
                CpuEngine.AdaptiveAvgPool2DBackwardFloat(srcAll, srcOff, dstAll, dstOff, batch * channels,
                    inH, inW, outH, outW, accumulate: false);
                DifferentiableOps.AccumulateGrad(grads, inputs[0], gradF, engine);
                return;
            }
        }

        var inputGrad = TensorPool<T>.RentZeroed(inShape);
        for (int b = 0; b < batch; b++)
        for (int c = 0; c < channels; c++)
        for (int oh = 0; oh < outH; oh++)
        {
            int hStart = (int)Math.Floor((double)oh * inH / outH);
            int hEnd = (int)Math.Ceiling((double)(oh + 1) * inH / outH);
            for (int ow = 0; ow < outW; ow++)
            {
                int wStart = (int)Math.Floor((double)ow * inW / outW);
                int wEnd = (int)Math.Ceiling((double)(ow + 1) * inW / outW);
                int count = (hEnd - hStart) * (wEnd - wStart);
                T g = numOps.Divide(gradOutput[((b * channels + c) * outH + oh) * outW + ow],
                    numOps.FromDouble(count));
                for (int ih = hStart; ih < hEnd; ih++)
                for (int iw = wStart; iw < wEnd; iw++)
                {
                    int idx = ((b * channels + c) * inH + ih) * inW + iw;
                    inputGrad[idx] = numOps.Add(inputGrad[idx], g);
                }
            }
        }
        DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGrad, engine);
    }

    // The create-graph path of AdaptiveAvgPool2DBackward, kept out of it so its first-order path allocates no closure.
    private static bool AdaptiveAvgPool2DBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int outH,
            int outW)
        => TryLinearBackward("AdaptiveAvgPool2DBackward", AdaptiveAvgPool2DBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, v) => e.AdaptiveAvgPool2D(v, outH, outW));

    private static void TileBackwardSlabParallel(
        ReadOnlyMemory<T> srcMem, Memory<T> dstMem,
        int outerCount, int width, int targetWidth, int repeats, int totalOut,
        INumericOperations<T> numOps)
    {
        CpuParallelSettings.ParallelForOrSerial(0, outerCount, totalOut, b =>
        {
            var sum = dstMem.Span.Slice(b * width, width);
            int readBase = b * targetWidth;
            for (int repeat = 0; repeat < repeats; repeat++, readBase += width)
                numOps.Add(sum, srcMem.Span.Slice(readBase, width), sum);
        });
    }

    [ScalarKernel("TileBackward inner broadcast parallel helper uses SIMD Sum per row and scalar Add across outer repeats")]
    private static void TileBackwardInnerBroadcastParallel(
        ReadOnlyMemory<T> srcMem, Memory<T> dstMem,
        int[] inShape, int[] outShape, int rank, int lastAxis,
        int innerLen, int inLen, int outerRepeats, int totalOut,
        INumericOperations<T> numOps)
    {
        var mults = new int[rank];
        for (int d = 0; d < rank; d++) mults[d] = outShape[d] / inShape[d];

        CpuParallelSettings.ParallelForOrSerial(0, inLen, totalOut, inIdx =>
        {
            int rem = inIdx;
            int baseOutRow = 0;
            int outRowStride = 1;
            for (int d = lastAxis - 1; d >= 0; d--)
            {
                int c = rem % inShape[d];
                rem /= inShape[d];
                baseOutRow += c * outRowStride;
                outRowStride *= outShape[d];
            }

            T acc = numOps.Zero;
            var srcSpan = srcMem.Span;
            for (int r = 0; r < outerRepeats; r++)
            {
                int rRem = r;
                int outRow = baseOutRow;
                int rStride = 1;
                for (int d = lastAxis - 1; d >= 0; d--)
                {
                    int m = mults[d];
                    if (m > 1)
                    {
                        int mc = rRem % m;
                        rRem /= m;
                        outRow += mc * inShape[d] * rStride;
                    }
                    rStride *= outShape[d];
                }
                acc = numOps.Add(acc, numOps.Sum(srcSpan.Slice(outRow * innerLen, innerLen)));
            }
            dstMem.Span[inIdx] = acc;
        });
    }

    /// <summary>Tile backward: sum gradient from all repeated positions back to source</summary>
    [ScalarKernel("TileBackward uses SIMD Add/Sum on contiguous CPU paths; scalar fallback handles non-contiguous/generic cases")]
    internal static void TileBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var inShape = inputs[0]._shape;
        var outShape = gradOutput._shape;
        int totalOut = gradOutput.Length;

        if (outShape.Length == inShape.Length)
        {
            var multiples = new int[inShape.Length];
            for (int d = 0; d < multiples.Length; d++) multiples[d] = inShape[d] == 0 ? 1 : outShape[d] / inShape[d];
            if (CreatesGraph && TileBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, multiples))
                return;
        }

        // A GPU engine sums the tiles on the device: each output axis of extent m*n is the input axis repeated m
        // times, so viewing it as [m, n] and summing the m axes is the gradient. The host loop below read every
        // element through the indexer, a download per step inside a compiled GPU plan.
        if (outShape.Length == inShape.Length && engine.TryGet<DirectGpuTensorEngine>(out _)
            && TileBackwardByReduce(gradOutput, inShape, outShape, engine) is { } reduced)
        {
            DifferentiableOps.AccumulateGrad(grads, inputs[0], reduced, engine);
            return;
        }

        var inputGrad = TensorPool<T>.RentZeroed(inShape);
        if (engine.Unwrap().GetType() == typeof(CpuEngine) && gradOutput.IsContiguous && !gradOutput.IsSparse)
        {
            if (CpuEngine.TryGetTileSlab(inShape, outShape, out int width, out int repeats))
            {
                int outerCount = inputGrad.Length / width;
                int targetWidth = width * repeats;
                var srcMem = gradOutput.ReadOnlyDataUnmarked;
                var dstMem = inputGrad.DataUnmarked;

                const int tileBackwardParallelThreshold = 65536;
                if (outerCount > 1 && totalOut >= tileBackwardParallelThreshold)
                {
                    TileBackwardSlabParallel(srcMem, dstMem, outerCount, width, targetWidth, repeats, totalOut, numOps);
                }
                else
                {
                    using (var src = gradOutput.Lease())
                    using (var dst = inputGrad.LeaseWritable())
                    {
                        int read = 0;
                        for (int offset = 0; offset < inputGrad.Length; offset += width)
                        {
                            var sum = dst.Span.Slice(offset, width);
                            for (int repeat = 0; repeat < repeats; repeat++, read += width)
                                numOps.Add(sum, src.Span.Slice(read, width), sum);
                        }
                    }
                }
                inputGrad.IncrementVersion();
                DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGrad, engine);
                return;
            }

            // General multi-axis tile/broadcast backward on CPU:
            // Avoid per-element tensor indexer & modulo/division.
            if (outShape.Length == inShape.Length && inShape.Length > 0 && totalOut > 0 && inputGrad.Length > 0)
            {
                bool validMultiples = true;
                for (int d = 0; d < inShape.Length; d++)
                {
                    if (inShape[d] <= 0 || outShape[d] % inShape[d] != 0)
                    {
                        validMultiples = false;
                        break;
                    }
                }

                if (validMultiples)
                {
                    int rank = inShape.Length;
                    int lastAxis = rank - 1;
                    var srcMem = gradOutput.ReadOnlyDataUnmarked;
                    var dstMem = inputGrad.DataUnmarked;

                    if (inShape[lastAxis] == 1 && outShape[lastAxis] > 1)
                    {
                        // Innermost axis was broadcast 1 -> innerLen:
                        // Each innermost run of length innerLen reduces via SIMD Sum into a single inputGrad element.
                        int innerLen = outShape[lastAxis];
                        int totalRows = totalOut / innerLen;
                        int inLen = inputGrad.Length;
                        var inStrides = new int[rank];
                        inStrides[lastAxis] = 1;
                        for (int d = lastAxis - 1; d >= 0; d--)
                            inStrides[d] = inStrides[d + 1] * inShape[d + 1];

                        // Fast path: when inputGrad is small relative to totalOut (e.g. [1, 128, 1] -> [32, 128, 256]),
                        // parallelize over input elements or accumulate in parallel chunks.
                        const int tileInnerParallelMinInLen = 16;
                        const int tileInnerParallelThreshold = 65536;
                        if (inLen >= tileInnerParallelMinInLen && totalOut >= tileInnerParallelThreshold)
                        {
                            TileBackwardInnerBroadcastParallel(srcMem, dstMem, inShape, outShape, rank, lastAxis, innerLen, inLen, totalRows / inLen, totalOut, numOps);
                        }
                        else
                        {
                            var srcSpan = srcMem.Span;
                            var dstSpan = dstMem.Span;
                            for (int row = 0; row < totalRows; row++)
                            {
                                int rem = row;
                                int srcIdx = 0;
                                for (int d = lastAxis - 1; d >= 0; d--)
                                {
                                    int coord = rem % outShape[d];
                                    rem /= outShape[d];
                                    srcIdx += (coord % inShape[d]) * inStrides[d];
                                }
                                dstSpan[srcIdx] = numOps.Add(dstSpan[srcIdx], numOps.Sum(srcSpan.Slice(row * innerLen, innerLen)));
                            }
                        }

                        inputGrad.IncrementVersion();
                        DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGrad, engine);
                        return;
                    }
                    else
                    {
                        // Innermost axis has inShape[lastAxis] >= 1: sum contiguous chunks of length innerInLen via SIMD Add.
                        int innerInLen = inShape[lastAxis];
                        int innerOutLen = outShape[lastAxis];
                        int innerRepeats = innerOutLen / innerInLen;
                        int totalRows = totalOut / innerOutLen;
                        var inStrides = new int[rank];
                        inStrides[lastAxis] = 1;
                        for (int d = lastAxis - 1; d >= 0; d--)
                            inStrides[d] = inStrides[d + 1] * inShape[d + 1];

                        var srcSpan = srcMem.Span;
                        var dstSpan = dstMem.Span;
                        for (int row = 0; row < totalRows; row++)
                        {
                            int rem = row;
                            int dstBase = 0;
                            for (int d = lastAxis - 1; d >= 0; d--)
                            {
                                int coord = rem % outShape[d];
                                rem /= outShape[d];
                                dstBase += (coord % inShape[d]) * inStrides[d];
                            }
                            var dstSlice = dstSpan.Slice(dstBase, innerInLen);
                            int srcRowBase = row * innerOutLen;
                            for (int r = 0; r < innerRepeats; r++)
                                numOps.Add(dstSlice, srcSpan.Slice(srcRowBase + r * innerInLen, innerInLen), dstSlice);
                        }
                        inputGrad.IncrementVersion();
                        DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGrad, engine);
                        return;
                    }
                }
            }
        }

        for (int flat = 0; flat < totalOut; flat++)
        {
            int remaining = flat;
            int srcIdx = 0;
            int srcStride = 1;
            for (int d = inShape.Length - 1; d >= 0; d--)
            {
                int coord = remaining % outShape[d];
                remaining /= outShape[d];
                srcIdx += (coord % inShape[d]) * srcStride;
                srcStride *= inShape[d];
            }
            if (srcIdx < 0 || srcIdx >= inputs[0].Length)
                throw new InvalidOperationException($"TileBackward: computed source index {srcIdx} is out of range [0, {inputs[0].Length}). This indicates a shape or stride computation bug.");
            inputGrad[srcIdx] = numOps.Add(inputGrad[srcIdx], gradOutput[flat]);
        }
        DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGrad, engine);
    }

    // Tile backward as engine ops: gradOutput viewed as [m0, n0, m1, n1, ...] (n the input extents, m the multiples),
    // summed over the m axes. Null for a shape the view cannot express (an input extent of 0, or not a multiple).
    private static Tensor<T>? TileBackwardByReduce(Tensor<T> gradOutput, int[] inShape, int[] outShape, IEngine engine)
    {
        int rank = inShape.Length;
        var view = new int[2 * rank];
        var repeatAxes = new List<int>(rank);
        for (int d = 0; d < rank; d++)
        {
            if (inShape[d] <= 0 || outShape[d] % inShape[d] != 0) return null;
            int m = outShape[d] / inShape[d];
            view[2 * d] = m;
            view[2 * d + 1] = inShape[d];
            if (m != 1) repeatAxes.Add(2 * d);
        }
        if (repeatAxes.Count == 0) return engine.Reshape(gradOutput, (int[])inShape.Clone());
        if (!gradOutput.IsContiguous) return null;
        var summed = engine.ReduceSum(engine.Reshape(gradOutput, view), repeatAxes.ToArray(), keepDims: false);
        return engine.Reshape(summed, (int[])inShape.Clone());
    }

    // The create-graph path of TileBackward, kept out of it so its first-order path allocates no closure.
    private static bool TileBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int[] multiples)
        => TryLinearBackward("TileBackward", TileBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => e.TensorTile(w, multiples));

    /// <summary>PReLU backward: dx = grad if x >= 0, alpha*grad if x < 0; dalpha = x*grad where x < 0</summary>
    internal static void PReLUBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // Under create-graph: differentiate x·[x ≥ 0] + α̃·x·[x < 0] as recorded ops (α̃ the slope routed to each
        // element's channel, a recorded gather), so both gradients stay connected to g, x and α.
        var x = inputs[0];
        var slope = inputs[1];
        if (CreatesGraph && PReLUBackwardCreateGraph(gradOutput, inputs, engine, grads, x, slope))
            return;
        var (inputGrad, alphaGrad) = engine.PReLUBackward(gradOutput, inputs[0], inputs[1]);
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGrad, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], alphaGrad, engine);
    }

    // The create-graph path of PReLUBackward, kept out of it so its first-order path allocates no closure.
    private static bool PReLUBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T> x,
            Tensor<T> slope)
        => TryCompositeBackward(gradOutput, inputs, engine, grads, e => PReluRecorded(e, x, slope));

    /// <summary>Threshold backward: gradient passes through where x > threshold</summary>
    internal static void ThresholdBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        double threshold = (double)savedState[0];
        var x = inputs[0];
        var grad = CreatesGraph ? ThresholdBackwardCreateGraph(gradOutput, engine, x, threshold) : engine.ThresholdBackward(gradOutput, x, threshold);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of ThresholdBackward, kept out of it so its first-order path allocates no closure.
    private static Tensor<T> ThresholdBackwardCreateGraph(
            Tensor<T> gradOutput,
            IEngine engine,
            Tensor<T> x,
            double threshold)
        => DiagonalLinearGrad("ThresholdBackward", gradOutput, engine, (e, w) => e.ThresholdBackward(w, x, threshold));

    /// <summary>Soft-shrink backward: the gradient passes through where |x| > lambda and is 0 elsewhere.</summary>
    internal static void SoftShrinkBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        T lambda = numOps.FromDouble((double)savedState[0]);
        var x = inputs[0];
        // 1 where |x| > lambda, else 0: the derivative of x - clamp(x, -lambda, lambda), which is a constant mask.
        var pass = engine.TensorGreaterThan(engine.TensorAbs(x), lambda);
        var grad = CreatesGraph
            ? SoftShrinkBackwardCreateGraph(gradOutput, engine, pass)
            : engine.TensorMultiply(gradOutput, pass);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of SoftShrinkBackward, kept out of it so its first-order path allocates no closure.
    private static Tensor<T> SoftShrinkBackwardCreateGraph(Tensor<T> gradOutput, IEngine engine, Tensor<T> pass)
        => DiagonalLinearGrad("SoftShrinkBackward", gradOutput, engine, (e, w) => e.TensorMultiply(w, pass));

    /// <summary>Flatten backward: reshape gradient back to input shape</summary>
    internal static void FlattenBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var gradOutputShape = gradOutput._shape;
        if (CreatesGraph && FlattenBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, gradOutputShape))
            return;
        var grad = engine.Reshape(gradOutput, inputs[0]._shape);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of FlattenBackward, kept out of it so its first-order path allocates no closure.
    private static bool FlattenBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int[] gradOutputShape)
        => TryLinearBackward("FlattenBackward", FlattenBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => e.Reshape(w, gradOutputShape));

    /// <summary>Narrow/slice backward: put gradient back at sliced position, zero elsewhere</summary>
    internal static void NarrowBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int dim = (int)savedState[0];
        int start = (int)savedState[1];
        int length = (int)savedState[2];
        var inShape = inputs[0]._shape;

        if (CreatesGraph && NarrowBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, dim, start, length))
            return;

        // On the GPU engine keep the gradient on the device: the host slab copy below reads gradOutput through a
        // span (a download of a resident gradient) and returns a host tensor, per narrow, per backward.
        if (engine.TryGet<DirectGpuTensorEngine>(out var gpu)
            && gpu.TryNarrowBackwardOnDevice(gradOutput, inShape, dim, start, length) is { } deviceGrad)
        {
            DifferentiableOps.AccumulateGrad(grads, inputs[0], deviceGrad, engine);
            return;
        }

        var inputGrad = TensorPool<T>.RentZeroed(inShape);

        int outerSize = 1, innerSize = 1;
        int dimSize = inShape[dim];
        for (int i = 0; i < dim; i++) outerSize *= inShape[i];
        for (int i = dim + 1; i < inShape.Length; i++) innerSize *= inShape[i];

        // A narrow slice is contiguous within each outer-axis slab. Copy one complete slab instead
        // of indexing every scalar through three managed loops. SegMamba creates thousands of these
        // nodes; the scalar version dominated its backward pass despite moving contiguous data.
        int copyLength = checked(length * innerSize);
        var source = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
        using var sourceSpanLease = source.Lease();
        ReadOnlySpan<T> sourceSpan = sourceSpanLease.Span;
        using var destinationSpanLease = inputGrad.LeaseWritable();
        Span<T> destinationSpan = destinationSpanLease.Span;
        for (int outer = 0; outer < outerSize; outer++)
        {
            int destinationOffset = checked((outer * dimSize + start) * innerSize);
            int sourceOffset = checked(outer * copyLength);
            sourceSpan.Slice(sourceOffset, copyLength)
                .CopyTo(destinationSpan.Slice(destinationOffset, copyLength));
        }
        DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGrad, engine);
    }

    /// <summary>
    /// The Half/BFloat16 gradient of a mean-reduced pairwise loss, <c>term(a[i], b[i]) * g / n</c>, evaluated in float32
    /// and rounded once (2/n is subnormal in Half, and a Half product chain overflows). Under a createGraph backward it
    /// is also recorded as an op of a, b and the upstream gradient g, whose backward is that map's exact float32
    /// derivative: <c>u * g / n * dTermDa</c> for a, <c>u * g / n * dTermDb</c> for b and <c>sum(u * term) / n</c> for g.
    /// The float32 helper alone returned an unrecorded tensor, so a second derivative through it was zero.
    /// </summary>
    private static Tensor<T> LowPrecisionLossGradient(Tensor<T> a, Tensor<T> b, Tensor<T> gradOutput,
        Func<double, double, double> term, Func<double, double, double> dTermDa, Func<double, double, double> dTermDb)
    {
        int n = a.Length;
        var gradient = LowPrecisionGradients.Pairwise(a, b, LowPrecisionGradients.Upstream(gradOutput) / n, term);
        if (!DifferentiableOps._isBackwardCreateGraph) return gradient;
        BackwardFunction<T> secondOrder = (upstream, ins, _, _, eng, secondGrads) =>
        {
            var u = LowPrecisionGradients.Widen(upstream);
            var x = LowPrecisionGradients.Widen(ins[0]);
            var y = LowPrecisionGradients.Widen(ins[1]);
            double scale = LowPrecisionGradients.Upstream(ins[2]) / n;
            if (DifferentiableOps.IsGradientRequired(ins[0]))
            {
                var da = new float[x.Length];
                for (int i = 0; i < da.Length; i++) da[i] = (float)(u[i] * scale * dTermDa(x[i], y[i]));
                DifferentiableOps.AccumulateGrad(secondGrads, ins[0], LowPrecisionGradients.Narrow<T>(da, ins[0]._shape), eng);
            }
            if (DifferentiableOps.IsGradientRequired(ins[1]))
            {
                var db = new float[x.Length];
                for (int i = 0; i < db.Length; i++) db[i] = (float)(u[i] * scale * dTermDb(x[i], y[i]));
                DifferentiableOps.AccumulateGrad(secondGrads, ins[1], LowPrecisionGradients.Narrow<T>(db, ins[1]._shape), eng);
            }
            if (DifferentiableOps.IsGradientRequired(ins[2]))
            {
                double sum = 0;
                for (int i = 0; i < x.Length; i++) sum += u[i] * term(x[i], y[i]);
                DifferentiableOps.AccumulateGrad(secondGrads, ins[2], LowPrecisionGradients.Filled<T>(ins[2]._shape, sum / n), eng);
            }
        };
        DifferentiableOps.RecordIfActive("LowPrecisionLossGradient", gradient, new[] { a, b, gradOutput }, secondOrder);
        return gradient;
    }

    // The create-graph path of NarrowBackward, kept out of it so its first-order path allocates no closure.
    private static bool NarrowBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int dim,
            int start,
            int length)
        => TryLinearBackward("NarrowBackward", NarrowBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => e.TensorNarrow(w, dim, start, length));

    /// <summary>MSE loss backward: d(MSE)/d(pred) = 2*(pred-target)/n</summary>
    internal static void MSELossBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TrySecondOrderMSELoss(gradOutput, inputs, engine, grads)) return;
        var predictions = inputs[0];
        var targets = inputs[1];
        if (engine.Is<CpuEngine>() && !engine.SupportsGpu && predictions.IsContiguous && targets.IsContiguous)
        {
            if (typeof(T) == typeof(float))
            {
                float go = ((float[])(object)ReadOnlyKernelArray.Of(gradOutput.ReadFlattened()))[0];
                float scaleF = (float)(2.0 * go / predictions.Length);
                var gradF = TensorPool<T>.Rent(predictions._shape);
                Simd.LossKernels.MseBackwardFloat(
                    (float[])(object)predictions.GetDataArrayUnmarked(),
                    (float[])(object)targets.GetDataArrayUnmarked(),
                    (float[])(object)gradF.GetDataArrayUnmarked(),
                    predictions.Length, scaleF);
                DifferentiableOps.AccumulateGrad(grads, predictions, gradF, engine);
                return;
            }
            if (typeof(T) == typeof(double))
            {
                double go = ((double[])(object)ReadOnlyKernelArray.Of(gradOutput.ReadFlattened()))[0];
                double scaleD = 2.0 * go / predictions.Length;
                var gradD = TensorPool<T>.Rent(predictions._shape);
                Simd.LossKernels.MseBackwardDouble(
                    (double[])(object)predictions.GetDataArrayUnmarked(),
                    (double[])(object)targets.GetDataArrayUnmarked(),
                    (double[])(object)gradD.GetDataArrayUnmarked(),
                    predictions.Length, scaleD);
                DifferentiableOps.AccumulateGrad(grads, predictions, gradD, engine);
                return;
            }
        }
        var numOps = MathHelper.GetNumericOperations<T>();
        var diff = engine.TensorSubtract(predictions, targets);
        // On the GPU engine scale by the upstream gradient on the device: gradOutput[0] is a blocking readback.
        if (engine.TryGet<DirectGpuTensorEngine>(out var gpu)
            && gpu.TryScaleByDeviceScalar(diff, diff._shape, gradOutput, 2f / predictions.Length) is { } deviceGrad)
        {
            DifferentiableOps.AccumulateGrad(grads, predictions, deviceGrad, engine);
            return;
        }

        if (LowPrecisionGradients.Applies<T>())
        {
            // Half/BFloat16: 2 (p - y) g / n in float32, rounded once (2/n is subnormal in Half).
            DifferentiableOps.AccumulateGrad(grads, predictions, LowPrecisionLossGradient(predictions, targets, gradOutput,
                (p, y) => 2.0 * (p - y), (_, _) => 2.0, (_, _) => -2.0), engine);
            return;
        }

        T scale = numOps.FromDouble(2.0 * numOps.ToDouble(gradOutput[0]) / predictions.Length);
        var grad = engine.TensorMultiplyScalar(diff, scale);
        DifferentiableOps.AccumulateGrad(grads, predictions, grad, engine);
    }

    /// <summary>
    /// Backward of the compiled plan's fused mean squared error (<c>ReduceMean(Square(Subtract(p, y)))</c>, see
    /// MseLossFusionPattern): <c>dp = 2 (p - y) g / n</c>, and <c>dy = -dp</c> only when the target's gradient is
    /// required. One launch on a backend with the fused kernels; composed otherwise.
    /// </summary>
    internal static void FusedMseLossBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var predictions = inputs[0];
        var targets = inputs[1];
        bool needPredictions = DifferentiableOps.IsGradientRequired(predictions);
        bool needTargets = DifferentiableOps.IsGradientRequired(targets);
        if (!needPredictions && !needTargets) return;
        if (engine.TryGet<DirectGpuTensorEngine>(out var gpu)
            && gpu.TryFusedMseLossBackward(gradOutput, predictions, targets, needTargets, out var deviceTargetGrad) is { } devicePredGrad)
        {
            if (needPredictions) DifferentiableOps.AccumulateGrad(grads, predictions, devicePredGrad, engine);
            if (needTargets && deviceTargetGrad is not null) DifferentiableOps.AccumulateGrad(grads, targets, deviceTargetGrad, engine);
            return;
        }

        var diff = engine.TensorSubtract(predictions, targets);
        Tensor<T> predGrad;
        if (engine.TryGet<DirectGpuTensorEngine>(out var scaleGpu)
            && scaleGpu.TryScaleByDeviceScalar(diff, diff._shape, gradOutput, 2f / predictions.Length) is { } deviceScaled)
        {
            predGrad = deviceScaled;
        }
        else if (LowPrecisionGradients.Applies<T>())
        {
            // Half/BFloat16: 2 (p - y) g / n in float32, rounded once.
            predGrad = LowPrecisionLossGradient(predictions, targets, gradOutput,
                (p, t) => 2.0 * (p - t), (_, _) => 2.0, (_, _) => -2.0);
        }
        else
        {
            var numOps = MathHelper.GetNumericOperations<T>();
            predGrad = engine.TensorMultiplyScalar(diff, numOps.FromDouble(2.0 * numOps.ToDouble(gradOutput[0]) / predictions.Length));
        }
        if (needTargets) DifferentiableOps.AccumulateGrad(grads, targets, engine.TensorNegate(predGrad), engine);
        if (needPredictions) DifferentiableOps.AccumulateGrad(grads, predictions, predGrad, engine);
    }

    /// <summary>
    /// Backward of the compiled plan's fused linear head and mean squared error (<c>FusedLinear(x, w, b)</c> into
    /// <c>ReduceMean(Square(Subtract(p, y)))</c>, see LinearMseLossFusionPattern); inputs are { x, w, b, y } or { x, w, y }.
    /// One launch for the head's gradients on a backend with the fused kernels; otherwise the head's output is recomputed
    /// and the loss's gradient composed, then the linear's own backward. The composed path also serves a backward that
    /// records (higher-order gradients): the kernel's results carry no tape entries.
    /// </summary>
    internal static void FusedLinearMseLossBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var x = inputs[0];
        var w = inputs[1];
        var b = inputs.Length == 4 ? inputs[2] : null;
        var y = inputs[inputs.Length - 1];
        bool needX = DifferentiableOps.IsGradientRequired(x);
        bool needW = DifferentiableOps.IsGradientRequired(w);
        bool needB = b is not null && DifferentiableOps.IsGradientRequired(b);
        bool needY = DifferentiableOps.IsGradientRequired(y);
        if (!needX && !needW && !needB && !needY) return;
        if (!needY && engine.TryGet<DirectGpuTensorEngine>(out var gpu) && !DifferentiableOps.IsRecording<T>()
            && gpu.TryFusedLinearMseLossBackward(gradOutput, x, w, b, y, out var gradX, out var gradW, out var gradB))
        {
            if (needX) DifferentiableOps.AccumulateGrad(grads, x, gradX!, engine);
            if (needW) DifferentiableOps.AccumulateGrad(grads, w, gradW!, engine);
            if (needB) DifferentiableOps.AccumulateGrad(grads, b!, gradB!, engine);
            return;
        }

        var predictions = engine.FusedLinear(x, w, b, FusedActivationType.None);
        var diff = engine.TensorSubtract(predictions, y);
        Tensor<T> predGrad;
        if (engine.TryGet<DirectGpuTensorEngine>(out var scaleGpu)
            && scaleGpu.TryScaleByDeviceScalar(diff, diff._shape, gradOutput, 2f / predictions.Length) is { } deviceScaled)
        {
            predGrad = deviceScaled;
        }
        else if (LowPrecisionGradients.Applies<T>())
        {
            // Half/BFloat16: 2 (p - y) g / n in float32, rounded once.
            predGrad = LowPrecisionLossGradient(predictions, y, gradOutput,
                (p, t) => 2.0 * (p - t), (_, _) => 2.0, (_, _) => -2.0);
        }
        else
        {
            var numOps = MathHelper.GetNumericOperations<T>();
            predGrad = engine.TensorMultiplyScalar(diff, numOps.FromDouble(2.0 * numOps.ToDouble(gradOutput[0]) / predictions.Length));
        }
        if (needY) DifferentiableOps.AccumulateGrad(grads, y, engine.TensorNegate(predGrad), engine);
        if (needX || needW || needB)
            FusedLinearWithActivationBackward(predGrad, b is null ? new[] { x, w } : new[] { x, w, b }, predictions,
                Array.Empty<object>(), engine, grads);
    }

    /// <summary>BCE with logits loss backward</summary>
    internal static void BCEWithLogitsLossBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TrySecondOrderBCEWithLogitsLoss(gradOutput, inputs, engine, grads)) return;
        var logits = inputs[0];
        var targets = inputs[1];
        if (engine.Is<CpuEngine>() && logits.IsContiguous && targets.IsContiguous)
        {
            if (typeof(T) == typeof(float))
            {
                float go = ((float[])(object)ReadOnlyKernelArray.Of(gradOutput.ReadFlattened()))[0];
                float scaleF = go / logits.Length;
                var gradF = TensorPool<T>.Rent(logits._shape);
                Simd.LossKernels.BceWithLogitsBackwardFloat(
                    (float[])(object)logits.GetDataArrayUnmarked(),
                    (float[])(object)targets.GetDataArrayUnmarked(),
                    (float[])(object)gradF.GetDataArrayUnmarked(),
                    logits.Length, scaleF);
                DifferentiableOps.AccumulateGrad(grads, logits, gradF, engine);
                return;
            }
            if (typeof(T) == typeof(double))
            {
                double go = ((double[])(object)ReadOnlyKernelArray.Of(gradOutput.ReadFlattened()))[0];
                double scaleD = go / logits.Length;
                var gradD = TensorPool<T>.Rent(logits._shape);
                Simd.LossKernels.BceWithLogitsBackwardDouble(
                    (double[])(object)logits.GetDataArrayUnmarked(),
                    (double[])(object)targets.GetDataArrayUnmarked(),
                    (double[])(object)gradD.GetDataArrayUnmarked(),
                    logits.Length, scaleD);
                DifferentiableOps.AccumulateGrad(grads, logits, gradD, engine);
                return;
            }
        }
        if (LowPrecisionGradients.Applies<T>())
        {
            // Half/BFloat16: (sigmoid(x) - t) g / n in float32, rounded once.
            DifferentiableOps.AccumulateGrad(grads, logits, LowPrecisionLossGradient(logits, targets, gradOutput,
                (x, t) => 1.0 / (1.0 + Math.Exp(-x)) - t,
                (x, _) => { double s = 1.0 / (1.0 + Math.Exp(-x)); return s * (1.0 - s); },
                (_, _) => -1.0), engine);
            return;
        }
        var numOps = MathHelper.GetNumericOperations<T>();
        // sigmoid(logits) - targets, scaled by gradOutput[0] / n
        var sig = engine.TensorSigmoid(logits);
        var diff = engine.TensorSubtract(sig, targets);
        T scale = numOps.FromDouble(numOps.ToDouble(gradOutput[0]) / logits.Length);
        var grad = engine.TensorMultiplyScalar(diff, scale);
        DifferentiableOps.AccumulateGrad(grads, logits, grad, engine);
    }

    /// <summary>Cross-entropy loss backward</summary>
    internal static void CrossEntropyLossBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TrySecondOrderCrossEntropyLoss(gradOutput, inputs, engine, grads)) return;
        var numOps = MathHelper.GetNumericOperations<T>();
        var logits = inputs[0];
        var targets = inputs[1];
        // The forward (CpuEngine.ComputeCrossEntropyBatch) indexes logits as
        // [batch, numClasses] unconditionally, so mirror that here.
        int n = logits.Shape[0];
        int numClasses = logits.Shape[1];

        if (engine.Is<CpuEngine>() && (typeof(T) == typeof(float) || typeof(T) == typeof(double)))
        {
            var logitsContig = logits.IsContiguous ? logits : logits.Contiguous();
            var targetsContig = targets.IsContiguous ? targets : targets.Contiguous();
            bool sparseFast = targetsContig.Rank == 1;
            var gradFast = TensorPool<T>.Rent(logits._shape);
            if (typeof(T) == typeof(float))
            {
                double scaleF = ((float[])(object)ReadOnlyKernelArray.Of(gradOutput.ReadFlattened()))[0] / (double)n;
                Simd.LossKernels.CrossEntropyBackwardFloat(
                    (float[])(object)logitsContig.GetDataArrayUnmarked(),
                    (float[])(object)targetsContig.GetDataArrayUnmarked(),
                    (float[])(object)gradFast.GetDataArrayUnmarked(),
                    n, numClasses, sparseFast, scaleF);
            }
            else
            {
                double scaleD = ((double[])(object)ReadOnlyKernelArray.Of(gradOutput.ReadFlattened()))[0] / n;
                Simd.LossKernels.CrossEntropyBackwardDouble(
                    (double[])(object)logitsContig.GetDataArrayUnmarked(),
                    (double[])(object)targetsContig.GetDataArrayUnmarked(),
                    (double[])(object)gradFast.GetDataArrayUnmarked(),
                    n, numClasses, sparseFast, scaleD);
            }
            DifferentiableOps.AccumulateGrad(grads, logits, gradFast, engine);
            return;
        }

        int axis = logits.Rank - 1;
        var softmax = engine.TensorSoftmax(logits, axis);
        if (!targets.IsContiguous) targets = targets.Contiguous();
        bool sparse = targets.Rank == 1;
        double scale = numOps.ToDouble(gradOutput[0]) / n;

        // Differentiate the loss the forward ACTUALLY computes:
        //     loss_b = -sum_{c : t_bc > 0} t_bc * (x_bc - logSumExp_b)
        //  => dloss_b/dx_bk = softmax_bk * (sum_{c : t_bc > 0} t_bc) - [t_bk > 0] * t_bk
        //
        // The previous implementation was (softmax - targets) / n, which silently
        // hardcodes sum_c t_bc == 1 — correct only when the targets are a
        // normalised distribution. For unnormalised soft targets it reported a
        // gradient that disagreed with finite differences (the gradcheck sweep
        // saw analytical -0.265905 vs numerical -0.0790221). Because multiplying
        // by exactly 1.0 is bit-exact, this remains bit-identical for the
        // normalised case that PyTorch's cross_entropy requires.
        //
        // Two further defects this fixes:
        //  * the forward skips non-positive targets, so the softmax coefficient
        //    is that same POSITIVE partial sum and the -t_bk term must be gated
        //    on the same condition, otherwise forward and backward disagree
        //    whenever a target is negative;
        //  * for sparse (rank-1, class-index) targets the old code called
        //    TensorSubtract(softmax /*[n,C]*/, targets /*[n]*/), a shape mismatch
        //    that throws — sparse cross-entropy had no working gradient at all.
        var grad = TensorPool<T>.RentZeroed(logits._shape);
        for (int b = 0; b < n; b++)
        {
            int offset = b * numClasses;
            if (sparse)
            {
                int targetClass = (int)numOps.ToDouble(targets[b]);
                if (targetClass < 0 || targetClass >= numClasses)
                    throw new ArgumentOutOfRangeException(nameof(inputs),
                        $"CrossEntropyLossBackward: target class {targetClass} is out of range [0, {numClasses}).");
                for (int c = 0; c < numClasses; c++)
                {
                    double g = numOps.ToDouble(softmax[offset + c]);
                    if (c == targetClass) g -= 1.0;
                    grad[offset + c] = numOps.FromDouble(g * scale);
                }
            }
            else
            {
                double targetSum = 0;
                for (int c = 0; c < numClasses; c++)
                {
                    double t = numOps.ToDouble(targets[offset + c]);
                    if (t > 0) targetSum += t;
                }
                for (int c = 0; c < numClasses; c++)
                {
                    double t = numOps.ToDouble(targets[offset + c]);
                    double g = numOps.ToDouble(softmax[offset + c]) * targetSum;
                    if (t > 0) g -= t;
                    grad[offset + c] = numOps.FromDouble(g * scale);
                }
            }
        }
        DifferentiableOps.AccumulateGrad(grads, logits, grad, engine);
    }

    // ──────────────────────────────────────────────────────────────
    // Batch 3: Remaining ops for full PyTorch parity
    // ──────────────────────────────────────────────────────────────

    /// <summary>IndexSelect backward: scatter gradient back along selected dimension</summary>
    internal static void IndexSelectBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (!DifferentiableOps.IsGradientRequired(inputs[0])) return;
        var indicesTensor = savedState[0] as Tensor<int> ?? new Tensor<int>((int[])savedState[0], new[] { ((int[])savedState[0]).Length });
        int dim = (int)savedState[1];
        var inShape = inputs[0]._shape;
        // index_select's gradient is index_add of the output gradient into zeros: each selected slice adds back to the
        // slice it came from (a repeated index accumulates). Through the engine, a GPU engine runs its IndexAdd kernel
        // on device-resident operands; the forward validated the indices.
        var index1D = indicesTensor.Rank == 1 ? indicesTensor : indicesTensor.Reshape(indicesTensor.Length);
        var g = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
        if (engine.TryGet<DirectGpuTensorEngine>(out var gpuEngine)
            && !DifferentiableOps.IsRecording<T>()
            && !Compilation.GraphMode.IsActive
            && gpuEngine.TryIndexSelectBackwardOnDevice(inShape, dim, index1D, g) is { } gpuGrad)
        {
            DifferentiableOps.AccumulateGrad(grads, inputs[0], gpuGrad, engine);
            return;
        }
        var gradInput = engine.ScatterAdd(new Tensor<T>((int[])inShape.Clone()), index1D, g, dim);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
    }

    /// <summary>L1 loss backward</summary>
    internal static void L1LossBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TrySecondOrderL1Loss(gradOutput, inputs, engine, grads)) return;
        var numOps = MathHelper.GetNumericOperations<T>();
        var target = inputs[1];
        // One path for every element type, Half and BFloat16 included, through engine ops that stay on the device: the
        // difference of two distinct Half or BFloat16 values rounds to a nonzero value of the right sign (both keep
        // subnormals), so sign(p - y) is exact, and +-1 times g / n (computed in double, rounded to T once) is exactly
        // that rounded scale: the single rounding the float32 host map gave, without its download and re-upload.
        double scale = numOps.ToDouble(gradOutput[0]) / inputs[0].Length;
        var diff = engine.TensorSubtract(inputs[0], target);
        var signDiff = engine.TensorSign(diff);
        T scaleT = numOps.FromDouble(scale);
        var grad = engine.TensorMultiplyScalar(signDiff, scaleT);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>Huber loss backward: quadratic for small errors, linear for large</summary>
    internal static void HuberLossBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var pred = inputs[0];
        var target = inputs[1];
        double delta = (double)savedState[0];
        if (TrySecondOrderHuberLoss(gradOutput, inputs, engine, grads, delta)) return;
        if (engine.Is<CpuEngine>() && pred.IsContiguous && target.IsContiguous)
        {
            if (typeof(T) == typeof(float))
            {
                float go = ((float[])(object)ReadOnlyKernelArray.Of(gradOutput.ReadFlattened()))[0];
                float scaleF = go / pred.Length;
                var gradF = TensorPool<T>.Rent(pred._shape);
                Simd.LossKernels.HuberBackwardFloat(
                    (float[])(object)pred.GetDataArrayUnmarked(),
                    (float[])(object)target.GetDataArrayUnmarked(),
                    (float[])(object)gradF.GetDataArrayUnmarked(),
                    pred.Length, (float)delta, scaleF);
                DifferentiableOps.AccumulateGrad(grads, pred, gradF, engine);
                return;
            }
            if (typeof(T) == typeof(double))
            {
                double go = ((double[])(object)ReadOnlyKernelArray.Of(gradOutput.ReadFlattened()))[0];
                double scaleD = go / pred.Length;
                var gradD = TensorPool<T>.Rent(pred._shape);
                Simd.LossKernels.HuberBackwardDouble(
                    (double[])(object)pred.GetDataArrayUnmarked(),
                    (double[])(object)target.GetDataArrayUnmarked(),
                    (double[])(object)gradD.GetDataArrayUnmarked(),
                    pred.Length, delta, scaleD);
                DifferentiableOps.AccumulateGrad(grads, pred, gradD, engine);
                return;
            }
        }
        if (LowPrecisionGradients.Applies<T>())
        {
            DifferentiableOps.AccumulateGrad(grads, inputs[0], LowPrecisionHuberGradient(inputs[0], target, gradOutput, delta), engine);
            return;
        }
        var numOps = MathHelper.GetNumericOperations<T>();
        T scaleT = numOps.FromDouble(numOps.ToDouble(gradOutput[0]) / pred.Length);
        // Huber gradient = clamp(diff, -delta, delta) * scale
        // clamp gives diff when |d|<=delta, delta*sign(d) when |d|>delta — exactly the Huber derivative
        var diff = engine.TensorSubtract(pred, target);
        var clamped = engine.TensorClamp(diff, numOps.FromDouble(-delta), numOps.FromDouble(delta));
        var grad = engine.TensorMultiplyScalar(clamped, scaleT);
        DifferentiableOps.AccumulateGrad(grads, pred, grad, engine);
    }

    // Half/BFloat16: clamp(p - y, -delta, delta) g / n in float32, rounded once. Its own method: the lambdas capture
    // delta, and a capture inside HuberLossBackward allocated a closure on every call, first-order float ones too.
    private static Tensor<T> LowPrecisionHuberGradient(Tensor<T> predictions, Tensor<T> target, Tensor<T> gradOutput, double delta) =>
        LowPrecisionLossGradient(predictions, target, gradOutput,
            (p, y) => Math.Max(-delta, Math.Min(delta, p - y)),
            (p, y) => Math.Abs(p - y) <= delta ? 1.0 : 0.0,
            (p, y) => Math.Abs(p - y) <= delta ? -1.0 : 0.0);

    /// <summary>KL divergence loss backward</summary>
    internal static void KLDivLossBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TrySecondOrderKLDivLoss(gradOutput, inputs, engine, grads)) return;
        var numOps = MathHelper.GetNumericOperations<T>();
        var target = inputs[1];
        if (engine.Is<CpuEngine>() && target.IsContiguous)
        {
            if (typeof(T) == typeof(float))
            {
                float go = ((float[])(object)ReadOnlyKernelArray.Of(gradOutput.ReadFlattened()))[0];
                float scaleF = -go / inputs[0].Length;
                var gradF = TensorPool<T>.Rent(inputs[0]._shape);
                Simd.LossKernels.KlDivBackwardFloat(
                    (float[])(object)target.GetDataArrayUnmarked(),
                    (float[])(object)gradF.GetDataArrayUnmarked(),
                    inputs[0].Length, scaleF);
                DifferentiableOps.AccumulateGrad(grads, inputs[0], gradF, engine);
                return;
            }
            if (typeof(T) == typeof(double))
            {
                double go = ((double[])(object)ReadOnlyKernelArray.Of(gradOutput.ReadFlattened()))[0];
                double scaleD = -go / inputs[0].Length;
                var gradD = TensorPool<T>.Rent(inputs[0]._shape);
                Simd.LossKernels.KlDivBackwardDouble(
                    (double[])(object)target.GetDataArrayUnmarked(),
                    (double[])(object)gradD.GetDataArrayUnmarked(),
                    inputs[0].Length, scaleD);
                DifferentiableOps.AccumulateGrad(grads, inputs[0], gradD, engine);
                return;
            }
        }
        // d(KL)/d(input) = -target / N * gradOutput[0]
        if (LowPrecisionGradients.Applies<T>())
        {
            // Half/BFloat16: evaluated in float32, rounded once (1/N is subnormal in Half).
            DifferentiableOps.AccumulateGrad(grads, inputs[0], LowPrecisionGradients.Pairwise(inputs[0], target,
                -LowPrecisionGradients.Upstream(gradOutput) / inputs[0].Length, (x, t) => t), engine);
            return;
        }
        T scaleT = numOps.FromDouble(-numOps.ToDouble(gradOutput[0]) / inputs[0].Length);
        var grad = engine.TensorMultiplyScalar(target, scaleT);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>NLL loss backward</summary>
    internal static void NLLLossBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // NLL backward is inherently index-based (scatter -scale at target class positions).
        // No element-wise engine op can express this — same as PyTorch's implementation.
        if (TrySecondOrderNLLLoss(gradOutput, inputs, engine, grads)) return;
        var numOps = MathHelper.GetNumericOperations<T>();
        var targetTensor = inputs[1];
        int n = inputs[0].Shape[0];
        int c = inputs[0].Length / n;
        T negScale = numOps.FromDouble(-numOps.ToDouble(gradOutput[0]) / n);
        var dx = TensorPool<T>.RentZeroed(inputs[0]._shape);
        engine.TensorFill(dx, numOps.Zero);
        for (int b = 0; b < n; b++)
        {
            int target = (int)numOps.ToDouble(targetTensor[b]);
            if (target >= 0 && target < c)
                dx[b * c + target] = negScale;
        }
        DifferentiableOps.AccumulateGrad(grads, inputs[0], dx, engine);
    }

    /// <summary>UpsampleBilinear backward</summary>
    internal static void UpsampleBilinearBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var inShape = inputs[0]._shape;
        int h = inShape[^2], w = inShape[^1];
        var goShape = gradOutput._shape;
        int outH = goShape[^2], outW = goShape[^1];
        if (CreatesGraph && UpsampleBilinearBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, outH, outW))
            return;
        int batchChannels = 1;
        for (int i = 0; i < inShape.Length - 2; i++) batchChannels *= inShape[i];

        var inputGrad = TensorPool<T>.RentZeroed(inShape);
        for (int bc = 0; bc < batchChannels; bc++)
        for (int oy = 0; oy < outH; oy++)
        {
            // Match forward's coordinate mapping: (oy + 0.5) * h / outH - 0.5
            double srcY = (oy + 0.5) * h / outH - 0.5;
            int y0 = Math.Max(0, (int)Math.Floor(srcY));
            int y1 = Math.Min(y0 + 1, h - 1);
            double fy = Math.Max(0.0, srcY - y0); // clamp to match the forward (#775 align_corners=False edge).
            for (int ox = 0; ox < outW; ox++)
            {
                double srcX = (ox + 0.5) * w / outW - 0.5;
                int x0 = Math.Max(0, (int)Math.Floor(srcX));
                int x1 = Math.Min(x0 + 1, w - 1);
                double fx = Math.Max(0.0, srcX - x0); // clamp to match the forward (#775).
                double g = numOps.ToDouble(gradOutput[bc * outH * outW + oy * outW + ox]);
                int baseIdx = bc * h * w;
                inputGrad[baseIdx + y0 * w + x0] = numOps.Add(inputGrad[baseIdx + y0 * w + x0], numOps.FromDouble(g * (1 - fy) * (1 - fx)));
                inputGrad[baseIdx + y0 * w + x1] = numOps.Add(inputGrad[baseIdx + y0 * w + x1], numOps.FromDouble(g * (1 - fy) * fx));
                inputGrad[baseIdx + y1 * w + x0] = numOps.Add(inputGrad[baseIdx + y1 * w + x0], numOps.FromDouble(g * fy * (1 - fx)));
                inputGrad[baseIdx + y1 * w + x1] = numOps.Add(inputGrad[baseIdx + y1 * w + x1], numOps.FromDouble(g * fy * fx));
            }
        }
        DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGrad, engine);
    }

    // The create-graph path of UpsampleBilinearBackward, kept out of it so its first-order path allocates no closure.
    private static bool UpsampleBilinearBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int outH,
            int outW)
        => TryLinearBackward("UpsampleBilinearBackward", UpsampleBilinearBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, v) => e.TensorUpsampleBilinear(v, new[] { outH, outW }));

    /// <summary>ConstantPad backward: extract unpadded region from gradient</summary>
    internal static void ConstantPadBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int[] padding = (int[])savedState[0];
        var inShape = inputs[0]._shape;
        // The pad's constant only shifts the output; its linear part is a zero pad.
        if (CreatesGraph && ConstantPadBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, padding))
            return;
        var inputGrad = TensorPool<T>.RentZeroed(inShape);
        var outShape = gradOutput._shape;

        // The gradient is the box of the padded one that the values were copied to. Only complete (before, after) pairs
        // count, last axis first, as in the forward.
        var (first, extents) = CpuEngine.PaddedBox(inShape, outShape, padding);
        var inStrides = CpuEngine.ComputeRowMajorStrides(inShape);
        var outStrides = CpuEngine.ComputeRowMajorStrides(outShape);
        using (var paddedLease = gradOutput.LeaseReadRealized())
        using (var gradLease = inputGrad.LeaseArray())
            StridedCopy.Copy(
                ReadOnlyKernelArray.Of(paddedLease.Memory),
                CpuEngine.OffsetOf(first, outStrides) + CpuEngine.PaddingOffset(padding, outStrides), outStrides,
                gradLease.Array, CpuEngine.OffsetOf(first, inStrides), inStrides, extents);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGrad, engine);
    }

    // The create-graph path of ConstantPadBackward, kept out of it so its first-order path allocates no closure.
    private static bool ConstantPadBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int[] padding)
        => TryLinearBackward("ConstantPadBackward", ConstantPadBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => e.TensorConstantPad(w, padding, MathHelper.GetNumericOperations<T>().Zero));

    /// <summary>RReLU backward</summary>
    internal static void RReLUBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var noise = (Tensor<T>)savedState[0];
        // RReLU: x >= 0 ? grad : grad * noise
        // Build positive mask: ceil(clamp((sign(x)+1)/2, 0, 1)) gives 1 for x>=0, 0 for x<0
        var rawSign = engine.TensorSign(inputs[0]);
        var shifted = engine.TensorAddScalar(rawSign, numOps.One);
        var halved = engine.TensorMultiplyScalar(shifted, numOps.FromDouble(0.5));
        var sign = engine.TensorCeiling(engine.TensorClamp(halved, numOps.Zero, numOps.One));
        // posGrad = grad * sign(relu(x))  (gradient where x >= 0)
        var posGrad = engine.TensorMultiply(gradOutput, sign);
        // negMask = 1 - sign  (1 where x < 0, 0 where x >= 0)
        var ones = engine.TensorAddScalar(engine.TensorMultiplyScalar(sign, numOps.Zero), numOps.One);
        var negMask = engine.TensorSubtract(ones, sign);
        // negGrad = grad * noise * negMask
        var negGrad = engine.TensorMultiply(engine.TensorMultiply(gradOutput, noise), negMask);
        var grad = engine.TensorAdd(posGrad, negGrad);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>LogSoftmax backward along the saved axis (savedState[0]; the last axis when nothing was saved).</summary>
    /// <remarks>
    /// d(log_softmax)/dx = g - softmax * sum_axis(g). It used to reduce over the LAST axis unconditionally while the
    /// forward accepts any axis, so a log-softmax over a non-last axis (e.g. a class axis of 1 in [N, C, L]) received
    /// the gradient of a different function.
    /// </remarks>
    internal static void LogSoftmaxBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // d(log_softmax)/dx = gradOutput - softmax * sum(gradOutput) along the SOFTMAX AXIS, as engine ops so a
        // GPU backward stays on the device. The former host loop read every gradient element back (GetFlat on a
        // resident tensor - a stream sync per step, and CUDA 900 inside a whole-step capture) and always reduced
        // over the LAST axis, so a log-softmax over any other axis got a wrong gradient. The axis is recorded by
        // TensorLogSoftmax; tapes recorded before it was saved default to the last axis, which is what they used.
        int axis = savedState is { Length: > 0 } && savedState[0] is int savedAxis ? savedAxis : inputs[0].Rank - 1;
        if (typeof(T) == typeof(float) && axis == inputs[0].Rank - 1
            && TryLogSoftmaxBackwardHostFloat((Tensor<float>)(object)gradOutput, (Tensor<float>)(object)inputs[0],
                (Tensor<float>)(object)output, engine, (Dictionary<Tensor<float>, Tensor<float>>)(object)grads))
            return;
        var softmax = engine.TensorExp(output);
        var rowSums = engine.ReduceSum(gradOutput, new[] { axis }, keepDims: true);
        var dx = engine.TensorSubtract(gradOutput,
            engine.TensorMultiply(softmax, engine.TensorBroadcastTo(rowSums, output._shape)));
        DifferentiableOps.AccumulateGrad(grads, inputs[0], dx, engine);
    }

    [ThreadStatic] private static float[]? t_logSoftmaxRow;

    /// <summary>
    /// Host float32 log-softmax backward over the last axis in one parallel pass over rows:
    /// dx = g - exp(y) * rowsum(g), written straight into the input's gradient accumulator when it exists. The engine-op
    /// form ran exp, a row reduce, a broadcast that materialized a full-size tensor, a multiply and a subtract -- five
    /// passes and three full-size allocations over an LM's [tokens, vocab] logits ([1024, 49152]: 50M floats each).
    /// False (the caller takes the engine-op form) on a GPU engine, under create-graph, or for a strided layout.
    /// </summary>
    private static bool TryLogSoftmaxBackwardHostFloat(
        Tensor<float> gradOutput, Tensor<float> input, Tensor<float> output, IEngine engine,
        Dictionary<Tensor<float>, Tensor<float>> grads)
    {
        if (engine.SupportsGpu || DifferentiableOps._isBackwardCreateGraph
            || !gradOutput.IsContiguous || !output.IsContiguous || gradOutput.Length != output.Length) return false;
        int cols = output._shape[output.Rank - 1];
        if (cols == 0) return false;
        int rows = output.Length / cols;
        var g = gradOutput.GetCpuBackingForStridedRead(out int gOff);
        var y = output.GetCpuBackingForStridedRead(out int yOff);
        if (g is null || y is null) return false;

        var target = DifferentiableOps.TryGetDirectGradTarget(grads, input, engine, out bool overwrite);
        int dOff = 0;
        float[]? dst = target?.GetCpuBackingForContiguousWrite(out dOff);
        Tensor<float>? contribution = null;
        if (target is null || dst is null)
        {
            target = null;
            // Every element is written below (overwrite), so an uninitialized step-allocator buffer suffices; `new
            // Tensor` here was a fresh 200 MB large-object-heap array per LM step (PerfView allocation stacks).
            contribution = Helpers.AutoTensorCache.RentOrAllocate<float>(input._shape);
            dst = contribution.GetCpuBackingForContiguousWrite(out dOff)!;
            overwrite = true;
        }
        var d = dst!;
        Helpers.CpuParallelSettings.ParallelForOrSerial(0, rows, (long)rows * cols * 3, r =>
        {
            int go = gOff + r * cols, yo = yOff + r * cols, o = dOff + r * cols;
            var e = t_logSoftmaxRow is { } cached && cached.Length >= cols ? cached : (t_logSoftmaxRow = new float[cols]);
            var eSpan = new Span<float>(e, 0, cols);
            Simd.SimdKernels.Exp(new ReadOnlySpan<float>(y, yo, cols), eSpan);
            int w = System.Numerics.Vector<float>.Count, c = 0;
            var acc = System.Numerics.Vector<float>.Zero;
            for (; c + w <= cols; c += w) acc += new System.Numerics.Vector<float>(g, go + c);
            float s = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<float>.One);
            for (; c < cols; c++) s += g[go + c];
            var vs = new System.Numerics.Vector<float>(s);
            c = 0;
            for (; c + w <= cols; c += w)
            {
                var v = new System.Numerics.Vector<float>(g, go + c) - new System.Numerics.Vector<float>(e, c) * vs;
                if (!overwrite) v += new System.Numerics.Vector<float>(d, o + c);
                v.CopyTo(d, o + c);
            }
            for (; c < cols; c++)
            {
                float v = g[go + c] - e[c] * s;
                d[o + c] = overwrite ? v : d[o + c] + v;
            }
        }, deterministicSafe: true);
        if (contribution is not null) DifferentiableOps.AccumulateGrad(grads, input, contribution, engine);
        else target!.IncrementVersion();
        return true;
    }

    /// <summary>Split backward: scatter chunk gradient back to correct position in input gradient</summary>
    internal static void SplitBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int axis = (int)savedState[0];
        int start = (int)savedState[1];
        int[] originalShape = (int[])savedState[2];
        var numOps = MathHelper.GetNumericOperations<T>();

        // Create a zero gradient with original input shape, then copy chunk into correct position
        var zeroGradient = TensorPool<T>.RentZeroed(originalShape);
        engine.TensorFill(zeroGradient, numOps.Zero);
        var startArr = new int[originalShape.Length];
        startArr[axis] = start;
        var grad = engine.TensorSetSlice(zeroGradient, gradOutput, startArr);
        TensorPool<T>.Return(zeroGradient);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>
    /// Set-slice backward: the source receives the overwritten output region,
    /// while the destination receives every gradient outside that region.
    /// </summary>
    internal static void SetSliceBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int[] start = (int[])savedState[0];
        var sourceShape = inputs[1]._shape;

        var gradSource = engine.TensorSlice(gradOutput, start, sourceShape);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradSource, engine);

        var zeroSlice = TensorPool<T>.RentZeroed(sourceShape);
        var gradDestination = engine.TensorSetSlice(gradOutput, zeroSlice, start);
        TensorPool<T>.Return(zeroSlice);
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradDestination, engine);
    }

    /// <summary>AvgPool1D backward</summary>
    internal static void AvgPool1DBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int kernelSize = (int)savedState[0];
        int stride = (int)savedState[1];
        var inShape = inputs[0]._shape;
        int batch = inShape[0], channels = inShape[1], length = inShape[2];
        int outLength = (length - kernelSize) / stride + 1;
        if (LowPrecisionGradients.Applies<T>() && !CreatesGraph)
        {
            // Half/BFloat16: g / kernelSize in float32, rounded once (1/kernelSize is subnormal in Half). Not under
            // createGraph: that array-built tensor is unrecorded, so a second backward through the pool would see no
            // dependency on gradOutput; the recorded sparse map below keeps it, as MeanBackward's create-graph path does.
            DifferentiableOps.AccumulateGrad(grads, inputs[0],
                LowPrecisionGradients.AvgPool1DBackward(gradOutput, inShape, kernelSize, stride), engine);
            return;
        }
        T scale = numOps.FromDouble(1.0 / kernelSize);

        if (CreatesGraph)
        {
            // The same window average as a recorded sparse map (its adjoint, the window gather, is recorded too).
            var to = new List<int>();
            var from = new List<int>();
            var coef = new List<double>();
            for (int b = 0; b < batch; b++)
            for (int c = 0; c < channels; c++)
            for (int o = 0; o < outLength; o++)
            for (int k = 0; k < kernelSize; k++)
            {
                to.Add((b * channels + c) * length + o * stride + k);
                from.Add((b * channels + c) * outLength + o);
                coef.Add(1.0 / kernelSize);
            }
            DifferentiableOps.AccumulateGrad(grads, inputs[0],
                SparseMap(gradOutput, (int[])inShape.Clone(), to.ToArray(), from.ToArray(), coef.ToArray()), engine);
            return;
        }

        var inputGrad = TensorPool<T>.RentZeroed(inShape);
        for (int b = 0; b < batch; b++)
        for (int c = 0; c < channels; c++)
        for (int o = 0; o < outLength; o++)
        {
            T g = numOps.Multiply(gradOutput[(b * channels + c) * outLength + o], scale);
            int start = o * stride;
            for (int k = 0; k < kernelSize; k++)
                inputGrad[(b * channels + c) * length + start + k] =
                    numOps.Add(inputGrad[(b * channels + c) * length + start + k], g);
        }
        DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGrad, engine);
    }

    /// <summary>MaxPool1D backward: route gradient to max element via argmax</summary>
    internal static void MaxPool1DBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // Argmax indices are flat offsets — scatter gradient to those positions
        // Use engine ops: create zeros, then add gradient at argmax positions
        var numOps = MathHelper.GetNumericOperations<T>();
        // A compiled graph's node saves only (kernelSize, stride): find the winners again from the input.
        int[] argmax = savedState[0] is int[] saved
            ? saved
            : MaxPool1DArgmax(inputs[0], (int)savedState[0], (int)savedState[1]);
        if (CreatesGraph)
        {
            DifferentiableOps.AccumulateGrad(grads, inputs[0], ArgmaxScatterRecorded(gradOutput, inputs[0]._shape, argmax), engine);
            return;
        }
        var inputGrad = TensorPool<T>.RentZeroed(inputs[0]._shape);
        if (!gradOutput.IsContiguous) gradOutput = gradOutput.Contiguous();
        using var gradDataLease = gradOutput.Lease();
        ReadOnlySpan<T> gradData = gradDataLease.Span;
        using var resultDataLease = inputGrad.LeaseWritable();
        Span<T> resultData = resultDataLease.Span;
        for (int i = 0; i < argmax.Length; i++)
        {
            int idx = argmax[i];
            if (idx >= 0 && idx < resultData.Length)
                resultData[idx] = numOps.Add(resultData[idx], gradData[i]);
        }
        inputGrad.IncrementVersion();
        DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGrad, engine);
    }

    /// <summary>Cosine similarity backward</summary>
    /// <summary>
    /// ScatterReduce backward for all five modes, honouring <c>includeSelf</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// REPLAYS the forward's decisions rather than deriving from the output, which is what keeps the
    /// two consistent across every mode:
    /// </para>
    /// <para>
    /// • <b>Sum</b> — every contributor receives the incoming gradient unchanged.<br/>
    /// • <b>Mean</b> — divided by that slot's count, which is exactly the forward's divisor (and
    ///   depends on <c>includeSelf</c>).<br/>
    /// • <b>Prod</b> — each factor receives gradOutput times the product of the OTHER factors,
    ///   computed from a non-zero product plus a zero count so a single zero factor does not collapse
    ///   the whole slot (naive out/factor divides by zero).<br/>
    /// • <b>AMin/AMax</b> — winner-takes-all. The forward replaces only on a STRICT comparison, so the
    ///   FIRST occurrence of an extreme value wins and later ties receive nothing; the replay mirrors
    ///   that tie-breaking exactly.
    /// </para>
    /// <para>
    /// When <c>includeSelf</c> is false the forward resets every touched slot to the mode's identity, so
    /// the destination value participates only at slots no index touched — where the op degenerates to a
    /// plain copy and the gradient passes straight through.
    /// </para>
    /// </remarks>
    internal static void ScatterReduceBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        RequireSavedState(nameof(ScatterReduceBackward), savedState, 4);
        int dim = SavedInt(nameof(ScatterReduceBackward), savedState, 0, "dim");
        var idxData = savedState[1] as int[]
            ?? throw new ArgumentException(
                $"{nameof(ScatterReduceBackward)}: savedState[1] (indices) must be an int[].", nameof(savedState));
        int modeRaw = SavedInt(nameof(ScatterReduceBackward), savedState, 2, "mode");
        bool includeSelf = SavedBool(nameof(ScatterReduceBackward), savedState, 3, "includeSelf");
        var mode = (ScatterReduceMode)modeRaw;

        // Sum and mean are jointly linear in (tensor, source) for fixed indices: the adjoint is the reduce itself.
        if ((mode == ScatterReduceMode.Sum || mode == ScatterReduceMode.Mean)
            && CreatesGraph && ScatterReduceBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, dim, idxData, mode, includeSelf))
            return;

        var numOps = MathHelper.GetNumericOperations<T>();
        var tensor = inputs[0];
        var source = inputs[1];
        var shape = tensor._shape;
        int rank = shape.Length;

        int outerSize = 1; for (int k = 0; k < dim; k++) outerSize *= shape[k];
        int innerSize = 1; for (int k = dim + 1; k < rank; k++) innerSize *= shape[k];
        int dstAxis = shape[dim];
        int srcAxis = source._shape[dim];
        int dstLen = tensor.Length;

        // Pass A — reproduce `touched` so we know where the destination value survives.
        var touched = new bool[dstLen];
        for (int outer = 0; outer < outerSize; outer++)
        {
            int outerBase = outer * dstAxis * innerSize;
            for (int i = 0; i < srcAxis; i++)
            {
                int srcBase = outer * srcAxis * innerSize + i * innerSize;
                for (int inner = 0; inner < innerSize; inner++)
                {
                    int target = idxData[srcBase + inner];
                    if (target < 0 || target >= dstAxis) continue;
                    touched[outerBase + target * innerSize + inner] = true;
                }
            }
        }
        // The destination participates unless the forward reset that slot.
        var selfParticipates = new bool[dstLen];
        for (int i = 0; i < dstLen; i++) selfParticipates[i] = includeSelf || !touched[i];

        // Pass B — per-slot statistics needed by the individual modes.
        var counts = new int[dstLen];
        for (int i = 0; i < dstLen; i++) counts[i] = selfParticipates[i] ? 1 : 0;
        var prodNonZero = new double[dstLen];
        var zeroCount = new int[dstLen];
        var bestVal = new double[dstLen];
        var winner = new int[dstLen];      // -1 == the destination value itself
        bool isMinMax = mode == ScatterReduceMode.AMin || mode == ScatterReduceMode.AMax;

        for (int i = 0; i < dstLen; i++)
        {
            prodNonZero[i] = 1.0;
            winner[i] = -1;
            double self = numOps.ToDouble(tensor[i]);
            if (selfParticipates[i])
            {
                if (self == 0.0) zeroCount[i]++; else prodNonZero[i] *= self;
                bestVal[i] = self;
            }
            else
            {
                bestVal[i] = mode == ScatterReduceMode.AMin ? double.PositiveInfinity : double.NegativeInfinity;
            }
        }

        for (int outer = 0; outer < outerSize; outer++)
        {
            int outerBase = outer * dstAxis * innerSize;
            for (int i = 0; i < srcAxis; i++)
            {
                int srcBase = outer * srcAxis * innerSize + i * innerSize;
                for (int inner = 0; inner < innerSize; inner++)
                {
                    int flatSrc = srcBase + inner;
                    int target = idxData[flatSrc];
                    if (target < 0 || target >= dstAxis) continue;
                    int dstPos = outerBase + target * innerSize + inner;
                    double s = numOps.ToDouble(source[flatSrc]);

                    if (mode == ScatterReduceMode.Sum || mode == ScatterReduceMode.Mean)
                    {
                        counts[dstPos]++;
                    }
                    else if (mode == ScatterReduceMode.Prod)
                    {
                        if (s == 0.0) zeroCount[dstPos]++; else prodNonZero[dstPos] *= s;
                    }
                    else if (isMinMax)
                    {
                        // Strict comparison, matching the forward: first extreme wins.
                        bool wins = mode == ScatterReduceMode.AMin ? s < bestVal[dstPos] : s > bestVal[dstPos];
                        if (wins) { bestVal[dstPos] = s; winner[dstPos] = flatSrc; }
                    }
                }
            }
        }

        if (CreatesGraph && (isMinMax || mode == ScatterReduceMode.Prod))
        {
            // amin/amax: the upstream gradient routed to each slot's winner (fixed by the forward), as recorded sparse
            // maps. prod: each factor's gradient is g·out/factor as recorded ops; zero factors instead use
            // prefix/suffix products so mixed derivatives remain connected without division by zero.
            bool anyZero = false;
            for (int i = 0; i < dstLen && !anyZero; i++) anyZero = zeroCount[i] > 0;
            if (!isMinMax && anyZero)
            {
                ScatterReduceProdWithZerosRecorded(gradOutput, tensor, source, idxData, includeSelf,
                    outerSize, innerSize, dstAxis, srcAxis, engine, grads);
                return;
            }
            if (isMinMax || !anyZero)
            {
                var keep = new List<int>();
                for (int i = 0; i < dstLen; i++)
                    if (selfParticipates[i] && (!isMinMax || winner[i] == -1)) keep.Add(i);
                var srcTo = new List<int>();
                var srcFrom = new List<int>();
                for (int outer = 0; outer < outerSize; outer++)
                {
                    int outerBase = outer * dstAxis * innerSize;
                    for (int i = 0; i < srcAxis; i++)
                    {
                        int srcBase = outer * srcAxis * innerSize + i * innerSize;
                        for (int inner = 0; inner < innerSize; inner++)
                        {
                            int flatSrc = srcBase + inner;
                            int target = idxData[flatSrc];
                            if (target < 0 || target >= dstAxis) continue;
                            int dstPos = outerBase + target * innerSize + inner;
                            if (isMinMax && winner[dstPos] != flatSrc) continue;
                            srcTo.Add(flatSrc);
                            srcFrom.Add(dstPos);
                        }
                    }
                }
                var kept = keep.ToArray();
                var routed = isMinMax ? gradOutput : engine.TensorMultiply(gradOutput, output);
                var tensorGrad = SparseMap(routed, (int[])shape.Clone(), kept, kept, null);
                var sourceGrad = SparseMap(routed, (int[])source._shape.Clone(), srcTo.ToArray(), srcFrom.ToArray(), null);
                if (!isMinMax)
                {
                    tensorGrad = engine.TensorDivide(tensorGrad, tensor);
                    sourceGrad = engine.TensorDivide(sourceGrad, source);
                }
                if (DifferentiableOps.IsGradientRequired(tensor)) DifferentiableOps.AccumulateGrad(grads, tensor, tensorGrad, engine);
                if (DifferentiableOps.IsGradientRequired(source)) DifferentiableOps.AccumulateGrad(grads, source, sourceGrad, engine);
                return;
            }
        }

        bool needTensor = DifferentiableOps.IsGradientRequired(tensor);
        bool needSource = DifferentiableOps.IsGradientRequired(source);
        var gradTensor = needTensor ? TensorPool<T>.RentZeroed(shape) : null;
        var gradSource = needSource ? TensorPool<T>.RentZeroed(source._shape) : null;

        // Destination contribution.
        for (int i = 0; gradTensor is not null && i < dstLen; i++)
        {
            if (!selfParticipates[i]) continue;
            double g = numOps.ToDouble(gradOutput[i]);
            double contrib = mode switch
            {
                ScatterReduceMode.Sum => g,
                ScatterReduceMode.Mean => counts[i] > 0 ? g / counts[i] : 0.0,
                ScatterReduceMode.Prod => g * ProductOfOthers(numOps.ToDouble(tensor[i]), prodNonZero[i], zeroCount[i]),
                _ => winner[i] == -1 ? g : 0.0,
            };
            gradTensor[i] = numOps.FromDouble(contrib);
        }

        // Source contributions.
        for (int outer = 0; gradSource is not null && outer < outerSize; outer++)
        {
            int outerBase = outer * dstAxis * innerSize;
            for (int i = 0; i < srcAxis; i++)
            {
                int srcBase = outer * srcAxis * innerSize + i * innerSize;
                for (int inner = 0; inner < innerSize; inner++)
                {
                    int flatSrc = srcBase + inner;
                    int target = idxData[flatSrc];
                    if (target < 0 || target >= dstAxis) continue;
                    int dstPos = outerBase + target * innerSize + inner;
                    double g = numOps.ToDouble(gradOutput[dstPos]);
                    double s = numOps.ToDouble(source[flatSrc]);
                    double contrib = mode switch
                    {
                        ScatterReduceMode.Sum => g,
                        ScatterReduceMode.Mean => counts[dstPos] > 0 ? g / counts[dstPos] : 0.0,
                        ScatterReduceMode.Prod => g * ProductOfOthers(s, prodNonZero[dstPos], zeroCount[dstPos]),
                        _ => winner[dstPos] == flatSrc ? g : 0.0,
                    };
                    // Several source elements can target the same slot, so ACCUMULATE.
                    gradSource[flatSrc] = numOps.Add(gradSource[flatSrc], numOps.FromDouble(contrib));
                }
            }
        }

        if (gradTensor is not null) DifferentiableOps.AccumulateGrad(grads, tensor, gradTensor, engine);
        if (gradSource is not null) DifferentiableOps.AccumulateGrad(grads, source, gradSource, engine);
    }

    // The create-graph path of ScatterReduceBackward, kept out of it so its first-order path allocates no closure.
    private static bool ScatterReduceBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int dim,
            int[] idxData,
            ScatterReduceMode mode,
            bool includeSelf)
        => TryJointlyLinearBackward("ScatterReduceBackward", ScatterReduceBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, xs) => e.TensorScatterReduce(xs[0], dim, new Tensor<int>((int[])idxData.Clone(), (int[])inputs[1]._shape.Clone()),
                xs[1], mode, includeSelf));

    /// <summary>
    /// Product of every factor in a slot EXCEPT <paramref name="factor"/>, derived from the slot's
    /// non-zero product and zero count so that a zero factor never causes a division by zero.
    /// </summary>
    private static double ProductOfOthers(double factor, double prodNonZero, int zeroCount)
    {
        if (factor == 0.0)
            return zeroCount == 1 ? prodNonZero : 0.0;   // the only zero -> others' product; more zeros -> 0
        return zeroCount == 0 ? prodNonZero / factor : 0.0;
    }

    // The gradients of a write over [start, start + length) of one axis: the written source gets that range, and the
    // tensor it was written into keeps everything else.
    private static (Tensor<T> Tensor, Tensor<T> Source) SplitWrittenRange(
        Tensor<T> gradOutput, int[] shape, int[] sourceShape, int dim, int start, int length)
    {
        int outer = 1, inner = 1;
        for (int k = 0; k < dim; k++) outer *= shape[k];
        for (int k = dim + 1; k < shape.Length; k++) inner *= shape[k];
        int[] full = { shape[dim] * inner, 1 }, range = { outer, length * inner };

        var gradTensor = TensorPool<T>.RentZeroed(shape);
        var gradSource = TensorPool<T>.RentZeroed(sourceShape);
        using var gradLease = gradOutput.LeaseReadRealized();
        var grad = ReadOnlyKernelArray.Of(gradLease.Memory);
        using var tensorLease = gradTensor.LeaseArray();
        using var sourceLease = gradSource.LeaseArray();
        Array.Copy(grad, 0, tensorLease.Array, 0, gradOutput.Length);
        StridedCopy.Fill(MathHelper.GetNumericOperations<T>().Zero, tensorLease.Array, start * inner, full, range);
        StridedCopy.Copy(grad, start * inner, full, sourceLease.Array, 0, new[] { length * inner, 1 }, range);
        return (gradTensor, gradSource);
    }

    // The gradients of a write to single flat positions. A write that adds passes the whole gradient on to both; one that
    // replaces takes it from the tensor, and of several writes to one position only the last gets it.
    private static (Tensor<T> Tensor, Tensor<T> Source) SplitWrittenPositions(
        Tensor<T> gradOutput, int[] shape, int[] sourceShape, int[] positions, bool accumulate)
    {
        var gradTensor = TensorPool<T>.RentZeroed(shape);
        var gradSource = TensorPool<T>.RentZeroed(sourceShape);
        using var gradLease = gradOutput.LeaseReadRealized();
        var grad = ReadOnlyKernelArray.Of(gradLease.Memory);
        using var tensorLease = gradTensor.LeaseArray();
        using var sourceLease = gradSource.LeaseArray();
        T[] toTensor = tensorLease.Array, toSource = sourceLease.Array;
        Array.Copy(grad, 0, toTensor, 0, gradOutput.Length);
        if (accumulate)
        {
            for (int i = 0; i < positions.Length; i++) toSource[i] = grad[positions[i]];
            return (gradTensor, gradSource);
        }

        T zero = MathHelper.GetNumericOperations<T>().Zero;
        var taken = System.Buffers.ArrayPool<bool>.Shared.Rent(gradOutput.Length);
        Array.Clear(taken, 0, gradOutput.Length);
        for (int i = positions.Length - 1; i >= 0; i--)
        {
            int position = positions[i];
            toSource[i] = taken[position] ? zero : grad[position];
            toTensor[position] = zero;
            taken[position] = true;
        }

        System.Buffers.ArrayPool<bool>.Shared.Return(taken);
        return (gradTensor, gradSource);
    }

    /// <summary>
    /// SelectScatter backward: the output is the destination tensor with ONE slice along
    /// <c>dim</c> replaced by <c>source</c>.
    /// </summary>
    /// <remarks>
    /// An overwrite splits the gradient cleanly: the overwritten positions came entirely from
    /// <c>source</c>, so the destination gets the incoming gradient with those positions ZEROED, and
    /// <c>source</c> gets exactly them. Forgetting to zero would double-count the overwritten region.
    /// </remarks>
    internal static void SelectScatterBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        RequireSavedState(nameof(SelectScatterBackward), savedState, 2);
        int dim = SavedInt(nameof(SelectScatterBackward), savedState, 0, "dim");
        int index = SavedInt(nameof(SelectScatterBackward), savedState, 1, "index");
        if (CreatesGraph && SelectScatterBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, dim, index))
            return;

        var tensor = inputs[0];
        var source = inputs[1];
        var shape = tensor._shape;
        var (gradTensor, gradSource) = SplitWrittenRange(gradOutput, shape, source._shape, dim, index, 1);

        if (DifferentiableOps.IsGradientRequired(tensor)) DifferentiableOps.AccumulateGrad(grads, tensor, gradTensor, engine);
        if (DifferentiableOps.IsGradientRequired(source)) DifferentiableOps.AccumulateGrad(grads, source, gradSource, engine);
    }

    // The create-graph path of SelectScatterBackward, kept out of it so its first-order path allocates no closure.
    private static bool SelectScatterBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int dim,
            int index)
        => TryJointlyLinearBackward("SelectScatterBackward", SelectScatterBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, xs) => e.TensorSelectScatter(xs[0], xs[1], dim, index));

    /// <summary>
    /// SliceScatter backward: as <see cref="SelectScatterBackward"/> but over a
    /// <c>[start, start+length)</c> range along <c>dim</c>.
    /// </summary>
    internal static void SliceScatterBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        RequireSavedState(nameof(SliceScatterBackward), savedState, 3);
        int dim = SavedInt(nameof(SliceScatterBackward), savedState, 0, "dim");
        int start = SavedInt(nameof(SliceScatterBackward), savedState, 1, "start");
        int length = SavedInt(nameof(SliceScatterBackward), savedState, 2, "length");
        if (CreatesGraph && SliceScatterBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, dim, start, length))
            return;

        var tensor = inputs[0];
        var source = inputs[1];
        var shape = tensor._shape;
        var (gradTensor, gradSource) = SplitWrittenRange(gradOutput, shape, source._shape, dim, start, length);

        if (DifferentiableOps.IsGradientRequired(tensor)) DifferentiableOps.AccumulateGrad(grads, tensor, gradTensor, engine);
        if (DifferentiableOps.IsGradientRequired(source)) DifferentiableOps.AccumulateGrad(grads, source, gradSource, engine);
    }

    // The create-graph path of SliceScatterBackward, kept out of it so its first-order path allocates no closure.
    private static bool SliceScatterBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int dim,
            int start,
            int length)
        => TryJointlyLinearBackward("SliceScatterBackward", SliceScatterBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, xs) => e.TensorSliceScatter(xs[0], xs[1], dim, start, length));

    /// <summary>
    /// IndexPut backward: advanced multi-axis indexing, <c>tensor[i0, i1, …] = source</c> (or
    /// <c>+=</c> when accumulating).
    /// </summary>
    /// <remarks>
    /// The forward's resolved flat positions are saved, so this does not re-derive strides. The two
    /// modes differ fundamentally: ACCUMULATE adds to the existing value, so the destination keeps its
    /// full gradient everywhere; OVERWRITE replaces it, so written positions lose theirs — and among
    /// duplicate writes to one position only the LAST survives, exactly as in
    /// <see cref="PutBackward"/>.
    /// </remarks>
    internal static void IndexPutBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        RequireSavedState(nameof(IndexPutBackward), savedState, 2);
        var positions = savedState[0] as int[]
            ?? throw new ArgumentException(
                $"{nameof(IndexPutBackward)}: savedState[0] (positions) must be an int[].", nameof(savedState));
        bool accumulate = SavedBool(nameof(IndexPutBackward), savedState, 1, "accumulate");

        var tensor = inputs[0];
        var source = inputs[1];
        if (CreatesGraph)
        {
            // The same routing as recorded sparse maps: the destination keeps every position (accumulate) or the
            // unwritten ones (overwrite); each source element reads its written position (the last writer only, on
            // an overwrite).
            var lastWriter = new Dictionary<int, int>(positions.Length);
            for (int i = 0; i < positions.Length; i++) lastWriter[positions[i]] = i;
            var keep = new List<int>(tensor.Length);
            for (int i = 0; i < tensor.Length; i++)
                if (accumulate || !lastWriter.ContainsKey(i)) keep.Add(i);
            var srcTo = new List<int>(positions.Length);
            var srcFrom = new List<int>(positions.Length);
            for (int i = 0; i < positions.Length; i++)
                if (accumulate || lastWriter[positions[i]] == i) { srcTo.Add(i); srcFrom.Add(positions[i]); }
            var kept = keep.ToArray();
            if (DifferentiableOps.IsGradientRequired(tensor)) DifferentiableOps.AccumulateGrad(grads, tensor, SparseMap(gradOutput, (int[])tensor._shape.Clone(), kept, kept, null), engine);
            if (DifferentiableOps.IsGradientRequired(source)) DifferentiableOps.AccumulateGrad(grads, source,
                SparseMap(gradOutput, (int[])source._shape.Clone(), srcTo.ToArray(), srcFrom.ToArray(), null), engine);
            return;
        }

        var (gradTensor, gradSource) = SplitWrittenPositions(gradOutput, tensor._shape, source._shape, positions, accumulate);

        if (DifferentiableOps.IsGradientRequired(tensor)) DifferentiableOps.AccumulateGrad(grads, tensor, gradTensor, engine);
        if (DifferentiableOps.IsGradientRequired(source)) DifferentiableOps.AccumulateGrad(grads, source, gradSource, engine);
    }

    /// <summary>
    /// Put backward: flat-indexed overwrite, <c>tensor[indices] = source</c>.
    /// </summary>
    /// <remarks>
    /// DUPLICATE indices matter. The forward writes in order, so the LAST write to a position wins and
    /// only that source element influenced the output — earlier writers to the same position were
    /// overwritten and must receive 0. Handing every duplicate the same gradient would invent
    /// gradient for values the forward discarded.
    /// </remarks>
    internal static void PutBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        RequireSavedState(nameof(PutBackward), savedState, 1);
        var indices = savedState[0] as int[]
            ?? throw new ArgumentException(
                $"{nameof(PutBackward)}: savedState[0] (indices) must be an int[].", nameof(savedState));
        if (CreatesGraph && PutBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, indices))
            return;

        var tensor = inputs[0];
        var source = inputs[1];
        var (gradTensor, gradSource) = SplitWrittenPositions(gradOutput, tensor._shape, source._shape, indices, accumulate: false);

        if (DifferentiableOps.IsGradientRequired(tensor)) DifferentiableOps.AccumulateGrad(grads, tensor, gradTensor, engine);
        if (DifferentiableOps.IsGradientRequired(source)) DifferentiableOps.AccumulateGrad(grads, source, gradSource, engine);
    }

    // The create-graph path of PutBackward, kept out of it so its first-order path allocates no closure.
    private static bool PutBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int[] indices)
        => TryJointlyLinearBackward("PutBackward", PutBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, xs) => e.TensorPut(xs[0], new Tensor<int>((int[])indices.Clone(), new[] { indices.Length }), xs[1]));

    /// <summary>
    /// BlockDiag backward: each input matrix is copied verbatim into its own diagonal block, so its
    /// gradient is exactly that block of the incoming gradient.
    /// </summary>
    /// <remarks>
    /// Row and column offsets advance together, matching the forward's placement. The off-block zeros
    /// of the output are constants and contribute nothing.
    /// </remarks>
    internal static void BlockDiagBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TryJointlyLinearBackward("BlockDiagBackward", BlockDiagBackward, gradOutput, inputs, output, savedState, engine, grads,
                (e, xs) => e.TensorBlockDiag(xs)))
            return;
        int totalCols = output._shape[1];
        int rowOffset = 0, colOffset = 0;
        using var gradDataLease = gradOutput.LeaseReadRealized();
        var gradData = ReadOnlyKernelArray.Of(gradDataLease.Memory);
        foreach (var m in inputs)
        {
            int r = m._shape[0], c = m._shape[1];
            var gradM = TensorPool<T>.RentZeroed(m._shape);
            using (var gradLease = gradM.LeaseArray())
                StridedCopy.Copy(gradData, rowOffset * totalCols + colOffset, new[] { totalCols, 1 },
                    gradLease.Array, 0, new[] { c, 1 }, new[] { r, c });
            DifferentiableOps.AccumulateGrad(grads, m, gradM, engine);
            rowOffset += r;
            colOffset += c;
        }
    }

    /// <summary>
    /// CartesianProd backward: output[row, k] is a copy of inputs[k][idx_k(row)], so each input element
    /// accumulates the gradient of every output row that read it.
    /// </summary>
    /// <remarks>
    /// Each input value is reused across many rows (total / size_k of them), so this is a scatter-add,
    /// not a reshape — walking the same row-major multi-index the forward walks keeps the mapping
    /// identical.
    /// </remarks>
    internal static void CartesianProdBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TryJointlyLinearBackward("CartesianProdBackward", CartesianProdBackward, gradOutput, inputs, output, savedState, engine, grads,
                (e, xs) => e.TensorCartesianProd(xs)))
            return;
        var numOps = MathHelper.GetNumericOperations<T>();
        int d = inputs.Length;
        var sizes = new int[d];
        int total = 1;
        for (int k = 0; k < d; k++) { sizes[k] = inputs[k]._shape[0]; total *= sizes[k]; }

        var gradIn = new Tensor<T>[d];
        for (int k = 0; k < d; k++) gradIn[k] = TensorPool<T>.RentZeroed(inputs[k]._shape);

        var idx = new int[d];
        for (int row = 0; row < total; row++)
        {
            for (int k = 0; k < d; k++)
            {
                int j = idx[k];
                gradIn[k][j] = numOps.Add(gradIn[k][j], gradOutput[row * d + k]);
            }
            for (int k = d - 1; k >= 0; k--)
            {
                idx[k]++;
                if (idx[k] < sizes[k]) break;
                idx[k] = 0;
            }
        }

        for (int k = 0; k < d; k++)
            DifferentiableOps.AccumulateGrad(grads, inputs[k], gradIn[k], engine);
    }

    /// <summary>
    /// NextAfter backward: gradient passes straight through to <c>a</c>; <c>b</c> gets zero.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <c>nextafter(a, b)</c> returns the representable value one ULP from <c>a</c> in the direction of
    /// <c>b</c>. As a real-valued function of <c>a</c> it is a staircase, so its pointwise derivative is
    /// 0 almost everywhere — but every step is a single ULP, so at any measurable scale it IS the
    /// identity, and central finite differences at h=1e-6 measure exactly 1. A 0 gradient would make
    /// the op a gradient sink that permanently disagrees with finite differences, so the tape treats it
    /// as an identity-plus-1-ULP pass-through.
    /// </para>
    /// <para>
    /// <c>b</c> only selects the DIRECTION of the step. Its influence is piecewise constant (changing b
    /// changes nothing until it crosses a, which flips the step's sign), so its derivative is genuinely
    /// 0 — recorded explicitly rather than omitted, so callers requesting a gradient for b receive a
    /// defined zero instead of a missing entry.
    /// </para>
    /// </remarks>
    internal static void NextAfterBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var a = inputs[0];
        var b = inputs[1];
        if (DifferentiableOps.IsGradientRequired(a))
            DifferentiableOps.AccumulateGrad(grads, a, gradOutput, engine);
        if (DifferentiableOps.IsGradientRequired(b))
            DifferentiableOps.AccumulateGrad(grads, b, TensorPool<T>.RentZeroed(b._shape), engine);
    }

    /// <summary>
    /// Per-term derivative of a p-norm distance with respect to one coordinate of the FIRST operand.
    /// </summary>
    /// <remarks>
    /// <para>
    /// For dist = (Σ|d_k|^p)^(1/p), the chain rule gives
    /// d dist / d a_k = |d_k|^(p−1) · sign(d_k) · dist^(1−p).
    /// </para>
    /// <para>
    /// At dist = 0 every coordinate coincides and the p-norm has a kink, so there is no derivative —
    /// only a subgradient set containing 0. Returns 0 there, matching PyTorch. Individual zero
    /// coordinates with p &gt; 1 already fall out to 0 via |0|^(p−1); the explicit guard also keeps
    /// p &lt; 1 from producing an infinity.
    /// </para>
    /// </remarks>
    private static double PNormTermGrad(double diff, double dist, double p)
    {
        if (dist == 0.0) return 0.0;          // kink: choose the 0 subgradient
        if (diff == 0.0) return 0.0;
        var order = CpuEngine.ClassifyNormOrder(p);
        if (order == CpuEngine.NormOrder.Count) return 0.0;   // a count of differing coordinates is piecewise constant
        // The max-norm moves with the coordinates that attain the maximum (torch: sign(diff) where |diff| == dist).
        // Only a float tensor's forward rounds |a - b| to float (exactly the float of this double difference), so
        // only then is the comparison at float precision; any other T compares the differences exactly.
        if (order == CpuEngine.NormOrder.Max)
        {
            double absDiff = Math.Abs(diff);
            bool attains = absDiff == dist || (typeof(T) == typeof(float) && (float)absDiff == (float)dist);
            return attains ? (diff > 0 ? 1.0 : -1.0) : 0.0;
        }
        if (order == CpuEngine.NormOrder.Euclidean) return diff / dist;     // |d|·sign(d)·dist^-1 == d/dist
        if (order == CpuEngine.NormOrder.Manhattan) return diff > 0 ? 1.0 : -1.0;
        double mag = Math.Pow(Math.Abs(diff), p - 1.0) * Math.Pow(dist, 1.0 - p);
        return diff > 0 ? mag : -mag;
    }

    /// <summary>
    /// PDist backward: pairwise p-norm over the n rows of an [n, d] input, output ordered
    /// (0,1),(0,2),… like torch.pdist. Row i and row j receive equal and opposite gradient.
    /// </summary>
    internal static void PDistBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        RequireSavedState(nameof(PDistBackward), savedState, 1);
        var numOps = MathHelper.GetNumericOperations<T>();
        double p = savedState[0] is double pv
            ? pv
            : throw new ArgumentException(
                $"{nameof(PDistBackward)}: savedState[0] (p) must be a double.", nameof(savedState));
        if (TrySecondOrderPDist(gradOutput, inputs, engine, grads, p)) return;

        var input = inputs[0];
        int n = input._shape[0], d = input._shape[1];
        var gradIn = TensorPool<T>.RentZeroed(input._shape);

        int cursor = 0;
        for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
        {
            double dist = numOps.ToDouble(output[cursor]);
            double g = numOps.ToDouble(gradOutput[cursor]);
            cursor++;
            if (g == 0.0) continue;
            for (int k = 0; k < d; k++)
            {
                double diff = numOps.ToDouble(input[i * d + k]) - numOps.ToDouble(input[j * d + k]);
                double s = g * PNormTermGrad(diff, dist, p);
                if (s == 0.0) continue;
                gradIn[i * d + k] = numOps.Add(gradIn[i * d + k], numOps.FromDouble(s));
                gradIn[j * d + k] = numOps.Subtract(gradIn[j * d + k], numOps.FromDouble(s));
            }
        }

        DifferentiableOps.AccumulateGrad(grads, input, gradIn, engine);
    }

    /// <summary>
    /// CDist backward: output[i, j] = ‖x1[i] − x2[j]‖_p, so x1[i] and x2[j] receive equal and
    /// opposite gradient, each accumulated over the whole opposing set.
    /// </summary>
    internal static void CDistBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        RequireSavedState(nameof(CDistBackward), savedState, 1);
        var numOps = MathHelper.GetNumericOperations<T>();
        double p = savedState[0] is double pv
            ? pv
            : throw new ArgumentException(
                $"{nameof(CDistBackward)}: savedState[0] (p) must be a double.", nameof(savedState));
        if (TrySecondOrderCDist(gradOutput, inputs, output, engine, grads, p)) return;

        var x1 = inputs[0];
        var x2 = inputs[1];
        int m = x1._shape[x1.Rank - 2], n = x2._shape[x2.Rank - 2], d = x1._shape[x1.Rank - 1];
        CpuEngine.CDistBatchLayout(x1._shape, x2._shape, out var base1, out var base2);
        var gradX1 = TensorPool<T>.RentZeroed(x1._shape);
        var gradX2 = TensorPool<T>.RentZeroed(x2._shape);
        var a = x1.ReadFlattened().Span;
        var b = x2.ReadFlattened().Span;
        var dist = output.ReadFlattened().Span;
        var go = gradOutput.ReadFlattened().Span;

        // A broadcast batch maps several output matrices to one input matrix, whose gradient sums over them.
        for (int bi = 0; bi < base1.Length; bi++)
        {
            int o1 = base1[bi] * m * d, o2 = base2[bi] * n * d, oo = bi * m * n;
            for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                double g = numOps.ToDouble(go[oo + i * n + j]);
                if (g == 0.0) continue;
                double dd = numOps.ToDouble(dist[oo + i * n + j]);
                for (int k = 0; k < d; k++)
                {
                    int ia = o1 + i * d + k, ib = o2 + j * d + k;
                    double diff = numOps.ToDouble(a[ia]) - numOps.ToDouble(b[ib]);
                    double s = g * PNormTermGrad(diff, dd, p);
                    if (s == 0.0) continue;
                    gradX1[ia] = numOps.Add(gradX1[ia], numOps.FromDouble(s));
                    gradX2[ib] = numOps.Subtract(gradX2[ib], numOps.FromDouble(s));
                }
            }
        }

        if (DifferentiableOps.IsGradientRequired(x1)) DifferentiableOps.AccumulateGrad(grads, x1, gradX1, engine);
        if (DifferentiableOps.IsGradientRequired(x2)) DifferentiableOps.AccumulateGrad(grads, x2, gradX2, engine);
    }

    /// <summary>
    /// Backward for the DIM-AWARE <c>TensorCosineSimilarity(x1, x2, dim, eps)</c>, which reduces one
    /// axis and returns a tensor.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Deliberately separate from <see cref="CosineSimilarityBackward"/>: that one serves
    /// <c>TensorCosineSimilarityLoss</c>, a whole-tensor SCALAR loss, so it reads
    /// <c>gradOutput[0]</c> and sums over every element. Reusing it here would be wrong for any input
    /// with more than one similarity slice, and it also hardcodes eps = 1e-8 instead of honouring the
    /// caller's value.
    /// </para>
    /// <para>
    /// With na = ‖a‖, nb = ‖b‖ and cos = dot / (max(na,eps) · max(nb,eps)):
    /// </para>
    /// <para>
    /// d cos/d a_i = [ b_i − cos·(nb/na)·a_i ] / (na·nb),  and symmetrically for b.
    /// </para>
    /// <para>
    /// When a norm is below eps the forward's max() pins that factor to the constant eps, so it no
    /// longer depends on the input and the self-normalising term vanishes: d cos/d a_i = b_i/(eps·nbEff).
    /// Both clamp branches are handled explicitly so this is the exact derivative of the forward as
    /// written, not of the idealised unclamped formula.
    /// </para>
    /// </remarks>
    internal static void CosineSimilarityDimBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        RequireSavedState(nameof(CosineSimilarityDimBackward), savedState, 2);
        var numOps = MathHelper.GetNumericOperations<T>();
        int dim = SavedInt(nameof(CosineSimilarityDimBackward), savedState, 0, "dim");
        double eps = savedState[1] is double e
            ? e
            : throw new ArgumentException(
                $"{nameof(CosineSimilarityDimBackward)}: savedState[1] (eps) must be a double.", nameof(savedState));
        if (TrySecondOrderCosineSimilarityDim(gradOutput, inputs, engine, grads, dim, eps)) return;

        var a = inputs[0];
        var b = inputs[1];
        var shape = a._shape;
        int rank = shape.Length;

        var gradA = TensorPool<T>.RentZeroed(shape);
        var gradB = TensorPool<T>.RentZeroed(shape);

        int outerSize = 1; for (int k = 0; k < dim; k++) outerSize *= shape[k];
        int innerSize = 1; for (int k = dim + 1; k < rank; k++) innerSize *= shape[k];
        int axisLen = shape[dim];

        int resCursor = 0;
        for (int outer = 0; outer < outerSize; outer++)
        for (int inner = 0; inner < innerSize; inner++)
        {
            double dot = 0, sumAA = 0, sumBB = 0;
            for (int i = 0; i < axisLen; i++)
            {
                int pos = outer * axisLen * innerSize + i * innerSize + inner;
                double av = numOps.ToDouble(a[pos]);
                double bv = numOps.ToDouble(b[pos]);
                dot += av * bv;
                sumAA += av * av;
                sumBB += bv * bv;
            }
            double na = Math.Sqrt(sumAA);
            double nb = Math.Sqrt(sumBB);
            // Mirror the forward's max(norm, eps) clamp exactly.
            bool aClamped = !(na > eps);
            bool bClamped = !(nb > eps);
            double naEff = aClamped ? eps : na;
            double nbEff = bClamped ? eps : nb;
            double denom = naEff * nbEff;
            double cos = dot / denom;
            double g = numOps.ToDouble(gradOutput[resCursor++]);

            for (int i = 0; i < axisLen; i++)
            {
                int pos = outer * axisLen * innerSize + i * innerSize + inner;
                double av = numOps.ToDouble(a[pos]);
                double bv = numOps.ToDouble(b[pos]);

                // d cos/d a_i: the self-normalising term exists only while na is unclamped.
                double dA = bv / denom;
                if (!aClamped) dA -= cos * av / (na * na);
                double dB = av / denom;
                if (!bClamped) dB -= cos * bv / (nb * nb);

                gradA[pos] = numOps.Add(gradA[pos], numOps.FromDouble(g * dA));
                gradB[pos] = numOps.Add(gradB[pos], numOps.FromDouble(g * dB));
            }
        }

        if (DifferentiableOps.IsGradientRequired(a)) DifferentiableOps.AccumulateGrad(grads, a, gradA, engine);
        if (DifferentiableOps.IsGradientRequired(b)) DifferentiableOps.AccumulateGrad(grads, b, gradB, engine);
    }

    internal static void CosineSimilarityBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TrySecondOrderCosineSimilarityLoss(gradOutput, inputs, engine, grads)) return;
        var numOps = MathHelper.GetNumericOperations<T>();
        var a = inputs[0];
        var b = inputs[1];
        double g = numOps.ToDouble(gradOutput[0]);

        // Compute norms and dot product using engine ops
        var aa = engine.TensorMultiply(a, a);
        var bb = engine.TensorMultiply(b, b);
        var ab = engine.TensorMultiply(a, b);
        double aNormSq = numOps.ToDouble(engine.TensorSum(aa));
        double bNormSq = numOps.ToDouble(engine.TensorSum(bb));
        double dot = numOps.ToDouble(engine.TensorSum(ab));
        double eps = 1e-8;
        double normProd = Math.Sqrt(aNormSq + eps) * Math.Sqrt(bNormSq + eps);
        double cosim = dot / normProd;

        // gradA = g * (b / normProd - a * cosim / (||a||^2 + eps))
        var bScaled = engine.TensorMultiplyScalar(b, numOps.FromDouble(g / normProd));
        var aScaled = engine.TensorMultiplyScalar(a, numOps.FromDouble(g * cosim / (aNormSq + eps)));
        var gradA = engine.TensorSubtract(bScaled, aScaled);
        // gradB = g * (a / normProd - b * cosim / (||b||^2 + eps))
        var aScaled2 = engine.TensorMultiplyScalar(a, numOps.FromDouble(g / normProd));
        var bScaled2 = engine.TensorMultiplyScalar(b, numOps.FromDouble(g * cosim / (bNormSq + eps)));
        var gradB = engine.TensorSubtract(aScaled2, bScaled2);
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradA, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradB, engine);
    }

    /// <summary>Reciprocal backward: d(1/x)/dx = -1/x^2</summary>
    internal static void ReciprocalBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // Under create-graph: -g ⊙ y² from recorded ops.
        var grad = CreatesGraph
            ? engine.TensorNegate(engine.TensorMultiply(gradOutput, engine.TensorMultiply(output, output)))
            : engine.ReciprocalBackward(gradOutput, output);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>Sign backward: zero gradient (piecewise constant)</summary>
    internal static void SignBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // Sign has zero gradient everywhere, so adding zero to a gradient already written this step is a no-op. A
        // compiled step's map also holds the previous step's buffers, cleared only by their first write; one whose
        // only contribution is this Sign must still take the zero, or it keeps last step's values.
        if (grads.TryGetValue(inputs[0], out var existing) && DifferentiableOps.IsWrittenThisStep(existing)) return;

        // The input still needs an (all-zero) entry, as PyTorch's sign backward returns zeros_like. On a GPU engine
        // it is filled on the device: a host zero tensor had to be uploaded, and inside a captured training step that
        // upload aborted CUDA graph capture (the cross-entropy loss's supervised-row count goes through Sign). It is a
        // fill, not upstream * 0, which is NaN for an infinite or NaN upstream element where the gradient is 0.
        var zero = engine.TryGet<DirectGpuTensorEngine>(out var gpu) && gpu.SupportsGpu
            && gpu.TryResidentZeros<T>(inputs[0]._shape, out var resident)
            ? resident
            : TensorPool<T>.RentZeroed(inputs[0]._shape);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], zero, engine);
    }

    /// <summary>Floor/Ceil/Round backward: straight-through estimator (pass gradient through)</summary>
    internal static void StraightThroughBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        DifferentiableOps.AccumulateGrad(grads, inputs[0], gradOutput, engine);
    }

    /// <summary>Mish backward: d/dx[x*tanh(softplus(x))]</summary>
    internal static void MishBackwardFull(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var grad = engine.MishBackward(gradOutput, inputs[0]);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // ──────────────────────────────────────────────────────────────
    // Missing Phase 1 ops
    // ──────────────────────────────────────────────────────────────

    /// <summary>Stack backward: split gradient along the stacked axis</summary>
    internal static void StackBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int axis = (int)savedState[0];
        int numTensors = inputs.Length;
        // Split gradOutput along the stacked axis
        int sliceSize = gradOutput.Shape[axis] / numTensors;
        for (int i = 0; i < numTensors; i++)
        {
            // Slice along axis, then squeeze the axis dimension
            var sliced = gradOutput.Slice(axis, i * sliceSize, (i + 1) * sliceSize);
            var squeezed = engine.TensorSqueeze(sliced, axis);
            DifferentiableOps.AccumulateGrad(grads, inputs[i], squeezed, engine);
        }
    }

    /// <summary>Var backward: d(var(x))/dx_i = 2*(x_i - mean) / n</summary>
    internal static void VarBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TryFullVarianceComposite(gradOutput, inputs, engine, grads, std: false)) return;
        // Compute mean via engine (GPU-resident)
        var mean = engine.TensorMeanDiff(inputs[0]);
        var grad = engine.VarBackward(gradOutput, inputs[0], mean, Array.Empty<int>());
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>Std backward: d(std(x))/dx_i = (x_i - mean) / (n * std)</summary>
    internal static void StdBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TryFullVarianceComposite(gradOutput, inputs, engine, grads, std: true)) return;
        var mean = engine.TensorMeanDiff(inputs[0]);
        var grad = engine.StdBackward(gradOutput, inputs[0], mean, output, Array.Empty<int>());
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>Square backward: d(x^2)/dx = 2*x</summary>
    internal static void SquareBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var two = numOps.FromDouble(2.0);
        var scaled = engine.TensorMultiplyScalar(inputs[0], two);
        var grad = engine.TensorMultiply(gradOutput, scaled);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>LogSumExp backward: d(log(sum(exp(x))))/dx_i = exp(x_i) / sum(exp(x)) = softmax(x)_i</summary>
    internal static void LogSumExpBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // dx = gradOutput * exp(x - lse) = gradOutput * softmax(x)
        var shifted = engine.TensorSubtract(inputs[0], output);
        var softmax = engine.TensorExp(shifted);
        var grad = engine.TensorMultiply(gradOutput, softmax);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>Norm backward: d(||x||)/dx_i = x_i / ||x||</summary>
    internal static void NormBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // dx = gradOutput * x / norm.
        //
        // The AXIS overload records its axis in savedState[0], but this backward used to ignore it and
        // broadcast the reduced tensors directly against the input. Broadcasting aligns from the RIGHT, so
        // TensorNorm(x[4,32], axis:1) produced output [4] and then threw
        // "shapes [4] and [4,32] cannot be broadcast" — every axis norm crashed on its backward pass.
        // Only the global overload (which records NO savedState and yields a scalar) ever worked.
        //
        // Restoring the reduced axis as a size-1 dimension makes the broadcast align correctly: [4,1]
        // against [4,32]. keepDims:true already has that shape, so the reshape is a no-op there.
        var numOps = MathHelper.GetNumericOperations<T>();

        var reducedGrad = gradOutput;
        var reducedNorm = output;
        if (savedState is { Length: > 0 } && savedState[0] is int axis)
        {
            var inShape = inputs[0]._shape;
            int rank = inShape.Length;
            int ax = axis < 0 ? rank + axis : axis;
            if (ax >= 0 && ax < rank)
            {
                var keepShape = new int[rank];
                for (int d = 0; d < rank; d++) keepShape[d] = d == ax ? 1 : inShape[d];

                // Guard the reshape: it is only valid when the reduced tensor holds exactly the elements
                // the keep-dims shape describes. A mismatch means the recording and the forward disagree,
                // which should surface as the original broadcast error rather than a silent reinterpretation.
                long keepCount = 1;
                for (int d = 0; d < rank; d++) keepCount *= keepShape[d];
                if (reducedGrad.Length == keepCount && reducedNorm.Length == keepCount)
                {
                    reducedGrad = engine.Reshape(reducedGrad, keepShape);
                    reducedNorm = engine.Reshape(reducedNorm, keepShape);
                }
            }
        }

        var scaledInput = engine.TensorMultiply(reducedGrad, inputs[0]);
        var normClamped = engine.TensorClamp(reducedNorm, numOps.FromDouble(1e-12), numOps.FromDouble(1e30));
        var grad = engine.TensorDivide(scaledInput, normClamped);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>AdaptiveMaxPool2D backward: route gradient to argmax positions</summary>
    internal static void AdaptiveMaxPool2DBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // Argmax indices are flat offsets — scatter gradient to those positions
        var numOps = MathHelper.GetNumericOperations<T>();
        int[] argmax = (int[])savedState[0];
        if (CreatesGraph)
        {
            DifferentiableOps.AccumulateGrad(grads, inputs[0], ArgmaxScatterRecorded(gradOutput, inputs[0]._shape, argmax), engine);
            return;
        }
        var inputGrad = TensorPool<T>.RentZeroed(inputs[0]._shape);
        using var gradDataLease = gradOutput.LeaseReadMemory();
        var gradData = ReadOnlyKernelArray.Of(gradDataLease.Memory);
        using var resultDataLease = inputGrad.LeaseArray();
        var resultData = resultDataLease.Array;
        for (int i = 0; i < argmax.Length; i++)
        {
            int idx = argmax[i];
            if (idx >= 0 && idx < inputGrad.Length)
                resultData[idx] = numOps.Add(resultData[idx], gradData[i]);
        }
        DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGrad, engine);
    }

    /// <summary>Where backward: gradient flows through the selected branch.
    /// Accepts the condition mask as a Tensor&lt;T&gt;, a bool[] (legacy
    /// in-process callers), or a byte[] (0/1-encoded — the only of the three
    /// that round-trips through SavedStateSerializer for tape checkpointing).
    /// </summary>
    /// <summary>
    /// ClampTensor backward: the output equals exactly one of {tensor, min, max} per element, so the
    /// incoming gradient is routed wholly to whichever operand supplied that element.
    /// </summary>
    /// <remarks>
    /// Re-derives the clamp decision using the same comparison ORDER as the forward
    /// (CpuEngine.TensorClampTensor): min is applied first, then max, so a max bound that lies below
    /// the min bound wins. Gradient for a broadcast bound is SUM-reduced over every element that read
    /// the same bound entry, which is the correct adjoint of the broadcast.
    /// </remarks>
    internal static void ClampTensorBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        RequireSavedState(nameof(ClampTensorBackward), savedState, 5);
        bool hasMin = SavedBool(nameof(ClampTensorBackward), savedState, 0, "hasMin");
        bool hasMax = SavedBool(nameof(ClampTensorBackward), savedState, 1, "hasMax");
        // minStrides/maxStrides stay `as` — the recorder writes null for an absent bound by design.
        var minStrides = savedState[2] as int[];
        var maxStrides = savedState[3] as int[];
        var shape = SavedIntArray(nameof(ClampTensorBackward), savedState, 4, "shape");

        var tensor = inputs[0];
        // Bounds occupy the following slots in the order (min, max), skipping absent ones.
        var min = hasMin ? inputs[1] : null;
        var max = hasMax ? inputs[hasMin ? 2 : 1] : null;

        if (CreatesGraph)
        {
            ClampTensorBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads,
                tensor, min, max, hasMin, minStrides, maxStrides, shape);
            return;
        }

        var gradTensor = TensorPool<T>.RentZeroed(tensor._shape);
        var gradMin = min is not null ? TensorPool<T>.RentZeroed(min._shape) : null;
        var gradMax = max is not null ? TensorPool<T>.RentZeroed(max._shape) : null;

        int rank = shape.Length;
        var idx = new int[rank];
        bool broadcasts = minStrides is not null || maxStrides is not null;
        using var tensorGradLease = gradTensor.LeaseWritable();
        using var minGradLease = (gradMin ?? gradTensor).LeaseWritable();
        using var maxGradLease = (gradMax ?? gradTensor).LeaseWritable();
        var toTensor = tensorGradLease.Span;
        var toMin = minGradLease.Span;
        var toMax = maxGradLease.Span;
        using var valuesLease = tensor.LeaseReadRealized();
        using var minLease = (min ?? tensor).LeaseReadRealized();
        using var maxLease = (max ?? tensor).LeaseReadRealized();
        using var gradLease = gradOutput.LeaseReadRealized();
        var values = valuesLease.Memory.Span;
        var minValues = min is null ? default : minLease.Memory.Span;
        var maxValues = max is null ? default : maxLease.Memory.Span;
        var grad = gradLease.Memory.Span;
        for (int i = 0; i < values.Length; i++)
        {
            T v = values[i];
            int target = 0;                 // 0 = tensor, 1 = min, 2 = max
            int mIdx = 0, xIdx = 0;

            if (min is not null)
            {
                mIdx = minStrides == null ? i : BroadcastLookupLocal(idx, minStrides);
                if (ScalarOps.Less(numOps, v, minValues[mIdx])) { v = minValues[mIdx]; target = 1; }
            }
            if (max is not null)
            {
                xIdx = maxStrides == null ? i : BroadcastLookupLocal(idx, maxStrides);
                if (ScalarOps.Greater(numOps, v, maxValues[xIdx])) { target = 2; }
            }

            T g = grad[i];
            if (target == 0) toTensor[i] = ScalarOps.Add(numOps, toTensor[i], g);
            else if (target == 1) toMin[mIdx] = ScalarOps.Add(numOps, toMin[mIdx], g);
            else toMax[xIdx] = ScalarOps.Add(numOps, toMax[xIdx], g);
            if (!broadcasts) continue;

            for (int k = rank - 1; k >= 0; k--)
            {
                idx[k]++;
                if (idx[k] < shape[k]) break;
                idx[k] = 0;
            }
        }

        if (DifferentiableOps.IsGradientRequired(tensor)) DifferentiableOps.AccumulateGrad(grads, tensor, gradTensor, engine);
        if (min is not null) DifferentiableOps.AccumulateGrad(grads, min, gradMin!, engine);
        if (max is not null) DifferentiableOps.AccumulateGrad(grads, max, gradMax!, engine);
    }

    // The create-graph path of ClampTensorBackward, kept out of it so its first-order path allocates no closure.
    private static void ClampTensorBackwardCreateGraph(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads,
        Tensor<T> tensor, Tensor<T>? min, Tensor<T>? max, bool hasMin, int[]? minStrides, int[]? maxStrides, int[] shape)
    {
        // Each input's gradient is the upstream gradient routed by a fixed per-element selection (then summed over
        // a broadcast bound): linear in it, with adjoint "broadcast the cotangent and mask it".
        var selection = ClampSelection(tensor, min, max, minStrides, maxStrides, shape);
        Tensor<T>?[] kernelGrads;
        using (new NoGradScope<T>())   // the host routing below, not this branch again
            kernelGrads = KernelGrads(ClampTensorBackward, gradOutput, inputs, output, savedState, engine);
        var fullShape = (int[])tensor._shape.Clone();
        void Route(Tensor<T>? input, int slot, int target)
        {
            if (input is null || kernelGrads[slot] is not { } value || !DifferentiableOps.IsGradientRequired(input)) return;
            var mask = RoIAlignPlan.FromDoubles<T>(selection[target], (int[])fullShape.Clone());
            var inputShape = (int[])input._shape.Clone();
            var routed = LinearGrad("ClampTensorBackward", gradOutput, () => value,
                (e, w) => e.TensorMultiply(ShapesEqual(inputShape, fullShape) ? w : e.TensorBroadcastTo(w, fullShape), mask));
            DifferentiableOps.AccumulateGrad(grads, input, routed, engine);
        }
        Route(tensor, 0, 0);
        Route(min, 1, 1);
        Route(max, hasMin ? 2 : 1, 2);
    }

    /// <summary>Flat-index lookup into a broadcast-strided bounds tensor (mirrors CpuEngine.BroadcastLookup).</summary>
    private static int BroadcastLookupLocal(int[] idx, int[] strides)
    {
        int pos = 0;
        for (int k = 0; k < idx.Length; k++) pos += idx[k] * strides[k];
        return pos;
    }

    internal static void WhereBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // Eager tape entries contain only the two differentiable branches.
        // Compiled graph nodes additionally retain the condition as input 0
        // so its producer remains in the replay graph.
        int branchInputOffset = inputs.Length switch
        {
            2 => 0,
            3 => 1,
            _ => throw new InvalidOperationException(
                $"TensorWhere backward expected 2 or 3 inputs, but received {inputs.Length}.")
        };

        if (!DifferentiableOps.IsGradientRequired(inputs[branchInputOffset])
            && !DifferentiableOps.IsGradientRequired(inputs[branchInputOffset + 1]))
            return;
        var numOps = MathHelper.GetNumericOperations<T>();
        if (savedState[0] is Tensor<T> condTensor)
        {
            // BINARISE the mask before using it as a gradient weight. The forward selects x
            // whenever the condition is merely NON-ZERO (isTrue = !Equals(cond, Zero)), so
            // using the raw values here is only correct for an exactly-0/1 mask: a mask entry
            // of 2.0 would scale gradX by 2 and make gradY = (1 - 2) = -1, inventing gradient
            // where the forward made a plain selection. Both the CpuEngine Tensor<T> overload
            // and the DirectGpuTensorEngine override save the raw condition tensor, so this
            // guard is what keeps them consistent with the forward they differentiate.
            var mask = TensorPool<T>.RentZeroed(condTensor._shape);
            for (int i = 0; i < condTensor.Length; i++)
                mask[i] = numOps.Equals(condTensor[i], numOps.Zero) ? numOps.Zero : numOps.One;

            if (DifferentiableOps.IsGradientRequired(inputs[branchInputOffset]))
                DifferentiableOps.AccumulateGrad(grads, inputs[branchInputOffset], engine.TensorMultiply(gradOutput, mask), engine);
            if (DifferentiableOps.IsGradientRequired(inputs[branchInputOffset + 1]))
            {
                var ones = engine.TensorAddScalar(engine.TensorMultiplyScalar(mask, numOps.Zero), numOps.One);
                var invCond = engine.TensorSubtract(ones, mask);
                DifferentiableOps.AccumulateGrad(grads, inputs[branchInputOffset + 1], engine.TensorMultiply(gradOutput, invCond), engine);
            }
            return;
        }

        // Materialize the condition as a Tensor<T> mask (1 where true, 0 otherwise)
        // from either bool[] (in-process) or byte[] (post-serialization).
        T[] condData;
        if (savedState[0] is byte[] condBytes)
        {
            condData = new T[condBytes.Length];
            for (int i = 0; i < condBytes.Length; i++)
                condData[i] = condBytes[i] != 0 ? numOps.One : numOps.Zero;
        }
        else
        {
            var condition = (bool[])savedState[0];
            condData = new T[condition.Length];
            for (int i = 0; i < condition.Length; i++)
                condData[i] = condition[i] ? numOps.One : numOps.Zero;
        }
        var condT = new Tensor<T>(condData, inputs[0]._shape);
        if (DifferentiableOps.IsGradientRequired(inputs[branchInputOffset]))
            DifferentiableOps.AccumulateGrad(grads, inputs[branchInputOffset], engine.TensorMultiply(gradOutput, condT), engine);
        if (DifferentiableOps.IsGradientRequired(inputs[branchInputOffset + 1]))
        {
            var invCond2 = engine.TensorSubtract(
                engine.TensorAddScalar(engine.TensorMultiplyScalar(condT, numOps.Zero), numOps.One), condT);
            DifferentiableOps.AccumulateGrad(grads, inputs[branchInputOffset + 1], engine.TensorMultiply(gradOutput, invCond2), engine);
        }
    }

    /// <summary>MaskedFill backward: zero gradient where mask is true</summary>
    internal static void MaskedFillBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        if (savedState[0] is Tensor<T> maskTensor)
        {
            // Tensor mask — use engine multiply: grad * (1 - mask)
            var ones = engine.TensorAddScalar(engine.TensorMultiplyScalar(maskTensor, numOps.Zero), numOps.One);
            var invMask = engine.TensorSubtract(ones, engine.TensorSign(engine.TensorAbs(maskTensor)));
            var grad = engine.TensorMultiply(gradOutput, invMask);
            DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
        }
        else if (savedState[0] is Tensor<bool> boolMask && System.Linq.Enumerable.SequenceEqual(boolMask._shape, gradOutput._shape))
        {
            // PyTorch's masked_fill backward, grad.masked_fill(mask, 0), through the engine: on the GPU it reads the
            // mask's cached device copy, where a host-built 0/1 tensor was a fresh upload every step (which also
            // aborted a step capture).
            var grad = engine.TensorMaskedFill(gradOutput, boolMask, numOps.Zero);
            DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
        }
        else if (savedState[0] is Tensor<bool> reshapedMask)
        {
            using var boolSpanLease = reshapedMask.Lease();
            var boolSpan = boolSpanLease.Span;
            var maskData = new T[boolSpan.Length];
            for (int i = 0; i < boolSpan.Length; i++)
                maskData[i] = boolSpan[i] ? numOps.Zero : numOps.One;
            var invMask = new Tensor<T>(maskData, inputs[0]._shape);
            var grad = engine.TensorMultiply(gradOutput, invMask);
            DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
        }
        else
        {
            var mask = (bool[])savedState[0];
            var maskData = new T[mask.Length];
            for (int i = 0; i < mask.Length; i++)
                maskData[i] = mask[i] ? numOps.One : numOps.Zero;
            var maskT = new Tensor<T>(maskData, inputs[0]._shape);
            var ones = engine.TensorAddScalar(engine.TensorMultiplyScalar(maskT, numOps.Zero), numOps.One);
            var invMask = engine.TensorSubtract(ones, maskT);
            var grad = engine.TensorMultiply(gradOutput, invMask);
            DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
        }
    }

    /// <summary>Element-wise max backward: gradient flows to whichever input was larger.
    /// Ties (a == b) route gradient to inputs[0] (asymmetric subgradient, consistent with PyTorch).</summary>
    internal static void MaxBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        bool needMaxMinA = DifferentiableOps.IsGradientRequired(inputs[0]);
        bool needMaxMinB = DifferentiableOps.IsGradientRequired(inputs[1]);
        if (!needMaxMinA && !needMaxMinB) return;
        // Use saved input clones if available (safe against in-place mutation)
        var a = savedState is { Length: >= 1 } && savedState[0] is Tensor<T> sa ? sa : inputs[0];
        var numOps = MathHelper.GetNumericOperations<T>();
        var zeros = engine.TensorMultiplyScalar(gradOutput, numOps.Zero);
        var diff = engine.TensorSubtract(output, a);
        var absDiff = engine.TensorAbs(diff);
        var maskSign = engine.TensorSign(absDiff);
        var aOnes = engine.TensorAddScalar(zeros, numOps.One);
        var aMask = engine.TensorSubtract(aOnes, maskSign);
        if (DifferentiableOps.IsGradientRequired(inputs[0]))
            DifferentiableOps.AccumulateGrad(grads, inputs[0], engine.TensorMultiply(gradOutput, aMask), engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1]))
            DifferentiableOps.AccumulateGrad(grads, inputs[1],
                engine.TensorMultiply(gradOutput, engine.TensorSubtract(aOnes, aMask)), engine);
    }

    /// <summary>Element-wise min backward: gradient flows to whichever input was smaller.
    /// Ties (a == b) route gradient to inputs[0] (asymmetric subgradient, consistent with PyTorch).</summary>
    internal static void MinBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        bool needMaxMinA = DifferentiableOps.IsGradientRequired(inputs[0]);
        bool needMaxMinB = DifferentiableOps.IsGradientRequired(inputs[1]);
        if (!needMaxMinA && !needMaxMinB) return;
        var a = savedState is { Length: >= 1 } && savedState[0] is Tensor<T> sa ? sa : inputs[0];
        var numOps = MathHelper.GetNumericOperations<T>();
        var zeros = engine.TensorMultiplyScalar(gradOutput, numOps.Zero);
        var diff = engine.TensorSubtract(output, a);
        var absDiff = engine.TensorAbs(diff);
        var maskSign = engine.TensorSign(absDiff);
        var aOnes = engine.TensorAddScalar(zeros, numOps.One);
        var aMask = engine.TensorSubtract(aOnes, maskSign);
        if (DifferentiableOps.IsGradientRequired(inputs[0]))
            DifferentiableOps.AccumulateGrad(grads, inputs[0], engine.TensorMultiply(gradOutput, aMask), engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1]))
            DifferentiableOps.AccumulateGrad(grads, inputs[1],
                engine.TensorMultiply(gradOutput, engine.TensorSubtract(aOnes, aMask)), engine);
    }

    // ══════════════════════════════════════════════════════════════════
    // Fused backward kernels — combine sequential backward ops into
    // single passes to reduce intermediate allocations and data traversals.
    // ══════════════════════════════════════════════════════════════════

    /// <summary>
    /// Fused backward for MatMul + Bias Add + ReLU.
    /// Combines three backward passes into one:
    /// 1. Apply ReLU mask to gradOutput
    /// 2. Compute MatMul backward (gradA = maskedGrad @ B^T, gradB = A^T @ maskedGrad)
    /// 3. Bias gradient = sum of maskedGrad along batch dimension
    /// Saves 2 intermediate tensor allocations vs separate backward calls.
    /// </summary>
    /// <remarks>
    /// savedState[0] = pre-activation tensor (MatMul + Bias output, before ReLU)
    /// inputs[0] = input to MatMul (A)
    /// inputs[1] = weight matrix (B)
    /// inputs[2] = bias vector
    /// </remarks>
    internal static unsafe void FusedMatMulAddReLUBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TrySecondOrderFusedLinear(gradOutput, inputs, engine, grads, FusedLinearActivation.ReLU)) return;
        var preActivation = (Tensor<T>)savedState[0];
        if (LayerStatisticsCapture<T>.IsWatched(inputs[1]))
            LayerStatisticsCapture<T>.OnLinearBackward(inputs[1], inputs[0], preActivation, engine.ReluBackward(gradOutput, preActivation), engine, null, output, FusedActivationType.ReLU);

        // Fused fast path: ReLU mask + transposed GEMM in minimal allocations.
        // Same parallel-SimdGemm preference as the other fused-linear backward
        // funcs — picks SimdGemm over single-threaded BLAS when work crosses
        // SimdGemm's parallel gate. Behind the no-active-tape gate to keep
        // higher-order AD on the engine path.
        //
        // The SIMD/BLAS fast path's reduction order diverges from the
        // engine.X fallback by ~1 ULP per accumulator, which collapses to
        // 1 unit at the 3-decimal-place tolerance asserted by
        // FusedLinearGradientTests for the micro-bench shapes (4×8×6,
        // 16×32×8, …). Gate the fast path to work sizes where the
        // assertion can no longer differentiate the two paths in
        // practice.
        const long FusedReluFastPathMinWork = 1 << 16;  // 64K MACs
        if (typeof(T) == typeof(float) && inputs[0].Rank == 2 && inputs[1].Rank == 2
            && gradOutput.IsContiguous && preActivation.IsContiguous
            && GradientTape<T>.Current is null
            // PR #638 A1: skip the GetDataArray()-downloading CPU fast path during CUDA-graph capture → use the
            // resident engine fallback (ReluBackward/Transpose/MatMul/ReduceSum are all resident in the step).
            && !engine.SupportsGpu
            && (long)inputs[0]._shape[0] * inputs[0]._shape[1] * inputs[1]._shape[1] >= FusedReluFastPathMinWork)
        {
            int M = inputs[0]._shape[0]; // batch
            int K = inputs[0]._shape[1]; // in_features
            int N = inputs[1]._shape[1]; // out_features

            using var gArrLease = gradOutput.LeaseArray();
            var gArr = (float[])(object)gArrLease.Array;
            using var paArrLease = preActivation.LeaseArray();
            var paArr = (float[])(object)paArrLease.Array;
            var inArr = (float[])(object)inputs[0].GetDataArray();
            var wArr = (float[])(object)inputs[1].GetDataArray();

            // Step 1: Fused ReLU mask — pool the masked gradient buffer
            var maskedTensor = Helpers.AutoTensorCache.RentOrAllocate<float>(new[] { M, N });
            var maskedArr = maskedTensor.GetDataArrayForWrite();
            fixed (float* pG = gArr, pPA = paArr, pM = maskedArr)
            {
                SimdKernels.ReluBackwardUnsafe(pG, pPA, pM, M * N);
            }

            // Step 2 + 3: gradInput[M,K] = masked·Wᵀ and gradWeight[K,N] = inputᵀ·masked, routed as MatMulBackward's.
            var gradInput = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[0]._shape);
            var gradInputArr = (float[])(object)gradInput.GetDataArrayForWrite();
            var gradWeight = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[1]._shape);
            var gradWeightArr = (float[])(object)gradWeight.GetDataArrayForWrite();

            BackwardGemmInputGradient(maskedArr, wArr, gradInputArr, M, K, N);
            BackwardGemmWeightGradient(inArr, maskedArr, gradWeightArr, M, K, N);

            // Step 4: gradBias = sum(maskedGrad, axis=0) — single SIMD pass, pooled buffer
            var gradBias = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[2]._shape);
            var biasArr = (float[])(object)gradBias.GetDataArrayForWrite();
            Array.Clear(biasArr, 0, N);
            fixed (float* pM = maskedArr, pB = biasArr)
            {
                for (int row = 0; row < M; row++)
                {
                    float* rowPtr = pM + row * N;
                    for (int j = 0; j < N; j++)
                        pB[j] += rowPtr[j];
                }
            }
            // maskedTensor was a temporary scratch buffer — return it to the
            // cache so the next call's [M,N] mask rental hits a warm pool.
            // gradInput/gradWeight/gradBias will be handed off to the grads
            // dict by the AccumulateGrad calls below; do NOT return them.
            AutoTensorCache.Return(maskedTensor);

            if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
            if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradWeight, engine);
            if (DifferentiableOps.IsGradientRequired(inputs[2])) DifferentiableOps.AccumulateGrad(grads, inputs[2], gradBias, engine);
            return;
        }

        // Fallback: separate ops (non-float or non-2D)
        var maskedGrad = engine.ReluBackward(gradOutput, preActivation);
        var bT = TransposeLastTwoDims(inputs[1], engine);
        var gradA = engine.TensorMatMul(maskedGrad, bT);
        var aT = TransposeLastTwoDims(inputs[0], engine);
        var gradB = engine.TensorMatMul(aT, maskedGrad);
        var reduceAxes = Enumerable.Range(0, maskedGrad.Shape.Length - 1).ToArray();
        var gradBiasFallback = engine.ReduceSum(maskedGrad, reduceAxes, keepDims: false);

        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradA, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradB, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[2])) DifferentiableOps.AccumulateGrad(grads, inputs[2], gradBiasFallback, engine);
    }

    /// <summary>
    /// Shared fused backward: activation_backward → transposed BLAS GEMM for both gradients → bias sum.
    /// Eliminates transpose allocations by using BLAS transA/transB flags directly.
    /// </summary>
    private static unsafe void FusedLinearActivationBackwardCore(
        float[] maskedArr, int M, int K, int N,
        Tensor<T>[] inputs, Dictionary<Tensor<T>, Tensor<T>> grads, IEngine engine)
    {
        var inArr = (float[])(object)inputs[0].GetDataArray();
        var wArr = (float[])(object)inputs[1].GetDataArray();

        // The dispatcher functions already verified GradientTape<T>.Current is null before getting here.
        var gradInput = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[0]._shape);
        using var gradInputArrLease = gradInput.LeaseArray();
        var gradInputArr = (float[])(object)gradInputArrLease.Array;
        var gradWeight = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[1]._shape);
        using var gradWeightArrLease = gradWeight.LeaseArray();
        var gradWeightArr = (float[])(object)gradWeightArrLease.Array;


        // dInput[M,K] = masked[M,N] · Wᵀ[N,K]; dWeight[K,N] = inputᵀ[K,M] · masked[M,N] — routed as MatMulBackward's.
        BackwardGemmInputGradient(maskedArr, wArr, gradInputArr, M, K, N);
        BackwardGemmWeightGradient(inArr, maskedArr, gradWeightArr, M, K, N);


        // gradBias = sum(maskedGrad, axis=0) — single pass, pooled buffer
        var gradBias = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[2]._shape);
        using var biasArrLease = gradBias.LeaseArray();
        var biasArr = (float[])(object)biasArrLease.Array;
        Array.Clear(biasArr, 0, N);
        fixed (float* pM = maskedArr, pB = biasArr)
        {
            for (int row = 0; row < M; row++)
            {
                float* rowPtr = pM + row * N;
                for (int j = 0; j < N; j++)
                    pB[j] += rowPtr[j];
            }
        }

        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradWeight, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[2])) DifferentiableOps.AccumulateGrad(grads, inputs[2], gradBias, engine);
    }

    /// <summary>Fallback fused backward using engine calls (non-float or non-2D).</summary>
    private static void FusedLinearActivationBackwardFallback(
        Tensor<T> maskedGrad, Tensor<T>[] inputs,
        Dictionary<Tensor<T>, Tensor<T>> grads, IEngine engine)
    {
        var bT = TransposeLastTwoDims(inputs[1], engine);
        var gradA = engine.TensorMatMul(maskedGrad, bT);
        var aT = TransposeLastTwoDims(inputs[0], engine);
        var gradB = engine.TensorMatMul(aT, maskedGrad);
        var reduceAxes = Enumerable.Range(0, maskedGrad.Shape.Length - 1).ToArray();
        var gradBias = engine.ReduceSum(maskedGrad, reduceAxes, keepDims: false);

        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradA, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradB, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[2])) DifferentiableOps.AccumulateGrad(grads, inputs[2], gradBias, engine);
    }

    // FusedLinear-with-activation fast-path gate. See the rationale on
    // FusedReluFastPathMinWork in FusedMatMulAddReLUBackward: at
    // micro-bench scale the fast-path SimdGemm/BLAS reduction order
    // disagrees with the engine-fallback reduction enough to break the
    // FusedLinearGradientTests 3-decimal-place assertion. Threshold
    // matches the ReLU variant.
    private const long FusedLinearActivationFastPathMinWork = 1 << 16; // 64K MACs

    internal static void FusedMatMulAddSigmoidBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TrySecondOrderFusedLinear(gradOutput, inputs, engine, grads, FusedLinearActivation.Sigmoid)) return;
        var maskedGrad = engine.SigmoidBackward(gradOutput, output);
        LayerStatisticsCapture<T>.OnLinearBackward(inputs[1], inputs[0], null, maskedGrad, engine, inputs.Length > 2 ? inputs[2] : null, output, FusedActivationType.Sigmoid);
        if (typeof(T) == typeof(float) && inputs[0].Rank == 2 && GradientTape<T>.Current is null
            // PR #638: skip the GetDataArray()-downloading fast path during CUDA-graph capture (route to the
            // resident engine fallback) — capture-safety for Sigmoid/Tanh/GELU/Swish FFN backward, not just ReLU.
            && !engine.SupportsGpu
            && (long)inputs[0]._shape[0] * inputs[0]._shape[1] * inputs[1]._shape[1] >= FusedLinearActivationFastPathMinWork)
        {
            FusedLinearActivationBackwardCore(
                (float[])(object)maskedGrad.GetDataArrayForWrite(),
                inputs[0]._shape[0], inputs[0]._shape[1], inputs[1]._shape[1],
                inputs, grads, engine);
            return;
        }
        FusedLinearActivationBackwardFallback(maskedGrad, inputs, grads, engine);
    }

    internal static void FusedMatMulAddTanhBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TrySecondOrderFusedLinear(gradOutput, inputs, engine, grads, FusedLinearActivation.Tanh)) return;
        var maskedGrad = engine.TanhBackward(gradOutput, output);
        LayerStatisticsCapture<T>.OnLinearBackward(inputs[1], inputs[0], null, maskedGrad, engine, inputs.Length > 2 ? inputs[2] : null, output, FusedActivationType.Tanh);
        if (typeof(T) == typeof(float) && inputs[0].Rank == 2 && GradientTape<T>.Current is null
            // PR #638: skip the GetDataArray()-downloading fast path during CUDA-graph capture (route to the
            // resident engine fallback) — capture-safety for Sigmoid/Tanh/GELU/Swish FFN backward, not just ReLU.
            && !engine.SupportsGpu
            && (long)inputs[0]._shape[0] * inputs[0]._shape[1] * inputs[1]._shape[1] >= FusedLinearActivationFastPathMinWork)
        {
            FusedLinearActivationBackwardCore(
                (float[])(object)maskedGrad.GetDataArrayForWrite(),
                inputs[0]._shape[0], inputs[0]._shape[1], inputs[1]._shape[1],
                inputs, grads, engine);
            return;
        }
        FusedLinearActivationBackwardFallback(maskedGrad, inputs, grads, engine);
    }

    internal static void FusedMatMulAddGELUBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TrySecondOrderFusedLinear(gradOutput, inputs, engine, grads, FusedLinearActivation.GELU)) return;
        var preActivation = (Tensor<T>)savedState[0];
        var maskedGrad = engine.GeluBackward(gradOutput, preActivation);
        LayerStatisticsCapture<T>.OnLinearBackward(inputs[1], inputs[0], preActivation, maskedGrad, engine, null, output, FusedActivationType.GELU);
        if (typeof(T) == typeof(float) && inputs[0].Rank == 2 && GradientTape<T>.Current is null
            // PR #638: skip the GetDataArray()-downloading fast path during CUDA-graph capture (route to the
            // resident engine fallback) — capture-safety for Sigmoid/Tanh/GELU/Swish FFN backward, not just ReLU.
            && !engine.SupportsGpu
            && (long)inputs[0]._shape[0] * inputs[0]._shape[1] * inputs[1]._shape[1] >= FusedLinearActivationFastPathMinWork)
        {
            FusedLinearActivationBackwardCore(
                (float[])(object)maskedGrad.GetDataArrayForWrite(),
                inputs[0]._shape[0], inputs[0]._shape[1], inputs[1]._shape[1],
                inputs, grads, engine);
            return;
        }
        FusedLinearActivationBackwardFallback(maskedGrad, inputs, grads, engine);
    }

    internal static void FusedMatMulAddSwishBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TrySecondOrderFusedLinear(gradOutput, inputs, engine, grads, FusedLinearActivation.Swish)) return;
        var preActivation = (Tensor<T>)savedState[0];
        var maskedGrad = engine.SwishBackward(gradOutput, preActivation);
        LayerStatisticsCapture<T>.OnLinearBackward(inputs[1], inputs[0], preActivation, maskedGrad, engine, null, output, FusedActivationType.Swish);
        if (typeof(T) == typeof(float) && inputs[0].Rank == 2 && GradientTape<T>.Current is null
            // PR #638: skip the GetDataArray()-downloading fast path during CUDA-graph capture (route to the
            // resident engine fallback) — capture-safety for Sigmoid/Tanh/GELU/Swish FFN backward, not just ReLU.
            && !engine.SupportsGpu
            && (long)inputs[0]._shape[0] * inputs[0]._shape[1] * inputs[1]._shape[1] >= FusedLinearActivationFastPathMinWork)
        {
            FusedLinearActivationBackwardCore(
                (float[])(object)maskedGrad.GetDataArrayForWrite(),
                inputs[0]._shape[0], inputs[0]._shape[1], inputs[1]._shape[1],
                inputs, grads, engine);
            return;
        }
        FusedLinearActivationBackwardFallback(maskedGrad, inputs, grads, engine);
    }

    // ──────────────────────────────────────────────────────────────
    // IoU Loss Backward: analytical gradients for bounding box regression
    // ──────────────────────────────────────────────────────────────

    /// <summary>
    /// IoU loss backward: d(1 - IoU)/d(predicted) with analytical per-coordinate gradients.
    /// inputs[0] = predicted [N,4], inputs[1] = target [N,4], savedState[0] = IoU per-box [N]
    /// </summary>
    internal static void IoULossBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var predicted = inputs[0];
        var target = inputs[1];
        int n = predicted.Shape[0];
        var gradPred = new T[n * 4];
        var eps = numOps.FromDouble(1e-7);

        for (int i = 0; i < n; i++)
        {
            int o = i * 4;
            var px1 = predicted[o]; var py1 = predicted[o + 1]; var px2 = predicted[o + 2]; var py2 = predicted[o + 3];
            var tx1 = target[o]; var ty1 = target[o + 1]; var tx2 = target[o + 2]; var ty2 = target[o + 3];

            // Intersection
            var ix1 = MaxVal(px1, tx1, numOps); var iy1 = MaxVal(py1, ty1, numOps);
            var ix2 = MinVal(px2, tx2, numOps); var iy2 = MinVal(py2, ty2, numOps);
            var iw = MaxVal(numOps.Subtract(ix2, ix1), numOps.Zero, numOps);
            var ih = MaxVal(numOps.Subtract(iy2, iy1), numOps.Zero, numOps);
            var iA = numOps.Multiply(iw, ih);

            // Areas
            var pw = MaxVal(numOps.Subtract(px2, px1), numOps.Zero, numOps);
            var ph = MaxVal(numOps.Subtract(py2, py1), numOps.Zero, numOps);
            var predArea = numOps.Multiply(pw, ph);
            var targArea = numOps.Multiply(MaxVal(numOps.Subtract(tx2, tx1), numOps.Zero, numOps),
                                           MaxVal(numOps.Subtract(ty2, ty1), numOps.Zero, numOps));
            var uA = numOps.Add(numOps.Subtract(numOps.Add(predArea, targArea), iA), eps);
            var uSq = numOps.Multiply(uA, uA);

            // Indicator: intersection has positive area
            bool hasIntersection = numOps.ToDouble(iw) > 0 && numOps.ToDouble(ih) > 0;
            var hi = hasIntersection ? numOps.One : numOps.Zero;

            // dIntersection/d(px1,py1,px2,py2)
            //
            // TIE-BREAKING MUST MATCH CpuEngine's decomposition, which builds these from TensorMax nodes.
            // MaxBackward computes aMask = 1 - sign(|output - a|), so when a == b it routes the FULL
            // gradient to inputs[0] and zero to inputs[1] — first argument wins ties. Strict > and < give
            // ZERO at a tie instead, which is the disagreement.
            //
            // ix1 = max(px1, tx1)          -> inputs[0] is px1,  so px1 wins ties  -> use >=
            // ix2 = min(px2, tx2), built as -max(-px2, -tx2) -> inputs[0] is -px2, so px2 wins ties -> use <=
            //
            // Not an edge case for box losses: integer-valued corners share coordinates constantly (the
            // parity boxes include px1=tx1=0 and px2=tx2=2). Same failure shape as the SELU backward, where
            // a strict > at the zero boundary disagreed with CpuEngine's >=.
            var dI0 = numOps.Multiply(hi, numOps.Multiply(numOps.ToDouble(px1) >= numOps.ToDouble(tx1) ? numOps.FromDouble(-1.0) : numOps.Zero, ih));
            var dI1 = numOps.Multiply(hi, numOps.Multiply(numOps.ToDouble(py1) >= numOps.ToDouble(ty1) ? numOps.FromDouble(-1.0) : numOps.Zero, iw));
            var dI2 = numOps.Multiply(hi, numOps.Multiply(numOps.ToDouble(px2) <= numOps.ToDouble(tx2) ? numOps.One : numOps.Zero, ih));
            var dI3 = numOps.Multiply(hi, numOps.Multiply(numOps.ToDouble(py2) <= numOps.ToDouble(ty2) ? numOps.One : numOps.Zero, iw));

            // dUnion/d(px1,py1,px2,py2)
            //
            // predArea = max(0, px2-px1) * max(0, py2-py1), so d(predArea)/d(px1) = -[px2 > px1] * ph and
            // d(predArea)/d(px2) = +[px2 > px1] * ph. The ReLU INDICATORS were missing here: this used
            // -ph / +ph unconditionally, so a degenerate box (px2 <= px1) got a non-zero width gradient
            // where the CPU decomposition — which builds the same quantity out of real ReLU nodes and
            // therefore carries the indicator through its backward — correctly gives zero.
            //
            // This is not an edge case under the parity inputs: coordinates come from OpInput.Rand(-1, 1)
            // rather than well-formed boxes, so roughly half of them satisfy px2 <= px1.
            var pwPos = numOps.ToDouble(numOps.Subtract(px2, px1)) > 0 ? numOps.One : numOps.Zero;
            var phPos = numOps.ToDouble(numOps.Subtract(py2, py1)) > 0 ? numOps.One : numOps.Zero;

            var dU0 = numOps.Subtract(numOps.Negate(numOps.Multiply(pwPos, ph)), dI0);
            var dU1 = numOps.Subtract(numOps.Negate(numOps.Multiply(phPos, pw)), dI1);
            var dU2 = numOps.Subtract(numOps.Multiply(pwPos, ph), dI2);
            var dU3 = numOps.Subtract(numOps.Multiply(phPos, pw), dI3);

            // dIoU/d(coord) = (dI*U - I*dU) / U^2, loss = 1 - IoU, so d(loss) = -dIoU
            var go = gradOutput[i];
            gradPred[o] = numOps.Multiply(go, numOps.Negate(numOps.Divide(numOps.Subtract(numOps.Multiply(dI0, uA), numOps.Multiply(iA, dU0)), uSq)));
            gradPred[o + 1] = numOps.Multiply(go, numOps.Negate(numOps.Divide(numOps.Subtract(numOps.Multiply(dI1, uA), numOps.Multiply(iA, dU1)), uSq)));
            gradPred[o + 2] = numOps.Multiply(go, numOps.Negate(numOps.Divide(numOps.Subtract(numOps.Multiply(dI2, uA), numOps.Multiply(iA, dU2)), uSq)));
            gradPred[o + 3] = numOps.Multiply(go, numOps.Negate(numOps.Divide(numOps.Subtract(numOps.Multiply(dI3, uA), numOps.Multiply(iA, dU3)), uSq)));
        }

        var gradTensor = new Tensor<T>(gradPred, new[] { n, 4 });
        DifferentiableOps.AccumulateGrad(grads, inputs[0], gradTensor, engine);
    }

    /// <summary>
    /// Gradient of the CIoU aspect-ratio term v w.r.t. the PREDICTED boxes.
    /// </summary>
    /// <remarks>
    /// CpuEngine.TensorCIoULoss computes v = (4/pi^2)*(atan(tw/th) - atan(pw/ph))^2 in a numeric loop and
    /// materialises it as `new Tensor&lt;T&gt;(vData, ...)` — a CONSTANT LEAF on the tape. Combined with the
    /// deliberate StopGradient on alpha, that left CIoU with NO aspect-ratio gradient at all, which makes it
    /// numerically identical to DIoU during training: the term CIoU exists to add contributed nothing.
    /// The engine has no differentiable atan to rebuild v from ops, so the node is recorded here with its
    /// analytic derivative instead.
    ///
    /// Using the forward's own definitions pw = relu(px2-px1)+eps, ph = relu(py2-py1)+eps:
    ///   d(atan(pw/ph))/d(pw) =  ph / (pw^2 + ph^2)
    ///   d(atan(pw/ph))/d(ph) = -pw / (pw^2 + ph^2)
    ///   dv/d(pw) = 2*(4/pi^2)*atanDiff*(-d(atan)/d(pw))          [atanDiff = targAtan - predAtan]
    /// then chained through pw = relu(px2-px1), whose ReLU indicator is carried explicitly so a degenerate
    /// box contributes zero — matching how the rest of the forward treats those widths.
    /// </remarks>
    internal static void CIoUAspectBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var predicted = inputs[0];
        // The target is the node's second input (it was saved state, which left its aspect ratio undifferentiated).
        bool targetIsInput = inputs.Length > 1 && inputs[1] is not null;
        var target = targetIsInput ? inputs[1] : (Tensor<T>)savedState[0];
        // Under create-graph: differentiate v rebuilt from recorded ops (atan included), so its gradient is
        // differentiable again; the loop below records nothing.
        if (CreatesGraph && CIoUAspectBackwardCreateGraph(gradOutput, inputs, engine, grads, predicted, target, targetIsInput))
            return;
        double eps = 1e-7;
        double fourOverPiSq = 4.0 / (Math.PI * Math.PI);

        int n = predicted.Shape[0];
        var gradPred = new T[n * 4];
        var gradTarget = new double[n * 4];

        for (int i = 0; i < n; i++)
        {
            int o = i * 4;
            double px1 = numOps.ToDouble(predicted[o]), py1 = numOps.ToDouble(predicted[o + 1]);
            double px2 = numOps.ToDouble(predicted[o + 2]), py2 = numOps.ToDouble(predicted[o + 3]);
            double tx1 = numOps.ToDouble(target[o]), ty1 = numOps.ToDouble(target[o + 1]);
            double tx2 = numOps.ToDouble(target[o + 2]), ty2 = numOps.ToDouble(target[o + 3]);

            double rawPw = px2 - px1, rawPh = py2 - py1;
            double pw = Math.Max(0.0, rawPw) + eps;
            double ph = Math.Max(0.0, rawPh) + eps;
            double tw = Math.Max(0.0, tx2 - tx1) + eps;
            double th = Math.Max(0.0, ty2 - ty1) + eps;

            double atanDiff = Math.Atan(tw / th) - Math.Atan(pw / ph);
            double rss = pw * pw + ph * ph;

            double dvdPw = 2.0 * fourOverPiSq * atanDiff * -(ph / rss);
            double dvdPh = 2.0 * fourOverPiSq * atanDiff * (pw / rss);

            // ReLU indicators: d(relu(px2-px1))/d(px2) = 1 only where the width is positive.
            double wOn = rawPw > 0 ? 1.0 : 0.0;
            double hOn = rawPh > 0 ? 1.0 : 0.0;

            double go = numOps.ToDouble(gradOutput[i]);
            gradPred[o] = numOps.FromDouble(go * dvdPw * -wOn);
            gradPred[o + 1] = numOps.FromDouble(go * dvdPh * -hOn);
            gradPred[o + 2] = numOps.FromDouble(go * dvdPw * wOn);
            gradPred[o + 3] = numOps.FromDouble(go * dvdPh * hOn);

            // The target's side: dv/d(tw) = 2·(4/π²)·atanDiff·th/(tw² + th²), dv/d(th) = -2·(4/π²)·atanDiff·tw/(tw² + th²).
            double rawTw = tx2 - tx1, rawTh = ty2 - ty1;
            double trss = tw * tw + th * th;
            double dvdTw = 2.0 * fourOverPiSq * atanDiff * (th / trss);
            double dvdTh = 2.0 * fourOverPiSq * atanDiff * -(tw / trss);
            double twOn = rawTw > 0 ? 1.0 : 0.0;
            double thOn = rawTh > 0 ? 1.0 : 0.0;
            gradTarget[o] = go * dvdTw * -twOn;
            gradTarget[o + 1] = go * dvdTh * -thOn;
            gradTarget[o + 2] = go * dvdTw * twOn;
            gradTarget[o + 3] = go * dvdTh * thOn;
        }

        if (DifferentiableOps.IsGradientRequired(predicted)) DifferentiableOps.AccumulateGrad(grads, predicted, new Tensor<T>(gradPred, new[] { n, 4 }), engine);
        if (targetIsInput)
            DifferentiableOps.AccumulateGrad(grads, target, RoIAlignPlan.FromDoubles<T>(gradTarget, new[] { n, 4 }), engine);
    }

    // The create-graph path of CIoUAspectBackward, kept out of it so its first-order path allocates no closure.
    private static bool CIoUAspectBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T> predicted,
            Tensor<T> target,
            bool targetIsInput)
        => TryCompositeBackward(gradOutput, inputs, engine, grads, e => CIoUAspectRecorded(e, predicted, target, targetIsInput));

    /// <summary>GIoU loss backward: IoU gradient + enclosing area penalty gradient.</summary>
    /// <remarks>
    /// TIE-BREAKING: every predicted-vs-target comparison here includes equality, matching CpuEngine's
    /// decomposition. That path builds these terms from TensorMax nodes, and MaxBackward computes
    /// aMask = 1 - sign(|output - a|), so at a == b the FULL gradient goes to inputs[0] and none to
    /// inputs[1] — the first argument wins ties. Predicted is always inputs[0] (min(p,t) is built as
    /// -max(-p,-t), so predicted stays first there too), hence predicted wins every tie. Strict > and <
    /// gave ZERO at a tie and disagreed with the decomposition. Box corners share coordinates constantly
    /// once they are integer-valued, so this is routine rather than an edge case.
    /// </remarks>
    internal static void GIoULossBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var predicted = inputs[0]; var target = inputs[1];
        int n = predicted.Shape[0];
        var gradPred = new T[n * 4];
        var eps = numOps.FromDouble(1e-7);

        for (int i = 0; i < n; i++)
        {
            int o = i * 4;
            var px1 = predicted[o]; var py1 = predicted[o + 1]; var px2 = predicted[o + 2]; var py2 = predicted[o + 3];
            var tx1 = target[o]; var ty1 = target[o + 1]; var tx2 = target[o + 2]; var ty2 = target[o + 3];

            var ix1 = MaxVal(px1, tx1, numOps); var iy1 = MaxVal(py1, ty1, numOps);
            var ix2 = MinVal(px2, tx2, numOps); var iy2 = MinVal(py2, ty2, numOps);
            var iw = MaxVal(numOps.Subtract(ix2, ix1), numOps.Zero, numOps);
            var ih = MaxVal(numOps.Subtract(iy2, iy1), numOps.Zero, numOps);
            var iA = numOps.Multiply(iw, ih);

            var pw = MaxVal(numOps.Subtract(px2, px1), numOps.Zero, numOps);
            var ph = MaxVal(numOps.Subtract(py2, py1), numOps.Zero, numOps);
            var predArea = numOps.Multiply(pw, ph);
            var targArea = numOps.Multiply(MaxVal(numOps.Subtract(tx2, tx1), numOps.Zero, numOps),
                                           MaxVal(numOps.Subtract(ty2, ty1), numOps.Zero, numOps));
            var uA = numOps.Add(numOps.Subtract(numOps.Add(predArea, targArea), iA), eps);
            var uSq = numOps.Multiply(uA, uA);

            bool hasIntersection = numOps.ToDouble(iw) > 0 && numOps.ToDouble(ih) > 0;
            var hi = hasIntersection ? numOps.One : numOps.Zero;

            var dI = new T[4];
            dI[0] = numOps.Multiply(hi, numOps.Multiply(numOps.ToDouble(px1) >= numOps.ToDouble(tx1) ? numOps.FromDouble(-1.0) : numOps.Zero, ih));
            dI[1] = numOps.Multiply(hi, numOps.Multiply(numOps.ToDouble(py1) >= numOps.ToDouble(ty1) ? numOps.FromDouble(-1.0) : numOps.Zero, iw));
            dI[2] = numOps.Multiply(hi, numOps.Multiply(numOps.ToDouble(px2) <= numOps.ToDouble(tx2) ? numOps.One : numOps.Zero, ih));
            dI[3] = numOps.Multiply(hi, numOps.Multiply(numOps.ToDouble(py2) <= numOps.ToDouble(ty2) ? numOps.One : numOps.Zero, iw));
            var dU = new T[] {
                numOps.Subtract(numOps.Negate(ph), dI[0]), numOps.Subtract(numOps.Negate(pw), dI[1]),
                numOps.Subtract(ph, dI[2]), numOps.Subtract(pw, dI[3])
            };

            // IoU gradient (for -IoU component)
            var iouGrad = new T[4];
            for (int c = 0; c < 4; c++)
                iouGrad[c] = numOps.Divide(numOps.Subtract(numOps.Multiply(dI[c], uA), numOps.Multiply(iA, dU[c])), uSq);

            // Enclosing box
            var encW = numOps.Subtract(MaxVal(px2, tx2, numOps), MinVal(px1, tx1, numOps));
            var encH = numOps.Subtract(MaxVal(py2, ty2, numOps), MinVal(py1, ty1, numOps));
            var encA = numOps.Add(numOps.Multiply(encW, encH), eps);
            var encASq = numOps.Multiply(encA, encA);

            var dEncA = new T[4];
            dEncA[0] = numOps.Multiply(numOps.ToDouble(px1) <= numOps.ToDouble(tx1) ? numOps.FromDouble(-1.0) : numOps.Zero, encH);
            dEncA[1] = numOps.Multiply(numOps.ToDouble(py1) <= numOps.ToDouble(ty1) ? numOps.FromDouble(-1.0) : numOps.Zero, encW);
            dEncA[2] = numOps.Multiply(numOps.ToDouble(px2) >= numOps.ToDouble(tx2) ? numOps.One : numOps.Zero, encH);
            dEncA[3] = numOps.Multiply(numOps.ToDouble(py2) >= numOps.ToDouble(ty2) ? numOps.One : numOps.Zero, encW);

            // GIoU penalty = (U - encA) / encA → d/d(coord) = -(dU*encA - U*dEncA)/encA^2
            var go = gradOutput[i];
            for (int c = 0; c < 4; c++)
            {
                var dPenalty = numOps.Negate(numOps.Divide(
                    numOps.Subtract(numOps.Multiply(dU[c], encA), numOps.Multiply(uA, dEncA[c])), encASq));
                gradPred[o + c] = numOps.Multiply(go, numOps.Subtract(dPenalty, iouGrad[c]));
            }
        }

        var gradTensor = new Tensor<T>(gradPred, new[] { n, 4 });
        DifferentiableOps.AccumulateGrad(grads, inputs[0], gradTensor, engine);
    }

    /// <summary>DIoU loss backward: IoU gradient + distance/diagonal penalty gradient.</summary>
    internal static void DIoULossBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var predicted = inputs[0]; var target = inputs[1];
        int n = predicted.Shape[0];
        var gradPred = new T[n * 4];
        var eps = numOps.FromDouble(1e-7);

        for (int i = 0; i < n; i++)
        {
            int o = i * 4;
            var px1 = predicted[o]; var py1 = predicted[o + 1]; var px2 = predicted[o + 2]; var py2 = predicted[o + 3];
            var tx1 = target[o]; var ty1 = target[o + 1]; var tx2 = target[o + 2]; var ty2 = target[o + 3];

            // IoU gradient (same as IoULossBackward)
            var ix1 = MaxVal(px1, tx1, numOps); var iy1 = MaxVal(py1, ty1, numOps);
            var ix2 = MinVal(px2, tx2, numOps); var iy2 = MinVal(py2, ty2, numOps);
            var iw = MaxVal(numOps.Subtract(ix2, ix1), numOps.Zero, numOps);
            var ih = MaxVal(numOps.Subtract(iy2, iy1), numOps.Zero, numOps);
            var iA = numOps.Multiply(iw, ih);
            var pw = MaxVal(numOps.Subtract(px2, px1), numOps.Zero, numOps);
            var ph = MaxVal(numOps.Subtract(py2, py1), numOps.Zero, numOps);
            var predArea = numOps.Multiply(pw, ph);
            var targArea = numOps.Multiply(MaxVal(numOps.Subtract(tx2, tx1), numOps.Zero, numOps),
                                           MaxVal(numOps.Subtract(ty2, ty1), numOps.Zero, numOps));
            var uA = numOps.Add(numOps.Subtract(numOps.Add(predArea, targArea), iA), eps);
            var uSq = numOps.Multiply(uA, uA);
            bool hasIntersection = numOps.ToDouble(iw) > 0 && numOps.ToDouble(ih) > 0;
            var hi = hasIntersection ? numOps.One : numOps.Zero;

            var dI = new T[4];
            dI[0] = numOps.Multiply(hi, numOps.Multiply(numOps.ToDouble(px1) >= numOps.ToDouble(tx1) ? numOps.FromDouble(-1.0) : numOps.Zero, ih));
            dI[1] = numOps.Multiply(hi, numOps.Multiply(numOps.ToDouble(py1) >= numOps.ToDouble(ty1) ? numOps.FromDouble(-1.0) : numOps.Zero, iw));
            dI[2] = numOps.Multiply(hi, numOps.Multiply(numOps.ToDouble(px2) <= numOps.ToDouble(tx2) ? numOps.One : numOps.Zero, ih));
            dI[3] = numOps.Multiply(hi, numOps.Multiply(numOps.ToDouble(py2) <= numOps.ToDouble(ty2) ? numOps.One : numOps.Zero, iw));
            var dU = new T[] {
                numOps.Subtract(numOps.Negate(ph), dI[0]), numOps.Subtract(numOps.Negate(pw), dI[1]),
                numOps.Subtract(ph, dI[2]), numOps.Subtract(pw, dI[3])
            };
            var iouGrad = new T[4];
            for (int c = 0; c < 4; c++)
                iouGrad[c] = numOps.Divide(numOps.Subtract(numOps.Multiply(dI[c], uA), numOps.Multiply(iA, dU[c])), uSq);

            // Center distance: rho^2 = dx^2 + dy^2 where dx = 0.5*(px1+px2) - 0.5*(tx1+tx2)
            var half = numOps.FromDouble(0.5);
            var dx = numOps.Subtract(numOps.Multiply(half, numOps.Add(px1, px2)), numOps.Multiply(half, numOps.Add(tx1, tx2)));
            var dy = numOps.Subtract(numOps.Multiply(half, numOps.Add(py1, py2)), numOps.Multiply(half, numOps.Add(ty1, ty2)));
            var rhoSq = numOps.Add(numOps.Multiply(dx, dx), numOps.Multiply(dy, dy));
            var dRho = new T[] { dx, dy, dx, dy }; // d(rhoSq)/d(px1)=dx, etc.

            // Diagonal of enclosing box: c^2 = encDx^2 + encDy^2
            var encDx = numOps.Subtract(MaxVal(px2, tx2, numOps), MinVal(px1, tx1, numOps));
            var encDy = numOps.Subtract(MaxVal(py2, ty2, numOps), MinVal(py1, ty1, numOps));
            var cSq = numOps.Add(numOps.Add(numOps.Multiply(encDx, encDx), numOps.Multiply(encDy, encDy)), eps);
            var cSqSq = numOps.Multiply(cSq, cSq);

            var two = numOps.FromDouble(2.0);
            var dCSq = new T[4];
            dCSq[0] = numOps.Multiply(numOps.Multiply(two, encDx), numOps.ToDouble(px1) <= numOps.ToDouble(tx1) ? numOps.FromDouble(-1.0) : numOps.Zero);
            dCSq[1] = numOps.Multiply(numOps.Multiply(two, encDy), numOps.ToDouble(py1) <= numOps.ToDouble(ty1) ? numOps.FromDouble(-1.0) : numOps.Zero);
            dCSq[2] = numOps.Multiply(numOps.Multiply(two, encDx), numOps.ToDouble(px2) >= numOps.ToDouble(tx2) ? numOps.One : numOps.Zero);
            dCSq[3] = numOps.Multiply(numOps.Multiply(two, encDy), numOps.ToDouble(py2) >= numOps.ToDouble(ty2) ? numOps.One : numOps.Zero);

            var go = gradOutput[i];
            for (int c = 0; c < 4; c++)
            {
                var dDist = numOps.Divide(numOps.Subtract(numOps.Multiply(dRho[c], cSq), numOps.Multiply(rhoSq, dCSq[c])), cSqSq);
                gradPred[o + c] = numOps.Multiply(go, numOps.Add(numOps.Negate(iouGrad[c]), dDist));
            }
        }

        var gradTensor = new Tensor<T>(gradPred, new[] { n, 4 });
        DifferentiableOps.AccumulateGrad(grads, inputs[0], gradTensor, engine);
    }

    /// <summary>CIoU loss backward: DIoU gradient + aspect ratio penalty gradient.</summary>
    internal static void CIoULossBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var predicted = inputs[0]; var target = inputs[1];
        int n = predicted.Shape[0];
        var gradPred = new T[n * 4];
        var eps = numOps.FromDouble(1e-7);

        for (int i = 0; i < n; i++)
        {
            int o = i * 4;
            var px1 = predicted[o]; var py1 = predicted[o + 1]; var px2 = predicted[o + 2]; var py2 = predicted[o + 3];
            var tx1 = target[o]; var ty1 = target[o + 1]; var tx2 = target[o + 2]; var ty2 = target[o + 3];

            // IoU computation
            var ix1 = MaxVal(px1, tx1, numOps); var iy1 = MaxVal(py1, ty1, numOps);
            var ix2 = MinVal(px2, tx2, numOps); var iy2 = MinVal(py2, ty2, numOps);
            var iw = MaxVal(numOps.Subtract(ix2, ix1), numOps.Zero, numOps);
            var ih = MaxVal(numOps.Subtract(iy2, iy1), numOps.Zero, numOps);
            var iA = numOps.Multiply(iw, ih);
            var pw = numOps.Add(MaxVal(numOps.Subtract(px2, px1), numOps.Zero, numOps), eps);
            var ph = numOps.Add(MaxVal(numOps.Subtract(py2, py1), numOps.Zero, numOps), eps);
            var predArea = numOps.Multiply(pw, ph);
            var tw = numOps.Add(MaxVal(numOps.Subtract(tx2, tx1), numOps.Zero, numOps), eps);
            var th = numOps.Add(MaxVal(numOps.Subtract(ty2, ty1), numOps.Zero, numOps), eps);
            var targArea = numOps.Multiply(tw, th);
            var uA = numOps.Add(numOps.Subtract(numOps.Add(predArea, targArea), iA), eps);
            var uSq = numOps.Multiply(uA, uA);
            var iou = numOps.Divide(iA, uA);
            bool hasIntersection = numOps.ToDouble(iw) > 0 && numOps.ToDouble(ih) > 0;
            var hi = hasIntersection ? numOps.One : numOps.Zero;

            var dI = new T[4];
            dI[0] = numOps.Multiply(hi, numOps.Multiply(numOps.ToDouble(px1) >= numOps.ToDouble(tx1) ? numOps.FromDouble(-1.0) : numOps.Zero, ih));
            dI[1] = numOps.Multiply(hi, numOps.Multiply(numOps.ToDouble(py1) >= numOps.ToDouble(ty1) ? numOps.FromDouble(-1.0) : numOps.Zero, iw));
            dI[2] = numOps.Multiply(hi, numOps.Multiply(numOps.ToDouble(px2) <= numOps.ToDouble(tx2) ? numOps.One : numOps.Zero, ih));
            dI[3] = numOps.Multiply(hi, numOps.Multiply(numOps.ToDouble(py2) <= numOps.ToDouble(ty2) ? numOps.One : numOps.Zero, iw));
            var dU = new T[] {
                numOps.Subtract(numOps.Negate(ph), dI[0]), numOps.Subtract(numOps.Negate(pw), dI[1]),
                numOps.Subtract(ph, dI[2]), numOps.Subtract(pw, dI[3])
            };
            var iouGrad = new T[4];
            for (int c = 0; c < 4; c++)
                iouGrad[c] = numOps.Divide(numOps.Subtract(numOps.Multiply(dI[c], uA), numOps.Multiply(iA, dU[c])), uSq);

            // Distance penalty (same as DIoU)
            var half = numOps.FromDouble(0.5);
            var dx = numOps.Subtract(numOps.Multiply(half, numOps.Add(px1, px2)), numOps.Multiply(half, numOps.Add(tx1, tx2)));
            var dy = numOps.Subtract(numOps.Multiply(half, numOps.Add(py1, py2)), numOps.Multiply(half, numOps.Add(ty1, ty2)));
            var rhoSq = numOps.Add(numOps.Multiply(dx, dx), numOps.Multiply(dy, dy));
            var dRho = new T[] { dx, dy, dx, dy };
            var encDx = numOps.Subtract(MaxVal(px2, tx2, numOps), MinVal(px1, tx1, numOps));
            var encDy = numOps.Subtract(MaxVal(py2, ty2, numOps), MinVal(py1, ty1, numOps));
            var cSq = numOps.Add(numOps.Add(numOps.Multiply(encDx, encDx), numOps.Multiply(encDy, encDy)), eps);
            var cSqSq = numOps.Multiply(cSq, cSq);
            var two = numOps.FromDouble(2.0);
            var dCSq = new T[4];
            dCSq[0] = numOps.Multiply(numOps.Multiply(two, encDx), numOps.ToDouble(px1) <= numOps.ToDouble(tx1) ? numOps.FromDouble(-1.0) : numOps.Zero);
            dCSq[1] = numOps.Multiply(numOps.Multiply(two, encDy), numOps.ToDouble(py1) <= numOps.ToDouble(ty1) ? numOps.FromDouble(-1.0) : numOps.Zero);
            dCSq[2] = numOps.Multiply(numOps.Multiply(two, encDx), numOps.ToDouble(px2) >= numOps.ToDouble(tx2) ? numOps.One : numOps.Zero);
            dCSq[3] = numOps.Multiply(numOps.Multiply(two, encDy), numOps.ToDouble(py2) >= numOps.ToDouble(ty2) ? numOps.One : numOps.Zero);

            // Aspect ratio penalty: v = (4/pi^2) * (atan(tw/th) - atan(pw/ph))^2
            double piSq = Math.PI * Math.PI;
            var fourOverPiSq = numOps.FromDouble(4.0 / piSq);
            double predAtan = Math.Atan(numOps.ToDouble(pw) / numOps.ToDouble(ph));
            double targAtan = Math.Atan(numOps.ToDouble(tw) / numOps.ToDouble(th));
            double atanDiff = targAtan - predAtan;
            var v = numOps.FromDouble((4.0 / piSq) * atanDiff * atanDiff);
            var alpha = numOps.Divide(v, numOps.Add(numOps.Add(numOps.Subtract(numOps.One, iou), v), eps));

            // dv/d(pw) and dv/d(ph) via atan derivative: d(atan(w/h))/dw = h/(w^2+h^2)
            double rss = numOps.ToDouble(pw) * numOps.ToDouble(pw) + numOps.ToDouble(ph) * numOps.ToDouble(ph);
            double dAtanPw = numOps.ToDouble(ph) / rss;
            double dAtanPh = -numOps.ToDouble(pw) / rss;
            // dv/d(px1) = dv/d(pw) * d(pw)/d(px1) = 2*(4/pi^2)*atanDiff*dAtanPw * (-1)
            var dV = new T[4];
            dV[0] = numOps.FromDouble(2.0 * (4.0 / piSq) * atanDiff * dAtanPw); // d(pw)/d(px1) = -1, but pw = px2-px1 so dAtanPw for pw
            dV[1] = numOps.FromDouble(2.0 * (4.0 / piSq) * atanDiff * dAtanPh);
            dV[2] = numOps.FromDouble(2.0 * (4.0 / piSq) * atanDiff * (-dAtanPw));
            dV[3] = numOps.FromDouble(2.0 * (4.0 / piSq) * atanDiff * (-dAtanPh));

            var go = gradOutput[i];
            for (int c = 0; c < 4; c++)
            {
                var dDist = numOps.Divide(numOps.Subtract(numOps.Multiply(dRho[c], cSq), numOps.Multiply(rhoSq, dCSq[c])), cSqSq);
                var totalGrad = numOps.Add(numOps.Add(numOps.Negate(iouGrad[c]), dDist), numOps.Multiply(alpha, dV[c]));
                gradPred[o + c] = numOps.Multiply(go, totalGrad);
            }
        }

        var gradTensor = new Tensor<T>(gradPred, new[] { n, 4 });
        DifferentiableOps.AccumulateGrad(grads, inputs[0], gradTensor, engine);
    }

    // Helper: max of two scalars
    /// <summary>
    /// Transposes the last two dimensions of an ND tensor.
    /// For 2D: standard transpose. For 3D+: swaps dims[-2] and dims[-1].
    /// </summary>
    private static Tensor<T> TransposeLastTwoDims(Tensor<T> tensor, IEngine engine)
    {
        if (tensor.Rank <= 2)
            return engine.TensorTranspose(tensor);

        // Build permutation: [0, 1, ..., rank-3, rank-1, rank-2]
        int rank = tensor.Rank;
        var perm = new int[rank];
        for (int i = 0; i < rank - 2; i++) perm[i] = i;
        perm[rank - 2] = rank - 1;
        perm[rank - 1] = rank - 2;
        return engine.TensorPermute(tensor, perm);
    }

    private static T MaxVal(T a, T b, INumericOperations<T> ops) =>
        ops.ToDouble(a) >= ops.ToDouble(b) ? a : b;

    // Helper: min of two scalars
    private static T MinVal(T a, T b, INumericOperations<T> ops) =>
        ops.ToDouble(a) <= ops.ToDouble(b) ? a : b;

    // =====================================================================
    // Complex Tensor Backward Functions
    // =====================================================================

    internal static void ComplexMultiplyBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TryMultilinearBackward("ComplexMultiplyBackward", ComplexMultiplyBackward, gradOutput, inputs, output, savedState, engine, grads,
                (e, xs) => e.TensorComplexMultiply(xs[0], xs[1])))
            return;
        var a = inputs[0];
        var b = inputs[1];
        var ops = MathHelper.GetNumericOperations<T>();
        int pairs = gradOutput.Length / 2;

        // d(a*b)/da = conj(b), d(a*b)/db = conj(a) — applied via chain rule
        {
            var gradA = new Tensor<T>(a._shape);
            for (int i = 0; i < pairs; i++)
            {
                int idx = i * 2;
                T gRe = gradOutput.GetFlat(idx), gIm = gradOutput.GetFlat(idx + 1);
                T bRe = b.GetFlat(idx), bIm = b.GetFlat(idx + 1);
                // grad_a = grad_out * conj(b)
                gradA.SetFlat(idx, ops.Add(ops.Multiply(gRe, bRe), ops.Multiply(gIm, bIm)));
                gradA.SetFlat(idx + 1, ops.Subtract(ops.Multiply(gIm, bRe), ops.Multiply(gRe, bIm)));
            }
            if (DifferentiableOps.IsGradientRequired(a)) DifferentiableOps.AccumulateGrad(grads, a, gradA, engine);
        }

        {
            var gradB = new Tensor<T>(b._shape);
            for (int i = 0; i < pairs; i++)
            {
                int idx = i * 2;
                T gRe = gradOutput.GetFlat(idx), gIm = gradOutput.GetFlat(idx + 1);
                T aRe = a.GetFlat(idx), aIm = a.GetFlat(idx + 1);
                // grad_b = conj(a) * grad_out
                gradB.SetFlat(idx, ops.Add(ops.Multiply(aRe, gRe), ops.Multiply(aIm, gIm)));
                gradB.SetFlat(idx + 1, ops.Subtract(ops.Multiply(aRe, gIm), ops.Multiply(aIm, gRe)));
            }
            if (DifferentiableOps.IsGradientRequired(b)) DifferentiableOps.AccumulateGrad(grads, b, gradB, engine);
        }
    }

    internal static void ComplexConjugateBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // Conjugate of conjugate gradient: negate odd indices again
        var grad = engine.TensorComplexConjugate(gradOutput);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    internal static void ComplexMagnitudeBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // d|z|/dz = z / |z|, so d|z|/d(re) = re/|z|, d|z|/d(im) = im/|z|
        var a = (Tensor<T>)savedState[0]; // original input
        var ops = MathHelper.GetNumericOperations<T>();
        int pairs = a.Length / 2;
        if (CreatesGraph)
        {
            // The kernel's g·z/(|z| + 1e-8) per (re, im) pair as recorded ops, differentiable in g and (through z and
            // |z|) in the input.
            var z = inputs[0];
            var pairShape = new[] { pairs, 2 };
            var columnShape = new[] { pairs, 1 };
            var scale = engine.TensorDivide(engine.Reshape(gradOutput, columnShape),
                engine.TensorAddScalar(engine.Reshape(output, columnShape), ops.FromDouble(1e-8)));
            var recorded = engine.TensorMultiply(engine.Reshape(z, pairShape), engine.TensorBroadcastTo(scale, pairShape));
            if (DifferentiableOps.IsGradientRequired(z)) DifferentiableOps.AccumulateGrad(grads, z, engine.Reshape(recorded, z._shape), engine);
            return;
        }

        var gradA = new Tensor<T>(a._shape);
        for (int i = 0; i < pairs; i++)
        {
            int idx = i * 2;
            T re = a.GetFlat(idx), im = a.GetFlat(idx + 1);
            T mag = output.GetFlat(i);
            T gOut = gradOutput.GetFlat(i);
            T eps = ops.FromDouble(1e-8);
            T safeMag = ops.Add(mag, eps);
            gradA.SetFlat(idx, ops.Multiply(gOut, ops.Divide(re, safeMag)));
            gradA.SetFlat(idx + 1, ops.Multiply(gOut, ops.Divide(im, safeMag)));
        }
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradA, engine);
    }

    // =====================================================================
    // CTC Loss Backward
    // =====================================================================

    internal static void CTCLossBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var logProbs = (Tensor<T>)savedState[0];
        var targets = (Tensor<int>)savedState[1];
        var inputLengths = (int[])savedState[2];
        var targetLengths = (int[])savedState[3];
        int blank = (int)savedState[4];
        if (TrySecondOrderCtcLoss(gradOutput, inputs, engine, grads, targets, inputLengths, targetLengths, blank)) return;

        // Gradient with respect to LOG-PROBABILITIES:
        //     d(-logP)/d(logProbs[t,n,k]) = -(1/P) * sum_{s : label_s == k} alpha[t,s]*beta[t,s]
        //                                 = -posterior[t,n,k]
        //
        // Not prob[t,k] - posterior[t,k]: that is the gradient with respect to the pre-softmax LOGITS (the
        // Graves-2006 form), correct only when chaining through logProbs = log_softmax(logits). TensorCTCLoss
        // consumes logProbs DIRECTLY, so the extra prob term does not belong here (it gave classes absent from
        // the target a spurious non-zero gradient).
        //
        // The posteriors come from the engine op that shares the loss's lattice (CtcLattice), so they run on the
        // device on a GPU engine; times past an item's input length get zero.
        var gamma = engine.TensorCTCLabelPosteriors(logProbs, targets, inputLengths, targetLengths, blank);
        // Broadcast explicitly: the [1, N, 1] scale against [T, N, C] would throw under a caller's ShapePolicy.Strict().
        var scale = engine.Reshape(engine.TensorNegate(gradOutput), new[] { 1, logProbs._shape[1], 1 });
        var grad = engine.TensorMultiply(gamma, engine.TensorBroadcastTo(scale, gamma._shape));

        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // ──────────────────────────────────────────────────────────────
    // Gated Linear Units: delegate to engine IEngine backward methods
    // (GPU-compatible — engine dispatches to GPU when active)
    // ──────────────────────────────────────────────────────────────

    /// <summary>GLU backward via engine.GLUBackward</summary>
    internal static void GLUBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var dim = (int)savedState[0];
        // Under create-graph: differentiate a ⊙ sigmoid(b), the two halves along dim, as recorded ops.
        var glu = inputs[0];
        if (CreatesGraph && GLUBackwardCreateGraph(gradOutput, inputs, engine, grads, glu, dim))
            return;
        var grad = engine.GLUBackward(gradOutput, inputs[0], dim);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of GLUBackward, kept out of it so its first-order path allocates no closure.
    private static bool GLUBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T> glu,
            int dim)
        => TryCompositeBackward(gradOutput, inputs, engine, grads, e =>
            {
                int half = glu._shape[dim] / 2;
                return e.TensorMultiply(e.TensorNarrow(glu, dim, 0, half), e.TensorSigmoid(e.TensorNarrow(glu, dim, half, half)));
            });

    /// <summary>Sparsemax backward via engine.SparsemaxBackward</summary>
    internal static void SparsemaxBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var axis = (int)savedState[0];
        // Projection onto the support with its mean removed: linear in g, symmetric, and fixed while the support is,
        // so it is its own adjoint and has no second derivative in x (as torch's sparsemax).
        var grad = CreatesGraph ? SparsemaxBackwardCreateGraph(gradOutput, engine, output, axis) : engine.SparsemaxBackward(gradOutput, output, axis);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of SparsemaxBackward, kept out of it so its first-order path allocates no closure.
    private static Tensor<T> SparsemaxBackwardCreateGraph(
            Tensor<T> gradOutput,
            IEngine engine,
            Tensor<T> output,
            int axis)
        => DiagonalLinearGrad("SparsemaxBackward", gradOutput, engine, (e, w) => e.SparsemaxBackward(w, output, axis));

    /// <summary>TaylorSoftmax backward via engine.TaylorSoftmaxBackward</summary>
    internal static void TaylorSoftmaxBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var order = (int)savedState[0];
        var axis = (int)savedState[1];
        // Under create-graph: differentiate the forward as recorded ops, f = Σ_{n≤order} (x - max)ⁿ/n!, y = f / Σ f.
        var taylorInput = inputs[0];
        if (CreatesGraph && TaylorSoftmaxBackwardCreateGraph(gradOutput, inputs, engine, grads, axis, taylorInput, order))
            return;
        var grad = engine.TaylorSoftmaxBackward(gradOutput, inputs[0], output, order, axis);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of TaylorSoftmaxBackward, kept out of it so its first-order path allocates no closure.
    private static bool TaylorSoftmaxBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int axis,
            Tensor<T> taylorInput,
            int order)
        => TryCompositeBackward(gradOutput, inputs, engine, grads, e =>
            {
                var ops = MathHelper.GetNumericOperations<T>();
                int ax = axis < 0 ? axis + taylorInput.Rank : axis;
                var shape = taylorInput._shape;
                var shifted = e.TensorSubtract(taylorInput, e.TensorBroadcastTo(e.ReduceMax(taylorInput, new[] { ax }, keepDims: true), shape));
                var f = e.TensorAddScalar(e.TensorMultiplyScalar(shifted, ops.Zero), ops.One);
                var power = shifted;
                var inverseFactorials = new double[order + 1];
                inverseFactorials[0] = 1;
                for (int n = 1; n <= order; n++) inverseFactorials[n] = inverseFactorials[n - 1] / n;
                var coefficients = RoIAlignPlan.FromDoubles<T>(inverseFactorials, new[] { order + 1 });
                for (int n = 1; n <= order; n++)
                {
                    if (n > 1) power = e.TensorMultiply(power, shifted);
                    f = e.TensorAdd(f, e.TensorMultiplyScalar(power, coefficients.GetFlat(n)));
                }
                return e.TensorDivide(f, e.TensorBroadcastTo(e.ReduceSum(f, new[] { ax }, keepDims: true), shape));
            });

    /// <summary>SphericalSoftmax backward via engine.SphericalSoftmaxBackward</summary>
    internal static void SphericalSoftmaxBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var axis = (int)savedState[0];
        // Under create-graph: differentiate softmax(x / ‖x‖₂) along the axis as recorded ops.
        var sphericalInput = inputs[0];
        if (CreatesGraph && SphericalSoftmaxBackwardCreateGraph(gradOutput, inputs, engine, grads, axis, sphericalInput))
            return;
        var grad = engine.SphericalSoftmaxBackward(gradOutput, inputs[0], output, axis);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of SphericalSoftmaxBackward, kept out of it so its first-order path allocates no closure.
    private static bool SphericalSoftmaxBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int axis,
            Tensor<T> sphericalInput)
        => TryCompositeBackward(gradOutput, inputs, engine, grads, e =>
            {
                int ax = axis < 0 ? axis + sphericalInput.Rank : axis;
                var norm = e.TensorSqrt(e.ReduceSum(e.TensorMultiply(sphericalInput, sphericalInput), new[] { ax }, keepDims: true));
                return e.Softmax(e.TensorDivide(sphericalInput, e.TensorBroadcastTo(norm, sphericalInput._shape)), ax);
            });

    // ──────────────────────────────────────────────────────────────
    // Pooling & Convolution backward: delegate to engine methods
    // ──────────────────────────────────────────────────────────────

    /// <summary>MaxPool2D with indices backward via engine</summary>
    internal static void MaxPool2DWithIndicesBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var maxIndices = (int[,,,,])savedState[0];
        var inputShape = inputs[0]._shape;
        var poolSize = (int[])savedState[1];
        var stride = (int[])savedState[2];
        if (CreatesGraph && TrySelectionBackward("MaxPool2DBackward", gradOutput, inputs[0],
                MaxPool2DGlobalIndices(maxIndices, inputShape), engine, grads))
            return;
        var grad = engine.MaxPool2DBackward(gradOutput, maxIndices, inputShape, poolSize, stride);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>AvgPool3D backward via engine</summary>
    internal static void AvgPool3DBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var inputShape = inputs[0]._shape;
        var poolSize = (int[])savedState[0];
        var stride = (int[])savedState[1];
        var padding = (int[])savedState[2];
        if (CreatesGraph && AvgPool3DBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, poolSize, stride, padding))
            return;
        var grad = engine.AvgPool3DBackward(gradOutput, inputShape, poolSize, stride, padding);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of AvgPool3DBackward, kept out of it so its first-order path allocates no closure.
    private static bool AvgPool3DBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int[] poolSize,
            int[] stride,
            int[] padding)
        => TryLinearBackward("AvgPool3DBackward", AvgPool3DBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => e.AvgPool3D(w, poolSize, stride, padding));

    /// <summary>MaxPool3D backward via engine</summary>
    internal static void MaxPool3DBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var maxIndices = (int[,,,,,])savedState[0];
        var inputShape = inputs[0]._shape;
        var poolSize = (int[])savedState[1];
        var stride = (int[])savedState[2];
        if (CreatesGraph && TrySelectionBackward("MaxPool3DBackward", gradOutput, inputs[0],
                MaxPool3DGlobalIndices(maxIndices, inputShape), engine, grads))
            return;
        var grad = engine.MaxPool3DBackward(gradOutput, maxIndices, inputShape, poolSize, stride);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>MaxPool3D backward with tensor-resident flat spatial indices.</summary>
    internal static void MaxPool3DTensorIndicesBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var maxIndices = (Tensor<int>)savedState[0];
        var inputShape = inputs[0]._shape;
        var poolSize = (int[])savedState[1];
        var stride = (int[])savedState[2];
        if (CreatesGraph && TrySelectionBackward("MaxPool3DBackward", gradOutput, inputs[0],
                PlaneTensorIndicesToGlobal(maxIndices, gradOutput._shape, inputShape, 3), engine, grads))
            return;
        var grad = engine.MaxPool3DBackwardWithTensorIndices(
            gradOutput, maxIndices, inputShape, poolSize, stride);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>DepthwiseConv2D backward via engine backward helpers</summary>
    internal static void DepthwiseConv2DBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var stride = (int[])savedState[0];
        var padding = (int[])savedState[1];
        if (CreatesGraph && DepthwiseConv2DBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, stride, padding))
            return;
        var inputGrad = engine.DepthwiseConv2DBackwardInput(gradOutput, inputs[1], inputs[0]._shape, stride, padding);
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGrad, engine);
        var kernelGrad = engine.DepthwiseConv2DBackwardKernel(gradOutput, inputs[0], inputs[1]._shape, stride, padding);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], kernelGrad, engine);
    }

    // The create-graph path of DepthwiseConv2DBackward, kept out of it so its first-order path allocates no closure.
    private static bool DepthwiseConv2DBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int[] stride,
            int[] padding)
        => TryMultilinearBackward("DepthwiseConv2D", DepthwiseConv2DBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, x) => e.DepthwiseConv2D(x[0], x[1], stride, padding));

    /// <summary>
    /// Backward of a depthwise convolution with its channel bias added (inputs: x, kernel, bias): the bias gradient as
    /// <see cref="ChannelBiasAddBackward"/> reduces it, then <see cref="DepthwiseConv2DBackward"/> on the same gradient.
    /// </summary>
    internal static void DepthwiseConv2DBiasBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (DifferentiableOps.IsGradientRequired(inputs[2]))
            DifferentiableOps.AccumulateGrad(grads, inputs[2], engine.ReduceSum(gradOutput, new[] { 0, 2, 3 }), engine);
        DepthwiseConv2DBackward(gradOutput, new[] { inputs[0], inputs[1] }, output, savedState, engine, grads);
    }

    /// <summary>ConvTranspose3D backward via engine backward helpers</summary>
    internal static void ConvTranspose3DBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var stride = (int[])savedState[0];
        var padding = (int[])savedState[1];
        var outputPadding3D = TransposedConvOutputPadding(gradOutput._shape, inputs[0]._shape, inputs[1]._shape, stride, padding);
        if (CreatesGraph && ConvTranspose3DBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, stride, padding, outputPadding3D))
            return;
        var inputGrad = engine.ConvTranspose3DBackwardInput(gradOutput, inputs[1], inputs[0]._shape, stride, padding);
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGrad, engine);
        var kernelGrad = engine.ConvTranspose3DBackwardKernel(gradOutput, inputs[0], inputs[1]._shape, stride, padding);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], kernelGrad, engine);
    }

    // The create-graph path of ConvTranspose3DBackward, kept out of it so its first-order path allocates no closure.
    private static bool ConvTranspose3DBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int[] stride,
            int[] padding,
            int[] outputPadding3D)
        => TryMultilinearBackward("ConvTranspose3D", ConvTranspose3DBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, x) => e.ConvTranspose3D(x[0], x[1], stride, padding, outputPadding3D));

    /// <summary>Upsample3D backward via engine</summary>
    internal static void Upsample3DBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var inputShape = inputs[0]._shape;
        var scaleD = (int)savedState[0];
        var scaleH = (int)savedState[1];
        var scaleW = (int)savedState[2];
        if (CreatesGraph && Upsample3DBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, scaleD, scaleH, scaleW))
            return;
        var grad = engine.Upsample3DBackward(gradOutput, inputShape, scaleD, scaleH, scaleW);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of Upsample3DBackward, kept out of it so its first-order path allocates no closure.
    private static bool Upsample3DBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int scaleD,
            int scaleH,
            int scaleW)
        => TryLinearBackward("Upsample3DBackward", Upsample3DBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, v) => e.Upsample3D(v, scaleD, scaleH, scaleW));

    /// <summary>PixelShuffle backward via engine</summary>
    internal static void PixelShuffleBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var inputShape = inputs[0]._shape;
        var upscaleFactor = (int)savedState[0];
        if (CreatesGraph && PixelShuffleBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, upscaleFactor))
            return;
        var grad = engine.PixelShuffleBackward(gradOutput, inputShape, upscaleFactor);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of PixelShuffleBackward, kept out of it so its first-order path allocates no closure.
    private static bool PixelShuffleBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int upscaleFactor)
        => TryLinearBackward("PixelShuffleBackward", PixelShuffleBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => e.PixelShuffle(w, upscaleFactor));

    /// <summary>Crop backward via engine</summary>
    internal static void CropBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var inputShape = inputs[0]._shape;
        var top = (int)savedState[0];
        var left = (int)savedState[1];
        int cropRank = gradOutput.Rank;
        int cropHeight = gradOutput._shape[cropRank - 2], cropWidth = gradOutput._shape[cropRank - 1];
        // Under create-graph: the zero-pad back is linear in the upstream gradient; its adjoint is the crop itself.
        if (CreatesGraph && CropBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, top, left, cropHeight, cropWidth))
            return;
        var grad = engine.CropBackward(gradOutput, inputShape, top, left);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of CropBackward, kept out of it so its first-order path allocates no closure.
    private static bool CropBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int top,
            int left,
            int cropHeight,
            int cropWidth)
        => TryLinearBackward("CropBackward", CropBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => e.Crop(w, top, left, cropHeight, cropWidth));

    /// <summary>Pad backward via engine</summary>
    internal static void PadBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var inputShape = inputs[0]._shape;
        var padTop = (int)savedState[0];
        var padLeft = (int)savedState[1];
        int rank = inputShape.Length;
        var gradOutputShape = gradOutput._shape;
        if (CreatesGraph && PadBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, padTop, gradOutputShape, rank, inputShape, padLeft))
            return;
        var grad = engine.PadBackward(gradOutput, padTop, padLeft, inputShape);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of PadBackward, kept out of it so its first-order path allocates no closure.
    private static bool PadBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int padTop,
            int[] gradOutputShape,
            int rank,
            int[] inputShape,
            int padLeft)
        => TryLinearBackward("PadBackward", PadBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => e.Pad(w, padTop, gradOutputShape[rank - 2] - inputShape[rank - 2] - padTop,
                padLeft, gradOutputShape[rank - 1] - inputShape[rank - 1] - padLeft, MathHelper.GetNumericOperations<T>().Zero));

    /// <summary>LocallyConnectedConv2D backward via engine backward helpers</summary>
    internal static void LocallyConnectedConv2DBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var stride = (int[])savedState[0];
        if (inputs.Length > 2 && DifferentiableOps.IsGradientRequired(inputs[2])) // one bias per output channel
        {
            var biasGrad = engine.ReduceSum(gradOutput, new[] { 0, 2, 3 });
            if (inputs[2].Rank != 1) biasGrad = engine.Reshape(biasGrad, inputs[2]._shape);
            DifferentiableOps.AccumulateGrad(grads, inputs[2], biasGrad, engine);
        }
        bool needInput = DifferentiableOps.IsGradientRequired(inputs[0]);
        bool needWeights = DifferentiableOps.IsGradientRequired(inputs[1]);
        if (!needInput && !needWeights) return;
        if (CreatesGraph && LocallyConnectedConv2DBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, stride))
            return;
        if (needInput)
        {
            var inputGrad = engine.LocallyConnectedConv2DBackwardInput(gradOutput, inputs[1], inputs[0]._shape, stride);
            DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGrad, engine);
        }
        if (needWeights)
        {
            var weightsGrad = engine.LocallyConnectedConv2DBackwardWeights(gradOutput, inputs[0], inputs[1]._shape, stride);
            DifferentiableOps.AccumulateGrad(grads, inputs[1], weightsGrad, engine);
        }
    }

    // The create-graph path of LocallyConnectedConv2DBackward, kept out of it so its first-order path allocates no closure.
    private static bool LocallyConnectedConv2DBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int[] stride)
        // Without the bias: the op is a product of the first two inputs only.
        => TryMultilinearBackward("LocallyConnectedConv2D", LocallyConnectedConv2DBackward, gradOutput,
            new[] { inputs[0], inputs[1] }, output, savedState, engine, grads,
            (e, x) => e.LocallyConnectedConv2D(x[0], x[1], null, stride));

    /// <summary>RBFKernel backward via engine</summary>
    internal static void RBFKernelBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // inputs: [0]=input, [1]=centers, [2]=epsilons
        // RBFKernelBackward signature: (gradOutput, input, centers, epsilons, output)
        if (TrySecondOrderRBFKernel(gradOutput, inputs, engine, grads)) return;
        var (gradX, gradCenters, gradEpsilons) = engine.RBFKernelBackward(gradOutput, inputs[0], inputs[1], inputs[2], output);
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradX, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradCenters, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[2])) DifferentiableOps.AccumulateGrad(grads, inputs[2], gradEpsilons, engine);
    }

    /// <summary>
    /// OctonionMatMulTensor backward. Forward: output[b,o,:] = sum_i(weight[o,i,:] * input[b,i,:]).
    /// Gradients use the 8x8 Jacobians of octonion multiplication (non-commutative).
    /// For r = w * x: dR/dX = Jacobian_B(w), dR/dW = Jacobian_A(x).
    /// gradInput[b,i,:] = sum_o (J_B(w[o,i])^T @ gradOut[b,o,:])
    /// gradWeight[o,i,:] = sum_b (J_A(x[b,i])^T @ gradOut[b,o,:])
    /// </summary>
    internal static void OctonionMatMulBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TryMultilinearBackward("OctonionMatMulBackward", OctonionMatMulBackward, gradOutput, inputs, output, savedState, engine, grads,
                (e, xs) => e.OctonionMatMulTensor(xs[0], xs[1])))
            return;
        var input = inputs[0];  // [batch, inputFeatures, 8]
        var weight = inputs[1]; // [outputFeatures, inputFeatures, 8]
        var numOps = MathHelper.GetNumericOperations<T>();

        int batch = input._shape[0];
        int inputFeatures = input._shape[1];
        int outputFeatures = weight._shape[0];

        var gradInput = new Tensor<T>(input._shape);
        var gradWeight = new Tensor<T>(weight._shape);

        var w = new double[8];
        var x = new double[8];
        var g = new double[8];
        var jac = new double[64]; // 8x8 Jacobian

        for (int b = 0; b < batch; b++)
        {
            for (int i = 0; i < inputFeatures; i++)
            {
                for (int o = 0; o < outputFeatures; o++)
                {
                    // Load weight[o, i, :] and input[b, i, :] and gradOutput[b, o, :]
                    for (int c = 0; c < 8; c++)
                    {
                        w[c] = numOps.ToDouble(weight[o, i, c]);
                        x[c] = numOps.ToDouble(input[b, i, c]);
                        g[c] = numOps.ToDouble(gradOutput[b, o, c]);
                    }

                    // gradInput += J_B(w)^T @ gradOut  (Jacobian of r=w*x w.r.t. x, transposed)
                    OctonionJacobianB(w, jac);
                    for (int ci = 0; ci < 8; ci++)
                    {
                        double sum = 0;
                        for (int co = 0; co < 8; co++)
                            sum += jac[co * 8 + ci] * g[co]; // J^T: column ci of J = row ci of J^T
                        gradInput[b, i, ci] = numOps.Add(gradInput[b, i, ci], numOps.FromDouble(sum));
                    }

                    // gradWeight += J_A(x)^T @ gradOut  (Jacobian of r=w*x w.r.t. w, transposed)
                    OctonionJacobianA(x, jac);
                    for (int ci = 0; ci < 8; ci++)
                    {
                        double sum = 0;
                        for (int co = 0; co < 8; co++)
                            sum += jac[co * 8 + ci] * g[co];
                        gradWeight[o, i, ci] = numOps.Add(gradWeight[o, i, ci], numOps.FromDouble(sum));
                    }
                }
            }
        }

        if (DifferentiableOps.IsGradientRequired(input)) DifferentiableOps.AccumulateGrad(grads, input, gradInput, engine);
        if (DifferentiableOps.IsGradientRequired(weight)) DifferentiableOps.AccumulateGrad(grads, weight, gradWeight, engine);
    }

    /// <summary>Jacobian of r = a * b w.r.t. a (left factor). 8x8 row-major.</summary>
    private static void OctonionJacobianA(double[] b, double[] jac)
    {
        // Row 0: r0 = a0*b0 - a1*b1 - a2*b2 - a3*b3 - a4*b4 - a5*b5 - a6*b6 - a7*b7
        jac[0] = b[0]; jac[1] = -b[1]; jac[2] = -b[2]; jac[3] = -b[3]; jac[4] = -b[4]; jac[5] = -b[5]; jac[6] = -b[6]; jac[7] = -b[7];
        // Row 1: r1 = a0*b1 + a1*b0 + a2*b3 - a3*b2 + a4*b5 - a5*b4 - a6*b7 + a7*b6
        jac[8] = b[1]; jac[9] = b[0]; jac[10] = b[3]; jac[11] = -b[2]; jac[12] = b[5]; jac[13] = -b[4]; jac[14] = -b[7]; jac[15] = b[6];
        // Row 2: r2 = a0*b2 - a1*b3 + a2*b0 + a3*b1 + a4*b6 + a5*b7 - a6*b4 - a7*b5
        jac[16] = b[2]; jac[17] = -b[3]; jac[18] = b[0]; jac[19] = b[1]; jac[20] = b[6]; jac[21] = b[7]; jac[22] = -b[4]; jac[23] = -b[5];
        // Row 3: r3 = a0*b3 + a1*b2 - a2*b1 + a3*b0 + a4*b7 - a5*b6 + a6*b5 - a7*b4
        jac[24] = b[3]; jac[25] = b[2]; jac[26] = -b[1]; jac[27] = b[0]; jac[28] = b[7]; jac[29] = -b[6]; jac[30] = b[5]; jac[31] = -b[4];
        // Row 4: r4 = a0*b4 - a1*b5 - a2*b6 - a3*b7 + a4*b0 + a5*b1 + a6*b2 + a7*b3
        jac[32] = b[4]; jac[33] = -b[5]; jac[34] = -b[6]; jac[35] = -b[7]; jac[36] = b[0]; jac[37] = b[1]; jac[38] = b[2]; jac[39] = b[3];
        // Row 5: r5 = a0*b5 + a1*b4 - a2*b7 + a3*b6 - a4*b1 + a5*b0 - a6*b3 + a7*b2
        jac[40] = b[5]; jac[41] = b[4]; jac[42] = -b[7]; jac[43] = b[6]; jac[44] = -b[1]; jac[45] = b[0]; jac[46] = -b[3]; jac[47] = b[2];
        // Row 6: r6 = a0*b6 + a1*b7 + a2*b4 - a3*b5 - a4*b2 + a5*b3 + a6*b0 - a7*b1
        jac[48] = b[6]; jac[49] = b[7]; jac[50] = b[4]; jac[51] = -b[5]; jac[52] = -b[2]; jac[53] = b[3]; jac[54] = b[0]; jac[55] = -b[1];
        // Row 7: r7 = a0*b7 - a1*b6 + a2*b5 + a3*b4 - a4*b3 - a5*b2 + a6*b1 + a7*b0
        jac[56] = b[7]; jac[57] = -b[6]; jac[58] = b[5]; jac[59] = b[4]; jac[60] = -b[3]; jac[61] = -b[2]; jac[62] = b[1]; jac[63] = b[0];
    }

    /// <summary>Jacobian of r = a * b w.r.t. b (right factor). 8x8 row-major.</summary>
    private static void OctonionJacobianB(double[] a, double[] jac)
    {
        // Row 0: r0 = a0*b0 - a1*b1 - a2*b2 - a3*b3 - a4*b4 - a5*b5 - a6*b6 - a7*b7
        jac[0] = a[0]; jac[1] = -a[1]; jac[2] = -a[2]; jac[3] = -a[3]; jac[4] = -a[4]; jac[5] = -a[5]; jac[6] = -a[6]; jac[7] = -a[7];
        // Row 1: r1 = a0*b1 + a1*b0 + a2*b3 - a3*b2 + a4*b5 - a5*b4 - a6*b7 + a7*b6
        jac[8] = a[1]; jac[9] = a[0]; jac[10] = -a[3]; jac[11] = a[2]; jac[12] = -a[5]; jac[13] = a[4]; jac[14] = a[7]; jac[15] = -a[6];
        // Row 2
        jac[16] = a[2]; jac[17] = a[3]; jac[18] = a[0]; jac[19] = -a[1]; jac[20] = -a[6]; jac[21] = -a[7]; jac[22] = a[4]; jac[23] = a[5];
        // Row 3
        jac[24] = a[3]; jac[25] = -a[2]; jac[26] = a[1]; jac[27] = a[0]; jac[28] = -a[7]; jac[29] = a[6]; jac[30] = -a[5]; jac[31] = a[4];
        // Row 4
        jac[32] = a[4]; jac[33] = a[5]; jac[34] = a[6]; jac[35] = a[7]; jac[36] = a[0]; jac[37] = -a[1]; jac[38] = -a[2]; jac[39] = -a[3];
        // Row 5
        jac[40] = a[5]; jac[41] = -a[4]; jac[42] = a[7]; jac[43] = -a[6]; jac[44] = a[1]; jac[45] = a[0]; jac[46] = a[3]; jac[47] = -a[2];
        // Row 6
        jac[48] = a[6]; jac[49] = -a[7]; jac[50] = -a[4]; jac[51] = a[5]; jac[52] = a[2]; jac[53] = -a[3]; jac[54] = a[0]; jac[55] = a[1];
        // Row 7
        jac[56] = a[7]; jac[57] = a[6]; jac[58] = -a[5]; jac[59] = -a[4]; jac[60] = a[3]; jac[61] = a[2]; jac[62] = -a[1]; jac[63] = a[0];
    }

    /// <summary>TensorBinaryCrossEntropy backward via engine</summary>
    internal static void BinaryCrossEntropyBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        if (TrySecondOrderBinaryCrossEntropy(gradOutput, inputs, engine, grads, (double)savedState[0])) return;
        var epsilon = numOps.FromDouble((double)savedState[0]);
        var grad = engine.TensorBinaryCrossEntropyBackward(inputs[0], inputs[1], epsilon);
        var scaledGrad = engine.TensorMultiply(gradOutput, grad);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], scaledGrad, engine);
    }

    /// <summary>TensorTrilinearInterpolate backward via engine</summary>
    internal static void TrilinearInterpolateBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var positions = (Tensor<T>)savedState[0];
        // Linear in the grid values (the positions are not differentiated).
        if (CreatesGraph && TrilinearInterpolateBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, positions))
            return;
        var grad = engine.TensorTrilinearInterpolateBackward(gradOutput, inputs[0], positions);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of TrilinearInterpolateBackward, kept out of it so its first-order path allocates no closure.
    private static bool TrilinearInterpolateBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T> positions)
        => TryLinearBackward("TrilinearInterpolateBackward", TrilinearInterpolateBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, v) => e.TensorTrilinearInterpolate(v, positions));

    /// <summary>ReduceMax backward: gradient flows only to the max element</summary>
    internal static void ReduceMaxBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // A compiled GPU replay keeps the argmax on the device (relative positions along the reduced axes).
        if (savedState[0] is Tensor<int> deviceIndices)
        {
            ReduceMaxTensorIndicesBackward(gradOutput, inputs, output, new object[] { deviceIndices, savedState[1] }, engine, grads);
            return;
        }
        var maxIndices = (int[])savedState[0];
        var inputShape = inputs[0]._shape;
        var gradOutputShape = gradOutput._shape;
        // The gradient is the upstream gradient scattered to each output's argmax (flat input index); its adjoint is
        // the gather at those indices.
        var grad = CreatesGraph ? ReduceMaxBackwardCreateGraph(gradOutput, engine, maxIndices, inputShape, gradOutputShape) : engine.ReduceMaxBackward(gradOutput, maxIndices, inputShape);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of ReduceMaxBackward, kept out of it so its first-order path allocates no closure.
    private static Tensor<T> ReduceMaxBackwardCreateGraph(
            Tensor<T> gradOutput,
            IEngine engine,
            int[] maxIndices,
            int[] inputShape,
            int[] gradOutputShape)
        => LinearGrad("ReduceMaxBackward", gradOutput,
            () => engine.ReduceMaxBackward(gradOutput, maxIndices, inputShape),
            (e, w) => ToShape(e, e.TensorTake(w, new Tensor<int>((int[])maxIndices.Clone(), new[] { maxIndices.Length })), gradOutputShape));

    /// <summary>ReduceMax backward with tensor-resident relative argmax positions.</summary>
    internal static void ReduceMaxTensorIndicesBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var maxIndices = (Tensor<int>)savedState[0];
        var axes = (int[])savedState[1];
        var inputShape = inputs[0]._shape;
        var gradOutputShape = gradOutput._shape;
        Tensor<T> grad;
        if (CreatesGraph)
        {
            // The upstream gradient routed to each output's argmax: broadcast(g) ⊙ M with M = that routing of ones.
            // Its adjoint sums w ⊙ M over the reduced axes.
            Tensor<T> selection;
            using (new NoGradScope<T>())
            {
                var ones = new Tensor<T>((int[])gradOutputShape.Clone());
                ones.Fill(MathHelper.GetNumericOperations<T>().One);
                selection = engine.ReduceMaxBackwardWithTensorIndices(ones, maxIndices, inputShape, axes);
            }
            grad = (CreatesGraph ? ReduceMaxTensorIndicesBackwardCreateGraph(gradOutput, engine, maxIndices, inputShape, axes, selection, gradOutputShape) : engine.ReduceMaxBackwardWithTensorIndices(gradOutput, maxIndices, inputShape, axes));
        }
        else
        {
            grad = engine.ReduceMaxBackwardWithTensorIndices(gradOutput, maxIndices, inputShape, axes);
        }
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of ReduceMaxTensorIndicesBackward, kept out of it so its first-order path allocates no closure.
    private static Tensor<T> ReduceMaxTensorIndicesBackwardCreateGraph(
            Tensor<T> gradOutput,
            IEngine engine,
            Tensor<int> maxIndices,
            int[] inputShape,
            int[] axes,
            Tensor<T> selection,
            int[] gradOutputShape)
        => LinearGrad("ReduceMaxBackward", gradOutput,
            () => engine.ReduceMaxBackwardWithTensorIndices(gradOutput, maxIndices, inputShape, axes),
            (e, w) => ToShape(e, e.ReduceSum(e.TensorMultiply(w, selection), axes, keepDims: true), gradOutputShape));

    /// <summary>ReduceVariance backward via engine</summary>
    internal static void ReduceVarianceBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var axes = (int[])savedState[0];
        var mean = (Tensor<T>)savedState[1];
        // Under create-graph: differentiate mean((x - mean(x))²) over the axes as recorded ops (ReduceStd, TensorStd
        // and TensorVar are built on this op, so they follow).
        var varianceInput = inputs[0];
        var varianceShape = output._shape;
        if (CreatesGraph && ReduceVarianceBackwardCreateGraph(gradOutput, inputs, engine, grads, varianceInput, axes, varianceShape))
            return;
        var grad = engine.ReduceVarianceBackward(gradOutput, inputs[0], mean, axes);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of ReduceVarianceBackward, kept out of it so its first-order path allocates no closure.
    private static bool ReduceVarianceBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T> varianceInput,
            int[] axes,
            int[] varianceShape)
        => TryCompositeBackward(gradOutput, inputs, engine, grads, e =>
            {
                var centered = e.TensorSubtract(varianceInput,
                    e.TensorBroadcastTo(e.ReduceMean(varianceInput, axes, keepDims: true), varianceInput._shape));
                return ToShape(e, e.ReduceMean(e.TensorMultiply(centered, centered), axes, keepDims: true), varianceShape);
            });

    /// <summary>ReduceLogVariance backward via engine</summary>
    internal static void ReduceLogVarianceBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var axes = (int[])savedState[0];
        var mean = (Tensor<T>)savedState[1];
        var variance = (Tensor<T>)savedState[2];
        if (TrySecondOrderReduceLogVariance(gradOutput, inputs, engine, grads, axes, variance)) return;
        var grad = engine.ReduceLogVarianceBackward(gradOutput, inputs[0], mean, variance, axes);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>ScatterMean backward via engine</summary>
    internal static void ScatterMeanBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var indices = (Tensor<int>)savedState[0];
        var counts = (Tensor<int>)savedState[1];
        var sourceShape = inputs[0]._shape;
        int scatterDim = SavedScatterDim(savedState, 2);
        if (CreatesGraph)
        {
            // Each source row reads its group's gradient divided by the group size: a recorded sparse map.
            var countData = counts.ReadFlattened().Span;
            var (to, from, groups) = ScatterRows(indices, sourceShape, gradOutput._shape[scatterDim], scatterDim);
            var coef = new double[to.Length];
            for (int k = 0; k < coef.Length; k++)
            {
                // counts holds one entry per output element, or one per group along the scatter axis.
                int count = countData.Length == gradOutput.Length ? countData[from[k]] : countData[groups[k]];
                coef[k] = count > 0 ? 1.0 / count : 1.0;
            }
            DifferentiableOps.AccumulateGrad(grads, inputs[0], SparseMap(gradOutput, (int[])sourceShape.Clone(), to, from, coef), engine);
            return;
        }
        var grad = engine.ScatterMeanBackward(gradOutput, indices, counts, sourceShape, scatterDim);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The group routing of a scatter along dim: source element (outer, d, inner) and its output element
    // (outer, indices[d], inner), as (source flat index, output flat index, group = indices[d]) triples for the
    // in-range indices. The routing used to assume dim 0, so a scatter along any other axis had its gradient sent to
    // the wrong elements (and out of range).
    private static (int[] Source, int[] Output, int[] Group) ScatterRows(Tensor<int> indices, int[] sourceShape, int outputDimSize, int dim = 0)
    {
        var idx = indices.ReadFlattened().Span;
        int rows = sourceShape[dim];
        int inner = 1;
        for (int d = dim + 1; d < sourceShape.Length; d++) inner *= sourceShape[d];
        int outer = 1;
        for (int d = 0; d < dim; d++) outer *= sourceShape[d];
        var src = new List<int>(outer * rows * inner);
        var dst = new List<int>(outer * rows * inner);
        var group = new List<int>(outer * rows * inner);
        for (int o = 0; o < outer; o++)
        {
            for (int d = 0; d < rows; d++)
            {
                int t = idx[d % idx.Length];
                if (t < 0 || t >= outputDimSize) continue;
                for (int k = 0; k < inner; k++)
                {
                    src.Add((o * rows + d) * inner + k);
                    dst.Add((o * outputDimSize + t) * inner + k);
                    group.Add(t);
                }
            }
        }
        return (src.ToArray(), dst.ToArray(), group.ToArray());
    }

    // The scatter axis a recorded scatter saved (older recordings saved none: dim 0).
    private static int SavedScatterDim(object[] savedState, int index) =>
        savedState.Length > index && savedState[index] is int dim ? dim : 0;

    /// <summary>ScatterMax backward via engine</summary>
    internal static void ScatterMaxBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var indices = (Tensor<int>)savedState[0];
        var argmax = (Tensor<int>)savedState[1];
        var sourceShape = inputs[0]._shape;
        int scatterDim = SavedScatterDim(savedState, 2);
        if (CreatesGraph)
        {
            // Each group's gradient goes to its winning source element (fixed by the forward): the kernel's routing of
            // ones marks the winners, and the same routing of g is a recorded sparse map.
            Tensor<T> winners;
            using (new NoGradScope<T>())
            {
                var ones = new Tensor<T>((int[])gradOutput._shape.Clone());
                ones.Fill(MathHelper.GetNumericOperations<T>().One);
                winners = engine.ScatterMaxBackward(ones, argmax, sourceShape, scatterDim);
            }
            var won = RoIAlignPlan.ToDoubles(winners);
            var (src, dst, _) = ScatterRows(indices, sourceShape, gradOutput._shape[scatterDim], scatterDim);
            var to = new List<int>(src.Length);
            var from = new List<int>(src.Length);
            for (int k = 0; k < src.Length; k++)
                if (won[src[k]] != 0) { to.Add(src[k]); from.Add(dst[k]); }
            DifferentiableOps.AccumulateGrad(grads, inputs[0],
                SparseMap(gradOutput, (int[])sourceShape.Clone(), to.ToArray(), from.ToArray(), null), engine);
            return;
        }
        var grad = engine.ScatterMaxBackward(gradOutput, argmax, sourceShape, scatterDim);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>ScatterSoftmax backward via engine</summary>
    internal static void ScatterSoftmaxBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var indices = (Tensor<int>)savedState[0];
        var softmaxSource = inputs[0];
        int scatterDim = SavedScatterDim(savedState, 1);
        // Under create-graph: differentiate y = e / (group sum of e gathered back), e = exp(x - c), c each group's
        // max as a constant shift (it cancels), with the group sum and gather as recorded sparse maps.
        if (CreatesGraph && ScatterSoftmaxBackwardCreateGraph(gradOutput, inputs, engine, grads, softmaxSource, indices, scatterDim))
            return;
        var grad = engine.ScatterSoftmaxBackward(gradOutput, output, indices, scatterDim);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of ScatterSoftmaxBackward, kept out of it so its first-order path allocates no closure.
    private static bool ScatterSoftmaxBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T> softmaxSource,
            Tensor<int> indices,
            int scatterDim)
        => TryCompositeBackward(gradOutput, inputs, engine, grads, e =>
            {
                var shape = softmaxSource._shape;
                var idx = indices.ReadFlattened().Span;
                int groupCount = 0;
                for (int i = 0; i < idx.Length; i++) groupCount = Math.Max(groupCount, idx[i] + 1);
                var (src, dst, _) = ScatterRows(indices, shape, groupCount, scatterDim);
                var x = RoIAlignPlan.ToDoubles(softmaxSource);
                var groupShape = (int[])shape.Clone();
                groupShape[scatterDim] = groupCount;
                var max = new double[ShapeLength(groupShape)];
                for (int i = 0; i < max.Length; i++) max[i] = double.NegativeInfinity;
                for (int k = 0; k < src.Length; k++) max[dst[k]] = Math.Max(max[dst[k]], x[src[k]]);
                var shiftValues = new double[x.Length];
                for (int k = 0; k < src.Length; k++) shiftValues[src[k]] = max[dst[k]];
                var shift = RoIAlignPlan.FromDoubles<T>(shiftValues, (int[])shape.Clone());
                var exps = e.TensorExp(e.TensorSubtract(softmaxSource, shift));
                var sums = SparseMap(exps, groupShape, dst, src, null);
                return e.TensorDivide(exps, SparseMap(sums, (int[])shape.Clone(), src, dst, null));
            });

    // ──────────────────────────────────────────────────────────────
    // Element-wise math: composed from engine ops (GPU-transparent)
    // ──────────────────────────────────────────────────────────────

    /// <summary>Scatter backward: input gets grad with scattered positions zeroed, values gets gathered grad</summary>
    internal static void ScatterBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        ReadOnlySpan<int> indices = savedState[0] is Tensor<int> idxTensor
            ? idxTensor.ReadFlattened().Span
            : (int[])savedState[0];
        var axis = (int)savedState[1];
        var scatterIndices = savedState[0] as Tensor<int> ?? new Tensor<int>(indices.ToArray(), new[] { indices.Length });
        if (inputs.Length >= 2
            && CreatesGraph && ScatterBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, scatterIndices, axis))
            return;

        // Axis scatter with 1-D indices is index_copy, so the device helpers proven there apply unchanged.
        if (engine.TryGet<DirectGpuTensorEngine>(out var gpu) && savedState[0] is Tensor<int> { Rank: 1 } deviceIndices
            && gpu.TryIndexWriteInputGradOnDevice(gradOutput, axis, deviceIndices) is { } deviceInputGrad
            && gpu.TryIndexCopySourceGradOnDevice(gradOutput, axis, deviceIndices,
                OverwrittenIndexPositions(indices)) is { } deviceValuesGrad
            && deviceValuesGrad.Length == inputs[1].Length)
        {
            if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], deviceInputGrad, engine);
            if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], deviceValuesGrad.Reshape(inputs[1]._shape), engine);
            return;
        }

        // dL/dinput = gradOutput with scattered positions zeroed.
        //
        // FRESH allocation, NOT gradOutput.Clone(): Clone() shares gradOutput's TensorStorage
        // copy-on-write, and the privatised buffer is pool-backed, so it is recycled when the backward
        // scope ends while the grads dictionary still references it — the stored gradient silently
        // becomes zeros. Same defect fixed in MaskedScatter/IndexFill/IndexCopy.
        var gradInput = new Tensor<T>(gradOutput._shape);
        {
            using var scSrcLease = gradOutput.Lease();
            var scSrc = scSrcLease.Span;
            using var scDstLease = gradInput.LeaseWritable();
            var scDst = scDstLease.Span;
            scSrc.CopyTo(scDst);
        }
        using var gradInputDataLease = gradInput.LeaseArray();
        var gradInputData = gradInputDataLease.Array;
        var inputShape = inputs[0]._shape;
        int axisSize = inputShape[axis];
        int innerSize = 1;
        for (int i = axis + 1; i < inputShape.Length; i++) innerSize *= inputShape[i];
        int outerSize = 1;
        for (int i = 0; i < axis; i++) outerSize *= inputShape[i];

        var ops = MathHelper.GetNumericOperations<T>();
        for (int outer = 0; outer < outerSize; outer++)
            foreach (int written in indices)
                gradInputData.AsSpan((outer * axisSize + written) * innerSize, innerSize).Fill(ops.Zero);
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);

        // dL/dvalues = gather from gradOutput at indices
        var gradValues = engine.Gather(gradOutput, new Tensor<int>(new[] { indices.Length }, new Vector<int>(indices.ToArray())), axis);
        var overwritten = OverwrittenIndexPositions(indices);
        if (overwritten.Length > 0)
        {
            // Last write wins in the forward, so an overwritten values entry never reached the output.
            gradValues = gradValues.IsContiguous ? gradValues.Clone() : gradValues.Contiguous();
            var gv = gradValues.AsWritableSpan();
            int k = indices.Length, rowsBefore = 1, rowsAfter = 1;
            for (int d = 0; d < axis; d++) rowsBefore *= gradValues._shape[d];
            for (int d = axis + 1; d < gradValues.Rank; d++) rowsAfter *= gradValues._shape[d];
            for (int outer = 0; outer < rowsBefore; outer++)
                foreach (int j in overwritten)
                    gv.Slice((outer * k + j) * rowsAfter, rowsAfter).Fill(ops.Zero);
        }
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gradValues, engine);
    }

    // The create-graph path of ScatterBackward, kept out of it so its first-order path allocates no closure.
    private static bool ScatterBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<int> scatterIndices,
            int axis)
        => TryJointlyLinearBackward("ScatterBackward", ScatterBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, xs) => e.Scatter(xs[0], scatterIndices, xs[1], axis));

    /// <summary>
    /// Positions j whose write an index_copy / scatter overwrites with a LATER duplicate (indices[j'] == indices[j],
    /// j' &gt; j). The forward is last-write-wins, so those source entries never reach the output and their gradient is
    /// zero. Empty when the indices are distinct, which is the common case.
    /// </summary>
    internal static int[] OverwrittenIndexPositions(ReadOnlySpan<int> indices)
    {
        var seen = new HashSet<int>();
        var overwritten = new List<int>();
        for (int j = indices.Length - 1; j >= 0; j--)
            if (!seen.Add(indices[j])) overwritten.Add(j);
        return overwritten.ToArray();
    }

    /// <summary>d(cosh(x))/dx = sinh(x)</summary>
    internal static void CoshBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var sinhX = engine.TensorSinh(inputs[0]);
        var grad = engine.TensorMultiply(gradOutput, sinhX);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>d(sinh(x))/dx = cosh(x)</summary>
    internal static void SinhBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var coshX = engine.TensorCosh(inputs[0]);
        var grad = engine.TensorMultiply(gradOutput, coshX);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>d(frac(x))/dx = 1 (straight-through estimator past floor)</summary>
    internal static void FracBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        DifferentiableOps.AccumulateGrad(grads, inputs[0], gradOutput, engine);
    }

    /// <summary>d(x^scalar)/dx = scalar * x^(scalar-1)</summary>
    internal static void TensorPowBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var exponent = (T)savedState[0];
        var expMinus1 = numOps.Subtract(exponent, numOps.One);
        var xPowExpMinus1 = engine.TensorPower(inputs[0], expMinus1);
        var scaled = engine.TensorMultiplyScalar(xPowExpMinus1, exponent);
        var grad = engine.TensorMultiply(gradOutput, scaled);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>d(re^2+im^2)/dre = 2*re*grad, d/dim = 2*im*grad</summary>
    internal static void ComplexMagnitudeSquaredBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var two = numOps.FromDouble(2.0);
        // See AlignGradRank: same rank-0-operand / rank-1-seed hazard as the other elementwise
        // backwards. Found by sweeping all 245 backward functions for this pattern.
        gradOutput = AlignGradRank(engine, gradOutput, inputs[0]);
        if (DifferentiableOps.IsGradientRequired(inputs[0]))
            DifferentiableOps.AccumulateGrad(grads, inputs[0],
                engine.TensorMultiplyScalar(engine.TensorMultiply(gradOutput, inputs[0]), two), engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1]))
            DifferentiableOps.AccumulateGrad(grads, inputs[1],
                engine.TensorMultiplyScalar(engine.TensorMultiply(gradOutput, inputs[1]), two), engine);
    }

    /// <summary>d(scaleA*a + scaleB*b)/da = scaleA*grad, d/db = scaleB*grad</summary>
    internal static void AddScaledBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var scaleA = (T)savedState[0];
        var scaleB = (T)savedState[1];
        if (DifferentiableOps.IsGradientRequired(inputs[0]))
            DifferentiableOps.AccumulateGrad(grads, inputs[0], engine.TensorMultiplyScalar(gradOutput, scaleA), engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1]))
            DifferentiableOps.AccumulateGrad(grads, inputs[1], engine.TensorMultiplyScalar(gradOutput, scaleB), engine);
    }

    /// <summary>d(outer(a,b))/da = grad @ b, d/db = a^T @ grad</summary>
    internal static void OuterProductBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // TensorBatchOuterProduct shares this backward with the unbatched TensorOuterProduct, but only the
        // unbatched shapes were ever handled. Batched: a is [B,M], b is [B,N], grad is [B,M,N]. Flattening b
        // to [B*N,1] collapses the batch dimension, so the matmul threw
        // "last dim of a is 5, first dim of b is 20" for a=[4,3], b=[4,5].
        //
        // Batched gradients, from out[b,i,j] = a[b,i] * b[b,j]:
        //   da[b,i] = sum_j grad[b,i,j] * b[b,j]      -> broadcast b as [B,1,N], reduce axis 2
        //   db[b,j] = sum_i grad[b,i,j] * a[b,i]      -> broadcast a as [B,M,1], reduce axis 1
        if (gradOutput.Rank == 3 && inputs[0].Rank == 2 && inputs[1].Rank == 2)
        {
            int batch = inputs[0]._shape[0];
            int m = inputs[0]._shape[1];
            int n = inputs[1]._shape[1];

            if (DifferentiableOps.IsGradientRequired(inputs[0]))
            {
                var bBroadcast = inputs[1].Reshape(new[] { batch, 1, n });
                var dA = engine.ReduceSum(engine.TensorMultiply(gradOutput, bBroadcast), new[] { 2 });
                DifferentiableOps.AccumulateGrad(grads, inputs[0], dA.Reshape(inputs[0]._shape), engine);
            }

            if (DifferentiableOps.IsGradientRequired(inputs[1]))
            {
                var aBroadcast = inputs[0].Reshape(new[] { batch, m, 1 });
                var dB = engine.ReduceSum(engine.TensorMultiply(gradOutput, aBroadcast), new[] { 1 });
                DifferentiableOps.AccumulateGrad(grads, inputs[1], dB.Reshape(inputs[1]._shape), engine);
            }
            return;
        }

        // grad is [M, N], a is [M], b is [N]
        // da = sum(grad * b_broadcast, axis=1) = grad @ b
        if (DifferentiableOps.IsGradientRequired(inputs[0]))
        {
            var gradA = engine.TensorMatMul(gradOutput, inputs[1].Reshape(new[] { inputs[1].Length, 1 }));
            DifferentiableOps.AccumulateGrad(grads, inputs[0], gradA.Reshape(inputs[0]._shape), engine);
        }
        // db = sum(grad * a_broadcast, axis=0) = a^T @ grad
        if (DifferentiableOps.IsGradientRequired(inputs[1]))
        {
            var gradB = engine.TensorMatMul(inputs[0].Reshape(new[] { 1, inputs[0].Length }), gradOutput);
            DifferentiableOps.AccumulateGrad(grads, inputs[1], gradB.Reshape(inputs[1]._shape), engine);
        }
    }

    /// <summary>d(lerp(a, b, t))/da = (1-t)*grad, d/db = t*grad</summary>
    internal static void LerpBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var t = (T)savedState[0];
        var oneMinusT = numOps.Subtract(numOps.One, t);
        if (DifferentiableOps.IsGradientRequired(inputs[0]))
            DifferentiableOps.AccumulateGrad(grads, inputs[0], engine.TensorMultiplyScalar(gradOutput, oneMinusT), engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1]))
            DifferentiableOps.AccumulateGrad(grads, inputs[1], engine.TensorMultiplyScalar(gradOutput, t), engine);
    }

    /// <summary>TensorAddMany: gradient is grad for each input (cloned to avoid shared mutation)</summary>
    internal static void AddManyBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TryJointlyLinearBackward("AddManyBackward", AddManyBackward, gradOutput, inputs, output, savedState, engine, grads,
                (e, xs) => e.TensorAddMany(xs)))
            return;
        // Each input gets its own copy of gradOutput to prevent AccumulateGrad
        // from mutating a shared tensor via TensorAddInPlace
        // Every input gets its OWN fresh copy — including the first. Handing gradOutput itself to
        // input[0] aliases the upstream gradient into the grads dictionary, and Clone() for the rest
        // shares its storage copy-on-write over a pool-backed buffer that is recycled once the backward
        // scope ends. Both leave a gradient that can be mutated or zeroed after the fact.
        for (int i = 0; i < inputs.Length; i++)
        {
            var grad = new Tensor<T>(gradOutput._shape);
            using var amSrcLease = gradOutput.Lease();
            var amSrc = amSrcLease.Span;
            using var amDstLease = grad.LeaseWritable();
            var amDst = amDstLease.Span;
            for (int k = 0; k < amSrc.Length; k++) amDst[k] = amSrc[k];
            DifferentiableOps.AccumulateGrad(grads, inputs[i], grad, engine);
        }
    }

    /// <summary>TensorMultiplyMany: product rule for N inputs, handles zeros correctly</summary>
    internal static void MultiplyManyBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // For each input i, gradient = grad * product_of_all_others
        // Compute via: grad_i = grad * (product / inputs[i])
        // But division by zero fails, so compute product_of_others directly
        for (int i = 0; i < inputs.Length; i++)
        {
            Tensor<T> productOfOthers;
            if (inputs.Length == 2)
            {
                productOfOthers = inputs[1 - i];
            }
            else
            {
                // Compute product of all inputs except i
                productOfOthers = i == 0 ? inputs[1].Clone() : inputs[0].Clone();
                for (int j = (i == 0 ? 2 : 1); j < inputs.Length; j++)
                {
                    if (j == i) continue;
                    productOfOthers = engine.TensorMultiply(productOfOthers, inputs[j]);
                }
            }
            var grad = engine.TensorMultiply(gradOutput, productOfOthers);
            DifferentiableOps.AccumulateGrad(grads, inputs[i], grad, engine);
        }
    }

    /// <summary>CumSum backward: reverse cumulative sum via suffix sums</summary>
    internal static void CumSumBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // Backward of cumsum along axis is reverse cumsum (suffix sum) of gradient
        // suffix_sum[i] = total - cumsum[i] + grad[i]
        var axis = (int)savedState[0];
        var totalSum = engine.ReduceSum(gradOutput, new[] { axis }, keepDims: true);
        var cumGrad = engine.TensorCumSum(gradOutput, axis);
        // Use BroadcastAdd since totalSum has keepDims=true (size-1 on axis)
        var totalPlusGrad = engine.TensorAdd(totalSum, gradOutput);
        var grad = engine.TensorSubtract(totalPlusGrad, cumGrad);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>RepeatElements backward: sum over repeated dimension</summary>
    internal static void RepeatElementsBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var repeats = (int)savedState[0];
        var axis = (int)savedState[1];
        var inputShape = inputs[0]._shape;
        if (CreatesGraph && RepeatElementsBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, repeats, axis))
            return;
        // Sum every `repeats` consecutive elements along axis
        var grad = new Tensor<T>(inputShape);
        var gradData = gradOutput.ReadFlattened().Span;
        using var resultDataLease = grad.LeaseArray();
        var resultData = resultDataLease.Array;

        int innerSize = 1;
        for (int d = axis + 1; d < inputShape.Length; d++) innerSize *= inputShape[d];
        int outerSize = 1;
        for (int d = 0; d < axis; d++) outerSize *= inputShape[d];
        int axisSize = inputShape[axis];

        for (int outer = 0; outer < outerSize; outer++)
        {
            for (int a = 0; a < axisSize; a++)
            {
                for (int inner = 0; inner < innerSize; inner++)
                {
                    T sum = numOps.Zero;
                    for (int r = 0; r < repeats; r++)
                    {
                        int srcIdx = outer * (axisSize * repeats * innerSize) + (a * repeats + r) * innerSize + inner;
                        sum = numOps.Add(sum, gradData[srcIdx]);
                    }
                    int dstIdx = outer * (axisSize * innerSize) + a * innerSize + inner;
                    resultData[dstIdx] = sum;
                }
            }
        }
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of RepeatElementsBackward, kept out of it so its first-order path allocates no closure.
    private static bool RepeatElementsBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int repeats,
            int axis)
        => TryLinearBackward("RepeatElementsBackward", RepeatElementsBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => e.TensorRepeatElements(w, repeats, axis));

    /// <summary>SliceAxis backward: scatter gradient back into zero-filled input shape</summary>
    internal static void SliceAxisBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var axis = (int)savedState[0];
        var index = (int)savedState[1];
        var inputShape = inputs[0]._shape;
        if (CreatesGraph && SliceAxisBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, axis, index))
            return;
        int normalizedAxis = axis < 0 ? axis + inputShape.Length : axis;
        if (normalizedAxis >= 0 && normalizedAxis < inputShape.Length)
        {
            var regionStart = new int[inputShape.Length];
            var regionShape = (int[])inputShape.Clone();
            regionStart[normalizedAxis] = index;
            regionShape[normalizedAxis] = 1;
            if (DifferentiableOps.TryAccumulateRegion(grads, inputs[0], gradOutput, regionStart, regionShape, engine))
                return;
        }
        var grad = new Tensor<T>(inputShape); // zero-initialized
        // Place gradOutput into grad at the correct slice
        engine.TensorSetSliceAxis(grad, gradOutput, axis, index);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of SliceAxisBackward, kept out of it so its first-order path allocates no closure.
    private static bool SliceAxisBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int axis,
            int index)
        => TryLinearBackward("SliceAxisBackward", SliceAxisBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => e.TensorSliceAxis(w, axis, index));

    /// <summary>Diagonal extraction backward: scatter back to zero matrix</summary>
    internal static void DiagonalBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var inputShape = inputs[0]._shape;
        if (TryLinearBackward("DiagonalBackward", DiagonalBackward, gradOutput, inputs, output, savedState, engine, grads,
                (e, w) => e.TensorDiagonal(w)))
            return;
        if (engine.TryGet<DirectGpuTensorEngine>(out var gpu) && gpu.TryDiagonalBackwardOnDevice(gradOutput, inputShape) is { } deviceGrad)
        {
            DifferentiableOps.AccumulateGrad(grads, inputs[0], deviceGrad, engine);
            return;
        }
        var grad = new Tensor<T>(inputShape); // zero
        int diagLen = gradOutput.Length;
        for (int i = 0; i < diagLen; i++)
            grad[i, i] = gradOutput[i];
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>PairwiseDistanceSquared backward: d(||xi-xj||^2)/dX = 2*(xi-xj) for each pair</summary>
    internal static void PairwiseDistanceSquaredBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // For pairwise distance: D[i,j] = ||x_i - x_j||^2
        // dD[i,j]/dx_i = 2*(x_i - x_j), dD[i,j]/dx_j = -2*(x_i - x_j)
        // Sum gradient contributions over all pairs
        var numOps = MathHelper.GetNumericOperations<T>();
        var input = inputs[0];
        int n = input._shape[0];
        int d = input._shape[1];
        var grad = new Tensor<T>(input._shape);

        // D[i,j] = ||x_i - x_j||^2
        // dL/dx_i = sum_j 2*(g[i,j] + g[j,i])*(x_i - x_j)
        // (row contribution from D[i,j] + column contribution from D[j,i])
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                // Both g[i,j] and g[j,i] contribute to gradient of x_i
                T gSum = numOps.Add(gradOutput[i, j], gradOutput[j, i]);
                var twoG = numOps.Multiply(numOps.FromDouble(2.0), gSum);
                for (int k = 0; k < d; k++)
                {
                    T diff = numOps.Subtract(input[i, k], input[j, k]);
                    grad[i, k] = numOps.Add(grad[i, k], numOps.Multiply(twoG, diff));
                }
            }
        }
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>FusedLinear backward: decomposed as MatMul + BroadcastAdd backward</summary>
    internal static void FusedLinearBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        FusedLinearBackwardCore(gradOutput, inputs, output, savedState, engine, grads);
    }

    internal static void FusedLinearWithActivationBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // Apply activation derivative to gradOutput before linear backward.
        // We need the pre-activation (linear output) for correct GELU/Swish derivatives.
        // The pre-activation is SAVED during forward (CpuEngine.FusedLinear tape path)
        // to avoid re-running a full matmul here — re-computation was ~98% of backward
        // time on paper-scale transformers (e.g. 34s / 35s on ChronosBolt paper
        // defaults: 27 calls × 1.27s each).
        // Under create-graph: differentiate act(x·W + b) as recorded ops. The activation derivative below is the
        // fused handler's host math, which records nothing, so the second backward of a FusedLinear (a DenseLayer in
        // eval mode) saw its gradient as a constant and every Hessian through it came out zero.
        if (CreatesGraph)
        {
            var activationKind = savedState is { Length: >= 1 } ? (FusedActivationType)savedState[0] : FusedActivationType.None;
            var activationSettings = savedState is { Length: >= 3 } ? savedState[2] as FusedActivationParams : null;
            var linearInputs = inputs;
            if (CreatesGraph && FusedLinearWithActivationBackwardCreateGraph(gradOutput, inputs, engine, grads, linearInputs, activationKind, activationSettings))
                return;
        }
        Tensor<T>? capturePre = output;
        if (savedState is { Length: >= 1 })
        {
            var activation = (FusedActivationType)savedState[0];
            // #506 review: parametric settings saved by the fused forward at [2] so the
            // backward derivative honors a non-default slope/alpha/theta.
            var activationParams = savedState.Length >= 3 ? savedState[2] as FusedActivationParams : null;
            Tensor<T> preActivation;
            if (savedState.Length >= 2 && savedState[1] is Tensor<T> cached)
            {
                // Fast path: use the pre-activation captured during forward.
                preActivation = cached;
            }
            else if (activation == FusedActivationType.ReLU)
            {
                // ReLU's mask is pre-activation > 0, which is exactly output > 0, so the output stands in for it (as on
                // the taped forward path). A compiled graph's FusedLinear node saves no pre-activation, and recomputing
                // it re-ran the layer's GEMM and bias add every step: on the parity MLP's CUDA step, two extra GEMMs
                // (~80 us) on top of the ~300 us PyTorch's whole step takes.
                preActivation = output;
            }
            else
            {
                // Legacy path (backward-compat for tapes recorded by an older
                // forward that didn't save pre-activation): fall back to
                // re-computing. Slow but correct.
                preActivation = engine.TensorMatMul(inputs[0], inputs[1]);
                if (inputs.Length > 2)
                    preActivation = engine.TensorAdd(preActivation, inputs[2]);
            }
            gradOutput = ApplyActivationDerivative(gradOutput, preActivation, activation, engine, activationParams);
            // ReLU paths save the activated output in place of the pre-activation (same mask); statistics need the
            // true pre-activation, which the capture recomputes on its sampled rows.
            capturePre = activation == FusedActivationType.ReLU ? null : preActivation;
        }

        LayerStatisticsCapture<T>.OnLinearBackward(inputs[1], inputs[0], capturePre, gradOutput, engine, inputs.Length > 2 ? inputs[2] : null, output, savedState is { Length: >= 1 } ? (FusedActivationType)savedState[0] : FusedActivationType.None);
        FusedLinearBackwardCore(gradOutput, inputs, output, savedState ?? Array.Empty<object>(), engine, grads);
    }

    // The create-graph path of FusedLinearWithActivationBackward, kept out of it so its first-order path allocates no closure.
    private static bool FusedLinearWithActivationBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T>[] linearInputs,
            FusedActivationType activationKind,
            FusedActivationParams? activationSettings)
        => TryCompositeBackward(gradOutput, inputs, engine, grads,
            e => ApplyFusedActivationRecorded(e, FusedLinearPreActivationRecorded(e, linearInputs), activationKind, activationSettings));

    private static Tensor<T> ApplyActivationDerivative(
        Tensor<T> gradOutput, Tensor<T> preActivation, FusedActivationType activation, IEngine engine,
        FusedActivationParams? activationParams = null)
    {
        if (activation == FusedActivationType.None) return gradOutput;

        // Use CpuEngine.ApplyFusedActivationBackward which dispatches via ActivationRegistry
        // This is OCP-compliant: new activations register themselves, no switch needed here
        if (engine.TryGet<CpuEngine>(out var cpuEngine))
            return cpuEngine.ApplyFusedActivationBackward(gradOutput, preActivation, activation, activationParams);

        // Fallback for non-CPU engines
        return gradOutput;
    }

    private static unsafe void FusedLinearBackwardCore(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        bool needsInputGradient = DifferentiableOps.IsGradientRequired(inputs[0]);
        bool needsWeightGradient = DifferentiableOps.IsGradientRequired(inputs[1]);
        bool needsBiasGradient = inputs.Length > 2 && DifferentiableOps.IsGradientRequired(inputs[2]);
        if (!needsInputGradient && !needsWeightGradient && !needsBiasGradient) return;

        int requiredGradientCount = (needsInputGradient ? 1 : 0)
            + (needsWeightGradient ? 1 : 0)
            + (needsBiasGradient ? 1 : 0);
        if (requiredGradientCount < inputs.Length
            && TrySelectiveLinearBackward(gradOutput, inputs, engine, grads))
            return;

        // Float32 + 2D fast paths: transposed GEMMs + inline bias sum, no transpose allocation.
        // Same parallel-SimdGemm preference as MatMulBackward to avoid getting
        // single-thread-trapped on installs whose BLAS provider lacks internal
        // Parallel.For. Both fast paths bypass engine recording, so the no-
        // active-tape gate preserves higher-order AD via the engine fallback.
        if (typeof(T) == typeof(float) && inputs[0].Rank == 2 && inputs[1].Rank == 2
            && gradOutput.IsContiguous && GradientTape<T>.Current is null
            // PR #638 A1: skip the GetDataArray()-downloading CPU fast path during CUDA-graph capture → resident
            // engine fallback (Reshape/TensorTranspose/TensorMatMul/ReduceSum are all resident in the step).
            && !engine.SupportsGpu)
        {
            int M = inputs[0]._shape[0]; // batch
            int K = inputs[0]._shape[1]; // in_features
            int N = inputs[1]._shape[1]; // out_features

            using var gArrLease = gradOutput.LeaseArray();
            var gArr = (float[])(object)gArrLease.Array;
            var inArr = (float[])(object)inputs[0].GetDataArray();
            var wArr = (float[])(object)inputs[1].GetDataArray();

            // Defer rentals until we're committed to a fast path so they don't leak
            // when we fall through to the engine fallback (which allocates its own
            // gradient tensors).
            var inputGrad = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[0]._shape);
            var weightGrad = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[1]._shape);
            var gradInputArr = (float[])(object)(
                inputGrad.GetLiveBackingArrayAllowingPaddingOrNull()
                ?? throw new InvalidOperationException(
                    "FusedLinear float input-gradient buffer must be a contiguous CPU tensor."));
            var gradWeightArr = (float[])(object)(
                weightGrad.GetLiveBackingArrayAllowingPaddingOrNull()
                ?? throw new InvalidOperationException(
                    "FusedLinear float weight-gradient buffer must be a contiguous CPU tensor."));


            // Parallel SimdGemm path — guaranteed multi-core on shapes at/above
            // SimdGemm's internal parallel gate.
            // dInput[M,K] = dY[M,N] · Wᵀ[N,K]; W is stored [K,N] (ldb=N), transB=true.
            // dInput[M,K] = dY[M,N] · Wᵀ[N,K] and dWeight[K,N] = inputᵀ[K,M] · dY[M,N], routed as MatMulBackward's.
            BackwardGemmInputGradient(gArr, wArr, gradInputArr, M, K, N);
            BackwardGemmWeightGradient(inArr, gArr, gradWeightArr, M, K, N);


            DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGrad, engine);
            DifferentiableOps.AccumulateGrad(grads, inputs[1], weightGrad, engine);

            // dL/dbias = sum(gradOutput, axis=0) — inline loop, pooled buffer
            if (inputs.Length > 2)
            {
                var biasGrad = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[2]._shape);
                var biasArr = (float[])(object)(
                    biasGrad.GetLiveBackingArrayAllowingPaddingOrNull()
                    ?? throw new InvalidOperationException(
                        "FusedLinear float bias-gradient buffer must be a contiguous CPU tensor."));
                Array.Clear(biasArr, 0, N);
                fixed (float* pG = gArr, pB = biasArr)
                {
                    for (int row = 0; row < M; row++)
                    {
                        float* rowPtr = pG + row * N;
                        for (int j = 0; j < N; j++)
                            pB[j] += rowPtr[j];
                    }
                }
                DifferentiableOps.AccumulateGrad(grads, inputs[2], biasGrad, engine);
            }
            return;
        }

        // Double 2D fast path: transposed GEMMs via BlasProvider (transA/transB
        // handled by the strided kernels — no transpose buffer is materialised),
        // mirroring the float path above. Without this, fp64 linear layers fall to
        // the engine fallback below, which builds FULL weight/input transposes via
        // TensorTranspose → Contiguous(); for a large in-features dim (e.g. a CNN
        // classifier over un-pooled features) the K×N transpose copy alone is
        // hundreds of MB and OOMs (ResNet50/fp64 LossStrictlyDecreases crashed here
        // in ComputeGradientsStreaming, not on convergence).
        if (typeof(T) == typeof(double) && inputs[0].Rank == 2 && inputs[1].Rank == 2
            && gradOutput.IsContiguous && GradientTape<T>.Current is null
            // PR #638: skip the GetDataArray()-downloading double fast path during CUDA-graph capture (a resident
            // T=double step would otherwise invalidate capture) → resident engine fallback below.
            && !engine.SupportsGpu)
        {
            int M = inputs[0]._shape[0]; // batch
            int K = inputs[0]._shape[1]; // in_features
            int N = inputs[1]._shape[1]; // out_features

            var gArr = (double[])(object)ReadOnlyKernelArray.Of(gradOutput.ReadFlattened());
            var inArr = (double[])(object)ReadOnlyKernelArray.Of(inputs[0].ReadFlattened());
            var wArr = (double[])(object)ReadOnlyKernelArray.Of(inputs[1].ReadFlattened());

            var inputGrad = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[0]._shape);
            var weightGrad = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[1]._shape);
            var gradInputArr = (double[])(object)(
                inputGrad.GetLiveBackingArrayAllowingPaddingOrNull()
                ?? throw new InvalidOperationException(
                    "FusedLinear double input-gradient buffer must be a contiguous CPU tensor."));
            var gradWeightArr = (double[])(object)(
                weightGrad.GetLiveBackingArrayAllowingPaddingOrNull()
                ?? throw new InvalidOperationException(
                    "FusedLinear double weight-gradient buffer must be a contiguous CPU tensor."));

            // dInput[M,K] = dY[M,N] · Wᵀ[N,K]; W stored [K,N] (ldb=N), transB=true.
            BlasProvider.GemmEx(M, K, N, gArr, 0, N, false, wArr, 0, N, true, gradInputArr, 0, K);
            // dWeight[K,N] = inputᵀ[K,M] · dY[M,N]; input stored [M,K] (lda=K), transA=true.
            BlasProvider.GemmEx(K, N, M, inArr, 0, K, true, gArr, 0, N, false, gradWeightArr, 0, N);

            DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGrad, engine);
            DifferentiableOps.AccumulateGrad(grads, inputs[1], weightGrad, engine);

            // dL/dbias = sum(gradOutput, axis=0).
            if (inputs.Length > 2)
            {
                var biasGrad = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[2]._shape);
                var biasArr = (double[])(object)(
                    biasGrad.GetLiveBackingArrayAllowingPaddingOrNull()
                    ?? throw new InvalidOperationException(
                        "FusedLinear double bias-gradient buffer must be a contiguous CPU tensor."));
                Array.Clear(biasArr, 0, N);
                for (int row = 0; row < M; row++)
                {
                    int baseIdx = row * N;
                    for (int j = 0; j < N; j++) biasArr[j] += gArr[baseIdx + j];
                }
                DifferentiableOps.AccumulateGrad(grads, inputs[2], biasGrad, engine);
            }
            return;
        }

        // Fallback: engine calls (non-float or non-2D).
        //
        // Transformer hot path: input is typically rank-3 [B, T, K], weight is
        // rank-2 [K, N]. Flatten leading dims of input/gradOutput to 2D so both
        // matmuls hit the optimized TensorMatMul2D fast path. The old fallback
        // called TransposeLastTwoDims (a full copy of the weight tensor each
        // call) and routed through TensorMatMulBatched, which doesn't reach
        // the 2D SIMD-blocked fast path. At paper-scale ChronosBolt this was
        // ~98% of Train wall-clock (30 s / 34 s per iteration; 27 calls ×
        // ~1.1 s each). Reshape is a zero-copy view on contiguous inputs.
        bool fastPath = inputs[1].Rank == 2
                     && gradOutput.Rank >= 2 && inputs[0].Rank >= 2
                     && inputs[0].IsContiguous && gradOutput.IsContiguous
                     && inputs[0]._shape[inputs[0].Rank - 1] == inputs[1]._shape[0]
                     && gradOutput._shape[gradOutput.Rank - 1] == inputs[1]._shape[1];
        if (fastPath)
        {
            int K = inputs[1]._shape[0];
            int N = inputs[1]._shape[1];
            int rowsI = 1;
            for (int d = 0; d < inputs[0].Rank - 1; d++) rowsI *= inputs[0]._shape[d];
            int rowsG = 1;
            for (int d = 0; d < gradOutput.Rank - 1; d++) rowsG *= gradOutput._shape[d];

            if (rowsI == rowsG)
            {
                // dL/dInput = gradOutput @ weight^T   (shapes: [rowsG, N] × [N, K] = [rowsG, K])
                var gFlat = rowsG == gradOutput.Length / N && gradOutput.Rank == 2
                    ? gradOutput
                    : engine.Reshape(gradOutput, new[] { rowsG, N });
                var iFlat = inputs[0].Rank == 2
                    ? inputs[0]
                    : engine.Reshape(inputs[0], new[] { rowsI, K });
                Tensor<T>? inputGradFlat = null;
                Tensor<T>? weightGradFast = null;
                bool biasLanded = false;
                // GPU: the GEMMs read their operands transposed in place (cuBLAS op flags). Materializing Wᵀ and Xᵀ
                // cost two transpose kernels per linear layer per step -- 16 of a Transformer step's 24 -- and a layer
                // whose input gradient nothing reads (the first one) computed and discarded that GEMM as well.
                bool gpuDone = false;
                if (engine.TryGet<DirectGpuTensorEngine>(out var gpuLinear)
                    && !DifferentiableOps.IsRecording<T>()
                    && !Compilation.GraphMode.IsActive)
                {
                    // In a resident step the GEMMs write into the gradient accumulators themselves -- the bias's too,
                    // where the backend forms it in the weight GEMM's launch.
                    bool addInput = false, addWeight = false, addBiasFused = false;
                    var intoInput = needsInputGradient
                        ? DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[0], engine, out addInput) : null;
                    var intoWeight = needsWeightGradient
                        ? DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[1], engine, out addWeight) : null;
                    var intoBiasFused = needsBiasGradient && inputs[2].Length == N
                        ? DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[2], engine, out addBiasFused) : null;
                    if (needsInputGradient && needsWeightGradient
                        && gpuLinear.TryMatMulBackward2D(gFlat, iFlat, inputs[1], out var gpuInputGrad, out var gpuWeightGrad,
                            intoInput, addInput, intoWeight, addWeight, intoBiasFused, addBiasFused, out biasLanded)
                        && gpuInputGrad is not null && gpuWeightGrad is not null)
                    {
                        inputGradFlat = gpuInputGrad;
                        weightGradFast = gpuWeightGrad;
                        gpuDone = true;
                    }
                    else if (!needsInputGradient && needsWeightGradient
                        && gpuLinear.TryMatMulWeightGradient2D(gFlat, iFlat, N, out var gpuWeightOnly, intoWeight, addWeight,
                            intoBiasFused, addBiasFused, out biasLanded)
                        && gpuWeightOnly is not null)
                    {
                        weightGradFast = gpuWeightOnly;
                        gpuDone = true;
                    }
                    else if (needsInputGradient && !needsWeightGradient
                        && gpuLinear.TryMatMulInputGradient2D(gFlat, inputs[1], out var gpuInputOnly, intoInput, addInput)
                        && gpuInputOnly is not null)
                    {
                        inputGradFlat = gpuInputOnly;
                        gpuDone = true;
                    }
                    if (gpuDone && intoInput is not null && ReferenceEquals(inputGradFlat, intoInput))
                    {
                        DifferentiableOps.CommitDirectGradWrite(grads, inputs[0], intoInput);
                        inputGradFlat = null;
                    }
                    if (gpuDone && intoWeight is not null && ReferenceEquals(weightGradFast, intoWeight))
                    {
                        DifferentiableOps.CommitDirectGradWrite(grads, inputs[1], intoWeight);
                        weightGradFast = null;
                    }
                    if (biasLanded && intoBiasFused is not null) DifferentiableOps.CommitDirectGradWrite(grads, inputs[2], intoBiasFused);
                }
                if (!gpuDone)
                {
                    if (needsInputGradient)
                    {
                        var wT = engine.TensorTranspose(inputs[1]); // [N, K] — 2D transpose is cheap
                        inputGradFlat = engine.TensorMatMul(gFlat, wT);
                    }
                    if (needsWeightGradient)
                    {
                        // dL/dWeight = input^T @ gradOutput   (shapes: [K, rowsI] × [rowsG, N] = [K, N])
                        var iFlatT = engine.TensorTranspose(iFlat);
                        weightGradFast = engine.TensorMatMul(iFlatT, gFlat);
                    }
                }
                if (needsInputGradient && inputGradFlat is not null)
                {
                    var inputGradFast = inputs[0].Rank == 2
                        ? inputGradFlat
                        : engine.Reshape(inputGradFlat, inputs[0]._shape);
                    DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGradFast, engine);
                }
                if (needsWeightGradient && weightGradFast is not null)
                    DifferentiableOps.AccumulateGrad(grads, inputs[1], weightGradFast, engine);

                if (needsBiasGradient && !biasLanded)
                {
                    // A bias of N elements (any rank) gets the column sums of [rowsG, N]; in a resident step they are
                    // summed straight into its accumulator.
                    if (engine.TryGet<DirectGpuTensorEngine>(out var gpuBias)
                        && inputs[2].Length == N
                        && !DifferentiableOps.IsRecording<T>()
                        && !Compilation.GraphMode.IsActive
                        && DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[2], engine, out bool addBias) is { } intoBias
                        && gpuBias.TrySumRowsIntoGradient(gradOutput, rowsG, N, intoBias, addBias))
                    {
                        DifferentiableOps.CommitDirectGradWrite(grads, inputs[2], intoBias);
                    }
                    else
                    {
                        // Pass the original-rank gradOutput (not the leading-dim-flattened
                        // gFlat) so rank-promoted biases like [1, 1, N] reduce correctly
                        // — SumToShape needs to see the same rank it's reducing into,
                        // matching the slow-path behaviour below. Flattening here would
                        // drop broadcast axes and produce [1, 1] for a [1, 1, N] bias.
                        var biasGradFast = SumToShape(gradOutput, inputs[2]._shape, engine);
                        DifferentiableOps.AccumulateGrad(grads, inputs[2], biasGradFast, engine);
                    }
                }
                return;
            }
        }

        // Slow general fallback for shapes the fast path doesn't handle.
        var weightT_Slow = TransposeLastTwoDims(inputs[1], engine);
        var inputGradFb = engine.TensorMatMul(gradOutput, weightT_Slow);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGradFb, engine);

        // Weight gradient mirrors the bias issue (#234): for rank-3 inputs
        // [B, T, K] × [K, N] → [B, T, N], the batched matmul
        // input^T @ gradOutput produces a per-batch weight gradient
        // [B, K, N], which does NOT match the rank-2 weight's [K, N]
        // shape. Sum over every leading axis the weight doesn't have so
        // the shared-parameter update sees a single accumulated gradient,
        // matching what `torch.nn.functional.linear.backward` does.
        var weightGradFb = engine.TensorMatMul(TransposeLastTwoDims(inputs[0], engine), gradOutput);
        weightGradFb = SumToShape(weightGradFb, inputs[1]._shape, engine);
        DifferentiableOps.AccumulateGrad(grads, inputs[1], weightGradFb, engine);

        if (inputs.Length > 2)
        {
            // PyTorch parity: dL/dbias = grad_output.sum_to_size(bias.shape).
            // The previous implementation reduced only axis 0, which is correct
            // when gradOutput is rank-2 [batch, features] but leaves the time
            // axis intact for rank-3 [batch, seq, features] — bias-grad came
            // out as [seq, features] instead of [features], crashing the next
            // optimizer step on a shape-mismatched TensorAdd. (#234)
            var biasGrad = SumToShape(gradOutput, inputs[2]._shape, engine);
            DifferentiableOps.AccumulateGrad(grads, inputs[2], biasGrad, engine);
        }
    }

    /// <summary>
    /// Computes only requested gradients for the common contiguous ND-by-2D linear projection.
    /// </summary>
    /// <summary>
    /// GPU backward of <c>A[..., K] · B[K, N]</c> when exactly one operand needs a gradient: that gradient as a single
    /// transpose-flag GEMM (<see cref="DirectGpuTensorEngine.TryMatMulSingleGradient2D{T}"/>), A's leading axes
    /// collapsed. Only when nothing records these ops (no outer tape, not tracing a graph), like the two-gradient GPU
    /// path below. False leaves the caller on its generic path.
    /// </summary>
    private static bool TryGpuSingleGradientMatMulBackward(
        Tensor<T> gradOutput,
        Tensor<T>[] inputs,
        bool leftOperand,
        IEngine engine,
        Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (!engine.TryGet<DirectGpuTensorEngine>(out var gpu)
            || DifferentiableOps.IsRecording<T>()
            || Compilation.GraphMode.IsActive
            || inputs.Length != 2)
            return false;
        var a = inputs[0];
        var b = inputs[1];
        if (a.Rank < 2 || b.Rank != 2 || !a.IsContiguous || !b.IsContiguous || !gradOutput.IsContiguous)
            return false;
        int rows = 1;
        for (int d = 0; d < a.Rank - 1; d++) rows = checked(rows * a._shape[d]);
        int k = a._shape[a.Rank - 1];
        int n = b._shape[1];
        if (b._shape[0] != k || gradOutput.Length != (long)rows * n) return false;

        var a2D = a.Rank == 2 ? a : engine.Reshape(a, new[] { rows, k });
        var g2D = gradOutput.Rank == 2 ? gradOutput : engine.Reshape(gradOutput, new[] { rows, n });
        if (!gpu.TryMatMulSingleGradient2D(g2D, a2D, b, leftOperand, out var gradient) || gradient is null)
            return false;
        if (leftOperand)
            DifferentiableOps.AccumulateGrad(grads, a,
                a.Rank == 2 ? gradient : engine.Reshape(gradient, (int[])a._shape.Clone()), engine);
        else
            DifferentiableOps.AccumulateGrad(grads, b, gradient, engine);
        return true;
    }

    private static bool TrySelectiveLinearBackward(
        Tensor<T> gradOutput,
        Tensor<T>[] inputs,
        IEngine engine,
        Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // Host kernels record nothing: under create-graph the gradient must come from the recorded engine path, or the
        // next order sees a constant (create-graph passes filter by requested source too, issue #1855).
        if (CreatesGraph) return false;
        if (engine.SupportsGpu || inputs.Length < 2 || inputs[0].Rank < 2 || inputs[1].Rank != 2
            || !inputs[0].IsContiguous || !inputs[1].IsContiguous || !gradOutput.IsContiguous)
            return false;

        int rows = 1;
        for (int d = 0; d < inputs[0].Rank - 1; d++) rows = checked(rows * inputs[0]._shape[d]);
        int inputFeatures = inputs[0]._shape[inputs[0].Rank - 1];
        int outputFeatures = inputs[1]._shape[1];
        if (inputs[1]._shape[0] != inputFeatures
            || gradOutput.Length != checked(rows * outputFeatures)
            || inputs.Length > 2 && inputs[2].Length != outputFeatures)
            return false;

        bool needsInputGradient = DifferentiableOps.IsGradientRequired(inputs[0]);
        bool needsWeightGradient = DifferentiableOps.IsGradientRequired(inputs[1]);
        bool needsBiasGradient = inputs.Length > 2 && DifferentiableOps.IsGradientRequired(inputs[2]);

        if (typeof(T) == typeof(float))
        {
            using var gradLease = gradOutput.LeaseArray();
            var grad = (float[])(object)gradLease.Array;
            var input = (float[])(object)inputs[0].GetDataArray();
            var weight = (float[])(object)inputs[1].GetDataArray();

            if (needsInputGradient)
            {
                var result = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[0]._shape);
                var data = (float[])(object)(
                    result.GetLiveBackingArrayAllowingPaddingOrNull()
                    ?? throw new InvalidOperationException(
                        "Selective linear backward requires writable contiguous CPU storage."));
                BackwardGemmInputGradient(grad, weight, data, rows, inputFeatures, outputFeatures);
                DifferentiableOps.AccumulateGrad(grads, inputs[0], result, engine);
            }
            if (needsWeightGradient)
            {
                var result = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[1]._shape);
                var data = (float[])(object)(
                    result.GetLiveBackingArrayAllowingPaddingOrNull()
                    ?? throw new InvalidOperationException(
                        "Selective linear backward requires writable contiguous CPU storage."));
                BackwardGemmWeightGradient(input, grad, data, rows, inputFeatures, outputFeatures);
                DifferentiableOps.AccumulateGrad(grads, inputs[1], result, engine);
            }
            if (needsBiasGradient)
            {
                var result = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[2]._shape);
                var data = (float[])(object)(
                    result.GetLiveBackingArrayAllowingPaddingOrNull()
                    ?? throw new InvalidOperationException(
                        "Selective linear backward requires writable contiguous CPU storage."));
                Array.Clear(data, 0, result.Length);
                for (int row = 0; row < rows; row++)
                {
                    int offset = row * outputFeatures;
                    for (int column = 0; column < outputFeatures; column++)
                        data[column] += grad[offset + column];
                }
                DifferentiableOps.AccumulateGrad(grads, inputs[2], result, engine);
            }
            return true;
        }

        if (typeof(T) == typeof(double))
        {
            using var gradLease = gradOutput.LeaseReadMemory();
            var grad = (double[])(object)ReadOnlyKernelArray.Of(gradLease.Memory);
            var input = (double[])(object)ReadOnlyKernelArray.Of(inputs[0].ReadFlattened());
            var weight = (double[])(object)ReadOnlyKernelArray.Of(inputs[1].ReadFlattened());
            var options = new Engines.BlasManaged.BlasOptions<double>
            {
                PackingMode = Engines.BlasManaged.PackingMode.DisableAutotune
            };

            if (needsInputGradient)
            {
                var result = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[0]._shape);
                var data = (double[])(object)(
                    result.GetLiveBackingArrayAllowingPaddingOrNull()
                    ?? throw new InvalidOperationException(
                        "Selective linear backward requires writable contiguous CPU storage."));
                Engines.BlasManaged.BlasManaged.Gemm<double>(
                    grad, outputFeatures, false, weight, outputFeatures, true,
                    data.AsSpan(0, rows * inputFeatures), inputFeatures,
                    rows, inputFeatures, outputFeatures, options);
                DifferentiableOps.AccumulateGrad(grads, inputs[0], result, engine);
            }
            if (needsWeightGradient)
            {
                var result = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[1]._shape);
                var data = (double[])(object)(
                    result.GetLiveBackingArrayAllowingPaddingOrNull()
                    ?? throw new InvalidOperationException(
                        "Selective linear backward requires writable contiguous CPU storage."));
                Engines.BlasManaged.BlasManaged.Gemm<double>(
                    input, inputFeatures, true, grad, outputFeatures, false,
                    data.AsSpan(0, inputFeatures * outputFeatures), outputFeatures,
                    inputFeatures, outputFeatures, rows, options);
                DifferentiableOps.AccumulateGrad(grads, inputs[1], result, engine);
            }
            if (needsBiasGradient)
            {
                var result = Helpers.AutoTensorCache.RentOrAllocate<T>(inputs[2]._shape);
                var data = (double[])(object)(
                    result.GetLiveBackingArrayAllowingPaddingOrNull()
                    ?? throw new InvalidOperationException(
                        "Selective linear backward requires writable contiguous CPU storage."));
                Array.Clear(data, 0, result.Length);
                for (int row = 0; row < rows; row++)
                {
                    int offset = row * outputFeatures;
                    for (int column = 0; column < outputFeatures; column++)
                        data[column] += grad[offset + column];
                }
                DifferentiableOps.AccumulateGrad(grads, inputs[2], result, engine);
            }
            return true;
        }

        return false;
    }

    /// <summary>
    /// Reduces <paramref name="tensor"/> down to <paramref name="targetShape"/>
    /// using PyTorch's <c>sum_to_size</c> semantics: sum over every leading
    /// axis the target doesn't have, then sum over any axis where the target
    /// has size 1 but the tensor doesn't. Result is reshaped to exactly
    /// <paramref name="targetShape"/>. Used by the FusedLinear backward
    /// fallback for both weight and bias gradients on rank-3+ inputs
    /// (#234).
    /// </summary>
    private static Tensor<T> SumToShape(Tensor<T> tensor, int[] targetShape, IEngine engine)
    {
        if (ShapeEquals(tensor._shape, targetShape)) return tensor;

        // Step 1: collapse leading axes that the target doesn't have.
        int leadingExtra = tensor.Rank - targetShape.Length;
        if (leadingExtra > 0)
        {
            var leadingAxes = new int[leadingExtra];
            for (int i = 0; i < leadingExtra; i++) leadingAxes[i] = i;
            tensor = engine.ReduceSum(tensor, leadingAxes, keepDims: false);
        }

        // Step 2: collapse any axis where target is size-1 and tensor isn't
        // (target-axis broadcast back-propagates as a sum along that axis).
        for (int axis = 0; axis < targetShape.Length; axis++)
        {
            if (targetShape[axis] == 1 && axis < tensor.Rank && tensor._shape[axis] != 1)
            {
                tensor = engine.ReduceSum(tensor, new[] { axis }, keepDims: true);
            }
        }

        // Step 3: if shapes still differ (reduction removed singletons the
        // target wanted kept), reshape — the element counts already match.
        if (!ShapeEquals(tensor._shape, targetShape) && tensor.Length == ShapeProduct(targetShape))
        {
            tensor = engine.Reshape(tensor, targetShape);
        }
        return tensor;
    }

    private static bool ShapeEquals(int[] a, int[] b)
    {
        if (a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++)
            if (a[i] != b[i]) return false;
        return true;
    }

    private static int ShapeProduct(int[] shape)
    {
        int p = 1;
        for (int i = 0; i < shape.Length; i++) p *= shape[i];
        return p;
    }

    /// <summary>
    /// Roll backward: shifts the incoming gradient by the negated shifts.
    /// Roll is a permutation, so its transpose is itself-with-negated-shifts.
    /// </summary>
    internal static void RollBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var shifts = (int[])savedState[0];
        var axes = (int[])savedState[1];
        var negShifts = new int[shifts.Length];
        for (int i = 0; i < shifts.Length; i++) negShifts[i] = -shifts[i];
        var grad = engine.TensorRoll(gradOutput, negShifts, axes);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>
    /// Flip backward: flip is an involution, so the transpose is itself.
    /// </summary>
    internal static void FlipBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var axes = (int[])savedState[0];
        var grad = engine.TensorFlip(gradOutput, axes);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>
    /// RepeatInterleave backward: sum-reduce along the repeated axis in
    /// stride-<c>repeats</c> chunks so every source position gets the sum
    /// of its <c>repeats</c> downstream copies.
    /// </summary>
    internal static void RepeatInterleaveBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int repeats = (int)savedState[0];
        int dim = (int)savedState[1];
        var input = inputs[0];
        if (CreatesGraph && RepeatInterleaveBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, repeats, dim))
            return;
        if (engine.Is<DirectGpuTensorEngine>())
        {
            // Output element [o, i * repeats + r, n] came from input [o, i, n]: viewed as [outer, axis, repeats, inner]
            // the gradient is a sum over the repeats axis, a device reduction instead of a host walk of gradOutput.
            int outerN = 1; for (int k = 0; k < dim; k++) outerN *= input._shape[k];
            int innerN = 1; for (int k = dim + 1; k < input.Rank; k++) innerN *= input._shape[k];
            var g = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
            var viewed = engine.Reshape(g, new[] { outerN, input._shape[dim], repeats, innerN });
            var summed = engine.ReduceSum(viewed, new[] { 2 }, keepDims: false);
            DifferentiableOps.AccumulateGrad(grads, input, engine.Reshape(summed, (int[])input._shape.Clone()), engine);
            return;
        }
        var grad = new Tensor<T>(input._shape);

        int rank = input.Rank;
        int axisLen = input._shape[dim];
        int outerSize = 1; for (int k = 0; k < dim; k++) outerSize *= input._shape[k];
        int innerSize = 1; for (int k = dim + 1; k < rank; k++) innerSize *= input._shape[k];

        var ops = MathHelper.GetNumericOperations<T>();
        using var srcLease = gradOutput.Lease();
        var src = srcLease.Span;
        using var dstLease = grad.LeaseWritable();
        var dst = dstLease.Span;
        if (!typeof(T).IsValueType) dst.Fill(ops.Zero);

        int outerStrideSrc = axisLen * repeats * innerSize;
        int outerStrideDst = axisLen * innerSize;
        for (int outer = 0; outer < outerSize; outer++)
            for (int i = 0; i < axisLen; i++)
            {
                var sum = dst.Slice(outer * outerStrideDst + i * innerSize, innerSize);
                for (int r = 0; r < repeats; r++)
                {
                    var copy = src.Slice(outer * outerStrideSrc + (i * repeats + r) * innerSize, innerSize);
                    for (int inner = 0; inner < sum.Length; inner++) sum[inner] = ScalarOps.Add(ops, sum[inner], copy[inner]);
                }
            }

        DifferentiableOps.AccumulateGrad(grads, input, grad, engine);
    }

    // The create-graph path of RepeatInterleaveBackward, kept out of it so its first-order path allocates no closure.
    private static bool RepeatInterleaveBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int repeats,
            int dim)
        => TryLinearBackward("RepeatInterleaveBackward", RepeatInterleaveBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => e.TensorRepeatInterleave(w, repeats, dim));

    /// <summary>
    /// CumProd backward. For y_i = ∏_{j≤i} x_j, we have
    ///   dy_i/dx_k = y_i / x_k   (for k ≤ i)  — valid only when x_k ≠ 0.
    /// So dL/dx_k = Σ_{i≥k} dL/dy_i · (y_i / x_k).
    /// This v1 implementation routes through a per-axis loop on CPU; it's
    /// correct but not fast.
    /// </summary>
    internal static void CumProdBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int axis = (int)savedState[0];
        var input = inputs[0];
        if (CreatesGraph)
        {
            // Build each dx_k = Σ_{j>=k} g_j * (∏_{m<=j, m!=k} x_m) from left to right starting at the
            // forward prefix output[k-1] so tiny prefixes cancel huge trailing factors before overflow
            // and zero inputs never trigger a division by zero.
            int cumAxis = axis < 0 ? axis + input.Rank : axis;
            int len = input._shape[cumAxis];
            Tensor<T> recorded;
            if (len <= 1)
            {
                recorded = gradOutput;
            }
            else
            {
                var xSlices = new Tensor<T>[len];
                var gSlices = new Tensor<T>[len];
                for (int k = 0; k < len; k++)
                {
                    xSlices[k] = engine.TensorNarrow(input, cumAxis, k, 1);
                    gSlices[k] = engine.TensorNarrow(gradOutput, cumAxis, k, 1);
                }

                var dxSlices = new Tensor<T>[len];
                if (CumProdSuffixStaysInRange(input, output, gradOutput, cumAxis))
                {
                    // Ordinary in-range inputs: linear O(len) recorded recurrence
                    // dx_k = output[k-1] * S_k with S_k = g_k + x_{k+1} * S_{k+1}.
                    // Avoids division by x (preserving zero-input gradients and higher-order connectivity)
                    // while keeping tape entries and intermediate tensors O(len) instead of O(len^2).
                    var suffix = new Tensor<T>[len];
                    suffix[len - 1] = gSlices[len - 1];
                    for (int k = len - 2; k >= 0; k--)
                        suffix[k] = engine.TensorAdd(gSlices[k], engine.TensorMultiply(xSlices[k + 1], suffix[k + 1]));

                    dxSlices[0] = suffix[0];
                    for (int k = 1; k < len; k++)
                        dxSlices[k] = engine.TensorMultiply(engine.TensorNarrow(output, cumAxis, k - 1, 1), suffix[k]);
                }
                else if (typeof(T) == typeof(float) || typeof(T) == typeof(double) || typeof(T) == typeof(decimal))
                {
                    CumProdBackwardCreateGraphScaledFallback(xSlices, gSlices, dxSlices, engine);
                }
                else
                {
                    CumProdBackwardCreateGraphGenericFallback(xSlices, gSlices, output, cumAxis, dxSlices, engine);
                }

                recorded = engine.TensorConcatenate(dxSlices, cumAxis);
            }

            if (DifferentiableOps.IsGradientRequired(input)) DifferentiableOps.AccumulateGrad(grads, input, recorded, engine);
            return;
        }
        var ops = MathHelper.GetNumericOperations<T>();
        var grad = new Tensor<T>(input._shape);
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var yLease = output.Lease();
        var y = yLease.Span;
        using var dYLease = gradOutput.Lease();
        var dY = dYLease.Span;
        using var dXLease = grad.LeaseWritable();
        var dX = dXLease.Span;

        int rank = input.Rank;
        if (axis < 0) axis += rank;
        int axisLen = input._shape[axis];
        int outerSize = 1; for (int k = 0; k < axis; k++) outerSize *= input._shape[k];
        int innerSize = 1; for (int k = axis + 1; k < rank; k++) innerSize *= input._shape[k];

        // dx_k = (x_0 ... x_{k-1}) * S_k with S_k = dy_k + x_{k+1} * S_{k+1}: one pass, and no division, so a zero in the
        // input gets its gradient too.
        for (int outer = 0; outer < outerSize; outer++)
        {
            int first = outer * axisLen * innerSize;
            bool inRange = true;
            try
            {
                for (int k = axisLen - 1; k >= 0; k--)
                {
                    int row = first + k * innerSize;
                    if (k == axisLen - 1) dY.Slice(row, innerSize).CopyTo(dX.Slice(row, innerSize));
                    else
                        for (int at = row; at < row + innerSize; at++)
                        {
                            T next = dX[at + innerSize], product = ScalarOps.Multiply(ops, src[at + innerSize], next);
                            inRange &= ScalarOps.KeepsRange(ops, src[at + innerSize], next, product);
                            T sum = ScalarOps.Add(ops, dY[at], product);
                            inRange &= KeepsAddRange(ops, dY[at], product, sum);
                            dX[at] = sum;
                        }
                }

                for (int at = first + innerSize; at < first + axisLen * innerSize; at++)
                    dX[at] = ScalarOps.Multiply(ops, y[at - innerSize], dX[at]);
            }
            catch (OverflowException)
            {
                inRange = false;
            }

            // S_k can leave the number range where the gradient itself does not. Then every term is formed on its own
            // with range-scaled products so intermediate factors that cancel out never overflow or underflow.
            if (inRange) continue;
            if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            {
                CumProdBackwardScaledFallback(src, dY, dX, first, axisLen, innerSize);
            }
            else if (typeof(T) == typeof(decimal))
            {
                CumProdBackwardDecimalFallback(src, dY, dX, first, axisLen, innerSize);
            }
            else
            {
                for (int at = first; at < first + axisLen * innerSize; at++)
                {
                    T others = at - first < innerSize ? ops.One : y[at - innerSize], sum = ScalarOps.Multiply(ops, dY[at], others);
                    for (int later = at + innerSize; later < first + axisLen * innerSize; later += innerSize)
                    {
                        others = ScalarOps.Multiply(ops, others, src[later]);
                        sum = ScalarOps.Add(ops, sum, ScalarOps.Multiply(ops, dY[later], others));
                    }

                    dX[at] = sum;
                }
            }
        }

        if (DifferentiableOps.IsGradientRequired(input)) DifferentiableOps.AccumulateGrad(grads, input, grad, engine);
    }

    private static bool CumProdSuffixStaysInRange(Tensor<T> input, Tensor<T> output, Tensor<T> gradOutput, int axis)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int rank = input.Rank;
        int axisLen = input._shape[axis];
        int outerSize = 1; for (int k = 0; k < axis; k++) outerSize *= input._shape[k];
        int innerSize = 1; for (int k = axis + 1; k < rank; k++) innerSize *= input._shape[k];
        if (outerSize == 0 || innerSize == 0) return true;

        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var yLease = output.Lease();
        var y = yLease.Span;
        using var dYLease = gradOutput.Lease();
        var dY = dYLease.Span;

        var s = new T[innerSize];
        try
        {
            for (int outer = 0; outer < outerSize; outer++)
            {
                int first = outer * axisLen * innerSize;
                int lastRow = first + (axisLen - 1) * innerSize;
                dY.Slice(lastRow, innerSize).CopyTo(s);
                for (int i = 0; i < innerSize; i++)
                {
                    T prefix = y[lastRow - innerSize + i];
                    T gLast = dY[lastRow + i];
                    T dxLast = ScalarOps.Multiply(ops, prefix, gLast);
                    if (!ScalarOps.KeepsRange(ops, prefix, gLast, dxLast)) return false;
                }

                for (int k = axisLen - 2; k >= 0; k--)
                {
                    int row = first + k * innerSize;
                    for (int i = 0; i < innerSize; i++)
                    {
                        T xNext = src[row + innerSize + i];
                        T next = s[i];
                        T product = ScalarOps.Multiply(ops, xNext, next);
                        if (!ScalarOps.KeepsRange(ops, xNext, next, product)) return false;
                        T sum = ScalarOps.Add(ops, dY[row + i], product);
                        if (!KeepsAddRange(ops, dY[row + i], product, sum)) return false;
                        s[i] = sum;
                        if (k > 0)
                        {
                            T prefix = y[row - innerSize + i];
                            T dx = ScalarOps.Multiply(ops, prefix, sum);
                            if (!ScalarOps.KeepsRange(ops, prefix, sum, dx)) return false;
                        }
                    }
                }
            }
        }
        catch (OverflowException)
        {
            return false;
        }

        return true;
    }

    private static bool KeepsAddRange(INumericOperations<T> ops, T a, T b, T sum)
    {
        // Addition can cancel nonzero operands to exact zero without underflow; only overflow to Inf/NaN leaves range.
        if (typeof(T) == typeof(float))
        {
            float af = System.Runtime.CompilerServices.Unsafe.As<T, float>(ref a);
            float bf = System.Runtime.CompilerServices.Unsafe.As<T, float>(ref b);
            float sf = System.Runtime.CompilerServices.Unsafe.As<T, float>(ref sum);
            bool inputsFinite = !float.IsNaN(af) && !float.IsInfinity(af) && !float.IsNaN(bf) && !float.IsInfinity(bf);
            return !inputsFinite || (!float.IsNaN(sf) && !float.IsInfinity(sf));
        }

        if (typeof(T) == typeof(double))
        {
            double ad = System.Runtime.CompilerServices.Unsafe.As<T, double>(ref a);
            double bd = System.Runtime.CompilerServices.Unsafe.As<T, double>(ref b);
            double sd = System.Runtime.CompilerServices.Unsafe.As<T, double>(ref sum);
            bool inputsFinite = !double.IsNaN(ad) && !double.IsInfinity(ad) && !double.IsNaN(bd) && !double.IsInfinity(bd);
            return !inputsFinite || (!double.IsNaN(sd) && !double.IsInfinity(sd));
        }

        return true;
    }

    private struct ScaledProductState
    {
        internal double Mant;
        internal int Exp;
        internal bool HasZero;
        internal bool HasInf;
        internal bool HasNaN;

        internal static ScaledProductState One => new() { Mant = 1.0 };
    }

    private struct ScaledSumState
    {
        internal bool SumNaN;
        internal bool HasPosInf;
        internal bool HasNegInf;
    }

    private readonly struct ScaledTerm
    {
        internal readonly double Mant;
        internal readonly int Exp;

        internal ScaledTerm(double mant, int exp)
        {
            Mant = mant;
            Exp = exp;
        }
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static bool IsExactZero(double value) => (BitConverter.DoubleToInt64Bits(value) & long.MaxValue) == 0L;

    private static void CumProdBackwardCreateGraphGenericFallback(
        Tensor<T>[] xSlices, Tensor<T>[] gSlices, Tensor<T> output, int cumAxis,
        Tensor<T>[] dxSlices, IEngine engine)
    {
        int len = xSlices.Length;
        for (int k = 0; k < len; k++)
        {
            Tensor<T>? others = k == 0 ? null : engine.TensorNarrow(output, cumAxis, k - 1, 1);
            Tensor<T> acc = others is null ? gSlices[k] : engine.TensorMultiply(gSlices[k], others);
            for (int j = k + 1; j < len; j++)
            {
                others = others is null ? xSlices[j] : engine.TensorMultiply(others, xSlices[j]);
                acc = engine.TensorAdd(acc, engine.TensorMultiply(gSlices[j], others));
            }

            dxSlices[k] = acc;
        }
    }

    private static void CumProdBackwardCreateGraphScaledFallback(
        Tensor<T>[] xSlices, Tensor<T>[] gSlices, Tensor<T>[] dxSlices, IEngine engine)
    {
        // Normalize each slice by exact base-2 (float/double) or base-10 (decimal) constants,
        // renormalize after every product so mantissas stay bounded (preventing overflow on long axes),
        // and restore each term's net exponent in bounded finite steps so 0 * Inf never produces NaN
        // and higher-order derivatives wrt upstream gradients remain fully connected.
        int len = xSlices.Length;
        bool isDecimal = typeof(T) == typeof(decimal);
        var xScaled = new Tensor<T>[len];
        var gScaled = new Tensor<T>[len];
        var xExps = new int[len][];
        var gExps = new int[len][];
        for (int m = 0; m < len; m++)
        {
            xScaled[m] = NormalizeSlice(xSlices[m], isDecimal, engine, out xExps[m]);
            gScaled[m] = NormalizeSlice(gSlices[m], isDecimal, engine, out gExps[m]);
        }

        int sliceLen = xExps[0].Length;
        int[] sliceShape = (int[])xSlices[0]._shape.Clone();

        var scaledPrefix = new Tensor<T>?[len];
        var prefixExps = new int[len][];
        prefixExps[0] = new int[sliceLen];
        Tensor<T>? runningPrefix = null;
        int[] runningExp = new int[sliceLen];
        for (int k = 1; k < len; k++)
        {
            if (runningPrefix is null)
            {
                runningPrefix = xScaled[0];
                runningExp = (int[])xExps[0].Clone();
            }
            else
            {
                var prod = engine.TensorMultiply(runningPrefix, xScaled[k - 1]);
                runningPrefix = NormalizeSlice(prod, isDecimal, engine, out var deltaExp);
                runningExp = AddExponents(runningExp, xExps[k - 1], deltaExp);
            }

            scaledPrefix[k] = runningPrefix;
            prefixExps[k] = runningExp;
        }

        for (int k = 0; k < len; k++)
        {
            Tensor<T>? others = scaledPrefix[k];
            int[] othersExp = (int[])prefixExps[k].Clone();
            Tensor<T> acc = ScaleScaledTerm(others, gScaled[k], othersExp, gExps[k], sliceShape, isDecimal, engine);

            for (int j = k + 1; j < len; j++)
            {
                if (others is null)
                {
                    others = xScaled[j];
                    othersExp = (int[])xExps[j].Clone();
                }
                else
                {
                    var prod = engine.TensorMultiply(others, xScaled[j]);
                    others = NormalizeSlice(prod, isDecimal, engine, out var deltaExp);
                    othersExp = AddExponents(othersExp, xExps[j], deltaExp);
                }

                var term = ScaleScaledTerm(others, gScaled[j], othersExp, gExps[j], sliceShape, isDecimal, engine);
                acc = engine.TensorAdd(acc, term);
            }

            dxSlices[k] = acc;
        }
    }

    private static int[] AddExponents(int[] a, int[] b, int[] c)
    {
        int n = a.Length;
        var sum = new int[n];
        for (int i = 0; i < n; i++) sum[i] = a[i] + b[i] + c[i];
        return sum;
    }

    private static Tensor<T> ScaleScaledTerm(
        Tensor<T>? others, Tensor<T> gScaled, int[] othersExp, int[] gExp,
        int[] shape, bool isDecimal, IEngine engine)
    {
        Tensor<T> term = others is null ? gScaled : engine.TensorMultiply(gScaled, others);
        int n = othersExp.Length;
        var remaining = new int[n];
        bool anyNonZero = false;
        for (int i = 0; i < n; i++)
        {
            int net = othersExp[i] + gExp[i];
            remaining[i] = net;
            if (net != 0) anyNonZero = true;
        }

        if (!anyNonZero) return term;

        // Apply net exponent in bounded finite nonzero steps so 0 * Inf never occurs and
        // higher-order gradient edges remain intact.
        int stepLimit = isDecimal ? 14 : (typeof(T) == typeof(float) ? 64 : 512);
        while (true)
        {
            bool stillRemaining = false;
            var stepData = new T[n];
            for (int i = 0; i < n; i++)
            {
                int rem = remaining[i];
                int step = rem > stepLimit ? stepLimit : (rem < -stepLimit ? -stepLimit : rem);
                remaining[i] = rem - step;
                if (remaining[i] != 0) stillRemaining = true;
                stepData[i] = MakeRadixPower(step, isDecimal);
            }

            term = engine.TensorMultiply(term, new Tensor<T>(stepData, (int[])shape.Clone()));
            if (!stillRemaining) break;
        }

        return term;
    }

    private static T MakeRadixPower(int exp, bool isDecimal)
    {
        if (isDecimal)
        {
            decimal d = ScaleDecimalPow10(1m, exp);
            return System.Runtime.CompilerServices.Unsafe.As<decimal, T>(ref d);
        }

        double factor = Math.Pow(2.0, exp);
        if (typeof(T) == typeof(float))
        {
            float f = (float)factor;
            return System.Runtime.CompilerServices.Unsafe.As<float, T>(ref f);
        }

        return System.Runtime.CompilerServices.Unsafe.As<double, T>(ref factor);
    }

    private static Tensor<T> NormalizeSlice(Tensor<T> slice, bool isDecimal, IEngine engine, out int[] exponents)
    {
        if (isDecimal) return NormalizeSliceByPow10(slice, engine, out exponents);
        return NormalizeSliceByPow2(slice, engine, out exponents);
    }

    private static Tensor<T> NormalizeSliceByPow10(Tensor<T> slice, IEngine engine, out int[] exponents)
    {
        using var lease = slice.Lease();
        var span = lease.Span;
        int n = span.Length;
        exponents = new int[n];
        var invScale = new T[n];
        var ops = MathHelper.GetNumericOperations<T>();

        for (int i = 0; i < n; i++)
        {
            T raw = span[i];
            decimal val = System.Runtime.CompilerServices.Unsafe.As<T, decimal>(ref raw);
            if (val == 0m)
            {
                exponents[i] = 0;
                invScale[i] = ops.One;
                continue;
            }

            NormalizeDecimal(val, out _, out int exp10);
            int negExp = exp10 > 28 ? -28 : (exp10 < -28 ? 28 : -exp10);
            exponents[i] = -negExp;
            decimal factor = ScaleDecimalPow10(1m, negExp);
            invScale[i] = System.Runtime.CompilerServices.Unsafe.As<decimal, T>(ref factor);
        }

        return engine.TensorMultiply(slice, new Tensor<T>(invScale, (int[])slice._shape.Clone()));
    }

    private static Tensor<T> NormalizeSliceByPow2(Tensor<T> slice, IEngine engine, out int[] exponents)
    {
        bool isFloat = typeof(T) == typeof(float);
        using var lease = slice.Lease();
        var span = lease.Span;
        int n = span.Length;
        exponents = new int[n];
        var invScale = new T[n];
        var ops = MathHelper.GetNumericOperations<T>();

        for (int i = 0; i < n; i++)
        {
            T raw = span[i];
            double val = isFloat
                ? System.Runtime.CompilerServices.Unsafe.As<T, float>(ref raw)
                : System.Runtime.CompilerServices.Unsafe.As<T, double>(ref raw);
            if (IsExactZero(val) || double.IsNaN(val) || double.IsInfinity(val))
            {
                exponents[i] = 0;
                invScale[i] = ops.One;
                continue;
            }

            double abs = Math.Abs(val);
            int exp;
            long bits = BitConverter.DoubleToInt64Bits(abs);
            int rawExp = (int)((bits >> 52) & 0x7FFL);
            if (rawExp == 0)
            {
                // Subnormal double: multiply by 2^54 to normalize, then extract exponent.
                double norm = abs * 18014398509481984.0;
                long normBits = BitConverter.DoubleToInt64Bits(norm);
                exp = (int)((normBits >> 52) & 0x7FFL) - 1023 - 54;
            }
            else
            {
                exp = rawExp - 1023;
            }

            // Clamp inverse exponent so 2^(-exp) itself never overflows/underflows in T.
            int minInv = isFloat ? -126 : -1022;
            int maxInv = isFloat ? 127 : 1023;
            int negExp = -exp;
            if (negExp < minInv) negExp = minInv;
            else if (negExp > maxInv) negExp = maxInv;
            exp = -negExp;

            exponents[i] = exp;
            double factor = Math.Pow(2.0, negExp);
            if (isFloat)
            {
                float f = (float)factor;
                invScale[i] = System.Runtime.CompilerServices.Unsafe.As<float, T>(ref f);
            }
            else
            {
                invScale[i] = System.Runtime.CompilerServices.Unsafe.As<double, T>(ref factor);
            }
        }

        var scaleTensor = new Tensor<T>(invScale, (int[])slice._shape.Clone());
        return engine.TensorMultiply(slice, scaleTensor);
    }

    private static void NormalizeDecimal(decimal value, out decimal mant, out int exp10)
    {
        if (value == 0m)
        {
            mant = 0m;
            exp10 = 0;
            return;
        }

        decimal abs = value < 0m ? -value : value;
        exp10 = 0;
        while (abs >= 10m)
        {
            abs /= 10m;
            exp10++;
        }

        while (abs < 1m)
        {
            abs *= 10m;
            exp10--;
        }

        mant = value < 0m ? -abs : abs;
    }

    private static decimal ScaleDecimalPow10(decimal mant, int exp10)
    {
        if (mant == 0m) return 0m;
        decimal result = mant;
        while (exp10 > 0)
        {
            int step = Math.Min(exp10, 9);
            decimal factor = 1m;
            for (int i = 0; i < step; i++) factor *= 10m;
            result *= factor;
            exp10 -= step;
        }

        while (exp10 < 0)
        {
            int step = Math.Min(-exp10, 9);
            decimal factor = 1m;
            for (int i = 0; i < step; i++) factor *= 10m;
            result /= factor;
            exp10 += step;
            if (result == 0m) break;
        }

        return result;
    }

    private static decimal SumScaledDecimalTerms(List<(decimal Mant, int Exp10)> terms)
    {
        if (terms.Count == 0) return 0m;
        int maxExp = int.MinValue;
        for (int i = 0; i < terms.Count; i++)
        {
            if (terms[i].Exp10 > maxExp) maxExp = terms[i].Exp10;
        }

        // Accumulate all terms aligned to maxExp (keeping mantissas near [1, 10) so intermediate
        // cancelling terms above 7.9e28 never overflow before the final sum is rescaled).
        decimal accMant = 0m;
        int accExp = maxExp;
        for (int i = 0; i < terms.Count; i++)
        {
            int shift = terms[i].Exp10 - accExp;
            if (shift < -28) continue;
            decimal aligned = ScaleDecimalPow10(terms[i].Mant, shift);
            // Guard against accMant growing near decimal.MaxValue across many terms.
            if (Math.Abs(accMant) > 1e20m)
            {
                NormalizeDecimal(accMant, out accMant, out int delta);
                accExp += delta;
                aligned = ScaleDecimalPow10(aligned, -delta);
            }

            accMant += aligned;
        }

        if (accMant == 0m) return 0m;
        NormalizeDecimal(accMant, out decimal finalMant, out int finalDelta);
        return ScaleDecimalPow10(finalMant, accExp + finalDelta);
    }

    private static void CumProdBackwardDecimalFallback(
        ReadOnlySpan<T> src, ReadOnlySpan<T> dY, Span<T> dX,
        int first, int axisLen, int innerSize)
    {
        var xMant = new decimal[axisLen];
        var xExp = new int[axisLen];
        var xZero = new bool[axisLen];
        var prefixMant = new decimal[axisLen];
        var prefixExp = new int[axisLen];
        var prefixZero = new bool[axisLen];
        var terms = new List<(decimal Mant, int Exp10)>(axisLen);

        for (int inner = 0; inner < innerSize; inner++)
        {
            for (int m = 0; m < axisLen; m++)
            {
                T raw = src[first + m * innerSize + inner];
                decimal val = System.Runtime.CompilerServices.Unsafe.As<T, decimal>(ref raw);
                xZero[m] = val == 0m;
                NormalizeDecimal(val, out xMant[m], out xExp[m]);
            }

            // Build running prefix products once per fibre in O(axisLen).
            decimal pMant = 1m;
            int pExp = 0;
            bool pZero = false;
            for (int k = 0; k < axisLen; k++)
            {
                prefixMant[k] = pMant;
                prefixExp[k] = pExp;
                prefixZero[k] = pZero;
                if (xZero[k])
                {
                    pZero = true;
                    pMant = 0m;
                    pExp = 0;
                }
                else if (!pZero)
                {
                    pMant *= xMant[k];
                    pExp += xExp[k];
                    NormalizeDecimal(pMant, out pMant, out int delta);
                    pExp += delta;
                }
            }

            // For each k, advance the omitted-factor product incrementally across j >= k in O(axisLen^2) total.
            for (int k = 0; k < axisLen; k++)
            {
                terms.Clear();
                decimal othersMant = prefixMant[k];
                int othersExp = prefixExp[k];
                bool othersZero = prefixZero[k];

                for (int j = k; j < axisLen; j++)
                {
                    if (j > k)
                    {
                        if (xZero[j])
                        {
                            othersZero = true;
                            othersMant = 0m;
                            othersExp = 0;
                        }
                        else if (!othersZero)
                        {
                            othersMant *= xMant[j];
                            othersExp += xExp[j];
                            NormalizeDecimal(othersMant, out othersMant, out int delta);
                            othersExp += delta;
                        }
                    }

                    if (othersZero) break;

                    T rawG = dY[first + j * innerSize + inner];
                    decimal gVal = System.Runtime.CompilerServices.Unsafe.As<T, decimal>(ref rawG);
                    if (gVal == 0m) continue;

                    NormalizeDecimal(gVal, out decimal gMant, out int gExp);
                    decimal termMant = othersMant * gMant;
                    int termExp = othersExp + gExp;
                    NormalizeDecimal(termMant, out termMant, out int termDelta);
                    terms.Add((termMant, termExp + termDelta));
                }

                decimal sum = SumScaledDecimalTerms(terms);
                dX[first + k * innerSize + inner] = System.Runtime.CompilerServices.Unsafe.As<decimal, T>(ref sum);
            }
        }
    }

    private static void CumProdBackwardScaledFallback(
        ReadOnlySpan<T> src, ReadOnlySpan<T> dY, Span<T> dX,
        int first, int axisLen, int innerSize)
    {
        bool isFloat = typeof(T) == typeof(float);
        var terms = new List<ScaledTerm>(axisLen);
        for (int inner = 0; inner < innerSize; inner++)
        {
            for (int k = 0; k < axisLen; k++)
            {
                var state = ScaledProductState.One;

                // Multiply prefix factors 0 .. k-1 without relying on potentially overflowed/underflowed y.
                for (int m = 0; m < k; m++)
                {
                    double v = ReadAsDouble(src[first + m * innerSize + inner], isFloat);
                    MultiplyScaledFactor(v, ref state);
                }

                terms.Clear();
                ScaledSumState sumState = default;
                for (int j = k; j < axisLen; j++)
                {
                    if (j > k)
                    {
                        double v = ReadAsDouble(src[first + j * innerSize + inner], isFloat);
                        MultiplyScaledFactor(v, ref state);
                    }

                    double dy = ReadAsDouble(dY[first + j * innerSize + inner], isFloat);
                    AddScaledTerm(dy, in state, terms, ref sumState);
                }

                double result;
                if (sumState.SumNaN || (sumState.HasPosInf && sumState.HasNegInf)) result = double.NaN;
                else if (sumState.HasPosInf) result = double.PositiveInfinity;
                else if (sumState.HasNegInf) result = double.NegativeInfinity;
                else result = SumScaledTerms(terms);

                int at = first + k * innerSize + inner;
                dX[at] = WriteFromDouble(result, isFloat);
            }
        }
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static double ReadAsDouble(T value, bool isFloat)
    {
        if (isFloat) return System.Runtime.CompilerServices.Unsafe.As<T, float>(ref value);
        return System.Runtime.CompilerServices.Unsafe.As<T, double>(ref value);
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static T WriteFromDouble(double value, bool isFloat)
    {
        if (isFloat)
        {
            float f = (float)value;
            return System.Runtime.CompilerServices.Unsafe.As<float, T>(ref f);
        }

        return System.Runtime.CompilerServices.Unsafe.As<double, T>(ref value);
    }

    private static void MultiplyScaledFactor(double value, ref ScaledProductState state)
    {
        if (double.IsNaN(value))
        {
            state.HasNaN = true;
            return;
        }

        if (double.IsInfinity(value))
        {
            state.HasInf = true;
            if (value < 0.0) state.Mant = -state.Mant;
            return;
        }

        if (IsExactZero(value))
        {
            state.HasZero = true;
            return;
        }

        SplitMantissaExp(value, out double fm, out int fe);
        state.Mant *= fm;
        state.Exp += fe;
        if (Math.Abs(state.Mant) < 0.5)
        {
            state.Mant *= 2.0;
            state.Exp -= 1;
        }
    }

    private static void AddScaledTerm(
        double dy, in ScaledProductState state, List<ScaledTerm> terms, ref ScaledSumState sumState)
    {
        if (double.IsNaN(dy) || state.HasNaN || (state.HasZero && state.HasInf))
        {
            sumState.SumNaN = true;
            return;
        }

        if (state.HasInf)
        {
            if (IsExactZero(dy))
            {
                sumState.SumNaN = true;
                return;
            }

            bool positive = (dy > 0.0) == (state.Mant >= 0.0);
            if (positive) sumState.HasPosInf = true;
            else sumState.HasNegInf = true;
            return;
        }

        if (state.HasZero)
        {
            if (double.IsInfinity(dy)) sumState.SumNaN = true;
            return;
        }

        if (IsExactZero(dy))
            return;

        if (double.IsInfinity(dy))
        {
            bool positive = (dy > 0.0) == (state.Mant >= 0.0);
            if (positive) sumState.HasPosInf = true;
            else sumState.HasNegInf = true;
            return;
        }

        SplitMantissaExp(dy, out double dm, out int de);
        double prodMant = state.Mant * dm;
        int prodExp = state.Exp + de;
        if (Math.Abs(prodMant) < 0.5)
        {
            prodMant *= 2.0;
            prodExp -= 1;
        }

        terms.Add(new ScaledTerm(prodMant, prodExp));
    }

    private static double SumScaledTerms(List<ScaledTerm> terms)
    {
        if (terms.Count == 0) return 0.0;

        // Sort descending by exponent so large cancelling terms (e.g., +1e418 and -1e418) combine and
        // cancel cleanly before smaller terms are added, without overflowing ordinary FP64 intermediates.
        terms.Sort(static (a, b) => b.Exp.CompareTo(a.Exp));

        var acc = new List<ScaledTerm>(terms.Count);
        for (int i = 0; i < terms.Count; i++)
        {
            var cur = terms[i];
            while (acc.Count > 0)
            {
                var top = acc[acc.Count - 1];
                int diff = top.Exp - cur.Exp;
                if (diff > 54) break;

                acc.RemoveAt(acc.Count - 1);
                double scaledCur = diff == 0 ? cur.Mant : ScaleByPowerOfTwo(cur.Mant, -diff);
                double combined = top.Mant + scaledCur;
                if (IsExactZero(combined))
                {
                    cur = default;
                    break;
                }

                SplitMantissaExp(combined, out double cm, out int ce);
                cur = new ScaledTerm(cm, top.Exp + ce);
            }

            if (!IsExactZero(cur.Mant)) acc.Add(cur);
        }

        if (acc.Count == 0) return 0.0;
        int topExp = acc[0].Exp;
        double total = 0.0;
        for (int i = 0; i < acc.Count; i++)
        {
            int shift = acc[i].Exp - topExp;
            if (shift < -1074) break;
            total += ScaleByPowerOfTwo(acc[i].Mant, shift);
        }

        return ScaleByPowerOfTwo(total, topExp);
    }

    private static void SplitMantissaExp(double value, out double mantissa, out int exponent)
    {
        long bits = BitConverter.DoubleToInt64Bits(value);
        int rawExp = (int)((bits >> 52) & 0x7FFL);
        if (rawExp == 0)
        {
            value *= 18014398509481984.0; // 2^54 normalizes any nonzero FP64 subnormal
            bits = BitConverter.DoubleToInt64Bits(value);
            rawExp = (int)((bits >> 52) & 0x7FFL) - 54;
        }

        exponent = rawExp - 1022;
        long mantBits = (bits & unchecked((long)0x800FFFFFFFFFFFFFL)) | (1022L << 52);
        mantissa = BitConverter.Int64BitsToDouble(mantBits);
    }

    private static double ScaleByPowerOfTwo(double value, int exponent)
    {
        if (IsExactZero(value) || double.IsNaN(value) || double.IsInfinity(value))
            return value;

        while (exponent > 1022)
        {
            value *= BitConverter.Int64BitsToDouble(2045L << 52); // 2^1022
            exponent -= 1022;
            if (double.IsInfinity(value)) return value;
        }

        while (exponent < -1022)
        {
            value *= BitConverter.Int64BitsToDouble(1L << 52); // 2^-1022
            exponent += 1022;
            if (IsExactZero(value)) return value;
        }

        if (exponent == 0) return value;
        double scale = BitConverter.Int64BitsToDouble((long)(exponent + 1023) << 52);
        return value * scale;
    }

    /// <summary>
    /// CumMax backward: gradient flows to the position that *set* the running
    /// max at each output index. When the same argmax wins multiple steps,
    /// the contributions accumulate on that input position.
    /// </summary>
    internal static void CumMaxBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
        => CumExtremaBackward(gradOutput, inputs, output, savedState, engine, grads, isMax: true);

    /// <summary>CumMin backward: symmetric to CumMax (argmin).</summary>
    internal static void CumMinBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
        => CumExtremaBackward(gradOutput, inputs, output, savedState, engine, grads, isMax: false);

    private static void CumExtremaBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads,
        bool isMax)
    {
        int axis = (int)savedState[0];
        var ops = MathHelper.GetNumericOperations<T>();
        var input = inputs[0];
        var grad = new Tensor<T>(input._shape);
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var dYLease = gradOutput.Lease();
        var dY = dYLease.Span;
        using var dXLease = grad.LeaseWritable();
        var dX = dXLease.Span;
        var zero = ops.Zero;
        for (int i = 0; i < dX.Length; i++) dX[i] = zero;
        var routeTo = CreatesGraph ? new List<int>() : null;
        var routeFrom = CreatesGraph ? new List<int>() : null;

        int rank = input.Rank;
        if (axis < 0) axis += rank;
        int axisLen = input._shape[axis];
        int outerSize = 1; for (int k = 0; k < axis; k++) outerSize *= input._shape[k];
        int innerSize = 1; for (int k = axis + 1; k < rank; k++) innerSize *= input._shape[k];

        for (int outer = 0; outer < outerSize; outer++)
            for (int inner = 0; inner < innerSize; inner++)
            {
                int argExt = 0;
                T currExt = src[outer * axisLen * innerSize + inner];
                for (int i = 0; i < axisLen; i++)
                {
                    int pos = outer * axisLen * innerSize + i * innerSize + inner;
                    var v = src[pos];
                    bool updates = isMax ? ScalarOps.Greater(ops, v, currExt) : ScalarOps.Less(ops, v, currExt);
                    if (i == 0 || updates)
                    {
                        currExt = v;
                        argExt = i;
                    }
                    int argPos = outer * axisLen * innerSize + argExt * innerSize + inner;
                    dX[argPos] = ScalarOps.Add(ops, dX[argPos], dY[pos]);
                    routeTo?.Add(argPos);
                    routeFrom?.Add(pos);
                }
            }

        // Under create-graph the same routing (each output's gradient to the position holding its running extreme)
        // as a recorded sparse map, connected to the upstream gradient.
        if (routeTo is not null)
            grad = SparseMap(gradOutput, (int[])input._shape.Clone(), routeTo.ToArray(), routeFrom!.ToArray(), null);
        DifferentiableOps.AccumulateGrad(grads, input, grad, engine);
    }

    /// <summary>
    /// LogCumSumExp backward. Using softmax relationship:
    ///   y_i = log Σ_{j≤i} exp(x_j)
    ///   dy_i/dx_k = exp(x_k - y_i)   for k ≤ i.
    /// So dL/dx_k = Σ_{i≥k} dL/dy_i · exp(x_k - y_i).
    /// </summary>
    internal static void LogCumSumExpBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int axis = (int)savedState[0];
        if (CreatesGraph)
        {
            // dx_k = exp(x_k)·Σ_{i≥k} g_i·exp(-y_i) as recorded ops (the kernel below's Σ g_i·exp(x_k - y_i)).
            int cumAxis = axis < 0 ? axis + inputs[0].Rank : axis;
            var weighted = engine.TensorMultiply(gradOutput, engine.TensorExp(engine.TensorNegate(output)));
            var recorded = engine.TensorMultiply(engine.TensorExp(inputs[0]), ReverseCumSum(engine, weighted, cumAxis));
            if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], recorded, engine);
            return;
        }
        var ops = MathHelper.GetNumericOperations<T>();
        var input = inputs[0];
        var grad = new Tensor<T>(input._shape);
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var yLease = output.Lease();
        var y = yLease.Span;
        using var dYLease = gradOutput.Lease();
        var dY = dYLease.Span;
        using var dXLease = grad.LeaseWritable();
        var dX = dXLease.Span;

        int rank = input.Rank;
        if (axis < 0) axis += rank;
        int axisLen = input._shape[axis];
        int outerSize = 1; for (int k = 0; k < axis; k++) outerSize *= input._shape[k];
        int innerSize = 1; for (int k = axis + 1; k < rank; k++) innerSize *= input._shape[k];

        for (int outer = 0; outer < outerSize; outer++)
            for (int inner = 0; inner < innerSize; inner++)
                for (int k = 0; k < axisLen; k++)
                {
                    int xPos = outer * axisLen * innerSize + k * innerSize + inner;
                    T acc = ops.Zero;
                    for (int i = k; i < axisLen; i++)
                    {
                        int yPos = outer * axisLen * innerSize + i * innerSize + inner;
                        acc = ops.Add(acc, ops.Multiply(dY[yPos], ops.Exp(ops.Subtract(src[xPos], y[yPos]))));
                    }
                    dX[xPos] = acc;
                }

        if (DifferentiableOps.IsGradientRequired(input)) DifferentiableOps.AccumulateGrad(grads, input, grad, engine);
    }

    /// <summary>ClampMin backward: gradient passes only where x &gt;= min.</summary>
    internal static void ClampMinBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var min = (T)savedState[0];
        if (min is float minBound && engine.TryGet<DirectGpuTensorEngine>(out var gpu)
            && gpu.TryOneSidedClampBackwardOnDevice(gradOutput, inputs[0], minBound, lowerBound: true) is { } deviceGrad)
        {
            if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], deviceGrad, engine);
            return;
        }
        var input = inputs[0];
        // grad * (x >= min) as engine ops: grad - grad * (x < min). Exactly the pass-through rule of the former host
        // loop (including at x == min), but it stays on the device on the GPU engine instead of reading both
        // tensors back to the host every backward.
        var clamped = engine.TensorMultiply(gradOutput, engine.TensorLessThan(input, min));
        if (DifferentiableOps.IsGradientRequired(input)) DifferentiableOps.AccumulateGrad(grads, input, engine.TensorSubtract(gradOutput, clamped), engine);
    }

    /// <summary>ClampMax backward: gradient passes only where x &lt;= max.</summary>
    internal static void ClampMaxBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var max = (T)savedState[0];
        if (max is float maxBound && engine.TryGet<DirectGpuTensorEngine>(out var gpu)
            && gpu.TryOneSidedClampBackwardOnDevice(gradOutput, inputs[0], maxBound, lowerBound: false) is { } deviceGrad)
        {
            if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], deviceGrad, engine);
            return;
        }
        var input = inputs[0];
        // grad * (x <= max) = grad - grad * (x > max), on the device (see ClampMinBackward).
        var clamped = engine.TensorMultiply(gradOutput, engine.TensorGreaterThan(input, max));
        if (DifferentiableOps.IsGradientRequired(input)) DifferentiableOps.AccumulateGrad(grads, input, engine.TensorSubtract(gradOutput, clamped), engine);
    }

    // =====================================================================
    // Element-wise binary math backwards
    // =====================================================================

    /// <summary>Hypot backward: d/da √(a²+b²) = a/√(a²+b²), d/db = b/√.</summary>
    internal static void HypotBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var a = inputs[0]; var b = inputs[1];
        if (CreatesGraph)
        {
            // a/y and b/y as recorded ops, 0 where y = 0 (as below).
            var yZero = HostMask(output, v => v == 0);
            var ys = SafeArgument(engine, output, yZero, 1);
            var zeros = ConstantLike(output, 0);
            if (DifferentiableOps.IsGradientRequired(a)) AccumulateScaled(grads, a, gradOutput, Select(engine, yZero, zeros, engine.TensorDivide(a, ys)), engine);
            if (DifferentiableOps.IsGradientRequired(b)) AccumulateScaled(grads, b, gradOutput, Select(engine, yZero, zeros, engine.TensorDivide(b, ys)), engine);
            return;
        }
        using var yLease = output.Lease();
        var y = yLease.Span;
        var aSrc = a.AsSpan(); var bSrc = b.AsSpan();
        using var dYLease = gradOutput.Lease();
        var dY = dYLease.Span;
        var gA = new Tensor<T>(a._shape); var gB = new Tensor<T>(b._shape);
        var dA = gA.AsWritableSpan(); var dB = gB.AsWritableSpan();
        var zero = ops.Zero;
        for (int i = 0; i < y.Length; i++)
        {
            if (ops.Equals(y[i], zero)) { dA[i] = zero; dB[i] = zero; continue; }
            dA[i] = ops.Multiply(dY[i], ops.Divide(aSrc[i], y[i]));
            dB[i] = ops.Multiply(dY[i], ops.Divide(bSrc[i], y[i]));
        }
        if (DifferentiableOps.IsGradientRequired(a)) DifferentiableOps.AccumulateGrad(grads, a, gA, engine);
        if (DifferentiableOps.IsGradientRequired(b)) DifferentiableOps.AccumulateGrad(grads, b, gB, engine);
    }

    /// <summary>Copysign backward: d/da = sign(b) · sign(a) ≈ 1 (identity-ish); d/db = 0.</summary>
    internal static void CopysignBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var a = inputs[0];
        var b = inputs[1];
        if (CreatesGraph)
        {
            // ±1 by whether the signs agree: a constant (piecewise) factor.
            AccumulateScaled(grads, a, gradOutput, HostMap(a, b, (x, y) => (x >= 0) == (y >= 0) ? 1.0 : -1.0), engine);
            return;
        }
        var aSrc = a.AsSpan(); var bSrc = b.AsSpan();
        using var dYLease = gradOutput.Lease();
        var dY = dYLease.Span;
        var gA = new Tensor<T>(a._shape);
        using var dALease = gA.LeaseWritable();
        var dA = dALease.Span;
        var zero = ops.Zero;
        for (int i = 0; i < dA.Length; i++)
        {
            // d|a|/da = sign(a); copysign(a,b) = |a| · sign(b).
            bool sameSign = (ops.GreaterThanOrEquals(aSrc[i], zero) == ops.GreaterThanOrEquals(bSrc[i], zero));
            dA[i] = sameSign ? dY[i] : ops.Negate(dY[i]);
        }
        DifferentiableOps.AccumulateGrad(grads, a, gA, engine);
        // dL/db is 0 (b only supplies the sign, not a smooth parameter).
    }

    /// <summary>Fmod backward: d/da = 1 where the mod didn't wrap; d/db = -trunc(a/b).</summary>
    internal static void FmodBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // Use the identity fmod(a, b) = a - trunc(a/b)·b → d/da = 1, d/db = -trunc(a/b).
        var ops = MathHelper.GetNumericOperations<T>();
        var a = inputs[0]; var b = inputs[1];
        if (CreatesGraph)
        {
            // The quotient is piecewise constant: a constant factor (0 where b = 0, as below).
            if (DifferentiableOps.IsGradientRequired(a)) DifferentiableOps.AccumulateGrad(grads, a, gradOutput, engine);
            if (DifferentiableOps.IsGradientRequired(b)) AccumulateScaled(grads, b, gradOutput, HostMap(a, b, (x, y) => y == 0 ? 0.0 : -Math.Truncate(x / y)), engine);
            return;
        }
        var aSrc = a.AsSpan(); var bSrc = b.AsSpan();
        using var dYLease = gradOutput.Lease();
        var dY = dYLease.Span;
        var gA = new Tensor<T>(a._shape);
        var gB = new Tensor<T>(b._shape);
        var dA = gA.AsWritableSpan(); var dB = gB.AsWritableSpan();
        var zero = ops.Zero;
        for (int i = 0; i < dA.Length; i++)
        {
            dA[i] = dY[i];
            if (ops.Equals(bSrc[i], zero)) { dB[i] = zero; continue; }
            var q = ops.Divide(aSrc[i], bSrc[i]);
            var qTrunc = ops.LessThan(q, zero) ? ops.Ceiling(q) : ops.Floor(q);
            dB[i] = ops.Negate(ops.Multiply(dY[i], qTrunc));
        }
        if (DifferentiableOps.IsGradientRequired(a)) DifferentiableOps.AccumulateGrad(grads, a, gA, engine);
        if (DifferentiableOps.IsGradientRequired(b)) DifferentiableOps.AccumulateGrad(grads, b, gB, engine);
    }

    /// <summary>Remainder backward: d/da = 1, d/db = -floor(a/b).</summary>
    internal static void RemainderBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var a = inputs[0]; var b = inputs[1];
        if (CreatesGraph)
        {
            if (DifferentiableOps.IsGradientRequired(a)) DifferentiableOps.AccumulateGrad(grads, a, gradOutput, engine);
            if (DifferentiableOps.IsGradientRequired(b)) AccumulateScaled(grads, b, gradOutput, HostMap(a, b, (x, y) => y == 0 ? 0.0 : -Math.Floor(x / y)), engine);
            return;
        }
        var aSrc = a.AsSpan(); var bSrc = b.AsSpan();
        using var dYLease = gradOutput.Lease();
        var dY = dYLease.Span;
        var gA = new Tensor<T>(a._shape);
        var gB = new Tensor<T>(b._shape);
        var dA = gA.AsWritableSpan(); var dB = gB.AsWritableSpan();
        var zero = ops.Zero;
        for (int i = 0; i < dA.Length; i++)
        {
            dA[i] = dY[i];
            if (ops.Equals(bSrc[i], zero)) { dB[i] = zero; continue; }
            var q = ops.Floor(ops.Divide(aSrc[i], bSrc[i]));
            dB[i] = ops.Negate(ops.Multiply(dY[i], q));
        }
        if (DifferentiableOps.IsGradientRequired(a)) DifferentiableOps.AccumulateGrad(grads, a, gA, engine);
        if (DifferentiableOps.IsGradientRequired(b)) DifferentiableOps.AccumulateGrad(grads, b, gB, engine);
    }

    /// <summary>FloatPower backward: y = a^b; d/da = b·a^(b-1); d/db = y·ln(a).</summary>
    internal static void FloatPowerBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var a = inputs[0]; var b = inputs[1];
        if (CreatesGraph)
        {
            // d/da = b·a^(b-1) = b·y/a (0 at a = 0); d/db = y·ln(a) (0 for a ≤ 0), as recorded ops.
            // Each partial is built (and recorded) only for an input that needs it.
            var zeros = ConstantLike(a, 0);
            if (DifferentiableOps.IsGradientRequired(a))
            {
                var aZero = HostMask(a, v => v == 0);
                var partialA = engine.TensorDivide(engine.TensorMultiply(b, output), SafeArgument(engine, a, aZero, 1));
                AccumulateScaled(grads, a, gradOutput, Select(engine, aZero, zeros, partialA), engine);
            }
            if (DifferentiableOps.IsGradientRequired(b))
            {
                var aNonPositive = HostMask(a, v => v <= 0);
                var partialB = engine.TensorMultiply(output, engine.TensorLog(SafeArgument(engine, a, aNonPositive, 1)));
                AccumulateScaled(grads, b, gradOutput, Select(engine, aNonPositive, zeros, partialB), engine);
            }
            return;
        }
        var aSrc = a.AsSpan(); var bSrc = b.AsSpan();
        using var ySrcLease = output.Lease();
        var ySrc = ySrcLease.Span;
        using var dYLease = gradOutput.Lease();
        var dY = dYLease.Span;
        var gA = new Tensor<T>(a._shape);
        var gB = new Tensor<T>(b._shape);
        var dA = gA.AsWritableSpan(); var dB = gB.AsWritableSpan();
        var one = ops.One; var zero = ops.Zero;
        for (int i = 0; i < dA.Length; i++)
        {
            // d/da = b · a^(b-1)
            var aPowBm1 = ops.Equals(aSrc[i], zero) ? zero : ops.Power(aSrc[i], ops.Subtract(bSrc[i], one));
            dA[i] = ops.Multiply(dY[i], ops.Multiply(bSrc[i], aPowBm1));
            // d/db = y · ln(a); undefined at a ≤ 0 — zero out to keep the pass-through sane.
            dB[i] = ops.LessThanOrEquals(aSrc[i], zero)
                ? zero
                : ops.Multiply(dY[i], ops.Multiply(ySrc[i], ops.Log(aSrc[i])));
        }
        if (DifferentiableOps.IsGradientRequired(a)) DifferentiableOps.AccumulateGrad(grads, a, gA, engine);
        if (DifferentiableOps.IsGradientRequired(b)) DifferentiableOps.AccumulateGrad(grads, b, gB, engine);
    }

    /// <summary>Ldexp backward: d/dx = 2^exp; d/dexp is non-diff (int).</summary>
    internal static void LdexpBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var x = inputs[0];
        // exp is stored in savedState as Tensor<int>; non-differentiable.
        var expT = (Tensor<int>)savedState[0];
        if (CreatesGraph)
        {
            // 2^exp is a constant factor.
            var scales = new double[expT.Length];
            using (var expLease = expT.Lease())
                for (int i = 0; i < scales.Length; i++) scales[i] = System.Math.Pow(2.0, expLease.Span[i]);
            AccumulateScaled(grads, x, gradOutput, RoIAlignPlan.FromDoubles<T>(scales, (int[])x._shape.Clone()), engine);
            return;
        }
        using var eSrcLease = expT.Lease();
        var eSrc = eSrcLease.Span;
        using var dYLease = gradOutput.Lease();
        var dY = dYLease.Span;
        var gX = new Tensor<T>(x._shape);
        using var dXLease = gX.LeaseWritable();
        var dX = dXLease.Span;
        for (int i = 0; i < dX.Length; i++)
        {
            var scale = ops.FromDouble(System.Math.Pow(2.0, eSrc[i]));
            dX[i] = ops.Multiply(dY[i], scale);
        }
        DifferentiableOps.AccumulateGrad(grads, x, gX, engine);
    }

    /// <summary>LogAddExp backward: d/da = σ(a-b); d/db = σ(b-a), where σ is sigmoid.</summary>
    internal static void LogAddExpBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var a = inputs[0]; var b = inputs[1];
        var aSrc = a.AsSpan(); var bSrc = b.AsSpan();
        using var ySrcLease = output.Lease();
        var ySrc = ySrcLease.Span;
        using var dYLease = gradOutput.Lease();
        var dY = dYLease.Span;
        var gA = new Tensor<T>(a._shape);
        var gB = new Tensor<T>(b._shape);
        var dA = gA.AsWritableSpan(); var dB = gB.AsWritableSpan();
        if (CreatesGraph)
        {
            if (DifferentiableOps.IsGradientRequired(a)) AccumulateScaled(grads, a, gradOutput, engine.TensorExp(engine.TensorSubtract(a, output)), engine);
            if (DifferentiableOps.IsGradientRequired(b)) AccumulateScaled(grads, b, gradOutput, engine.TensorExp(engine.TensorSubtract(b, output)), engine);
            return;
        }
        for (int i = 0; i < dA.Length; i++)
        {
            // d/da log(e^a + e^b) = e^a / (e^a + e^b) = e^(a-y).
            var wA = ops.Exp(ops.Subtract(aSrc[i], ySrc[i]));
            var wB = ops.Exp(ops.Subtract(bSrc[i], ySrc[i]));
            dA[i] = ops.Multiply(dY[i], wA);
            dB[i] = ops.Multiply(dY[i], wB);
        }
        if (DifferentiableOps.IsGradientRequired(a)) DifferentiableOps.AccumulateGrad(grads, a, gA, engine);
        if (DifferentiableOps.IsGradientRequired(b)) DifferentiableOps.AccumulateGrad(grads, b, gB, engine);
    }

    /// <summary>LogAddExp2 backward: like LogAddExp but with base-2 softmax weights.</summary>
    internal static void LogAddExp2Backward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var a = inputs[0]; var b = inputs[1];
        var aSrc = a.AsSpan(); var bSrc = b.AsSpan();
        using var ySrcLease = output.Lease();
        var ySrc = ySrcLease.Span;
        using var dYLease = gradOutput.Lease();
        var dY = dYLease.Span;
        var gA = new Tensor<T>(a._shape);
        var gB = new Tensor<T>(b._shape);
        var dA = gA.AsWritableSpan(); var dB = gB.AsWritableSpan();
        var ln2 = ops.FromDouble(System.Math.Log(2.0));
        if (CreatesGraph)
        {
            if (DifferentiableOps.IsGradientRequired(a)) AccumulateScaled(grads, a, gradOutput, engine.TensorExp(Scale(engine, engine.TensorSubtract(a, output), System.Math.Log(2.0))), engine);
            if (DifferentiableOps.IsGradientRequired(b)) AccumulateScaled(grads, b, gradOutput, engine.TensorExp(Scale(engine, engine.TensorSubtract(b, output), System.Math.Log(2.0))), engine);
            return;
        }
        for (int i = 0; i < dA.Length; i++)
        {
            // y = log2(2^a + 2^b); d/da = 2^a / (2^a + 2^b) = 2^(a-y) — unitless because
            // log2 and 2^· cancel the ln(2).
            var wA = ops.Exp(ops.Multiply(ops.Subtract(aSrc[i], ySrc[i]), ln2));
            var wB = ops.Exp(ops.Multiply(ops.Subtract(bSrc[i], ySrc[i]), ln2));
            dA[i] = ops.Multiply(dY[i], wA);
            dB[i] = ops.Multiply(dY[i], wB);
        }
        if (DifferentiableOps.IsGradientRequired(a)) DifferentiableOps.AccumulateGrad(grads, a, gA, engine);
        if (DifferentiableOps.IsGradientRequired(b)) DifferentiableOps.AccumulateGrad(grads, b, gB, engine);
    }

    // =====================================================================
    // Special math backwards
    // =====================================================================

    /// <summary>Erf backward: d/dx = +2/√π · e^(-x²).</summary>
    internal static void ErfBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        ErfErfcBackwardCore(gradOutput, inputs[0], 1.1283791670955126, engine, grads);
    }

    /// <summary>Erfc backward: d/dx = -2/√π · e^(-x²).</summary>
    internal static void ErfcBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        ErfErfcBackwardCore(gradOutput, inputs[0], -1.1283791670955126, engine, grads);
    }

    private static void ErfErfcBackwardCore(
        Tensor<T> gradOutput, Tensor<T> x, double c,
        IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // Create-graph, and any GPU engine: compose device element-wise ops (a host loop would download x and dY,
        // which inside a compiled GPU step is a stream sync per call and blocks graph capture).
        if (CreatesGraph || engine.TryGet<DirectGpuTensorEngine>(out _))
        {
            AccumulateScaled(grads, x, gradOutput,
                Scale(engine, engine.TensorExp(engine.TensorNegate(Squared(engine, x))), c), engine);
            return;
        }

        var xContig = x.IsContiguous ? x : x.Contiguous();
        var dyContig = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
        var target = DifferentiableOps.TryGetDirectGradTarget(grads, x, engine, out bool overwrite, gradOutput);
        var gX = target ?? TensorPool<T>.Rent(x._shape);
        bool add = target is not null && !overwrite;

        var xMem = xContig.ReadOnlyDataUnmarked;
        var dyMem = dyContig.ReadOnlyDataUnmarked;
        var dxMem = gX.DataUnmarked;
        int len = dxMem.Length;
        int chunks = len >= 32768 ? Math.Min(Environment.ProcessorCount, Math.Max(1, len / 16384)) : 1;

        if (chunks == 1)
        {
            ErfErfcBackwardRange(xMem.Span, dyMem.Span, dxMem.Span, c, add);
        }
        else
        {
            CpuParallelSettings.ParallelForOrSerial(0, chunks, len, chunk =>
            {
                int start = (int)((long)len * chunk / chunks);
                int end = (int)((long)len * (chunk + 1) / chunks);
                int count = end - start;
                ErfErfcBackwardRange(
                    xMem.Span.Slice(start, count),
                    dyMem.Span.Slice(start, count),
                    dxMem.Span.Slice(start, count),
                    c, add);
            });
        }

        if (target is null)
            DifferentiableOps.AccumulateGrad(grads, x, gX, engine);
        else
            target.IncrementVersion();
    }

    private static void ErfErfcBackwardRange(ReadOnlySpan<T> xSrc, ReadOnlySpan<T> dY, Span<T> dX, double c, bool add)
    {
        if (typeof(T) == typeof(float))
        {
            ref float xRef = ref System.Runtime.CompilerServices.Unsafe.As<T, float>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(xSrc));
            ref float dyRef = ref System.Runtime.CompilerServices.Unsafe.As<T, float>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(dY));
            ref float dxRef = ref System.Runtime.CompilerServices.Unsafe.As<T, float>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(dX));
            float cf = (float)c;
            int len = dX.Length;
            int i = 0;
#if NET5_0_OR_GREATER
            if (System.Runtime.Intrinsics.X86.Avx2.IsSupported && System.Runtime.Intrinsics.X86.Fma.IsSupported && len >= 8)
            {
                var vC = System.Runtime.Intrinsics.Vector256.Create(cf);
                var vSignMask = System.Runtime.Intrinsics.Vector256.Create(-0.0f);
                int simdEnd = len - 7;
                if (add)
                {
                    for (; i < simdEnd; i += 8)
                    {
                        var vx = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref xRef, (nuint)i);
                        var vdy = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref dyRef, (nuint)i);
                        var vdx = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref dxRef, (nuint)i);
                        var negX2 = System.Runtime.Intrinsics.X86.Avx.Xor(System.Runtime.Intrinsics.X86.Avx.Multiply(vx, vx), vSignMask);
                        var vExp = Simd.SimdKernels.FastExp256(negX2);
                        var vContrib = System.Runtime.Intrinsics.X86.Avx.Multiply(vdy, System.Runtime.Intrinsics.X86.Avx.Multiply(vC, vExp));
                        System.Runtime.Intrinsics.Vector256.StoreUnsafe(System.Runtime.Intrinsics.X86.Avx.Add(vdx, vContrib), ref dxRef, (nuint)i);
                    }
                }
                else
                {
                    for (; i < simdEnd; i += 8)
                    {
                        var vx = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref xRef, (nuint)i);
                        var vdy = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref dyRef, (nuint)i);
                        var negX2 = System.Runtime.Intrinsics.X86.Avx.Xor(System.Runtime.Intrinsics.X86.Avx.Multiply(vx, vx), vSignMask);
                        var vExp = Simd.SimdKernels.FastExp256(negX2);
                        var vContrib = System.Runtime.Intrinsics.X86.Avx.Multiply(vdy, System.Runtime.Intrinsics.X86.Avx.Multiply(vC, vExp));
                        System.Runtime.Intrinsics.Vector256.StoreUnsafe(vContrib, ref dxRef, (nuint)i);
                    }
                }
            }
#endif
            for (; i < len; i++)
            {
                float value = System.Runtime.CompilerServices.Unsafe.Add(ref xRef, i);
                float exp = (float)Math.Exp(-(value * value));
                float contribution = System.Runtime.CompilerServices.Unsafe.Add(ref dyRef, i) * (cf * exp);
                System.Runtime.CompilerServices.Unsafe.Add(ref dxRef, i) = add ? System.Runtime.CompilerServices.Unsafe.Add(ref dxRef, i) + contribution : contribution;
            }
        }
        else if (typeof(T) == typeof(double))
        {
            ref double xRef = ref System.Runtime.CompilerServices.Unsafe.As<T, double>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(xSrc));
            ref double dyRef = ref System.Runtime.CompilerServices.Unsafe.As<T, double>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(dY));
            ref double dxRef = ref System.Runtime.CompilerServices.Unsafe.As<T, double>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(dX));
            for (int i = 0; i < dX.Length; i++)
            {
                double value = System.Runtime.CompilerServices.Unsafe.Add(ref xRef, i);
                double contribution = System.Runtime.CompilerServices.Unsafe.Add(ref dyRef, i) * (c * Math.Exp(-(value * value)));
                System.Runtime.CompilerServices.Unsafe.Add(ref dxRef, i) = add ? System.Runtime.CompilerServices.Unsafe.Add(ref dxRef, i) + contribution : contribution;
            }
        }
        else
        {
            ErfcGradientGeneric(xSrc, dY, dX, c, add);
        }
    }

    [ScalarKernel("The fallback for non-float and non-double element types preserves the numeric type's exponential and ordered gradient addition.")]
    private static void ErfcGradientGeneric(ReadOnlySpan<T> x, ReadOnlySpan<T> upstream,
        Span<T> gradient, double coefficient, bool add)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var c = ops.FromDouble(coefficient);
        for (int i = 0; i < gradient.Length; i++)
        {
            var exp = ops.Exp(ops.Negate(ops.Multiply(x[i], x[i])));
            var contribution = ops.Multiply(upstream[i], ops.Multiply(c, exp));
            gradient[i] = add ? ops.Add(gradient[i], contribution) : contribution;
        }
    }

    /// <summary>Erfinv backward: d/dy erfinv(y) = √π/2 · e^(erfinv(y)²).</summary>
    internal static void ErfinvBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var x = inputs[0];
        using var ySrcLease = output.Lease();
        var ySrc = ySrcLease.Span;
        using var dYLease = gradOutput.Lease();
        var dY = dYLease.Span;
        var gX = new Tensor<T>(x._shape);
        using var dXLease = gX.LeaseWritable();
        var dX = dXLease.Span;
        var c = ops.FromDouble(System.Math.Sqrt(System.Math.PI) / 2.0);
        if (CreatesGraph)
        {
            // √π/2 · exp(erfinv(x)²), through the recorded output.
            AccumulateScaled(grads, x, gradOutput,
                Scale(engine, engine.TensorExp(Squared(engine, output)), System.Math.Sqrt(System.Math.PI) / 2.0), engine);
            return;
        }
        for (int i = 0; i < dX.Length; i++)
        {
            // d/dy erfinv = (√π / 2) · exp(erfinv(y)²). y is input; output = erfinv(y).
            var expTerm = ops.Exp(ops.Multiply(ySrc[i], ySrc[i]));
            dX[i] = ops.Multiply(dY[i], ops.Multiply(c, expTerm));
        }
        DifferentiableOps.AccumulateGrad(grads, x, gX, engine);
    }

    /// <summary>Xlogy backward: d/dx = log(y) (if x≠0 else 0); d/dy = x/y.</summary>
    internal static void XlogyBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var x = inputs[0]; var y = inputs[1];
        if (CreatesGraph)
        {
            // (x ≠ 0)·log(y) and (x ≠ 0)·x/y, as torch's xlogy backward.
            var xZero = HostMask(x, v => v == 0);
            var zeros = ConstantLike(x, 0);
            if (DifferentiableOps.IsGradientRequired(x)) AccumulateScaled(grads, x, gradOutput, Select(engine, xZero, zeros, engine.TensorLog(y)), engine);
            if (DifferentiableOps.IsGradientRequired(y)) AccumulateScaled(grads, y, gradOutput, Select(engine, xZero, zeros, engine.TensorDivide(x, y)), engine);
            return;
        }
        var xSrc = x.AsSpan(); var ySrc = y.AsSpan();
        using var dYLease = gradOutput.Lease();
        var dY = dYLease.Span;
        var gX = new Tensor<T>(x._shape);
        var gY = new Tensor<T>(y._shape);
        var dX = gX.AsWritableSpan(); var dYg = gY.AsWritableSpan();
        var zero = ops.Zero;
        for (int i = 0; i < dX.Length; i++)
        {
            dX[i] = ops.Equals(xSrc[i], zero) ? zero : ops.Multiply(dY[i], ops.Log(ySrc[i]));
            dYg[i] = ops.Equals(xSrc[i], zero) ? zero : ops.Multiply(dY[i], ops.Divide(xSrc[i], ySrc[i]));
        }
        if (DifferentiableOps.IsGradientRequired(x)) DifferentiableOps.AccumulateGrad(grads, x, gX, engine);
        if (DifferentiableOps.IsGradientRequired(y)) DifferentiableOps.AccumulateGrad(grads, y, gY, engine);
    }

    /// <summary>Xlog1py backward: d/dx = log(1+y); d/dy = x/(1+y).</summary>
    internal static void Xlog1pyBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var x = inputs[0]; var y = inputs[1];
        if (CreatesGraph)
        {
            var xZero = HostMask(x, v => v == 0);
            var zeros = ConstantLike(x, 0);
            if (DifferentiableOps.IsGradientRequired(x)) AccumulateScaled(grads, x, gradOutput, Select(engine, xZero, zeros, engine.TensorLog1p(y)), engine);
            if (DifferentiableOps.IsGradientRequired(y)) AccumulateScaled(grads, y, gradOutput, Select(engine, xZero, zeros, engine.TensorDivide(x, Shift(engine, y, 1))), engine);
            return;
        }
        var xSrc = x.AsSpan(); var ySrc = y.AsSpan();
        using var dYLease = gradOutput.Lease();
        var dY = dYLease.Span;
        var gX = new Tensor<T>(x._shape);
        var gY = new Tensor<T>(y._shape);
        var dX = gX.AsWritableSpan(); var dYg = gY.AsWritableSpan();
        var zero = ops.Zero; var one = ops.One;
        for (int i = 0; i < dX.Length; i++)
        {
            var onePlusY = ops.Add(one, ySrc[i]);
            dX[i] = ops.Equals(xSrc[i], zero) ? zero : ops.Multiply(dY[i], ops.Log(onePlusY));
            dYg[i] = ops.Equals(xSrc[i], zero) ? zero : ops.Multiply(dY[i], ops.Divide(xSrc[i], onePlusY));
        }
        if (DifferentiableOps.IsGradientRequired(x)) DifferentiableOps.AccumulateGrad(grads, x, gX, engine);
        if (DifferentiableOps.IsGradientRequired(y)) DifferentiableOps.AccumulateGrad(grads, y, gY, engine);
    }

    /// <summary>Lgamma backward: d/dx lgamma(x) = digamma(x).</summary>
    internal static void LgammaBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (CreatesGraph)
        {
            AccumulateScaled(grads, inputs[0], gradOutput, engine.TensorDigamma(inputs[0]), engine);
            return;
        }

        var x = inputs[0];
        var xs = RoIAlignPlan.ToDoubles(x);
        // Keep the derivative and its upstream product in double until the final conversion to T.
        for (int i = 0; i < xs.Length; i++)
        {
            double xd = xs[i];
            // Reflection bounds recurrence work even for very large negative arguments.
            // Nonpositive integer poles and negative infinity have no digamma derivative.
            // Exact equality identifies integer poles; adjacent representable nonintegers are not poles.
            if (double.IsNegativeInfinity(xd) || (xd < 0 && xd == System.Math.Floor(xd)))
            {
                xs[i] = double.NaN;
                continue;
            }
            double shift = 0;
            if (xd < 0)
            {
                // Reduce to the nearest integer first, preserving relative distance to negative poles.
                shift = -System.Math.PI / System.Math.Tan(System.Math.PI * (xd - System.Math.Round(xd)));
                xd = 1.0 - xd;
            }
            while (xd < 10.0) { shift -= 1.0 / xd; xd += 1.0; }
            double inv = 1.0 / xd; double inv2 = inv * inv;
            double series = System.Math.Log(xd) - 0.5 * inv
                - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 * (1.0 / 240.0
                    - inv2 * (1.0 / 132.0 - inv2 * (691.0 / 32760.0 - inv2 / 12.0))))));
            xs[i] = shift + series;
        }
        var upstream = RoIAlignPlan.ToDoubles(gradOutput);
        for (int i = 0; i < xs.Length; i++) xs[i] *= upstream[i];
        DifferentiableOps.AccumulateGrad(grads, x, RoIAlignPlan.FromDoubles<T>(xs, x._shape), engine);
    }

    /// <summary>Digamma backward: d/dx digamma(x) = trigamma(x).</summary>
    internal static void DigammaBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (CreatesGraph)
        {
            // trigamma = polygamma(1, x), whose own backward is polygamma(2, x): every order stays recorded.
            AccumulateScaled(grads, inputs[0], gradOutput, engine.TensorPolygamma(1, inputs[0]), engine);
            return;
        }

        var x = inputs[0];
        var xs = RoIAlignPlan.ToDoubles(x);
        // Keep the derivative and its upstream product in double until the final conversion to T.
        for (int i = 0; i < xs.Length; i++)
        {
            double xd = xs[i];
            if (double.IsNegativeInfinity(xd))
            {
                xs[i] = double.NaN;
                continue;
            }
            // Exact equality identifies integer poles; adjacent representable nonintegers are not poles.
            if (xd <= 0 && xd == System.Math.Floor(xd))
            {
                xs[i] = double.PositiveInfinity;
                continue;
            }
            // psi'(x) = pi^2 / sin^2(pi*x) - psi'(1-x), with bounded positive recurrence.
            double reflection = 0;
            bool reflected = xd < 0;
            if (reflected)
            {
                double sin = System.Math.Sin(System.Math.PI * (xd - System.Math.Round(xd)));
                reflection = System.Math.PI * System.Math.PI / (sin * sin);
                xd = 1.0 - xd;
            }
            double shift = 0;
            while (xd < 6.0) { shift += 1.0 / (xd * xd); xd += 1.0; }
            double inv = 1.0 / xd; double inv2 = inv * inv;
            double series = inv + 0.5 * inv2
                + inv2 * inv * (1.0 / 6.0
                  - inv2 * (1.0 / 30.0
                    - inv2 * (1.0 / 42.0)));
            xs[i] = reflected ? reflection - (shift + series) : shift + series;
        }
        var upstream = RoIAlignPlan.ToDoubles(gradOutput);
        for (int i = 0; i < xs.Length; i++) xs[i] *= upstream[i];
        DifferentiableOps.AccumulateGrad(grads, x, RoIAlignPlan.FromDoubles<T>(xs, x._shape), engine);
    }

    /// <summary>I0 backward: d/dx I₀(x) = I₁(x).</summary>
    internal static void I0Backward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // d/dx I₀(x) = I₁(x), through the engine so every element type (Half included) and the double-precision
        // I₁ evaluation apply; a host series of 25 terms lost precision past |x| ≈ 25.
        AccumulateScaled(grads, inputs[0], gradOutput, engine.TensorI1(inputs[0]), engine);
    }

    /// <summary>I1 backward: d/dx I₁(x) = I₀(x) − I₁(x)/x.</summary>
    internal static void I1Backward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // I₀(x) − I₁(x)/x, with the limit ½ at x = 0, through the engine (see I0Backward).
        var x0 = inputs[0];
        var atZero = HostMask(x0, v => v == 0);
        var d = engine.TensorSubtract(engine.TensorI0(x0), engine.TensorDivide(output, SafeArgument(engine, x0, atZero, 1)));
        AccumulateScaled(grads, x0, gradOutput, Select(engine, atZero, ConstantLike(x0, 0.5), d), engine);
    }

    /// <summary>
    /// Trace backward: dL/dX = I · dL/dscalar — fill a zero matrix of the
    /// input shape with dL/dscalar on the main diagonal.
    /// </summary>
    internal static void TraceBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var input = inputs[0];
        var ops = MathHelper.GetNumericOperations<T>();
        var grad = new Tensor<T>(input._shape);
        using var dstLease = grad.LeaseWritable();
        var dst = dstLease.Span;
        // gradOutput is a scalar tensor.
        using var gradOutputKeep1 = new KeepAliveScope(gradOutput);
        T scalar = gradOutput.AsSpanUnmarked()[0];
        int rows = input._shape[0];
        int cols = input._shape[1];
        int n = System.Math.Min(rows, cols);
        for (int i = 0; i < n; i++) dst[i * cols + i] = scalar;
        DifferentiableOps.AccumulateGrad(grads, input, grad, engine);
    }

    /// <summary>
    /// Kron backward. y = kron(A, B) where y[ip+k, jq+l] = A[i,j] · B[k,l].
    /// So dL/dA[i,j] = Σ_{k,l} dL/dy[ip+k, jq+l] · B[k,l]
    ///    dL/dB[k,l] = Σ_{i,j} dL/dy[ip+k, jq+l] · A[i,j]
    /// </summary>
    internal static void KronBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // General-rank Kronecker backward.  Forward:
        //   y[i0*b0+j0, ..., iN*bN+jN] = a[i0,..,iN] * b[j0,..,jN]
        //
        //   dA[i0,..,iN] = Σ_{j0,..,jN} dY[i0*b0+j0, ..., iN*bN+jN] * B[j0,..,jN]
        //   dB[j0,..,jN] = Σ_{i0,..,iN} dY[i0*b0+j0, ..., iN*bN+jN] * A[i0,..,iN]
        if (TryMultilinearBackward("KronBackward", KronBackward, gradOutput, inputs, output, savedState, engine, grads,
                (e, xs) => e.TensorKron(xs[0], xs[1])))
            return;
        var a = inputs[0];
        var b = inputs[1];
        var ops = MathHelper.GetNumericOperations<T>();

        int rankA = a.Rank;
        int rankB = b.Rank;
        int rank = System.Math.Max(rankA, rankB);

        // Right-align shapes by padding leading 1s (match the forward's
        // shape-promotion convention).
        var aShape = new int[rank];
        var bShape = new int[rank];
        for (int k = 0; k < rank; k++)
        {
            aShape[k] = (k >= rank - rankA) ? a._shape[k - (rank - rankA)] : 1;
            bShape[k] = (k >= rank - rankB) ? b._shape[k - (rank - rankB)] : 1;
        }

        // Output shape per axis: outShape[k] = aShape[k] * bShape[k].
        var outShape = new int[rank];
        int outTotal = 1;
        int aTotal = 1, bTotal = 1;
        for (int k = 0; k < rank; k++)
        {
            outShape[k] = aShape[k] * bShape[k];
            outTotal *= outShape[k];
            aTotal *= aShape[k];
            bTotal *= bShape[k];
        }

        // Row-major strides for a, b, output.
        var aStrides = new int[rank];
        var bStrides = new int[rank];
        var outStrides = new int[rank];
        aStrides[rank - 1] = 1; bStrides[rank - 1] = 1; outStrides[rank - 1] = 1;
        for (int k = rank - 2; k >= 0; k--)
        {
            aStrides[k] = aStrides[k + 1] * aShape[k + 1];
            bStrides[k] = bStrides[k + 1] * bShape[k + 1];
            outStrides[k] = outStrides[k + 1] * outShape[k + 1];
        }

        using var aSrcLease = a.Lease();
        var aSrc = aSrcLease.Span;
        using var bSrcLease = b.Lease();
        var bSrc = bSrcLease.Span;
        using var dySrcLease = gradOutput.Lease();
        var dySrc = dySrcLease.Span;

        var dA = new Tensor<T>(a._shape);
        using var dAdLease = dA.LeaseWritable();
        var dAd = dAdLease.Span;
        var dB = new Tensor<T>(b._shape);
        using var dBdLease = dB.LeaseWritable();
        var dBd = dBdLease.Span;

        // Accumulate by walking every output position once — O(outTotal).
        var idx = new int[rank];
        for (int o = 0; o < outTotal; o++)
        {
            int rem = o;
            int aFlat = 0, bFlat = 0;
            for (int k = 0; k < rank; k++)
            {
                idx[k] = rem / outStrides[k];
                rem -= idx[k] * outStrides[k];
                int iAx = idx[k] / bShape[k];
                int jAx = idx[k] % bShape[k];
                aFlat += iAx * aStrides[k];
                bFlat += jAx * bStrides[k];
            }
            var dy = dySrc[o];
            dAd[aFlat] = ops.Add(dAd[aFlat], ops.Multiply(dy, bSrc[bFlat]));
            dBd[bFlat] = ops.Add(dBd[bFlat], ops.Multiply(dy, aSrc[aFlat]));
        }

        if (DifferentiableOps.IsGradientRequired(a)) DifferentiableOps.AccumulateGrad(grads, a, dA, engine);
        if (DifferentiableOps.IsGradientRequired(b)) DifferentiableOps.AccumulateGrad(grads, b, dB, engine);
    }

    /// <summary>
    /// IndexAdd backward.  Forward is <c>result = input; result[idx] += source</c>
    /// along <paramref name="savedState"/>[0] (axis).
    ///   dL/d(input)  = gradOutput (identity — input is added verbatim)
    ///   dL/d(source) = gather(gradOutput, axis, indices) — each source row
    ///                  contributes to exactly one output row at indices[i],
    ///                  so its gradient is gradOutput at that row.
    /// savedState[0] = axis, savedState[1] = indices tensor.
    /// </summary>
    internal static void IndexAddBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (inputs.Length >= 2)
        {
            int addAxis = (int)savedState[0];
            var addIndices = (Tensor<int>)savedState[1];
            if (CreatesGraph && IndexAddBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, addAxis, addIndices))
                return;
        }
        // dL/d(input) = dL/d(output) — `input` is the zeroth input.
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gradOutput, engine);

        // dL/d(source) is only propagated when the forward recorded both
        // inputs (RecordBinary path). When only the input was recorded
        // (legacy RecordUnary call), inputs.Length == 1 and we skip this.
        if (inputs.Length < 2) return;
        int axis = (int)savedState[0];
        var indices = (Tensor<int>)savedState[1];
        var source = inputs[1];
        // Gather at the same indices rebuilds source's gradient: each source
        // row i contributes to output row indices[i]. Inlined rather than
        // using TensorIndexSelect because that op is currently 2-D-only.
        int rank = gradOutput.Rank;
        if (axis < 0) axis += rank;
        var ops = MathHelper.GetNumericOperations<T>();
        var srcGrad = new Tensor<T>(source._shape);
        using var sdLease = srcGrad.LeaseWritable();
        var sd = sdLease.Span;
        using var goLease = gradOutput.Lease();
        var go = goLease.Span;
        int outerSize = 1; for (int k = 0; k < axis; k++) outerSize *= gradOutput._shape[k];
        int innerSize = 1; for (int k = axis + 1; k < rank; k++) innerSize *= gradOutput._shape[k];
        int goAxis = gradOutput._shape[axis];
        using var idxSpanLease = indices.Lease();
        var idxSpan = idxSpanLease.Span;
        for (int outer = 0; outer < outerSize; outer++)
            for (int i = 0; i < idxSpan.Length; i++)
            {
                int target = idxSpan[i];
                if (target < 0 || target >= goAxis) continue;
                for (int inner = 0; inner < innerSize; inner++)
                {
                    int goPos = outer * goAxis * innerSize + target * innerSize + inner;
                    int sdPos = outer * idxSpan.Length * innerSize + i * innerSize + inner;
                    sd[sdPos] = go[goPos];
                }
            }
        if (DifferentiableOps.IsGradientRequired(source)) DifferentiableOps.AccumulateGrad(grads, source, srcGrad, engine);
    }

    // The create-graph path of IndexAddBackward, kept out of it so its first-order path allocates no closure.
    private static bool IndexAddBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int addAxis,
            Tensor<int> addIndices)
        => TryJointlyLinearBackward("IndexAddBackward", IndexAddBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, xs) => e.TensorIndexAdd(xs[0], addAxis, addIndices, xs[1]));

    /// <summary>
    /// IndexCopy backward.  Forward is <c>result = input; result[idx] = source</c>.
    ///   dL/d(input)  = gradOutput with zeroed rows at the copied indices
    ///                  (those positions no longer depend on input).
    ///   dL/d(source) = gradOutput gathered along axis at the indices
    ///                  (each source row flowed verbatim into one output row).
    /// savedState[0] = axis, savedState[1] = indices.
    /// </summary>
    internal static void IndexCopyBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int axis = (int)savedState[0];
        var indices = (Tensor<int>)savedState[1];
        if (inputs.Length >= 2
                ? (CreatesGraph && IndexCopyBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, axis, indices))
                : TrySelfAdjointBackward("IndexCopyBackward", IndexCopyBackward, gradOutput, inputs, output, savedState, engine, grads))
            return;
        var input = inputs[0];
        var ops = MathHelper.GetNumericOperations<T>();
        if (engine.TryGet<DirectGpuTensorEngine>(out var gpu)
            && gpu.TryIndexWriteInputGradOnDevice(gradOutput, axis, indices) is { } deviceInputGrad)
        {
            if (inputs.Length < 2)
            {
                if (DifferentiableOps.IsGradientRequired(input)) DifferentiableOps.AccumulateGrad(grads, input, deviceInputGrad, engine);
                return;
            }
            // Source gradient on the device too, or fall through so the host computes both consistently.
            if (gpu.TryIndexCopySourceGradOnDevice(gradOutput, axis, indices,
                    OverwrittenIndexPositions(indices.ReadFlattened().Span)) is { } deviceSourceGrad)
            {
                if (DifferentiableOps.IsGradientRequired(input)) DifferentiableOps.AccumulateGrad(grads, input, deviceInputGrad, engine);
                if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], deviceSourceGrad, engine);
                return;
            }
        }

        // dL/d(input): clone gradOutput, zero the overwritten positions.
            // FRESH allocation, NOT gradOutput.Clone(). Clone() shares gradOutput's TensorStorage
            // copy-on-write; the write below privatises it, but the privatised buffer is pool-backed and
            // gets recycled once the backward scope ends — while the grads dictionary still holds a
            // REFERENCE to it. The gradient was measured correct at every step (correct entering
            // AccumulateGrad, correctly stored on the existing==null branch) and then read back as all
            // zeros, because the buffer had been reclaimed underneath it. Building a fresh tensor and
            // copying is what the sibling source-gradient path in MaskedScatterBackward already did, which
            // is exactly why that one always survived while this one did not.
        var grad = new Tensor<T>(gradOutput._shape);
        {
            using var srcSpan0Lease = gradOutput.Lease();
            var srcSpan0 = srcSpan0Lease.Span;
            using var dstSpan0Lease = grad.LeaseWritable();
            var dstSpan0 = dstSpan0Lease.Span;
            for (int i = 0; i < srcSpan0.Length; i++) dstSpan0[i] = srcSpan0[i];
        }
        using var dstLease = grad.LeaseWritable();
        var dst = dstLease.Span;
        int rank = input.Rank;
        if (axis < 0) axis += rank;
        int axisSize = input._shape[axis];
        int outerSize = 1; for (int k = 0; k < axis; k++) outerSize *= input._shape[k];
        int innerSize = 1; for (int k = axis + 1; k < rank; k++) innerSize *= input._shape[k];
        var zero = ops.Zero;
        using var idxLease = indices.Lease();
        var idx = idxLease.Span;
        for (int outer = 0; outer < outerSize; outer++)
            for (int i = 0; i < idx.Length; i++)
            {
                int target = idx[i];
                if (target < 0 || target >= axisSize) continue;
                for (int inner = 0; inner < innerSize; inner++)
                    dst[outer * axisSize * innerSize + target * innerSize + inner] = zero;
            }
        if (DifferentiableOps.IsGradientRequired(input)) DifferentiableOps.AccumulateGrad(grads, input, grad, engine);

        // dL/d(source): present only when the forward recorded RecordBinary.
        if (inputs.Length < 2) return;
        var source = inputs[1];
        var srcGrad = new Tensor<T>(source._shape);
        using var sdLease = srcGrad.LeaseWritable();
        var sd = sdLease.Span;
        using var goLease = gradOutput.Lease();
        var go = goLease.Span;
        var overwritten = new HashSet<int>(OverwrittenIndexPositions(idx.ToArray()));
        for (int outer = 0; outer < outerSize; outer++)
            for (int i = 0; i < idx.Length; i++)
            {
                int target = idx[i];
                if (target < 0 || target >= axisSize) continue;
                if (overwritten.Contains(i)) continue;   // a later duplicate overwrote this entry

                for (int inner = 0; inner < innerSize; inner++)
                {
                    int goPos = outer * axisSize * innerSize + target * innerSize + inner;
                    int sdPos = outer * idx.Length * innerSize + i * innerSize + inner;
                    sd[sdPos] = go[goPos];
                }
            }
        if (DifferentiableOps.IsGradientRequired(source)) DifferentiableOps.AccumulateGrad(grads, source, srcGrad, engine);
    }

    // The create-graph path of IndexCopyBackward, kept out of it so its first-order path allocates no closure.
    private static bool IndexCopyBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int axis,
            Tensor<int> indices)
        => TryJointlyLinearBackward("IndexCopyBackward", IndexCopyBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, xs) => e.TensorIndexCopy(xs[0], axis, indices, xs[1]));

    /// <summary>
    /// IndexFill backward: zero the gradient at filled positions; rest passes
    /// through (gradient w.r.t. the scalar fill-value is not tracked in v1).
    /// </summary>
    internal static void IndexFillBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // Same shape/iteration as IndexCopy — just zero the filled positions.
        int axis = (int)savedState[0];
        var indices = (Tensor<int>)savedState[1];
        var input = inputs[0];
        var ops = MathHelper.GetNumericOperations<T>();
        // Under create-graph: zeroing the filled positions is a mask of the upstream gradient, its own adjoint.
        if (TrySelfAdjointBackward("IndexFillBackward", IndexFillBackward, gradOutput, inputs, output, savedState, engine, grads))
            return;
        if (engine.TryGet<DirectGpuTensorEngine>(out var gpu)
            && gpu.TryIndexWriteInputGradOnDevice(gradOutput, axis, indices) is { } deviceGrad)
        {
            DifferentiableOps.AccumulateGrad(grads, input, deviceGrad, engine);
            return;
        }
            // FRESH allocation, NOT gradOutput.Clone(). Clone() shares gradOutput's TensorStorage
            // copy-on-write; the write below privatises it, but the privatised buffer is pool-backed and
            // gets recycled once the backward scope ends — while the grads dictionary still holds a
            // REFERENCE to it. The gradient was measured correct at every step (correct entering
            // AccumulateGrad, correctly stored on the existing==null branch) and then read back as all
            // zeros, because the buffer had been reclaimed underneath it. Building a fresh tensor and
            // copying is what the sibling source-gradient path in MaskedScatterBackward already did, which
            // is exactly why that one always survived while this one did not.
        var grad = new Tensor<T>(gradOutput._shape);
        {
            using var srcSpan0Lease = gradOutput.Lease();
            var srcSpan0 = srcSpan0Lease.Span;
            using var dstSpan0Lease = grad.LeaseWritable();
            var dstSpan0 = dstSpan0Lease.Span;
            for (int i = 0; i < srcSpan0.Length; i++) dstSpan0[i] = srcSpan0[i];
        }
        using var dstLease = grad.LeaseWritable();
        var dst = dstLease.Span;
        int rank = input.Rank;
        if (axis < 0) axis += rank;
        int axisSize = input._shape[axis];
        int outerSize = 1; for (int k = 0; k < axis; k++) outerSize *= input._shape[k];
        int innerSize = 1; for (int k = axis + 1; k < rank; k++) innerSize *= input._shape[k];
        var zero = ops.Zero;
        using var idxLease = indices.Lease();
        var idx = idxLease.Span;
        for (int outer = 0; outer < outerSize; outer++)
            for (int i = 0; i < idx.Length; i++)
            {
                int target = idx[i];
                for (int inner = 0; inner < innerSize; inner++)
                    dst[outer * axisSize * innerSize + target * innerSize + inner] = zero;
            }
        DifferentiableOps.AccumulateGrad(grads, input, grad, engine);
    }

    /// <summary>
    /// TakeAlongDim backward: scatter incoming gradient back along `dim` at
    /// the gathered positions. Duplicate indices accumulate.
    /// </summary>
    internal static void TakeAlongDimBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var indices = (Tensor<int>)savedState[0];
        int dim = (int)savedState[1];
        if (CreatesGraph && TakeAlongDimBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, indices, dim))
            return;
        var input = inputs[0];
        var ops = MathHelper.GetNumericOperations<T>();
        var grad = new Tensor<T>(input._shape);
        using var dstLease = grad.LeaseWritable();
        var dst = dstLease.Span;
        if (!typeof(T).IsValueType) dst.Fill(ops.Zero);
        using var srcLease = gradOutput.Lease();
        var src = srcLease.Span;
        using var idxLease = indices.Lease();
        var idx = idxLease.Span;

        int rank = input.Rank;
        if (dim < 0) dim += rank;
        int srcAxis = input._shape[dim];
        int idxAxis = indices._shape[dim];
        int outerSize = 1; for (int k = 0; k < dim; k++) outerSize *= input._shape[k];
        int innerSize = 1; for (int k = dim + 1; k < rank; k++) innerSize *= input._shape[k];

        for (int outer = 0; outer < outerSize; outer++)
            for (int i = 0; i < idxAxis; i++)
                for (int inner = 0; inner < innerSize; inner++)
                {
                    int idxPos = outer * idxAxis * innerSize + i * innerSize + inner;
                    int target = idx[idxPos];
                    int dstPos = outer * srcAxis * innerSize + target * innerSize + inner;
                    dst[dstPos] = ScalarOps.Add(ops, dst[dstPos], src[idxPos]);
                }

        DifferentiableOps.AccumulateGrad(grads, input, grad, engine);
    }

    // The create-graph path of TakeAlongDimBackward, kept out of it so its first-order path allocates no closure.
    private static bool TakeAlongDimBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<int> indices,
            int dim)
        => TryLinearBackward("TakeAlongDimBackward", TakeAlongDimBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => e.TensorTakeAlongDim(w, indices, dim));

    /// <summary>
    /// MaskedScatter backward.  Forward is
    ///   <c>result[i] = mask[i] ? source[prefixSum[i]] : input[i]</c>.
    ///   dL/d(input)  = gradOutput with zeros at masked positions.
    ///   dL/d(source) = flat gather of gradOutput at the masked positions
    ///                  (in row-major order); size = popcount(mask).
    /// savedState[0] = mask (Tensor&lt;Bit&gt;).
    /// </summary>
    internal static void MaskedScatterBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var mask = (Tensor<Bit>)savedState[0];
        if (inputs.Length >= 2
                ? (CreatesGraph && MaskedScatterBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, mask))
                : TrySelfAdjointBackward("MaskedScatterBackward", MaskedScatterBackward, gradOutput, inputs, output, savedState, engine, grads))
            return;
        if (inputs.Length >= 2 && engine.TryGet<DirectGpuTensorEngine>(out var gpu)
            && gpu.TryMaskedScatterBackwardOnDevice(gradOutput, mask, inputs[1]._shape) is { } device)
        {
            if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], device.InputGrad, engine);
            if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], device.SourceGrad, engine);
            return;
        }
        var ops = MathHelper.GetNumericOperations<T>();

        // dL/d(input): copy gradOutput into a fresh tensor, then zero masked positions.
            // FRESH allocation, NOT gradOutput.Clone(). Clone() shares gradOutput's TensorStorage
            // copy-on-write; the write below privatises it, but the privatised buffer is pool-backed and
            // gets recycled once the backward scope ends — while the grads dictionary still holds a
            // REFERENCE to it. The gradient was measured correct at every step (correct entering
            // AccumulateGrad, correctly stored on the existing==null branch) and then read back as all
            // zeros, because the buffer had been reclaimed underneath it. Building a fresh tensor and
            // copying is what the sibling source-gradient path in MaskedScatterBackward already did, which
            // is exactly why that one always survived while this one did not.
            var inputGrad = new Tensor<T>(gradOutput._shape);
        {
            using var srcSpanLease = gradOutput.Lease();
            var srcSpan = srcSpanLease.Span;
            using var dstSpanLease = inputGrad.LeaseWritable();
            var dstSpan = dstSpanLease.Span;
            for (int i = 0; i < srcSpan.Length; i++) dstSpan[i] = srcSpan[i];
        }
        using var inputDstLease = inputGrad.LeaseWritable();
        var inputDst = inputDstLease.Span;
        using var maskSpanLease = mask.Lease();
        var maskSpan = maskSpanLease.Span;
        using var goLease = gradOutput.Lease();
        var go = goLease.Span;
        var zero = ops.Zero;
        int maskedCount = 0;
        for (int i = 0; i < inputDst.Length; i++)
        {
            if ((bool)maskSpan[i]) { inputDst[i] = zero; maskedCount++; }
        }
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], inputGrad, engine);

        // dL/d(source): flat gather at masked positions. Only propagate when
        // the forward recorded the source as a second input.
        if (inputs.Length < 2) return;
        var source = inputs[1];
        // Source is 1-D with length = number of mask-trues; entries are
        // consumed in row-major order as the mask is scanned.
        var srcGrad = new Tensor<T>(source._shape);
        using var sdLease = srcGrad.LeaseWritable();
        var sd = sdLease.Span;
        int cursor = 0;
        for (int i = 0; i < maskSpan.Length && cursor < sd.Length; i++)
        {
            if ((bool)maskSpan[i]) sd[cursor++] = go[i];
        }
        if (DifferentiableOps.IsGradientRequired(source)) DifferentiableOps.AccumulateGrad(grads, source, srcGrad, engine);
    }

    // The create-graph path of MaskedScatterBackward, kept out of it so its first-order path allocates no closure.
    private static bool MaskedScatterBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<Bit> mask)
        => TryJointlyLinearBackward("MaskedScatterBackward", MaskedScatterBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, xs) => e.TensorMaskedScatter(xs[0], mask, xs[1]));

    /// <summary>
    /// Take backward: scatter the incoming gradient (same shape as indices)
    /// back to the flattened input shape at each indexed position. Duplicate
    /// indices accumulate.
    /// </summary>
    internal static void TakeBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var indices = (Tensor<int>)savedState[0];
        var inputShape = (int[])savedState[1];

        if (CreatesGraph && TakeBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, indices))
            return;

        var grad = new Tensor<T>(inputShape);
        var numOps = MathHelper.GetNumericOperations<T>();
        using var dstLease = grad.LeaseWritable();
        var dst = dstLease.Span;
        using var srcLease = gradOutput.Lease();
        var src = srcLease.Span;
        using var idxLease = indices.Lease();
        var idx = idxLease.Span;
        // dst starts at zero (tensor default); accumulate into indexed slots.
        var zero = numOps.Zero;
        for (int i = 0; i < dst.Length; i++) dst[i] = zero;
        for (int i = 0; i < idx.Length; i++)
        {
            int pos = idx[i];
            dst[pos] = numOps.Add(dst[pos], src[i]);
        }
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of TakeBackward, kept out of it so its first-order path allocates no closure.
    private static bool TakeBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<int> indices)
        => TryLinearBackward("TakeBackward", TakeBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => e.TensorTake(w, indices));

    /// <summary>
    /// MaskedSelect backward: scatter the incoming 1-D gradient back to the
    /// original tensor shape at mask-true positions; zero elsewhere.
    /// </summary>
    internal static void MaskedSelectBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var mask = (Tensor<Bit>)savedState[0];
        var inputShape = (int[])savedState[1];

        if (CreatesGraph && MaskedSelectBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, mask))
            return;

        var grad = new Tensor<T>(inputShape);
        var numOps = MathHelper.GetNumericOperations<T>();
        using var destLease = grad.LeaseWritable();
        var dest = destLease.Span;
        using var srcLease = gradOutput.Lease();
        var src = srcLease.Span;
        using var maskSpanLease = mask.Lease();
        var maskSpan = maskSpanLease.Span;
        var zero = numOps.Zero;

        int r = 0;
        for (int i = 0; i < maskSpan.Length; i++)
        {
            dest[i] = (bool)maskSpan[i] ? src[r++] : zero;
        }

        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    // The create-graph path of MaskedSelectBackward, kept out of it so its first-order path allocates no closure.
    private static bool MaskedSelectBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<Bit> mask)
        => TryLinearBackward("MaskedSelectBackward", MaskedSelectBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => e.TensorMaskedSelect(w, mask));

    /// <summary>
    /// Backward for the general einsum path. For an n-operand forward
    ///     out = einsum("X_1,X_2,...,X_n -> Y", A_1, A_2, ..., A_n)
    /// the gradient w.r.t. the i-th input is
    ///     dL/dA_i = einsum("X_1,...,Y,...,X_n -> X_i",
    ///                      A_1, ..., A_{i-1}, gradOutput, A_{i+1}, ..., A_n)
    /// — the i-th operand slot swaps in `gradOutput` carrying Y's labels, and
    /// the output labels become X_i's labels.
    /// </summary>
    /// <remarks>
    /// v1 limitations (caller guarantees these at record-time):
    ///   - 2+ operands.
    ///   - No repeated labels within a single operand (no diagonals).
    /// Caller skips the tape-record when these are violated so backward is
    /// never invoked for unsupported cases.
    /// </remarks>
    internal static void EinsumBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var equationStr = (string)savedState[0];
        if (CreatesGraph && EinsumBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, equationStr))
            return;
        var eq = Engines.Einsum.EinsumEquation.Parse(equationStr);

        string outLabels = eq.Output.ToString();
        var operandStrs = new string[eq.Operands.Count];
        for (int i = 0; i < operandStrs.Length; i++) operandStrs[i] = eq.Operands[i].ToString();

        var bwdInputs = new Tensor<T>[inputs.Length];
        for (int i = 0; i < inputs.Length; i++)
        {
            // Build the derived equation with operand i replaced by output labels.
            var parts = new string[inputs.Length];
            for (int j = 0; j < inputs.Length; j++)
                parts[j] = (j == i) ? outLabels : operandStrs[j];
            string bwdEq = string.Join(",", parts) + "->" + operandStrs[i];

            for (int j = 0; j < inputs.Length; j++)
                bwdInputs[j] = (j == i) ? gradOutput : inputs[j];

            var gradI = engine.TensorEinsum(bwdEq, bwdInputs);
            DifferentiableOps.AccumulateGrad(grads, inputs[i], gradI, engine);
        }
    }

    // The create-graph path of EinsumBackward, kept out of it so its first-order path allocates no closure.
    private static bool EinsumBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            string equationStr)
        => TryMultilinearBackward("EinsumBackward", EinsumBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, xs) => e.TensorEinsum(equationStr, xs));

    /// <summary>
    /// Triu backward: re-apply the same upper-triangular mask to gradOutput.
    /// savedState[0] = diagonal (int).
    /// </summary>
    internal static void TriuBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int diagonal = (int)savedState[0];
        var grad = engine.TensorTriu(gradOutput, diagonal);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>
    /// Tril backward: re-apply the same lower-triangular mask to gradOutput.
    /// savedState[0] = diagonal (int).
    /// </summary>
    internal static void TrilBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int diagonal = (int)savedState[0];
        var grad = engine.TensorTril(gradOutput, diagonal);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>
    /// NanToNum backward: grad passes through where input was finite, zero
    /// elsewhere (NaN, ±Inf).  Matches PyTorch's torch.nan_to_num gradient:
    /// since the output is a constant whenever the input is non-finite,
    /// the derivative at those positions is zero.
    /// </summary>
    internal static void NanToNumBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var input = inputs[0];
        if (CreatesGraph)
        {
            // A constant mask of the finite elements (the replaced ones are constants of the output).
            var finite = HostMask(input, v => !(double.IsNaN(v) || double.IsInfinity(v)));
            DifferentiableOps.AccumulateGrad(grads, input,
                CreatesGraph ? NanToNumBackwardCreateGraph(gradOutput, engine, finite) : engine.TensorMultiply(gradOutput, finite), engine);
            return;
        }
        var ops = MathHelper.GetNumericOperations<T>();
        var grad = new Tensor<T>(input._shape);
        var xs = RoIAlignPlan.ToDoubles(input);
        using var goLease = gradOutput.Lease();
        var go = goLease.Span;
        using var dstLease = grad.LeaseWritable();
        var dst = dstLease.Span;
        var zero = ops.Zero;
        for (int i = 0; i < xs.Length; i++)
        {
            // net471 lacks double.IsFinite — check NaN/Infinity explicitly.
            bool isFinite = !(double.IsNaN(xs[i]) || double.IsInfinity(xs[i]));
            dst[i] = isFinite ? go[i] : zero;
        }
        DifferentiableOps.AccumulateGrad(grads, input, grad, engine);
    }

    // The create-graph path of NanToNumBackward, kept out of it so its first-order path allocates no closure.
    private static Tensor<T> NanToNumBackwardCreateGraph(
            Tensor<T> gradOutput,
            IEngine engine,
            Tensor<T> finite)
        => DiagonalLinearGrad("NanToNumBackward", gradOutput, engine, (e, w) => e.TensorMultiply(w, finite));

    /// <summary>
    /// DiagEmbed backward: extract the diagonal from gradOutput at the given
    /// offset to recover the gradient with the input's original shape.
    /// savedState[0] = offset (int).
    /// </summary>
    internal static void DiagEmbedBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int offset = (int)savedState[0];
        if (CreatesGraph && DiagEmbedBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, offset))
            return;
        var input = inputs[0];
        var ops = MathHelper.GetNumericOperations<T>();
        int rank = input.Rank;
        int diagLen = input._shape[rank - 1];
        int matSize = diagLen + System.Math.Abs(offset);

        var grad = new Tensor<T>(input._shape);
        using var goLease = gradOutput.Lease();
        var go = goLease.Span;
        using var dstLease = grad.LeaseWritable();
        var dst = dstLease.Span;

        int batchSize = 1;
        for (int k = 0; k < rank - 1; k++) batchSize *= input._shape[k];

        for (int b = 0; b < batchSize; b++)
            for (int i = 0; i < diagLen; i++)
            {
                int row = offset >= 0 ? i : i - offset;
                int col = offset >= 0 ? i + offset : i;
                int srcPos = b * matSize * matSize + row * matSize + col;
                int dstPos = b * diagLen + i;
                dst[dstPos] = go[srcPos];
            }
        DifferentiableOps.AccumulateGrad(grads, input, grad, engine);
    }

    // The create-graph path of DiagEmbedBackward, kept out of it so its first-order path allocates no closure.
    private static bool DiagEmbedBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int offset)
        => TryLinearBackward("DiagEmbedBackward", DiagEmbedBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => e.TensorDiagEmbed(w, offset));

    /// <summary>
    /// Inner product backward. For inputs with shapes
    /// <c>a = [*A, K]</c> and <c>b = [*B, K]</c> the forward is
    /// <c>y[*A, *B] = Σ_k a[*A, k] · b[*B, k]</c>, so:
    ///   dL/da[*A, k] = Σ_{*B} gradOutput[*A, *B] · b[*B, k]
    ///   dL/db[*B, k] = Σ_{*A} gradOutput[*A, *B] · a[*A, k]
    /// Both are plain einsum contractions — we reuse TensorEinsum which has
    /// its own path optimizer + autograd plumbing.
    /// </summary>
    internal static void InnerBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var a = inputs[0];
        var b = inputs[1];

        // Common scalar-output vector case: gradOutput is a scalar s.
        if (a.Rank == 1 && b.Rank == 1)
        {
            using var gradOutputKeep2 = new KeepAliveScope(gradOutput);
            T s = gradOutput.AsSpanUnmarked()[0];
            if (DifferentiableOps.IsGradientRequired(a))
                DifferentiableOps.AccumulateGrad(grads, a, engine.TensorMultiplyScalar(b, s), engine);
            if (DifferentiableOps.IsGradientRequired(b))
                DifferentiableOps.AccumulateGrad(grads, b, engine.TensorMultiplyScalar(a, s), engine);
            return;
        }

        // General case via einsum. Layout:
        //   a labels: A_{0..rA-2} + "k"       (rA labels, last is contraction)
        //   b labels: B_{0..rB-2} + "k"       (rB labels, last is contraction)
        //   out labels: A_{0..rA-2} + B_{0..rB-2}
        // So the three equations are:
        //   forward:       A..k, B..k  ->  A..B..
        //   grad-a:        A..B.., B..k  ->  A..k
        //   grad-b:        A..B.., A..k  ->  B..k
        // Labels are drawn from disjoint ranges so they never clash.
        int rA = a.Rank, rB = b.Rank;
        string aFree = GetLabels(rA - 1, 'a');   // a..f
        string bFree = GetLabels(rB - 1, 'g');   // g..l
        const string k = "z";
        string aAll = aFree + k;
        string bAll = bFree + k;
        string outLbl = aFree + bFree;

        // dL/da = einsum( "A..B..,B..k -> A..k", gradOutput, b )
        if (DifferentiableOps.IsGradientRequired(a))
            DifferentiableOps.AccumulateGrad(grads, a, engine.TensorEinsum($"{outLbl},{bAll}->{aAll}", gradOutput, b), engine);

        // dL/db = einsum( "A..B..,A..k -> B..k", gradOutput, a )
        if (DifferentiableOps.IsGradientRequired(b))
            DifferentiableOps.AccumulateGrad(grads, b, engine.TensorEinsum($"{outLbl},{aAll}->{bAll}", gradOutput, a), engine);
    }

    private static string GetLabels(int n, char start)
    {
        if (n <= 0) return string.Empty;
        var arr = new char[n];
        for (int i = 0; i < n; i++) arr[i] = (char)(start + i);
        return new string(arr);
    }

    /// <summary>
    /// Sliding-window unfold backward.  grad has shape
    /// <c>inputShape with dim = nWindows, plus trailing 'size' axis</c>;
    /// we scatter-add each window's values back into their original
    /// positions along the specified dim (overlapping windows accumulate).
    /// savedState[0] = dim, [1] = size, [2] = step, [3] = original input shape.
    /// </summary>
    internal static void UnfoldParity210Backward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int dim = (int)savedState[0];
        int size = (int)savedState[1];
        int step = (int)savedState[2];
        int[] inputShape = (int[])savedState[3];

        if (CreatesGraph && UnfoldParity210BackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, dim, size, step))
            return;

        var input = inputs[0];
        var ops = MathHelper.GetNumericOperations<T>();
        var grad = new Tensor<T>(inputShape);
        using var gSrcLease = gradOutput.Lease();
        var gSrc = gSrcLease.Span;
        using var gDstLease = grad.LeaseWritable();
        var gDst = gDstLease.Span;
        var zero = ops.Zero;
        for (int i = 0; i < gDst.Length; i++) gDst[i] = zero;

        int rank = inputShape.Length;
        int dimSize = inputShape[dim];
        int nWindows = (dimSize - size) / step + 1;

        int outerSize = 1;
        for (int k = 0; k < dim; k++) outerSize *= inputShape[k];
        int innerSize = 1;
        for (int k = dim + 1; k < rank; k++) innerSize *= inputShape[k];

        int srcDimStride = innerSize;
        int srcOuterStride = dimSize * innerSize;
        int gWindowStride = innerSize * size;
        int gOuterStride = nWindows * gWindowStride;

        for (int outer = 0; outer < outerSize; outer++)
        {
            int dstOuterBase = outer * srcOuterStride;
            int gOuterBase = outer * gOuterStride;
            for (int w = 0; w < nWindows; w++)
            {
                int windowStart = w * step;
                int gWindowBase = gOuterBase + w * gWindowStride;
                for (int inner = 0; inner < innerSize; inner++)
                {
                    int gInnerBase = gWindowBase + inner * size;
                    for (int s = 0; s < size; s++)
                    {
                        int dstPos = dstOuterBase
                                   + (windowStart + s) * srcDimStride
                                   + inner;
                        gDst[dstPos] = ops.Add(gDst[dstPos], gSrc[gInnerBase + s]);
                    }
                }
            }
        }

        DifferentiableOps.AccumulateGrad(grads, input, grad, engine);
    }

    // The create-graph path of UnfoldParity210Backward, kept out of it so its first-order path allocates no closure.
    private static bool UnfoldParity210BackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int dim,
            int size,
            int step)
        => TryLinearBackward("UnfoldBackward", UnfoldParity210Backward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => e.TensorUnfold(w, dim, size, step));

    /// <summary>
    /// Hurwitz zeta backward.  ∂ζ(x, q)/∂q = -x · ζ(x+1, q).  The ∂/∂x
    /// branch requires a derivative w.r.t. the zeta function's first
    /// argument which doesn't have a closed form; PyTorch marks it
    /// non-differentiable in x as well, so we route the x-gradient to zero.
    /// </summary>
    internal static void ZetaBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var x = inputs[0];
        var q = inputs[1];
        // dL/dq = gradOutput · (-x · ζ(x+1, q))
        var ops = MathHelper.GetNumericOperations<T>();
        var xPlusOne = engine.TensorAddScalar(x, ops.One);
        var zetaXp1 = engine.TensorZeta(xPlusOne, q);
        var mx = engine.TensorNegate(x);
        var factor = engine.TensorMultiply(mx, zetaXp1);
        var gradQ = engine.TensorMultiply(gradOutput, factor);
        DifferentiableOps.AccumulateGrad(grads, q, gradQ, engine);
        // dL/dx is marked non-differentiable (PyTorch raises at runtime); we
        // contribute zero to keep chained graphs numerically stable.
    }

    /// <summary>
    /// Polygamma backward: d/dx polygamma(n, x) = polygamma(n+1, x).
    /// savedState[0] = n (int).
    /// </summary>
    internal static void PolygammaBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int n = (int)savedState[0];
        var dOut = engine.TensorPolygamma(n + 1, inputs[0]);
        var grad = engine.TensorMultiply(gradOutput, dOut);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    /// <summary>
    /// AddMM backward for input (the bias tensor).  Y = β·input + α·A·B;
    /// since input is added elementwise, dY/dinput = β·I.
    /// savedState[0] = α (T), savedState[1] = β (T).
    /// </summary>
    internal static void AddMMBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        T alpha = ops.FromDouble((double)savedState[0]);
        T beta = ops.FromDouble((double)savedState[1]);
        var input = inputs[0];
        var a = inputs[1];
        var b = inputs[2];
        // dL/dinput = β · gradOutput (broadcast-reduced to input's shape).
        if (DifferentiableOps.IsGradientRequired(input))
            DifferentiableOps.AccumulateGrad(grads, input, engine.TensorMultiplyScalar(gradOutput, beta), engine);
        // dL/dA = α · gradOutput · Bᵀ; dL/dB = α · Aᵀ · gradOutput.
        if (DifferentiableOps.IsGradientRequired(a))
            DifferentiableOps.AccumulateGrad(grads, a,
                engine.TensorMultiplyScalar(engine.TensorMatMul(gradOutput, engine.TensorTranspose(b)), alpha), engine);
        if (DifferentiableOps.IsGradientRequired(b))
            DifferentiableOps.AccumulateGrad(grads, b,
                engine.TensorMultiplyScalar(engine.TensorMatMul(engine.TensorTranspose(a), gradOutput), alpha), engine);
    }

    /// <summary>
    /// Cross backward: for y = cross(a, b) along dim = -1 (size 3), the
    /// cross product is bilinear: dy/da = b × (·), dy/db = (·) × a. Concretely,
    /// dL/da = gradOutput × b (cross of gradOutput with b), and
    /// dL/db = a × gradOutput.  Uses savedState[0] = dim (int).
    /// </summary>
    internal static void CrossBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int dim = (int)savedState[0];
        var a = inputs[0];
        var b = inputs[1];
        // Both operand orders were reversed, negating both gradients — the cross product is
        // anti-commutative, so g x b = -(b x g).
        //
        // For c = a x b, perturbing a gives dc = da x b, and the cyclic identity
        // g·(da x b) = da·(b x g) means dL/da = b x g. Likewise g·(a x db) = db·(g x a), so
        // dL/db = g x a. The previous code computed TensorCross(gradOutput, b) and
        // TensorCross(a, gradOutput), i.e. exactly the negatives of both — which is why a
        // finite-difference check saw analytical values that were the precise negation of the
        // numerical ones rather than merely close to them.
        if (DifferentiableOps.IsGradientRequired(a))
            DifferentiableOps.AccumulateGrad(grads, a, engine.TensorCross(b, gradOutput, dim), engine);
        if (DifferentiableOps.IsGradientRequired(b))
            DifferentiableOps.AccumulateGrad(grads, b, engine.TensorCross(gradOutput, a, dim), engine);
    }

    /// <summary>
    /// I0e / I1e backward: scaled modified Bessel functions.
    /// I0e(x) = exp(-|x|) · I0(x); similarly for I1e.
    /// d/dx I0e(x) = I1e(x) - sign(x) · I0e(x)
    /// d/dx I1e(x) = I0e(x) - I1e(x)·(1/|x| + sign(x))  (for x ≠ 0)
    /// We compute via d/dx I0e = I1e - sign(x)·I0e  (safe for x = 0 where I1e(0) = 0).
    /// </summary>
    internal static void I0eBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var x = inputs[0];
        var i1e = engine.TensorI1e(x);
        var sign = engine.TensorSign(x);
        var signI0e = engine.TensorMultiply(sign, output);
        var deriv = engine.TensorSubtract(i1e, signI0e);
        var grad = engine.TensorMultiply(gradOutput, deriv);
        DifferentiableOps.AccumulateGrad(grads, x, grad, engine);
    }

    /// <summary>
    /// I1e backward using d/dx I1e(x) = I0e(x) - I1e(x)·sign(x) - I1e(x)/x.
    /// At x = 0 the limit is ½ (I1e(x) ≈ x/2 there), so that point is guarded.
    /// </summary>
    internal static void I1eBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // d/dx e^{-|x|}I₁(x) = I0e(x) − I1e(x)·sign(x) − I1e(x)/x (I₁' = I₀ − I₁/x), and ½ at x = 0, as torch's
        // i1e_backward; sign is a constant factor. Through the engine (see I0Backward). The last term is the quotient
        // I1e(x)/x, not I1e(x)·(1/x): 1/x overflows Half for 0 < |x| < 1.5e-5, while the quotient is about ½ there.
        var x = inputs[0];
        var atZero = HostMask(x, v => v == 0);
        var safe = SafeArgument(engine, x, atZero, 1);
        var sign = HostMap(x, v => System.Math.Sign(v));
        var d = engine.TensorSubtract(
            engine.TensorSubtract(engine.TensorI0e(x), engine.TensorMultiply(output, sign)),
            engine.TensorDivide(output, safe));
        AccumulateScaled(grads, x, gradOutput, Select(engine, atZero, ConstantLike(x, 0.5), d), engine);
    }

    // ─────────────────────────────────────────────────────────────────────
    // Vision Detection (Issue #217) — IoU family backward hooks. All four
    // variants share the same binary-input signature and route to the
    // engine's {Op}Backward method, which returns (gradA, gradB).
    // ─────────────────────────────────────────────────────────────────────

    /// <summary>BoxIou backward: see CpuEngine.IouFamilyBackward.</summary>
    internal static void BoxIouBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TrySecondOrderBoxIou(gradOutput, inputs, engine, grads, IouKind.Iou)) return;
        var (gA, gB) = engine.BoxIouBackward(gradOutput, inputs[0], inputs[1]);
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gA, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gB, engine);
    }

    /// <summary>GeneralizedBoxIou backward (Rezatofighi 2019).</summary>
    internal static void GeneralizedBoxIouBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TrySecondOrderBoxIou(gradOutput, inputs, engine, grads, IouKind.Generalized)) return;
        var (gA, gB) = engine.GeneralizedBoxIouBackward(gradOutput, inputs[0], inputs[1]);
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gA, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gB, engine);
    }

    /// <summary>DistanceBoxIou backward (Zheng 2020).</summary>
    internal static void DistanceBoxIouBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TrySecondOrderBoxIou(gradOutput, inputs, engine, grads, IouKind.Distance)) return;
        var (gA, gB) = engine.DistanceBoxIouBackward(gradOutput, inputs[0], inputs[1]);
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gA, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gB, engine);
    }

    /// <summary>CompleteBoxIou backward (Zheng 2020; α treated as stop-gradient).</summary>
    internal static void CompleteBoxIouBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (TrySecondOrderBoxIou(gradOutput, inputs, engine, grads, IouKind.Complete)) return;
        var (gA, gB) = engine.CompleteBoxIouBackward(gradOutput, inputs[0], inputs[1]);
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gA, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gB, engine);
    }

    // ─────────────────────────────────────────────────────────────────────
    // #217 tail — geometry / RoI / audio backward. Every op either has a
    // closed-form CPU backward implementation below OR delegates to
    // already-differentiable primitives (STFT / ISTFT) for compositional
    // ops. Kept as one block here so the symmetry with the forward path
    // is easy to audit.
    // ─────────────────────────────────────────────────────────────────────

    /// <summary>
    /// Interpolate backward. Transpose of the forward: for each output
    /// element, scatter gradOutput·weight back to each source element
    /// the forward read. Uses the same mode/align-corners math as forward.
    /// </summary>
    internal static void InterpolateBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var input = inputs[0];
        var mode = (InterpolateMode)savedState[0];
        bool alignCorners = (bool)savedState[1];
        // Every mode is linear in the input; the adjoint of its backward is the same interpolation.
        var sizes = gradOutput._shape.Skip(2).ToArray();
        if (CreatesGraph && InterpolateBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, sizes, mode, alignCorners))
            return;
        var gradInput = InterpolateBackwardImpl(gradOutput, input, mode, alignCorners);
        DifferentiableOps.AccumulateGrad(grads, input, gradInput, engine);
    }

    // The create-graph path of InterpolateBackward, kept out of it so its first-order path allocates no closure.
    private static bool InterpolateBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int[] sizes,
            InterpolateMode mode,
            bool alignCorners)
        => TryLinearBackward("InterpolateBackward", InterpolateBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, v) => e.Interpolate(v, sizes, mode, alignCorners));

    private static Tensor<T> InterpolateBackwardImpl(Tensor<T> gradOutput, Tensor<T> input,
        InterpolateMode mode, bool alignCorners)
    {
        if (InterpolateKernels.Handles(mode) && InterpolateKernels.TryBackward(gradOutput, input, mode, alignCorners) is { } fast) return fast;
        // Bicubic has its own taps and weights; the generic loop below handled it as area interpolation.
        if (mode == InterpolateMode.Bicubic && input.Rank == 4)
            return CpuEngine.InterpolateBicubic2DBackward(gradOutput, input._shape, alignCorners);
        var numOps = MathHelper.GetNumericOperations<T>();
        var gradInput = new Tensor<T>(input._shape);
        int spatial = input.Rank - 2;
        int N = input._shape[0], C = input._shape[1];
        var srcDims = new int[spatial]; var dstDims = new int[spatial];
        for (int i = 0; i < spatial; i++) { srcDims[i] = input._shape[2 + i]; dstDims[i] = gradOutput._shape[2 + i]; }
        var srcStride = new int[spatial];
        srcStride[spatial - 1] = 1;
        for (int i = spatial - 2; i >= 0; i--) srcStride[i] = srcStride[i + 1] * srcDims[i + 1];
        int srcSpatial = 1; for (int i = 0; i < spatial; i++) srcSpatial *= srcDims[i];
        int dstSpatial = 1; for (int i = 0; i < spatial; i++) dstSpatial *= dstDims[i];
        using var goutLease = gradOutput.Lease();
        var gout = goutLease.Span;
        using var ginLease = gradInput.LeaseWritable();
        var gin = ginLease.Span;
        var dstIdx = new int[spatial];

        for (int n = 0; n < N; n++)
        for (int c = 0; c < C; c++)
        {
            int inBase = (n * C + c) * srcSpatial;
            int outBase = (n * C + c) * dstSpatial;
            for (int k = 0; k < dstSpatial; k++)
            {
                int tmp = k;
                for (int i = spatial - 1; i >= 0; i--) { dstIdx[i] = tmp % dstDims[i]; tmp /= dstDims[i]; }
                double g = numOps.ToDouble(gout[outBase + k]);
                if (g == 0.0) continue;
                if (mode == InterpolateMode.Nearest)
                {
                    int off = 0;
                    for (int i = 0; i < spatial; i++)
                    {
                        double s = dstDims[i] > 1 ? (double)dstIdx[i] * srcDims[i] / dstDims[i] : 0.0;
                        int si = (int)Math.Floor(s);
                        if (si >= srcDims[i]) si = srcDims[i] - 1;
                        off += si * srcStride[i];
                    }
                    gin[inBase + off] = numOps.Add(gin[inBase + off], numOps.FromDouble(g));
                }
                else if (mode == InterpolateMode.Linear || mode == InterpolateMode.Bilinear || mode == InterpolateMode.Trilinear)
                {
                    // Scatter g across the 2^spatial corners with multilinear weights.
                    var lo = new int[spatial]; var hi = new int[spatial]; var frac = new double[spatial];
                    for (int i = 0; i < spatial; i++)
                    {
                        double s = dstDims[i] <= 1 ? 0.0
                                 : (alignCorners ? (double)dstIdx[i] * (srcDims[i] - 1) / (dstDims[i] - 1)
                                                 : ((dstIdx[i] + 0.5) * srcDims[i] / dstDims[i]) - 0.5);
                        int l = (int)Math.Floor(s); if (l < 0) l = 0;
                        int h = l + 1; if (h >= srcDims[i]) { h = srcDims[i] - 1; l = Math.Min(l, h); }
                        lo[i] = l; hi[i] = h;
                        double f = s - l; if (f < 0) f = 0; if (f > 1) f = 1;
                        frac[i] = f;
                    }
                    int corners = 1 << spatial;
                    for (int corner = 0; corner < corners; corner++)
                    {
                        int off = 0; double w = 1.0;
                        for (int i = 0; i < spatial; i++)
                        {
                            bool takeHi = ((corner >> i) & 1) == 1;
                            off += (takeHi ? hi[i] : lo[i]) * srcStride[i];
                            w *= takeHi ? frac[i] : (1.0 - frac[i]);
                        }
                        gin[inBase + off] = numOps.Add(gin[inBase + off], numOps.FromDouble(w * g));
                    }
                }
                else  // Area / Bicubic fall back to a per-cell scatter over the
                      // covered region (area weights) or clamped 4x4 (bicubic).
                      // For Area we use overlap weights same as forward.
                {
                    var loI = new int[spatial]; var hiI = new int[spatial];
                    var loF = new double[spatial]; var hiF = new double[spatial];
                    double totalArea = 1.0;
                    for (int i = 0; i < spatial; i++)
                    {
                        loF[i] = (double)dstIdx[i] * srcDims[i] / dstDims[i];
                        hiF[i] = (double)(dstIdx[i] + 1) * srcDims[i] / dstDims[i];
                        loI[i] = (int)Math.Floor(loF[i]);
                        hiI[i] = Math.Max(loI[i] + 1, (int)Math.Ceiling(hiF[i]));
                        if (hiI[i] > srcDims[i]) hiI[i] = srcDims[i];
                        totalArea *= (hiF[i] - loF[i]);
                    }
                    if (totalArea > 0)
                        ScatterAreaBackward(gin, inBase, srcStride, loI, hiI, loF, hiF, spatial,
                            new int[spatial], 0, g / totalArea, numOps);
                }
            }
        }
        return gradInput;
    }

    private static void ScatterAreaBackward(Span<T> gin, int inBase, int[] stride,
        int[] lo, int[] hi, double[] loF, double[] hiF, int spatial,
        int[] coord, int axis, double scale, Interfaces.INumericOperations<T> numOps)
    {
        if (axis == spatial)
        {
            int off = 0;
            for (int i = 0; i < spatial; i++) off += coord[i] * stride[i];
            gin[inBase + off] = numOps.Add(gin[inBase + off], numOps.FromDouble(scale));
            return;
        }
        for (int i = lo[axis]; i < hi[axis]; i++)
        {
            double overlap = Math.Max(0.0, Math.Min(hiF[axis], i + 1.0) - Math.Max(loF[axis], i));
            if (overlap <= 0) continue;
            coord[axis] = i;
            ScatterAreaBackward(gin, inBase, stride, lo, hi, loF, hiF, spatial, coord, axis + 1,
                scale * overlap, numOps);
        }
    }

    /// <summary>
    /// PadNd backward — extract the middle region of gradOutput that
    /// corresponds to the input. For non-constant pad modes, additionally
    /// scatter the boundary-mapped padding cells back to their source.
    /// </summary>
    internal static void PadNdBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var input = inputs[0];
        var pad = (int[])savedState[0];
        var mode = (PadMode)savedState[1];

        // Every mode (constant, reflect, replicate, circular) is linear with the fill taken as zero; the adjoint of its
        // gather-back is the same pad.
        if (CreatesGraph && PadNdBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, pad, mode))
            return;

        var gradOutputShape = gradOutput._shape;
        if (engine.TryGet<DirectGpuTensorEngine>(out var gpu)
            && gpu.TryPadNdBackwardOnDevice(gradOutput, input._shape, pad, mode) is { } deviceGrad)
        {
            DifferentiableOps.AccumulateGrad(grads, input, deviceGrad, engine);
            return;
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        var gradInput = new Tensor<T>(input._shape);
        int rank = input.Rank;
        var before = new int[rank];
        for (int i = 0; i < pad.Length / 2; i++) before[rank - 1 - i] = pad[2 * i];
        if (gradInput.Length > 0 && mode == PadMode.Constant)
        {
            // Only the box that holds the input reached it.
            var paddedStrides = CpuEngine.ComputeRowMajorStrides(gradOutputShape);
            int corner = 0;
            for (int i = 0; i < rank; i++) corner += before[i] * paddedStrides[i];
            using var target = gradInput.LeaseArray();
            using var paddedLease = gradOutput.LeaseReadRealized();
            StridedCopy.Copy(ReadOnlyKernelArray.Of(paddedLease.Memory), corner, paddedStrides,
                target.Array, 0, CpuEngine.ComputeRowMajorStrides(input._shape), input._shape);
        }
        else if (gradInput.Length > 0)
        {
            var map = CpuEngine.PadSourceOffsets(input._shape, gradOutputShape, before, mode);
            using var goutLease = gradOutput.Lease();
            var gout = goutLease.Span;
            using var ginLease = gradInput.LeaseWritable();
            var gin = ginLease.Span;
            int width = gradOutputShape[rank - 1], inner = input._shape[rank - 1], left = before[rank - 1];
            var lastAxis = map[rank - 1];
            for (int row = 0; row < gout.Length / width; row++)
            {
                var from = gout.Slice(row * width, width);
                var to = gin.Slice(CpuEngine.PadRowOffset(map, gradOutputShape, row), inner);
                var middle = from.Slice(left, inner);
                for (int i = 0; i < left; i++) to[lastAxis[i]] = ScalarOps.Add(numOps, to[lastAxis[i]], from[i]);
                for (int i = 0; i < to.Length; i++) to[i] = ScalarOps.Add(numOps, to[i], middle[i]);
                for (int i = left + inner; i < width; i++) to[lastAxis[i]] = ScalarOps.Add(numOps, to[lastAxis[i]], from[i]);
            }
        }

        DifferentiableOps.AccumulateGrad(grads, input, gradInput, engine);
    }

    // The create-graph path of PadNdBackward, kept out of it so its first-order path allocates no closure.
    private static bool PadNdBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int[] pad,
            PadMode mode)
        => TryLinearBackward("PadNdBackward", PadNdBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => e.PadNd(w, pad, mode, MathHelper.GetNumericOperations<T>().Zero));

    /// <summary>
    /// For every element of a PadNd output (row-major over <paramref name="outShape"/>), the flat input offset it
    /// was read from, or -1 where Constant mode wrote the fill value. Uses the forward's boundary map for
    /// Reflect/Replicate/Circular, so summing the output gradient into these offsets is the exact backward.
    /// Shared by the host backward and the device one, which must agree element for element.
    /// </summary>
    internal static int[] PadNdSourceMap(int[] inShape, int[] outShape, int[] pad, PadMode mode)
    {
        int rank = inShape.Length;
        var before = new int[rank];
        int padAxes = pad.Length / 2;
        for (int i = 0; i < padAxes; i++)
            before[rank - 1 - i] = pad[i * 2];
        var inStride = new int[rank];
        inStride[rank - 1] = 1;
        for (int i = rank - 2; i >= 0; i--)
            inStride[i] = inStride[i + 1] * inShape[i + 1];
        int outLength = 1;
        for (int i = 0; i < rank; i++) outLength = checked(outLength * outShape[i]);

        var map = new int[outLength];
        var outIdx = new int[rank];
        for (int k = 0; k < outLength; k++)
        {
            int tmp = k;
            for (int i = rank - 1; i >= 0; i--) { outIdx[i] = tmp % outShape[i]; tmp /= outShape[i]; }
            int inOff = 0;
            bool drop = false;
            for (int i = 0; i < rank; i++)
            {
                int local = outIdx[i] - before[i];
                int extent = inShape[i];
                if (local < 0 || local >= extent)
                {
                    if (mode == PadMode.Constant) { drop = true; break; }
                    // Same boundary map as the forward.
                    if (extent <= 0) { drop = true; break; }
                    switch (mode)
                    {
                        case PadMode.Replicate:
                            if (local < 0) local = 0;
                            else if (local >= extent) local = extent - 1;
                            break;
                        case PadMode.Reflect:
                            if (extent == 1) local = 0;
                            else
                            {
                                int period = 2 * (extent - 1);
                                int r = ((local % period) + period) % period;
                                local = r < extent ? r : period - r;
                            }
                            break;
                        case PadMode.Circular:
                            local = ((local % extent) + extent) % extent;
                            break;
                    }
                }
                inOff += local * inStride[i];
            }
            map[k] = drop ? -1 : inOff;
        }
        return map;
    }

    /// <summary>
    /// AffineGrid3D backward — output grid is linear in theta, so
    /// ∂grid[n,d,h,w,r] / ∂theta[n,r,k] = coord_k(d,h,w) for k ∈ {x, y, z, 1}.
    /// Sum the product over all (d, h, w) to get gradTheta[n, r, k].
    /// </summary>
    internal static void AffineGrid3DBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var theta = inputs[0];
        int outD = (int)savedState[0];
        int outH = (int)savedState[1];
        int outW = (int)savedState[2];
        bool alignCorners = (bool)savedState[3];
        if (CreatesGraph && AffineGrid3DBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, outD, outH, outW, alignCorners))
            return;
        var numOps = MathHelper.GetNumericOperations<T>();
        int N = theta._shape[0];
        var gradTheta = new Tensor<T>(theta._shape);
        using var gOutLease = gradOutput.Lease();
        var gOut = gOutLease.Span;
        using var gThetaLease = gradTheta.LeaseWritable();
        var gTheta = gThetaLease.Span;

        for (int n = 0; n < N; n++)
        {
            int tBase = n * 12;
            for (int d = 0; d < outD; d++)
            {
                double z = outD <= 1 ? 0.0 : (alignCorners ? -1.0 + 2.0 * d / (outD - 1) : -1.0 + (2.0 * d + 1.0) / outD);
                for (int h = 0; h < outH; h++)
                {
                    double y = outH <= 1 ? 0.0 : (alignCorners ? -1.0 + 2.0 * h / (outH - 1) : -1.0 + (2.0 * h + 1.0) / outH);
                    for (int w = 0; w < outW; w++)
                    {
                        double x = outW <= 1 ? 0.0 : (alignCorners ? -1.0 + 2.0 * w / (outW - 1) : -1.0 + (2.0 * w + 1.0) / outW);
                        int gBase = (((n * outD + d) * outH + h) * outW + w) * 3;
                        for (int row = 0; row < 3; row++)
                        {
                            double g = numOps.ToDouble(gOut[gBase + row]);
                            if (g == 0) continue;
                            gTheta[tBase + row * 4]     = numOps.Add(gTheta[tBase + row * 4],     numOps.FromDouble(g * x));
                            gTheta[tBase + row * 4 + 1] = numOps.Add(gTheta[tBase + row * 4 + 1], numOps.FromDouble(g * y));
                            gTheta[tBase + row * 4 + 2] = numOps.Add(gTheta[tBase + row * 4 + 2], numOps.FromDouble(g * z));
                            gTheta[tBase + row * 4 + 3] = numOps.Add(gTheta[tBase + row * 4 + 3], numOps.FromDouble(g));
                        }
                    }
                }
            }
        }
        DifferentiableOps.AccumulateGrad(grads, theta, gradTheta, engine);
    }

    // The create-graph path of AffineGrid3DBackward, kept out of it so its first-order path allocates no closure.
    private static bool AffineGrid3DBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int outD,
            int outH,
            int outW,
            bool alignCorners)
        => TryLinearBackward("AffineGrid3DBackward", AffineGrid3DBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, v) => e.AffineGrid3D(v, outD, outH, outW, alignCorners));

    /// <summary>
    /// AffineGrid (2D) backward — the output grid is linear in theta, so
    /// ∂grid[n,h,w,r] / ∂theta[n,r,k] = coord_k(h,w) for k ∈ {x, y, 1}.
    /// Sum the product over all (h, w) to get gradTheta[n, r, k]. Coordinate
    /// normalization mirrors the forward (align-corners style: 2·i/(size-1) − 1).
    /// </summary>
    internal static void AffineGridBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var theta = inputs[0];
        int outH = (int)savedState[0];
        int outW = (int)savedState[1];
        // The grid is linear in theta; the adjoint of its backward is the grid construction itself.
        if (CreatesGraph && AffineGridBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, outH, outW))
            return;
        var numOps = MathHelper.GetNumericOperations<T>();
        int N = theta._shape[0];
        var gradTheta = new Tensor<T>(theta._shape);
        using var gOutLease = gradOutput.Lease();
        var gOut = gOutLease.Span;
        using var gThetaLease = gradTheta.LeaseWritable();
        var gTheta = gThetaLease.Span;

        for (int n = 0; n < N; n++)
        {
            int tBase = n * 6; // 2 × 3 affine matrix
            for (int h = 0; h < outH; h++)
            {
                double y = outH <= 1 ? 0.0 : 2.0 * h / (outH - 1) - 1.0;
                for (int w = 0; w < outW; w++)
                {
                    double x = outW <= 1 ? 0.0 : 2.0 * w / (outW - 1) - 1.0;
                    int gBase = ((n * outH + h) * outW + w) * 2;
                    for (int row = 0; row < 2; row++)
                    {
                        double g = numOps.ToDouble(gOut[gBase + row]);
                        if (g == 0) continue;
                        gTheta[tBase + row * 3]     = numOps.Add(gTheta[tBase + row * 3],     numOps.FromDouble(g * x));
                        gTheta[tBase + row * 3 + 1] = numOps.Add(gTheta[tBase + row * 3 + 1], numOps.FromDouble(g * y));
                        gTheta[tBase + row * 3 + 2] = numOps.Add(gTheta[tBase + row * 3 + 2], numOps.FromDouble(g));
                    }
                }
            }
        }
        DifferentiableOps.AccumulateGrad(grads, theta, gradTheta, engine);
    }

    // The create-graph path of AffineGridBackward, kept out of it so its first-order path allocates no closure.
    private static bool AffineGridBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int outH,
            int outW)
        => TryLinearBackward("AffineGridBackward", AffineGridBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, v) => e.AffineGrid(v, outH, outW));

    /// <summary>
    /// RoIAlign backward — scatter each output cell's gradient back across
    /// the 4 (or 2^samplingRatio²) bilinear-sampled source positions.
    /// </summary>
    internal static void RoIAlignBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var input = inputs[0];
        var boxes = inputs[1];
        int outH = (int)savedState[0];
        int outW = (int)savedState[1];
        float spatialScale = (float)savedState[2];
        int samplingRatio = (int)savedState[3];
        bool aligned = (bool)savedState[4];
        // Linear in the feature map for fixed boxes; the boxes' gradient is the constant zero below.
        if (CreatesGraph && RoIAlignBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, boxes, outH, outW, spatialScale, samplingRatio, aligned))
            return;
        var gradInput = RoIAlignBackwardImpl(gradOutput, input, boxes,
            outH, outW, spatialScale, samplingRatio, aligned);
        var numOps = MathHelper.GetNumericOperations<T>();
        if (DifferentiableOps.IsGradientRequired(input)) DifferentiableOps.AccumulateGrad(grads, input, gradInput, engine);
        // boxes gradient is 0 almost everywhere (RoIAlign is piecewise
        // constant in box coords modulo the bilinear sub-pixel term) — we
        // set zero to keep the tape shape consistent.
        if (DifferentiableOps.IsGradientRequired(boxes)) DifferentiableOps.AccumulateGrad(grads, boxes, new Tensor<T>(boxes._shape), engine);
    }

    // The create-graph path of RoIAlignBackward, kept out of it so its first-order path allocates no closure.
    private static bool RoIAlignBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T> boxes,
            int outH,
            int outW,
            float spatialScale,
            int samplingRatio,
            bool aligned)
        => TryMultilinearBackward("RoIAlign", RoIAlignBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, x) => e.RoIAlign(x[0], boxes, outH, outW, spatialScale, samplingRatio, aligned), new[] { true, false });

    private static Tensor<T> RoIAlignBackwardImpl(Tensor<T> gradOutput, Tensor<T> input, Tensor<T> boxes,
        int outH, int outW, float spatialScale, int samplingRatio, bool aligned)
    {
        if (boxes._shape[0] == 0) return new Tensor<T>(input._shape);

        // The forward's taps scattered back, parallel over channels so overlapping RoIs never race; see RoIAlignPlan.
        return RoIAlignPlan.Backward(gradOutput, boxes, input._shape, outH, outW, spatialScale, samplingRatio, aligned);
    }

    private static void ScatterBilinear(Span<T> dst, int planeBase,
        double y, double x, int H, int W, double g, Interfaces.INumericOperations<T> numOps)
    {
        if (y < -1.0 || y > H || x < -1.0 || x > W) return;
        if (y <= 0) y = 0; if (x <= 0) x = 0;
        int y0 = (int)y, x0 = (int)x;
        int y1 = y0 + 1 >= H ? H - 1 : y0 + 1;
        int x1 = x0 + 1 >= W ? W - 1 : x0 + 1;
        if (y0 >= H - 1) { y0 = y1 = H - 1; y = y0; }
        if (x0 >= W - 1) { x0 = x1 = W - 1; x = x0; }
        double ly = y - y0, lx = x - x0;
        double hy = 1.0 - ly, hx = 1.0 - lx;
        dst[planeBase + y0 * W + x0] = numOps.Add(dst[planeBase + y0 * W + x0], numOps.FromDouble(hy * hx * g));
        dst[planeBase + y0 * W + x1] = numOps.Add(dst[planeBase + y0 * W + x1], numOps.FromDouble(hy * lx * g));
        dst[planeBase + y1 * W + x0] = numOps.Add(dst[planeBase + y1 * W + x0], numOps.FromDouble(ly * hx * g));
        dst[planeBase + y1 * W + x1] = numOps.Add(dst[planeBase + y1 * W + x1], numOps.FromDouble(ly * lx * g));
    }

    /// <summary>RoIPool backward — scatter grad to the argmax per bin.</summary>
    internal static void RoIPoolBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var input = inputs[0];
        var boxes = inputs[1];
        int outH = (int)savedState[0];
        int outW = (int)savedState[1];
        float spatialScale = (float)savedState[2];
        if (CreatesGraph)
        {
            // Each bin's max is a selection of one feature-map element: record the scatter with the gather as its
            // adjoint; the boxes' gradient stays the constant zero.
            TrySelectionBackward("RoIPoolBackward", gradOutput, input, RoIPoolGlobalIndices(input, boxes, outH, outW, spatialScale),
                engine, grads);
            if (DifferentiableOps.IsGradientRequired(boxes)) DifferentiableOps.AccumulateGrad(grads, boxes, new Tensor<T>(boxes._shape), engine);
            return;
        }
        var numOps = MathHelper.GetNumericOperations<T>();
        var gradInput = new Tensor<T>(input._shape);
        int N = input._shape[0], C = input._shape[1], H = input._shape[2], W = input._shape[3];
        int K = boxes._shape[0];
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var goLease = gradOutput.Lease();
        var go = goLease.Span;
        using var bLease = boxes.Lease();
        var b = bLease.Span;
        using var giLease = gradInput.LeaseWritable();
        var gi = giLease.Span;

        for (int k = 0; k < K; k++)
        {
            int n = (int)numOps.ToDouble(b[k * 5]);
            if (n < 0 || n >= N) continue;
            for (int c = 0; c < C; c++)
            {
                int planeBase = (n * C + c) * H * W;
                for (int ph = 0; ph < outH; ph++)
                for (int pw = 0; pw < outW; pw++)
                {
                    double g = numOps.ToDouble(go[((k * C + c) * outH + ph) * outW + pw]);
                    if (g == 0) continue;
                    // The forward's window, in the forward's arithmetic (float for float tensors, as on the GPU).
                    var (hs, he, ws, we) = CpuEngine.RoIPoolWindow(b, k, spatialScale, outH, outW, ph, pw, H, W);
                    if (hs >= he || ws >= we) continue;
                    // Find argmax in the bin and scatter g there.
                    double best = double.NegativeInfinity;
                    int bestY = hs, bestX = ws;
                    for (int yy = hs; yy < he; yy++)
                    for (int xx = ws; xx < we; xx++)
                    {
                        double v = numOps.ToDouble(src[planeBase + yy * W + xx]);
                        if (v > best) { best = v; bestY = yy; bestX = xx; }
                    }
                    gi[planeBase + bestY * W + bestX] =
                        numOps.Add(gi[planeBase + bestY * W + bestX], numOps.FromDouble(g));
                }
            }
        }
        if (DifferentiableOps.IsGradientRequired(input)) DifferentiableOps.AccumulateGrad(grads, input, gradInput, engine);
        if (DifferentiableOps.IsGradientRequired(boxes)) DifferentiableOps.AccumulateGrad(grads, boxes, new Tensor<T>(boxes._shape), engine);
    }

    /// <summary>AmplitudeToDB backward: d(20·log10(max(x,min)))/dx = 20 / (x·ln 10) where x above floor.</summary>
    internal static void AmplitudeToDBBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var input = inputs[0];
        // The forward's clamp: max(x, max(AmplitudeToDBFloor, minAmplitude)).
        double minAmp = Math.Max(CpuEngine.AmplitudeToDBFloor, (float)savedState[0]);
        float? topDb = savedState.Length > 1 ? (float?)savedState[1] : null;
        if (CreatesGraph)
        {
            DifferentiableOps.AccumulateGrad(grads, input, AmplitudeToDBGradRecorded(gradOutput, input, minAmp, topDb, engine), engine);
            return;
        }
        var numOps = MathHelper.GetNumericOperations<T>();
        var result = new Tensor<T>(input._shape);
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var goutLease = gradOutput.Lease();
        var gout = goutLease.Span;
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        double scale = 20.0 / Math.Log(10.0);

        // With topDb, an output below peak - topDb is replaced by peak - topDb: a constant in its own input, and
        // a function of the peak's. The forward's peak is the first maximum, and it compares the rounded dB value.
        int peakIndex = -1;
        double floor = double.NegativeInfinity;
        if (topDb.HasValue)
        {
            double peak = double.NegativeInfinity;
            for (int i = 0; i < src.Length; i++)
            {
                double db = 20.0 * Math.Log10(Math.Max(numOps.ToDouble(src[i]), minAmp));
                if (db > peak) { peak = db; peakIndex = i; }
            }

            floor = peak - topDb.Value;
        }

        double toPeak = 0;
        for (int i = 0; i < src.Length; i++)
        {
            double x = numOps.ToDouble(src[i]);
            double g = numOps.ToDouble(gout[i]);
            if (topDb.HasValue && numOps.ToDouble(numOps.FromDouble(20.0 * Math.Log10(Math.Max(x, minAmp)))) < floor)
            {
                toPeak += g;
                continue;
            }

            // Below minAmp the forward clamps to a constant: gradient zero there.
            dst[i] = numOps.FromDouble(x > minAmp ? g * scale / x : 0.0);
        }

        if (peakIndex >= 0)
        {
            double xp = numOps.ToDouble(src[peakIndex]);
            if (xp > minAmp)
                dst[peakIndex] = numOps.FromDouble(numOps.ToDouble(dst[peakIndex]) + toPeak * scale / xp);
        }

        DifferentiableOps.AccumulateGrad(grads, input, result, engine);
    }

    /// <summary>ComputeDeltas backward: apply the transpose Savitzky-Golay filter.</summary>
    internal static void ComputeDeltasBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var input = inputs[0];
        int winLength = (int)savedState[0];
        // The delta filter is linear in the signal: the adjoint of its backward is the filter itself.
        if (CreatesGraph && ComputeDeltasBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, winLength))
            return;
        int n = winLength / 2;
        double denom = 0.0;
        for (int i = 1; i <= n; i++) denom += 2.0 * i * i;
        var numOps = MathHelper.GetNumericOperations<T>();
        int rank = input.Rank;
        int tLen = input._shape[rank - 1];
        int leading = input.Length / Math.Max(1, tLen);
        var result = new Tensor<T>(input._shape);
        using var goutLease = gradOutput.Lease();
        var gout = goutLease.Span;
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        for (int row = 0; row < leading; row++)
        {
            int baseOff = row * tLen;
            for (int t = 0; t < tLen; t++)
            {
                double acc = 0.0;
                // Forward: out[t] = Σ_k k·(in[t+k] − in[t−k])/denom.
                // Transpose (wrt in[s]): Σ_k (k/denom)·(gout[s−k] − gout[s+k]),
                // with edge clamping identical to forward.
                for (int k = 1; k <= n; k++)
                {
                    // in[s] appears as "t+k" for t = s-k (if s-k >= 0) or as
                    // clamp target from below for indices t in [0, k); same
                    // for "t-k" on the upper edge. The clamping is what
                    // makes edge elements receive extra gradient.
                    for (int t2 = 0; t2 < tLen; t2++)
                    {
                        int left = t2 - k < 0 ? 0 : t2 - k;
                        int right = t2 + k >= tLen ? tLen - 1 : t2 + k;
                        if (right == t) acc += (k / denom) * numOps.ToDouble(gout[baseOff + t2]);
                        if (left == t) acc -= (k / denom) * numOps.ToDouble(gout[baseOff + t2]);
                    }
                }
                dst[baseOff + t] = numOps.FromDouble(acc);
            }
        }
        DifferentiableOps.AccumulateGrad(grads, input, result, engine);
    }

    // The create-graph path of ComputeDeltasBackward, kept out of it so its first-order path allocates no closure.
    private static bool ComputeDeltasBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int winLength)
        => TryLinearBackward("ComputeDeltasBackward", ComputeDeltasBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => e.ComputeDeltas(w, winLength));

    /// <summary>
    /// Resample backward — the polyphase Hann-sinc filter is linear, so
    /// backward redistributes each output gradient across the taps it
    /// originally consumed (with identical weights).
    /// </summary>
    internal static void ResampleBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var input = inputs[0];
        int origRate = (int)savedState[0];
        int newRate = (int)savedState[1];
        if (CreatesGraph && ResampleBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, origRate, newRate))
            return;
        var numOps = MathHelper.GetNumericOperations<T>();
        var result = new Tensor<T>(input._shape);
        if (origRate == newRate)
        {
            // Identity forward → identity backward.
            using var gradOutputKeep3 = new KeepAliveScope(gradOutput);
            using var resultKeep1 = new KeepAliveScope(result);
            gradOutput.AsSpanUnmarked().CopyTo(result.AsWritableSpanUnmarked());
            DifferentiableOps.AccumulateGrad(grads, input, result, engine);
            return;
        }
        int gcd = GcdLocal(origRate, newRate);
        int up = newRate / gcd;
        int down = origRate / gcd;
        int halfWidth = Math.Max(8, Math.Min(256, up * 8));
        int rank = input.Rank;
        int tIn = input._shape[rank - 1];
        int tOut = (int)((long)tIn * up / down);
        int leading = input.Length / Math.Max(1, tIn);
        double cutoff = 1.0 / Math.Max(up, down);
        using var goutLease = gradOutput.Lease();
        var gout = goutLease.Span;
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;

        for (int r = 0; r < leading; r++)
        {
            int sBase = r * tIn, dBase = r * tOut;
            for (int ot = 0; ot < tOut; ot++)
            {
                // Same exact placement as the forward (integer centre + fraction).
                long num = (long)ot * down;
                int centre = (int)(num / up);
                double frac = (double)(num % up) / up;
                // Forward per-output normalisation sums the weights; replay
                // the same to get the denominator for this output element.
                double wSum = 0.0;
                for (int k = -halfWidth; k <= halfWidth; k++)
                {
                    int idx = centre + k;
                    if (idx < 0 || idx >= tIn) continue;
                    double t = (k - frac) * cutoff;
                    double sinc = Math.Abs(t) < 1e-12 ? 1.0 : Math.Sin(Math.PI * t) / (Math.PI * t);
                    double hann = 0.5 - 0.5 * Math.Cos(2.0 * Math.PI * (k + halfWidth) / (2.0 * halfWidth));
                    wSum += sinc * hann;
                }
                if (!(wSum > 0)) continue;
                double g = numOps.ToDouble(gout[dBase + ot]);
                if (g == 0) continue;
                for (int k = -halfWidth; k <= halfWidth; k++)
                {
                    int idx = centre + k;
                    if (idx < 0 || idx >= tIn) continue;
                    double t = (k - frac) * cutoff;
                    double sinc = Math.Abs(t) < 1e-12 ? 1.0 : Math.Sin(Math.PI * t) / (Math.PI * t);
                    double hann = 0.5 - 0.5 * Math.Cos(2.0 * Math.PI * (k + halfWidth) / (2.0 * halfWidth));
                    double w = sinc * hann / wSum;
                    dst[sBase + idx] = numOps.Add(dst[sBase + idx], numOps.FromDouble(w * g));
                }
            }
        }
        DifferentiableOps.AccumulateGrad(grads, input, result, engine);
    }

    // The create-graph path of ResampleBackward, kept out of it so its first-order path allocates no closure.
    private static bool ResampleBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int origRate,
            int newRate)
        => TryLinearBackward("ResampleBackward", ResampleBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, v) => e.Resample(v, origRate, newRate));

    private static int GcdLocal(int a, int b) { while (b != 0) { int t = b; b = a % b; a = t; } return a; }

    /// <summary>
    /// PsRoIAlign backward — same scatter pattern as RoIAlign, but the
    /// channel index in the source plane is derived from (co, ph, pw)
    /// (position-sensitive).
    /// </summary>
    internal static void PsRoIAlignBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var input = inputs[0];
        var boxes = inputs[1];
        int outH = (int)savedState[0];
        int outW = (int)savedState[1];
        int outChans = (int)savedState[2];
        float spatialScale = (float)savedState[3];
        int samplingRatio = (int)savedState[4];
        if (CreatesGraph && PsRoIAlignBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, boxes, outH, outW, outChans, spatialScale, samplingRatio))
            return;
        var numOps = MathHelper.GetNumericOperations<T>();
        var gradInput = new Tensor<T>(input._shape);
        int N = input._shape[0], C = input._shape[1], H = input._shape[2], W = input._shape[3];
        int K = boxes._shape[0];
        using var goLease = gradOutput.Lease();
        var go = goLease.Span;
        using var bLease = boxes.Lease();
        var b = bLease.Span;
        using var giLease = gradInput.LeaseWritable();
        var gi = giLease.Span;

        for (int k = 0; k < K; k++)
        {
            int n = (int)numOps.ToDouble(b[k * 5]);
            if (n < 0 || n >= N) continue;
            double x1 = numOps.ToDouble(b[k * 5 + 1]) * spatialScale;
            double y1 = numOps.ToDouble(b[k * 5 + 2]) * spatialScale;
            double x2 = numOps.ToDouble(b[k * 5 + 3]) * spatialScale;
            double y2 = numOps.ToDouble(b[k * 5 + 4]) * spatialScale;
            double roiW = Math.Max(x2 - x1, 0.1);
            double roiH = Math.Max(y2 - y1, 0.1);
            double binH = roiH / outH;
            double binW = roiW / outW;
            int ry = samplingRatio > 0 ? samplingRatio : (int)Math.Ceiling(roiH / outH);
            int rx = samplingRatio > 0 ? samplingRatio : (int)Math.Ceiling(roiW / outW);
            if (ry < 1) ry = 1; if (rx < 1) rx = 1;
            double gridArea = (double)ry * rx;

            for (int co = 0; co < outChans; co++)
            for (int ph = 0; ph < outH; ph++)
            for (int pw = 0; pw < outW; pw++)
            {
                int c = (co * outH + ph) * outW + pw;
                if (c >= C) continue;
                int planeBase = (n * C + c) * H * W;
                double g = numOps.ToDouble(go[((k * outChans + co) * outH + ph) * outW + pw]) / gridArea;
                if (g == 0) continue;
                for (int iy = 0; iy < ry; iy++)
                {
                    double sy = y1 + ph * binH + (iy + 0.5) * binH / ry;
                    for (int ix = 0; ix < rx; ix++)
                    {
                        double sx = x1 + pw * binW + (ix + 0.5) * binW / rx;
                        ScatterBilinear(gi, planeBase, sy, sx, H, W, g, numOps);
                    }
                }
            }
        }
        if (DifferentiableOps.IsGradientRequired(input)) DifferentiableOps.AccumulateGrad(grads, input, gradInput, engine);
        if (DifferentiableOps.IsGradientRequired(boxes)) DifferentiableOps.AccumulateGrad(grads, boxes, new Tensor<T>(boxes._shape), engine);
    }

    // The create-graph path of PsRoIAlignBackward, kept out of it so its first-order path allocates no closure.
    private static bool PsRoIAlignBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T> boxes,
            int outH,
            int outW,
            int outChans,
            float spatialScale,
            int samplingRatio)
        => TryMultilinearBackward("PsRoIAlign", PsRoIAlignBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, x) => e.PsRoIAlign(x[0], boxes, outH, outW, outChans, spatialScale, samplingRatio), new[] { true, false });

    /// <summary>
    /// PsRoIPool backward — distribute each output gradient uniformly
    /// across its bin (the forward is an average). No argmax to recover.
    /// </summary>
    internal static void PsRoIPoolBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var input = inputs[0];
        var boxes = inputs[1];
        int outH = (int)savedState[0];
        int outW = (int)savedState[1];
        int outChans = (int)savedState[2];
        float spatialScale = (float)savedState[3];
        // Bin averages: linear in the feature map for fixed boxes.
        if (CreatesGraph && PsRoIPoolBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, boxes, outH, outW, outChans, spatialScale))
            return;
        var numOps = MathHelper.GetNumericOperations<T>();
        var gradInput = new Tensor<T>(input._shape);
        int N = input._shape[0], C = input._shape[1], H = input._shape[2], W = input._shape[3];
        int K = boxes._shape[0];
        using var goLease = gradOutput.Lease();
        var go = goLease.Span;
        using var bLease = boxes.Lease();
        var b = bLease.Span;
        using var giLease = gradInput.LeaseWritable();
        var gi = giLease.Span;

        for (int k = 0; k < K; k++)
        {
            int n = (int)numOps.ToDouble(b[k * 5]);
            if (n < 0 || n >= N) continue;
            double x1 = numOps.ToDouble(b[k * 5 + 1]) * spatialScale;
            double y1 = numOps.ToDouble(b[k * 5 + 2]) * spatialScale;
            double x2 = numOps.ToDouble(b[k * 5 + 3]) * spatialScale;
            double y2 = numOps.ToDouble(b[k * 5 + 4]) * spatialScale;
            double binH = Math.Max(y2 - y1, 0.1) / outH;
            double binW = Math.Max(x2 - x1, 0.1) / outW;

            for (int co = 0; co < outChans; co++)
            for (int ph = 0; ph < outH; ph++)
            for (int pw = 0; pw < outW; pw++)
            {
                int c = (co * outH + ph) * outW + pw;
                if (c >= C) continue;
                int planeBase = (n * C + c) * H * W;
                int hs = Math.Max(0, (int)Math.Floor(y1 + ph * binH));
                int he = Math.Min(H, (int)Math.Ceiling(y1 + (ph + 1) * binH));
                int ws = Math.Max(0, (int)Math.Floor(x1 + pw * binW));
                int we = Math.Min(W, (int)Math.Ceiling(x1 + (pw + 1) * binW));
                int count = Math.Max(0, (he - hs) * (we - ws));
                if (count == 0) continue;
                double g = numOps.ToDouble(go[((k * outChans + co) * outH + ph) * outW + pw]) / count;
                if (g == 0) continue;
                for (int yy = hs; yy < he; yy++)
                for (int xx = ws; xx < we; xx++)
                    gi[planeBase + yy * W + xx] = numOps.Add(gi[planeBase + yy * W + xx], numOps.FromDouble(g));
            }
        }
        if (DifferentiableOps.IsGradientRequired(input)) DifferentiableOps.AccumulateGrad(grads, input, gradInput, engine);
        if (DifferentiableOps.IsGradientRequired(boxes)) DifferentiableOps.AccumulateGrad(grads, boxes, new Tensor<T>(boxes._shape), engine);
    }

    // The create-graph path of PsRoIPoolBackward, kept out of it so its first-order path allocates no closure.
    private static bool PsRoIPoolBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T> boxes,
            int outH,
            int outW,
            int outChans,
            float spatialScale)
        => TryMultilinearBackward("PsRoIPool", PsRoIPoolBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, x) => e.PsRoIPool(x[0], boxes, outH, outW, outChans, spatialScale), new[] { true, false });

    /// <summary>
    /// Spectrogram backward — the true adjoint of <c>mag = |STFT(x)|</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This previously delegated to <c>ISTFT(gradOutput, phase, ..., length: origLength)</c>,
    /// which is NOT the adjoint of the analysis and produced a gradient that disagreed with
    /// finite differences by a factor of roughly 1/nFft, varying per sample. ISTFT is a
    /// *synthesis* operator: it divides by the window-sum so that analysis followed by
    /// synthesis reconstructs the signal. The adjoint must not do that.
    /// </para>
    /// <para>
    /// Derivation. The forward builds frame <c>f[i] = xPadded[start + i] * window[i]</c>,
    /// takes an unnormalized DFT <c>X[k] = Σ_i f[i] e^(-2πik i/N)</c> and reports the
    /// one-sided magnitudes <c>mag[k] = |X[k]|</c> for <c>k = 0 .. N/2</c>. Hence
    /// </para>
    /// <para>
    /// <c>∂mag[k]/∂f[i] = (Re[k] cos θ - Im[k] sin θ) / mag[k]</c>, θ = 2πki/N,
    /// </para>
    /// <para>
    /// and summing the incoming gradient <c>g[k]</c> over the reported bins gives
    /// <c>dL/df[i] = Re( Σ_k c[k] e^(+2πik i/N) )</c> with <c>c[k] = g[k] · e^(i·phase[k])</c>.
    /// Three consequences, each of which ISTFT got wrong:
    /// </para>
    /// <list type="bullet">
    /// <item>no 1/N factor — the forward DFT is unnormalized, so its adjoint is too;</item>
    /// <item>no window-sum division — that belongs to synthesis, not to the adjoint;</item>
    /// <item>no Hermitian doubling of interior bins — only the one-sided magnitudes are
    /// outputs, so the gradient flows through exactly those and no others.</item>
    /// </list>
    /// <para>
    /// Writing <c>c[k]</c> from the SAVED PHASE rather than from <c>X[k]/|X[k]|</c> also
    /// removes any divide-by-zero on silent bins, since <c>e^(iφ)</c> is already unit-modulus.
    /// </para>
    /// </remarks>
    internal static void SpectrogramBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var waveform = inputs[0];
        RequireSavedState(nameof(SpectrogramBackward), savedState, 5);
        int nFft = SavedInt(nameof(SpectrogramBackward), savedState, 0, "nFft");
        int hopLength = SavedInt(nameof(SpectrogramBackward), savedState, 1, "hopLength");
        var window = SavedTensor(nameof(SpectrogramBackward), savedState, 2, "window");
        var phase = SavedTensor(nameof(SpectrogramBackward), savedState, 3, "phase");
        int origLength = SavedInt(nameof(SpectrogramBackward), savedState, 4, "origLength");

        // Under create-graph: differentiate |STFT(x)| = sqrt(Re² + Im²) over the recorded linear analysis.
        if (CreatesGraph && SpectrogramBackwardCreateGraph(gradOutput, waveform, engine, grads, nFft, hopLength, window, origLength))
            return;

        var result = MagnitudeStftAdjoint(gradOutput, phase, nFft, hopLength, window, origLength, waveform._shape);
        DifferentiableOps.AccumulateGrad(grads, waveform, result, engine);
    }

    // The create-graph path of SpectrogramBackward, kept out of it so its first-order path allocates no closure.
    private static bool SpectrogramBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T> waveform,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int nFft,
            int hopLength,
            Tensor<T> window,
            int origLength)
        => TryCompositeBackward(gradOutput, new[] { waveform }, engine, grads, e =>
            {
                var re = RecordedStftPart(e, waveform, imaginary: false, nFft, hopLength, window, origLength);
                var im = RecordedStftPart(e, waveform, imaginary: true, nFft, hopLength, window, origLength);
                return RecordedComplexMagnitude(re, im);
            });

    /// <summary>
    /// Adjoint of <c>StftPhase</c>: maps a gradient shaped like the one-sided phase spectrogram
    /// back onto the waveform.
    /// </summary>
    /// <remarks>
    /// The mirror image of <see cref="SpectrogramBackward"/>. That one is handed the phase it did
    /// not return and needs it to rebuild the complex bins; this one is handed the magnitude for
    /// the same reason, and reads the phase straight off its own output.
    /// </remarks>
    internal static void StftPhaseBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var waveform = inputs[0];
        RequireSavedState(nameof(StftPhaseBackward), savedState, 5);
        int nFft = SavedInt(nameof(StftPhaseBackward), savedState, 0, "nFft");
        int hopLength = SavedInt(nameof(StftPhaseBackward), savedState, 1, "hopLength");
        var window = SavedTensor(nameof(StftPhaseBackward), savedState, 2, "window");
        var magnitude = SavedTensor(nameof(StftPhaseBackward), savedState, 3, "magnitude");
        int origLength = SavedInt(nameof(StftPhaseBackward), savedState, 4, "origLength");

        // Under create-graph: differentiate atan2(Im, Re) over the recorded linear analysis.
        if (CreatesGraph && StftPhaseBackwardCreateGraph(gradOutput, waveform, engine, grads, nFft, hopLength, window, origLength))
            return;

        var result = StftAnalysisAdjoint(
            gradOutput, magnitude, output, StftAdjointTarget.Phase,
            nFft, hopLength, window, origLength, waveform._shape);
        DifferentiableOps.AccumulateGrad(grads, waveform, result, engine);
    }

    // The create-graph path of StftPhaseBackward, kept out of it so its first-order path allocates no closure.
    private static bool StftPhaseBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T> waveform,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int nFft,
            int hopLength,
            Tensor<T> window,
            int origLength)
        => TryCompositeBackward(gradOutput, new[] { waveform }, engine, grads, e =>
            RecordedComplexPhase(
                RecordedStftPart(e, waveform, imaginary: false, nFft, hopLength, window, origLength),
                RecordedStftPart(e, waveform, imaginary: true, nFft, hopLength, window, origLength)));

    /// <summary>
    /// Adjoint of <c>RFFT</c>: maps a gradient shaped like the interleaved one-sided spectrum back
    /// onto the real input signal.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The forward zero-pads the signal to <c>nFft</c> and reports, for k = 0 .. nFft/2,
    /// <c>Re[k] = Σ_j x_j cos(2πkj/nFft)</c> and <c>Im[k] = -Σ_j x_j sin(2πkj/nFft)</c>, interleaved.
    /// Transposing that gives
    /// </para>
    /// <para>
    /// <c>dL/dx_j = Σ_k ( gRe[k] cos(2πkj/nFft) - gIm[k] sin(2πkj/nFft) )
    ///           = Re( Σ_k (gRe[k] + i·gIm[k]) e^(+2πik j/nFft) )</c>
    /// </para>
    /// <para>
    /// i.e. one unnormalized inverse transform of the interleaved gradient read as a complex
    /// sequence — no 1/nFft and no Hermitian doubling. This previously called <c>engine.IRFFT</c>,
    /// which applies both, making the gradient too small by roughly the bin count.
    /// </para>
    /// </remarks>
    internal static void RFFTAdjointBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var input = inputs[0];
        RequireSavedState(nameof(RFFTAdjointBackward), savedState, 2);
        int n = SavedInt(nameof(RFFTAdjointBackward), savedState, 0, "signalLength");
        int nFft = SavedInt(nameof(RFFTAdjointBackward), savedState, 1, "nFft");
        int numFreqs = nFft / 2 + 1;

        // Under create-graph: the transform is linear, so the adjoint of this adjoint is the transform itself.
        var rfftOutputShape = (int[])gradOutput._shape.Clone();
        if (CreatesGraph && RFFTAdjointBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, rfftOutputShape))
            return;

        // Device adjoint when the backward runs on the GPU engine. A compiled plan records this function from the
        // CPU base (GraphMode), so without this every compiled GPU step ran the transform on the host: a download,
        // a managed FFT per row, an upload (measured: ~26% of an LM's compiled step).
        if (engine.TryGet<AiDotNet.Tensors.Engines.DirectGpuTensorEngine>(out var gpuRfft)
            && gpuRfft.RfftAdjointGpu(gradOutput, n, nFft, input._shape) is { } deviceGrad)
        {
            DifferentiableOps.AccumulateGrad(grads, input, deviceGrad, engine);
            return;
        }

        if (typeof(T) == typeof(float) && TryRfftAdjointHostFloat(
                (Tensor<float>)(object)gradOutput, (Tensor<float>)(object)input, n, nFft, engine,
                (Dictionary<Tensor<float>, Tensor<float>>)(object)grads))
            return;

        var numOps = MathHelper.GetNumericOperations<T>();
        using var gradDataLease = gradOutput.LeaseReadMemory();
        var gradData = ReadOnlyKernelArray.Of(gradDataLease.Memory);
        int batchSize = gradOutput.Length / (numFreqs * 2);

        var result = new Tensor<T>(input._shape);
        using var resultDataLease = result.LeaseArray();
        var resultData = resultDataLease.Array;

        for (int b = 0; b < batchSize; b++)
        {
            int gOffset = b * numFreqs * 2;

            var cReal = new Vector<T>(nFft);
            var cImag = new Vector<T>(nFft);
            for (int k = 0; k < numFreqs; k++)
            {
                cReal[k] = gradData[gOffset + k * 2];
                cImag[k] = gradData[gOffset + k * 2 + 1];
            }
            for (int k = numFreqs; k < nFft; k++)
            {
                cReal[k] = numOps.Zero;
                cImag[k] = numOps.Zero;
            }

            var (re, _) = CpuEngine.UnnormalizedTransform<T>(cReal, cImag, inverse: true);

            int outOffset = b * n;
            for (int j = 0; j < n; j++) resultData[outOffset + j] = re[j];
        }

        DifferentiableOps.AccumulateGrad(grads, input, result, engine);
    }

    // The create-graph path of RFFTAdjointBackward, kept out of it so its first-order path allocates no closure.
    private static bool RFFTAdjointBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int[] rfftOutputShape)
        => TryLinearBackward("RFFTAdjointBackward", RFFTAdjointBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => ToShape(e, e.RFFT(w), rfftOutputShape));

    /// <summary>
    /// Adjoint of <c>IRFFT</c>: maps a gradient shaped like the reconstructed real signal back onto
    /// the interleaved one-sided spectrum.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The forward rebuilds a Hermitian full spectrum and inverse-transforms it with a 1/nFft, so
    /// each interior bin contributes twice while DC and Nyquist contribute once. Transposing:
    /// </para>
    /// <para>
    /// <c>gRe[k] = (c_k/nFft) · Re( Σ_j gy_j e^(-2πik j/nFft) )</c>,
    /// <c>gIm[k] = (c_k/nFft) · Im( Σ_j gy_j e^(-2πik j/nFft) )</c>,
    /// with <c>c_k = 1</c> for k = 0 and k = nFft/2, and <c>c_k = 2</c> otherwise.
    /// </para>
    /// <para>
    /// Note the Nyquist bin's imaginary part has no effect on the forward output (sin(πj) = 0), so
    /// its gradient is zero. This previously called <c>engine.RFFT</c>, which is the inverse rather
    /// than the transpose and also returns the wrong shape entirely.
    /// </para>
    /// </remarks>
    internal static void IRFFTAdjointBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var input = inputs[0];
        RequireSavedState(nameof(IRFFTAdjointBackward), savedState, 3);
        int numFreqs = SavedInt(nameof(IRFFTAdjointBackward), savedState, 0, "numFreqs");
        int nFft = SavedInt(nameof(IRFFTAdjointBackward), savedState, 1, "nFft");
        int outputLength = SavedInt(nameof(IRFFTAdjointBackward), savedState, 2, "outputLength");

        // Under create-graph: the inverse transform is linear, so the adjoint of this adjoint is the transform itself.
        var irfftOutputShape = (int[])gradOutput._shape.Clone();
        if (CreatesGraph && IRFFTAdjointBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, grads, outputLength, irfftOutputShape))
            return;

        // Device adjoint on the GPU engine (see RFFTAdjointBackward: the compiled plan records this CPU-path
        // function and replays it on the GPU engine).
        if (engine.TryGet<AiDotNet.Tensors.Engines.DirectGpuTensorEngine>(out var gpuIrfft)
            && gpuIrfft.IrfftAdjointGpu(gradOutput, numFreqs, nFft, outputLength, input._shape) is { } deviceGrad)
        {
            DifferentiableOps.AccumulateGrad(grads, input, deviceGrad, engine);
            return;
        }

        if (typeof(T) == typeof(float) && TryIrfftAdjointHostFloat(
                (Tensor<float>)(object)gradOutput, (Tensor<float>)(object)input, numFreqs, nFft, outputLength, engine,
                (Dictionary<Tensor<float>, Tensor<float>>)(object)grads))
            return;

        var numOps = MathHelper.GetNumericOperations<T>();
        using var gradDataLease = gradOutput.LeaseReadMemory();
        var gradData = ReadOnlyKernelArray.Of(gradDataLease.Memory);
        int batchSize = gradOutput.Length / outputLength;

        var result = new Tensor<T>(input._shape);
        using var resultDataLease = result.LeaseArray();
        var resultData = resultDataLease.Array;
        double invN = 1.0 / nFft;

        for (int b = 0; b < batchSize; b++)
        {
            int gOffset = b * outputLength;

            var yReal = new Vector<T>(nFft);
            var yImag = new Vector<T>(nFft);
            for (int j = 0; j < nFft; j++)
            {
                yReal[j] = j < outputLength ? gradData[gOffset + j] : numOps.Zero;
                yImag[j] = numOps.Zero;
            }

            var (re, im) = CpuEngine.UnnormalizedTransform<T>(yReal, yImag, inverse: false);

            int outOffset = b * numFreqs * 2;
            for (int k = 0; k < numFreqs; k++)
            {
                // A bin is self-conjugate when it is its own mirror, i.e. 2k = 0 (mod nFft): DC
                // always, and Nyquist only when nFft is even. Those contribute to the forward once
                // and their imaginary part not at all. Every other bin is mirrored, so it
                // contributes twice.
                //
                // Keying this on numFreqs - 1 instead was right only while nFft was necessarily
                // even. With an odd nFft there is no Nyquist bin, and the last reported bin is an
                // ordinary mirrored one -- it was being given half its weight and having a real
                // gradient discarded.
                bool selfConjugate = k == 0 || (nFft % 2 == 0 && k == nFft / 2);
                double scale = (selfConjugate ? 1.0 : 2.0) * invN;
                resultData[outOffset + k * 2] = numOps.FromDouble(numOps.ToDouble(re[k]) * scale);
                resultData[outOffset + k * 2 + 1] = selfConjugate
                    ? numOps.Zero
                    : numOps.FromDouble(numOps.ToDouble(im[k]) * scale);
            }
        }

        DifferentiableOps.AccumulateGrad(grads, input, result, engine);
    }

    // The create-graph path of IRFFTAdjointBackward, kept out of it so its first-order path allocates no closure.
    private static bool IRFFTAdjointBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            int outputLength,
            int[] irfftOutputShape)
        => TryLinearBackward("IRFFTAdjointBackward", IRFFTAdjointBackward, gradOutput, inputs, output, savedState, engine, grads,
            (e, w) => ToShape(e, e.IRFFT(w, outputLength), irfftOutputShape));

    [ThreadStatic] private static Complex<float>[]? t_fftAdjointRow;

    private static Complex<float>[] FftAdjointRow(int nFft)
    {
        var row = t_fftAdjointRow;
        if (row is null || row.Length != nFft) t_fftAdjointRow = row = new Complex<float>[nFft];
        return row;
    }

    /// <summary>
    /// Host float32 RFFT adjoint: per row, the one-sided gradient zero-padded to nFft, inverse-transformed
    /// (unnormalized) by the native FFT, real part kept -- the same operator as the generic loop below, which ran the
    /// legacy FFTCore (cos/sin per butterfly, two vectors allocated per row) serially over every row. Rows run in
    /// parallel with per-thread scratch. Power-of-two nFft only (the native kernel's fast path; the generic loop routes
    /// other lengths to Bluestein).
    /// </summary>
    private static bool TryRfftAdjointHostFloat(
        Tensor<float> gradOutput, Tensor<float> input, int n, int nFft, IEngine engine,
        Dictionary<Tensor<float>, Tensor<float>> grads)
    {
        if (engine.SupportsGpu || nFft < 2 || (nFft & (nFft - 1)) != 0 || !gradOutput.IsContiguous) return false;
        var g = gradOutput.GetCpuBackingForStridedRead(out int gOff);
        if (g is null) return false;
        int numFreqs = nFft / 2 + 1;
        int rows = gradOutput.Length / (numFreqs * 2);
        var result = new Tensor<float>(input._shape);
        var r = result.GetCpuBackingForContiguousWrite(out int rOff)!;
        Helpers.CpuParallelSettings.ParallelForOrSerial(0, rows, (long)rows * nFft * 8, b =>
        {
            var buf = FftAdjointRow(nFft);
            int go = gOff + b * numFreqs * 2;
            for (int k = 0; k < numFreqs; k++) buf[k] = new Complex<float>(g[go + 2 * k], g[go + 2 * k + 1]);
            for (int k = numFreqs; k < nFft; k++) buf[k] = default;
            CpuEngine.NativeFftFloatInPlace(buf, inverse: true);
            int ro = rOff + b * n;
            for (int j = 0; j < n; j++) r[ro + j] = buf[j].Real;
        }, deterministicSafe: true);
        DifferentiableOps.AccumulateGrad(grads, input, result, engine);
        return true;
    }

    /// <summary>
    /// Host float32 IRFFT adjoint: per row, the real gradient zero-padded to nFft, forward-transformed by the native FFT,
    /// each kept bin scaled by c_k/nFft (c_k = 1 for self-conjugate bins, whose imaginary gradient is 0, else 2). Same
    /// operator as the generic loop below; rows in parallel. Power-of-two nFft only.
    /// </summary>
    private static bool TryIrfftAdjointHostFloat(
        Tensor<float> gradOutput, Tensor<float> input, int numFreqs, int nFft, int outputLength, IEngine engine,
        Dictionary<Tensor<float>, Tensor<float>> grads)
    {
        if (engine.SupportsGpu || nFft < 2 || (nFft & (nFft - 1)) != 0 || !gradOutput.IsContiguous) return false;
        var g = gradOutput.GetCpuBackingForStridedRead(out int gOff);
        if (g is null) return false;
        int rows = gradOutput.Length / outputLength;
        var result = new Tensor<float>(input._shape);
        var r = result.GetCpuBackingForContiguousWrite(out int rOff)!;
        float invN = 1f / nFft;
        Helpers.CpuParallelSettings.ParallelForOrSerial(0, rows, (long)rows * nFft * 8, b =>
        {
            var buf = FftAdjointRow(nFft);
            int go = gOff + b * outputLength;
            int copy = Math.Min(outputLength, nFft);
            for (int j = 0; j < copy; j++) buf[j] = new Complex<float>(g[go + j], 0f);
            for (int j = copy; j < nFft; j++) buf[j] = default;
            CpuEngine.NativeFftFloatInPlace(buf, inverse: false);
            int ro = rOff + b * numFreqs * 2;
            for (int k = 0; k < numFreqs; k++)
            {
                bool selfConjugate = k == 0 || (nFft % 2 == 0 && k == nFft / 2);
                float scale = (selfConjugate ? 1f : 2f) * invN;
                r[ro + 2 * k] = buf[k].Real * scale;
                r[ro + 2 * k + 1] = selfConjugate ? 0f : buf[k].Imaginary * scale;
            }
        }, deterministicSafe: true);
        DifferentiableOps.AccumulateGrad(grads, input, result, engine);
        return true;
    }

    /// <summary>
    /// Validates a backward's savedState arity before any positional access.
    /// </summary>
    /// <remarks>
    /// The recorder and the backward agree on slot layout only by convention. Without these guards
    /// a drift between them surfaces late as an <see cref="InvalidCastException"/> or
    /// <see cref="IndexOutOfRangeException"/> from deep inside a gradient computation — or worse,
    /// two same-shaped tensors swapped between slots produce a silently wrong gradient with no
    /// exception at all. Failing at the boundary with the op and slot named is strictly better.
    /// </remarks>
    private static void RequireSavedState(string op, object[] savedState, int expected)
    {
        if (savedState is null)
            throw new ArgumentNullException(nameof(savedState), $"{op}: savedState is null; expected {expected} entries.");
        if (savedState.Length != expected)
            throw new ArgumentException(
                $"{op}: savedState has {savedState.Length} entries, expected {expected}. " +
                "The recorder and this backward have drifted out of sync.", nameof(savedState));
    }

    private static int SavedInt(string op, object[] savedState, int slot, string name) =>
        savedState[slot] is int v
            ? v
            : throw new ArgumentException(
                $"{op}: savedState[{slot}] ({name}) is {Describe(savedState[slot])}, expected int.", nameof(savedState));

    private static bool SavedBool(string op, object[] savedState, int slot, string name) =>
        savedState[slot] is bool v
            ? v
            : throw new ArgumentException(
                $"{op}: savedState[{slot}] ({name}) is {Describe(savedState[slot])}, expected bool.", nameof(savedState));

    /// <summary>Reads an <c>int[]</c> savedState slot, naming it on mismatch.</summary>
    private static int[] SavedIntArray(string op, object[] savedState, int slot, string name) =>
        savedState[slot] is int[] v
            ? v
            : throw new ArgumentException(
                $"{op}: savedState[{slot}] ({name}) is {Describe(savedState[slot])}, expected int[].",
                nameof(savedState));

    private static Tensor<T> SavedTensor(string op, object[] savedState, int slot, string name) =>
        savedState[slot] is Tensor<T> v
            ? v
            : throw new ArgumentException(
                $"{op}: savedState[{slot}] ({name}) is {Describe(savedState[slot])}, expected Tensor<{typeof(T).Name}>.",
                nameof(savedState));

    private static string Describe(object? o) => o is null ? "null" : o.GetType().Name;

    /// <summary>
    /// Adjoint of <c>ISTFT</c>: maps a gradient shaped like the reconstructed waveform back onto
    /// the magnitude and phase spectrograms it was synthesised from.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The forward is four stages, and this transposes each in reverse. Writing <c>w</c> for the
    /// window, <c>s(f)</c> for the write offset of frame <c>f</c>, and
    /// <c>W[j] = sum_f w[j - s(f)]^2</c> for the window-sum envelope:
    /// </para>
    /// <list type="number">
    /// <item><description>
    /// <b>Normalisation.</b> <c>y[j] = a[j] / W[j]</c> where the envelope exceeds 1e-8. <c>W</c>
    /// depends only on the geometry, never on magnitude or phase, so its transpose is the same
    /// division applied to the incoming gradient, under the same 1e-8 guard. Dropping that guard
    /// would make the adjoint disagree with the forward exactly where the forward declined to
    /// divide.
    /// </description></item>
    /// <item><description>
    /// <b>Windowed overlap-add.</b> <c>a[s(f) + i] += w[i] * z_f[i] / nFft</c>, summed over frames
    /// and skipping out-of-range writes. The transpose of a scatter-add is a gather:
    /// <c>gz_f[i] = w[i] * gy[s(f) + i] / nFft</c>, and zero wherever the forward wrote nothing.
    /// </description></item>
    /// <item><description>
    /// <b>Inverse DFT, real part.</b> <c>z_f[i] = Re( sum_k C[k] exp(+2*pi*I*k*i/nFft) )</c>. The
    /// transpose of an unnormalised inverse transform is an unnormalised FORWARD one, so
    /// <c>gCRe[k] = sum_i gz_f[i] cos(2*pi*k*i/nFft)</c> and
    /// <c>gCIm[k] = -sum_i gz_f[i] sin(2*pi*k*i/nFft)</c>, which are exactly the real and
    /// imaginary parts of <c>FFT(gz_f)</c>.
    /// </description></item>
    /// <item><description>
    /// <b>Hermitian extension and the polar map.</b> The forward copied every bin with
    /// <c>2k &lt; nFft</c> to <c>nFft-k</c> with the imaginary part negated, so each of those bins
    /// receives two contributions while DC - and Nyquist, when <c>nFft</c> is even - receives one.
    /// Then <c>C[k] = m exp(I*p)</c> gives <c>dL/dm = gCRe cos(p) + gCIm sin(p)</c> and
    /// <c>dL/dp = m * (gCIm cos(p) - gCRe sin(p))</c>.
    /// </description></item>
    /// </list>
    /// <para>
    /// This is the transpose of SYNTHESIS, which is a different operator from the analysis adjoint
    /// in <see cref="MagnitudeStftAdjoint"/>: that one maps a spectrogram gradient onto a waveform,
    /// this one maps a waveform gradient onto a spectrogram. The registry note on ISTFT records why
    /// the two must not be substituted for one another.
    /// </para>
    /// <para>
    /// The window is treated as a constant, as it is everywhere else in this file. It is a fixed
    /// analysis choice rather than a learned parameter.
    /// </para>
    /// </remarks>
    internal static void IstftBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var magnitude = inputs[0];
        var phase = inputs[1];

        RequireSavedState(nameof(IstftBackward), savedState, 5);
        int nFft = SavedInt(nameof(IstftBackward), savedState, 0, "nFft");
        int hopLength = SavedInt(nameof(IstftBackward), savedState, 1, "hopLength");
        var window = SavedTensor(nameof(IstftBackward), savedState, 2, "window");
        bool center = SavedBool(nameof(IstftBackward), savedState, 3, "center");
        int outputLength = SavedInt(nameof(IstftBackward), savedState, 4, "outputLength");

        if (CreatesGraph)
        {
            if (IsConstantSynthesisPhase(phase))
            {
                if (!DifferentiableOps.IsGradientRequired(magnitude)) return;
                // A call IstftComposite made with a constant phase: linear in the magnitude, so its gradient is the
                // kernel's magnitude gradient recorded with the synthesis itself as the adjoint; the phase has none.
                var connected = CreatesGraph ? IstftBackwardCreateGraph(gradOutput, inputs, output, savedState, engine, phase, nFft, hopLength, window, center, outputLength) : KernelGrads(IstftBackward, gradOutput, inputs, output, savedState, engine)[0]
                          ?? throw new InvalidOperationException("IstftBackward gave the magnitude no gradient.");
                DifferentiableOps.AccumulateGrad(grads, magnitude, connected, engine);
                return;
            }
            if (CreatesGraph && IstftBackwardCreateGraph2(gradOutput, inputs, engine, grads, magnitude, phase, nFft, hopLength, window, center, outputLength))
                return;
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        int numFreqs = magnitude._shape[^2];
        int numFrames = magnitude._shape[^1];
        int batchSize = magnitude.Length / (numFreqs * numFrames);

        using var gradDataLease = gradOutput.LeaseReadMemory();
        var gradData = ReadOnlyKernelArray.Of(gradDataLease.Memory);
        using var magDataLease = magnitude.LeaseReadMemory();
        var magData = ReadOnlyKernelArray.Of(magDataLease.Memory);
        using var phaseDataLease = phase.LeaseReadMemory();
        var phaseData = ReadOnlyKernelArray.Of(phaseDataLease.Memory);
        using var windowDataLease = window.LeaseReadMemory();
        var windowData = ReadOnlyKernelArray.Of(windowDataLease.Memory);

        var gradMagnitude = new Tensor<T>(magnitude._shape);
        var gradPhase = new Tensor<T>(magnitude._shape);
        using var gradMagnitudeDataLease = gradMagnitude.LeaseArray();
        var gradMagnitudeData = gradMagnitudeDataLease.Array;
        using var gradPhaseDataLease = gradPhase.LeaseArray();
        var gradPhaseData = gradPhaseDataLease.Array;

        var windowSum = new double[outputLength];
        var normalisedGrad = new double[outputLength];

        // Hoisted for the reason MagnitudeStftAdjoint hoists its pair: one allocation per
        // (batch, frame) would churn thousands of short-lived vectors on long audio. Every element
        // is rewritten below before it is read, so nothing carries over between frames.
        var frameGradReal = new Vector<T>(nFft);
        var frameGradImag = new Vector<T>(nFft);

        for (int b = 0; b < batchSize; b++)
        {
            int specOffset = b * numFreqs * numFrames;
            int outOffset = b * outputLength;

            Array.Clear(windowSum, 0, windowSum.Length);
            for (int frame = 0; frame < numFrames; frame++)
            {
                int writeStart = center ? (frame * hopLength) - (nFft / 2) : frame * hopLength;
                for (int i = 0; i < nFft; i++)
                {
                    int outIdx = writeStart + i;
                    if (outIdx >= 0 && outIdx < outputLength)
                    {
                        double w = numOps.ToDouble(windowData[i]);
                        windowSum[outIdx] += w * w;
                    }
                }
            }

            for (int i = 0; i < outputLength; i++)
            {
                double g = numOps.ToDouble(gradData[outOffset + i]);
                normalisedGrad[i] = windowSum[i] > 1e-8 ? g / windowSum[i] : g;
            }

            for (int frame = 0; frame < numFrames; frame++)
            {
                int writeStart = center ? (frame * hopLength) - (nFft / 2) : frame * hopLength;

                for (int i = 0; i < nFft; i++)
                {
                    int outIdx = writeStart + i;
                    double contribution = outIdx >= 0 && outIdx < outputLength
                        ? normalisedGrad[outIdx] * numOps.ToDouble(windowData[i]) / nFft
                        : 0.0;
                    frameGradReal[i] = numOps.FromDouble(contribution);
                    frameGradImag[i] = numOps.Zero;
                }

                var (adjointReal, adjointImag) =
                    CpuEngine.UnnormalizedTransform<T>(frameGradReal, frameGradImag, inverse: false);

                for (int k = 0; k < numFreqs; k++)
                {
                    double gradReal = numOps.ToDouble(adjointReal[k]);
                    double gradImag = numOps.ToDouble(adjointImag[k]);

                    // Same bound as the forward mirror, for the same reason: 2k < nFft rather than
                    // k < numFreqs - 1, which differ exactly when nFft is odd. The fold has to track
                    // whatever the forward copies or this stops being its transpose.
                    if (k >= 1 && (k * 2) < nFft)
                    {
                        gradReal += numOps.ToDouble(adjointReal[nFft - k]);
                        gradImag -= numOps.ToDouble(adjointImag[nFft - k]);
                    }

                    int idx = specOffset + (k * numFrames) + frame;
                    double magnitudeValue = numOps.ToDouble(magData[idx]);
                    double phaseValue = numOps.ToDouble(phaseData[idx]);
                    double cosPhase = Math.Cos(phaseValue);
                    double sinPhase = Math.Sin(phaseValue);

                    gradMagnitudeData[idx] = numOps.FromDouble((gradReal * cosPhase) + (gradImag * sinPhase));
                    gradPhaseData[idx] = numOps.FromDouble(
                        magnitudeValue * ((gradImag * cosPhase) - (gradReal * sinPhase)));
                }
            }
        }

        DifferentiableOps.AccumulateGrad(grads, magnitude, gradMagnitude, engine);
        DifferentiableOps.AccumulateGrad(grads, phase, gradPhase, engine);
    }

    // The create-graph path of IstftBackward, kept out of it so its first-order path allocates no closure.
    private static Tensor<T> IstftBackwardCreateGraph(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            Tensor<T> output,
            object[] savedState,
            IEngine engine,
            Tensor<T> phase,
            int nFft,
            int hopLength,
            Tensor<T> window,
            bool center,
            int outputLength)
        => LinearGrad("IstftBackward", gradOutput,
            () => KernelGrads(IstftBackward, gradOutput, inputs, output, savedState, engine)[0]
                  ?? throw new InvalidOperationException("IstftBackward gave the magnitude no gradient."),
            (e, w) => e.ISTFT(w, phase, nFft, hopLength, window, center, outputLength));

    // The create-graph path of IstftBackward, kept out of it so its first-order path allocates no closure.
    private static bool IstftBackwardCreateGraph2(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T> magnitude,
            Tensor<T> phase,
            int nFft,
            int hopLength,
            Tensor<T> window,
            bool center,
            int outputLength)
        => TryCompositeBackward(gradOutput, inputs, engine, grads,
            e => IstftComposite(e, magnitude, phase, nFft, hopLength, window, center, outputLength));

    /// <summary>
    /// Adjoint of <c>mag = |STFT(x)|</c> with <c>center: true</c>: maps a gradient shaped like
    /// the one-sided magnitude spectrogram back onto the waveform.
    /// </summary>
    /// <remarks>
    /// Shared by <see cref="SpectrogramBackward"/> and <see cref="MelSpectrogramBackward"/> —
    /// the mel path only differs in how it converts its own gradient into a magnitude gradient
    /// before this point. See SpectrogramBackward's remarks for the derivation and for why this
    /// is deliberately not ISTFT.
    /// </remarks>
    private static Tensor<T> MagnitudeStftAdjoint(
        Tensor<T> gradMagnitude, Tensor<T> phase, int nFft, int hopLength,
        Tensor<T> window, int origLength, int[] waveformShape) =>
        StftAnalysisAdjoint(
            gradMagnitude, magnitude: null, phase, StftAdjointTarget.Magnitude,
            nFft, hopLength, window, origLength, waveformShape);

    /// <summary>
    /// Below which magnitude the phase gradient is taken to be zero.
    /// </summary>
    /// <remarks>
    /// The phase derivative carries a <c>1/|C|</c> factor, so it is unbounded as the bin empties -
    /// and at exactly zero the phase is not merely steep but undefined, which is why the forward
    /// reports <c>atan2(0, 0) == 0</c> there. Returning zero keeps the adjoint finite. The
    /// alternative, letting an infinity through, would poison every sample of the waveform gradient
    /// via the inverse transform, turning one silent bin into an entirely NaN gradient.
    /// </remarks>
    private const double PhaseGradientMagnitudeFloor = 1e-12;

    /// <summary>
    /// Shared adjoint of a one-sided STFT analysis, centred or not: maps a gradient shaped like the
    /// spectrogram back onto the waveform, for either reported output, and, when
    /// <paramref name="windowGradient"/> is given, accumulates the window's gradient into it.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Everything after the per-bin seed is common to both targets - the unnormalised inverse
    /// transform, the windowing, the overlap-add onto the padded signal, and the adjoint of the
    /// reflection padding. Only the coefficients differ, because only the outer function differs:
    /// </para>
    /// <list type="bullet">
    /// <item><description>
    /// <b>Magnitude.</b> <c>d|C|/dRe = cos(p)</c> and <c>d|C|/dIm = sin(p)</c>, so the seed is
    /// <c>g e^(i p)</c>.
    /// </description></item>
    /// <item><description>
    /// <b>Phase.</b> <c>dp/dRe = -Im/|C|^2 = -sin(p)/|C|</c> and
    /// <c>dp/dIm = Re/|C|^2 = cos(p)/|C|</c>, so the seed is <c>(g/|C|) i e^(i p)</c> - the same
    /// direction rotated a quarter turn and scaled by the reciprocal magnitude. That reciprocal is
    /// the only reason <paramref name="magnitude"/> is needed, and the only reason this target has
    /// a floor.
    /// </description></item>
    /// </list>
    /// </remarks>
    private static Tensor<T> StftAnalysisAdjoint(
        Tensor<T> gradient, Tensor<T>? magnitude, Tensor<T> phase, StftAdjointTarget target,
        int nFft, int hopLength, Tensor<T> window, int origLength, int[] waveformShape, bool center = true,
        Tensor<T>? windowGradientSignal = null, double[]? windowGradient = null)
    {
        var gradMagnitude = gradient;
        var numOps = MathHelper.GetNumericOperations<T>();
        int numFreqs = nFft / 2 + 1;
        int numFrames = gradMagnitude._shape[^1];
        // center: true analysed the reflection-padded signal; center: false the signal itself, so there is nothing
        // to fold back and the overlap-add lands on the waveform directly.
        int padAmount = center ? nFft / 2 : 0;
        int paddedLength = origLength + 2 * padAmount;
        int batchSize = gradMagnitude.Length / (numFreqs * numFrames);

        using var gradDataLease = gradMagnitude.LeaseReadMemory();
        var gradData = ReadOnlyKernelArray.Of(gradDataLease.Memory);
        using var phaseDataLease = phase.LeaseReadMemory();
        var phaseData = ReadOnlyKernelArray.Of(phaseDataLease.Memory);
        using var windowDataLease = window.LeaseReadMemory();
        var windowData = ReadOnlyKernelArray.Of(windowDataLease.Memory);
        // Bound once, non-nullable, so the inner loop needs no null handling and no suppression.
        // Empty for the magnitude target, which never indexes it.
        var magnitudeData = Array.Empty<T>();
        if (target == StftAdjointTarget.Phase)
        {
            if (magnitude is null)
            {
                throw new ArgumentNullException(
                    nameof(magnitude),
                    "StftAnalysisAdjoint: the phase adjoint needs the magnitudes, whose reciprocal scales every bin.");
            }

            magnitudeData = ReadOnlyKernelArray.Of(magnitude.ReadFlattened());
        }

        var result = new Tensor<T>(waveformShape);
        using var resultDataLease = result.LeaseArray();
        var resultData = resultDataLease.Array;
        var padded = new double[paddedLength];
        // The window gradient reads the analysed (padded) signal: dL/dw[i] = Σ_frames dL/df[i] · xPadded[start + i].
        double[] analysed = windowGradient is null ? Array.Empty<double>() : new double[paddedLength];
        double[] signal = windowGradient is not null && windowGradientSignal is not null
            ? SignalAsDoubles(windowGradientSignal)
            : Array.Empty<double>();

        // Hoisted out of the frame loop: one pair per (batch, frame) would churn thousands of
        // short-lived vectors on long audio. Reused across frames, and fully rewritten each
        // frame — bins [0, numFreqs) are assigned below and the tail above numFreqs must stay
        // zero for the one-sided inverse sum to be correct, so both are set explicitly rather
        // than relying on the previous frame's contents.
        var cReal = new Vector<T>(nFft);
        var cImag = new Vector<T>(nFft);

        for (int b = 0; b < batchSize; b++)
        {
            Array.Clear(padded, 0, padded.Length);
            if (windowGradient is not null) FillAnalysedSignal(signal, b, origLength, padAmount, analysed);
            int specOffset = b * numFreqs * numFrames;

            for (int frame = 0; frame < numFrames; frame++)
            {
                for (int k = numFreqs; k < nFft; k++)
                {
                    cReal[k] = numOps.Zero;
                    cImag[k] = numOps.Zero;
                }

                // Seed the reported one-sided bins. See the remarks for the two coefficient forms.
                for (int k = 0; k < numFreqs; k++)
                {
                    int binIndex = specOffset + (k * numFrames) + frame;
                    double g = numOps.ToDouble(gradData[binIndex]);
                    double ph = numOps.ToDouble(phaseData[binIndex]);
                    double cosPhase = Math.Cos(ph);
                    double sinPhase = Math.Sin(ph);

                    double seedReal;
                    double seedImag;
                    if (target == StftAdjointTarget.Magnitude)
                    {
                        seedReal = g * cosPhase;
                        seedImag = g * sinPhase;
                    }
                    else
                    {
                        // DC and the even-length Nyquist bin are real for a real frame: their phase is 0 or π,
                        // piecewise constant, so its gradient is exactly zero. Seeding them from the stored phase
                        // would turn the rounding of a stored π (sin ≠ 0) into a gradient scaled by 1/|C|.
                        double binMagnitude = numOps.ToDouble(magnitudeData[binIndex]);
                        bool realBin = k == 0 || 2 * k == nFft;
                        double reciprocal = !realBin && binMagnitude > PhaseGradientMagnitudeFloor
                            ? g / binMagnitude
                            : 0.0;
                        seedReal = -reciprocal * sinPhase;
                        seedImag = reciprocal * cosPhase;
                    }

                    cReal[k] = numOps.FromDouble(seedReal);
                    cImag[k] = numOps.FromDouble(seedImag);
                }

                // Unnormalized inverse transform: FFTCore only flips the twiddle sign, so this
                // is exactly Σ_k c[k] e^(+2πik i/N) with no 1/N applied.
                var (frameGrad, _) = CpuEngine.UnnormalizedTransform<T>(cReal, cImag, inverse: true);

                int start = frame * hopLength;
                for (int i = 0; i < nFft; i++)
                {
                    double frameGradient = numOps.ToDouble(frameGrad[i]);
                    padded[start + i] += frameGradient * numOps.ToDouble(windowData[i]);
                    if (windowGradient is not null) windowGradient[i] += frameGradient * analysed[start + i];
                }
            }

            // Adjoint of the reflection padding: every padded sample was a copy of a real
            // sample, so its gradient folds back onto that sample.
            int outOffset = b * origLength;
            for (int i = 0; i < origLength; i++)
                resultData[outOffset + i] = numOps.FromDouble(padded[padAmount + i]);

            for (int i = 0; i < padAmount; i++)
            {
                // Forward: paddedData[i] = inputData[padAmount - i]
                int src = padAmount - i;
                if (src >= 0 && src < origLength)
                    resultData[outOffset + src] = numOps.Add(
                        resultData[outOffset + src], numOps.FromDouble(padded[i]));

                // Forward: paddedData[padAmount + origLength + i] = inputData[origLength - 2 - i]
                int srcEnd = origLength - 2 - i;
                if (srcEnd >= 0 && srcEnd < origLength)
                    resultData[outOffset + srcEnd] = numOps.Add(
                        resultData[outOffset + srcEnd],
                        numOps.FromDouble(padded[padAmount + origLength + i]));
            }
        }

        return result;
    }

    /// <summary>
    /// MelSpectrogram backward.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The forward is <c>mel[m,t] = Σ_f W[m,f] · mag[f,t]²</c>, optionally followed by
    /// <c>db = max(10·log10(max(mel, 1e-10)), -80)</c>. Chaining the three stages:
    /// </para>
    /// <list type="number">
    /// <item>dB stage: <c>d(db)/d(mel) = 10 / (mel · ln 10)</c>, and zero wherever either clamp
    /// was active (mel at or below the epsilon floor, or db at the -80 floor) — a clamped output
    /// is locally constant, so no gradient flows.</item>
    /// <item>filterbank + square: <c>dL/dmag[f,t] = Σ_m g[m,t] · W[m,f] · 2·mag[f,t]</c>.</item>
    /// <item>magnitude to waveform: the shared STFT adjoint.</item>
    /// </list>
    /// <para>
    /// This op was previously listed in OpRegistry.NonDifferentiableOps, so every mel-based
    /// objective (vocoder, TTS) silently received no gradient at all.
    /// </para>
    /// </remarks>
    internal static void MelSpectrogramBackward(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var waveform = inputs[0];
        const string Op = nameof(MelSpectrogramBackward);
        RequireSavedState(Op, savedState, 10);
        int nFft = SavedInt(Op, savedState, 0, "nFft");
        int hopLength = SavedInt(Op, savedState, 1, "hopLength");
        var window = SavedTensor(Op, savedState, 2, "window");
        var phase = SavedTensor(Op, savedState, 3, "phase");
        int origLength = SavedInt(Op, savedState, 4, "origLength");
        var magnitude = SavedTensor(Op, savedState, 5, "magnitude");
        var melFilterbank = SavedTensor(Op, savedState, 6, "melFilterbank");
        int nMels = SavedInt(Op, savedState, 7, "nMels");
        bool powerToDb = SavedBool(Op, savedState, 8, "powerToDb");
        var linearMel = SavedTensor(Op, savedState, 9, "linearMel");   // pre-dB mel, for the log derivative

        var numOps = MathHelper.GetNumericOperations<T>();
        int numFreqs = nFft / 2 + 1;
        int numFrames = magnitude._shape[^1];
        int batchSize = magnitude.Length / (numFreqs * numFrames);

        using var gradDataLease = gradOutput.LeaseReadMemory();
        var gradData = ReadOnlyKernelArray.Of(gradDataLease.Memory);
        using var magDataLease = magnitude.LeaseReadMemory();
        var magData = ReadOnlyKernelArray.Of(magDataLease.Memory);
        using var filterDataLease = melFilterbank.LeaseReadMemory();
        var filterData = ReadOnlyKernelArray.Of(filterDataLease.Memory);
        using var linearMelDataLease = linearMel.LeaseReadMemory();
        var linearMelData = ReadOnlyKernelArray.Of(linearMelDataLease.Memory);

        // Stage 1: undo the dB conversion, in place on a copy of the incoming gradient.
        var gMel = new double[gradOutput.Length];
        // Shared with CpuEngine.MelSpectrogram — see MelSpectrogramConstants for why these must
        // not be redeclared per call site.
        const double epsilonD = Audio.MelSpectrogramConstants.PowerFloor;
        const double minDbD = Audio.MelSpectrogramConstants.MinDb;
        double invLn10 = 1.0 / Math.Log(10.0);
        for (int i = 0; i < gMel.Length; i++)
        {
            double g = numOps.ToDouble(gradData[i]);
            if (!powerToDb)
            {
                gMel[i] = g;
                continue;
            }

            double linear = numOps.ToDouble(linearMelData[i]);
            double clamped = Math.Max(linear, epsilonD);
            double db = 10.0 * Math.Log10(clamped);
            // Either clamp saturating means the output is locally constant.
            gMel[i] = (linear <= epsilonD || db <= minDbD)
                ? 0.0
                : g * 10.0 * invLn10 / clamped;
        }

        // Stage 2: through the mel filterbank and the magnitude-squared.
        //
        // Parallelized over the flattened (batch, frequency) rows rather than left as a triple
        // scalar loop. Each output element still accumulates sequentially over m, so the result
        // is bit-identical to the serial version — the parallelism is purely over disjoint
        // output rows, which is what keeps this deterministic. Expressing it as a TensorMatMul
        // would also work but would reassociate the sum over m and change the low bits.
        var gradMag = new Tensor<T>(magnitude._shape);
        using var gradMagDataLease = gradMag.LeaseArray();
        var gradMagData = gradMagDataLease.Array;
        int rows = batchSize * numFreqs;
        Helpers.CpuParallelSettings.ParallelForOrSerial(0, rows, (long)rows * numFrames * nMels, row =>
        {
            int b = row / numFreqs;
            int f = row - b * numFreqs;
            int magOffset = b * numFreqs * numFrames;
            int melOffset = b * nMels * numFrames;

            for (int t = 0; t < numFrames; t++)
            {
                double acc = 0.0;
                for (int m = 0; m < nMels; m++)
                    acc += gMel[melOffset + m * numFrames + t]
                         * numOps.ToDouble(filterData[m * numFreqs + f]);

                double mag = numOps.ToDouble(magData[magOffset + f * numFrames + t]);
                gradMagData[magOffset + f * numFrames + t] = numOps.FromDouble(acc * 2.0 * mag);
            }
        });

        // Stage 3: magnitude gradient back onto the waveform.
        var result = MagnitudeStftAdjoint(gradMag, phase, nFft, hopLength, window, origLength, waveform._shape);
        DifferentiableOps.AccumulateGrad(grads, waveform, result, engine);
    }
}
