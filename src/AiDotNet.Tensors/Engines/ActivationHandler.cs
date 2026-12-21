using System;
using System.Buffers;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Base class for fused activation handlers. Each activation type is a separate
/// implementation — adding new activations requires only a new class and one
/// registration line (Open/Closed Principle).
/// </summary>
internal abstract class ActivationHandler
{
    /// <summary>Applies this activation, returning a new tensor.</summary>
    public abstract Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input);

    /// <summary>
    /// Applies this activation in-place on the tensor.
    /// Default implementation allocates + copies back. Override for true in-place.
    /// </summary>
    public virtual void ApplyInPlace<T>(CpuEngine engine, Tensor<T> input)
    {
        var result = Apply(engine, input);
        using var resultKeep1 = new KeepAliveScope(result);
        using var inputKeep1 = new KeepAliveScope(input);
        result.AsSpanUnmarked().CopyTo(input.AsWritableSpanUnmarked());
    }

    /// <summary>
    /// Computes the backward pass: gradOutput * activation'(input).
    /// <paramref name="input"/> is the pre-activation tensor (before activation was applied).
    /// Activations that only need post-activation (Sigmoid, Tanh) can compute it
    /// from the pre-activation input, or override to accept it via other means.
    /// </summary>
    public abstract Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input);

    // #506 review: parametric-activation overloads. Most activations are
    // non-parametric and ignore FusedActivationParams (the default bodies below
    // forward to the no-param versions); the parametric handlers (ELU / CELU /
    // ThresholdedReLU / ScaledTanh / RReLU / ISRU / SQRBF via PointwiseFused, and
    // PReLU) override these so the fused forward AND backward honor a caller-supplied
    // slope/alpha/theta instead of the canonical default.

    /// <summary>Apply with explicit parametric settings. Default ignores them.</summary>
    public virtual Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input, FusedActivationParams? activationParams)
        => Apply(engine, input);

    /// <summary>Apply in-place with explicit parametric settings. Default ignores them.</summary>
    public virtual void ApplyInPlace<T>(CpuEngine engine, Tensor<T> input, FusedActivationParams? activationParams)
    {
        // No parameters: the handler's own in-place form, a true in-place kernel where it has one. This overload used
        // to allocate a new activated tensor and copy it back for every activation, ReLU included.
        if (activationParams is null)
        {
            ApplyInPlace(engine, input);
            return;
        }
        var result = Apply(engine, input, activationParams);
        using var resultKeep2 = new KeepAliveScope(result);
        using var inputKeep2 = new KeepAliveScope(input);
        result.AsSpanUnmarked().CopyTo(input.AsWritableSpanUnmarked());
    }

    /// <summary>Backward with explicit parametric settings. Default ignores them.</summary>
    public virtual Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input, FusedActivationParams? activationParams)
        => ApplyBackward(engine, gradOutput, input);
}

/// <summary>
/// Registry mapping <see cref="FusedActivationType"/> to <see cref="ActivationHandler"/>.
/// To add a new activation: create a handler class and add one entry here.
/// No existing code needs to be modified.
/// </summary>
internal static class ActivationRegistry
{
    private static readonly ConcurrentDictionary<FusedActivationType, ActivationHandler> _handlers = new(
        new[]
        {
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.ReLU, new ReLUActivationHandler()),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.GELU, new GELUActivationHandler()),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.Sigmoid, new SigmoidActivationHandler()),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.Tanh, new TanhActivationHandler()),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.LeakyReLU, new LeakyReLUActivationHandler()),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.Swish, new SwishActivationHandler()),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.Softmax, new SoftmaxActivationHandler()),

            // #499: backward handlers for every remaining FusedActivationType so the
            // fused-linear backward pass never throws "No handler registered". Pointwise
            // activations reuse the canonical fused forward delegate + its exact analytic
            // derivative (CpuFusedOperations.GetXxxActivation[Derivative]); row-wise /
            // Jacobian families reuse the engine's dedicated backward kernels.
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.ELU, new PointwiseFusedActivationHandler(FusedActivationType.ELU)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.SELU, new PointwiseFusedActivationHandler(FusedActivationType.SELU)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.Softplus, new PointwiseFusedActivationHandler(FusedActivationType.Softplus)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.Mish, new PointwiseFusedActivationHandler(FusedActivationType.Mish)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.HardSwish, new PointwiseFusedActivationHandler(FusedActivationType.HardSwish)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.HardSigmoid, new PointwiseFusedActivationHandler(FusedActivationType.HardSigmoid)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.HardTanh, new PointwiseFusedActivationHandler(FusedActivationType.HardTanh)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.ReLU6, new PointwiseFusedActivationHandler(FusedActivationType.ReLU6)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.SoftSign, new PointwiseFusedActivationHandler(FusedActivationType.SoftSign)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.CELU, new PointwiseFusedActivationHandler(FusedActivationType.CELU)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.ThresholdedReLU, new PointwiseFusedActivationHandler(FusedActivationType.ThresholdedReLU)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.ScaledTanh, new PointwiseFusedActivationHandler(FusedActivationType.ScaledTanh)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.RReLU, new PointwiseFusedActivationHandler(FusedActivationType.RReLU)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.Sign, new PointwiseFusedActivationHandler(FusedActivationType.Sign)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.BentIdentity, new PointwiseFusedActivationHandler(FusedActivationType.BentIdentity)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.Gaussian, new PointwiseFusedActivationHandler(FusedActivationType.Gaussian)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.LiSHT, new PointwiseFusedActivationHandler(FusedActivationType.LiSHT)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.ISRU, new PointwiseFusedActivationHandler(FusedActivationType.ISRU)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.SQRBF, new PointwiseFusedActivationHandler(FusedActivationType.SQRBF)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.BinarySpiking, new PointwiseFusedActivationHandler(FusedActivationType.BinarySpiking)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.PReLU, new PReLUFusedActivationHandler()),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.Softmin, new SoftminActivationHandler()),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.LogSoftmax, new LogSoftmaxActivationHandler(negate: false)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.LogSoftmin, new LogSoftmaxActivationHandler(negate: true)),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.SphericalSoftmax, new SphericalSoftmaxActivationHandler()),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.TaylorSoftmax, new TaylorSoftmaxActivationHandler()),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.GumbelSoftmax, new GumbelSoftmaxActivationHandler()),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.Sparsemax, new SparsemaxActivationHandler()),
            new KeyValuePair<FusedActivationType, ActivationHandler>(FusedActivationType.Squash, new SquashActivationHandler()),
        });

    /// <summary>Gets the handler for a given activation type, or null for None.</summary>
    public static ActivationHandler? Get(FusedActivationType activation)
    {
        if (activation == FusedActivationType.None)
            return null;
        if (_handlers.TryGetValue(activation, out var handler))
            return handler;
        throw new ArgumentException($"No handler registered for activation type: {activation}");
    }

    /// <summary>Register a new activation handler at runtime (for extensibility).</summary>
    public static void Register(FusedActivationType type, ActivationHandler handler)
    {
        _handlers[type] = handler;
    }

    /// <summary>
    /// Maps a FusedActivationType to its corresponding fused LazyNodeType.
    /// OCP-compliant: add new mappings here when registering new activations.
    /// </summary>
    private static readonly ConcurrentDictionary<FusedActivationType, Compilation.LazyNodeType> _lazyNodeMap = new(
        new[]
        {
            new KeyValuePair<FusedActivationType, Compilation.LazyNodeType>(FusedActivationType.ReLU, Compilation.LazyNodeType.FusedLinearReLU),
            new KeyValuePair<FusedActivationType, Compilation.LazyNodeType>(FusedActivationType.GELU, Compilation.LazyNodeType.FusedLinearGELU),
            new KeyValuePair<FusedActivationType, Compilation.LazyNodeType>(FusedActivationType.Sigmoid, Compilation.LazyNodeType.FusedLinearSigmoid),
        });

    /// <summary>Gets the fused LazyNodeType for an activation, defaulting to FusedLinear for unknown.</summary>
    public static Compilation.LazyNodeType GetFusedLinearNodeType(FusedActivationType activation)
    {
        if (_lazyNodeMap.TryGetValue(activation, out var nodeType))
            return nodeType;
        return Compilation.LazyNodeType.FusedLinear;
    }

    /// <summary>
    /// Maps a LazyNodeType (activation op) to its corresponding FusedActivationType.
    /// Returns null if the node type is not a recognized activation.
    /// OCP-compliant: add new mappings here when registering new activations.
    /// </summary>
    private static readonly ConcurrentDictionary<Compilation.LazyNodeType, FusedActivationType> _nodeToActivation = new(
        new[]
        {
            new KeyValuePair<Compilation.LazyNodeType, FusedActivationType>(Compilation.LazyNodeType.ReLU, FusedActivationType.ReLU),
            new KeyValuePair<Compilation.LazyNodeType, FusedActivationType>(Compilation.LazyNodeType.GELU, FusedActivationType.GELU),
            new KeyValuePair<Compilation.LazyNodeType, FusedActivationType>(Compilation.LazyNodeType.Sigmoid, FusedActivationType.Sigmoid),
            new KeyValuePair<Compilation.LazyNodeType, FusedActivationType>(Compilation.LazyNodeType.Tanh, FusedActivationType.Tanh),
            new KeyValuePair<Compilation.LazyNodeType, FusedActivationType>(Compilation.LazyNodeType.Swish, FusedActivationType.Swish),
            new KeyValuePair<Compilation.LazyNodeType, FusedActivationType>(Compilation.LazyNodeType.LeakyReLU, FusedActivationType.LeakyReLU),
            new KeyValuePair<Compilation.LazyNodeType, FusedActivationType>(Compilation.LazyNodeType.Softmax, FusedActivationType.Softmax),
        });

    /// <summary>Tries to map a LazyNodeType to a FusedActivationType. Returns false for non-activation ops.</summary>
    public static bool TryGetActivationType(Compilation.LazyNodeType nodeType, out FusedActivationType activation)
    {
        return _nodeToActivation.TryGetValue(nodeType, out activation);
    }
}

// ==================== Concrete Handlers ====================
// Each handler is a standalone class. Adding a new activation = new class + one dictionary entry.

internal sealed class ReLUActivationHandler : ActivationHandler
{
    public override Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input) => engine.ReLU(input);
    public override void ApplyInPlace<T>(CpuEngine engine, Tensor<T> input) => engine.ReLUInPlace(input);
    public override Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input)
        => engine.ReluBackward(gradOutput, input);
}

internal sealed class GELUActivationHandler : ActivationHandler
{
    public override Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input) => engine.GELU(input);
    public override Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input)
        => engine.GeluBackward(gradOutput, input);
}

internal sealed class SigmoidActivationHandler : ActivationHandler
{
    public override Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input) => engine.Sigmoid(input);
    public override void ApplyInPlace<T>(CpuEngine engine, Tensor<T> input) => engine.SigmoidInPlace(input);
    public override Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input)
    {
        // SigmoidBackward expects post-activation output: grad * s * (1 - s)
        var sigmoidOutput = engine.Sigmoid(input);
        return engine.SigmoidBackward(gradOutput, sigmoidOutput);
    }
}

internal sealed class TanhActivationHandler : ActivationHandler
{
    public override Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input) => engine.Tanh(input);
    public override Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input)
    {
        // TanhBackward expects post-activation output: grad * (1 - tanh^2)
        var tanhOutput = engine.Tanh(input);
        return engine.TanhBackward(gradOutput, tanhOutput);
    }
}

internal sealed class LeakyReLUActivationHandler : ActivationHandler
{
    private const double DefaultSlope = 0.01;
    // #506 review: honor a caller-supplied negative slope (FusedActivationParams.Alpha)
    // in both forward and backward; default to the canonical 0.01.
    private static double SlopeOf(FusedActivationParams? p) => p?.Alpha ?? DefaultSlope;

    public override Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input) => Apply(engine, input, null);
    public override Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input, FusedActivationParams? activationParams)
        => engine.LeakyReLU(input, Helpers.MathHelper.GetNumericOperations<T>().FromDouble(SlopeOf(activationParams)));

    public override Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input)
        => ApplyBackward(engine, gradOutput, input, null);
    public override Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input, FusedActivationParams? activationParams)
        => engine.LeakyReluBackward(gradOutput, input, SlopeOf(activationParams));
}

internal sealed class SwishActivationHandler : ActivationHandler
{
    public override Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input) => engine.Swish(input);
    public override Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input)
        => engine.SwishBackward(gradOutput, input);
}

internal sealed class SoftmaxActivationHandler : ActivationHandler
{
    public override Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input) => engine.Softmax(input, -1);
    public override Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input)
    {
        // SoftmaxBackward expects post-activation output
        var softmaxOutput = engine.Softmax(input, -1);
        return engine.SoftmaxBackward(gradOutput, softmaxOutput, -1);
    }
}

// ==================== #499 backward handlers for the remaining activations ====================

/// <summary>
/// Pointwise fused activation backward: forward via the canonical fused delegate
/// (<see cref="Helpers.CpuFusedOperations.GetFloatActivation"/>) and backward =
/// gradOutput ⊙ f'(preActivation) via its exact analytic derivative. float/double only.
/// </summary>
internal sealed class PointwiseFusedActivationHandler : ActivationHandler
{
    private readonly FusedActivationType _type;
    public PointwiseFusedActivationHandler(FusedActivationType type) => _type = type;

    public override Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input) => ApplyImpl<T>(input, null);
    public override Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input, FusedActivationParams? activationParams)
        => ApplyImpl<T>(input, activationParams);

    private Tensor<T> ApplyImpl<T>(Tensor<T> input, FusedActivationParams? p)
    {
        var result = new Tensor<T>(input._shape);
        int n = input.Length;
        if (typeof(T) == typeof(float))
        {
            var f = Helpers.CpuFusedOperations.GetFloatActivation(_type, p);
            using var xiLease = input.LeaseReadMemory();
            var xi = (float[])(object)ReadOnlyKernelArray.Of(xiLease.Memory);
            using var roLease = result.LeaseArray();
            var ro = (float[])(object)roLease.Array;
            for (int i = 0; i < n; i++) ro[i] = f(xi[i]);
        }
        else if (typeof(T) == typeof(double))
        {
            var f = Helpers.CpuFusedOperations.GetDoubleActivation(_type, p);
            using var xiLease = input.LeaseReadMemory();
            var xi = (double[])(object)ReadOnlyKernelArray.Of(xiLease.Memory);
            using var roLease = result.LeaseArray();
            var ro = (double[])(object)roLease.Array;
            for (int i = 0; i < n; i++) ro[i] = f(xi[i]);
        }
        else throw new NotSupportedException($"Fused activation backward supports float/double, not {typeof(T).Name}.");
        return result;
    }

    public override Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input)
        => BackwardImpl<T>(gradOutput, input, null);
    public override Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input, FusedActivationParams? activationParams)
        => BackwardImpl<T>(gradOutput, input, activationParams);

    private Tensor<T> BackwardImpl<T>(Tensor<T> gradOutput, Tensor<T> input, FusedActivationParams? p)
    {
        var result = new Tensor<T>(input._shape);
        int n = input.Length;
        if (typeof(T) == typeof(float))
        {
            var d = Helpers.CpuFusedOperations.GetFloatActivationDerivative(_type, p);
            using var xiLease = input.LeaseReadMemory();
            var xi = (float[])(object)ReadOnlyKernelArray.Of(xiLease.Memory);
            using var giLease = gradOutput.LeaseReadMemory();
            var gi = (float[])(object)ReadOnlyKernelArray.Of(giLease.Memory);
            using var roLease = result.LeaseArray();
            var ro = (float[])(object)roLease.Array;
            for (int i = 0; i < n; i++) ro[i] = gi[i] * d(xi[i]);
        }
        else if (typeof(T) == typeof(double))
        {
            var d = Helpers.CpuFusedOperations.GetDoubleActivationDerivative(_type, p);
            using var xiLease = input.LeaseReadMemory();
            var xi = (double[])(object)ReadOnlyKernelArray.Of(xiLease.Memory);
            using var giLease = gradOutput.LeaseReadMemory();
            var gi = (double[])(object)ReadOnlyKernelArray.Of(giLease.Memory);
            using var roLease = result.LeaseArray();
            var ro = (double[])(object)roLease.Array;
            for (int i = 0; i < n; i++) ro[i] = gi[i] * d(xi[i]);
        }
        else throw new NotSupportedException($"Fused activation backward supports float/double, not {typeof(T).Name}.");
        return result;
    }
}

/// <summary>PReLU: f = x&gt;0 ? x : a·x; f' = x&gt;0 ? 1 : a. The negative slope <c>a</c>
/// comes from <see cref="FusedActivationParams.PReluSlope"/> (first element, the shared
/// scalar slope) when supplied, else the canonical default 0.25.</summary>
internal sealed class PReLUFusedActivationHandler : ActivationHandler
{
    private const double DefaultSlope = 0.25;

    private static double SlopeOf(FusedActivationParams? p)
        => p?.PReluSlope is { Length: > 0 } s ? s[0] : DefaultSlope;

    public override Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input) => ApplyImpl<T>(input, null);
    public override Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input, FusedActivationParams? activationParams)
        => ApplyImpl<T>(input, activationParams);

    private Tensor<T> ApplyImpl<T>(Tensor<T> input, FusedActivationParams? p)
    {
        var ops = Helpers.MathHelper.GetNumericOperations<T>();
        var slope = ops.FromDouble(SlopeOf(p));
        var result = new Tensor<T>(input._shape);
        var xi = input.AsSpan(); var ro = result.AsWritableSpan();
        for (int i = 0; i < xi.Length; i++)
            ro[i] = ops.ToDouble(xi[i]) > 0.0 ? xi[i] : ops.Multiply(slope, xi[i]);
        return result;
    }

    public override Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input)
        => BackwardImpl<T>(gradOutput, input, null);
    public override Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input, FusedActivationParams? activationParams)
        => BackwardImpl<T>(gradOutput, input, activationParams);

    private Tensor<T> BackwardImpl<T>(Tensor<T> gradOutput, Tensor<T> input, FusedActivationParams? p)
    {
        var ops = Helpers.MathHelper.GetNumericOperations<T>();
        var slope = ops.FromDouble(SlopeOf(p));
        var result = new Tensor<T>(input._shape);
        var xi = input.AsSpan(); var gi = gradOutput.AsSpan(); var ro = result.AsWritableSpan();
        for (int i = 0; i < xi.Length; i++)
            ro[i] = ops.Multiply(gi[i], ops.ToDouble(xi[i]) > 0.0 ? ops.One : slope);
        return result;
    }
}

/// <summary>Softmin = softmax(−x). Backward chains through the negation:
/// dx = −Jₛₒₓₜₘₐₓ(−x)ᵀ·g.</summary>
internal sealed class SoftminActivationHandler : ActivationHandler
{
    public override Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input)
        => engine.Softmax(FusedActivationBackwardMath.Negate(input), -1);
    public override Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input)
    {
        var o = engine.Softmax(FusedActivationBackwardMath.Negate(input), -1);
        var g = engine.SoftmaxBackward(gradOutput, o, -1);
        return FusedActivationBackwardMath.Negate(g);
    }
}

/// <summary>LogSoftmax (and LogSoftmin when <c>negate</c>) over the last axis.
/// o = u − logΣe^u with u = ±x; VJP dx = ±(g − softmax(u)·Σg).</summary>
internal sealed class LogSoftmaxActivationHandler : ActivationHandler
{
    private readonly bool _negate;
    public LogSoftmaxActivationHandler(bool negate) => _negate = negate;
    public override Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input)
        => FusedActivationBackwardMath.LogSoftmaxForward(input, _negate);
    public override Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input)
        => FusedActivationBackwardMath.LogSoftmaxBackward(gradOutput, input, _negate);
}

/// <summary>Spherical softmax = softmax(x/‖x‖₂), matching the fused forward. Backward
/// chains the softmax VJP through the L2-normalization Jacobian.</summary>
internal sealed class SphericalSoftmaxActivationHandler : ActivationHandler
{
    public override Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input)
        => FusedActivationBackwardMath.SphericalSoftmaxForward(input);
    public override Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input)
        => FusedActivationBackwardMath.SphericalSoftmaxBackward(gradOutput, input);
}

/// <summary>Taylor softmax (2nd order): yᵢ = T(xᵢ)/ΣT, T(x)=1+x+x²/2, matching the fused
/// forward. VJP: dxₖ = (T'(xₖ)/S)(gₖ − Σᵢgᵢyᵢ), T'(x)=1+x.</summary>
internal sealed class TaylorSoftmaxActivationHandler : ActivationHandler
{
    public override Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input)
        => FusedActivationBackwardMath.TaylorSoftmaxForward(input);
    public override Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input)
        => FusedActivationBackwardMath.TaylorSoftmaxBackward(gradOutput, input);
}

internal sealed class SparsemaxActivationHandler : ActivationHandler
{
    public override Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input) => engine.Sparsemax(input, -1);
    public override Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input)
    {
        var output = engine.Sparsemax(input, -1);
        return engine.SparsemaxBackward(gradOutput, output, -1);
    }
}

/// <summary>Capsule squash yᵢ = xᵢ·‖x‖/(1+‖x‖²), matching the fused forward.</summary>
internal sealed class SquashActivationHandler : ActivationHandler
{
    public override Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input)
        => FusedActivationBackwardMath.SquashForward(input);
    public override Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input)
        => FusedActivationBackwardMath.SquashBackward(gradOutput, input);
}

/// <summary>Gumbel-Softmax: the forward draws Gumbel noise (stochastic), so the fused
/// backward uses the deterministic softmax-temperature relaxation (the standard
/// reparameterization gradient at temperature 1) — gradients flow through the softmax,
/// not the non-differentiable noise.</summary>
internal sealed class GumbelSoftmaxActivationHandler : ActivationHandler
{
    public override Tensor<T> Apply<T>(CpuEngine engine, Tensor<T> input) => engine.GumbelSoftmax(input, 1.0, false, -1);
    public override Tensor<T> ApplyBackward<T>(CpuEngine engine, Tensor<T> gradOutput, Tensor<T> input)
    {
        // Deterministic relaxation at temperature 1: J_softmax(x)ᵀ·g.
        var relaxed = engine.Softmax(input, -1);
        return engine.SoftmaxBackward(gradOutput, relaxed, -1);
    }
}

/// <summary>Shared generic math for the row-wise (last-axis) softmax-family backward
/// handlers. Computes in double precision internally for numerical stability.</summary>
internal static class FusedActivationBackwardMath
{
    public static Tensor<T> Negate<T>(Tensor<T> t)
    {
        if (typeof(T) == typeof(float))
            return NegateFloat(t);
        if (typeof(T) == typeof(double))
            return NegateDouble(t);
        var ops = Helpers.MathHelper.GetNumericOperations<T>();
        var r = new Tensor<T>(t._shape);
        var s = t.AsSpan(); var d = r.AsWritableSpan();
        for (int i = 0; i < s.Length; i++) d[i] = ops.Negate(s[i]);
        return r;
    }

    private static Tensor<T> NegateFloat<T>(Tensor<T> t)
    {
        var r = new Tensor<T>(t._shape);
        var s = t.AsSpan(); var d = r.AsWritableSpan();
        int n = s.Length;
        if (n == 0) return r;
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(s));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(d));
        for (int i = 0; i < n; i++)
            Unsafe.Add(ref dst, i) = -Unsafe.Add(ref src, i);
        return r;
    }

    private static Tensor<T> NegateDouble<T>(Tensor<T> t)
    {
        var r = new Tensor<T>(t._shape);
        var s = t.AsSpan(); var d = r.AsWritableSpan();
        int n = s.Length;
        if (n == 0) return r;
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(s));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(d));
        for (int i = 0; i < n; i++)
            Unsafe.Add(ref dst, i) = -Unsafe.Add(ref src, i);
        return r;
    }

    public static Tensor<T> LogSoftmaxForward<T>(Tensor<T> input, bool negate)
    {
        if (typeof(T) == typeof(float))
            return LogSoftmaxForwardFloat(input, negate);
        if (typeof(T) == typeof(double))
            return LogSoftmaxForwardDouble(input, negate);
        var ops = Helpers.MathHelper.GetNumericOperations<T>();
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        var xi = input.AsSpan(); var ro = r.AsWritableSpan();
        for (int row = 0; row < rows; row++)
        {
            int off = row * m;
            double max = double.NegativeInfinity;
            for (int j = 0; j < m; j++)
            {
                double u = ops.ToDouble(xi[off + j]); if (negate) u = -u;
                if (u > max) max = u;
            }
            double sum = 0.0;
            for (int j = 0; j < m; j++)
            {
                double u = ops.ToDouble(xi[off + j]); if (negate) u = -u;
                sum += Math.Exp(u - max);
            }
            double lse = max + Math.Log(sum);
            for (int j = 0; j < m; j++)
            {
                double u = ops.ToDouble(xi[off + j]); if (negate) u = -u;
                ro[off + j] = ops.FromDouble(u - lse);
            }
        }
        return r;
    }

    private static Tensor<T> LogSoftmaxForwardFloat<T>(Tensor<T> input, bool negate)
    {
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        if (rows == 0) return r;
        ref float xi = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref float ro = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(r.AsWritableSpan()));
        double sign = negate ? -1.0 : 1.0;
        for (int row = 0; row < rows; row++)
        {
            int off = row * m;
            double max = double.NegativeInfinity;
            for (int j = 0; j < m; j++)
            {
                double u = Unsafe.Add(ref xi, off + j) * sign;
                if (u > max) max = u;
            }
            double sum = 0.0;
            for (int j = 0; j < m; j++)
            {
                double u = Unsafe.Add(ref xi, off + j) * sign;
                sum += Math.Exp(u - max);
            }
            double lse = max + Math.Log(sum);
            for (int j = 0; j < m; j++)
            {
                double u = Unsafe.Add(ref xi, off + j) * sign;
                Unsafe.Add(ref ro, off + j) = (float)(u - lse);
            }
        }
        return r;
    }

    private static Tensor<T> LogSoftmaxForwardDouble<T>(Tensor<T> input, bool negate)
    {
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        if (rows == 0) return r;
        ref double xi = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref double ro = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(r.AsWritableSpan()));
        double sign = negate ? -1.0 : 1.0;
        for (int row = 0; row < rows; row++)
        {
            int off = row * m;
            double max = double.NegativeInfinity;
            for (int j = 0; j < m; j++)
            {
                double u = Unsafe.Add(ref xi, off + j) * sign;
                if (u > max) max = u;
            }
            double sum = 0.0;
            for (int j = 0; j < m; j++)
            {
                double u = Unsafe.Add(ref xi, off + j) * sign;
                sum += Math.Exp(u - max);
            }
            double lse = max + Math.Log(sum);
            for (int j = 0; j < m; j++)
            {
                double u = Unsafe.Add(ref xi, off + j) * sign;
                Unsafe.Add(ref ro, off + j) = u - lse;
            }
        }
        return r;
    }

    public static Tensor<T> LogSoftmaxBackward<T>(Tensor<T> gradOutput, Tensor<T> input, bool negate)
    {
        if (typeof(T) == typeof(float))
            return LogSoftmaxBackwardFloat(gradOutput, input, negate);
        if (typeof(T) == typeof(double))
            return LogSoftmaxBackwardDouble(gradOutput, input, negate);
        var ops = Helpers.MathHelper.GetNumericOperations<T>();
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        var xi = input.AsSpan(); var gi = gradOutput.AsSpan(); var ro = r.AsWritableSpan();
        for (int row = 0; row < rows; row++)
        {
            int off = row * m;
            double max = double.NegativeInfinity;
            for (int j = 0; j < m; j++)
            {
                double u = ops.ToDouble(xi[off + j]); if (negate) u = -u;
                if (u > max) max = u;
            }
            double z = 0.0, sg = 0.0;
            for (int j = 0; j < m; j++)
            {
                double u = ops.ToDouble(xi[off + j]); if (negate) u = -u;
                z += Math.Exp(u - max);
                sg += ops.ToDouble(gi[off + j]);
            }
            for (int j = 0; j < m; j++)
            {
                double u = ops.ToDouble(xi[off + j]); if (negate) u = -u;
                double p = Math.Exp(u - max) / z;                 // softmax(u)_j
                double baseGrad = ops.ToDouble(gi[off + j]) - p * sg;
                ro[off + j] = ops.FromDouble(negate ? -baseGrad : baseGrad);
            }
        }
        return r;
    }

    private static Tensor<T> LogSoftmaxBackwardFloat<T>(Tensor<T> gradOutput, Tensor<T> input, bool negate)
    {
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        if (rows == 0) return r;
        ref float xi = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref float gi = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gradOutput.AsSpan()));
        ref float ro = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(r.AsWritableSpan()));
        double sign = negate ? -1.0 : 1.0;
        double[] exps = ArrayPool<double>.Shared.Rent(m);
        try
        {
            for (int row = 0; row < rows; row++)
            {
                int off = row * m;
                double max = double.NegativeInfinity;
                for (int j = 0; j < m; j++)
                {
                    double u = Unsafe.Add(ref xi, off + j) * sign;
                    if (u > max) max = u;
                }
                double z = 0.0, sg = 0.0;
                for (int j = 0; j < m; j++)
                {
                    double e = Math.Exp(Unsafe.Add(ref xi, off + j) * sign - max);
                    exps[j] = e;
                    z += e;
                    sg += Unsafe.Add(ref gi, off + j);
                }
                double sgOverZ = sg / z;
                for (int j = 0; j < m; j++)
                {
                    double baseGrad = Unsafe.Add(ref gi, off + j) - exps[j] * sgOverZ;
                    Unsafe.Add(ref ro, off + j) = (float)(baseGrad * sign);
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(exps);
        }
        return r;
    }

    private static Tensor<T> LogSoftmaxBackwardDouble<T>(Tensor<T> gradOutput, Tensor<T> input, bool negate)
    {
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        if (rows == 0) return r;
        ref double xi = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref double gi = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gradOutput.AsSpan()));
        ref double ro = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(r.AsWritableSpan()));
        double sign = negate ? -1.0 : 1.0;
        double[] exps = ArrayPool<double>.Shared.Rent(m);
        try
        {
            for (int row = 0; row < rows; row++)
            {
                int off = row * m;
                double max = double.NegativeInfinity;
                for (int j = 0; j < m; j++)
                {
                    double u = Unsafe.Add(ref xi, off + j) * sign;
                    if (u > max) max = u;
                }
                double z = 0.0, sg = 0.0;
                for (int j = 0; j < m; j++)
                {
                    double e = Math.Exp(Unsafe.Add(ref xi, off + j) * sign - max);
                    exps[j] = e;
                    z += e;
                    sg += Unsafe.Add(ref gi, off + j);
                }
                double sgOverZ = sg / z;
                for (int j = 0; j < m; j++)
                {
                    double baseGrad = Unsafe.Add(ref gi, off + j) - exps[j] * sgOverZ;
                    Unsafe.Add(ref ro, off + j) = baseGrad * sign;
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(exps);
        }
        return r;
    }

    // ---- Taylor softmax (2nd order): T(x)=1+x+x²/2, yᵢ=Tᵢ/ΣT ----
    public static Tensor<T> TaylorSoftmaxForward<T>(Tensor<T> input)
    {
        if (typeof(T) == typeof(float))
            return TaylorSoftmaxForwardFloat(input);
        if (typeof(T) == typeof(double))
            return TaylorSoftmaxForwardDouble(input);
        var ops = Helpers.MathHelper.GetNumericOperations<T>();
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        var xi = input.AsSpan(); var ro = r.AsWritableSpan();
        for (int row = 0; row < rows; row++)
        {
            int off = row * m;
            double s = 0.0;
            for (int j = 0; j < m; j++) { double x = ops.ToDouble(xi[off + j]); s += 1.0 + x + 0.5 * x * x; }
            for (int j = 0; j < m; j++) { double x = ops.ToDouble(xi[off + j]); ro[off + j] = ops.FromDouble((1.0 + x + 0.5 * x * x) / s); }
        }
        return r;
    }

    private static Tensor<T> TaylorSoftmaxForwardFloat<T>(Tensor<T> input)
    {
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        if (rows == 0) return r;
        ref float xi = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref float ro = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(r.AsWritableSpan()));
        for (int row = 0; row < rows; row++)
        {
            int off = row * m;
            double s = 0.0;
            for (int j = 0; j < m; j++) { double x = Unsafe.Add(ref xi, off + j); s += 1.0 + x + 0.5 * x * x; }
            double invS = 1.0 / s;
            for (int j = 0; j < m; j++) { double x = Unsafe.Add(ref xi, off + j); Unsafe.Add(ref ro, off + j) = (float)((1.0 + x + 0.5 * x * x) * invS); }
        }
        return r;
    }

    private static Tensor<T> TaylorSoftmaxForwardDouble<T>(Tensor<T> input)
    {
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        if (rows == 0) return r;
        ref double xi = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref double ro = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(r.AsWritableSpan()));
        for (int row = 0; row < rows; row++)
        {
            int off = row * m;
            double s = 0.0;
            for (int j = 0; j < m; j++) { double x = Unsafe.Add(ref xi, off + j); s += 1.0 + x + 0.5 * x * x; }
            double invS = 1.0 / s;
            for (int j = 0; j < m; j++) { double x = Unsafe.Add(ref xi, off + j); Unsafe.Add(ref ro, off + j) = (1.0 + x + 0.5 * x * x) * invS; }
        }
        return r;
    }

    public static Tensor<T> TaylorSoftmaxBackward<T>(Tensor<T> gradOutput, Tensor<T> input)
    {
        if (typeof(T) == typeof(float))
            return TaylorSoftmaxBackwardFloat(gradOutput, input);
        if (typeof(T) == typeof(double))
            return TaylorSoftmaxBackwardDouble(gradOutput, input);
        var ops = Helpers.MathHelper.GetNumericOperations<T>();
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        var xi = input.AsSpan(); var gi = gradOutput.AsSpan(); var ro = r.AsWritableSpan();
        for (int row = 0; row < rows; row++)
        {
            int off = row * m;
            double s = 0.0, gy = 0.0;
            for (int j = 0; j < m; j++) { double x = ops.ToDouble(xi[off + j]); s += 1.0 + x + 0.5 * x * x; }
            for (int j = 0; j < m; j++)
            {
                double x = ops.ToDouble(xi[off + j]);
                double y = (1.0 + x + 0.5 * x * x) / s;
                gy += ops.ToDouble(gi[off + j]) * y;
            }
            for (int j = 0; j < m; j++)
            {
                double x = ops.ToDouble(xi[off + j]);
                double tPrime = 1.0 + x;                          // T'(x)
                ro[off + j] = ops.FromDouble((tPrime / s) * (ops.ToDouble(gi[off + j]) - gy));
            }
        }
        return r;
    }

    private static Tensor<T> TaylorSoftmaxBackwardFloat<T>(Tensor<T> gradOutput, Tensor<T> input)
    {
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        if (rows == 0) return r;
        ref float xi = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref float gi = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gradOutput.AsSpan()));
        ref float ro = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(r.AsWritableSpan()));
        for (int row = 0; row < rows; row++)
        {
            int off = row * m;
            double s = 0.0;
            for (int j = 0; j < m; j++)
            {
                double x = Unsafe.Add(ref xi, off + j);
                s += 1.0 + x + 0.5 * x * x;
            }
            double invS = 1.0 / s;
            // Normalize t before weighting by g, as the generic path does: g * t alone can overflow.
            double gy = 0.0;
            for (int j = 0; j < m; j++)
            {
                double x = Unsafe.Add(ref xi, off + j);
                gy += Unsafe.Add(ref gi, off + j) * ((1.0 + x + 0.5 * x * x) / s);
            }
            for (int j = 0; j < m; j++)
            {
                double x = Unsafe.Add(ref xi, off + j);
                Unsafe.Add(ref ro, off + j) = (float)(((1.0 + x) * invS) * (Unsafe.Add(ref gi, off + j) - gy));
            }
        }
        return r;
    }

    private static Tensor<T> TaylorSoftmaxBackwardDouble<T>(Tensor<T> gradOutput, Tensor<T> input)
    {
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        if (rows == 0) return r;
        ref double xi = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref double gi = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gradOutput.AsSpan()));
        ref double ro = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(r.AsWritableSpan()));
        for (int row = 0; row < rows; row++)
        {
            int off = row * m;
            double s = 0.0;
            for (int j = 0; j < m; j++)
            {
                double x = Unsafe.Add(ref xi, off + j);
                s += 1.0 + x + 0.5 * x * x;
            }
            double invS = 1.0 / s;
            // Normalize t before weighting by g, as the generic path does: g * t alone can overflow.
            double gy = 0.0;
            for (int j = 0; j < m; j++)
            {
                double x = Unsafe.Add(ref xi, off + j);
                gy += Unsafe.Add(ref gi, off + j) * ((1.0 + x + 0.5 * x * x) / s);
            }
            for (int j = 0; j < m; j++)
            {
                double x = Unsafe.Add(ref xi, off + j);
                Unsafe.Add(ref ro, off + j) = ((1.0 + x) * invS) * (Unsafe.Add(ref gi, off + j) - gy);
            }
        }
        return r;
    }

    // ---- Spherical softmax: softmax(x/‖x‖₂) ----
    public static Tensor<T> SphericalSoftmaxForward<T>(Tensor<T> input)
    {
        if (typeof(T) == typeof(float))
            return SphericalSoftmaxForwardFloat(input);
        if (typeof(T) == typeof(double))
            return SphericalSoftmaxForwardDouble(input);
        var ops = Helpers.MathHelper.GetNumericOperations<T>();
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        var xi = input.AsSpan(); var ro = r.AsWritableSpan();
        var u = new double[m];
        for (int row = 0; row < rows; row++)
        {
            int off = row * m;
            double r2 = 0.0;
            for (int j = 0; j < m; j++) { double x = ops.ToDouble(xi[off + j]); r2 += x * x; }
            double norm = Math.Sqrt(r2);
            double max = double.NegativeInfinity;
            for (int j = 0; j < m; j++) { u[j] = norm > 0.0 ? ops.ToDouble(xi[off + j]) / norm : ops.ToDouble(xi[off + j]); if (u[j] > max) max = u[j]; }
            double z = 0.0;
            for (int j = 0; j < m; j++) z += Math.Exp(u[j] - max);
            for (int j = 0; j < m; j++) ro[off + j] = ops.FromDouble(Math.Exp(u[j] - max) / z);
        }
        return r;
    }

    private static Tensor<T> SphericalSoftmaxForwardFloat<T>(Tensor<T> input)
    {
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        if (rows == 0) return r;
        ref float xi = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref float ro = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(r.AsWritableSpan()));
        double[] buf = ArrayPool<double>.Shared.Rent(m);
        try
        {
            for (int row = 0; row < rows; row++)
            {
                int off = row * m;
                double r2 = 0.0;
                for (int j = 0; j < m; j++) { double x = Unsafe.Add(ref xi, off + j); r2 += x * x; }
                double norm = Math.Sqrt(r2);
                double invNorm = norm > 0.0 ? 1.0 / norm : 1.0;
                double max = double.NegativeInfinity;
                for (int j = 0; j < m; j++)
                {
                    double uj = Unsafe.Add(ref xi, off + j) * invNorm;
                    buf[j] = uj;
                    if (uj > max) max = uj;
                }
                double z = 0.0;
                for (int j = 0; j < m; j++)
                {
                    double e = Math.Exp(buf[j] - max);
                    buf[j] = e;
                    z += e;
                }
                double invZ = 1.0 / z;
                for (int j = 0; j < m; j++)
                    Unsafe.Add(ref ro, off + j) = (float)(buf[j] * invZ);
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(buf);
        }
        return r;
    }

    private static Tensor<T> SphericalSoftmaxForwardDouble<T>(Tensor<T> input)
    {
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        if (rows == 0) return r;
        ref double xi = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref double ro = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(r.AsWritableSpan()));
        double[] buf = ArrayPool<double>.Shared.Rent(m);
        try
        {
            for (int row = 0; row < rows; row++)
            {
                int off = row * m;
                double r2 = 0.0;
                for (int j = 0; j < m; j++) { double x = Unsafe.Add(ref xi, off + j); r2 += x * x; }
                double norm = Math.Sqrt(r2);
                double invNorm = norm > 0.0 ? 1.0 / norm : 1.0;
                double max = double.NegativeInfinity;
                for (int j = 0; j < m; j++)
                {
                    double uj = Unsafe.Add(ref xi, off + j) * invNorm;
                    buf[j] = uj;
                    if (uj > max) max = uj;
                }
                double z = 0.0;
                for (int j = 0; j < m; j++)
                {
                    double e = Math.Exp(buf[j] - max);
                    buf[j] = e;
                    z += e;
                }
                double invZ = 1.0 / z;
                for (int j = 0; j < m; j++)
                    Unsafe.Add(ref ro, off + j) = buf[j] * invZ;
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(buf);
        }
        return r;
    }

    public static Tensor<T> SphericalSoftmaxBackward<T>(Tensor<T> gradOutput, Tensor<T> input)
    {
        if (typeof(T) == typeof(float))
            return SphericalSoftmaxBackwardFloat(gradOutput, input);
        if (typeof(T) == typeof(double))
            return SphericalSoftmaxBackwardDouble(gradOutput, input);
        var ops = Helpers.MathHelper.GetNumericOperations<T>();
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        var xi = input.AsSpan(); var gi = gradOutput.AsSpan(); var ro = r.AsWritableSpan();
        var p = new double[m]; var gu = new double[m];
        for (int row = 0; row < rows; row++)
        {
            int off = row * m;
            double r2 = 0.0;
            for (int j = 0; j < m; j++) { double x = ops.ToDouble(xi[off + j]); r2 += x * x; }
            double norm = Math.Sqrt(r2);
            double max = double.NegativeInfinity;
            for (int j = 0; j < m; j++) { double uj = norm > 0.0 ? ops.ToDouble(xi[off + j]) / norm : ops.ToDouble(xi[off + j]); p[j] = uj; if (uj > max) max = uj; }
            double z = 0.0;
            for (int j = 0; j < m; j++) { p[j] = Math.Exp(p[j] - max); z += p[j]; }
            double sp = 0.0;
            for (int j = 0; j < m; j++) { p[j] /= z; sp += ops.ToDouble(gi[off + j]) * p[j]; }
            // grad w.r.t. u = softmax argument
            double gudotx = 0.0;
            for (int j = 0; j < m; j++) { gu[j] = p[j] * (ops.ToDouble(gi[off + j]) - sp); gudotx += gu[j] * ops.ToDouble(xi[off + j]); }
            // chain through u = x / ‖x‖:  dxₖ = guₖ/‖x‖ − xₖ·(Σ guᵢxᵢ)/‖x‖³
            for (int j = 0; j < m; j++)
            {
                double dx = norm > 0.0
                    ? gu[j] / norm - ops.ToDouble(xi[off + j]) * gudotx / (r2 * norm)
                    : gu[j];
                ro[off + j] = ops.FromDouble(dx);
            }
        }
        return r;
    }

    private static Tensor<T> SphericalSoftmaxBackwardFloat<T>(Tensor<T> gradOutput, Tensor<T> input)
    {
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        if (rows == 0) return r;
        ref float xi = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref float gi = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gradOutput.AsSpan()));
        ref float ro = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(r.AsWritableSpan()));
        double[] p = ArrayPool<double>.Shared.Rent(m);
        double[] gu = ArrayPool<double>.Shared.Rent(m);
        try
        {
            for (int row = 0; row < rows; row++)
            {
                int off = row * m;
                double r2 = 0.0;
                for (int j = 0; j < m; j++) { double x = Unsafe.Add(ref xi, off + j); r2 += x * x; }
                double norm = Math.Sqrt(r2);
                double invNorm = norm > 0.0 ? 1.0 / norm : 1.0;
                double max = double.NegativeInfinity;
                for (int j = 0; j < m; j++)
                {
                    double uj = Unsafe.Add(ref xi, off + j) * invNorm;
                    p[j] = uj;
                    if (uj > max) max = uj;
                }
                double z = 0.0;
                for (int j = 0; j < m; j++) { double e = Math.Exp(p[j] - max); p[j] = e; z += e; }
                double invZ = 1.0 / z;
                double sp = 0.0;
                for (int j = 0; j < m; j++) { double pj = p[j] * invZ; p[j] = pj; sp += Unsafe.Add(ref gi, off + j) * pj; }
                double gudotx = 0.0;
                for (int j = 0; j < m; j++)
                {
                    double guj = p[j] * (Unsafe.Add(ref gi, off + j) - sp);
                    gu[j] = guj;
                    gudotx += guj * Unsafe.Add(ref xi, off + j);
                }
                if (norm > 0.0)
                {
                    // Same operation order as the generic path: x * gudotx first, then divide (hoisting the quotient overflows sooner).
                    for (int j = 0; j < m; j++)
                        Unsafe.Add(ref ro, off + j) = (float)(gu[j] / norm - Unsafe.Add(ref xi, off + j) * gudotx / (r2 * norm));
                }
                else
                {
                    for (int j = 0; j < m; j++)
                        Unsafe.Add(ref ro, off + j) = (float)gu[j];
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(p);
            ArrayPool<double>.Shared.Return(gu);
        }
        return r;
    }

    private static Tensor<T> SphericalSoftmaxBackwardDouble<T>(Tensor<T> gradOutput, Tensor<T> input)
    {
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        if (rows == 0) return r;
        ref double xi = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref double gi = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gradOutput.AsSpan()));
        ref double ro = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(r.AsWritableSpan()));
        double[] p = ArrayPool<double>.Shared.Rent(m);
        double[] gu = ArrayPool<double>.Shared.Rent(m);
        try
        {
            for (int row = 0; row < rows; row++)
            {
                int off = row * m;
                double r2 = 0.0;
                for (int j = 0; j < m; j++) { double x = Unsafe.Add(ref xi, off + j); r2 += x * x; }
                double norm = Math.Sqrt(r2);
                double invNorm = norm > 0.0 ? 1.0 / norm : 1.0;
                double max = double.NegativeInfinity;
                for (int j = 0; j < m; j++)
                {
                    double uj = Unsafe.Add(ref xi, off + j) * invNorm;
                    p[j] = uj;
                    if (uj > max) max = uj;
                }
                double z = 0.0;
                for (int j = 0; j < m; j++) { double e = Math.Exp(p[j] - max); p[j] = e; z += e; }
                double invZ = 1.0 / z;
                double sp = 0.0;
                for (int j = 0; j < m; j++) { double pj = p[j] * invZ; p[j] = pj; sp += Unsafe.Add(ref gi, off + j) * pj; }
                double gudotx = 0.0;
                for (int j = 0; j < m; j++)
                {
                    double guj = p[j] * (Unsafe.Add(ref gi, off + j) - sp);
                    gu[j] = guj;
                    gudotx += guj * Unsafe.Add(ref xi, off + j);
                }
                if (norm > 0.0)
                {
                    // Same operation order as the generic path: x * gudotx first, then divide (hoisting the quotient overflows sooner).
                    for (int j = 0; j < m; j++)
                        Unsafe.Add(ref ro, off + j) = gu[j] / norm - Unsafe.Add(ref xi, off + j) * gudotx / (r2 * norm);
                }
                else
                {
                    for (int j = 0; j < m; j++)
                        Unsafe.Add(ref ro, off + j) = gu[j];
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(p);
            ArrayPool<double>.Shared.Return(gu);
        }
        return r;
    }

    // ---- Capsule squash: yᵢ = xᵢ·‖x‖/(1+‖x‖²) ----
    public static Tensor<T> SquashForward<T>(Tensor<T> input)
    {
        if (typeof(T) == typeof(float))
            return SquashForwardFloat(input);
        if (typeof(T) == typeof(double))
            return SquashForwardDouble(input);
        var ops = Helpers.MathHelper.GetNumericOperations<T>();
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        var xi = input.AsSpan(); var ro = r.AsWritableSpan();
        for (int row = 0; row < rows; row++)
        {
            int off = row * m;
            double r2 = 0.0;
            for (int j = 0; j < m; j++) { double x = ops.ToDouble(xi[off + j]); r2 += x * x; }
            double norm = Math.Sqrt(r2);
            double a = norm > 0.0 ? norm / (1.0 + r2) : 0.0;
            for (int j = 0; j < m; j++) ro[off + j] = ops.FromDouble(a * ops.ToDouble(xi[off + j]));
        }
        return r;
    }

    private static Tensor<T> SquashForwardFloat<T>(Tensor<T> input)
    {
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        if (rows == 0) return r;
        ref float xi = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref float ro = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(r.AsWritableSpan()));
        for (int row = 0; row < rows; row++)
        {
            int off = row * m;
            double r2 = 0.0;
            for (int j = 0; j < m; j++) { double x = Unsafe.Add(ref xi, off + j); r2 += x * x; }
            double norm = Math.Sqrt(r2);
            double a = norm > 0.0 ? norm / (1.0 + r2) : 0.0;
            for (int j = 0; j < m; j++)
                Unsafe.Add(ref ro, off + j) = (float)(a * Unsafe.Add(ref xi, off + j));
        }
        return r;
    }

    private static Tensor<T> SquashForwardDouble<T>(Tensor<T> input)
    {
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        if (rows == 0) return r;
        ref double xi = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref double ro = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(r.AsWritableSpan()));
        for (int row = 0; row < rows; row++)
        {
            int off = row * m;
            double r2 = 0.0;
            for (int j = 0; j < m; j++) { double x = Unsafe.Add(ref xi, off + j); r2 += x * x; }
            double norm = Math.Sqrt(r2);
            double a = norm > 0.0 ? norm / (1.0 + r2) : 0.0;
            for (int j = 0; j < m; j++)
                Unsafe.Add(ref ro, off + j) = a * Unsafe.Add(ref xi, off + j);
        }
        return r;
    }

    public static Tensor<T> SquashBackward<T>(Tensor<T> gradOutput, Tensor<T> input)
    {
        if (typeof(T) == typeof(float))
            return SquashBackwardFloat(gradOutput, input);
        if (typeof(T) == typeof(double))
            return SquashBackwardDouble(gradOutput, input);
        var ops = Helpers.MathHelper.GetNumericOperations<T>();
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        var xi = input.AsSpan(); var gi = gradOutput.AsSpan(); var ro = r.AsWritableSpan();
        for (int row = 0; row < rows; row++)
        {
            int off = row * m;
            double r2 = 0.0, gdotx = 0.0;
            for (int j = 0; j < m; j++) { double x = ops.ToDouble(xi[off + j]); r2 += x * x; gdotx += ops.ToDouble(gi[off + j]) * x; }
            double norm = Math.Sqrt(r2);
            double a = norm > 0.0 ? norm / (1.0 + r2) : 0.0;
            // a = ‖x‖/(1+‖x‖²); ∂a/∂xₖ = (1−‖x‖²)/(1+‖x‖²)² · xₖ/‖x‖
            double coef = norm > 0.0 ? (1.0 - r2) / ((1.0 + r2) * (1.0 + r2) * norm) : 0.0;
            for (int j = 0; j < m; j++)
            {
                double dx = a * ops.ToDouble(gi[off + j]) + ops.ToDouble(xi[off + j]) * gdotx * coef;
                ro[off + j] = ops.FromDouble(dx);
            }
        }
        return r;
    }

    private static Tensor<T> SquashBackwardFloat<T>(Tensor<T> gradOutput, Tensor<T> input)
    {
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        if (rows == 0) return r;
        ref float xi = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref float gi = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gradOutput.AsSpan()));
        ref float ro = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(r.AsWritableSpan()));
        for (int row = 0; row < rows; row++)
        {
            int off = row * m;
            double r2 = 0.0, gdotx = 0.0;
            for (int j = 0; j < m; j++) { double x = Unsafe.Add(ref xi, off + j); r2 += x * x; gdotx += Unsafe.Add(ref gi, off + j) * x; }
            double norm = Math.Sqrt(r2);
            double a = norm > 0.0 ? norm / (1.0 + r2) : 0.0;
            // Coefficient first, as the generic path does: gdotx * (1 - r2) alone can overflow.
            double coef = norm > 0.0 ? (1.0 - r2) / ((1.0 + r2) * (1.0 + r2) * norm) : 0.0;
            for (int j = 0; j < m; j++)
                Unsafe.Add(ref ro, off + j) = (float)(a * Unsafe.Add(ref gi, off + j) + Unsafe.Add(ref xi, off + j) * gdotx * coef);
        }
        return r;
    }

    private static Tensor<T> SquashBackwardDouble<T>(Tensor<T> gradOutput, Tensor<T> input)
    {
        int m = input._shape[input._shape.Length - 1];
        int rows = m == 0 ? 0 : input.Length / m;
        var r = new Tensor<T>(input._shape);
        if (rows == 0) return r;
        ref double xi = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(input.AsSpan()));
        ref double gi = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gradOutput.AsSpan()));
        ref double ro = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(r.AsWritableSpan()));
        for (int row = 0; row < rows; row++)
        {
            int off = row * m;
            double r2 = 0.0, gdotx = 0.0;
            for (int j = 0; j < m; j++) { double x = Unsafe.Add(ref xi, off + j); r2 += x * x; gdotx += Unsafe.Add(ref gi, off + j) * x; }
            double norm = Math.Sqrt(r2);
            double a = norm > 0.0 ? norm / (1.0 + r2) : 0.0;
            // Coefficient first, as the generic path does: gdotx * (1 - r2) alone can overflow.
            double coef = norm > 0.0 ? (1.0 - r2) / ((1.0 + r2) * (1.0 + r2) * norm) : 0.0;
            for (int j = 0; j < m; j++)
                Unsafe.Add(ref ro, off + j) = a * Unsafe.Add(ref gi, off + j) + Unsafe.Add(ref xi, off + j) * gdotx * coef;
        }
        return r;
    }
}
