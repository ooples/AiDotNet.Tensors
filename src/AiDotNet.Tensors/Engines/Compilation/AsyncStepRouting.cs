// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>
/// Runs a compiled step through an <see cref="IAsyncEngine"/> when the step is one plain engine operation that has an
/// async twin (#1811): the operation is awaited and its result written into the step's output buffer. Every other step
/// (fused, parameterized, in place, or with saved state) is not routed and runs through the plan's synchronous engine.
/// </summary>
internal static class AsyncStepRouting
{
    /// <summary>
    /// Starts <paramref name="step"/> on <paramref name="engine"/>, or returns null when the step has no async twin.
    /// The returned task's result has the step's output shape; the caller copies it into the output buffer.
    /// </summary>
    internal static ValueTask<Tensor<T>>? TryStart<T>(IAsyncEngine engine, CompiledStep<T> step, CancellationToken cancellationToken)
    {
        if (FusedAddActivationKind(step) is { } activation)
            return AddActivationAsync(engine, step.Inputs[0], step.Inputs[1], activation, cancellationToken);
        // Saved state carries what the bare operation does not (an axis, a scalar, an activation kind): such a step is
        // not the plain operation its name says.
        if (step.SavedState is { Length: > 0 }) return null;
        var inputs = step.Inputs;
        if (inputs.Length == 1)
        {
            var x = inputs[0];
            return step.OpName switch
            {
                "TensorExp" => engine.TensorExpAsync(x, cancellationToken),
                "TensorLog" => engine.TensorLogAsync(x, cancellationToken),
                "TensorSqrt" => engine.TensorSqrtAsync(x, cancellationToken),
                "TensorAbs" => engine.TensorAbsAsync(x, cancellationToken),
                "TensorNegate" => engine.TensorNegateAsync(x, cancellationToken),
                "TensorSquare" => engine.TensorSquareAsync(x, cancellationToken),
                "ReLU" => engine.ReLUAsync(x, cancellationToken),
                "Sigmoid" => engine.SigmoidAsync(x, cancellationToken),
                "Tanh" => engine.TanhAsync(x, cancellationToken),
                "Swish" => engine.SwishAsync(x, cancellationToken),
                "TensorTranspose" => engine.TensorTransposeAsync(x, cancellationToken),
                _ => null,
            };
        }
        if (inputs.Length == 2)
        {
            var a = inputs[0];
            var b = inputs[1];
            return step.OpName switch
            {
                "TensorAdd" => engine.TensorAddAsync(a, b, cancellationToken),
                "TensorSubtract" => engine.TensorSubtractAsync(a, b, cancellationToken),
                "TensorMultiply" => engine.TensorMultiplyAsync(a, b, cancellationToken),
                "TensorDivide" => engine.TensorDivideAsync(a, b, cancellationToken),
                "TensorMatMul" => engine.TensorMatMulAsync(a, b, cancellationToken),
                _ => null,
            };
        }
        return null;
    }

    /// <summary>
    /// The activation of a same-shape "FusedAddActivation" step (activation(a + b), its saved state the activation
    /// kind) whose activation the async engine has a twin for, or null. The broadcasting bias form
    /// ("FusedBiasActivation") and GELU are not routed.
    /// </summary>
    internal static string? FusedAddActivationKind<T>(CompiledStep<T> step)
    {
        if (step.OpName != "FusedAddActivation" || step.Inputs.Length != 2) return null;
        if (step.SavedState is not { Length: 1 } saved || saved[0] is not FusedActivationType kind) return null;
        var output = step.OutputBuffer;
        if (!step.Inputs[0]._shape.AsSpan().SequenceEqual(output._shape) || !step.Inputs[1]._shape.AsSpan().SequenceEqual(output._shape))
            return null;
        return kind switch
        {
            FusedActivationType.ReLU => "ReLU",
            FusedActivationType.Sigmoid => "Sigmoid",
            FusedActivationType.Tanh => "Tanh",
            FusedActivationType.Swish => "Swish",
            _ => null,
        };
    }

    private static async ValueTask<Tensor<T>> AddActivationAsync<T>(IAsyncEngine engine, Tensor<T> a, Tensor<T> b,
        string activation, CancellationToken cancellationToken)
    {
        var pre = await engine.TensorAddAsync(a, b, cancellationToken).ConfigureAwait(false);
        return activation switch
        {
            "ReLU" => await engine.ReLUAsync(pre, cancellationToken).ConfigureAwait(false),
            "Sigmoid" => await engine.SigmoidAsync(pre, cancellationToken).ConfigureAwait(false),
            "Tanh" => await engine.TanhAsync(pre, cancellationToken).ConfigureAwait(false),
            _ => await engine.SwishAsync(pre, cancellationToken).ConfigureAwait(false),
        };
    }

    /// <summary>The names <see cref="TryStart{T}"/> routes, for tests and diagnostics.</summary>
    internal static readonly string[] RoutedOperations =
    {
        "TensorExp", "TensorLog", "TensorSqrt", "TensorAbs", "TensorNegate", "TensorSquare", "ReLU", "Sigmoid", "Tanh",
        "Swish", "TensorTranspose", "TensorAdd", "TensorSubtract", "TensorMultiply", "TensorDivide", "TensorMatMul",
        "FusedAddActivation",
    };

    /// <summary>
    /// Writes an awaited result into the step's output buffer. False (nothing written) when the result does not have
    /// the buffer's shape; the caller then runs the step synchronously, which writes the buffer itself.
    /// </summary>
    internal static bool TryWrite<T>(Tensor<T> result, Tensor<T> output)
    {
        if (result.Length != output.Length || !result._shape.AsSpan().SequenceEqual(output._shape)) return false;
        output.CopyFromArray(result.ToArray());
        return true;
    }
}
