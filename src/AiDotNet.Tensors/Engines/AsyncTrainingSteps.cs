// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Async twins of compiled-plan execution and of an optimizer's training step, over an <see cref="IAsyncEngine"/>: on
/// a device that completes work through an event loop (WebGPU in a browser) nothing here waits synchronously (#1811).
/// </summary>
/// <remarks>
/// <para>
/// Each update is computed with the engine's async elementwise operations and written into the given tensors in
/// place, exactly as the same sequence of synchronous <see cref="IEngine"/> operations would compute it. Gradients
/// come from wherever the caller computes them (a <see cref="Autodiff.GradientTape{T}"/> runs on the CPU in a
/// browser, where every synchronous engine call does).
/// </para>
/// </remarks>
public static class AsyncTrainingSteps
{
    /// <summary>
    /// Runs <paramref name="plan"/> with its plain engine operations awaited on <paramref name="engine"/>. A plan this
    /// library compiled for the CPU engine routes them (see the built-in plan's <c>ExecuteAsync(IAsyncEngine)</c>);
    /// any other plan runs as <see cref="ICompiledPlan{T}.ExecuteAsync(CancellationToken)"/> does.
    /// </summary>
    public static ValueTask<Tensor<T>> ExecuteAsync<T>(this ICompiledPlan<T> plan, IAsyncEngine engine,
        CancellationToken cancellationToken = default)
    {
        if (plan is null) throw new ArgumentNullException(nameof(plan));
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        return plan is CompiledInferencePlan<T> builtIn
            ? builtIn.ExecuteAsync(engine, cancellationToken)
            : plan.ExecuteAsync(cancellationToken);
    }

    /// <summary>
    /// One training step of a compiled training plan with its parameter update awaited on <paramref name="engine"/>:
    /// the plan's forward and backward run as <see cref="ICompiledTrainingPlan{T}.Step"/> (on the CPU, which is where
    /// a browser runs every synchronous engine call), then <paramref name="optimizer"/> updates the plan's parameters
    /// from its gradients through <paramref name="engine"/>. Returns the step's loss.
    /// </summary>
    /// <exception cref="InvalidOperationException">
    /// The plan is not one this library compiled for the CPU engine, or it has its own optimizer configured (it would
    /// update the parameters synchronously inside <c>Step()</c>, and then again here).
    /// </exception>
    public static async ValueTask<Tensor<T>> StepAsync<T>(this ICompiledTrainingPlan<T> plan, IAsyncEngine engine,
        AsyncOptimizer<T> optimizer, CancellationToken cancellationToken = default)
    {
        if (plan is null) throw new ArgumentNullException(nameof(plan));
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (optimizer is null) throw new ArgumentNullException(nameof(optimizer));
        if (plan is not CompiledTrainingPlan<T> builtIn || !CompiledInferencePlan<T>.IsCpuEngine(builtIn.StepEngine))
            throw new InvalidOperationException("StepAsync needs a training plan compiled for the CPU engine.");
        if (builtIn.HasConfiguredOptimizer)
            throw new InvalidOperationException(
                "The plan has its own optimizer configured; StepAsync applies the given AsyncOptimizer instead.");
        cancellationToken.ThrowIfCancellationRequested();
        var loss = plan.Step();
        await optimizer.UpdateAsync(engine, builtIn.OptimizedParameters, plan.Gradients, cancellationToken).ConfigureAwait(false);
        return loss;
    }

    /// <summary>Plain SGD: <c>parameter -= learningRate * gradient</c>, in place.</summary>
    public static async ValueTask SgdStepAsync<T>(this IAsyncEngine engine, Tensor<T> parameter, Tensor<T> gradient, T learningRate,
        CancellationToken cancellationToken = default)
    {
        ValidateOperands(engine, parameter, gradient);
        var step = await engine.TensorMultiplyScalarAsync(gradient, learningRate, cancellationToken).ConfigureAwait(false);
        var updated = await engine.TensorSubtractAsync(parameter, step, cancellationToken).ConfigureAwait(false);
        parameter.CopyFromArray(updated.ToArray());
    }

    /// <summary>
    /// SGD with momentum: <c>velocity = momentum * velocity + gradient</c>, then
    /// <c>parameter -= learningRate * velocity</c>, both in place.
    /// </summary>
    public static async ValueTask SgdMomentumStepAsync<T>(this IAsyncEngine engine, Tensor<T> parameter, Tensor<T> gradient,
        Tensor<T> velocity, T learningRate, T momentum, CancellationToken cancellationToken = default)
    {
        ValidateOperands(engine, parameter, gradient);
        ValidateState(parameter, velocity, nameof(velocity));
        var decayed = await engine.TensorMultiplyScalarAsync(velocity, momentum, cancellationToken).ConfigureAwait(false);
        var nextVelocity = await engine.TensorAddAsync(decayed, gradient, cancellationToken).ConfigureAwait(false);
        var step = await engine.TensorMultiplyScalarAsync(nextVelocity, learningRate, cancellationToken).ConfigureAwait(false);
        var updated = await engine.TensorSubtractAsync(parameter, step, cancellationToken).ConfigureAwait(false);
        velocity.CopyFromArray(nextVelocity.ToArray());
        parameter.CopyFromArray(updated.ToArray());
    }

    /// <summary>
    /// One Adam step (Kingma and Ba), in place: the moments are updated from <paramref name="gradient"/>, bias-corrected
    /// for <paramref name="step"/> (1 for the first update), and the parameter moves by
    /// <c>learningRate * mHat / (sqrt(vHat) + epsilon)</c>.
    /// </summary>
    public static async ValueTask AdamStepAsync<T>(this IAsyncEngine engine, Tensor<T> parameter, Tensor<T> gradient,
        Tensor<T> firstMoment, Tensor<T> secondMoment, int step, T learningRate, T beta1, T beta2, T epsilon,
        CancellationToken cancellationToken = default)
    {
        ValidateOperands(engine, parameter, gradient);
        ValidateState(parameter, firstMoment, nameof(firstMoment));
        ValidateState(parameter, secondMoment, nameof(secondMoment));
        if (step < 1) throw new ArgumentOutOfRangeException(nameof(step), step, "The first Adam step is step 1.");
        var ops = MathHelper.GetNumericOperations<T>();
        double b1 = ops.ToDouble(beta1);
        double b2 = ops.ToDouble(beta2);
        T oneMinusB1 = ops.FromDouble(1.0 - b1);
        T oneMinusB2 = ops.FromDouble(1.0 - b2);
        T correction1 = ops.FromDouble(1.0 / (1.0 - Math.Pow(b1, step)));
        T correction2 = ops.FromDouble(1.0 / (1.0 - Math.Pow(b2, step)));

        var m = await engine.TensorAddAsync(
            await engine.TensorMultiplyScalarAsync(firstMoment, beta1, cancellationToken).ConfigureAwait(false),
            await engine.TensorMultiplyScalarAsync(gradient, oneMinusB1, cancellationToken).ConfigureAwait(false),
            cancellationToken).ConfigureAwait(false);
        var squared = await engine.TensorSquareAsync(gradient, cancellationToken).ConfigureAwait(false);
        var v = await engine.TensorAddAsync(
            await engine.TensorMultiplyScalarAsync(secondMoment, beta2, cancellationToken).ConfigureAwait(false),
            await engine.TensorMultiplyScalarAsync(squared, oneMinusB2, cancellationToken).ConfigureAwait(false),
            cancellationToken).ConfigureAwait(false);
        var mHat = await engine.TensorMultiplyScalarAsync(m, correction1, cancellationToken).ConfigureAwait(false);
        var vHat = await engine.TensorMultiplyScalarAsync(v, correction2, cancellationToken).ConfigureAwait(false);
        var root = await engine.TensorSqrtAsync(vHat, cancellationToken).ConfigureAwait(false);
        var denominator = await engine.TensorAddScalarAsync(root, epsilon, cancellationToken).ConfigureAwait(false);
        var direction = await engine.TensorDivideAsync(mHat, denominator, cancellationToken).ConfigureAwait(false);
        var delta = await engine.TensorMultiplyScalarAsync(direction, learningRate, cancellationToken).ConfigureAwait(false);
        var updated = await engine.TensorSubtractAsync(parameter, delta, cancellationToken).ConfigureAwait(false);

        firstMoment.CopyFromArray(m.ToArray());
        secondMoment.CopyFromArray(v.ToArray());
        parameter.CopyFromArray(updated.ToArray());
    }

    private static void ValidateOperands<T>(IAsyncEngine engine, Tensor<T> parameter, Tensor<T> gradient)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (parameter is null) throw new ArgumentNullException(nameof(parameter));
        if (gradient is null) throw new ArgumentNullException(nameof(gradient));
        if (!parameter._shape.AsSpan().SequenceEqual(gradient._shape))
            throw new ArgumentException("The gradient must have the parameter's shape.", nameof(gradient));
    }

    private static void ValidateState<T>(Tensor<T> parameter, Tensor<T> state, string name)
    {
        if (state is null) throw new ArgumentNullException(name);
        if (!parameter._shape.AsSpan().SequenceEqual(state._shape))
            throw new ArgumentException("Optimizer state must have the parameter's shape.", name);
    }
}
