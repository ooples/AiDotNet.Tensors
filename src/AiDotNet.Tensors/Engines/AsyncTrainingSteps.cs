// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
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
    /// One training step of a compiled training plan, awaited on <paramref name="engine"/>: the forward, the backward
    /// and <paramref name="optimizer"/>'s parameter update. Returns the step's loss; the plan's
    /// <see cref="ICompiledTrainingPlan{T}.Gradients"/> hold the step's gradients.
    /// </summary>
    /// <remarks>
    /// <para>
    /// On a device engine (WebGPU in a browser) each of the plan's steps that is one plain engine operation (elementwise
    /// arithmetic, the activations, a 2-D matrix product, a transpose) runs as its async twin, and so does its
    /// gradient. A step the async engine has no twin for (a fused, broadcasting or parameterized step, the loss) and its
    /// backward run on the plan's CPU engine, which never waits on the device. The device's kernels round as the device
    /// does, so the result agrees with <see cref="ICompiledTrainingPlan{T}.Step"/> to within float rounding.
    /// </para>
    /// <para>
    /// A CPU async engine gains nothing from routing, and runs <see cref="ICompiledTrainingPlan{T}.Step"/> itself (the
    /// result is Step()'s bit for bit), as does a plan whose step does more than its structural steps describe:
    /// checkpointed or loss-scaled plans, a weight transform before the forward, gradient exchange, or buffers shared
    /// between steps. Calls to one plan must not overlap.
    /// </para>
    /// </remarks>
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
        // A device engine runs the plan's forward and backward through its async operations where the plan's steps
        // allow it. A CPU async engine computes on the calling thread anyway, and runs the plan's own Step() so the
        // result is Step()'s bit for bit; so does a plan the routed step cannot reproduce (RoutedStepBlocker).
        if (!(engine is IEngine syncTwin && CompiledInferencePlan<T>.IsCpuEngine(syncTwin)) && builtIn.RoutedStepBlocker is null)
            return await builtIn.StepRoutedAsync(engine, optimizer, cancellationToken).ConfigureAwait(false);
        var loss = plan.Step();
        await optimizer.UpdateAsync(engine, builtIn.OptimizedParameters, plan.Gradients, cancellationToken).ConfigureAwait(false);
        return loss;
    }

    /// <summary>Plain SGD: <c>parameter -= learningRate * gradient</c>, in place.</summary>
    public static async ValueTask SgdStepAsync<T>(this IAsyncEngine engine, Tensor<T> parameter, Tensor<T> gradient, T learningRate,
        CancellationToken cancellationToken = default)
        => Commit(await ComputeSgdStepAsync(engine, parameter, gradient, learningRate, cancellationToken).ConfigureAwait(false),
            cancellationToken);

    // A cancellation that arrives while the last operation completes still stops the step: it is checked here, before
    // the first write, and not between the writes, which would leave a partial update.
    private static void Commit(Action commit, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        commit();
    }

    // Everything a write through Tensor.CopyFromArray can fail on, checked before the step writes anything, so its
    // commit cannot stop after an earlier write.
    private static void EnsureWritable<T>(Tensor<T> destination, string name)
    {
        try
        {
            destination.PrepareForCopyWrite();
        }
        catch (InvalidOperationException ex)
        {
            throw new ArgumentException($"{name} cannot be written: {ex.Message}", name, ex);
        }
    }

    // Computes the update without writing it: the returned action writes it. Nothing is written if the computation
    // is cancelled or fails, so an optimizer can commit every parameter of a step together.
    // Prepare copy-on-write destinations first: independent clones may separate, but true views still alias.
    internal static void ValidateDestinations<T>(IReadOnlyList<Tensor<T>> destinations, string name)
    {
        var groups = new Dictionary<object, List<(Tensor<T> Tensor, int Offset)>>();
        for (int i = 0; i < destinations.Count; i++)
        {
            var tensor = destinations[i] ?? throw new ArgumentNullException(name, $"Destination {i} is null.");
            EnsureWritable(tensor, name);
            var data = tensor.GetCpuBackingForStridedRead(out int offset);
            object identity = data is null ? tensor.StorageIdentity : data;
            if (data is null) offset = tensor._storageOffset;
            if (!groups.TryGetValue(identity, out var views))
                groups.Add(identity, views = new List<(Tensor<T>, int)>());
            foreach (var other in views)
                if (ReferenceEquals(tensor, other.Tensor) || Overlaps(tensor, offset, other.Tensor, other.Offset))
                    throw new ArgumentException($"Destination {i} overlaps an earlier destination.", name);
            views.Add((tensor, offset));
        }
    }

    private static bool Overlaps<T>(Tensor<T> a, int aOffset, Tensor<T> b, int bOffset)
    {
        if (a.Length == 0 || b.Length == 0) return false;
        if (a.IsContiguous && b.IsContiguous)
            return (long)aOffset < (long)bOffset + b.Length && (long)bOffset < (long)aOffset + a.Length;
        if (a.Length > b.Length) return Overlaps(b, bOffset, a, aOffset);
        var occupied = new HashSet<long>();
        for (int i = 0; i < a.Length; i++)
            occupied.Add((long)aOffset + a.LogicalToStorageIndex(i) - a._storageOffset);
        for (int i = 0; i < b.Length; i++)
            if (occupied.Contains((long)bOffset + b.LogicalToStorageIndex(i) - b._storageOffset)) return true;
        return false;
    }

    private static T[] PrepareResult<T>(Tensor<T> result, Tensor<T> destination)
    {
        if (result is null || !result._shape.AsSpan().SequenceEqual(destination._shape))
            throw new InvalidOperationException("The engine returned an optimizer result with an unexpected shape.");
        return result.ToArray();
    }

    internal static async ValueTask<Action> ComputeSgdStepAsync<T>(IAsyncEngine engine, Tensor<T> parameter, Tensor<T> gradient,
        T learningRate, CancellationToken cancellationToken)
    {
        ValidateOperands(engine, parameter, gradient);
        ValidateLearningRate(learningRate);
        EnsureWritable(parameter, nameof(parameter));
        var step = await engine.TensorMultiplyScalarAsync(gradient, learningRate, cancellationToken).ConfigureAwait(false);
        var updated = await engine.TensorSubtractAsync(parameter, step, cancellationToken).ConfigureAwait(false);
        var weights = PrepareResult(updated, parameter);
        return () => parameter.CopyFromArray(weights);
    }

    /// <summary>
    /// SGD with momentum: <c>velocity = momentum * velocity + gradient</c>, then
    /// <c>parameter -= learningRate * velocity</c>, both in place.
    /// </summary>
    public static async ValueTask SgdMomentumStepAsync<T>(this IAsyncEngine engine, Tensor<T> parameter, Tensor<T> gradient,
        Tensor<T> velocity, T learningRate, T momentum, CancellationToken cancellationToken = default)
        => Commit(await ComputeSgdMomentumStepAsync(engine, parameter, gradient, velocity, learningRate, momentum,
            cancellationToken).ConfigureAwait(false), cancellationToken);

    internal static async ValueTask<Action> ComputeSgdMomentumStepAsync<T>(IAsyncEngine engine, Tensor<T> parameter,
        Tensor<T> gradient, Tensor<T> velocity, T learningRate, T momentum, CancellationToken cancellationToken)
    {
        ValidateOperands(engine, parameter, gradient);
        ValidateState(parameter, velocity, nameof(velocity));
        ValidateLearningRate(learningRate);
        ValidateSgdMomentum(MathHelper.GetNumericOperations<T>().ToDouble(momentum), nameof(momentum));
        ValidateDestinations(new[] { parameter, velocity }, nameof(velocity));
        var decayed = await engine.TensorMultiplyScalarAsync(velocity, momentum, cancellationToken).ConfigureAwait(false);
        var nextVelocity = await engine.TensorAddAsync(decayed, gradient, cancellationToken).ConfigureAwait(false);
        var step = await engine.TensorMultiplyScalarAsync(nextVelocity, learningRate, cancellationToken).ConfigureAwait(false);
        var updated = await engine.TensorSubtractAsync(parameter, step, cancellationToken).ConfigureAwait(false);
        var velocityData = PrepareResult(nextVelocity, velocity);
        var weights = PrepareResult(updated, parameter);
        return () =>
        {
            velocity.CopyFromArray(velocityData);
            parameter.CopyFromArray(weights);
        };
    }

    /// <summary>
    /// One Adam step (Kingma and Ba), in place: the moments are updated from <paramref name="gradient"/>, bias-corrected
    /// for <paramref name="step"/> (1 for the first update), and the parameter moves by
    /// <c>learningRate * mHat / (sqrt(vHat) + epsilon)</c>.
    /// </summary>
    public static async ValueTask AdamStepAsync<T>(this IAsyncEngine engine, Tensor<T> parameter, Tensor<T> gradient,
        Tensor<T> firstMoment, Tensor<T> secondMoment, int step, T learningRate, T beta1, T beta2, T epsilon,
        CancellationToken cancellationToken = default)
        => Commit(await ComputeAdamStepAsync(engine, parameter, gradient, firstMoment, secondMoment, step, learningRate, beta1,
            beta2, epsilon, cancellationToken).ConfigureAwait(false), cancellationToken);

    internal static async ValueTask<Action> ComputeAdamStepAsync<T>(IAsyncEngine engine, Tensor<T> parameter, Tensor<T> gradient,
        Tensor<T> firstMoment, Tensor<T> secondMoment, int step, T learningRate, T beta1, T beta2, T epsilon,
        CancellationToken cancellationToken)
    {
        ValidateOperands(engine, parameter, gradient);
        ValidateState(parameter, firstMoment, nameof(firstMoment));
        ValidateState(parameter, secondMoment, nameof(secondMoment));
        // One tensor for both moments would hold the second moment after the commit, and Adam would read it as both.
        if (ReferenceEquals(firstMoment, secondMoment))
            throw new ArgumentException("The first and second moments must be different tensors.", nameof(secondMoment));
        if (step < 1) throw new ArgumentOutOfRangeException(nameof(step), step, "The first Adam step is step 1.");
        var ops = MathHelper.GetNumericOperations<T>();
        double b1 = ops.ToDouble(beta1);
        double b2 = ops.ToDouble(beta2);
        ValidateLearningRate(learningRate);
        ValidateAdamHyperparameters(b1, b2, ops.ToDouble(epsilon));
        ValidateDestinations(new[] { parameter, firstMoment, secondMoment }, nameof(secondMoment));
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

        var firstData = PrepareResult(m, firstMoment);
        var secondData = PrepareResult(v, secondMoment);
        var weights = PrepareResult(updated, parameter);
        return () =>
        {
            firstMoment.CopyFromArray(firstData);
            secondMoment.CopyFromArray(secondData);
            parameter.CopyFromArray(weights);
        };
    }

    private static void ValidateLearningRate<T>(T learningRate)
        => ValidateLearningRate(MathHelper.GetNumericOperations<T>().ToDouble(learningRate), nameof(learningRate));

    internal static void ValidateLearningRate(double learningRate, string name)
    {
        if (double.IsNaN(learningRate) || double.IsInfinity(learningRate) || learningRate < 0)
            throw new ArgumentOutOfRangeException(name, learningRate, "The learning rate must be finite and not negative.");
    }

    internal static void ValidateSgdMomentum(double momentum, string name)
    {
        if (double.IsNaN(momentum) || double.IsInfinity(momentum) || momentum < 0)
            throw new ArgumentOutOfRangeException(name, momentum, "The momentum must be finite and not negative.");
    }

    // Adam's bias corrections divide by 1 - beta^t, so each beta must lie in [0, 1); epsilon keeps the denominator
    // above zero, so it must be finite and positive.
    internal static void ValidateAdamHyperparameters(double beta1, double beta2, double epsilon)
    {
        if (!(beta1 >= 0 && beta1 < 1))
            throw new ArgumentOutOfRangeException(nameof(beta1), beta1, "beta1 must lie in [0, 1).");
        if (!(beta2 >= 0 && beta2 < 1))
            throw new ArgumentOutOfRangeException(nameof(beta2), beta2, "beta2 must lie in [0, 1).");
        if (!(epsilon > 0) || double.IsInfinity(epsilon))
            throw new ArgumentOutOfRangeException(nameof(epsilon), epsilon, "epsilon must be finite and positive.");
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
        // The commit writes the state, then the parameter: one tensor for both would end up holding only the parameter.
        if (ReferenceEquals(parameter, state))
            throw new ArgumentException("Optimizer state must be a tensor other than the parameter.", name);
        if (!parameter._shape.AsSpan().SequenceEqual(state._shape))
            throw new ArgumentException("Optimizer state must have the parameter's shape.", name);
    }
}
