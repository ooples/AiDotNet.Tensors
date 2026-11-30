// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// A parameter update awaited on an <see cref="IAsyncEngine"/> (#1811): the training step's optimizer half, for a
/// device that completes work through an event loop (WebGPU in a browser). It keeps its own state per parameter, keyed
/// by position in the parameter list, so give it the same list in the same order on every step.
/// </summary>
public abstract class AsyncOptimizer<T>
{
    private int _step;
    private int _updating; // 1 while an UpdateAsync runs

    /// <summary>Steps completed so far: each successful <see cref="UpdateAsync"/> is one.</summary>
    public int StepCount => Volatile.Read(ref _step);

    /// <summary>Updates each parameter in place from its gradient.</summary>
    /// <remarks>
    /// <para>
    /// The step is all or nothing: every update is computed, and every destination checked writable, before the first
    /// write, so a cancellation or an engine failure leaves the parameters, the optimizer's state and
    /// <see cref="StepCount"/> unchanged.
    /// </para>
    /// <para>
    /// Each step reads the state the previous one wrote, so calls on one optimizer must not overlap: a call made while
    /// another is still running throws <see cref="InvalidOperationException"/> before it reads anything.
    /// </para>
    /// </remarks>
    public async ValueTask UpdateAsync(IAsyncEngine engine, IReadOnlyList<Tensor<T>> parameters, IReadOnlyList<Tensor<T>> gradients,
        CancellationToken cancellationToken = default)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (gradients is null) throw new ArgumentNullException(nameof(gradients));
        if (parameters.Count != gradients.Count)
            throw new ArgumentException("Every parameter needs exactly one gradient.", nameof(gradients));
        // The same tensor twice would be written twice, the second update overwriting the first.
        var distinct = new HashSet<Tensor<T>>(Autodiff.ReferenceEqualityComparer<Tensor<T>>.Instance);
        for (int i = 0; i < parameters.Count; i++)
            if (parameters[i] is { } parameter && !distinct.Add(parameter))
                throw new ArgumentException($"Parameter {i} is the same tensor as an earlier parameter.", nameof(parameters));
        if (Interlocked.Exchange(ref _updating, 1) != 0)
            throw new InvalidOperationException("An update on this optimizer is still running; await it before the next.");
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            var commits = new Action[parameters.Count];
            for (int i = 0; i < parameters.Count; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                commits[i] = await ComputeUpdateAsync(engine, i, _step + 1, parameters[i], gradients[i], cancellationToken)
                    .ConfigureAwait(false);
            }
            // The last check: from the first write on, the step runs to its end.
            cancellationToken.ThrowIfCancellationRequested();
            foreach (var commit in commits) commit();
            Volatile.Write(ref _step, _step + 1);
        }
        finally
        {
            Volatile.Write(ref _updating, 0);
        }
    }

    /// <summary>
    /// Computes parameter <paramref name="index"/>'s update for step <paramref name="step"/> (1 for the first) without
    /// writing anything: the returned action writes the parameter and its state, and cannot fail.
    /// </summary>
    private protected abstract ValueTask<Action> ComputeUpdateAsync(IAsyncEngine engine, int index, int step,
        Tensor<T> parameter, Tensor<T> gradient, CancellationToken cancellationToken);

    private protected static T Scalar(double value) => MathHelper.GetNumericOperations<T>().FromDouble(value);
}

/// <summary>SGD, with optional momentum: see <see cref="AsyncTrainingSteps.SgdMomentumStepAsync{T}"/>.</summary>
public sealed class AsyncSgd<T> : AsyncOptimizer<T>
{
    private readonly T _learningRate;
    private readonly T _momentum;
    private readonly bool _hasMomentum;
    private readonly List<Tensor<T>> _velocities = new();

    /// <summary>Creates the optimizer.</summary>
    public AsyncSgd(double learningRate, double momentum = 0.0)
    {
        AsyncTrainingSteps.ValidateLearningRate(learningRate, nameof(learningRate));
        AsyncTrainingSteps.ValidateSgdMomentum(momentum, nameof(momentum));
        _learningRate = Scalar(learningRate);
        _momentum = Scalar(momentum);
        _hasMomentum = momentum != 0.0;
    }

    private protected override async ValueTask<Action> ComputeUpdateAsync(IAsyncEngine engine, int index, int step,
        Tensor<T> parameter, Tensor<T> gradient, CancellationToken cancellationToken)
    {
        if (!_hasMomentum)
            return await AsyncTrainingSteps.ComputeSgdStepAsync(engine, parameter, gradient, _learningRate, cancellationToken).ConfigureAwait(false);
        bool initialize = index >= _velocities.Count;
        var velocity = initialize ? new Tensor<T>(parameter._shape) : _velocities[index];
        var commit = await AsyncTrainingSteps.ComputeSgdMomentumStepAsync(engine, parameter, gradient, velocity, _learningRate,
            _momentum, cancellationToken).ConfigureAwait(false);
        if (!initialize) return commit;
        return () => { commit(); _velocities.Add(velocity); };
    }
}

/// <summary>Adam: see <see cref="AsyncTrainingSteps.AdamStepAsync{T}"/>.</summary>
public sealed class AsyncAdam<T> : AsyncOptimizer<T>
{
    private readonly T _learningRate, _beta1, _beta2, _epsilon;
    private readonly List<(Tensor<T> M, Tensor<T> V)> _moments = new();

    /// <summary>Creates the optimizer.</summary>
    public AsyncAdam(double learningRate = 1e-3, double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8)
    {
        AsyncTrainingSteps.ValidateLearningRate(learningRate, nameof(learningRate));
        AsyncTrainingSteps.ValidateAdamHyperparameters(beta1, beta2, epsilon);
        _learningRate = Scalar(learningRate);
        _beta1 = Scalar(beta1);
        _beta2 = Scalar(beta2);
        _epsilon = Scalar(epsilon);
    }

    private protected override async ValueTask<Action> ComputeUpdateAsync(IAsyncEngine engine, int index, int step,
        Tensor<T> parameter, Tensor<T> gradient, CancellationToken cancellationToken)
    {
        bool initialize = index >= _moments.Count;
        var (m, v) = initialize ? (new Tensor<T>(parameter._shape), new Tensor<T>(parameter._shape)) : _moments[index];
        var commit = await AsyncTrainingSteps.ComputeAdamStepAsync(engine, parameter, gradient, m, v, step, _learningRate,
            _beta1, _beta2, _epsilon, cancellationToken).ConfigureAwait(false);
        if (!initialize) return commit;
        return () => { commit(); _moments.Add((m, v)); };
    }
}
