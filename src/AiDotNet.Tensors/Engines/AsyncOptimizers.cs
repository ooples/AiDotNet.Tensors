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
    /// <summary>Updates each parameter in place from its gradient.</summary>
    public async ValueTask UpdateAsync(IAsyncEngine engine, IReadOnlyList<Tensor<T>> parameters, IReadOnlyList<Tensor<T>> gradients,
        CancellationToken cancellationToken = default)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (gradients is null) throw new ArgumentNullException(nameof(gradients));
        if (parameters.Count != gradients.Count)
            throw new ArgumentException("Every parameter needs exactly one gradient.", nameof(gradients));
        BeginStep(parameters.Count);
        for (int i = 0; i < parameters.Count; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            await UpdateParameterAsync(engine, i, parameters[i], gradients[i], cancellationToken).ConfigureAwait(false);
        }
    }

    /// <summary>Called once per step, before the first parameter.</summary>
    private protected virtual void BeginStep(int parameterCount)
    {
    }

    /// <summary>Updates parameter <paramref name="index"/> in place.</summary>
    private protected abstract ValueTask UpdateParameterAsync(IAsyncEngine engine, int index, Tensor<T> parameter, Tensor<T> gradient,
        CancellationToken cancellationToken);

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
        _learningRate = Scalar(learningRate);
        _momentum = Scalar(momentum);
        _hasMomentum = momentum != 0.0;
    }

    private protected override ValueTask UpdateParameterAsync(IAsyncEngine engine, int index, Tensor<T> parameter, Tensor<T> gradient,
        CancellationToken cancellationToken)
    {
        if (!_hasMomentum) return engine.SgdStepAsync(parameter, gradient, _learningRate, cancellationToken);
        while (_velocities.Count <= index) _velocities.Add(new Tensor<T>(parameter._shape));
        return engine.SgdMomentumStepAsync(parameter, gradient, _velocities[index], _learningRate, _momentum, cancellationToken);
    }
}

/// <summary>Adam: see <see cref="AsyncTrainingSteps.AdamStepAsync{T}"/>.</summary>
public sealed class AsyncAdam<T> : AsyncOptimizer<T>
{
    private readonly T _learningRate, _beta1, _beta2, _epsilon;
    private readonly List<(Tensor<T> M, Tensor<T> V)> _moments = new();
    private int _step;

    /// <summary>Creates the optimizer.</summary>
    public AsyncAdam(double learningRate = 1e-3, double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8)
    {
        _learningRate = Scalar(learningRate);
        _beta1 = Scalar(beta1);
        _beta2 = Scalar(beta2);
        _epsilon = Scalar(epsilon);
    }

    /// <summary>Steps taken so far.</summary>
    public int StepCount => _step;

    private protected override void BeginStep(int parameterCount) => _step++;

    private protected override ValueTask UpdateParameterAsync(IAsyncEngine engine, int index, Tensor<T> parameter, Tensor<T> gradient,
        CancellationToken cancellationToken)
    {
        while (_moments.Count <= index) _moments.Add((new Tensor<T>(parameter._shape), new Tensor<T>(parameter._shape)));
        var (m, v) = _moments[index];
        return engine.AdamStepAsync(parameter, gradient, m, v, _step, _learningRate, _beta1, _beta2, _epsilon, cancellationToken);
    }
}
