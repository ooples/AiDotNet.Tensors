// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation;

// What AsyncTrainingSteps.StepAsync needs from the plan (#1811), and the routed step itself: the forward and backward
// of the plan's structural steps with every plain operation (and its gradient) awaited on an IAsyncEngine.
internal sealed partial class CompiledTrainingPlan<T>
{
    /// <summary>Whether the plan updates its own parameters in <see cref="Step"/> (a configured optimizer).</summary>
    internal bool HasConfiguredOptimizer => _optimizerUpdate is not null;

    /// <summary>The engine the plan's steps run on.</summary>
    internal IEngine StepEngine => _engine;

    // Routed steps still running, and whether Dispose deferred its teardown to the last of them: Dispose cannot wait for
    // one (in a browser that wait would block the event loop the step needs). Guarded by _routedLock.
    private readonly object _routedLock = new();
    private int _routedInFlight;
    private bool _disposeDeferred;

    /// <summary>
    /// Why <see cref="StepRoutedAsync"/> cannot reproduce <see cref="Step"/> for this plan, or null when it can. The
    /// routed step walks the plan's structural steps (<see cref="CompiledStep{T}"/>, the same ones a saved plan is
    /// rebuilt from) forward, then their backward functions in reverse. A plan whose step does more than that, or
    /// whose steps share buffers, keeps the synchronous forward and backward.
    /// </summary>
    internal string? RoutedStepBlocker
    {
        get
        {
            if (_forwardSteps is not { Length: > 0 } steps) return "the plan keeps no structural steps";
            if (_dataForwardReplay is not null) return "the forward replays a heterogeneous data path";
            if (_checkpointing is not null) return "the plan recomputes checkpointed activations";
            if (_lossScaling is not null) return "the plan scales its loss";
            if (_preForwardParamTransform is not null) return "the optimizer transforms the weights before the forward";
            if (_gradientExchange is not null) return "the plan exchanges gradients";
            if (_weightNormWorkspace is not null) return "the plan shares a weight-norm workspace";
            var outputs = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
            var parameters = new HashSet<Tensor<T>>(_parameters, ReferenceEqualityComparer<Tensor<T>>.Instance);
            foreach (var step in steps)
            {
                // A buffer written by two steps, or in place over an input or a parameter, has no single gradient.
                if (!outputs.Add(step.OutputBuffer) || parameters.Contains(step.OutputBuffer)
                    || Array.IndexOf(step.Inputs, step.OutputBuffer) >= 0)
                    return $"step {step.OpName} writes a buffer another tensor of the step uses";
            }
            if (!outputs.Contains(_lossOutput)) return "the loss is not a step's output";
            var needed = NeededSteps(steps);
            for (int i = 0; i < steps.Length; i++)
                if (needed[i] && steps[i].BackwardFn is null && !steps[i].RecordedUnderNoGrad)
                    return $"step {steps[i].OpName} has no backward function";
            return null;
        }
    }

    // Steps on a path from a trained parameter: only their gradients reach the update.
    private bool[] NeededSteps(CompiledStep<T>[] steps)
    {
        var reaching = new HashSet<Tensor<T>>(_parameters, ReferenceEqualityComparer<Tensor<T>>.Instance);
        var needed = new bool[steps.Length];
        for (int i = 0; i < steps.Length; i++)
        {
            if (steps[i].RecordedUnderNoGrad) continue;
            foreach (var input in steps[i].Inputs)
            {
                if (!reaching.Contains(input)) continue;
                needed[i] = true;
                reaching.Add(steps[i].OutputBuffer);
                break;
            }
        }
        return needed;
    }

    /// <summary>
    /// One training step with its forward, backward and parameter update awaited on <paramref name="engine"/>: each
    /// structural step that is a plain engine operation runs as that operation's async twin, and so does its gradient;
    /// every other step, and its backward function, runs on the plan's engine. The gradients are written into the
    /// plan's (<see cref="Gradients"/>), then <paramref name="optimizer"/> updates the parameters. Calls to one plan
    /// must not overlap. Requires <see cref="RoutedStepBlocker"/> to be null.
    /// </summary>
    internal ValueTask<Tensor<T>> StepRoutedAsync(IAsyncEngine engine, AsyncOptimizer<T> optimizer, CancellationToken cancellationToken)
    {
        if (RoutedStepBlocker is { } blocker) throw new InvalidOperationException("The step cannot be routed: " + blocker + ".");
        lock (_routedLock)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(CompiledTrainingPlan<T>));
            _routedInFlight++;
        }
        return RunRoutedAsync(engine, optimizer, cancellationToken);
    }

    private async ValueTask<Tensor<T>> RunRoutedAsync(IAsyncEngine engine, AsyncOptimizer<T> optimizer, CancellationToken cancellationToken)
    {
        try
        {
            if (_forwardSteps is not { } steps)
                throw new InvalidOperationException("The step cannot be routed: the plan keeps no structural steps.");
            var needed = NeededSteps(steps);

            // Forward.
            for (int i = 0; i < steps.Length; i++)
            {
                ThrowIfStopping(cancellationToken);
                var step = steps[i];
                ValueTask<Tensor<T>>? routed;
                using (GraphMode.SuspendRecording())
                    routed = AsyncStepRouting.TryStart(engine, step, cancellationToken);
                if (routed is { } pending)
                {
                    var result = await pending.ConfigureAwait(false);
                    if (AsyncStepRouting.TryWrite(result, step.OutputBuffer)) continue;
                }
                using (GraphMode.SuspendRecording())
                    step.Execute(_engine, step.OutputBuffer);
            }

            // Backward, from the loss seed.
            var grads = new Dictionary<Tensor<T>, Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance)
            {
                [_lossOutput] = new Tensor<T>(_lossGradSeed.ToArray(), (int[])_lossGradSeed._shape.Clone()),
            };
            var reaching = new HashSet<Tensor<T>>(_parameters, ReferenceEqualityComparer<Tensor<T>>.Instance);
            for (int i = 0; i < steps.Length; i++)
                if (needed[i]) reaching.Add(steps[i].OutputBuffer);
            for (int i = steps.Length - 1; i >= 0; i--)
            {
                var step = steps[i];
                if (!needed[i] || step.RecordedUnderNoGrad || step.BackwardFn is not { } backward) continue;
                if (!grads.TryGetValue(step.OutputBuffer, out var gradOutput)) continue;
                ThrowIfStopping(cancellationToken);
                var wanted = new bool[step.Inputs.Length];
                for (int j = 0; j < wanted.Length; j++) wanted[j] = reaching.Contains(step.Inputs[j]);
                ValueTask<Tensor<T>?[]>? routed;
                using (GraphMode.SuspendRecording())
                    routed = AsyncBackwardRouting.TryStart(engine, step, gradOutput, wanted, cancellationToken);
                if (routed is { } pending)
                {
                    var inputGrads = await pending.ConfigureAwait(false);
                    using (GraphMode.SuspendRecording())
                        for (int j = 0; j < inputGrads.Length; j++)
                            if (wanted[j] && inputGrads[j] is { } gradient)
                                DifferentiableOps.AccumulateGrad(grads, step.Inputs[j], gradient, _engine);
                    continue;
                }
                using (GraphMode.SuspendRecording())
                    backward(gradOutput, step.Inputs, step.OutputBuffer, step.SavedState ?? Array.Empty<object>(), _engine, grads);
            }

            // The plan's gradients, then the update.
            var parameterGrads = new Tensor<T>[_parameters.Length];
            var planGrads = Gradients;
            for (int i = 0; i < _parameters.Length; i++)
            {
                var gradient = grads.TryGetValue(_parameters[i], out var g) ? g : new Tensor<T>((int[])_parameters[i]._shape.Clone());
                if (i < planGrads.Length && planGrads[i] is { } target && target.Length == gradient.Length)
                {
                    if (gradient.IsContiguous && target.IsContiguous)
                    {
                        gradient.AsSpan().CopyTo(target.AsWritableSpan());
                        target.IncrementVersion();
                    }
                    else
                    {
                        target.CopyFromArray(gradient.ToArray());
                    }
                }
                parameterGrads[i] = gradient;
            }
            ThrowIfStopping(cancellationToken);
            await optimizer.UpdateAsync(engine, _parameters, parameterGrads, cancellationToken).ConfigureAwait(false);
            return _lossOutput;
        }
        finally
        {
            bool teardown;
            lock (_routedLock)
            {
                teardown = --_routedInFlight == 0 && _disposeDeferred;
                if (teardown) _disposeDeferred = false;
            }
            if (teardown)
                CompiledInferencePlan<T>.BestEffortTeardown(DisposeCore, "finish deferred training plan disposal");
        }
    }

    // No step starts once Dispose has begun; the buffers stay valid until the step ends.
    private void ThrowIfStopping(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (Volatile.Read(ref _disposed)) throw new ObjectDisposedException(nameof(CompiledTrainingPlan<T>));
    }

    // Dispose's entry: marks the plan disposed, and tears it down now or, while a routed step runs, when it ends.
    private bool BeginDispose()
    {
        lock (_routedLock)
        {
            if (_disposed) return false;
            _disposed = true;
            if (_routedInFlight == 0) return true;
            _disposeDeferred = true;
            return false;
        }
    }
}
