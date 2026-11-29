// Copyright (c) CrowdTrainer LLC. All rights reserved.

namespace AiDotNet.Tensors.Engines.Compilation;

// What AsyncTrainingSteps.StepAsync needs from the plan (#1811).
internal sealed partial class CompiledTrainingPlan<T>
{
    /// <summary>Whether the plan updates its own parameters in <see cref="Step"/> (a configured optimizer).</summary>
    internal bool HasConfiguredOptimizer => _optimizerUpdate is not null;

    /// <summary>The engine the plan's steps run on.</summary>
    internal IEngine StepEngine => _engine;
}
