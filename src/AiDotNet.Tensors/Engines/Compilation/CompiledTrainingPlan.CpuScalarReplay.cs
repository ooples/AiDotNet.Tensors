// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation;

internal sealed partial class CompiledTrainingPlan<T>
{
    // A scalar add or multiply needs neither x nor y for its own derivative. When its
    // only reader needs y for the derivative, keeping y until backward costs an
    // activation per layer. Recompute it with the original recorded delegate just
    // before that reader instead. In an exact GELU this keeps the expensive Erf and
    // its original input x, and permits reuse of the three cheap scaled/offset values.
    private static int PoolScalarOutputs(List<CompiledStep<T>> steps, Dictionary<Tensor<T>, int> producers,
        Dictionary<Tensor<T>, List<int>> readers, HashSet<Tensor<T>> unsafeTensors, Dictionary<object, int> storageUsers,
        HashSet<int> fusedAway, HashSet<Tensor<T>> pooled, Dictionary<int, List<CompiledStep<T>>> refresh)
    {
        // Share equal-length arrays only. A specialized kernel may operate over the
        // full backing array. Leave small scalars alone to avoid replay overhead.
        var candidates = new Dictionary<int, List<(int Start, int End)>>();
        foreach (var pair in producers)
        {
            int index = pair.Value;
            var output = pair.Key;
            var step = steps[index];
            if (output.Length < 16384 || step.Inputs.Length != 1 || step.SavedState is not { Length: 1 }
                || step.SavedState[0] is not T || step.CheckpointSegment >= 0 || step.ReplaysHostState
                || step.RecordedUnderNoGrad || step.DifferentiableInputIndices is not null || fusedAway.Contains(index)
                || (step.BackwardFn != BackwardFunctions<T>.MultiplyScalarBackward && step.BackwardFn != BackwardFunctions<T>.AddScalarBackward)
                || step.Execute.Method.DeclaringType?.DeclaringType != typeof(CpuEngine)
                || !output.IsContiguous || output.IsView || output._storageOffset != 0 || pooled.Contains(output)
                || storageUsers[output._storage] != 1 || unsafeTensors.Contains(output)
                || !readers.TryGetValue(output, out var uses) || uses.Count != 1 || uses[0] <= index || fusedAway.Contains(uses[0]))
                continue;

            // Both the source and the output must have one writer, no aliases, and
            // no in-place updates. The source must retain its storage across backward.
            var input = step.Inputs[0];
            if (!producers.TryGetValue(input, out int writer) || writer >= index || fusedAway.Contains(writer)
                || unsafeTensors.Contains(input) || pooled.Contains(input) || input.IsView || input._storageOffset != 0
                || storageUsers[input._storage] != 1 || steps[writer].CheckpointSegment >= 0)
                continue;
            var reader = steps[uses[0]];
            if (reader.CheckpointSegment >= 0 || reader.ReplaysHostState || reader.RecordedUnderNoGrad
                || reader.DifferentiableInputIndices is not null || reader.Execute.Method.DeclaringType?.DeclaringType != typeof(CpuEngine)
                || (reader.BackwardFn != BackwardFunctions<T>.MultiplyBackward &&
                    !(reader.OpName == "TensorErf" && reader.BackwardFn?.Method.DeclaringType?.DeclaringType == typeof(CpuEngine))))
                continue;
            if (!candidates.TryGetValue(output.Length, out var group))
                candidates.Add(output.Length, group = new List<(int Start, int End)>());
            group.Add((index, uses[0]));
        }

        int count = 0;
        foreach (var group in candidates.Values)
        {
            if (group.Count < 2) continue;
            var slots = new List<List<(int Start, int End)>>();
            foreach (var candidate in group.OrderBy(c => c.Start))
            {
                // The two operands read by a product overlap at its step, so must
                // occupy distinct slots for both the forward and the refresh.
                var slot = slots.Find(s => s[s.Count - 1].End < candidate.Start);
                if (slot is null) slots.Add(slot = new List<(int Start, int End)>());
                slot.Add(candidate);
            }
            foreach (var slot in slots)
            {
                if (slot.Count < 2) continue;
                var array = NewHostScratchArray(steps[slot[0].Start].OutputBuffer.Length);
                foreach (var (start, end) in slot)
                {
                    var output = steps[start].OutputBuffer;
                    using (var view = Tensor<T>.FromMemory(new Memory<T>(array), (int[])output._shape.Clone()))
                        output.RebindStorageFrom(view);
                    pooled.Add(output);
                    if (!refresh.TryGetValue(end, out var replay)) refresh.Add(end, replay = new List<CompiledStep<T>>(2));
                    replay.Add(steps[start]);
                    count++;
                }
            }
        }
        return count;
    }

    private static Action<IEngine> RefreshScalarInputs(List<CompiledStep<T>> replay, Action<IEngine> backward)
    {
        return engine =>
        {
            foreach (var scalar in replay)
            {
                scalar.Execute(engine, scalar.OutputBuffer);
                scalar.OutputBuffer.IncrementVersion();
            }
            backward(engine);
        };
    }
}
