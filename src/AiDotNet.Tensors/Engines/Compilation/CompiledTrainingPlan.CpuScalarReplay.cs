// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation;

internal sealed partial class CompiledTrainingPlan<T>
{
    private const int MinScalarPooledLength = 16384;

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
            if (output.Length < MinScalarPooledLength || step.Inputs.Length != 1 || step.SavedState is not { Length: 1 }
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
                    !(reader.OpName == "TensorErf" && (reader.BackwardFn?.Method.DeclaringType?.DeclaringType == typeof(CpuEngine) || reader.BackwardFn == BackwardFunctions<T>.ErfBackward))))
                continue;
            if (!candidates.TryGetValue(output.Length, out var group))
                candidates.Add(output.Length, group = new List<(int Start, int End)>());
            group.Add((index, uses[0]));
        }

        int count = 0;
        foreach (var slot in SharedSlots(candidates))
        {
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
        return count + PoolErfChainOutputs(steps, readers, unsafeTensors, storageUsers, fusedAway, pooled, refresh);
    }

    private static IEnumerable<List<(int Start, int End)>> SharedSlots(
        Dictionary<int, List<(int Start, int End)>> byLength) =>
        byLength.Values.Where(group => group.Count > 1).SelectMany(DisjointIntervals).Where(slot => slot.Count > 1);

    private static List<List<(int Start, int End)>> DisjointIntervals(List<(int Start, int End)> group)
    {
        var slots = new List<List<(int Start, int End)>>();
        foreach (var candidate in group.OrderBy(c => c.Start))
        {
            // Two operands read by a product overlap at that step and require
            // distinct slots for both forward evaluation and backward replay.
            var slot = slots.Find(s => s[s.Count - 1].End < candidate.Start);
            if (slot is null) slots.Add(slot = new List<(int Start, int End)>());
            slot.Add(candidate);
        }
        return slots;
    }

    // A canonical exact GELU has two branches, half(x) and 1 + erf(scale(x)).
    // Pool the latter's large intermediate only after checking that both scalar
    // branches can be replayed and the activation has no observer or other user.
    // Give erf its own slot through the product so that its output is available
    // unchanged when backward walks from the product back to the derivative.
    private static int PoolErfChainOutputs(List<CompiledStep<T>> steps,
        Dictionary<Tensor<T>, List<int>> readers, HashSet<Tensor<T>> unsafeTensors, Dictionary<object, int> storageUsers,
        HashSet<int> fusedAway, HashSet<Tensor<T>> pooled, Dictionary<int, List<CompiledStep<T>>> refresh)
    {
        var byLength = new Dictionary<int, List<(int Start, int End)>>();
        foreach (var entry in refresh)
        {
            int index = entry.Key;
            var erf = steps[index];
            var output = erf.OutputBuffer;
            if (erf.OpName != "TensorErf" || entry.Value.Count != 1 || !(CpuEngine.IsErfBackward<T>(erf.BackwardFn, erf.SavedState) || erf.BackwardFn == BackwardFunctions<T>.ErfBackward)
                || !output.IsContiguous || output.IsView || output._storageOffset != 0 || unsafeTensors.Contains(output)
                || storageUsers[output._storage] != 1 || fusedAway.Contains(index) || pooled.Contains(output)
                || !readers.TryGetValue(output, out var uses) || uses.Count != 1 || uses[0] <= index)
                continue;

            var scaled = entry.Value[0];
            var offset = steps[uses[0]];
            if (scaled.BackwardFn != BackwardFunctions<T>.MultiplyScalarBackward
                || offset.BackwardFn != BackwardFunctions<T>.AddScalarBackward || !pooled.Contains(offset.OutputBuffer)
                || !readers.TryGetValue(offset.OutputBuffer, out var products) || products.Count != 1
                || !refresh.TryGetValue(products[0], out var operands) || operands.Count != 2 || !operands.Contains(offset))
                continue;

            int product = products[0];
            var other = ReferenceEquals(operands[0], offset) ? operands[1] : operands[0];
            if (steps[product].BackwardFn != BackwardFunctions<T>.MultiplyBackward
                || other.BackwardFn != BackwardFunctions<T>.MultiplyScalarBackward
                || !ReferenceEquals(scaled.Inputs[0], other.Inputs[0]))
                continue;

            if (!byLength.TryGetValue(output.Length, out var group))
                byLength.Add(output.Length, group = new List<(int Start, int End)>());
            group.Add((index, product));
        }

        int count = 0;
        // The scheduler can interleave the two branches with independent ops.
        // Assign the storage by actual producer and consumer, never by adjacency.
        foreach (var group in SharedSlots(byLength))
        {
            var array = NewHostScratchArray(steps[group[0].Start].OutputBuffer.Length);
            foreach (var (index, product) in group)
            {
                var erf = steps[index];
                var output = erf.OutputBuffer;
                using (var view = Tensor<T>.FromMemory(new Memory<T>(array), (int[])output._shape.Clone()))
                    output.RebindStorageFrom(view);
                pooled.Add(output);
                // The scaled input's forward slot may overlap the other operand
                // of the product. Compute it first, before restoring either operand.
                var operands = refresh[product];
                operands.Insert(0, erf);
                operands.Insert(0, refresh[index][0]);
                count++;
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
