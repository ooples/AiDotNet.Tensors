using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Optimization;

/// <summary>
/// Reorders independent operations to maximize cache line reuse between
/// producer and consumer. If op A writes tensor X and op C reads X, but
/// independent op B runs between them, X is evicted from cache by B's
/// working set. Pulling C closer to A (A→C→B when B is independent)
/// keeps X hot in L1/L2.
///
/// <para><b>Algorithm:</b></para>
/// <list type="number">
/// <item>Build the DAG of op dependencies from step inputs/outputs.</item>
/// <item>For each tensor, identify its producer step and consumer steps.</item>
/// <item>When a consumer is separated from its producer by independent ops,
/// move it closer while preserving all dependency edges.</item>
/// </list>
///
/// <para>This is a local reordering (greedy, single-pass) — not a full
/// topological-sort-based scheduler. It captures the common case in
/// diffusion UNets where residual-add and skip-connection ops create
/// large gaps between producer and consumer.</para>
/// </summary>
internal sealed class OperatorReorderingPass : ICpuOptimizationPass
{
    public string Name => "OperatorReordering";
    public bool IsEnabled => true;

    public CompiledStep<T>[]? TryOptimize<T>(CompiledStep<T>[] steps, IEngine engine)
    {
        int count = steps.Length;
        if (count < 4) return null; // Not worth reordering tiny plans

        // Phase 1: Map each output tensor to its producer step index using reference identity.
        var refComparer = ReferenceEqualityComparer<Tensor<T>>.Instance;
        var producerOf = new Dictionary<Tensor<T>, int>(count, refComparer);
        for (int i = 0; i < count; i++)
            producerOf[steps[i].OutputBuffer] = i;

        // Phase 2: Greedy pull-forward on a lazily-cloned working array (zero HashSet<int> allocations).
        CompiledStep<T>[]? reordered = null;

        for (int pass = 0; pass < 2; pass++) // Two passes to catch cascading opportunities
        {
            var cur = reordered ?? steps;
            for (int i = 1; i < count; i++)
            {
                var step = cur[i];
                var stepInputs = step.Inputs;

                // Find the latest producer directly from producerOf (O(Inputs.Length), 0 allocations).
                int latestProducer = -1;
                for (int j = 0; j < stepInputs.Length; j++)
                {
                    if (producerOf.TryGetValue(stepInputs[j], out int prodIdx) && prodIdx != i && prodIdx > latestProducer)
                        latestProducer = prodIdx;
                }

                if (latestProducer < 0 || latestProducer >= i - 1) continue; // Leaf or already adjacent

                // Can we move step i to position (latestProducer + 1)?
                // Check that no step between latestProducer+1 and i depends on step i's output.
                int targetPos = latestProducer + 1;
                bool canMove = true;
                var stepOutput = step.OutputBuffer;

                for (int k = targetPos; k < i; k++)
                {
                    // A view shares the effects of a write through any other
                    // wrapper. Do not cross a write to an input or to our output.
                    var other = cur[k];
                    if (other.OutputBuffer.SharesStorageWith(stepOutput)) { canMove = false; break; }
                    for (int j = 0; j < stepInputs.Length; j++)
                    {
                        if (stepInputs[j].SharesStorageWith(other.OutputBuffer))
                        {
                            canMove = false;
                            break;
                        }
                    }
                    if (!canMove) break;
                    var kInputs = other.Inputs;
                    for (int j = 0; j < kInputs.Length; j++)
                    {
                        if (kInputs[j].SharesStorageWith(stepOutput))
                        {
                            canMove = false;
                            break;
                        }
                    }
                    if (!canMove) break;
                }

                if (canMove && targetPos < i)
                {
                    if (reordered is null)
                    {
                        reordered = (CompiledStep<T>[])steps.Clone();
                        cur = reordered;
                    }
                    // Shift [targetPos .. i-1] right by 1 and place step at targetPos.
                    Array.Copy(cur, targetPos, cur, targetPos + 1, i - targetPos);
                    cur[targetPos] = step;

                    // Update producerOf only for the shifted range [targetPos .. i], preserving any later writer (> i).
                    for (int k = targetPos; k <= i; k++)
                    {
                        var buf = cur[k].OutputBuffer;
                        if (!producerOf.TryGetValue(buf, out int existing) || existing <= i)
                            producerOf[buf] = k;
                    }
                }
            }
            if (reordered is null) break; // Pass 0 made no moves -> pass 1 cannot either
        }

        return reordered;
    }

    /// <summary>Reference-equality comparer for tensor identity tracking.</summary>
    private sealed class ReferenceEqualityComparer<TItem> : IEqualityComparer<TItem> where TItem : class
    {
        public static readonly ReferenceEqualityComparer<TItem> Instance = new();
        public bool Equals(TItem? x, TItem? y) => ReferenceEquals(x, y);
        public int GetHashCode(TItem obj) => RuntimeHelpers.GetHashCode(obj);
    }
}
