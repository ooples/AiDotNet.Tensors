using System.Runtime.CompilerServices;

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// Analyzes tensor lifetimes in a computation graph to enable memory reuse.
/// Given a sequence of operations with their input/output tensor IDs,
/// computes the live range [firstUse, lastUse] for each tensor and determines
/// which tensors can share the same workspace slot (non-overlapping lifetimes).
/// </summary>
/// <remarks>
/// <para>
/// This is the foundation for beating PyTorch's memory efficiency. PyTorch's
/// caching allocator assigns a separate memory block per tensor. By analyzing
/// lifetimes, we can reuse memory: if tensor A is dead before tensor B is born,
/// they can share the same workspace slot.
/// </para>
/// <para>
/// The algorithm uses interval graph coloring (equivalent to register allocation):
/// 1. Compute live ranges for each tensor
/// 2. Sort by start time
/// 3. Greedily assign to slots, reusing slots from dead tensors
/// </para>
/// </remarks>
public sealed class TensorLifetimeAnalyzer
{
    /// <summary>
    /// Represents an operation in the computation graph.
    /// </summary>
    public readonly struct Operation
    {
        /// <summary>Tensor IDs consumed (read) by this operation.</summary>
        public readonly int[] Inputs;

        /// <summary>Tensor IDs produced (written) by this operation.</summary>
        public readonly int[] Outputs;

        /// <summary>Element count for each output tensor.</summary>
        public readonly int[] OutputSizes;

        /// <summary>
        /// Whether this operation can execute in-place (output overwrites first input).
        /// Only valid when Outputs.Length == 1 and Inputs.Length >= 1 and output size == first input size.
        /// </summary>
        public readonly bool CanExecuteInPlace;

        public Operation(int[] inputs, int[] outputs, int[] outputSizes, bool canExecuteInPlace = false)
        {
            Inputs = inputs;
            Outputs = outputs;
            OutputSizes = outputSizes;
            CanExecuteInPlace = canExecuteInPlace;
        }
    }

    /// <summary>
    /// Represents the live range of a tensor: [FirstUse, LastUse] in operation indices.
    /// </summary>
    public readonly struct LiveRange
    {
        /// <summary>Operation index where this tensor is first produced.</summary>
        public readonly int FirstUse;

        /// <summary>Operation index where this tensor is last consumed.</summary>
        public readonly int LastUse;

        /// <summary>Number of elements in this tensor.</summary>
        public readonly int Size;

        /// <summary>The workspace slot assigned to this tensor (-1 if not assigned).</summary>
        public readonly int SlotId;

        public LiveRange(int firstUse, int lastUse, int size, int slotId = -1)
        {
            FirstUse = firstUse;
            LastUse = lastUse;
            Size = size;
            SlotId = slotId;
        }

        /// <summary>Returns true if this tensor is alive at the given operation index.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public bool IsAliveAt(int opIndex) => opIndex >= FirstUse && opIndex <= LastUse;

        /// <summary>Returns true if this live range overlaps with another.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public bool Overlaps(LiveRange other) => FirstUse <= other.LastUse && other.FirstUse <= LastUse;
    }

    /// <summary>
    /// Result of the workspace slot assignment, mapping tensor IDs to workspace slots.
    /// </summary>
    public sealed class AllocationPlan
    {
        /// <summary>Live range for each tensor ID.</summary>
        public LiveRange[] LiveRanges { get; }

        /// <summary>Workspace slot ID assigned to each tensor ID.</summary>
        public int[] SlotAssignments { get; }

        /// <summary>Size (element count) of each workspace slot.</summary>
        public int[] SlotSizes { get; }

        /// <summary>Total number of workspace slots needed.</summary>
        public int SlotCount { get; }

        /// <summary>Total elements without reuse (sum of all tensor sizes).</summary>
        public int TotalElementsWithoutReuse { get; }

        /// <summary>Total elements with reuse (sum of slot sizes).</summary>
        public int TotalElementsWithReuse { get; }

        /// <summary>Memory savings ratio: 1 - (withReuse / withoutReuse).</summary>
        public double SavingsRatio => TotalElementsWithoutReuse > 0
            ? 1.0 - (double)TotalElementsWithReuse / TotalElementsWithoutReuse
            : 0.0;

        /// <summary>
        /// Operations that can execute in-place (output overwrites input).
        /// Key: operation index, Value: (inputTensorId, outputTensorId) that share a slot.
        /// </summary>
        public Dictionary<int, (int InputTensorId, int OutputTensorId)> InPlaceOps { get; }

        internal AllocationPlan(LiveRange[] liveRanges, int[] slotAssignments, int[] slotSizes,
            Dictionary<int, (int, int)>? inPlaceOps = null)
        {
            LiveRanges = liveRanges;
            SlotAssignments = slotAssignments;
            SlotSizes = slotSizes;
            SlotCount = slotSizes.Length;
            TotalElementsWithoutReuse = 0;
            foreach (var lr in liveRanges)
                TotalElementsWithoutReuse += lr.Size;
            TotalElementsWithReuse = 0;
            foreach (int s in slotSizes)
                TotalElementsWithReuse += s;
            InPlaceOps = inPlaceOps ?? new Dictionary<int, (int, int)>();
        }
    }

    /// <summary>
    /// Analyzes a sequence of operations and computes an optimal allocation plan
    /// that minimizes workspace memory by reusing slots for non-overlapping tensors.
    /// </summary>
    /// <param name="operations">Ordered sequence of operations in the computation graph.</param>
    /// <param name="tensorCount">Total number of unique tensor IDs used across all operations.</param>
    /// <param name="inputTensorIds">Tensor IDs that are external inputs (not produced by any operation).
    /// These are excluded from workspace allocation since they're owned by the caller.</param>
    /// <returns>An allocation plan mapping tensor IDs to workspace slots.</returns>
    public static AllocationPlan Analyze(ReadOnlySpan<Operation> operations, int tensorCount, ReadOnlySpan<int> inputTensorIds)
    {
        // Step 1: Compute live ranges
        var liveRanges = ComputeLiveRanges(operations, tensorCount);

        // Step 2: Mark input tensors as excluded (pooled to avoid temporary heap arrays)
        bool[] isInput = System.Buffers.ArrayPool<bool>.Shared.Rent(tensorCount);
        int[] sortedIds = System.Buffers.ArrayPool<int>.Shared.Rent(tensorCount);
        int[] firstUses = System.Buffers.ArrayPool<int>.Shared.Rent(tensorCount);
        int[] slotSizeBuf = System.Buffers.ArrayPool<int>.Shared.Rent(Math.Max(16, tensorCount));
        int[] slotLastUseBuf = System.Buffers.ArrayPool<int>.Shared.Rent(Math.Max(16, tensorCount));
        try
        {
            Array.Clear(isInput, 0, tensorCount);
            for (int i = 0; i < inputTensorIds.Length; i++)
            {
                int id = inputTensorIds[i];
                if ((uint)id < (uint)tensorCount)
                    isInput[id] = true;
            }

            // Step 3: Greedy interval coloring — sort tensor IDs by first use with zero closure/delegate allocs
            for (int i = 0; i < tensorCount; i++)
            {
                sortedIds[i] = i;
                firstUses[i] = liveRanges[i].FirstUse;
            }
            Array.Sort(firstUses, sortedIds, 0, tensorCount);

            var slotAssignments = new int[tensorCount];
            for (int i = 0; i < slotAssignments.Length; i++) slotAssignments[i] = -1;

            int slotCount = 0;
            for (int idx = 0; idx < tensorCount; idx++)
            {
                int tensorId = sortedIds[idx];
                if (isInput[tensorId]) continue;

                var lr = liveRanges[tensorId];
                if (lr.Size == 0) continue; // Skip zero-size tensors

                int bestSlot = -1;
                int bestWaste = int.MaxValue;

                for (int s = 0; s < slotCount; s++)
                {
                    if (slotLastUseBuf[s] < lr.FirstUse)
                    {
                        int slotSize = slotSizeBuf[s];
                        int waste = slotSize >= lr.Size
                            ? slotSize - lr.Size
                            : (lr.Size - slotSize) + (int.MaxValue / 2);
                        if (waste < bestWaste)
                        {
                            bestWaste = waste;
                            bestSlot = s;
                        }
                    }
                }

                if (bestSlot >= 0)
                {
                    slotAssignments[tensorId] = bestSlot;
                    if (lr.Size > slotSizeBuf[bestSlot])
                        slotSizeBuf[bestSlot] = lr.Size;
                    slotLastUseBuf[bestSlot] = lr.LastUse;
                }
                else
                {
                    int newSlot = slotCount++;
                    slotAssignments[tensorId] = newSlot;
                    slotSizeBuf[newSlot] = lr.Size;
                    slotLastUseBuf[newSlot] = lr.LastUse;
                }
            }

            var slotSizes = new int[slotCount];
            if (slotCount > 0)
                Array.Copy(slotSizeBuf, 0, slotSizes, 0, slotCount);

            // Step 4: Detect in-place opportunities
            var inPlaceOps = new Dictionary<int, (int, int)>();
            for (int opIdx = 0; opIdx < operations.Length; opIdx++)
            {
                ref readonly var op = ref operations[opIdx];
                if (!op.CanExecuteInPlace || op.Inputs.Length == 0 || op.Outputs.Length == 0)
                    continue;

                int inputId = op.Inputs[0];
                int outputId = op.Outputs[0];

                if ((uint)inputId >= (uint)tensorCount || (uint)outputId >= (uint)tensorCount)
                    continue;
                if (isInput[inputId]) continue; // Can't overwrite external inputs

                var inputRange = liveRanges[inputId];
                var outputRange = liveRanges[outputId];

                if (inputRange.LastUse == opIdx && inputRange.Size == outputRange.Size &&
                    slotAssignments[inputId] >= 0 && slotAssignments[outputId] >= 0)
                {
                    int inputSlot = slotAssignments[inputId];

                    bool slotIsSafe = true;
                    for (int t = 0; t < tensorCount; t++)
                    {
                        if (t == inputId || t == outputId) continue;
                        if (slotAssignments[t] != inputSlot) continue;
                        var tRange = liveRanges[t];
                        if (tRange.FirstUse < outputRange.LastUse && outputRange.FirstUse < tRange.LastUse)
                        {
                            slotIsSafe = false;
                            break;
                        }
                    }

                    if (slotIsSafe)
                    {
                        slotAssignments[outputId] = inputSlot;
                        inPlaceOps[opIdx] = (inputId, outputId);
                    }
                }
            }

            // Recompute slot sizes after in-place reassignment to remove inflated counts
            if (inPlaceOps.Count > 0)
            {
                Array.Clear(slotSizes, 0, slotSizes.Length);
                for (int tid = 0; tid < tensorCount; tid++)
                {
                    int slot = slotAssignments[tid];
                    if ((uint)slot < (uint)slotSizes.Length)
                    {
                        int sz = liveRanges[tid].Size;
                        if (sz > slotSizes[slot])
                            slotSizes[slot] = sz;
                    }
                }
            }

            return new AllocationPlan(liveRanges, slotAssignments, slotSizes, inPlaceOps);
        }
        finally
        {
            System.Buffers.ArrayPool<bool>.Shared.Return(isInput);
            System.Buffers.ArrayPool<int>.Shared.Return(sortedIds);
            System.Buffers.ArrayPool<int>.Shared.Return(firstUses);
            System.Buffers.ArrayPool<int>.Shared.Return(slotSizeBuf);
            System.Buffers.ArrayPool<int>.Shared.Return(slotLastUseBuf);
        }
    }

    /// <summary>
    /// Computes live ranges for all tensors given a sequence of operations.
    /// </summary>
    private static LiveRange[] ComputeLiveRanges(ReadOnlySpan<Operation> operations, int tensorCount)
    {
        int[] firstUse = System.Buffers.ArrayPool<int>.Shared.Rent(tensorCount);
        int[] lastUse = System.Buffers.ArrayPool<int>.Shared.Rent(tensorCount);
        int[] sizes = System.Buffers.ArrayPool<int>.Shared.Rent(tensorCount);
        try
        {
            for (int i = 0; i < tensorCount; i++)
            {
                firstUse[i] = int.MaxValue;
                lastUse[i] = -1;
                sizes[i] = 0;
            }

            for (int opIdx = 0; opIdx < operations.Length; opIdx++)
            {
                ref readonly var op = ref operations[opIdx];

                var outputs = op.Outputs;
                var outputSizes = op.OutputSizes;
                for (int i = 0; i < outputs.Length; i++)
                {
                    int tid = outputs[i];
                    if ((uint)tid >= (uint)tensorCount) continue;
                    if (opIdx < firstUse[tid]) firstUse[tid] = opIdx;
                    if (opIdx > lastUse[tid]) lastUse[tid] = opIdx;
                    if (i < outputSizes.Length)
                        sizes[tid] = outputSizes[i];
                }

                var inputs = op.Inputs;
                for (int i = 0; i < inputs.Length; i++)
                {
                    int tid = inputs[i];
                    if ((uint)tid >= (uint)tensorCount) continue;
                    if (opIdx < firstUse[tid]) firstUse[tid] = opIdx;
                    if (opIdx > lastUse[tid]) lastUse[tid] = opIdx;
                }
            }

            var ranges = new LiveRange[tensorCount];
            for (int i = 0; i < tensorCount; i++)
            {
                ranges[i] = new LiveRange(
                    firstUse[i] == int.MaxValue ? 0 : firstUse[i],
                    lastUse[i] == -1 ? 0 : lastUse[i],
                    sizes[i]);
            }

            return ranges;
        }
        finally
        {
            System.Buffers.ArrayPool<int>.Shared.Return(firstUse);
            System.Buffers.ArrayPool<int>.Shared.Return(lastUse);
            System.Buffers.ArrayPool<int>.Shared.Return(sizes);
        }
    }

    /// <summary>
    /// Convenience method: creates a TensorWorkspace from an allocation plan.
    /// </summary>
    public static TensorWorkspace<T> CreateWorkspace<T>(AllocationPlan plan, int[][] slotShapes)
    {
        if (slotShapes.Length < plan.SlotCount)
            throw new ArgumentException(
                $"slotShapes length ({slotShapes.Length}) must be >= SlotCount ({plan.SlotCount}).",
                nameof(slotShapes));

        var workspace = new TensorWorkspace<T>();
        for (int i = 0; i < plan.SlotCount; i++)
        {
            workspace.Register(slotShapes[i]);
        }
        workspace.Allocate();
        return workspace;
    }
}
