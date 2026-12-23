using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>
/// One complete forward schedule for data branches crossing element types. Cross-type edges are
/// gradient stops; parameter backward remains in the training plan's element type.
/// </summary>
internal sealed class ForwardOnlyHeterogeneousReplay
{
    internal const string UnsupportedScheduleReason =
        "Heterogeneous forward-data replay requires its complete per-node schedule; typed-only checkpoint, frozen-weight, serialization and static-pointer schedules are not supported.";

    private readonly ILazyNode[] _nodes;
    private readonly Action<IEngine>[] _actions;

    private ForwardOnlyHeterogeneousReplay(ILazyNode[] nodes)
    {
        _nodes = nodes;
        var actions = new Action<IEngine>[nodes.Length];
        for (int i = 0; i < nodes.Length; i++)
        {
            if (nodes[i] is ICompiledForwardNode dispatch)
                actions[i] = dispatch.CompileForwardAction();
            else
                throw new NotSupportedException($"No compiled forward dispatch for {nodes[i].OpName}.");
        }
        _actions = actions;
    }

    internal int Count => _actions.Length;

    internal static ForwardOnlyHeterogeneousReplay? Create<T>(IReadOnlyList<ILazyNode> nodes)
    {
        bool allSameType = true;
        bool anyBridgeHasBackward = false;
        for (int i = 0; i < nodes.Count; i++)
        {
            var node = nodes[i];
            if (node is not LazyNode<T>) allSameType = false;
            if (node is ICrossTypeNodeMetadata bridge && bridge.HasBackward)
                anyBridgeHasBackward = true;
        }
        if (allSameType) return null;

        if (anyBridgeHasBackward)
        {
            bool existingFp16 = typeof(T) == typeof(float);
            if (existingFp16)
            {
                for (int i = 0; i < nodes.Count; i++)
                {
                    var node = nodes[i];
                    if (node is LazyNode<float> || node is LazyNode<Half>) continue;
                    if (node is ICrossTypeNodeMetadata cross &&
                        ((cross.InputElementType == typeof(float) && cross.OutputElementType == typeof(Half)) ||
                         (cross.InputElementType == typeof(Half) && cross.OutputElementType == typeof(float))))
                    {
                        continue;
                    }
                    existingFp16 = false;
                    break;
                }
            }
            if (existingFp16) return null;
            throw new NotSupportedException("Differentiable heterogeneous training is supported only by the existing FP32/FP16 path; forward-data cross-type bridges must have no backward.");
        }
        var copy = new ILazyNode[nodes.Count];
        for (int i = 0; i < nodes.Count; i++) copy[i] = nodes[i];
        return new ForwardOnlyHeterogeneousReplay(copy);
    }

    internal void AcquireStorage(TensorStorageLeaseSet leases)
    {
        foreach (var node in _nodes) node.AddStorageLeases(leases);
    }

    internal void DetachOutputs()
    {
        foreach (var node in _nodes) node.ClearOutputLazySource();
    }

    internal void Execute(IEngine engine)
    {
        // This replaces the typed forward schedule. Each action writes its original output slot;
        // none calls Realize, so an input read cannot recursively repeat RNG or an in-place update.
        foreach (var action in _actions) action(engine);
    }

    internal void ProtectDeviceState(HashSet<object> keys)
    {
        foreach (var node in _nodes)
            if (node is IDeviceStateProtectionNode stateful)
                stateful.ProtectDeviceState(keys);
    }

    internal void DetachDeviceBindings(HashSet<DirectGpu.IGpuBuffer> released, HashSet<object> retained)
    {
        List<object>? identities = null;
        foreach (var item in retained)
        {
            if (item is ITensorStorageLeaseSource tensor)
            {
                identities ??= new List<object>();
                identities.Add(tensor.StorageIdentity);
            }
        }
        if (identities != null)
        {
            for (int i = 0; i < identities.Count; i++) retained.Add(identities[i]);
        }
        ProtectDeviceState(retained);
        var handles = new HashSet<IntPtr>();
        foreach (var buffer in released)
        {
            if (buffer.Handle != IntPtr.Zero) handles.Add(buffer.Handle);
        }
        for (int i = 0; i < _nodes.Length; i++)
            ((ICompiledForwardNode)_nodes[i]).DetachDeviceBindings(released, handles, retained);
    }

    internal static void ProtectTensor<T>(HashSet<object> keys, Tensor<T> tensor)
    {
        keys.Add(((ITensorStorageLeaseSource)tensor).StorageIdentity);
        if (tensor.GetBackingArrayForCacheLookupUnsafe() is { } backing) keys.Add(backing);
        keys.Add(tensor.DataVector);
        if (tensor._gpuBuffer is { } buffer) keys.Add(buffer);
    }

    internal static void DetachTensor<T>(Tensor<T>? tensor, HashSet<DirectGpu.IGpuBuffer> released,
        HashSet<IntPtr> handles, bool recomputedOutput = false)
    {
        if (tensor?._gpuBuffer is not { } buffer
            || !recomputedOutput && !released.Contains(buffer) && !handles.Contains(buffer.Handle)) return;
        if (tensor.GetBackingArrayForCacheLookupUnsafe() is { } backing) Helpers.HostSync.Remove(backing);
        tensor._gpuBuffer = null;
        tensor._gpuBackend = null;
        tensor._gpuBufferVersion = -1;
    }

    internal static void CommitOutput<T>(Tensor<T> output, string operation)
    {
        if (output._gpuBuffer is null && !output.HasPendingGpuData) output.IncrementVersion();
        DirectGpuTensorEngine.TagProducer(output, operation);
    }
}
