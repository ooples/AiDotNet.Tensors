using System;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    /// <inheritdoc />
    public override Tensor<T> KvCacheAppend<T>(Tensor<T> cache, Tensor<T> position, Tensor<T> value)
    {
        if (GraphMode.IsActive) return base.KvCacheAppend(cache, position, value);
        var (batch, capacity, width) = ValidateKvCacheAppend(cache, position, value);
        if (typeof(T) != typeof(float) || IsPartialView(cache) || IsPartialView(position))
            return base.KvCacheAppend(cache, position, value);
        // The lease comes before the backend lookup: strict lease checking asserts it on TryGetBackend.
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend) || backend is not IKvCacheAppendBackend append)
            return base.KvCacheAppend(cache, position, value);
        // The cache's and the position's own persistent buffers, holding their current values: written in place.
        var cacheBuffer = PinInputResident(cache) ?? throw new InvalidOperationException("The cache could not be made device-resident.");
        var positionBuffer = PinInputResident(position) ?? throw new InvalidOperationException("The position could not be made device-resident.");
        using var v = new QueuedLease(backend, GetOrAllocateBuffer(backend, value));
        var mask = AllocateFullyWrittenOutputBuffer(backend, capacity);   // every slot written
        try
        {
            // Throws, with the cache and the position unwritten, on a bad position (a full cache, as the host does).
            append.KvCacheAppend(cacheBuffer, positionBuffer, v.Buffer, mask.Buffer, batch, capacity, width);
            cache.IncrementVersion();
            BindResidentBuffer(cache, cacheBuffer, backend);
            position.IncrementVersion();
            BindResidentBuffer(position, positionBuffer, backend);
            var result = DeferTensorResult<T>(backend, mask.Buffer, capacity, new[] { capacity });
            mask.RelinquishOwnership();
            return result;
        }
        finally
        {
            mask.DisposeAfterQueuedUse(backend);
        }
    }
}
