// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

/// <summary>Frees the device memory a compiled plan's step worked in when the plan is released.</summary>
internal static class StepScratchRelease
{
    /// <summary>How long a release waits for the ops running on the device before it leaves the buffers to their
    /// finalizers. Short: whoever retires a plan may hold a lock such an op needs.</summary>
    internal static readonly TimeSpan DefaultWait = TimeSpan.FromSeconds(5);

    /// <summary>
    /// Frees <paramref name="pool"/>'s buffers and <paramref name="pooledGradients"/>. The tensors a caller can still read
    /// (<paramref name="readable"/>) move to the host first, and an op that picked one up before that, on any engine of the
    /// device, ends first. A buffer that something may still read is left to its finalizer.
    /// </summary>
    internal static void Run<T>(DirectGpuTensorEngine? engine, StepScratchPool? pool, IReadOnlyCollection<IGpuBuffer>? pooledGradients,
        Func<IEnumerable<Tensor<T>>> readable, TimeSpan wait)
    {
        var device = engine?.Device;
        var gradients = pooledGradients ?? Array.Empty<IGpuBuffer>();
        var scratch = new HashSet<IGpuBuffer>((pool?.AllBuffers() ?? Enumerable.Empty<IGpuBuffer>()).Concat(gradients)
            .Select(GpuBufferViewRoot.Of), ReferenceEqualityComparer<IGpuBuffer>.Instance);
        bool InScratch(Tensor<T> tensor) => tensor._gpuBuffer is { } buffer && scratch.Contains(GpuBufferViewRoot.Of(buffer));

        var landed = new List<Tensor<T>>();
        // Leased, so a concurrent release of the engine waits.
        using (engine?.EnterGpuOp() ?? default)
        {
            if (device is not null and not IGpuGraphCapture { ContextIsLive: false })
            {
                landed.AddRange(readable().Where(tensor => tensor._gpuBuffer is not null));
                foreach (var tensor in landed) MoveToHost(tensor, unbind: InScratch(tensor));
            }
        }

        // Without a lease of its own: two plans released at once would each wait for the other's.
        bool idle = engine is null || engine.WaitForDeviceOps(wait);

        using var __gpuOp = engine?.EnterGpuOp() ?? default;
        // Bound again by an op that was writing it, or never moved: its buffer stays.
        var kept = new HashSet<IGpuBuffer>(landed.Where(InScratch).Select(tensor => GpuBufferViewRoot.Of(tensor._gpuBuffer!)),
            ReferenceEqualityComparer<IGpuBuffer>.Instance);
        bool MayFree(IGpuBuffer buffer) => idle && !kept.Contains(GpuBufferViewRoot.Of(buffer))
            && !BufferBorrowers.Any(buffer, includePlanInternal: false);

        // A step that has returned can still be queued on the device.
        var queued = device as IQueuedBufferRelease;
        pool?.Release(queued, MayFree);
        foreach (var buffer in gradients.Where(MayFree))
        {
            try
            {
                if (queued is null) buffer.Dispose();
                else queued.ReleaseAfterQueuedWork(buffer);
            }
            catch (Exception ex) when (ex is InvalidOperationException or NotSupportedException)
            {
                System.Diagnostics.Trace.TraceWarning("A pooled gradient's device buffer could not be freed: " + ex.Message);
            }
        }
    }

    // Lands a tensor's device value on the host and, if asked, unbinds the buffer, so that no op started later can pick it
    // up. One that cannot be landed stays bound.
    private static void MoveToHost<T>(Tensor<T> tensor, bool unbind)
    {
        try
        {
            if (tensor.GetBackingArrayForCacheLookupUnsafe() is { } array) Helpers.HostSync.TryMaterialize(array);
            Helpers.HostSync.TryMaterialize(tensor.DataVector);
            if (!unbind) return;
            if (!tensor.CoversWholeVector) tensor._gpuBuffer = null;
            else if (tensor._gpuBackend is { } backend) ((IDeviceResultStorage)tensor.DataVector).EvacuateToHost(backend);
        }
        catch (Exception ex) when (ex is InvalidOperationException or NotSupportedException)
        {
            System.Diagnostics.Trace.TraceWarning(
                "A result of a compiled training step could not be copied to the host when the plan was released: " + ex.Message);
        }
    }
}
