// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// The buffers one release (of an engine, or of a compiled plan) took from their tensors before it waits for the ops
/// running on the device. An op that was running then may ask a tensor for its buffer once more: it still gets it, since
/// the release waits for that op before it frees anything. An op that began later does not, and reads the host copy.
/// </summary>
internal sealed class BufferRetirement
{
    private sealed class Retired
    {
        internal Retired(IGpuBuffer buffer, BufferRetirement by) { Buffer = buffer; By = by; }
        internal IGpuBuffer Buffer { get; }
        internal BufferRetirement By { get; }
    }

    // Beside the bindings rather than in them: only a tensor found without its buffer looks here.
    private static readonly ConditionalWeakTable<IDeviceBufferHolder, Retired> s_retired = new();

    // One sequence for the whole process: an op notes its position through its engine's gate, a release takes its own
    // for a device, and the two are compared. Engines sharing a device have no other object in common that both reach.
    private static long s_waits;

    private static long NextWait() => Interlocked.Increment(ref s_waits);

    private readonly IDirectGpuBackend _device;
    private readonly List<IDeviceBufferHolder> _holders = new();
    private long _waitNumber = long.MaxValue;

    internal BufferRetirement(IDirectGpuBackend device) => _device = CrossBackendTensors.Unwrap(device);

    /// <summary>The number of waits begun so far; an op notes it as it begins (<see cref="GpuOpGate"/>).</summary>
    internal static long WaitsBegun => Volatile.Read(ref s_waits);

    /// <summary>Records <paramref name="holder"/>'s buffer; called before the binding is cleared.</summary>
    internal void Add(IDeviceBufferHolder holder, IGpuBuffer buffer)
    {
        s_retired.Remove(holder);
        s_retired.Add(holder, new Retired(buffer, this));
        _holders.Add(holder);
    }

    /// <summary>Called right before the wait. An op that begins after it is not waited for, so it no longer sees the
    /// buffers; one that begins earlier holds its lease before the wait counts the leases.</summary>
    internal void BeginWait() => Volatile.Write(ref _waitNumber, NextWait());

    /// <summary>Called instead of <see cref="End"/> when the wait timed out: the ops still running may ask again, and nothing
    /// is freed. Each buffer is then kept by its own holder only, not by all of them through this release.</summary>
    internal void Abandon() => _holders.Clear();

    /// <summary>Forgets the buffers.</summary>
    internal void End()
    {
        foreach (var holder in _holders.Where(holder => s_retired.TryGetValue(holder, out var retired) && ReferenceEquals(retired.By, this)))
            s_retired.Remove(holder);
        _holders.Clear();
    }

    /// <summary>The buffer <paramref name="holder"/> was bound to, when the op running on the calling thread is one its
    /// release waits for; null otherwise.</summary>
    internal static IGpuBuffer? BufferForRunningOp(IDeviceBufferHolder? holder)
        => holder is not null && s_retired.TryGetValue(holder, out var retired)
           && GpuOpGate.CurrentOpBackend is { } backend && ReferenceEquals(CrossBackendTensors.Unwrap(backend), retired.By._device)
           && GpuOpGate.CurrentOpBeganAt < Volatile.Read(ref retired.By._waitNumber)
            ? retired.Buffer : null;
}
