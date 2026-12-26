// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Threading;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>One physical device buffer lease. Views are charged to their storage owner.</summary>
internal interface IModelGpuBuffer
{
    void AttachModelCharge(ModelGpuMemory.Charge charge);
}

/// <summary>
/// The live buffer allowance of one model engine. This is independent of the device's process
/// budget, which continues to account for memory reserved by pools after a model returns a buffer.
/// </summary>
internal sealed class ModelGpuMemory
{
    // Thread-local op counters can outlive the engine. Do not keep its device alive through them.
    private readonly WeakReference<IDirectGpuBackend> _backend;
    private readonly object _gate = new();
    private readonly long _budget;
    private long _allocated;
    private long _reserved;

    // A typed request, diagnostics or a pool may delegate to another allocation entry point.
    // Charge the outer request once, at the actual owning buffer returned to its caller.
    [ThreadStatic] private static ModelGpuMemory? t_issuing;
    [ThreadStatic] private static Charge? t_charge;
    [ThreadStatic] private static bool t_optional;

    private ModelGpuMemory(IDirectGpuBackend backend, long budget)
    {
        _backend = new WeakReference<IDirectGpuBackend>(CrossBackendTensors.Unwrap(backend));
        _budget = budget;
    }

    internal static ModelGpuMemory? Create(IDirectGpuBackend backend, double fraction)
    {
        long capacity = backend.GlobalMemoryBytes;
        if (capacity <= 0 && fraction > 0) return null;
        return new ModelGpuMemory(backend, fraction == 1 ? capacity : (long)(capacity * fraction));
    }

    internal long AllocatedBytes { get { lock (_gate) return _allocated; } }
    internal long ReservedBytes { get { lock (_gate) return _reserved; } }

    // For choosing between algorithms before starting the operation. A real allocation still
    // needs a reservation, since concurrent requests can change the available headroom.
    internal bool CanFit(long bytes)
    {
        lock (_gate) return bytes <= _budget - _allocated - _reserved;
    }

    /// <summary>
    /// Reserves <paramref name="padding"/> bytes beside the request this thread is issuing, for a block larger than it
    /// asked for; false when its model or GPU context has no room, and the caller then allocates the exact size. Only
    /// checking would let another request take the room before the block is charged, and refuse a request that fits.
    /// </summary>
    internal static bool TryReservePadding(long padding)
        => padding <= 0 || (Gpu.GpuTensorRegistry.TryReservePadding(padding) && t_charge?.TryReservePadding(padding) != false);

    /// <summary>Until disposed, a request of this thread its model cannot hold throws <see cref="OptionalMemoryRefused"/>
    /// for the caller to do without, instead of failing the op.</summary>
    internal static OptionalScope OptionalRequests()
    {
        var scope = new OptionalScope(t_optional);
        t_optional = true;
        return scope;
    }

    internal readonly struct OptionalScope : IDisposable
    {
        private readonly bool _previous;
        internal OptionalScope(bool previous) => _previous = previous;
        public void Dispose() => t_optional = _previous;
    }

    /// <summary>A model's budget has no room for memory its op can do without (<see cref="OptionalRequests"/>).</summary>
    internal sealed class OptionalMemoryRefused : InvalidOperationException
    {
        internal OptionalMemoryRefused(string message) : base(message) { }
    }

    internal static ModelGpuMemory? For(IDirectGpuBackend backend)
    {
        var memory = GpuOpGate.CurrentOpBackend is not null
            ? GpuOpGate.CurrentModelMemory : AiDotNetEngine.ContextModelMemory;
        return memory is not null && !ReferenceEquals(t_issuing, memory)
            && memory._backend.TryGetTarget(out var target)
            && ReferenceEquals(CrossBackendTensors.Unwrap(backend), target) ? memory : null;
    }

    // Backends implementing only the common size guard still reject impossible single requests.
    internal static void CheckRequest(long bytes)
    {
        var memory = GpuOpGate.CurrentModelMemory;
        if (memory is null || ReferenceEquals(t_issuing, memory) || bytes <= 0) return;
        memory.ReclaimIfShort(bytes);
        lock (memory._gate) memory.CheckAvailable(bytes, memory._reserved);
    }

    // A result nothing references keeps its charge until its buffer's finalizer runs, and the GC cannot see device
    // memory. Collect before refusing, as the allocators do on a driver out-of-memory. Not under _gate: those
    // finalizers take it to return their charges.
    private void ReclaimIfShort(long bytes)
    {
        if (t_optional) return;
        lock (_gate)
        {
            if (bytes <= _budget - _allocated - _reserved || _allocated == 0 || bytes > _budget) return;
        }
        DeviceMemoryReclaim.CollectUnreachable();
    }

    private void CheckAvailable(long requested, long reserved)
    {
        long available = _budget - _allocated - reserved;
        if (requested <= available) return;
        string message = $"GPU model memory budget exceeded: allocated={_allocated} bytes, requested={requested} bytes, " +
            $"available={available} bytes, budget={_budget} bytes, reserved={reserved} bytes.";
        if (t_optional) throw new OptionalMemoryRefused(message);
        var refusal = new OutOfMemoryException(message);
        // Some dispatch paths support falling back to the CPU on a driver error. A model policy
        // rejection must surface even if a catch around the kernel would otherwise swallow it.
        GpuOpGate.NotePolicyRejection(refusal);
        throw refusal;
    }

    internal TBuffer Allocate<TState, TBuffer>(long bytes, TState state, Func<TState, TBuffer> allocate)
        where TBuffer : class, IGpuBuffer
    {
        using var request = Begin(bytes);
        return request.Complete(allocate(state));
    }

    internal Request Begin(long bytes) => new(this, bytes);

    // Keep read-only upload data in the backend's original call, outside closures and tuples.
    internal readonly struct Request : IDisposable
    {
        private readonly ModelGpuMemory? _previous;
        private readonly Charge? _previousCharge;
        private readonly Charge? _charge;

        internal Request(ModelGpuMemory owner, long bytes)
        {
            _previous = t_issuing;
            _previousCharge = t_charge;
            _charge = bytes > 0 ? new Charge(owner, bytes) : null;
            t_issuing = owner;
            t_charge = _charge;
        }

        internal TBuffer Complete<TBuffer>(TBuffer buffer) where TBuffer : class, IGpuBuffer
        {
            if (_charge is null) return buffer;
            try
            {
                if (buffer is not IModelGpuBuffer tracked)
                    throw new InvalidOperationException("The GPU allocation has no owning lease for model memory accounting.");
                tracked.AttachModelCharge(_charge);
                return buffer;
            }
            catch
            {
                if (!_charge.AlreadyOwned) buffer?.Dispose();
                throw;
            }
        }

        public void Dispose()
        {
            t_issuing = _previous;
            t_charge = _previousCharge;
            _charge?.CancelIfPending();
        }
    }

    /// <summary>Moves one in-flight request to the owning physical lease or rolls it back on failure.</summary>
    internal sealed class Charge : IDisposable
    {
        private readonly ModelGpuMemory _owner;
        private readonly long _requested;
        private long _bytes;   // reserved (the request and its padding), then what was charged
        private bool _committed;
        private bool _released;
        internal bool AlreadyOwned { get; private set; }

        internal Charge(ModelGpuMemory owner, long bytes)
        {
            _owner = owner;
            owner.ReclaimIfShort(bytes);
            lock (owner._gate)
            {
                owner.CheckAvailable(bytes, owner._reserved);
                owner._reserved += bytes;
                _bytes = _requested = bytes;
            }
        }

        internal bool TryReservePadding(long padding)
        {
            lock (_owner._gate)
            {
                if (_released || _committed) return false;
                long more = _requested + padding - _bytes;
                if (more <= 0) return true;
                if (more > _owner._budget - _owner._allocated - _owner._reserved) return false;
                _owner._reserved += more;
                _bytes += more;
                return true;
            }
        }

        internal void Commit(long physicalBytes)
        {
            lock (_owner._gate)
            {
                if (_released || _committed) throw new InvalidOperationException("GPU model charge already settled.");
                long remaining = _owner._reserved - _bytes;
                if (physicalBytes <= 0) physicalBytes = _requested;
                _owner.CheckAvailable(physicalBytes, remaining);
                _owner._reserved = remaining;
                _owner._allocated += physicalBytes;
                _committed = true;
                _bytes = physicalBytes;
            }
        }

        internal void Reuse(Charge existing)
        {
            AlreadyOwned = true;
            Dispose();
            if (!ReferenceEquals(_owner, existing._owner))
                throw new InvalidOperationException("A live GPU buffer cannot be assigned to another model.");
        }

        internal void CancelIfPending()
        {
            if (!_committed) Dispose();
        }

        public void Dispose()
        {
            lock (_owner._gate)
            {
                if (_released) return;
                _released = true;
                if (_committed) _owner._allocated -= _bytes;
                else _owner._reserved -= _bytes;
            }
        }
    }
}
