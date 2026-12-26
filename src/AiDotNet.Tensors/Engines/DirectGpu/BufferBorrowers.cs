// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Runtime.CompilerServices;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>What a tensor's device binding is kept in: the state its vector shares, or a partial view itself.</summary>
internal interface IDeviceBufferHolder
{
    /// <summary>The buffer bound now, or null.</summary>
    IGpuBuffer? HeldBuffer { get; }
}

/// <summary>A partial view, whose binding its vector's evacuation does not reach.</summary>
internal interface IDeviceBufferView : IDeviceBufferHolder
{
    /// <summary>Moves the view's own device copy to the host and unbinds it, when it lives on <paramref name="backend"/>. One
    /// whose encoding has no plain download stays bound.</summary>
    void EvacuateView(IDirectGpuBackend backend, BufferRetirement? retirement);
}

/// <summary>
/// The tensors bound to a buffer they do not own (a device reshape, a compiled step's alias, an output bound to an
/// engine's scratch), held weakly. Whoever is about to free a buffer asks here: unbinding the owner does not unbind them,
/// and a read through one would reach freed memory, which often still holds the right numbers.
/// </summary>
/// <remarks>
/// Recorded only where a buffer is lent, and only when the binding changes, so a replayed step records nothing. A borrower
/// bound to something else since no longer counts.
/// </remarks>
internal static class BufferBorrowers
{
    private const int MinCompactAt = 16;

    private readonly struct Entry
    {
        internal Entry(IDeviceBufferHolder holder, IDeviceResultStorage storage, IDirectGpuBackend backend, long lender, object? plan)
        {
            Holder = new WeakReference<IDeviceBufferHolder>(holder);
            Storage = new WeakReference<IDeviceResultStorage>(storage);
            Backend = new WeakReference<IDirectGpuBackend>(backend);
            Lender = lender;
            Plan = plan is null ? null : new WeakReference<object>(plan);
        }

        internal WeakReference<IDeviceBufferHolder> Holder { get; }
        internal WeakReference<IDeviceResultStorage> Storage { get; }
        internal WeakReference<IDirectGpuBackend> Backend { get; }
        internal long Lender { get; }
        private WeakReference<object>? Plan { get; }

        internal bool BelongsTo(object? plan) => plan is not null && Plan is not null && Plan.TryGetTarget(out var own) && ReferenceEquals(own, plan);

        internal bool Holds(IGpuBuffer root) =>
            Holder.TryGetTarget(out var holder) && holder.HeldBuffer is { } held && ReferenceEquals(GpuBufferViewRoot.Of(held), root);

        internal void MoveToHost(BufferRetirement? retirement)
        {
            if (!Storage.TryGetTarget(out var storage) || !Backend.TryGetTarget(out var backend)) return;
            try
            {
                if (Holder.TryGetTarget(out var holder) && holder is IDeviceBufferView view) view.EvacuateView(backend, retirement);
                else storage.EvacuateToHost(backend, retirement);
            }
            catch (Exception ex) when (ex is InvalidOperationException or NotSupportedException)
            {
                Trace.TraceWarning("[DirectGpu] A tensor sharing a device result's buffer could not be downloaded " +
                                   $"before the engine was released: {ex.Message}");
            }
        }
    }

    private sealed class Borrowers
    {
        internal readonly List<Entry> Entries = new();
        internal int CompactAt = MinCompactAt;
    }

    private static readonly ConditionalWeakTable<IGpuBuffer, Borrowers> s_byBuffer = new();

    /// <summary>
    /// Records that <paramref name="holder"/> (the binding of <paramref name="storage"/>) borrows <paramref name="buffer"/>.
    /// <paramref name="lender"/> is the engine that lent it (<see cref="DirectGpuTensorEngine.LenderId"/>), 0 when unknown;
    /// <paramref name="plan"/> is the scratch pool of the compiled plan whose own tensor this is, which that plan's release
    /// accounts for; null for any other tensor.
    /// </summary>
    internal static void Add(IGpuBuffer buffer, IDeviceBufferHolder holder, IDeviceResultStorage storage,
        IDirectGpuBackend backend, long lender, object? plan)
    {
        var root = GpuBufferViewRoot.Of(buffer);
        var borrowers = s_byBuffer.GetValue(root, static _ => new Borrowers());
        lock (borrowers)
        {
            if (borrowers.Entries.Count >= borrowers.CompactAt)
            {
                var seen = new HashSet<IDeviceBufferHolder>(Autodiff.ReferenceEqualityComparer<IDeviceBufferHolder>.Instance);
                // The newest record of a borrower counts: an earlier one may not know its lender.
                borrowers.Entries.Reverse();
                borrowers.Entries.RemoveAll(entry =>
                    !entry.Holds(root) || !entry.Holder.TryGetTarget(out var target) || !seen.Add(target));
                borrowers.Entries.Reverse();
                borrowers.CompactAt = Math.Max(MinCompactAt, borrowers.Entries.Count * 2);
            }
            borrowers.Entries.Add(new Entry(holder, storage, backend, lender, plan));
        }
    }

    private static List<Entry> Holding(IGpuBuffer root)
    {
        if (!s_byBuffer.TryGetValue(root, out var borrowers)) return new List<Entry>();
        lock (borrowers) return borrowers.Entries.Where(entry => entry.Holds(root)).ToList();
    }

    /// <summary>Whether a tensor other than its owner is still bound to <paramref name="buffer"/>'s memory. A dropped
    /// tensor counts until it is collected. The tensors of <paramref name="releasing"/> (a plan's scratch pool) do not count;
    /// another plan's do.</summary>
    internal static bool Any(IGpuBuffer buffer, object? releasing = null)
        => Holding(GpuBufferViewRoot.Of(buffer)).Any(entry => !entry.BelongsTo(releasing));

    /// <summary>
    /// Moves the values of the tensors borrowing <paramref name="buffer"/> to the host and unbinds them: those
    /// <paramref name="lender"/> lent it to, or all of them when <paramref name="lender"/> is null. One that cannot be moved
    /// stays bound, so <see cref="Any"/> still reports it. <paramref name="retirement"/>: see
    /// <see cref="IDeviceResultStorage.EvacuateToHost"/>.
    /// </summary>
    internal static void MoveToHost(IGpuBuffer buffer, long? lender, BufferRetirement? retirement = null)
    {
        foreach (var entry in Holding(GpuBufferViewRoot.Of(buffer)).Where(entry => lender is null || entry.Lender == lender))
            entry.MoveToHost(retirement);
    }
}
