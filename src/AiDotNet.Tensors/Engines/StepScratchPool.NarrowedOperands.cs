// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.DirectGpu;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// The 16-bit channels-last copies an autocast convolution's forward narrows, kept for its backward (#1751). The forward
/// narrows the filter and the input; the data gradient reads the same filter and the filter gradient the same input, and
/// each narrowed them again: on the parity ResNet-18 FP16 step that was 40 extra narrowing passes, every filter of the
/// network converted twice. PyTorch's autocast keeps the forward's casts for the backward in the same way.
/// </summary>
/// <remarks>
/// <para>
/// A copy is keyed by its source buffer and the narrowed extents, held in a buffer of its own for the plan's lifetime
/// (the transient arena's slots are reused by the next action), so the pre-pass, the capture and every replay narrow
/// into and read from the same address. It is <em>fresh</em> from the forward narrowing that wrote it until the next step
/// body begins: only a fresh copy is read, so a backward never sees a copy from an earlier step, and a step whose
/// forward did not narrow an operand (a capture that could not allocate the copy) narrows it again in the backward.
/// Inside one step body nothing writes a convolution's filter or input between its forward and its backward -- the
/// backward reads them -- so a fresh copy holds what narrowing them again would produce, bit for bit.
/// </para>
/// </remarks>
internal sealed partial class StepScratchPool
{
    internal readonly record struct NarrowedOperandKey(IntPtr Source, int Outer, int Channels, int Spatial, int Type);

    private readonly Dictionary<NarrowedOperandKey, IGpuBuffer> _narrowedOperands = new();
    private readonly HashSet<NarrowedOperandKey> _freshNarrowedOperands = new();
    // The tensor whose forward produced a fresh copy, where the producer named one: only a reader naming the same
    // tensor gets it (a linear layer's GEMM casts, keyed by a raw source address another tensor may take over).
    private readonly Dictionary<NarrowedOperandKey, object> _narrowedOperandOwners = new();

    /// <summary>Backward narrowings skipped because the step's forward had narrowed the operand (tests, diagnostics).</summary>
    internal static long ReusedForwardNarrowings => System.Threading.Interlocked.Read(ref s_reusedForwardNarrowings);
    private static long s_reusedForwardNarrowings;

    private static void CountReusedNarrowing() => System.Threading.Interlocked.Increment(ref s_reusedForwardNarrowings);

    /// <summary>Twins <see cref="MirrorNarrowedOperands"/> allocated (tests, diagnostics).</summary>
    internal static long MirroredNarrowedOperands => System.Threading.Interlocked.Read(ref s_mirroredNarrowedOperands);
    private static long s_mirroredNarrowedOperands;

    private static void CountMirrored(int added) => System.Threading.Interlocked.Add(ref s_mirroredNarrowedOperands, added);

    /// <summary>Narrowed copies this pool holds for its backward passes (tests).</summary>
    internal int NarrowedOperandCount => _narrowedOperands.Count;

    /// <summary>Starts a step body: no copy from an earlier step is fresh.</summary>
    internal void BeginNarrowedOperandRun()
    {
        _freshNarrowedOperands.Clear();
        _narrowedOperandOwners.Clear();
    }

    /// <summary>
    /// The buffer the forward narrows <paramref name="key"/> into (marked fresh), or null when it has none and may not
    /// allocate one now (<paramref name="mayAllocate"/> false inside a capture); the caller then narrows into its scratch.
    /// </summary>
    internal IGpuBuffer? ProduceNarrowedOperand(IDirectGpuBackend backend, NarrowedOperandKey key, int floats,
        bool mayAllocate, object? owner = null)
    {
        if (!_narrowedOperands.TryGetValue(key, out var buffer) || buffer.Handle == IntPtr.Zero || buffer.Size < floats)
        {
            if (!mayAllocate) return null;
            if (buffer is not null && buffer.Handle != IntPtr.Zero) RetireTransient(buffer);
            buffer = backend.AllocateBuffer(floats);
            _narrowedOperands[key] = buffer;
        }
        _freshNarrowedOperands.Add(key);
        if (owner is null) _narrowedOperandOwners.Remove(key);
        else _narrowedOperandOwners[key] = owner;
        return buffer;
    }

    /// <summary>
    /// Gives every copy kept for a buffer of <paramref name="from"/> a twin for the buffer at the same index of
    /// <paramref name="to"/> (same extents), allocated now: a ping-pong plan captures its odd-replay graph with every
    /// parameter bound to its second weight buffer and no run before it, and inside that capture no copy can be
    /// allocated, so without the twins each of its backward passes narrowed its filter again (#1751: every filter of
    /// the parity ResNet-18 FP16 step, ~0.4 ms of each odd step). Returns the number of twins allocated.
    /// </summary>
    internal int MirrorNarrowedOperands(IDirectGpuBackend backend, IReadOnlyList<IGpuBuffer> from,
        IReadOnlyList<IGpuBuffer> to)
    {
        if (from.Count != to.Count || _narrowedOperands.Count == 0) return 0;
        var map = new Dictionary<IntPtr, IntPtr>();
        for (int i = 0; i < from.Count; i++)
            if (from[i].Handle != IntPtr.Zero && to[i].Handle != IntPtr.Zero) map[from[i].Handle] = to[i].Handle;
        int added = 0;
        foreach (var entry in new List<KeyValuePair<NarrowedOperandKey, IGpuBuffer>>(_narrowedOperands))
        {
            if (!map.TryGetValue(entry.Key.Source, out var twinSource)) continue;
            var twinKey = entry.Key with { Source = twinSource };
            if (_narrowedOperands.TryGetValue(twinKey, out var existing) && existing.Handle != IntPtr.Zero
                && existing.Size >= entry.Value.Size)
                continue;
            if (existing is not null && existing.Handle != IntPtr.Zero) RetireTransient(existing);
            _narrowedOperands[twinKey] = backend.AllocateBuffer(entry.Value.Size);
            added++;
        }
        CountMirrored(added);
        return added;
    }

    /// <summary>The copy this step's forward narrowed for <paramref name="key"/>, or null.</summary>
    internal IGpuBuffer? ConsumeNarrowedOperand(NarrowedOperandKey key, object? owner = null)
    {
        if (!_freshNarrowedOperands.Contains(key) || !_narrowedOperands.TryGetValue(key, out var buffer)) return null;
        if (_narrowedOperandOwners.TryGetValue(key, out var producer) ? !ReferenceEquals(producer, owner) : owner is not null)
            return null;
        CountReusedNarrowing();
        return buffer;
    }

    private void ReleaseNarrowedOperands()
    {
        foreach (var buffer in _narrowedOperands.Values) DisposeReleased(buffer);
        _narrowedOperands.Clear();
        _freshNarrowedOperands.Clear();
        _narrowedOperandOwners.Clear();
    }
}
