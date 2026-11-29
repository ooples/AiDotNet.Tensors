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

    /// <summary>Backward narrowings skipped because the step's forward had narrowed the operand (tests, diagnostics).</summary>
    internal static long ReusedForwardNarrowings => System.Threading.Interlocked.Read(ref s_reusedForwardNarrowings);
    private static long s_reusedForwardNarrowings;

    private static void CountReusedNarrowing() => System.Threading.Interlocked.Increment(ref s_reusedForwardNarrowings);

    /// <summary>Narrowed copies this pool holds for its backward passes (tests).</summary>
    internal int NarrowedOperandCount => _narrowedOperands.Count;

    /// <summary>Starts a step body: no copy from an earlier step is fresh.</summary>
    internal void BeginNarrowedOperandRun() => _freshNarrowedOperands.Clear();

    /// <summary>
    /// The buffer the forward narrows <paramref name="key"/> into (marked fresh), or null when it has none and may not
    /// allocate one now (<paramref name="mayAllocate"/> false inside a capture); the caller then narrows into its scratch.
    /// </summary>
    internal IGpuBuffer? ProduceNarrowedOperand(IDirectGpuBackend backend, NarrowedOperandKey key, int floats,
        bool mayAllocate)
    {
        if (!_narrowedOperands.TryGetValue(key, out var buffer) || buffer.Handle == IntPtr.Zero || buffer.Size < floats)
        {
            if (!mayAllocate) return null;
            if (buffer is not null && buffer.Handle != IntPtr.Zero) RetireTransient(buffer);
            buffer = backend.AllocateBuffer(floats);
            _narrowedOperands[key] = buffer;
        }
        _freshNarrowedOperands.Add(key);
        return buffer;
    }

    /// <summary>The copy this step's forward narrowed for <paramref name="key"/>, or null.</summary>
    internal IGpuBuffer? ConsumeNarrowedOperand(NarrowedOperandKey key)
    {
        if (!_freshNarrowedOperands.Contains(key) || !_narrowedOperands.TryGetValue(key, out var buffer)) return null;
        CountReusedNarrowing();
        return buffer;
    }

    private void ReleaseNarrowedOperands()
    {
        foreach (var buffer in _narrowedOperands.Values) DisposeReleased(buffer);
        _narrowedOperands.Clear();
        _freshNarrowedOperands.Clear();
    }
}
