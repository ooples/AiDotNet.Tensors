using System;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.Engines.BlasManaged;

/// <summary>
/// Layer 4 of the BlasManaged allocator stack: integration with
/// <see cref="TensorArena"/>. When an arena is active on the current thread
/// (typical inside a compiled training plan), prefers arena-allocated pack
/// buffers over the per-thread pool.
///
/// <para>
/// Arena allocation has two advantages over the per-thread pool:
/// </para>
/// <list type="bullet">
///   <item>Contiguous memory within a training step → better TLB / page-cache behavior across mixed ops.</item>
///   <item>Releases all memory at iteration end → useful for memory-constrained inference where each thread shouldn't permanently hold ~700 KB of pack buffers.</item>
/// </list>
///
/// <para>
/// When no arena is active (<see cref="TensorArena.Current"/> returns null),
/// callers fall through to <see cref="PerThreadPool"/>. The arena uses
/// <see cref="TensorArena.TryAllocateUninitialized{T}(int)"/> because pack
/// routines write every byte before any read.
/// </para>
/// </summary>
internal static class ArenaIntegration
{
    /// <summary>
    /// Try to rent a byte buffer of the requested size from the active arena.
    /// Returns empty when no arena is active, in which case the caller falls back
    /// to <see cref="PerThreadPool"/>.
    /// </summary>
    /// <param name="bytes">Byte count requested. Must be &gt; 0.</param>
    /// <returns>An arena-allocated <see cref="Span{Byte}"/>, or empty when no arena is active.</returns>
    public static Span<byte> TryRentBytes(int bytes)
    {
        if (bytes <= 0) return Span<byte>.Empty;

        var arena = TensorArena.Current;
        if (arena is null) return Span<byte>.Empty;
        // A buffer the arena drops at Dispose instead of keeping for the next arena is allocated again by every
        // per-step arena (a fused training step creates one per step), so it stays in the per-thread pool, which
        // keeps its largest buffer for the thread's lifetime. A 3-layer MLP training step allocated 32 KB of
        // pack buffers per step that way on a 28-core machine.
        if (!TensorArena.KeepsAcrossArenas<byte>(bytes)) return Span<byte>.Empty;

        var buffer = arena.TryAllocateUninitialized<byte>(bytes);
        if (buffer is null) return Span<byte>.Empty;  // Arena disposed.

        CpuStorageAllocationDiagnostics.Record<byte>("workspace.blas_arena", bytes);
        return buffer.AsSpan(0, bytes);
    }

    /// <summary>
    /// True when <see cref="TensorArena.Current"/> is non-null.
    /// </summary>
    public static bool IsArenaActive => TensorArena.Current != null;
}
