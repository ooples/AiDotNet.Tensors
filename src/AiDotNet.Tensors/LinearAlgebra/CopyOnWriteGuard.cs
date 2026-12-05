using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// Test-time check that nothing writes copy-on-write shared storage without detaching first.
/// </summary>
/// <remarks>
/// <para>
/// The read-only analyzer (TENS0050) proves that managed code reading through the read accessors cannot write, but it
/// cannot see native code (BLAS, oneDNN, GPU kernels), reflection, or a write path that never asks for a writable
/// accessor. This guard catches those by content: when storage becomes shared it records a hash of the elements, and
/// every point where the sharing is legitimately ended (a detach, or the release of a reference) re-hashes and throws
/// if the elements changed while they were shared, which means some write reached a copy-on-write peer.
/// </para>
/// <para>
/// Off unless the process sets <c>AIDOTNET_COW_GUARD=1</c> (or a test sets <see cref="Enabled"/>): hashing a model's
/// weights on every share is a test cost, never a production one. When off, each hook is one static field read.
/// </para>
/// </remarks>
internal static class CopyOnWriteGuard
{
    /// <summary>Whether shared storage is hashed and verified. Initialized from <c>AIDOTNET_COW_GUARD</c>.</summary>
    internal static volatile bool Enabled =
        string.Equals(Environment.GetEnvironmentVariable("AIDOTNET_COW_GUARD"), "1", StringComparison.Ordinal);

    private static readonly object Sync = new object();
    private static readonly List<WeakReference<IGuardedStorage>> Sealed = new List<WeakReference<IGuardedStorage>>();
    private static readonly List<string> Violations = new List<string>();

    /// <summary>The message for shared storage that changed without a detach.</summary>
    internal static string Describe(string when) =>
        "Copy-on-write guard: storage shared with a clone changed without a detach (found " + when + "). A write "
        + "bypassed the copy-on-write gate and reached the peer: look for native code, a pinned pointer, or a writable "
        + "accessor that skips EnsureOwnedForWrite.";

    /// <summary>Records a violation found where throwing would be wrong (a dispose); <see cref="VerifyAll"/> reports it.</summary>
    internal static void Record(string when)
    {
        lock (Sync) Violations.Add(Describe(when));
    }

    /// <summary>A storage that can re-check its sealed contents.</summary>
    internal interface IGuardedStorage
    {
        /// <summary>Throws if the contents changed since they were sealed.</summary>
        void VerifyCopyOnWriteSeal(string when);
    }

    /// <summary>Remembers a sealed storage so <see cref="VerifyAll"/> can reach it.</summary>
    internal static void Track(IGuardedStorage storage)
    {
        lock (Sync)
        {
            Sealed.RemoveAll(w => !w.TryGetTarget(out _));
            Sealed.Add(new WeakReference<IGuardedStorage>(storage));
        }
    }

    /// <summary>
    /// Re-checks every storage that is still sealed and reports any violation recorded since the last call; for a test to
    /// call when it is done. Throws <see cref="InvalidOperationException"/> on the first problem.
    /// </summary>
    internal static void VerifyAll()
    {
        IGuardedStorage[] live;
        lock (Sync)
        {
            if (Violations.Count > 0)
            {
                var first = Violations[0];
                int more = Violations.Count - 1;
                Violations.Clear();
                throw new InvalidOperationException(more == 0 ? first : first + " (and " + more + " more)");
            }
            var list = new List<IGuardedStorage>(Sealed.Count);
            foreach (var w in Sealed)
                if (w.TryGetTarget(out var s)) list.Add(s);
            live = list.ToArray();
        }
        foreach (var storage in live)
            storage.VerifyCopyOnWriteSeal("at an explicit check");
    }

    /// <summary>A 64-bit hash of the elements' bits (floating-point values by their exact bit patterns).</summary>
    internal static ulong Hash<T>(ReadOnlySpan<T> data)
    {
        const ulong Prime = 0x9E3779B97F4A7C15UL;
        ulong h = 0xCBF29CE484222325UL ^ (ulong)data.Length;
        if (typeof(T) == typeof(float))
        {
            for (int i = 0; i < data.Length; i++)
            {
                h = Mix(h, Unsafe.As<T, uint>(ref Unsafe.AsRef(in data[i])), Prime);
            }
        }
        else if (typeof(T) == typeof(double))
        {
            for (int i = 0; i < data.Length; i++)
            {
                h = Mix(h, Unsafe.As<T, ulong>(ref Unsafe.AsRef(in data[i])), Prime);
            }
        }
        else
        {
            var comparer = EqualityComparer<T>.Default;
            for (int i = 0; i < data.Length; i++)
                h = Mix(h, data[i] is { } element ? (ulong)(uint)comparer.GetHashCode(element) : 0UL, Prime);
        }
        return h;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ulong Mix(ulong h, ulong word, ulong prime)
    {
        h ^= word;
        h *= prime;
        return h ^ (h >> 29);
    }
}
