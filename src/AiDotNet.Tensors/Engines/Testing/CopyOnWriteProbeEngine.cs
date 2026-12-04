using System;
using System.Collections.Generic;
using System.Threading;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Testing;

/// <summary>
/// Test-only <see cref="IEngine"/> decorator that checks every op against copy-on-write sharing: before forwarding a
/// call it clones each tensor argument (a copy-on-write clone shares the argument's storage), and after the call it
/// requires every clone to hold exactly the bits it had before. Its members are generated from IEngine, so it covers
/// the whole engine surface.
/// </summary>
/// <remarks>
/// <para>
/// A clone that changed means the op wrote storage that a copy-on-write peer still shares, without the detach that
/// would have given the writer its own copy: the original model would silently change when its clone runs. An op that
/// reads its operands through a writable accessor instead throws "Cannot mutate a copy-on-write tensor", which also
/// fails the caller. Both are what model Clone tests trip over, found here per op rather than per model.
/// </para>
/// <para>
/// Arguments that cannot share storage (views, strided, GPU-resident, lazy, sparse: <see cref="Tensor{T}.Clone"/>
/// deep-copies them) are not watched. Only outer calls are checked, as for TracingEngine: an engine that calls another
/// op on itself does not come back through the wrapper. <see cref="Watched"/> counts the arguments that were shared,
/// so a test can prove the probe engaged.
/// </para>
/// </remarks>
internal sealed partial class CopyOnWriteProbeEngine : IEngineWrapper, IRfftMagnitudeEngine
{
    private readonly IEngine _inner;
    private int _watched;

    internal CopyOnWriteProbeEngine(IEngine inner)
    {
        _inner = inner ?? throw new ArgumentNullException(nameof(inner));
    }

    /// <summary>The engine every call is forwarded to.</summary>
    public IEngine Inner => _inner;

    /// <summary>How many tensor arguments were shared with a clone and checked.</summary>
    internal int Watched => Volatile.Read(ref _watched);

    /// <summary>Ops (by method name) that were called with at least one shared argument.</summary>
    internal IReadOnlyCollection<string> CheckedOps
    {
        get { lock (_checkedOps) return new List<string>(_checkedOps); }
    }

    private readonly HashSet<string> _checkedOps = new HashSet<string>(StringComparer.Ordinal);

    private Scope Begin(string op) => new Scope(this, op);

    /// <summary>The clones taken for one call.</summary>
    private sealed class Scope : IDisposable
    {
        private readonly CopyOnWriteProbeEngine _owner;
        private readonly string _op;
        private readonly List<Entry> _entries = new List<Entry>();

        private abstract class Entry : IDisposable
        {
            public abstract string Parameter { get; }
            public abstract bool Changed();
            public abstract void Dispose();
        }

        private sealed class Entry<T> : Entry
        {
            private readonly Tensor<T> _clone;
            private readonly ulong _hash;
            private readonly string _parameter;

            public Entry(Tensor<T> clone, ulong hash, string parameter)
            {
                _clone = clone;
                _hash = hash;
                _parameter = parameter;
            }

            public override string Parameter => _parameter;
            public override bool Changed() => CopyOnWriteGuard.Hash(_clone.ReadFlattenedUnmarked().Span) != _hash;
            public override void Dispose() => _clone.Dispose();
        }

        public Scope(CopyOnWriteProbeEngine owner, string op)
        {
            _owner = owner;
            _op = op;
        }

        public void Watch<T>(Tensor<T>? tensor, string parameter)
        {
            if (tensor is null || tensor.IsSparse) return;
            if (tensor.LazySource is ILazyNode { IsRealized: false }) return;
            var clone = tensor.Clone();
            if (!ReferenceEquals(clone.StorageIdentity, tensor.StorageIdentity))
            {
                clone.Dispose();   // deep copy: nothing is shared, nothing to check
                return;
            }
            _entries.Add(new Entry<T>(clone, CopyOnWriteGuard.Hash(clone.ReadFlattenedUnmarked().Span), parameter));
            Interlocked.Increment(ref _owner._watched);
        }

        public void WatchAll<T>(IEnumerable<Tensor<T>?>? tensors, string parameter)
        {
            // Only a materialized collection: enumerating a lazy sequence here would hand the op different tensors.
            if (tensors is not ICollection<Tensor<T>?> and not IReadOnlyCollection<Tensor<T>?>) return;
            int i = 0;
            foreach (var t in tensors)
                Watch(t, parameter + "[" + i++ + "]");
        }

        public void Verify()
        {
            if (_entries.Count == 0) return;
            lock (_owner._checkedOps) _owner._checkedOps.Add(_op);
            foreach (var e in _entries)
            {
                if (e.Changed())
                    throw new InvalidOperationException(
                        $"IEngine.{_op} changed its argument '{e.Parameter}' through storage shared with a copy-on-write "
                        + "clone: the write reached the clone without the detach that gives the writer its own copy.");
            }
        }

        public void Dispose()
        {
            foreach (var e in _entries) e.Dispose();
        }
    }
}
