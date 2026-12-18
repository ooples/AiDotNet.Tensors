using System.Collections.Concurrent;
using System.Collections.Generic;

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL
{
    /// <summary>
    /// Drop-in replacement for the <see cref="Dictionary{TKey,TValue}"/> that backed the OpenCL kernel
    /// cache. Behaviour is identical EXCEPT the throwing indexer getter records a kernel-not-found event
    /// to <see cref="GpuLaunchProbe.OnKernelMiss"/> before throwing. That is the single choke point for
    /// the "hollow GPU override" signal (#775): a <c>backend.Op()</c> that indexes a kernel name which was
    /// never registered throws here, its caller's <c>catch</c> silently falls back to the CPU, and the
    /// op looks GPU-covered to reflection while doing zero GPU work. The residency guard resets the probe,
    /// runs one op, and an op with zero launches AND a recorded miss is a hollow-override bug (vs a
    /// legitimately zero-compute view, which misses nothing). <see cref="TryGetValue"/> is a CHECKED access
    /// whose misses the caller handles, so it does NOT record — only the throwing indexer does.
    /// Thread-safe: programs are compiled and registered lazily (under the backend's compile locks) while other
    /// threads look kernels up without any lock, so the map is concurrent and every write takes <c>_writeLock</c>.
    /// </summary>
    internal sealed class OpenClKernelCache
    {
        private readonly ConcurrentDictionary<string, DirectOpenClKernel> _map = new();
        private readonly object _writeLock = new();

        public DirectOpenClKernel this[string name]
        {
            get
            {
                if (_map.TryGetValue(name, out var kernel)) return kernel;
                GpuLaunchProbe.OnKernelMiss(name);
                throw new KeyNotFoundException($"The given key '{name}' was not present in the dictionary.");
            }
            set
            {
                // A second program defining the same kernel name silently replaced the first, so a host call written
                // for one signature launched the other (mse_loss: 4 arguments set on a 5-argument kernel, -52 at
                // launch). Every name must come from exactly one program; the duplicates are recorded for the test.
                lock (_writeLock)
                {
                    if (_map.ContainsKey(name)) _reregistered.Add(name);
                    _map[name] = value;
                }
            }
        }

#if !NETCOREAPP
        // net471 ships MaybeNullWhenAttribute as internal (inaccessible here) and its BCL is
        // nullable-oblivious, so a plain non-null out forwards to Dictionary.TryGetValue without any
        // nullable warning; callers guard on the bool return before using the value either way.
        public bool TryGetValue(string name, out DirectOpenClKernel value)
            => _map.TryGetValue(name, out value);
#else
        public bool TryGetValue(string name, [System.Diagnostics.CodeAnalysis.MaybeNullWhen(false)] out DirectOpenClKernel value)
            => _map.TryGetValue(name, out value);
#endif
        public bool ContainsKey(string name) => _map.ContainsKey(name);
        public int Count => _map.Count;
        /// <summary>A point-in-time copy of the registered kernels.</summary>
        public ICollection<DirectOpenClKernel> Values => _map.Values;
        public void Clear()
        {
            lock (_writeLock)
            {
                _map.Clear();
                _reregistered.Clear();
            }
        }

        /// <summary>Kernel names registered more than once since the last <see cref="Clear"/>: each one replaced an
        /// earlier program's kernel of the same name.</summary>
        internal IReadOnlyCollection<string> ReregisteredNames
        {
            get { lock (_writeLock) return new List<string>(_reregistered); }
        }

        private readonly HashSet<string> _reregistered = new();
    }
}
