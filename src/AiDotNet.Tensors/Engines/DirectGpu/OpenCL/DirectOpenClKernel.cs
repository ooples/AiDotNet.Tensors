// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Pure P/Invoke OpenCL kernel - no managed GPU runtime dependency.
// Works on ALL .NET versions including .NET Framework 4.6.2.

using System;
using System.Runtime.InteropServices;

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL
{
    /// <summary>
    /// OpenCL kernel wrapper using pure P/Invoke. No managed GPU runtime dependency.
    /// </summary>
    internal sealed class DirectOpenClKernel : IDisposable
    {
        private IntPtr _kernel;
        private readonly DirectOpenClContext _context;
        private readonly string _kernelName;
        private bool _disposed;

        public IntPtr Handle => _kernel;

        public DirectOpenClKernel(DirectOpenClContext context, DirectOpenClProgram program, string kernelName)
        {
            _context = context;
            _kernelName = kernelName;

            _kernel = OpenClNativeBindings.CreateKernel(program.Handle, kernelName, out int err);
            if (err != OpenClNativeBindings.CL_SUCCESS || _kernel == IntPtr.Zero)
                throw new InvalidOperationException($"Failed to create OpenCL kernel '{kernelName}': {err}");
            context.TrackNative(_kernel, OpenClChildKind.Kernel);
        }

        // ── Thread-safety: a cl_kernel object is SHARED (cached per name) across all
        // threads, and clSetKernelArg mutates it. Two threads doing SetArg+Execute
        // concurrently would stomp each other's args (undefined behavior / crashes —
        // the root cause of concurrent-tape GPU corruption). Fix: SetArg only RECORDS
        // the argument into a per-thread pending list; Execute then applies the args
        // and enqueues ATOMICALLY under a single process-wide submit lock. Because
        // clEnqueueNDRangeKernel snapshots the kernel's current args into the queued
        // command, the lock only needs to span apply-args + enqueue — the GPU work
        // itself still runs asynchronously, so submission is serialized but execution
        // pipelines. A single GPU has one in-order queue, so this is the natural model.
        private enum ArgKind { Buffer, Int32, Float, UInt64, Local }
        private readonly struct PendingArg
        {
            public readonly uint Index;
            public readonly ArgKind Kind;
            public readonly long Raw; // buffer handle / int / float-bits / ulong / local byte size
            public readonly IDirectOpenClMemoryObject? Memory;
            public PendingArg(uint index, ArgKind kind, long raw, IDirectOpenClMemoryObject? memory = null)
            {
                Index = index;
                Kind = kind;
                Raw = raw;
                Memory = memory;
            }
        }

        // Per-thread pending args. Each op sets a kernel's args then immediately
        // Executes it on the same thread, so the list holds exactly that kernel's
        // args at Execute time; Execute clears it.
        [ThreadStatic] private static System.Collections.Generic.List<PendingArg>? _pendingArgs;

        /// <summary>Which kernel the thread's staged args belong to.</summary>
        /// <remarks>
        /// The pending list is per-thread but shared across every kernel, and it was cleared only on
        /// the success path of Execute. So any throw between SetArg and Execute -- a guard rejecting
        /// an argument, an enqueue failure, an abandoned call -- left those args staged, and the NEXT
        /// kernel this thread executed applied them: another kernel's signature, at another kernel's
        /// arg indices, carrying buffer handles that may since have been disposed. Passing a released
        /// cl_mem to clSetKernelArg faults inside the driver, which is what an 0xC0000005 in
        /// SetKernelArg looks like from managed code.
        /// </remarks>
        [ThreadStatic] private static DirectOpenClKernel? _pendingOwner;

        // Serializes the apply-args + enqueue critical section across ALL kernels
        // (the shared cl_kernel arg state and the shared command queue both require it).
        private static object SubmitLock => DirectOpenClSubmission.Gate;

        [ThreadStatic]
        private static System.Collections.Generic.List<IDirectOpenClMemoryObject>? _pendingMemories;

        private static System.Collections.Generic.List<PendingArg> Pending
            => _pendingArgs ??= new System.Collections.Generic.List<PendingArg>(8);

        /// <summary>Begins (or continues) staging for <paramref name="owner"/>, dropping any args
        /// abandoned by a previous kernel on this thread.</summary>
        private static System.Collections.Generic.List<PendingArg> Stage(DirectOpenClKernel owner, uint index)
        {
            var pending = Pending;

            // Index 0 starts a launch sequence -- every launcher sets its arguments from 0 upwards
            // -- so this is where a previous sequence's leftovers are dropped. That makes each
            // launch self-cleaning even when the last one threw between SetArg and Execute, without
            // depending on the clear at the end of Execute having been reached.
            if (index == 0 || !ReferenceEquals(_pendingOwner, owner))
            {
                pending.Clear();
                _pendingOwner = owner;
            }

            return pending;
        }

        /// <summary>Drops the thread's staged args; safe to call from a finally.</summary>
        private static void DiscardPendingArgs()
        {
            _pendingArgs?.Clear();
            _pendingOwner = null;
        }

        #region SetArg Overloads

        public void SetArg(uint index, IntPtr bufferHandle)
            => Stage(this, index).Add(new PendingArg(
                index,
                ArgKind.Buffer,
                (long)bufferHandle,
                DirectOpenClSubmission.Resolve(bufferHandle)));

        public void SetArg(uint index, int value)
            => Stage(this, index).Add(new PendingArg(index, ArgKind.Int32, value));

        /// <summary>
        /// A <c>uint</c> kernel argument, 4 bytes. Without this overload a <c>uint</c> bound to <see cref="SetArg(uint, ulong)"/>
        /// and was set as 8 bytes, which OpenCL rejects with CL_INVALID_ARG_SIZE (-51): every kernel taking a uint (the
        /// stateless dropout mask among them) failed to launch.
        /// </summary>
        public void SetArg(uint index, uint value)
            => Stage(this, index).Add(new PendingArg(index, ArgKind.Int32, unchecked((int)value)));

        public void SetArg(uint index, float value)
            => Stage(this, index).Add(new PendingArg(index, ArgKind.Float, BitConverter.ToInt32(BitConverter.GetBytes(value), 0)));

        public void SetArg(uint index, ulong value)
            => Stage(this, index).Add(new PendingArg(index, ArgKind.UInt64, unchecked((long)value)));

        /// <summary>A <c>double</c> kernel argument: its 8 bytes travel as the 64-bit raw value.</summary>
        public void SetArg(uint index, double value)
            => Stage(this, index).Add(new PendingArg(index, ArgKind.UInt64, BitConverter.DoubleToInt64Bits(value)));

        /// <summary>
        /// Sets a local memory argument (for shared memory allocation).
        /// </summary>
        public void SetLocalArg(uint index, int sizeInBytes)
            => Stage(this, index).Add(new PendingArg(index, ArgKind.Local, sizeInBytes));

        // Applies the per-thread pending args to the shared kernel. MUST be called
        // while holding the shared submission gate and immediately before the matching enqueue.
        private void ApplyPendingArgsLocked()
        {
            ThrowIfUnusable();

            var pending = _pendingArgs;
            if (pending == null) return;

            // Never apply args staged for a different kernel. Indices and sizes belong to that
            // kernel's signature, not this one.
            if (!ReferenceEquals(_pendingOwner, this))
            {
                pending.Clear();
                return;
            }
            for (int i = 0; i < pending.Count; i++)
            {
                var a = pending[i];
                int err;
                switch (a.Kind)
                {
                    case ArgKind.Local:
                        err = OpenClNativeBindings.SetKernelArg(_kernel, a.Index, (UIntPtr)a.Raw, IntPtr.Zero);
                        break;
                    case ArgKind.Buffer:
                    {
                        IntPtr ptr = Marshal.AllocHGlobal(IntPtr.Size);
                        try { Marshal.WriteIntPtr(ptr, (IntPtr)a.Raw); err = OpenClNativeBindings.SetKernelArg(_kernel, a.Index, (UIntPtr)IntPtr.Size, ptr); }
                        finally { Marshal.FreeHGlobal(ptr); }
                        break;
                    }
                    case ArgKind.Int32:
                    {
                        IntPtr ptr = Marshal.AllocHGlobal(sizeof(int));
                        try { Marshal.WriteInt32(ptr, (int)a.Raw); err = OpenClNativeBindings.SetKernelArg(_kernel, a.Index, (UIntPtr)sizeof(int), ptr); }
                        finally { Marshal.FreeHGlobal(ptr); }
                        break;
                    }
                    case ArgKind.Float:
                    {
                        IntPtr ptr = Marshal.AllocHGlobal(sizeof(float));
                        try { Marshal.Copy(new float[] { BitConverter.ToSingle(BitConverter.GetBytes((int)a.Raw), 0) }, 0, ptr, 1); err = OpenClNativeBindings.SetKernelArg(_kernel, a.Index, (UIntPtr)sizeof(float), ptr); }
                        finally { Marshal.FreeHGlobal(ptr); }
                        break;
                    }
                    default: // UInt64
                    {
                        IntPtr ptr = Marshal.AllocHGlobal(sizeof(ulong));
                        try { Marshal.WriteInt64(ptr, a.Raw); err = OpenClNativeBindings.SetKernelArg(_kernel, a.Index, (UIntPtr)sizeof(ulong), ptr); }
                        finally { Marshal.FreeHGlobal(ptr); }
                        break;
                    }
                }
                if (err != OpenClNativeBindings.CL_SUCCESS)
                {
                    pending.Clear();
                    throw new InvalidOperationException($"Failed to set kernel arg {a.Index}: {err}");
                }
            }
        }

        private static System.Collections.Generic.List<IDirectOpenClMemoryObject> CollectPendingMemories()
        {
            var memories = _pendingMemories
                ??= new System.Collections.Generic.List<IDirectOpenClMemoryObject>(8);
            memories.Clear();
            var pending = _pendingArgs;
            if (pending is null) return memories;

            for (int i = 0; i < pending.Count; i++)
            {
                var memory = pending[i].Memory;
                if (memory is null) continue;
                bool seen = false;
                for (int j = 0; j < memories.Count; j++)
                    if (ReferenceEquals(memories[j], memory)) { seen = true; break; }
                if (!seen) memories.Add(memory);
            }
            return memories;
        }

        /// <summary>
        /// Applies arguments, establishes cross-queue memory dependencies, enqueues, and commits each
        /// buffer's last-use queue as one indivisible operation. The ordinary same-queue path allocates no
        /// events and remains fully asynchronous.
        /// </summary>
        private int EnqueueKernel(
            IntPtr commandQueue,
            uint workDim,
            UIntPtr[] globalSizes,
            UIntPtr[] localSizes,
            IntPtr eventOut)
        {
            lock (SubmitLock)
            {
                var memories = CollectPendingMemories();
                try
                {
                    using var waits = DirectOpenClSubmission.PrepareLocked(commandQueue, memories);
                    ApplyPendingArgsLocked();
                    int err = OpenClNativeBindings.EnqueueNDRangeKernel(
                        commandQueue,
                        _kernel,
                        workDim,
                        null,
                        globalSizes,
                        localSizes,
                        waits.Count,
                        waits.Pointer,
                        eventOut);
                    if (err == OpenClNativeBindings.CL_SUCCESS)
                        DirectOpenClSubmission.CommitLocked(commandQueue, memories);
                    return err;
                }
                finally
                {
                    memories.Clear();
                    DiscardPendingArgs();
                }
            }
        }

        #endregion

        #region Execution

        /// <summary>
        /// Executes kernel with 1D work distribution.
        /// </summary>
        public void Execute1D(int globalSize, int localSize) => Execute1D((long)globalSize, localSize);

        /// <summary>
        /// Executes kernel with 1D work distribution using a 64-bit global work size.
        /// </summary>
        public void Execute1D(long globalSize, int localSize)
        {
            ThrowIfUnusable();
            GpuLaunchProbe.OnLaunch();
            var globalSizes = new UIntPtr[] { AlignWorkSize(globalSize, localSize) };
            var localSizes = new UIntPtr[] { PositiveWorkSize(localSize, nameof(localSize)) };

            BeginLaunch(TotalOf(globalSizes), TotalOf(localSizes));

            int err = EnqueueKernel(
                _context.CommandQueue, 1, globalSizes, localSizes, IntPtr.Zero);

            if (err != OpenClNativeBindings.CL_SUCCESS)
            {
                throw new InvalidOperationException(
                    $"Failed to enqueue kernel '{_kernelName}': {err}. Recent launches, most recent "
                        + "last: " + Environment.NewLine + GpuKernelDiagnostics.DescribeRecentLaunches());
            }

            EndLaunch();
        }

        /// <summary>
        /// Executes kernel with 2D work distribution.
        /// </summary>
        public void Execute2D(int globalSizeX, int globalSizeY, int localSizeX, int localSizeY)
        {
            ThrowIfUnusable();
            GpuLaunchProbe.OnLaunch();
            var globalSizes = new UIntPtr[]
            {
                AlignWorkSize(globalSizeX, localSizeX),
                AlignWorkSize(globalSizeY, localSizeY)
            };
            var localSizes = new UIntPtr[]
            {
                PositiveWorkSize(localSizeX, nameof(localSizeX)),
                PositiveWorkSize(localSizeY, nameof(localSizeY))
            };

            BeginLaunch(TotalOf(globalSizes), TotalOf(localSizes));

            int err = EnqueueKernel(
                _context.CommandQueue, 2, globalSizes, localSizes, IntPtr.Zero);

            if (err != OpenClNativeBindings.CL_SUCCESS)
            {
                throw new InvalidOperationException(
                    $"Failed to enqueue kernel '{_kernelName}': {err}. Recent launches, most recent "
                        + "last: " + Environment.NewLine + GpuKernelDiagnostics.DescribeRecentLaunches());
            }

            EndLaunch();
        }

        /// <summary>
        /// Launches one work item per (x, y, plane) of a stack of <paramref name="width"/> x <paramref name="height"/>
        /// planes, in 64-item work groups shaped to the plane. The kernel must return for x &gt;= width, y &gt;= height and
        /// planes past the last. A fixed 8 x 8 group left 60 of its 64 items idle on a 2 x 2 map and 63 on a 1 x 1 one,
        /// so a pool over VGG-11's last maps ran a work group per output.
        /// </summary>
        internal void ExecutePlanes(int width, int height, int planes)
        {
            int lx = Math.Min(8, PowerOfTwoAtLeast(width)), ly = Math.Min(8, PowerOfTwoAtLeast(height));
            // The plane axis takes the rest of the 64, capped at the device's z limit (OpenCL guarantees only 1) and at
            // this kernel's group limit; the kernels launched here bound-check every item, so a smaller group is fine.
            ulong[] itemLimits = _context.MaxWorkItemSizes;
            ulong zLimit = itemLimits.Length > 2 && itemLimits[2] > 0 ? itemLimits[2] : 1;
            ulong groupLimit = MaxWorkGroupSize / (ulong)(lx * ly);
            int lz = (int)Math.Max(1, Math.Min((ulong)(64 / (lx * ly)), Math.Min(zLimit, groupLimit)));
            Execute3D(width, height, planes, lx, ly, lz);
        }

        private ulong _maxWorkGroupSize;

        /// <summary>
        /// The most work items one group of this compiled kernel may hold (CL_KERNEL_WORK_GROUP_SIZE), or the device's
        /// limit when the driver does not report it. Read once.
        /// </summary>
        internal ulong MaxWorkGroupSize
        {
            get
            {
                if (_maxWorkGroupSize != 0) return _maxWorkGroupSize;
                ulong limit = (ulong)OpenClNativeBindings.GetKernelWorkGroupInfoSizeT(_kernel, _context.Device,
                    OpenClNativeBindings.CL_KERNEL_WORK_GROUP_SIZE);
                if (limit == 0) limit = _context.MaxWorkGroupSize;
                _maxWorkGroupSize = limit;
                return limit;
            }
        }

        private int _localMemoryFits;

        /// <summary>
        /// Whether one group's local memory (CL_KERNEL_LOCAL_MEM_SIZE) fits the device's (CL_DEVICE_LOCAL_MEM_SIZE). A kernel
        /// whose __local arrays are sized for a 64 KB part builds on a 32 KB one (gfx90c) and then fails every launch with
        /// CL_OUT_OF_RESOURCES. True when the driver reports neither. Read once.
        /// </summary>
        internal bool FitsDeviceLocalMemory
        {
            get
            {
                int cached = _localMemoryFits;
                if (cached != 0) return cached == 1;
                ulong used = OpenClNativeBindings.GetKernelWorkGroupInfoULong(_kernel, _context.Device,
                    OpenClNativeBindings.CL_KERNEL_LOCAL_MEM_SIZE);
                bool fits = used == 0 || _context.LocalMemSize == 0 || used <= _context.LocalMemSize;
                _localMemoryFits = fits ? 1 : 2;
                return fits;
            }
        }

        private static int PowerOfTwoAtLeast(int n)
        {
            int p = 1;
            while (p < n && p < 8) p <<= 1;
            return p;
        }

        /// <summary>
        /// Executes kernel with 3D work distribution.
        /// </summary>
        public void Execute3D(int globalSizeX, int globalSizeY, int globalSizeZ, int localSizeX, int localSizeY, int localSizeZ)
        {
            ThrowIfUnusable();
            GpuLaunchProbe.OnLaunch();
            var globalSizes = new UIntPtr[]
            {
                AlignWorkSize(globalSizeX, localSizeX),
                AlignWorkSize(globalSizeY, localSizeY),
                AlignWorkSize(globalSizeZ, localSizeZ)
            };
            var localSizes = new UIntPtr[]
            {
                PositiveWorkSize(localSizeX, nameof(localSizeX)),
                PositiveWorkSize(localSizeY, nameof(localSizeY)),
                PositiveWorkSize(localSizeZ, nameof(localSizeZ))
            };

            BeginLaunch(TotalOf(globalSizes), TotalOf(localSizes));

            int err = EnqueueKernel(
                _context.CommandQueue, 3, globalSizes, localSizes, IntPtr.Zero);

            if (err != OpenClNativeBindings.CL_SUCCESS)
            {
                throw new InvalidOperationException(
                    $"Failed to enqueue kernel '{_kernelName}': {err}. Recent launches, most recent "
                        + "last: " + Environment.NewLine + GpuKernelDiagnostics.DescribeRecentLaunches());
            }

            EndLaunch();
        }

        #endregion

        #region Stream-Specific Execution

        /// <summary>
        /// Executes kernel with 1D work distribution on a specific command queue.
        /// </summary>
        /// <param name="commandQueue">The command queue handle to execute on.</param>
        /// <param name="globalSize">The global work size.</param>
        /// <param name="localSize">The local work size.</param>
        public void Execute1DOnQueue(IntPtr commandQueue, int globalSize, int localSize)
        {
            ThrowIfUnusable();
            GpuLaunchProbe.OnLaunch();
            var globalSizes = new UIntPtr[] { AlignWorkSize(globalSize, localSize) };
            var localSizes = new UIntPtr[] { PositiveWorkSize(localSize, nameof(localSize)) };

            BeginLaunch(TotalOf(globalSizes), TotalOf(localSizes));

            int err = EnqueueKernel(
                commandQueue, 1, globalSizes, localSizes, IntPtr.Zero);

            if (err != OpenClNativeBindings.CL_SUCCESS)
                throw new InvalidOperationException($"Failed to enqueue kernel on queue: {err}");

            // Finish THIS queue, not the default one. Under AIDOTNET_GPU_SYNC_LAUNCHES the whole
            // point is that a device fault is attributed to the launch that caused it; a path that
            // enqueues and returns without finishing leaves its faults asynchronous and blames
            // whatever synchronises next, which is the behaviour the flag exists to remove.
            EndLaunch(commandQueue);
        }

        /// <summary>
        /// Executes kernel with 2D work distribution on a specific command queue.
        /// </summary>
        /// <param name="commandQueue">The command queue handle to execute on.</param>
        /// <param name="globalSizeX">The global work size in X dimension.</param>
        /// <param name="globalSizeY">The global work size in Y dimension.</param>
        /// <param name="localSizeX">The local work size in X dimension.</param>
        /// <param name="localSizeY">The local work size in Y dimension.</param>
        public void Execute2DOnQueue(IntPtr commandQueue, int globalSizeX, int globalSizeY, int localSizeX, int localSizeY)
        {
            ThrowIfUnusable();
            GpuLaunchProbe.OnLaunch();
            var globalSizes = new UIntPtr[]
            {
                AlignWorkSize(globalSizeX, localSizeX),
                AlignWorkSize(globalSizeY, localSizeY)
            };
            var localSizes = new UIntPtr[]
            {
                PositiveWorkSize(localSizeX, nameof(localSizeX)),
                PositiveWorkSize(localSizeY, nameof(localSizeY))
            };

            BeginLaunch(TotalOf(globalSizes), TotalOf(localSizes));

            int err = EnqueueKernel(
                commandQueue, 2, globalSizes, localSizes, IntPtr.Zero);

            if (err != OpenClNativeBindings.CL_SUCCESS)
                throw new InvalidOperationException($"Failed to enqueue kernel on queue: {err}");

            // Finish THIS queue, not the default one. Under AIDOTNET_GPU_SYNC_LAUNCHES the whole
            // point is that a device fault is attributed to the launch that caused it; a path that
            // enqueues and returns without finishing leaves its faults asynchronous and blames
            // whatever synchronises next, which is the behaviour the flag exists to remove.
            EndLaunch(commandQueue);
        }

        /// <summary>
        /// Executes kernel with 3D work distribution on a specific command queue.
        /// </summary>
        /// <param name="commandQueue">The command queue handle to execute on.</param>
        /// <param name="globalSizeX">The global work size in X dimension.</param>
        /// <param name="globalSizeY">The global work size in Y dimension.</param>
        /// <param name="globalSizeZ">The global work size in Z dimension.</param>
        /// <param name="localSizeX">The local work size in X dimension.</param>
        /// <param name="localSizeY">The local work size in Y dimension.</param>
        /// <param name="localSizeZ">The local work size in Z dimension.</param>
        public void Execute3DOnQueue(IntPtr commandQueue, int globalSizeX, int globalSizeY, int globalSizeZ,
            int localSizeX, int localSizeY, int localSizeZ)
        {
            ThrowIfUnusable();
            GpuLaunchProbe.OnLaunch();
            var globalSizes = new UIntPtr[]
            {
                AlignWorkSize(globalSizeX, localSizeX),
                AlignWorkSize(globalSizeY, localSizeY),
                AlignWorkSize(globalSizeZ, localSizeZ)
            };
            var localSizes = new UIntPtr[]
            {
                PositiveWorkSize(localSizeX, nameof(localSizeX)),
                PositiveWorkSize(localSizeY, nameof(localSizeY)),
                PositiveWorkSize(localSizeZ, nameof(localSizeZ))
            };

            BeginLaunch(TotalOf(globalSizes), TotalOf(localSizes));

            int err = EnqueueKernel(
                commandQueue, 3, globalSizes, localSizes, IntPtr.Zero);

            if (err != OpenClNativeBindings.CL_SUCCESS)
                throw new InvalidOperationException($"Failed to enqueue kernel on queue: {err}");

            // Finish THIS queue, not the default one. Under AIDOTNET_GPU_SYNC_LAUNCHES the whole
            // point is that a device fault is attributed to the launch that caused it; a path that
            // enqueues and returns without finishing leaves its faults asynchronous and blames
            // whatever synchronises next, which is the behaviour the flag exists to remove.
            EndLaunch(commandQueue);
        }

        #endregion

        #region Profiled Execution

        /// <summary>
        /// Executes kernel with 2D work distribution on the profiling queue and returns an event handle.
        /// The caller must release the event after getting profiling info.
        /// </summary>
        /// <returns>Event handle for profiling, or IntPtr.Zero if profiling is not available.</returns>
        public IntPtr Execute2DProfiled(int globalSizeX, int globalSizeY, int localSizeX, int localSizeY)
        {
            if (!_context.IsProfilingEnabled)
            {
                // Fall back to non-profiled execution
                Execute2D(globalSizeX, globalSizeY, localSizeX, localSizeY);
                return IntPtr.Zero;
            }

            GpuLaunchProbe.OnLaunch();

            var globalSizes = new UIntPtr[]
            {
                AlignWorkSize(globalSizeX, localSizeX),
                AlignWorkSize(globalSizeY, localSizeY)
            };
            var localSizes = new UIntPtr[]
            {
                PositiveWorkSize(localSizeX, nameof(localSizeX)),
                PositiveWorkSize(localSizeY, nameof(localSizeY))
            };

            BeginLaunch(TotalOf(globalSizes), TotalOf(localSizes));

            // Allocate event handle
            IntPtr eventHandle = Marshal.AllocHGlobal(IntPtr.Size);
            try
            {
                int err = EnqueueKernel(
                    _context.ProfilingCommandQueue, 2, globalSizes, localSizes, eventHandle);

                if (err != OpenClNativeBindings.CL_SUCCESS)
                    throw new InvalidOperationException($"Failed to enqueue kernel: {err}");

                // The enqueue created the event, so from here on WE own it. If the synchronise
                // throws -- which is exactly what sync-launch mode exists to make happen at the
                // faulting launch -- we never return, so the caller never receives the handle and
                // can never release it. Release it before the exception leaves.
                try
                {
                    EndLaunch(_context.ProfilingCommandQueue);
                }
                catch
                {
                    IntPtr orphaned = Marshal.ReadIntPtr(eventHandle);
                    if (orphaned != IntPtr.Zero) OpenClNativeBindings.ReleaseEvent(orphaned);
                    throw;
                }

                // Read the event pointer from the allocated memory
                IntPtr eventPtr = Marshal.ReadIntPtr(eventHandle);
                return eventPtr;
            }
            finally
            {
                Marshal.FreeHGlobal(eventHandle);
            }
        }

        /// <summary>
        /// Executes kernel with 1D work distribution on the profiling queue and returns an event handle.
        /// </summary>
        public IntPtr Execute1DProfiled(int globalSize, int localSize)
        {
            if (!_context.IsProfilingEnabled)
            {
                Execute1D(globalSize, localSize);
                return IntPtr.Zero;
            }


            GpuLaunchProbe.OnLaunch();

            var globalSizes = new UIntPtr[] { AlignWorkSize(globalSize, localSize) };
            var localSizes = new UIntPtr[] { PositiveWorkSize(localSize, nameof(localSize)) };

            BeginLaunch(TotalOf(globalSizes), TotalOf(localSizes));

            IntPtr eventHandle = Marshal.AllocHGlobal(IntPtr.Size);
            try
            {
                int err = EnqueueKernel(
                    _context.ProfilingCommandQueue, 1, globalSizes, localSizes, eventHandle);

                if (err != OpenClNativeBindings.CL_SUCCESS)
                    throw new InvalidOperationException($"Failed to enqueue kernel: {err}");

                // The enqueue created the event, so from here on WE own it. If the synchronise
                // throws -- which is exactly what sync-launch mode exists to make happen at the
                // faulting launch -- we never return, so the caller never receives the handle and
                // can never release it. Release it before the exception leaves.
                try
                {
                    EndLaunch(_context.ProfilingCommandQueue);
                }
                catch
                {
                    IntPtr orphaned = Marshal.ReadIntPtr(eventHandle);
                    if (orphaned != IntPtr.Zero) OpenClNativeBindings.ReleaseEvent(orphaned);
                    throw;
                }

                return Marshal.ReadIntPtr(eventHandle);
            }
            finally
            {
                Marshal.FreeHGlobal(eventHandle);
            }
        }

        #endregion

        /// <summary>The kernel's own argument count, queried once. -1 when unavailable.</summary>
        private int _declaredArgCount = -2;   // -2 = not yet queried, -1 = device would not say

        private int DeclaredArgCount
        {
            get
            {
                if (_declaredArgCount == -2)
                {
                    _declaredArgCount = OpenClNativeBindings.GetKernelNumArgs(_kernel);
                }

                return _declaredArgCount;
            }
        }

        /// <summary>
        /// Validates the launch, records it in the diagnostics journal, and -- under
        /// AIDOTNET_GPU_SYNC_LAUNCHES -- finishes the queue so an asynchronous fault is attributed
        /// to THIS launch rather than to whatever synchronises next.
        /// </summary>
        private void BeginLaunch(long globalSize, long localSize)
        {
            int staged = _pendingArgs is null || !ReferenceEquals(_pendingOwner, this)
                ? 0
                : _pendingArgs.Count;

            GpuKernelDiagnostics.ValidateLaunch(
                _kernelName,
                handleIsValid: !_disposed && _kernel != IntPtr.Zero,
                stagedArgCount: staged,
                declaredArgCount: DeclaredArgCount,
                globalSize: globalSize,
                localSize: localSize);

            GpuKernelDiagnostics.RecordLaunch(_kernelName, globalSize, localSize, staged);
        }

        /// <summary>Finishes the queue when synchronous diagnostics are on, so a device fault is
        /// reported against the launch that caused it.</summary>
        /// <summary>Work-item count across however many dimensions the launch uses.</summary>
        private static long TotalOf(UIntPtr[] sizes)
        {
            long total = 1;
            foreach (var size in sizes)
            {
                ulong next = (ulong)size;
                if (next > long.MaxValue || total > long.MaxValue / (long)next)
                    return long.MaxValue;
                total *= (long)next;
            }
            return total;
        }

        internal static UIntPtr AlignWorkSize(int globalSize, int localSize) => AlignWorkSize((long)globalSize, localSize);

        internal static UIntPtr AlignWorkSize(long globalSize, int localSize)
        {
            if (globalSize <= 0) throw new ArgumentOutOfRangeException(nameof(globalSize));
            ulong local = (ulong)PositiveWorkSize(localSize, nameof(localSize));
            ulong global = (ulong)globalSize;
            ulong aligned = checked(((global + local - 1UL) / local) * local);
            if (UIntPtr.Size == 4 && aligned > uint.MaxValue)
                throw new ArgumentOutOfRangeException(nameof(globalSize));
            return (UIntPtr)aligned;
        }

        private static UIntPtr PositiveWorkSize(int value, string parameterName)
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(parameterName);
            return (UIntPtr)(uint)value;
        }

        private void EndLaunch() => EndLaunch(_context.CommandQueue);

        /// <summary>
        /// Finishes THE QUEUE THIS LAUNCH USED. The OnQueue and profiled paths submit to a different
        /// queue than <c>_context.CommandQueue</c>, so finishing the default one would attribute a
        /// fault to the wrong work — or miss it entirely.
        /// </summary>
        private void EndLaunch(IntPtr commandQueue)
        {
            if (!GpuKernelDiagnostics.SynchronousLaunches) return;

            int err = OpenClNativeBindings.Finish(commandQueue);
            if (err != OpenClNativeBindings.CL_SUCCESS)
            {
                throw new InvalidOperationException(
                    $"GPU fault after launching '{_kernelName}' (clFinish returned {err}). Recent "
                        + "launches, most recent last: " + Environment.NewLine
                        + GpuKernelDiagnostics.DescribeRecentLaunches());
            }
        }

        /// <summary>Refuses to launch a kernel whose handle has been released.</summary>
        /// <remarks>
        /// Dispose sets _kernel to IntPtr.Zero, and nothing on the launch path checked it, so a
        /// kernel used after its backend was disposed handed NULL to clSetKernelArg. The OpenCL spec
        /// says that returns CL_INVALID_KERNEL; drivers are not obliged to be careful about it, and
        /// a dereference inside the runtime surfaces as an 0xC0000005 that kills the process with no
        /// managed frame to blame. This turns that into a named, catchable failure that says which
        /// kernel and can be attributed to a test.
        /// </remarks>
        private void ThrowIfUnusable()
        {
            if (_disposed || _kernel == IntPtr.Zero)
            {
                throw new ObjectDisposedException(
                    nameof(DirectOpenClKernel),
                    $"OpenCL kernel '{_kernelName}' was used after its handle was released. The "
                        + "backend that owns it has been disposed while something still held a "
                        + "reference to this kernel.");
            }
        }

        public void Dispose()
        {
            // Released under the SUBMIT LOCK. ThrowIfUnusable is otherwise a time-of-check to
            // time-of-use window: a launch validates the handle, Dispose calls clReleaseKernel, and
            // the launch then hands the released handle to clSetKernelArg. Taking the same lock the
            // apply-and-enqueue critical section holds makes release and submission mutually
            // exclusive, so a validated handle stays valid until its enqueue completes.
            lock (SubmitLock)
            {
                DisposeLocked();
            }
        }

        private void DisposeLocked()
        {
            if (_disposed) return;

            if (_kernel != IntPtr.Zero)
            {
                if (_context.ClaimNative(_kernel)) OpenClNativeBindings.ReleaseKernel(_kernel);
                _kernel = IntPtr.Zero;
            }

            _disposed = true;
        }
    }
}
