// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Threading;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

// Who owns the memory cuBLAS works in. A cuBLAS handle belongs to one thread for good, but its 8 MiB workspace does not
// have to: when every handle kept its own, a training loop that awaits resumed on one pool thread after another and each
// added 8 MiB that stayed allocated for the backend's life, whatever models came and went.
//
// A GEMM may launch several kernels that pass partial results through the workspace, so two threads must not issue GEMMs
// through one workspace at the same time. Once a call has returned, all its kernels are queued on the backend's stream,
// and whatever is queued later runs after them: the workspace can then serve another thread. So a thread borrows a
// workspace for the engine op it is running (GpuOpGate returns it when the op ends), and there are as many as threads
// that issue GEMMs at the same time.
//
// Captured GEMMs use a workspace of their own. A graph keeps the address and replays whenever its plan steps, possibly
// between two kernels of another thread's eager GEMM. Graphs can share one: captures are recorded one at a time
// (CaptureGateFor), and a replay is a single launch on the backend's stream, so two never overlap.
public sealed partial class CudaBackend
{
    // 8 MiB covers the fp32 GEMM algorithms used here.
    private const int CublasWorkspaceFloats = 2 * 1024 * 1024;

    private sealed class CublasScratch
    {
        internal CublasScratch(IGpuBuffer workspace, IGpuBuffer skinnyCounters)
        {
            Workspace = workspace;
            SkinnyCounters = skinnyCounters;
        }

        internal IGpuBuffer Workspace { get; }
        // skinny_gemm_tn's per-tile arrival counters (zero between launches): its partials use Workspace.
        internal IGpuBuffer SkinnyCounters { get; }
        // Autocast split-K partials and the ones vector that reduces them (CudaBackend.AutocastGemm), and partials
        // outgrown while a captured graph may still replay into them.
        internal IGpuBuffer? SplitKPartials;
        internal IGpuBuffer? SplitKOnes;
        internal List<IGpuBuffer>? RetiredSplitKPartials;

        internal void Release()
        {
            Workspace.Dispose();
            SkinnyCounters.Dispose();
            SplitKPartials?.Dispose();
            SplitKPartials = null;
            SplitKOnes?.Dispose();
            SplitKOnes = null;
            if (RetiredSplitKPartials is { } retired)
                foreach (var buffer in retired) buffer.Dispose();
            RetiredSplitKPartials = null;
        }
    }

    private readonly object _cublasScratchLock = new();
    private readonly List<CublasScratch> _allCublasScratch = new();    // every one, for Dispose
    private readonly List<CublasScratch> _idleCublasScratch = new();   // eager ones no thread is using
    private CublasScratch? _captureCublasScratch;
    private long _splitKPartialFloats;                                 // the most an eager split-K GEMM has needed

    /// <summary>The cuBLAS workspaces this backend holds, and how many no thread is using (tests).</summary>
    internal (int Total, int Idle) CublasScratchCountsForTests
    {
        get { lock (_cublasScratchLock) return (_allCublasScratch.Count, _idleCublasScratch.Count); }
    }

    /// <summary>The cuBLAS handles that still refer to this backend (tests).</summary>
    internal int CublasHandlesWithOwnerForTests => System.Linq.Enumerable.Count(_allThreadCublas, tc => tc.Owner is not null);

    // The handles that hold scratch borrowed on this thread, linked through ThreadCublas.NextBorrower.
    [ThreadStatic] private static ThreadCublas? t_scratchBorrowers;

    /// <summary>
    /// Gives back the workspaces this thread borrowed: called as an engine op ends, when no cuBLAS call is being issued.
    /// </summary>
    private static void ReturnBorrowedCublasScratch()
    {
        var tc = t_scratchBorrowers;
        t_scratchBorrowers = null;
        while (tc is not null)
        {
            var next = tc.NextBorrower;
            tc.NextBorrower = null;
            if (!tc.KeepsScratch && tc.Scratch is { } scratch && tc.Owner is { } owner)
            {
                tc.Scratch = null;
                lock (owner._cublasScratchLock)
                    if (!owner._disposed) owner._idleCublasScratch.Add(scratch);
            }
            tc = next;
        }
    }

    private static readonly Action s_returnBorrowedCublasScratch = ReturnBorrowedCublasScratch;

    // Gives tc the scratch its next call must use: the capture's inside a capture, otherwise one no other thread is
    // using. tc.Scratch is null afterwards when cuBLAS has to use its own allocator.
    private void EnsureCublasScratch(ThreadCublas tc, bool capturing)
    {
        tc.Capturing = capturing;
        if (capturing)
        {
            // Whatever the thread borrowed stays borrowed, for the eager GEMMs after the capture.
            tc.CaptureScratch = _captureCublasScratch is { } capture && AttachCublasWorkspace(tc, capture) ? capture : null;
            if (tc.CaptureScratch is null) DetachCublasWorkspace(tc);
            return;
        }

        if (tc.Scratch is null)
        {
            if (tc.WorkspaceRefused)
            {
                DetachCublasWorkspace(tc);
                return;
            }
            CublasScratch? idle = null;
            lock (_cublasScratchLock)
            {
                // Preferably the one still attached to this handle: nothing to do then.
                int index = tc.Attached is { } attached ? _idleCublasScratch.IndexOf(attached) : -1;
                if (index < 0) index = _idleCublasScratch.Count - 1;
                if (index >= 0)
                {
                    idle = _idleCublasScratch[index];
                    _idleCublasScratch.RemoveAt(index);
                }
            }
            tc.OverBudget = false;
            tc.Scratch = idle ?? TryCreateCublasScratch(out tc.OverBudget);
            if (tc.Scratch is null)
            {
                DetachCublasWorkspace(tc);
                return;
            }
            ReturnWhenOpEnds(tc);
        }
        if (AttachCublasWorkspace(tc, tc.Scratch)) return;
        // Refused (or an older cuBLAS without cublasSetWorkspace): this handle keeps cuBLAS's internal allocator, and the
        // capture paths their per-slice fallback. The scratch goes back when the op ends, for the other handles.
        tc.WorkspaceRefused = true;
        DetachCublasWorkspace(tc);
        lock (_cublasScratchLock) _idleCublasScratch.Add(tc.Scratch);
        tc.Scratch = null;
    }

    /// <summary>Whether an eager GEMM of the calling thread needs a new workspace that its model's budget cannot hold. One
    /// this thread has borrowed, or one no thread is using, costs the model nothing.</summary>
    private bool CublasScratchExceedsModelBudget()
    {
        if (ModelHasRoomForCublasScratch()) return false;
        if (_threadCublas is { IsValueCreated: true } local && local.Value is { Scratch: not null }) return false;
        lock (_cublasScratchLock) return _idleCublasScratch.Count == 0;
    }

    /// <summary>Whether the calling thread's next eager cuBLAS call would work without scratch because its model's budget has
    /// no room for it: cuBLAS would then allocate a workspace of its own, which no budget counts. Takes the scratch.</summary>
    private bool WorksWithoutScratchForBudget()
    {
        if (ModelGpuMemory.For(this) is null || IsStreamCapturing()) return false;
        _ = _cublasHandle;
        return _threadCublas?.Value is { Current: null, OverBudget: true };
    }

    private bool ModelHasRoomForCublasScratch()
        => ModelGpuMemory.For(this) is not { } memory
           || memory.CanFit((long)(CublasWorkspaceFloats + SkinnyCounterSlots) * sizeof(float));

    private static void ReturnWhenOpEnds(ThreadCublas tc)
    {
        tc.NextBorrower = t_scratchBorrowers;
        t_scratchBorrowers = tc;
        GpuOpGate.RunWhenThreadOpEnds(s_returnBorrowedCublasScratch);
    }

    // Before a handle works without scratch: it is still attached to the workspace of an earlier op, which another
    // thread may be using by now. cublasSetStream puts it back on cuBLAS's own pool. It has to be this native call: cuBLAS
    // is a native library, and only it can change what its handle is attached to.
    private static void DetachCublasWorkspace(ThreadCublas tc)
    {
        if (tc.Attached is null) return;
        CuBlasNative.CheckCublasStatus(CuBlasNative.cublasSetStream(tc.Handle, tc.Stream), "cublasSetStream(detach workspace)");
        tc.Attached = null;
    }

    /// <summary>Whether the calling thread's handle has scratch for its next call, and whether a workspace is attached to
    /// it (tests).</summary>
    internal (bool HasScratch, bool Attached) CublasBindingForTests
    {
        get
        {
            _ = _cublasHandle;
            var tc = _threadCublas?.Value;
            return (tc?.Current is not null, tc?.Attached is not null);
        }
    }

    // cublasSetStream resets a handle's workspace to cuBLAS's default pool (cuBLAS documentation), so the handle's
    // callers clear Attached whenever they switch its stream.
    private static bool AttachCublasWorkspace(ThreadCublas tc, CublasScratch scratch)
    {
        if (ReferenceEquals(tc.Attached, scratch)) return true;
        try
        {
            if ((int)CuBlasNative.cublasSetWorkspace(tc.Handle, scratch.Workspace.Handle,
                    (UIntPtr)((ulong)CublasWorkspaceFloats * sizeof(float))) != 0)   // CUBLAS_STATUS_SUCCESS
                return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
        tc.Attached = scratch;
        return true;
    }

    private const int CublasScratchRetrySeconds = 10;
    private long _cublasScratchRetryAt = long.MinValue;
    private int _cublasScratchAttempts;

    /// <summary>Makes every new workspace allocation fail, as on a full device (tests).</summary>
    internal bool FailCublasScratchForTests { get; set; }

    /// <summary>Runs before each of a new scratch's two allocations, 0 the workspace and 1 the counters (tests).</summary>
    internal Action<int>? BeforeCublasScratchAllocationForTests { get; set; }

    /// <summary>How often a workspace allocation was attempted (tests).</summary>
    internal int CublasScratchAttemptsForTests => Volatile.Read(ref _cublasScratchAttempts);

    // Null where cuBLAS is to keep its internal allocator: by option (AIDOTNET_CUBLAS_WORKSPACE=0), or because a capture
    // is recording, when an allocation would be pinned to it.
    private CublasScratch? TryCreateCublasScratch(out bool overBudget)
    {
        overBudget = false;
        if (!AiDotNet.Tensors.Engines.DirectGpu.CudaBackendOptions.CublasWorkspace || IsStreamCapturing()) return null;
        // The device refused one a moment ago: cuBLAS's own allocator serves meanwhile. Asking again at every GEMM would
        // run the allocator's out-of-memory recovery each time.
        if (System.Diagnostics.Stopwatch.GetTimestamp() < Interlocked.Read(ref _cublasScratchRetryAt)) return null;
        // Optional memory: a model whose budget has no room for it works without, rather than having its op (or the
        // capture it is preparing) refused.
        if (!ModelHasRoomForCublasScratch())
        {
            overBudget = true;
            return null;
        }
        // cuBLAS keeps the address: never a loan of idle step memory.
        using var noLoans = NoIdleLoans();
        IGpuBuffer? workspace = null;
        CublasScratch scratch;
        try
        {
            Interlocked.Increment(ref _cublasScratchAttempts);
            if (FailCublasScratchForTests) throw new InvalidOperationException("Refused by a test.");
            // The room seen above can be gone by now: another request of the model took it.
            using var optional = ModelGpuMemory.OptionalRequests();
            BeforeCublasScratchAllocationForTests?.Invoke(0);
            workspace = AllocateBuffer(CublasWorkspaceFloats);
            BeforeCublasScratchAllocationForTests?.Invoke(1);
            // Zeroed: skinny_gemm_tn requires every counter at zero between launches (its last block resets one). The
            // sized allocation zero-fills on the device; uploading a zero array was a host-to-device transfer counted
            // against whichever op first used cuBLAS on this thread.
            scratch = new CublasScratch(workspace, AllocateBuffer(SkinnyCounterSlots));
        }
        catch (ModelGpuMemory.OptionalMemoryRefused)
        {
            workspace?.Dispose();
            overBudget = true;
            return null;   // no pause as below: another model may have room
        }
        catch (InvalidOperationException ex)
        {
            workspace?.Dispose();
            Interlocked.Exchange(ref _cublasScratchRetryAt,
                System.Diagnostics.Stopwatch.GetTimestamp() + CublasScratchRetrySeconds * System.Diagnostics.Stopwatch.Frequency);
            System.Diagnostics.Trace.TraceWarning($"[CUDA] No cuBLAS workspace could be allocated: {ex.Message}");
            return null;
        }
        catch
        {
            workspace?.Dispose();
            throw;
        }
        lock (_cublasScratchLock) _allCublasScratch.Add(scratch);
        return scratch;
    }

    // Before a capture begins, since nothing can be allocated inside one: the captures' scratch, with split-K buffers as
    // large as the eager GEMMs before it needed. Under the capture gate.
    private void PrepareCaptureCublasScratch()
    {
        _captureCublasScratch ??= TryCreateCublasScratch(out _);
        long splitK = Interlocked.Read(ref _splitKPartialFloats);
        if (_captureCublasScratch is not { } scratch || splitK <= 0) return;
        try
        {
            using var optional = ModelGpuMemory.OptionalRequests();
            TryGrowSplitKBuffers(scratch, splitK);
        }
        catch (ModelGpuMemory.OptionalMemoryRefused)
        {
            // The captured autocast GEMMs that need them take another route.
        }
    }

    // After the handles that use them were destroyed.
    private void DisposeCublasScratch()
    {
        CublasScratch[] all;
        lock (_cublasScratchLock)
        {
            all = _allCublasScratch.ToArray();
            _allCublasScratch.Clear();
            _idleCublasScratch.Clear();
            _captureCublasScratch = null;
        }
        foreach (var scratch in all) scratch.Release();
    }
}
