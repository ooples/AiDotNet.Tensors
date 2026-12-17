// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Threading;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

/// <summary>
/// RAII wrapper around <see cref="IGpuGraphCapture"/> (<see cref="CudaBackend"/>'s private-stream
/// <c>cuStreamBeginCapture</c> / <c>cuStreamEndCapture</c> / <c>cuGraphInstantiate</c> / <c>cuGraphLaunch</c> /
/// <c>cuGraphExecDestroy</c> lifecycle) for capturing and replaying static forward+backward+optimizer step sequences
/// with single-launch overhead.
/// </summary>
internal sealed class CudaGraphRunner : IDisposable
{
    private readonly IGpuGraphCapture _capture;
    private readonly CudaBackend? _cudaBackend;
    private IntPtr _graphExec;
    private long _replayCount;
    private string? _lastFailure;
    private GraphNodeCounts? _lastNodeCounts;
    private bool _disposed;

    /// <summary>Creates a new runner bound to a graph-capture-capable GPU backend.</summary>
    internal CudaGraphRunner(IGpuGraphCapture capture)
    {
        _capture = capture ?? throw new ArgumentNullException(nameof(capture));
        _cudaBackend = capture as CudaBackend;
    }

    /// <summary>True when the underlying backend currently supports graph capture and its context is live.</summary>
    internal bool IsSupported => !_disposed && _capture.SupportsGraphCapture && _capture.ContextIsLive;

    /// <summary>True when an instantiated graph executable is ready to replay.</summary>
    internal bool HasGraph => !_disposed && _graphExec != IntPtr.Zero;

    /// <summary>Total number of <see cref="Replay"/> launches issued through this runner.</summary>
    internal long ReplayCount => Interlocked.Read(ref _replayCount);

    /// <summary>Reason for the most recent failed capture or update attempt, or null if the last attempt succeeded.</summary>
    internal string? LastFailure => _lastFailure;

    /// <summary>Node counts of the most recently captured graph, or null when unavailable.</summary>
    internal GraphNodeCounts? LastNodeCounts => _lastNodeCounts;

    /// <summary>
    /// Captures <paramref name="step"/> into an instantiated CUDA graph executable. Replaces any previously captured
    /// graph. Returns <see langword="false"/> without throwing when capture is unsupported or fails.
    /// </summary>
    internal bool TryCapture(Action step)
    {
        if (step is null) throw new ArgumentNullException(nameof(step));
        ThrowIfDisposed();

        ReleaseGraph();
        _lastFailure = null;
        _lastNodeCounts = null;

        if (!_capture.SupportsGraphCapture || !_capture.ContextIsLive)
        {
            _lastFailure = !_capture.SupportsGraphCapture
                ? "The backend does not support CUDA graph capture."
                : "The CUDA context is no longer live.";
            return false;
        }

        IntPtr handle = _capture.CaptureGraph(step);
        if (handle == IntPtr.Zero)
        {
            _lastFailure = _capture.LastCaptureFailure ?? "CUDA graph capture returned a null handle.";
            return false;
        }

        _graphExec = handle;
        _lastNodeCounts = _capture.LastCaptureNodeCounts;
        return true;
    }

    /// <summary>
    /// Captures <paramref name="step"/> into an instantiated CUDA graph executable, throwing
    /// <see cref="InvalidOperationException"/> if capture fails.
    /// </summary>
    internal void Capture(Action step)
    {
        if (!TryCapture(step))
            throw new InvalidOperationException(_lastFailure ?? "CUDA graph capture failed.");
    }

    /// <summary>
    /// Attempts an in-place <c>cuGraphExecUpdate</c> of the existing graph executable when topology matches
    /// (preserving the instantiated exec handle), falling back to a fresh <see cref="TryCapture"/> if no graph is
    /// captured yet or if the topology changed.
    /// </summary>
    internal bool TryUpdateOrCapture(Action step)
    {
        if (step is null) throw new ArgumentNullException(nameof(step));
        ThrowIfDisposed();

        if (_graphExec != IntPtr.Zero && _cudaBackend is not null && _capture.SupportsGraphCapture && _capture.ContextIsLive)
        {
            if (_cudaBackend.TryUpdateCapturedGraph(_graphExec, step))
            {
                _lastFailure = null;
                _lastNodeCounts = _capture.LastCaptureNodeCounts;
                return true;
            }
        }

        return TryCapture(step);
    }

    /// <summary>
    /// Replays the captured graph on the backend's compute stream. When <paramref name="synchronize"/> is true,
    /// waits for the backend's streams to complete via <see cref="IGpuGraphCapture.LaunchCapturedGraph"/>; otherwise
    /// enqueues asynchronously via <see cref="IGpuGraphCapture.EnqueueCapturedGraph"/>.
    /// </summary>
    internal void Replay(bool synchronize = true)
    {
        ThrowIfDisposed();
        if (_graphExec == IntPtr.Zero)
            throw new InvalidOperationException("No CUDA graph has been captured. Call Capture or TryCapture first.");

        if (synchronize)
            _capture.LaunchCapturedGraph(_graphExec);
        else
            _capture.EnqueueCapturedGraph(_graphExec);

        Interlocked.Increment(ref _replayCount);
    }

    /// <summary>Destroys the currently captured graph executable without disposing this runner.</summary>
    internal void Reset()
    {
        ThrowIfDisposed();
        ReleaseGraph();
        _lastFailure = null;
        _lastNodeCounts = null;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        ReleaseGraph();
    }

    private void ReleaseGraph()
    {
        IntPtr handle = Interlocked.Exchange(ref _graphExec, IntPtr.Zero);
        if (handle != IntPtr.Zero)
            _capture.DestroyCapturedGraph(handle);
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(nameof(CudaGraphRunner));
    }
}
