using System;
using System.Collections.Generic;
using System.Diagnostics;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

/// <summary>
/// Bounded staged host-to-device upload queue with pooled non-timing GPU events and
/// recoverable out-of-memory fallback to synchronous host-to-device copies.
/// </summary>
internal sealed class CudaStagedUploadTracker<TPinned, TEvent> : IDisposable
    where TEvent : class, IDisposable
{
    private readonly object _queueLock = new();
    private readonly object _eventPoolLock = new();
    private readonly Queue<(TPinned Pinned, int Bytes, TEvent Event)> _inFlight = new();
    private readonly Stack<TEvent> _eventPool = new();
    private readonly long _maxBytesInFlight;
    private readonly long _maxSingleUploadBytes;
    private readonly int _maxPooledEvents;
    private readonly Func<int, TPinned> _rentPinned;
    private readonly Action<TPinned, int> _returnPinned;
    private readonly Func<TEvent> _createAndRecordEvent;
    private readonly Action<TEvent> _recordExistingEvent;
    private readonly Func<TEvent, bool> _isEventComplete;
    private readonly Action<TEvent> _synchronizeEvent;
    private readonly Func<bool> _trySynchronizeStream;
    private readonly Action _reclaimOnOom;

    private long _bytesInFlight;
    private volatile bool _disposed;
    private int _reclaimDepth;

    internal CudaStagedUploadTracker(
        long maxBytesInFlight,
        long maxSingleUploadBytes,
        int maxPooledEvents,
        Func<int, TPinned> rentPinned,
        Action<TPinned, int> returnPinned,
        Func<TEvent> createAndRecordEvent,
        Action<TEvent> recordExistingEvent,
        Func<TEvent, bool> isEventComplete,
        Action<TEvent> synchronizeEvent,
        Func<bool> trySynchronizeStream,
        Action reclaimOnOom)
    {
        if (maxBytesInFlight <= 0) throw new ArgumentOutOfRangeException(nameof(maxBytesInFlight));
        if (maxSingleUploadBytes <= 0) throw new ArgumentOutOfRangeException(nameof(maxSingleUploadBytes));
        if (maxPooledEvents < 0) throw new ArgumentOutOfRangeException(nameof(maxPooledEvents));
        _maxBytesInFlight = maxBytesInFlight;
        _maxSingleUploadBytes = maxSingleUploadBytes;
        _maxPooledEvents = maxPooledEvents;
        _rentPinned = rentPinned ?? throw new ArgumentNullException(nameof(rentPinned));
        _returnPinned = returnPinned ?? throw new ArgumentNullException(nameof(returnPinned));
        _createAndRecordEvent = createAndRecordEvent ?? throw new ArgumentNullException(nameof(createAndRecordEvent));
        _recordExistingEvent = recordExistingEvent ?? throw new ArgumentNullException(nameof(recordExistingEvent));
        _isEventComplete = isEventComplete ?? throw new ArgumentNullException(nameof(isEventComplete));
        _synchronizeEvent = synchronizeEvent ?? throw new ArgumentNullException(nameof(synchronizeEvent));
        _trySynchronizeStream = trySynchronizeStream ?? throw new ArgumentNullException(nameof(trySynchronizeStream));
        _reclaimOnOom = reclaimOnOom ?? throw new ArgumentNullException(nameof(reclaimOnOom));
    }

    internal int PooledEventCount
    {
        get
        {
            lock (_eventPoolLock)
            {
                return _eventPool.Count;
            }
        }
    }

    internal int InFlightCount
    {
        get
        {
            lock (_queueLock)
            {
                return _inFlight.Count;
            }
        }
    }

    internal long BytesInFlight
    {
        get
        {
            lock (_queueLock)
            {
                return _bytesInFlight;
            }
        }
    }

    internal static bool IsRecoverableOutOfMemory(Exception ex)
    {
        if (ex is OutOfMemoryException || ex is GpuOutOfMemoryException)
            return true;
        if (ex is InvalidOperationException &&
            ex.Message.IndexOf("Out of memory", StringComparison.OrdinalIgnoreCase) >= 0)
        {
            return true;
        }
        return false;
    }

    private static void DisposeEventSafely(TEvent evt)
    {
        try
        {
            evt.Dispose();
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Trace.WriteLine($"CudaStagedUploadTracker event dispose failed: {ex.Message}");
        }
    }

    internal TEvent RentRecordedEvent()
    {
        TEvent? reused = null;
        lock (_eventPoolLock)
        {
            if (!_disposed && _eventPool.Count > 0)
            {
                reused = _eventPool.Pop();
            }
        }

        if (reused is not null)
        {
            try
            {
                _recordExistingEvent(reused);
                return reused;
            }
            catch
            {
                DisposeEventSafely(reused);
                throw;
            }
        }

        return _createAndRecordEvent();
    }

    internal void ReturnEvent(TEvent evt)
    {
        bool pooled = false;
        lock (_eventPoolLock)
        {
            if (!_disposed && _eventPool.Count < _maxPooledEvents)
            {
                _eventPool.Push(evt);
                pooled = true;
            }
        }

        if (!pooled)
        {
            DisposeEventSafely(evt);
        }
    }

    internal void Drain(bool blockAll)
    {
        bool oomRecovered = false;
        lock (_queueLock)
        {
            while (_inFlight.Count > 0)
            {
                var (pinned, bytes, evt) = _inFlight.Peek();
                try
                {
                    if (!_isEventComplete(evt))
                    {
                        if (!blockAll) break;
                        _synchronizeEvent(evt);
                    }
                }
                catch (Exception ex) when (IsRecoverableOutOfMemory(ex))
                {
                    if (!_trySynchronizeStream())
                        throw;

                    DrainAllSynchronizedLocked();
                    oomRecovered = true;
                    break;
                }

                _inFlight.Dequeue();
                _bytesInFlight -= bytes;
                _returnPinned(pinned, bytes);
                ReturnEvent(evt);
            }
        }

        if (oomRecovered)
        {
            RunReclaimSafely();
        }
    }

    internal bool TryStage(int bytes, Action<TPinned> copyAndEnqueueAsync)
    {
        if (bytes <= 0 || bytes > _maxSingleUploadBytes || _disposed)
            return false;

        try
        {
            Drain(blockAll: false);

            lock (_queueLock)
            {
                if (_disposed)
                    return false;

                while (_inFlight.Count > 0 && _bytesInFlight + bytes > _maxBytesInFlight)
                {
                    var (pinnedOld, bytesOld, evtOld) = _inFlight.Peek();
                    _synchronizeEvent(evtOld);
                    _inFlight.Dequeue();
                    _bytesInFlight -= bytesOld;
                    _returnPinned(pinnedOld, bytesOld);
                    ReturnEvent(evtOld);
                }
            }

            TPinned slot = _rentPinned(bytes);
            try
            {
                copyAndEnqueueAsync(slot);
                TEvent evt = RentRecordedEvent();
                bool enqueued = false;
                lock (_queueLock)
                {
                    if (!_disposed)
                    {
                        _inFlight.Enqueue((slot, bytes, evt));
                        _bytesInFlight += bytes;
                        enqueued = true;
                    }
                }

                if (!enqueued)
                {
                    try
                    {
                        _synchronizeEvent(evt);
                        _returnPinned(slot, bytes);
                    }
                    catch (Exception ex) when (ex is not OutOfMemoryException)
                    {
                        if (_trySynchronizeStream())
                        {
                            _returnPinned(slot, bytes);
                        }
                        Trace.WriteLine($"CudaStagedUploadTracker post-dispose synchronize failed: {ex.Message}");
                    }
                    finally
                    {
                        DisposeEventSafely(evt);
                    }
                    return false;
                }

                return true;
            }
            catch
            {
                // The async copy may already be queued on the stream; only return the pinned slot
                // once stream synchronization confirms no in-flight DMA can write to or read from it.
                if (_trySynchronizeStream())
                {
                    _returnPinned(slot, bytes);
                }
                throw;
            }
        }
        catch (Exception ex) when (IsRecoverableOutOfMemory(ex))
        {
            lock (_queueLock)
            {
                if (_inFlight.Count > 0 && _trySynchronizeStream())
                {
                    DrainAllSynchronizedLocked();
                }
            }

            RunReclaimSafely();
            return false;
        }
    }

    private void DrainAllSynchronizedLocked()
    {
        while (_inFlight.Count > 0)
        {
            var (pinned, bytes, evt) = _inFlight.Dequeue();
            _bytesInFlight -= bytes;
            _returnPinned(pinned, bytes);
            ReturnEvent(evt);
        }
        _bytesInFlight = 0;
    }

    private void RunReclaimSafely()
    {
        if (System.Threading.Interlocked.CompareExchange(ref _reclaimDepth, 1, 0) != 0)
            return;
        try
        {
            _reclaimOnOom();
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Trace.WriteLine($"CudaStagedUploadTracker reclaim callback failed: {ex.Message}");
        }
        finally
        {
            System.Threading.Interlocked.Exchange(ref _reclaimDepth, 0);
        }
    }

    public void Dispose()
    {
        lock (_queueLock)
        {
            _disposed = true;
        }

        try
        {
            Drain(blockAll: true);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Trace.WriteLine($"CudaStagedUploadTracker.Dispose drain failed: {ex.Message}");
        }

        lock (_queueLock)
        {
            if (_inFlight.Count > 0 && _trySynchronizeStream())
            {
                DrainAllSynchronizedLocked();
            }
        }

        List<TEvent>? toDispose = null;
        lock (_eventPoolLock)
        {
            _disposed = true;
            if (_eventPool.Count > 0)
            {
                toDispose = new List<TEvent>(_eventPool.Count);
                while (_eventPool.Count > 0)
                {
                    toDispose.Add(_eventPool.Pop());
                }
            }
        }

        if (toDispose is not null)
        {
            for (int i = 0; i < toDispose.Count; i++)
            {
                DisposeEventSafely(toDispose[i]);
            }
        }
    }
}
