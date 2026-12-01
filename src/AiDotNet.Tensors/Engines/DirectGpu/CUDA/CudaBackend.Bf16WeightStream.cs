// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

// Streamed bf16 weights (IBf16WeightStreamBackend). A weight the engine does not keep on the device was uploaded with a
// synchronous copy on the compute stream: the host waited for every queued kernel before each weight, and the copy then
// ran with the compute stream idle. Here the bytes go through a ring of page-locked chunks on a copy stream into one of
// a ring of device slots, and the compute stream waits for the copy on the device. The host blocks only to reuse a
// staging chunk whose previous copy is still in flight, so it fills the next weight while the device computes. Four
// slots: an op that reads three streamed weights at once (a mixture of experts' gate, up and down banks) holds three.
public sealed partial class CudaBackend : IBf16WeightStreamBackend
{
    // Page-locked staging grows on demand: a chunk is pinned the first time a copy cycles through it, and a copy cycles
    // through at most ceil(bytes / 16 MiB) of them, so weights of up to 16 MiB pin 16 MiB in all; only weights of
    // 128 MiB or more reach the full eight chunks.
    private const int WeightStreamChunkBytes = 16 * 1024 * 1024;
    private const int WeightStreamChunks = 8;

    private sealed class WeightStreamSlot
    {
        public IntPtr Device;
        public long Bytes;
        public IntPtr Uploaded;   // recorded on the copy stream after the slot's last chunk
        public IntPtr Consumed;   // recorded on the compute stream after the widen that read the slot
        public bool ConsumedRecorded;
        public bool InUse;        // handed out by TryStreamBf16Bits until ReleaseStreamedBf16
        // Its consumption event could not be recorded, so nothing orders a refill after its last read: the compute
        // stream is drained before the slot is reused.
        public bool NeedsDrain;
        public IGpuBuffer? View;
    }

    private sealed class WeightStreamChunk
    {
        public IntPtr Pinned;
        public IntPtr Copied;     // recorded on the copy stream after this chunk's host-to-device copy
        public bool CopiedRecorded;
    }

    private readonly object _weightStreamLock = new object();
    private readonly WeightStreamSlot[] _weightStreamSlots =
        { new WeightStreamSlot(), new WeightStreamSlot(), new WeightStreamSlot(), new WeightStreamSlot() };
    private readonly WeightStreamChunk[] _weightStreamChunks = CreateWeightStreamChunks();
    private int _weightStreamNextSlot, _weightStreamNextChunk;
    private IntPtr _weightStreamCopyStream;

    private static WeightStreamChunk[] CreateWeightStreamChunks()
    {
        var chunks = new WeightStreamChunk[WeightStreamChunks];
        for (int i = 0; i < chunks.Length; i++) chunks[i] = new WeightStreamChunk();
        return chunks;
    }

    bool IBf16WeightStreamBackend.CanStreamBf16Weights
        => IsAvailable && !_backendStreamCaptureActive && !IsStreamCapturing()
            && _kernelCache.ContainsKey("convert_bf16_to_fp32_native");

    bool IBf16WeightStreamBackend.TryStreamBf16Widen(ReadOnlySpan<byte> bf16Bytes, IGpuBuffer fp32, int count)
    {
        if (fp32 is null) throw new ArgumentNullException(nameof(fp32));
        if (count <= 0 || fp32.Size < count) return false;
        long bytes = 4L * ((2L * count + 3) / 4);
        if (bf16Bytes.Length < 2L * count || !((IBf16WeightStreamBackend)this).CanStreamBf16Weights) return false;
        using var _ = PushContext();
        lock (_weightStreamLock)
        {
            var slot = UploadToWeightStreamSlot(bf16Bytes, bytes);
            if (slot is null) return false;
            using (var view = new WeightStreamSlotView(slot.Device, (int)(bytes / 4)))
                ((IBf16WidenBackend)this).WidenBf16ToFp32(view, fp32, count);
            RecordSlotConsumed(slot);
            return true;
        }
    }

    IGpuBuffer? IBf16WeightStreamBackend.TryStreamBf16Bits(ReadOnlySpan<byte> bf16Bytes, int words)
    {
        // bf16 values are 2 bytes: exactly 4 * words bytes, or 4 * words - 2 when the last word holds one value.
        if (words <= 0 || bf16Bytes.Length % 2 != 0 || bf16Bytes.Length > 4L * words || 4L * words - bf16Bytes.Length > 2
            || !((IBf16WeightStreamBackend)this).CanStreamBf16Weights)
            return null;
        using var _ = PushContext();
        lock (_weightStreamLock)
        {
            var slot = UploadToWeightStreamSlot(bf16Bytes, 4L * words);
            if (slot is null) return null;
            slot.InUse = true;
            slot.View = new WeightStreamSlotView(slot.Device, words);
            return slot.View;
        }
    }

    void IBf16WeightStreamBackend.ReleaseStreamedBf16(IGpuBuffer bits)
    {
        if (bits is null) throw new ArgumentNullException(nameof(bits));
        using var _ = PushContext();
        lock (_weightStreamLock)
        {
            foreach (var slot in _weightStreamSlots)
            {
                if (!slot.InUse || !ReferenceEquals(slot.View, bits)) continue;
                // Handed back either way: a failed record leaves the slot to be drained before its next use.
                slot.InUse = false;
                slot.View = null;
                // Everything that read the slot is queued on the compute stream before this.
                RecordSlotConsumed(slot);
                return;
            }
            throw new ArgumentException("The buffer is not a streamed weight slot of this backend.", nameof(bits));
        }
    }

    // Caller holds _weightStreamLock under a pushed context. Records the slot's last read on the compute stream. When the
    // record fails the slot's old event no longer covers the reads just queued, so the slot is marked to be drained
    // before reuse, and the failure is rethrown.
    private void RecordSlotConsumed(WeightStreamSlot slot)
    {
        var result = CudaNativeBindings.cuEventRecord(slot.Consumed, _stream);
        if (result != CudaResult.Success)
        {
            slot.ConsumedRecorded = false;
            slot.NeedsDrain = true;
            CuBlasNative.CheckCudaResult(result, "cuEventRecord(slot consumed)");
        }
        slot.ConsumedRecorded = true;
    }

    // A setup call of the stream (the copy stream, events, slot memory, page-locked staging): false when it failed and
    // left the context usable, so TryStreamBf16Widen / TryStreamBf16Bits report "not streamed" and the engine uploads
    // synchronously instead. A sticky fault still throws through CheckCudaResult, which trips the circuit breaker.
    private static bool WeightStreamSetup(CudaResult result, string operation)
    {
        if (result == CudaResult.Success) return true;
        if ((int)result is 700 or 709 or 719) CuBlasNative.CheckCudaResult(result, operation);
        System.Diagnostics.Trace.TraceWarning($"bf16 weight streaming unavailable for this weight: {operation} returned {result}.");
        return false;
    }

    // Caller holds _weightStreamLock under a pushed context. Copies the bytes into the next free slot on the copy
    // stream and orders the compute stream after the copy; null when every slot is handed out or the stream's resources
    // cannot be set up (nothing is queued then).
    private unsafe WeightStreamSlot? UploadToWeightStreamSlot(ReadOnlySpan<byte> bf16Bytes, long bytes)
    {
        if (_weightStreamCopyStream == IntPtr.Zero
            && !WeightStreamSetup(
                CudaNativeBindings.cuStreamCreate(out _weightStreamCopyStream, CudaNativeBindings.CU_STREAM_NON_BLOCKING),
                "cuStreamCreate(weight stream)"))
        {
            _weightStreamCopyStream = IntPtr.Zero;
            return null;
        }
        WeightStreamSlot? slot = null;
        for (int i = 0; i < _weightStreamSlots.Length && slot is null; i++)
        {
            var candidate = _weightStreamSlots[(_weightStreamNextSlot + i) % _weightStreamSlots.Length];
            if (!candidate.InUse)
            {
                slot = candidate;
                _weightStreamNextSlot = (_weightStreamNextSlot + i + 1) % _weightStreamSlots.Length;
            }
        }
        if (slot is null) return null;
        if (slot.NeedsDrain)
        {
            // The slot's last reads were not recorded: wait for the compute stream before it is overwritten.
            CuBlasNative.CheckCudaResult(CudaNativeBindings.cuStreamSynchronize(_stream), "cuStreamSynchronize(slot drain)");
            slot.NeedsDrain = false;
        }
        if (!EnsureWeightStreamSlot(slot, bytes)) return null;
        // Every staging chunk this copy cycles through, before any copy is queued. The whole slot extent is written:
        // the bytes given, then zeros up to the 32-bit word boundary (an odd element count leaves half a word), so no
        // byte of an earlier weight survives in the slot.
        long valid = Math.Min(bytes, bf16Bytes.Length);
        long chunksUsed = Math.Min(WeightStreamChunks, (bytes + WeightStreamChunkBytes - 1) / WeightStreamChunkBytes);
        for (int i = 0; i < chunksUsed; i++)
            if (!EnsureWeightStreamChunk(_weightStreamChunks[(_weightStreamNextChunk + i) % _weightStreamChunks.Length]))
                return null;

        // The copy stream refills the slot only after the compute stream's last read of it.
        if (slot.ConsumedRecorded)
            CuBlasNative.CheckCudaResult(
                CudaNativeBindings.cuStreamWaitEvent(_weightStreamCopyStream, slot.Consumed, 0), "cuStreamWaitEvent(slot consumed)");
        fixed (byte* src = bf16Bytes)
        {
            long copied = 0;
            while (copied < bytes)
            {
                int n = (int)Math.Min(WeightStreamChunkBytes, bytes - copied);
                int data = (int)Math.Max(0, Math.Min(n, valid - copied));
                var chunk = _weightStreamChunks[_weightStreamNextChunk];
                _weightStreamNextChunk = (_weightStreamNextChunk + 1) % _weightStreamChunks.Length;
                // The chunk's previous copy may still be reading its pinned bytes.
                if (chunk.CopiedRecorded)
                    CuBlasNative.CheckCudaResult(CudaNativeBindings.cuEventSynchronize(chunk.Copied), "cuEventSynchronize(chunk copied)");
                Buffer.MemoryCopy(src + copied, (void*)chunk.Pinned, WeightStreamChunkBytes, data);
                if (data < n) new Span<byte>((byte*)chunk.Pinned + data, n - data).Clear();
                CuBlasNative.CheckCudaResult(
                    CudaNativeBindings.cuMemcpyHtoDAsync((IntPtr)((long)slot.Device + copied), chunk.Pinned, (ulong)n, _weightStreamCopyStream),
                    "cuMemcpyHtoDAsync(weight stream)");
                CuBlasNative.CheckCudaResult(CudaNativeBindings.cuEventRecord(chunk.Copied, _weightStreamCopyStream),
                    "cuEventRecord(chunk copied)");
                chunk.CopiedRecorded = true;
                copied += n;
            }
        }
        CuBlasNative.CheckCudaResult(CudaNativeBindings.cuEventRecord(slot.Uploaded, _weightStreamCopyStream), "cuEventRecord(slot uploaded)");
        // Compute stream: everything queued after this sees the slot's new contents.
        CuBlasNative.CheckCudaResult(CudaNativeBindings.cuStreamWaitEvent(_stream, slot.Uploaded, 0), "cuStreamWaitEvent(slot uploaded)");
        return slot;
    }

    // Caller holds _weightStreamLock under a pushed context. A chunk's page-locked bytes and copy event; false when
    // either cannot be made (the chunk keeps what it has and is set up again on the next stream).
    private bool EnsureWeightStreamChunk(WeightStreamChunk chunk)
    {
        if (chunk.Copied == IntPtr.Zero
            && !WeightStreamSetup(CudaNativeBindings.cuEventCreate(out chunk.Copied, CudaNativeBindings.CU_EVENT_DISABLE_TIMING),
                "cuEventCreate(chunk copied)"))
        {
            chunk.Copied = IntPtr.Zero;
            return false;
        }
        if (chunk.Pinned == IntPtr.Zero
            && !WeightStreamSetup(CuBlasNative.cuMemAllocHost(out chunk.Pinned, WeightStreamChunkBytes), "cuMemAllocHost(weight stream)"))
        {
            chunk.Pinned = IntPtr.Zero;
            return false;
        }
        return true;
    }

    // Caller holds _weightStreamLock under a pushed context. A slot grows to the largest weight streamed through it;
    // false when its events or memory cannot be made.
    private bool EnsureWeightStreamSlot(WeightStreamSlot slot, long bytes)
    {
        if (slot.Uploaded == IntPtr.Zero
            && !WeightStreamSetup(CudaNativeBindings.cuEventCreate(out slot.Uploaded, CudaNativeBindings.CU_EVENT_DISABLE_TIMING),
                "cuEventCreate(slot uploaded)"))
        {
            slot.Uploaded = IntPtr.Zero;
            return false;
        }
        if (slot.Consumed == IntPtr.Zero
            && !WeightStreamSetup(CudaNativeBindings.cuEventCreate(out slot.Consumed, CudaNativeBindings.CU_EVENT_DISABLE_TIMING),
                "cuEventCreate(slot consumed)"))
        {
            slot.Consumed = IntPtr.Zero;
            return false;
        }
        if (slot.Bytes >= bytes) return true;
        if (slot.Device != IntPtr.Zero)
        {
            // Both streams must be past the slot before its memory goes.
            CuBlasNative.CheckCudaResult(CudaNativeBindings.cuStreamSynchronize(_weightStreamCopyStream), "cuStreamSynchronize(weight stream)");
            CuBlasNative.CheckCudaResult(CudaNativeBindings.cuStreamSynchronize(_stream), "cuStreamSynchronize(slot grow)");
            CudaAccountedMemory.Free(slot.Device);
            slot.Device = IntPtr.Zero;
            slot.Bytes = 0;
            slot.ConsumedRecorded = false;
        }
        // Counted on the device's memory account like every other allocation, and refused past its budget (the
        // engine then uploads synchronously).
        if (!WeightStreamSetup(CudaAccountedMemory.Alloc(out slot.Device, (ulong)bytes), "cuMemAlloc(weight stream slot)"))
        {
            slot.Device = IntPtr.Zero;
            return false;
        }
        slot.Bytes = bytes;
        return true;
    }

    long IBf16WeightStreamBackend.StreamSlotBytes => WeightStreamSlotBytes;

    /// <summary>Host bytes page-locked for direct weight copies (diagnostics, tests). None yet.</summary>
    internal long RegisteredWeightHostBytes => 0;

    /// <summary>Bytes copied to the device straight from page-locked store bytes (diagnostics, tests). None yet.</summary>
    internal long WeightHostDirectBytes => 0;

    /// <summary>Device bytes held by the weight-stream slots (diagnostics, tests).</summary>
    internal long WeightStreamSlotBytes
    {
        get
        {
            lock (_weightStreamLock)
            {
                long total = 0;
                foreach (var slot in _weightStreamSlots) total += slot.Bytes;
                return total;
            }
        }
    }

    // Called from Dispose while the context is still alive.
    private void DisposeWeightStream()
    {
        lock (_weightStreamLock)
        {
            if (_weightStreamCopyStream == IntPtr.Zero) return;
            using var _ = PushContext();
            try { CudaNativeBindings.cuStreamSynchronize(_weightStreamCopyStream); } catch { }
            try { CudaNativeBindings.cuStreamSynchronize(_stream); } catch { }
            foreach (var slot in _weightStreamSlots)
            {
                if (slot.Device != IntPtr.Zero) try { CudaAccountedMemory.Free(slot.Device); } catch { }
                if (slot.Uploaded != IntPtr.Zero) try { CudaNativeBindings.cuEventDestroy(slot.Uploaded); } catch { }
                if (slot.Consumed != IntPtr.Zero) try { CudaNativeBindings.cuEventDestroy(slot.Consumed); } catch { }
                slot.Device = IntPtr.Zero; slot.Bytes = 0; slot.Uploaded = IntPtr.Zero; slot.Consumed = IntPtr.Zero;
                slot.ConsumedRecorded = false; slot.InUse = false; slot.NeedsDrain = false; slot.View = null;
            }
            foreach (var chunk in _weightStreamChunks)
            {
                if (chunk.Pinned != IntPtr.Zero) try { ReleaseHostInLiveContext(chunk.Pinned, _cudaContext, _contextGeneration, unregister: false); } catch { }
                if (chunk.Copied != IntPtr.Zero) try { CudaNativeBindings.cuEventDestroy(chunk.Copied); } catch { }
                chunk.Pinned = IntPtr.Zero; chunk.Copied = IntPtr.Zero; chunk.CopiedRecorded = false;
            }
            try { CudaNativeBindings.cuStreamDestroy(_weightStreamCopyStream); } catch { }
            _weightStreamCopyStream = IntPtr.Zero;
        }
    }

    // A non-owning view of a slot for the widen kernel; the slot owns the memory.
    private sealed class WeightStreamSlotView : IGpuBuffer
    {
        public WeightStreamSlotView(IntPtr handle, int words)
        {
            Handle = handle;
            Size = words;
            SizeInBytes = 4L * words;
        }

        public IntPtr Handle { get; }
        public GpuElementType ElementType => GpuElementType.Float32;
        public int Size { get; }
        public long SizeInBytes { get; }
        public void Dispose() { }
    }
}
