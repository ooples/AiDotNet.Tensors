// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    /// <summary>
    /// A device copy of an index matrix, with the storage mutation stamp read before its bytes were, and the largest
    /// index in those bytes (so a hit re-checks the codebook bound without rescanning). Calls borrow it until their launch
    /// is submitted; a replaced or released upload is freed after its last borrower returns it, behind the queued work.
    /// </summary>
    private sealed class LutIndexUpload
    {
        public LutIndexUpload(IDirectGpuBackend backend, IGpuBuffer buffer, int byteLength, int mutationVersion, int maxIndex)
        {
            Backend = backend;
            Buffer = buffer;
            ByteLength = byteLength;
            MutationVersion = mutationVersion;
            MaxIndex = maxIndex;
        }

        public IDirectGpuBackend Backend { get; }
        public IGpuBuffer Buffer { get; }
        public int ByteLength { get; }
        public int MutationVersion { get; }
        public int MaxIndex { get; }
        public int Borrowers;
        public bool Retired;
        public bool Freed;
        public long LastUse;
    }

    /// <summary>
    /// The uploads of one index array, one per (backend, logical length): a tensor and a zero-offset prefix of it share the
    /// array but not the bytes a GEMV reads, so each keeps its own upload instead of evicting the other's.
    /// </summary>
    private sealed class LutIndexSlot
    {
        public readonly List<LutIndexUpload> Uploads = new();
    }

    /// <summary>A slot and the array it caches, held weakly: once the array is collected, the slot's uploads are retired.</summary>
    private sealed class LutSlotRef
    {
        public LutSlotRef([ReadOnlyOperand] byte[] key, LutIndexSlot slot)
        {
            Key = new WeakReference<byte[]>(key);
            Slot = slot;
        }

        public WeakReference<byte[]> Key { get; }
        public LutIndexSlot Slot { get; }
    }

    /// <summary>
    /// The most lengths one index array keeps uploads for. A caller cycling through many zero-offset prefixes of one large
    /// array would otherwise keep one device copy per length alive as long as the array; past this, the least recently
    /// used upload is retired through the borrower-aware path.
    /// </summary>
    internal const int MaxLookupIndexUploadsPerArray = 4;

    private readonly ConditionalWeakTable<byte[], LutIndexSlot> _lutIndicesCache = new();
    // Every slot, strongly, with its array weakly: teardown and the sweep reach every upload, including those whose array
    // was collected (ConditionalWeakTable cannot be enumerated on every target framework).
    private readonly List<LutSlotRef> _lutIndexSlots = new();
    private readonly object _lutIndicesCacheLock = new();
    private int _lutIndexUploadsOutstanding;
    private long _lutIndexUseClock;

    /// <summary>Index uploads this engine allocated and has not yet freed, cached or held by a captured graph.</summary>
    internal int LookupIndexUploadsOutstanding => Volatile.Read(ref _lutIndexUploadsOutstanding);

    /// <summary>Retires the uploads of index arrays that have been collected. Called under the cache lock.</summary>
    private void SweepCollectedLookupIndexSlots()
    {
        var dead = _lutIndexSlots.Where(slotRef => !slotRef.Key.TryGetTarget(out _)).ToList();
        foreach (var slotRef in dead)
        {
            foreach (var upload in slotRef.Slot.Uploads) RetireLutIndexUpload(upload);
            slotRef.Slot.Uploads.Clear();
            _lutIndexSlots.Remove(slotRef);
        }
    }

    /// <summary>A call's hold on its index buffer until its launch is submitted.</summary>
    private readonly struct LutIndexLease : IDisposable
    {
        private readonly DirectGpuTensorEngine? _engine;
        private readonly LutIndexUpload? _upload;
        private readonly IDirectGpuBackend? _transientBackend;

        public LutIndexLease(DirectGpuTensorEngine engine, LutIndexUpload upload)
        {
            _engine = engine;
            _upload = upload;
            _transientBackend = null;
            Buffer = upload.Buffer;
        }

        public LutIndexLease(IDirectGpuBackend backend, IGpuBuffer transient)
        {
            _engine = null;
            _upload = null;
            _transientBackend = backend;
            Buffer = transient;
        }

        public IGpuBuffer Buffer { get; }

        public void Dispose()
        {
            if (_upload is not null && _engine is not null) _engine.ReturnLutIndexUpload(_upload);
            else if (_transientBackend is not null) DisposeBufferAfterQueuedUse(_transientBackend, Buffer);
        }
    }

    private void ReturnLutIndexUpload(LutIndexUpload upload)
    {
        lock (_lutIndicesCacheLock)
        {
            upload.Borrowers--;
            if (upload.Retired && upload.Borrowers == 0) FreeLutIndexUpload(upload);
        }
    }

    // Called under _lutIndicesCacheLock.
    private void RetireLutIndexUpload(LutIndexUpload upload)
    {
        upload.Retired = true;
        if (upload.Borrowers == 0) FreeLutIndexUpload(upload);
    }

    // Called under _lutIndicesCacheLock: the free waits for the launches already queued on the buffer.
    private void FreeLutIndexUpload(LutIndexUpload upload)
    {
        if (upload.Freed) return;
        upload.Freed = true;
        Interlocked.Decrement(ref _lutIndexUploadsOutstanding);
        DisposeBufferAfterQueuedUse(upload.Backend, upload.Buffer);
    }

    /// <summary>Engine teardown: every cached index upload is retired (and freed once no call still borrows it).</summary>
    private void ReleaseLookupIndexUploads()
    {
        lock (_lutIndicesCacheLock)
        {
            foreach (var slot in _lutIndexSlots.Select(slotRef => slotRef.Slot))
            {
                foreach (var upload in slot.Uploads) RetireLutIndexUpload(upload);
                slot.Uploads.Clear();
            }
            _lutIndexSlots.Clear();
        }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorLookupTableGemv<T>(
        Tensor<T> input,
        Tensor<byte> packedIndices,
        Tensor<T> codebook,
        Tensor<T> rowScales,
        int outFeatures,
        int inFeatures,
        int vecDim = 1)
    {
        ValidateLookupTableGemv(input, packedIndices, codebook, rowScales, outFeatures, inFeatures, vecDim,
            out int numGroups, out int codebookSize, out bool rank2Input);

        if (typeof(T) != typeof(float) || GraphMode.IsActive)
            return base.TensorLookupTableGemv(input, packedIndices, codebook, rowScales, outFeatures, inFeatures, vecDim);

        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend) || backend is not ILookupTableGemvBackend lut)
            return base.TensorLookupTableGemv(input, packedIndices, codebook, rowScales, outFeatures, inFeatures, vecDim);

        var outShape = rank2Input ? new[] { 1, outFeatures } : new[] { outFeatures };

        try
        {
            using var inputBuf = new QueuedLease(backend, GetOrAllocateBuffer(backend, input));
            using var codebookBuf = new QueuedLease(backend, GetOrAllocateBuffer(backend, codebook));
            using var scalesBuf = new QueuedLease(backend, GetOrAllocateBuffer(backend, rowScales));
            // Validates every index against the codebook (the kernels cannot report one past it) before any launch. The
            // lease holds the buffer until this call's launch is queued, on every path including a failed output
            // allocation: a cached upload another call replaces meanwhile is freed only after it is returned.
            using var indicesLease = AcquireLookupIndices(backend, packedIndices, codebookSize);
            var indicesBuf = indicesLease.Buffer;
            Tensor<T> result;
            var output = AllocateFullyWrittenOutputBuffer(backend, outFeatures);
            try
            {
                lut.LookupTableGemv(
                    inputBuf.Buffer, indicesBuf, codebookBuf.Buffer, scalesBuf.Buffer, output.Buffer,
                    outFeatures, inFeatures, numGroups, codebookSize, vecDim);
                result = DeferTensorResult<T>(backend, output.Buffer, outFeatures, outShape);
                output.RelinquishOwnership();
            }
            finally
            {
                output.DisposeAfterQueuedUse(backend);
            }

            if (DifferentiableOps.IsRecording<T>())
            {
                RecordLookupTableGemv(result, input, codebook, rowScales, SnapshotLookupIndices(packedIndices),
                    outFeatures, inFeatures, vecDim, numGroups);
            }
            return result;
        }
        catch (NotSupportedException capabilityGap) when (!IsCapturing(backend))
        {
            GpuLaunchProbe.OnFallback("TensorLookupTableGemv", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorLookupTableGemv(input, packedIndices, codebook, rowScales, outFeatures, inFeatures, vecDim);
        }
    }

    private static byte[] SnapshotLookupIndices(Tensor<byte> packedIndices)
    {
        var contig = packedIndices.IsContiguous ? packedIndices : packedIndices.Contiguous();
        using var lease = contig.Lease();
        return lease.Span.ToArray();
    }

    private LutIndexLease AcquireLookupIndices(IDirectGpuBackend backend, Tensor<byte> packedIndices, int codebookSize)
    {
        int byteLen = packedIndices.Length;
        int paddedLen = checked((byteLen + 3) / 4 * 4);
        var contig = packedIndices.IsContiguous ? packedIndices : packedIndices.Contiguous();

        // Read before the bytes: the storage counts mutations only once its stamp has been read, so a write after this
        // point changes the stamp a later call compares.
        int version = contig.StorageMutationVersion;
        using var lease = contig.LeaseReadMemory();
        var memory = lease.Memory;
        var backing = ReadOnlyKernelArray.Backing(memory, out int offset);

        if (backing is not null && offset == 0)
        {
            lock (_lutIndicesCacheLock)
            {
                if (!_lutIndicesCache.TryGetValue(backing, out var slot))
                {
                    SweepCollectedLookupIndexSlots();
                    slot = new LutIndexSlot();
                    _lutIndicesCache.Add(backing, slot);
                    _lutIndexSlots.Add(new LutSlotRef(backing, slot));
                }

                int existing = slot.Uploads.FindIndex(u => ReferenceEquals(u.Backend, backend) && u.ByteLength == byteLen);
                if (existing >= 0 && slot.Uploads[existing].MutationVersion == version)
                {
                    var cached = slot.Uploads[existing];
                    if (cached.MaxIndex >= codebookSize)
                        ValidateLookupTableIndices(memory.Span, codebookSize);
                    ThrowIfCapturingWithoutLookupIndexBindings(backend);
                    cached.Borrowers++;
                    cached.LastUse = ++_lutIndexUseClock;
                    // A captured graph keeps reading this buffer: it borrows the upload for its lifetime and rewrites it
                    // from the index tensor before each replay.
                    RecordLookupIndexBinding(cached, packedIndices, codebookSize);
                    return new LutIndexLease(this, cached);
                }

                // A graph replays the buffer it captured, so the upload must exist before the capture (run the step once
                // uncaptured first), as for host index tensors.
                ThrowIfCapturingLookupIndices(backend);

                int maxIndex = MaxLookupIndex(memory.Span);
                if (maxIndex >= codebookSize)
                    ValidateLookupTableIndices(memory.Span, codebookSize);
                var upload = new LutIndexUpload(backend, UploadLookupIndices(backend, memory.Span, paddedLen), byteLen, version, maxIndex);
                Interlocked.Increment(ref _lutIndexUploadsOutstanding);

                // The stale upload (the array was edited) is freed once its borrowers return it.
                if (existing >= 0)
                {
                    RetireLutIndexUpload(slot.Uploads[existing]);
                    slot.Uploads[existing] = upload;
                }
                else
                {
                    if (slot.Uploads.Count >= MaxLookupIndexUploadsPerArray)
                    {
                        var leastRecent = slot.Uploads.OrderBy(u => u.LastUse).First();
                        RetireLutIndexUpload(leastRecent);
                        slot.Uploads.Remove(leastRecent);
                    }
                    slot.Uploads.Add(upload);
                }
                upload.Borrowers++;
                upload.LastUse = ++_lutIndexUseClock;
                return new LutIndexLease(this, upload);
            }
        }

        ThrowIfCapturingLookupIndices(backend);
        ValidateLookupTableIndices(memory.Span, codebookSize);
        return new LutIndexLease(backend, UploadLookupIndices(backend, memory.Span, paddedLen));
    }

    /// <summary>A captured graph's hold on a lookup-table index upload, rewritten from its tensor before each replay.</summary>
    private sealed class LutIndexBinding
    {
        public LutIndexBinding(LutIndexUpload upload, Tensor<byte> source, int codebookSize)
        {
            Upload = upload;
            Source = source;
            CodebookSize = codebookSize;
        }

        public LutIndexUpload Upload { get; }
        public Tensor<byte> Source { get; }
        public int CodebookSize { get; set; }
    }

    // Called under _lutIndicesCacheLock with the upload already borrowed by the capturing call.
    private void RecordLookupIndexBinding(LutIndexUpload upload, Tensor<byte> source, int codebookSize)
    {
        var bindings = t_indexReplayCapture;
        if (bindings is null || !ReferenceEquals(bindings.Engine, this)) return;
        foreach (var binding in bindings.LookupIndices)
        {
            if (ReferenceEquals(binding.Upload, upload) && ReferenceEquals(binding.Source, source))
            {
                binding.CodebookSize = Math.Min(binding.CodebookSize, codebookSize);
                return;
            }
        }
        upload.Borrowers++;
        bindings.LookupIndices.Add(new LutIndexBinding(upload, source, codebookSize));
    }

    // Before a replay: the graph reads the bytes the index tensor holds now, checked against the codebook like an eager
    // call, written into the buffer the graph captured.
    private static void RefreshLookupIndexBinding(LutIndexBinding binding)
    {
        var upload = binding.Upload;
        if (upload.Freed)
            throw new InvalidOperationException("A captured lookup-table index buffer was released.");
        var contig = binding.Source.IsContiguous ? binding.Source : binding.Source.Contiguous();
        using var lease = contig.Lease();
        if (lease.Span.Length != upload.ByteLength)
            throw new InvalidOperationException("A captured lookup-table index tensor changed length.");
        ValidateLookupTableIndices(lease.Span, binding.CodebookSize);
        var padded = new byte[(upload.ByteLength + 3) / 4 * 4];
        lease.Span.CopyTo(padded);
        upload.Backend.UploadByteBuffer(upload.Buffer, padded);
    }

    private void ReturnLookupIndexBindings(IndexReplayBindings bindings)
    {
        foreach (var binding in bindings.LookupIndices) ReturnLutIndexUpload(binding.Upload);
        bindings.LookupIndices.Clear();
    }

    private static bool IsCapturing(IDirectGpuBackend backend)
        => backend is IGpuGraphCapture capture && capture.IsStreamCapturing();

    private static void ThrowIfCapturingLookupIndices(IDirectGpuBackend backend)
    {
        if (IsCapturing(backend))
            throw new NotSupportedException(
                "A lookup-table index matrix's device copy cannot be created inside a graph capture: run the step " +
                "uncaptured first so the copy exists before the capture.");
    }

    // A capture through the backend's own CaptureGraph has no index bindings: its replay would read the bytes of the
    // capture forever, while an eager call sees every edit. Only this engine's CaptureGpuGraph rewrites the captured
    // buffer from the index tensor before each LaunchGpuGraph, so any other capture is refused.
    private void ThrowIfCapturingWithoutLookupIndexBindings(IDirectGpuBackend backend)
    {
        if (!IsCapturing(backend)) return;
        var bindings = t_indexReplayCapture;
        if (bindings is null || !ReferenceEquals(bindings.Engine, this))
            throw new NotSupportedException(
                "A lookup-table GEMV captured outside this engine's CaptureGpuGraph would replay the index bytes of the " +
                "capture: capture it with CaptureGpuGraph and replay it with LaunchGpuGraph, which refresh the indices.");
    }

    private static int MaxLookupIndex(ReadOnlySpan<byte> indices)
    {
        int max = 0;
        for (int i = 0; i < indices.Length; i++)
        {
            if (indices[i] > max) max = indices[i];
        }
        return max;
    }

    private static IGpuBuffer UploadLookupIndices(IDirectGpuBackend backend, ReadOnlySpan<byte> indices, int paddedLen)
    {
        var padded = new byte[paddedLen];
        indices.CopyTo(padded);
        var gpuBuf = backend.AllocateByteBuffer(paddedLen);
        try
        {
            backend.UploadByteBuffer(gpuBuf, padded);
        }
        catch
        {
            gpuBuf.Dispose();
            throw;
        }
        return gpuBuf;
    }
}
