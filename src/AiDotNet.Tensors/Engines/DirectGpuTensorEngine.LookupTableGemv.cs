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
    }

    /// <summary>
    /// The uploads of one index array, one per (backend, logical length): a tensor and a zero-offset prefix of it share the
    /// array but not the bytes a GEMV reads, so each keeps its own upload instead of evicting the other's.
    /// </summary>
    private sealed class LutIndexSlot
    {
        public readonly List<LutIndexUpload> Uploads = new();
    }

    private readonly ConditionalWeakTable<byte[], LutIndexSlot> _lutIndicesCache = new();
    // The live slots, for teardown: ConditionalWeakTable cannot be enumerated on every target framework.
    private readonly List<WeakReference<LutIndexSlot>> _lutIndexSlots = new();
    private readonly object _lutIndicesCacheLock = new();
    private int _lutIndexUploadsOutstanding;

    /// <summary>Cached index uploads not yet freed (for tests of the cache's lifetime).</summary>
    internal int LookupIndexUploadsOutstanding => Volatile.Read(ref _lutIndexUploadsOutstanding);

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
            var liveSlots = _lutIndexSlots
                .Select(weak => weak.TryGetTarget(out var slot) ? slot : null)
                .OfType<LutIndexSlot>();
            foreach (var slot in liveSlots)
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
            using var inputBuf = GetOrAllocateBuffer(backend, input);
            using var codebookBuf = GetOrAllocateBuffer(backend, codebook);
            using var scalesBuf = GetOrAllocateBuffer(backend, rowScales);
            // Validates every index against the codebook (the kernels cannot report one past it) before any launch. The
            // lease holds the buffer until this call's launch is queued, on every path including a failed output
            // allocation: a cached upload another call replaces meanwhile is freed only after it is returned.
            using var indicesLease = AcquireLookupIndices(backend, packedIndices, codebookSize);
            var indicesBuf = indicesLease.Buffer;
            Tensor<T> result;
            var output = AllocateOutputBuffer(backend, outFeatures);
            try
            {
                lut.LookupTableGemv(
                    inputBuf.Buffer, indicesBuf, codebookBuf.Buffer, scalesBuf.Buffer, output.Buffer,
                    outFeatures, inFeatures, numGroups, codebookSize, vecDim);
                result = DeferTensorResult<T>(backend, output.Buffer, outFeatures, outShape);
                output.RelinquishOwnership();
            }
            catch
            {
                output.Dispose();
                throw;
            }

            if (DifferentiableOps.IsRecording<T>())
            {
                RecordLookupTableGemv(result, input, codebook, rowScales, SnapshotLookupIndices(packedIndices),
                    outFeatures, inFeatures, vecDim, numGroups);
            }
            return result;
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback("TensorLookupTableGemv", capabilityGap);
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
                    slot = new LutIndexSlot();
                    _lutIndicesCache.Add(backing, slot);
                    _lutIndexSlots.RemoveAll(w => !w.TryGetTarget(out _));
                    _lutIndexSlots.Add(new WeakReference<LutIndexSlot>(slot));
                }

                int existing = slot.Uploads.FindIndex(u => ReferenceEquals(u.Backend, backend) && u.ByteLength == byteLen);
                if (existing >= 0 && slot.Uploads[existing].MutationVersion == version)
                {
                    var cached = slot.Uploads[existing];
                    if (cached.MaxIndex >= codebookSize)
                        ValidateLookupTableIndices(memory.Span, codebookSize);
                    cached.Borrowers++;
                    return new LutIndexLease(this, cached);
                }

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
                    slot.Uploads.Add(upload);
                }
                upload.Borrowers++;
                return new LutIndexLease(this, upload);
            }
        }

        ValidateLookupTableIndices(memory.Span, codebookSize);
        return new LutIndexLease(backend, UploadLookupIndices(backend, memory.Span, paddedLen));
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
