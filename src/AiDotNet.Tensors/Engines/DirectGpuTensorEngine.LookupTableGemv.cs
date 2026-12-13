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
    /// index in those bytes (so a hit re-checks the codebook bound without rescanning).
    /// </summary>
    private sealed class CachedByteBufferEntry
    {
        public IDirectGpuBackend Backend { get; }
        public IGpuBuffer Buffer { get; }
        public int ByteLength { get; }
        public int MutationVersion { get; }
        public int MaxIndex { get; }

        public CachedByteBufferEntry(IDirectGpuBackend backend, IGpuBuffer buffer, int byteLength, int mutationVersion, int maxIndex)
        {
            Backend = backend;
            Buffer = buffer;
            ByteLength = byteLength;
            MutationVersion = mutationVersion;
            MaxIndex = maxIndex;
        }
    }

    private readonly ConditionalWeakTable<byte[], CachedByteBufferEntry> _lutIndicesCache = new();
    private readonly object _lutIndicesCacheLock = new();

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
            // Validates every index against the codebook (the kernels cannot report one past it) before any launch.
            var indicesBuf = GetOrUploadLookupIndicesBuffer(backend, packedIndices, codebookSize, out bool ownsIndicesBuf);
            // A transient upload is this call's to free, on every path including a failed output allocation, once the
            // launch queued on it is done; a cached one belongs to the cache.
            using var indicesRelease = new QueuedRelease(backend, ownsIndicesBuf ? indicesBuf : null);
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

    /// <summary>Frees an owned device buffer after the work queued on it, when the scope ends.</summary>
    private readonly struct QueuedRelease : IDisposable
    {
        private readonly IDirectGpuBackend _backend;
        private readonly IGpuBuffer? _buffer;

        public QueuedRelease(IDirectGpuBackend backend, IGpuBuffer? buffer)
        {
            _backend = backend;
            _buffer = buffer;
        }

        public void Dispose()
        {
            if (_buffer is not null) DisposeBufferAfterQueuedUse(_backend, _buffer);
        }
    }

    private static byte[] SnapshotLookupIndices(Tensor<byte> packedIndices)
    {
        var contig = packedIndices.IsContiguous ? packedIndices : packedIndices.Contiguous();
        using var lease = contig.Lease();
        return lease.Span.ToArray();
    }

    private IGpuBuffer GetOrUploadLookupIndicesBuffer(
        IDirectGpuBackend backend, Tensor<byte> packedIndices, int codebookSize, out bool ownsBuffer)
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
                if (_lutIndicesCache.TryGetValue(backing, out var cached)
                    && ReferenceEquals(cached.Backend, backend)
                    && cached.ByteLength == byteLen
                    && cached.MutationVersion == version)
                {
                    if (cached.MaxIndex >= codebookSize)
                        ValidateLookupTableIndices(memory.Span, codebookSize);
                    ownsBuffer = false;
                    return cached.Buffer;
                }

                int maxIndex = MaxLookupIndex(memory.Span);
                if (maxIndex >= codebookSize)
                    ValidateLookupTableIndices(memory.Span, codebookSize);
                var gpuBuf = UploadLookupIndices(backend, memory.Span, paddedLen);

                // A replaced upload is retired once the launches already queued on it finish, so repeated index edits
                // do not keep superseded device buffers alive until finalization.
                if (_lutIndicesCache.TryGetValue(backing, out var replaced))
                {
                    _lutIndicesCache.Remove(backing);
                    DisposeBufferAfterQueuedUse(replaced.Backend, replaced.Buffer);
                }
                _lutIndicesCache.Add(backing, new CachedByteBufferEntry(backend, gpuBuf, byteLen, version, maxIndex));
                ownsBuffer = false;
                return gpuBuf;
            }
        }

        ValidateLookupTableIndices(memory.Span, codebookSize);
        ownsBuffer = true;
        return UploadLookupIndices(backend, memory.Span, paddedLen);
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
