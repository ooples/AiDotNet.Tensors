// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    private sealed class CachedByteBufferEntry
    {
        public IDirectGpuBackend Backend { get; }
        public IGpuBuffer Buffer { get; }
        public int ByteLength { get; }
        public int Version { get; }
        public int StorageMutationVersion { get; }
        public byte MaxIndex { get; }

        public CachedByteBufferEntry(
            IDirectGpuBackend backend,
            IGpuBuffer buffer,
            int byteLength,
            int version,
            int storageMutationVersion,
            byte maxIndex)
        {
            Backend = backend;
            Buffer = buffer;
            ByteLength = byteLength;
            Version = version;
            StorageMutationVersion = storageMutationVersion;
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
            var indicesBuf = GetOrUploadLookupIndicesBuffer(backend, packedIndices, codebookSize, out bool ownsIndicesBuf);
            try
            {
                var output = AllocateOutputBuffer(backend, outFeatures);
                try
                {
                    lut.LookupTableGemv(
                        inputBuf.Buffer, indicesBuf, codebookBuf.Buffer, scalesBuf.Buffer, output.Buffer,
                        outFeatures, inFeatures, numGroups, codebookSize, vecDim);
                    var result = DeferTensorResult<T>(backend, output.Buffer, outFeatures, outShape);
                    output.RelinquishOwnership();
                    return result;
                }
                catch
                {
                    output.Dispose();
                    throw;
                }
            }
            finally
            {
                if (ownsIndicesBuf)
                    indicesBuf.Dispose();
            }
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback("TensorLookupTableGemv", capabilityGap);
            return base.TensorLookupTableGemv(input, packedIndices, codebook, rowScales, outFeatures, inFeatures, vecDim);
        }
    }

    private IGpuBuffer GetOrUploadLookupIndicesBuffer(
        IDirectGpuBackend backend, Tensor<byte> packedIndices, int codebookSize, out bool ownsBuffer)
    {
        int byteLen = packedIndices.Length;
        int paddedLen = checked((byteLen + 3) / 4 * 4);

        if (packedIndices.IsContiguous && packedIndices._storageOffset == 0 && !packedIndices.IsPrefixView)
        {
            var data = packedIndices.GetDataArray();
            if (data.Length >= byteLen)
            {
                int version = packedIndices.Version;
                int storageVersion = packedIndices.StorageMutationVersion;

                lock (_lutIndicesCacheLock)
                {
                    if (_lutIndicesCache.TryGetValue(data, out var cached)
                        && ReferenceEquals(cached.Backend, backend)
                        && cached.ByteLength == byteLen
                        && cached.Version == version
                        && cached.StorageMutationVersion == storageVersion)
                    {
                        if (cached.MaxIndex >= codebookSize)
                        {
                            throw new ArgumentOutOfRangeException(
                                nameof(packedIndices), cached.MaxIndex,
                                $"Codebook index {cached.MaxIndex} out of range [0, {codebookSize}).");
                        }
                        ownsBuffer = false;
                        return cached.Buffer;
                    }

                    byte maxIndex = ValidateAndFindMaxIndex(data.AsSpan(0, byteLen), codebookSize);
                    byte[] uploadBytes = data.Length == paddedLen ? data : PadBytes(data, byteLen, paddedLen);
                    var gpuBuf = backend.AllocateByteBuffer(paddedLen);
                    try
                    {
                        backend.UploadByteBuffer(gpuBuf, uploadBytes);
                    }
                    catch
                    {
                        gpuBuf.Dispose();
                        throw;
                    }

                    _lutIndicesCache.Remove(data);
                    _lutIndicesCache.Add(data, new CachedByteBufferEntry(
                        backend, gpuBuf, byteLen, version, storageVersion, maxIndex));
                    ownsBuffer = false;
                    return gpuBuf;
                }
            }
        }

        var contig = packedIndices.IsContiguous ? packedIndices : packedIndices.Contiguous();
        using var lease = contig.Lease();
        ValidateAndFindMaxIndex(lease.Span, codebookSize);
        var padded = new byte[paddedLen];
        lease.Span.CopyTo(padded);
        var transient = backend.AllocateByteBuffer(paddedLen);
        try
        {
            backend.UploadByteBuffer(transient, padded);
        }
        catch
        {
            transient.Dispose();
            throw;
        }
        ownsBuffer = true;
        return transient;
    }

    private static byte ValidateAndFindMaxIndex(ReadOnlySpan<byte> indices, int codebookSize)
    {
        byte maxIdx = 0;
        for (int i = 0; i < indices.Length; i++)
        {
            byte v = indices[i];
            if (v >= codebookSize)
            {
                throw new ArgumentOutOfRangeException(
                    "packedIndices", v, $"Codebook index {v} out of range [0, {codebookSize}).");
            }
            if (v > maxIdx) maxIdx = v;
        }
        return maxIdx;
    }

    private static byte[] PadBytes(byte[] source, int byteLen, int paddedLen)
    {
        var padded = new byte[paddedLen];
        Buffer.BlockCopy(source, 0, padded, 0, byteLen);
        return padded;
    }
}
