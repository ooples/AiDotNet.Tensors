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

        public CachedByteBufferEntry(IDirectGpuBackend backend, IGpuBuffer buffer, int byteLength)
        {
            Backend = backend;
            Buffer = buffer;
            ByteLength = byteLength;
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
            var indicesBuf = GetOrUploadLookupIndicesBuffer(backend, packedIndices, out bool ownsIndicesBuf);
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

    private IGpuBuffer GetOrUploadLookupIndicesBuffer(IDirectGpuBackend backend, Tensor<byte> packedIndices, out bool ownsBuffer)
    {
        int byteLen = packedIndices.Length;
        int paddedLen = checked((byteLen + 3) / 4 * 4);

        if (packedIndices.IsContiguous && packedIndices._storageOffset == 0)
        {
            var data = packedIndices.GetDataArray();
            if (data.Length >= byteLen)
            {
                lock (_lutIndicesCacheLock)
                {
                    if (_lutIndicesCache.TryGetValue(data, out var cached)
                        && ReferenceEquals(cached.Backend, backend)
                        && cached.ByteLength == byteLen)
                    {
                        ownsBuffer = false;
                        return cached.Buffer;
                    }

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
                    _lutIndicesCache.Add(data, new CachedByteBufferEntry(backend, gpuBuf, byteLen));
                    ownsBuffer = false;
                    return gpuBuf;
                }
            }
        }

        var contig = packedIndices.IsContiguous ? packedIndices : packedIndices.Contiguous();
        using var lease = contig.Lease();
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

    private static byte[] PadBytes(byte[] source, int byteLen, int paddedLen)
    {
        var padded = new byte[paddedLen];
        Buffer.BlockCopy(source, 0, padded, 0, byteLen);
        return padded;
    }
}
