// Copyright (c) CrowdTrainer LLC. All rights reserved.
// IDirectGpuBackend implementation for WebGpuBackend: helpers, memory, GEMM, fused GEMM, broadcast,
// element-wise, capsule, trig, hyperbolic, unary, sparse, reduction, sync, transpose, random.

#if NET7_0_OR_GREATER
using AiDotNet.Tensors.Helpers;
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

public sealed partial class WebGpuBackend
{
    #region Internal Helpers

    private static WebGpuBuffer AsWebGpu(IGpuBuffer buffer)
    {
        if (buffer is not WebGpuBuffer wb)
            throw new ArgumentException("Buffer is not a WebGpuBuffer.", nameof(buffer));
        return wb;
    }

    private void EnsureInitialized()
    {
        if (!_initialized || _disposed)
            throw new GpuCapabilityUnavailableException("WebGPU backend not initialized.");
    }

    private void UploadToBuffer([ReadOnlyOperand] float[] data, IGpuBuffer buffer)
    {
        var wb = AsWebGpu(buffer);
        wb.CopyFrom(data);
    }

    private float[] DownloadBufferData(IGpuBuffer buffer)
    {
        var wb = AsWebGpu(buffer);
        return wb.Download();
    }

    // All compute operations dispatched via GPU kernels - no CPU fallback helpers.

    #endregion

    #region Memory Management

    public float[] DownloadBuffer(IGpuBuffer buffer)
    {
        EnsureInitialized();
        GpuFloatLayout.Require(buffer, nameof(DownloadBuffer));
        var result = DownloadBufferData(buffer);
        GpuLaunchProbe.OnReadback((long)buffer.Size * sizeof(float), GpuBackendType.WebGpu);
        return result;
    }

    // The read the synchronous DownloadBuffer waits on, for callers that must not block.
    internal async Task<float[]> DownloadBufferAsync(IGpuBuffer buffer)
    {
        EnsureInitialized();
        // As DownloadBuffer: a buffer of another element layout would come back as reinterpreted bytes. Thrown inside
        // the async method, so the caller receives it through the task.
        GpuFloatLayout.Require(buffer, nameof(DownloadBufferAsync));
        var result = await AsWebGpu(buffer).DownloadAsync().ConfigureAwait(false);
        GpuLaunchProbe.OnReadback((long)buffer.Size * sizeof(float), GpuBackendType.WebGpu);
        return result;
    }

    public void DownloadBuffer(IGpuBuffer buffer, float[] destination)
    {
        EnsureInitialized();
        if (buffer is null) throw new ArgumentNullException(nameof(buffer));
        if (destination is null) throw new ArgumentNullException(nameof(destination));
        GpuFloatLayout.Require(buffer, nameof(DownloadBuffer));
        if (destination.Length < buffer.Size)
            throw new ArgumentException($"Destination array length ({destination.Length}) is less than buffer size ({buffer.Size}).", nameof(destination));
        if (buffer.Size == 0) return;
        var data = DownloadBufferData(buffer);
        GpuLaunchProbe.OnReadback((long)buffer.Size * sizeof(float), GpuBackendType.WebGpu);
        Array.Copy(data, destination, data.Length);
    }

    public byte[] DownloadByteBuffer(IGpuBuffer buffer, int byteCount)
    {
        EnsureInitialized();
        if (byteCount < 0)
            throw new ArgumentOutOfRangeException(nameof(byteCount), "Byte count must be non-negative.");
        var wb = AsWebGpu(buffer);
        if (byteCount > wb.SizeInBytes)
            throw new ArgumentException($"Requested byte count ({byteCount}) exceeds buffer capacity ({wb.SizeInBytes}).", nameof(byteCount));
        GpuLaunchProbe.OnReadback(byteCount, GpuBackendType.WebGpu);

        var result = new byte[byteCount];
        if (byteCount > 0)
            wb.CopyBytesTo(result);
        return result;
    }

    public void UploadByteBuffer(IGpuBuffer buffer, byte[] data)
    {
        EnsureInitialized();
        if (data is null)
            throw new ArgumentNullException(nameof(data));
        var wb = AsWebGpu(buffer);
        if (data.Length > wb.SizeInBytes)
            throw new ArgumentException($"Host data ({data.Length} bytes) exceeds buffer capacity ({wb.SizeInBytes} bytes).", nameof(data));
        GpuLaunchProbe.OnUpload(data, sizeof(byte), GpuBackendType.WebGpu);

        if (data.Length > 0)
            wb.CopyBytesFrom(data);
    }

    public void Copy(IGpuBuffer source, IGpuBuffer destination, int size) => Copy(source, 0, destination, 0, size);

    // Offsets and length count elements of the buffers' type. Every element is moved as its 4-byte words, read and
    // written as integers: a float load and store need not keep a NaN's bits, and an Int32 from -1 down to -8388607
    // is a NaN pattern. A 1- or 2-byte element shares its word with its neighbours, so those ranges are moved by the
    // packed copy kernel, which rewrites only the elements asked for.
    public void Copy(IGpuBuffer source, int sourceOffset, IGpuBuffer destination, int destinationOffset, int length)
    {
        EnsureInitialized();
        RequireSynchronousRoute();
        int elementBytes = GpuCopyLayout.CheckedElementBytes(source, sourceOffset, destination, destinationOffset, length, nameof(Copy));
        if (length == 0) return;
        // A range copied onto itself moves nothing.
        if (sourceOffset == destinationOffset
            && (ReferenceEquals(source, destination) || AsWebGpu(source).BufferId == AsWebGpu(destination).BufferId))
            return;
        if (elementBytes == sizeof(byte) || elementBytes == sizeof(ushort))
        {
            CopyNarrowElements(source, sourceOffset, destination, destinationOffset, length, elementBytes);
            return;
        }

        if (elementBytes != sizeof(float) && elementBytes != sizeof(double))
            throw new NotSupportedException($"{nameof(Copy)} on WebGPU copies 1-, 2-, 4- or 8-byte elements, not {source.ElementType} ({elementBytes} bytes).");
        int words = elementBytes / sizeof(float);
        CopyWordRange(source, checked(sourceOffset * words), destination, checked(destinationOffset * words), checked(length * words));
    }

    // A copy within one buffer goes through a scratch copy of the source range, so an overlapping move reads what the
    // buffer held before it.
    private void CopyNarrowElements(IGpuBuffer source, int sourceOffset, IGpuBuffer destination, int destinationOffset,
        int length, int elementBytes)
    {
        if (ReferenceEquals(source, destination) || AsWebGpu(source).BufferId == AsWebGpu(destination).BufferId)
        {
            int words = (int)(((long)length * elementBytes + sizeof(uint) - 1) / sizeof(uint));
            using var scratch = AllocateBufferCore(words, zeroInitialize: true);
            GpuPackedCompute.Copy(LaunchPacked, source, sourceOffset, scratch, 0, length, elementBytes);
            GpuPackedCompute.Copy(LaunchPacked, scratch, 0, destination, destinationOffset, length, elementBytes);
            return;
        }

        GpuPackedCompute.Copy(LaunchPacked, source, sourceOffset, destination, destinationOffset, length, elementBytes);
    }

    // This backend serves byte buffers from its float allocations; the tag says the bytes are raw, not floats.
    public IGpuBuffer AllocateByteBuffer(int size) => GpuBufferTyping.TagRaw(AllocateByteBufferCore(size));

    private IGpuBuffer AllocateByteBufferCore(int size)
    {
        if (ModelGpuMemory.For(this) is { } modelMemory)
            return modelMemory.Allocate((long)size * sizeof(byte), (this, size),
                static state => state.Item1.AllocateByteBufferCore(state.Item2));
        if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest)
            return BufferAllocationDiagnostics.Observe("WebGPU", (long)size * sizeof(byte), (this, size),
                static state => state.Item1.AllocateByteBufferCore(state.Item2));
        EnsureInitialized();
        if (size <= 0)
            throw new ArgumentOutOfRangeException(nameof(size), "Byte buffer size must be positive.");
        // WebGPU buffers are float32-addressed. Round up in long-space first
        // to avoid overflow when `size` is near int.MaxValue, then check the
        // actual allocation byte count against the cap.
        long floatCountLong = ((long)size + sizeof(float) - 1) / sizeof(float);
        long actualBytes = floatCountLong * sizeof(float);
        GpuBufferSizeGuard.EnsureFits("WebGPU", actualBytes, MaxBufferAllocBytes, DeviceName);
        // Callers using byte-level access must account for the 4:1 byte-to-float ratio.
        return AllocateBufferCore(checked((int)floatCountLong), zeroInitialize: true);
    }

    // Int buffers share the float allocation paths (same width); the tag is what tells a reader the bits are int32.
    public IGpuBuffer AllocateIntBuffer(int size) => GpuBufferTyping.Tag(AllocateIntBufferCore(size), GpuElementType.Int32);

    private IGpuBuffer AllocateIntBufferCore(int size)
    {
        if (ModelGpuMemory.For(this) is { } modelMemory)
            return modelMemory.Allocate((long)size * sizeof(float), (this, size),
                static state => state.Item1.AllocateIntBufferCore(state.Item2));
        if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest)
            return BufferAllocationDiagnostics.Observe("WebGPU", (long)size * sizeof(float), (this, size),
                static state => state.Item1.AllocateIntBufferCore(state.Item2));
        EnsureInitialized();
        if (size <= 0)
            throw new ArgumentOutOfRangeException(nameof(size), "Int buffer size must be positive.");
        GpuBufferSizeGuard.EnsureFits("WebGPU", (long)size * sizeof(int), MaxBufferAllocBytes, DeviceName);
        return AllocateBufferCore(size, zeroInitialize: true);
    }

    // Int buffers share the float allocation paths (same width); the tag is what tells a reader the bits are int32.
    public IGpuBuffer AllocateIntBuffer(int[] data) => GpuBufferTyping.Tag(AllocateIntBufferCore(data), GpuElementType.Int32);

    private IGpuBuffer AllocateIntBufferCore(int[] data)
    {
        if (data is not null && ModelGpuMemory.For(this) is { } modelMemory)
            return modelMemory.Allocate((long)data.Length * sizeof(float), (this, data),
                static state => state.Item1.AllocateIntBufferCore(state.Item2));
        if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest && data is not null)
            return BufferAllocationDiagnostics.Observe("WebGPU", (long)data.Length * sizeof(float), (this, data),
                static state => state.Item1.AllocateIntBufferCore(state.Item2));
        EnsureInitialized();
        if (data is null)
            throw new ArgumentNullException(nameof(data));
        GpuBufferSizeGuard.EnsureFits("WebGPU", (long)data.Length * sizeof(int), MaxBufferAllocBytes, DeviceName);
        GpuLaunchProbe.OnUpload(data, sizeof(int), GpuBackendType.WebGpu);
        var floatData = new float[data.Length];
        if (data.Length > 0)
            Buffer.BlockCopy(data, 0, floatData, 0, checked(data.Length * sizeof(int)));
        var buffer = WebGpuBuffer.Rent(floatData.Length, out _);
        buffer.CopyFrom(floatData);
        return buffer;
    }

    #endregion

    #region GEMM Operations

    public void Gemm(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1f, float beta = 0f)
    {
        // Matmul autocast: under an open scope the operands are rounded to its 16-bit type first.
        using var autocast = _gemmAutocast.Round(this, ref A, (long)M * K, ref B, (long)K * N);
        if (TryServingDecodeGemv(A, B, C, M, N, K, transB: false, alpha, beta))
            return;
        GemmAsync(A, B, C, M, N, K, alpha, beta).GetAwaiter().GetResult();
    }

    public IGpuBuffer MatMul(IGpuBuffer A, IGpuBuffer B, int M, int N, int K)
    {
        var C = AllocateBuffer(M * N);
        Gemm(A, B, C, M, N, K);
        return C;
    }

    /// <inheritdoc/>
    public void MatMulTransposed(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1f, float beta = 0f)
    {
        // Matmul autocast: under an open scope the operands are rounded to its 16-bit type first.
        using var autocast = _gemmAutocast.Round(this, ref A, (long)M * K, ref B, (long)K * N);
        if (TryServingDecodeGemv(A, B, C, M, N, K, transB: true, alpha, beta))
            return;
        // Routes through the WGSL gemm_transposed_simple kernel which
        // reads B with the [N, K] index pattern — no materialized
        // transpose copy.
        MatMulTransposedAsync(A, B, C, M, N, K, alpha, beta).GetAwaiter().GetResult();
    }

    public void BatchedGemm(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, int batchCount, float alpha = 1f, float beta = 0f)
    {
        // Matmul autocast: under an open scope the operands are rounded to its 16-bit type first.
        using var autocast = _gemmAutocast.Round(this, ref A, (long)batchCount * M * K, ref B, (long)batchCount * K * N);
        // BatchedGemmSource: binding(0)=A, binding(1)=B, binding(2)=C, uniform: batch_size, M, N, K, alpha, beta, pad, pad
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(batchCount),
            BitConverter.Int32BitsToSingle(M),
            BitConverter.Int32BitsToSingle(N),
            BitConverter.Int32BitsToSingle(K),
            alpha,
            beta,
            0, 0
        };
        int totalElements = batchCount * M * N;
        Dispatch3BufferAsync("BatchedGemm", WebGpuKernels.BatchedGemmSource, "batched_gemm",
            A, B, C, uniforms, totalElements).GetAwaiter().GetResult();
    }

    #endregion

    #region Fused GEMM Operations

    // activation: 0=none, 1=relu, 2=gelu, 3=sigmoid, 4=tanh
    private IGpuBuffer GemmBiasActivation(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K, int activationType = 0)
    {
        // Matmul autocast: under an open scope the operands are rounded to its 16-bit type first.
        using var autocast = _gemmAutocast.Round(this, ref A, (long)M * K, ref B, (long)K * N);
        var output = AllocateBuffer(M * N);
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(M),
            BitConverter.Int32BitsToSingle(N),
            BitConverter.Int32BitsToSingle(K),
            BitConverter.Int32BitsToSingle(activationType)
        };
        Dispatch4BufferAsync("FusedGemmBias", WebGpuKernels.FusedGemmBiasSource, "gemm_bias_act",
            A, B, bias, output, uniforms, M * N).GetAwaiter().GetResult();
        return output;
    }

    public IGpuBuffer GemmBiasRelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
        => GemmBiasActivation(A, B, bias, M, N, K, 1);

    public IGpuBuffer GemmBiasGelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
        => GemmBiasActivation(A, B, bias, M, N, K, 2);

    public IGpuBuffer GemmBiasSigmoid(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
        => GemmBiasActivation(A, B, bias, M, N, K, 3);

    public IGpuBuffer GemmBiasTanh(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
        => GemmBiasActivation(A, B, bias, M, N, K, 4);

    public IGpuBuffer GemmBias(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
        => GemmBiasActivation(A, B, bias, M, N, K, 0);

    /// <summary>
    /// Paged-attention decode (P1): out[heads*headDim] = softmax(scale·Q·K)·V over the sequence,
    /// reading K/V from the physical block pool [maxBlocks, blockSize, heads, headDim] via
    /// <paramref name="blockTable"/> (an int buffer of physical block ids). headDim &lt;= 256.
    /// Matches a standard-attention CPU oracle. (scale is passed as its int bit pattern; the WGSL
    /// recovers it via bitcast, since the recurrence-dispatch uniform is i32-only.)
    /// </summary>
    public IGpuBuffer PagedAttentionDecode(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
        int heads, int headDim, int blockSize, int seqLen, float scale)
    {
        GpuKernelGuards.Attention(heads, headDim, blockSize, seqLen, nameof(PagedAttentionDecode));
        GpuKernelGuards.PagedAttentionBuffers(q, kcache, vcache, blockTable, heads, heads, headDim, blockSize, seqLen, 1, nameof(PagedAttentionDecode));
        var output = AllocateBuffer(heads * headDim);
        DispatchRecurrence("paged_attention_decode", WebGpuKernels.PagedAttentionDecodeSource, heads,
            new[] { q, kcache, vcache, blockTable, output },
            new[] { heads, headDim, blockSize, seqLen, BitConverter.SingleToInt32Bits(scale) });
        return output;
    }

    /// <summary>
    /// Prefill / multi-query paged attention (P1, causal): out[numQueries,heads,headDim]; query qi
    /// (logical position startPos+qi) attends to key positions 0..(startPos+qi). headDim &lt;= 256.
    /// </summary>
    public IGpuBuffer PagedAttentionPrefill(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
        int heads, int headDim, int blockSize, int numQueries, int startPos, float scale)
    {
        GpuKernelGuards.Attention(heads, headDim, blockSize, numQueries, nameof(PagedAttentionPrefill));
        if (startPos < 0) throw new ArgumentOutOfRangeException(nameof(startPos));
        GpuKernelGuards.PagedAttentionBuffers(q, kcache, vcache, blockTable, heads, heads, headDim, blockSize, checked(startPos + numQueries), numQueries, nameof(PagedAttentionPrefill));
        var output = AllocateBuffer(numQueries * heads * headDim);
        DispatchRecurrence("paged_attention_prefill", WebGpuKernels.PagedAttentionPrefillSource, numQueries * heads,
            new[] { q, kcache, vcache, blockTable, output },
            new[] { heads, headDim, blockSize, numQueries, startPos, BitConverter.SingleToInt32Bits(scale) });
        return output;
    }

    /// <summary>GQA decode (P1): like <see cref="PagedAttentionDecode"/> but query head h shares KV head
    /// h/(heads/kvHeads); K/V pool is [maxBlocks, blockSize, kvHeads, headDim]. headDim &lt;= 256.</summary>
    public IGpuBuffer PagedAttentionDecodeGqa(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
        int heads, int kvHeads, int headDim, int blockSize, int seqLen, float scale)
    {
        GpuKernelGuards.Attention(heads, headDim, blockSize, seqLen, nameof(PagedAttentionDecodeGqa));
        GpuKernelGuards.Gqa(heads, kvHeads, nameof(PagedAttentionDecodeGqa));
        GpuKernelGuards.PagedAttentionBuffers(q, kcache, vcache, blockTable, heads, kvHeads, headDim, blockSize, seqLen, 1, nameof(PagedAttentionDecodeGqa));
        var output = AllocateBuffer(heads * headDim);
        DispatchRecurrence("paged_attention_decode_gqa", WebGpuKernels.PagedAttentionDecodeGqaSource, heads,
            new[] { q, kcache, vcache, blockTable, output },
            new[] { heads, kvHeads, headDim, blockSize, seqLen, BitConverter.SingleToInt32Bits(scale) });
        return output;
    }

    /// <summary>GQA prefill (P1, causal): like <see cref="PagedAttentionPrefill"/> but query head h shares
    /// KV head h/(heads/kvHeads); K/V pool is [maxBlocks, blockSize, kvHeads, headDim]. headDim &lt;= 256.</summary>
    public IGpuBuffer PagedAttentionPrefillGqa(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
        int heads, int kvHeads, int headDim, int blockSize, int numQueries, int startPos, float scale)
    {
        GpuKernelGuards.Attention(heads, headDim, blockSize, numQueries, nameof(PagedAttentionPrefillGqa));
        GpuKernelGuards.Gqa(heads, kvHeads, nameof(PagedAttentionPrefillGqa));
        if (startPos < 0) throw new ArgumentOutOfRangeException(nameof(startPos));
        GpuKernelGuards.PagedAttentionBuffers(q, kcache, vcache, blockTable, heads, kvHeads, headDim, blockSize, checked(startPos + numQueries), numQueries, nameof(PagedAttentionPrefillGqa));
        var output = AllocateBuffer(numQueries * heads * headDim);
        DispatchRecurrence("paged_attention_prefill_gqa", WebGpuKernels.PagedAttentionPrefillGqaSource, numQueries * heads,
            new[] { q, kcache, vcache, blockTable, output },
            new[] { heads, kvHeads, headDim, blockSize, numQueries, startPos, BitConverter.SingleToInt32Bits(scale) });
        return output;
    }

    /// <summary>Fused decode attention (P2, FlashDecoding): single-query attention over contiguous K/V
    /// [seqLen,kvHeads,headDim], split across work-items and merged by an online-softmax reduction. GQA via
    /// kvHead=h/(heads/kvHeads); pass <paramref name="kvHeads"/> == heads for MHA. headDim &lt;= 256.</summary>
    public IGpuBuffer FlashDecode(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v,
        int heads, int kvHeads, int headDim, int seqLen, float scale, int splits = 0)
    {
        GpuKernelGuards.FlashDecode(heads, kvHeads, headDim, seqLen, nameof(FlashDecode));
        GpuKernelGuards.Capacity(q, (long)heads * headDim, nameof(q), nameof(FlashDecode));
        GpuKernelGuards.Capacity(k, (long)seqLen * kvHeads * headDim, nameof(k), nameof(FlashDecode));
        GpuKernelGuards.Capacity(v, (long)seqLen * kvHeads * headDim, nameof(v), nameof(FlashDecode));
        if (seqLen <= 0) throw new ArgumentOutOfRangeException(nameof(seqLen));
        int effSplits = splits > 0 ? splits : Math.Min(seqLen, 8);
        if (effSplits > seqLen) effSplits = seqLen;
        int splitLen = (seqLen + effSplits - 1) / effSplits;

        var output = AllocateBuffer(heads * headDim);
        var partialM = AllocateBuffer(heads * effSplits);
        var partialL = AllocateBuffer(heads * effSplits);
        var partialAcc = AllocateBuffer(heads * effSplits * headDim);
        try
        {
            DispatchRecurrence("flash_decode_partial", WebGpuKernels.FlashDecodePartialSource, heads * effSplits,
                new[] { q, k, v, partialM, partialL, partialAcc },
                new[] { heads, kvHeads, headDim, seqLen, effSplits, splitLen, BitConverter.SingleToInt32Bits(scale) });
            DispatchRecurrence("flash_decode_reduce", WebGpuKernels.FlashDecodeReduceSource, heads,
                new[] { partialM, partialL, partialAcc, output },
                new[] { heads, headDim, effSplits });
            return output;
        }
        catch { output.Dispose(); throw; }
        finally { partialM.Dispose(); partialL.Dispose(); partialAcc.Dispose(); }
    }

    // Uniform padded to 8 floats (32 bytes) for WebGPU's 16-byte uniform-buffer alignment.
    private static float[] QuantUniforms(int M, int K, int N, int groupSize, int scaleCount) => new float[]
    {
        BitConverter.Int32BitsToSingle(M), BitConverter.Int32BitsToSingle(K), BitConverter.Int32BitsToSingle(N),
        BitConverter.Int32BitsToSingle(groupSize), BitConverter.Int32BitsToSingle(scaleCount), 0f, 0f, 0f
    };

    /// <summary>
    /// Weight-only fused dequant-GEMM for integer weights (int8 or unpacked int4): C[M,N] =
    /// act[M,K] · (scale · W[K,N]). Symmetric per-tensor/per-group scales, matching the CPU oracle
    /// FusedDequantMatmulKernels Q8/Q4. <paramref name="weightsInt"/> is an int buffer (AllocateIntBuffer).
    /// </summary>
    public IGpuBuffer DequantGemmInt(IGpuBuffer activations, IGpuBuffer weightsInt, IGpuBuffer scales,
        int M, int K, int N, int groupSize, int scaleCount)
    {
        GpuKernelGuards.DequantGemm(M, K, N, groupSize, scaleCount, nameof(DequantGemmInt));
        GpuKernelGuards.Capacity(activations, (long)M * K, nameof(activations), nameof(DequantGemmInt));
        GpuKernelGuards.Capacity(weightsInt, (long)K * N, nameof(weightsInt), nameof(DequantGemmInt));
        GpuKernelGuards.Capacity(scales, scaleCount, nameof(scales), nameof(DequantGemmInt));
        var output = AllocateBuffer(M * N);
        Dispatch4BufferAsync("DequantGemmInt", WebGpuKernels.DequantGemmIntSource, "dequant_gemm_int",
            activations, weightsInt, scales, output, QuantUniforms(M, K, N, groupSize, scaleCount), M * N)
            .GetAwaiter().GetResult();
        return output;
    }

    /// <summary>
    /// Weight-only fused dequant-GEMM for OCP FP8 E4M3 weights: C[M,N] = act[M,K] ·
    /// (scale · decode_e4m3(W[K,N])). <paramref name="weightsFp8Raw"/> is an int buffer of raw fp8
    /// bytes (0..255); decode matches Float8E4M3.ToFloat.
    /// </summary>
    public IGpuBuffer DequantGemmFp8E4M3(IGpuBuffer activations, IGpuBuffer weightsFp8Raw, IGpuBuffer scales,
        int M, int K, int N, int groupSize, int scaleCount)
    {
        GpuKernelGuards.DequantGemm(M, K, N, groupSize, scaleCount, nameof(DequantGemmFp8E4M3));
        GpuKernelGuards.Capacity(activations, (long)M * K, nameof(activations), nameof(DequantGemmFp8E4M3));
        GpuKernelGuards.Capacity(weightsFp8Raw, (long)K * N, nameof(weightsFp8Raw), nameof(DequantGemmFp8E4M3));
        GpuKernelGuards.Capacity(scales, scaleCount, nameof(scales), nameof(DequantGemmFp8E4M3));
        var output = AllocateBuffer(M * N);
        Dispatch4BufferAsync("DequantGemmFp8", WebGpuKernels.DequantGemmFp8Source, "dequant_gemm_fp8",
            activations, weightsFp8Raw, scales, output, QuantUniforms(M, K, N, groupSize, scaleCount), M * N)
            .GetAwaiter().GetResult();
        return output;
    }

    #endregion

    #region Broadcast Operations

    public void BiasAdd(IGpuBuffer A, IGpuBuffer bias, IGpuBuffer C, int M, int N)
    {
        Dispatch3BufferAsync("BiasAdd", WebGpuKernels.BiasAddSource, "bias_add",
            A, bias, C, MakeUniformInts2(M, N), M * N).GetAwaiter().GetResult();
    }

    public void Conv2DBiasAdd(IGpuBuffer output, IGpuBuffer bias, int batch, int channels, int spatialSize)
    {
        int total = batch * channels * spatialSize;
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(batch),
            BitConverter.Int32BitsToSingle(channels),
            BitConverter.Int32BitsToSingle(spatialSize),
            0
        };
        Dispatch2BufferAsync("Conv2DBiasAdd", WebGpuKernels.Conv2DBiasAddSource, "conv2d_bias_add",
            output, bias, uniforms, total).GetAwaiter().GetResult();
    }

    #endregion

    #region Element-wise Operations

    public void Add(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => AddAsync(A, B, C, size).GetAwaiter().GetResult();
    /// <summary>In-place multiply of every element of <paramref name="buffer"/> by the device-resident
    /// scalar at <paramref name="scalar"/>[0]. WebGPU counterpart of the CUDA scale_by_device_scalar.
    /// Computed out-of-place into a scratch (WebGPU forbids read+read_write aliasing) then copied back.</summary>
    public void ScaleByDeviceScalar(IGpuBuffer buffer, IGpuBuffer scalar, int size)
    {
        if (size <= 0) return;
        using var scratch = AllocateBuffer(size);
        DispatchBinaryOpAsync("scale_by_device_scalar", buffer, scalar, scratch, size).GetAwaiter().GetResult();
        Copy(scratch, buffer, size);
    }
    public void Subtract(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => SubAsync(A, B, C, size).GetAwaiter().GetResult();
    public void Multiply(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => MulAsync(A, B, C, size).GetAwaiter().GetResult();
    public void Divide(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => DivAsync(A, B, C, size).GetAwaiter().GetResult();
    public void Min(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => MinimumAsync(A, B, C, size).GetAwaiter().GetResult();
    public void Max(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => MaximumAsync(A, B, C, size).GetAwaiter().GetResult();
    public void Scale(IGpuBuffer A, IGpuBuffer B, float scalar, int size) => ScaleAsync(A, B, scalar, size).GetAwaiter().GetResult();

    public void StridedGather(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count)
        => StridedGatherAsync(src, dst, offset, stride, count).GetAwaiter().GetResult();

    public void StridedScatter(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count)
        => StridedScatterAsync(src, dst, offset, stride, count).GetAwaiter().GetResult();

    public void DotProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer result, int size)
    {
        if (size <= 0)
        {
            Scale(result, result, 0f, Math.Max(1, result.Size));
            return;
        }
        if (size > a.Size) throw new ArgumentOutOfRangeException(nameof(size), $"Size ({size}) exceeds buffer A length ({a.Size}).");
        if (size > b.Size) throw new ArgumentOutOfRangeException(nameof(size), $"Size ({size}) exceeds buffer B length ({b.Size}).");

        // Compose: temp = A * B, result = sum(temp)
        using var temp = AllocateBuffer(size);
        Multiply(a, b, temp, size);
        SumAxis(temp, result, 1, size);
    }

    public void StridedDotProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer result,
        int aSize, int bSize, int bOffset, int bStride)
    {
        if (aSize <= 0) { Fill(result, 0f, Math.Max(1, result.Size)); return; }
        if (aSize > a.Size) throw new ArgumentOutOfRangeException(nameof(aSize), $"aSize ({aSize}) exceeds buffer A length ({a.Size}).");
        if (bSize < 0) throw new ArgumentOutOfRangeException(nameof(bSize), "bSize must be non-negative.");

        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(aSize),
            BitConverter.Int32BitsToSingle(bSize),
            BitConverter.Int32BitsToSingle(bOffset),
            BitConverter.Int32BitsToSingle(bStride)
        };
        Dispatch3BufferAsync("StridedDot", WebGpuKernels.StridedDotSource, "strided_dot_product",
            a, b, result, uniforms, 1).GetAwaiter().GetResult();
    }

    public void Power(IGpuBuffer A, IGpuBuffer B, float exponent, int size) => PowerAsync(A, B, exponent, size).GetAwaiter().GetResult();
    public void Abs(IGpuBuffer A, IGpuBuffer B, int size) => AbsAsync(A, B, size).GetAwaiter().GetResult();
    public void Exp(IGpuBuffer A, IGpuBuffer B, int size) => ExpAsync(A, B, size).GetAwaiter().GetResult();
    public void Exp2(IGpuBuffer A, IGpuBuffer B, int size)
        => Dispatch2BufferAsync("AdditionalUnary", WebGpuKernels.AdditionalUnarySource, "exp2_op", A, B, MakeUniform1(size), size).GetAwaiter().GetResult();
    public void Exp10(IGpuBuffer A, IGpuBuffer B, int size)
        => Dispatch2BufferAsync("AdditionalUnary", WebGpuKernels.AdditionalUnarySource, "exp10_op", A, B, MakeUniform1(size), size).GetAwaiter().GetResult();
    public void Log(IGpuBuffer A, IGpuBuffer B, int size) => LogAsync(A, B, size).GetAwaiter().GetResult();
    public void Sqrt(IGpuBuffer A, IGpuBuffer B, int size) => SqrtAsync(A, B, size).GetAwaiter().GetResult();
    public void Sign(IGpuBuffer A, IGpuBuffer B, int size) => SignAsync(A, B, size).GetAwaiter().GetResult();
    public void Relu(IGpuBuffer A, IGpuBuffer B, int size) => ReLUAsync(A, B, size).GetAwaiter().GetResult();
    public void Sigmoid(IGpuBuffer A, IGpuBuffer B, int size) => SigmoidAsync(A, B, size).GetAwaiter().GetResult();
    public void Tanh(IGpuBuffer A, IGpuBuffer B, int size) => TanhAsync(A, B, size).GetAwaiter().GetResult();
    public void Gelu(IGpuBuffer A, IGpuBuffer B, int size) => GeLUAsync(A, B, size).GetAwaiter().GetResult();
    public void Softmax(IGpuBuffer A, IGpuBuffer B, int batchSize, int features)
    {
        // Served by the tuned-kernel registry (#1117); the established kernel is the slot's reference.
        if (batchSize > 0 && features > 0 && SoftmaxSlot.TryExecute(RowShape(batchSize, features), new TunedSoftmaxArgs(A, B, batchSize, features)))
            return;
        SoftmaxReference(A, B, batchSize, features);
    }

    #endregion

    #region Capsule Operations

    public void Squash(IGpuBuffer input, IGpuBuffer output, int numCapsules, int capsuleDim, float epsilon)
    {
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(numCapsules),
            BitConverter.Int32BitsToSingle(capsuleDim),
            epsilon, 0
        };
        Dispatch2BufferAsync("CapsuleSquash", WebGpuKernels.CapsuleSquashSource, "squash",
            input, output, uniforms, numCapsules).GetAwaiter().GetResult();
    }

    public void SquashBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int numCapsules, int capsuleDim, float epsilon)
    {
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(numCapsules),
            BitConverter.Int32BitsToSingle(capsuleDim),
            epsilon, 0
        };
        Dispatch3BufferAsync("CapsuleSquashBackward", WebGpuKernels.CapsuleSquashBackwardSource,
            "squash_backward", gradOutput, input, gradInput, uniforms,
            numCapsules * capsuleDim).GetAwaiter().GetResult();
    }

    public void CapsulePredictions(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer output,
        int batchSize, int inputCapsules, int inputDim, int outputCapsules, int outputDim)
    {
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(batchSize),
            BitConverter.Int32BitsToSingle(inputCapsules),
            BitConverter.Int32BitsToSingle(outputCapsules),
            BitConverter.Int32BitsToSingle(inputDim),
            BitConverter.Int32BitsToSingle(outputDim),
            0, 0, 0
        };
        int total = batchSize * inputCapsules * outputCapsules * outputDim;
        Dispatch3BufferAsync("CapsuleOps", WebGpuKernels.CapsuleOpsSource, "capsule_predictions",
            input, weights, output, uniforms, total).GetAwaiter().GetResult();
    }

    public void CapsuleTransform(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer output,
        int batchSize, int inputCapsules, int inputDim, int numCapsules, int capsuleDim)
        => CapsulePredictions(input, weights, output, batchSize, inputCapsules, inputDim, numCapsules, capsuleDim);

    public void CapsuleWeightedSum(IGpuBuffer coupling, IGpuBuffer predictions, IGpuBuffer output,
        int batchSize, int inputCapsules, int outputCapsules, int capsuleDim)
    {
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(batchSize),
            BitConverter.Int32BitsToSingle(inputCapsules),
            BitConverter.Int32BitsToSingle(outputCapsules),
            0, // inputDim unused
            BitConverter.Int32BitsToSingle(capsuleDim),
            0, 0, 0
        };
        int total = batchSize * outputCapsules * capsuleDim;
        Dispatch3BufferAsync("CapsuleOps", WebGpuKernels.CapsuleOpsSource, "capsule_weighted_sum",
            coupling, predictions, output, uniforms, total).GetAwaiter().GetResult();
    }

    public void CapsuleAgreement(IGpuBuffer predictions, IGpuBuffer output, IGpuBuffer agreement,
        int batchSize, int inputCapsules, int outputCapsules, int capsuleDim)
    {
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(batchSize),
            BitConverter.Int32BitsToSingle(inputCapsules),
            BitConverter.Int32BitsToSingle(outputCapsules),
            0, // inputDim unused
            BitConverter.Int32BitsToSingle(capsuleDim),
            0, 0, 0
        };
        int total = batchSize * inputCapsules * outputCapsules;
        Dispatch3BufferAsync("CapsuleOps", WebGpuKernels.CapsuleOpsSource, "capsule_agreement",
            predictions, output, agreement, uniforms, total).GetAwaiter().GetResult();
    }

    public void TileBatch(IGpuBuffer input, IGpuBuffer output, int repeats, int innerSize)
    {
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(innerSize),
            BitConverter.Int32BitsToSingle(repeats),
            0, 0
        };
        int total = repeats * innerSize;
        Dispatch2BufferAsync("Tile", WebGpuKernels.TileSource, "tile_batch",
            input, output, uniforms, total).GetAwaiter().GetResult();
    }

    public void TileAxis(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize, int repeats)
    {
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(innerSize),
            BitConverter.Int32BitsToSingle(repeats),
            BitConverter.Int32BitsToSingle(outerSize),
            BitConverter.Int32BitsToSingle(axisSize)
        };
        int total = outerSize * axisSize * repeats * innerSize;
        Dispatch2BufferAsync("Tile", WebGpuKernels.TileSource, "tile_axis",
            input, output, uniforms, total).GetAwaiter().GetResult();
    }

    public void PixelShuffle(IGpuBuffer input, IGpuBuffer output,
        int batch, int channels, int inH, int inW, int scale)
    {
        int total = checked(batch * channels * inH * scale * inW * scale);
        Dispatch2BufferAsync("PixelShuffle", WebGpuKernels.PixelShuffleSource, "pixel_shuffle",
            input, output, MakePixelShuffleUniforms(batch, channels, inH, inW, scale, total), total)
            .GetAwaiter().GetResult();
    }

    public void PixelShuffleBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput,
        int batch, int channels, int inH, int inW, int scale)
    {
        int total = checked(batch * channels * scale * scale * inH * inW);
        Dispatch2BufferAsync("PixelShuffle", WebGpuKernels.PixelShuffleSource, "pixel_shuffle_backward",
            gradOutput, gradInput, MakePixelShuffleUniforms(batch, channels, inH, inW, scale, total), total)
            .GetAwaiter().GetResult();
    }

    private static float[] MakePixelShuffleUniforms(
        int batch, int channels, int inH, int inW, int scale, int total)
        => new[]
        {
            BitConverter.Int32BitsToSingle(batch),
            BitConverter.Int32BitsToSingle(channels),
            BitConverter.Int32BitsToSingle(inH),
            BitConverter.Int32BitsToSingle(inW),
            BitConverter.Int32BitsToSingle(scale),
            0f,
            BitConverter.Int32BitsToSingle(total),
            0f
        };

    #endregion

    #region Trigonometric Operations

    public void Sin(IGpuBuffer A, IGpuBuffer B, int size)
        => Dispatch2BufferAsync("Trig", WebGpuKernels.TrigSource, "sin_op", A, B, MakeUniform1(size), size).GetAwaiter().GetResult();
    public void Cos(IGpuBuffer A, IGpuBuffer B, int size)
        => Dispatch2BufferAsync("Trig", WebGpuKernels.TrigSource, "cos_op", A, B, MakeUniform1(size), size).GetAwaiter().GetResult();
    public void Tan(IGpuBuffer A, IGpuBuffer B, int size)
        => Dispatch2BufferAsync("Trig", WebGpuKernels.TrigSource, "tan_op", A, B, MakeUniform1(size), size).GetAwaiter().GetResult();
    public void Asin(IGpuBuffer A, IGpuBuffer B, int size)
        => Dispatch2BufferAsync("Trig", WebGpuKernels.TrigSource, "asin_op", A, B, MakeUniform1(size), size).GetAwaiter().GetResult();
    public void Acos(IGpuBuffer A, IGpuBuffer B, int size)
        => Dispatch2BufferAsync("Trig", WebGpuKernels.TrigSource, "acos_op", A, B, MakeUniform1(size), size).GetAwaiter().GetResult();
    public void Atan(IGpuBuffer A, IGpuBuffer B, int size)
        => Dispatch2BufferAsync("Trig", WebGpuKernels.TrigSource, "atan_op", A, B, MakeUniform1(size), size).GetAwaiter().GetResult();

    #endregion

    #region Hyperbolic Operations

    public void Sinh(IGpuBuffer A, IGpuBuffer B, int size)
        => Dispatch2BufferAsync("Trig", WebGpuKernels.TrigSource, "sinh_op", A, B, MakeUniform1(size), size).GetAwaiter().GetResult();
    public void Cosh(IGpuBuffer A, IGpuBuffer B, int size)
        => Dispatch2BufferAsync("Trig", WebGpuKernels.TrigSource, "cosh_op", A, B, MakeUniform1(size), size).GetAwaiter().GetResult();
    public void Asinh(IGpuBuffer A, IGpuBuffer B, int size)
        => Dispatch2BufferAsync("InverseHyperbolic", WebGpuKernels.InverseHyperbolicSource, "asinh_op", A, B, MakeUniform1(size), size).GetAwaiter().GetResult();
    public void Acosh(IGpuBuffer A, IGpuBuffer B, int size)
        => Dispatch2BufferAsync("InverseHyperbolic", WebGpuKernels.InverseHyperbolicSource, "acosh_op", A, B, MakeUniform1(size), size).GetAwaiter().GetResult();
    public void Atanh(IGpuBuffer A, IGpuBuffer B, int size)
        => Dispatch2BufferAsync("InverseHyperbolic", WebGpuKernels.InverseHyperbolicSource, "atanh_op", A, B, MakeUniform1(size), size).GetAwaiter().GetResult();

    #endregion

    #region Additional Unary Operations

    public void Reciprocal(IGpuBuffer A, IGpuBuffer B, int size)
        => DispatchUnaryOpAsync("reciprocal_op", A, B, size).GetAwaiter().GetResult();
    public void Cbrt(IGpuBuffer A, IGpuBuffer B, int size)
        => Dispatch2BufferAsync("AdditionalUnary", WebGpuKernels.AdditionalUnarySource, "cbrt_op", A, B, MakeUniform1(size), size).GetAwaiter().GetResult();
    public void Negate(IGpuBuffer A, IGpuBuffer B, int size) => NegAsync(A, B, size).GetAwaiter().GetResult();
    public void Floor(IGpuBuffer A, IGpuBuffer B, int size)
        => DispatchUnaryOpAsync("floor_op", A, B, size).GetAwaiter().GetResult();
    public void Ceiling(IGpuBuffer A, IGpuBuffer B, int size)
        => DispatchUnaryOpAsync("ceil_op", A, B, size).GetAwaiter().GetResult();
    public void Round(IGpuBuffer A, IGpuBuffer B, int size)
        => DispatchUnaryOpAsync("round_op", A, B, size).GetAwaiter().GetResult();
    public void Truncate(IGpuBuffer A, IGpuBuffer B, int size)
        => Dispatch2BufferAsync("AdditionalUnary", WebGpuKernels.AdditionalUnarySource, "trunc_op", A, B, MakeUniform1(size), size).GetAwaiter().GetResult();

    #endregion

    #region Sparse Operations

    public void CsrSpMM(IGpuBuffer csrValues, IGpuBuffer csrColIndices, IGpuBuffer csrRowPointers,
        IGpuBuffer denseB, IGpuBuffer output, int M, int K, int N, int nnz)
    {
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(M),
            BitConverter.Int32BitsToSingle(K),
            BitConverter.Int32BitsToSingle(N),
            BitConverter.Int32BitsToSingle(nnz)
        };
        int total = M * N;
        Dispatch5BufferAsync("CsrSpMM", WebGpuKernels.CsrSpMMSource, "csr_spmm",
            csrValues, csrColIndices, csrRowPointers, denseB, output, uniforms, total).GetAwaiter().GetResult();
    }

    public void ScatterAddEdges(IGpuBuffer input, IGpuBuffer sourceIndices, IGpuBuffer targetIndices,
        IGpuBuffer? edgeValues, IGpuBuffer output, int numNodes, int numEdges, int features)
    {
        // Copy input to output first (base values)
        Copy(input, output, numNodes * features);
        // Create dummy edge values buffer if null
        IGpuBuffer evBuf;
        WebGpuBuffer? ownedDummy = null;
        if (edgeValues is not null)
        {
            evBuf = edgeValues;
        }
        else
        {
            ownedDummy = (WebGpuBuffer)AllocateBuffer(1);
            evBuf = ownedDummy;
        }
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(numNodes),
            BitConverter.Int32BitsToSingle(numEdges),
            BitConverter.Int32BitsToSingle(features),
            BitConverter.Int32BitsToSingle(edgeValues is not null ? 1 : 0)
        };
        int total = numNodes * features;
        Dispatch5BufferAsync("ScatterEdges", WebGpuKernels.ScatterEdgesSource, "scatter_add_edges",
            input, sourceIndices, targetIndices, evBuf, output, uniforms, total).GetAwaiter().GetResult();
        ownedDummy?.Dispose();
    }

    public void CsrSegmentedMax(IGpuBuffer csrColIndices, IGpuBuffer csrRowPointers,
        IGpuBuffer input, IGpuBuffer output, int M, int K, int N)
    {
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(M),
            BitConverter.Int32BitsToSingle(K),
            BitConverter.Int32BitsToSingle(N),
            0
        };
        int total = M * N;
        Dispatch4BufferAsync("CsrSegmented", WebGpuKernels.CsrSegmentedSource, "csr_segmented_max",
            csrColIndices, csrRowPointers, input, output, uniforms, total).GetAwaiter().GetResult();
    }

    public void CsrSegmentedMin(IGpuBuffer csrColIndices, IGpuBuffer csrRowPointers,
        IGpuBuffer input, IGpuBuffer output, int M, int K, int N)
    {
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(M),
            BitConverter.Int32BitsToSingle(K),
            BitConverter.Int32BitsToSingle(N),
            0
        };
        int total = M * N;
        Dispatch4BufferAsync("CsrSegmented", WebGpuKernels.CsrSegmentedSource, "csr_segmented_min",
            csrColIndices, csrRowPointers, input, output, uniforms, total).GetAwaiter().GetResult();
    }

    public void CsrSegmentedStdDev(IGpuBuffer csrColIndices, IGpuBuffer csrRowPointers,
        IGpuBuffer input, IGpuBuffer output, int M, int K, int N, float epsilon = 1e-8f)
    {
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(M),
            BitConverter.Int32BitsToSingle(K),
            BitConverter.Int32BitsToSingle(N),
            epsilon
        };
        int total = M * N;
        Dispatch4BufferAsync("CsrSegmented", WebGpuKernels.CsrSegmentedSource, "csr_segmented_stddev",
            csrColIndices, csrRowPointers, input, output, uniforms, total).GetAwaiter().GetResult();
    }

    #endregion

    #region Reduction Operations

    public float Sum(IGpuBuffer A, int size) => SumAsync(A, size).ConfigureAwait(false).GetAwaiter().GetResult();
    public float Max(IGpuBuffer A, int size) => MaxAsync(A, size).ConfigureAwait(false).GetAwaiter().GetResult();
    public float Min(IGpuBuffer A, int size) => MinAsync(A, size).ConfigureAwait(false).GetAwaiter().GetResult();

    public void SumAxis(IGpuBuffer A, IGpuBuffer B, int outerSize, int reduceSize)
    {
        if (outerSize <= 0 || reduceSize <= 0)
            throw new ArgumentException("outerSize and reduceSize must be positive.");
        // A 1-D dispatch past the per-dimension limit folds onto a 2-D grid (WebGpuDispatchFold), so the bound on a
        // workgroup-per-row dispatch is its thread count (groups x 256) as an int.
        const int maxGroups = int.MaxValue / 256;

        // #1157 (the CUDA #1150 split): few long rows -- a full reduction is one -- are split into chunks whose
        // partials are reduced again with this same method. WebGPU does not report its compute-unit count, so the
        // chunk count follows the data (one per SumAxisSplitChunkMin elements, 2 .. 256). Fixed partition and order.
        if (reduceSize >= SumAxisSplitMinReduce && outerSize <= SumAxisSplitMaxRows)
        {
            int chunks = (int)Math.Max(2, Math.Min(256L, ((long)reduceSize + SumAxisSplitChunkMin - 1) / SumAxisSplitChunkMin));
            int chunkLen = (int)(((long)reduceSize + chunks - 1) / chunks);
            chunks = (int)(((long)reduceSize + chunkLen - 1) / chunkLen);
            if ((long)chunks * outerSize <= maxGroups)
            {
                using var partial = AllocateBuffer(outerSize * chunks);
                Dispatch2BufferAsync("SumAxisRows", WebGpuKernels.SumAxisRowsSource, "sum_axis_rows_split",
                    A, partial, SumAxisUniform(outerSize, reduceSize, chunks, chunkLen), chunks * outerSize * 256)
                    .GetAwaiter().GetResult();
                SumAxis(partial, B, outerSize, chunks);
                return;
            }
        }

        // Rows of at least SumAxisRowsMinReduce elements: a workgroup per row (coalesced reads, parallel tree).
        if (reduceSize >= SumAxisRowsMinReduce && outerSize <= maxGroups)
        {
            Dispatch2BufferAsync("SumAxisRows", WebGpuKernels.SumAxisRowsSource, "sum_axis_rows",
                A, B, SumAxisUniform(outerSize, reduceSize, 1, reduceSize), outerSize * 256).GetAwaiter().GetResult();
            return;
        }

        Dispatch2BufferAsync("Statistics", WebGpuKernels.StatisticsSource, "sum_axis",
            A, B, MakeUniformInts2(outerSize, reduceSize), outerSize).GetAwaiter().GetResult();
    }

    // SumAxis thresholds, as on the other backends (#1150 / #1157).
    internal const int SumAxisRowsMinReduce = 32;
    internal const int SumAxisSplitMinReduce = 64 * 1024;
    internal const int SumAxisSplitChunkMin = 8 * 1024;
    internal const int SumAxisSplitMaxRows = 8;

    private static float[] SumAxisUniform(int outer, int reduce, int chunks, int chunkLen) => new[]
    {
        BitConverter.Int32BitsToSingle(outer), BitConverter.Int32BitsToSingle(reduce),
        BitConverter.Int32BitsToSingle(chunks), BitConverter.Int32BitsToSingle(chunkLen),
    };

    #endregion

    #region Synchronization

    public void Synchronize() { /* WebGPU operations are submitted synchronously via GetAwaiter().GetResult() */ }

    #endregion

    #region Transpose and Reshape Operations

    public void Transpose(IGpuBuffer A, IGpuBuffer B, int rows, int cols)
    {
        TransposeAsync(A, B, rows, cols).GetAwaiter().GetResult();
    }

    public void BatchedTranspose(IGpuBuffer A, IGpuBuffer B, int batch, int rows, int cols)
    {
        // BatchedTransposeSource: binding(0)=input, binding(1)=output, binding(2)=uniform
        // Uniform: batch_size, rows, cols, pad
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(batch),
            BitConverter.Int32BitsToSingle(rows),
            BitConverter.Int32BitsToSingle(cols),
            0
        };
        int totalElements = batch * rows * cols;
        Dispatch2BufferAsync("BatchedTranspose", WebGpuKernels.BatchedTransposeSource, "batched_transpose",
            A, B, uniforms, totalElements).GetAwaiter().GetResult();
    }

    public void Permute(IGpuBuffer input, IGpuBuffer output, int[] shape, int[] permutation)
    {
        if (shape is null) throw new ArgumentNullException(nameof(shape));
        if (permutation is null) throw new ArgumentNullException(nameof(permutation));
        int ndim = shape.Length;
        if (permutation.Length != ndim)
            throw new ArgumentException("Permutation rank must match the input rank.", nameof(permutation));
        if (ndim > 8)
        {
            throw new ArgumentException(
                $"Permute supports up to 8 dimensions, but got {ndim}.",
                nameof(shape));
        }

        var seen = new bool[ndim];
        int total = 1;
        for (int i = 0; i < ndim; i++)
        {
            if (shape[i] < 0)
                throw new ArgumentOutOfRangeException(nameof(shape), "Shape dimensions cannot be negative.");
            if ((uint)permutation[i] >= (uint)ndim || seen[permutation[i]])
                throw new ArgumentException("Permutation must contain each input axis exactly once.", nameof(permutation));
            seen[permutation[i]] = true;
            total = checked(total * shape[i]);
        }

        if (total == 0) return;
        if (input.Size < total || output.Size < total)
            throw new ArgumentException("Input and output buffers must contain the complete permuted tensor.");

        // Compute output shape and strides
        var newShape = new int[ndim];
        for (int i = 0; i < ndim; i++) newShape[i] = shape[permutation[i]];
        var outStrides = new int[8];
        var inStrides = new int[8];
        var perm = new int[8];
        // Initialize with identity (for unused dims)
        for (int i = 0; i < 8; i++) { outStrides[i] = 1; inStrides[i] = 1; perm[i] = i; }
        // Compute strides
        if (ndim > 0)
        {
            var srcStr = new int[ndim]; var dstStr = new int[ndim];
            srcStr[ndim - 1] = 1; dstStr[ndim - 1] = 1;
            for (int i = ndim - 2; i >= 0; i--)
            {
                srcStr[i] = srcStr[i + 1] * shape[i + 1];
                dstStr[i] = dstStr[i + 1] * newShape[i + 1];
            }
            for (int i = 0; i < ndim; i++)
            {
                outStrides[i] = dstStr[i];
                inStrides[i] = srcStr[i];
                perm[i] = permutation[i];
            }
        }
        // Pack as individual scalar fields. WGSL uniform arrays have a 16-byte element stride.
        var uniforms = new float[28];
        uniforms[0] = BitConverter.Int32BitsToSingle(total);
        uniforms[1] = BitConverter.Int32BitsToSingle(ndim);
        uniforms[2] = 0; uniforms[3] = 0;
        for (int i = 0; i < 8; i++)
        {
            uniforms[4 + i] = BitConverter.Int32BitsToSingle(outStrides[i]);
            uniforms[12 + i] = BitConverter.Int32BitsToSingle(inStrides[i]);
            uniforms[20 + i] = BitConverter.Int32BitsToSingle(perm[i]);
        }
        Dispatch2BufferAsync("Permute", WebGpuKernels.PermuteSource, "permute_op",
            input, output, uniforms, total).GetAwaiter().GetResult();
    }

    public void Copy2DStrided(IGpuBuffer source, IGpuBuffer destination, int numRows, int srcCols, int destTotalCols, int destColOffset)
    {
        // Copy2DStridedSource copy_2d_strided_offset: handles all cases including non-zero offset
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(numRows),
            BitConverter.Int32BitsToSingle(srcCols),
            BitConverter.Int32BitsToSingle(destTotalCols),
            BitConverter.Int32BitsToSingle(destColOffset)
        };
        int totalElements = numRows * srcCols;
        Dispatch2BufferAsync("Copy2DStrided", WebGpuKernels.Copy2DStridedSource, "copy_2d_strided_offset",
            source, destination, uniforms, totalElements).GetAwaiter().GetResult();
    }

    public void NearestNeighborUpsample(IGpuBuffer input, IGpuBuffer output, int batchChannels, int height, int width, int scaleFactor)
    {
        // UpsampleSource nearest_upsample2d: binding(0)=input, binding(1)=output, binding(2)=uniform
        // Uniform: batch_channels, in_height, in_width, scale_h, scale_w, pad, pad, pad
        int outH = height * scaleFactor;
        int outW = width * scaleFactor;
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(batchChannels),
            BitConverter.Int32BitsToSingle(height),
            BitConverter.Int32BitsToSingle(width),
            BitConverter.Int32BitsToSingle(scaleFactor),
            BitConverter.Int32BitsToSingle(scaleFactor),
            0, 0, 0
        };
        int totalElements = batchChannels * outH * outW;
        Dispatch2BufferAsync("Upsample", WebGpuKernels.UpsampleSource, "nearest_upsample2d",
            input, output, uniforms, totalElements).GetAwaiter().GetResult();
    }

    public void NearestNeighborUpsampleBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput, int batchChannels, int height, int width, int scaleFactor)
    {
        // UpsampleSource nearest_upsample2d_backward: binding(0)=gradOutput(input), binding(1)=gradInput(output)
        // Accumulates from upsampled space back to original space
        Fill(gradInput, 0f, batchChannels * height * width);
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(batchChannels),
            BitConverter.Int32BitsToSingle(height),
            BitConverter.Int32BitsToSingle(width),
            BitConverter.Int32BitsToSingle(scaleFactor),
            BitConverter.Int32BitsToSingle(scaleFactor),
            0, 0, 0
        };
        int totalElements = batchChannels * height * width;
        Dispatch2BufferAsync("Upsample", WebGpuKernels.UpsampleSource, "nearest_upsample2d_backward",
            gradOutput, gradInput, uniforms, totalElements).GetAwaiter().GetResult();
    }

    public void Fill(IGpuBuffer buffer, float value, int size)
    {
        Dispatch1BufferAsync("Fill", WebGpuKernels.FillSource, "fill_value",
            buffer, MakeUniform2(size, value), size).GetAwaiter().GetResult();
    }

    #endregion

    #region Random Number Generation

    public void GenerateRandomUniform(IGpuBuffer output, int size, float min, float max, ulong seed)
    {
        // PhiloxRngSource gpu_random: mode=0 (uniform)
        uint seedLo = (uint)(seed & 0xFFFFFFFF);
        uint seedHi = (uint)((seed >> 32) & 0xFFFFFFFF);
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle((int)size),
            BitConverter.Int32BitsToSingle((int)seedLo),
            BitConverter.Int32BitsToSingle((int)seedHi),
            BitConverter.Int32BitsToSingle(0), // mode=0 uniform
            min, max, 0, 0
        };
        Dispatch1BufferAsync("PhiloxRng", WebGpuKernels.PhiloxRngSource, "gpu_random",
            output, uniforms, size).GetAwaiter().GetResult();
    }

    public void GenerateStatelessDropoutMask(
        IGpuBuffer output, int size, uint threshold, float scale, uint seed)
    {
        if (size <= 0) return;
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle(size),
            BitConverter.Int32BitsToSingle(unchecked((int)threshold)),
            scale,
            BitConverter.Int32BitsToSingle(unchecked((int)seed))
        };
        Dispatch1BufferAsync("StatelessDropoutMask", WebGpuKernels.StatelessDropoutMaskSource,
            "stateless_dropout_mask", output, uniforms, size).GetAwaiter().GetResult();
    }

    public void GenerateRandomNormal(IGpuBuffer output, int size, float mean, float stdDev, ulong seed)
    {
        // PhiloxRngSource gpu_random: mode=1 (normal via Box-Muller)
        uint seedLo = (uint)(seed & 0xFFFFFFFF);
        uint seedHi = (uint)((seed >> 32) & 0xFFFFFFFF);
        var uniforms = new float[]
        {
            BitConverter.Int32BitsToSingle((int)size),
            BitConverter.Int32BitsToSingle((int)seedLo),
            BitConverter.Int32BitsToSingle((int)seedHi),
            BitConverter.Int32BitsToSingle(1), // mode=1 normal
            0, 0, mean, stdDev
        };
        Dispatch1BufferAsync("PhiloxRng", WebGpuKernels.PhiloxRngSource, "gpu_random",
            output, uniforms, size).GetAwaiter().GetResult();
    }

    public void GenerateSecureRandomUniform(IGpuBuffer output, int size, float min, float max)
    {
        if (size <= 0) return;
        GenerateRandomUniform(output, size, min, max, GpuRandomSeed.Create());
    }

    #endregion
}
#endif
