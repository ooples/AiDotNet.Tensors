// Copyright (c) CrowdTrainer LLC. All rights reserved.
// IDirectGpuBackend implementation for VulkanBackend using GPU-accelerated and CPU-fallback operations.

using AiDotNet.Tensors.Helpers;
using System;
using System.Runtime.CompilerServices;

namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

public sealed unsafe partial class VulkanBackend
{
    #region Internal Helpers

    private enum ResidentUnaryOp : uint
    {
        Power,
        Abs,
        Exp,
        Exp2,
        Exp10,
        ExpM1,
        Log,
        Log2,
        Log1P,
        Sqrt,
        Sign,
        Gelu,
        Sin,
        Cos,
        Tan,
        Asin,
        Acos,
        Atan,
        Sinh,
        Cosh,
        Asinh,
        Acosh,
        Atanh,
        Reciprocal,
        Cbrt,
        Log10,
        Negate,
        Floor,
        Ceiling,
        Round,
        Truncate,
        LeakyRelu,
        Elu,
        Swish,
        Mish,
        Softplus,
        HardSwish,
        Selu,
        HardSigmoid,
        Clamp,
        NotEqualScalar,
        PowerToDb,
        DbToPower,
        Tanh
    }

    private enum ResidentBinaryOp : uint
    {
        Min,
        Max,
        LeakyReluBackward,
        ReluBackward,
        SigmoidBackward,
        TanhBackward,
        SoftplusBackward,
        HardSwishBackward,
        SeluBackward,
        HardSigmoidBackward,
        HardTanhBackward,
        Greater,
        Less,
        Equal,
        Lerp,
        AddScaled,
        ComplexMagnitude,
        ComplexPhase,
        Multiply,
        SwishBackward,
        GeluBackward,
        MishBackward
    }

    private void ResidentUnary(ResidentUnaryOp op, IGpuBuffer input, IGpuBuffer output, int size,
        float p0 = 0f, float p1 = 0f, float p2 = 0f)
    {
        var pushConstants = new uint[]
        {
            (uint)size, (uint)op, FloatBits(p0), FloatBits(p1), FloatBits(p2)
        };
        // Sign-bit and selection ops must be exact for every float (ExactFloatKernels): they run on the uint-bound shader.
        bool exact = op is ResidentUnaryOp.Abs or ResidentUnaryOp.Sign or ResidentUnaryOp.Negate or ResidentUnaryOp.Clamp;
        GlslUnaryOp(exact ? VulkanGlslKernels.ExactUnaryElementwise : VulkanGlslKernels.UnaryElementwise,
            input, output, size, pushConstants, 5 * sizeof(uint));
    }

    private void ResidentBinary(ResidentBinaryOp op, IGpuBuffer left, IGpuBuffer right, IGpuBuffer output,
        int size, float p0 = 0f, float p1 = 0f, float p2 = 0f)
    {
        var pushConstants = new uint[]
        {
            (uint)size, (uint)op, FloatBits(p0), FloatBits(p1), FloatBits(p2)
        };
        // Comparisons and min/max must be exact for every float (ExactFloatKernels): they run on the uint-bound shader.
        bool exact = op is ResidentBinaryOp.Min or ResidentBinaryOp.Max or ResidentBinaryOp.Greater or ResidentBinaryOp.Less;
        GlslBinaryOp(exact ? VulkanGlslKernels.ExactBinaryElementwise : VulkanGlslKernels.BinaryElementwise,
            left, right, output, size, pushConstants, 5 * sizeof(uint));
    }

    // Bit conversion helpers compatible with net471 and later
    private static int SingleToInt32BitsCompat(float value)
    {
        return Unsafe.As<float, int>(ref value);
    }

    private static float Int32BitsToSingleCompat(int value)
    {
        return Unsafe.As<int, float>(ref value);
    }

    private static float AsinhCompat(float x)
    {
        return (float)Math.Log(x + Math.Sqrt(x * (double)x + 1.0));
    }

    private static float AcoshCompat(float x)
    {
        return (float)Math.Log(x + Math.Sqrt(x * (double)x - 1.0));
    }

    private static float AtanhCompat(float x)
    {
        return 0.5f * (float)Math.Log((1.0 + x) / (1.0 - x));
    }

    private static float CbrtCompat(float x)
    {
        return (float)Math.Pow(Math.Abs(x), 1.0 / 3.0) * Math.Sign(x);
    }

    private static float Log2Compat(float x)
    {
        return (float)(Math.Log(x) / Math.Log(2.0));
    }

    private static double AcoshDoubleCompat(double x)
    {
        return Math.Log(x + Math.Sqrt(x * x - 1.0));
    }

    private static void ArrayFillCompat(float[] array, float value)
    {
        for (int i = 0; i < array.Length; i++) array[i] = value;
    }

    private static VulkanGpuBuffer AsVulkan(IGpuBuffer buffer)
    {
        if (buffer is not VulkanGpuBuffer vb)
            throw new ArgumentException("Buffer is not a VulkanGpuBuffer.", nameof(buffer));
        return vb;
    }

    private void EnsureInitialized()
    {
        if (!_initialized || _disposed)
            throw new GpuCapabilityUnavailableException("Vulkan backend not initialized.");
    }

    private void UploadToBuffer([ReadOnlyOperand] float[] data, IGpuBuffer buffer)
    {
        var vb = AsVulkan(buffer);
        if (_transfer is null)
            throw new GpuCapabilityUnavailableException("Vulkan buffer transfer not initialized.");
        // Pad data to buffer.Size to avoid writing stale staging contents for partial uploads
        if (data.Length < vb.Size)
        {
            var padded = new float[vb.Size];
            Array.Copy(data, 0, padded, 0, data.Length);
            vb.Staging.WriteData(padded);
        }
        else
        {
            vb.Staging.WriteData(data);
        }
        _transfer.CopyToDevice(vb.Staging, vb.Storage);
    }

    private void GpuBinaryOp(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size, VulkanKernelType kernelType)
    {
        EnsureInitialized();
        if (size < 0)
            throw new ArgumentOutOfRangeException(nameof(size), "Size must be non-negative.");
        if (size == 0) return;
        if (size > A.Size)
            throw new ArgumentOutOfRangeException(nameof(size), $"Size ({size}) exceeds first input buffer length ({A.Size}).");
        if (size > B.Size)
            throw new ArgumentOutOfRangeException(nameof(size), $"Size ({size}) exceeds second input buffer length ({B.Size}).");
        if (size > C.Size)
            throw new ArgumentOutOfRangeException(nameof(size), $"Size ({size}) exceeds output buffer length ({C.Size}).");

        var vbA = AsVulkan(A);
        var vbB = AsVulkan(B);
        var vbC = AsVulkan(C);

        var pipeline = GetOrCreatePipeline(kernelType, 3, sizeof(uint));
        if (pipeline is null)
            throw new InvalidOperationException($"Failed to create pipeline for {kernelType}.");

        var threadRes = _device.AcquireThreadResources();
        lock (_computeLock)
        {
            pipeline.UpdateDescriptorSet(vbA.Storage, vbB.Storage, vbC.Storage);
            RecordAndExecuteComputeUnlocked(pipeline, size, threadRes);
        }
    }

    private void GpuUnaryOp(IGpuBuffer A, IGpuBuffer B, int size, VulkanKernelType kernelType)
    {
        EnsureInitialized();
        if (size < 0)
            throw new ArgumentOutOfRangeException(nameof(size), "Size must be non-negative.");
        if (size == 0) return;
        if (size > A.Size)
            throw new ArgumentOutOfRangeException(nameof(size), $"Size ({size}) exceeds input buffer length ({A.Size}).");
        if (size > B.Size)
            throw new ArgumentOutOfRangeException(nameof(size), $"Size ({size}) exceeds output buffer length ({B.Size}).");

        var vbA = AsVulkan(A);
        var vbB = AsVulkan(B);

        var pipeline = GetOrCreatePipeline(kernelType, 2, sizeof(uint));
        if (pipeline is null)
            throw new InvalidOperationException($"Failed to create pipeline for {kernelType}.");

        var threadRes = _device.AcquireThreadResources();
        lock (_computeLock)
        {
            pipeline.UpdateDescriptorSet(vbA.Storage, vbB.Storage);
            RecordAndExecuteComputeUnlocked(pipeline, size, threadRes);
        }
    }

    private float ResidentScalarReduce(IGpuBuffer input, int size, uint operation)
    {
        EnsureInitialized();
        if (size <= 0) throw new ArgumentOutOfRangeException(nameof(size), "Size must be positive.");
        if (size > input.Size)
            throw new ArgumentOutOfRangeException(nameof(size), $"Size ({size}) exceeds buffer length ({input.Size}).");
        using var result = AllocateBuffer(1);
        // ScalarReduce is ONE invocation over the whole buffer. A long sum goes through the split row sum instead.
        if (operation == 0 && SplitsRowSum(1, size))
            SumAxis(input, result, 1, size);
        else
            GlslUnaryOp(VulkanGlslKernels.ScalarReduce, input, result, 1,
                new uint[] { (uint)size, operation }, 2 * sizeof(uint));
        return DownloadBuffer(result)[0];
    }

    #endregion

    #region Memory Management

    public IGpuBuffer AllocateBuffer([ReadOnlyOperand] float[] data)
    {
        if (data is not null && ModelGpuMemory.For(this) is { } modelMemory)
        {
            using var admission = modelMemory.Begin(BufferAllocationDiagnostics.Primitive32Bytes(data));
            return admission.Complete(AllocateBuffer(data));
        }
        if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest && data is not null)
        {
            using var request = BufferAllocationDiagnostics.Begin("Vulkan", (long)data.Length * sizeof(float));
            return request.Complete(AllocateBuffer(data));
        }
        EnsureInitialized();
        if (data is null)
            throw new ArgumentNullException(nameof(data));
        if (_transfer is null)
            throw new GpuCapabilityUnavailableException("Vulkan buffer transfer not initialized.");
        // Issue #285: per-allocation cap check before VkBuffer creation.
        GpuBufferSizeGuard.EnsureFits("Vulkan", (long)data.Length * sizeof(float), MaxBufferAllocBytes, DeviceName);
        InferenceWorkspaceDemandScope.BeforeAllocation(this, data.Length);

        GpuLaunchProbe.OnUpload(data, sizeof(float), GpuBackendType.Vulkan);
        if (_batchMode && Environment.CurrentManagedThreadId == _batchOwnerThreadId && data.Length > 0)
            return AllocateAndRecordBatchUpload(data);
        return VulkanGpuBuffer.Create(data, _transfer, this);
    }

    // AllocateBuffer(float[]) over a span: the values go straight into the new buffer's staging memory, so a caller
    // holding them in a span (UploadBufferAsync(ReadOnlySpan<float>)) needs no array copy of them.
    private IGpuBuffer AllocateBufferFromSpan(ReadOnlySpan<float> data)
    {
        EnsureInitialized();
        if (data.Length == 0) throw new ArgumentException("Data must not be empty.", nameof(data));
        if (_transfer is null)
            throw new GpuCapabilityUnavailableException("Vulkan buffer transfer not initialized.");
        GpuBufferSizeGuard.EnsureFits("Vulkan", (long)data.Length * sizeof(float), MaxBufferAllocBytes, DeviceName);
        InferenceWorkspaceDemandScope.BeforeAllocation(this, data.Length);

        GpuLaunchProbe.OnUpload((long)data.Length * sizeof(float), GpuBackendType.Vulkan);
        if (_batchMode && Environment.CurrentManagedThreadId == _batchOwnerThreadId)
            return AllocateAndRecordBatchUpload(data);
        return VulkanGpuBuffer.Create(data, _transfer, this);
    }

    /// <summary>
    /// <see cref="InOrderAsyncGpu.UploadBufferAsync"/> for a span: the values are staged in a new buffer written from
    /// the span and copied into <paramref name="buffer"/> in queue order, with no array copy of them.
    /// </summary>
    private void UploadSpanInOrder(ReadOnlySpan<float> data, IGpuBuffer buffer, AiDotNet.Tensors.Engines.Gpu.IGpuStream stream)
    {
        if (buffer is null) throw new ArgumentNullException(nameof(buffer));
        if (stream is null) throw new ArgumentNullException(nameof(stream));
        if (data.Length > buffer.Size)
            throw new ArgumentException($"Host data ({data.Length}) exceeds buffer capacity ({buffer.Size}).", nameof(data));
        if (data.Length == 0) return;
        using var staged = AllocateBufferFromSpan(data);
        Copy(staged, buffer, data.Length);
    }

    private VulkanGpuBuffer AllocateAndRecordBatchUpload(ReadOnlySpan<float> data)
    {
        var buffer = VulkanGpuBuffer.Create(data.Length, this);
        try
        {
            if (buffer.Staging.Handle == IntPtr.Zero)
                throw new InvalidOperationException("Staging buffer handle is invalid after allocation.");
            buffer.Staging.WriteData(data);
            lock (_computeLock)
            {
                if (_batchMode && Environment.CurrentManagedThreadId == _batchOwnerThreadId)
                {
                    var batchCmd = _batchThreadRes.CommandBuffer;
                    ulong copySize = Math.Min((ulong)data.Length * sizeof(float),
                        Math.Min(buffer.Staging.SizeInBytes, buffer.Storage.SizeInBytes));
                    var copyRegion = new VkBufferCopy
                    {
                        srcOffset = buffer.Staging.Offset,
                        dstOffset = buffer.Storage.Offset,
                        size = copySize
                    };
                    VulkanNativeBindings.vkCmdCopyBuffer(
                        batchCmd, buffer.Staging.Handle, buffer.Storage.Handle, 1, &copyRegion);

                    var barrier = new VkBufferMemoryBarrier
                    {
                        sType = VulkanNativeBindings.VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                        pNext = null,
                        srcAccessMask = VkAccessFlags.VK_ACCESS_TRANSFER_WRITE_BIT,
                        dstAccessMask = VkAccessFlags.VK_ACCESS_SHADER_READ_BIT | VkAccessFlags.VK_ACCESS_SHADER_WRITE_BIT,
                        srcQueueFamilyIndex = VulkanNativeBindings.VK_QUEUE_FAMILY_IGNORED,
                        dstQueueFamilyIndex = VulkanNativeBindings.VK_QUEUE_FAMILY_IGNORED,
                        buffer = buffer.Storage.Handle,
                        offset = 0,
                        size = VulkanNativeBindings.VK_WHOLE_SIZE
                    };
                    VulkanNativeBindings.vkCmdPipelineBarrier(
                        batchCmd,
                        VkPipelineStageFlags.VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VkPipelineStageFlags.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0, 0, IntPtr.Zero, 1, &barrier, 0, IntPtr.Zero);
                    HoldBatchUploadBuffer(buffer);
                    return buffer;
                }
            }
            _transfer!.CopyToDevice(buffer.Staging, buffer.Storage);
            return buffer;
        }
        catch
        {
            buffer.Dispose();
            throw;
        }
    }

    /// <inheritdoc/>
    // Every buffer is a 4-byte-word allocation. Doubles are held two words each (the layout the double kernels read,
    // low word first) on a device that computes in double. The 8- and 16-bit types and Int64 are held as bytes in
    // whole words and computed by the packed kernels (GpuPackedKernelSource).
    public bool SupportsElementType(GpuElementType type)
        => type is GpuElementType.Float32 or GpuElementType.Int32
           || (type == GpuElementType.Float64 && SupportsFloat64Storage)
           // Held as bytes in whole words; computed by the packed kernels, which need the run-time GLSL compiler.
           || (GpuPackedKernelSource.Computes(type) && IsGlslCompilerAvailable);

    /// <summary>Whether this device holds and computes doubles: shaderFloat64 and the runtime GLSL compiler.</summary>
    internal bool SupportsFloat64Storage => IsGlslCompilerAvailable && _device.SupportsShaderFloat64;

    /// <inheritdoc/>
    public IGpuBuffer AllocateBuffer(int size, GpuElementType type) => GpuTypedAllocation.Allocate(this, size, type);

    public IGpuBuffer AllocateBuffer(int size)
    {
        if (ModelGpuMemory.For(this) is { } modelMemory)
            return modelMemory.Allocate((long)size * sizeof(float), (this, size),
                static state => state.Item1.AllocateBuffer(state.Item2));
        if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest)
            return BufferAllocationDiagnostics.Observe("Vulkan", (long)size * sizeof(float), (this, size),
                static state => state.Item1.AllocateBuffer(state.Item2));
        EnsureInitialized();
        if (size <= 0)
            throw new ArgumentOutOfRangeException(nameof(size), "Buffer size must be positive.");
        GpuBufferSizeGuard.EnsureFits("Vulkan", (long)size * sizeof(float), MaxBufferAllocBytes, DeviceName);
        InferenceWorkspaceDemandScope.BeforeAllocation(this, size);

        return VulkanGpuBuffer.Create(size, this);
    }

    public float[] DownloadBuffer(IGpuBuffer buffer)
    {
        EnsureInitialized();
        GpuFloatLayout.Require(buffer, nameof(DownloadBuffer));
        var vb = AsVulkan(buffer);
        if (_transfer is null)
            throw new GpuCapabilityUnavailableException("Vulkan buffer transfer not initialized.");
        ThrowIfPendingBatchUpload(vb, "readback");
        GpuLaunchProbe.OnReadback((long)buffer.Size * sizeof(float), GpuBackendType.Vulkan);
        _transfer.CopyFromDevice(vb.Storage, vb.Staging);
        var result = new float[vb.Size];
        vb.Staging.ReadData(result);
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
        var vb = AsVulkan(buffer);
        if (_transfer is null)
            throw new GpuCapabilityUnavailableException("Vulkan buffer transfer not initialized.");
        ThrowIfPendingBatchUpload(vb, "readback");
        GpuLaunchProbe.OnReadback((long)buffer.Size * sizeof(float), GpuBackendType.Vulkan);
        _transfer.CopyFromDevice(vb.Storage, vb.Staging);
        vb.Staging.ReadData(destination);
    }

    public byte[] DownloadByteBuffer(IGpuBuffer buffer, int byteCount)
    {
        EnsureInitialized();
        if (byteCount < 0)
            throw new ArgumentOutOfRangeException(nameof(byteCount), "Byte count must be non-negative.");
        var vb = AsVulkan(buffer);
        if (byteCount > vb.SizeInBytes)
            throw new ArgumentException($"Requested byte count ({byteCount}) exceeds buffer capacity ({vb.SizeInBytes}).", nameof(byteCount));
        if (_transfer is null)
            throw new GpuCapabilityUnavailableException("Vulkan buffer transfer not initialized.");
        ThrowIfPendingBatchUpload(vb, "readback");
        GpuLaunchProbe.OnReadback(byteCount, GpuBackendType.Vulkan);

        var result = new byte[byteCount];
        if (byteCount == 0)
            return result;

        _transfer.CopyFromDevice(vb.Storage, vb.Staging);
        vb.Staging.ReadRawBytes(result);
        return result;
    }

    public void UploadByteBuffer(IGpuBuffer buffer, byte[] data)
    {
        EnsureInitialized();
        if (data is null)
            throw new ArgumentNullException(nameof(data));
        var vb = AsVulkan(buffer);
        if (data.LongLength > vb.SizeInBytes)
            throw new ArgumentException($"Host data ({data.Length} bytes) exceeds buffer capacity ({vb.SizeInBytes} bytes).", nameof(data));
        if (_transfer is null)
            throw new GpuCapabilityUnavailableException("Vulkan buffer transfer not initialized.");
        if (data.Length == 0)
            return;
        GpuLaunchProbe.OnUpload(data, sizeof(byte), GpuBackendType.Vulkan);

        vb.Staging.WriteRawData<byte>(data);
        _transfer.CopyToDevice(vb.Staging, vb.Storage);
    }

    // Copies 32-bit words as raw bits (a NaN payload and a double's halves are preserved).
    private const string WordCopyKernel = @"#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer A { uint a[]; };
layout(set = 0, binding = 1) writeonly buffer B { uint b[]; };
layout(push_constant) uniform P { uint srcOffset; uint dstOffset; uint count; } p;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= p.count) return;
    b[p.dstOffset + i] = a[p.srcOffset + i];
}
";

    public void Copy(IGpuBuffer source, int srcOffset, IGpuBuffer destination, int destOffset, int size)
    {
        EnsureInitialized();
        if (size < 0)
            throw new ArgumentOutOfRangeException(nameof(size), "Size must be non-negative.");
        if (size == 0) return;
        if (srcOffset < 0)
            throw new ArgumentOutOfRangeException(nameof(srcOffset), "Source offset must be non-negative.");
        if (destOffset < 0)
            throw new ArgumentOutOfRangeException(nameof(destOffset), "Destination offset must be non-negative.");
        // In long: an int sum wraps for an offset near int.MaxValue and would let an out-of-range copy through.
        if ((long)srcOffset + size > source.Size)
            throw new ArgumentOutOfRangeException(nameof(size), $"Source offset ({srcOffset}) + size ({size}) exceeds source buffer length ({source.Size}).");
        if ((long)destOffset + size > destination.Size)
            throw new ArgumentOutOfRangeException(nameof(size), $"Destination offset ({destOffset}) + size ({size}) exceeds destination buffer length ({destination.Size}).");

        if (_transfer is null)
            throw new GpuCapabilityUnavailableException("Vulkan transfer manager not initialized.");
        if (source is not VulkanGpuBuffer src || destination is not VulkanGpuBuffer dst)
            throw new ArgumentException("Buffers must be VulkanGpuBuffer instances.");
        ThrowIfPendingBatchUpload(src, "copy");
        ThrowIfPendingBatchUpload(dst, "copy");

        // Offsets and size count elements of the buffers' type (a double is two words).
        ulong width = (ulong)GpuCopyLayout.ElementBytes(source, destination, nameof(Copy));
        // A range copied onto itself moves nothing.
        if (ReferenceEquals(src.Storage, dst.Storage) && srcOffset == destOffset) return;
        if (ReferenceEquals(src.Storage, dst.Storage)
            && GpuCopyLayout.Overlaps((long)srcOffset * (long)width, (long)destOffset * (long)width, (long)size * (long)width))
        {
            GpuCopyLayout.ThroughScratch(this, source, srcOffset, destination, destOffset, size);
            return;
        }

        // A whole-word copy runs as a compute dispatch on the deferred queue, ordered with the kernels around it by
        // the dispatch barriers. The transfer path submits and waits on a fence, which made every device copy (a taped
        // in-place op's snapshot, a deferred result's clone) a host synchronization.
        if (width % 4 == 0 && IsGlslCompilerAvailable)
        {
            ulong wordsPerElement = width / 4;
            ulong words = checked((ulong)size * wordsPerElement);
            ulong srcWord = checked((ulong)srcOffset * wordsPerElement);
            ulong dstWord = checked((ulong)destOffset * wordsPerElement);
            // One 256-wide workgroup per 256 words, within the device's X dispatch limit (65535 at minimum); a larger
            // copy takes the transfer path below.
            ulong workgroups = (words + 255) / 256;
            if (words <= int.MaxValue && srcWord <= uint.MaxValue && dstWord <= uint.MaxValue
                && workgroups <= CopyWorkgroupLimit)
            {
                GlslUnaryOp(WordCopyKernel, source, destination, (int)words,
                    new[] { (uint)srcWord, (uint)dstWord, (uint)words }, 3 * sizeof(uint));
                return;
            }
        }

        GpuLaunchProbe.OnLaunch();
        System.Threading.Interlocked.Increment(ref _transferCopies);
        // Inside an open batch the copy is recorded into the batch's command buffer. CopyDeviceToDevice resets and
        // submits the thread's command buffer, which is the batch's, so it would discard the work recorded so far.
        lock (_computeLock)
        {
            if (_batchMode && Environment.CurrentManagedThreadId == _batchOwnerThreadId)
            {
                _transfer.RecordDeviceToDevice(_batchThreadRes.CommandBuffer,
                    src.Storage, checked((ulong)srcOffset * width),
                    dst.Storage, checked((ulong)destOffset * width),
                    checked((ulong)size * width));
                return;
            }
        }
        _transfer.CopyDeviceToDevice(
            src.Storage, checked((ulong)srcOffset * width),
            dst.Storage, checked((ulong)destOffset * width),
            checked((ulong)size * width));
    }

    // The widest compute copy, in workgroups: the device's X dispatch limit, or a lower cap a test sets to reach the
    // transfer path on a device whose limit admits every copy it can allocate.
    private uint CopyWorkgroupLimit => s_copyWorkgroupCap.Value is { } cap
        ? Math.Min(cap, _device.Limits.maxComputeWorkGroupCountX)
        : _device.Limits.maxComputeWorkGroupCountX;

    private static readonly System.Threading.AsyncLocal<uint?> s_copyWorkgroupCap = new();
    private long _transferCopies;

    /// <summary>Device copies that took the transfer path (tests).</summary>
    internal long TransferCopies => System.Threading.Interlocked.Read(ref _transferCopies);

    /// <summary>Caps the compute copy's dispatch width in this execution context until disposed (tests).</summary>
    internal static IDisposable CapCopyWorkgroups(uint cap)
    {
        uint? previous = s_copyWorkgroupCap.Value;
        s_copyWorkgroupCap.Value = cap;
        return new CopyWorkgroupCapScope(previous);
    }

    private sealed class CopyWorkgroupCapScope : IDisposable
    {
        private readonly uint? _previous;
        private bool _disposed;
        internal CopyWorkgroupCapScope(uint? previous) => _previous = previous;
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            s_copyWorkgroupCap.Value = _previous;
        }
    }

    // Int buffers share the float allocation paths (same width); the tag is what tells a reader the bits are int32.
    public IGpuBuffer AllocateIntBuffer(int size) => GpuBufferTyping.Tag(AllocateIntBufferCore(size), GpuElementType.Int32);

    private IGpuBuffer AllocateIntBufferCore(int size)
    {
        if (ModelGpuMemory.For(this) is { } modelMemory)
            return modelMemory.Allocate((long)size * sizeof(float), (this, size),
                static state => state.Item1.AllocateIntBufferCore(state.Item2));
        if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest)
            return BufferAllocationDiagnostics.Observe("Vulkan", (long)size * sizeof(float), (this, size),
                static state => state.Item1.AllocateIntBufferCore(state.Item2));
        EnsureInitialized();
        if (size <= 0)
            throw new ArgumentOutOfRangeException(nameof(size), "Int buffer size must be positive.");
        GpuBufferSizeGuard.EnsureFits("Vulkan", (long)size * sizeof(int), MaxBufferAllocBytes, DeviceName);
        return VulkanGpuBuffer.Create(size, this);
    }

    // Int buffers share the float allocation paths (same width); the tag is what tells a reader the bits are int32.
    public IGpuBuffer AllocateIntBuffer(int[] data) => GpuBufferTyping.Tag(AllocateIntBufferCore(data), GpuElementType.Int32);

    private IGpuBuffer AllocateIntBufferCore(int[] data)
    {
        if (data is not null && ModelGpuMemory.For(this) is { } modelMemory)
            return modelMemory.Allocate((long)data.Length * sizeof(float), (this, data),
                static state => state.Item1.AllocateIntBufferCore(state.Item2));
        if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest && data is not null)
            return BufferAllocationDiagnostics.Observe("Vulkan", (long)data.Length * sizeof(float), (this, data),
                static state => state.Item1.AllocateIntBufferCore(state.Item2));
        EnsureInitialized();
        if (data is null)
            throw new ArgumentNullException(nameof(data));
        GpuBufferSizeGuard.EnsureFits("Vulkan", (long)data.Length * sizeof(int), MaxBufferAllocBytes, DeviceName);
        GpuLaunchProbe.OnUpload(data, sizeof(int), GpuBackendType.Vulkan);
        var floatData = new float[data.Length];
        if (data.Length > 0)
            Buffer.BlockCopy(data, 0, floatData, 0, checked(data.Length * sizeof(int)));
        if (_transfer is null)
            throw new GpuCapabilityUnavailableException("Vulkan buffer transfer not initialized.");
        if (_batchMode && Environment.CurrentManagedThreadId == _batchOwnerThreadId && floatData.Length > 0)
            return AllocateAndRecordBatchUpload(floatData);
        return VulkanGpuBuffer.Create(floatData, _transfer, this);
    }

    /// <summary>
    /// Allocates a GPU buffer for raw byte data.
    /// </summary>
    /// <param name="size">The number of bytes to allocate.</param>
    /// <returns>
    /// A GPU buffer whose <see cref="IGpuBuffer.Size"/> is the number of float elements
    /// needed to hold <paramref name="size"/> bytes (i.e., <c>ceil(size / 4)</c>), and whose
    /// <see cref="IGpuBuffer.SizeInBytes"/> is <c>Size * 4</c>.
    /// Callers must track the original byte count separately for correct data interpretation.
    /// </returns>
    /// <remarks>
    /// Vulkan storage buffers are float-typed, so byte data is packed into float elements.
    /// For example, <c>AllocateByteBuffer(10)</c> returns a buffer with <c>Size == 3</c>
    /// (3 floats = 12 bytes, enough for the requested 10 bytes).
    /// </remarks>
    // This backend serves byte buffers from its float allocations; the tag says the bytes are raw, not floats.
    public IGpuBuffer AllocateByteBuffer(int size) => GpuBufferTyping.TagRaw(AllocateByteBufferCore(size));

    private IGpuBuffer AllocateByteBufferCore(int size)
    {
        if (ModelGpuMemory.For(this) is { } modelMemory)
            return modelMemory.Allocate((long)size * sizeof(byte), (this, size),
                static state => state.Item1.AllocateByteBufferCore(state.Item2));
        if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest)
            return BufferAllocationDiagnostics.Observe("Vulkan", (long)size * sizeof(byte), (this, size),
                static state => state.Item1.AllocateByteBufferCore(state.Item2));
        EnsureInitialized();
        if (size <= 0)
            throw new ArgumentOutOfRangeException(nameof(size), "Byte buffer size must be positive.");
        // Vulkan storage buffers are float32-typed, so the actual allocation
        // is `floatCount * sizeof(float)` bytes. Round up in long-space
        // first to avoid overflow when `size` is near int.MaxValue, then
        // check the actual byte count against the cap.
        long floatCountLong = ((long)size + sizeof(float) - 1) / sizeof(float);
        long actualBytes = floatCountLong * sizeof(float);
        GpuBufferSizeGuard.EnsureFits("Vulkan", actualBytes, MaxBufferAllocBytes, DeviceName);
        return VulkanGpuBuffer.Create(checked((int)floatCountLong), this);
    }

    #endregion

    #region GEMM Operations

    public void Gemm(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
    {
        // Matmul autocast: under an open scope the operands are rounded to its 16-bit type first.
        using var autocast = _gemmAutocast.Round(this, ref A, (long)M * K, ref B, (long)K * N);
        EnsureInitialized();
        ValidateGemmBuffers(A, B, C, M, N, K, false);
        if (TryServingDecodeGemv(A, B, C, M, N, K, transB: false, alpha, beta))
            return;
        if (!TryGlslGemmFp32(A, B, C, M, N, K, alpha, beta))
            throw new InvalidOperationException("Vulkan GEMM pipeline creation failed.");
    }

    /// <summary>
    /// Runs C = A·B (row-major, M×K · K×N) on the GPU via the GLSL GEMM kernel.
    /// Returns false (so the caller can fall back to the managed loop) when the
    /// dimensions are non-positive or libshaderc isn't available to compile the
    /// shader. One invocation per output element; push constants carry {M, N, K}.
    /// </summary>
    private bool TryGlslGemmFp32(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K,
        float alpha, float beta)
    {
        if (M <= 0 || N <= 0 || K <= 0)
            return false;

        var pipeline = GetOrCreateGlslPipeline(VulkanGemmKernels.GemmFp32, 3, 5 * sizeof(uint));
        if (pipeline is null)
            return false;

        var vbA = AsVulkan(A);
        var vbB = AsVulkan(B);
        var vbC = AsVulkan(C);
        var pushConstants = new uint[] { (uint)M, (uint)N, (uint)K, FloatBits(alpha), FloatBits(beta) };
        var threadRes = _device.AcquireThreadResources();
        lock (_computeLock)
        {
            pipeline.UpdateDescriptorSet(vbA.Storage, vbB.Storage, vbC.Storage);
            RecordAndExecuteWithPushData(pipeline, M * N, pushConstants, 5 * sizeof(uint), threadRes);
        }

        return true;
    }

    /// <summary>Runs C = alpha * A * B-transpose + beta * C entirely on the Vulkan device.</summary>
    private bool TryGlslGemmTransposedFp32(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C,
        int M, int N, int K, float alpha, float beta)
    {
        var pipeline = GetOrCreateGlslPipeline(
            VulkanGemmKernels.GemmFp32Transposed, 3, 5 * sizeof(uint));
        if (pipeline is null)
            return false;

        var pushConstants = new uint[]
        {
            (uint)M,
            (uint)N,
            (uint)K,
            unchecked((uint)SingleToInt32BitsCompat(alpha)),
            unchecked((uint)SingleToInt32BitsCompat(beta))
        };
        var threadRes = _device.AcquireThreadResources();
        lock (_computeLock)
        {
            pipeline.UpdateDescriptorSet(AsVulkan(A).Storage, AsVulkan(B).Storage, AsVulkan(C).Storage);
            RecordAndExecuteWithPushData(pipeline, M * N, pushConstants, 5 * sizeof(uint), threadRes);
        }

        return true;
    }

    public IGpuBuffer MatMul(IGpuBuffer A, IGpuBuffer B, int M, int N, int K)
    {
        var result = AllocateBuffer(M * N);
        Gemm(A, B, result, M, N, K);
        return result;
    }

    /// <inheritdoc/>
    public void MatMulTransposed(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
    {
        // Matmul autocast: under an open scope the operands are rounded to its 16-bit type first.
        using var autocast = _gemmAutocast.Round(this, ref A, (long)M * K, ref B, (long)K * N);
        EnsureInitialized();
        // Shape validation up-front — without this, mismatched shapes
        // would IndexOutOfRange inside the inner loop instead of failing
        // with a clear ArgumentException. CUDA backend validates the same
        // contract via ValidateGemmArgs.
        if (M <= 0 || N <= 0 || K <= 0)
            throw new ArgumentOutOfRangeException(nameof(M), "Matrix dimensions M, N, K must all be positive.");
        if ((long)A.Size < (long)M * K)
            throw new ArgumentException($"A.Size {A.Size} < M*K = {(long)M * K}.", nameof(A));
        if ((long)B.Size < (long)N * K)
            throw new ArgumentException($"B.Size {B.Size} < N*K = {(long)N * K}.", nameof(B));
        if ((long)C.Size < (long)M * N)
            throw new ArgumentException($"C.Size {C.Size} < M*N = {(long)M * N}.", nameof(C));

        if (TryServingDecodeGemv(A, B, C, M, N, K, transB: true, alpha, beta))
            return;
        if (!TryGlslGemmTransposedFp32(A, B, C, M, N, K, alpha, beta))
            throw new InvalidOperationException("Vulkan transposed GEMM pipeline creation failed.");
    }

    public void BatchedGemm(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, int batchCount, float alpha = 1.0f, float beta = 0.0f)
    {
        // Matmul autocast: under an open scope the operands are rounded to its 16-bit type first.
        using var autocast = _gemmAutocast.Round(this, ref A, (long)batchCount * M * K, ref B, (long)batchCount * K * N);
        EnsureInitialized();
        if (batchCount <= 0) throw new ArgumentOutOfRangeException(nameof(batchCount));
        ValidateGemmBuffers(A, B, C, M, N, K, false, batchCount);
        var pushConstants = new uint[]
        {
            (uint)M, (uint)N, (uint)K, (uint)batchCount, FloatBits(alpha), FloatBits(beta)
        };
        GlslBinaryOp(VulkanGemmKernels.BatchedGemmFp32, A, B, C, batchCount * M * N,
            pushConstants, 6 * sizeof(uint));
    }

    private static void ValidateGemmBuffers(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C,
        int M, int N, int K, bool transposeB, int batchCount = 1)
    {
        if (M <= 0 || N <= 0 || K <= 0)
            throw new ArgumentOutOfRangeException(nameof(M), "Matrix dimensions M, N, K must all be positive.");
        long aRequired = (long)batchCount * M * K;
        long bRequired = (long)batchCount * (transposeB ? N * K : K * N);
        long cRequired = (long)batchCount * M * N;
        if (A.Size < aRequired) throw new ArgumentException($"A.Size {A.Size} < required {aRequired}.", nameof(A));
        if (B.Size < bRequired) throw new ArgumentException($"B.Size {B.Size} < required {bRequired}.", nameof(B));
        if (C.Size < cRequired) throw new ArgumentException($"C.Size {C.Size} < required {cRequired}.", nameof(C));
    }

    #endregion

    #region Fused GEMM Operations

    private IGpuBuffer GemmBiasActivation(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K,
        string shader, float? alpha = null)
    {
        // Matmul autocast: under an open scope the operands are rounded to its 16-bit type first.
        using var autocast = _gemmAutocast.Round(this, ref A, (long)M * K, ref B, (long)K * N);
        EnsureInitialized();
        if (M <= 0 || N <= 0 || K <= 0) throw new ArgumentOutOfRangeException(nameof(M));
        var result = AllocateBuffer(M * N);
        var pushConstants = alpha.HasValue
            ? new uint[] { (uint)M, (uint)K, (uint)N, FloatBits(alpha.Value) }
            : new uint[] { (uint)M, (uint)K, (uint)N };
        GlslQuadOp(shader, A, B, bias, result, M * N, pushConstants,
            (uint)(pushConstants.Length * sizeof(uint)));
        return result;
    }

    /// <summary>
    /// Weight-only fused dequant-GEMM for integer weights (int8 or unpacked int4): C[M,N] =
    /// act[M,K] · (scale · W[K,N]). Symmetric scales (per-tensor when scaleCount == 1, else per-group
    /// over the flattened K*N buffer), matching FusedDequantMatmulKernels Q8/Q4. <paramref name="weightsInt"/>
    /// is a Vulkan int buffer (AllocateIntBuffer) of the decoded integer weight values.
    /// </summary>
    public IGpuBuffer DequantGemmInt(IGpuBuffer activations, IGpuBuffer weightsInt, IGpuBuffer scales,
        int M, int K, int N, int groupSize, int scaleCount)
    {
        EnsureInitialized();
        GpuKernelGuards.DequantGemm(M, K, N, groupSize, scaleCount, nameof(DequantGemmInt));
        GpuKernelGuards.Capacity(activations, (long)M * K, nameof(activations), nameof(DequantGemmInt));
        GpuKernelGuards.Capacity(weightsInt, (long)K * N, nameof(weightsInt), nameof(DequantGemmInt));
        GpuKernelGuards.Capacity(scales, scaleCount, nameof(scales), nameof(DequantGemmInt));
        var result = AllocateBuffer(M * N);
        var pc = new uint[] { (uint)M, (uint)K, (uint)N, (uint)groupSize, (uint)scaleCount };
        GlslQuadOp(VulkanGlslKernels.DequantGemmInt, activations, weightsInt, scales, result, M * N, pc, (uint)(pc.Length * sizeof(uint)));
        return result;
    }

    /// <summary>
    /// Weight-only fused dequant-GEMM for OCP FP8 E4M3 weights: C[M,N] = act[M,K] ·
    /// (scale · decode_e4m3(W[K,N])). <paramref name="weightsFp8Raw"/> is a Vulkan int buffer
    /// (AllocateIntBuffer) holding the raw fp8 e4m3 bytes (0..255); decode matches Float8E4M3.ToFloat.
    /// </summary>
    public IGpuBuffer DequantGemmFp8E4M3(IGpuBuffer activations, IGpuBuffer weightsFp8Raw, IGpuBuffer scales,
        int M, int K, int N, int groupSize, int scaleCount)
    {
        EnsureInitialized();
        GpuKernelGuards.DequantGemm(M, K, N, groupSize, scaleCount, nameof(DequantGemmFp8E4M3));
        GpuKernelGuards.Capacity(activations, (long)M * K, nameof(activations), nameof(DequantGemmFp8E4M3));
        GpuKernelGuards.Capacity(weightsFp8Raw, (long)K * N, nameof(weightsFp8Raw), nameof(DequantGemmFp8E4M3));
        GpuKernelGuards.Capacity(scales, scaleCount, nameof(scales), nameof(DequantGemmFp8E4M3));
        var result = AllocateBuffer(M * N);
        var pc = new uint[] { (uint)M, (uint)K, (uint)N, (uint)groupSize, (uint)scaleCount };
        GlslQuadOp(VulkanGlslKernels.DequantGemmFp8E4M3, activations, weightsFp8Raw, scales, result, M * N, pc, (uint)(pc.Length * sizeof(uint)));
        return result;
    }

    /// <summary>
    /// Paged-attention decode (P1): out[heads*headDim] = softmax(scale·Q·K)·V over the sequence,
    /// reading K/V from the physical block pool [maxBlocks, blockSize, heads, headDim] via
    /// <paramref name="blockTable"/> (an int buffer of physical block ids). headDim &lt;= 256.
    /// Matches a standard-attention CPU oracle.
    /// </summary>
    public IGpuBuffer PagedAttentionDecode(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
        int heads, int headDim, int blockSize, int seqLen, float scale)
    {
        EnsureInitialized();
        GpuKernelGuards.Attention(heads, headDim, blockSize, seqLen, nameof(PagedAttentionDecode));
        GpuKernelGuards.PagedAttentionBuffers(q, kcache, vcache, blockTable, heads, heads, headDim, blockSize, seqLen, 1, nameof(PagedAttentionDecode));
        var result = AllocateBuffer(heads * headDim);
        var pc = new uint[] { (uint)heads, (uint)headDim, (uint)blockSize, (uint)seqLen, FloatBits(scale) };
        GlslQuintOp(VulkanGlslKernels.PagedAttentionDecode, q, kcache, vcache, blockTable, result, heads, pc, (uint)(pc.Length * sizeof(uint)));
        return result;
    }

    /// <summary>
    /// Prefill / multi-query paged attention (P1, causal): out[numQueries,heads,headDim]; query qi
    /// (logical position startPos+qi) attends to key positions 0..(startPos+qi). headDim &lt;= 256.
    /// </summary>
    public IGpuBuffer PagedAttentionPrefill(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
        int heads, int headDim, int blockSize, int numQueries, int startPos, float scale)
    {
        EnsureInitialized();
        GpuKernelGuards.Attention(heads, headDim, blockSize, numQueries, nameof(PagedAttentionPrefill));
        if (startPos < 0) throw new ArgumentOutOfRangeException(nameof(startPos));
        GpuKernelGuards.PagedAttentionBuffers(q, kcache, vcache, blockTable, heads, heads, headDim, blockSize, checked(startPos + numQueries), numQueries, nameof(PagedAttentionPrefill));
        var result = AllocateBuffer(numQueries * heads * headDim);
        var pc = new uint[] { (uint)heads, (uint)headDim, (uint)blockSize, (uint)numQueries, (uint)startPos, FloatBits(scale) };
        GlslQuintOp(VulkanGlslKernels.PagedAttentionPrefill, q, kcache, vcache, blockTable, result, numQueries * heads, pc, (uint)(pc.Length * sizeof(uint)));
        return result;
    }

    /// <summary>GQA decode (P1): like <see cref="PagedAttentionDecode"/> but query head h shares KV head
    /// h/(heads/kvHeads); K/V pool is [maxBlocks, blockSize, kvHeads, headDim]. headDim &lt;= 256.</summary>
    public IGpuBuffer PagedAttentionDecodeGqa(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
        int heads, int kvHeads, int headDim, int blockSize, int seqLen, float scale)
    {
        EnsureInitialized();
        GpuKernelGuards.Attention(heads, headDim, blockSize, seqLen, nameof(PagedAttentionDecodeGqa));
        GpuKernelGuards.Gqa(heads, kvHeads, nameof(PagedAttentionDecodeGqa));
        GpuKernelGuards.PagedAttentionBuffers(q, kcache, vcache, blockTable, heads, kvHeads, headDim, blockSize, seqLen, 1, nameof(PagedAttentionDecodeGqa));
        var result = AllocateBuffer(heads * headDim);
        var pc = new uint[] { (uint)heads, (uint)kvHeads, (uint)headDim, (uint)blockSize, (uint)seqLen, FloatBits(scale) };
        GlslQuintOp(VulkanGlslKernels.PagedAttentionDecodeGqa, q, kcache, vcache, blockTable, result, heads, pc, (uint)(pc.Length * sizeof(uint)));
        return result;
    }

    /// <summary>GQA prefill (P1, causal): like <see cref="PagedAttentionPrefill"/> but query head h shares
    /// KV head h/(heads/kvHeads); K/V pool is [maxBlocks, blockSize, kvHeads, headDim]. headDim &lt;= 256.</summary>
    public IGpuBuffer PagedAttentionPrefillGqa(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
        int heads, int kvHeads, int headDim, int blockSize, int numQueries, int startPos, float scale)
    {
        EnsureInitialized();
        GpuKernelGuards.Attention(heads, headDim, blockSize, numQueries, nameof(PagedAttentionPrefillGqa));
        GpuKernelGuards.Gqa(heads, kvHeads, nameof(PagedAttentionPrefillGqa));
        if (startPos < 0) throw new ArgumentOutOfRangeException(nameof(startPos));
        GpuKernelGuards.PagedAttentionBuffers(q, kcache, vcache, blockTable, heads, kvHeads, headDim, blockSize, checked(startPos + numQueries), numQueries, nameof(PagedAttentionPrefillGqa));
        var result = AllocateBuffer(numQueries * heads * headDim);
        var pc = new uint[] { (uint)heads, (uint)kvHeads, (uint)headDim, (uint)blockSize, (uint)numQueries, (uint)startPos, FloatBits(scale) };
        GlslQuintOp(VulkanGlslKernels.PagedAttentionPrefillGqa, q, kcache, vcache, blockTable, result, numQueries * heads, pc, (uint)(pc.Length * sizeof(uint)));
        return result;
    }

    /// <summary>Fused decode attention (P2, FlashDecoding): single-query attention over contiguous K/V
    /// [seqLen,kvHeads,headDim], split across work-items and merged by an online-softmax reduction. GQA via
    /// kvHead=h/(heads/kvHeads); pass <paramref name="kvHeads"/> == heads for MHA. headDim &lt;= 256.</summary>
    public IGpuBuffer FlashDecode(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v,
        int heads, int kvHeads, int headDim, int seqLen, float scale, int splits = 0)
    {
        EnsureInitialized();
        GpuKernelGuards.FlashDecode(heads, kvHeads, headDim, seqLen, nameof(FlashDecode));
        GpuKernelGuards.Capacity(q, (long)heads * headDim, nameof(q), nameof(FlashDecode));
        GpuKernelGuards.Capacity(k, (long)seqLen * kvHeads * headDim, nameof(k), nameof(FlashDecode));
        GpuKernelGuards.Capacity(v, (long)seqLen * kvHeads * headDim, nameof(v), nameof(FlashDecode));
        int effSplits = splits > 0 ? splits : System.Math.Min(seqLen, 8);
        if (effSplits > seqLen) effSplits = seqLen;
        int splitLen = (seqLen + effSplits - 1) / effSplits;

        var output = AllocateBuffer(heads * headDim);
        var partialM = AllocateBuffer(heads * effSplits);
        var partialL = AllocateBuffer(heads * effSplits);
        var partialAcc = AllocateBuffer(heads * effSplits * headDim);
        try
        {
            var pcP = new uint[] { (uint)heads, (uint)kvHeads, (uint)headDim, (uint)seqLen, (uint)effSplits, (uint)splitLen, FloatBits(scale) };
            GlslDispatchN(VulkanGlslKernels.FlashDecodePartial, heads * effSplits,
                new[] { q, k, v, partialM, partialL, partialAcc }, pcP);

            var pcR = new uint[] { (uint)heads, (uint)headDim, (uint)effSplits };
            GlslDispatchN(VulkanGlslKernels.FlashDecodeReduce, heads,
                new[] { partialM, partialL, partialAcc, output }, pcR);
            return output;
        }
        catch { output.Dispose(); throw; }
        finally { partialM.Dispose(); partialL.Dispose(); partialAcc.Dispose(); }
    }

    public IGpuBuffer GemmBiasRelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
        => GemmBiasActivation(A, B, bias, M, N, K, VulkanGlslKernels.FusedLinearReLU);

    public IGpuBuffer GemmBiasGelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
        => GemmBiasActivation(A, B, bias, M, N, K, VulkanGlslKernels.FusedLinearGELU);

    public IGpuBuffer GemmBiasSigmoid(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
        => GemmBiasActivation(A, B, bias, M, N, K, VulkanGlslKernels.FusedLinearSigmoid);

    public IGpuBuffer GemmBiasTanh(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
        => GemmBiasActivation(A, B, bias, M, N, K, VulkanGlslKernels.FusedLinearTanh);

    public IGpuBuffer GemmBias(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
        => GemmBiasActivation(A, B, bias, M, N, K, VulkanGlslKernels.FusedLinearIdentity);

    public IGpuBuffer GemmBiasSwish(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
        => GemmBiasActivation(A, B, bias, M, N, K, VulkanGlslKernels.FusedLinearSwish);

    public IGpuBuffer GemmBiasLeakyRelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K, float alpha = 0.01f)
        => GemmBiasActivation(A, B, bias, M, N, K, VulkanGlslKernels.FusedLinearLeakyRelu, alpha);

    #endregion

    #region Broadcast Operations

    public void BiasAdd(IGpuBuffer A, IGpuBuffer bias, IGpuBuffer C, int M, int N)
    {
        GlslBinaryOp(VulkanGlslKernels.BiasAdd, A, bias, C, M * N,
            new uint[] { (uint)(M * N), (uint)N }, 2 * sizeof(uint));
    }

    public void Conv2DBiasAdd(IGpuBuffer output, IGpuBuffer bias, int batch, int channels, int spatialSize)
    {
        GlslUnaryOp(VulkanGlslKernels.Conv2DBiasAdd, output, bias, batch * channels * spatialSize,
            new uint[] { (uint)(batch * channels * spatialSize), (uint)channels, (uint)spatialSize },
            3 * sizeof(uint));
    }

    #endregion

    #region Element-wise Operations (GPU-accelerated)

    public void Add(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        => GpuBinaryOp(A, B, C, size, VulkanKernelType.VectorAdd);
    public void AddRelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => AddActivation(A, B, C, size, AddActivationOp.Relu);
    public void AddSigmoid(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => AddActivation(A, B, C, size, AddActivationOp.Sigmoid);
    public void AddGelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => AddActivation(A, B, C, size, AddActivationOp.Gelu);

    /// <summary>The activation selector of <see cref="VulkanGlslKernels.AddActivation"/>.</summary>
    private enum AddActivationOp : uint { Relu = 0, Sigmoid = 1, Gelu = 2 }

    private void AddActivation(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size, AddActivationOp op)
    {
        if (size <= 0) return;
        GlslBinaryOp(VulkanGlslKernels.AddActivation, A, B, C, size, new uint[] { (uint)size, (uint)op }, 2 * sizeof(uint));
    }

    public void Subtract(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        => GpuBinaryOp(A, B, C, size, VulkanKernelType.VectorSubtract);

    public void Multiply(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        => GpuBinaryOp(A, B, C, size, VulkanKernelType.VectorMultiply);

    public void Divide(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        => GpuBinaryOp(A, B, C, size, VulkanKernelType.VectorDivide);

    // ReLU with a NaN passing through (tested on its bits), as the CPU's and every other backend's relu: the precompiled
    // SPIR-V computes max(a, 0), whose NaN result GLSL leaves undefined (0 on NVIDIA), so a NaN became 0 here and an
    // unfused batch norm, ReLU disagreed with the fused one. The element offset runs a tensor past one dispatch's
    // 65535 workgroups in chunks.
    private const string ReluNanPassingGlsl = @"#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) buffer A { float a[]; };
layout(set = 0, binding = 1) buffer B { float b[]; };
layout(push_constant) uniform P { int count; int offset; } pc;
void main()
{
    int gid = int(gl_GlobalInvocationID.x);
    if (gid >= pc.count) return;
    int i = pc.offset + gid;
    float v = a[i];
    b[i] = (floatBitsToInt(v) & 0x7fffffff) > 0x7f800000 ? v : (v > 0.0 ? v : 0.0);
}";

    public void Relu(IGpuBuffer A, IGpuBuffer B, int size)
    {
        // The SPIR-V kernel where no GLSL compiler is present (NaN then follows the driver's max).
        if (size <= 0 || !IsGlslCompilerAvailable)
        {
            GpuUnaryOp(A, B, size, VulkanKernelType.ReLU);
            return;
        }
        const int chunk = 65535 * VulkanKernels.WorkgroupSize;
        for (int offset = 0; offset < size; offset += chunk)
            TryDispatchConvPoolGlsl(ReluNanPassingGlsl, new[] { (uint)Math.Min(chunk, size - offset), (uint)offset },
                Math.Min(chunk, size - offset), A, B);
    }

    public void Sigmoid(IGpuBuffer A, IGpuBuffer B, int size)
        => GpuUnaryOp(A, B, size, VulkanKernelType.Sigmoid);

    // Not the hand-assembled SPIR-V Tanh kernel: GLSL.std.450 Tanh is evaluated by drivers as
    // (e^2x - 1) / (e^2x + 1), which is Inf / Inf = NaN once |x| passes ~44, so a saturated pre-activation
    // (a 129-wide linear layer, an RNN cell) came back NaN where tanh is exactly +-1.
    public void Tanh(IGpuBuffer A, IGpuBuffer B, int size) => ResidentUnary(ResidentUnaryOp.Tanh, A, B, size);

    public void DotProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer result, int size)
    {
        EnsureInitialized();
        if (size <= 0)
        {
            Scale(result, result, 0f, Math.Max(1, result.Size));
            return;
        }

        if (size > a.Size) throw new ArgumentOutOfRangeException(nameof(size), $"Size ({size}) exceeds buffer A length ({a.Size}).");
        if (size > b.Size) throw new ArgumentOutOfRangeException(nameof(size), $"Size ({size}) exceeds buffer B length ({b.Size}).");

        // The products, then their sum into result[0] through the row sum (split across workgroups for a long vector).
        // This ran the hand-assembled DotProduct SPIR-V, which (as its own remarks say) only writes c[idx] = a[idx] *
        // b[idx] and never reduces: result[0] came back a[0] * b[0] (sum of squares 0.377 for a true 1371.4), and every
        // other invocation wrote past a one-element result buffer.
        // Inside a batch the dispatches are only recorded: the queued release holds the products until they have run.
        var release = (IQueuedBufferRelease)this;
        IGpuBuffer products;
        using (DeviceMemoryReclaim.EnterScopedScratch()) products = AllocateBuffer(size);
        try
        {
            Multiply(a, b, products, size);
            SumAxis(products, result, 1, size);
        }
        finally
        {
            release.ReleaseAfterQueuedWork(products);
        }
    }

    public void StridedDotProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer result,
        int aSize, int bSize, int bOffset, int bStride)
    {
        EnsureInitialized();
        if (aSize <= 0) return;

        GlslBinaryOp(VulkanGlslKernels.StridedDot, a, b, result, 1,
            new uint[] { (uint)aSize, (uint)bSize, unchecked((uint)bOffset), unchecked((uint)bStride) },
            4 * sizeof(uint));
    }

    public void Scale(IGpuBuffer A, IGpuBuffer B, float scalar, int size)
    {
        EnsureInitialized();
        var vbA = AsVulkan(A);
        var vbB = AsVulkan(B);
        var pipeline = GetOrCreatePipeline(VulkanKernelType.ScalarMultiply, 2, sizeof(uint) + sizeof(float));
        if (pipeline is null)
            throw new InvalidOperationException("Failed to create scalar multiply pipeline.");

        var threadRes = _device.AcquireThreadResources();
        lock (_computeLock)
        {
            pipeline.UpdateDescriptorSet(vbA.Storage, vbB.Storage);
            RecordAndExecuteComputeWithScalarUnlocked(pipeline, size, scalar, threadRes);
        }
    }

    #endregion

    #region Element-wise Operations

    public void Min(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        => ResidentBinary(ResidentBinaryOp.Min, A, B, C, size);

    public void Max(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        => ResidentBinary(ResidentBinaryOp.Max, A, B, C, size);

    private const string StridedGatherGlsl = @"
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Src { float src[]; };
layout(set = 0, binding = 1) writeonly buffer Dst { float dst[]; };
layout(push_constant) uniform Params { uint offset; uint stride; uint count; };
void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx < count) { dst[idx] = src[offset + idx * stride]; }
}";

    private const string StridedScatterGlsl = @"
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Src { float src[]; };
layout(set = 0, binding = 1) buffer Dst { float dst[]; };
layout(push_constant) uniform Params { uint offset; uint stride; uint count; };
void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx < count) { dst[offset + idx * stride] = src[idx]; }
}";

    public void StridedGather(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count)
    {
        EnsureInitialized();
        var pipeline = GetOrCreateGlslPipeline(StridedGatherGlsl, 2, 3 * sizeof(uint));
        if (pipeline is not null)
        {
            var vbSrc = AsVulkan(src);
            var vbDst = AsVulkan(dst);
            var threadRes = _device.AcquireThreadResources();
            lock (_computeLock)
            {
                pipeline.UpdateDescriptorSet(vbSrc.Storage, vbDst.Storage);
                var pushConstants = new uint[] { (uint)offset, (uint)stride, (uint)count };
                RecordAndExecuteWithPushData(pipeline, count, pushConstants, 3 * sizeof(uint), threadRes);
            }
            return;
        }

        throw new InvalidOperationException("Vulkan strided-gather pipeline creation failed.");
    }

    public void StridedScatter(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count)
    {
        EnsureInitialized();
        var pipeline = GetOrCreateGlslPipeline(StridedScatterGlsl, 2, 3 * sizeof(uint));
        if (pipeline is not null)
        {
            var vbSrc = AsVulkan(src);
            var vbDst = AsVulkan(dst);
            var threadRes = _device.AcquireThreadResources();
            lock (_computeLock)
            {
                pipeline.UpdateDescriptorSet(vbSrc.Storage, vbDst.Storage);
                var pushConstants = new uint[] { (uint)offset, (uint)stride, (uint)count };
                RecordAndExecuteWithPushData(pipeline, count, pushConstants, 3 * sizeof(uint), threadRes);
            }
            return;
        }

        throw new InvalidOperationException("Vulkan strided-scatter pipeline creation failed.");
    }

    public void Power(IGpuBuffer A, IGpuBuffer B, float exponent, int size)
        => ResidentUnary(ResidentUnaryOp.Power, A, B, size, exponent);

    public void Abs(IGpuBuffer A, IGpuBuffer B, int size)
        => ResidentUnary(ResidentUnaryOp.Abs, A, B, size);

    public void Exp(IGpuBuffer A, IGpuBuffer B, int size)
        => ResidentUnary(ResidentUnaryOp.Exp, A, B, size);

    public void Exp2(IGpuBuffer A, IGpuBuffer B, int size)
        => ResidentUnary(ResidentUnaryOp.Exp2, A, B, size);

    public void Exp10(IGpuBuffer A, IGpuBuffer B, int size)
        => ResidentUnary(ResidentUnaryOp.Exp10, A, B, size);

    public void ExpM1(IGpuBuffer A, IGpuBuffer B, int size)
        => ResidentUnary(ResidentUnaryOp.ExpM1, A, B, size);

    public void Log(IGpuBuffer A, IGpuBuffer B, int size)
        => ResidentUnary(ResidentUnaryOp.Log, A, B, size);

    public void Log2(IGpuBuffer A, IGpuBuffer B, int size)
        => ResidentUnary(ResidentUnaryOp.Log2, A, B, size);

    public void Log1P(IGpuBuffer A, IGpuBuffer B, int size)
        => ResidentUnary(ResidentUnaryOp.Log1P, A, B, size);

    public void Sqrt(IGpuBuffer A, IGpuBuffer B, int size)
        => ResidentUnary(ResidentUnaryOp.Sqrt, A, B, size);

    public void Sign(IGpuBuffer A, IGpuBuffer B, int size)
        => ResidentUnary(ResidentUnaryOp.Sign, A, B, size);

    public void Gelu(IGpuBuffer A, IGpuBuffer B, int size)
        => ResidentUnary(ResidentUnaryOp.Gelu, A, B, size);

    public void Softmax(IGpuBuffer A, IGpuBuffer B, int batchSize, int features)
    {
        if (batchSize <= 0 || features <= 0) return;
        // Registry dispatch (#1115): the established shader or a generated row variant, chosen per shape class.
        if (SoftmaxSlot.TryExecute(RowShape(batchSize, features), new TunedSoftmaxArgs(A, B, batchSize, features))) return;
        SoftmaxReference(A, B, batchSize, features);
    }

    #endregion

    #region Capsule Operations

    public void Squash(IGpuBuffer input, IGpuBuffer output, int numCapsules, int capsuleDim, float epsilon)
    {
        GlslUnaryOp(VulkanGlslKernels.CapsuleSquash, input, output, numCapsules,
            new uint[] { (uint)numCapsules, (uint)capsuleDim, FloatBits(epsilon) }, 3 * sizeof(uint));
    }

    public void SquashBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int numCapsules, int capsuleDim, float epsilon)
    {
        GlslBinaryOp(VulkanGlslKernels.CapsuleSquashBackward, gradOutput, input, gradInput, numCapsules,
            new uint[] { (uint)numCapsules, (uint)capsuleDim, FloatBits(epsilon) }, 3 * sizeof(uint));
    }

    public void CapsulePredictions(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer output,
        int batchSize, int inputCapsules, int inputDim, int outputCapsules, int outputDim)
    {
        int total = checked(batchSize * inputCapsules * outputCapsules * outputDim);
        GlslBinaryOp(VulkanGlslKernels.CapsulePredictions, input, weights, output, total,
            new uint[] { (uint)batchSize, (uint)inputCapsules, (uint)inputDim, (uint)outputCapsules, (uint)outputDim },
            5 * sizeof(uint));
    }

    public void CapsuleTransform(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer output,
        int batchSize, int inputCapsules, int inputDim, int numCapsules, int capsuleDim)
        => CapsulePredictions(input, weights, output, batchSize, inputCapsules, inputDim, numCapsules, capsuleDim);

    public void CapsuleWeightedSum(IGpuBuffer coupling, IGpuBuffer predictions, IGpuBuffer output,
        int batchSize, int inputCapsules, int outputCapsules, int capsuleDim)
    {
        int total = checked(batchSize * outputCapsules * capsuleDim);
        GlslBinaryOp(VulkanGlslKernels.CapsuleWeightedSum, coupling, predictions, output, total,
            new uint[] { (uint)batchSize, (uint)inputCapsules, (uint)outputCapsules, (uint)capsuleDim },
            4 * sizeof(uint));
    }

    public void CapsuleAgreement(IGpuBuffer predictions, IGpuBuffer output, IGpuBuffer agreement,
        int batchSize, int inputCapsules, int outputCapsules, int capsuleDim)
    {
        int total = checked(batchSize * inputCapsules * outputCapsules);
        GlslBinaryOp(VulkanGlslKernels.CapsuleAgreement, predictions, output, agreement, total,
            new uint[] { (uint)batchSize, (uint)inputCapsules, (uint)outputCapsules, (uint)capsuleDim },
            4 * sizeof(uint));
    }

    public void TileBatch(IGpuBuffer input, IGpuBuffer output, int repeats, int innerSize)
    {
        GlslUnaryOp(VulkanGlslKernels.TileBatch, input, output, repeats * innerSize,
            new uint[] { (uint)repeats, (uint)innerSize }, 2 * sizeof(uint));
    }

    public void TileAxis(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize, int repeats)
    {
        int total = checked(outerSize * axisSize * repeats * innerSize);
        GlslUnaryOp(VulkanGlslKernels.TileAxisGlsl, input, output, total,
            new uint[] { (uint)outerSize, (uint)axisSize, (uint)innerSize, (uint)repeats },
            4 * sizeof(uint));
    }

    #endregion

    #region Trigonometric Operations

    public void Sin(IGpuBuffer A, IGpuBuffer B, int size) => ResidentUnary(ResidentUnaryOp.Sin, A, B, size);
    public void Cos(IGpuBuffer A, IGpuBuffer B, int size) => ResidentUnary(ResidentUnaryOp.Cos, A, B, size);
    public void Tan(IGpuBuffer A, IGpuBuffer B, int size) => ResidentUnary(ResidentUnaryOp.Tan, A, B, size);
    public void Asin(IGpuBuffer A, IGpuBuffer B, int size) => ResidentUnary(ResidentUnaryOp.Asin, A, B, size);
    public void Acos(IGpuBuffer A, IGpuBuffer B, int size) => ResidentUnary(ResidentUnaryOp.Acos, A, B, size);
    public void Atan(IGpuBuffer A, IGpuBuffer B, int size) => ResidentUnary(ResidentUnaryOp.Atan, A, B, size);

    #endregion

    #region Hyperbolic Operations

    public void Sinh(IGpuBuffer A, IGpuBuffer B, int size) => ResidentUnary(ResidentUnaryOp.Sinh, A, B, size);
    public void Cosh(IGpuBuffer A, IGpuBuffer B, int size) => ResidentUnary(ResidentUnaryOp.Cosh, A, B, size);
    public void Asinh(IGpuBuffer A, IGpuBuffer B, int size) => ResidentUnary(ResidentUnaryOp.Asinh, A, B, size);
    public void Acosh(IGpuBuffer A, IGpuBuffer B, int size) => ResidentUnary(ResidentUnaryOp.Acosh, A, B, size);
    public void Atanh(IGpuBuffer A, IGpuBuffer B, int size) => ResidentUnary(ResidentUnaryOp.Atanh, A, B, size);

    #endregion

    #region Additional Unary Operations

    public void Reciprocal(IGpuBuffer A, IGpuBuffer B, int size) => ResidentUnary(ResidentUnaryOp.Reciprocal, A, B, size);
    public void Cbrt(IGpuBuffer A, IGpuBuffer B, int size) => ResidentUnary(ResidentUnaryOp.Cbrt, A, B, size);
    public void Log10(IGpuBuffer A, IGpuBuffer B, int size) => ResidentUnary(ResidentUnaryOp.Log10, A, B, size);
    public void Negate(IGpuBuffer A, IGpuBuffer B, int size) => ResidentUnary(ResidentUnaryOp.Negate, A, B, size);
    public void Floor(IGpuBuffer A, IGpuBuffer B, int size) => ResidentUnary(ResidentUnaryOp.Floor, A, B, size);
    public void Ceiling(IGpuBuffer A, IGpuBuffer B, int size) => ResidentUnary(ResidentUnaryOp.Ceiling, A, B, size);
    public void Round(IGpuBuffer A, IGpuBuffer B, int size) => ResidentUnary(ResidentUnaryOp.Round, A, B, size);
    public void Truncate(IGpuBuffer A, IGpuBuffer B, int size) => ResidentUnary(ResidentUnaryOp.Truncate, A, B, size);

    #endregion

    #region Reduction Operations

    public float Sum(IGpuBuffer A, int size) => ResidentScalarReduce(A, size, 0);

    public float Max(IGpuBuffer A, int size) => ResidentScalarReduce(A, size, 1);
    public float Min(IGpuBuffer A, int size) => ResidentScalarReduce(A, size, 2);

    // How many row sums took the split path (#1157): lets tests assert the dispatch, not only the result.
    private long _splitRowSumLaunches;
    internal long SplitRowSumLaunches => System.Threading.Interlocked.Read(ref _splitRowSumLaunches);

    // Rows at least this long are split into chunks (the threshold CUDA uses, #1150) ...
    internal const int SplitRowMinReduce = 64 * 1024;

    // ... of at least this many elements, 32 per invocation of a 256-invocation workgroup ...
    internal const int SplitRowChunkMin = 8 * 1024;

    // ... with at most this many workgroups in the dispatch (the specification guarantees 65,535 per dimension).
    internal const int SplitRowMaxGroups = 16 * 1024;

    /// <summary>Off runs every row sum on the unsplit kernel; benchmarks compare the two.</summary>
    internal bool SplitRowSumsEnabled { get; set; } = true;

    private bool SplitsRowSum(int outerSize, int reduceSize)
        => reduceSize >= SplitRowMinReduce && outerSize > 0 && outerSize <= SplitRowMaxGroups / 2 && IsGlslCompilerAvailable
           && !_batchMode && SplitRowSumsEnabled;

    public void SumAxis(IGpuBuffer A, IGpuBuffer B, int outerSize, int reduceSize)
    {
        // The row kernel below gives a row ONE invocation that walks every element, so a full reduction (one row)
        // ran on a single thread of the device. A long row is split into chunks, each summed by a whole workgroup
        // into a partial, and the partials are reduced by this same method. Not inside a batch: a batch only records
        // dispatches, and the partial buffer would be released before the recorded ones run.
        if (SplitsRowSum(outerSize, reduceSize))
        {
            // Ceilings in 64 bits: reduceSize can be close to int.MaxValue.
            int chunks = (int)Math.Max(2, Math.Min(((long)reduceSize + SplitRowChunkMin - 1) / SplitRowChunkMin,
                SplitRowMaxGroups / outerSize));
            int chunkLen = (int)(((long)reduceSize + chunks - 1) / chunks);
            chunks = (int)(((long)reduceSize + chunkLen - 1) / chunkLen);
            int groups = checked(outerSize * chunks);
            using var partial = AllocateBuffer(groups);
            GlslUnaryOp(VulkanGlslKernels.SumAxisChunks, A, partial, groups * VulkanKernels.WorkgroupSize,
                new uint[] { (uint)outerSize, (uint)reduceSize, (uint)chunks, (uint)chunkLen }, 4 * sizeof(uint));
            System.Threading.Interlocked.Increment(ref _splitRowSumLaunches);
            SumAxis(partial, B, outerSize, chunks);
            return;
        }

        GlslUnaryOp(VulkanGlslKernels.SumAxis, A, B, outerSize,
            new uint[] { (uint)outerSize, (uint)reduceSize }, 2 * sizeof(uint));
    }

    #endregion

    #region Fused Operations

    public void Lerp(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, float t, int size)
        => ResidentBinary(ResidentBinaryOp.Lerp, a, b, output, size, t);

    public void AddScaled(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, float scaleA, float scaleB, int size)
        => ResidentBinary(ResidentBinaryOp.AddScaled, a, b, output, size, scaleA, scaleB);

    public float StdDev(IGpuBuffer input, int size)
    {
        return ResidentScalarReduce(input, size, 3);
    }

    #endregion

    #region Synchronization

    public void Synchronize()
    {
        // Waits for everything submitted without waiting, then for the device (WaitIdle does both).
        if (_initialized && !_disposed)
            _device.WaitIdle();
    }

    #endregion

    #region Transpose and Reshape

    public void Transpose(IGpuBuffer A, IGpuBuffer B, int rows, int cols)
    {
        GlslUnaryOp(VulkanGlslKernels.Transpose, A, B, rows * cols,
            new uint[] { 1, (uint)rows, (uint)cols }, 3 * sizeof(uint));
    }

    public void BatchedTranspose(IGpuBuffer A, IGpuBuffer B, int batch, int rows, int cols)
    {
        GlslUnaryOp(VulkanGlslKernels.Transpose, A, B, batch * rows * cols,
            new uint[] { (uint)batch, (uint)rows, (uint)cols }, 3 * sizeof(uint));
    }

    public void Permute(IGpuBuffer input, IGpuBuffer output, int[] shape, int[] permutation)
    {
        EnsureInitialized();

        if (shape.Length != permutation.Length)
            throw new ArgumentException(
                $"Shape rank ({shape.Length}) must match permutation length ({permutation.Length}).");

        int ndim = shape.Length;

        // Validate permutation: must be a valid permutation of [0..ndim-1]
        var seen = new bool[ndim];
        for (int i = 0; i < ndim; i++)
        {
            if (permutation[i] < 0 || permutation[i] >= ndim)
                throw new ArgumentOutOfRangeException(nameof(permutation),
                    $"Permutation index {permutation[i]} at position {i} is out of range [0, {ndim}).");
            if (seen[permutation[i]])
                throw new ArgumentException(
                    $"Duplicate index {permutation[i]} in permutation.", nameof(permutation));
            seen[permutation[i]] = true;
        }

        int totalSize = 1;
        for (int i = 0; i < ndim; i++) totalSize *= shape[i];

        var outShape = new int[ndim];
        for (int i = 0; i < ndim; i++) outShape[i] = shape[permutation[i]];

        var outStrides = new int[ndim];
        var inStrides = new int[ndim];
        outStrides[ndim - 1] = 1;
        inStrides[ndim - 1] = 1;
        for (int i = ndim - 2; i >= 0; i--)
        {
            outStrides[i] = outStrides[i + 1] * outShape[i + 1];
            inStrides[i] = inStrides[i + 1] * shape[i + 1];
        }

        var sourceStrides = new int[ndim];
        for (int d = 0; d < ndim; d++) sourceStrides[d] = inStrides[permutation[d]];
        string outStrideValues = string.Join(", ", Array.ConvertAll(outStrides, value => value + "u"));
        string sourceStrideValues = string.Join(", ", Array.ConvertAll(sourceStrides, value => value + "u"));
        string shader = $@"#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Input {{ float inputData[]; }};
layout(set = 0, binding = 1) writeonly buffer Output {{ float outputData[]; }};
layout(push_constant) uniform Params {{ uint totalSize; }};
const uint outStrides[{ndim}] = uint[{ndim}]({outStrideValues});
const uint sourceStrides[{ndim}] = uint[{ndim}]({sourceStrideValues});
void main() {{
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= totalSize) return;
    uint remaining = idx, sourceIndex = 0u;
    for (uint d = 0u; d < {ndim}u; ++d) {{
        uint coordinate = remaining / outStrides[d];
        remaining %= outStrides[d];
        sourceIndex += coordinate * sourceStrides[d];
    }}
    outputData[idx] = inputData[sourceIndex];
}}";
        GlslUnaryOp(shader, input, output, totalSize);
    }

    public void Copy(IGpuBuffer source, IGpuBuffer destination, int size)
    {
        Copy(source, 0, destination, 0, size);
    }

    public void Copy2DStrided(IGpuBuffer source, IGpuBuffer destination, int numRows,
        int srcCols, int destTotalCols, int destColOffset)
    {
        EnsureInitialized();

        if (destTotalCols <= 0)
            throw new ArgumentOutOfRangeException(nameof(destTotalCols), destTotalCols, "destTotalCols must be positive.");
        if (destColOffset < 0 || destColOffset >= destTotalCols)
            throw new ArgumentOutOfRangeException(nameof(destColOffset), destColOffset,
                $"destColOffset must be in [0, {destTotalCols}).");
        if (numRows < 0)
            throw new ArgumentOutOfRangeException(nameof(numRows), numRows, "numRows must be non-negative.");
        if (srcCols <= 0)
            throw new ArgumentOutOfRangeException(nameof(srcCols), srcCols, "srcCols must be positive.");

        int colsToCopy = Math.Min(srcCols, destTotalCols - destColOffset);
        if (numRows == 0 || colsToCopy == 0) return;
        GlslUnaryOp(VulkanGlslKernels.Copy2DStrided, source, destination, numRows * colsToCopy,
            new uint[] { (uint)numRows, (uint)srcCols, (uint)destTotalCols, (uint)destColOffset, (uint)colsToCopy },
            5 * sizeof(uint));
    }

    public void NearestNeighborUpsample(IGpuBuffer input, IGpuBuffer output, int batchChannels, int height, int width, int scaleFactor)
    {
        int outH = height * scaleFactor, outW = width * scaleFactor;
        GlslUnaryOp(VulkanGlslKernels.NearestNeighborUpsample, input, output, batchChannels * outH * outW,
            new uint[] { (uint)batchChannels, (uint)height, (uint)width, (uint)scaleFactor }, 4 * sizeof(uint));
    }

    public void NearestNeighborUpsampleBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput, int batchChannels, int height, int width, int scaleFactor)
    {
        GlslUnaryOp(VulkanGlslKernels.NearestNeighborUpsampleBackward, gradOutput, gradInput,
            batchChannels * height * width,
            new uint[] { (uint)batchChannels, (uint)height, (uint)width, (uint)scaleFactor }, 4 * sizeof(uint));
    }

    public void Fill(IGpuBuffer buffer, float value, int size)
    {
        // The kernel strides over the buffer, so the launch stops at the device's X workgroup limit (256 per group).
        EnsureInitialized();
        int threads = (int)Math.Min(size, (long)_device.Limits.maxComputeWorkGroupCountX * 256);
        GlslGenerateOp(VulkanGlslKernels.FillGlsl, buffer, threads,
            new uint[] { FloatBits(value), (uint)size }, 2 * sizeof(uint));
    }

    #endregion

    #region Random Number Generation

    public void GenerateRandomUniform(IGpuBuffer output, int size, float min, float max, ulong seed)
    {
        EnsureInitialized();
        if (size <= 0) return;
        GlslGenerateOp(VulkanResidentKernels.RandomGenerate, output, size,
            new uint[] { (uint)size, (uint)seed, (uint)(seed >> 32), 0u, FloatBits(min), FloatBits(max), 0u, 0u },
            8 * sizeof(uint));
    }

    public void GenerateStatelessDropoutMask(
        IGpuBuffer output, int size, uint threshold, float scale, uint seed)
    {
        EnsureInitialized();
        if (size <= 0) return;
        GlslGenerateOp(VulkanResidentKernels.StatelessDropoutMask, output, size,
            new uint[] { (uint)size, threshold, FloatBits(scale), seed }, 4 * sizeof(uint));
    }

    public void GenerateRandomNormal(IGpuBuffer output, int size, float mean, float stdDev, ulong seed)
    {
        EnsureInitialized();
        if (size <= 0) return;
        GlslGenerateOp(VulkanResidentKernels.RandomGenerate, output, size,
            new uint[] { (uint)size, (uint)seed, (uint)(seed >> 32), 1u, 0u, 0u, FloatBits(mean), FloatBits(stdDev) },
            8 * sizeof(uint));
    }

    public void GenerateSecureRandomUniform(IGpuBuffer output, int size, float min, float max)
    {
        EnsureInitialized();
        if (size <= 0) return;
        GenerateRandomUniform(output, size, min, max, GpuRandomSeed.Create());
    }

    #endregion
}
