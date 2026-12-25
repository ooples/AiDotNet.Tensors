// Copyright (c) CrowdTrainer LLC. All rights reserved.
// WebGPU backend implementation for browser-based GPU compute.
// Only available in .NET 7+ with Blazor WebAssembly.

#if NET7_0_OR_GREATER
using AiDotNet.Tensors.Helpers;
using System;
using System.Collections.Concurrent;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines.Compilation.Codegen;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

/// <summary>
/// WebGPU backend for GPU-accelerated tensor operations in the browser.
/// </summary>
/// <remarks>
/// <para><b>Browser GPU Acceleration:</b></para>
/// <para>
/// This backend enables GPU compute in Blazor WebAssembly applications
/// using the WebGPU API. It provides significant performance improvements
/// for neural network inference and tensor operations.
/// </para>
/// <para><b>Supported Browsers:</b></para>
/// <list type="bullet">
/// <item>Chrome 113+ (recommended)</item>
/// <item>Edge 113+</item>
/// <item>Firefox (behind flag)</item>
/// <item>Safari (experimental)</item>
/// </list>
/// <para><b>Fallback:</b></para>
/// <para>
/// If WebGPU is not available, operations fall back to CPU computation.
/// Always check IsAvailable before using GPU operations.
/// </para>
/// </remarks>
public sealed partial class WebGpuBackend : IDirectGpuBackend, IDisposable, IFusedAdvancedKernels, ICompressedMomentGpuOptimizerBackend, IAdam8BitWeightDecayBackend, IPixelShuffleBackend, INativeGpuCodegenExecutor, IFusedRowKernelBackend, IDevicePredicatedMaskBackend, IBiasActivationBackend
{
    /// <summary>
    /// WebGpu has no cuDNN-equivalent half/bfloat16 conv path — returns
    /// null so IDirectGpuBackend's mixed-precision discovery surface
    /// (Issue #337) correctly reports the capability as absent.
    /// </summary>

    private readonly WebGpuDevice _device;
    private readonly WebGpuShaderModule _shaderLibrary;
    private readonly ConcurrentDictionary<string, int> _pipelineCache = new();
    private bool _initialized;
    private bool _disposed;

    // Shared dummy buffer for optimizer kernels that require unused buffer slots.
    // Avoids per-call allocation overhead for SGD, NAG, Lion, etc.
    private WebGpuBuffer? _sharedDummyBuffer;

    /// <summary>
    /// Gets a shared single-element dummy buffer for kernel dispatch padding.
    /// Lazily allocated on first use.
    /// </summary>
    private WebGpuBuffer SharedDummyBuffer
    {
        get
        {
            if (_sharedDummyBuffer is null || !_sharedDummyBuffer.IsValid)
                _sharedDummyBuffer = (WebGpuBuffer)AllocateBuffer(1);
            return _sharedDummyBuffer;
        }
    }

    /// <summary>Whether the device is initialized. The asynchronous members need only this.</summary>
    public bool IsAvailable => _initialized && !_disposed;

    // IDirectGpuBackend is the synchronous surface: each of its members waits for the device's submission before it
    // returns. Where that wait cannot finish (a browser's single thread, see
    // WebGpuNativeBindings.CompletesSynchronously) the interface reports the backend unavailable, so an engine given
    // this backend keeps its work on the CPU instead of blocking the page. The asynchronous members stay usable.
    bool IGpuDevice.IsAvailable => SynchronousRouteAvailable;

    private bool SynchronousRouteAvailable => IsAvailable && WebGpuNativeBindings.CompletesSynchronously;

    // For the synchronous entry points that would otherwise block on a submission that cannot finish here.
    private void RequireSynchronousRoute()
    {
        if (!WebGpuNativeBindings.CompletesSynchronously)
            throw new GpuCapabilityUnavailableException(
                "WebGPU in a browser has no synchronous dispatch: the wait would block the thread the device completes on. Use the asynchronous members.");
    }

    /// <inheritdoc/>
    public string BackendName => "WebGPU";
    public TensorDevice DeviceType => TensorDevice.WebGPU;

    /// <summary>
    /// Gets the backend type identifier.
    /// </summary>
    public string BackendType => "WebGPU";

    /// <inheritdoc/>
    public string DeviceName => _device.AdapterInfo;

    /// <inheritdoc/>
    public string DeviceVendor => _device.AdapterInfo ?? "Unknown";

    /// <inheritdoc/>
    public int ComputeUnits => 1;

    /// <inheritdoc/>
    public long GlobalMemoryBytes => _device.MaxBufferSize;

    /// <inheritdoc/>
    /// <summary>
    /// Gets the local (workgroup) memory in bytes.
    /// WebGPU reports MaxStorageBufferBindingSize for shared memory limits.
    /// We use a reasonable default of 16KB for workgroup shared memory.
    /// </summary>
    public long LocalMemoryBytes => 16384L;

    /// <summary>
    /// Issue #285: practical per-allocation cap for WebGPU storage buffers
    /// (the kind compute pipelines bind). The cap is the minimum of two
    /// limits because a buffer over either limit fails downstream:
    /// <c>maxBufferSize</c> caps allocation, and
    /// <c>maxStorageBufferBindingSize</c> caps the size that can be bound
    /// to a compute pipeline. Reporting the lesser of the two means the
    /// guard catches both failure modes ahead of allocation.
    /// </summary>
    public long MaxBufferAllocBytes => System.Math.Min(_device.MaxBufferSize, _device.MaxStorageBufferBindingSize);

    public double TheoreticalGflops { get; }

    /// <summary>
    /// Gets the maximum buffer size in bytes.
    /// </summary>
    public long MaxBufferSize => _device.MaxBufferSize;

    /// <summary>
    /// Gets the maximum workgroup size.
    /// </summary>
    public int MaxWorkgroupSize => _device.MaxWorkgroupSize;

    /// <summary>
    /// Gets the device limits.
    /// </summary>
    public WebGpuDeviceLimits? Limits => _device.Limits;

    /// <summary>
    /// Creates a new WebGPU backend instance.
    /// </summary>
    /// <exception cref="PlatformNotSupportedException">In a browser. Every synchronous member here waits for the
    /// device, and a browser completes that work on the same thread through its event loop, so the wait could never
    /// finish. Use <see cref="WebGpuAwaitableBackend"/> there.</exception>
    public WebGpuBackend() : this(allowSynchronousUse: true)
    {
    }

    // The awaitable backend's private core may exist in a browser: it calls only the task-returning members.
    internal WebGpuBackend(bool allowSynchronousUse)
    {
        if (allowSynchronousUse && OperatingSystem.IsBrowser())
            throw new PlatformNotSupportedException(
                "The synchronous WebGPU backend cannot run in a browser, where waiting for the device blocks the only thread "
                + "that can complete it. Use WebGpuAwaitableBackend (or the async engine) instead.");
        _device = WebGpuDevice.Instance;
        _shaderLibrary = new WebGpuShaderModule();
    }

    /// <summary>
    /// Initializes the WebGPU backend asynchronously.
    /// </summary>
    /// <returns>True if initialization succeeded.</returns>
    public async Task<bool> InitializeAsync()
    {
        if (_initialized)
        {
            return true;
        }

        if (!WebGpuDevice.IsSupported)
        {
            return false;
        }

        var success = await _device.InitializeAsync();
        if (!success)
        {
            return false;
        }

        _initialized = true;
        return true;
    }

    /// <summary>
    /// Allocates a GPU buffer with the specified element count.
    /// </summary>
    /// <inheritdoc/>
    public void UploadIntBufferInPlace(int[] data, IGpuBuffer buffer)
    {
        ThrowIfNotInitialized();
        if (data is null) throw new ArgumentNullException(nameof(data));
        if (buffer is not WebGpuBuffer webGpuBuffer)
            throw new ArgumentException("Buffer is not a WebGpuBuffer.", nameof(buffer));
        if (data.Length > webGpuBuffer.Size)
            throw new ArgumentException($"Host data ({data.Length}) exceeds buffer capacity ({webGpuBuffer.Size}).", nameof(data));
        if (data.Length == 0) return;
        webGpuBuffer.CopyBytesFrom(System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()));
        GpuLaunchProbe.OnUpload(data, sizeof(int), GpuBackendType.WebGpu);
    }

    /// <inheritdoc/>
    public void UploadBufferInPlace([ReadOnlyOperand] float[] data, IGpuBuffer buffer)
    {
        ThrowIfNotInitialized();
        if (data is null) throw new ArgumentNullException(nameof(data));
        if (buffer is not WebGpuBuffer webGpuBuffer)
            throw new ArgumentException("Buffer is not a WebGpuBuffer.", nameof(buffer));
        if (data.Length > webGpuBuffer.Size)
            throw new ArgumentException($"Host data ({data.Length}) exceeds buffer capacity ({webGpuBuffer.Size}).", nameof(data));
        if (data.Length == 0) return;
        webGpuBuffer.CopyFrom(data.AsSpan());
        GpuLaunchProbe.OnUpload(data, sizeof(float), GpuBackendType.WebGpu);
    }

    /// <summary>Allocates a zero-initialized device buffer of float elements.</summary>
    /// <param name="elementCount">Number of float elements.</param>
    /// <returns>A new zero-initialized GPU buffer.</returns>
    /// <inheritdoc/>
    // Every buffer is a 4-byte-word allocation. Doubles are held two words each, low word first: WGSL has no 64-bit
    // float, and the double kernels compute on the words in integer arithmetic (WebGpuBackend.Float64). The 8- and
    // 16-bit types and Int64 are held as bytes in whole words and computed by the packed kernels
    // (GpuPackedKernelSource).
    public bool SupportsElementType(GpuElementType type)
        => type is GpuElementType.Float32 or GpuElementType.Int32 or GpuElementType.Float64
           || GpuPackedKernelSource.Computes(type);

    /// <inheritdoc/>
    public IGpuBuffer AllocateBuffer(int size, GpuElementType type) => GpuTypedAllocation.Allocate(this, size, type);

    public IGpuBuffer AllocateBuffer(int elementCount) => AllocateBufferCore(elementCount, zeroInitialize: true);

    internal IGpuBuffer AllocateBufferCore(int elementCount, bool zeroInitialize)
    {
        if (ModelGpuMemory.For(this) is { } modelMemory)
            return modelMemory.Allocate((long)elementCount * sizeof(float), (this, elementCount, zeroInitialize),
                static state => state.Item1.AllocateBufferCore(state.Item2, state.Item3));
        if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest)
            return BufferAllocationDiagnostics.Observe("WebGPU", (long)elementCount * sizeof(float), (this, elementCount, zeroInitialize),
                static state => state.Item1.AllocateBufferCore(state.Item2, state.Item3));
        ThrowIfNotInitialized();
        // Issue #285: per-allocation cap check.
        GpuBufferSizeGuard.EnsureFits("WebGPU", (long)elementCount * sizeof(float), MaxBufferAllocBytes, DeviceName);
        InferenceWorkspaceDemandScope.BeforeAllocation(this, elementCount);

        var buffer = WebGpuBuffer.Rent(elementCount, this, out bool fromPool);
        if (fromPool && zeroInitialize)
        {
            // A queued device clear, not Fill: Fill waits for its dispatch, and a browser's single .NET thread cannot
            // block on the JavaScript promise that wait depends on (SharedDummyBuffer reaches this through AllocateBuffer(1)).
            buffer.ClearOnDevice(elementCount);
        }
        return buffer;
    }

    /// <summary>
    /// Allocates a GPU buffer and uploads data.
    /// </summary>
    /// <param name="data">Data to upload.</param>
    /// <returns>A new GPU buffer containing the data.</returns>
    public IGpuBuffer AllocateBuffer([ReadOnlyOperand] float[] data)
    {
        if (data is not null && ModelGpuMemory.For(this) is { } modelMemory)
        {
            using var admission = modelMemory.Begin(BufferAllocationDiagnostics.Primitive32Bytes(data));
            return admission.Complete(AllocateBuffer(data));
        }
        if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest && data is not null)
        {
            using var request = BufferAllocationDiagnostics.Begin("WebGPU", (long)data.Length * sizeof(float));
            return request.Complete(AllocateBuffer(data));
        }
        ThrowIfNotInitialized();
        if (data is null) throw new ArgumentNullException(nameof(data));
        // Issue #285: per-allocation cap check.
        GpuBufferSizeGuard.EnsureFits("WebGPU", (long)data.Length * sizeof(float), MaxBufferAllocBytes, DeviceName);
        InferenceWorkspaceDemandScope.BeforeAllocation(this, data.Length);

        var buffer = WebGpuBuffer.Rent(data.Length, this, out _);
        buffer.CopyFrom(data);
        GpuLaunchProbe.OnUpload(data, sizeof(float), GpuBackendType.WebGpu);
        return buffer;
    }

    #region Element-wise Operations

    /// <summary>
    /// Element-wise addition: C = A + B
    /// </summary>
    public async Task AddAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        await DispatchBinaryOpAsync("add", A, B, C, size);
    }

    /// <summary>
    /// Element-wise subtraction: C = A - B
    /// </summary>
    public async Task SubAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        await DispatchBinaryOpAsync("sub", A, B, C, size);
    }

    /// <summary>
    /// Element-wise multiplication: C = A * B
    /// </summary>
    public async Task MulAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        await DispatchBinaryOpAsync("mul", A, B, C, size);
    }

    /// <summary>
    /// Element-wise division: C = A / B
    /// </summary>
    public async Task DivAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        await DispatchBinaryOpAsync("div", A, B, C, size);
    }

    /// <summary>
    /// Element-wise maximum: C = max(A, B)
    /// </summary>
    public async Task MaximumAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        await DispatchBinaryOpAsync("maximum", A, B, C, size);
    }

    /// <summary>
    /// Element-wise minimum: C = min(A, B)
    /// </summary>
    public async Task MinimumAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        await DispatchBinaryOpAsync("minimum", A, B, C, size);
    }

    private Task DispatchBinaryOpAsync(string kernelName, IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        => DispatchBinaryOpAsync("ElementWise", WebGpuKernels.ElementWiseSource, kernelName, A, B, C, size);

    /// <summary>An element-wise C = f(A, B) entry point of <paramref name="source"/>, a module with ElementWiseSource's
    /// bindings (A, B, C, then a uniform holding the size).</summary>
    private async Task DispatchBinaryOpAsync(string moduleName, string source, string kernelName, IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        ThrowIfNotInitialized();

        var aBuffer = (WebGpuBuffer)A;
        var bBuffer = (WebGpuBuffer)B;
        var cBuffer = (WebGpuBuffer)C;

        var pipelineId = await GetOrCreatePipelineAsync(moduleName, source, kernelName);

        // Create uniform buffer for params
        var paramsData = new float[] { BitConverter.Int32BitsToSingle(size), 0, 0, 0 };
        using var uniformBuffer = new WebGpuBuffer(paramsData, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);

        using var bindGroup = new WebGpuBindGroup(pipelineId, aBuffer, bBuffer, cBuffer);

        var (workgroups, _) = _device.CalculateWorkgroups1D(size);
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, workgroups, 1, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    #endregion

    #region Scalar Operations

    /// <summary>
    /// Scalar addition: B = A + scalar
    /// </summary>
    public async Task AddScalarAsync(IGpuBuffer A, IGpuBuffer B, float scalar, int size)
    {
        await DispatchScalarOpAsync("add_scalar", A, B, scalar, size);
    }

    /// <summary>
    /// Scalar multiplication: B = A * scalar
    /// </summary>
    public async Task ScaleAsync(IGpuBuffer A, IGpuBuffer B, float scalar, int size)
    {
        await DispatchScalarOpAsync("mul_scalar", A, B, scalar, size);
    }

    /// <summary>
    /// Power operation: B = A ^ scalar
    /// </summary>
    public async Task PowerAsync(IGpuBuffer A, IGpuBuffer B, float scalar, int size)
    {
        await DispatchScalarOpAsync("pow_scalar", A, B, scalar, size);
    }

    private async Task DispatchScalarOpAsync(string kernelName, IGpuBuffer A, IGpuBuffer B, float scalar, int size)
    {
        ThrowIfNotInitialized();

        var aBuffer = (WebGpuBuffer)A;
        var bBuffer = (WebGpuBuffer)B;

        var pipelineId = await GetOrCreatePipelineAsync("ScalarOps", WebGpuKernels.ScalarOpsSource, kernelName);

        // Pack size and scalar into uniform buffer
        var paramsData = new float[] { BitConverter.Int32BitsToSingle(size), scalar, 0, 0 };
        using var uniformBuffer = new WebGpuBuffer(paramsData, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);

        using var bindGroup = new WebGpuBindGroup(pipelineId, aBuffer, bBuffer);

        var (workgroups, _) = _device.CalculateWorkgroups1D(size);
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, workgroups, 1, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    /// <summary>
    /// Strided gather via WGSL compute shader: dst[i] = src[offset + i * stride].
    /// </summary>
    public async Task StridedGatherAsync(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count)
    {
        await DispatchStridedOpAsync("strided_gather", src, dst, offset, stride, count);
    }

    /// <summary>
    /// Strided scatter via WGSL compute shader: dst[offset + i * stride] = src[i].
    /// </summary>
    public async Task StridedScatterAsync(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count)
    {
        await DispatchStridedOpAsync("strided_scatter", src, dst, offset, stride, count);
    }

    private async Task DispatchStridedOpAsync(string kernelName, IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count)
    {
        ThrowIfNotInitialized();
        if (count <= 0) return;
        if (offset < 0) throw new ArgumentOutOfRangeException(nameof(offset), "Offset must be non-negative for u32 shader encoding.");
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride), "Stride must be positive for u32 shader encoding.");

        var srcBuffer = (WebGpuBuffer)src;
        var dstBuffer = (WebGpuBuffer)dst;

        var pipelineId = await GetOrCreatePipelineAsync("StridedOps", WebGpuKernels.StridedOpsSource, kernelName);

        // StridedParams: { offset: u32, stride: u32, count: u32, _pad: u32 }
        var paramsData = new float[]
        {
            BitConverter.Int32BitsToSingle(offset),
            BitConverter.Int32BitsToSingle(stride),
            BitConverter.Int32BitsToSingle(count),
            0f // padding to 16-byte alignment
        };
        using var uniformBuffer = new WebGpuBuffer(paramsData, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);

        using var bindGroup = new WebGpuBindGroup(pipelineId, srcBuffer, dstBuffer);

        var (workgroups, _) = _device.CalculateWorkgroups1D(count);
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, workgroups, 1, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    #endregion

    #region Unary Operations

    /// <summary>
    /// Square root: B = sqrt(A)
    /// </summary>
    public async Task SqrtAsync(IGpuBuffer A, IGpuBuffer B, int size)
    {
        await DispatchUnaryOpAsync("sqrt_op", A, B, size);
    }

    /// <summary>
    /// Exponential: B = exp(A)
    /// </summary>
    public async Task ExpAsync(IGpuBuffer A, IGpuBuffer B, int size)
    {
        await DispatchUnaryOpAsync("exp_op", A, B, size);
    }

    /// <summary>
    /// Natural logarithm: B = log(A)
    /// </summary>
    public async Task LogAsync(IGpuBuffer A, IGpuBuffer B, int size)
    {
        await DispatchUnaryOpAsync("log_op", A, B, size);
    }

    /// <summary>
    /// Absolute value: B = abs(A)
    /// </summary>
    public async Task AbsAsync(IGpuBuffer A, IGpuBuffer B, int size)
    {
        await DispatchUnaryOpAsync("abs_op", A, B, size);
    }

    /// <summary>
    /// Negation: B = -A
    /// </summary>
    public async Task NegAsync(IGpuBuffer A, IGpuBuffer B, int size)
    {
        await DispatchUnaryOpAsync("neg_op", A, B, size);
    }

    /// <summary>
    /// Sign: B = sign(A)
    /// </summary>
    public async Task SignAsync(IGpuBuffer A, IGpuBuffer B, int size)
    {
        await DispatchUnaryOpAsync("sign_op", A, B, size);
    }

    /// <summary>
    /// Square: B = A * A
    /// </summary>
    public async Task SquareAsync(IGpuBuffer A, IGpuBuffer B, int size)
    {
        await DispatchUnaryOpAsync("square_op", A, B, size);
    }

    private async Task DispatchUnaryOpAsync(string kernelName, IGpuBuffer A, IGpuBuffer B, int size)
    {
        ThrowIfNotInitialized();

        var aBuffer = (WebGpuBuffer)A;
        var bBuffer = (WebGpuBuffer)B;

        var pipelineId = await GetOrCreatePipelineAsync("UnaryMath", WebGpuKernels.UnaryMathSource, kernelName);

        var paramsData = new float[] { BitConverter.Int32BitsToSingle(size), 0, 0, 0 };
        using var uniformBuffer = new WebGpuBuffer(paramsData, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);

        using var bindGroup = new WebGpuBindGroup(pipelineId, aBuffer, bBuffer);

        var (workgroups, _) = _device.CalculateWorkgroups1D(size);
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, workgroups, 1, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    #endregion

    #region Activation Functions

    /// <summary>
    /// ReLU activation: B = max(0, A)
    /// </summary>
    public async Task ReLUAsync(IGpuBuffer A, IGpuBuffer B, int size)
    {
        await DispatchActivationAsync("relu", A, B, size, 0);
    }

    /// <summary>
    /// Leaky ReLU activation: B = A > 0 ? A : alpha * A
    /// </summary>
    public async Task LeakyReLUAsync(IGpuBuffer A, IGpuBuffer B, int size, float alpha = 0.01f)
    {
        await DispatchActivationAsync("leaky_relu", A, B, size, alpha);
    }

    /// <summary>
    /// Sigmoid activation: B = 1 / (1 + exp(-A))
    /// </summary>
    public async Task SigmoidAsync(IGpuBuffer A, IGpuBuffer B, int size)
    {
        await DispatchActivationAsync("sigmoid", A, B, size, 0);
    }

    /// <summary>
    /// Tanh activation: B = tanh(A)
    /// </summary>
    public async Task TanhAsync(IGpuBuffer A, IGpuBuffer B, int size)
    {
        ThrowIfNotInitialized();

        var aBuffer = (WebGpuBuffer)A;
        var bBuffer = (WebGpuBuffer)B;

        var pipelineId = await GetOrCreatePipelineAsync("Trig", WebGpuKernels.TrigSource, "tanh_op");

        var paramsData = new float[] { BitConverter.Int32BitsToSingle(size), 0, 0, 0 };
        using var uniformBuffer = new WebGpuBuffer(paramsData, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);

        using var bindGroup = new WebGpuBindGroup(pipelineId, aBuffer, bBuffer);

        var (workgroups, _) = _device.CalculateWorkgroups1D(size);
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, workgroups, 1, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    /// <summary>
    /// GELU activation: B = 0.5 * A * (1 + tanh(sqrt(2/pi) * (A + 0.044715 * A^3)))
    /// </summary>
    public async Task GeLUAsync(IGpuBuffer A, IGpuBuffer B, int size)
    {
        await DispatchActivationAsync("gelu_op", A, B, size, 0);
    }

    /// <summary>
    /// Swish/SiLU activation: B = A * sigmoid(A)
    /// </summary>
    public async Task SwishAsync(IGpuBuffer A, IGpuBuffer B, int size)
    {
        await DispatchActivationAsync("swish", A, B, size, 0);
    }

    /// <summary>
    /// ELU activation: B = A > 0 ? A : alpha * (exp(A) - 1)
    /// </summary>
    public async Task ELUAsync(IGpuBuffer A, IGpuBuffer B, int size, float alpha = 1.0f)
    {
        await DispatchActivationAsync("elu", A, B, size, alpha);
    }

    /// <summary>
    /// Softplus activation: B = log(1 + exp(A))
    /// </summary>
    public async Task SoftplusAsync(IGpuBuffer A, IGpuBuffer B, int size)
    {
        await DispatchActivationAsync("softplus", A, B, size, 0);
    }

    /// <summary>
    /// Mish activation: B = A * tanh(softplus(A))
    /// </summary>
    public async Task MishAsync(IGpuBuffer A, IGpuBuffer B, int size)
    {
        await DispatchActivationAsync("mish", A, B, size, 0);
    }

    private async Task DispatchActivationAsync(string kernelName, IGpuBuffer A, IGpuBuffer B, int size, float alpha, float beta = 0f)
    {
        ThrowIfNotInitialized();

        var aBuffer = (WebGpuBuffer)A;
        var bBuffer = (WebGpuBuffer)B;

        var pipelineId = await GetOrCreatePipelineAsync("Activation", WebGpuKernels.ActivationSource, kernelName);

        var paramsData = new float[] { BitConverter.Int32BitsToSingle(size), alpha, beta, 0 };
        using var uniformBuffer = new WebGpuBuffer(paramsData, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);

        using var bindGroup = new WebGpuBindGroup(pipelineId, aBuffer, bBuffer);

        var (workgroups, _) = _device.CalculateWorkgroups1D(size);
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, workgroups, 1, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    #endregion

    #region Reduction Operations

    /// <summary>
    /// Sum reduction: returns sum of all elements.
    /// </summary>
    public async Task<float> SumAsync(IGpuBuffer A, int size)
    {
        return await ReduceAsync("sum_reduce", A, size, 0);
    }

    /// <summary>
    /// Max reduction: returns maximum element.
    /// </summary>
    public async Task<float> MaxAsync(IGpuBuffer A, int size)
    {
        return await ReduceAsync("max_reduce", A, size, float.NegativeInfinity);
    }

    /// <summary>
    /// Min reduction: returns minimum element.
    /// </summary>
    public async Task<float> MinAsync(IGpuBuffer A, int size)
    {
        return await ReduceAsync("min_reduce", A, size, float.PositiveInfinity);
    }

    private async Task<float> ReduceAsync(string kernelName, IGpuBuffer A, int size, float identity)
    {
        ThrowIfNotInitialized();

        var pipelineId = await GetOrCreatePipelineAsync("Reduction", WebGpuKernels.ReductionSource, kernelName);
        var paramsData = new float[] { BitConverter.Int32BitsToSingle(size), 0, 0, 0 };
        using var uniformBuffer = new WebGpuBuffer(paramsData, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        return await ReducePassAsync(pipelineId, (WebGpuBuffer)A, size, uniformBuffer, paramsData);
    }

    // One pass reduces `remaining` values of `source` to one partial per workgroup, and the next pass reduces those
    // partials, until one value is left. Every pass once read the FIRST pass's partials, so a reduction needing three
    // passes (more than 65,536 elements) reduced only that buffer's first few entries and returned a wrong sum,
    // maximum or minimum. Each pass owns its partials for as long as the passes after it run (four passes cover 2^32).
    private static async Task<float> ReducePassAsync(
        int pipelineId, WebGpuBuffer source, int remaining, WebGpuBuffer uniformBuffer, float[] paramsData)
    {
        const int workgroupSize = 256;
        int numWorkgroups = (remaining + workgroupSize - 1) / workgroupSize;

        using var partials = new WebGpuBuffer(numWorkgroups);
        paramsData[0] = BitConverter.Int32BitsToSingle(remaining);
        uniformBuffer.CopyFrom(paramsData);
        using (var bindGroup = new WebGpuBindGroup(pipelineId, source, partials))
        {
            await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, numWorkgroups, 1, 1);
            await WebGpuNativeBindings.SubmitAndWaitAsync();
        }

        if (numWorkgroups > 1)
            return await ReducePassAsync(pipelineId, partials, numWorkgroups, uniformBuffer, paramsData);

        // A host read like DownloadBuffer: counted, so the readback probe sees reductions too.
        GpuLaunchProbe.OnReadback((long)partials.Size * sizeof(float), GpuBackendType.WebGpu);
        var finalResult = await partials.DownloadAsync();
        return finalResult[0];
    }

    #endregion

    #region Matrix Operations

    /// <summary>
    /// C = A · Bᵀ where B is stored row-major as [N, K]. Uses the
    /// dedicated <c>gemm_transposed_simple</c> WGSL kernel so the
    /// transpose copy is skipped.
    /// </summary>
    public async Task MatMulTransposedAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
    {
        ThrowIfNotInitialized();
        var aBuffer = (WebGpuBuffer)A;
        var bBuffer = (WebGpuBuffer)B;
        var cBuffer = (WebGpuBuffer)C;
        var pipelineId = await GetOrCreatePipelineAsync("MatMulTransposed", WebGpuKernels.MatMulSource, "gemm_transposed_simple");
        var paramsData = new float[]
        {
            BitConverter.Int32BitsToSingle(M),
            BitConverter.Int32BitsToSingle(N),
            BitConverter.Int32BitsToSingle(K),
            alpha,
            beta, 0, 0, 0
        };
        using var uniformBuffer = new WebGpuBuffer(paramsData, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        using var bindGroup = new WebGpuBindGroup(pipelineId, aBuffer, bBuffer, cBuffer);
        // One invocation per output. Past 65,535 workgroups the dispatch folds onto a 2-D grid (WebGpuDispatchFold),
        // so the bound is the element count as an int.
        long total = (long)M * N;
        if (total <= 0 || total > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(M), $"MatMulTransposedAsync: M*N = {total} must be in 1 .. {int.MaxValue}.");
        var (wg, _) = _device.CalculateWorkgroups1D((int)total);
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, wg, 1, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    /// <summary>
    /// C[M,N] = Aᵀ·B where A is stored row-major as [K, M] and B as [K, N] (contraction over the leading dim).
    /// The left-operand-transposed companion to <see cref="MatMulTransposedAsync"/>, used for the FP16 matmul
    /// backward's gradB = Aᵀ·gradC term — no materialized transpose (A's index pattern is A[k*M + row]).
    /// </summary>
    public async Task MatMulLhsTransposedAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
    {
        ThrowIfNotInitialized();
        var aBuffer = (WebGpuBuffer)A;
        var bBuffer = (WebGpuBuffer)B;
        var cBuffer = (WebGpuBuffer)C;
        var pipelineId = await GetOrCreatePipelineAsync("MatMulLhsTransposed", WebGpuKernels.MatMulSource, "gemm_lhs_transposed_simple");
        var paramsData = new float[]
        {
            BitConverter.Int32BitsToSingle(M),
            BitConverter.Int32BitsToSingle(N),
            BitConverter.Int32BitsToSingle(K),
            alpha,
            beta, 0, 0, 0
        };
        using var uniformBuffer = new WebGpuBuffer(paramsData, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        using var bindGroup = new WebGpuBindGroup(pipelineId, aBuffer, bBuffer, cBuffer);
        long total = (long)M * N;   // past 65,535 workgroups the dispatch folds (WebGpuDispatchFold)
        if (total <= 0 || total > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(M), $"MatMulLhsTransposedAsync: M*N = {total} must be in 1 .. {int.MaxValue}.");
        var (wg, _) = _device.CalculateWorkgroups1D((int)total);
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, wg, 1, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    public async Task GemmAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
    {
        ThrowIfNotInitialized();

        var aBuffer = (WebGpuBuffer)A;
        var bBuffer = (WebGpuBuffer)B;
        var cBuffer = (WebGpuBuffer)C;

        string kernelName = (M * N) > 256 ? "gemm" : "gemm_simple";
        var pipelineId = await GetOrCreatePipelineAsync("MatMul", WebGpuKernels.MatMulSource, kernelName);

        // Pack matrix dimensions into uniform buffer
        var paramsData = new float[]
        {
            BitConverter.Int32BitsToSingle(M),
            BitConverter.Int32BitsToSingle(N),
            BitConverter.Int32BitsToSingle(K),
            alpha,
            beta, 0, 0, 0
        };
        using var uniformBuffer = new WebGpuBuffer(paramsData, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);

        using var bindGroup = new WebGpuBindGroup(pipelineId, aBuffer, bBuffer, cBuffer);

        int workgroupsX, workgroupsY;
        if (kernelName == "gemm")
        {
            // Tiled GEMM uses 16x16 workgroups
            workgroupsX = (N + 15) / 16;
            workgroupsY = (M + 15) / 16;
        }
        else
        {
            // Simple GEMM uses 1D dispatch
            var (wg, _) = _device.CalculateWorkgroups1D(M * N);
            workgroupsX = wg;
            workgroupsY = 1;
        }

        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, workgroupsX, workgroupsY, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    /// <summary>
    /// Matrix transpose.
    /// </summary>
    public async Task TransposeAsync(IGpuBuffer input, IGpuBuffer output, int rows, int cols)
    {
        ThrowIfNotInitialized();

        var inputBuffer = (WebGpuBuffer)input;
        var outputBuffer = (WebGpuBuffer)output;

        string kernelName = (rows * cols) > 256 ? "transpose" : "transpose_simple";
        var pipelineId = await GetOrCreatePipelineAsync("Transpose", WebGpuKernels.TransposeSource, kernelName);

        var paramsData = new float[]
        {
            BitConverter.Int32BitsToSingle(rows),
            BitConverter.Int32BitsToSingle(cols),
            0, 0
        };
        using var uniformBuffer = new WebGpuBuffer(paramsData, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);

        using var bindGroup = new WebGpuBindGroup(pipelineId, inputBuffer, outputBuffer);

        int workgroupsX, workgroupsY;
        if (kernelName == "transpose")
        {
            workgroupsX = (cols + 15) / 16;
            workgroupsY = (rows + 15) / 16;
        }
        else
        {
            var (wg, _) = _device.CalculateWorkgroups1D(rows * cols);
            workgroupsX = wg;
            workgroupsY = 1;
        }

        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, workgroupsX, workgroupsY, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    #endregion

    #region Softmax and Normalization

    /// <summary>
    /// Softmax: output = exp(input - max) / sum(exp(input - max))
    /// </summary>
    public async Task SoftmaxAsync(IGpuBuffer input, IGpuBuffer output, int batchSize, int classCount)
    {
        ThrowIfNotInitialized();

        var inputBuffer = (WebGpuBuffer)input;
        var outputBuffer = (WebGpuBuffer)output;

        var pipelineId = await GetOrCreatePipelineAsync("Softmax", WebGpuKernels.SoftmaxSource, "softmax");

        var paramsData = new float[]
        {
            BitConverter.Int32BitsToSingle(batchSize),
            BitConverter.Int32BitsToSingle(classCount),
            0, 0
        };
        using var uniformBuffer = new WebGpuBuffer(paramsData, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);

        using var bindGroup = new WebGpuBindGroup(pipelineId, inputBuffer, outputBuffer);

        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, RowGridX(batchSize), RowGridY(batchSize), 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    /// <summary>
    /// Layer normalization.
    /// </summary>
    public async Task LayerNormAsync(IGpuBuffer input, IGpuBuffer gamma, IGpuBuffer beta, IGpuBuffer output, int batchSize, int featureSize, float epsilon = 1e-5f)
    {
        ThrowIfNotInitialized();

        var inputBuffer = (WebGpuBuffer)input;
        var gammaBuffer = (WebGpuBuffer)gamma;
        var betaBuffer = (WebGpuBuffer)beta;
        var outputBuffer = (WebGpuBuffer)output;

        var pipelineId = await GetOrCreatePipelineAsync("LayerNorm", WebGpuKernels.LayerNormSource, "layer_norm");

        var paramsData = new float[]
        {
            BitConverter.Int32BitsToSingle(batchSize),
            BitConverter.Int32BitsToSingle(featureSize),
            epsilon, 0
        };
        using var uniformBuffer = new WebGpuBuffer(paramsData, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);

        using var bindGroup = new WebGpuBindGroup(pipelineId, inputBuffer, gammaBuffer, betaBuffer, outputBuffer);

        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, RowGridX(batchSize), RowGridY(batchSize), 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    #endregion

    #region Generalized GPU Dispatch Helpers

    private static float[] MakeUniform1(int size) =>
        new float[] { BitConverter.Int32BitsToSingle(size), 0, 0, 0 };

    private static float[] MakeUniform2(int size, float p1) =>
        new float[] { BitConverter.Int32BitsToSingle(size), p1, 0, 0 };

    private static float[] MakeUniform3(int size, float p1, float p2) =>
        new float[] { BitConverter.Int32BitsToSingle(size), p1, p2, 0 };

    private static float[] MakeUniform4(int size, float p1, float p2, float p3) =>
        new float[] { BitConverter.Int32BitsToSingle(size), p1, p2, p3 };

    private static float[] MakeUniformInts2(int a, int b) =>
        new float[] { BitConverter.Int32BitsToSingle(a), BitConverter.Int32BitsToSingle(b), 0, 0 };

    internal static float[] MakeOptimizerUniforms(int size, float lr, float beta1, float beta2,
        float epsilon, float weightDecay, int t, float extra = 0) =>
        new float[]
        {
            BitConverter.Int32BitsToSingle(size), lr, beta1, beta2, epsilon, weightDecay,
            BitConverter.Int32BitsToSingle(t), extra,
            0, 0, 0, 0
        };

    internal async Task Dispatch1BufferAsync(string moduleName, string source, string kernelName,
        IGpuBuffer a, float[] uniformParams, int workSize)
    {
        ThrowIfNotInitialized();
        var aBuffer = (WebGpuBuffer)a;
        var pipelineId = await GetOrCreatePipelineAsync(moduleName, source, kernelName);
        using var uniformBuffer = new WebGpuBuffer(uniformParams, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        using var bindGroup = new WebGpuBindGroup(pipelineId, aBuffer);
        var (workgroups, _) = _device.CalculateWorkgroups1D(workSize, WebGpuShaderModule.WorkgroupSizeX(moduleName, source, kernelName));
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(
            pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, workgroups, 1, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    internal async Task Dispatch2BufferAsync(string moduleName, string source, string kernelName,
        IGpuBuffer a, IGpuBuffer b, float[] uniformParams, int workSize)
    {
        ThrowIfNotInitialized();
        var aBuffer = (WebGpuBuffer)a;
        var bBuffer = (WebGpuBuffer)b;
        var pipelineId = await GetOrCreatePipelineAsync(moduleName, source, kernelName);
        using var uniformBuffer = new WebGpuBuffer(uniformParams, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        using var bindGroup = new WebGpuBindGroup(pipelineId, aBuffer, bBuffer);
        var (workgroups, _) = _device.CalculateWorkgroups1D(workSize, WebGpuShaderModule.WorkgroupSizeX(moduleName, source, kernelName));
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(
            pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, workgroups, 1, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    internal async Task Dispatch3BufferAsync(string moduleName, string source, string kernelName,
        IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, float[] uniformParams, int workSize)
    {
        ThrowIfNotInitialized();
        var aBuffer = (WebGpuBuffer)a;
        var bBuffer = (WebGpuBuffer)b;
        var cBuffer = (WebGpuBuffer)c;
        var pipelineId = await GetOrCreatePipelineAsync(moduleName, source, kernelName);
        using var uniformBuffer = new WebGpuBuffer(uniformParams, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        using var bindGroup = new WebGpuBindGroup(pipelineId, aBuffer, bBuffer, cBuffer);
        var (workgroups, _) = _device.CalculateWorkgroups1D(workSize, WebGpuShaderModule.WorkgroupSizeX(moduleName, source, kernelName));
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(
            pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, workgroups, 1, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    internal async Task Dispatch4BufferAsync(string moduleName, string source, string kernelName,
        IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, IGpuBuffer d, float[] uniformParams, int workSize)
    {
        ThrowIfNotInitialized();
        var aBuffer = (WebGpuBuffer)a;
        var bBuffer = (WebGpuBuffer)b;
        var cBuffer = (WebGpuBuffer)c;
        var dBuffer = (WebGpuBuffer)d;
        var pipelineId = await GetOrCreatePipelineAsync(moduleName, source, kernelName);
        using var uniformBuffer = new WebGpuBuffer(uniformParams, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        using var bindGroup = new WebGpuBindGroup(pipelineId, aBuffer, bBuffer, cBuffer, dBuffer);
        var (workgroups, _) = _device.CalculateWorkgroups1D(workSize, WebGpuShaderModule.WorkgroupSizeX(moduleName, source, kernelName));
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(
            pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, workgroups, 1, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    internal async Task Dispatch5BufferAsync(string moduleName, string source, string kernelName,
        IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, IGpuBuffer d, IGpuBuffer e,
        float[] uniformParams, int workSize)
    {
        ThrowIfNotInitialized();
        var aBuffer = (WebGpuBuffer)a;
        var bBuffer = (WebGpuBuffer)b;
        var cBuffer = (WebGpuBuffer)c;
        var dBuffer = (WebGpuBuffer)d;
        var eBuffer = (WebGpuBuffer)e;
        var pipelineId = await GetOrCreatePipelineAsync(moduleName, source, kernelName);
        using var uniformBuffer = new WebGpuBuffer(uniformParams, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        using var bindGroup = new WebGpuBindGroup(pipelineId, aBuffer, bBuffer, cBuffer, dBuffer, eBuffer);
        var (workgroups, _) = _device.CalculateWorkgroups1D(workSize, WebGpuShaderModule.WorkgroupSizeX(moduleName, source, kernelName));
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(
            pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, workgroups, 1, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    internal async Task Dispatch6BufferAsync(string moduleName, string source, string kernelName,
        IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, IGpuBuffer d, IGpuBuffer e, IGpuBuffer f,
        float[] uniformParams, int workSize)
    {
        ThrowIfNotInitialized();
        var aBuffer = (WebGpuBuffer)a;
        var bBuffer = (WebGpuBuffer)b;
        var cBuffer = (WebGpuBuffer)c;
        var dBuffer = (WebGpuBuffer)d;
        var eBuffer = (WebGpuBuffer)e;
        var fBuffer = (WebGpuBuffer)f;
        var pipelineId = await GetOrCreatePipelineAsync(moduleName, source, kernelName);
        using var uniformBuffer = new WebGpuBuffer(uniformParams, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        using var bindGroup = new WebGpuBindGroup(pipelineId, aBuffer, bBuffer, cBuffer, dBuffer, eBuffer, fBuffer);
        var (workgroups, _) = _device.CalculateWorkgroups1D(workSize, WebGpuShaderModule.WorkgroupSizeX(moduleName, source, kernelName));
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(
            pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, workgroups, 1, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    internal async System.Threading.Tasks.Task DispatchNBufferAsync(string moduleName, string source, string kernelName,
        IGpuBuffer[] buffers, float[] uniformParams, int workSize)
    {
        ThrowIfNotInitialized();
        var wbufs = new WebGpuBuffer[buffers.Length];
        for (int i = 0; i < buffers.Length; i++) wbufs[i] = (WebGpuBuffer)buffers[i];
        var pipelineId = await GetOrCreatePipelineAsync(moduleName, source, kernelName);
        using var uniformBuffer = new WebGpuBuffer(uniformParams, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        using var bindGroup = new WebGpuBindGroup(pipelineId, wbufs);
        var (workgroups, _) = _device.CalculateWorkgroups1D(workSize, WebGpuShaderModule.WorkgroupSizeX(moduleName, source, kernelName));
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(
            pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, workgroups, 1, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    internal async Task Dispatch3Buffer2DAsync(string moduleName, string source, string kernelName,
        IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, float[] uniformParams, int workgroupsX, int workgroupsY)
    {
        ThrowIfNotInitialized();
        var aBuffer = (WebGpuBuffer)a;
        var bBuffer = (WebGpuBuffer)b;
        var cBuffer = (WebGpuBuffer)c;
        var pipelineId = await GetOrCreatePipelineAsync(moduleName, source, kernelName);
        using var uniformBuffer = new WebGpuBuffer(uniformParams, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        using var bindGroup = new WebGpuBindGroup(pipelineId, aBuffer, bBuffer, cBuffer);
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(
            pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, workgroupsX, workgroupsY, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    internal async Task Dispatch2Buffer3DAsync(string moduleName, string source, string kernelName,
        IGpuBuffer a, IGpuBuffer b, float[] uniformParams, int workgroupsX, int workgroupsY, int workgroupsZ)
    {
        ThrowIfNotInitialized();
        var aBuffer = (WebGpuBuffer)a;
        var bBuffer = (WebGpuBuffer)b;
        var pipelineId = await GetOrCreatePipelineAsync(moduleName, source, kernelName);
        using var uniformBuffer = new WebGpuBuffer(uniformParams, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        using var bindGroup = new WebGpuBindGroup(pipelineId, aBuffer, bBuffer);
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(
            pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, workgroupsX, workgroupsY, workgroupsZ);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    internal async Task Dispatch3Buffer3DAsync(string moduleName, string source, string kernelName,
        IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, float[] uniformParams, int workgroupsX, int workgroupsY, int workgroupsZ)
    {
        ThrowIfNotInitialized();
        var aBuffer = (WebGpuBuffer)a;
        var bBuffer = (WebGpuBuffer)b;
        var cBuffer = (WebGpuBuffer)c;
        var pipelineId = await GetOrCreatePipelineAsync(moduleName, source, kernelName);
        using var uniformBuffer = new WebGpuBuffer(uniformParams, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        using var bindGroup = new WebGpuBindGroup(pipelineId, aBuffer, bBuffer, cBuffer);
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(
            pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, workgroupsX, workgroupsY, workgroupsZ);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    internal async Task Dispatch4Buffer3DAsync(string moduleName, string source, string kernelName,
        IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, IGpuBuffer d, float[] uniformParams,
        int workgroupsX, int workgroupsY, int workgroupsZ)
    {
        ThrowIfNotInitialized();
        var aBuffer = (WebGpuBuffer)a;
        var bBuffer = (WebGpuBuffer)b;
        var cBuffer = (WebGpuBuffer)c;
        var dBuffer = (WebGpuBuffer)d;
        var pipelineId = await GetOrCreatePipelineAsync(moduleName, source, kernelName);
        using var uniformBuffer = new WebGpuBuffer(uniformParams, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        using var bindGroup = new WebGpuBindGroup(pipelineId, aBuffer, bBuffer, cBuffer, dBuffer);
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(
            pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, workgroupsX, workgroupsY, workgroupsZ);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    /// <summary>
    /// Packs DeformConvParams uniform (18 u32 fields + 2 padding, 20 floats / 80 bytes).
    /// </summary>
    internal static float[] MakeDeformConvUniforms(int batch, int inChannels, int outChannels,
        int inHeight, int inWidth, int outHeight, int outWidth,
        int kernelH, int kernelW, int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW, int groups, int deformGroups, int hasMask)
    {
        if (groups <= 0)
            throw new ArgumentOutOfRangeException(nameof(groups), "groups must be positive.");
        if (deformGroups <= 0)
            throw new ArgumentOutOfRangeException(nameof(deformGroups), "deformGroups must be positive.");
        if (inChannels % groups != 0)
            throw new ArgumentException($"inChannels ({inChannels}) must be divisible by groups ({groups}).");
        if (inChannels % deformGroups != 0)
            throw new ArgumentException($"inChannels ({inChannels}) must be divisible by deformGroups ({deformGroups}).");

        return new float[]
        {
            BitConverter.Int32BitsToSingle(batch),
            BitConverter.Int32BitsToSingle(inChannels),
            BitConverter.Int32BitsToSingle(outChannels),
            BitConverter.Int32BitsToSingle(inHeight),
            BitConverter.Int32BitsToSingle(inWidth),
            BitConverter.Int32BitsToSingle(outHeight),
            BitConverter.Int32BitsToSingle(outWidth),
            BitConverter.Int32BitsToSingle(kernelH),
            BitConverter.Int32BitsToSingle(kernelW),
            BitConverter.Int32BitsToSingle(strideH),
            BitConverter.Int32BitsToSingle(strideW),
            BitConverter.Int32BitsToSingle(padH),
            BitConverter.Int32BitsToSingle(padW),
            BitConverter.Int32BitsToSingle(dilationH),
            BitConverter.Int32BitsToSingle(dilationW),
            BitConverter.Int32BitsToSingle(groups),
            BitConverter.Int32BitsToSingle(deformGroups),
            BitConverter.Int32BitsToSingle(hasMask),
            0, 0 // padding to 20 floats (80 bytes)
        };
    }

    internal static float[] MakeConvUniforms(int batch, int inChannels, int outChannels,
        int inHeight, int inWidth, int outHeight, int outWidth,
        int kernelH, int kernelW, int strideH, int strideW, int padH, int padW,
        int dilationH = 1, int dilationW = 1)
    {
        return new float[]
        {
            BitConverter.Int32BitsToSingle(batch),
            BitConverter.Int32BitsToSingle(inChannels),
            BitConverter.Int32BitsToSingle(outChannels),
            BitConverter.Int32BitsToSingle(inHeight),
            BitConverter.Int32BitsToSingle(inWidth),
            BitConverter.Int32BitsToSingle(outHeight),
            BitConverter.Int32BitsToSingle(outWidth),
            BitConverter.Int32BitsToSingle(kernelH),
            BitConverter.Int32BitsToSingle(kernelW),
            BitConverter.Int32BitsToSingle(strideH),
            BitConverter.Int32BitsToSingle(strideW),
            BitConverter.Int32BitsToSingle(padH),
            BitConverter.Int32BitsToSingle(padW),
            BitConverter.Int32BitsToSingle(dilationH),
            BitConverter.Int32BitsToSingle(dilationW),
            0 // padding to 16 floats (64 bytes)
        };
    }

    /// <summary>
    /// Packs PoolParams uniform (12 u32 fields = 48 bytes).
    /// </summary>
    internal static float[] MakePoolUniforms(int batch, int channels,
        int inHeight, int inWidth, int outHeight, int outWidth,
        int kernelH, int kernelW, int strideH, int strideW, int padH, int padW)
    {
        return new float[]
        {
            BitConverter.Int32BitsToSingle(batch),
            BitConverter.Int32BitsToSingle(channels),
            BitConverter.Int32BitsToSingle(inHeight),
            BitConverter.Int32BitsToSingle(inWidth),
            BitConverter.Int32BitsToSingle(outHeight),
            BitConverter.Int32BitsToSingle(outWidth),
            BitConverter.Int32BitsToSingle(kernelH),
            BitConverter.Int32BitsToSingle(kernelW),
            BitConverter.Int32BitsToSingle(strideH),
            BitConverter.Int32BitsToSingle(strideW),
            BitConverter.Int32BitsToSingle(padH),
            BitConverter.Int32BitsToSingle(padW)
        };
    }

    /// <summary>
    /// Calculates workgroup counts for conv/pool 3D dispatch with @workgroup_size(8,8,1).
    /// </summary>
    internal static (int wgX, int wgY, int wgZ) CalcWorkgroups8x8(int width, int height, int depthSlices)
    {
        return ((width + 7) / 8, (height + 7) / 8, depthSlices);
    }

    #endregion

    #region Helper Methods

    private async Task<int> GetOrCreatePipelineAsync(string moduleName, string source, string entryPoint)
    {
        // Keyed on the source as well as the names: see WebGpuShaderModule.GetOrCreateModule.
        var key = $"{WebGpuShaderModule.SourceKey(moduleName, source)}::{entryPoint}";
        if (_pipelineCache.TryGetValue(key, out var pipelineId))
        {
            return pipelineId;
        }

        pipelineId = await _shaderLibrary.GetOrCreatePipelineAsync(moduleName, source, entryPoint);
        _pipelineCache[key] = pipelineId;
        return pipelineId;
    }

    private void ThrowIfNotInitialized()
    {
        if (_disposed)
        {
            throw new ObjectDisposedException(nameof(WebGpuBackend));
        }

        if (!_initialized)
        {
            throw new GpuCapabilityUnavailableException("WebGPU backend not initialized. Call InitializeAsync() first.");
        }
    }

    #endregion

    // Synchronous wrappers are defined in WebGpuBackend.GpuBackend.cs as part of IDirectGpuBackend implementation

    /// <summary>
    /// Disposes the WebGPU backend and releases resources.
    /// </summary>
    public void Dispose()
    {
        lock (_normPartialsLock)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            _sharedDummyBuffer?.Dispose();
            _sharedDummyBuffer = null;
            _residentUnusedOperand?.Dispose();
            _residentUnusedOperand = null;
            DisposeTunedKernelResources();

            // Dispose cached complex scratch buffers
            _normPartials?.Dispose();
            _normPartials = null;
            if (_complexScratch is not null)
            {
                foreach (var buf in _complexScratch) buf?.Dispose();
                _complexScratch = null;
            }

            _shaderLibrary.Dispose();
            _pipelineCache.Clear();
        }
    }

    public override string ToString()
    {
        return $"WebGpuBackend[Available={IsAvailable}, Device={DeviceName}]";
    }

    // --- Split-buffer native Complex<T> operations (WebGPU) ---
    // Composes from existing GPU primitives with cached scratch buffers.

    private readonly object _complexScratchLock = new();
    private IGpuBuffer[]? _complexScratch;
    private int _complexScratchSize;

    private void EnsureComplexScratch(int n)
    {
        if (_complexScratch is not null && _complexScratchSize >= n) return;
        if (_complexScratch is not null)
            foreach (var b in _complexScratch) b?.Dispose();
        _complexScratchSize = n;
        _complexScratch = new[] { AllocateBuffer(n), AllocateBuffer(n), AllocateBuffer(n), AllocateBuffer(n) };
    }

    public void InterleaveComplex(IGpuBuffer real, IGpuBuffer imag, IGpuBuffer interleaved, int n)
    {
        if (n <= 0) return;
        ValidateComplexLayoutBuffers(real, imag, interleaved, n, nameof(InterleaveComplex));
        DispatchNBufferAsync("Complex:InterleaveComplex", WebGpuAuditKernels.InterleaveComplex, "main",
            new IGpuBuffer[] { real, imag, interleaved },
            new float[] { BitConverter.Int32BitsToSingle(n) }, n).GetAwaiter().GetResult();
    }

    public void DeinterleaveComplex(IGpuBuffer interleaved, IGpuBuffer real, IGpuBuffer imag, int n)
    {
        if (n <= 0) return;
        ValidateComplexLayoutBuffers(real, imag, interleaved, n, nameof(DeinterleaveComplex));
        DispatchNBufferAsync("Complex:DeinterleaveComplex", WebGpuAuditKernels.DeinterleaveComplex, "main",
            new IGpuBuffer[] { interleaved, real, imag },
            new float[] { BitConverter.Int32BitsToSingle(n) }, n).GetAwaiter().GetResult();
    }

    private static void ValidateComplexLayoutBuffers(
        IGpuBuffer real, IGpuBuffer imag, IGpuBuffer interleaved, int n, string opName)
    {
        if (real is null) throw new ArgumentNullException(nameof(real));
        if (imag is null) throw new ArgumentNullException(nameof(imag));
        if (interleaved is null) throw new ArgumentNullException(nameof(interleaved));
        long requiredInterleaved = checked((long)n * 2);
        if (real.Size < n || imag.Size < n || interleaved.Size < requiredInterleaved)
            throw new ArgumentException(
                $"{opName}: n ({n}) requires real/imag buffers of at least {n} elements and an interleaved buffer of at least {requiredInterleaved} elements; sizes are real={real.Size}, imag={imag.Size}, interleaved={interleaved.Size}.");
    }

    public void SplitComplexMagnitude(IGpuBuffer iR, IGpuBuffer iI, IGpuBuffer o, int n) => ComplexMagnitude(iR, iI, o, n);
    public void SplitComplexPhase(IGpuBuffer iR, IGpuBuffer iI, IGpuBuffer o, int n) => ComplexPhase(iR, iI, o, n);
    public void SplitComplexFromPolar(IGpuBuffer m, IGpuBuffer p, IGpuBuffer oR, IGpuBuffer oI, int n) => PolarToComplex(m, p, oR, oI, n);

    public void SplitComplexTopK(IGpuBuffer inReal, IGpuBuffer inImag, IGpuBuffer outReal, IGpuBuffer outImag, int n, int k)
    {
        if (n <= 0 || k <= 0) return;
        k = Math.Min(k, n);
        Dispatch4BufferAsync("SplitComplexTopK", WebGpuKernels.SplitComplexTopKSource,
            "split_complex_topk", inReal, inImag, outReal, outImag,
            MakeUniformInts2(n, k), n).GetAwaiter().GetResult();
    }

    public void SoftmaxRows(IGpuBuffer input, IGpuBuffer output, int rows, int cols)
    {
        if (rows <= 0 || cols <= 0) return;
        Softmax(input, output, rows, cols);
    }

    // ─── HRR binding primitives (issue #248) ────────────────────────
    //
    // Native WGSL compute shaders — work stays on the GPU end-to-end.
    // Per-cell phases use the same 32-bit Murmur3 fmix and phase
    // construction as the CPU reference and every other GPU backend.

    private const string HrrModuleKey = "Hrr";

    public void SplitComplexUnitPhaseCodebook(
        IGpuBuffer outReal, IGpuBuffer outImag, int seed, int V, int D, bool kPsk, int k)
    {
        if (V < 0) throw new ArgumentOutOfRangeException(nameof(V), "V must be >= 0.");
        if (D < 0) throw new ArgumentOutOfRangeException(nameof(D), "D must be >= 0.");
        if (V == 0 || D == 0) return;
        long total = (long)V * D;
        if (total > int.MaxValue) throw new ArgumentException($"V*D = {total} exceeds int.MaxValue.");
        if (kPsk && k <= 0) throw new ArgumentOutOfRangeException(nameof(k));
        SplitComplexUnitPhaseCodebookAsync(outReal, outImag, seed, (int)total, V, D, kPsk, k).GetAwaiter().GetResult();
    }

    private async Task SplitComplexUnitPhaseCodebookAsync(
        IGpuBuffer outReal, IGpuBuffer outImag, int seed, int total, int V, int D, bool kPsk, int k)
    {
        var pipe = await GetOrCreatePipelineAsync(
            HrrModuleKey + ":UnitPhaseCodebook", WebGpuHrrKernels.UnitPhaseCodebook, "main");
        using var uniforms = new WebGpuBuffer(
            UniformInts(seed, V, D, kPsk ? 1 : 0, k, total),
            WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        using var bind = new WebGpuBindGroup(pipe, AsWgpu(outReal), AsWgpu(outImag));
        var (wg, _) = _device.CalculateWorkgroups1D(total, 256);
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(pipe, bind.BindGroupId, uniforms.BufferId, wg, 1, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    public void SplitComplexPhaseCoherenceDecode(
        IGpuBuffer codesReal, IGpuBuffer codesImag,
        IGpuBuffer queryReal, IGpuBuffer queryImag,
        IGpuBuffer outScores, int V, int D)
    {
        if (V < 0) throw new ArgumentOutOfRangeException(nameof(V), "V must be >= 0.");
        if (D < 0) throw new ArgumentOutOfRangeException(nameof(D), "D must be >= 0.");
        if (V == 0 || D == 0) return;
        SplitComplexPhaseCoherenceDecodeAsync(codesReal, codesImag, queryReal, queryImag, outScores, V, D).GetAwaiter().GetResult();
    }

    private async Task SplitComplexPhaseCoherenceDecodeAsync(
        IGpuBuffer codesReal, IGpuBuffer codesImag,
        IGpuBuffer queryReal, IGpuBuffer queryImag,
        IGpuBuffer outScores, int V, int D)
    {
        var pipe = await GetOrCreatePipelineAsync(
            HrrModuleKey + ":PhaseCoherenceDecode", WebGpuHrrKernels.PhaseCoherenceDecode, "main");
        using var uniforms = new WebGpuBuffer(
            UniformInts(V, D),
            WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        using var bind = new WebGpuBindGroup(pipe,
            AsWgpu(codesReal), AsWgpu(codesImag), AsWgpu(queryReal), AsWgpu(queryImag), AsWgpu(outScores));
        // Workgroup size in shader is 64 — matches dispatch calc below.
        var (wg, _) = _device.CalculateWorkgroups1D(V, 64);
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(pipe, bind.BindGroupId, uniforms.BufferId, wg, 1, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }

    public void SplitComplexHrrBindAccumulate(
        IGpuBuffer keyCodeReal, IGpuBuffer keyCodeImag,
        IGpuBuffer valPermCodeReal, IGpuBuffer valPermCodeImag,
        IGpuBuffer keyIds, IGpuBuffer valIds,
        IGpuBuffer memoryReal, IGpuBuffer memoryImag,
        int N, int D)
    {
        if (N < 0) throw new ArgumentOutOfRangeException(nameof(N), "N must be >= 0.");
        if (D < 0) throw new ArgumentOutOfRangeException(nameof(D), "D must be >= 0.");
        if (N == 0 || D == 0) return;
        // Validate capacities — the WGSL kernel reads keyIds[0..N) and
        // valIds[0..N) and reads/writes memory[0..D). An undersized
        // buffer would read/write past the GPU allocation.
        if (keyIds is null || valIds is null || memoryReal is null || memoryImag is null
            || keyCodeReal is null || keyCodeImag is null || valPermCodeReal is null || valPermCodeImag is null)
            throw new ArgumentNullException(nameof(keyIds),
                "All eight GPU buffers must be non-null for SplitComplexHrrBindAccumulate.");
        if (keyIds.Size < N || valIds.Size < N)
            throw new ArgumentException(
                $"keyIds/valIds must each hold at least N = {N} entries " +
                $"(got keyIds={keyIds.Size}, valIds={valIds.Size}). " +
                "Only the first N pairs are accumulated — undersized buffers would read past GPU memory.");
        if (memoryReal.Size < D || memoryImag.Size < D)
            throw new ArgumentException(
                $"Memory buffers must each hold at least D = {D} elements " +
                $"(got memoryReal={memoryReal.Size}, memoryImag={memoryImag.Size}).");
        if (keyCodeReal.Size < D || keyCodeImag.Size < D
            || valPermCodeReal.Size < D || valPermCodeImag.Size < D)
            throw new ArgumentException(
                $"Each codebook buffer must hold at least one full row of D = {D} elements.");
        SplitComplexHrrBindAccumulateAsync(
            keyCodeReal, keyCodeImag, valPermCodeReal, valPermCodeImag,
            keyIds, valIds, memoryReal, memoryImag, N, D).GetAwaiter().GetResult();
    }

    private async Task SplitComplexHrrBindAccumulateAsync(
        IGpuBuffer keyCodeReal, IGpuBuffer keyCodeImag,
        IGpuBuffer valPermCodeReal, IGpuBuffer valPermCodeImag,
        IGpuBuffer keyIds, IGpuBuffer valIds,
        IGpuBuffer memoryReal, IGpuBuffer memoryImag,
        int N, int D)
    {
        // Derive vocabulary sizes from codebook capacities so the
        // shader can reject out-of-range ids without reading past
        // allocated memory — mirrors the CPU path's range check in
        // NativeHRRBindAccumulate and the Vulkan shader guard.
        long nKeysL = keyCodeReal.Size / D;
        long nValsL = valPermCodeReal.Size / D;
        if (nKeysL <= 0 || nValsL <= 0)
            throw new ArgumentException(
                $"Codebook buffers must hold at least one full row of D = {D} elements.");
        if (nKeysL > int.MaxValue || nValsL > int.MaxValue)
            throw new ArgumentException("Codebook vocabulary size exceeds int.MaxValue.");
        var pipe = await GetOrCreatePipelineAsync(
            HrrModuleKey + ":HrrBindAccumulate", WebGpuHrrKernels.HrrBindAccumulate, "main");
        using var uniforms = new WebGpuBuffer(
            UniformInts(N, D, (int)nKeysL, (int)nValsL),
            WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        using var bind = new WebGpuBindGroup(pipe,
            AsWgpu(keyCodeReal), AsWgpu(keyCodeImag),
            AsWgpu(valPermCodeReal), AsWgpu(valPermCodeImag),
            AsWgpu(keyIds), AsWgpu(valIds),
            AsWgpu(memoryReal), AsWgpu(memoryImag));
        // Workgroup size in shader is 64 — one thread per output dimension.
        var (wg, _) = _device.CalculateWorkgroups1D(D, 64);
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(pipe, bind.BindGroupId, uniforms.BufferId, wg, 1, 1);
        await WebGpuNativeBindings.SubmitAndWaitAsync();
    }
}
#endif
