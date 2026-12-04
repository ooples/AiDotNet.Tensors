// Copyright (c) CrowdTrainer LLC. All rights reserved.

#if NET7_0_OR_GREATER
using AiDotNet.Tensors.Helpers;
using System;
using System.Threading.Tasks;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

/// <summary>
/// WebGPU as an <see cref="IAwaitableGpuBackend"/>: every operation returns the task of its submission, so nothing
/// here blocks the calling thread. This is the WebGPU backend for a browser, where <see cref="WebGpuBackend"/> (the
/// synchronous <see cref="IDirectGpuBackend"/>) cannot be created.
/// </summary>
/// <remarks>
/// The kernels are <see cref="WebGpuBackend"/>'s own: this object holds a private instance of it and calls only its
/// task-returning members, never the synchronous ones, which wait on those tasks.
/// </remarks>
public sealed partial class WebGpuAwaitableBackend : IAwaitableGpuBackend
{
    private readonly WebGpuBackend _core = new(allowSynchronousUse: false);

    /// <summary>Starts the device. Returns false when WebGPU is not available here.</summary>
    public Task<bool> InitializeAsync() => _core.InitializeAsync();

    /// <inheritdoc/>
    public bool IsAvailable => _core.IsAvailable;

    /// <inheritdoc/>
    public string BackendName => _core.BackendName;

    /// <inheritdoc/>
    public TensorDevice DeviceType => _core.DeviceType;

    /// <inheritdoc/>
    public string DeviceName => _core.DeviceName;

    /// <inheritdoc/>
    public string DeviceVendor => _core.DeviceVendor;

    /// <inheritdoc/>
    public int ComputeUnits => _core.ComputeUnits;

    /// <inheritdoc/>
    public long GlobalMemoryBytes => _core.GlobalMemoryBytes;

    /// <inheritdoc/>
    public long LocalMemoryBytes => _core.LocalMemoryBytes;

    /// <inheritdoc/>
    public long MaxBufferAllocBytes => _core.MaxBufferAllocBytes;

    /// <inheritdoc/>
    public double TheoreticalGflops => _core.TheoreticalGflops;

    /// <inheritdoc/>
    public IGpuBuffer AllocateBuffer([ReadOnlyOperand] float[] data) => _core.AllocateBuffer(data);

    /// <inheritdoc/>
    public IGpuBuffer AllocateBuffer(int size) => _core.AllocateBuffer(size);

    /// <inheritdoc/>
    public bool SupportsElementType(GpuElementType type) => _core.SupportsElementType(type);

    /// <inheritdoc/>
    public IGpuBuffer AllocateBuffer(int size, GpuElementType type) => _core.AllocateBuffer(size, type);

    /// <inheritdoc/>
    public Task<float[]> DownloadBufferAsync(IGpuBuffer buffer) => _core.DownloadBufferAsync(buffer);

    /// <inheritdoc/>
    public Task AddAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => _core.AddAsync(A, B, C, size);

    /// <inheritdoc/>
    public Task SubtractAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => _core.SubAsync(A, B, C, size);

    /// <inheritdoc/>
    public Task MultiplyAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => _core.MulAsync(A, B, C, size);

    /// <inheritdoc/>
    public Task DivideAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => _core.DivAsync(A, B, C, size);

    /// <inheritdoc/>
    public Task ExpAsync(IGpuBuffer A, IGpuBuffer B, int size) => _core.ExpAsync(A, B, size);

    /// <inheritdoc/>
    public Task LogAsync(IGpuBuffer A, IGpuBuffer B, int size) => _core.LogAsync(A, B, size);

    /// <inheritdoc/>
    public Task SqrtAsync(IGpuBuffer A, IGpuBuffer B, int size) => _core.SqrtAsync(A, B, size);

    /// <inheritdoc/>
    public Task AbsAsync(IGpuBuffer A, IGpuBuffer B, int size) => _core.AbsAsync(A, B, size);

    /// <inheritdoc/>
    public Task NegateAsync(IGpuBuffer A, IGpuBuffer B, int size) => _core.NegAsync(A, B, size);

    /// <inheritdoc/>
    public Task ReluAsync(IGpuBuffer A, IGpuBuffer B, int size) => _core.ReLUAsync(A, B, size);

    /// <inheritdoc/>
    public Task SigmoidAsync(IGpuBuffer A, IGpuBuffer B, int size) => _core.SigmoidAsync(A, B, size);

    /// <inheritdoc/>
    public Task TanhAsync(IGpuBuffer A, IGpuBuffer B, int size) => _core.TanhAsync(A, B, size);

    /// <inheritdoc/>
    public Task GemmAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        => _core.GemmAsync(A, B, C, M, N, K, alpha, beta);

    /// <inheritdoc/>
    public Task MaximumAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => _core.MaximumAsync(A, B, C, size);

    /// <inheritdoc/>
    public Task MinimumAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => _core.MinimumAsync(A, B, C, size);

    /// <inheritdoc/>
    public Task AddScalarAsync(IGpuBuffer A, IGpuBuffer B, float scalar, int size) => _core.AddScalarAsync(A, B, scalar, size);

    /// <inheritdoc/>
    public Task ScaleAsync(IGpuBuffer A, IGpuBuffer B, float scalar, int size) => _core.ScaleAsync(A, B, scalar, size);

    /// <inheritdoc/>
    public Task SquareAsync(IGpuBuffer A, IGpuBuffer B, int size) => _core.SquareAsync(A, B, size);

    /// <inheritdoc/>
    public Task SwishAsync(IGpuBuffer A, IGpuBuffer B, int size) => _core.SwishAsync(A, B, size);

    /// <inheritdoc/>
    public Task LeakyReluAsync(IGpuBuffer A, IGpuBuffer B, int size, float alpha) => _core.LeakyReLUAsync(A, B, size, alpha);

    /// <inheritdoc/>
    public Task SoftmaxAsync(IGpuBuffer input, IGpuBuffer output, int rows, int columns) => _core.SoftmaxAsync(input, output, rows, columns);

    /// <inheritdoc/>
    public Task TransposeAsync(IGpuBuffer input, IGpuBuffer output, int rows, int columns) => _core.TransposeAsync(input, output, rows, columns);

    /// <inheritdoc/>
    public Task<float> SumAsync(IGpuBuffer A, int size) => _core.SumAsync(A, size);

    /// <inheritdoc/>
    public Task<float> MaxAsync(IGpuBuffer A, int size) => _core.MaxAsync(A, size);

    /// <inheritdoc/>
    public Task<float> MinAsync(IGpuBuffer A, int size) => _core.MinAsync(A, size);

    /// <inheritdoc/>
    /// <remarks>WGSL has no 64-bit float: the double kernels compute IEEE binary64 in integer arithmetic (#1807).</remarks>
    public bool SupportsFloat64 => _core.IsAvailable;

    /// <inheritdoc/>
    public void UploadFloat64(IGpuBuffer buffer, double[] data) => _core.UploadFloat64(buffer, data);

    /// <inheritdoc/>
    public Task<double[]> DownloadFloat64Async(IGpuBuffer buffer, int count) => _core.DownloadFloat64Async(buffer, count);

    /// <inheritdoc/>
    public Task BinaryFloat64Async(GpuFloat64BinaryOperation operation, IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size)
        => _core.BinaryFloat64Async(operation, a, b, output, size);

    /// <inheritdoc/>
    public Task UnaryFloat64Async(GpuFloat64UnaryOperation operation, IGpuBuffer a, IGpuBuffer output, int size)
        => _core.UnaryFloat64Async(operation, a, output, size);

    /// <inheritdoc/>
    public Task ScalarFloat64Async(GpuFloat64BinaryOperation operation, IGpuBuffer a, double scalar, IGpuBuffer output, int size)
        => _core.ScalarFloat64Async(operation, a, scalar, output, size);

    /// <inheritdoc/>
    public Task<double> SumFloat64Async(IGpuBuffer a, int size) => _core.SumFloat64Async(a, size);

    /// <inheritdoc/>
    public Task<double> MaxFloat64Async(IGpuBuffer a, int size) => _core.MaxFloat64Async(a, size);

    /// <inheritdoc/>
    public Task<double> MinFloat64Async(IGpuBuffer a, int size) => _core.MinFloat64Async(a, size);

    /// <inheritdoc/>
    public Task<double> DotFloat64Async(IGpuBuffer a, IGpuBuffer b, int size) => _core.DotFloat64Async(a, b, size);

    /// <inheritdoc/>
    public Task MatrixMultiplyFloat64Async(IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, int m, int n, int k)
        => _core.MatrixMultiplyFloat64Async(a, b, c, m, n, k);

    /// <inheritdoc/>
    public void Dispose() => _core.Dispose();
}
#endif
