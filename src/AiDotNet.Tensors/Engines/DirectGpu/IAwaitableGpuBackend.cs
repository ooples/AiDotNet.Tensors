// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Threading.Tasks;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// A GPU backend whose operations complete through a task instead of blocking the caller: the sibling of
/// <see cref="IDirectGpuBackend"/>, for a device that cannot be waited on synchronously.
/// </summary>
/// <remarks>
/// <para>
/// WebGPU in a browser hands every submission's completion to the page's event loop. On single-threaded WebAssembly
/// that loop runs on the same thread as the caller, so a synchronous wait for the device can never finish. A backend
/// for such a device implements this interface and not <see cref="IDirectGpuBackend"/>: no caller can then reach a
/// blocking wait through it.
/// </para>
/// <para>
/// Each operation's task completes once the device has run it, so a buffer an operation wrote can be read, or passed
/// to the next operation, after awaiting it. Arguments mean what they mean on the matching
/// <see cref="IDirectGpuBackend"/> member.
/// </para>
/// </remarks>
public partial interface IAwaitableGpuBackend : IGpuDevice
{
    /// <summary>Reads a buffer's float elements back to the host.</summary>
    Task<float[]> DownloadBufferAsync(IGpuBuffer buffer);

    /// <summary>C = A + B, elementwise over <paramref name="size"/> elements.</summary>
    Task AddAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size);

    /// <summary>C = A - B, elementwise.</summary>
    Task SubtractAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size);

    /// <summary>C = A * B, elementwise.</summary>
    Task MultiplyAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size);

    /// <summary>C = A / B, elementwise.</summary>
    Task DivideAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size);

    /// <summary>B = exp(A).</summary>
    Task ExpAsync(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>B = log(A).</summary>
    Task LogAsync(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>B = sqrt(A).</summary>
    Task SqrtAsync(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>B = |A|.</summary>
    Task AbsAsync(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>B = -A.</summary>
    Task NegateAsync(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>B = max(A, 0).</summary>
    Task ReluAsync(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>B = 1 / (1 + exp(-A)).</summary>
    Task SigmoidAsync(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>B = tanh(A).</summary>
    Task TanhAsync(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>C = alpha * A[M,K] x B[K,N] + beta * C[M,N], row-major.</summary>
    Task GemmAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f);

    /// <summary>C = max(A, B), elementwise.</summary>
    Task MaximumAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size);

    /// <summary>C = min(A, B), elementwise.</summary>
    Task MinimumAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size);

    /// <summary>B = A + scalar.</summary>
    Task AddScalarAsync(IGpuBuffer A, IGpuBuffer B, float scalar, int size);

    /// <summary>B = A * scalar.</summary>
    Task ScaleAsync(IGpuBuffer A, IGpuBuffer B, float scalar, int size);

    /// <summary>B = A * A.</summary>
    Task SquareAsync(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>B = A * sigmoid(A).</summary>
    Task SwishAsync(IGpuBuffer A, IGpuBuffer B, int size);

    /// <summary>B = A when A &gt; 0, otherwise alpha * A.</summary>
    Task LeakyReluAsync(IGpuBuffer A, IGpuBuffer B, int size, float alpha);

    /// <summary>Row-wise softmax of a row-major [rows, columns] matrix.</summary>
    Task SoftmaxAsync(IGpuBuffer input, IGpuBuffer output, int rows, int columns);

    /// <summary>output[columns, rows] = input[rows, columns] transposed, row-major.</summary>
    Task TransposeAsync(IGpuBuffer input, IGpuBuffer output, int rows, int columns);

    /// <summary>The sum of the first <paramref name="size"/> floats.</summary>
    Task<float> SumAsync(IGpuBuffer A, int size);

    /// <summary>The largest of the first <paramref name="size"/> floats.</summary>
    Task<float> MaxAsync(IGpuBuffer A, int size);

    /// <summary>The smallest of the first <paramref name="size"/> floats.</summary>
    Task<float> MinAsync(IGpuBuffer A, int size);

    /// <summary>
    /// Whether the double-precision operations below run on this device. When false each of them throws
    /// <see cref="System.NotSupportedException"/>.
    /// </summary>
    bool SupportsFloat64 { get; }

    /// <summary>Writes <paramref name="data"/> into the start of a <see cref="GpuElementType.Float64"/> buffer.</summary>
    /// <remarks>An upload is queued, not waited on: the next operation on the device sees it.</remarks>
    void UploadFloat64(IGpuBuffer buffer, double[] data);

    /// <summary>Reads the first <paramref name="count"/> elements of a <see cref="GpuElementType.Float64"/> buffer.</summary>
    Task<double[]> DownloadFloat64Async(IGpuBuffer buffer, int count);

    /// <summary>output = a op b over <paramref name="size"/> doubles (see <see cref="IGpuFloat64Elementwise.BinaryFloat64"/>).</summary>
    Task BinaryFloat64Async(GpuFloat64BinaryOperation operation, IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size);

    /// <summary>output = f(a) over <paramref name="size"/> doubles (see <see cref="IGpuFloat64Elementwise.UnaryFloat64"/>).</summary>
    Task UnaryFloat64Async(GpuFloat64UnaryOperation operation, IGpuBuffer a, IGpuBuffer output, int size);

    /// <summary>output = a op scalar over <paramref name="size"/> doubles (see <see cref="IGpuFloat64Elementwise.ScalarFloat64"/>).</summary>
    Task ScalarFloat64Async(GpuFloat64BinaryOperation operation, IGpuBuffer a, double scalar, IGpuBuffer output, int size);

    /// <summary>The sum of the first <paramref name="size"/> doubles (see <see cref="IGpuFloat64Reductions.SumFloat64"/>).</summary>
    Task<double> SumFloat64Async(IGpuBuffer a, int size);

    /// <summary>The largest of the first <paramref name="size"/> doubles, NaN when one is NaN.</summary>
    Task<double> MaxFloat64Async(IGpuBuffer a, int size);

    /// <summary>The smallest of the first <paramref name="size"/> doubles, NaN when one is NaN.</summary>
    Task<double> MinFloat64Async(IGpuBuffer a, int size);

    /// <summary>The dot product of the first <paramref name="size"/> doubles of two buffers.</summary>
    Task<double> DotFloat64Async(IGpuBuffer a, IGpuBuffer b, int size);

    /// <summary>Row-major C[m, n] = A[m, k] x B[k, n] in doubles (see <see cref="IGpuFloat64MatrixMultiply.MatrixMultiplyFloat64"/>).</summary>
    Task MatrixMultiplyFloat64Async(IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, int m, int n, int k);
}
