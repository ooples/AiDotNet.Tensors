// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// An <see cref="IAsyncEngine"/> over an <see cref="IAwaitableGpuBackend"/>: each operation uploads its operands,
/// awaits the kernel and the read-back, and never blocks the calling thread.
/// </summary>
/// <remarks>
/// <para>
/// Float tensors, and double tensors on a backend that reports <see cref="IAwaitableGpuBackend.SupportsFloat64"/>
/// (WebGPU computes binary64 in integer arithmetic, #1807), run on the device when the operands have matching shape
/// (rank-2 operands for a matrix product or a transpose, a last-axis softmax). Everything else gives the same answer
/// through <see cref="CpuEngine"/>: other element types, operands that broadcast, an operation with no device kernel
/// for the element type, a backend that reports a capability gap, and any call made while a
/// <see cref="Autodiff.GradientTape{T}"/> or a graph trace is active on the calling thread. The tape is thread-local,
/// and an awaited continuation may resume on another thread, so a recorded operation must complete on the thread
/// that started it.
/// </para>
/// <para>
/// Doubles honour <see cref="DirectGpuEngine.StrictFp64Fallback"/>: when it is set they stay on the CPU, as on the
/// synchronous engine.
/// </para>
/// <para>Disposal releases the owned GPU backend. Operations routed entirely to the CPU, such as an unsupported
/// transpose type, can still complete. An operation that needs the disposed backend throws
/// <see cref="ObjectDisposedException"/>.</para>
/// </remarks>
public sealed partial class AwaitableGpuTensorEngine : IAsyncEngine, IDisposable
{
    private readonly IAwaitableGpuBackend _backend;
    private readonly bool _ownsBackend;
    private readonly CpuEngine _cpu = new();
    private int _disposed;

    /// <summary>Wraps <paramref name="backend"/>, which must already be initialized.</summary>
    /// <param name="backend">The device.</param>
    /// <param name="ownsBackend">Whether disposing this engine disposes the backend.</param>
    public AwaitableGpuTensorEngine(IAwaitableGpuBackend backend, bool ownsBackend = false)
    {
        _backend = backend ?? throw new ArgumentNullException(nameof(backend));
        if (!backend.IsAvailable)
            throw new ArgumentException("The backend is not initialized or not available.", nameof(backend));
        _ownsBackend = ownsBackend;
    }

    /// <summary>The device this engine runs on.</summary>
    public IAwaitableGpuBackend Backend => _backend;

    // ---- Binary ------------------------------------------------------------------------------------------------

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorAddAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
        => Binary(a, b, cancellationToken, (be, x, y, o, n) => be.AddAsync(x, y, o, n), GpuFloat64BinaryOperation.Add,
            () => _cpu.TensorAdd(a, b));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorSubtractAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
        => Binary(a, b, cancellationToken, (be, x, y, o, n) => be.SubtractAsync(x, y, o, n), GpuFloat64BinaryOperation.Subtract,
            () => _cpu.TensorSubtract(a, b));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorMultiplyAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
        => Binary(a, b, cancellationToken, (be, x, y, o, n) => be.MultiplyAsync(x, y, o, n), GpuFloat64BinaryOperation.Multiply,
            () => _cpu.TensorMultiply(a, b));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorDivideAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
        => Binary(a, b, cancellationToken, (be, x, y, o, n) => be.DivideAsync(x, y, o, n), GpuFloat64BinaryOperation.Divide,
            () => _cpu.TensorDivide(a, b));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorMaxAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
        => Binary(a, b, cancellationToken, (be, x, y, o, n) => be.MaximumAsync(x, y, o, n), null, () => _cpu.TensorMax(a, b));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorMinAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
        => Binary(a, b, cancellationToken, (be, x, y, o, n) => be.MinimumAsync(x, y, o, n), null, () => _cpu.TensorMin(a, b));

    // ---- Unary -------------------------------------------------------------------------------------------------

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorExpAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.ExpAsync(x, o, n), Float64Unary(GpuFloat64UnaryOperation.Exp),
            () => _cpu.TensorExp(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorLogAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.LogAsync(x, o, n), Float64Unary(GpuFloat64UnaryOperation.Log),
            () => _cpu.TensorLog(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorSqrtAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.SqrtAsync(x, o, n), Float64Unary(GpuFloat64UnaryOperation.Sqrt),
            () => _cpu.TensorSqrt(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorAbsAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.AbsAsync(x, o, n), Float64Unary(GpuFloat64UnaryOperation.Abs),
            () => _cpu.TensorAbs(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorNegateAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.NegateAsync(x, o, n), Float64Unary(GpuFloat64UnaryOperation.Negate),
            () => _cpu.TensorNegate(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> ReLUAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.ReluAsync(x, o, n), Float64Unary(GpuFloat64UnaryOperation.Relu),
            () => _cpu.ReLU(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> SigmoidAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.SigmoidAsync(x, o, n), Float64Unary(GpuFloat64UnaryOperation.Sigmoid),
            () => _cpu.Sigmoid(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TanhAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.TanhAsync(x, o, n), Float64Unary(GpuFloat64UnaryOperation.Tanh),
            () => _cpu.Tanh(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorSquareAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        // x * x in binary64 is the CPU's product exactly: one rounding of the same operands.
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.SquareAsync(x, o, n),
            (be, x, o, n) => be.BinaryFloat64Async(GpuFloat64BinaryOperation.Multiply, x, x, o, n),
            () => _cpu.TensorSquare(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> SwishAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.SwishAsync(x, o, n), null, () => _cpu.Swish(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> LeakyReLUAsync<T>(Tensor<T> tensor, T alpha, CancellationToken cancellationToken = default)
    {
        float slope = typeof(T) == typeof(float) ? (float)(object)alpha! : 0f;
        return Unary(tensor, cancellationToken, (be, x, o, n) => be.LeakyReluAsync(x, o, n, slope), null,
            () => _cpu.LeakyReLU(tensor, alpha));
    }

    // ---- Scalar ------------------------------------------------------------------------------------------------

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorAddScalarAsync<T>(Tensor<T> tensor, T scalar, CancellationToken cancellationToken = default)
        => Scalar(tensor, scalar, cancellationToken, (be, x, o, s, n) => be.AddScalarAsync(x, o, s, n), GpuFloat64BinaryOperation.Add,
            () => _cpu.TensorAddScalar(tensor, scalar));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorMultiplyScalarAsync<T>(Tensor<T> tensor, T scalar, CancellationToken cancellationToken = default)
        => Scalar(tensor, scalar, cancellationToken, (be, x, o, s, n) => be.ScaleAsync(x, o, s, n), GpuFloat64BinaryOperation.Multiply,
            () => _cpu.TensorMultiplyScalar(tensor, scalar));

    // ---- Shape-specific ----------------------------------------------------------------------------------------

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorMatMulAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        var left = a.Shape.ToArray();
        var right = b.Shape.ToArray();
        var kind = DeviceKind<T>();
        if (kind is null || left.Length != 2 || right.Length != 2
            || left[1] != right[0] || left[0] == 0 || left[1] == 0 || right[1] == 0
            // A product whose element count does not fit an int has no device buffer (m * n would wrap to a small
            // one, undersized for the kernel): the CPU engine answers for it, as for every other shape it owns.
            || (long)left[0] * right[1] > int.MaxValue)
            return Completed(() => _cpu.TensorMatMul(a, b));
        int m = left[0], n = right[1], k = left[1];
        return OnDevice(new[] { a, b }, m * n, new[] { m, n }, kind.Value,
            (be, inputs, output) => kind == GpuElementType.Float32
                ? be.GemmAsync(inputs[0], inputs[1], output, m, n, k)
                : be.MatrixMultiplyFloat64Async(inputs[0], inputs[1], output, m, n, k),
            () => _cpu.TensorMatMul(a, b));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorTransposeAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        var shape = tensor.Shape.ToArray();
        if (DeviceKind<T>() != GpuElementType.Float32 || shape.Length != 2 || tensor.Length == 0)
            return Completed(() => _cpu.TensorTranspose(tensor));
        int rows = shape[0], columns = shape[1];
        return OnDevice(new[] { tensor }, tensor.Length, new[] { columns, rows }, GpuElementType.Float32,
            (be, inputs, output) => be.TransposeAsync(inputs[0], output, rows, columns),
            () => _cpu.TensorTranspose(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> SoftmaxAsync<T>(Tensor<T> input, int axis = -1, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (input is null) throw new ArgumentNullException(nameof(input));
        var shape = input.Shape.ToArray();
        int rank = shape.Length;
        int normalized = axis < 0 ? axis + rank : axis;
        // The kernel normalizes each row of a row-major matrix: the last axis only.
        if (DeviceKind<T>() != GpuElementType.Float32 || rank == 0 || normalized != rank - 1 || input.Length == 0)
            return Completed(() => _cpu.Softmax(input, axis));
        int columns = shape[rank - 1];
        int rows = input.Length / columns;
        return OnDevice(new[] { input }, input.Length, shape, GpuElementType.Float32,
            (be, inputs, output) => be.SoftmaxAsync(inputs[0], output, rows, columns),
            () => _cpu.Softmax(input, axis));
    }

    // ---- Reductions --------------------------------------------------------------------------------------------

    /// <inheritdoc/>
    public ValueTask<T> TensorSumAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Reduce(tensor, cancellationToken, (be, x, n) => be.SumAsync(x, n), (be, x, n) => be.SumFloat64Async(x, n),
            () => _cpu.TensorSum(tensor));

    /// <inheritdoc/>
    public ValueTask<T> TensorMaxValueAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Reduce(tensor, cancellationToken, (be, x, n) => be.MaxAsync(x, n), (be, x, n) => be.MaxFloat64Async(x, n),
            () => _cpu.TensorMaxValue(tensor));

    /// <inheritdoc/>
    public ValueTask<T> TensorMinValueAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Reduce(tensor, cancellationToken, (be, x, n) => be.MinAsync(x, n), (be, x, n) => be.MinFloat64Async(x, n),
            () => _cpu.TensorMinValue(tensor));

    // ---- Routing -----------------------------------------------------------------------------------------------

    private delegate Task BinaryKernel(IAwaitableGpuBackend backend, IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size);

    private delegate Task UnaryKernel(IAwaitableGpuBackend backend, IGpuBuffer input, IGpuBuffer output, int size);

    private delegate Task ScalarKernel(IAwaitableGpuBackend backend, IGpuBuffer input, IGpuBuffer output, float scalar, int size);

    private delegate Task Launch(IAwaitableGpuBackend backend, IGpuBuffer[] inputs, IGpuBuffer output);

    private delegate Task<double> Float64Reduction(IAwaitableGpuBackend backend, IGpuBuffer input, int size);

    private delegate Task<float> FloatReduction(IAwaitableGpuBackend backend, IGpuBuffer input, int size);

    private static UnaryKernel Float64Unary(GpuFloat64UnaryOperation operation)
        => (be, x, o, n) => be.UnaryFloat64Async(operation, x, o, n);

    private ValueTask<Tensor<T>> Binary<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken, BinaryKernel floatKernel,
        GpuFloat64BinaryOperation? float64Operation, Func<Tensor<T>> onCpu)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        var shape = a.Shape.ToArray();
        var kind = DeviceKind<T>();
        if (kind is null || (kind == GpuElementType.Float64 && float64Operation is null)
            || !SameShape(shape, b.Shape.ToArray()) || a.Length == 0)
            return Completed(onCpu);
        return OnDevice(new[] { a, b }, a.Length, shape, kind.Value,
            (be, inputs, output) => kind == GpuElementType.Float32
                ? floatKernel(be, inputs[0], inputs[1], output, a.Length)
                : be.BinaryFloat64Async(float64Operation!.Value, inputs[0], inputs[1], output, a.Length),
            onCpu);
    }

    private ValueTask<Tensor<T>> Unary<T>(Tensor<T> tensor, CancellationToken cancellationToken, UnaryKernel floatKernel,
        UnaryKernel? float64Kernel, Func<Tensor<T>> onCpu)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        var kind = DeviceKind<T>();
        if (kind is null || (kind == GpuElementType.Float64 && float64Kernel is null) || tensor.Length == 0)
            return Completed(onCpu);
        var kernel = kind == GpuElementType.Float32 ? floatKernel : float64Kernel!;
        return OnDevice(new[] { tensor }, tensor.Length, tensor.Shape.ToArray(), kind.Value,
            (be, inputs, output) => kernel(be, inputs[0], output, tensor.Length), onCpu);
    }

    private ValueTask<Tensor<T>> Scalar<T>(Tensor<T> tensor, T scalar, CancellationToken cancellationToken, ScalarKernel floatKernel,
        GpuFloat64BinaryOperation float64Operation, Func<Tensor<T>> onCpu)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        var kind = DeviceKind<T>();
        if (kind is null || tensor.Length == 0) return Completed(onCpu);
        int size = tensor.Length;
        return OnDevice(new[] { tensor }, size, tensor.Shape.ToArray(), kind.Value,
            (be, inputs, output) => kind == GpuElementType.Float32
                ? floatKernel(be, inputs[0], output, (float)(object)scalar!, size)
                : be.ScalarFloat64Async(float64Operation, inputs[0], (double)(object)scalar!, output, size),
            onCpu);
    }

    // A whole-tensor reduction. A float sum on the device adds in a different order than the CPU, so it can differ from
    // the CPU's in the last bits; a maximum or minimum is exact.
    private ValueTask<T> Reduce<T>(Tensor<T> tensor, CancellationToken cancellationToken, FloatReduction floatReduction,
        Float64Reduction float64Reduction, Func<T> onCpu)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        var kind = DeviceKind<T>();
        if (kind is null || tensor.Length == 0) return new ValueTask<T>(onCpu());
        return ReduceOnDevice(tensor, kind.Value, floatReduction, float64Reduction, onCpu);
    }

    private async ValueTask<T> ReduceOnDevice<T>(Tensor<T> tensor, GpuElementType kind, FloatReduction floatReduction,
        Float64Reduction float64Reduction, Func<T> onCpu)
    {
        ThrowIfDisposed();
        object? result;
        try
        {
            using var input = Upload(tensor, kind);
            // Boxed per branch: a conditional expression would widen the float to double.
            if (kind == GpuElementType.Float32)
                result = await floatReduction(_backend, input, tensor.Length).ConfigureAwait(false);
            else
                result = await float64Reduction(_backend, input, tensor.Length).ConfigureAwait(false);
        }
        catch (NotSupportedException)
        {
            result = null;
        }
        catch (GpuBufferTooLargeException) when (BufferCapFallsBackToCpu)
        {
            result = null;
        }
        return result is not null ? (T)result : onCpu();
    }

    private async ValueTask<Tensor<T>> OnDevice<T>(Tensor<T>[] operands, int size, int[] shape, GpuElementType kind, Launch launch,
        Func<Tensor<T>> onCpu)
    {
        ThrowIfDisposed();
        Array? result = null;
        var buffers = new List<IGpuBuffer>(operands.Length + 1);
        try
        {
            var inputs = new IGpuBuffer[operands.Length];
            for (int i = 0; i < operands.Length; i++)
            {
                inputs[i] = Upload(operands[i], kind);
                buffers.Add(inputs[i]);
            }
            var output = kind == GpuElementType.Float32 ? _backend.AllocateBuffer(size) : _backend.AllocateBuffer(size, kind);
            buffers.Add(output);
            await launch(_backend, inputs, output).ConfigureAwait(false);
            result = kind == GpuElementType.Float32
                ? await _backend.DownloadBufferAsync(output).ConfigureAwait(false)
                : await _backend.DownloadFloat64Async(output, size).ConfigureAwait(false);
        }
        catch (NotSupportedException)
        {
            // A capability gap (GpuCapabilityUnavailableException included): the CPU computes the same answer.
            result = null;
        }
        catch (GpuBufferTooLargeException) when (BufferCapFallsBackToCpu)
        {
            result = null;
        }
        finally
        {
            foreach (var buffer in buffers) buffer.Dispose();
        }
        if (result is null) return onCpu();
        return FromDevice<T>(result, size, shape);
    }

    private IGpuBuffer Upload<T>(Tensor<T> tensor, GpuElementType kind)
    {
        var data = tensor.ToArray();
        if (kind == GpuElementType.Float32) return _backend.AllocateBuffer((float[])(object)data);
        var doubles = (double[])(object)data;
        var buffer = _backend.AllocateBuffer(doubles.Length, GpuElementType.Float64);
        try
        {
            _backend.UploadFloat64(buffer, doubles);
            return buffer;
        }
        catch
        {
            buffer.Dispose();
            throw;
        }
    }

    // A pooled buffer can be longer than the tensor: keep the first size elements.
    private static Tensor<T> FromDevice<T>(Array data, int size, int[] shape)
    {
        if (data is float[] floats)
        {
            if (floats.Length != size)
            {
                var exact = new float[size];
                Array.Copy(floats, exact, size);
                floats = exact;
            }
            return (Tensor<T>)(object)new Tensor<float>(floats, shape);
        }
        return (Tensor<T>)(object)new Tensor<double>((double[])data, shape);
    }

    // The device element type an operation on T runs in, or null when T stays on the CPU (see the remarks).
    private GpuElementType? DeviceKind<T>()
    {
        if (RecordsOnThisThread<T>()) return null;
        if (typeof(T) == typeof(float)) return GpuElementType.Float32;
        if (typeof(T) == typeof(double) && _backend.SupportsFloat64 && !GpuBackendOptions.StrictFp64Fallback)
            return GpuElementType.Float64;
        return null;
    }

    private static ValueTask<Tensor<T>> Completed<T>(Func<Tensor<T>> onCpu) => new(onCpu());

    // A buffer past the device's per-allocation cap follows the process's chunking policy, as on the synchronous
    // engine: the caller sees the refusal under NeverChunk_FailFast, and the CPU answers otherwise (this engine has no
    // chunked path, so every other policy ends at the CPU).
    private static bool BufferCapFallsBackToCpu
        => GpuFallbackOptionsHolder.Current.EffectiveChunkingPolicy != GpuChunkingPolicy.NeverChunk_FailFast;

    // Recording state is thread-local; see the remarks. Anomaly mode is too, and takes the CPU as the synchronous engine
    // does: a device may leave a float division by zero indeterminate, and the detector exists to report the CPU's Inf.
    private static bool RecordsOnThisThread<T>()
        => Autodiff.GradientTape<T>.Current is not null || Compilation.GraphMode.Current is not null
           || Autodiff.AnomalyModeScope.IsActive;

    private static bool SameShape(int[] left, int[] right)
    {
        if (left.Length != right.Length) return false;
        for (int i = 0; i < left.Length; i++)
            if (left[i] != right[i]) return false;
        return true;
    }

    private void ThrowIfDisposed()
    {
        if (Volatile.Read(ref _disposed) != 0) throw new ObjectDisposedException(nameof(AwaitableGpuTensorEngine));
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        if (_ownsBackend) _backend.Dispose();
    }
}
