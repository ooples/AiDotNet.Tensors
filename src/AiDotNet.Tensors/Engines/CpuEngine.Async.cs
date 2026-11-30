// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

// The CPU computes on the calling thread, so each task is already complete when it is returned. The synchronous
// members are virtual: an engine derived from this one answers through its own overrides. The few that are not
// (TensorSquare and the scalar reductions) are called through IEngine, so a derived engine's explicit
// implementation (DirectGpuTensorEngine's device path) answers rather than the CPU's.
public partial class CpuEngine : IAsyncEngine
{
    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorAddAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorAdd(a, b));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorSubtractAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorSubtract(a, b));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorMultiplyAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorMultiply(a, b));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorDivideAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorDivide(a, b));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorMatMulAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorMatMul(a, b));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorExpAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorExp(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorLogAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorLog(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorSqrtAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorSqrt(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorAbsAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorAbs(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorNegateAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorNegate(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> ReLUAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(ReLU(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> SigmoidAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(Sigmoid(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TanhAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(Tanh(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorMaxAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorMax(a, b));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorMinAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorMin(a, b));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorSquareAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(((IEngine)this).TensorSquare(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> SwishAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(Swish(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> LeakyReLUAsync<T>(Tensor<T> tensor, T alpha, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(LeakyReLU(tensor, alpha));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorAddScalarAsync<T>(Tensor<T> tensor, T scalar, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorAddScalar(tensor, scalar));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorMultiplyScalarAsync<T>(Tensor<T> tensor, T scalar, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorMultiplyScalar(tensor, scalar));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorTransposeAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorTranspose(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> SoftmaxAsync<T>(Tensor<T> input, int axis = -1, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(Softmax(input, axis));
    }

    /// <inheritdoc/>
    public ValueTask<T> TensorSumAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<T>(((IEngine)this).TensorSum(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<T> TensorMaxValueAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<T>(((IEngine)this).TensorMaxValue(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<T> TensorMinValueAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<T>(((IEngine)this).TensorMinValue(tensor));
    }
}
