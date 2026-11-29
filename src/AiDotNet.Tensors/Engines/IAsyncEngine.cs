// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Tensor operations that return a task instead of blocking: the engine surface for a device that cannot be waited
/// on synchronously, such as WebGPU in a browser.
/// </summary>
/// <remarks>
/// <para>
/// This is a sibling of <see cref="IEngine"/>, not a part of it: an engine that computes synchronously has no reason
/// to return tasks, and one whose device completes work through an event loop cannot honour a synchronous contract.
/// <see cref="CpuEngine"/> implements both (its tasks are already complete), so code written against this interface
/// runs on any device. <see cref="AsyncEngine.CreateAsync"/> picks the best engine available.
/// </para>
/// <para>
/// Each operation means exactly what the <see cref="IEngine"/> member of the same name without the Async suffix
/// means, including broadcasting and gradient recording on an active <see cref="Autodiff.GradientTape{T}"/>. The
/// cancellation token is checked before work is queued; work already on the device runs to completion.
/// </para>
/// </remarks>
public partial interface IAsyncEngine
{
    /// <summary>Elementwise a + b (see <see cref="IEngine.TensorAdd{T}"/>).</summary>
    [AwaitableKernel("AddAsync")]
    ValueTask<Tensor<T>> TensorAddAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default);

    /// <summary>Elementwise a - b (see <see cref="IEngine.TensorSubtract{T}"/>).</summary>
    [AwaitableKernel("SubAsync")]
    ValueTask<Tensor<T>> TensorSubtractAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default);

    /// <summary>Elementwise a * b (see <see cref="IEngine.TensorMultiply{T}"/>).</summary>
    [AwaitableKernel("MulAsync")]
    ValueTask<Tensor<T>> TensorMultiplyAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default);

    /// <summary>Elementwise a / b (see <see cref="IEngine.TensorDivide{T}"/>).</summary>
    [AwaitableKernel("DivAsync")]
    ValueTask<Tensor<T>> TensorDivideAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default);

    /// <summary>Matrix product (see <see cref="IEngine.TensorMatMul{T}"/>).</summary>
    [AwaitableKernel("GemmAsync")]
    ValueTask<Tensor<T>> TensorMatMulAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default);

    /// <summary>Elementwise exp (see <see cref="IEngine.TensorExp{T}"/>).</summary>
    [AwaitableKernel("ExpAsync")]
    ValueTask<Tensor<T>> TensorExpAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise natural log (see <see cref="IEngine.TensorLog{T}"/>).</summary>
    [AwaitableKernel("LogAsync")]
    ValueTask<Tensor<T>> TensorLogAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise square root (see <see cref="IEngine.TensorSqrt{T}"/>).</summary>
    [AwaitableKernel("SqrtAsync")]
    ValueTask<Tensor<T>> TensorSqrtAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise absolute value (see <see cref="IEngine.TensorAbs{T}"/>).</summary>
    [AwaitableKernel("AbsAsync")]
    ValueTask<Tensor<T>> TensorAbsAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise negation (see <see cref="IEngine.TensorNegate{T}"/>).</summary>
    [AwaitableKernel("NegAsync")]
    ValueTask<Tensor<T>> TensorNegateAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise max(x, 0) (see <see cref="IEngine.ReLU{T}(Tensor{T})"/>).</summary>
    [AwaitableKernel("ReLUAsync")]
    ValueTask<Tensor<T>> ReLUAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise logistic (see <see cref="IEngine.Sigmoid{T}(Tensor{T})"/>).</summary>
    [AwaitableKernel("SigmoidAsync")]
    ValueTask<Tensor<T>> SigmoidAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise tanh (see <see cref="IEngine.Tanh{T}(Tensor{T})"/>).</summary>
    [AwaitableKernel("TanhAsync")]
    ValueTask<Tensor<T>> TanhAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise max(a, b) (see <see cref="IEngine.TensorMax{T}(Tensor{T}, Tensor{T})"/>).</summary>
    [AwaitableKernel("MaximumAsync")]
    ValueTask<Tensor<T>> TensorMaxAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default);

    /// <summary>Elementwise min(a, b) (see <see cref="IEngine.TensorMin{T}(Tensor{T}, Tensor{T})"/>).</summary>
    [AwaitableKernel("MinimumAsync")]
    ValueTask<Tensor<T>> TensorMinAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default);

    /// <summary>Elementwise x * x (see <see cref="IEngine.TensorSquare{T}"/>).</summary>
    [AwaitableKernel("SquareAsync")]
    ValueTask<Tensor<T>> TensorSquareAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise x * sigmoid(x) (see <see cref="IEngine.Swish{T}(Tensor{T})"/>).</summary>
    [AwaitableKernel("SwishAsync")]
    ValueTask<Tensor<T>> SwishAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise leaky ReLU (see <see cref="IEngine.LeakyReLU{T}(Tensor{T}, T)"/>).</summary>
    [AwaitableKernel("LeakyReLUAsync")]
    ValueTask<Tensor<T>> LeakyReLUAsync<T>(Tensor<T> tensor, T alpha, CancellationToken cancellationToken = default);

    /// <summary>tensor + scalar (see <see cref="IEngine.TensorAddScalar{T}"/>).</summary>
    [AwaitableKernel("AddScalarAsync")]
    ValueTask<Tensor<T>> TensorAddScalarAsync<T>(Tensor<T> tensor, T scalar, CancellationToken cancellationToken = default);

    /// <summary>tensor * scalar (see <see cref="IEngine.TensorMultiplyScalar{T}"/>).</summary>
    [AwaitableKernel("ScaleAsync")]
    ValueTask<Tensor<T>> TensorMultiplyScalarAsync<T>(Tensor<T> tensor, T scalar, CancellationToken cancellationToken = default);

    /// <summary>Matrix transpose (see <see cref="IEngine.TensorTranspose{T}"/>).</summary>
    [AwaitableKernel("TransposeAsync")]
    ValueTask<Tensor<T>> TensorTransposeAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Softmax along <paramref name="axis"/> (see <see cref="IEngine.Softmax{T}(Tensor{T}, int)"/>).</summary>
    [AwaitableKernel("SoftmaxAsync")]
    ValueTask<Tensor<T>> SoftmaxAsync<T>(Tensor<T> input, int axis = -1, CancellationToken cancellationToken = default);

    /// <summary>The sum of every element (see <see cref="IEngine.TensorSum{T}"/>).</summary>
    [AwaitableKernel("SumAsync")]
    ValueTask<T> TensorSumAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>The largest element (see <see cref="IEngine.TensorMaxValue{T}"/>).</summary>
    [AwaitableKernel("MaxAsync")]
    ValueTask<T> TensorMaxValueAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>The smallest element (see <see cref="IEngine.TensorMinValue{T}"/>).</summary>
    [AwaitableKernel("MinAsync")]
    ValueTask<T> TensorMinValueAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);
}
