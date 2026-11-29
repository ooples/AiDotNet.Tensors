// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    /// <inheritdoc/>
    public ValueTask<Tensor<T>> GELUAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(GELU(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> MishAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(Mish(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> ELUAsync<T>(Tensor<T> tensor, double alpha = 1.0, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(ELU(tensor, alpha));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> SoftplusAsync<T>(Tensor<T> input, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(Softplus(input));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorSignAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorSign(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorPowerAsync<T>(Tensor<T> tensor, T exponent, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorPower(tensor, exponent));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorErfcAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorErfc(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorErfinvAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorErfinv(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorLgammaAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorLgamma(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorDigammaAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorDigamma(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorI0Async<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorI0(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorI1Async<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorI1(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorI0eAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorI0e(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorI1eAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorI1e(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorHypotAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorHypot(a, b));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorCopysignAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorCopysign(a, b));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorFmodAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorFmod(a, b));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorRemainderAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorRemainder(a, b));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorFloatPowerAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorFloatPower(a, b));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorLogAddExpAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorLogAddExp(a, b));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorLogAddExp2Async<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorLogAddExp2(a, b));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorXlogyAsync<T>(Tensor<T> x, Tensor<T> y, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorXlogy(x, y));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorXlog1pyAsync<T>(Tensor<T> x, Tensor<T> y, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorXlog1py(x, y));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<Bit>> TensorIsFiniteAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<Bit>>(TensorIsFinite(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<Bit>> TensorIsNanAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<Bit>>(TensorIsNan(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<Bit>> TensorIsInfAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<Bit>>(TensorIsInf(tensor));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorNanToNumAsync<T>(Tensor<T> tensor, double? nan = null, double? posinf = null, double? neginf = null, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorNanToNum(tensor, nan, posinf, neginf));
    }
}
