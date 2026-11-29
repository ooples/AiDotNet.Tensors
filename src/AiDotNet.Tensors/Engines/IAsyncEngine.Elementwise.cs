// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

// Elementwise activations, special functions, binary special functions and IEEE classification.
public partial interface IAsyncEngine
{
    /// <summary>Elementwise GELU, tanh approximation (see <see cref="IEngine.GELU{T}(Tensor{T})"/>).</summary>
    [AwaitableKernel("GeLUAsync")]
    ValueTask<Tensor<T>> GELUAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise x * tanh(softplus(x)) (see <see cref="IEngine.Mish{T}(Tensor{T})"/>).</summary>
    [AwaitableKernel("MishAsync")]
    ValueTask<Tensor<T>> MishAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise ELU (see <see cref="IEngine.ELU{T}(Tensor{T}, double)"/>).</summary>
    [AwaitableKernel("ELUAsync")]
    ValueTask<Tensor<T>> ELUAsync<T>(Tensor<T> tensor, double alpha = 1.0, CancellationToken cancellationToken = default);

    /// <summary>Elementwise log(1 + exp(x)) (see <see cref="IEngine.Softplus{T}(Tensor{T})"/>).</summary>
    [AwaitableKernel("SoftplusAsync")]
    ValueTask<Tensor<T>> SoftplusAsync<T>(Tensor<T> input, CancellationToken cancellationToken = default);

    /// <summary>Elementwise sign (see <see cref="IEngine.TensorSign{T}"/>).</summary>
    [AwaitableKernel("SignAsync")]
    ValueTask<Tensor<T>> TensorSignAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise tensor ^ exponent (see <see cref="IEngine.TensorPower{T}(Tensor{T}, T)"/>).</summary>
    [AwaitableKernel("PowerAsync")]
    ValueTask<Tensor<T>> TensorPowerAsync<T>(Tensor<T> tensor, T exponent, CancellationToken cancellationToken = default);

    /// <summary>Elementwise complementary error function (see <see cref="IEngine.TensorErfc{T}"/>).</summary>
    [AwaitableKernel("Parity210ErfcAsync")]
    ValueTask<Tensor<T>> TensorErfcAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise inverse error function (see <see cref="IEngine.TensorErfinv{T}"/>).</summary>
    [AwaitableKernel("Parity210ErfinvAsync")]
    ValueTask<Tensor<T>> TensorErfinvAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise log-gamma (see <see cref="IEngine.TensorLgamma{T}"/>).</summary>
    [AwaitableKernel("Parity210LgammaAsync")]
    ValueTask<Tensor<T>> TensorLgammaAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise digamma (see <see cref="IEngine.TensorDigamma{T}"/>).</summary>
    [AwaitableKernel("Parity210DigammaAsync")]
    ValueTask<Tensor<T>> TensorDigammaAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise modified Bessel function I0 (see <see cref="IEngine.TensorI0{T}"/>).</summary>
    [AwaitableKernel("Parity210I0Async")]
    ValueTask<Tensor<T>> TensorI0Async<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise modified Bessel function I1 (see <see cref="IEngine.TensorI1{T}"/>).</summary>
    [AwaitableKernel("Parity210I1Async")]
    ValueTask<Tensor<T>> TensorI1Async<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise exp(-|x|) * I0(x) (see <see cref="IEngine.TensorI0e{T}"/>).</summary>
    [AwaitableKernel("Parity210I0eAsync")]
    ValueTask<Tensor<T>> TensorI0eAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise exp(-|x|) * I1(x) (see <see cref="IEngine.TensorI1e{T}"/>).</summary>
    [AwaitableKernel("Parity210I1eAsync")]
    ValueTask<Tensor<T>> TensorI1eAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Elementwise sqrt(a^2 + b^2) (see <see cref="IEngine.TensorHypot{T}"/>).</summary>
    [AwaitableKernel("Parity210HypotAsync")]
    ValueTask<Tensor<T>> TensorHypotAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default);

    /// <summary>Elementwise |a| with the sign of b (see <see cref="IEngine.TensorCopysign{T}"/>).</summary>
    [AwaitableKernel("Parity210CopysignAsync")]
    ValueTask<Tensor<T>> TensorCopysignAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default);

    /// <summary>Elementwise truncated remainder (see <see cref="IEngine.TensorFmod{T}"/>).</summary>
    [AwaitableKernel("Parity210FmodAsync")]
    ValueTask<Tensor<T>> TensorFmodAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default);

    /// <summary>Elementwise floored remainder (see <see cref="IEngine.TensorRemainder{T}"/>).</summary>
    [AwaitableKernel("Parity210RemainderAsync")]
    ValueTask<Tensor<T>> TensorRemainderAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default);

    /// <summary>Elementwise a ^ b (see <see cref="IEngine.TensorFloatPower{T}"/>).</summary>
    [AwaitableKernel("Parity210FloatPowerAsync")]
    ValueTask<Tensor<T>> TensorFloatPowerAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default);

    /// <summary>Elementwise log(exp(a) + exp(b)) (see <see cref="IEngine.TensorLogAddExp{T}"/>).</summary>
    [AwaitableKernel("Parity210LogAddExpAsync")]
    ValueTask<Tensor<T>> TensorLogAddExpAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default);

    /// <summary>Elementwise log2(2^a + 2^b) (see <see cref="IEngine.TensorLogAddExp2{T}"/>).</summary>
    [AwaitableKernel("Parity210LogAddExp2Async")]
    ValueTask<Tensor<T>> TensorLogAddExp2Async<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default);

    /// <summary>Elementwise x * log(y), 0 where x is 0 (see <see cref="IEngine.TensorXlogy{T}"/>).</summary>
    [AwaitableKernel("Parity210XlogyAsync")]
    ValueTask<Tensor<T>> TensorXlogyAsync<T>(Tensor<T> x, Tensor<T> y, CancellationToken cancellationToken = default);

    /// <summary>Elementwise x * log(1 + y), 0 where x is 0 (see <see cref="IEngine.TensorXlog1py{T}"/>).</summary>
    [AwaitableKernel("Parity210Xlog1pyAsync")]
    ValueTask<Tensor<T>> TensorXlog1pyAsync<T>(Tensor<T> x, Tensor<T> y, CancellationToken cancellationToken = default);

    /// <summary>Which elements are finite (see <see cref="IEngine.TensorIsFinite{T}"/>).</summary>
    [AwaitableKernel("Parity210IsFiniteAsync")]
    ValueTask<Tensor<Bit>> TensorIsFiniteAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Which elements are NaN (see <see cref="IEngine.TensorIsNan{T}"/>).</summary>
    [AwaitableKernel("Parity210IsNanAsync")]
    ValueTask<Tensor<Bit>> TensorIsNanAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>Which elements are infinite (see <see cref="IEngine.TensorIsInf{T}"/>).</summary>
    [AwaitableKernel("Parity210IsInfAsync")]
    ValueTask<Tensor<Bit>> TensorIsInfAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default);

    /// <summary>NaN and infinities replaced by finite values (see <see cref="IEngine.TensorNanToNum{T}"/>).</summary>
    [AwaitableKernel("Parity210NanToNumAsync")]
    ValueTask<Tensor<T>> TensorNanToNumAsync<T>(Tensor<T> tensor, double? nan = null, double? posinf = null, double? neginf = null,
        CancellationToken cancellationToken = default);
}
