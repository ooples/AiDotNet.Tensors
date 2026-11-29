// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

// Elementwise activations, special functions, binary special functions and IEEE classification. Every kernel here is
// float32 only, so a double (or any other element type) is computed by the CPU engine. The binary kernels pair the
// elements of two operands of one shape; operands of different shapes go to the CPU engine, which refuses them.
public sealed partial class AwaitableGpuTensorEngine
{
    // ---- Activations -------------------------------------------------------------------------------------------

    /// <inheritdoc/>
    /// <remarks>
    /// GELU and TensorGELU both reach this kernel on the synchronous WebGPU engine, and both compute the tanh
    /// approximation on the CPU (TensorGELU is GELU with the input's layout kept), as the kernel does.
    /// </remarks>
    public ValueTask<Tensor<T>> GELUAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.GeLUAsync(x, o, n), null, () => _cpu.GELU(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> MishAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.MishAsync(x, o, n), null, () => _cpu.Mish(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> ELUAsync<T>(Tensor<T> tensor, double alpha = 1.0, CancellationToken cancellationToken = default)
    {
        float slope = (float)alpha;
        return Unary(tensor, cancellationToken, (be, x, o, n) => be.ELUAsync(x, o, n, slope), null, () => _cpu.ELU(tensor, alpha));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> SoftplusAsync<T>(Tensor<T> input, CancellationToken cancellationToken = default)
        => Unary(input, cancellationToken, (be, x, o, n) => be.SoftplusAsync(x, o, n), null, () => _cpu.Softplus(input));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorSignAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.SignAsync(x, o, n), null, () => _cpu.TensorSign(tensor));

    /// <inheritdoc/>
    /// <remarks>
    /// An exponent of exactly 2 squares by a multiplication, as the synchronous engine does: x * x is the correctly
    /// rounded square, where the device's pow (exp2 of a product with log2) is not.
    /// </remarks>
    public ValueTask<Tensor<T>> TensorPowerAsync<T>(Tensor<T> tensor, T exponent, CancellationToken cancellationToken = default)
    {
        float power = typeof(T) == typeof(float) ? (float)(object)exponent! : 0f;
        UnaryKernel kernel = power == 2f
            ? (UnaryKernel)((be, x, o, n) => be.MultiplyAsync(x, x, o, n))
            : (be, x, o, n) => be.PowerAsync(x, o, power, n);
        return Unary(tensor, cancellationToken, kernel, null, () => _cpu.TensorPower(tensor, exponent));
    }

    // ---- Unary special functions -------------------------------------------------------------------------------

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorErfcAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.Parity210ErfcAsync(x, o, n), null, () => _cpu.TensorErfc(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorErfinvAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.Parity210ErfinvAsync(x, o, n), null, () => _cpu.TensorErfinv(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorLgammaAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.Parity210LgammaAsync(x, o, n), null, () => _cpu.TensorLgamma(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorDigammaAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.Parity210DigammaAsync(x, o, n), null, () => _cpu.TensorDigamma(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorI0Async<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.Parity210I0Async(x, o, n), null, () => _cpu.TensorI0(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorI1Async<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.Parity210I1Async(x, o, n), null, () => _cpu.TensorI1(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorI0eAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.Parity210I0eAsync(x, o, n), null, () => _cpu.TensorI0e(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorI1eAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Unary(tensor, cancellationToken, (be, x, o, n) => be.Parity210I1eAsync(x, o, n), null, () => _cpu.TensorI1e(tensor));

    // ---- Binary special functions ------------------------------------------------------------------------------

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorHypotAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
        => Binary(a, b, cancellationToken, (be, x, y, o, n) => be.Parity210HypotAsync(x, y, o, n), null, () => _cpu.TensorHypot(a, b));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorCopysignAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
        => Binary(a, b, cancellationToken, (be, x, y, o, n) => be.Parity210CopysignAsync(x, y, o, n), null, () => _cpu.TensorCopysign(a, b));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorFmodAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
        => Binary(a, b, cancellationToken, (be, x, y, o, n) => be.Parity210FmodAsync(x, y, o, n), null, () => _cpu.TensorFmod(a, b));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorRemainderAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
        => Binary(a, b, cancellationToken, (be, x, y, o, n) => be.Parity210RemainderAsync(x, y, o, n), null, () => _cpu.TensorRemainder(a, b));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorFloatPowerAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
        => Binary(a, b, cancellationToken, (be, x, y, o, n) => be.Parity210FloatPowerAsync(x, y, o, n), null, () => _cpu.TensorFloatPower(a, b));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorLogAddExpAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
        => Binary(a, b, cancellationToken, (be, x, y, o, n) => be.Parity210LogAddExpAsync(x, y, o, n), null, () => _cpu.TensorLogAddExp(a, b));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorLogAddExp2Async<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
        => Binary(a, b, cancellationToken, (be, x, y, o, n) => be.Parity210LogAddExp2Async(x, y, o, n), null, () => _cpu.TensorLogAddExp2(a, b));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorXlogyAsync<T>(Tensor<T> x, Tensor<T> y, CancellationToken cancellationToken = default)
        => Binary(x, y, cancellationToken, (be, p, q, o, n) => be.Parity210XlogyAsync(p, q, o, n), null, () => _cpu.TensorXlogy(x, y));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorXlog1pyAsync<T>(Tensor<T> x, Tensor<T> y, CancellationToken cancellationToken = default)
        => Binary(x, y, cancellationToken, (be, p, q, o, n) => be.Parity210Xlog1pyAsync(p, q, o, n), null, () => _cpu.TensorXlog1py(x, y));

    // ---- IEEE classification -----------------------------------------------------------------------------------

    /// <inheritdoc/>
    public ValueTask<Tensor<Bit>> TensorIsFiniteAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Classify(tensor, cancellationToken, (be, x, o, n) => be.Parity210IsFiniteAsync(x, o, n), () => _cpu.TensorIsFinite(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<Bit>> TensorIsNanAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Classify(tensor, cancellationToken, (be, x, o, n) => be.Parity210IsNanAsync(x, o, n), () => _cpu.TensorIsNan(tensor));

    /// <inheritdoc/>
    public ValueTask<Tensor<Bit>> TensorIsInfAsync<T>(Tensor<T> tensor, CancellationToken cancellationToken = default)
        => Classify(tensor, cancellationToken, (be, x, o, n) => be.Parity210IsInfAsync(x, o, n), () => _cpu.TensorIsInf(tensor));

    /// <inheritdoc/>
    /// <remarks>
    /// The replacements default as on the synchronous engine: 0 for NaN and the largest finite float for the
    /// infinities. The kernel copies every other element bit for bit.
    /// </remarks>
    public ValueTask<Tensor<T>> TensorNanToNumAsync<T>(Tensor<T> tensor, double? nan = null, double? posinf = null, double? neginf = null,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (DeviceKind<T>() != GpuElementType.Float32 || tensor.Length == 0)
            return Completed(() => _cpu.TensorNanToNum(tensor, nan, posinf, neginf));
        float nanValue = (float)(nan ?? 0.0);
        float positive = (float)(posinf ?? (double)float.MaxValue);
        float negative = (float)(neginf ?? -(double)float.MaxValue);
        int size = tensor.Length;
        return OnDevice(new[] { tensor }, size, tensor.Shape.ToArray(), GpuElementType.Float32,
            (be, inputs, output) => be.Parity210NanToNumAsync(inputs[0], output, size, nanValue, positive, negative),
            () => _cpu.TensorNanToNum(tensor, nan, posinf, neginf));
    }

    // The classification kernels write 1 or 0 per element as floats; the engine's answer is a Tensor<Bit>.
    private ValueTask<Tensor<Bit>> Classify<T>(Tensor<T> tensor, CancellationToken cancellationToken, UnaryKernel kernel,
        Func<Tensor<Bit>> onCpu)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (DeviceKind<T>() != GpuElementType.Float32 || tensor.Length == 0) return new ValueTask<Tensor<Bit>>(onCpu());
        return ClassifyOnDevice((Tensor<float>)(object)tensor, kernel, onCpu);
    }

    private async ValueTask<Tensor<Bit>> ClassifyOnDevice(Tensor<float> tensor, UnaryKernel kernel, Func<Tensor<Bit>> onCpu)
    {
        int size = tensor.Length;
        // A null from the fallback marks the device declining (a capability gap or the buffer cap): the CPU answers.
        var mask = await OnDevice(new[] { tensor }, size, tensor.Shape.ToArray(), GpuElementType.Float32,
            (be, inputs, output) => kernel(be, inputs[0], output, size), () => null!).ConfigureAwait(false);
        if (mask is null) return onCpu();
        var flags = mask.ToArray();
        var bits = new Bit[size];
        for (int i = 0; i < size; i++) bits[i] = flags[i] != 0f ? Bit.True : Bit.False;
        return new Tensor<Bit>(bits, tensor.Shape.ToArray());
    }
}
