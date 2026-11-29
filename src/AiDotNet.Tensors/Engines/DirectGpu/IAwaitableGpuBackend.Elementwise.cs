// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Threading.Tasks;

namespace AiDotNet.Tensors.Engines.DirectGpu;

// Elementwise activations, special functions and IEEE classification over float buffers.
public partial interface IAwaitableGpuBackend
{
    /// <summary>output = GELU(input), tanh approximation: 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))).</summary>
    Task GeLUAsync(IGpuBuffer input, IGpuBuffer output, int size);

    /// <summary>output = input * tanh(log(1 + exp(input))).</summary>
    Task MishAsync(IGpuBuffer input, IGpuBuffer output, int size);

    /// <summary>output = log(1 + exp(input)).</summary>
    Task SoftplusAsync(IGpuBuffer input, IGpuBuffer output, int size);

    /// <summary>output = sign(input): 1, -1, or +0 for a zero or NaN.</summary>
    Task SignAsync(IGpuBuffer input, IGpuBuffer output, int size);

    /// <summary>output = input when input &gt; 0, otherwise alpha * (exp(input) - 1).</summary>
    Task ELUAsync(IGpuBuffer input, IGpuBuffer output, int size, float alpha);

    /// <summary>output = input ^ exponent; a negative base with an integral exponent keeps the exponent's parity, otherwise NaN.</summary>
    Task PowerAsync(IGpuBuffer input, IGpuBuffer output, float exponent, int size);

    /// <summary>output = erfc(input) (see <see cref="IParity210Backend"/>).</summary>
    Task Parity210ErfcAsync(IGpuBuffer input, IGpuBuffer output, int size);

    /// <summary>output = erfinv(input) (see <see cref="IParity210Backend"/>).</summary>
    Task Parity210ErfinvAsync(IGpuBuffer input, IGpuBuffer output, int size);

    /// <summary>output = log|gamma(input)| (see <see cref="IParity210Backend"/>).</summary>
    Task Parity210LgammaAsync(IGpuBuffer input, IGpuBuffer output, int size);

    /// <summary>output = digamma(input) (see <see cref="IParity210Backend"/>).</summary>
    Task Parity210DigammaAsync(IGpuBuffer input, IGpuBuffer output, int size);

    /// <summary>output = I0(input) (see <see cref="IParity210Backend"/>).</summary>
    Task Parity210I0Async(IGpuBuffer input, IGpuBuffer output, int size);

    /// <summary>output = I1(input) (see <see cref="IParity210Backend"/>).</summary>
    Task Parity210I1Async(IGpuBuffer input, IGpuBuffer output, int size);

    /// <summary>output = exp(-|input|) * I0(input) (see <see cref="IParity210Backend"/>).</summary>
    Task Parity210I0eAsync(IGpuBuffer input, IGpuBuffer output, int size);

    /// <summary>output = exp(-|input|) * I1(input) (see <see cref="IParity210Backend"/>).</summary>
    Task Parity210I1eAsync(IGpuBuffer input, IGpuBuffer output, int size);

    /// <summary>output = 1 where input is finite, else 0 (see <see cref="IParity210Backend"/>).</summary>
    Task Parity210IsFiniteAsync(IGpuBuffer input, IGpuBuffer output, int size);

    /// <summary>output = 1 where input is NaN, else 0 (see <see cref="IParity210Backend"/>).</summary>
    Task Parity210IsNanAsync(IGpuBuffer input, IGpuBuffer output, int size);

    /// <summary>output = 1 where input is infinite, else 0 (see <see cref="IParity210Backend"/>).</summary>
    Task Parity210IsInfAsync(IGpuBuffer input, IGpuBuffer output, int size);

    /// <summary>output = sqrt(a^2 + b^2) (see <see cref="IParity210Backend"/>).</summary>
    Task Parity210HypotAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size);

    /// <summary>output = |a| with the sign of b (see <see cref="IParity210Backend"/>).</summary>
    Task Parity210CopysignAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size);

    /// <summary>output = a - trunc(a / b) * b (see <see cref="IParity210Backend"/>).</summary>
    Task Parity210FmodAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size);

    /// <summary>output = a - floor(a / b) * b (see <see cref="IParity210Backend"/>).</summary>
    Task Parity210RemainderAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size);

    /// <summary>output = a ^ b (see <see cref="IParity210Backend"/>).</summary>
    Task Parity210FloatPowerAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size);

    /// <summary>output = log(exp(a) + exp(b)) (see <see cref="IParity210Backend"/>).</summary>
    Task Parity210LogAddExpAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size);

    /// <summary>output = log2(2^a + 2^b) (see <see cref="IParity210Backend"/>).</summary>
    Task Parity210LogAddExp2Async(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size);

    /// <summary>output = a * log(b), 0 where a is 0 (see <see cref="IParity210Backend"/>).</summary>
    Task Parity210XlogyAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size);

    /// <summary>output = a * log(1 + b), 0 where a is 0 (see <see cref="IParity210Backend"/>).</summary>
    Task Parity210Xlog1pyAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size);

    /// <summary>output = input with NaN, +inf and -inf replaced by the given values, bit for bit.</summary>
    Task Parity210NanToNumAsync(IGpuBuffer input, IGpuBuffer output, int size, float nanValue, float positiveInfinityValue, float negativeInfinityValue);
}
