// Copyright (c) CrowdTrainer LLC. All rights reserved.

#if NET7_0_OR_GREATER
using System.Threading.Tasks;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

public sealed partial class WebGpuAwaitableBackend
{
    /// <inheritdoc/>
    public Task GeLUAsync(IGpuBuffer input, IGpuBuffer output, int size) => _core.GeLUAsync(input, output, size);

    /// <inheritdoc/>
    public Task MishAsync(IGpuBuffer input, IGpuBuffer output, int size) => _core.MishAsync(input, output, size);

    /// <inheritdoc/>
    public Task SoftplusAsync(IGpuBuffer input, IGpuBuffer output, int size) => _core.SoftplusAsync(input, output, size);

    /// <inheritdoc/>
    public Task SignAsync(IGpuBuffer input, IGpuBuffer output, int size) => _core.SignAsync(input, output, size);

    /// <inheritdoc/>
    public Task ELUAsync(IGpuBuffer input, IGpuBuffer output, int size, float alpha) => _core.ELUAsync(input, output, size, alpha);

    /// <inheritdoc/>
    public Task PowerAsync(IGpuBuffer input, IGpuBuffer output, float exponent, int size) => _core.PowerAsync(input, output, exponent, size);

    /// <inheritdoc/>
    public Task Parity210ErfcAsync(IGpuBuffer input, IGpuBuffer output, int size) => _core.Parity210ErfcAsync(input, output, size);

    /// <inheritdoc/>
    public Task Parity210ErfinvAsync(IGpuBuffer input, IGpuBuffer output, int size) => _core.Parity210ErfinvAsync(input, output, size);

    /// <inheritdoc/>
    public Task Parity210LgammaAsync(IGpuBuffer input, IGpuBuffer output, int size) => _core.Parity210LgammaAsync(input, output, size);

    /// <inheritdoc/>
    public Task Parity210DigammaAsync(IGpuBuffer input, IGpuBuffer output, int size) => _core.Parity210DigammaAsync(input, output, size);

    /// <inheritdoc/>
    public Task Parity210I0Async(IGpuBuffer input, IGpuBuffer output, int size) => _core.Parity210I0Async(input, output, size);

    /// <inheritdoc/>
    public Task Parity210I1Async(IGpuBuffer input, IGpuBuffer output, int size) => _core.Parity210I1Async(input, output, size);

    /// <inheritdoc/>
    public Task Parity210I0eAsync(IGpuBuffer input, IGpuBuffer output, int size) => _core.Parity210I0eAsync(input, output, size);

    /// <inheritdoc/>
    public Task Parity210I1eAsync(IGpuBuffer input, IGpuBuffer output, int size) => _core.Parity210I1eAsync(input, output, size);

    /// <inheritdoc/>
    public Task Parity210IsFiniteAsync(IGpuBuffer input, IGpuBuffer output, int size) => _core.Parity210IsFiniteAsync(input, output, size);

    /// <inheritdoc/>
    public Task Parity210IsNanAsync(IGpuBuffer input, IGpuBuffer output, int size) => _core.Parity210IsNanAsync(input, output, size);

    /// <inheritdoc/>
    public Task Parity210IsInfAsync(IGpuBuffer input, IGpuBuffer output, int size) => _core.Parity210IsInfAsync(input, output, size);

    /// <inheritdoc/>
    public Task Parity210HypotAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) => _core.Parity210HypotAsync(a, b, output, size);

    /// <inheritdoc/>
    public Task Parity210CopysignAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) => _core.Parity210CopysignAsync(a, b, output, size);

    /// <inheritdoc/>
    public Task Parity210FmodAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) => _core.Parity210FmodAsync(a, b, output, size);

    /// <inheritdoc/>
    public Task Parity210RemainderAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) => _core.Parity210RemainderAsync(a, b, output, size);

    /// <inheritdoc/>
    public Task Parity210FloatPowerAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) => _core.Parity210FloatPowerAsync(a, b, output, size);

    /// <inheritdoc/>
    public Task Parity210LogAddExpAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) => _core.Parity210LogAddExpAsync(a, b, output, size);

    /// <inheritdoc/>
    public Task Parity210LogAddExp2Async(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) => _core.Parity210LogAddExp2Async(a, b, output, size);

    /// <inheritdoc/>
    public Task Parity210XlogyAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) => _core.Parity210XlogyAsync(a, b, output, size);

    /// <inheritdoc/>
    public Task Parity210Xlog1pyAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) => _core.Parity210Xlog1pyAsync(a, b, output, size);

    /// <inheritdoc/>
    public Task Parity210NanToNumAsync(IGpuBuffer input, IGpuBuffer output, int size, float nanValue, float positiveInfinityValue, float negativeInfinityValue) => _core.Parity210NanToNumAsync(input, output, size, nanValue, positiveInfinityValue, negativeInfinityValue);
}
#endif
