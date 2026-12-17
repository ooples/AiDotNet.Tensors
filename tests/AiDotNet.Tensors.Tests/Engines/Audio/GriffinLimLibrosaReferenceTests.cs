using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Audio;

/// <summary>
/// Fast Griffin-Lim (Perraudin et al. 2013) against <c>librosa.griffinlim</c>. Reference, float64, librosa 0.11:
/// <c>S = |stft(x, n_fft=32, hop_length=8, window='hann', center=True, pad_mode='reflect')|</c> and
/// <c>griffinlim(S, n_iter=8, hop_length=8, n_fft=32, window='hann', momentum=m, init=None, length=256,
/// pad_mode='reflect')</c>. <c>init=None</c> starts from zero phase, so the test starts there too.
/// </summary>
public class GriffinLimLibrosaReferenceTests
{
    private const int Length = 256, NFft = 32, Hop = 8;
    private static readonly int[] Probe = { 0, 5, 17, 64, 100, 128, 200, 255 };

    private static Tensor<double> PeriodicHann(int n)
    {
        var w = new Tensor<double>([n]);
        for (int i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.Cos(2.0 * Math.PI * i / n);
        return w;
    }

    private static Tensor<double> Signal()
    {
        var x = new Tensor<double>([Length]);
        for (int t = 0; t < Length; t++)
            x[t] = 0.6 * Math.Sin(2 * Math.PI * 0.031 * t) + 0.3 * Math.Sin(2 * Math.PI * 0.117 * t + 0.4);
        return x;
    }

    [Theory]
    [InlineData(0.99, new[] { 0.303906714060155, 0.408238459984847, -0.157229839202211, 0.038767964302898,
        -0.040974693651259, 0.26111281881971, 0.335311583870804, 0.615286369577164 })]
    [InlineData(0.0, new[] { 0.34437237421497, 0.488193723580361, -0.199763346688248, -0.317284153252189,
        -0.763670235347807, 0.397818966320742, 0.243199913205107, 0.365322660812102 })]
    public void Fast_griffin_lim_matches_librosa(double momentum, double[] expected)
    {
        var engine = new CpuEngine();
        var window = PeriodicHann(NFft);
        engine.STFT(Signal(), NFft, Hop, window, center: true, out var magnitude, out _);
        var zeroPhase = new Tensor<double>(magnitude.Shape.ToArray());

        var y = GriffinLimIteration.Run(engine, magnitude, zeroPhase, NFft, Hop, window, 8, momentum, Length);

        Assert.Equal(Length, y.Length);
        for (int k = 0; k < Probe.Length; k++)
            Assert.True(Math.Abs(expected[k] - y[Probe[k]]) < 1e-9,
                $"momentum {momentum}, sample {Probe[k]}: expected {expected[k]}, got {y[Probe[k]]}");
    }
}
