using System;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// The fast Griffin-Lim iteration (Perraudin, Balazs and Sondergaard 2013), as <c>librosa.griffinlim</c> runs it,
/// shared by every engine so CPU and GPU agree.
/// </summary>
/// <remarks>
/// <para>
/// With the target magnitude S and complex angles a (unit modulus), each iteration is
/// <c>c_n = STFT(ISTFT(S a_{n-1}))</c>, <c>a_n = (c_n - beta c_{n-1}) / |c_n - beta c_{n-1}|</c> with
/// <c>beta = momentum / (1 + momentum)</c> and <c>c_0 = 0</c>; the result is <c>ISTFT(S a_N)</c>.
/// </para>
/// <para>
/// The momentum is a complex extrapolation of the rebuilt spectrogram. It used to be applied to the wrapped phase
/// difference of successive projections, <c>phi_prev + (1 + momentum) wrap(phi - phi_prev)</c>, which is a
/// different iteration: with the default momentum 0.99 it nearly doubled every phase step and did not converge to
/// the fast Griffin-Lim fixed point.
/// </para>
/// </remarks>
internal static class GriffinLimIteration
{
    /// <summary>The deterministic initial phases every engine starts from (uniform in [-pi, pi), seed 42).</summary>
    internal static Tensor<T> SeededInitialPhase<T>(int[] shape)
    {
        int count = 1;
        foreach (int d in shape) count *= d;
        var random = RandomHelper.CreateSeededRandom(42);
        var phases = new double[count];
        for (int i = 0; i < count; i++)
            phases[i] = random.NextDouble() * 2.0 * Math.PI - Math.PI;
        object boxed = phases;
        if (boxed is T[] exact)
            return new Tensor<T>(exact, shape);

        // Other element types take the phases through one span conversion (float precision suffices for a start).
        var narrowed = new float[count];
        for (int i = 0; i < count; i++)
            narrowed[i] = (float)phases[i];
        var values = new T[count];
        MathHelper.GetNumericOperations<T>().FromFloatSpan(new ReadOnlySpan<float>(narrowed), new Span<T>(values));
        return new Tensor<T>(values, shape);
    }

    /// <summary>Runs fast Griffin-Lim from <paramref name="initialPhase"/> on <paramref name="engine"/>.</summary>
    internal static Tensor<T> Run<T>(
        IEngine engine,
        Tensor<T> magnitude,
        Tensor<T> initialPhase,
        int nFft,
        int hopLength,
        Tensor<T> window,
        int iterations,
        double momentum,
        int? length)
    {
        if (momentum < 0)
            throw new ArgumentOutOfRangeException(nameof(momentum), momentum, "momentum must be non-negative.");
        var numOps = MathHelper.GetNumericOperations<T>();
        var beta = numOps.FromDouble(momentum / (1.0 + momentum));
        bool extrapolate = momentum > 0;
        var phase = initialPhase;
        Tensor<T>? previousReal = null, previousImag = null;

        for (int iter = 0; iter < iterations; iter++)
        {
            var reconstructed = engine.ISTFT(magnitude, phase, nFft, hopLength, window, center: true, length: length);
            engine.STFT(reconstructed, nFft, hopLength, window, center: true, out var rebuiltMagnitude, out var rebuiltPhase);
            var real = engine.TensorMultiply(rebuiltMagnitude, engine.TensorCos(rebuiltPhase));
            var imag = engine.TensorMultiply(rebuiltMagnitude, engine.TensorSin(rebuiltPhase));

            // a_n = c_n - beta c_{n-1}; only its angle is kept (the normalization by |.| in librosa).
            var extrapolatedReal = previousReal is null || !extrapolate
                ? real
                : engine.TensorSubtract(real, engine.TensorMultiplyScalar(previousReal, beta));
            var extrapolatedImag = previousImag is null || !extrapolate
                ? imag
                : engine.TensorSubtract(imag, engine.TensorMultiplyScalar(previousImag, beta));
            phase = engine.TensorAtan2(extrapolatedImag, extrapolatedReal);
            previousReal = real;
            previousImag = imag;
        }

        return engine.ISTFT(magnitude, phase, nFft, hopLength, window, center: true, length: length);
    }
}
