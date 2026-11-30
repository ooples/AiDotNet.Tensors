// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Numerics;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>
/// The backward half of <see cref="AsyncStepRouting"/> (#1811): the input gradients of a compiled step that is one plain
/// engine operation, computed with the async engine's operations. A step whose operation broadcasts, carries saved
/// state, or is not listed here is not routed; its <see cref="CompiledStep{T}.BackwardFn"/> runs on the plan's engine.
/// </summary>
internal static class AsyncBackwardRouting
{
    /// <summary>The operations whose backward <see cref="TryStart{T}"/> routes.</summary>
    internal static readonly string[] RoutedOperations =
    {
        "TensorExp", "TensorLog", "TensorSqrt", "TensorAbs", "TensorNegate", "TensorSquare", "ReLU", "Sigmoid", "Tanh",
        "Swish", "TensorTranspose", "TensorAdd", "TensorSubtract", "TensorMultiply", "TensorDivide", "TensorMatMul",
        "FusedAddActivation",
    };

    /// <summary>
    /// Starts the input gradients of <paramref name="step"/> for its output gradient <paramref name="gradOutput"/>, or
    /// returns null when the step is not routed. Entry i of the result is input i's gradient, null where
    /// <paramref name="wanted"/> is false.
    /// </summary>
    internal static ValueTask<Tensor<T>?[]>? TryStart<T>(IAsyncEngine engine, CompiledStep<T> step, Tensor<T> gradOutput,
        bool[] wanted, CancellationToken cancellationToken)
    {
        var output = step.OutputBuffer;
        if (!SameShape(gradOutput, output)) return null;
        if (AsyncStepRouting.FusedAddActivationKind(step) is { } activation)
            return AddActivationAsync(engine, activation, step.Inputs[0], step.Inputs[1], output, gradOutput, wanted, cancellationToken);
        if (step.SavedState is { Length: > 0 }) return null;
        var inputs = step.Inputs;
        if (inputs.Length == 1)
        {
            if (step.OpName == "TensorTranspose")
                return output.Rank == 2 ? Unary(engine.TensorTransposeAsync(gradOutput, cancellationToken)) : null;
            if (!SameShape(inputs[0], output) || Array.IndexOf(RoutedOperations, step.OpName) < 0) return null;
            return UnaryAsync(engine, step.OpName, inputs[0], output, gradOutput, cancellationToken);
        }
        if (inputs.Length == 2)
        {
            var a = inputs[0];
            var b = inputs[1];
            if (step.OpName == "TensorMatMul")
                return a.Rank == 2 && b.Rank == 2 && output.Rank == 2
                    ? MatMulAsync(engine, a, b, gradOutput, wanted, cancellationToken)
                    : null;
            // Broadcasting reduces the gradient over the broadcast axes, which the plain twins do not do.
            if (!SameShape(a, output) || !SameShape(b, output)) return null;
            return step.OpName switch
            {
                "TensorAdd" or "TensorSubtract" or "TensorMultiply" or "TensorDivide"
                    => BinaryAsync(engine, step.OpName, a, b, output, gradOutput, wanted, cancellationToken),
                _ => null,
            };
        }
        return null;
    }

    private static bool SameShape<T>(Tensor<T> a, Tensor<T> b) => a._shape.AsSpan().SequenceEqual(b._shape);

    private static async ValueTask<Tensor<T>?[]> Unary<T>(ValueTask<Tensor<T>> gradient)
        => new Tensor<T>?[] { await gradient.ConfigureAwait(false) };

    private static async ValueTask<Tensor<T>?[]> UnaryAsync<T>(IAsyncEngine e, string op, Tensor<T> x, Tensor<T> y,
        Tensor<T> g, CancellationToken ct)
        => new Tensor<T>?[] { await UnaryGradientAsync(e, op, x, y, g, ct).ConfigureAwait(false) };

    // The input gradient of y = op(x) for the output gradient g.
    private static async ValueTask<Tensor<T>> UnaryGradientAsync<T>(IAsyncEngine e, string op, Tensor<T> x, Tensor<T> y,
        Tensor<T> g, CancellationToken ct)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        T one = ops.One, two = ops.FromDouble(2.0);
        // 1 - t, as the async engine composes it.
        async ValueTask<Tensor<T>> OneMinus(Tensor<T> t)
            => await e.TensorAddScalarAsync(await e.TensorNegateAsync(t, ct).ConfigureAwait(false), one, ct).ConfigureAwait(false);

        Tensor<T> local; // dy/dx elementwise, or the gradient itself where noted
        switch (op)
        {
            case "TensorNegate":
                return await e.TensorNegateAsync(g, ct).ConfigureAwait(false);
            case "TensorExp":
                local = y;
                break;
            case "TensorLog":
                return await e.TensorDivideAsync(g, x, ct).ConfigureAwait(false);
            case "TensorSqrt":
                return await e.TensorDivideAsync(g, await e.TensorMultiplyScalarAsync(y, two, ct).ConfigureAwait(false), ct)
                    .ConfigureAwait(false);
            case "TensorSquare":
                local = await e.TensorMultiplyScalarAsync(x, two, ct).ConfigureAwait(false);
                break;
            case "TensorAbs":
                local = await e.TensorSignAsync(x, ct).ConfigureAwait(false);
                break;
            case "ReLU":
                // 1 where the output is positive, 0 where it is 0 (x <= 0), as the CPU backward's x > 0 mask.
                local = await e.TensorSignAsync(y, ct).ConfigureAwait(false);
                break;
            case "Sigmoid":
                local = await e.TensorMultiplyAsync(y, await OneMinus(y).ConfigureAwait(false), ct).ConfigureAwait(false);
                break;
            case "Tanh":
                local = await OneMinus(await e.TensorSquareAsync(y, ct).ConfigureAwait(false)).ConfigureAwait(false);
                break;
            case "Swish":
            {
                // d/dx x s(x) = s (1 + x (1 - s)).
                var s = await e.SigmoidAsync(x, ct).ConfigureAwait(false);
                var xOneMinus = await e.TensorMultiplyAsync(x, await OneMinus(s).ConfigureAwait(false), ct).ConfigureAwait(false);
                local = await e.TensorMultiplyAsync(s, await e.TensorAddScalarAsync(xOneMinus, one, ct).ConfigureAwait(false), ct)
                    .ConfigureAwait(false);
                break;
            }
            default:
                throw new InvalidOperationException($"No routed backward for {op}.");
        }
        return await e.TensorMultiplyAsync(g, local, ct).ConfigureAwait(false);
    }

    // y = act(a + b): the activation's gradient, passed to both inputs. ReLU, sigmoid and tanh read it off y; swish
    // needs the pre-activation a + b, recomputed.
    private static async ValueTask<Tensor<T>?[]> AddActivationAsync<T>(IAsyncEngine e, string activation, Tensor<T> a,
        Tensor<T> b, Tensor<T> y, Tensor<T> g, bool[] wanted, CancellationToken ct)
    {
        if (!wanted[0] && !wanted[1]) return new Tensor<T>?[2];
        var pre = activation == "Swish" ? await e.TensorAddAsync(a, b, ct).ConfigureAwait(false) : y; // ReLU, sigmoid, tanh read y
        var dPre = await UnaryGradientAsync(e, activation, pre, y, g, ct).ConfigureAwait(false);
        return new[] { wanted[0] ? dPre : null, wanted[1] ? (wanted[0] ? Copy(dPre) : dPre) : null };
    }

    // A second owner of a gradient: accumulation adds into a stored gradient in place.
    private static Tensor<T> Copy<T>(Tensor<T> t) => new(t.ToArray(), (int[])t._shape.Clone());

    private static async ValueTask<Tensor<T>?[]> BinaryAsync<T>(IAsyncEngine e, string op, Tensor<T> a, Tensor<T> b,
        Tensor<T> y, Tensor<T> g, bool[] wanted, CancellationToken ct)
    {
        Tensor<T>? ga = null, gb = null;
        switch (op)
        {
            case "TensorAdd":
                if (wanted[0]) ga = g;
                if (wanted[1]) gb = wanted[0] ? Copy(g) : g;
                break;
            case "TensorSubtract":
                if (wanted[0]) ga = g;
                if (wanted[1]) gb = await e.TensorNegateAsync(g, ct).ConfigureAwait(false);
                break;
            case "TensorMultiply":
                if (wanted[0]) ga = await e.TensorMultiplyAsync(g, b, ct).ConfigureAwait(false);
                if (wanted[1]) gb = await e.TensorMultiplyAsync(g, a, ct).ConfigureAwait(false);
                break;
            case "TensorDivide":
                // d(a/b)/da = 1/b; d(a/b)/db = -a/b^2 = -y/b.
                if (!wanted[0] && !wanted[1]) break;
                var gOverB = await e.TensorDivideAsync(g, b, ct).ConfigureAwait(false);
                if (wanted[0]) ga = gOverB;
                if (wanted[1])
                {
                    gb = await e.TensorNegateAsync(
                        await e.TensorMultiplyAsync(gOverB, y, ct).ConfigureAwait(false), ct).ConfigureAwait(false);
                    CorrectDivisorGradientRange(a, b, g, y, gOverB, gb);
                }
                break;
        }
        return new[] { ga, gb };
    }

    // Keep ordinary lanes on the async engine. Recompute only quotients that exhausted their exponent range.
    // Specialized per element type so the per-lane loop never goes through INumericOperations.
    private static void CorrectDivisorGradientRange<T>(Tensor<T> a, Tensor<T> b, Tensor<T> g,
        Tensor<T> y, Tensor<T> gOverB, Tensor<T> gradient)
    {
        if (typeof(T) == typeof(float))
        {
            CorrectDivisorGradientRangeSingle((Tensor<float>)(object)a, (Tensor<float>)(object)b,
                (Tensor<float>)(object)g, (Tensor<float>)(object)y, (Tensor<float>)(object)gOverB,
                (Tensor<float>)(object)gradient);
        }
        else if (typeof(T) == typeof(double))
        {
            CorrectDivisorGradientRangeDouble((Tensor<double>)(object)a, (Tensor<double>)(object)b,
                (Tensor<double>)(object)g, (Tensor<double>)(object)y, (Tensor<double>)(object)gOverB,
                (Tensor<double>)(object)gradient);
        }
    }

    private static void CorrectDivisorGradientRangeSingle(Tensor<float> a, Tensor<float> b, Tensor<float> g,
        Tensor<float> y, Tensor<float> gOverB, Tensor<float> gradient)
    {
        const double minNormal = 1.1754943508222875e-38;
        for (int i = 0; i < gradient.Length; i++)
        {
            if (!NeedsDivisorRangeCorrection(y.GetFlat(i), gOverB.GetFlat(i), gradient.GetFlat(i), minNormal, float.MaxValue)) continue;
            if (TryCorrectedDivisorGradient(a.GetFlat(i), b.GetFlat(i), g.GetFlat(i), doublePrecision: false, out double value))
                gradient.SetFlat(i, (float)value);
        }
    }

    private static void CorrectDivisorGradientRangeDouble(Tensor<double> a, Tensor<double> b, Tensor<double> g,
        Tensor<double> y, Tensor<double> gOverB, Tensor<double> gradient)
    {
        const double minNormal = 2.2250738585072014e-308;
        for (int i = 0; i < gradient.Length; i++)
        {
            if (!NeedsDivisorRangeCorrection(y.GetFlat(i), gOverB.GetFlat(i), gradient.GetFlat(i), minNormal, double.MaxValue)) continue;
            if (TryCorrectedDivisorGradient(a.GetFlat(i), b.GetFlat(i), g.GetFlat(i), doublePrecision: true, out double value))
                gradient.SetFlat(i, value);
        }
    }

    private static bool NeedsDivisorRangeCorrection(double q, double r, double result, double minNormal, double max) =>
        !(Math.Abs(q) >= minNormal && Math.Abs(r) >= minNormal && !double.IsInfinity(q) && !double.IsInfinity(r)
          && Math.Abs(result) >= minNormal && Math.Abs(result) < max);

    // -(x/d)(u/d) for one lane; false leaves the engine's value in place (non-finite or zero divisor inputs).
    private static bool TryCorrectedDivisorGradient(double x, double d, double u, bool doublePrecision, out double value)
    {
        value = 0;
        if (d == 0 || double.IsInfinity(d) || double.IsNaN(d) ||
            double.IsInfinity(x) || double.IsNaN(x) || double.IsInfinity(u) || double.IsNaN(u)) return false;
        if (x == 0 || u == 0)
        {
            value = -(x * u);
            return true;
        }
        // Two single-precision significands multiply exactly in double, with ample exponent range.
        value = doublePrecision ? DivisorGradientAtDoubleBoundary(x, d, u) : -(x * u) / (d * d);
        return true;
    }

    // For exceptional finite doubles, form the exact rational -a*g/b^2 and round once, ties to even.
    // This also distinguishes MaxValue from genuine overflow when two separately rounded quotients cannot.
    private static double DivisorGradientAtDoubleBoundary(double a, double b, double g)
    {
        static long Significand(double value, out int exponent)
        {
            long bits = BitConverter.DoubleToInt64Bits(Math.Abs(value));
            int biased = (int)(bits >> 52);
            exponent = Math.Max(1, biased) - 1075;
            return (bits & 0xfffffffffffffL) | (biased == 0 ? 0L : 1L << 52);
        }

        static int BitLength(BigInteger n)
        {
            var bytes = n.ToByteArray();
            int bits = 8 * (bytes.Length - 1);
            for (int high = bytes[bytes.Length - 1]; high != 0; high >>= 1) bits++;
            return bits;
        }

        var numerator = (BigInteger)Significand(a, out int ea) * Significand(g, out int eg);
        BigInteger divisor = Significand(b, out int eb);
        var denominator = divisor * divisor;
        int scale = ea + eg - 2 * eb;
        int power = BitLength(numerator) - BitLength(denominator);
        if ((numerator << Math.Max(0, -power)) < (denominator << Math.Max(0, power))) power--;
        int exponent = power + scale;
        double sign = (a < 0) == (g < 0) ? -1d : 1d;
        if (exponent > 1023) return sign * double.PositiveInfinity;
        if (exponent < -1075) return sign * 0d;
        int unit = Math.Max(-1074, exponent - 52);
        int shift = scale - unit;
        numerator <<= Math.Max(0, shift);
        denominator <<= Math.Max(0, -shift);
        var rounded = BigInteger.DivRem(numerator, denominator, out var remainder);
        int halfway = (remainder << 1).CompareTo(denominator);
        if (halfway > 0 || (halfway == 0 && !rounded.IsEven)) rounded++;
        return sign * (double)rounded * Math.Pow(2, unit);
    }

    // C = A B: dA = dC B^T, dB = A^T dC.
    private static async ValueTask<Tensor<T>?[]> MatMulAsync<T>(IAsyncEngine e, Tensor<T> a, Tensor<T> b, Tensor<T> g,
        bool[] wanted, CancellationToken ct)
    {
        Tensor<T>? ga = null, gb = null;
        if (wanted[0])
            ga = await e.TensorMatMulAsync(g, await e.TensorTransposeAsync(b, ct).ConfigureAwait(false), ct).ConfigureAwait(false);
        if (wanted[1])
            gb = await e.TensorMatMulAsync(await e.TensorTransposeAsync(a, ct).ConfigureAwait(false), g, ct).ConfigureAwait(false);
        return new[] { ga, gb };
    }
}
