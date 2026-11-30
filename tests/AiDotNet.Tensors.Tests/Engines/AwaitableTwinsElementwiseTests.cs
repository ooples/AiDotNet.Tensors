// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// The elementwise family's async twins (activations, special functions, binary special functions, IEEE
/// classification): the operands, the CPU's synchronous answer, and how closely each WebGPU kernel follows it.
/// </summary>
internal static class ElementwiseTwinCases
{
    internal sealed class Case
    {
        public Case(string name, Func<IAsyncEngine, ValueTask<Tensor<float>>> run, Func<CpuEngine, Tensor<float>> expected,
            float absolute, float relative)
        {
            Name = name;
            Run = run;
            Expected = expected;
            Absolute = absolute;
            Relative = relative;
        }

        public string Name { get; }
        public Func<IAsyncEngine, ValueTask<Tensor<float>>> Run { get; }
        public Func<CpuEngine, Tensor<float>> Expected { get; }

        /// <summary>How far the WebGPU kernel may be from the CPU: |expected - actual| &lt;= Absolute + Relative * |expected|.</summary>
        public float Absolute { get; }
        public float Relative { get; }
    }

    internal sealed class MaskCase
    {
        public MaskCase(string name, Func<IAsyncEngine, ValueTask<Tensor<Bit>>> run, Func<CpuEngine, Tensor<Bit>> expected)
        {
            Name = name;
            Run = run;
            Expected = expected;
        }

        public string Name { get; }
        public Func<IAsyncEngine, ValueTask<Tensor<Bit>>> Run { get; }
        public Func<CpuEngine, Tensor<Bit>> Expected { get; }
    }

    private static Tensor<float> Make(int[] shape, Func<int, float> value)
    {
        int n = shape.Aggregate(1, (x, y) => x * y);
        return new Tensor<float>(Enumerable.Range(0, n).Select(value).ToArray(), shape);
    }

    internal static Tensor<float> Wave(int seed, float scale, params int[] shape)
        => Make(shape, i => scale * (float)Math.Sin(seed + 0.61 * i));

    internal static Tensor<float> Between(int seed, float low, float high, params int[] shape)
        => Make(shape, i => low + (high - low) * (float)Math.Abs(Math.Sin(seed + 0.37 * i)));

    // Bounded away from zero, either sign: a divisor, or a sign source with no zero to argue about.
    internal static Tensor<float> NonZero(int seed, float scale, params int[] shape)
        => Make(shape, i =>
        {
            double s = Math.Sin(seed + 0.61 * i);
            return (float)((s < 0 ? -1 : 1) * (0.3 + scale * Math.Abs(s)));
        });

    // A divisor with the cases IEngine defines specially: +0 and -0 (fmod and remainder give 0 there) and NaN.
    internal static Tensor<float> WithZeroDivisors(int seed, float scale, params int[] shape)
        => Make(shape, i => i % 4 == 1 ? (i % 8 == 1 ? 0f : -0f) : i % 11 == 5 ? float.NaN
            : (float)((Math.Sin(seed + 0.61 * i) < 0 ? -1 : 1) * (0.3 + scale * Math.Abs(Math.Sin(seed + 0.61 * i)))));

    internal static readonly float[] Specials =
    {
        float.NaN, float.PositiveInfinity, float.NegativeInfinity, 0f, -0f, float.MaxValue, -float.MaxValue,
        float.Epsilon, -float.Epsilon, 1f, -1f, 1e-30f, 3.5f,
        // NaN with its sign bit set: copysign must still treat it as not negative.
        BitConverter.ToSingle(BitConverter.GetBytes(unchecked((int)0xFFC00000u)), 0),
    };

    // Every third element a special value, the rest ordinary.
    internal static Tensor<float> WithSpecials(int seed, params int[] shape)
        => Make(shape, i => i % 3 == 0 ? Specials[(i / 3) % Specials.Length] : 4f * (float)Math.Sin(seed + 0.61 * i));

    // A Lgamma / digamma argument: positive, and negative between the poles.
    internal static Tensor<float> GammaArgument(int seed, params int[] shape)
        => Make(shape, i =>
        {
            double s = Math.Abs(Math.Sin(seed + 0.37 * i));
            return i % 4 == 3 ? (float)(-(i % 5) - 0.2 - 0.6 * s) : (float)(0.1 + 9.9 * s);
        });

    // Zeros in x, as xlogy defines x * log(y) as 0 there.
    internal static Tensor<float> WithZeros(int seed, params int[] shape)
        => Make(shape, i => i % 5 == 0 ? 0f : 3f * (float)Math.Sin(seed + 0.61 * i));

    /// <summary>
    /// Every float twin, on operands of <paramref name="shape"/>. The tolerances are the WebGPU kernels' own: the
    /// WGSL builtins (exp, log, tanh, pow) are accurate to a few ulp at best, and the special functions are the
    /// polynomial approximations documented in WebGpuParity210Kernels.
    /// </summary>
    internal static List<Case> Floats(int[] shape)
    {
        var signed = Wave(1, 6f, shape);
        var positive = Between(2, 0.25f, 2.5f, shape);
        var unit = Wave(3, 0.97f, shape);
        var gamma = GammaArgument(4, shape);
        var a = Wave(5, 5f, shape);
        var b = Wave(6, 5f, shape);
        var divisor = WithZeroDivisors(7, 2f, shape);
        var signSource = WithSpecials(13, shape);
        var exponent = Wave(8, 3f, shape);
        var integral = Make(shape, i => (i % 7) - 3f);
        var x = WithZeros(9, shape);
        var y = Between(10, 0.05f, 6f, shape);
        var y1 = Between(11, -0.9f, 6f, shape);
        var special = WithSpecials(12, shape);
        return new List<Case>
        {
            new("gelu", e => e.GELUAsync(signed), c => c.GELU(signed), 2e-6f, 1e-5f),
            new("mish", e => e.MishAsync(signed), c => c.Mish(signed), 2e-6f, 1e-5f),
            new("elu", e => e.ELUAsync(signed, 0.7), c => c.ELU(signed, 0.7), 2e-6f, 1e-5f),
            new("elu default", e => e.ELUAsync(signed), c => c.ELU(signed), 2e-6f, 1e-5f),
            new("softplus", e => e.SoftplusAsync(signed), c => c.Softplus(signed), 2e-6f, 1e-5f),
            new("sign", e => e.TensorSignAsync(special), c => c.TensorSign(special), 0f, 0f),
            new("power 2.5", e => e.TensorPowerAsync(positive, 2.5f), c => c.TensorPower(positive, 2.5f), 0f, 1e-5f),
            new("power -1.5", e => e.TensorPowerAsync(positive, -1.5f), c => c.TensorPower(positive, -1.5f), 0f, 1e-5f),
            new("power 3", e => e.TensorPowerAsync(signed, 3f), c => c.TensorPower(signed, 3f), 0f, 1e-5f),
            new("power 2", e => e.TensorPowerAsync(signed, 2f), c => c.TensorPower(signed, 2f), 0f, 0f),
            new("erfc", e => e.TensorErfcAsync(a), c => c.TensorErfc(a), 1e-6f, 1e-5f),
            new("erfinv", e => e.TensorErfinvAsync(unit), c => c.TensorErfinv(unit), 1e-6f, 1e-5f),
            // Lanczos in float32: (t + 0.5) log(hi) - hi + log(sum) cancels terms of magnitude ~10 down to the result, so
            // near lgamma's zeros (x = 1, 2) the error is a few ulp of 10, not of the result (measured 1.8e-6 at 0.068).
            new("lgamma", e => e.TensorLgammaAsync(gamma), c => c.TensorLgamma(gamma), 1e-5f, 1e-5f),
            // The recurrence sums up to six 1/x terms (|1/x| to 10 at x = 0.1) before the asymptotic series, all in float32,
            // and they cancel near digamma's zero at 1.4616: an absolute error of several ulp of 10 (measured 6.3e-6 at -0.243).
            new("digamma", e => e.TensorDigammaAsync(gamma), c => c.TensorDigamma(gamma), 3e-5f, 1e-5f),
            new("i0", e => e.TensorI0Async(signed), c => c.TensorI0(signed), 1e-6f, 1e-5f),
            new("i1", e => e.TensorI1Async(signed), c => c.TensorI1(signed), 1e-6f, 1e-5f),
            new("i0e", e => e.TensorI0eAsync(a), c => c.TensorI0e(a), 1e-6f, 1e-5f),
            new("i1e", e => e.TensorI1eAsync(a), c => c.TensorI1e(a), 1e-6f, 1e-5f),
            new("hypot", e => e.TensorHypotAsync(a, b), c => c.TensorHypot(a, b), 0f, 1e-5f),
            // Sign sources include -0, +0, NaN and the infinities; magnitudes include them too.
            new("copysign", e => e.TensorCopysignAsync(special, signSource), c => c.TensorCopysign(special, signSource), 0f, 0f),
            // Finite magnitudes against the special sign sources: a NaN source (either sign bit) gives +|a|, which the
            // case above cannot show, since its magnitude is NaN wherever its sign source is.
            new("copysign finite magnitude", e => e.TensorCopysignAsync(a, signSource), c => c.TensorCopysign(a, signSource),
                0f, 0f),
            new("fmod", e => e.TensorFmodAsync(a, divisor), c => c.TensorFmod(a, divisor), 1e-6f, 1e-5f),
            new("remainder", e => e.TensorRemainderAsync(a, divisor), c => c.TensorRemainder(a, divisor), 1e-6f, 1e-5f),
            new("float power", e => e.TensorFloatPowerAsync(positive, exponent), c => c.TensorFloatPower(positive, exponent), 0f, 1e-5f),
            new("float power, negative base", e => e.TensorFloatPowerAsync(signed, integral), c => c.TensorFloatPower(signed, integral), 0f, 1e-5f),
            new("logaddexp", e => e.TensorLogAddExpAsync(a, b), c => c.TensorLogAddExp(a, b), 1e-6f, 1e-5f),
            new("logaddexp2", e => e.TensorLogAddExp2Async(a, b), c => c.TensorLogAddExp2(a, b), 1e-6f, 1e-5f),
            new("xlogy", e => e.TensorXlogyAsync(x, y), c => c.TensorXlogy(x, y), 1e-6f, 1e-5f),
            new("xlog1py", e => e.TensorXlog1pyAsync(x, y1), c => c.TensorXlog1py(x, y1), 1e-6f, 1e-5f),
            new("nan_to_num", e => e.TensorNanToNumAsync(special), c => c.TensorNanToNum(special), 0f, 0f),
            new("nan_to_num values", e => e.TensorNanToNumAsync(special, 1.5, 7.0, -9.0), c => c.TensorNanToNum(special, 1.5, 7.0, -9.0), 0f, 0f),
        };
    }

    internal static List<MaskCase> Masks(int[] shape)
    {
        var special = WithSpecials(12, shape);
        return new List<MaskCase>
        {
            new("isfinite", e => e.TensorIsFiniteAsync(special), c => c.TensorIsFinite(special)),
            new("isnan", e => e.TensorIsNanAsync(special), c => c.TensorIsNan(special)),
            new("isinf", e => e.TensorIsInfAsync(special), c => c.TensorIsInf(special)),
        };
    }

    // NaN matches NaN, an infinity only itself, and a zero keeps its sign where the tolerance is exact.
    internal static string? Mismatch(float expected, float actual, float absolute, float relative)
    {
        if (float.IsNaN(expected)) return float.IsNaN(actual) ? null : "expected NaN";
        if (float.IsInfinity(expected)) return expected.Equals(actual) ? null : "expected an infinity";
        if (absolute == 0f && relative == 0f)
            return BitConverter.ToInt32(BitConverter.GetBytes(expected), 0) == BitConverter.ToInt32(BitConverter.GetBytes(actual), 0)
                ? null : "not bit-exact";
        return Math.Abs((double)expected - actual) <= absolute + relative * Math.Abs((double)expected) ? null : "outside tolerance";
    }

    internal static void AssertMatches(string name, Tensor<float> expected, Tensor<float> actual, float absolute, float relative)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var e = expected.ToArray();
        var a = actual.ToArray();
        for (int i = 0; i < e.Length; i++)
        {
            var why = Mismatch(e[i], a[i], absolute, relative);
            Assert.True(why is null, $"{name} element {i}: expected {e[i]:R}, got {a[i]:R} ({why})");
        }
    }
}

/// <summary>The CPU engine answers each twin with its synchronous result, in a task already complete.</summary>
public sealed class AwaitableTwinsElementwiseCpuTests
{
    [Fact]
    public void Every_twin_returns_the_synchronous_result_already_complete()
    {
        IAsyncEngine engine = new CpuEngine();
        var cpu = new CpuEngine();
        var shape = new[] { 3, 7 };
        foreach (var c in ElementwiseTwinCases.Floats(shape))
        {
            var task = c.Run(engine);
            Assert.True(task.IsCompletedSuccessfully, c.Name);
            ElementwiseTwinCases.AssertMatches(c.Name, c.Expected(cpu), task.Result, 0f, 0f);
        }
        foreach (var c in ElementwiseTwinCases.Masks(shape))
        {
            var task = c.Run(engine);
            Assert.True(task.IsCompletedSuccessfully, c.Name);
            var expected = c.Expected(cpu);
            var actual = task.Result;
            Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
            Assert.Equal(expected.ToArray(), actual.ToArray());
        }
    }

    [Fact]
    public void A_cancelled_token_stops_each_twin_before_it_computes()
    {
        IAsyncEngine engine = new CpuEngine();
        var x = ElementwiseTwinCases.Wave(1, 2f, 4);
        using var source = new CancellationTokenSource();
        source.Cancel();
        Assert.Throws<OperationCanceledException>(() => { engine.GELUAsync(x, source.Token); });
        Assert.Throws<OperationCanceledException>(() => { engine.TensorPowerAsync(x, 3f, source.Token); });
        Assert.Throws<OperationCanceledException>(() => { engine.TensorHypotAsync(x, x, source.Token); });
        Assert.Throws<OperationCanceledException>(() => { engine.TensorIsNanAsync(x, source.Token); });
        Assert.Throws<OperationCanceledException>(() => { engine.TensorNanToNumAsync(x, cancellationToken: source.Token); });
    }

    [Fact]
    public async Task The_counting_engine_forwards_each_twin_once()
    {
        var counting = new CountingAsyncEngine(new CpuEngine());
        var shape = new[] { 5 };
        var floats = ElementwiseTwinCases.Floats(shape);
        var masks = ElementwiseTwinCases.Masks(shape);
        foreach (var c in floats) await c.Run(counting);
        foreach (var c in masks) await c.Run(counting);
        Assert.Equal(floats.Count + masks.Count, counting.Calls);
    }
}

/// <summary>
/// The twins on <see cref="AwaitableGpuTensorEngine"/> over a host-array backend: which go to the backend (one kernel
/// each), and which the CPU engine answers.
/// </summary>
public sealed class AwaitableTwinsElementwiseHostTests
{
    [Fact]
    public async Task Each_float_twin_runs_one_backend_kernel_and_matches_the_cpu()
    {
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        var cpu = new CpuEngine();
        var shape = new[] { 3, 11 };
        foreach (var c in ElementwiseTwinCases.Floats(shape))
        {
            int before = backend.Kernels;
            var actual = await c.Run(engine);
            Assert.True(backend.Kernels == before + 1, $"{c.Name} ran {backend.Kernels - before} kernels");
            // The host kernels compute in double, so they agree with the CPU to float rounding.
            var exact = c.Absolute == 0f && c.Relative == 0f;
            ElementwiseTwinCases.AssertMatches(c.Name, c.Expected(cpu), actual, exact ? 0f : 1e-6f, exact ? 0f : 1e-5f);
        }
        foreach (var c in ElementwiseTwinCases.Masks(shape))
        {
            int before = backend.Kernels;
            var actual = await c.Run(engine);
            Assert.True(backend.Kernels == before + 1, $"{c.Name} ran {backend.Kernels - before} kernels");
            Assert.Equal(shape, actual.Shape.ToArray());
            Assert.Equal(c.Expected(cpu).ToArray(), actual.ToArray());
        }
        Assert.Equal(0, backend.LiveBuffers);
    }

    [Fact]
    public async Task Doubles_mismatched_shapes_empty_tensors_and_a_tape_go_to_the_cpu()
    {
        var backend = new HostAwaitableBackend { SupportsFloat64 = true };
        using var engine = new AwaitableGpuTensorEngine(backend);
        var cpu = new CpuEngine();

        // No Float64 kernel in this family, even on a device with doubles.
        var d = new Tensor<double>(new[] { -1.5, 0.25, 2.0, double.NaN }, new[] { 4 });
        Assert.Equal(cpu.GELU(d).ToArray(), (await engine.GELUAsync(d)).ToArray());
        Assert.Equal(cpu.TensorErfc(d).ToArray(), (await engine.TensorErfcAsync(d)).ToArray());
        Assert.Equal(cpu.TensorHypot(d, d).ToArray(), (await engine.TensorHypotAsync(d, d)).ToArray());
        Assert.Equal(cpu.TensorPower(d, 3.0).ToArray(), (await engine.TensorPowerAsync(d, 3.0)).ToArray());
        Assert.Equal(cpu.TensorIsNan(d).ToArray(), (await engine.TensorIsNanAsync(d)).ToArray());
        Assert.Equal(cpu.TensorNanToNum(d).ToArray(), (await engine.TensorNanToNumAsync(d)).ToArray());

        // Operands of different shapes, even of one element count, are the CPU's to answer: it refuses them, and so
        // does the twin, rather than letting the kernel pair elements of unrelated positions.
        var matrix = ElementwiseTwinCases.Wave(1, 3f, 2, 3);
        var transposed = ElementwiseTwinCases.NonZero(2, 1f, 3, 2);
        Assert.Throws<ArgumentException>(() => cpu.TensorFmod(matrix, transposed));
        await Assert.ThrowsAsync<ArgumentException>(async () => await engine.TensorFmodAsync(matrix, transposed));
        await Assert.ThrowsAsync<ArgumentException>(async () => await engine.TensorLogAddExpAsync(matrix, transposed));

        // Empty tensors.
        var empty = new Tensor<float>(new[] { 0 });
        Assert.Equal(0, (await engine.MishAsync(empty)).Length);
        Assert.Equal(0, (await engine.TensorIsFiniteAsync(empty)).Length);
        Assert.Equal(0, (await engine.TensorNanToNumAsync(empty)).Length);

        Assert.Equal(0, backend.Kernels);
        Assert.Equal(0, backend.Allocations);

        // Under a tape the CPU computes, so the operation is recorded.
        var x = ElementwiseTwinCases.Wave(3, 2f, 5);
        using (var tape = new GradientTape<float>())
        {
            var y = await engine.SoftplusAsync(x);
            ElementwiseTwinCases.AssertMatches("softplus on tape", cpu.Softplus(x), y, 0f, 0f);
            var gradient = tape.ComputeGradients(cpu.ReduceSum(y, null), new[] { x });
            // d softplus / dx is the logistic.
            ElementwiseTwinCases.AssertMatches("softplus gradient", cpu.Sigmoid(x), gradient[x], 1e-6f, 1e-5f);
        }
        Assert.Equal(0, backend.Kernels);
    }

    [Fact]
    public async Task A_kernel_the_device_lacks_leaves_the_answer_to_the_cpu()
    {
        var backend = new HostAwaitableBackend { Unsupported = true };
        using var engine = new AwaitableGpuTensorEngine(backend);
        var cpu = new CpuEngine();
        var shape = new[] { 9 };
        foreach (var c in ElementwiseTwinCases.Floats(shape))
            ElementwiseTwinCases.AssertMatches(c.Name, c.Expected(cpu), await c.Run(engine), 0f, 0f);
        foreach (var c in ElementwiseTwinCases.Masks(shape))
            Assert.Equal(c.Expected(cpu).ToArray(), (await c.Run(engine)).ToArray());
        Assert.Equal(0, backend.LiveBuffers);
    }
}

// Host references of the family's kernels, computed in double. The special functions have no closed form here,
// so their host kernel evaluates the CPU engine's reference on the buffer's contents.
internal sealed partial class HostAwaitableBackend
{
    private static double Softplus(double x) => x > 20.0 ? x : Math.Log(1.0 + Math.Exp(x));

    private static bool Finite(float x) => !float.IsNaN(x) && !float.IsInfinity(x);

    private Task ByCpu(IGpuBuffer input, IGpuBuffer output, int size, Func<CpuEngine, Tensor<float>, Tensor<float>> reference)
        => Run(() =>
        {
            var x = new Tensor<float>(Data(input).Take(size).ToArray(), new[] { size });
            Array.Copy(reference(new CpuEngine(), x).ToArray(), Data(output), size);
        });

    public Task GeLUAsync(IGpuBuffer input, IGpuBuffer output, int size)
        => Unary(input, output, size, x => (float)(0.5 * x * (1.0 + Math.Tanh(Math.Sqrt(2.0 / Math.PI) * (x + 0.044715 * x * x * x)))));
    public Task MishAsync(IGpuBuffer input, IGpuBuffer output, int size) => Unary(input, output, size, x => (float)(x * Math.Tanh(Softplus(x))));
    public Task SoftplusAsync(IGpuBuffer input, IGpuBuffer output, int size) => Unary(input, output, size, x => (float)Softplus(x));
    public Task SignAsync(IGpuBuffer input, IGpuBuffer output, int size) => Unary(input, output, size, x => x > 0f ? 1f : x < 0f ? -1f : 0f);
    public Task ELUAsync(IGpuBuffer input, IGpuBuffer output, int size, float alpha)
        => Unary(input, output, size, x => x > 0f ? x : (float)(alpha * (Math.Exp(x) - 1.0)));
    public Task PowerAsync(IGpuBuffer input, IGpuBuffer output, float exponent, int size) => Unary(input, output, size, x => (float)Math.Pow(x, exponent));
    public Task Parity210ErfcAsync(IGpuBuffer input, IGpuBuffer output, int size) => ByCpu(input, output, size, (c, x) => c.TensorErfc(x));
    public Task Parity210ErfinvAsync(IGpuBuffer input, IGpuBuffer output, int size) => ByCpu(input, output, size, (c, x) => c.TensorErfinv(x));
    public Task Parity210LgammaAsync(IGpuBuffer input, IGpuBuffer output, int size) => ByCpu(input, output, size, (c, x) => c.TensorLgamma(x));
    public Task Parity210DigammaAsync(IGpuBuffer input, IGpuBuffer output, int size) => ByCpu(input, output, size, (c, x) => c.TensorDigamma(x));
    public Task Parity210I0Async(IGpuBuffer input, IGpuBuffer output, int size) => ByCpu(input, output, size, (c, x) => c.TensorI0(x));
    public Task Parity210I1Async(IGpuBuffer input, IGpuBuffer output, int size) => ByCpu(input, output, size, (c, x) => c.TensorI1(x));
    public Task Parity210I0eAsync(IGpuBuffer input, IGpuBuffer output, int size) => ByCpu(input, output, size, (c, x) => c.TensorI0e(x));
    public Task Parity210I1eAsync(IGpuBuffer input, IGpuBuffer output, int size) => ByCpu(input, output, size, (c, x) => c.TensorI1e(x));
    public Task Parity210IsFiniteAsync(IGpuBuffer input, IGpuBuffer output, int size) => Unary(input, output, size, x => Finite(x) ? 1f : 0f);
    public Task Parity210IsNanAsync(IGpuBuffer input, IGpuBuffer output, int size) => Unary(input, output, size, x => float.IsNaN(x) ? 1f : 0f);
    public Task Parity210IsInfAsync(IGpuBuffer input, IGpuBuffer output, int size) => Unary(input, output, size, x => float.IsInfinity(x) ? 1f : 0f);
    public Task Parity210HypotAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size)
        => Binary(a, b, output, size, (x, y) => (float)Math.Sqrt((double)x * x + (double)y * y));
    public Task Parity210CopysignAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size)
        => Binary(a, b, output, size, (x, y) => y < 0f ? -Math.Abs(x) : Math.Abs(x));
    public Task Parity210FmodAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size)
        => Binary(a, b, output, size, (x, y) => y == 0f ? 0f : x % y);
    public Task Parity210RemainderAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size)
        => Binary(a, b, output, size, (x, y) => y == 0f ? 0f : (float)(x - Math.Floor((double)x / y) * y));
    public Task Parity210FloatPowerAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) => Binary(a, b, output, size, (x, y) => (float)Math.Pow(x, y));
    public Task Parity210LogAddExpAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size)
        => Binary(a, b, output, size, (x, y) => (float)(Math.Max(x, y) + Math.Log(1.0 + Math.Exp(-Math.Abs((double)x - y)))));
    public Task Parity210LogAddExp2Async(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size)
        => Binary(a, b, output, size, (x, y) => (float)(Math.Max(x, y) + Math.Log(1.0 + Math.Pow(2.0, -Math.Abs((double)x - y))) / Math.Log(2.0)));
    public Task Parity210XlogyAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size)
        => Binary(a, b, output, size, (x, y) => x == 0f ? 0f : (float)(x * Math.Log(y)));
    public Task Parity210Xlog1pyAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size)
        => Binary(a, b, output, size, (x, y) => x == 0f ? 0f : (float)(x * Math.Log(1.0 + y)));
    public Task Parity210NanToNumAsync(IGpuBuffer input, IGpuBuffer output, int size, float nanValue, float positiveInfinityValue,
        float negativeInfinityValue)
        => Unary(input, output, size, x => float.IsNaN(x) ? nanValue
            : float.IsPositiveInfinity(x) ? positiveInfinityValue
            : float.IsNegativeInfinity(x) ? negativeInfinityValue : x);
}

internal sealed partial class CountingAsyncEngine
{
    public ValueTask<Tensor<T>> GELUAsync<T>(Tensor<T> tensor, CancellationToken ct = default) => Next().GELUAsync(tensor, ct);
    public ValueTask<Tensor<T>> MishAsync<T>(Tensor<T> tensor, CancellationToken ct = default) => Next().MishAsync(tensor, ct);
    public ValueTask<Tensor<T>> ELUAsync<T>(Tensor<T> tensor, double alpha = 1.0, CancellationToken ct = default) => Next().ELUAsync(tensor, alpha, ct);
    public ValueTask<Tensor<T>> SoftplusAsync<T>(Tensor<T> input, CancellationToken ct = default) => Next().SoftplusAsync(input, ct);
    public ValueTask<Tensor<T>> TensorSignAsync<T>(Tensor<T> tensor, CancellationToken ct = default) => Next().TensorSignAsync(tensor, ct);
    public ValueTask<Tensor<T>> TensorPowerAsync<T>(Tensor<T> tensor, T exponent, CancellationToken ct = default) => Next().TensorPowerAsync(tensor, exponent, ct);
    public ValueTask<Tensor<T>> TensorErfcAsync<T>(Tensor<T> tensor, CancellationToken ct = default) => Next().TensorErfcAsync(tensor, ct);
    public ValueTask<Tensor<T>> TensorErfinvAsync<T>(Tensor<T> tensor, CancellationToken ct = default) => Next().TensorErfinvAsync(tensor, ct);
    public ValueTask<Tensor<T>> TensorLgammaAsync<T>(Tensor<T> tensor, CancellationToken ct = default) => Next().TensorLgammaAsync(tensor, ct);
    public ValueTask<Tensor<T>> TensorDigammaAsync<T>(Tensor<T> tensor, CancellationToken ct = default) => Next().TensorDigammaAsync(tensor, ct);
    public ValueTask<Tensor<T>> TensorI0Async<T>(Tensor<T> tensor, CancellationToken ct = default) => Next().TensorI0Async(tensor, ct);
    public ValueTask<Tensor<T>> TensorI1Async<T>(Tensor<T> tensor, CancellationToken ct = default) => Next().TensorI1Async(tensor, ct);
    public ValueTask<Tensor<T>> TensorI0eAsync<T>(Tensor<T> tensor, CancellationToken ct = default) => Next().TensorI0eAsync(tensor, ct);
    public ValueTask<Tensor<T>> TensorI1eAsync<T>(Tensor<T> tensor, CancellationToken ct = default) => Next().TensorI1eAsync(tensor, ct);
    public ValueTask<Tensor<T>> TensorHypotAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken ct = default) => Next().TensorHypotAsync(a, b, ct);
    public ValueTask<Tensor<T>> TensorCopysignAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken ct = default) => Next().TensorCopysignAsync(a, b, ct);
    public ValueTask<Tensor<T>> TensorFmodAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken ct = default) => Next().TensorFmodAsync(a, b, ct);
    public ValueTask<Tensor<T>> TensorRemainderAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken ct = default) => Next().TensorRemainderAsync(a, b, ct);
    public ValueTask<Tensor<T>> TensorFloatPowerAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken ct = default) => Next().TensorFloatPowerAsync(a, b, ct);
    public ValueTask<Tensor<T>> TensorLogAddExpAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken ct = default) => Next().TensorLogAddExpAsync(a, b, ct);
    public ValueTask<Tensor<T>> TensorLogAddExp2Async<T>(Tensor<T> a, Tensor<T> b, CancellationToken ct = default) => Next().TensorLogAddExp2Async(a, b, ct);
    public ValueTask<Tensor<T>> TensorXlogyAsync<T>(Tensor<T> x, Tensor<T> y, CancellationToken ct = default) => Next().TensorXlogyAsync(x, y, ct);
    public ValueTask<Tensor<T>> TensorXlog1pyAsync<T>(Tensor<T> x, Tensor<T> y, CancellationToken ct = default) => Next().TensorXlog1pyAsync(x, y, ct);
    public ValueTask<Tensor<Bit>> TensorIsFiniteAsync<T>(Tensor<T> tensor, CancellationToken ct = default) => Next().TensorIsFiniteAsync(tensor, ct);
    public ValueTask<Tensor<Bit>> TensorIsNanAsync<T>(Tensor<T> tensor, CancellationToken ct = default) => Next().TensorIsNanAsync(tensor, ct);
    public ValueTask<Tensor<Bit>> TensorIsInfAsync<T>(Tensor<T> tensor, CancellationToken ct = default) => Next().TensorIsInfAsync(tensor, ct);
    public ValueTask<Tensor<T>> TensorNanToNumAsync<T>(Tensor<T> tensor, double? nan = null, double? posinf = null, double? neginf = null, CancellationToken ct = default)
        => Next().TensorNanToNumAsync(tensor, nan, posinf, neginf, ct);
}

internal sealed partial class CountingAwaitableBackend
{
    public Task GeLUAsync(IGpuBuffer input, IGpuBuffer output, int size) => Count(_inner.GeLUAsync(input, output, size));
    public Task MishAsync(IGpuBuffer input, IGpuBuffer output, int size) => Count(_inner.MishAsync(input, output, size));
    public Task SoftplusAsync(IGpuBuffer input, IGpuBuffer output, int size) => Count(_inner.SoftplusAsync(input, output, size));
    public Task SignAsync(IGpuBuffer input, IGpuBuffer output, int size) => Count(_inner.SignAsync(input, output, size));
    public Task ELUAsync(IGpuBuffer input, IGpuBuffer output, int size, float alpha) => Count(_inner.ELUAsync(input, output, size, alpha));
    public Task PowerAsync(IGpuBuffer input, IGpuBuffer output, float exponent, int size) => Count(_inner.PowerAsync(input, output, exponent, size));
    public Task Parity210ErfcAsync(IGpuBuffer input, IGpuBuffer output, int size) => Count(_inner.Parity210ErfcAsync(input, output, size));
    public Task Parity210ErfinvAsync(IGpuBuffer input, IGpuBuffer output, int size) => Count(_inner.Parity210ErfinvAsync(input, output, size));
    public Task Parity210LgammaAsync(IGpuBuffer input, IGpuBuffer output, int size) => Count(_inner.Parity210LgammaAsync(input, output, size));
    public Task Parity210DigammaAsync(IGpuBuffer input, IGpuBuffer output, int size) => Count(_inner.Parity210DigammaAsync(input, output, size));
    public Task Parity210I0Async(IGpuBuffer input, IGpuBuffer output, int size) => Count(_inner.Parity210I0Async(input, output, size));
    public Task Parity210I1Async(IGpuBuffer input, IGpuBuffer output, int size) => Count(_inner.Parity210I1Async(input, output, size));
    public Task Parity210I0eAsync(IGpuBuffer input, IGpuBuffer output, int size) => Count(_inner.Parity210I0eAsync(input, output, size));
    public Task Parity210I1eAsync(IGpuBuffer input, IGpuBuffer output, int size) => Count(_inner.Parity210I1eAsync(input, output, size));
    public Task Parity210IsFiniteAsync(IGpuBuffer input, IGpuBuffer output, int size) => Count(_inner.Parity210IsFiniteAsync(input, output, size));
    public Task Parity210IsNanAsync(IGpuBuffer input, IGpuBuffer output, int size) => Count(_inner.Parity210IsNanAsync(input, output, size));
    public Task Parity210IsInfAsync(IGpuBuffer input, IGpuBuffer output, int size) => Count(_inner.Parity210IsInfAsync(input, output, size));
    public Task Parity210HypotAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) => Count(_inner.Parity210HypotAsync(a, b, output, size));
    public Task Parity210CopysignAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) => Count(_inner.Parity210CopysignAsync(a, b, output, size));
    public Task Parity210FmodAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) => Count(_inner.Parity210FmodAsync(a, b, output, size));
    public Task Parity210RemainderAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) => Count(_inner.Parity210RemainderAsync(a, b, output, size));
    public Task Parity210FloatPowerAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) => Count(_inner.Parity210FloatPowerAsync(a, b, output, size));
    public Task Parity210LogAddExpAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) => Count(_inner.Parity210LogAddExpAsync(a, b, output, size));
    public Task Parity210LogAddExp2Async(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) => Count(_inner.Parity210LogAddExp2Async(a, b, output, size));
    public Task Parity210XlogyAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) => Count(_inner.Parity210XlogyAsync(a, b, output, size));
    public Task Parity210Xlog1pyAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) => Count(_inner.Parity210Xlog1pyAsync(a, b, output, size));
    public Task Parity210NanToNumAsync(IGpuBuffer input, IGpuBuffer output, int size, float nanValue, float positiveInfinityValue, float negativeInfinityValue)
        => Count(_inner.Parity210NanToNumAsync(input, output, size, nanValue, positiveInfinityValue, negativeInfinityValue));
}

#if NET7_0_OR_GREATER
/// <summary>
/// The twins on the real WebGPU device (Dawn): each runs its kernel there, and matches the CPU within the kernel's
/// accuracy. Sizes straddle the 256-wide workgroup: one element, a full workgroup, one past it, and a ragged tail.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class AwaitableTwinsElementwiseDawnTests
{
    private static async Task<(AwaitableGpuTensorEngine Engine, CountingAwaitableBackend Counter)> StartAsync()
    {
        DirectGpu.DawnHostedWebGpu.BackendOrSkip();
        var backend = new AiDotNet.Tensors.Engines.DirectGpu.WebGpu.WebGpuAwaitableBackend();
        Assert.True(await backend.InitializeAsync());
        var counter = new CountingAwaitableBackend(backend);
        return (new AwaitableGpuTensorEngine(counter, ownsBackend: true), counter);
    }

    public static IEnumerable<object[]> Shapes()
    {
        yield return new object[] { new[] { 1 } };
        yield return new object[] { new[] { 256 } };
        yield return new object[] { new[] { 257 } };
        yield return new object[] { new[] { 3, 129 } };
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public async Task Each_twin_runs_on_the_device_and_matches_the_cpu(int[] shape)
    {
        var (engine, counter) = await StartAsync();
        using var _ = engine;
        var cpu = new CpuEngine();
        var failures = new List<string>();
        foreach (var c in ElementwiseTwinCases.Floats(shape))
        {
            int before = counter.Kernels;
            var actual = await c.Run(engine);
            if (counter.Kernels != before + 1) failures.Add($"{c.Name} did not run on the device");
            var expected = c.Expected(cpu);
            Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
            var e = expected.ToArray();
            var a = actual.ToArray();
            for (int i = 0; i < e.Length; i++)
            {
                var why = ElementwiseTwinCases.Mismatch(e[i], a[i], c.Absolute, c.Relative);
                if (why is not null)
                {
                    failures.Add($"{c.Name} element {i}: expected {e[i]:R}, got {a[i]:R} ({why})");
                    break;
                }
            }
        }
        foreach (var c in ElementwiseTwinCases.Masks(shape))
        {
            int before = counter.Kernels;
            var actual = await c.Run(engine);
            if (counter.Kernels != before + 1) failures.Add($"{c.Name} did not run on the device");
            Assert.Equal(shape, actual.Shape.ToArray());
            if (!c.Expected(cpu).ToArray().SequenceEqual(actual.ToArray())) failures.Add($"{c.Name} differs from the cpu");
        }
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }
}
#endif
