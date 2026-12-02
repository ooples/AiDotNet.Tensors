using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Helpers;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// A GPU backend's Sin / Cos / Tan against the CPU (the exact result rounded to float), for every float range. GLSL's
/// and WGSL's built-in sin / cos / tan promise nothing past an absolute 2^-11 inside [-pi, pi]: on an AMD Radeon
/// Vulkan driver sin was 2.7e-6 off at |x| = 30 (hundreds of thousands of ulp near a multiple of pi), which put
/// PositionalEncoding's angle-sum composition past its 64-ulp contract. The kernels reduce the argument exactly and
/// evaluate minimax polynomials; these checks hold them to it.
/// </summary>
internal static class GpuTrigAccuracy
{
    // sin / cos: the reduction is exact and each polynomial is within about 1 ulp. tan adds a reciprocal in the odd
    // quadrants (correctly rounded add / multiply, and a division the shading languages allow 2.5 ulp).
    public const long SinCosMaxUlp = 2;
    public const long TanMaxUlp = 4;

    private static int Bits(float f) => BitConverter.ToInt32(BitConverter.GetBytes(f), 0);

    private static long Ulp(float a, float b)
    {
        if (float.IsNaN(a) && float.IsNaN(b)) return 0;
        int x = Bits(a), y = Bits(b);
        if (x < 0) x = int.MinValue - x;
        if (y < 0) y = int.MinValue - y;
        return Math.Abs((long)x - y);
    }

    private static float FromBits(int bits) => BitConverter.ToSingle(BitConverter.GetBytes(bits), 0);

    public static float[] Arguments()
    {
        var values = new List<float>
        {
            0f, -0f, 1e-45f, -1e-45f, 1e-30f, 0.785398f, 0.7853982f, 0.7853983f, -0.7853983f, 1f, 1.5707964f,
            -1.5707963f, 3.1415927f, -3.1415925f, 4.712389f, 6.2831855f, 30f, -9.424795f, 25.132742f, 1e5f, 1e7f,
            16777215f, 1e20f, 3.4028235e38f, -3.4028235e38f,
            // Floats closest to a multiple of pi/2 (the hardest arguments for the reduction).
            FromBits(0x5922AA80), FromBits(0x6A1F7D2D),
        };
        for (int k = 1; k <= 4096; k++)
        {
            float m = (float)(k * Math.PI / 2);
            values.Add(m);
            values.Add(FromBits(Bits(m) + 1));
            values.Add(FromBits(Bits(m) - 1));
        }
        var rng = new Random(1917);
        foreach (double range in new[] { 1.0, 4.0, 40.0, 1e3, 1e5, 1e7, 1e20, 3e38 })
            for (int i = 0; i < 4096; i++) values.Add((float)((rng.NextDouble() * 2 - 1) * range));
        return values.ToArray();
    }

    public static float Expected(string op, float x) => op switch
    {
        "sin" => (float)ExactTrig.Sin(x),
        "cos" => (float)ExactTrig.Cos(x),
        _ => (float)(ExactTrig.Sin(x) / ExactTrig.Cos(x)),
    };

    private static void Run(IDirectGpuBackend backend, string op, IGpuBuffer input, IGpuBuffer output, int n)
    {
        switch (op)
        {
            case "sin": backend.Sin(input, output, n); break;
            case "cos": backend.Cos(input, output, n); break;
            default: backend.Tan(input, output, n); break;
        }
    }

    /// <summary>Runs <paramref name="op"/> over every argument and asserts the worst error.</summary>
    public static void Check(IDirectGpuBackend backend, string op, ITestOutputHelper output)
    {
        var x = Arguments();
        using var input = backend.AllocateBuffer(x);
        using var result = backend.AllocateBuffer(x.Length);
        Run(backend, op, input, result, x.Length);
        var y = backend.DownloadBuffer(result);
        long worst = 0;
        int worstAt = 0;
        for (int i = 0; i < x.Length; i++)
        {
            long ulp = Ulp(Expected(op, x[i]), y[i]);
            if (ulp > worst) { worst = ulp; worstAt = i; }
        }
        output.WriteLine($"{op}: max {worst} ulp at x = {x[worstAt]:R} (got {y[worstAt]:R}, expected {Expected(op, x[worstAt]):R})");
        long limit = op == "tan" ? TanMaxUlp : SinCosMaxUlp;
        Assert.True(worst <= limit,
            $"{op}({x[worstAt]:R}) = {y[worstAt]:R}, expected {Expected(op, x[worstAt]):R} ({worst} ulp, limit {limit})");
        // The sign of a zero survives sin and tan, as on the CPU.
        if (op != "cos") Assert.Equal(Bits(-0f), Bits(y[1]));
    }

    public static void CheckNonFinite(IDirectGpuBackend backend, string op)
    {
        var x = new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity };
        using var input = backend.AllocateBuffer(x);
        using var result = backend.AllocateBuffer(x.Length);
        Run(backend, op, input, result, x.Length);
        foreach (float v in backend.DownloadBuffer(result)) Assert.True(float.IsNaN(v), $"{op} gave {v}");
    }
}

/// <summary>The checks on the Vulkan backend.</summary>
[Collection("VulkanGlobalState")]
public sealed class VulkanTrigAccuracyTests
{
    private readonly ITestOutputHelper _output;
    public VulkanTrigAccuracyTests(ITestOutputHelper output) => _output = output;

    private static IDirectGpuBackend? Device()
    {
        try
        {
            var backend = AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanBackend.Instance;
            return backend.Initialize() ? backend : null;
        }
        catch (Exception unavailable) when (unavailable is DllNotFoundException or InvalidOperationException or NotSupportedException)
        {
            return null;
        }
    }

    [SkippableTheory]
    [InlineData("sin")]
    [InlineData("cos")]
    [InlineData("tan")]
    public void Matches_the_cpu_for_every_range(string op)
    {
        var backend = Device();
        Skip.If(backend is null, "No Vulkan device.");
        GpuTrigAccuracy.Check(backend, op, _output);
    }

    [SkippableTheory]
    [InlineData("sin")]
    [InlineData("cos")]
    [InlineData("tan")]
    public void Nan_and_infinity_give_nan(string op)
    {
        var backend = Device();
        Skip.If(backend is null, "No Vulkan device.");
        GpuTrigAccuracy.CheckNonFinite(backend, op);
    }
}

#if NET7_0_OR_GREATER
/// <summary>The checks on the WebGPU backend, running its WGSL on Dawn.</summary>
[Collection("DirectGpuSerial")]
public sealed class DawnTrigAccuracyTests
{
    private readonly ITestOutputHelper _output;
    public DawnTrigAccuracyTests(ITestOutputHelper output) => _output = output;

    [SkippableTheory]
    [InlineData("sin")]
    [InlineData("cos")]
    [InlineData("tan")]
    public void Matches_the_cpu_for_every_range(string op)
        => GpuTrigAccuracy.Check(DawnHostedWebGpu.BackendOrSkip(), op, _output);

    [SkippableTheory]
    [InlineData("sin")]
    [InlineData("cos")]
    [InlineData("tan")]
    public void Nan_and_infinity_give_nan(string op)
        => GpuTrigAccuracy.CheckNonFinite(DawnHostedWebGpu.BackendOrSkip(), op);
}
#endif
