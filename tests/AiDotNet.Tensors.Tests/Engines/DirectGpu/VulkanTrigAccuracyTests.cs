using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Helpers;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// Vulkan Sin / Cos match the CPU (the double result rounded to float) to 2 ulp for every float. GLSL's built-in
/// sin / cos promise nothing past an absolute 2^-11 inside [-pi, pi]; on an AMD Radeon driver they were 2.7e-6 off at
/// |x| = 30 (hundreds of thousands of ulp near a multiple of pi), which put PositionalEncoding's angle-sum
/// composition past its 64-ulp contract.
/// </summary>
[Collection("VulkanGlobalState")]
public sealed class VulkanTrigAccuracyTests
{
    private const long MaxUlp = 2;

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

    private static int Bits(float f) => BitConverter.ToInt32(BitConverter.GetBytes(f), 0);

    private static long Ulp(float a, float b)
    {
        int x = Bits(a), y = Bits(b);
        if (x < 0) x = int.MinValue - x;
        if (y < 0) y = int.MinValue - y;
        return Math.Abs((long)x - y);
    }

    private static float[] Arguments()
    {
        var values = new List<float>
        {
            0f, -0f, 1e-45f, -1e-45f, 1e-30f, 0.785398f, 0.7853982f, 0.7853983f, -0.7853983f, 1f, 1.5707964f,
            3.1415927f, -3.1415925f, 6.2831855f, 30f, -9.424795f, 25.132742f, 1e5f, 1e7f, 16777215f, 1e20f,
            3.4028235e38f, -3.4028235e38f,
            // Floats closest to a multiple of pi/2 (the hardest arguments for the reduction).
            BitConverter.ToSingle(BitConverter.GetBytes(0x5922AA80), 0), BitConverter.ToSingle(BitConverter.GetBytes(0x6A1F7D2D), 0),
        };
        for (int k = 1; k <= 4096; k++) values.Add((float)(k * Math.PI / 2));
        var rng = new Random(1917);
        foreach (double range in new[] { 1.0, 4.0, 40.0, 1e3, 1e5, 1e7, 1e20, 3e38 })
            for (int i = 0; i < 4096; i++) values.Add((float)((rng.NextDouble() * 2 - 1) * range));
        return values.ToArray();
    }

    [SkippableFact]
    public void Sin_and_cos_are_within_two_ulp_of_the_cpu_for_every_range()
    {
        var backend = Device();
        Skip.If(backend is null, "No Vulkan device.");
        var x = Arguments();
        using var input = backend.AllocateBuffer(x);
        using var sines = backend.AllocateBuffer(x.Length);
        using var cosines = backend.AllocateBuffer(x.Length);
        backend.Sin(input, sines, x.Length);
        backend.Cos(input, cosines, x.Length);
        var s = backend.DownloadBuffer(sines);
        var c = backend.DownloadBuffer(cosines);
        for (int i = 0; i < x.Length; i++)
        {
            float expectedSin = (float)ExactTrig.Sin(x[i]), expectedCos = (float)ExactTrig.Cos(x[i]);
            Assert.True(Ulp(expectedSin, s[i]) <= MaxUlp, $"sin({x[i]:R}) = {s[i]:R}, expected {expectedSin:R} ({Ulp(expectedSin, s[i])} ulp)");
            Assert.True(Ulp(expectedCos, c[i]) <= MaxUlp, $"cos({x[i]:R}) = {c[i]:R}, expected {expectedCos:R} ({Ulp(expectedCos, c[i])} ulp)");
        }
        // The sign of a zero survives sin, as on the CPU.
        Assert.Equal(Bits(-0f), Bits(s[1]));
    }

    [SkippableFact]
    public void Sin_and_cos_of_nan_and_infinity_are_nan()
    {
        var backend = Device();
        Skip.If(backend is null, "No Vulkan device.");
        var x = new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity };
        using var input = backend.AllocateBuffer(x);
        using var sines = backend.AllocateBuffer(x.Length);
        using var cosines = backend.AllocateBuffer(x.Length);
        backend.Sin(input, sines, x.Length);
        backend.Cos(input, cosines, x.Length);
        foreach (float v in backend.DownloadBuffer(sines)) Assert.True(float.IsNaN(v), $"sin gave {v}");
        foreach (float v in backend.DownloadBuffer(cosines)) Assert.True(float.IsNaN(v), $"cos gave {v}");
    }
}
