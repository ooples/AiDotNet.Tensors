#if NET6_0_OR_GREATER
using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// The parity-210 kernels on the inputs <see cref="IEngine"/> defines specially, against <see cref="CpuEngine"/> on
/// every backend: fmod and remainder by +0 and -0 give 0 (not NaN); copysign makes a value negative only for a sign
/// source below zero (-0 and NaN, of either sign bit, give |a|); and cosine similarity clamps each norm to eps on its
/// own, max(|a|, eps) * max(|b|, eps), which differs from clamping their product when a row's norm is below eps.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class Parity210EdgeSemanticsBackendTests
{
    private static readonly float NegativeNaN = BitConverter.Int32BitsToSingle(unchecked((int)0xFFC00000u));

    // Dividends and divisors paired element by element: every divisor kind against several dividends.
    private static readonly float[] Dividends =
    {
        7f, -7f, 5.5f, -0f, 0f, 3f, -2.5f, 1e-3f, 7f, -7f, 5.5f, -0f, 2.25f, -1.75f, 9f, -9f, 0.5f,
        // A NaN dividend: 0 over either zero (the zero-divisor rule comes first), NaN over anything else.
        float.NaN, float.NaN, NegativeNaN, float.NaN, 1f,
    };

    private static readonly float[] Divisors =
    {
        0f, 0f, -0f, 0f, -0f, float.NaN, 0f, -0f, 3f, 3f, -2f, 2f, 0.5f, -0.75f, float.PositiveInfinity, 4f, -0.3f,
        0f, -0f, 0f, 2f, 0.1f,
    };

    private static readonly float[] Magnitudes =
    {
        1.5f, -1.5f, 0f, -0f, 2f, -2f, float.PositiveInfinity, float.NegativeInfinity, 3f, -3f, 1e-30f, -4f, 0.25f,
        float.Epsilon, -float.Epsilon, 2.5f,
    };

    private static readonly float[] SignSources =
    {
        -0f, -0f, -0f, 0f, float.NaN, NegativeNaN, -1f, 1f, float.NegativeInfinity, float.PositiveInfinity, -1e-30f,
        NegativeNaN, -0f,
        // Subnormal sign sources: negative and positive, under a subnormal magnitude too.
        -float.Epsilon, float.Epsilon, -float.Epsilon,
    };

    private static void Check(IDirectGpuBackend backend)
    {
        var parity = Assert.IsAssignableFrom<IParity210Backend>(backend);
        var cpu = new CpuEngine();

        CheckBinary(backend, cpu, Dividends, Divisors, "fmod", (p, a, b, o, n) => p.Parity210Fmod(a, b, o, n),
            (c, a, b) => c.TensorFmod(a, b), parity);
        CheckBinary(backend, cpu, Dividends, Divisors, "remainder", (p, a, b, o, n) => p.Parity210Remainder(a, b, o, n),
            (c, a, b) => c.TensorRemainder(a, b), parity);
        CheckBinary(backend, cpu, Magnitudes, SignSources, "copysign", (p, a, b, o, n) => p.Parity210Copysign(a, b, o, n),
            (c, a, b) => c.TensorCopysign(a, b), parity);
        CheckCosineSimilarity(backend, cpu, parity);
    }

    private static void CheckBinary(IDirectGpuBackend backend, CpuEngine cpu, float[] a, float[] b, string name,
        Action<IParity210Backend, IGpuBuffer, IGpuBuffer, IGpuBuffer, int> launch,
        Func<CpuEngine, Tensor<float>, Tensor<float>, Tensor<float>> reference, IParity210Backend parity)
    {
        var expected = reference(cpu, new Tensor<float>(a, new[] { a.Length }), new Tensor<float>(b, new[] { b.Length })).ToArray();
        using var ga = backend.AllocateBuffer(a);
        using var gb = backend.AllocateBuffer(b);
        using var go = backend.AllocateBuffer(new float[a.Length]);
        launch(parity, ga, gb, go, a.Length);
        var actual = backend.DownloadBuffer(go);
        for (int i = 0; i < a.Length; i++)
        {
            string at = $"{name}({a[i]:R}, {b[i]:R})";
            if (float.IsNaN(expected[i]))
            {
                Assert.True(float.IsNaN(actual[i]), $"{at}: expected NaN, got {actual[i]:R}");
                continue;
            }
            bool cudaFmod = backend is CudaBackend && name == "fmod";
            if (b[i] == 0f || name == "copysign" || cudaFmod && a[i] == 1f && b[i] == 0.1f)
            {
                // The defined cases are exact, sign of zero included.
                Assert.True(BitConverter.SingleToInt32Bits(expected[i]) == BitConverter.SingleToInt32Bits(actual[i]),
                    $"{at}: expected {expected[i]:R}, got {actual[i]:R}");
                continue;
            }
            // Elsewhere every backend computes a - trunc(a / b) * b (or floor) as the CPU does; a fused multiply-add
            // may round the last step differently, a few ulp of the operands.
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-6f * (1f + Math.Abs(a[i])),
                $"{at}: expected {expected[i]:R}, got {actual[i]:R}");
        }
    }

    private static void CheckCosineSimilarity(IDirectGpuBackend backend, CpuEngine cpu, IParity210Backend parity)
    {
        const int rows = 5, d = 3;
        const float eps = 1e-6f;
        var x1 = new float[]
        {
            1e-8f, -2e-8f, 1e-8f,   // norm below eps, against an ordinary vector: the case the product clamp got wrong
            0.3f, -0.4f, 1.2f,      // ordinary
            1e-9f, 2e-9f, -1e-9f,   // both below eps
            0f, 0f, 0f,             // zero vector
            2f, 1f, -0.5f,          // ordinary, product of norms just above eps squared
        };
        var x2 = new float[]
        {
            0.5f, 1.5f, -2f,
            -0.7f, 0.2f, 0.9f,
            3e-9f, -1e-9f, 2e-9f,
            1f, 2f, 3f,
            1e-7f, 3e-7f, 2e-7f,
        };
        var expected = cpu.TensorCosineSimilarity(new Tensor<float>(x1, new[] { rows, d }), new Tensor<float>(x2, new[] { rows, d }),
            -1, eps).ToArray();
        using var ga = backend.AllocateBuffer(x1);
        using var gb = backend.AllocateBuffer(x2);
        using var go = backend.AllocateBuffer(new float[rows]);
        parity.Parity210CosineSimilarityLast(ga, gb, go, rows, d, eps);
        var actual = backend.DownloadBuffer(go);
        for (int r = 0; r < rows; r++)
            Assert.True(Math.Abs(expected[r] - actual[r]) <= 1e-5f * (1f + Math.Abs(expected[r])),
                $"cosine similarity row {r}: expected {expected[r]:R}, got {actual[r]:R}");
    }

    [SkippableFact]
    public void Cuda_EdgeSemantics_MatchTheCpu()
    {
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA is not available.");
        Check(backend);
    }

    [SkippableFact]
    public void OpenCl_EdgeSemantics_MatchTheCpu()
    {
        using var backend = new OpenClBackend();
        Skip.IfNot(backend.IsAvailable, "OpenCL is not available.");
        Check(backend);
    }

    [SkippableFact]
    public void Vulkan_EdgeSemantics_MatchTheCpu()
    {
        var backend = VulkanBackend.Instance;
        Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan with a GLSL compiler is not available.");
        Check(backend);
    }

    [SkippableFact]
    public void Hip_EdgeSemantics_MatchTheCpu()
    {
        using var backend = new HipBackend();
        Skip.IfNot(backend.IsAvailable, "HIP is not available.");
        Check(backend);
    }

#if NET7_0_OR_GREATER
    [SkippableFact]
    public void WebGpu_EdgeSemantics_MatchTheCpu() => Check(DawnHostedWebGpu.BackendOrSkip());
#endif
}
#endif
