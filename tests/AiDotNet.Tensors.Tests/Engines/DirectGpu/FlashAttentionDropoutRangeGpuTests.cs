using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Ptx;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using AiDotNet.Tensors.Engines.DirectGpu.Metal;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// The fused attention dropout of every GPU backend must stay in float range wherever the exact result is: the forward
/// accumulates Z P V terms that can overflow (or meet Inf - Inf) before they cancel or are normalized, and the backward
/// forms (P Z) dP, D = dO . O and their difference, any of which can overflow while dS * scale is representable. Each
/// case is a reviewer's reproduction, checked against the fp64 CPU engine; the backward cases have Q = K = 0, so dQ and
/// dK must be exactly 0 (a nonfinite dS makes them NaN). CUDA runs every NVRTC backward variant.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class FlashAttentionDropoutRangeGpuTests
{
    private sealed class ForwardCase
    {
        public string Name = "";
        public int Sk;
        public float[] Q = Array.Empty<float>(), K = Array.Empty<float>(), V = Array.Empty<float>();
        public float Scale;
        public double Rate;
        public ulong Seed;
        public int[] Kept = Array.Empty<int>();
    }

    // B = H = Sq = D = 1.
    private static ForwardCase[] ForwardCases()
    {
        const float v = 0.75f * float.MaxValue;
        return new[]
        {
            // Six of eight keys survive; the unnormalized sum 6 * MaxValue / 4 overflows, the output is 0.375 MaxValue.
            new ForwardCase
            {
                Name = "six kept quarter-max values", Sk = 8, Q = new float[1], K = new float[8],
                V = Enumerable.Repeat(float.MaxValue / 4, 8).ToArray(), Scale = 1f, Rate = 0.5, Seed = 0UL,
                Kept = new[] { 1, 2, 3, 5, 6, 7 },
            },
            // Both keys kept with P Z = 2: each Z P V term overflows on its own, the output is 0.
            new ForwardCase
            {
                Name = "opposing kept values", Sk = 2, Q = new float[1], K = new float[2], V = new[] { v, -v },
                Scale = 1f, Rate = 0.75, Seed = 32UL, Kept = new[] { 0, 1 },
            },
            // P = [3/4, 1/4], Z = 2: the first term overflows before the second cancels it; the output is MaxValue.
            new ForwardCase
            {
                Name = "unequal weights cancelling", Sk = 2, Q = new[] { 1f }, K = new[] { (float)Math.Log(3.0), 0f },
                V = new[] { float.MaxValue, -float.MaxValue }, Scale = 1f, Rate = 0.5, Seed = 10UL, Kept = new[] { 0, 1 },
            },
        };
    }

    private sealed class BackwardCase
    {
        public string Name = "";
        public int Sq, Sk, D;
        public bool Causal;
        public double Rate;
        public ulong Seed;
        public float[] V = Array.Empty<float>(), GradOut = Array.Empty<float>();
        public (int Row, int Col)[] Kept = Array.Empty<(int, int)>();
    }

    private static BackwardCase SingleKeptKey() => new()
    {
        // V = 1e38, dO = 2: D = dO . O = 4e38 overflows, as does (P Z) dP; dS is exactly 0.
        Name = "single kept key", Sq = 1, Sk = 1, D = 1, Rate = 0.5, Seed = 2UL,
        V = new[] { 1e38f }, GradOut = new[] { 2f }, Kept = new[] { (0, 0) },
    };

    // Noncausal Sq = Sk = 16: V[0][0] = 2^127, dO[1][0] = 2, key 0 kept in row 1, so dP = 2^128 overflows.
    private static BackwardCase OverflowingKeptDot(int d)
    {
        var c = new BackwardCase
        {
            Name = $"overflowing kept dot D{d}", Sq = 16, Sk = 16, D = d, Rate = 0.75, Seed = 7UL,
            V = new float[16 * d], GradOut = new float[16 * d], Kept = new[] { (1, 0) },
        };
        c.V[0] = (float)Math.Pow(2, 127);
        c.GradOut[d] = 2f;
        return c;
    }

    // Causal Sq = Sk = 16: V[0][0] = 2^127, V[1][0] = -2^127, dO[1][0] = 1; both keys kept in row 1 with P Z = 2, so
    // (P Z) dP = 2^128 overflows although dS = +-2^128 * scale is in range.
    private static BackwardCase OverflowingScoreTerm(int d)
    {
        var c = new BackwardCase
        {
            Name = $"overflowing score term D{d}", Sq = 16, Sk = 16, D = d, Causal = true, Rate = 0.75, Seed = 7UL,
            V = new float[16 * d], GradOut = new float[16 * d], Kept = new[] { (1, 0), (1, 1) },
        };
        c.V[0] = (float)Math.Pow(2, 127);
        c.V[d] = -(float)Math.Pow(2, 127);
        c.GradOut[d] = 1f;
        return c;
    }

    // Head dimension 64 is the direct-PTX D64 shape; 96 is CUDA's tiled_t16 range.
    private static BackwardCase[] BackwardCases() => new[]
    {
        SingleKeptKey(),
        OverflowingKeptDot(64), OverflowingScoreTerm(64),
        OverflowingKeptDot(96), OverflowingScoreTerm(96),
    };

    private static Tensor<double> AsDouble(float[] data, params int[] shape) =>
        new(data.Select(x => (double)x).ToArray(), shape);

    private static void AssertClose(double[] expected, float[] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.False(float.IsNaN(actual[i]) || float.IsInfinity(actual[i]),
                $"{what}: element {i} is {actual[i]} (expected {expected[i]}).");
            double error = Math.Abs(actual[i] - expected[i]) / Math.Max(1.0, Math.Abs(expected[i]));
            Assert.True(error <= tolerance, $"{what}: element {i} is {actual[i]}, expected {expected[i]} (scaled error {error:E3}).");
        }
    }

    private static void AssertKept(double rate, ulong seed, string what, params (int Row, int Col)[] kept)
    {
        var drop = new AttentionDropout(rate, seed);
        foreach (var (row, col) in kept)
            Assert.True(drop.Keeps(0, row, col), $"{what}: the case needs key {col} kept in row {row}.");
    }

    private static void VerifyForward(IDirectGpuBackend backend, string label)
    {
        foreach (var c in ForwardCases())
        {
            string what = $"{label} {c.Name}";
            var drop = new AttentionDropout(c.Rate, c.Seed);
            int[] kept = Enumerable.Range(0, c.Sk).Where(j => drop.Keeps(0, 0, j)).ToArray();
            Assert.Equal(c.Kept, kept);

            var engine = new CpuEngine();
            var expected = engine.FlashAttention(AsDouble(c.Q, 1, 1, 1, 1), AsDouble(c.K, 1, 1, c.Sk, 1),
                AsDouble(c.V, 1, 1, c.Sk, 1), c.Scale, false, out var expectedStats, null, c.Rate, c.Seed);

            using var qb = backend.AllocateBuffer(c.Q);
            using var kb = backend.AllocateBuffer(c.K);
            using var vb = backend.AllocateBuffer(c.V);
            using var output = backend.AllocateBuffer(1);
            using var stats = backend.AllocateBuffer(1);
            backend.FlashAttentionV2(qb, kb, vb, output, stats, 1, 1, 1, c.Sk, 1, c.Scale, false, null, 0, c.Rate, c.Seed);
            AssertClose(expected.ToArray(), backend.DownloadBuffer(output), 1e-5, what + " output");
            AssertClose(expectedStats.ToArray(), backend.DownloadBuffer(stats), 1e-5, what + " log-sum-exp");
        }
    }

    // The backward reads the fp64 CPU's output and statistics (rounded to float), so only the backward is under test.
    private static void VerifyBackward(IDirectGpuBackend backend, string label, BackwardCase c, Action<string>? afterRun = null)
    {
        string what = $"{label} {c.Name}";
        AssertKept(c.Rate, c.Seed, what, c.Kept);
        int sq = c.Sq, sk = c.Sk, d = c.D;
        float[] q = new float[sq * d], k = new float[sk * d];
        double scale = 1.0 / Math.Sqrt(d);
        var engine = new CpuEngine();
        var qt = AsDouble(q, 1, 1, sq, d);
        var kt = AsDouble(k, 1, 1, sk, d);
        var vt = AsDouble(c.V, 1, 1, sk, d);
        var expectedOutput = engine.FlashAttention(qt, kt, vt, scale, c.Causal, out var expectedStats, null, c.Rate, c.Seed);
        engine.FlashAttentionBackward(AsDouble(c.GradOut, 1, 1, sq, d), qt, kt, vt, expectedOutput, expectedStats, scale,
            c.Causal, out _, out _, out var expectedGradValue, null, c.Rate, c.Seed);
        float[] outputData = expectedOutput.ToArray().Select(x => (float)x).ToArray();
        Assert.All(outputData, x => Assert.False(float.IsInfinity(x) || float.IsNaN(x), $"{what}: the CPU output holds {x}."));

        using var qb = backend.AllocateBuffer(q);
        using var kb = backend.AllocateBuffer(k);
        using var vb = backend.AllocateBuffer(c.V);
        using var gob = backend.AllocateBuffer(c.GradOut);
        using var output = backend.AllocateBuffer(outputData);
        using var stats = backend.AllocateBuffer(expectedStats.ToArray().Select(x => (float)x).ToArray());
        using var gq = backend.AllocateBuffer(sq * d);
        using var gk = backend.AllocateBuffer(sk * d);
        using var gv = backend.AllocateBuffer(sk * d);
        backend.Fill(gq, 0f, sq * d);
        backend.Fill(gk, 0f, sk * d);
        backend.Fill(gv, 0f, sk * d);
        backend.FlashAttentionBackward(gob, qb, kb, vb, output, stats, gq, gk, gv, 1, 1, sq, sk, d, (float)scale, c.Causal,
            null, 0, c.Rate, c.Seed);
        afterRun?.Invoke(what);
        float[] dq = backend.DownloadBuffer(gq), dk = backend.DownloadBuffer(gk), dv = backend.DownloadBuffer(gv);
        for (int i = 0; i < dq.Length; i++) Assert.True(dq[i] == 0f, $"{what} dQ[{i}] = {dq[i]}, expected exactly 0.");
        for (int i = 0; i < dk.Length; i++) Assert.True(dk[i] == 0f, $"{what} dK[{i}] = {dk[i]}, expected exactly 0.");
        AssertClose(expectedGradValue.ToArray(), dv, 5e-4, what + " dV");
    }

    private static void VerifyBackward(IDirectGpuBackend backend, string label)
    {
        foreach (var c in BackwardCases()) VerifyBackward(backend, label, c);
    }

    // The default backward kernels, then the deterministic (atomic-free) ones.
    private static void VerifyBackwardBothForms(IDirectGpuBackend backend, string label)
    {
        bool previous = AiDotNetEngine.DeterministicMode;
        try
        {
            AiDotNetEngine.SetDeterministicMode(false);
            VerifyBackward(backend, label);
            AiDotNetEngine.SetDeterministicMode(true);
            VerifyBackward(backend, label + " deterministic");
        }
        finally
        {
            AiDotNetEngine.SetDeterministicMode(previous);
        }
    }

    private static CudaBackend CudaOrSkip()
    {
        Skip.IfNot(CudaBackend.IsCudaAvailable, "CUDA driver or NVRTC is unavailable.");
        var backend = new CudaBackend();
        if (!backend.IsAvailable)
        {
            string reason = backend.InitializationError ?? "no error was recorded";
            backend.Dispose();
            throw new InvalidOperationException("CUDA and NVRTC were detected, but the CUDA backend failed to initialize: " + reason);
        }
        return backend;
    }

    private static HipBackend HipOrSkip()
    {
        var backend = new HipBackend();
        if (backend.InitializationState == GpuBackendInitializationState.Failed)
        {
            var failure = backend.InitializationException;
            backend.Dispose();
            throw new InvalidOperationException("HIP initialization failed.", failure);
        }
        if (!backend.IsAvailable) backend.Dispose();
        Skip.IfNot(backend.IsAvailable, "HIP is not available.");
        return backend;
    }

    private static OpenClBackend OpenClOrSkip()
    {
        var backend = new OpenClBackend();
        if (backend.InitializationState == GpuBackendInitializationState.Failed)
        {
            var failure = backend.InitializationException;
            backend.Dispose();
            throw new InvalidOperationException("OpenCL initialization failed.", failure);
        }
        if (!backend.IsAvailable) backend.Dispose();
        Skip.IfNot(backend.IsAvailable, "OpenCL is not available.");
        return backend;
    }

    private static MetalBackend MetalOrSkip()
    {
#if NET5_0_OR_GREATER
        Skip.IfNot(OperatingSystem.IsMacOS() || OperatingSystem.IsIOS(), "Metal unavailable on this OS.");
#else
        Skip.IfNot(System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.OSX), "Metal unavailable on this OS.");
#endif
        var backend = new MetalBackend();
        if (!backend.IsAvailable) backend.Dispose();
        Skip.IfNot(backend.IsAvailable, "Metal unavailable.");
        return backend;
    }

    private static VulkanBackend VulkanOrSkip()
    {
        var backend = VulkanBackend.Instance;
        Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan unavailable.");
        return backend;
    }

    [SkippableFact]
    public void Cuda_dropout_forward_stays_in_range()
    {
        using var backend = CudaOrSkip();
        VerifyForward(backend, "CUDA");
    }

    // Every NVRTC backward: the tiled kernels (t32 to head dimension 64, t16 to 128), the deterministic pair and the atomic
    // kernel. The direct-PTX D64 backward is kept out so the head-dimension-64 cases reach NVRTC on Ampere too.
    [SkippableFact]
    public void Cuda_dropout_backward_stays_in_range_in_every_nvrtc_variant()
    {
        using var backend = CudaOrSkip();
        bool previousDeterministic = AiDotNetEngine.DeterministicMode;
        bool? previousPtx = DirectPtxFeatureGate.TestOverride;
        try
        {
            DirectPtxFeatureGate.TestOverride = false;
            foreach (var c in BackwardCases())
            {
                string tiled = c.D <= 64 ? "tiled_t32" : "tiled_t16";
                foreach (var (variant, tiledOn, deterministic) in new[]
                         { (tiled, true, false), ("deterministic", false, true), ("atomic", false, false) })
                {
                    backend.TiledFlashAttentionBackwardEnabled = tiledOn;
                    AiDotNetEngine.SetDeterministicMode(deterministic);
                    VerifyBackward(backend, "CUDA " + variant, c, what =>
                        Assert.True(backend.LastFlashAttentionBackwardKernel == variant,
                            $"{what}: ran {backend.LastFlashAttentionBackwardKernel ?? "no NVRTC backward"}, expected {variant}."));
                }
            }
        }
        finally
        {
            backend.TiledFlashAttentionBackwardEnabled = true;
            AiDotNetEngine.SetDeterministicMode(previousDeterministic);
            DirectPtxFeatureGate.TestOverride = previousPtx;
        }
    }

    [SkippableFact]
    public void Hip_dropout_forward_stays_in_range()
    {
        using var backend = HipOrSkip();
        VerifyForward(backend, "HIP");
    }

    [SkippableFact]
    public void Hip_dropout_backward_stays_in_range()
    {
        using var backend = HipOrSkip();
        VerifyBackwardBothForms(backend, "HIP");
    }

    [SkippableFact]
    public void OpenCl_dropout_forward_stays_in_range()
    {
        using var backend = OpenClOrSkip();
        VerifyForward(backend, "OpenCL");
    }

    [SkippableFact]
    public void OpenCl_dropout_backward_stays_in_range()
    {
        using var backend = OpenClOrSkip();
        VerifyBackwardBothForms(backend, "OpenCL");
    }

    [SkippableFact]
    public void Metal_dropout_forward_stays_in_range()
    {
        using var backend = MetalOrSkip();
        VerifyForward(backend, "Metal");
    }

    [SkippableFact]
    public void Metal_dropout_backward_stays_in_range()
    {
        using var backend = MetalOrSkip();
        VerifyBackward(backend, "Metal");
    }

    [SkippableFact]
    public void Vulkan_dropout_forward_stays_in_range()
    {
        VerifyForward(VulkanOrSkip(), "Vulkan");
    }

    [SkippableFact]
    public void Vulkan_dropout_backward_stays_in_range()
    {
        VerifyBackward(VulkanOrSkip(), "Vulkan");
    }

#if NET7_0_OR_GREATER
    [SkippableFact]
    public void WebGpu_dropout_forward_stays_in_range()
    {
        VerifyForward(DawnHostedWebGpu.BackendOrSkip(), "WebGPU");
    }

    [SkippableFact]
    public void WebGpu_dropout_backward_stays_in_range()
    {
        VerifyBackward(DawnHostedWebGpu.BackendOrSkip(), "WebGPU");
    }
#endif
}
