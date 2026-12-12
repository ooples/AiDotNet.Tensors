using System;
using System.Collections.Generic;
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
/// #1662: attention dropout fused into the FlashAttention forward and backward kernels of every GPU backend must draw
/// the CPU's mask (the counter-based AttentionDropoutMask hash) and give the CPU's output, statistics and gradients:
/// the forward drops weights from P V only (the log-sum-exp stays pre-dropout) and scales by 1 / (1 - p), and the
/// backward regenerates the mask, so dV = Z P dO and dS = P (Z dP - D). The reference is the fp64 CPU engine.
/// CUDA selects each NVRTC backward kernel in turn (tiled at tile 32 and 16, atomic, deterministic) and asserts the one
/// that ran; HIP and OpenCL run their default and deterministic backward kernels. CUDA also runs its direct-PTX D64
/// backward and the tensor-core FP16 flash forward.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class FlashAttentionDropoutGpuParityTests
{
    // (batch, heads, seqQ, seqK, headDim, causal, bias, rate, seed): a small square-free shape, tiles crossed with a
    // causal mask, a per-batch bias at head dimension 64, and rate 0 (dropout off must stay the plain kernel).
    private static readonly (int B, int H, int Sq, int Sk, int D, bool Causal, bool Bias, double Rate, ulong Seed)[] Cases =
    {
        (2, 2, 5, 7, 8, false, false, 0.3, 11UL),
        (1, 3, 37, 45, 16, true, false, 0.5, 12UL),
        (2, 2, 33, 40, 64, false, true, 0.25, 13UL),
        (1, 2, 9, 9, 8, false, false, 0.0, 14UL),
    };

    // Head dimension 96 takes CUDA's tile-16 tiled backward (TiledBackwardTile); the shared Cases all take tile 32.
    private static readonly (int B, int H, int Sq, int Sk, int D, bool Causal, bool Bias, double Rate, ulong Seed)[] Tile16Cases =
    {
        (1, 2, 20, 27, 96, true, false, 0.35, 15UL),
        (2, 1, 17, 19, 96, false, true, 0.2, 16UL),
    };

    // HIP and OpenCL record a failed start-up (as opposed to absent hardware) in InitializationState; that is a test
    // failure carrying the recorded exception, never a skip.
    // CUDA absence (no driver or no NVRTC) skips; a detected device whose backend then fails to initialize (a failed
    // cuStreamCreate, say) fails the test with the recorded InitializationError.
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
            throw new InvalidOperationException("HIP was detected, but backend initialization failed.", failure);
        }
        if (!backend.IsAvailable)
        {
            backend.Dispose();
            Skip.If(true, "HIP unavailable.");
        }
        return backend;
    }

    private static OpenClBackend OpenClOrSkip()
    {
        var backend = new OpenClBackend();
        if (backend.InitializationState == GpuBackendInitializationState.Failed)
        {
            var failure = backend.InitializationException;
            backend.Dispose();
            throw new InvalidOperationException("OpenCL was detected, but backend initialization failed.", failure);
        }
        if (!backend.IsAvailable)
        {
            backend.Dispose();
            Skip.If(true, "OpenCL unavailable.");
        }
        return backend;
    }

    // Runs a CUDA check with one NVRTC backward variant forced: the tiled kernels, or past them the deterministic or
    // the atomic ones. The direct-PTX backward and the declared programs (which take some calls on Ampere) are kept out,
    // so the asserted variant is the one that ran on every device. Restores every switch.
    private static void WithCudaBackwardVariant(CudaBackend backend, bool tiled, bool deterministic, Action run)
    {
        bool previousMode = AiDotNetEngine.DeterministicMode, previousTiled = backend.TiledFlashAttentionBackwardEnabled;
        bool? previousPtx = DirectPtxFeatureGate.TestOverride, previousDeclared = backend.DeclaredKernelsSwitch;
        try
        {
            AiDotNetEngine.SetDeterministicMode(deterministic);
            backend.TiledFlashAttentionBackwardEnabled = tiled;
            DirectPtxFeatureGate.TestOverride = false;
            backend.DeclaredKernelsSwitch = false;
            run();
        }
        finally
        {
            AiDotNetEngine.SetDeterministicMode(previousMode);
            backend.TiledFlashAttentionBackwardEnabled = previousTiled;
            DirectPtxFeatureGate.TestOverride = previousPtx;
            backend.DeclaredKernelsSwitch = previousDeclared;
        }
    }

    private static string? ExpectedCudaKernel(bool tiled, bool deterministic, int headDim) =>
        tiled ? (headDim <= 64 ? "tiled_t32" : "tiled_t16") : deterministic ? "deterministic" : "atomic";

    private static float[] Values(int count, int salt)
    {
        var v = new float[count];
        for (int i = 0; i < count; i++) v[i] = (float)Math.Sin(0.37 * (i + 1) * salt + salt) * 0.8f;
        return v;
    }

    private static Tensor<double> AsDouble(float[] data, params int[] shape) =>
        new(data.Select(x => (double)x).ToArray(), shape);

    private sealed class Reference
    {
        public double[] Output = Array.Empty<double>(), Stats = Array.Empty<double>();
        public double[] GradQuery = Array.Empty<double>(), GradKey = Array.Empty<double>(), GradValue = Array.Empty<double>();
    }

    private static Reference Cpu(float[] q, float[] k, float[] v, float[] gradOut, float[]? bias,
        int b, int h, int sq, int sk, int d, bool causal, double rate, ulong seed)
    {
        var engine = new CpuEngine();
        var qt = AsDouble(q, b, h, sq, d);
        var kt = AsDouble(k, b, h, sk, d);
        var vt = AsDouble(v, b, h, sk, d);
        var bt = bias is null ? null : AsDouble(bias, b, h, sq, sk);
        double scale = 1.0 / Math.Sqrt(d);
        var output = engine.FlashAttention(qt, kt, vt, scale, causal, out var stats, bt, rate, seed);
        engine.FlashAttentionBackward(AsDouble(gradOut, b, h, sq, d), qt, kt, vt, output, stats, scale, causal,
            out var gq, out var gk, out var gv, bt, rate, seed);
        return new Reference
        {
            Output = output.ToArray(), Stats = stats.ToArray(),
            GradQuery = gq.ToArray(), GradKey = gk.ToArray(), GradValue = gv.ToArray(),
        };
    }

    private static void AssertClose(double[] expected, float[] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        double worst = 0;
        int at = -1;
        for (int i = 0; i < expected.Length; i++)
        {
            double error = Math.Abs(actual[i] - expected[i]) / Math.Max(1.0, Math.Abs(expected[i]));
            // A NaN error fails at once: kept as the running maximum, the next finite error would replace it
            // (error <= NaN is false), so [NaN, 0] against [0, 0] would pass.
            Assert.False(double.IsNaN(error), $"{what}: element {i} is NaN (expected {expected[i]}, got {actual[i]}).");
            if (error > worst) { worst = error; at = i; }
        }
        Assert.True(worst <= tolerance,
            $"{what}: worst scaled error {worst:E3} at {at} (expected {(at >= 0 ? expected[at] : 0)}, got {(at >= 0 ? actual[at] : 0)}).");
    }

    private static void Verify(IDirectGpuBackend backend, string label) => Verify(backend, label, Cases, null);

    // afterBackward sees each case that reaches the hand-written backward (dropout on or a bias; rate 0 without a bias
    // takes the declared route) with its head dimension, so a caller can assert which kernel ran.
    private static void Verify(IDirectGpuBackend backend, string label,
        IEnumerable<(int B, int H, int Sq, int Sk, int D, bool Causal, bool Bias, double Rate, ulong Seed)> cases,
        Action<string, int>? afterBackward)
    {
        foreach (var (b, h, sq, sk, d, causal, hasBias, rate, seed) in cases)
        {
            string what = $"{label} B{b} H{h} Sq{sq} Sk{sk} D{d} causal={causal} bias={hasBias} p={rate}";
            float[] q = Values(b * h * sq * d, 1), k = Values(b * h * sk * d, 2), v = Values(b * h * sk * d, 3);
            float[] gradOut = Values(b * h * sq * d, 5);
            float[]? bias = hasBias ? Values(b * h * sq * sk, 4).Select(x => x * 0.5f).ToArray() : null;
            var expected = Cpu(q, k, v, gradOut, bias, b, h, sq, sk, d, causal, rate, seed);

            using var qb = backend.AllocateBuffer(q);
            using var kb = backend.AllocateBuffer(k);
            using var vb = backend.AllocateBuffer(v);
            using var gob = backend.AllocateBuffer(gradOut);
            using var biasBuffer = bias is null ? null : backend.AllocateBuffer(bias);
            using var output = backend.AllocateBuffer(b * h * sq * d);
            using var stats = backend.AllocateBuffer(b * h * sq);
            float scale = (float)(1.0 / Math.Sqrt(d));
            int biasStride = hasBias ? h * sq * sk : 0;
            backend.FlashAttentionV2(qb, kb, vb, output, stats, b, h, sq, sk, d, scale, causal,
                biasBuffer, biasStride, rate, seed);
            AssertClose(expected.Output, backend.DownloadBuffer(output), 2e-4, what + " output");
            AssertClose(expected.Stats, backend.DownloadBuffer(stats), 2e-4, what + " log-sum-exp");

            using var gq = backend.AllocateBuffer(b * h * sq * d);
            using var gk = backend.AllocateBuffer(b * h * sk * d);
            using var gv = backend.AllocateBuffer(b * h * sk * d);
            backend.Fill(gq, 0f, b * h * sq * d);
            backend.Fill(gk, 0f, b * h * sk * d);
            backend.Fill(gv, 0f, b * h * sk * d);
            if (backend is CudaBackend cudaRun) cudaRun.LastFlashAttentionBackwardKernel = null;
            backend.FlashAttentionBackward(gob, qb, kb, vb, output, stats, gq, gk, gv, b, h, sq, sk, d, scale, causal,
                biasBuffer, biasStride, rate, seed);
            if (rate > 0 || hasBias) afterBackward?.Invoke(what, d);
            AssertClose(expected.GradQuery, backend.DownloadBuffer(gq), 5e-4, what + " dQ");
            AssertClose(expected.GradKey, backend.DownloadBuffer(gk), 5e-4, what + " dK");
            AssertClose(expected.GradValue, backend.DownloadBuffer(gv), 5e-4, what + " dV");
        }
    }

    // The default backward kernels, then the deterministic (atomic-free) ones.
    private static void VerifyBothBackwardForms(IDirectGpuBackend backend, string label)
    {
        bool previous = AiDotNetEngine.DeterministicMode;
        try
        {
            AiDotNetEngine.SetDeterministicMode(false);
            Verify(backend, label);
            AiDotNetEngine.SetDeterministicMode(true);
            Verify(backend, label + " deterministic");
        }
        finally
        {
            AiDotNetEngine.SetDeterministicMode(previous);
        }
    }

    // A seed at rate 0.5 that keeps key 0 and drops key 1 of row 0 in slice 0.
    private static ulong SeedKeepingOnlyKeyZero(double rate)
    {
        for (ulong seed = 0; seed < 4096; seed++)
        {
            var drop = new AttentionDropout(rate, seed);
            if (drop.Keeps(0, 0, 0) && !drop.Keeps(0, 0, 1)) return seed;
        }
        throw new InvalidOperationException("No seed keeps only key 0.");
    }

    // Q = K = 0, V row 0 = MaxValue * e0 (the other rows 0), every dO row e0, rate 0.5 with key 0 kept in row 0: the
    // forward is finite, but the kept key's Z * dP = 2 * MaxValue overflows on its own while P Z dP - P D is in range.
    // dS must therefore stay finite, so dQ = dS K and dK = dS Q are exactly 0; the old P (Z dP - D) gave Inf * 0 = NaN.
    // With two keys a fused multiply-add can still form Z dP - D = MaxValue exactly, so four keys (P = 1/4, where
    // Z dP - D = 1.5 MaxValue overflows even unrounded) make the case fail the old formula on FMA hardware too.
    // The backward reads the CPU's output and statistics, so only the backward is under test.
    private static void VerifyKeptKeyOverflow(IDirectGpuBackend backend, string label)
    {
        VerifyKeptKeyOverflow(backend, label + " Sk2", 1, 2, 1);
        VerifyKeptKeyOverflow(backend, label + " Sk4", 1, 4, 1);
    }

    private static void VerifyKeptKeyOverflow(IDirectGpuBackend backend, string label, int sq, int sk, int d,
        Action<string>? afterBackward = null)
    {
        const double rate = 0.5;
        ulong seed = SeedKeepingOnlyKeyZero(rate);
        float[] q = new float[sq * d], k = new float[sk * d], v = new float[sk * d], gradOut = new float[sq * d];
        v[0] = float.MaxValue;
        for (int i = 0; i < sq; i++) gradOut[i * d] = 1f;
        var expected = Cpu(q, k, v, gradOut, null, 1, 1, sq, sk, d, false, rate, seed);

        using var qb = backend.AllocateBuffer(q);
        using var kb = backend.AllocateBuffer(k);
        using var vb = backend.AllocateBuffer(v);
        using var gob = backend.AllocateBuffer(gradOut);
        using var output = backend.AllocateBuffer(expected.Output.Select(x => (float)x).ToArray());
        using var stats = backend.AllocateBuffer(expected.Stats.Select(x => (float)x).ToArray());
        using var gq = backend.AllocateBuffer(sq * d);
        using var gk = backend.AllocateBuffer(sk * d);
        using var gv = backend.AllocateBuffer(sk * d);
        backend.Fill(gq, 0f, sq * d);
        backend.Fill(gk, 0f, sk * d);
        backend.Fill(gv, 0f, sk * d);
        if (backend is CudaBackend cudaRun) cudaRun.LastFlashAttentionBackwardKernel = null;
        backend.FlashAttentionBackward(gob, qb, kb, vb, output, stats, gq, gk, gv, 1, 1, sq, sk, d,
            (float)(1.0 / Math.Sqrt(d)), false, null, 0, rate, seed);
        afterBackward?.Invoke(label);
        float[] dq = backend.DownloadBuffer(gq), dk = backend.DownloadBuffer(gk), dv = backend.DownloadBuffer(gv);
        for (int i = 0; i < dq.Length; i++) Assert.True(dq[i] == 0f, $"{label} dQ[{i}] = {dq[i]}, expected exactly 0.");
        for (int i = 0; i < dk.Length; i++) Assert.True(dk[i] == 0f, $"{label} dK[{i}] = {dk[i]}, expected exactly 0.");
        Assert.All(dv, x => Assert.True(!float.IsNaN(x) && !float.IsInfinity(x), $"{label} dV holds {x}."));
        AssertClose(expected.GradValue, dv, 5e-4, label + " overflow dV");
    }

    private static void VerifyKeptKeyOverflowBothForms(IDirectGpuBackend backend, string label)
    {
        bool previous = AiDotNetEngine.DeterministicMode;
        try
        {
            AiDotNetEngine.SetDeterministicMode(false);
            VerifyKeptKeyOverflow(backend, label);
            AiDotNetEngine.SetDeterministicMode(true);
            VerifyKeptKeyOverflow(backend, label + " deterministic");
        }
        finally
        {
            AiDotNetEngine.SetDeterministicMode(previous);
        }
    }

    // Every NVRTC backward kernel, each forced in turn and asserted: the tiled pair at tile 32 (head dimension 1) and
    // tile 16 (head dimension 96), then the atomic and the deterministic kernels past the tiled ones.
    [SkippableTheory]
    [InlineData(true, false, 1)]
    [InlineData(true, false, 96)]
    [InlineData(false, false, 1)]
    [InlineData(false, true, 1)]
    [InlineData(false, false, 96)]
    [InlineData(false, true, 96)]
    public void Cuda_dropout_backward_keeps_an_overflowing_kept_key_finite(bool tiled, bool deterministic, int d)
    {
        using var backend = CudaOrSkip();
        string? kernel = ExpectedCudaKernel(tiled, deterministic, d);
        void Ran(string what) => Assert.True(kernel == backend.LastFlashAttentionBackwardKernel,
            $"{what}: expected the {kernel} backward, ran {backend.LastFlashAttentionBackwardKernel ?? "none"}.");
        WithCudaBackwardVariant(backend, tiled, deterministic, () =>
        {
            VerifyKeptKeyOverflow(backend, $"CUDA {kernel} Sk2", 1, 2, d, Ran);
            VerifyKeptKeyOverflow(backend, $"CUDA {kernel} Sk4", 1, 4, d, Ran);
        });
    }

    [SkippableFact]
    public void Hip_dropout_backward_keeps_an_overflowing_kept_key_finite()
    { using var backend = HipOrSkip(); VerifyKeptKeyOverflowBothForms(backend, "HIP"); }

    [SkippableFact]
    public void OpenCl_dropout_backward_keeps_an_overflowing_kept_key_finite()
    { using var backend = OpenClOrSkip(); VerifyKeptKeyOverflowBothForms(backend, "OpenCL"); }

    [SkippableFact]
    public void Metal_dropout_backward_keeps_an_overflowing_kept_key_finite()
    {
#if NET5_0_OR_GREATER
        Skip.IfNot(OperatingSystem.IsMacOS() || OperatingSystem.IsIOS(), "Metal unavailable on this OS.");
#else
        Skip.IfNot(System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.OSX), "Metal unavailable on this OS.");
#endif
        using var backend = new MetalBackend(); Skip.IfNot(backend.IsAvailable, "Metal unavailable."); VerifyKeptKeyOverflow(backend, "Metal");
    }

    [SkippableFact]
    public void Vulkan_dropout_backward_keeps_an_overflowing_kept_key_finite()
    { var backend = VulkanBackend.Instance; Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan unavailable."); VerifyKeptKeyOverflow(backend, "Vulkan"); }

#if NET7_0_OR_GREATER
    [SkippableFact]
    public void WebGpu_dropout_backward_keeps_an_overflowing_kept_key_finite()
    { var backend = DawnHostedWebGpu.BackendOrSkip(); VerifyKeptKeyOverflow(backend, "WebGPU"); }
#endif

    // Each NVRTC backward kernel forced in turn, with the one that ran asserted for every case that reaches it: the
    // shared cases take tile 32 when tiled, Tile16Cases tile 16; past the tiled pair, the atomic and deterministic ones.
    [SkippableTheory]
    [InlineData(true, false, false)]
    [InlineData(true, false, true)]
    [InlineData(false, false, false)]
    [InlineData(false, true, false)]
    [InlineData(false, false, true)]
    [InlineData(false, true, true)]
    public void Cuda_fused_attention_dropout_matches_cpu(bool tiled, bool deterministic, bool tile16Cases)
    {
        using var backend = CudaOrSkip();
        WithCudaBackwardVariant(backend, tiled, deterministic, () =>
            Verify(backend, $"CUDA tiled={tiled} deterministic={deterministic}", tile16Cases ? Tile16Cases : Cases,
                (what, d) =>
                {
                    string? kernel = ExpectedCudaKernel(tiled, deterministic, d);
                    Assert.True(kernel == backend.LastFlashAttentionBackwardKernel,
                        $"{what}: expected the {kernel} backward, ran {backend.LastFlashAttentionBackwardKernel ?? "none"}.");
                }));
    }

    // Past gridDim.y's 65535 the tiled kernels (slice = blockIdx.y, no grid-stride loop) cannot launch, so 65536 slices
    // with dropout must take a grid-striding kernel and still produce the CPU's gradients from the backend directly.
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Cuda_dropout_backward_past_the_grid_limit_takes_a_grid_striding_kernel(bool deterministic)
    {
        using var backend = CudaOrSkip();
        const int b = 4096, h = 16, s = 1, d = 8;
        const double rate = 0.25;
        const ulong seed = 21;
        float[] q = Values(b * h * s * d, 1), k = Values(b * h * s * d, 2), v = Values(b * h * s * d, 3);
        float[] gradOut = Values(b * h * s * d, 5);
        var expected = Cpu(q, k, v, gradOut, null, b, h, s, s, d, false, rate, seed);
        WithCudaBackwardVariant(backend, tiled: true, deterministic, () =>
        {
            using var qb = backend.AllocateBuffer(q);
            using var kb = backend.AllocateBuffer(k);
            using var vb = backend.AllocateBuffer(v);
            using var gob = backend.AllocateBuffer(gradOut);
            using var output = backend.AllocateBuffer(expected.Output.Select(x => (float)x).ToArray());
            using var stats = backend.AllocateBuffer(expected.Stats.Select(x => (float)x).ToArray());
            using var gq = backend.AllocateBuffer(b * h * s * d);
            using var gk = backend.AllocateBuffer(b * h * s * d);
            using var gv = backend.AllocateBuffer(b * h * s * d);
            backend.Fill(gq, 0f, b * h * s * d);
            backend.Fill(gk, 0f, b * h * s * d);
            backend.Fill(gv, 0f, b * h * s * d);
            backend.LastFlashAttentionBackwardKernel = null;
            backend.FlashAttentionBackward(gob, qb, kb, vb, output, stats, gq, gk, gv, b, h, s, s, d,
                (float)(1.0 / Math.Sqrt(d)), false, null, 0, rate, seed);
            Assert.Equal(deterministic ? "deterministic" : "atomic", backend.LastFlashAttentionBackwardKernel);
            AssertClose(expected.GradQuery, backend.DownloadBuffer(gq), 5e-4, "65536-slice dQ");
            AssertClose(expected.GradKey, backend.DownloadBuffer(gk), 5e-4, "65536-slice dK");
            AssertClose(expected.GradValue, backend.DownloadBuffer(gv), 5e-4, "65536-slice dV");
        });
    }

    // Past flash_attention_v2's MAX_HEAD_DIM (128) the kernel returns without writing; with dropout (or a bias) the
    // declared route is skipped, so the launch must refuse loudly rather than hand back unwritten buffers.
    [SkippableFact]
    public void Cuda_dropout_past_the_kernels_head_dim_is_refused_and_the_engine_falls_back()
    {
        const int b = 1, h = 1, s = 32, d = 160;
        const double rate = 0.25;
        const ulong seed = 3;
        using var backend = CudaOrSkip();
        {
            float[] q = Values(b * h * s * d, 1), k = Values(b * h * s * d, 2), v = Values(b * h * s * d, 3);
            using var qb = backend.AllocateBuffer(q);
            using var kb = backend.AllocateBuffer(k);
            using var vb = backend.AllocateBuffer(v);
            using var output = backend.AllocateBuffer(b * h * s * d);
            using var stats = backend.AllocateBuffer(b * h * s);
            float scale = (float)(1.0 / Math.Sqrt(d));
            Assert.Throws<NotSupportedException>(() => backend.FlashAttentionV2(qb, kb, vb, output, stats, b, h, s, s, d,
                scale, false, null, 0, rate, seed));
            // The hand-written backward holds a query row in a MAX_HEAD_DIM register array: it refuses too.
            using var gq = backend.AllocateBuffer(b * h * s * d);
            using var gk = backend.AllocateBuffer(b * h * s * d);
            using var gv = backend.AllocateBuffer(b * h * s * d);
            Assert.Throws<NotSupportedException>(() => backend.FlashAttentionBackward(qb, qb, kb, vb, output, stats,
                gq, gk, gv, b, h, s, s, d, scale, false, null, 0, rate, seed));
        }

        // The engine runs on the very CUDA backend that refused above (not whatever backend discovery would pick), and
        // the probe proves it attempted the CUDA forward and took its CPU fallback.
        using (var direct = new DirectGpuEngine(backend, borrowsBackend: true))
        using (var gpu = new DirectGpuTensorEngine(direct))
        {
            Assert.True(gpu.IsGpuAvailable, "The engine around the available CUDA backend reports no GPU.");
            var qt = new Tensor<float>(Values(b * h * s * d, 1), new[] { b, h, s, d });
            var kt = new Tensor<float>(Values(b * h * s * d, 2), new[] { b, h, s, d });
            var vt = new Tensor<float>(Values(b * h * s * d, 3), new[] { b, h, s, d });
            var expected = new CpuEngine().FlashAttention(qt, kt, vt, null, false, out _, null, rate, seed).ToArray()
                .Select(x => (double)x).ToArray();
            long fallbacksBefore = FallbackCount("FlashAttention: NotSupportedException");
            var actual = gpu.FlashAttention(qt, kt, vt, null, false, out _, null, rate, seed).ToArray();
            Assert.Equal(fallbacksBefore + 1, FallbackCount("FlashAttention: NotSupportedException"));
            AssertClose(expected, actual, 1e-5, "CUDA D160 dropout output");
        }
    }

    // "Nx op: Reason" entries of the process-wide fallback probe; counted before and after, never reset, because other
    // collections may run concurrently.
    // Every recorded fallback of the FlashAttention forward ("FlashAttention: <reason>"), whatever the reason.
    private static long FlashAttentionForwardFallbacks()
    {
        return ParsedFallbacks().Where(f => f.Key.StartsWith("FlashAttention:", StringComparison.Ordinal)).Sum(f => f.Count);
    }

    private static long FallbackCount(string key)
    {
        return ParsedFallbacks().Where(f => f.Key == key).Sum(f => f.Count);
    }

    // The probe's "Nx key" entries as (key, count).
    private static IEnumerable<(string Key, long Count)> ParsedFallbacks()
    {
        return GpuLaunchProbe.Fallbacks
            .Select(entry => (Entry: entry, At: entry.IndexOf("x ", StringComparison.Ordinal)))
            .Where(e => e.At > 0)
            .Select(e => (e.Entry.Substring(e.At + 2), long.Parse(e.Entry.Substring(0, e.At))));
    }

    [SkippableFact]
    public void Hip_fused_attention_dropout_matches_cpu()
    { using var backend = HipOrSkip(); VerifyBothBackwardForms(backend, "HIP"); }

    [SkippableFact]
    public void OpenCl_fused_attention_dropout_matches_cpu()
    { using var backend = OpenClOrSkip(); VerifyBothBackwardForms(backend, "OpenCL"); }

    [SkippableFact]
    public void Metal_fused_attention_dropout_matches_cpu()
    {
#if NET5_0_OR_GREATER
        Skip.IfNot(OperatingSystem.IsMacOS() || OperatingSystem.IsIOS(), "Metal unavailable on this OS.");
#else
        Skip.IfNot(System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.OSX), "Metal unavailable on this OS.");
#endif
        using var backend = new MetalBackend(); Skip.IfNot(backend.IsAvailable, "Metal unavailable."); Verify(backend, "Metal");
    }

    [SkippableFact]
    public void Vulkan_fused_attention_dropout_matches_cpu()
    { var backend = VulkanBackend.Instance; Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan unavailable."); Verify(backend, "Vulkan"); }

#if NET7_0_OR_GREATER
    [SkippableFact]
    public void WebGpu_fused_attention_dropout_matches_cpu()
    { var backend = DawnHostedWebGpu.BackendOrSkip(); Verify(backend, "WebGPU"); }
#endif

    // The engine end to end on whichever GPU backend it picks: the forward records the rate and seed with the node, so
    // the tape's device backward regenerates the forward's mask and matches the CPU's gradients. Each tape is bound to
    // the engine under test, and in the GPU arm a device kernel that fails rethrows (ThrowOnGpuKernelFallback) instead
    // of handing back CPU gradients that would make the comparison trivial; the CPU arm is the numerical reference.
    [SkippableFact]
    public void Engine_tape_gradients_through_fused_attention_dropout_match_cpu()
    {
        using var engine = new DirectGpuTensorEngine();
        Skip.IfNot(engine.IsGpuAvailable, "No GPU tensor engine.");
        const int b = 2, h = 2, s = 24, d = 16;
        const double rate = 0.3;
        const ulong seed = 4242UL;
        float[][] gpu;
        bool previousThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        try
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
            // The forward's capability catch does not consult the strict flag: a refused GPU forward would record CPU saved
            // state that the GPU backward could then consume, so the forward's fallbacks are counted and must not move.
            long forwardFallbacks = FlashAttentionForwardFallbacks();
            gpu = Engine(engine, b, h, s, d, rate, seed);
            Assert.Equal(forwardFallbacks, FlashAttentionForwardFallbacks());
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = previousThrow;
        }
        var cpu = Engine(new CpuEngine(), b, h, s, d, rate, seed);
        for (int i = 0; i < 4; i++)
            AssertClose(cpu[i].Select(x => (double)x).ToArray(), gpu[i], 5e-4, new[] { "output", "dQ", "dK", "dV" }[i]);
    }

    private static float[][] Engine(IEngine engine, int b, int h, int s, int d, double rate, ulong seed)
    {
        var q = new Tensor<float>(Values(b * h * s * d, 1), new[] { b, h, s, d });
        var k = new Tensor<float>(Values(b * h * s * d, 2), new[] { b, h, s, d });
        var v = new Tensor<float>(Values(b * h * s * d, 3), new[] { b, h, s, d });
        var w = new Tensor<float>(Values(b * h * s * d, 5), new[] { b, h, s, d });
        using var tape = new GradientTape<float>();
        tape.BindEngineIfUnset(engine);
        var output = engine.FlashAttention(q, k, v, null, true, out _, null, rate, seed);
        var loss = engine.ReduceSum(engine.TensorMultiply(output, w), null);
        var grads = tape.ComputeGradients(loss, new[] { q, k, v });
        Assert.Same(engine, tape.Engine);
        return new[] { output.ToArray(), grads[q].ToArray(), grads[k].ToArray(), grads[v].ToArray() };
    }

#if NET5_0_OR_GREATER
    // Under FP16 autocast the engine takes the tensor-core flash forward, which now fuses the dropout instead of falling
    // back; the output matches the CPU to FP16 accuracy (scaled by the keep factor).
    [SkippableFact]
    public void Engine_fp16_autocast_takes_the_ptx_flash_forward_with_dropout()
    {
        Skip.IfNot(DirectPtxRuntime.IsAvailable && CudaBackend.IsCudaAvailable, "Requires CUDA with NVRTC.");
        // An explicitly owned CUDA backend, independent of GpuBackendOptions.BackendOrder, used directly for the dispatch
        // count (no borrowed GetBackend, so no GPU-op lease is needed).
        using var backend = CudaOrSkip();
        Skip.IfNot(backend.GetDirectPtxRuntime().ComputeCapabilityMajor >= 8, "The flash kernel needs compute capability 8.0+.");
        using var direct = new DirectGpuEngine(backend, borrowsBackend: true);
        using var engine = new DirectGpuTensorEngine(direct);
        Assert.True(engine.IsGpuAvailable, "The engine around the available CUDA backend reports no GPU.");
        int[] shape = { 2, 4, 150, 64 };
        int n = shape.Aggregate(1, (x, y) => x * y);
        var q = new Tensor<float>(Values(n, 1), shape);
        var k = new Tensor<float>(Values(n, 2), shape);
        var v = new Tensor<float>(Values(n, 3), shape);
        const double rate = 0.2;
        const ulong seed = 31UL;
        long before = backend.DirectPtxFlashAttentionDispatchCount;
        Tensor<float> output;
        using (new AiDotNet.Tensors.Engines.Gpu.AutocastScope(AiDotNet.Tensors.Engines.Gpu.PrecisionMode.Float16))
            output = engine.FlashAttention(q, k, v, 0.125, true, out _, null, rate, seed);
        Assert.Equal(before + 1, backend.DirectPtxFlashAttentionDispatchCount);
        var expected = new CpuEngine().FlashAttention(q, k, v, 0.125, true, out _, null, rate, seed).ToArray();
        float[] actual = output.ToArray();
        double worst = 0;
        for (int i = 0; i < actual.Length; i++) worst = Math.Max(worst, Math.Abs(actual[i] - (double)expected[i]));
        Assert.True(worst <= 6e-3 / (1 - rate), $"max |err| {worst:E2}");
    }
#endif

    // The direct-PTX D64 backward (Ampere): its sequence buckets, causal and a per-batch bias, with dropout baked in.
    [SkippableTheory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void Cuda_direct_ptx_d64_backward_regenerates_the_dropout_mask(bool causal, bool hasBias)
    {
        using var backend = CudaOrSkip();
        bool? previous = DirectPtxFeatureGate.TestOverride;
        DirectPtxFeatureGate.TestOverride = true;
        try
        {
            Skip.IfNot(backend.IsDirectPtxFlashAttentionBackwardEnabled, "The D64 backward is validated on Ampere only.");
            const int b = 2, h = 2, sq = 32, sk = 64, d = 64;
            const double rate = 0.3;
            const ulong seed = 99UL;
            float[] q = Values(b * h * sq * d, 1), k = Values(b * h * sk * d, 2), v = Values(b * h * sk * d, 3);
            float[] gradOut = Values(b * h * sq * d, 5);
            float[]? bias = hasBias ? Values(b * h * sq * sk, 4).Select(x => x * 0.5f).ToArray() : null;
            var expected = Cpu(q, k, v, gradOut, bias, b, h, sq, sk, d, causal, rate, seed);

            using var qb = backend.AllocateBuffer(q);
            using var kb = backend.AllocateBuffer(k);
            using var vb = backend.AllocateBuffer(v);
            using var gob = backend.AllocateBuffer(gradOut);
            using var biasBuffer = bias is null ? null : backend.AllocateBuffer(bias);
            using var output = backend.AllocateBuffer(expected.Output.Select(x => (float)x).ToArray());
            using var stats = backend.AllocateBuffer(expected.Stats.Select(x => (float)x).ToArray());
            using var gq = backend.AllocateBuffer(b * h * sq * d);
            using var gk = backend.AllocateBuffer(b * h * sk * d);
            using var gv = backend.AllocateBuffer(b * h * sk * d);
            long before = backend.DirectPtxFlashAttentionBackwardDispatchCount;
            backend.FlashAttentionBackward(gob, qb, kb, vb, output, stats, gq, gk, gv, b, h, sq, sk, d,
                (float)(1.0 / Math.Sqrt(d)), causal, biasBuffer, hasBias ? h * sq * sk : 0, rate, seed);
            Assert.True(backend.DirectPtxFlashAttentionBackwardDispatchCount > before,
                $"The D64 backward did not launch: {backend.DirectPtxLastError}");
            AssertClose(expected.GradQuery, backend.DownloadBuffer(gq), 5e-4, "D64 dQ");
            AssertClose(expected.GradKey, backend.DownloadBuffer(gk), 5e-4, "D64 dK");
            AssertClose(expected.GradValue, backend.DownloadBuffer(gv), 5e-4, "D64 dV");
        }
        finally
        {
            DirectPtxFeatureGate.TestOverride = previous;
        }
    }

    // The direct-PTX D64 backward with a kept key whose Z * dP overflows (VerifyKeptKeyOverflow at head dimension 64).
    [SkippableFact]
    public void Cuda_direct_ptx_d64_backward_keeps_an_overflowing_kept_key_finite()
    {
        using var backend = CudaOrSkip();
        bool? previous = DirectPtxFeatureGate.TestOverride;
        DirectPtxFeatureGate.TestOverride = true;
        try
        {
            Skip.IfNot(backend.IsDirectPtxFlashAttentionBackwardEnabled, "The D64 backward is validated on Ampere only.");
            long before = backend.DirectPtxFlashAttentionBackwardDispatchCount;
            VerifyKeptKeyOverflow(backend, "D64", 32, 64, 64);
            Assert.True(backend.DirectPtxFlashAttentionBackwardDispatchCount > before,
                $"The D64 backward did not launch: {backend.DirectPtxLastError}");
        }
        finally
        {
            DirectPtxFeatureGate.TestOverride = previous;
        }
    }

    // The D64 backward's numerics run on Ampere only (above); its dropout PTX (the hash, the launch parameters, the
    // masked dP and dV) must still assemble on every compute capability 8.0+ device, with no local memory.
    [SkippableTheory]
    [InlineData(false, -1)]
    [InlineData(true, 0)]
    public void Ptx_d64_backward_with_dropout_assembles(bool causal, int biasBatchStride)
    {
        Skip.IfNot(DirectPtxRuntime.IsAvailable, "Requires an NVIDIA CUDA driver and GPU.");
        using var runtime = new DirectPtxRuntime();
        Skip.If(runtime.ComputeCapabilityMajor < 8, "Needs compute capability 8.0+.");
        string ptx = PtxFlashAttentionBackwardD64Kernel.EmitPtx(runtime.ComputeCapabilityMajor,
            runtime.ComputeCapabilityMinor, 2, 2, 32, 64, 0.125f, causal, biasBatchStride, hasDropout: true);
        Assert.Contains(".param .u32 drop_threshold", ptx);
        Assert.DoesNotContain("drop_threshold", PtxFlashAttentionBackwardD64Kernel.EmitPtx(runtime.ComputeCapabilityMajor,
            runtime.ComputeCapabilityMinor, 2, 2, 32, 64, 0.125f, causal, biasBatchStride));
        using var module = runtime.LoadModule(ptx);
        foreach (string entry in new[] { PtxFlashAttentionBackwardD64Kernel.GradQueryEntryPoint,
                     PtxFlashAttentionBackwardD64Kernel.GradKeyValueEntryPoint })
        {
            Assert.NotEqual(IntPtr.Zero, module.GetFunction(entry, out DirectPtxFunctionInfo info));
            Assert.Equal(0, info.LocalBytesPerThread);
        }
    }

#if NETCOREAPP
    // The tensor-core FP16 flash forward with dropout, against fp64 of the same FP16-rounded inputs: P is masked after the
    // row sums (so the log-sum-exp stays pre-dropout) and the output is scaled by 1 / (1 - p). Ragged lengths cross the
    // 64-key tiles, and grouped heads check the mask's slice is the query head.
    [SkippableTheory]
    [InlineData(64, false, false)]
    [InlineData(64, true, true)]
    [InlineData(128, false, true)]
    [InlineData(128, true, false)]
    public void Ptx_flash_forward_fuses_the_dropout_mask(int d, bool causal, bool fp16Accumulate)
    {
        // Absence is the driver check the assembly theory uses; a runtime that fails to construct on a present driver
        // (a failed cuStreamCreate, say) fails the test.
        Skip.IfNot(DirectPtxRuntime.IsAvailable, "Requires an NVIDIA CUDA driver and GPU.");
        using (var runtime = new DirectPtxRuntime())
        {
            Skip.If(runtime.ComputeCapabilityMajor < 8, "Needs compute capability 8.0+.");
            using var kernel = new PtxFlashAttentionKernel(runtime, d, causal, fp16Accumulate, emitStats: true, dropout: true);
            const int b = 2, hq = 4, hkv = 2, sq = 100, sk = 130;
            const double rate = 0.4;
            var dropout = new AttentionDropout(rate, 0x1234_5678_9ABC_DEF0UL);
            var rng = new Random(d + (causal ? 1 : 0));
            Half[] q = Enumerable.Range(0, b * hq * sq * d).Select(_ => (Half)(rng.NextDouble() * 2 - 1)).ToArray();
            Half[] k = Enumerable.Range(0, b * hkv * sk * d).Select(_ => (Half)(rng.NextDouble() * 2 - 1)).ToArray();
            Half[] v = Enumerable.Range(0, b * hkv * sk * d).Select(_ => (Half)(rng.NextDouble() * 2 - 1)).ToArray();
            double scale = 1.0 / Math.Sqrt(d);

            var expected = new double[b * hq * sq * d];
            var expectedLse = new double[b * hq * sq];
            var logits = new double[sk];
            for (int bi = 0; bi < b; bi++)
                for (int h = 0; h < hq; h++)
                {
                    int kvh = h / (hq / hkv), slice = bi * hq + h;
                    for (int i = 0; i < sq; i++)
                    {
                        int qBase = (slice * sq + i) * d;
                        int visible = causal ? Math.Min(sk, i + 1) : sk;
                        double max = double.NegativeInfinity;
                        for (int j = 0; j < visible; j++)
                        {
                            int kBase = ((bi * hkv + kvh) * sk + j) * d;
                            double dot = 0;
                            for (int c = 0; c < d; c++) dot += (double)q[qBase + c] * (double)k[kBase + c];
                            logits[j] = dot * scale;
                            max = Math.Max(max, logits[j]);
                        }
                        double sum = 0;
                        for (int j = 0; j < visible; j++) sum += logits[j] = Math.Exp(logits[j] - max);
                        expectedLse[slice * sq + i] = max + Math.Log(sum);
                        for (int j = 0; j < visible; j++)
                        {
                            int vBase = ((bi * hkv + kvh) * sk + j) * d;
                            double p = logits[j] / sum * dropout.FactorDouble(slice, i, j);
                            for (int c = 0; c < d; c++) expected[qBase + c] += p * (double)v[vBase + c];
                        }
                    }
                }

            using var dq = runtime.AllocateBytes((nuint)(q.Length * 2));
            using var dk = runtime.AllocateBytes((nuint)(k.Length * 2));
            using var dv = runtime.AllocateBytes((nuint)(v.Length * 2));
            using var dout = runtime.AllocateBytes((nuint)(q.Length * 4));
            using var dlse = runtime.AllocateBytes((nuint)(expectedLse.Length * 4));
            dq.Upload<Half>(q);
            dk.Upload<Half>(k);
            dv.Upload<Half>(v);
            kernel.Launch(dq.Pointer, dk.Pointer, dv.Pointer, dout.Pointer, dlse.Pointer, b, hq, hkv, sq, sk, (float)scale,
                dropout: dropout);
            runtime.Synchronize();
            var actual = new float[q.Length];
            dout.Download<float>(actual);
            var actualLse = new float[expectedLse.Length];
            dlse.Download<float>(actualLse);

            double worst = 0;
            for (int i = 0; i < expected.Length; i++) worst = Math.Max(worst, Math.Abs(actual[i] - expected[i]));
            // The unmasked kernel's bound (P in FP16, FP16 tile partials) times the keep scale 1 / (1 - p).
            double bound = (fp16Accumulate ? 6e-3 : 3e-3) * dropout.KeepScale;
            Assert.True(worst <= bound, $"max |err| {worst:E2} > {bound:E2}");
            double worstLse = 0;
            for (int i = 0; i < expectedLse.Length; i++) worstLse = Math.Max(worstLse, Math.Abs(actualLse[i] - expectedLse[i]));
            Assert.True(worstLse <= 1e-3, $"log-sum-exp max |err| {worstLse:E2}");
            Assert.Throws<ArgumentException>(() => kernel.Launch(dq.Pointer, dk.Pointer, dv.Pointer, dout.Pointer,
                dlse.Pointer, b, hq, hkv, sq, sk, (float)scale));
        }
    }
#endif
}
