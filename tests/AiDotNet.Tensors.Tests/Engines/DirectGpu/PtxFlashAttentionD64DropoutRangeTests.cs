using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Ptx;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// The direct-PTX D64 FlashAttention backward with dropout, where an FP32 intermediate of a kept key overflows while the
/// exact dS = P (Z dP - D) scale stays in range: the dO.V reduction itself (dP = 2^128), the product (P Z) dP before the
/// 1/8 scale, and the dO.O row term D. With zero Q and K, dQ and dK must be exactly zero (an overflowed dS would turn
/// them into NaN through Inf * 0), and dV must match the fp64 CPU engine.
/// The emitted PTX is launched directly on any compute capability 8.0+ device (the backend admits it on Ampere only, so
/// a non-Ampere GPU still runs the kernel's numerics); on Ampere the backend dispatch is checked as well.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class PtxFlashAttentionD64DropoutRangeTests
{
    private const int S = 16, D = 64;
    private const double Rate = 0.75;
    private const ulong Seed = 7UL;
    private static readonly float Big = (float)Math.Pow(2, 127);

    private sealed class Reference
    {
        public double[] Output = Array.Empty<double>(), Stats = Array.Empty<double>();
        public double[] GradQuery = Array.Empty<double>(), GradKey = Array.Empty<double>(), GradValue = Array.Empty<double>();
    }

    private static Tensor<double> AsDouble(float[] data, params int[] shape) =>
        new(data.Select(x => (double)x).ToArray(), shape);

    private static Reference Cpu(float[] q, float[] k, float[] v, float[] gradOut, bool causal)
    {
        var engine = new CpuEngine();
        var qt = AsDouble(q, 1, 1, S, D);
        var kt = AsDouble(k, 1, 1, S, D);
        var vt = AsDouble(v, 1, 1, S, D);
        double scale = 1.0 / Math.Sqrt(D);
        var output = engine.FlashAttention(qt, kt, vt, scale, causal, out var stats, null, Rate, Seed);
        engine.FlashAttentionBackward(AsDouble(gradOut, 1, 1, S, D), qt, kt, vt, output, stats, scale, causal,
            out var gq, out var gk, out var gv, null, Rate, Seed);
        return new Reference
        {
            Output = output.ToArray(), Stats = stats.ToArray(),
            GradQuery = gq.ToArray(), GradKey = gk.ToArray(), GradValue = gv.ToArray(),
        };
    }

    private static unsafe (float[] Dq, float[] Dk, float[] Dv) LaunchEmittedPtx(
        DirectPtxRuntime runtime, float[] q, float[] k, float[] v, float[] gradOut, float[] output, float[] stats,
        bool causal)
    {
        string ptx = PtxFlashAttentionBackwardD64Kernel.EmitPtx(runtime.ComputeCapabilityMajor,
            runtime.ComputeCapabilityMinor, 1, 1, S, S, 0.125f, causal, -1, hasDropout: true);
        using var module = runtime.LoadModule(ptx);
        IntPtr dqFunction = module.GetFunction(PtxFlashAttentionBackwardD64Kernel.GradQueryEntryPoint, out var dqInfo);
        IntPtr dkvFunction = module.GetFunction(PtxFlashAttentionBackwardD64Kernel.GradKeyValueEntryPoint, out var dkvInfo);
        Assert.Equal(0, dqInfo.LocalBytesPerThread);
        Assert.Equal(0, dkvInfo.LocalBytesPerThread);
        // The blueprint's 64-register budget (checked on Ampere at construction) must hold with the FP64 fallback.
        Assert.True(dqInfo.RegistersPerThread <= 64, $"dQ uses {dqInfo.RegistersPerThread} registers.");
        Assert.True(dkvInfo.RegistersPerThread <= 64, $"dK/dV uses {dkvInfo.RegistersPerThread} registers.");

        using var goB = Upload(runtime, gradOut);
        using var qB = Upload(runtime, q);
        using var kB = Upload(runtime, k);
        using var vB = Upload(runtime, v);
        using var oB = Upload(runtime, output);
        using var lseB = Upload(runtime, stats);
        using var gqB = Upload(runtime, new float[S * D]);
        using var gkB = Upload(runtime, new float[S * D]);
        using var gvB = Upload(runtime, new float[S * D]);

        var dropout = new AttentionDropout(Rate, Seed);
        IntPtr go = goB.Pointer, qp = qB.Pointer, kp = kB.Pointer, vp = vB.Pointer, op = oB.Pointer, lse = lseB.Pointer;
        IntPtr gq = gqB.Pointer, gk = gkB.Pointer, gv = gvB.Pointer;
        uint threshold = dropout.Threshold, seedLo = dropout.SeedLo, seedHi = dropout.SeedHi;
        float keepScale = (float)dropout.KeepScale;
        uint blocks = (uint)(S / PtxFlashAttentionBackwardD64Kernel.WarpsPerBlock);
        uint threads = (uint)(PtxFlashAttentionBackwardD64Kernel.WarpsPerBlock * 32);

        void** dkv = stackalloc void*[12];
        dkv[0] = &go; dkv[1] = &qp; dkv[2] = &kp; dkv[3] = &vp; dkv[4] = &op; dkv[5] = &lse;
        dkv[6] = &gk; dkv[7] = &gv; dkv[8] = &threshold; dkv[9] = &seedLo; dkv[10] = &seedHi; dkv[11] = &keepScale;
        module.Launch(dkvFunction, blocks, 1, 1, threads, 1, 1, 0, dkv);

        void** dq = stackalloc void*[11];
        dq[0] = &go; dq[1] = &qp; dq[2] = &kp; dq[3] = &vp; dq[4] = &op; dq[5] = &lse;
        dq[6] = &gq; dq[7] = &threshold; dq[8] = &seedLo; dq[9] = &seedHi; dq[10] = &keepScale;
        module.Launch(dqFunction, blocks, 1, 1, threads, 1, 1, 0, dq);
        runtime.Synchronize();

        float[] dqHost = new float[S * D], dkHost = new float[S * D], dvHost = new float[S * D];
        gqB.Download<float>(dqHost);
        gkB.Download<float>(dkHost);
        gvB.Download<float>(dvHost);
        return (dqHost, dkHost, dvHost);
    }

    private static DirectPtxBuffer Upload(DirectPtxRuntime runtime, float[] data)
    {
        var buffer = runtime.AllocateBytes((nuint)(data.Length * sizeof(float)));
        buffer.Upload<float>(data);
        return buffer;
    }

    private static void AssertGradients(Reference expected, float[] dq, float[] dk, float[] dv, string label)
    {
        for (int i = 0; i < dq.Length; i++) Assert.True(dq[i] == 0f, $"{label} dQ[{i}] = {dq[i]}, expected exactly 0.");
        for (int i = 0; i < dk.Length; i++) Assert.True(dk[i] == 0f, $"{label} dK[{i}] = {dk[i]}, expected exactly 0.");
        Assert.Equal(expected.GradValue.Length, dv.Length);
        double worst = 0;
        int at = -1;
        for (int i = 0; i < dv.Length; i++)
        {
            Assert.False(float.IsNaN(dv[i]) || float.IsInfinity(dv[i]), $"{label} dV[{i}] = {dv[i]}.");
            Assert.True(!double.IsNaN(expected.GradValue[i]) && !double.IsInfinity(expected.GradValue[i]),
                $"{label} reference dV[{i}] = {expected.GradValue[i]}.");
            double error = Math.Abs(dv[i] - expected.GradValue[i]) / Math.Max(1.0, Math.Abs(expected.GradValue[i]));
            if (error > worst) { worst = error; at = i; }
        }
        Assert.True(worst <= 5e-4, $"{label} dV: worst scaled error {worst:E3} at {at}.");
        // The reference itself must have exact zero dQ and dK (zero Q and K), so the case is well posed.
        Assert.All(expected.GradQuery, x => Assert.Equal(0.0, x));
        Assert.All(expected.GradKey, x => Assert.Equal(0.0, x));
    }

    private static void Run(float[] v, float[] gradOut, bool causal, string label)
    {
        Skip.IfNot(DirectPtxRuntime.IsAvailable && CudaBackend.IsCudaAvailable, "Requires an NVIDIA CUDA driver and GPU.");
        float[] q = new float[S * D], k = new float[S * D];
        var expected = Cpu(q, k, v, gradOut, causal);
        float[] output = expected.Output.Select(x => (float)x).ToArray();
        float[] stats = expected.Stats.Select(x => (float)x).ToArray();
        Assert.All(output, x => Assert.False(float.IsNaN(x) || float.IsInfinity(x), $"{label} forward output {x}."));

        using (var runtime = new DirectPtxRuntime())
        {
            Skip.If(runtime.ComputeCapabilityMajor < 8, "The D64 backward PTX targets compute capability 8.0+.");
            var (dq, dk, dv) = LaunchEmittedPtx(runtime, q, k, v, gradOut, output, stats, causal);
            AssertGradients(expected, dq, dk, dv, label + " (emitted PTX)");
        }

        using var backend = new CudaBackend();
        Assert.True(backend.IsAvailable, "CUDA is present but the backend failed to initialize.");
        bool? previous = DirectPtxFeatureGate.TestOverride;
        DirectPtxFeatureGate.TestOverride = true;
        try
        {
            // The backend admits the D64 backward on Ampere only; the emitted-PTX launch above covers other GPUs.
            if (!backend.IsDirectPtxFlashAttentionBackwardEnabled) return;
            using var qb = backend.AllocateBuffer(q);
            using var kb = backend.AllocateBuffer(k);
            using var vb = backend.AllocateBuffer(v);
            using var gob = backend.AllocateBuffer(gradOut);
            using var ob = backend.AllocateBuffer(output);
            using var sb = backend.AllocateBuffer(stats);
            using var gq = backend.AllocateBuffer(S * D);
            using var gk = backend.AllocateBuffer(S * D);
            using var gv = backend.AllocateBuffer(S * D);
            long before = backend.DirectPtxFlashAttentionBackwardDispatchCount;
            backend.FlashAttentionBackward(gob, qb, kb, vb, ob, sb, gq, gk, gv, 1, 1, S, S, D,
                0.125f, causal, null, 0, Rate, Seed);
            Assert.True(backend.DirectPtxFlashAttentionBackwardDispatchCount > before,
                $"The D64 backward did not launch: {backend.DirectPtxLastError}");
            AssertGradients(expected, backend.DownloadBuffer(gq), backend.DownloadBuffer(gk),
                backend.DownloadBuffer(gv), label + " (backend)");
        }
        finally
        {
            DirectPtxFeatureGate.TestOverride = previous;
        }
    }

    // Review case: dO.V = 2 * 2^127 overflows the FP32 reduction itself for kept key 0 of query row 1.
    [SkippableFact]
    public void Ptx_d64_dropout_backward_survives_an_overflowing_kept_dov_reduction()
    {
        var dropout = new AttentionDropout(Rate, Seed);
        Assert.True(dropout.Keeps(0, 1, 0), "Seed 7 at rate 0.75 must keep key 0 for query row 1.");
        float[] v = new float[S * D], gradOut = new float[S * D];
        v[0 * D + 0] = Big;
        gradOut[1 * D + 0] = 2f;
        Run(v, gradOut, causal: false, "dO.V overflow");
    }

    // Review case: two kept keys (P Z = 2) with dP = +-2^127, so (P Z) dP overflows before the 1/8 scale; D = 0.
    [SkippableFact]
    public void Ptx_d64_dropout_backward_survives_an_overflowing_score_product()
    {
        var dropout = new AttentionDropout(Rate, Seed);
        Assert.True(dropout.Keeps(0, 1, 0), "Seed 7 at rate 0.75 must keep key 0 for query row 1.");
        Assert.True(dropout.Keeps(0, 1, 1), "Seed 7 at rate 0.75 must keep key 1 for query row 1.");
        float[] v = new float[S * D], gradOut = new float[S * D];
        v[0 * D + 0] = Big;
        v[1 * D + 0] = -Big;
        gradOut[1 * D + 0] = 1f;
        Run(v, gradOut, causal: true, "(P Z) dP overflow");
    }

    // The row term: dO.O = 8 * 2^125 = 2^128 overflows in FP32, so P * D is Inf even for keys whose dP is zero.
    [SkippableFact]
    public void Ptx_d64_dropout_backward_survives_an_overflowing_row_dot()
    {
        var dropout = new AttentionDropout(Rate, Seed);
        Assert.True(dropout.Keeps(0, 1, 0), "Seed 7 at rate 0.75 must keep key 0 for query row 1.");
        float[] v = new float[S * D], gradOut = new float[S * D];
        v[0 * D + 0] = Big;
        gradOut[1 * D + 0] = 8f;
        Run(v, gradOut, causal: false, "dO.O overflow");
    }
}
