#if NET6_0_OR_GREATER
// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Diagnostics;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using AiDotNet.Tensors.Engines.DirectGpu.Metal;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// The checkpointed GLA BPTT backward of every backend, driven directly rather than through whichever backend the
/// engine picked: all four gradients must match the managed backward and a finite-difference derivative of an
/// independent double-precision forward, every gradient element must be written (the outputs start as NaN), and the
/// launch must move nothing across the host-device boundary. The sequence lengths cover one step, a whole number of
/// <c>ceil(sqrt(S))</c> chunks, and a partial last chunk; the head sizes cover one key-column slice, several slices
/// with a short last one (65, 113, 200), the 256 maximum, and on CUDA each kernel the backward picks (chunk-parallel
/// for heads up to 32 / 64 / 96 / 128 / 256 at 16+ steps, else the 1024-thread tile up to 108, else the slices).
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class GlaScanBackwardBackendParityTests
{
    public static TheoryData<int, int, int, int> Shapes => new()
    {
        { 1, 1, 8, 2 },    // chunk 1, one chunk
        { 2, 16, 32, 4 },  // chunk 4, four whole chunks
        { 1, 37, 16, 2 },  // chunk 7, five whole chunks and a 2-step tail
        { 2, 20, 130, 2 }, // head 65: several slices, the last one short (CUDA: chunk-parallel, 96-column variant)
        { 1, 12, 65, 1 },  // head 65 under 16 steps (CUDA: the 1024-thread tile)
        { 1, 17, 128, 1 }, // CUDA: chunk-parallel, 128-column variant
        { 1, 11, 113, 1 }, // head 113 under 16 steps (CUDA: the slices kernel, 4 slices of <= 29 columns)
        { 1, 16, 200, 1 }, // CUDA: chunk-parallel, 256-column variant
        { 1, 9, 256, 1 },  // the widest head (CUDA: the slices kernel, 32 registers per thread)
        { 3, 2, 96, 3 },   // two steps, a single 2-step chunk
        { 2, 3, 4, 4 },    // scalar heads (head 1), as MinLSTM scans its gates
        { 2, 3, 16, 16 },  // scalar heads, more of them
    };

    private static float[] Values(int count, int seed, bool gate)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var v = new float[count];
        for (int i = 0; i < count; i++)
            v[i] = gate ? (float)(0.2 + 0.75 * rng.NextDouble()) : (float)(rng.NextDouble() - 0.5);
        return v;
    }

    private static void Check(IDirectGpuBackend backend, int batch, int seqLen, int modelDim, int numHeads)
    {
        int headDim = modelDim / numHeads;
        int n = batch * seqLen * modelDim, ng = batch * seqLen * numHeads;
        int[] shape = { batch, seqLen, modelDim }, gateShape = { batch, seqLen, numHeads };
        var host = new[] { Values(n, 41, false), Values(n, 42, false), Values(n, 43, false), Values(ng, 44, true) };
        var dOut = Values(n, 45, false);

        // Managed reference: loss = sum(out * dOut), so the output gradient is dOut.
        var cpu = new CpuEngine();
        var inputs = host.Select((h, i) => new Tensor<float>(h, i < 3 ? shape : gateShape)).ToArray();
        var expected = new float[4][];
        using (var tape = new GradientTape<float>())
        {
            var output = cpu.GlaScanForward(inputs[0], inputs[1], inputs[2], inputs[3], numHeads);
            var loss = cpu.ReduceSum(cpu.TensorMultiply(output, new Tensor<float>(dOut, shape)), null);
            var grads = tape.ComputeGradients(loss, inputs);
            for (int i = 0; i < 4; i++) expected[i] = grads[inputs[i]].ToArray();
        }

        var bufs = host.Select(backend.AllocateBuffer).ToArray();
        using var dOutB = backend.AllocateBuffer(dOut);
        // NaN-filled outputs: the backward overwrites every element, it does not accumulate into them.
        var gradBufs = new[] { n, n, n, ng }.Select(len => backend.AllocateBuffer(Enumerable.Repeat(float.NaN, len).ToArray())).ToArray();
        try
        {
            GpuResidencyScope scope;
            using (scope = GpuResidencyScope.Begin(captureOperations: true))
            {
                backend.GlaScanBackward(dOutB, bufs[0], bufs[1], bufs[2], bufs[3],
                    gradBufs[0], gradBufs[1], gradBufs[2], gradBufs[3],
                    batch, seqLen, modelDim, numHeads, headDim);
            }
            Assert.True(scope.Uploads + scope.Downloads == 0,
                "the scan backward crossed the host-device boundary: "
                + string.Join(", ", scope.Events.Select(e => $"{e.Kind} {e.Bytes} B {e.Operation}")));

            string[] names = { "dQ", "dK", "dV", "dGate" };
            for (int g = 0; g < 4; g++)
            {
                var actual = backend.DownloadBuffer(gradBufs[g]);
                double scale = Math.Max(expected[g].Max(Math.Abs), 1e-6);
                for (int i = 0; i < expected[g].Length; i++)
                    Assert.True(Math.Abs(expected[g][i] - actual[i]) <= 2e-4 * scale,
                        $"{names[g]}[{i}]: cpu {expected[g][i]}, gpu {actual[i]} (scale {scale})");
            }
            var first = gradBufs.Select(backend.DownloadBuffer).ToArray();
            CheckFiniteDifferences(host, dOut, first, batch, seqLen, modelDim, numHeads);

            // Deterministic mode (the default): a second run reproduces every bit.
            if (GpuDeterminism.IsActive)
            {
                var again = new[] { n, n, n, ng }.Select(len => backend.AllocateBuffer(Enumerable.Repeat(float.NaN, len).ToArray())).ToArray();
                try
                {
                    backend.GlaScanBackward(dOutB, bufs[0], bufs[1], bufs[2], bufs[3], again[0], again[1], again[2], again[3],
                        batch, seqLen, modelDim, numHeads, headDim);
                    for (int g = 0; g < 4; g++)
                    {
                        var second = backend.DownloadBuffer(again[g]);
                        for (int i = 0; i < second.Length; i++)
                            Assert.True(BitConverter.SingleToInt32Bits(first[g][i]) == BitConverter.SingleToInt32Bits(second[i]),
                                $"{names[g]}[{i}] differs between two runs: {first[g][i]} vs {second[i]}");
                    }
                }
                finally
                {
                    foreach (var b in again) b.Dispose();
                }
            }
        }
        finally
        {
            foreach (var b in bufs) b.Dispose();
            foreach (var b in gradBufs) b.Dispose();
        }
    }

    // loss = sum(out * dOut) of an independent double-precision forward, out_t[di] = sum_ki S_t[di][ki] q_t[ki] with
    // S_t = g_t S_{t-1} + v_t k_t^T.
    private static double Loss(double[][] x, float[] dOut, int batch, int seqLen, int modelDim, int numHeads)
    {
        int headDim = modelDim / numHeads;
        var state = new double[headDim * headDim];
        double loss = 0;
        for (int b = 0; b < batch; b++)
            for (int h = 0; h < numHeads; h++)
            {
                Array.Clear(state, 0, state.Length);
                for (int t = 0; t < seqLen; t++)
                {
                    int off = (b * seqLen + t) * modelDim + h * headDim;
                    double g = x[3][(b * seqLen + t) * numHeads + h];
                    for (int di = 0; di < headDim; di++)
                    {
                        double o = 0;
                        for (int ki = 0; ki < headDim; ki++)
                        {
                            int e = di * headDim + ki;
                            state[e] = g * state[e] + x[2][off + di] * x[1][off + ki];
                            o += state[e] * x[0][off + ki];
                        }
                        loss += o * dOut[off + di];
                    }
                }
            }
        return loss;
    }

    // Central differences at a few entries of each input (the loss is linear in q, k and v, a polynomial in the gate).
    private static void CheckFiniteDifferences(float[][] host, float[] dOut, float[][] gpu,
        int batch, int seqLen, int modelDim, int numHeads)
    {
        var x = host.Select(a => a.Select(f => (double)f).ToArray()).ToArray();
        var rng = RandomHelper.CreateSeededRandom(46);
        string[] names = { "dQ", "dK", "dV", "dGate" };
        const double step = 1e-4;
        for (int g = 0; g < 4; g++)
            for (int probe = 0; probe < 6; probe++)
            {
                int i = rng.Next(x[g].Length);
                double saved = x[g][i];
                x[g][i] = saved + step;
                double up = Loss(x, dOut, batch, seqLen, modelDim, numHeads);
                x[g][i] = saved - step;
                double down = Loss(x, dOut, batch, seqLen, modelDim, numHeads);
                x[g][i] = saved;
                double fd = (up - down) / (2 * step);
                Assert.True(Math.Abs(fd - gpu[g][i]) <= 1e-3 * (1 + Math.Abs(fd)),
                    $"{names[g]}[{i}]: finite difference {fd}, gpu {gpu[g][i]}");
            }
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void OpenCl_GlaBackward_MatchesCpu_OnDevice(int batch, int seqLen, int modelDim, int numHeads)
    {
        using var backend = new OpenClBackend();
        Skip.IfNot(backend.IsAvailable, "OpenCL is not available.");
        Check(backend, batch, seqLen, modelDim, numHeads);
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Vulkan_GlaBackward_MatchesCpu_OnDevice(int batch, int seqLen, int modelDim, int numHeads)
    {
        var backend = VulkanBackend.Instance;
        Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan with a GLSL compiler is not available.");
        Check(backend, batch, seqLen, modelDim, numHeads);
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Cuda_GlaBackward_MatchesCpu_OnDevice(int batch, int seqLen, int modelDim, int numHeads)
    {
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA is not available.");
        Check(backend, batch, seqLen, modelDim, numHeads);
    }

    /// <summary>Every deterministic CUDA path that applies to a shape matches the CPU (and is bit-identical across runs,
    /// which Check asserts); the path the backend picks depends on the shape alone and is the one it ran.</summary>
    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Cuda_GlaBackward_EveryApplicablePath_MatchesCpu(int batch, int seqLen, int modelDim, int numHeads)
    {
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA is not available.");
        int headDim = modelDim / numHeads;
        var chosen = CudaBackend.SelectGlaBackwardPath(seqLen, numHeads, headDim);
        Assert.Equal(chosen, CudaBackend.SelectGlaBackwardPath(seqLen, numHeads, headDim));
        Check(backend, batch, seqLen, modelDim, numHeads);
        Assert.Equal(chosen, CudaBackend.LastGlaBackwardPath);

        var paths = new System.Collections.Generic.List<CudaBackend.GlaBackwardPath> { CudaBackend.GlaBackwardPath.Slices };
        if (seqLen >= 16 && headDim <= 128) paths.Add(CudaBackend.GlaBackwardPath.ChunkParallel);
        if (headDim <= 32 && seqLen < 16) paths.Add(CudaBackend.GlaBackwardPath.Sram);
        try
        {
            foreach (var path in paths)
            {
                CudaBackend.GlaBackwardPathOverride = path;
                Check(backend, batch, seqLen, modelDim, numHeads);
                Assert.Equal(path, CudaBackend.LastGlaBackwardPath);
            }
        }
        finally { CudaBackend.GlaBackwardPathOverride = null; }
    }

    /// <summary>Times each CUDA GLA backward path (median of 9 samples of 5 calls) at the #1773 shapes.</summary>
    [SkippableFact]
    [Trait("Category", "Benchmark")]
    public void Cuda_GlaBackward_PathTimings()
    {
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA is not available.");
        var shapes = new (int B, int S, int H, int D)[] { (16, 256, 4, 65), (16, 256, 4, 128), (4, 256, 2, 256), (16, 256, 4, 256), (16, 8, 4, 256), (16, 12, 4, 128) };
        foreach (var (b, sl, h, d) in shapes)
        {
            int md = h * d, n = b * sl * md, ng = b * sl * h;
            var ins = new[] { Values(n, 1, false), Values(n, 2, false), Values(n, 3, false), Values(ng, 4, true) }.Select(backend.AllocateBuffer).ToArray();
            using var dOutB = backend.AllocateBuffer(Values(n, 5, false));
            var outs = new[] { n, n, n, ng }.Select(len => backend.AllocateBuffer(new float[len])).ToArray();
            try
            {
                var paths = new System.Collections.Generic.List<CudaBackend.GlaBackwardPath?> { null, CudaBackend.GlaBackwardPath.Slices, CudaBackend.GlaBackwardPath.Atomic };
                if (sl >= 16 && d <= 128) paths.Add(CudaBackend.GlaBackwardPath.ChunkParallel);
                foreach (var path in paths)
                {
                    CudaBackend.GlaBackwardPathOverride = path;
                    void Run() => backend.GlaScanBackward(dOutB, ins[0], ins[1], ins[2], ins[3], outs[0], outs[1], outs[2], outs[3], b, sl, md, h, d);
                    Run(); backend.Synchronize();
                    // The warm-up ran the path being timed (outside the timed samples): a forced path the backend ignored
                    // would otherwise be reported under the wrong name.
                    Assert.Equal(path ?? CudaBackend.SelectGlaBackwardPath(sl, h, d), CudaBackend.LastGlaBackwardPath);
                    var samples = new double[9];
                    for (int r = 0; r < samples.Length; r++)
                    {
                        var sw = System.Diagnostics.Stopwatch.StartNew();
                        for (int i = 0; i < 5; i++) Run();
                        backend.Synchronize();
                        samples[r] = sw.Elapsed.TotalMilliseconds / 5;
                    }
                    Array.Sort(samples);
                    Console.WriteLine($"GLA bwd B{b} S{sl} H{h} d{d} {(path?.ToString() ?? "auto(" + CudaBackend.LastGlaBackwardPath + ")")}: median {samples[4]:F3} ms [{samples[0]:F3}, {samples[8]:F3}]");
                }
            }
            finally
            {
                CudaBackend.GlaBackwardPathOverride = null;
                foreach (var x in ins.Concat(outs)) x.Dispose();
            }
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Hip_GlaBackward_MatchesCpu_OnDevice(int batch, int seqLen, int modelDim, int numHeads)
    {
        using var backend = new HipBackend();
        Skip.IfNot(backend.IsAvailable, "HIP is not available.");
        Check(backend, batch, seqLen, modelDim, numHeads);
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Metal_GlaBackward_MatchesCpu_OnDevice(int batch, int seqLen, int modelDim, int numHeads)
    {
        Skip.IfNot(OperatingSystem.IsMacOS() || OperatingSystem.IsIOS(), "Metal is only available on macOS/iOS.");
        using var backend = new MetalBackend();
        Skip.IfNot(backend.IsAvailable, "Metal is not available.");
        Check(backend, batch, seqLen, modelDim, numHeads);
    }

#if NET7_0_OR_GREATER
    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void WebGpu_GlaBackward_MatchesCpu_OnDevice(int batch, int seqLen, int modelDim, int numHeads)
    {
        var backend = DawnHostedWebGpu.BackendOrSkip();   // the real backend, executing on Dawn; shared, so not disposed
        Check(backend, batch, seqLen, modelDim, numHeads);
    }
#endif
}
#endif
