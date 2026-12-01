using System;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using AiDotNet.Tensors.Engines.DirectGpu.Metal;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// FlashAttentionV2's bias batch stride: 0 broadcasts one [heads, seqQ, seqK] bias across the batch, a positive value is
/// the element stride between per-batch biases, and a negative value is rejected. Vulkan's forward kernel broadcast a
/// stride of 0 while its log-sum-exp kernel read it as the contiguous per-batch stride, so batch 1's statistics were
/// computed past the end of a broadcast bias and disagreed with the output they were meant to normalise.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class FlashAttentionBiasStrideParityTests
{
    private const int Batch = 2, Heads = 2, SeqQ = 3, SeqK = 4, HeadDim = 4;

    private static float[] Values(int count, int salt)
    {
        var v = new float[count];
        for (int i = 0; i < count; i++) v[i] = (float)Math.Sin(0.37 * (i + 1) * salt + salt) * 0.8f;
        return v;
    }

    private static void Reference(float[] q, float[] k, float[] v, float[] bias, int biasStride, float scale,
        float[] output, float[] stats)
    {
        for (int b = 0; b < Batch; b++)
            for (int h = 0; h < Heads; h++)
                for (int i = 0; i < SeqQ; i++)
                {
                    var scores = new double[SeqK];
                    double max = double.NegativeInfinity;
                    for (int j = 0; j < SeqK; j++)
                    {
                        double s = 0;
                        for (int d = 0; d < HeadDim; d++)
                            s += q[((b * Heads + h) * SeqQ + i) * HeadDim + d] * (double)k[((b * Heads + h) * SeqK + j) * HeadDim + d];
                        s = s * scale + bias[b * biasStride + (h * SeqQ + i) * SeqK + j];
                        scores[j] = s;
                        max = Math.Max(max, s);
                    }
                    double sum = 0;
                    for (int j = 0; j < SeqK; j++) sum += Math.Exp(scores[j] - max);
                    int row = (b * Heads + h) * SeqQ + i;
                    stats[row] = (float)(max + Math.Log(sum));
                    for (int d = 0; d < HeadDim; d++)
                    {
                        double acc = 0;
                        for (int j = 0; j < SeqK; j++)
                            acc += Math.Exp(scores[j] - max) / sum * v[((b * Heads + h) * SeqK + j) * HeadDim + d];
                        output[row * HeadDim + d] = (float)acc;
                    }
                }
    }

    private static void Verify(IDirectGpuBackend backend)
    {
        int perBatch = Heads * SeqQ * SeqK;
        VerifyStride(backend, biasStride: 0, biasElements: perBatch);
        VerifyStride(backend, biasStride: perBatch, biasElements: Batch * perBatch);
        using var q = backend.AllocateBuffer(Values(Batch * Heads * SeqQ * HeadDim, 1));
        using var k = backend.AllocateBuffer(Values(Batch * Heads * SeqK * HeadDim, 2));
        using var v = backend.AllocateBuffer(Values(Batch * Heads * SeqK * HeadDim, 3));
        using var bias = backend.AllocateBuffer(Values(Batch * perBatch, 4));
        using var output = backend.AllocateBuffer(Batch * Heads * SeqQ * HeadDim);
        using var stats = backend.AllocateBuffer(Batch * Heads * SeqQ);
        Assert.Throws<ArgumentOutOfRangeException>(() => backend.FlashAttentionV2(q, k, v, output, stats,
            Batch, Heads, SeqQ, SeqK, HeadDim, 0.5f, false, bias, -perBatch));
    }

    private static void VerifyStride(IDirectGpuBackend backend, int biasStride, int biasElements)
    {
        float scale = 0.5f;
        float[] qh = Values(Batch * Heads * SeqQ * HeadDim, 1), kh = Values(Batch * Heads * SeqK * HeadDim, 2);
        float[] vh = Values(Batch * Heads * SeqK * HeadDim, 3), bh = Values(biasElements, 4);
        var expectedOutput = new float[Batch * Heads * SeqQ * HeadDim];
        var expectedStats = new float[Batch * Heads * SeqQ];
        Reference(qh, kh, vh, bh, biasStride, scale, expectedOutput, expectedStats);

        using var q = backend.AllocateBuffer(qh);
        using var k = backend.AllocateBuffer(kh);
        using var v = backend.AllocateBuffer(vh);
        using var bias = backend.AllocateBuffer(bh);
        using var output = backend.AllocateBuffer(expectedOutput.Length);
        using var stats = backend.AllocateBuffer(expectedStats.Length);
        backend.FlashAttentionV2(q, k, v, output, stats, Batch, Heads, SeqQ, SeqK, HeadDim, scale, false, bias, biasStride);
        float[] actualOutput = backend.DownloadBuffer(output), actualStats = backend.DownloadBuffer(stats);
        for (int i = 0; i < expectedOutput.Length; i++) AssertClose(expectedOutput[i], actualOutput[i], $"stride {biasStride} output[{i}]");
        for (int i = 0; i < expectedStats.Length; i++) AssertClose(expectedStats[i], actualStats[i], $"stride {biasStride} stats[{i}]");
    }

    private static void AssertClose(float expected, float actual, string what)
    {
        double error = Math.Abs(actual - (double)expected) / Math.Max(1.0, Math.Abs(expected));
        Assert.True(error <= 1e-4, $"{what}: expected {expected}, got {actual} (scaled error {error:E3}).");
    }

    [SkippableFact]
    public void Cuda_flash_attention_bias_stride()
    { using var backend = new CudaBackend(); Skip.IfNot(backend.IsAvailable, "CUDA unavailable."); Verify(backend); }

    [SkippableFact]
    public void Hip_flash_attention_bias_stride()
    { using var backend = new HipBackend(); Skip.IfNot(backend.IsAvailable, "HIP unavailable."); Verify(backend); }

    [SkippableFact]
    public void OpenCl_flash_attention_bias_stride()
    { using var backend = new OpenClBackend(); Skip.IfNot(backend.IsAvailable, "OpenCL unavailable."); Verify(backend); }

    [SkippableFact]
    public void Metal_flash_attention_bias_stride()
    {
#if NET5_0_OR_GREATER
        Skip.IfNot(OperatingSystem.IsMacOS() || OperatingSystem.IsIOS(), "Metal unavailable on this OS.");
#else
        Skip.IfNot(System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.OSX), "Metal unavailable on this OS.");
#endif
        using var backend = new MetalBackend(); Skip.IfNot(backend.IsAvailable, "Metal unavailable."); Verify(backend);
    }

    [SkippableFact]
    public void Vulkan_flash_attention_bias_stride()
    { var backend = VulkanBackend.Instance; Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan unavailable."); Verify(backend); }

#if NET7_0_OR_GREATER
    [SkippableFact]
    public void WebGpu_flash_attention_bias_stride()
    {
        var backend = DawnHostedWebGpu.BackendOrNull();
        Skip.If(backend is null || !backend.IsAvailable, "Dawn is not set up (AIDOTNET_WEBGPU_NODE_DIR).");
        if (backend is not null) Verify(backend);
    }
#endif
}
