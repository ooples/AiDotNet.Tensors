// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// Empty tensors on the device engine: an empty weight is bound to the shared one-element zero buffer, so every path
/// that reads it (a readback, a view of it) must treat it as empty instead of allocating a zero-element buffer, which
/// CUDA, Vulkan and Metal reject. And a LayerNorm whose gamma or beta is shorter than the normalized size is rejected
/// up front instead of reading past the end of its buffer.
/// </summary>
[Collection("DirectGpuSerial")]
public class EmptyResidentTensorTests
{
    private static DirectGpuTensorEngine? Gpu()
    {
        try
        {
            var gpu = new DirectGpuTensorEngine();
            if (gpu.IsGpuAvailable) return gpu;
            gpu.Dispose();
        }
        catch (Exception ex) when (ex is PlatformNotSupportedException or DllNotFoundException) { }
        return null;
    }

    [SkippableFact]
    public void An_empty_cached_weight_reads_back_as_an_empty_array()
    {
        var gpu = Gpu();
        Skip.If(gpu is null, "GPU backend did not resolve.");
        using (gpu)
        {
            var resident = gpu.GetOrCacheWeightsGpu(new Tensor<float>(new[] { 0, 3 }));
            var data = gpu.DownloadResidentBuffer(resident);
            Assert.NotNull(data);
            Assert.Empty(data!);
        }
    }

    [SkippableFact]
    public void A_tensor_with_no_resident_buffer_still_reads_back_as_null()
    {
        var gpu = Gpu();
        Skip.If(gpu is null, "GPU backend did not resolve.");
        using (gpu)
            Assert.Null(gpu.DownloadResidentBuffer(new Tensor<float>(new[] { 0, 3 })));
    }

    [SkippableFact]
    public void Empty_views_of_an_empty_resident_tensor_reshape_and_compute()
    {
        var gpu = Gpu();
        Skip.If(gpu is null, "GPU backend did not resolve.");
        using (gpu)
        {
            var resident = gpu.GetOrCacheWeightsGpu(new Tensor<float>(new[] { 2, 0, 3 }));
            var permuted = gpu.TensorPermute(resident, new[] { 2, 0, 1 });
            Assert.Equal(new[] { 3, 2, 0 }, permuted.Shape.ToArray());
            var flat = gpu.Reshape(permuted, new[] { 0 });
            Assert.Equal(0, flat.Length);
            Assert.Empty(flat.ToArray());

            var transposed = gpu.TensorTranspose(gpu.GetOrCacheWeightsGpu(new Tensor<float>(new[] { 0, 4 })));
            Assert.Equal(new[] { 4, 0 }, transposed.Shape.ToArray());
            Assert.Empty(gpu.Reshape(transposed, new[] { 2, 2, 0 }).ToArray());

            var sliced = gpu.TensorSlice(gpu.GetOrCacheWeightsGpu(new Tensor<float>(new[] { 3, 0 })), new[] { 1, 0 }, new[] { 2, 0 });
            Assert.Empty(gpu.TensorAdd(sliced, sliced).ToArray());
            // Subtract, Multiply and Divide catch only NotSupportedException around their upload path (Add catches
            // everything), so an empty operand there must not reach a zero-element allocation.
            Assert.Empty(gpu.TensorSubtract(sliced, sliced).ToArray());
            Assert.Empty(gpu.TensorMultiply(sliced, sliced).ToArray());
            Assert.Empty(gpu.TensorDivide(sliced, sliced).ToArray());
            var empty = new Tensor<float>(new[] { 2, 0 });
            Assert.Empty(gpu.TensorSubtract(empty, empty).ToArray());
            Assert.Empty(gpu.TensorDivide(empty, empty).ToArray());
        }
    }

    [SkippableTheory]
    // The normalized size comes from gamma; an empty gamma falls back to the input's last axis (4 here).
    [InlineData(0, 4, "gamma")]
    [InlineData(4, 3, "beta")]
    [InlineData(4, 0, "beta")]
    [InlineData(2, 4, "beta")]
    [InlineData(3, 3, "input")]
    public void LayerNorm_rejects_a_gamma_or_beta_of_the_wrong_length(int gammaLength, int betaLength, string param)
    {
        var gpu = Gpu();
        Skip.If(gpu is null, "GPU backend did not resolve.");
        using (gpu)
        {
            var input = new Tensor<float>(new float[8], new[] { 2, 4 });
            var gamma = new Tensor<float>(new float[gammaLength], new[] { gammaLength });
            var beta = new Tensor<float>(new float[betaLength], new[] { betaLength });
            var ex = Assert.Throws<ArgumentException>(() => gpu.LayerNormGpu(input, gamma, beta, 1e-5));
            Assert.Equal(param, ex.ParamName);
        }
    }

    [SkippableFact]
    public void LayerNorm_with_matching_gamma_and_beta_normalizes()
    {
        var gpu = Gpu();
        Skip.If(gpu is null, "GPU backend did not resolve.");
        using (gpu)
        {
            var input = new Tensor<float>(new float[] { 1, 2, 3, 4, -1, 0, 1, 2 }, new[] { 2, 4 });
            var gamma = new Tensor<float>(new float[] { 1, 1, 1, 1 }, new[] { 4 });
            var beta = new Tensor<float>(new float[4], new[] { 4 });
            var y = gpu.LayerNormGpu(input, gamma, beta, 1e-5).Output.ToArray();
            for (int r = 0; r < 2; r++)
            {
                double mean = 0, sq = 0;
                for (int i = 0; i < 4; i++) mean += y[r * 4 + i];
                for (int i = 0; i < 4; i++) sq += y[r * 4 + i] * y[r * 4 + i];
                Assert.True(Math.Abs(mean / 4) < 1e-4, $"row {r} mean {mean / 4}");
                Assert.True(Math.Abs(sq / 4 - 1) < 1e-3, $"row {r} variance {sq / 4}");
            }
        }
    }
}
