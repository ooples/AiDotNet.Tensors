// Copyright (c) CrowdTrainer LLC. All rights reserved.
// CPU-safe kernel-source, entry-point, and backend-contract parity tests covering all 6 DirectGpu backends
// (CUDA, HIP, OpenCL, Metal, Vulkan, WebGPU) for serving decode, W4A32/W8A32 quantized GEMV,
// and chunked sparse distillation accumulation.
using System;
using System.Linq;
using System.Reflection;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;
using AiDotNet.Tensors.Engines.DirectGpu.Metal;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
#if NET7_0_OR_GREATER
using AiDotNet.Tensors.Engines.DirectGpu.WebGpu;
#endif
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

public sealed class AllBackendsServingAndQuantizedGemvTests
{
    private static readonly string[] ExpectedServingMethods =
    {
        "TryServingDecodeGemv",
        "TryFlashDecodeGqa",
        "TryKvCacheScatterPair",
        "TryFusedResidualRmsNorm",
        "TryServingDecodeSwiGlu",
        "TryFusedSwiGluSplitDecode"
    };

    private static readonly string[] ExpectedQuantizedMethods =
    {
        "TryQuantizedGemvW8A32PerRow",
        "TryQuantizedGemvW8A32Group",
        "TryQuantizedGemvW4A32Group",
        "TryDequantGemvInt8NN",
        "TryDequantGemvInt4NN"
    };

    private static void AssertBalancedDelimiters(string source, string label)
    {
        int braces = 0;
        int parens = 0;
        foreach (char c in source)
        {
            if (c == '{') braces++;
            else if (c == '}') braces--;
            else if (c == '(') parens++;
            else if (c == ')') parens--;
            Assert.True(braces >= 0, $"{label}: unmatched '}}'");
            Assert.True(parens >= 0, $"{label}: unmatched ')'");
        }
        Assert.Equal(0, braces);
        Assert.Equal(0, parens);
    }

    [Fact]
    public void Cuda_ServingAndQuantizedKernelSources_AreCompleteAndBalanced()
    {
        string serveSrc = CudaServingDecodeKernels.GetSource();
        foreach (string name in CudaServingDecodeKernels.GetKernelNames())
            Assert.Contains($"void {name}(", serveSrc, StringComparison.Ordinal);
        AssertBalancedDelimiters(serveSrc, "CUDA ServingDecode");

        string quantSrc = CudaQuantizedGemvKernels.GetSource();
        foreach (string name in CudaQuantizedGemvKernels.GetKernelNames())
            Assert.Contains($"void {name}(", quantSrc, StringComparison.Ordinal);
        AssertBalancedDelimiters(quantSrc, "CUDA QuantizedGemv");
    }

    [Fact]
    public void Hip_ServingAndQuantizedKernelSources_AreWaveAgnosticCompleteAndBalanced()
    {
        string serveSrc = HipServingDecodeKernels.GetSource();
        Assert.Contains("#include <hip/hip_runtime.h>", serveSrc, StringComparison.Ordinal);
        Assert.Contains("__shfl_down(", serveSrc, StringComparison.Ordinal);
        Assert.Contains("__shfl_xor(", serveSrc, StringComparison.Ordinal);
        foreach (string name in HipServingDecodeKernels.GetKernelNames())
            Assert.Contains($"void {name}(", serveSrc, StringComparison.Ordinal);
        AssertBalancedDelimiters(serveSrc, "HIP ServingDecode");

        string quantSrc = HipQuantizedGemvKernels.GetSource();
        Assert.Contains("#include <hip/hip_runtime.h>", quantSrc, StringComparison.Ordinal);
        foreach (string name in HipQuantizedGemvKernels.GetKernelNames())
            Assert.Contains($"void {name}(", quantSrc, StringComparison.Ordinal);
        AssertBalancedDelimiters(quantSrc, "HIP QuantizedGemv");
    }

    [Fact]
    public void OpenCl_ServingAndQuantizedKernelSources_ArePortableCompleteAndBalanced()
    {
        string serveSrc = OpenClServingDecodeKernels.GetSource();
        Assert.Contains("__local", serveSrc, StringComparison.Ordinal);
        Assert.Contains("barrier(CLK_LOCAL_MEM_FENCE)", serveSrc, StringComparison.Ordinal);
        foreach (string name in OpenClServingDecodeKernels.GetKernelNames())
            Assert.Contains($"__kernel void {name}(", serveSrc, StringComparison.Ordinal);
        AssertBalancedDelimiters(serveSrc, "OpenCL ServingDecode");

        string quantSrc = OpenClQuantizedGemvKernels.GetSource();
        foreach (string name in OpenClQuantizedGemvKernels.GetKernelNames())
            Assert.Contains($"__kernel void {name}(", quantSrc, StringComparison.Ordinal);
        AssertBalancedDelimiters(quantSrc, "OpenCL QuantizedGemv");
    }

    [Fact]
    public void Metal_ServingAndQuantizedKernelSources_AreCompleteAndBalanced()
    {
        string serveSrc = MetalServingDecodeKernels.GetSource();
        Assert.Contains("#include <metal_stdlib>", serveSrc, StringComparison.Ordinal);
        Assert.Contains("threadgroup_barrier(mem_flags::mem_threadgroup)", serveSrc, StringComparison.Ordinal);
        foreach (string name in MetalServingDecodeKernels.GetKernelNames())
            Assert.Contains($"kernel void {name}(", serveSrc, StringComparison.Ordinal);
        AssertBalancedDelimiters(serveSrc, "Metal ServingDecode");

        string quantSrc = MetalQuantizedGemvKernels.GetSource();
        Assert.Contains("#include <metal_stdlib>", quantSrc, StringComparison.Ordinal);
        foreach (string name in MetalQuantizedGemvKernels.GetKernelNames())
            Assert.Contains($"kernel void {name}(", quantSrc, StringComparison.Ordinal);
        AssertBalancedDelimiters(quantSrc, "Metal QuantizedGemv");
    }

    [Fact]
    public void Vulkan_ServingAndQuantizedGlslShaders_AreValid450AndBalanced()
    {
        string[] serveShaders =
        {
            VulkanServingDecodeKernels.GemvM1Nt,
            VulkanServingDecodeKernels.GemvM1Nn,
            VulkanServingDecodeKernels.FlashDecodeGqa,
            VulkanServingDecodeKernels.KvCacheScatterPair,
            VulkanServingDecodeKernels.FusedResidualRmsNorm,
            VulkanServingDecodeKernels.SwiGluDecodeVec4,
            VulkanServingDecodeKernels.SwiGluSplitDecode
        };
        Assert.Equal(7, VulkanServingDecodeKernels.GetKernelNames().Length);
        foreach (string shader in serveShaders)
        {
            Assert.Contains("#version 450", shader, StringComparison.Ordinal);
            Assert.Contains("void main()", shader, StringComparison.Ordinal);
            AssertBalancedDelimiters(shader, "Vulkan ServingDecode");
        }

        string[] quantShaders =
        {
            VulkanQuantizedGemvKernels.GemvW8A32PerRow,
            VulkanQuantizedGemvKernels.GemvW8A32Group,
            VulkanQuantizedGemvKernels.GemvW4A32Group,
            VulkanQuantizedGemvKernels.GemvW8A32Nn,
            VulkanQuantizedGemvKernels.GemvW4A32Nn
        };
        Assert.Equal(5, VulkanQuantizedGemvKernels.GetKernelNames().Length);
        foreach (string shader in quantShaders)
        {
            Assert.Contains("#version 450", shader, StringComparison.Ordinal);
            Assert.Contains("void main()", shader, StringComparison.Ordinal);
            AssertBalancedDelimiters(shader, "Vulkan QuantizedGemv");
        }
        Assert.Contains("unpackHalf2x16", VulkanQuantizedGemvKernels.GemvW4A32Group, StringComparison.Ordinal);
    }

#if NET7_0_OR_GREATER
    [Fact]
    public void WebGpu_ServingAndQuantizedWgslShaders_AreValidAndBalanced()
    {
        (string Source, string Entry)[] serveShaders =
        {
            (WebGpuServingDecodeKernels.GemvM1NtSource, "webgpu_gemv_m1_nt"),
            (WebGpuServingDecodeKernels.GemvM1NnSource, "webgpu_gemv_m1_nn"),
            (WebGpuServingDecodeKernels.FlashDecodeGqaSource, "webgpu_flash_decode_gqa"),
            (WebGpuServingDecodeKernels.KvCacheScatterPairSource, "webgpu_kv_cache_scatter_pair"),
            (WebGpuServingDecodeKernels.FusedResidualRmsNormSource, "webgpu_fused_residual_rmsnorm"),
            (WebGpuServingDecodeKernels.SwiGluDecodeVec4Source, "webgpu_swiglu_decode_vec4"),
            (WebGpuServingDecodeKernels.SwiGluSplitDecodeSource, "webgpu_swiglu_split_decode")
        };
        Assert.Equal(7, WebGpuServingDecodeKernels.GetKernelNames().Length);
        foreach (var (source, entry) in serveShaders)
        {
            Assert.Contains("@compute @workgroup_size(", source, StringComparison.Ordinal);
            Assert.Contains($"fn {entry}(", source, StringComparison.Ordinal);
            AssertBalancedDelimiters(source, $"WebGPU {entry}");
        }

        (string Source, string Entry)[] quantShaders =
        {
            (WebGpuQuantizedGemvKernels.GemvW8A32PerRowSource, "webgpu_gemv_w8a32_per_row"),
            (WebGpuQuantizedGemvKernels.GemvW8A32GroupSource, "webgpu_gemv_w8a32_group"),
            (WebGpuQuantizedGemvKernels.GemvW4A32GroupSource, "webgpu_gemv_w4a32_group"),
            (WebGpuQuantizedGemvKernels.GemvW8A32NnSource, "webgpu_gemv_w8a32_nn"),
            (WebGpuQuantizedGemvKernels.GemvW4A32NnSource, "webgpu_gemv_w4a32_nn")
        };
        Assert.Equal(5, WebGpuQuantizedGemvKernels.GetKernelNames().Length);
        foreach (var (source, entry) in quantShaders)
        {
            Assert.Contains("@compute @workgroup_size(", source, StringComparison.Ordinal);
            Assert.Contains($"fn {entry}(", source, StringComparison.Ordinal);
            AssertBalancedDelimiters(source, $"WebGPU {entry}");
        }
        Assert.Contains("unpack2x16float", WebGpuQuantizedGemvKernels.GemvW4A32GroupSource, StringComparison.Ordinal);
    }
#endif

    [Fact]
    public void AllSixBackends_ExposeServingQuantizedAndTransposedAContracts()
    {
        Type[] backends =
        {
            typeof(CudaBackend),
            typeof(HipBackend),
            typeof(OpenClBackend),
            typeof(MetalBackend),
            typeof(VulkanBackend),
#if NET7_0_OR_GREATER
            typeof(WebGpuBackend),
#endif
        };

        const BindingFlags flags = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;

        foreach (Type backend in backends)
        {
            // Required for GpuFusedSparseDistillationChunkAccumulator<T> across all 6 backends
            Assert.True(typeof(ITransposedAGemm).IsAssignableFrom(backend),
                $"{backend.Name} must implement ITransposedAGemm for chunked sparse distillation.");

            foreach (string method in ExpectedServingMethods)
            {
                Assert.True(backend.GetMethods(flags).Any(m => m.Name == method),
                    $"{backend.Name} is missing serving decode method {method}.");
            }

            foreach (string method in ExpectedQuantizedMethods)
            {
                Assert.True(backend.GetMethods(flags).Any(m => m.Name == method),
                    $"{backend.Name} is missing quantized GEMV method {method}.");
            }
        }
    }
}
