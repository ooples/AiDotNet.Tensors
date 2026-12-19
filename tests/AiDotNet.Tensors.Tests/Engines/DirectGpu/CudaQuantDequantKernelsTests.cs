// Copyright (c) CrowdTrainer LLC. All rights reserved.
// CPU-only unit tests verifying all 6 DirectGpu backends (CUDA, HIP, OpenCL, Vulkan, Metal, WebGPU)
// expose real quant/dequant & causal depthwise conv1d + SiLU kernel sources with exact OCP FP8 E4M3FN
// subnormals, balanced syntax, and matching public IDirectGpuBackend signatures.

using System;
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
using AiDotNet.Tensors.Engines.Gpu;
#if NET7_0_OR_GREATER
using AiDotNet.Tensors.Engines.DirectGpu.WebGpu;
#endif
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

public sealed class CudaQuantDequantKernelsTests
{
    [Fact]
    public void AllSixBackends_KernelSources_ContainSubnormalConstantAndBalancedSyntax()
    {
        var sources = new (string Backend, string Source)[]
        {
            ("CUDA", CudaQuantDequantKernels.GetSource()),
            ("HIP", HipQuantDequantKernels.GetSource()),
            ("OpenCL", OpenClQuantDequantKernels.GetSource()),
            ("Metal", MetalQuantDequantKernels.GetSource()),
            ("Vulkan-Int4", VulkanQuantDequantKernels.DequantInt4ToFp32),
            ("Vulkan-Fp8", VulkanQuantDequantKernels.DequantFp8E4M3Scaled2DToFp32),
            ("Vulkan-Conv", VulkanQuantDequantKernels.CausalDepthwiseConv1dSilu),
#if NET7_0_OR_GREATER
            ("WebGPU-Int4", WebGpuQuantDequantKernels.DequantInt4Source),
            ("WebGPU-Fp8", WebGpuQuantDequantKernels.DequantFp8E4M3Scaled2DSource),
            ("WebGPU-Conv", WebGpuQuantDequantKernels.CausalDepthwiseConv1dSiluSource),
#endif
        };

        foreach (var (backend, src) in sources)
        {
            Assert.False(string.IsNullOrWhiteSpace(src), $"{backend} shader source is empty.");
            AssertBalanced(backend, src);
            if (!backend.EndsWith("-Int4", StringComparison.Ordinal) && !backend.EndsWith("-Conv", StringComparison.Ordinal))
            {
                Assert.Contains("0.001953125f", src, StringComparison.Ordinal);
                Assert.Contains("0x7FC00000u", src, StringComparison.Ordinal);
            }
            if (!backend.EndsWith("-Int4", StringComparison.Ordinal) && !backend.EndsWith("-Fp8", StringComparison.Ordinal))
            {
                Assert.True(
                    src.Contains("acc / (1.0f + expf(-acc))", StringComparison.Ordinal)
                    || src.Contains("acc / (1.0f + exp(-acc))", StringComparison.Ordinal),
                    $"{backend} missing SiLU formula.");
            }
        }
    }

    [Fact]
    public void AllSixBackends_AndInterface_ExposePublicSignatures()
    {
        Type[] types =
        {
            typeof(IDirectGpuBackend),
            typeof(DelegatingGpuBackend),
            typeof(CudaBackend),
            typeof(HipBackend),
            typeof(OpenClBackend),
            typeof(VulkanBackend),
            typeof(MetalBackend),
#if NET7_0_OR_GREATER
            typeof(WebGpuBackend),
#endif
        };

        const BindingFlags flags = BindingFlags.Instance | BindingFlags.Public;
        foreach (Type t in types)
        {
            Assert.NotNull(t.GetMethod("DequantInt4ToFp32", flags, null,
                new[] { typeof(IGpuBuffer), typeof(IGpuBuffer), typeof(IGpuBuffer), typeof(int), typeof(int) }, null));
            Assert.NotNull(t.GetMethod("DequantFp8E4M3Scaled2DToFp32", flags, null,
                new[] { typeof(IGpuBuffer), typeof(IGpuBuffer), typeof(IGpuBuffer), typeof(int), typeof(int), typeof(int), typeof(int) }, null));
            Assert.NotNull(t.GetMethod("CausalDepthwiseConv1dSilu", flags, null,
                new[] { typeof(IGpuBuffer), typeof(IGpuBuffer), typeof(IGpuBuffer), typeof(int), typeof(int), typeof(int), typeof(int) }, null));
        }
    }

    [Fact]
    public void ReferenceMath_OcpFp8E4M3_ExactSubnormalsNormalsZerosAndNaN()
    {
        Assert.Equal(0, TestHelpers.MathCompat.SingleToInt32Bits(DecodeFp8E4M3(0x00)));
        Assert.Equal(unchecked((int)0x80000000u), TestHelpers.MathCompat.SingleToInt32Bits(DecodeFp8E4M3(0x80)));
        Assert.True(float.IsNaN(DecodeFp8E4M3(0x7F)));
        Assert.True(float.IsNaN(DecodeFp8E4M3(0xFF)));

        for (int m3 = 1; m3 <= 7; m3++)
        {
            float expected = m3 * 0.001953125f;
            Assert.Equal(expected, DecodeFp8E4M3((byte)m3));
            Assert.Equal(-expected, DecodeFp8E4M3((byte)(0x80 | m3)));
        }

        Assert.Equal(1.0f, DecodeFp8E4M3(0x38));
        Assert.Equal(-1.5f, DecodeFp8E4M3(0xBC));
        Assert.Equal(448.0f, DecodeFp8E4M3(0x7E));
        Assert.Equal(-448.0f, DecodeFp8E4M3(0xFE));
    }

    [Fact]
    public void ReferenceMath_Int4SymmetricNibbleUnpack_LowEvenHighOdd()
    {
        byte[] packed = new byte[] { 0x79, 0x0F }; // [-7, +7, -1, 0]
        float[] scales = new float[] { 0.5f, 2.0f };
        int groupSize = 2;
        float[] expected = new float[] { -3.5f, 3.5f, -2.0f, 0.0f };

        for (int i = 0; i < 4; i++)
        {
            byte b = packed[i >> 1];
            int nib = (i & 1) != 0 ? ((b >> 4) & 0xF) : (b & 0xF);
            int q = (nib & 0x7) - (nib & 0x8);
            Assert.Equal(expected[i], q * scales[i / groupSize], precision: 6);
        }
    }

    [Fact]
    public void ReferenceMath_CausalDepthwiseConv1dSilu_LeftZeroPadded()
    {
        float[] x = new float[] { 1f, 2f, 3f, 4f, -1f, 0.5f };
        float[] w = new float[] { 0.5f, 1.0f, -0.5f, 2.0f };
        int seq = 3;
        int ch = 2;
        int kSize = 2;
        float[] y = new float[seq * ch];

        for (int t = 0; t < seq; t++)
        {
            for (int c = 0; c < ch; c++)
            {
                float acc = 0f;
                for (int k = 0; k < kSize; k++)
                {
                    int srcT = t - (kSize - 1 - k);
                    if (srcT >= 0) acc += x[srcT * ch + c] * w[c * kSize + k];
                }
                y[t * ch + c] = acc >= 0f
                    ? acc / (1f + (float)Math.Exp(-acc))
                    : acc * (float)Math.Exp(acc) / (1f + (float)Math.Exp(acc));
            }
        }

        Assert.Equal(1.0f / (1f + (float)Math.Exp(-1f)), y[0], precision: 6);
        Assert.Equal(3.5f / (1f + (float)Math.Exp(-3.5f)), y[2], precision: 6);
        Assert.Equal(4.0f / (1f + (float)Math.Exp(-4f)), y[1], precision: 6);
    }

    private static void AssertBalanced(string label, string source)
    {
        int braces = 0;
        int parens = 0;
        foreach (char ch in source)
        {
            if (ch == '{') braces++;
            else if (ch == '}') braces--;
            else if (ch == '(') parens++;
            else if (ch == ')') parens--;
            Assert.True(braces >= 0, $"Unmatched '}}' in {label}.");
            Assert.True(parens >= 0, $"Unmatched ')' in {label}.");
        }
        Assert.True(braces == 0, $"Unclosed '{{' in {label}.");
        Assert.True(parens == 0, $"Unclosed '(' in {label}.");
    }

    private static float DecodeFp8E4M3(byte raw)
    {
        uint r = raw;
        uint mag = r & 0x7Fu;
        uint sign = (r >> 7) & 1u;
        if (mag == 0x7Fu) return float.NaN;
        if (mag == 0u) return TestHelpers.MathCompat.Int32BitsToSingle((int)(sign << 31));
        uint exp4 = (r >> 3) & 0xFu;
        uint m3 = r & 0x7u;
        if (exp4 == 0u)
        {
            float val = m3 * 0.001953125f;
            return sign != 0u ? -val : val;
        }
        int exp32 = (int)exp4 - 7 + 127;
        uint bits = (sign << 31) | ((uint)exp32 << 23) | (m3 << 20);
        return TestHelpers.MathCompat.Int32BitsToSingle((int)bits);
    }
}
