// Copyright (c) CrowdTrainer LLC. All rights reserved.
// CPU-only unit tests verifying all 6 DirectGpu backends (CUDA, HIP, OpenCL, Vulkan, Metal, WebGPU)
// expose real quant/dequant & causal depthwise conv1d + SiLU kernel sources with exact OCP FP8 E4M3FN
// subnormals, balanced syntax, and matching public IDirectGpuBackend signatures.

using System;
using System.Reflection;
using System.Runtime.InteropServices;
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

    internal static float DecodeFp8E4M3(byte raw)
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

/// <summary>
/// On-device parity for the quant/dequant and fused causal-conv+SiLU kernels: each backend compiles its own kernel
/// source and must reproduce the CPU reference bit-for-bit (dequant) or to float tolerance (conv+SiLU). Every lane
/// that owns a device runs its backend's method (POCL: OpenCl, lavapipe: Vulkan, Dawn: WebGpu, macOS: Metal, CUDA).
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class QuantDequantBackendParityTests
{
    private static byte[] RandomBytes(int n, int seed)
    {
        var b = new byte[n];
        new Random(seed).NextBytes(b);
        return b;
    }

    private static float[] RandomFloats(int n, int seed, float scale = 1f)
    {
        var rng = new Random(seed);
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * scale;
        return a;
    }

    // A lane that provides a device (AIDOTNET_REQUIRE_GPU_TESTS=1 on POCL, AIDOTNET_EXPECT_GPU_BACKEND naming the
    // backend) must fail with the initialization diagnostic instead of reporting the parity checks as skipped; without
    // either flag a machine without the device skips.
    internal static bool IsDeviceRequired(string backend, Func<string, string?> environment)
        => environment("AIDOTNET_REQUIRE_GPU_TESTS") == "1"
            || string.Equals(environment("AIDOTNET_EXPECT_GPU_BACKEND"), backend, StringComparison.OrdinalIgnoreCase);

    private static bool IsDeviceRequired(string backend) => IsDeviceRequired(backend, Environment.GetEnvironmentVariable);

    private static void RequireOrSkip(bool available, string backend, string? diagnostic)
    {
        bool required = IsDeviceRequired(backend);
        string message = $"{backend} is not available." + (string.IsNullOrEmpty(diagnostic) ? "" : " " + diagnostic);
        if (required) Assert.True(available, "A device was required for this lane, but " + message);
        Skip.IfNot(available, message);
    }

    private static void AssertBitsEqual(float[] expected, float[] actual, int count, string what)
    {
        for (int i = 0; i < count; i++)
        {
            bool bothNaN = float.IsNaN(expected[i]) && float.IsNaN(actual[i]);
            if (!bothNaN && TestHelpers.MathCompat.SingleToInt32Bits(expected[i]) != TestHelpers.MathCompat.SingleToInt32Bits(actual[i]))
                Assert.True(false, $"{what}[{i}]: expected {expected[i]:R}, got {actual[i]:R}");
        }
    }

    private static void Check(IDirectGpuBackend backend)
    {
        // INT4: odd element count (last byte half used), groups that straddle bytes.
        const int n4 = 77, group = 6;
        byte[] packed = RandomBytes((n4 + 1) / 2, 41);
        float[] scales4 = RandomFloats((n4 + group - 1) / group, 42, 0.25f);
        var expected4 = new float[n4];
        for (int i = 0; i < n4; i++)
        {
            byte b = packed[i >> 1];
            int nib = (i & 1) != 0 ? (b >> 4) & 0xF : b & 0xF;
            int q = (nib & 0x7) - (nib & 0x8);
            expected4[i] = q * scales4[i / group];
        }
        using (var w = backend.AllocateByteBuffer(packed.Length))
        using (var s = backend.AllocateBuffer(scales4))
        using (var o = backend.AllocateBuffer(n4))
        {
            backend.UploadByteBuffer(w, packed);
            backend.DequantInt4ToFp32(w, s, o, n4, group);
            AssertBitsEqual(expected4, backend.DownloadBuffer(o), n4, "int4");
        }

        // FP8 E4M3: every byte value (subnormals, ±0, max, NaN) across partial 2D scale blocks.
        const int rows = 16, cols = 19, blockRows = 5, blockCols = 7;
        var fp8 = new byte[rows * cols];
        for (int i = 0; i < fp8.Length; i++) fp8[i] = (byte)(i * 7 + 3);
        int scaleCols = (cols + blockCols - 1) / blockCols;
        float[] scales8 = RandomFloats(((rows + blockRows - 1) / blockRows) * scaleCols, 43, 2f);
        var expected8 = new float[rows * cols];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                expected8[r * cols + c] = CudaQuantDequantKernelsTests.DecodeFp8E4M3(fp8[r * cols + c])
                    * scales8[(r / blockRows) * scaleCols + c / blockCols];
        using (var w = backend.AllocateByteBuffer(fp8.Length))
        using (var s = backend.AllocateBuffer(scales8))
        using (var o = backend.AllocateBuffer(rows * cols))
        {
            backend.UploadByteBuffer(w, fp8);
            backend.DequantFp8E4M3Scaled2DToFp32(w, s, o, rows, cols, blockRows, blockCols);
            AssertBitsEqual(expected8, backend.DownloadBuffer(o), rows * cols, "fp8");
        }

        // Causal depthwise conv1d + SiLU, weight [channels, kernelSize] with tap 0 oldest; kernelSize > seqLen
        // in the second batch row exercises the left zero padding.
        const int batch = 2, seqLen = 5, channels = 37, k = 4;
        float[] x = RandomFloats(batch * seqLen * channels, 44, 3f);
        float[] wt = RandomFloats(channels * k, 45);
        var expectedC = new float[x.Length];
        for (int bIdx = 0; bIdx < batch; bIdx++)
            for (int t = 0; t < seqLen; t++)
                for (int c = 0; c < channels; c++)
                {
                    double acc = 0;
                    for (int tap = 0; tap < k; tap++)
                    {
                        int src = t - (k - 1 - tap);
                        if (src >= 0) acc += (double)x[(bIdx * seqLen + src) * channels + c] * wt[c * k + tap];
                    }
                    expectedC[(bIdx * seqLen + t) * channels + c] = (float)(acc / (1 + Math.Exp(-acc)));
                }
        using (var xb = backend.AllocateBuffer(x))
        using (var wb = backend.AllocateBuffer(wt))
        using (var ob = backend.AllocateBuffer(x.Length))
        {
            backend.CausalDepthwiseConv1dSilu(xb, wb, ob, batch, seqLen, channels, k);
            float[] got = backend.DownloadBuffer(ob);
            for (int i = 0; i < x.Length; i++)
                Assert.True(Math.Abs(got[i] - expectedC[i]) <= 1e-4f + 1e-4f * Math.Abs(expectedC[i]),
                    $"conv+silu[{i}]: expected {expectedC[i]:R}, got {got[i]:R}");
        }
    }

    [Fact]
    public void DeviceRequirement_FollowsTheLaneFlags()
    {
        Func<string, string?> none = _ => null;
        Assert.False(IsDeviceRequired("OpenCL", none));
        Assert.True(IsDeviceRequired("OpenCL", k => k == "AIDOTNET_REQUIRE_GPU_TESTS" ? "1" : null));
        Assert.True(IsDeviceRequired("Metal", k => k == "AIDOTNET_REQUIRE_GPU_TESTS" ? "1" : null));
        Assert.False(IsDeviceRequired("OpenCL", k => k == "AIDOTNET_REQUIRE_GPU_TESTS" ? "0" : null));
        Assert.True(IsDeviceRequired("CUDA", k => k == "AIDOTNET_EXPECT_GPU_BACKEND" ? "cuda" : null));
        Assert.False(IsDeviceRequired("OpenCL", k => k == "AIDOTNET_EXPECT_GPU_BACKEND" ? "CUDA" : null));
    }

    [SkippableFact]
    public void OpenCl_QuantDequantKernels_MatchCpu_OnDevice()
    {
        using var backend = new OpenClBackend();
        RequireOrSkip(backend.IsAvailable, "OpenCL", backend.InitializationError);
        Check(backend);
    }

    [SkippableFact]
    public void Vulkan_QuantDequantKernels_MatchCpu_OnDevice()
    {
        var backend = VulkanBackend.Instance;
        RequireOrSkip(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan", "A Vulkan device and GLSL compiler are needed.");
        Check(backend);
    }

    [SkippableFact]
    public void Cuda_QuantDequantKernels_MatchCpu_OnDevice()
    {
        using var backend = new CudaBackend();
        RequireOrSkip(backend.IsAvailable, "CUDA", null);
        Check(backend);
    }

    [SkippableFact]
    public void Hip_QuantDequantKernels_MatchCpu_OnDevice()
    {
        using var backend = new HipBackend();
        RequireOrSkip(backend.IsAvailable, "HIP", null);
        Check(backend);
    }

    [SkippableFact]
    public void Metal_QuantDequantKernels_MatchCpu_OnDevice()
    {
        Skip.IfNot(RuntimeInformation.IsOSPlatform(OSPlatform.OSX), "Metal is only available on macOS.");
        using var backend = new MetalBackend();
        RequireOrSkip(backend.IsAvailable, "Metal", null);
        Check(backend);
    }

#if NET7_0_OR_GREATER
    [SkippableFact]
    public void WebGpu_QuantDequantKernels_MatchCpu_OnDevice()
    {
        WebGpuBackend backend;
        try
        {
            backend = DawnHostedWebGpu.BackendOrSkip();   // shared Dawn-hosted backend; not disposed
        }
        catch (SkipException skip) when (IsDeviceRequired("WebGPU"))
        {
            Assert.True(false, "A device was required for this lane, but WebGPU (Dawn) is not available. " + skip.Message);
            throw;
        }
        Check(backend);
    }
#endif
}
