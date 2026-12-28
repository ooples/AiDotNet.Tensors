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
#if NET7_0_OR_GREATER
using AiDotNet.Tensors.Engines.DirectGpu.WebGpu;
#endif
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

public class DequantGemvMoeKernelsTests
{
    private static readonly string[] ExpectedKernelNames =
    {
        "block_rht128_fp32",
        "gemv_lm4_rht128",
        "gemv_lm4_rht128_v4",
        "gemv_lm3_rht128",
        "gemv_lm2_rht128",
        "rmsnorm_fp32",
        "swiglu_fp32",
        "moe_weighted_accum_fp32"
    };

    [Fact]
    public void AllSixGpuBackends_ImplementAllFiveDequantGemvMoeMethods()
    {
        var backendTypes = new[]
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

        var flags = BindingFlags.Public | BindingFlags.Instance;
        foreach (var t in backendTypes)
        {
            Assert.NotNull(t.GetMethod(nameof(IDirectGpuBackend.BlockRht128Fp32), flags));
            Assert.NotNull(t.GetMethod(nameof(IDirectGpuBackend.DequantGemvLloydMaxRht128), flags));
            Assert.NotNull(t.GetMethod(nameof(IDirectGpuBackend.RmsNormVectorFp32), flags));
            Assert.NotNull(t.GetMethod(nameof(IDirectGpuBackend.SwiGluPairFp32), flags));
            Assert.NotNull(t.GetMethod(nameof(IDirectGpuBackend.MoeWeightedAccumFp32), flags));
        }
    }

    [Fact]
    public void AllSixGpuBackends_ExposeAllEightNativeKernelSources()
    {
        // 1. CUDA raw PTX (sm_86)
        Assert.Equal(8, CudaDequantGemvMoePtxKernels.GetKernelNames().Length);
        Assert.Contains(".version 7.5", CudaDequantGemvMoePtxKernels.PtxSource, StringComparison.Ordinal);
        Assert.Contains(".target sm_86", CudaDequantGemvMoePtxKernels.PtxSource, StringComparison.Ordinal);
        foreach (var k in ExpectedKernelNames)
        {
            Assert.Contains($".visible .entry {k}(", CudaDequantGemvMoePtxKernels.PtxSource, StringComparison.Ordinal);
        }

        // 2. HIP/ROCm
        string hipSrc = HipDequantGemvMoeKernels.GetSource();
        Assert.Equal(8, HipDequantGemvMoeKernels.GetKernelNames().Length);
        foreach (var k in ExpectedKernelNames)
        {
            Assert.Contains($"void {k}(", hipSrc, StringComparison.Ordinal);
        }

        // 3. OpenCL
        string oclSrc = OpenClDequantGemvMoeKernels.GetSource();
        Assert.Equal(8, OpenClDequantGemvMoeKernels.GetKernelNames().Length);
        foreach (var k in ExpectedKernelNames)
        {
            Assert.Contains($"__kernel void {k}(", oclSrc, StringComparison.Ordinal);
        }

        // 4. Metal
        string mtlSrc = MetalDequantGemvMoeKernels.GetSource();
        Assert.Equal(8, MetalDequantGemvMoeKernels.GetKernelNames().Length);
        foreach (var k in ExpectedKernelNames)
        {
            Assert.Contains($"kernel void {k}(", mtlSrc, StringComparison.Ordinal);
        }

        // 5. Vulkan GLSL 450
        var vkSpecs = VulkanDequantGemvMoeKernels.GetAllSpecs();
        Assert.Equal(8, vkSpecs.Length);
        foreach (var (shader, bindings, pushInts) in vkSpecs)
        {
            Assert.Contains("#version 450", shader, StringComparison.Ordinal);
            Assert.True(bindings >= 2);
            Assert.True(pushInts >= 1);
        }

#if NET7_0_OR_GREATER
        // 6. WebGPU WGSL
        var wgNames = WebGpuDequantGemvMoeKernels.GetKernelNames();
        Assert.Equal(8, wgNames.Length);
        foreach (var k in ExpectedKernelNames)
        {
            string wgSrc = WebGpuDequantGemvMoeKernels.SourceFor(k);
            Assert.Contains($"fn {k}(", wgSrc, StringComparison.Ordinal);
        }
#endif
    }

    [Fact]
    public void CpuReference_BlockRht128_IsOrthogonalAndEnergyPreserving()
    {
        const int cols = 256;
        var rng = new Random(101);
        var x = new float[cols];
        for (int i = 0; i < cols; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        var signs = DequantGemvMoeCpuReference.BuildRht128Signs();
        var xRot = new float[cols];

        DequantGemvMoeCpuReference.BlockRht128Fp32(x, signs, ReadOnlySpan<float>.Empty, applyDiagH: false, xRot);

        double energyBefore = 0.0;
        double energyAfter = 0.0;
        for (int i = 0; i < cols; i++)
        {
            energyBefore += (double)x[i] * x[i];
            energyAfter += (double)xRot[i] * xRot[i];
        }
        Assert.Equal(energyBefore, energyAfter, 4);

        // Applying FWHT again (with signs = +1) recovers x * signs exactly.
        var ones = new float[DequantGemvMoeCpuReference.GroupSize];
        for (int i = 0; i < ones.Length; i++) ones[i] = 1.0f;
        var recovered = new float[cols];
        DequantGemvMoeCpuReference.BlockRht128Fp32(xRot, ones, ReadOnlySpan<float>.Empty, applyDiagH: false, recovered);
        for (int i = 0; i < cols; i++)
        {
            Assert.Equal(x[i] * signs[i % 128], recovered[i], 4);
        }
    }

    [Theory]
    [InlineData(4)]
    [InlineData(3)]
    [InlineData(2)]
    public void CpuReference_DequantGemvLloydMaxRht128_MatchesNaiveFp64MatVec(int bits)
    {
        const int rows = 8;
        const int cols = 256;
        int groupsPerRow = cols / 128;
        int totalGroups = rows * groupsPerRow;
        int codeBytesPerGroup = bits * 16;

        var rng = new Random(202 + bits);
        var codes = new byte[totalGroups * codeBytesPerGroup];
        rng.NextBytes(codes);

        var scaleBits = new ushort[totalGroups];
        for (int g = 0; g < totalGroups; g++)
        {
            scaleBits[g] = DequantGemvMoeCpuReference.SingleToHalfBits((float)(0.05 + 0.2 * rng.NextDouble()));
        }

        var xRot = new float[cols];
        for (int c = 0; c < cols; c++) xRot[c] = (float)(rng.NextDouble() * 2.0 - 1.0);

        var y = new float[rows];
        DequantGemvMoeCpuReference.DequantGemvLloydMaxRht128(bits, codes, scaleBits, xRot, y, rows, cols);

        // Independent FP64 reference check.
        float[] centroids = bits switch
        {
            4 => DequantGemvMoeCpuReference.LloydMax4Centroids,
            3 => DequantGemvMoeCpuReference.LloydMax3Centroids,
            _ => DequantGemvMoeCpuReference.LloydMax2Centroids
        };

        for (int r = 0; r < rows; r++)
        {
            double expected = 0.0;
            for (int g = 0; g < groupsPerRow; g++)
            {
                int gIdx = r * groupsPerRow + g;
                double sc = DequantGemvMoeCpuReference.HalfBitsToSingle(scaleBits[gIdx]);
                int codeOff = gIdx * codeBytesPerGroup;
                int xOff = g * 128;
                double dot = 0.0;

                if (bits == 4)
                {
                    for (int i = 0; i < 128; i++)
                    {
                        byte p = codes[codeOff + (i >> 1)];
                        int idx = (i & 1) == 0 ? (p & 15) : ((p >> 4) & 15);
                        dot += centroids[idx] * (double)xRot[xOff + i];
                    }
                }
                else if (bits == 3)
                {
                    for (int chunk = 0; chunk < 16; chunk++)
                    {
                        int cOff = codeOff + chunk * 3;
                        int p24 = codes[cOff] | (codes[cOff + 1] << 8) | (codes[cOff + 2] << 16);
                        for (int k = 0; k < 8; k++)
                        {
                            dot += centroids[(p24 >> (k * 3)) & 7] * (double)xRot[xOff + chunk * 8 + k];
                        }
                    }
                }
                else
                {
                    for (int i = 0; i < 128; i++)
                    {
                        byte p = codes[codeOff + (i >> 2)];
                        int idx = (p >> ((i & 3) * 2)) & 3;
                        dot += centroids[idx] * (double)xRot[xOff + i];
                    }
                }

                expected += dot * sc;
            }
            Assert.Equal((float)expected, y[r], 4);
        }
    }

    [Fact]
    public void CpuReference_RmsNormSwiGluAndMoeAccum_MatchExactFormulas()
    {
        var x = new float[] { 1.0f, -2.0f, 3.0f, -4.0f };
        var w = new float[] { 0.5f, 1.0f, 1.5f, 2.0f };
        var y = new float[4];
        DequantGemvMoeCpuReference.RmsNormVectorFp32(x, w, y, 1e-6f);

        double invRms = 1.0 / Math.Sqrt((1.0 + 4.0 + 9.0 + 16.0) / 4.0 + 1e-6);
        for (int i = 0; i < 4; i++)
        {
            Assert.Equal((float)(x[i] * invRms * w[i]), y[i], 5);
        }

        var gate = new float[] { -1.5f, 0.0f, 1.25f, 3.0f };
        var up = new float[] { 2.0f, 4.0f, -1.0f, 0.5f };
        var swi = new float[4];
        DequantGemvMoeCpuReference.SwiGluPairFp32(gate, up, swi);
        for (int i = 0; i < 4; i++)
        {
            double expected = gate[i] / (1.0 + Math.Exp(-gate[i])) * up[i];
            Assert.Equal((float)expected, swi[i], 5);
        }

        var dst = new float[] { 1.0f, 2.0f, 3.0f, 4.0f };
        var expOut = new float[] { 0.5f, -1.0f, 2.0f, 0.25f };
        DequantGemvMoeCpuReference.MoeWeightedAccumFp32(dst, expOut, 0.4f);
        Assert.Equal(1.2f, dst[0], 5);
        Assert.Equal(1.6f, dst[1], 5);
        Assert.Equal(3.8f, dst[2], 5);
        Assert.Equal(4.1f, dst[3], 5);
    }

    [Fact]
    public void CpuReference_SingleToHalfBits_RoundToNearestEvenAndOverflowVsNaN()
    {
        // Finite overflow -> +/-Inf (0x7C00 / 0xFC00), NOT NaN
        Assert.Equal((ushort)0x7C00, DequantGemvMoeCpuReference.SingleToHalfBits(100000f));
        Assert.Equal((ushort)0xFC00, DequantGemvMoeCpuReference.SingleToHalfBits(-100000f));
        Assert.Equal((ushort)0x7C00, DequantGemvMoeCpuReference.SingleToHalfBits(float.PositiveInfinity));
        Assert.Equal((ushort)0xFC00, DequantGemvMoeCpuReference.SingleToHalfBits(float.NegativeInfinity));

        // NaN preserves qNaN bit
        ushort nanBits = DequantGemvMoeCpuReference.SingleToHalfBits(float.NaN);
        Assert.Equal(0x7C00, nanBits & 0x7C00);
        Assert.NotEqual(0, nanBits & 0x03FF);

        // Round-to-nearest-even at normal midpoint: 1.0 + 2^-11 ties to even (0x3C00),
        // 1.0 + 2^-10 + 2^-11 ties to even (0x3C02)
        float tieEvenDown = 1.0f + (float)Math.Pow(2.0, -11);
        float tieEvenUp = 1.0f + (float)Math.Pow(2.0, -10) + (float)Math.Pow(2.0, -11);
        Assert.Equal((ushort)0x3C00, DequantGemvMoeCpuReference.SingleToHalfBits(tieEvenDown));
        Assert.Equal((ushort)0x3C02, DequantGemvMoeCpuReference.SingleToHalfBits(tieEvenUp));
    }

    [Fact]
    public void CpuReference_Validation_RejectsInvalidArgsBeforeWriting()
    {
        var ySentinel = new float[] { 42f, 42f };
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            DequantGemvMoeCpuReference.DequantGemvLloydMaxRht128(4, Array.Empty<byte>(), Array.Empty<ushort>(), Array.Empty<float>(), ySentinel, rows: 2, cols: 0));
        Assert.Equal(42f, ySentinel[0]);

        Assert.Throws<ArgumentOutOfRangeException>(() =>
            DequantGemvMoeCpuReference.RmsNormVectorFp32(new float[4], new float[4], new float[4], epsilon: -1e-6f));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            DequantGemvMoeCpuReference.RmsNormVectorFp32(new float[4], new float[4], new float[4], epsilon: float.NaN));

        // Zero-input with epsilon=0 produces deterministic zeros (matching all GPU backends) rather than NaN.
        var zeroOut = new float[] { 1f, 1f, 1f, 1f };
        DequantGemvMoeCpuReference.RmsNormVectorFp32(new float[4], new float[] { 1f, 1f, 1f, 1f }, zeroOut, epsilon: 0f);
        for (int i = 0; i < 4; i++)
            Assert.Equal(0f, zeroOut[i]);

        // Tiny nonzero input with epsilon=0 keeps invRms in FP64 so output normalizes to ~1f instead of +Infinity.
        var tinyOut = new float[1];
        DequantGemvMoeCpuReference.RmsNormVectorFp32(new float[] { 1e-40f }, new float[] { 1f }, tinyOut, epsilon: 0f);
        Assert.Equal(1.0f, tinyOut[0], 4);

        // Very negative gate in SwiGLU stays finite and non-zero when up is large.
        var negGateOut = new float[1];
        DequantGemvMoeCpuReference.SwiGluPairFp32(new float[] { -90f }, new float[] { 1e35f }, negGateOut);
        double expectedNeg = -90.0 * (Math.Exp(-90.0) / (1.0 + Math.Exp(-90.0))) * 1e35;
        Assert.True(negGateOut[0] < 0f && !float.IsInfinity(negGateOut[0]) && !float.IsNaN(negGateOut[0]));
        Assert.InRange(negGateOut[0], (float)(expectedNeg * 1.05), (float)(expectedNeg * 0.95));
    }

    [SkippableFact]
    public void DirectGpuBackend_WhenAvailable_MatchesCpuReferenceForAllFiveOps()
    {
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA is not available.");
        AssertBackendMatchesCpuReference(backend);

        // CUDA FP64 invRms tiny-input RMSNorm check (1e-40f with epsilon=0 normalizes to ~1f, not +Inf)
        using var tinyXBuf = backend.AllocateBuffer(new float[] { 1e-40f });
        using var tinyWBuf = backend.AllocateBuffer(new float[] { 1f });
        using var tinyYBuf = backend.AllocateBuffer(1);
        backend.RmsNormVectorFp32(tinyXBuf, tinyWBuf, tinyYBuf, 1, 0f);
        var tinyYGpu = backend.DownloadBuffer(tinyYBuf);
        Assert.Equal(1.0f, tinyYGpu[0], 4);

        // CUDA negative-gate SwiGLU check (g = -90f, up = 1e35f stays finite and matches CPU reference)
        using var negGateBuf = backend.AllocateBuffer(new float[] { -90f });
        using var bigUpBuf = backend.AllocateBuffer(new float[] { 1e35f });
        using var negOutBuf = backend.AllocateBuffer(1);
        backend.SwiGluPairFp32(negGateBuf, bigUpBuf, negOutBuf, 1);
        var negOutGpu = backend.DownloadBuffer(negOutBuf);
        double expectedNeg = -90.0 * (Math.Exp(-90.0) / (1.0 + Math.Exp(-90.0))) * 1e35;
        Assert.True(negOutGpu[0] < 0f && !float.IsInfinity(negOutGpu[0]) && !float.IsNaN(negOutGpu[0]));
        Assert.InRange(negOutGpu[0], (float)(expectedNeg * 1.15), (float)(expectedNeg * 0.85));
    }

    [SkippableFact]
    public void VulkanBackend_WhenAvailable_MatchesCpuReferenceForAllFiveOps()
    {
        var backend = VulkanBackend.Instance;
        Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan with a GLSL compiler is not available.");
        AssertBackendMatchesCpuReference(backend);
    }

    private static void AssertBackendMatchesCpuReference(IDirectGpuBackend backend)
    {
        const int cols = 256;
        var rng = new Random(777);
        var x = new float[cols];
        for (int i = 0; i < cols; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        var signs = DequantGemvMoeCpuReference.BuildRht128Signs();
        var xRotCpu = new float[cols];
        DequantGemvMoeCpuReference.BlockRht128Fp32(x, signs, ReadOnlySpan<float>.Empty, applyDiagH: false, xRotCpu);

        using var xBuf = backend.AllocateBuffer(x);
        using var signsBuf = backend.AllocateBuffer(signs);
        using var xRotBuf = backend.AllocateBuffer(cols);
        backend.BlockRht128Fp32(xBuf, signsBuf, null, xRotBuf, cols);
        var xRotGpu = backend.DownloadBuffer(xRotBuf);
        for (int i = 0; i < cols; i++)
            Assert.Equal(xRotCpu[i], xRotGpu[i], 4);

        // RMSNorm large-value range-safety check (2e19f would overflow naive FP32 square)
        var bigX = new float[] { 2e19f, -2e19f, 2e19f, -2e19f };
        var w = new float[] { 1f, 1f, 1f, 1f };
        var rmsCpu = new float[4];
        DequantGemvMoeCpuReference.RmsNormVectorFp32(bigX, w, rmsCpu, 1e-6f);
        using var bigXBuf = backend.AllocateBuffer(bigX);
        using var wBuf = backend.AllocateBuffer(w);
        using var rmsBuf = backend.AllocateBuffer(4);
        backend.RmsNormVectorFp32(bigXBuf, wBuf, rmsBuf, 4, 1e-6f);
        var rmsGpu = backend.DownloadBuffer(rmsBuf);
        for (int i = 0; i < 4; i++)
            Assert.Equal(rmsCpu[i], rmsGpu[i], 4);

        // RMSNorm all-zero input with epsilon=0 must match CPU reference (deterministic zeros, not NaN)
        var zeroX = new float[4];
        var zeroCpu = new float[4];
        DequantGemvMoeCpuReference.RmsNormVectorFp32(zeroX, w, zeroCpu, 0f);
        using var zeroXBuf = backend.AllocateBuffer(zeroX);
        using var zeroRmsBuf = backend.AllocateBuffer(4);
        backend.RmsNormVectorFp32(zeroXBuf, wBuf, zeroRmsBuf, 4, 0f);
        var zeroGpu = backend.DownloadBuffer(zeroRmsBuf);
        for (int i = 0; i < 4; i++)
            Assert.Equal(zeroCpu[i], zeroGpu[i]);
    }
}
