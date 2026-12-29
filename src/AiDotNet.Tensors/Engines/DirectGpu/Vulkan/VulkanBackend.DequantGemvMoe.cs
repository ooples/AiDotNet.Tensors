using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

public sealed unsafe partial class VulkanBackend
{
    private bool _dequantGemvMoeReady;

    private void EnsureDequantGemvMoePipelines()
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("Vulkan backend is not available.");

        if (_dequantGemvMoeReady)
            return;

        lock (_tunedSlotsLock)
        {
            if (!_dequantGemvMoeReady)
            {
                foreach (var (shader, bindings, pushInts) in VulkanDequantGemvMoeKernels.GetAllSpecs())
                {
                    if (GetOrCreateGlslPipeline(shader, bindings, (uint)(pushInts * sizeof(uint))) is null)
                        throw new GpuCapabilityUnavailableException("Failed to compile Vulkan dequant-GEMV/MoE GLSL pipeline.");
                }
                _dequantGemvMoeReady = true;
            }
        }
    }

    private static uint SingleToUInt32Bits(float value)
        => BitConverter.ToUInt32(BitConverter.GetBytes(value), 0);

    /// <inheritdoc />
    public void BlockRht128Fp32(
        IGpuBuffer x,
        IGpuBuffer signs,
        IGpuBuffer? invDiagH,
        IGpuBuffer xRot,
        int cols)
    {
        if (!DequantGemvMoeValidation.ValidateBlockRht128(x, signs, invDiagH, xRot, cols))
            return;

        EnsureDequantGemvMoePipelines();
        int numBlocks = cols / DequantGemvMoeValidation.GroupSize;
        int applyDiag = invDiagH is not null ? 1 : 0;
        GlslNaryOp(
            VulkanDequantGemvMoeKernels.BlockRht128Fp32,
            new[] { x, signs, invDiagH ?? x, xRot },
            numBlocks * 128,
            new[] { unchecked((uint)applyDiag), unchecked((uint)numBlocks) },
            workgroupSize: 128);
    }

    /// <inheritdoc />
    public void DequantGemvLloydMaxRht128(
        int bits,
        IGpuBuffer codes,
        IGpuBuffer scalesFp16,
        IGpuBuffer xRot,
        IGpuBuffer y,
        int rows,
        int cols)
    {
        if (!DequantGemvMoeValidation.ValidateDequantGemv(bits, codes, scalesFp16, xRot, y, rows, cols, out int groupsPerRow))
            return;

        EnsureDequantGemvMoePipelines();
        string shader = bits switch
        {
            4 => (groupsPerRow % 8 == 0)
                ? VulkanDequantGemvMoeKernels.GemvLm4Rht128V4
                : VulkanDequantGemvMoeKernels.GemvLm4Rht128,
            3 => VulkanDequantGemvMoeKernels.GemvLm3Rht128,
            _ => VulkanDequantGemvMoeKernels.GemvLm2Rht128
        };

        int groups = (rows + 3) / 4;
        GlslNaryOp(
            shader,
            new[] { codes, scalesFp16, xRot, y },
            groups * 128,
            new[] { unchecked((uint)rows), unchecked((uint)groupsPerRow) },
            workgroupSize: 128);
    }

    /// <inheritdoc />
    public void RmsNormVectorFp32(
        IGpuBuffer x,
        IGpuBuffer weight,
        IGpuBuffer y,
        int dim,
        float epsilon = 1e-6f)
    {
        if (!DequantGemvMoeValidation.ValidateRmsNormVector(x, weight, y, dim, epsilon))
            return;

        EnsureDequantGemvMoePipelines();
        TryDispatchConvPoolGlsl(
            VulkanDequantGemvMoeKernels.RmsNormFp32,
            new[] { unchecked((uint)dim), SingleToUInt32Bits(epsilon) },
            256,
            x, weight, y);
    }

    /// <inheritdoc />
    public void SwiGluPairFp32(
        IGpuBuffer gate,
        IGpuBuffer up,
        IGpuBuffer output,
        int length)
    {
        if (!DequantGemvMoeValidation.ValidateSwiGluPair(gate, up, output, length))
            return;

        EnsureDequantGemvMoePipelines();
        int groups = (length + 255) / 256;
        TryDispatchConvPoolGlsl(
            VulkanDequantGemvMoeKernels.SwiGluFp32,
            new[] { unchecked((uint)length) },
            groups * 256,
            gate, up, output);
    }

    /// <inheritdoc />
    public void MoeWeightedAccumFp32(
        IGpuBuffer dst,
        IGpuBuffer expertOut,
        float weight,
        int length)
    {
        if (!DequantGemvMoeValidation.ValidateMoeWeightedAccum(dst, expertOut, length))
            return;

        EnsureDequantGemvMoePipelines();
        int groups = (length + 255) / 256;
        TryDispatchConvPoolGlsl(
            VulkanDequantGemvMoeKernels.MoeWeightedAccumFp32,
            new[] { SingleToUInt32Bits(weight), unchecked((uint)length) },
            groups * 256,
            dst, expertOut);
    }
}
