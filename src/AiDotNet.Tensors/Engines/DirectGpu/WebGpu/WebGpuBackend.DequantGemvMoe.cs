#if NET7_0_OR_GREATER
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

public sealed partial class WebGpuBackend
{
    private const string DequantGemvMoeModulePrefix = "DequantGemvMoe_";
    private bool _dequantGemvMoeReady;

    private void EnsureDequantGemvMoePipelines()
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("WebGPU backend is not available.");
        RequireSynchronousRoute();

        if (_dequantGemvMoeReady)
            return;

        lock (_tunedSlotsLock)
        {
            if (!_dequantGemvMoeReady)
            {
                foreach (var name in WebGpuDequantGemvMoeKernels.GetKernelNames())
                {
                    GetOrCreatePipelineAsync(
                        DequantGemvMoeModulePrefix + name,
                        WebGpuDequantGemvMoeKernels.SourceFor(name),
                        name).GetAwaiter().GetResult();
                }
                _dequantGemvMoeReady = true;
            }
        }
    }

    private void DispatchWebGpuDequantGemvMoe(string kernelName, int totalThreads, IGpuBuffer[] buffers, int a, int b = 0, int c = 0, int d = 0)
    {
        EnsureDequantGemvMoePipelines();
        var uniforms = new float[WebGpuDequantGemvMoeKernels.UniformWords];
        uniforms[0] = BitConverter.Int32BitsToSingle(a);
        uniforms[1] = BitConverter.Int32BitsToSingle(b);
        uniforms[2] = BitConverter.Int32BitsToSingle(c);
        uniforms[3] = BitConverter.Int32BitsToSingle(d);
        DispatchNBufferAsync(
            DequantGemvMoeModulePrefix + kernelName,
            WebGpuDequantGemvMoeKernels.SourceFor(kernelName),
            kernelName,
            buffers,
            uniforms,
            totalThreads).GetAwaiter().GetResult();
    }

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

        int numBlocks = cols / DequantGemvMoeValidation.GroupSize;
        int applyDiag = invDiagH is not null ? 1 : 0;
        DispatchWebGpuDequantGemvMoe(
            WebGpuDequantGemvMoeKernels.BlockRht128KernelName,
            numBlocks * 128,
            new[] { x, signs, invDiagH ?? x, xRot },
            applyDiag, numBlocks);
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

        string name = bits switch
        {
            4 => (groupsPerRow % 8 == 0)
                ? WebGpuDequantGemvMoeKernels.GemvLm4V4KernelName
                : WebGpuDequantGemvMoeKernels.GemvLm4KernelName,
            3 => WebGpuDequantGemvMoeKernels.GemvLm3KernelName,
            _ => WebGpuDequantGemvMoeKernels.GemvLm2KernelName
        };

        int groups = (rows + 3) / 4;
        DispatchWebGpuDequantGemvMoe(
            name,
            groups * 128,
            new[] { codes, scalesFp16, xRot, y },
            rows, groupsPerRow);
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

        DispatchWebGpuDequantGemvMoe(
            WebGpuDequantGemvMoeKernels.RmsNormKernelName,
            256,
            new[] { x, weight, y },
            dim, BitConverter.SingleToInt32Bits(epsilon));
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

        int groups = (length + 255) / 256;
        DispatchWebGpuDequantGemvMoe(
            WebGpuDequantGemvMoeKernels.SwiGluKernelName,
            groups * 256,
            new[] { gate, up, output },
            length);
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

        int groups = (length + 255) / 256;
        DispatchWebGpuDequantGemvMoe(
            WebGpuDequantGemvMoeKernels.MoeAccumKernelName,
            groups * 256,
            new[] { dst, expertOut },
            BitConverter.SingleToInt32Bits(weight), length);
    }
}
#endif
