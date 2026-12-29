using System;
using static AiDotNet.Tensors.Engines.DirectGpu.Metal.MetalNativeBindings;

namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

public sealed partial class MetalBackend
{
    private const string DequantGemvMoeLibraryName = "DequantGemvMoeKernels";
    private IntPtr _dequantGemvMoeLibrary;
    private bool _dequantGemvMoeReady;

    private void EnsureDequantGemvMoeLibrary()
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("Metal backend is not available.");

        if (_dequantGemvMoeReady)
            return;

        lock (_tunedSlotsLock)
        {
            if (!_dequantGemvMoeReady)
            {
                _dequantGemvMoeLibrary = _shaderLibrary.CompileLibrary(
                    DequantGemvMoeLibraryName,
                    MetalDequantGemvMoeKernels.GetSource(),
                    requireStrictFloatingPoint: true);
                if (_dequantGemvMoeLibrary == IntPtr.Zero)
                    throw new GpuCapabilityUnavailableException("Failed to compile Metal dequant-GEMV/MoE shader library.");
                _dequantGemvMoeReady = true;
            }
        }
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

        EnsureDequantGemvMoeLibrary();
        var pipeline = GetPipeline(DequantGemvMoeLibraryName, _dequantGemvMoeLibrary, MetalDequantGemvMoeKernels.BlockRht128KernelName);
        int numBlocks = cols / DequantGemvMoeValidation.GroupSize;
        int applyDiag = invDiagH is not null ? 1 : 0;

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer((MetalGpuBuffer)x, 0);
        encoder.SetBuffer((MetalGpuBuffer)signs, 1);
        encoder.SetBuffer((MetalGpuBuffer)(invDiagH ?? x), 2);
        encoder.SetBuffer((MetalGpuBuffer)xRot, 3);
        encoder.SetBytes(applyDiag, 4u);
        encoder.SetBytes(numBlocks, 5u);
        encoder.DispatchThreadgroups(new MTLSize((ulong)numBlocks, 1, 1), new MTLSize(128, 1, 1));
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
                ? MetalDequantGemvMoeKernels.GemvLm4V4KernelName
                : MetalDequantGemvMoeKernels.GemvLm4KernelName,
            3 => MetalDequantGemvMoeKernels.GemvLm3KernelName,
            _ => MetalDequantGemvMoeKernels.GemvLm2KernelName
        };

        EnsureDequantGemvMoeLibrary();
        var pipeline = GetPipeline(DequantGemvMoeLibraryName, _dequantGemvMoeLibrary, name);
        ulong groups = (ulong)((rows + 3) / 4);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer((MetalGpuBuffer)codes, 0);
        encoder.SetBuffer((MetalGpuBuffer)scalesFp16, 1);
        encoder.SetBuffer((MetalGpuBuffer)xRot, 2);
        encoder.SetBuffer((MetalGpuBuffer)y, 3);
        encoder.SetBytes(rows, 4u);
        encoder.SetBytes(groupsPerRow, 5u);
        encoder.DispatchThreadgroups(new MTLSize(groups, 1, 1), new MTLSize(128, 1, 1));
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

        EnsureDequantGemvMoeLibrary();
        var pipeline = GetPipeline(DequantGemvMoeLibraryName, _dequantGemvMoeLibrary, MetalDequantGemvMoeKernels.RmsNormKernelName);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer((MetalGpuBuffer)x, 0);
        encoder.SetBuffer((MetalGpuBuffer)weight, 1);
        encoder.SetBuffer((MetalGpuBuffer)y, 2);
        encoder.SetBytes(dim, 3u);
        encoder.SetBytes(epsilon, 4u);
        encoder.DispatchThreadgroups(new MTLSize(1, 1, 1), new MTLSize(256, 1, 1));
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

        EnsureDequantGemvMoeLibrary();
        var pipeline = GetPipeline(DequantGemvMoeLibraryName, _dequantGemvMoeLibrary, MetalDequantGemvMoeKernels.SwiGluKernelName);
        ulong groups = (ulong)((length + 255) / 256);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer((MetalGpuBuffer)gate, 0);
        encoder.SetBuffer((MetalGpuBuffer)up, 1);
        encoder.SetBuffer((MetalGpuBuffer)output, 2);
        encoder.SetBytes(length, 3u);
        encoder.DispatchThreadgroups(new MTLSize(groups, 1, 1), new MTLSize(256, 1, 1));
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

        EnsureDequantGemvMoeLibrary();
        var pipeline = GetPipeline(DequantGemvMoeLibraryName, _dequantGemvMoeLibrary, MetalDequantGemvMoeKernels.MoeAccumKernelName);
        ulong groups = (ulong)((length + 255) / 256);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer((MetalGpuBuffer)dst, 0);
        encoder.SetBuffer((MetalGpuBuffer)expertOut, 1);
        encoder.SetBytes(weight, 2u);
        encoder.SetBytes(length, 3u);
        encoder.DispatchThreadgroups(new MTLSize(groups, 1, 1), new MTLSize(256, 1, 1));
    }
}
