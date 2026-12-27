using System;
using System.Collections.Generic;
using System.Threading;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL;

public sealed partial class OpenClBackend
{
    private int _dequantGemvMoeReady;

    private DirectOpenClKernel GetDequantGemvMoeKernel(string kernelName)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("OpenCL backend is not available.");

        if (Volatile.Read(ref _dequantGemvMoeReady) != 1)
        {
            lock (_tunedSlotsLock)
            {
                if (_dequantGemvMoeReady != 1)
                {
                    var context = _context;
                    if (context is null)
                        throw new GpuCapabilityUnavailableException("OpenCL context is not available.");
                    var program = CompileOrLoadCached(
                        OpenClDequantGemvMoeKernels.GetSource(),
                        OpenClBuildOptions.SafeMathFlags,
                        "dequant-GEMV/MoE kernels");
                    var built = new List<(string, DirectOpenClKernel)>();
                    try
                    {
                        foreach (var name in OpenClDequantGemvMoeKernels.GetKernelNames())
                            built.Add((name, new DirectOpenClKernel(context, program, name)));
                    }
                    catch
                    {
                        foreach (var (_, k) in built) k.Dispose();
                        program.Dispose();
                        throw;
                    }
                    _programs.Add(program);
                    foreach (var (name, k) in built) _kernelCache[name] = k;
                    Volatile.Write(ref _dequantGemvMoeReady, 1);
                }
            }
        }

        if (!_kernelCache.TryGetValue(kernelName, out var kernel))
            throw new GpuCapabilityUnavailableException($"OpenCL kernel not found: {kernelName}");
        return kernel;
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

        var kernel = GetDequantGemvMoeKernel(OpenClDequantGemvMoeKernels.BlockRht128KernelName);
        int numBlocks = cols / DequantGemvMoeValidation.GroupSize;
        IntPtr xHandle = QuantDequantHandle(x, nameof(x));
        kernel.SetArg(0, xHandle);
        kernel.SetArg(1, QuantDequantHandle(signs, nameof(signs)));
        kernel.SetArg(2, invDiagH is not null ? QuantDequantHandle(invDiagH, nameof(invDiagH)) : xHandle);
        kernel.SetArg(3, invDiagH is not null ? 1 : 0);
        kernel.SetArg(4, QuantDequantHandle(xRot, nameof(xRot)));
        kernel.SetArg(5, numBlocks);
        kernel.Execute1D(numBlocks * 128, 128);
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
                ? OpenClDequantGemvMoeKernels.GemvLm4V4KernelName
                : OpenClDequantGemvMoeKernels.GemvLm4KernelName,
            3 => OpenClDequantGemvMoeKernels.GemvLm3KernelName,
            _ => OpenClDequantGemvMoeKernels.GemvLm2KernelName
        };

        var kernel = GetDequantGemvMoeKernel(name);
        int groups = (rows + 3) / 4;
        kernel.SetArg(0, QuantDequantHandle(codes, nameof(codes)));
        kernel.SetArg(1, QuantDequantHandle(scalesFp16, nameof(scalesFp16)));
        kernel.SetArg(2, QuantDequantHandle(xRot, nameof(xRot)));
        kernel.SetArg(3, QuantDequantHandle(y, nameof(y)));
        kernel.SetArg(4, rows);
        kernel.SetArg(5, groupsPerRow);
        kernel.Execute1D(groups * 128, 128);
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

        var kernel = GetDequantGemvMoeKernel(OpenClDequantGemvMoeKernels.RmsNormKernelName);
        kernel.SetArg(0, QuantDequantHandle(x, nameof(x)));
        kernel.SetArg(1, QuantDequantHandle(weight, nameof(weight)));
        kernel.SetArg(2, QuantDequantHandle(y, nameof(y)));
        kernel.SetArg(3, dim);
        kernel.SetArg(4, epsilon);
        kernel.Execute1D(256, 256);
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

        var kernel = GetDequantGemvMoeKernel(OpenClDequantGemvMoeKernels.SwiGluKernelName);
        int groups = (length + 255) / 256;
        kernel.SetArg(0, QuantDequantHandle(gate, nameof(gate)));
        kernel.SetArg(1, QuantDequantHandle(up, nameof(up)));
        kernel.SetArg(2, QuantDequantHandle(output, nameof(output)));
        kernel.SetArg(3, length);
        kernel.Execute1D(groups * 256, 256);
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

        var kernel = GetDequantGemvMoeKernel(OpenClDequantGemvMoeKernels.MoeAccumKernelName);
        int groups = (length + 255) / 256;
        kernel.SetArg(0, QuantDequantHandle(dst, nameof(dst)));
        kernel.SetArg(1, QuantDequantHandle(expertOut, nameof(expertOut)));
        kernel.SetArg(2, weight);
        kernel.SetArg(3, length);
        kernel.Execute1D(groups * 256, 256);
    }
}
