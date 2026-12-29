using System;
using AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

public sealed partial class HipBackend
{
    private IntPtr _dequantGemvMoeModule;
    private bool _dequantGemvMoeReady;

    private IntPtr GetDequantGemvMoeKernel(string kernelName)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend is not available.");

        if (!_dequantGemvMoeReady)
        {
            lock (_tunedSlotsLock)
            {
                if (!_dequantGemvMoeReady)
                {
                    ((IThreadContextBackend)this).EnsureContextCurrent();
                    var failure = CompileKernelModule(
                        HipDequantGemvMoeKernels.GetSource(),
                        "dequant_gemv_moe_kernels",
                        ref _dequantGemvMoeModule,
                        HipDequantGemvMoeKernels.GetKernelNames(),
                        useFastMath: false);
                    if (failure is not null)
                        throw new GpuCapabilityUnavailableException($"HIP dequant-GEMV/MoE kernels unavailable: {failure.Message}", failure);
                    _dequantGemvMoeReady = true;
                }
            }
        }

        if (!HasTunedKernel(kernelName))
            throw new GpuCapabilityUnavailableException($"HIP kernel not found: {kernelName}");
        return TunedKernel(kernelName);
    }

    /// <inheritdoc />
    public unsafe void BlockRht128Fp32(
        IGpuBuffer x,
        IGpuBuffer signs,
        IGpuBuffer? invDiagH,
        IGpuBuffer xRot,
        int cols)
    {
        if (!DequantGemvMoeValidation.ValidateBlockRht128(x, signs, invDiagH, xRot, cols))
            return;

        IntPtr fn = GetDequantGemvMoeKernel(HipDequantGemvMoeKernels.BlockRht128KernelName);
        ((IThreadContextBackend)this).EnsureContextCurrent();
        IntPtr px = x.Handle;
        IntPtr ps = signs.Handle;
        IntPtr pd = invDiagH is not null ? invDiagH.Handle : IntPtr.Zero;
        int applyDiag = invDiagH is not null ? 1 : 0;
        IntPtr pr = xRot.Handle;
        int numBlocks = cols / DequantGemvMoeValidation.GroupSize;

        void** args = stackalloc void*[6];
        args[0] = &px; args[1] = &ps; args[2] = &pd; args[3] = &applyDiag; args[4] = &pr; args[5] = &numBlocks;
        LaunchKernel(fn, (uint)numBlocks, 128u, args);
    }

    /// <inheritdoc />
    public unsafe void DequantGemvLloydMaxRht128(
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

        string kernelName = bits switch
        {
            4 => (groupsPerRow % 8 == 0)
                ? HipDequantGemvMoeKernels.GemvLm4V4KernelName
                : HipDequantGemvMoeKernels.GemvLm4KernelName,
            3 => HipDequantGemvMoeKernels.GemvLm3KernelName,
            _ => HipDequantGemvMoeKernels.GemvLm2KernelName
        };

        IntPtr fn = GetDequantGemvMoeKernel(kernelName);
        ((IThreadContextBackend)this).EnsureContextCurrent();
        IntPtr pc = codes.Handle, ps = scalesFp16.Handle, px = xRot.Handle, py = y.Handle;
        int r = rows, g = groupsPerRow;
        uint gridX = (uint)((rows + 3) / 4);

        void** args = stackalloc void*[6];
        args[0] = &pc; args[1] = &ps; args[2] = &px; args[3] = &py; args[4] = &r; args[5] = &g;
        LaunchKernel(fn, gridX, 128u, args);
    }

    /// <inheritdoc />
    public unsafe void RmsNormVectorFp32(
        IGpuBuffer x,
        IGpuBuffer weight,
        IGpuBuffer y,
        int dim,
        float epsilon = 1e-6f)
    {
        if (!DequantGemvMoeValidation.ValidateRmsNormVector(x, weight, y, dim, epsilon))
            return;

        IntPtr fn = GetDequantGemvMoeKernel(HipDequantGemvMoeKernels.RmsNormKernelName);
        ((IThreadContextBackend)this).EnsureContextCurrent();
        IntPtr px = x.Handle, pw = weight.Handle, py = y.Handle;
        int d = dim;
        float eps = epsilon;

        void** args = stackalloc void*[5];
        args[0] = &px; args[1] = &pw; args[2] = &py; args[3] = &d; args[4] = &eps;
        LaunchKernel(fn, 1u, 256u, args);
    }

    /// <inheritdoc />
    public unsafe void SwiGluPairFp32(
        IGpuBuffer gate,
        IGpuBuffer up,
        IGpuBuffer output,
        int length)
    {
        if (!DequantGemvMoeValidation.ValidateSwiGluPair(gate, up, output, length))
            return;

        IntPtr fn = GetDequantGemvMoeKernel(HipDequantGemvMoeKernels.SwiGluKernelName);
        ((IThreadContextBackend)this).EnsureContextCurrent();
        IntPtr pg = gate.Handle, pu = up.Handle, po = output.Handle;
        int n = length;

        void** args = stackalloc void*[4];
        args[0] = &pg; args[1] = &pu; args[2] = &po; args[3] = &n;
        LaunchKernel(fn, (uint)((length + 255) / 256), 256u, args);
    }

    /// <inheritdoc />
    public unsafe void MoeWeightedAccumFp32(
        IGpuBuffer dst,
        IGpuBuffer expertOut,
        float weight,
        int length)
    {
        if (!DequantGemvMoeValidation.ValidateMoeWeightedAccum(dst, expertOut, length))
            return;

        IntPtr fn = GetDequantGemvMoeKernel(HipDequantGemvMoeKernels.MoeAccumKernelName);
        ((IThreadContextBackend)this).EnsureContextCurrent();
        IntPtr pd = dst.Handle, pe = expertOut.Handle;
        float w = weight;
        int n = length;

        void** args = stackalloc void*[4];
        args[0] = &pd; args[1] = &pe; args[2] = &w; args[3] = &n;
        LaunchKernel(fn, (uint)((length + 255) / 256), 256u, args);
    }
}
