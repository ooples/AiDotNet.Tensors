using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

public sealed partial class CudaBackend
{
    private bool _dequantGemvMoePtxLoaded;

    private IntPtr GetDequantGemvMoePtxKernel(string kernelName)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("CUDA backend is not available.");

        if (_dequantGemvMoePtxLoaded && _kernelCache.TryGetValue(kernelName, out var cached))
            return cached;

        lock (_tunedSlotsLock)
        {
            if (!_dequantGemvMoePtxLoaded)
            {
                using var _ = PushContext();
                string ptxText = _ccMajor > 0
                    ? CudaDequantGemvMoePtxKernels.EmitPtx(_ccMajor, _ccMinor)
                    : CudaDequantGemvMoePtxKernels.PtxSource;
                byte[] ptxBytes = Encoding.ASCII.GetBytes(ptxText + "\0");
                IntPtr ptxPtr = Marshal.AllocHGlobal(ptxBytes.Length);
                IntPtr module = IntPtr.Zero;
                var registered = new List<(string Name, IntPtr Fn)>();
                try
                {
                    Marshal.Copy(ptxBytes, 0, ptxPtr, ptxBytes.Length);
                    CuBlasNative.CheckCudaResult(
                        CudaNativeBindings.cuModuleLoadData(out module, ptxPtr),
                        "cuModuleLoadData(dequant_gemv_moe_ptx)");

                    foreach (var name in CudaDequantGemvMoePtxKernels.GetKernelNames())
                    {
                        CuBlasNative.CheckCudaResult(
                            CudaNativeBindings.cuModuleGetFunction(out IntPtr fn, module, name),
                            $"cuModuleGetFunction({name})");
                        _kernelCache[name] = fn;
                        GpuKernelDiagnostics.RegisterKernelName(fn, name);
                        registered.Add((name, fn));
                    }

                    _loadedModules[module] = 0;
                    _dequantGemvMoePtxLoaded = true;
                }
                catch
                {
                    foreach (var (name, fn) in registered)
                    {
                        _kernelCache.TryRemove(name, out IntPtr ignored);
                        GpuKernelDiagnostics.UnregisterKernelName(fn);
                    }
                    if (module != IntPtr.Zero)
                    {
                        CudaNativeBindings.cuModuleUnload(module);
                    }
                    throw;
                }
                finally
                {
                    Marshal.FreeHGlobal(ptxPtr);
                }
            }
        }

        return _kernelCache.TryGetValue(kernelName, out var kernel)
            ? kernel
            : throw new GpuCapabilityUnavailableException($"CUDA PTX kernel not found: {kernelName}");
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

        IntPtr fn = GetDequantGemvMoePtxKernel(CudaDequantGemvMoePtxKernels.BlockRht128KernelName);
        using var _ = PushContext();
        IntPtr px = x.Handle;
        IntPtr ps = signs.Handle;
        IntPtr pd = invDiagH is not null ? invDiagH.Handle : IntPtr.Zero;
        int applyDiag = invDiagH is not null ? 1 : 0;
        IntPtr pr = xRot.Handle;
        int numBlocks = cols / DequantGemvMoeValidation.GroupSize;

        void** args = stackalloc void*[6];
        args[0] = &px;
        args[1] = &ps;
        args[2] = &pd;
        args[3] = &applyDiag;
        args[4] = &pr;
        args[5] = &numBlocks;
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

        if (((ulong)xRot.Handle.ToInt64() & 15UL) != 0UL)
            throw new ArgumentException("CUDA dequant-GEMV requires xRot to be 16-byte aligned for ld.global.v4.f32.", nameof(xRot));
        if (((ulong)scalesFp16.Handle.ToInt64() & 1UL) != 0UL)
            throw new ArgumentException("CUDA dequant-GEMV requires scalesFp16 to be 2-byte aligned.", nameof(scalesFp16));
        if (bits == 4 && ((ulong)codes.Handle.ToInt64() & 1UL) != 0UL)
            throw new ArgumentException("CUDA INT4 dequant-GEMV requires codes to be at least 2-byte aligned.", nameof(codes));

        bool canUseV4 = groupsPerRow % 8 == 0 && ((ulong)codes.Handle.ToInt64() & 15UL) == 0UL;
        string kernelName = bits switch
        {
            4 => canUseV4
                ? CudaDequantGemvMoePtxKernels.GemvLm4V4KernelName
                : CudaDequantGemvMoePtxKernels.GemvLm4KernelName,
            3 => CudaDequantGemvMoePtxKernels.GemvLm3KernelName,
            _ => CudaDequantGemvMoePtxKernels.GemvLm2KernelName
        };

        IntPtr fn = GetDequantGemvMoePtxKernel(kernelName);
        using var _ = PushContext();
        IntPtr pc = codes.Handle;
        IntPtr ps = scalesFp16.Handle;
        IntPtr px = xRot.Handle;
        IntPtr py = y.Handle;
        int r = rows;
        int g = groupsPerRow;
        uint gridX = (uint)((rows + 3) / 4);

        void** args = stackalloc void*[6];
        args[0] = &pc;
        args[1] = &ps;
        args[2] = &px;
        args[3] = &py;
        args[4] = &r;
        args[5] = &g;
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

        IntPtr fn = GetDequantGemvMoePtxKernel(CudaDequantGemvMoePtxKernels.RmsNormKernelName);
        using var _ = PushContext();
        IntPtr px = x.Handle;
        IntPtr pw = weight.Handle;
        IntPtr py = y.Handle;
        int d = dim;
        float eps = epsilon;

        void** args = stackalloc void*[5];
        args[0] = &px;
        args[1] = &pw;
        args[2] = &py;
        args[3] = &d;
        args[4] = &eps;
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

        IntPtr fn = GetDequantGemvMoePtxKernel(CudaDequantGemvMoePtxKernels.SwiGluKernelName);
        using var _ = PushContext();
        IntPtr pg = gate.Handle;
        IntPtr pu = up.Handle;
        IntPtr po = output.Handle;
        int n = length;

        void** args = stackalloc void*[4];
        args[0] = &pg;
        args[1] = &pu;
        args[2] = &po;
        args[3] = &n;
        LaunchKernel(fn, Compute1DGrid(length, nameof(length)), 256u, args);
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

        IntPtr fn = GetDequantGemvMoePtxKernel(CudaDequantGemvMoePtxKernels.MoeAccumKernelName);
        using var _ = PushContext();
        IntPtr pd = dst.Handle;
        IntPtr pe = expertOut.Handle;
        float w = weight;
        int n = length;

        void** args = stackalloc void*[4];
        args[0] = &pd;
        args[1] = &pe;
        args[2] = &w;
        args[3] = &n;
        LaunchKernel(fn, Compute1DGrid(length, nameof(length)), 256u, args);
    }
}
