// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL
{
    // The pre-activated convolution (inference batch norm and ReLU applied as the column matrix is read from the input,
    // never written on their own) and the two-input row concatenation, through PreActivatedConvKernelTemplate's kernels,
    // compiled on first need (#1749).
    public sealed partial class OpenClBackend : IConvPreActivationBackend, IRowConcatBackend
    {
        // 0 not yet asked, 1 ready, 2 declined.
        private int _preActivatedConvReady;

        private bool PreActivatedConvReady
        {
            get
            {
                int cached = System.Threading.Volatile.Read(ref _preActivatedConvReady);
                if (cached != 0) return cached == 1;
                lock (_tunedSlotsLock)
                {
                    if (_preActivatedConvReady == 0)
                        System.Threading.Volatile.Write(ref _preActivatedConvReady, CompilePreActivatedConvModule() ? 1 : 2);
                    return _preActivatedConvReady == 1;
                }
            }
        }

        // The module, built once, and both kernels able to run 256 work-items in one group; otherwise the engine's base
        // path serves, and the trace says why.
        private bool CompilePreActivatedConvModule()
        {
            var context = _context;
            if (context is null) return false;
            try
            {
                var program = CompileOrLoadCached(PreActivatedConvKernelTemplate.GetModuleSource(WinogradKernelDialect.OpenCl),
                    OpenClBuildOptions.SafeMathFlags, "pre-activated convolution kernels");
                var built = new System.Collections.Generic.List<(string, DirectOpenClKernel)>();
                try
                {
                    foreach (var name in PreActivatedConvKernelTemplate.GetKernelNames())
                        built.Add((name, new DirectOpenClKernel(context, program, name)));
                }
                catch
                {
                    foreach (var (_, kernel) in built) kernel.Dispose();
                    program.Dispose();
                    throw;
                }
                _programs.Add(program);
                foreach (var (name, kernel) in built) _kernelCache[name] = kernel;
                foreach (var name in PreActivatedConvKernelTemplate.GetKernelNames())
                {
                    int size = KernelWorkGroupSize(name);
                    // Zero: the driver does not answer for the kernel, so the device's limit decides.
                    if (size == 0) size = (int)Math.Min(_maxWorkGroupSize, (ulong)int.MaxValue);
                    if (size < PreActivatedConvKernelTemplate.GroupSize)
                    {
                        System.Diagnostics.Trace.TraceWarning(
                            $"OpenCL pre-activated convolution kernels unavailable: '{name}' runs at most {size} work-items.");
                        return false;
                    }
                }
                return true;
            }
            catch (Exception ex)
            {
                System.Diagnostics.Trace.TraceWarning($"OpenCL pre-activated convolution kernels unavailable: {ex.Message}");
                return false;
            }
        }

        private void LaunchPreActivatedConv(string kernelName, int groups, IGpuBuffer[] buffers, int[] ints)
        {
            var kernel = _kernelCache[kernelName];
            uint arg = 0;
            foreach (var b in buffers) kernel.SetArg(arg++, BufferHandle(b));
            foreach (int v in ints) kernel.SetArg(arg++, v);
            kernel.Execute1D(groups * PreActivatedConvKernelTemplate.GroupSize, PreActivatedConvKernelTemplate.GroupSize);
        }

        // Where the convolution slot runs im2col + GEMM for the shape (PortablePreActivatedConv.ResolvesToIm2ColGemm).
        private bool PreActivatedRouteAdmits(in TunedConv2DArgs a)
            => PortablePreActivatedConv.ResolvesToIm2ColGemm(Conv2DForwardSlot, a, "opencl.conv2d.im2col_gemm");

        // The GEMM from the pre-activated columns, then the bias and ReLU (as the im2col + GEMM route).
        private void PreActivatedColumnsConvolution(in TunedConv2DArgs a, IGpuBuffer col)
        {
            if (!Conv2DColumnsGemm(a, col)) ConvEpiloguePasses(a);
        }

        /// <inheritdoc/>
        bool IConvPreActivationBackend.TryConv2DPreActivatedBiasActivation(IGpuBuffer input, IGpuBuffer scale,
            IGpuBuffer shift, IGpuBuffer kernel, IGpuBuffer? bias, IGpuBuffer output,
            int batch, int inChannels, int inHeight, int inWidth,
            int outChannels, int outHeight, int outWidth,
            int kernelH, int kernelW,
            int strideH, int strideW, int padH, int padW,
            int dilationH, int dilationW, FusedActivationType activation)
            => PreActivatedConvReady
               && PortablePreActivatedConv.TryForward(this, LaunchPreActivatedConv, PreActivatedRouteAdmits,
                PreActivatedColumnsConvolution, input,
                   scale, shift, kernel, bias, output, batch, inChannels, inHeight, inWidth, outChannels, outHeight,
                   outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW, activation);

        /// <inheritdoc/>
        bool IRowConcatBackend.TryConcatRows2(IGpuBuffer a, int colsA, IGpuBuffer b, int colsB, IGpuBuffer destination,
            int rows)
            => PreActivatedConvReady
               && PortablePreActivatedConv.TryConcatRows2(LaunchPreActivatedConv, a, colsA, b, colsB, destination, rows);
    }
}
