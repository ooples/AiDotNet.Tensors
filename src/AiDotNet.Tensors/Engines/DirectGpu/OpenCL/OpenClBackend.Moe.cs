// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL
{
    // The fused MoE kernels (IMoeKernelBackend): MoeKernelTemplate's OpenCL C module, compiled on first need.
    public sealed partial class OpenClBackend : IMoeKernelBackend
    {
        // 0 not yet asked, 1 ready, 2 declined.
        private int _moeReady;

        // The bf16-weight forward GEMMs (MoeKernelTemplate.Bf16WeightSuffix) are in the same module as every other MoE kernel.
        // The cp.async-staged forward GEMMs are CUDA-only.
        bool IMoeKernelBackend.MoeAsyncStagedGemm => false;

        bool IMoeKernelBackend.MoeBf16WeightGemm => ((IMoeKernelBackend)this).MoeKernelsReady;

        // The matrix-core GEMMs: cl_intel_subgroup_matrix_multiply_accumulate (fp16 inputs, fp32 accumulate), built on
        // first need where the device has the extension. They are reduced precision, so they run only when it is opted
        // into (MatrixCorePolicy); otherwise, and on every other device, the fp32 FMA kernels run.
        bool IMoeKernelBackend.MoeTensorCoreGemm => MoeMatrixCorePrecision != MatrixCorePrecision.None;

        // 0 not yet asked, 1 built, 2 declined.
        private int _moeMatrixCoreState;
        private int _moeMatrixCoreSubGroup;

        /// <summary>The precision the matrix-core MoE GEMMs run at now (None: the FMA kernels). Read at each launch.</summary>
        internal MatrixCorePrecision MoeMatrixCorePrecision =>
            // Select reads both switches from one snapshot; OpenCL's matrix GEMMs are fp16-input only, so Select gives
            // None unless reduced precision is on.
            ((IMoeKernelBackend)this).MoeKernelsReady
                ? MatrixCorePolicy.Select(fp32Built: false, fp16Built: MoeMatrixCoreBuilt)
                : MatrixCorePrecision.None;

        /// <summary>Whether the device has cl_khr_fp16.</summary>
        internal bool DeviceSupportsFp16 => _context?.SupportsFp16 ?? false;

        /// <summary>The sub-group size the matrix-core MoE GEMMs were built at (0: not built).</summary>
        internal int MoeMatrixCoreSubGroupSize => System.Threading.Volatile.Read(ref _moeMatrixCoreState) == 1 ? _moeMatrixCoreSubGroup : 0;

        /// <summary>
        /// The sub-group size the Intel sub-group matrix multiply-accumulate runs at on this device (it needs the
        /// extension, required sub-group sizes and fp16), or 0 where the device has none.
        /// </summary>
        internal int IntelMatrixSubGroupSize()
        {
            var context = _context;
            if (context is null) return 0;
            string ext = context.Extensions;
            if (!ext.Contains(MatrixCoreMoeKernels.IntelMatrixExtension) || !ext.Contains("cl_intel_required_subgroup_size")
                || !ext.Contains("cl_khr_fp16"))
                return 0;
            return MatrixCoreMoeKernels.IntelSubGroupSize(DeviceSubGroupSizes(context.Device));
        }

        private static System.Collections.Generic.List<int> DeviceSubGroupSizes(IntPtr device)
        {
            var sizes = new System.Collections.Generic.List<int>();
            if (OpenClNativeBindings.GetDeviceInfo(device, MatrixCoreMoeKernels.ClDeviceSubGroupSizesIntel, UIntPtr.Zero,
                    IntPtr.Zero, out var bytes) != OpenClNativeBindings.CL_SUCCESS || bytes == UIntPtr.Zero)
                return sizes;
            int count = (int)(bytes.ToUInt64() / (ulong)IntPtr.Size);
            foreach (var v in OpenClNativeBindings.GetDeviceInfoSizeTArray(device, MatrixCoreMoeKernels.ClDeviceSubGroupSizesIntel, count))
                sizes.Add((int)v.ToUInt64());
            return sizes;
        }

        private bool MoeMatrixCoreBuilt
        {
            get
            {
                int cached = System.Threading.Volatile.Read(ref _moeMatrixCoreState);
                if (cached != 0) return cached == 1;
                lock (_tunedSlotsLock)
                {
                    if (_moeMatrixCoreState == 0)
                    {
                        int sg = IntelMatrixSubGroupSize();
                        if (sg == 0 || !BuildMoeMatrixCoreKernels(sg, emulate: false))
                            System.Threading.Volatile.Write(ref _moeMatrixCoreState, 2);
                    }
                    return _moeMatrixCoreState == 1;
                }
            }
        }

        /// <summary>
        /// Builds the matrix-core MoE GEMMs at sub-group size <paramref name="subGroupSize"/> and, when they build, makes
        /// them the ones the backend runs. <paramref name="emulate"/> builds them over an emulation of the Intel function
        /// (tests: it runs the kernels' tiling, staging, operand packing and epilogue on any device with fp16).
        /// </summary>
        internal bool BuildMoeMatrixCoreKernels(int subGroupSize, bool emulate)
        {
            var context = _context;
            if (context is null) return false;
            lock (_tunedSlotsLock)
            {
                try
                {
                    var program = CompileOrLoadCached(MatrixCoreMoeKernels.GetIntelOpenClSource(subGroupSize, emulate),
                        OpenClBuildOptions.SafeMathFlags, "matrix-core MoE GEMMs");
                    var built = new System.Collections.Generic.List<(string, DirectOpenClKernel)>();
                    try
                    {
                        foreach (var name in MatrixCoreMoeKernels.GetIntelOpenClKernelNames())
                            built.Add((name, new DirectOpenClKernel(context, program, name)));
                    }
                    catch
                    {
                        foreach (var (_, kernel) in built) kernel.Dispose();
                        program.Dispose();
                        throw;
                    }
                    // The limits are checked on the new handles before anything is registered, so a declined build
                    // releases its program and kernels at once instead of holding them unused until disposal. A failed
                    // query (0) falls back to the device's work-group limit, as the fused MoE build does.
                    foreach (var (name, kernel) in built)
                    {
                        var reported = OpenClNativeBindings.GetKernelWorkGroupInfoSizeT(kernel.Handle, context.Device,
                            OpenClNativeBindings.CL_KERNEL_WORK_GROUP_SIZE);
                        int size = reported == UIntPtr.Zero ? 0 : (int)Math.Min(reported.ToUInt64(), (ulong)int.MaxValue);
                        if (size == 0) size = (int)Math.Min(_maxWorkGroupSize, (ulong)int.MaxValue);
                        if (size < MoeKernelTemplate.GroupSize)
                        {
                            System.Diagnostics.Trace.TraceWarning($"OpenCL matrix-core MoE GEMMs unavailable: '{name}' runs at most {size} work-items.");
                            foreach (var (_, k) in built) k.Dispose();
                            program.Dispose();
                            System.Threading.Volatile.Write(ref _moeMatrixCoreState, 2);
                            return false;
                        }
                    }
                    _programs.Add(program);
                    foreach (var (name, kernel) in built) _kernelCache[name] = kernel;
                    _moeMatrixCoreSubGroup = subGroupSize;
                    System.Threading.Volatile.Write(ref _moeMatrixCoreState, 1);
                    return true;
                }
                catch (Exception ex) when (PortableGroupedGemm.IsBuildFailure(ex))
                {
                    System.Diagnostics.Trace.TraceWarning($"OpenCL matrix-core MoE GEMMs unavailable: {ex.Message}");
                    System.Threading.Volatile.Write(ref _moeMatrixCoreState, 2);
                    return false;
                }
            }
        }

        bool IMoeKernelBackend.MoeKernelsReady
        {
            get
            {
                int cached = System.Threading.Volatile.Read(ref _moeReady);
                if (cached != 0) return cached == 1;
                lock (_tunedSlotsLock)
                {
                    if (_moeReady == 0) System.Threading.Volatile.Write(ref _moeReady, CompileMoeModule() ? 1 : 2);
                    return _moeReady == 1;
                }
            }
        }

        private bool CompileMoeModule()
        {
            var context = _context;
            if (context is null) return false;
            try
            {
                var program = CompileOrLoadCached(MoeKernelTemplate.GetModuleSource(WinogradKernelDialect.OpenCl),
                    OpenClBuildOptions.SafeMathFlags, "fused MoE kernels");
                var built = new System.Collections.Generic.List<(string, DirectOpenClKernel)>();
                try
                {
                    foreach (var name in MoeKernelTemplate.GetKernelNames())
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
                foreach (var name in MoeKernelTemplate.GetKernelNames())
                {
                    int size = KernelWorkGroupSize(name);
                    if (size == 0) size = (int)Math.Min(_maxWorkGroupSize, (ulong)int.MaxValue);
                    if (size < MoeKernelTemplate.GroupSize)
                    {
                        System.Diagnostics.Trace.TraceWarning($"OpenCL fused MoE kernels unavailable: '{name}' runs at most {size} work-items.");
                        return false;
                    }
                }
                return true;
            }
            catch (Exception ex) when (PortableGroupedGemm.IsBuildFailure(ex))
            {
                System.Diagnostics.Trace.TraceWarning($"OpenCL fused MoE kernels unavailable: {ex.Message}");
                return false;
            }
        }

        // The fused MoE GEMMs run the portable kernels here.
        bool IMoeKernelBackend.TryLaunchMoeGemm(string gemm, in MoeShape s, IGpuBuffer[] buffers) => false;

        void IMoeKernelBackend.LaunchMoeKernel(string kernelName, int groups, IGpuBuffer[] buffers, int[] ints)
        {
            var kernel = _kernelCache[MatrixCoreMoeKernels.ResolveLaunch(kernelName, MoeMatrixCorePrecision)];
            uint arg = 0;
            foreach (var b in buffers) kernel.SetArg(arg++, BufferHandle(b));
            foreach (int v in ints) kernel.SetArg(arg++, v);
            kernel.Execute1D(groups * MoeKernelTemplate.GroupSize, MoeKernelTemplate.GroupSize);
        }
    }
}
