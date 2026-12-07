// Copyright (c) CrowdTrainer LLC. All rights reserved.
// NOTE: validated only on a Metal runner -- the dev box has no Apple GPU. The template emits the same bodies as the
// OpenCL and Vulkan instances, whose MoeFusedPortTests run on a real device; MetalShaderCompilationTests compiles it.
using System;
using static AiDotNet.Tensors.Engines.DirectGpu.Metal.MetalNativeBindings;

namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

// The fused MoE kernels (IMoeKernelBackend): MoeKernelTemplate's Metal library, compiled on first need.
public sealed partial class MetalBackend : IMoeKernelBackend
{
    private const string MoeLibraryName = "Moe";
    private IntPtr _moeLibrary;
    // 0 not yet asked, 1 ready, 2 declined.
    private int _moeReady;

    // The bf16-weight forward GEMMs (MoeKernelTemplate.Bf16WeightSuffix) are in the same module as every other MoE kernel.
    // The cp.async-staged forward GEMMs are CUDA-only.
    bool IMoeKernelBackend.MoeAsyncStagedGemm => false;

    bool IMoeKernelBackend.MoeBf16WeightGemm => ((IMoeKernelBackend)this).MoeKernelsReady;

    // The matrix-core GEMMs: simdgroup_matrix (simdgroup_float8x8 products, fp32 accumulate; simdgroup_half8x8 inputs
    // when reduced precision is opted into) on Apple7+ and Mac2 GPUs, in their own library, built on first need, so a
    // device that cannot build them keeps the FMA kernels. MatrixCorePolicy is read at each launch: the fp32 variants run
    // by default (fp32 products, as the FMA kernels').
    bool IMoeKernelBackend.MoeTensorCoreGemm => MoeMatrixCorePrecision != MatrixCorePrecision.None;

    private const string MoeMatrixCoreLibraryName = "MoeMatrixCore";
    private IntPtr _moeMatrixCoreLibrary;
    // 0 not yet asked, 1 built, 2 declined.
    private int _moeMatrixCoreState;

    /// <summary>Whether the GPU has SIMD-group matrices (Apple7+ or Mac2 family).</summary>
    internal bool SupportsSimdgroupMatrix =>
        _device is not null && (_device.SupportsApple7 || _device.SupportsGPUFamily(MTLGPUFamily.Mac2));

    /// <summary>The precision the matrix-core MoE GEMMs run at now (None: the FMA kernels).</summary>
    internal MatrixCorePrecision MoeMatrixCorePrecision
    {
        get
        {
            if (!MatrixCorePolicy.AllowFp32 || !((IMoeKernelBackend)this).MoeKernelsReady) return MatrixCorePrecision.None;
            bool built = MoeMatrixCoreBuilt;
            return MatrixCorePolicy.Select(built, built);
        }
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
                    bool ok = false;
                    if (SupportsSimdgroupMatrix
                        && (_device?.MaxThreadgroupMemoryLength ?? 0) >= (ulong)(MatrixCoreMoeKernels.MetalSharedFloats * sizeof(float)))
                    {
                        try
                        {
                            _moeMatrixCoreLibrary = _shaderLibrary.CompileLibrary(MoeMatrixCoreLibraryName,
                                MatrixCoreMoeKernels.GetMetalSource());
                            ok = _moeMatrixCoreLibrary != IntPtr.Zero;
                            // 256 threads per group, and SIMD-groups of 32 (the kernels own their blocks by lid / 32).
                            if (ok)
                                foreach (var name in MatrixCoreMoeKernels.GetMetalKernelNames())
                                {
                                    var pipeline = GetPipeline(MoeMatrixCoreLibraryName, _moeMatrixCoreLibrary, name);
                                    ok &= pipeline.MaxTotalThreadsPerThreadgroup >= MoeKernelTemplate.GroupSize
                                          && pipeline.ThreadExecutionWidth == 32;
                                }
                        }
                        catch (Exception ex) when (PortableGroupedGemm.IsBuildFailure(ex))
                        {
                            System.Diagnostics.Trace.TraceWarning($"Metal matrix-core MoE GEMMs unavailable: {ex.Message}");
                            ok = false;
                        }
                    }
                    System.Threading.Volatile.Write(ref _moeMatrixCoreState, ok ? 1 : 2);
                }
                return _moeMatrixCoreState == 1;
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
                if (_moeReady == 0)
                {
                    bool ok;
                    try
                    {
                        _moeLibrary = _shaderLibrary.CompileLibrary(MoeLibraryName,
                            MoeKernelTemplate.GetModuleSource(WinogradKernelDialect.Metal));
                        ok = _moeLibrary != IntPtr.Zero;
                        if (ok)
                            foreach (var name in MoeKernelTemplate.GetKernelNames())
                                ok &= GetPipeline(MoeLibraryName, _moeLibrary, name).MaxTotalThreadsPerThreadgroup
                                      >= MoeKernelTemplate.GroupSize;
                    }
                    catch (Exception ex) when (PortableGroupedGemm.IsBuildFailure(ex))
                    {
                        System.Diagnostics.Trace.TraceWarning($"Metal fused MoE kernels unavailable: {ex.Message}");
                        ok = false;
                    }
                    System.Threading.Volatile.Write(ref _moeReady, ok ? 1 : 2);
                }
                return _moeReady == 1;
            }
        }
    }

    private static readonly string[] s_moeMatrixCoreKernels = MatrixCoreMoeKernels.GetMetalKernelNames();

    private static bool IsMatrixCoreKernel(string name) => Array.IndexOf(s_moeMatrixCoreKernels, name) >= 0;

    // The fused MoE GEMMs run the portable kernels here.
    bool IMoeKernelBackend.TryLaunchMoeGemm(string gemm, in MoeShape s, IGpuBuffer[] buffers) => false;

    void IMoeKernelBackend.LaunchMoeKernel(string kernelName, int groups, IGpuBuffer[] buffers, int[] ints)
    {
        string resolved = MatrixCoreMoeKernels.ResolveLaunch(kernelName, MoeMatrixCorePrecision);
        var pipeline = IsMatrixCoreKernel(resolved)
            ? GetPipeline(MoeMatrixCoreLibraryName, _moeMatrixCoreLibrary, resolved)
            : GetPipeline(MoeLibraryName, _moeLibrary, resolved);
        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        for (int i = 0; i < buffers.Length; i++) encoder.SetBuffer((MetalGpuBuffer)buffers[i], i);
        for (int i = 0; i < ints.Length; i++) encoder.SetBytes((uint)ints[i], (uint)(buffers.Length + i));
        encoder.DispatchThreadgroups(new MTLSize((ulong)groups, 1, 1), new MTLSize((ulong)MoeKernelTemplate.GroupSize, 1, 1));
    }
}
