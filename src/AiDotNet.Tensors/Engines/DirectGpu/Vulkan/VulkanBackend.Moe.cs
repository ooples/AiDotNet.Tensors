// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;
using System.Linq;

namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

// The fused MoE kernels (IMoeKernelBackend): MoeKernelTemplate's kernels as GLSL compute shaders, built on first need.
public sealed unsafe partial class VulkanBackend : IMoeKernelBackend
{
    private static readonly Dictionary<string, string> s_moeShaders = BuildMoeShaders();

    private static Dictionary<string, string> BuildMoeShaders()
    {
        var shaders = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var name in MoeKernelTemplate.GetKernelNames()) shaders[name] = MoeKernelTemplate.GetGlslSource(name);
        return shaders;
    }

    // 0 not yet asked, 1 ready, 2 declined: the fp32-weight kernels, and separately the bf16-weight forward GEMMs
    // (MoeKernelTemplate.Bf16WeightSuffix). Each kernel is its own pipeline here, so one bf16 pipeline that fails to build
    // declines only the bf16-weight path; the fused MoE keeps running on fp32 weights.
    private int _moeReady, _moeBf16Ready;

    // The cp.async-staged forward GEMMs are CUDA-only.
    bool IMoeKernelBackend.MoeAsyncStagedGemm => false;

    bool IMoeKernelBackend.MoeBf16WeightGemm
        => ((IMoeKernelBackend)this).MoeKernelsReady
            && MoeKernelsBuilt(ref _moeBf16Ready, bf16Weights: true, "Vulkan bf16-weight MoE GEMMs");

    private static bool IsBf16WeightKernel(string name) => name.EndsWith(MoeKernelTemplate.Bf16WeightSuffix, StringComparison.Ordinal);

    // Builds (once) every MoE pipeline of one weight precision; the result is cached in state.
    private bool MoeKernelsBuilt(ref int state, bool bf16Weights, string what)
    {
        int cached = System.Threading.Volatile.Read(ref state);
        if (cached != 0) return cached == 1;
        lock (_tunedSlotsLock)
        {
            if (state == 0)
            {
                bool ok;
                try
                {
                    ok = MoeKernelTemplate.Kernels.Where(spec => IsBf16WeightKernel(spec.Name) == bf16Weights).All(spec =>
                        GetOrCreateGlslPipeline(s_moeShaders[spec.Name], spec.Buffers.Length,
                            (uint)(spec.Ints.Length * sizeof(uint))) is not null);
                    if (!ok) System.Diagnostics.Trace.TraceWarning($"{what} unavailable: a pipeline did not build.");
                }
                catch (Exception ex) when (PortableGroupedGemm.IsBuildFailure(ex))
                {
                    System.Diagnostics.Trace.TraceWarning($"{what} unavailable: {ex.Message}");
                    ok = false;
                }
                System.Threading.Volatile.Write(ref state, ok ? 1 : 2);
            }
            return state == 1;
        }
    }

    // The matrix-core GEMMs: VK_KHR_cooperative_matrix at the shapes the device reports (MatrixCoreMoeKernels), fp32
    // inputs where the device has an fp32 shape, fp16 inputs (opt-in reduced precision) where it has an fp16 one; built on
    // first need, as their own pipelines, so a device without them, or a pipeline that does not build, keeps the FMA
    // kernels. MatrixCorePolicy is read at each launch.
    bool IMoeKernelBackend.MoeTensorCoreGemm => MoeMatrixCorePrecision != MatrixCorePrecision.None;

    // 0 not yet asked, 1 asked (the dictionaries below hold what built).
    private int _moeMatrixCoreState;
    // Published whole (a new map per build, Volatile): a launch reads it without the lock while a build may run.
    private IReadOnlyDictionary<string, string> _moeMatrixCoreShaders = new Dictionary<string, string>(StringComparer.Ordinal);
    private MatrixCoreMoeKernels.CoopShape? _moeCoopFp32;
    private MatrixCoreMoeKernels.CoopShape? _moeCoopFp16;
    private VulkanGlslCompiler? _glslCompilerVulkan11;
    // Why a precision whose device shape exists has no kernels (tests tell a build failure from a missing shape).
    private string? _moeCoopFp32Failure, _moeCoopFp16Failure;

    /// <summary>Tests: why the matrix-core MoE GEMMs of this input precision did not build, or null.</summary>
    internal string? MoeCooperativeMatrixBuildFailure(bool fp16Inputs)
    {
        EnsureMoeMatrixCoreKernels();
        return fp16Inputs ? _moeCoopFp16Failure : _moeCoopFp32Failure;
    }

    /// <summary>The precision the matrix-core MoE GEMMs run at now (None: the FMA kernels).</summary>
    internal MatrixCorePrecision MoeMatrixCorePrecision
    {
        get
        {
            if (!MatrixCorePolicy.AllowFp32 || !((IMoeKernelBackend)this).MoeKernelsReady) return MatrixCorePrecision.None;
            EnsureMoeMatrixCoreKernels();
            return MatrixCorePolicy.Select(_moeCoopFp32 is not null, _moeCoopFp16 is not null);
        }
    }

    /// <summary>The cooperative-matrix shape the matrix-core MoE GEMMs were built at, per input precision.</summary>
    internal MatrixCoreMoeKernels.CoopShape? MoeCooperativeMatrixShape(bool fp16Inputs)
    {
        EnsureMoeMatrixCoreKernels();
        return fp16Inputs ? _moeCoopFp16 : _moeCoopFp32;
    }

    private void EnsureMoeMatrixCoreKernels()
    {
        if (System.Threading.Volatile.Read(ref _moeMatrixCoreState) != 0) return;
        lock (_tunedSlotsLock)
        {
            if (_moeMatrixCoreState != 0) return;
            if (_device.CooperativeMatrixEnabled && _device.ComputeSubgroupSize > 0)
            {
                _moeCoopFp32 = BuildMoeCoopKernels(fp16Inputs: false, out _moeCoopFp32Failure);
                if (_device.ShaderFloat16Enabled) _moeCoopFp16 = BuildMoeCoopKernels(fp16Inputs: true, out _moeCoopFp16Failure);
            }
            System.Threading.Volatile.Write(ref _moeMatrixCoreState, 1);
        }
    }

    // The six GEMMs at the device's best shape of this input precision, or null when it has none or one does not build.
    private MatrixCoreMoeKernels.CoopShape? BuildMoeCoopKernels(bool fp16Inputs, out string? failure)
    {
        failure = null;
        var shape = VulkanCooperativeMatrix.SelectShape(_device.CooperativeMatrixShapes, fp16Inputs, _device.ComputeSubgroupSize,
            _device.MaxSharedMemorySize);
        if (shape is not { } s) return null;
        var precision = fp16Inputs ? MatrixCorePrecision.Fp16 : MatrixCorePrecision.Fp32;
        try
        {
            _glslCompilerVulkan11 ??= new VulkanGlslCompiler(ShadercNativeBindings.shaderc_env_version_vulkan_1_1);
            var built = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (var (name, gemm, _) in MoeKernelTemplate.MatrixCoreGemms)
            {
                string source = MatrixCoreMoeKernels.GetVulkanSource(name, s);
                int buffers = MoeKernelTemplate.Operands(gemm).Buffers.Length;
                if (GetOrCreateGlslPipeline(source, buffers, (uint)(8 * sizeof(uint)), _glslCompilerVulkan11,
                        VulkanCooperativeMatrix.StageRequireFullSubgroups) is null)
                {
                    failure = $"Vulkan cooperative-matrix MoE GEMM '{name}' ({s}) did not build: "
                        + (_glslCompilerVulkan11.LastError ?? "the pipeline was not created");
                    System.Diagnostics.Trace.TraceWarning(failure);
                    return null;
                }
                built[MatrixCoreMoeKernels.KernelName(name, precision)] = source;
            }
            var published = new Dictionary<string, string>(
                System.Threading.Volatile.Read(ref _moeMatrixCoreShaders).Count + built.Count, StringComparer.Ordinal);
            foreach (var entry in System.Threading.Volatile.Read(ref _moeMatrixCoreShaders)) published[entry.Key] = entry.Value;
            foreach (var entry in built) published[entry.Key] = entry.Value;
            System.Threading.Volatile.Write(ref _moeMatrixCoreShaders, published);
            return s;
        }
        catch (Exception ex) when (PortableGroupedGemm.IsBuildFailure(ex))
        {
            failure = $"Vulkan cooperative-matrix MoE GEMMs ({s}) unavailable: {ex}";
            System.Diagnostics.Trace.TraceWarning(failure);
            return null;
        }
    }

    bool IMoeKernelBackend.MoeKernelsReady => MoeKernelsBuilt(ref _moeReady, bf16Weights: false, "Vulkan fused MoE kernels");

    // The fused MoE GEMMs run the portable kernels here.
    bool IMoeKernelBackend.TryLaunchMoeGemm(string gemm, in MoeShape s, IGpuBuffer[] buffers) => false;

    void IMoeKernelBackend.LaunchMoeKernel(string kernelName, int groups, IGpuBuffer[] buffers, int[] ints)
    {
        var push = new uint[ints.Length];
        for (int i = 0; i < ints.Length; i++) push[i] = unchecked((uint)ints[i]);
        string resolved = MatrixCoreMoeKernels.ResolveLaunch(kernelName, MoeMatrixCorePrecision);
        string shader = System.Threading.Volatile.Read(ref _moeMatrixCoreShaders).TryGetValue(resolved, out var matrixCore)
            ? matrixCore
            : s_moeShaders[resolved];
        if (!TryDispatchConvPoolGlsl(shader, push, groups * MoeKernelTemplate.GroupSize, buffers))
            throw new InvalidOperationException($"Vulkan could not dispatch the fused MoE kernel '{kernelName}'.");
    }
}
