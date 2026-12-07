#if NET7_0_OR_GREATER
// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

// The fused MoE kernels (IMoeKernelBackend) on WebGPU: the WGSL restatement of MoeKernelTemplate (WebGpuMoeKernels),
// every pipeline built on first need.
public sealed partial class WebGpuBackend : IMoeKernelBackend
{
    private const string MoeModulePrefix = "Moe_";
    // 0 not yet asked, 1 ready, 2 declined.
    private int _moeReady;

    // The bf16-weight forward GEMMs (MoeKernelTemplate.Bf16WeightSuffix) are in the same module as every other MoE kernel.
    // The cp.async-staged forward GEMMs are CUDA-only.
    bool IMoeKernelBackend.MoeAsyncStagedGemm => false;

    bool IMoeKernelBackend.MoeBf16WeightGemm => ((IMoeKernelBackend)this).MoeKernelsReady;

    // The matrix-core GEMMs: Dawn's chromium-experimental-subgroup-matrix at the configurations the adapter reports
    // (WebGpuMatrixCoreMoeKernels), f32 inputs where it has an f32 configuration, f16 inputs (opt-in reduced precision)
    // where it has an f16 one and shader-f16; built on first need, so an adapter without them, or a pipeline that does not
    // build, keeps the FMA kernels. MatrixCorePolicy is read at each launch.
    bool IMoeKernelBackend.MoeTensorCoreGemm => MoeMatrixCorePrecision != MatrixCorePrecision.None;

    // Default maxComputeWorkgroupStorageSize: the device is created without raising it.
    private const int MoeMatrixCoreWorkgroupBytes = 16384;
    // 0 not yet asked, 1 asked (the dictionary below holds what built).
    private int _moeMatrixCoreState;
    private readonly System.Collections.Concurrent.ConcurrentDictionary<string, (string Module, string Source)> _moeMatrixCorePipelines =
        new(StringComparer.Ordinal);
    private WebGpuSubgroupMatrixShape? _moeSubgroupMatrixFp32;
    private WebGpuSubgroupMatrixShape? _moeSubgroupMatrixFp16;

    /// <summary>The precision the matrix-core MoE GEMMs run at now (None: the FMA kernels).</summary>
    internal MatrixCorePrecision MoeMatrixCorePrecision
    {
        get
        {
            if (!MatrixCorePolicy.AllowFp32 || !((IMoeKernelBackend)this).MoeKernelsReady) return MatrixCorePrecision.None;
            EnsureMoeMatrixCoreKernels();
            return MatrixCorePolicy.Select(_moeSubgroupMatrixFp32 is not null, _moeSubgroupMatrixFp16 is not null);
        }
    }

    /// <summary>The subgroup-matrix configuration the matrix-core MoE GEMMs were built at, per input precision.</summary>
    internal WebGpuSubgroupMatrixShape? MoeSubgroupMatrixShape(bool fp16Inputs)
    {
        EnsureMoeMatrixCoreKernels();
        return fp16Inputs ? _moeSubgroupMatrixFp16 : _moeSubgroupMatrixFp32;
    }

    /// <summary>The adapter's subgroup-matrix configurations, as reported (empty without the feature).</summary>
    internal static (int MaxSubgroupSize, bool ShaderF16, System.Collections.Generic.List<(string Component, string Result, int M, int N, int K)> Configs)
        SubgroupMatrixConfigs()
    {
        var configs = new System.Collections.Generic.List<(string, string, int, int, int)>();
        try
        {
            using var doc = System.Text.Json.JsonDocument.Parse(WebGpuNativeBindings.GetSubgroupMatrixConfigsJson());
            var root = doc.RootElement;
            int maxSize = root.TryGetProperty("subgroupMaxSize", out var max) && max.ValueKind == System.Text.Json.JsonValueKind.Number
                ? max.GetInt32() : 0;
            bool f16 = root.TryGetProperty("shaderF16", out var sf) && sf.ValueKind == System.Text.Json.JsonValueKind.True;
            if (root.TryGetProperty("configs", out var list) && list.ValueKind == System.Text.Json.JsonValueKind.Array)
                foreach (var c in list.EnumerateArray())
                    configs.Add((c.GetProperty("componentType").GetString() ?? "", c.GetProperty("resultComponentType").GetString() ?? "",
                        c.GetProperty("M").GetInt32(), c.GetProperty("N").GetInt32(), c.GetProperty("K").GetInt32()));
            return (maxSize, f16, configs);
        }
        catch (Exception ex) when (ex is System.Text.Json.JsonException or InvalidOperationException or KeyNotFoundException
            or FormatException or NotSupportedException)
        {
            // An unexpected answer: no subgroup matrices (not the entries parsed before the bad one, whose metadata the
            // response no longer vouches for). A host without the export answers "{}" (GetSubgroupMatrixConfigsJson).
            return (0, false, new System.Collections.Generic.List<(string, string, int, int, int)>());
        }
    }

    /// <summary>
    /// The configuration the MoE GEMMs tile with at <paramref name="fp16Inputs"/>: f32 result, f16 (with shader-f16) or
    /// f32 components, usable by the 64 x 64 tile within the default workgroup storage; 16 x 16 x 16 when reported, else
    /// the largest. The adapter's largest subgroup size sizes the accumulator array (128 when it does not say).
    /// </summary>
    internal static WebGpuSubgroupMatrixShape? SelectSubgroupMatrixShape(
        System.Collections.Generic.IEnumerable<(string Component, string Result, int M, int N, int K)> configs,
        bool fp16Inputs, bool shaderF16, int maxSubgroupSize)
    {
        if (fp16Inputs && !shaderF16) return null;
        int subgroup = maxSubgroupSize > 0 ? maxSubgroupSize : 128;
        WebGpuSubgroupMatrixShape? best = null;
        int bestScore = -1;
        foreach (var c in configs)
        {
            if (c.Component != (fp16Inputs ? "f16" : "f32") || c.Result != "f32") continue;
            var candidate = new WebGpuSubgroupMatrixShape(c.M, c.N, c.K, fp16Inputs, subgroup);
            if (!candidate.Usable || candidate.WorkgroupBytes > MoeMatrixCoreWorkgroupBytes) continue;
            int score = c.M == 16 && c.N == 16 && c.K == 16 ? int.MaxValue : c.M * c.N * c.K;
            if (score > bestScore)
            {
                best = candidate;
                bestScore = score;
            }
        }
        return best;
    }

    private void EnsureMoeMatrixCoreKernels()
    {
        if (System.Threading.Volatile.Read(ref _moeMatrixCoreState) != 0) return;
        lock (_tunedSlotsLock)
        {
            if (_moeMatrixCoreState != 0) return;
            var (maxSubgroup, shaderF16, configs) = SubgroupMatrixConfigs();
            if (configs.Count > 0)
            {
                _moeSubgroupMatrixFp32 = BuildMoeSubgroupMatrixKernels(SelectSubgroupMatrixShape(configs, false, shaderF16, maxSubgroup));
                _moeSubgroupMatrixFp16 = BuildMoeSubgroupMatrixKernels(SelectSubgroupMatrixShape(configs, true, shaderF16, maxSubgroup));
            }
            System.Threading.Volatile.Write(ref _moeMatrixCoreState, 1);
        }
    }

    // The six GEMMs at this configuration: the majorness template argument first, then the older col_major-bool spelling
    // of Dawn builds that predate it; null when neither builds.
    private WebGpuSubgroupMatrixShape? BuildMoeSubgroupMatrixKernels(WebGpuSubgroupMatrixShape? shape)
    {
        if (shape is not { } s) return null;
        var precision = s.Fp16Inputs ? MatrixCorePrecision.Fp16 : MatrixCorePrecision.Fp32;
        foreach (bool legacy in new[] { false, true })
        {
            var built = new System.Collections.Generic.Dictionary<string, (string, string)>(StringComparer.Ordinal);
            try
            {
                foreach (var (name, _, _) in MoeKernelTemplate.MatrixCoreGemms)
                {
                    string entry = MatrixCoreMoeKernels.KernelName(name, precision);
                    string module = MoeModulePrefix + "mc_" + entry + (legacy ? "_legacy" : "");
                    string source = WebGpuMatrixCoreMoeKernels.Source(name, s, entry, legacy);
                    GetOrCreatePipelineAsync(module, source, entry).GetAwaiter().GetResult();
                    built[entry] = (module, source);
                }
            }
            catch (Exception ex) when (PortableGroupedGemm.IsBuildFailure(ex))
            {
                System.Diagnostics.Trace.TraceWarning(
                    $"WebGPU subgroup-matrix MoE GEMMs ({s}, {(legacy ? "col_major" : "majorness")} spelling) unavailable: {ex.Message}");
                continue;
            }
            foreach (var entry in built) _moeMatrixCorePipelines[entry.Key] = entry.Value;
            return s;
        }
        return null;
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
                    bool ok = IsAvailable;
                    if (ok)
                    {
                        try
                        {
                            foreach (var name in MoeKernelTemplate.GetKernelNames())
                                GetOrCreatePipelineAsync(MoeModulePrefix + name, WebGpuMoeKernels.SourceFor(name), name)
                                    .GetAwaiter().GetResult();
                        }
                        catch (Exception ex) when (PortableGroupedGemm.IsBuildFailure(ex))
                        {
                            System.Diagnostics.Trace.TraceWarning($"WebGPU fused MoE kernels unavailable: {ex.Message}");
                            ok = false;
                        }
                    }
                    System.Threading.Volatile.Write(ref _moeReady, ok ? 1 : 2);
                }
                return _moeReady == 1;
            }
        }
    }

    // The fused MoE GEMMs run the portable kernels here.
    bool IMoeKernelBackend.TryLaunchMoeGemm(string gemm, in MoeShape s, IGpuBuffer[] buffers) => false;

    void IMoeKernelBackend.LaunchMoeKernel(string kernelName, int groups, IGpuBuffer[] buffers, int[] ints)
    {
        var uniforms = new float[WebGpuMoeKernels.UniformWords];
        for (int i = 0; i < ints.Length; i++) uniforms[i] = BitConverter.Int32BitsToSingle(ints[i]);
        string resolved = MatrixCoreMoeKernels.ResolveLaunch(kernelName, MoeMatrixCorePrecision);
        if (_moeMatrixCorePipelines.TryGetValue(resolved, out var matrixCore))
            DispatchNBufferAsync(matrixCore.Module, matrixCore.Source, resolved,
                buffers, uniforms, groups * MoeKernelTemplate.GroupSize).GetAwaiter().GetResult();
        else
            DispatchNBufferAsync(MoeModulePrefix + resolved, WebGpuMoeKernels.SourceFor(resolved), resolved,
                buffers, uniforms, groups * MoeKernelTemplate.GroupSize).GetAwaiter().GetResult();
    }
}
#endif
