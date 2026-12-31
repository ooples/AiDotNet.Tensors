// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

/// <summary>One hiprtc module as the backend compiles it: the source after <see cref="HipKernelSourceCompatibility.Prepare"/>.</summary>
internal sealed class HipKernelSourceEntry
{
    internal HipKernelSourceEntry(string module, string source, IReadOnlyList<string> kernelNames, bool useFastMath)
    {
        Module = module;
        Source = source;
        KernelNames = kernelNames;
        UseFastMath = useFastMath;
    }

    /// <summary>The module name the backend passes to hiprtc.</summary>
    internal string Module { get; }

    /// <summary>The exact text hiprtc receives.</summary>
    internal string Source { get; }

    /// <summary>The kernels the backend looks up in the module.</summary>
    internal IReadOnlyList<string> KernelNames { get; }

    /// <summary>Whether the backend compiles the module with -ffast-math.</summary>
    internal bool UseFastMath { get; }
}

// Every hiprtc module the backend compiles, with the source built by the same calls the compile sites make. No AMD GPU
// is needed: scripts/ci/check-hip-kernels-offline.py dumps this catalog (tools/HipSourceDump) and compiles each entry
// with clang for every gate target, so runtime-assembled sources are covered too (#1747 step B).
// HipMatrixCoreTests.Catalog_ListsEveryModuleTheBackendCompiles fails when a compile site names a module not listed here.
public sealed partial class HipBackend
{
    // hipRTC does not predefine NAN / INFINITY (NVRTC's math headers do); the torch-parity module needs both.
    private const string HipMathMacros =
        "#ifndef NAN\n#define NAN __builtin_nanf(\"\")\n#endif\n#ifndef INFINITY\n#define INFINITY __builtin_inff()\n#endif\n";

    /// <summary>
    /// Every module the backend compiles for <paramref name="architectureTarget"/> (a gfx name such as gfx942), in
    /// compile order. Modules whose source depends on the device (the CLBlast GEMM) are built for that target's database
    /// entry. Runtime IR codegen (HipBackend.Codegen) is per fused graph and is not listed.
    /// </summary>
    internal static IReadOnlyList<HipKernelSourceEntry> EnumerateKernelSources(string architectureTarget)
    {
        if (string.IsNullOrWhiteSpace(architectureTarget))
            throw new ArgumentException("A gfx target is required.", nameof(architectureTarget));

        var list = new List<HipKernelSourceEntry>();
        void Add(string module, string source, IEnumerable<string> names, bool fastMath = true) =>
            list.Add(new HipKernelSourceEntry(module, HipKernelSourceCompatibility.Prepare(source), names.ToArray(), fastMath));

        // CompileKernels (HipBackend.cs), in order.
        Add("gemm_portable", HipMfmaKernel.GetPortableSource(), HipMfmaKernel.GetPortableKernelNames());
        Add("mfma_gemm", HipMfmaKernel.GetMfmaSource(), HipMfmaKernel.GetMfmaKernelNames());
        Add("activation", HipActivationKernels.GetSource(), HipActivationKernels.GetKernelNames(), fastMath: false);
        Add("neural_net", HipNeuralNetKernels.GetSource(), HipNeuralNetKernels.GetKernelNames());
        Add("batch_execution", BatchExecutionCudaKernels.GetSource(), BatchExecutionCudaKernels.GetKernelNames(), fastMath: false);
        Add("torch_parity", HipMathMacros + CUDA.Kernels.CudaTorchParityElementwiseKernels.GetSource(),
            CUDA.Kernels.CudaTorchParityElementwiseKernels.GetKernelNames(), fastMath: false);
        Add("torch_model_ops", TorchModelOpsKernels.CudaPrelude + TorchModelOpsKernels.Source, TorchModelOpsKernels.KernelNames,
            fastMath: false);
        Add("categorical", HipCategoricalKernels.GetSource(), HipCategoricalKernels.GetKernelNames(), fastMath: false);
        Add("convolution", HipConvolutionKernels.GetSource(), HipConvolutionKernels.GetKernelNames());
        Add("fused_convolution", HipFusedConvolutionKernels.GetSource(), HipFusedConvolutionKernels.GetKernelNames());
        Add("pooling", HipPoolingKernels.GetSource(), HipPoolingKernels.GetKernelNames());
        Add("normalization", HipNormalizationKernels.GetSource(), HipNormalizationKernels.GetKernelNames());
        Add("fused", HipFusedKernels.GetSource(), HipFusedKernels.GetKernelNames());
        Add("quant_gemm", HipQuantGemmKernels.GetSource(), HipQuantGemmKernels.GetKernelNames());
        Add("quant_dequant_kernels", HipQuantDequantKernels.GetSource(), HipQuantDequantKernels.GetKernelNames(), fastMath: false);
        Add("quantized_gemv", HipQuantizedGemvKernels.GetSource(), HipQuantizedGemvKernels.GetKernelNames());
        Add("serving_decode", HipServingDecodeKernels.GetSource(), HipServingDecodeKernels.GetKernelNames(), fastMath: false);
        Add("paged_attention", HipPagedAttentionKernels.GetSource(), HipPagedAttentionKernels.GetKernelNames());
        Add("flash_decode", HipFlashDecodeKernels.GetSource(), HipFlashDecodeKernels.GetKernelNames());
        Add("attention", HipAttentionKernels.GetSource(), HipAttentionKernels.GetKernelNames(), fastMath: false);
        Add("fft", HipFFTKernels.GetSource(), HipFFTKernels.GetKernelNames());
        Add("spectral_perf", HipSpectralPerfKernels.GetSource(), HipSpectralPerfKernels.GetKernelNames());
        Add("missing_lookup", CUDA.Kernels.CudaMissingLookupKernels.GetSource(), CUDA.Kernels.CudaMissingLookupKernels.GetKernelNames());
        Add("integer", GpuIntegerKernelSource.Build(GpuIntegerKernelDialect.Cuda), GpuIntegerKernelSource.KernelNames, fastMath: false);
        Add("octonion", HipOctonionKernels.GetSource(), HipOctonionKernels.GetKernelNames());
        Add("dot_product", HipDotProductKernels.GetSource(), HipDotProductKernels.GetKernelNames());
        Add("sparse", HipSparseKernels.GetSource(), HipSparseKernels.GetKernelNames());
        Add("locally_connected", HipLocallyConnectedKernels.GetSource(), HipLocallyConnectedKernels.GetKernelNames());
        Add("deformable_conv", HipDeformableConvolutionKernels.GetSource(), HipDeformableConvolutionKernels.GetKernelNames());
        Add("optimizer", HipOptimizerKernels.GetSource(), HipOptimizerKernels.GetKernelNames(), fastMath: false);
        Add("specialized", HipSpecializedKernels.GetSource(), HipSpecializedKernels.GetKernelNames());
        Add("fp16", HipFp16Kernels.GetSource(), HipFp16Kernels.GetKernelNames());
        Add("spatial_transformer", HipSpatialTransformerKernels.GetSource(), HipSpatialTransformerKernels.GetKernelNames());
        Add("lstm", HipLstmKernels.GetSource(), HipLstmKernels.GetKernelNames());
        Add("gla", HipGlaKernels.GetSource(), HipGlaKernels.GetKernelNames());
        Add("xlstm", HipXLstmKernels.GetSource(), HipXLstmKernels.GetKernelNames());
        Add("gated_delta_net", HipGatedDeltaNetKernels.GetSource(), HipGatedDeltaNetKernels.GetKernelNames());
        Add("rglru", HipRgLruKernels.GetSource(), HipRgLruKernels.GetKernelNames());
        Add("rwkv4", HipRwkv4Kernels.GetSource(), HipRwkv4Kernels.GetKernelNames());
        Add("mamba", HipMambaKernels.GetSource(), HipMambaKernels.GetKernelNames());
        Add("mamba2", HipMamba2Kernels.GetSource(), HipMamba2Kernels.GetKernelNames());
        Add("fused_ce", HipFusedLinearCeKernels.GetSource(), HipFusedLinearCeKernels.GetKernelNames());
        Add("fused_linear", HipFusedLinearKernels.GetSource(), HipFusedLinearKernels.GetKernelNames());
        Add("fused_advanced", HipFusedAdvancedKernels.GetSource(), HipFusedAdvancedKernels.GetKernelNames());
        Add("iou", HipIoUKernels.GetSource(), HipIoUKernels.GetKernelNames());
        Add("gru", HipGruKernels.GetSource(), HipGruKernels.GetKernelNames());
        Add("capsule", HipCapsuleKernels.GetSource(), HipCapsuleKernels.GetKernelNames());
        Add("snn", HipSnnKernels.GetSource(), HipSnnKernels.GetKernelNames());
        Add("reduction", HipReductionKernels.GetSource(), HipReductionKernels.GetKernelNames());
        Add("broadcast", HipBroadcastKernels.GetSource(), HipBroadcastKernels.GetKernelNames());
        Add("gated_activation", HipGatedActivationKernels.GetSource(), HipGatedActivationKernels.GetKernelNames());
        Add("shape", HipShapeKernels.GetSource(), HipShapeKernels.GetKernelNames());
        Add("loss_forward", HipLossForwardKernels.GetSource(), HipLossForwardKernels.GetKernelNames());
        Add("softmax_variant", HipMathMacros + HipSoftmaxVariantKernels.GetSource(), HipSoftmaxVariantKernels.GetKernelNames(), fastMath: false);
        Add("tuned_rows", HipTunedRowKernels.GetSource(), HipTunedRowKernels.GetKernelNames());
        Add("winograd", WinogradF23KernelTemplate.GetModuleSource(WinogradKernelDialect.Hip, WinogradKernelGroup.Base),
            WinogradF23KernelTemplate.GetKernelNames(WinogradKernelGroup.Base), fastMath: false);
        Add("winograd_fused", WinogradF23KernelTemplate.GetModuleSource(WinogradKernelDialect.Hip, WinogradKernelGroup.Fused),
            WinogradF23KernelTemplate.GetKernelNames(WinogradKernelGroup.Fused), fastMath: false);
        Add("winograd_f43", WinogradF43KernelTemplate.GetModuleSource(WinogradKernelDialect.Hip),
            WinogradF43KernelTemplate.GetKernelNames(), fastMath: false);
        Add("preactivated_conv", PreActivatedConvKernelTemplate.GetModuleSource(WinogradKernelDialect.Hip),
            PreActivatedConvKernelTemplate.GetKernelNames(), fastMath: false);
        Add("bn_register", BatchNormRegisterKernelTemplate.GetModuleSourceWithUnpacked(WinogradKernelDialect.Hip),
            BatchNormRegisterKernelTemplate.GetKernelNames().Concat(BatchNormRegisterKernelTemplate.GetUnpackedKernelNames()),
            fastMath: false);
        Add("deterministic_norm", DeterministicNormKernels.Source(DeterministicNormKernels.Dialect.Hip),
            DeterministicNormKernels.CudaKernelNames, fastMath: false);
        Add("finite_guard", FiniteGuardKernelSource, new[] { "multi_tensor_sum_squares", "clip_scale_from_sum_squares" },
            fastMath: false);
        Add("complex", HipComplexKernels.GetSource(), HipComplexKernels.GetKernelNames());
        Add("parity210", HipParity210Kernels.GetSource(), HipParity210Kernels.GetKernelNames(), fastMath: false);
        Add("linalg", HipLinalgKernels.GetSource(), HipLinalgKernels.GetKernelNames());
        Add("detection", HipDetectionKernels.GetSource(), HipDetectionKernels.GetKernelNames());
        Add("geometry", HipGeometryKernels.GetSource(), HipGeometryKernels.GetKernelNames());
        Add("roi", HipRoiKernels.GetSource(), HipRoiKernels.GetKernelNames());
        Add("audio", HipAudioKernels.GetSource(), HipAudioKernels.GetKernelNames());
        Add("ann", HipAnnKernels.GetSource(), HipAnnKernels.GetKernelNames());

        // Lazily compiled modules (their own partial files).
        Add(KnowledgeDistillationHipModuleName, HipKnowledgeDistillationKernels.GetSource(),
            HipKnowledgeDistillationKernels.GetKernelNames(), fastMath: false);
        Add("channel_epilogue", ChannelEpilogueKernelTemplate.GetModuleSource(WinogradKernelDialect.Hip),
            ChannelEpilogueKernelTemplate.GetKernelNames(), fastMath: false);
        Add("conv_dgrad_s2", ConvDgradS2KernelTemplate.GetModuleSource(WinogradKernelDialect.Hip),
            ConvDgradS2KernelTemplate.GetKernelNames(), fastMath: false);
        Add("conv_transpose_gemm", ConvTransposeGemmKernelTemplate.GetModuleSource(WinogradKernelDialect.Hip),
            ConvTransposeGemmKernelTemplate.GetKernelNames(), fastMath: false);
        Add("data_decode", DataDecodeKernelTemplate.GetModuleSource(WinogradKernelDialect.Hip),
            DataDecodeKernelTemplate.GetKernelNames(), fastMath: false);
        Add("data_transform", DataTransformKernelTemplate.GetModuleSource(WinogradKernelDialect.Hip),
            DataTransformKernelTemplate.GetKernelNames(), fastMath: false);
        Add("dequant_gemv_moe_kernels", HipDequantGemvMoeKernels.GetSource(),
            HipDequantGemvMoeKernels.GetKernelNames(), fastMath: false);
        Add("general_loss_and_index", HipGeneralLossAndIndexKernels.GetSource(),
            HipGeneralLossAndIndexKernels.GetKernelNames(), fastMath: false);
        Add("grouped_gemm_kernels", GroupedGemmKernelTemplate.GetModuleSource(WinogradKernelDialect.Hip),
            GroupedGemmKernelTemplate.GetKernelNames(), fastMath: false);
        Add("moe_kernels", MoeKernelTemplate.GetModuleSource(WinogradKernelDialect.Hip), MoeKernelTemplate.GetKernelNames(),
            fastMath: false);
        Add("numeric_recurrence", NumericRecurrenceKernelTemplate.GetModuleSource(WinogradKernelDialect.Hip),
            NumericRecurrenceKernelTemplate.GetKernelNames(), fastMath: false);
        Add("resident_program", ResidentProgramKernelTemplate.GetModuleSource(ResidentKernelDialect.Hip),
            ResidentProgramKernelTemplate.GetKernelNames(ResidentKernelDialect.Hip), fastMath: false);
        Add(GeneratedFusedModuleName, GeneratedFusedHipSource, Array.Empty<string>(), fastMath: true);

        // Matrix-core GEMMs (HipBackend.MatrixCoreGemm), compiled on first use where the architecture has them.
        Add(HipMfmaTunedKernel.ModuleName, HipMfmaTunedKernel.GetSource(), HipMfmaTunedKernel.GetKernelNames());
        Add(HipMfmaMxKernel.ModuleName, HipMfmaMxKernel.GetSource(), HipMfmaMxKernel.GetKernelNames());
        Add(HipWmmaKernel.ModuleName, HipWmmaKernel.GetSource(), HipWmmaKernel.GetKernelNames());
        Add(HipMatrixCoreMoeAttentionKernels.ModuleName, HipMatrixCoreMoeAttentionKernels.GetSource(),
            HipMatrixCoreMoeAttentionKernels.GetKernelNames(), fastMath: false);

        // The CLBlast indirect GEMM, built from this target's database entry (HipBackend.ClBlastGemm).
        var device = ClBlastDeviceInfo.ForAmdGpu(architectureTarget, architectureTarget);
        Add("clblast_packing", HipClBlastGemmKernels.BuildPackingSource(ClBlastPadDatabase.GetParameters(device),
                ClBlastPadTransposeDatabase.GetParameters(device), ClBlastCopyDatabase.GetParameters(device),
                ClBlastTransposeDatabase.GetParameters(device)),
            HipClBlastGemmKernels.PackingKernelNames, fastMath: false);
        if (ClBlastXgemmDatabase.TryGetConfig(device, out GemmConfig config) && HipClBlastGemmKernels.Supports(config))
        {
            Add(HipClBlastGemmKernels.IndirectKernelName, HipClBlastGemmKernels.BuildIndirectSource(config, HipClBlastGemmKernels.IndirectKernelName),
                new[] { HipClBlastGemmKernels.IndirectKernelName }, fastMath: false);
        }

        return list;
    }
}
