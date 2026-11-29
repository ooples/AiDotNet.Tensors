// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Linear layers and matmul gradients under an <see cref="AutocastScope"/> (#1751). PyTorch's autocast runs a linear
/// layer's forward and both of its gradient GEMMs on 16-bit operands with FP32 accumulation. Here the forward ran FP32
/// (the fused-linear kernels multiply in FP32 and no scope reached them) while the gradients went through
/// materialized transposes and the precision planner's FP16 conversions. Both now open the backend's matmul cast
/// scope (<see cref="IGemmAutocastBackend"/>, <see cref="MatMulAutocastMode.CastOperands"/>) for the op: the FP32-only
/// GEMM kernels step aside, every product reaches cuBLAS with its operands rounded (to nearest even) to the scope's
/// 16-bit type, and the gradients read their operands transposed through the GEMM's op flags.
/// </summary>
public partial class DirectGpuTensorEngine
{
    // Tests and A/B measurement: false restores the FP32 linear forward and the planner-converted gradient path.
    internal static bool s_autocastLinearGemmCast = true;

    /// <summary>
    /// Opens the backend's matmul cast scope for <paramref name="operation"/> when the ambient autocast scope runs it in
    /// FP16 or BF16. <paramref name="usable"/> is true when the caller's FP32 GPU path may run: no autocast scope is
    /// open, or the returned scope (or an engine matmul autocast scope already open) casts its GEMMs. False when an
    /// autocast scope is open that this backend cannot honour through its GEMMs, or that keeps the op in FP32 (a
    /// nested Float32 scope, a <see cref="GpuAccuracyMode.PreserveInputType"/> policy): the caller then keeps the path
    /// the scope's precision planner takes.
    /// </summary>
    internal IDisposable? EnterAutocastGemmCast(string operation, out bool usable)
    {
        usable = !AutocastScope.IsEnabled;
        if (usable || !s_autocastLinearGemmCast) return null;
        if (!AutocastScope.ShouldAutocast(operation)) return null;
        var precision = AutocastScope.ActivePrecision;
        if (precision is not (PrecisionMode.Float16 or PrecisionMode.BFloat16)) return null;
        if (GpuExecutionPolicyScope.EffectivePolicyFor(typeof(float)).AccuracyMode == GpuAccuracyMode.PreserveInputType)
            return null;
        if (MatMulAutocastActive)
        {
            usable = true;
            return null;
        }
        if (!TryGetBackend(out var backend) || backend is DelegatingGpuBackend
            || backend is not IGemmAutocastBackend gemm) return null;
        try
        {
            var scope = gemm.EnterGemmAutocast(precision, MatMulAutocastMode.CastOperands);
            usable = true;
            return scope;
        }
        catch (GpuCapabilityUnavailableException) { return null; }
        catch (NotSupportedException) { return null; }
    }
}
