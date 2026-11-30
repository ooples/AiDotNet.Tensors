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

    // Tests and A/B measurement: false casts every autocast GEMM operand afresh (no forward-to-backward reuse).
    internal static bool ReuseLinearGemmCasts { get; set; } = true;

    // Key tags of the GEMM casts a compiled step keeps (StepScratchPool.NarrowedOperands; Channels 0 sets them apart
    // from a convolution's narrowed operands): a forward's operand, and an output gradient shared by two GEMMs.
    private const int ForwardGemmCastTag = 1 << 16, SharedGemmCastTag = 2 << 16;

    internal enum StepGemmCastRole { Produce, Consume }

    /// <summary>
    /// Inside a compiled step body under autocast: the GEMMs this thread issues until the scope is disposed take the
    /// 16-bit casts of <paramref name="first"/> and <paramref name="second"/> (tensors and their resident buffers) from
    /// the step's kept copies (#1751). Produce, a linear forward: they cast into copies kept for the backward. Consume,
    /// its backward: they read the copies the same tensors' forward kept this step, or cast afresh. A
    /// <paramref name="shared"/> operand (the output gradient) is cast once for every GEMM of the scope. Null when the
    /// step, the scope or the switch rules reuse out.
    /// </summary>
    internal IDisposable? EnterStepGemmCasts(object? first, IGpuBuffer? firstBuffer, object? second,
        IGpuBuffer? secondBuffer, StepGemmCastRole role, object? shared = null, IGpuBuffer? sharedBuffer = null)
    {
        if (!ReuseLinearGemmCasts || !AutocastScope.IsEnabled || !ResidentStepActive
            || t_scratchPool is not { } pool || !ReferenceEquals(pool.Engine, this))
            return null;
        return GemmCastOperands.Enter(new StepGemmCasts(pool, role, first, firstBuffer?.Handle ?? IntPtr.Zero, second,
            secondBuffer?.Handle ?? IntPtr.Zero, shared, sharedBuffer?.Handle ?? IntPtr.Zero));
    }

    private sealed class StepGemmCasts : GemmCastOperands
    {
        private readonly StepScratchPool _pool;
        private readonly StepGemmCastRole _role;
        private readonly object? _first, _second, _shared;
        private readonly IntPtr _firstSource, _secondSource, _sharedSource;
        private IGpuBuffer? _sharedCast;
        private long _sharedCount;
        private int _sharedType;

        public StepGemmCasts(StepScratchPool pool, StepGemmCastRole role, object? first, IntPtr firstSource,
            object? second, IntPtr secondSource, object? shared, IntPtr sharedSource)
        {
            _pool = pool;
            _role = role;
            _first = first;
            _firstSource = firstSource;
            _second = second;
            _secondSource = secondSource;
            _shared = shared;
            _sharedSource = sharedSource;
        }

        internal override IGpuBuffer? Resolve(IDirectGpuBackend backend, IntPtr source, long count, int castType,
            int words, out bool filled)
        {
            filled = false;
            if (source == IntPtr.Zero || count <= 0 || count > int.MaxValue) return null;
            bool capturing = backend is IGpuGraphCapture { SupportsGraphCapture: true } capture
                             && capture.IsStreamCapturing();
            if (source == _sharedSource && _shared is not null)
            {
                if (_sharedCast is not null && _sharedCount == count && _sharedType == castType)
                {
                    filled = true;
                    return _sharedCast;
                }
                var sharedKey = new StepScratchPool.NarrowedOperandKey(source, (int)count, 0, 0, castType | SharedGemmCastTag);
                _sharedCast = _pool.ProduceNarrowedOperand(backend, sharedKey, words, mayAllocate: !capturing, _shared);
                _sharedCount = count;
                _sharedType = castType;
                return _sharedCast;
            }
            object? owner = source == _firstSource ? _first : source == _secondSource ? _second : null;
            if (owner is null) return null;
            var key = new StepScratchPool.NarrowedOperandKey(source, (int)count, 0, 0, castType | ForwardGemmCastTag);
            if (_role == StepGemmCastRole.Produce)
                return _pool.ProduceNarrowedOperand(backend, key, words, mayAllocate: !capturing, owner);
            var kept = _pool.ConsumeNarrowedOperand(key, owner);
            filled = kept is not null;
            return kept;
        }
    }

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
