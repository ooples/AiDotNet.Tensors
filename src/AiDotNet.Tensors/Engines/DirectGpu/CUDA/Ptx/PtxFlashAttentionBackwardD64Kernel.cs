using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Ptx;

/// <summary>
/// Deterministic FP32 D=64 FlashAttention backward. Probabilities are
/// recomputed from Q/K and the forward log-sum-exp statistic; no SxS tensor,
/// derivative-score tensor, transpose, atomic, or temporary allocation exists.
/// One warp owns one complete dQ or dK/dV row and writes every result once.
/// </summary>
internal sealed class PtxFlashAttentionBackwardD64Kernel : IDisposable
{
    internal const int HeadDimension = 64;
    internal const int WarpsPerBlock = 4;
    internal const string GradQueryEntryPoint = "aidotnet_flash_attention_backward_dq_d64";
    internal const string GradKeyValueEntryPoint = "aidotnet_flash_attention_backward_dkv_d64";

    private readonly DirectPtxModule _module;
    private readonly IntPtr _gradQueryFunction;
    private readonly IntPtr _gradKeyValueFunction;

    internal int Batch { get; }
    internal int Heads { get; }
    internal int QuerySequence { get; }
    internal int KeyValueSequence { get; }
    internal float Scale { get; }
    internal bool IsCausal { get; }
    internal int BiasBatchStride { get; }
    internal bool HasAttentionBias => BiasBatchStride >= 0;
    /// <summary>Whether the specialization regenerates a fused attention-dropout mask (AttentionDropoutMask); its
    /// threshold, seed and keep scale are launch parameters, so a new seed each step reuses the module.</summary>
    internal bool HasDropout { get; }
    internal string Ptx { get; }
    internal DirectPtxKernelBlueprint Blueprint { get; }
    internal DirectPtxKernelAudit GradQueryAudit { get; }
    internal DirectPtxKernelAudit GradKeyValueAudit { get; }

    internal PtxFlashAttentionBackwardD64Kernel(
        DirectPtxRuntime runtime,
        int batch,
        int heads,
        int querySequence,
        int keyValueSequence,
        float scale,
        bool isCausal,
        int biasBatchStride = -1,
        bool hasDropout = false)
    {
        PtxCompat.ThrowIfNull(runtime, nameof(runtime));
        if (runtime.ArchitectureFamily != DirectPtxArchitectureFamily.Ampere)
            throw new PlatformNotSupportedException(
                "The checked-in FlashAttention-backward specialization is validated only on Ampere.");
        ValidateShape(batch, heads, querySequence, keyValueSequence, scale, biasBatchStride);

        Batch = batch;
        Heads = heads;
        QuerySequence = querySequence;
        KeyValueSequence = keyValueSequence;
        Scale = scale;
        IsCausal = isCausal;
        BiasBatchStride = biasBatchStride;
        HasDropout = hasDropout;
        Blueprint = CreateBlueprint(
            runtime.ArchitectureFamily, batch, heads, querySequence, keyValueSequence,
            isCausal, biasBatchStride, hasDropout);
        Ptx = EmitPtx(
            runtime.ComputeCapabilityMajor, runtime.ComputeCapabilityMinor,
            batch, heads, querySequence, keyValueSequence, scale, isCausal,
            biasBatchStride, hasDropout);
        var loaded = DirectPtxResourceInitialization.Complete(
            runtime.LoadModule(Ptx),
            module =>
            {
                IntPtr gradQueryFunction = module.GetFunction(
                    GradQueryEntryPoint, out DirectPtxFunctionInfo gradQueryInfo);
                IntPtr gradKeyValueFunction = module.GetFunction(
                    GradKeyValueEntryPoint, out DirectPtxFunctionInfo gradKeyValueInfo);
                int blockThreads = WarpsPerBlock * 32;
                int gradQueryBlocks = module.GetActiveBlocksPerMultiprocessor(
                    gradQueryFunction, blockThreads);
                int gradKeyValueBlocks = module.GetActiveBlocksPerMultiprocessor(
                    gradKeyValueFunction, blockThreads);
                Blueprint.ResourceBudget.Validate(
                    GradQueryEntryPoint, gradQueryInfo, blockThreads, gradQueryBlocks);
                Blueprint.ResourceBudget.Validate(
                    GradKeyValueEntryPoint, gradKeyValueInfo, blockThreads, gradKeyValueBlocks);
                var gradQueryAudit = DirectPtxKernelAudit.Create(
                    Blueprint, runtime.DeviceFingerprint, Ptx, gradQueryInfo,
                    blockThreads, gradQueryBlocks, module);
                var gradKeyValueAudit = DirectPtxKernelAudit.Create(
                    Blueprint, runtime.DeviceFingerprint, Ptx, gradKeyValueInfo,
                    blockThreads, gradKeyValueBlocks, module);
                return (gradQueryFunction, gradKeyValueFunction, gradQueryAudit, gradKeyValueAudit);
            });
        _module = loaded.Resource;
        _gradQueryFunction = loaded.Value.gradQueryFunction;
        _gradKeyValueFunction = loaded.Value.gradKeyValueFunction;
        GradQueryAudit = loaded.Value.gradQueryAudit;
        GradKeyValueAudit = loaded.Value.gradKeyValueAudit;
    }

    internal unsafe void Launch(
        DirectPtxTensorView gradOutput,
        DirectPtxTensorView query,
        DirectPtxTensorView key,
        DirectPtxTensorView value,
        DirectPtxTensorView output,
        DirectPtxTensorView softmaxStats,
        DirectPtxTensorView gradQuery,
        DirectPtxTensorView gradKey,
        DirectPtxTensorView gradValue,
        DirectPtxTensorView? attentionBias = null,
        Autodiff.AttentionDropout dropout = default)
    {
        if (HasDropout != dropout.IsActive)
            throw new ArgumentException(
                "The dropout must match the baked FlashAttention-backward specialization.", nameof(dropout));
        DirectPtxAbi.Require(gradOutput, Blueprint.Tensors[0], nameof(gradOutput));
        DirectPtxAbi.Require(query, Blueprint.Tensors[1], nameof(query));
        DirectPtxAbi.Require(key, Blueprint.Tensors[2], nameof(key));
        DirectPtxAbi.Require(value, Blueprint.Tensors[3], nameof(value));
        DirectPtxAbi.Require(output, Blueprint.Tensors[4], nameof(output));
        DirectPtxAbi.Require(softmaxStats, Blueprint.Tensors[5], nameof(softmaxStats));
        DirectPtxAbi.Require(gradQuery, Blueprint.Tensors[6], nameof(gradQuery));
        DirectPtxAbi.Require(gradKey, Blueprint.Tensors[7], nameof(gradKey));
        DirectPtxAbi.Require(gradValue, Blueprint.Tensors[8], nameof(gradValue));
        if (HasAttentionBias != attentionBias.HasValue)
            throw new ArgumentException(
                "The attention-bias view must match the baked FlashAttention-backward specialization.",
                nameof(attentionBias));
        if (attentionBias is DirectPtxTensorView bias)
            DirectPtxAbi.Require(bias, Blueprint.Tensors[9], nameof(attentionBias));
        RejectOutputAliasing(
            gradOutput, query, key, value, output, softmaxStats,
            gradQuery, gradKey, gradValue, attentionBias);

        IntPtr go = gradOutput.Pointer;
        IntPtr q = query.Pointer;
        IntPtr k = key.Pointer;
        IntPtr v = value.Pointer;
        IntPtr o = output.Pointer;
        IntPtr lse = softmaxStats.Pointer;
        IntPtr gk = gradKey.Pointer;
        IntPtr gv = gradValue.Pointer;
        IntPtr biasPointer = attentionBias?.Pointer ?? IntPtr.Zero;
        uint dropThreshold = dropout.Threshold, dropSeedLo = dropout.SeedLo, dropSeedHi = dropout.SeedHi;
        float dropKeepScale = (float)dropout.KeepScale;
        // Eight tensors, the optional bias pointer and four dropout scalars: 13 slots when both are baked in.
        void** gradKeyValueArguments = stackalloc void*[8 + 1 + 4];
        gradKeyValueArguments[0] = &go;
        gradKeyValueArguments[1] = &q;
        gradKeyValueArguments[2] = &k;
        gradKeyValueArguments[3] = &v;
        gradKeyValueArguments[4] = &o;
        gradKeyValueArguments[5] = &lse;
        gradKeyValueArguments[6] = &gk;
        gradKeyValueArguments[7] = &gv;
        int kvArgument = 8;
        if (HasAttentionBias) gradKeyValueArguments[kvArgument++] = &biasPointer;
        if (HasDropout)
        {
            gradKeyValueArguments[kvArgument++] = &dropThreshold;
            gradKeyValueArguments[kvArgument++] = &dropSeedLo;
            gradKeyValueArguments[kvArgument++] = &dropSeedHi;
            gradKeyValueArguments[kvArgument] = &dropKeepScale;
        }
        int keyRows = checked(Batch * Heads * KeyValueSequence);
        _module.Launch(
            _gradKeyValueFunction,
            (uint)((keyRows + WarpsPerBlock - 1) / WarpsPerBlock), 1, 1,
            (uint)(WarpsPerBlock * 32), 1, 1, 0, gradKeyValueArguments);

        IntPtr gq = gradQuery.Pointer;
        // Seven tensors, the optional bias pointer and four dropout scalars: 12 slots when both are baked in.
        void** gradQueryArguments = stackalloc void*[7 + 1 + 4];
        gradQueryArguments[0] = &go;
        gradQueryArguments[1] = &q;
        gradQueryArguments[2] = &k;
        gradQueryArguments[3] = &v;
        gradQueryArguments[4] = &o;
        gradQueryArguments[5] = &lse;
        gradQueryArguments[6] = &gq;
        int qArgument = 7;
        if (HasAttentionBias) gradQueryArguments[qArgument++] = &biasPointer;
        if (HasDropout)
        {
            gradQueryArguments[qArgument++] = &dropThreshold;
            gradQueryArguments[qArgument++] = &dropSeedLo;
            gradQueryArguments[qArgument++] = &dropSeedHi;
            gradQueryArguments[qArgument] = &dropKeepScale;
        }
        int queryRows = checked(Batch * Heads * QuerySequence);
        _module.Launch(
            _gradQueryFunction,
            (uint)((queryRows + WarpsPerBlock - 1) / WarpsPerBlock), 1, 1,
            (uint)(WarpsPerBlock * 32), 1, 1, 0, gradQueryArguments);
    }


    private static void RejectOutputAliasing(
        DirectPtxTensorView gradOutput,
        DirectPtxTensorView query,
        DirectPtxTensorView key,
        DirectPtxTensorView value,
        DirectPtxTensorView output,
        DirectPtxTensorView softmaxStats,
        DirectPtxTensorView gradQuery,
        DirectPtxTensorView gradKey,
        DirectPtxTensorView gradValue,
        DirectPtxTensorView? attentionBias)
    {
        IntPtr go = gradOutput.Pointer, q = query.Pointer, k = key.Pointer;
        IntPtr v = value.Pointer, o = output.Pointer, lse = softmaxStats.Pointer;
        IntPtr gq = gradQuery.Pointer, gk = gradKey.Pointer, gv = gradValue.Pointer;
        IntPtr bias = attentionBias?.Pointer ?? IntPtr.Zero;
        if (gq == go || gq == q || gq == k || gq == v || gq == o || gq == lse ||
            gq == gk || gq == gv ||
            gk == go || gk == q || gk == k || gk == v || gk == o || gk == lse ||
            gk == gv ||
            gv == go || gv == q || gv == k || gv == v || gv == o || gv == lse ||
            (bias != IntPtr.Zero && (gq == bias || gk == bias || gv == bias)))
            throw new ArgumentException(
                "FlashAttention-backward outputs may not alias inputs or each other.");
    }

    public void Dispose() => _module.Dispose();

    internal static string EmitPtx(
        int ccMajor,
        int ccMinor,
        int batch,
        int heads,
        int querySequence,
        int keyValueSequence,
        float scale,
        bool isCausal,
        int biasBatchStride = -1,
        bool hasDropout = false)
    {
        ValidateShape(batch, heads, querySequence, keyValueSequence, scale, biasBatchStride);
        var ptx = new StringBuilder(20_000);
        PtxIsa.AppendVersionAndTarget(ptx, ccMajor, ccMinor);
        ptx.AppendLine(".address_size 64");
        ptx.AppendLine();
        EmitGradQuery(
            ptx, batch, heads, querySequence, keyValueSequence, scale, isCausal,
            biasBatchStride, hasDropout);
        ptx.AppendLine();
        EmitGradKeyValue(
            ptx, batch, heads, querySequence, keyValueSequence, scale, isCausal,
            biasBatchStride, hasDropout);
        return ptx.ToString();
    }

    private static void EmitGradQuery(
        StringBuilder ptx,
        int batch,
        int heads,
        int querySequence,
        int keyValueSequence,
        float scale,
        bool isCausal,
        int biasBatchStride,
        bool hasDropout)
    {
        int totalRows = checked(batch * heads * querySequence);
        ptx.AppendLine($".visible .entry {GradQueryEntryPoint}(");
        EmitParameters(ptx, includeGradKeyValue: false, hasAttentionBias: biasBatchStride >= 0, hasDropout);
        ptx.AppendLine(")");
        ptx.AppendLine("{");
        ptx.AppendLine(hasDropout ? "    .reg .pred %p<5>;" : "    .reg .pred %p<4>;");
        ptx.AppendLine("    .reg .b32 %r<32>;");
        ptx.AppendLine("    .reg .b64 %rd<32>;");
        ptx.AppendLine("    .reg .f32 %f<32>;");
        if (hasDropout) ptx.AppendLine("    .reg .f64 %fd<8>;");
        LoadCommonParameters(ptx);
        ptx.AppendLine("    ld.param.u64 %rd6, [grad_query_ptr];");
        if (biasBatchStride >= 0)
            ptx.AppendLine("    ld.param.u64 %rd20, [attention_bias_ptr];");
        if (hasDropout) LoadDropoutParameters(ptx);
        EmitWarpRow(ptx, totalRows, querySequence, "DQ_RETURN");
        ptx.AppendLine("    shl.b32 %r7, %r2, 1;");
        ptx.AppendLine("    mul.wide.u32 %rd7, %r4, 256;");
        ptx.AppendLine("    mul.wide.u32 %rd8, %r2, 8;");
        ptx.AppendLine("    add.u64 %rd9, %rd1, %rd7;");
        ptx.AppendLine("    add.u64 %rd9, %rd9, %rd8;");
        ptx.AppendLine("    ld.global.v2.f32 {%f0,%f1}, [%rd9];");
        ptx.AppendLine("    add.u64 %rd10, %rd0, %rd7;");
        ptx.AppendLine("    add.u64 %rd10, %rd10, %rd8;");
        ptx.AppendLine("    ld.global.v2.f32 {%f2,%f3}, [%rd10];");
        ptx.AppendLine("    add.u64 %rd11, %rd4, %rd7;");
        ptx.AppendLine("    add.u64 %rd11, %rd11, %rd8;");
        ptx.AppendLine("    ld.global.v2.f32 {%f4,%f5}, [%rd11];");
        ptx.AppendLine("    mul.rn.f32 %f6, %f2, %f4;");
        ptx.AppendLine("    fma.rn.f32 %f6, %f3, %f5, %f6;");
        EmitWarpSum(ptx, "%f6", "%f7", "%r20", "%r21");
        ptx.AppendLine("    mul.wide.u32 %rd12, %r4, 4;");
        ptx.AppendLine("    add.u64 %rd12, %rd5, %rd12;");
        ptx.AppendLine("    ld.global.f32 %f8, [%rd12];");
        ptx.AppendLine("    mov.f32 %f9, 0f00000000;");
        ptx.AppendLine("    mov.f32 %f10, 0f00000000;");
        ptx.AppendLine("    mov.u32 %r8, 0;");
        ptx.AppendLine("DQ_KEY_LOOP:");
        ptx.AppendLine($"    setp.ge.u32 %p1, %r8, {keyValueSequence};");
        ptx.AppendLine("    @%p1 bra.uni DQ_KEY_DONE;");
        if (isCausal)
        {
            ptx.AppendLine("    setp.gt.u32 %p2, %r8, %r6;");
            ptx.AppendLine("    @%p2 bra.uni DQ_KEY_NEXT;");
        }
        EmitBhKeyPairAddress(ptx, "%rd2", "%rd13", "%r5", "%r8", "%r7", keyValueSequence);
        ptx.AppendLine("    ld.global.v2.f32 {%f11,%f12}, [%rd13];");
        ptx.AppendLine("    mul.rn.f32 %f13, %f0, %f11;");
        ptx.AppendLine("    fma.rn.f32 %f13, %f1, %f12, %f13;");
        EmitWarpSum(ptx, "%f13", "%f14", "%r20", "%r21");
        ptx.AppendLine($"    mul.rn.f32 %f15, %f13, {FloatLiteral(scale)};");
        if (biasBatchStride >= 0)
        {
            EmitBiasAddress(
                ptx, "%rd18", "%r5", "%r6", "%r8", heads,
                querySequence, keyValueSequence, biasBatchStride);
            ptx.AppendLine("    ld.global.f32 %f24, [%rd18];");
            ptx.AppendLine("    add.rn.f32 %f15, %f15, %f24;");
        }
        ptx.AppendLine("    sub.rn.f32 %f15, %f15, %f8;");
        ptx.AppendLine($"    mul.rn.f32 %f15, %f15, {FloatLiteral(1.4426950408889634f)};");
        ptx.AppendLine("    ex2.approx.f32 %f16, %f15;");
        EmitBhKeyPairAddress(ptx, "%rd3", "%rd14", "%r5", "%r8", "%r7", keyValueSequence);
        ptx.AppendLine("    ld.global.v2.f32 {%f17,%f18}, [%rd14];");
        ptx.AppendLine("    mul.rn.f32 %f19, %f2, %f17;");
        ptx.AppendLine("    fma.rn.f32 %f19, %f3, %f18, %f19;");
        EmitWarpSum(ptx, "%f19", "%f20", "%r20", "%r21");
        if (hasDropout)
        {
            EmitDropoutFactor(ptx, "%r5", "%r6", "%r8", "%f31");
            EmitDropoutGradScore(
                ptx, "%f21", "%f16", "%f19", "%f6", "%f22", "%f23", scale, "DQ_DS",
                ("%f2", "%f3"), ("%f17", "%f18"), ("%f4", "%f5"));
        }
        else
        {
            ptx.AppendLine("    sub.rn.f32 %f21, %f19, %f6;");
            ptx.AppendLine("    mul.rn.f32 %f21, %f21, %f16;");
            ptx.AppendLine($"    mul.rn.f32 %f21, %f21, {FloatLiteral(scale)};");
        }
        ptx.AppendLine("    fma.rn.f32 %f9, %f21, %f11, %f9;");
        ptx.AppendLine("    fma.rn.f32 %f10, %f21, %f12, %f10;");
        ptx.AppendLine("DQ_KEY_NEXT:");
        ptx.AppendLine("    add.u32 %r8, %r8, 1;");
        ptx.AppendLine("    bra.uni DQ_KEY_LOOP;");
        ptx.AppendLine("DQ_KEY_DONE:");
        ptx.AppendLine("    add.u64 %rd15, %rd6, %rd7;");
        ptx.AppendLine("    add.u64 %rd15, %rd15, %rd8;");
        ptx.AppendLine("    st.global.v2.f32 [%rd15], {%f9,%f10};");
        ptx.AppendLine("DQ_RETURN:");
        ptx.AppendLine("    ret;");
        ptx.AppendLine("}");
    }

    private static void EmitGradKeyValue(
        StringBuilder ptx,
        int batch,
        int heads,
        int querySequence,
        int keyValueSequence,
        float scale,
        bool isCausal,
        int biasBatchStride,
        bool hasDropout)
    {
        int totalRows = checked(batch * heads * keyValueSequence);
        ptx.AppendLine($".visible .entry {GradKeyValueEntryPoint}(");
        EmitParameters(ptx, includeGradKeyValue: true, hasAttentionBias: biasBatchStride >= 0, hasDropout);
        ptx.AppendLine(")");
        ptx.AppendLine("{");
        ptx.AppendLine(hasDropout ? "    .reg .pred %p<5>;" : "    .reg .pred %p<4>;");
        ptx.AppendLine("    .reg .b32 %r<32>;");
        ptx.AppendLine("    .reg .b64 %rd<32>;");
        ptx.AppendLine("    .reg .f32 %f<40>;");
        if (hasDropout) ptx.AppendLine("    .reg .f64 %fd<8>;");
        LoadCommonParameters(ptx);
        ptx.AppendLine("    ld.param.u64 %rd6, [grad_key_ptr];");
        ptx.AppendLine("    ld.param.u64 %rd7, [grad_value_ptr];");
        if (biasBatchStride >= 0)
            ptx.AppendLine("    ld.param.u64 %rd20, [attention_bias_ptr];");
        if (hasDropout) LoadDropoutParameters(ptx);
        EmitWarpRow(ptx, totalRows, keyValueSequence, "DKV_RETURN");
        ptx.AppendLine("    shl.b32 %r7, %r2, 1;");
        EmitBhKeyPairAddress(ptx, "%rd2", "%rd8", "%r5", "%r6", "%r7", keyValueSequence);
        ptx.AppendLine("    ld.global.v2.f32 {%f0,%f1}, [%rd8];");
        EmitBhKeyPairAddress(ptx, "%rd3", "%rd9", "%r5", "%r6", "%r7", keyValueSequence);
        ptx.AppendLine("    ld.global.v2.f32 {%f2,%f3}, [%rd9];");
        ptx.AppendLine("    mov.f32 %f4, 0f00000000;");
        ptx.AppendLine("    mov.f32 %f5, 0f00000000;");
        ptx.AppendLine("    mov.f32 %f6, 0f00000000;");
        ptx.AppendLine("    mov.f32 %f7, 0f00000000;");
        ptx.AppendLine("    mov.u32 %r8, 0;");
        ptx.AppendLine("DKV_QUERY_LOOP:");
        ptx.AppendLine($"    setp.ge.u32 %p1, %r8, {querySequence};");
        ptx.AppendLine("    @%p1 bra.uni DKV_QUERY_DONE;");
        if (isCausal)
        {
            ptx.AppendLine("    setp.gt.u32 %p2, %r6, %r8;");
            ptx.AppendLine("    @%p2 bra.uni DKV_QUERY_NEXT;");
        }
        ptx.AppendLine($"    mad.lo.u32 %r9, %r5, {querySequence}, %r8;");
        ptx.AppendLine("    mul.wide.u32 %rd10, %r9, 256;");
        ptx.AppendLine("    mul.wide.u32 %rd11, %r2, 8;");
        ptx.AppendLine("    add.u64 %rd12, %rd1, %rd10;");
        ptx.AppendLine("    add.u64 %rd12, %rd12, %rd11;");
        ptx.AppendLine("    ld.global.v2.f32 {%f8,%f9}, [%rd12];");
        ptx.AppendLine("    add.u64 %rd13, %rd0, %rd10;");
        ptx.AppendLine("    add.u64 %rd13, %rd13, %rd11;");
        ptx.AppendLine("    ld.global.v2.f32 {%f10,%f11}, [%rd13];");
        ptx.AppendLine("    add.u64 %rd14, %rd4, %rd10;");
        ptx.AppendLine("    add.u64 %rd14, %rd14, %rd11;");
        ptx.AppendLine("    ld.global.v2.f32 {%f12,%f13}, [%rd14];");
        ptx.AppendLine("    mul.rn.f32 %f14, %f8, %f0;");
        ptx.AppendLine("    fma.rn.f32 %f14, %f9, %f1, %f14;");
        EmitWarpSum(ptx, "%f14", "%f15", "%r20", "%r21");
        ptx.AppendLine($"    mul.rn.f32 %f16, %f14, {FloatLiteral(scale)};");
        if (biasBatchStride >= 0)
        {
            EmitBiasAddress(
                ptx, "%rd18", "%r5", "%r8", "%r6", heads,
                querySequence, keyValueSequence, biasBatchStride);
            ptx.AppendLine("    ld.global.f32 %f24, [%rd18];");
            ptx.AppendLine("    add.rn.f32 %f16, %f16, %f24;");
        }
        ptx.AppendLine("    mul.wide.u32 %rd15, %r9, 4;");
        ptx.AppendLine("    add.u64 %rd15, %rd5, %rd15;");
        ptx.AppendLine("    ld.global.f32 %f17, [%rd15];");
        ptx.AppendLine("    sub.rn.f32 %f16, %f16, %f17;");
        ptx.AppendLine($"    mul.rn.f32 %f16, %f16, {FloatLiteral(1.4426950408889634f)};");
        ptx.AppendLine("    ex2.approx.f32 %f18, %f16;");
        ptx.AppendLine("    mul.rn.f32 %f19, %f10, %f12;");
        ptx.AppendLine("    fma.rn.f32 %f19, %f11, %f13, %f19;");
        EmitWarpSum(ptx, "%f19", "%f20", "%r20", "%r21");
        ptx.AppendLine("    mul.rn.f32 %f21, %f10, %f2;");
        ptx.AppendLine("    fma.rn.f32 %f21, %f11, %f3, %f21;");
        EmitWarpSum(ptx, "%f21", "%f22", "%r20", "%r21");
        if (hasDropout)
        {
            EmitDropoutFactor(ptx, "%r5", "%r8", "%r6", "%f31");
            EmitDropoutGradScore(
                ptx, "%f23", "%f18", "%f21", "%f19", "%f25", "%f26", scale, "DKV_DS",
                ("%f10", "%f11"), ("%f2", "%f3"), ("%f12", "%f13"));
        }
        else
        {
            ptx.AppendLine("    sub.rn.f32 %f23, %f21, %f19;");
            ptx.AppendLine("    mul.rn.f32 %f23, %f23, %f18;");
            ptx.AppendLine($"    mul.rn.f32 %f23, %f23, {FloatLiteral(scale)};");
        }
        ptx.AppendLine("    fma.rn.f32 %f4, %f23, %f8, %f4;");
        ptx.AppendLine("    fma.rn.f32 %f5, %f23, %f9, %f5;");
        // dV takes the dropped weights Z * P.
        if (hasDropout) ptx.AppendLine("    mul.rn.f32 %f18, %f18, %f31;");
        ptx.AppendLine("    fma.rn.f32 %f6, %f18, %f10, %f6;");
        ptx.AppendLine("    fma.rn.f32 %f7, %f18, %f11, %f7;");
        ptx.AppendLine("DKV_QUERY_NEXT:");
        ptx.AppendLine("    add.u32 %r8, %r8, 1;");
        ptx.AppendLine("    bra.uni DKV_QUERY_LOOP;");
        ptx.AppendLine("DKV_QUERY_DONE:");
        EmitBhKeyPairAddress(ptx, "%rd6", "%rd16", "%r5", "%r6", "%r7", keyValueSequence);
        ptx.AppendLine("    st.global.v2.f32 [%rd16], {%f4,%f5};");
        EmitBhKeyPairAddress(ptx, "%rd7", "%rd17", "%r5", "%r6", "%r7", keyValueSequence);
        ptx.AppendLine("    st.global.v2.f32 [%rd17], {%f6,%f7};");
        ptx.AppendLine("DKV_RETURN:");
        ptx.AppendLine("    ret;");
        ptx.AppendLine("}");
    }

    private static void EmitParameters(
        StringBuilder ptx,
        bool includeGradKeyValue,
        bool hasAttentionBias,
        bool hasDropout)
    {
        var parameters = new List<string>
        {
            ".param .u64 grad_output_ptr",
            ".param .u64 query_ptr",
            ".param .u64 key_ptr",
            ".param .u64 value_ptr",
            ".param .u64 output_ptr",
            ".param .u64 softmax_stats_ptr"
        };
        if (includeGradKeyValue)
        {
            parameters.Add(".param .u64 grad_key_ptr");
            parameters.Add(".param .u64 grad_value_ptr");
        }
        else
        {
            parameters.Add(".param .u64 grad_query_ptr");
        }
        if (hasAttentionBias)
            parameters.Add(".param .u64 attention_bias_ptr");
        if (hasDropout)
        {
            parameters.Add(".param .u32 drop_threshold");
            parameters.Add(".param .u32 drop_seed_lo");
            parameters.Add(".param .u32 drop_seed_hi");
            parameters.Add(".param .f32 drop_keep_scale");
        }
        for (int i = 0; i < parameters.Count; i++)
            ptx.AppendLine("    " + parameters[i] + (i + 1 < parameters.Count ? "," : ""));
    }

    private static void LoadDropoutParameters(StringBuilder ptx)
    {
        ptx.AppendLine("    ld.param.u32 %r24, [drop_threshold];");
        ptx.AppendLine("    ld.param.u32 %r25, [drop_seed_lo];");
        ptx.AppendLine("    ld.param.u32 %r26, [drop_seed_hi];");
        ptx.AppendLine("    ld.param.f32 %f30, [drop_keep_scale];");
    }

    /// <summary>
    /// Emits the multiplier Z of AttentionDropoutMask for (slice, row, col) into <paramref name="factor"/>: the
    /// keep scale when the hash reaches the threshold, else 0. Every lane computes the same value.
    /// </summary>
    private static void EmitDropoutFactor(
        StringBuilder ptx, string slice, string row, string column, string factor)
    {
        ptx.AppendLine($"    mul.lo.u32 %r27, {slice}, 0x9E3779B1;");
        ptx.AppendLine("    add.u32 %r27, %r27, %r26;");
        EmitDropoutMix(ptx);
        ptx.AppendLine("    xor.b32 %r27, %r27, %r25;");
        ptx.AppendLine($"    mul.lo.u32 %r28, {row}, 0x85EBCA77;");
        ptx.AppendLine("    xor.b32 %r27, %r27, %r28;");
        EmitDropoutMix(ptx);
        ptx.AppendLine($"    mul.lo.u32 %r28, {column}, 0xC2B2AE3D;");
        ptx.AppendLine("    xor.b32 %r27, %r27, %r28;");
        EmitDropoutMix(ptx);
        ptx.AppendLine("    setp.ge.u32 %p3, %r27, %r24;");
        ptx.AppendLine($"    selp.f32 {factor}, %f30, 0f00000000, %p3;");
    }

    /// <summary>
    /// Emits dS = ((kept ? (P * Z) * dP : 0) - P * D) * scale into <paramref name="result"/>, after EmitDropoutFactor
    /// (Z in %f31, kept in %p3). The probability meets the keep scale first, since Z * dP alone can overflow where
    /// P Z dP - P D is in range, and a dropped key's dP never enters (Inf * 0 is NaN).
    /// The FP32 path is the fast path. FP32 can still overflow before the scale makes the exact term representable:
    /// the dO.V reduction dP itself (2 * 2^127), (P Z) dP (two kept keys, P Z = 2), or the row term D = dO.O. Any
    /// overflow leaves the FP32 dS nonfinite, so a nonfinite dS (warp-uniform: every lane holds the same butterfly
    /// sums) re-reduces dP and D from the lane's FP32 pairs in FP64, where no product or 64-term sum of FP32 values
    /// can overflow, forms the whole score term in FP64, and rounds the scaled result to float once. A dropped key's
    /// FP64 dP is selected away exactly as on the fast path.
    /// </summary>
    private static void EmitDropoutGradScore(
        StringBuilder ptx, string result, string probability, string gradProbability, string rowDot,
        string temp0, string temp1, float scale, string label,
        (string A, string B) gradOutput, (string A, string B) value, (string A, string B) output)
    {
        ptx.AppendLine($"    mul.rn.f32 {temp0}, {probability}, %f31;");
        ptx.AppendLine($"    mul.rn.f32 {temp0}, {temp0}, {gradProbability};");
        ptx.AppendLine($"    selp.f32 {temp0}, {temp0}, 0f00000000, %p3;");
        ptx.AppendLine($"    mul.rn.f32 {temp1}, {probability}, {rowDot};");
        ptx.AppendLine($"    sub.rn.f32 {result}, {temp0}, {temp1};");
        ptx.AppendLine($"    mul.rn.f32 {result}, {result}, {FloatLiteral(scale)};");
        ptx.AppendLine($"    testp.finite.f32 %p4, {result};");
        ptx.AppendLine($"    @%p4 bra {label}_DONE;");
        // dP = dO . V in FP64 (%fd4).
        ptx.AppendLine($"    cvt.f64.f32 %fd0, {gradOutput.A};");
        ptx.AppendLine($"    cvt.f64.f32 %fd1, {gradOutput.B};");
        ptx.AppendLine($"    cvt.f64.f32 %fd2, {value.A};");
        ptx.AppendLine($"    cvt.f64.f32 %fd3, {value.B};");
        ptx.AppendLine("    mul.rn.f64 %fd4, %fd0, %fd2;");
        ptx.AppendLine("    fma.rn.f64 %fd4, %fd1, %fd3, %fd4;");
        EmitWarpSumF64(ptx, "%fd4");
        // D = dO . O in FP64 (%fd6).
        ptx.AppendLine($"    cvt.f64.f32 %fd2, {output.A};");
        ptx.AppendLine($"    cvt.f64.f32 %fd3, {output.B};");
        ptx.AppendLine("    mul.rn.f64 %fd6, %fd0, %fd2;");
        ptx.AppendLine("    fma.rn.f64 %fd6, %fd1, %fd3, %fd6;");
        EmitWarpSumF64(ptx, "%fd6");
        ptx.AppendLine($"    cvt.f64.f32 %fd0, {probability};");
        ptx.AppendLine("    cvt.f64.f32 %fd1, %f31;");
        ptx.AppendLine("    mul.rn.f64 %fd2, %fd0, %fd1;");
        ptx.AppendLine("    mul.rn.f64 %fd2, %fd2, %fd4;");
        ptx.AppendLine("    selp.f64 %fd2, %fd2, 0d0000000000000000, %p3;");
        ptx.AppendLine("    mul.rn.f64 %fd3, %fd0, %fd6;");
        ptx.AppendLine("    sub.rn.f64 %fd2, %fd2, %fd3;");
        ptx.AppendLine($"    mul.rn.f64 %fd2, %fd2, {DoubleLiteral(scale)};");
        ptx.AppendLine($"    cvt.rn.f32.f64 {result}, %fd2;");
        ptx.AppendLine($"{label}_DONE:");
    }

    // Butterfly FP64 warp sum of value in place, using %fd5 and %r20, %r21, %r29, %r30.
    private static void EmitWarpSumF64(StringBuilder ptx, string value)
    {
        foreach (int delta in new[] { 16, 8, 4, 2, 1 })
        {
            ptx.AppendLine($"    mov.b64 {{%r20,%r21}}, {value};");
            ptx.AppendLine($"    shfl.sync.bfly.b32 %r29, %r20, {delta}, 31, 0xffffffff;");
            ptx.AppendLine($"    shfl.sync.bfly.b32 %r30, %r21, {delta}, 31, 0xffffffff;");
            ptx.AppendLine("    mov.b64 %fd5, {%r29,%r30};");
            ptx.AppendLine($"    add.rn.f64 {value}, {value}, %fd5;");
        }
    }

    // murmur3 fmix32 of %r27 in place, using %r28.
    private static void EmitDropoutMix(StringBuilder ptx)
    {
        ptx.AppendLine("    shr.u32 %r28, %r27, 16;");
        ptx.AppendLine("    xor.b32 %r27, %r27, %r28;");
        ptx.AppendLine("    mul.lo.u32 %r27, %r27, 0x85EBCA6B;");
        ptx.AppendLine("    shr.u32 %r28, %r27, 13;");
        ptx.AppendLine("    xor.b32 %r27, %r27, %r28;");
        ptx.AppendLine("    mul.lo.u32 %r27, %r27, 0xC2B2AE35;");
        ptx.AppendLine("    shr.u32 %r28, %r27, 16;");
        ptx.AppendLine("    xor.b32 %r27, %r27, %r28;");
    }

    private static void LoadCommonParameters(StringBuilder ptx)
    {
        ptx.AppendLine("    ld.param.u64 %rd0, [grad_output_ptr];");
        ptx.AppendLine("    ld.param.u64 %rd1, [query_ptr];");
        ptx.AppendLine("    ld.param.u64 %rd2, [key_ptr];");
        ptx.AppendLine("    ld.param.u64 %rd3, [value_ptr];");
        ptx.AppendLine("    ld.param.u64 %rd4, [output_ptr];");
        ptx.AppendLine("    ld.param.u64 %rd5, [softmax_stats_ptr];");
    }

    private static void EmitWarpRow(
        StringBuilder ptx,
        int totalRows,
        int sequence,
        string returnLabel)
    {
        ptx.AppendLine("    mov.u32 %r0, %tid.x;");
        ptx.AppendLine("    shr.u32 %r1, %r0, 5;");
        ptx.AppendLine("    and.b32 %r2, %r0, 31;");
        ptx.AppendLine("    mov.u32 %r3, %ctaid.x;");
        ptx.AppendLine($"    mad.lo.u32 %r4, %r3, {WarpsPerBlock}, %r1;");
        ptx.AppendLine($"    setp.ge.u32 %p0, %r4, {totalRows};");
        ptx.AppendLine($"    @%p0 bra.uni {returnLabel};");
        ptx.AppendLine($"    div.u32 %r5, %r4, {sequence};");
        ptx.AppendLine($"    rem.u32 %r6, %r4, {sequence};");
    }

    private static void EmitBhKeyPairAddress(
        StringBuilder ptx,
        string basePointer,
        string destination,
        string batchHead,
        string keyIndex,
        string dimension,
        int keyValueSequence)
    {
        ptx.AppendLine($"    mad.lo.u32 %r13, {batchHead}, {keyValueSequence}, {keyIndex};");
        ptx.AppendLine($"    mad.lo.u32 %r13, %r13, {HeadDimension}, {dimension};");
        ptx.AppendLine("    mul.wide.u32 %rd25, %r13, 4;");
        ptx.AppendLine($"    add.u64 {destination}, {basePointer}, %rd25;");
    }

    private static void EmitBiasAddress(
        StringBuilder ptx,
        string destination,
        string batchHead,
        string queryIndex,
        string keyIndex,
        int heads,
        int querySequence,
        int keyValueSequence,
        int biasBatchStride)
    {
        if (biasBatchStride == 0)
            ptx.AppendLine($"    rem.u32 %r14, {batchHead}, {heads};");
        else
            ptx.AppendLine($"    mov.u32 %r14, {batchHead};");
        ptx.AppendLine($"    mad.lo.u32 %r14, %r14, {querySequence}, {queryIndex};");
        ptx.AppendLine($"    mad.lo.u32 %r14, %r14, {keyValueSequence}, {keyIndex};");
        ptx.AppendLine("    mul.wide.u32 %rd26, %r14, 4;");
        ptx.AppendLine($"    add.u64 {destination}, %rd20, %rd26;");
    }

    private static void EmitWarpSum(
        StringBuilder ptx,
        string value,
        string temporaryFloat,
        string bits,
        string shuffledBits)
    {
        foreach (int delta in new[] { 16, 8, 4, 2, 1 })
        {
            ptx.AppendLine($"    mov.b32 {bits}, {value};");
            ptx.AppendLine($"    shfl.sync.bfly.b32 {shuffledBits}, {bits}, {delta}, 31, 0xffffffff;");
            ptx.AppendLine($"    mov.b32 {temporaryFloat}, {shuffledBits};");
            ptx.AppendLine($"    add.rn.f32 {value}, {value}, {temporaryFloat};");
        }
    }

    private static DirectPtxKernelBlueprint CreateBlueprint(
        DirectPtxArchitectureFamily architecture,
        int batch,
        int heads,
        int querySequence,
        int keyValueSequence,
        bool isCausal,
        int biasBatchStride,
        bool hasDropout)
    {
        var query = new DirectPtxExtent(batch, heads, querySequence, HeadDimension);
        var keyValue = new DirectPtxExtent(batch, heads, keyValueSequence, HeadDimension);
        var stats = new DirectPtxExtent(batch * heads, querySequence);
        return new DirectPtxKernelBlueprint(
            Operation: "flash-attention-recompute-backward-d64",
            Version: 1,
            Architecture: architecture,
            Variant: (isCausal ? "deterministic-causal-top-left" : "deterministic-unmasked") +
                (biasBatchStride < 0 ? "-no-bias" :
                    biasBatchStride == 0 ? "-bias-broadcast" : "-bias-per-batch") +
                (hasDropout ? "-dropout" : ""),
            Tensors: CreateTensorContracts(
                batch, heads, querySequence, keyValueSequence,
                query, keyValue, stats, biasBatchStride),
            ResourceBudget: new DirectPtxResourceBudget(
                MaxRegistersPerThread: 64,
                MaxStaticSharedBytes: 0,
                MaxLocalBytesPerThread: 0,
                MinBlocksPerMultiprocessor: 4),
            Semantics: new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["input"] = "fp32-q-k-v-output-lse",
                ["probability"] = "recomputed-exp(score-lse)",
                ["accumulator"] = "fp32",
                ["output"] = "fp32-dq-dk-dv",
                ["layout"] = "canonical-bhsd",
                ["mask"] = isCausal ? "causal-top-left-baked" : "none",
                ["bias"] = biasBatchStride < 0 ? "none" :
                    biasBatchStride == 0 ? "broadcast-baked" : "per-batch-baked",
                ["dropout"] = hasDropout ? "hash-mask-launch-seed" : "none",
                ["determinism"] = "fixed-order-no-atomics",
                ["global-intermediates"] = "none",
                ["temporary-device-allocation"] = "none",
                ["shape"] = $"b{batch}-h{heads}-sq{querySequence}-sk{keyValueSequence}-d64"
            });
    }

    private static IReadOnlyList<DirectPtxTensorContract> CreateTensorContracts(
        int batch,
        int heads,
        int querySequence,
        int keyValueSequence,
        DirectPtxExtent query,
        DirectPtxExtent keyValue,
        DirectPtxExtent stats,
        int biasBatchStride)
    {
        var tensors = new List<DirectPtxTensorContract>(biasBatchStride < 0 ? 9 : 10)
        {
            new("grad-output", DirectPtxPhysicalType.Float32, DirectPtxPhysicalLayout.Bhsd,
                query, query, 16, DirectPtxTensorAccess.Read, DirectPtxExtentMode.Exact),
            new("query", DirectPtxPhysicalType.Float32, DirectPtxPhysicalLayout.Bhsd,
                query, query, 16, DirectPtxTensorAccess.Read, DirectPtxExtentMode.Exact),
            new("key", DirectPtxPhysicalType.Float32, DirectPtxPhysicalLayout.Bhsd,
                keyValue, keyValue, 16, DirectPtxTensorAccess.Read, DirectPtxExtentMode.Exact),
            new("value", DirectPtxPhysicalType.Float32, DirectPtxPhysicalLayout.Bhsd,
                keyValue, keyValue, 16, DirectPtxTensorAccess.Read, DirectPtxExtentMode.Exact),
            new("output", DirectPtxPhysicalType.Float32, DirectPtxPhysicalLayout.Bhsd,
                query, query, 16, DirectPtxTensorAccess.Read, DirectPtxExtentMode.Exact),
            new("softmax-stats", DirectPtxPhysicalType.Float32, DirectPtxPhysicalLayout.RowMajor2D,
                stats, stats, 4, DirectPtxTensorAccess.Read, DirectPtxExtentMode.Exact),
            new("grad-query", DirectPtxPhysicalType.Float32, DirectPtxPhysicalLayout.Bhsd,
                query, query, 16, DirectPtxTensorAccess.Write, DirectPtxExtentMode.Exact),
            new("grad-key", DirectPtxPhysicalType.Float32, DirectPtxPhysicalLayout.Bhsd,
                keyValue, keyValue, 16, DirectPtxTensorAccess.Write, DirectPtxExtentMode.Exact),
            new("grad-value", DirectPtxPhysicalType.Float32, DirectPtxPhysicalLayout.Bhsd,
                keyValue, keyValue, 16, DirectPtxTensorAccess.Write, DirectPtxExtentMode.Exact)
        };
        if (biasBatchStride >= 0)
        {
            DirectPtxExtent bias = biasBatchStride == 0
                ? new DirectPtxExtent(heads, querySequence, keyValueSequence)
                : new DirectPtxExtent(batch, heads, querySequence, keyValueSequence);
            tensors.Add(new DirectPtxTensorContract(
                "attention-bias", DirectPtxPhysicalType.Float32,
                DirectPtxPhysicalLayout.AttentionBias, bias, bias, 16,
                DirectPtxTensorAccess.Read, DirectPtxExtentMode.Exact));
        }
        return tensors;
    }

    private static void ValidateShape(
        int batch,
        int heads,
        int querySequence,
        int keyValueSequence,
        float scale,
        int biasBatchStride = -1)
    {
        if (batch <= 0 || batch > 16) throw new ArgumentOutOfRangeException(nameof(batch));
        if (heads <= 0 || heads > 128) throw new ArgumentOutOfRangeException(nameof(heads));
        if (querySequence is not (16 or 32 or 64 or 128))
            throw new ArgumentOutOfRangeException(nameof(querySequence));
        if (keyValueSequence is not (16 or 32 or 64 or 128))
            throw new ArgumentOutOfRangeException(nameof(keyValueSequence));
        if (!PtxCompat.IsFinite(scale)) throw new ArgumentOutOfRangeException(nameof(scale));
        int fullBiasBatchStride = checked(heads * querySequence * keyValueSequence);
        if (biasBatchStride is not (-1 or 0) && biasBatchStride != fullBiasBatchStride)
            throw new ArgumentOutOfRangeException(
                nameof(biasBatchStride),
                "Bias must be absent (-1), head-broadcast (0), or canonical per-batch stride.");
    }

    private static string FloatLiteral(float value) =>
        "0f" + PtxCompat.SingleToInt32Bits(value).ToString("X8", CultureInfo.InvariantCulture);

    private static string DoubleLiteral(double value) =>
        "0d" + BitConverter.DoubleToInt64Bits(value).ToString("X16", CultureInfo.InvariantCulture);
}
