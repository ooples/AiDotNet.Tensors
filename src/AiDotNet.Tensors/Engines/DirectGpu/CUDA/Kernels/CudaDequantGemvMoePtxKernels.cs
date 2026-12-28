using System.Text;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Ptx;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;

/// <summary>
/// Hand-written raw PTX 7.5 (sm_86) CUDA kernels for Block-128 Fast Walsh-Hadamard Transform,
/// Gaussian Lloyd-Max 4/3/2-bit Dequant-GEMV (including 128-bit coalesced INT4 fast path),
/// single-CTA RMSNorm, paired SwiGLU, and MoE weighted accumulation.
/// </summary>
internal static class CudaDequantGemvMoePtxKernels
{
    internal const string BlockRht128KernelName = "block_rht128_fp32";
    internal const string GemvLm4KernelName = "gemv_lm4_rht128";
    internal const string GemvLm4V4KernelName = "gemv_lm4_rht128_v4";
    internal const string GemvLm3KernelName = "gemv_lm3_rht128";
    internal const string GemvLm2KernelName = "gemv_lm2_rht128";
    internal const string RmsNormKernelName = "rmsnorm_fp32";
    internal const string SwiGluKernelName = "swiglu_fp32";
    internal const string MoeAccumKernelName = "moe_weighted_accum_fp32";

    internal static string[] GetKernelNames() => new[]
    {
        BlockRht128KernelName,
        GemvLm4KernelName,
        GemvLm4V4KernelName,
        GemvLm3KernelName,
        GemvLm2KernelName,
        RmsNormKernelName,
        SwiGluKernelName,
        MoeAccumKernelName
    };

    /// <summary>
    /// Emits the PTX module source for the given compute capability using <see cref="PtxIsa"/>
    /// (minimum ISA 7.5; verified offline with <c>ptxas -arch=sm_86 -v</c>, 0 B stack, 0 B spills).
    /// </summary>
    internal static string EmitPtx(int computeMajor, int computeMinor)
    {
        var sb = new StringBuilder(PtxBody.Length + 64);
        sb.Append(".version ").AppendLine(PtxIsa.VersionFor(computeMajor, computeMinor, "7.5"));
        sb.Append(".target ").AppendLine(PtxIsa.TargetFor(computeMajor, computeMinor));
        sb.Append(PtxBody);
        return sb.ToString();
    }

    /// <summary>Default sm_86 PTX module source.</summary>
    internal static string PtxSource => EmitPtx(8, 6);

    private const string PtxBody = """
.address_size 64

// Optimal unit-variance Gaussian Lloyd-Max centroids
.const .align 16 .f32 c_lm4[16] = {
    0fC02EE320, 0fC0046A7F, 0fBFCF1AA0, 0fBFA0CCCE,
    0fBF714120, 0fBF28240B, 0fBEC6B50B, 0fBE037B4A,
    0f3E037B4A, 0f3EC6B50B, 0f3F28240B, 0f3F714120,
    0f3FA0CCCE, 0f3FCF1AA0, 0f40046A7F, 0f402EE320
};
.const .align 16 .f32 c_lm3[8] = {
    0fC009B8D5, 0fBFAC04EA, 0fBF418937, 0fBE7AF8AF,
    0f3E7AF8AF, 0f3F418937, 0f3FAC04EA, 0f4009B8D5
};
.const .align 16 .f32 c_lm2[4] = {
    0fBFC154CA, 0fBEE7D567, 0f3EE7D567, 0f3FC154CA
};

// ============================================================================
// 1. block_rht128_fp32: Block-RHT-128 transform (1 CTA = 128 threads / block)
// ============================================================================
.visible .entry block_rht128_fp32(
    .param .u64 p_x,
    .param .u64 p_signs,
    .param .u64 p_invDiagH,
    .param .u32 p_applyDiagH,
    .param .u64 p_xRot,
    .param .u32 p_numBlocks
)
{
    .shared .align 16 .f32 smem[128];
    .reg .pred %p<4>;
    .reg .u32 %r<20>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<10>;

    mov.u32 %r0, %ctaid.x;
    ld.param.u32 %r1, [p_numBlocks];
    setp.ge.u32 %p0, %r0, %r1;
    @%p0 bra RHT_EXIT;

    mov.u32 %r2, %tid.x;
    shl.b32 %r3, %r0, 7;
    add.u32 %r4, %r3, %r2;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_signs];
    ld.param.u64 %rd2, [p_invDiagH];
    ld.param.u32 %r5, [p_applyDiagH];
    ld.param.u64 %rd3, [p_xRot];

    mul.wide.u32 %rd4, %r4, 4;
    add.u64 %rd5, %rd0, %rd4;
    ld.global.f32 %f0, [%rd5];

    mul.wide.u32 %rd6, %r2, 4;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.f32 %f1, [%rd7];
    mul.f32 %f0, %f0, %f1;

    setp.ne.u32 %p1, %r5, 0;
    @!%p1 bra RHT_NO_DIAG;
    add.u64 %rd8, %rd2, %rd4;
    ld.global.f32 %f2, [%rd8];
    mul.f32 %f0, %f0, %f2;
RHT_NO_DIAG:
    mov.u32 %r11, smem;
    shl.b32 %r6, %r2, 2;
    add.u32 %r12, %r11, %r6;
    st.shared.f32 [%r12], %f0;
    bar.sync 0;

    mov.u32 %r7, 1;
RHT_LOOP:
    xor.b32 %r8, %r2, %r7;
    shl.b32 %r9, %r8, 2;
    add.u32 %r13, %r11, %r9;
    ld.shared.f32 %f3, [%r12];
    ld.shared.f32 %f4, [%r13];
    and.b32 %r10, %r2, %r7;
    setp.eq.u32 %p2, %r10, 0;
    add.f32 %f5, %f3, %f4;
    sub.f32 %f6, %f4, %f3;
    selp.f32 %f7, %f5, %f6, %p2;
    bar.sync 0;
    st.shared.f32 [%r12], %f7;
    bar.sync 0;
    shl.b32 %r7, %r7, 1;
    setp.lt.u32 %p3, %r7, 128;
    @%p3 bra RHT_LOOP;

    ld.shared.f32 %f8, [%r12];
    mul.f32 %f8, %f8, 0f3DB504F3;
    add.u64 %rd9, %rd3, %rd4;
    st.global.f32 [%rd9], %f8;

RHT_EXIT:
    ret;
}

// ============================================================================
// 2. gemv_lm4_rht128: General INT4 Lloyd-Max Dequant-GEMV (4 warps/CTA)
// ============================================================================
.visible .entry gemv_lm4_rht128(
    .param .u64 p_codes,
    .param .u64 p_scales,
    .param .u64 p_xRot,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_groupsPerRow
)
{
    .reg .pred %p<3>;
    .reg .b16 %h<2>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<18>;

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    mov.u32 %r3, %ctaid.x;
    shl.b32 %r3, %r3, 2;
    add.u32 %r4, %r3, %r1;

    ld.param.u32 %r5, [p_rows];
    setp.ge.u32 %p0, %r4, %r5;
    @%p0 bra LM4_EXIT;

    ld.param.u32 %r6, [p_groupsPerRow];
    ld.param.u64 %rd0, [p_codes];
    ld.param.u64 %rd1, [p_scales];
    ld.param.u64 %rd2, [p_xRot];
    ld.param.u64 %rd3, [p_y];

    mul.wide.u32 %rd4, %r4, %r6;
    shl.b64 %rd5, %rd4, 6;
    add.u64 %rd0, %rd0, %rd5;
    shl.b64 %rd6, %rd4, 1;
    add.u64 %rd1, %rd1, %rd6;

    mul.wide.u32 %rd7, %r2, 2;
    add.u64 %rd0, %rd0, %rd7;
    mul.wide.u32 %rd8, %r2, 16;
    add.u64 %rd2, %rd2, %rd8;

    mov.u64 %rd9, c_lm4;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r7, 0;

LM4_LOOP:
    setp.ge.u32 %p1, %r7, %r6;
    @%p1 bra LM4_REDUCE;

    ld.global.b16 %h0, [%rd1];
    cvt.f32.f16 %f1, %h0;

    ld.global.u16 %r8, [%rd0];
    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd2];

    and.b32 %r9, %r8, 15;
    mul.wide.u32 %rd10, %r9, 4;
    add.u64 %rd11, %rd9, %rd10;
    ld.const.f32 %f6, [%rd11];
    mul.f32 %f10, %f6, %f2;

    shr.u32 %r10, %r8, 4;
    and.b32 %r10, %r10, 15;
    mul.wide.u32 %rd10, %r10, 4;
    add.u64 %rd11, %rd9, %rd10;
    ld.const.f32 %f7, [%rd11];
    fma.rn.f32 %f10, %f7, %f3, %f10;

    shr.u32 %r11, %r8, 8;
    and.b32 %r11, %r11, 15;
    mul.wide.u32 %rd10, %r11, 4;
    add.u64 %rd11, %rd9, %rd10;
    ld.const.f32 %f8, [%rd11];
    fma.rn.f32 %f10, %f8, %f4, %f10;

    shr.u32 %r12, %r8, 12;
    and.b32 %r12, %r12, 15;
    mul.wide.u32 %rd10, %r12, 4;
    add.u64 %rd11, %rd9, %rd10;
    ld.const.f32 %f9, [%rd11];
    fma.rn.f32 %f10, %f9, %f5, %f10;

    fma.rn.f32 %f0, %f10, %f1, %f0;

    add.u64 %rd0, %rd0, 64;
    add.u64 %rd1, %rd1, 2;
    add.u64 %rd2, %rd2, 512;
    add.u32 %r7, %r7, 1;
    bra LM4_LOOP;

LM4_REDUCE:
    shfl.sync.bfly.b32 %f11, %f0, 16, 0x1f, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 8, 0x1f, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 4, 0x1f, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 2, 0x1f, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 1, 0x1f, 0xffffffff;
    add.f32 %f0, %f0, %f11;

    setp.ne.u32 %p2, %r2, 0;
    @%p2 bra LM4_EXIT;
    mul.wide.u32 %rd12, %r4, 4;
    add.u64 %rd13, %rd3, %rd12;
    st.global.f32 [%rd13], %f0;

LM4_EXIT:
    ret;
}

// ============================================================================
// 3. gemv_lm4_rht128_v4: 128-bit ld.global.v4.u32 INT4 fast path (G % 8 == 0)
// ============================================================================
.visible .entry gemv_lm4_rht128_v4(
    .param .u64 p_codes,
    .param .u64 p_scales,
    .param .u64 p_xRot,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_groupsPerRow
)
{
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .u32 %r<24>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<18>;

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    mov.u32 %r3, %ctaid.x;
    shl.b32 %r3, %r3, 2;
    add.u32 %r4, %r3, %r1;

    ld.param.u32 %r5, [p_rows];
    setp.ge.u32 %p0, %r4, %r5;
    @%p0 bra V4_EXIT;

    ld.param.u32 %r6, [p_groupsPerRow];
    ld.param.u64 %rd0, [p_codes];
    ld.param.u64 %rd1, [p_scales];
    ld.param.u64 %rd2, [p_xRot];
    ld.param.u64 %rd3, [p_y];

    mul.wide.u32 %rd4, %r4, %r6;
    shl.b64 %rd5, %rd4, 6;
    add.u64 %rd0, %rd0, %rd5;
    shl.b64 %rd6, %rd4, 1;
    add.u64 %rd1, %rd1, %rd6;

    mul.wide.u32 %rd7, %r2, 16;
    add.u64 %rd0, %rd0, %rd7;
    shr.u32 %r14, %r2, 2;
    mul.wide.u32 %rd8, %r14, 2;
    add.u64 %rd1, %rd1, %rd8;
    mul.wide.u32 %rd14, %r2, 128;
    add.u64 %rd2, %rd2, %rd14;

    mov.u64 %rd9, c_lm4;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r7, 0;

V4_OUTER:
    setp.ge.u32 %p1, %r7, %r6;
    @%p1 bra V4_REDUCE;

    ld.global.b16 %h0, [%rd1];
    cvt.f32.f16 %f1, %h0;
    ld.global.v4.u32 {%r16, %r17, %r18, %r19}, [%rd0];

    mov.f32 %f10, 0f00000000;
    mov.u64 %rd15, %rd2;
    mov.u32 %r20, 0;

V4_WORD:
    setp.eq.u32 %p2, %r20, 0;
    @%p2 mov.u32 %r8, %r16;
    setp.eq.u32 %p2, %r20, 1;
    @%p2 mov.u32 %r8, %r17;
    setp.eq.u32 %p2, %r20, 2;
    @%p2 mov.u32 %r8, %r18;
    setp.eq.u32 %p2, %r20, 3;
    @%p2 mov.u32 %r8, %r19;

    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd15];
    and.b32 %r9, %r8, 15;
    mul.wide.u32 %rd10, %r9, 4;
    add.u64 %rd11, %rd9, %rd10;
    ld.const.f32 %f6, [%rd11];
    fma.rn.f32 %f10, %f6, %f2, %f10;

    shr.u32 %r9, %r8, 4;
    and.b32 %r9, %r9, 15;
    mul.wide.u32 %rd10, %r9, 4;
    add.u64 %rd11, %rd9, %rd10;
    ld.const.f32 %f6, [%rd11];
    fma.rn.f32 %f10, %f6, %f3, %f10;

    shr.u32 %r9, %r8, 8;
    and.b32 %r9, %r9, 15;
    mul.wide.u32 %rd10, %r9, 4;
    add.u64 %rd11, %rd9, %rd10;
    ld.const.f32 %f6, [%rd11];
    fma.rn.f32 %f10, %f6, %f4, %f10;

    shr.u32 %r9, %r8, 12;
    and.b32 %r9, %r9, 15;
    mul.wide.u32 %rd10, %r9, 4;
    add.u64 %rd11, %rd9, %rd10;
    ld.const.f32 %f6, [%rd11];
    fma.rn.f32 %f10, %f6, %f5, %f10;

    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd15 + 16];
    shr.u32 %r9, %r8, 16;
    and.b32 %r9, %r9, 15;
    mul.wide.u32 %rd10, %r9, 4;
    add.u64 %rd11, %rd9, %rd10;
    ld.const.f32 %f6, [%rd11];
    fma.rn.f32 %f10, %f6, %f2, %f10;

    shr.u32 %r9, %r8, 20;
    and.b32 %r9, %r9, 15;
    mul.wide.u32 %rd10, %r9, 4;
    add.u64 %rd11, %rd9, %rd10;
    ld.const.f32 %f6, [%rd11];
    fma.rn.f32 %f10, %f6, %f3, %f10;

    shr.u32 %r9, %r8, 24;
    and.b32 %r9, %r9, 15;
    mul.wide.u32 %rd10, %r9, 4;
    add.u64 %rd11, %rd9, %rd10;
    ld.const.f32 %f6, [%rd11];
    fma.rn.f32 %f10, %f6, %f4, %f10;

    shr.u32 %r9, %r8, 28;
    mul.wide.u32 %rd10, %r9, 4;
    add.u64 %rd11, %rd9, %rd10;
    ld.const.f32 %f6, [%rd11];
    fma.rn.f32 %f10, %f6, %f5, %f10;

    add.u64 %rd15, %rd15, 32;
    add.u32 %r20, %r20, 1;
    setp.lt.u32 %p3, %r20, 4;
    @%p3 bra V4_WORD;

    fma.rn.f32 %f0, %f10, %f1, %f0;

    add.u64 %rd0, %rd0, 512;
    add.u64 %rd1, %rd1, 16;
    add.u64 %rd2, %rd2, 4096;
    add.u32 %r7, %r7, 8;
    bra V4_OUTER;

V4_REDUCE:
    shfl.sync.bfly.b32 %f11, %f0, 16, 0x1f, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 8, 0x1f, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 4, 0x1f, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 2, 0x1f, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 1, 0x1f, 0xffffffff;
    add.f32 %f0, %f0, %f11;

    setp.ne.u32 %p2, %r2, 0;
    @%p2 bra V4_EXIT;
    mul.wide.u32 %rd12, %r4, 4;
    add.u64 %rd13, %rd3, %rd12;
    st.global.f32 [%rd13], %f0;

V4_EXIT:
    ret;
}

// ============================================================================
// 4. gemv_lm3_rht128: INT3 Lloyd-Max Dequant-GEMV (48 B/group, 4 warps/CTA)
// ============================================================================
.visible .entry gemv_lm3_rht128(
    .param .u64 p_codes,
    .param .u64 p_scales,
    .param .u64 p_xRot,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_groupsPerRow
)
{
    .reg .pred %p<3>;
    .reg .b16 %h<2>;
    .reg .u32 %r<20>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    mov.u32 %r3, %ctaid.x;
    shl.b32 %r3, %r3, 2;
    add.u32 %r4, %r3, %r1;

    ld.param.u32 %r5, [p_rows];
    setp.ge.u32 %p0, %r4, %r5;
    @%p0 bra LM3_EXIT;

    ld.param.u32 %r6, [p_groupsPerRow];
    ld.param.u64 %rd0, [p_codes];
    ld.param.u64 %rd1, [p_scales];
    ld.param.u64 %rd2, [p_xRot];
    ld.param.u64 %rd3, [p_y];

    mul.wide.u32 %rd4, %r4, %r6;
    mul.lo.u64 %rd5, %rd4, 48;
    add.u64 %rd0, %rd0, %rd5;
    shl.b64 %rd6, %rd4, 1;
    add.u64 %rd1, %rd1, %rd6;

    shr.u32 %r13, %r2, 1;
    mul.wide.u32 %rd7, %r13, 3;
    add.u64 %rd0, %rd0, %rd7;
    and.b32 %r14, %r2, 1;
    mul.lo.u32 %r14, %r14, 12;

    mul.wide.u32 %rd8, %r2, 16;
    add.u64 %rd2, %rd2, %rd8;

    mov.u64 %rd9, c_lm3;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r7, 0;

LM3_LOOP:
    setp.ge.u32 %p1, %r7, %r6;
    @%p1 bra LM3_REDUCE;

    ld.global.b16 %h0, [%rd1];
    cvt.f32.f16 %f1, %h0;

    ld.global.u8 %r8, [%rd0];
    ld.global.u8 %r9, [%rd0 + 1];
    ld.global.u8 %r10, [%rd0 + 2];
    shl.b32 %r9, %r9, 8;
    shl.b32 %r10, %r10, 16;
    or.b32 %r8, %r8, %r9;
    or.b32 %r8, %r8, %r10;
    shr.u32 %r8, %r8, %r14;

    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd2];

    and.b32 %r11, %r8, 7;
    mul.wide.u32 %rd10, %r11, 4;
    add.u64 %rd11, %rd9, %rd10;
    ld.const.f32 %f6, [%rd11];
    mul.f32 %f10, %f6, %f2;

    shr.u32 %r11, %r8, 3;
    and.b32 %r11, %r11, 7;
    mul.wide.u32 %rd10, %r11, 4;
    add.u64 %rd11, %rd9, %rd10;
    ld.const.f32 %f7, [%rd11];
    fma.rn.f32 %f10, %f7, %f3, %f10;

    shr.u32 %r11, %r8, 6;
    and.b32 %r11, %r11, 7;
    mul.wide.u32 %rd10, %r11, 4;
    add.u64 %rd11, %rd9, %rd10;
    ld.const.f32 %f8, [%rd11];
    fma.rn.f32 %f10, %f8, %f4, %f10;

    shr.u32 %r11, %r8, 9;
    and.b32 %r11, %r11, 7;
    mul.wide.u32 %rd10, %r11, 4;
    add.u64 %rd11, %rd9, %rd10;
    ld.const.f32 %f9, [%rd11];
    fma.rn.f32 %f10, %f9, %f5, %f10;

    fma.rn.f32 %f0, %f10, %f1, %f0;

    add.u64 %rd0, %rd0, 48;
    add.u64 %rd1, %rd1, 2;
    add.u64 %rd2, %rd2, 512;
    add.u32 %r7, %r7, 1;
    bra LM3_LOOP;

LM3_REDUCE:
    shfl.sync.bfly.b32 %f11, %f0, 16, 0x1f, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 8, 0x1f, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 4, 0x1f, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 2, 0x1f, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 1, 0x1f, 0xffffffff;
    add.f32 %f0, %f0, %f11;

    setp.ne.u32 %p2, %r2, 0;
    @%p2 bra LM3_EXIT;
    mul.wide.u32 %rd12, %r4, 4;
    add.u64 %rd13, %rd3, %rd12;
    st.global.f32 [%rd13], %f0;

LM3_EXIT:
    ret;
}

// ============================================================================
// 5. gemv_lm2_rht128: INT2 Lloyd-Max Dequant-GEMV (32 B/group, 4 warps/CTA)
// ============================================================================
.visible .entry gemv_lm2_rht128(
    .param .u64 p_codes,
    .param .u64 p_scales,
    .param .u64 p_xRot,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_groupsPerRow
)
{
    .reg .pred %p<3>;
    .reg .b16 %h<2>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    mov.u32 %r3, %ctaid.x;
    shl.b32 %r3, %r3, 2;
    add.u32 %r4, %r3, %r1;

    ld.param.u32 %r5, [p_rows];
    setp.ge.u32 %p0, %r4, %r5;
    @%p0 bra LM2_EXIT;

    ld.param.u32 %r6, [p_groupsPerRow];
    ld.param.u64 %rd0, [p_codes];
    ld.param.u64 %rd1, [p_scales];
    ld.param.u64 %rd2, [p_xRot];
    ld.param.u64 %rd3, [p_y];

    mul.wide.u32 %rd4, %r4, %r6;
    shl.b64 %rd5, %rd4, 5;
    add.u64 %rd0, %rd0, %rd5;
    shl.b64 %rd6, %rd4, 1;
    add.u64 %rd1, %rd1, %rd6;

    cvt.u64.u32 %rd7, %r2;
    add.u64 %rd0, %rd0, %rd7;
    mul.wide.u32 %rd8, %r2, 16;
    add.u64 %rd2, %rd2, %rd8;

    mov.u64 %rd9, c_lm2;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r7, 0;

LM2_LOOP:
    setp.ge.u32 %p1, %r7, %r6;
    @%p1 bra LM2_REDUCE;

    ld.global.b16 %h0, [%rd1];
    cvt.f32.f16 %f1, %h0;

    ld.global.u8 %r8, [%rd0];
    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd2];

    and.b32 %r9, %r8, 3;
    mul.wide.u32 %rd10, %r9, 4;
    add.u64 %rd11, %rd9, %rd10;
    ld.const.f32 %f6, [%rd11];
    mul.f32 %f10, %f6, %f2;

    shr.u32 %r9, %r8, 2;
    and.b32 %r9, %r9, 3;
    mul.wide.u32 %rd10, %r9, 4;
    add.u64 %rd11, %rd9, %rd10;
    ld.const.f32 %f7, [%rd11];
    fma.rn.f32 %f10, %f7, %f3, %f10;

    shr.u32 %r9, %r8, 4;
    and.b32 %r9, %r9, 3;
    mul.wide.u32 %rd10, %r9, 4;
    add.u64 %rd11, %rd9, %rd10;
    ld.const.f32 %f8, [%rd11];
    fma.rn.f32 %f10, %f8, %f4, %f10;

    shr.u32 %r9, %r8, 6;
    and.b32 %r9, %r9, 3;
    mul.wide.u32 %rd10, %r9, 4;
    add.u64 %rd11, %rd9, %rd10;
    ld.const.f32 %f9, [%rd11];
    fma.rn.f32 %f10, %f9, %f5, %f10;

    fma.rn.f32 %f0, %f10, %f1, %f0;

    add.u64 %rd0, %rd0, 32;
    add.u64 %rd1, %rd1, 2;
    add.u64 %rd2, %rd2, 512;
    add.u32 %r7, %r7, 1;
    bra LM2_LOOP;

LM2_REDUCE:
    shfl.sync.bfly.b32 %f11, %f0, 16, 0x1f, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 8, 0x1f, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 4, 0x1f, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 2, 0x1f, 0xffffffff;
    add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 1, 0x1f, 0xffffffff;
    add.f32 %f0, %f0, %f11;

    setp.ne.u32 %p2, %r2, 0;
    @%p2 bra LM2_EXIT;
    mul.wide.u32 %rd12, %r4, 4;
    add.u64 %rd13, %rd3, %rd12;
    st.global.f32 [%rd13], %f0;

LM2_EXIT:
    ret;
}

// ============================================================================
// 6. rmsnorm_fp32: Single-CTA (256 threads) warp-reduced RMSNorm
// ============================================================================
.visible .entry rmsnorm_fp32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_y,
    .param .u32 p_dim,
    .param .f32 p_eps
)
{
    .shared .align 8 .f64 smem[256];
    .shared .align 8 .f64 s_invRms;
    .reg .pred %p<5>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<10>;
    .reg .f64 %fd<8>;

    mov.u32 %r0, %tid.x;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r3, [p_dim];
    ld.param.f32 %f1, [p_eps];

    mov.f64 %fd0, 0d0000000000000000;
    mov.u32 %r4, %r0;
RMS_SUM:
    setp.ge.u32 %p0, %r4, %r3;
    @%p0 bra RMS_STORE;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f2, [%rd4];
    cvt.f64.f32 %fd2, %f2;
    fma.rn.f64 %fd0, %fd2, %fd2, %fd0;
    add.u32 %r4, %r4, 256;
    bra RMS_SUM;

RMS_STORE:
    mov.u32 %r6, smem;
    shl.b32 %r5, %r0, 3;
    add.u32 %r7, %r6, %r5;
    st.shared.f64 [%r7], %fd0;
    bar.sync 0;

    mov.u32 %r8, 128;
RMS_RED:
    setp.eq.u32 %p1, %r8, 0;
    @%p1 bra RMS_FINAL;
    setp.lt.u32 %p2, %r0, %r8;
    @!%p2 bra RMS_RED_SYNC;
    shl.b32 %r9, %r8, 3;
    add.u32 %r10, %r7, %r9;
    ld.shared.f64 %fd3, [%r7];
    ld.shared.f64 %fd4, [%r10];
    add.f64 %fd3, %fd3, %fd4;
    st.shared.f64 [%r7], %fd3;
RMS_RED_SYNC:
    bar.sync 0;
    shr.u32 %r8, %r8, 1;
    bra RMS_RED;

RMS_FINAL:
    setp.eq.u32 %p2, %r0, 0;
    @!%p2 bra RMS_SYNC2;
    ld.shared.f64 %fd4, [smem];
    cvt.rn.f64.u32 %fd5, %r3;
    div.rn.f64 %fd4, %fd4, %fd5;
    cvt.f64.f32 %fd6, %f1;
    add.f64 %fd4, %fd4, %fd6;
    mov.f64 %fd7, 0d0000000000000000;
    setp.gt.f64 %p4, %fd4, %fd7;
    mov.f64 %fd5, 0d0000000000000000;
    @!%p4 bra RMS_STORE_INV;
    sqrt.rn.f64 %fd4, %fd4;
    mov.f64 %fd7, 0d3FF0000000000000;
    div.rn.f64 %fd5, %fd7, %fd4;
RMS_STORE_INV:
    st.shared.f64 [s_invRms], %fd5;
RMS_SYNC2:
    bar.sync 0;

    ld.shared.f64 %fd7, [s_invRms];
    mov.u32 %r4, %r0;
RMS_APPLY:
    setp.ge.u32 %p3, %r4, %r3;
    @%p3 bra RMS_EXIT;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;
    ld.global.f32 %f2, [%rd4];
    ld.global.f32 %f8, [%rd5];
    cvt.f64.f32 %fd2, %f2;
    cvt.f64.f32 %fd3, %f8;
    mul.f64 %fd2, %fd2, %fd7;
    mul.f64 %fd2, %fd2, %fd3;
    cvt.rn.f32.f64 %f2, %fd2;
    st.global.f32 [%rd6], %f2;
    add.u32 %r4, %r4, 256;
    bra RMS_APPLY;

RMS_EXIT:
    ret;
}

// ============================================================================
// 7. swiglu_fp32: Fused SiLU(gate) * up
// ============================================================================
.visible .entry swiglu_fp32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_n
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<4>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<8>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r0, %r0, %r1, %r2;

    ld.param.u32 %r3, [p_n];
    setp.ge.u32 %p0, %r0, %r3;
    @%p0 bra SWI_EXIT;

    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u64 %rd2, [p_out];

    mul.wide.u32 %rd3, %r0, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;

    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    setp.lt.f32 %p1, %f0, 0f00000000;
    @%p1 bra SWI_NEG;
    mul.f32 %f2, %f0, 0fBFB8AA3B;
    ex2.approx.f32 %f3, %f2;
    add.f32 %f3, %f3, 0f3F800000;
    rcp.approx.f32 %f4, %f3;
    bra SWI_MUL;
SWI_NEG:
    mul.f32 %f2, %f0, 0f3FB8AA3B;
    ex2.approx.f32 %f3, %f2;
    add.f32 %f6, %f3, 0f3F800000;
    rcp.approx.f32 %f6, %f6;
    mul.f32 %f4, %f3, %f6;
SWI_MUL:
    mul.f32 %f5, %f0, %f4;
    mul.f32 %f5, %f5, %f1;
    st.global.f32 [%rd6], %f5;

SWI_EXIT:
    ret;
}

// ============================================================================
// 8. moe_weighted_accum_fp32: Fused dst[i] += weight * expertOut[i]
// ============================================================================
.visible .entry moe_weighted_accum_fp32(
    .param .u64 p_dst,
    .param .u64 p_expertOut,
    .param .f32 p_weight,
    .param .u32 p_n
)
{
    .reg .pred %p0;
    .reg .u32 %r<4>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r0, %r0, %r1, %r2;

    ld.param.u32 %r3, [p_n];
    setp.ge.u32 %p0, %r0, %r3;
    @%p0 bra ACC_EXIT;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_expertOut];
    ld.param.f32 %f0, [p_weight];

    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;

    ld.global.f32 %f1, [%rd3];
    ld.global.f32 %f2, [%rd4];
    fma.rn.f32 %f1, %f2, %f0, %f1;
    st.global.f32 [%rd3], %f1;

ACC_EXIT:
    ret;
}
""";
}
