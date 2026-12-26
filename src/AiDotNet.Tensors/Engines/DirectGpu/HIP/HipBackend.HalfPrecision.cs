// Copyright (c) CrowdTrainer LLC. All rights reserved.
// IGpuHalfFusedKernels implementation for the HIP/ROCm backend (issue #560):
// FP16 GEMM so MatrixMultiply<Half> runs on AMD GPUs instead of dropping to a
// scalar CPU fallback.

using System;
using AiDotNet.Tensors.Engines.Gpu;

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

/// <summary>
/// Half-precision GEMM dispatch for the <see cref="IGpuHalfFusedKernels"/>
/// capability interface, so the backend-agnostic
/// <c>DirectGpuTensorEngine.MatrixMultiply</c> FP16 path (issue #560) runs on
/// AMD ROCm GPUs. Mirrors the CUDA backend's contract and column-major
/// derivation, but through hipBLAS — the cuBLAS-compatible AMD library.
/// <para>
/// Both paths reuse the exact column-major argument ordering the backend's
/// existing <c>hipblasSgemm</c> GEMM uses (row-major <c>C = A·B</c> dispatched
/// as <c>C^T = B^T·A^T</c> with swapped m/n and B before A), so they inherit a
/// proven layout rather than re-deriving it.
/// </para>
/// </summary>
public sealed partial class HipBackend : IGpuHalfFusedKernels, IFp16ConvBatchedGemmBackend
{
    /// <inheritdoc/>
    /// <remarks>
    /// True when either hipBLAS can serve this exact GPU architecture or the direct HIP conversion
    /// and FP32 GEMM kernels can provide the all-GPU fallback.
    /// </remarks>
    public bool SupportsHgemm => HasVendorHalfGemm || HasDirectHalfGemmFallback;

    /// <inheritdoc/>
    /// <remarks>The fused backward requires two transposed <c>hipblasGemmEx</c> launches. The direct
    /// forward fallback does not claim this separate capability.</remarks>
    public bool SupportsFp16FusedBackward => HasVendorHalfGemm;

    private bool HasVendorHalfGemm => HipBlasReady;

    private bool HasDirectHalfGemmFallback =>
        _kernelCache.ContainsKey("convert_fp32_to_fp16") &&
        _kernelCache.ContainsKey("convert_fp16_to_fp32") &&
        (_scalarGemmF32 != IntPtr.Zero || _rdnaGemmWave32 != IntPtr.Zero || _mfmaGemmF32 != IntPtr.Zero);

    /// <inheritdoc/>
    /// <remarks>
    /// rocBLAS counterpart of <see cref="CUDA.CudaBackend.MatMulBackwardFp16Fused"/>: two transpose-free
    /// <c>hipblasGemmEx</c> launches (FP16 in, FP32 accumulate) with the same column-major derivation hipBLAS
    /// shares with cuBLAS. gradA[M,K] = gradC·Bᵀ → col-major (op=T on B, op=N on gradC; m=K,n=M,k=N);
    /// gradB[K,N] = Aᵀ·gradC → col-major (op=N on gradC, op=T on A; m=N,n=K,k=M).
    /// </remarks>
    public void MatMulBackwardFp16Fused(
        IGpuBuffer gradCFp16, IGpuBuffer aFp16, IGpuBuffer bFp16,
        IGpuBuffer gradAOut, IGpuBuffer gradBOut,
        int m, int n, int k, bool gradOutHalf)
    {
        if (gradCFp16 is null) throw new ArgumentNullException(nameof(gradCFp16));
        if (aFp16 is null) throw new ArgumentNullException(nameof(aFp16));
        if (bFp16 is null) throw new ArgumentNullException(nameof(bFp16));
        if (gradAOut is null) throw new ArgumentNullException(nameof(gradAOut));
        if (gradBOut is null) throw new ArgumentNullException(nameof(gradBOut));
        if (m <= 0) throw new ArgumentOutOfRangeException(nameof(m), "Dimensions must be positive.");
        if (n <= 0) throw new ArgumentOutOfRangeException(nameof(n), "Dimensions must be positive.");
        if (k <= 0) throw new ArgumentOutOfRangeException(nameof(k), "Dimensions must be positive.");
        EnsureFp16FusedBackwardSupported();

        var outType = gradOutHalf ? HipBlasNative.HipBlasDatatype.R_16F : HipBlasNative.HipBlasDatatype.R_32F;
        float alpha = 1.0f, beta = 0.0f;

        // gradA[M,K] = gradC · Bᵀ  →  col-major gradA[K,M] = Bᵀ_col · gradC_col.
        var sA = HipBlasNative.hipblasGemmEx(
            _hipblasHandle,
            HipBlasNative.HipBlasOperation.Transpose, HipBlasNative.HipBlasOperation.None,
            k, m, n,
            ref alpha,
            ((HipGpuBuffer)bFp16).Handle, HipBlasNative.HipBlasDatatype.R_16F, n,
            ((HipGpuBuffer)gradCFp16).Handle, HipBlasNative.HipBlasDatatype.R_16F, n,
            ref beta,
            ((HipGpuBuffer)gradAOut).Handle, outType, k,
            HipBlasNative.HipBlasDatatype.R_32F, HipBlasNative.HipBlasGemmAlgo.Default);
        if (sA != HipBlasNative.HipBlasStatus.Success)
            throw new InvalidOperationException($"hipblasGemmEx(MatMulBackwardFp16Fused gradA) failed: {sA}");

        // gradB[K,N] = Aᵀ · gradC  →  col-major gradB[N,K] = gradC_col · Aᵀ_col.
        var sB = HipBlasNative.hipblasGemmEx(
            _hipblasHandle,
            HipBlasNative.HipBlasOperation.None, HipBlasNative.HipBlasOperation.Transpose,
            n, k, m,
            ref alpha,
            ((HipGpuBuffer)gradCFp16).Handle, HipBlasNative.HipBlasDatatype.R_16F, n,
            ((HipGpuBuffer)aFp16).Handle, HipBlasNative.HipBlasDatatype.R_16F, k,
            ref beta,
            ((HipGpuBuffer)gradBOut).Handle, outType, n,
            HipBlasNative.HipBlasDatatype.R_32F, HipBlasNative.HipBlasGemmAlgo.Default);
        if (sB != HipBlasNative.HipBlasStatus.Success)
            throw new InvalidOperationException($"hipblasGemmEx(MatMulBackwardFp16Fused gradB) failed: {sB}");

        SyncHalfGemm();
    }

    /// <inheritdoc/>
    public void Hgemm(IGpuBuffer aFp16, IGpuBuffer bFp16, IGpuBuffer cFp16,
        int m, int n, int k)
    {
        ValidateHalfGemmArgs(aFp16, bFp16, cFp16, m, n, k);
        EnsureHalfGemmSupported();

        if (!HasVendorHalfGemm)
        {
            using var cFp32 = AllocateBuffer(checked(m * n));
            GemmFp16In32fOutDirect(aFp16, bFp16, cFp32, m, n, k);
            ConvertToFp16(cFp32, cFp16, checked(m * n));
            SyncHalfGemm();
            return;
        }

        // FP16 operands and output with an FP32 compute type (PyTorch's half matmul accumulates in FP32). hipblasHgemm
        // computes in FP16, where a partial sum stops growing at 2048 + 1.
        float alpha = 1.0f, beta = 0.0f;

        var status = HipBlasNative.hipblasGemmEx(
            _hipblasHandle,
            HipBlasNative.HipBlasOperation.None,
            HipBlasNative.HipBlasOperation.None,
            n, m, k,
            ref alpha,
            ((HipGpuBuffer)bFp16).Handle, HipBlasNative.HipBlasDatatype.R_16F, n,
            ((HipGpuBuffer)aFp16).Handle, HipBlasNative.HipBlasDatatype.R_16F, k,
            ref beta,
            ((HipGpuBuffer)cFp16).Handle, HipBlasNative.HipBlasDatatype.R_16F, n,
            HipBlasNative.HipBlasDatatype.R_32F,
            HipBlasNative.HipBlasGemmAlgo.Default);
        if (status != HipBlasNative.HipBlasStatus.Success)
            throw new InvalidOperationException($"hipblasGemmEx(FP16 in / FP16 out, FP32 compute) failed: {status}");

        SyncHalfGemm();
    }

    /// <inheritdoc/>
    public void GemmFp16In32fOut(IGpuBuffer aFp16, IGpuBuffer bFp16, IGpuBuffer cFp32,
        int m, int n, int k)
    {
        ValidateHalfGemmArgs(aFp16, bFp16, cFp32, m, n, k);
        EnsureHalfGemmSupported();

        if (!HasVendorHalfGemm)
        {
            GemmFp16In32fOutDirect(aFp16, bFp16, cFp32, m, n, k);
            return;
        }

        // Converted resident operands use float scratch buffers. Typed host
        // uploads use byte buffers with the same binary16 representation.
        if (aFp16 is not (HipGpuBuffer or HipGpuByteBuffer) || bFp16 is not (HipGpuBuffer or HipGpuByteBuffer))
            throw new ArgumentException("Half GEMM operands must be HIP buffers.");

        // FP32 alpha/beta (compute type = FP32). The accumulator is FP32 even
        // though A/B are FP16 — the standard AMP mixed-precision matmul.
        float alpha = 1.0f, beta = 0.0f;

        var status = HipBlasNative.hipblasGemmEx(
            _hipblasHandle,
            HipBlasNative.HipBlasOperation.None,
            HipBlasNative.HipBlasOperation.None,
            n, m, k,
            ref alpha,
            bFp16.Handle, HipBlasNative.HipBlasDatatype.R_16F, n,
            aFp16.Handle, HipBlasNative.HipBlasDatatype.R_16F, k,
            ref beta,
            ((HipGpuBuffer)cFp32).Handle, HipBlasNative.HipBlasDatatype.R_32F, n,
            HipBlasNative.HipBlasDatatype.R_32F,
            HipBlasNative.HipBlasGemmAlgo.Default);
        if (status != HipBlasNative.HipBlasStatus.Success)
            throw new InvalidOperationException($"hipblasGemmEx(FP16 in / FP32 out) failed: {status}");

        SyncHalfGemm();
    }

    /// <inheritdoc/>
    public void GemmFp16ConvBatched(IGpuBuffer weightsFp16, IGpuBuffer colFp16, IGpuBuffer output, int m, int pixels, int k,
        int batch, bool halfOutput)
    {
        if (weightsFp16 is null) throw new ArgumentNullException(nameof(weightsFp16));
        if (colFp16 is null) throw new ArgumentNullException(nameof(colFp16));
        if (output is null) throw new ArgumentNullException(nameof(output));
        if (m <= 0 || pixels <= 0 || k <= 0 || batch <= 0)
            throw new ArgumentException($"GEMM dims must be positive (M={m}, pixels={pixels}, K={k}, batch={batch}).");
        EnsureHalfGemmSupported();
        int n = checked(batch * pixels);
        if (!HasVendorHalfGemm)
        {
            // The direct path: widen, one FP32 GEMM over the batch ([M][batch][pixels]), then permute to NCHW.
            using var wFp32 = AllocateBuffer(checked(m * k));
            using var colFp32 = AllocateBuffer(checked(k * n));
            using var product = AllocateBuffer(checked(m * n));
            ConvertToFp32(weightsFp16, wFp32, checked(m * k));
            ConvertToFp32(colFp16, colFp32, checked(k * n));
            Gemm(wFp32, colFp32, product, m, n, k);
            if (!halfOutput)
            {
                Permute(product, output, new[] { m, batch, pixels }, new[] { 1, 0, 2 });
                return;
            }
            using var nchw = AllocateBuffer(checked(m * n));
            Permute(product, nchw, new[] { m, batch, pixels }, new[] { 1, 0, 2 });
            ConvertToFp16(nchw, output, checked(m * n));
            return;
        }

        float alpha = 1.0f, beta = 0.0f;
        // Row-major out_b[M, P] = W[M, K] @ col_b[K, P] is column-major out_b^T = col_b^T @ W^T: A is the image's col
        // slice (ld = batch * P, next image P on), B the shared weights (stride 0), C the image's NCHW block.
        var status = HipBlasNative.hipblasGemmStridedBatchedEx(
            _hipblasHandle,
            HipBlasNative.HipBlasOperation.None,
            HipBlasNative.HipBlasOperation.None,
            pixels, m, k,
            ref alpha,
            ((HipGpuBuffer)colFp16).Handle, HipBlasNative.HipBlasDatatype.R_16F, n, pixels,
            ((HipGpuBuffer)weightsFp16).Handle, HipBlasNative.HipBlasDatatype.R_16F, k, 0,
            ref beta,
            ((HipGpuBuffer)output).Handle,
            halfOutput ? HipBlasNative.HipBlasDatatype.R_16F : HipBlasNative.HipBlasDatatype.R_32F, pixels, (long)m * pixels,
            batch,
            HipBlasNative.HipBlasDatatype.R_32F,
            HipBlasNative.HipBlasGemmAlgo.Default);
        if (status != HipBlasNative.HipBlasStatus.Success)
            throw new InvalidOperationException($"hipblasGemmStridedBatchedEx(FP16 conv) failed: {status}");

        SyncHalfGemm();
    }

    private void EnsureHalfGemmSupported()
    {
        if (!SupportsHgemm)
            throw new NotSupportedException(
                "Half-precision GEMM requires either a compatible hipBLAS installation or the direct HIP conversion and GEMM kernels.");
    }

    private void EnsureFp16FusedBackwardSupported()
    {
        if (!SupportsFp16FusedBackward)
            throw new NotSupportedException(
                "The fused half-precision matrix-multiply backward pass requires a compatible hipBLAS installation; " +
                "the direct HIP forward-GEMM fallback does not support transposed fused gradients.");
    }

    private void GemmFp16In32fOutDirect(
        IGpuBuffer aFp16,
        IGpuBuffer bFp16,
        IGpuBuffer cFp32,
        int m,
        int n,
        int k)
    {
        // Without hipBLAS: the FP16 matrix-core GEMM (tuned MFMA on CDNA, WMMA on RDNA3/4; #1747) reads the half
        // operands directly. It declines when switched off, unsupported or not verified on this device.
        if (HipMfmaTunedKernel.Supports(_architecture, MatrixCoreGemmInput.Float16)
                ? TryTunedMfmaGemm(MatrixCoreGemmInput.Float16, aFp16, bFp16, cFp32, m, n, k, 1f, 0f, _stream, synchronize: true)
                : TryWmmaGemm(MatrixCoreGemmInput.Float16, aFp16, bFp16, cFp32, m, n, k, 1f, 0f))
            return;

        using var aFp32 = AllocateBuffer(checked(m * k));
        using var bFp32 = AllocateBuffer(checked(k * n));
        ConvertToFp32(aFp16, aFp32, checked(m * k));
        ConvertToFp32(bFp16, bFp32, checked(k * n));
        Gemm(aFp32, bFp32, cFp32, m, n, k);
    }

    private void SyncHalfGemm()
    {
        // Match the backend's synchronous GEMM contract: callers expect the
        // result ready on return, not in-flight on the stream.
        var sync = HipNativeBindings.hipStreamSynchronize(_stream);
        HipNativeBindings.CheckError(sync, "hipStreamSynchronize (hipBLAS half GEMM)");
    }

    private static void ValidateHalfGemmArgs(IGpuBuffer a, IGpuBuffer b, IGpuBuffer c,
        int m, int n, int k)
    {
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (c is null) throw new ArgumentNullException(nameof(c));
        // Report the offending dimension by name (mirrors the CUDA backend).
        if (m <= 0) throw new ArgumentOutOfRangeException(nameof(m), "Dimensions must be positive.");
        if (n <= 0) throw new ArgumentOutOfRangeException(nameof(n), "Dimensions must be positive.");
        if (k <= 0) throw new ArgumentOutOfRangeException(nameof(k), "Dimensions must be positive.");
    }
    // #1650/#638 FP16 conv im2col (the industry conv-as-GEMM path): fused im2col + FP32->FP16 into a [K,N] half
    // buffer (im2col_kn_fp16hw in HipFp16Kernels), paired with GemmFp16In32fOut (hipBLAS) on the MFMA units.
    // Available only when the FP16 kernel module compiled (hiprtc + hip_fp16.h); else the engine keeps FP32 conv.
    /// <inheritdoc/>
    public bool Fp16Im2colAvailable => _fp16Module != IntPtr.Zero && _kernelCache.ContainsKey("im2col_kn_fp16hw");

    /// <inheritdoc/>
    public unsafe void Im2colKNFp16(IGpuBuffer input, IGpuBuffer outputHalf,
        int batch, int channels, int height, int width,
        int kernelH, int kernelW, int strideH, int strideW, int padH, int padW, int dilationH, int dilationW)
    {
        if (!_kernelCache.TryGetValue("im2col_kn_fp16hw", out var k))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: im2col_kn_fp16hw");
        // #671 review: validate at the public entry (the rest of this backend does) — null/foreign buffers,
        // a zero stride/dilation (divide-by-zero), and a non-positive output extent (negative elems cast to a
        // huge uint grid) would otherwise pass invalid pointers/launch sizes into hipModuleLaunchKernel.
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (outputHalf is null) throw new ArgumentNullException(nameof(outputHalf));
        if (batch <= 0) throw new ArgumentOutOfRangeException(nameof(batch), "Dimensions must be positive.");
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels), "Dimensions must be positive.");
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height), "Dimensions must be positive.");
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width), "Dimensions must be positive.");
        if (kernelH <= 0) throw new ArgumentOutOfRangeException(nameof(kernelH), "Dimensions must be positive.");
        if (kernelW <= 0) throw new ArgumentOutOfRangeException(nameof(kernelW), "Dimensions must be positive.");
        if (strideH <= 0) throw new ArgumentOutOfRangeException(nameof(strideH), "Stride must be positive.");
        if (strideW <= 0) throw new ArgumentOutOfRangeException(nameof(strideW), "Stride must be positive.");
        if (dilationH <= 0) throw new ArgumentOutOfRangeException(nameof(dilationH), "Dilation must be positive.");
        if (dilationW <= 0) throw new ArgumentOutOfRangeException(nameof(dilationW), "Dilation must be positive.");
        if (padH < 0) throw new ArgumentOutOfRangeException(nameof(padH), "Padding must be non-negative.");
        if (padW < 0) throw new ArgumentOutOfRangeException(nameof(padW), "Padding must be non-negative.");
        IntPtr inputPtr = input.Handle, outputPtr = outputHalf.Handle;
        int outH = (height + 2 * padH - ((kernelH - 1) * dilationH + 1)) / strideH + 1;
        int outW = (width + 2 * padW - ((kernelW - 1) * dilationW + 1)) / strideW + 1;
        if (outH <= 0 || outW <= 0)
            throw new ArgumentException(
                $"Convolution output size is non-positive (outH={outH}, outW={outW}); check kernel/stride/pad/dilation vs input size.");
        int totalPatches = batch * outH * outW;
        void** a = stackalloc void*[16];
        a[0] = &inputPtr; a[1] = &outputPtr;
        a[2] = &batch; a[3] = &channels; a[4] = &height; a[5] = &width;
        a[6] = &kernelH; a[7] = &kernelW; a[8] = &strideH; a[9] = &strideW;
        a[10] = &padH; a[11] = &padW; a[12] = &dilationH; a[13] = &dilationW; a[14] = &outH; a[15] = &outW;
        long elems = (long)totalPatches * (channels * kernelH * kernelW); // N*K threads (one per col element)
        if (elems > int.MaxValue)
            throw new NotSupportedException($"FP16 im2col work size {elems} exceeds the launch limit.");
        uint grid = (uint)((elems + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(k, grid, DefaultBlockSize, a);
    }

}
