// Copyright (c) CrowdTrainer LLC. All rights reserved.
// IDirectGpuBackend fused kernel implementations for VulkanBackend.
// Dispatches to runtime-compiled GLSL compute shaders via VulkanGlslCompiler (libshaderc).

using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

public sealed partial class VulkanBackend
{
    /// <summary>Reinterpret float bits as uint (net471-safe alternative to BitConverter.SingleToUInt32Bits).</summary>
    private static unsafe uint FloatBits(float value) { return *(uint*)&value; }

    #region Fused Reductions

    // Reduce* methods: dispatch 1 workgroup, push {outerSize=1, reduceSize=sz}
    public void ReduceMean(IGpuBuffer i, IGpuBuffer o, int sz) => GlslUnaryOp(VulkanGlslKernels.MeanAxis, i, o, 1, new uint[] { 1, (uint)sz }, 2 * sizeof(uint));
    private const int RowReductionWorkgroupSize = 256;
    private const int MaxRowReductionOuterSize = int.MaxValue / RowReductionWorkgroupSize;

    // Axis methods: dispatch os workgroups, push {outerSize=os, reduceSize=rs}
    public void VarianceAxis(IGpuBuffer i, IGpuBuffer o, int os, int rs)
    {
        if (os <= 0 || rs <= 0) return;
        if (os > MaxRowReductionOuterSize)
            throw new NotSupportedException($"Vulkan VarianceAxis outerSize {os} exceeds maximum workgroup dispatch limit ({MaxRowReductionOuterSize}).");
        GlslUnaryOp(VulkanGlslKernels.VarianceAxis, i, o, os * RowReductionWorkgroupSize, new uint[] { (uint)os, (uint)rs }, 2 * sizeof(uint));
    }
    public void StdAxis(IGpuBuffer i, IGpuBuffer o, int os, int rs)
    {
        if (os <= 0 || rs <= 0) return;
        if (os > MaxRowReductionOuterSize)
            throw new NotSupportedException($"Vulkan StdAxis outerSize {os} exceeds maximum workgroup dispatch limit ({MaxRowReductionOuterSize}).");
        GlslUnaryOp(VulkanGlslKernels.StdAxis, i, o, os * RowReductionWorkgroupSize, new uint[] { (uint)os, (uint)rs }, 2 * sizeof(uint));
    }
    public void ProductAxis(IGpuBuffer i, IGpuBuffer o, int os, int rs) => GlslUnaryOp(VulkanGlslKernels.ProductAxis, i, o, os, new uint[] { (uint)os, (uint)rs }, 2 * sizeof(uint));
    public void NormAxis(IGpuBuffer i, IGpuBuffer o, int os, int rs) => GlslUnaryOp(VulkanGlslKernels.NormAxis, i, o, os, new uint[] { (uint)os, (uint)rs }, 2 * sizeof(uint));
    public void LogSumExpAxis(IGpuBuffer i, IGpuBuffer o, int os, int rs) => GlslUnaryOp(VulkanGlslKernels.LogSumExpAxis, i, o, os, new uint[] { (uint)os, (uint)rs }, 2 * sizeof(uint));
    public void CumSumAxis(IGpuBuffer i, IGpuBuffer o, int os, int isz) => GlslUnaryOp(VulkanGlslKernels.CumSumAxis, i, o, os, new uint[] { (uint)os, (uint)isz }, 2 * sizeof(uint));
    // Scalar ops: push {scalar_as_uint_bits, size}
    public void ScalarMinusTensor(IGpuBuffer i, IGpuBuffer o, float sc, int sz) => GlslUnaryOp(VulkanGlslKernels.ScalarMinusTensor, i, o, sz, new uint[] { FloatBits(sc), (uint)sz }, sizeof(float) + sizeof(uint));
    /// <summary>In-place multiply of every element of <paramref name="buffer"/> by the device-resident
    /// scalar at <paramref name="scalar"/>[0]. Vulkan counterpart of the CUDA scale_by_device_scalar
    /// (the in-place buffer is bound as both the read input A and the write output C).</summary>
    public void ScaleByDeviceScalar(IGpuBuffer buffer, IGpuBuffer scalar, int size)
    {
        if (size <= 0) return;
        GlslBinaryOp(VulkanGlslKernels.ScaleByDeviceScalar, buffer, scalar, buffer, size, new uint[] { (uint)size }, sizeof(uint));
    }
    public void NormalizeL2(IGpuBuffer i, IGpuBuffer o, int os, int isz) => GlslUnaryOp(VulkanGlslKernels.NormalizeL2, i, o, os, new uint[] { (uint)os, (uint)isz }, 2 * sizeof(uint));
    // Backward: dispatch os*rs workgroups, push {outerSize, reduceSize}
    public void ReduceSumBackward(IGpuBuffer go, IGpuBuffer gi, int os, int rs) => GlslUnaryOp(VulkanGlslKernels.ReduceSumBackwardGlsl, go, gi, os * rs, new uint[] { (uint)os, (uint)rs }, 2 * sizeof(uint));
    public void ReduceMeanBackward(IGpuBuffer go, IGpuBuffer gi, int os, int rs) => GlslUnaryOp(VulkanGlslKernels.ReduceMeanBackwardGlsl, go, gi, os * rs, new uint[] { (uint)os, (uint)rs }, 2 * sizeof(uint));



    public void ReduceLogVariance(IGpuBuffer i, IGpuBuffer o, int os, int rs) => GlslUnaryOp(VulkanGlslKernels.LogVarianceAxis, i, o, os, new uint[] { (uint)os, (uint)rs }, 2 * sizeof(uint));


    #endregion

    #region Fused Broadcast / Scalar

    public void BroadcastAddLast(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int os, int isz) => BroadcastLastOp(VulkanGlslKernels.BroadcastAddLast, VulkanGlslKernels.BroadcastAddLastVec4, a, b, o, os, isz);
    public void BroadcastSubLast(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int os, int isz) => BroadcastLastOp(VulkanGlslKernels.BroadcastSubLast, VulkanGlslKernels.BroadcastSubLastVec4, a, b, o, os, isz);
    public void BroadcastMulLast(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int os, int isz) => BroadcastLastOp(VulkanGlslKernels.BroadcastMulLast, VulkanGlslKernels.BroadcastMulLastVec4, a, b, o, os, isz);
    public void BroadcastDivLast(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int os, int isz) => BroadcastLastOp(VulkanGlslKernels.BroadcastDivLast, VulkanGlslKernels.BroadcastDivLastVec4, a, b, o, os, isz);
    private void BroadcastLastOp(string scalarShader, string vec4Shader, IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int os, int isz)
    {
        if (os <= 0 || isz <= 0) return;
        if ((isz & 3) == 0)
        {
            int isz4 = isz >> 2;
            GlslBinaryOp(vec4Shader, a, b, o, checked(os * isz4), new uint[] { (uint)os, (uint)isz4 }, 2 * sizeof(uint));
            return;
        }
        GlslBinaryOp(scalarShader, a, b, o, os * isz, new uint[] { (uint)os, (uint)isz }, 2 * sizeof(uint));
    }
    public void BroadcastAddFirst(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int os, int isz) => GlslBinaryOp(VulkanGlslKernels.BroadcastAddFirst, a, b, o, os * isz, new uint[] { (uint)os, (uint)isz }, 2 * sizeof(uint));
    public void BroadcastMulFirst(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int os, int isz) => GlslBinaryOp(VulkanGlslKernels.BroadcastMulFirst, a, b, o, os * isz, new uint[] { (uint)os, (uint)isz }, 2 * sizeof(uint));
    public void AddScalar(IGpuBuffer i, IGpuBuffer o, float sc, int sz) => GlslUnaryOp(VulkanGlslKernels.AddScalar, i, o, sz, new uint[] { FloatBits(sc), (uint)sz }, sizeof(float) + sizeof(uint));
    public void SubScalar(IGpuBuffer i, IGpuBuffer o, float sc, int sz) => GlslUnaryOp(VulkanGlslKernels.SubScalar, i, o, sz, new uint[] { FloatBits(sc), (uint)sz }, sizeof(float) + sizeof(uint));
    public void DivScalar(IGpuBuffer i, IGpuBuffer o, float sc, int sz) => GlslUnaryOp(VulkanGlslKernels.DivScalar, i, o, sz, new uint[] { FloatBits(sc), (uint)sz }, sizeof(float) + sizeof(uint));
    public void PowScalar(IGpuBuffer i, IGpuBuffer o, float ex, int sz) => GlslUnaryOp(VulkanGlslKernels.PowScalar, i, o, sz, new uint[] { FloatBits(ex), (uint)sz }, sizeof(float) + sizeof(uint));
    public void FracKernel(IGpuBuffer i, IGpuBuffer o, int sz) => GlslUnaryOp(VulkanGlslKernels.FracKernel, i, o, sz, new uint[] { (uint)sz }, sizeof(uint));
    public void ClipKernel(IGpuBuffer i, IGpuBuffer o, float mn, float mx, int sz) => GlslUnaryOp(VulkanGlslKernels.ClipKernel, i, o, sz, new uint[] { FloatBits(mn), FloatBits(mx), (uint)sz }, 2 * sizeof(float) + sizeof(uint));
    public void RsqrtKernel(IGpuBuffer i, IGpuBuffer o, int sz) => GlslUnaryOp(VulkanGlslKernels.RsqrtKernel, i, o, sz, new uint[] { (uint)sz }, sizeof(uint));

    public void SinCosKernel(IGpuBuffer i, IGpuBuffer so, IGpuBuffer co, int sz)
    {
        // SinCos requires 1 input → 2 outputs; use GlslUnaryOp for each separately
        GlslUnaryOp(VulkanGlslKernels.SinKernel, i, so, sz, new uint[] { (uint)sz }, sizeof(uint));
        GlslUnaryOp(VulkanGlslKernels.CosKernel, i, co, sz, new uint[] { (uint)sz }, sizeof(uint));
    }

    public void EqualsKernel(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int sz) => GlslBinaryOp(VulkanGlslKernels.EqualsKernel, a, b, o, sz, new uint[] { (uint)sz }, sizeof(uint));
    public void NotEqualsKernel(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int sz) => GlslBinaryOp(VulkanGlslKernels.NotEqualsKernel, a, b, o, sz, new uint[] { (uint)sz }, sizeof(uint));
    // IEEE classify (isnan/isinf/isfinite): a real Vulkan GLSL/SPIR-V kernel is a HW-validation
    // follow-up; the engine catches this and falls back to the correct CPU path until then.
    public void ClassifyFloat(IGpuBuffer A, IGpuBuffer C, int mode, int size)
    {
        GlslDispatchN(VulkanAuditKernels.ClassifyFloat, size,
            new IGpuBuffer[] { A, C },
            new uint[] { (uint)mode, (uint)size });
    }
    public void TakeAlongDim(IGpuBuffer input, IGpuBuffer indices, IGpuBuffer output, int outerSize, int axisOut, int innerSize, int axisIn)
    {
        GlslDispatchN(VulkanAuditKernels.TakeAlongDimF, outerSize*axisOut*innerSize,
            new IGpuBuffer[] { input, indices, output },
            new uint[] { (uint)outerSize, (uint)axisOut, (uint)innerSize, (uint)axisIn });
    }
    public void Cross3(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int outerSize, int innerSize)
    {
        GlslDispatchN(VulkanAuditKernels.Cross3, outerSize*innerSize,
            new IGpuBuffer[] { a, b, output },
            new uint[] { (uint)outerSize, (uint)innerSize });
    }
    public void Ldexp(IGpuBuffer input, IGpuBuffer exponents, IGpuBuffer output, int size)
    {
        GlslDispatchN(VulkanAuditKernels.Ldexp, size,
            new IGpuBuffer[] { input, exponents, output },
            new uint[] { (uint)size });
    }
    public void Kron2D(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int am, int an, int bp, int bq)
    {
        GlslDispatchN(VulkanAuditKernels.Kron2d, (am*bp)*(an*bq),
            new IGpuBuffer[] { a, b, output },
            new uint[] { (uint)am, (uint)an, (uint)bp, (uint)bq });
    }
    public void SearchSorted(IGpuBuffer sortedSeq, IGpuBuffer values, IGpuBuffer output, int seqLen, int numValues, int right)
    {
        GlslDispatchN(VulkanAuditKernels.SearchSorted, numValues,
            new IGpuBuffer[] { sortedSeq, values, output },
            new uint[] { (uint)seqLen, (uint)numValues, (uint)right });
    }
    public void NextAfter(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size)
    {
        GlslDispatchN(VulkanAuditKernels.NextAfter, size,
            new IGpuBuffer[] { a, b, output },
            new uint[] { (uint)size });
    }
    public void IndexWrite(IGpuBuffer output, IGpuBuffer indices, IGpuBuffer source, float fillValue, int mode, int outerSize, int idxAxis, int innerSize, int dstAxis)
    {
        GlslDispatchN(VulkanAuditKernels.IndexWrite, outerSize*dstAxis*innerSize,
            new IGpuBuffer[] { output, indices, source },
            new uint[] { FloatBits(fillValue), (uint)mode, (uint)outerSize, (uint)idxAxis, (uint)innerSize, (uint)dstAxis });
    }
    public void CDist(IGpuBuffer x1, IGpuBuffer x2, IGpuBuffer output, int m, int n, int d, float p)
    {
        p = AiDotNet.Tensors.Engines.DirectGpuTensorEngine.KernelNormOrder(p);
        GlslDispatchN(VulkanAuditKernels.Cdist, m*n,
            new IGpuBuffer[] { x1, x2, output },
            new uint[] { (uint)m, (uint)n, (uint)d, FloatBits(p) });
    }
    public void PDist(IGpuBuffer input, IGpuBuffer output, int n, int d, float p)
    {
        p = AiDotNet.Tensors.Engines.DirectGpuTensorEngine.KernelNormOrder(p);
        GlslDispatchN(VulkanAuditKernels.Pdist, n*n,
            new IGpuBuffer[] { input, output },
            new uint[] { (uint)n, (uint)d, FloatBits(p) });
    }
    public void Histc(IGpuBuffer input, IGpuBuffer hist, int n, int bins, float mn, float mx)
    {
        GlslDispatchN(VulkanAuditKernels.Histc, n,
            new IGpuBuffer[] { input, hist },
            new uint[] { (uint)n, (uint)bins, FloatBits(mn), FloatBits(mx) });
    }
    public void BitonicStep(IGpuBuffer values, IGpuBuffer indices, int rowLen, int k, int j, int numRows, int descending)
    {
        GlslDispatchN(VulkanAuditKernels.BitonicStep, numRows*rowLen,
            new IGpuBuffer[] { values, indices },
            new uint[] { (uint)rowLen, (uint)k, (uint)j, (uint)numRows, (uint)descending });
    }
    public void CopyRows(IGpuBuffer src, IGpuBuffer dst, int srcRowLen, int dstRowLen, int numRows, int copyLen)
    {
        GlslDispatchN(VulkanAuditKernels.CopyRows, numRows*copyLen,
            new IGpuBuffer[] { src, dst },
            new uint[] { (uint)srcRowLen, (uint)dstRowLen, (uint)numRows, (uint)copyLen });
    }
    public void Int32ToFloat(IGpuBuffer raw, IGpuBuffer output, int n)
    {
        if (GpuBufferCapacity.IsEmptyLaunch(n)) return; GpuBufferCapacity.Require(raw, n, nameof(raw)); GpuBufferCapacity.Require(output, n, nameof(output));
        GlslDispatchN(VulkanAuditKernels.Int32ToFloat, n,
            new IGpuBuffer[] { raw, output },
            new uint[] { (uint)n });
    }
    public void ScatterPositions(IGpuBuffer output, int srcDim, int inner, int n)
    {
        if (GpuBufferCapacity.IsEmptyLaunch(n)) return; GpuBufferCapacity.RequirePositions(output, srcDim, inner, n);
        GlslDispatchN(VulkanAuditKernels.ScatterPositions, n,
            new IGpuBuffer[] { output },
            new uint[] { (uint)srcDim, (uint)inner, (uint)n });
    }
    public void IotaPad(IGpuBuffer idx, int l, int p, int numRows)
    {
        GlslDispatchN(VulkanAuditKernels.IotaPad, numRows*p,
            new IGpuBuffer[] { idx },
            new uint[] { (uint)l, (uint)p, (uint)numRows });
    }
    public void Rwkv7Forward(IGpuBuffer r, IGpuBuffer kappa, IGpuBuffer kTilde, IGpuBuffer v, IGpuBuffer decayLogit, IGpuBuffer iclRate, IGpuBuffer output, IGpuBuffer sbuf, int batch, int seqLen, int modelDim, int numHeads, int headDim)
    {
        GlslDispatchN(VulkanAuditKernels.Rwkv7Forward, batch*numHeads,
            new IGpuBuffer[] { r, kappa, kTilde, v, decayLogit, iclRate, output, sbuf },
            new uint[] { (uint)batch, (uint)seqLen, (uint)modelDim, (uint)numHeads, (uint)headDim });
    }
    public void HierarchicalSoftmaxPaths(IGpuBuffer acts, IGpuBuffer output, int rows, int treeDepth, int numClasses)
    {
        GlslDispatchN(VulkanAuditKernels.HsoftmaxPaths, rows*numClasses,
            new IGpuBuffer[] { acts, output },
            new uint[] { (uint)rows, (uint)treeDepth, (uint)numClasses });
    }
    public void IsIn(IGpuBuffer elements, IGpuBuffer sortedTest, IGpuBuffer mask, int numElements, int testLen)
    {
        GlslDispatchN(VulkanAuditKernels.Isin, numElements,
            new IGpuBuffer[] { elements, sortedTest, mask },
            new uint[] { (uint)numElements, (uint)testLen });
    }
    public void CopyBlock2D(IGpuBuffer block, IGpuBuffer output, int blockRows, int blockCols, int totalCols, int rowOff, int colOff)
    {
        GlslDispatchN(VulkanAuditKernels.CopyBlock2d, blockRows*blockCols,
            new IGpuBuffer[] { block, output },
            new uint[] { (uint)blockRows, (uint)blockCols, (uint)totalCols, (uint)rowOff, (uint)colOff });
    }
    public void Zeta(IGpuBuffer x, IGpuBuffer q, IGpuBuffer output, int size)
    {
        GlslDispatchN(VulkanAuditKernels.Zeta, size,
            new IGpuBuffer[] { x, q, output },
            new uint[] { (uint)size });
    }
    public void Polygamma(IGpuBuffer x, IGpuBuffer output, int n, int size)
    {
        GlslDispatchN(VulkanAuditKernels.Polygamma, size,
            new IGpuBuffer[] { x, output },
            new uint[] { (uint)n, (uint)size });
    }
    public void ShiftedDiff(IGpuBuffer x, IGpuBuffer mask, int n)
    {
        GlslDispatchN(VulkanAuditKernels.ShiftedDiff, n,
            new IGpuBuffer[] { x, mask },
            new uint[] { (uint)n });
    }
    public void ReflectPad1d(IGpuBuffer input, IGpuBuffer output, int batch, int l, int lp, int pad)
    {
        GlslDispatchN(VulkanAuditKernels.ReflectPad1d, batch*lp,
            new IGpuBuffer[] { input, output },
            new uint[] { (uint)batch, (uint)l, (uint)lp, (uint)pad });
    }
    public void StftMagPhase(IGpuBuffer padded, IGpuBuffer window, IGpuBuffer mag, IGpuBuffer phase, int batch, int lp, int nFft, int hop, int numFrames, int numFreqs)
    {
        GlslDispatchN(VulkanAuditKernels.StftMagPhase, batch*numFreqs*numFrames,
            new IGpuBuffer[] { padded, window, mag, phase },
            new uint[] { (uint)batch, (uint)lp, (uint)nFft, (uint)hop, (uint)numFrames, (uint)numFreqs });
    }
    public void PhaseVocoder(IGpuBuffer mag, IGpuBuffer phase, IGpuBuffer newMag, IGpuBuffer newPhase, int leading, int numFrames, int numFreqs, int outFrames, float rate)
    {
        GlslDispatchN(VulkanAuditKernels.PhaseVocoder, leading*numFreqs,
            new IGpuBuffer[] { mag, phase, newMag, newPhase },
            new uint[] { (uint)leading, (uint)numFrames, (uint)numFreqs, (uint)outFrames, FloatBits(rate) });
    }
    public void BuildSpectrum(IGpuBuffer mag, IGpuBuffer phase, IGpuBuffer specRe, IGpuBuffer specIm, int batch, int numFreqs, int numFrames, int nFft)
    {
        GlslDispatchN(VulkanAuditKernels.BuildSpectrum, batch*numFrames,
            new IGpuBuffer[] { mag, phase, specRe, specIm },
            new uint[] { (uint)batch, (uint)numFreqs, (uint)numFrames, (uint)nFft });
    }
    public void IstftFromSpectrum(IGpuBuffer specRe, IGpuBuffer specIm, IGpuBuffer window, IGpuBuffer result, IGpuBuffer windowSum, int batch, int numFrames, int nFft, int hop, int outputLength, int center)
    {
        GlslDispatchN(VulkanAuditKernels.IstftFromSpectrum, batch*outputLength,
            new IGpuBuffer[] { specRe, specIm, window, result, windowSum },
            new uint[] { (uint)batch, (uint)numFrames, (uint)nFft, (uint)hop, (uint)outputLength, (uint)center });
    }
    // A disposed operand's storage is parked in the pool, not freed, so its handle still binds: the launch would read or
    // write whichever tensor the next allocation of that size handed it to. Refuse before recording, as OpenCL, CUDA
    // and HIP do.
    private static void RequireLiveStftBuffers(params IGpuBuffer[] buffers)
    {
        foreach (var buffer in buffers)
            if (AsVulkan(buffer).IsDisposed)
                throw new ObjectDisposedException(nameof(IGpuBuffer), "An STFT backward operand was released before launch.");
    }
    public void StftBackwardFrames(IGpuBuffer grad, IGpuBuffer magnitude, IGpuBuffer phase, IGpuBuffer frameGrad, int batch, int nFft, int numFrames, int numFreqs, int phaseTarget)
    {
        RequireLiveStftBuffers(grad, magnitude, phase, frameGrad);
        GlslDispatchN(VulkanAuditKernels.StftBackwardFrames, GpuBufferCapacity.RequireStftFrames(grad, magnitude, phase, frameGrad, batch, nFft, numFrames, numFreqs, phaseTarget),
            new IGpuBuffer[] { grad, magnitude, phase, frameGrad },
            new uint[] { (uint)batch, (uint)nFft, (uint)numFrames, (uint)numFreqs, (uint)phaseTarget });
    }
    public void StftBackwardSignal(IGpuBuffer frameGrad, IGpuBuffer window, IGpuBuffer gradSignal, int batch, int length, int pad, int nFft, int hop, int numFrames)
    {
        RequireLiveStftBuffers(frameGrad, window, gradSignal);
        GlslDispatchN(VulkanAuditKernels.StftBackwardSignal, GpuBufferCapacity.RequireStftSignal(frameGrad, window, gradSignal, batch, length, pad, nFft, hop, numFrames),
            new IGpuBuffer[] { frameGrad, window, gradSignal },
            new uint[] { (uint)batch, (uint)length, (uint)pad, (uint)nFft, (uint)hop, (uint)numFrames });
    }
    public void StftBackwardWindow(IGpuBuffer frameGrad, IGpuBuffer signal, IGpuBuffer gradWindow, int batch, int length, int pad, int nFft, int hop, int numFrames)
    {
        RequireLiveStftBuffers(frameGrad, signal, gradWindow);
        GlslDispatchN(VulkanAuditKernels.StftBackwardWindow, GpuBufferCapacity.RequireStftWindow(frameGrad, signal, gradWindow, batch, length, pad, nFft, hop, numFrames),
            new IGpuBuffer[] { frameGrad, signal, gradWindow },
            new uint[] { (uint)batch, (uint)length, (uint)pad, (uint)nFft, (uint)hop, (uint)numFrames });
    }
    public void IstftNormalize(IGpuBuffer result, IGpuBuffer windowSum, int total)
    {
        GlslDispatchN(VulkanAuditKernels.IstftNormalize, total,
            new IGpuBuffer[] { result, windowSum },
            new uint[] { (uint)total });
    }
    public void HistogramDD(IGpuBuffer samples, IGpuBuffer hist, IGpuBuffer bins, IGpuBuffer mins, IGpuBuffer maxs, int n, int d)
    {
        GlslDispatchN(VulkanAuditKernels.Histogramdd, n,
            new IGpuBuffer[] { samples, hist, bins, mins, maxs },
            new uint[] { (uint)n, (uint)d });
    }
    public void MasksToBoxes(IGpuBuffer masks, IGpuBuffer output, int n, int h, int w)
    {
        GlslDispatchN(VulkanAuditKernels.MasksToBoxes, n,
            new IGpuBuffer[] { masks, output },
            new uint[] { (uint)n, (uint)h, (uint)w });
    }
    public void PairwiseIou(IGpuBuffer boxes, IGpuBuffer iou, int n)
    {
        GlslDispatchN(VulkanAuditKernels.PairwiseIou, n*n,
            new IGpuBuffer[] { boxes, iou },
            new uint[] { (uint)n });
    }
    public void LogicalOp(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int mode, int n)
    {
        GlslDispatchN(VulkanAuditKernels.LogicalOp, n,
            new IGpuBuffer[] { a, b, output },
            new uint[] { (uint)mode, (uint)n });
    }
    public void LogicalNot(IGpuBuffer a, IGpuBuffer output, int n)
    {
        GlslDispatchN(VulkanAuditKernels.LogicalNot, n,
            new IGpuBuffer[] { a, output },
            new uint[] { (uint)n });
    }
    public void GridSampleBackwardInputNhwc(IGpuBuffer gradOut, IGpuBuffer grid, IGpuBuffer gradIn, int batch, int h, int w, int c, int outH, int outW)
    {
        GlslDispatchN(VulkanAuditKernels.GridsampleBackwardInput, batch*outH*outW*c,
            new IGpuBuffer[] { gradOut, grid, gradIn },
            new uint[] { (uint)batch, (uint)h, (uint)w, (uint)c, (uint)outH, (uint)outW });
    }
    public void GridSampleBackwardGridNhwc(IGpuBuffer gradOut, IGpuBuffer input, IGpuBuffer grid, IGpuBuffer gradGrid, int batch, int h, int w, int c, int outH, int outW)
    {
        GlslDispatchN(VulkanAuditKernels.GridsampleBackwardGrid, batch*outH*outW,
            new IGpuBuffer[] { gradOut, input, grid, gradGrid },
            new uint[] { (uint)batch, (uint)h, (uint)w, (uint)c, (uint)outH, (uint)outW });
    }
    public void ScatterReduce(IGpuBuffer output, IGpuBuffer source, IGpuBuffer index, int outerSize, int srcDim, int dstDim, int innerSize, int mode)
    {
        GlslDispatchN(VulkanAuditKernels.ScatterReduce, outerSize*srcDim*innerSize,
            new IGpuBuffer[] { output, source, index },
            new uint[] { (uint)outerSize, (uint)srcDim, (uint)dstDim, (uint)innerSize, (uint)mode });
    }
    public void Unfold(IGpuBuffer src, IGpuBuffer dst, int outerSize, int dimSize, int innerSize, int nWindows, int size, int step)
    {
        GlslDispatchN(VulkanAuditKernels.Unfold, outerSize*nWindows*innerSize*size,
            new IGpuBuffer[] { src, dst },
            new uint[] { (uint)outerSize, (uint)dimSize, (uint)innerSize, (uint)nWindows, (uint)size, (uint)step });
    }

    #endregion

    #region Fused Gated Activations

    public void GluForward(IGpuBuffer i, IGpuBuffer o, int os, int hd) => GlslUnaryOp(VulkanGlslKernels.GluForward, i, o, os * hd, new uint[] { (uint)os, (uint)hd }, 2 * sizeof(uint));
    public void GeGluForward(IGpuBuffer i, IGpuBuffer o, int os, int hd) => GlslUnaryOp(VulkanGlslKernels.GeGluForward, i, o, os * hd, new uint[] { (uint)os, (uint)hd }, 2 * sizeof(uint));
    public void ReGluForward(IGpuBuffer i, IGpuBuffer o, int os, int hd) => GlslUnaryOp(VulkanGlslKernels.ReGluForward, i, o, os * hd, new uint[] { (uint)os, (uint)hd }, 2 * sizeof(uint));
    public void SwiGluForward(IGpuBuffer i, IGpuBuffer o, int os, int hd)
    {
        if (TryServingDecodeSwiGlu(i, o, os, hd))
            return;
        GlslUnaryOp(VulkanGlslKernels.SwiGluForward, i, o, os * hd, new uint[] { (uint)os, (uint)hd }, 2 * sizeof(uint));
    }
    public void ReluDerivative(IGpuBuffer i, IGpuBuffer o, int sz) => GlslUnaryOp(VulkanGlslKernels.ReluDerivative, i, o, sz, new uint[] { (uint)sz }, sizeof(uint));
    public void SigmoidDerivative(IGpuBuffer i, IGpuBuffer o, int sz) => GlslUnaryOp(VulkanGlslKernels.SigmoidDerivative, i, o, sz, new uint[] { (uint)sz }, sizeof(uint));
    public void TanhDerivative(IGpuBuffer i, IGpuBuffer o, int sz) => GlslUnaryOp(VulkanGlslKernels.TanhDerivative, i, o, sz, new uint[] { (uint)sz }, sizeof(uint));

    #endregion

    #region Fused Shape / Layout

    public void ConcatAxis(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int os, int ais, int bis) => GlslBinaryOp(VulkanGlslKernels.ConcatAxisGlsl, a, b, o, os * (ais + bis), new uint[] { (uint)os, (uint)ais, (uint)bis }, 3 * sizeof(uint));
    public void SliceLastAxis(IGpuBuffer i, IGpuBuffer o, int os, int iis, int st, int ss) => GlslUnaryOp(VulkanGlslKernels.SliceLastAxisGlsl, i, o, os * ss, new uint[] { (uint)os, (uint)iis, (uint)st, (uint)ss }, 4 * sizeof(uint));
    public void SetSliceLastAxis(IGpuBuffer o, IGpuBuffer v, int os, int ois, int st, int ss) => GlslUnaryOp(VulkanGlslKernels.SetSliceLastAxisGlsl, v, o, os * ss, new uint[] { (uint)os, (uint)ois, (uint)st, (uint)ss }, 4 * sizeof(uint));
    public void SliceAxis(IGpuBuffer i, IGpuBuffer o, int os, int axSz, int stride, int idx)
    {
        if (stride == 1) { SliceLastAxis(i, o, os, axSz, idx, 1); return; }
        GlslUnaryOp(VulkanGlslKernels.SliceAxisGlsl, i, o, os * stride, new uint[] { (uint)os, (uint)axSz, (uint)stride, (uint)idx }, 4 * sizeof(uint));
    }
    public void SetSliceAxis(IGpuBuffer o, IGpuBuffer v, int os, int axSz, int stride, int idx)
    {
        if (stride == 1) { SetSliceLastAxis(o, v, os, axSz, idx, 1); return; }
        GlslUnaryOp(VulkanGlslKernels.SetSliceAxisGlsl, v, o, os * stride, new uint[] { (uint)os, (uint)axSz, (uint)stride, (uint)idx }, 4 * sizeof(uint));
    }
    public void Stack2(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int sz) => GlslBinaryOp(VulkanGlslKernels.Stack2Glsl, a, b, o, sz * 2, sizeof(uint));
    public void PixelShuffle(IGpuBuffer i, IGpuBuffer o, int ba, int ch, int ih, int iw, int sc) => GlslUnaryOp(VulkanGlslKernels.PixelShuffleGlsl, i, o, ba * ch * ih * sc * iw * sc, new uint[] { (uint)ba, (uint)ch, (uint)ih, (uint)iw, (uint)sc }, 5 * sizeof(uint));
    public void PixelShuffleBackward(IGpuBuffer go, IGpuBuffer gi, int ba, int ch, int ih, int iw, int sc) => GlslUnaryOp(VulkanGlslKernels.PixelShuffleBackwardGlsl, go, gi, ba * ch * sc * sc * ih * iw, new uint[] { (uint)ba, (uint)ch, (uint)ih, (uint)iw, (uint)sc }, 5 * sizeof(uint));
    // The shader's push constant is n, the side: the size-only overload pushed the element count n * n, so only element 0
    // landed on the "diagonal" and every other diagonal entry came back 0.
    public void EyeKernel(IGpuBuffer o, int n)
    {
        if (n <= 0) return;
        GlslGenerateOp(VulkanGlslKernels.EyeKernelGlsl, o, checked(n * n), new[] { (uint)n }, sizeof(uint));
    }
    public void OneHotKernel(IGpuBuffer idx, IGpuBuffer o, int bs, int nc) => GlslUnaryOp(VulkanGlslKernels.OneHotKernel, idx, o, bs * nc, new uint[] { (uint)bs, (uint)nc }, 2 * sizeof(uint));
    public void MaskedFillKernel(IGpuBuffer i, IGpuBuffer m, IGpuBuffer o, float fv, int sz) => GlslBinaryOp(VulkanGlslKernels.MaskedFillKernel, i, m, o, sz, new uint[] { FloatBits(fv), (uint)sz }, sizeof(float) + sizeof(uint));
    public void IndexSelect(IGpuBuffer i, IGpuBuffer idx, IGpuBuffer o, int ni, int isz) => GlslBinaryOp(VulkanGlslKernels.IndexSelectGlsl, i, idx, o, ni * isz, new uint[] { (uint)ni, (uint)isz }, 2 * sizeof(uint));

    #endregion

    #region Fused Loss + Noise

    public void MseLoss(IGpuBuffer p, IGpuBuffer t, IGpuBuffer l, int bs, int nf) => GlslBinaryOp(VulkanGlslKernels.MseLossGlsl, p, t, l, bs, new uint[] { (uint)bs, (uint)nf }, 2 * sizeof(uint));
    public void BceLoss(IGpuBuffer p, IGpuBuffer t, IGpuBuffer l, int sz) => GlslBinaryOp(VulkanGlslKernels.BceLossGlsl, p, t, l, sz, sizeof(uint));

    #endregion

    #region Fused Softmax Variants + Distance

    public void BatchDotProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int bs, int dim) => GlslBinaryOp(VulkanGlslKernels.BatchDotProductGlsl, a, b, o, bs, new uint[] { (uint)bs, (uint)dim }, 2 * sizeof(uint));
    public void OuterProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int M, int N) => GlslBinaryOp(VulkanGlslKernels.OuterProduct, a, b, o, M * N, new uint[] { (uint)M, (uint)N }, 2 * sizeof(uint));
    public void CosineSimilarity(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int bs, int dim)
    {
        var dispatch = CreateCosineSimilarityDispatch(bs, dim);
        if (dispatch.WorkItems <= 0) return;
        GlslBinaryOp(
            VulkanGlslKernels.CosineSimilarity, a, b, o,
            dispatch.WorkItems, dispatch.PushConstants, 2 * sizeof(uint));
    }

    public void PairwiseDistance(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int M, int N, int dim)
        => DispatchPairwiseDistance(VulkanGlslKernels.PairwiseDistanceGlsl, a, b, o, M, N, dim);

    public void PairwiseDistanceSquared(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int M, int N, int dim)
        => DispatchPairwiseDistance(VulkanGlslKernels.PairwiseDistanceSquaredGlsl, a, b, o, M, N, dim);

    private void DispatchPairwiseDistance(
        string glsl, IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int m, int n, int dim)
    {
        var dispatch = CreatePairwiseDistanceDispatch(m, n, dim);
        if (dispatch.WorkItems <= 0) return;
        GlslBinaryOp(
            glsl, a, b, o,
            dispatch.WorkItems, dispatch.PushConstants, 3 * sizeof(uint));
    }

    internal static (int WorkItems, uint[] PushConstants) CreateCosineSimilarityDispatch(
        int batchSize, int dim)
        => batchSize <= 0
            ? (0, Array.Empty<uint>())
            : (batchSize, [(uint)batchSize, (uint)dim]);

    internal static (int WorkItems, uint[] PushConstants) CreatePairwiseDistanceDispatch(
        int m, int n, int dim)
    {
        long workItems = (long)m * n;
        if (workItems <= 0) return (0, Array.Empty<uint>());
        if (workItems > int.MaxValue)
            throw new OverflowException(
                $"Pairwise-distance work-item count {workItems} exceeds Int32.MaxValue.");
        return ((int)workItems, [(uint)m, (uint)n, (uint)dim]);
    }

    #endregion

    // UploadToBuffer is defined in VulkanBackend.GpuBackend.cs (shared across partials)
}
