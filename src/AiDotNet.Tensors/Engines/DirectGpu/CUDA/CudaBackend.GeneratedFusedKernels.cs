// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using AiDotNet.Tensors.Engines.Compilation.Codegen.CudaGraph;
using AiDotNet.Tensors.Engines.Compilation.FusionTileIr;
using AiDotNet.Tensors.Engines.Compilation.GeneratedKernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

public sealed partial class CudaBackend
{
    private int _generatedRowFusedModuleCompiled;
    private int _crossLayerNormRopeModuleCompiled;
    private int _devicePredicatedMaskModuleCompiled;
    private readonly object _generatedRowFusedLock = new();

    private bool EnsureGeneratedRowFusedKernelsLoaded()
    {
        if (System.Threading.Volatile.Read(ref _generatedRowFusedModuleCompiled) != 0)
            return true;
        if (!IsAvailable || IsStreamCapturing())
            return false;

        lock (_generatedRowFusedLock)
        {
            if (_generatedRowFusedModuleCompiled != 0)
                return true;
            using var _ = PushContext();
            CuBlasNative.CheckCudaResult(CuBlasNative.cuDeviceGet(out int cudaDevice, DeviceOrdinal), "cuDeviceGet(generated row fusions)");
            CompileKernelModule(
                cudaDevice,
                CompiledFusedKernels.UniversalRowFusedCudaSource,
                CompiledFusedKernels.UniversalRowFusedCudaModuleName,
                CompiledFusedKernels.UniversalRowFusedCudaKernelNames,
                useFastMath: false);
            System.Threading.Volatile.Write(ref _generatedRowFusedModuleCompiled, 1);
            return true;
        }
    }

    private bool EnsureCrossLayerNormRopeKernelLoaded()
    {
        if (System.Threading.Volatile.Read(ref _crossLayerNormRopeModuleCompiled) != 0)
            return true;
        if (!IsAvailable || IsStreamCapturing())
            return false;

        lock (_generatedRowFusedLock)
        {
            if (_crossLayerNormRopeModuleCompiled != 0)
                return true;
            using var _ = PushContext();
            CuBlasNative.CheckCudaResult(CuBlasNative.cuDeviceGet(out int cudaDevice, DeviceOrdinal), "cuDeviceGet(cross-layer norm+rope)");
            var tile = FusionTileLinker.CreateCrossLayerNormResidualRopeTile(useLayerNorm: false);
            CompileKernelModule(
                cudaDevice,
                tile.CudaDeviceFragment,
                "aidn_crosslayer_norm_rope",
                new[] { "fused_rmsnorm_residual_rope_f32" },
                useFastMath: false);
            System.Threading.Volatile.Write(ref _crossLayerNormRopeModuleCompiled, 1);
            return true;
        }
    }

    private bool EnsureDevicePredicatedMaskKernelsLoaded()
    {
        if (System.Threading.Volatile.Read(ref _devicePredicatedMaskModuleCompiled) != 0)
            return true;
        if (!IsAvailable || IsStreamCapturing())
            return false;

        lock (_generatedRowFusedLock)
        {
            if (_devicePredicatedMaskModuleCompiled != 0)
                return true;
            using var _ = PushContext();
            CuBlasNative.CheckCudaResult(CuBlasNative.cuDeviceGet(out int cudaDevice, DeviceOrdinal), "cuDeviceGet(device predicated masks)");
            CompileKernelModule(
                cudaDevice,
                DevicePredicatedMaskKernels.CudaSource,
                DevicePredicatedMaskKernels.ModuleName,
                DevicePredicatedMaskKernels.KernelNames,
                useFastMath: false);
            System.Threading.Volatile.Write(ref _devicePredicatedMaskModuleCompiled, 1);
            return true;
        }
    }

    private static uint SelectRowReductionBlockSize(int cols)
    {
        if (cols <= 64) return 64;
        if (cols <= 128) return 128;
        if (cols <= 256) return 256;
        if (cols <= 512) return 512;
        return 1024;
    }

    /// <inheritdoc/>
    bool IFusedRowKernelBackend.TryFusedRmsNormResidual(
        IGpuBuffer input,
        IGpuBuffer residual,
        IGpuBuffer gamma,
        IGpuBuffer output,
        IGpuBuffer rmsOut,
        int rows,
        int cols,
        float epsilon)
        => TryLaunchFusedRmsNormResidual(input, residual, gamma, output, rmsOut, rows, cols, epsilon);

    /// <inheritdoc/>
    bool IFusedRowKernelBackend.TryFusedLayerNormResidual(
        IGpuBuffer input,
        IGpuBuffer residual,
        IGpuBuffer gamma,
        IGpuBuffer beta,
        IGpuBuffer output,
        IGpuBuffer meanOut,
        IGpuBuffer invStdOut,
        int rows,
        int cols,
        float epsilon)
        => TryLaunchFusedLayerNormResidual(input, residual, gamma, beta, output, meanOut, invStdOut, rows, cols, epsilon);

    /// <inheritdoc/>
    bool IFusedRowKernelBackend.TryFusedBiasActivationRow(
        IGpuBuffer input,
        IGpuBuffer bias,
        IGpuBuffer output,
        int rows,
        int cols,
        CompiledFusedKernels.RowActivationKind activationKind)
        => TryLaunchFusedBiasActivationRow(input, bias, output, rows, cols, activationKind);

    /// <inheritdoc/>
    bool IFusedRowKernelBackend.TryFusedRotarySplitHalf(
        IGpuBuffer input,
        IGpuBuffer cos,
        IGpuBuffer sin,
        IGpuBuffer output,
        int outerCount,
        int seqLen,
        int headDim,
        int trigStride,
        bool inverseAdjoint)
        => TryLaunchFusedRotarySplitHalf(input, cos, sin, output, outerCount, seqLen, headDim, trigStride, inverseAdjoint);

    /// <inheritdoc/>
    bool IFusedRowKernelBackend.TryFusedRmsNormResidualRope(
        IGpuBuffer input,
        IGpuBuffer residual,
        IGpuBuffer gamma,
        IGpuBuffer cos,
        IGpuBuffer sin,
        IGpuBuffer ropeOut,
        int outerCount,
        int seqLen,
        int headDim,
        int trigStride,
        float epsilon)
        => TryLaunchFusedRmsNormResidualRope(input, residual, gamma, cos, sin, ropeOut, outerCount, seqLen, headDim, trigStride, epsilon);

    /// <inheritdoc/>
    bool IFusedRowKernelBackend.TryFusedLogSoftmaxCrossEntropyForward(
        IGpuBuffer logits,
        IGpuBuffer targetProbs,
        IGpuBuffer rowMaxOut,
        IGpuBuffer rowShiftedLseOut,
        IGpuBuffer rowLossesOut,
        IGpuBuffer rowActiveOut,
        int rows,
        int cols)
        => TryLaunchFusedLogSoftmaxCrossEntropyForward(
            logits, targetProbs, rowMaxOut, rowShiftedLseOut, rowLossesOut, rowActiveOut, rows, cols);

    /// <inheritdoc/>
    bool IFusedRowKernelBackend.TryFusedLogSoftmaxCrossEntropyBackward(
        IGpuBuffer gradOut,
        IGpuBuffer logits,
        IGpuBuffer targetProbs,
        IGpuBuffer rowMax,
        IGpuBuffer rowShiftedLse,
        IGpuBuffer gradLogits,
        int rows,
        int cols,
        float overallScale)
        => TryLaunchFusedLogSoftmaxCrossEntropyBackward(
            gradOut, logits, targetProbs, rowMax, rowShiftedLse, gradLogits, rows, cols, overallScale);

    internal unsafe bool TryLaunchFusedRmsNormResidual(
        IGpuBuffer input,
        IGpuBuffer residual,
        IGpuBuffer gamma,
        IGpuBuffer output,
        IGpuBuffer rmsOut,
        int rows,
        int cols,
        float epsilon)
    {
        if (rows <= 0 || cols <= 0 || !EnsureGeneratedRowFusedKernelsLoaded())
            return false;
        if (!_kernelCache.TryGetValue("fused_rmsnorm_residual_f32", out IntPtr kernel))
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(residual, total, nameof(residual));
        GpuBufferCapacity.Require(gamma, cols, nameof(gamma));
        GpuBufferCapacity.Require(output, total, nameof(output));
        GpuBufferCapacity.Require(rmsOut, rows, nameof(rmsOut));

        IntPtr pX = input.Handle;
        IntPtr pRes = residual.Handle;
        IntPtr pGamma = gamma.Handle;
        IntPtr pOut = output.Handle;
        IntPtr pRms = rmsOut.Handle;
        int r = rows;
        int c = cols;
        float eps = epsilon;

        void** args = stackalloc void*[8];
        args[0] = &pX;
        args[1] = &pRes;
        args[2] = &pGamma;
        args[3] = &pOut;
        args[4] = &pRms;
        args[5] = &r;
        args[6] = &c;
        args[7] = &eps;

        uint blockX = SelectRowReductionBlockSize(cols);
        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(kernel, (uint)rows, 1, 1, blockX, 1, 1, args, 0);
            }
        }
        return true;
    }

    internal unsafe bool TryLaunchFusedLayerNormResidual(
        IGpuBuffer input,
        IGpuBuffer residual,
        IGpuBuffer gamma,
        IGpuBuffer beta,
        IGpuBuffer output,
        IGpuBuffer meanOut,
        IGpuBuffer invStdOut,
        int rows,
        int cols,
        float epsilon)
    {
        if (rows <= 0 || cols <= 0 || !EnsureGeneratedRowFusedKernelsLoaded())
            return false;
        if (!_kernelCache.TryGetValue("fused_layernorm_residual_f32", out IntPtr kernel))
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(residual, total, nameof(residual));
        GpuBufferCapacity.Require(gamma, cols, nameof(gamma));
        GpuBufferCapacity.Require(beta, cols, nameof(beta));
        GpuBufferCapacity.Require(output, total, nameof(output));
        GpuBufferCapacity.Require(meanOut, rows, nameof(meanOut));
        GpuBufferCapacity.Require(invStdOut, rows, nameof(invStdOut));

        IntPtr pX = input.Handle;
        IntPtr pRes = residual.Handle;
        IntPtr pGamma = gamma.Handle;
        IntPtr pBeta = beta.Handle;
        IntPtr pOut = output.Handle;
        IntPtr pMean = meanOut.Handle;
        IntPtr pInvStd = invStdOut.Handle;
        int r = rows;
        int c = cols;
        float eps = epsilon;

        void** args = stackalloc void*[10];
        args[0] = &pX;
        args[1] = &pRes;
        args[2] = &pGamma;
        args[3] = &pBeta;
        args[4] = &pOut;
        args[5] = &pMean;
        args[6] = &pInvStd;
        args[7] = &r;
        args[8] = &c;
        args[9] = &eps;

        uint blockX = SelectRowReductionBlockSize(cols);
        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(kernel, (uint)rows, 1, 1, blockX, 1, 1, args, 0);
            }
        }
        return true;
    }

    internal unsafe bool TryLaunchFusedBiasActivationRow(
        IGpuBuffer input,
        IGpuBuffer bias,
        IGpuBuffer output,
        int rows,
        int cols,
        CompiledFusedKernels.RowActivationKind activationKind)
    {
        if (rows <= 0 || cols <= 0 || !EnsureGeneratedRowFusedKernelsLoaded())
            return false;
        if (!_kernelCache.TryGetValue("fused_bias_activation_row_f32", out IntPtr kernel))
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(bias, cols, nameof(bias));
        GpuBufferCapacity.Require(output, total, nameof(output));

        IntPtr pX = input.Handle;
        IntPtr pBias = bias.Handle;
        IntPtr pOut = output.Handle;
        int r = rows;
        int c = cols;
        int act = (int)activationKind;

        void** args = stackalloc void*[6];
        args[0] = &pX;
        args[1] = &pBias;
        args[2] = &pOut;
        args[3] = &r;
        args[4] = &c;
        args[5] = &act;

        uint blockX = 256;
        long blocks = ((long)total + blockX - 1L) / blockX;
        uint gridX = (uint)Math.Min(4096L, Math.Max(1L, blocks));

        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(kernel, gridX, 1, 1, blockX, 1, 1, args, 0);
            }
        }
        return true;
    }

    private unsafe bool TryLaunchFusedRotarySplitHalf(
        IGpuBuffer input,
        IGpuBuffer cos,
        IGpuBuffer sin,
        IGpuBuffer output,
        int outerCount,
        int seqLen,
        int headDim,
        int trigStride,
        bool inverseAdjoint)
    {
        if (outerCount <= 0 || seqLen <= 0 || headDim <= 0 || trigStride <= 0 || (headDim & 1) != 0)
            return false;
        if (!EnsureGeneratedRowFusedKernelsLoaded()
            || !_kernelCache.TryGetValue("fused_rope_splithalf_f32", out IntPtr kernel))
        {
            return false;
        }

        int total = checked(outerCount * seqLen * headDim);
        int halfDim = headDim >> 1;
        int requiredTrig = checked((seqLen - 1) * trigStride + halfDim);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(output, total, nameof(output));
        GpuBufferCapacity.Require(cos, requiredTrig, nameof(cos));
        GpuBufferCapacity.Require(sin, requiredTrig, nameof(sin));

        IntPtr pX = input.Handle;
        IntPtr pCos = cos.Handle;
        IntPtr pSin = sin.Handle;
        IntPtr pOut = output.Handle;
        int o = outerCount;
        int s = seqLen;
        int d = headDim;
        int ts = trigStride;
        float sign = inverseAdjoint ? -1.0f : 1.0f;

        void** args = stackalloc void*[9];
        args[0] = &pX;
        args[1] = &pCos;
        args[2] = &pSin;
        args[3] = &pOut;
        args[4] = &o;
        args[5] = &s;
        args[6] = &d;
        args[7] = &ts;
        args[8] = &sign;

        int totalPairs = total >> 1;
        uint blockX = 256;
        uint gridX = (uint)Math.Min(4096, (totalPairs + (int)blockX - 1) / (int)blockX);
        if (gridX == 0) gridX = 1;

        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(kernel, gridX, 1, 1, blockX, 1, 1, args, 0);
            }
        }
        return true;
    }

    private unsafe bool TryLaunchFusedRmsNormResidualRope(
        IGpuBuffer input,
        IGpuBuffer residual,
        IGpuBuffer gamma,
        IGpuBuffer cos,
        IGpuBuffer sin,
        IGpuBuffer ropeOut,
        int outerCount,
        int seqLen,
        int headDim,
        int trigStride,
        float epsilon)
    {
        if (outerCount <= 0 || seqLen <= 0 || headDim <= 0 || headDim > 2048 || trigStride <= 0 || (headDim & 1) != 0)
            return false;
        if (!EnsureCrossLayerNormRopeKernelLoaded()
            || !_kernelCache.TryGetValue("fused_rmsnorm_residual_rope_f32", out IntPtr kernel))
        {
            return false;
        }

        int total = checked(outerCount * seqLen * headDim);
        int halfDim = headDim >> 1;
        int requiredTrig = checked((seqLen - 1) * trigStride + halfDim);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(residual, total, nameof(residual));
        GpuBufferCapacity.Require(gamma, headDim, nameof(gamma));
        GpuBufferCapacity.Require(cos, requiredTrig, nameof(cos));
        GpuBufferCapacity.Require(sin, requiredTrig, nameof(sin));
        GpuBufferCapacity.Require(ropeOut, total, nameof(ropeOut));

        IntPtr pX = input.Handle;
        IntPtr pRes = residual.Handle;
        IntPtr pGamma = gamma.Handle;
        IntPtr pCos = cos.Handle;
        IntPtr pSin = sin.Handle;
        IntPtr pOut = ropeOut.Handle;
        IntPtr pResSumNull = IntPtr.Zero;
        int o = outerCount;
        int s = seqLen;
        int d = headDim;
        int ts = trigStride;
        float eps = epsilon;

        void** args = stackalloc void*[12];
        args[0] = &pX;
        args[1] = &pRes;
        args[2] = &pGamma;
        args[3] = &pCos;
        args[4] = &pSin;
        args[5] = &pOut;
        args[6] = &pResSumNull;
        args[7] = &o;
        args[8] = &s;
        args[9] = &d;
        args[10] = &ts;
        args[11] = &eps;

        uint blockX = SelectRowReductionBlockSize(headDim);
        uint rows = (uint)checked(outerCount * seqLen);
        uint sharedMemBytes = (uint)(headDim * sizeof(float));

        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(kernel, rows, 1, 1, blockX, 1, 1, args, sharedMemBytes);
            }
        }
        return true;
    }

    private unsafe bool TryLaunchFusedLogSoftmaxCrossEntropyForward(
        IGpuBuffer logits,
        IGpuBuffer targetProbs,
        IGpuBuffer rowMaxOut,
        IGpuBuffer rowShiftedLseOut,
        IGpuBuffer rowLossesOut,
        IGpuBuffer rowActiveOut,
        int rows,
        int cols)
    {
        if (rows <= 0 || cols <= 0 || !EnsureGeneratedRowFusedKernelsLoaded())
            return false;
        if (!_kernelCache.TryGetValue("fused_logsoftmax_ce_fwd_f32", out IntPtr kernel))
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(logits, total, nameof(logits));
        GpuBufferCapacity.Require(targetProbs, total, nameof(targetProbs));
        GpuBufferCapacity.Require(rowMaxOut, rows, nameof(rowMaxOut));
        GpuBufferCapacity.Require(rowShiftedLseOut, rows, nameof(rowShiftedLseOut));
        GpuBufferCapacity.Require(rowLossesOut, rows, nameof(rowLossesOut));
        GpuBufferCapacity.Require(rowActiveOut, rows, nameof(rowActiveOut));

        IntPtr pLogits = logits.Handle;
        IntPtr pTarget = targetProbs.Handle;
        IntPtr pRowMax = rowMaxOut.Handle;
        IntPtr pRowLse = rowShiftedLseOut.Handle;
        IntPtr pRowLosses = rowLossesOut.Handle;
        IntPtr pRowActive = rowActiveOut.Handle;
        int r = rows;
        int c = cols;

        void** args = stackalloc void*[8];
        args[0] = &pLogits;
        args[1] = &pTarget;
        args[2] = &pRowMax;
        args[3] = &pRowLse;
        args[4] = &pRowLosses;
        args[5] = &pRowActive;
        args[6] = &r;
        args[7] = &c;

        uint blockX = SelectRowReductionBlockSize(cols);
        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(kernel, (uint)rows, 1, 1, blockX, 1, 1, args, 0);
            }
        }
        return true;
    }

    private unsafe bool TryLaunchFusedLogSoftmaxCrossEntropyBackward(
        IGpuBuffer gradOut,
        IGpuBuffer logits,
        IGpuBuffer targetProbs,
        IGpuBuffer rowMax,
        IGpuBuffer rowShiftedLse,
        IGpuBuffer gradLogits,
        int rows,
        int cols,
        float overallScale)
    {
        if (rows <= 0 || cols <= 0 || !EnsureGeneratedRowFusedKernelsLoaded())
            return false;
        if (!_kernelCache.TryGetValue("fused_logsoftmax_ce_bwd_f32", out IntPtr kernel))
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(gradOut, 1, nameof(gradOut));
        GpuBufferCapacity.Require(logits, total, nameof(logits));
        GpuBufferCapacity.Require(targetProbs, total, nameof(targetProbs));
        GpuBufferCapacity.Require(rowMax, rows, nameof(rowMax));
        GpuBufferCapacity.Require(rowShiftedLse, rows, nameof(rowShiftedLse));
        GpuBufferCapacity.Require(gradLogits, total, nameof(gradLogits));

        IntPtr pGradOut = gradOut.Handle;
        IntPtr pLogits = logits.Handle;
        IntPtr pTarget = targetProbs.Handle;
        IntPtr pRowMax = rowMax.Handle;
        IntPtr pRowLse = rowShiftedLse.Handle;
        IntPtr pGradLogits = gradLogits.Handle;
        int r = rows;
        int c = cols;
        float sc = overallScale;

        void** args = stackalloc void*[9];
        args[0] = &pGradOut;
        args[1] = &pLogits;
        args[2] = &pTarget;
        args[3] = &pRowMax;
        args[4] = &pRowLse;
        args[5] = &pGradLogits;
        args[6] = &r;
        args[7] = &c;
        args[8] = &sc;

        uint blockX = SelectRowReductionBlockSize(cols);
        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(kernel, (uint)rows, 1, 1, blockX, 1, 1, args, 0);
            }
        }
        return true;
    }

    /// <inheritdoc/>
    unsafe bool IDevicePredicatedMaskBackend.TryAccumulateFiniteFlag(
        IGpuBuffer data,
        IGpuBuffer isFiniteFlagInt32,
        int count)
    {
        if (count <= 0 || isFiniteFlagInt32.SizeInBytes < sizeof(int) || !EnsureDevicePredicatedMaskKernelsLoaded())
            return false;
        if (!_kernelCache.TryGetValue("accum_finite_flag_f32", out IntPtr kernel))
            return false;

        GpuBufferCapacity.Require(data, count, nameof(data));
        IntPtr pData = data.Handle;
        IntPtr pFlag = isFiniteFlagInt32.Handle;
        int n = count;
        void** args = stackalloc void*[3];
        args[0] = &pData;
        args[1] = &pFlag;
        args[2] = &n;

        uint blockX = 256;
        uint gridX = (uint)Math.Min(4096L, Math.Max(1L, ((long)count + blockX - 1L) / blockX));
        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(kernel, gridX, 1, 1, blockX, 1, 1, args, 0);
            }
        }
        return true;
    }

    /// <inheritdoc/>
    unsafe bool IDevicePredicatedMaskBackend.TryComputePredicatedHaltingMask(
        IGpuBuffer haltingScores,
        IGpuBuffer activeMaskOut,
        int count,
        float threshold)
    {
        if (count <= 0 || !EnsureDevicePredicatedMaskKernelsLoaded())
            return false;
        if (!_kernelCache.TryGetValue("device_predicated_halting_mask_f32", out IntPtr kernel))
            return false;

        GpuBufferCapacity.Require(haltingScores, count, nameof(haltingScores));
        GpuBufferCapacity.Require(activeMaskOut, count, nameof(activeMaskOut));
        IntPtr pScores = haltingScores.Handle;
        IntPtr pOut = activeMaskOut.Handle;
        int n = count;
        float th = threshold;
        void** args = stackalloc void*[4];
        args[0] = &pScores;
        args[1] = &pOut;
        args[2] = &n;
        args[3] = &th;

        uint blockX = 256;
        uint gridX = (uint)Math.Min(4096L, Math.Max(1L, ((long)count + blockX - 1L) / blockX));
        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(kernel, gridX, 1, 1, blockX, 1, 1, args, 0);
            }
        }
        return true;
    }

    /// <inheritdoc/>
    unsafe bool IDevicePredicatedMaskBackend.TryComputePredicatedTopKMask(
        IGpuBuffer scores,
        IGpuBuffer topKMaskOut,
        int rows,
        int cols,
        int k)
    {
        if (rows <= 0 || cols <= 0 || !EnsureDevicePredicatedMaskKernelsLoaded())
            return false;
        if (!_kernelCache.TryGetValue("device_predicated_topk_mask_f32", out IntPtr kernel))
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(scores, total, nameof(scores));
        GpuBufferCapacity.Require(topKMaskOut, total, nameof(topKMaskOut));
        IntPtr pScores = scores.Handle;
        IntPtr pOut = topKMaskOut.Handle;
        int r = rows;
        int c = cols;
        int kk = k;
        void** args = stackalloc void*[5];
        args[0] = &pScores;
        args[1] = &pOut;
        args[2] = &r;
        args[3] = &c;
        args[4] = &kk;

        uint blockX = 256;
        uint gridX = (uint)Math.Max(1L, ((long)rows + blockX - 1L) / blockX);
        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(kernel, gridX, 1, 1, blockX, 1, 1, args, 0);
            }
        }
        return true;
    }

    /// <inheritdoc/>
    unsafe bool IDevicePredicatedMaskBackend.TryExecuteDeviceScalarAdamW(
        IGpuBuffer param,
        IGpuBuffer grad,
        IGpuBuffer expAvg,
        IGpuBuffer expAvgSq,
        IGpuBuffer scheduleScalars,
        IGpuBuffer isFiniteFlagInt32,
        int count,
        float epsilon)
    {
        if (count <= 0 || isFiniteFlagInt32.SizeInBytes < sizeof(int) || !EnsureDevicePredicatedMaskKernelsLoaded())
            return false;
        if (!_kernelCache.TryGetValue("device_scalar_adamw_update_f32", out IntPtr kernel))
            return false;

        GpuBufferCapacity.Require(param, count, nameof(param));
        GpuBufferCapacity.Require(grad, count, nameof(grad));
        GpuBufferCapacity.Require(expAvg, count, nameof(expAvg));
        GpuBufferCapacity.Require(expAvgSq, count, nameof(expAvgSq));
        GpuBufferCapacity.Require(scheduleScalars, 6, nameof(scheduleScalars));

        IntPtr pParam = param.Handle;
        IntPtr pGrad = grad.Handle;
        IntPtr pM = expAvg.Handle;
        IntPtr pV = expAvgSq.Handle;
        IntPtr pSched = scheduleScalars.Handle;
        IntPtr pFlag = isFiniteFlagInt32.Handle;
        int n = count;
        float eps = epsilon;

        void** args = stackalloc void*[8];
        args[0] = &pParam;
        args[1] = &pGrad;
        args[2] = &pM;
        args[3] = &pV;
        args[4] = &pSched;
        args[5] = &pFlag;
        args[6] = &n;
        args[7] = &eps;

        uint blockX = 256;
        uint gridX = (uint)Math.Min(4096L, Math.Max(1L, ((long)count + blockX - 1L) / blockX));
        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(kernel, gridX, 1, 1, blockX, 1, 1, args, 0);
            }
        }
        return true;
    }
}
