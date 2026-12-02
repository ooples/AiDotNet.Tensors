// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Threading;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

public sealed partial class CudaBackend : IKnowledgeDistillationBackend, ISparseDistillationTeacherGradientBackend
{
    bool IKnowledgeDistillationBackend.AccumulatesComponentsInForward => false;

    internal const string KnowledgeDistillationCudaModuleName = "aidn_cuda_knowledge_distillation_kernels";

    internal static string[] KnowledgeDistillationCudaKernelNames => CudaKnowledgeDistillationKernels.GetKernelNames();

    internal static string KnowledgeDistillationCudaSource => CudaKnowledgeDistillationKernels.GetSource();

    private IntPtr _knowledgeDistillationModule;
    private int _knowledgeDistillationModuleCompiled;
    private readonly object _knowledgeDistillationLock = new();

    private bool EnsureKnowledgeDistillationKernelsLoaded()
    {
        if (Volatile.Read(ref _knowledgeDistillationModuleCompiled) != 0)
            return true;
        if (!IsAvailable || IsStreamCapturing())
            return false;

        lock (_knowledgeDistillationLock)
        {
            if (_knowledgeDistillationModuleCompiled != 0)
                return true;
            using var _ = PushContext();
            CuBlasNative.CheckCudaResult(
                CuBlasNative.cuDeviceGet(out int cudaDevice, DeviceOrdinal),
                "cuDeviceGet(knowledge distillation)");
            _knowledgeDistillationModule = CompileKernelModule(
                cudaDevice,
                CudaKnowledgeDistillationKernels.GetSource(),
                KnowledgeDistillationCudaModuleName,
                CudaKnowledgeDistillationKernels.GetKernelNames(),
                useFastMath: false);
            Volatile.Write(ref _knowledgeDistillationModuleCompiled, 1);
            return true;
        }
    }

    private static uint ComputeCudaKdRowBlocks(int rows)
        => (uint)Math.Min(4096, Math.Max(1, rows));

    private static bool IsInvalidTemperature(float temperature)
        => float.IsNaN(temperature) || temperature <= 0f || float.IsInfinity(temperature);

    unsafe bool IKnowledgeDistillationBackend.TryDistillationLossForward(
        IGpuBuffer studentLogits,
        IGpuBuffer teacherLogits,
        IGpuBuffer? trueTargets,
        IGpuBuffer? trueTargetIndices,
        IGpuBuffer rowStats,
        IGpuBuffer lossOut,
        int rows,
        int cols,
        float temperature,
        float alpha,
        int componentOffset,
        IGpuBuffer? inlineAccumulator)
    {
        if (inlineAccumulator is not null) return false;
        if (rows <= 0 || cols <= 0 || IsInvalidTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
            return false;
        if (!EnsureKnowledgeDistillationKernelsLoaded()
            || !_kernelCache.TryGetValue("kd_reduce_loss_strided_f32", out IntPtr reduceKernel))
        {
            return false;
        }

        long total = (long)rows * cols;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherLogits, total, nameof(teacherLogits));
        GpuBufferCapacity.Require(rowStats, (long)KnowledgeDistillationKernelLimits.FullRowStatsStride * rows, nameof(rowStats));
        if (componentOffset > 0)
        {
            if (componentOffset < (long)KnowledgeDistillationKernelLimits.FullRowStatsStride * rows)
                return false;
            GpuBufferCapacity.Require(rowStats, (long)componentOffset + (long)KnowledgeDistillationKernelLimits.ComponentStride * rows, nameof(rowStats));
        }
        else if (componentOffset < 0)
        {
            return false;
        }
        int co = componentOffset;
        GpuBufferCapacity.Require(lossOut, 1, nameof(lossOut));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        float invTemp = 1f / temperature;
        float tempSq = temperature * temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;

        IntPtr pS = studentLogits.Handle;
        IntPtr pT = teacherLogits.Handle;
        IntPtr pStats = rowStats.Handle;
        IntPtr pLoss = lossOut.Handle;
        int r = rows;
        int c = cols;
        int stride = KnowledgeDistillationKernelLimits.FullRowStatsStride;
        int slot = KnowledgeDistillationKernelLimits.FullRowLossSlot;
        uint gridX = ComputeCudaKdRowBlocks(rows);

        if (hasLabels && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            if (!_kernelCache.TryGetValue("kd_full_fwd_index_f32", out IntPtr fwdIdx))
                return false;
            IntPtr pIdx = trueTargetIndices.Handle;
            void** args = stackalloc void*[11];
            args[0] = &pS;
            args[1] = &pT;
            args[2] = &pIdx;
            args[3] = &pStats;
            args[4] = &r;
            args[5] = &c;
            args[6] = &invTemp;
            args[7] = &tempSq;
            args[8] = &effAlpha;
            args[9] = &softWeight;
            args[10] = &co;

            using (PushContext())
            {
                lock (GpuDispatchLock)
                {
                    LaunchKernel3D(fwdIdx, gridX, 1, 1, 256, 1, 1, args, 0);
                    void** rargs = stackalloc void*[5];
                    rargs[0] = &pStats;
                    rargs[1] = &pLoss;
                    rargs[2] = &r;
                    rargs[3] = &stride;
                    rargs[4] = &slot;
                    LaunchKernel3D(reduceKernel, 1, 1, 1, 256, 1, 1, rargs, 0);
                }
            }
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        if (!_kernelCache.TryGetValue("kd_full_fwd_dense_f32", out IntPtr fwdDense))
            return false;

        IntPtr pDense = hasLabels && trueTargets is not null ? trueTargets.Handle : pS;
        int hl = hasLabels ? 1 : 0;
        void** dargs = stackalloc void*[12];
        dargs[0] = &pS;
        dargs[1] = &pT;
        dargs[2] = &pDense;
        dargs[3] = &pStats;
        dargs[4] = &r;
        dargs[5] = &c;
        dargs[6] = &invTemp;
        dargs[7] = &tempSq;
        dargs[8] = &effAlpha;
        dargs[9] = &softWeight;
        dargs[10] = &hl;
        dargs[11] = &co;

        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(fwdDense, gridX, 1, 1, 256, 1, 1, dargs, 0);
                void** rargs = stackalloc void*[5];
                rargs[0] = &pStats;
                rargs[1] = &pLoss;
                rargs[2] = &r;
                rargs[3] = &stride;
                rargs[4] = &slot;
                LaunchKernel3D(reduceKernel, 1, 1, 1, 256, 1, 1, rargs, 0);
            }
        }
        return true;
    }

    unsafe bool IKnowledgeDistillationBackend.TryAccumulateDistillationComponents(
        IGpuBuffer rowStats,
        int componentOffset,
        int rows,
        IGpuBuffer accumulator)
    {
        if (rows <= 0 || componentOffset <= 0)
            return false;
        if (!EnsureKnowledgeDistillationKernelsLoaded()
            || !_kernelCache.TryGetValue("kd_accumulate_components_f32", out IntPtr accumulateKernel))
        {
            return false;
        }

        GpuBufferCapacity.Require(rowStats, (long)componentOffset + (long)KnowledgeDistillationKernelLimits.ComponentStride * rows, nameof(rowStats));
        GpuBufferCapacity.Require(accumulator, KnowledgeDistillationKernelLimits.ComponentStride, nameof(accumulator));

        IntPtr pStats = rowStats.Handle;
        IntPtr pAcc = accumulator.Handle;
        int r = rows;
        int co = componentOffset;
        void** args = stackalloc void*[4];
        args[0] = &pStats;
        args[1] = &pAcc;
        args[2] = &r;
        args[3] = &co;
        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(accumulateKernel, 1, 1, 1, 256, 1, 1, args, 0);
            }
        }
        return true;
    }

    unsafe bool IKnowledgeDistillationBackend.TryDistillationLossBackward(
        IGpuBuffer studentLogits,
        IGpuBuffer teacherLogits,
        IGpuBuffer? trueTargets,
        IGpuBuffer? trueTargetIndices,
        IGpuBuffer rowStats,
        IGpuBuffer gradOutput,
        IGpuBuffer gradStudentLogits,
        int rows,
        int cols,
        float temperature,
        float alpha,
        bool add)
    {
        if (rows <= 0 || cols <= 0 || IsInvalidTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
            return false;
        if (!EnsureKnowledgeDistillationKernelsLoaded())
            return false;

        long total = (long)rows * cols;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherLogits, total, nameof(teacherLogits));
        GpuBufferCapacity.Require(rowStats, (long)KnowledgeDistillationKernelLimits.FullRowStatsStride * rows, nameof(rowStats));
        GpuBufferCapacity.Require(gradOutput, 1, nameof(gradOutput));
        GpuBufferCapacity.Require(gradStudentLogits, total, nameof(gradStudentLogits));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        float temp = temperature;
        float invTemp = 1f / temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;
        int addFlag = add ? 1 : 0;

        IntPtr pS = studentLogits.Handle;
        IntPtr pT = teacherLogits.Handle;
        IntPtr pStats = rowStats.Handle;
        IntPtr pGradOut = gradOutput.Handle;
        IntPtr pGradStudent = gradStudentLogits.Handle;
        int r = rows;
        int c = cols;
        uint gridX = ComputeCudaKdRowBlocks(rows);

        if (hasLabels && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            if (!_kernelCache.TryGetValue("kd_full_bwd_index_f32", out IntPtr bwdIdx))
                return false;
            IntPtr pIdx = trueTargetIndices.Handle;
            void** args = stackalloc void*[13];
            args[0] = &pS;
            args[1] = &pT;
            args[2] = &pIdx;
            args[3] = &pStats;
            args[4] = &pGradOut;
            args[5] = &pGradStudent;
            args[6] = &r;
            args[7] = &c;
            args[8] = &temp;
            args[9] = &invTemp;
            args[10] = &effAlpha;
            args[11] = &softWeight;
            args[12] = &addFlag;

            using (PushContext())
            {
                lock (GpuDispatchLock)
                {
                    LaunchKernel3D(bwdIdx, gridX, 1, 1, 256, 1, 1, args, 0);
                }
            }
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        if (!_kernelCache.TryGetValue("kd_full_bwd_dense_f32", out IntPtr bwdDense))
            return false;

        IntPtr pDense = hasLabels && trueTargets is not null ? trueTargets.Handle : pS;
        int hl = hasLabels ? 1 : 0;
        void** dargs = stackalloc void*[14];
        dargs[0] = &pS;
        dargs[1] = &pT;
        dargs[2] = &pDense;
        dargs[3] = &pStats;
        dargs[4] = &pGradOut;
        dargs[5] = &pGradStudent;
        dargs[6] = &r;
        dargs[7] = &c;
        dargs[8] = &temp;
        dargs[9] = &invTemp;
        dargs[10] = &effAlpha;
        dargs[11] = &softWeight;
        dargs[12] = &hl;
        dargs[13] = &addFlag;

        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(bwdDense, gridX, 1, 1, 256, 1, 1, dargs, 0);
            }
        }
        return true;
    }

    unsafe bool IKnowledgeDistillationBackend.TrySparseTopKDistillationLossForward(
        IGpuBuffer studentLogits,
        IGpuBuffer teacherTopProbs,
        IGpuBuffer teacherTopIndices,
        IGpuBuffer? trueTargets,
        IGpuBuffer? trueTargetIndices,
        IGpuBuffer rowStats,
        IGpuBuffer lossOut,
        int rows,
        int cols,
        int k,
        float temperature,
        float alpha,
        int componentOffset,
        IGpuBuffer? inlineAccumulator)
    {
        if (inlineAccumulator is not null) return false;
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || IsInvalidTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
        {
            return false;
        }
        if (!EnsureKnowledgeDistillationKernelsLoaded()
            || !_kernelCache.TryGetValue("kd_reduce_loss_strided_f32", out IntPtr reduceKernel))
        {
            return false;
        }

        long total = (long)rows * cols;
        long topTotal = (long)rows * k;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherTopProbs, topTotal, nameof(teacherTopProbs));
        GpuBufferCapacity.Require(teacherTopIndices, topTotal, nameof(teacherTopIndices));
        GpuBufferCapacity.Require(rowStats, (long)KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows, nameof(rowStats));
        if (componentOffset > 0)
        {
            if (componentOffset < (long)KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows)
                return false;
            GpuBufferCapacity.Require(rowStats, (long)componentOffset + (long)KnowledgeDistillationKernelLimits.ComponentStride * rows, nameof(rowStats));
        }
        else if (componentOffset < 0)
        {
            return false;
        }
        int co = componentOffset;
        GpuBufferCapacity.Require(lossOut, 1, nameof(lossOut));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        float invTemp = 1f / temperature;
        float tempSq = temperature * temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;

        IntPtr pS = studentLogits.Handle;
        IntPtr pQ = teacherTopProbs.Handle;
        IntPtr pTopIdx = teacherTopIndices.Handle;
        IntPtr pStats = rowStats.Handle;
        IntPtr pLoss = lossOut.Handle;
        int r = rows;
        int c = cols;
        int kk = k;
        int stride = KnowledgeDistillationKernelLimits.SparseRowStatsStride;
        int slot = KnowledgeDistillationKernelLimits.SparseRowLossSlot;
        uint gridX = ComputeCudaKdRowBlocks(rows);

        if (hasLabels && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            if (!_kernelCache.TryGetValue("kd_sparse_fwd_index_f32", out IntPtr fwdIdx))
                return false;
            IntPtr pTgtIdx = trueTargetIndices.Handle;
            void** args = stackalloc void*[13];
            args[0] = &pS;
            args[1] = &pQ;
            args[2] = &pTopIdx;
            args[3] = &pTgtIdx;
            args[4] = &pStats;
            args[5] = &r;
            args[6] = &c;
            args[7] = &kk;
            args[8] = &invTemp;
            args[9] = &tempSq;
            args[10] = &effAlpha;
            args[11] = &softWeight;
            args[12] = &co;

            using (PushContext())
            {
                lock (GpuDispatchLock)
                {
                    LaunchKernel3D(fwdIdx, gridX, 1, 1, 256, 1, 1, args, 0);
                    void** rargs = stackalloc void*[5];
                    rargs[0] = &pStats;
                    rargs[1] = &pLoss;
                    rargs[2] = &r;
                    rargs[3] = &stride;
                    rargs[4] = &slot;
                    LaunchKernel3D(reduceKernel, 1, 1, 1, 256, 1, 1, rargs, 0);
                }
            }
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        if (!_kernelCache.TryGetValue("kd_sparse_fwd_dense_f32", out IntPtr fwdDense))
            return false;

        IntPtr pDense = hasLabels && trueTargets is not null ? trueTargets.Handle : pS;
        int hl = hasLabels ? 1 : 0;
        void** dargs = stackalloc void*[14];
        dargs[0] = &pS;
        dargs[1] = &pQ;
        dargs[2] = &pTopIdx;
        dargs[3] = &pDense;
        dargs[4] = &pStats;
        dargs[5] = &r;
        dargs[6] = &c;
        dargs[7] = &kk;
        dargs[8] = &invTemp;
        dargs[9] = &tempSq;
        dargs[10] = &effAlpha;
        dargs[11] = &softWeight;
        dargs[12] = &hl;
        dargs[13] = &co;

        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(fwdDense, gridX, 1, 1, 256, 1, 1, dargs, 0);
                void** rargs = stackalloc void*[5];
                rargs[0] = &pStats;
                rargs[1] = &pLoss;
                rargs[2] = &r;
                rargs[3] = &stride;
                rargs[4] = &slot;
                LaunchKernel3D(reduceKernel, 1, 1, 1, 256, 1, 1, rargs, 0);
            }
        }
        return true;
    }

    unsafe bool IKnowledgeDistillationBackend.TrySparseTopKDistillationLossBackward(
        IGpuBuffer studentLogits,
        IGpuBuffer teacherTopProbs,
        IGpuBuffer teacherTopIndices,
        IGpuBuffer? trueTargets,
        IGpuBuffer? trueTargetIndices,
        IGpuBuffer rowStats,
        IGpuBuffer gradOutput,
        IGpuBuffer gradStudentLogits,
        int rows,
        int cols,
        int k,
        float temperature,
        float alpha,
        bool add)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || IsInvalidTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
        {
            return false;
        }
        if (!EnsureKnowledgeDistillationKernelsLoaded())
            return false;

        long total = (long)rows * cols;
        long topTotal = (long)rows * k;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherTopProbs, topTotal, nameof(teacherTopProbs));
        GpuBufferCapacity.Require(teacherTopIndices, topTotal, nameof(teacherTopIndices));
        GpuBufferCapacity.Require(rowStats, (long)KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows, nameof(rowStats));
        GpuBufferCapacity.Require(gradOutput, 1, nameof(gradOutput));
        GpuBufferCapacity.Require(gradStudentLogits, total, nameof(gradStudentLogits));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        float temp = temperature;
        float invTemp = 1f / temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;
        int addFlag = add ? 1 : 0;

        IntPtr pS = studentLogits.Handle;
        IntPtr pQ = teacherTopProbs.Handle;
        IntPtr pTopIdx = teacherTopIndices.Handle;
        IntPtr pStats = rowStats.Handle;
        IntPtr pGradOut = gradOutput.Handle;
        IntPtr pGradStudent = gradStudentLogits.Handle;
        int r = rows;
        int c = cols;
        int kk = k;
        uint gridX = ComputeCudaKdRowBlocks(rows);

        if (hasLabels && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            if (!_kernelCache.TryGetValue("kd_sparse_bwd_index_f32", out IntPtr bwdIdx))
                return false;
            IntPtr pTgtIdx = trueTargetIndices.Handle;
            void** args = stackalloc void*[15];
            args[0] = &pS;
            args[1] = &pQ;
            args[2] = &pTopIdx;
            args[3] = &pTgtIdx;
            args[4] = &pStats;
            args[5] = &pGradOut;
            args[6] = &pGradStudent;
            args[7] = &r;
            args[8] = &c;
            args[9] = &kk;
            args[10] = &temp;
            args[11] = &invTemp;
            args[12] = &effAlpha;
            args[13] = &softWeight;
            args[14] = &addFlag;

            using (PushContext())
            {
                lock (GpuDispatchLock)
                {
                    LaunchKernel3D(bwdIdx, gridX, 1, 1, 256, 1, 1, args, 0);
                }
            }
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        if (!_kernelCache.TryGetValue("kd_sparse_bwd_dense_f32", out IntPtr bwdDense))
            return false;

        IntPtr pDense = hasLabels && trueTargets is not null ? trueTargets.Handle : pS;
        int hl = hasLabels ? 1 : 0;
        void** dargs = stackalloc void*[16];
        dargs[0] = &pS;
        dargs[1] = &pQ;
        dargs[2] = &pTopIdx;
        dargs[3] = &pDense;
        dargs[4] = &pStats;
        dargs[5] = &pGradOut;
        dargs[6] = &pGradStudent;
        dargs[7] = &r;
        dargs[8] = &c;
        dargs[9] = &kk;
        dargs[10] = &temp;
        dargs[11] = &invTemp;
        dargs[12] = &effAlpha;
        dargs[13] = &softWeight;
        dargs[14] = &hl;
        dargs[15] = &addFlag;

        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(bwdDense, gridX, 1, 1, 256, 1, 1, dargs, 0);
            }
        }
        return true;
    }

    unsafe bool IKnowledgeDistillationBackend.TryTemperatureSoftmaxTopK(
        IGpuBuffer logits,
        IGpuBuffer topProbs,
        IGpuBuffer topIndices,
        int rows,
        int cols,
        int k,
        float temperature)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK || IsInvalidTemperature(temperature))
            return false;
        if (!EnsureKnowledgeDistillationKernelsLoaded()
            || !_kernelCache.TryGetValue("kd_temp_softmax_topk_f32", out IntPtr kernel))
        {
            return false;
        }

        GpuBufferCapacity.Require(logits, (long)rows * cols, nameof(logits));
        GpuBufferCapacity.Require(topProbs, (long)rows * k, nameof(topProbs));
        GpuBufferCapacity.Require(topIndices, (long)rows * k, nameof(topIndices));

        IntPtr pLogits = logits.Handle;
        IntPtr pProbs = topProbs.Handle;
        IntPtr pIndices = topIndices.Handle;
        int r = rows;
        int c = cols;
        int kk = k;
        float invTemp = 1f / temperature;
        uint gridX = ComputeCudaKdRowBlocks(rows);

        void** args = stackalloc void*[7];
        args[0] = &pLogits;
        args[1] = &pProbs;
        args[2] = &pIndices;
        args[3] = &r;
        args[4] = &c;
        args[5] = &kk;
        args[6] = &invTemp;

        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(kernel, gridX, 1, 1, 256, 1, 1, args, 0);
            }
        }
        return true;
    }

    /// <inheritdoc/>
    unsafe bool ISparseDistillationTeacherGradientBackend.TrySparseTopKDistillationTeacherGradient(
        IGpuBuffer studentLogits,
        IGpuBuffer teacherTopProbs,
        IGpuBuffer teacherTopIndices,
        IGpuBuffer rowStats,
        IGpuBuffer gradOutput,
        IGpuBuffer gradTeacherTopProbs,
        int rows,
        int cols,
        int k,
        float temperature,
        float softWeight,
        bool add)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || IsInvalidTemperature(temperature) || float.IsNaN(softWeight) || float.IsInfinity(softWeight))
        {
            return false;
        }
        if (!EnsureKnowledgeDistillationKernelsLoaded()
            || !_kernelCache.TryGetValue("kd_sparse_bwd_teacher_f32", out IntPtr teacherKernel))
        {
            return false;
        }

        long total = (long)rows * cols;
        long topTotal = (long)rows * k;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherTopProbs, topTotal, nameof(teacherTopProbs));
        GpuBufferCapacity.Require(teacherTopIndices, topTotal, nameof(teacherTopIndices));
        GpuBufferCapacity.Require(rowStats, (long)KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows, nameof(rowStats));
        GpuBufferCapacity.Require(gradOutput, 1, nameof(gradOutput));
        GpuBufferCapacity.Require(gradTeacherTopProbs, topTotal, nameof(gradTeacherTopProbs));

        IntPtr pS = studentLogits.Handle;
        IntPtr pQ = teacherTopProbs.Handle;
        IntPtr pTopIdx = teacherTopIndices.Handle;
        IntPtr pStats = rowStats.Handle;
        IntPtr pGradOut = gradOutput.Handle;
        IntPtr pGradQ = gradTeacherTopProbs.Handle;
        int r = rows;
        int c = cols;
        int kk = k;
        float invTemp = 1f / temperature;
        float softWeightTempSq = softWeight * temperature * temperature;
        int addFlag = add ? 1 : 0;
        uint gridX = (uint)Math.Min(4096L, Math.Max(1L, (topTotal + 255L) / 256L));

        void** args = stackalloc void*[12];
        args[0] = &pS;
        args[1] = &pQ;
        args[2] = &pTopIdx;
        args[3] = &pStats;
        args[4] = &pGradOut;
        args[5] = &pGradQ;
        args[6] = &r;
        args[7] = &c;
        args[8] = &kk;
        args[9] = &invTemp;
        args[10] = &softWeightTempSq;
        args[11] = &addFlag;

        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(teacherKernel, gridX, 1, 1, 256, 1, 1, args, 0);
            }
        }
        return true;
    }
}
