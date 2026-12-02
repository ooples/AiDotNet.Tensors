// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Threading;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL;

public sealed partial class OpenClBackend : IKnowledgeDistillationBackend, ISparseDistillationTeacherGradientBackend
{
    bool IKnowledgeDistillationBackend.AccumulatesComponentsInForward => false;

    internal static string[] KnowledgeDistillationOpenClKernelNames => OpenClKnowledgeDistillationKernels.GetKernelNames();

    internal static string KnowledgeDistillationOpenClSource => OpenClKnowledgeDistillationKernels.GetSource();

    private object? _knowledgeDistillationLock;
    private CompiledOpenClKdModule? _knowledgeDistillationModule;
    private bool _knowledgeDistillationCompileFailed;

    private object EnsureKnowledgeDistillationLock()
    {
        object? existing = Volatile.Read(ref _knowledgeDistillationLock);
        if (existing is not null)
            return existing;
        var created = new object();
        return Interlocked.CompareExchange(ref _knowledgeDistillationLock, created, null) ?? created;
    }

    private CompiledOpenClKdModule? EnsureKnowledgeDistillationKernelsLoaded(out DirectOpenClContext? activeContext)
    {
        activeContext = _context;
        if (_disposed || !IsAvailable || activeContext is null)
            return null;

        CompiledOpenClKdModule? existing = Volatile.Read(ref _knowledgeDistillationModule);
        if (existing is not null)
            return existing;
        if (Volatile.Read(ref _knowledgeDistillationCompileFailed))
            return null;

        lock (EnsureKnowledgeDistillationLock())
        {
            activeContext = _context;
            if (_disposed || !IsAvailable || activeContext is null || _knowledgeDistillationCompileFailed)
                return null;
            if (_knowledgeDistillationModule is not null)
                return _knowledgeDistillationModule;

            try
            {
                CompiledOpenClKdModule compiled = CompileOpenClKnowledgeDistillationModule(activeContext);
                bool published = false;
                try
                {
                    Volatile.Write(ref _knowledgeDistillationModule, compiled);
                    published = true;
                    return compiled;
                }
                finally
                {
                    if (!published)
                        compiled.Dispose();
                }
            }
            catch (Exception ex) when (ex is InvalidOperationException or ArgumentException or NotSupportedException or DllNotFoundException or EntryPointNotFoundException or BadImageFormatException)
            {
                _knowledgeDistillationCompileFailed = true;
                System.Diagnostics.Trace.TraceWarning(
                    $"OpenCL knowledge distillation kernels failed to compile: {ex.Message}");
                return null;
            }
        }
    }

    private static CompiledOpenClKdModule CompileOpenClKnowledgeDistillationModule(DirectOpenClContext context)
    {
        string source = OpenClKnowledgeDistillationKernels.GetSource();
        string buildFlags = OpenClBuildOptions.StrictMathFlags;
        DirectOpenClProgram? program = DirectOpenClProgram.TryCreateFromCache(context, source, buildFlags);
        if (program is null)
        {
            program = new DirectOpenClProgram(context, source);
            try
            {
                program.Build(buildFlags);
            }
            catch
            {
                program.Dispose();
                throw;
            }
        }

        var createdKernels = new List<DirectOpenClKernel>(10);
        try
        {
            DirectOpenClKernel Create(string name)
            {
                var kernel = new DirectOpenClKernel(context, program, name);
                createdKernels.Add(kernel);
                return kernel;
            }

            DirectOpenClKernel kReduce = Create("kd_reduce_loss_strided_f32");
            DirectOpenClKernel kFullFwdDense = Create("kd_full_fwd_dense_f32");
            DirectOpenClKernel kFullFwdIndex = Create("kd_full_fwd_index_f32");
            DirectOpenClKernel kFullBwdDense = Create("kd_full_bwd_dense_f32");
            DirectOpenClKernel kFullBwdIndex = Create("kd_full_bwd_index_f32");
            DirectOpenClKernel kSparseFwdDense = Create("kd_sparse_fwd_dense_f32");
            DirectOpenClKernel kSparseFwdIndex = Create("kd_sparse_fwd_index_f32");
            DirectOpenClKernel kSparseBwdDense = Create("kd_sparse_bwd_dense_f32");
            DirectOpenClKernel kSparseBwdIndex = Create("kd_sparse_bwd_index_f32");
            DirectOpenClKernel kSparseBwdTeacher = Create("kd_sparse_bwd_teacher_f32");
            DirectOpenClKernel kTopK = Create("kd_temp_softmax_topk_f32");
            DirectOpenClKernel kAccumulate = Create("kd_accumulate_components_f32");
            DirectOpenClKernel kTailFwd = Create("tail_logsumexp_fwd_f32");
            DirectOpenClKernel kTailBwd = Create("tail_logsumexp_bwd_f32");
            DirectOpenClKernel[] allKernels = createdKernels.ToArray();
            createdKernels.Clear();

            return new CompiledOpenClKdModule(
                program,
                kReduce,
                kFullFwdDense,
                kFullFwdIndex,
                kFullBwdDense,
                kFullBwdIndex,
                kSparseFwdDense,
                kSparseFwdIndex,
                kSparseBwdDense,
                kSparseBwdIndex,
                kTopK,
                kAccumulate,
                allKernels)
            {
                SparseBwdTeacher = kSparseBwdTeacher,
                TailLogSumExpForward = kTailFwd,
                TailLogSumExpBackward = kTailBwd,
            };
        }
        catch
        {
            for (int i = 0; i < createdKernels.Count; i++)
                createdKernels[i].Dispose();
            program.Dispose();
            throw;
        }
    }

    private void DisposeKnowledgeDistillationKernels()
    {
        object? gate = Volatile.Read(ref _knowledgeDistillationLock);
        if (gate is null)
            return;

        lock (gate)
        {
            CompiledOpenClKdModule? compiled = Interlocked.Exchange(ref _knowledgeDistillationModule, null);
            compiled?.Dispose();
        }
    }

    private static int ComputeOpenClKdRowGlobalSize(int rows, int localSize)
    {
        int groups = Math.Min(4096, Math.Max(1, rows));
        return groups * localSize;
    }

    private static bool IsInvalidOpenClTemperature(float temperature)
        => float.IsNaN(temperature) || temperature <= 0f || float.IsInfinity(temperature);

    private void LaunchOpenClLossReduction(DirectOpenClKernel reduceKernel, IntPtr hStats, IntPtr hLoss, int rows, int stride, int slot)
    {
        int localSize = SelectOpenClRowReductionLocalSize(reduceKernel, rows);
        uint arg = 0;
        reduceKernel.SetArg(arg++, hStats);
        reduceKernel.SetArg(arg++, hLoss);
        reduceKernel.SetArg(arg++, rows);
        reduceKernel.SetArg(arg++, stride);
        reduceKernel.SetArg(arg, slot);
        reduceKernel.Execute1D(localSize, localSize);
    }

    bool IKnowledgeDistillationBackend.TryDistillationLossForward(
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
        if (rows <= 0 || cols <= 0 || IsInvalidOpenClTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
            return false;
        CompiledOpenClKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null || !mod.ReduceLossStrided.FitsDeviceLocalMemory)
            return false;

        long total = (long)rows * cols;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherLogits, total, nameof(teacherLogits));
        GpuBufferCapacity.Require(rowStats, (long)KnowledgeDistillationKernelLimits.FullRowStatsStride * rows, nameof(rowStats));
        if (componentOffset < 0 || (componentOffset > 0 && componentOffset < (long)KnowledgeDistillationKernelLimits.FullRowStatsStride * rows))
            return false;
        if (componentOffset > 0)
            GpuBufferCapacity.Require(rowStats, (long)componentOffset + (long)KnowledgeDistillationKernelLimits.ComponentStride * rows, nameof(rowStats));
        GpuBufferCapacity.Require(lossOut, 1, nameof(lossOut));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        float invTemp = 1f / temperature;
        float tempSq = temperature * temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;

        IntPtr hS = GetOpenClFusedBufferHandle(context, studentLogits, nameof(studentLogits));
        IntPtr hT = GetOpenClFusedBufferHandle(context, teacherLogits, nameof(teacherLogits));
        IntPtr hStats = GetOpenClFusedBufferHandle(context, rowStats, nameof(rowStats));
        IntPtr hLoss = GetOpenClFusedBufferHandle(context, lossOut, nameof(lossOut));

        if (hasLabels && trueTargetIndices is not null)
        {
            if (!mod.FullFwdIndex.FitsDeviceLocalMemory)
                return false;
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            IntPtr hIdx = GetOpenClFusedBufferHandle(context, trueTargetIndices, nameof(trueTargetIndices));

            DirectOpenClKernel k = mod.FullFwdIndex;
            int localSize = SelectOpenClRowReductionLocalSize(k, cols);
            int globalSize = ComputeOpenClKdRowGlobalSize(rows, localSize);
            uint arg = 0;
            k.SetArg(arg++, hS);
            k.SetArg(arg++, hT);
            k.SetArg(arg++, hIdx);
            k.SetArg(arg++, hStats);
            k.SetArg(arg++, rows);
            k.SetArg(arg++, cols);
            k.SetArg(arg++, invTemp);
            k.SetArg(arg++, tempSq);
            k.SetArg(arg++, effAlpha);
            k.SetArg(arg++, softWeight);
            k.SetArg(arg, componentOffset);
            k.Execute1D(globalSize, localSize);

            LaunchOpenClLossReduction(
                mod.ReduceLossStrided, hStats, hLoss, rows,
                KnowledgeDistillationKernelLimits.FullRowStatsStride,
                KnowledgeDistillationKernelLimits.FullRowLossSlot);
            return true;
        }

        if (!mod.FullFwdDense.FitsDeviceLocalMemory)
            return false;
        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));

        IntPtr hDense = hasLabels && trueTargets is not null
            ? GetOpenClFusedBufferHandle(context, trueTargets, nameof(trueTargets))
            : hS;
        int hl = hasLabels ? 1 : 0;

        DirectOpenClKernel kd = mod.FullFwdDense;
        int localSz = SelectOpenClRowReductionLocalSize(kd, cols);
        int globalSz = ComputeOpenClKdRowGlobalSize(rows, localSz);
        uint darg = 0;
        kd.SetArg(darg++, hS);
        kd.SetArg(darg++, hT);
        kd.SetArg(darg++, hDense);
        kd.SetArg(darg++, hStats);
        kd.SetArg(darg++, rows);
        kd.SetArg(darg++, cols);
        kd.SetArg(darg++, invTemp);
        kd.SetArg(darg++, tempSq);
        kd.SetArg(darg++, effAlpha);
        kd.SetArg(darg++, softWeight);
        kd.SetArg(darg++, hl);
        kd.SetArg(darg, componentOffset);
        kd.Execute1D(globalSz, localSz);

        LaunchOpenClLossReduction(
            mod.ReduceLossStrided, hStats, hLoss, rows,
            KnowledgeDistillationKernelLimits.FullRowStatsStride,
            KnowledgeDistillationKernelLimits.FullRowLossSlot);
        return true;
    }

    bool IKnowledgeDistillationBackend.TryAccumulateDistillationComponents(
        IGpuBuffer rowStats,
        int componentOffset,
        int rows,
        IGpuBuffer accumulator)
    {
        if (rows <= 0 || componentOffset <= 0)
            return false;
        CompiledOpenClKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null || !mod.AccumulateComponents.FitsDeviceLocalMemory)
            return false;

        GpuBufferCapacity.Require(rowStats, (long)componentOffset + (long)KnowledgeDistillationKernelLimits.ComponentStride * rows, nameof(rowStats));
        GpuBufferCapacity.Require(accumulator, KnowledgeDistillationKernelLimits.ComponentStride, nameof(accumulator));
        IntPtr hStats = GetOpenClFusedBufferHandle(context, rowStats, nameof(rowStats));
        IntPtr hAcc = GetOpenClFusedBufferHandle(context, accumulator, nameof(accumulator));
        var k = mod.AccumulateComponents;
        int localSize = SelectOpenClRowReductionLocalSize(k, rows);
        uint arg = 0;
        k.SetArg(arg++, hStats);
        k.SetArg(arg++, hAcc);
        k.SetArg(arg++, rows);
        k.SetArg(arg, componentOffset);
        k.Execute1D(localSize, localSize);
        return true;
    }

    bool IKnowledgeDistillationBackend.TryDistillationLossBackward(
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
        if (rows <= 0 || cols <= 0 || IsInvalidOpenClTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
            return false;
        CompiledOpenClKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null)
            return false;

        long total = (long)rows * cols;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherLogits, total, nameof(teacherLogits));
        GpuBufferCapacity.Require(rowStats, (long)KnowledgeDistillationKernelLimits.FullRowStatsStride * rows, nameof(rowStats));
        GpuBufferCapacity.Require(gradOutput, 1, nameof(gradOutput));
        GpuBufferCapacity.Require(gradStudentLogits, total, nameof(gradStudentLogits));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        float invTemp = 1f / temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;
        int addFlag = add ? 1 : 0;

        IntPtr hS = GetOpenClFusedBufferHandle(context, studentLogits, nameof(studentLogits));
        IntPtr hT = GetOpenClFusedBufferHandle(context, teacherLogits, nameof(teacherLogits));
        IntPtr hStats = GetOpenClFusedBufferHandle(context, rowStats, nameof(rowStats));
        IntPtr hGradOut = GetOpenClFusedBufferHandle(context, gradOutput, nameof(gradOutput));
        IntPtr hGradStudent = GetOpenClFusedBufferHandle(context, gradStudentLogits, nameof(gradStudentLogits));

        if (hasLabels && trueTargetIndices is not null)
        {
            if (!mod.FullBwdIndex.FitsDeviceLocalMemory)
                return false;
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            IntPtr hIdx = GetOpenClFusedBufferHandle(context, trueTargetIndices, nameof(trueTargetIndices));

            DirectOpenClKernel k = mod.FullBwdIndex;
            int localSize = SelectOpenClRowReductionLocalSize(k, cols);
            int globalSize = ComputeOpenClKdRowGlobalSize(rows, localSize);
            uint arg = 0;
            k.SetArg(arg++, hS);
            k.SetArg(arg++, hT);
            k.SetArg(arg++, hIdx);
            k.SetArg(arg++, hStats);
            k.SetArg(arg++, hGradOut);
            k.SetArg(arg++, hGradStudent);
            k.SetArg(arg++, rows);
            k.SetArg(arg++, cols);
            k.SetArg(arg++, temperature);
            k.SetArg(arg++, invTemp);
            k.SetArg(arg++, effAlpha);
            k.SetArg(arg++, softWeight);
            k.SetArg(arg, addFlag);
            k.Execute1D(globalSize, localSize);
            return true;
        }

        if (!mod.FullBwdDense.FitsDeviceLocalMemory)
            return false;
        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));

        IntPtr hDense = hasLabels && trueTargets is not null
            ? GetOpenClFusedBufferHandle(context, trueTargets, nameof(trueTargets))
            : hS;
        int hl = hasLabels ? 1 : 0;

        DirectOpenClKernel kd = mod.FullBwdDense;
        int localSz = SelectOpenClRowReductionLocalSize(kd, cols);
        int globalSz = ComputeOpenClKdRowGlobalSize(rows, localSz);
        uint darg = 0;
        kd.SetArg(darg++, hS);
        kd.SetArg(darg++, hT);
        kd.SetArg(darg++, hDense);
        kd.SetArg(darg++, hStats);
        kd.SetArg(darg++, hGradOut);
        kd.SetArg(darg++, hGradStudent);
        kd.SetArg(darg++, rows);
        kd.SetArg(darg++, cols);
        kd.SetArg(darg++, temperature);
        kd.SetArg(darg++, invTemp);
        kd.SetArg(darg++, effAlpha);
        kd.SetArg(darg++, softWeight);
        kd.SetArg(darg++, hl);
        kd.SetArg(darg, addFlag);
        kd.Execute1D(globalSz, localSz);
        return true;
    }

    bool IKnowledgeDistillationBackend.TrySparseTopKDistillationLossForward(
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
            || IsInvalidOpenClTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
        {
            return false;
        }
        CompiledOpenClKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null || !mod.ReduceLossStrided.FitsDeviceLocalMemory)
            return false;

        long total = (long)rows * cols;
        long topTotal = (long)rows * k;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherTopProbs, topTotal, nameof(teacherTopProbs));
        GpuBufferCapacity.Require(teacherTopIndices, topTotal, nameof(teacherTopIndices));
        GpuBufferCapacity.Require(rowStats, (long)KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows, nameof(rowStats));
        if (componentOffset < 0 || (componentOffset > 0 && componentOffset < (long)KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows))
            return false;
        if (componentOffset > 0)
            GpuBufferCapacity.Require(rowStats, (long)componentOffset + (long)KnowledgeDistillationKernelLimits.ComponentStride * rows, nameof(rowStats));
        GpuBufferCapacity.Require(lossOut, 1, nameof(lossOut));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        float invTemp = 1f / temperature;
        float tempSq = temperature * temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;

        IntPtr hS = GetOpenClFusedBufferHandle(context, studentLogits, nameof(studentLogits));
        IntPtr hQ = GetOpenClFusedBufferHandle(context, teacherTopProbs, nameof(teacherTopProbs));
        IntPtr hTopIdx = GetOpenClFusedBufferHandle(context, teacherTopIndices, nameof(teacherTopIndices));
        IntPtr hStats = GetOpenClFusedBufferHandle(context, rowStats, nameof(rowStats));
        IntPtr hLoss = GetOpenClFusedBufferHandle(context, lossOut, nameof(lossOut));

        if (hasLabels && trueTargetIndices is not null)
        {
            if (!mod.SparseFwdIndex.FitsDeviceLocalMemory)
                return false;
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            IntPtr hTgtIdx = GetOpenClFusedBufferHandle(context, trueTargetIndices, nameof(trueTargetIndices));

            DirectOpenClKernel kern = mod.SparseFwdIndex;
            int localSize = SelectOpenClRowReductionLocalSize(kern, Math.Max(cols, k));
            int globalSize = ComputeOpenClKdRowGlobalSize(rows, localSize);
            uint arg = 0;
            kern.SetArg(arg++, hS);
            kern.SetArg(arg++, hQ);
            kern.SetArg(arg++, hTopIdx);
            kern.SetArg(arg++, hTgtIdx);
            kern.SetArg(arg++, hStats);
            kern.SetArg(arg++, rows);
            kern.SetArg(arg++, cols);
            kern.SetArg(arg++, k);
            kern.SetArg(arg++, invTemp);
            kern.SetArg(arg++, tempSq);
            kern.SetArg(arg++, effAlpha);
            kern.SetArg(arg++, softWeight);
            kern.SetArg(arg, componentOffset);
            kern.Execute1D(globalSize, localSize);

            LaunchOpenClLossReduction(
                mod.ReduceLossStrided, hStats, hLoss, rows,
                KnowledgeDistillationKernelLimits.SparseRowStatsStride,
                KnowledgeDistillationKernelLimits.SparseRowLossSlot);
            return true;
        }

        if (!mod.SparseFwdDense.FitsDeviceLocalMemory)
            return false;
        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));

        IntPtr hDense = hasLabels && trueTargets is not null
            ? GetOpenClFusedBufferHandle(context, trueTargets, nameof(trueTargets))
            : hS;
        int hl = hasLabels ? 1 : 0;

        DirectOpenClKernel kd = mod.SparseFwdDense;
        int localSz = SelectOpenClRowReductionLocalSize(kd, Math.Max(cols, k));
        int globalSz = ComputeOpenClKdRowGlobalSize(rows, localSz);
        uint darg = 0;
        kd.SetArg(darg++, hS);
        kd.SetArg(darg++, hQ);
        kd.SetArg(darg++, hTopIdx);
        kd.SetArg(darg++, hDense);
        kd.SetArg(darg++, hStats);
        kd.SetArg(darg++, rows);
        kd.SetArg(darg++, cols);
        kd.SetArg(darg++, k);
        kd.SetArg(darg++, invTemp);
        kd.SetArg(darg++, tempSq);
        kd.SetArg(darg++, effAlpha);
        kd.SetArg(darg++, softWeight);
        kd.SetArg(darg++, hl);
        kd.SetArg(darg, componentOffset);
        kd.Execute1D(globalSz, localSz);

        LaunchOpenClLossReduction(
            mod.ReduceLossStrided, hStats, hLoss, rows,
            KnowledgeDistillationKernelLimits.SparseRowStatsStride,
            KnowledgeDistillationKernelLimits.SparseRowLossSlot);
        return true;
    }

    bool IKnowledgeDistillationBackend.TrySparseTopKDistillationLossBackward(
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
            || IsInvalidOpenClTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
        {
            return false;
        }
        CompiledOpenClKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null)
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
        float invTemp = 1f / temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;
        int addFlag = add ? 1 : 0;

        IntPtr hS = GetOpenClFusedBufferHandle(context, studentLogits, nameof(studentLogits));
        IntPtr hQ = GetOpenClFusedBufferHandle(context, teacherTopProbs, nameof(teacherTopProbs));
        IntPtr hTopIdx = GetOpenClFusedBufferHandle(context, teacherTopIndices, nameof(teacherTopIndices));
        IntPtr hStats = GetOpenClFusedBufferHandle(context, rowStats, nameof(rowStats));
        IntPtr hGradOut = GetOpenClFusedBufferHandle(context, gradOutput, nameof(gradOutput));
        IntPtr hGradStudent = GetOpenClFusedBufferHandle(context, gradStudentLogits, nameof(gradStudentLogits));

        if (hasLabels && trueTargetIndices is not null)
        {
            if (!mod.SparseBwdIndex.FitsDeviceLocalMemory)
                return false;
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            IntPtr hTgtIdx = GetOpenClFusedBufferHandle(context, trueTargetIndices, nameof(trueTargetIndices));

            DirectOpenClKernel kern = mod.SparseBwdIndex;
            int localSize = SelectOpenClRowReductionLocalSize(kern, Math.Max(cols, k));
            int globalSize = ComputeOpenClKdRowGlobalSize(rows, localSize);
            uint arg = 0;
            kern.SetArg(arg++, hS);
            kern.SetArg(arg++, hQ);
            kern.SetArg(arg++, hTopIdx);
            kern.SetArg(arg++, hTgtIdx);
            kern.SetArg(arg++, hStats);
            kern.SetArg(arg++, hGradOut);
            kern.SetArg(arg++, hGradStudent);
            kern.SetArg(arg++, rows);
            kern.SetArg(arg++, cols);
            kern.SetArg(arg++, k);
            kern.SetArg(arg++, temperature);
            kern.SetArg(arg++, invTemp);
            kern.SetArg(arg++, effAlpha);
            kern.SetArg(arg++, softWeight);
            kern.SetArg(arg, addFlag);
            kern.Execute1D(globalSize, localSize);
            return true;
        }

        if (!mod.SparseBwdDense.FitsDeviceLocalMemory)
            return false;
        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));

        IntPtr hDense = hasLabels && trueTargets is not null
            ? GetOpenClFusedBufferHandle(context, trueTargets, nameof(trueTargets))
            : hS;
        int hl = hasLabels ? 1 : 0;

        DirectOpenClKernel kd = mod.SparseBwdDense;
        int localSz = SelectOpenClRowReductionLocalSize(kd, Math.Max(cols, k));
        int globalSz = ComputeOpenClKdRowGlobalSize(rows, localSz);
        uint darg = 0;
        kd.SetArg(darg++, hS);
        kd.SetArg(darg++, hQ);
        kd.SetArg(darg++, hTopIdx);
        kd.SetArg(darg++, hDense);
        kd.SetArg(darg++, hStats);
        kd.SetArg(darg++, hGradOut);
        kd.SetArg(darg++, hGradStudent);
        kd.SetArg(darg++, rows);
        kd.SetArg(darg++, cols);
        kd.SetArg(darg++, k);
        kd.SetArg(darg++, temperature);
        kd.SetArg(darg++, invTemp);
        kd.SetArg(darg++, effAlpha);
        kd.SetArg(darg++, softWeight);
        kd.SetArg(darg++, hl);
        kd.SetArg(darg, addFlag);
        kd.Execute1D(globalSz, localSz);
        return true;
    }

    bool IKnowledgeDistillationBackend.TryTemperatureSoftmaxTopK(
        IGpuBuffer logits,
        IGpuBuffer topProbs,
        IGpuBuffer topIndices,
        int rows,
        int cols,
        int k,
        float temperature)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK || IsInvalidOpenClTemperature(temperature))
            return false;
        CompiledOpenClKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null || !mod.TempSoftmaxTopK.FitsDeviceLocalMemory)
            return false;

        GpuBufferCapacity.Require(logits, (long)rows * cols, nameof(logits));
        GpuBufferCapacity.Require(topProbs, (long)rows * k, nameof(topProbs));
        GpuBufferCapacity.Require(topIndices, (long)rows * k, nameof(topIndices));

        IntPtr hLogits = GetOpenClFusedBufferHandle(context, logits, nameof(logits));
        IntPtr hProbs = GetOpenClFusedBufferHandle(context, topProbs, nameof(topProbs));
        IntPtr hIndices = GetOpenClFusedBufferHandle(context, topIndices, nameof(topIndices));
        float invTemp = 1f / temperature;

        DirectOpenClKernel kern = mod.TempSoftmaxTopK;
        int localSize = SelectOpenClRowReductionLocalSize(kern, cols);
        int globalSize = ComputeOpenClKdRowGlobalSize(rows, localSize);
        uint arg = 0;
        kern.SetArg(arg++, hLogits);
        kern.SetArg(arg++, hProbs);
        kern.SetArg(arg++, hIndices);
        kern.SetArg(arg++, rows);
        kern.SetArg(arg++, cols);
        kern.SetArg(arg++, k);
        kern.SetArg(arg, invTemp);
        kern.Execute1D(globalSize, localSize);
        return true;
    }

    private sealed class CompiledOpenClKdModule : IDisposable
    {
        private DirectOpenClProgram? _program;
        private DirectOpenClKernel[]? _kernels;

        internal CompiledOpenClKdModule(
            DirectOpenClProgram program,
            DirectOpenClKernel reduceLossStrided,
            DirectOpenClKernel fullFwdDense,
            DirectOpenClKernel fullFwdIndex,
            DirectOpenClKernel fullBwdDense,
            DirectOpenClKernel fullBwdIndex,
            DirectOpenClKernel sparseFwdDense,
            DirectOpenClKernel sparseFwdIndex,
            DirectOpenClKernel sparseBwdDense,
            DirectOpenClKernel sparseBwdIndex,
            DirectOpenClKernel tempSoftmaxTopK,
            DirectOpenClKernel accumulateComponents,
            DirectOpenClKernel[] kernels)
        {
            _program = program;
            ReduceLossStrided = reduceLossStrided;
            FullFwdDense = fullFwdDense;
            FullFwdIndex = fullFwdIndex;
            FullBwdDense = fullBwdDense;
            FullBwdIndex = fullBwdIndex;
            SparseFwdDense = sparseFwdDense;
            SparseFwdIndex = sparseFwdIndex;
            SparseBwdDense = sparseBwdDense;
            SparseBwdIndex = sparseBwdIndex;
            TempSoftmaxTopK = tempSoftmaxTopK;
            AccumulateComponents = accumulateComponents;
            _kernels = kernels;
        }

        internal DirectOpenClKernel ReduceLossStrided { get; }
        internal DirectOpenClKernel FullFwdDense { get; }
        internal DirectOpenClKernel FullFwdIndex { get; }
        internal DirectOpenClKernel FullBwdDense { get; }
        internal DirectOpenClKernel FullBwdIndex { get; }
        internal DirectOpenClKernel SparseFwdDense { get; }
        internal DirectOpenClKernel SparseFwdIndex { get; }
        internal DirectOpenClKernel SparseBwdDense { get; }
        internal DirectOpenClKernel SparseBwdIndex { get; }
        internal DirectOpenClKernel? SparseBwdTeacher { get; set; }
        internal DirectOpenClKernel TempSoftmaxTopK { get; }
        internal DirectOpenClKernel AccumulateComponents { get; }
        internal DirectOpenClKernel? TailLogSumExpForward { get; init; }
        internal DirectOpenClKernel? TailLogSumExpBackward { get; init; }

        public void Dispose()
        {
            DirectOpenClKernel[]? kernels = Interlocked.Exchange(ref _kernels, null);
            if (kernels is not null)
            {
                for (int i = 0; i < kernels.Length; i++)
                    kernels[i].Dispose();
            }

            DirectOpenClProgram? prog = Interlocked.Exchange(ref _program, null);
            prog?.Dispose();
        }
    }

    /// <inheritdoc/>
    bool ISparseDistillationTeacherGradientBackend.TrySparseTopKDistillationTeacherGradient(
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
            || IsInvalidOpenClTemperature(temperature) || float.IsNaN(softWeight) || float.IsInfinity(softWeight))
        {
            return false;
        }
        CompiledOpenClKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null || mod.SparseBwdTeacher is not { } kern)
            return false;

        long total = (long)rows * cols;
        long topTotal = (long)rows * k;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherTopProbs, topTotal, nameof(teacherTopProbs));
        GpuBufferCapacity.Require(teacherTopIndices, topTotal, nameof(teacherTopIndices));
        GpuBufferCapacity.Require(rowStats, (long)KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows, nameof(rowStats));
        GpuBufferCapacity.Require(gradOutput, 1, nameof(gradOutput));
        GpuBufferCapacity.Require(gradTeacherTopProbs, topTotal, nameof(gradTeacherTopProbs));

        IntPtr hS = GetOpenClFusedBufferHandle(context, studentLogits, nameof(studentLogits));
        IntPtr hQ = GetOpenClFusedBufferHandle(context, teacherTopProbs, nameof(teacherTopProbs));
        IntPtr hTopIdx = GetOpenClFusedBufferHandle(context, teacherTopIndices, nameof(teacherTopIndices));
        IntPtr hStats = GetOpenClFusedBufferHandle(context, rowStats, nameof(rowStats));
        IntPtr hGradOut = GetOpenClFusedBufferHandle(context, gradOutput, nameof(gradOutput));
        IntPtr hGradQ = GetOpenClFusedBufferHandle(context, gradTeacherTopProbs, nameof(gradTeacherTopProbs));
        float invTemp = 1f / temperature;
        float softWeightTempSq = softWeight * temperature * temperature;
        int addFlag = add ? 1 : 0;

        uint arg = 0;
        kern.SetArg(arg++, hS);
        kern.SetArg(arg++, hQ);
        kern.SetArg(arg++, hTopIdx);
        kern.SetArg(arg++, hStats);
        kern.SetArg(arg++, hGradOut);
        kern.SetArg(arg++, hGradQ);
        kern.SetArg(arg++, rows);
        kern.SetArg(arg++, cols);
        kern.SetArg(arg++, k);
        kern.SetArg(arg++, invTemp);
        kern.SetArg(arg++, softWeightTempSq);
        kern.SetArg(arg, addFlag);
        LaunchOpenClGridStride1D(kern, (int)Math.Min(int.MaxValue, topTotal));
        return true;
    }
}
