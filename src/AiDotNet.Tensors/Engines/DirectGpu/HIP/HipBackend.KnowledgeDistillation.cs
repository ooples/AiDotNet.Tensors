// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading;
using AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

public sealed partial class HipBackend : IKnowledgeDistillationBackend, ISparseDistillationTeacherGradientBackend
{
    bool IKnowledgeDistillationBackend.AccumulatesComponentsInForward => false;

    private const string KnowledgeDistillationHipModuleName = "aidn_hip_knowledge_distillation_kernels";

    internal static string KnowledgeDistillationHipSource => HipKnowledgeDistillationKernels.GetSource();

    private object? _kdLock;
    private CompiledHipKdModule? _kdModule;
    private bool _kdCompileFailed;

    private object EnsureKdLock()
    {
        object? existing = Volatile.Read(ref _kdLock);
        if (existing is not null)
            return existing;
        var created = new object();
        return Interlocked.CompareExchange(ref _kdLock, created, null) ?? created;
    }

    private CompiledHipKdModule? EnsureKnowledgeDistillationKernelsLoaded()
    {
        if (_disposed || !IsAvailable)
            return null;

        CompiledHipKdModule? existing = Volatile.Read(ref _kdModule);
        if (existing is not null)
            return existing;
        if (Volatile.Read(ref _kdCompileFailed))
            return null;

        lock (EnsureKdLock())
        {
            if (_disposed || !IsAvailable || _kdCompileFailed)
                return null;
            if (_kdModule is not null)
                return _kdModule;

            try
            {
                ((IThreadContextBackend)this).EnsureContextCurrent();
                var compiled = CompileHipKdModule();
                bool published = false;
                try
                {
                    Volatile.Write(ref _kdModule, compiled);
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
                _kdCompileFailed = true;
                System.Diagnostics.Trace.TraceWarning(
                    $"HIP knowledge distillation kernels failed to compile: {ex.Message}");
                return null;
            }
        }
    }

    private CompiledHipKdModule CompileHipKdModule()
    {
        string preparedSource = HipKernelSourceCompatibility.Prepare(HipKnowledgeDistillationKernels.GetSource());
        IntPtr program = IntPtr.Zero;
        HipRtcResult rtcResult = HipNativeBindings.hiprtcCreateProgram(
            ref program, preparedSource, KnowledgeDistillationHipModuleName,
            0, IntPtr.Zero, IntPtr.Zero);
        if (rtcResult != HipRtcResult.Success)
            throw new InvalidOperationException($"hiprtcCreateProgram failed: {rtcResult}.");

        IntPtr code = IntPtr.Zero;
        IntPtr module = IntPtr.Zero;
        var registeredFunctions = new List<IntPtr>(10);
        try
        {
            string flags = !string.IsNullOrWhiteSpace(_architectureTarget)
                ? HipMfmaKernel.GetCompileFlags(_architectureTarget)
                : HipMfmaKernel.GetCompileFlags(_architecture);
            var options = new List<string>(
                flags.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries))
            {
                "-O3"
            };

            rtcResult = HipNativeBindings.hiprtcCompileProgram(
                program, options.Count, options.ToArray());
            if (rtcResult != HipRtcResult.Success)
            {
                string log = GetHipRtcLog(program);
                throw new InvalidOperationException($"HIPRTC failed to compile KD module: {rtcResult}. {log}");
            }

            UIntPtr codeSize = UIntPtr.Zero;
            rtcResult = HipNativeBindings.hiprtcGetCodeSize(program, ref codeSize);
            ulong nativeBytes = codeSize.ToUInt64();
            if (rtcResult != HipRtcResult.Success || nativeBytes == 0 || nativeBytes > int.MaxValue)
                throw new InvalidOperationException($"HIPRTC returned invalid KD code size: {nativeBytes}.");

            code = Marshal.AllocHGlobal(checked((int)nativeBytes));
            rtcResult = HipNativeBindings.hiprtcGetCode(program, code);
            if (rtcResult != HipRtcResult.Success)
                throw new InvalidOperationException($"hiprtcGetCode failed: {rtcResult}.");

            HipError loadResult = HipNativeBindings.hipModuleLoadData(ref module, code);
            if (loadResult != HipError.Success || module == IntPtr.Zero)
                throw new InvalidOperationException($"hipModuleLoadData failed: {loadResult}.");

            IntPtr Resolve(string entryPoint)
            {
                IntPtr fn = IntPtr.Zero;
                HipError err = HipNativeBindings.hipModuleGetFunction(ref fn, module, entryPoint);
                if (err != HipError.Success || fn == IntPtr.Zero)
                    throw new InvalidOperationException($"hipModuleGetFunction('{entryPoint}') failed: {err}.");
                GpuKernelDiagnostics.RegisterKernelName(fn, entryPoint);
                registeredFunctions.Add(fn);
                return fn;
            }

            IntPtr kReduce = Resolve("kd_reduce_loss_strided_f32");
            IntPtr kFullFwdDense = Resolve("kd_full_fwd_dense_f32");
            IntPtr kFullFwdIndex = Resolve("kd_full_fwd_index_f32");
            IntPtr kFullBwdDense = Resolve("kd_full_bwd_dense_f32");
            IntPtr kFullBwdIndex = Resolve("kd_full_bwd_index_f32");
            IntPtr kSparseFwdDense = Resolve("kd_sparse_fwd_dense_f32");
            IntPtr kSparseFwdIndex = Resolve("kd_sparse_fwd_index_f32");
            IntPtr kSparseBwdDense = Resolve("kd_sparse_bwd_dense_f32");
            IntPtr kSparseBwdIndex = Resolve("kd_sparse_bwd_index_f32");
            IntPtr kSparseBwdTeacher = Resolve("kd_sparse_bwd_teacher_f32");
            IntPtr kTopK = Resolve("kd_temp_softmax_topk_f32");
            IntPtr kAccumulate = Resolve("kd_accumulate_components_f32");
            IntPtr kTailFwd = Resolve("tail_logsumexp_fwd_f32");
            IntPtr kTailBwd = Resolve("tail_logsumexp_bwd_f32");
            IntPtr[] allFunctions = registeredFunctions.ToArray();
            IntPtr handedModule = module;
            module = IntPtr.Zero;
            registeredFunctions.Clear();

            return new CompiledHipKdModule(
                handedModule,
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
                allFunctions)
            {
                SparseBwdTeacher = kSparseBwdTeacher,
                TailLogSumExpForward = kTailFwd,
                TailLogSumExpBackward = kTailBwd,
            };
        }
        finally
        {
            for (int i = 0; i < registeredFunctions.Count; i++)
                GpuKernelDiagnostics.UnregisterKernelName(registeredFunctions[i]);
            if (module != IntPtr.Zero)
                HipNativeBindings.hipModuleUnload(module);
            if (code != IntPtr.Zero)
                Marshal.FreeHGlobal(code);
            if (program != IntPtr.Zero)
                HipNativeBindings.hiprtcDestroyProgram(ref program);
        }
    }

    private void DisposeKnowledgeDistillationKernels()
    {
        object? gate = Volatile.Read(ref _kdLock);
        if (gate is null)
            return;

        lock (gate)
        {
            CompiledHipKdModule? compiled = Interlocked.Exchange(ref _kdModule, null);
            compiled?.Dispose();
        }
    }

    private static bool IsInvalidHipTemperature(float temperature)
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
        if (rows <= 0 || cols <= 0 || IsInvalidHipTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
            return false;
        CompiledHipKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded();
        if (mod is null)
            return false;

        long total = (long)rows * cols;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherLogits, total, nameof(teacherLogits));
        GpuBufferCapacity.Require(rowStats, (long)KnowledgeDistillationKernelLimits.FullRowStatsStride * rows, nameof(rowStats));
        if (componentOffset < 0 || (componentOffset > 0 && componentOffset < (long)KnowledgeDistillationKernelLimits.FullRowStatsStride * rows))
            return false;
        if (componentOffset > 0)
            GpuBufferCapacity.Require(rowStats, (long)componentOffset + (long)KnowledgeDistillationKernelLimits.ComponentStride * rows, nameof(rowStats));
        int co = componentOffset;
        GpuBufferCapacity.Require(lossOut, 1, nameof(lossOut));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        float invTemp = 1f / temperature;
        float tempSq = temperature * temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;

        IntPtr pS = GetHipFusedBufferHandle(studentLogits, nameof(studentLogits));
        IntPtr pT = GetHipFusedBufferHandle(teacherLogits, nameof(teacherLogits));
        IntPtr pStats = GetHipFusedBufferHandle(rowStats, nameof(rowStats));
        IntPtr pLoss = GetHipFusedBufferHandle(lossOut, nameof(lossOut));
        int r = rows;
        int c = cols;
        int stride = KnowledgeDistillationKernelLimits.FullRowStatsStride;
        int slot = KnowledgeDistillationKernelLimits.FullRowLossSlot;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipRowReductionBlockSize(256);
        uint gridX = (uint)Math.Min(4096, Math.Max(1, rows));

        if (hasLabels && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            IntPtr pIdx = GetHipFusedBufferHandle(trueTargetIndices, nameof(trueTargetIndices));
            void** args = stackalloc void*[11];
            args[0] = &pS; args[1] = &pT; args[2] = &pIdx; args[3] = &pStats;
            args[4] = &r; args[5] = &c; args[6] = &invTemp; args[7] = &tempSq; args[8] = &effAlpha; args[9] = &softWeight;
            args[10] = &co;
            LaunchKernel(mod.FullFwdIndex, gridX, blockX, args);
        }
        else
        {
            if (hasLabels && trueTargets is not null)
                GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
            IntPtr pDense = hasLabels && trueTargets is not null ? GetHipFusedBufferHandle(trueTargets, nameof(trueTargets)) : pS;
            int hl = hasLabels ? 1 : 0;
            void** args = stackalloc void*[12];
            args[0] = &pS; args[1] = &pT; args[2] = &pDense; args[3] = &pStats;
            args[4] = &r; args[5] = &c; args[6] = &invTemp; args[7] = &tempSq; args[8] = &effAlpha; args[9] = &softWeight; args[10] = &hl;
            args[11] = &co;
            LaunchKernel(mod.FullFwdDense, gridX, blockX, args);
        }

        void** rargs = stackalloc void*[5];
        rargs[0] = &pStats; rargs[1] = &pLoss; rargs[2] = &r; rargs[3] = &stride; rargs[4] = &slot;
        LaunchKernel(mod.ReduceLossStrided, 1, blockX, rargs);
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
        CompiledHipKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded();
        if (mod is null)
            return false;

        GpuBufferCapacity.Require(rowStats, (long)componentOffset + (long)KnowledgeDistillationKernelLimits.ComponentStride * rows, nameof(rowStats));
        GpuBufferCapacity.Require(accumulator, KnowledgeDistillationKernelLimits.ComponentStride, nameof(accumulator));
        IntPtr pStats = GetHipFusedBufferHandle(rowStats, nameof(rowStats));
        IntPtr pAcc = GetHipFusedBufferHandle(accumulator, nameof(accumulator));
        int r = rows;
        int co = componentOffset;
        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipRowReductionBlockSize(256);
        void** args = stackalloc void*[4];
        args[0] = &pStats; args[1] = &pAcc; args[2] = &r; args[3] = &co;
        LaunchKernel(mod.AccumulateComponents, 1, blockX, args);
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
        if (rows <= 0 || cols <= 0 || IsInvalidHipTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
            return false;
        CompiledHipKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded();
        if (mod is null)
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

        IntPtr pS = GetHipFusedBufferHandle(studentLogits, nameof(studentLogits));
        IntPtr pT = GetHipFusedBufferHandle(teacherLogits, nameof(teacherLogits));
        IntPtr pStats = GetHipFusedBufferHandle(rowStats, nameof(rowStats));
        IntPtr pGradOut = GetHipFusedBufferHandle(gradOutput, nameof(gradOutput));
        IntPtr pGradStudent = GetHipFusedBufferHandle(gradStudentLogits, nameof(gradStudentLogits));
        int r = rows;
        int c = cols;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipRowReductionBlockSize(256);
        uint gridX = (uint)Math.Min(4096, Math.Max(1, rows));

        if (hasLabels && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            IntPtr pIdx = GetHipFusedBufferHandle(trueTargetIndices, nameof(trueTargetIndices));
            void** args = stackalloc void*[13];
            args[0] = &pS; args[1] = &pT; args[2] = &pIdx; args[3] = &pStats;
            args[4] = &pGradOut; args[5] = &pGradStudent; args[6] = &r; args[7] = &c;
            args[8] = &temp; args[9] = &invTemp; args[10] = &effAlpha; args[11] = &softWeight; args[12] = &addFlag;
            LaunchKernel(mod.FullBwdIndex, gridX, blockX, args);
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        IntPtr pDense = hasLabels && trueTargets is not null ? GetHipFusedBufferHandle(trueTargets, nameof(trueTargets)) : pS;
        int hl = hasLabels ? 1 : 0;
        void** dargs = stackalloc void*[14];
        dargs[0] = &pS; dargs[1] = &pT; dargs[2] = &pDense; dargs[3] = &pStats;
        dargs[4] = &pGradOut; dargs[5] = &pGradStudent; dargs[6] = &r; dargs[7] = &c;
        dargs[8] = &temp; dargs[9] = &invTemp; dargs[10] = &effAlpha; dargs[11] = &softWeight; dargs[12] = &hl; dargs[13] = &addFlag;
        LaunchKernel(mod.FullBwdDense, gridX, blockX, dargs);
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
            || IsInvalidHipTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
        {
            return false;
        }
        CompiledHipKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded();
        if (mod is null)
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
        int co = componentOffset;
        GpuBufferCapacity.Require(lossOut, 1, nameof(lossOut));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        float invTemp = 1f / temperature;
        float tempSq = temperature * temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;

        IntPtr pS = GetHipFusedBufferHandle(studentLogits, nameof(studentLogits));
        IntPtr pQ = GetHipFusedBufferHandle(teacherTopProbs, nameof(teacherTopProbs));
        IntPtr pTopIdx = GetHipFusedBufferHandle(teacherTopIndices, nameof(teacherTopIndices));
        IntPtr pStats = GetHipFusedBufferHandle(rowStats, nameof(rowStats));
        IntPtr pLoss = GetHipFusedBufferHandle(lossOut, nameof(lossOut));
        int r = rows;
        int c = cols;
        int kk = k;
        int stride = KnowledgeDistillationKernelLimits.SparseRowStatsStride;
        int slot = KnowledgeDistillationKernelLimits.SparseRowLossSlot;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipRowReductionBlockSize(256);
        uint gridX = (uint)Math.Min(4096, Math.Max(1, rows));

        if (hasLabels && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            IntPtr pTgtIdx = GetHipFusedBufferHandle(trueTargetIndices, nameof(trueTargetIndices));
            void** args = stackalloc void*[13];
            args[0] = &pS; args[1] = &pQ; args[2] = &pTopIdx; args[3] = &pTgtIdx; args[4] = &pStats;
            args[5] = &r; args[6] = &c; args[7] = &kk; args[8] = &invTemp; args[9] = &tempSq; args[10] = &effAlpha; args[11] = &softWeight;
            args[12] = &co;
            LaunchKernel(mod.SparseFwdIndex, gridX, blockX, args);
        }
        else
        {
            if (hasLabels && trueTargets is not null)
                GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
            IntPtr pDense = hasLabels && trueTargets is not null ? GetHipFusedBufferHandle(trueTargets, nameof(trueTargets)) : pS;
            int hl = hasLabels ? 1 : 0;
            void** args = stackalloc void*[14];
            args[0] = &pS; args[1] = &pQ; args[2] = &pTopIdx; args[3] = &pDense; args[4] = &pStats;
            args[5] = &r; args[6] = &c; args[7] = &kk; args[8] = &invTemp; args[9] = &tempSq; args[10] = &effAlpha; args[11] = &softWeight; args[12] = &hl;
            args[13] = &co;
            LaunchKernel(mod.SparseFwdDense, gridX, blockX, args);
        }

        void** rargs = stackalloc void*[5];
        rargs[0] = &pStats; rargs[1] = &pLoss; rargs[2] = &r; rargs[3] = &stride; rargs[4] = &slot;
        LaunchKernel(mod.ReduceLossStrided, 1, blockX, rargs);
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
            || IsInvalidHipTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
        {
            return false;
        }
        CompiledHipKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded();
        if (mod is null)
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

        IntPtr pS = GetHipFusedBufferHandle(studentLogits, nameof(studentLogits));
        IntPtr pQ = GetHipFusedBufferHandle(teacherTopProbs, nameof(teacherTopProbs));
        IntPtr pTopIdx = GetHipFusedBufferHandle(teacherTopIndices, nameof(teacherTopIndices));
        IntPtr pStats = GetHipFusedBufferHandle(rowStats, nameof(rowStats));
        IntPtr pGradOut = GetHipFusedBufferHandle(gradOutput, nameof(gradOutput));
        IntPtr pGradStudent = GetHipFusedBufferHandle(gradStudentLogits, nameof(gradStudentLogits));
        int r = rows;
        int c = cols;
        int kk = k;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipRowReductionBlockSize(256);
        uint gridX = (uint)Math.Min(4096, Math.Max(1, rows));

        if (hasLabels && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            IntPtr pTgtIdx = GetHipFusedBufferHandle(trueTargetIndices, nameof(trueTargetIndices));
            void** args = stackalloc void*[15];
            args[0] = &pS; args[1] = &pQ; args[2] = &pTopIdx; args[3] = &pTgtIdx; args[4] = &pStats;
            args[5] = &pGradOut; args[6] = &pGradStudent; args[7] = &r; args[8] = &c; args[9] = &kk;
            args[10] = &temp; args[11] = &invTemp; args[12] = &effAlpha; args[13] = &softWeight; args[14] = &addFlag;
            LaunchKernel(mod.SparseBwdIndex, gridX, blockX, args);
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        IntPtr pDense = hasLabels && trueTargets is not null ? GetHipFusedBufferHandle(trueTargets, nameof(trueTargets)) : pS;
        int hl = hasLabels ? 1 : 0;
        void** dargs = stackalloc void*[16];
        dargs[0] = &pS; dargs[1] = &pQ; dargs[2] = &pTopIdx; dargs[3] = &pDense; dargs[4] = &pStats;
        dargs[5] = &pGradOut; dargs[6] = &pGradStudent; dargs[7] = &r; dargs[8] = &c; dargs[9] = &kk;
        dargs[10] = &temp; dargs[11] = &invTemp; dargs[12] = &effAlpha; dargs[13] = &softWeight; dargs[14] = &hl; dargs[15] = &addFlag;
        LaunchKernel(mod.SparseBwdDense, gridX, blockX, dargs);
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
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK || IsInvalidHipTemperature(temperature))
            return false;
        CompiledHipKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded();
        if (mod is null)
            return false;

        GpuBufferCapacity.Require(logits, (long)rows * cols, nameof(logits));
        GpuBufferCapacity.Require(topProbs, (long)rows * k, nameof(topProbs));
        GpuBufferCapacity.Require(topIndices, (long)rows * k, nameof(topIndices));

        IntPtr pLogits = GetHipFusedBufferHandle(logits, nameof(logits));
        IntPtr pProbs = GetHipFusedBufferHandle(topProbs, nameof(topProbs));
        IntPtr pIndices = GetHipFusedBufferHandle(topIndices, nameof(topIndices));
        int r = rows;
        int c = cols;
        int kk = k;
        float invTemp = 1f / temperature;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipRowReductionBlockSize(256);
        uint gridX = (uint)Math.Min(4096, Math.Max(1, rows));

        void** args = stackalloc void*[7];
        args[0] = &pLogits; args[1] = &pProbs; args[2] = &pIndices;
        args[3] = &r; args[4] = &c; args[5] = &kk; args[6] = &invTemp;
        LaunchKernel(mod.TempSoftmaxTopK, gridX, blockX, args);
        return true;
    }

    private sealed class CompiledHipKdModule : IDisposable
    {
        private IntPtr _module;
        private IntPtr[]? _functions;

        internal CompiledHipKdModule(
            IntPtr module,
            IntPtr reduceLossStrided,
            IntPtr fullFwdDense,
            IntPtr fullFwdIndex,
            IntPtr fullBwdDense,
            IntPtr fullBwdIndex,
            IntPtr sparseFwdDense,
            IntPtr sparseFwdIndex,
            IntPtr sparseBwdDense,
            IntPtr sparseBwdIndex,
            IntPtr tempSoftmaxTopK,
            IntPtr accumulateComponents,
            IntPtr[] functions)
        {
            _module = module;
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
            _functions = functions;
        }

        internal IntPtr ReduceLossStrided { get; }
        internal IntPtr FullFwdDense { get; }
        internal IntPtr FullFwdIndex { get; }
        internal IntPtr FullBwdDense { get; }
        internal IntPtr FullBwdIndex { get; }
        internal IntPtr SparseFwdDense { get; }
        internal IntPtr SparseFwdIndex { get; }
        internal IntPtr SparseBwdDense { get; }
        internal IntPtr SparseBwdIndex { get; }
        internal IntPtr SparseBwdTeacher { get; set; }
        internal IntPtr TempSoftmaxTopK { get; }
        internal IntPtr AccumulateComponents { get; }
        internal IntPtr TailLogSumExpForward { get; init; }
        internal IntPtr TailLogSumExpBackward { get; init; }

        public void Dispose()
        {
            IntPtr[]? fns = Interlocked.Exchange(ref _functions, null);
            if (fns is not null)
            {
                for (int i = 0; i < fns.Length; i++)
                {
                    if (fns[i] != IntPtr.Zero)
                        GpuKernelDiagnostics.UnregisterKernelName(fns[i]);
                }
            }

            IntPtr mod = Interlocked.Exchange(ref _module, IntPtr.Zero);
            if (mod != IntPtr.Zero)
                HipNativeBindings.hipModuleUnload(mod);
        }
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
            || IsInvalidHipTemperature(temperature) || float.IsNaN(softWeight) || float.IsInfinity(softWeight))
        {
            return false;
        }
        CompiledHipKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded();
        if (mod is null || mod.SparseBwdTeacher == IntPtr.Zero)
            return false;

        long total = (long)rows * cols;
        long topTotal = (long)rows * k;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherTopProbs, topTotal, nameof(teacherTopProbs));
        GpuBufferCapacity.Require(teacherTopIndices, topTotal, nameof(teacherTopIndices));
        GpuBufferCapacity.Require(rowStats, (long)KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows, nameof(rowStats));
        GpuBufferCapacity.Require(gradOutput, 1, nameof(gradOutput));
        GpuBufferCapacity.Require(gradTeacherTopProbs, topTotal, nameof(gradTeacherTopProbs));

        IntPtr pS = GetHipFusedBufferHandle(studentLogits, nameof(studentLogits));
        IntPtr pQ = GetHipFusedBufferHandle(teacherTopProbs, nameof(teacherTopProbs));
        IntPtr pTopIdx = GetHipFusedBufferHandle(teacherTopIndices, nameof(teacherTopIndices));
        IntPtr pStats = GetHipFusedBufferHandle(rowStats, nameof(rowStats));
        IntPtr pGradOut = GetHipFusedBufferHandle(gradOutput, nameof(gradOutput));
        IntPtr pGradQ = GetHipFusedBufferHandle(gradTeacherTopProbs, nameof(gradTeacherTopProbs));
        int r = rows;
        int c = cols;
        int kk = k;
        float invTemp = 1f / temperature;
        float softWeightTempSq = softWeight * temperature * temperature;
        int addFlag = add ? 1 : 0;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipPointwiseBlockSize();
        uint gridX = (uint)Math.Min(4096L, Math.Max(1L, (topTotal + blockX - 1L) / blockX));
        void** args = stackalloc void*[12];
        args[0] = &pS; args[1] = &pQ; args[2] = &pTopIdx; args[3] = &pStats; args[4] = &pGradOut; args[5] = &pGradQ;
        args[6] = &r; args[7] = &c; args[8] = &kk; args[9] = &invTemp; args[10] = &softWeightTempSq; args[11] = &addFlag;
        LaunchKernel(mod.SparseBwdTeacher, gridX, blockX, args);
        return true;
    }
}
