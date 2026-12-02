#if NET7_0_OR_GREATER
using System;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.WebGpu;
using AiDotNet.Tensors.Engines.Gpu;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// WebGPU's GEMMs and its sparse top-K distillation loss kernels, run as the WGSL WebGPU ships (WebGpuKernels.MatMulSource
/// and the WebGpuBackend.WgslKdSparse* modules) on Dawn, dispatched with the uniforms, bindings and workgroup grids
/// WebGpuBackend uses for them: the GEMM paths of WebGpuBackend.GemmAsync and MatMulTransposedAsync, and the bodies of
/// its IKnowledgeDistillationBackend sparse forward and backward. Buffers live on an OpenCL host, as in
/// <see cref="DawnWebGpuBatchBackend"/>; every other operation is forwarded to that host. The dense (full-vocabulary)
/// distillation kernels and the component accumulation are declined, so the engine composes those.
/// </summary>
internal sealed class DawnWebGpuKdBackend : DelegatingGpuBackend, IKnowledgeDistillationBackend, ISparseDistillationTeacherGradientBackend
{
    private readonly OpenClBackend _host;
    private readonly DawnWgslLauncher _dawn;

    public DawnWebGpuKdBackend(OpenClBackend host, DawnWgslLauncher dawn) : base(host)
    {
        _host = host;
        _dawn = dawn;
    }

    private static float U32Bits(int value) => BitConverter.UInt32BitsToSingle((uint)value);

    // WebGpuBackend.ComputeWebGpuKdWorkgroups.
    private static int KdWorkgroups(int rows) => Math.Min(4096, Math.Max(1, rows));

    private static bool InvalidTemperature(float t) => float.IsNaN(t) || t <= 0f || float.IsInfinity(t);

    // One invocation per output in 256-wide workgroups (WebGpuDevice.CalculateWorkgroups1D below the fold limit).
    private static int Workgroups1D(long total)
    {
        if (total <= 0 || (total + 255) / 256 > 65535)
            throw new NotSupportedException("The Dawn harness runs unfolded 1-D grids only.");
        return (int)((total + 255) / 256);
    }

    // ---- GEMM: WebGpuBackend.GemmAsync / MatMulTransposedAsync ----
    public override void Gemm(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1f, float beta = 0f)
    {
        var uniforms = new[] { U32Bits(M), U32Bits(N), U32Bits(K), alpha, beta, 0f, 0f, 0f };
        if ((long)M * N > 256)
            _dawn.Dispatch(_host, "MatMul", WebGpuKernels.MatMulSource, "gemm", new[] { A, B, C }, uniforms, (N + 15) / 16, (M + 15) / 16);
        else
            _dawn.Dispatch(_host, "MatMul", WebGpuKernels.MatMulSource, "gemm_simple", new[] { A, B, C }, uniforms, Workgroups1D((long)M * N));
    }

    public override IGpuBuffer MatMul(IGpuBuffer A, IGpuBuffer B, int M, int N, int K)
    {
        var c = AllocateBuffer(M * N);
        Gemm(A, B, c, M, N, K);
        return c;
    }

    public override void MatMulTransposed(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1f, float beta = 0f)
        => _dawn.Dispatch(_host, "MatMulTransposed", WebGpuKernels.MatMulSource, "gemm_transposed_simple", new[] { A, B, C },
            new[] { U32Bits(M), U32Bits(N), U32Bits(K), alpha, beta, 0f, 0f, 0f }, Workgroups1D((long)M * N));

    // ---- distillation: WebGpuBackend.KnowledgeDistillation's sparse forward and backward ----
    bool IKnowledgeDistillationBackend.AccumulatesComponentsInForward => false;

    bool IKnowledgeDistillationBackend.TryDistillationLossForward(IGpuBuffer studentLogits, IGpuBuffer teacherLogits,
        IGpuBuffer? trueTargets, IGpuBuffer? trueTargetIndices, IGpuBuffer rowStats, IGpuBuffer lossOut, int rows, int cols,
        float temperature, float alpha, int componentOffset, IGpuBuffer? inlineAccumulator) => false;

    bool IKnowledgeDistillationBackend.TryDistillationLossBackward(IGpuBuffer studentLogits, IGpuBuffer teacherLogits,
        IGpuBuffer? trueTargets, IGpuBuffer? trueTargetIndices, IGpuBuffer rowStats, IGpuBuffer gradOutput,
        IGpuBuffer gradStudentLogits, int rows, int cols, float temperature, float alpha, bool add) => false;

    bool IKnowledgeDistillationBackend.TryAccumulateDistillationComponents(IGpuBuffer rowStats, int componentOffset, int rows,
        IGpuBuffer accumulator) => false;

    bool IKnowledgeDistillationBackend.TryTemperatureSoftmaxTopK(IGpuBuffer logits, IGpuBuffer topProbs, IGpuBuffer topIndices,
        int rows, int cols, int k, float temperature) => false;

    bool IKnowledgeDistillationBackend.TrySparseTopKDistillationLossForward(IGpuBuffer studentLogits, IGpuBuffer teacherTopProbs,
        IGpuBuffer teacherTopIndices, IGpuBuffer? trueTargets, IGpuBuffer? trueTargetIndices, IGpuBuffer rowStats,
        IGpuBuffer lossOut, int rows, int cols, int k, float temperature, float alpha, int componentOffset,
        IGpuBuffer? inlineAccumulator)
    {
        if (inlineAccumulator is not null || componentOffset != 0) return false;
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || InvalidTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
            return false;

        int workgroups = KdWorkgroups(rows);
        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        float invTemp = 1f / temperature;
        float tempSq = temperature * temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? 1f - alpha : 1f;
        if (hasLabels && trueTargetIndices is not null)
        {
            _dawn.Dispatch(_host, "KdSparseFwdIndex", WebGpuBackend.WgslKdSparseFwdIndex, "main",
                new[] { studentLogits, teacherTopProbs, teacherTopIndices, trueTargetIndices, rowStats },
                new[] { U32Bits(rows), U32Bits(cols), U32Bits(k), invTemp, tempSq, effAlpha, softWeight, U32Bits(componentOffset) },
                workgroups);
        }
        else
        {
            IGpuBuffer denseBuf = hasLabels && trueTargets is not null ? trueTargets : studentLogits;
            _dawn.Dispatch(_host, "KdSparseFwdDense", WebGpuBackend.WgslKdSparseFwdDense, "main",
                new[] { studentLogits, teacherTopProbs, teacherTopIndices, denseBuf, rowStats },
                new[] { U32Bits(rows), U32Bits(cols), U32Bits(k), invTemp, tempSq, effAlpha, softWeight, U32Bits(hasLabels ? 1 : 0), U32Bits(componentOffset), 0f, 0f, 0f },
                workgroups);
        }

        _dawn.Dispatch(_host, "KdReduceLossStrided", WebGpuBackend.WgslKdReduceLossStrided, "main", new[] { rowStats, lossOut },
            new[] { U32Bits(rows), U32Bits(KnowledgeDistillationKernelLimits.SparseRowStatsStride), U32Bits(KnowledgeDistillationKernelLimits.SparseRowLossSlot), 0f },
            1);
        return true;
    }

    bool IKnowledgeDistillationBackend.TrySparseTopKDistillationLossBackward(IGpuBuffer studentLogits, IGpuBuffer teacherTopProbs,
        IGpuBuffer teacherTopIndices, IGpuBuffer? trueTargets, IGpuBuffer? trueTargetIndices, IGpuBuffer rowStats,
        IGpuBuffer gradOutput, IGpuBuffer gradStudentLogits, int rows, int cols, int k, float temperature, float alpha, bool add)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || InvalidTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
            return false;

        int workgroups = KdWorkgroups(rows);
        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        float invTemp = 1f / temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? 1f - alpha : 1f;
        float addBits = U32Bits(add ? 1 : 0);
        if (hasLabels && trueTargetIndices is not null)
        {
            _dawn.Dispatch(_host, "KdSparseBwdIndex", WebGpuBackend.WgslKdSparseBwdIndex, "main",
                new[] { studentLogits, teacherTopProbs, teacherTopIndices, trueTargetIndices, rowStats, gradOutput, gradStudentLogits },
                new[] { U32Bits(rows), U32Bits(cols), U32Bits(k), temperature, invTemp, effAlpha, softWeight, addBits },
                workgroups);
            return true;
        }

        IGpuBuffer denseBuf = hasLabels && trueTargets is not null ? trueTargets : studentLogits;
        _dawn.Dispatch(_host, "KdSparseBwdDense", WebGpuBackend.WgslKdSparseBwdDense, "main",
            new[] { studentLogits, teacherTopProbs, teacherTopIndices, denseBuf, rowStats, gradOutput, gradStudentLogits },
            new[] { U32Bits(rows), U32Bits(cols), U32Bits(k), temperature, invTemp, effAlpha, softWeight, U32Bits(hasLabels ? 1 : 0), addBits, 0f, 0f, 0f },
            workgroups);
        return true;
    }

    // WebGpuBackend's ISparseDistillationTeacherGradientBackend body.
    bool ISparseDistillationTeacherGradientBackend.TrySparseTopKDistillationTeacherGradient(IGpuBuffer studentLogits,
        IGpuBuffer teacherTopProbs, IGpuBuffer teacherTopIndices, IGpuBuffer rowStats, IGpuBuffer gradOutput,
        IGpuBuffer gradTeacherTopProbs, int rows, int cols, int k, float temperature, float softWeight, bool add)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || InvalidTemperature(temperature) || float.IsNaN(softWeight) || float.IsInfinity(softWeight))
            return false;

        long topTotal = (long)rows * k;
        int workgroups = (int)Math.Min(4096L, Math.Max(1L, (topTotal + 255L) / 256L));
        _dawn.Dispatch(_host, "KdSparseBwdTeacher", WebGpuBackend.WgslKdSparseBwdTeacher, "main",
            new[] { studentLogits, teacherTopProbs, teacherTopIndices, rowStats, gradOutput, gradTeacherTopProbs },
            new[] { U32Bits(rows), U32Bits(cols), U32Bits(k), 1f / temperature, softWeight * temperature * temperature, U32Bits(add ? 1 : 0), 0f, 0f },
            workgroups);
        return true;
    }
}
#endif
