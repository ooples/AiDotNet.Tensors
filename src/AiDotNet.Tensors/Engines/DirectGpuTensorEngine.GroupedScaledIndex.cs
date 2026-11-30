using AiDotNet.Tensors.LinearAlgebra;
using HipMatrixCoreOptions = AiDotNet.Tensors.Engines.DirectGpu.HipMatrixCoreOptions;
using IDirectGpuBackend = AiDotNet.Tensors.Engines.DirectGpu.IDirectGpuBackend;
using IMatrixCoreGemmBackend = AiDotNet.Tensors.Engines.DirectGpu.HIP.IMatrixCoreGemmBackend;
using MatrixCoreScaledGemm = AiDotNet.Tensors.Engines.DirectGpu.MatrixCoreScaledGemm;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// GPU dispatch of advanced indexing and the grouped / scaled GEMMs.
/// </summary>
/// <remarks>
/// <para>Each is a composition whose compute steps are engine calls on <c>this</c>, so on a GPU engine they run as
/// device kernels: advanced indexing computes the flat source positions on the host (from the small index tensors)
/// and gathers with <see cref="IEngine.TensorTake{T}"/>; the grouped GEMM is <see cref="IEngine.TensorNarrow{T}"/> /
/// <see cref="IEngine.TensorMatMul{T}"/> / <see cref="IEngine.TensorConcatenate{T}"/>; the scaled GEMMs apply their
/// scales with <see cref="IEngine.TensorMultiply{T}"/> and multiply with <see cref="IEngine.TensorMatMul{T}"/>. The
/// residency probe checks that each launches device kernels; a dedicated fused kernel would replace the composition
/// here without changing callers.</para>
/// </remarks>
public partial class DirectGpuTensorEngine
{
    /// <inheritdoc/>
    public override Tensor<T> TensorIndex<T>(Tensor<T> tensor, Tensor<int>?[] indices) => base.TensorIndex(tensor, indices);

    /// <inheritdoc/>
    public override Tensor<T> TensorIndex<T>(Tensor<T> tensor, Tensor<bool> mask) => base.TensorIndex(tensor, mask);

    /// <inheritdoc/>
    public override Tensor<T> TensorGroupedMatMul<T>(Tensor<T> a, Tensor<T> b, Tensor<int>? offsets = null, Tensor<T>? bias = null)
        => base.TensorGroupedMatMul(a, b, offsets, bias);

    /// <inheritdoc/>
    /// <remarks>On a backend with matrix-core GEMMs (<see cref="DirectGpu.HIP.IMatrixCoreGemmBackend"/>), float operands
    /// that a narrow GEMM holds exactly run there (<see cref="DirectGpu.MatrixCoreScaledGemm"/>); otherwise the
    /// composition.</remarks>
    public override Tensor<T> TensorScaledMatMul<T>(Tensor<T> a, Tensor<T> b, Tensor<T> scaleA, ScalingRecipe recipeA,
        Tensor<T> scaleB, ScalingRecipe recipeB, ScaleSwizzle swizzleA = ScaleSwizzle.None, ScaleSwizzle swizzleB = ScaleSwizzle.None,
        Tensor<T>? bias = null)
    {
        if (TryMatrixCoreScaledMatMul(a, b, scaleA, recipeA, scaleB, recipeB, swizzleA, swizzleB) is { } product)
            return bias is null ? product : TensorBroadcastAdd(product, bias);
        return base.TensorScaledMatMul(a, b, scaleA, recipeA, scaleB, recipeB, swizzleA, swizzleB, bias);
    }

    /// <inheritdoc/>
    /// <remarks>The [G, M, K] x [G, K, N] form runs each group through the matrix-core route of
    /// <see cref="TensorScaledMatMul{T}"/> when every group takes it; every other form, the composition.</remarks>
    public override Tensor<T> TensorScaledGroupedMatMul<T>(Tensor<T> a, Tensor<T> b, Tensor<T> scaleA, ScalingRecipe recipeA,
        Tensor<T> scaleB, ScalingRecipe recipeB, ScaleSwizzle swizzleA = ScaleSwizzle.None, ScaleSwizzle swizzleB = ScaleSwizzle.None,
        Tensor<T>? bias = null, Tensor<int>? offsets = null)
    {
        if (offsets is null && a is not null && b is not null && scaleA is not null && scaleB is not null
            && a.Rank == 3 && b.Rank == 3 && a._shape[0] == b._shape[0] && a._shape[2] == b._shape[1]
            && TryMatrixCoreScaledGroupedMatMul(a, b, scaleA, recipeA, scaleB, recipeB, swizzleA, swizzleB) is { } product)
        {
            if (bias is null) return product;
            CpuEngine.ValidateGroupBias(bias, a._shape[0], b._shape[2]);
            var groupBias = bias.Rank == 2 ? Reshape(bias, new[] { bias._shape[0], 1, bias._shape[1] }) : bias;
            return TensorBroadcastAdd(product, groupBias);
        }

        return base.TensorScaledGroupedMatMul(a!, b!, scaleA!, recipeA, scaleB!, recipeB, swizzleA, swizzleB, bias, offsets);
    }

    // The backend's matrix-core GEMMs, when this engine runs eagerly (no graph capture or resident step, which must not
    // read operands on the host) on a backend that has them and they are switched on.
    private bool TryGetMatrixCoreBackend<T>(out IDirectGpuBackend backend, out IMatrixCoreGemmBackend matrixCore)
    {
        matrixCore = null!;
        backend = null!;
        if (typeof(T) != typeof(float) || !HipMatrixCoreOptions.EnableTunedKernels) return false;
        if (Compilation.GraphMode.IsActive || ResidentStepActive) return false;
        if (!TryGetBackend(out backend) || backend is not IMatrixCoreGemmBackend core) return false;
        matrixCore = core;
        return true;
    }

    private Tensor<T>? TryMatrixCoreScaledMatMul<T>(Tensor<T> a, Tensor<T> b, Tensor<T> scaleA, ScalingRecipe recipeA,
        Tensor<T> scaleB, ScalingRecipe recipeB, ScaleSwizzle swizzleA, ScaleSwizzle swizzleB)
    {
        if (a is null || b is null || scaleA is null || scaleB is null || a.Rank != 2 || b.Rank != 2 || a._shape[1] != b._shape[0])
            return null;
        if (!TryGetMatrixCoreBackend<T>(out var backend, out var matrixCore)) return null;
        int m = a._shape[0], k = a._shape[1], n = b._shape[1];
        var c = RunMatrixCore(backend, matrixCore, (float[])(object)a.ToArray(), (float[])(object)b.ToArray(), m, k, n,
            (float[])(object)scaleA.ToArray(), recipeA, swizzleA, (float[])(object)scaleB.ToArray(), recipeB, swizzleB);
        return c is null ? null : new Tensor<T>((T[])(object)c, new[] { m, n });
    }

    private Tensor<T>? TryMatrixCoreScaledGroupedMatMul<T>(Tensor<T> a, Tensor<T> b, Tensor<T> scaleA, ScalingRecipe recipeA,
        Tensor<T> scaleB, ScalingRecipe recipeB, ScaleSwizzle swizzleA, ScaleSwizzle swizzleB)
    {
        if (!TryGetMatrixCoreBackend<T>(out var backend, out var matrixCore)) return null;
        int groups = a._shape[0], m = a._shape[1], k = a._shape[2], n = b._shape[2];
        var av = (float[])(object)a.ToArray();
        var bv = (float[])(object)b.ToArray();
        var sav = (float[])(object)scaleA.ToArray();
        var sbv = (float[])(object)scaleB.ToArray();
        // Tensor-wise: one scale shared by every group. Otherwise the scales carry a leading group axis.
        if ((recipeA != ScalingRecipe.TensorWise && sav.Length % groups != 0)
            || (recipeB != ScalingRecipe.TensorWise && sbv.Length % groups != 0)) return null;
        int perA = recipeA == ScalingRecipe.TensorWise ? 0 : sav.Length / groups;
        int perB = recipeB == ScalingRecipe.TensorWise ? 0 : sbv.Length / groups;
        var output = new float[groups * m * n];
        for (int g = 0; g < groups; g++)
        {
            var c = RunMatrixCore(backend, matrixCore, MatrixCoreSlice(av, g * m * k, m * k), MatrixCoreSlice(bv, g * k * n, k * n), m, k, n,
                perA == 0 ? sav : MatrixCoreSlice(sav, g * perA, perA), recipeA, swizzleA,
                perB == 0 ? sbv : MatrixCoreSlice(sbv, g * perB, perB), recipeB, swizzleB);
            if (c is null) return null;
            System.Array.Copy(c, 0, output, g * m * n, m * n);
        }

        return new Tensor<T>((T[])(object)output, new[] { groups, m, n });
    }

    private static float[] MatrixCoreSlice(float[] values, int start, int length)
    {
        var slice = new float[length];
        System.Array.Copy(values, start, slice, 0, length);
        return slice;
    }

    private static float[]? RunMatrixCore(IDirectGpuBackend backend, IMatrixCoreGemmBackend matrixCore,
        float[] a, float[] b, int m, int k, int n, float[] scaleA, ScalingRecipe recipeA, ScaleSwizzle swizzleA,
        float[] scaleB, ScalingRecipe recipeB, ScaleSwizzle swizzleB)
    {
        var route = MatrixCoreScaledGemm.Select(matrixCore, a, b, m, k, n, scaleA, recipeA, swizzleA, scaleB, recipeB, swizzleB);
        return MatrixCoreScaledGemm.Run(matrixCore, backend, route, m, k, n);
    }
}
