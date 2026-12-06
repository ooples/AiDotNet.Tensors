// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Optional engine support for the jagged-rows grouped matmul with its group offsets in a tensor of the model's element
/// type (float offsets), so the offsets can be a per-step input of a compiled plan.
/// </summary>
public interface IGroupedMatMulFloatOffsetsEngine
{
    /// <summary>
    /// torch <c>grouped_mm(a, b, offs)</c> for a 2-D <paramref name="a"/> and a 3-D <paramref name="b"/>:
    /// rows <c>[offsets[g-1], offsets[g])</c> of <paramref name="a"/> <c>[M, K]</c> are multiplied by <c>b[g]</c>
    /// (<c>[G, K, N]</c>); rows past the last offset are zero.
    /// </summary>
    /// <remarks>
    /// <para><see cref="IEngine.TensorGroupedMatMul{T}"/> takes its offsets as <c>Tensor&lt;int&gt;</c>, which a compiled
    /// plan cannot carry as an input, so a plan bakes the trace step's routing into the graph. Here the offsets are a
    /// <c>Tensor&lt;T&gt;</c> holding integers (exact below 2^24), the convention of
    /// <see cref="IEngine.TensorEmbeddingLookupFromFloatIndices{T}"/>: a compiled plan takes them as an input and every
    /// replay reads that step's offsets. A GPU engine reads them on the device without a host round trip.</para>
    /// <para>Differentiable to <paramref name="a"/> and <paramref name="b"/>; the offsets get no gradient. The CPU
    /// engine validates the offsets (non-decreasing integers within [0, M]); a GPU engine clamps them to that range on the
    /// device instead of reading them back.</para>
    /// </remarks>
    /// <param name="a">Rows sorted by group, <c>[M, K]</c>.</param>
    /// <param name="b">Per-group matrices, <c>[G, K, N]</c>.</param>
    /// <param name="floatOffsets">The cumulative row ends of the groups, <c>[G]</c>, as integer-valued elements.</param>
    /// <returns><c>[M, N]</c>.</returns>
    Tensor<T> TensorGroupedMatMulFromFloatOffsets<T>(Tensor<T> a, Tensor<T> b, Tensor<T> floatOffsets);
}

/// <summary>The float-offsets grouped matmul for engines that implement <see cref="IGroupedMatMulFloatOffsetsEngine"/>.</summary>
public static class GroupedMatMulFloatOffsetsEngineExtensions
{
    /// <inheritdoc cref="IGroupedMatMulFloatOffsetsEngine.TensorGroupedMatMulFromFloatOffsets{T}"/>
    public static Tensor<T> TensorGroupedMatMulFromFloatOffsets<T>(this IEngine engine, Tensor<T> a, Tensor<T> b, Tensor<T> floatOffsets)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        var grouped = engine.As<IGroupedMatMulFloatOffsetsEngine>()
            ?? throw new NotSupportedException("The engine does not implement the float-offsets grouped matmul.");
        return grouped.TensorGroupedMatMulFromFloatOffsets(a, b, floatOffsets);
    }
}
