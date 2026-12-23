// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// The jagged-rows grouped matmul with float offsets (<see cref="IGroupedMatMulFloatOffsetsEngine"/>): the offsets are a
/// node input, so a compiled plan replays each step's routing instead of the trace step's.
/// </summary>
public partial class CpuEngine : IGroupedMatMulFloatOffsetsEngine
{
    /// <inheritdoc/>
    public virtual Tensor<T> TensorGroupedMatMulFromFloatOffsets<T>(Tensor<T> a, Tensor<T> b, Tensor<T> floatOffsets)
    {
        var (_, m, _, n) = FloatOffsetsGroupedShape(a, b, floatOffsets, transposeB: false);
        if (GraphMode.IsActive && GraphMode.Current is { } scope && scope.BindEngine(this))
        {
            var ca = a; var cb = b; var co = floatOffsets;
            return scope.RecordVariadic(LazyNodeType.Custom, "GroupedMatMulFloatOffsets", new[] { a, b, floatOffsets }, new[] { m, n },
                (eng, result) =>
                {
                    var grouped = eng.As<CpuEngine>() ?? new CpuEngine();
                    DirectGpuTensorEngine.CopyResultInto(eng, grouped.GroupedRowsMatMulFloatOffsets(ca, cb, co, false), result);
                },
                GroupedMatMulFloatOffsetsBackward<T>, Array.Empty<object>());
        }
        var output = GroupedRowsMatMulFloatOffsets(a, b, floatOffsets, false);
        DifferentiableOps.RecordIfActive("GroupedMatMulFloatOffsets", output, new[] { a, b, floatOffsets },
            GroupedMatMulFloatOffsetsBackward<T>, Array.Empty<object>());
        return output;
    }

    /// <summary>
    /// <c>da = dy · b_g^T</c> per group and <c>db_g = a_g^T · dy_g</c>; the offsets get no gradient. Neither product is
    /// recorded, so a createGraph backward of this op is first order.
    /// </summary>
    internal static void GroupedMatMulFloatOffsetsBackward<T>(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        Tensor<T> a = inputs[0], b = inputs[1], offsets = inputs[2];
        var grouped = engine.As<CpuEngine>() ?? new CpuEngine();
        if (DifferentiableOps.IsGradientRequired(a))
            DifferentiableOps.AccumulateGrad(grads, a, grouped.GroupedRowsMatMulFloatOffsets(gradOutput, b, offsets, true), engine);
        if (DifferentiableOps.IsGradientRequired(b))
            DifferentiableOps.AccumulateGrad(grads, b, grouped.GroupedRowsWeightGradFloatOffsets(a, gradOutput, offsets), engine);
    }

    /// <summary>
    /// Validates shapes (not offset values, which a device engine never reads back) and returns (G, M, K, N).
    /// <paramref name="transposeB"/> reads b as [G, N, K].
    /// </summary>
    internal static (int G, int M, int K, int N) FloatOffsetsGroupedShape<T>(Tensor<T> a, Tensor<T> b, Tensor<T> offsets, bool transposeB)
    {
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (offsets is null) throw new ArgumentNullException("floatOffsets");
        if (a.Rank != 2 || b.Rank != 3) throw new ArgumentException("The float-offsets grouped matmul takes a [M, K] and b [G, K, N].");
        int g = b._shape[0], m = a._shape[0], k = a._shape[1];
        int bk = transposeB ? b._shape[2] : b._shape[1], n = transposeB ? b._shape[1] : b._shape[2];
        if (bk != k) throw new ArgumentException($"Expected b of shape [{g}, {k}, N]; got [{string.Join(", ", b._shape)}].", nameof(b));
        if (offsets.Rank != 1 || offsets._shape[0] != g)
            throw new ArgumentException($"floatOffsets must be [{g}], one end per group.", "floatOffsets");
        if (g == 0) throw new ArgumentException("floatOffsets must name at least one group.", "floatOffsets");
        return (g, m, k, n);
    }

    /// <summary>The offsets as host ints, validated: integers, non-decreasing, within [0, <paramref name="m"/>].</summary>
    [ScalarKernel("Reads one offset per group (G values), not a tensor-sized loop.")]
    internal static int[] HostFloatOffsets<T>(Tensor<T> offsets, int m)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var data = HostArray(offsets, out int off);
        var ends = new int[offsets.Length];
        int prev = 0;
        for (int i = 0; i < ends.Length; i++)
        {
            double v = ops.ToDouble(data[off + i]);
            if (double.IsNaN(v) || v != Math.Floor(v) || v < prev || v > m)
                throw new ArgumentException($"floatOffsets[{i}] = {v} is not an integer row end in [{prev}, {m}].", "floatOffsets");
            ends[i] = (int)v;
            prev = ends[i];
        }
        return ends;
    }

    /// <summary>The float-offsets forward without recording; rows past the last offset are zero.</summary>
    internal virtual Tensor<T> GroupedRowsMatMulFloatOffsets<T>(Tensor<T> a, Tensor<T> b, Tensor<T> offsets, bool transposeB)
    {
        var (_, m, k, n) = FloatOffsetsGroupedShape(a, b, offsets, transposeB);
        var ends = HostFloatOffsets(offsets, m);
        var output = new Tensor<T>(new[] { m, n });   // zero-initialized: rows past the last offset stay zero
        if (output.Length > 0 && k > 0)
        {
            var x = HostArray(a, out int aOff);
            var w = HostArray(b, out int bOff);
            GroupedRowsHost(x, aOff, w, bOff, output.GetDataArrayForWrite(), ends, k, n, transposeB);
        }
        return output;
    }

    /// <summary>The float-offsets per-group outer product <c>w[g] = a_g^T · c_g</c> ([G, K, N]) without recording.</summary>
    internal virtual Tensor<T> GroupedRowsWeightGradFloatOffsets<T>(Tensor<T> a, Tensor<T> c, Tensor<T> offsets)
    {
        int g = offsets.Length, m = a._shape[0], k = a._shape[1], n = c._shape[1];
        var ends = HostFloatOffsets(offsets, m);
        var output = new Tensor<T>(new[] { g, k, n });   // zero-initialized: an empty group's gradient is zero
        if (output.Length > 0 && m > 0)
        {
            var x = HostArray(a, out int aOff);
            var y = HostArray(c, out int cOff);
            GroupedWeightGradHost(x, aOff, y, cOff, output.GetDataArrayForWrite(), ends, k, n);
        }
        return output;
    }

    /// <summary>
    /// The compiled-plan fusion of gather -> float-offsets grouped matmul -> ReLU (GatherGroupedMatMulFusionPattern),
    /// without recording: <c>act(table[idx] · b[g])</c>, or <c>act(table · b[g])</c> when <paramref name="gatherIndices"/>
    /// is null. The host composes the unfused ops; a device engine runs it as one kernel where it can.
    /// </summary>
    internal virtual Tensor<T> GroupedRowsMatMulGatherActFloatOffsets<T>(Tensor<T> table, Tensor<T>? gatherIndices, Tensor<T> b,
        Tensor<T> offsets, bool relu)
    {
        var a = gatherIndices is null ? table : TensorEmbeddingLookupFromFloatIndices(table, gatherIndices);
        var y = GroupedRowsMatMulFloatOffsets(a, b, offsets, false);
        return relu ? ReLU(y) : y;
    }

    /// <summary>The per-group weight gradient <c>w[g] = table[idx]_g^T · c_g</c>, without recording.</summary>
    internal virtual Tensor<T> GroupedRowsWeightGradGatherFloatOffsets<T>(Tensor<T> table, Tensor<T> gatherIndices, Tensor<T> c,
        Tensor<T> offsets)
        => GroupedRowsWeightGradFloatOffsets(TensorEmbeddingLookupFromFloatIndices(table, gatherIndices), c, offsets);
}
