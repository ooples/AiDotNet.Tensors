// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>
/// Fuses the token gather and the activation around a float-offsets grouped matmul (the expert GEMM of a mixture of
/// experts): <c>TensorEmbeddingLookupFromFloatIndices(x, idx) -&gt; GroupedMatMulFloatOffsets(·, w, offsets) [-&gt; ReLU]</c>,
/// or <c>GroupedMatMulFloatOffsets -&gt; ReLU</c> alone, becomes one node. On CUDA it is one kernel launch that reads
/// the gathered rows in the GEMM's prologue and applies the ReLU in its epilogue, so neither the gathered [M, K]
/// activations nor the pre-activation [M, N] are written; its backward computes the weight gradient from the gathered
/// rows in place as well.
/// </summary>
/// <remarks>
/// The gather and the grouped matmul must each have one consumer (the next op of the chain); the indices and the
/// offsets stay node inputs, so a compiled plan still reads each step's routing.
/// </remarks>
internal sealed class GatherGroupedMatMulFusionPattern : IFusionPattern
{
    internal const string GatherOp = "TensorEmbeddingLookupFromFloatIndices";
    internal const string GroupedOp = "GroupedMatMulFloatOffsets";

    public string Name => "GatherGroupedMatMulReLU";

    public bool IsDifferentiable => true;

    public bool TryFuse(
        IReadOnlyList<ILazyNode> nodes,
        int index,
        IReadOnlyDictionary<ILazyNode, int> consumerCounts,
        HashSet<ILazyNode> alreadyRemoved,
        out ILazyNode? fused)
    {
        fused = null;
        if (nodes[index] is not LazyNode<float> start || start.OpType != LazyNodeType.Custom)
            return false;

        LazyNode<float>? gather = null, grouped;
        if (start.OpName == GatherOp)
        {
            if (!PatternHelpers.FanOutAtMostOne(start, consumerCounts) || start.Input1 is null
                || start.Input0.Rank != 2 || start.Input1.Rank != 1)
                return false;
            gather = start;
            grouped = PatternHelpers.FindNextFloat(nodes, index + 1, index + 4, alreadyRemoved,
                n => n.OpType == LazyNodeType.Custom && n.OpName == GroupedOp
                     && ReferenceEquals(n.GetInputsArray()[0], start.Output));
            if (grouped is null) return false;
        }
        else if (start.OpName == GroupedOp)
            grouped = start;
        else
            return false;

        LazyNode<float>? relu = null;
        if (PatternHelpers.FanOutAtMostOne(grouped, consumerCounts))
        {
            int at = IndexOf(nodes, grouped, index);
            relu = PatternHelpers.FindNextFloat(nodes, at + 1, at + 4, alreadyRemoved,
                n => n.OpType == LazyNodeType.ReLU && ReferenceEquals(n.Input0, grouped.Output));
        }
        if (gather is null && relu is null) return false;

        var gin = grouped.GetInputsArray();
        Tensor<float> table = gather is null ? gin[0] : gather.Input0;
        Tensor<float>? idx = gather?.Input1;
        Tensor<float> w = gin[1], offsets = gin[2];
        var output = relu?.Output ?? grouped.Output;
        var node = Build(table, idx, w, offsets, output, relu is not null, grouped.RecordingEngine);
        if (gather is not null) gather.Output.LazySource = null;
        if (relu is not null) grouped.Output.LazySource = null;
        fused = node;
        PatternHelpers.SetLazySource(node);
        if (gather is not null) alreadyRemoved.Add(gather);
        alreadyRemoved.Add(grouped);
        if (relu is not null) alreadyRemoved.Add(relu);
        return true;
    }

    private static int IndexOf(IReadOnlyList<ILazyNode> nodes, ILazyNode node, int from)
    {
        for (int i = from; i < nodes.Count; i++)
            if (ReferenceEquals(nodes[i], node)) return i;
        return from;
    }

    private static LazyNode<float> Build(Tensor<float> table, Tensor<float>? idx, Tensor<float> w, Tensor<float> offsets,
        Tensor<float> output, bool relu, IEngine recordingEngine)
    {
        var inputs = idx is null ? new[] { table, w, offsets } : new[] { table, idx, w, offsets };
        string name = (idx is null ? "" : "Gather") + "GroupedMatMulFloatOffsets" + (relu ? "ReLU" : "");
        return new LazyNode<float>(LazyNodeType.Custom, name, inputs, output,
            (eng, result) =>
            {
                var grouped = eng.As<CpuEngine>() ?? new CpuEngine();
                DirectGpuTensorEngine.CopyResultInto(eng,
                    grouped.GroupedRowsMatMulGatherActFloatOffsets(table, idx, w, offsets, relu), result);
            },
            (gradOutput, ins, y, _, engine, grads) => Backward(gradOutput, ins, y, idx is not null, relu, engine, grads),
            null)
        {
            RecordingEngine = recordingEngine
        };
    }

    // y = act(A · w[g]) with A = table[idx] (or table): dPre = dy ⊙ act'(y); dw = A_g^T · dPre_g (A gathered in place);
    // dA = dPre · w[g]^T, scattered back into the table rows through the gather's own backward. No gradient to idx or
    // the offsets.
    internal static void Backward(Tensor<float> gradOutput, Tensor<float>[] inputs, Tensor<float> y, bool hasGather, bool relu,
        IEngine engine, Dictionary<Tensor<float>, Tensor<float>> grads)
    {
        var table = inputs[0];
        var idx = hasGather ? inputs[1] : null;
        var w = inputs[hasGather ? 2 : 1];
        var offsets = inputs[hasGather ? 3 : 2];
        bool needTable = DifferentiableOps.IsGradientRequired(table), needW = DifferentiableOps.IsGradientRequired(w);
        if (!needTable && !needW) return;
        var grouped = engine.As<CpuEngine>() ?? new CpuEngine();
        var dPre = relu ? engine.ReluBackward(gradOutput, y) : gradOutput;
        if (needW)
            DifferentiableOps.AccumulateGrad(grads, w, idx is null
                ? grouped.GroupedRowsWeightGradFloatOffsets(table, dPre, offsets)
                : grouped.GroupedRowsWeightGradGatherFloatOffsets(table, idx, dPre, offsets), engine);
        if (!needTable) return;
        var dA = grouped.GroupedRowsMatMulFloatOffsets(dPre, w, offsets, true);
        if (idx is null)
            DifferentiableOps.AccumulateGrad(grads, table, dA, engine);
        else
            BackwardFunctions<float>.TensorEmbeddingLookupFromFloatIndicesBackward(dA, new[] { table, idx }, dA,
                new object[] { idx, table._shape[0], table._shape[1] }, engine, grads);
    }
}
