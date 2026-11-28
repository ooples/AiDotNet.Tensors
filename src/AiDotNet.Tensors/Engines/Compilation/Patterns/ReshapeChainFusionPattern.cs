// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>
/// Collapses chains of single-consumer <see cref="LazyNodeType.Reshape"/> nodes
/// (<c>Reshape(Reshape(x, s1), s2) -&gt; Reshape(x, s2)</c>) so inter-layer shape
/// adapters (e.g. <c>[B*S, D] -&gt; [B, S, D] -&gt; [B*S, D]</c>) do not execute redundant
/// device-to-device memory copies.
/// </summary>
internal sealed class ReshapeChainFusionPattern : IFusionPattern
{
    public string Name => "ReshapeChain";

    public bool IsDifferentiable => true;

    public bool TryFuse(
        IReadOnlyList<ILazyNode> nodes,
        int index,
        IReadOnlyDictionary<ILazyNode, int> consumerCounts,
        HashSet<ILazyNode> alreadyRemoved,
        out ILazyNode? fused)
    {
        fused = null;
        if (nodes[index] is not LazyNode<float> first
            || first.OpType != LazyNodeType.Reshape
            || !PatternHelpers.FanOutAtMostOne(first, consumerCounts))
        {
            return false;
        }

        var chain = new List<LazyNode<float>> { first };
        LazyNode<float> current = first;
        int searchFrom = index + 1;

        while (PatternHelpers.FanOutAtMostOne(current, consumerCounts) && searchFrom < nodes.Count)
        {
            LazyNode<float>? next = null;
            int nextIdx = -1;
            int limit = System.Math.Min(nodes.Count - 1, searchFrom + 8);
            for (int j = searchFrom; j <= limit; j++)
            {
                if (alreadyRemoved.Contains(nodes[j]))
                    continue;
                if (nodes[j] is LazyNode<float> candidate
                    && candidate.OpType == LazyNodeType.Reshape
                    && ReferenceEquals(candidate.Input0, current.Output))
                {
                    next = candidate;
                    nextIdx = j;
                    break;
                }
            }

            if (next is null)
                break;

            chain.Add(next);
            current = next;
            searchFrom = nextIdx + 1;
        }

        if (chain.Count < 2)
            return false;

        Tensor<float> rootInput = first.Input0;
        LazyNode<float> terminal = chain[chain.Count - 1];
        int[] origShape = rootInput.Shape.ToArray();

        for (int i = 0; i < chain.Count - 1; i++)
        {
            chain[i].Output.LazySource = null;
            alreadyRemoved.Add(chain[i]);
        }
        alreadyRemoved.Add(terminal);

        var collapsed = new LazyNode<float>(
            LazyNodeType.Reshape,
            "Reshape",
            new[] { rootInput },
            terminal.Output,
            (eng, output) => DirectGpuTensorEngine.CopyResultInto(eng, rootInput, output),
            BackwardFunctions<float>.ReshapeBackward,
            new object[] { origShape })
        {
            RecordingEngine = terminal.RecordingEngine
        };

        PatternHelpers.SetLazySource(collapsed);
        fused = collapsed;
        return true;
    }

    internal static List<ILazyNode> ElideRoundTripReshapes(
        List<ILazyNode> nodes,
        HashSet<ILazyNode>? blocked)
    {
        if (nodes.Count < 2)
            return nodes;

        var consumerCounts = new Dictionary<ILazyNode, int>(nodes.Count);
        for (int i = 0; i < nodes.Count; i++)
        {
            foreach (var inputNode in nodes[i].GetInputNodes())
            {
                consumerCounts[inputNode] = consumerCounts.TryGetValue(inputNode, out int c) ? c + 1 : 1;
            }
        }

        var skipIndices = new HashSet<int>();
        var output = new List<ILazyNode>(nodes.Count);

        for (int i = 0; i < nodes.Count; i++)
        {
            if (skipIndices.Contains(i))
                continue;

            if (nodes[i] is LazyNode<float> producer
                && IsDirectBufferProducer(producer.OpType)
                && !producer.WritesInPlace
                && (blocked is null || !blocked.Contains(producer))
                && consumerCounts.TryGetValue(producer, out int prodConsumers)
                && prodConsumers == 1)
            {
                int reshapeIdx = -1;
                LazyNode<float>? idReshape = null;
                int searchEnd = System.Math.Min(nodes.Count - 1, i + 6);
                for (int j = i + 1; j <= searchEnd; j++)
                {
                    if (skipIndices.Contains(j))
                        continue;
                    if (nodes[j] is LazyNode<float> cand
                        && cand.OpType == LazyNodeType.Reshape
                        && ReferenceEquals(cand.Input0, producer.Output)
                        && (blocked is null || !blocked.Contains(cand))
                        && producer.Output._shape.AsSpan().SequenceEqual(cand.Output._shape))
                    {
                        idReshape = cand;
                        reshapeIdx = j;
                        break;
                    }
                }

                if (idReshape is not null && reshapeIdx > i)
                {
                    producer.Output.LazySource = null;
                    var retargeted = new LazyNode<float>(
                        producer.OpType,
                        producer.OpName,
                        producer.GetInputsArray(),
                        idReshape.Output,
                        producer.Execute,
                        producer.BackwardFn,
                        producer.SavedState)
                    {
                        RecordingEngine = producer.RecordingEngine,
                        ReplaysHostState = producer.ReplaysHostState
                    };
                    if (producer.DifferentiableInputIndices is { } diffIndices)
                        retargeted.SetDifferentiableInputIndices(diffIndices);
                    PatternHelpers.SetLazySource(retargeted);
                    skipIndices.Add(reshapeIdx);
                    output.Add(retargeted);
                    continue;
                }
            }

            output.Add(nodes[i]);
        }

        return output;
    }

    private static bool IsDirectBufferProducer(LazyNodeType opType)
        => opType == LazyNodeType.MatMul
           || opType == LazyNodeType.FusedLinear
           || opType == LazyNodeType.FusedLinearReLU
           || opType == LazyNodeType.FusedLinearGELU
           || opType == LazyNodeType.FusedLinearSigmoid
           || opType == LazyNodeType.GELU
           || opType == LazyNodeType.ReLU
           || opType == LazyNodeType.Sigmoid
           || opType == LazyNodeType.Tanh;
}
