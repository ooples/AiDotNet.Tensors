using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Gpu.Graph.Optimization;

/// <summary>
/// Optimization pass that fuses compatible kernel operations.
/// Examples: GEMM+Bias+ReLU, Conv+BatchNorm+Activation
/// </summary>
public sealed class KernelFusionPass : IGraphOptimizationPass
{
    /// <inheritdoc/>
    public string Name => "KernelFusion";

    /// <inheritdoc/>
    public int Priority => 100; // Run early to enable other optimizations

    /// <inheritdoc/>
    public bool IsEnabled { get; set; } = true;

    /// <inheritdoc/>
    public List<ExecutionNode> Apply(List<ExecutionNode> nodes, OptimizationContext context)
    {
        if (!IsEnabled || !context.Options.EnableAutoFusion)
        {
            return nodes;
        }

        var result = new List<ExecutionNode>(nodes.Count);
        var processedNodeIds = new HashSet<int>();
        int fusionCount = 0;

        var inputNodeIds = new HashSet<int>();
        for (int i = 0; i < nodes.Count; i++)
        {
            inputNodeIds.Add(nodes[i].NodeId);
        }

        for (int i = 0; i < nodes.Count; i++)
        {
            var node = nodes[i];

            if (processedNodeIds.Contains(node.NodeId))
            {
                continue;
            }

            // Try to find fusion opportunities starting from this node
            var fusionResult = TryFuseFromNode(node, nodes, inputNodeIds, processedNodeIds, context);

            if (fusionResult != null)
            {
                result.Add(fusionResult.FusedNode);
                foreach (var fused in fusionResult.FusedNodes)
                {
                    processedNodeIds.Add(fused.NodeId);
                }
                fusionCount++;
            }
            else
            {
                result.Add(node);
                processedNodeIds.Add(node.NodeId);
            }
        }

        // Update statistics
        context.Statistics.NodesFused += fusionCount;
        if (context.Statistics.PassStats.TryGetValue(Name, out var stats))
        {
            stats.TransformationsApplied = fusionCount;
            stats.NodeCountDelta = result.Count - nodes.Count;
        }

        return result;
    }

    private FusionResult? TryFuseFromNode(
        ExecutionNode node,
        List<ExecutionNode> allNodes,
        HashSet<int> inputNodeIds,
        HashSet<int> processed,
        OptimizationContext context)
    {
        if (node is not KernelNode kernelNode || !kernelNode.CanFuse)
        {
            return null;
        }

        // Try different fusion patterns
        return kernelNode.KernelType switch
        {
            KernelType.Gemm => TryFuseGemm(kernelNode, allNodes, inputNodeIds, processed, context),
            KernelType.Conv2D => TryFuseConv(kernelNode, allNodes, inputNodeIds, processed, context),
            KernelType.LayerNorm => TryFuseLayerNorm(kernelNode, allNodes, inputNodeIds, processed, context),
            _ => null
        };
    }

    private FusionResult? TryFuseGemm(
        KernelNode gemmNode,
        List<ExecutionNode> allNodes,
        HashSet<int> inputNodeIds,
        HashSet<int> processed,
        OptimizationContext context)
    {
        if (gemmNode.OutputTensors.Count == 0)
        {
            return null;
        }

        KernelNode? biasNode = null;
        var gemmDeps = gemmNode.Dependents;
        for (int i = 0; i < gemmDeps.Count; i++)
        {
            if (gemmDeps[i] is KernelNode kn &&
                inputNodeIds.Contains(kn.NodeId) &&
                !processed.Contains(kn.NodeId) &&
                kn.KernelType == KernelType.ElementWise &&
                kn.Parameters.TryGetValue("Operation", out var op) &&
                (ElementWiseOp)op == ElementWiseOp.Add)
            {
                biasNode = kn;
                break;
            }
        }

        if (biasNode == null)
        {
            return null;
        }

        KernelNode? activationNode = null;
        if (biasNode.OutputTensors.Count > 0)
        {
            var biasDeps = biasNode.Dependents;
            for (int i = 0; i < biasDeps.Count; i++)
            {
                if (biasDeps[i] is KernelNode kn &&
                    inputNodeIds.Contains(kn.NodeId) &&
                    !processed.Contains(kn.NodeId) &&
                    kn.KernelType == KernelType.Activation)
                {
                    activationNode = kn;
                    break;
                }
            }
        }

        var fusedNodes = new List<ExecutionNode>(activationNode != null ? 3 : 2) { gemmNode, biasNode };
        if (activationNode != null)
        {
            fusedNodes.Add(activationNode);
        }

        Tensor<float>? biasInput = null;
        var biasInputs = biasNode.InputTensors;
        var gemmOutputs = gemmNode.OutputTensors;
        for (int i = 0; i < biasInputs.Count; i++)
        {
            if (!ContainsTensor(gemmOutputs, biasInputs[i]))
            {
                biasInput = biasInputs[i];
                break;
            }
        }
        if (biasInput == null)
        {
            return null;
        }

        var finalOutput = activationNode?.OutputTensors[0] ?? biasNode.OutputTensors[0];
        var activation = activationNode != null &&
                         activationNode.Parameters.TryGetValue("Activation", out var act)
            ? (FusedActivationType)act
            : FusedActivationType.None;

        int m = gemmNode.Parameters.TryGetValue("M", out var mVal) ? (int)mVal : 0;
        int n = gemmNode.Parameters.TryGetValue("N", out var nVal) ? (int)nVal : 0;
        int k = gemmNode.Parameters.TryGetValue("K", out var kVal) ? (int)kVal : 0;

        var gemmInputs = gemmNode.InputTensors;
        if (gemmInputs.Count < 2)
        {
            return null;
        }

        Action<IDirectGpuBackend, IGpuStream?> fusedAction = (backend, stream) =>
        {
            if (backend is IAsyncGpuBackend asyncBackend && stream != null)
            {
                // Async path: use fused kernel for best performance
                asyncBackend.FusedGemmBiasActivationAsync(
                    gemmInputs[0].Buffer, gemmInputs[1].Buffer, biasInput.Buffer, finalOutput.Buffer,
                    m, n, k, activation, stream);
            }
            else
            {
                // Fallback path: execute the original nodes sequentially
                // This ensures correctness when async execution is not available
                gemmNode.Execute(backend);
                biasNode.Execute(backend);
                activationNode?.Execute(backend);
            }
        };

        var fusedNode = activationNode != null
            ? FusedKernelNode.CreateGemmBiasActivation(
                gemmInputs[0], gemmInputs[1], biasInput, finalOutput,
                m, n, k, activation, fusedAction, fusedNodes)
            : FusedKernelNode.CreateGemmBias(
                gemmInputs[0], gemmInputs[1], biasInput, finalOutput,
                m, n, k, fusedAction, fusedNodes);

        TransferDependencies(fusedNode, fusedNodes);
        return new FusionResult(fusedNode, fusedNodes);
    }

    private FusionResult? TryFuseConv(
        KernelNode convNode,
        List<ExecutionNode> allNodes,
        HashSet<int> inputNodeIds,
        HashSet<int> processed,
        OptimizationContext context)
    {
        if (convNode.OutputTensors.Count == 0)
        {
            return null;
        }

        KernelNode? batchNormNode = null;
        var convDeps = convNode.Dependents;
        for (int i = 0; i < convDeps.Count; i++)
        {
            if (convDeps[i] is KernelNode kn &&
                inputNodeIds.Contains(kn.NodeId) &&
                !processed.Contains(kn.NodeId) &&
                kn.KernelType == KernelType.BatchNorm)
            {
                batchNormNode = kn;
                break;
            }
        }

        if (batchNormNode == null)
        {
            return null;
        }

        KernelNode? activationNode = null;
        if (batchNormNode.OutputTensors.Count > 0)
        {
            var bnDeps = batchNormNode.Dependents;
            for (int i = 0; i < bnDeps.Count; i++)
            {
                if (bnDeps[i] is KernelNode kn &&
                    inputNodeIds.Contains(kn.NodeId) &&
                    !processed.Contains(kn.NodeId) &&
                    kn.KernelType == KernelType.Activation)
                {
                    activationNode = kn;
                    break;
                }
            }
        }

        var fusedNodes = new List<ExecutionNode>(activationNode != null ? 3 : 2) { convNode, batchNormNode };
        if (activationNode != null)
        {
            fusedNodes.Add(activationNode);
        }

        var finalOutput = activationNode?.OutputTensors[0] ?? batchNormNode.OutputTensors[0];
        var activation = activationNode != null &&
                         activationNode.Parameters.TryGetValue("Activation", out var act)
            ? (FusedActivationType)act
            : FusedActivationType.None;

        var convInputs = convNode.InputTensors;
        var bnInputs = batchNormNode.InputTensors;
        var convOutputs = convNode.OutputTensors;
        int extraCount = 0;
        for (int i = 0; i < bnInputs.Count; i++)
            if (!ContainsTensor(convOutputs, bnInputs[i])) extraCount++;
        var allInputs = new Tensor<float>[convInputs.Count + extraCount];
        for (int i = 0; i < convInputs.Count; i++) allInputs[i] = convInputs[i];
        int dstIdx = convInputs.Count;
        for (int i = 0; i < bnInputs.Count; i++)
            if (!ContainsTensor(convOutputs, bnInputs[i])) allInputs[dstIdx++] = bnInputs[i];

        Action<IDirectGpuBackend, IGpuStream?> fusedAction = (backend, stream) =>
        {
            // Execute Conv+BatchNorm+Activation sequentially within a single fused node.
            // While no single fused kernel exists for this pattern, fusion still provides
            // optimization by reducing intermediate buffer allocations and kernel launch
            // overhead. The operations share memory through the execution graph's buffer
            // reuse optimization pass.
            convNode.Execute(backend);
            batchNormNode.Execute(backend);
            activationNode?.Execute(backend);
        };

        var fusedType = activationNode != null
            ? FusedOperationType.ConvBatchNormActivation
            : FusedOperationType.ConvBatchNorm;

        var fusedNode = new FusedKernelNode(
            fusedType,
            allInputs,
            new[] { finalOutput },
            fusedAction,
            fusedNodes,
            activation);

        TransferDependencies(fusedNode, fusedNodes);
        return new FusionResult(fusedNode, fusedNodes);
    }

    private FusionResult? TryFuseLayerNorm(
        KernelNode layerNormNode,
        List<ExecutionNode> allNodes,
        HashSet<int> inputNodeIds,
        HashSet<int> processed,
        OptimizationContext context)
    {
        if (layerNormNode.OutputTensors.Count == 0)
        {
            return null;
        }

        KernelNode? activationNode = null;
        var lnDeps = layerNormNode.Dependents;
        for (int i = 0; i < lnDeps.Count; i++)
        {
            if (lnDeps[i] is KernelNode kn &&
                inputNodeIds.Contains(kn.NodeId) &&
                !processed.Contains(kn.NodeId) &&
                kn.KernelType == KernelType.Activation)
            {
                activationNode = kn;
                break;
            }
        }

        if (activationNode == null)
        {
            return null;
        }

        var fusedNodes = new List<ExecutionNode>(2) { layerNormNode, activationNode };
        var finalOutput = activationNode.OutputTensors[0];
        var activation = activationNode.Parameters.TryGetValue("Activation", out var act)
            ? (FusedActivationType)act
            : FusedActivationType.None;

        Action<IDirectGpuBackend, IGpuStream?> fusedAction = (backend, stream) =>
        {
            layerNormNode.Execute(backend);
            activationNode.Execute(backend);
        };

        var lnInputs = layerNormNode.InputTensors;
        var lnInputArray = new Tensor<float>[lnInputs.Count];
        for (int i = 0; i < lnInputs.Count; i++) lnInputArray[i] = lnInputs[i];

        var fusedNode = new FusedKernelNode(
            FusedOperationType.LayerNormActivation,
            lnInputArray,
            new[] { finalOutput },
            fusedAction,
            fusedNodes,
            activation);

        TransferDependencies(fusedNode, fusedNodes);
        return new FusionResult(fusedNode, fusedNodes);
    }

    private static bool ContainsTensor(IReadOnlyList<Tensor<float>> list, Tensor<float> target)
    {
        for (int i = 0; i < list.Count; i++)
        {
            if (ReferenceEquals(list[i], target) || list[i].Equals(target)) return true;
        }
        return false;
    }

    private static void TransferDependencies(FusedKernelNode fusedNode, List<ExecutionNode> fusedNodes)
    {
        for (int i = 0; i < fusedNodes.Count; i++)
        {
            var deps = fusedNodes[i].Dependencies;
            for (int d = 0; d < deps.Count; d++)
            {
                var dep = deps[d];
                bool isFused = false;
                for (int k = 0; k < fusedNodes.Count; k++)
                {
                    if (fusedNodes[k].NodeId == dep.NodeId) { isFused = true; break; }
                }
                if (!isFused)
                {
                    fusedNode.AddDependency(dep);
                }
            }
        }
    }

    private sealed class FusionResult
    {
        public FusedKernelNode FusedNode { get; }
        public List<ExecutionNode> FusedNodes { get; }

        public FusionResult(FusedKernelNode fusedNode, List<ExecutionNode> fusedNodes)
        {
            FusedNode = fusedNode;
            FusedNodes = fusedNodes;
        }
    }
}
