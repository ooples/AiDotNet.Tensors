// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Compilation.Codegen;
using AiDotNet.Tensors.Engines.Compilation.Codegen.Ir;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>
/// General pointwise chain fusion pass: lowers multi-op chains (<c>length &gt;= 2</c>) of elementwise and scalar
/// float32 operations into a single <see cref="CodegenGraph"/> and compiles them via <see cref="CodegenDispatcher"/>
/// on CPU and <see cref="INativeGpuCodegenExecutor"/> (PTX / NVRTC CUDA C) on GPU, eliminating intermediate
/// global memory allocations and kernel launches.
/// </summary>
internal sealed class ElementwiseChainFusionPattern : IFusionPattern
{
    private const int MaxChainNodes = 16;

    public string Name => "ElementwiseCodegenChain";

    // General multi-op codegen fusion runs on inference plans (training-specific multi-op patterns with exact
    // analytic adjoints are registered ahead of this pattern with IsDifferentiable = true).
    public bool IsDifferentiable => false;

    public bool TryFuse(
        IReadOnlyList<ILazyNode> nodes,
        int index,
        IReadOnlyDictionary<ILazyNode, int> consumerCounts,
        HashSet<ILazyNode> alreadyRemoved,
        out ILazyNode? fused)
    {
        fused = null;
        if (nodes[index] is not LazyNode<float> firstNode || !IsSupportedChainNode(firstNode))
            return false;
        if (!PatternHelpers.FanOutAtMostOne(firstNode, consumerCounts))
            return false;

        var chain = new List<LazyNode<float>>(8) { firstNode };
        var chainOutputs = new HashSet<Tensor<float>>(Autodiff.ReferenceEqualityComparer<Tensor<float>>.Instance)
        {
            firstNode.Output
        };

        int scan = index + 1;
        while (scan < nodes.Count && chain.Count < MaxChainNodes)
        {
            if (alreadyRemoved.Contains(nodes[scan]))
            {
                scan++;
                continue;
            }

            if (nodes[scan] is LazyNode<float> candidate
                && IsSupportedChainNode(candidate)
                && PatternHelpers.SameShape(candidate.Output, firstNode.Output)
                && ConsumesAnyChainOutput(candidate, chainOutputs))
            {
                // Verify any earlier chain node consumed by candidate had no outside consumers.
                var lastAdded = chain[chain.Count - 1];
                if (!PatternHelpers.FanOutAtMostOne(lastAdded, consumerCounts) && chain.Count >= 2)
                {
                    break;
                }

                chain.Add(candidate);
                chainOutputs.Add(candidate.Output);
                scan++;
                if (!PatternHelpers.FanOutAtMostOne(candidate, consumerCounts))
                {
                    // Terminal node of the fused chain may fan out to multiple downstream readers.
                    break;
                }
                continue;
            }

            break;
        }

        if (chain.Count < 2)
            return false;

        // Every interior node in chain[0 .. Count - 2] must have FanOutAtMostOne so no external reader is stranded.
        for (int i = 0; i < chain.Count - 1; i++)
        {
            if (!PatternHelpers.FanOutAtMostOne(chain[i], consumerCounts))
                return false;
        }

        if (!TryBuildCodegenGraph(chain, out var codegenGraph, out var externalInputs))
            return false;

        CodegenKernel? cpuKernel = CodegenDispatcher.TryEmitCpu(codegenGraph, CodegenElementType.Float32);
        var terminal = chain[chain.Count - 1];

        for (int i = 0; i < chain.Count - 1; i++)
        {
            chain[i].Output.LazySource = null;
        }

        var capturedChain = chain.ToArray();
        var capturedInputs = externalInputs.ToArray();

        var fusedNode = new LazyNode<float>(
            LazyNodeType.Custom,
            "FusedElementwiseChain",
            capturedInputs,
            terminal.Output,
            (eng, output) =>
            {
                if (eng.TryGet<DirectGpuTensorEngine>(out var gpu)
                    && gpu.TryExecuteCodegenGraphInto(codegenGraph, capturedInputs, output))
                {
                    return;
                }

                if (!eng.Is<DirectGpuTensorEngine>() && cpuKernel is not null)
                {
                    if (TryExecuteCpuCodegenKernel(cpuKernel, capturedInputs, output))
                    {
                        return;
                    }
                }

                // Exact sequential fallback if inputs are strided views or codegen declined.
                for (int s = 0; s < capturedChain.Length - 1; s++)
                {
                    capturedChain[s].Execute(eng, capturedChain[s].Output);
                }
                capturedChain[capturedChain.Length - 1].Execute(eng, output);
            },
            null,
            // The chain's own operations for ONNX export, followed by compact primitive graph IR for ProgramPackage serialization.
            new object[] { new FusedStepComponents<float>(capturedChain), EncodeGraphInts(codegenGraph) })
        {
            RecordingEngine = terminal.RecordingEngine
        };

        fused = fusedNode;
        PatternHelpers.SetLazySource(fusedNode);
        for (int i = 0; i < chain.Count; i++)
        {
            alreadyRemoved.Add(chain[i]);
        }
        return true;
    }

    private static bool TryExecuteCpuCodegenKernel(
        CodegenKernel kernel,
        Tensor<float>[] inputs,
        Tensor<float> output)
    {
        var outArr = output.GetCpuBackingForContiguousWrite(out int outOffset);
        if (outArr is null || outOffset != 0)
            return false;

        var inArrays = new float[inputs.Length][];
        for (int i = 0; i < inputs.Length; i++)
        {
            var arr = inputs[i].GetCpuBackingForStridedRead(out int inOffset);
            if (arr is null || inOffset != 0 || !inputs[i].IsContiguous)
                return false;
            inArrays[i] = arr;
        }

        kernel.Execute(inArrays, new[] { outArr });
        output.IncrementVersion();
        return true;
    }

    private static bool ConsumesAnyChainOutput(LazyNode<float> node, HashSet<Tensor<float>> outputs)
    {
        if (outputs.Contains(node.Input0)) return true;
        if (node.Input1 is not null && outputs.Contains(node.Input1)) return true;
        if (node.Input2 is not null && outputs.Contains(node.Input2)) return true;
        return false;
    }

    private static bool IsSupportedChainNode(LazyNode<float> node)
    {
        switch (node.OpType)
        {
            case LazyNodeType.Negate:
            case LazyNodeType.ReLU:
            case LazyNodeType.GELU:
            case LazyNodeType.Sigmoid:
            case LazyNodeType.Tanh:
            case LazyNodeType.Swish:
                return true;
            case LazyNodeType.ELU:
                return PatternHelpers.TryGetFloatScalar(node, out _);
            case LazyNodeType.AddScalar:
            case LazyNodeType.MultiplyScalar:
            case LazyNodeType.DivideScalar:
                return PatternHelpers.TryGetFloatScalar(node, out _);
            case LazyNodeType.Add:
            case LazyNodeType.Subtract:
            case LazyNodeType.Multiply:
            case LazyNodeType.Divide:
                return node.Input1 is not null && PatternHelpers.SameShape(node.Input0, node.Input1);
            default:
                return false;
        }
    }

    private static bool TryBuildCodegenGraph(
        List<LazyNode<float>> chain,
        out CodegenGraph graph,
        out List<Tensor<float>> externalInputs)
    {
        graph = new CodegenGraph();
        externalInputs = new List<Tensor<float>>(4);
        var tensorToNodeIdx = new Dictionary<Tensor<float>, int>(Autodiff.ReferenceEqualityComparer<Tensor<float>>.Instance);
        var shape = (int[])chain[0].Output._shape.Clone();

        int ResolveInput(Tensor<float> t, CodegenGraph g, List<Tensor<float>> ext, Dictionary<Tensor<float>, int> map)
        {
            if (map.TryGetValue(t, out int existing))
                return existing;
            int port = ext.Count;
            ext.Add(t);
            int loadIdx = g.AddNode(new CodegenNode(CodegenOpKind.LoadInput, Array.Empty<int>(), CodegenElementType.Float32, (int[])t._shape.Clone(), port));
            map[t] = loadIdx;
            return loadIdx;
        }

        int lastIdx = -1;
        for (int i = 0; i < chain.Count; i++)
        {
            var step = chain[i];
            int in0 = ResolveInput(step.Input0, graph, externalInputs, tensorToNodeIdx);
            int created;
            switch (step.OpType)
            {
                case LazyNodeType.Negate:
                    created = graph.AddNode(new CodegenNode(CodegenOpKind.Negate, new[] { in0 }, CodegenElementType.Float32, shape));
                    break;
                case LazyNodeType.ReLU:
                    created = graph.AddNode(new CodegenNode(CodegenOpKind.ReLU, new[] { in0 }, CodegenElementType.Float32, shape));
                    break;
                case LazyNodeType.GELU:
                    created = graph.AddNode(new CodegenNode(CodegenOpKind.GELU, new[] { in0 }, CodegenElementType.Float32, shape));
                    break;
                case LazyNodeType.Sigmoid:
                    created = graph.AddNode(new CodegenNode(CodegenOpKind.Sigmoid, new[] { in0 }, CodegenElementType.Float32, shape));
                    break;
                case LazyNodeType.Tanh:
                    created = graph.AddNode(new CodegenNode(CodegenOpKind.Tanh, new[] { in0 }, CodegenElementType.Float32, shape));
                    break;
                case LazyNodeType.Swish:
                    created = graph.AddNode(new CodegenNode(CodegenOpKind.Swish, new[] { in0 }, CodegenElementType.Float32, shape));
                    break;
                case LazyNodeType.ELU:
                    if (!PatternHelpers.TryGetFloatScalar(step, out float alpha)) return false;
                    created = graph.AddNode(new CodegenNode(CodegenOpKind.ELU, new[] { in0 }, CodegenElementType.Float32, shape, alpha));
                    break;
                case LazyNodeType.AddScalar:
                case LazyNodeType.MultiplyScalar:
                case LazyNodeType.DivideScalar:
                {
                    if (!PatternHelpers.TryGetFloatScalar(step, out float sVal)) return false;
                    int cIdx = graph.AddNode(new CodegenNode(CodegenOpKind.Constant, Array.Empty<int>(), CodegenElementType.Float32, shape, sVal));
                    CodegenOpKind binKind = step.OpType switch
                    {
                        LazyNodeType.AddScalar => CodegenOpKind.Add,
                        LazyNodeType.MultiplyScalar => CodegenOpKind.Mul,
                        _ => CodegenOpKind.Div
                    };
                    created = graph.AddNode(new CodegenNode(binKind, new[] { in0, cIdx }, CodegenElementType.Float32, shape));
                    break;
                }
                case LazyNodeType.Add:
                case LazyNodeType.Subtract:
                case LazyNodeType.Multiply:
                case LazyNodeType.Divide:
                {
                    if (step.Input1 is null) return false;
                    int in1 = ResolveInput(step.Input1, graph, externalInputs, tensorToNodeIdx);
                    CodegenOpKind opKind = step.OpType switch
                    {
                        LazyNodeType.Add => CodegenOpKind.Add,
                        LazyNodeType.Subtract => CodegenOpKind.Sub,
                        LazyNodeType.Multiply => CodegenOpKind.Mul,
                        _ => CodegenOpKind.Div
                    };
                    created = graph.AddNode(new CodegenNode(opKind, new[] { in0, in1 }, CodegenElementType.Float32, shape));
                    break;
                }
                default:
                    return false;
            }

            tensorToNodeIdx[step.Output] = created;
            lastIdx = created;
        }

        if (lastIdx < 0 || externalInputs.Count == 0)
            return false;

        graph.AddNode(new CodegenNode(CodegenOpKind.StoreOutput, new[] { lastIdx }, CodegenElementType.Float32, shape, 0));
        return true;
    }

    internal static int[] EncodeGraphInts(CodegenGraph graph)
    {
        var list = new List<int>(graph.Count * 5 + 1);
        list.Add(graph.Count);
        for (int i = 0; i < graph.Count; i++)
        {
            var n = graph[i];
            list.Add((int)n.Op);
            list.Add(n.Inputs.Length);
            for (int k = 0; k < n.Inputs.Length; k++)
                list.Add(n.Inputs[k]);
            if (n.Attribute is int intAttr)
            {
                list.Add(1);
                list.Add(intAttr);
            }
            else if (n.Attribute is float floatAttr)
            {
                list.Add(2);
                list.Add(BitConverter.ToInt32(BitConverter.GetBytes(floatAttr), 0));
            }
            else
            {
                list.Add(0);
                list.Add(0);
            }
        }
        return list.ToArray();
    }

    internal static CodegenGraph DecodeSavedState(object[]? state, int[] shape)
    {
        int[]? encoded = state is { Length: >= 1 } && state[0] is int[] arr0
            ? arr0
            : (state is { Length: >= 2 } && state[1] is int[] arr1 ? arr1 : null);
        if (encoded is null || encoded.Length < 1)
            throw new System.IO.InvalidDataException("FusedElementwiseChain saved state is missing or invalid.");

        int cursor = 0;
        int nodeCount = encoded[cursor++];
        if (nodeCount <= 0 || nodeCount > 256)
            throw new System.IO.InvalidDataException($"FusedElementwiseChain node count {nodeCount} is invalid.");

        var graph = new CodegenGraph();
        var clonedShape = (int[])shape.Clone();
        for (int i = 0; i < nodeCount; i++)
        {
            if (cursor + 2 > encoded.Length)
                throw new System.IO.InvalidDataException("FusedElementwiseChain saved state is truncated.");
            var op = (CodegenOpKind)encoded[cursor++];
            int inLen = encoded[cursor++];
            if (inLen < 0 || inLen > 4 || cursor + inLen + 2 > encoded.Length)
                throw new System.IO.InvalidDataException("FusedElementwiseChain node inputs are invalid.");
            var inputs = inLen == 0 ? Array.Empty<int>() : new int[inLen];
            for (int k = 0; k < inLen; k++)
                inputs[k] = encoded[cursor++];
            int attrTag = encoded[cursor++];
            int attrBits = encoded[cursor++];
            object? attr = attrTag switch
            {
                0 => null,
                1 => attrBits,
                2 => BitConverter.ToSingle(BitConverter.GetBytes(attrBits), 0),
                _ => throw new System.IO.InvalidDataException($"FusedElementwiseChain attribute tag {attrTag} is invalid."),
            };
            graph.AddNode(new CodegenNode(op, inputs, CodegenElementType.Float32, clonedShape, attr));
        }
        return graph;
    }

    internal static Action<IEngine, Tensor<T>> RebuildClosure<T>(Tensor<T>[] inputs, Tensor<T> output, object[]? state)
    {
        if (inputs.Length < 1)
            throw new System.IO.InvalidDataException("FusedElementwiseChain requires at least 1 input.");
        var graph = DecodeSavedState(state, output._shape);
        CodegenKernel? cpuKernel = typeof(T) == typeof(float)
            ? CodegenDispatcher.TryEmitCpu(graph, CodegenElementType.Float32)
            : null;
        return (eng, dst) =>
        {
            if (typeof(T) == typeof(float))
            {
                var fInputs = (Tensor<float>[])(object)inputs;
                var fDst = (Tensor<float>)(object)dst;
                if (eng.TryGet<DirectGpuTensorEngine>(out var gpu)
                    && gpu.TryExecuteCodegenGraphInto(graph, fInputs, fDst))
                {
                    return;
                }
                if (!eng.Is<DirectGpuTensorEngine>() && cpuKernel is not null
                    && TryExecuteCpuCodegenKernel(cpuKernel, fInputs, fDst))
                {
                    return;
                }
            }

            var replayed = ReplayGraph(eng, graph, inputs);
            DirectGpuTensorEngine.CopyResultInto(eng, replayed, dst);
        };
    }

    internal static Tensor<T> ReplayFromState<T>(IEngine engine, Tensor<T>[] inputs, object[]? state, int[]? outputShape)
    {
        if (inputs.Length < 1)
            throw new System.IO.InvalidDataException("FusedElementwiseChain replay requires at least 1 input.");
        var shape = outputShape ?? inputs[0]._shape;
        var graph = DecodeSavedState(state, shape);
        return ReplayGraph(engine, graph, inputs);
    }

    [Helpers.ScalarKernel("Converts <=16 scalar immediate metadata constants per fused IR graph before dispatching whole-tensor IEngine ops.")]
    private static Tensor<T> ReplayGraph<T>(IEngine engine, CodegenGraph graph, Tensor<T>[] inputs)
    {
        var ops = Helpers.MathHelper.GetNumericOperations<T>();
        var values = new Tensor<T>?[graph.Count];
        var scalars = new float[graph.Count];
        var isScalar = new bool[graph.Count];
        Tensor<T>? finalResult = null;

        for (int i = 0; i < graph.Count; i++)
        {
            var n = graph[i];
            switch (n.Op)
            {
                case CodegenOpKind.LoadInput:
                {
                    int port = n.Attribute is int p ? p : 0;
                    if ((uint)port >= (uint)inputs.Length)
                        throw new System.IO.InvalidDataException($"FusedElementwiseChain input port {port} is out of range.");
                    values[i] = inputs[port];
                    break;
                }
                case CodegenOpKind.Constant:
                {
                    scalars[i] = n.Attribute is float f ? f : 0f;
                    isScalar[i] = true;
                    break;
                }
                case CodegenOpKind.StoreOutput:
                {
                    finalResult = values[n.Inputs[0]];
                    break;
                }
                case CodegenOpKind.Negate:
                    values[i] = engine.TensorNegate(RequireValue(values, n.Inputs[0]));
                    break;
                case CodegenOpKind.ReLU:
                    values[i] = engine.ReLU(RequireValue(values, n.Inputs[0]));
                    break;
                case CodegenOpKind.GELU:
                    values[i] = engine.GELU(RequireValue(values, n.Inputs[0]));
                    break;
                case CodegenOpKind.Sigmoid:
                    values[i] = engine.Sigmoid(RequireValue(values, n.Inputs[0]));
                    break;
                case CodegenOpKind.Tanh:
                    values[i] = engine.Tanh(RequireValue(values, n.Inputs[0]));
                    break;
                case CodegenOpKind.Swish:
                    values[i] = engine.Swish(RequireValue(values, n.Inputs[0]));
                    break;
                case CodegenOpKind.ELU:
                    values[i] = engine.ELU(RequireValue(values, n.Inputs[0]), n.Attribute is float a ? a : 1.0);
                    break;
                case CodegenOpKind.Add:
                case CodegenOpKind.Sub:
                case CodegenOpKind.Mul:
                case CodegenOpKind.Div:
                {
                    int idx0 = n.Inputs[0];
                    int idx1 = n.Inputs[1];
                    if (isScalar[idx1])
                    {
                        var lhs = RequireValue(values, idx0);
                        T sc = ops.FromDouble(scalars[idx1]);
                        values[i] = n.Op switch
                        {
                            CodegenOpKind.Add => engine.TensorAddScalar(lhs, sc),
                            CodegenOpKind.Sub => engine.TensorAddScalar(lhs, ops.Negate(sc)),
                            CodegenOpKind.Mul => engine.TensorMultiplyScalar(lhs, sc),
                            _ => engine.TensorDivideScalar(lhs, sc),
                        };
                    }
                    else
                    {
                        var lhs = RequireValue(values, idx0);
                        var rhs = RequireValue(values, idx1);
                        values[i] = n.Op switch
                        {
                            CodegenOpKind.Add => engine.TensorAdd(lhs, rhs),
                            CodegenOpKind.Sub => engine.TensorSubtract(lhs, rhs),
                            CodegenOpKind.Mul => engine.TensorMultiply(lhs, rhs),
                            _ => engine.TensorDivide(lhs, rhs),
                        };
                    }
                    break;
                }
                default:
                    throw new System.IO.InvalidDataException($"Unsupported CodegenOpKind '{n.Op}' in FusedElementwiseChain.");
            }
        }

        return finalResult ?? throw new System.IO.InvalidDataException("FusedElementwiseChain produced no output.");
    }

    private static Tensor<T> RequireValue<T>(Tensor<T>?[] values, int index)
        => values[index] ?? throw new System.IO.InvalidDataException($"FusedElementwiseChain missing node value at {index}.");
}
