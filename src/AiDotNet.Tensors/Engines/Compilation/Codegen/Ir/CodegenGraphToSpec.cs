// Copyright (c) CrowdTrainer LLC. All rights reserved.
// CodegenGraph -> CodegenKernelSpec: the front end.
//
// The PTX emitter consumed CodegenKernelSpec, which nothing in the engine could
// produce. The only constructors were a hand-written catalog, the adjoint deriver, the
// cost model and the emitter itself; every other reference lived in a test or a
// benchmark. So the kernels were measured in isolation and could never run.
//
// Meanwhile CodegenGraph -- the IR every other emitter already consumes, and the one
// CodegenLowering builds from real CompiledStep chains -- was sitting in the same folder.
// This translates one into the other, so a graph produced by the ordinary lowering path
// reaches the PTX emitter through the ordinary IKernelEmitter contract.
//
// The first version handled only elementwise chains, which meant every REDUCTION -- so
// every matmul, so every linear layer -- declined, and the PTX path was reachable only
// for fusion chains. This version translates the reduction forms the spec can express
// exactly. The spec's body is
//
//     out = activation( reduce(product of operands) + bias )
//
// and a matmul is exactly that: the product is A*B, the reduction is over k. What differs
// from a pointwise chain is only the INDEX MAPS, which is what the spec was built to
// carry.
//
// Everything outside that shape is declined with a reason rather than approximated. A
// translator that quietly mis-lowers is worse than one that refuses -- the same rule the
// emitter follows for index maps.

using System;
using System.Collections.Generic;
using System.Globalization;

namespace AiDotNet.Tensors.Engines.Compilation.Codegen.Ir;

/// <summary>Translates a <see cref="CodegenGraph"/> into a <see cref="CodegenKernelSpec"/>.</summary>
public static class CodegenGraphToSpec
{
    /// <summary>
    /// Attempts the translation.
    /// </summary>
    /// <param name="graph">Graph produced by the ordinary lowering path.</param>
    /// <param name="name">Kernel name to give the spec.</param>
    /// <param name="spec">The translated spec, when this returns true.</param>
    /// <param name="declineReason">Why the graph could not be expressed, otherwise.</param>
    public static bool TryTranslate(
        CodegenGraph graph, string name, out CodegenKernelSpec? spec, out string declineReason)
        => TryTranslate(graph, name, out spec, out _, out declineReason);

    /// <summary>
    /// Attempts the translation and reports the graph nodes each kernel parameter binds
    /// to, in parameter order.
    /// </summary>
    /// <param name="graph">Graph produced by the ordinary lowering path.</param>
    /// <param name="name">Kernel name to give the spec.</param>
    /// <param name="spec">The translated spec, when this returns true.</param>
    /// <param name="graphNodeOrder">
    /// Graph node index per kernel input parameter, in order. A launcher binds device
    /// buffers by walking this, so it never has to re-derive the translator's ordering.
    /// </param>
    /// <param name="declineReason">Why the graph could not be expressed, otherwise.</param>
    public static bool TryTranslate(
        CodegenGraph graph, string name, out CodegenKernelSpec? spec,
        out IReadOnlyList<int> graphNodeOrder, out string declineReason)
    {
        spec = null;
        graphNodeOrder = Array.Empty<int>();
        declineReason = string.Empty;

        if (graph is null) { declineReason = "graph was null"; return false; }
        if (graph.OutputNodes.Count != 1)
        {
            declineReason = "the spec has a single output; graph produces " +
                            graph.OutputNodes.Count;
            return false;
        }

        // OutputNodes holds StoreOutput markers; the value being stored is the store's
        // operand, so the body walk starts one node earlier.
        int storeIndex = graph.OutputNodes[0];
        var storeNode = graph[storeIndex];
        int outputIndex = storeNode.Op == CodegenOpKind.StoreOutput && storeNode.Inputs.Length > 0
            ? storeNode.Inputs[0]
            : storeIndex;

        int[] outShape = graph[outputIndex].Shape;
        if (outShape is null || outShape.Length == 0)
        {
            declineReason = "output has no shape; a rank-0 result would leave the kernel " +
                            "with no parallel axis at all";
            return false;
        }

        // ---- Strip the epilogue first, so the core op is whatever remains.
        int? biasNode = null;
        var activation = CodegenActivationKind.None;
        int cursor = outputIndex;

        for (int guard = 0; guard <= graph.Count; guard++)
        {
            var node = graph[cursor];
            // The spec applies its activation AFTER the bias add: activation(core + bias). Walking up from the output,
            // an activation is the epilogue only while no bias has been stripped; one found under the bias
            // (bias + activation(core)) runs before the add, and taking it as the epilogue compiled
            // activation(core + bias) instead -- a different operator (an x + sigmoid(r) residual read back as
            // sigmoid(x + r)).
            if (activation == CodegenActivationKind.None && biasNode is null && TryMapActivation(node.Op) is { } mapped)
            {
                if (node.Inputs.Length != 1)
                {
                    declineReason = "activation " + node.Op + " needs exactly one input, got " +
                                    node.Inputs.Length;
                    return false;
                }
                activation = mapped;
                cursor = node.Inputs[0];
                continue;
            }
            if (node.Op == CodegenOpKind.Add && biasNode is null && node.Inputs.Length == 2)
            {
                // Whichever side is a plain input becomes the bias; the other continues
                // the chain. Two computed sides is an elementwise add of two subgraphs,
                // which is not the spec's bias.
                int lhs = node.Inputs[0], rhs = node.Inputs[1];
                if (graph[rhs].Op == CodegenOpKind.LoadInput) { biasNode = rhs; cursor = lhs; continue; }
                if (graph[lhs].Op == CodegenOpKind.LoadInput) { biasNode = lhs; cursor = rhs; continue; }
                declineReason = "add of two computed values is not a bias";
                return false;
            }
            break;
        }

        var core = graph[cursor];
        var operands = new List<int>();
        CodegenAxis[] axes;
        CodegenAffineExpr[][] operandMaps;
        CodegenAffineExpr[] outputMap;
        CodegenReduceKind reduce;
        double reduceScale = 1.0;

        switch (core.Op)
        {
            case CodegenOpKind.MatMul:
            case CodegenOpKind.MatMulTransposeA:
            case CodegenOpKind.MatMulTransposeB:
            case CodegenOpKind.BatchMatMul:
                if (!TryBuildMatMul(graph, core, outShape, operands,
                        out axes!, out operandMaps!, out outputMap!, out declineReason))
                    return false;
                reduce = CodegenReduceKind.Sum;
                break;

            case CodegenOpKind.Conv2D:
            case CodegenOpKind.DepthwiseConv2D:
            case CodegenOpKind.ConvTranspose2D:
                if (!TryBuildConv2D(graph, core, outShape, operands,
                        out axes!, out operandMaps!, out outputMap!, out declineReason))
                    return false;
                reduce = CodegenReduceKind.Sum;
                break;

            case CodegenOpKind.ReduceSum:
            case CodegenOpKind.ReduceMax:
            case CodegenOpKind.ReduceMean:
                if (!TryBuildReduce(graph, core, outShape, operands,
                        out axes!, out operandMaps!, out outputMap!, out reduce, out declineReason))
                    return false;

                // A mean is a sum times 1/count. The count is the product of the reduced
                // extents, which is known here and constant, so it becomes the spec's
                // scalar epilogue rather than a separate reduce kind.
                if (core.Op == CodegenOpKind.ReduceMean)
                {
                    long reduced = 1;
                    foreach (var axis in axes!)
                        if (axis.IsReduction) reduced *= axis.Extent;
                    if (reduced <= 0)
                    {
                        declineReason = "a mean over " + reduced + " elements has no value";
                        return false;
                    }
                    reduceScale = 1.0 / reduced;
                }
                break;

            case CodegenOpKind.Mul:
            case CodegenOpKind.LoadInput:
                if (!TryBuildPointwise(graph, cursor, outShape, operands,
                        out axes!, out operandMaps!, out outputMap!, out declineReason))
                    return false;
                reduce = CodegenReduceKind.None;
                break;

            default:
                declineReason = "op " + core.Op + " is outside the spec's body form " +
                                "(activation(reduce(product) + bias))";
                return false;
        }

        // ---- Bias binds after the product operands, and may broadcast over the output.
        int opCount = operands.Count;
        CodegenAffineExpr[]? biasMap = null;
        if (biasNode.HasValue)
        {
            if (!TryBroadcastMap(graph[biasNode.Value].Shape, outShape, outputMap,
                    out biasMap, out string biasReason) || biasMap is null)
            {
                declineReason = "bias " + biasReason;
                return false;
            }
        }

        int totalCount = biasNode.HasValue ? opCount + 1 : opCount;
        var ordered = new int[totalCount];
        var bindings = new CodegenTensorBinding[totalCount];
        for (int i = 0; i < opCount; i++)
        {
            int nodeIdx = operands[i];
            ordered[i] = nodeIdx;
            bindings[i] = new CodegenTensorBinding(
                i, "in" + i.ToString(CultureInfo.InvariantCulture),
                (int[])graph[nodeIdx].Shape.Clone(), operandMaps[i]);
        }
        if (biasNode.HasValue && biasMap is not null)
        {
            int bNode = biasNode.Value;
            ordered[opCount] = bNode;
            bindings[opCount] = new CodegenTensorBinding(
                opCount, "in" + opCount.ToString(CultureInfo.InvariantCulture),
                (int[])graph[bNode].Shape.Clone(), biasMap);
        }

        var output = new CodegenTensorBinding(
            totalCount, "out", (int[])outShape.Clone(), outputMap, isOutput: true);

        var productIndices = new int[opCount];
        for (int i = 0; i < opCount; i++) productIndices[i] = i;

        spec = new CodegenKernelSpec(
            name, new CodegenIterationSpace(axes), bindings, output, productIndices, reduce,
            biasInput: biasNode.HasValue ? opCount : null,
            activation: activation,
            reduceScale: reduceScale);
        graphNodeOrder = ordered;
        return true;
    }

    /// <summary>
    /// The epilogue activation an op maps to, or null when it is not one.
    /// </summary>
    /// <remarks>
    /// Only the activations the emitter has a PTX form for. <c>Swish</c> is the IR's name
    /// for SiLU. <c>LeakyReLU</c> and <c>ELU</c> are deliberately absent: both carry a
    /// parameter the spec has nowhere to put, and mapping them to their default slope
    /// would silently compile a different operator.
    /// </remarks>
    private static CodegenActivationKind? TryMapActivation(CodegenOpKind op) => op switch
    {
        CodegenOpKind.ReLU => CodegenActivationKind.ReLU,
        CodegenOpKind.Sigmoid => CodegenActivationKind.Sigmoid,
        CodegenOpKind.Tanh => CodegenActivationKind.Tanh,
        CodegenOpKind.Swish => CodegenActivationKind.Swish,
        CodegenOpKind.GELU => CodegenActivationKind.Gelu,
        _ => null,
    };

    /// <summary>Order the launcher must bind buffers in, matching the translated spec.</summary>
    public static bool TryGetParameterOrder(
        CodegenGraph graph, out IReadOnlyList<int> graphNodeOrder, out string declineReason)
        => TryTranslate(graph, "probe", out _, out graphNodeOrder, out declineReason);

    // ---- Matmul.
    //
    // C[m,n] = sum_k A[m,k] * B[k,n] is the spec's body exactly: a product of two
    // operands summed over one axis. Only the index maps differ from a pointwise kernel,
    // and carrying those is what the spec exists for. The transpose variants change one
    // map and nothing else, which is the point of expressing operands as maps rather than
    // as strides baked into the emitter.
    private static bool TryBuildMatMul(
        CodegenGraph graph, CodegenNode core, int[] outShape, List<int> operands,
        out CodegenAxis[]? axes, out CodegenAffineExpr[][]? operandMaps,
        out CodegenAffineExpr[]? outputMap, out string reason)
    {
        axes = null; operandMaps = null; outputMap = null; reason = string.Empty;

        bool batched = core.Op == CodegenOpKind.BatchMatMul;
        bool transposeA = core.Op == CodegenOpKind.MatMulTransposeA;
        bool transposeB = core.Op == CodegenOpKind.MatMulTransposeB;
        int rank = batched ? 3 : 2;

        if (core.Inputs.Length != 2)
        {
            reason = core.Op + " needs exactly two operands, got " + core.Inputs.Length;
            return false;
        }

        int[] aShape = graph[core.Inputs[0]].Shape;
        int[] bShape = graph[core.Inputs[1]].Shape;
        if (outShape.Length != rank || aShape.Length != rank || bShape.Length != rank)
        {
            reason = core.Op + " expects rank-" + rank + " operands, got " +
                     aShape.Length + ", " + bShape.Length + " -> " + outShape.Length;
            return false;
        }

        // Axis numbering: [batch,] m, n, k -- with k last and the only reduction.
        int b = batched ? 0 : -1;
        int off = batched ? 1 : 0;
        int m = off + 0, n = off + 1, k = off + 2;

        int extentM = outShape[off];
        int extentN = outShape[off + 1];
        int extentK = transposeA ? aShape[off] : aShape[off + 1];

        int aRows = transposeA ? aShape[off + 1] : aShape[off];
        int bRows = transposeB ? bShape[off + 1] : bShape[off];
        int bCols = transposeB ? bShape[off] : bShape[off + 1];
        if (aRows != extentM || bRows != extentK || bCols != extentN ||
            (batched && (aShape[0] != outShape[0] || bShape[0] != outShape[0])))
        {
            reason = core.Op + " operand shapes do not contract: A and B must share k and " +
                     "match the output in m and n";
            return false;
        }

        var builtAxes = new CodegenAxis[batched ? 4 : 3];
        int axIdx = 0;
        if (batched) builtAxes[axIdx++] = CodegenAxis.Parallel("b", outShape[0]);
        builtAxes[axIdx++] = CodegenAxis.Parallel("m", extentM);
        builtAxes[axIdx++] = CodegenAxis.Parallel("n", extentN);
        builtAxes[axIdx] = CodegenAxis.Reduce("k", extentK);
        axes = builtAxes;

        var aMap = new CodegenAffineExpr[rank];
        var bMap = new CodegenAffineExpr[rank];
        var oMap = new CodegenAffineExpr[rank];
        int mapIdx = 0;
        if (batched)
        {
            var bAxis = CodegenAffineExpr.Axis(b);
            aMap[mapIdx] = bAxis;
            bMap[mapIdx] = bAxis;
            oMap[mapIdx] = bAxis;
            mapIdx++;
        }
        aMap[mapIdx] = CodegenAffineExpr.Axis(transposeA ? k : m);
        aMap[mapIdx + 1] = CodegenAffineExpr.Axis(transposeA ? m : k);
        bMap[mapIdx] = CodegenAffineExpr.Axis(transposeB ? n : k);
        bMap[mapIdx + 1] = CodegenAffineExpr.Axis(transposeB ? k : n);
        oMap[mapIdx] = CodegenAffineExpr.Axis(m);
        oMap[mapIdx + 1] = CodegenAffineExpr.Axis(n);

        operands.Add(core.Inputs[0]);
        operands.Add(core.Inputs[1]);
        operandMaps = new[] { aMap, bMap };
        outputMap = oMap;
        return true;
    }

    // ---- Convolution.
    //
    // A convolution is a reduction whose operand maps are WINDOWED: the input is read at
    // `oh*stride + kh - pad` rather than at `oh`. The index-map layer has expressed that
    // since the catalog was written, and CodegenAdjoint derives the backward maps from
    // it; what was missing was any way for a GRAPH to ask for one, which is why the
    // measured convolution kernels were unreachable from the front end.
    //
    // Dense:      out[n,k,oh,ow] = sum_{c,kh,kw} in[n,c,W(oh,kh),W(ow,kw)] * w[k,c,kh,kw]
    // Depthwise:  out[n,c,oh,ow] = sum_{kh,kw}   in[n,c,W(oh,kh),W(ow,kw)] * w[c,kh,kw]
    // Transposed: the same with TransposedWindow, which is the adjoint window.
    private static bool TryBuildConv2D(
        CodegenGraph graph, CodegenNode core, int[] outShape, List<int> operands,
        out CodegenAxis[]? axes, out CodegenAffineExpr[][]? operandMaps,
        out CodegenAffineExpr[]? outputMap, out string reason)
    {
        axes = null; operandMaps = null; outputMap = null; reason = string.Empty;

        if (core.Inputs.Length != 2)
        {
            reason = core.Op + " needs an input and a weight operand, got " + core.Inputs.Length;
            return false;
        }
        if (core.Attribute is not CodegenConvAttributes conv)
        {
            reason = core.Op + " carries no CodegenConvAttributes, so its stride and " +
                     "padding are unknown; guessing them would silently change the operator";
            return false;
        }
        try
        {
            conv.Validate();
        }
        catch (ArgumentException ex)
        {
            reason = core.Op + " has invalid convolution geometry: " + ex.Message;
            return false;
        }

        bool transposed = core.Op == CodegenOpKind.ConvTranspose2D;

        int[] inShape = graph[core.Inputs[0]].Shape;
        int[] wShape = graph[core.Inputs[1]].Shape;
        bool depthwise = core.Op == CodegenOpKind.DepthwiseConv2D ||
                         (transposed && wShape.Length == 3);
        if (inShape.Length != 4 || outShape.Length != 4)
        {
            reason = core.Op + " expects NCHW operands; got input rank " + inShape.Length +
                     " and output rank " + outShape.Length;
            return false;
        }
        if (wShape.Length != (depthwise ? 3 : 4))
        {
            reason = core.Op + " expects a rank-" + (depthwise ? 3 : 4) +
                     " weight tensor, got rank " + wShape.Length;
            return false;
        }

        int n = inShape[0], inChannels = inShape[1], inH = inShape[2], inW = inShape[3];
        int outChannels = outShape[1], outH = outShape[2], outW = outShape[3];
        int tapH = depthwise ? wShape[1] : wShape[2];
        int tapW = depthwise ? wShape[2] : wShape[3];

        if (outShape[0] != n)
        {
            reason = "batch differs between input (" + n + ") and output (" + outShape[0] + ")";
            return false;
        }
        if (depthwise && (inChannels != outChannels || wShape[0] != inChannels))
        {
            reason = "a depthwise convolution keeps one filter per channel, so input (" +
                     inChannels + "), weights (" + wShape[0] + ") and output (" +
                     outChannels + ") must agree on the channel count";
            return false;
        }
        if (!depthwise && (wShape[0] != outChannels || wShape[1] != inChannels))
        {
            reason = "weights are [K,C,kh,kw] and must match the output channels (" +
                     outChannels + " vs " + wShape[0] + ") and input channels (" +
                     inChannels + " vs " + wShape[1] + ")";
            return false;
        }

        // The declared output must be the one this geometry produces. Emitting against a
        // mismatched extent would read a shifted window and still run.
        int wantH = transposed
            ? CodegenConvAttributes.TransposedExtent(inH, tapH, conv.StrideHeight, conv.PadHeight)
            : CodegenConvAttributes.ForwardExtent(inH, tapH, conv.StrideHeight, conv.PadHeight);
        int wantW = transposed
            ? CodegenConvAttributes.TransposedExtent(inW, tapW, conv.StrideWidth, conv.PadWidth)
            : CodegenConvAttributes.ForwardExtent(inW, tapW, conv.StrideWidth, conv.PadWidth);
        if (wantH != outH || wantW != outW)
        {
            reason = "declared output " + outH + "x" + outW + " does not match the " +
                     wantH + "x" + wantW + " this stride and padding produce";
            return false;
        }

        // Axis numbering: n, kOut, oh, ow parallel; then kh, kw and (dense only) c reduce.
        const int N = 0, KOUT = 1, OH = 2, OW = 3, KH = 4, KW = 5, C = 6;
        var built = new CodegenAxis[depthwise ? 6 : 7];
        built[0] = CodegenAxis.Parallel("n", n);
        built[1] = CodegenAxis.Parallel(depthwise ? "c" : "k", outChannels);
        built[2] = CodegenAxis.Parallel("oh", outH);
        built[3] = CodegenAxis.Parallel("ow", outW);
        built[4] = CodegenAxis.Reduce("kh", tapH);
        built[5] = CodegenAxis.Reduce("kw", tapW);
        if (!depthwise) built[6] = CodegenAxis.Reduce("c", inChannels);

        CodegenAffineExpr Row() => transposed
            ? CodegenAffineExpr.TransposedWindow(OH, KH, conv.StrideHeight, conv.PadHeight)
            : CodegenAffineExpr.Window(OH, KH, conv.StrideHeight, conv.PadHeight);
        CodegenAffineExpr Col() => transposed
            ? CodegenAffineExpr.TransposedWindow(OW, KW, conv.StrideWidth, conv.PadWidth)
            : CodegenAffineExpr.Window(OW, KW, conv.StrideWidth, conv.PadWidth);

        var inputMap = new[]
        {
            CodegenAffineExpr.Axis(N),
            CodegenAffineExpr.Axis(depthwise ? KOUT : C),
            Row(), Col(),
        };

        var weightMap = depthwise
            ? new[]
            {
                CodegenAffineExpr.Axis(KOUT),
                CodegenAffineExpr.Axis(KH), CodegenAffineExpr.Axis(KW),
            }
            : new[]
            {
                CodegenAffineExpr.Axis(KOUT), CodegenAffineExpr.Axis(C),
                CodegenAffineExpr.Axis(KH), CodegenAffineExpr.Axis(KW),
            };

        operands.Add(core.Inputs[0]);
        operands.Add(core.Inputs[1]);
        axes = built;
        operandMaps = new[] { inputMap, weightMap };
        outputMap = new[]
        {
            CodegenAffineExpr.Axis(N), CodegenAffineExpr.Axis(KOUT),
            CodegenAffineExpr.Axis(OH), CodegenAffineExpr.Axis(OW),
        };
        return true;
    }

    // ---- Axis reductions.
    //
    // Reduced axes become Reduce axes and kept axes stay Parallel; the operand reads
    // through the identity map either way. Keepdims is a Const(0) in the output map,
    // because a kept dimension of extent one is addressed at index zero.
    private static bool TryBuildReduce(
        CodegenGraph graph, CodegenNode core, int[] outShape, List<int> operands,
        out CodegenAxis[]? axes, out CodegenAffineExpr[][]? operandMaps,
        out CodegenAffineExpr[]? outputMap, out CodegenReduceKind reduce, out string reason)
    {
        axes = null; operandMaps = null; outputMap = null; reason = string.Empty;
        // A mean reduces by SUMMING; the division is the scalar epilogue the caller sets.
        reduce = core.Op == CodegenOpKind.ReduceMax ? CodegenReduceKind.Max : CodegenReduceKind.Sum;

        if (core.Inputs.Length != 1)
        {
            reason = core.Op + " needs exactly one operand, got " + core.Inputs.Length;
            return false;
        }
        if (core.Attribute is not int[] reducedAxes || reducedAxes.Length == 0)
        {
            reason = core.Op + " carries no reduction axes; a full reduction to a scalar " +
                     "would leave the kernel with no parallel axis";
            return false;
        }

        int[] inShape = graph[core.Inputs[0]].Shape;
        var isReduced = new bool[inShape.Length];
        foreach (int raw in reducedAxes)
        {
            int axis = raw < 0 ? inShape.Length + raw : raw;
            if ((uint)axis >= (uint)inShape.Length)
            {
                reason = "reduction axis " + raw + " is outside the operand's rank " + inShape.Length;
                return false;
            }
            isReduced[axis] = true;
        }

        int keptCount = 0;
        foreach (bool r in isReduced) if (!r) keptCount++;
        if (keptCount == 0)
        {
            reason = "every axis is reduced; the kernel would have no parallel axis";
            return false;
        }

        bool keepDims = outShape.Length == inShape.Length;
        if (!keepDims && outShape.Length != keptCount)
        {
            reason = "output rank " + outShape.Length + " matches neither the kept-axis " +
                     "count " + keptCount + " nor the operand rank " + inShape.Length;
            return false;
        }

        var built = new CodegenAxis[inShape.Length];
        var inMap = new CodegenAffineExpr[inShape.Length];
        for (int d = 0; d < inShape.Length; d++)
        {
            string label = "a" + d.ToString(CultureInfo.InvariantCulture);
            built[d] = isReduced[d]
                ? CodegenAxis.Reduce(label, inShape[d])
                : CodegenAxis.Parallel(label, inShape[d]);
            inMap[d] = CodegenAffineExpr.Axis(d);
        }

        var oMap = new CodegenAffineExpr[outShape.Length];
        if (keepDims)
        {
            for (int d = 0; d < inShape.Length; d++)
            {
                if (isReduced[d])
                {
                    if (outShape[d] != 1)
                    {
                        reason = "reduced dimension " + d + " has extent " + outShape[d] +
                                 " in the output; keepdims requires extent one";
                        return false;
                    }
                    oMap[d] = CodegenAffineExpr.Const(0);
                }
                else
                {
                    if (outShape[d] != inShape[d])
                    {
                        reason = "kept dimension " + d + " changes extent, " +
                                 inShape[d] + " -> " + outShape[d];
                        return false;
                    }
                    oMap[d] = CodegenAffineExpr.Axis(d);
                }
            }
        }
        else
        {
            int at = 0;
            for (int d = 0; d < inShape.Length; d++)
            {
                if (isReduced[d]) continue;
                if (outShape[at] != inShape[d])
                {
                    reason = "kept dimension " + d + " changes extent, " +
                             inShape[d] + " -> " + outShape[at];
                    return false;
                }
                oMap[at++] = CodegenAffineExpr.Axis(d);
            }
        }

        operands.Add(core.Inputs[0]);
        axes = built;
        operandMaps = new[] { inMap };
        outputMap = oMap;
        return true;
    }

    // ---- Pointwise product chain: the original front end, unchanged in behaviour.
    private static bool TryBuildPointwise(
        CodegenGraph graph, int cursor, int[] outShape, List<int> operands,
        out CodegenAxis[]? axes, out CodegenAffineExpr[][]? operandMaps,
        out CodegenAffineExpr[]? outputMap, out string reason)
    {
        axes = null; operandMaps = null; outputMap = null; reason = string.Empty;

        for (int guard = 0; guard <= graph.Count; guard++)
        {
            var node = graph[cursor];
            if (node.Op == CodegenOpKind.LoadInput) { operands.Add(cursor); break; }
            if (node.Op != CodegenOpKind.Mul || node.Inputs.Length != 2)
            {
                reason = "op " + node.Op + " is outside the spec's body form " +
                         "(activation(reduce(product) + bias))";
                return false;
            }

            int lhs = node.Inputs[0], rhs = node.Inputs[1];
            bool lhsInput = graph[lhs].Op == CodegenOpKind.LoadInput;
            bool rhsInput = graph[rhs].Op == CodegenOpKind.LoadInput;
            if (lhsInput && rhsInput) { operands.Add(lhs); operands.Add(rhs); break; }
            if (rhsInput) { operands.Add(rhs); cursor = lhs; continue; }
            if (lhsInput) { operands.Add(lhs); cursor = rhs; continue; }
            reason = "product of two computed values is not expressible";
            return false;
        }

        if (operands.Count == 0) { reason = "no product operand found"; return false; }

        var built = new CodegenAxis[outShape.Length];
        var identity = new CodegenAffineExpr[outShape.Length];
        for (int d = 0; d < outShape.Length; d++)
        {
            built[d] = CodegenAxis.Parallel("d" + d.ToString(CultureInfo.InvariantCulture), outShape[d]);
            identity[d] = CodegenAffineExpr.Axis(d);
        }

        var maps = new CodegenAffineExpr[operands.Count][];
        for (int i = 0; i < operands.Count; i++)
        {
            if (!TryBroadcastMap(graph[operands[i]].Shape, outShape, identity,
                    out var map, out string operandReason))
            {
                reason = "operand " + i + " " + operandReason;
                return false;
            }
            maps[i] = map!;
        }

        axes = built;
        operandMaps = maps;
        outputMap = identity;
        return true;
    }

    /// <summary>
    /// Maps an operand that is right-aligned against the output shape.
    /// </summary>
    /// <remarks>
    /// A broadcast is a per-operand index map, which is exactly what the spec carries, so
    /// it can be derived rather than guessed: a matching dimension reads the output's own
    /// axis, and a dimension of extent one reads index zero for every position of it.
    /// A dimension that is neither is declined, because stretching it would be an
    /// invention.
    /// </remarks>
    private static bool TryBroadcastMap(
        int[] shape, int[] outShape, CodegenAffineExpr[] outputMap,
        out CodegenAffineExpr[]? map, out string reason)
    {
        map = null; reason = string.Empty;
        if (shape.Length > outShape.Length)
        {
            reason = "has rank " + shape.Length + ", above the output's " + outShape.Length;
            return false;
        }

        int offset = outShape.Length - shape.Length;
        var built = new CodegenAffineExpr[shape.Length];
        for (int i = 0; i < shape.Length; i++)
        {
            if (shape[i] == outShape[offset + i]) built[i] = outputMap[offset + i];
            else if (shape[i] == 1) built[i] = CodegenAffineExpr.Const(0);
            else
            {
                reason = "dimension " + i + " has extent " + shape[i] +
                         " against the output's " + outShape[offset + i] +
                         "; only a matching extent or a broadcast one is expressible";
                return false;
            }
        }
        map = built;
        return true;
    }
}
