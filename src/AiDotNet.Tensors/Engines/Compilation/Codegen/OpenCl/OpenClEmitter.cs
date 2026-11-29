// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Collections.Generic;
using System.Globalization;
using System.Text;
using AiDotNet.Tensors.Engines.Compilation.Codegen.Ir;

namespace AiDotNet.Tensors.Engines.Compilation.Codegen.OpenCl;

/// <summary>
/// Emits one OpenCL C device kernel for an entire supported pointwise or trailing-broadcast graph.
/// </summary>
public sealed class OpenClEmitter : IKernelEmitter
{
    private static readonly GpuTargetDialect FloatDialect = new(
        exp: "exp", log: "log", sqrt: "sqrt",
        sin: "sin", cos: "cos", tan: "tan", tanh: "tanh",
        abs: "fabs", floor: "floor", ceil: "ceil", round: "rint",
        max: "fmax", min: "fmin",
        floatZeroLiteral: "0.0f", floatOneLiteral: "1.0f");

    private static readonly GpuTargetDialect DoubleDialect = new(
        exp: "exp", log: "log", sqrt: "sqrt",
        sin: "sin", cos: "cos", tan: "tan", tanh: "tanh",
        abs: "fabs", floor: "floor", ceil: "ceil", round: "rint",
        max: "fmax", min: "fmin",
        floatZeroLiteral: "0.0", floatOneLiteral: "1.0");

    private static readonly HashSet<CodegenElementType> Supported = new()
    {
        CodegenElementType.Float32,
        CodegenElementType.Float64
    };

    /// <inheritdoc />
    public CodegenTarget Target => CodegenTarget.OpenCl;

    /// <inheritdoc />
    public CodegenEmitResult Emit(CodegenGraph graph, CodegenElementType dtype)
    {
        string? decline = GpuEmitterCommon.CheckExtendedSupport(
            graph, dtype, Supported,
            out _, out int trailingCols, out bool[] inputIsTrailing1D, out int[] inputRequiredElements);
        if (decline is not null) return CodegenEmitResult.Decline(decline);

        GpuTargetDialect dialect = dtype == CodegenElementType.Float32
            ? FloatDialect
            : DoubleDialect;
        string scalar = dtype == CodegenElementType.Float32 ? "float" : "double";
        const string entryPoint = "pointwise_kernel";
        string colsLit = trailingCols.ToString(CultureInfo.InvariantCulture);

        var source = new StringBuilder();
        if (dtype == CodegenElementType.Float64)
            source.AppendLine("#pragma OPENCL EXTENSION cl_khr_fp64 : enable");
        source.Append($"__kernel void {entryPoint}(");
        for (int i = 0; i < graph.InputNodes.Count; i++)
            source.Append($"__global const {scalar}* in_{i}, ");
        for (int i = 0; i < graph.OutputNodes.Count; i++)
            source.Append($"__global {scalar}* out_{i}, ");
        source.AppendLine("const int n_elements)");
        source.AppendLine("{");
        source.AppendLine("    const int gid = (int)get_global_id(0);");
        source.AppendLine("    if (gid >= n_elements) return;");

        int inputPort = 0;
        int outputPort = 0;
        for (int i = 0; i < graph.Count; i++)
        {
            CodegenNode node = graph[i];
            switch (node.Op)
            {
                case CodegenOpKind.LoadInput:
                {
                    int port = inputPort++;
                    string idxExpr = inputIsTrailing1D[port] ? $"gid % {colsLit}" : "gid";
                    source.AppendLine($"    {scalar} v{i} = in_{port}[{idxExpr}];");
                    break;
                }
                case CodegenOpKind.StoreOutput:
                    source.AppendLine($"    out_{outputPort++}[gid] = v{node.Inputs[0]};");
                    break;
                default:
                    source.AppendLine(
                        $"    {scalar} v{i} = {GpuEmitterCommon.FormatExtendedOpExpression(node, dialect)};");
                    break;
            }
        }
        source.AppendLine("}");

        string text = source.ToString();
        return CodegenEmitResult.Succeeded(
            new GpuSourceKernel(graph, dtype, CodegenTarget.OpenCl, text, entryPoint, inputRequiredElements: inputRequiredElements),
            text);
    }
}
