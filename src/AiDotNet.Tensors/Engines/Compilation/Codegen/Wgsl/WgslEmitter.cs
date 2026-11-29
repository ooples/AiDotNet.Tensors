// Copyright (c) CrowdTrainer LLC. All rights reserved.
// WebGPU WGSL source-emitting codegen target.

using System.Collections.Generic;
using System.Globalization;
using System.Text;
using AiDotNet.Tensors.Engines.Compilation.Codegen.Ir;

namespace AiDotNet.Tensors.Engines.Compilation.Codegen.Wgsl;

/// <summary>
/// Emits WebGPU compute shaders in WGSL for pointwise and trailing-broadcast fusions.
/// </summary>
public sealed class WgslEmitter : IKernelEmitter
{
    /// <summary>Workgroup width embedded in the WGSL entry point.</summary>
    public int WorkgroupSize { get; set; } = 256;

    /// <inheritdoc/>
    public CodegenTarget Target => CodegenTarget.Wgsl;

    private static readonly GpuTargetDialect Dialect = new(
        exp: "exp", log: "log", sqrt: "sqrt",
        sin: "sin", cos: "cos", tan: "tan", tanh: "tanh",
        abs: "abs", floor: "floor", ceil: "ceil", round: "round",
        max: "max", min: "min",
        floatZeroLiteral: "0.0", floatOneLiteral: "1.0");

    private static readonly HashSet<CodegenElementType> Supported = new()
    {
        CodegenElementType.Float32,
    };

    /// <inheritdoc/>
    public CodegenEmitResult Emit(CodegenGraph graph, CodegenElementType dtype)
    {
        if (WorkgroupSize <= 0)
            return CodegenEmitResult.Decline("WGSL workgroup size must be positive.");
        var decline = GpuEmitterCommon.CheckExtendedSupport(
            graph, dtype, Supported,
            out _, out int trailingCols, out bool[] inputIsTrailing1D, out int[] inputRequiredElements);
        if (decline != null) return CodegenEmitResult.Decline(decline);

        int inputCount = graph.InputNodes.Count;
        int outputCount = graph.OutputNodes.Count;
        const string entryPoint = "main";
        string colsLit = trailingCols.ToString(CultureInfo.InvariantCulture) + "u";

        var sb = new StringBuilder();
        int binding = 0;
        for (int i = 0; i < inputCount; i++)
        {
            sb.AppendLine($"@group(0) @binding({binding++}) var<storage, read>       in_{i} : array<f32>;");
        }
        for (int i = 0; i < outputCount; i++)
        {
            sb.AppendLine($"@group(0) @binding({binding++}) var<storage, read_write> out_{i} : array<f32>;");
        }
        sb.AppendLine("struct P { n_elements : u32 };");
        sb.AppendLine($"@group(0) @binding({binding}) var<uniform> p : P;");
        sb.AppendLine();
        sb.AppendLine($"@compute @workgroup_size({WorkgroupSize}) fn {entryPoint}(@builtin(global_invocation_id) id : vec3<u32>) {{");
        sb.AppendLine("    let gid : u32 = id.x;");
        sb.AppendLine("    if (gid >= p.n_elements) { return; }");

        int inputPort = 0, outputPort = 0;
        for (int i = 0; i < graph.Count; i++)
        {
            var node = graph[i];
            switch (node.Op)
            {
                case CodegenOpKind.LoadInput:
                {
                    int port = inputPort++;
                    string idxExpr = inputIsTrailing1D[port] ? $"gid % {colsLit}" : "gid";
                    sb.AppendLine($"    let v{i} : f32 = in_{port}[{idxExpr}];");
                    break;
                }
                case CodegenOpKind.StoreOutput:
                    sb.AppendLine($"    out_{outputPort++}[gid] = v{node.Inputs[0]};");
                    break;
                default:
                    sb.AppendLine($"    let v{i} : f32 = {GpuEmitterCommon.FormatExtendedOpExpression(node, Dialect, useWgslSelect: true)};");
                    break;
            }
        }
        sb.AppendLine("}");

        var source = sb.ToString();
        return CodegenEmitResult.Succeeded(
            new GpuSourceKernel(
                graph, dtype, CodegenTarget.Wgsl, source, entryPoint, WorkgroupSize, inputRequiredElements),
            source);
    }
}
