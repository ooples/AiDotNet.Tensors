// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Shared helpers for every GPU source-string emitter (Triton, HIP,
// OpenCL, MSL, WGSL, GLSL). Each emitter owns its kernel shell + local-
// variable declaration syntax (Triton has no type annotations, WGSL
// spells "let v : f32 = ...", GLSL spells "float v = ..."). The
// pieces that are identical across dialects — op-expression
// formatting, support checks, kernel-naming conventions — live here.

using System;
using System.Collections.Generic;
using System.Globalization;
using AiDotNet.Tensors.Engines.Compilation.Codegen.Ir;

namespace AiDotNet.Tensors.Engines.Compilation.Codegen;

/// <summary>
/// Per-target source-language dialect — the minimum set of knobs
/// each GPU emitter has to supply so the shared helpers in
/// <see cref="GpuEmitterCommon"/> can format expressions correctly.
/// </summary>
public readonly struct GpuTargetDialect
{
    /// <summary>Function name for exp.</summary>
    public string Exp { get; }
    /// <summary>Function name for log.</summary>
    public string Log { get; }
    /// <summary>Function name for sqrt.</summary>
    public string Sqrt { get; }
    /// <summary>Function name for sin.</summary>
    public string Sin { get; }
    /// <summary>Function name for cos.</summary>
    public string Cos { get; }
    /// <summary>Function name for tan.</summary>
    public string Tan { get; }
    /// <summary>Function name for tanh.</summary>
    public string Tanh { get; }
    /// <summary>Function name for abs.</summary>
    public string Abs { get; }
    /// <summary>Function name for floor.</summary>
    public string Floor { get; }
    /// <summary>Function name for ceil.</summary>
    public string Ceil { get; }
    /// <summary>Function name for round.</summary>
    public string Round { get; }
    /// <summary>Two-argument max — usually <c>max</c> or <c>fmax</c>.</summary>
    public string Max { get; }
    /// <summary>Two-argument min.</summary>
    public string Min { get; }
    /// <summary>Literal for floating-point zero (e.g. <c>0.0</c>, <c>0.0f</c>).</summary>
    public string FloatZeroLiteral { get; }
    /// <summary>Literal for floating-point one.</summary>
    public string FloatOneLiteral { get; }

    /// <summary>Constructs a dialect.</summary>
    public GpuTargetDialect(
        string exp, string log, string sqrt,
        string sin, string cos, string tan, string tanh,
        string abs, string floor, string ceil, string round,
        string max, string min,
        string floatZeroLiteral, string floatOneLiteral)
    {
        Exp = exp; Log = log; Sqrt = sqrt;
        Sin = sin; Cos = cos; Tan = tan; Tanh = tanh;
        Abs = abs; Floor = floor; Ceil = ceil; Round = round;
        Max = max; Min = min;
        FloatZeroLiteral = floatZeroLiteral;
        FloatOneLiteral = floatOneLiteral;
    }
}

/// <summary>
/// Shared helpers for the GPU source emitters.
/// </summary>
public static class GpuEmitterCommon
{
    /// <summary>
    /// Gate-check: can the supplied dialect represent this
    /// <paramref name="graph"/> and <paramref name="dtype"/>?
    /// Returns a decline reason string on failure, null on success.
    /// </summary>
    public static string? CheckSupport(CodegenGraph graph, CodegenElementType dtype, HashSet<CodegenElementType> supportedDtypes)
    {
        if (graph is null) return "Graph is null.";
        if (supportedDtypes is null) return "Supported dtype set is null.";
        if (!supportedDtypes.Contains(dtype))
            return $"Dtype {dtype} not supported by this emitter.";
        if (graph.Nodes.Count == 0) return "Graph is empty.";
        if (graph.InputNodes.Count == 0) return "GPU pointwise graph has no input.";
        if (graph.OutputNodes.Count == 0) return "GPU pointwise graph has no output.";

        foreach (var node in graph.Nodes)
        {
            if (!CanEmitPointwiseNode(node.Op))
                return $"GPU pointwise emitter does not yet handle {node.Op}.";
            int expectedArity = GetPointwiseArity(node.Op);
            if (node.Inputs.Length != expectedArity)
            {
                return $"GPU pointwise op {node.Op} requires {expectedArity} input(s), " +
                       $"but the graph supplies {node.Inputs.Length}.";
            }
        }

        if (!TryGetElementCount(graph.Nodes[0].Shape, out long refCount, out string? reason))
            return reason;
        foreach (var node in graph.Nodes)
        {
            if (!TryGetElementCount(node.Shape, out long c, out reason))
                return reason;
            if (c != refCount)
                return $"Phase C pointwise emitter requires uniform element count across nodes; "
                     + $"found {refCount} vs {c} at op {node.Op}.";
        }
        return null;
    }

    /// <summary>
    /// Extended support check for native GPU source emitters (HIP, OpenCL, GLSL, MSL, WGSL), supporting
    /// the full pointwise op vocabulary (including GELU, Swish, Constant, Rsqrt, Reciprocal, Pow, LeakyReLU,
    /// ELU, SoftPlus, HardSwish) as well as trailing-1D bias/scale broadcasts alongside dense inputs.
    /// </summary>
    internal static string? CheckExtendedSupport(
        CodegenGraph graph,
        CodegenElementType dtype,
        HashSet<CodegenElementType> supportedDtypes,
        out int totalElements,
        out int trailingCols,
        out bool[] inputIsTrailing1D,
        out int[] inputRequiredElements)
    {
        totalElements = 0;
        trailingCols = 1;
        inputIsTrailing1D = Array.Empty<bool>();
        inputRequiredElements = Array.Empty<int>();

        if (graph is null) return "Graph is null.";
        if (supportedDtypes is null) return "Supported dtype set is null.";
        if (!supportedDtypes.Contains(dtype))
            return $"Dtype {dtype} not supported by this emitter.";
        if (graph.Nodes.Count == 0) return "Graph is empty.";
        if (graph.InputNodes.Count == 0) return "GPU pointwise graph has no input.";
        if (graph.OutputNodes.Count == 0) return "GPU pointwise graph has no output.";

        var outNode = graph[graph.OutputNodes[0]];
        if (!TryGetElementCount(outNode.Shape, out long outCountLong, out string? reason))
            return reason;
        if (outCountLong <= 0 || outCountLong > int.MaxValue)
            return $"Output element count {outCountLong} is outside valid Int32 launch bounds.";

        totalElements = (int)outCountLong;
        trailingCols = outNode.Shape.Length > 0 ? outNode.Shape[outNode.Shape.Length - 1] : 1;

        for (int o = 1; o < graph.OutputNodes.Count; o++)
        {
            var otherOut = graph[graph.OutputNodes[o]];
            if (!TryGetElementCount(otherOut.Shape, out long oc, out reason))
                return reason;
            if (oc != outCountLong)
                return $"Multi-output GPU kernel requires matching output extents; found {outCountLong} vs {oc}.";
        }

        inputIsTrailing1D = new bool[graph.InputNodes.Count];
        inputRequiredElements = new int[graph.InputNodes.Count];
        var inputNodeSet = new HashSet<int>(graph.InputNodes);

        for (int p = 0; p < graph.InputNodes.Count; p++)
        {
            var inp = graph[graph.InputNodes[p]];
            if (inp.Dtype != dtype)
                return $"Input {p} dtype {inp.Dtype} does not match kernel dtype {dtype}.";
            if (!TryGetElementCount(inp.Shape, out long inpCount, out reason))
                return reason;
            if (inpCount == outCountLong)
            {
                inputIsTrailing1D[p] = false;
                inputRequiredElements[p] = totalElements;
            }
            else if (inp.Shape.Length == 1 && inp.Shape[0] == trailingCols && trailingCols > 0 && totalElements % trailingCols == 0)
            {
                inputIsTrailing1D[p] = true;
                inputRequiredElements[p] = trailingCols;
            }
            else
            {
                return $"Input {p} shape (elements={inpCount}) is neither identical to output ({totalElements}) nor trailing 1D ({trailingCols}).";
            }
        }

        for (int n = 0; n < graph.Count; n++)
        {
            var node = graph[n];
            if (!CanEmitExtendedNode(node.Op))
                return $"GPU emitter does not handle {node.Op}.";
            int expectedArity = GetExtendedArity(node.Op);
            if (node.Inputs.Length != expectedArity)
                return $"GPU op {node.Op} requires {expectedArity} input(s), but graph supplies {node.Inputs.Length}.";
            if (node.Dtype != dtype)
                return $"Node {n} ({node.Op}) dtype {node.Dtype} does not match kernel dtype {dtype}.";

            if (!inputNodeSet.Contains(n) && node.Op != CodegenOpKind.Constant)
            {
                if (!TryGetElementCount(node.Shape, out long nc, out reason))
                    return reason;
                if (nc != outCountLong)
                    return $"Interior node {n} ({node.Op}) extent {nc} does not match output extent {outCountLong}.";
            }

            if (node.Op is CodegenOpKind.Constant or CodegenOpKind.LeakyReLU or CodegenOpKind.ELU
                && node.Attribute is not null)
            {
                double attr = Convert.ToDouble(node.Attribute, CultureInfo.InvariantCulture);
                if (double.IsNaN(attr) || double.IsInfinity(attr))
                    return $"Node {n} ({node.Op}) has non-finite attribute.";
            }
        }

        return null;
    }

    private static bool CanEmitPointwiseNode(CodegenOpKind op) => op is
        CodegenOpKind.LoadInput or
        CodegenOpKind.StoreOutput or
        CodegenOpKind.Add or
        CodegenOpKind.Sub or
        CodegenOpKind.Mul or
        CodegenOpKind.Div or
        CodegenOpKind.Max or
        CodegenOpKind.Min or
        CodegenOpKind.Negate or
        CodegenOpKind.Sqrt or
        CodegenOpKind.Exp or
        CodegenOpKind.Log or
        CodegenOpKind.Sin or
        CodegenOpKind.Cos or
        CodegenOpKind.Tan or
        CodegenOpKind.Tanh or
        CodegenOpKind.Abs or
        CodegenOpKind.Floor or
        CodegenOpKind.Ceil or
        CodegenOpKind.Round or
        CodegenOpKind.ReLU or
        CodegenOpKind.Sigmoid;

    private static bool CanEmitExtendedNode(CodegenOpKind op) =>
        CanEmitPointwiseNode(op) || op is
            CodegenOpKind.Constant or
            CodegenOpKind.Pow or
            CodegenOpKind.Reciprocal or
            CodegenOpKind.Rsqrt or
            CodegenOpKind.GELU or
            CodegenOpKind.Swish or
            CodegenOpKind.LeakyReLU or
            CodegenOpKind.ELU or
            CodegenOpKind.SoftPlus or
            CodegenOpKind.HardSwish;

    private static int GetPointwiseArity(CodegenOpKind op) => op switch
    {
        CodegenOpKind.LoadInput => 0,
        CodegenOpKind.StoreOutput => 1,
        CodegenOpKind.Add or CodegenOpKind.Sub or CodegenOpKind.Mul or CodegenOpKind.Div or
        CodegenOpKind.Max or CodegenOpKind.Min => 2,
        _ => 1
    };

    private static int GetExtendedArity(CodegenOpKind op) => op switch
    {
        CodegenOpKind.LoadInput or CodegenOpKind.Constant => 0,
        CodegenOpKind.StoreOutput => 1,
        CodegenOpKind.Add or CodegenOpKind.Sub or CodegenOpKind.Mul or CodegenOpKind.Div or
        CodegenOpKind.Max or CodegenOpKind.Min or CodegenOpKind.Pow => 2,
        _ => 1
    };

    /// <summary>
    /// Formats a single pointwise op node as an infix/prefix/function-call
    /// expression in the supplied dialect. Callers place the result on
    /// the right-hand side of a local variable declaration.
    /// </summary>
    public static string FormatOpExpression(CodegenNode node, GpuTargetDialect d) => node.Op switch
    {
        CodegenOpKind.Add => $"v{node.Inputs[0]} + v{node.Inputs[1]}",
        CodegenOpKind.Sub => $"v{node.Inputs[0]} - v{node.Inputs[1]}",
        CodegenOpKind.Mul => $"v{node.Inputs[0]} * v{node.Inputs[1]}",
        CodegenOpKind.Div => $"v{node.Inputs[0]} / v{node.Inputs[1]}",
        CodegenOpKind.Negate => $"-v{node.Inputs[0]}",
        CodegenOpKind.Exp => $"{d.Exp}(v{node.Inputs[0]})",
        CodegenOpKind.Log => $"{d.Log}(v{node.Inputs[0]})",
        CodegenOpKind.Sqrt => $"{d.Sqrt}(v{node.Inputs[0]})",
        CodegenOpKind.Sin => $"{d.Sin}(v{node.Inputs[0]})",
        CodegenOpKind.Cos => $"{d.Cos}(v{node.Inputs[0]})",
        CodegenOpKind.Tan => $"{d.Tan}(v{node.Inputs[0]})",
        CodegenOpKind.Tanh => $"{d.Tanh}(v{node.Inputs[0]})",
        CodegenOpKind.Abs => $"{d.Abs}(v{node.Inputs[0]})",
        CodegenOpKind.Floor => $"{d.Floor}(v{node.Inputs[0]})",
        CodegenOpKind.Ceil => $"{d.Ceil}(v{node.Inputs[0]})",
        CodegenOpKind.Round => $"{d.Round}(v{node.Inputs[0]})",
        CodegenOpKind.ReLU => $"{d.Max}(v{node.Inputs[0]}, {d.FloatZeroLiteral})",
        CodegenOpKind.Sigmoid => $"{d.FloatOneLiteral} / ({d.FloatOneLiteral} + {d.Exp}(-v{node.Inputs[0]}))",
        CodegenOpKind.Max => $"{d.Max}(v{node.Inputs[0]}, v{node.Inputs[1]})",
        CodegenOpKind.Min => $"{d.Min}(v{node.Inputs[0]}, v{node.Inputs[1]})",
        _ => throw new ArgumentException($"FormatOpExpression: unsupported op {node.Op}"),
    };

    internal static string FormatExtendedOpExpression(
        CodegenNode node,
        GpuTargetDialect d,
        string powFunctionName = "pow",
        bool useWgslSelect = false)
    {
        bool useFloatSuffix = d.FloatZeroLiteral.EndsWith("f", StringComparison.Ordinal);
        if (node.Op == CodegenOpKind.Constant)
        {
            double val = node.Attribute is not null ? Convert.ToDouble(node.Attribute, CultureInfo.InvariantCulture) : 0.0;
            return FormatScalarLiteral(val, useFloatSuffix);
        }

        if (CanEmitPointwiseNode(node.Op))
        {
            return FormatOpExpression(node, d);
        }

        string a = $"v{node.Inputs[0]}";
        string b = node.Inputs.Length > 1 ? $"v{node.Inputs[1]}" : d.FloatZeroLiteral;
        string zero = d.FloatZeroLiteral;
        string one = d.FloatOneLiteral;

        switch (node.Op)
        {
            case CodegenOpKind.Pow:
                return $"{powFunctionName}({a}, {b})";
            case CodegenOpKind.Reciprocal:
                return $"{one} / {a}";
            case CodegenOpKind.Rsqrt:
                return $"{one} / {d.Sqrt}({a})";
            case CodegenOpKind.Swish:
                return $"{a} / ({one} + {d.Exp}(-{a}))";
            case CodegenOpKind.GELU:
            {
                string half = FormatScalarLiteral(0.5, useFloatSuffix);
                string k0 = FormatScalarLiteral(0.7978845608, useFloatSuffix);
                string k1 = FormatScalarLiteral(0.044715, useFloatSuffix);
                return $"{half} * {a} * ({one} + {d.Tanh}({k0} * ({a} + {k1} * {a} * {a} * {a})))";
            }
            case CodegenOpKind.LeakyReLU:
            {
                double slope = node.Attribute is not null ? Convert.ToDouble(node.Attribute, CultureInfo.InvariantCulture) : 0.01;
                string sLit = FormatScalarLiteral(slope, useFloatSuffix);
                return FormatSelect($"{a} > {zero}", a, $"({sLit} * {a})", useWgslSelect);
            }
            case CodegenOpKind.ELU:
            {
                double alpha = node.Attribute is not null ? Convert.ToDouble(node.Attribute, CultureInfo.InvariantCulture) : 1.0;
                string aLit = FormatScalarLiteral(alpha, useFloatSuffix);
                return FormatSelect($"{a} > {zero}", a, $"({aLit} * ({d.Exp}({a}) - {one}))", useWgslSelect);
            }
            case CodegenOpKind.SoftPlus:
            {
                string twenty = FormatScalarLiteral(20.0, useFloatSuffix);
                return FormatSelect($"{a} > {twenty}", a, $"{d.Log}({one} + {d.Exp}({a}))", useWgslSelect);
            }
            case CodegenOpKind.HardSwish:
            {
                string three = FormatScalarLiteral(3.0, useFloatSuffix);
                string six = FormatScalarLiteral(6.0, useFloatSuffix);
                string invSix = FormatScalarLiteral(1.0 / 6.0, useFloatSuffix);
                return $"{a} * {d.Min}({d.Max}({a} + {three}, {zero}), {six}) * {invSix}";
            }
            default:
                throw new ArgumentException($"FormatExtendedOpExpression: unsupported op {node.Op}");
        }
    }

    private static string FormatSelect(string condition, string whenTrue, string whenFalse, bool useWgslSelect)
        => useWgslSelect
            ? $"select({whenFalse}, {whenTrue}, {condition})"
            : $"({condition} ? {whenTrue} : {whenFalse})";

    private static string FormatScalarLiteral(double value, bool useFloatSuffix)
    {
        string s = useFloatSuffix
            ? ((float)value).ToString("R", CultureInfo.InvariantCulture)
            : value.ToString("R", CultureInfo.InvariantCulture);
        if (s.IndexOf('.') < 0 && s.IndexOf('e') < 0 && s.IndexOf('E') < 0)
        {
            s += ".0";
        }
        return useFloatSuffix ? s + "f" : s;
    }

    /// <summary>
    /// Element count implied by the graph's primary output node.
    /// </summary>
    public static int GetElementCount(CodegenGraph graph)
    {
        if (graph is null) throw new ArgumentNullException(nameof(graph));
        if (graph.Nodes.Count == 0) throw new InvalidOperationException("Graph is empty.");
        var refShape = graph.OutputNodes.Count > 0
            ? graph.Nodes[graph.OutputNodes[0]].Shape
            : graph.Nodes[0].Shape;
        if (!TryGetElementCount(refShape, out long c, out string? reason))
            throw new InvalidOperationException(reason);
        if (c > int.MaxValue) throw new InvalidOperationException($"Element count {c} exceeds int.MaxValue.");
        return (int)c;
    }

    /// <summary>
    /// Enforces that a source-kernel launch covers the exact output extent emitted from the graph.
    /// </summary>
    internal static void ValidateLaunchElementCount(GpuSourceKernel kernel, int elementCount)
    {
        if (kernel is null) throw new ArgumentNullException(nameof(kernel));
        if (elementCount <= 0) throw new ArgumentOutOfRangeException(nameof(elementCount));
        int emittedElementCount = GetElementCount(kernel.Graph);
        if (elementCount != emittedElementCount)
        {
            throw new ArgumentException(
                $"Launch element count {elementCount} does not match emitted extent {emittedElementCount}.",
                nameof(elementCount));
        }
    }

    private static bool TryGetElementCount(
        IReadOnlyList<int> shape,
        out long elementCount,
        out string? reason)
    {
        elementCount = 1;
        for (int i = 0; i < shape.Count; i++)
        {
            int dimension = shape[i];
            if (dimension <= 0)
            {
                reason = $"GPU pointwise emission requires positive dimensions; found {dimension}.";
                return false;
            }

            try
            {
                elementCount = checked(elementCount * dimension);
            }
            catch (OverflowException)
            {
                reason = "GPU pointwise element count exceeds Int64 capacity.";
                return false;
            }
        }

        reason = null;
        return true;
    }
}

/// <summary>
/// Kernel returned by Phase C source-emitting emitters — carries
/// the emitted source plus the dialect's kernel entry point name.
/// Execution is intentionally owned by each backend because compilation, native artifact
/// caching, queues, and buffers are backend-specific. Every supported GPU backend exposes that
/// lifecycle through <see cref="INativeGpuCodegenExecutor"/>. Direct array execution remains
/// unsupported.
/// </summary>
public sealed class GpuSourceKernel : CodegenKernel
{
    /// <summary>The generated source as a string.</summary>
    public string Source { get; }

    /// <summary>Entry-point function name within <see cref="Source"/>.</summary>
    public string EntryPoint { get; }

    /// <summary>
    /// Workgroup width embedded in the source language, or null when the backend selects it at launch.
    /// </summary>
    public int? DeclaredWorkgroupSize { get; }

    private readonly int[]? _inputRequiredElements;

    internal GpuSourceKernel(
        CodegenGraph graph,
        CodegenElementType dtype,
        CodegenTarget target,
        string source,
        string entryPoint,
        int? declaredWorkgroupSize = null,
        int[]? inputRequiredElements = null)
        : base(dtype, graph, target)
    {
        if (declaredWorkgroupSize.HasValue && declaredWorkgroupSize.Value <= 0)
            throw new ArgumentOutOfRangeException(nameof(declaredWorkgroupSize));
        Source = source;
        EntryPoint = entryPoint;
        DeclaredWorkgroupSize = declaredWorkgroupSize;
        _inputRequiredElements = inputRequiredElements;
    }

    /// <summary>
    /// Returns the minimum required element count for bound input port <paramref name="inputIndex"/>
    /// (supporting trailing-1D broadcast inputs alongside full-extent inputs).
    /// </summary>
    internal int GetRequiredInputElements(int inputIndex, int defaultElementCount)
    {
        if (_inputRequiredElements is not null
            && (uint)inputIndex < (uint)_inputRequiredElements.Length)
        {
            return _inputRequiredElements[inputIndex];
        }
        return defaultElementCount;
    }

    /// <inheritdoc/>
    public override void Execute<T>(T[][] inputs, T[][] outputs)
        => throw new NotSupportedException(
            $"{Target} source kernels require their native GPU backend and device buffers. "
          + "Use the matching backend execution API, or switch to CodegenTarget.CpuDotNetJit "
          + "for direct managed-array execution.");
}
