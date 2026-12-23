using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;

namespace AiDotNet.Tensors.Engines.Export;

/// <summary>What a value in a <see cref="TensorProgram"/> is.</summary>
public enum ProgramValueRole
{
    /// <summary>A caller-supplied input.</summary>
    Input,
    /// <summary>A tensor captured by the traced function that is not trained (stored in the program).</summary>
    Constant,
    /// <summary>A captured tensor that is trainable: replay exposes it as a parameter leaf.</summary>
    Parameter,
    /// <summary>Produced by a node.</summary>
    Intermediate,
}

/// <summary>A tensor-valued SSA value of a program.</summary>
public sealed class ProgramValue
{
    internal ProgramValue(int id, ProgramValueRole role, string elementType, int[] shape, string container)
    {
        Id = id;
        Role = role;
        ElementType = elementType;
        Shape = shape;
        Container = container;
    }

    /// <summary>The value id; ids are dense and in definition order.</summary>
    public int Id { get; }

    /// <summary>Input, constant, parameter or intermediate.</summary>
    public ProgramValueRole Role { get; }

    /// <summary>
    /// The element type: <c>$T</c> for the program's element type (so it follows the replay type), or a fixed type key
    /// such as <c>int</c>.
    /// </summary>
    public string ElementType { get; }

    /// <summary>The shape seen when tracing. Symbolic dimensions are recorded on <see cref="TensorProgram.InputDimensions"/>.</summary>
    public int[] Shape { get; }

    /// <summary><c>Tensor</c>, <c>Vector</c> or <c>Matrix</c>.</summary>
    public string Container { get; }

    /// <summary>An optional name (parameters and inputs).</summary>
    public string? Name { get; internal set; }

    /// <inheritdoc/>
    public override string ToString() => $"%{Id}";
}

/// <summary>How a node argument is given.</summary>
public enum ProgramArgKind
{
    /// <summary>One program value.</summary>
    Value,
    /// <summary>An ordered list of program values (a tensor array or list).</summary>
    ValueList,
    /// <summary>A literal (primitive, primitive array, enum member name, or scalar stored as double).</summary>
    Literal,
    /// <summary>A literal int or int array that depends on symbolic input dimensions.</summary>
    Symbolic,
    /// <summary>null.</summary>
    Null,
    /// <summary>An <c>out</c> parameter; its value is one of the node's outputs.</summary>
    Out,
}

/// <summary>A linear function of one symbolic input dimension: <c>Scale * s + Offset</c>, or <c>-1</c> sentinel kept as a literal.</summary>
public readonly struct SymbolicInt : IEquatable<SymbolicInt>
{
    /// <summary>Creates a symbolic int.</summary>
    public SymbolicInt(int symbol, long scale, long offset)
    {
        Symbol = symbol;
        Scale = scale;
        Offset = offset;
    }

    /// <summary>Index into <see cref="TensorProgram.Symbols"/>, or -1 for a constant.</summary>
    public int Symbol { get; }

    /// <summary>Multiplier of the symbol.</summary>
    public long Scale { get; }

    /// <summary>Constant term.</summary>
    public long Offset { get; }

    /// <summary>Evaluates against the bound symbol values.</summary>
    public long Evaluate(IReadOnlyList<long> symbols) => Symbol < 0 ? Offset : checked(Scale * symbols[Symbol] + Offset);

    /// <summary>
    /// The value modulo 2^64: a wide argument is fitted in wrapping 64-bit arithmetic (a ulong seed above
    /// <see cref="long.MaxValue"/> is a negative long), so it is evaluated the same way to reproduce the recorded bits.
    /// </summary>
    internal long EvaluateWrapping(IReadOnlyList<long> symbols) => Symbol < 0 ? Offset : unchecked(Scale * symbols[Symbol] + Offset);

    /// <inheritdoc/>
    public bool Equals(SymbolicInt other) => Symbol == other.Symbol && Scale == other.Scale && Offset == other.Offset;

    /// <inheritdoc/>
    public override bool Equals(object? obj) => obj is SymbolicInt s && Equals(s);

    /// <inheritdoc/>
    public override int GetHashCode() => (Symbol * 397) ^ Scale.GetHashCode() ^ (Offset.GetHashCode() * 31);

    /// <inheritdoc/>
    public override string ToString() =>
        Symbol < 0 ? Offset.ToString(CultureInfo.InvariantCulture)
        : (Scale == 1 ? "" : Scale.ToString(CultureInfo.InvariantCulture) + "*") + "s" + Symbol
          + (Offset == 0 ? "" : (Offset > 0 ? "+" : "") + Offset.ToString(CultureInfo.InvariantCulture));
}

/// <summary>One argument of a node, bound to an IEngine parameter by name.</summary>
public sealed class ProgramArg
{
    internal ProgramArg(string name, ProgramArgKind kind, int[]? values = null, object? literal = null, SymbolicInt[]? symbolic = null, bool symbolicIsArray = false, bool symbolicIsWide = false)
    {
        Name = name;
        Kind = kind;
        Values = values ?? Array.Empty<int>();
        Literal = literal;
        Symbolic = symbolic;
        SymbolicIsArray = symbolicIsArray;
        SymbolicIsWide = symbolicIsWide;
    }

    /// <summary>The IEngine parameter name.</summary>
    public string Name { get; }

    /// <summary>How the argument is given.</summary>
    public ProgramArgKind Kind { get; }

    /// <summary>The value ids for <see cref="ProgramArgKind.Value"/> (one) and <see cref="ProgramArgKind.ValueList"/>.</summary>
    public IReadOnlyList<int> Values { get; }

    /// <summary>The literal for <see cref="ProgramArgKind.Literal"/>.</summary>
    public object? Literal { get; }

    /// <summary>The symbolic expression(s) for <see cref="ProgramArgKind.Symbolic"/>.</summary>
    public IReadOnlyList<SymbolicInt>? Symbolic { get; }

    /// <summary>Whether a symbolic argument is an int array (true) or a single int (false).</summary>
    public bool SymbolicIsArray { get; }

    /// <summary>
    /// Whether a symbolic argument was traced from a 64-bit literal (a long, a long array, or a ulong such as a dropout
    /// seed). Replay then evaluates it at 64 bits, wrapping like the recorded bits, instead of narrowing it to int.
    /// </summary>
    public bool SymbolicIsWide { get; }

    internal ProgramArg WithSymbolic(SymbolicInt[] symbolic, bool isArray, bool isWide)
        => new(Name, ProgramArgKind.Symbolic, null, null, symbolic, isArray, isWide);
}

/// <summary>One recorded call to a public IEngine method.</summary>
public sealed class ProgramNode
{
    internal ProgramNode(EngineOpDescriptor op, string[] typeArguments, ProgramArg[] args, int[] outputs, int inPlaceInput)
    {
        Op = op;
        TypeArguments = typeArguments;
        Args = args;
        Outputs = outputs;
        InPlaceInput = inPlaceInput;
    }

    /// <summary>The engine op.</summary>
    public EngineOpDescriptor Op { get; }

    /// <summary>The method type arguments: <c>$T</c> or a fixed type key.</summary>
    public IReadOnlyList<string> TypeArguments { get; }

    /// <summary>Arguments, one per IEngine parameter, in declaration order.</summary>
    public IReadOnlyList<ProgramArg> Args { get; }

    /// <summary>The values this node defines (its return value(s), then any out parameters, then the in-place result).</summary>
    public IReadOnlyList<int> Outputs { get; }

    /// <summary>For an in-place op, the value it overwrote (the new version is the last output); otherwise -1.</summary>
    public int InPlaceInput { get; }

    /// <inheritdoc/>
    public override string ToString()
    {
        var sb = new System.Text.StringBuilder(64);
        if (Outputs.Count > 0)
        {
            for (int i = 0; i < Outputs.Count; i++)
            {
                if (i > 0) sb.Append(", ");
                sb.Append('%').Append(Outputs[i]);
            }
            sb.Append(" = ");
        }
        sb.Append(Op.Name);
        if (TypeArguments.Count > 0)
        {
            sb.Append('<');
            for (int i = 0; i < TypeArguments.Count; i++)
            {
                if (i > 0) sb.Append(", ");
                sb.Append(TypeArguments[i]);
            }
            sb.Append('>');
        }
        sb.Append('(');
        for (int i = 0; i < Args.Count; i++)
        {
            if (i > 0) sb.Append(", ");
            AppendArg(sb, Args[i]);
        }
        sb.Append(')');
        return sb.ToString();
    }

    private static void AppendArg(System.Text.StringBuilder sb, ProgramArg a)
    {
        sb.Append(a.Name).Append(": ");
        switch (a.Kind)
        {
            case ProgramArgKind.Value:
                sb.Append('%').Append(a.Values[0]);
                break;
            case ProgramArgKind.ValueList:
                sb.Append('[');
                for (int i = 0; i < a.Values.Count; i++)
                {
                    if (i > 0) sb.Append(", ");
                    sb.Append('%').Append(a.Values[i]);
                }
                sb.Append(']');
                break;
            case ProgramArgKind.Null:
                sb.Append("null");
                break;
            case ProgramArgKind.Out:
                sb.Append("out");
                break;
            case ProgramArgKind.Symbolic:
                var sym = a.Symbolic;
                if (sym is not null)
                {
                    if (a.SymbolicIsArray)
                    {
                        sb.Append('[');
                        for (int i = 0; i < sym.Count; i++)
                        {
                            if (i > 0) sb.Append(", ");
                            sb.Append(sym[i].ToString());
                        }
                        sb.Append(']');
                    }
                    else
                    {
                        sb.Append(sym[0].ToString());
                    }
                }
                break;
            default:
                AppendLiteral(sb, a.Literal);
                break;
        }
    }

    internal static string FormatLiteral(object? v)
    {
        if (v is null) return "null";
        if (v is string s) return "\"" + s + "\"";
        if (v is bool b) return b ? "true" : "false";
        if (v is double d) return d.ToString("R", CultureInfo.InvariantCulture);
        if (v is float f) return f.ToString("R", CultureInfo.InvariantCulture) + "f";
        if (v is long l) return l.ToString(CultureInfo.InvariantCulture) + "L";
        if (v is EnumLiteral e) return e.ToString();
        if (v is Array arr)
        {
            var sb = new System.Text.StringBuilder(arr.Length * 6 + 2);
            AppendArrayLiteral(sb, arr);
            return sb.ToString();
        }
        if (v is IFormattable formattable) return formattable.ToString(null, CultureInfo.InvariantCulture);
        return v.ToString() ?? "";
    }

    private static void AppendLiteral(System.Text.StringBuilder sb, object? v)
    {
        if (v is null) { sb.Append("null"); return; }
        if (v is string s) { sb.Append('"').Append(s).Append('"'); return; }
        if (v is bool b) { sb.Append(b ? "true" : "false"); return; }
        if (v is double d) { sb.Append(d.ToString("R", CultureInfo.InvariantCulture)); return; }
        if (v is float f) { sb.Append(f.ToString("R", CultureInfo.InvariantCulture)).Append('f'); return; }
        if (v is long l) { sb.Append(l.ToString(CultureInfo.InvariantCulture)).Append('L'); return; }
        if (v is EnumLiteral e) { sb.Append('.').Append(e.Member); return; }
        if (v is Array arr) { AppendArrayLiteral(sb, arr); return; }
        if (v is IFormattable formattable) { sb.Append(formattable.ToString(null, CultureInfo.InvariantCulture)); return; }
        sb.Append(v.ToString() ?? "");
    }

    private static void AppendArrayLiteral(System.Text.StringBuilder sb, Array arr)
    {
        sb.Append('[');
        if (arr is int[] intArr)
        {
            for (int i = 0; i < intArr.Length; i++)
            {
                if (i > 0) sb.Append(", ");
                sb.Append(intArr[i].ToString(CultureInfo.InvariantCulture));
            }
        }
        else if (arr is float[] floatArr)
        {
            for (int i = 0; i < floatArr.Length; i++)
            {
                if (i > 0) sb.Append(", ");
                sb.Append(floatArr[i].ToString("R", CultureInfo.InvariantCulture)).Append('f');
            }
        }
        else if (arr is double[] dblArr)
        {
            for (int i = 0; i < dblArr.Length; i++)
            {
                if (i > 0) sb.Append(", ");
                sb.Append(dblArr[i].ToString("R", CultureInfo.InvariantCulture));
            }
        }
        else
        {
            int len = arr.Length;
            for (int i = 0; i < len; i++)
            {
                if (i > 0) sb.Append(", ");
                AppendLiteral(sb, arr.GetValue(i));
            }
        }
        sb.Append(']');
    }
}

/// <summary>An enum argument stored by member name, so a saved program never names a type to load.</summary>
public sealed class EnumLiteral
{
    internal EnumLiteral(string member) => Member = member;

    /// <summary>The enum member name (or its integer value when it has no single name).</summary>
    public string Member { get; }

    /// <inheritdoc/>
    public override string ToString() => "." + Member;
}
