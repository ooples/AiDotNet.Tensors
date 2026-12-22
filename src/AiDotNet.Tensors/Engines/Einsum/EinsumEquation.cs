using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Text;

namespace AiDotNet.Tensors.Engines.Einsum;

/// <summary>
/// Parsed einsum equation: per-operand labels + output labels.
/// </summary>
/// <remarks>
/// <para>
/// Einsum notation is a compact way to describe tensor contractions and
/// reshapes. Every axis in every operand gets a single-letter label
/// (<c>a</c>-<c>z</c>, <c>A</c>-<c>Z</c>); repeated labels between operands
/// are summed, labels that appear in the output are kept, labels that appear
/// only on the input side are summed out.
/// </para>
/// <para>The parser accepts three forms:</para>
/// <list type="bullet">
///   <item><description><c>"ij,jk-&gt;ik"</c> — explicit output.</description></item>
///   <item><description><c>"ij,jk"</c> — implicit output; labels that appear
///     exactly once across all operands are included, sorted alphabetically.</description></item>
///   <item><description><c>"...ij,...jk-&gt;...ik"</c> — ellipsis (<c>...</c>)
///     stands in for zero or more leading batch dims. Each operand may contain
///     at most one <c>...</c>.</description></item>
/// </list>
/// <para>
/// This class performs syntactic parsing only. Dimension agreement (same
/// label ⇒ same size) is validated later, once operand shapes are bound.
/// </para>
/// </remarks>
public sealed class EinsumEquation
{
    /// <summary>Per-operand label lists (one entry per operand).</summary>
    public IReadOnlyList<OperandLabels> Operands { get; }

    /// <summary>Output labels.</summary>
    public OperandLabels Output { get; }

    /// <summary>True if the equation contained <c>-&gt;</c>.</summary>
    public bool HasExplicitOutput { get; }

    /// <summary>True if any operand or the output contains <c>...</c>.</summary>
    public bool HasEllipsis { get; }

    /// <summary>Union of every label appearing anywhere in the equation.</summary>
    /// <remarks>
    /// Backed by a <see cref="HashSet{T}"/>; LINQ <c>.Contains</c> takes the
    /// <see cref="ICollection{T}"/> fast path, so lookup is O(1) despite the
    /// <see cref="IReadOnlyCollection{T}"/> surface (we need a net471-compatible
    /// type — <c>IReadOnlySet&lt;T&gt;</c> was added in .NET 5).
    /// </remarks>
    public IReadOnlyCollection<char> AllLabels { get; }

    /// <summary>
    /// Labels that appear on the input side but not on the output side
    /// (i.e. labels that get summed over).
    /// </summary>
    public IReadOnlyCollection<char> ContractionLabels { get; }

    /// <summary>The original equation string the parser was given.</summary>
    public string Source { get; }

    private EinsumEquation(
        string source,
        IReadOnlyList<OperandLabels> operands,
        OperandLabels output,
        bool hasExplicitOutput,
        bool hasEllipsis,
        IReadOnlyCollection<char> allLabels,
        IReadOnlyCollection<char> contractionLabels)
    {
        Source = source;
        Operands = operands;
        Output = output;
        HasExplicitOutput = hasExplicitOutput;
        HasEllipsis = hasEllipsis;
        AllLabels = allLabels;
        ContractionLabels = contractionLabels;
    }

    private const int MaxParseCacheEntries = 2048;
    private static readonly ConcurrentDictionary<string, EinsumEquation> s_parseCache = new(StringComparer.Ordinal);

    /// <summary>
    /// Parses an einsum equation string. Throws
    /// <see cref="EinsumSyntaxException"/> on malformed input with the
    /// character position of the offending token.
    /// </summary>
    public static EinsumEquation Parse(string equation)
    {
        if (equation is null) throw new ArgumentNullException(nameof(equation));

        if (s_parseCache.TryGetValue(equation, out var cached))
            return cached;

        var parsed = ParseUncached(equation);
        if (s_parseCache.Count < MaxParseCacheEntries)
            s_parseCache.TryAdd(equation, parsed);
        return parsed;
    }

    private static EinsumEquation ParseUncached(string equation)
    {
        // Fast check for whitespace: most equations have none, avoiding StringBuilder + int[] positionMap.
        bool hasWhitespace = false;
        for (int i = 0; i < equation.Length; i++)
        {
            if (char.IsWhiteSpace(equation[i])) { hasWhitespace = true; break; }
        }

        string stripped;
        int[]? positionMap;
        if (hasWhitespace)
        {
            (stripped, positionMap) = StripWhitespace(equation);
        }
        else
        {
            stripped = equation;
            positionMap = null;
        }

        if (stripped.Length == 0)
            throw new EinsumSyntaxException(equation, 0, "equation is empty");

        // Locate "->" (at most one occurrence).
        int arrow = IndexOfArrow(stripped, positionMap, equation);
        bool hasExplicit = arrow >= 0;

        int inputSideLen = hasExplicit ? arrow : stripped.Length;
        int outputSideStart = hasExplicit ? arrow + 2 : stripped.Length;
        int outputSideLen = hasExplicit ? stripped.Length - outputSideStart : 0;

        // Count operands up front to pre-size the list.
        int operandCount = 1;
        for (int i = 0; i < inputSideLen; i++)
            if (stripped[i] == ',') operandCount++;

        var operands = new List<OperandLabels>(operandCount);
        bool hasEllipsis = false;
        ulong allLabelsMask = 0UL;
        var allLabels = new HashSet<char>();
        int cursor = 0;
        int operandIndex = 0;
        while (cursor <= inputSideLen)
        {
            int comma = stripped.IndexOf(',', cursor, inputSideLen - cursor);
            int end = comma < 0 ? inputSideLen : comma;
            var labels = ParseOperandSlice(
                stripped,
                cursor,
                end - cursor,
                positionMap,
                equation,
                cursor,
                operandIndex,
                isOutput: false);
            operands.Add(labels);
            if (labels.HasEllipsis) hasEllipsis = true;
            var labelList = labels.Labels;
            for (int li = 0; li < labelList.Count; li++)
            {
                char c = labelList[li];
                ulong bit = 1UL << LabelBit(c);
                if ((allLabelsMask & bit) == 0UL)
                {
                    allLabelsMask |= bit;
                    allLabels.Add(c);
                }
            }

            operandIndex++;
            if (comma < 0) break;
            cursor = comma + 1;
        }

        if (operands.Count == 0)
            throw new EinsumSyntaxException(equation, 0, "equation has no operands");

        // Parse / infer output.
        OperandLabels output;
        ulong outputMask = 0UL;
        if (hasExplicit)
        {
            output = ParseOperandSlice(
                stripped,
                outputSideStart,
                outputSideLen,
                positionMap,
                equation,
                outputSideStart,
                operandIndex: -1,
                isOutput: true);

            var outLabels = output.Labels;
            for (int i = 0; i < outLabels.Count; i++)
            {
                char c = outLabels[i];
                ulong bit = 1UL << LabelBit(c);
                if ((allLabelsMask & bit) == 0UL)
                    throw new EinsumSyntaxException(
                        equation,
                        FindOutputLabelPosition(positionMap, outputSideStart, stripped, outputSideStart, outputSideLen, c),
                        $"output label '{c}' does not appear in any operand");

                if ((outputMask & bit) != 0UL)
                {
                    int labelOffset = FindNthLabelPosition(stripped, outputSideStart, outputSideLen, i);
                    throw new EinsumSyntaxException(
                        equation,
                        MapPosition(positionMap, outputSideStart + labelOffset),
                        $"output label '{c}' appears more than once");
                }
                outputMask |= bit;
            }

            if (output.HasEllipsis && !hasEllipsis)
                throw new EinsumSyntaxException(
                    equation,
                    FindEllipsisPosition(positionMap, outputSideStart, stripped, outputSideStart, outputSideLen),
                    "output contains '...' but no operand does");
        }
        else
        {
            output = InferImplicitOutput(operands, hasEllipsis);
            var outLabels = output.Labels;
            for (int i = 0; i < outLabels.Count; i++)
                outputMask |= 1UL << LabelBit(outLabels[i]);
        }

        // Contraction labels = (union of operand labels) \ (output labels).
        var contractionLabels = new HashSet<char>();
        ulong contractedMask = allLabelsMask & ~outputMask;
        if (contractedMask != 0UL)
        {
            foreach (var c in allLabels)
            {
                if ((outputMask & (1UL << LabelBit(c))) == 0UL)
                    contractionLabels.Add(c);
            }
        }

        return new EinsumEquation(
            source: equation,
            operands: operands,
            output: output,
            hasExplicitOutput: hasExplicit,
            hasEllipsis: hasEllipsis,
            allLabels: allLabels,
            contractionLabels: contractionLabels);
    }

    private static int LabelBit(char c)
        => c >= 'a' ? (c - 'a') : (26 + (c - 'A'));

    private static OperandLabels ParseOperandSlice(
        string stripped,
        int start,
        int length,
        int[]? positionMap,
        string original,
        int baseOffset,
        int operandIndex,
        bool isOutput)
    {
        var labels = new List<char>(length);
        int ellipsisPos = -1;
        int countBefore = 0;
        int countAfter = 0;

        int i = 0;
        while (i < length)
        {
            char c = stripped[start + i];
            if (c == '.')
            {
                // Must be exactly three consecutive dots.
                if (i + 2 >= length || stripped[start + i + 1] != '.' || stripped[start + i + 2] != '.')
                    throw new EinsumSyntaxException(
                        original,
                        MapPosition(positionMap, baseOffset + i),
                        "lone '.' is not allowed; use '...' for ellipsis");

                if (ellipsisPos >= 0)
                    throw new EinsumSyntaxException(
                        original,
                        MapPosition(positionMap, baseOffset + i),
                        isOutput
                            ? "output contains more than one '...'"
                            : $"operand {operandIndex} contains more than one '...'");

                ellipsisPos = labels.Count;
                countBefore = labels.Count;
                i += 3;
                continue;
            }

            if (!IsLabelChar(c))
                throw new EinsumSyntaxException(
                    original,
                    MapPosition(positionMap, baseOffset + i),
                    $"invalid character '{c}'; einsum labels must be ASCII letters");

            labels.Add(c);
            i++;
        }

        if (ellipsisPos >= 0)
        {
            countAfter = labels.Count - ellipsisPos;
        }
        else
        {
            countBefore = labels.Count;
        }

        return new OperandLabels(labels, ellipsisPos, countBefore, countAfter);
    }

    private static OperandLabels InferImplicitOutput(
        IReadOnlyList<OperandLabels> operands,
        bool hasEllipsis)
    {
        // ASCII letters 'A'-'Z' (65..90) and 'a'-'z' (97..122): count in a stackalloc array
        // and emit in ascending ASCII order (matches OrderBy(c => c)) with zero Dictionary/LINQ allocs.
        Span<int> counts = stackalloc int[128];
        for (int oi = 0; oi < operands.Count; oi++)
        {
            var labels = operands[oi].Labels;
            for (int li = 0; li < labels.Count; li++)
                counts[labels[li]]++;
        }

        var outputLabels = new List<char>();
        for (int c = 'A'; c <= 'Z'; c++)
            if (counts[c] == 1) outputLabels.Add((char)c);
        for (int c = 'a'; c <= 'z'; c++)
            if (counts[c] == 1) outputLabels.Add((char)c);

        if (hasEllipsis)
        {
            return new OperandLabels(
                labels: outputLabels,
                ellipsisPosition: 0,
                countBefore: 0,
                countAfter: outputLabels.Count);
        }

        return new OperandLabels(
            labels: outputLabels,
            ellipsisPosition: -1,
            countBefore: outputLabels.Count,
            countAfter: 0);
    }

    private static (string stripped, int[] positionMap) StripWhitespace(string equation)
    {
        var sb = new StringBuilder(equation.Length);
        var map = new int[equation.Length];
        int j = 0;
        for (int i = 0; i < equation.Length; i++)
        {
            char c = equation[i];
            if (char.IsWhiteSpace(c)) continue;
            sb.Append(c);
            map[j++] = i;
        }
        // Truncate map to actual length used.
        if (j != map.Length)
        {
            var trimmed = new int[j];
            Array.Copy(map, trimmed, j);
            map = trimmed;
        }
        return (sb.ToString(), map);
    }

    private static int MapPosition(int[]? positionMap, int strippedIndex)
    {
        if (strippedIndex < 0) return 0;
        if (positionMap is null) return strippedIndex;
        if (strippedIndex >= positionMap.Length)
            return positionMap.Length == 0 ? 0 : positionMap[positionMap.Length - 1] + 1;
        return positionMap[strippedIndex];
    }

    private static int IndexOfArrow(string stripped, int[]? positionMap, string original)
    {
        int first = stripped.IndexOf("->", StringComparison.Ordinal);
        if (first < 0) return -1;
        int second = stripped.IndexOf("->", first + 2, StringComparison.Ordinal);
        if (second >= 0)
            throw new EinsumSyntaxException(
                original,
                MapPosition(positionMap, second),
                "einsum equation contains more than one '->'");
        return first;
    }

    private static int FindOutputLabelPosition(
        int[]? positionMap,
        int outputSideOffset,
        string stripped,
        int start,
        int length,
        char label)
    {
        int i = 0;
        while (i < length)
        {
            if (i + 2 < length
                && stripped[start + i] == '.'
                && stripped[start + i + 1] == '.'
                && stripped[start + i + 2] == '.')
            {
                i += 3;
                continue;
            }
            if (stripped[start + i] == label)
                return MapPosition(positionMap, outputSideOffset + i);
            i++;
        }
        return MapPosition(positionMap, outputSideOffset);
    }

    private static int FindNthLabelPosition(string stripped, int start, int length, int n)
    {
        int labelCount = 0;
        int i = 0;
        while (i < length)
        {
            if (i + 2 < length
                && stripped[start + i] == '.'
                && stripped[start + i + 1] == '.'
                && stripped[start + i + 2] == '.')
            {
                i += 3;
                continue;
            }
            if (labelCount == n) return i;
            labelCount++;
            i++;
        }
        return length;
    }

    private static int FindEllipsisPosition(
        int[]? positionMap,
        int outputSideOffset,
        string stripped,
        int start,
        int length)
    {
        int idx = stripped.IndexOf("...", start, length, StringComparison.Ordinal);
        if (idx < 0) return 0;
        return MapPosition(positionMap, outputSideOffset + (idx - start));
    }

    private static bool IsLabelChar(char c)
        => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

/// <summary>
/// Labels for one operand (or the output) of an einsum equation.
/// </summary>
public sealed class OperandLabels
{
    /// <summary>Sequence of non-ellipsis labels, in original order.</summary>
    public IReadOnlyList<char> Labels { get; }

    /// <summary>
    /// Position of the ellipsis in the label sequence, or <c>-1</c> if there
    /// is no ellipsis. If non-negative, the ellipsis "sits between"
    /// <c>Labels[EllipsisPosition - 1]</c> and <c>Labels[EllipsisPosition]</c>
    /// (or at the start/end for boundary positions).
    /// </summary>
    public int EllipsisPosition { get; }

    /// <summary>True if this operand contains <c>...</c>.</summary>
    public bool HasEllipsis => EllipsisPosition >= 0;

    /// <summary>Number of explicit labels that appear before the ellipsis.</summary>
    public int CountBeforeEllipsis { get; }

    /// <summary>Number of explicit labels that appear after the ellipsis.</summary>
    public int CountAfterEllipsis { get; }

    internal OperandLabels(
        IReadOnlyList<char> labels,
        int ellipsisPosition,
        int countBefore,
        int countAfter)
    {
        Labels = labels;
        EllipsisPosition = ellipsisPosition;
        CountBeforeEllipsis = countBefore;
        CountAfterEllipsis = countAfter;
    }

    /// <summary>
    /// Minimum number of dims an operand must have to satisfy these labels.
    /// When the operand has an ellipsis, the operand may have strictly more
    /// dims (the extra dims are the "batch" dims represented by <c>...</c>).
    /// </summary>
    public int MinimumRank => CountBeforeEllipsis + CountAfterEllipsis;

    /// <inheritdoc/>
    public override string ToString()
    {
        if (!HasEllipsis) return new string(Labels.ToArray());
        var sb = new StringBuilder(Labels.Count + 3);
        for (int i = 0; i < EllipsisPosition; i++) sb.Append(Labels[i]);
        sb.Append("...");
        for (int i = EllipsisPosition; i < Labels.Count; i++) sb.Append(Labels[i]);
        return sb.ToString();
    }
}

/// <summary>
/// Thrown when an einsum equation string is syntactically malformed.
/// The <see cref="Position"/> is the 0-based character offset in the original
/// equation at which the error was detected.
/// </summary>
public sealed class EinsumSyntaxException : ArgumentException
{
    /// <summary>The original equation string.</summary>
    public string Equation { get; }

    /// <summary>0-based character position in <see cref="Equation"/>.</summary>
    public int Position { get; }

    /// <summary>Constructs a parse error.</summary>
    public EinsumSyntaxException(string equation, int position, string reason)
        : base(BuildMessage(equation, position, reason))
    {
        Equation = equation;
        Position = position;
    }

    private static string BuildMessage(string equation, int position, string reason)
    {
        // ASCII caret line under the offending column.
        var sb = new StringBuilder();
        sb.Append("Einsum equation syntax error at column ");
        sb.Append(position + 1);
        sb.Append(": ");
        sb.AppendLine(reason);
        sb.Append("    ");
        sb.AppendLine(equation);
        sb.Append("    ");
        if (position > 0) sb.Append(' ', position);
        sb.Append('^');
        return sb.ToString();
    }
}
