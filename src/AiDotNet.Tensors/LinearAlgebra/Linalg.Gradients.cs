using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.Linq;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Tensors.LinearAlgebra;

// How the methods here take part in training. One without a gradient is still recorded on the tape, with a backward that
// throws, so that a parameter behind it cannot silently stay untrained.
public static partial class Linalg
{
    private static Tensor<T> WithoutGradient<T>(string method, Tensor<T> result, params Tensor<T>[] inputs)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        NoteOutsideTrace(method, result, inputs);
        if (DifferentiableOps.IsRecording<T>())
            DifferentiableOps.RecordIfActive(method, result, inputs, LinalgBackward.NoGradient(method, GradientTape<T>.Current));
        return result;
    }

    private static (Tensor<T>, Tensor<T>) WithoutGradient<T>(
        string method, (Tensor<T> First, Tensor<T> Second) results, params Tensor<T>[] inputs)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => (WithoutGradient(method, results.First, inputs), WithoutGradient(method, results.Second, inputs));

    private static (Tensor<T>, Tensor<T>, Tensor<T>) WithoutGradient<T>(
        string method, (Tensor<T> First, Tensor<T> Second, Tensor<T> Third) results, params Tensor<T>[] inputs)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => (WithoutGradient(method, results.First, inputs), WithoutGradient(method, results.Second, inputs),
            WithoutGradient(method, results.Third, inputs));

    private static (Tensor<T>, Tensor<int>) WithoutGradient<T>(
        string method, (Tensor<T> First, Tensor<int> Second) results, params Tensor<T>[] inputs)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => (WithoutGradient(method, results.First, inputs), results.Second);

    private static (Tensor<T>, Tensor<T>, Tensor<int>, Tensor<T>) WithoutGradient<T>(
        string method, (Tensor<T> First, Tensor<T> Second, Tensor<int> Third, Tensor<T> Fourth) results, params Tensor<T>[] inputs)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => (WithoutGradient(method, results.First, inputs), WithoutGradient(method, results.Second, inputs), results.Third,
            WithoutGradient(method, results.Fourth, inputs));

    // For a method whose gradient does not exist for every input, and which has no second derivative.
    private static void RecordWhereItExists<T>(
        string method, Tensor<T> result, Tensor<T> input, BackwardFunction<T> backward, params object[] saved)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => RecordWhereItExists(method, result, new[] { input }, backward, saved);

    private static void RecordWhereItExists<T>(
        string method, Tensor<T> result, Tensor<T>[] inputs, BackwardFunction<T> backward, params object[] saved)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        NoteOutsideTrace(method, result, inputs);
        if (DifferentiableOps.IsRecording<T>())
            DifferentiableOps.RecordIfActive(
                method, result, inputs, LinalgBackward.WhereItExists(method, GradientTape<T>.Current, backward), saved);
    }

    private static Tensor<T> WithGradient<T>(string method, Tensor<T> result, BackwardFunction<T> backward, params Tensor<T>[] inputs)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        RecordWhereItExists(method, result, inputs, backward);
        return result;
    }

    // Compiling a step that trains through this result throws: the method has no gradient, or the engine recorded no node.
    private static void NoteOutsideTrace<T>(string method, Tensor<T> result, params Tensor<T>[] inputs)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (GraphMode.Current is { IsProbe: false } trace) trace.NoteUntracedResult(method, result, inputs);
    }

    // While a step is traced, an operand may still wait to be computed, and the code here reads its storage directly.
    [return: NotNullIfNotNull(nameof(operand))]
    private static Tensor<T>? Computed<T>(Tensor<T>? operand)
    {
        operand?.RealizeLazySource();
        return operand;
    }

    [return: NotNullIfNotNull(nameof(operands))]
    private static IReadOnlyList<Tensor<T>>? Computed<T>(IReadOnlyList<Tensor<T>>? operands)
    {
        for (int i = 0; i < operands?.Count; i++) Computed(operands[i]);
        return operands;
    }

    private static Tensor<T>[] ToArray<T>(IReadOnlyList<Tensor<T>> tensors) => tensors.ToArray();
}
