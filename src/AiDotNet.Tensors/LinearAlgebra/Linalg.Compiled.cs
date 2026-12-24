using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Tensors.LinearAlgebra;

// While a step is traced for compilation, each method here becomes one node of the plan: every step computes it again, and
// its backward pass is the one of the GradientTape. A method with several results is one node as well, whose output holds
// them one after the other, so that they are factored once per step.
public static partial class Linalg
{
    private static bool Traced<T>(
        string method, Func<IEngine, Tensor<T>> call, [NotNullWhen(true)] out Tensor<T>? result, params Tensor<T>[] inputs)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        result = null;
        return AiDotNetEngine.Current.TryGet<CpuEngine>(out var engine)
            && engine.TryRecordCompiledOp(method, inputs, call, out result, inInferenceTrace: true);
    }

    private static bool TracedWithInfo<T>(
        string method, Func<IEngine, (Tensor<T>, Tensor<int>)> call, [NotNullWhen(true)] out Tensor<T>? result,
        [NotNullWhen(true)] out Tensor<int>? info, params Tensor<T>[] inputs)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => TracedWithInfo(method, call, out result, out info, null, inputs);

    private static bool TracedWithInfo<T>(
        string method, Func<IEngine, (Tensor<T>, Tensor<int>)> call, [NotNullWhen(true)] out Tensor<T>? result,
        [NotNullWhen(true)] out Tensor<int>? info, BackwardFunction<T>? backward, Tensor<T>[] inputs)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        result = null;
        info = null;
        return AiDotNetEngine.Current.TryGet<CpuEngine>(out var engine)
            && engine.TryRecordCompiledOp(
                method, inputs, call, (e, fresh, held) => DirectGpuTensorEngine.CopyResultInto(e, fresh, held),
                out result, out info, backward, inInferenceTrace: true)
            && info is not null;
    }

    // Without a gradient the node is only for constants; compiling a step that trains through it throws.
    private static bool TracedWithoutGradient<T>(
        string method, Func<IEngine, Tensor<T>> call, [NotNullWhen(true)] out Tensor<T>? result, params Tensor<T>[] inputs)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        using (new NoGradScope<T>())
            if (!Traced(method, call, out result, inputs)) return false;
        // The forward node replays. Only the caller's gradient request can make this path invalid.
        if (!NoGradScope<T>.IsSuppressed) NoteOutsideTrace(method, result, inputs);
        return true;
    }

    private static bool TracedWithInfoWithoutGradient<T>(
        string method, Func<IEngine, (Tensor<T>, Tensor<int>)> call, [NotNullWhen(true)] out Tensor<T>? result,
        [NotNullWhen(true)] out Tensor<int>? info, params Tensor<T>[] inputs)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        using (new NoGradScope<T>())
            if (!TracedWithInfo(method, call, out result, out info, inputs)) return false;
        if (!NoGradScope<T>.IsSuppressed) NoteOutsideTrace(method, result, inputs);
        return true;
    }

    // Only the right side has a gradient.
    private static Tensor<T>? TracedLdlSolve<T>(Tensor<T> ld, Tensor<int> pivots, Tensor<T> b, bool upper)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // The plan's other writers hold references to the original gradient buffer.
        // Accumulate into that buffer so each replay starts with a fresh gradient.
        BackwardFunction<T> backward = (gradOutput, inputs, _, _, engine, grads) =>
            DifferentiableOps.AccumulateGrad(grads, inputs[1], LdlSolveCore(inputs[0], pivots, gradOutput, upper), engine);
        if (!TracedWithInfo(
                "Linalg.LdlSolve", _ => (LdlSolve(ld, pivots, b, upper), new Tensor<int>(new[] { 1 })), out var result, out var _,
                backward, new[] { ld, b }))
            return null;
        // RecordMaterializedVariadic drops the backward via GradientEdge in a no-grad scope.
        if (!NoGradScope<T>.IsSuppressed) NoteOutsideTrace("Linalg.LdlSolve", result, ld);
        return result;
    }

    private static Tensor<T> Packed<T>(IEngine engine, params Tensor<T>[] parts)
    {
        var filled = parts.Where(part => part.Length > 0).Select(part => engine.Reshape(part, new[] { part.Length })).ToArray();
        return filled.Length == 0 ? new Tensor<T>(new[] { 0 }) : engine.TensorConcatenate(filled);
    }

    // The part of a packed result at the offset, which moves past it.
    private static Tensor<T> Next<T>(Tensor<T> packed, ref int offset, int[] shape)
    {
        int size = Size(shape);
        if (size == 0) return new Tensor<T>(shape);
        var engine = AiDotNetEngine.Current;
        var part = engine.Reshape(engine.TensorSlice(packed, new[] { offset }, new[] { size }), shape);
        offset += size;
        return part;
    }

    private static int Size(int[] shape) => shape.Aggregate(1, (x, y) => x * y);

    // The batch dimensions of matrices, followed by others.
    private static int[] Like<T>(Tensor<T> matrices, params int[] last) => matrices._shape.Take(matrices.Rank - 2).Concat(last).ToArray();
}
