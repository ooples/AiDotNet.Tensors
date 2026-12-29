// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    /// <summary>
    /// Prepares an operand of an operation that returns a host value (a scalar, a bool, a count) rather than a tensor.
    /// A training plan can only replay recorded nodes, so a host value computed while tracing would be frozen into the
    /// plan as a constant; worse, a lazy operand that has not been computed yet would be read as whatever its buffer
    /// held (all-zero gradients, NaN). Training and compatibility traces therefore fail closed, so the caller falls
    /// back to eager execution. An inference trace records the host escape, whether or not the operand is lazy (a plan
    /// input's values change on every replay too), so compiling it refuses the trace; the operand is materialized
    /// before its storage is read, so the traced forward itself still computes the right value.
    /// </summary>
    private protected static void BeginHostScalarRead<T>(Tensor<T> operand, [CallerMemberName] string operationName = "")
    {
        if (operand is null) return; // the operation reports its own null argument
        GraphMode.ThrowIfNonInferenceUnsupported(GraphCaptureLimitation.HostBoundary, operationName);
        if (GraphMode.IsInferenceTrace) GraphMode.Current?.MarkHostEscape(operationName);
        operand.RealizeLazySource();
    }

    /// <summary>
    /// Captures a value-dependent unary comparison in any graph kind. Comparison
    /// results are forward-only masks: they must be recomputed on every replay,
    /// but gradients do not flow through the discontinuous predicate itself.
    /// </summary>
    protected Tensor<T> CaptureComparisonKernel<T>(
        Tensor<T> input,
        Func<IEngine, Tensor<T>> execute,
        [CallerMemberName] string operationName = "")
        => CaptureUnaryComparison(input, execute, null, operationName);

    // A scalar lives in the replay closure, not in the list of tensor inputs.
    // Record it too, so common subexpression elimination can distinguish masks
    // computed from the same logits at different thresholds.
    private Tensor<T> CaptureScalarComparison<T>(
        Tensor<T> input, T threshold, Func<IEngine, Tensor<T>> execute,
        [CallerMemberName] string operationName = "")
        => CaptureUnaryComparison(input, execute,
            new[] { (object?)threshold ?? throw new ArgumentNullException(nameof(threshold)) }, operationName);

    private Tensor<T> CaptureUnaryComparison<T>(
        Tensor<T> input, Func<IEngine, Tensor<T>> execute, object[]? savedState, string operationName)
    {
        var scope = GraphMode.Current
            ?? throw new InvalidOperationException("Comparison capture requires an active graph scope.");
        if (execute is null) throw new ArgumentNullException(nameof(execute));

        scope.BindEngineIfUnset(this);
        return scope.RecordUnary(
            LazyNodeType.Custom,
            operationName,
            input,
            input._shape,
            (engine, output) =>
            {
                Tensor<T> result = execute(engine);
                DirectGpuTensorEngine.CopyResultInto(engine, result, output);
            }, savedState: savedState);
    }

    /// <summary>
    /// Captures a value-dependent binary comparison in any graph kind. The
    /// output shape is identical to the already-validated operand shape.
    /// </summary>
    protected Tensor<T> CaptureComparisonKernel<T>(
        Tensor<T> left,
        Tensor<T> right,
        Func<IEngine, Tensor<T>> execute,
        [CallerMemberName] string operationName = "")
    {
        var scope = GraphMode.Current
            ?? throw new InvalidOperationException("Comparison capture requires an active graph scope.");
        if (execute is null) throw new ArgumentNullException(nameof(execute));

        scope.BindEngineIfUnset(this);
        return scope.RecordBinary(
            LazyNodeType.Custom,
            operationName,
            left,
            right,
            left._shape,
            (engine, output) =>
            {
                Tensor<T> result = execute(engine);
                DirectGpuTensorEngine.CopyResultInto(engine, result, output);
            });
    }

    /// <summary>
    /// Captures a kernel as one opaque inference node while preserving the public tensor operands
    /// as graph leaves. The eager trace invocation establishes the exact output shape; replay calls
    /// the engine bound to the graph, so a DirectGpuTensorEngine trace continues to dispatch to GPU
    /// kernels instead of being pinned to the CPU implementation.
    /// </summary>
    /// <remarks>
    /// This helper is inference-only by construction. Training and compatibility traces continue
    /// through each method's primitive implementation so an opaque node cannot silently erase a
    /// backward graph.
    /// </remarks>
    protected Tensor<T> CaptureInferenceKernel<T>(
        Tensor<T>[] inputs,
        Func<IEngine, Tensor<T>> execute,
        [CallerMemberName] string operationName = "")
    {
        var scope = GraphMode.Current
            ?? throw new InvalidOperationException("Inference kernel capture requires an active graph scope.");
        if (!GraphMode.IsInferenceTrace)
            throw new InvalidOperationException("Opaque kernel capture is valid only for an inference trace.");
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));
        if (inputs.Length == 0)
            throw new ArgumentException("An inference kernel must have at least one tensor input.", nameof(inputs));
        if (HasNullElement(inputs))
            throw new ArgumentException("Inference kernel inputs cannot contain null tensors.", nameof(inputs));
        if (execute is null) throw new ArgumentNullException(nameof(execute));
        var capturedInputs = (Tensor<T>[])inputs.Clone();

        scope.BindEngineIfUnset(this);

        Tensor<T> tracedOutput;
        using (GraphMode.SuspendRecording())
            tracedOutput = execute(this);

        return scope.RecordMaterializedVariadic(
            LazyNodeType.Custom,
            operationName,
            capturedInputs,
            tracedOutput,
            (engine, output) =>
            {
                Tensor<T> result = execute(engine);
                DirectGpuTensorEngine.CopyResultInto(engine, result, output);
            });
    }

    private static bool HasNullElement<T>(Tensor<T>[] items)
    {
        for (int i = 0; i < items.Length; i++)
        {
            if (items[i] is null)
                return true;
        }
        return false;
    }

    /// <summary>
    /// Captures every tensor returned by a homogeneous multi-output inference kernel. Each output
    /// remains independently selectable as a compiled-plan result. Coordinating sibling execution
    /// into a single launch is a performance optimization; it is deliberately separate from this
    /// correctness boundary.
    /// </summary>
    [MethodImpl(Hot)]
    protected Tensor<T>[] CaptureInferenceKernelOutputs<T>(
        Tensor<T>[] inputs,
        Func<IEngine, Tensor<T>[]> execute,
        [CallerMemberName] string operationName = "")
        => CaptureInferenceKernelOutputsWithState(inputs, execute, savedState: null, operationName);

    /// <summary>
    /// <see cref="CaptureInferenceKernelOutputs{T}"/> that also records <paramref name="savedState"/> (the kernel's
    /// scalar parameters) on every output's step, for readers of the plan such as the ONNX exporter; replay does not
    /// use it.
    /// </summary>
    [MethodImpl(Hot)]
    private protected Tensor<T>[] CaptureInferenceKernelOutputsWithState<T>(
        Tensor<T>[] inputs,
        Func<IEngine, Tensor<T>[]> execute,
        object[]? savedState,
        [CallerMemberName] string operationName = "")
    {
        var scope = GraphMode.Current
            ?? throw new InvalidOperationException("Inference kernel capture requires an active graph scope.");
        if (!GraphMode.IsInferenceTrace)
            throw new InvalidOperationException("Opaque kernel capture is valid only for an inference trace.");
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));
        if (inputs.Length == 0)
            throw new ArgumentException("An inference kernel must have at least one tensor input.", nameof(inputs));
        if (HasNullElement(inputs))
            throw new ArgumentException("Inference kernel inputs cannot contain null tensors.", nameof(inputs));
        if (execute is null) throw new ArgumentNullException(nameof(execute));
        var capturedInputs = (Tensor<T>[])inputs.Clone();

        scope.BindEngineIfUnset(this);

        Tensor<T>[] tracedOutputs;
        using (GraphMode.SuspendRecording())
            tracedOutputs = execute(this);
        if (tracedOutputs is null || tracedOutputs.Length == 0)
            throw new InvalidOperationException("A multi-output inference kernel returned no tensors.");
        if (HasNullElement(tracedOutputs))
            throw new InvalidOperationException("A multi-output inference kernel returned a null tensor.");

        var captured = new Tensor<T>[tracedOutputs.Length];
        for (int outputIndex = 0; outputIndex < captured.Length; outputIndex++)
        {
            int selectedOutput = outputIndex;
            captured[outputIndex] = scope.RecordMaterializedVariadic(
                LazyNodeType.Custom,
                $"{operationName}[{selectedOutput}]",
                capturedInputs,
                tracedOutputs[outputIndex],
                (engine, output) =>
                {
                    Tensor<T>[] results = execute(engine);
                    if (results.Length != tracedOutputs.Length)
                        throw new InvalidOperationException(
                            $"{operationName} changed its output count between trace and replay.");
                    DirectGpuTensorEngine.CopyResultInto(engine, results[selectedOutput], output);
                },
                savedState: savedState);
        }

        var primary = captured[0];
        for (int i = 0; i < captured.Length; i++)
        {
            if (captured[i].LazySource is LazyNode<T> node)
                node.PrimaryOutput = primary;
        }
        return captured;
    }

    /// <summary>
    /// Captures an inference kernel whose public contract writes into a caller-provided output.
    /// The destination is the node output, not an input dependency, so memory planning may safely
    /// bind its storage while the read operands remain explicit graph leaves.
    /// </summary>
    protected void CaptureInferenceIntoKernel<T>(
        Tensor<T> destination,
        Tensor<T>[] inputs,
        Action<IEngine, Tensor<T>> execute,
        [CallerMemberName] string operationName = "")
    {
        var scope = GraphMode.Current
            ?? throw new InvalidOperationException("Inference kernel capture requires an active graph scope.");
        if (!GraphMode.IsInferenceTrace)
            throw new InvalidOperationException("Opaque kernel capture is valid only for an inference trace.");
        if (destination is null) throw new ArgumentNullException(nameof(destination));
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));
        if (inputs.Length == 0)
            throw new ArgumentException("An inference kernel must have at least one tensor input.", nameof(inputs));
        if (HasNullElement(inputs))
            throw new ArgumentException("Inference kernel inputs cannot contain null tensors.", nameof(inputs));
        if (execute is null) throw new ArgumentNullException(nameof(execute));
        var capturedInputs = (Tensor<T>[])inputs.Clone();

        scope.BindEngineIfUnset(this);
        using (GraphMode.SuspendRecording())
            execute(this, destination);

        scope.RecordMaterializedVariadic(
            LazyNodeType.Custom,
            operationName,
            capturedInputs,
            destination,
            execute);
    }
}
