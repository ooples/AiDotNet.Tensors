using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    // What a recorded or eager softmax cross-entropy node's forward leaves for its backward, in device buffers
    // allocated at first run and reused by every replay (a captured graph bakes their pointers).
    private sealed class SoftmaxCrossEntropyRecordedNode
    {
        public Tensor<float>? RowStats { get; set; }
        public Tensor<float>? Count { get; set; }
    }

    /// <inheritdoc/>
    /// <remarks>On any backend with fused kernels (<see cref="ISoftmaxCrossEntropyBackend"/>) the loss runs as two
    /// forward kernels and one backward kernel (both under a compiled trace and in eager FP32 execution), instead of
    /// the composed log-softmax, multiply, reductions and supervised-row count. Everywhere else it uses the composed
    /// primitives.</remarks>
    public override Tensor<T> TensorSoftmaxCrossEntropy<T>(Tensor<T> logits, Tensor<T> target)
    {
        ValidateSoftmaxCrossEntropy(logits, target);
        if (TryRecordSoftmaxCrossEntropy(logits, target) is { } recorded) return recorded;
        if (TryRunEagerSoftmaxCrossEntropy(logits, target) is { } eager) return eager;
        return base.TensorSoftmaxCrossEntropy(logits, target);
    }

    private Tensor<T>? TryRunEagerSoftmaxCrossEntropy<T>(Tensor<T> logits, Tensor<T> target)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || Gpu.AutocastScope.IsEnabled
            || GraphMode.IsActive || Autodiff.AnomalyModeScope.IsActive
            || !TryGetBackend(out var backend) || backend is not ISoftmaxCrossEntropyBackend fused
            || !logits.IsContiguous || !target.IsContiguous || logits.Length == 0)
            return null;
        int cols = logits._shape[logits.Rank - 1];
        if (cols <= 0) return null;
        int rows = logits.Length / cols;

        bool recordGrad = Autodiff.DifferentiableOps.IsRecording<T>();
        Tensor<float>? statsTensor = null;
        Tensor<float>? countTensor = null;
        IGpuBuffer? statsBuf = null;
        IGpuBuffer? countBuf = null;
        var loss = AllocateFullyWrittenOutputBuffer(backend, 1);
        bool ownsLoss = true;
        bool dispatched = false;
        try
        {
            if (recordGrad)
            {
                statsTensor = Tensor<float>.FromGpuBuffer(backend, backend.AllocateBuffer(checked(4 * rows)),
                    new[] { checked(4 * rows) }, Gpu.GpuTensorRole.Intermediate, ownsBuffer: true);
                countTensor = Tensor<float>.FromGpuBuffer(backend, backend.AllocateBuffer(1),
                    new[] { 1 }, Gpu.GpuTensorRole.Intermediate, ownsBuffer: true);
                statsBuf = statsTensor._gpuBuffer;
                countBuf = countTensor._gpuBuffer;
            }
            else
            {
                statsBuf = backend.AllocateBuffer(checked(4 * rows));
                countBuf = backend.AllocateBuffer(1);
            }
            if (statsBuf is null || countBuf is null) return null;

            using var z = GetOrAllocateBuffer(backend, logits);
            using var t = GetOrAllocateBuffer(backend, target);
            if (!fused.TrySoftmaxCrossEntropyForward(z.Buffer, t.Buffer, statsBuf, loss.Buffer, countBuf, rows, cols))
                return null;
            dispatched = true;

            var result = DeferTensorResult<T>(backend, loss.Buffer, 1, Array.Empty<int>());
            loss.RelinquishOwnership();
            ownsLoss = false;

            if (recordGrad)
            {
                var node = new SoftmaxCrossEntropyRecordedNode { RowStats = statsTensor, Count = countTensor };
                statsTensor = null;
                countTensor = null;
                Autodiff.DifferentiableOps.RecordIfActive("SoftmaxCrossEntropy", result, new[] { logits, target },
                    (gradOutput, inputs, output, savedState, engine, grads) =>
                        RunSoftmaxCrossEntropyBackward(gradOutput, inputs, node, rows, cols, engine, grads),
                    new object[] { node });
            }
            return result;
        }
        catch (Exception ex) when (ex is not ArgumentException)
        {
            if (ThrowOnGpuKernelFallback) throw;
            GpuLaunchProbe.OnFallback("TensorSoftmaxCrossEntropy", ex);
            return null;
        }
        finally
        {
            if (ownsLoss) loss.Dispose();
            if (!recordGrad)
            {
                if (statsBuf is not null)
                {
                    if (dispatched) DisposeBufferAfterQueuedUse(backend, statsBuf);
                    else statsBuf.Dispose();
                }
                if (countBuf is not null)
                {
                    if (dispatched) DisposeBufferAfterQueuedUse(backend, countBuf);
                    else countBuf.Dispose();
                }
            }
            else
            {
                statsTensor?.Dispose();
                countTensor?.Dispose();
            }
        }
    }

    private Tensor<T>? TryRecordSoftmaxCrossEntropy<T>(Tensor<T> logits, Tensor<T> target)
    {
        using var __gpuOp = EnterGpuOp();
        // PlacementBackend, not GetBackend: the latter refuses every backend while a graph is traced (#350).
        if (typeof(T) != typeof(float) || Gpu.AutocastScope.IsEnabled
            || GraphMode.Current is not { } scope
            || PlacementBackend is not ISoftmaxCrossEntropyBackend
            || !logits.IsContiguous || !target.IsContiguous || logits.Length == 0)
            return null;
        int cols = logits._shape[logits.Rank - 1];
        if (cols <= 0) return null;
        int rows = logits.Length / cols;
        if (!scope.BindEngine(this)) return null;

        var node = new SoftmaxCrossEntropyRecordedNode();
        return scope.RecordVariadic(LazyNodeType.Custom, "SoftmaxCrossEntropy", new[] { logits, target }, Array.Empty<int>(),
            (eng, output) =>
            {
                var gpu = eng.Cast<DirectGpuTensorEngine>();
                using var __gpuOp = gpu.EnterGpuOp();
                var backend = gpu.GetBackend() ?? throw new InvalidOperationException("No GPU backend.");
                var fused = (ISoftmaxCrossEntropyBackend)backend;
                node.RowStats ??= Tensor<float>.FromGpuBuffer(backend, backend.AllocateBuffer(4 * rows), new[] { 4 * rows },
                    Gpu.GpuTensorRole.Intermediate, ownsBuffer: true);
                node.Count ??= Tensor<float>.FromGpuBuffer(backend, backend.AllocateBuffer(1), new[] { 1 },
                    Gpu.GpuTensorRole.Intermediate, ownsBuffer: true);
                var stats = node.RowStats._gpuBuffer ?? throw new InvalidOperationException("The loss node lost its row statistics.");
                var count = node.Count._gpuBuffer ?? throw new InvalidOperationException("The loss node lost its row count.");
                using var z = gpu.GetOrAllocateBuffer(backend, logits);
                using var t = gpu.GetOrAllocateBuffer(backend, target);
                var loss = AllocateFullyWrittenOutputBuffer(backend, 1);
                bool ownsLoss = true;
                try
                {
                    if (!fused.TrySoftmaxCrossEntropyForward(z.Buffer, t.Buffer, stats, loss.Buffer, count, rows, cols))
                        throw new NotSupportedException("The backend declined the fused softmax cross-entropy.");
                    var tensor = gpu.DeferTensorResult<T>(backend, loss.Buffer, 1, Array.Empty<int>());
                    loss.RelinquishOwnership();
                    ownsLoss = false;
                    CopyResultInto(eng, tensor, output);
                }
                finally
                {
                    if (ownsLoss) loss.Dispose();
                }
            },
            (gradOutput, inputs, output, savedState, engine, grads) =>
                RunSoftmaxCrossEntropyBackward(gradOutput, inputs, node, rows, cols, engine, grads),
            new object[] { node });
    }

    private static void RunSoftmaxCrossEntropyBackward<T>(
        Tensor<T> gradOutput,
        Tensor<T>[] inputs,
        SoftmaxCrossEntropyRecordedNode node,
        int rows,
        int cols,
        IEngine engine,
        Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var gpu = engine.Cast<DirectGpuTensorEngine>();
        using var __gpuOp = gpu.EnterGpuOp();
        var backend = gpu.GetBackend() ?? throw new InvalidOperationException("No GPU backend.");
        var fused = (ISoftmaxCrossEntropyBackend)backend;
        var stats = node.RowStats?._gpuBuffer ?? throw new InvalidOperationException("The loss node's backward ran before its forward.");
        var countTensor = node.Count ?? throw new InvalidOperationException("The loss node's backward ran before its forward.");
        var count = countTensor._gpuBuffer ?? throw new InvalidOperationException("The loss node's backward ran before its forward.");
        // dL/dt = -(g / count) * log_softmax(z), the CPU backward's target term. The fused kernel writes only the
        // logits' gradient, so a trained target (soft labels from a model being trained) got none (#1680).
        if (Autodiff.DifferentiableOps.IsGradientRequired(inputs[1]))
        {
            var ones = Enumerable.Repeat(1, inputs[0].Rank).ToArray();
            var scale = engine.TensorNegate(engine.TensorDivide(
                engine.Reshape(gradOutput, new[] { 1 }), (Tensor<T>)(object)countTensor));
            var dT = engine.TensorMultiply(engine.TensorLogSoftmax(inputs[0], inputs[0].Rank - 1),
                engine.TensorBroadcastTo(engine.Reshape(scale, ones), (int[])inputs[0]._shape.Clone()));
            Autodiff.DifferentiableOps.AccumulateGrad(grads, inputs[1], dT, engine);
        }
        // Under createGraph the logits' gradient must itself be differentiable in the logits (and the target), so it
        // is composed from recorded engine ops: dL/dz = (g / count) * (rowMass * softmax(z) - t), rowMass = sum_c t.
        // The fused kernel returns a detached tensor, which would drop every second-order term.
        if (Autodiff.BackwardFunctions<T>.CreatesGraph)
        {
            if (Autodiff.DifferentiableOps.IsGradientRequired(inputs[0]))
            {
                int classAxis = inputs[0].Rank - 1;
                var shape = (int[])inputs[0]._shape.Clone();
                var ones = Enumerable.Repeat(1, inputs[0].Rank).ToArray();
                var scale = engine.TensorDivide(engine.Reshape(gradOutput, new[] { 1 }), (Tensor<T>)(object)countTensor);
                var rowMass = engine.ReduceSum(inputs[1], new[] { classAxis }, keepDims: true);
                var weighted = engine.TensorMultiply(engine.TensorSoftmax(inputs[0], classAxis),
                    engine.TensorBroadcastTo(rowMass, shape));
                var dZ = engine.TensorMultiply(engine.TensorSubtract(weighted, inputs[1]),
                    engine.TensorBroadcastTo(engine.Reshape(scale, ones), shape));
                Autodiff.DifferentiableOps.AccumulateGrad(grads, inputs[0], dZ, engine);
            }
            return;
        }
        using var z = gpu.GetOrAllocateBuffer(backend, inputs[0]);
        using var t = gpu.GetOrAllocateBuffer(backend, inputs[1]);
        using var g = gpu.GetOrAllocateBuffer(backend, gradOutput);
        // In a resident step the logits' gradient lands in its accumulator directly.
        var into = Autodiff.DifferentiableOps.PeekDirectDeviceGradTarget(grads, inputs[0], engine, out bool add);
        var targetBuf = gpu.ResolveDirectGradTarget(backend, into, inputs[0].Length, z.Buffer, t.Buffer, g.Buffer);
        if (into is not null && targetBuf is not null && targetBuf.Handle != stats.Handle && targetBuf.Handle != count.Handle)
        {
            if (!fused.TrySoftmaxCrossEntropyBackward(z.Buffer, t.Buffer, stats, count, g.Buffer, targetBuf, rows, cols, add))
                throw new NotSupportedException("The backend declined the fused softmax cross-entropy backward.");
            into.IncrementVersion();
            gpu.BindResidentBuffer(into, targetBuf, backend);
            Autodiff.DifferentiableOps.CommitDirectGradWrite(grads, inputs[0], into);
            return;
        }
        var dz = AllocateFullyWrittenOutputBuffer(backend, inputs[0].Length);
        bool owns = true;
        try
        {
            if (!fused.TrySoftmaxCrossEntropyBackward(z.Buffer, t.Buffer, stats, count, g.Buffer, dz.Buffer, rows, cols, add: false))
                throw new NotSupportedException("The backend declined the fused softmax cross-entropy backward.");
            var grad = gpu.DeferTensorResult<T>(backend, dz.Buffer, inputs[0].Length, (int[])inputs[0]._shape.Clone());
            dz.RelinquishOwnership();
            owns = false;
            Autodiff.DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
        }
        finally
        {
            if (owns) dz.Dispose();
        }
    }
}
