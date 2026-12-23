using System.Buffers;
using System.Buffers.Binary;
using System.IO;
using System.Text;
using AiDotNet.Tensors.Helpers.Autotune;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation.Serialization;

/// <summary>
/// Writes a <see cref="CompiledTrainingPlan{T}"/> to a binary stream.
/// Extends the inference format with training-specific sections: parameter
/// tensor IDs, gradient buffer shapes, backward function OpType mapping,
/// and optimizer state.
/// </summary>
internal static class TrainingPlanWriter
{
    internal static void Write<T>(Stream stream, CompiledTrainingPlan<T> plan)
    {
        var forwardSteps = plan.ForwardStepsForSerialization;
        if (forwardSteps is null || forwardSteps.Length == 0)
            throw new InvalidOperationException(
                "Cannot serialize a training plan that has no retained forward steps. " +
                "This plan may have been constructed before plan serialization support was added.");

        using var body = new MemoryStream(Math.Max(512, forwardSteps.Length * 128));
        using var writer = new BinaryWriter(body, Encoding.UTF8, leaveOpen: true);

        var inputShape = plan.SerializedInputShape ?? Array.Empty<int>();
        var inputTensor = plan.SerializedInputTensor;

        // ── Header ──────────────────────────────────────────────────────
        writer.Write(PlanFormatConstants.Magic);
        var checkpoint = plan.CaptureFusedOptimizerCheckpoint();
        writer.Write(checkpoint?.DoublePlan is null
            ? PlanFormatConstants.CurrentFormatVersion : PlanFormatConstants.DoubleOptimizerFormatVersion);
        writer.Write(PlanFormatConstants.PlanTypeTraining);
        writer.Write(PlanFormatConstants.GetElementTypeCode<T>());
        writer.Write(forwardSteps.Length);

        // Input shape
        writer.Write(inputShape.Length);
        for (int i = 0; i < inputShape.Length; i++)
            writer.Write(inputShape[i]);

        // Tensor-codec version + hardware fingerprint
        writer.Write(PlanFormatConstants.TensorCodecVersion);
        WriteUtf8StringPooled(writer, HardwareFingerprint.Current);

        // ── Tensor table ────────────────────────────────────────────────
        var tensorMap = TensorTableWriter.BuildMap(
            forwardSteps, inputTensor, plan.Parameters);
        TensorTableWriter.Write(writer, tensorMap, forwardSteps, inputTensor, plan.Parameters);

        // ── Forward op sequence ─────────────────────────────────────────
        writer.Write(forwardSteps.Length);
        for (int i = 0; i < forwardSteps.Length; i++)
        {
            WriteStep(writer, forwardSteps[i], tensorMap);
        }

        // ── Training extension ──────────────────────────────────────────
        // Parameter tensor IDs
        writer.Write(plan.Parameters.Length);
        for (int i = 0; i < plan.Parameters.Length; i++)
            writer.Write(tensorMap.GetId(plan.Parameters[i]));

        // Gradient buffer shapes (for pre-allocation on load)
        var grads = plan.Gradients;
        writer.Write(grads.Length);
        for (int i = 0; i < grads.Length; i++)
        {
            writer.Write(grads[i]._shape.Length);
            for (int d = 0; d < grads[i]._shape.Length; d++)
                writer.Write(grads[i]._shape[d]);
        }

        // Fused optimizer configuration + transient state. This is what makes
        // a serialized compiled training plan a real training checkpoint rather
        // than a forward/backward graph that resumes with fresh Adam moments.
        FusedOptimizerCheckpointSerializer.Write(writer, checkpoint);

        // ── Footer ──────────────────────────────────────────────────────
        // Avoid ToArray()'s second full-size copy — hash and write directly
        // from the MemoryStream's internal buffer. See InferencePlanWriter
        // for the matching rationale (OOM risk on plans with serialized
        // parameter weights otherwise).
        writer.Flush();
        int bodyLength = (int)body.Length;
        ulong checksum = XXHash64.Compute(body.GetBuffer(), 0, bodyLength);
        body.WriteTo(stream);
#if NET5_0_OR_GREATER
        Span<byte> footer = stackalloc byte[16];
        BinaryPrimitives.WriteInt64LittleEndian(footer, bodyLength);
        BinaryPrimitives.WriteUInt64LittleEndian(footer.Slice(8), checksum);
        stream.Write(footer);
#else
        var footer = new byte[16];
        BinaryPrimitives.WriteInt64LittleEndian(footer.AsSpan(0, 8), bodyLength);
        BinaryPrimitives.WriteUInt64LittleEndian(footer.AsSpan(8, 8), checksum);
        stream.Write(footer, 0, 16);
#endif
    }

    private static void WriteStep<T>(BinaryWriter writer, CompiledStep<T> step, TensorIdMap<T> tensorMap)
    {
        writer.Write((byte)step.OpType);
        WriteUtf8StringPooled(writer, step.OpName);

        byte gradientFlags = (byte)(
            (step.RecordedUnderNoGrad ? PlanFormatConstants.OpGradientFlagRecordedUnderNoGrad : 0)
            | (step.BackwardFn is not null ? PlanFormatConstants.OpGradientFlagHasBackward : 0));
        writer.Write(gradientFlags);
        var differentiableInputs = step.DifferentiableInputIndices;
        writer.Write(differentiableInputs?.Length ?? -1);
        if (differentiableInputs is not null)
            foreach (int index in differentiableInputs) writer.Write(index);

        writer.Write(step.Inputs.Length);
        for (int j = 0; j < step.Inputs.Length; j++)
            writer.Write(tensorMap.GetId(step.Inputs[j]));

        writer.Write(tensorMap.GetId(step.OutputBuffer));

        SavedStateSerializer.Write(writer, step.SavedState, tensorMap);
    }

    private static void WriteUtf8StringPooled(BinaryWriter writer, string value)
    {
        if (value.Length == 0)
        {
            writer.Write(0);
            return;
        }
        int maxBytes = Encoding.UTF8.GetMaxByteCount(value.Length);
        byte[] buf = ArrayPool<byte>.Shared.Rent(maxBytes);
        try
        {
            int written = Encoding.UTF8.GetBytes(value, 0, value.Length, buf, 0);
            writer.Write(written);
            writer.Write(buf, 0, written);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buf);
        }
    }
}
