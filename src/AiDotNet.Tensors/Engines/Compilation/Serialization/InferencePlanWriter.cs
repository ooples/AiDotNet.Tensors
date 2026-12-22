using System.Buffers;
using System.Buffers.Binary;
using System.IO;
using System.Text;
using AiDotNet.Tensors.Helpers.Autotune;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation.Serialization;

/// <summary>
/// Writes a <see cref="CompiledInferencePlan{T}"/> to a binary stream.
/// Format: header → tensor table → op sequence → footer (XXHash64).
/// See <see cref="PlanFormatConstants"/> for the wire-format specification.
/// </summary>
internal static class InferencePlanWriter
{
    /// <summary>
    /// Serializes the plan to the given stream. The stream is NOT closed
    /// — the caller owns its lifetime.
    /// </summary>
    internal static void Write<T>(
        Stream stream,
        CompiledStep<T>[] steps,
        Tensor<T> finalOutput,
        int[] compiledInputShape,
        Tensor<T>[] compiledInputTensors,
        IReadOnlyList<Tensor<T>?>? externals = null)
    {
        RequireLoadable(steps);

        // Write the body to a MemoryStream first so we can hash it (XXHash64
        // is one-shot, not incremental) before streaming to the destination.
        // Hash + body-write both operate directly on the MemoryStream's
        // internal buffer (GetBuffer/WriteTo) to avoid a second full-size
        // allocation — previously a ToArray() call cloned the whole payload,
        // turning save into an OOM risk for plans with serialized weights.
        using var body = new MemoryStream(Math.Max(512, steps.Length * 128));
        using var writer = new BinaryWriter(body, Encoding.UTF8, leaveOpen: true);

        // ── Header ──────────────────────────────────────────────────────
        writer.Write(PlanFormatConstants.Magic);
        writer.Write(PlanFormatConstants.CurrentFormatVersion);
        writer.Write(PlanFormatConstants.PlanTypeInference);
        writer.Write(PlanFormatConstants.GetElementTypeCode<T>());
        writer.Write(steps.Length);

        // Input shape
        writer.Write(compiledInputShape.Length);
        for (int i = 0; i < compiledInputShape.Length; i++)
            writer.Write(compiledInputShape[i]);

        // Tensor-codec version
        writer.Write(PlanFormatConstants.TensorCodecVersion);

        // Hardware fingerprint (length-prefixed UTF-8)
        WriteUtf8StringPooled(writer, HardwareFingerprint.Current);

        // ── Tensor table ────────────────────────────────────────────────
        var tensorMap = TensorTableWriter.BuildMap(steps, compiledInputTensors);
        TensorTableWriter.Write(writer, tensorMap, steps, compiledInputTensors, parameterTensors: null, externals);

        // Ordered mutable-input identities (format v6+). Tensor-table flags alone cannot preserve
        // slot order and historically only tensor ID 0 was restored after load.
        writer.Write(compiledInputTensors.Length);
        for (int i = 0; i < compiledInputTensors.Length; i++)
            writer.Write(tensorMap.GetId(compiledInputTensors[i]));

        // ── Op sequence ─────────────────────────────────────────────────
        writer.Write(steps.Length);
        for (int i = 0; i < steps.Length; i++)
        {
            WriteStep(writer, steps[i], tensorMap);
        }

        // ── Final output identity (format v2+) ──────────────────────────
        // Writes the tensor ID of the plan's final output so the reader
        // returns the caller's actual output tensor, not the last step's
        // buffer — matters when optimization passes reorder steps or when
        // the forward ended in a pure-view op (issue #228). -1 means
        // "fall back to last-step heuristic" (empty plans).
        int finalOutputId = tensorMap.Contains(finalOutput) ? tensorMap.GetId(finalOutput) : -1;
        writer.Write(finalOutputId);

        // ── Footer (checksum) ───────────────────────────────────────────
        writer.Flush();
        int bodyLength = (int)body.Length;
        // GetBuffer returns the MemoryStream's internal array directly (no
        // copy); only the first bodyLength bytes are valid payload. This
        // lets XXHash64.Compute hash in place without materializing a second
        // array.
        ulong checksum = XXHash64.Compute(body.GetBuffer(), 0, bodyLength);

        // body.WriteTo streams the internal buffer straight to the output,
        // also skipping an intermediate array allocation.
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

    /// <summary>
    /// Refuses a plan the reader could not rebuild. Writing one anyway produced a file that fails only at load
    /// ("OpType Unknown is not yet supported"), after a caller had already stored it as a warm target.
    /// </summary>
    /// <exception cref="NotSupportedException">A step's op has no plan codec.</exception>
    private static void RequireLoadable<T>(CompiledStep<T>[] steps)
    {
        foreach (var step in steps)
        {
            if (!OpSerializationRegistry<T>.HasCodec(step.OpType))
                throw new NotSupportedException(
                    $"The plan cannot be saved: step '{step.OpName}' ({step.OpType}) has no plan codec.");
        }
    }

    private static void WriteStep<T>(BinaryWriter writer, CompiledStep<T> step, TensorIdMap<T> tensorMap)
    {
        if (step.OpType == OpType.Unknown)
            throw new NotSupportedException($"Step '{step.OpName}' has no serialized OpType codec.");

        // OpType byte
        writer.Write((byte)step.OpType);

        // OpName (length-prefixed UTF-8 for forward compat)
        WriteUtf8StringPooled(writer, step.OpName);

        // Input tensor IDs
        writer.Write(step.Inputs.Length);
        for (int j = 0; j < step.Inputs.Length; j++)
            writer.Write(tensorMap.GetId(step.Inputs[j]));

        // Output tensor ID
        writer.Write(tensorMap.GetId(step.OutputBuffer));

        // SavedState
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
