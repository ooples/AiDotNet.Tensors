using System.Buffers;
using System.IO;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation.Serialization;

/// <summary>
/// Writes the tensor table section of the serialized plan. Each tensor gets
/// its shape metadata and (for weights/parameters) its raw element data.
/// Intermediate buffers are recorded as shape-only placeholders — their data
/// is recreated on load by running the plan.
/// </summary>
internal static class TensorTableWriter
{
    /// <summary>
    /// Scans all steps to build a complete tensor ID map. Every tensor
    /// referenced by any step's Inputs or OutputBuffer (and any tensor
    /// in SavedState) is registered. Call once before serialization.
    /// </summary>
    internal static TensorIdMap<T> BuildMap<T>(
        CompiledStep<T>[] steps,
        Tensor<T>? compiledInputTensor,
        Tensor<T>[]? parameterTensors = null)
        => BuildMap(
            steps,
            compiledInputTensor is null ? Array.Empty<Tensor<T>>() : new[] { compiledInputTensor },
            parameterTensors);

    internal static TensorIdMap<T> BuildMap<T>(
        CompiledStep<T>[] steps,
        Tensor<T>[] compiledInputTensors,
        Tensor<T>[]? parameterTensors = null)
    {
        var map = new TensorIdMap<T>();

        // Register mutable inputs first and in slot order. The inference writer also emits their
        // explicit IDs, so ordering remains stable even if map construction evolves later.
        for (int i = 0; i < compiledInputTensors.Length; i++)
            map.GetOrAdd(compiledInputTensors[i]);

        // Register parameter tensors (training plans).
        if (parameterTensors is not null)
        {
            for (int i = 0; i < parameterTensors.Length; i++)
                map.GetOrAdd(parameterTensors[i]);
        }

        // Walk steps: register each input and output.
        for (int i = 0; i < steps.Length; i++)
        {
            var step = steps[i];
            for (int j = 0; j < step.Inputs.Length; j++)
                map.GetOrAdd(step.Inputs[j]);
            map.GetOrAdd(step.OutputBuffer);

            // SavedState may contain tensor references.
            if (step.SavedState is not null)
            {
                for (int j = 0; j < step.SavedState.Length; j++)
                {
                    if (step.SavedState[j] is Tensor<T> tensor)
                        map.GetOrAdd(tensor);
                }
            }
        }

        return map;
    }

    /// <summary>
    /// Writes all tensors from the map to the stream. Format per tensor:
    /// <c>[id:int32] [rank:int32] [shape:int32*rank] [flags:byte] [dataLen:int32] [data:bytes]</c>.
    /// Weight/parameter tensors include their element data; intermediates
    /// are shape-only placeholders.
    /// </summary>
    internal static void Write<T>(
        BinaryWriter writer,
        TensorIdMap<T> map,
        CompiledStep<T>[] steps,
        Tensor<T>? compiledInputTensor,
        Tensor<T>[]? parameterTensors)
        => Write(
            writer,
            map,
            steps,
            compiledInputTensor is null ? Array.Empty<Tensor<T>>() : new[] { compiledInputTensor },
            parameterTensors);

    internal static void Write<T>(
        BinaryWriter writer,
        TensorIdMap<T> map,
        CompiledStep<T>[] steps,
        Tensor<T>[] compiledInputTensors,
        Tensor<T>[]? parameterTensors,
        IReadOnlyList<Tensor<T>?>? externals = null)
    {
        var tensors = map.Ordered;

        // Tensors the loader will supply (by index into its own list) are written as references, not data.
        var externalIds = new Dictionary<Tensor<T>, int>(ReferenceEqualityComparer<Tensor<T>>.Instance);
        if (externals is not null)
            for (int e = 0; e < externals.Count; e++)
                if (externals[e] is { } ext && !externalIds.ContainsKey(ext)) externalIds[ext] = e;
        writer.Write(tensors.Count);

        // Build sets for flag assignment. Reference-equality everywhere —
        // matches TensorIdMap and the rest of the autodiff/compilation code
        // (e.g. BackwardCSEPass, CompiledBackwardGraph). Using Default here
        // would silently switch to value equality if Tensor<T> ever gains an
        // Equals override, misclassifying tensors with identical shape+data
        // but different identity.
        var paramSet = new HashSet<Tensor<T>>(
            parameterTensors ?? Array.Empty<Tensor<T>>(),
            ReferenceEqualityComparer<Tensor<T>>.Instance);
        var inputSet = new HashSet<Tensor<T>>(
            compiledInputTensors,
            ReferenceEqualityComparer<Tensor<T>>.Instance);

        // Build the set of tensors that are step OUTPUT buffers. Any tensor
        // that appears in step Inputs but is NOT a step output AND is not the
        // compiled-input leaf is a "frozen parameter" (weight captured at
        // compile time) — its data must be serialized so the loaded plan
        // can produce correct results without the original weight objects.
        var outputBufferSet = new HashSet<Tensor<T>>(
            ReferenceEqualityComparer<Tensor<T>>.Instance);
        for (int s = 0; s < steps.Length; s++)
            outputBufferSet.Add(steps[s].OutputBuffer);

        for (int i = 0; i < tensors.Count; i++)
        {
            var tensor = tensors[i];
            int id = i;

            writer.Write(id);

            // Shape
            writer.Write(tensor._shape.Length);
            for (int d = 0; d < tensor._shape.Length; d++)
                writer.Write(tensor._shape[d]);

            // Classify this tensor.
            bool isExplicitParam = paramSet.Contains(tensor);
            bool isLeaf = inputSet.Contains(tensor);
            bool isOutputBuffer = outputBufferSet.Contains(tensor);

            // A "frozen weight" is a tensor that:
            //   1. Is not the compiled-input leaf (the user fills that)
            //   2. Is not any step's output buffer (those are intermediate)
            //   3. Appears as a step input (it was captured at compile time)
            // OR is explicitly in the parameter set.
            bool isFrozenWeight = isExplicitParam || (!isLeaf && !isOutputBuffer);

            if (!isLeaf && externalIds.TryGetValue(tensor, out int externalIndex))
            {
                writer.Write((byte)(PlanFormatConstants.TensorFlagWeight | PlanFormatConstants.TensorFlagExternal));
                writer.Write(tensor.Length);
                writer.Write(externalIndex);
                continue;
            }

            byte flags;
            if (isLeaf)        flags = PlanFormatConstants.TensorFlagLeafInput;
            else if (isFrozenWeight) flags = PlanFormatConstants.TensorFlagWeight;
            else               flags = PlanFormatConstants.TensorFlagIntermediate;

            bool writeData = isFrozenWeight;
            if (writeData) flags |= PlanFormatConstants.TensorFlagHasData;

            writer.Write(flags);

            int elementCount = tensor.Length;
            writer.Write(elementCount);

            if (writeData)
            {
                WriteRawElements(writer, tensor);
            }
        }
    }

    /// <summary>
    /// Writes the raw element data of a tensor as a contiguous byte block
    /// without allocating an intermediate full-tensor byte array.
    /// </summary>
    private static void WriteRawElements<T>(BinaryWriter writer, Tensor<T> tensor)
    {
        // Ensure contiguous layout.
        var contiguous = tensor.IsContiguous && tensor._storageOffset == 0
            ? tensor
            : tensor.Contiguous();

        int elementCount = contiguous.Length;
        int byteCount = checked(elementCount * Marshal.SizeOf<T>());
        if (byteCount == 0) return;

        using var dataLease = contiguous.LeaseReadMemory();
        var data = ReadOnlyKernelArray.Of(dataLease.Memory);

#if NET5_0_OR_GREATER
        if (TryAsReadOnlyBytes(data, elementCount, out var srcBytes))
        {
            writer.Write(srcBytes);
            return;
        }
#endif

        int chunkLen = Math.Min(byteCount, 65536);
        byte[] chunk = ArrayPool<byte>.Shared.Rent(chunkLen);
        try
        {
            int off = 0;
            while (off < byteCount)
            {
                int n = Math.Min(chunkLen, byteCount - off);
                Buffer.BlockCopy(data, off, chunk, 0, n);
                writer.Write(chunk, 0, n);
                off += n;
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(chunk);
        }
    }

#if NET5_0_OR_GREATER
    private static bool TryAsReadOnlyBytes<T>([ReadOnlyOperand] T[] data, int elementCount, out ReadOnlySpan<byte> bytes)
    {
        if (typeof(T) == typeof(float))  { bytes = MemoryMarshal.AsBytes(new ReadOnlySpan<float>((float[])(object)data, 0, elementCount)); return true; }
        if (typeof(T) == typeof(double)) { bytes = MemoryMarshal.AsBytes(new ReadOnlySpan<double>((double[])(object)data, 0, elementCount)); return true; }
        if (typeof(T) == typeof(int))    { bytes = MemoryMarshal.AsBytes(new ReadOnlySpan<int>((int[])(object)data, 0, elementCount)); return true; }
        if (typeof(T) == typeof(long))   { bytes = MemoryMarshal.AsBytes(new ReadOnlySpan<long>((long[])(object)data, 0, elementCount)); return true; }
        if (typeof(T) == typeof(short))  { bytes = MemoryMarshal.AsBytes(new ReadOnlySpan<short>((short[])(object)data, 0, elementCount)); return true; }
        if (typeof(T) == typeof(byte))   { bytes = new ReadOnlySpan<byte>((byte[])(object)data, 0, elementCount); return true; }
        if (typeof(T) == typeof(sbyte))  { bytes = MemoryMarshal.AsBytes(new ReadOnlySpan<sbyte>((sbyte[])(object)data, 0, elementCount)); return true; }
        if (typeof(T) == typeof(uint))   { bytes = MemoryMarshal.AsBytes(new ReadOnlySpan<uint>((uint[])(object)data, 0, elementCount)); return true; }
        if (typeof(T) == typeof(ulong))  { bytes = MemoryMarshal.AsBytes(new ReadOnlySpan<ulong>((ulong[])(object)data, 0, elementCount)); return true; }
        if (typeof(T) == typeof(ushort)) { bytes = MemoryMarshal.AsBytes(new ReadOnlySpan<ushort>((ushort[])(object)data, 0, elementCount)); return true; }
        if (typeof(T) == typeof(bool))   { bytes = MemoryMarshal.AsBytes(new ReadOnlySpan<bool>((bool[])(object)data, 0, elementCount)); return true; }
        bytes = default;
        return false;
    }
#endif
}
