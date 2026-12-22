using System.Buffers;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation.Serialization;

/// <summary>
/// Serializes and deserializes the <c>object[]? SavedState</c> attached to each
/// <see cref="CompiledStep{T}"/>. Each entry is type-tagged so the reader can
/// reconstruct the original CLR type without reflection.
///
/// <para>Supported types: <c>null</c>, <c>int</c>, <c>int[]</c>, <c>long</c>,
/// <c>long[]</c>, <c>double</c>, <c>float</c>, <c>bool</c>, <c>string</c>,
/// <c>byte[]</c>, <c>bool[]</c>, <see cref="FusedActivationParams"/>, and
/// <c>Tensor&lt;T&gt;</c> (serialized as a tensor-table
/// ID reference), <c>Tensor&lt;int&gt;</c> (by value: a GPU ReduceMax's argmax). <c>long[]</c> support exists for index snapshots that may
/// exceed <c>int.MaxValue</c> (e.g. large-vocab embedding lookups with
/// <c>Tensor&lt;long&gt;</c> indices).</para>
/// </summary>
internal static class SavedStateSerializer
{
    /// <summary>
    /// Writes a saved-state array. Writes <c>-1</c> for null, or the entry
    /// count followed by each type-tagged entry.
    /// </summary>
    internal static void Write<T>(BinaryWriter writer, object[]? state, TensorIdMap<T> tensorMap)
    {
        if (state is null)
        {
            writer.Write(-1);
            return;
        }

        writer.Write(state.Length);
        for (int i = 0; i < state.Length; i++)
        {
            WriteEntry(writer, state[i], tensorMap);
        }
    }

    /// <summary>
    /// Reads a saved-state array previously written by <see cref="Write{T}"/>.
    /// Returns null if the stored count was <c>-1</c>.
    /// </summary>
    internal static object[]? Read<T>(BinaryReader reader, Tensor<T>[] tensorTable)
    {
        int count = reader.ReadInt32();
        if (count == -1) return null;
        if (count < -1)
            throw new InvalidDataException(
                $"SavedState entry count {count} is invalid. The plan file is corrupt.");

        // Every entry has at least a one-byte type tag. Check the payload before allocating so a
        // corrupt length prefix cannot turn a cache miss into an unbounded object[] allocation.
        RequireRemaining(reader, count, sizeof(byte), "entry tags");

        var result = new object[count];
        for (int i = 0; i < count; i++)
        {
            result[i] = ReadEntry<T>(reader, tensorTable)!;
        }
        return result;
    }

    private static void WriteEntry<T>(BinaryWriter writer, object? value, TensorIdMap<T> tensorMap)
    {
        switch (value)
        {
            case null:
                writer.Write(PlanFormatConstants.TagNull);
                break;

            case int intVal:
                writer.Write(PlanFormatConstants.TagInt32);
                writer.Write(intVal);
                break;

            case int[] intArr:
                writer.Write(PlanFormatConstants.TagInt32Array);
                writer.Write(intArr.Length);
                WriteInt32SpanBulk(writer, intArr.AsSpan());
                break;

            case long longVal:
                writer.Write(PlanFormatConstants.TagInt64);
                writer.Write(longVal);
                break;

            case long[] longArr:
                writer.Write(PlanFormatConstants.TagInt64Array);
                writer.Write(longArr.Length);
                WriteInt64SpanBulk(writer, longArr.AsSpan());
                break;

            case double doubleVal:
                writer.Write(PlanFormatConstants.TagDouble);
                writer.Write(doubleVal);
                break;

            case float floatVal:
                writer.Write(PlanFormatConstants.TagFloat);
                writer.Write(floatVal);
                break;

            case bool boolVal:
                writer.Write(PlanFormatConstants.TagBool);
                writer.Write(boolVal);
                break;

            case string strVal:
                writer.Write(PlanFormatConstants.TagString);
                WriteUtf8String(writer, strVal);
                break;

            case byte[] byteArr:
                writer.Write(PlanFormatConstants.TagByteArray);
                writer.Write(byteArr.Length);
                writer.Write(byteArr);
                break;

            case bool[] boolArr:
                writer.Write(PlanFormatConstants.TagBoolArray);
                writer.Write(boolArr.Length);
                WriteBoolSpanBulk(writer, boolArr.AsSpan());
                break;

            case FusedActivationParams activationParams:
                writer.Write(PlanFormatConstants.TagFusedActivationParams);
                WriteNullableSingle(writer, activationParams.Alpha);
                WriteNullableSingle(writer, activationParams.Beta);
                WriteNullableSingle(writer, activationParams.Theta);
                if (activationParams.PReluSlope is null)
                {
                    writer.Write(-1);
                }
                else
                {
                    writer.Write(activationParams.PReluSlope.Length);
                    WriteSingleSpanBulk(writer, activationParams.PReluSlope.AsSpan());
                }
                break;

            case Tensor<T> tensor:
                writer.Write(PlanFormatConstants.TagTensorRef);
                writer.Write(tensorMap.GetId(tensor));
                break;

            case Tensor<bool> boolTensor:
                // A boolean mask the op reads live (TensorMaskedFill): its values at save time, written as bool[] (read
                // back as bool[], which the op's rebuild takes with the shape entry beside it).
                {
                    writer.Write(PlanFormatConstants.TagBoolArray);
                    if (boolTensor.IsContiguous && boolTensor._storageOffset == 0)
                    {
                        using var maskLease = boolTensor.LeaseReadMemory();
                        var maskSpan = maskLease.Memory.Span.Slice(0, boolTensor.Length);
                        writer.Write(maskSpan.Length);
                        WriteBoolSpanBulk(writer, maskSpan);
                    }
                    else
                    {
                        var maskValues = boolTensor.ToArray();
                        writer.Write(maskValues.Length);
                        WriteBoolSpanBulk(writer, maskValues.AsSpan());
                    }
                }
                break;

            case Tensor<int> indices:
                // Not in the plan's tensor table (that holds Tensor<T>): a GPU ReduceMax keeps its argmax as a device
                // Tensor<int> (AiDotNet#1804), so it is written by value, landed on the host first.
                writer.Write(PlanFormatConstants.TagInt32Tensor);
                var indexShape = indices._shape;
                writer.Write(indexShape.Length);
                WriteInt32SpanBulk(writer, indexShape.AsSpan());
                if (indices.IsContiguous && indices._storageOffset == 0)
                {
                    using var idxLease = indices.LeaseReadMemory();
                    var idxSpan = idxLease.Memory.Span.Slice(0, indices.Length);
                    writer.Write(idxSpan.Length);
                    WriteInt32SpanBulk(writer, idxSpan);
                }
                else
                {
                    var indexValues = indices.ToArray();
                    writer.Write(indexValues.Length);
                    WriteInt32SpanBulk(writer, indexValues.AsSpan());
                }
                break;

            case Enum enumVal:
                // Enum-valued savedState entries (e.g. FusedActivationType
                // captured by CpuFusionPass). Serialize as
                // (assembly-qualified type name, int value) so the reader
                // can reconstruct the typed enum without reflection into a
                // wrong-sized underlying type. We write the int value
                // (widened from the enum's actual byte/short/long backing
                // on both ends) so the payload stays type-code-independent.
                writer.Write(PlanFormatConstants.TagEnum);
                var enumTypeName = enumVal.GetType().AssemblyQualifiedName
                    ?? throw new NotSupportedException(
                        $"Enum type {enumVal.GetType().FullName} has no AssemblyQualifiedName and cannot be serialized.");
                WriteUtf8String(writer, enumTypeName);
                writer.Write(Convert.ToInt64(enumVal)); // int64 to cover all underlying types
                break;

            default:
                // Unsupported type in SavedState — fail at save time so
                // load never encounters a mystery tag byte.
                throw new NotSupportedException(
                    $"SavedState entry of type {value.GetType().FullName} cannot be serialized. " +
                    "Supported types: null, int, int[], long, long[], double, float, bool, string, byte[], bool[], Tensor<bool>, FusedActivationParams, Tensor<T>, Tensor<int>, Enum.");
        }
    }

    private static object? ReadEntry<T>(BinaryReader reader, Tensor<T>[] tensorTable)
    {
        byte tag = reader.ReadByte();
        return tag switch
        {
            PlanFormatConstants.TagNull       => null,
            PlanFormatConstants.TagInt32      => reader.ReadInt32(),
            PlanFormatConstants.TagInt32Array => ReadInt32Array(reader),
            PlanFormatConstants.TagInt64      => reader.ReadInt64(),
            PlanFormatConstants.TagInt64Array => ReadInt64Array(reader),
            PlanFormatConstants.TagBoolArray  => ReadBoolArray(reader),
            PlanFormatConstants.TagFusedActivationParams => ReadFusedActivationParams(reader),
            PlanFormatConstants.TagDouble     => reader.ReadDouble(),
            PlanFormatConstants.TagFloat      => (object)reader.ReadSingle(),
            PlanFormatConstants.TagBool       => reader.ReadBoolean(),
            PlanFormatConstants.TagString     => ReadString(reader),
            PlanFormatConstants.TagByteArray  => ReadByteArray(reader),
            PlanFormatConstants.TagTensorRef  => ReadTensorRef(reader, tensorTable),
            PlanFormatConstants.TagEnum       => ReadEnum(reader),
            PlanFormatConstants.TagInt32Tensor => ReadInt32Tensor(reader),
            _ => throw new InvalidDataException(
                $"Unknown SavedState type tag 0x{tag:X2} — the file may be corrupt or " +
                "from a newer format version that this binary cannot read."),
        };
    }

    private static object ReadEnum(BinaryReader reader)
    {
        int typeNameLen = reader.ReadInt32();
        if (typeNameLen < 0)
            throw new InvalidDataException(
                $"SavedState enum type-name length {typeNameLen} cannot be negative. The plan file is corrupt.");
        RequireRemaining(reader, typeNameLen, sizeof(byte), "enum type name", sizeof(long));
        string typeName = ReadUtf8StringPayload(reader, typeNameLen, "enum type-name");
        long rawValue = reader.ReadInt64();

        var enumType = ResolveEnumType(typeName);
        if (enumType is null)
            throw new InvalidDataException(
                $"SavedState enum type '{typeName}' is not an enum of AiDotNet.Tensors. " +
                "The plan may have been saved by a different assembly version.");

        // Narrow through the underlying type so Enum.ToObject constructs the
        // right boxed value even for byte/short-backed enums.
        var underlying = Enum.GetUnderlyingType(enumType);
        object narrowed;
        try { narrowed = Convert.ChangeType(rawValue, underlying, System.Globalization.CultureInfo.InvariantCulture); }
        catch (OverflowException)
        {
            throw new InvalidDataException($"SavedState enum value {rawValue} does not fit {enumType.Name}. The plan file is corrupt.");
        }
        return Enum.ToObject(enumType, narrowed);
    }

    /// <summary>
    /// Resolves a saved enum type name. The writer stores an assembly-qualified name, but the reader never hands file
    /// data to <see cref="Type.GetType(string)"/> (which would load whatever assembly the name says): only the type name
    /// is looked up, and only in this assembly, and only an enum is accepted. Every enum a plan's saved state holds is
    /// one of this library's own (activation and op-configuration enums).
    /// </summary>
    private static Type? ResolveEnumType(string assemblyQualifiedName)
    {
        int comma = assemblyQualifiedName.IndexOf(',');
        var fullName = (comma < 0 ? assemblyQualifiedName : assemblyQualifiedName.Substring(0, comma)).Trim();
        if (fullName.Length == 0 || fullName.IndexOf('[') >= 0) return null; // no generic or array types
        var type = typeof(SavedStateSerializer).Assembly.GetType(fullName, throwOnError: false);
        return type is { IsEnum: true } ? type : null;
    }

    private static Tensor<T> ReadTensorRef<T>(BinaryReader reader, Tensor<T>[] tensorTable)
    {
        int id = reader.ReadInt32();
        // Even though the header carries a checksum, an out-of-range tensor ID
        // here would produce a confusing IndexOutOfRangeException deep in the
        // replay path; surface it as InvalidDataException (same contract the
        // tag switch uses) so corruption is caught at load time by the
        // CompiledPlanLoader try/catch.
        if ((uint)id >= (uint)tensorTable.Length)
        {
            throw new InvalidDataException(
                $"SavedState tensor reference ID {id} is out of range " +
                $"[0, {tensorTable.Length}). The plan file is corrupt.");
        }
        return tensorTable[id];
    }

    private static Tensor<int> ReadInt32Tensor(BinaryReader reader)
    {
        var shape = ReadInt32Array(reader);
        var values = ReadInt32Array(reader);
        long expected = 1;
        foreach (int d in shape)
        {
            if (d < 0)
                throw new InvalidDataException($"SavedState Tensor<int> dimension {d} cannot be negative. The plan file is corrupt.");
            expected *= d;
            if (expected > int.MaxValue)
                throw new InvalidDataException(
                    $"SavedState Tensor<int> shape [{string.Join(",", shape)}] exceeds the largest tensor. The plan file is corrupt.");
        }
        if (expected != values.Length)
            throw new InvalidDataException(
                $"SavedState Tensor<int> holds {values.Length} values for shape [{string.Join(",", shape)}]. The plan file is corrupt.");
        return new Tensor<int>(values, shape);
    }

    private static int[] ReadInt32Array(BinaryReader reader)
    {
        int len = reader.ReadInt32();
        if (len < 0)
            throw new InvalidDataException($"SavedState int[] length {len} cannot be negative. The plan file is corrupt.");
        RequireRemaining(reader, len, sizeof(int), "int[]");
        var arr = new int[len];
        if (len == 0) return arr;
        if (BitConverter.IsLittleEndian)
        {
            ReadLittleEndianBulk(reader, arr.AsSpan());
        }
        else
        {
            for (int i = 0; i < len; i++)
                arr[i] = reader.ReadInt32();
        }
        return arr;
    }

    private static long[] ReadInt64Array(BinaryReader reader)
    {
        int len = reader.ReadInt32();
        if (len < 0)
            throw new InvalidDataException($"SavedState long[] length {len} cannot be negative. The plan file is corrupt.");
        RequireRemaining(reader, len, sizeof(long), "long[]");
        var arr = new long[len];
        if (len == 0) return arr;
        if (BitConverter.IsLittleEndian)
        {
            ReadLittleEndianBulk(reader, arr.AsSpan());
        }
        else
        {
            for (int i = 0; i < len; i++)
                arr[i] = reader.ReadInt64();
        }
        return arr;
    }

    private static bool[] ReadBoolArray(BinaryReader reader)
    {
        int len = reader.ReadInt32();
        if (len < 0)
            throw new InvalidDataException($"SavedState bool[] length {len} cannot be negative. The plan file is corrupt.");
        RequireRemaining(reader, len, sizeof(byte), "bool[]");
        var arr = new bool[len];
        if (len == 0) return arr;
        int chunkLen = Math.Min(len, 65536);
        byte[] chunk = ArrayPool<byte>.Shared.Rent(chunkLen);
        try
        {
            int off = 0;
            while (off < len)
            {
                int toRead = Math.Min(chunkLen, len - off);
                int n = reader.Read(chunk, 0, toRead);
                if (n == 0)
                    throw new EndOfStreamException(
                        $"SavedState bool[] payload was truncated: expected {len} bytes, got {off}.");
                for (int j = 0; j < n; j++)
                    arr[off + j] = chunk[j] != 0;
                off += n;
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(chunk);
        }
        return arr;
    }

    private static void WriteNullableSingle(BinaryWriter writer, float? value)
    {
        writer.Write(value.HasValue);
        if (value.HasValue) writer.Write(value.Value);
    }

    private static float? ReadNullableSingle(BinaryReader reader)
        => reader.ReadBoolean() ? reader.ReadSingle() : null;

    private static FusedActivationParams ReadFusedActivationParams(BinaryReader reader)
    {
        float? alpha = ReadNullableSingle(reader);
        float? beta = ReadNullableSingle(reader);
        float? theta = ReadNullableSingle(reader);
        int slopeLength = reader.ReadInt32();
        if (slopeLength < -1)
            throw new InvalidDataException(
                $"SavedState PReLU slope length {slopeLength} is invalid. The plan file is corrupt.");
        float[]? slopes = null;
        if (slopeLength >= 0)
        {
            RequireRemaining(reader, slopeLength, sizeof(float), "PReLU slope[]");
            slopes = new float[slopeLength];
            if (slopeLength > 0)
            {
                if (BitConverter.IsLittleEndian)
                    ReadLittleEndianBulk(reader, slopes.AsSpan());
                else
                    for (int i = 0; i < slopeLength; i++) slopes[i] = reader.ReadSingle();
            }
        }
        return new FusedActivationParams
        {
            Alpha = alpha,
            Beta = beta,
            Theta = theta,
            PReluSlope = slopes
        };
    }

    private static string ReadString(BinaryReader reader)
    {
        int len = reader.ReadInt32();
        if (len < 0)
            throw new InvalidDataException($"SavedState string length {len} cannot be negative. The plan file is corrupt.");
        RequireRemaining(reader, len, sizeof(byte), "string");
        return ReadUtf8StringPayload(reader, len, "string");
    }

    private static void WriteUtf8String(BinaryWriter writer, string value)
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

    private static string ReadUtf8StringPayload(BinaryReader reader, int len, string label)
    {
        if (len == 0) return string.Empty;
        byte[] buf = ArrayPool<byte>.Shared.Rent(len);
        try
        {
            int off = 0;
            while (off < len)
            {
                int n = reader.Read(buf, off, len - off);
                if (n == 0)
                    throw new InvalidDataException(
                        $"SavedState {label} payload was truncated: expected {len} bytes, got {off}.");
                off += n;
            }
            return Encoding.UTF8.GetString(buf, 0, len);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buf);
        }
    }

    private static void WriteInt32SpanBulk(BinaryWriter writer, ReadOnlySpan<int> span)
    {
        if (span.IsEmpty) return;
        if (BitConverter.IsLittleEndian)
            WriteLittleEndianBulk(writer, span);
        else
            for (int j = 0; j < span.Length; j++) writer.Write(span[j]);
    }

    private static void WriteInt64SpanBulk(BinaryWriter writer, ReadOnlySpan<long> span)
    {
        if (span.IsEmpty) return;
        if (BitConverter.IsLittleEndian)
            WriteLittleEndianBulk(writer, span);
        else
            for (int j = 0; j < span.Length; j++) writer.Write(span[j]);
    }

    private static void WriteSingleSpanBulk(BinaryWriter writer, ReadOnlySpan<float> span)
    {
        if (span.IsEmpty) return;
        if (BitConverter.IsLittleEndian)
            WriteLittleEndianBulk(writer, span);
        else
            for (int j = 0; j < span.Length; j++) writer.Write(span[j]);
    }

    private static void WriteBoolSpanBulk(BinaryWriter writer, ReadOnlySpan<bool> span)
    {
        if (span.IsEmpty) return;
        int len = span.Length;
        int chunkLen = Math.Min(len, 65536);
        byte[] chunk = ArrayPool<byte>.Shared.Rent(chunkLen);
        try
        {
            int off = 0;
            while (off < len)
            {
                int n = Math.Min(chunkLen, len - off);
                for (int j = 0; j < n; j++)
                    chunk[j] = span[off + j] ? (byte)1 : (byte)0;
                writer.Write(chunk, 0, n);
                off += n;
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(chunk);
        }
    }

    private static void WriteLittleEndianBulk<TPrim>(BinaryWriter writer, ReadOnlySpan<TPrim> span)
        where TPrim : unmanaged
    {
        var bytes = MemoryMarshal.AsBytes(span);
#if NET5_0_OR_GREATER
        writer.Write(bytes);
#else
        int total = bytes.Length;
        int chunkLen = Math.Min(total, 65536);
        byte[] chunk = ArrayPool<byte>.Shared.Rent(chunkLen);
        try
        {
            int off = 0;
            while (off < total)
            {
                int n = Math.Min(chunkLen, total - off);
                bytes.Slice(off, n).CopyTo(chunk.AsSpan(0, n));
                writer.Write(chunk, 0, n);
                off += n;
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(chunk);
        }
#endif
    }

    private static void ReadLittleEndianBulk<TPrim>(BinaryReader reader, Span<TPrim> span)
        where TPrim : unmanaged
    {
        var dest = MemoryMarshal.AsBytes(span);
        int total = dest.Length;
#if NET5_0_OR_GREATER
        int off = 0;
        while (off < total)
        {
            int n = reader.Read(dest.Slice(off));
            if (n == 0)
                throw new EndOfStreamException(
                    $"SavedState array payload was truncated: expected {total} bytes, got {off}.");
            off += n;
        }
#else
        int chunkLen = Math.Min(total, 65536);
        byte[] chunk = ArrayPool<byte>.Shared.Rent(chunkLen);
        try
        {
            int off = 0;
            while (off < total)
            {
                int toRead = Math.Min(chunkLen, total - off);
                int n = reader.Read(chunk, 0, toRead);
                if (n == 0)
                    throw new EndOfStreamException(
                        $"SavedState array payload was truncated: expected {total} bytes, got {off}.");
                chunk.AsSpan(0, n).CopyTo(dest.Slice(off, n));
                off += n;
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(chunk);
        }
#endif
    }

    private static byte[] ReadByteArray(BinaryReader reader)
    {
        int len = reader.ReadInt32();
        if (len < 0)
            throw new InvalidDataException($"SavedState byte[] length {len} cannot be negative. The plan file is corrupt.");
        RequireRemaining(reader, len, sizeof(byte), "byte[]");
        var bytes = reader.ReadBytes(len);
        if (bytes.Length != len)
            throw new InvalidDataException(
                $"SavedState byte[] payload was truncated: expected {len} bytes, got {bytes.Length}.");
        return bytes;
    }

    private static void RequireRemaining(
        BinaryReader reader,
        int elementCount,
        int bytesPerElement,
        string payloadName,
        int trailingBytes = 0)
    {
        long requiredBytes;
        try
        {
            requiredBytes = checked((long)elementCount * bytesPerElement + trailingBytes);
        }
        catch (OverflowException ex)
        {
            throw new InvalidDataException(
                $"SavedState {payloadName} length {elementCount} overflows its encoded payload size.", ex);
        }

        Stream stream = reader.BaseStream;
        if (!stream.CanSeek)
        {
            throw new InvalidDataException(
                $"SavedState {payloadName} cannot be validated because the plan stream is not seekable.");
        }

        long remaining = stream.Length - stream.Position;
        if (requiredBytes > remaining)
        {
            throw new InvalidDataException(
                $"SavedState {payloadName} payload is truncated: requires {requiredBytes} byte(s), " +
                $"but only {remaining} remain.");
        }
    }
}
