using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using AiDotNet.Tensors.Engines.Compilation.Serialization;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Export;

/// <summary>A program file is malformed, from a newer format, or names something this runtime will not load.</summary>
public sealed class ProgramFormatException : Exception
{
    /// <summary>Creates the exception.</summary>
    public ProgramFormatException(string message) : base(message) { }

    /// <summary>Creates the exception for a failure <paramref name="inner"/> raised while reading a malformed file.</summary>
    public ProgramFormatException(string message, Exception inner) : base(message, inner) { }
}

/// <summary>
/// The program wire format. Little-endian, deterministic, and closed: the reader accepts only catalog op ids, the
/// element types in <see cref="ElementTypes"/>, and a fixed set of literal tags, so nothing in a file can choose a type
/// or method to load. Every length is checked against the bytes remaining before anything is allocated.
/// </summary>
internal static class ProgramSerializer
{
    internal const uint Magic = 0x504E5441; // "ATNP"
    internal const ushort Version = 2; // 2: compiled targets reference the program's parameters and record its hash

    internal const byte SectionProgram = 1;
    internal const byte SectionTensors = 2;
    internal const byte SectionCompiled = 3;

    private const byte LitNull = 0, LitBool = 1, LitInt = 2, LitLong = 3, LitFloat = 4, LitDouble = 5, LitString = 6,
        LitEnum = 7, LitArray = 8, LitObject = 9;

    // ── Program section ────────────────────────────────────────────────────────────────────────────────────

    internal static byte[] WriteProgram(TensorProgram p)
    {
        using var ms = new MemoryStream();
        using var w = new BinaryWriter(ms, Encoding.UTF8);
        w.Write(p.TracedElementType);
        w.Write(p.OpSetHash);
        w.Write(p.Values.Count);
        foreach (var v in p.Values)
        {
            w.Write((byte)v.Role);
            w.Write(v.ElementType);
            w.Write(v.Container);
            WriteInts(w, v.Shape);
            w.Write(v.Name ?? "");
        }
        WriteInts(w, p.Inputs);
        WriteInts(w, p.Outputs);
        w.Write(p.Symbols.Count);
        foreach (var s in p.Symbols) w.Write(s);
        w.Write(p.InputDimensions.Count);
        foreach (var dims in p.InputDimensions)
        {
            w.Write(dims.Count);
            foreach (var d in dims) WriteSym(w, d);
        }
        w.Write(p.Nodes.Count);
        foreach (var n in p.Nodes)
        {
            w.Write(n.Op.Id);
            w.Write(n.TypeArguments.Count);
            foreach (var t in n.TypeArguments) w.Write(t);
            w.Write(n.Args.Count);
            foreach (var a in n.Args)
            {
                w.Write(a.Name);
                w.Write((byte)a.Kind);
                switch (a.Kind)
                {
                    case ProgramArgKind.Value or ProgramArgKind.ValueList: WriteInts(w, a.Values); break;
                    case ProgramArgKind.Literal: WriteLiteral(w, a.Literal); break;
                    case ProgramArgKind.Symbolic:
                        w.Write((byte)((a.SymbolicIsArray ? SymbolicArrayFlag : 0) | (a.SymbolicIsWide ? SymbolicWideFlag : 0)));
                        var symList = a.Symbolic ?? throw new InvalidOperationException("Symbolic argument is missing its symbolic list.");
                        w.Write(symList.Count);
                        foreach (var s in symList) WriteSym(w, s);
                        break;
                }
            }
            WriteInts(w, n.Outputs);
            w.Write(n.InPlaceInput);
        }
        w.Write(p.Diagnostics.Count);
        foreach (var d in p.Diagnostics) w.Write(d);
        w.Flush();
        return ms.ToArray();
    }

    internal static TensorProgram ReadProgram(byte[] data, Dictionary<int, object> stored)
    {
        var r = new Reader(data);
        string elementType = r.String();
        if (ElementTypes.TypeOf(elementType) is null) throw new ProgramFormatException($"Unknown element type '{elementType}'.");
        string opSetHash = r.String();
        int valueCount = r.Count(4);
        var values = new List<ProgramValue>(valueCount);
        for (int i = 0; i < valueCount; i++)
        {
            var role = (ProgramValueRole)r.Byte();
            if (role > ProgramValueRole.Intermediate) throw new ProgramFormatException($"Value {i} has an unknown role.");
            string et = r.String();
            if (et != "$T" && ElementTypes.TypeOf(et) is null) throw new ProgramFormatException($"Value {i} has unknown element type '{et}'.");
            string container = r.String();
            if (container is not ("Tensor" or "Vector" or "Matrix")) throw new ProgramFormatException($"Value {i} has unknown container '{container}'.");
            var shape = r.Ints();
            var v = new ProgramValue(i, role, et, shape, container);
            var name = r.String();
            if (name.Length > 0) v.Name = name;
            values.Add(v);
        }
        int Id(int id) => id >= 0 && id < valueCount ? id : throw new ProgramFormatException($"Value id {id} is out of range.");

        int[] ReadValidatedIds()
        {
            var ids = r.Ints();
            for (int k = 0; k < ids.Length; k++) Id(ids[k]);
            return ids;
        }

        var inputs = ReadValidatedIds();
        var outputs = ReadValidatedIds();
        int symbolCount = r.Count(1);
        var symbols = new string[symbolCount];
        for (int i = 0; i < symbolCount; i++) symbols[i] = r.String();
        int dimInputs = r.Count(4);
        if (dimInputs != inputs.Length) throw new ProgramFormatException("Input dimension table does not match the inputs.");
        var dims = new SymbolicInt[dimInputs][];
        for (int i = 0; i < dimInputs; i++)
        {
            int rank = r.Count(1);
            dims[i] = new SymbolicInt[rank];
            for (int d = 0; d < rank; d++) dims[i][d] = r.Sym(symbolCount);
        }

        int nodeCount = r.Count(8);
        var nodes = new List<ProgramNode>(nodeCount);
        for (int n = 0; n < nodeCount; n++)
        {
            string opId = r.String();
            var op = EngineOpCatalog.FindRecorded(opId, out var added)
                     ?? throw new ProgramFormatException($"The program uses engine op '{opId}', which this version of AiDotNet.Tensors does not have. Update the package, or re-export the program if it is older.");
            if (!op.IsTraceable) throw new ProgramFormatException($"Engine op '{opId}' cannot be replayed: {op.UntraceableReason}.");
            int typeArgCount = r.Count(1);
            if (typeArgCount != op.GenericArity) throw new ProgramFormatException($"Node {n} ({op.Name}) has {typeArgCount} type arguments; the op takes {op.GenericArity}.");
            var typeArgs = new string[typeArgCount];
            for (int i = 0; i < typeArgCount; i++)
            {
                typeArgs[i] = r.String();
                if (typeArgs[i] != "$T" && ElementTypes.TypeOf(typeArgs[i]) is null)
                    throw new ProgramFormatException($"Node {n} ({op.Name}) names unknown element type '{typeArgs[i]}'.");
            }
            int argCount = r.Count(2);
            int recordedParameters = op.Parameters.Count - added.Length;
            if (argCount != recordedParameters) throw new ProgramFormatException($"Node {n} ({op.Name}) has {argCount} arguments; the op takes {recordedParameters}.");
            var args = new ProgramArg[op.Parameters.Count];
            added.CopyTo(args, argCount);
            for (int i = 0; i < argCount; i++)
            {
                string name = r.String();
                if (name != op.Parameters[i].Name) throw new ProgramFormatException($"Node {n} ({op.Name}) argument {i} is '{name}'; the op's parameter is '{op.Parameters[i].Name}'.");
                var kind = (ProgramArgKind)r.Byte();
                args[i] = kind switch
                {
                    ProgramArgKind.Value => new ProgramArg(name, kind, OneValue(ReadValidatedIds(), n)),
                    ProgramArgKind.ValueList => new ProgramArg(name, kind, ReadValidatedIds()),
                    ProgramArgKind.Literal => new ProgramArg(name, kind, literal: r.Literal(0)),
                    ProgramArgKind.Symbolic => ReadSymbolicArg(r, name, symbolCount),
                    ProgramArgKind.Null or ProgramArgKind.Out => new ProgramArg(name, kind),
                    _ => throw new ProgramFormatException($"Node {n} ({op.Name}) argument '{name}' has an unknown kind."),
                };
            }
            var outs = ReadValidatedIds();
            int inPlace = r.Int();
            if (inPlace != -1) Id(inPlace);
            nodes.Add(new ProgramNode(op, typeArgs, args, outs, inPlace));
        }
        int diagCount = r.Count(1);
        var diagnostics = new List<string>(diagCount);
        for (int i = 0; i < diagCount; i++) diagnostics.Add(r.String());

        var traced = ElementTypes.TypeOf(elementType)!;
        for (int vi = 0; vi < values.Count; vi++)
        {
            var v = values[vi];
            if (v.Role is not (ProgramValueRole.Constant or ProgramValueRole.Parameter)) continue;
            if (!stored.TryGetValue(v.Id, out var tensor)) throw new ProgramFormatException($"Value %{v.Id} ({v.Role}) has no stored tensor.");
            var (storedElement, storedShape) = tensor is UnboundTensor u ? (u.Element, u.Shape) : StoredTypeAndShape(tensor);
            var expectedElement = v.ElementType == "$T" ? traced : ElementTypes.TypeOf(v.ElementType)!;
            if (storedElement != expectedElement || !storedShape.SequenceEqual(v.Shape))
                throw new ProgramFormatException($"The stored tensor for %{v.Id} does not match its declared type and shape.");
            if (tensor is UnboundTensor && v.Role != ProgramValueRole.Parameter)
                throw new ProgramFormatException($"Constant %{v.Id} was stored without its values.");
            if (v.Container == "Vector" && v.Shape.Length != 1 || v.Container == "Matrix" && v.Shape.Length != 2)
                throw new ProgramFormatException($"Value %{v.Id} is a {v.Container} of rank {v.Shape.Length}.");
        }
        foreach (var id in stored.Keys)
            if (id < 0 || id >= valueCount || values[id].Role is not (ProgramValueRole.Constant or ProgramValueRole.Parameter))
                throw new ProgramFormatException($"A stored tensor names %{id}, which is not a constant or parameter.");
        foreach (var id in inputs)
            if (values[id].Role != ProgramValueRole.Input)
                throw new ProgramFormatException($"Input %{id} is not an input value.");
        var available = new HashSet<int>(stored.Keys);
        foreach (var id in inputs)
            if (!available.Add(id)) throw new ProgramFormatException($"Input %{id} is listed more than once.");
        foreach (var value in values)
            if (value.Role == ProgramValueRole.Input && !available.Contains(value.Id))
                throw new ProgramFormatException($"Input %{value.Id} has no input binding.");
        for (int i = 0; i < inputs.Length; i++)
            if (dims[i].Length != values[inputs[i]].Shape.Length)
                throw new ProgramFormatException($"Input {i}'s dimension table has the wrong rank.");
        foreach (var node in nodes)
        {
            ValidateNode(node, values);
            foreach (var arg in node.Args)
                foreach (var id in arg.Values)
                    if (!available.Contains(id))
                        throw new ProgramFormatException($"Node {node.Op.Name} reads %{id} before it is defined.");
            foreach (var id in node.Outputs)
                if (!available.Add(id))
                    throw new ProgramFormatException($"Node {node.Op.Name} redefines %{id}.");
        }
        foreach (var id in outputs)
            if (!available.Contains(id))
                throw new ProgramFormatException($"Output %{id} has no definition.");

        return new TensorProgram(elementType, values, nodes, inputs, outputs, stored, dims, symbols, diagnostics) { OpSetHash = opSetHash };
    }

    private static (Type Element, int[] Shape) StoredTypeAndShape(object tensor)
    {
        var (_, element, shape) = TensorValues.Describe(tensor);
        return (element, shape);
    }

    // The outputs a node lists must be the ones its op produces (one per returned tensor, out tensor and in-place
    // target), and an in-place target must be the value passed to the parameter the op writes: replay indexes both.
    private static void ValidateNode(ProgramNode node, List<ProgramValue> values)
    {
        var op = node.Op;
        int fixedOutputs = op.Parameters.Count(p => p.Kind == EngineValueKind.OutTensor) + (node.InPlaceInput >= 0 ? 1 : 0);
        int returned = node.Outputs.Count - fixedOutputs;
        bool ok = op.ReturnKind switch
        {
            EngineValueKind.Void => returned == 0,
            EngineValueKind.TensorArray or EngineValueKind.TensorList or EngineValueKind.TensorTuple => returned >= 0,
            _ => returned == 1,
        };
        if (!ok) throw new ProgramFormatException($"Node {op.Name} lists {node.Outputs.Count} outputs, which its op does not produce.");
        if (node.InPlaceInput >= 0)
        {
            if (op.InPlaceParameter < 0) throw new ProgramFormatException($"Node {op.Name} writes a value in place, which its op does not.");
            var arg = node.Args[op.InPlaceParameter];
            if (arg.Kind != ProgramArgKind.Value || arg.Values[0] != node.InPlaceInput)
                throw new ProgramFormatException($"Node {op.Name} names in-place value %{node.InPlaceInput}, which is not the value it writes.");
        }
        foreach (var output in node.Outputs)
            if (values[output].Role != ProgramValueRole.Intermediate)
                throw new ProgramFormatException($"Node {op.Name} writes %{output}, which is not an intermediate value.");
    }

    private static int[] OneValue(int[] ids, int node) =>
        ids.Length == 1 ? ids : throw new ProgramFormatException($"Node {node} has a single-value argument with {ids.Length} values.");

    private const int SymbolicArrayFlag = 1;
    private const int SymbolicWideFlag = 2;

    private static ProgramArg ReadSymbolicArg(Reader r, string name, int symbolCount)
    {
        byte flags = r.Byte();
        if ((flags & ~(SymbolicArrayFlag | SymbolicWideFlag)) != 0)
            throw new ProgramFormatException($"Symbolic argument '{name}' has unknown flags 0x{flags:X2}.");
        bool isArray = (flags & SymbolicArrayFlag) != 0;
        bool isWide = (flags & SymbolicWideFlag) != 0;
        int count = r.Count(9);
        var syms = new SymbolicInt[count];
        for (int i = 0; i < count; i++) syms[i] = r.Sym(symbolCount);
        return new ProgramArg(name, ProgramArgKind.Symbolic, symbolic: syms, symbolicIsArray: isArray, symbolicIsWide: isWide);
    }

    private static void WriteSym(BinaryWriter w, SymbolicInt s)
    {
        w.Write(s.Symbol);
        w.Write(s.Scale);
        w.Write(s.Offset);
    }

    private static void WriteInts(BinaryWriter w, IReadOnlyList<int> values)
    {
        int count = values.Count;
        w.Write(count);
        for (int i = 0; i < count; i++) w.Write(values[i]);
    }

    private static void WriteLiteral(BinaryWriter w, object? v)
    {
        switch (v)
        {
            case null: w.Write(LitNull); break;
            case bool b: w.Write(LitBool); w.Write(b); break;
            case int i: w.Write(LitInt); w.Write(i); break;
            case long l: w.Write(LitLong); w.Write(l); break;
            case float f: w.Write(LitFloat); w.Write(f); break;
            case double d: w.Write(LitDouble); w.Write(d); break;
            case string s: w.Write(LitString); w.Write(s); break;
            case EnumLiteral e: w.Write(LitEnum); w.Write(e.Member); break;
            case Array arr:
                w.Write(LitArray);
                w.Write(ElementTag(arr.GetType().GetElementType()!));
                w.Write(arr.Length);
                foreach (var item in arr) WriteLiteral(w, item);
                break;
            default: throw new NotSupportedException($"A literal of type {v.GetType().Name} cannot be saved.");
        }
    }

    private static byte ElementTag(Type t) =>
        t == typeof(bool) ? LitBool : t == typeof(int) ? LitInt : t == typeof(long) ? LitLong : t == typeof(float) ? LitFloat
        : t == typeof(double) ? LitDouble : t == typeof(string) ? LitString : t.IsArray ? LitArray : LitObject;

    private static Type TagType(byte tag) => tag switch
    {
        LitBool => typeof(bool), LitInt => typeof(int), LitLong => typeof(long), LitFloat => typeof(float),
        LitDouble => typeof(double), LitString => typeof(string), LitArray or LitObject => typeof(object),
        _ => throw new ProgramFormatException($"Unknown array element tag {tag}."),
    };

    // ── Tensor section ─────────────────────────────────────────────────────────────────────────────────────

    internal static byte[] WriteTensors(IReadOnlyDictionary<int, object> stored, ISet<int>? shapeOnly = null)
    {
        using var ms = new MemoryStream();
        using var w = new BinaryWriter(ms, Encoding.UTF8);
        w.Write(stored.Count);
        foreach (var kv in stored.OrderBy(k => k.Key))
        {
            if (kv.Value is UnboundTensor placeholder)
            {
                // Loaded by shape only and not bound since: still shape only.
                w.Write(kv.Key);
                w.Write(ElementTypes.KeyOf(placeholder.Element)!);
                WriteInts(w, placeholder.Shape);
                w.Write(false);
                continue;
            }
            var element = kv.Value.GetType().GetGenericArguments()[0];
            var key = ElementTypes.KeyOf(element) ?? throw new NotSupportedException($"Element type {element.Name} cannot be saved.");
            w.Write(kv.Key);
            w.Write(key);
            var (bytes, shape) = ((byte[], int[]))Generic(nameof(TensorBytes), element).Invoke(null, new[] { kv.Value })!;
            WriteInts(w, shape);
            bool withData = shapeOnly is null || !shapeOnly.Contains(kv.Key);
            w.Write(withData);
            if (!withData) continue;
            w.Write(bytes.Length);
            w.Write(bytes);
        }
        w.Flush();
        return ms.ToArray();
    }

    internal static Dictionary<int, object> ReadTensors(byte[] data, HashSet<int> unbound, long maxUnboundElements = long.MaxValue)
    {
        var r = new Reader(data);
        int count = r.Count(11);
        var result = new Dictionary<int, object>(count);
        long unboundElements = 0;
        for (int i = 0; i < count; i++)
        {
            int id = r.Int();
            if (result.ContainsKey(id)) throw new ProgramFormatException($"Stored tensor %{id} appears twice.");
            string key = r.String();
            var element = ElementTypes.TypeOf(key) ?? throw new ProgramFormatException($"Stored tensor %{id} has unknown element type '{key}'.");
            var shape = r.Ints();
            // A dimension product above int.MaxValue is not a tensor this runtime can hold; checking each step keeps
            // the product from overflowing a long as well.
            long elements = 1;
            foreach (var d in shape)
            {
                if (d < 0) throw new ProgramFormatException($"Stored tensor %{id} has a negative dimension.");
                elements *= d;
                if (elements > int.MaxValue) throw new ProgramFormatException($"Stored tensor %{id} has more elements than a tensor can hold.");
            }
            if (!r.Bool())
            {
                // Saved without values: nothing is allocated (a shape-only entry costs the file a few bytes, so
                // materializing it would let a tiny file ask for gigabytes). The caller binds the real tensor.
                unboundElements += elements;
                if (unboundElements > maxUnboundElements)
                    throw new ProgramFormatException($"The program declares more than {maxUnboundElements} unbound parameter elements.");
                unbound.Add(id);
                result[id] = new UnboundTensor(element, shape);
                continue;
            }
            int length = r.Count(1);
            if (elements * StoredSize(element) != length) throw new ProgramFormatException($"Stored tensor %{id} has {length} bytes for {elements} elements.");
            var bytes = r.Bytes(length);
            result[id] = Generic(nameof(TensorFromBytes), element).Invoke(null, new object[] { bytes, shape })!;
        }
        return result;
    }

    // Half is stored as float32 everywhere so files are identical across target frameworks (the .NET Framework Half
    // shim is float-backed).
    private static int StoredSize(Type t) => t == typeof(Half) ? 4 : t == typeof(bool) ? 1 : Marshal.SizeOf(t);

    private static (byte[], int[]) TensorBytes<T>(Tensor<T> t)
    {
        var span = t.Contiguous().AsSpan();
        if (typeof(T) == typeof(Half))
        {
            var floats = new float[span.Length];
            var halves = (Half[])(object)span.ToArray();
            for (int i = 0; i < floats.Length; i++) floats[i] = (float)halves[i];
            return (MemoryMarshal.AsBytes(floats.AsSpan()).ToArray(), t._shape.ToArray());
        }
        return (BytesOf(span), t._shape.ToArray());
    }

    private static byte[] BytesOf<T>(ReadOnlySpan<T> span) =>
        (byte[])Generic(nameof(BytesOfStruct), typeof(T)).Invoke(null, new object[] { span.ToArray() })!;

    private static byte[] BytesOfStruct<T>(T[] data) where T : struct => MemoryMarshal.AsBytes(data.AsSpan()).ToArray();

    private static T[] StructsOf<T>(byte[] bytes) where T : struct => MemoryMarshal.Cast<byte, T>(bytes.AsSpan()).ToArray();

    private static Tensor<T> TensorFromBytes<T>(byte[] bytes, int[] shape)
    {
        if (typeof(T) == typeof(float))
            return new Tensor<T>((T[])(object)StructsOf<float>(bytes), shape);
        if (typeof(T) == typeof(double))
            return new Tensor<T>((T[])(object)StructsOf<double>(bytes), shape);
        if (typeof(T) == typeof(int))
            return new Tensor<T>((T[])(object)StructsOf<int>(bytes), shape);
        if (typeof(T) == typeof(long))
            return new Tensor<T>((T[])(object)StructsOf<long>(bytes), shape);
        if (typeof(T) == typeof(Half))
        {
            var floats = MemoryMarshal.Cast<byte, float>(bytes.AsSpan());
            var halves = new Half[floats.Length];
            for (int i = 0; i < halves.Length; i++) halves[i] = (Half)floats[i];
            return new Tensor<T>((T[])(object)halves, shape);
        }
        var dataObj = Generic(nameof(StructsOf), typeof(T)).Invoke(null, new object[] { bytes });
        if (dataObj is not T[] data)
            throw new ProgramFormatException($"Failed to materialize tensor data for element type '{typeof(T).Name}'.");
        return new Tensor<T>(data, shape);
    }

    private static MethodInfo Generic(string name, Type t) =>
        typeof(ProgramSerializer).GetMethod(name, BindingFlags.NonPublic | BindingFlags.Static)!.MakeGenericMethod(t);

    // ── Bounded reader ─────────────────────────────────────────────────────────────────────────────────────

    internal sealed class Reader
    {
        private readonly byte[] _data;
        private int _pos;
        private const int MaxDepth = 4;

        internal Reader(byte[] data) => _data = data;

        internal int Remaining => _data.Length - _pos;

        private void Need(long n)
        {
            if (n < 0 || _pos + n > _data.Length) throw new ProgramFormatException("The program file is truncated or a length is corrupt.");
        }

        internal byte Byte() { Need(1); return _data[_pos++]; }
        internal bool Bool() => Byte() != 0;
        internal int Int() { Need(4); int v = BitConverter.ToInt32(_data, _pos); _pos += 4; return v; }
        internal long Long() { Need(8); long v = BitConverter.ToInt64(_data, _pos); _pos += 8; return v; }
        internal float Float() { Need(4); float v = BitConverter.ToSingle(_data, _pos); _pos += 4; return v; }
        internal double Double() { Need(8); double v = BitConverter.ToDouble(_data, _pos); _pos += 8; return v; }

        /// <summary>A count whose items take at least <paramref name="minItemBytes"/> each, checked against what is left.</summary>
        internal int Count(int minItemBytes)
        {
            int n = Int();
            if (n < 0 || (long)n * minItemBytes > _data.Length - _pos) throw new ProgramFormatException("A count in the program file is corrupt.");
            return n;
        }

        internal byte[] Bytes(int n) { Need(n); var b = new byte[n]; Buffer.BlockCopy(_data, _pos, b, 0, n); _pos += n; return b; }

        internal string String()
        {
            // BinaryWriter's 7-bit encoded length prefix.
            int len = 0, shift = 0;
            byte b;
            do
            {
                if (shift > 28) throw new ProgramFormatException("A string length in the program file is corrupt.");
                b = Byte();
                len |= (b & 0x7F) << shift;
                shift += 7;
            } while ((b & 0x80) != 0);
            Need(len);
            var s = Encoding.UTF8.GetString(_data, _pos, len);
            _pos += len;
            return s;
        }

        internal int[] Ints()
        {
            int n = Count(4);
            var a = new int[n];
            if (n > 0 && BitConverter.IsLittleEndian)
            {
                int byteCount = n * sizeof(int);
                Buffer.BlockCopy(_data, _pos, a, 0, byteCount);
                _pos += byteCount;
                return a;
            }
            for (int i = 0; i < n; i++) a[i] = Int();
            return a;
        }

        internal SymbolicInt Sym(int symbolCount)
        {
            int s = Int();
            if (s < -1 || s >= symbolCount) throw new ProgramFormatException($"Symbol {s} is out of range.");
            return new SymbolicInt(s, Long(), Long());
        }

        internal object? Literal(int depth)
        {
            if (depth > MaxDepth) throw new ProgramFormatException("Literals are nested too deeply.");
            byte tag = Byte();
            switch (tag)
            {
                case LitNull: return null;
                case LitBool: return Bool();
                case LitInt: return Int();
                case LitLong: return Long();
                case LitFloat: return Float();
                case LitDouble: return Double();
                case LitString: return String();
                case LitEnum: return new EnumLiteral(String());
                case LitArray:
                    var elemType = TagType(Byte());
                    int n = Count(1);
                    var arr = Array.CreateInstance(elemType, n);
                    for (int i = 0; i < n; i++)
                    {
                        var item = Literal(depth + 1);
                        if (item is not null && elemType != typeof(object) && item.GetType() != elemType)
                            throw new ProgramFormatException("An array literal mixes element types.");
                        arr.SetValue(item, i);
                    }
                    return arr;
                default: throw new ProgramFormatException($"Unknown literal tag {tag}.");
            }
        }
    }
}
