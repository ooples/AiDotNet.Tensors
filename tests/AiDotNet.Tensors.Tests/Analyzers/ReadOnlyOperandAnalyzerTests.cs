#if NET10_0_OR_GREATER
using System;
using System.Collections.Immutable;
using System.IO;
using System.Linq;
using AiDotNet.Tensors.Analyzers;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Diagnostics;
using Xunit;

namespace AiDotNet.Tensors.Tests.Analyzers;

/// <summary>
/// TENS0050-TENS0052 against stand-in types. Each write case is a way a leaf kernel could reach a copy-on-write peer's
/// storage through an array or pointer it was handed for reading; each read case is a form the SIMD kernels use and
/// must keep compiling.
/// </summary>
public sealed class ReadOnlyOperandAnalyzerTests
{
    private const string Stubs = @"
using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using AiDotNet.Tensors.Helpers;
/*TOP*/
namespace AiDotNet.Tensors.Helpers
{
    [AttributeUsage(AttributeTargets.Parameter | AttributeTargets.Field)] internal sealed class ReadOnlyOperandAttribute : Attribute { }
    internal static class ReadOnlyKernelArray { internal static T[] Of<T>(ReadOnlyMemory<T> m) => m.ToArray(); }
}
namespace AiDotNet.Tensors.LinearAlgebra
{
    public sealed class Tensor<T>
    {
        internal T[] GetDataArray() => new T[1];
        internal ReadOnlyMemory<T> ReadFlattened() => default;
        public int Length => 1;
    }
}
namespace Probe
{
    using AiDotNet.Tensors.LinearAlgebra;
    internal static unsafe class Kernels
    {
        internal static void Leaf([ReadOnlyOperand] float[] x, float[] y, int n) { /*LEAF*/ }
        internal static void Sink(float[] anything) { }
        internal static void Unmarked(float[] x, float[] y, int n) { }
        internal static void PtrLeaf([ReadOnlyOperand] float* x, int n) { }
        internal static float Sum(ReadOnlySpan<float> s) => 0f;
        internal static void Op(Tensor<float> t, float[] y) { /*OP*/ }
    }
}";

    private static ImmutableArray<Diagnostic> Analyze(string? leaf = null, string? op = null, string? extra = null, string? top = null)
    {
        string source = Stubs.Replace("/*TOP*/", top ?? "").Replace("/*LEAF*/", leaf ?? "").Replace("/*OP*/", op ?? "") + (extra ?? "");
        var references = ((string?)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") ?? "")
            .Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries)
            .Where(p => Path.GetFileName(p).StartsWith("System.", StringComparison.Ordinal)
                        || Path.GetFileName(p) is "netstandard.dll" or "mscorlib.dll")
            .Select(p => MetadataReference.CreateFromFile(p));
        var compilation = CSharpCompilation.Create("ReadOnlyOperandProbe",
            new[] { CSharpSyntaxTree.ParseText(source) }, references,
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary, allowUnsafe: true,
                nullableContextOptions: NullableContextOptions.Disable));
        Assert.Empty(compilation.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error));
        return compilation.WithAnalyzers(ImmutableArray.Create<DiagnosticAnalyzer>(new ReadOnlyOperandAnalyzer()))
            .GetAnalyzerDiagnosticsAsync().GetAwaiter().GetResult();
    }

    [Theory]
    [InlineData("if (ReferenceEquals(s, y)) s = new ReadOnlySpan<float>(s, 0, 1).ToArray(); y[0] = s[0];", null)]
    [InlineData("s[0] = 1f;", "element store")]
    [InlineData("Kernels.Sink(s);", "not [ReadOnlyOperand]")]
    public void RefArrayParameter_IsTheArray(string body, string? misuse)
    {
        var hit = Analyze(extra: "namespace Probe { internal static class RefKernels { internal static void Detach([ReadOnlyOperand] ref float[] s, float[] y) { "
                                 + body + " } } }");
        if (misuse is null) Assert.DoesNotContain(hit, d => d.Id.StartsWith("TENS005", StringComparison.Ordinal));
        else Assert.Contains(hit, d => d.Id == "TENS0050" && d.GetMessage().Contains(misuse, StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("interface IUp { void Up([ReadOnlyOperand] float[] d); } class Uploader : IUp { public void Up(float[] d) { } }", true)]
    [InlineData("interface IUp { void Up([ReadOnlyOperand] float[] d); } class Uploader : IUp { void IUp.Up(float[] d) { } }", true)]
    [InlineData("abstract class B { public abstract void Up([ReadOnlyOperand] float[] d); } class D : B { public override void Up(float[] d) { } }", true)]
    [InlineData("interface IUp { void Up([ReadOnlyOperand] float[] d); } class Uploader : IUp { public void Up([ReadOnlyOperand] float[] d) { } }", false)]
    [InlineData("interface IUp { void Up(float[] d); } class Uploader : IUp { public void Up([ReadOnlyOperand] float[] d) { } }", false)]
    public void Implementation_MustRepeatTheAnnotation(string types, bool reported)
    {
        var hit = Analyze(extra: "namespace Probe { " + types + " }");
        Assert.Equal(reported, hit.Any(d => d.Id == "TENS0053"));
    }

    [Theory]
    [InlineData("internal void Keep([ReadOnlyOperand] float[] x) { _held = x; } internal float First() => _held is { } h ? h[0] : 0f;", null)]
    [InlineData("internal void Keep([ReadOnlyOperand] float[] x) { _held = x; } internal void Poke() { if (_held is { } h) h[0] = 1f; }", "element store")]
    [InlineData("internal void Keep([ReadOnlyOperand] float[] x) { _held = x; } internal void Leak(Holder other) { other._plain = _held; }", "stored outside")]
    [InlineData("internal void Keep([ReadOnlyOperand] float[] x) { _plain = x; }", "stored outside")]
    [InlineData("internal float Peek(Holder other) => other._held is { } h ? h[0] : 0f; internal void Poke(Holder other) { if (other._held is { } h) h[1] = 2f; }", "element store")]
    public void ReadOnlyField_IsTrackedWhereverRead(string members, string? misuse)
    {
        var hit = Analyze(extra: "namespace Probe { internal sealed class Holder { [ReadOnlyOperand] internal float[]? _held; internal float[]? _plain; "
                                 + members + " } }");
        if (misuse is null) Assert.DoesNotContain(hit, d => d.Id.StartsWith("TENS005", StringComparison.Ordinal));
        else Assert.Contains(hit, d => d.Id == "TENS0050" && d.GetMessage().Contains(misuse, StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("static void Call(delegate* unmanaged<float*, float*, void> f, [ReadOnlyOperand] float* a, float* c) => f(a, c); static void Use(float[] x, float[] c) { fixed (float* pa = x) fixed (float* pc = c) Call(null, pa, pc); }", null)]
    [InlineData("static void Call(delegate* unmanaged<float*, float*, void> f, [ReadOnlyOperand] float* a, float* c) { f(a, c); }", null)]
    [InlineData("static void Call(delegate* unmanaged<float*, float*, void> f, [ReadOnlyOperand] float* a, float* c) { f(a + 1, c); }", "function pointer")]
    [InlineData("static void Call(delegate* unmanaged<float*, float*, void> f, [ReadOnlyOperand] float* a, float* c) { c[0] = 0; f(a, c); }", "function pointer")]
    [InlineData("static long Dist([ReadOnlyOperand] float* a, float* b) => a - b;", null)]
    [InlineData("static float Rd([ReadOnlyOperand] float* a) => Unsafe.ReadUnaligned<float>(ref Unsafe.AsRef<byte>(a));", null)]
    [InlineData("static void Wr([ReadOnlyOperand] float* a) { Unsafe.AsRef<float>(a) = 1f; }", "written")]
    [InlineData("static string S([ReadOnlyOperand] byte* a, int n) => System.Text.Encoding.UTF8.GetString(a, n);", null)]
    [InlineData("static int U([ReadOnlyOperand] byte* a, int n) { using var s = new System.IO.UnmanagedMemoryStream(a, n); return s.ReadByte(); }", null)]
    [InlineData("static void U([ReadOnlyOperand] byte* a, int n) { using var s = new System.IO.UnmanagedMemoryStream(a, n, n, System.IO.FileAccess.ReadWrite); }", "not [ReadOnlyOperand]")]
    [InlineData("static float[]? W(System.Memory<float> m) => MemoryMarshal.TryGetArray((System.ReadOnlyMemory<float>)m, out var s) ? s.Array : null;", null)]
    [InlineData("static float[]? R(System.ReadOnlyMemory<float> m) => MemoryMarshal.TryGetArray((System.ReadOnlyMemory<float>)m, out var s) ? s.Array : null;", "MemoryMarshal.TryGetArray")]
    [InlineData("static float[]? O(object m) => MemoryMarshal.TryGetArray((System.ReadOnlyMemory<float>)m, out var s) ? s.Array : null;", "MemoryMarshal.TryGetArray")]
    [InlineData("interface IOwner { int Find(); } static int K([ReadOnlyOperand] object key) => key is IOwner o ? o.Find() : 0;", null)]
    [InlineData("static void K([ReadOnlyOperand] object key) { if (key is System.Collections.IList l) l[0] = 1; }", "written")]
    [InlineData("static void K([ReadOnlyOperand] object key) { if (key is System.Collections.Generic.IList<float> l) l[0] = 1; }", "written")]
    [InlineData("static void K([ReadOnlyOperand] object key) { if (key is float[] a) a[0] = 1; }", "written")]
    public void NativeAndPointerCases(string member, string? misuse)
    {
        var hit = Analyze(extra: "namespace Probe { internal static unsafe class Native { " + member + " } }");
        if (misuse is null) Assert.DoesNotContain(hit, d => d.Id.StartsWith("TENS005", StringComparison.Ordinal));
        else Assert.Contains(hit, d => d.Id == "TENS0050" && d.GetMessage().Contains(misuse, StringComparison.Ordinal));
    }

    // A ReadOnlySpan/ReadOnlyMemory is compiler-enforced except through the escape hatches that hand back writable
    // access; each is followed (or, for an unwrap to an array, refused) like an unwrapped tensor array.
    [Theory]
    [InlineData("float s = 0; ref float r = ref MemoryMarshal.GetReference(ro); for (int i = 0; i < ro.Length; i++) s += Unsafe.Add(ref r, i); y[0] = s;", null)]
    [InlineData("y[0] = Vector256.LoadUnsafe(ref MemoryMarshal.GetReference(ro)).GetElement(0);", null)]
    [InlineData("fixed (float* p = ro) { y[0] = p[0]; Kernels.PtrLeaf(p, ro.Length); }", null)]
    [InlineData("using (var h = rm.Pin()) { float* p = (float*)h.Pointer; y[0] = p[0]; }", null)]
    [InlineData("MemoryMarshal.GetReference(ro) = 1f;", "written")]
    [InlineData("Unsafe.Add(ref MemoryMarshal.GetReference(ro), 1) = 1f;", "written")]
    [InlineData("fixed (float* p = ro) { p[0] = 1f; }", "element store")]
    [InlineData("fixed (float* p = ro) { Kernels.Unmarked(null, y, (int)(long)p); }", "integer address")]
    [InlineData("using (var h = rm.Pin()) { ((float*)h.Pointer)[0] = 1f; }", "element store")]
    [InlineData("if (MemoryMarshal.TryGetArray(rm, out var seg)) y[0] = seg.Array is { } a ? a[0] : 0f;", "TryGetArray")]
    [InlineData("var w = MemoryMarshal.AsMemory(rm); y[0] = w.Span[0];", "AsMemory")]
    public void ReadOnlyViewEscapes_AreFollowed(string body, string? misuse)
    {
        var hit = Analyze(extra: "namespace Probe { internal static unsafe class Views { internal static void Run(ReadOnlySpan<float> ro, ReadOnlyMemory<float> rm, float[] y) { "
                                 + body + " } } }");
        if (misuse is null) Assert.DoesNotContain(hit, d => d.Id.StartsWith("TENS005", StringComparison.Ordinal));
        else Assert.Contains(hit, d => d.Id == "TENS0050" && d.GetMessage().Contains(misuse, StringComparison.Ordinal));
    }

    private static string Ids(ImmutableArray<Diagnostic> d) =>
        string.Join("; ", d.Select(x => x.Id + " " + x.GetMessage()));

    [Fact]
    public void TheStubsAsWritten_ReportNothing() => Assert.Empty(Analyze());

    [Theory]
    [InlineData("for (int i = 0; i < n; i++) y[i] += x[i] * 2f;")]
    [InlineData("var v = new Vector<float>(x, 0); v.CopyTo(y, 0);")]
    [InlineData("float s = 0; foreach (var e in x) s += e; y[0] = s + x.Length;")]
    [InlineData("y[0] = Kernels.Sum(x);")]
    [InlineData("ReadOnlySpan<float> s = x; y[0] = s[0];")]
    [InlineData("y[0] = Kernels.Sum(x.AsSpan(1));")]
    [InlineData("Array.Copy(x, 0, y, 0, n); Buffer.BlockCopy(x, 0, y, 0, 4 * n); x.CopyTo(y, 0);")]
    [InlineData("var alias = x; y[0] = alias[1];")]
    [InlineData("fixed (float* p = x) { float* end = p + n; for (float* q = p; q < end; q++) y[0] += *q; Kernels.PtrLeaf(p + 1, n); }")]
    [InlineData("fixed (float* p = x) { var v = Avx.LoadVector256(p + 8); var w = Vector256.Load(p); y[0] = v.GetElement(0) + w.GetElement(0); }")]
    [InlineData("fixed (float* p = &x[4]) { y[0] = p[0] + p[-1]; }")]
    [InlineData("ref float r0 = ref MemoryMarshal.GetArrayDataReference(x); var v = Unsafe.ReadUnaligned<Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref r0, 8))); y[0] = v[0] + Unsafe.Add(ref r0, 1);")]
    [InlineData("var v = Vector256.LoadUnsafe(ref x[0]); y[0] = v.GetElement(0);")]
    [InlineData("Kernels.Leaf(x, y, n); System.Threading.Tasks.Parallel.For(0, n, i => y[i] = x[i]);")]
    [InlineData("for (int i = 0; i < n; i++) Kernels.Leaf(x!, y, i); System.Threading.Tasks.Parallel.For(0, n, i => Kernels.Leaf(x!, y, i));")]
    [InlineData("fixed (float* p = x) { nint a = (nint)p; System.Threading.Tasks.Parallel.For(0, n, i => { float* q = (float*)(a + i * 4); y[i] = *q; }); }")]
    [InlineData("fixed (float* p = x) { IntPtr a = (IntPtr)p; float* q = (float*)a.ToPointer(); y[0] = q[0]; }")]
    [InlineData("var t = new System.Runtime.CompilerServices.ConditionalWeakTable<float[], object>(); t.Remove(x); t.Add(x, new object()); t.TryGetValue(x, out _);")]
    [InlineData("var w = new WeakReference<float[]>(x); w.SetTarget(x); if (w.TryGetTarget(out var k) && ReferenceEquals(k, x)) y[0] = 1f;")]
    [InlineData("var d = new System.Collections.Concurrent.ConcurrentDictionary<object, int>(); d.TryAdd(x, 1); d[x] = 2; d.AddOrUpdate(x, 3, (_, v) => v);")]
    [InlineData("var h = GCHandle.Alloc(x, GCHandleType.Pinned); try { float* p = (float*)h.AddrOfPinnedObject(); y[0] = p[0]; } finally { if (h.IsAllocated) h.Free(); }")]
    [InlineData("IntPtr dst = Marshal.AllocHGlobal(4 * n); Marshal.Copy(x, 0, dst, n); Marshal.FreeHGlobal(dst);")]
    [InlineData("var d = new System.Collections.Generic.Dictionary<float[], int>(); if (d.TryGetValue(x, out var v) || d.ContainsKey(x)) d.Remove(x); y[0] = System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(x);")]
    [InlineData("if (x == null || x is null || n > x.Length) return; y[0] = x[0];")]
    [InlineData("if (x is null) throw new ArgumentNullException(nameof(x)); y[0] = x[0];")]
    [InlineData("if (x is float[] f) y[0] = f[1];")]
    public void Reads_AreAllowed(string leaf) => Assert.True(Analyze(leaf: leaf).IsEmpty, Ids(Analyze(leaf: leaf)));

    [Theory]
    [InlineData("x[0] = 1f;", "element store")]
    [InlineData("x[1] += 1f;", "element store")]
    [InlineData("x[2]++;", "increment")]
    [InlineData("var alias = x; alias[0] = 0f;", "element store")]
    [InlineData("Kernels.Sink(x);", "not [ReadOnlyOperand]")]
    [InlineData("Kernels.Unmarked(y, x, n);", "not [ReadOnlyOperand]")]
    [InlineData("Array.Copy(y, x, n);", "not [ReadOnlyOperand]")]
    [InlineData("Array.Clear(x, 0, n);", "not [ReadOnlyOperand]")]
    [InlineData("Span<float> s = x; s[0] = 1f;", "writable Span")]
    [InlineData("x.AsSpan().Fill(0f);", "writable Span")]
    [InlineData("new Vector<float>(1f).CopyTo(x, 0);", "not [ReadOnlyOperand]")]
    [InlineData("fixed (float* p = x) { *p = 1f; }", "element store")]
    [InlineData("fixed (float* p = x) { p[3] = 1f; }", "element store")]
    [InlineData("fixed (float* p = x) { float* q = p + 4; *q = 1f; }", "element store")]
    [InlineData("fixed (float* p = x) { Avx.Store(p, Vector256<float>.Zero); }", "not [ReadOnlyOperand]")]
    [InlineData("fixed (float* p = x) { Unsafe.Write(p, 1f); }", "not [ReadOnlyOperand]")]
    [InlineData("fixed (float* p = x) { Buffer.MemoryCopy(p, p + 4, 16, 16); }", "not [ReadOnlyOperand]")]
    [InlineData("fixed (float* p = x) { long a = (long)p; }", "integer address")]
    [InlineData("ref float r = ref x[0]; r = 2f;", "element store")]
    [InlineData("Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(x), 3) = 2f;", "element store")]
    [InlineData("Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref x[0]), 1f);", "not [ReadOnlyOperand]")]
    [InlineData("Vector256<float>.Zero.StoreUnsafe(ref x[0]);", "not [ReadOnlyOperand]")]
    [InlineData("System.Threading.Interlocked.Exchange(ref x[0], 1f);", "not [ReadOnlyOperand]")]
    [InlineData("Unsafe.AsRef(in x[0]) = 1f;", "made writable")]
    [InlineData("s_keep = x;", "stored outside")]
    [InlineData("var h = GCHandle.Alloc(x, GCHandleType.Pinned); float* p = (float*)h.AddrOfPinnedObject(); p[0] = 1f; h.Free();", "element store")]
    [InlineData("var h = GCHandle.Alloc(x, GCHandleType.Pinned); object o = h.Target; h.Free();", "Target")]
    [InlineData("var buf = new float[n]; fixed (float* p = x) Marshal.Copy((IntPtr)p, buf, 0, n); Marshal.Copy(buf, 0, (IntPtr)0, n); fixed (float* q = x) Marshal.Copy(buf, 0, (IntPtr)q, n);", "not [ReadOnlyOperand]")]
    [InlineData("fixed (float* p = x) { nint a = (nint)p; *(float*)(a + 4) = 1f; }", "element store")]
    [InlineData("fixed (float* p = x) { long a = (long)p; }", "integer address")]
    [InlineData("fixed (float* p = x) { nint a = (nint)p; long b = a.ToInt64(); }", "ToInt64")]
    [InlineData("var d = new System.Collections.Generic.Dictionary<float[], int>(); d.Add(x, 1);", "not [ReadOnlyOperand]")]
    [InlineData("var d = new System.Collections.Generic.Dictionary<float[], int>(); d[x] = 1;", "passed to 'key'")]
    [InlineData("if (x is float[] f) f[0] = 2f;", "element store")]
    [InlineData("object o = x; if (o is float[] { Length: > 0 } g) g[0] = 2f;", "element store")]
    public void Writes_AreErrors(string leaf, string misuse)
    {
        var hit = Analyze(leaf: leaf.Replace("s_keep", "Probe.Holder.Keep"), extra: "namespace Probe { internal static class Holder { internal static float[] Keep; } }");
        Assert.True(hit.Any(d => d.Id == "TENS0050" && d.GetMessage().Contains(misuse, StringComparison.Ordinal)), Ids(hit));
        Assert.All(hit, d => Assert.Equal(DiagnosticSeverity.Error, d.Severity));
    }

    [Theory]
    [InlineData("Kernels.Leaf(ReadOnlyKernelArray.Of(t.ReadFlattened()), y, 1);")]
    [InlineData("var a = ReadOnlyKernelArray.Of(t.ReadFlattened()); float s = 0; for (int i = 0; i < t.Length; i++) s += a[i]; y[0] = s;")]
    [InlineData("var a = (float[])(object)ReadOnlyKernelArray.Of(t.ReadFlattened()); fixed (float* p = a) y[0] = *p;")]
    public void Unwrap_IntoReads_IsAllowed(string op) => Assert.True(Analyze(op: op).IsEmpty, Ids(Analyze(op: op)));

    [Theory]
    [InlineData("Kernels.Unmarked(ReadOnlyKernelArray.Of(t.ReadFlattened()), y, 1);")]
    [InlineData("var a = ReadOnlyKernelArray.Of(t.ReadFlattened()); a[0] = 1f;")]
    [InlineData("Kernels.Sink(ReadOnlyKernelArray.Of(t.ReadFlattened()));")]
    public void Unwrap_IntoAWrite_IsAnError(string op)
    {
        var hit = Analyze(op: op);
        Assert.True(hit.Any(d => d.Id == "TENS0050" && d.GetMessage().Contains("ReadOnlyKernelArray.Of", StringComparison.Ordinal)), Ids(hit));
    }

    [Theory]
    [InlineData("var a = t.GetDataArray(); float s = 0; for (int i = 0; i < t.Length; i++) s += a[i]; y[0] = s;")]
    [InlineData("Kernels.Leaf(t.GetDataArray(), y, 1);")]
    public void WritableAccessor_OnlyRead_IsReported(string op)
    {
        var hit = Analyze(op: op);
        Assert.True(hit.Any(d => d.Id == "TENS0051"), Ids(hit));
    }

    [Theory]
    [InlineData("var a = t.GetDataArray(); a[0] = 1f;")]
    [InlineData("Kernels.Unmarked(y, t.GetDataArray(), 1);")]
    [InlineData("var a = t.GetDataArray(); Kernels.Sink(a);")]
    public void WritableAccessor_Written_IsNotReported(string op) =>
        Assert.True(Analyze(op: op).IsEmpty, Ids(Analyze(op: op)));

    // Roslyn honours [SuppressMessage] even for a not-configurable rule (a #pragma it ignores), so for the attribute the
    // guarantee is TENS0052 plus the RefuseReadOnlyRuleSuppression build check in AiDotNet.Tensors.csproj, which a
    // second SuppressMessage cannot reach.
    [Fact]
    public void SuppressMessage_IsReported()
    {
        var hit = Analyze(leaf: "x[0] = 1f;",
            top: "[assembly: System.Diagnostics.CodeAnalysis.SuppressMessage(\"ReadOnlyOperand\", \"TENS0050\")]\n");
        Assert.True(hit.Any(d => d.Id == "TENS0052"), Ids(hit));
    }

    [Theory]
    [InlineData("#pragma warning disable TENS0050\n")]
    [InlineData("#pragma warning disable\n")]
    public void Pragma_IsReported_AndDoesNotSilenceTheRule(string suppression)
    {
        var hit = Analyze(leaf: "x[0] = 1f;", top: suppression);
        Assert.True(hit.Any(d => d.Id == "TENS0052"), Ids(hit));
        Assert.True(hit.Any(d => d.Id == "TENS0050"), "the suppressed rule went quiet: " + Ids(hit));
    }
}
#endif
