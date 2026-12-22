// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Saved-tensor hooks: pack/unpack interception for tensors saved by
// backward ops. Used to offload activations to cheaper storage
// (CPU memory, int8 quantization, zstd compression, delta coding).

using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif

namespace AiDotNet.Tensors.Engines.Autodiff;

/// <summary>
/// Thread-local stack of saved-tensor pack/unpack hook pairs. When
/// a forward op registers a tensor for backward use, the innermost
/// active hook pair transforms it into a compact representation; the
/// backward pass inverts the transformation at use time. Mirrors
/// PyTorch's <c>torch.autograd.graph.saved_tensors_hooks</c>.
/// </summary>
/// <remarks>
/// <para><b>What this solves:</b></para>
/// <para>
/// Large-batch training often runs out of memory holding per-op
/// activations for the backward pass. Saved-tensor hooks let the
/// framework swap that memory for a cheaper alternative — CPU DRAM,
/// quantized int8, delta-from-previous-step, compressed bytes —
/// transparent to the op's backward function. PyTorch ships only
/// <c>save_on_cpu</c>; this API is the integration point for
/// quantization and compression recipes that are tracked as
/// non-parity goals for this library (int1/int2/int3/int4/NF4/FP4).
/// </para>
/// <para><b>Design — delegates, not subclasses:</b></para>
/// <para>
/// Each hook is a pair of <see cref="Func{Tensor, Object}"/> delegates
/// (<c>pack</c>, <c>unpack</c>) rather than a subclass. Delegates
/// compose cleanly, have zero vtable overhead, and let a single
/// thread stack multiple hook pairs — PyTorch's semantics.
/// </para>
/// <para><b>Current integration scope:</b></para>
/// <para>
/// The hook state is maintained here and queryable via
/// <see cref="TryApplyPack{T}"/> / <see cref="ApplyUnpack{T}"/>. The
/// AiDotNet backward functions currently save tensors directly into
/// <see cref="TapeEntry{T}.SavedState"/> for raw-pointer performance;
/// wrapping every such save in a pack call would introduce a branch
/// in every backward kernel. Future work: convert the hottest ops
/// (Conv2D, MatMul, BatchNorm) to route their activation saves through
/// these hooks, which will unlock CPU-offloading and quantized
/// activation recipes without changing the backward rule bodies.
/// </para>
/// </remarks>
public static class SavedTensorHooks
{
    // Each frame carries its element type so a hook pushed for one T
    // doesn't get cast to Func<Tensor<U>, object> by an unrelated op
    // running on the same thread. A SaveQuantizedInt8 recipe (float-
    // only) coexists with a SaveOnCpu<double> on the same stack —
    // each TryApplyPack<T> walks down past frames whose ElementType
    // != typeof(T) and only applies the first matching one.
    [ThreadStatic]
    private static Stack<HookFrame>? _stack;

    // Monotonic frame-id counter, per thread. Each Push() takes the next
    // value; PopOnDispose remembers it and asserts the stack top still
    // matches at dispose time. Out-of-order disposal — e.g. an outer
    // scope disposing before an inner one — would otherwise silently
    // remove the wrong frame and leave hooks active for code that
    // wasn't supposed to see them.
    [ThreadStatic]
    private static long _nextFrameId;

    private static Stack<HookFrame> Stack => _stack ??= new Stack<HookFrame>();

    /// <summary>
    /// Returns true if at least one hook pair is active on this thread.
    /// Intended for op authors to skip hook processing on the hot path
    /// when no user has registered anything — zero cost when inactive.
    /// </summary>
    public static bool IsActive => _stack is { Count: > 0 };

    /// <summary>
    /// Pushes a new hook pair onto the thread-local stack. Matching
    /// <see cref="Pop"/> call restores the previous state. The
    /// returned disposable is the recommended shape — <c>using</c> the
    /// result guarantees the pop even on exception.
    /// </summary>
    /// <typeparam name="T">The tensor element type.</typeparam>
    /// <param name="pack">Called on each saved tensor at forward time —
    /// returns an opaque representation.</param>
    /// <param name="unpack">Inverse of <paramref name="pack"/> — called
    /// at backward time to recover the tensor.</param>
    /// <returns>An <see cref="IDisposable"/> whose
    /// <see cref="IDisposable.Dispose"/> pops the hook pair.</returns>
    /// <exception cref="ArgumentNullException">Thrown if either
    /// delegate is null.</exception>
    public static IDisposable Push<T>(Func<Tensor<T>, object> pack, Func<object, Tensor<T>> unpack)
    {
        if (pack is null) throw new ArgumentNullException(nameof(pack));
        if (unpack is null) throw new ArgumentNullException(nameof(unpack));
        long id = ++_nextFrameId;
        Stack.Push(new HookFrame(id, typeof(T), pack, unpack));
        return new PopOnDispose(id);
    }

    /// <summary>
    /// Removes the innermost hook pair. Normally called by the
    /// disposable returned from <see cref="Push"/>; exposed for code
    /// paths that can't use <c>using</c> (interop, try/finally
    /// patterns with restart semantics).
    /// </summary>
    /// <exception cref="InvalidOperationException">Thrown if the hook
    /// stack is empty.</exception>
    public static void Pop()
    {
        if (_stack is null || _stack.Count == 0)
            throw new InvalidOperationException(
                "SavedTensorHooks.Pop called with no active hook pair.");
        _stack.Pop();
    }

    /// <summary>
    /// Applies the innermost <c>pack</c> hook whose element type
    /// matches <typeparamref name="T"/>, if any is registered. Op
    /// authors opting into saved-tensor hook integration call this
    /// on each activation they were about to save raw into
    /// <see cref="TapeEntry{T}.SavedState"/>.
    /// </summary>
    /// <typeparam name="T">The tensor element type.</typeparam>
    /// <param name="tensor">Activation tensor to save.</param>
    /// <param name="packed">Receives the opaque packed representation
    /// when a matching hook is active; otherwise set to null.</param>
    /// <returns>True if a hook packed the tensor; false if no
    /// type-matching hook is on the stack.</returns>
    public static bool TryApplyPack<T>(Tensor<T> tensor, out object? packed)
    {
        if (_stack is null || _stack.Count == 0) { packed = null; return false; }
        // Walk the stack from innermost out; apply the first frame whose
        // element type matches T. Frames for other Ts are transparent —
        // their delegates are never cast to a wrong-type signature.
        // The packed object carries its own unpack delegate so a later
        // ApplyUnpack still finds the right pair even after the
        // originating scope has been disposed or replaced by a nested
        // scope of a different shape.
        foreach (var frame in _stack)
        {
            if (frame.ElementType == typeof(T))
            {
                var payload = ((Func<Tensor<T>, object>)frame.Pack)(tensor);
                packed = new PackedSavedTensor(typeof(T), payload, frame.Unpack);
                return true;
            }
        }
        packed = null;
        return false;
    }

    /// <summary>
    /// Inverts the innermost <c>pack</c> to recover a saved tensor.
    /// Called by backward ops when the object read from
    /// <see cref="TapeEntry{T}.SavedState"/> is a packed handle
    /// (produced by an earlier <see cref="TryApplyPack{T}"/> that
    /// returned true).
    /// </summary>
    /// <typeparam name="T">The tensor element type.</typeparam>
    /// <param name="packed">The packed representation.</param>
    /// <returns>The recovered tensor.</returns>
    /// <exception cref="InvalidOperationException">Thrown if no hook
    /// pair is active — the backward cannot recover the tensor
    /// without a matching unpack.</exception>
    public static Tensor<T> ApplyUnpack<T>(object packed)
    {
        if (packed is null) throw new ArgumentNullException(nameof(packed));
        // The packed object carries its matching unpack delegate
        // (captured at TryApplyPack time), so the call is independent
        // of which hook scope is currently on the stack — the
        // backward pass that consumes a saved tensor packed earlier
        // recovers it correctly even after the originating scope is
        // disposed.
        if (packed is PackedSavedTensor saved)
        {
            // Validate the requested T matches the type the payload
            // was packed under. Without this check, a wrong-T call
            // (e.g. ApplyUnpack<double> on a float-packed payload)
            // would throw InvalidCastException from the delegate
            // cast — a less informative failure mode than the
            // explicit element-type mismatch surfaced here.
            if (saved.ElementType != typeof(T))
                throw new InvalidOperationException(
                    $"SavedTensorHooks.ApplyUnpack<{typeof(T).Name}> received a payload packed for "
                  + $"{saved.ElementType.Name}. The element type that produced the pack must match the "
                  + "type used to unpack.");
            return ((Func<object, Tensor<T>>)saved.Unpack)(saved.Payload);
        }
        // Backward-compat: if a caller hand-built a packed value
        // without going through TryApplyPack (rare — not encouraged),
        // fall back to the active-stack lookup for the matching
        // element type.
        if (_stack is null || _stack.Count == 0)
            throw new InvalidOperationException(
                "SavedTensorHooks.ApplyUnpack received a payload not produced by TryApplyPack "
              + "and no hook is currently active. The payload should be wrapped in a PackedSavedTensor "
              + "or the call should run inside an active hook scope.");
        foreach (var frame in _stack)
        {
            if (frame.ElementType == typeof(T))
                return ((Func<object, Tensor<T>>)frame.Unpack)(packed);
        }
        throw new InvalidOperationException(
            $"SavedTensorHooks.ApplyUnpack<{typeof(T).Name}> called but no hook for that "
          + "element type is on the stack — the packed value was produced by a different recipe.");
    }

    /// <summary>
    /// One frame on the hook stack — the element type is captured at
    /// push time so cross-type pollution can't trip an
    /// <see cref="InvalidCastException"/> at apply time.
    /// </summary>
    private readonly struct HookFrame
    {
        public long Id { get; }
        public Type ElementType { get; }
        public Delegate Pack { get; }
        public Delegate Unpack { get; }
        public HookFrame(long id, Type elementType, Delegate pack, Delegate unpack)
        {
            Id = id;
            ElementType = elementType;
            Pack = pack;
            Unpack = unpack;
        }
    }

    /// <summary>
    /// Wraps the recipe-specific packed payload alongside the unpack
    /// delegate that produced it — read by <see cref="ApplyUnpack{T}"/>
    /// without any reference to the currently-active hook stack.
    /// Pinning the unpack at pack time is what lets a saved activation
    /// survive scope nesting / disposal: the backward pass invoked by
    /// <see cref="GradientTape{T}"/> sees the same delegate the
    /// forward pass used regardless of how the stack has shifted in
    /// between.
    /// </summary>
    private sealed class PackedSavedTensor
    {
        public Type ElementType { get; }
        public object Payload { get; }
        public Delegate Unpack { get; }
        public PackedSavedTensor(Type elementType, object payload, Delegate unpack)
        {
            ElementType = elementType;
            Payload = payload;
            Unpack = unpack;
        }
    }

    private sealed class PopOnDispose : IDisposable
    {
        private readonly long _frameId;
        private bool _disposed;
        public PopOnDispose(long frameId) { _frameId = frameId; }
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            // Bound to a specific frame, not just "the top". If a caller
            // disposes scopes out of LIFO order — e.g. by leaking the
            // disposable across an `await` boundary — popping the top
            // would silently remove the wrong frame. Instead we assert
            // the top still belongs to us and throw otherwise so the
            // mistake surfaces immediately rather than later as
            // mysteriously-changed hook semantics.
            if (_stack is null || _stack.Count == 0)
                throw new InvalidOperationException(
                    "SavedTensorHooks: hook scope disposed but the stack is empty — " +
                    "the stack was already cleared (likely by an unbalanced manual Pop call).");
            if (_stack.Peek().Id != _frameId)
                throw new InvalidOperationException(
                    "SavedTensorHooks: out-of-order scope disposal. The disposable returned " +
                    "by Push must be disposed in LIFO order (innermost first). A disposable " +
                    "for an outer scope was disposed while an inner scope is still on the stack — " +
                    "popping it would silently corrupt the hook frame for the inner scope.");
            _stack.Pop();
        }
    }
}

/// <summary>
/// Built-in saved-tensor recipes — ready-to-use pack/unpack pairs for
/// the common offloading strategies. Each recipe is a static factory
/// returning the <c>IDisposable</c> guard from
/// <see cref="SavedTensorHooks.Push{T}"/>; <c>using</c> the result
/// activates the recipe for the scope's duration.
/// </summary>
public static class SavedTensorRecipes
{
    /// <summary>
    /// Saves activations as a plain CPU <c>T[]</c> copy. The current
    /// <see cref="Tensor{T}"/> is already CPU-backed, so this is
    /// effectively a defensive copy that prevents mutation of the
    /// original during backward — useful for tapes that outlive the
    /// forward pass. The analogous "offload GPU activations to host
    /// DRAM" variant plugs in here once GPU-backed tensors land a
    /// shared storage interface.
    /// </summary>
    public static IDisposable SaveOnCpu<T>()
        => SavedTensorHooks.Push<T>(
            pack: tensor =>
            {
                var data = new T[tensor.Length];
                using var tensorKeep1 = new KeepAliveScope(tensor);
                tensor.AsSpanUnmarked().CopyTo(data);
                return new CpuSaved<T>(data, tensor.Shape.ToArray());
            },
            unpack: packed =>
            {
                var saved = (CpuSaved<T>)packed;
                return new Tensor<T>(saved.Data, saved.Shape);
            });

    /// <summary>
    /// Activates FP16 (half-precision) activation saving for float tensors — the industry-standard AMP
    /// activation-storage format (Tensors #558). Pack: downcast each saved activation to <see cref="Half"/>
    /// (2 bytes/elem); unpack: upcast back to float in the backward pass. Exactly 2× memory reduction on
    /// the retained activations with FP16 rounding (~2^-11 relative) — the same precision trade modern
    /// mixed-precision training accepts for activations (gradients/master weights stay FP32). Cheaper and
    /// higher-fidelity than <see cref="SaveQuantizedInt8"/> for activation magnitudes that span more than
    /// int8's per-tensor range; lossless-free unlike <see cref="SaveCompressed"/> but with no CPU cost.
    /// </summary>
    /// <remarks>Float only — the dominant activation dtype. Other element types use <see cref="SaveOnCpu{T}"/>.</remarks>
    public static IDisposable SaveFp16()
        => SavedTensorHooks.Push<float>(
            pack: tensor =>
            {
                using var srcLease = tensor.Lease();
                var src = srcLease.Span;
                var half = new Half[src.Length];
                for (int i = 0; i < src.Length; i++) half[i] = (Half)src[i];
                return new HalfSaved(half, tensor.Shape.ToArray());
            },
            unpack: packed =>
            {
                var saved = (HalfSaved)packed;
                var data = new float[saved.Data.Length];
                for (int i = 0; i < data.Length; i++) data[i] = (float)saved.Data[i];
                return new Tensor<float>(data, saved.Shape);
            });

    /// <summary>
    /// Activates int8 quantized activation saving for float tensors.
    /// Pack: per-tensor symmetric min-max quantization to a byte[]
    /// plus a scale factor. Unpack: dequantize to float. Achieves a
    /// 4× memory reduction at the cost of ≤0.5% activation error for
    /// typical CNN/transformer activations.
    /// </summary>
    /// <remarks>
    /// Only registered for <c>float</c> tensors — for other element
    /// types the caller should use <see cref="SaveOnCpu{T}"/> or a
    /// type-specific recipe.
    /// </remarks>
    public static IDisposable SaveQuantizedInt8()
        => SavedTensorHooks.Push<float>(
            pack: tensor =>
            {
                using var dataLease = tensor.Lease();
                var data = dataLease.Span;
                float absMax = ComputeAbsMaxFloat(data);
                float scale = absMax > 0f ? absMax / 127f : 1f;
                var quant = new sbyte[data.Length];
                float invScale = 1f / scale;
                QuantizeInt8Simd(data, quant, invScale);
                return new QuantizedSaved(quant, scale, tensor.Shape.ToArray());
            },
            unpack: packed =>
            {
                var saved = (QuantizedSaved)packed;
                var data = new float[saved.Data.Length];
                DequantizeInt8Simd(saved.Data, data, saved.Scale);
                return new Tensor<float>(data, saved.Shape);
            });

    private static float ComputeAbsMaxFloat(ReadOnlySpan<float> data)
    {
        int len = data.Length;
        int i = 0;
        float absMax = 0f;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && len >= 8)
        {
            var absMask = Vector256.Create(0x7FFFFFFFu).AsSingle();
            var vMax = Vector256<float>.Zero;
            ref float r = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(data);
            int simdLen = len & ~7;
            for (; i < simdLen; i += 8)
                // MAXPS returns its second operand when either is NaN, so keeping vMax second skips NaN lanes
                // exactly like the scalar `v > absMax` scan below.
                vMax = Avx.Max(Avx.And(Vector256.LoadUnsafe(ref r, (nuint)i), absMask), vMax);
            var v128 = Sse.Max(vMax.GetLower(), vMax.GetUpper());
            v128 = Sse.Max(v128, Sse.MoveHighToLow(v128, v128));
            v128 = Sse.Max(v128, Sse.Shuffle(v128, v128, 0x55));
            absMax = v128.ToScalar();
        }
#endif
        for (; i < len; i++)
        {
            float v = data[i];
            if (v < 0f) v = -v;
            if (v > absMax) absMax = v;
        }
        return absMax;
    }

    private static void QuantizeInt8Simd(ReadOnlySpan<float> src, sbyte[] dst, float invScale)
    {
        int len = src.Length;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && len >= 8)
        {
            var vInv = Vector256.Create(invScale);
            var vMin = Vector256.Create(-127f);
            var vMax = Vector256.Create(127f);
            var vHalf = Vector256.Create(0.5f);
            var vNegHalf = Vector256.Create(-0.5f);
            var vZero = Vector256<float>.Zero;
            ref float srcRef = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(src);
            ref byte dstRef = ref System.Runtime.CompilerServices.Unsafe.As<sbyte, byte>(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(dst.AsSpan()));
            int simdLen = len & ~7;
            for (; i < simdLen; i += 8)
            {
                var q = Avx.Multiply(Vector256.LoadUnsafe(ref srcRef, (nuint)i), vInv);
                q = Avx.Min(Avx.Max(q, vMin), vMax);
                var geZero = Avx.Compare(q, vZero, FloatComparisonMode.OrderedGreaterThanOrEqualNonSignaling);
                var bias = Avx.BlendVariable(vNegHalf, vHalf, geZero);
                var iv = Avx.ConvertToVector256Int32WithTruncation(Avx.Add(q, bias));
                // Pack 8x int32 -> 8x int16 -> 8x sbyte
                var lo = iv.GetLower();
                var hi = iv.GetUpper();
                var packed16 = Sse2.PackSignedSaturate(lo, hi);
                var packed8 = Sse2.PackSignedSaturate(packed16, packed16);
                ulong bits = packed8.AsUInt64().ToScalar();
                System.Runtime.CompilerServices.Unsafe.WriteUnaligned(
                    ref System.Runtime.CompilerServices.Unsafe.Add(ref dstRef, i), bits);
            }
        }
#endif
        for (; i < len; i++)
        {
            float q = src[i] * invScale;
            if (q > 127f) q = 127f; else if (q < -127f) q = -127f;
            dst[i] = (sbyte)(q >= 0 ? q + 0.5f : q - 0.5f);
        }
    }

    private static void DequantizeInt8Simd(sbyte[] src, float[] dst, float scale)
    {
        int len = src.Length;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && len >= 8)
        {
            var vScale = Vector256.Create(scale);
            ref byte srcRef = ref System.Runtime.CompilerServices.Unsafe.As<sbyte, byte>(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(src.AsSpan()));
            ref float dstRef = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(dst.AsSpan());
            int simdLen = len & ~7;
            for (; i < simdLen; i += 8)
            {
                ulong bits = System.Runtime.CompilerServices.Unsafe.ReadUnaligned<ulong>(
                    ref System.Runtime.CompilerServices.Unsafe.Add(ref srcRef, i));
                var vBytes = Vector128.CreateScalarUnsafe(bits).AsSByte();
                var vInt32 = Avx2.ConvertToVector256Int32(vBytes);
                var vFloat = Avx.Multiply(Avx.ConvertToVector256Single(vInt32), vScale);
                vFloat.StoreUnsafe(ref dstRef, (nuint)i);
            }
        }
#endif
        for (; i < len; i++)
            dst[i] = src[i] * scale;
    }

    private static void XorBytesSimd(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b, Span<byte> dst)
    {
        int len = dst.Length;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && len >= 32)
        {
            ref byte rA = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(a);
            ref byte rB = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(b);
            ref byte rD = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(dst);
            int simdLen = len & ~31;
            for (; i < simdLen; i += 32)
            {
                var va = Vector256.LoadUnsafe(ref rA, (nuint)i);
                var vb = Vector256.LoadUnsafe(ref rB, (nuint)i);
                Avx2.Xor(va, vb).StoreUnsafe(ref rD, (nuint)i);
            }
        }
#endif
        for (; i < len; i++)
            dst[i] = (byte)(a[i] ^ b[i]);
    }

    /// <summary>
    /// Activates lossless compression of float activations using
    /// <see cref="System.IO.Compression.DeflateStream"/> at fastest
    /// level. Trades ~30–50% memory reduction on dense activations
    /// against the per-step compress/decompress cost. The saved-tensor
    /// hook integrates with checkpointing so the compression cost is
    /// only paid on the activations the graph actually retains.
    /// </summary>
    /// <remarks>
    /// <para><b>On compression algorithm choice:</b> we use Deflate
    /// rather than Zstandard because Deflate ships in the BCL with
    /// zero external dependencies. PyTorch's analogous offload uses
    /// host pinned memory (no compression); we provide the
    /// compression option here as the issue #214 acceptance scope
    /// asked for.</para>
    /// <para><b>Roundtrip:</b> bit-exact for IEEE-754 float — we
    /// compress the raw byte representation, never re-encoding.</para>
    /// </remarks>
    public static IDisposable SaveCompressed()
        => SavedTensorHooks.Push<float>(
            pack: tensor =>
            {
                using var srcLease = tensor.Lease();
                var src = srcLease.Span;
                int byteLen = src.Length * sizeof(float);
                byte[] bytes = System.Buffers.ArrayPool<byte>.Shared.Rent(byteLen);
                try
                {
                    System.Runtime.InteropServices.MemoryMarshal
                        .AsBytes(src).CopyTo(bytes.AsSpan(0, byteLen));
                    using var ms = new System.IO.MemoryStream(Math.Max(64, byteLen / 2));
                    using (var ds = new System.IO.Compression.DeflateStream(
                        ms, System.IO.Compression.CompressionLevel.Fastest, leaveOpen: true))
                    {
                        ds.Write(bytes, 0, byteLen);
                    }
                    return new CompressedSaved(
                        ms.ToArray(), src.Length, tensor.Shape.ToArray());
                }
                finally
                {
                    System.Buffers.ArrayPool<byte>.Shared.Return(bytes);
                }
            },
            unpack: packed =>
            {
                var saved = (CompressedSaved)packed;
                int byteLen = saved.Length * sizeof(float);
                byte[] bytes = System.Buffers.ArrayPool<byte>.Shared.Rent(byteLen);
                try
                {
                    using (var ms = new System.IO.MemoryStream(saved.Data))
                    using (var ds = new System.IO.Compression.DeflateStream(
                        ms, System.IO.Compression.CompressionMode.Decompress))
                    {
                        int read = 0;
                        while (read < byteLen)
                        {
                            int n = ds.Read(bytes, read, byteLen - read);
                            if (n == 0) break;
                            read += n;
                        }
                    }
                    var data = new float[saved.Length];
                    System.Runtime.InteropServices.MemoryMarshal
                        .Cast<byte, float>(bytes.AsSpan(0, byteLen)).CopyTo(data);
                    return new Tensor<float>(data, saved.Shape);
                }
                finally
                {
                    System.Buffers.ArrayPool<byte>.Shared.Return(bytes);
                }
            });

    /// <summary>
    /// Activates delta-encoded saving — each activation is stored as
    /// the bit-exact difference (XOR for floats) against the previous
    /// activation seen by this recipe. When successive activations
    /// repeat structure (early-training noise, frozen layers, slowly
    /// changing parameters in MAML inner loops), the delta has long
    /// runs of zero bytes that compress trivially. Falls back to the
    /// raw activation on the first call (no previous to diff against).
    /// </summary>
    /// <remarks>
    /// <para>Each saved tensor stores the XOR of its raw bytes with
    /// the previous tensor of matching shape. XOR is invertible
    /// (a XOR b XOR b = a), so the original is recoverable from the
    /// delta plus the previous reference. This is bit-exact for any
    /// element type that round-trips through <c>byte[]</c>.</para>
    /// <para><b>Reference state:</b> the previous-activation cache is
    /// per-scope (held in the closure) — popping the recipe drops the
    /// reference, so the next push starts from scratch.</para>
    /// </remarks>
    public static IDisposable SaveDelta()
    {
        // Per-recipe-instance reference cache, keyed by shape so a
        // graph with multiple distinct activation shapes still gets
        // delta encoding within each shape class.
        var prev = new Dictionary<string, byte[]>();

        string ShapeKey(int[] s)
        {
            var sb = new System.Text.StringBuilder();
            foreach (var d in s) { sb.Append(d); sb.Append(','); }
            return sb.ToString();
        }

        return SavedTensorHooks.Push<float>(
            pack: tensor =>
            {
                using var srcLease = tensor.Lease();
                var src = srcLease.Span;
                var bytes = new byte[src.Length * sizeof(float)];
                System.Runtime.InteropServices.MemoryMarshal
                    .AsBytes(src).CopyTo(bytes);
                var key = ShapeKey(tensor._shape);
                byte[]? reference = prev.TryGetValue(key, out var r) ? r : null;
                byte[] payload;
                bool isDelta = reference is not null && reference.Length == bytes.Length;
                byte[] referenceForUnpack;
                if (isDelta && reference is not null)
                {
                    payload = new byte[bytes.Length];
                    XorBytesSimd(bytes, reference, payload);
                    // Reference is replaced in prev[key] = bytes below and never mutated after this point,
                    // so we can hand ownership directly without an extra Clone() copy.
                    referenceForUnpack = reference;
                }
                else
                {
                    payload = bytes;
                    referenceForUnpack = Array.Empty<byte>();
                }
                prev[key] = bytes;
                return new DeltaSaved(
                    payload, isDelta,
                    referenceForUnpack, tensor.Shape.ToArray());
            },
            unpack: packed =>
            {
                var saved = (DeltaSaved)packed;
                int n = saved.Payload.Length / sizeof(float);
                var data = new float[n];
                if (saved.IsDelta)
                {
                    XorBytesSimd(saved.Payload, saved.PreviousReference,
                        System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()));
                }
                else
                {
                    System.Runtime.InteropServices.MemoryMarshal
                        .Cast<byte, float>(saved.Payload).CopyTo(data);
                }
                return new Tensor<float>(data, saved.Shape);
            });
    }

    private sealed class CpuSaved<T>
    {
        public T[] Data { get; }
        public int[] Shape { get; }
        public CpuSaved(T[] data, int[] shape) { Data = data; Shape = shape; }
    }

    private sealed class HalfSaved
    {
        public Half[] Data { get; }
        public int[] Shape { get; }
        public HalfSaved(Half[] data, int[] shape) { Data = data; Shape = shape; }
    }

    private sealed class QuantizedSaved
    {
        public sbyte[] Data { get; }
        public float Scale { get; }
        public int[] Shape { get; }
        public QuantizedSaved(sbyte[] data, float scale, int[] shape)
        {
            Data = data; Scale = scale; Shape = shape;
        }
    }

    private sealed class CompressedSaved
    {
        public byte[] Data { get; }
        public int Length { get; }
        public int[] Shape { get; }
        public CompressedSaved(byte[] data, int length, int[] shape)
        {
            Data = data; Length = length; Shape = shape;
        }
    }

    private sealed class DeltaSaved
    {
        public byte[] Payload { get; }
        public bool IsDelta { get; }
        public byte[] PreviousReference { get; }
        public int[] Shape { get; }
        public DeltaSaved(byte[] payload, bool isDelta, byte[] previousReference, int[] shape)
        {
            Payload = payload; IsDelta = isDelta;
            PreviousReference = previousReference; Shape = shape;
        }
    }
}
