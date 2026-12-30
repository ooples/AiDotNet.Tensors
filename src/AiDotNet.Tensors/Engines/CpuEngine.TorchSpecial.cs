using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using static AiDotNet.Tensors.Helpers.SpecialFunctions;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// The PyTorch element-wise math, comparison, bitwise and torch.special ops (see the matching
/// <see cref="IEngine"/> members). Values are evaluated in double precision; a differentiable op records a backward
/// built from its derivative.
/// </summary>
public partial class CpuEngine
{
    // y = f(x) element-wise; dy/dx = derivative(x, y) when the op is differentiable. recordedDerivative(engine, x, y)
    // is the same derivative written as recorded engine ops: under create-graph the backward multiplies by it, so the
    // gradient stays differentiable in both the upstream gradient and x (see SpecialBackward.Unary).
    private static Tensor<T> SpecialUnary<T>(string opName, Tensor<T> tensor, Func<double, double> f,
        Func<double, double, double>? derivative, Func<IEngine, Tensor<T>> replay,
        Func<IEngine, Tensor<T>, Tensor<T>, Tensor<T>>? recordedDerivative = null)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        bool needRecord = derivative is not null && (GraphMode.IsActive || DifferentiableOps.IsRecording<T>());
        BackwardFunction<T>? backward = needRecord ? SpecialBackward<T>.Unary : null;
        object[]? saved = null;
        if (needRecord && derivative is not null)
            saved = recordedDerivative is null ? new object[] { derivative } : new object[] { derivative, recordedDerivative };
        if (GraphMode.IsActive)
        {
            var lazy = TryRecordLazyUnary(opName, tensor, replay, backward, saved);
            if (lazy != null) return lazy;
        }
        Tensor<T> result;
        if (typeof(T) == typeof(float))
        {
            using var srcLease = tensor.Lease();
            var srcSpan = srcLease.Span;
            var res = TensorAllocator.Rent<T>(tensor._shape);
            using var dstLease = res.LeaseWritable();
            var dstSpan = dstLease.Span;
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            int len = srcSpan.Length;
            for (int i = 0; i < len; i++)
                Unsafe.Add(ref dRef, i) = (float)f(Unsafe.Add(ref sRef, i));
            result = res;
        }
        else if (typeof(T) == typeof(double))
        {
            using var srcLease = tensor.Lease();
            var srcSpan = srcLease.Span;
            var res = TensorAllocator.Rent<T>(tensor._shape);
            using var dstLease = res.LeaseWritable();
            var dstSpan = dstLease.Span;
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            int len = srcSpan.Length;
            for (int i = 0; i < len; i++)
                Unsafe.Add(ref dRef, i) = f(Unsafe.Add(ref sRef, i));
            result = res;
        }
        else
        {
            var ops = MathHelper.GetNumericOperations<T>();
            result = ElementwiseUnary(tensor, v => ops.FromDouble(f(ops.ToDouble(v))), opName);
        }
        if (backward != null) DifferentiableOps.RecordUnary(opName, result, tensor, backward, saved);
        return result;
    }

    // y = f(a, b) element-wise over equal shapes; ∂y/∂a and ∂y/∂b = da/db(a, b, y) when given.
    // recorded: the same partials as recorded engine ops of (engine, a, b, y), used under create-graph.
    private static Tensor<T> SpecialBinary<T>(string opName, Tensor<T> a, Tensor<T> b, Func<double, double, double> f,
        Func<double, double, double, double>? da, Func<double, double, double, double>? db, Func<IEngine, Tensor<T>> replay,
        RecordedBinaryDerivatives<T>? recorded = null)
    {
        if (a == null) throw new ArgumentNullException(nameof(a));
        if (b == null) throw new ArgumentNullException(nameof(b));
        bool differentiable = da is not null || db is not null;
        bool needRecord = differentiable && (GraphMode.IsActive || DifferentiableOps.IsRecording<T>());
        BackwardFunction<T>? backward = needRecord ? SpecialBackward<T>.Binary : null;
        object[]? saved = !needRecord ? null
            : recorded is null ? new object[] { new BinaryDerivatives(da, db) } : new object[] { new BinaryDerivatives(da, db), recorded };
        if (GraphMode.IsActive)
        {
            var lazy = TryRecordLazyBinary(opName, a, b, replay, backward, saved);
            if (lazy != null) return lazy;
        }
        Tensor<T> result;
        if (a._shape.AsSpan().SequenceEqual(b._shape) && (typeof(T) == typeof(float) || typeof(T) == typeof(double)))
        {
            using var aLease = a.Lease();
            using var bLease = b.Lease();
            var aSpan = aLease.Span;
            var bSpan = bLease.Span;
            var res = TensorAllocator.Rent<T>(a._shape);
            using var dstLease = res.LeaseWritable();
            var dstSpan = dstLease.Span;
            int len = aSpan.Length;
            if (typeof(T) == typeof(float))
            {
                ref float aRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(aSpan));
                ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(bSpan));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < len; i++)
                    Unsafe.Add(ref dRef, i) = (float)f(Unsafe.Add(ref aRef, i), Unsafe.Add(ref bRef, i));
            }
            else
            {
                ref double aRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(aSpan));
                ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(bSpan));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < len; i++)
                    Unsafe.Add(ref dRef, i) = f(Unsafe.Add(ref aRef, i), Unsafe.Add(ref bRef, i));
            }
            result = res;
        }
        else
        {
            var ops = MathHelper.GetNumericOperations<T>();
            result = ElementwiseBinary(a, b, (x, y) => ops.FromDouble(f(ops.ToDouble(x), ops.ToDouble(y))), opName);
        }
        if (backward != null) DifferentiableOps.RecordBinary(opName, result, a, b, backward, saved);
        return result;
    }

    private static bool IsIntegral<T>()
        => typeof(T) == typeof(int) || typeof(T) == typeof(long) || typeof(T) == typeof(short) || typeof(T) == typeof(sbyte)
           || typeof(T) == typeof(byte) || typeof(T) == typeof(ushort) || typeof(T) == typeof(uint) || typeof(T) == typeof(ulong);

    // An integer-only binary op (bitwise, gcd/lcm), as in PyTorch: floating-point tensors are refused.
    private static Tensor<T> IntegerBinary<T>(string opName, Tensor<T> a, Tensor<T> b, Func<long, long, long> f,
        Func<IEngine, Tensor<T>> replay)
    {
        if (!IsIntegral<T>())
            throw new NotSupportedException($"{opName} is defined for integer tensors only; got {typeof(T).Name}.");
        if (GraphMode.IsActive)
        {
            var lazy = TryRecordLazyBinary(opName, a, b, replay);
            if (lazy != null) return lazy;
        }
        return ElementwiseBinary(a, b,
            (x, y) => FromLong<T>(f(ToLong(x), ToLong(y))), opName);
    }

    private static Tensor<T> Indicator<T>(string opName, Tensor<T> tensor, Func<double, bool> predicate,
        Func<IEngine, Tensor<T>> replay) => SpecialUnary(opName, tensor, v => predicate(v) ? 1.0 : 0.0, null, replay);

    private static readonly double TwoOverSqrtPi = 2.0 / Math.Sqrt(Math.PI);
    private static readonly double InvSqrtTwoPi = 1.0 / Math.Sqrt(2 * Math.PI);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorErf<T>(Tensor<T> tensor)
    {
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (GraphMode.IsActive && GraphMode.Current is { } scope)
        {
            return scope.RecordUnary(LazyNodeType.Custom, "TensorErf", tensor, (int[])tensor._shape.Clone(),
                (engine, output) =>
                {
                    if (engine.Unwrap().GetType() == typeof(CpuEngine) && !tensor.IsSparse && !output.IsSparse
                        && tensor.IsContiguous && output.IsContiguous && tensor.Length == output.Length
                        && !ReferenceEquals(tensor.StorageIdentity, output.StorageIdentity))
                    {
                        ErfInto(tensor, output);
                        return;
                    }
                    var computed = engine.TensorErf(tensor);
                    DirectGpuTensorEngine.CopyResultInto(engine, computed, output);
                }, BackwardFunctions<T>.ErfBackward);
        }
        Tensor<T> result;
        if (tensor.IsSparse)
            result = ElementwiseUnary(tensor, MathHelper.Erf, "TensorErf");
        else
        {
            var source = tensor.IsContiguous ? tensor : tensor.Contiguous();
            result = AutoTensorCache.RentOrAllocate<T>(tensor._shape);
            ErfInto(source, result);
        }
        DifferentiableOps.RecordUnary("TensorErf", result, tensor, BackwardFunctions<T>.ErfBackward);
        return result;
    }

    private static void ErfInto<T>(Tensor<T> input, Tensor<T> output)
    {
        using var keepInput = new KeepAliveScope(input);
        using var keepOutput = new KeepAliveScope(output);
        var src = input.ReadOnlyDataUnmarked;
        var dst = output.DataUnmarked;
        int chunks = ElementwiseChunks(src.Length);
        if (chunks == 1)
            ErfRange(src.Span, dst.Span);
        else
        {
            CpuParallelSettings.ParallelForOrSerial(0, chunks, src.Length, chunk =>
            {
                int start = (int)((long)src.Length * chunk / chunks);
                int end = (int)((long)src.Length * (chunk + 1) / chunks);
                ErfRange(src.Span.Slice(start, end - start), dst.Span.Slice(start, end - start));
            });
        }
        output.IncrementVersion();
    }

    private static void ErfRange<T>(ReadOnlySpan<T> src, Span<T> dst)
    {
        if (typeof(T) == typeof(float))
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(src));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dst));
            int len = src.Length;
            int i = 0;
#if NET5_0_OR_GREATER
            if (System.Runtime.Intrinsics.X86.Avx2.IsSupported && System.Runtime.Intrinsics.X86.Fma.IsSupported && len >= 8)
            {
                var vSignMask = System.Runtime.Intrinsics.Vector256.Create(-0.0f);
                var vOne = System.Runtime.Intrinsics.Vector256.Create(1.0f);
                var vP = System.Runtime.Intrinsics.Vector256.Create(0.3275911f);
                var vA1 = System.Runtime.Intrinsics.Vector256.Create(0.254829592f);
                var vA2 = System.Runtime.Intrinsics.Vector256.Create(-0.284496736f);
                var vA3 = System.Runtime.Intrinsics.Vector256.Create(1.421413741f);
                var vA4 = System.Runtime.Intrinsics.Vector256.Create(-1.453152027f);
                var vA5 = System.Runtime.Intrinsics.Vector256.Create(1.061405429f);
                int simdEnd = len - 7;
                for (; i < simdEnd; i += 8)
                {
                    var x = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref sRef, (nuint)i);
                    var sign = System.Runtime.Intrinsics.X86.Avx.And(x, vSignMask);
                    var ax = System.Runtime.Intrinsics.X86.Avx.AndNot(vSignMask, x);
                    var t = System.Runtime.Intrinsics.X86.Avx.Divide(vOne, System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(vP, ax, vOne));
                    var poly = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(vA5, t, vA4);
                    poly = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(poly, t, vA3);
                    poly = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(poly, t, vA2);
                    poly = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(poly, t, vA1);
                    poly = System.Runtime.Intrinsics.X86.Avx.Multiply(poly, t);
                    var negX2 = System.Runtime.Intrinsics.X86.Avx.Xor(System.Runtime.Intrinsics.X86.Avx.Multiply(ax, ax), vSignMask);
                    var expNegX2 = Simd.SimdKernels.FastExp256(negX2);
                    var mag = System.Runtime.Intrinsics.X86.Fma.MultiplyAddNegated(poly, expNegX2, vOne);
                    var res = System.Runtime.Intrinsics.X86.Avx.Or(mag, sign);
                    // Avoid catastrophic cancellation near zero: erf(x) ≈ (2/sqrt(pi)) * x * (1 - x^2/3)
                    var vSmallThresh = System.Runtime.Intrinsics.Vector256.Create(1e-3f);
                    var isSmall = System.Runtime.Intrinsics.X86.Avx.CompareLessThan(ax, vSmallThresh);
                    var vTwoOverSqrtPi = System.Runtime.Intrinsics.Vector256.Create(1.1283791670955126f);
                    var vNegThird = System.Runtime.Intrinsics.Vector256.Create(-1.0f / 3.0f);
                    var smallRes = System.Runtime.Intrinsics.X86.Avx.Multiply(
                        System.Runtime.Intrinsics.X86.Avx.Multiply(vTwoOverSqrtPi, x),
                        System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(vNegThird, System.Runtime.Intrinsics.X86.Avx.Multiply(x, x), vOne));
                    res = System.Runtime.Intrinsics.X86.Avx.BlendVariable(res, smallRes, isSmall);
                    // Preserve NaN
                    var isNan = System.Runtime.Intrinsics.X86.Avx.CompareUnordered(x, x);
                    res = System.Runtime.Intrinsics.X86.Avx.BlendVariable(res, x, isNan);
                    System.Runtime.Intrinsics.Vector256.StoreUnsafe(res, ref dRef, (nuint)i);
                }
            }
#endif
            for (; i < len; i++)
                Unsafe.Add(ref dRef, i) = (float)ErrorFunction.Erf(Unsafe.Add(ref sRef, i));
        }
        else if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(src));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dst));
            for (int i = 0; i < src.Length; i++)
                Unsafe.Add(ref dRef, i) = ErrorFunction.Erf(Unsafe.Add(ref sRef, i));
        }
        else
        {
            ErfRangeGeneric(src, dst);
        }
    }

    [ScalarKernel("Generic T fallback for TensorErf; float uses AVX2+FMA SIMD and double uses specialized loop")]
    private static void ErfRangeGeneric<T>(ReadOnlySpan<T> src, Span<T> dst)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        for (int i = 0; i < src.Length; i++)
            dst[i] = ops.FromDouble(ErrorFunction.Erf(ops.ToDouble(src[i])));
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorLogit<T>(Tensor<T> tensor, double? eps = null)
    {
        double lo = eps ?? double.NegativeInfinity, hi = eps.HasValue ? 1 - eps.Value : double.PositiveInfinity;
        return SpecialUnary("TensorLogit", tensor,
            x => { double c = Math.Min(Math.Max(x, lo), hi); return Math.Log(c / (1 - c)); },
            (x, _) => x < lo || x > hi ? 0 : 1 / (x * (1 - x)),
            e => e.TensorLogit(tensor, eps), (e, x, _) => DLogit(e, x, lo, hi));
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorSinc<T>(Tensor<T> tensor)
        => SpecialUnary("TensorSinc", tensor,
            x => x == 0 ? 1 : double.IsInfinity(x) ? 0 : SpecialFunctions.SinPi(x) / (Math.PI * x),
            (x, _) => x == 0 || double.IsInfinity(x) ? 0
                : (SpecialFunctions.CosPi(x) * Math.PI * x - SpecialFunctions.SinPi(x)) / (Math.PI * x * x),
            e => e.TensorSinc(tensor), DSinc<T>);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorDeg2Rad<T>(Tensor<T> tensor)
        => SpecialUnary("TensorDeg2Rad", tensor, x => x * (Math.PI / 180), (_, _) => Math.PI / 180, e => e.TensorDeg2Rad(tensor),
            (_, x, _) => BackwardFunctions<T>.ConstantLike(x, Math.PI / 180));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorRad2Deg<T>(Tensor<T> tensor)
        => SpecialUnary("TensorRad2Deg", tensor, x => x * (180 / Math.PI), (_, _) => 180 / Math.PI, e => e.TensorRad2Deg(tensor),
            (_, x, _) => BackwardFunctions<T>.ConstantLike(x, 180 / Math.PI));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorPositive<T>(Tensor<T> tensor)
        => tensor ?? throw new ArgumentNullException(nameof(tensor));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorSignbit<T>(Tensor<T> tensor)
        => Indicator("TensorSignbit", tensor, x => BitConverter.DoubleToInt64Bits(x) < 0, e => e.TensorSignbit(tensor));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorIsPosInf<T>(Tensor<T> tensor)
        => Indicator("TensorIsPosInf", tensor, double.IsPositiveInfinity, e => e.TensorIsPosInf(tensor));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorIsNegInf<T>(Tensor<T> tensor)
        => Indicator("TensorIsNegInf", tensor, double.IsNegativeInfinity, e => e.TensorIsNegInf(tensor));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorIsReal<T>(Tensor<T> tensor)
        => Indicator("TensorIsReal", tensor, _ => true, e => e.TensorIsReal(tensor));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorGreaterEqual<T>(Tensor<T> a, Tensor<T> b)
        => SpecialBinary("TensorGreaterEqual", a, b, (x, y) => x >= y ? 1 : 0, null, null, e => e.TensorGreaterEqual(a, b));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorLessEqual<T>(Tensor<T> a, Tensor<T> b)
        => SpecialBinary("TensorLessEqual", a, b, (x, y) => x <= y ? 1 : 0, null, null, e => e.TensorLessEqual(a, b));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorHeaviside<T>(Tensor<T> tensor, Tensor<T> values)
        => SpecialBinary("TensorHeaviside", tensor, values, (x, v) => double.IsNaN(x) ? x : x < 0 ? 0 : x > 0 ? 1 : v,
            null, null, e => e.TensorHeaviside(tensor, values));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorFmax<T>(Tensor<T> a, Tensor<T> b)
        => SpecialBinary("TensorFmax", a, b, (x, y) => AiDotNet.Tensors.Helpers.IeeeMinMax.MaxNumber(x, y),
            (x, y, _) => x >= y || double.IsNaN(y) ? 1 : 0, (x, y, _) => x >= y || double.IsNaN(y) ? 0 : 1,
            e => e.TensorFmax(a, b), FminFmaxRecorded<T>(max: true));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorFmin<T>(Tensor<T> a, Tensor<T> b)
        => SpecialBinary("TensorFmin", a, b, (x, y) => AiDotNet.Tensors.Helpers.IeeeMinMax.MinNumber(x, y),
            (x, y, _) => x <= y || double.IsNaN(y) ? 1 : 0, (x, y, _) => x <= y || double.IsNaN(y) ? 0 : 1,
            e => e.TensorFmin(a, b), FminFmaxRecorded<T>(max: false));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorFloorDivide<T>(Tensor<T> a, Tensor<T> b)
    {
        if (IsIntegral<T>())
            return IntegerBinary("TensorFloorDivide", a, b, (x, y) => FloorDiv(x, y), e => e.TensorFloorDivide(a, b));
        return SpecialBinary("TensorFloorDivide", a, b, (x, y) => Math.Floor(x / y), null, null, e => e.TensorFloorDivide(a, b));
    }

    private static long FloorDiv(long x, long y)
    {
        if (y == 0) throw new DivideByZeroException("TensorFloorDivide: integer division by zero.");
        long q = x / y;
        return (x % y != 0) && ((x < 0) != (y < 0)) ? q - 1 : q;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorGcd<T>(Tensor<T> a, Tensor<T> b)
        => IntegerBinary("TensorGcd", a, b, Gcd, e => e.TensorGcd(a, b));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorLcm<T>(Tensor<T> a, Tensor<T> b)
        => IntegerBinary("TensorLcm", a, b, (x, y) => { long g = Gcd(x, y); return g == 0 ? 0 : Math.Abs(x / g * y); },
            e => e.TensorLcm(a, b));

    private static long Gcd(long x, long y)
    {
        x = Math.Abs(x);
        y = Math.Abs(y);
        while (y != 0) { long t = x % y; x = y; y = t; }
        return x;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorBitwiseAnd<T>(Tensor<T> a, Tensor<T> b)
    {
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (!GraphMode.IsActive && a._shape.AsSpan().SequenceEqual(b._shape) && TryBitwiseBinarySimd(a, b, 0, out var fast))
            return fast;
        return IntegerBinary("TensorBitwiseAnd", a, b, (x, y) => x & y, e => e.TensorBitwiseAnd(a, b));
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorBitwiseOr<T>(Tensor<T> a, Tensor<T> b)
    {
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (!GraphMode.IsActive && a._shape.AsSpan().SequenceEqual(b._shape) && TryBitwiseBinarySimd(a, b, 1, out var fast))
            return fast;
        return IntegerBinary("TensorBitwiseOr", a, b, (x, y) => x | y, e => e.TensorBitwiseOr(a, b));
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorBitwiseXor<T>(Tensor<T> a, Tensor<T> b)
    {
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (!GraphMode.IsActive && a._shape.AsSpan().SequenceEqual(b._shape) && TryBitwiseBinarySimd(a, b, 2, out var fast))
            return fast;
        return IntegerBinary("TensorBitwiseXor", a, b, (x, y) => x ^ y, e => e.TensorBitwiseXor(a, b));
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorBitwiseNot<T>(Tensor<T> tensor)
    {
        if (!IsIntegral<T>())
            throw new NotSupportedException($"TensorBitwiseNot is defined for integer tensors only; got {typeof(T).Name}.");
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (GraphMode.IsActive)
        {
            var lazy = TryRecordLazyUnary("TensorBitwiseNot", tensor, e => e.TensorBitwiseNot(tensor));
            if (lazy != null) return lazy;
        }
        if (TryBitwiseNotSimd(tensor, out var fast))
            return fast;
        // ~x in the element type's own width (unsigned types wrap within it).
        return ElementwiseUnary(tensor, v => FromLong<T>(Mask<T>(~ToLong(v))), "TensorBitwiseNot");
    }

    private static bool TryBitwiseBinarySimd<T>(Tensor<T> a, Tensor<T> b, int op, out Tensor<T> result)
    {
        if (typeof(T) == typeof(int))
        {
            using var aLease = a.Lease();
            using var bLease = b.Lease();
            var aSpan = aLease.Span;
            var bSpan = bLease.Span;
            result = TensorAllocator.Rent<T>(a._shape);
            using var dLease = result.LeaseWritable();
            var dSpan = dLease.Span;
            int len = aSpan.Length;
            ref int aRef = ref Unsafe.As<T, int>(ref MemoryMarshal.GetReference(aSpan));
            ref int bRef = ref Unsafe.As<T, int>(ref MemoryMarshal.GetReference(bSpan));
            ref int dRef = ref Unsafe.As<T, int>(ref MemoryMarshal.GetReference(dSpan));
            int i = 0;
            int w = System.Numerics.Vector<int>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && len >= w)
            {
                int end = len - (len % w);
                for (; i < end; i += w)
                {
                    var va = Unsafe.ReadUnaligned<System.Numerics.Vector<int>>(ref Unsafe.As<int, byte>(ref Unsafe.Add(ref aRef, i)));
                    var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<int>>(ref Unsafe.As<int, byte>(ref Unsafe.Add(ref bRef, i)));
                    var vr = op == 0 ? System.Numerics.Vector.BitwiseAnd(va, vb)
                           : op == 1 ? System.Numerics.Vector.BitwiseOr(va, vb)
                           : System.Numerics.Vector.Xor(va, vb);
                    Unsafe.WriteUnaligned(ref Unsafe.As<int, byte>(ref Unsafe.Add(ref dRef, i)), vr);
                }
            }
            if (op == 0) for (; i < len; i++) Unsafe.Add(ref dRef, i) = Unsafe.Add(ref aRef, i) & Unsafe.Add(ref bRef, i);
            else if (op == 1) for (; i < len; i++) Unsafe.Add(ref dRef, i) = Unsafe.Add(ref aRef, i) | Unsafe.Add(ref bRef, i);
            else for (; i < len; i++) Unsafe.Add(ref dRef, i) = Unsafe.Add(ref aRef, i) ^ Unsafe.Add(ref bRef, i);
            return true;
        }
        if (typeof(T) == typeof(long))
        {
            using var aLease = a.Lease();
            using var bLease = b.Lease();
            var aSpan = aLease.Span;
            var bSpan = bLease.Span;
            result = TensorAllocator.Rent<T>(a._shape);
            using var dLease = result.LeaseWritable();
            var dSpan = dLease.Span;
            int len = aSpan.Length;
            ref long aRef = ref Unsafe.As<T, long>(ref MemoryMarshal.GetReference(aSpan));
            ref long bRef = ref Unsafe.As<T, long>(ref MemoryMarshal.GetReference(bSpan));
            ref long dRef = ref Unsafe.As<T, long>(ref MemoryMarshal.GetReference(dSpan));
            int i = 0;
            int w = System.Numerics.Vector<long>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && len >= w)
            {
                int end = len - (len % w);
                for (; i < end; i += w)
                {
                    var va = Unsafe.ReadUnaligned<System.Numerics.Vector<long>>(ref Unsafe.As<long, byte>(ref Unsafe.Add(ref aRef, i)));
                    var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<long>>(ref Unsafe.As<long, byte>(ref Unsafe.Add(ref bRef, i)));
                    var vr = op == 0 ? System.Numerics.Vector.BitwiseAnd(va, vb)
                           : op == 1 ? System.Numerics.Vector.BitwiseOr(va, vb)
                           : System.Numerics.Vector.Xor(va, vb);
                    Unsafe.WriteUnaligned(ref Unsafe.As<long, byte>(ref Unsafe.Add(ref dRef, i)), vr);
                }
            }
            if (op == 0) for (; i < len; i++) Unsafe.Add(ref dRef, i) = Unsafe.Add(ref aRef, i) & Unsafe.Add(ref bRef, i);
            else if (op == 1) for (; i < len; i++) Unsafe.Add(ref dRef, i) = Unsafe.Add(ref aRef, i) | Unsafe.Add(ref bRef, i);
            else for (; i < len; i++) Unsafe.Add(ref dRef, i) = Unsafe.Add(ref aRef, i) ^ Unsafe.Add(ref bRef, i);
            return true;
        }
        if (typeof(T) == typeof(byte))
        {
            using var aLease = a.Lease();
            using var bLease = b.Lease();
            var aSpan = aLease.Span;
            var bSpan = bLease.Span;
            result = TensorAllocator.Rent<T>(a._shape);
            using var dLease = result.LeaseWritable();
            var dSpan = dLease.Span;
            int len = aSpan.Length;
            ref byte aRef = ref Unsafe.As<T, byte>(ref MemoryMarshal.GetReference(aSpan));
            ref byte bRef = ref Unsafe.As<T, byte>(ref MemoryMarshal.GetReference(bSpan));
            ref byte dRef = ref Unsafe.As<T, byte>(ref MemoryMarshal.GetReference(dSpan));
            int i = 0;
            int w = System.Numerics.Vector<byte>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && len >= w)
            {
                int end = len - (len % w);
                for (; i < end; i += w)
                {
                    var va = Unsafe.ReadUnaligned<System.Numerics.Vector<byte>>(ref Unsafe.Add(ref aRef, i));
                    var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<byte>>(ref Unsafe.Add(ref bRef, i));
                    var vr = op == 0 ? System.Numerics.Vector.BitwiseAnd(va, vb)
                           : op == 1 ? System.Numerics.Vector.BitwiseOr(va, vb)
                           : System.Numerics.Vector.Xor(va, vb);
                    Unsafe.WriteUnaligned(ref Unsafe.Add(ref dRef, i), vr);
                }
            }
            if (op == 0) for (; i < len; i++) Unsafe.Add(ref dRef, i) = (byte)(Unsafe.Add(ref aRef, i) & Unsafe.Add(ref bRef, i));
            else if (op == 1) for (; i < len; i++) Unsafe.Add(ref dRef, i) = (byte)(Unsafe.Add(ref aRef, i) | Unsafe.Add(ref bRef, i));
            else for (; i < len; i++) Unsafe.Add(ref dRef, i) = (byte)(Unsafe.Add(ref aRef, i) ^ Unsafe.Add(ref bRef, i));
            return true;
        }
        result = a;
        return false;
    }

    private static bool TryBitwiseNotSimd<T>(Tensor<T> tensor, out Tensor<T> result)
    {
        if (typeof(T) == typeof(int))
        {
            using var sLease = tensor.Lease();
            var sSpan = sLease.Span;
            result = TensorAllocator.Rent<T>(tensor._shape);
            using var dLease = result.LeaseWritable();
            var dSpan = dLease.Span;
            int len = sSpan.Length;
            ref int sRef = ref Unsafe.As<T, int>(ref MemoryMarshal.GetReference(sSpan));
            ref int dRef = ref Unsafe.As<T, int>(ref MemoryMarshal.GetReference(dSpan));
            int i = 0;
            int w = System.Numerics.Vector<int>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && len >= w)
            {
                int end = len - (len % w);
                for (; i < end; i += w)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<int>>(ref Unsafe.As<int, byte>(ref Unsafe.Add(ref sRef, i)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<int, byte>(ref Unsafe.Add(ref dRef, i)), System.Numerics.Vector.OnesComplement(v));
                }
            }
            for (; i < len; i++) Unsafe.Add(ref dRef, i) = ~Unsafe.Add(ref sRef, i);
            return true;
        }
        if (typeof(T) == typeof(long))
        {
            using var sLease = tensor.Lease();
            var sSpan = sLease.Span;
            result = TensorAllocator.Rent<T>(tensor._shape);
            using var dLease = result.LeaseWritable();
            var dSpan = dLease.Span;
            int len = sSpan.Length;
            ref long sRef = ref Unsafe.As<T, long>(ref MemoryMarshal.GetReference(sSpan));
            ref long dRef = ref Unsafe.As<T, long>(ref MemoryMarshal.GetReference(dSpan));
            int i = 0;
            int w = System.Numerics.Vector<long>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && len >= w)
            {
                int end = len - (len % w);
                for (; i < end; i += w)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<long>>(ref Unsafe.As<long, byte>(ref Unsafe.Add(ref sRef, i)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<long, byte>(ref Unsafe.Add(ref dRef, i)), System.Numerics.Vector.OnesComplement(v));
                }
            }
            for (; i < len; i++) Unsafe.Add(ref dRef, i) = ~Unsafe.Add(ref sRef, i);
            return true;
        }
        if (typeof(T) == typeof(byte))
        {
            using var sLease = tensor.Lease();
            var sSpan = sLease.Span;
            result = TensorAllocator.Rent<T>(tensor._shape);
            using var dLease = result.LeaseWritable();
            var dSpan = dLease.Span;
            int len = sSpan.Length;
            ref byte sRef = ref Unsafe.As<T, byte>(ref MemoryMarshal.GetReference(sSpan));
            ref byte dRef = ref Unsafe.As<T, byte>(ref MemoryMarshal.GetReference(dSpan));
            int i = 0;
            int w = System.Numerics.Vector<byte>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && len >= w)
            {
                int end = len - (len % w);
                for (; i < end; i += w)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<byte>>(ref Unsafe.Add(ref sRef, i));
                    Unsafe.WriteUnaligned(ref Unsafe.Add(ref dRef, i), System.Numerics.Vector.OnesComplement(v));
                }
            }
            for (; i < len; i++) Unsafe.Add(ref dRef, i) = (byte)~Unsafe.Add(ref sRef, i);
            return true;
        }
        result = tensor;
        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static long ToLong<T>(T value)
    {
        if (typeof(T) == typeof(int)) return Unsafe.As<T, int>(ref value);
        if (typeof(T) == typeof(long)) return Unsafe.As<T, long>(ref value);
        if (typeof(T) == typeof(byte)) return Unsafe.As<T, byte>(ref value);
        if (typeof(T) == typeof(sbyte)) return Unsafe.As<T, sbyte>(ref value);
        if (typeof(T) == typeof(short)) return Unsafe.As<T, short>(ref value);
        if (typeof(T) == typeof(ushort)) return Unsafe.As<T, ushort>(ref value);
        if (typeof(T) == typeof(uint)) return Unsafe.As<T, uint>(ref value);
        if (typeof(T) == typeof(ulong)) return unchecked((long)Unsafe.As<T, ulong>(ref value));
        return Convert.ToInt64(value);
    }

    // The element type's value of a 64-bit result, wrapping (unchecked) without heap boxing.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static T FromLong<T>(long value)
    {
        if (typeof(T) == typeof(int)) { int v = unchecked((int)value); return Unsafe.As<int, T>(ref v); }
        if (typeof(T) == typeof(long)) { return Unsafe.As<long, T>(ref value); }
        if (typeof(T) == typeof(byte)) { byte v = unchecked((byte)value); return Unsafe.As<byte, T>(ref v); }
        if (typeof(T) == typeof(sbyte)) { sbyte v = unchecked((sbyte)value); return Unsafe.As<sbyte, T>(ref v); }
        if (typeof(T) == typeof(short)) { short v = unchecked((short)value); return Unsafe.As<short, T>(ref v); }
        if (typeof(T) == typeof(ushort)) { ushort v = unchecked((ushort)value); return Unsafe.As<ushort, T>(ref v); }
        if (typeof(T) == typeof(uint)) { uint v = unchecked((uint)value); return Unsafe.As<uint, T>(ref v); }
        if (typeof(T) == typeof(ulong)) { ulong v = unchecked((ulong)value); return Unsafe.As<ulong, T>(ref v); }
        return (T)Convert.ChangeType(value, typeof(T));
    }

    // Reduces a 64-bit result to the element type's range (two's complement wrap for unsigned types).
    private static long Mask<T>(long value)
    {
        if (typeof(T) == typeof(byte)) return value & 0xFF;
        if (typeof(T) == typeof(ushort)) return value & 0xFFFF;
        if (typeof(T) == typeof(uint)) return value & 0xFFFFFFFFL;
        if (typeof(T) == typeof(sbyte)) return (sbyte)value;
        if (typeof(T) == typeof(short)) return (short)value;
        if (typeof(T) == typeof(int)) return (int)value;
        return value;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorBitwiseLeftShift<T>(Tensor<T> a, Tensor<T> b)
        => IntegerBinary("TensorBitwiseLeftShift", a, b, (x, y) => Mask<T>(y >= 64 ? 0 : x << (int)y), e => e.TensorBitwiseLeftShift(a, b));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorBitwiseRightShift<T>(Tensor<T> a, Tensor<T> b)
        => IntegerBinary("TensorBitwiseRightShift", a, b, (x, y) => y >= 64 ? (x < 0 ? -1 : 0) : x >> (int)y, e => e.TensorBitwiseRightShift(a, b));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorNanSum<T>(Tensor<T> tensor, int[]? axes = null, bool keepDims = false)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        // where(isnan(x), 0, x) then sum: the recorded where routes the gradient to the non-NaN elements only.
        var (kept, _) = NonNanParts(tensor);
        return ReduceSum(kept, axes, keepDims);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorNanMean<T>(Tensor<T> tensor, int[]? axes = null, bool keepDims = false)
    {
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        // Half/BFloat16: the composition below holds the sum and the count in T, both +Inf past 65,504 (70,000 Half
        // ones gave NaN). Sum in float32, count in an int, divide in float32 and round once.
        if (IsLowPrecisionFloat<T>())
        {
            int[] lowAxes;
            if (axes is null || axes.Length == 0)
            {
                lowAxes = new int[tensor.Rank];
                for (int d = 0; d < tensor.Rank; d++) lowAxes[d] = d;
            }
            else
            {
                lowAxes = ValidateAndNormalizeAxes(axes, tensor.Rank);
            }
            var lowShape = LowPrecisionReducedShape(tensor._shape, lowAxes, keepDims);
            int lowSize = 1;
            foreach (int dim in lowShape) lowSize *= dim;
            var lowResult = new Tensor<T>(LowPrecisionNanMean(ReadOnlyKernelArray.Of(tensor.ReadFlattened()), tensor._shape, lowAxes, lowSize), lowShape);
            DifferentiableOps.RecordUnary("TensorNanMean", lowResult, tensor, LowPrecisionGradients.NanMeanBackward,
                new object[] { lowAxes, keepDims });
            return lowResult;
        }
        var (kept, present) = NonNanParts(tensor);
        Tensor<T> count;
        using (new NoGradScope<T>()) count = ReduceSum(present, axes, keepDims);
        return TensorDivide(ReduceSum(kept, axes, keepDims), count);
    }

    // (x with NaN replaced by 0 through a recorded where, 1/0 indicator of the non-NaN elements).
    private (Tensor<T> Kept, Tensor<T> Present) NonNanParts<T>(Tensor<T> tensor)
    {
        // x == x is false exactly for NaN. A recorded comparison, through IEngine so a device engine runs its kernel:
        // the mask was built on the host from the values, so a compiled graph replayed the trace's NaN pattern as a
        // constant (a live NaN then poisoned the sum) and a device engine downloaded the input to build it.
        var present = ((IEngine)this).TensorEquals(tensor, tensor);
        return (TensorWhere(present, tensor, new Tensor<T>((int[])tensor._shape.Clone())), present);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorIgamma<T>(Tensor<T> a, Tensor<T> x)
        => SpecialBinary("TensorIgamma", a, x, Igamma, null, (s, v, _) => IgammaDensity(s, v), e => e.TensorIgamma(a, x),
            new RecordedBinaryDerivatives<T>(null, (e, s, v, _) => DIgammaX(e, s, v, 1)));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorIgammac<T>(Tensor<T> a, Tensor<T> x)
        => SpecialBinary("TensorIgammac", a, x, Igammac, null, (s, v, _) => -IgammaDensity(s, v), e => e.TensorIgammac(a, x),
            new RecordedBinaryDerivatives<T>(null, (e, s, v, _) => DIgammaX(e, s, v, -1)));

    // ∂P(a, x)/∂x = e^{-x} x^{a-1} / Γ(a). As in PyTorch, no gradient flows to a.
    private static double IgammaDensity(double a, double x) => x <= 0 ? 0 : Math.Exp(-x + (a - 1) * Math.Log(x) - LogGamma(a));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorMvlgamma<T>(Tensor<T> tensor, int p)
    {
        if (p < 1) throw new ArgumentOutOfRangeException(nameof(p), "p must be at least 1.");
        return SpecialUnary("TensorMvlgamma", tensor,
            x => x <= (p - 1) / 2.0 ? double.NaN : Mvlgamma(x, p),
            (x, _) => MvlgammaDerivative(x, p), e => e.TensorMvlgamma(tensor, p), (e, x, _) => DMvlgamma(e, x, p));
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorEntr<T>(Tensor<T> tensor)
        => SpecialUnary("TensorEntr", tensor,
            x => double.IsNaN(x) ? x : x > 0 ? -x * Math.Log(x) : x == 0 ? 0 : double.NegativeInfinity,
            (x, _) => -(Math.Log(x) + 1), e => e.TensorEntr(tensor), DEntr<T>);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorErfcx<T>(Tensor<T> tensor)
        => SpecialUnary("TensorErfcx", tensor, Erfcx, (x, y) => 2 * x * y - TwoOverSqrtPi, e => e.TensorErfcx(tensor), DErfcx<T>);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorNdtr<T>(Tensor<T> tensor)
        => SpecialUnary("TensorNdtr", tensor, Ndtr, (x, _) => InvSqrtTwoPi * Math.Exp(-0.5 * x * x), e => e.TensorNdtr(tensor), DNdtr<T>);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorLogNdtr<T>(Tensor<T> tensor)
        => SpecialUnary("TensorLogNdtr", tensor, LogNdtr, (x, y) => InvSqrtTwoPi * Math.Exp(-0.5 * x * x - y), e => e.TensorLogNdtr(tensor), DLogNdtr<T>);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorNdtri<T>(Tensor<T> tensor)
        => SpecialUnary("TensorNdtri", tensor, Ndtri, (_, y) => Math.Sqrt(2 * Math.PI) * Math.Exp(0.5 * y * y), e => e.TensorNdtri(tensor), DNdtri<T>);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorBesselJ0<T>(Tensor<T> tensor)
        => SpecialUnary("TensorBesselJ0", tensor, x => BesselJ(0, x), (x, _) => -BesselJ(1, x), e => e.TensorBesselJ0(tensor),
            (e, x, _) => e.TensorNegate(e.TensorBesselJ1(x)));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorBesselJ1<T>(Tensor<T> tensor)
        => SpecialUnary("TensorBesselJ1", tensor, x => BesselJ(1, x),
            (x, y) => x == 0 ? 0.5 : BesselJ(0, x) - y / x, e => e.TensorBesselJ1(tensor), DBesselJ1<T>);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorBesselY0<T>(Tensor<T> tensor)
        => SpecialUnary("TensorBesselY0", tensor, x => BesselY(0, x), (x, _) => -BesselY(1, x), e => e.TensorBesselY0(tensor),
            (e, x, _) => e.TensorNegate(e.TensorBesselY1(x)));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorBesselY1<T>(Tensor<T> tensor)
        => SpecialUnary("TensorBesselY1", tensor, x => BesselY(1, x), (x, y) => BesselY(0, x) - y / x, e => e.TensorBesselY1(tensor), DBesselY1<T>);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorModifiedBesselI0<T>(Tensor<T> tensor)
        => SpecialUnary("TensorModifiedBesselI0", tensor, x => BesselI(0, x), (x, _) => BesselI(1, x), e => e.TensorModifiedBesselI0(tensor),
            (e, x, _) => e.TensorModifiedBesselI1(x));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorModifiedBesselI1<T>(Tensor<T> tensor)
        => SpecialUnary("TensorModifiedBesselI1", tensor, x => BesselI(1, x),
            (x, y) => x == 0 ? 0.5 : BesselI(0, x) - y / x, e => e.TensorModifiedBesselI1(tensor), DModifiedBesselI1<T>);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorModifiedBesselK0<T>(Tensor<T> tensor)
        => SpecialUnary("TensorModifiedBesselK0", tensor, x => BesselK(0, x), (x, _) => -BesselK(1, x), e => e.TensorModifiedBesselK0(tensor),
            (e, x, _) => e.TensorNegate(e.TensorModifiedBesselK1(x)));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorModifiedBesselK1<T>(Tensor<T> tensor)
        => SpecialUnary("TensorModifiedBesselK1", tensor, x => BesselK(1, x), (x, y) => -BesselK(0, x) - y / x, e => e.TensorModifiedBesselK1(tensor), DModifiedBesselK1<T>);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorScaledModifiedBesselK0<T>(Tensor<T> tensor)
        => SpecialUnary("TensorScaledModifiedBesselK0", tensor, x => BesselKScaled(0, x),
            (x, y) => y - BesselKScaled(1, x), e => e.TensorScaledModifiedBesselK0(tensor), DScaledModifiedBesselK0<T>);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorScaledModifiedBesselK1<T>(Tensor<T> tensor)
        => SpecialUnary("TensorScaledModifiedBesselK1", tensor, x => BesselKScaled(1, x),
            (x, y) => y - BesselKScaled(0, x) - y / x, e => e.TensorScaledModifiedBesselK1(tensor), DScaledModifiedBesselK1<T>);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorSphericalBesselJ0<T>(Tensor<T> tensor)
        => SpecialUnary("TensorSphericalBesselJ0", tensor, SphericalBesselJ0,
            (x, _) => Math.Abs(x) < 1e-4 ? -x / 3 : (x * Math.Cos(x) - Math.Sin(x)) / (x * x), e => e.TensorSphericalBesselJ0(tensor),
            DSphericalBesselJ0<T>);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorAiryAi<T>(Tensor<T> tensor)
        => SpecialUnary("TensorAiryAi", tensor, AiryAi, (x, _) => AiryAiDerivative(x), e => e.TensorAiryAi(tensor),
            (_, x, _) => AiryAiPrime(x));

    // Pₙ(x) per element, with the degree taken from n (rounded, as PyTorch truncates an integral n tensor).
    private static Tensor<T> PolynomialOp<T>(string opName, PolynomialKind kind, bool shifted, Tensor<T> x, Tensor<T> n,
        Func<IEngine, Tensor<T>> replay)
        => SpecialBinary(opName, x, n, (v, d) => double.IsNaN(d) ? double.NaN : Polynomial(kind, shifted ? 2 * v - 1 : v, PolynomialDegree(d)), null, null, replay);

    // The recurrence runs once per degree for each element; 2^20 steps is about a millisecond per element.
    private const int MaxPolynomialDegree = 1 << 20;

    // PyTorch casts the degree with static_cast<int64_t>, truncating toward zero (2.7 -> 2, -0.7 -> 0); a negative degree
    // evaluates to 0. A non-finite or larger degree is rejected: the cast is undefined for it, and the recurrence would not
    // finish in practical time.
    private static int PolynomialDegree(double d)
    {
        if (double.IsInfinity(d) || d > MaxPolynomialDegree)
            throw new ArgumentOutOfRangeException(nameof(d), $"polynomial degree must be finite and at most {MaxPolynomialDegree}, got {d}.");
        return d <= int.MinValue ? int.MinValue : (int)Math.Truncate(d);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorChebyshevPolynomialT<T>(Tensor<T> x, Tensor<T> n)
        => PolynomialOp("TensorChebyshevPolynomialT", PolynomialKind.ChebyshevT, false, x, n, e => e.TensorChebyshevPolynomialT(x, n));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorChebyshevPolynomialU<T>(Tensor<T> x, Tensor<T> n)
        => PolynomialOp("TensorChebyshevPolynomialU", PolynomialKind.ChebyshevU, false, x, n, e => e.TensorChebyshevPolynomialU(x, n));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorChebyshevPolynomialV<T>(Tensor<T> x, Tensor<T> n)
        => PolynomialOp("TensorChebyshevPolynomialV", PolynomialKind.ChebyshevV, false, x, n, e => e.TensorChebyshevPolynomialV(x, n));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorChebyshevPolynomialW<T>(Tensor<T> x, Tensor<T> n)
        => PolynomialOp("TensorChebyshevPolynomialW", PolynomialKind.ChebyshevW, false, x, n, e => e.TensorChebyshevPolynomialW(x, n));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorShiftedChebyshevPolynomialT<T>(Tensor<T> x, Tensor<T> n)
        => PolynomialOp("TensorShiftedChebyshevPolynomialT", PolynomialKind.ChebyshevT, true, x, n, e => e.TensorShiftedChebyshevPolynomialT(x, n));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorShiftedChebyshevPolynomialU<T>(Tensor<T> x, Tensor<T> n)
        => PolynomialOp("TensorShiftedChebyshevPolynomialU", PolynomialKind.ChebyshevU, true, x, n, e => e.TensorShiftedChebyshevPolynomialU(x, n));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorShiftedChebyshevPolynomialV<T>(Tensor<T> x, Tensor<T> n)
        => PolynomialOp("TensorShiftedChebyshevPolynomialV", PolynomialKind.ChebyshevV, true, x, n, e => e.TensorShiftedChebyshevPolynomialV(x, n));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorShiftedChebyshevPolynomialW<T>(Tensor<T> x, Tensor<T> n)
        => PolynomialOp("TensorShiftedChebyshevPolynomialW", PolynomialKind.ChebyshevW, true, x, n, e => e.TensorShiftedChebyshevPolynomialW(x, n));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorHermitePolynomialH<T>(Tensor<T> x, Tensor<T> n)
        => PolynomialOp("TensorHermitePolynomialH", PolynomialKind.HermiteH, false, x, n, e => e.TensorHermitePolynomialH(x, n));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorHermitePolynomialHe<T>(Tensor<T> x, Tensor<T> n)
        => PolynomialOp("TensorHermitePolynomialHe", PolynomialKind.HermiteHe, false, x, n, e => e.TensorHermitePolynomialHe(x, n));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorLaguerrePolynomialL<T>(Tensor<T> x, Tensor<T> n)
        => PolynomialOp("TensorLaguerrePolynomialL", PolynomialKind.LaguerreL, false, x, n, e => e.TensorLaguerrePolynomialL(x, n));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorLegendrePolynomialP<T>(Tensor<T> x, Tensor<T> n)
        => PolynomialOp("TensorLegendrePolynomialP", PolynomialKind.LegendreP, false, x, n, e => e.TensorLegendrePolynomialP(x, n));

    /// <summary>The two partial derivatives of a binary op, ∂y/∂a and ∂y/∂b as functions of (a, b, y); null = none.</summary>
    private sealed record BinaryDerivatives(
        Func<double, double, double, double>? WithRespectToA, Func<double, double, double, double>? WithRespectToB);

    // The recorded derivative identifies our exact CPU erf. No other special
    // function or user-defined backward can opt into its storage assumptions.
    internal static bool IsErfBackward<T>(BackwardFunction<T>? backward, object[]? state)
        => backward == SpecialBackward<T>.Unary && HasErfDerivative<T>(state);

    private static bool HasErfDerivative<T>(object[]? state)
        => state is { Length: 2 } && state[1] is Func<IEngine, Tensor<T>, Tensor<T>, Tensor<T>> rule && rule == DErf<T>;

    /// <summary>Backward passes of the element-wise ops above, from their derivatives.</summary>
    private static class SpecialBackward<T>
    {
        public static void Unary(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
            object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
        {
            if (BackwardFunctions<T>.CreatesGraph && savedState.Length > 1
                && savedState[1] is Func<IEngine, Tensor<T>, Tensor<T>, Tensor<T>> recorded)
            {
                BackwardFunctions<T>.AccumulateScaled(grads, inputs[0], gradOutput, recorded(engine, inputs[0], output), engine);
                return;
            }
            var derivative = (Func<double, double, double>)savedState[0];
            var ops = MathHelper.GetNumericOperations<T>();
            var x = inputs[0].IsContiguous ? inputs[0] : inputs[0].Contiguous();
            var y = output.IsContiguous ? output : output.Contiguous();
            var dy = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
            // The first compiled contribution may fill the accumulator directly.
            // The erf derivative depends only on x. Its pooled output is never
            // needed as an operand, and the target must overlap neither x nor dy.
            var direct = HasErfDerivative<T>(savedState) && !gradOutput.IsSparse
                && engine.Unwrap().GetType() == typeof(CpuEngine)
                && DifferentiableOps.IsGradientRequired(inputs[0])
                ? DifferentiableOps.TryGetDirectGradTarget(grads, inputs[0], engine, out _, gradOutput, firstWriteOnly: true)
                : null;
            var gx = direct ?? new Tensor<T>(x._shape);
            using var xsLease = x.Lease();
            var xs = xsLease.Span;
            using var ysLease = y.Lease();
            var ys = ysLease.Span;
            using var gsLease = dy.Lease();
            var gs = gsLease.Span;
            using var dstLease = gx.LeaseWritable();
            var dst = dstLease.Span;
            for (int i = 0; i < dst.Length; i++)
                dst[i] = ops.FromDouble(ops.ToDouble(gs[i]) * derivative(ops.ToDouble(xs[i]), ops.ToDouble(ys[i])));
            if (direct is not null) direct.IncrementVersion();
            else if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gx, engine);
        }

        public static void Binary(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
            object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
        {
            var derivatives = (BinaryDerivatives)savedState[0];
            if (BackwardFunctions<T>.CreatesGraph && savedState.Length > 1 && savedState[1] is RecordedBinaryDerivatives<T> recorded)
            {
                if (derivatives.WithRespectToA is not null && recorded.WithRespectToA is { } ra)
                    BackwardFunctions<T>.AccumulateScaled(grads, inputs[0], gradOutput, ra(engine, inputs[0], inputs[1], output), engine);
                if (derivatives.WithRespectToB is not null && recorded.WithRespectToB is { } rb)
                    BackwardFunctions<T>.AccumulateScaled(grads, inputs[1], gradOutput, rb(engine, inputs[0], inputs[1], output), engine);
                return;
            }
            var ops = MathHelper.GetNumericOperations<T>();
            var a = inputs[0].IsContiguous ? inputs[0] : inputs[0].Contiguous();
            var b = inputs[1].IsContiguous ? inputs[1] : inputs[1].Contiguous();
            var y = output.IsContiguous ? output : output.Contiguous();
            var dy = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
            if (derivatives.WithRespectToA is { } da)
                DifferentiableOps.AccumulateGrad(grads, inputs[0], Partial(da, a, b, y, dy, ops), engine);
            if (derivatives.WithRespectToB is { } db)
                DifferentiableOps.AccumulateGrad(grads, inputs[1], Partial(db, a, b, y, dy, ops), engine);
        }

        private static Tensor<T> Partial(Func<double, double, double, double> d, Tensor<T> a, Tensor<T> b, Tensor<T> y,
            Tensor<T> dy, Interfaces.INumericOperations<T> ops)
        {
            var g = new Tensor<T>(a._shape);
            using var avLease = a.Lease();
            var av = avLease.Span;
            using var bvLease = b.Lease();
            var bv = bvLease.Span;
            using var yvLease = y.Lease();
            var yv = yvLease.Span;
            using var gvLease = dy.Lease();
            var gv = gvLease.Span;
            using var dstLease = g.LeaseWritable();
            var dst = dstLease.Span;
            for (int i = 0; i < dst.Length; i++)
                dst[i] = ops.FromDouble(ops.ToDouble(gv[i]) * d(ops.ToDouble(av[i]), ops.ToDouble(bv[i]), ops.ToDouble(yv[i])));
            return g;
        }
    }
}
