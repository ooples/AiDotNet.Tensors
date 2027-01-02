using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif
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
    private enum SpecialUnaryFastKind : byte
    {
        None = 0,
        Scale,
        Hardtanh,
        Softsign,
        LogSigmoid,
        Celu,
        Signbit,
        IsPosInf,
        IsNegInf,
        IsReal
    }

    // y = f(x) element-wise; dy/dx = derivative(x, y) when the op is differentiable. recordedDerivative(engine, x, y)
    // is the same derivative written as recorded engine ops: under create-graph the backward multiplies by it, so the
    // gradient stays differentiable in both the upstream gradient and x (see SpecialBackward.Unary).
    private static Tensor<T> SpecialUnary<T>(string opName, Tensor<T> tensor, Func<double, double> f,
        Func<double, double, double>? derivative, Func<IEngine, Tensor<T>> replay,
        Func<IEngine, Tensor<T>, Tensor<T>, Tensor<T>>? recordedDerivative = null)
        => SpecialUnaryCore(opName, tensor, SpecialUnaryFastKind.None, 0.0, 0.0, f, derivative, replay, recordedDerivative);

    private static unsafe Tensor<T> SpecialUnaryCore<T>(string opName, Tensor<T> tensor,
        SpecialUnaryFastKind fastKind, double param1, double param2,
        Func<double, double> f,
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
            var source = tensor.IsContiguous ? tensor : tensor.Contiguous();
            var res = TensorAllocator.Rent<T>(tensor._shape);
            int len = source.Length;
            if (len > 0)
            {
                using var srcLease = source.LeaseReadMemory();
                using var dstLease = res.LeaseArray();
                if (ReadOnlyKernelArray.Of(srcLease.Memory) is float[] srcArr && dstLease.Array is float[] dstArr)
                {
                    int chunks = Math.Max(1, CpuParallelSettings.ElementwiseChunkCount(len));
                    int chunkSize = ((len + chunks - 1) / chunks + ElementwiseExtraChunkAlignment - 1) & ~(ElementwiseExtraChunkAlignment - 1);
                    fixed (float* pSrc = srcArr, pDst = dstArr)
                    {
                        IntPtr ipSrc = (IntPtr)pSrc, ipDst = (IntPtr)pDst;
                        CpuParallelSettings.ParallelForOrSerial(0, chunks, len, (int chunk) =>
                        {
                            int start = chunk * chunkSize;
                            int count = Math.Min(chunkSize, len - start);
                            if (count <= 0) return;
                            DispatchSpecialUnaryFloat(fastKind, param1, param2, f, (float*)ipSrc + start, (float*)ipDst + start, count);
                        }, deterministicSafe: true);
                    }
                }
            }
            result = res;
        }
        else if (typeof(T) == typeof(double))
        {
            var source = tensor.IsContiguous ? tensor : tensor.Contiguous();
            var res = TensorAllocator.Rent<T>(tensor._shape);
            int len = source.Length;
            if (len > 0)
            {
                using var srcLease = source.LeaseReadMemory();
                using var dstLease = res.LeaseArray();
                if (ReadOnlyKernelArray.Of(srcLease.Memory) is double[] srcArr && dstLease.Array is double[] dstArr)
                {
                    int chunks = Math.Max(1, CpuParallelSettings.ElementwiseChunkCount(len));
                    int chunkSize = ((len + chunks - 1) / chunks + ElementwiseExtraChunkAlignment - 1) & ~(ElementwiseExtraChunkAlignment - 1);
                    fixed (double* pSrc = srcArr, pDst = dstArr)
                    {
                        IntPtr ipSrc = (IntPtr)pSrc, ipDst = (IntPtr)pDst;
                        CpuParallelSettings.ParallelForOrSerial(0, chunks, len, (int chunk) =>
                        {
                            int start = chunk * chunkSize;
                            int count = Math.Min(chunkSize, len - start);
                            if (count <= 0) return;
                            DispatchSpecialUnaryDouble(fastKind, param1, param2, f, (double*)ipSrc + start, (double*)ipDst + start, count);
                        }, deterministicSafe: true);
                    }
                }
            }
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

    [MethodImpl(Compatibility.MethodImplHelper.Hot)]
    private static unsafe void DispatchSpecialUnaryFloat(
        SpecialUnaryFastKind fastKind, double param1, double param2, Func<double, double> f,
        [ReadOnlyOperand] float* src, float* dst, int count)
    {
        int i = 0;
        switch (fastKind)
        {
            case SpecialUnaryFastKind.Scale:
            {
                float factor = (float)param1;
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vFac = Vector256.Create(factor);
                    for (; i + 32 <= count; i += 32)
                    {
                        Avx.Store(dst + i, Avx.Multiply(Avx.LoadVector256(src + i), vFac));
                        Avx.Store(dst + i + 8, Avx.Multiply(Avx.LoadVector256(src + i + 8), vFac));
                        Avx.Store(dst + i + 16, Avx.Multiply(Avx.LoadVector256(src + i + 16), vFac));
                        Avx.Store(dst + i + 24, Avx.Multiply(Avx.LoadVector256(src + i + 24), vFac));
                    }
                    for (; i + 8 <= count; i += 8)
                        Avx.Store(dst + i, Avx.Multiply(Avx.LoadVector256(src + i), vFac));
                }
                if (Sse.IsSupported)
                {
                    var vFac128 = Vector128.Create(factor);
                    for (; i + 4 <= count; i += 4)
                        Sse.Store(dst + i, Sse.Multiply(Sse.LoadVector128(src + i), vFac128));
                }
#endif
                for (; i < count; i++) dst[i] = src[i] * factor;
                return;
            }
            case SpecialUnaryFastKind.Hardtanh:
            {
                float minF = (float)param1;
                float maxF = (float)param2;
#if NET5_0_OR_GREATER
                // VMAXPS(vMin, v) returns v if v is NaN; VMINPS(vMax, t) returns t if t is NaN -> exact NaN propagation when min <= max.
                if (!float.IsNaN(minF) && !float.IsNaN(maxF) && minF <= maxF)
                {
                    if (Avx.IsSupported)
                    {
                        var vMin = Vector256.Create(minF);
                        var vMax = Vector256.Create(maxF);
                        for (; i + 32 <= count; i += 32)
                        {
                            Avx.Store(dst + i, Avx.Min(vMax, Avx.Max(vMin, Avx.LoadVector256(src + i))));
                            Avx.Store(dst + i + 8, Avx.Min(vMax, Avx.Max(vMin, Avx.LoadVector256(src + i + 8))));
                            Avx.Store(dst + i + 16, Avx.Min(vMax, Avx.Max(vMin, Avx.LoadVector256(src + i + 16))));
                            Avx.Store(dst + i + 24, Avx.Min(vMax, Avx.Max(vMin, Avx.LoadVector256(src + i + 24))));
                        }
                        for (; i + 8 <= count; i += 8)
                            Avx.Store(dst + i, Avx.Min(vMax, Avx.Max(vMin, Avx.LoadVector256(src + i))));
                    }
                    if (Sse.IsSupported)
                    {
                        var vMin128 = Vector128.Create(minF);
                        var vMax128 = Vector128.Create(maxF);
                        for (; i + 4 <= count; i += 4)
                            Sse.Store(dst + i, Sse.Min(vMax128, Sse.Max(vMin128, Sse.LoadVector128(src + i))));
                    }
                }
#endif
                for (; i < count; i++) dst[i] = (float)Math.Min(Math.Max(src[i], param1), param2);
                return;
            }
            case SpecialUnaryFastKind.Softsign:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vOne = Vector256.Create(1.0f);
                    var vSign = Vector256.Create(-0.0f);
                    for (; i + 32 <= count; i += 32)
                    {
                        var x0 = Avx.LoadVector256(src + i);
                        var x1 = Avx.LoadVector256(src + i + 8);
                        var x2 = Avx.LoadVector256(src + i + 16);
                        var x3 = Avx.LoadVector256(src + i + 24);
                        Avx.Store(dst + i, Avx.Divide(x0, Avx.Add(vOne, Avx.AndNot(vSign, x0))));
                        Avx.Store(dst + i + 8, Avx.Divide(x1, Avx.Add(vOne, Avx.AndNot(vSign, x1))));
                        Avx.Store(dst + i + 16, Avx.Divide(x2, Avx.Add(vOne, Avx.AndNot(vSign, x2))));
                        Avx.Store(dst + i + 24, Avx.Divide(x3, Avx.Add(vOne, Avx.AndNot(vSign, x3))));
                    }
                    for (; i + 8 <= count; i += 8)
                    {
                        var x = Avx.LoadVector256(src + i);
                        Avx.Store(dst + i, Avx.Divide(x, Avx.Add(vOne, Avx.AndNot(vSign, x))));
                    }
                }
                if (Sse.IsSupported)
                {
                    var vOne128 = Vector128.Create(1.0f);
                    var vSign128 = Vector128.Create(-0.0f);
                    for (; i + 4 <= count; i += 4)
                    {
                        var x = Sse.LoadVector128(src + i);
                        Sse.Store(dst + i, Sse.Divide(x, Sse.Add(vOne128, Sse.AndNot(vSign128, x))));
                    }
                }
                for (; i < count; i++)
                {
                    float x = src[i];
                    dst[i] = x / (1.0f + MathF.Abs(x));
                }
#else
                for (; i < count; i++)
                {
                    float x = src[i];
                    dst[i] = x / (1.0f + Math.Abs(x));
                }
#endif
                return;
            }
            case SpecialUnaryFastKind.LogSigmoid:
            {
#if NET5_0_OR_GREATER
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    float x0 = src[i], x1 = src[i + 1], x2 = src[i + 2], x3 = src[i + 3];
                    dst[i] = MathF.Min(x0, 0f) - MathF.Log(1f + MathF.Exp(-MathF.Abs(x0)));
                    dst[i + 1] = MathF.Min(x1, 0f) - MathF.Log(1f + MathF.Exp(-MathF.Abs(x1)));
                    dst[i + 2] = MathF.Min(x2, 0f) - MathF.Log(1f + MathF.Exp(-MathF.Abs(x2)));
                    dst[i + 3] = MathF.Min(x3, 0f) - MathF.Log(1f + MathF.Exp(-MathF.Abs(x3)));
                }
                for (; i < count; i++)
                {
                    float x = src[i];
                    dst[i] = MathF.Min(x, 0f) - MathF.Log(1f + MathF.Exp(-MathF.Abs(x)));
                }
#else
                for (; i < count; i++)
                {
                    double x = src[i];
                    dst[i] = (float)(Math.Min(x, 0.0) - Math.Log(1.0 + Math.Exp(-Math.Abs(x))));
                }
#endif
                return;
            }
            case SpecialUnaryFastKind.Celu:
            {
                float alphaF = (float)param1;
                float invAlphaF = 1.0f / alphaF;
#if NET5_0_OR_GREATER
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    float x0 = src[i], x1 = src[i + 1], x2 = src[i + 2], x3 = src[i + 3];
                    dst[i] = x0 > 0f ? x0 : alphaF * (MathF.Exp(x0 * invAlphaF) - 1f);
                    dst[i + 1] = x1 > 0f ? x1 : alphaF * (MathF.Exp(x1 * invAlphaF) - 1f);
                    dst[i + 2] = x2 > 0f ? x2 : alphaF * (MathF.Exp(x2 * invAlphaF) - 1f);
                    dst[i + 3] = x3 > 0f ? x3 : alphaF * (MathF.Exp(x3 * invAlphaF) - 1f);
                }
                for (; i < count; i++)
                {
                    float x = src[i];
                    dst[i] = x > 0f ? x : alphaF * (MathF.Exp(x * invAlphaF) - 1f);
                }
#else
                for (; i < count; i++)
                {
                    double x = src[i];
                    dst[i] = (float)(x > 0.0 ? x : param1 * (Math.Exp(x / param1) - 1.0));
                }
#endif
                return;
            }
            case SpecialUnaryFastKind.Signbit:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vZero = Vector256<float>.Zero;
                    var vOne = Vector256.Create(1.0f);
                    for (; i + 32 <= count; i += 32)
                    {
                        Avx.Store(dst + i, Avx.BlendVariable(vZero, vOne, Avx.LoadVector256(src + i)));
                        Avx.Store(dst + i + 8, Avx.BlendVariable(vZero, vOne, Avx.LoadVector256(src + i + 8)));
                        Avx.Store(dst + i + 16, Avx.BlendVariable(vZero, vOne, Avx.LoadVector256(src + i + 16)));
                        Avx.Store(dst + i + 24, Avx.BlendVariable(vZero, vOne, Avx.LoadVector256(src + i + 24)));
                    }
                    for (; i + 8 <= count; i += 8)
                        Avx.Store(dst + i, Avx.BlendVariable(vZero, vOne, Avx.LoadVector256(src + i)));
                }
                if (Sse41.IsSupported)
                {
                    var vZero128 = Vector128<float>.Zero;
                    var vOne128 = Vector128.Create(1.0f);
                    for (; i + 4 <= count; i += 4)
                        Sse.Store(dst + i, Sse41.BlendVariable(vZero128, vOne128, Sse.LoadVector128(src + i)));
                }
#endif
                for (; i < count; i++) dst[i] = BitConverter.DoubleToInt64Bits(src[i]) < 0 ? 1.0f : 0.0f;
                return;
            }
            case SpecialUnaryFastKind.IsPosInf:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vPosInf = Vector256.Create(float.PositiveInfinity);
                    var vOne = Vector256.Create(1.0f);
                    for (; i + 32 <= count; i += 32)
                    {
                        Avx.Store(dst + i, Avx.And(Avx.CompareEqual(Avx.LoadVector256(src + i), vPosInf), vOne));
                        Avx.Store(dst + i + 8, Avx.And(Avx.CompareEqual(Avx.LoadVector256(src + i + 8), vPosInf), vOne));
                        Avx.Store(dst + i + 16, Avx.And(Avx.CompareEqual(Avx.LoadVector256(src + i + 16), vPosInf), vOne));
                        Avx.Store(dst + i + 24, Avx.And(Avx.CompareEqual(Avx.LoadVector256(src + i + 24), vPosInf), vOne));
                    }
                    for (; i + 8 <= count; i += 8)
                        Avx.Store(dst + i, Avx.And(Avx.CompareEqual(Avx.LoadVector256(src + i), vPosInf), vOne));
                }
                if (Sse.IsSupported)
                {
                    var vPosInf128 = Vector128.Create(float.PositiveInfinity);
                    var vOne128 = Vector128.Create(1.0f);
                    for (; i + 4 <= count; i += 4)
                        Sse.Store(dst + i, Sse.And(Sse.CompareEqual(Sse.LoadVector128(src + i), vPosInf128), vOne128));
                }
#endif
                for (; i < count; i++) dst[i] = float.IsPositiveInfinity(src[i]) ? 1.0f : 0.0f;
                return;
            }
            case SpecialUnaryFastKind.IsNegInf:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vNegInf = Vector256.Create(float.NegativeInfinity);
                    var vOne = Vector256.Create(1.0f);
                    for (; i + 32 <= count; i += 32)
                    {
                        Avx.Store(dst + i, Avx.And(Avx.CompareEqual(Avx.LoadVector256(src + i), vNegInf), vOne));
                        Avx.Store(dst + i + 8, Avx.And(Avx.CompareEqual(Avx.LoadVector256(src + i + 8), vNegInf), vOne));
                        Avx.Store(dst + i + 16, Avx.And(Avx.CompareEqual(Avx.LoadVector256(src + i + 16), vNegInf), vOne));
                        Avx.Store(dst + i + 24, Avx.And(Avx.CompareEqual(Avx.LoadVector256(src + i + 24), vNegInf), vOne));
                    }
                    for (; i + 8 <= count; i += 8)
                        Avx.Store(dst + i, Avx.And(Avx.CompareEqual(Avx.LoadVector256(src + i), vNegInf), vOne));
                }
                if (Sse.IsSupported)
                {
                    var vNegInf128 = Vector128.Create(float.NegativeInfinity);
                    var vOne128 = Vector128.Create(1.0f);
                    for (; i + 4 <= count; i += 4)
                        Sse.Store(dst + i, Sse.And(Sse.CompareEqual(Sse.LoadVector128(src + i), vNegInf128), vOne128));
                }
#endif
                for (; i < count; i++) dst[i] = float.IsNegativeInfinity(src[i]) ? 1.0f : 0.0f;
                return;
            }
            case SpecialUnaryFastKind.IsReal:
            {
                new Span<float>(dst, count).Fill(1.0f);
                return;
            }
            default:
                for (; i < count; i++) dst[i] = (float)f(src[i]);
                return;
        }
    }

    [MethodImpl(Compatibility.MethodImplHelper.Hot)]
    private static unsafe void DispatchSpecialUnaryDouble(
        SpecialUnaryFastKind fastKind, double param1, double param2, Func<double, double> f,
        [ReadOnlyOperand] double* src, double* dst, int count)
    {
        int i = 0;
        switch (fastKind)
        {
            case SpecialUnaryFastKind.Scale:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vFac = Vector256.Create(param1);
                    for (; i + 16 <= count; i += 16)
                    {
                        Avx.Store(dst + i, Avx.Multiply(Avx.LoadVector256(src + i), vFac));
                        Avx.Store(dst + i + 4, Avx.Multiply(Avx.LoadVector256(src + i + 4), vFac));
                        Avx.Store(dst + i + 8, Avx.Multiply(Avx.LoadVector256(src + i + 8), vFac));
                        Avx.Store(dst + i + 12, Avx.Multiply(Avx.LoadVector256(src + i + 12), vFac));
                    }
                    for (; i + 4 <= count; i += 4)
                        Avx.Store(dst + i, Avx.Multiply(Avx.LoadVector256(src + i), vFac));
                }
                if (Sse2.IsSupported)
                {
                    var vFac128 = Vector128.Create(param1);
                    for (; i + 2 <= count; i += 2)
                        Sse2.Store(dst + i, Sse2.Multiply(Sse2.LoadVector128(src + i), vFac128));
                }
#endif
                for (; i < count; i++) dst[i] = src[i] * param1;
                return;
            }
            case SpecialUnaryFastKind.Hardtanh:
            {
#if NET5_0_OR_GREATER
                if (!double.IsNaN(param1) && !double.IsNaN(param2) && param1 <= param2)
                {
                    if (Avx.IsSupported)
                    {
                        var vMin = Vector256.Create(param1);
                        var vMax = Vector256.Create(param2);
                        for (; i + 16 <= count; i += 16)
                        {
                            Avx.Store(dst + i, Avx.Min(vMax, Avx.Max(vMin, Avx.LoadVector256(src + i))));
                            Avx.Store(dst + i + 4, Avx.Min(vMax, Avx.Max(vMin, Avx.LoadVector256(src + i + 4))));
                            Avx.Store(dst + i + 8, Avx.Min(vMax, Avx.Max(vMin, Avx.LoadVector256(src + i + 8))));
                            Avx.Store(dst + i + 12, Avx.Min(vMax, Avx.Max(vMin, Avx.LoadVector256(src + i + 12))));
                        }
                        for (; i + 4 <= count; i += 4)
                            Avx.Store(dst + i, Avx.Min(vMax, Avx.Max(vMin, Avx.LoadVector256(src + i))));
                    }
                    if (Sse2.IsSupported)
                    {
                        var vMin128 = Vector128.Create(param1);
                        var vMax128 = Vector128.Create(param2);
                        for (; i + 2 <= count; i += 2)
                            Sse2.Store(dst + i, Sse2.Min(vMax128, Sse2.Max(vMin128, Sse2.LoadVector128(src + i))));
                    }
                }
#endif
                for (; i < count; i++) dst[i] = Math.Min(Math.Max(src[i], param1), param2);
                return;
            }
            case SpecialUnaryFastKind.Softsign:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vOne = Vector256.Create(1.0);
                    var vSign = Vector256.Create(-0.0);
                    for (; i + 16 <= count; i += 16)
                    {
                        var x0 = Avx.LoadVector256(src + i);
                        var x1 = Avx.LoadVector256(src + i + 4);
                        var x2 = Avx.LoadVector256(src + i + 8);
                        var x3 = Avx.LoadVector256(src + i + 12);
                        Avx.Store(dst + i, Avx.Divide(x0, Avx.Add(vOne, Avx.AndNot(vSign, x0))));
                        Avx.Store(dst + i + 4, Avx.Divide(x1, Avx.Add(vOne, Avx.AndNot(vSign, x1))));
                        Avx.Store(dst + i + 8, Avx.Divide(x2, Avx.Add(vOne, Avx.AndNot(vSign, x2))));
                        Avx.Store(dst + i + 12, Avx.Divide(x3, Avx.Add(vOne, Avx.AndNot(vSign, x3))));
                    }
                    for (; i + 4 <= count; i += 4)
                    {
                        var x = Avx.LoadVector256(src + i);
                        Avx.Store(dst + i, Avx.Divide(x, Avx.Add(vOne, Avx.AndNot(vSign, x))));
                    }
                }
                if (Sse2.IsSupported)
                {
                    var vOne128 = Vector128.Create(1.0);
                    var vSign128 = Vector128.Create(-0.0);
                    for (; i + 2 <= count; i += 2)
                    {
                        var x = Sse2.LoadVector128(src + i);
                        Sse2.Store(dst + i, Sse2.Divide(x, Sse2.Add(vOne128, Sse2.AndNot(vSign128, x))));
                    }
                }
#endif
                for (; i < count; i++)
                {
                    double x = src[i];
                    dst[i] = x / (1.0 + Math.Abs(x));
                }
                return;
            }
            case SpecialUnaryFastKind.LogSigmoid:
            {
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    double x0 = src[i], x1 = src[i + 1], x2 = src[i + 2], x3 = src[i + 3];
                    dst[i] = Math.Min(x0, 0.0) - Math.Log(1.0 + Math.Exp(-Math.Abs(x0)));
                    dst[i + 1] = Math.Min(x1, 0.0) - Math.Log(1.0 + Math.Exp(-Math.Abs(x1)));
                    dst[i + 2] = Math.Min(x2, 0.0) - Math.Log(1.0 + Math.Exp(-Math.Abs(x2)));
                    dst[i + 3] = Math.Min(x3, 0.0) - Math.Log(1.0 + Math.Exp(-Math.Abs(x3)));
                }
                for (; i < count; i++)
                {
                    double x = src[i];
                    dst[i] = Math.Min(x, 0.0) - Math.Log(1.0 + Math.Exp(-Math.Abs(x)));
                }
                return;
            }
            case SpecialUnaryFastKind.Celu:
            {
                double invAlpha = 1.0 / param1;
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    double x0 = src[i], x1 = src[i + 1], x2 = src[i + 2], x3 = src[i + 3];
                    dst[i] = x0 > 0.0 ? x0 : param1 * (Math.Exp(x0 * invAlpha) - 1.0);
                    dst[i + 1] = x1 > 0.0 ? x1 : param1 * (Math.Exp(x1 * invAlpha) - 1.0);
                    dst[i + 2] = x2 > 0.0 ? x2 : param1 * (Math.Exp(x2 * invAlpha) - 1.0);
                    dst[i + 3] = x3 > 0.0 ? x3 : param1 * (Math.Exp(x3 * invAlpha) - 1.0);
                }
                for (; i < count; i++)
                {
                    double x = src[i];
                    dst[i] = x > 0.0 ? x : param1 * (Math.Exp(x * invAlpha) - 1.0);
                }
                return;
            }
            case SpecialUnaryFastKind.Signbit:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vZero = Vector256<double>.Zero;
                    var vOne = Vector256.Create(1.0);
                    for (; i + 16 <= count; i += 16)
                    {
                        Avx.Store(dst + i, Avx.BlendVariable(vZero, vOne, Avx.LoadVector256(src + i)));
                        Avx.Store(dst + i + 4, Avx.BlendVariable(vZero, vOne, Avx.LoadVector256(src + i + 4)));
                        Avx.Store(dst + i + 8, Avx.BlendVariable(vZero, vOne, Avx.LoadVector256(src + i + 8)));
                        Avx.Store(dst + i + 12, Avx.BlendVariable(vZero, vOne, Avx.LoadVector256(src + i + 12)));
                    }
                    for (; i + 4 <= count; i += 4)
                        Avx.Store(dst + i, Avx.BlendVariable(vZero, vOne, Avx.LoadVector256(src + i)));
                }
                if (Sse41.IsSupported)
                {
                    var vZero128 = Vector128<double>.Zero;
                    var vOne128 = Vector128.Create(1.0);
                    for (; i + 2 <= count; i += 2)
                        Sse2.Store(dst + i, Sse41.BlendVariable(vZero128, vOne128, Sse2.LoadVector128(src + i)));
                }
#endif
                for (; i < count; i++) dst[i] = BitConverter.DoubleToInt64Bits(src[i]) < 0 ? 1.0 : 0.0;
                return;
            }
            case SpecialUnaryFastKind.IsPosInf:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vPosInf = Vector256.Create(double.PositiveInfinity);
                    var vOne = Vector256.Create(1.0);
                    for (; i + 16 <= count; i += 16)
                    {
                        Avx.Store(dst + i, Avx.And(Avx.CompareEqual(Avx.LoadVector256(src + i), vPosInf), vOne));
                        Avx.Store(dst + i + 4, Avx.And(Avx.CompareEqual(Avx.LoadVector256(src + i + 4), vPosInf), vOne));
                        Avx.Store(dst + i + 8, Avx.And(Avx.CompareEqual(Avx.LoadVector256(src + i + 8), vPosInf), vOne));
                        Avx.Store(dst + i + 12, Avx.And(Avx.CompareEqual(Avx.LoadVector256(src + i + 12), vPosInf), vOne));
                    }
                    for (; i + 4 <= count; i += 4)
                        Avx.Store(dst + i, Avx.And(Avx.CompareEqual(Avx.LoadVector256(src + i), vPosInf), vOne));
                }
                if (Sse2.IsSupported)
                {
                    var vPosInf128 = Vector128.Create(double.PositiveInfinity);
                    var vOne128 = Vector128.Create(1.0);
                    for (; i + 2 <= count; i += 2)
                        Sse2.Store(dst + i, Sse2.And(Sse2.CompareEqual(Sse2.LoadVector128(src + i), vPosInf128), vOne128));
                }
#endif
                for (; i < count; i++) dst[i] = double.IsPositiveInfinity(src[i]) ? 1.0 : 0.0;
                return;
            }
            case SpecialUnaryFastKind.IsNegInf:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vNegInf = Vector256.Create(double.NegativeInfinity);
                    var vOne = Vector256.Create(1.0);
                    for (; i + 16 <= count; i += 16)
                    {
                        Avx.Store(dst + i, Avx.And(Avx.CompareEqual(Avx.LoadVector256(src + i), vNegInf), vOne));
                        Avx.Store(dst + i + 4, Avx.And(Avx.CompareEqual(Avx.LoadVector256(src + i + 4), vNegInf), vOne));
                        Avx.Store(dst + i + 8, Avx.And(Avx.CompareEqual(Avx.LoadVector256(src + i + 8), vNegInf), vOne));
                        Avx.Store(dst + i + 12, Avx.And(Avx.CompareEqual(Avx.LoadVector256(src + i + 12), vNegInf), vOne));
                    }
                    for (; i + 4 <= count; i += 4)
                        Avx.Store(dst + i, Avx.And(Avx.CompareEqual(Avx.LoadVector256(src + i), vNegInf), vOne));
                }
                if (Sse2.IsSupported)
                {
                    var vNegInf128 = Vector128.Create(double.NegativeInfinity);
                    var vOne128 = Vector128.Create(1.0);
                    for (; i + 2 <= count; i += 2)
                        Sse2.Store(dst + i, Sse2.And(Sse2.CompareEqual(Sse2.LoadVector128(src + i), vNegInf128), vOne128));
                }
#endif
                for (; i < count; i++) dst[i] = double.IsNegativeInfinity(src[i]) ? 1.0 : 0.0;
                return;
            }
            case SpecialUnaryFastKind.IsReal:
            {
                new Span<double>(dst, count).Fill(1.0);
                return;
            }
            default:
                for (; i < count; i++) dst[i] = f(src[i]);
                return;
        }
    }

    private enum SpecialBinaryFastKind : byte
    {
        None = 0,
        GreaterEqual,
        LessEqual,
        FloorDivide,
        Heaviside,
        Fmax,
        Fmin
    }

    // y = f(a, b) element-wise over equal shapes; ∂y/∂a and ∂y/∂b = da/db(a, b, y) when given.
    // recorded: the same partials as recorded engine ops of (engine, a, b, y), used under create-graph.
    private static Tensor<T> SpecialBinary<T>(string opName, Tensor<T> a, Tensor<T> b, Func<double, double, double> f,
        Func<double, double, double, double>? da, Func<double, double, double, double>? db, Func<IEngine, Tensor<T>> replay,
        RecordedBinaryDerivatives<T>? recorded = null)
        => SpecialBinaryCore(opName, a, b, SpecialBinaryFastKind.None, f, da, db, replay, recorded);

    private static Tensor<T> SpecialBinaryCore<T>(string opName, Tensor<T> a, Tensor<T> b,
        SpecialBinaryFastKind fastKind, Func<double, double, double> f,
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
            var aContig = a.IsContiguous ? a : a.Contiguous();
            var bContig = b.IsContiguous ? b : b.Contiguous();
            var res = TensorAllocator.Rent<T>(a._shape);
            int len = aContig.Length;
            if (len > 0)
            {
                using var aLease = aContig.LeaseReadMemory();
                using var bLease = bContig.LeaseReadMemory();
                using var dstLease = res.LeaseArray();
                int chunks = Math.Max(1, CpuParallelSettings.ElementwiseChunkCount(len));
                int chunkSize = ((len + chunks - 1) / chunks + ElementwiseExtraChunkAlignment - 1) & ~(ElementwiseExtraChunkAlignment - 1);
                if (typeof(T) == typeof(float) &&
                    ReadOnlyKernelArray.Of(aLease.Memory) is float[] aArr &&
                    ReadOnlyKernelArray.Of(bLease.Memory) is float[] bArr &&
                    dstLease.Array is float[] dArr)
                {
                    unsafe
                    {
                        fixed (float* pA = aArr, pB = bArr, pD = dArr)
                        {
                            IntPtr ipA = (IntPtr)pA, ipB = (IntPtr)pB, ipD = (IntPtr)pD;
                            CpuParallelSettings.ParallelForOrSerial(0, chunks, len, (int chunk) =>
                            {
                                int start = chunk * chunkSize;
                                int count = Math.Min(chunkSize, len - start);
                                if (count <= 0) return;
                                DispatchSpecialBinaryFloat(fastKind, f, (float*)ipA + start, (float*)ipB + start, (float*)ipD + start, count);
                            }, deterministicSafe: true);
                        }
                    }
                }
                else if (typeof(T) == typeof(double) &&
                    ReadOnlyKernelArray.Of(aLease.Memory) is double[] aArrD &&
                    ReadOnlyKernelArray.Of(bLease.Memory) is double[] bArrD &&
                    dstLease.Array is double[] dArrD)
                {
                    unsafe
                    {
                        fixed (double* pA = aArrD, pB = bArrD, pD = dArrD)
                        {
                            IntPtr ipA = (IntPtr)pA, ipB = (IntPtr)pB, ipD = (IntPtr)pD;
                            CpuParallelSettings.ParallelForOrSerial(0, chunks, len, (int chunk) =>
                            {
                                int start = chunk * chunkSize;
                                int count = Math.Min(chunkSize, len - start);
                                if (count <= 0) return;
                                DispatchSpecialBinaryDouble(fastKind, f, (double*)ipA + start, (double*)ipB + start, (double*)ipD + start, count);
                            }, deterministicSafe: true);
                        }
                    }
                }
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
        => SpecialUnaryCore("TensorDeg2Rad", tensor, SpecialUnaryFastKind.Scale, Math.PI / 180.0, 0.0,
            x => x * (Math.PI / 180), (_, _) => Math.PI / 180, e => e.TensorDeg2Rad(tensor),
            (_, x, _) => BackwardFunctions<T>.ConstantLike(x, Math.PI / 180));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorRad2Deg<T>(Tensor<T> tensor)
        => SpecialUnaryCore("TensorRad2Deg", tensor, SpecialUnaryFastKind.Scale, 180.0 / Math.PI, 0.0,
            x => x * (180 / Math.PI), (_, _) => 180 / Math.PI, e => e.TensorRad2Deg(tensor),
            (_, x, _) => BackwardFunctions<T>.ConstantLike(x, 180 / Math.PI));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorPositive<T>(Tensor<T> tensor)
        => tensor ?? throw new ArgumentNullException(nameof(tensor));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorSignbit<T>(Tensor<T> tensor)
        => SpecialUnaryCore("TensorSignbit", tensor, SpecialUnaryFastKind.Signbit, 0.0, 0.0,
            x => BitConverter.DoubleToInt64Bits(x) < 0 ? 1.0 : 0.0, null, e => e.TensorSignbit(tensor));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorIsPosInf<T>(Tensor<T> tensor)
        => SpecialUnaryCore("TensorIsPosInf", tensor, SpecialUnaryFastKind.IsPosInf, 0.0, 0.0,
            x => double.IsPositiveInfinity(x) ? 1.0 : 0.0, null, e => e.TensorIsPosInf(tensor));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorIsNegInf<T>(Tensor<T> tensor)
        => SpecialUnaryCore("TensorIsNegInf", tensor, SpecialUnaryFastKind.IsNegInf, 0.0, 0.0,
            x => double.IsNegativeInfinity(x) ? 1.0 : 0.0, null, e => e.TensorIsNegInf(tensor));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorIsReal<T>(Tensor<T> tensor)
        => SpecialUnaryCore("TensorIsReal", tensor, SpecialUnaryFastKind.IsReal, 0.0, 0.0,
            _ => 1.0, null, e => e.TensorIsReal(tensor));

    [MethodImpl(Compatibility.MethodImplHelper.Hot)]
    private static unsafe void DispatchSpecialBinaryFloat(
        SpecialBinaryFastKind fastKind, Func<double, double, double> f,
        [ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* dst, int count)
    {
        int i = 0;
        switch (fastKind)
        {
            case SpecialBinaryFastKind.GreaterEqual:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vOne = Vector256.Create(1.0f);
                    for (; i + 32 <= count; i += 32)
                    {
                        Avx.Store(dst + i, Avx.And(Avx.CompareGreaterThanOrEqual(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)), vOne));
                        Avx.Store(dst + i + 8, Avx.And(Avx.CompareGreaterThanOrEqual(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8)), vOne));
                        Avx.Store(dst + i + 16, Avx.And(Avx.CompareGreaterThanOrEqual(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16)), vOne));
                        Avx.Store(dst + i + 24, Avx.And(Avx.CompareGreaterThanOrEqual(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24)), vOne));
                    }
                    for (; i + 8 <= count; i += 8)
                        Avx.Store(dst + i, Avx.And(Avx.CompareGreaterThanOrEqual(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)), vOne));
                }
                if (Sse.IsSupported)
                {
                    var vOne128 = Vector128.Create(1.0f);
                    for (; i + 4 <= count; i += 4)
                        Sse.Store(dst + i, Sse.And(Sse.CompareGreaterThanOrEqual(Sse.LoadVector128(a + i), Sse.LoadVector128(b + i)), vOne128));
                }
#endif
                for (; i < count; i++) dst[i] = a[i] >= b[i] ? 1.0f : 0.0f;
                return;
            }
            case SpecialBinaryFastKind.LessEqual:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vOne = Vector256.Create(1.0f);
                    for (; i + 32 <= count; i += 32)
                    {
                        Avx.Store(dst + i, Avx.And(Avx.CompareLessThanOrEqual(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)), vOne));
                        Avx.Store(dst + i + 8, Avx.And(Avx.CompareLessThanOrEqual(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8)), vOne));
                        Avx.Store(dst + i + 16, Avx.And(Avx.CompareLessThanOrEqual(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16)), vOne));
                        Avx.Store(dst + i + 24, Avx.And(Avx.CompareLessThanOrEqual(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24)), vOne));
                    }
                    for (; i + 8 <= count; i += 8)
                        Avx.Store(dst + i, Avx.And(Avx.CompareLessThanOrEqual(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)), vOne));
                }
                if (Sse.IsSupported)
                {
                    var vOne128 = Vector128.Create(1.0f);
                    for (; i + 4 <= count; i += 4)
                        Sse.Store(dst + i, Sse.And(Sse.CompareLessThanOrEqual(Sse.LoadVector128(a + i), Sse.LoadVector128(b + i)), vOne128));
                }
#endif
                for (; i < count; i++) dst[i] = a[i] <= b[i] ? 1.0f : 0.0f;
                return;
            }
            case SpecialBinaryFastKind.FloorDivide:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    for (; i + 32 <= count; i += 32)
                    {
                        Avx.Store(dst + i, Avx.Floor(Avx.Divide(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i))));
                        Avx.Store(dst + i + 8, Avx.Floor(Avx.Divide(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8))));
                        Avx.Store(dst + i + 16, Avx.Floor(Avx.Divide(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16))));
                        Avx.Store(dst + i + 24, Avx.Floor(Avx.Divide(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24))));
                    }
                    for (; i + 8 <= count; i += 8)
                        Avx.Store(dst + i, Avx.Floor(Avx.Divide(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i))));
                }
                if (Sse41.IsSupported)
                {
                    for (; i + 4 <= count; i += 4)
                        Sse.Store(dst + i, Sse41.Floor(Sse.Divide(Sse.LoadVector128(a + i), Sse.LoadVector128(b + i))));
                }
                for (; i < count; i++) dst[i] = MathF.Floor(a[i] / b[i]);
#else
                for (; i < count; i++) dst[i] = (float)Math.Floor(a[i] / (double)b[i]);
#endif
                return;
            }
            case SpecialBinaryFastKind.Heaviside:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vZero = Vector256<float>.Zero;
                    var vOne = Vector256.Create(1.0f);
                    for (; i + 8 <= count; i += 8)
                    {
                        var vx = Avx.LoadVector256(a + i);
                        var vv = Avx.LoadVector256(b + i);
                        var res = Avx.And(Avx.CompareGreaterThan(vx, vZero), vOne);
                        res = Avx.BlendVariable(res, vv, Avx.CompareEqual(vx, vZero));
                        res = Avx.BlendVariable(res, vx, Avx.CompareUnordered(vx, vx));
                        Avx.Store(dst + i, res);
                    }
                }
#endif
                for (; i < count; i++)
                {
                    float x = a[i];
                    dst[i] = float.IsNaN(x) ? x : x < 0f ? 0f : x > 0f ? 1f : b[i];
                }
                return;
            }
            case SpecialBinaryFastKind.Fmax:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vZero = Vector256<float>.Zero;
                    for (; i + 8 <= count; i += 8)
                    {
                        var va = Avx.LoadVector256(a + i);
                        var vb = Avx.LoadVector256(b + i);
                        // VMAXPS(vb, va) returns va when vb is NaN; if va is NaN, blend picks vb.
                        var res = Avx.BlendVariable(Avx.Max(vb, va), vb, Avx.CompareUnordered(va, va));
                        var bothZero = Avx.And(Avx.CompareEqual(va, vZero), Avx.CompareEqual(vb, vZero));
                        res = Avx.BlendVariable(res, Avx.And(va, vb), bothZero);
                        Avx.Store(dst + i, res);
                    }
                }
#endif
                for (; i < count; i++) dst[i] = (float)AiDotNet.Tensors.Helpers.IeeeMinMax.MaxNumber(a[i], b[i]);
                return;
            }
            case SpecialBinaryFastKind.Fmin:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vZero = Vector256<float>.Zero;
                    for (; i + 8 <= count; i += 8)
                    {
                        var va = Avx.LoadVector256(a + i);
                        var vb = Avx.LoadVector256(b + i);
                        var res = Avx.BlendVariable(Avx.Min(vb, va), vb, Avx.CompareUnordered(va, va));
                        var bothZero = Avx.And(Avx.CompareEqual(va, vZero), Avx.CompareEqual(vb, vZero));
                        res = Avx.BlendVariable(res, Avx.Or(va, vb), bothZero);
                        Avx.Store(dst + i, res);
                    }
                }
#endif
                for (; i < count; i++) dst[i] = (float)AiDotNet.Tensors.Helpers.IeeeMinMax.MinNumber(a[i], b[i]);
                return;
            }
            default:
                for (; i < count; i++) dst[i] = (float)f(a[i], b[i]);
                return;
        }
    }

    [MethodImpl(Compatibility.MethodImplHelper.Hot)]
    private static unsafe void DispatchSpecialBinaryDouble(
        SpecialBinaryFastKind fastKind, Func<double, double, double> f,
        [ReadOnlyOperand] double* a, [ReadOnlyOperand] double* b, double* dst, int count)
    {
        int i = 0;
        switch (fastKind)
        {
            case SpecialBinaryFastKind.GreaterEqual:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vOne = Vector256.Create(1.0);
                    for (; i + 16 <= count; i += 16)
                    {
                        Avx.Store(dst + i, Avx.And(Avx.CompareGreaterThanOrEqual(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)), vOne));
                        Avx.Store(dst + i + 4, Avx.And(Avx.CompareGreaterThanOrEqual(Avx.LoadVector256(a + i + 4), Avx.LoadVector256(b + i + 4)), vOne));
                        Avx.Store(dst + i + 8, Avx.And(Avx.CompareGreaterThanOrEqual(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8)), vOne));
                        Avx.Store(dst + i + 12, Avx.And(Avx.CompareGreaterThanOrEqual(Avx.LoadVector256(a + i + 12), Avx.LoadVector256(b + i + 12)), vOne));
                    }
                    for (; i + 4 <= count; i += 4)
                        Avx.Store(dst + i, Avx.And(Avx.CompareGreaterThanOrEqual(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)), vOne));
                }
                if (Sse2.IsSupported)
                {
                    var vOne128 = Vector128.Create(1.0);
                    for (; i + 2 <= count; i += 2)
                        Sse2.Store(dst + i, Sse2.And(Sse2.CompareGreaterThanOrEqual(Sse2.LoadVector128(a + i), Sse2.LoadVector128(b + i)), vOne128));
                }
#endif
                for (; i < count; i++) dst[i] = a[i] >= b[i] ? 1.0 : 0.0;
                return;
            }
            case SpecialBinaryFastKind.LessEqual:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vOne = Vector256.Create(1.0);
                    for (; i + 16 <= count; i += 16)
                    {
                        Avx.Store(dst + i, Avx.And(Avx.CompareLessThanOrEqual(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)), vOne));
                        Avx.Store(dst + i + 4, Avx.And(Avx.CompareLessThanOrEqual(Avx.LoadVector256(a + i + 4), Avx.LoadVector256(b + i + 4)), vOne));
                        Avx.Store(dst + i + 8, Avx.And(Avx.CompareLessThanOrEqual(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8)), vOne));
                        Avx.Store(dst + i + 12, Avx.And(Avx.CompareLessThanOrEqual(Avx.LoadVector256(a + i + 12), Avx.LoadVector256(b + i + 12)), vOne));
                    }
                    for (; i + 4 <= count; i += 4)
                        Avx.Store(dst + i, Avx.And(Avx.CompareLessThanOrEqual(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)), vOne));
                }
                if (Sse2.IsSupported)
                {
                    var vOne128 = Vector128.Create(1.0);
                    for (; i + 2 <= count; i += 2)
                        Sse2.Store(dst + i, Sse2.And(Sse2.CompareLessThanOrEqual(Sse2.LoadVector128(a + i), Sse2.LoadVector128(b + i)), vOne128));
                }
#endif
                for (; i < count; i++) dst[i] = a[i] <= b[i] ? 1.0 : 0.0;
                return;
            }
            case SpecialBinaryFastKind.FloorDivide:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    for (; i + 16 <= count; i += 16)
                    {
                        Avx.Store(dst + i, Avx.Floor(Avx.Divide(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i))));
                        Avx.Store(dst + i + 4, Avx.Floor(Avx.Divide(Avx.LoadVector256(a + i + 4), Avx.LoadVector256(b + i + 4))));
                        Avx.Store(dst + i + 8, Avx.Floor(Avx.Divide(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8))));
                        Avx.Store(dst + i + 12, Avx.Floor(Avx.Divide(Avx.LoadVector256(a + i + 12), Avx.LoadVector256(b + i + 12))));
                    }
                    for (; i + 4 <= count; i += 4)
                        Avx.Store(dst + i, Avx.Floor(Avx.Divide(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i))));
                }
                if (Sse41.IsSupported)
                {
                    for (; i + 2 <= count; i += 2)
                        Sse2.Store(dst + i, Sse41.Floor(Sse2.Divide(Sse2.LoadVector128(a + i), Sse2.LoadVector128(b + i))));
                }
#endif
                for (; i < count; i++) dst[i] = Math.Floor(a[i] / b[i]);
                return;
            }
            case SpecialBinaryFastKind.Heaviside:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vZero = Vector256<double>.Zero;
                    var vOne = Vector256.Create(1.0);
                    for (; i + 4 <= count; i += 4)
                    {
                        var vx = Avx.LoadVector256(a + i);
                        var vv = Avx.LoadVector256(b + i);
                        var res = Avx.And(Avx.CompareGreaterThan(vx, vZero), vOne);
                        res = Avx.BlendVariable(res, vv, Avx.CompareEqual(vx, vZero));
                        res = Avx.BlendVariable(res, vx, Avx.CompareUnordered(vx, vx));
                        Avx.Store(dst + i, res);
                    }
                }
#endif
                for (; i < count; i++)
                {
                    double x = a[i];
                    dst[i] = double.IsNaN(x) ? x : x < 0.0 ? 0.0 : x > 0.0 ? 1.0 : b[i];
                }
                return;
            }
            case SpecialBinaryFastKind.Fmax:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vZero = Vector256<double>.Zero;
                    for (; i + 4 <= count; i += 4)
                    {
                        var va = Avx.LoadVector256(a + i);
                        var vb = Avx.LoadVector256(b + i);
                        var res = Avx.BlendVariable(Avx.Max(vb, va), vb, Avx.CompareUnordered(va, va));
                        var bothZero = Avx.And(Avx.CompareEqual(va, vZero), Avx.CompareEqual(vb, vZero));
                        res = Avx.BlendVariable(res, Avx.And(va, vb), bothZero);
                        Avx.Store(dst + i, res);
                    }
                }
#endif
                for (; i < count; i++) dst[i] = AiDotNet.Tensors.Helpers.IeeeMinMax.MaxNumber(a[i], b[i]);
                return;
            }
            case SpecialBinaryFastKind.Fmin:
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vZero = Vector256<double>.Zero;
                    for (; i + 4 <= count; i += 4)
                    {
                        var va = Avx.LoadVector256(a + i);
                        var vb = Avx.LoadVector256(b + i);
                        var res = Avx.BlendVariable(Avx.Min(vb, va), vb, Avx.CompareUnordered(va, va));
                        var bothZero = Avx.And(Avx.CompareEqual(va, vZero), Avx.CompareEqual(vb, vZero));
                        res = Avx.BlendVariable(res, Avx.Or(va, vb), bothZero);
                        Avx.Store(dst + i, res);
                    }
                }
#endif
                for (; i < count; i++) dst[i] = AiDotNet.Tensors.Helpers.IeeeMinMax.MinNumber(a[i], b[i]);
                return;
            }
            default:
                for (; i < count; i++) dst[i] = f(a[i], b[i]);
                return;
        }
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorGreaterEqual<T>(Tensor<T> a, Tensor<T> b)
        => SpecialBinaryCore("TensorGreaterEqual", a, b, SpecialBinaryFastKind.GreaterEqual,
            (x, y) => x >= y ? 1 : 0, null, null, e => e.TensorGreaterEqual(a, b));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorLessEqual<T>(Tensor<T> a, Tensor<T> b)
        => SpecialBinaryCore("TensorLessEqual", a, b, SpecialBinaryFastKind.LessEqual,
            (x, y) => x <= y ? 1 : 0, null, null, e => e.TensorLessEqual(a, b));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorHeaviside<T>(Tensor<T> tensor, Tensor<T> values)
        => SpecialBinaryCore("TensorHeaviside", tensor, values, SpecialBinaryFastKind.Heaviside,
            (x, v) => double.IsNaN(x) ? x : x < 0 ? 0 : x > 0 ? 1 : v,
            null, null, e => e.TensorHeaviside(tensor, values));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorFmax<T>(Tensor<T> a, Tensor<T> b)
        => SpecialBinaryCore("TensorFmax", a, b, SpecialBinaryFastKind.Fmax,
            (x, y) => AiDotNet.Tensors.Helpers.IeeeMinMax.MaxNumber(x, y),
            (x, y, _) => x >= y || double.IsNaN(y) ? 1 : 0, (x, y, _) => x >= y || double.IsNaN(y) ? 0 : 1,
            e => e.TensorFmax(a, b), FminFmaxRecorded<T>(max: true));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorFmin<T>(Tensor<T> a, Tensor<T> b)
        => SpecialBinaryCore("TensorFmin", a, b, SpecialBinaryFastKind.Fmin,
            (x, y) => AiDotNet.Tensors.Helpers.IeeeMinMax.MinNumber(x, y),
            (x, y, _) => x <= y || double.IsNaN(y) ? 1 : 0, (x, y, _) => x <= y || double.IsNaN(y) ? 0 : 1,
            e => e.TensorFmin(a, b), FminFmaxRecorded<T>(max: false));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorFloorDivide<T>(Tensor<T> a, Tensor<T> b)
    {
        if (IsIntegral<T>())
            return IntegerBinary("TensorFloorDivide", a, b, (x, y) => FloorDiv(x, y), e => e.TensorFloorDivide(a, b));
        return SpecialBinaryCore("TensorFloorDivide", a, b, SpecialBinaryFastKind.FloorDivide,
            (x, y) => Math.Floor(x / y), null, null, e => e.TensorFloorDivide(a, b));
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
