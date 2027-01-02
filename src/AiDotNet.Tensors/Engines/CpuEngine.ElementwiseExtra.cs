using System;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Tensor-level unary maths that until now existed only over spans and <c>Vector&lt;T&gt;</c>.
/// </summary>
/// <remarks>
/// <para>
/// <c>torch.acosh</c>, <c>asinh</c>, <c>exp2</c>, <c>expm1</c>, <c>log10</c>, <c>log1p</c>, <c>log2</c>,
/// <c>rsqrt</c>, <c>tan</c> and <c>trunc</c> were recorded as covered by the <c>Vector&lt;T&gt;</c> overloads of the
/// same name, which take no tensor and sit outside autodiff, so a tensor caller had nothing to call and a gradient
/// through them did not exist. These record on the tape like <see cref="TensorAtanh{T}"/>, and each has an in-place
/// form (<c>acosh_</c> ...).
/// </para>
/// </remarks>
public partial class CpuEngine
{
    private const double Ln2 = 0.69314718055994530942;
    private const double Ln10 = 2.30258509299404568402;

    private enum ExtraUnaryOp : byte
    {
        Rsqrt,
        Trunc,
        Acosh,
        Asinh,
        Exp2,
        Expm1,
        Log10,
        Log1p,
        Log2,
        Tan,
        Asin,
        Acos,
        Atan,
        Atanh
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorAcosh<T>(Tensor<T> tensor)
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            return FastElementwiseExtraUnary(tensor, "TensorAcosh", ExtraUnaryOp.Acosh,
                static (eng, t) => eng.TensorAcosh(t), BackwardFunctions<T>.AcoshBackward);
        return InverseTrigUnary(tensor, "TensorAcosh", AcoshScalar,
            static (eng, t) => eng.TensorAcosh(t), BackwardFunctions<T>.AcoshBackward);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorAsinh<T>(Tensor<T> tensor)
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            return FastElementwiseExtraUnary(tensor, "TensorAsinh", ExtraUnaryOp.Asinh,
                static (eng, t) => eng.TensorAsinh(t), BackwardFunctions<T>.AsinhBackward);
        return InverseTrigUnary(tensor, "TensorAsinh", AsinhScalar,
            static (eng, t) => eng.TensorAsinh(t), BackwardFunctions<T>.AsinhBackward);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorExp2<T>(Tensor<T> tensor)
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            return FastElementwiseExtraUnary(tensor, "TensorExp2", ExtraUnaryOp.Exp2,
                static (eng, t) => eng.TensorExp2(t), BackwardFunctions<T>.Exp2Backward);
        return InverseTrigUnary(tensor, "TensorExp2", static x => Math.Pow(2.0, x),
            static (eng, t) => eng.TensorExp2(t), BackwardFunctions<T>.Exp2Backward);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorExpm1<T>(Tensor<T> tensor)
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            return FastElementwiseExtraUnary(tensor, "TensorExpm1", ExtraUnaryOp.Expm1,
                static (eng, t) => eng.TensorExpm1(t), BackwardFunctions<T>.Expm1Backward);
        return InverseTrigUnary(tensor, "TensorExpm1", Expm1Scalar,
            static (eng, t) => eng.TensorExpm1(t), BackwardFunctions<T>.Expm1Backward);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorLog10<T>(Tensor<T> tensor)
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            return FastElementwiseExtraUnary(tensor, "TensorLog10", ExtraUnaryOp.Log10,
                static (eng, t) => eng.TensorLog10(t), BackwardFunctions<T>.Log10Backward);
        return InverseTrigUnary(tensor, "TensorLog10", Math.Log10,
            static (eng, t) => eng.TensorLog10(t), BackwardFunctions<T>.Log10Backward);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorLog1p<T>(Tensor<T> tensor)
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            return FastElementwiseExtraUnary(tensor, "TensorLog1p", ExtraUnaryOp.Log1p,
                static (eng, t) => eng.TensorLog1p(t), BackwardFunctions<T>.Log1pBackward);
        return InverseTrigUnary(tensor, "TensorLog1p", Log1pScalar,
            static (eng, t) => eng.TensorLog1p(t), BackwardFunctions<T>.Log1pBackward);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorLog2<T>(Tensor<T> tensor)
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            return FastElementwiseExtraUnary(tensor, "TensorLog2", ExtraUnaryOp.Log2,
                static (eng, t) => eng.TensorLog2(t), BackwardFunctions<T>.Log2Backward);
        return InverseTrigUnary(tensor, "TensorLog2", Log2Scalar,
            static (eng, t) => eng.TensorLog2(t), BackwardFunctions<T>.Log2Backward);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorRsqrt<T>(Tensor<T> tensor)
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            return FastElementwiseExtraUnary(tensor, "TensorRsqrt", ExtraUnaryOp.Rsqrt,
                static (eng, t) => eng.TensorRsqrt(t), BackwardFunctions<T>.RsqrtBackward);
        return InverseTrigUnary(tensor, "TensorRsqrt", static x => 1.0 / Math.Sqrt(x),
            static (eng, t) => eng.TensorRsqrt(t), BackwardFunctions<T>.RsqrtBackward);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorTan<T>(Tensor<T> tensor)
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            return FastElementwiseExtraUnary(tensor, "TensorTan", ExtraUnaryOp.Tan,
                static (eng, t) => eng.TensorTan(t), BackwardFunctions<T>.TanBackward);
        return InverseTrigUnary(tensor, "TensorTan", Math.Tan,
            static (eng, t) => eng.TensorTan(t), BackwardFunctions<T>.TanBackward);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorTrunc<T>(Tensor<T> tensor)
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            return FastElementwiseExtraUnary(tensor, "TensorTrunc", ExtraUnaryOp.Trunc,
                static (eng, t) => eng.TensorTrunc(t), BackwardFunctions<T>.TruncBackward);
        return InverseTrigUnary(tensor, "TensorTrunc", Math.Truncate,
            static (eng, t) => eng.TensorTrunc(t), BackwardFunctions<T>.TruncBackward);
    }

    private const int ElementwiseExtraChunkAlignment = 32;

    private unsafe Tensor<T> FastElementwiseExtraUnary<T>(
        Tensor<T> tensor,
        string opName,
        ExtraUnaryOp op,
        Func<IEngine, Tensor<T>, Tensor<T>> reapply,
        BackwardFunction<T> backward)
    {
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));

        if (GraphMode.IsActive)
        {
            var ac = AutoTracer.TryGetCompiledPlan<T>(opName, tensor._shape);
            if (ac is not null) return ac.Execute();
        }

        {
            var scope = GraphMode.Current;
            scope?.BindEngineIfUnset(this);
            if (scope is not null)
            {
                var captured = tensor;
                var capturedApply = reapply;
                return scope.RecordUnary(LazyNodeType.Custom, opName, tensor, tensor._shape,
                    (eng, output) =>
                    {
                        var r = capturedApply(eng, captured);
                        DirectGpuTensorEngine.CopyResultInto(eng, r, output);
                    },
                    backward);
            }
        }

        var tensorOrig = tensor;
        if (!tensor.IsContiguous) tensor = tensor.Contiguous();

        var result = AutoTensorCache.RentOrAllocate<T>(tensor._shape);
        int length = tensor.Length;

        if (length > 0)
        {
            int chunks = Math.Max(1, CpuParallelSettings.ElementwiseChunkCount(length));
            int chunkSize = ((length + chunks - 1) / chunks + ElementwiseExtraChunkAlignment - 1) & ~(ElementwiseExtraChunkAlignment - 1);

            if (typeof(T) == typeof(float))
            {
                using var srcLease = tensor.LeaseReadMemory();
                var srcArr = ReadOnlyKernelArray.Of(srcLease.Memory);
                using var dstLease = result.LeaseArray();
                var dstArr = dstLease.Array;
                if (srcArr is float[] src && dstArr is float[] dst)
                {
                    fixed (float* pSrc = src, pDst = dst)
                    {
                        IntPtr ipSrc = (IntPtr)pSrc, ipDst = (IntPtr)pDst;
                        CpuParallelSettings.ParallelForOrSerial(0, chunks, length, (int chunk) =>
                        {
                            int start = chunk * chunkSize;
                            int count = Math.Min(chunkSize, length - start);
                            if (count <= 0) return;
                            DispatchExtraUnaryFloat(op, (float*)ipSrc + start, (float*)ipDst + start, count);
                        }, deterministicSafe: true);
                    }
                }
            }
            else if (typeof(T) == typeof(double))
            {
                using var srcLease = tensor.LeaseReadMemory();
                var srcArr = ReadOnlyKernelArray.Of(srcLease.Memory);
                using var dstLease = result.LeaseArray();
                var dstArr = dstLease.Array;
                if (srcArr is double[] src && dstArr is double[] dst)
                {
                    fixed (double* pSrc = src, pDst = dst)
                    {
                        IntPtr ipSrc = (IntPtr)pSrc, ipDst = (IntPtr)pDst;
                        CpuParallelSettings.ParallelForOrSerial(0, chunks, length, (int chunk) =>
                        {
                            int start = chunk * chunkSize;
                            int count = Math.Min(chunkSize, length - start);
                            if (count <= 0) return;
                            DispatchExtraUnaryDouble(op, (double*)ipSrc + start, (double*)ipDst + start, count);
                        }, deterministicSafe: true);
                    }
                }
            }
        }

        DifferentiableOps.RecordUnary(opName, result, tensorOrig, backward);
        { var c = tensor; var a = reapply; AutoTracer.RecordOp(opName, result, eng => a(eng, c)); }

        return result;
    }

    [MethodImpl(Compatibility.MethodImplHelper.Hot)]
    private static unsafe void DispatchExtraUnaryFloat(ExtraUnaryOp op, [ReadOnlyOperand] float* src, float* dst, int count)
    {
        switch (op)
        {
            case ExtraUnaryOp.Rsqrt:
                RsqrtFloatSpan(src, dst, count);
                return;
            case ExtraUnaryOp.Trunc:
                TruncFloatSpan(src, dst, count);
                return;
            case ExtraUnaryOp.Log2:
            {
                int i = 0;
#if NET5_0_OR_GREATER
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    dst[i] = MathF.Log2(src[i]);
                    dst[i + 1] = MathF.Log2(src[i + 1]);
                    dst[i + 2] = MathF.Log2(src[i + 2]);
                    dst[i + 3] = MathF.Log2(src[i + 3]);
                }
                for (; i < count; i++) dst[i] = MathF.Log2(src[i]);
#else
                for (; i < count; i++) dst[i] = (float)Log2Scalar(src[i]);
#endif
                return;
            }
            case ExtraUnaryOp.Log10:
            {
                int i = 0;
#if NET5_0_OR_GREATER
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    dst[i] = MathF.Log10(src[i]);
                    dst[i + 1] = MathF.Log10(src[i + 1]);
                    dst[i + 2] = MathF.Log10(src[i + 2]);
                    dst[i + 3] = MathF.Log10(src[i + 3]);
                }
                for (; i < count; i++) dst[i] = MathF.Log10(src[i]);
#else
                for (; i < count; i++) dst[i] = (float)Math.Log10(src[i]);
#endif
                return;
            }
            case ExtraUnaryOp.Log1p:
            {
                for (int i = 0; i < count; i++) dst[i] = (float)Log1pScalar(src[i]);
                return;
            }
            case ExtraUnaryOp.Exp2:
            {
                int i = 0;
#if NET5_0_OR_GREATER
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    dst[i] = MathF.Pow(2.0f, src[i]);
                    dst[i + 1] = MathF.Pow(2.0f, src[i + 1]);
                    dst[i + 2] = MathF.Pow(2.0f, src[i + 2]);
                    dst[i + 3] = MathF.Pow(2.0f, src[i + 3]);
                }
                for (; i < count; i++) dst[i] = MathF.Pow(2.0f, src[i]);
#else
                for (; i < count; i++) dst[i] = (float)Math.Pow(2.0, src[i]);
#endif
                return;
            }
            case ExtraUnaryOp.Expm1:
            {
                for (int i = 0; i < count; i++) dst[i] = (float)Expm1Scalar(src[i]);
                return;
            }
            case ExtraUnaryOp.Acosh:
            {
                int i = 0;
#if NET5_0_OR_GREATER
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    dst[i] = MathF.Acosh(src[i]);
                    dst[i + 1] = MathF.Acosh(src[i + 1]);
                    dst[i + 2] = MathF.Acosh(src[i + 2]);
                    dst[i + 3] = MathF.Acosh(src[i + 3]);
                }
                for (; i < count; i++) dst[i] = MathF.Acosh(src[i]);
#else
                for (; i < count; i++) dst[i] = (float)AcoshScalar(src[i]);
#endif
                return;
            }
            case ExtraUnaryOp.Asinh:
            {
                int i = 0;
#if NET5_0_OR_GREATER
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    dst[i] = MathF.Asinh(src[i]);
                    dst[i + 1] = MathF.Asinh(src[i + 1]);
                    dst[i + 2] = MathF.Asinh(src[i + 2]);
                    dst[i + 3] = MathF.Asinh(src[i + 3]);
                }
                for (; i < count; i++) dst[i] = MathF.Asinh(src[i]);
#else
                for (; i < count; i++) dst[i] = (float)AsinhScalar(src[i]);
#endif
                return;
            }
            case ExtraUnaryOp.Tan:
            {
                int i = 0;
#if NET5_0_OR_GREATER
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    dst[i] = MathF.Tan(src[i]);
                    dst[i + 1] = MathF.Tan(src[i + 1]);
                    dst[i + 2] = MathF.Tan(src[i + 2]);
                    dst[i + 3] = MathF.Tan(src[i + 3]);
                }
                for (; i < count; i++) dst[i] = MathF.Tan(src[i]);
#else
                for (; i < count; i++) dst[i] = (float)Math.Tan(src[i]);
#endif
                return;
            }
            case ExtraUnaryOp.Asin:
            {
                int i = 0;
#if NET5_0_OR_GREATER
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    dst[i] = MathF.Asin(src[i]);
                    dst[i + 1] = MathF.Asin(src[i + 1]);
                    dst[i + 2] = MathF.Asin(src[i + 2]);
                    dst[i + 3] = MathF.Asin(src[i + 3]);
                }
                for (; i < count; i++) dst[i] = MathF.Asin(src[i]);
#else
                for (; i < count; i++) dst[i] = (float)Math.Asin(src[i]);
#endif
                return;
            }
            case ExtraUnaryOp.Acos:
            {
                int i = 0;
#if NET5_0_OR_GREATER
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    dst[i] = MathF.Acos(src[i]);
                    dst[i + 1] = MathF.Acos(src[i + 1]);
                    dst[i + 2] = MathF.Acos(src[i + 2]);
                    dst[i + 3] = MathF.Acos(src[i + 3]);
                }
                for (; i < count; i++) dst[i] = MathF.Acos(src[i]);
#else
                for (; i < count; i++) dst[i] = (float)Math.Acos(src[i]);
#endif
                return;
            }
            case ExtraUnaryOp.Atan:
            {
                int i = 0;
#if NET5_0_OR_GREATER
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    dst[i] = MathF.Atan(src[i]);
                    dst[i + 1] = MathF.Atan(src[i + 1]);
                    dst[i + 2] = MathF.Atan(src[i + 2]);
                    dst[i + 3] = MathF.Atan(src[i + 3]);
                }
                for (; i < count; i++) dst[i] = MathF.Atan(src[i]);
#else
                for (; i < count; i++) dst[i] = (float)Math.Atan(src[i]);
#endif
                return;
            }
            case ExtraUnaryOp.Atanh:
            {
                int i = 0;
#if NET5_0_OR_GREATER
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    dst[i] = MathF.Atanh(src[i]);
                    dst[i + 1] = MathF.Atanh(src[i + 1]);
                    dst[i + 2] = MathF.Atanh(src[i + 2]);
                    dst[i + 3] = MathF.Atanh(src[i + 3]);
                }
                for (; i < count; i++) dst[i] = MathF.Atanh(src[i]);
#else
                for (; i < count; i++) dst[i] = (float)AtanhScalar(src[i]);
#endif
                return;
            }
        }
    }

    [MethodImpl(Compatibility.MethodImplHelper.Hot)]
    private static unsafe void DispatchExtraUnaryDouble(ExtraUnaryOp op, [ReadOnlyOperand] double* src, double* dst, int count)
    {
        switch (op)
        {
            case ExtraUnaryOp.Rsqrt:
                RsqrtDoubleSpan(src, dst, count);
                return;
            case ExtraUnaryOp.Trunc:
                TruncDoubleSpan(src, dst, count);
                return;
            case ExtraUnaryOp.Log2:
            {
                int i = 0;
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    dst[i] = Log2Scalar(src[i]);
                    dst[i + 1] = Log2Scalar(src[i + 1]);
                    dst[i + 2] = Log2Scalar(src[i + 2]);
                    dst[i + 3] = Log2Scalar(src[i + 3]);
                }
                for (; i < count; i++) dst[i] = Log2Scalar(src[i]);
                return;
            }
            case ExtraUnaryOp.Log10:
            {
                int i = 0;
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    dst[i] = Math.Log10(src[i]);
                    dst[i + 1] = Math.Log10(src[i + 1]);
                    dst[i + 2] = Math.Log10(src[i + 2]);
                    dst[i + 3] = Math.Log10(src[i + 3]);
                }
                for (; i < count; i++) dst[i] = Math.Log10(src[i]);
                return;
            }
            case ExtraUnaryOp.Log1p:
            {
                for (int i = 0; i < count; i++) dst[i] = Log1pScalar(src[i]);
                return;
            }
            case ExtraUnaryOp.Exp2:
            {
                int i = 0;
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    dst[i] = Math.Pow(2.0, src[i]);
                    dst[i + 1] = Math.Pow(2.0, src[i + 1]);
                    dst[i + 2] = Math.Pow(2.0, src[i + 2]);
                    dst[i + 3] = Math.Pow(2.0, src[i + 3]);
                }
                for (; i < count; i++) dst[i] = Math.Pow(2.0, src[i]);
                return;
            }
            case ExtraUnaryOp.Expm1:
            {
                for (int i = 0; i < count; i++) dst[i] = Expm1Scalar(src[i]);
                return;
            }
            case ExtraUnaryOp.Acosh:
            {
                int i = 0;
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    dst[i] = AcoshScalar(src[i]);
                    dst[i + 1] = AcoshScalar(src[i + 1]);
                    dst[i + 2] = AcoshScalar(src[i + 2]);
                    dst[i + 3] = AcoshScalar(src[i + 3]);
                }
                for (; i < count; i++) dst[i] = AcoshScalar(src[i]);
                return;
            }
            case ExtraUnaryOp.Asinh:
            {
                int i = 0;
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    dst[i] = AsinhScalar(src[i]);
                    dst[i + 1] = AsinhScalar(src[i + 1]);
                    dst[i + 2] = AsinhScalar(src[i + 2]);
                    dst[i + 3] = AsinhScalar(src[i + 3]);
                }
                for (; i < count; i++) dst[i] = AsinhScalar(src[i]);
                return;
            }
            case ExtraUnaryOp.Tan:
            {
                int i = 0;
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    dst[i] = Math.Tan(src[i]);
                    dst[i + 1] = Math.Tan(src[i + 1]);
                    dst[i + 2] = Math.Tan(src[i + 2]);
                    dst[i + 3] = Math.Tan(src[i + 3]);
                }
                for (; i < count; i++) dst[i] = Math.Tan(src[i]);
                return;
            }
            case ExtraUnaryOp.Asin:
            {
                int i = 0;
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    dst[i] = Math.Asin(src[i]);
                    dst[i + 1] = Math.Asin(src[i + 1]);
                    dst[i + 2] = Math.Asin(src[i + 2]);
                    dst[i + 3] = Math.Asin(src[i + 3]);
                }
                for (; i < count; i++) dst[i] = Math.Asin(src[i]);
                return;
            }
            case ExtraUnaryOp.Acos:
            {
                int i = 0;
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    dst[i] = Math.Acos(src[i]);
                    dst[i + 1] = Math.Acos(src[i + 1]);
                    dst[i + 2] = Math.Acos(src[i + 2]);
                    dst[i + 3] = Math.Acos(src[i + 3]);
                }
                for (; i < count; i++) dst[i] = Math.Acos(src[i]);
                return;
            }
            case ExtraUnaryOp.Atan:
            {
                int i = 0;
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    dst[i] = Math.Atan(src[i]);
                    dst[i + 1] = Math.Atan(src[i + 1]);
                    dst[i + 2] = Math.Atan(src[i + 2]);
                    dst[i + 3] = Math.Atan(src[i + 3]);
                }
                for (; i < count; i++) dst[i] = Math.Atan(src[i]);
                return;
            }
            case ExtraUnaryOp.Atanh:
            {
                int i = 0;
                int unrolled = count & ~3;
                for (; i < unrolled; i += 4)
                {
                    dst[i] = AtanhScalar(src[i]);
                    dst[i + 1] = AtanhScalar(src[i + 1]);
                    dst[i + 2] = AtanhScalar(src[i + 2]);
                    dst[i + 3] = AtanhScalar(src[i + 3]);
                }
                for (; i < count; i++) dst[i] = AtanhScalar(src[i]);
                return;
            }
        }
    }

    [MethodImpl(Compatibility.MethodImplHelper.Hot)]
    private static unsafe void RsqrtFloatSpan([ReadOnlyOperand] float* src, float* dst, int count)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported)
        {
            var vOne = Vector256.Create(1.0f);
            for (; i + 32 <= count; i += 32)
            {
                Avx.Store(dst + i, Avx.Divide(vOne, Avx.Sqrt(Avx.LoadVector256(src + i))));
                Avx.Store(dst + i + 8, Avx.Divide(vOne, Avx.Sqrt(Avx.LoadVector256(src + i + 8))));
                Avx.Store(dst + i + 16, Avx.Divide(vOne, Avx.Sqrt(Avx.LoadVector256(src + i + 16))));
                Avx.Store(dst + i + 24, Avx.Divide(vOne, Avx.Sqrt(Avx.LoadVector256(src + i + 24))));
            }
            for (; i + 8 <= count; i += 8)
                Avx.Store(dst + i, Avx.Divide(vOne, Avx.Sqrt(Avx.LoadVector256(src + i))));
        }
        if (Sse.IsSupported)
        {
            var vOne128 = Vector128.Create(1.0f);
            for (; i + 4 <= count; i += 4)
                Sse.Store(dst + i, Sse.Divide(vOne128, Sse.Sqrt(Sse.LoadVector128(src + i))));
        }
        for (; i < count; i++)
            dst[i] = 1.0f / MathF.Sqrt(src[i]);
#else
        for (; i < count; i++)
            dst[i] = 1.0f / (float)Math.Sqrt(src[i]);
#endif
    }

    [MethodImpl(Compatibility.MethodImplHelper.Hot)]
    private static unsafe void RsqrtDoubleSpan([ReadOnlyOperand] double* src, double* dst, int count)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported)
        {
            var vOne = Vector256.Create(1.0);
            for (; i + 16 <= count; i += 16)
            {
                Avx.Store(dst + i, Avx.Divide(vOne, Avx.Sqrt(Avx.LoadVector256(src + i))));
                Avx.Store(dst + i + 4, Avx.Divide(vOne, Avx.Sqrt(Avx.LoadVector256(src + i + 4))));
                Avx.Store(dst + i + 8, Avx.Divide(vOne, Avx.Sqrt(Avx.LoadVector256(src + i + 8))));
                Avx.Store(dst + i + 12, Avx.Divide(vOne, Avx.Sqrt(Avx.LoadVector256(src + i + 12))));
            }
            for (; i + 4 <= count; i += 4)
                Avx.Store(dst + i, Avx.Divide(vOne, Avx.Sqrt(Avx.LoadVector256(src + i))));
        }
        if (Sse2.IsSupported)
        {
            var vOne128 = Vector128.Create(1.0);
            for (; i + 2 <= count; i += 2)
                Sse2.Store(dst + i, Sse2.Divide(vOne128, Sse2.Sqrt(Sse2.LoadVector128(src + i))));
        }
#endif
        for (; i < count; i++)
            dst[i] = 1.0 / Math.Sqrt(src[i]);
    }

    [MethodImpl(Compatibility.MethodImplHelper.Hot)]
    private static unsafe void TruncFloatSpan([ReadOnlyOperand] float* src, float* dst, int count)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported)
        {
            for (; i + 32 <= count; i += 32)
            {
                Avx.Store(dst + i, Avx.RoundToZero(Avx.LoadVector256(src + i)));
                Avx.Store(dst + i + 8, Avx.RoundToZero(Avx.LoadVector256(src + i + 8)));
                Avx.Store(dst + i + 16, Avx.RoundToZero(Avx.LoadVector256(src + i + 16)));
                Avx.Store(dst + i + 24, Avx.RoundToZero(Avx.LoadVector256(src + i + 24)));
            }
            for (; i + 8 <= count; i += 8)
                Avx.Store(dst + i, Avx.RoundToZero(Avx.LoadVector256(src + i)));
        }
        if (Sse41.IsSupported)
        {
            for (; i + 4 <= count; i += 4)
                Sse.Store(dst + i, Sse41.RoundToZero(Sse.LoadVector128(src + i)));
        }
        for (; i < count; i++)
            dst[i] = MathF.Truncate(src[i]);
#else
        for (; i < count; i++)
            dst[i] = (float)Math.Truncate(src[i]);
#endif
    }

    [MethodImpl(Compatibility.MethodImplHelper.Hot)]
    private static unsafe void TruncDoubleSpan([ReadOnlyOperand] double* src, double* dst, int count)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported)
        {
            for (; i + 16 <= count; i += 16)
            {
                Avx.Store(dst + i, Avx.RoundToZero(Avx.LoadVector256(src + i)));
                Avx.Store(dst + i + 4, Avx.RoundToZero(Avx.LoadVector256(src + i + 4)));
                Avx.Store(dst + i + 8, Avx.RoundToZero(Avx.LoadVector256(src + i + 8)));
                Avx.Store(dst + i + 12, Avx.RoundToZero(Avx.LoadVector256(src + i + 12)));
            }
            for (; i + 4 <= count; i += 4)
                Avx.Store(dst + i, Avx.RoundToZero(Avx.LoadVector256(src + i)));
        }
        if (Sse41.IsSupported)
        {
            for (; i + 2 <= count; i += 2)
                Sse2.Store(dst + i, Sse41.RoundToZero(Sse2.LoadVector128(src + i)));
        }
#endif
        for (; i < count; i++)
            dst[i] = Math.Truncate(src[i]);
    }

    /// <summary>acosh with torch's edges: NaN below 1, +infinity at +infinity.</summary>
    private static double AcoshScalar(double x)
    {
#if NET5_0_OR_GREATER
        return Math.Acosh(x);
#else
        if (x < 1.0 || double.IsNaN(x)) return double.NaN;
        // log(x + sqrt(x^2 - 1)) overflows x^2 for large x; there acosh(x) = log(2x) to double precision.
        if (x > 1e8) return Math.Log(x) + Ln2;
        double t = x - 1.0;
        // log1p keeps the digits of x just above 1, where x + sqrt(x^2 - 1) is 1 + (small).
        return Log1pScalar(t + Math.Sqrt(2.0 * t + t * t));
#endif
    }

    /// <summary>asinh, odd and accurate for tiny and huge |x|.</summary>
    private static double AsinhScalar(double x)
    {
#if NET5_0_OR_GREATER
        return Math.Asinh(x);
#else
        if (double.IsNaN(x) || double.IsInfinity(x)) return x;
        double a = Math.Abs(x);
        double r = a > 1e8
            ? Math.Log(a) + Ln2
            : Log1pScalar(a + a * a / (1.0 + Math.Sqrt(1.0 + a * a)));
        return x < 0 ? -r : r;
#endif
    }

    /// <summary>
    /// log(1 + x) without losing a tiny x to the rounding of 1 + x (Kahan: the ratio x / (u - 1) corrects for exactly
    /// the rounding error u carries).
    /// </summary>
    private static double Log1pScalar(double x)
    {
        double u = 1.0 + x;
        if (u == 1.0) return x;
        if (double.IsInfinity(u)) return u;
        // The ratio first: Math.Log(u) * x overflows for x near double.MaxValue although the result is finite.
        return Math.Log(u) * (x / (u - 1.0));
    }

    /// <summary>exp(x) - 1 without cancellation near 0 (Kahan's correction, as in <see cref="Log1pScalar"/>).</summary>
    private static double Expm1Scalar(double x)
    {
        double u = Math.Exp(x);
        if (u == 1.0) return x;
        double um1 = u - 1.0;
        if (um1 == -1.0) return -1.0;
        if (double.IsInfinity(u)) return u;
        // The ratio first: for x just under ln(double.MaxValue), um1 * x overflows although the result is finite.
        return um1 * (x / Math.Log(u));
    }

    private static double Log2Scalar(double x)
    {
#if NETCOREAPP3_0_OR_GREATER
        return Math.Log2(x);
#else
        return Math.Log(x) / Ln2;
#endif
    }
}
