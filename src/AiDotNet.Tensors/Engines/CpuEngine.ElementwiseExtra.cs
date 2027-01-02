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

    /// <inheritdoc/>
    public virtual Tensor<T> TensorAcosh<T>(Tensor<T> tensor) =>
        InverseTrigUnary(tensor, "TensorAcosh", AcoshScalar,
            static (eng, t) => eng.TensorAcosh(t), BackwardFunctions<T>.AcoshBackward);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorAsinh<T>(Tensor<T> tensor) =>
        InverseTrigUnary(tensor, "TensorAsinh", AsinhScalar,
            static (eng, t) => eng.TensorAsinh(t), BackwardFunctions<T>.AsinhBackward);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorExp2<T>(Tensor<T> tensor) =>
        ElementwiseExtraSimdUnary(tensor, "TensorExp2", Exp2RangeFloat, Exp2RangeDouble,
            static x => Math.Pow(2.0, x),
            static (eng, t) => eng.TensorExp2(t), BackwardFunctions<T>.Exp2Backward);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorExpm1<T>(Tensor<T> tensor) =>
        InverseTrigUnary(tensor, "TensorExpm1", Expm1Scalar,
            static (eng, t) => eng.TensorExpm1(t), BackwardFunctions<T>.Expm1Backward);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorLog10<T>(Tensor<T> tensor) =>
        ElementwiseExtraSimdUnary(tensor, "TensorLog10", Log10RangeFloat, Log10RangeDouble,
            Math.Log10,
            static (eng, t) => eng.TensorLog10(t), BackwardFunctions<T>.Log10Backward);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorLog1p<T>(Tensor<T> tensor) =>
        InverseTrigUnary(tensor, "TensorLog1p", Log1pScalar,
            static (eng, t) => eng.TensorLog1p(t), BackwardFunctions<T>.Log1pBackward);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorLog2<T>(Tensor<T> tensor) =>
        ElementwiseExtraSimdUnary(tensor, "TensorLog2", Log2RangeFloat, Log2RangeDouble,
            Log2Scalar,
            static (eng, t) => eng.TensorLog2(t), BackwardFunctions<T>.Log2Backward);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorRsqrt<T>(Tensor<T> tensor) =>
        InverseTrigUnary(tensor, "TensorRsqrt", static x => 1.0 / Math.Sqrt(x),
            static (eng, t) => eng.TensorRsqrt(t), BackwardFunctions<T>.RsqrtBackward);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorTan<T>(Tensor<T> tensor) =>
        InverseTrigUnary(tensor, "TensorTan", Math.Tan,
            static (eng, t) => eng.TensorTan(t), BackwardFunctions<T>.TanBackward);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorTrunc<T>(Tensor<T> tensor) =>
        InverseTrigUnary(tensor, "TensorTrunc", Math.Truncate,
            static (eng, t) => eng.TensorTrunc(t), BackwardFunctions<T>.TruncBackward);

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

    private const int ElementwiseExtraParallelThreshold = 32768;
    private const int ElementwiseExtraChunkSize = 16384;

    private delegate void FloatRangeKernel([ReadOnlyOperand] float[] src, float[] dst, int start, int count);
    private delegate void DoubleRangeKernel([ReadOnlyOperand] double[] src, double[] dst, int start, int count);

    private Tensor<T> ElementwiseExtraSimdUnary<T>(
        Tensor<T> tensor,
        string opName,
        FloatRangeKernel floatKernel,
        DoubleRangeKernel doubleKernel,
        Func<double, double> scalar,
        Func<IEngine, Tensor<T>, Tensor<T>> reapply,
        BackwardFunction<T> backward)
    {
        if (typeof(T) == typeof(float) == false && typeof(T) == typeof(double) == false)
        {
            return InverseTrigUnary(tensor, opName, scalar, reapply, backward);
        }

        if (tensor is null) throw new ArgumentNullException(nameof(tensor));

        if (GraphMode.IsActive)
        {
            var ac = AutoTracer.TryGetCompiledPlan<T>(opName, tensor._shape);
            if (ac is not null) return ac.Execute();
        }

        {
            var scope = GraphMode.Current; scope?.BindEngineIfUnset(this);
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
        if (tensor.IsContiguous == false) tensor = tensor.Contiguous();

        var result = AutoTensorCache.RentOrAllocate<T>(tensor._shape);
        int length = tensor.Length;

        if (typeof(T) == typeof(float))
        {
            using var srcLease = tensor.LeaseReadMemory();
            var src = (float[])(object)ReadOnlyKernelArray.Of(srcLease.Memory);
            using var dstLease = result.LeaseArray();
            var dst = (float[])(object)dstLease.Array;
            DispatchRange(length, (start, count) => floatKernel(src, dst, start, count));
        }
        else
        {
            using var srcLease = tensor.LeaseReadMemory();
            var src = (double[])(object)ReadOnlyKernelArray.Of(srcLease.Memory);
            using var dstLease = result.LeaseArray();
            var dst = (double[])(object)dstLease.Array;
            DispatchRange(length, (start, count) => doubleKernel(src, dst, start, count));
        }

        DifferentiableOps.RecordUnary(opName, result, tensorOrig, backward);
        { var c = tensor; var a = reapply; AutoTracer.RecordOp(opName, result, eng => a(eng, c)); }

        return result;
    }

    private static void DispatchRange(int length, Action<int, int> rangeKernel)
    {
        if (length == 0) return;

        int chunks = length >= ElementwiseExtraParallelThreshold
            ? Math.Min(CpuParallelSettings.MaxDegreeOfParallelism, Math.Max(1, length / ElementwiseExtraChunkSize))
            : 1;

        if (chunks <= 1)
        {
            rangeKernel(0, length);
            return;
        }

        CpuParallelSettings.ParallelForOrSerial(0, chunks, length, chunk =>
        {
            int start = (int)((long)length * chunk / chunks);
            int end = (int)((long)length * (chunk + 1) / chunks);
            rangeKernel(start, end - start);
        });
    }

    private static unsafe void Exp2RangeFloat([ReadOnlyOperand] float[] src, float[] dst, int start, int count)
    {
        int end = start + count;
        int i = start;
#if NET5_0_OR_GREATER
        fixed (float* pSrc = src)
        fixed (float* pDst = dst)
        {
            if (Avx2.IsSupported && Fma.IsSupported)
            {
                var absMask = Vector256.Create(0x7FFFFFFF).AsSingle();
                var maxRange = Vector256.Create(126.0f);
                var vOne = Vector256.Create(1.0f);
                var c1 = Vector256.Create(0.6931471805599453f);
                var c2 = Vector256.Create(0.2402265069591007f);
                var c3 = Vector256.Create(0.05550410866482158f);
                var c4 = Vector256.Create(0.009618129107628477f);
                var c5 = Vector256.Create(0.0013333558146428443f);
                var c6 = Vector256.Create(0.00015403530393381608f);
                var bias = Vector256.Create(127);

                int vecEnd = end - 7;
                for (; i < vecEnd; i += 8)
                {
                    var x = Avx.LoadVector256(pSrc + i);
                    var inRange = Avx.Compare(Avx.And(x, absMask), maxRange, FloatComparisonMode.OrderedLessThanOrEqualNonSignaling);
                    if (Avx.MoveMask(inRange) == 0xFF)
                    {
                        var k = Avx.RoundToNearestInteger(x);
                        var r = Avx.Subtract(x, k);
                        var p = Fma.MultiplyAdd(c6, r, c5);
                        p = Fma.MultiplyAdd(p, r, c4);
                        p = Fma.MultiplyAdd(p, r, c3);
                        p = Fma.MultiplyAdd(p, r, c2);
                        p = Fma.MultiplyAdd(p, r, c1);
                        p = Fma.MultiplyAdd(p, r, vOne);
                        var ki = Avx.ConvertToVector256Int32(k);
                        var scale = Avx2.ShiftLeftLogical(Avx2.Add(ki, bias), 23).AsSingle();
                        Avx.Store(pDst + i, Avx.Multiply(p, scale));
                    }
                    else
                    {
                        for (int j = 0; j < 8; j++) pDst[i + j] = (float)Math.Pow(2.0, pSrc[i + j]);
                    }
                }
            }

            if (Sse41.IsSupported)
            {
                var absMask = Vector128.Create(0x7FFFFFFF).AsSingle();
                var maxRange = Vector128.Create(126.0f);
                var vOne = Vector128.Create(1.0f);
                var c1 = Vector128.Create(0.6931471805599453f);
                var c2 = Vector128.Create(0.2402265069591007f);
                var c3 = Vector128.Create(0.05550410866482158f);
                var c4 = Vector128.Create(0.009618129107628477f);
                var c5 = Vector128.Create(0.0013333558146428443f);
                var c6 = Vector128.Create(0.00015403530393381608f);
                var bias = Vector128.Create(127);

                int vecEnd = end - 3;
                for (; i < vecEnd; i += 4)
                {
                    var x = Sse.LoadVector128(pSrc + i);
                    var inRange = Sse.CompareLessThanOrEqual(Sse.And(x, absMask), maxRange);
                    if (Sse.MoveMask(inRange) == 0xF)
                    {
                        var k = Sse41.RoundToNearestInteger(x);
                        var r = Sse.Subtract(x, k);
                        var p = Sse.Add(Sse.Multiply(c6, r), c5);
                        p = Sse.Add(Sse.Multiply(p, r), c4);
                        p = Sse.Add(Sse.Multiply(p, r), c3);
                        p = Sse.Add(Sse.Multiply(p, r), c2);
                        p = Sse.Add(Sse.Multiply(p, r), c1);
                        p = Sse.Add(Sse.Multiply(p, r), vOne);
                        var ki = Sse2.ConvertToVector128Int32(k);
                        var scale = Sse2.ShiftLeftLogical(Sse2.Add(ki, bias), 23).AsSingle();
                        Sse.Store(pDst + i, Sse.Multiply(p, scale));
                    }
                    else
                    {
                        for (int j = 0; j < 4; j++) pDst[i + j] = (float)Math.Pow(2.0, pSrc[i + j]);
                    }
                }
            }

            for (; i < end; i++)
            {
                pDst[i] = (float)Math.Pow(2.0, pSrc[i]);
            }
        }
#else
        for (; i < end; i++)
        {
            dst[i] = (float)Math.Pow(2.0, src[i]);
        }
#endif
    }

    private static unsafe void Exp2RangeDouble([ReadOnlyOperand] double[] src, double[] dst, int start, int count)
    {
        int end = start + count;
        int i = start;
#if NET5_0_OR_GREATER
        fixed (double* pSrc = src)
        fixed (double* pDst = dst)
        {
            if (Avx2.IsSupported && Fma.IsSupported)
            {
                var absMask = Vector256.Create(0x7FFFFFFFFFFFFFFFL).AsDouble();
                var maxRange = Vector256.Create(1022.0);
                var vOne = Vector256.Create(1.0);
                var c1 = Vector256.Create(0.69314718055994530941723212145818);
                var c2 = Vector256.Create(0.24022650695910071233355126316333);
                var c3 = Vector256.Create(0.05550410866482157995314226376862);
                var c4 = Vector256.Create(0.00961812910762847716197907157366);
                var c5 = Vector256.Create(0.00133335581464284434234122219879);
                var c6 = Vector256.Create(0.00015403530393381608370545658584);
                var c7 = Vector256.Create(0.00001525273380405984028002543901);
                var c8 = Vector256.Create(0.00000132154867901443094884037582);
                var c9 = Vector256.Create(0.00000010178086009239699235001610);
                var c10 = Vector256.Create(0.00000000705491162080112202190696);
                var c11 = Vector256.Create(0.00000000044455382718708111576309);
                var bias = Vector256.Create(1023L);

                int vecEnd = end - 3;
                for (; i < vecEnd; i += 4)
                {
                    var x = Avx.LoadVector256(pSrc + i);
                    var inRange = Avx.Compare(Avx.And(x, absMask), maxRange, FloatComparisonMode.OrderedLessThanOrEqualNonSignaling);
                    if (Avx.MoveMask(inRange) == 0xF)
                    {
                        var k = Avx.RoundToNearestInteger(x);
                        var r = Avx.Subtract(x, k);
                        var p = Fma.MultiplyAdd(c11, r, c10);
                        p = Fma.MultiplyAdd(p, r, c9);
                        p = Fma.MultiplyAdd(p, r, c8);
                        p = Fma.MultiplyAdd(p, r, c7);
                        p = Fma.MultiplyAdd(p, r, c6);
                        p = Fma.MultiplyAdd(p, r, c5);
                        p = Fma.MultiplyAdd(p, r, c4);
                        p = Fma.MultiplyAdd(p, r, c3);
                        p = Fma.MultiplyAdd(p, r, c2);
                        p = Fma.MultiplyAdd(p, r, c1);
                        p = Fma.MultiplyAdd(p, r, vOne);
                        var k32 = Avx.ConvertToVector128Int32(k);
                        var k64 = Avx2.ConvertToVector256Int64(k32);
                        var scale = Avx2.ShiftLeftLogical(Avx2.Add(k64, bias), 52).AsDouble();
                        Avx.Store(pDst + i, Avx.Multiply(p, scale));
                    }
                    else
                    {
                        for (int j = 0; j < 4; j++) pDst[i + j] = Math.Pow(2.0, pSrc[i + j]);
                    }
                }
            }

            if (Sse41.IsSupported)
            {
                var absMask = Vector128.Create(0x7FFFFFFFFFFFFFFFL).AsDouble();
                var maxRange = Vector128.Create(1022.0);
                var vOne = Vector128.Create(1.0);
                var c1 = Vector128.Create(0.69314718055994530941723212145818);
                var c2 = Vector128.Create(0.24022650695910071233355126316333);
                var c3 = Vector128.Create(0.05550410866482157995314226376862);
                var c4 = Vector128.Create(0.00961812910762847716197907157366);
                var c5 = Vector128.Create(0.00133335581464284434234122219879);
                var c6 = Vector128.Create(0.00015403530393381608370545658584);
                var c7 = Vector128.Create(0.00001525273380405984028002543901);
                var c8 = Vector128.Create(0.00000132154867901443094884037582);
                var c9 = Vector128.Create(0.00000010178086009239699235001610);
                var c10 = Vector128.Create(0.00000000705491162080112202190696);
                var c11 = Vector128.Create(0.00000000044455382718708111576309);
                var bias = Vector128.Create(1023L);

                int vecEnd = end - 1;
                for (; i < vecEnd; i += 2)
                {
                    var x = Sse2.LoadVector128(pSrc + i);
                    var inRange = Sse2.CompareLessThanOrEqual(Sse2.And(x, absMask), maxRange);
                    if (Sse2.MoveMask(inRange) == 0x3)
                    {
                        var k = Sse41.RoundToNearestInteger(x);
                        var r = Sse2.Subtract(x, k);
                        var p = Sse2.Add(Sse2.Multiply(c11, r), c10);
                        p = Sse2.Add(Sse2.Multiply(p, r), c9);
                        p = Sse2.Add(Sse2.Multiply(p, r), c8);
                        p = Sse2.Add(Sse2.Multiply(p, r), c7);
                        p = Sse2.Add(Sse2.Multiply(p, r), c6);
                        p = Sse2.Add(Sse2.Multiply(p, r), c5);
                        p = Sse2.Add(Sse2.Multiply(p, r), c4);
                        p = Sse2.Add(Sse2.Multiply(p, r), c3);
                        p = Sse2.Add(Sse2.Multiply(p, r), c2);
                        p = Sse2.Add(Sse2.Multiply(p, r), c1);
                        p = Sse2.Add(Sse2.Multiply(p, r), vOne);
                        var k32 = Sse2.ConvertToVector128Int32(k);
                        var k64 = Sse41.ConvertToVector128Int64(k32);
                        var scale = Sse2.ShiftLeftLogical(Sse2.Add(k64, bias), 52).AsDouble();
                        Sse2.Store(pDst + i, Sse2.Multiply(p, scale));
                    }
                    else
                    {
                        for (int j = 0; j < 2; j++) pDst[i + j] = Math.Pow(2.0, pSrc[i + j]);
                    }
                }
            }

            for (; i < end; i++)
            {
                pDst[i] = Math.Pow(2.0, pSrc[i]);
            }
        }
#else
        for (; i < end; i++)
        {
            dst[i] = Math.Pow(2.0, src[i]);
        }
#endif
    }

    private static void Log2RangeFloat([ReadOnlyOperand] float[] src, float[] dst, int start, int count) =>
        LogBaseRangeFloat(src, dst, start, count, expScale: 1.0f, polyScale: 2.8853900817779268f, isBase10: false);

    private static void Log10RangeFloat([ReadOnlyOperand] float[] src, float[] dst, int start, int count) =>
        LogBaseRangeFloat(src, dst, start, count, expScale: 0.3010299956639812f, polyScale: 0.8685889638065037f, isBase10: true);

    private static unsafe void LogBaseRangeFloat([ReadOnlyOperand] float[] src, float[] dst, int start, int count, float expScale, float polyScale, bool isBase10)
    {
        int end = start + count;
        int i = start;
#if NET5_0_OR_GREATER
        fixed (float* pSrc = src)
        fixed (float* pDst = dst)
        {
            if (Avx2.IsSupported && Fma.IsSupported)
            {
                var minNormal = Vector256.Create(1.1754944e-38f);
                var maxFinite = Vector256.Create(float.MaxValue);
                var vOne = Vector256.Create(1.0f);
                var vAdj = Vector256.Create(0x004AFB0D);
                var vBias = Vector256.Create(127);
                var vExpScale = Vector256.Create(expScale);
                var c1 = Vector256.Create(polyScale);
                var c3 = Vector256.Create(polyScale / 3.0f);
                var c5 = Vector256.Create(polyScale / 5.0f);
                var c7 = Vector256.Create(polyScale / 7.0f);

                int vecEnd = end - 7;
                for (; i < vecEnd; i += 8)
                {
                    var x = Avx.LoadVector256(pSrc + i);
                    var geMin = Avx.Compare(x, minNormal, FloatComparisonMode.OrderedGreaterThanOrEqualNonSignaling);
                    var leMax = Avx.Compare(x, maxFinite, FloatComparisonMode.OrderedLessThanOrEqualNonSignaling);
                    if (Avx.MoveMask(Avx.And(geMin, leMax)) == 0xFF)
                    {
                        var bits = x.AsInt32();
                        var adj = Avx2.Add(bits, vAdj);
                        var expI = Avx2.Subtract(Avx2.ShiftRightArithmetic(adj, 23), vBias);
                        var m = Avx2.Subtract(bits, Avx2.ShiftLeftLogical(expI, 23)).AsSingle();
                        var f = Avx.Divide(Avx.Subtract(m, vOne), Avx.Add(m, vOne));
                        var f2 = Avx.Multiply(f, f);
                        var p = Fma.MultiplyAdd(c7, f2, c5);
                        p = Fma.MultiplyAdd(p, f2, c3);
                        p = Fma.MultiplyAdd(p, f2, c1);
                        var expF = Avx.ConvertToVector256Single(expI);
                        var res = isBase10
                            ? Fma.MultiplyAdd(expF, vExpScale, Avx.Multiply(f, p))
                            : Fma.MultiplyAdd(f, p, expF);
                        Avx.Store(pDst + i, res);
                    }
                    else
                    {
                        for (int j = 0; j < 8; j++)
                        {
                            pDst[i + j] = isBase10 ? (float)Math.Log10(pSrc[i + j]) : (float)Log2Scalar(pSrc[i + j]);
                        }
                    }
                }
            }

            if (Sse2.IsSupported)
            {
                var minNormal = Vector128.Create(1.1754944e-38f);
                var maxFinite = Vector128.Create(float.MaxValue);
                var vOne = Vector128.Create(1.0f);
                var vAdj = Vector128.Create(0x004AFB0D);
                var vBias = Vector128.Create(127);
                var vExpScale = Vector128.Create(expScale);
                var c1 = Vector128.Create(polyScale);
                var c3 = Vector128.Create(polyScale / 3.0f);
                var c5 = Vector128.Create(polyScale / 5.0f);
                var c7 = Vector128.Create(polyScale / 7.0f);

                int vecEnd = end - 3;
                for (; i < vecEnd; i += 4)
                {
                    var x = Sse.LoadVector128(pSrc + i);
                    var geMin = Sse.CompareGreaterThanOrEqual(x, minNormal);
                    var leMax = Sse.CompareLessThanOrEqual(x, maxFinite);
                    if (Sse.MoveMask(Sse.And(geMin, leMax)) == 0xF)
                    {
                        var bits = x.AsInt32();
                        var adj = Sse2.Add(bits, vAdj);
                        var expI = Sse2.Subtract(Sse2.ShiftRightArithmetic(adj, 23), vBias);
                        var m = Sse2.Subtract(bits, Sse2.ShiftLeftLogical(expI, 23)).AsSingle();
                        var f = Sse.Divide(Sse.Subtract(m, vOne), Sse.Add(m, vOne));
                        var f2 = Sse.Multiply(f, f);
                        var p = Sse.Add(Sse.Multiply(c7, f2), c5);
                        p = Sse.Add(Sse.Multiply(p, f2), c3);
                        p = Sse.Add(Sse.Multiply(p, f2), c1);
                        var expF = Sse2.ConvertToVector128Single(expI);
                        var res = isBase10
                            ? Sse.Add(Sse.Multiply(expF, vExpScale), Sse.Multiply(f, p))
                            : Sse.Add(Sse.Multiply(f, p), expF);
                        Sse.Store(pDst + i, res);
                    }
                    else
                    {
                        for (int j = 0; j < 4; j++)
                        {
                            pDst[i + j] = isBase10 ? (float)Math.Log10(pSrc[i + j]) : (float)Log2Scalar(pSrc[i + j]);
                        }
                    }
                }
            }

            for (; i < end; i++)
            {
                pDst[i] = isBase10 ? (float)Math.Log10(pSrc[i]) : (float)Log2Scalar(pSrc[i]);
            }
        }
#else
        for (; i < end; i++)
        {
            dst[i] = isBase10 ? (float)Math.Log10(src[i]) : (float)Log2Scalar(src[i]);
        }
#endif
    }

    private static void Log2RangeDouble([ReadOnlyOperand] double[] src, double[] dst, int start, int count) =>
        LogBaseRangeDouble(src, dst, start, count, expScale: 1.0, polyScale: 2.0 / Ln2, isBase10: false);

    private static void Log10RangeDouble([ReadOnlyOperand] double[] src, double[] dst, int start, int count) =>
        LogBaseRangeDouble(src, dst, start, count, expScale: Ln2 / Ln10, polyScale: 2.0 / Ln10, isBase10: true);

    private static unsafe void LogBaseRangeDouble([ReadOnlyOperand] double[] src, double[] dst, int start, int count, double expScale, double polyScale, bool isBase10)
    {
        int end = start + count;
        int i = start;
#if NET5_0_OR_GREATER
        fixed (double* pSrc = src)
        fixed (double* pDst = dst)
        {
            if (Avx2.IsSupported && Fma.IsSupported)
            {
                var minNormal = Vector256.Create(2.2250738585072014e-308);
                var maxFinite = Vector256.Create(double.MaxValue);
                var vOne = Vector256.Create(1.0);
                var vAdj = Vector256.Create(0x00095F619980C433L);
                var vBias = Vector256.Create(1023L);
                var vMagicBits = Vector256.Create(0x4330000000000000L);
                var vMagicSub = Vector256.Create(4503599627370496.0 + 1023.0);
                var vExpScale = Vector256.Create(expScale);
                var c1 = Vector256.Create(polyScale);
                var c3 = Vector256.Create(polyScale / 3.0);
                var c5 = Vector256.Create(polyScale / 5.0);
                var c7 = Vector256.Create(polyScale / 7.0);
                var c9 = Vector256.Create(polyScale / 9.0);
                var c11 = Vector256.Create(polyScale / 11.0);
                var c13 = Vector256.Create(polyScale / 13.0);
                var c15 = Vector256.Create(polyScale / 15.0);
                var c17 = Vector256.Create(polyScale / 17.0);

                int vecEnd = end - 3;
                for (; i < vecEnd; i += 4)
                {
                    var x = Avx.LoadVector256(pSrc + i);
                    var geMin = Avx.Compare(x, minNormal, FloatComparisonMode.OrderedGreaterThanOrEqualNonSignaling);
                    var leMax = Avx.Compare(x, maxFinite, FloatComparisonMode.OrderedLessThanOrEqualNonSignaling);
                    if (Avx.MoveMask(Avx.And(geMin, leMax)) == 0xF)
                    {
                        var bits = x.AsInt64();
                        var adj = Avx2.Add(bits, vAdj);
                        var expBiased = Avx2.ShiftRightLogical(adj, 52);
                        var expI = Avx2.Subtract(expBiased, vBias);
                        var m = Avx2.Subtract(bits, Avx2.ShiftLeftLogical(expI, 52)).AsDouble();
                        var expD = Avx.Subtract(Avx2.Or(expBiased, vMagicBits).AsDouble(), vMagicSub);
                        var f = Avx.Divide(Avx.Subtract(m, vOne), Avx.Add(m, vOne));
                        var f2 = Avx.Multiply(f, f);
                        var p = Fma.MultiplyAdd(c17, f2, c15);
                        p = Fma.MultiplyAdd(p, f2, c13);
                        p = Fma.MultiplyAdd(p, f2, c11);
                        p = Fma.MultiplyAdd(p, f2, c9);
                        p = Fma.MultiplyAdd(p, f2, c7);
                        p = Fma.MultiplyAdd(p, f2, c5);
                        p = Fma.MultiplyAdd(p, f2, c3);
                        p = Fma.MultiplyAdd(p, f2, c1);
                        var res = isBase10
                            ? Fma.MultiplyAdd(expD, vExpScale, Avx.Multiply(f, p))
                            : Fma.MultiplyAdd(f, p, expD);
                        Avx.Store(pDst + i, res);
                    }
                    else
                    {
                        for (int j = 0; j < 4; j++)
                        {
                            pDst[i + j] = isBase10 ? Math.Log10(pSrc[i + j]) : Log2Scalar(pSrc[i + j]);
                        }
                    }
                }
            }

            if (Sse2.IsSupported)
            {
                var minNormal = Vector128.Create(2.2250738585072014e-308);
                var maxFinite = Vector128.Create(double.MaxValue);
                var vOne = Vector128.Create(1.0);
                var vAdj = Vector128.Create(0x00095F619980C433L);
                var vBias = Vector128.Create(1023L);
                var vMagicBits = Vector128.Create(0x4330000000000000L);
                var vMagicSub = Vector128.Create(4503599627370496.0 + 1023.0);
                var vExpScale = Vector128.Create(expScale);
                var c1 = Vector128.Create(polyScale);
                var c3 = Vector128.Create(polyScale / 3.0);
                var c5 = Vector128.Create(polyScale / 5.0);
                var c7 = Vector128.Create(polyScale / 7.0);
                var c9 = Vector128.Create(polyScale / 9.0);
                var c11 = Vector128.Create(polyScale / 11.0);
                var c13 = Vector128.Create(polyScale / 13.0);
                var c15 = Vector128.Create(polyScale / 15.0);
                var c17 = Vector128.Create(polyScale / 17.0);

                int vecEnd = end - 1;
                for (; i < vecEnd; i += 2)
                {
                    var x = Sse2.LoadVector128(pSrc + i);
                    var geMin = Sse2.CompareGreaterThanOrEqual(x, minNormal);
                    var leMax = Sse2.CompareLessThanOrEqual(x, maxFinite);
                    if (Sse2.MoveMask(Sse2.And(geMin, leMax)) == 0x3)
                    {
                        var bits = x.AsInt64();
                        var adj = Sse2.Add(bits, vAdj);
                        var expBiased = Sse2.ShiftRightLogical(adj, 52);
                        var expI = Sse2.Subtract(expBiased, vBias);
                        var m = Sse2.Subtract(bits, Sse2.ShiftLeftLogical(expI, 52)).AsDouble();
                        var expD = Sse2.Subtract(Sse2.Or(expBiased, vMagicBits).AsDouble(), vMagicSub);
                        var f = Sse2.Divide(Sse2.Subtract(m, vOne), Sse2.Add(m, vOne));
                        var f2 = Sse2.Multiply(f, f);
                        var p = Sse2.Add(Sse2.Multiply(c17, f2), c15);
                        p = Sse2.Add(Sse2.Multiply(p, f2), c13);
                        p = Sse2.Add(Sse2.Multiply(p, f2), c11);
                        p = Sse2.Add(Sse2.Multiply(p, f2), c9);
                        p = Sse2.Add(Sse2.Multiply(p, f2), c7);
                        p = Sse2.Add(Sse2.Multiply(p, f2), c5);
                        p = Sse2.Add(Sse2.Multiply(p, f2), c3);
                        p = Sse2.Add(Sse2.Multiply(p, f2), c1);
                        var res = isBase10
                            ? Sse2.Add(Sse2.Multiply(expD, vExpScale), Sse2.Multiply(f, p))
                            : Sse2.Add(Sse2.Multiply(f, p), expD);
                        Sse2.Store(pDst + i, res);
                    }
                    else
                    {
                        for (int j = 0; j < 2; j++)
                        {
                            pDst[i + j] = isBase10 ? Math.Log10(pSrc[i + j]) : Log2Scalar(pSrc[i + j]);
                        }
                    }
                }
            }

            for (; i < end; i++)
            {
                pDst[i] = isBase10 ? Math.Log10(pSrc[i]) : Log2Scalar(pSrc[i]);
            }
        }
#else
        for (; i < end; i++)
        {
            dst[i] = isBase10 ? Math.Log10(src[i]) : Log2Scalar(src[i]);
        }
#endif
    }
}
