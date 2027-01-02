using System;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Vectorized (AVX2/FMA) and parallel pooled activation-backward kernels for float and double.
/// Covers float paths for <c>SeluBackward</c>, <c>HardsigmoidBackward</c>, and <c>Relu6Backward</c>,
/// plus double paths for all nine activation-backward ops (<c>LeakyReluBackward</c>, <c>SwishBackward</c>,
/// <c>MishBackward</c>, <c>SoftplusBackward</c>, <c>HardswishBackward</c>, <c>SeluBackward</c>,
/// <c>HardsigmoidBackward</c>, <c>Relu6Backward</c>, and <c>EluBackward</c>).
/// </summary>
public partial class CpuEngine
{
    private const double SeluBackwardAlpha = 1.6732632423543772;
    private const double SeluBackwardScale = 1.0507009873554805;
    private const double SeluBackwardScaleAlpha = SeluBackwardScale * SeluBackwardAlpha;

    private unsafe delegate void DoubleBinaryKernel(
        [ReadOnlyOperand] double* a,
        [ReadOnlyOperand] double* b,
        double* result,
        int length);

    private static unsafe Tensor<double> RunPooledBinaryDouble(
        Tensor<double> a,
        Tensor<double> b,
        DoubleBinaryKernel kernel)
    {
        if (!a.IsContiguous) a = a.Contiguous();
        if (!b.IsContiguous) b = b.Contiguous();
        var result = AutoTensorCache.RentOrAllocate<double>(a._shape);
        using var aKeep = new KeepAliveScope(a);
        using var pinA = a.ReadOnlyDataUnmarked.Pin();
        using var bKeep = new KeepAliveScope(b);
        using var pinB = b.ReadOnlyDataUnmarked.Pin();
        using var rKeep = new KeepAliveScope(result);
        using var pinR = result.DataUnmarked.Pin();
        nint pa = (nint)pinA.Pointer, pb = (nint)pinB.Pointer, pr = (nint)pinR.Pointer;
        int length = result.Length;
        int chunks = CpuParallelSettings.ElementwiseChunkCount(length);
        if (chunks < 2)
        {
            kernel((double*)pa, (double*)pb, (double*)pr, length);
            return result;
        }

        int chunkSize = AlignDoubleChunk((length + chunks - 1) / chunks);
        Helpers.PersistentParallelExecutor.Instance.Execute(chunks, c =>
        {
            int start = c * chunkSize;
            int count = Math.Min(chunkSize, length - start);
            if (count > 0)
                kernel((double*)pa + start, (double*)pb + start, (double*)pr + start, count);
        });
        return result;
    }

    // ─── Float activation-backward kernels (previously unvectorized) ────────────────

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void SeluBackwardPtr(
        [ReadOnlyOperand] float* grad,
        [ReadOnlyOperand] float* input,
        float* result,
        int length)
    {
        const float scaleF = (float)SeluBackwardScale;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var vZero = Vector256<float>.Zero;
            var vScale = Vector256.Create(scaleF);
            var vScaleAlpha = Vector256.Create((float)SeluBackwardScaleAlpha);
            var vMinSafe = Vector256.Create(-80.0f);

            int simd8 = length & ~7;
            for (; i < simd8; i += 8)
            {
                var x = Avx.LoadVector256(input + i);
                var safe = Avx.CompareGreaterThanOrEqual(x, vMinSafe);
                if (Avx.MoveMask(safe) == 0xFF)
                {
                    var g = Avx.LoadVector256(grad + i);
                    var geZero = Avx.CompareGreaterThanOrEqual(x, vZero);
                    var negDeriv = Avx.Multiply(vScaleAlpha, SimdKernels.FastExp256(x));
                    var deriv = Avx.BlendVariable(negDeriv, vScale, geZero);
                    Avx.Store(result + i, Avx.Multiply(g, deriv));
                }
                else
                {
                    for (int k = 0; k < 8; k++)
                    {
                        float xk = input[i + k];
                        float deriv = xk >= 0f ? scaleF : (float)(SeluBackwardScaleAlpha * Math.Exp(xk));
                        result[i + k] = grad[i + k] * deriv;
                    }
                }
            }
        }
#endif
        for (; i < length; i++)
        {
            float x = input[i];
            float deriv = x >= 0f ? scaleF : (float)(SeluBackwardScaleAlpha * Math.Exp(x));
            result[i] = grad[i] * deriv;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void HardsigmoidBackwardPtr(
        [ReadOnlyOperand] float* grad,
        [ReadOnlyOperand] float* input,
        float* result,
        int length)
    {
        const float sixthF = 1.0f / 6.0f;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported)
        {
            var vNeg3 = Vector256.Create(-3.0f);
            var vPos3 = Vector256.Create(3.0f);
            var vSixth = Vector256.Create(sixthF);
            int simd32 = length & ~31;
            for (; i < simd32; i += 32)
            {
                var x0 = Avx.LoadVector256(input + i);
                var m0 = Avx.And(Avx.CompareGreaterThan(x0, vNeg3), Avx.CompareLessThan(x0, vPos3));
                Avx.Store(result + i, Avx.Multiply(Avx.LoadVector256(grad + i), Avx.And(m0, vSixth)));

                var x1 = Avx.LoadVector256(input + i + 8);
                var m1 = Avx.And(Avx.CompareGreaterThan(x1, vNeg3), Avx.CompareLessThan(x1, vPos3));
                Avx.Store(result + i + 8, Avx.Multiply(Avx.LoadVector256(grad + i + 8), Avx.And(m1, vSixth)));

                var x2 = Avx.LoadVector256(input + i + 16);
                var m2 = Avx.And(Avx.CompareGreaterThan(x2, vNeg3), Avx.CompareLessThan(x2, vPos3));
                Avx.Store(result + i + 16, Avx.Multiply(Avx.LoadVector256(grad + i + 16), Avx.And(m2, vSixth)));

                var x3 = Avx.LoadVector256(input + i + 24);
                var m3 = Avx.And(Avx.CompareGreaterThan(x3, vNeg3), Avx.CompareLessThan(x3, vPos3));
                Avx.Store(result + i + 24, Avx.Multiply(Avx.LoadVector256(grad + i + 24), Avx.And(m3, vSixth)));
            }
            for (; i + 8 <= length; i += 8)
            {
                var x = Avx.LoadVector256(input + i);
                var m = Avx.And(Avx.CompareGreaterThan(x, vNeg3), Avx.CompareLessThan(x, vPos3));
                Avx.Store(result + i, Avx.Multiply(Avx.LoadVector256(grad + i), Avx.And(m, vSixth)));
            }
        }
#endif
        for (; i < length; i++)
        {
            float x = input[i];
            float localDeriv = (x > -3.0f && x < 3.0f) ? sixthF : 0.0f;
            result[i] = grad[i] * localDeriv;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Relu6BackwardPtr(
        [ReadOnlyOperand] float* grad,
        [ReadOnlyOperand] float* input,
        float* result,
        int length)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported)
        {
            var vZero = Vector256<float>.Zero;
            var vSix = Vector256.Create(6.0f);
            int simd32 = length & ~31;
            for (; i < simd32; i += 32)
            {
                var x0 = Avx.LoadVector256(input + i);
                var m0 = Avx.And(Avx.CompareGreaterThan(x0, vZero), Avx.CompareLessThan(x0, vSix));
                Avx.Store(result + i, Avx.BlendVariable(vZero, Avx.LoadVector256(grad + i), m0));

                var x1 = Avx.LoadVector256(input + i + 8);
                var m1 = Avx.And(Avx.CompareGreaterThan(x1, vZero), Avx.CompareLessThan(x1, vSix));
                Avx.Store(result + i + 8, Avx.BlendVariable(vZero, Avx.LoadVector256(grad + i + 8), m1));

                var x2 = Avx.LoadVector256(input + i + 16);
                var m2 = Avx.And(Avx.CompareGreaterThan(x2, vZero), Avx.CompareLessThan(x2, vSix));
                Avx.Store(result + i + 16, Avx.BlendVariable(vZero, Avx.LoadVector256(grad + i + 16), m2));

                var x3 = Avx.LoadVector256(input + i + 24);
                var m3 = Avx.And(Avx.CompareGreaterThan(x3, vZero), Avx.CompareLessThan(x3, vSix));
                Avx.Store(result + i + 24, Avx.BlendVariable(vZero, Avx.LoadVector256(grad + i + 24), m3));
            }
            for (; i + 8 <= length; i += 8)
            {
                var x = Avx.LoadVector256(input + i);
                var m = Avx.And(Avx.CompareGreaterThan(x, vZero), Avx.CompareLessThan(x, vSix));
                Avx.Store(result + i, Avx.BlendVariable(vZero, Avx.LoadVector256(grad + i), m));
            }
        }
#endif
        for (; i < length; i++)
        {
            float x = input[i];
            result[i] = (x > 0.0f && x < 6.0f) ? grad[i] : 0.0f;
        }
    }

    // ─── Double activation-backward kernels ─────────────────────────────────────────

    private static unsafe Tensor<double> LeakyReluBackwardDoublePooled(
        Tensor<double> gradOutput,
        Tensor<double> input,
        double slope)
    {
        if (!gradOutput.IsContiguous) gradOutput = gradOutput.Contiguous();
        if (!input.IsContiguous) input = input.Contiguous();
        var result = AutoTensorCache.RentOrAllocate<double>(gradOutput._shape);
        using var gKeep = new KeepAliveScope(gradOutput);
        using var pinG = gradOutput.ReadOnlyDataUnmarked.Pin();
        using var iKeep = new KeepAliveScope(input);
        using var pinI = input.ReadOnlyDataUnmarked.Pin();
        using var rKeep = new KeepAliveScope(result);
        using var pinR = result.DataUnmarked.Pin();
        nint pg = (nint)pinG.Pointer, pi = (nint)pinI.Pointer, pr = (nint)pinR.Pointer;
        int length = result.Length;
        int chunks = CpuParallelSettings.ElementwiseChunkCount(length);
        if (chunks < 2)
        {
            LeakyReluBackwardDoublePtr((double*)pg, (double*)pi, (double*)pr, length, slope);
            return result;
        }

        int chunkSize = AlignDoubleChunk((length + chunks - 1) / chunks);
        Helpers.PersistentParallelExecutor.Instance.Execute(chunks, c =>
        {
            int start = c * chunkSize;
            int count = Math.Min(chunkSize, length - start);
            if (count > 0)
                LeakyReluBackwardDoublePtr((double*)pg + start, (double*)pi + start, (double*)pr + start, count, slope);
        });
        return result;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void LeakyReluBackwardDoublePtr(
        [ReadOnlyOperand] double* grad,
        [ReadOnlyOperand] double* input,
        double* result,
        int length,
        double slope)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported)
        {
            var vZero = Vector256<double>.Zero;
            var vSlope = Vector256.Create(slope);
            int simd16 = length & ~15;
            for (; i < simd16; i += 16)
            {
                var g0 = Avx.LoadVector256(grad + i);
                var m0 = Avx.CompareGreaterThan(Avx.LoadVector256(input + i), vZero);
                Avx.Store(result + i, Avx.BlendVariable(Avx.Multiply(g0, vSlope), g0, m0));

                var g1 = Avx.LoadVector256(grad + i + 4);
                var m1 = Avx.CompareGreaterThan(Avx.LoadVector256(input + i + 4), vZero);
                Avx.Store(result + i + 4, Avx.BlendVariable(Avx.Multiply(g1, vSlope), g1, m1));

                var g2 = Avx.LoadVector256(grad + i + 8);
                var m2 = Avx.CompareGreaterThan(Avx.LoadVector256(input + i + 8), vZero);
                Avx.Store(result + i + 8, Avx.BlendVariable(Avx.Multiply(g2, vSlope), g2, m2));

                var g3 = Avx.LoadVector256(grad + i + 12);
                var m3 = Avx.CompareGreaterThan(Avx.LoadVector256(input + i + 12), vZero);
                Avx.Store(result + i + 12, Avx.BlendVariable(Avx.Multiply(g3, vSlope), g3, m3));
            }
            for (; i + 4 <= length; i += 4)
            {
                var g = Avx.LoadVector256(grad + i);
                var m = Avx.CompareGreaterThan(Avx.LoadVector256(input + i), vZero);
                Avx.Store(result + i, Avx.BlendVariable(Avx.Multiply(g, vSlope), g, m));
            }
        }
#endif
        for (; i < length; i++)
            result[i] = input[i] > 0.0 ? grad[i] : grad[i] * slope;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void SwishBackwardDoublePtr(
        [ReadOnlyOperand] double* grad,
        [ReadOnlyOperand] double* input,
        double* result,
        int length)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var vOne = Vector256.Create(1.0);
            var vNegZero = Vector256.Create(-0.0);
            var vAbsMask = Vector256.Create(long.MaxValue).AsDouble();
            var vLimit = Vector256.Create(700.0);
            int simd4 = length & ~3;
            for (; i < simd4; i += 4)
            {
                var x = Avx.LoadVector256(input + i);
                var inRange = Avx.CompareLessThanOrEqual(Avx.And(x, vAbsMask), vLimit);
                if (Avx.MoveMask(inRange) == 0x0F)
                {
                    var negX = Avx.Xor(x, vNegZero);
                    var sig = Avx.Divide(vOne, Avx.Add(vOne, SimdKernels.FastExpDouble256(negX)));
                    var deriv = Fma.MultiplyAdd(x, Fma.MultiplyAddNegated(sig, sig, sig), sig);
                    Avx.Store(result + i, Avx.Multiply(Avx.LoadVector256(grad + i), deriv));
                }
                else
                {
                    for (int k = 0; k < 4; k++)
                    {
                        double xk = input[i + k];
                        double sig = 1.0 / (1.0 + Math.Exp(-xk));
                        double deriv = sig + xk * sig * (1.0 - sig);
                        result[i + k] = grad[i + k] * deriv;
                    }
                }
            }
        }
#endif
        for (; i < length; i++)
        {
            double x = input[i];
            double sig = 1.0 / (1.0 + Math.Exp(-x));
            double deriv = sig + x * sig * (1.0 - sig);
            result[i] = grad[i] * deriv;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void MishBackwardDoublePtr(
        [ReadOnlyOperand] double* grad,
        [ReadOnlyOperand] double* input,
        double* result,
        int length)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var vOne = Vector256.Create(1.0);
            var vTwo = Vector256.Create(2.0);
            var vFour = Vector256.Create(4.0);
            var vAbsMask = Vector256.Create(long.MaxValue).AsDouble();
            // For |x| <= 140, d = e^2 + 2e + 2 <= ~1.3e122 so d^2 <= ~1.7e244 < double.MaxValue (~1.8e308).
            var vLimit = Vector256.Create(140.0);
            int simd4 = length & ~3;
            for (; i < simd4; i += 4)
            {
                var x = Avx.LoadVector256(input + i);
                var inRange = Avx.CompareLessThanOrEqual(Avx.And(x, vAbsMask), vLimit);
                if (Avx.MoveMask(inRange) == 0x0F)
                {
                    var g = Avx.LoadVector256(grad + i);
                    var e = SimdKernels.FastExpDouble256(x);
                    // Exact identity: n = e*(e+2), d = n+2 => mish'(x) = (n*d + 4*x*e*(e+1)) / (d*d)
                    var n = Fma.MultiplyAdd(e, e, Avx.Add(e, e));
                    var d = Avx.Add(n, vTwo);
                    var ePlus1 = Avx.Add(e, vOne);
                    var num = Fma.MultiplyAdd(
                        Avx.Multiply(vFour, x),
                        Avx.Multiply(e, ePlus1),
                        Avx.Multiply(n, d));
                    var deriv = Avx.Divide(num, Avx.Multiply(d, d));
                    Avx.Store(result + i, Avx.Multiply(g, deriv));
                }
                else
                {
                    for (int k = 0; k < 4; k++)
                    {
                        double xk = input[i + k];
                        double sp = Math.Log(1.0 + Math.Exp(xk));
                        double tsp = Math.Tanh(sp);
                        double sig = 1.0 / (1.0 + Math.Exp(-xk));
                        double deriv = tsp + xk * sig * (1.0 - tsp * tsp);
                        result[i + k] = grad[i + k] * deriv;
                    }
                }
            }
        }
#endif
        for (; i < length; i++)
        {
            double x = input[i];
            double sp = Math.Log(1.0 + Math.Exp(x));
            double tsp = Math.Tanh(sp);
            double sig = 1.0 / (1.0 + Math.Exp(-x));
            double deriv = tsp + x * sig * (1.0 - tsp * tsp);
            result[i] = grad[i] * deriv;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void SoftplusBackwardDoublePtr(
        [ReadOnlyOperand] double* grad,
        [ReadOnlyOperand] double* input,
        double* result,
        int length)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var vOne = Vector256.Create(1.0);
            var vNegZero = Vector256.Create(-0.0);
            var vAbsMask = Vector256.Create(long.MaxValue).AsDouble();
            var vLimit = Vector256.Create(700.0);
            int simd4 = length & ~3;
            for (; i < simd4; i += 4)
            {
                var x = Avx.LoadVector256(input + i);
                var inRange = Avx.CompareLessThanOrEqual(Avx.And(x, vAbsMask), vLimit);
                if (Avx.MoveMask(inRange) == 0x0F)
                {
                    var negX = Avx.Xor(x, vNegZero);
                    var g = Avx.LoadVector256(grad + i);
                    Avx.Store(result + i, Avx.Divide(g, Avx.Add(vOne, SimdKernels.FastExpDouble256(negX))));
                }
                else
                {
                    for (int k = 0; k < 4; k++)
                    {
                        double xk = input[i + k];
                        result[i + k] = grad[i + k] * (1.0 / (1.0 + Math.Exp(-xk)));
                    }
                }
            }
        }
#endif
        for (; i < length; i++)
        {
            double x = input[i];
            result[i] = grad[i] * (1.0 / (1.0 + Math.Exp(-x)));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void HardswishBackwardDoublePtr(
        [ReadOnlyOperand] double* grad,
        [ReadOnlyOperand] double* input,
        double* result,
        int length)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && Fma.IsSupported)
        {
            var vZero = Vector256<double>.Zero;
            var vOne = Vector256.Create(1.0);
            var vTwo = Vector256.Create(2.0);
            var vNeg3 = Vector256.Create(-3.0);
            var vPos3 = Vector256.Create(3.0);
            var vInvSix = Vector256.Create(1.0 / 6.0);
            int simd16 = length & ~15;
            for (; i < simd16; i += 16)
            {
                for (int k = 0; k < 16; k += 4)
                {
                    var x = Avx.LoadVector256(input + i + k);
                    var g = Avx.LoadVector256(grad + i + k);
                    var ramp = Avx.Multiply(Fma.MultiplyAdd(vTwo, x, vPos3), vInvSix);
                    var ltNeg3 = Avx.CompareLessThan(x, vNeg3);
                    var gtPos3 = Avx.CompareGreaterThan(x, vPos3);
                    var deriv = Avx.BlendVariable(Avx.BlendVariable(ramp, vZero, ltNeg3), vOne, gtPos3);
                    Avx.Store(result + i + k, Avx.Multiply(g, deriv));
                }
            }
            for (; i + 4 <= length; i += 4)
            {
                var x = Avx.LoadVector256(input + i);
                var g = Avx.LoadVector256(grad + i);
                var ramp = Avx.Multiply(Fma.MultiplyAdd(vTwo, x, vPos3), vInvSix);
                var ltNeg3 = Avx.CompareLessThan(x, vNeg3);
                var gtPos3 = Avx.CompareGreaterThan(x, vPos3);
                var deriv = Avx.BlendVariable(Avx.BlendVariable(ramp, vZero, ltNeg3), vOne, gtPos3);
                Avx.Store(result + i, Avx.Multiply(g, deriv));
            }
        }
#endif
        for (; i < length; i++)
        {
            double x = input[i];
            double deriv = x < -3.0 ? 0.0 : x > 3.0 ? 1.0 : (2.0 * x + 3.0) / 6.0;
            result[i] = grad[i] * deriv;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void SeluBackwardDoublePtr(
        [ReadOnlyOperand] double* grad,
        [ReadOnlyOperand] double* input,
        double* result,
        int length)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var vZero = Vector256<double>.Zero;
            var vScale = Vector256.Create(SeluBackwardScale);
            var vScaleAlpha = Vector256.Create(SeluBackwardScaleAlpha);
            var vMinSafe = Vector256.Create(-700.0);
            int simd4 = length & ~3;
            for (; i < simd4; i += 4)
            {
                var x = Avx.LoadVector256(input + i);
                var safe = Avx.CompareGreaterThanOrEqual(x, vMinSafe);
                if (Avx.MoveMask(safe) == 0x0F)
                {
                    var g = Avx.LoadVector256(grad + i);
                    var geZero = Avx.CompareGreaterThanOrEqual(x, vZero);
                    var negDeriv = Avx.Multiply(vScaleAlpha, SimdKernels.FastExpDouble256(x));
                    var deriv = Avx.BlendVariable(negDeriv, vScale, geZero);
                    Avx.Store(result + i, Avx.Multiply(g, deriv));
                }
                else
                {
                    for (int k = 0; k < 4; k++)
                    {
                        double xk = input[i + k];
                        double deriv = xk >= 0.0 ? SeluBackwardScale : SeluBackwardScaleAlpha * Math.Exp(xk);
                        result[i + k] = grad[i + k] * deriv;
                    }
                }
            }
        }
#endif
        for (; i < length; i++)
        {
            double x = input[i];
            double deriv = x >= 0.0 ? SeluBackwardScale : SeluBackwardScaleAlpha * Math.Exp(x);
            result[i] = grad[i] * deriv;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void HardsigmoidBackwardDoublePtr(
        [ReadOnlyOperand] double* grad,
        [ReadOnlyOperand] double* input,
        double* result,
        int length)
    {
        const double sixthD = 1.0 / 6.0;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported)
        {
            var vNeg3 = Vector256.Create(-3.0);
            var vPos3 = Vector256.Create(3.0);
            var vSixth = Vector256.Create(sixthD);
            int simd16 = length & ~15;
            for (; i < simd16; i += 16)
            {
                var x0 = Avx.LoadVector256(input + i);
                var m0 = Avx.And(Avx.CompareGreaterThan(x0, vNeg3), Avx.CompareLessThan(x0, vPos3));
                Avx.Store(result + i, Avx.Multiply(Avx.LoadVector256(grad + i), Avx.And(m0, vSixth)));

                var x1 = Avx.LoadVector256(input + i + 4);
                var m1 = Avx.And(Avx.CompareGreaterThan(x1, vNeg3), Avx.CompareLessThan(x1, vPos3));
                Avx.Store(result + i + 4, Avx.Multiply(Avx.LoadVector256(grad + i + 4), Avx.And(m1, vSixth)));

                var x2 = Avx.LoadVector256(input + i + 8);
                var m2 = Avx.And(Avx.CompareGreaterThan(x2, vNeg3), Avx.CompareLessThan(x2, vPos3));
                Avx.Store(result + i + 8, Avx.Multiply(Avx.LoadVector256(grad + i + 8), Avx.And(m2, vSixth)));

                var x3 = Avx.LoadVector256(input + i + 12);
                var m3 = Avx.And(Avx.CompareGreaterThan(x3, vNeg3), Avx.CompareLessThan(x3, vPos3));
                Avx.Store(result + i + 12, Avx.Multiply(Avx.LoadVector256(grad + i + 12), Avx.And(m3, vSixth)));
            }
            for (; i + 4 <= length; i += 4)
            {
                var x = Avx.LoadVector256(input + i);
                var m = Avx.And(Avx.CompareGreaterThan(x, vNeg3), Avx.CompareLessThan(x, vPos3));
                Avx.Store(result + i, Avx.Multiply(Avx.LoadVector256(grad + i), Avx.And(m, vSixth)));
            }
        }
#endif
        for (; i < length; i++)
        {
            double x = input[i];
            double localDeriv = (x > -3.0 && x < 3.0) ? sixthD : 0.0;
            result[i] = grad[i] * localDeriv;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Relu6BackwardDoublePtr(
        [ReadOnlyOperand] double* grad,
        [ReadOnlyOperand] double* input,
        double* result,
        int length)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported)
        {
            var vZero = Vector256<double>.Zero;
            var vSix = Vector256.Create(6.0);
            int simd16 = length & ~15;
            for (; i < simd16; i += 16)
            {
                var x0 = Avx.LoadVector256(input + i);
                var m0 = Avx.And(Avx.CompareGreaterThan(x0, vZero), Avx.CompareLessThan(x0, vSix));
                Avx.Store(result + i, Avx.BlendVariable(vZero, Avx.LoadVector256(grad + i), m0));

                var x1 = Avx.LoadVector256(input + i + 4);
                var m1 = Avx.And(Avx.CompareGreaterThan(x1, vZero), Avx.CompareLessThan(x1, vSix));
                Avx.Store(result + i + 4, Avx.BlendVariable(vZero, Avx.LoadVector256(grad + i + 4), m1));

                var x2 = Avx.LoadVector256(input + i + 8);
                var m2 = Avx.And(Avx.CompareGreaterThan(x2, vZero), Avx.CompareLessThan(x2, vSix));
                Avx.Store(result + i + 8, Avx.BlendVariable(vZero, Avx.LoadVector256(grad + i + 8), m2));

                var x3 = Avx.LoadVector256(input + i + 12);
                var m3 = Avx.And(Avx.CompareGreaterThan(x3, vZero), Avx.CompareLessThan(x3, vSix));
                Avx.Store(result + i + 12, Avx.BlendVariable(vZero, Avx.LoadVector256(grad + i + 12), m3));
            }
            for (; i + 4 <= length; i += 4)
            {
                var x = Avx.LoadVector256(input + i);
                var m = Avx.And(Avx.CompareGreaterThan(x, vZero), Avx.CompareLessThan(x, vSix));
                Avx.Store(result + i, Avx.BlendVariable(vZero, Avx.LoadVector256(grad + i), m));
            }
        }
#endif
        for (; i < length; i++)
        {
            double x = input[i];
            result[i] = (x > 0.0 && x < 6.0) ? grad[i] : 0.0;
        }
    }

    private static unsafe Tensor<double> EluBackwardDoublePooled(
        Tensor<double> gradOutput,
        Tensor<double> input,
        Tensor<double> output,
        double alpha)
    {
        if (!gradOutput.IsContiguous) gradOutput = gradOutput.Contiguous();
        if (!input.IsContiguous) input = input.Contiguous();
        if (!output.IsContiguous) output = output.Contiguous();
        var result = AutoTensorCache.RentOrAllocate<double>(gradOutput._shape);
        using var gKeep = new KeepAliveScope(gradOutput);
        using var pinG = gradOutput.ReadOnlyDataUnmarked.Pin();
        using var iKeep = new KeepAliveScope(input);
        using var pinI = input.ReadOnlyDataUnmarked.Pin();
        using var oKeep = new KeepAliveScope(output);
        using var pinO = output.ReadOnlyDataUnmarked.Pin();
        using var rKeep = new KeepAliveScope(result);
        using var pinR = result.DataUnmarked.Pin();
        nint pg = (nint)pinG.Pointer, pi = (nint)pinI.Pointer, po = (nint)pinO.Pointer, pr = (nint)pinR.Pointer;
        int length = result.Length;
        int chunks = CpuParallelSettings.ElementwiseChunkCount(length);
        if (chunks < 2)
        {
            EluBackwardDoublePtr((double*)pg, (double*)pi, (double*)po, (double*)pr, length, alpha);
            return result;
        }

        int chunkSize = AlignDoubleChunk((length + chunks - 1) / chunks);
        Helpers.PersistentParallelExecutor.Instance.Execute(chunks, c =>
        {
            int start = c * chunkSize;
            int count = Math.Min(chunkSize, length - start);
            if (count > 0)
                EluBackwardDoublePtr((double*)pg + start, (double*)pi + start, (double*)po + start, (double*)pr + start, count, alpha);
        });
        return result;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void EluBackwardDoublePtr(
        [ReadOnlyOperand] double* grad,
        [ReadOnlyOperand] double* input,
        [ReadOnlyOperand] double* output,
        double* result,
        int length,
        double alpha)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported)
        {
            var vZero = Vector256<double>.Zero;
            var vAlpha = Vector256.Create(alpha);
            int simd16 = length & ~15;
            for (; i < simd16; i += 16)
            {
                for (int k = 0; k < 16; k += 4)
                {
                    var g = Avx.LoadVector256(grad + i + k);
                    var x = Avx.LoadVector256(input + i + k);
                    var o = Avx.LoadVector256(output + i + k);
                    var m = Avx.CompareGreaterThan(x, vZero);
                    var neg = Avx.Multiply(g, Avx.Add(o, vAlpha));
                    Avx.Store(result + i + k, Avx.BlendVariable(neg, g, m));
                }
            }
            for (; i + 4 <= length; i += 4)
            {
                var g = Avx.LoadVector256(grad + i);
                var x = Avx.LoadVector256(input + i);
                var o = Avx.LoadVector256(output + i);
                var m = Avx.CompareGreaterThan(x, vZero);
                var neg = Avx.Multiply(g, Avx.Add(o, vAlpha));
                Avx.Store(result + i, Avx.BlendVariable(neg, g, m));
            }
        }
#endif
        for (; i < length; i++)
            result[i] = input[i] > 0.0 ? grad[i] : grad[i] * (output[i] + alpha);
    }
}
