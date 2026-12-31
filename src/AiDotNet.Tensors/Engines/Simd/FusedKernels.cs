using System;
using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif

namespace AiDotNet.Tensors.Engines.Simd;

/// <summary>
/// Hardcoded fused SIMD kernels for the most common pointwise operation chains.
/// Each kernel applies multiple ops in a single pass over memory, eliminating
/// intermediate buffer allocation and halving memory bandwidth.
///
/// These replace the delegate-based FusedPointwise composition for the hot paths.
/// Delegate composition is ~2ns/element overhead; these kernels have zero overhead.
/// </summary>
internal static class FusedKernels
{
    /// <summary>Swish/SiLU: x * sigmoid(x) — single pass AVX2</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    internal static unsafe void SwishUnsafe(float* input, float* output, int length)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && Fma.IsSupported && length >= 8)
        {
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var x = Avx.LoadVector256(input + i);
                var sig = SimdKernels.FastSigmoid256(x);
                Avx.Store(output + i, Avx.Multiply(x, sig));
            }
        }
#else
        // audit-2026-05 phase 5 slice 3d: net471 BCL Vector<float> fused path.
        int lanes = System.Numerics.Vector<float>.Count;
        if (length >= lanes)
        {
            int simdLen = length - (length % lanes);
            for (; i < simdLen; i += lanes)
            {
                var x = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(input + i));
                Unsafe.WriteUnaligned((void*)(output + i), x * SystemNumericsVectorBridge.FastSigmoid(x));
            }
        }
#endif
        for (; i < length; i++)
        {
            float x = input[i];
            output[i] = x / (1f + MathF.Exp(-x));
        }
    }

    /// <summary>SwiGLU: a * (b * sigmoid(b)) — single pass AVX2/FMA</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    internal static unsafe void SwiGluUnsafe(
        [AiDotNet.Tensors.Helpers.ReadOnlyOperand] float* a,
        [AiDotNet.Tensors.Helpers.ReadOnlyOperand] float* b,
        float* output,
        int length)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && Fma.IsSupported && length >= 8)
        {
            var absMask = Vector256.Create(0x7FFFFFFF).AsSingle();
            var limit = Vector256.Create(87.0f);
            int simd32 = length & ~31;
            for (; i < simd32; i += 32)
            {
                var vb0 = Avx.LoadVector256(b + i);
                var vb1 = Avx.LoadVector256(b + i + 8);
                var vb2 = Avx.LoadVector256(b + i + 16);
                var vb3 = Avx.LoadVector256(b + i + 24);

                var oob0 = Avx.Compare(Avx.And(vb0, absMask), limit, FloatComparisonMode.UnorderedNotLessThanOrEqualNonSignaling);
                var oob1 = Avx.Compare(Avx.And(vb1, absMask), limit, FloatComparisonMode.UnorderedNotLessThanOrEqualNonSignaling);
                var oob2 = Avx.Compare(Avx.And(vb2, absMask), limit, FloatComparisonMode.UnorderedNotLessThanOrEqualNonSignaling);
                var oob3 = Avx.Compare(Avx.And(vb3, absMask), limit, FloatComparisonMode.UnorderedNotLessThanOrEqualNonSignaling);

                var va0 = Avx.LoadVector256(a + i);
                var va1 = Avx.LoadVector256(a + i + 8);
                var va2 = Avx.LoadVector256(a + i + 16);
                var va3 = Avx.LoadVector256(a + i + 24);

                Avx.Store(output + i, Avx.Multiply(va0, Avx.Multiply(vb0, PadeSigmoid.Sigmoid8(vb0))));
                Avx.Store(output + i + 8, Avx.Multiply(va1, Avx.Multiply(vb1, PadeSigmoid.Sigmoid8(vb1))));
                Avx.Store(output + i + 16, Avx.Multiply(va2, Avx.Multiply(vb2, PadeSigmoid.Sigmoid8(vb2))));
                Avx.Store(output + i + 24, Avx.Multiply(va3, Avx.Multiply(vb3, PadeSigmoid.Sigmoid8(vb3))));

                int m0 = Avx.MoveMask(oob0);
                int m1 = Avx.MoveMask(oob1);
                int m2 = Avx.MoveMask(oob2);
                int m3 = Avx.MoveMask(oob3);
                if ((m0 | m1 | m2 | m3) != 0)
                {
                    for (int lane = 0; lane < 8; lane++)
                    {
                        if ((m0 & (1 << lane)) != 0) { float bv = b[i + lane]; output[i + lane] = a[i + lane] * (bv / (1f + MathF.Exp(-bv))); }
                        if ((m1 & (1 << lane)) != 0) { float bv = b[i + 8 + lane]; output[i + 8 + lane] = a[i + 8 + lane] * (bv / (1f + MathF.Exp(-bv))); }
                        if ((m2 & (1 << lane)) != 0) { float bv = b[i + 16 + lane]; output[i + 16 + lane] = a[i + 16 + lane] * (bv / (1f + MathF.Exp(-bv))); }
                        if ((m3 & (1 << lane)) != 0) { float bv = b[i + 24 + lane]; output[i + 24 + lane] = a[i + 24 + lane] * (bv / (1f + MathF.Exp(-bv))); }
                    }
                }
            }
            int simd8 = i + ((length - i) & ~7);
            for (; i < simd8; i += 8)
            {
                var vb = Avx.LoadVector256(b + i);
                var oob = Avx.Compare(Avx.And(vb, absMask), limit, FloatComparisonMode.UnorderedNotLessThanOrEqualNonSignaling);
                var va = Avx.LoadVector256(a + i);
                Avx.Store(output + i, Avx.Multiply(va, Avx.Multiply(vb, PadeSigmoid.Sigmoid8(vb))));
                int m = Avx.MoveMask(oob);
                if (m != 0)
                {
                    for (int lane = 0; lane < 8; lane++)
                    {
                        if ((m & (1 << lane)) != 0)
                        {
                            float bv = b[i + lane];
                            output[i + lane] = a[i + lane] * (bv / (1f + MathF.Exp(-bv)));
                        }
                    }
                }
            }
        }
#else
        int lanes = System.Numerics.Vector<float>.Count;
        if (length >= lanes)
        {
            var limit = new System.Numerics.Vector<float>(87.0f);
            int simdLen = length - (length % lanes);
            for (; i < simdLen; i += lanes)
            {
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(b + i));
                if (System.Numerics.Vector.LessThanOrEqualAll(System.Numerics.Vector.Abs(vb), limit))
                {
                    var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(a + i));
                    var sig = SystemNumericsVectorBridge.FastSigmoid(vb);
                    Unsafe.WriteUnaligned((void*)(output + i), va * (vb * sig));
                }
                else
                {
                    for (int lane = 0; lane < lanes; lane++)
                    {
                        float bv = b[i + lane];
                        float sig = 1f / (1f + (float)Math.Exp(-bv));
                        output[i + lane] = a[i + lane] * (bv * sig);
                    }
                }
            }
        }
#endif
        for (; i < length; i++)
        {
            float bv = b[i];
#if NET5_0_OR_GREATER
            float sig = 1f / (1f + MathF.Exp(-bv));
#else
            float sig = 1f / (1f + (float)Math.Exp(-bv));
#endif
            output[i] = a[i] * (bv * sig);
        }
    }

    /// <summary>GeGLU: a * GELU(b) where GELU(b) = 0.5 * b * (1 + tanh(sqrt(2/pi) * (b + 0.044715 * b^3))) — single pass AVX2/FMA</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    internal static unsafe void GeGluUnsafe(
        [AiDotNet.Tensors.Helpers.ReadOnlyOperand] float* a,
        [AiDotNet.Tensors.Helpers.ReadOnlyOperand] float* b,
        float* output,
        int length)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && Fma.IsSupported && length >= 8)
        {
            var half = Vector256.Create(0.5f);
            var one = Vector256.Create(1f);
            var sqrt2OverPi = Vector256.Create(0.7978845608028654f);
            var coeff = Vector256.Create(0.044715f);
            int simd32 = length & ~31;
            for (; i < simd32; i += 32)
            {
                var vb0 = Avx.LoadVector256(b + i);
                var vb1 = Avx.LoadVector256(b + i + 8);
                var vb2 = Avx.LoadVector256(b + i + 16);
                var vb3 = Avx.LoadVector256(b + i + 24);

                var b3_0 = Avx.Multiply(Avx.Multiply(vb0, vb0), vb0);
                var b3_1 = Avx.Multiply(Avx.Multiply(vb1, vb1), vb1);
                var b3_2 = Avx.Multiply(Avx.Multiply(vb2, vb2), vb2);
                var b3_3 = Avx.Multiply(Avx.Multiply(vb3, vb3), vb3);

                var in0 = Avx.Multiply(sqrt2OverPi, Fma.MultiplyAdd(coeff, b3_0, vb0));
                var in1 = Avx.Multiply(sqrt2OverPi, Fma.MultiplyAdd(coeff, b3_1, vb1));
                var in2 = Avx.Multiply(sqrt2OverPi, Fma.MultiplyAdd(coeff, b3_2, vb2));
                var in3 = Avx.Multiply(sqrt2OverPi, Fma.MultiplyAdd(coeff, b3_3, vb3));

                var t0 = SimdKernels.FastTanh256(in0);
                var t1 = SimdKernels.FastTanh256(in1);
                var t2 = SimdKernels.FastTanh256(in2);
                var t3 = SimdKernels.FastTanh256(in3);

                var va0 = Avx.LoadVector256(a + i);
                var va1 = Avx.LoadVector256(a + i + 8);
                var va2 = Avx.LoadVector256(a + i + 16);
                var va3 = Avx.LoadVector256(a + i + 24);

                var g0 = Avx.Multiply(Avx.Multiply(half, vb0), Avx.Add(one, t0));
                var g1 = Avx.Multiply(Avx.Multiply(half, vb1), Avx.Add(one, t1));
                var g2 = Avx.Multiply(Avx.Multiply(half, vb2), Avx.Add(one, t2));
                var g3 = Avx.Multiply(Avx.Multiply(half, vb3), Avx.Add(one, t3));

                Avx.Store(output + i, Avx.Multiply(va0, g0));
                Avx.Store(output + i + 8, Avx.Multiply(va1, g1));
                Avx.Store(output + i + 16, Avx.Multiply(va2, g2));
                Avx.Store(output + i + 24, Avx.Multiply(va3, g3));
            }
            int simd8 = i + ((length - i) & ~7);
            for (; i < simd8; i += 8)
            {
                var vb = Avx.LoadVector256(b + i);
                var b3 = Avx.Multiply(Avx.Multiply(vb, vb), vb);
                var inner = Avx.Multiply(sqrt2OverPi, Fma.MultiplyAdd(coeff, b3, vb));
                var tanhVal = SimdKernels.FastTanh256(inner);
                var va = Avx.LoadVector256(a + i);
                var gelu = Avx.Multiply(Avx.Multiply(half, vb), Avx.Add(one, tanhVal));
                Avx.Store(output + i, Avx.Multiply(va, gelu));
            }
        }
#else
        int lanes = System.Numerics.Vector<float>.Count;
        if (length >= lanes)
        {
            var vHalf = new System.Numerics.Vector<float>(0.5f);
            var vOne = new System.Numerics.Vector<float>(1f);
            var vS2P = new System.Numerics.Vector<float>(0.7978845608028654f);
            var vCoeff = new System.Numerics.Vector<float>(0.044715f);
            int simdLen = length - (length % lanes);
            for (; i < simdLen; i += lanes)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(a + i));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(b + i));
                var inner = vS2P * (vb + vCoeff * vb * vb * vb);
                var t = SystemNumericsVectorBridge.FastTanh(inner);
                Unsafe.WriteUnaligned((void*)(output + i), va * (vHalf * vb * (vOne + t)));
            }
        }
#endif
        for (; i < length; i++)
        {
            float bv = b[i];
            float inner = 0.7978845608028654f * (bv + 0.044715f * bv * bv * bv);
#if NET5_0_OR_GREATER
            float gelu = 0.5f * bv * (1f + MathF.Tanh(inner));
#else
            float gelu = 0.5f * bv * (1f + (float)Math.Tanh(inner));
#endif
            output[i] = a[i] * gelu;
        }
    }

    /// <summary>GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) — single pass AVX2</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    internal static unsafe void GeluUnsafe(float* input, float* output, int length)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && Fma.IsSupported && length >= 8)
        {
            var half = Vector256.Create(0.5f);
            var one = Vector256.Create(1f);
            var sqrt2OverPi = Vector256.Create(0.7978845608028654f);
            var coeff = Vector256.Create(0.044715f);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var x = Avx.LoadVector256(input + i);
                var xCubed = Avx.Multiply(Avx.Multiply(x, x), x);
                var inner = Avx.Multiply(sqrt2OverPi, Fma.MultiplyAdd(coeff, xCubed, x));
                var tanhVal = SimdKernels.FastTanh256(inner);
                Avx.Store(output + i, Avx.Multiply(Avx.Multiply(half, x), Avx.Add(one, tanhVal)));
            }
        }
#else
        int lanes = System.Numerics.Vector<float>.Count;
        if (length >= lanes)
        {
            var vHalf = new System.Numerics.Vector<float>(0.5f);
            var vOne = new System.Numerics.Vector<float>(1f);
            var vS2P = new System.Numerics.Vector<float>(0.7978845608028654f);
            var vCoeff = new System.Numerics.Vector<float>(0.044715f);
            int simdLen = length - (length % lanes);
            for (; i < simdLen; i += lanes)
            {
                var x = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(input + i));
                var inner = vS2P * (x + vCoeff * x * x * x);
                var t = SystemNumericsVectorBridge.FastTanh(inner);
                Unsafe.WriteUnaligned((void*)(output + i), vHalf * x * (vOne + t));
            }
        }
#endif
        for (; i < length; i++)
        {
            float x = input[i];
            float xCubed = x * x * x;
            float inner = 0.7978845608028654f * (x + 0.044715f * xCubed);
            output[i] = 0.5f * x * (1f + MathF.Tanh(inner));
        }
    }

    /// <summary>Mish: x * tanh(softplus(x)) = x * tanh(log(1 + exp(x))) — single pass AVX2</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    internal static unsafe void MishUnsafe(float* input, float* output, int length)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && Fma.IsSupported && length >= 8)
        {
            var one = Vector256.Create(1f);
            var threshold = Vector256.Create(20f);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var x = Avx.LoadVector256(input + i);
                // softplus = log(1 + exp(x)), but for x > 20 just use x
                var expX = SimdKernels.FastExp256(x);
                var softplus = SimdKernels.FastLog256(Avx.Add(one, expX));
                // Use x directly when x > threshold (softplus(x) ≈ x for large x)
                var mask = Avx.Compare(x, threshold, FloatComparisonMode.OrderedGreaterThanSignaling);
                softplus = Avx.BlendVariable(softplus, x, mask);
                var tanhSp = SimdKernels.FastTanh256(softplus);
                Avx.Store(output + i, Avx.Multiply(x, tanhSp));
            }
        }
#else
        int lanes = System.Numerics.Vector<float>.Count;
        if (length >= lanes)
        {
            var vOne = new System.Numerics.Vector<float>(1f);
            var vThreshold = new System.Numerics.Vector<float>(20f);
            int simdLen = length - (length % lanes);
            for (; i < simdLen; i += lanes)
            {
                var x = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(input + i));
                var softplus = SystemNumericsVectorBridge.FastLog(vOne + SystemNumericsVectorBridge.FastExp(x));
                // softplus(x) ≈ x for large x — select x where x > threshold.
                softplus = System.Numerics.Vector.ConditionalSelect(
                    System.Numerics.Vector.GreaterThan(x, vThreshold), x, softplus);
                Unsafe.WriteUnaligned((void*)(output + i), x * SystemNumericsVectorBridge.FastTanh(softplus));
            }
        }
#endif
        for (; i < length; i++)
        {
            float x = input[i];
            float sp = x > 20f ? x : MathF.Log(1f + MathF.Exp(x));
            output[i] = x * MathF.Tanh(sp);
        }
    }

    /// <summary>Add + ReLU fused: max(0, a + b) — single pass AVX2</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    internal static unsafe void AddReluUnsafe(float* a, float* b, float* output, int length)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && length >= 8)
        {
            var zero = Vector256<float>.Zero;
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
                Avx.Store(output + i, Avx.Max(zero, Avx.Add(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i))));
        }
#else
        int lanes = System.Numerics.Vector<float>.Count;
        if (length >= lanes)
        {
            var zero = System.Numerics.Vector<float>.Zero;
            int simdLen = length - (length % lanes);
            for (; i < simdLen; i += lanes)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(a + i));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(b + i));
                Unsafe.WriteUnaligned((void*)(output + i), System.Numerics.Vector.Max(zero, va + vb));
            }
        }
#endif
        for (; i < length; i++)
            output[i] = MathF.Max(0f, a[i] + b[i]);
    }

    /// <summary>RMSNorm: x / sqrt(mean(x^2) + eps) * gamma — fused reduction + normalize</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    internal static unsafe void RMSNormUnsafe(float* input, float* gamma, float* output, int length, float eps)
    {
        // Pass 1: compute mean of squared values
        float sumSq = 0f;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var acc = Vector256<float>.Zero;
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var x = Avx.LoadVector256(input + i);
                acc = Fma.MultiplyAdd(x, x, acc);
            }
            sumSq = SimdKernels.HorizontalSum(acc);
        }
#else
        int lanes = System.Numerics.Vector<float>.Count;
        if (length >= lanes)
        {
            var acc = System.Numerics.Vector<float>.Zero;
            int simdLen = length - (length % lanes);
            for (; i < simdLen; i += lanes)
            {
                var x = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(input + i));
                acc += x * x;
            }
            sumSq = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<float>.One);
        }
#endif
        for (; i < length; i++)
            sumSq += input[i] * input[i];

        float rmsInv = 1f / MathF.Sqrt(sumSq / length + eps);

        // Pass 2: normalize and scale
        i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && length >= 8)
        {
            var vScale = Vector256.Create(rmsInv);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var x = Avx.LoadVector256(input + i);
                var g = Avx.LoadVector256(gamma + i);
                Avx.Store(output + i, Avx.Multiply(Avx.Multiply(x, vScale), g));
            }
        }
#else
        int lanes2 = System.Numerics.Vector<float>.Count;
        if (length >= lanes2)
        {
            var vScale = new System.Numerics.Vector<float>(rmsInv);
            int simdLen = length - (length % lanes2);
            for (; i < simdLen; i += lanes2)
            {
                var x = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(input + i));
                var g = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(gamma + i));
                Unsafe.WriteUnaligned((void*)(output + i), x * vScale * g);
            }
        }
#endif
        for (; i < length; i++)
            output[i] = input[i] * rmsInv * gamma[i];
    }

    /// <summary>Sigmoid + Multiply (Swish building block): sigmoid(a) * b — single pass AVX2</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    internal static unsafe void SigmoidMulUnsafe(float* a, float* b, float* output, int length)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && Fma.IsSupported && length >= 8)
        {
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var sig = SimdKernels.FastSigmoid256(Avx.LoadVector256(a + i));
                Avx.Store(output + i, Avx.Multiply(sig, Avx.LoadVector256(b + i)));
            }
        }
#else
        int lanes = System.Numerics.Vector<float>.Count;
        if (length >= lanes)
        {
            int simdLen = length - (length % lanes);
            for (; i < simdLen; i += lanes)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(a + i));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(b + i));
                Unsafe.WriteUnaligned((void*)(output + i), SystemNumericsVectorBridge.FastSigmoid(va) * vb);
            }
        }
#endif
        for (; i < length; i++)
            output[i] = (1f / (1f + MathF.Exp(-a[i]))) * b[i];
    }

    /// <summary>Fused LayerNorm: (x - mean) / sqrt(var + eps) * gamma + beta — 2-pass AVX2</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    internal static unsafe void LayerNormUnsafe(float* input, float* gamma, float* beta, float* output,
        int length, float eps)
    {
        // Pass 1: mean
        float mean = 0f;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var acc = Vector256<float>.Zero;
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
                acc = Avx.Add(acc, Avx.LoadVector256(input + i));
            mean = SimdKernels.HorizontalSum(acc);
        }
#else
        int lanes = System.Numerics.Vector<float>.Count;
        if (length >= lanes)
        {
            var acc = System.Numerics.Vector<float>.Zero;
            int simdLen = length - (length % lanes);
            for (; i < simdLen; i += lanes)
                acc += Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(input + i));
            mean = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<float>.One);
        }
#endif
        for (; i < length; i++) mean += input[i];
        mean /= length;

        // Pass 1b: variance
        float variance = 0f;
        i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vMean = Vector256.Create(mean);
            var acc = Vector256<float>.Zero;
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var diff = Avx.Subtract(Avx.LoadVector256(input + i), vMean);
                acc = Fma.MultiplyAdd(diff, diff, acc);
            }
            variance = SimdKernels.HorizontalSum(acc);
        }
#else
        int lanesV = System.Numerics.Vector<float>.Count;
        if (length >= lanesV)
        {
            var vMean = new System.Numerics.Vector<float>(mean);
            var acc = System.Numerics.Vector<float>.Zero;
            int simdLen = length - (length % lanesV);
            for (; i < simdLen; i += lanesV)
            {
                var diff = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(input + i)) - vMean;
                acc += diff * diff;
            }
            variance = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<float>.One);
        }
#endif
        for (; i < length; i++) { float d = input[i] - mean; variance += d * d; }
        variance /= length;

        // Pass 2: normalize + scale + shift
        float invStd = 1f / MathF.Sqrt(variance + eps);
        i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vMean2 = Vector256.Create(mean);
            var vInvStd = Vector256.Create(invStd);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var normalized = Avx.Multiply(Avx.Subtract(Avx.LoadVector256(input + i), vMean2), vInvStd);
                Avx.Store(output + i, Fma.MultiplyAdd(normalized, Avx.LoadVector256(gamma + i), Avx.LoadVector256(beta + i)));
            }
        }
#else
        int lanesN = System.Numerics.Vector<float>.Count;
        if (length >= lanesN)
        {
            var vMean2 = new System.Numerics.Vector<float>(mean);
            var vInvStd = new System.Numerics.Vector<float>(invStd);
            int simdLen = length - (length % lanesN);
            for (; i < simdLen; i += lanesN)
            {
                var normalized = (Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(input + i)) - vMean2) * vInvStd;
                var g = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(gamma + i));
                var bta = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(beta + i));
                Unsafe.WriteUnaligned((void*)(output + i), normalized * g + bta);
            }
        }
#endif
        for (; i < length; i++)
            output[i] = (input[i] - mean) * invStd * gamma[i] + beta[i];
    }

    /// <summary>Fused Softmax: exp(x - max) / sum(exp(x - max)) — 2-pass AVX2</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    internal static unsafe void SoftmaxUnsafe(float* input, float* output, int length)
    {
        // Pass 1: find max
        float maxVal = float.NegativeInfinity;
        for (int i = 0; i < length; i++)
            if (input[i] > maxVal) maxVal = input[i];

        // Pass 2: exp(x - max) and sum
        float sum = 0f;
        int j = 0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && Fma.IsSupported && length >= 8)
        {
            var vMax = Vector256.Create(maxVal);
            var vSum = Vector256<float>.Zero;
            int simdLen = length & ~7;
            for (; j < simdLen; j += 8)
            {
                var x = Avx.Subtract(Avx.LoadVector256(input + j), vMax);
                var expX = SimdKernels.FastExp256(x);
                Avx.Store(output + j, expX);
                vSum = Avx.Add(vSum, expX);
            }
            sum = SimdKernels.HorizontalSum(vSum);
        }
#else
        int lanes = System.Numerics.Vector<float>.Count;
        if (length >= lanes)
        {
            var vMax = new System.Numerics.Vector<float>(maxVal);
            var vSum = System.Numerics.Vector<float>.Zero;
            int simdLen = length - (length % lanes);
            for (; j < simdLen; j += lanes)
            {
                var x = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(input + j)) - vMax;
                var expX = SystemNumericsVectorBridge.FastExp(x);
                Unsafe.WriteUnaligned((void*)(output + j), expX);
                vSum += expX;
            }
            sum = System.Numerics.Vector.Dot(vSum, System.Numerics.Vector<float>.One);
        }
#endif
        for (; j < length; j++)
        {
            output[j] = MathF.Exp(input[j] - maxVal);
            sum += output[j];
        }

        // Pass 3: normalize
        float invSum = 1f / sum;
        j = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && length >= 8)
        {
            var vInvSum = Vector256.Create(invSum);
            int simdLen = length & ~7;
            for (; j < simdLen; j += 8)
                Avx.Store(output + j, Avx.Multiply(Avx.LoadVector256(output + j), vInvSum));
        }
#else
        int lanesN = System.Numerics.Vector<float>.Count;
        if (length >= lanesN)
        {
            var vInvSum = new System.Numerics.Vector<float>(invSum);
            int simdLen = length - (length % lanesN);
            for (; j < simdLen; j += lanesN)
            {
                var v = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(output + j));
                Unsafe.WriteUnaligned((void*)(output + j), v * vInvSum);
            }
        }
#endif
        for (; j < length; j++) output[j] *= invSum;
    }

    /// <summary>Fused LogSoftmax: x - max - log(sum(exp(x - max))) — 2-pass AVX2</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    internal static unsafe void LogSoftmaxUnsafe(float* input, float* output, int length)
    {
        float maxVal = float.NegativeInfinity;
        for (int i = 0; i < length; i++)
            if (input[i] > maxVal) maxVal = input[i];

        float sum = 0f;
        int j = 0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && Fma.IsSupported && length >= 8)
        {
            var vMax = Vector256.Create(maxVal);
            var vSum = Vector256<float>.Zero;
            int simdLen = length & ~7;
            for (; j < simdLen; j += 8)
            {
                var expX = SimdKernels.FastExp256(Avx.Subtract(Avx.LoadVector256(input + j), vMax));
                vSum = Avx.Add(vSum, expX);
            }
            sum = SimdKernels.HorizontalSum(vSum);
        }
#else
        int lanes = System.Numerics.Vector<float>.Count;
        if (length >= lanes)
        {
            var vMax = new System.Numerics.Vector<float>(maxVal);
            var vSum = System.Numerics.Vector<float>.Zero;
            int simdLen = length - (length % lanes);
            for (; j < simdLen; j += lanes)
            {
                var x = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(input + j)) - vMax;
                vSum += SystemNumericsVectorBridge.FastExp(x);
            }
            sum = System.Numerics.Vector.Dot(vSum, System.Numerics.Vector<float>.One);
        }
#endif
        for (; j < length; j++)
            sum += MathF.Exp(input[j] - maxVal);

        float logSumExp = maxVal + MathF.Log(sum);
        j = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && length >= 8)
        {
            var vLse = Vector256.Create(logSumExp);
            int simdLen = length & ~7;
            for (; j < simdLen; j += 8)
                Avx.Store(output + j, Avx.Subtract(Avx.LoadVector256(input + j), vLse));
        }
#else
        int lanesS = System.Numerics.Vector<float>.Count;
        if (length >= lanesS)
        {
            var vLse = new System.Numerics.Vector<float>(logSumExp);
            int simdLen = length - (length % lanesS);
            for (; j < simdLen; j += lanesS)
            {
                var v = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(input + j));
                Unsafe.WriteUnaligned((void*)(output + j), v - vLse);
            }
        }
#endif
        for (; j < length; j++)
            output[j] = input[j] - logSumExp;
    }

    /// <summary>Fused BatchNorm inference: (x - mean) / sqrt(var + eps) * gamma + beta — single pass AVX2</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    internal static unsafe void BatchNormInferenceUnsafe(
        float* input, float* output, int length, int channels,
        float* gamma, float* beta, float* runningMean, float* runningVar, float eps)
    {
        // Pre-compute scale and shift per channel
        int spatialSize = length / channels;
        for (int c = 0; c < channels; c++)
        {
            float scale = gamma[c] / MathF.Sqrt(runningVar[c] + eps);
            float shift = beta[c] - scale * runningMean[c];
            int offset = c * spatialSize;

            int i = 0;
#if NET5_0_OR_GREATER
            if (Fma.IsSupported && spatialSize >= 8)
            {
                var vScale = Vector256.Create(scale);
                var vShift = Vector256.Create(shift);
                int simdLen = spatialSize & ~7;
                for (; i < simdLen; i += 8)
                    Avx.Store(output + offset + i,
                        Fma.MultiplyAdd(vScale, Avx.LoadVector256(input + offset + i), vShift));
            }
#else
            int lanes = System.Numerics.Vector<float>.Count;
            if (spatialSize >= lanes)
            {
                var vScale = new System.Numerics.Vector<float>(scale);
                var vShift = new System.Numerics.Vector<float>(shift);
                int simdLen = spatialSize - (spatialSize % lanes);
                for (; i < simdLen; i += lanes)
                {
                    var x = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>((void*)(input + offset + i));
                    Unsafe.WriteUnaligned((void*)(output + offset + i), vScale * x + vShift);
                }
            }
#endif
            for (; i < spatialSize; i++)
                output[offset + i] = scale * input[offset + i] + shift;
        }
    }

    /// <summary>
    /// Tries to match an op chain to a hardcoded fused kernel.
    /// Returns true if a match was found.
    /// </summary>
    internal static bool TryGetFusedKernel(string[] opChain, out string kernelName)
    {
        kernelName = string.Empty;
        if (opChain.Length == 1)
        {
            switch (opChain[0])
            {
                case "Swish": kernelName = "Swish"; return true;
                case "GELU": kernelName = "GELU"; return true;
                case "Mish": kernelName = "Mish"; return true;
            }
        }
        else if (opChain.Length == 2)
        {
            string combo = opChain[0] + "+" + opChain[1];
            switch (combo)
            {
                case "Sigmoid+TensorMultiply": kernelName = "SigmoidMul"; return true;
                case "TensorAdd+ReLU": kernelName = "AddReLU"; return true;
            }
        }
        return false;
    }
}
