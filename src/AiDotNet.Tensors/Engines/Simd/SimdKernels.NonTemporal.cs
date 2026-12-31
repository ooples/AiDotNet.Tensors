using System;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Helpers;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif

namespace AiDotNet.Tensors.Engines.Simd
{
    public static partial class SimdKernels
    {
        /// <summary>
        /// Element count threshold above which elementwise float kernels use non-temporal streaming
        /// stores (<c>vmovntps</c>) to bypass Read-For-Ownership (RFO) cache-line fetches when the
        /// output buffer exceeds L3 cache capacity (4M floats = 16 MB).
        /// </summary>
        internal const int NonTemporalThresholdFloats = 4_000_000;

        /// <summary>
        /// Non-temporal streaming VectorAdd for large (&gt;L3) arrays. Eliminates RFO DRAM reads
        /// on the output buffer, reducing total DRAM traffic by 25% (192 MB vs 256 MB for 16M floats).
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe void VectorAddNonTemporalUnsafe([ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* result, int length)
        {
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && Sse2.IsSupported && length >= 64 && (((nuint)result) & 3) == 0)
            {
                int i = 0;
                while (i < length && (((nuint)(result + i)) & 31) != 0)
                {
                    result[i] = a[i] + b[i];
                    i++;
                }

                int simd32 = i + ((length - i) & ~31);
                for (; i < simd32; i += 32)
                {
                    Avx.StoreAlignedNonTemporal(result + i, Avx.Add(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                    Avx.StoreAlignedNonTemporal(result + i + 8, Avx.Add(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8)));
                    Avx.StoreAlignedNonTemporal(result + i + 16, Avx.Add(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16)));
                    Avx.StoreAlignedNonTemporal(result + i + 24, Avx.Add(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24)));
                }

                int simd8 = i + ((length - i) & ~7);
                for (; i < simd8; i += 8)
                {
                    Avx.StoreAlignedNonTemporal(result + i, Avx.Add(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                }

                Sse2.MemoryFence();

                for (; i < length; i++)
                {
                    result[i] = a[i] + b[i];
                }
                return;
            }
#endif
            VectorAddUnsafe(a, b, result, length);
        }

        /// <summary>
        /// Non-temporal streaming VectorMultiply for large (&gt;L3) arrays.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe void VectorMultiplyNonTemporalUnsafe([ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* result, int length)
        {
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && Sse2.IsSupported && length >= 64 && (((nuint)result) & 3) == 0)
            {
                int i = 0;
                while (i < length && (((nuint)(result + i)) & 31) != 0)
                {
                    result[i] = a[i] * b[i];
                    i++;
                }

                int simd32 = i + ((length - i) & ~31);
                for (; i < simd32; i += 32)
                {
                    Avx.StoreAlignedNonTemporal(result + i, Avx.Multiply(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                    Avx.StoreAlignedNonTemporal(result + i + 8, Avx.Multiply(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8)));
                    Avx.StoreAlignedNonTemporal(result + i + 16, Avx.Multiply(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16)));
                    Avx.StoreAlignedNonTemporal(result + i + 24, Avx.Multiply(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24)));
                }

                int simd8 = i + ((length - i) & ~7);
                for (; i < simd8; i += 8)
                {
                    Avx.StoreAlignedNonTemporal(result + i, Avx.Multiply(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                }

                Sse2.MemoryFence();

                for (; i < length; i++)
                {
                    result[i] = a[i] * b[i];
                }
                return;
            }
#endif
            VectorMultiplyUnsafe(a, b, result, length);
        }

        /// <summary>
        /// Non-temporal streaming ReLU for large (&gt;L3) arrays.
        /// Reduces total DRAM traffic by 33% (128 MB vs 192 MB for 16M floats).
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe void ReLUNonTemporalUnsafe([ReadOnlyOperand] float* input, float* output, int length)
        {
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && Sse2.IsSupported && length >= 64 && (((nuint)output) & 3) == 0)
            {
                int i = 0;
                while (i < length && (((nuint)(output + i)) & 31) != 0)
                {
                    output[i] = ReluNaN(input[i]);
                    i++;
                }

                int simd32 = i + ((length - i) & ~31);
                for (; i < simd32; i += 32)
                {
                    Avx.StoreAlignedNonTemporal(output + i, ReluNaN256(Avx.LoadVector256(input + i)));
                    Avx.StoreAlignedNonTemporal(output + i + 8, ReluNaN256(Avx.LoadVector256(input + i + 8)));
                    Avx.StoreAlignedNonTemporal(output + i + 16, ReluNaN256(Avx.LoadVector256(input + i + 16)));
                    Avx.StoreAlignedNonTemporal(output + i + 24, ReluNaN256(Avx.LoadVector256(input + i + 24)));
                }

                int simd8 = i + ((length - i) & ~7);
                for (; i < simd8; i += 8)
                {
                    Avx.StoreAlignedNonTemporal(output + i, ReluNaN256(Avx.LoadVector256(input + i)));
                }

                Sse2.MemoryFence();

                for (; i < length; i++)
                {
                    output[i] = ReluNaN(input[i]);
                }
                return;
            }
#endif
            ReLUUnsafe(input, output, length);
        }

        private const float GeluTanhScale = 1.5957691216057308f;
        private const float GeluCubicCoeff = 0.044715f;
        private const float SwishPadeCutoff = 87.0f;

        /// <summary>
        /// Non-temporal streaming Fused GELU for large (&gt;L3) arrays.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe void FusedGELUNonTemporalUnsafe(float* input, float* output, int length)
        {
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && Sse2.IsSupported && length >= 64 && (((nuint)output) & 3) == 0)
            {
                int i = 0;
                while (i < length && (((nuint)(output + i)) & 31) != 0)
                {
                    float x = input[i];
                    float arg = GeluTanhScale * (x + GeluCubicCoeff * x * x * x);
                    output[i] = x * PadeSigmoid.Sigmoid(arg);
                    i++;
                }

                var vScale = Vector256.Create(GeluTanhScale);
                var vCoeff = Vector256.Create(GeluCubicCoeff);

                int simd32 = i + ((length - i) & ~31);
                for (; i < simd32; i += 32)
                {
                    var x0 = Avx.LoadVector256(input + i);
                    var x1 = Avx.LoadVector256(input + i + 8);
                    var x2 = Avx.LoadVector256(input + i + 16);
                    var x3 = Avx.LoadVector256(input + i + 24);

                    var arg0 = Avx.Multiply(vScale, Fma.MultiplyAdd(vCoeff, Avx.Multiply(Avx.Multiply(x0, x0), x0), x0));
                    var arg1 = Avx.Multiply(vScale, Fma.MultiplyAdd(vCoeff, Avx.Multiply(Avx.Multiply(x1, x1), x1), x1));
                    var arg2 = Avx.Multiply(vScale, Fma.MultiplyAdd(vCoeff, Avx.Multiply(Avx.Multiply(x2, x2), x2), x2));
                    var arg3 = Avx.Multiply(vScale, Fma.MultiplyAdd(vCoeff, Avx.Multiply(Avx.Multiply(x3, x3), x3), x3));

                    Avx.StoreAlignedNonTemporal(output + i, Avx.Multiply(x0, PadeSigmoid.Sigmoid8(arg0)));
                    Avx.StoreAlignedNonTemporal(output + i + 8, Avx.Multiply(x1, PadeSigmoid.Sigmoid8(arg1)));
                    Avx.StoreAlignedNonTemporal(output + i + 16, Avx.Multiply(x2, PadeSigmoid.Sigmoid8(arg2)));
                    Avx.StoreAlignedNonTemporal(output + i + 24, Avx.Multiply(x3, PadeSigmoid.Sigmoid8(arg3)));
                }

                int simd8 = i + ((length - i) & ~7);
                for (; i < simd8; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    var arg = Avx.Multiply(vScale, Fma.MultiplyAdd(vCoeff, Avx.Multiply(Avx.Multiply(x, x), x), x));
                    Avx.StoreAlignedNonTemporal(output + i, Avx.Multiply(x, PadeSigmoid.Sigmoid8(arg)));
                }

                Sse2.MemoryFence();

                for (; i < length; i++)
                {
                    float x = input[i];
                    float arg = GeluTanhScale * (x + GeluCubicCoeff * x * x * x);
                    output[i] = x * PadeSigmoid.Sigmoid(arg);
                }
                return;
            }
#endif
            FusedGELUUnsafe(input, output, length);
        }

        /// <summary>
        /// Non-temporal streaming Fused Swish/SiLU for large (&gt;L3) arrays.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe void FusedSwishNonTemporalUnsafe([ReadOnlyOperand] float* input, float* output, int length)
        {
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && Sse2.IsSupported && length >= 64 && (((nuint)output) & 3) == 0)
            {
                int i = 0;
                while (i < length && (((nuint)(output + i)) & 31) != 0)
                {
                    float x = input[i];
                    output[i] = (x >= -SwishPadeCutoff && x <= SwishPadeCutoff) ? x * PadeSigmoid.Sigmoid(x) : ScalarSwishExact(x);
                    i++;
                }

                var vAbsMask = Vector256.Create(0x7FFFFFFF).AsSingle();
                var vLimit = Vector256.Create(SwishPadeCutoff);

                int simd32 = i + ((length - i) & ~31);
                for (; i < simd32; i += 32)
                {
                    var x0 = Avx.LoadVector256(input + i);
                    var x1 = Avx.LoadVector256(input + i + 8);
                    var x2 = Avx.LoadVector256(input + i + 16);
                    var x3 = Avx.LoadVector256(input + i + 24);

                    var oob0 = Avx.Compare(Avx.And(x0, vAbsMask), vLimit, FloatComparisonMode.UnorderedNotLessThanOrEqualNonSignaling);
                    var oob1 = Avx.Compare(Avx.And(x1, vAbsMask), vLimit, FloatComparisonMode.UnorderedNotLessThanOrEqualNonSignaling);
                    var oob2 = Avx.Compare(Avx.And(x2, vAbsMask), vLimit, FloatComparisonMode.UnorderedNotLessThanOrEqualNonSignaling);
                    var oob3 = Avx.Compare(Avx.And(x3, vAbsMask), vLimit, FloatComparisonMode.UnorderedNotLessThanOrEqualNonSignaling);

                    Avx.StoreAlignedNonTemporal(output + i, Avx.Multiply(x0, PadeSigmoid.Sigmoid8(x0)));
                    Avx.StoreAlignedNonTemporal(output + i + 8, Avx.Multiply(x1, PadeSigmoid.Sigmoid8(x1)));
                    Avx.StoreAlignedNonTemporal(output + i + 16, Avx.Multiply(x2, PadeSigmoid.Sigmoid8(x2)));
                    Avx.StoreAlignedNonTemporal(output + i + 24, Avx.Multiply(x3, PadeSigmoid.Sigmoid8(x3)));

                    int m0 = Avx.MoveMask(oob0);
                    int m1 = Avx.MoveMask(oob1);
                    int m2 = Avx.MoveMask(oob2);
                    int m3 = Avx.MoveMask(oob3);
                    if ((m0 | m1 | m2 | m3) != 0)
                    {
                        for (int k = 0; k < 8; k++)
                        {
                            if ((m0 & (1 << k)) != 0) output[i + k] = ScalarSwishExact(x0.GetElement(k));
                            if ((m1 & (1 << k)) != 0) output[i + 8 + k] = ScalarSwishExact(x1.GetElement(k));
                            if ((m2 & (1 << k)) != 0) output[i + 16 + k] = ScalarSwishExact(x2.GetElement(k));
                            if ((m3 & (1 << k)) != 0) output[i + 24 + k] = ScalarSwishExact(x3.GetElement(k));
                        }
                    }
                }

                int simd8 = i + ((length - i) & ~7);
                for (; i < simd8; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    var oob = Avx.Compare(Avx.And(x, vAbsMask), vLimit, FloatComparisonMode.UnorderedNotLessThanOrEqualNonSignaling);
                    Avx.StoreAlignedNonTemporal(output + i, Avx.Multiply(x, PadeSigmoid.Sigmoid8(x)));
                    int m = Avx.MoveMask(oob);
                    if (m != 0)
                    {
                        for (int k = 0; k < 8; k++)
                            if ((m & (1 << k)) != 0) output[i + k] = ScalarSwishExact(x.GetElement(k));
                    }
                }

                Sse2.MemoryFence();

                for (; i < length; i++)
                {
                    float x = input[i];
                    output[i] = (x >= -SwishPadeCutoff && x <= SwishPadeCutoff) ? x * PadeSigmoid.Sigmoid(x) : ScalarSwishExact(x);
                }
                return;
            }
#endif
            FusedSwishUnsafe(input, output, length);
        }

        /// <summary>
        /// Non-temporal streaming Sigmoid for large (&gt;L3) arrays.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe void SigmoidNonTemporalUnsafe([ReadOnlyOperand] float* input, float* output, int length)
        {
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && Sse2.IsSupported && length >= 64 && (((nuint)output) & 3) == 0)
            {
                int i = 0;
                while (i < length && (((nuint)(output + i)) & 31) != 0)
                {
                    output[i] = 1.0f / (1.0f + MathF.Exp(-input[i]));
                    i++;
                }

                int simd32 = i + ((length - i) & ~31);
                for (; i < simd32; i += 32)
                {
                    Avx.StoreAlignedNonTemporal(output + i, FastSigmoid256(Avx.LoadVector256(input + i)));
                    Avx.StoreAlignedNonTemporal(output + i + 8, FastSigmoid256(Avx.LoadVector256(input + i + 8)));
                    Avx.StoreAlignedNonTemporal(output + i + 16, FastSigmoid256(Avx.LoadVector256(input + i + 16)));
                    Avx.StoreAlignedNonTemporal(output + i + 24, FastSigmoid256(Avx.LoadVector256(input + i + 24)));
                }

                int simd8 = i + ((length - i) & ~7);
                for (; i < simd8; i += 8)
                {
                    Avx.StoreAlignedNonTemporal(output + i, FastSigmoid256(Avx.LoadVector256(input + i)));
                }

                Sse2.MemoryFence();

                for (; i < length; i++)
                {
                    output[i] = 1.0f / (1.0f + MathF.Exp(-input[i]));
                }
                return;
            }
#endif
            SigmoidUnsafe(input, output, length);
        }

        /// <summary>
        /// Non-temporal streaming Tanh for large (&gt;L3) arrays.
        /// Uses the exact same <see cref="AccurateTanh256"/> math as <see cref="TanhUnsafe(float*, float*, int)"/>.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe void TanhNonTemporalUnsafe(float* input, float* output, int length)
        {
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && Sse2.IsSupported && length >= 64 && (((nuint)output) & 3) == 0)
            {
                int i = 0;
                while (i < length && (((nuint)(output + i)) & 31) != 0)
                {
                    output[i] = MathF.Tanh(input[i]);
                    i++;
                }

                int simd32 = i + ((length - i) & ~31);
                for (; i < simd32; i += 32)
                {
                    Avx.StoreAlignedNonTemporal(output + i, AccurateTanh256(Avx.LoadVector256(input + i)));
                    Avx.StoreAlignedNonTemporal(output + i + 8, AccurateTanh256(Avx.LoadVector256(input + i + 8)));
                    Avx.StoreAlignedNonTemporal(output + i + 16, AccurateTanh256(Avx.LoadVector256(input + i + 16)));
                    Avx.StoreAlignedNonTemporal(output + i + 24, AccurateTanh256(Avx.LoadVector256(input + i + 24)));
                }

                int simd8 = i + ((length - i) & ~7);
                for (; i < simd8; i += 8)
                {
                    Avx.StoreAlignedNonTemporal(output + i, AccurateTanh256(Avx.LoadVector256(input + i)));
                }

                Sse2.MemoryFence();

                for (; i < length; i++)
                {
                    output[i] = MathF.Tanh(input[i]);
                }
                return;
            }
#endif
            TanhUnsafe(input, output, length);
        }
    }
}
