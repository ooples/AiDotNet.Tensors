using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Helpers;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;
#if !NET5_0_OR_GREATER
// audit-2026-05 phase 5 §E/§D: BCL Vector<T> backward-pass + rounding SIMD on net471.
using System.Numerics;
#endif
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
#endif
namespace AiDotNet.Tensors.Engines.Simd
{
    /// <summary>
    /// SIMD-optimized kernels for common operations.
    /// Provides hardware-accelerated implementations using AVX/SSE and ARM NEON.
    /// Falls back to scalar operations when intrinsics are unavailable.
    /// </summary>
    public static class SimdKernels
    {
        [MethodImpl(HotInline)]
        public static void VectorAdd(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> result)
        {
            if (a.Length != b.Length || a.Length != result.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            int length = result.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 32)
            {
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    WriteVector256(result, i, Avx.Add(ReadVector256(a, i), ReadVector256(b, i)));
                    WriteVector256(result, i + 8, Avx.Add(ReadVector256(a, i + 8), ReadVector256(b, i + 8)));
                    WriteVector256(result, i + 16, Avx.Add(ReadVector256(a, i + 16), ReadVector256(b, i + 16)));
                    WriteVector256(result, i + 24, Avx.Add(ReadVector256(a, i + 24), ReadVector256(b, i + 24)));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    WriteVector256(result, i, Avx.Add(ReadVector256(a, i), ReadVector256(b, i)));
                }
            }
            else if (Sse.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    WriteVector128(result, i, Sse.Add(ReadVector128(a, i), ReadVector128(b, i)));
                }
            }
            else if (AdvSimd.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    WriteVector128(result, i, AdvSimd.Add(ReadVector128(a, i), ReadVector128(b, i)));
                }
            }

            for (; i < length; i++)
            {
                result[i] = a[i] + b[i];
            }
#else
            // audit-2026-05 phase 5 foundation: route net471 through the BCL Vector<T> bridge instead
            // of a per-element scalar loop. RyuJIT auto-vectorizes Vector<float> to AVX2 (8 lanes) /
            // SSE2 (4 lanes) at the host CPU's native width. See
            // docs/internal/audit-2026-05-phase5-net471-simd.md for the migration plan.
            SystemNumericsVectorBridge.VectorAdd(a, b, result);
#endif
        }

        /// <summary>
        /// Pointer-based VectorAdd — zero bounds-checking overhead for hot paths.
        /// Caller must ensure pointers are valid and length is correct.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void VectorAddUnsafe([ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* result, int length)
        {
            int i = 0;
#if NET8_0_OR_GREATER
            if (Avx512F.IsSupported && length >= 64)
            {
                int simdLength = length & ~63;
                for (; i < simdLength; i += 64)
                {
                    Avx512F.Store(result + i, Avx512F.Add(Avx512F.LoadVector512(a + i), Avx512F.LoadVector512(b + i)));
                    Avx512F.Store(result + i + 16, Avx512F.Add(Avx512F.LoadVector512(a + i + 16), Avx512F.LoadVector512(b + i + 16)));
                    Avx512F.Store(result + i + 32, Avx512F.Add(Avx512F.LoadVector512(a + i + 32), Avx512F.LoadVector512(b + i + 32)));
                    Avx512F.Store(result + i + 48, Avx512F.Add(Avx512F.LoadVector512(a + i + 48), Avx512F.LoadVector512(b + i + 48)));
                }
            }
            if (Avx512F.IsSupported && length - i >= 16)
            {
                int simdLength = i + ((length - i) & ~15);
                for (; i < simdLength; i += 16)
                {
                    Avx512F.Store(result + i, Avx512F.Add(Avx512F.LoadVector512(a + i), Avx512F.LoadVector512(b + i)));
                }
            }
#endif
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length - i >= 32)
            {
                int simdLength = i + ((length - i) & ~31);
                const int prefetchDist = 256 / sizeof(float);
                for (; i < simdLength; i += 32)
                {
                    if (Sse.IsSupported && i + prefetchDist < length)
                    {
                        Sse.Prefetch0(a + i + prefetchDist);
                        Sse.Prefetch0(b + i + prefetchDist);
                    }
                    Avx.Store(result + i, Avx.Add(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                    Avx.Store(result + i + 8, Avx.Add(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8)));
                    Avx.Store(result + i + 16, Avx.Add(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16)));
                    Avx.Store(result + i + 24, Avx.Add(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24)));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    Avx.Store(result + i, Avx.Add(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                }
            }
#endif
            for (; i < length; i++)
            {
                result[i] = a[i] + b[i];
            }
        }

        /// <summary>
        /// Pointer-based VectorMultiply — zero bounds-checking overhead for hot paths.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void VectorMultiplyUnsafe([ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* result, int length)
        {
            int i = 0;
#if NET8_0_OR_GREATER
            if (Avx512F.IsSupported && length >= 64)
            {
                int simdLength = length & ~63;
                for (; i < simdLength; i += 64)
                {
                    Avx512F.Store(result + i, Avx512F.Multiply(Avx512F.LoadVector512(a + i), Avx512F.LoadVector512(b + i)));
                    Avx512F.Store(result + i + 16, Avx512F.Multiply(Avx512F.LoadVector512(a + i + 16), Avx512F.LoadVector512(b + i + 16)));
                    Avx512F.Store(result + i + 32, Avx512F.Multiply(Avx512F.LoadVector512(a + i + 32), Avx512F.LoadVector512(b + i + 32)));
                    Avx512F.Store(result + i + 48, Avx512F.Multiply(Avx512F.LoadVector512(a + i + 48), Avx512F.LoadVector512(b + i + 48)));
                }
            }
            if (Avx512F.IsSupported && length - i >= 16)
            {
                int simdLength = i + ((length - i) & ~15);
                for (; i < simdLength; i += 16)
                {
                    Avx512F.Store(result + i, Avx512F.Multiply(Avx512F.LoadVector512(a + i), Avx512F.LoadVector512(b + i)));
                }
            }
#endif
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length - i >= 32)
            {
                const int prefetchDist = 256 / sizeof(float);
                int simdLength = i + ((length - i) & ~31);
                for (; i < simdLength; i += 32)
                {
                    if (Sse.IsSupported && i + prefetchDist < length)
                    {
                        Sse.Prefetch0(a + i + prefetchDist);
                        Sse.Prefetch0(b + i + prefetchDist);
                    }
                    Avx.Store(result + i, Avx.Multiply(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                    Avx.Store(result + i + 8, Avx.Multiply(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8)));
                    Avx.Store(result + i + 16, Avx.Multiply(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16)));
                    Avx.Store(result + i + 24, Avx.Multiply(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24)));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    Avx.Store(result + i, Avx.Multiply(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                }
            }
#endif
            for (; i < length; i++)
            {
                result[i] = a[i] * b[i];
            }
        }

        /// <summary>
        /// Element-wise max of two arrays using AVX Max intrinsic.
        /// </summary>
        /// <remarks>
        /// <para><b>AVX selection semantics (per Intel SDM MAXPS):</b> when either
        /// operand is NaN — or both are ±0 with any sign combination — the second
        /// operand (b) is written to the result. Otherwise the larger value wins.
        /// The scalar tail mirrors this behaviour so SIMD body and remainder
        /// produce identical results for the same input regardless of length.</para>
        /// <para>This matches PyTorch <c>torch.max</c> behaviour and is the industry
        /// standard for performance-critical SIMD paths. Use <c>MathF.Max</c>
        /// when IEEE 754 NaN propagation / signed-zero ordering is required.</para>
        /// </remarks>
        [MethodImpl(HotInline)]
        public static unsafe void VectorMaxUnsafe([ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* result, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    Avx.Store(result + i, Avx.Max(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                    Avx.Store(result + i + 8, Avx.Max(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8)));
                    Avx.Store(result + i + 16, Avx.Max(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16)));
                    Avx.Store(result + i + 24, Avx.Max(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24)));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                    Avx.Store(result + i, Avx.Max(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
            }
#endif
            // Scalar tail mirrors AVX's NaN AND signed-zero semantics — Avx.Max
            // returns the SECOND operand both when either input is NaN AND when
            // both are ±0 with any sign combination (Intel SDM MAXPS). MathF.Max
            // propagates NaN per IEEE 754 and orders -0 < +0 per IEEE 754:2019,
            // so using it directly would make the kernel produce length-dependent
            // results for (NaN, _), (_, NaN), and (+0, -0)-style inputs (SIMD body
            // picks b[i], scalar tail returns the IEEE 754-preferred value instead).
            for (; i < length; i++)
            {
                float ai = a[i], bi = b[i];
                bool useB = float.IsNaN(ai) || float.IsNaN(bi) || (ai == 0f && bi == 0f);
                result[i] = useB ? bi : MathF.Max(ai, bi);
            }
        }

        /// <summary>
        /// Element-wise max of two double arrays using AVX Max intrinsic (Vector256, 4 lanes).
        /// Same NaN semantics as the float overload — hardware-defined (Avx.Max returns non-NaN
        /// operand on collision). PyTorch parity, not IEEE 754.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void VectorMaxUnsafe([ReadOnlyOperand] double* a, [ReadOnlyOperand] double* b, double* result, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 16)
            {
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    Avx.Store(result + i, Avx.Max(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                    Avx.Store(result + i + 4, Avx.Max(Avx.LoadVector256(a + i + 4), Avx.LoadVector256(b + i + 4)));
                    Avx.Store(result + i + 8, Avx.Max(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8)));
                    Avx.Store(result + i + 12, Avx.Max(Avx.LoadVector256(a + i + 12), Avx.LoadVector256(b + i + 12)));
                }
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                    Avx.Store(result + i, Avx.Max(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
            }
#endif
            // Scalar tail mirrors AVX's NaN AND signed-zero semantics — see float overload above.
            for (; i < length; i++)
            {
                double ai = a[i], bi = b[i];
                bool useB = double.IsNaN(ai) || double.IsNaN(bi) || (ai == 0.0 && bi == 0.0);
                result[i] = useB ? bi : Math.Max(ai, bi);
            }
        }

        /// <summary>
        /// Element-wise min of two float arrays using AVX Min intrinsic (Vector256, 8 lanes).
        /// Same hardware NaN + signed-zero semantics as
        /// <see cref="VectorMaxUnsafe(float*, float*, float*, int)"/>: the second
        /// operand wins on either NaN-present or both-zero inputs.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void VectorMinUnsafe([ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* result, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    Avx.Store(result + i, Avx.Min(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                    Avx.Store(result + i + 8, Avx.Min(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8)));
                    Avx.Store(result + i + 16, Avx.Min(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16)));
                    Avx.Store(result + i + 24, Avx.Min(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24)));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                    Avx.Store(result + i, Avx.Min(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
            }
#endif
            // Scalar tail mirrors AVX's NaN + signed-zero semantics — see VectorMaxUnsafe(float*) above.
            for (; i < length; i++)
            {
                float ai = a[i], bi = b[i];
                bool useB = float.IsNaN(ai) || float.IsNaN(bi) || (ai == 0f && bi == 0f);
                result[i] = useB ? bi : MathF.Min(ai, bi);
            }
        }

        /// <summary>
        /// Element-wise min of two double arrays using AVX Min intrinsic (Vector256, 4 lanes).
        /// Same hardware NaN + signed-zero semantics as the float Max/Min overloads.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void VectorMinUnsafe([ReadOnlyOperand] double* a, [ReadOnlyOperand] double* b, double* result, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 16)
            {
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    Avx.Store(result + i, Avx.Min(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                    Avx.Store(result + i + 4, Avx.Min(Avx.LoadVector256(a + i + 4), Avx.LoadVector256(b + i + 4)));
                    Avx.Store(result + i + 8, Avx.Min(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8)));
                    Avx.Store(result + i + 12, Avx.Min(Avx.LoadVector256(a + i + 12), Avx.LoadVector256(b + i + 12)));
                }
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                    Avx.Store(result + i, Avx.Min(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
            }
#endif
            // Scalar tail mirrors AVX's NaN + signed-zero semantics — see VectorMaxUnsafe(float*) above.
            for (; i < length; i++)
            {
                double ai = a[i], bi = b[i];
                bool useB = double.IsNaN(ai) || double.IsNaN(bi) || (ai == 0.0 && bi == 0.0);
                result[i] = useB ? bi : Math.Min(ai, bi);
            }
        }

        /// <summary>
        /// Pointer-based VectorSubtract — zero bounds-checking overhead for hot paths.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void VectorSubtractUnsafe([ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* result, int length)
        {
            int i = 0;
#if NET8_0_OR_GREATER
            if (Avx512F.IsSupported && length >= 64)
            {
                int simdLength = length & ~63;
                for (; i < simdLength; i += 64)
                {
                    Avx512F.Store(result + i, Avx512F.Subtract(Avx512F.LoadVector512(a + i), Avx512F.LoadVector512(b + i)));
                    Avx512F.Store(result + i + 16, Avx512F.Subtract(Avx512F.LoadVector512(a + i + 16), Avx512F.LoadVector512(b + i + 16)));
                    Avx512F.Store(result + i + 32, Avx512F.Subtract(Avx512F.LoadVector512(a + i + 32), Avx512F.LoadVector512(b + i + 32)));
                    Avx512F.Store(result + i + 48, Avx512F.Subtract(Avx512F.LoadVector512(a + i + 48), Avx512F.LoadVector512(b + i + 48)));
                }
            }
            if (Avx512F.IsSupported && length - i >= 16)
            {
                int simdLength = i + ((length - i) & ~15);
                for (; i < simdLength; i += 16)
                {
                    Avx512F.Store(result + i, Avx512F.Subtract(Avx512F.LoadVector512(a + i), Avx512F.LoadVector512(b + i)));
                }
            }
#endif
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length - i >= 32)
            {
                const int prefetchDist = 256 / sizeof(float);
                int simdLength = i + ((length - i) & ~31);
                for (; i < simdLength; i += 32)
                {
                    if (Sse.IsSupported && i + prefetchDist < length)
                    {
                        Sse.Prefetch0(a + i + prefetchDist);
                        Sse.Prefetch0(b + i + prefetchDist);
                    }
                    Avx.Store(result + i, Avx.Subtract(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                    Avx.Store(result + i + 8, Avx.Subtract(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8)));
                    Avx.Store(result + i + 16, Avx.Subtract(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16)));
                    Avx.Store(result + i + 24, Avx.Subtract(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24)));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    Avx.Store(result + i, Avx.Subtract(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                }
            }
#endif
            for (; i < length; i++)
            {
                result[i] = a[i] - b[i];
            }
        }

        // ReLU with the library's NaN contract (CpuFusedOperations' ReluNaNSafe*, the GPU kernels' relu_nan_safe, and
        // PyTorch): a NaN input stays NaN, a negative or -0 input becomes +0. max(x, +0) alone turns NaN into +0, since
        // MAXPS returns its second operand when either is NaN, so the NaN lanes are blended back.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static float ReluNaN(float x) => float.IsNaN(x) ? x : (x > 0 ? x : 0);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static double ReluNaN(double x) => double.IsNaN(x) ? x : (x > 0 ? x : 0);
#if NET5_0_OR_GREATER

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector256<float> ReluNaN256(Vector256<float> v)
            => Avx.BlendVariable(Avx.Max(v, Vector256<float>.Zero), v, Avx.Compare(v, v, FloatComparisonMode.UnorderedNonSignaling));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector256<double> ReluNaN256(Vector256<double> v)
            => Avx.BlendVariable(Avx.Max(v, Vector256<double>.Zero), v, Avx.Compare(v, v, FloatComparisonMode.UnorderedNonSignaling));
#endif
#if NET8_0_OR_GREATER

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector512<float> ReluNaN512(Vector512<float> v)
            => Vector512.ConditionalSelect(Vector512.Equals(v, v), Avx512F.Max(v, Vector512<float>.Zero), v);
#endif

        /// <summary>
        /// Pointer-based ReLU — zero bounds-checking overhead for hot paths.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void ReLUUnsafe([ReadOnlyOperand] float* input, float* output, int length)
        {
            int i = 0;
#if NET8_0_OR_GREATER
            if (Avx512F.IsSupported && length >= 64)
            {
                int simdLength = length & ~63;
                for (; i < simdLength; i += 64)
                {
                    Avx512F.Store(output + i, ReluNaN512(Avx512F.LoadVector512(input + i)));
                    Avx512F.Store(output + i + 16, ReluNaN512(Avx512F.LoadVector512(input + i + 16)));
                    Avx512F.Store(output + i + 32, ReluNaN512(Avx512F.LoadVector512(input + i + 32)));
                    Avx512F.Store(output + i + 48, ReluNaN512(Avx512F.LoadVector512(input + i + 48)));
                }
            }
            if (Avx512F.IsSupported && length - i >= 16)
            {
                int simdLength = i + ((length - i) & ~15);
                for (; i < simdLength; i += 16)
                {
                    Avx512F.Store(output + i, ReluNaN512(Avx512F.LoadVector512(input + i)));
                }
            }
#endif
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length - i >= 32)
            {
                int simdLength = i + ((length - i) & ~31);
                for (; i < simdLength; i += 32)
                {
                    Avx.Store(output + i, ReluNaN256(Avx.LoadVector256(input + i)));
                    Avx.Store(output + i + 8, ReluNaN256(Avx.LoadVector256(input + i + 8)));
                    Avx.Store(output + i + 16, ReluNaN256(Avx.LoadVector256(input + i + 16)));
                    Avx.Store(output + i + 24, ReluNaN256(Avx.LoadVector256(input + i + 24)));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    Avx.Store(output + i, ReluNaN256(Avx.LoadVector256(input + i)));
                }
            }
#endif
            for (; i < length; i++)
            {
                output[i] = ReluNaN(input[i]);
            }
        }

        /// <summary>
        /// Double-precision ReLU — Vector256&lt;double&gt; max(0, x), 4×
        /// unrolled. Drop-in replacement on the float64 ReLU contract.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void ReLUUnsafe(double* input, double* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 16)
            {
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    Avx.Store(output + i,      ReluNaN256(Avx.LoadVector256(input + i)));
                    Avx.Store(output + i + 4,  ReluNaN256(Avx.LoadVector256(input + i + 4)));
                    Avx.Store(output + i + 8,  ReluNaN256(Avx.LoadVector256(input + i + 8)));
                    Avx.Store(output + i + 12, ReluNaN256(Avx.LoadVector256(input + i + 12)));
                }
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    Avx.Store(output + i, ReluNaN256(Avx.LoadVector256(input + i)));
                }
            }
#endif
            for (; i < length; i++)
            {
                output[i] = ReluNaN(input[i]);
            }
        }

        /// <summary>
        /// Pointer-based Sigmoid — zero bounds-checking overhead for hot paths.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void SigmoidUnsafe([ReadOnlyOperand] float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            // One kernel on every CPU vendor. An Intel-only table-driven path (chosen when the CPU
            // reported fast gathers) used to run here: accurate to ~2e-6, but numerically DIFFERENT
            // from this polynomial, so the same model trained differently on Intel and AMD. On
            // RepViT-SAM that difference alone decided whether ten AdamW steps landed inside or after
            // the first-step transient (loss 41 -> 2847 -> recovered only at step 14 on Intel; smooth
            // to 0.24 on AMD). Identical inputs now give identical sigmoid bits on either vendor.
            if (Avx2.IsSupported && Fma.IsSupported && length >= 32)
            {
                // 4x unrolled FastSigmoid256 (polynomial exp + divide).
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    Avx.Store(output + i, FastSigmoid256(Avx.LoadVector256(input + i)));
                    Avx.Store(output + i + 8, FastSigmoid256(Avx.LoadVector256(input + i + 8)));
                    Avx.Store(output + i + 16, FastSigmoid256(Avx.LoadVector256(input + i + 16)));
                    Avx.Store(output + i + 24, FastSigmoid256(Avx.LoadVector256(input + i + 24)));
                }
            }
            if (Avx2.IsSupported && Fma.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    Avx.Store(output + i, FastSigmoid256(Avx.LoadVector256(input + i)));
                }
            }
#endif
            for (; i < length; i++)
            {
                output[i] = 1.0f / (1.0f + MathF.Exp(-input[i]));
            }
        }

        /// <summary>
        /// Pointer-based VectorDivide — zero bounds-checking overhead for hot paths.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void VectorDivideUnsafe([ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* result, int length)
        {
            int i = 0;
#if NET8_0_OR_GREATER
            if (Avx512F.IsSupported && length >= 64)
            {
                int simdLength = length & ~63;
                for (; i < simdLength; i += 64)
                {
                    Avx512F.Store(result + i, Avx512F.Divide(Avx512F.LoadVector512(a + i), Avx512F.LoadVector512(b + i)));
                    Avx512F.Store(result + i + 16, Avx512F.Divide(Avx512F.LoadVector512(a + i + 16), Avx512F.LoadVector512(b + i + 16)));
                    Avx512F.Store(result + i + 32, Avx512F.Divide(Avx512F.LoadVector512(a + i + 32), Avx512F.LoadVector512(b + i + 32)));
                    Avx512F.Store(result + i + 48, Avx512F.Divide(Avx512F.LoadVector512(a + i + 48), Avx512F.LoadVector512(b + i + 48)));
                }
            }
            if (Avx512F.IsSupported && length - i >= 16)
            {
                int simdLength = i + ((length - i) & ~15);
                for (; i < simdLength; i += 16)
                {
                    Avx512F.Store(result + i, Avx512F.Divide(Avx512F.LoadVector512(a + i), Avx512F.LoadVector512(b + i)));
                }
            }
#endif
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length - i >= 32)
            {
                int simdLength = i + ((length - i) & ~31);
                for (; i < simdLength; i += 32)
                {
                    Avx.Store(result + i, Avx.Divide(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                    Avx.Store(result + i + 8, Avx.Divide(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8)));
                    Avx.Store(result + i + 16, Avx.Divide(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16)));
                    Avx.Store(result + i + 24, Avx.Divide(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24)));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    Avx.Store(result + i, Avx.Divide(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                }
            }
#endif
            for (; i < length; i++)
            {
                result[i] = a[i] / b[i];
            }
        }

        /// <summary>
        /// Pointer-based Exp: the Estrin polynomial (FastExp256) on every CPU.
        /// </summary>
        /// <remarks>
        /// One kernel for every vendor. Intel CPUs used to take the 256-entry HerumiExp256 table exp (fast gather)
        /// while AMD took this polynomial. Both are accurate, but they round differently, and Adam amplifies that into
        /// a different training trajectory: SegNeXt's train/test-gap invariant failed only on Intel runners with AVX-512
        /// (8573C, 8370C) and passed with the table path forced off, as RepViTSAM did over the table sigmoid (#1069).
        /// A model's result must not depend on who made the CPU.
        /// </remarks>
        [MethodImpl(HotInline)]
        public static unsafe void ExpUnsafe(float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 32)
            {
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    Avx.Store(output + i, FastExp256(Avx.LoadVector256(input + i)));
                    Avx.Store(output + i + 8, FastExp256(Avx.LoadVector256(input + i + 8)));
                    Avx.Store(output + i + 16, FastExp256(Avx.LoadVector256(input + i + 16)));
                    Avx.Store(output + i + 24, FastExp256(Avx.LoadVector256(input + i + 24)));
                }
            }
            if (Avx2.IsSupported && Fma.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    Avx.Store(output + i, FastExp256(Avx.LoadVector256(input + i)));
                }
            }
#endif
            for (; i < length; i++)
            {
                output[i] = MathF.Exp(input[i]);
            }
        }

        /// <summary>
        /// Pointer-based Log via FastLog256.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void LogUnsafe(float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 32)
            {
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    Avx.Store(output + i, FastLog256(Avx.LoadVector256(input + i)));
                    Avx.Store(output + i + 8, FastLog256(Avx.LoadVector256(input + i + 8)));
                    Avx.Store(output + i + 16, FastLog256(Avx.LoadVector256(input + i + 16)));
                    Avx.Store(output + i + 24, FastLog256(Avx.LoadVector256(input + i + 24)));
                }
            }
            if (Avx2.IsSupported && Fma.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    Avx.Store(output + i, FastLog256(Avx.LoadVector256(input + i)));
                }
            }
#endif
            for (; i < length; i++)
            {
                output[i] = MathF.Log(input[i]);
            }
        }

        /// <summary>
        /// Pointer-based Sqrt — 4x unrolled AVX with zero bounds-checking.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void SqrtUnsafe(float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    Avx.Store(output + i, Avx.Sqrt(Avx.LoadVector256(input + i)));
                    Avx.Store(output + i + 8, Avx.Sqrt(Avx.LoadVector256(input + i + 8)));
                    Avx.Store(output + i + 16, Avx.Sqrt(Avx.LoadVector256(input + i + 16)));
                    Avx.Store(output + i + 24, Avx.Sqrt(Avx.LoadVector256(input + i + 24)));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    Avx.Store(output + i, Avx.Sqrt(Avx.LoadVector256(input + i)));
                }
            }
#endif
            for (; i < length; i++)
            {
                output[i] = MathF.Sqrt(input[i]);
            }
        }

        /// <summary>
        /// Pointer-based Abs — 4x unrolled AVX AND with sign mask, zero bounds-checking.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void AbsUnsafe(float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                var signMask = Vector256.Create(0x7FFFFFFF).AsSingle();
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    Avx.Store(output + i, Avx.And(Avx.LoadVector256(input + i), signMask));
                    Avx.Store(output + i + 8, Avx.And(Avx.LoadVector256(input + i + 8), signMask));
                    Avx.Store(output + i + 16, Avx.And(Avx.LoadVector256(input + i + 16), signMask));
                    Avx.Store(output + i + 24, Avx.And(Avx.LoadVector256(input + i + 24), signMask));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                var signMask = Vector256.Create(0x7FFFFFFF).AsSingle();
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    Avx.Store(output + i, Avx.And(Avx.LoadVector256(input + i), signMask));
                }
            }
#endif
            for (; i < length; i++)
            {
                output[i] = Math.Abs(input[i]);
            }
        }

        /// <summary>
        /// Double-precision Abs using AVX2 sign-bit mask. 4× unrolled to
        /// hit AVX2 throughput at memory bandwidth on Zen 3 / Skylake-X.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void AbsUnsafe(double* input, double* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 16)
            {
                // Mask out the sign bit (bit 63 of an IEEE-754 double).
                var signMask = Vector256.Create(0x7FFFFFFFFFFFFFFFL).AsDouble();
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    Avx.Store(output + i,      Avx.And(Avx.LoadVector256(input + i),      signMask));
                    Avx.Store(output + i + 4,  Avx.And(Avx.LoadVector256(input + i + 4),  signMask));
                    Avx.Store(output + i + 8,  Avx.And(Avx.LoadVector256(input + i + 8),  signMask));
                    Avx.Store(output + i + 12, Avx.And(Avx.LoadVector256(input + i + 12), signMask));
                }
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                var signMask = Vector256.Create(0x7FFFFFFFFFFFFFFFL).AsDouble();
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    Avx.Store(output + i, Avx.And(Avx.LoadVector256(input + i), signMask));
                }
            }
#endif
            for (; i < length; i++)
            {
                output[i] = Math.Abs(input[i]);
            }
        }

        /// <summary>
        /// Pointer-based Negate — zero bounds-checking.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void NegateUnsafe(float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                var zero = Vector256<float>.Zero;
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    Avx.Store(output + i, Avx.Subtract(zero, Avx.LoadVector256(input + i)));
                    Avx.Store(output + i + 8, Avx.Subtract(zero, Avx.LoadVector256(input + i + 8)));
                    Avx.Store(output + i + 16, Avx.Subtract(zero, Avx.LoadVector256(input + i + 16)));
                    Avx.Store(output + i + 24, Avx.Subtract(zero, Avx.LoadVector256(input + i + 24)));
                }
            }
            if (Avx.IsSupported && Avx2.IsSupported && Fma.IsSupported && length - i >= 8)
            {
                var zero = Vector256<float>.Zero;
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                    Avx.Store(output + i, Avx.Subtract(zero, Avx.LoadVector256(input + i)));
            }
#endif
            for (; i < length; i++)
                output[i] = -input[i];
        }

        /// <summary>
        /// SIMD Cosh: (exp(x) + exp(-x)) / 2 using FastExp256.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void CoshUnsafe([ReadOnlyOperand] float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && Avx2.IsSupported && Fma.IsSupported && length >= 8)
            {
                var zero = Vector256<float>.Zero;
                var half = Vector256.Create(0.5f);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    var expX = FastExp256(x);
                    var expNegX = FastExp256(Avx.Subtract(zero, x));
                    Avx.Store(output + i, Avx.Multiply(half, Avx.Add(expX, expNegX)));
                }
            }
#endif
            // Scalar tail (already correct via MathF.Cosh)
            for (; i < length; i++)
                output[i] = MathF.Cosh(input[i]);

            // FastExp256 saturates at ~88.7 — correct only SIMD-processed elements with extreme values.
            // Scalar tail above already used MathF.Cosh, so only fix [0..simdEnd).
            int simdEnd = i; // i is now past the SIMD range
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && Avx2.IsSupported && Fma.IsSupported)
            {
                simdEnd = length & ~7; // same simdLength as the SIMD loop above
                for (int j = 0; j < simdEnd; j++)
                {
                    if (input[j] > 88f || input[j] < -88f)
                        output[j] = MathF.Cosh(input[j]);
                }
            }
#endif
        }

        /// <summary>
        /// SIMD Sinh: (exp(x) - exp(-x)) / 2 using FastExp256.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void SinhUnsafe([ReadOnlyOperand] float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && Avx2.IsSupported && Fma.IsSupported && length >= 8)
            {
                var zero = Vector256<float>.Zero;
                var half = Vector256.Create(0.5f);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    var expX = FastExp256(x);
                    var expNegX = FastExp256(Avx.Subtract(zero, x));
                    Avx.Store(output + i, Avx.Multiply(half, Avx.Subtract(expX, expNegX)));
                }
            }
#endif
            for (; i < length; i++)
                output[i] = MathF.Sinh(input[i]);

#if NET5_0_OR_GREATER
            // FastExp256 saturates at ~88.7 — correct only SIMD-processed extreme values
            if (Avx.IsSupported)
            {
                int simdEnd = length & ~7;
                for (int j = 0; j < simdEnd; j++)
                {
                    if (input[j] > 88f || input[j] < -88f)
                        output[j] = MathF.Sinh(input[j]);
                }
            }
#endif
        }

        /// <summary>
        /// SIMD Clamp: min(max(x, lo), hi) using AVX.Max/Min. NaN propagates, as in torch.clamp: MAXPS/MINPS return
        /// their SECOND operand when either is NaN, so x goes second. With x first (as before) a NaN became lo in the
        /// vector body while the scalar tail kept it NaN, so the result depended on the element's position.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void ClampUnsafe([ReadOnlyOperand] float* input, float* output, int length, float lo, float hi)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                var vLo = Vector256.Create(lo);
                var vHi = Vector256.Create(hi);
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    Avx.Store(output + i, Avx.Min(vHi, Avx.Max(vLo, Avx.LoadVector256(input + i))));
                    Avx.Store(output + i + 8, Avx.Min(vHi, Avx.Max(vLo, Avx.LoadVector256(input + i + 8))));
                    Avx.Store(output + i + 16, Avx.Min(vHi, Avx.Max(vLo, Avx.LoadVector256(input + i + 16))));
                    Avx.Store(output + i + 24, Avx.Min(vHi, Avx.Max(vLo, Avx.LoadVector256(input + i + 24))));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                var vLo = Vector256.Create(lo);
                var vHi = Vector256.Create(hi);
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                    Avx.Store(output + i, Avx.Min(vHi, Avx.Max(vLo, Avx.LoadVector256(input + i))));
            }
#endif
            // The tail computes exactly what the vector body does: MAXPS(lo, x) is lo > x ? lo : x and MINPS(hi, c) is
            // hi < c ? hi : c. MathF.Max/Min order -0 below +0, so clamp(-0, 0, 0) gave +0 in the tail but -0 in the
            // body: the sign of a clamped zero depended on the element's position.
            for (; i < length; i++)
            {
                float x = input[i];
                float c = lo > x ? lo : x;
                output[i] = hi < c ? hi : c;
            }
        }

        /// <summary>
        /// Soft shrinkage in one pass: <c>x - clamp(x, -lambda, lambda)</c>, which is <c>x - lambda</c> above
        /// <c>lambda</c>, <c>x + lambda</c> below <c>-lambda</c> and exactly +0 between (PyTorch's softshrink). NaN stays NaN.
        /// </summary>
        public static unsafe void SoftShrinkUnsafe([ReadOnlyOperand] float* input, float* output, int length, float lambda)
        {
            float lo = -lambda, hi = lambda;
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 8)
            {
                var vLo = Vector256.Create(lo);
                var vHi = Vector256.Create(hi);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    Avx.Store(output + i, Avx.Subtract(x, Avx.Min(vHi, Avx.Max(vLo, x))));
                }
            }
#endif
            // The tail computes what the vector body does (MAXPS(lo, x) is lo > x ? lo : x, MINPS(hi, c) is hi < c ? hi : c),
            // so an element's result never depends on its position.
            for (; i < length; i++)
            {
                float x = input[i];
                float c = lo > x ? lo : x;
                output[i] = x - (hi < c ? hi : c);
            }
        }

        /// <summary>Soft shrinkage in one pass for doubles; see the float overload.</summary>
        public static unsafe void SoftShrinkUnsafe([ReadOnlyOperand] double* input, double* output, int length, double lambda)
        {
            double lo = -lambda, hi = lambda;
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 4)
            {
                var vLo = Vector256.Create(lo);
                var vHi = Vector256.Create(hi);
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var x = Avx.LoadVector256(input + i);
                    Avx.Store(output + i, Avx.Subtract(x, Avx.Min(vHi, Avx.Max(vLo, x))));
                }
            }
#endif
            for (; i < length; i++)
            {
                double x = input[i];
                double c = lo > x ? lo : x;
                output[i] = x - (hi < c ? hi : c);
            }
        }

        /// <summary>
        /// SIMD Round using AVX RoundToNearestInteger.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void RoundUnsafe([ReadOnlyOperand] float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    Avx.Store(output + i, Avx.RoundToNearestInteger(Avx.LoadVector256(input + i)));
                    Avx.Store(output + i + 8, Avx.RoundToNearestInteger(Avx.LoadVector256(input + i + 8)));
                    Avx.Store(output + i + 16, Avx.RoundToNearestInteger(Avx.LoadVector256(input + i + 16)));
                    Avx.Store(output + i + 24, Avx.RoundToNearestInteger(Avx.LoadVector256(input + i + 24)));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                    Avx.Store(output + i, Avx.RoundToNearestInteger(Avx.LoadVector256(input + i)));
            }
#endif
            for (; i < length; i++)
                output[i] = MathF.Round(input[i]);
        }

        /// <summary>
        /// SIMD Floor using AVX Floor.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void FloorUnsafe([ReadOnlyOperand] float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    Avx.Store(output + i, Avx.Floor(Avx.LoadVector256(input + i)));
                    Avx.Store(output + i + 8, Avx.Floor(Avx.LoadVector256(input + i + 8)));
                    Avx.Store(output + i + 16, Avx.Floor(Avx.LoadVector256(input + i + 16)));
                    Avx.Store(output + i + 24, Avx.Floor(Avx.LoadVector256(input + i + 24)));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                    Avx.Store(output + i, Avx.Floor(Avx.LoadVector256(input + i)));
            }
#else
            // net471 §D: no Vector<T>.Floor before .NET 7, so truncate-toward-zero
            // via int round-trip and correct: floor(x) = trunc(x) - (trunc(x) > x ? 1 : 0).
            // Only valid where |x| < 2^23 (floats represent every integer exactly
            // above that, so x is already its own floor — and that branch also
            // safely passes NaN/±Inf through unchanged, matching MathF.Floor).
            {
                int lanes = Vector<float>.Count;
                int simdLen = length - (length % lanes);
                if (simdLen > 0)
                {
                    var one = Vector<float>.One;
                    var pow2_23 = new Vector<float>(8388608f);
                    var zero = Vector<float>.Zero;
                    var inV = MemoryMarshal.Cast<float, Vector<float>>(new ReadOnlySpan<float>(input, simdLen));
                    var outV = MemoryMarshal.Cast<float, Vector<float>>(new Span<float>(output, simdLen));
                    for (int v = 0; v < inV.Length; v++)
                    {
                        var x = inV[v];
                        var trunc = Vector.ConvertToSingle(Vector.ConvertToInt32(x));
                        var floorTrick = Vector.ConditionalSelect(Vector.GreaterThan(trunc, x), trunc - one, trunc);
                        var result = Vector.ConditionalSelect(Vector.LessThan(Vector.Abs(x), pow2_23), floorTrick, x);
                        // Preserve signed zero: the int round-trip collapses -0.0 to +0.0,
                        // but MathF.Floor returns the SAME ±0.0 only when x is itself ±0.0
                        // (MathF.Floor(-0.0f) = -0.0f). A nonzero x already rounds with the
                        // correct sign, so pass only the raw ±0.0 input straight through.
                        outV[v] = Vector.ConditionalSelect(Vector.Equals(x, zero), x, result);
                    }
                    i = simdLen;
                }
            }
#endif
            for (; i < length; i++)
                output[i] = MathF.Floor(input[i]);
        }

        /// <summary>
        /// SIMD Ceiling using AVX Ceiling.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void CeilingUnsafe([ReadOnlyOperand] float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    Avx.Store(output + i, Avx.Ceiling(Avx.LoadVector256(input + i)));
                    Avx.Store(output + i + 8, Avx.Ceiling(Avx.LoadVector256(input + i + 8)));
                    Avx.Store(output + i + 16, Avx.Ceiling(Avx.LoadVector256(input + i + 16)));
                    Avx.Store(output + i + 24, Avx.Ceiling(Avx.LoadVector256(input + i + 24)));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                    Avx.Store(output + i, Avx.Ceiling(Avx.LoadVector256(input + i)));
            }
#else
            // net471 §D: ceil(x) = trunc(x) + (trunc(x) < x ? 1 : 0); same |x| < 2^23
            // guard as Floor above (passes NaN/±Inf through unchanged).
            {
                int lanes = Vector<float>.Count;
                int simdLen = length - (length % lanes);
                if (simdLen > 0)
                {
                    var one = Vector<float>.One;
                    var pow2_23 = new Vector<float>(8388608f);
                    var zero = Vector<float>.Zero;
                    var inV = MemoryMarshal.Cast<float, Vector<float>>(new ReadOnlySpan<float>(input, simdLen));
                    var outV = MemoryMarshal.Cast<float, Vector<float>>(new Span<float>(output, simdLen));
                    for (int v = 0; v < inV.Length; v++)
                    {
                        var x = inV[v];
                        var trunc = Vector.ConvertToSingle(Vector.ConvertToInt32(x));
                        var ceilTrick = Vector.ConditionalSelect(Vector.LessThan(trunc, x), trunc + one, trunc);
                        var result = Vector.ConditionalSelect(Vector.LessThan(Vector.Abs(x), pow2_23), ceilTrick, x);
                        // Preserve signed zero: MathF.Ceiling returns ±0.0 only when x is
                        // itself ±0.0 (MathF.Ceiling(-0.0f) = -0.0f) — NOT for x in (-1,0),
                        // where MathF.Ceiling(-0.3f) = +0.0f. The int round-trip already
                        // yields +0.0 for the (-1,0) case, so pass only the raw ±0.0 input
                        // straight through to keep its sign.
                        outV[v] = Vector.ConditionalSelect(Vector.Equals(x, zero), x, result);
                    }
                    i = simdLen;
                }
            }
#endif
            for (; i < length; i++)
                output[i] = MathF.Ceiling(input[i]);
        }

        /// <summary>
        /// SIMD Round (double) using AVX RoundToNearestInteger on 4-lane Vector256.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void RoundUnsafe([ReadOnlyOperand] double* input, double* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 16)
            {
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    Avx.Store(output + i, Avx.RoundToNearestInteger(Avx.LoadVector256(input + i)));
                    Avx.Store(output + i + 4, Avx.RoundToNearestInteger(Avx.LoadVector256(input + i + 4)));
                    Avx.Store(output + i + 8, Avx.RoundToNearestInteger(Avx.LoadVector256(input + i + 8)));
                    Avx.Store(output + i + 12, Avx.RoundToNearestInteger(Avx.LoadVector256(input + i + 12)));
                }
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                    Avx.Store(output + i, Avx.RoundToNearestInteger(Avx.LoadVector256(input + i)));
            }
#endif
            for (; i < length; i++)
                output[i] = Math.Round(input[i]);
        }

        /// <summary>
        /// SIMD Floor (double) using AVX Floor on 4-lane Vector256.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void FloorUnsafe([ReadOnlyOperand] double* input, double* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 16)
            {
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    Avx.Store(output + i, Avx.Floor(Avx.LoadVector256(input + i)));
                    Avx.Store(output + i + 4, Avx.Floor(Avx.LoadVector256(input + i + 4)));
                    Avx.Store(output + i + 8, Avx.Floor(Avx.LoadVector256(input + i + 8)));
                    Avx.Store(output + i + 12, Avx.Floor(Avx.LoadVector256(input + i + 12)));
                }
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                    Avx.Store(output + i, Avx.Floor(Avx.LoadVector256(input + i)));
            }
#else
            // net471 §D: floor(x) = trunc(x) - (trunc(x) > x ? 1 : 0); guarded to
            // |x| < 2^52 (above which doubles are integer-valued, so x is returned
            // directly — which also passes NaN/±Inf through to match Math.Floor).
            {
                int lanes = Vector<double>.Count;
                int simdLen = length - (length % lanes);
                if (simdLen > 0)
                {
                    var one = Vector<double>.One;
                    var pow2_52 = new Vector<double>(4503599627370496.0);
                    var zero = Vector<double>.Zero;
                    var inV = MemoryMarshal.Cast<double, Vector<double>>(new ReadOnlySpan<double>(input, simdLen));
                    var outV = MemoryMarshal.Cast<double, Vector<double>>(new Span<double>(output, simdLen));
                    for (int v = 0; v < inV.Length; v++)
                    {
                        var x = inV[v];
                        var trunc = Vector.ConvertToDouble(Vector.ConvertToInt64(x));
                        var floorTrick = Vector.ConditionalSelect(Vector.GreaterThan(trunc, x), trunc - one, trunc);
                        var result = Vector.ConditionalSelect(Vector.LessThan(Vector.Abs(x), pow2_52), floorTrick, x);
                        // Preserve signed zero: the int round-trip collapses -0.0 to +0.0,
                        // but Math.Floor returns the SAME ±0.0 only when x is itself ±0.0
                        // (Math.Floor(-0.0) = -0.0). Pass only the raw ±0.0 input through.
                        outV[v] = Vector.ConditionalSelect(Vector.Equals(x, zero), x, result);
                    }
                    i = simdLen;
                }
            }
#endif
            for (; i < length; i++)
                output[i] = Math.Floor(input[i]);
        }

        /// <summary>
        /// SIMD Ceiling (double) using AVX Ceiling on 4-lane Vector256.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void CeilingUnsafe([ReadOnlyOperand] double* input, double* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 16)
            {
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    Avx.Store(output + i, Avx.Ceiling(Avx.LoadVector256(input + i)));
                    Avx.Store(output + i + 4, Avx.Ceiling(Avx.LoadVector256(input + i + 4)));
                    Avx.Store(output + i + 8, Avx.Ceiling(Avx.LoadVector256(input + i + 8)));
                    Avx.Store(output + i + 12, Avx.Ceiling(Avx.LoadVector256(input + i + 12)));
                }
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                    Avx.Store(output + i, Avx.Ceiling(Avx.LoadVector256(input + i)));
            }
#else
            // net471 §D: ceil(x) = trunc(x) + (trunc(x) < x ? 1 : 0); |x| < 2^52 guard.
            {
                int lanes = Vector<double>.Count;
                int simdLen = length - (length % lanes);
                if (simdLen > 0)
                {
                    var one = Vector<double>.One;
                    var pow2_52 = new Vector<double>(4503599627370496.0);
                    var zero = Vector<double>.Zero;
                    var inV = MemoryMarshal.Cast<double, Vector<double>>(new ReadOnlySpan<double>(input, simdLen));
                    var outV = MemoryMarshal.Cast<double, Vector<double>>(new Span<double>(output, simdLen));
                    for (int v = 0; v < inV.Length; v++)
                    {
                        var x = inV[v];
                        var trunc = Vector.ConvertToDouble(Vector.ConvertToInt64(x));
                        var ceilTrick = Vector.ConditionalSelect(Vector.LessThan(trunc, x), trunc + one, trunc);
                        var result = Vector.ConditionalSelect(Vector.LessThan(Vector.Abs(x), pow2_52), ceilTrick, x);
                        // Preserve signed zero: Math.Ceiling returns ±0.0 only when x is
                        // itself ±0.0 (Math.Ceiling(-0.0) = -0.0) — NOT for x in (-1,0),
                        // where Math.Ceiling(-0.3) = +0.0 (which the int round-trip already
                        // yields). Pass only the raw ±0.0 input through to keep its sign.
                        outV[v] = Vector.ConditionalSelect(Vector.Equals(x, zero), x, result);
                    }
                    i = simdLen;
                }
            }
#endif
            for (; i < length; i++)
                output[i] = Math.Ceiling(input[i]);
        }

        /// <summary>
        /// SIMD Reciprocal: 1/x using AVX exact division (Avx.Divide).
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void ReciprocalUnsafe([ReadOnlyOperand] float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                var one = Vector256.Create(1.0f);
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    Avx.Store(output + i, Avx.Divide(one, Avx.LoadVector256(input + i)));
                    Avx.Store(output + i + 8, Avx.Divide(one, Avx.LoadVector256(input + i + 8)));
                    Avx.Store(output + i + 16, Avx.Divide(one, Avx.LoadVector256(input + i + 16)));
                    Avx.Store(output + i + 24, Avx.Divide(one, Avx.LoadVector256(input + i + 24)));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                var one = Vector256.Create(1.0f);
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                    Avx.Store(output + i, Avx.Divide(one, Avx.LoadVector256(input + i)));
            }
#endif
            for (; i < length; i++)
                output[i] = 1.0f / input[i];
        }

        /// <summary>
        /// SIMD HardSigmoid: clamp(x/6 + 0.5, 0, 1) using AVX.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void HardSigmoidUnsafe([ReadOnlyOperand] float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 8)
            {
                var inv6 = Vector256.Create(1.0f / 6.0f);
                var half = Vector256.Create(0.5f);
                var zero = Vector256<float>.Zero;
                var one = Vector256.Create(1.0f);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    var v = Avx.Add(Avx.Multiply(x, inv6), half);
                    Avx.Store(output + i, Avx.Min(one, Avx.Max(zero, v))); // v second: NaN propagates
                }
            }
#endif
            for (; i < length; i++)
                output[i] = MathF.Max(0f, MathF.Min(1f, input[i] / 6f + 0.5f));
        }

        /// <summary>
        /// SIMD ELU: x > 0 ? x : alpha * (exp(x) - 1) using AVX + FastExp256.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void ELUUnsafe([ReadOnlyOperand] float* input, float* output, int length, float alpha = 1.0f)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && Avx2.IsSupported && Fma.IsSupported && length >= 8)
            {
                var zero = Vector256<float>.Zero;
                var one = Vector256.Create(1.0f);
                var vAlpha = Vector256.Create(alpha);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    var expX = FastExp256(x);
                    var negPart = Avx.Multiply(vAlpha, Avx.Subtract(expX, one));
                    var mask = Avx.Compare(x, zero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    Avx.Store(output + i, Avx.BlendVariable(negPart, x, mask));
                }
            }
#endif
            for (; i < length; i++)
            {
                float x = input[i];
                output[i] = x >= 0f ? x : alpha * (MathF.Exp(x) - 1f);
            }
        }

        /// <summary>
        /// SIMD Sign: returns -1, 0, or 1 per element using AVX compare+blend.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void SignUnsafe([ReadOnlyOperand] float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 8)
            {
                var zero = Vector256<float>.Zero;
                var pos1 = Vector256.Create(1.0f);
                var neg1 = Vector256.Create(-1.0f);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var v = Avx.LoadVector256(input + i);
                    // sign = (v > 0) ? 1 : ((v < 0) ? -1 : 0)
                    var gtZero = Avx.Compare(v, zero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var ltZero = Avx.Compare(v, zero, FloatComparisonMode.OrderedLessThanSignaling);
                    var result = Avx.BlendVariable(zero, pos1, gtZero);
                    result = Avx.BlendVariable(result, neg1, ltZero);
                    Avx.Store(output + i, result);
                }
            }
#endif
            // The vector lanes' comparisons, not MathF.Sign: that throws on NaN, which the lanes map to 0.
            for (; i < length; i++)
            {
                // What the vector body computes: 1 above zero, -1 below, +0 otherwise. MathF.Sign threw on NaN, so a NaN
                // in the last (length % 8) elements threw where one in the body gave 0.
                float x = input[i];
                output[i] = x > 0f ? 1f : (x < 0f ? -1f : 0f);
            }
        }

        /// <summary>
        /// SIMD Softplus: log(1 + exp(x)) with numerical stability (x > 20 → x).
        /// Uses FastExp256 SIMD polynomial for the exp part.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void SoftplusUnsafe([ReadOnlyOperand] float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && Avx2.IsSupported && Fma.IsSupported && length >= 8)
            {
                var threshold = Vector256.Create(20.0f);
                var one = Vector256.Create(1.0f);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    // exp(x) via fast polynomial
                    var expX = FastExp256(x);
                    // log(1 + exp(x)) — use FastLog256 for consistency
                    var logTerm = FastLog256(Avx.Add(one, expX));
                    // For x > 20, softplus ≈ x (numerical stability)
                    var mask = Avx.Compare(x, threshold, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var result = Avx.BlendVariable(logTerm, x, mask);
                    Avx.Store(output + i, result);
                }
            }
#endif
            for (; i < length; i++)
            {
                float x = input[i];
                output[i] = x > 20f ? x : MathF.Log(1f + MathF.Exp(x));
            }
        }

        /// <summary>
        /// SIMD HardSwish: x * clamp(x+3, 0, 6) / 6 using AVX min/max/mul.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void HardSwishUnsafe([ReadOnlyOperand] float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                var three = Vector256.Create(3.0f);
                var zero = Vector256<float>.Zero;
                var six = Vector256.Create(6.0f);
                var inv6 = Vector256.Create(1.0f / 6.0f);
                // 4x unrolled for better ILP
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    var x0 = Avx.LoadVector256(input + i);
                    var x1 = Avx.LoadVector256(input + i + 8);
                    var x2 = Avx.LoadVector256(input + i + 16);
                    var x3 = Avx.LoadVector256(input + i + 24);
                    Avx.Store(output + i, Avx.Multiply(x0, Avx.Multiply(Avx.Min(Avx.Max(Avx.Add(x0, three), zero), six), inv6)));
                    Avx.Store(output + i + 8, Avx.Multiply(x1, Avx.Multiply(Avx.Min(Avx.Max(Avx.Add(x1, three), zero), six), inv6)));
                    Avx.Store(output + i + 16, Avx.Multiply(x2, Avx.Multiply(Avx.Min(Avx.Max(Avx.Add(x2, three), zero), six), inv6)));
                    Avx.Store(output + i + 24, Avx.Multiply(x3, Avx.Multiply(Avx.Min(Avx.Max(Avx.Add(x3, three), zero), six), inv6)));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                var three = Vector256.Create(3.0f);
                var zero = Vector256<float>.Zero;
                var six = Vector256.Create(6.0f);
                var inv6 = Vector256.Create(1.0f / 6.0f);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    Avx.Store(output + i, Avx.Multiply(x, Avx.Multiply(Avx.Min(Avx.Max(Avx.Add(x, three), zero), six), inv6)));
                }
            }
#endif
            for (; i < length; i++)
            {
                float x = input[i];
                float clip = MathF.Min(MathF.Max(x + 3f, 0f), 6f);
                // Scale the clip into [0, 1] before multiplying by x: x * 6 overflows for |x| near float.MaxValue.
                output[i] = x * (clip * (1f / 6f));
            }
        }

        /// <summary>
        /// SIMD SELU: scale * (x > 0 ? x : alpha * (exp(x) - 1)) using AVX + FastExp256.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void SELUUnsafe([ReadOnlyOperand] float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && Avx2.IsSupported && Fma.IsSupported && length >= 8)
            {
                var zero = Vector256<float>.Zero;
                var one = Vector256.Create(1.0f);
                var alpha = Vector256.Create(1.6732632423543772f);
                var scale = Vector256.Create(1.0507009873554805f);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    var expX = FastExp256(x);
                    var negPart = Avx.Multiply(alpha, Avx.Subtract(expX, one));
                    var mask = Avx.Compare(x, zero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var result = Avx.Multiply(scale, Avx.BlendVariable(negPart, x, mask));
                    Avx.Store(output + i, result);
                }
            }
#endif
            const float alphaS = 1.6732632423543772f;
            const float scaleS = 1.0507009873554805f;
            for (; i < length; i++)
            {
                float x = input[i];
                output[i] = x > 0 ? scaleS * x : scaleS * alphaS * (MathF.Exp(x) - 1f);
            }
        }

        /// <summary>
        /// <c>output[i] = input[i] * scale + bias</c> (one fused multiply-add per element). Used by the
        /// normalization layers after the per-group / per-row statistics are folded into one scale and bias.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe void AffineUnsafe([ReadOnlyOperand] float* input, float* output, int length, float scale, float bias)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Fma.IsSupported && length >= 8)
            {
                var vs = Vector256.Create(scale);
                var vb = Vector256.Create(bias);
                for (; i + 32 <= length; i += 32)
                {
                    Avx.Store(output + i, Fma.MultiplyAdd(Avx.LoadVector256(input + i), vs, vb));
                    Avx.Store(output + i + 8, Fma.MultiplyAdd(Avx.LoadVector256(input + i + 8), vs, vb));
                    Avx.Store(output + i + 16, Fma.MultiplyAdd(Avx.LoadVector256(input + i + 16), vs, vb));
                    Avx.Store(output + i + 24, Fma.MultiplyAdd(Avx.LoadVector256(input + i + 24), vs, vb));
                }
                for (; i + 8 <= length; i += 8)
                    Avx.Store(output + i, Fma.MultiplyAdd(Avx.LoadVector256(input + i), vs, vb));
            }
#endif
            for (; i < length; i++)
                output[i] = input[i] * scale + bias;
        }

        /// <summary>
        /// Pointer-based Tanh with zero bounds-checking.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void TanhUnsafe(float* input, float* output, int length)
        {
#if NET5_0_OR_GREATER
            // The former 2*FastSigmoid256(2*x)-1 path cancelled near zero and exceeded the
            // public parity contract by hundreds of ULP. AccurateTanh is a Cephes-style vector
            // tanh verified exhaustively over every finite float (AccurateTanhTests).
            if (AccurateTanh.IsSupported)
            {
                AccurateTanh.Tanh(input, output, length);
                return;
            }
#endif

            for (int i = 0; i < length; i++)
            {
                output[i] = MathF.Tanh(input[i]);
            }
        }

#if NET5_0_OR_GREATER
        /// <summary>
        /// tanh for 8 floats within a few ULP of <see cref="Math.Tanh(double)"/> (the op-parity budget is 16).
        /// Cephes tanhf: below |x| = 0.625 the odd polynomial x + x^3 P(x^2) has no cancellation; above it
        /// 1 - 2/(e^(2|x|) + 1) loses nothing because the result is at least 0.55, and |x| >= 10 rounds to +/-1.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static Vector256<float> AccurateTanh256(Vector256<float> x)
        {
            var signMask = Vector256.Create(-0.0f);
            var sign = Avx.And(x, signMask);
            var ax = Avx.AndNot(signMask, x);

            // |x| < 0.625: |x| + |x| * z * P(z), z = x^2 (Cephes tanhf coefficients), then the sign of x.
            // Evaluating on |x| keeps tanh(-0) = -0; the FMA on x itself rounded -0 to +0.
            var z = Avx.Multiply(x, x);
            var p = Fma.MultiplyAdd(Vector256.Create(-5.70498872745E-3f), z, Vector256.Create(2.06390887954E-2f));
            p = Fma.MultiplyAdd(p, z, Vector256.Create(-5.37397155531E-2f));
            p = Fma.MultiplyAdd(p, z, Vector256.Create(1.33314422036E-1f));
            p = Fma.MultiplyAdd(p, z, Vector256.Create(-3.33332819422E-1f));
            var small = Avx.Or(Fma.MultiplyAdd(Avx.Multiply(ax, z), p, ax), sign);

            // |x| >= 0.625: 1 - 2 / (exp(2|x|) + 1). Clamping at 10, where float tanh is exactly 1, keeps
            // tanh(9) = 0.99999994 exact and sends +/-infinity to +/-1.
            var t = Avx.Min(ax, Vector256.Create(10.0f));
            var e = AccurateExp256(Avx.Add(t, t));
            var large = Avx.Subtract(Vector256.Create(1.0f),
                Avx.Divide(Vector256.Create(2.0f), Avx.Add(e, Vector256.Create(1.0f))));
            large = Avx.Or(large, sign);

            var result = Avx.BlendVariable(large, small, Avx.CompareLessThan(ax, Vector256.Create(0.625f)));
            // NaN in, NaN out (Min above would have turned it into a finite value).
            return Avx.BlendVariable(result, x, Avx.CompareUnordered(x, x));
        }

        /// <summary>
        /// Mish for 8 floats: x * tanh(softplus(x)) = x * n / (n + 2), n = e^x (e^x + 2). The identity
        /// has no cancellation, so the error is the exp's plus a few roundings. x > 20 returns x (tanh of
        /// the softplus rounds to 1); x below -80 returns -0, where |mish| has underflowed (mish(-inf) = -0).
        /// </summary>
        [MethodImpl(HotInline)]
        internal static Vector256<float> AccurateMish256(Vector256<float> x)
        {
            var xc = Avx.Max(Avx.Min(x, Vector256.Create(AccurateExpMax)), Vector256.Create(AccurateExpMin));
            var e = AccurateExp256(xc);
            var n = Avx.Multiply(e, Avx.Add(e, Vector256.Create(2.0f)));
            var mish = Avx.Multiply(x, Avx.Divide(n, Avx.Add(n, Vector256.Create(2.0f))));
            var result = Avx.BlendVariable(mish, x, Avx.CompareGreaterThan(x, Vector256.Create(AccurateExpMax)));
            // Below -80, |mish| underflows to zero; x * n/(n+2) would give -infinity at x = -infinity.
            result = Avx.BlendVariable(result, Vector256.Create(-0.0f), Avx.CompareLessThan(x, Vector256.Create(AccurateExpMin)));
            return Avx.BlendVariable(result, x, Avx.CompareUnordered(x, x));
        }
        /// <summary>
        /// exp for 8 floats in [-80, 20] to about 1 ULP: Cephes expf (Cody-Waite ln2 split, minimax degree-5
        /// polynomial). Inputs outside [<see cref="AccurateExpMin"/>, <see cref="AccurateExpMax"/>] are clamped
        /// to that range, which keeps the 2^n reconstruction a normal float.
        /// </summary>
        private const float AccurateExpMin = -80.0f;
        private const float AccurateExpMax = 20.0f;

        [MethodImpl(HotInline)]
        private static Vector256<float> AccurateExp256(Vector256<float> x)
        {
            x = Avx.Max(Avx.Min(x, Vector256.Create(AccurateExpMax)), Vector256.Create(AccurateExpMin));
            var n = Avx.RoundToNearestInteger(Avx.Multiply(x, Vector256.Create(1.44269504088896341f)));
            var r = Fma.MultiplyAddNegated(n, Vector256.Create(0.693359375f), x);
            r = Fma.MultiplyAddNegated(n, Vector256.Create(-2.12194440e-4f), r);
            var p = Fma.MultiplyAdd(Vector256.Create(1.9875691500E-4f), r, Vector256.Create(1.3981999507E-3f));
            p = Fma.MultiplyAdd(p, r, Vector256.Create(8.3334519073E-3f));
            p = Fma.MultiplyAdd(p, r, Vector256.Create(4.1665795894E-2f));
            p = Fma.MultiplyAdd(p, r, Vector256.Create(1.6666665459E-1f));
            p = Fma.MultiplyAdd(p, r, Vector256.Create(5.0000001201E-1f));
            var r2 = Avx.Multiply(r, r);
            var poly = Avx.Add(Fma.MultiplyAdd(p, r2, r), Vector256.Create(1.0f));
            var pow2n = Avx2.ShiftLeftLogical(Avx2.Add(Avx.ConvertToVector256Int32(n), Vector256.Create(127)), 23).AsSingle();
            return Avx.Multiply(poly, pow2n);
        }
#endif

        /// <summary>
        /// Pointer-based LeakyReLU — max(alpha*x, x) with zero bounds-checking.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void LeakyReLUUnsafe([ReadOnlyOperand] float* input, float* output, int length, float alpha = 0.01f)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                var valpha = Vector256.Create(alpha);
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    var v0 = Avx.LoadVector256(input + i);
                    var v1 = Avx.LoadVector256(input + i + 8);
                    var v2 = Avx.LoadVector256(input + i + 16);
                    var v3 = Avx.LoadVector256(input + i + 24);
                    Avx.Store(output + i, Avx.Max(v0, Avx.Multiply(v0, valpha)));
                    Avx.Store(output + i + 8, Avx.Max(v1, Avx.Multiply(v1, valpha)));
                    Avx.Store(output + i + 16, Avx.Max(v2, Avx.Multiply(v2, valpha)));
                    Avx.Store(output + i + 24, Avx.Max(v3, Avx.Multiply(v3, valpha)));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                var valpha = Vector256.Create(alpha);
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    var v = Avx.LoadVector256(input + i);
                    Avx.Store(output + i, Avx.Max(v, Avx.Multiply(v, valpha)));
                }
            }
#endif
            for (; i < length; i++)
            {
                output[i] = input[i] >= 0 ? input[i] : alpha * input[i];
            }
        }

        /// <summary>
        /// Pointer-based GELU — fused single-pass with 4x unrolling, zero bounds-checking.
        /// GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void GELUUnsafe(float* input, float* output, int length)
        {
            int i = 0;
            // #775: the previous SIMD path here computed tanh via the identity
            //   tanh(z) = 2·sigmoid(2z) − 1.
            // Near z = 0 that subtracts a value ≈1.0 from another ≈1.0 — CATASTROPHIC
            // CANCELLATION — so small GELU outputs (the ViT flat region) lost most of their
            // significant bits. This kernel feeds GELUInto, i.e. the COMPILED / GraphMode
            // training path (what #775's diverging CpuEngine training actually runs), while the
            // EAGER GELU already used the stable x·sigmoid form (FusedGELUUnsafe, #319) — so the
            // two CPU GELU paths silently disagreed near zero and only the compiled one drifted.
            // The CPU-vs-GPU op-parity scaffold flagged GELU as the one ViT-path op with a large
            // cross-engine delta; a ViT + BCE-with-logits then AMPLIFIES that small forward error
            // into CPU training divergence. Fix: delegate to the same cancellation-free, vectorized
            // x·sigmoid kernel the eager path uses — one GELU implementation, no near-zero drift,
            // no vectorization loss.
            if (i < length) FusedGELUUnsafe(input + i, output + i, length - i);
        }

        /// <summary>
        /// Pointer-based Mish — fused single-pass, no temp buffer allocation.
        /// Mish(x) = x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void MishUnsafe(float* input, float* output, int length)
        {
            // FastExp/FastLog plus the sigmoid tanh identity accumulated errors far beyond
            // Mish's 64-ULP contract. The vector path uses tanh(softplus(x)) = n / (n + 2) with
            // n = e^x (e^x + 2), which has no cancellation, and the accurate exp from AccurateTanh256.
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported)
            {
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                    Avx.Store(output + i, AccurateMish256(Avx.LoadVector256(input + i)));
                // Same padded-block tail as TanhUnsafe: one kernel for every element.
                if (i < length)
                {
                    float* block = stackalloc float[8];
                    int rem = length - i;
                    for (int j = 0; j < 8; j++) block[j] = j < rem ? input[i + j] : 0f;
                    Avx.Store(block, AccurateMish256(Avx.LoadVector256(block)));
                    for (int j = 0; j < rem; j++) output[i + j] = block[j];
                    i = length;
                }
            }
#endif
            for (; i < length; i++)
            {
                float x = input[i];
                float sp = x > 20f ? x : MathF.Log(1f + MathF.Exp(x));
                float th = MathF.Tanh(sp);
                output[i] = x * th;
            }
        }

        /// <summary>
        /// Unsafe pointer-based sum with 8-way accumulation for maximum memory pipeline utilization.
        /// 8 independent accumulators keep the CPU's out-of-order execution engine fully fed
        /// while waiting for memory, hiding latency better than 4-way for large arrays.
        /// No software prefetch — Zen 2/3+ hardware prefetcher handles sequential patterns optimally.
        /// </summary>
        // Pre-allocated partial sums buffer to avoid per-call allocation in SumUnsafe
        [ThreadStatic] private static float[]? _sumPartials;

        [MethodImpl(HotInline)]
        public static unsafe float SumUnsafe([ReadOnlyOperand] float* data, int length)
        {
            // For large arrays, use PersistentParallelExecutor to saturate memory bandwidth
            // across all CPU cores — matching PyTorch's OpenMP approach with near-zero
            // dispatch overhead (pre-spawned threads, spin-wait barrier).
            if (length >= 262144) // 1MB threshold
            {
                var executor = Helpers.PersistentParallelExecutor.Instance;
                int nChunks = Math.Min(Environment.ProcessorCount, 16);
                int chunkSize = length / nChunks;
                var partials = _sumPartials;
                if (partials == null || partials.Length < nChunks)
                    _sumPartials = partials = new float[nChunks];
                var capturedData = data;
                executor.Execute(nChunks, chunk =>
                {
                    int start = chunk * chunkSize;
                    int count = (chunk == nChunks - 1) ? length - start : chunkSize;
                    if (count > 0) partials[chunk] = SumUnsafeCore(capturedData + start, count);
                });
                float total = 0f;
                for (int c = 0; c < nChunks; c++) total += partials[c];
                return total;
            }
            return SumUnsafeCore(data, length);
        }

        /// <summary>
        /// Core single-threaded SIMD sum with 8-way accumulation.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe float SumUnsafeCore([ReadOnlyOperand] float* data, int length)
        {
            int i = 0;
            float sum = 0f;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 64)
            {
                var vsum0 = Vector256<float>.Zero;
                var vsum1 = Vector256<float>.Zero;
                var vsum2 = Vector256<float>.Zero;
                var vsum3 = Vector256<float>.Zero;
                var vsum4 = Vector256<float>.Zero;
                var vsum5 = Vector256<float>.Zero;
                var vsum6 = Vector256<float>.Zero;
                var vsum7 = Vector256<float>.Zero;
                int simdLength = length & ~63;
                for (; i < simdLength; i += 64)
                {
                    vsum0 = Avx.Add(vsum0, Avx.LoadVector256(data + i));
                    vsum1 = Avx.Add(vsum1, Avx.LoadVector256(data + i + 8));
                    vsum2 = Avx.Add(vsum2, Avx.LoadVector256(data + i + 16));
                    vsum3 = Avx.Add(vsum3, Avx.LoadVector256(data + i + 24));
                    vsum4 = Avx.Add(vsum4, Avx.LoadVector256(data + i + 32));
                    vsum5 = Avx.Add(vsum5, Avx.LoadVector256(data + i + 40));
                    vsum6 = Avx.Add(vsum6, Avx.LoadVector256(data + i + 48));
                    vsum7 = Avx.Add(vsum7, Avx.LoadVector256(data + i + 56));
                }
                vsum0 = Avx.Add(Avx.Add(vsum0, vsum1), Avx.Add(vsum2, vsum3));
                vsum4 = Avx.Add(Avx.Add(vsum4, vsum5), Avx.Add(vsum6, vsum7));
                vsum0 = Avx.Add(vsum0, vsum4);
                sum += HorizontalSum(vsum0);
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                var vsum = Vector256<float>.Zero;
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    vsum = Avx.Add(vsum, Avx.LoadVector256(data + i));
                }
                sum += HorizontalSum(vsum);
            }
#endif
            for (; i < length; i++)
            {
                sum += data[i];
            }
            return sum;
        }

        /// <summary>
        /// Computes sum of (data[i] - mean)^2 using AVX SIMD.
        /// Used for variance computation in GroupNorm/LayerNorm.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe float SumSquaredDiffUnsafe([ReadOnlyOperand] float* data, float mean, int length)
        {
            int i = 0;
            float sum = 0f;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                var vMean = Vector256.Create(mean);
                var vsum0 = Vector256<float>.Zero;
                var vsum1 = Vector256<float>.Zero;
                var vsum2 = Vector256<float>.Zero;
                var vsum3 = Vector256<float>.Zero;
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    var d0 = Avx.Subtract(Avx.LoadVector256(data + i), vMean);
                    var d1 = Avx.Subtract(Avx.LoadVector256(data + i + 8), vMean);
                    var d2 = Avx.Subtract(Avx.LoadVector256(data + i + 16), vMean);
                    var d3 = Avx.Subtract(Avx.LoadVector256(data + i + 24), vMean);
                    vsum0 = Avx.Add(vsum0, Avx.Multiply(d0, d0));
                    vsum1 = Avx.Add(vsum1, Avx.Multiply(d1, d1));
                    vsum2 = Avx.Add(vsum2, Avx.Multiply(d2, d2));
                    vsum3 = Avx.Add(vsum3, Avx.Multiply(d3, d3));
                }
                vsum0 = Avx.Add(Avx.Add(vsum0, vsum1), Avx.Add(vsum2, vsum3));
                sum += HorizontalSum(vsum0);
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                var vMean = Vector256.Create(mean);
                var vsum = Vector256<float>.Zero;
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    var d = Avx.Subtract(Avx.LoadVector256(data + i), vMean);
                    vsum = Avx.Add(vsum, Avx.Multiply(d, d));
                }
                sum += HorizontalSum(vsum);
            }
#endif
            for (; i < length; i++)
            {
                float diff = data[i] - mean;
                sum += diff * diff;
            }
            return sum;
        }

        /// <summary>
        /// Unsafe pointer-based Max with 4-way accumulation. Eliminates Span bounds-checking.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe float MaxUnsafe([ReadOnlyOperand] float* data, int length)
        {
            // A NaN anywhere is the result, as it is for NumPy and PyTorch, for the double kernels, for the .NET
            // Framework build's SystemNumericsVectorBridge and for the device kernels. The accumulator alone does not
            // give that: x86 MAXPS returns its SECOND operand when either is NaN, so a NaN element left the
            // accumulator unchanged and the result depended on where the NaN sat. `unordered` records it instead.
            int i = 0;
            float max = float.NegativeInfinity;
            bool sawNaN = false;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                var acc0 = Vector256.Create(float.NegativeInfinity);
                var acc1 = acc0; var acc2 = acc0; var acc3 = acc0;
                var unordered = Vector256<float>.Zero;
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    var v0 = Avx.LoadVector256(data + i);
                    var v1 = Avx.LoadVector256(data + i + 8);
                    var v2 = Avx.LoadVector256(data + i + 16);
                    var v3 = Avx.LoadVector256(data + i + 24);
                    unordered = Avx.Or(unordered, Avx.Or(Avx.CompareUnordered(v0, v1), Avx.CompareUnordered(v2, v3)));
                    acc0 = Avx.Max(v0, acc0);
                    acc1 = Avx.Max(v1, acc1);
                    acc2 = Avx.Max(v2, acc2);
                    acc3 = Avx.Max(v3, acc3);
                }
                sawNaN = Avx.MoveMask(unordered) != 0;
                max = HorizontalMax(Avx.Max(Avx.Max(acc0, acc1), Avx.Max(acc2, acc3)));
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                var acc = Vector256.Create(max);
                var unordered = Vector256<float>.Zero;
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    var v = Avx.LoadVector256(data + i);
                    unordered = Avx.Or(unordered, Avx.CompareUnordered(v, v));
                    acc = Avx.Max(v, acc);
                }
                sawNaN |= Avx.MoveMask(unordered) != 0;
                max = HorizontalMax(acc);
            }
#endif
            for (; i < length; i++)
            {
                float x = data[i];
                if (x > max) max = x;
                else if (float.IsNaN(x)) sawNaN = true;
            }
            return sawNaN ? float.NaN : max;
        }

        /// <summary>
        /// Double-precision Max reduction with 4-way Vector256&lt;double&gt;
        /// accumulation. Drop-in replacement for the
        /// <see cref="MaxUnsafe(float*,int)"/> contract on float64.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe double MaxUnsafe(double* data, int length)
        {
            int i = 0;
            double max = double.NegativeInfinity;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 16)
            {
                var vmax0 = Vector256.Create(double.NegativeInfinity);
                var vmax1 = vmax0; var vmax2 = vmax0; var vmax3 = vmax0;
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    vmax0 = Avx.Max(vmax0, Avx.LoadVector256(data + i));
                    vmax1 = Avx.Max(vmax1, Avx.LoadVector256(data + i + 4));
                    vmax2 = Avx.Max(vmax2, Avx.LoadVector256(data + i + 8));
                    vmax3 = Avx.Max(vmax3, Avx.LoadVector256(data + i + 12));
                }
                vmax0 = Avx.Max(Avx.Max(vmax0, vmax1), Avx.Max(vmax2, vmax3));
                // Horizontal max across 4 doubles.
                var hi = vmax0.GetUpper();
                var lo = vmax0.GetLower();
                var pair = Sse2.Max(lo, hi);
                var hiPair = Sse2.UnpackHigh(pair, pair);
                pair = Sse2.Max(pair, hiPair);
                max = pair.ToScalar();
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                var vmax = Vector256.Create(max);
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                    vmax = Avx.Max(vmax, Avx.LoadVector256(data + i));
                var hi = vmax.GetUpper();
                var lo = vmax.GetLower();
                var pair = Sse2.Max(lo, hi);
                var hiPair = Sse2.UnpackHigh(pair, pair);
                pair = Sse2.Max(pair, hiPair);
                max = pair.ToScalar();
            }
#endif
            for (; i < length; i++)
            {
                if (data[i] > max) max = data[i];
            }
            return max;
        }

        /// <summary>
        /// Unsafe pointer-based Min with 4-way accumulation. Eliminates Span bounds-checking.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe float MinUnsafe([ReadOnlyOperand] float* data, int length)
        {
            // A NaN anywhere is the result, as it is for NumPy and PyTorch, for the double kernels, for the .NET
            // Framework build's SystemNumericsVectorBridge and for the device kernels. The accumulator alone does not
            // give that: x86 MINPS returns its SECOND operand when either is NaN, so a NaN element left the
            // accumulator unchanged and the result depended on where the NaN sat. `unordered` records it instead.
            int i = 0;
            float min = float.PositiveInfinity;
            bool sawNaN = false;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                var acc0 = Vector256.Create(float.PositiveInfinity);
                var acc1 = acc0; var acc2 = acc0; var acc3 = acc0;
                var unordered = Vector256<float>.Zero;
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    var v0 = Avx.LoadVector256(data + i);
                    var v1 = Avx.LoadVector256(data + i + 8);
                    var v2 = Avx.LoadVector256(data + i + 16);
                    var v3 = Avx.LoadVector256(data + i + 24);
                    unordered = Avx.Or(unordered, Avx.Or(Avx.CompareUnordered(v0, v1), Avx.CompareUnordered(v2, v3)));
                    acc0 = Avx.Min(v0, acc0);
                    acc1 = Avx.Min(v1, acc1);
                    acc2 = Avx.Min(v2, acc2);
                    acc3 = Avx.Min(v3, acc3);
                }
                sawNaN = Avx.MoveMask(unordered) != 0;
                min = HorizontalMin(Avx.Min(Avx.Min(acc0, acc1), Avx.Min(acc2, acc3)));
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                var acc = Vector256.Create(min);
                var unordered = Vector256<float>.Zero;
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    var v = Avx.LoadVector256(data + i);
                    unordered = Avx.Or(unordered, Avx.CompareUnordered(v, v));
                    acc = Avx.Min(v, acc);
                }
                sawNaN |= Avx.MoveMask(unordered) != 0;
                min = HorizontalMin(acc);
            }
#endif
            for (; i < length; i++)
            {
                float x = data[i];
                if (x < min) min = x;
                else if (float.IsNaN(x)) sawNaN = true;
            }
            return sawNaN ? float.NaN : min;
        }

        [MethodImpl(HotInline)]
        public static void VectorSubtract(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> result)
        {
            if (a.Length != b.Length || a.Length != result.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            int length = result.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 32)
            {
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    WriteVector256(result, i, Avx.Subtract(ReadVector256(a, i), ReadVector256(b, i)));
                    WriteVector256(result, i + 8, Avx.Subtract(ReadVector256(a, i + 8), ReadVector256(b, i + 8)));
                    WriteVector256(result, i + 16, Avx.Subtract(ReadVector256(a, i + 16), ReadVector256(b, i + 16)));
                    WriteVector256(result, i + 24, Avx.Subtract(ReadVector256(a, i + 24), ReadVector256(b, i + 24)));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    WriteVector256(result, i, Avx.Subtract(ReadVector256(a, i), ReadVector256(b, i)));
                }
            }
            else if (Sse.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    WriteVector128(result, i, Sse.Subtract(ReadVector128(a, i), ReadVector128(b, i)));
                }
            }
            else if (AdvSimd.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    WriteVector128(result, i, AdvSimd.Subtract(ReadVector128(a, i), ReadVector128(b, i)));
                }
            }

            for (; i < length; i++)
            {
                result[i] = a[i] - b[i];
            }
#else
            SystemNumericsVectorBridge.VectorSubtract(a, b, result);
#endif
        }

        [MethodImpl(HotInline)]
        public static void VectorMultiply(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> result)
        {
            if (a.Length != b.Length || a.Length != result.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            int length = result.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 32)
            {
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    WriteVector256(result, i, Avx.Multiply(ReadVector256(a, i), ReadVector256(b, i)));
                    WriteVector256(result, i + 8, Avx.Multiply(ReadVector256(a, i + 8), ReadVector256(b, i + 8)));
                    WriteVector256(result, i + 16, Avx.Multiply(ReadVector256(a, i + 16), ReadVector256(b, i + 16)));
                    WriteVector256(result, i + 24, Avx.Multiply(ReadVector256(a, i + 24), ReadVector256(b, i + 24)));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    WriteVector256(result, i, Avx.Multiply(ReadVector256(a, i), ReadVector256(b, i)));
                }
            }
            else if (Sse.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    WriteVector128(result, i, Sse.Multiply(ReadVector128(a, i), ReadVector128(b, i)));
                }
            }
            else if (AdvSimd.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    WriteVector128(result, i, AdvSimd.Multiply(ReadVector128(a, i), ReadVector128(b, i)));
                }
            }

            for (; i < length; i++)
            {
                result[i] = a[i] * b[i];
            }
#else
            SystemNumericsVectorBridge.VectorMultiply(a, b, result);
#endif
        }

        [MethodImpl(HotInline)]
        public static void VectorDivide(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> result)
        {
            if (a.Length != b.Length || a.Length != result.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            int length = result.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 32)
            {
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    WriteVector256(result, i, Avx.Divide(ReadVector256(a, i), ReadVector256(b, i)));
                    WriteVector256(result, i + 8, Avx.Divide(ReadVector256(a, i + 8), ReadVector256(b, i + 8)));
                    WriteVector256(result, i + 16, Avx.Divide(ReadVector256(a, i + 16), ReadVector256(b, i + 16)));
                    WriteVector256(result, i + 24, Avx.Divide(ReadVector256(a, i + 24), ReadVector256(b, i + 24)));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    WriteVector256(result, i, Avx.Divide(ReadVector256(a, i), ReadVector256(b, i)));
                }
            }
            else if (Sse.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    WriteVector128(result, i, Sse.Divide(ReadVector128(a, i), ReadVector128(b, i)));
                }
            }

            for (; i < length; i++)
            {
                result[i] = a[i] / b[i];
            }
#else
            SystemNumericsVectorBridge.VectorDivide(a, b, result);
#endif
        }

        /// <summary>Adds a scalar to each element: result[i] = a[i] + scalar.</summary>
        [MethodImpl(HotInline)]
        public static void AddScalar(ReadOnlySpan<float> a, float scalar, Span<float> result)
        {
            if (a.Length != result.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            int length = result.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 32)
            {
                var vs = Vector256.Create(scalar);
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    WriteVector256(result, i, Avx.Add(ReadVector256(a, i), vs));
                    WriteVector256(result, i + 8, Avx.Add(ReadVector256(a, i + 8), vs));
                    WriteVector256(result, i + 16, Avx.Add(ReadVector256(a, i + 16), vs));
                    WriteVector256(result, i + 24, Avx.Add(ReadVector256(a, i + 24), vs));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                var vs = Vector256.Create(scalar);
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    WriteVector256(result, i, Avx.Add(ReadVector256(a, i), vs));
                }
            }

            for (; i < length; i++)
            {
                result[i] = a[i] + scalar;
            }
#else
            SystemNumericsVectorBridge.AddScalar(a, scalar, result);
#endif
        }

        /// <summary>Multiplies each element by a scalar: result[i] = a[i] * scalar.</summary>
        [MethodImpl(HotInline)]
        public static void MultiplyScalar(ReadOnlySpan<float> a, float scalar, Span<float> result)
        {
            if (a.Length != result.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            int length = result.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 32)
            {
                var vs = Vector256.Create(scalar);
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    WriteVector256(result, i, Avx.Multiply(ReadVector256(a, i), vs));
                    WriteVector256(result, i + 8, Avx.Multiply(ReadVector256(a, i + 8), vs));
                    WriteVector256(result, i + 16, Avx.Multiply(ReadVector256(a, i + 16), vs));
                    WriteVector256(result, i + 24, Avx.Multiply(ReadVector256(a, i + 24), vs));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                var vs = Vector256.Create(scalar);
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    WriteVector256(result, i, Avx.Multiply(ReadVector256(a, i), vs));
                }
            }

            for (; i < length; i++)
            {
                result[i] = a[i] * scalar;
            }
#else
            SystemNumericsVectorBridge.MultiplyScalar(a, scalar, result);
#endif
        }

        /// <summary>Divides each element by a scalar: result[i] = a[i] / scalar, correctly rounded.</summary>
        /// <remarks>
        /// True IEEE division on every path (as PyTorch's <c>div</c>). Multiplying by the rounded reciprocal
        /// <c>1 / scalar</c> is up to 1 ulp off: 0.3f * (1 / 3f) is not 0.3f / 3f.
        /// </remarks>
        [MethodImpl(HotInline)]
        public static void DivideScalar(ReadOnlySpan<float> a, float scalar, Span<float> result)
        {
            if (a.Length != result.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            int length = result.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 32)
            {
                var vs = Vector256.Create(scalar);
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    WriteVector256(result, i, Avx.Divide(ReadVector256(a, i), vs));
                    WriteVector256(result, i + 8, Avx.Divide(ReadVector256(a, i + 8), vs));
                    WriteVector256(result, i + 16, Avx.Divide(ReadVector256(a, i + 16), vs));
                    WriteVector256(result, i + 24, Avx.Divide(ReadVector256(a, i + 24), vs));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                var vs = Vector256.Create(scalar);
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    WriteVector256(result, i, Avx.Divide(ReadVector256(a, i), vs));
                }
            }
            else if (Sse.IsSupported && length - i >= 4)
            {
                var vs = Vector128.Create(scalar);
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    WriteVector128(result, i, Sse.Divide(ReadVector128(a, i), vs));
                }
            }
            else if (AdvSimd.Arm64.IsSupported && length - i >= 4)
            {
                var vs = Vector128.Create(scalar);
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    WriteVector128(result, i, AdvSimd.Arm64.Divide(ReadVector128(a, i), vs));
                }
            }

            for (; i < length; i++)
            {
                result[i] = a[i] / scalar;
            }
#else
            SystemNumericsVectorBridge.DivideScalar(a, scalar, result);
#endif
        }

        /// <summary>Subtracts a scalar from each element: result[i] = a[i] - scalar.</summary>
        [MethodImpl(HotInline)]
        public static void SubtractScalar(ReadOnlySpan<float> a, float scalar, Span<float> result)
        {
            AddScalar(a, -scalar, result);
        }

        [MethodImpl(HotInline)]
        public static float DotProduct(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
        {
            if (a.Length != b.Length)
            {
                throw new ArgumentException("Input spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            int length = a.Length;
            int i = 0;
            float sum = 0f;

            if (Avx.IsSupported && Fma.IsSupported && length >= 32)
            {
                // 4-way parallel accumulation to hide FMA latency (5 cycles on Zen2)
                var vsum0 = Vector256<float>.Zero;
                var vsum1 = Vector256<float>.Zero;
                var vsum2 = Vector256<float>.Zero;
                var vsum3 = Vector256<float>.Zero;
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    vsum0 = Fma.MultiplyAdd(ReadVector256(a, i), ReadVector256(b, i), vsum0);
                    vsum1 = Fma.MultiplyAdd(ReadVector256(a, i + 8), ReadVector256(b, i + 8), vsum1);
                    vsum2 = Fma.MultiplyAdd(ReadVector256(a, i + 16), ReadVector256(b, i + 16), vsum2);
                    vsum3 = Fma.MultiplyAdd(ReadVector256(a, i + 24), ReadVector256(b, i + 24), vsum3);
                }
                vsum0 = Avx.Add(Avx.Add(vsum0, vsum1), Avx.Add(vsum2, vsum3));
                sum += HorizontalSum(vsum0);
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                var vsum = Vector256<float>.Zero;
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    var va = ReadVector256(a, i);
                    var vb = ReadVector256(b, i);
                    vsum = Fma.IsSupported ? Fma.MultiplyAdd(va, vb, vsum) : Avx.Add(vsum, Avx.Multiply(va, vb));
                }
                sum += HorizontalSum(vsum);
            }
            else if (Sse.IsSupported && length >= 4)
            {
                var vsum = Vector128<float>.Zero;
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var va = ReadVector128(a, i);
                    var vb = ReadVector128(b, i);
                    vsum = Sse.Add(vsum, Sse.Multiply(va, vb));
                }

                sum += HorizontalSum(vsum);
            }
            else if (AdvSimd.IsSupported && length >= 4)
            {
                var vsum = Vector128<float>.Zero;
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var va = ReadVector128(a, i);
                    var vb = ReadVector128(b, i);
                    vsum = AdvSimd.Add(vsum, AdvSimd.Multiply(va, vb));
                }

                sum += HorizontalSum(vsum);
            }

            for (; i < length; i++)
            {
                sum = Fma.IsSupported
                    ? MathF.FusedMultiplyAdd(a[i], b[i], sum)
                    : sum + (a[i] * b[i]);
            }

            return sum;
#else
            return SystemNumericsVectorBridge.Dot(a, b);
#endif
        }

        /// <summary>
        /// Computes destination[i] = a[i] + b[i] * scalar for double-precision values using SIMD.
        /// Uses FMA (Fused Multiply-Add) when available for better performance and precision.
        /// </summary>
        [MethodImpl(HotInline)]
        public static void ScalarMultiplyAdd(ReadOnlySpan<double> a, ReadOnlySpan<double> b, double scalar, Span<double> result)
        {
            if (a.Length != b.Length || a.Length != result.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            int length = result.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 4)
            {
                var vscalar = Vector256.Create(scalar);
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var va = ReadVector256Double(a, i);
                    var vb = ReadVector256Double(b, i);
                    var vr = Fma.IsSupported ? Fma.MultiplyAdd(vb, vscalar, va) : Avx.Add(va, Avx.Multiply(vb, vscalar));
                    WriteVector256Double(result, i, vr);
                }
            }
            else if (Sse2.IsSupported && length >= 2)
            {
                var vscalar = Vector128.Create(scalar);
                int simdLength = length & ~1;
                for (; i < simdLength; i += 2)
                {
                    var va = ReadVector128Double(a, i);
                    var vb = ReadVector128Double(b, i);
                    WriteVector128Double(result, i, Sse2.Add(va, Sse2.Multiply(vb, vscalar)));
                }
            }
            else if (AdvSimd.Arm64.IsSupported && length >= 2)
            {
                var vscalar = Vector128.Create(scalar);
                int simdLength = length & ~1;
                for (; i < simdLength; i += 2)
                {
                    var va = ReadVector128Double(a, i);
                    var vb = ReadVector128Double(b, i);
                    WriteVector128Double(result, i, AdvSimd.Arm64.Add(va, AdvSimd.Arm64.Multiply(vb, vscalar)));
                }
            }

            for (; i < length; i++)
            {
                result[i] = a[i] + scalar * b[i];
            }
#else
            SystemNumericsVectorBridge.ScalarMultiplyAdd(a, b, scalar, result);
#endif
        }

        [MethodImpl(HotInline)]
        public static void ScalarMultiplyAdd(ReadOnlySpan<float> a, ReadOnlySpan<float> b, float scalar, Span<float> result)
        {
            if (a.Length != b.Length || a.Length != result.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            int length = result.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 8)
            {
                var vscalar = Vector256.Create(scalar);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var va = ReadVector256(a, i);
                    var vb = ReadVector256(b, i);
                    var vr = Fma.IsSupported ? Fma.MultiplyAdd(vb, vscalar, va) : Avx.Add(va, Avx.Multiply(vb, vscalar));
                    WriteVector256(result, i, vr);
                }
            }
            else if (Sse.IsSupported && length >= 4)
            {
                var vscalar = Vector128.Create(scalar);
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var va = ReadVector128(a, i);
                    var vb = ReadVector128(b, i);
                    WriteVector128(result, i, Sse.Add(va, Sse.Multiply(vb, vscalar)));
                }
            }
            else if (AdvSimd.IsSupported && length >= 4)
            {
                var vscalar = Vector128.Create(scalar);
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var va = ReadVector128(a, i);
                    var vb = ReadVector128(b, i);
                    WriteVector128(result, i, AdvSimd.Add(va, AdvSimd.Multiply(vb, vscalar)));
                }
            }

            for (; i < length; i++)
            {
                result[i] = a[i] + scalar * b[i];
            }
#else
            SystemNumericsVectorBridge.ScalarMultiplyAdd(a, b, scalar, result);
#endif
        }

        [MethodImpl(HotInline)]
        public static void ReLU(ReadOnlySpan<float> input, Span<float> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            int length = output.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 32)
            {
                var vzero = Vector256<float>.Zero;
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    WriteVector256(output, i, Avx.Max(ReadVector256(input, i), vzero));
                    WriteVector256(output, i + 8, Avx.Max(ReadVector256(input, i + 8), vzero));
                    WriteVector256(output, i + 16, Avx.Max(ReadVector256(input, i + 16), vzero));
                    WriteVector256(output, i + 24, Avx.Max(ReadVector256(input, i + 24), vzero));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                var vzero = Vector256<float>.Zero;
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    WriteVector256(output, i, Avx.Max(ReadVector256(input, i), vzero));
                }
            }
            else if (Sse.IsSupported && length >= 4)
            {
                var vzero = Vector128<float>.Zero;
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    WriteVector128(output, i, Sse.Max(ReadVector128(input, i), vzero));
                }
            }
            else if (AdvSimd.IsSupported && length >= 4)
            {
                var vzero = Vector128<float>.Zero;
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    WriteVector128(output, i, AdvSimd.Max(ReadVector128(input, i), vzero));
                }
            }

            for (; i < length; i++)
            {
                output[i] = input[i] > 0f ? input[i] : 0f;
            }
#else
            SystemNumericsVectorBridge.ReLU(input, output);
#endif
        }

        /// <summary>
        /// Computes element-wise exp(x) using a fast Cephes-style polynomial approximation with AVX2/FMA.
        /// Processes 32 floats per iteration (4x unrolled) for maximum throughput.
        /// Relative error ~0.01% across the valid range [-87.3, 88.7].
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void Exp(ReadOnlySpan<float> input, Span<float> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            int length = input.Length;
            int i = 0;

            // Use Cephes-style fast exp polynomial with explicit AVX2/FMA intrinsics.
            // Note: MKL VML was tested but delegate-based P/Invoke overhead negated the
            // SVML benefit. Our FastExp256 is competitive for float.
            // This is ~8x faster than scalar MathF.Exp loop for large arrays.
            if (Avx2.IsSupported && Fma.IsSupported && length >= 32)
            {
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    WriteVector256(output, i, FastExp256(ReadVector256(input, i)));
                    WriteVector256(output, i + 8, FastExp256(ReadVector256(input, i + 8)));
                    WriteVector256(output, i + 16, FastExp256(ReadVector256(input, i + 16)));
                    WriteVector256(output, i + 24, FastExp256(ReadVector256(input, i + 24)));
                }
            }

            if (Avx2.IsSupported && Fma.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    WriteVector256(output, i, FastExp256(ReadVector256(input, i)));
                }
            }

            for (; i < length; i++)
            {
                output[i] = MathF.Exp(input[i]);
            }
#else
            // net471: BCL Vector<float> Cephes-style exp (audit-2026-05 phase 5 slice 2).
            SystemNumericsVectorBridge.Exp(input, output);
#endif
        }


        /// <summary>
        /// Computes element-wise exp(x) for double precision using scalar Math.Exp fallback.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void Exp(ReadOnlySpan<double> input, Span<double> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

            int length = input.Length;

#if NET5_0_OR_GREATER
            // In-house AVX2 path via FastExpDouble256 — the same fused
            // Cody-Waite range-reduction + 5th-degree Remez polynomial
            // kernel that powers Sigmoid(double) and Tanh(double) above.
            // Empirically ~130× faster than the Math.Exp scalar loop on
            // Ryzen 9 3950X (matches the SoftMax_Double speedup).
            if (Avx2.IsSupported && Fma.IsSupported && length >= 16)
            {
                fixed (double* pIn = input)
                fixed (double* pOut = output)
                {
                    int i = 0;
                    int simdLen = length & ~15;
                    for (; i < simdLen; i += 16)
                    {
                        Avx.Store(pOut + i,      FastExpDouble256(Avx.LoadVector256(pIn + i)));
                        Avx.Store(pOut + i + 4,  FastExpDouble256(Avx.LoadVector256(pIn + i + 4)));
                        Avx.Store(pOut + i + 8,  FastExpDouble256(Avx.LoadVector256(pIn + i + 8)));
                        Avx.Store(pOut + i + 12, FastExpDouble256(Avx.LoadVector256(pIn + i + 12)));
                    }
                    for (; i + 4 <= length; i += 4)
                        Avx.Store(pOut + i, FastExpDouble256(Avx.LoadVector256(pIn + i)));
                    for (; i < length; i++)
                        pOut[i] = Math.Exp(pIn[i]);
                }
                return;
            }
#endif
            int j = 0;
            int unrolled = length & ~3;
            for (; j < unrolled; j += 4)
            {
                output[j] = Math.Exp(input[j]);
                output[j + 1] = Math.Exp(input[j + 1]);
                output[j + 2] = Math.Exp(input[j + 2]);
                output[j + 3] = Math.Exp(input[j + 3]);
            }
            for (; j < length; j++)
            {
                output[j] = Math.Exp(input[j]);
            }
        }

        /// <summary>
        /// Computes element-wise sigmoid: 1/(1+exp(-x)) using fast vectorized exp.
        /// Processes 32 floats per iteration (4x unrolled).
        /// </summary>
        [MethodImpl(HotInline)]
        public static void Sigmoid(ReadOnlySpan<float> input, Span<float> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            int length = input.Length;
            int i = 0;

            if (Avx2.IsSupported && Fma.IsSupported && length >= 32)
            {
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    WriteVector256(output, i, FastSigmoid256(ReadVector256(input, i)));
                    WriteVector256(output, i + 8, FastSigmoid256(ReadVector256(input, i + 8)));
                    WriteVector256(output, i + 16, FastSigmoid256(ReadVector256(input, i + 16)));
                    WriteVector256(output, i + 24, FastSigmoid256(ReadVector256(input, i + 24)));
                }
            }

            if (Avx2.IsSupported && Fma.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    WriteVector256(output, i, FastSigmoid256(ReadVector256(input, i)));
                }
            }

            for (; i < length; i++)
            {
                output[i] = 1.0f / (1.0f + MathF.Exp(-input[i]));
            }
#else
            SystemNumericsVectorBridge.Sigmoid(input, output);
#endif
        }

        /// <summary>
        /// Computes element-wise sigmoid for double precision.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void Sigmoid(ReadOnlySpan<double> input, Span<double> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

            int length = input.Length;
            int i = 0;

#if NET5_0_OR_GREATER
            fixed (double* pIn = input)
            fixed (double* pOut = output)
            {
                // Vectorized sigmoid using FastExpDouble256: 1/(1+exp(-x))
                if (Avx2.IsSupported && Fma.IsSupported && length >= 16)
                {
                    var one = Vector256.Create(1.0);
                    var negOne = Vector256.Create(-1.0);
                    int simdLen = length & ~15;
                    for (; i < simdLen; i += 16)
                    {
                        // 4x unrolled (4 doubles per vector × 4 = 16 doubles per iteration)
                        var x0 = Avx.Multiply(negOne, Avx.LoadVector256(pIn + i));
                        var x1 = Avx.Multiply(negOne, Avx.LoadVector256(pIn + i + 4));
                        var x2 = Avx.Multiply(negOne, Avx.LoadVector256(pIn + i + 8));
                        var x3 = Avx.Multiply(negOne, Avx.LoadVector256(pIn + i + 12));

                        Avx.Store(pOut + i, Avx.Divide(one, Avx.Add(one, FastExpDouble256(x0))));
                        Avx.Store(pOut + i + 4, Avx.Divide(one, Avx.Add(one, FastExpDouble256(x1))));
                        Avx.Store(pOut + i + 8, Avx.Divide(one, Avx.Add(one, FastExpDouble256(x2))));
                        Avx.Store(pOut + i + 12, Avx.Divide(one, Avx.Add(one, FastExpDouble256(x3))));
                    }
                    // Handle remainder in chunks of 4
                    for (; i + 4 <= length; i += 4)
                    {
                        var x0 = Avx.Multiply(negOne, Avx.LoadVector256(pIn + i));
                        Avx.Store(pOut + i, Avx.Divide(one, Avx.Add(one, FastExpDouble256(x0))));
                    }
                }

                // Scalar remainder
                for (; i < length; i++)
                    pOut[i] = 1.0 / (1.0 + Math.Exp(-pIn[i]));
            }
            return;
#else
            for (; i < length; i++)
            {
                output[i] = 1.0 / (1.0 + Math.Exp(-input[i]));
            }
#endif
        }

        /// <summary>
        /// Pointer-based double Sigmoid — 4x unrolled AVX2+FMA with FastExpDouble256.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void SigmoidUnsafe([ReadOnlyOperand] double* input, double* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 16)
            {
                var one = Vector256.Create(1.0);
                var negOne = Vector256.Create(-1.0);

                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    var x0 = Avx.Multiply(negOne, Avx.LoadVector256(input + i));
                    var x1 = Avx.Multiply(negOne, Avx.LoadVector256(input + i + 4));
                    var x2 = Avx.Multiply(negOne, Avx.LoadVector256(input + i + 8));
                    var x3 = Avx.Multiply(negOne, Avx.LoadVector256(input + i + 12));

                    Avx.Store(output + i, Avx.Divide(one, Avx.Add(one, FastExpDouble256(x0))));
                    Avx.Store(output + i + 4, Avx.Divide(one, Avx.Add(one, FastExpDouble256(x1))));
                    Avx.Store(output + i + 8, Avx.Divide(one, Avx.Add(one, FastExpDouble256(x2))));
                    Avx.Store(output + i + 12, Avx.Divide(one, Avx.Add(one, FastExpDouble256(x3))));
                }
            }
            if (Avx2.IsSupported && Fma.IsSupported && length - i >= 4)
            {
                var one = Vector256.Create(1.0);
                var negOne = Vector256.Create(-1.0);

                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    var x0 = Avx.Multiply(negOne, Avx.LoadVector256(input + i));
                    Avx.Store(output + i, Avx.Divide(one, Avx.Add(one, FastExpDouble256(x0))));
                }
            }
#endif
            for (; i < length; i++)
            {
                output[i] = 1.0 / (1.0 + Math.Exp(-input[i]));
            }
        }

        /// <summary>
        /// Computes element-wise tanh using fast vectorized exp: tanh(x) = 2*sigmoid(2x) - 1.
        /// Processes 32 floats per iteration (4x unrolled).
        /// </summary>
        [MethodImpl(HotInline)]
        public static void Tanh(ReadOnlySpan<float> input, Span<float> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            int length = input.Length;
            int i = 0;

            if (Avx2.IsSupported && Fma.IsSupported && length >= 32)
            {
                var vone = Vector256.Create(1.0f);
                var vtwo = Vector256.Create(2.0f);
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    // tanh(x) = 2*sigmoid(2x) - 1
                    WriteVector256(output, i, Avx.Subtract(Fma.MultiplyAdd(vtwo, FastSigmoid256(Avx.Multiply(vtwo, ReadVector256(input, i))), Vector256<float>.Zero), vone));
                    WriteVector256(output, i + 8, Avx.Subtract(Fma.MultiplyAdd(vtwo, FastSigmoid256(Avx.Multiply(vtwo, ReadVector256(input, i + 8))), Vector256<float>.Zero), vone));
                    WriteVector256(output, i + 16, Avx.Subtract(Fma.MultiplyAdd(vtwo, FastSigmoid256(Avx.Multiply(vtwo, ReadVector256(input, i + 16))), Vector256<float>.Zero), vone));
                    WriteVector256(output, i + 24, Avx.Subtract(Fma.MultiplyAdd(vtwo, FastSigmoid256(Avx.Multiply(vtwo, ReadVector256(input, i + 24))), Vector256<float>.Zero), vone));
                }
            }

            if (Avx2.IsSupported && Fma.IsSupported && length - i >= 8)
            {
                var vone = Vector256.Create(1.0f);
                var vtwo = Vector256.Create(2.0f);
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    WriteVector256(output, i, Avx.Subtract(Avx.Multiply(vtwo, FastSigmoid256(Avx.Multiply(vtwo, ReadVector256(input, i)))), vone));
                }
            }

            for (; i < length; i++)
            {
                output[i] = MathF.Tanh(input[i]);
            }
#else
            SystemNumericsVectorBridge.Tanh(input, output);
#endif
        }

        /// <summary>
        /// Computes element-wise tanh for double precision.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void Tanh(ReadOnlySpan<double> input, Span<double> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

            int length = input.Length;

            int i = 0;

#if NET5_0_OR_GREATER
            // tanh(x) = (exp(2x) - 1) / (exp(2x) + 1). Clamp x to ±20 first:
            // tanh(±20) rounds to exactly ±1.0 in double, and an unclamped
            // x ≥ ~355 drives FastExpDouble256's 2^n reconstruction into the
            // biased-exponent-2047 (Inf) pattern, making the division
            // Inf/Inf = NaN — see GELUUnsafe(double*) for the training
            // failure this caused.
            if (Avx2.IsSupported && Fma.IsSupported && length >= 16)
            {
                var two = Vector256.Create(2.0);
                var one = Vector256.Create(1.0);
                var clampHi = Vector256.Create(20.0);
                var clampLo = Vector256.Create(-20.0);
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    for (int k = 0; k < 16; k += 4)
                    {
                        var x = Avx.Min(clampHi, Avx.Max(clampLo, ReadVector256Double(input, i + k)));
                        var e2x = FastExpDouble256(Avx.Multiply(two, x));
                        WriteVector256Double(output, i + k,
                            Avx.Divide(Avx.Subtract(e2x, one), Avx.Add(e2x, one)));
                    }
                }
            }

            if (Avx2.IsSupported && Fma.IsSupported && length - i >= 4)
            {
                var two = Vector256.Create(2.0);
                var one = Vector256.Create(1.0);
                var clampHi = Vector256.Create(20.0);
                var clampLo = Vector256.Create(-20.0);
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    var x = Avx.Min(clampHi, Avx.Max(clampLo, ReadVector256Double(input, i)));
                    var e2x = FastExpDouble256(Avx.Multiply(two, x));
                    WriteVector256Double(output, i,
                        Avx.Divide(Avx.Subtract(e2x, one), Avx.Add(e2x, one)));
                }
            }
#endif

            for (; i < length; i++)
            {
                output[i] = Math.Tanh(input[i]);
            }
        }

#if NET5_0_OR_GREATER
        /// <summary>
        /// Fast vectorized exp(x) using Cephes-style 6th-order minimax polynomial approximation.
        /// Range reduction: x = n*ln2 + r, then exp(x) = 2^n * exp(r).
#if NET8_0_OR_GREATER
        /// <summary>
        /// AVX-512 16-wide exp for softmax: the same range reduction and degree-6 Estrin polynomial as
        /// <see cref="FastExp256"/> (relative error about 1e-7, within a few ulp of MathF.Exp, for x from -87.3 up to
        /// 88.72; from -104 to -87.3 the result is the subnormal, within one subnormal step; below -104 it is 0), on 16 lanes.
        /// It used a 4-term Taylor polynomial whose relative error reaches r^4/24, about 6e-4 at |r| = ln2/2.
        /// Normalisation does not cancel that error, because it differs from element to element, so softmax
        /// and softmin drifted thousands of ulp from the reference.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static Vector512<float> FastExp512ForSoftmax(Vector512<float> x)
        {
            // As FastExp256: below -104 exp rounds to zero; from -104 to -87.3 the split 2^n yields the subnormal.
            var clampMin = Vector512.Create(-104.0f);
            var clampMax = Vector512.Create(88.7228f);
            x = Avx512F.Max(clampMin, Avx512F.Min(clampMax, x));

            var log2e = Vector512.Create(1.44269504088896341f);
            var ln2hi = Vector512.Create(0.693359375f);
            var ln2lo = Vector512.Create(-2.12194440e-4f);

            // Round-to-nearest-even. RoundScale mode 0 = nearest-even, SAE.
            var n = Avx512F.RoundScale(Avx512F.Multiply(x, log2e), 0);
            var r = Avx512F.FusedMultiplyAddNegated(n, ln2hi, x);
            r = Avx512F.FusedMultiplyAddNegated(n, ln2lo, r);

            // Degree-6 Estrin, as FastExp256: (1 + r) + (1/2 + r/6)·r² + ((1/24 + r/120) + r²/720)·r⁴
            var one = Vector512.Create(1.0f);
            var r2 = Avx512F.Multiply(r, r);
            var r4 = Avx512F.Multiply(r2, r2);
            var p01 = Avx512F.FusedMultiplyAdd(one, r, one);
            var p23 = Avx512F.FusedMultiplyAdd(Vector512.Create(0.166666666666f), r, Vector512.Create(0.5f));
            var p45 = Avx512F.FusedMultiplyAdd(Vector512.Create(0.008333333333f), r, Vector512.Create(0.041666666666f));
            var lo = Avx512F.FusedMultiplyAdd(p23, r2, p01);
            var hi = Avx512F.FusedMultiplyAdd(Vector512.Create(0.001388888888f), r2, p45);
            var poly = Avx512F.FusedMultiplyAdd(hi, r4, lo);

            // 2^n = 2^h * 2^(n-h), h = n >> 1, as FastExp256, so the lanes match it bit for bit.
            var nInt = Avx512F.ConvertToVector512Int32(n);
            var bias = Vector512.Create(127);
            var nHalf = Avx512F.ShiftRightArithmetic(nInt, 1);
            var scaleA = Avx512F.ShiftLeftLogical(Avx512F.Add(nHalf, bias), 23).AsSingle();
            var scaleB = Avx512F.ShiftLeftLogical(Avx512F.Add(Avx512F.Subtract(nInt, nHalf), bias), 23).AsSingle();
            return Avx512F.Multiply(Avx512F.Multiply(poly, scaleA), scaleB);
        }
#endif

        /// <summary>
        /// Exp for the softmax kernels: <see cref="FastExp256"/> (degree-6 polynomial, relative error about
        /// 1e-7 for x from -87.3 up to 88.72; from -104 to -87.3 the subnormal within one subnormal step; 0 below -104). It used a 4-term Taylor polynomial whose relative error reaches r^4/24, about 6e-4 at
        /// |r| = ln2/2. Normalisation does not cancel that error, because it differs from element to element,
        /// so softmax and softmin drifted thousands of ulp from the reference (#1967 sent 16-wide rows here).
        /// </summary>
        [MethodImpl(HotInline)]
        internal static Vector256<float> FastExp256ForSoftmax(Vector256<float> x) => FastExp256(x);

        /// <summary>
        /// Cephes-style fast exp for Vector256&lt;float&gt;: range reduction +
        /// 6-term Estrin polynomial. Relative error ~1e-6, suitable for any
        /// general-purpose vectorised exp, including softmax.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static Vector256<float> FastExp256(Vector256<float> x)
        {
            // Clamp to avoid inf/nan. Below -104 exp rounds to zero (it is under half the smallest subnormal, 2^-150);
            // from -104 to -87.3 the result is subnormal, which the split 2^n below produces instead of clamping it to
            // the smallest normal (exp(88.7) ~ 3.4e38 at the top).
            var clampMin = Vector256.Create(-104.0f);
            var clampMax = Vector256.Create(88.7228f);
            x = Avx.Max(clampMin, Avx.Min(clampMax, x));

            // Range reduction: n = round(x / ln2)
            var log2e = Vector256.Create(1.44269504088896341f); // 1/ln(2)
            var ln2hi = Vector256.Create(0.693359375f);          // ln(2) high part
            var ln2lo = Vector256.Create(-2.12194440e-4f);       // ln(2) low part

            // n = round(x * log2(e))
            var n = Avx.RoundToNearestInteger(Avx.Multiply(x, log2e));

            // r = x - n * ln2 (using hi/lo split for precision)
            var r = Fma.MultiplyAddNegated(n, ln2hi, x);
            r = Fma.MultiplyAddNegated(n, ln2lo, r);

            // Polynomial: exp(r) ≈ c0 + c1*r + c2*r² + c3*r³ + c4*r⁴ + c5*r⁵ + c6*r⁶
            // Estrin's scheme: group into pairs evaluated in parallel,
            // reducing serial chain from 6 FMAs to 4.
            // P(r) = (c0 + c1*r) + (c2 + c3*r)*r² + (c4 + c5*r)*r⁴ + c6*r⁶
            var r2 = Avx.Multiply(r, r);  // r²

            var c2 = Vector256.Create(0.5f);
            var c3 = Vector256.Create(0.166666666666f);  // 1/6
            var c4 = Vector256.Create(0.041666666666f);  // 1/24
            var c5 = Vector256.Create(0.008333333333f);  // 1/120
            var c6 = Vector256.Create(0.001388888888f);  // 1/720

            // Level 1: independent pairs
            var p01 = Fma.MultiplyAdd(Vector256.Create(1.0f), r, Vector256.Create(1.0f)); // c1*r + c0
            var p23 = Fma.MultiplyAdd(c3, r, c2);    // c3*r + c2
            var p45 = Fma.MultiplyAdd(c5, r, c4);    // c5*r + c4

            // Level 2: combine with r²
            var r4 = Avx.Multiply(r2, r2); // r⁴
            var lo = Fma.MultiplyAdd(p23, r2, p01);    // (c3*r+c2)*r² + (c1*r+c0)
            var hi = Fma.MultiplyAdd(c6, r2, p45);     // c6*r² + (c5*r+c4)

            // Level 3: final
            var poly = Fma.MultiplyAdd(hi, r4, lo);    // hi*r⁴ + lo

            // Reconstruct: exp(x) = 2^n * exp(r), with 2^n = 2^h * 2^(n-h), h = n >> 1, so both factors are normal
            // for n in [-150, 128]. Scaling by a power of two is exact for a normal result, so only a subnormal result
            // rounds, once, in the second product.
            var nInt = Avx.ConvertToVector256Int32(n);
            var bias = Vector256.Create(127);
            var nHalf = Avx2.ShiftRightArithmetic(nInt, 1);
            var scaleA = Avx2.ShiftLeftLogical(Avx2.Add(nHalf, bias), 23).AsSingle();
            var scaleB = Avx2.ShiftLeftLogical(Avx2.Add(Avx2.Subtract(nInt, nHalf), bias), 23).AsSingle();

            return Avx.Multiply(Avx.Multiply(poly, scaleA), scaleB);
        }

        /// <summary>
        /// Cephes-style fast exp for Vector256&lt;double&gt; (4 doubles per vector).
        /// Uses a degree-13 Taylor polynomial on the reduced range |r| &lt;= ln2/2. Its truncation error is
        /// negligible; rounding in the evaluation leaves a maximum error of about 1 ULP (1.001 ULP measured
        /// over x in [-700, 700]), so results are not correctly rounded.
        /// </summary>
        [MethodImpl(HotInline)]
        private static Vector256<double> FastExpDouble256(Vector256<double> x)
        {
            // Clamp to avoid inf/nan in polynomial — no per-vector edge-case handling
            // (edge cases are handled at the span level for Math.Exp compatibility)
            var clampMin = Vector256.Create(-708.3964185322641);
            var clampMax = Vector256.Create(709.7827128933840);
            x = Avx.Max(clampMin, Avx.Min(clampMax, x));

            // Range reduction: n = round(x / ln2)
            var log2e = Vector256.Create(1.4426950408889634);
            var ln2hi = Vector256.Create(6.93145751953125E-1);
            var ln2lo = Vector256.Create(1.42860682030941723212E-6);

            var n = Avx.RoundToNearestInteger(Avx.Multiply(x, log2e));

            // r = x - n * ln2
            var r = Fma.MultiplyAddNegated(n, ln2hi, x);
            r = Fma.MultiplyAddNegated(n, ln2lo, r);

            // Polynomial approximation of exp(r) - Cephes coefficients for double
            var c0 = Vector256.Create(1.0);
            var c1 = Vector256.Create(1.0);
            var c2 = Vector256.Create(0.5);
            var c3 = Vector256.Create(1.66666666666666019037e-1);
            var c4 = Vector256.Create(4.16666666666666019037e-2);
            var c5 = Vector256.Create(8.33333333333331438267e-3);
            var c6 = Vector256.Create(1.38888888888889347740e-3);
            var c7 = Vector256.Create(1.98412698412699105610e-4);
            var c8 = Vector256.Create(2.48015873015875132200e-5);
            var c9 = Vector256.Create(2.75573192239844089230e-6);
            var c10 = Vector256.Create(2.75573192239332268710e-7);
            var c11 = Vector256.Create(2.50521083854417187751e-8);
            var c12 = Vector256.Create(2.08767569878680989792e-9);
            var c13 = Vector256.Create(1.60590438368216145994e-10);

            var poly = Fma.MultiplyAdd(c13, r, c12);
            poly = Fma.MultiplyAdd(poly, r, c11);
            poly = Fma.MultiplyAdd(poly, r, c10);
            poly = Fma.MultiplyAdd(poly, r, c9);
            poly = Fma.MultiplyAdd(poly, r, c8);
            poly = Fma.MultiplyAdd(poly, r, c7);
            poly = Fma.MultiplyAdd(poly, r, c6);
            poly = Fma.MultiplyAdd(poly, r, c5);
            poly = Fma.MultiplyAdd(poly, r, c4);
            poly = Fma.MultiplyAdd(poly, r, c3);
            poly = Fma.MultiplyAdd(poly, r, c2);
            poly = Fma.MultiplyAdd(poly, r, c1);
            poly = Fma.MultiplyAdd(poly, r, c0);

            // Reconstruct: 2^n * exp(r) using IEEE 754 double exponent manipulation
            // Double bias = 1023, exponent at bits 52-62
            var nLong = Avx2.ConvertToVector256Int64(Avx.ConvertToVector128Int32(n));
            var pow2n = Avx2.Add(nLong, Vector256.Create(1023L));
            pow2n = Avx2.ShiftLeftLogical(pow2n, 52);
            var scale = pow2n.AsDouble();

            return Avx.Multiply(poly, scale);
        }

        /// <summary>
        /// Cephes-style fast log(x) for Vector256&lt;double&gt; (4 doubles per vector).
        /// Decomposes x = 2^e * m (0.5 &lt;= m &lt; 1.0), then log(x) = e*ln2 + log(m).
        /// Uses 7th-order Padé-like rational approximation for log(m) on [sqrt(0.5), sqrt(2)].
        /// Relative error ~1e-14 across the normal double range.
        /// </summary>
        [MethodImpl(HotInline)]
        private static Vector256<double> FastLogDouble256(Vector256<double> x)
        {
            // No per-vector edge-case handling — edge cases (zero, negative, NaN, inf)
            // are handled at the span level. This keeps the hot path fast.
            // Clamp to avoid log(0) producing -inf in bit manipulation
            x = Avx.Max(x, Vector256.Create(double.Epsilon));

            // Extract exponent and mantissa via integer bit manipulation
            var xi = x.AsInt64();
            // Biased exponent field (0..2047); the 1023 bias is removed after conversion to double below.
            var eLong = Avx2.ShiftRightLogical(xi, 52);
            // Mantissa: clear exponent bits, set exponent to bias (1023 << 52)
            var mantissaBits = Avx2.Or(
                Avx2.And(xi, Vector256.Create(0x000FFFFFFFFFFFFFL)),
                Vector256.Create(0x3FF0000000000000L));
            var m = mantissaBits.AsDouble();

            // Adjust range to [sqrt(0.5), sqrt(2)] for better polynomial convergence
            // If m > sqrt(2), divide by 2 and increment exponent
            var sqrt2 = Vector256.Create(1.4142135623730950488);
            var gtSqrt2 = Avx.Compare(m, sqrt2, FloatComparisonMode.OrderedGreaterThanSignaling);
            // m = gtSqrt2 ? m*0.5 : m
            var half = Vector256.Create(0.5);
            m = Avx.BlendVariable(m, Avx.Multiply(m, half), gtSqrt2);
            // e = gtSqrt2 ? e+1 : e  (add 1 via mask)
            var eMask = Avx2.And(gtSqrt2.AsInt64(), Vector256.Create(1L));
            eLong = Avx2.Add(eLong, eMask);

            // int64 -> double without leaving the vector unit: the biased exponent (0..2048) placed in the
            // mantissa of 2^52 is exactly 2^52 + eBiased, so subtracting 2^52 + 1023 yields the unbiased
            // exponent. The previous four scalar GetElement extracts per vector dominated this kernel.
            var e = Avx.Subtract(
                Avx2.Or(eLong, Vector256.Create(0x4330000000000000L)).AsDouble(),
                Vector256.Create(4503599627370496.0 + 1023.0));

            // f = m - 1.0
            var one = Vector256.Create(1.0);
            var f = Avx.Subtract(m, one);

            // Rational approximation: log(1+f) ≈ f - 0.5*f^2 + f^3 * P(f)/Q(f)
            // Using Cephes coefficients for double precision
            var f2 = Avx.Multiply(f, f);
            var f3 = Avx.Multiply(f2, f);

            // Numerator P(f) = p0 + p1*f + p2*f^2 + ... + p5*f^5
            var p0 = Vector256.Create(7.70838733755885391666e0);
            var p1 = Vector256.Create(1.79368678507819816313e1);
            var p2 = Vector256.Create(1.44989225341610930846e1);
            var p3 = Vector256.Create(4.70579119878881725854e0);
            var p4 = Vector256.Create(4.97494994976747426342e-1);
            var p5 = Vector256.Create(1.01875663804580931796e-4);

            var pVal = Fma.MultiplyAdd(p5, f, p4);
            pVal = Fma.MultiplyAdd(pVal, f, p3);
            pVal = Fma.MultiplyAdd(pVal, f, p2);
            pVal = Fma.MultiplyAdd(pVal, f, p1);
            pVal = Fma.MultiplyAdd(pVal, f, p0);

            // Denominator Q(f) = q0 + q1*f + q2*f^2 + ... + q5*f^5, monic (q5 = 1).
            //
            // These are the Cephes log.c Q table. The previous values did not belong to Cephes'
            // natural-log denominator at all, which is why this kernel returned up to 2.9e-2
            // relative error while documenting ~1e-14 — the P table was correct, so the mismatch
            // was purely in Q. Mapping: the Horner chain below evaluates
            //   f^5 + q4*f^4 + q3*f^3 + q2*f^2 + q1*f + q0
            // so q4..q0 correspond to Cephes Q[0]..Q[4] in that order.
            var q0 = Vector256.Create(2.31251620126765340583e1);   // Cephes Q[4]
            var q1 = Vector256.Create(7.11544750618563894466e1);   // Cephes Q[3]
            var q2 = Vector256.Create(8.29875266912776603211e1);   // Cephes Q[2]
            var q3 = Vector256.Create(4.52279145837532221105e1);   // Cephes Q[1]
            var q4 = Vector256.Create(1.12873587189167450590e1);   // Cephes Q[0]
            var qVal = Fma.MultiplyAdd(one, f, q4);
            qVal = Fma.MultiplyAdd(qVal, f, q3);
            qVal = Fma.MultiplyAdd(qVal, f, q2);
            qVal = Fma.MultiplyAdd(qVal, f, q1);
            qVal = Fma.MultiplyAdd(qVal, f, q0);

            // log(1+f) = f - 0.5*f^2 + f^3 * P/Q
            var logm = Avx.Add(
                Avx.Subtract(f, Avx.Multiply(half, f2)),
                Avx.Multiply(f3, Avx.Divide(pVal, qVal)));

            // log(x) = e * ln2 + log(m)
            var ln2 = Vector256.Create(0.693147180559945309417);
            var result = Fma.MultiplyAdd(e, ln2, logm);

            return result;
        }

        /// <summary>
        /// Cephes-style fast sin(x) for Vector256&lt;double&gt;.
        /// Range reduction to [-pi/2, pi/2] via j = round(x * 2/pi), then 11th-order
        /// minimax polynomial. Relative error ~1e-15 across the full double range.
        /// </summary>
        [MethodImpl(HotInline)]
        private static Vector256<double> FastSinDouble256(Vector256<double> x)
        {
            // Guard: fall back to scalar Math.Sin for |x| > 1e9 to avoid int32 overflow
            // in quadrant computation (j = round(|x| * 2/pi) must fit in int32)
            var safeLimit = Vector256.Create(1e9);
            var absX = Avx.And(x, Vector256.Create(0x7FFFFFFFFFFFFFFFL).AsDouble());
            var unsafeMask = Avx.Compare(absX, safeLimit, FloatComparisonMode.OrderedGreaterThanSignaling);
            if (Avx.MoveMask(unsafeMask) != 0)
            {
                // At least one element is too large — compute all via scalar
                return Vector256.Create(
                    Math.Sin(x.GetElement(0)), Math.Sin(x.GetElement(1)),
                    Math.Sin(x.GetElement(2)), Math.Sin(x.GetElement(3)));
            }

            // Range reduction: j = round(x / (pi/2))
            var twoOverPi = Vector256.Create(0.6366197723675814);
            var piOver2Hi = Vector256.Create(1.5707963267341256);    // pi/2 high part
            var piOver2Lo = Vector256.Create(6.077100506506192e-11); // pi/2 low part

            // Sign extraction
            var signBit = Avx2.And(x.AsInt64(), Vector256.Create(unchecked((long)0x8000000000000000L)));
            x = absX;

            // j = round(x * 2/pi)
            var j = Avx.RoundToNearestInteger(Avx.Multiply(x, twoOverPi));
            var jInt = Avx2.ConvertToVector256Int64(Avx.ConvertToVector128Int32(j));

            // r = x - j * pi/2
            var r = Fma.MultiplyAddNegated(j, piOver2Hi, x);
            r = Fma.MultiplyAddNegated(j, piOver2Lo, r);

            // Determine quadrant: if j%4 >= 2, negate result
            var quadrant = Avx2.And(jInt, Vector256.Create(3L));
            var needNeg = Avx2.CompareGreaterThan(quadrant, Vector256.Create(1L));
            var negMask = Avx2.And(needNeg, Vector256.Create(unchecked((long)0x8000000000000000L)));

            // If j%2 == 1, use cos polynomial instead of sin polynomial
            var useCosPoly = Avx2.CompareEqual(Avx2.And(jInt, Vector256.Create(1L)), Vector256.Create(1L));

            var r2 = Avx.Multiply(r, r);

            // Sin polynomial: r - r^3/6 + r^5/120 - ... (odd powers)
            var s1 = Vector256.Create(-1.66666666666666324348e-1);
            var s2 = Vector256.Create(8.33333333332248946124e-3);
            var s3 = Vector256.Create(-1.98412698298579493134e-4);
            var s4 = Vector256.Create(2.75573137070700676789e-6);
            var s5 = Vector256.Create(-2.50507602534068634195e-8);
            var s6 = Vector256.Create(1.58969099521155010221e-10);

            var sinPoly = Fma.MultiplyAdd(s6, r2, s5);
            sinPoly = Fma.MultiplyAdd(sinPoly, r2, s4);
            sinPoly = Fma.MultiplyAdd(sinPoly, r2, s3);
            sinPoly = Fma.MultiplyAdd(sinPoly, r2, s2);
            sinPoly = Fma.MultiplyAdd(sinPoly, r2, s1);
            sinPoly = Fma.MultiplyAdd(sinPoly, Avx.Multiply(r2, r), r);

            // Cos polynomial: 1 - r^2/2 + r^4/24 - ... (even powers)
            var c1 = Vector256.Create(-0.5);
            var c2 = Vector256.Create(4.16666666666666019037e-2);
            var c3 = Vector256.Create(-1.38888888888741095749e-3);
            var c4 = Vector256.Create(2.48015872894767294178e-5);
            var c5 = Vector256.Create(-2.75573143513906633035e-7);
            var c6 = Vector256.Create(2.08757232129817482790e-9);

            var cosPoly = Fma.MultiplyAdd(c6, r2, c5);
            cosPoly = Fma.MultiplyAdd(cosPoly, r2, c4);
            cosPoly = Fma.MultiplyAdd(cosPoly, r2, c3);
            cosPoly = Fma.MultiplyAdd(cosPoly, r2, c2);
            cosPoly = Fma.MultiplyAdd(cosPoly, r2, c1);
            cosPoly = Fma.MultiplyAdd(cosPoly, r2, Vector256.Create(1.0));

            // Select sin or cos polynomial based on quadrant
            var result = Avx.BlendVariable(sinPoly, cosPoly, useCosPoly.AsDouble());

            // Apply quadrant negation and original sign
            var flipBits = Avx2.Xor(negMask, signBit);
            return Avx.Xor(result, flipBits.AsDouble());
        }

        /// <summary>
        /// Cephes-style fast cos(x) for Vector256&lt;double&gt;.
        /// Uses sin(x + pi/2) identity with the FastSinDouble256 infrastructure.
        /// </summary>
        [MethodImpl(HotInline)]
        private static Vector256<double> FastCosDouble256(Vector256<double> x)
        {
            // cos(x) = sin(x + pi/2)
            var piOver2 = Vector256.Create(1.5707963267948966);
            return FastSinDouble256(Avx.Add(x, piOver2));
        }

        /// <summary>
        /// Fast vectorized sigmoid using FastExp256: sigmoid(x) = 1 / (1 + exp(-x)).
        /// Uses Cephes-style exp polynomial (~0.01% relative error) for high accuracy.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static Vector256<float> FastSigmoid256(Vector256<float> x)
        {
            // Padé [3,3] fused sigmoid: single divide, parallel P/Q computation
            return PadeSigmoid.Sigmoid8(x);
        }

        /// <summary>Fast vectorized tanh via 2*PadeSigmoid(2x) - 1.</summary>
        [MethodImpl(HotInline)]
        internal static Vector256<float> FastTanh256(Vector256<float> x)
        {
            var two = Vector256.Create(2f);
            var one = Vector256.Create(1f);
            return Avx.Subtract(Avx.Multiply(two, PadeSigmoid.Sigmoid8(Avx.Multiply(two, x))), one);
        }

        /// <summary>
        /// Fast vectorized natural logarithm using Cephes-style polynomial.
        /// Decomposes x = 2^n * m (1 &lt;= m &lt; 2), then log(x) = n*ln(2) + log(m).
        /// Uses a minimax polynomial to approximate log(m) on [1, 2].
        /// </summary>
        [MethodImpl(HotInline)]
        internal static Vector256<float> FastLog256(Vector256<float> x)
        {
            // Extract exponent: n = floor(log2(x))
            // IEEE 754 float: [sign:1][exponent:8][mantissa:23], bias = 127
            var vone = Vector256.Create(1.0f);
            var vzero = Vector256<float>.Zero;

            // Preserve special values: log(0)=-inf, log(negative)=NaN, log(+inf)=+inf, log(NaN)=NaN
            var zeroMask = Avx.CompareEqual(x, vzero);
            var negativeMask = Avx.CompareLessThan(x, vzero);
            var infMask = Avx.CompareEqual(x, Vector256.Create(float.PositiveInfinity));
            var nanMask = Avx.CompareNotEqual(x, x); // NaN != NaN
            var minNormPos = Vector256.Create(1.17549435e-38f); // smallest normal float

            // Clamp denormals to minimum normal positive for mantissa extraction
            x = Avx.Max(x, minNormPos);

            // Extract exponent as integer
            var xi = x.AsInt32();
            var exponent = Avx2.ShiftRightArithmetic(xi, 23);
            exponent = Avx2.Subtract(exponent, Vector256.Create(127));
            var e = Avx.ConvertToVector256Single(exponent);

            // Extract mantissa and set exponent to 0 (result in [1, 2))
            var mantissaMask = Vector256.Create(0x007FFFFF);
            var m = Avx2.Or(Avx2.And(xi, mantissaMask), Vector256.Create(0x3F800000)).AsSingle();

            // Adjust range to [0.5, 1) for better polynomial conditioning
            // If m > sqrt(2), divide by 2 and increment exponent
            var sqrt2 = Vector256.Create(1.4142135623730951f);
            var needAdjust = Avx.CompareGreaterThan(m, sqrt2);
            // Conditionally halve m and add 1 to e
            m = Avx.BlendVariable(m, Avx.Multiply(m, Vector256.Create(0.5f)), needAdjust);
            e = Avx.BlendVariable(e, Avx.Add(e, vone), needAdjust);

            // Now m is in [sqrt(2)/2, sqrt(2)] ~= [0.707, 1.414]
            // Compute f = m - 1 (so f is near 0)
            var f = Avx.Subtract(m, vone);

            // Polynomial approximation of log(1+f) using Horner's form
            // Coefficients from Cephes library (minimax on [0, 0.5])
            var p0 = Vector256.Create(7.0376836292e-2f);
            var p1 = Vector256.Create(-1.1514610310e-1f);
            var p2 = Vector256.Create(1.1676998740e-1f);
            var p3 = Vector256.Create(-1.2420140846e-1f);
            var p4 = Vector256.Create(1.4249322787e-1f);
            var p5 = Vector256.Create(-1.6668057665e-1f);
            var p6 = Vector256.Create(2.0000714765e-1f);
            var p7 = Vector256.Create(-2.4999993993e-1f);
            var p8 = Vector256.Create(3.3333331174e-1f);

            var f2 = Avx.Multiply(f, f);

            var poly = Fma.MultiplyAdd(p0, f, p1);
            poly = Fma.MultiplyAdd(poly, f, p2);
            poly = Fma.MultiplyAdd(poly, f, p3);
            poly = Fma.MultiplyAdd(poly, f, p4);
            poly = Fma.MultiplyAdd(poly, f, p5);
            poly = Fma.MultiplyAdd(poly, f, p6);
            poly = Fma.MultiplyAdd(poly, f, p7);
            poly = Fma.MultiplyAdd(poly, f, p8);
            poly = Avx.Multiply(poly, Avx.Multiply(f2, f)); // poly * f^3

            // log(x) = e * ln(2) + f + poly - 0.5 * f^2
            var ln2 = Vector256.Create(0.6931471805599453f);
            var halfF2 = Avx.Multiply(Vector256.Create(0.5f), f2);
            var result = Fma.MultiplyAdd(e, ln2, f);
            result = Avx.Add(result, poly);
            result = Avx.Subtract(result, halfF2);

            // Restore special values: log(0) = -inf, log(negative) = NaN, log(+inf) = +inf, log(NaN) = NaN
            result = Avx.BlendVariable(result, Vector256.Create(float.NegativeInfinity), zeroMask);
            result = Avx.BlendVariable(result, Vector256.Create(float.NaN), negativeMask);
            result = Avx.BlendVariable(result, Vector256.Create(float.PositiveInfinity), infMask);
            result = Avx.BlendVariable(result, Vector256.Create(float.NaN), nanMask);

            return result;
        }

        /// <summary>
        /// Cephes-style fast sin(x) for Vector256&lt;float&gt; (8 floats per vector).
        /// Range reduction to [-pi/2, pi/2] via j = round(x * 2/pi), then 5th-order minimax.
        /// Relative error ~1e-7 across the full float range.
        /// </summary>
        [MethodImpl(HotInline)]
        private static Vector256<float> FastSin256(Vector256<float> x)
        {
            // Guard: fall back to scalar for |x| > 1e6 to avoid int32 overflow in quadrant
            var absX = Avx.And(x, Vector256.Create(0x7FFFFFFF).AsSingle());
            var unsafeMask = Avx.Compare(absX, Vector256.Create(1e6f), FloatComparisonMode.OrderedGreaterThanSignaling);
            if (Avx.MoveMask(unsafeMask) != 0)
            {
                return Vector256.Create(
                    MathF.Sin(x.GetElement(0)), MathF.Sin(x.GetElement(1)),
                    MathF.Sin(x.GetElement(2)), MathF.Sin(x.GetElement(3)),
                    MathF.Sin(x.GetElement(4)), MathF.Sin(x.GetElement(5)),
                    MathF.Sin(x.GetElement(6)), MathF.Sin(x.GetElement(7)));
            }

            var twoOverPi = Vector256.Create(0.6366197723675814f);
            var piOver2Hi = Vector256.Create(1.5707963267341256f);
            var piOver2Lo = Vector256.Create(6.077100506303966e-11f);

            // Extract sign and work with abs(x)
            var signBit = Avx2.And(x.AsInt32(), Vector256.Create(unchecked((int)0x80000000)));
            x = absX;

            // j = round(x * 2/pi)
            var j = Avx.RoundToNearestInteger(Avx.Multiply(x, twoOverPi));
            var jInt = Avx.ConvertToVector256Int32(j);

            // r = x - j * pi/2
            var r = Fma.MultiplyAddNegated(j, piOver2Hi, x);
            r = Fma.MultiplyAddNegated(j, piOver2Lo, r);

            // Quadrant: if j%4 >= 2, negate
            var quadrant = Avx2.And(jInt, Vector256.Create(3));
            var needNeg = Avx2.CompareGreaterThan(quadrant, Vector256.Create(1));
            var negMask = Avx2.And(needNeg, Vector256.Create(unchecked((int)0x80000000)));

            // If j%2 == 1, use cos polynomial
            var useCosPoly = Avx2.CompareEqual(Avx2.And(jInt, Vector256.Create(1)), Vector256.Create(1));

            var r2 = Avx.Multiply(r, r);

            // Sin polynomial (odd): r - r^3/6 + r^5/120 - r^7/5040
            var s1 = Vector256.Create(-1.6666654611e-1f);
            var s2 = Vector256.Create(8.3321608736e-3f);
            var s3 = Vector256.Create(-1.9515295891e-4f);

            var sinP = Fma.MultiplyAdd(s3, r2, s2);
            sinP = Fma.MultiplyAdd(sinP, r2, s1);
            sinP = Fma.MultiplyAdd(sinP, Avx.Multiply(r2, r), r);

            // Cos polynomial (even): 1 - r^2/2 + r^4/24 - r^6/720
            var c1 = Vector256.Create(-0.5f);
            var c2 = Vector256.Create(4.1666638908e-2f);
            var c3 = Vector256.Create(-1.3888377460e-3f);

            var cosP = Fma.MultiplyAdd(c3, r2, c2);
            cosP = Fma.MultiplyAdd(cosP, r2, c1);
            cosP = Fma.MultiplyAdd(cosP, r2, Vector256.Create(1.0f));

            // Select sin or cos polynomial
            var result2 = Avx.BlendVariable(sinP, cosP, useCosPoly.AsSingle());

            // Apply negation and original sign
            var flipBits = Avx2.Xor(negMask, signBit);
            return Avx.Xor(result2, flipBits.AsSingle());
        }

        /// <summary>
        /// Cephes-style fast cos(x) for Vector256&lt;float&gt;.
        /// cos(x) = sin(x + pi/2).
        /// </summary>
        [MethodImpl(HotInline)]
        private static Vector256<float> FastCos256(Vector256<float> x)
        {
            return FastSin256(Avx.Add(x, Vector256.Create(1.5707963267948966f)));
        }
#endif

        /// <summary>
        /// Computes LeakyReLU element-wise using SIMD: max(alpha * x, x).
        /// Uses AVX/SSE for vectorized comparison and blending when available.
        /// </summary>
        [MethodImpl(HotInline)]
        public static void LeakyReLU(ReadOnlySpan<float> input, float alpha, Span<float> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            int length = output.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 8)
            {
                var vzero = Vector256<float>.Zero;
                var valpha = Vector256.Create(alpha);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var v = ReadVector256(input, i);
                    // LeakyReLU: x > 0 ? x : alpha * x
                    var mask = Avx.CompareGreaterThan(v, vzero);
                    var scaled = Avx.Multiply(v, valpha);
                    WriteVector256(output, i, Avx.BlendVariable(scaled, v, mask));
                }
            }
            else if (Sse.IsSupported && length >= 4)
            {
                var vzero = Vector128<float>.Zero;
                var valpha = Vector128.Create(alpha);
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var v = ReadVector128(input, i);
                    var mask = Sse.CompareGreaterThan(v, vzero);
                    var scaled = Sse.Multiply(v, valpha);
                    WriteVector128(output, i, Sse41.IsSupported
                        ? Sse41.BlendVariable(scaled, v, mask)
                        : Sse.Or(Sse.And(mask, v), Sse.AndNot(mask, scaled)));
                }
            }
            else if (AdvSimd.IsSupported && length >= 4)
            {
                var vzero = Vector128<float>.Zero;
                var valpha = Vector128.Create(alpha);
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var v = ReadVector128(input, i);
                    var mask = AdvSimd.CompareGreaterThan(v, vzero);
                    var scaled = AdvSimd.Multiply(v, valpha);
                    WriteVector128(output, i, AdvSimd.BitwiseSelect(mask, v, scaled));
                }
            }

            for (; i < length; i++)
            {
                output[i] = input[i] > 0f ? input[i] : alpha * input[i];
            }
#else
            SystemNumericsVectorBridge.LeakyReLU(input, alpha, output);
#endif
        }

        /// <summary>
        /// Computes GELU (Gaussian Error Linear Unit) element-wise.
        /// Uses approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        /// Optimized using SIMD vectorization where available.
        /// </summary>
        [MethodImpl(HotInline)]
        public static void GELU(ReadOnlySpan<float> input, Span<float> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            // Constants for GELU approximation
            const float sqrt2OverPi = 0.7978845608028654f;
            const float coeff = 0.044715f;
            const float half = 0.5f;

            int length = output.Length;
            int i = 0;

            // FastSigmoid256 (PadeSigmoid.Sigmoid8) runs Avx2 intrinsics unguarded: AVX+FMA is not enough.
            if (Avx2.IsSupported && Fma.IsSupported && length >= 8)
            {
                var vSqrt2OverPi = Vector256.Create(sqrt2OverPi);
                var vCoeff = Vector256.Create(coeff);
                var vHalf = Vector256.Create(half);
                var vOne = Vector256.Create(1.0f);
                var vTwo = Vector256.Create(2.0f);

                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var x = ReadVector256(input, i);
                    var x_cubed = Avx.Multiply(Avx.Multiply(x, x), x);
                    var inner = Fma.MultiplyAdd(vCoeff, x_cubed, x);
                    var tanh_arg = Avx.Multiply(vSqrt2OverPi, inner);
                    // tanh(z) = 2*sigmoid(2z) - 1 using FastSigmoid256 (Cephes exp, ~0.01% error)
                    var tanh_val = Avx.Subtract(Avx.Multiply(vTwo, FastSigmoid256(Avx.Multiply(vTwo, tanh_arg))), vOne);
                    WriteVector256(output, i, Avx.Multiply(Avx.Multiply(vHalf, x), Avx.Add(vOne, tanh_val)));
                }
            }

            // Scalar implementation for remaining elements
            for (; i < length; i++)
            {
                float x = input[i];
                float x_cubed = x * x * x;
                float inner = x + coeff * x_cubed;
                float tanh_arg = sqrt2OverPi * inner;
                float tanh_val = MathF.Tanh(tanh_arg);
                output[i] = half * x * (1f + tanh_val);
            }
#else
            // net471: BCL Vector<float> GELU (tanh approximation) — audit-2026-05 phase 5 slice 2.
            SystemNumericsVectorBridge.GELU(input, output);
#endif
        }

        /// <summary>
        /// Computes Mish activation element-wise: x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x))).
        /// Uses our own fast Exp/Log/Tanh kernels for maximum throughput.
        /// </summary>
        [MethodImpl(HotInline)]
        public static void Mish(ReadOnlySpan<float> input, Span<float> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

            int length = output.Length;

            // Use our own fast SIMD kernels: Mish(x) = x * tanh(softplus(x))
            float[] tempBuf = ArrayPool<float>.Shared.Rent(length);
            float[] temp2Buf = ArrayPool<float>.Shared.Rent(length);
            try
            {
                var temp = tempBuf.AsSpan(0, length);
                var temp2 = temp2Buf.AsSpan(0, length);

                // Step 1: temp = exp(x)
                Exp(input, temp);
                // Step 2: temp = 1 + exp(x)
                for (int j = 0; j < length; j++)
                    temp[j] += 1f;
                // Step 3: temp = log(1 + exp(x)) = softplus(x) — uses SIMD log
                Log(temp, temp);
                // Step 4: clamp softplus for large x (softplus(x) ≈ x when x > 20)
                for (int j = 0; j < length; j++)
                {
                    if (input[j] > 20f) temp[j] = input[j];
                }
                // Step 5: temp2 = tanh(softplus(x))
                Tanh(temp, temp2);
                // Step 6: output = x * tanh(softplus(x))
                VectorMultiply(input, temp2, output);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(tempBuf);
                ArrayPool<float>.Shared.Return(temp2Buf);
            }
        }

        /// <summary>
        /// Computes Swish/SiLU activation element-wise: x * sigmoid(x).
        /// Uses our own fast Sigmoid and VectorMultiply kernels.
        /// </summary>
        [MethodImpl(HotInline)]
        public static void Swish(ReadOnlySpan<float> input, Span<float> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

            int length = output.Length;

            float[] tempBuf = ArrayPool<float>.Shared.Rent(length);
            try
            {
                var temp = tempBuf.AsSpan(0, length);
                Sigmoid(input, temp);
                VectorMultiply(input, temp, output);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(tempBuf);
            }
        }

        /// <summary>
        /// Computes ELU (Exponential Linear Unit) element-wise: x if x > 0, alpha * (exp(x) - 1) otherwise.
        /// Uses FastExp256 for vectorized exp computation.
        /// </summary>
        [MethodImpl(HotInline)]
        public static void ELU(ReadOnlySpan<float> input, float alpha, Span<float> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            int length = output.Length;
            int i = 0;

            if (Avx2.IsSupported && Fma.IsSupported && length >= 8)
            {
                var vzero = Vector256<float>.Zero;
                var valpha = Vector256.Create(alpha);
                var vone = Vector256.Create(1.0f);
                int simdLength = length & ~7;

                for (; i < simdLength; i += 8)
                {
                    var x = ReadVector256(input, i);
                    var expx = FastExp256(x);
                    // negative path: alpha * (exp(x) - 1)
                    var negResult = Avx.Multiply(valpha, Avx.Subtract(expx, vone));
                    // mask: x > 0
                    var mask = Avx.CompareGreaterThan(x, vzero);
                    // blend: positive keeps x, negative gets alpha*(exp(x)-1)
                    WriteVector256(output, i, Avx.BlendVariable(negResult, x, mask));
                }
            }

            // Scalar fallback
            for (; i < length; i++)
            {
                float x = input[i];
                if (x > 0f)
                {
                    output[i] = x;
                }
                else
                {
                    output[i] = alpha * (MathF.Exp(x) - 1f);
                }
            }
#else
            // net471: BCL Vector<float> ELU — audit-2026-05 phase 5 slice 2.
            SystemNumericsVectorBridge.ELU(input, alpha, output);
#endif
        }

        [MethodImpl(HotInline)]
        public static float Sum(ReadOnlySpan<float> data)
        {
#if NET5_0_OR_GREATER
            int length = data.Length;
            int i = 0;
            float sum = 0f;

            if (Avx.IsSupported && length >= 32)
            {
                // 4-way parallel accumulation to hide add latency (3 cycles on Zen2)
                var vsum0 = Vector256<float>.Zero;
                var vsum1 = Vector256<float>.Zero;
                var vsum2 = Vector256<float>.Zero;
                var vsum3 = Vector256<float>.Zero;
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    vsum0 = Avx.Add(vsum0, ReadVector256(data, i));
                    vsum1 = Avx.Add(vsum1, ReadVector256(data, i + 8));
                    vsum2 = Avx.Add(vsum2, ReadVector256(data, i + 16));
                    vsum3 = Avx.Add(vsum3, ReadVector256(data, i + 24));
                }
                // Reduce 4 accumulators
                vsum0 = Avx.Add(Avx.Add(vsum0, vsum1), Avx.Add(vsum2, vsum3));
                sum += HorizontalSum(vsum0);
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                var vsum = Vector256<float>.Zero;
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    vsum = Avx.Add(vsum, ReadVector256(data, i));
                }
                sum += HorizontalSum(vsum);
            }
            else if (Sse.IsSupported && length - i >= 4)
            {
                var vsum = Vector128<float>.Zero;
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    vsum = Sse.Add(vsum, ReadVector128(data, i));
                }

                sum += HorizontalSum(vsum);
            }
            else if (AdvSimd.IsSupported && length >= 4)
            {
                var vsum = Vector128<float>.Zero;
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    vsum = AdvSimd.Add(vsum, ReadVector128(data, i));
                }

                sum += HorizontalSum(vsum);
            }

            for (; i < length; i++)
            {
                sum += data[i];
            }

            return sum;
#else
            return SystemNumericsVectorBridge.Sum(data);
#endif
        }

        /// <summary>
        /// Computes element-wise floor (largest integer less than or equal to each element).
        /// Uses AVX/SSE4.1 intrinsics when available, otherwise falls back to scalar Math.Floor.
        /// </summary>
        /// <param name="input">Source span of float values.</param>
        /// <param name="output">Destination span for floor results.</param>
        /// <exception cref="ArgumentException">Thrown when input and output lengths differ.</exception>
        [MethodImpl(HotInline)]
        public static void Floor(ReadOnlySpan<float> input, Span<float> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

            int length = output.Length;
            int i = 0;

#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 8)
            {
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var v = ReadVector256(input, i);
                    WriteVector256(output, i, Avx.Floor(v));
                }
            }
            else if (Sse41.IsSupported && length >= 4)
            {
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var v = ReadVector128(input, i);
                    WriteVector128(output, i, Sse41.Floor(v));
                }
            }
            else if (AdvSimd.Arm64.IsSupported && length >= 4)
            {
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var v = ReadVector128(input, i);
                    WriteVector128(output, i, AdvSimd.RoundToNegativeInfinity(v));
                }
            }
#endif

            // Scalar fallback for remaining elements or when SIMD not available
            for (; i < length; i++)
            {
#if NET5_0_OR_GREATER
                output[i] = MathF.Floor(input[i]);
#else
                output[i] = (float)Math.Floor(input[i]);
#endif
            }
        }

        /// <summary>
        /// Computes element-wise ceiling (smallest integer greater than or equal to each element).
        /// Uses AVX/SSE4.1 intrinsics when available, otherwise falls back to scalar Math.Ceiling.
        /// </summary>
        /// <param name="input">Source span of float values.</param>
        /// <param name="output">Destination span for ceiling results.</param>
        /// <exception cref="ArgumentException">Thrown when input and output lengths differ.</exception>
        [MethodImpl(HotInline)]
        public static void Ceiling(ReadOnlySpan<float> input, Span<float> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

            int length = output.Length;
            int i = 0;

#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 8)
            {
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var v = ReadVector256(input, i);
                    WriteVector256(output, i, Avx.Ceiling(v));
                }
            }
            else if (Sse41.IsSupported && length >= 4)
            {
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var v = ReadVector128(input, i);
                    WriteVector128(output, i, Sse41.Ceiling(v));
                }
            }
            else if (AdvSimd.Arm64.IsSupported && length >= 4)
            {
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var v = ReadVector128(input, i);
                    WriteVector128(output, i, AdvSimd.RoundToPositiveInfinity(v));
                }
            }
#endif

            // Scalar fallback for remaining elements or when SIMD not available
            for (; i < length; i++)
            {
#if NET5_0_OR_GREATER
                output[i] = MathF.Ceiling(input[i]);
#else
                output[i] = (float)Math.Ceiling(input[i]);
#endif
            }
        }

        /// <summary>
        /// Computes element-wise fractional part (x - floor(x)).
        /// Uses SIMD floor operation and subtraction when available.
        /// </summary>
        /// <param name="input">Source span of float values.</param>
        /// <param name="output">Destination span for fractional part results.</param>
        /// <exception cref="ArgumentException">Thrown when input and output lengths differ.</exception>
        [MethodImpl(HotInline)]
        public static void Frac(ReadOnlySpan<float> input, Span<float> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

            int length = output.Length;
            int i = 0;

#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 8)
            {
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var v = ReadVector256(input, i);
                    var floored = Avx.Floor(v);
                    WriteVector256(output, i, Avx.Subtract(v, floored));
                }
            }
            else if (Sse41.IsSupported && length >= 4)
            {
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var v = ReadVector128(input, i);
                    var floored = Sse41.Floor(v);
                    WriteVector128(output, i, Sse.Subtract(v, floored));
                }
            }
            else if (AdvSimd.Arm64.IsSupported && length >= 4)
            {
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var v = ReadVector128(input, i);
                    var floored = AdvSimd.RoundToNegativeInfinity(v);
                    WriteVector128(output, i, AdvSimd.Subtract(v, floored));
                }
            }
#endif

            // Scalar fallback for remaining elements or when SIMD not available
            for (; i < length; i++)
            {
#if NET5_0_OR_GREATER
                output[i] = input[i] - MathF.Floor(input[i]);
#else
                output[i] = input[i] - (float)Math.Floor(input[i]);
#endif
            }
        }

        /// <summary>
        /// Computes element-wise floor for double-precision values.
        /// Uses AVX intrinsics when available, otherwise falls back to scalar Math.Floor.
        /// </summary>
        /// <param name="input">Source span of double values.</param>
        /// <param name="output">Destination span for floor results.</param>
        /// <exception cref="ArgumentException">Thrown when input and output lengths differ.</exception>
        [MethodImpl(HotInline)]
        public static void Floor(ReadOnlySpan<double> input, Span<double> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

            int length = output.Length;
            int i = 0;

#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 4)
            {
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var v = ReadVector256Double(input, i);
                    WriteVector256Double(output, i, Avx.Floor(v));
                }
            }
            else if (Sse41.IsSupported && length >= 2)
            {
                int simdLength = length & ~1;
                for (; i < simdLength; i += 2)
                {
                    var v = ReadVector128Double(input, i);
                    WriteVector128Double(output, i, Sse41.Floor(v));
                }
            }
            else if (AdvSimd.Arm64.IsSupported && length >= 2)
            {
                int simdLength = length & ~1;
                for (; i < simdLength; i += 2)
                {
                    var v = ReadVector128Double(input, i);
                    WriteVector128Double(output, i, AdvSimd.Arm64.Floor(v));
                }
            }
#endif

            // Scalar fallback for remaining elements or when SIMD not available
            for (; i < length; i++)
            {
                output[i] = Math.Floor(input[i]);
            }
        }

        /// <summary>
        /// Computes element-wise ceiling for double-precision values.
        /// Uses AVX intrinsics when available, otherwise falls back to scalar Math.Ceiling.
        /// </summary>
        /// <param name="input">Source span of double values.</param>
        /// <param name="output">Destination span for ceiling results.</param>
        /// <exception cref="ArgumentException">Thrown when input and output lengths differ.</exception>
        [MethodImpl(HotInline)]
        public static void Ceiling(ReadOnlySpan<double> input, Span<double> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

            int length = output.Length;
            int i = 0;

#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 4)
            {
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var v = ReadVector256Double(input, i);
                    WriteVector256Double(output, i, Avx.Ceiling(v));
                }
            }
            else if (Sse41.IsSupported && length >= 2)
            {
                int simdLength = length & ~1;
                for (; i < simdLength; i += 2)
                {
                    var v = ReadVector128Double(input, i);
                    WriteVector128Double(output, i, Sse41.Ceiling(v));
                }
            }
            else if (AdvSimd.Arm64.IsSupported && length >= 2)
            {
                int simdLength = length & ~1;
                for (; i < simdLength; i += 2)
                {
                    var v = ReadVector128Double(input, i);
                    WriteVector128Double(output, i, AdvSimd.Arm64.Ceiling(v));
                }
            }
#endif

            // Scalar fallback for remaining elements or when SIMD not available
            for (; i < length; i++)
            {
                output[i] = Math.Ceiling(input[i]);
            }
        }

        /// <summary>
        /// Computes element-wise fractional part for double-precision values.
        /// </summary>
        /// <param name="input">Source span of double values.</param>
        /// <param name="output">Destination span for fractional part results.</param>
        /// <exception cref="ArgumentException">Thrown when input and output lengths differ.</exception>
        [MethodImpl(HotInline)]
        public static void Frac(ReadOnlySpan<double> input, Span<double> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

            int length = output.Length;
            int i = 0;

#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 4)
            {
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var v = ReadVector256Double(input, i);
                    var floored = Avx.Floor(v);
                    WriteVector256Double(output, i, Avx.Subtract(v, floored));
                }
            }
            else if (Sse41.IsSupported && length >= 2)
            {
                int simdLength = length & ~1;
                for (; i < simdLength; i += 2)
                {
                    var v = ReadVector128Double(input, i);
                    var floored = Sse41.Floor(v);
                    WriteVector128Double(output, i, Sse2.Subtract(v, floored));
                }
            }
            else if (AdvSimd.Arm64.IsSupported && length >= 2)
            {
                int simdLength = length & ~1;
                for (; i < simdLength; i += 2)
                {
                    var v = ReadVector128Double(input, i);
                    var floored = AdvSimd.Arm64.Floor(v);
                    WriteVector128Double(output, i, AdvSimd.Arm64.Subtract(v, floored));
                }
            }
#endif

            // Scalar fallback for remaining elements or when SIMD not available
            for (; i < length; i++)
            {
                output[i] = input[i] - Math.Floor(input[i]);
            }
        }

        /// <summary>
        /// Computes element-wise sine for single-precision values.
        /// </summary>
        /// <param name="input">Source span of float values in radians.</param>
        /// <param name="output">Destination span for sine results.</param>
        /// <exception cref="ArgumentException">Thrown when input and output lengths differ.</exception>
        [MethodImpl(HotInline)]
        public static void Sin(ReadOnlySpan<float> input, Span<float> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            int length = input.Length;
            int i = 0;

            if (Avx2.IsSupported && Fma.IsSupported && length >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    WriteVector256(output, i, FastSin256(ReadVector256(input, i)));
                }
            }

            for (; i < length; i++)
            {
                output[i] = MathF.Sin(input[i]);
            }
#else
            SystemNumericsVectorBridge.Sin(input, output);
#endif
        }

        /// <summary>
        /// Computes element-wise cosine for single-precision values.
        /// </summary>
        /// <param name="input">Source span of float values in radians.</param>
        /// <param name="output">Destination span for cosine results.</param>
        /// <exception cref="ArgumentException">Thrown when input and output lengths differ.</exception>
        [MethodImpl(HotInline)]
        public static void Cos(ReadOnlySpan<float> input, Span<float> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            int length = input.Length;
            int i = 0;

            if (Avx2.IsSupported && Fma.IsSupported && length >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    WriteVector256(output, i, FastCos256(ReadVector256(input, i)));
                }
            }

            for (; i < length; i++)
            {
                output[i] = MathF.Cos(input[i]);
            }
#else
            SystemNumericsVectorBridge.Cos(input, output);
#endif
        }

        /// <summary>
        /// Computes element-wise sine and cosine simultaneously for single-precision values.
        /// More efficient than computing sin and cos separately.
        /// </summary>
        /// <param name="input">Source span of float values in radians.</param>
        /// <param name="sinOutput">Destination span for sine results.</param>
        /// <param name="cosOutput">Destination span for cosine results.</param>
        /// <exception cref="ArgumentException">Thrown when span lengths differ.</exception>
        [MethodImpl(HotInline)]
        public static void SinCos(ReadOnlySpan<float> input, Span<float> sinOutput, Span<float> cosOutput)
        {
            if (input.Length != sinOutput.Length || input.Length != cosOutput.Length)
            {
                throw new ArgumentException("All spans must have the same length.");
            }

            int length = input.Length;
            int i = 0;

#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    var x = ReadVector256(input, i);
                    WriteVector256(sinOutput, i, FastSin256(x));
                    WriteVector256(cosOutput, i, FastCos256(x));
                }
            }
#endif

            for (; i < length; i++)
            {
#if NET5_0_OR_GREATER
                (sinOutput[i], cosOutput[i]) = MathF.SinCos(input[i]);
#else
                sinOutput[i] = (float)Math.Sin(input[i]);
                cosOutput[i] = (float)Math.Cos(input[i]);
#endif
            }
        }

        /// <summary>
        /// Computes element-wise sine for double-precision values.
        /// </summary>
        /// <param name="input">Source span of double values in radians.</param>
        /// <param name="output">Destination span for sine results.</param>
        /// <exception cref="ArgumentException">Thrown when input and output lengths differ.</exception>
        [MethodImpl(HotInline)]
        public static void Sin(ReadOnlySpan<double> input, Span<double> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

            int length = input.Length;
            int i = 0;

#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    WriteVector256Double(output, i,
                        FastSinDouble256(ReadVector256Double(input, i)));
                }
            }
#endif

            for (; i < length; i++)
            {
                output[i] = Math.Sin(input[i]);
            }
        }

        /// <summary>
        /// Computes element-wise cosine for double-precision values.
        /// </summary>
        /// <param name="input">Source span of double values in radians.</param>
        /// <param name="output">Destination span for cosine results.</param>
        /// <exception cref="ArgumentException">Thrown when input and output lengths differ.</exception>
        [MethodImpl(HotInline)]
        public static void Cos(ReadOnlySpan<double> input, Span<double> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

            int length = input.Length;
            int i = 0;

#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    WriteVector256Double(output, i,
                        FastCosDouble256(ReadVector256Double(input, i)));
                }
            }
#endif

            for (; i < length; i++)
            {
                output[i] = Math.Cos(input[i]);
            }
        }

        /// <summary>
        /// Computes element-wise sine and cosine simultaneously for double-precision values.
        /// More efficient than computing sin and cos separately.
        /// </summary>
        /// <param name="input">Source span of double values in radians.</param>
        /// <param name="sinOutput">Destination span for sine results.</param>
        /// <param name="cosOutput">Destination span for cosine results.</param>
        /// <exception cref="ArgumentException">Thrown when span lengths differ.</exception>
        [MethodImpl(HotInline)]
        public static void SinCos(ReadOnlySpan<double> input, Span<double> sinOutput, Span<double> cosOutput)
        {
            if (input.Length != sinOutput.Length || input.Length != cosOutput.Length)
            {
                throw new ArgumentException("All spans must have the same length.");
            }

            int length = input.Length;
            int i = 0;

#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    var x = ReadVector256Double(input, i);
                    WriteVector256Double(sinOutput, i, FastSinDouble256(x));
                    WriteVector256Double(cosOutput, i, FastCosDouble256(x));
                }
            }
#endif

            for (; i < length; i++)
            {
#if NET7_0_OR_GREATER
                (sinOutput[i], cosOutput[i]) = Math.SinCos(input[i]);
#else
                sinOutput[i] = Math.Sin(input[i]);
                cosOutput[i] = Math.Cos(input[i]);
#endif
            }
        }

        #region Missing Math Kernels (Log, Sqrt, Abs, Negate, Clamp, Pow, SoftMax, Max, Min)

        /// <summary>Element-wise natural log using SIMD with Cephes-style polynomial approximation.</summary>
        [MethodImpl(HotInline)]
        public static unsafe void Log(ReadOnlySpan<float> input, Span<float> output)
        {
            if (input.Length != output.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

#if NET5_0_OR_GREATER
            int length = input.Length;
            int i = 0;

            // FastLog256 polynomial (MKL VML tested but delegate overhead negated benefit).
            if (Avx2.IsSupported && Fma.IsSupported && length >= 32)
            {
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    WriteVector256(output, i, FastLog256(ReadVector256(input, i)));
                    WriteVector256(output, i + 8, FastLog256(ReadVector256(input, i + 8)));
                    WriteVector256(output, i + 16, FastLog256(ReadVector256(input, i + 16)));
                    WriteVector256(output, i + 24, FastLog256(ReadVector256(input, i + 24)));
                }
            }

            if (Avx2.IsSupported && Fma.IsSupported && length - i >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    WriteVector256(output, i, FastLog256(ReadVector256(input, i)));
                }
            }

            for (; i < length; i++)
            {
                output[i] = MathF.Log(input[i]);
            }
#else
            // net471: BCL Vector<float> Cephes-style log — audit-2026-05 phase 5 slice 2.
            SystemNumericsVectorBridge.Log(input, output);
#endif
        }

        /// <summary>Element-wise natural log for double precision.</summary>
        [MethodImpl(HotInline)]
        public static unsafe void Log(ReadOnlySpan<double> input, Span<double> output)
        {
            if (input.Length != output.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

            int length = input.Length;

            // NOTE: TensorPrimitives.Log was tested and regressed 4× at 1M
            // elements (2,511 µs → 9,342 µs) on Ryzen 9 3950X. Keep the
            // 4× unrolled scalar Math.Log loop until the framework path
            // catches up — the JIT vectorizes Math.Log adequately.
            int i = 0;
            int unrolled = length & ~3;
            for (; i < unrolled; i += 4)
            {
                output[i] = Math.Log(input[i]);
                output[i + 1] = Math.Log(input[i + 1]);
                output[i + 2] = Math.Log(input[i + 2]);
                output[i + 3] = Math.Log(input[i + 3]);
            }
            for (; i < length; i++)
            {
                output[i] = Math.Log(input[i]);
            }
        }

        /// <summary>Element-wise log base 2 using SIMD: log2(x) = log(x) / ln(2).</summary>
        [MethodImpl(HotInline)]
        public static void Log2(ReadOnlySpan<float> input, Span<float> output)
        {
            if (input.Length != output.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

            int length = input.Length;
            int i = 0;

#if NET8_0_OR_GREATER
            // On .NET 8+, the JIT auto-vectorizes MathF.Log2 using SVML
            int unrolled = length & ~3;
            for (; i < unrolled; i += 4)
            {
                output[i] = MathF.Log2(input[i]);
                output[i + 1] = MathF.Log2(input[i + 1]);
                output[i + 2] = MathF.Log2(input[i + 2]);
                output[i + 3] = MathF.Log2(input[i + 3]);
            }
#elif NET5_0_OR_GREATER
            // On .NET 5-7, use our FastLog256 polynomial
            if (Avx2.IsSupported && Fma.IsSupported && length >= 32)
            {
                var log2e = Vector256.Create(1.44269504088896341f); // 1/ln(2) = log2(e)
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    WriteVector256(output, i, Avx.Multiply(FastLog256(ReadVector256(input, i)), log2e));
                    WriteVector256(output, i + 8, Avx.Multiply(FastLog256(ReadVector256(input, i + 8)), log2e));
                    WriteVector256(output, i + 16, Avx.Multiply(FastLog256(ReadVector256(input, i + 16)), log2e));
                    WriteVector256(output, i + 24, Avx.Multiply(FastLog256(ReadVector256(input, i + 24)), log2e));
                }
            }

            if (Avx2.IsSupported && Fma.IsSupported && length - i >= 8)
            {
                var log2e = Vector256.Create(1.44269504088896341f);
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    WriteVector256(output, i, Avx.Multiply(FastLog256(ReadVector256(input, i)), log2e));
                }
            }
#endif

            for (; i < length; i++)
            {
#if NET5_0_OR_GREATER
                output[i] = MathF.Log2(input[i]);
#else
                output[i] = (float)(Math.Log(input[i]) / Math.Log(2.0));
#endif
            }
        }

        /// <summary>Element-wise log base 2 for double precision.</summary>
        [MethodImpl(HotInline)]
        public static void Log2(ReadOnlySpan<double> input, Span<double> output)
        {
            if (input.Length != output.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

            int length = input.Length;
            int i = 0;

#if NET5_0_OR_GREATER
            // log2(x) = log(x) / ln(2) = log(x) * log2(e)
            if (Avx2.IsSupported && Fma.IsSupported && length >= 4)
            {
                var vLog2e = Vector256.Create(1.4426950408889634); // 1/ln(2)
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    var logVal = FastLogDouble256(ReadVector256Double(input, i));
                    WriteVector256Double(output, i, Avx.Multiply(logVal, vLog2e));
                }
            }
#endif

            for (; i < length; i++)
            {
#if NET5_0_OR_GREATER
                output[i] = Math.Log2(input[i]);
#else
                output[i] = Math.Log(input[i]) / Math.Log(2.0);
#endif
            }
        }

        /// <summary>Element-wise square root using AVX.</summary>
        [MethodImpl(HotInline)]
        public static void Sqrt(ReadOnlySpan<float> input, Span<float> output)
        {
            if (input.Length != output.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

#if NET5_0_OR_GREATER
            int length = input.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 8)
            {
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    WriteVector256(output, i, Avx.Sqrt(ReadVector256(input, i)));
                }
            }
            else if (Sse.IsSupported && length >= 4)
            {
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    WriteVector128(output, i, Sse.Sqrt(ReadVector128(input, i)));
                }
            }

            for (; i < length; i++)
            {
                output[i] = MathF.Sqrt(input[i]);
            }
#else
            SystemNumericsVectorBridge.Sqrt(input, output);
#endif
        }

        /// <summary>Element-wise square root for double precision.</summary>
        [MethodImpl(HotInline)]
        public static void Sqrt(ReadOnlySpan<double> input, Span<double> output)
        {
            if (input.Length != output.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

#if NET5_0_OR_GREATER
            int length = input.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 4)
            {
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    WriteVector256Double(output, i, Avx.Sqrt(ReadVector256Double(input, i)));
                }
            }

            for (; i < length; i++)
            {
                output[i] = Math.Sqrt(input[i]);
            }
#else
            SystemNumericsVectorBridge.Sqrt(input, output);
#endif
        }

        /// <summary>Element-wise absolute value using AVX bitwise AND with sign mask.</summary>
        [MethodImpl(HotInline)]
        public static void Abs(ReadOnlySpan<float> input, Span<float> output)
        {
            if (input.Length != output.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

#if NET5_0_OR_GREATER
            int length = input.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 8)
            {
                // Clear sign bit: AND with 0x7FFFFFFF
                var signMask = Vector256.Create(0x7FFFFFFF).AsSingle();
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    WriteVector256(output, i, Avx.And(ReadVector256(input, i), signMask));
                }
            }

            for (; i < length; i++)
            {
                output[i] = Math.Abs(input[i]);
            }
#else
            SystemNumericsVectorBridge.Abs(input, output);
#endif
        }

        /// <summary>Element-wise absolute value for double precision.</summary>
        [MethodImpl(HotInline)]
        public static void Abs(ReadOnlySpan<double> input, Span<double> output)
        {
            if (input.Length != output.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

#if NET5_0_OR_GREATER
            int length = input.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 4)
            {
                var signMask = Vector256.Create(0x7FFFFFFFFFFFFFFFL).AsDouble();
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    WriteVector256Double(output, i, Avx.And(ReadVector256Double(input, i), signMask));
                }
            }

            for (; i < length; i++)
            {
                output[i] = Math.Abs(input[i]);
            }
#else
            SystemNumericsVectorBridge.Abs(input, output);
#endif
        }

        /// <summary>Element-wise negation using AVX XOR with sign bit.</summary>
        [MethodImpl(HotInline)]
        public static void Negate(ReadOnlySpan<float> input, Span<float> output)
        {
            if (input.Length != output.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

#if NET5_0_OR_GREATER
            int length = input.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 8)
            {
                // IEEE negate, the sign bit flipped, as the scalar tail does. 0 - x gave +0 for +0, so the sign of a negated
                // zero depended on whether the element fell in the vector body or the tail.
                var signMask = Vector256.Create(-0.0f);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    WriteVector256(output, i, Avx.Xor(ReadVector256(input, i), signMask));
                }
            }

            for (; i < length; i++)
            {
                output[i] = -input[i];
            }
#else
            SystemNumericsVectorBridge.Negate(input, output);
#endif
        }

        /// <summary>Element-wise negation for double precision.</summary>
        [MethodImpl(HotInline)]
        public static void Negate(ReadOnlySpan<double> input, Span<double> output)
        {
            if (input.Length != output.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

#if NET5_0_OR_GREATER
            int length = input.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 4)
            {
                var signMask = Vector256.Create(-0.0); // IEEE negate, as the float overload
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    WriteVector256Double(output, i, Avx.Xor(ReadVector256Double(input, i), signMask));
                }
            }

            for (; i < length; i++)
            {
                output[i] = -input[i];
            }
#else
            SystemNumericsVectorBridge.Negate(input, output);
#endif
        }

        /// <summary>Element-wise clamp to [min, max] range.</summary>
        [MethodImpl(HotInline)]
        public static void Clamp(ReadOnlySpan<float> input, float min, float max, Span<float> output)
        {
            if (input.Length != output.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

#if NET5_0_OR_GREATER
            int length = input.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 8)
            {
                var vmin = Vector256.Create(min);
                var vmax = Vector256.Create(max);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    WriteVector256(output, i, Avx.Max(vmin, Avx.Min(vmax, ReadVector256(input, i))));
                }
            }

            for (; i < length; i++)
            {
                output[i] = input[i] < min ? min : (input[i] > max ? max : input[i]);
            }
#else
            SystemNumericsVectorBridge.Clamp(input, min, max, output);
#endif
        }

        /// <summary>Element-wise power: result[i] = base[i] ^ exp[i].</summary>
        [MethodImpl(HotInline)]
        public static void Pow(ReadOnlySpan<float> baseValues, ReadOnlySpan<float> exponents, Span<float> output)
        {
            if (baseValues.Length != exponents.Length || baseValues.Length != output.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

            int length = baseValues.Length;
            int i = 0;

#if NET5_0_OR_GREATER
            // pow(x, y) = exp(y * log(x)) — only valid for positive bases
            if (Avx2.IsSupported && Fma.IsSupported && length >= 8)
            {
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    var bases = ReadVector256(baseValues, i);
                    // Check if all bases are positive and finite — fall back to scalar for
                    // non-positive, NaN, or Infinity bases (MathF.Pow handles these correctly)
                    var nonPositive = Avx.Compare(bases, Vector256<float>.Zero, FloatComparisonMode.OrderedLessThanOrEqualSignaling);
                    var nanBases = Avx.Compare(bases, bases, FloatComparisonMode.UnorderedNotEqualSignaling);
                    var infBases = Avx.CompareEqual(bases, Vector256.Create(float.PositiveInfinity));
                    var needScalar = Avx.Or(nonPositive, Avx.Or(nanBases, infBases));
                    if (Avx.MoveMask(needScalar) != 0)
                    {
                        // Scalar fallback for this chunk
                        for (int k = i; k < i + 8; k++)
                            output[k] = MathF.Pow(baseValues[k], exponents[k]);
                        continue;
                    }
                    var logBase = FastLog256(bases);
                    var yLogX = Avx.Multiply(ReadVector256(exponents, i), logBase);
                    WriteVector256(output, i, FastExp256(yLogX));
                }
            }
#endif

            for (; i < length; i++)
            {
#if NET5_0_OR_GREATER
                output[i] = MathF.Pow(baseValues[i], exponents[i]);
#else
                output[i] = (float)Math.Pow(baseValues[i], exponents[i]);
#endif
            }
        }

        /// <summary>Element-wise power with scalar exponent: result[i] = base[i] ^ exp.</summary>
        [MethodImpl(HotInline)]
        public static void Pow(ReadOnlySpan<float> baseValues, float exponent, Span<float> output)
        {
            if (baseValues.Length != output.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

#if NET5_0_OR_GREATER
            int length = baseValues.Length;
            int i = 0;

            // pow(x, y) = exp(y * log(x)) — only valid for positive bases
            if (Avx2.IsSupported && Fma.IsSupported && length >= 8)
            {
                var vExp = Vector256.Create(exponent);
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    var bases = ReadVector256(baseValues, i);
                    var nonPositive = Avx.Compare(bases, Vector256<float>.Zero, FloatComparisonMode.OrderedLessThanOrEqualSignaling);
                    if (Avx.MoveMask(nonPositive) != 0)
                    {
                        for (int k = i; k < i + 8; k++)
                            output[k] = MathF.Pow(baseValues[k], exponent);
                        continue;
                    }
                    var logBase = FastLog256(bases);
                    WriteVector256(output, i, FastExp256(Avx.Multiply(vExp, logBase)));
                }
            }

            for (; i < length; i++)
            {
                output[i] = MathF.Pow(baseValues[i], exponent);
            }
#else
            // net471: BCL Vector<float> exp(exponent*log(x)); non-positive lanes fall to libm.
            SystemNumericsVectorBridge.Pow(baseValues, exponent, output);
#endif
        }

        /// <summary>Element-wise clamp to [min, max] range for double precision.</summary>
        [MethodImpl(HotInline)]
        public static void Clamp(ReadOnlySpan<double> input, double min, double max, Span<double> output)
        {
            if (input.Length != output.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

#if NET5_0_OR_GREATER
            int length = input.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 4)
            {
                var vmin = Vector256.Create(min);
                var vmax = Vector256.Create(max);
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    WriteVector256Double(output, i, Avx.Max(vmin, Avx.Min(vmax, ReadVector256Double(input, i))));
                }
            }

            for (; i < length; i++)
            {
                output[i] = input[i] < min ? min : (input[i] > max ? max : input[i]);
            }
#else
            SystemNumericsVectorBridge.Clamp(input, min, max, output);
#endif
        }

        /// <summary>Element-wise power with scalar exponent for double precision.</summary>
        [MethodImpl(HotInline)]
        public static void Pow(ReadOnlySpan<double> baseValues, double exponent, Span<double> output)
        {
            if (baseValues.Length != output.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

            int length = baseValues.Length;
            int i = 0;

#if NET5_0_OR_GREATER
            // pow(x, y) = exp(y * log(x)) — only valid for positive bases
            if (Avx2.IsSupported && Fma.IsSupported && length >= 4)
            {
                var vExp = Vector256.Create(exponent);
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    var bases = ReadVector256Double(baseValues, i);
                    var nonPositive = Avx.Compare(bases, Vector256<double>.Zero, FloatComparisonMode.OrderedLessThanOrEqualSignaling);
                    if (Avx.MoveMask(nonPositive) != 0)
                    {
                        for (int k = i; k < i + 4; k++)
                            output[k] = Math.Pow(baseValues[k], exponent);
                        continue;
                    }
                    var logVal = FastLogDouble256(bases);
                    WriteVector256Double(output, i, FastExpDouble256(Avx.Multiply(vExp, logVal)));
                }
            }
#endif

            for (; i < length; i++)
            {
                output[i] = Math.Pow(baseValues[i], exponent);
            }
        }

        /// <summary>
        /// Computes SoftMax: output[i] = exp(x[i] - max(x)) / sum(exp(x - max(x))).
        /// Numerically stable via max subtraction.
        /// </summary>
        [MethodImpl(HotInline)]
        public static void SoftMax(ReadOnlySpan<float> input, Span<float> output)
        {
            if (input.Length != output.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

            // Step 1: Find max for numerical stability
            float maxVal = Max(input);
            // Step 2: Compute exp(x - max)
            int length = input.Length;
            for (int i = 0; i < length; i++)
            {
                output[i] = input[i] - maxVal;
            }
            Exp(output, output);
            // Step 3: Divide by sum
            float sum = Sum(output);
            if (sum > 0)
            {
                MultiplyScalar(output, 1.0f / sum, output);
            }
        }

        /// <summary>Returns the maximum value in the span with 4-way accumulation.</summary>
        [MethodImpl(HotInline)]
        public static float Max(ReadOnlySpan<float> data)
        {
            if (data.Length == 0) throw new ArgumentException("Span must not be empty.");

#if NET5_0_OR_GREATER
            unsafe
            {
                fixed (float* pointer = data) return MaxUnsafe(pointer, data.Length);
            }
#else
            return SystemNumericsVectorBridge.Max(data);
#endif
        }

        /// <summary>Returns the minimum value in the span with 4-way accumulation.</summary>
        [MethodImpl(HotInline)]
        public static float Min(ReadOnlySpan<float> data)
        {
            if (data.Length == 0) throw new ArgumentException("Span must not be empty.");

#if NET5_0_OR_GREATER
            unsafe
            {
                fixed (float* pointer = data) return MinUnsafe(pointer, data.Length);
            }
#else
            return SystemNumericsVectorBridge.Min(data);
#endif
        }

        /// <summary>Cosine similarity: dot(a,b) / (||a|| * ||b||).</summary>
        [MethodImpl(HotInline)]
        public static float CosineSimilarity(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
        {
            if (a.Length != b.Length)
                throw new ArgumentException("Input spans must have the same length.");

            float dot = DotProduct(a, b);
            float normA = DotProduct(a, a);
            float normB = DotProduct(b, b);

#if NET5_0_OR_GREATER
            float denominator = MathF.Sqrt(normA) * MathF.Sqrt(normB);
#else
            float denominator = (float)(Math.Sqrt(normA) * Math.Sqrt(normB));
#endif
            return denominator > 0 ? dot / denominator : 0f;
        }

        #endregion

        #region Double Precision Arithmetic

        /// <summary>Element-wise addition for double precision with 4x unrolling.</summary>
        [MethodImpl(HotInline)]
        public static void VectorAdd(ReadOnlySpan<double> a, ReadOnlySpan<double> b, Span<double> result)
        {
            if (a.Length != b.Length || a.Length != result.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

#if NET5_0_OR_GREATER
            int length = result.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 16)
            {
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    WriteVector256Double(result, i, Avx.Add(ReadVector256Double(a, i), ReadVector256Double(b, i)));
                    WriteVector256Double(result, i + 4, Avx.Add(ReadVector256Double(a, i + 4), ReadVector256Double(b, i + 4)));
                    WriteVector256Double(result, i + 8, Avx.Add(ReadVector256Double(a, i + 8), ReadVector256Double(b, i + 8)));
                    WriteVector256Double(result, i + 12, Avx.Add(ReadVector256Double(a, i + 12), ReadVector256Double(b, i + 12)));
                }
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    WriteVector256Double(result, i, Avx.Add(ReadVector256Double(a, i), ReadVector256Double(b, i)));
                }
            }

            for (; i < length; i++)
            {
                result[i] = a[i] + b[i];
            }
#else
            SystemNumericsVectorBridge.VectorAdd(a, b, result);
#endif
        }

        /// <summary>Element-wise subtraction for double precision with 4x unrolling.</summary>
        [MethodImpl(HotInline)]
        public static void VectorSubtract(ReadOnlySpan<double> a, ReadOnlySpan<double> b, Span<double> result)
        {
            if (a.Length != b.Length || a.Length != result.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

#if NET5_0_OR_GREATER
            int length = result.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 16)
            {
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    WriteVector256Double(result, i, Avx.Subtract(ReadVector256Double(a, i), ReadVector256Double(b, i)));
                    WriteVector256Double(result, i + 4, Avx.Subtract(ReadVector256Double(a, i + 4), ReadVector256Double(b, i + 4)));
                    WriteVector256Double(result, i + 8, Avx.Subtract(ReadVector256Double(a, i + 8), ReadVector256Double(b, i + 8)));
                    WriteVector256Double(result, i + 12, Avx.Subtract(ReadVector256Double(a, i + 12), ReadVector256Double(b, i + 12)));
                }
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    WriteVector256Double(result, i, Avx.Subtract(ReadVector256Double(a, i), ReadVector256Double(b, i)));
                }
            }

            for (; i < length; i++)
            {
                result[i] = a[i] - b[i];
            }
#else
            SystemNumericsVectorBridge.VectorSubtract(a, b, result);
#endif
        }

        /// <summary>Element-wise multiplication for double precision with 4x unrolling.</summary>
        [MethodImpl(HotInline)]
        public static void VectorMultiply(ReadOnlySpan<double> a, ReadOnlySpan<double> b, Span<double> result)
        {
            if (a.Length != b.Length || a.Length != result.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

#if NET5_0_OR_GREATER
            int length = result.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 16)
            {
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    WriteVector256Double(result, i, Avx.Multiply(ReadVector256Double(a, i), ReadVector256Double(b, i)));
                    WriteVector256Double(result, i + 4, Avx.Multiply(ReadVector256Double(a, i + 4), ReadVector256Double(b, i + 4)));
                    WriteVector256Double(result, i + 8, Avx.Multiply(ReadVector256Double(a, i + 8), ReadVector256Double(b, i + 8)));
                    WriteVector256Double(result, i + 12, Avx.Multiply(ReadVector256Double(a, i + 12), ReadVector256Double(b, i + 12)));
                }
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    WriteVector256Double(result, i, Avx.Multiply(ReadVector256Double(a, i), ReadVector256Double(b, i)));
                }
            }

            for (; i < length; i++)
            {
                result[i] = a[i] * b[i];
            }
#else
            SystemNumericsVectorBridge.VectorMultiply(a, b, result);
#endif
        }

        /// <summary>Element-wise division for double precision.</summary>
        [MethodImpl(HotInline)]
        public static void VectorDivide(ReadOnlySpan<double> a, ReadOnlySpan<double> b, Span<double> result)
        {
            if (a.Length != b.Length || a.Length != result.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

#if NET5_0_OR_GREATER
            int length = result.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 16)
            {
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    WriteVector256Double(result, i, Avx.Divide(ReadVector256Double(a, i), ReadVector256Double(b, i)));
                    WriteVector256Double(result, i + 4, Avx.Divide(ReadVector256Double(a, i + 4), ReadVector256Double(b, i + 4)));
                    WriteVector256Double(result, i + 8, Avx.Divide(ReadVector256Double(a, i + 8), ReadVector256Double(b, i + 8)));
                    WriteVector256Double(result, i + 12, Avx.Divide(ReadVector256Double(a, i + 12), ReadVector256Double(b, i + 12)));
                }
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    WriteVector256Double(result, i, Avx.Divide(ReadVector256Double(a, i), ReadVector256Double(b, i)));
                }
            }

            for (; i < length; i++)
            {
                result[i] = a[i] / b[i];
            }
#else
            SystemNumericsVectorBridge.VectorDivide(a, b, result);
#endif
        }

        /// <summary>Adds a scalar to each double element.</summary>
        [MethodImpl(HotInline)]
        public static void AddScalar(ReadOnlySpan<double> a, double scalar, Span<double> result)
        {
            if (a.Length != result.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

#if NET5_0_OR_GREATER
            int length = result.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 16)
            {
                var vs = Vector256.Create(scalar);
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    WriteVector256Double(result, i, Avx.Add(ReadVector256Double(a, i), vs));
                    WriteVector256Double(result, i + 4, Avx.Add(ReadVector256Double(a, i + 4), vs));
                    WriteVector256Double(result, i + 8, Avx.Add(ReadVector256Double(a, i + 8), vs));
                    WriteVector256Double(result, i + 12, Avx.Add(ReadVector256Double(a, i + 12), vs));
                }
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                var vs = Vector256.Create(scalar);
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    WriteVector256Double(result, i, Avx.Add(ReadVector256Double(a, i), vs));
                }
            }

            for (; i < length; i++)
            {
                result[i] = a[i] + scalar;
            }
#else
            SystemNumericsVectorBridge.AddScalar(a, scalar, result);
#endif
        }

        /// <summary>Multiplies each double element by a scalar.</summary>
        [MethodImpl(HotInline)]
        public static void MultiplyScalar(ReadOnlySpan<double> a, double scalar, Span<double> result)
        {
            if (a.Length != result.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

#if NET5_0_OR_GREATER
            int length = result.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 16)
            {
                // Stores aligned to 32 bytes. .NET aligns array data to 8 bytes only, so whether an unaligned
                // 32-byte store splits a cache line depended on where the GC placed the destination: 1000 doubles
                // took 74 ns or 128 ns depending on the process (TensorPrimitives, which aligns, a steady 64 ns).
                // Leading elements are done scalar until the destination is aligned.
                unsafe
                {
                    fixed (double* pa = a, pr = result)
                    {
                        int head = (int)(((32 - ((long)pr & 31)) & 31) / sizeof(double));
                        if (((long)pr & 7) != 0) head = 0; // not even element-aligned: alignment cannot be reached
                        for (; i < head; i++) pr[i] = pa[i] * scalar;
                        var vs = Vector256.Create(scalar);
                        int simdEnd = i + ((length - i) & ~15);
                        for (; i < simdEnd; i += 16)
                        {
                            var v0 = Avx.Multiply(Avx.LoadVector256(pa + i), vs);
                            var v1 = Avx.Multiply(Avx.LoadVector256(pa + i + 4), vs);
                            var v2 = Avx.Multiply(Avx.LoadVector256(pa + i + 8), vs);
                            var v3 = Avx.Multiply(Avx.LoadVector256(pa + i + 12), vs);
                            Avx.Store(pr + i, v0);
                            Avx.Store(pr + i + 4, v1);
                            Avx.Store(pr + i + 8, v2);
                            Avx.Store(pr + i + 12, v3);
                        }
                    }
                }
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                var vs = Vector256.Create(scalar);
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    WriteVector256Double(result, i, Avx.Multiply(ReadVector256Double(a, i), vs));
                }
            }

            for (; i < length; i++)
            {
                result[i] = a[i] * scalar;
            }
#else
            SystemNumericsVectorBridge.MultiplyScalar(a, scalar, result);
#endif
        }

        /// <summary>
        /// AVX2 hardware gather for float: collects elements at stride intervals.
        /// Uses VGATHERDPS to load 8 floats per instruction with computed index vectors.
        /// Falls back to scalar for tail elements and non-AVX2 hardware.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void StridedGatherFloat(float* source, int offset, int stride, float* result, int count)
        {
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && count >= 8)
            {
                int i = 0;

                // Build index vector: [0*stride, 1*stride, 2*stride, ..., 7*stride]
                // Each element is the byte offset from the base pointer
                var indices = Vector256.Create(
                    0, stride, stride * 2, stride * 3,
                    stride * 4, stride * 5, stride * 6, stride * 7);

                int simdCount = count & ~7; // Round down to multiple of 8
                for (; i < simdCount; i += 8)
                {
                    // VGATHERDPS: gather 8 floats from source + offset using index vector
                    // Scale=4 because indices are element offsets, each float is 4 bytes
                    var gathered = Avx2.GatherVector256(source + offset + i * stride, indices, 4);
                    Avx.Store(result + i, gathered);
                }

                // Scalar tail
                for (; i < count; i++)
                {
                    result[i] = source[offset + i * stride];
                }
                return;
            }
#endif
            // Scalar fallback
            for (int i = 0; i < count; i++)
            {
                result[i] = source[offset + i * stride];
            }
        }

        /// <summary>
        /// AVX2 hardware gather for double: collects elements at stride intervals.
        /// Uses VGATHERQPD to load 4 doubles per instruction.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void StridedGatherDouble(double* source, int offset, int stride, double* result, int count)
        {
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && count >= 4)
            {
                int i = 0;

                // Index vector for 4 doubles: [0, stride, 2*stride, 3*stride]
                // Scale=8 because each double is 8 bytes
                var indices = Vector128.Create(0, stride, stride * 2, stride * 3);

                int simdCount = count & ~3;
                for (; i < simdCount; i += 4)
                {
                    var gathered = Avx2.GatherVector256(source + offset + i * stride, indices, 8);
                    Avx.Store(result + i, gathered);
                }

                // Scalar tail
                for (; i < count; i++)
                {
                    result[i] = source[offset + i * stride];
                }
                return;
            }
#endif
            for (int i = 0; i < count; i++)
            {
                result[i] = source[offset + i * stride];
            }
        }

        /// <summary>
        /// Strided scatter for float: writes elements to destination at stride intervals.
        /// No hardware scatter instruction on x86 (scatter is AVX-512 only), so this uses
        /// an unrolled scalar loop for best performance.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void StridedScatterFloat(float* source, float* destination, int offset, int stride, int count)
        {
            int i = 0;
            // 4x unrolled for ILP (instruction-level parallelism)
            int unrolled = count & ~3;
            for (; i < unrolled; i += 4)
            {
                destination[offset + i * stride] = source[i];
                destination[offset + (i + 1) * stride] = source[i + 1];
                destination[offset + (i + 2) * stride] = source[i + 2];
                destination[offset + (i + 3) * stride] = source[i + 3];
            }
            for (; i < count; i++)
            {
                destination[offset + i * stride] = source[i];
            }
        }

        /// <summary>
        /// Strided scatter for double: writes elements to destination at stride intervals.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void StridedScatterDouble(double* source, double* destination, int offset, int stride, int count)
        {
            int i = 0;
            int unrolled = count & ~3;
            for (; i < unrolled; i += 4)
            {
                destination[offset + i * stride] = source[i];
                destination[offset + (i + 1) * stride] = source[i + 1];
                destination[offset + (i + 2) * stride] = source[i + 2];
                destination[offset + (i + 3) * stride] = source[i + 3];
            }
            for (; i < count; i++)
            {
                destination[offset + i * stride] = source[i];
            }
        }

        /// <summary>Pointer-based MultiplyScalar for float — AVX 8-wide with 4x unroll.</summary>
        [MethodImpl(HotInline)]
        public static unsafe void MultiplyScalarUnsafe([ReadOnlyOperand] float* a, float scalar, float* result, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                var vs = Vector256.Create(scalar);
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    Avx.Store(result + i, Avx.Multiply(Avx.LoadVector256(a + i), vs));
                    Avx.Store(result + i + 8, Avx.Multiply(Avx.LoadVector256(a + i + 8), vs));
                    Avx.Store(result + i + 16, Avx.Multiply(Avx.LoadVector256(a + i + 16), vs));
                    Avx.Store(result + i + 24, Avx.Multiply(Avx.LoadVector256(a + i + 24), vs));
                }
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                var vs = Vector256.Create(scalar);
                int simdLength = i + ((length - i) & ~7);
                for (; i < simdLength; i += 8)
                {
                    Avx.Store(result + i, Avx.Multiply(Avx.LoadVector256(a + i), vs));
                }
            }
#endif
            for (; i < length; i++)
            {
                result[i] = a[i] * scalar;
            }
        }

        /// <summary>Pointer-based MultiplyScalar for double — zero bounds-checking overhead.</summary>
        [MethodImpl(HotInline)]
        public static unsafe void MultiplyScalarUnsafe([ReadOnlyOperand] double* a, double scalar, double* result, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 16)
            {
                var vs = Vector256.Create(scalar);
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    Avx.Store(result + i, Avx.Multiply(Avx.LoadVector256(a + i), vs));
                    Avx.Store(result + i + 4, Avx.Multiply(Avx.LoadVector256(a + i + 4), vs));
                    Avx.Store(result + i + 8, Avx.Multiply(Avx.LoadVector256(a + i + 8), vs));
                    Avx.Store(result + i + 12, Avx.Multiply(Avx.LoadVector256(a + i + 12), vs));
                }
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                var vs = Vector256.Create(scalar);
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    Avx.Store(result + i, Avx.Multiply(Avx.LoadVector256(a + i), vs));
                }
            }
#endif
            for (; i < length; i++)
            {
                result[i] = a[i] * scalar;
            }
        }

        /// <summary>Pointer-based VectorAdd for double — zero bounds-checking overhead.</summary>
        [MethodImpl(HotInline)]
        public static unsafe void VectorAddUnsafe([ReadOnlyOperand] double* a, [ReadOnlyOperand] double* b, double* result, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 16)
            {
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    Avx.Store(result + i, Avx.Add(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                    Avx.Store(result + i + 4, Avx.Add(Avx.LoadVector256(a + i + 4), Avx.LoadVector256(b + i + 4)));
                    Avx.Store(result + i + 8, Avx.Add(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8)));
                    Avx.Store(result + i + 12, Avx.Add(Avx.LoadVector256(a + i + 12), Avx.LoadVector256(b + i + 12)));
                }
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    Avx.Store(result + i, Avx.Add(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                }
            }
#endif
            for (; i < length; i++)
            {
                result[i] = a[i] + b[i];
            }
        }

        /// <summary>Pointer-based Exp for double — 4x unrolled AVX2 Cephes polynomial.</summary>
        [MethodImpl(HotInline)]
        public static unsafe void ExpUnsafe(double* input, double* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 16)
            {
                int simdLen = length & ~15;
                for (; i < simdLen; i += 16)
                {
                    Avx.Store(output + i, FastExpDouble256(Avx.LoadVector256(input + i)));
                    Avx.Store(output + i + 4, FastExpDouble256(Avx.LoadVector256(input + i + 4)));
                    Avx.Store(output + i + 8, FastExpDouble256(Avx.LoadVector256(input + i + 8)));
                    Avx.Store(output + i + 12, FastExpDouble256(Avx.LoadVector256(input + i + 12)));
                }
            }
            if (Avx2.IsSupported && Fma.IsSupported && length - i >= 4)
            {
                int simdLen = i + ((length - i) & ~3);
                for (; i < simdLen; i += 4)
                    Avx.Store(output + i, FastExpDouble256(Avx.LoadVector256(input + i)));
            }
#endif
            for (; i < length; i++)
                output[i] = Math.Exp(input[i]);
        }

        /// <summary>
        /// Pointer-based Log for double — 4× unrolled AVX2 path via FastLogDouble256.
        /// In-house only (no MKL VML fallback). Closes the Log_Double gap vs the
        /// scalar Math.Log loop (~16× speedup at 1M elements).
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void LogUnsafe(double* input, double* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 16)
            {
                int simdLen = length & ~15;
                for (; i < simdLen; i += 16)
                {
                    Avx.Store(output + i,      FastLogDouble256(Avx.LoadVector256(input + i)));
                    Avx.Store(output + i + 4,  FastLogDouble256(Avx.LoadVector256(input + i + 4)));
                    Avx.Store(output + i + 8,  FastLogDouble256(Avx.LoadVector256(input + i + 8)));
                    Avx.Store(output + i + 12, FastLogDouble256(Avx.LoadVector256(input + i + 12)));
                }
            }
            if (Avx2.IsSupported && Fma.IsSupported && length - i >= 4)
            {
                int simdLen = i + ((length - i) & ~3);
                for (; i < simdLen; i += 4)
                    Avx.Store(output + i, FastLogDouble256(Avx.LoadVector256(input + i)));
            }
#endif
            for (; i < length; i++)
                output[i] = Math.Log(input[i]);
        }

        /// <summary>Pointer-based Tanh for double — tanh(x) = 2*sigmoid(2x) - 1.</summary>
        [MethodImpl(HotInline)]
        public static unsafe void TanhUnsafe(double* input, double* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            // Clamp inputs to ±20 before the exp decomposition: tanh(±20)
            // rounds to exactly ±1.0 in double, while an unclamped |x| ≥ ~355
            // drives FastExpDouble256's 2^n reconstruction into the
            // biased-exponent-2047 (Inf) pattern and (e−1)/(e+1) = Inf/Inf =
            // NaN. See GELUUnsafe(double*) for the training failure this caused.
            if (Avx2.IsSupported && Fma.IsSupported && length >= 16)
            {
                var one = Vector256.Create(1.0);
                var two = Vector256.Create(2.0);
                var clampHi = Vector256.Create(20.0);
                var clampLo = Vector256.Create(-20.0);
                int simdLen = length & ~15;
                for (; i < simdLen; i += 16)
                {
                    var x0 = Avx.Min(clampHi, Avx.Max(clampLo, Avx.LoadVector256(input + i)));
                    var x1 = Avx.Min(clampHi, Avx.Max(clampLo, Avx.LoadVector256(input + i + 4)));
                    var x2 = Avx.Min(clampHi, Avx.Max(clampLo, Avx.LoadVector256(input + i + 8)));
                    var x3 = Avx.Min(clampHi, Avx.Max(clampLo, Avx.LoadVector256(input + i + 12)));
                    // tanh = (exp(2x)-1)/(exp(2x)+1)
                    var e0 = FastExpDouble256(Avx.Multiply(two, x0));
                    var e1 = FastExpDouble256(Avx.Multiply(two, x1));
                    var e2 = FastExpDouble256(Avx.Multiply(two, x2));
                    var e3 = FastExpDouble256(Avx.Multiply(two, x3));
                    Avx.Store(output + i, Avx.Divide(Avx.Subtract(e0, one), Avx.Add(e0, one)));
                    Avx.Store(output + i + 4, Avx.Divide(Avx.Subtract(e1, one), Avx.Add(e1, one)));
                    Avx.Store(output + i + 8, Avx.Divide(Avx.Subtract(e2, one), Avx.Add(e2, one)));
                    Avx.Store(output + i + 12, Avx.Divide(Avx.Subtract(e3, one), Avx.Add(e3, one)));
                }
            }
            if (Avx2.IsSupported && Fma.IsSupported && length - i >= 4)
            {
                var one = Vector256.Create(1.0);
                var two = Vector256.Create(2.0);
                var clampHi = Vector256.Create(20.0);
                var clampLo = Vector256.Create(-20.0);
                int simdLen = i + ((length - i) & ~3);
                for (; i < simdLen; i += 4)
                {
                    var x0 = Avx.Min(clampHi, Avx.Max(clampLo, Avx.LoadVector256(input + i)));
                    var e0 = FastExpDouble256(Avx.Multiply(two, x0));
                    Avx.Store(output + i, Avx.Divide(Avx.Subtract(e0, one), Avx.Add(e0, one)));
                }
            }
#endif
            for (; i < length; i++)
                output[i] = Math.Tanh(input[i]);
        }

        /// <summary>Pointer-based GELU for double — 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3))).</summary>
        [MethodImpl(HotInline)]
        public static unsafe void GELUUnsafe(double* input, double* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 4)
            {
                var vSqrt2OverPi = Vector256.Create(0.7978845608028654);
                var vCoeff = Vector256.Create(0.044715);
                var vHalf = Vector256.Create(0.5);
                var vOne = Vector256.Create(1.0);
                var vTwo = Vector256.Create(2.0);
                // tanh saturates: tanh(±20) rounds to exactly ±1.0 in double
                // (1 − 2e^{−40} is within half an ulp of 1). Clamp BEFORE the
                // exp so (e^{2z}−1)/(e^{2z}+1) never hits Inf/Inf = NaN — an
                // unclamped z ≥ ~355 (GELU input x ≥ ~19.8) overflowed
                // e^{2z} and poisoned training forwards with NaN at exactly
                // the cells the SIMD lanes processed (scalar tail uses
                // Math.Tanh and was safe), AiDotNet ACEStepTests class.
                var vTanhClampHi = Vector256.Create(20.0);
                var vTanhClampLo = Vector256.Create(-20.0);

                int simdLen = length & ~3;
                for (; i < simdLen; i += 4)
                {
                    var x = Avx.LoadVector256(input + i);
                    var x3 = Avx.Multiply(Avx.Multiply(x, x), x);
                    var inner = Fma.MultiplyAdd(vCoeff, x3, x);
                    var tanhArg = Avx.Min(vTanhClampHi, Avx.Max(vTanhClampLo, Avx.Multiply(vSqrt2OverPi, inner)));
                    // tanh(z) = (exp(2z)-1)/(exp(2z)+1)
                    var e2z = FastExpDouble256(Avx.Multiply(vTwo, tanhArg));
                    var tanhVal = Avx.Divide(Avx.Subtract(e2z, vOne), Avx.Add(e2z, vOne));
                    Avx.Store(output + i, Avx.Multiply(Avx.Multiply(vHalf, x), Avx.Add(vOne, tanhVal)));
                }
            }
#endif
            for (; i < length; i++)
            {
                double x = input[i];
                double inner = 0.7978845608028654 * (x + 0.044715 * x * x * x);
                double tanhVal = Math.Tanh(inner);
                output[i] = 0.5 * x * (1.0 + tanhVal);
            }
        }

        /// <summary>Pointer-based VectorSubtract for double — zero bounds-checking overhead.</summary>
        [MethodImpl(HotInline)]
        public static unsafe void VectorSubtractUnsafe([ReadOnlyOperand] double* a, [ReadOnlyOperand] double* b, double* result, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 16)
            {
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    Avx.Store(result + i, Avx.Subtract(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                    Avx.Store(result + i + 4, Avx.Subtract(Avx.LoadVector256(a + i + 4), Avx.LoadVector256(b + i + 4)));
                    Avx.Store(result + i + 8, Avx.Subtract(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8)));
                    Avx.Store(result + i + 12, Avx.Subtract(Avx.LoadVector256(a + i + 12), Avx.LoadVector256(b + i + 12)));
                }
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    Avx.Store(result + i, Avx.Subtract(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                }
            }
#endif
            for (; i < length; i++)
            {
                result[i] = a[i] - b[i];
            }
        }

        /// <summary>Pointer-based VectorMultiply for double — zero bounds-checking overhead.</summary>
        [MethodImpl(HotInline)]
        public static unsafe void VectorMultiplyUnsafe([ReadOnlyOperand] double* a, [ReadOnlyOperand] double* b, double* result, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 16)
            {
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    Avx.Store(result + i, Avx.Multiply(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                    Avx.Store(result + i + 4, Avx.Multiply(Avx.LoadVector256(a + i + 4), Avx.LoadVector256(b + i + 4)));
                    Avx.Store(result + i + 8, Avx.Multiply(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8)));
                    Avx.Store(result + i + 12, Avx.Multiply(Avx.LoadVector256(a + i + 12), Avx.LoadVector256(b + i + 12)));
                }
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    Avx.Store(result + i, Avx.Multiply(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                }
            }
#endif
            for (; i < length; i++)
            {
                result[i] = a[i] * b[i];
            }
        }

        /// <summary>
        /// Double-precision element-wise divide using AVX2
        /// Vector256&lt;double&gt;, 4× unrolled. Drop-in replacement on the
        /// double Divide contract.
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void VectorDivideUnsafe([ReadOnlyOperand] double* a, [ReadOnlyOperand] double* b, double* result, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 16)
            {
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    Avx.Store(result + i,      Avx.Divide(Avx.LoadVector256(a + i),      Avx.LoadVector256(b + i)));
                    Avx.Store(result + i + 4,  Avx.Divide(Avx.LoadVector256(a + i + 4),  Avx.LoadVector256(b + i + 4)));
                    Avx.Store(result + i + 8,  Avx.Divide(Avx.LoadVector256(a + i + 8),  Avx.LoadVector256(b + i + 8)));
                    Avx.Store(result + i + 12, Avx.Divide(Avx.LoadVector256(a + i + 12), Avx.LoadVector256(b + i + 12)));
                }
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    Avx.Store(result + i, Avx.Divide(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                }
            }
#endif
            for (; i < length; i++)
            {
                result[i] = a[i] / b[i];
            }
        }

        /// <summary>Divides each double element by a scalar, correctly rounded (true IEEE division on every path).</summary>
        [MethodImpl(HotInline)]
        public static void DivideScalar(ReadOnlySpan<double> a, double scalar, Span<double> result)
        {
            if (a.Length != result.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

#if NET5_0_OR_GREATER
            int length = result.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 16)
            {
                var vs = Vector256.Create(scalar);
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    WriteVector256Double(result, i, Avx.Divide(ReadVector256Double(a, i), vs));
                    WriteVector256Double(result, i + 4, Avx.Divide(ReadVector256Double(a, i + 4), vs));
                    WriteVector256Double(result, i + 8, Avx.Divide(ReadVector256Double(a, i + 8), vs));
                    WriteVector256Double(result, i + 12, Avx.Divide(ReadVector256Double(a, i + 12), vs));
                }
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                var vs = Vector256.Create(scalar);
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    WriteVector256Double(result, i, Avx.Divide(ReadVector256Double(a, i), vs));
                }
            }
            else if (Sse2.IsSupported && length - i >= 2)
            {
                var vs = Vector128.Create(scalar);
                int simdLength = i + ((length - i) & ~1);
                for (; i < simdLength; i += 2)
                {
                    WriteVector128Double(result, i, Sse2.Divide(ReadVector128Double(a, i), vs));
                }
            }
            else if (AdvSimd.Arm64.IsSupported && length - i >= 2)
            {
                var vs = Vector128.Create(scalar);
                int simdLength = i + ((length - i) & ~1);
                for (; i < simdLength; i += 2)
                {
                    WriteVector128Double(result, i, AdvSimd.Arm64.Divide(ReadVector128Double(a, i), vs));
                }
            }

            for (; i < length; i++)
            {
                result[i] = a[i] / scalar;
            }
#else
            SystemNumericsVectorBridge.DivideScalar(a, scalar, result);
#endif
        }

        /// <summary>Subtracts a scalar from each double element.</summary>
        [MethodImpl(HotInline)]
        public static void SubtractScalar(ReadOnlySpan<double> a, double scalar, Span<double> result)
        {
            AddScalar(a, -scalar, result);
        }

        /// <summary>Sum for double precision with 4-way parallel accumulation.</summary>
        [MethodImpl(HotInline)]
        public static double Sum(ReadOnlySpan<double> data)
        {
#if NET5_0_OR_GREATER
            int length = data.Length;
            int i = 0;
            double sum = 0;

            if (Avx.IsSupported && length >= 16)
            {
                var vsum0 = Vector256<double>.Zero;
                var vsum1 = Vector256<double>.Zero;
                var vsum2 = Vector256<double>.Zero;
                var vsum3 = Vector256<double>.Zero;
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    vsum0 = Avx.Add(vsum0, ReadVector256Double(data, i));
                    vsum1 = Avx.Add(vsum1, ReadVector256Double(data, i + 4));
                    vsum2 = Avx.Add(vsum2, ReadVector256Double(data, i + 8));
                    vsum3 = Avx.Add(vsum3, ReadVector256Double(data, i + 12));
                }
                sum += HorizontalSum(Avx.Add(Avx.Add(vsum0, vsum1), Avx.Add(vsum2, vsum3)));
            }

            if (Avx.IsSupported && length - i >= 4)
            {
                var vsum = Vector256<double>.Zero;
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    vsum = Avx.Add(vsum, ReadVector256Double(data, i));
                }
                sum += HorizontalSum(vsum);
            }

            for (; i < length; i++)
            {
                sum += data[i];
            }

            return sum;
#else
            return SystemNumericsVectorBridge.Sum(data);
#endif
        }

        /// <summary>Dot product for double precision.</summary>
        [MethodImpl(HotInline)]
        public static double DotProduct(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
        {
            if (a.Length != b.Length)
                throw new ArgumentException("Input spans must have the same length.");

#if NET5_0_OR_GREATER
            int length = a.Length;
            int i = 0;
            double sum = 0;

            if (Avx.IsSupported && length >= 16)
            {
                var vsum0 = Vector256<double>.Zero;
                var vsum1 = Vector256<double>.Zero;
                var vsum2 = Vector256<double>.Zero;
                var vsum3 = Vector256<double>.Zero;
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    var va0 = ReadVector256Double(a, i);
                    var vb0 = ReadVector256Double(b, i);
                    var va1 = ReadVector256Double(a, i + 4);
                    var vb1 = ReadVector256Double(b, i + 4);
                    var va2 = ReadVector256Double(a, i + 8);
                    var vb2 = ReadVector256Double(b, i + 8);
                    var va3 = ReadVector256Double(a, i + 12);
                    var vb3 = ReadVector256Double(b, i + 12);
                    vsum0 = Fma.IsSupported ? Fma.MultiplyAdd(va0, vb0, vsum0) : Avx.Add(vsum0, Avx.Multiply(va0, vb0));
                    vsum1 = Fma.IsSupported ? Fma.MultiplyAdd(va1, vb1, vsum1) : Avx.Add(vsum1, Avx.Multiply(va1, vb1));
                    vsum2 = Fma.IsSupported ? Fma.MultiplyAdd(va2, vb2, vsum2) : Avx.Add(vsum2, Avx.Multiply(va2, vb2));
                    vsum3 = Fma.IsSupported ? Fma.MultiplyAdd(va3, vb3, vsum3) : Avx.Add(vsum3, Avx.Multiply(va3, vb3));
                }
                sum += HorizontalSum(Avx.Add(Avx.Add(vsum0, vsum1), Avx.Add(vsum2, vsum3)));
            }

            if (Avx.IsSupported && length - i >= 4)
            {
                var vsum = Vector256<double>.Zero;
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    var va = ReadVector256Double(a, i);
                    var vb = ReadVector256Double(b, i);
                    vsum = Fma.IsSupported ? Fma.MultiplyAdd(va, vb, vsum) : Avx.Add(vsum, Avx.Multiply(va, vb));
                }
                sum += HorizontalSum(vsum);
            }

            for (; i < length; i++)
            {
                sum = Fma.IsSupported
                    ? Math.FusedMultiplyAdd(a[i], b[i], sum)
                    : sum + (a[i] * b[i]);
            }

            return sum;
#else
            return SystemNumericsVectorBridge.Dot(a, b);
#endif
        }

        /// <summary>Max for double precision.</summary>
        [MethodImpl(HotInline)]
        public static double Max(ReadOnlySpan<double> data)
        {
            if (data.Length == 0) throw new ArgumentException("Span must not be empty.");
#if NET5_0_OR_GREATER
            // 4 independent AVX accumulators (the scalar loop this replaced ran ~5x slower than Sum).
            // A NaN anywhere is the result, as it is for NumPy and PyTorch, for the .NET Framework build's
            // SystemNumericsVectorBridge and for the device kernels. acc = Max(v, acc) alone does not give that:
            // x86 MAXPD returns its SECOND operand when either is NaN, so a NaN element would leave the
            // accumulator unchanged. `unordered` records it instead: a compare of two vectors is unordered in
            // every lane where either holds a NaN.
            double result = double.NegativeInfinity;
            bool sawNaN = false;
            int i = 0;
            if (Avx.IsSupported && data.Length >= 16)
            {
                ref double r0 = ref MemoryMarshal.GetReference(data);
                var acc0 = Vector256.Create(double.NegativeInfinity);
                var acc1 = acc0; var acc2 = acc0; var acc3 = acc0;
                var unordered = Vector256<double>.Zero;
                int simdLength = data.Length & ~15;
                for (; i < simdLength; i += 16)
                {
                    var v0 = Vector256.LoadUnsafe(ref r0, (nuint)i);
                    var v1 = Vector256.LoadUnsafe(ref r0, (nuint)(i + 4));
                    var v2 = Vector256.LoadUnsafe(ref r0, (nuint)(i + 8));
                    var v3 = Vector256.LoadUnsafe(ref r0, (nuint)(i + 12));
                    unordered = Avx.Or(unordered, Avx.Or(Avx.CompareUnordered(v0, v1), Avx.CompareUnordered(v2, v3)));
                    acc0 = Avx.Max(v0, acc0);
                    acc1 = Avx.Max(v1, acc1);
                    acc2 = Avx.Max(v2, acc2);
                    acc3 = Avx.Max(v3, acc3);
                }
                sawNaN = Avx.MoveMask(unordered) != 0;
                var acc = Avx.Max(Avx.Max(acc0, acc1), Avx.Max(acc2, acc3));
                for (int l = 0; l < 4; l++)
                {
                    double v = acc.GetElement(l);
                    if (v > result) result = v;
                }
            }
            for (; i < data.Length; i++)
            {
                double x = data[i];
                if (x > result) result = x;
                else if (double.IsNaN(x)) sawNaN = true;
            }
            return sawNaN ? double.NaN : result;
#else
            return SystemNumericsVectorBridge.Max(data);
#endif
        }

        /// <summary>Min for double precision.</summary>
        [MethodImpl(HotInline)]
        public static double Min(ReadOnlySpan<double> data)
        {
            if (data.Length == 0) throw new ArgumentException("Span must not be empty.");
#if NET5_0_OR_GREATER
            // 4 independent AVX accumulators (the scalar loop this replaced ran ~5x slower than Sum).
            // A NaN anywhere is the result, as it is for NumPy and PyTorch, for the .NET Framework build's
            // SystemNumericsVectorBridge and for the device kernels. acc = Min(v, acc) alone does not give that:
            // x86 MINPD returns its SECOND operand when either is NaN, so a NaN element would leave the
            // accumulator unchanged. `unordered` records it instead: a compare of two vectors is unordered in
            // every lane where either holds a NaN.
            double result = double.PositiveInfinity;
            bool sawNaN = false;
            int i = 0;
            if (Avx.IsSupported && data.Length >= 16)
            {
                ref double r0 = ref MemoryMarshal.GetReference(data);
                var acc0 = Vector256.Create(double.PositiveInfinity);
                var acc1 = acc0; var acc2 = acc0; var acc3 = acc0;
                var unordered = Vector256<double>.Zero;
                int simdLength = data.Length & ~15;
                for (; i < simdLength; i += 16)
                {
                    var v0 = Vector256.LoadUnsafe(ref r0, (nuint)i);
                    var v1 = Vector256.LoadUnsafe(ref r0, (nuint)(i + 4));
                    var v2 = Vector256.LoadUnsafe(ref r0, (nuint)(i + 8));
                    var v3 = Vector256.LoadUnsafe(ref r0, (nuint)(i + 12));
                    unordered = Avx.Or(unordered, Avx.Or(Avx.CompareUnordered(v0, v1), Avx.CompareUnordered(v2, v3)));
                    acc0 = Avx.Min(v0, acc0);
                    acc1 = Avx.Min(v1, acc1);
                    acc2 = Avx.Min(v2, acc2);
                    acc3 = Avx.Min(v3, acc3);
                }
                sawNaN = Avx.MoveMask(unordered) != 0;
                var acc = Avx.Min(Avx.Min(acc0, acc1), Avx.Min(acc2, acc3));
                for (int l = 0; l < 4; l++)
                {
                    double v = acc.GetElement(l);
                    if (v < result) result = v;
                }
            }
            for (; i < data.Length; i++)
            {
                double x = data[i];
                if (x < result) result = x;
                else if (double.IsNaN(x)) sawNaN = true;
            }
            return sawNaN ? double.NaN : result;
#else
            return SystemNumericsVectorBridge.Min(data);
#endif
        }

        /// <summary>Cosine similarity for double precision.</summary>
        [MethodImpl(HotInline)]
        public static double CosineSimilarity(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
        {
            if (a.Length != b.Length)
                throw new ArgumentException("Input spans must have the same length.");

            double dot = DotProduct(a, b);
            double normA = DotProduct(a, a);
            double normB = DotProduct(b, b);
            double denominator = Math.Sqrt(normA) * Math.Sqrt(normB);
            return denominator > 0 ? dot / denominator : 0;
        }

        /// <summary>SoftMax for double precision.</summary>
        [MethodImpl(HotInline)]
        public static void SoftMax(ReadOnlySpan<double> input, Span<double> output)
        {
            if (input.Length != output.Length)
                throw new ArgumentException("Input and output spans must have the same length.");

            // NOTE: System.Numerics.Tensors.TensorPrimitives.SoftMax was
            // tested and explicitly NOT used here — it does NOT subtract
            // max(x) before exponentiating, which causes overflow → +Infinity
            // → NaN/zeros for any logit > ~709 (typical for unnormalized
            // attention scores). The numerically stable max-subtract path
            // below is the IEEE-correct contract that torch / numpy ship.
            double maxVal = Max(input);

            // Subtract max and exp — use SIMD path
            int length = input.Length;
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 4)
            {
                var vMax = Vector256.Create(maxVal);
                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    var x = Avx.Subtract(ReadVector256Double(input, i), vMax);
                    WriteVector256Double(output, i, FastExpDouble256(x));
                }
            }
#endif
            for (; i < length; i++)
            {
                output[i] = Math.Exp(input[i] - maxVal);
            }

            double sum = Sum(output);
            if (sum > 0)
            {
                MultiplyScalar(output, 1.0 / sum, output);
            }
        }

        #endregion

        #region Double Activation Functions

        /// <summary>
        /// Computes ReLU element-wise using SIMD: max(0, x).
        /// Uses AVX/SSE for vectorized comparison when available.
        /// </summary>
        [MethodImpl(HotInline)]
        public static void ReLU(ReadOnlySpan<double> input, Span<double> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            int length = output.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 4)
            {
                var vzero = Vector256<double>.Zero;
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var v = ReadVector256Double(input, i);
                    WriteVector256Double(output, i, Avx.Max(v, vzero));
                }
            }
            else if (Sse2.IsSupported && length >= 2)
            {
                var vzero = Vector128<double>.Zero;
                int simdLength = length & ~1;
                for (; i < simdLength; i += 2)
                {
                    var v = ReadVector128Double(input, i);
                    WriteVector128Double(output, i, Sse2.Max(v, vzero));
                }
            }

            for (; i < length; i++)
            {
                output[i] = input[i] > 0 ? input[i] : 0;
            }
#else
            SystemNumericsVectorBridge.ReLU(input, output);
#endif
        }

        /// <summary>
        /// Computes LeakyReLU element-wise using SIMD: max(alpha * x, x).
        /// Uses AVX/SSE for vectorized comparison and blending when available.
        /// </summary>
        [MethodImpl(HotInline)]
        public static void LeakyReLU(ReadOnlySpan<double> input, double alpha, Span<double> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

#if NET5_0_OR_GREATER
            int length = output.Length;
            int i = 0;

            if (Avx.IsSupported && length >= 4)
            {
                var vzero = Vector256<double>.Zero;
                var valpha = Vector256.Create(alpha);
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var v = ReadVector256Double(input, i);
                    // LeakyReLU: x > 0 ? x : alpha * x
                    var mask = Avx.CompareGreaterThan(v, vzero);
                    var scaled = Avx.Multiply(v, valpha);
                    WriteVector256Double(output, i, Avx.BlendVariable(scaled, v, mask));
                }
            }
            else if (Sse2.IsSupported && length >= 2)
            {
                var vzero = Vector128<double>.Zero;
                var valpha = Vector128.Create(alpha);
                int simdLength = length & ~1;
                for (; i < simdLength; i += 2)
                {
                    var v = ReadVector128Double(input, i);
                    var mask = Sse2.CompareGreaterThan(v, vzero);
                    var scaled = Sse2.Multiply(v, valpha);
                    WriteVector128Double(output, i, Sse41.IsSupported
                        ? Sse41.BlendVariable(scaled, v, mask)
                        : Sse2.Or(Sse2.And(mask, v), Sse2.AndNot(mask, scaled)));
                }
            }

            for (; i < length; i++)
            {
                output[i] = input[i] > 0 ? input[i] : alpha * input[i];
            }
#else
            SystemNumericsVectorBridge.LeakyReLU(input, alpha, output);
#endif
        }

        /// <summary>
        /// Computes GELU (Gaussian Error Linear Unit) element-wise for double precision.
        /// Uses approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        /// </summary>
        [MethodImpl(HotInline)]
        public static void GELU(ReadOnlySpan<double> input, Span<double> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

            int length = output.Length;
            int i = 0;

#if NET5_0_OR_GREATER
            // GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
            if (Avx2.IsSupported && Fma.IsSupported && length >= 4)
            {
                var vHalf = Vector256.Create(0.5);
                var vOne = Vector256.Create(1.0);
                var vTwo = Vector256.Create(2.0);
                var vCoeff = Vector256.Create(0.044715);
                var vSqrt2OverPi = Vector256.Create(0.7978845608028654);
                // Clamp the tanh argument to ±20 (tanh(±20) == ±1.0 exactly in
                // double) so e^{2t} can't overflow to Inf and yield Inf/Inf =
                // NaN — see GELUUnsafe(double*) for the failure mode.
                var vTanhClampHi = Vector256.Create(20.0);
                var vTanhClampLo = Vector256.Create(-20.0);

                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    var x = ReadVector256Double(input, i);
                    var x3 = Avx.Multiply(Avx.Multiply(x, x), x);
                    var inner = Fma.MultiplyAdd(vCoeff, x3, x);
                    var tanhArg = Avx.Min(vTanhClampHi, Avx.Max(vTanhClampLo, Avx.Multiply(vSqrt2OverPi, inner)));
                    // tanh via (exp(2t)-1)/(exp(2t)+1)
                    var e2t = FastExpDouble256(Avx.Multiply(vTwo, tanhArg));
                    var tanhVal = Avx.Divide(Avx.Subtract(e2t, vOne), Avx.Add(e2t, vOne));
                    WriteVector256Double(output, i,
                        Avx.Multiply(Avx.Multiply(vHalf, x), Avx.Add(vOne, tanhVal)));
                }
            }
#endif

            for (; i < length; i++)
            {
                double x = input[i];
                double x3 = x * x * x;
                double inner = x + 0.044715 * x3;
                double tanhVal = Math.Tanh(0.7978845608028654 * inner);
                output[i] = 0.5 * x * (1.0 + tanhVal);
            }
        }

        /// <summary>
        /// Computes Mish activation element-wise for double precision: x * tanh(softplus(x)).
        /// </summary>
        [MethodImpl(HotInline)]
        public static void Mish(ReadOnlySpan<double> input, Span<double> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

            int length = output.Length;
            int i = 0;

#if NET5_0_OR_GREATER
            // Mish(x) = x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
            if (Avx2.IsSupported && Fma.IsSupported && length >= 4)
            {
                var vOne = Vector256.Create(1.0);
                var vTwo = Vector256.Create(2.0);
                // Two overflow guards (mirrors the scalar tail's `x > 20 ? x : …`):
                // (1) softplus(x) ≈ x for x ≥ 20 and ln(1+e^x) overflows the
                //     intermediate e^x for x ≥ ~709 — clamp the exp argument and
                //     blend the identity for large x;
                // (2) tanh(softplus) via (e^{2sp}−1)/(e^{2sp}+1) hits Inf/Inf =
                //     NaN for sp ≥ ~355 — clamp sp to 20 (tanh(20) == 1.0 in
                //     double). See GELUUnsafe(double*) for the failure mode.
                var vSpClamp = Vector256.Create(20.0);

                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    var x = ReadVector256Double(input, i);
                    // softplus = ln(1 + exp(min(x, 20))); for x > 20 softplus(x) == x
                    // to double precision, and the tanh argument is clamped to 20
                    // anyway, so feeding the clamped value through is exact.
                    var xCapped = Avx.Min(x, vSpClamp);
                    var expX = FastExpDouble256(xCapped);
                    var softplus = Avx.Min(FastLogDouble256(Avx.Add(vOne, expX)), vSpClamp);
                    // tanh(softplus) via (exp(2*sp)-1)/(exp(2*sp)+1)
                    var e2sp = FastExpDouble256(Avx.Multiply(vTwo, softplus));
                    var tanhSp = Avx.Divide(Avx.Subtract(e2sp, vOne), Avx.Add(e2sp, vOne));
                    WriteVector256Double(output, i, Avx.Multiply(x, tanhSp));
                }
            }
#endif

            for (; i < length; i++)
            {
                double x = input[i];
                double softplus = x > 20.0 ? x : Math.Log(1.0 + Math.Exp(x));
                output[i] = x * Math.Tanh(softplus);
            }
        }

        /// <summary>
        /// Computes Swish/SiLU activation element-wise for double precision: x * sigmoid(x).
        /// </summary>
        [MethodImpl(HotInline)]
        public static void Swish(ReadOnlySpan<double> input, Span<double> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

            int length = output.Length;
            int i = 0;

#if NET5_0_OR_GREATER
            // Swish(x) = x * sigmoid(x) = x / (1 + exp(-x))
            if (Avx2.IsSupported && Fma.IsSupported && length >= 4)
            {
                var vOne = Vector256.Create(1.0);
                var vNegOne = Vector256.Create(-1.0);

                int simdLength = i + ((length - i) & ~3);
                for (; i < simdLength; i += 4)
                {
                    var x = ReadVector256Double(input, i);
                    var negX = Avx.Multiply(vNegOne, x);
                    var sigmoid = Avx.Divide(vOne, Avx.Add(vOne, FastExpDouble256(negX)));
                    WriteVector256Double(output, i, Avx.Multiply(x, sigmoid));
                }
            }
#endif

            for (; i < length; i++)
            {
                double x = input[i];
                double sigmoid = 1.0 / (1.0 + Math.Exp(-x));
                output[i] = x * sigmoid;
            }
        }

        /// <summary>
        /// Computes ELU (Exponential Linear Unit) element-wise for double precision.
        /// </summary>
        [MethodImpl(HotInline)]
        public static void ELU(ReadOnlySpan<double> input, double alpha, Span<double> output)
        {
            if (input.Length != output.Length)
            {
                throw new ArgumentException("Input and output spans must have the same length.");
            }

            int length = output.Length;
            int i = 0;

#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && length >= 4)
            {
                var vzero = Vector256<double>.Zero;
                var valpha = Vector256.Create(alpha);
                var vone = Vector256.Create(1.0);
                int simdLength = length & ~3;

                for (; i < simdLength; i += 4)
                {
                    var vx = ReadVector256Double(input, i);
                    var mask = Avx.Compare(vx, vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    // Scalar exp for negative values (no AVX exp intrinsic for double)
                    var expResult = Vector256.Create(
                        input[i] <= 0 ? Math.Exp(input[i]) : 0.0,
                        input[i + 1] <= 0 ? Math.Exp(input[i + 1]) : 0.0,
                        input[i + 2] <= 0 ? Math.Exp(input[i + 2]) : 0.0,
                        input[i + 3] <= 0 ? Math.Exp(input[i + 3]) : 0.0);
                    var negPart = Avx.Multiply(valpha, Avx.Subtract(expResult, vone));
                    var result = Avx.BlendVariable(negPart, vx, mask);
                    WriteVector256Double(output, i, result);
                }
            }
#endif

            for (; i < length; i++)
            {
                double x = input[i];
                output[i] = x > 0 ? x : alpha * (Math.Exp(x) - 1.0);
            }
        }

        #endregion


#if NET5_0_OR_GREATER
        [MethodImpl(HotInline)]
        internal static Vector256<float> ReadVector256(ReadOnlySpan<float> data, int offset)
        {
            ref float start = ref MemoryMarshal.GetReference(data);
            ref float element = ref Unsafe.Add(ref start, offset);
            return Unsafe.ReadUnaligned<Vector256<float>>(ref Unsafe.As<float, byte>(ref element));
        }

        [MethodImpl(HotInline)]
        internal static void WriteVector256(Span<float> data, int offset, Vector256<float> value)
        {
            ref float start = ref MemoryMarshal.GetReference(data);
            ref float element = ref Unsafe.Add(ref start, offset);
            Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref element), value);
        }

        // Double-precision overloads: Vector256<double> holds 4 lanes.
        // Used by the HRR / complex-double kernels that feed the issue #248
        // Native*Double engine methods.
        [MethodImpl(HotInline)]
        internal static Vector256<double> ReadVector256(ReadOnlySpan<double> data, int offset)
        {
            ref double start = ref MemoryMarshal.GetReference(data);
            ref double element = ref Unsafe.Add(ref start, offset);
            return Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref element));
        }

        [MethodImpl(HotInline)]
        internal static void WriteVector256(Span<double> data, int offset, Vector256<double> value)
        {
            ref double start = ref MemoryMarshal.GetReference(data);
            ref double element = ref Unsafe.Add(ref start, offset);
            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref element), value);
        }

        [MethodImpl(HotInline)]
        private static Vector128<float> ReadVector128(ReadOnlySpan<float> data, int offset)
        {
            ref float start = ref MemoryMarshal.GetReference(data);
            ref float element = ref Unsafe.Add(ref start, offset);
            return Unsafe.ReadUnaligned<Vector128<float>>(ref Unsafe.As<float, byte>(ref element));
        }

        [MethodImpl(HotInline)]
        private static void WriteVector128(Span<float> data, int offset, Vector128<float> value)
        {
            ref float start = ref MemoryMarshal.GetReference(data);
            ref float element = ref Unsafe.Add(ref start, offset);
            Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref element), value);
        }

        [MethodImpl(HotInline)]
        internal static float HorizontalSum(Vector256<float> v)
        {
            // SIMD shuffle reduction: no stack spill
            // Step 1: Add upper 128 bits to lower 128 bits
            var lo = v.GetLower();
            var hi = Avx.ExtractVector128(v, 1);
            var sum128 = Sse.Add(lo, hi);
            return HorizontalSum(sum128);
        }

        [MethodImpl(HotInline)]
        internal static float HorizontalMax(Vector256<float> v)
        {
            var lo = v.GetLower();
            var hi = Avx.ExtractVector128(v, 1);
            var max128 = Sse.Max(lo, hi);
            // [a, b, c, d] -> shuffle to get [c, d, a, b], then max
            var shuf = Sse.Shuffle(max128, max128, 0b_01_00_11_10); // swap hi/lo pairs
            max128 = Sse.Max(max128, shuf);
            shuf = Sse.Shuffle(max128, max128, 0b_10_11_00_01); // swap adjacent
            max128 = Sse.Max(max128, shuf);
            return max128.ToScalar();
        }

        [MethodImpl(HotInline)]
        private static float HorizontalMin(Vector256<float> v)
        {
            var lo = v.GetLower();
            var hi = Avx.ExtractVector128(v, 1);
            var min128 = Sse.Min(lo, hi);
            var shuf = Sse.Shuffle(min128, min128, 0b_01_00_11_10);
            min128 = Sse.Min(min128, shuf);
            shuf = Sse.Shuffle(min128, min128, 0b_10_11_00_01);
            min128 = Sse.Min(min128, shuf);
            return min128.ToScalar();
        }

        [MethodImpl(HotInline)]
        private static float HorizontalSum(Vector128<float> v)
        {
#if NET8_0_OR_GREATER
            if (AdvSimd.Arm64.IsSupported)
            {
                // ARM NEON: pairwise add reduction
                var pair = AdvSimd.Arm64.AddPairwise(v, v); // [a+b, c+d, a+b, c+d]
                return pair.ToScalar() + pair.GetElement(1);
            }
#endif
            // SIMD shuffle reduction: [a, b, c, d]
            // movehdup: [b, b, d, d], add with [a, b, c, d] -> [a+b, ?, c+d, ?]
            if (Sse3.IsSupported)
            {
                var shuf = Sse3.MoveHighAndDuplicate(v); // [b, b, d, d]
                var sums = Sse.Add(v, shuf);              // [a+b, ?, c+d, ?]
                var hi = Sse.MoveHighToLow(sums, sums);   // [c+d, ?, ?, ?]
                return Sse.AddScalar(sums, hi).ToScalar(); // a+b+c+d
            }
            if (Sse.IsSupported)
            {
                // SSE fallback
                var shuf2 = Sse.Shuffle(v, v, 0b_10_11_00_01); // [b, a, d, c]
                var sums2 = Sse.Add(v, shuf2);                  // [a+b, a+b, c+d, c+d]
                var hi2 = Sse.MoveHighToLow(sums2, sums2);      // [c+d, c+d, ?, ?]
                return Sse.AddScalar(sums2, hi2).ToScalar();     // a+b+c+d
            }
            // Scalar fallback for platforms without SSE or NEON
            return v.GetElement(0) + v.GetElement(1) + v.GetElement(2) + v.GetElement(3);
        }

        [MethodImpl(HotInline)]
        private static Vector256<double> ReadVector256Double(ReadOnlySpan<double> data, int offset)
        {
            ref double start = ref MemoryMarshal.GetReference(data);
            ref double element = ref Unsafe.Add(ref start, offset);
            return Unsafe.ReadUnaligned<Vector256<double>>(ref Unsafe.As<double, byte>(ref element));
        }

        [MethodImpl(HotInline)]
        private static void WriteVector256Double(Span<double> data, int offset, Vector256<double> value)
        {
            ref double start = ref MemoryMarshal.GetReference(data);
            ref double element = ref Unsafe.Add(ref start, offset);
            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref element), value);
        }

        [MethodImpl(HotInline)]
        private static Vector128<double> ReadVector128Double(ReadOnlySpan<double> data, int offset)
        {
            ref double start = ref MemoryMarshal.GetReference(data);
            ref double element = ref Unsafe.Add(ref start, offset);
            return Unsafe.ReadUnaligned<Vector128<double>>(ref Unsafe.As<double, byte>(ref element));
        }

        [MethodImpl(HotInline)]
        private static void WriteVector128Double(Span<double> data, int offset, Vector128<double> value)
        {
            ref double start = ref MemoryMarshal.GetReference(data);
            ref double element = ref Unsafe.Add(ref start, offset);
            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref element), value);
        }

        [MethodImpl(HotInline)]
        internal static double HorizontalSum(Vector256<double> v)
        {
            // SIMD shuffle reduction: add upper 128 to lower 128, then reduce 128-bit
            var lo = v.GetLower();
            var hi = Avx.ExtractVector128(v.AsDouble(), 1);
            var sum128 = Sse2.Add(lo, hi);
            return HorizontalSum(sum128);
        }

        [MethodImpl(HotInline)]
        private static double HorizontalSum(Vector128<double> v)
        {
#if NET8_0_OR_GREATER
            if (AdvSimd.Arm64.IsSupported)
            {
                return AdvSimd.Arm64.AddPairwiseScalar(v).ToScalar();
            }
#endif
            if (Sse2.IsSupported)
            {
                // [a, b] -> shuffle to [b, a], add -> [a+b, a+b]
                var hi = Sse2.Shuffle(v, v, 0b_01);
                return Sse2.AddScalar(v, hi).ToScalar();
            }
            // Scalar fallback
            return v.GetElement(0) + v.GetElement(1);
        }
#endif

    #region Type Conversion

    /// <summary>
    /// Converts float span to Half span. Uses unrolled loop for better throughput.
    /// </summary>
    [MethodImpl(Hot)]
    public static void ConvertToHalf(ReadOnlySpan<float> source, Span<Half> destination)
    {
        int i = 0;
        int length = source.Length;

        // 4x unrolled scalar conversion (Half has no native SIMD on most hardware)
        for (; i + 4 <= length; i += 4)
        {
            destination[i] = (Half)source[i];
            destination[i + 1] = (Half)source[i + 1];
            destination[i + 2] = (Half)source[i + 2];
            destination[i + 3] = (Half)source[i + 3];
        }

        for (; i < length; i++)
            destination[i] = (Half)source[i];
    }

    /// <summary>
    /// Converts a Half span to a float span. Each range is decoded with a bit-exact AVX2 IEEE-754
    /// half→float kernel (<see cref="HalfToSingleRange"/>) and large spans are split across cores.
    /// </summary>
    /// <remarks>
    /// fp16-resident inference (storing large weight matrices as <see cref="Half"/> and upcasting to fp32
    /// per forward) drives GBs of conversions through this kernel; the previous single-threaded scalar
    /// <c>(float)Half</c> pass was the dominant cost of a foundation-scale forward. This path is
    /// embarrassingly parallel and element-wise, so it is split across cores (grain-gated — small spans
    /// stay inline) and each chunk uses the vectorized decode. Bit-identical to the scalar conversion.
    /// </remarks>
    public static unsafe void ConvertToSingle(ReadOnlySpan<Half> source, Span<float> destination)
    {
        // Public + writes through raw pointers below, so validate lengths before pinning: a shorter
        // destination would overrun. Matches the FromHalfSpan wrapper's equal-length contract.
        if (source.Length != destination.Length)
            throw new ArgumentException(
                $"Source length ({source.Length}) must equal destination length ({destination.Length}).",
                nameof(destination));
        int length = source.Length;
        if (length == 0) return;

        // Parallel-conversion tuning knobs (named so threshold tuning stays reviewable):
        const int ParallelThresholdElements = 1 << 15; // below this, run inline — dispatch would dominate
        const int TargetElementsPerChunk = 1 << 13;    // work granularity: ~one L1-sized chunk per task
        const int ChunksPerCore = 4;                   // oversubscribe cores for load balance

        int cores = CpuParallelSettings.MaxDegreeOfParallelism;
        if (cores > 1 && length >= ParallelThresholdElements)
        {
            fixed (Half* pSrcRoot = source)
            fixed (float* pDstRoot = destination)
            {
                IntPtr ipS = (IntPtr)pSrcRoot, ipD = (IntPtr)pDstRoot;
                int lengthCap = length;
                int numChunks = Math.Min(cores * ChunksPerCore, Math.Max(1, length / TargetElementsPerChunk));
                int per = (length + numChunks - 1) / numChunks;
                PersistentParallelExecutor.Instance.Execute(numChunks, (long)length, chunk =>
                {
                    int s = chunk * per;
                    if (s >= lengthCap) return;
                    int e = Math.Min(s + per, lengthCap);
                    HalfToSingleRange((Half*)ipS, (float*)ipD, s, e);
                });
            }
            return;
        }

        fixed (Half* pSrc = source)
        fixed (float* pDst = destination)
            HalfToSingleRange(pSrc, pDst, 0, length);
    }

    /// <summary>
    /// Bit-exact Half→float conversion for <paramref name="dst"/>[start..end). Uses an AVX2 IEEE-754 half
    /// decode (8 lanes/iteration) when supported, else the 4× scalar fallback. The vectorized path is
    /// validated to produce results identical to <c>(float)Half</c> for all 65536 half bit patterns
    /// (normal, subnormal, ±zero, ±Inf, and NaN payloads — note <c>(float)Half</c> quiets NaNs by forcing
    /// the float quiet bit, which this path reproduces).
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void HalfToSingleRange([ReadOnlyOperand] Half* src, float* dst, int start, int end)
    {
        int j = start;
#if NET8_0_OR_GREATER
        if (Avx2.IsSupported && end - start >= 8)
        {
            ushort* us = (ushort*)src;
            var expMask = Vector256.Create(0x1Fu);
            var mantMask = Vector256.Create(0x3FFu);
            var signIn = Vector256.Create(0x8000u);
            var normalExpAdj = Vector256.Create(112u);    // 127 - 15
            var infNanExp = Vector256.Create(0x7F800000u);
            var quietBitV = Vector256.Create(0x400000u);
            var denormScale = Vector256.Create(5.9604644775390625e-08f); // 2^-24, exact
            for (; j + 8 <= end; j += 8)
            {
                var h = Avx2.ConvertToVector256Int32(Sse2.LoadVector128(us + j)).AsUInt32();
                var sign = Avx2.ShiftLeftLogical(Avx2.And(h, signIn), 16);
                var exp5 = Avx2.And(Avx2.ShiftRightLogical(h, 10), expMask);
                var mant = Avx2.And(h, mantMask);
                var mantShift = Avx2.ShiftLeftLogical(mant, 13);

                // Normal: ((exp5 + 112) << 23) | (mant << 13)
                var normal = Avx2.Or(Avx2.ShiftLeftLogical(Avx2.Add(exp5, normalExpAdj), 23), mantShift);
                // Inf/NaN (exp5 == 0x1F): 0x7F800000 | (mant << 13), with the float quiet bit forced on for
                // NaN (mant != 0) to match (float)Half; Inf (mant == 0) left alone.
                var isInfNan = Avx2.CompareEqual(exp5, expMask);
                var mantIsZero = Avx2.CompareEqual(mant, Vector256<uint>.Zero);
                var isNan = Avx2.AndNot(mantIsZero, isInfNan);
                var infnan = Avx2.Or(Avx2.Or(infNanExp, mantShift), Avx2.And(isNan, quietBitV));
                // Zero/subnormal (exp5 == 0): value = mant * 2^-24, exact in float (mant < 1024).
                var denorm = Avx.Multiply(Avx.ConvertToVector256Single(mant.AsInt32()), denormScale).AsUInt32();

                var isZeroDen = Avx2.CompareEqual(exp5, Vector256<uint>.Zero);
                var notSpecial = Avx2.Xor(Avx2.Or(isInfNan, isZeroDen), Vector256<uint>.AllBitsSet);
                var body = Avx2.Or(Avx2.Or(Avx2.And(normal, notSpecial), Avx2.And(infnan, isInfNan)),
                                   Avx2.And(denorm, isZeroDen));
                Avx.Store(dst + j, Avx2.Or(sign, body).AsSingle());
            }
        }
#endif
        for (; j + 4 <= end; j += 4)
        {
            dst[j] = (float)src[j];
            dst[j + 1] = (float)src[j + 1];
            dst[j + 2] = (float)src[j + 2];
            dst[j + 3] = (float)src[j + 3];
        }
        for (; j < end; j++) dst[j] = (float)src[j];
    }

#if NET8_0_OR_GREATER
    /// <summary>True when <see cref="Fp16To32Vec8"/>'s AVX2 path is available.</summary>
    internal static bool Fp16Vec8Supported => Avx2.IsSupported;

    /// <summary>
    /// Bit-exact AVX2 IEEE-754 decode of 8 contiguous Half bit-patterns (<paramref name="us"/> as ushort*)
    /// into 8 floats at <paramref name="dst"/>. Same algorithm as <see cref="HalfToSingleRange"/> (validated
    /// identical to <c>(float)Half</c> for all 65536 patterns incl. NaN-quieting); factored out so the
    /// fused fp16-weight GEMM packer (SgemmFp16WeightB) converts during packing without a scalar pass.
    /// Caller must ensure AVX2 (<see cref="Fp16Vec8Supported"/>) and 8 readable/writable lanes.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static unsafe void Fp16To32Vec8([ReadOnlyOperand] ushort* us, float* dst)
    {
        var h = Avx2.ConvertToVector256Int32(Sse2.LoadVector128(us)).AsUInt32();
        var sign = Avx2.ShiftLeftLogical(Avx2.And(h, Vector256.Create(0x8000u)), 16);
        var exp5 = Avx2.And(Avx2.ShiftRightLogical(h, 10), Vector256.Create(0x1Fu));
        var mant = Avx2.And(h, Vector256.Create(0x3FFu));
        var mantShift = Avx2.ShiftLeftLogical(mant, 13);
        var normal = Avx2.Or(Avx2.ShiftLeftLogical(Avx2.Add(exp5, Vector256.Create(112u)), 23), mantShift);
        var isInfNan = Avx2.CompareEqual(exp5, Vector256.Create(0x1Fu));
        var mantIsZero = Avx2.CompareEqual(mant, Vector256<uint>.Zero);
        var isNan = Avx2.AndNot(mantIsZero, isInfNan);
        var quietBit = Avx2.And(isNan, Vector256.Create(0x400000u));
        var infnan = Avx2.Or(Avx2.Or(Vector256.Create(0x7F800000u), mantShift), quietBit);
        var denorm = Avx.Multiply(Avx.ConvertToVector256Single(mant.AsInt32()),
                                  Vector256.Create(5.9604644775390625e-08f)).AsUInt32();
        var isZeroDen = Avx2.CompareEqual(exp5, Vector256<uint>.Zero);
        var notSpecial = Avx2.Xor(Avx2.Or(isInfNan, isZeroDen), Vector256<uint>.AllBitsSet);
        var body = Avx2.Or(Avx2.Or(Avx2.And(normal, notSpecial), Avx2.And(infnan, isInfNan)),
                           Avx2.And(denorm, isZeroDen));
        Avx.Store(dst, Avx2.Or(sign, body).AsSingle());
    }
#endif

    /// <summary>
    /// Converts double span to float span using AVX narrowing conversion.
    /// </summary>
    [MethodImpl(Hot)]
    public static void ConvertDoubleToFloat(ReadOnlySpan<double> source, Span<float> destination)
    {
        int i = 0;
        int length = source.Length;

#if NET8_0_OR_GREATER
        if (Avx.IsSupported)
        {
            ref double srcRef = ref MemoryMarshal.GetReference(source);
            ref float dstRef = ref MemoryMarshal.GetReference(destination);

            // Process 4 doubles -> 4 floats per iteration using VCVTPD2PS
            for (; i + 4 <= length; i += 4)
            {
                var doubleVec = Vector256.LoadUnsafe(ref srcRef, (nuint)i);
                var floatVec = Avx.ConvertToVector128Single(doubleVec);
                floatVec.StoreUnsafe(ref dstRef, (nuint)i);
            }
        }
#endif

        // Scalar tail
        for (; i < length; i++)
            destination[i] = (float)source[i];
    }

    #endregion

    #region Softmax

        /// <summary>
        /// Computes softmax over rows of a 2D float array laid out contiguously.
        /// Each row of length <paramref name="axisSize"/> is processed independently.
        /// Uses unsafe pointers for maximum throughput.
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void Softmax(ReadOnlySpan<float> input, Span<float> output, int outerSize, int axisSize)
        {
            int totalElements = outerSize * axisSize;
            if (input.Length < totalElements)
                throw new ArgumentException($"Input span length {input.Length} is less than outerSize*axisSize ({totalElements}).", nameof(input));
            if (output.Length < totalElements)
                throw new ArgumentException($"Output span length {output.Length} is less than outerSize*axisSize ({totalElements}).", nameof(output));

            fixed (float* pIn = input)
            fixed (float* pOut = output)
            {
#if NET5_0_OR_GREATER
                // oneDNN path: fused SVML-accelerated softmax in a single call.
                // Processes ALL rows in one primitive execution (2 optimized passes).
                if (OneDnnProvider.TrySoftmax(pIn, pOut, outerSize, axisSize))
                    return;
#endif

                for (int row = 0; row < outerSize; row++)
                {
                    float* rowIn = pIn + row * axisSize;
                    float* rowOut = pOut + row * axisSize;
                    SoftmaxRowUnsafe(rowIn, rowOut, axisSize);
                }
            }
        }

        /// <summary>
        /// Computes softmax for a single contiguous row using unsafe pointers.
        /// Uses 4x-unrolled AVX-512 / AVX2+FMA vectorization for max, exp+sum, and normalize
        /// across all row lengths (including vocab-sized rows &gt; 2048) with 8-wide and scalar tails.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe void SoftmaxRowUnsafe([ReadOnlyOperand] float* input, float* output, int length)
        {
            if (length <= 0) return;
            if (length <= 2048)
            {
                SoftmaxRowVectorized(input, output, length);
                return;
            }
            SoftmaxRowLargeVectorized(input, output, length);
        }

        /// <summary>
        /// High-accuracy vectorized softmax for large (vocab-sized, &gt; 2048) rows.
        /// Uses <see cref="FastExp256"/> (~1e-6 relative error)
        /// with FP64 sum accumulation so normalized probabilities stay within ~1e-6 of exact MathF.Exp
        /// across wide vocabularies while remaining AVX2+FMA vectorized.
        /// </summary>
        [MethodImpl(Hot)]
        private static unsafe void SoftmaxRowLargeVectorized([ReadOnlyOperand] float* input, float* output, int length)
        {
            float maxVal = float.NegativeInfinity;
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                var vmax0 = Vector256.Create(float.NegativeInfinity);
                var vmax1 = vmax0; var vmax2 = vmax0; var vmax3 = vmax0;
                int simdLen = length & ~31;
                for (; i < simdLen; i += 32)
                {
                    vmax0 = Avx.Max(vmax0, Avx.LoadVector256(input + i));
                    vmax1 = Avx.Max(vmax1, Avx.LoadVector256(input + i + 8));
                    vmax2 = Avx.Max(vmax2, Avx.LoadVector256(input + i + 16));
                    vmax3 = Avx.Max(vmax3, Avx.LoadVector256(input + i + 24));
                }
                vmax0 = Avx.Max(Avx.Max(vmax0, vmax1), Avx.Max(vmax2, vmax3));
                int simd8 = length & ~7;
                for (; i < simd8; i += 8)
                    vmax0 = Avx.Max(vmax0, Avx.LoadVector256(input + i));
                maxVal = HorizontalMax(vmax0);
            }
#endif
            for (; i < length; i++)
                if (input[i] > maxVal) maxVal = input[i];

            double sumExp = 0.0;
            i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 8)
            {
                var vmaxBcast = Vector256.Create(maxVal);
                var vNegInf = Vector256.Create(float.NegativeInfinity);
                var vsum0 = Vector256<double>.Zero;
                var vsum1 = Vector256<double>.Zero;
                int simd8 = length & ~7;
                for (; i < simd8; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    var e = FastExp256(Avx.Subtract(x, vmaxBcast));
                    e = Avx.AndNot(Avx.Compare(x, vNegInf, FloatComparisonMode.OrderedEqualNonSignaling), e);
                    Avx.Store(output + i, e);
                    vsum0 = Avx.Add(vsum0, Avx.ConvertToVector256Double(e.GetLower()));
                    vsum1 = Avx.Add(vsum1, Avx.ConvertToVector256Double(e.GetUpper()));
                }
                var vsum = Avx.Add(vsum0, vsum1);
                var pair = Sse2.Add(vsum.GetLower(), vsum.GetUpper());
                sumExp = pair.GetElement(0) + pair.GetElement(1);
            }
#endif
            for (; i < length; i++)
            {
                float xi = input[i];
                float e = float.IsNegativeInfinity(xi) ? 0f : (float)Math.Exp((double)xi - maxVal);
                output[i] = e;
                sumExp += e;
            }

            // Every exp is >= 0, so the sum is positive, zero (an all -inf row) or NaN. Only zero skips normalization;
            // a NaN sum must still reach every element.
            if (sumExp <= 0.0) return;
            float invSum = (float)(1.0 / sumExp);
            i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                var vInvSum = Vector256.Create(invSum);
                int simdLen = length & ~31;
                for (; i < simdLen; i += 32)
                {
                    Avx.Store(output + i, Avx.Multiply(Avx.LoadVector256(output + i), vInvSum));
                    Avx.Store(output + i + 8, Avx.Multiply(Avx.LoadVector256(output + i + 8), vInvSum));
                    Avx.Store(output + i + 16, Avx.Multiply(Avx.LoadVector256(output + i + 16), vInvSum));
                    Avx.Store(output + i + 24, Avx.Multiply(Avx.LoadVector256(output + i + 24), vInvSum));
                }
                int simd8 = length & ~7;
                for (; i < simd8; i += 8)
                    Avx.Store(output + i, Avx.Multiply(Avx.LoadVector256(output + i), vInvSum));
            }
#endif
            for (; i < length; i++)
                output[i] *= invSum;
        }

        [MethodImpl(Hot)]
        private static unsafe void SoftmaxRowVectorized([ReadOnlyOperand] float* input, float* output, int length)
        {
            int i = 0;

            // Pass 1: Find max (SIMD 4x unrolled + 8-wide tail)
            float maxVal = float.NegativeInfinity;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                var vmax0 = Vector256.Create(float.NegativeInfinity);
                var vmax1 = vmax0; var vmax2 = vmax0; var vmax3 = vmax0;
                int simdLen = length & ~31;
                for (; i < simdLen; i += 32)
                {
                    vmax0 = Avx.Max(vmax0, Avx.LoadVector256(input + i));
                    vmax1 = Avx.Max(vmax1, Avx.LoadVector256(input + i + 8));
                    vmax2 = Avx.Max(vmax2, Avx.LoadVector256(input + i + 16));
                    vmax3 = Avx.Max(vmax3, Avx.LoadVector256(input + i + 24));
                }
                vmax0 = Avx.Max(Avx.Max(vmax0, vmax1), Avx.Max(vmax2, vmax3));
                int simd8 = length & ~7;
                for (; i < simd8; i += 8)
                    vmax0 = Avx.Max(vmax0, Avx.LoadVector256(input + i));
                maxVal = HorizontalMax(vmax0);
            }
            else if (Avx.IsSupported && length >= 8)
            {
                var vmax0 = Vector256.Create(float.NegativeInfinity);
                int simd8 = length & ~7;
                for (; i < simd8; i += 8)
                    vmax0 = Avx.Max(vmax0, Avx.LoadVector256(input + i));
                maxVal = HorizontalMax(vmax0);
            }
#endif
            for (; i < length; i++)
                if (input[i] > maxVal) maxVal = input[i];

            // Pass 2: Fused exp + store + sum (SIMD 4x unrolled + 8-wide tail). One exp kernel per width on every
            // vendor (see ExpUnsafe): an Intel-only table exp here made softmax round differently by CPU maker.
            float sumExp = 0f;
            i = 0;
#if NET5_0_OR_GREATER
#if NET8_0_OR_GREATER
            // AVX-512 path: 16-wide Vector512 doubles throughput vs the
            // AVX2 8-wide path. Requires CpuFeatures.HasAVX512F (Intel
            // Ice Lake+, Sapphire Rapids, AMD Zen 5). 2×-unroll for
            // pipelined 16-wide FMAs improves throughput over the AVX2
            // polynomial path, with the same bits (same polynomial, same
            // reduction order).
            if (CpuFeatures.HasAVX512F && length >= 32)
            {
                var vmaxBcast = Vector512.Create(maxVal);
                var vNegInf = Vector512.Create(float.NegativeInfinity);
                var vsum0 = Vector512<float>.Zero;
                var vsum1 = Vector512<float>.Zero;
                int simdLen = length & ~31;
                for (; i < simdLen; i += 32)
                {
                    var x0 = Avx512F.LoadVector512(input + i);
                    var x1 = Avx512F.LoadVector512(input + i + 16);
                    var e0 = FastExp512ForSoftmax(Avx512F.Subtract(x0, vmaxBcast));
                    var e1 = FastExp512ForSoftmax(Avx512F.Subtract(x1, vmaxBcast));
                    e0 = Vector512.ConditionalSelect(Vector512.Equals(x0, vNegInf), Vector512<float>.Zero, e0);
                    e1 = Vector512.ConditionalSelect(Vector512.Equals(x1, vNegInf), Vector512<float>.Zero, e1);
                    Avx512F.Store(output + i,      e0);
                    Avx512F.Store(output + i + 16, e1);
                    vsum0 = Avx512F.Add(vsum0, e0);
                    vsum1 = Avx512F.Add(vsum1, e1);
                }
                vsum0 = Avx512F.Add(vsum0, vsum1);
                var hi256 = vsum0.GetUpper();
                var lo256 = vsum0.GetLower();
                sumExp = HorizontalSum(Avx.Add(hi256, lo256));
            }
            else
#endif
            if (Avx2.IsSupported && Fma.IsSupported && length >= 32)
            {
                var vmaxBcast = Vector256.Create(maxVal);
                var vNegInf = Vector256.Create(float.NegativeInfinity);
                var vsum0 = Vector256<float>.Zero;
                var vsum1 = Vector256<float>.Zero;
                var vsum2 = Vector256<float>.Zero;
                var vsum3 = Vector256<float>.Zero;
                int simdLen = length & ~31;
                for (; i < simdLen; i += 32)
                {
                    var x0 = Avx.LoadVector256(input + i);
                    var x1 = Avx.LoadVector256(input + i + 8);
                    var x2 = Avx.LoadVector256(input + i + 16);
                    var x3 = Avx.LoadVector256(input + i + 24);
                    var e0 = FastExp256ForSoftmax(Avx.Subtract(x0, vmaxBcast));
                    var e1 = FastExp256ForSoftmax(Avx.Subtract(x1, vmaxBcast));
                    var e2 = FastExp256ForSoftmax(Avx.Subtract(x2, vmaxBcast));
                    var e3 = FastExp256ForSoftmax(Avx.Subtract(x3, vmaxBcast));
                    e0 = Avx.AndNot(Avx.Compare(x0, vNegInf, FloatComparisonMode.OrderedEqualNonSignaling), e0);
                    e1 = Avx.AndNot(Avx.Compare(x1, vNegInf, FloatComparisonMode.OrderedEqualNonSignaling), e1);
                    e2 = Avx.AndNot(Avx.Compare(x2, vNegInf, FloatComparisonMode.OrderedEqualNonSignaling), e2);
                    e3 = Avx.AndNot(Avx.Compare(x3, vNegInf, FloatComparisonMode.OrderedEqualNonSignaling), e3);
                    Avx.Store(output + i, e0);
                    Avx.Store(output + i + 8, e1);
                    Avx.Store(output + i + 16, e2);
                    Avx.Store(output + i + 24, e3);
                    vsum0 = Avx.Add(vsum0, e0);
                    vsum1 = Avx.Add(vsum1, e1);
                    vsum2 = Avx.Add(vsum2, e2);
                    vsum3 = Avx.Add(vsum3, e3);
                }
                // The AVX-512 path's grouping: its two accumulators pair group 0 with 2 and 1 with 3, so the two
                // paths give the same bits.
                vsum0 = Avx.Add(Avx.Add(vsum0, vsum2), Avx.Add(vsum1, vsum3));
                sumExp = HorizontalSum(vsum0);
            }
            else if (Avx2.IsSupported && Fma.IsSupported && length >= 8)
            {
                var vmaxBcast = Vector256.Create(maxVal);
                var vNegInf = Vector256.Create(float.NegativeInfinity);
                var vsum0 = Vector256<float>.Zero;
                int simd8 = length & ~7;
                for (; i < simd8; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    var e = FastExp256ForSoftmax(Avx.Subtract(x, vmaxBcast));
                    e = Avx.AndNot(Avx.Compare(x, vNegInf, FloatComparisonMode.OrderedEqualNonSignaling), e);
                    Avx.Store(output + i, e);
                    vsum0 = Avx.Add(vsum0, e);
                }
                sumExp = HorizontalSum(vsum0);
            }
#endif
            for (; i < length; i++)
            {
#if NET5_0_OR_GREATER
                float e = MathF.Exp(input[i] - maxVal);
#else
                float e = (float)Math.Exp(input[i] - maxVal);
#endif
                output[i] = e;
                sumExp += e;
            }

            // Pass 3: Normalize (SIMD 4x unrolled + 8-wide tail)
            if (sumExp == 0f) return;
            float invSum = 1f / sumExp;
            i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                var vInvSum = Vector256.Create(invSum);
                int simdLen = length & ~31;
                for (; i < simdLen; i += 32)
                {
                    Avx.Store(output + i, Avx.Multiply(Avx.LoadVector256(output + i), vInvSum));
                    Avx.Store(output + i + 8, Avx.Multiply(Avx.LoadVector256(output + i + 8), vInvSum));
                    Avx.Store(output + i + 16, Avx.Multiply(Avx.LoadVector256(output + i + 16), vInvSum));
                    Avx.Store(output + i + 24, Avx.Multiply(Avx.LoadVector256(output + i + 24), vInvSum));
                }
                int simd8 = length & ~7;
                for (; i < simd8; i += 8)
                    Avx.Store(output + i, Avx.Multiply(Avx.LoadVector256(output + i), vInvSum));
            }
            else if (Avx.IsSupported && length >= 8)
            {
                var vInvSum = Vector256.Create(invSum);
                int simd8 = length & ~7;
                for (; i < simd8; i += 8)
                    Avx.Store(output + i, Avx.Multiply(Avx.LoadVector256(output + i), vInvSum));
            }
#endif
            for (; i < length; i++)
                output[i] *= invSum;
        }

        /// <summary>
        /// Double-precision Softmax row using AVX2 + FastExpDouble256.
        /// Three-pass form: SIMD max reduction → SIMD subtract+exp+sum → SIMD multiply by invSum.
        /// All passes use 4-way unrolled Vector256&lt;double&gt; (16 doubles/iter).
        /// Closes the 18× Softmax_Double gap to libtorch's MKL-routed kernel.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe void SoftmaxRowDoubleUnsafe([ReadOnlyOperand] double* input, double* output, int length)
        {
            int j;
#if NET5_0_OR_GREATER
            // Pass 1: SIMD max (4x unrolled Vector256<double> = 16 doubles/iter)
            double maxVal = double.NegativeInfinity;
            j = 0;
            if (Avx2.IsSupported && length >= 16)
            {
                var vm0 = Vector256.Create(double.NegativeInfinity);
                var vm1 = vm0; var vm2 = vm0; var vm3 = vm0;
                int simdLen = length & ~15;
                for (; j < simdLen; j += 16)
                {
                    vm0 = Avx.Max(vm0, Avx.LoadVector256(input + j));
                    vm1 = Avx.Max(vm1, Avx.LoadVector256(input + j + 4));
                    vm2 = Avx.Max(vm2, Avx.LoadVector256(input + j + 8));
                    vm3 = Avx.Max(vm3, Avx.LoadVector256(input + j + 12));
                }
                vm0 = Avx.Max(Avx.Max(vm0, vm1), Avx.Max(vm2, vm3));
                // Horizontal max of 4 doubles
                var hi = vm0.GetUpper();
                var lo = vm0.GetLower();
                var pmax = Sse2.Max(hi, lo);
                double a0 = pmax.GetElement(0);
                double a1 = pmax.GetElement(1);
                maxVal = a0 > a1 ? a0 : a1;
            }
            for (; j < length; j++)
                if (input[j] > maxVal) maxVal = input[j];

            // Pass 2: output[j] = exp(input[j] - max), accumulate sum.
            // 4x unrolled Vector256<double> with FastExpDouble256.
            double sumExp = 0.0;
            j = 0;
            if (Avx2.IsSupported && Fma.IsSupported && length >= 16)
            {
                var vMaxBc = Vector256.Create(maxVal);
                var vsum0 = Vector256<double>.Zero;
                var vsum1 = Vector256<double>.Zero;
                var vsum2 = Vector256<double>.Zero;
                var vsum3 = Vector256<double>.Zero;
                int simdLen = length & ~15;
                for (; j < simdLen; j += 16)
                {
                    var e0 = FastExpDouble256(Avx.Subtract(Avx.LoadVector256(input + j),       vMaxBc));
                    var e1 = FastExpDouble256(Avx.Subtract(Avx.LoadVector256(input + j + 4),   vMaxBc));
                    var e2 = FastExpDouble256(Avx.Subtract(Avx.LoadVector256(input + j + 8),   vMaxBc));
                    var e3 = FastExpDouble256(Avx.Subtract(Avx.LoadVector256(input + j + 12),  vMaxBc));
                    Avx.Store(output + j,      e0);
                    Avx.Store(output + j + 4,  e1);
                    Avx.Store(output + j + 8,  e2);
                    Avx.Store(output + j + 12, e3);
                    vsum0 = Avx.Add(vsum0, e0);
                    vsum1 = Avx.Add(vsum1, e1);
                    vsum2 = Avx.Add(vsum2, e2);
                    vsum3 = Avx.Add(vsum3, e3);
                }
                vsum0 = Avx.Add(Avx.Add(vsum0, vsum1), Avx.Add(vsum2, vsum3));
                // Horizontal sum of 4 doubles
                var hi = vsum0.GetUpper();
                var lo = vsum0.GetLower();
                var sum2 = Sse2.Add(hi, lo);
                sumExp = sum2.GetElement(0) + sum2.GetElement(1);
            }
            for (; j < length; j++)
            {
                double e = Math.Exp(input[j] - maxVal);
                output[j] = e;
                sumExp += e;
            }

            // Pass 3: output[j] *= 1 / sumExp (SIMD multiply, 4x unrolled).
            if (sumExp == 0.0) return;
            double invSum = 1.0 / sumExp;
            j = 0;
            if (Avx.IsSupported && length >= 16)
            {
                var vInvSum = Vector256.Create(invSum);
                int simdLen = length & ~15;
                for (; j < simdLen; j += 16)
                {
                    Avx.Store(output + j,      Avx.Multiply(Avx.LoadVector256(output + j),      vInvSum));
                    Avx.Store(output + j + 4,  Avx.Multiply(Avx.LoadVector256(output + j + 4),  vInvSum));
                    Avx.Store(output + j + 8,  Avx.Multiply(Avx.LoadVector256(output + j + 8),  vInvSum));
                    Avx.Store(output + j + 12, Avx.Multiply(Avx.LoadVector256(output + j + 12), vInvSum));
                }
            }
#else
            // Scalar fallback for net471 / no-AVX
            double maxVal = double.NegativeInfinity;
            for (j = 0; j < length; j++) if (input[j] > maxVal) maxVal = input[j];
            double sumExp = 0.0;
            for (j = 0; j < length; j++) { double e = Math.Exp(input[j] - maxVal); output[j] = e; sumExp += e; }
            if (sumExp == 0.0) return;
            double invSum = 1.0 / sumExp;
            j = 0;
#endif
            for (; j < length; j++)
                output[j] *= invSum;
        }

        /// <summary><c>row[i] += bias[i]</c>, returning the maximum of the updated row: the bias add and the softmax max
        /// in one pass.</summary>
        [MethodImpl(Hot)]
        internal static unsafe float AddInPlaceAndMaxUnsafe(float* row, float* bias, int length)
        {
            int i = 0;
            float max = float.NegativeInfinity;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 16)
            {
                var m0 = Vector256.Create(float.NegativeInfinity);
                var m1 = m0;
                int simdLength = length & ~15;
                for (; i < simdLength; i += 16)
                {
                    var v0 = Avx.Add(Avx.LoadVector256(row + i), Avx.LoadVector256(bias + i));
                    var v1 = Avx.Add(Avx.LoadVector256(row + i + 8), Avx.LoadVector256(bias + i + 8));
                    Avx.Store(row + i, v0);
                    Avx.Store(row + i + 8, v1);
                    m0 = Avx.Max(m0, v0);
                    m1 = Avx.Max(m1, v1);
                }
                var m = Avx.Max(m0, m1);
                var lo = Sse.Max(m.GetLower(), m.GetUpper());
                lo = Sse.Max(lo, Sse.Shuffle(lo, lo, 0b_01_00_11_10));
                lo = Sse.Max(lo, Sse.Shuffle(lo, lo, 0b_10_11_00_01));
                max = lo.ToScalar();
            }
#endif
            for (; i < length; i++)
            {
                float v = row[i] + bias[i];
                row[i] = v;
                if (v > max) max = v;
            }
            return max;
        }

        /// <summary>
        /// Cross-entropy of one logit row (plus <paramref name="bias"/> when non-null) against a class id, overwriting the
        /// row with its gradient:
        /// <c>row[v] = (softmax(row)[v] - [v == target]) * scale</c>. Returns the row's loss
        /// <c>logsumexp(row) - row[target]</c>.
        /// </summary>
        /// <remarks>
        /// One max pass, one fused exp-and-sum pass that stores the exponentials in place, and one scale pass, all
        /// SIMD. SoftmaxRowUnsafe falls back to a scalar MathF.Exp loop for rows longer than 2048, which is every row of
        /// an LM head. Uses FastExp256, the exp every AVX2 CPU uses (see ExpUnsafe), so the result does not depend on
        /// the CPU vendor; the sum is accumulated in double per 32-element block, so a 50k-wide row does not lose the small
        /// terms to float rounding.
        /// </remarks>
        [MethodImpl(Hot)]
        internal static unsafe double CrossEntropyGradRowUnsafe(float* row, float* bias, int length, int target, float scale)
        {
            float max = bias is null ? MaxUnsafe(row, length) : AddInPlaceAndMaxUnsafe(row, bias, length);
            float shiftedTarget = row[target] - max;
            double sum = 0.0;
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 32)
            {
                var vmax = Vector256.Create(max);
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    var e0 = FastExp256(Avx.Subtract(Avx.LoadVector256(row + i), vmax));
                    var e1 = FastExp256(Avx.Subtract(Avx.LoadVector256(row + i + 8), vmax));
                    var e2 = FastExp256(Avx.Subtract(Avx.LoadVector256(row + i + 16), vmax));
                    var e3 = FastExp256(Avx.Subtract(Avx.LoadVector256(row + i + 24), vmax));
                    Avx.Store(row + i, e0);
                    Avx.Store(row + i + 8, e1);
                    Avx.Store(row + i + 16, e2);
                    Avx.Store(row + i + 24, e3);
                    sum += HorizontalSum(Avx.Add(Avx.Add(e0, e1), Avx.Add(e2, e3)));
                }
            }
#endif
            for (; i < length; i++)
            {
                float e = MathF.Exp(row[i] - max);
                row[i] = e;
                sum += e;
            }

            MultiplyScalarUnsafe(row, (float)(scale / sum), row, length);
            row[target] -= scale;
            return Math.Log(sum) - shiftedTarget;
        }

        /// <summary>
        /// Computes log_softmax for a single contiguous row using unsafe pointers.
        /// log_softmax(x) = (x - max) - log(sum(exp(x - max)))
        /// Uses inline FastExp256 to avoid per-call overhead.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe void LogSoftmaxRowUnsafe([ReadOnlyOperand] float* input, float* output, int length)
        {

            int i = 0;

            // Step 1: Find max for numerical stability
            float maxVal = float.NegativeInfinity;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                var vmax0 = Vector256.Create(float.NegativeInfinity);
                var vmax1 = vmax0;
                var vmax2 = vmax0;
                var vmax3 = vmax0;
                int simdLen = length & ~31;
                for (; i < simdLen; i += 32)
                {
                    vmax0 = Avx.Max(vmax0, Avx.LoadVector256(input + i));
                    vmax1 = Avx.Max(vmax1, Avx.LoadVector256(input + i + 8));
                    vmax2 = Avx.Max(vmax2, Avx.LoadVector256(input + i + 16));
                    vmax3 = Avx.Max(vmax3, Avx.LoadVector256(input + i + 24));
                }
                vmax0 = Avx.Max(Avx.Max(vmax0, vmax1), Avx.Max(vmax2, vmax3));
                maxVal = HorizontalMax(vmax0);
            }
#endif
            for (; i < length; i++)
            {
                if (input[i] > maxVal) maxVal = input[i];
            }

            // Fused Step 2+3: subtract max, store shifted values, and accumulate sum(exp) in ONE pass
            float sumExp = 0f;
            i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 32)
            {
                var vmaxBcast = Vector256.Create(maxVal);
                var vsum0 = Vector256<float>.Zero;
                var vsum1 = Vector256<float>.Zero;
                var vsum2 = Vector256<float>.Zero;
                var vsum3 = Vector256<float>.Zero;
                int simdLen = length & ~31;
                for (; i < simdLen; i += 32)
                {
                    var s0 = Avx.Subtract(Avx.LoadVector256(input + i), vmaxBcast);
                    var s1 = Avx.Subtract(Avx.LoadVector256(input + i + 8), vmaxBcast);
                    var s2 = Avx.Subtract(Avx.LoadVector256(input + i + 16), vmaxBcast);
                    var s3 = Avx.Subtract(Avx.LoadVector256(input + i + 24), vmaxBcast);
                    Avx.Store(output + i, s0);
                    Avx.Store(output + i + 8, s1);
                    Avx.Store(output + i + 16, s2);
                    Avx.Store(output + i + 24, s3);
                    vsum0 = Avx.Add(vsum0, FastExp256(s0));
                    vsum1 = Avx.Add(vsum1, FastExp256(s1));
                    vsum2 = Avx.Add(vsum2, FastExp256(s2));
                    vsum3 = Avx.Add(vsum3, FastExp256(s3));
                }
                vsum0 = Avx.Add(Avx.Add(vsum0, vsum1), Avx.Add(vsum2, vsum3));
                sumExp = HorizontalSum(vsum0);
            }
#endif
            for (; i < length; i++)
            {
                float shifted = input[i] - maxVal;
                output[i] = shifted;
#if NET5_0_OR_GREATER
                sumExp += MathF.Exp(shifted);
#else
                sumExp += (float)Math.Exp(shifted);
#endif
            }

            // Step 4: output[i] = shifted[i] - log(sumExp)
            float logSumExp = 0f;
#if NET5_0_OR_GREATER
            logSumExp = MathF.Log(sumExp);
#else
            logSumExp = (float)Math.Log(sumExp);
#endif
            i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                var vLogSum = Vector256.Create(logSumExp);
                int simdLen = length & ~31;
                for (; i < simdLen; i += 32)
                {
                    Avx.Store(output + i, Avx.Subtract(Avx.LoadVector256(output + i), vLogSum));
                    Avx.Store(output + i + 8, Avx.Subtract(Avx.LoadVector256(output + i + 8), vLogSum));
                    Avx.Store(output + i + 16, Avx.Subtract(Avx.LoadVector256(output + i + 16), vLogSum));
                    Avx.Store(output + i + 24, Avx.Subtract(Avx.LoadVector256(output + i + 24), vLogSum));
                }
            }
#endif
            for (; i < length; i++)
            {
                output[i] -= logSumExp;
            }
        }

        /// <summary>
        /// Writes exp(input[i] - shift) to <paramref name="output"/> and returns their sum, accumulated in double.
        /// </summary>
        /// <remarks>
        /// A float running sum drops the small terms of a long row once it nears 1: with one logit at the row's maximum
        /// and 49,151 at -15, each exp(-15) = 3.06e-7 added to a sum near 1 rounds to 3 ulp (3.58e-7), in every SIMD
        /// lane that holds the maximum as well as in a scalar loop, and log(sum) (the cross-entropy of a confident row)
        /// came out 17% high. The exponentials stay float; each 8-lane block is widened and summed in double.
        /// </remarks>
        [MethodImpl(HotInline)]
        internal static unsafe double ExpShiftedSumUnsafe([ReadOnlyOperand] float* input, float* output, float shift, int length)
        {
            int i = 0;
            double sum = 0.0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 16)
            {
                var vshift = Vector256.Create(shift);
                var acc0 = Vector256<double>.Zero;
                var acc1 = Vector256<double>.Zero;
                int simdLen = length & ~7;
                for (; i < simdLen; i += 8)
                {
                    var e = FastExp256(Avx.Subtract(Avx.LoadVector256(input + i), vshift));
                    Avx.Store(output + i, e);
                    acc0 = Avx.Add(acc0, Avx.ConvertToVector256Double(e.GetLower()));
                    acc1 = Avx.Add(acc1, Avx.ConvertToVector256Double(e.GetUpper()));
                }
                var acc = Avx.Add(acc0, acc1);
                var pair = Sse2.Add(acc.GetLower(), acc.GetUpper());
                sum = pair.GetElement(0) + pair.GetElement(1);
            }
#endif
            for (; i < length; i++)
            {
                float e = (float)Math.Exp(input[i] - shift);
                output[i] = e;
                sum += e;
            }
            return sum;
        }

    #endregion

    #region Backward Kernels

        /// <summary>
        /// SIMD-accelerated ReLU backward: result[i] = input[i] > 0 ? grad[i] : 0
        /// Uses AVX2 compare + bitwise AND for zero-branch vectorization.
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void ReluBackwardUnsafe(float* grad, float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            // AVX-512: 16 floats per vector, 128 floats per iteration — 2x throughput vs AVX-256
            if (Avx512F.IsSupported)
            {
                var vzero = Vector512<float>.Zero;
                int simd128 = length & ~127;
                for (; i < simd128; i += 128)
                {
                    // input > 0 produces all-ones/all-zeros mask; AND with grad zeros out negative lanes
                    var m0 = Avx512F.CompareGreaterThan(Avx512F.LoadVector512(input + i), vzero).AsInt32();
                    var m1 = Avx512F.CompareGreaterThan(Avx512F.LoadVector512(input + i + 16), vzero).AsInt32();
                    var m2 = Avx512F.CompareGreaterThan(Avx512F.LoadVector512(input + i + 32), vzero).AsInt32();
                    var m3 = Avx512F.CompareGreaterThan(Avx512F.LoadVector512(input + i + 48), vzero).AsInt32();
                    var m4 = Avx512F.CompareGreaterThan(Avx512F.LoadVector512(input + i + 64), vzero).AsInt32();
                    var m5 = Avx512F.CompareGreaterThan(Avx512F.LoadVector512(input + i + 80), vzero).AsInt32();
                    var m6 = Avx512F.CompareGreaterThan(Avx512F.LoadVector512(input + i + 96), vzero).AsInt32();
                    var m7 = Avx512F.CompareGreaterThan(Avx512F.LoadVector512(input + i + 112), vzero).AsInt32();
                    Avx512F.Store(output + i, Avx512F.And(Avx512F.LoadVector512(grad + i).AsInt32(), m0).AsSingle());
                    Avx512F.Store(output + i + 16, Avx512F.And(Avx512F.LoadVector512(grad + i + 16).AsInt32(), m1).AsSingle());
                    Avx512F.Store(output + i + 32, Avx512F.And(Avx512F.LoadVector512(grad + i + 32).AsInt32(), m2).AsSingle());
                    Avx512F.Store(output + i + 48, Avx512F.And(Avx512F.LoadVector512(grad + i + 48).AsInt32(), m3).AsSingle());
                    Avx512F.Store(output + i + 64, Avx512F.And(Avx512F.LoadVector512(grad + i + 64).AsInt32(), m4).AsSingle());
                    Avx512F.Store(output + i + 80, Avx512F.And(Avx512F.LoadVector512(grad + i + 80).AsInt32(), m5).AsSingle());
                    Avx512F.Store(output + i + 96, Avx512F.And(Avx512F.LoadVector512(grad + i + 96).AsInt32(), m6).AsSingle());
                    Avx512F.Store(output + i + 112, Avx512F.And(Avx512F.LoadVector512(grad + i + 112).AsInt32(), m7).AsSingle());
                }
                int simd16 = length & ~15;
                for (; i < simd16; i += 16)
                {
                    var m = Avx512F.CompareGreaterThan(Avx512F.LoadVector512(input + i), vzero).AsInt32();
                    Avx512F.Store(output + i, Avx512F.And(Avx512F.LoadVector512(grad + i).AsInt32(), m).AsSingle());
                }
            }
            if (Avx.IsSupported && i < length)
            {
                var vzero = Vector256<float>.Zero;
                // Process 64 floats (2 cache lines) per iteration with prefetch
                int simd64 = length & ~63;
                for (; i < simd64; i += 64)
                {
                    // Prefetch next 2 cache lines (256 bytes ahead = 64 floats)
                    if (i + 128 < length)
                    {
                        Sse.Prefetch1(input + i + 64);
                        Sse.Prefetch1(input + i + 80);
                        Sse.Prefetch1(grad + i + 64);
                        Sse.Prefetch1(grad + i + 80);
                    }
                    // Block 0: 32 floats
                    var mask0 = Avx.Compare(Avx.LoadVector256(input + i), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var mask1 = Avx.Compare(Avx.LoadVector256(input + i + 8), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var mask2 = Avx.Compare(Avx.LoadVector256(input + i + 16), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var mask3 = Avx.Compare(Avx.LoadVector256(input + i + 24), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    Avx.Store(output + i, Avx.And(Avx.LoadVector256(grad + i), mask0));
                    Avx.Store(output + i + 8, Avx.And(Avx.LoadVector256(grad + i + 8), mask1));
                    Avx.Store(output + i + 16, Avx.And(Avx.LoadVector256(grad + i + 16), mask2));
                    Avx.Store(output + i + 24, Avx.And(Avx.LoadVector256(grad + i + 24), mask3));
                    // Block 1: next 32 floats
                    var mask4 = Avx.Compare(Avx.LoadVector256(input + i + 32), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var mask5 = Avx.Compare(Avx.LoadVector256(input + i + 40), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var mask6 = Avx.Compare(Avx.LoadVector256(input + i + 48), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var mask7 = Avx.Compare(Avx.LoadVector256(input + i + 56), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    Avx.Store(output + i + 32, Avx.And(Avx.LoadVector256(grad + i + 32), mask4));
                    Avx.Store(output + i + 40, Avx.And(Avx.LoadVector256(grad + i + 40), mask5));
                    Avx.Store(output + i + 48, Avx.And(Avx.LoadVector256(grad + i + 48), mask6));
                    Avx.Store(output + i + 56, Avx.And(Avx.LoadVector256(grad + i + 56), mask7));
                }
                int simdLength = length & ~31;
                for (; i < simdLength; i += 32)
                {
                    var mask0 = Avx.Compare(Avx.LoadVector256(input + i), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var mask1 = Avx.Compare(Avx.LoadVector256(input + i + 8), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var mask2 = Avx.Compare(Avx.LoadVector256(input + i + 16), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var mask3 = Avx.Compare(Avx.LoadVector256(input + i + 24), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    Avx.Store(output + i, Avx.And(Avx.LoadVector256(grad + i), mask0));
                    Avx.Store(output + i + 8, Avx.And(Avx.LoadVector256(grad + i + 8), mask1));
                    Avx.Store(output + i + 16, Avx.And(Avx.LoadVector256(grad + i + 16), mask2));
                    Avx.Store(output + i + 24, Avx.And(Avx.LoadVector256(grad + i + 24), mask3));
                }
                int simdTail = length & ~7;
                for (; i < simdTail; i += 8)
                {
                    var mask = Avx.Compare(Avx.LoadVector256(input + i), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    Avx.Store(output + i, Avx.And(Avx.LoadVector256(grad + i), mask));
                }
            }
#endif
            for (; i < length; i++)
                output[i] = input[i] > 0 ? grad[i] : 0;
        }

        /// <summary>
        /// In-place ReLU backward: grad[i] = (input[i] > 0) ? grad[i] : 0
        /// Writes directly into the grad buffer, eliminating one memory stream and one allocation.
        /// Only 2 arrays touched (grad read+write, input read) vs 3 for the allocating path.
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void ReluBackwardInPlaceUnsafe(float* grad, float* input, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx512F.IsSupported)
            {
                var vzero = Vector512<float>.Zero;
                int simd64 = length & ~63;
                for (; i < simd64; i += 64)
                {
                    var m0 = Avx512F.CompareGreaterThan(Avx512F.LoadVector512(input + i), vzero).AsInt32();
                    var m1 = Avx512F.CompareGreaterThan(Avx512F.LoadVector512(input + i + 16), vzero).AsInt32();
                    var m2 = Avx512F.CompareGreaterThan(Avx512F.LoadVector512(input + i + 32), vzero).AsInt32();
                    var m3 = Avx512F.CompareGreaterThan(Avx512F.LoadVector512(input + i + 48), vzero).AsInt32();
                    Avx512F.Store(grad + i, Avx512F.And(Avx512F.LoadVector512(grad + i).AsInt32(), m0).AsSingle());
                    Avx512F.Store(grad + i + 16, Avx512F.And(Avx512F.LoadVector512(grad + i + 16).AsInt32(), m1).AsSingle());
                    Avx512F.Store(grad + i + 32, Avx512F.And(Avx512F.LoadVector512(grad + i + 32).AsInt32(), m2).AsSingle());
                    Avx512F.Store(grad + i + 48, Avx512F.And(Avx512F.LoadVector512(grad + i + 48).AsInt32(), m3).AsSingle());
                }
                int simd16 = length & ~15;
                for (; i < simd16; i += 16)
                {
                    var m = Avx512F.CompareGreaterThan(Avx512F.LoadVector512(input + i), vzero).AsInt32();
                    Avx512F.Store(grad + i, Avx512F.And(Avx512F.LoadVector512(grad + i).AsInt32(), m).AsSingle());
                }
            }
            if (Avx.IsSupported && i < length)
            {
                var vzero = Vector256<float>.Zero;
                int simd32 = length & ~31;
                for (; i < simd32; i += 32)
                {
                    var mask0 = Avx.Compare(Avx.LoadVector256(input + i), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var mask1 = Avx.Compare(Avx.LoadVector256(input + i + 8), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var mask2 = Avx.Compare(Avx.LoadVector256(input + i + 16), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var mask3 = Avx.Compare(Avx.LoadVector256(input + i + 24), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    Avx.Store(grad + i, Avx.And(Avx.LoadVector256(grad + i), mask0));
                    Avx.Store(grad + i + 8, Avx.And(Avx.LoadVector256(grad + i + 8), mask1));
                    Avx.Store(grad + i + 16, Avx.And(Avx.LoadVector256(grad + i + 16), mask2));
                    Avx.Store(grad + i + 24, Avx.And(Avx.LoadVector256(grad + i + 24), mask3));
                }
                int simd8 = length & ~7;
                for (; i < simd8; i += 8)
                {
                    var mask = Avx.Compare(Avx.LoadVector256(input + i), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    Avx.Store(grad + i, Avx.And(Avx.LoadVector256(grad + i), mask));
                }
            }
#endif
            for (; i < length; i++)
                grad[i] = input[i] > 0 ? grad[i] : 0;
        }

        /// <summary>
        /// Fused ReLU backward with scalar gradient — eliminates the intermediate fill tensor.
        /// Computes: output[i] = (input[i] > 0) ? scale : 0
        /// This is equivalent to MeanBackward + ReLU backward but reads only 1 array instead of 2,
        /// halving memory bandwidth and eliminating a 4MB allocation for 1M-element tensors.
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void ReluBackwardScalarUnsafe(float scale, float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx512F.IsSupported)
            {
                var vzero = Vector512<float>.Zero;
                var vscale = Vector512.Create(scale);
                var vscaleInts = vscale.AsInt32();
                int simd64 = length & ~63;
                for (; i < simd64; i += 64)
                {
                    var m0 = Avx512F.CompareGreaterThan(Avx512F.LoadVector512(input + i), vzero).AsInt32();
                    var m1 = Avx512F.CompareGreaterThan(Avx512F.LoadVector512(input + i + 16), vzero).AsInt32();
                    var m2 = Avx512F.CompareGreaterThan(Avx512F.LoadVector512(input + i + 32), vzero).AsInt32();
                    var m3 = Avx512F.CompareGreaterThan(Avx512F.LoadVector512(input + i + 48), vzero).AsInt32();
                    Avx512F.Store(output + i, Avx512F.And(vscaleInts, m0).AsSingle());
                    Avx512F.Store(output + i + 16, Avx512F.And(vscaleInts, m1).AsSingle());
                    Avx512F.Store(output + i + 32, Avx512F.And(vscaleInts, m2).AsSingle());
                    Avx512F.Store(output + i + 48, Avx512F.And(vscaleInts, m3).AsSingle());
                }
                int simd16 = length & ~15;
                for (; i < simd16; i += 16)
                {
                    var m = Avx512F.CompareGreaterThan(Avx512F.LoadVector512(input + i), vzero).AsInt32();
                    Avx512F.Store(output + i, Avx512F.And(vscaleInts, m).AsSingle());
                }
            }
            if (Avx.IsSupported && i < length)
            {
                var vzero = Vector256<float>.Zero;
                var vscale = Vector256.Create(scale);
                int simd32 = length & ~31;
                for (; i < simd32; i += 32)
                {
                    var mask0 = Avx.Compare(Avx.LoadVector256(input + i), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var mask1 = Avx.Compare(Avx.LoadVector256(input + i + 8), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var mask2 = Avx.Compare(Avx.LoadVector256(input + i + 16), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var mask3 = Avx.Compare(Avx.LoadVector256(input + i + 24), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    Avx.Store(output + i, Avx.And(vscale, mask0));
                    Avx.Store(output + i + 8, Avx.And(vscale, mask1));
                    Avx.Store(output + i + 16, Avx.And(vscale, mask2));
                    Avx.Store(output + i + 24, Avx.And(vscale, mask3));
                }
                int simd8 = length & ~7;
                for (; i < simd8; i += 8)
                {
                    var mask = Avx.Compare(Avx.LoadVector256(input + i), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    Avx.Store(output + i, Avx.And(vscale, mask));
                }
            }
#endif
            for (; i < length; i++)
                output[i] = input[i] > 0 ? scale : 0;
        }

        /// <summary>
        /// SIMD-accelerated GELU backward using the tanh approximation.
        /// d/dx[GELU(x)] = 0.5*(1 + tanh(k)) + 0.5*x*(1 - tanh(k)^2)*k'
        /// where k = sqrt(2/pi)*(x + 0.044715*x^3)
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void GeluBackwardUnsafe([ReadOnlyOperand] float* grad, [ReadOnlyOperand] float* input, float* output, int length)
        {
            const float sqrtTwoPi = 0.7978845608028654f;
            const float coeff = 0.044715f;
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported)
            {
                var vSqrtTwoPi = Vector256.Create(sqrtTwoPi);
                var vCoeff = Vector256.Create(coeff);
                var vThreeCoeff = Vector256.Create(3f * coeff);
                var vOne = Vector256.Create(1f);
                var vTwo = Vector256.Create(2f);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    var g = Avx.LoadVector256(grad + i);
                    var x2 = Avx.Multiply(x, x);
                    var x3 = Avx.Multiply(x2, x);
                    // k = sqrt(2/pi) * (x + 0.044715 * x^3)
                    var inner = Fma.MultiplyAdd(vCoeff, x3, x);
                    var k = Avx.Multiply(vSqrtTwoPi, inner);
                    // #775: the derivative was evaluated with an APPROXIMATE exp (ExpApprox256) for
                    // tanh(k) = (exp(2k)-1)/(exp(2k)+1), drifting ~0.5% from the accurate GPU builtin
                    // tanh (op-parity scaffold flagged GeluBackward). Rewrite it via the accurate,
                    // cancellation-free Padé sigmoid the FORWARD fix already adopted, using the exact
                    // identities  0.5(1+tanh k) = sigmoid(2k) = σ  and  sech²(k) = 1 − tanh²(k) = 4σ(1−σ):
                    //   dGELU/dx = σ + 0.5·x·(4σ(1−σ))·k' = σ + 2·x·σ(1−σ)·k'.
                    var sigma = PadeSigmoid.Sigmoid8(Avx.Multiply(vTwo, k)); // σ = sigmoid(2k)
                    var sigmaComp = Avx.Subtract(vOne, sigma);              // 1 − σ
                    // k' = sqrt(2/pi) * (1 + 3*0.044715*x^2)
                    var kPrime = Avx.Multiply(vSqrtTwoPi, Fma.MultiplyAdd(vThreeCoeff, x2, vOne));
                    var term2 = Avx.Multiply(vTwo, Avx.Multiply(Avx.Multiply(x, Avx.Multiply(sigma, sigmaComp)), kPrime));
                    var derivative = Avx.Add(sigma, term2);
                    Avx.Store(output + i, Avx.Multiply(g, derivative));
                }
            }
#else
            // net471 §E: BCL Vector<float> GELU' = grad · [0.5(1+tanh k) + 0.5·x·sech²(k)·k'],
            // tanh via the bridge's FastExp-based FastTanh (slice 2 unblocked this).
            {
                int lanes = Vector<float>.Count;
                int simdLen = length - (length % lanes);
                if (simdLen > 0)
                {
                    var vSqrtTwoPi = new Vector<float>(sqrtTwoPi);
                    var vCoeff = new Vector<float>(coeff);
                    var vThreeCoeff = new Vector<float>(3f * coeff);
                    var vHalf = new Vector<float>(0.5f);
                    var vOne = Vector<float>.One;
                    var xVecs = MemoryMarshal.Cast<float, Vector<float>>(new ReadOnlySpan<float>(input, simdLen));
                    var gVecs = MemoryMarshal.Cast<float, Vector<float>>(new ReadOnlySpan<float>(grad, simdLen));
                    var oVecs = MemoryMarshal.Cast<float, Vector<float>>(new Span<float>(output, simdLen));
                    for (int v = 0; v < xVecs.Length; v++)
                    {
                        var x = xVecs[v];
                        var x2 = x * x;
                        var x3 = x2 * x;
                        var inner = vSqrtTwoPi * (x + vCoeff * x3);
                        var tanhK = SystemNumericsVectorBridge.FastTanh(inner);
                        var sech2 = vOne - tanhK * tanhK;
                        var kPrime = vSqrtTwoPi * (vOne + vThreeCoeff * x2);
                        var term1 = vHalf * (vOne + tanhK);
                        var term2 = vHalf * (x * sech2 * kPrime);
                        oVecs[v] = gVecs[v] * (term1 + term2);
                    }
                    i = simdLen;
                }
            }
#endif
            for (; i < length; i++)
            {
                float x = input[i];
                float x2 = x * x;
                float inner = sqrtTwoPi * (x + coeff * x2 * x);
                float tanhK = MathF.Tanh(inner);
                float sech2 = 1f - tanhK * tanhK;
                float kPrime = sqrtTwoPi * (1f + 3f * coeff * x2);
                float derivative = 0.5f * (1f + tanhK) + 0.5f * x * sech2 * kPrime;
                output[i] = grad[i] * derivative;
            }
        }

        /// <summary>
        /// SIMD-accelerated Sigmoid backward: result[i] = grad[i] * sigmoid_out[i] * (1 - sigmoid_out[i])
        /// Uses the output of sigmoid forward (savedState), NOT the input, avoiding recomputation.
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void SigmoidBackwardUnsafe(float* grad, float* sigmoidOutput, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported)
            {
                var vOne = Vector256.Create(1f);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var s = Avx.LoadVector256(sigmoidOutput + i);
                    var g = Avx.LoadVector256(grad + i);
                    // grad * s * (1 - s)
                    var oneMinusS = Avx.Subtract(vOne, s);
                    Avx.Store(output + i, Avx.Multiply(g, Avx.Multiply(s, oneMinusS)));
                }
            }
#endif
            for (; i < length; i++)
            {
                float s = sigmoidOutput[i];
                output[i] = grad[i] * s * (1f - s);
            }
        }

        /// <summary>
        /// SIMD-accelerated Tanh backward: result[i] = grad[i] * (1 - tanh_out[i]^2)
        /// Uses the output of tanh forward.
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void TanhBackwardUnsafe(float* grad, float* tanhOutput, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported)
            {
                var vOne = Vector256.Create(1f);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var t = Avx.LoadVector256(tanhOutput + i);
                    var g = Avx.LoadVector256(grad + i);
                    // grad * (1 - t^2)
                    var t2 = Avx.Multiply(t, t);
                    Avx.Store(output + i, Avx.Multiply(g, Avx.Subtract(vOne, t2)));
                }
            }
#endif
            for (; i < length; i++)
            {
                float t = tanhOutput[i];
                output[i] = grad[i] * (1f - t * t);
            }
        }

        /// <summary>
        /// SIMD-accelerated Swish/SiLU backward: result[i] = grad[i] * (s + x * s * (1 - s))
        /// where s = sigmoid(x). Uses input x to compute sigmoid.
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void SwishBackwardUnsafe(float* grad, float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported)
            {
                var vOne = Vector256.Create(1f);
                var vNegOne = Vector256.Create(-1f);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    var g = Avx.LoadVector256(grad + i);
                    // sigmoid(x) = 1 / (1 + exp(-x))
                    var negX = Avx.Multiply(x, vNegOne);
                    var expNegX = ExpApprox256(negX);
                    var s = Avx.Divide(vOne, Avx.Add(vOne, expNegX));
                    // derivative = s * (1 + x * (1 - s))
                    var oneMinusS = Avx.Subtract(vOne, s);
                    var xOneMinusS = Avx.Multiply(x, oneMinusS);
                    var deriv = Avx.Multiply(s, Avx.Add(vOne, xOneMinusS));
                    Avx.Store(output + i, Avx.Multiply(g, deriv));
                }
            }
#endif
            for (; i < length; i++)
            {
                float x = input[i];
                float s = 1f / (1f + MathF.Exp(-x));
                float deriv = s * (1f + x * (1f - s));
                output[i] = grad[i] * deriv;
            }
        }

        /// <summary>
        /// SIMD-accelerated LeakyReLU backward: result[i] = input[i] >= 0 ? grad[i] : alpha * grad[i]
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void LeakyReluBackwardUnsafe(float* grad, float* input, float* output, int length, float alpha)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported)
            {
                var vzero = Vector256<float>.Zero;
                var vAlpha = Vector256.Create(alpha);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    var g = Avx.LoadVector256(grad + i);
                    var mask = Avx.Compare(x, vzero, FloatComparisonMode.OrderedGreaterThanOrEqualSignaling);
                    // result = mask ? grad : alpha * grad
                    var alphaGrad = Avx.Multiply(g, vAlpha);
                    Avx.Store(output + i, Avx.BlendVariable(alphaGrad, g, mask));
                }
            }
#endif
            for (; i < length; i++)
                output[i] = input[i] >= 0 ? grad[i] : alpha * grad[i];
        }

        /// <summary>
        /// SIMD-accelerated ELU backward: result[i] = input[i] >= 0 ? grad[i] : grad[i] * (output[i] + alpha)
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void EluBackwardUnsafe(float* grad, float* input, float* eluOutput, float* output, int length, float alpha)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported)
            {
                var vzero = Vector256<float>.Zero;
                var vAlpha = Vector256.Create(alpha);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    var g = Avx.LoadVector256(grad + i);
                    var e = Avx.LoadVector256(eluOutput + i);
                    var mask = Avx.Compare(x, vzero, FloatComparisonMode.OrderedGreaterThanOrEqualSignaling);
                    // negative branch: grad * (elu_output + alpha)
                    var negDeriv = Avx.Multiply(g, Avx.Add(e, vAlpha));
                    Avx.Store(output + i, Avx.BlendVariable(negDeriv, g, mask));
                }
            }
#endif
            for (; i < length; i++)
                output[i] = input[i] >= 0 ? grad[i] : grad[i] * (eluOutput[i] + alpha);
        }

        /// <summary>
        /// Fast 8-wide exp approximation for AVX2: ~1e-4 relative error.
        /// Uses polynomial approximation with 2^n scaling via integer bit manipulation.
        /// </summary>
#if NET5_0_OR_GREATER
        private static Vector256<float> ExpApprox256(Vector256<float> x)
        {
            if (!Avx2.IsSupported) return Vector256<float>.Zero;
            var log2e = Vector256.Create(1.4426950408889634f);
            var ln2 = Vector256.Create(0.6931471805599453f);
            var c1 = Vector256.Create(0.5f);
            var c2 = Vector256.Create(1f);
            var c3 = Vector256.Create(0.16666666666666666f);
            var shift = Vector256.Create(127);
            var maxClamp = Vector256.Create(88f);
            var minClamp = Vector256.Create(-88f);
            x = Avx.Max(minClamp, Avx.Min(maxClamp, x)); // x second: MINPS/MAXPS keep a NaN second operand
            var fx = Avx.Multiply(x, log2e);
            var floorFx = Avx.Floor(fx);
            var r = Avx.Subtract(x, Avx.Multiply(floorFx, ln2));
            // Polynomial: 1 + r + r^2/2 + r^3/6
            var r2 = Avx.Multiply(r, r);
            var poly = Avx.Add(c2, Avx.Add(r, Avx.Add(Avx.Multiply(c1, r2), Avx.Multiply(c3, Avx.Multiply(r2, r)))));
            // 2^n via integer exponent shift: reinterpret (n + 127) << 23 as float
            var ni = Avx2.ConvertToVector256Int32(floorFx);
            var pow2n = Avx2.ShiftLeftLogical(Avx2.Add(ni, shift), 23).AsSingle();
            return Avx.Multiply(poly, pow2n);
        }
#endif

        /// <summary>
        /// SIMD-accelerated Mish backward: d/dx[x*tanh(softplus(x))]
        /// derivative = tanh(sp) + x * sech^2(sp) * sigmoid(x)
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void MishBackwardUnsafe(float* grad, float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported)
            {
                var vOne = Vector256.Create(1f);
                var vNegOne = Vector256.Create(-1f);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    var g = Avx.LoadVector256(grad + i);
                    // softplus(x) = log(1 + exp(x))
                    var expX = ExpApprox256(x);
                    var sp = SimdLog256(Avx.Add(vOne, expX));
                    // tanh(sp) via exp: (exp(2sp)-1)/(exp(2sp)+1)
                    var exp2sp = ExpApprox256(Avx.Multiply(Vector256.Create(2f), sp));
                    var tanhSp = Avx.Divide(Avx.Subtract(exp2sp, vOne), Avx.Add(exp2sp, vOne));
                    // sech^2(sp) = 1 - tanh^2(sp)
                    var sech2 = Avx.Subtract(vOne, Avx.Multiply(tanhSp, tanhSp));
                    // sigmoid(x) = 1 / (1 + exp(-x))
                    var negX = Avx.Multiply(x, vNegOne);
                    var sig = Avx.Divide(vOne, Avx.Add(vOne, ExpApprox256(negX)));
                    // deriv = tanh(sp) + x * sech^2(sp) * sigmoid(x)
                    var deriv = Avx.Add(tanhSp, Avx.Multiply(Avx.Multiply(x, sech2), sig));
                    Avx.Store(output + i, Avx.Multiply(g, deriv));
                }
            }
#endif
            for (; i < length; i++)
            {
                float x = input[i];
                float sp = MathF.Log(1f + MathF.Exp(x));
                float tanhSp = MathF.Tanh(sp);
                float sech2 = 1f - tanhSp * tanhSp;
                float sig = 1f / (1f + MathF.Exp(-x));
                output[i] = grad[i] * (tanhSp + x * sech2 * sig);
            }
        }

        /// <summary>
        /// SIMD-accelerated Softplus backward: result[i] = grad[i] * sigmoid(beta * input[i])
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void SoftplusBackwardUnsafe(float* grad, float* input, float* output, int length, float beta)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported)
            {
                var vBeta = Vector256.Create(beta);
                var vOne = Vector256.Create(1f);
                var vNegOne = Vector256.Create(-1f);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    var g = Avx.LoadVector256(grad + i);
                    var bx = Avx.Multiply(x, vBeta);
                    var negBx = Avx.Multiply(bx, vNegOne);
                    var sig = Avx.Divide(vOne, Avx.Add(vOne, ExpApprox256(negBx)));
                    Avx.Store(output + i, Avx.Multiply(g, sig));
                }
            }
#endif
            for (; i < length; i++)
            {
                float bx = input[i] * beta;
                float sig = bx > 20f ? 1f : 1f / (1f + MathF.Exp(-bx));
                output[i] = grad[i] * sig;
            }
        }

        /// <summary>
        /// SIMD-accelerated SELU backward.
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void SeluBackwardUnsafe(float* grad, float* input, float* output, int length)
        {
            const float lambda = 1.0507009873554805f;
            const float alpha = 1.6732632423543773f;
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported)
            {
                var vzero = Vector256<float>.Zero;
                var vLambda = Vector256.Create(lambda);
                var vLambdaAlpha = Vector256.Create(lambda * alpha);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    var g = Avx.LoadVector256(grad + i);
                    var mask = Avx.Compare(x, vzero, FloatComparisonMode.OrderedGreaterThanOrEqualSignaling);
                    // positive: lambda, negative: lambda * alpha * exp(x)
                    var expX = ExpApprox256(x);
                    var negDeriv = Avx.Multiply(vLambdaAlpha, expX);
                    var deriv = Avx.BlendVariable(negDeriv, vLambda, mask);
                    Avx.Store(output + i, Avx.Multiply(g, deriv));
                }
            }
#endif
            for (; i < length; i++)
            {
                float x = input[i];
                float deriv = x >= 0 ? lambda : lambda * alpha * MathF.Exp(x);
                output[i] = grad[i] * deriv;
            }
        }

#if NET5_0_OR_GREATER
        /// <summary>
        /// Fast 8-wide log approximation for AVX2.
        /// Uses polynomial approximation via integer bit manipulation.
        /// </summary>
        /// <summary>
        /// High-accuracy 8-wide natural log for AVX2 using Cody-Waite range reduction
        /// with degree-7 minimax polynomial. Sub-ULP accuracy matching libm.
        /// </summary>
        private static Vector256<float> SimdLog256(Vector256<float> x)
        {
            if (!Avx2.IsSupported) return Vector256<float>.Zero;

            // Cody-Waite range reduction: x = 2^e * m, where m in [sqrt(2)/2, sqrt(2))
            var bits = x.AsInt32();
            var exponent = Avx2.Subtract(Avx2.ShiftRightLogical(bits, 23), Vector256.Create(127));

            // Extract mantissa and normalize to [1, 2)
            var mantissaBits = Avx2.Or(Avx2.And(bits, Vector256.Create(0x007FFFFF)), Vector256.Create(0x3F800000));
            var m = mantissaBits.AsSingle();

            // Reduce to [sqrt(2)/2, sqrt(2)) by adjusting large mantissas
            var sqrtHalf = Vector256.Create(0.70710678118654752f);
            var adjustMask = Avx.Compare(m, Vector256.Create(1.41421356f), FloatComparisonMode.OrderedGreaterThanSignaling);
            var eAdjust = Avx.And(adjustMask, Vector256.Create(1f));
            m = Avx.BlendVariable(m, Avx.Multiply(m, Vector256.Create(0.5f)), adjustMask);
            var exponentF = Avx.Add(Avx.ConvertToVector256Single(exponent), eAdjust);

            // f = m - 1, compute log(1+f) via minimax polynomial on [-0.2929, 0.4142]
            var f = Avx.Subtract(m, Vector256.Create(1.0f));
            var f2 = Avx.Multiply(f, f);

            // Degree-7 minimax polynomial for log(1+f)/f - 1 on the reduced range
            // Coefficients from Sollya minimax approximation
            var p = Vector256.Create(-0.0258411228f);       // c7
            p = Avx.Add(Avx.Multiply(p, f), Vector256.Create(0.0360884966f));  // c6
            p = Avx.Add(Avx.Multiply(p, f), Vector256.Create(-0.0455004766f)); // c5
            p = Avx.Add(Avx.Multiply(p, f), Vector256.Create(0.0587909147f));  // c4
            p = Avx.Add(Avx.Multiply(p, f), Vector256.Create(-0.0833265781f)); // c3
            p = Avx.Add(Avx.Multiply(p, f), Vector256.Create(0.1249999925f));  // c2
            p = Avx.Add(Avx.Multiply(p, f), Vector256.Create(-0.2499999944f)); // c1
            p = Avx.Add(Avx.Multiply(p, f), Vector256.Create(0.4999999995f));  // c0

            // log(x) = e*ln2 + f + f^2 * p
            // Use Cody-Waite split of ln2 for precision: ln2_hi + ln2_lo
            var ln2_hi = Vector256.Create(0.693145751953125f);
            var ln2_lo = Vector256.Create(1.428606765330187e-06f);
            var result = Avx.Add(
                Avx.Add(Avx.Multiply(exponentF, ln2_hi), f),
                Avx.Add(Avx.Multiply(f2, p), Avx.Multiply(exponentF, ln2_lo)));

            return result;
        }
#endif

        // ──────────────────────────────────────────────────────────
        // Double precision backward kernels (AVX2: 4 doubles at a time)
        // ──────────────────────────────────────────────────────────

        /// <summary>
        /// SIMD-accelerated ReLU backward for double: result[i] = input[i] > 0 ? grad[i] : 0
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void ReluBackwardDouble([ReadOnlyOperand] double* grad, [ReadOnlyOperand] double* input, double* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported)
            {
                var vzero = Vector256<double>.Zero;
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var mask = Avx.Compare(Avx.LoadVector256(input + i), vzero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    Avx.Store(output + i, Avx.And(Avx.LoadVector256(grad + i), mask));
                }
            }
#endif
            for (; i < length; i++)
                output[i] = input[i] > 0 ? grad[i] : 0;
        }

        /// <summary>
        /// SIMD-accelerated Sigmoid backward for double: result[i] = grad[i] * s[i] * (1 - s[i])
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void SigmoidBackwardDouble([ReadOnlyOperand] double* grad, [ReadOnlyOperand] double* sigmoidOutput, double* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported)
            {
                var vOne = Vector256.Create(1.0);
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var s = Avx.LoadVector256(sigmoidOutput + i);
                    var g = Avx.LoadVector256(grad + i);
                    var oneMinusS = Avx.Subtract(vOne, s);
                    Avx.Store(output + i, Avx.Multiply(g, Avx.Multiply(s, oneMinusS)));
                }
            }
#endif
            for (; i < length; i++)
            {
                double s = sigmoidOutput[i];
                output[i] = grad[i] * s * (1.0 - s);
            }
        }

        /// <summary>
        /// SIMD-accelerated Tanh backward for double: result[i] = grad[i] * (1 - t[i]^2)
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void TanhBackwardDouble([ReadOnlyOperand] double* grad, [ReadOnlyOperand] double* tanhOutput, double* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported)
            {
                var vOne = Vector256.Create(1.0);
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var t = Avx.LoadVector256(tanhOutput + i);
                    var g = Avx.LoadVector256(grad + i);
                    var t2 = Avx.Multiply(t, t);
                    Avx.Store(output + i, Avx.Multiply(g, Avx.Subtract(vOne, t2)));
                }
            }
#endif
            for (; i < length; i++)
            {
                double t = tanhOutput[i];
                output[i] = grad[i] * (1.0 - t * t);
            }
        }

        /// <summary>
        /// SIMD-accelerated LeakyReLU backward for double.
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void LeakyReluBackwardDouble(double* grad, double* input, double* output, int length, double alpha)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported)
            {
                var vzero = Vector256<double>.Zero;
                var vAlpha = Vector256.Create(alpha);
                int simdLength = length & ~3;
                for (; i < simdLength; i += 4)
                {
                    var x = Avx.LoadVector256(input + i);
                    var g = Avx.LoadVector256(grad + i);
                    var mask = Avx.Compare(x, vzero, FloatComparisonMode.OrderedGreaterThanOrEqualSignaling);
                    var alphaGrad = Avx.Multiply(g, vAlpha);
                    Avx.Store(output + i, Avx.BlendVariable(alphaGrad, g, mask));
                }
            }
#endif
            for (; i < length; i++)
                output[i] = input[i] >= 0 ? grad[i] : alpha * grad[i];
        }

        /// <summary>
        /// SIMD-accelerated HardSwish backward for float.
        /// d/dx[x*(x+3)/6] = (2x+3)/6 for -3 &lt;= x &lt;= 3 (torch's hardswish_backward), 0 for x &lt; -3, 1 for x > 3
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void HardSwishBackwardUnsafe(float* grad, float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported)
            {
                var vNeg3 = Vector256.Create(-3.0f);
                var vPos3 = Vector256.Create(3.0f);
                var vTwo = Vector256.Create(2.0f);
                var vThree = Vector256.Create(3.0f);
                var vSix = Vector256.Create(6.0f);
                var vZero = Vector256<float>.Zero;
                var vOne = Vector256.Create(1.0f);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    var g = Avx.LoadVector256(grad + i);
                    // linear region: (2x+3)/6
                    var linear = Avx.Divide(Avx.Add(Avx.Multiply(vTwo, x), vThree), vSix);
                    // mask: x > 3 => 1, x < -3 => 0, else linear (the endpoints stay on the ramp)
                    var maskHigh = Avx.Compare(x, vPos3, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var maskLow = Avx.Compare(x, vNeg3, FloatComparisonMode.OrderedLessThanSignaling);
                    var deriv = Avx.BlendVariable(linear, vOne, maskHigh);
                    deriv = Avx.BlendVariable(deriv, vZero, maskLow);
                    Avx.Store(output + i, Avx.Multiply(g, deriv));
                }
            }
#endif
            for (; i < length; i++)
            {
                float x = input[i];
                float deriv = x < -3f ? 0f : x > 3f ? 1f : (2f * x + 3f) / 6f;
                output[i] = grad[i] * deriv;
            }
        }

        /// <summary>
        /// SIMD-accelerated HardSigmoid backward for float.
        /// d/dx[clip((x+3)/6, 0, 1)] = 1/6 for -3 &lt; x &lt; 3, else 0
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void HardSigmoidBackwardUnsafe(float* grad, float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported)
            {
                var vNeg3 = Vector256.Create(-3.0f);
                var vPos3 = Vector256.Create(3.0f);
                var vSixth = Vector256.Create(1.0f / 6.0f);
                var vZero = Vector256<float>.Zero;
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    var g = Avx.LoadVector256(grad + i);
                    var inRange = Avx.And(
                        Avx.Compare(x, vNeg3, FloatComparisonMode.OrderedGreaterThanSignaling),
                        Avx.Compare(x, vPos3, FloatComparisonMode.OrderedLessThanSignaling));
                    var deriv = Avx.And(vSixth, inRange);
                    Avx.Store(output + i, Avx.Multiply(g, deriv));
                }
            }
#endif
            for (; i < length; i++)
            {
                float x = input[i];
                output[i] = (x > -3f && x < 3f) ? grad[i] / 6f : 0f;
            }
        }

        /// <summary>
        /// SIMD-accelerated ReLU6 backward for float.
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void Relu6BackwardUnsafe(float* grad, float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported)
            {
                var vZero = Vector256<float>.Zero;
                var vSix = Vector256.Create(6.0f);
                int simdLength = length & ~7;
                for (; i < simdLength; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    var g = Avx.LoadVector256(grad + i);
                    var inRange = Avx.And(
                        Avx.Compare(x, vZero, FloatComparisonMode.OrderedGreaterThanSignaling),
                        Avx.Compare(x, vSix, FloatComparisonMode.OrderedLessThanSignaling));
                    Avx.Store(output + i, Avx.And(g, inRange));
                }
            }
#endif
            for (; i < length; i++)
            {
                float x = input[i];
                output[i] = (x > 0f && x < 6f) ? grad[i] : 0f;
            }
        }

        // ──────────────────────────────────────────────────────────────
        // Additional double backward kernels
        // ──────────────────────────────────────────────────────────────

        /// <summary>
        /// SIMD-accelerated GELU backward for double.
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void GeluBackwardDouble(double* grad, double* input, double* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            // Stage 4 (#415): Vector256<double> path mirroring the forward
            // GELUUnsafe(double*) kernel — tanh via (e^{2z}−1)/(e^{2z}+1)
            // using the existing FastExpDouble256. ulp ≤ a few hundred vs
            // Math.Tanh (same accuracy envelope as the forward path).
            if (Avx2.IsSupported && Fma.IsSupported && length >= 4)
            {
                var vSqrt2OverPi = Vector256.Create(0.7978845608028654);
                var vCoeff = Vector256.Create(0.044715);
                var vHalf = Vector256.Create(0.5);
                var vOne = Vector256.Create(1.0);
                var vTwo = Vector256.Create(2.0);
                var vThreeCoeff = Vector256.Create(3.0 * 0.044715);
                // Clamp the tanh argument to ±20 (tanh(±20) == ±1.0 exactly in
                // double, sech² == 0) so e^{2z} can't overflow to Inf and yield
                // Inf/Inf = NaN gradients — see GELUUnsafe(double*).
                var vTanhClampHi = Vector256.Create(20.0);
                var vTanhClampLo = Vector256.Create(-20.0);

                int simdLen = length & ~3;
                for (; i < simdLen; i += 4)
                {
                    var x = Avx.LoadVector256(input + i);
                    var g = Avx.LoadVector256(grad + i);
                    var x2 = Avx.Multiply(x, x);
                    var x3 = Avx.Multiply(x2, x);
                    var inner = Fma.MultiplyAdd(vCoeff, x3, x);     // x + 0.044715·x³
                    var tanhArg = Avx.Min(vTanhClampHi, Avx.Max(vTanhClampLo, Avx.Multiply(vSqrt2OverPi, inner)));
                    var e2z = FastExpDouble256(Avx.Multiply(vTwo, tanhArg));
                    var tanhVal = Avx.Divide(Avx.Subtract(e2z, vOne), Avx.Add(e2z, vOne));
                    var sechSq = Fma.MultiplyAddNegated(tanhVal, tanhVal, vOne);   // 1 − t²
                    // dArgDx = √(2/π) · (1 + 3·0.044715·x²)
                    var dArgDx = Avx.Multiply(vSqrt2OverPi, Fma.MultiplyAdd(vThreeCoeff, x2, vOne));
                    // derivative = 0.5·(1+t) + 0.5·x·sechSq·dArgDx
                    var part1 = Avx.Multiply(vHalf, Avx.Add(vOne, tanhVal));
                    var part2 = Avx.Multiply(vHalf, Avx.Multiply(x, Avx.Multiply(sechSq, dArgDx)));
                    var derivative = Avx.Add(part1, part2);
                    Avx.Store(output + i, Avx.Multiply(g, derivative));
                }
            }
#else
            // net471 §E: BCL Vector<double> GELU', tanh via FastTanhDouble.
            {
                int lanes = Vector<double>.Count;
                int simdLen = length - (length % lanes);
                if (simdLen > 0)
                {
                    var vSqrt2OverPi = new Vector<double>(0.7978845608028654);
                    var vCoeff = new Vector<double>(0.044715);
                    var vThreeCoeff = new Vector<double>(3.0 * 0.044715);
                    var vHalf = new Vector<double>(0.5);
                    var vOne = Vector<double>.One;
                    var xVecs = MemoryMarshal.Cast<double, Vector<double>>(new ReadOnlySpan<double>(input, simdLen));
                    var gVecs = MemoryMarshal.Cast<double, Vector<double>>(new ReadOnlySpan<double>(grad, simdLen));
                    var oVecs = MemoryMarshal.Cast<double, Vector<double>>(new Span<double>(output, simdLen));
                    for (int v = 0; v < xVecs.Length; v++)
                    {
                        var x = xVecs[v];
                        var x2 = x * x;
                        var inner = x + vCoeff * x2 * x;
                        var t = SystemNumericsVectorBridge.FastTanhDouble(vSqrt2OverPi * inner);
                        var sechSq = vOne - t * t;
                        var dArgDx = vSqrt2OverPi * (vOne + vThreeCoeff * x2);
                        var derivative = vHalf * (vOne + t) + vHalf * (x * sechSq * dArgDx);
                        oVecs[v] = gVecs[v] * derivative;
                    }
                    i = simdLen;
                }
            }
#endif
            for (; i < length; i++)
            {
                double x = input[i];
                double t = Math.Tanh(0.7978845608028654 * (x + 0.044715 * x * x * x));
                double sechSq = 1.0 - t * t;
                double dArgDx = 0.7978845608028654 * (1.0 + 3.0 * 0.044715 * x * x);
                double derivative = 0.5 * (1.0 + t) + 0.5 * x * sechSq * dArgDx;
                output[i] = grad[i] * derivative;
            }
        }

        /// <summary>
        /// SIMD-accelerated Swish backward for double.
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void SwishBackwardDouble(double* grad, double* input, double* output, int length)
        {
            for (int i = 0; i < length; i++)
            {
                double x = input[i];
                double sig = 1.0 / (1.0 + Math.Exp(-x));
                output[i] = grad[i] * (sig + x * sig * (1.0 - sig));
            }
        }

        /// <summary>
        /// SIMD-accelerated ELU backward for double.
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void EluBackwardDouble(double* grad, double* input, double* eluOutput, double* output, int length, double alpha)
        {
            for (int i = 0; i < length; i++)
                output[i] = input[i] >= 0 ? grad[i] : grad[i] * (eluOutput[i] + alpha);
        }

        /// <summary>
        /// SIMD-accelerated Mish backward for double.
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void MishBackwardDouble(double* grad, double* input, double* output, int length)
        {
            for (int i = 0; i < length; i++)
            {
                double x = input[i];
                double sp = Math.Log(1.0 + Math.Exp(x));
                double tanhSp = Math.Tanh(sp);
                double sig = 1.0 / (1.0 + Math.Exp(-x));
                output[i] = grad[i] * (tanhSp + x * (1.0 - tanhSp * tanhSp) * sig);
            }
        }

        /// <summary>
        /// SIMD-accelerated Softplus backward for double.
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void SoftplusBackwardDouble(double* grad, double* input, double* output, int length, double beta)
        {
            for (int i = 0; i < length; i++)
                output[i] = grad[i] / (1.0 + Math.Exp(-input[i] * beta));
        }

        /// <summary>
        /// SIMD-accelerated SELU backward for double.
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void SeluBackwardDouble(double* grad, double* input, double* output, int length)
        {
            const double lambda = 1.0507009873554805;
            const double alpha = 1.6732632423543773;
            for (int i = 0; i < length; i++)
                output[i] = grad[i] * (input[i] >= 0 ? lambda : lambda * alpha * Math.Exp(input[i]));
        }

        /// <summary>
        /// SIMD-accelerated HardSwish backward for double.
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void HardSwishBackwardDouble(double* grad, double* input, double* output, int length)
        {
            for (int i = 0; i < length; i++)
            {
                double x = input[i];
                double deriv = x < -3.0 ? 0.0 : x > 3.0 ? 1.0 : (2.0 * x + 3.0) / 6.0;
                output[i] = grad[i] * deriv;
            }
        }

        // Missing double backward kernels
        [MethodImpl(Hot)]
        public static unsafe void HardSigmoidBackwardDouble(double* grad, double* input, double* output, int length)
        {
            for (int i = 0; i < length; i++)
            {
                double x = input[i];
                output[i] = (x > -3.0 && x < 3.0) ? grad[i] / 6.0 : 0.0;
            }
        }

        [MethodImpl(Hot)]
        public static unsafe void Relu6BackwardDouble(double* grad, double* input, double* output, int length)
        {
            for (int i = 0; i < length; i++)
            {
                double x = input[i];
                output[i] = (x > 0.0 && x < 6.0) ? grad[i] : 0.0;
            }
        }

        // Missing Half backward kernels
        public static void EluBackwardHalf(ReadOnlySpan<Half> grad, ReadOnlySpan<Half> input, ReadOnlySpan<Half> eluOutput, Span<Half> output, float alpha)
        {
            if (grad.Length != input.Length || grad.Length != eluOutput.Length || grad.Length != output.Length)
                throw new ArgumentException($"ELU Half backward span length mismatch: grad={grad.Length}, input={input.Length}, eluOutput={eluOutput.Length}, output={output.Length}");
            int len = grad.Length;
            var gf = new float[len]; var inf = new float[len]; var ef = new float[len]; var outf = new float[len];
            ConvertToSingle(grad, gf); ConvertToSingle(input, inf); ConvertToSingle(eluOutput, ef);
            unsafe { fixed (float* gp = gf, ip = inf, ep = ef, op = outf) EluBackwardUnsafe(gp, ip, ep, op, len, alpha); }
            ConvertToHalf(outf, output);
        }

        public static void HardSigmoidBackwardHalf(ReadOnlySpan<Half> grad, ReadOnlySpan<Half> input, Span<Half> output)
        { ValidateHalfSpanLengths(grad, input, output);
            int len = grad.Length;
            var gf = new float[len]; var inf = new float[len]; var outf = new float[len];
            ConvertToSingle(grad, gf); ConvertToSingle(input, inf);
            unsafe { fixed (float* gp = gf, ip = inf, op = outf) HardSigmoidBackwardUnsafe(gp, ip, op, len); }
            ConvertToHalf(outf, output);
        }

        public static void Relu6BackwardHalf(ReadOnlySpan<Half> grad, ReadOnlySpan<Half> input, Span<Half> output)
        { ValidateHalfSpanLengths(grad, input, output);
            int len = grad.Length;
            var gf = new float[len]; var inf = new float[len]; var outf = new float[len];
            ConvertToSingle(grad, gf); ConvertToSingle(input, inf);
            unsafe { fixed (float* gp = gf, ip = inf, op = outf) Relu6BackwardUnsafe(gp, ip, op, len); }
            ConvertToHalf(outf, output);
        }

        // ──────────────────────────────────────────────────────────────
        // Complex SIMD backward kernels (reduction-based)
        // ──────────────────────────────────────────────────────────────

        /// <summary>
        /// Softmax backward for float: grad_input[i] = softmax[i] * (grad[i] - dot(grad, softmax))
        /// Per-row operation where each row is processed independently.
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void SoftmaxBackwardUnsafe(float* grad, float* softmaxOutput, float* output, int batchSize, int features)
        {
            for (int b = 0; b < batchSize; b++)
            {
                int offset = b * features;
                // Compute dot(grad, softmax) for this row
                float dot = 0;
                int j = 0;
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vDot = Vector256<float>.Zero;
                    int simdLen = features & ~7;
                    for (; j < simdLen; j += 8)
                    {
                        var g = Avx.LoadVector256(grad + offset + j);
                        var s = Avx.LoadVector256(softmaxOutput + offset + j);
                        vDot = Avx.Add(vDot, Avx.Multiply(g, s));
                    }
                    // Horizontal sum of vDot
                    var hi = Avx.ExtractVector128(vDot, 1);
                    var lo = vDot.GetLower();
                    var sum4 = Sse.Add(lo, hi);
                    sum4 = Sse.Add(sum4, Sse.MoveHighToLow(sum4, sum4));
                    sum4 = Sse.AddScalar(sum4, Sse.Shuffle(sum4, sum4, 0x01));
                    dot = sum4.ToScalar();
                }
#else
                // net471 §E: BCL Vector<float> reduction for dot(grad, softmax).
                {
                    int lanes = Vector<float>.Count;
                    int simdLen = features - (features % lanes);
                    if (simdLen > 0)
                    {
                        var gVecs = MemoryMarshal.Cast<float, Vector<float>>(new ReadOnlySpan<float>(grad + offset, simdLen));
                        var sVecs = MemoryMarshal.Cast<float, Vector<float>>(new ReadOnlySpan<float>(softmaxOutput + offset, simdLen));
                        var acc = Vector<float>.Zero;
                        for (int v = 0; v < gVecs.Length; v++)
                            acc += gVecs[v] * sVecs[v];
                        dot = Vector.Dot(acc, Vector<float>.One);
                        j = simdLen;
                    }
                }
#endif
                for (; j < features; j++)
                    dot += grad[offset + j] * softmaxOutput[offset + j];

                // grad_input[i] = softmax[i] * (grad[i] - dot)
                j = 0;
#if NET5_0_OR_GREATER
                if (Avx.IsSupported)
                {
                    var vDotBroadcast = Vector256.Create(dot);
                    int simdLen = features & ~7;
                    for (; j < simdLen; j += 8)
                    {
                        var s = Avx.LoadVector256(softmaxOutput + offset + j);
                        var g = Avx.LoadVector256(grad + offset + j);
                        var diff = Avx.Subtract(g, vDotBroadcast);
                        Avx.Store(output + offset + j, Avx.Multiply(s, diff));
                    }
                }
#else
                // net471 §E: BCL Vector<float> elementwise softmax[i]*(grad[i]-dot).
                {
                    int lanes = Vector<float>.Count;
                    int simdLen = features - (features % lanes);
                    if (simdLen > 0)
                    {
                        var sVecs = MemoryMarshal.Cast<float, Vector<float>>(new ReadOnlySpan<float>(softmaxOutput + offset, simdLen));
                        var gVecs = MemoryMarshal.Cast<float, Vector<float>>(new ReadOnlySpan<float>(grad + offset, simdLen));
                        var oVecs = MemoryMarshal.Cast<float, Vector<float>>(new Span<float>(output + offset, simdLen));
                        var vDot = new Vector<float>(dot);
                        for (int v = 0; v < sVecs.Length; v++)
                            oVecs[v] = sVecs[v] * (gVecs[v] - vDot);
                        j = simdLen;
                    }
                }
#endif
                for (; j < features; j++)
                    output[offset + j] = softmaxOutput[offset + j] * (grad[offset + j] - dot);
            }
        }

        /// <summary>
        /// BatchNorm backward for float.
        /// Computes gradients for input, gamma (scale), and beta (shift).
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void BatchNormBackwardUnsafe(
            float* gradOutput, float* input, float* gamma,
            float* mean, float* variance, float epsilon,
            float* gradInput, float* gradGamma, float* gradBeta,
            int batchSize, int channels, int spatialSize)
        {
            int totalPerChannel = batchSize * spatialSize;
            float invN = 1.0f / totalPerChannel;

            for (int c = 0; c < channels; c++)
            {
                float m = mean[c];
                float invStd = 1.0f / MathF.Sqrt(variance[c] + epsilon);
                float sumGradXhat = 0, sumGrad = 0;

                // Pass 1: reductions over (b, s). The inner spatial loop is
                // contiguous (idx = base + s), so net471 vectorizes it.
                for (int b = 0; b < batchSize; b++)
                {
                    int baseIdx = (b * channels + c) * spatialSize;
                    int s = 0;
#if !NET5_0_OR_GREATER
                    // net471 §E: BCL Vector<float> reduction over the spatial run.
                    {
                        int lanes = Vector<float>.Count;
                        int simdLen = spatialSize - (spatialSize % lanes);
                        if (simdLen > 0)
                        {
                            var vm = new Vector<float>(m);
                            var vinv = new Vector<float>(invStd);
                            var goV = MemoryMarshal.Cast<float, Vector<float>>(new ReadOnlySpan<float>(gradOutput + baseIdx, simdLen));
                            var inV = MemoryMarshal.Cast<float, Vector<float>>(new ReadOnlySpan<float>(input + baseIdx, simdLen));
                            var accXhat = Vector<float>.Zero;
                            var accGo = Vector<float>.Zero;
                            for (int v = 0; v < goV.Length; v++)
                            {
                                var xhat = (inV[v] - vm) * vinv;
                                accXhat += goV[v] * xhat;
                                accGo += goV[v];
                            }
                            sumGradXhat += Vector.Dot(accXhat, Vector<float>.One);
                            sumGrad += Vector.Dot(accGo, Vector<float>.One);
                            s = simdLen;
                        }
                    }
#endif
                    for (; s < spatialSize; s++)
                    {
                        float go = gradOutput[baseIdx + s];
                        float xhat = (input[baseIdx + s] - m) * invStd;
                        sumGradXhat += go * xhat;
                        sumGrad += go;
                    }
                }
                gradGamma[c] = sumGradXhat;
                gradBeta[c] = sumGrad;

                // Pass 2: compute gradInput
                float g = gamma[c];
                for (int b = 0; b < batchSize; b++)
                {
                    int baseIdx = (b * channels + c) * spatialSize;
                    int s = 0;
#if !NET5_0_OR_GREATER
                    // net471 §E: BCL Vector<float> elementwise gradInput.
                    {
                        int lanes = Vector<float>.Count;
                        int simdLen = spatialSize - (spatialSize % lanes);
                        if (simdLen > 0)
                        {
                            var vm = new Vector<float>(m);
                            var vinv = new Vector<float>(invStd);
                            var vg = new Vector<float>(g);
                            var vinvN = new Vector<float>(invN);
                            var vSumGrad = new Vector<float>(sumGrad);
                            var vSumXhat = new Vector<float>(sumGradXhat);
                            var goV = MemoryMarshal.Cast<float, Vector<float>>(new ReadOnlySpan<float>(gradOutput + baseIdx, simdLen));
                            var inV = MemoryMarshal.Cast<float, Vector<float>>(new ReadOnlySpan<float>(input + baseIdx, simdLen));
                            var giV = MemoryMarshal.Cast<float, Vector<float>>(new Span<float>(gradInput + baseIdx, simdLen));
                            for (int v = 0; v < goV.Length; v++)
                            {
                                var xhat = (inV[v] - vm) * vinv;
                                giV[v] = vg * vinv * (goV[v] - vinvN * (vSumGrad + xhat * vSumXhat));
                            }
                            s = simdLen;
                        }
                    }
#endif
                    for (; s < spatialSize; s++)
                    {
                        float xhat = (input[baseIdx + s] - m) * invStd;
                        gradInput[baseIdx + s] = g * invStd * (gradOutput[baseIdx + s] - invN * (sumGrad + xhat * sumGradXhat));
                    }
                }
            }
        }

        /// <summary>
        /// LayerNorm backward for float.
        /// Computes gradient for input given gradOutput, normalized input, gamma.
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void LayerNormBackwardUnsafe(
            float* gradOutput, float* input, float* gamma,
            float* mean, float* variance, float epsilon,
            float* gradInput, float* gradGamma, float* gradBeta,
            int batchSize, int normSize)
        {
            // Accumulate gradGamma and gradBeta across batch
            for (int i = 0; i < normSize; i++)
            {
                gradGamma[i] = 0;
                gradBeta[i] = 0;
            }

            for (int b = 0; b < batchSize; b++)
            {
                int offset = b * normSize;
                float m = mean[b];
                float invStd = 1.0f / MathF.Sqrt(variance[b] + epsilon);

                // Pass 1: accumulate gradGamma[i] += go·xhat, gradBeta[i] += go
                int i = 0;
#if !NET5_0_OR_GREATER
                // net471 §E: BCL Vector<float> elementwise accumulation.
                {
                    int lanes = Vector<float>.Count;
                    int simdLen = normSize - (normSize % lanes);
                    if (simdLen > 0)
                    {
                        var vm = new Vector<float>(m);
                        var vinv = new Vector<float>(invStd);
                        var goV = MemoryMarshal.Cast<float, Vector<float>>(new ReadOnlySpan<float>(gradOutput + offset, simdLen));
                        var inV = MemoryMarshal.Cast<float, Vector<float>>(new ReadOnlySpan<float>(input + offset, simdLen));
                        var ggV = MemoryMarshal.Cast<float, Vector<float>>(new Span<float>(gradGamma, simdLen));
                        var gbV = MemoryMarshal.Cast<float, Vector<float>>(new Span<float>(gradBeta, simdLen));
                        for (int v = 0; v < goV.Length; v++)
                        {
                            var xhat = (inV[v] - vm) * vinv;
                            ggV[v] += goV[v] * xhat;
                            gbV[v] += goV[v];
                        }
                        i = simdLen;
                    }
                }
#endif
                for (; i < normSize; i++)
                {
                    float xhat = (input[offset + i] - m) * invStd;
                    gradGamma[i] += gradOutput[offset + i] * xhat;
                    gradBeta[i] += gradOutput[offset + i];
                }

                // Pass 2: intermediate sums ds = Σ go·γ·xhat, db = Σ go·γ
                float ds = 0, db = 0;
                i = 0;
#if !NET5_0_OR_GREATER
                // net471 §E: BCL Vector<float> reduction.
                {
                    int lanes = Vector<float>.Count;
                    int simdLen = normSize - (normSize % lanes);
                    if (simdLen > 0)
                    {
                        var vm = new Vector<float>(m);
                        var vinv = new Vector<float>(invStd);
                        var goV = MemoryMarshal.Cast<float, Vector<float>>(new ReadOnlySpan<float>(gradOutput + offset, simdLen));
                        var inV = MemoryMarshal.Cast<float, Vector<float>>(new ReadOnlySpan<float>(input + offset, simdLen));
                        var gaV = MemoryMarshal.Cast<float, Vector<float>>(new ReadOnlySpan<float>(gamma, simdLen));
                        var accDs = Vector<float>.Zero;
                        var accDb = Vector<float>.Zero;
                        for (int v = 0; v < goV.Length; v++)
                        {
                            var go = goV[v] * gaV[v];
                            var xhat = (inV[v] - vm) * vinv;
                            accDs += go * xhat;
                            accDb += go;
                        }
                        ds = Vector.Dot(accDs, Vector<float>.One);
                        db = Vector.Dot(accDb, Vector<float>.One);
                        i = simdLen;
                    }
                }
#endif
                for (; i < normSize; i++)
                {
                    float go = gradOutput[offset + i] * gamma[i];
                    float xhat = (input[offset + i] - m) * invStd;
                    ds += go * xhat;
                    db += go;
                }

                // Pass 3: gradInput
                float invN = 1.0f / normSize;
                i = 0;
#if !NET5_0_OR_GREATER
                // net471 §E: BCL Vector<float> elementwise gradInput.
                {
                    int lanes = Vector<float>.Count;
                    int simdLen = normSize - (normSize % lanes);
                    if (simdLen > 0)
                    {
                        var vm = new Vector<float>(m);
                        var vinv = new Vector<float>(invStd);
                        var vds = new Vector<float>(ds);
                        var vdb = new Vector<float>(db);
                        var vinvN = new Vector<float>(invN);
                        var goV = MemoryMarshal.Cast<float, Vector<float>>(new ReadOnlySpan<float>(gradOutput + offset, simdLen));
                        var inV = MemoryMarshal.Cast<float, Vector<float>>(new ReadOnlySpan<float>(input + offset, simdLen));
                        var gaV = MemoryMarshal.Cast<float, Vector<float>>(new ReadOnlySpan<float>(gamma, simdLen));
                        var giV = MemoryMarshal.Cast<float, Vector<float>>(new Span<float>(gradInput + offset, simdLen));
                        for (int v = 0; v < goV.Length; v++)
                        {
                            var xhat = (inV[v] - vm) * vinv;
                            giV[v] = vinv * (goV[v] * gaV[v] - vinvN * (vdb + xhat * vds));
                        }
                        i = simdLen;
                    }
                }
#endif
                for (; i < normSize; i++)
                {
                    float xhat = (input[offset + i] - m) * invStd;
                    gradInput[offset + i] = invStd * (gradOutput[offset + i] * gamma[i] - invN * (db + xhat * ds));
                }
            }
        }

        /// <summary>
        /// Softmax backward for double.
        /// </summary>
        [MethodImpl(Hot)]
        public static unsafe void SoftmaxBackwardDouble(double* grad, double* softmaxOutput, double* output, int batchSize, int features)
        {
            for (int b = 0; b < batchSize; b++)
            {
                int offset = b * features;
                double dot = 0;
                int j = 0;
#if !NET5_0_OR_GREATER
                // net471 §E: BCL Vector<double> reduction for dot(grad, softmax).
                {
                    int lanes = Vector<double>.Count;
                    int simdLen = features - (features % lanes);
                    if (simdLen > 0)
                    {
                        var gVecs = MemoryMarshal.Cast<double, Vector<double>>(new ReadOnlySpan<double>(grad + offset, simdLen));
                        var sVecs = MemoryMarshal.Cast<double, Vector<double>>(new ReadOnlySpan<double>(softmaxOutput + offset, simdLen));
                        var acc = Vector<double>.Zero;
                        for (int v = 0; v < gVecs.Length; v++)
                            acc += gVecs[v] * sVecs[v];
                        dot = Vector.Dot(acc, Vector<double>.One);
                        j = simdLen;
                    }
                }
#endif
                for (; j < features; j++)
                    dot += grad[offset + j] * softmaxOutput[offset + j];

                j = 0;
#if !NET5_0_OR_GREATER
                // net471 §E: BCL Vector<double> elementwise softmax[i]*(grad[i]-dot).
                {
                    int lanes = Vector<double>.Count;
                    int simdLen = features - (features % lanes);
                    if (simdLen > 0)
                    {
                        var sVecs = MemoryMarshal.Cast<double, Vector<double>>(new ReadOnlySpan<double>(softmaxOutput + offset, simdLen));
                        var gVecs = MemoryMarshal.Cast<double, Vector<double>>(new ReadOnlySpan<double>(grad + offset, simdLen));
                        var oVecs = MemoryMarshal.Cast<double, Vector<double>>(new Span<double>(output + offset, simdLen));
                        var vDot = new Vector<double>(dot);
                        for (int v = 0; v < sVecs.Length; v++)
                            oVecs[v] = sVecs[v] * (gVecs[v] - vDot);
                        j = simdLen;
                    }
                }
#endif
                for (; j < features; j++)
                    output[offset + j] = softmaxOutput[offset + j] * (grad[offset + j] - dot);
            }
        }

        /// <summary>BatchNorm backward for double.</summary>
        [MethodImpl(Hot)]
        public static unsafe void BatchNormBackwardDouble(
            double* gradOutput, double* input, double* gamma,
            double* mean, double* variance, double epsilon,
            double* gradInput, double* gradGamma, double* gradBeta,
            int batchSize, int channels, int spatialSize)
        {
            int totalPerChannel = batchSize * spatialSize;
            double invN = 1.0 / totalPerChannel;
            for (int c = 0; c < channels; c++)
            {
                double m = mean[c];
                double invStd = 1.0 / Math.Sqrt(variance[c] + epsilon);
                double sumGradXhat = 0, sumGrad = 0;
                for (int b = 0; b < batchSize; b++)
                {
                    int baseIdx = (b * channels + c) * spatialSize;
                    int s = 0;
#if !NET5_0_OR_GREATER
                    {
                        int lanes = Vector<double>.Count;
                        int simdLen = spatialSize - (spatialSize % lanes);
                        if (simdLen > 0)
                        {
                            var vm = new Vector<double>(m);
                            var vinv = new Vector<double>(invStd);
                            var goV = MemoryMarshal.Cast<double, Vector<double>>(new ReadOnlySpan<double>(gradOutput + baseIdx, simdLen));
                            var inV = MemoryMarshal.Cast<double, Vector<double>>(new ReadOnlySpan<double>(input + baseIdx, simdLen));
                            var accXhat = Vector<double>.Zero;
                            var accGo = Vector<double>.Zero;
                            for (int v = 0; v < goV.Length; v++)
                            {
                                var xhat = (inV[v] - vm) * vinv;
                                accXhat += goV[v] * xhat;
                                accGo += goV[v];
                            }
                            sumGradXhat += Vector.Dot(accXhat, Vector<double>.One);
                            sumGrad += Vector.Dot(accGo, Vector<double>.One);
                            s = simdLen;
                        }
                    }
#endif
                    for (; s < spatialSize; s++)
                    {
                        int idx = baseIdx + s;
                        double go = gradOutput[idx];
                        double xhat = (input[idx] - m) * invStd;
                        sumGradXhat += go * xhat; sumGrad += go;
                    }
                }
                gradGamma[c] = sumGradXhat; gradBeta[c] = sumGrad;
                double g = gamma[c];
                for (int b = 0; b < batchSize; b++)
                {
                    int baseIdx = (b * channels + c) * spatialSize;
                    int s = 0;
#if !NET5_0_OR_GREATER
                    {
                        int lanes = Vector<double>.Count;
                        int simdLen = spatialSize - (spatialSize % lanes);
                        if (simdLen > 0)
                        {
                            var vm = new Vector<double>(m);
                            var vinv = new Vector<double>(invStd);
                            var vg = new Vector<double>(g);
                            var vinvN = new Vector<double>(invN);
                            var vSumGrad = new Vector<double>(sumGrad);
                            var vSumXhat = new Vector<double>(sumGradXhat);
                            var goV = MemoryMarshal.Cast<double, Vector<double>>(new ReadOnlySpan<double>(gradOutput + baseIdx, simdLen));
                            var inV = MemoryMarshal.Cast<double, Vector<double>>(new ReadOnlySpan<double>(input + baseIdx, simdLen));
                            var giV = MemoryMarshal.Cast<double, Vector<double>>(new Span<double>(gradInput + baseIdx, simdLen));
                            for (int v = 0; v < goV.Length; v++)
                            {
                                var xhat = (inV[v] - vm) * vinv;
                                giV[v] = vg * vinv * (goV[v] - vinvN * (vSumGrad + xhat * vSumXhat));
                            }
                            s = simdLen;
                        }
                    }
#endif
                    for (; s < spatialSize; s++)
                    {
                        int idx = baseIdx + s;
                        double xhat = (input[idx] - m) * invStd;
                        gradInput[idx] = g * invStd * (gradOutput[idx] - invN * (sumGrad + xhat * sumGradXhat));
                    }
                }
            }
        }

        /// <summary>LayerNorm backward for double.</summary>
        [MethodImpl(Hot)]
        public static unsafe void LayerNormBackwardDouble(
            double* gradOutput, double* input, double* gamma,
            double* mean, double* variance, double epsilon,
            double* gradInput, double* gradGamma, double* gradBeta,
            int batchSize, int normSize)
        {
            for (int i = 0; i < normSize; i++) { gradGamma[i] = 0; gradBeta[i] = 0; }
            for (int b = 0; b < batchSize; b++)
            {
                int offset = b * normSize;
                double m = mean[b];
                double invStd = 1.0 / Math.Sqrt(variance[b] + epsilon);
                int i = 0;
#if !NET5_0_OR_GREATER
                {
                    int lanes = Vector<double>.Count;
                    int simdLen = normSize - (normSize % lanes);
                    if (simdLen > 0)
                    {
                        var vm = new Vector<double>(m);
                        var vinv = new Vector<double>(invStd);
                        var goV = MemoryMarshal.Cast<double, Vector<double>>(new ReadOnlySpan<double>(gradOutput + offset, simdLen));
                        var inV = MemoryMarshal.Cast<double, Vector<double>>(new ReadOnlySpan<double>(input + offset, simdLen));
                        var ggV = MemoryMarshal.Cast<double, Vector<double>>(new Span<double>(gradGamma, simdLen));
                        var gbV = MemoryMarshal.Cast<double, Vector<double>>(new Span<double>(gradBeta, simdLen));
                        for (int v = 0; v < goV.Length; v++)
                        {
                            var xhat = (inV[v] - vm) * vinv;
                            ggV[v] += goV[v] * xhat;
                            gbV[v] += goV[v];
                        }
                        i = simdLen;
                    }
                }
#endif
                for (; i < normSize; i++)
                {
                    double xhat = (input[offset + i] - m) * invStd;
                    gradGamma[i] += gradOutput[offset + i] * xhat;
                    gradBeta[i] += gradOutput[offset + i];
                }
                double ds = 0, db = 0;
                i = 0;
#if !NET5_0_OR_GREATER
                {
                    int lanes = Vector<double>.Count;
                    int simdLen = normSize - (normSize % lanes);
                    if (simdLen > 0)
                    {
                        var vm = new Vector<double>(m);
                        var vinv = new Vector<double>(invStd);
                        var goV = MemoryMarshal.Cast<double, Vector<double>>(new ReadOnlySpan<double>(gradOutput + offset, simdLen));
                        var inV = MemoryMarshal.Cast<double, Vector<double>>(new ReadOnlySpan<double>(input + offset, simdLen));
                        var gaV = MemoryMarshal.Cast<double, Vector<double>>(new ReadOnlySpan<double>(gamma, simdLen));
                        var accDs = Vector<double>.Zero;
                        var accDb = Vector<double>.Zero;
                        for (int v = 0; v < goV.Length; v++)
                        {
                            var go = goV[v] * gaV[v];
                            var xhat = (inV[v] - vm) * vinv;
                            accDs += go * xhat;
                            accDb += go;
                        }
                        ds = Vector.Dot(accDs, Vector<double>.One);
                        db = Vector.Dot(accDb, Vector<double>.One);
                        i = simdLen;
                    }
                }
#endif
                for (; i < normSize; i++)
                {
                    double go = gradOutput[offset + i] * gamma[i];
                    double xhat = (input[offset + i] - m) * invStd;
                    ds += go * xhat; db += go;
                }
                double invN = 1.0 / normSize;
                i = 0;
#if !NET5_0_OR_GREATER
                {
                    int lanes = Vector<double>.Count;
                    int simdLen = normSize - (normSize % lanes);
                    if (simdLen > 0)
                    {
                        var vm = new Vector<double>(m);
                        var vinv = new Vector<double>(invStd);
                        var vds = new Vector<double>(ds);
                        var vdb = new Vector<double>(db);
                        var vinvN = new Vector<double>(invN);
                        var goV = MemoryMarshal.Cast<double, Vector<double>>(new ReadOnlySpan<double>(gradOutput + offset, simdLen));
                        var inV = MemoryMarshal.Cast<double, Vector<double>>(new ReadOnlySpan<double>(input + offset, simdLen));
                        var gaV = MemoryMarshal.Cast<double, Vector<double>>(new ReadOnlySpan<double>(gamma, simdLen));
                        var giV = MemoryMarshal.Cast<double, Vector<double>>(new Span<double>(gradInput + offset, simdLen));
                        for (int v = 0; v < goV.Length; v++)
                        {
                            var xhat = (inV[v] - vm) * vinv;
                            giV[v] = vinv * (goV[v] * gaV[v] - vinvN * (vdb + xhat * vds));
                        }
                        i = simdLen;
                    }
                }
#endif
                for (; i < normSize; i++)
                {
                    double xhat = (input[offset + i] - m) * invStd;
                    gradInput[offset + i] = invStd * (gradOutput[offset + i] * gamma[i] - invN * (db + xhat * ds));
                }
            }
        }

        // ──────────────────────────────────────────────────────────────
        // Half precision backward kernels (compute in FP32, store in FP16)
        // Uses convert-compute-convert pattern: Half→float, run float SIMD, float→Half
        // ──────────────────────────────────────────────────────────────

        /// <summary>
        /// Half precision ReLU backward via FP32 conversion.
        /// </summary>
        private static void ValidateHalfSpanLengths(ReadOnlySpan<Half> a, ReadOnlySpan<Half> b, Span<Half> output)
        {
            if (a.Length != b.Length || a.Length != output.Length)
                throw new ArgumentException($"Half backward span length mismatch: grad={a.Length}, input={b.Length}, output={output.Length}");
        }

        public static void ReluBackwardHalf(ReadOnlySpan<Half> grad, ReadOnlySpan<Half> input, Span<Half> output)
        {
            ValidateHalfSpanLengths(grad, input, output);
            int len = grad.Length;
            var gf = new float[len];
            var inf = new float[len];
            var outf = new float[len];
            ConvertToSingle(grad, gf);
            ConvertToSingle(input, inf);
            unsafe { fixed (float* gp = gf, ip = inf, op = outf) ReluBackwardUnsafe(gp, ip, op, len); }
            ConvertToHalf(outf, output);
        }

        /// <summary>
        /// Half precision Sigmoid backward via FP32 conversion.
        /// </summary>
        public static void SigmoidBackwardHalf(ReadOnlySpan<Half> grad, ReadOnlySpan<Half> sigmoidOutput, Span<Half> output)
        { ValidateHalfSpanLengths(grad, sigmoidOutput, output);
            int len = grad.Length;
            var gf = new float[len];
            var sf = new float[len];
            var outf = new float[len];
            ConvertToSingle(grad, gf);
            ConvertToSingle(sigmoidOutput, sf);
            unsafe { fixed (float* gp = gf, sp = sf, op = outf) SigmoidBackwardUnsafe(gp, sp, op, len); }
            ConvertToHalf(outf, output);
        }

        /// <summary>
        /// Half precision Tanh backward via FP32 conversion.
        /// </summary>
        public static void TanhBackwardHalf(ReadOnlySpan<Half> grad, ReadOnlySpan<Half> tanhOutput, Span<Half> output)
        { ValidateHalfSpanLengths(grad, tanhOutput, output);
            int len = grad.Length;
            var gf = new float[len];
            var tf = new float[len];
            var outf = new float[len];
            ConvertToSingle(grad, gf);
            ConvertToSingle(tanhOutput, tf);
            unsafe { fixed (float* gp = gf, tp = tf, op = outf) TanhBackwardUnsafe(gp, tp, op, len); }
            ConvertToHalf(outf, output);
        }

        /// <summary>
        /// Half precision GELU backward via FP32 conversion.
        /// </summary>
        public static void GeluBackwardHalf(ReadOnlySpan<Half> grad, ReadOnlySpan<Half> input, Span<Half> output)
        { ValidateHalfSpanLengths(grad, input, output);
            int len = grad.Length;
            var gf = new float[len];
            var inf = new float[len];
            var outf = new float[len];
            ConvertToSingle(grad, gf);
            ConvertToSingle(input, inf);
            unsafe { fixed (float* gp = gf, ip = inf, op = outf) GeluBackwardUnsafe(gp, ip, op, len); }
            ConvertToHalf(outf, output);
        }

        /// <summary>
        /// Half precision Swish backward via FP32 conversion.
        /// </summary>
        public static void SwishBackwardHalf(ReadOnlySpan<Half> grad, ReadOnlySpan<Half> input, Span<Half> output)
        { ValidateHalfSpanLengths(grad, input, output);
            int len = grad.Length;
            var gf = new float[len];
            var inf = new float[len];
            var outf = new float[len];
            ConvertToSingle(grad, gf);
            ConvertToSingle(input, inf);
            unsafe { fixed (float* gp = gf, ip = inf, op = outf) SwishBackwardUnsafe(gp, ip, op, len); }
            ConvertToHalf(outf, output);
        }

        /// <summary>
        /// Half precision LeakyReLU backward via FP32 conversion.
        /// </summary>
        public static void LeakyReluBackwardHalf(ReadOnlySpan<Half> grad, ReadOnlySpan<Half> input, Span<Half> output, float alpha)
        { ValidateHalfSpanLengths(grad, input, output);
            int len = grad.Length;
            var gf = new float[len];
            var inf = new float[len];
            var outf = new float[len];
            ConvertToSingle(grad, gf);
            ConvertToSingle(input, inf);
            unsafe { fixed (float* gp = gf, ip = inf, op = outf) LeakyReluBackwardUnsafe(gp, ip, op, len, alpha); }
            ConvertToHalf(outf, output);
        }

        /// <summary>
        /// Half precision Mish backward via FP32 conversion.
        /// </summary>
        public static void MishBackwardHalf(ReadOnlySpan<Half> grad, ReadOnlySpan<Half> input, Span<Half> output)
        { ValidateHalfSpanLengths(grad, input, output);
            int len = grad.Length;
            var gf = new float[len];
            var inf = new float[len];
            var outf = new float[len];
            ConvertToSingle(grad, gf);
            ConvertToSingle(input, inf);
            unsafe { fixed (float* gp = gf, ip = inf, op = outf) MishBackwardUnsafe(gp, ip, op, len); }
            ConvertToHalf(outf, output);
        }

        /// <summary>
        /// Half precision SELU backward via FP32 conversion.
        /// </summary>
        public static void SeluBackwardHalf(ReadOnlySpan<Half> grad, ReadOnlySpan<Half> input, Span<Half> output)
        { ValidateHalfSpanLengths(grad, input, output);
            int len = grad.Length;
            var gf = new float[len];
            var inf = new float[len];
            var outf = new float[len];
            ConvertToSingle(grad, gf);
            ConvertToSingle(input, inf);
            unsafe { fixed (float* gp = gf, ip = inf, op = outf) SeluBackwardUnsafe(gp, ip, op, len); }
            ConvertToHalf(outf, output);
        }

        /// <summary>
        /// Half precision HardSwish backward via FP32 conversion.
        /// </summary>
        public static void HardSwishBackwardHalf(ReadOnlySpan<Half> grad, ReadOnlySpan<Half> input, Span<Half> output)
        { ValidateHalfSpanLengths(grad, input, output);
            int len = grad.Length;
            var gf = new float[len];
            var inf = new float[len];
            var outf = new float[len];
            ConvertToSingle(grad, gf);
            ConvertToSingle(input, inf);
            unsafe { fixed (float* gp = gf, ip = inf, op = outf) HardSwishBackwardUnsafe(gp, ip, op, len); }
            ConvertToHalf(outf, output);
        }

        /// <summary>
        /// Half precision Softplus backward via FP32 conversion.
        /// </summary>
        public static void SoftplusBackwardHalf(ReadOnlySpan<Half> grad, ReadOnlySpan<Half> input, Span<Half> output, float beta)
        { ValidateHalfSpanLengths(grad, input, output);
            int len = grad.Length;
            var gf = new float[len];
            var inf = new float[len];
            var outf = new float[len];
            ConvertToSingle(grad, gf);
            ConvertToSingle(input, inf);
            unsafe { fixed (float* gp = gf, ip = inf, op = outf) SoftplusBackwardUnsafe(gp, ip, op, len, beta); }
            ConvertToHalf(outf, output);
        }

        /// <summary>Softmax backward for Half via FP32 conversion.</summary>
        public static void SoftmaxBackwardHalf(ReadOnlySpan<Half> grad, ReadOnlySpan<Half> softmaxOutput, Span<Half> output, int batchSize, int features)
        {
            var gf = new float[grad.Length]; var sf = new float[softmaxOutput.Length]; var outf = new float[output.Length];
            ConvertToSingle(grad, gf); ConvertToSingle(softmaxOutput, sf);
            unsafe { fixed (float* gp = gf, sp = sf, op = outf) SoftmaxBackwardUnsafe(gp, sp, op, batchSize, features); }
            ConvertToHalf(outf, output);
        }

        /// <summary>BatchNorm backward for Half via FP32 conversion.</summary>
        public static void BatchNormBackwardHalf(
            ReadOnlySpan<Half> gradOutput, ReadOnlySpan<Half> input, ReadOnlySpan<Half> gamma,
            ReadOnlySpan<Half> mean, ReadOnlySpan<Half> variance, float epsilon,
            Span<Half> gradInput, Span<Half> gradGamma, Span<Half> gradBeta,
            int batchSize, int channels, int spatialSize)
        {
            int totalLen = gradOutput.Length;
            var gof = new float[totalLen]; var inf = new float[totalLen]; var gaf = new float[channels];
            var mf = new float[channels]; var vf = new float[channels]; var gif = new float[totalLen];
            var ggf = new float[channels]; var gbf = new float[channels];
            ConvertToSingle(gradOutput, gof); ConvertToSingle(input, inf); ConvertToSingle(gamma, gaf);
            ConvertToSingle(mean, mf); ConvertToSingle(variance, vf);
            unsafe
            {
                fixed (float* gop = gof, ip = inf, gap = gaf, mp = mf, vp = vf, gip = gif, ggp = ggf, gbp = gbf)
                    BatchNormBackwardUnsafe(gop, ip, gap, mp, vp, epsilon, gip, ggp, gbp, batchSize, channels, spatialSize);
            }
            ConvertToHalf(gif, gradInput); ConvertToHalf(ggf, gradGamma); ConvertToHalf(gbf, gradBeta);
        }

        /// <summary>LayerNorm backward for Half via FP32 conversion.</summary>
        public static void LayerNormBackwardHalf(
            ReadOnlySpan<Half> gradOutput, ReadOnlySpan<Half> input, ReadOnlySpan<Half> gamma,
            ReadOnlySpan<Half> mean, ReadOnlySpan<Half> variance, float epsilon,
            Span<Half> gradInput, Span<Half> gradGamma, Span<Half> gradBeta,
            int batchSize, int normSize)
        {
            int totalLen = gradOutput.Length;
            var gof = new float[totalLen]; var inf = new float[totalLen]; var gaf = new float[normSize];
            var mf = new float[batchSize]; var vf = new float[batchSize]; var gif = new float[totalLen];
            var ggf = new float[normSize]; var gbf = new float[normSize];
            ConvertToSingle(gradOutput, gof); ConvertToSingle(input, inf); ConvertToSingle(gamma, gaf);
            ConvertToSingle(mean, mf); ConvertToSingle(variance, vf);
            unsafe
            {
                fixed (float* gop = gof, ip = inf, gap = gaf, mp = mf, vp = vf, gip = gif, ggp = ggf, gbp = gbf)
                    LayerNormBackwardUnsafe(gop, ip, gap, mp, vp, epsilon, gip, ggp, gbp, batchSize, normSize);
            }
            ConvertToHalf(gif, gradInput); ConvertToHalf(ggf, gradGamma); ConvertToHalf(gbf, gradBeta);
        }

    #endregion

    #region Fused GELU

        /// <summary>
        /// Fused GELU: computes GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3)))
        /// in a single inline AVX2 pass, eliminating the FastTanh→FastSigmoid→FastExp call chain.
        /// </summary>
        /// <summary>
        /// Fused GELU using Padé sigmoid: GELU(x) = x * sigmoid(arg)
        /// where arg = 2 * sqrt(2/pi) * (x + 0.044715*x^3).
        /// Mathematical simplification: GELU = 0.5*x*(1+tanh(s)) = x*sig(2s).
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void FusedGELUUnsafe(float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 32)
            {
                // 2 * sqrt(2/pi) = 1.5957691216...
                var vScale = Vector256.Create(1.5957691216057308f);
                var vCoeff = Vector256.Create(0.044715f);

                int simdLen = length & ~31;
                for (; i < simdLen; i += 32)
                {
                    var x0 = Avx.LoadVector256(input + i);
                    var x1 = Avx.LoadVector256(input + i + 8);
                    var x2 = Avx.LoadVector256(input + i + 16);
                    var x3 = Avx.LoadVector256(input + i + 24);

                    // arg = 2*sqrt(2/pi) * (x + 0.044715*x^3)
                    var arg0 = Avx.Multiply(vScale, Fma.MultiplyAdd(vCoeff, Avx.Multiply(Avx.Multiply(x0, x0), x0), x0));
                    var arg1 = Avx.Multiply(vScale, Fma.MultiplyAdd(vCoeff, Avx.Multiply(Avx.Multiply(x1, x1), x1), x1));
                    var arg2 = Avx.Multiply(vScale, Fma.MultiplyAdd(vCoeff, Avx.Multiply(Avx.Multiply(x2, x2), x2), x2));
                    var arg3 = Avx.Multiply(vScale, Fma.MultiplyAdd(vCoeff, Avx.Multiply(Avx.Multiply(x3, x3), x3), x3));

                    // GELU = x * sigmoid(arg) — single Padé sigmoid call, no tanh
                    Avx.Store(output + i, Avx.Multiply(x0, PadeSigmoid.Sigmoid8(arg0)));
                    Avx.Store(output + i + 8, Avx.Multiply(x1, PadeSigmoid.Sigmoid8(arg1)));
                    Avx.Store(output + i + 16, Avx.Multiply(x2, PadeSigmoid.Sigmoid8(arg2)));
                    Avx.Store(output + i + 24, Avx.Multiply(x3, PadeSigmoid.Sigmoid8(arg3)));
                }
            }
            if (Avx2.IsSupported && Fma.IsSupported && length - i >= 8)
            {
                var vScale = Vector256.Create(1.5957691216057308f);
                var vCoeff = Vector256.Create(0.044715f);
                int simdLen = i + ((length - i) & ~7);
                for (; i < simdLen; i += 8)
                {
                    var x = Avx.LoadVector256(input + i);
                    var arg = Avx.Multiply(vScale, Fma.MultiplyAdd(vCoeff, Avx.Multiply(Avx.Multiply(x, x), x), x));
                    Avx.Store(output + i, Avx.Multiply(x, PadeSigmoid.Sigmoid8(arg)));
                }
            }
#endif
            for (; i < length; i++)
            {
                float x = input[i];
                float arg = 1.5957691216057308f * (x + 0.044715f * x * x * x);
                output[i] = x * PadeSigmoid.Sigmoid(arg);
            }
        }

    #endregion

    #region Fused LogSoftmax

        /// <summary>
        /// Fused LogSoftmax for a single row: max + shift + exp + sum + log + subtract
        /// all inlined with AVX2. Eliminates per-row function call overhead from
        /// calling ExpUnsafe/SumUnsafe separately.
        ///
        /// log_softmax(x_i) = x_i - max(x) - log(sum(exp(x - max(x))))
        /// </summary>
        [MethodImpl(HotInline)]
        public static unsafe void FusedLogSoftmaxRow(float* input, float* output, int cols)
        {
            // Pass 1: find max
            float maxVal = input[0];
            int c = 1;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && cols >= 8)
            {
                var vmax = Avx.LoadVector256(input);
                int simdCols = cols & ~7;
                for (c = 8; c < simdCols; c += 8)
                    vmax = Avx.Max(vmax, Avx.LoadVector256(input + c));
                // Horizontal max
                // Horizontal max: reduce 256 → 128 → scalar
                maxVal = HorizontalMax(vmax);
                // Scalar remainder
                for (; c < cols; c++)
                    if (input[c] > maxVal) maxVal = input[c];
            }
            else
#endif
            {
                for (; c < cols; c++)
                    if (input[c] > maxVal) maxVal = input[c];
            }

            // Pass 2: fused shift + exp + sum (single scan over data)
            float sumExp = 0f;
            c = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && cols >= 8)
            {
                var vMax = Vector256.Create(maxVal);
                var vSum = Vector256<float>.Zero;
                int simdCols = cols & ~7;
                for (; c < simdCols; c += 8)
                {
                    var shifted = Avx.Subtract(Avx.LoadVector256(input + c), vMax);
                    vSum = Avx.Add(vSum, FastExp256(shifted));
                }
                sumExp = HorizontalSum(vSum);
            }
#endif
            for (; c < cols; c++)
                sumExp += MathF.Exp(input[c] - maxVal);

            float logSumExp = MathF.Log(sumExp);

            // Pass 3: final output = x - max - logSumExp
            c = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && cols >= 8)
            {
                var vMax = Vector256.Create(maxVal);
                var vLSE = Vector256.Create(logSumExp);
                var vOffset = Avx.Add(vMax, vLSE); // max + logSumExp
                int simdCols = cols & ~7;
                for (; c < simdCols; c += 8)
                    Avx.Store(output + c, Avx.Subtract(Avx.LoadVector256(input + c), vOffset));
            }
#endif
            for (; c < cols; c++)
                output[c] = input[c] - maxVal - logSumExp;
        }

    #endregion

    #region Fused Swish, Last-Axis Reductions, and Cross-Entropy Row Kernels

        /// <summary>
        /// Single-pass alias-safe Swish/SiLU: output[i] = input[i] * sigmoid(input[i]).
        /// Uses 4x-unrolled AVX2+FMA Pade [3,3] sigmoid (max error 1.19e-7).
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float ScalarSwishExact(float x)
        {
            if (float.IsNaN(x)) return float.NaN;
            if (x > 87.0f) return x;
            if (float.IsNegativeInfinity(x)) return 0f;
            return (float)((double)x / (1.0 + Math.Exp(-(double)x)));
        }

        [MethodImpl(HotInline)]
        internal static unsafe void FusedSwishUnsafe([ReadOnlyOperand] float* input, float* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 8)
            {
                var vAbsMask = Vector256.Create(0x7FFFFFFF).AsSingle();
                var vLimit = Vector256.Create(87.0f);
                int simdLen = length & ~31;
                for (; i < simdLen; i += 32)
                {
                    var x0 = Avx.LoadVector256(input + i);
                    var x1 = Avx.LoadVector256(input + i + 8);
                    var x2 = Avx.LoadVector256(input + i + 16);
                    var x3 = Avx.LoadVector256(input + i + 24);

                    var oob0 = Avx.Compare(Avx.And(x0, vAbsMask), vLimit, FloatComparisonMode.UnorderedNotLessThanOrEqualNonSignaling);
                    var oob1 = Avx.Compare(Avx.And(x1, vAbsMask), vLimit, FloatComparisonMode.UnorderedNotLessThanOrEqualNonSignaling);
                    var oob2 = Avx.Compare(Avx.And(x2, vAbsMask), vLimit, FloatComparisonMode.UnorderedNotLessThanOrEqualNonSignaling);
                    var oob3 = Avx.Compare(Avx.And(x3, vAbsMask), vLimit, FloatComparisonMode.UnorderedNotLessThanOrEqualNonSignaling);

                    Avx.Store(output + i, Avx.Multiply(x0, PadeSigmoid.Sigmoid8(x0)));
                    Avx.Store(output + i + 8, Avx.Multiply(x1, PadeSigmoid.Sigmoid8(x1)));
                    Avx.Store(output + i + 16, Avx.Multiply(x2, PadeSigmoid.Sigmoid8(x2)));
                    Avx.Store(output + i + 24, Avx.Multiply(x3, PadeSigmoid.Sigmoid8(x3)));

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
                    Avx.Store(output + i, Avx.Multiply(x, PadeSigmoid.Sigmoid8(x)));
                    int m = Avx.MoveMask(oob);
                    if (m != 0)
                    {
                        for (int k = 0; k < 8; k++)
                            if ((m & (1 << k)) != 0) output[i + k] = ScalarSwishExact(x.GetElement(k));
                    }
                }
            }
#endif
            for (; i < length; i++)
            {
                float x = input[i];
                output[i] = (x >= -87.0f && x <= 87.0f) ? x * PadeSigmoid.Sigmoid(x) : ScalarSwishExact(x);
            }
        }

        /// <summary>
        /// Single-pass alias-safe double Swish/SiLU: output[i] = input[i] / (1 + exp(-input[i])).
        /// Uses 4x-unrolled AVX2+FMA FastExpDouble256.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe void FusedSwishUnsafe([ReadOnlyOperand] double* input, double* output, int length)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 16)
            {
                var one = Vector256.Create(1.0);
                var negOne = Vector256.Create(-1.0);
                int simdLen = length & ~15;
                for (; i < simdLen; i += 16)
                {
                    var x0 = Avx.LoadVector256(input + i);
                    var x1 = Avx.LoadVector256(input + i + 4);
                    var x2 = Avx.LoadVector256(input + i + 8);
                    var x3 = Avx.LoadVector256(input + i + 12);

                    Avx.Store(output + i, Avx.Divide(x0, Avx.Add(one, FastExpDouble256(Avx.Multiply(negOne, x0)))));
                    Avx.Store(output + i + 4, Avx.Divide(x1, Avx.Add(one, FastExpDouble256(Avx.Multiply(negOne, x1)))));
                    Avx.Store(output + i + 8, Avx.Divide(x2, Avx.Add(one, FastExpDouble256(Avx.Multiply(negOne, x2)))));
                    Avx.Store(output + i + 12, Avx.Divide(x3, Avx.Add(one, FastExpDouble256(Avx.Multiply(negOne, x3)))));
                }
            }
            if (Avx2.IsSupported && Fma.IsSupported && length - i >= 4)
            {
                var one = Vector256.Create(1.0);
                var negOne = Vector256.Create(-1.0);
                int simdLen = i + ((length - i) & ~3);
                for (; i < simdLen; i += 4)
                {
                    var x0 = Avx.LoadVector256(input + i);
                    Avx.Store(output + i, Avx.Divide(x0, Avx.Add(one, FastExpDouble256(Avx.Multiply(negOne, x0)))));
                }
            }
#endif
            for (; i < length; i++)
            {
                double x = input[i];
                output[i] = x / (1.0 + Math.Exp(-x));
            }
        }

        /// <summary>
        /// Single-threaded SIMD double sum with 4-way Vector256 accumulation.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe double SumDoubleUnsafeCore([ReadOnlyOperand] double* data, int length)
        {
            int i = 0;
            double sum = 0.0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 16)
            {
                var vsum0 = Vector256<double>.Zero;
                var vsum1 = Vector256<double>.Zero;
                var vsum2 = Vector256<double>.Zero;
                var vsum3 = Vector256<double>.Zero;
                int simdLen = length & ~15;
                for (; i < simdLen; i += 16)
                {
                    vsum0 = Avx.Add(vsum0, Avx.LoadVector256(data + i));
                    vsum1 = Avx.Add(vsum1, Avx.LoadVector256(data + i + 4));
                    vsum2 = Avx.Add(vsum2, Avx.LoadVector256(data + i + 8));
                    vsum3 = Avx.Add(vsum3, Avx.LoadVector256(data + i + 12));
                }
                vsum0 = Avx.Add(Avx.Add(vsum0, vsum1), Avx.Add(vsum2, vsum3));
                var pair = Sse2.Add(vsum0.GetLower(), vsum0.GetUpper());
                sum += pair.GetElement(0) + pair.GetElement(1);
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                var vsum = Vector256<double>.Zero;
                int simdLen = i + ((length - i) & ~3);
                for (; i < simdLen; i += 4)
                {
                    vsum = Avx.Add(vsum, Avx.LoadVector256(data + i));
                }
                var pair = Sse2.Add(vsum.GetLower(), vsum.GetUpper());
                sum += pair.GetElement(0) + pair.GetElement(1);
            }
#endif
            for (; i < length; i++)
            {
                sum += data[i];
            }
            return sum;
        }

        /// <summary>
        /// A float row's sum in one fixed summation tree, accumulated in double across blocks and rounded to float once, so
        /// every path and every platform returns the same bits. The tree depends only on the length, not on thread count,
        /// partitioning or instruction set. Float partials only ever add four values, and every float is exact in double,
        /// so the result stays within about half an ulp of the exact sum on ordinary rows (and well inside PyTorch's
        /// error on ill-conditioned ones), while most adds still run at float width.
        /// <list type="number">
        /// <item>Full 256-element groups: eight 8-lane float accumulators start at zero, F_u[l] += x[256g + 64b + 8u + l]
        /// for b = 0..3. Each F_u is then widened to doubles, its lanes 0..3 (half h = 0) and 4..7 (h = 1), and added
        /// to the 4-lane double accumulator D[(2u + h) mod 4], in increasing u then h. If any float partial of the group
        /// is not finite (an overflow, or an infinity or NaN input), the group's partials are recomputed in double from
        /// its inputs in the same order and added the same way, so finite rows that cancel stay finite.</item>
        /// <item>After the groups, V = (D0 + D1) + (D2 + D3) lane by lane. The 4-element chunks left go into one 4-lane
        /// double accumulator B, widened from floats.</item>
        /// <item>Each 4-lane vector v folds as (v0 + v2) + (v1 + v3). The double result is 0 + fold(V) + fold(B),
        /// followed by the remaining elements one by one.</item>
        /// <item>A row longer than <see cref="FixedTreeSegment"/> is split into consecutive segments of that length; each
        /// segment is summed as above, and the segment sums are added in order, in double. The total is rounded to float
        /// once.</item>
        /// </list>
        /// On AVX these are Vector256 adds. Elsewhere (no AVX, ARM, net471) the scalar emulation adds in the same order.
        /// Plain IEEE adds round the same everywhere, so the results match.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe float FixedTreeSum([ReadOnlyOperand] float* data, int length)
        {
            if (length <= FixedTreeSegment) return (float)FixedTreeBlock(data, length);
            double sum = 0.0;
            for (long s = 0; s < length; s += FixedTreeSegment)
                sum += FixedTreeBlock(data + s, (int)Math.Min(FixedTreeSegment, length - s));
            return (float)sum;
        }

        /// <summary>
        /// Rows longer than this are summed as consecutive segments of this many elements, each in the block tree, and
        /// the segments' double sums are added in order. The split depends only on the length, so a long row's segments
        /// can be summed on several threads (<see cref="FixedTreeSumParallel"/>) with the same bits as one thread.
        /// </summary>
        internal const int FixedTreeSegment = 1 << 16;

        [MethodImpl(HotInline)]
        internal static unsafe double FixedTreeBlock([ReadOnlyOperand] float* data, int length)
        {
#if NET5_0_OR_GREATER
            if (Avx.IsSupported) return FixedTreeBlockAvx(data, length);
#endif
            return FixedTreeBlockScalar(data, length);
        }

        /// <summary>The fixed tree of <see cref="FixedTreeSum(float*, int)"/> in scalar adds, in the same order.</summary>
        internal static unsafe float FixedTreeSumScalar([ReadOnlyOperand] float* data, int length)
        {
            double sum = 0.0;
            if (length <= FixedTreeSegment) return (float)FixedTreeBlockScalar(data, length);
            for (long s = 0; s < length; s += FixedTreeSegment)
                sum += FixedTreeBlockScalar(data + s, (int)Math.Min(FixedTreeSegment, length - s));
            return (float)sum;
        }

        /// <summary>
        /// <see cref="FixedTreeSum(float*, int)"/> with a long row's segments summed in parallel; the same bits at any
        /// thread count, since each segment's sum and their in-order addition are fixed by the length.
        /// </summary>
        internal static unsafe float FixedTreeSumParallel([ReadOnlyOperand] float* data, int length)
        {
            int segments = (int)(((long)length + FixedTreeSegment - 1) / FixedTreeSegment);
            // Read the degree once: a concurrent setter storing 0 would otherwise reach the explicit-cap overload as an
            // invalid cap. The planner still checks the current global degree and runs serially if it dropped.
            int dop = CpuParallelSettings.MaxDegreeOfParallelism;
            if (segments <= 1 || dop <= 1) return FixedTreeSum(data, length);
            var partial = new double[segments];
            var basePtr = (IntPtr)data;
            CpuParallelSettings.ParallelForOrSerial(0, segments, length, s =>
            {
                long start = (long)s * FixedTreeSegment;
                partial[s] = FixedTreeBlock((float*)basePtr + start, (int)Math.Min(FixedTreeSegment, length - start));
            }, dop, deterministicSafe: true);
            double sum = 0.0;
            for (int s = 0; s < segments; s++) sum += partial[s];
            return (float)sum;
        }

        /// <summary>
        /// The double counterpart of the float <see cref="FixedTreeSum(float*, int)"/>, with 4-lane vectors. Full
        /// 16-element blocks go into four accumulators, combined as (A0 + A1) + (A2 + A3). The 4-element chunks
        /// left over go into B. Each vector folds as (v0 + v2) + (v1 + v3). The result is 0 + fold(V) + fold(B),
        /// followed by the remaining elements one by one.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe double FixedTreeSum([ReadOnlyOperand] double* data, int length)
        {
            double sum = FixedTreeDouble(data, length);
            return double.IsNaN(sum) || double.IsInfinity(sum) ? OverflowSafeSum(data, length, sum) : sum;
        }

        [MethodImpl(HotInline)]
        private static unsafe double FixedTreeDouble([ReadOnlyOperand] double* data, int length)
        {
#if NET5_0_OR_GREATER
            if (Avx.IsSupported) return FixedTreeSumAvx(data, length);
#endif
            return FixedTreeSumScalar(data, length);
        }

        /// <summary>
        /// The tree adds like-signed partial sums first, so finite double rows that cancel can overflow to opposite
        /// infinities and give NaN; when every input is finite the row is summed again. (A float row needs none of
        /// this: its double accumulation cannot overflow.) Wider precision is not available, so the row is summed in
        /// index order in two parts that cannot overflow: the values of magnitude at least 2^(s - 1022), scaled exactly
        /// by 2^-s with 2^s at least twice the length and added with compensation, and the smaller values unscaled. Their total is 2^s times the first plus the second, which overflows only if the true sum does.
        /// </summary>
        private static unsafe double OverflowSafeSum([ReadOnlyOperand] double* data, int length, double treeSum)
        {
            int s = 1;
            while ((1L << s) < 2L * length && s < 62) s++;
            double down = 1.0, up = 1.0;
            for (int k = 0; k < s; k++) { down *= 0.5; up *= 2.0; }
            double threshold = up * 2.2250738585072014E-308; // 2^(s - 1022): x * 2^-s stays normal, so exact
            // The scaled values are added with Neumaier's compensation (TwoSum error terms carried in lo), so the low
            // bits that decide the final rounding survive: [Max, 2^970, -2^969] rounds to Max, not +inf.
            double hi = 0, lo = 0, small = 0;
            bool posInf = false, negInf = false;
            for (int i = 0; i < length; i++)
            {
                double v = data[i];
                if (double.IsNaN(v)) return treeSum;
                if (double.IsPositiveInfinity(v)) posInf = true;
                else if (double.IsNegativeInfinity(v)) negInf = true;
                else if (Math.Abs(v) >= threshold)
                {
                    double x = v * down, t = hi + x;
                    lo += Math.Abs(hi) >= Math.Abs(x) ? (hi - t) + x : (x - t) + hi;
                    hi = t;
                }
                else small += v;
            }
            if (posInf || negInf) return posInf && negInf ? double.NaN : posInf ? double.PositiveInfinity : double.NegativeInfinity;
            return (hi + lo) * up + small;
        }

#if NET5_0_OR_GREATER
        [MethodImpl(HotInline)]
        private static unsafe double FixedTreeBlockAvx([ReadOnlyOperand] float* data, int length)
        {
            int i = 0;
            double sum = 0.0;
            if (length >= 256)
            {
                var d0 = Vector256<double>.Zero; var d1 = d0; var d2 = d0; var d3 = d0;
                Vector256<double>* acc = stackalloc Vector256<double>[4]; // only for a group redone in double
                int groups = length & ~255;
                for (; i < groups; i += 256)
                {
                    float* g = data + i;
                    var f0 = Avx.LoadVector256(g); var f1 = Avx.LoadVector256(g + 8);
                    var f2 = Avx.LoadVector256(g + 16); var f3 = Avx.LoadVector256(g + 24);
                    var f4 = Avx.LoadVector256(g + 32); var f5 = Avx.LoadVector256(g + 40);
                    var f6 = Avx.LoadVector256(g + 48); var f7 = Avx.LoadVector256(g + 56);
                    for (int b = 64; b < 256; b += 64)
                    {
                        f0 = Avx.Add(f0, Avx.LoadVector256(g + b)); f1 = Avx.Add(f1, Avx.LoadVector256(g + b + 8));
                        f2 = Avx.Add(f2, Avx.LoadVector256(g + b + 16)); f3 = Avx.Add(f3, Avx.LoadVector256(g + b + 24));
                        f4 = Avx.Add(f4, Avx.LoadVector256(g + b + 32)); f5 = Avx.Add(f5, Avx.LoadVector256(g + b + 40));
                        f6 = Avx.Add(f6, Avx.LoadVector256(g + b + 48)); f7 = Avx.Add(f7, Avx.LoadVector256(g + b + 56));
                    }
                    // A float partial that overflowed (or met an infinity or NaN) is not widened: the group is redone in
                    // double from its inputs, the same adds at double width, so finite inputs that cancel stay finite.
                    var bad = Avx.Or(Avx.Or(Avx.Or(Avx.Subtract(f0, f0), Avx.Subtract(f1, f1)),
                                            Avx.Or(Avx.Subtract(f2, f2), Avx.Subtract(f3, f3))),
                                     Avx.Or(Avx.Or(Avx.Subtract(f4, f4), Avx.Subtract(f5, f5)),
                                            Avx.Or(Avx.Subtract(f6, f6), Avx.Subtract(f7, f7))));
                    if (Avx.MoveMask(Avx.Compare(bad, bad, FloatComparisonMode.UnorderedNonSignaling)) != 0)
                    {
                        acc[0] = d0; acc[1] = d1; acc[2] = d2; acc[3] = d3;
                        AddGroupInDouble(g, acc);
                        d0 = acc[0]; d1 = acc[1]; d2 = acc[2]; d3 = acc[3];
                        continue;
                    }
                    // F_u starts at zero, so loading block 0 is the same as 0 + block 0. Widen: half h of F_u -> D[(2u+h)%4].
                    d0 = Avx.Add(d0, Avx.ConvertToVector256Double(f0.GetLower()));
                    d1 = Avx.Add(d1, Avx.ConvertToVector256Double(f0.GetUpper()));
                    d2 = Avx.Add(d2, Avx.ConvertToVector256Double(f1.GetLower()));
                    d3 = Avx.Add(d3, Avx.ConvertToVector256Double(f1.GetUpper()));
                    d0 = Avx.Add(d0, Avx.ConvertToVector256Double(f2.GetLower()));
                    d1 = Avx.Add(d1, Avx.ConvertToVector256Double(f2.GetUpper()));
                    d2 = Avx.Add(d2, Avx.ConvertToVector256Double(f3.GetLower()));
                    d3 = Avx.Add(d3, Avx.ConvertToVector256Double(f3.GetUpper()));
                    d0 = Avx.Add(d0, Avx.ConvertToVector256Double(f4.GetLower()));
                    d1 = Avx.Add(d1, Avx.ConvertToVector256Double(f4.GetUpper()));
                    d2 = Avx.Add(d2, Avx.ConvertToVector256Double(f5.GetLower()));
                    d3 = Avx.Add(d3, Avx.ConvertToVector256Double(f5.GetUpper()));
                    d0 = Avx.Add(d0, Avx.ConvertToVector256Double(f6.GetLower()));
                    d1 = Avx.Add(d1, Avx.ConvertToVector256Double(f6.GetUpper()));
                    d2 = Avx.Add(d2, Avx.ConvertToVector256Double(f7.GetLower()));
                    d3 = Avx.Add(d3, Avx.ConvertToVector256Double(f7.GetUpper()));
                }
                sum += FoldFixedTree(Avx.Add(Avx.Add(d0, d1), Avx.Add(d2, d3)));
            }
            if (length - i >= 4)
            {
                var b = Vector256<double>.Zero;
                int chunks = i + ((length - i) & ~3);
                for (; i < chunks; i += 4) b = Avx.Add(b, Avx.ConvertToVector256Double(Sse.LoadVector128(data + i)));
                sum += FoldFixedTree(b);
            }
            for (; i < length; i++) sum += data[i];
            return sum;
        }

        /// <summary>
        /// A 256-element group whose float partials are not finite, redone in double: each partial's four values
        /// widened and added in the same order (block 0, then 1, 2, 3), then added to D[(2u + h) mod 4] in increasing u
        /// then h, as the float path does. Genuine infinities and NaNs still propagate.
        /// </summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static unsafe void AddGroupInDouble([ReadOnlyOperand] float* g, Vector256<double>* acc)
        {
            for (int u = 0; u < 8; u++)
                for (int h = 0; h < 2; h++)
                {
                    int o = 8 * u + 4 * h;
                    var w = Avx.ConvertToVector256Double(Sse.LoadVector128(g + o));
                    for (int b = 64; b < 256; b += 64) w = Avx.Add(w, Avx.ConvertToVector256Double(Sse.LoadVector128(g + b + o)));
                    int k = (2 * u + h) & 3;
                    acc[k] = Avx.Add(acc[k], w);
                }
        }

        [MethodImpl(HotInline)]
        private static unsafe double FixedTreeSumAvx([ReadOnlyOperand] double* data, int length)
        {
            int i = 0;
            double sum = 0.0;
            if (length >= 16)
            {
                var a0 = Vector256<double>.Zero; var a1 = a0; var a2 = a0; var a3 = a0;
                int blocks = length & ~15;
                for (; i < blocks; i += 16)
                {
                    a0 = Avx.Add(a0, Avx.LoadVector256(data + i));
                    a1 = Avx.Add(a1, Avx.LoadVector256(data + i + 4));
                    a2 = Avx.Add(a2, Avx.LoadVector256(data + i + 8));
                    a3 = Avx.Add(a3, Avx.LoadVector256(data + i + 12));
                }
                sum += FoldFixedTree(Avx.Add(Avx.Add(a0, a1), Avx.Add(a2, a3)));
            }
            if (length - i >= 4)
            {
                var b = Vector256<double>.Zero;
                int chunks = i + ((length - i) & ~3);
                for (; i < chunks; i += 4) b = Avx.Add(b, Avx.LoadVector256(data + i));
                sum += FoldFixedTree(b);
            }
            for (; i < length; i++) sum += data[i];
            return sum;
        }

        [MethodImpl(HotInline)]
        private static double FoldFixedTree(Vector256<double> v)
        {
            var w = Sse2.Add(v.GetLower(), v.GetUpper()); // w_j = v_j + v_(j+2)
            return w.GetElement(0) + w.GetElement(1);
        }
#endif

        /// <summary>One segment of the float tree in scalar adds, in the same order as <see cref="FixedTreeBlockAvx"/>.</summary>
        private static unsafe double FixedTreeBlockScalar([ReadOnlyOperand] float* data, int length)
        {
            int i = 0;
            double sum = 0.0;
            double* v = stackalloc double[4];
            if (length >= 256)
            {
                float* f = stackalloc float[64];
                double* d = stackalloc double[16]; // D[k] lane l at d[4k + l]
                for (int k = 0; k < 16; k++) d[k] = 0.0;
                int groups = length & ~255;
                for (; i < groups; i += 256)
                {
                    for (int k = 0; k < 64; k++) f[k] = data[i + k];
                    for (int b = 64; b < 256; b += 64)
                        for (int k = 0; k < 64; k++) f[k] += data[i + b + k];
                    AddGroupScalar(data + i, f, d);
                }
                for (int l = 0; l < 4; l++) v[l] = (d[l] + d[4 + l]) + (d[8 + l] + d[12 + l]);
                sum += (v[0] + v[2]) + (v[1] + v[3]);
            }
            if (length - i >= 4)
            {
                for (int l = 0; l < 4; l++) v[l] = 0.0;
                int chunks = i + ((length - i) & ~3);
                for (; i < chunks; i += 4)
                    for (int l = 0; l < 4; l++) v[l] += data[i + l];
                sum += (v[0] + v[2]) + (v[1] + v[3]);
            }
            for (; i < length; i++) sum += data[i];
            return sum;
        }

        /// <summary>
        /// Adds one 256-element group's float partials <paramref name="f"/> to the double accumulators
        /// <paramref name="d"/> (D[k] lane l at d[4k + l]) as the AVX path does: half h of F_u to D[(2u + h) mod 4]. If
        /// any partial is not finite, the group is redone in double from its inputs <paramref name="g"/> in the same order.
        /// </summary>
        private static unsafe void AddGroupScalar([ReadOnlyOperand] float* g, float* f, double* d)
        {
            bool finite = true;
            for (int k = 0; k < 64; k++) finite &= !float.IsNaN(f[k] - f[k]);
            for (int u = 0; u < 8; u++)
                for (int h = 0; h < 2; h++)
                {
                    int dk = ((2 * u + h) & 3) * 4;
                    for (int l = 0; l < 4; l++)
                        d[dk + l] += finite ? f[8 * u + 4 * h + l] : GroupLaneInDouble(g, 8 * u + 4 * h + l);
                }
        }

        private static unsafe double GroupLaneInDouble([ReadOnlyOperand] float* g, int o)
        {
            double w = g[o];
            for (int b = 64; b < 256; b += 64) w += g[b + o];
            return w;
        }

        /// <summary>The fixed tree of <see cref="FixedTreeSum(double*, int)"/> in scalar adds, in the same order.</summary>
        internal static unsafe double FixedTreeSumScalar([ReadOnlyOperand] double* data, int length)
        {
            int i = 0;
            double sum = 0.0;
            double* v = stackalloc double[4];
            if (length >= 16)
            {
                double* a = stackalloc double[16];
                for (int k = 0; k < 16; k++) a[k] = 0.0;
                int blocks = length & ~15;
                for (; i < blocks; i += 16)
                    for (int k = 0; k < 16; k++) a[k] += data[i + k];
                for (int l = 0; l < 4; l++)
                    v[l] = (a[l] + a[4 + l]) + (a[8 + l] + a[12 + l]);
                sum += (v[0] + v[2]) + (v[1] + v[3]);
            }
            if (length - i >= 4)
            {
                for (int l = 0; l < 4; l++) v[l] = 0.0;
                int chunks = i + ((length - i) & ~3);
                for (; i < chunks; i += 4)
                    for (int l = 0; l < 4; l++) v[l] += data[i + l];
                sum += (v[0] + v[2]) + (v[1] + v[3]);
            }
            for (; i < length; i++) sum += data[i];
            return sum;
        }

        /// <summary>
        /// The first NaN in a row, bit for bit. A SIMD scan only learns that the row holds a NaN; returning
        /// float.NaN there replaced the input's sign and payload with the canonical NaN, whereas NumPy, PyTorch
        /// and the device kernels return the first NaN itself. Called only once a NaN is known to be present.
        /// </summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static unsafe float FirstNaN([ReadOnlyOperand] float* src, int length)
        {
            for (int i = 0; i < length; i++)
                if (float.IsNaN(src[i])) return src[i];
            return float.NaN;
        }

        /// <summary>The first NaN in a row, bit for bit (see the float overload).</summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static unsafe double FirstNaN([ReadOnlyOperand] double* src, int length)
        {
            for (int i = 0; i < length; i++)
                if (double.IsNaN(src[i])) return src[i];
            return double.NaN;
        }

        /// <summary>
        /// NaN-propagating SIMD row maximum for float. Matches scalar ReduceMax semantics:
        /// returns -Infinity for empty/all -Infinity rows, and NaN if any element is NaN.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe float MaxRowFloatUnsafe([ReadOnlyOperand] float* src, int length)
        {
            int i = 0;
            float maxVal = float.NegativeInfinity;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 32)
            {
                var vmax0 = Vector256.Create(float.NegativeInfinity);
                var vmax1 = vmax0;
                var vmax2 = vmax0;
                var vmax3 = vmax0;
                var vnan = Vector256<float>.Zero;
                int simdLen = length & ~31;
                for (; i < simdLen; i += 32)
                {
                    var v0 = Avx.LoadVector256(src + i);
                    var v1 = Avx.LoadVector256(src + i + 8);
                    var v2 = Avx.LoadVector256(src + i + 16);
                    var v3 = Avx.LoadVector256(src + i + 24);
                    vmax0 = Avx.Max(vmax0, v0);
                    vmax1 = Avx.Max(vmax1, v1);
                    vmax2 = Avx.Max(vmax2, v2);
                    vmax3 = Avx.Max(vmax3, v3);
                    var n01 = Avx.Or(
                        Avx.Compare(v0, v0, FloatComparisonMode.UnorderedNonSignaling),
                        Avx.Compare(v1, v1, FloatComparisonMode.UnorderedNonSignaling));
                    var n23 = Avx.Or(
                        Avx.Compare(v2, v2, FloatComparisonMode.UnorderedNonSignaling),
                        Avx.Compare(v3, v3, FloatComparisonMode.UnorderedNonSignaling));
                    vnan = Avx.Or(vnan, Avx.Or(n01, n23));
                }
                if (Avx.MoveMask(vnan) != 0)
                    return FirstNaN(src, length);
                vmax0 = Avx.Max(Avx.Max(vmax0, vmax1), Avx.Max(vmax2, vmax3));
                maxVal = HorizontalMax(vmax0);
            }
            if (Avx.IsSupported && length - i >= 8)
            {
                var vmax = Vector256.Create(maxVal);
                var vnan = Vector256<float>.Zero;
                int simdLen = i + ((length - i) & ~7);
                for (; i < simdLen; i += 8)
                {
                    var v = Avx.LoadVector256(src + i);
                    vmax = Avx.Max(vmax, v);
                    vnan = Avx.Or(vnan, Avx.Compare(v, v, FloatComparisonMode.UnorderedNonSignaling));
                }
                if (Avx.MoveMask(vnan) != 0)
                    return FirstNaN(src, length);
                maxVal = HorizontalMax(vmax);
            }
#endif
            for (; i < length; i++)
            {
                float v = src[i];
                if (v > maxVal || (float.IsNaN(v) && !float.IsNaN(maxVal)))
                    maxVal = v;
            }
            // Max does not order -0 and +0, so the vector lanes may keep either. The scalar contract keeps the first of
            // equal maxima, so a zero maximum takes the bits of the row's first zero. (|x| < float.Epsilon holds only for ±0.)
            if (Math.Abs(maxVal) < float.Epsilon)
            {
                for (int z = 0; z < length; z++)
                    if (Math.Abs(src[z]) < float.Epsilon) return src[z];
            }
            return maxVal;
        }

        /// <summary>
        /// NaN-propagating SIMD row maximum + first-occurrence absolute index for float.
        /// Matches scalar ReduceMax semantics exactly: -1 if all -Infinity, first NaN index on NaN,
        /// and first index on ties.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe float MaxRowWithIndexFloatUnsafe([ReadOnlyOperand] float* src, int length, int baseOffset, out int maxIdx)
        {
            float maxVal = MaxRowFloatUnsafe(src, length);
            if (float.IsNaN(maxVal))
            {
                for (int i = 0; i < length; i++)
                {
                    if (float.IsNaN(src[i]))
                    {
                        maxIdx = baseOffset + i;
                        return src[i];
                    }
                }
                maxIdx = -1;
                return float.NaN;
            }
            if (float.IsNegativeInfinity(maxVal))
            {
                maxIdx = -1;
                return float.NegativeInfinity;
            }

            int idx = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 8)
            {
                var vMax = Vector256.Create(maxVal);
                int simdLen = length & ~7;
                for (; idx < simdLen; idx += 8)
                {
                    var cmp = Avx.Compare(Avx.LoadVector256(src + idx), vMax, FloatComparisonMode.OrderedEqualNonSignaling);
                    int mask = Avx.MoveMask(cmp);
                    if (mask != 0)
                    {
                        maxIdx = baseOffset + idx + System.Numerics.BitOperations.TrailingZeroCount((uint)mask);
                        return src[maxIdx - baseOffset];
                    }
                }
            }
#endif
            for (; idx < length; idx++)
            {
                if (src[idx] == maxVal)
                {
                    maxIdx = baseOffset + idx;
                    return src[idx];
                }
            }
            maxIdx = -1;
            return maxVal;
        }

        /// <summary>
        /// NaN-propagating SIMD row maximum for double.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe double MaxRowDoubleUnsafe([ReadOnlyOperand] double* src, int length)
        {
            int i = 0;
            double maxVal = double.NegativeInfinity;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 16)
            {
                var vmax0 = Vector256.Create(double.NegativeInfinity);
                var vmax1 = vmax0;
                var vmax2 = vmax0;
                var vmax3 = vmax0;
                var vnan = Vector256<double>.Zero;
                int simdLen = length & ~15;
                for (; i < simdLen; i += 16)
                {
                    var v0 = Avx.LoadVector256(src + i);
                    var v1 = Avx.LoadVector256(src + i + 4);
                    var v2 = Avx.LoadVector256(src + i + 8);
                    var v3 = Avx.LoadVector256(src + i + 12);
                    vmax0 = Avx.Max(vmax0, v0);
                    vmax1 = Avx.Max(vmax1, v1);
                    vmax2 = Avx.Max(vmax2, v2);
                    vmax3 = Avx.Max(vmax3, v3);
                    var n01 = Avx.Or(
                        Avx.Compare(v0, v0, FloatComparisonMode.UnorderedNonSignaling),
                        Avx.Compare(v1, v1, FloatComparisonMode.UnorderedNonSignaling));
                    var n23 = Avx.Or(
                        Avx.Compare(v2, v2, FloatComparisonMode.UnorderedNonSignaling),
                        Avx.Compare(v3, v3, FloatComparisonMode.UnorderedNonSignaling));
                    vnan = Avx.Or(vnan, Avx.Or(n01, n23));
                }
                if (Avx.MoveMask(vnan) != 0)
                    return FirstNaN(src, length);
                vmax0 = Avx.Max(Avx.Max(vmax0, vmax1), Avx.Max(vmax2, vmax3));
                var pair = Sse2.Max(vmax0.GetLower(), vmax0.GetUpper());
                maxVal = Math.Max(pair.GetElement(0), pair.GetElement(1));
            }
            if (Avx.IsSupported && length - i >= 4)
            {
                var vmax = Vector256.Create(maxVal);
                var vnan = Vector256<double>.Zero;
                int simdLen = i + ((length - i) & ~3);
                for (; i < simdLen; i += 4)
                {
                    var v = Avx.LoadVector256(src + i);
                    vmax = Avx.Max(vmax, v);
                    vnan = Avx.Or(vnan, Avx.Compare(v, v, FloatComparisonMode.UnorderedNonSignaling));
                }
                if (Avx.MoveMask(vnan) != 0)
                    return FirstNaN(src, length);
                var pair = Sse2.Max(vmax.GetLower(), vmax.GetUpper());
                maxVal = Math.Max(pair.GetElement(0), pair.GetElement(1));
            }
#endif
            for (; i < length; i++)
            {
                double v = src[i];
                if (v > maxVal || (double.IsNaN(v) && !double.IsNaN(maxVal)))
                    maxVal = v;
            }
            // Max does not order -0 and +0, so the vector lanes may keep either. The scalar contract keeps the first of
            // equal maxima, so a zero maximum takes the bits of the row's first zero. (|x| < double.Epsilon holds only for ±0.)
            if (Math.Abs(maxVal) < double.Epsilon)
            {
                for (int z = 0; z < length; z++)
                    if (Math.Abs(src[z]) < double.Epsilon) return src[z];
            }
            return maxVal;
        }

        /// <summary>
        /// NaN-propagating SIMD row maximum + first-occurrence absolute index for double.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe double MaxRowWithIndexDoubleUnsafe([ReadOnlyOperand] double* src, int length, int baseOffset, out int maxIdx)
        {
            double maxVal = MaxRowDoubleUnsafe(src, length);
            if (double.IsNaN(maxVal))
            {
                for (int i = 0; i < length; i++)
                {
                    if (double.IsNaN(src[i]))
                    {
                        maxIdx = baseOffset + i;
                        return src[i];
                    }
                }
                maxIdx = -1;
                return double.NaN;
            }
            if (double.IsNegativeInfinity(maxVal))
            {
                maxIdx = -1;
                return double.NegativeInfinity;
            }

            int idx = 0;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && length >= 4)
            {
                var vMax = Vector256.Create(maxVal);
                int simdLen = length & ~3;
                for (; idx < simdLen; idx += 4)
                {
                    var cmp = Avx.Compare(Avx.LoadVector256(src + idx), vMax, FloatComparisonMode.OrderedEqualNonSignaling);
                    int mask = Avx.MoveMask(cmp);
                    if (mask != 0)
                    {
                        maxIdx = baseOffset + idx + System.Numerics.BitOperations.TrailingZeroCount((uint)mask);
                        return src[maxIdx - baseOffset];
                    }
                }
            }
#endif
            for (; idx < length; idx++)
            {
                if (src[idx] == maxVal)
                {
                    maxIdx = baseOffset + idx;
                    return src[idx];
                }
            }
            maxIdx = -1;
            return maxVal;
        }

        /// <summary>
        /// Zero-allocation SIMD log-sum-exp for a float logit row with FP64 sum accumulation
        /// (prevents float32 ULP drift on large-vocabulary rows).
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe double CrossEntropyLogSumExpFloat([ReadOnlyOperand] float* logits, int length)
        {
            float maxVal = MaxRowFloatUnsafe(logits, length);
            double sumExp = 0.0;
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 16)
            {
                var vMax = Vector256.Create(maxVal);
                var acc0 = Vector256<double>.Zero;
                var acc1 = Vector256<double>.Zero;
                int simdLen = length & ~7;
                for (; i < simdLen; i += 8)
                {
                    var e = FastExp256(Avx.Subtract(Avx.LoadVector256(logits + i), vMax));
                    acc0 = Avx.Add(acc0, Avx.ConvertToVector256Double(e.GetLower()));
                    acc1 = Avx.Add(acc1, Avx.ConvertToVector256Double(e.GetUpper()));
                }
                var acc = Avx.Add(acc0, acc1);
                var pair = Sse2.Add(acc.GetLower(), acc.GetUpper());
                sumExp = pair.GetElement(0) + pair.GetElement(1);
            }
#endif
            for (; i < length; i++)
            {
                sumExp += Math.Exp((double)logits[i] - maxVal);
            }
            return maxVal + Math.Log(sumExp);
        }

        /// <summary>
        /// Zero-allocation SIMD log-sum-exp for a double logit row.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe double CrossEntropyLogSumExpDouble([ReadOnlyOperand] double* logits, int length)
        {
            double maxVal = MaxRowDoubleUnsafe(logits, length);
            double sumExp = 0.0;
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 16)
            {
                var vMax = Vector256.Create(maxVal);
                var acc0 = Vector256<double>.Zero;
                var acc1 = Vector256<double>.Zero;
                var acc2 = Vector256<double>.Zero;
                var acc3 = Vector256<double>.Zero;
                int simdLen = length & ~15;
                for (; i < simdLen; i += 16)
                {
                    acc0 = Avx.Add(acc0, FastExpDouble256(Avx.Subtract(Avx.LoadVector256(logits + i), vMax)));
                    acc1 = Avx.Add(acc1, FastExpDouble256(Avx.Subtract(Avx.LoadVector256(logits + i + 4), vMax)));
                    acc2 = Avx.Add(acc2, FastExpDouble256(Avx.Subtract(Avx.LoadVector256(logits + i + 8), vMax)));
                    acc3 = Avx.Add(acc3, FastExpDouble256(Avx.Subtract(Avx.LoadVector256(logits + i + 12), vMax)));
                }
                var acc = Avx.Add(Avx.Add(acc0, acc1), Avx.Add(acc2, acc3));
                var pair = Sse2.Add(acc.GetLower(), acc.GetUpper());
                sumExp = pair.GetElement(0) + pair.GetElement(1);
            }
            if (Avx2.IsSupported && Fma.IsSupported && length - i >= 4)
            {
                var vMax = Vector256.Create(maxVal);
                var acc = Vector256<double>.Zero;
                int simdLen = i + ((length - i) & ~3);
                for (; i < simdLen; i += 4)
                {
                    acc = Avx.Add(acc, FastExpDouble256(Avx.Subtract(Avx.LoadVector256(logits + i), vMax)));
                }
                var pair = Sse2.Add(acc.GetLower(), acc.GetUpper());
                sumExp += pair.GetElement(0) + pair.GetElement(1);
            }
#endif
            for (; i < length; i++)
            {
                sumExp += Math.Exp(logits[i] - maxVal);
            }
            return maxVal + Math.Log(sumExp);
        }

        /// <summary>
        /// Zero-allocation SIMD cross-entropy backward for a single contiguous float row.
        /// Stages unnormalized exp(logits - max) directly in <paramref name="grad"/>, eliminating
        /// per-row temporary buffer allocations.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe void CrossEntropyBackwardRowFloat(
            [ReadOnlyOperand] float* logits,
            [ReadOnlyOperand] float* targets,
            float* grad,
            int length,
            int sparseTarget,
            bool sparse,
            double scale)
        {
            float maxVal = MaxRowFloatUnsafe(logits, length);
            double sumExp = ExpShiftedSumUnsafe(logits, grad, maxVal, length);
            double invSumScaleD = scale / sumExp;
            float invSumScale = (float)invSumScaleD;

            int i = 0;
            if (sparse)
            {
                double targetExp = grad[sparseTarget];
#if NET5_0_OR_GREATER
                if (Avx.IsSupported && length >= 32)
                {
                    var vScale = Vector256.Create(invSumScale);
                    int simdLen = length & ~31;
                    for (; i < simdLen; i += 32)
                    {
                        Avx.Store(grad + i, Avx.Multiply(Avx.LoadVector256(grad + i), vScale));
                        Avx.Store(grad + i + 8, Avx.Multiply(Avx.LoadVector256(grad + i + 8), vScale));
                        Avx.Store(grad + i + 16, Avx.Multiply(Avx.LoadVector256(grad + i + 16), vScale));
                        Avx.Store(grad + i + 24, Avx.Multiply(Avx.LoadVector256(grad + i + 24), vScale));
                    }
                }
                if (Avx.IsSupported && length - i >= 8)
                {
                    var vScale = Vector256.Create(invSumScale);
                    int simdLen = i + ((length - i) & ~7);
                    for (; i < simdLen; i += 8)
                    {
                        Avx.Store(grad + i, Avx.Multiply(Avx.LoadVector256(grad + i), vScale));
                    }
                }
#endif
                for (; i < length; i++)
                    grad[i] = (float)(grad[i] * invSumScaleD);
                // Perform normalization and target subtraction in double precision to avoid FP32
                // cancellation on confident logits (e.g. [0, -20]).
                grad[sparseTarget] = (float)((targetExp / sumExp - 1.0) * scale);
            }
            else
            {
#if NET5_0_OR_GREATER
                if (Avx2.IsSupported && length >= 8)
                {
                    var vInvScale = Vector256.Create(invSumScale);
                    var vZero = Vector256<float>.Zero;
                    int simdLen = length & ~7;
                    for (; i < simdLen; i += 8)
                    {
                        var t = Avx.LoadVector256(targets + i);
                        if (Avx.MoveMask(Avx.Compare(t, vZero, FloatComparisonMode.UnorderedNotEqualNonSignaling)) == 0)
                        {
                            Avx.Store(grad + i, Avx.Multiply(Avx.LoadVector256(grad + i), vInvScale));
                        }
                        else
                        {
                            for (int k = 0; k < 8; k++)
                                grad[i + k] = (float)(((double)grad[i + k] / sumExp - targets[i + k]) * scale);
                        }
                    }
                }
#endif
                for (; i < length; i++)
                    grad[i] = (float)(((double)grad[i] / sumExp - targets[i]) * scale);
            }
        }

        /// <summary>
        /// Zero-allocation SIMD cross-entropy backward for a single contiguous double row.
        /// </summary>
        [MethodImpl(HotInline)]
        internal static unsafe void CrossEntropyBackwardRowDouble(
            [ReadOnlyOperand] double* logits,
            [ReadOnlyOperand] double* targets,
            double* grad,
            int length,
            int sparseTarget,
            bool sparse,
            double scale)
        {
            double maxVal = MaxRowDoubleUnsafe(logits, length);
            double sumExp = 0.0;
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported && Fma.IsSupported && length >= 16)
            {
                var vMax = Vector256.Create(maxVal);
                var acc0 = Vector256<double>.Zero;
                var acc1 = Vector256<double>.Zero;
                var acc2 = Vector256<double>.Zero;
                var acc3 = Vector256<double>.Zero;
                int simdLen = length & ~15;
                for (; i < simdLen; i += 16)
                {
                    var e0 = FastExpDouble256(Avx.Subtract(Avx.LoadVector256(logits + i), vMax));
                    var e1 = FastExpDouble256(Avx.Subtract(Avx.LoadVector256(logits + i + 4), vMax));
                    var e2 = FastExpDouble256(Avx.Subtract(Avx.LoadVector256(logits + i + 8), vMax));
                    var e3 = FastExpDouble256(Avx.Subtract(Avx.LoadVector256(logits + i + 12), vMax));
                    Avx.Store(grad + i, e0);
                    Avx.Store(grad + i + 4, e1);
                    Avx.Store(grad + i + 8, e2);
                    Avx.Store(grad + i + 12, e3);
                    acc0 = Avx.Add(acc0, e0);
                    acc1 = Avx.Add(acc1, e1);
                    acc2 = Avx.Add(acc2, e2);
                    acc3 = Avx.Add(acc3, e3);
                }
                var acc = Avx.Add(Avx.Add(acc0, acc1), Avx.Add(acc2, acc3));
                var pair = Sse2.Add(acc.GetLower(), acc.GetUpper());
                sumExp = pair.GetElement(0) + pair.GetElement(1);
            }
            if (Avx2.IsSupported && Fma.IsSupported && length - i >= 4)
            {
                var vMax = Vector256.Create(maxVal);
                var acc = Vector256<double>.Zero;
                int simdLen = i + ((length - i) & ~3);
                for (; i < simdLen; i += 4)
                {
                    var e0 = FastExpDouble256(Avx.Subtract(Avx.LoadVector256(logits + i), vMax));
                    Avx.Store(grad + i, e0);
                    acc = Avx.Add(acc, e0);
                }
                var pair = Sse2.Add(acc.GetLower(), acc.GetUpper());
                sumExp += pair.GetElement(0) + pair.GetElement(1);
            }
#endif
            for (; i < length; i++)
            {
                double e = Math.Exp(logits[i] - maxVal);
                grad[i] = e;
                sumExp += e;
            }

            double invSumScale = scale / sumExp;
            i = 0;
            if (sparse)
            {
#if NET5_0_OR_GREATER
                if (Avx.IsSupported && length >= 16)
                {
                    var vScale = Vector256.Create(invSumScale);
                    int simdLen = length & ~15;
                    for (; i < simdLen; i += 16)
                    {
                        Avx.Store(grad + i, Avx.Multiply(Avx.LoadVector256(grad + i), vScale));
                        Avx.Store(grad + i + 4, Avx.Multiply(Avx.LoadVector256(grad + i + 4), vScale));
                        Avx.Store(grad + i + 8, Avx.Multiply(Avx.LoadVector256(grad + i + 8), vScale));
                        Avx.Store(grad + i + 12, Avx.Multiply(Avx.LoadVector256(grad + i + 12), vScale));
                    }
                }
                if (Avx.IsSupported && length - i >= 4)
                {
                    var vScale = Vector256.Create(invSumScale);
                    int simdLen = i + ((length - i) & ~3);
                    for (; i < simdLen; i += 4)
                    {
                        Avx.Store(grad + i, Avx.Multiply(Avx.LoadVector256(grad + i), vScale));
                    }
                }
#endif
                for (; i < length; i++)
                    grad[i] *= invSumScale;
                grad[sparseTarget] -= scale;
            }
            else
            {
#if NET5_0_OR_GREATER
                if (Avx2.IsSupported && Fma.IsSupported && length >= 16)
                {
                    var vInvScale = Vector256.Create(invSumScale);
                    var vNegScale = Vector256.Create(-scale);
                    int simdLen = length & ~15;
                    for (; i < simdLen; i += 16)
                    {
                        var g0 = Avx.Multiply(Avx.LoadVector256(grad + i), vInvScale);
                        var g1 = Avx.Multiply(Avx.LoadVector256(grad + i + 4), vInvScale);
                        var g2 = Avx.Multiply(Avx.LoadVector256(grad + i + 8), vInvScale);
                        var g3 = Avx.Multiply(Avx.LoadVector256(grad + i + 12), vInvScale);
                        Avx.Store(grad + i, Fma.MultiplyAdd(Avx.LoadVector256(targets + i), vNegScale, g0));
                        Avx.Store(grad + i + 4, Fma.MultiplyAdd(Avx.LoadVector256(targets + i + 4), vNegScale, g1));
                        Avx.Store(grad + i + 8, Fma.MultiplyAdd(Avx.LoadVector256(targets + i + 8), vNegScale, g2));
                        Avx.Store(grad + i + 12, Fma.MultiplyAdd(Avx.LoadVector256(targets + i + 12), vNegScale, g3));
                    }
                }
                if (Avx2.IsSupported && Fma.IsSupported && length - i >= 4)
                {
                    var vInvScale = Vector256.Create(invSumScale);
                    var vNegScale = Vector256.Create(-scale);
                    int simdLen = i + ((length - i) & ~3);
                    for (; i < simdLen; i += 4)
                    {
                        var g0 = Avx.Multiply(Avx.LoadVector256(grad + i), vInvScale);
                        Avx.Store(grad + i, Fma.MultiplyAdd(Avx.LoadVector256(targets + i), vNegScale, g0));
                    }
                }
#endif
                for (; i < length; i++)
                    grad[i] = grad[i] * invSumScale - targets[i] * scale;
            }
        }

    #endregion
    }
}
