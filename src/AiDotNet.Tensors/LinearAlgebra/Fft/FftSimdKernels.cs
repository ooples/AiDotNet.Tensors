// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Vectorized radix-2 butterfly stages for the iterative Cooley-Tukey FFT,
// specialized per SIMD width. Each stage handles N/2 butterflies; we batch
// the inner `k` loop into SIMD groups of (vector-width / sizeof(double))
// butterflies at a time, pre-computing lane-0..V-1 twiddles and advancing
// `w` by V steps per iteration via a single complex multiply.
//
// Lane widths (doubles per vector):
//     Vector512  →  8 butterflies per iter (true AVX-512, NET 8+)
//     Vector256  →  4 butterflies per iter (AVX / AVX2)
//     Vector128  →  2 butterflies per iter (SSE2 baseline)
//
// The dispatcher TryRadix2Stage picks the widest applicable path based on
// `half = stageSize / 2` (vector width must not exceed `half`) and the
// runtime's ISA probes. Stages with half < 2 fall through to scalar.

#if NET7_0_OR_GREATER
using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace AiDotNet.Tensors.LinearAlgebra.Fft;

internal static class FftSimdKernels
{
#if NET8_0_OR_GREATER
    internal static bool Avx512Supported => Avx512F.IsSupported;
#else
    internal static bool Avx512Supported => false;
#endif
    internal static bool Avx2Supported => Avx2.IsSupported;
    internal static bool Sse2Supported => Sse2.IsSupported;

#if NET8_0_OR_GREATER
    /// <summary>
    /// AVX-512 radix-2 stage: 8 complex butterflies per vectorized inner
    /// iteration (Vector512 of doubles). Requires <c>half ≥ 8</c>.
    /// </summary>
    internal static unsafe void Radix2StageVector512(
        double* buf, int n, int stageSize, bool inverse)
    {
        int half = stageSize >> 1;
        double sign = inverse ? 1.0 : -1.0;
        double theta = sign * 2.0 * Math.PI / stageSize;

        // Lane twiddles for k = 0..7 and the step-by-8 advance factor.
        var wRe = Vector512.Create(
            Math.Cos(0 * theta), Math.Cos(1 * theta), Math.Cos(2 * theta), Math.Cos(3 * theta),
            Math.Cos(4 * theta), Math.Cos(5 * theta), Math.Cos(6 * theta), Math.Cos(7 * theta));
        var wIm = Vector512.Create(
            Math.Sin(0 * theta), Math.Sin(1 * theta), Math.Sin(2 * theta), Math.Sin(3 * theta),
            Math.Sin(4 * theta), Math.Sin(5 * theta), Math.Sin(6 * theta), Math.Sin(7 * theta));
        var step8Re = Vector512.Create(Math.Cos(8.0 * theta));
        var step8Im = Vector512.Create(Math.Sin(8.0 * theta));

        // Stack scratch for deinterleave/interleave and twiddle tail
        // (hoisted out of every loop to satisfy CA2014).
        double* evenReArr = stackalloc double[8];
        double* evenImArr = stackalloc double[8];
        double* oddReArr = stackalloc double[8];
        double* oddImArr = stackalloc double[8];
        double* resEvenRe = stackalloc double[8];
        double* resEvenIm = stackalloc double[8];
        double* resOddRe = stackalloc double[8];
        double* resOddIm = stackalloc double[8];
        double* wReTail = stackalloc double[8];
        double* wImTail = stackalloc double[8];

        for (int start = 0; start < n; start += stageSize)
        {
            var curWRe = wRe;
            var curWIm = wIm;
            int k = 0;
            for (; k + 8 <= half; k += 8)
            {
                int evenBase = 2 * (start + k);
                int oddBase = 2 * (start + k + half);

                for (int lane = 0; lane < 8; lane++)
                {
                    evenReArr[lane] = buf[evenBase + 2 * lane];
                    evenImArr[lane] = buf[evenBase + 2 * lane + 1];
                    oddReArr[lane] = buf[oddBase + 2 * lane];
                    oddImArr[lane] = buf[oddBase + 2 * lane + 1];
                }
                var evenRe = Vector512.Load(evenReArr);
                var evenIm = Vector512.Load(evenImArr);
                var oddRe = Vector512.Load(oddReArr);
                var oddIm = Vector512.Load(oddImArr);

                // t = w * odd
                var tRe = Avx512F.Subtract(Avx512F.Multiply(curWRe, oddRe), Avx512F.Multiply(curWIm, oddIm));
                var tIm = Avx512F.Add(Avx512F.Multiply(curWRe, oddIm), Avx512F.Multiply(curWIm, oddRe));

                var newEvenRe = Avx512F.Add(evenRe, tRe);
                var newEvenIm = Avx512F.Add(evenIm, tIm);
                var newOddRe = Avx512F.Subtract(evenRe, tRe);
                var newOddIm = Avx512F.Subtract(evenIm, tIm);

                newEvenRe.Store(resEvenRe);
                newEvenIm.Store(resEvenIm);
                newOddRe.Store(resOddRe);
                newOddIm.Store(resOddIm);
                for (int lane = 0; lane < 8; lane++)
                {
                    buf[evenBase + 2 * lane] = resEvenRe[lane];
                    buf[evenBase + 2 * lane + 1] = resEvenIm[lane];
                    buf[oddBase + 2 * lane] = resOddRe[lane];
                    buf[oddBase + 2 * lane + 1] = resOddIm[lane];
                }

                // w ← w * step⁸
                var nwRe = Avx512F.Subtract(Avx512F.Multiply(curWRe, step8Re), Avx512F.Multiply(curWIm, step8Im));
                var nwIm = Avx512F.Add(Avx512F.Multiply(curWRe, step8Im), Avx512F.Multiply(curWIm, step8Re));
                curWRe = nwRe;
                curWIm = nwIm;
            }

            // Scalar tail.
            if (k < half)
            {
                curWRe.Store(wReTail);
                curWIm.Store(wImTail);
                double wReScalar = wReTail[0];
                double wImScalar = wImTail[0];
                double wStepRe = Math.Cos(theta);
                double wStepIm = Math.Sin(theta);
                for (; k < half; k++)
                {
                    int eIdx = 2 * (start + k);
                    int oIdx = 2 * (start + k + half);
                    double eRe = buf[eIdx], eIm = buf[eIdx + 1];
                    double oRe = buf[oIdx], oIm = buf[oIdx + 1];
                    double tRe = wReScalar * oRe - wImScalar * oIm;
                    double tIm = wReScalar * oIm + wImScalar * oRe;
                    buf[eIdx] = eRe + tRe;
                    buf[eIdx + 1] = eIm + tIm;
                    buf[oIdx] = eRe - tRe;
                    buf[oIdx + 1] = eIm - tIm;
                    double nwRe2 = wReScalar * wStepRe - wImScalar * wStepIm;
                    double nwIm2 = wReScalar * wStepIm + wImScalar * wStepRe;
                    wReScalar = nwRe2;
                    wImScalar = nwIm2;
                }
            }
        }
    }
#endif

    /// <summary>
    /// AVX/AVX2 radix-2 stage: 4 complex butterflies per vectorized inner
    /// iteration (Vector256 of doubles). Requires <c>half ≥ 4</c>.
    /// </summary>
    internal static unsafe void Radix2StageVector256(
        double* buf, int n, int stageSize, bool inverse)
    {
        int half = stageSize >> 1;
        double sign = inverse ? 1.0 : -1.0;
        double theta = sign * 2.0 * Math.PI / stageSize;

        var wReInit = Vector256.Create(
            Math.Cos(0 * theta), Math.Cos(1 * theta),
            Math.Cos(2 * theta), Math.Cos(3 * theta));
        var wImInit = Vector256.Create(
            Math.Sin(0 * theta), Math.Sin(1 * theta),
            Math.Sin(2 * theta), Math.Sin(3 * theta));
        var step4Re = Vector256.Create(Math.Cos(4.0 * theta));
        var step4Im = Vector256.Create(Math.Sin(4.0 * theta));

        bool useAvx2 = Avx2.IsSupported;
        bool useFma = Fma.IsSupported;
        for (int start = 0; start < n; start += stageSize)
        {
            var wRe = wReInit;
            var wIm = wImInit;
            int k = 0;
            for (; k + 4 <= half; k += 4)
            {
                double* pEven = buf + 2 * (start + k);
                double* pOdd = buf + 2 * (start + k + half);

                Vector256<double> evenRe, evenIm, oddRe, oddIm;
                if (useAvx2)
                {
                    var ev0 = Avx.LoadVector256(pEven);
                    var ev1 = Avx.LoadVector256(pEven + 4);
                    evenRe = Avx2.Permute4x64(Avx.UnpackLow(ev0, ev1), 0b11_01_10_00);
                    evenIm = Avx2.Permute4x64(Avx.UnpackHigh(ev0, ev1), 0b11_01_10_00);

                    var od0 = Avx.LoadVector256(pOdd);
                    var od1 = Avx.LoadVector256(pOdd + 4);
                    oddRe = Avx2.Permute4x64(Avx.UnpackLow(od0, od1), 0b11_01_10_00);
                    oddIm = Avx2.Permute4x64(Avx.UnpackHigh(od0, od1), 0b11_01_10_00);
                }
                else
                {
                    evenRe = Vector256.Create(pEven[0], pEven[2], pEven[4], pEven[6]);
                    evenIm = Vector256.Create(pEven[1], pEven[3], pEven[5], pEven[7]);
                    oddRe = Vector256.Create(pOdd[0], pOdd[2], pOdd[4], pOdd[6]);
                    oddIm = Vector256.Create(pOdd[1], pOdd[3], pOdd[5], pOdd[7]);
                }

                Vector256<double> tRe, tIm;
                if (useFma)
                {
                    tRe = Fma.MultiplySubtract(wRe, oddRe, Avx.Multiply(wIm, oddIm));
                    tIm = Fma.MultiplyAdd(wRe, oddIm, Avx.Multiply(wIm, oddRe));
                }
                else
                {
                    tRe = Avx.Subtract(Avx.Multiply(wRe, oddRe), Avx.Multiply(wIm, oddIm));
                    tIm = Avx.Add(Avx.Multiply(wRe, oddIm), Avx.Multiply(wIm, oddRe));
                }

                var newEvenRe = Avx.Add(evenRe, tRe);
                var newEvenIm = Avx.Add(evenIm, tIm);
                var newOddRe = Avx.Subtract(evenRe, tRe);
                var newOddIm = Avx.Subtract(evenIm, tIm);

                var eLo = Avx.UnpackLow(newEvenRe, newEvenIm);
                var eHi = Avx.UnpackHigh(newEvenRe, newEvenIm);
                Avx.Store(pEven, Avx.Permute2x128(eLo, eHi, 0x20));
                Avx.Store(pEven + 4, Avx.Permute2x128(eLo, eHi, 0x31));

                var oLo = Avx.UnpackLow(newOddRe, newOddIm);
                var oHi = Avx.UnpackHigh(newOddRe, newOddIm);
                Avx.Store(pOdd, Avx.Permute2x128(oLo, oHi, 0x20));
                Avx.Store(pOdd + 4, Avx.Permute2x128(oLo, oHi, 0x31));

                if (useFma)
                {
                    var newWRe = Fma.MultiplySubtract(wRe, step4Re, Avx.Multiply(wIm, step4Im));
                    var newWIm = Fma.MultiplyAdd(wRe, step4Im, Avx.Multiply(wIm, step4Re));
                    wRe = newWRe;
                    wIm = newWIm;
                }
                else
                {
                    var newWRe = Avx.Subtract(Avx.Multiply(wRe, step4Re), Avx.Multiply(wIm, step4Im));
                    var newWIm = Avx.Add(Avx.Multiply(wRe, step4Im), Avx.Multiply(wIm, step4Re));
                    wRe = newWRe;
                    wIm = newWIm;
                }
            }

            if (k < half)
            {
                double wReScalar = wRe.GetElement(0);
                double wImScalar = wIm.GetElement(0);
                double wStepReal = Math.Cos(theta);
                double wStepImag = Math.Sin(theta);
                for (; k < half; k++)
                {
                    int eIdx = 2 * (start + k);
                    int oIdx = 2 * (start + k + half);
                    double eRe = buf[eIdx], eIm = buf[eIdx + 1];
                    double oRe = buf[oIdx], oIm = buf[oIdx + 1];
                    double tRe = wReScalar * oRe - wImScalar * oIm;
                    double tIm = wReScalar * oIm + wImScalar * oRe;
                    buf[eIdx] = eRe + tRe;
                    buf[eIdx + 1] = eIm + tIm;
                    buf[oIdx] = eRe - tRe;
                    buf[oIdx + 1] = eIm - tIm;
                    double nwRe = wReScalar * wStepReal - wImScalar * wStepImag;
                    double nwIm = wReScalar * wStepImag + wImScalar * wStepReal;
                    wReScalar = nwRe;
                    wImScalar = nwIm;
                }
            }
        }
    }

    /// <summary>
    /// SSE2 radix-2 stage: 2 complex butterflies per vectorized inner
    /// iteration (Vector128 of doubles). Requires <c>half ≥ 2</c>.
    /// </summary>
    internal static unsafe void Radix2StageVector128(
        double* buf, int n, int stageSize, bool inverse)
    {
        int half = stageSize >> 1;
        double sign = inverse ? 1.0 : -1.0;
        double theta = sign * 2.0 * Math.PI / stageSize;

        var wReInit = Vector128.Create(Math.Cos(0 * theta), Math.Cos(1 * theta));
        var wImInit = Vector128.Create(Math.Sin(0 * theta), Math.Sin(1 * theta));
        var step2Re = Vector128.Create(Math.Cos(2.0 * theta));
        var step2Im = Vector128.Create(Math.Sin(2.0 * theta));

        for (int start = 0; start < n; start += stageSize)
        {
            var wRe = wReInit;
            var wIm = wImInit;
            int k = 0;
            for (; k + 2 <= half; k += 2)
            {
                double* pEven = buf + 2 * (start + k);
                double* pOdd = buf + 2 * (start + k + half);

                var ev0 = Sse2.LoadVector128(pEven);
                var ev1 = Sse2.LoadVector128(pEven + 2);
                var evenRe = Sse2.UnpackLow(ev0, ev1);
                var evenIm = Sse2.UnpackHigh(ev0, ev1);

                var od0 = Sse2.LoadVector128(pOdd);
                var od1 = Sse2.LoadVector128(pOdd + 2);
                var oddRe = Sse2.UnpackLow(od0, od1);
                var oddIm = Sse2.UnpackHigh(od0, od1);

                var tRe = Sse2.Subtract(Sse2.Multiply(wRe, oddRe), Sse2.Multiply(wIm, oddIm));
                var tIm = Sse2.Add(Sse2.Multiply(wRe, oddIm), Sse2.Multiply(wIm, oddRe));

                var newEvenRe = Sse2.Add(evenRe, tRe);
                var newEvenIm = Sse2.Add(evenIm, tIm);
                var newOddRe = Sse2.Subtract(evenRe, tRe);
                var newOddIm = Sse2.Subtract(evenIm, tIm);

                Sse2.Store(pEven, Sse2.UnpackLow(newEvenRe, newEvenIm));
                Sse2.Store(pEven + 2, Sse2.UnpackHigh(newEvenRe, newEvenIm));
                Sse2.Store(pOdd, Sse2.UnpackLow(newOddRe, newOddIm));
                Sse2.Store(pOdd + 2, Sse2.UnpackHigh(newOddRe, newOddIm));

                var newWRe = Sse2.Subtract(Sse2.Multiply(wRe, step2Re), Sse2.Multiply(wIm, step2Im));
                var newWIm = Sse2.Add(Sse2.Multiply(wRe, step2Im), Sse2.Multiply(wIm, step2Re));
                wRe = newWRe;
                wIm = newWIm;
            }

            if (k < half)
            {
                double wReScalar = wRe.GetElement(0);
                double wImScalar = wIm.GetElement(0);
                double wStepReal = Math.Cos(theta);
                double wStepImag = Math.Sin(theta);
                for (; k < half; k++)
                {
                    int eIdx = 2 * (start + k);
                    int oIdx = 2 * (start + k + half);
                    double eRe = buf[eIdx], eIm = buf[eIdx + 1];
                    double oRe = buf[oIdx], oIm = buf[oIdx + 1];
                    double tRe = wReScalar * oRe - wImScalar * oIm;
                    double tIm = wReScalar * oIm + wImScalar * oRe;
                    buf[eIdx] = eRe + tRe;
                    buf[eIdx + 1] = eIm + tIm;
                    buf[oIdx] = eRe - tRe;
                    buf[oIdx + 1] = eIm - tIm;
                    double nwRe = wReScalar * wStepReal - wImScalar * wStepImag;
                    double nwIm = wReScalar * wStepImag + wImScalar * wStepReal;
                    wReScalar = nwRe;
                    wImScalar = nwIm;
                }
            }
        }
    }

    /// <summary>
    /// Dispatch a single radix-2 stage to the widest SIMD path whose lane
    /// count fits into <c>half = stageSize/2</c>. Returns <c>true</c> if
    /// a SIMD path ran; <c>false</c> means the caller must run scalar.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static unsafe bool TryRadix2Stage(
        double* buf, int n, int stageSize, bool inverse)
    {
        int half = stageSize >> 1;
#if NET8_0_OR_GREATER
        if (Avx512F.IsSupported && half >= 8)
        {
            Radix2StageVector512(buf, n, stageSize, inverse);
            return true;
        }
#endif
        if (Avx.IsSupported && half >= 4)
        {
            Radix2StageVector256(buf, n, stageSize, inverse);
            return true;
        }
        if (Sse2.IsSupported && half >= 2)
        {
            Radix2StageVector128(buf, n, stageSize, inverse);
            return true;
        }
        return false;
    }
}
#endif
