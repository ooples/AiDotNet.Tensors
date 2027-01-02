using System;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Helpers;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif

namespace AiDotNet.Tensors.Engines.Simd;

/// <summary>
/// High-throughput SIMD + multi-threaded CPU kernels for FP32 comparison, masking, and dropout backward ops.
/// Uses 4x-unrolled AVX2, <see cref="PersistentParallelExecutor"/>, and non-temporal streaming stores
/// for outputs &gt;= 16 MB (4M floats) to eliminate RFO cache-line fills.
/// </summary>
internal static unsafe class SimdComparisonKernels
{
    private const int ParallelThreshold = 65536;
    private const int MinChunkElements = 32768;
    private const int NonTemporalThreshold = 4_000_000; // 16 MB float output

    private const int OpGreaterThan = 0;
    private const int OpLessThan = 1;
    private const int OpEquals = 2;
    private const int OpNotEquals = 3;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int ComputeChunkCount(int length)
    {
        if (length < ParallelThreshold) return 1;
        int maxThreads = PersistentParallelExecutor.Instance.MaxParticipants;
        int chunks = length / MinChunkElements;
        if (chunks > maxThreads) chunks = maxThreads;
        return chunks < 1 ? 1 : chunks;
    }

    public static void GreaterThan([ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* dst, int length)
        => CompareTensorTensor(a, b, dst, length, OpGreaterThan);

    public static void GreaterThanScalar([ReadOnlyOperand] float* a, float scalar, float* dst, int length)
        => CompareTensorScalar(a, scalar, dst, length, OpGreaterThan);

    public static void LessThan([ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* dst, int length)
        => CompareTensorTensor(a, b, dst, length, OpLessThan);

    public static void LessThanScalar([ReadOnlyOperand] float* a, float scalar, float* dst, int length)
        => CompareTensorScalar(a, scalar, dst, length, OpLessThan);

    public static void EqualsOp([ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* dst, int length)
        => CompareTensorTensor(a, b, dst, length, OpEquals);

    public static void EqualsScalar([ReadOnlyOperand] float* a, float scalar, float* dst, int length)
        => CompareTensorScalar(a, scalar, dst, length, OpEquals);

    public static void NotEqualsOp([ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* dst, int length)
        => CompareTensorTensor(a, b, dst, length, OpNotEquals);

    public static void NotEqualsScalar([ReadOnlyOperand] float* a, float scalar, float* dst, int length)
        => CompareTensorScalar(a, scalar, dst, length, OpNotEquals);

    private static void CompareTensorTensor([ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* dst, int length, int op)
    {
        int chunks = ComputeChunkCount(length);
        bool useNt = length >= NonTemporalThreshold;
        if (chunks <= 1)
        {
            CompareTensorTensorChunk(a, b, dst, 0, length, op, useNt);
            return;
        }

        int chunkSize = ((length + chunks - 1) / chunks + 7) & ~7;
        PersistentParallelExecutor.Instance.Execute(chunks, chunk =>
        {
            long startL = (long)chunk * chunkSize;
            if (startL >= length) return;
            int start = (int)startL;
            int end = (int)Math.Min(startL + chunkSize, (long)length);
            if (start < end)
                CompareTensorTensorChunk(a, b, dst, start, end, op, useNt);
        });
    }

    private static void CompareTensorScalar([ReadOnlyOperand] float* a, float scalar, float* dst, int length, int op)
    {
        int chunks = ComputeChunkCount(length);
        bool useNt = length >= NonTemporalThreshold;
        if (chunks <= 1)
        {
            CompareTensorScalarChunk(a, scalar, dst, 0, length, op, useNt);
            return;
        }

        int chunkSize = ((length + chunks - 1) / chunks + 7) & ~7;
        PersistentParallelExecutor.Instance.Execute(chunks, chunk =>
        {
            long startL = (long)chunk * chunkSize;
            if (startL >= length) return;
            int start = (int)startL;
            int end = (int)Math.Min(startL + chunkSize, (long)length);
            if (start < end)
                CompareTensorScalarChunk(a, scalar, dst, start, end, op, useNt);
        });
    }

#if NET5_0_OR_GREATER
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
#endif
    private static void CompareTensorTensorChunk([ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* dst, int start, int end, int op, bool useNt)
    {
        int i = start;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && end - i >= 8)
        {
            var vOne = Vector256.Create(1.0f);
            if (useNt)
            {
                // Peel until dst + i is 32-byte aligned for StoreAlignedNonTemporal
                while (i < end && (((nuint)(dst + i)) & 31) != 0)
                {
                    dst[i] = EvalScalar(a[i], b[i], op);
                    i++;
                }

                int end32 = end - 31;
                if (op == OpGreaterThan)
                {
                    for (; i < end32; i += 32)
                    {
                        var r0 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i), FloatComparisonMode.OrderedGreaterThanNonSignaling), vOne);
                        var r1 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8), FloatComparisonMode.OrderedGreaterThanNonSignaling), vOne);
                        var r2 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16), FloatComparisonMode.OrderedGreaterThanNonSignaling), vOne);
                        var r3 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24), FloatComparisonMode.OrderedGreaterThanNonSignaling), vOne);
                        Avx.StoreAlignedNonTemporal(dst + i, r0);
                        Avx.StoreAlignedNonTemporal(dst + i + 8, r1);
                        Avx.StoreAlignedNonTemporal(dst + i + 16, r2);
                        Avx.StoreAlignedNonTemporal(dst + i + 24, r3);
                    }
                }
                else if (op == OpLessThan)
                {
                    for (; i < end32; i += 32)
                    {
                        var r0 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i), FloatComparisonMode.OrderedLessThanNonSignaling), vOne);
                        var r1 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8), FloatComparisonMode.OrderedLessThanNonSignaling), vOne);
                        var r2 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16), FloatComparisonMode.OrderedLessThanNonSignaling), vOne);
                        var r3 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24), FloatComparisonMode.OrderedLessThanNonSignaling), vOne);
                        Avx.StoreAlignedNonTemporal(dst + i, r0);
                        Avx.StoreAlignedNonTemporal(dst + i + 8, r1);
                        Avx.StoreAlignedNonTemporal(dst + i + 16, r2);
                        Avx.StoreAlignedNonTemporal(dst + i + 24, r3);
                    }
                }
                else if (op == OpEquals)
                {
                    for (; i < end32; i += 32)
                    {
                        var r0 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i), FloatComparisonMode.OrderedEqualNonSignaling), vOne);
                        var r1 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8), FloatComparisonMode.OrderedEqualNonSignaling), vOne);
                        var r2 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16), FloatComparisonMode.OrderedEqualNonSignaling), vOne);
                        var r3 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24), FloatComparisonMode.OrderedEqualNonSignaling), vOne);
                        Avx.StoreAlignedNonTemporal(dst + i, r0);
                        Avx.StoreAlignedNonTemporal(dst + i + 8, r1);
                        Avx.StoreAlignedNonTemporal(dst + i + 16, r2);
                        Avx.StoreAlignedNonTemporal(dst + i + 24, r3);
                    }
                }
                else
                {
                    for (; i < end32; i += 32)
                    {
                        var r0 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i), FloatComparisonMode.UnorderedNotEqualNonSignaling), vOne);
                        var r1 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8), FloatComparisonMode.UnorderedNotEqualNonSignaling), vOne);
                        var r2 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16), FloatComparisonMode.UnorderedNotEqualNonSignaling), vOne);
                        var r3 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24), FloatComparisonMode.UnorderedNotEqualNonSignaling), vOne);
                        Avx.StoreAlignedNonTemporal(dst + i, r0);
                        Avx.StoreAlignedNonTemporal(dst + i + 8, r1);
                        Avx.StoreAlignedNonTemporal(dst + i + 16, r2);
                        Avx.StoreAlignedNonTemporal(dst + i + 24, r3);
                    }
                }
                Sse.StoreFence();
            }
            else
            {
                int end32 = end - 31;
                if (op == OpGreaterThan)
                {
                    for (; i < end32; i += 32)
                    {
                        Avx.Store(dst + i, Avx.And(Avx.Compare(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i), FloatComparisonMode.OrderedGreaterThanNonSignaling), vOne));
                        Avx.Store(dst + i + 8, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8), FloatComparisonMode.OrderedGreaterThanNonSignaling), vOne));
                        Avx.Store(dst + i + 16, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16), FloatComparisonMode.OrderedGreaterThanNonSignaling), vOne));
                        Avx.Store(dst + i + 24, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24), FloatComparisonMode.OrderedGreaterThanNonSignaling), vOne));
                    }
                }
                else if (op == OpLessThan)
                {
                    for (; i < end32; i += 32)
                    {
                        Avx.Store(dst + i, Avx.And(Avx.Compare(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i), FloatComparisonMode.OrderedLessThanNonSignaling), vOne));
                        Avx.Store(dst + i + 8, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8), FloatComparisonMode.OrderedLessThanNonSignaling), vOne));
                        Avx.Store(dst + i + 16, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16), FloatComparisonMode.OrderedLessThanNonSignaling), vOne));
                        Avx.Store(dst + i + 24, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24), FloatComparisonMode.OrderedLessThanNonSignaling), vOne));
                    }
                }
                else if (op == OpEquals)
                {
                    for (; i < end32; i += 32)
                    {
                        Avx.Store(dst + i, Avx.And(Avx.Compare(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i), FloatComparisonMode.OrderedEqualNonSignaling), vOne));
                        Avx.Store(dst + i + 8, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8), FloatComparisonMode.OrderedEqualNonSignaling), vOne));
                        Avx.Store(dst + i + 16, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16), FloatComparisonMode.OrderedEqualNonSignaling), vOne));
                        Avx.Store(dst + i + 24, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24), FloatComparisonMode.OrderedEqualNonSignaling), vOne));
                    }
                }
                else
                {
                    for (; i < end32; i += 32)
                    {
                        Avx.Store(dst + i, Avx.And(Avx.Compare(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i), FloatComparisonMode.UnorderedNotEqualNonSignaling), vOne));
                        Avx.Store(dst + i + 8, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8), FloatComparisonMode.UnorderedNotEqualNonSignaling), vOne));
                        Avx.Store(dst + i + 16, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16), FloatComparisonMode.UnorderedNotEqualNonSignaling), vOne));
                        Avx.Store(dst + i + 24, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24), FloatComparisonMode.UnorderedNotEqualNonSignaling), vOne));
                    }
                }
            }
        }
#endif
        for (; i < end; i++)
            dst[i] = EvalScalar(a[i], b[i], op);
    }

#if NET5_0_OR_GREATER
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
#endif
    private static void CompareTensorScalarChunk([ReadOnlyOperand] float* a, float scalar, float* dst, int start, int end, int op, bool useNt)
    {
        int i = start;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && end - i >= 8)
        {
            var vOne = Vector256.Create(1.0f);
            var vScalar = Vector256.Create(scalar);
            if (useNt)
            {
                while (i < end && (((nuint)(dst + i)) & 31) != 0)
                {
                    dst[i] = EvalScalar(a[i], scalar, op);
                    i++;
                }

                int end32 = end - 31;
                if (op == OpGreaterThan)
                {
                    for (; i < end32; i += 32)
                    {
                        var r0 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i), vScalar, FloatComparisonMode.OrderedGreaterThanNonSignaling), vOne);
                        var r1 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 8), vScalar, FloatComparisonMode.OrderedGreaterThanNonSignaling), vOne);
                        var r2 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 16), vScalar, FloatComparisonMode.OrderedGreaterThanNonSignaling), vOne);
                        var r3 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 24), vScalar, FloatComparisonMode.OrderedGreaterThanNonSignaling), vOne);
                        Avx.StoreAlignedNonTemporal(dst + i, r0);
                        Avx.StoreAlignedNonTemporal(dst + i + 8, r1);
                        Avx.StoreAlignedNonTemporal(dst + i + 16, r2);
                        Avx.StoreAlignedNonTemporal(dst + i + 24, r3);
                    }
                }
                else if (op == OpLessThan)
                {
                    for (; i < end32; i += 32)
                    {
                        var r0 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i), vScalar, FloatComparisonMode.OrderedLessThanNonSignaling), vOne);
                        var r1 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 8), vScalar, FloatComparisonMode.OrderedLessThanNonSignaling), vOne);
                        var r2 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 16), vScalar, FloatComparisonMode.OrderedLessThanNonSignaling), vOne);
                        var r3 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 24), vScalar, FloatComparisonMode.OrderedLessThanNonSignaling), vOne);
                        Avx.StoreAlignedNonTemporal(dst + i, r0);
                        Avx.StoreAlignedNonTemporal(dst + i + 8, r1);
                        Avx.StoreAlignedNonTemporal(dst + i + 16, r2);
                        Avx.StoreAlignedNonTemporal(dst + i + 24, r3);
                    }
                }
                else if (op == OpEquals)
                {
                    for (; i < end32; i += 32)
                    {
                        var r0 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i), vScalar, FloatComparisonMode.OrderedEqualNonSignaling), vOne);
                        var r1 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 8), vScalar, FloatComparisonMode.OrderedEqualNonSignaling), vOne);
                        var r2 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 16), vScalar, FloatComparisonMode.OrderedEqualNonSignaling), vOne);
                        var r3 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 24), vScalar, FloatComparisonMode.OrderedEqualNonSignaling), vOne);
                        Avx.StoreAlignedNonTemporal(dst + i, r0);
                        Avx.StoreAlignedNonTemporal(dst + i + 8, r1);
                        Avx.StoreAlignedNonTemporal(dst + i + 16, r2);
                        Avx.StoreAlignedNonTemporal(dst + i + 24, r3);
                    }
                }
                else
                {
                    for (; i < end32; i += 32)
                    {
                        var r0 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i), vScalar, FloatComparisonMode.UnorderedNotEqualNonSignaling), vOne);
                        var r1 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 8), vScalar, FloatComparisonMode.UnorderedNotEqualNonSignaling), vOne);
                        var r2 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 16), vScalar, FloatComparisonMode.UnorderedNotEqualNonSignaling), vOne);
                        var r3 = Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 24), vScalar, FloatComparisonMode.UnorderedNotEqualNonSignaling), vOne);
                        Avx.StoreAlignedNonTemporal(dst + i, r0);
                        Avx.StoreAlignedNonTemporal(dst + i + 8, r1);
                        Avx.StoreAlignedNonTemporal(dst + i + 16, r2);
                        Avx.StoreAlignedNonTemporal(dst + i + 24, r3);
                    }
                }
                Sse.StoreFence();
            }
            else
            {
                int end32 = end - 31;
                if (op == OpGreaterThan)
                {
                    for (; i < end32; i += 32)
                    {
                        Avx.Store(dst + i, Avx.And(Avx.Compare(Avx.LoadVector256(a + i), vScalar, FloatComparisonMode.OrderedGreaterThanNonSignaling), vOne));
                        Avx.Store(dst + i + 8, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 8), vScalar, FloatComparisonMode.OrderedGreaterThanNonSignaling), vOne));
                        Avx.Store(dst + i + 16, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 16), vScalar, FloatComparisonMode.OrderedGreaterThanNonSignaling), vOne));
                        Avx.Store(dst + i + 24, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 24), vScalar, FloatComparisonMode.OrderedGreaterThanNonSignaling), vOne));
                    }
                }
                else if (op == OpLessThan)
                {
                    for (; i < end32; i += 32)
                    {
                        Avx.Store(dst + i, Avx.And(Avx.Compare(Avx.LoadVector256(a + i), vScalar, FloatComparisonMode.OrderedLessThanNonSignaling), vOne));
                        Avx.Store(dst + i + 8, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 8), vScalar, FloatComparisonMode.OrderedLessThanNonSignaling), vOne));
                        Avx.Store(dst + i + 16, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 16), vScalar, FloatComparisonMode.OrderedLessThanNonSignaling), vOne));
                        Avx.Store(dst + i + 24, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 24), vScalar, FloatComparisonMode.OrderedLessThanNonSignaling), vOne));
                    }
                }
                else if (op == OpEquals)
                {
                    for (; i < end32; i += 32)
                    {
                        Avx.Store(dst + i, Avx.And(Avx.Compare(Avx.LoadVector256(a + i), vScalar, FloatComparisonMode.OrderedEqualNonSignaling), vOne));
                        Avx.Store(dst + i + 8, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 8), vScalar, FloatComparisonMode.OrderedEqualNonSignaling), vOne));
                        Avx.Store(dst + i + 16, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 16), vScalar, FloatComparisonMode.OrderedEqualNonSignaling), vOne));
                        Avx.Store(dst + i + 24, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 24), vScalar, FloatComparisonMode.OrderedEqualNonSignaling), vOne));
                    }
                }
                else
                {
                    for (; i < end32; i += 32)
                    {
                        Avx.Store(dst + i, Avx.And(Avx.Compare(Avx.LoadVector256(a + i), vScalar, FloatComparisonMode.UnorderedNotEqualNonSignaling), vOne));
                        Avx.Store(dst + i + 8, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 8), vScalar, FloatComparisonMode.UnorderedNotEqualNonSignaling), vOne));
                        Avx.Store(dst + i + 16, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 16), vScalar, FloatComparisonMode.UnorderedNotEqualNonSignaling), vOne));
                        Avx.Store(dst + i + 24, Avx.And(Avx.Compare(Avx.LoadVector256(a + i + 24), vScalar, FloatComparisonMode.UnorderedNotEqualNonSignaling), vOne));
                    }
                }
            }
        }
#endif
        for (; i < end; i++)
            dst[i] = EvalScalar(a[i], scalar, op);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float EvalScalar(float x, float y, int op) => op switch
    {
        OpGreaterThan => x > y ? 1.0f : 0.0f,
        OpLessThan => x < y ? 1.0f : 0.0f,
        OpEquals => x == y ? 1.0f : 0.0f,
        _ => x != y ? 1.0f : 0.0f
    };

    /// <summary>
    /// Fused MaskedFill: dst[i] = mask[i] != 0 ? fillValue : src[i].
    /// </summary>
    public static void MaskedFillFloat([ReadOnlyOperand] float* src, [ReadOnlyOperand] byte* mask, float fillValue, float* dst, int length)
    {
        int chunks = ComputeChunkCount(length);
        bool useNt = length >= NonTemporalThreshold;
        if (chunks <= 1)
        {
            MaskedFillFloatChunk(src, mask, fillValue, dst, 0, length, useNt);
            return;
        }

        int chunkSize = ((length + chunks - 1) / chunks + 7) & ~7;
        PersistentParallelExecutor.Instance.Execute(chunks, chunk =>
        {
            long startL = (long)chunk * chunkSize;
            if (startL >= length) return;
            int start = (int)startL;
            int end = (int)Math.Min(startL + chunkSize, (long)length);
            if (start < end)
                MaskedFillFloatChunk(src, mask, fillValue, dst, start, end, useNt);
        });
    }

#if NET5_0_OR_GREATER
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
#endif
    private static void MaskedFillFloatChunk([ReadOnlyOperand] float* src, [ReadOnlyOperand] byte* mask, float fillValue, float* dst, int start, int end, bool useNt)
    {
        int i = start;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && end - i >= 8)
        {
            var vFill = Vector256.Create(fillValue);
            var vZero = Vector256<int>.Zero;

            if (useNt)
            {
                while (i < end && (((nuint)(dst + i)) & 31) != 0)
                {
                    dst[i] = mask[i] != 0 ? fillValue : src[i];
                    i++;
                }

                int end32 = end - 31;
                for (; i < end32; i += 32)
                {
                    var m0 = Avx2.CompareGreaterThan(Avx2.ConvertToVector256Int32(Vector128.CreateScalarUnsafe(*(ulong*)(mask + i)).AsByte()), vZero).AsSingle();
                    var m1 = Avx2.CompareGreaterThan(Avx2.ConvertToVector256Int32(Vector128.CreateScalarUnsafe(*(ulong*)(mask + i + 8)).AsByte()), vZero).AsSingle();
                    var m2 = Avx2.CompareGreaterThan(Avx2.ConvertToVector256Int32(Vector128.CreateScalarUnsafe(*(ulong*)(mask + i + 16)).AsByte()), vZero).AsSingle();
                    var m3 = Avx2.CompareGreaterThan(Avx2.ConvertToVector256Int32(Vector128.CreateScalarUnsafe(*(ulong*)(mask + i + 24)).AsByte()), vZero).AsSingle();
                    var r0 = Avx.BlendVariable(Avx.LoadVector256(src + i), vFill, m0);
                    var r1 = Avx.BlendVariable(Avx.LoadVector256(src + i + 8), vFill, m1);
                    var r2 = Avx.BlendVariable(Avx.LoadVector256(src + i + 16), vFill, m2);
                    var r3 = Avx.BlendVariable(Avx.LoadVector256(src + i + 24), vFill, m3);
                    Avx.StoreAlignedNonTemporal(dst + i, r0);
                    Avx.StoreAlignedNonTemporal(dst + i + 8, r1);
                    Avx.StoreAlignedNonTemporal(dst + i + 16, r2);
                    Avx.StoreAlignedNonTemporal(dst + i + 24, r3);
                }
                Sse.StoreFence();
            }
            else
            {
                int end32 = end - 31;
                for (; i < end32; i += 32)
                {
                    var m0 = Avx2.CompareGreaterThan(Avx2.ConvertToVector256Int32(Vector128.CreateScalarUnsafe(*(ulong*)(mask + i)).AsByte()), vZero).AsSingle();
                    var m1 = Avx2.CompareGreaterThan(Avx2.ConvertToVector256Int32(Vector128.CreateScalarUnsafe(*(ulong*)(mask + i + 8)).AsByte()), vZero).AsSingle();
                    var m2 = Avx2.CompareGreaterThan(Avx2.ConvertToVector256Int32(Vector128.CreateScalarUnsafe(*(ulong*)(mask + i + 16)).AsByte()), vZero).AsSingle();
                    var m3 = Avx2.CompareGreaterThan(Avx2.ConvertToVector256Int32(Vector128.CreateScalarUnsafe(*(ulong*)(mask + i + 24)).AsByte()), vZero).AsSingle();
                    Avx.Store(dst + i, Avx.BlendVariable(Avx.LoadVector256(src + i), vFill, m0));
                    Avx.Store(dst + i + 8, Avx.BlendVariable(Avx.LoadVector256(src + i + 8), vFill, m1));
                    Avx.Store(dst + i + 16, Avx.BlendVariable(Avx.LoadVector256(src + i + 16), vFill, m2));
                    Avx.Store(dst + i + 24, Avx.BlendVariable(Avx.LoadVector256(src + i + 24), vFill, m3));
                }
            }
        }
#endif
        for (; i < end; i++)
            dst[i] = mask[i] != 0 ? fillValue : src[i];
    }

    /// <summary>
    /// Element-wise float multiply (used by DropoutBackward): dst[i] = a[i] * b[i].
    /// </summary>
    public static void MultiplyFloat([ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* dst, int length)
    {
        int chunks = ComputeChunkCount(length);
        bool useNt = length >= NonTemporalThreshold;
        if (chunks <= 1)
        {
            MultiplyFloatChunk(a, b, dst, 0, length, useNt);
            return;
        }

        int chunkSize = ((length + chunks - 1) / chunks + 7) & ~7;
        PersistentParallelExecutor.Instance.Execute(chunks, chunk =>
        {
            long startL = (long)chunk * chunkSize;
            if (startL >= length) return;
            int start = (int)startL;
            int end = (int)Math.Min(startL + chunkSize, (long)length);
            if (start < end)
                MultiplyFloatChunk(a, b, dst, start, end, useNt);
        });
    }

#if NET5_0_OR_GREATER
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
#endif
    private static void MultiplyFloatChunk([ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* dst, int start, int end, bool useNt)
    {
        int i = start;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && end - i >= 8)
        {
            if (useNt)
            {
                while (i < end && (((nuint)(dst + i)) & 31) != 0)
                {
                    dst[i] = a[i] * b[i];
                    i++;
                }

                int end32 = end - 31;
                for (; i < end32; i += 32)
                {
                    var r0 = Avx.Multiply(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i));
                    var r1 = Avx.Multiply(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8));
                    var r2 = Avx.Multiply(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16));
                    var r3 = Avx.Multiply(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24));
                    Avx.StoreAlignedNonTemporal(dst + i, r0);
                    Avx.StoreAlignedNonTemporal(dst + i + 8, r1);
                    Avx.StoreAlignedNonTemporal(dst + i + 16, r2);
                    Avx.StoreAlignedNonTemporal(dst + i + 24, r3);
                }
                Sse.StoreFence();
            }
            else
            {
                int end32 = end - 31;
                for (; i < end32; i += 32)
                {
                    Avx.Store(dst + i, Avx.Multiply(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i)));
                    Avx.Store(dst + i + 8, Avx.Multiply(Avx.LoadVector256(a + i + 8), Avx.LoadVector256(b + i + 8)));
                    Avx.Store(dst + i + 16, Avx.Multiply(Avx.LoadVector256(a + i + 16), Avx.LoadVector256(b + i + 16)));
                    Avx.Store(dst + i + 24, Avx.Multiply(Avx.LoadVector256(a + i + 24), Avx.LoadVector256(b + i + 24)));
                }
            }
        }
#endif
        for (; i < end; i++)
            dst[i] = a[i] * b[i];
    }
}
