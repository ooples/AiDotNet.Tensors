#pragma warning disable CS0618 // SimdGemm.Sgemm/Dgemm (no-trans shims) are [Obsolete] — pending migration to BlasManaged.Gemm<T> in a later K task.
using AiDotNet.Tensors.Helpers;
using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Tensors.Helpers;

internal static class MatrixMultiplyHelper
{
    // BLAS threshold: work = m * k * n must exceed this to use MKL/BLAS.
    // MKL SGEMM overhead is ~2-3us on modern CPUs. Any matmul with work > 4096
    // (e.g., 16x16x16) takes >3us naively, so BLAS is worthwhile.
    // PyTorch uses BLAS for ALL matmuls regardless of size.
    private const long DefaultBlasWorkThreshold = 4096;
    private const long DefaultBlockedWorkThreshold = 64L * 64L * 64L;
    private const long DefaultParallelThreshold = 16384;
    private static int? BlockSizeOverride => AiDotNet.Tensors.Engines.CpuEngineOptions.MatMulBlockSize;
    private static long? BlasWorkThresholdOverride => AiDotNet.Tensors.Engines.CpuEngineOptions.MatMulBlasThreshold;
    private static long? BlockedWorkThresholdOverride => AiDotNet.Tensors.Engines.CpuEngineOptions.MatMulBlockedThreshold;
    private static long? ParallelThresholdOverride => AiDotNet.Tensors.Engines.CpuEngineOptions.MatMulParallelThreshold;
    private static bool TraceEnabled => AiDotNet.Tensors.Engines.CpuEngineOptions.TraceMatMul;

    internal static bool TryGemm<T>(ReadOnlyMemory<T> a, int aOffset, ReadOnlyMemory<T> b, int bOffset, Memory<T> c, int cOffset, int m, int k, int n)
    {
        if (TraceEnabled)
        {
            Console.WriteLine($"[MATMUL-TRACE] TryGemm<{typeof(T).Name}>: m={m}, k={k}, n={n}");
        }

        // #378: FP16 (System.Half) and BF16 route to their SIMD GEMM microkernels
        // (HalfKernels / BFloat16Kernels — float-accumulated upcast emulation) on net5.0+;
        // net471 has no Vector256 intrinsics so they stay on the generic blocked path.
        // Half and BFloat16 are always taken here, on every target and at every size: the generic blocked
        // fallback would accumulate in the element type, where a Half sum stops growing at 2048.
        bool lowPrecision = IsLowPrecision<T>();
        bool isSupportedType = typeof(T) == typeof(float) || typeof(T) == typeof(double) || lowPrecision;
        if (!isSupportedType)
        {
            if (TraceEnabled) Console.WriteLine("[MATMUL-TRACE] Type check failed - not a SIMD-GEMM type");
            return false;
        }

        long work = (long)m * k * n;
        long threshold = GetBlasWorkThreshold();
        if (TraceEnabled)
        {
            Console.WriteLine($"[MATMUL-TRACE] work={work:N0}, threshold={threshold:N0}");
        }
        if (work < threshold && !lowPrecision)
        {
            if (TraceEnabled) Console.WriteLine("[MATMUL-TRACE] Below threshold - using non-BLAS path");
            return false;
        }

        long aLength = (long)m * k;
        long bLength = (long)k * n;
        long cLength = (long)m * n;
        if (aLength <= 0 || bLength <= 0 || cLength <= 0 ||
            aLength > int.MaxValue || bLength > int.MaxValue || cLength > int.MaxValue)
        {
            return false;
        }

        if (aOffset < 0 || bOffset < 0 || cOffset < 0 ||
            a.Length < aOffset + aLength ||
            b.Length < bOffset + bLength ||
            c.Length < cOffset + cLength)
        {
            return false;
        }

        bool copyBack = false;
        T[]? rentedA = null;
        T[]? rentedB = null;
        T[]? rentedC = null;

        try
        {
            T[] aArray;
            int aStart;
            var aBacking = ReadOnlyKernelArray.Backing(a, out var aBaseOffset);
            if (aBacking is not null)
            {
                aArray = aBacking;
                aStart = aBaseOffset + aOffset;
            }
            else
            {
                rentedA = ArrayPool<T>.Shared.Rent((int)aLength);
                a.Span.Slice(aOffset, (int)aLength).CopyTo(rentedA);
                aArray = rentedA;
                aStart = 0;
            }

            T[] bArray;
            int bStart;
            var bBacking = ReadOnlyKernelArray.Backing(b, out var bBaseOffset);
            if (bBacking is not null)
            {
                bArray = bBacking;
                bStart = bBaseOffset + bOffset;
            }
            else
            {
                rentedB = ArrayPool<T>.Shared.Rent((int)bLength);
                b.Span.Slice(bOffset, (int)bLength).CopyTo(rentedB);
                bArray = rentedB;
                bStart = 0;
            }

            T[] cArray;
            int cStart;
            if (TryGetArraySegment(c, out var cSegment, out var cBaseOffset))
            {
                cArray = cSegment;
                cStart = cBaseOffset + cOffset;
            }
            else
            {
                rentedC = ArrayPool<T>.Shared.Rent((int)cLength);
                cArray = rentedC;
                cStart = 0;
                copyBack = true;
            }

            bool used = TryGemmFromArray(aArray, aStart, bArray, bStart, cArray, cStart, m, k, n);
            if (TraceEnabled)
            {
                Console.WriteLine($"[MATMUL-TRACE] TryGemmFromArray returned: {used}");
            }
            if (used && copyBack)
            {
                cArray.AsSpan(0, (int)cLength).CopyTo(c.Span.Slice(cOffset, (int)cLength));
            }

            return used;
        }
        finally
        {
            bool clear = ShouldClearPoolArray<T>();
            if (rentedA is not null) ArrayPool<T>.Shared.Return(rentedA, clear);
            if (rentedB is not null) ArrayPool<T>.Shared.Return(rentedB, clear);
            if (rentedC is not null) ArrayPool<T>.Shared.Return(rentedC, clear);
        }
    }

    internal static bool ShouldUseBlocked<T>(int m, int k, int n)
    {
        if (!(typeof(T) == typeof(float) || typeof(T) == typeof(double)))
        {
            return false;
        }

        long work = (long)m * k * n;
        return work >= GetBlockedWorkThreshold();
    }

    internal static void TraceMatmul(string path, int m, int n, int k)
    {
        if (!TraceEnabled)
        {
            return;
        }

        Console.WriteLine($"[MATMUL-TRACE CPU] {m}x{n}x{k} {path}");
    }

    internal static void MultiplyBlocked<T>(
        INumericOperations<T> numOps,
        ReadOnlyMemory<T> a,
        ReadOnlyMemory<T> b,
        Memory<T> c,
        int m,
        int k,
        int n,
        int aStride,
        int bStride,
        int cStride,
        int aOffset = 0,
        int bOffset = 0,
        int cOffset = 0,
        bool allowParallel = true)
    {
        // Half/BFloat16: accumulate in float32 (MultiplyAdd in T would round every partial sum).
        if (IsLowPrecision<T>())
        {
            MultiplyBlockedLowPrecision(a, b, c, m, k, n, aStride, bStride, cStride, aOffset, bOffset, cOffset);
            return;
        }

        int block = GetBlockSize<T>();
        int numRowBlocks = (m + block - 1) / block;
        int numColBlocks = (n + block - 1) / block;
        bool parallel = allowParallel &&
            (long)m * n >= GetParallelThreshold() &&
            Environment.ProcessorCount > 1;

        if (parallel)
        {
            // 2D parallelism: parallelize over the (iiBlock, jjBlock) grid so
            // transformer shapes with small M (M≤128 → numRowBlocks ≤ 2) still
            // saturate multi-core machines. At M=64 with block=45 on a 16-core
            // box, the old M-axis-only partition spawned 2 tasks; the 2D grid
            // with N=512, block=45 gives 2×12=24 tasks — full utilization.
            int total = numRowBlocks * numColBlocks;
            int procs = Environment.ProcessorCount;
            // Only go 2D when the row partition alone under-subscribes the
            // available cores. DiT-XL-class square shapes with large M are
            // already saturated by M-axis; keep them on the simpler path.
            if (numRowBlocks * 2 < procs && numColBlocks > 1)
            {
                CpuParallelSettings.ParallelForOrSerial(0, total, (long)m * n * k, blockIdx =>
                {
                    int ii = blockIdx / numColBlocks;
                    int jj = blockIdx % numColBlocks;
                    MultiplyTile(numOps, a.Span, b.Span, c.Span, m, k, n, aStride, bStride, cStride, aOffset, bOffset, cOffset, block, ii, jj);
                });
            }
            else
            {
                CpuParallelSettings.ParallelForOrSerial(0, numRowBlocks, (long)m * n * k, iiBlock =>
                {
                    var aSpan = a.Span;
                    var bSpan = b.Span;
                    var cSpan = c.Span;
                    for (int jjBlock = 0; jjBlock < numColBlocks; jjBlock++)
                        MultiplyTile(numOps, aSpan, bSpan, cSpan, m, k, n, aStride, bStride, cStride, aOffset, bOffset, cOffset, block, iiBlock, jjBlock);
                });
            }
            return;
        }

        var aSpanSerial = a.Span;
        var bSpanSerial = b.Span;
        var cSpanSerial = c.Span;
        for (int iiBlock = 0; iiBlock < numRowBlocks; iiBlock++)
        for (int jjBlock = 0; jjBlock < numColBlocks; jjBlock++)
            MultiplyTile(numOps, aSpanSerial, bSpanSerial, cSpanSerial, m, k, n, aStride, bStride, cStride, aOffset, bOffset, cOffset, block, iiBlock, jjBlock);
    }

    private static void MultiplyTile<T>(
        INumericOperations<T> numOps,
        ReadOnlySpan<T> aSpan,
        ReadOnlySpan<T> bSpan,
        Span<T> cSpan,
        int m, int k, int n,
        int aStride, int bStride, int cStride,
        int aOffset, int bOffset, int cOffset,
        int block, int iiBlock, int jjBlock)
    {
        int iStart = iiBlock * block;
        int iEnd = Math.Min(iStart + block, m);
        int jStart = jjBlock * block;
        int jEnd = Math.Min(jStart + block, n);
        int nLenTotal = jEnd - jStart;

        for (int kk = 0; kk < k; kk += block)
        {
            int kLen = Math.Min(block, k - kk);
            for (int i = iStart; i < iEnd; i++)
            {
                int aRowOffset = aOffset + (i * aStride) + kk;
                int cRowOffset = cOffset + (i * cStride) + jStart;

                for (int kIndex = 0; kIndex < kLen; kIndex++)
                {
                    T aik = aSpan[aRowOffset + kIndex];
                    int bRowOffset = bOffset + ((kk + kIndex) * bStride) + jStart;
                    var cBlock = cSpan.Slice(cRowOffset, nLenTotal);
                    var bBlock = bSpan.Slice(bRowOffset, nLenTotal);
                    numOps.MultiplyAdd(cBlock, bBlock, aik, cBlock);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool ShouldClearPoolArray<T>()
    {
#if NETCOREAPP2_1_OR_GREATER || NETSTANDARD2_1_OR_GREATER
        return RuntimeHelpers.IsReferenceOrContainsReferences<T>();
#else
        return !typeof(T).IsValueType;
#endif
    }

    private static bool TryGetArraySegment<T>(Memory<T> memory, out T[] array, out int offset)
    {
        if (MemoryMarshal.TryGetArray((ReadOnlyMemory<T>)memory, out var segment) && segment.Array != null)
        {
            array = segment.Array;
            offset = segment.Offset;
            return true;
        }

        array = Array.Empty<T>();
        offset = 0;
        return false;
    }


    private static bool TryGemmFromArray<T>([ReadOnlyOperand] T[] a, int aOffset, [ReadOnlyOperand] T[] b, int bOffset, T[] c, int cOffset, int m, int k, int n)
    {
        if (typeof(T) == typeof(float) && a is float[] af && b is float[] bf && c is float[] cf)
        {
            BlasProvider.Gemm(m, n, k, af, aOffset, k, bf, bOffset, n, cf, cOffset, n);
            return true;
        }
        else if (typeof(T) == typeof(double) && a is double[] ad && b is double[] bd && c is double[] cd)
        {
            BlasProvider.Gemm(m, n, k, ad, aOffset, k, bd, bOffset, n, cd, cOffset, n);
            return true;
        }
#if NET5_0_OR_GREATER
        // #378: FP16 — SIMD upcast-emulation microkernel, float accumulator.
        else if (typeof(T) == typeof(Half) && a is Half[] ah && b is Half[] bh && c is Half[] ch)
        {
            Engines.Simd.HalfKernels.Matmul(
                ah.AsSpan(aOffset, m * k), k,
                bh.AsSpan(bOffset, k * n), n,
                ch.AsSpan(cOffset, m * n), n,
                m, k, n);
            return true;
        }
        // #378: BF16 — wire the (previously orphan) BF16 microkernel into the GEMM dispatch.
        else if (typeof(T) == typeof(NumericOperations.BFloat16)
                 && a is NumericOperations.BFloat16[] abf
                 && b is NumericOperations.BFloat16[] bbf
                 && c is NumericOperations.BFloat16[] cbf)
        {
            Engines.Simd.BFloat16Kernels.Matmul(
                abf.AsSpan(aOffset, m * k), k,
                bbf.AsSpan(bOffset, k * n), n,
                cbf.AsSpan(cOffset, m * n), n,
                m, k, n);
            return true;
        }
#else
        else if (IsLowPrecision<T>())
        {
            // No Vector256 on this target: widen, multiply in float32, round each output once.
            LowPrecisionGemm(a, aOffset, k, b, bOffset, n, c, cOffset, n, m, k, n, accumulate: false);
            return true;
        }
#endif

        return false;
    }

    /// <summary>True for the 16-bit floating-point element types whose matmul accumulates in float32.</summary>
    internal static bool IsLowPrecision<T>()
        => typeof(T) == typeof(Half) || typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.BFloat16);

    /// <summary>
    /// <c>C = A·B</c> (or <c>C += A·B</c> when <paramref name="accumulate"/>) for Half or BFloat16 row-major operands
    /// with the given row strides. A and B are widened to float32 once, multiplied by the float32 GEMM, and each output
    /// (plus its previous value when accumulating) is rounded to the element type once, as PyTorch's half matmul does
    /// with float32 accumulation (cuBLAS <c>CUBLAS_COMPUTE_32F</c>, the CPU <c>opmath_type</c> GEMM).
    /// </summary>
    internal static void LowPrecisionGemm<T>(
        [ReadOnlyOperand] T[] a, int aOffset, int aStride,
        [ReadOnlyOperand] T[] b, int bOffset, int bStride,
        T[] c, int cOffset, int cStride,
        int m, int k, int n, bool accumulate)
    {
        if (m <= 0 || n <= 0) return;
        int mn = m * n;
        var pool = ArrayPool<float>.Shared;
        float[] cf = pool.Rent(mn);
        float[]? af = null;
        float[]? bf = null;
        float[]? previous = null;
        try
        {
            if (k > 0)
            {
                af = pool.Rent(m * k);
                for (int i = 0; i < m; i++) CpuEngine.WidenInto(a, aOffset + i * aStride, af, i * k, k);
                bf = pool.Rent(k * n);
                for (int p = 0; p < k; p++) CpuEngine.WidenInto(b, bOffset + p * bStride, bf, p * n, n);
                Engines.BlasManaged.BlasManaged.Gemm<float>(af, k, false, bf, n, false, cf, n, m, n, k);
            }
            else
            {
                Array.Clear(cf, 0, mn);
            }

            if (accumulate) previous = pool.Rent(n);
            for (int i = 0; i < m; i++)
            {
                if (previous is not null)
                {
                    CpuEngine.WidenInto(c, cOffset + i * cStride, previous, 0, n);
                    for (int j = 0; j < n; j++) cf[i * n + j] += previous[j];
                }
                CpuEngine.NarrowInto(cf, i * n, c, cOffset + i * cStride, n);
            }
        }
        finally
        {
            pool.Return(cf);
            if (af is not null) pool.Return(af);
            if (bf is not null) pool.Return(bf);
            if (previous is not null) pool.Return(previous);
        }
    }

    // MultiplyBlocked's low-precision route: unwrap the memories to arrays (copying only when one is not array-backed).
    private static void MultiplyBlockedLowPrecision<T>(
        ReadOnlyMemory<T> a, ReadOnlyMemory<T> b, Memory<T> c,
        int m, int k, int n, int aStride, int bStride, int cStride, int aOffset, int bOffset, int cOffset)
    {
        T[]? rentedA = null;
        T[]? rentedB = null;
        T[]? rentedC = null;
        try
        {
            var aSeg = ReadOnlyKernelArray.Backing(a, out var aBase);
            T[] aArray;
            int aStart;
            if (aSeg is not null)
            {
                aArray = aSeg;
                aStart = aBase + aOffset;
            }
            else
            {
                rentedA = ArrayPool<T>.Shared.Rent(a.Length);
                a.Span.CopyTo(rentedA);
                aArray = rentedA;
                aStart = aOffset;
            }

            var bSeg = ReadOnlyKernelArray.Backing(b, out var bBase);
            T[] bArray;
            int bStart;
            if (bSeg is not null)
            {
                bArray = bSeg;
                bStart = bBase + bOffset;
            }
            else
            {
                rentedB = ArrayPool<T>.Shared.Rent(b.Length);
                b.Span.CopyTo(rentedB);
                bArray = rentedB;
                bStart = bOffset;
            }

            if (TryGetArraySegment(c, out var cSeg, out var cBase))
            {
                LowPrecisionGemm(aArray, aStart, aStride, bArray, bStart, bStride, cSeg, cBase + cOffset, cStride, m, k, n, accumulate: true);
                return;
            }

            rentedC = ArrayPool<T>.Shared.Rent(c.Length);
            c.Span.CopyTo(rentedC);
            LowPrecisionGemm(aArray, aStart, aStride, bArray, bStart, bStride, rentedC, cOffset, cStride, m, k, n, accumulate: true);
            rentedC.AsSpan(0, c.Length).CopyTo(c.Span);
        }
        finally
        {
            bool clear = ShouldClearPoolArray<T>();
            if (rentedA is not null) ArrayPool<T>.Shared.Return(rentedA, clear);
            if (rentedB is not null) ArrayPool<T>.Shared.Return(rentedB, clear);
            if (rentedC is not null) ArrayPool<T>.Shared.Return(rentedC, clear);
        }
    }

    private static int GetBlockSize<T>()
    {
        if (BlockSizeOverride.HasValue)
        {
            return Clamp(BlockSizeOverride.Value, 16, 128);
        }

        // #294 Phase 4 wiring: delegate to CacheOptimizer's L1-aware
        // tile picker — single source of truth for tile sizing across
        // the codebase. CacheOptimizer.ComputeOptimalTiling<T> uses
        // Unsafe.SizeOf<T> internally so it returns the right tile
        // for any element size: float (4B), double (8B), Half (2B),
        // BFloat16 (2B), int (4B), long (8B). Routing each typeof(T)
        // case explicitly ensures the per-T fast path is the SAME
        // formula the rest of the codebase uses; without this the
        // Half/BFloat16 path would fall back to the old 4-byte
        // heuristic and pick tiles half as large as L1 actually
        // permits, undermining the single-source-of-truth refactor.
        if (typeof(T) == typeof(float))
            return Clamp(CacheOptimizer.ComputeOptimalTiling<float>(128, 128, 128).tileM, 16, 128);
        if (typeof(T) == typeof(double))
            return Clamp(CacheOptimizer.ComputeOptimalTiling<double>(128, 128, 128).tileM, 16, 128);
        if (typeof(T) == typeof(Half))
            return Clamp(CacheOptimizer.ComputeOptimalTiling<Half>(128, 128, 128).tileM, 16, 128);
        if (typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.BFloat16))
            return Clamp(CacheOptimizer.ComputeOptimalTiling<AiDotNet.Tensors.NumericOperations.BFloat16>(128, 128, 128).tileM, 16, 128);
        if (typeof(T) == typeof(int))
            return Clamp(CacheOptimizer.ComputeOptimalTiling<int>(128, 128, 128).tileM, 16, 128);
        if (typeof(T) == typeof(long))
            return Clamp(CacheOptimizer.ComputeOptimalTiling<long>(128, 128, 128).tileM, 16, 128);

        // Last-resort fallback for non-primitive T (Complex,
        // Multivector, custom numerics) where Unsafe.SizeOf would
        // need the unmanaged constraint that this method's signature
        // doesn't provide. Use Marshal.SizeOf as a runtime-resolvable
        // size — at least gives the right tile for blittable structs;
        // for non-blittable types the runtime throws and we'd need
        // an explicit case above. Same L1-aware formula as
        // CacheOptimizer (3-block working set sqrt).
        int elementSize;
        try { elementSize = System.Runtime.InteropServices.Marshal.SizeOf<T>(); }
        catch { elementSize = 4; } // non-blittable: safe default for matmul tile heuristic
        int l1 = PlatformDetector.Capabilities?.L1CacheSize ?? 0;
        if (l1 <= 0) l1 = 32 * 1024;
        int block = (int)Math.Sqrt(l1 / (3.0 * Math.Max(1, elementSize)));
        return Clamp(block, 16, 128);
    }

    private static long GetBlasWorkThreshold()
    {
        if (BlasWorkThresholdOverride.HasValue && BlasWorkThresholdOverride.Value > 0)
        {
            return BlasWorkThresholdOverride.Value;
        }

        return DefaultBlasWorkThreshold;
    }

    private static long GetBlockedWorkThreshold()
    {
        if (BlockedWorkThresholdOverride.HasValue && BlockedWorkThresholdOverride.Value > 0)
        {
            return BlockedWorkThresholdOverride.Value;
        }

        return DefaultBlockedWorkThreshold;
    }

    private static long GetParallelThreshold()
    {
        if (ParallelThresholdOverride.HasValue && ParallelThresholdOverride.Value > 0)
        {
            return ParallelThresholdOverride.Value;
        }

        return DefaultParallelThreshold;
    }

    private static int Clamp(int value, int min, int max)
    {
        if (value < min)
        {
            return min;
        }

        return value > max ? max : value;
    }
}
