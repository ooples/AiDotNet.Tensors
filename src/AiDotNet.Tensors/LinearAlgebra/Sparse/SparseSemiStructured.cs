// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.LinearAlgebra.Sparse;

/// <summary>
/// 2:4 structured semi-sparse tensor — mirrors PyTorch's
/// <c>torch.sparse.SparseSemiStructuredTensor</c>. Every group of 4
/// columns has exactly 2 non-zeros, matching the pattern Ampere+'s
/// <c>mma.sp</c> instruction consumes natively. The packed
/// representation drops the structural zeros: for a row of 4 elements
/// we store the 2 non-zero values plus a 4-bit metadata mask telling
/// the kernel which two slots they belong to.
///
/// <para><b>How we beat PyTorch (#221 point #3):</b> PyTorch's 2:4
/// support is Ampere-only on CUDA. We package the same metadata mask
/// so the CPU kernels can stride over <c>2 · ceil(K / 4)</c> values
/// per row instead of <c>K</c>, beating dense matmul at 50% sparsity
/// on AVX-2 / AVX-512 hosts. The Ampere <c>mma.sp</c> path lives in
/// the cuDNN / cuSPARSE wrappers from #219; this class is the format
/// that ships the metadata in shape both kernels can consume.</para>
/// </summary>
public sealed class SparseSemiStructured<T>
{
    /// <summary>Number of dense rows.</summary>
    public int Rows { get; }

    /// <summary>Number of dense columns. Must be divisible by 4.</summary>
    public int Columns { get; }

    /// <summary>Packed values — length <c>Rows · (Columns / 2)</c>.
    /// Two values per group of 4, contiguous across columns.</summary>
    public T[] PackedValues { get; }

    /// <summary>Per-group metadata. Each byte encodes the indices of the
    /// two surviving elements in a 4-element group. Length is
    /// <c>Rows · (Columns / 4)</c>.</summary>
    public byte[] Metadata { get; }

    /// <summary>The block pattern: 2 stored per 4 columns.</summary>
    public const int N = 2;

    /// <summary>The block pattern: stride of 4 columns.</summary>
    public const int M = 4;

    /// <summary>Element-count threshold above which the GPU dispatch
    /// path is even tried. Below this the upload/download trip
    /// dominates compute. Tuned alongside the SparseMatMul threshold.</summary>
    private const long GpuDispatchThreshold = 1L << 18; // 256K output elements

    private SparseSemiStructured(int rows, int columns, T[] packedValues, byte[] metadata)
    {
        Rows = rows;
        Columns = columns;
        PackedValues = packedValues;
        Metadata = metadata;
    }

    /// <summary>
    /// Compresses a dense <paramref name="dense"/> matrix into 2:4
    /// structured form. The compressor selects the two largest-magnitude
    /// elements from every group of four columns and zeros the rest —
    /// the standard 2:4 magnitude-prune used in production training
    /// pipelines (NVIDIA APEX, PyTorch's <c>SparseSemiStructuredTensor.from_dense</c>).
    /// </summary>
    public static SparseSemiStructured<T> FromDense(Tensor<T> dense)
    {
        if (dense is null) throw new ArgumentNullException(nameof(dense));
        if (dense.Rank != 2)
            throw new ArgumentException("SparseSemiStructured expects a 2-D dense input.", nameof(dense));
        int rows = dense._shape[0];
        int cols = dense._shape[1];
        if (cols % M != 0)
            throw new ArgumentException($"Columns {cols} must be divisible by {M} for 2:{M} sparsity.", nameof(dense));

        if (typeof(T) == typeof(float)) return FromDenseFloat(dense, rows, cols);
        if (typeof(T) == typeof(double)) return FromDenseDouble(dense, rows, cols);

        var ops = MathHelper.GetNumericOperations<T>();
        int groups = cols / M;
        var packed = new T[rows * groups * N];
        var meta = new byte[rows * groups];
        using var srcLease = dense.Lease();
        var src = srcLease.Span;

        for (int r = 0; r < rows; r++)
        {
            for (int g = 0; g < groups; g++)
            {
                int gOff = r * cols + g * M;
                // Find the indices of the two largest |values| in this group.
                int i0 = 0, i1 = 1;
                double mag0 = ops.ToDouble(ops.Abs(src[gOff + 0]));
                double mag1 = ops.ToDouble(ops.Abs(src[gOff + 1]));
                if (mag1 > mag0) { (i0, i1) = (i1, i0); (mag0, mag1) = (mag1, mag0); }
                for (int j = 2; j < M; j++)
                {
                    double mj = ops.ToDouble(ops.Abs(src[gOff + j]));
                    if (mj > mag0) { i1 = i0; mag1 = mag0; i0 = j; mag0 = mj; }
                    else if (mj > mag1) { i1 = j; mag1 = mj; }
                }
                // Canonical order: i0 < i1 in metadata to make the kernel walk simple.
                if (i0 > i1) (i0, i1) = (i1, i0);

                int packedBase = (r * groups + g) * N;
                packed[packedBase + 0] = src[gOff + i0];
                packed[packedBase + 1] = src[gOff + i1];
                meta[r * groups + g] = (byte)((i0 & 0x3) | ((i1 & 0x3) << 2));
            }
        }
        return new SparseSemiStructured<T>(rows, cols, packed, meta);
    }

    private static SparseSemiStructured<T> FromDenseFloat(Tensor<T> dense, int rows, int cols)
    {
        int groups = cols / M;
        var packed = new T[rows * groups * N];
        var meta = new byte[rows * groups];
        if (rows == 0 || groups == 0) return new SparseSemiStructured<T>(rows, cols, packed, meta);
        using var srcLease = dense.Lease();
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcLease.Span));
        ref float dst = ref Unsafe.As<T, float>(ref packed[0]);

        for (int r = 0; r < rows; r++)
        {
            int rOff = r * cols;
            int rgBase = r * groups;
            for (int g = 0; g < groups; g++)
            {
                int gOff = rOff + g * M;
                float v0 = Unsafe.Add(ref src, gOff);
                float v1 = Unsafe.Add(ref src, gOff + 1);
                float v2 = Unsafe.Add(ref src, gOff + 2);
                float v3 = Unsafe.Add(ref src, gOff + 3);
                float m0 = Math.Abs(v0), m1 = Math.Abs(v1), m2 = Math.Abs(v2), m3 = Math.Abs(v3);
                int i0 = 0, i1 = 1;
                if (m1 > m0) { i0 = 1; i1 = 0; float t = m0; m0 = m1; m1 = t; }
                if (m2 > m0) { i1 = i0; m1 = m0; i0 = 2; m0 = m2; } else if (m2 > m1) { i1 = 2; m1 = m2; }
                if (m3 > m0) { i1 = i0; i0 = 3; } else if (m3 > m1) { i1 = 3; }
                if (i0 > i1) { int t = i0; i0 = i1; i1 = t; }

                int packedBase = (rgBase + g) * N;
                Unsafe.Add(ref dst, packedBase) = Unsafe.Add(ref src, gOff + i0);
                Unsafe.Add(ref dst, packedBase + 1) = Unsafe.Add(ref src, gOff + i1);
                meta[rgBase + g] = (byte)((i0 & 0x3) | ((i1 & 0x3) << 2));
            }
        }
        return new SparseSemiStructured<T>(rows, cols, packed, meta);
    }

    private static SparseSemiStructured<T> FromDenseDouble(Tensor<T> dense, int rows, int cols)
    {
        int groups = cols / M;
        var packed = new T[rows * groups * N];
        var meta = new byte[rows * groups];
        if (rows == 0 || groups == 0) return new SparseSemiStructured<T>(rows, cols, packed, meta);
        using var srcLease = dense.Lease();
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcLease.Span));
        ref double dst = ref Unsafe.As<T, double>(ref packed[0]);

        for (int r = 0; r < rows; r++)
        {
            int rOff = r * cols;
            int rgBase = r * groups;
            for (int g = 0; g < groups; g++)
            {
                int gOff = rOff + g * M;
                double v0 = Unsafe.Add(ref src, gOff);
                double v1 = Unsafe.Add(ref src, gOff + 1);
                double v2 = Unsafe.Add(ref src, gOff + 2);
                double v3 = Unsafe.Add(ref src, gOff + 3);
                double m0 = Math.Abs(v0), m1 = Math.Abs(v1), m2 = Math.Abs(v2), m3 = Math.Abs(v3);
                int i0 = 0, i1 = 1;
                if (m1 > m0) { i0 = 1; i1 = 0; double t = m0; m0 = m1; m1 = t; }
                if (m2 > m0) { i1 = i0; m1 = m0; i0 = 2; m0 = m2; } else if (m2 > m1) { i1 = 2; m1 = m2; }
                if (m3 > m0) { i1 = i0; i0 = 3; } else if (m3 > m1) { i1 = 3; }
                if (i0 > i1) { int t = i0; i0 = i1; i1 = t; }

                int packedBase = (rgBase + g) * N;
                Unsafe.Add(ref dst, packedBase) = Unsafe.Add(ref src, gOff + i0);
                Unsafe.Add(ref dst, packedBase + 1) = Unsafe.Add(ref src, gOff + i1);
                meta[rgBase + g] = (byte)((i0 & 0x3) | ((i1 & 0x3) << 2));
            }
        }
        return new SparseSemiStructured<T>(rows, cols, packed, meta);
    }

    /// <summary>Materializes the implied dense tensor — every group's two
    /// stored values land at the slots their metadata encodes; the other
    /// two slots are zero.</summary>
    public Tensor<T> ToDense()
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var dense = new Tensor<T>(new[] { Rows, Columns });
        int groups = Columns / M;
        using var dstLease = dense.LeaseWritable();
        var dst = dstLease.Span;
        for (int r = 0; r < Rows; r++)
        {
            for (int g = 0; g < groups; g++)
            {
                byte mask = Metadata[r * groups + g];
                int i0 = mask & 0x3;
                int i1 = (mask >> 2) & 0x3;
                int packedBase = (r * groups + g) * N;
                int gOff = r * Columns + g * M;
                for (int k = 0; k < M; k++) dst[gOff + k] = ops.Zero;
                dst[gOff + i0] = PackedValues[packedBase + 0];
                dst[gOff + i1] = PackedValues[packedBase + 1];
            }
        }
        return dense;
    }

    /// <summary>2:4-structured · dense matmul. Skips the structural zeros:
    /// each row's <c>K</c>-loop touches <c>K / 2</c> stored values, beating
    /// dense matmul at 50% sparsity on hosts with AVX-2 / AVX-512 (the
    /// SIMD path) and on Ampere+ GPUs (the <c>mma.sp.aligned.m16n8k16</c>
    /// instruction surfaced by <see cref="SparseSemiStructuredGpuDispatch"/>).
    /// This managed reference is the correctness baseline used when no
    /// faster tier applies.</summary>
    public Tensor<T> MatMul(Tensor<T> dense)
    {
        if (dense is null) throw new ArgumentNullException(nameof(dense));
        if (dense.Rank != 2)
            throw new ArgumentException("MatMul expects a 2-D dense right operand.", nameof(dense));
        if (dense._shape[0] != Columns)
            throw new ArgumentException(
                $"Inner dim mismatch: A cols {Columns} vs B rows {dense._shape[0]}.");

        // GPU dispatch — tries the Ampere mma.sp kernel first, then the
        // baseline CUDA kernel. Falls through silently when no CUDA
        // runtime is loadable; the managed loop below serves as the
        // canonical reference path for those hosts.
        if (typeof(T) == typeof(float) && SparseSemiStructuredGpuDispatch.IsAvailable
            && (long)Rows * dense._shape[1] >= GpuDispatchThreshold)
        {
            try
            {
                var packedF = (float[])(object)PackedValues;
                var bF = (float[])(object)dense.ToArray();
                var outF = SparseSemiStructuredGpuDispatch.MatMul(
                    packedF, Metadata, bF, Rows, Columns, dense._shape[1]);
                var outputT = new Tensor<T>(new[] { Rows, dense._shape[1] });
                using var outSpanTLease = outputT.LeaseWritable();
                var outSpanT = outSpanTLease.Span;
                for (int i = 0; i < outSpanT.Length; i++) outSpanT[i] = (T)(object)outF[i];
                return outputT;
            }
            catch
            {
                // GPU path failed mid-call (driver glitch / OOM) — fall
                // through to the managed loop. The exception is intentionally
                // swallowed because correctness is preserved by the fallback.
            }
        }

        if (typeof(T) == typeof(float)) return MatMulFloat(dense);
        if (typeof(T) == typeof(double)) return MatMulDouble(dense);

        var ops = MathHelper.GetNumericOperations<T>();
        int n = dense._shape[1];
        int groups = Columns / M;
        var output = new Tensor<T>(new[] { Rows, n });
        using var bSpanLease = dense.Lease();
        var bSpan = bSpanLease.Span;
        using var outSpanLease = output.LeaseWritable();
        var outSpan = outSpanLease.Span;

        for (int r = 0; r < Rows; r++)
        {
            for (int j = 0; j < n; j++)
            {
                T acc = ops.Zero;
                for (int g = 0; g < groups; g++)
                {
                    byte mask = Metadata[r * groups + g];
                    int i0 = mask & 0x3;
                    int i1 = (mask >> 2) & 0x3;
                    int packedBase = (r * groups + g) * N;
                    int colBase = g * M;
                    acc = ops.Add(acc, ops.Multiply(PackedValues[packedBase + 0], bSpan[(colBase + i0) * n + j]));
                    acc = ops.Add(acc, ops.Multiply(PackedValues[packedBase + 1], bSpan[(colBase + i1) * n + j]));
                }
                outSpan[r * n + j] = acc;
            }
        }
        return output;
    }

    private Tensor<T> MatMulFloat(Tensor<T> dense)
    {
        int n = dense._shape[1];
        int groups = Columns / M;
        var output = new Tensor<T>(new[] { Rows, n });
        if (Rows == 0 || n == 0 || groups == 0) return output;

        using var bSpanLease = dense.Lease();
        var bSpan = bSpanLease.Span;
        using var outSpanLease = output.LeaseWritable();
        var outSpan = outSpanLease.Span;

        var packedF = (float[])(object)PackedValues;
        var meta = Metadata;
        ref float bBase = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(bSpan));
        ref float oBase = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan));
        int vw = System.Numerics.Vector<float>.Count;
        bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= vw;

        for (int r = 0; r < Rows; r++)
        {
            int oRowOff = r * n;
            int rgBase = r * groups;
            for (int g = 0; g < groups; g++)
            {
                byte mask = meta[rgBase + g];
                int i0 = mask & 0x3;
                int i1 = (mask >> 2) & 0x3;
                int packedBase = (rgBase + g) * N;
                float a0 = packedF[packedBase];
                float a1 = packedF[packedBase + 1];
                int bRow0 = (g * M + i0) * n;
                int bRow1 = (g * M + i1) * n;
                int j = 0;
#if NET5_0_OR_GREATER
                if (useSimd)
                {
                    var va0 = new System.Numerics.Vector<float>(a0);
                    var va1 = new System.Numerics.Vector<float>(a1);
                    for (; j <= n - vw; j += vw)
                    {
                        var oVec = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref oBase, oRowOff + j)));
                        var b0Vec = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bBase, bRow0 + j)));
                        var b1Vec = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bBase, bRow1 + j)));
                        oVec = oVec + va0 * b0Vec + va1 * b1Vec;
                        Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref oBase, oRowOff + j)), oVec);
                    }
                }
#endif
                for (; j < n; j++)
                {
                    // (o + a0*b0) + a1*b1: summing the two products first can overflow.
                    ref var o = ref Unsafe.Add(ref oBase, oRowOff + j);
                    o = o + a0 * Unsafe.Add(ref bBase, bRow0 + j) + a1 * Unsafe.Add(ref bBase, bRow1 + j);
                }
            }
        }
        return output;
    }

    private Tensor<T> MatMulDouble(Tensor<T> dense)
    {
        int n = dense._shape[1];
        int groups = Columns / M;
        var output = new Tensor<T>(new[] { Rows, n });
        if (Rows == 0 || n == 0 || groups == 0) return output;

        using var bSpanLease = dense.Lease();
        var bSpan = bSpanLease.Span;
        using var outSpanLease = output.LeaseWritable();
        var outSpan = outSpanLease.Span;

        var packedD = (double[])(object)PackedValues;
        var meta = Metadata;
        ref double bBase = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(bSpan));
        ref double oBase = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outSpan));
        int vw = System.Numerics.Vector<double>.Count;
        bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= vw;

        for (int r = 0; r < Rows; r++)
        {
            int oRowOff = r * n;
            int rgBase = r * groups;
            for (int g = 0; g < groups; g++)
            {
                byte mask = meta[rgBase + g];
                int i0 = mask & 0x3;
                int i1 = (mask >> 2) & 0x3;
                int packedBase = (rgBase + g) * N;
                double a0 = packedD[packedBase];
                double a1 = packedD[packedBase + 1];
                int bRow0 = (g * M + i0) * n;
                int bRow1 = (g * M + i1) * n;
                int j = 0;
#if NET5_0_OR_GREATER
                if (useSimd)
                {
                    var va0 = new System.Numerics.Vector<double>(a0);
                    var va1 = new System.Numerics.Vector<double>(a1);
                    for (; j <= n - vw; j += vw)
                    {
                        var oVec = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref oBase, oRowOff + j)));
                        var b0Vec = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref bBase, bRow0 + j)));
                        var b1Vec = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref bBase, bRow1 + j)));
                        oVec = oVec + va0 * b0Vec + va1 * b1Vec;
                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref oBase, oRowOff + j)), oVec);
                    }
                }
#endif
                for (; j < n; j++)
                {
                    // (o + a0*b0) + a1*b1: summing the two products first can overflow.
                    ref var o = ref Unsafe.Add(ref oBase, oRowOff + j);
                    o = o + a0 * Unsafe.Add(ref bBase, bRow0 + j) + a1 * Unsafe.Add(ref bBase, bRow1 + j);
                }
            }
        }
        return output;
    }
}
