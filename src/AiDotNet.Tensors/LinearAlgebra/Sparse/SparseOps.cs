// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using AiDotNet.Tensors.Engines.DirectGpu.Metal;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using AiDotNet.Tensors.Engines.Simd.Sparse;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.LinearAlgebra.Sparse;

/// <summary>
/// Sparse-tensor op surface — mirrors PyTorch's <c>torch.sparse</c>
/// namespace. Every op below dispatches on <see cref="SparseTensor{T}.Format"/>
/// and reaches for the format's natural traversal pattern (CSR for
/// row-major SpMM, CSC for transpose multiplies, block formats for
/// LLM-pruned weights).
///
/// <para>The <see cref="ISparseDeviceOps"/> wrapper from #219 owns the
/// CUDA / HIP dispatch; this file hosts the managed CPU reference path.
/// Both produce numerically-equivalent answers — autotune-driven
/// dispatch from #221's "How we beat PyTorch" point #1 picks the
/// faster tier per shape × sparsity × device.</para>
/// </summary>
public static class SparseOps
{
    /// <summary>Element-count threshold above which sparse matmul tries
    /// the GPU dispatch path. Below this, the upload + download round
    /// trip dominates the compute and the CPU SIMD tier wins.
    /// Tuned empirically on a Ryzen 9 + RTX 3080 ref host; the autotune
    /// crossover registered in <c>BuiltInCatalog.SPARSE_MM</c> overrides
    /// this on subsequent runs once a benchmarked winner is cached.</summary>
    private const long GpuDispatchThreshold = 1L << 18; // 256K output elements

    /// <summary>Sparse · dense matmul. Output shape: <c>[A.Rows, B.Columns]</c>.
    /// Routes through CSR for the natural row-major traversal; non-CSR
    /// inputs convert once on entry.</summary>
    public static Tensor<T> SparseMatMul<T>(SparseTensor<T> a, Tensor<T> b)
    {
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (b.Rank != 2) throw new ArgumentException("SparseMatMul expects a 2-D dense right operand.", nameof(b));
        if (a.Columns != b._shape[0])
            throw new ArgumentException($"Inner dim mismatch: A cols {a.Columns} vs B rows {b._shape[0]}.");

        var ops = MathHelper.GetNumericOperations<T>();
        int rows = a.Rows, k = a.Columns, n = b._shape[1];
        var output = new Tensor<T>(new[] { rows, n });

        if (a.Format == SparseStorageFormat.Bsr) return BsrTimesDense(a, b, output, ops);

        var csr = a.Format == SparseStorageFormat.Csr ? a : a.ToCsr();
        var rowPtr = csr.RowPointers;
        var colIdx = csr.ColumnIndices;
        // Every tier below forms colIdx[p] * n offsets into B, some of them into pooled or device copies larger than
        // B, so a bad coordinate must fail before any of them runs rather than read memory B does not own.
        ValidateCsr(rowPtr, colIdx, csr.DataVector.Length, rows, k);

        // SIMD fast path for the common float / double cases — the inner
        // column loop vectorises 4–16 wide depending on hardware. Scalar
        // tier still serves the full generic surface (other numeric T).
        if (typeof(T) == typeof(float))
        {
            var dataVec = csr.DataVector;
            int vLen = dataVec.Length;
            int bLen = b.Length;
            float[] rentedVals = ArrayPool<float>.Shared.Rent(vLen);
            float[] rentedB = ArrayPool<float>.Shared.Rent(bLen);
            try
            {
                using (var vLease = dataVec.Lease())
                {
                    ref float vSrc = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(vLease.Span));
                    for (int i = 0; i < vLen; i++) rentedVals[i] = Unsafe.Add(ref vSrc, i);
                }

                using (var bFLease = b.Lease())
                {
                    ref float bSrc = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(bFLease.Span));
                    for (int i = 0; i < bLen; i++) rentedB[i] = Unsafe.Add(ref bSrc, i);
                }

                float[]? outArr = null;

                // Tier 0 — GPU dispatch gated by host availability + a size
                // threshold; small problems pay more in upload/download than
                // they save in compute.
                if (rows * (long)n >= GpuDispatchThreshold
                    && (CudaSparseBackend.IsAvailable || HipCustomSparseBackend.IsAvailable
                        || MpsSparseBackend.IsAvailable || MetalSparseBackend.IsAvailable
                        || OpenClSparseBackend.IsAvailable || VulkanSparseBackend.IsAvailable))
                {
                    float[] gpuVals = rentedVals.Length == vLen ? rentedVals : rentedVals.AsSpan(0, vLen).ToArray();
                    float[] gpuB = rentedB.Length == bLen ? rentedB : rentedB.AsSpan(0, bLen).ToArray();
                    if (CudaSparseBackend.IsAvailable)
                        outArr = CudaSparseBackend.SpMM(rowPtr, colIdx, gpuVals, gpuB, rows, k, n);
                    else if (HipCustomSparseBackend.IsAvailable)
                        outArr = HipCustomSparseBackend.SpMM(rowPtr, colIdx, gpuVals, gpuB, rows, k, n);
                    else if (MpsSparseBackend.IsAvailable)
                        outArr = MpsSparseBackend.SpMM(rowPtr, colIdx, gpuVals, gpuB, rows, k, n);
                    else if (MetalSparseBackend.IsAvailable)
                        outArr = MetalSparseBackend.SpMM(rowPtr, colIdx, gpuVals, gpuB, rows, k, n);
                    else if (OpenClSparseBackend.IsAvailable)
                        outArr = OpenClSparseBackend.SpMM(rowPtr, colIdx, gpuVals, gpuB, rows, k, n);
                    else if (VulkanSparseBackend.IsAvailable)
                        outArr = VulkanSparseBackend.SpMM(rowPtr, colIdx, gpuVals, gpuB, rows, k, n);
                }

                if (outArr is not null)
                {
                    var dstFloat = (float[])(object)output.GetDataArray();
                    outArr.AsSpan(0, rows * n).CopyTo(dstFloat);
                    _ = k;
                    return output;
                }

                // Tier 1 — CPU SIMD on hardware-accelerated Vector<T>, writing directly into output backing array.
                if (CsrDenseSimd.IsHardwareAccelerated)
                {
                    var dstFloat = (float[])(object)output.GetDataArray();
                    CsrDenseSimd.Multiply(rowPtr, colIdx, rentedVals.AsSpan(0, vLen), rentedB.AsSpan(0, bLen), dstFloat.AsSpan(0, rows * n), rows, n);
                    _ = k;
                    return output;
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(rentedVals);
                ArrayPool<float>.Shared.Return(rentedB);
            }
            // else fall through to scalar tier below.
        }
        if (typeof(T) == typeof(double))
        {
            var dataVec = csr.DataVector;
            int vLen = dataVec.Length;
            int bLen = b.Length;
            double[] rentedVals = ArrayPool<double>.Shared.Rent(vLen);
            double[] rentedB = ArrayPool<double>.Shared.Rent(bLen);
            try
            {
                using (var vLease = dataVec.Lease())
                {
                    ref double vSrc = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(vLease.Span));
                    for (int i = 0; i < vLen; i++) rentedVals[i] = Unsafe.Add(ref vSrc, i);
                }

                using (var bDLease = b.Lease())
                {
                    ref double bSrc = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(bDLease.Span));
                    for (int i = 0; i < bLen; i++) rentedB[i] = Unsafe.Add(ref bSrc, i);
                }

                double[]? outArr = null;

                if (rows * (long)n >= GpuDispatchThreshold
                    && (CudaSparseBackend.IsAvailable || HipCustomSparseBackend.IsAvailable))
                {
                    double[] gpuVals = rentedVals.Length == vLen ? rentedVals : rentedVals.AsSpan(0, vLen).ToArray();
                    double[] gpuB = rentedB.Length == bLen ? rentedB : rentedB.AsSpan(0, bLen).ToArray();
                    if (CudaSparseBackend.IsAvailable)
                        outArr = CudaSparseBackend.SpMM(rowPtr, colIdx, gpuVals, gpuB, rows, k, n);
                    else if (HipCustomSparseBackend.IsAvailable)
                        outArr = HipCustomSparseBackend.SpMM(rowPtr, colIdx, gpuVals, gpuB, rows, k, n);
                }

                if (outArr is not null)
                {
                    var dstDouble = (double[])(object)output.GetDataArray();
                    outArr.AsSpan(0, rows * n).CopyTo(dstDouble);
                    _ = k;
                    return output;
                }

                // Tier 1 — CPU SIMD on hardware-accelerated Vector<T>, writing directly into output backing array.
                if (System.Numerics.Vector.IsHardwareAccelerated)
                {
                    var dstDouble = (double[])(object)output.GetDataArray();
                    CsrDenseSimd.MultiplyDouble(rowPtr, colIdx, rentedVals.AsSpan(0, vLen), rentedB.AsSpan(0, bLen), dstDouble.AsSpan(0, rows * n), rows, n);
                    _ = k;
                    return output;
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(rentedVals);
                ArrayPool<double>.Shared.Return(rentedB);
            }
            // else fall through to the generic scalar tier below.
        }

        var valsT = csr.DataVector;
        using var bSpanLease = b.Lease();
        var bSpan = bSpanLease.Span;
        using var outSpanLease = output.LeaseWritable();
        var outSpan = outSpanLease.Span;
        for (int r = 0; r < rows; r++)
        {
            int rs = rowPtr[r], re = rowPtr[r + 1];
            for (int j = 0; j < n; j++)
            {
                T acc = ops.Zero;
                for (int p = rs; p < re; p++)
                    acc = ops.Add(acc, ops.Multiply(valsT[p], bSpan[colIdx[p] * n + j]));
                outSpan[r * n + j] = acc;
            }
        }
        _ = k;
        return output;
    }

    /// <summary>
    /// Checks a CSR structure against its logical bounds: row pointers start at 0, never decrease and end at or before
    /// <paramref name="nnz"/>, and every referenced column lies in <c>[0, columns)</c>. <see cref="SparseTensor{T}.FromCsr"/>
    /// checks only array lengths, so these coordinates are external input here.
    /// </summary>
    private static void ValidateCsr(int[] rowPtr, int[] colIdx, int nnz, int rows, int columns)
    {
        if (rowPtr.Length != rows + 1)
            throw new ArgumentException($"CSR row pointers length {rowPtr.Length} must be rows + 1 ({rows + 1}).");
        if (rowPtr[0] != 0)
            throw new ArgumentException($"CSR row pointers must start at 0, not {rowPtr[0]}.");
        for (int r = 0; r < rows; r++)
            if (rowPtr[r + 1] < rowPtr[r])
                throw new ArgumentException($"CSR row pointers decrease at row {r} ({rowPtr[r]} > {rowPtr[r + 1]}).");
        int end = rowPtr[rows];
        if (end > nnz || end > colIdx.Length)
            throw new ArgumentException($"CSR row pointers end at {end}, past the {Math.Min(nnz, colIdx.Length)} stored entries.");
        for (int p = 0; p < end; p++)
            if ((uint)colIdx[p] >= (uint)columns)
                throw new ArgumentOutOfRangeException(nameof(colIdx), $"CSR column index {colIdx[p]} at position {p} is outside [0, {columns}).");
    }

    /// <summary>Sparse · dense matvec. Mirrors <c>torch.sparse.mv</c>.</summary>
    public static Tensor<T> SparseSpMV<T>(SparseTensor<T> a, Tensor<T> x)
    {
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (x.Length != a.Columns)
            throw new ArgumentException($"Vector length {x.Length} doesn't match A.Columns {a.Columns}.");

        var ops = MathHelper.GetNumericOperations<T>();
        var csr = a.Format == SparseStorageFormat.Csr ? a : a.ToCsr();
        var rowPtr = csr.RowPointers;
        var colIdx = csr.ColumnIndices;
        var vals = csr.DataVector;
        ValidateCsr(rowPtr, colIdx, vals.Length, a.Rows, a.Columns);
        var output = new Tensor<T>(new[] { a.Rows });

        // Each typed branch leases x itself; the generic lease below them is taken only when no branch returned, so
        // a non-contiguous x is copied into logical order once.
        if (typeof(T) == typeof(float))
        {
            using var vLease = ((Vector<float>)(object)vals).Lease();
            using var xfLease = ((Tensor<float>)(object)x).Lease();
            using var ofLease = ((Tensor<float>)(object)output).LeaseWritable();
            var vf = vLease.Span;
            var xf = xfLease.Span;
            var of = ofLease.Span;
            int nRows = a.Rows;
            for (int r = 0; r < nRows; r++)
            {
                int rs = rowPtr[r], re = rowPtr[r + 1];
                float acc = 0f;
                for (int p = rs; p < re; p++)
                    acc += vf[p] * xf[colIdx[p]];
                of[r] = acc;
            }
            return output;
        }
        if (typeof(T) == typeof(double))
        {
            using var vLease = ((Vector<double>)(object)vals).Lease();
            using var xdLease = ((Tensor<double>)(object)x).Lease();
            using var odLease = ((Tensor<double>)(object)output).LeaseWritable();
            var vd = vLease.Span;
            var xd = xdLease.Span;
            var od = odLease.Span;
            int nRows = a.Rows;
            for (int r = 0; r < nRows; r++)
            {
                int rs = rowPtr[r], re = rowPtr[r + 1];
                double acc = 0.0;
                for (int p = rs; p < re; p++)
                    acc += vd[p] * xd[colIdx[p]];
                od[r] = acc;
            }
            return output;
        }

        using var xSpanLease = x.Lease();
        var xSpan = xSpanLease.Span;
        using var outSpanLease = output.LeaseWritable();
        var outSpan = outSpanLease.Span;
        for (int r = 0; r < a.Rows; r++)
        {
            int rs = rowPtr[r], re = rowPtr[r + 1];
            T acc = ops.Zero;
            for (int p = rs; p < re; p++)
                acc = ops.Add(acc, ops.Multiply(vals[p], xSpan[colIdx[p]]));
            outSpan[r] = acc;
        }
        return output;
    }

    /// <summary>
    /// <c>α · (A · B) + β · C</c> with sparse <paramref name="a"/> and dense
    /// <paramref name="b"/>, <paramref name="c"/>. Mirrors <c>torch.sparse.addmm</c>.
    /// </summary>
    public static Tensor<T> SparseAddMM<T>(Tensor<T> c, SparseTensor<T> a, Tensor<T> b, T alpha, T beta)
    {
        if (c is null) throw new ArgumentNullException(nameof(c));
        var product = SparseMatMul(a, b);
        var ops = MathHelper.GetNumericOperations<T>();
        // Length check alone treated [2,4] and [4,2] as interchangeable
        // and silently added the wrong layout. Require rank + per-axis
        // shape match against the A·B product so a misshaped C surfaces
        // as a clear error rather than producing garbage.
        if (c.Rank != 2 || c._shape[0] != product._shape[0] || c._shape[1] != product._shape[1])
            throw new ArgumentException(
                $"C must be 2-D with shape [{product._shape[0]}, {product._shape[1]}] (matching A·B); " +
                $"got rank {c.Rank} with shape [{string.Join(", ", c._shape)}].",
                nameof(c));
        var output = new Tensor<T>((int[])product._shape.Clone());
        using var pSpanLease = product.Lease();
        var pSpan = pSpanLease.Span;
        using var cSpanLease = c.Lease();
        var cSpan = cSpanLease.Span;
        using var oSpanLease = output.LeaseWritable();
        var oSpan = oSpanLease.Span;
        if (typeof(T) == typeof(float))
        {
            float fa = Unsafe.As<T, float>(ref alpha);
            float fb = Unsafe.As<T, float>(ref beta);
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cSpan));
            ref float oRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(oSpan));
            for (int i = 0; i < oSpan.Length; i++)
                Unsafe.Add(ref oRef, i) = fa * Unsafe.Add(ref pRef, i) + fb * Unsafe.Add(ref cRef, i);
            return output;
        }
        if (typeof(T) == typeof(double))
        {
            double da = Unsafe.As<T, double>(ref alpha);
            double db = Unsafe.As<T, double>(ref beta);
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cSpan));
            ref double oRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(oSpan));
            for (int i = 0; i < oSpan.Length; i++)
                Unsafe.Add(ref oRef, i) = da * Unsafe.Add(ref pRef, i) + db * Unsafe.Add(ref cRef, i);
            return output;
        }
        for (int i = 0; i < oSpan.Length; i++)
            oSpan[i] = ops.Add(ops.Multiply(alpha, pSpan[i]), ops.Multiply(beta, cSpan[i]));
        return output;
    }

    /// <summary>Batched sparse · dense matmul. <paramref name="batchSparse"/>
    /// is treated as a list of per-batch sparse tensors with the same shape.</summary>
    public static Tensor<T> SparseBmm<T>(SparseTensor<T>[] batchSparse, Tensor<T> denseBatch)
    {
        if (batchSparse is null) throw new ArgumentNullException(nameof(batchSparse));
        if (denseBatch is null) throw new ArgumentNullException(nameof(denseBatch));
        if (denseBatch.Rank != 3)
            throw new ArgumentException("denseBatch must be 3-D [batch, k, n].", nameof(denseBatch));
        // Empty batch: indexing batchSparse[0] below would throw an
        // IndexOutOfRangeException with no diagnostic. Reject empty up
        // front with a clear message.
        if (batchSparse.Length == 0)
            throw new ArgumentException("batchSparse must contain at least one sparse tensor.", nameof(batchSparse));
        if (batchSparse.Length != denseBatch._shape[0])
            throw new ArgumentException("Batch dim mismatch between sparse list and dense batch.");

        int batch = batchSparse.Length;
        int outRows = batchSparse[0].Rows;
        int outCols = denseBatch._shape[2];
        int k = batchSparse[0].Columns;
        // Mixed-shape batch: SparseMatMul would throw deep inside the
        // per-batch loop AFTER the output tensor is allocated and
        // partially populated, leaving an invalid result + work
        // wasted. Validate every batch member's shape (and null) up
        // front so the caller fails fast.
        for (int i = 0; i < batch; i++)
        {
            if (batchSparse[i] is null)
                throw new ArgumentException($"batchSparse[{i}] cannot be null.", nameof(batchSparse));
            if (batchSparse[i].Rows != outRows || batchSparse[i].Columns != k)
                throw new ArgumentException(
                    $"All sparse batch members must share shape [{outRows}, {k}]; " +
                    $"batchSparse[{i}] is [{batchSparse[i].Rows}, {batchSparse[i].Columns}].",
                    nameof(batchSparse));
        }
        var output = new Tensor<T>(new[] { batch, outRows, outCols });
        using var outSpanLease = output.LeaseWritable();
        var outSpan = outSpanLease.Span;

        for (int b = 0; b < batch; b++)
        {
            // Slice the batch's dense slab into its own 2-D tensor.
            var slab = new Tensor<T>(new[] { k, outCols });
            using var denseBatchKeep1 = new KeepAliveScope(denseBatch);
            using var slabKeep1 = new KeepAliveScope(slab);
            denseBatch.AsSpanUnmarked().Slice(b * k * outCols, k * outCols).CopyTo(slab.AsWritableSpanUnmarked());
            var prod = SparseMatMul(batchSparse[b], slab);
            using var prodKeep1 = new KeepAliveScope(prod);
            prod.AsSpanUnmarked().CopyTo(outSpan.Slice(b * outRows * outCols, outRows * outCols));
        }
        return output;
    }

    /// <summary>Sums all stored non-zeros (or every entry along an axis if
    /// supplied). Zero entries don't contribute regardless. Mirrors
    /// <c>torch.sparse.sum</c>.</summary>
    public static Tensor<T> SparseSum<T>(SparseTensor<T> a, int? axis = null)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        if (axis is null)
        {
            T acc = ops.Zero;
            using var spanLease = a.DataVector.Lease();
            var span = spanLease.Span;
            for (int i = 0; i < span.Length; i++) acc = ops.Add(acc, span[i]);
            var result = new Tensor<T>(new[] { 1 });
            using var resultKeep1 = new KeepAliveScope(result);
            result.AsWritableSpanUnmarked()[0] = acc;
            return result;
        }
        // Axis-aware sum: dense the answer (PyTorch returns dense for axis-reduced sparse sums).
        var coo = a.ToCoo();
        using var cooValsLease = coo.DataVector.Lease();
        var cooVals = cooValsLease.Span;
        if (axis.Value == 0)
        {
            var sums = new Tensor<T>(new[] { a.Columns });
            using var sLease = sums.LeaseWritable();
            var s = sLease.Span;
            if (typeof(T) == typeof(float))
            {
                using var sfLease = ((Tensor<float>)(object)sums).LeaseWritable();
                using var vfLease = ((Vector<float>)(object)coo.DataVector).Lease();
                var sf = sfLease.Span;
                var vf = vfLease.Span;
                var cols = coo.ColumnIndices;
                for (int k = 0; k < vf.Length; k++)
                    sf[cols[k]] += vf[k];
                return sums;
            }
            if (typeof(T) == typeof(double))
            {
                using var sdLease = ((Tensor<double>)(object)sums).LeaseWritable();
                using var vdLease = ((Vector<double>)(object)coo.DataVector).Lease();
                var sd = sdLease.Span;
                var vd = vdLease.Span;
                var cols = coo.ColumnIndices;
                for (int k = 0; k < vd.Length; k++)
                    sd[cols[k]] += vd[k];
                return sums;
            }
            for (int i = 0; i < s.Length; i++) s[i] = ops.Zero;
            for (int k = 0; k < cooVals.Length; k++)
                s[coo.ColumnIndices[k]] = ops.Add(s[coo.ColumnIndices[k]], cooVals[k]);
            return sums;
        }
        if (axis.Value == 1)
        {
            var sums = new Tensor<T>(new[] { a.Rows });
            using var sLease = sums.LeaseWritable();
            var s = sLease.Span;
            if (typeof(T) == typeof(float))
            {
                using var sfLease = ((Tensor<float>)(object)sums).LeaseWritable();
                using var vfLease = ((Vector<float>)(object)coo.DataVector).Lease();
                var sf = sfLease.Span;
                var vf = vfLease.Span;
                var rowsIdx = coo.RowIndices;
                for (int k = 0; k < vf.Length; k++)
                    sf[rowsIdx[k]] += vf[k];
                return sums;
            }
            if (typeof(T) == typeof(double))
            {
                using var sdLease = ((Tensor<double>)(object)sums).LeaseWritable();
                using var vdLease = ((Vector<double>)(object)coo.DataVector).Lease();
                var sd = sdLease.Span;
                var vd = vdLease.Span;
                var rowsIdx = coo.RowIndices;
                for (int k = 0; k < vd.Length; k++)
                    sd[rowsIdx[k]] += vd[k];
                return sums;
            }
            for (int i = 0; i < s.Length; i++) s[i] = ops.Zero;
            for (int k = 0; k < cooVals.Length; k++)
                s[coo.RowIndices[k]] = ops.Add(s[coo.RowIndices[k]], cooVals[k]);
            return sums;
        }
        throw new ArgumentOutOfRangeException(nameof(axis), $"Axis must be null, 0, or 1; got {axis}.");
    }

    /// <summary>Mean across the same axis surface as <see cref="SparseSum{T}"/>.
    /// PyTorch divides by the dense element count along the axis (zero entries
    /// included), matching <c>torch.sparse.mean</c>.</summary>
    public static Tensor<T> SparseMean<T>(SparseTensor<T> a, int? axis = null)
    {
        var sum = SparseSum(a, axis);
        var ops = MathHelper.GetNumericOperations<T>();
        int divisor = axis is null
            ? a.Rows * a.Columns
            : axis.Value == 0 ? a.Rows
            : axis.Value == 1 ? a.Columns
            : throw new ArgumentOutOfRangeException(nameof(axis));
        using var spanLease = sum.LeaseWritable();
        var span = spanLease.Span;
        T denom = ops.FromDouble(divisor);
        for (int i = 0; i < span.Length; i++) span[i] = ops.Divide(span[i], denom);
        return sum;
    }

    /// <summary>Per-row softmax over the stored non-zeros. Zero entries are
    /// excluded from the softmax (matches <c>torch.sparse.softmax</c>'s
    /// "ignore implicit zeros" semantics — this differs from doing softmax
    /// on the dense tensor which would treat zeros as <c>exp(0) = 1</c>).</summary>
    public static SparseTensor<T> SparseSoftmax<T>(SparseTensor<T> a)
        => SparseSoftmaxCore(a, takeLog: false);

    /// <summary>Log-softmax companion of <see cref="SparseSoftmax{T}"/>.</summary>
    public static SparseTensor<T> SparseLogSoftmax<T>(SparseTensor<T> a)
        => SparseSoftmaxCore(a, takeLog: true);

    private static SparseTensor<T> SparseSoftmaxCore<T>(SparseTensor<T> a, bool takeLog)
    {
        var csr = a.Format == SparseStorageFormat.Csr ? a : a.ToCsr();
        var rowPtr = csr.RowPointers;
        var colIdx = csr.ColumnIndices;
        using var srcLease = csr.DataVector.Lease();
        var src = srcLease.Span;
        var ops = MathHelper.GetNumericOperations<T>();

        var outVals = new T[src.Length];
        int maxRowLen = 0;
        for (int r = 0; r < a.Rows; r++)
        {
            int len = rowPtr[r + 1] - rowPtr[r];
            if (len > maxRowLen) maxRowLen = len;
        }

        double[]? expBuf = maxRowLen > 0 ? ArrayPool<double>.Shared.Rent(maxRowLen) : null;
        try
        {
            if (typeof(T) == typeof(float))
            {
                using var sfLease = ((Vector<float>)(object)csr.DataVector).Lease();
                var sf = sfLease.Span;
                var of = ((float[])(object)outVals).AsSpan();
                for (int r = 0; r < a.Rows; r++)
                {
                    int rs = rowPtr[r], re = rowPtr[r + 1];
                    if (re == rs) continue;
                    float max = sf[rs];
                    for (int p = rs + 1; p < re; p++)
                    {
                        float v = sf[p];
                        if (v > max) max = v;
                    }
                    double sumExp = 0;
                    for (int p = rs; p < re; p++)
                    {
                        double e = Math.Exp(sf[p] - max);
                        if (expBuf is not null) expBuf[p - rs] = e;
                        sumExp += e;
                    }
                    if (takeLog)
                    {
                        double logSum = Math.Log(sumExp);
                        for (int p = rs; p < re; p++)
                            of[p] = (float)((sf[p] - max) - logSum);
                    }
                    else
                    {
                        double invSum = 1.0 / sumExp;
                        for (int p = rs; p < re; p++)
                            of[p] = (float)((expBuf is not null ? expBuf[p - rs] : 0.0) * invSum);
                    }
                }
                return SparseTensor<T>.FromCsr(a.Rows, a.Columns, (int[])rowPtr.Clone(), (int[])colIdx.Clone(), outVals);
            }

            if (typeof(T) == typeof(double))
            {
                using var sdLease = ((Vector<double>)(object)csr.DataVector).Lease();
                var sd = sdLease.Span;
                var od = ((double[])(object)outVals).AsSpan();
                for (int r = 0; r < a.Rows; r++)
                {
                    int rs = rowPtr[r], re = rowPtr[r + 1];
                    if (re == rs) continue;
                    double max = sd[rs];
                    for (int p = rs + 1; p < re; p++)
                    {
                        double v = sd[p];
                        if (v > max) max = v;
                    }
                    double sumExp = 0;
                    for (int p = rs; p < re; p++)
                    {
                        double e = Math.Exp(sd[p] - max);
                        if (expBuf is not null) expBuf[p - rs] = e;
                        sumExp += e;
                    }
                    if (takeLog)
                    {
                        double logSum = Math.Log(sumExp);
                        for (int p = rs; p < re; p++)
                            od[p] = (sd[p] - max) - logSum;
                    }
                    else
                    {
                        double invSum = 1.0 / sumExp;
                        for (int p = rs; p < re; p++)
                            od[p] = (expBuf is not null ? expBuf[p - rs] : 0.0) * invSum;
                    }
                }
                return SparseTensor<T>.FromCsr(a.Rows, a.Columns, (int[])rowPtr.Clone(), (int[])colIdx.Clone(), outVals);
            }

            for (int r = 0; r < a.Rows; r++)
            {
                int rs = rowPtr[r], re = rowPtr[r + 1];
                if (re == rs) continue;
                // Subtract the per-row max for numerical stability before exp.
                T max = src[rs];
                for (int p = rs + 1; p < re; p++)
                    if (ops.GreaterThan(src[p], max)) max = src[p];

                double sumExp = 0;
                for (int p = rs; p < re; p++)
                {
                    double e = Math.Exp(ops.ToDouble(ops.Subtract(src[p], max)));
                    if (expBuf is not null) expBuf[p - rs] = e;
                    sumExp += e;
                }
                double logSum = Math.Log(sumExp);
                for (int p = rs; p < re; p++)
                {
                    if (takeLog)
                        outVals[p] = ops.FromDouble(ops.ToDouble(ops.Subtract(src[p], max)) - logSum);
                    else
                        outVals[p] = ops.FromDouble((expBuf is not null ? expBuf[p - rs] : 0.0) / sumExp);
                }
            }
            return SparseTensor<T>.FromCsr(a.Rows, a.Columns, (int[])rowPtr.Clone(), (int[])colIdx.Clone(), outVals);
        }
        finally
        {
            if (expBuf is not null) ArrayPool<double>.Shared.Return(expBuf);
        }
    }

    /// <summary>Filters <paramref name="dense"/> down to the non-zero
    /// pattern of <paramref name="mask"/>. Returns a sparse tensor that
    /// holds <c>dense[i, j]</c> at every non-zero position of the mask.
    /// Mirrors <c>torch.sparse_mask</c>.</summary>
    public static SparseTensor<T> SparseMask<T>(Tensor<T> dense, SparseTensor<T> mask)
    {
        if (dense.Rank != 2)
            throw new ArgumentException("SparseMask expects a 2-D dense input.", nameof(dense));
        if (dense._shape[0] != mask.Rows || dense._shape[1] != mask.Columns)
            throw new ArgumentException("dense and mask shape mismatch.");

        var coo = mask.ToCoo();
        int nnz = coo.NonZeroCount;
        var rows = (int[])coo.RowIndices.Clone();
        var cols = (int[])coo.ColumnIndices.Clone();
        var vals = new T[nnz];
        using var dSpanLease = dense.Lease();
        var dSpan = dSpanLease.Span;
        int n = dense._shape[1];
        for (int k = 0; k < nnz; k++)
            vals[k] = dSpan[rows[k] * n + cols[k]];
        return new SparseTensor<T>(mask.Rows, mask.Columns, rows, cols, vals);
    }

    /// <summary>
    /// <c>α · (A · B) + β · C</c> sampled at the non-zero pattern of
    /// <paramref name="pattern"/>. Output is sparse with the same pattern.
    /// Mirrors <c>torch.sparse.sampled_addmm</c> — the building block for
    /// sparse-masked attention.
    /// </summary>
    public static SparseTensor<T> SparseSampledAddMM<T>(SparseTensor<T> pattern,
        Tensor<T> a, Tensor<T> b, Tensor<T> c, T alpha, T beta)
    {
        if (a.Rank != 2 || b.Rank != 2 || c.Rank != 2)
            throw new ArgumentException("a, b, c must be 2-D.");
        int m = pattern.Rows, n = pattern.Columns, k = a._shape[1];
        if (a._shape[0] != m || b._shape[0] != k || b._shape[1] != n || c._shape[0] != m || c._shape[1] != n)
            throw new ArgumentException("Shape mismatch for sampled_addmm.");

        var ops = MathHelper.GetNumericOperations<T>();
        var coo = pattern.ToCoo();
        int nnz = coo.NonZeroCount;
        var rows = (int[])coo.RowIndices.Clone();
        var cols = (int[])coo.ColumnIndices.Clone();
        var outVals = new T[nnz];
        using var aSpanLease = a.Lease();
        var aSpan = aSpanLease.Span;
        using var bSpanLease = b.Lease();
        var bSpan = bSpanLease.Span;
        using var cSpanLease = c.Lease();
        var cSpan = cSpanLease.Span;

        for (int p = 0; p < nnz; p++)
        {
            int r = rows[p], col = cols[p];
            T acc = ops.Zero;
            for (int i = 0; i < k; i++)
                acc = ops.Add(acc, ops.Multiply(aSpan[r * k + i], bSpan[i * n + col]));
            T scaled = ops.Multiply(alpha, acc);
            T cVal = cSpan[r * n + col];
            outVals[p] = ops.Add(scaled, ops.Multiply(beta, cVal));
        }
        return new SparseTensor<T>(m, n, rows, cols, outVals);
    }

    /// <summary>
    /// SDDMM (sampled dense-dense matmul), COO-array form: for each pattern entry
    /// <c>(rowIndices[p], colIndices[p])</c> computes
    /// <c>out[p] = Σ_k x[rowIndices[p], k] · y[colIndices[p], k]</c> — i.e. the (i,j) entry of
    /// <c>x · yᵀ</c> sampled only at the supplied pattern. This is the exact primitive the
    /// pattern-preserving sparse·dense-matmul backward needs for dA (x = grad, y = B), and it is
    /// where the previous CPU scalar loop lived. Returns the values aligned with the pattern order.
    /// The GPU tier dispatches to the managed SDDMM kernels (float) when the work clears the
    /// dispatch threshold and a backend is available; otherwise a cache-friendly CPU loop runs.
    /// </summary>
    public static T[] SDDMM<T>(int[] rowIndices, int[] colIndices, Tensor<T> x, Tensor<T> y)
    {
        if (rowIndices is null) throw new ArgumentNullException(nameof(rowIndices));
        if (colIndices is null) throw new ArgumentNullException(nameof(colIndices));
        if (x.Rank != 2 || y.Rank != 2) throw new ArgumentException("x and y must be 2-D.");
        if (rowIndices.Length != colIndices.Length)
            throw new ArgumentException("rowIndices and colIndices must have equal length.");
        int innerK = x._shape[1];
        if (y._shape[1] != innerK)
            throw new ArgumentException($"x inner dim ({innerK}) must match y inner dim ({y._shape[1]}).");
        int nnz = rowIndices.Length;
        var outVals = new T[nnz];
        if (nnz == 0) return outVals;

        // GPU tier (float only — the managed SDDMM kernels are fp32), gated by the same
        // upload/download-vs-compute threshold as SpMM.
        if (typeof(T) == typeof(float) && (long)nnz * innerK >= GpuDispatchThreshold
            && x.IsContiguous && y.IsContiguous)
        {
            var xf = (float[])(object)x.ToArray();
            var yf = (float[])(object)y.ToArray();
            float[]? gpu = null;
            if (CudaSparseBackend.IsAvailable)
                gpu = CudaSparseBackend.SDDMM(rowIndices, colIndices, xf, yf, innerK);
            else if (HipCustomSparseBackend.IsAvailable)
                gpu = HipCustomSparseBackend.SDDMM(rowIndices, colIndices, xf, yf, innerK);
            else if (MpsSparseBackend.IsAvailable)
                gpu = MpsSparseBackend.SDDMM(rowIndices, colIndices, xf, yf, innerK);
            // Metal-native compute (MSL sparse_sddmm) — Apple hosts where MPS isn't wired.
            else if (MetalSparseBackend.IsAvailable)
                gpu = MetalSparseBackend.SDDMM(rowIndices, colIndices, xf, yf, innerK);
            else if (OpenClSparseBackend.IsAvailable)
                gpu = OpenClSparseBackend.SDDMM(rowIndices, colIndices, xf, yf, innerK);
            // Vulkan compute (mobile / cross-vendor / MoltenVK) — portable fallback tier.
            else if (VulkanSparseBackend.IsAvailable)
                gpu = VulkanSparseBackend.SDDMM(rowIndices, colIndices, xf, yf, innerK);
            if (gpu is not null) return (T[])(object)gpu;
        }

        // CPU reference — cache-friendly row-slice loop (contiguous fast path).
        var ops = MathHelper.GetNumericOperations<T>();
        if (x.IsContiguous && y.IsContiguous)
        {
            using var xSpanLease = x.Lease();
            var xSpan = xSpanLease.Span;
            using var ySpanLease = y.Lease();
            var ySpan = ySpanLease.Span;
            if (typeof(T) == typeof(float))
            {
                using var xfLease = ((Tensor<float>)(object)x).Lease();
                using var yfLease = ((Tensor<float>)(object)y).Lease();
                var xf = xfLease.Span;
                var yf = yfLease.Span;
                var of = ((float[])(object)outVals).AsSpan();
                int xRows = x.Shape[0], yRows = y.Shape[0];
                for (int p = 0; p < nnz; p++)
                {
                    int i = rowIndices[p], j = colIndices[p];
                    if ((uint)i >= (uint)xRows)
                        throw new ArgumentOutOfRangeException(nameof(rowIndices), $"Row coordinate {i} is out of range for x with {xRows} rows.");
                    if ((uint)j >= (uint)yRows)
                        throw new ArgumentOutOfRangeException(nameof(colIndices), $"Column coordinate {j} is out of range for y with {yRows} rows.");
                    var xRow = xf.Slice(i * innerK, innerK);
                    var yRow = yf.Slice(j * innerK, innerK);
                    float sum = 0f;
                    for (int k = 0; k < innerK; k++)
                        sum += xRow[k] * yRow[k];
                    of[p] = sum;
                }
                return outVals;
            }
            if (typeof(T) == typeof(double))
            {
                using var xdLease = ((Tensor<double>)(object)x).Lease();
                using var ydLease = ((Tensor<double>)(object)y).Lease();
                var xd = xdLease.Span;
                var yd = ydLease.Span;
                var od = ((double[])(object)outVals).AsSpan();
                int xRows = x.Shape[0], yRows = y.Shape[0];
                for (int p = 0; p < nnz; p++)
                {
                    int i = rowIndices[p], j = colIndices[p];
                    if ((uint)i >= (uint)xRows)
                        throw new ArgumentOutOfRangeException(nameof(rowIndices), $"Row coordinate {i} is out of range for x with {xRows} rows.");
                    if ((uint)j >= (uint)yRows)
                        throw new ArgumentOutOfRangeException(nameof(colIndices), $"Column coordinate {j} is out of range for y with {yRows} rows.");
                    var xRow = xd.Slice(i * innerK, innerK);
                    var yRow = yd.Slice(j * innerK, innerK);
                    double sum = 0.0;
                    for (int k = 0; k < innerK; k++)
                        sum += xRow[k] * yRow[k];
                    od[p] = sum;
                }
                return outVals;
            }
            for (int p = 0; p < nnz; p++)
            {
                int i = rowIndices[p], j = colIndices[p];
                var xRow = xSpan.Slice(i * innerK, innerK);
                var yRow = ySpan.Slice(j * innerK, innerK);
                T sum = ops.Zero;
                for (int k = 0; k < innerK; k++)
                    sum = ops.Add(sum, ops.Multiply(xRow[k], yRow[k]));
                outVals[p] = sum;
            }
        }
        else
        {
            for (int p = 0; p < nnz; p++)
            {
                int i = rowIndices[p], j = colIndices[p];
                T sum = ops.Zero;
                for (int k = 0; k < innerK; k++)
                    sum = ops.Add(sum, ops.Multiply(x[i, k], y[j, k]));
                outVals[p] = sum;
            }
        }
        return outVals;
    }

    /// <summary>
    /// Constructs a sparse tensor with the supplied diagonals.
    /// <paramref name="diagonals"/> is a 2-D dense tensor where row <c>i</c>
    /// is the values for offset <c>offsets[i]</c>; positive offsets are
    /// above the main diagonal, negative below. Mirrors <c>torch.sparse.spdiags</c>.
    /// </summary>
    public static SparseTensor<T> SparseSpDiags<T>(Tensor<T> diagonals, int[] offsets, int rows, int cols)
    {
        if (diagonals.Rank != 2)
            throw new ArgumentException("diagonals must be 2-D.", nameof(diagonals));
        if (offsets.Length != diagonals._shape[0])
            throw new ArgumentException("offsets length must match diagonals row count.", nameof(offsets));

        var ops = MathHelper.GetNumericOperations<T>();
        var rowList = new System.Collections.Generic.List<int>();
        var colList = new System.Collections.Generic.List<int>();
        var valList = new System.Collections.Generic.List<T>();
        using var dSpanLease = diagonals.Lease();
        var dSpan = dSpanLease.Span;
        int diagLen = diagonals._shape[1];

        for (int dRow = 0; dRow < offsets.Length; dRow++)
        {
            int offset = offsets[dRow];
            for (int j = 0; j < diagLen; j++)
            {
                int r, c;
                if (offset >= 0) { r = j; c = j + offset; }
                else { r = j - offset; c = j; }
                if (r < 0 || r >= rows || c < 0 || c >= cols) continue;
                T v = dSpan[dRow * diagLen + j];
                if (ops.Equals(v, ops.Zero)) continue;
                rowList.Add(r);
                colList.Add(c);
                valList.Add(v);
            }
        }
        return new SparseTensor<T>(rows, cols, rowList.ToArray(), colList.ToArray(), valList.ToArray());
    }

    /// <summary>Sparse × sparse matmul producing CSR output (cuSPARSE
    /// SpGEMM semantics). Both inputs auto-convert to CSR on entry.</summary>
    public static SparseTensor<T> SparseSpGeMM<T>(SparseTensor<T> a, SparseTensor<T> b)
    {
        if (a.Columns != b.Rows)
            throw new ArgumentException($"Inner dim mismatch: A cols {a.Columns} vs B rows {b.Rows}.");
        var ops = MathHelper.GetNumericOperations<T>();
        var aCsr = a.Format == SparseStorageFormat.Csr ? a : a.ToCsr();
        var bCsr = b.Format == SparseStorageFormat.Csr ? b : b.ToCsr();
        var aRp = aCsr.RowPointers; var aCi = aCsr.ColumnIndices; var aVals = aCsr.DataVector;
        var bRp = bCsr.RowPointers; var bCi = bCsr.ColumnIndices; var bVals = bCsr.DataVector;

        var rowPtr = new int[a.Rows + 1];
        var rowAcc = new System.Collections.Generic.Dictionary<int, T>();
        var values = new System.Collections.Generic.List<T>();
        var colIdx = new System.Collections.Generic.List<int>();

        for (int r = 0; r < a.Rows; r++)
        {
            rowAcc.Clear();
            for (int p = aRp[r]; p < aRp[r + 1]; p++)
            {
                int aCol = aCi[p];
                T aV = aVals[p];
                for (int q = bRp[aCol]; q < bRp[aCol + 1]; q++)
                {
                    int bCol = bCi[q];
                    T contribution = ops.Multiply(aV, bVals[q]);
                    rowAcc[bCol] = rowAcc.TryGetValue(bCol, out var existing)
                        ? ops.Add(existing, contribution)
                        : contribution;
                }
            }
            int keyCount = rowAcc.Count;
            if (keyCount > 0)
            {
                int[] keys = ArrayPool<int>.Shared.Rent(keyCount);
                try
                {
                    rowAcc.Keys.CopyTo(keys, 0);
                    Array.Sort(keys, 0, keyCount);
                    for (int ki = 0; ki < keyCount; ki++)
                    {
                        int c = keys[ki];
                        var v = rowAcc[c];
                        if (ops.Equals(v, ops.Zero)) continue;
                        values.Add(v);
                        colIdx.Add(c);
                    }
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(keys);
                }
            }
            rowPtr[r + 1] = values.Count;
        }
        return SparseTensor<T>.FromCsr(a.Rows, b.Columns, rowPtr, colIdx.ToArray(), values.ToArray());
    }

    private static Tensor<T> BsrTimesDense<T>(SparseTensor<T> a, Tensor<T> b, Tensor<T> output, Interfaces.INumericOperations<T> ops)
    {
        // Dense BSR×dense: walk by block-row, multiply each non-zero block into
        // the right strip of B, accumulate into the corresponding strip of out.
        int br = a.BlockRowSize, bc = a.BlockColSize;
        int blockSize = br * bc;
        int n = b._shape[1];
        int blockRows = a.Rows / br;
        var src = a.DataVector;
        using var bSpanLease = b.Lease();
        var bSpan = bSpanLease.Span;
        using var outSpanLease = output.LeaseWritable();
        var outSpan = outSpanLease.Span;

        for (int br_i = 0; br_i < blockRows; br_i++)
        {
            int outRowOff = br_i * br;
            for (int p = a.RowPointers[br_i]; p < a.RowPointers[br_i + 1]; p++)
            {
                int blockCol = a.ColumnIndices[p];
                int valOff = p * blockSize;
                int bRowOff = blockCol * bc;
                for (int i = 0; i < br; i++)
                {
                    for (int j = 0; j < n; j++)
                    {
                        T acc = outSpan[(outRowOff + i) * n + j];
                        for (int kk = 0; kk < bc; kk++)
                        {
                            acc = ops.Add(acc, ops.Multiply(
                                src[valOff + i * bc + kk],
                                bSpan[(bRowOff + kk) * n + j]));
                        }
                        outSpan[(outRowOff + i) * n + j] = acc;
                    }
                }
            }
        }
        return output;
    }
}
