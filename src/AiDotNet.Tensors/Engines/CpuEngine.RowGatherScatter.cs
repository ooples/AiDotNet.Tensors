using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

// Row gather / in-place row scatter at 64-bit row ids, skipping ids outside the table: the sparse-embedding update's
// gather -> dense engine math -> scatter, in O(k * rowSize) rather than the O(vocab * rowSize) of a full-table copy.
public partial class CpuEngine
{
    /// <summary>Rows of <paramref name="table"/> at <paramref name="rows"/>; see
    /// <see cref="TensorDataEngineExtensions.TensorGatherRows{T}"/>.</summary>
    public virtual Tensor<T> TensorGatherRows<T>(Tensor<T> table, Tensor<long> rows)
    {
        var (vocab, rowSize, outShape) = GatherRowsShape(table, rows);
        bool recording = GradientRecording.IsRecording<T>();
        var result = new Tensor<T>(outShape);
        if (recording)
        {
            var ids = ReadAll(rows);
            if (ids.Length > 0 && rowSize > 0)
            {
                GatherRowsCopy(table, ids, result, vocab, rowSize);
            }
            RecordGatherRows(result, table, ids);
            return result;
        }

        if (rows.Length > 0 && rowSize > 0)
        {
            var ids = ReadAll(rows);
            GatherRowsCopy(table, ids, result, vocab, rowSize);
        }
        return result;
    }

    private static void GatherRowsCopy<T>(Tensor<T> table, long[] ids, Tensor<T> result, int vocab, int rowSize)
    {
        var dstArr = result.GetDataArray();
        if (table.IsContiguous && table.GetCpuBackingForStridedRead(out int srcOff) is { } srcArr)
        {
            CpuParallelSettings.ParallelForOrSerial(0, ids.Length, (long)ids.Length * rowSize, k =>
            {
                long row = ids[k];
                if (row < 0 || row >= vocab) return;
                Array.Copy(srcArr, srcOff + (int)row * rowSize, dstArr, k * rowSize, rowSize);
            }, deterministicSafe: true);
            return;
        }

        using var source = table.Lease();
        var src = source.Span;
        var dst = dstArr.AsSpan();
        for (int k = 0; k < ids.Length; k++)
        {
            long row = ids[k];
            if (row < 0 || row >= vocab) continue;   // the result is zero-initialised
            src.Slice((int)row * rowSize, rowSize).CopyTo(dst.Slice(k * rowSize, rowSize));
        }
    }

    /// <summary>Records the gather's tape node (the table; the ids are saved state).</summary>
    private protected static void RecordGatherRows<T>(Tensor<T> result, Tensor<T> table, long[] ids) =>
        DifferentiableOps.RecordIfActive("GatherRows", result, new[] { table }, GatherRowsBackward<T>, new object[] { ids });

    /// <summary>Writes <paramref name="source"/>'s rows into <paramref name="table"/> at <paramref name="rows"/>; see
    /// <see cref="TensorDataEngineExtensions.TensorScatterRowsInPlace{T}"/>.</summary>
    public virtual void TensorScatterRowsInPlace<T>(Tensor<T> table, Tensor<long> rows, Tensor<T> source)
    {
        if (table is null) throw new ArgumentNullException(nameof(table));
        if (rows is null) throw new ArgumentNullException(nameof(rows));
        if (source is null) throw new ArgumentNullException(nameof(source));
        if (table.Rank < 1) throw new ArgumentException("The table needs at least one dimension [vocab, ...].", nameof(table));
        int vocab = table._shape[0];
        int rowSize = vocab == 0 ? 1 : table.Length / vocab;
        if (vocab == 0)
            for (int d = 1; d < table.Rank; d++) rowSize *= table._shape[d];
        if ((long)rows.Length * rowSize > int.MaxValue)
            throw new ArgumentException("The gathered rows hold more than int.MaxValue elements.", nameof(rows));

        int expectedRank = rows.Rank + table.Rank - 1;
        bool shapeMatch = source._shape.Length == expectedRank;
        if (shapeMatch)
        {
            for (int d = 0; d < rows.Rank; d++)
            {
                if (source._shape[d] != rows._shape[d]) { shapeMatch = false; break; }
            }
        }
        if (shapeMatch)
        {
            for (int d = 1; d < table.Rank; d++)
            {
                if (source._shape[rows.Rank + d - 1] != table._shape[d]) { shapeMatch = false; break; }
            }
        }
        if (!shapeMatch)
        {
            var (_, _, expected) = GatherRowsShape(table, rows);
            throw new ArgumentException($"source must have shape [{string.Join(", ", expected)}] (rows' shape, then the table's row shape); got [{string.Join(", ", source._shape)}].", nameof(source));
        }

        if (table.IsSparse) throw new InvalidOperationException("Row scatter into a SparseTensor is not supported.");
        // A broadcast (zero-stride) or otherwise self-overlapping view would write unselected rows too.
        table.EnsureNonOverlappingWritableLayout();
        if (rows.Length == 0 || rowSize == 0) return;
        // A source sharing the table's storage (the table itself, or a view of it) would read rows this scatter has
        // already overwritten: copy it first, so every row written is the source's value before the call.
        source = SnapshotIfAliased(table, source);
        using var rowLease = rows.Lease();
        var ids = rowLease.Span;
        using var sourceLease = source.Lease();
        var src = sourceLease.Span;
        if (table.IsContiguous)
        {
            using var lease = table.LeaseWritable();
            var dst = lease.Span;
            for (int k = 0; k < ids.Length; k++)
            {
                long row = ids[k];
                if (row < 0 || row >= vocab) continue;
                src.Slice(k * rowSize, rowSize).CopyTo(dst.Slice((int)row * rowSize, rowSize));
            }
            // The lease does not bump the version: an in-place write must, or a cached device copy (and a tape's
            // saved-tensor check) would keep the old rows.
            table.IncrementVersion();
            return;
        }
        // A strided view: each element goes to its storage slot.
        var storage = table.RawWritableStorageSpan;
        for (int k = 0; k < ids.Length; k++)
        {
            long row = ids[k];
            if (row < 0 || row >= vocab) continue;
            int at = (int)row * rowSize;
            for (int j = 0; j < rowSize; j++) storage[table.LogicalToStorageIndex(at + j)] = src[k * rowSize + j];
        }
        table.IncrementVersion();
    }

    /// <summary><paramref name="source"/>, or a private copy of it when it shares <paramref name="table"/>'s storage.</summary>
    private protected static Tensor<T> SnapshotIfAliased<T>(Tensor<T> table, Tensor<T> source) =>
        ReferenceEquals(source.StorageIdentity, table.StorageIdentity) ? source.Clone() : source;

    /// <summary>(vocabulary, elements per row, gathered shape = rows' shape then the table's row shape).</summary>
    internal static (int Vocab, int RowSize, int[] GatheredShape) GatherRowsShape<T>(Tensor<T> table, Tensor<long> rows)
    {
        if (table is null) throw new ArgumentNullException(nameof(table));
        if (rows is null) throw new ArgumentNullException(nameof(rows));
        if (table.Rank < 1) throw new ArgumentException("The table needs at least one dimension [vocab, ...].", nameof(table));
        int vocab = table._shape[0];
        int rowSize = vocab == 0 ? 1 : table.Length / vocab;
        if (vocab == 0)
            for (int d = 1; d < table.Rank; d++) rowSize *= table._shape[d];
        var shape = new int[rows.Rank + table.Rank - 1];
        Array.Copy(rows._shape, shape, rows.Rank);
        Array.Copy(table._shape, 1, shape, rows.Rank, table.Rank - 1);
        if ((long)rows.Length * rowSize > int.MaxValue)
            throw new ArgumentException("The gathered rows hold more than int.MaxValue elements.", nameof(rows));
        return (vocab, rowSize, shape);
    }

    private const int MinParallelClearChunkElements = 65536;
    private const int MaxScatterRowPartitions = 16;

    /// <summary>
    /// Backward of <see cref="TensorGatherRows{T}"/>: the table's gradient is zero except at the gathered rows, which
    /// accumulate their output rows' gradients (a row gathered twice gets both): an index-add of the in-range rows.
    /// </summary>
    internal static void GatherRowsBackward<T>(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var table = inputs[0];
        if (!DifferentiableOps.IsGradientRequired(table)) return;
        var ids = (long[])savedState[0];
        int vocab = table._shape[0];
        int rowSize = vocab == 0 ? 0 : table.Length / vocab;

        // Direct host zero-copy scatter-add into grads[table]: avoids allocating a second [vocab, rowSize]
        // table and avoids TensorIndexSelect + TensorIndexAdd temporary copies (~100 MB/call saved on 32k x 768).
        // Skip when createGraph is active so higher-order differentiation records index-select/index-add on the tape.
        if (!DifferentiableOps._isBackwardCreateGraph
            && engine.Is<CpuEngine>() && !IsDeviceResident(table) && !IsDeviceResident(gradOutput)
            && (typeof(T) == typeof(float) || typeof(T) == typeof(double)))
        {
            var direct = DifferentiableOps.TryGetDirectGradTarget(grads, table, engine, out bool overwrite, gradOutput);
            if (direct is not null && direct.IsContiguous && !IsDeviceResident(direct)
                && direct.GetCpuBackingForContiguousWrite(out int dstOff) is { } directArr)
            {
                if (overwrite)
                    ParallelClearArray(directArr, dstOff, direct.Length);
                if (ids.Length > 0 && rowSize > 0)
                    AccumulateGatherRowsDirect(gradOutput, ids, directArr, dstOff, vocab, rowSize);
                direct.IncrementVersion();
                if (overwrite)
                    DifferentiableOps.CommitDirectGradWrite(grads, table, direct);
                return;
            }

            var target = TensorAllocator.RentUninitialized<T>((int[])table._shape.Clone());
            if (target.GetCpuBackingForContiguousWrite(out int newOff) is { } newArr)
            {
                ParallelClearArray(newArr, newOff, target.Length);
                if (ids.Length > 0 && rowSize > 0)
                    AccumulateGatherRowsDirect(gradOutput, ids, newArr, newOff, vocab, rowSize);
                target.IncrementVersion();
            }
            DifferentiableOps.AccumulateGrad(grads, table, target, engine);
            return;
        }

        // Direct 6-GPU backend path (CUDA, HIP, Metal, OpenCL, Vulkan, WebGpu): uses IResidentIndexBackend.ScatterAddRows
        // directly on device without allocating a [vocab, rowSize] zero tensor on host CPU or uploading it to GPU.
        if (!DifferentiableOps._isBackwardCreateGraph
            && typeof(T) == typeof(float)
            && engine.As<DirectGpuTensorEngine>() is { } gpuEngine
            && rowSize > 0)
        {
            var keptPosGpu = new List<int>(ids.Length);
            var keptRowsGpu = new List<int>(ids.Length);
            bool allInRange = true;
            for (int k = 0; k < ids.Length; k++)
            {
                if (ids[k] < 0 || ids[k] >= vocab)
                {
                    allInRange = false;
                    continue;
                }
                keptPosGpu.Add(k);
                keptRowsGpu.Add((int)ids[k]);
            }
            if (keptRowsGpu.Count > 0)
            {
                var flat = engine.Reshape(gradOutput, new[] { ids.Length, rowSize });
                var source = allInRange
                    ? flat
                    : engine.TensorIndexSelect(flat, new Tensor<int>(keptPosGpu.ToArray(), new[] { keptPosGpu.Count }), 0);
                if (!source.IsContiguous) source = source.Contiguous();
                var gpuGrad = gpuEngine.TryIndexSelectBackwardOnDevice(
                    new[] { vocab, rowSize }, 0, new Tensor<int>(keptRowsGpu.ToArray(), new[] { keptRowsGpu.Count }), source);
                if (gpuGrad is not null)
                {
                    DifferentiableOps.AccumulateGrad(grads, table, engine.Reshape(gpuGrad, (int[])table._shape.Clone()), engine);
                    return;
                }
            }
        }

        var keptPositions = new List<int>(ids.Length);
        var keptRows = new List<int>(ids.Length);
        for (int k = 0; k < ids.Length; k++)
        {
            if (ids[k] < 0 || ids[k] >= vocab) continue;
            keptPositions.Add(k);
            keptRows.Add((int)ids[k]);
        }
        var zeros = new Tensor<T>(new[] { vocab, rowSize });
        Tensor<T> grad = zeros;
        if (keptRows.Count > 0 && rowSize > 0)
        {
            var flat = engine.Reshape(gradOutput, new[] { ids.Length, rowSize });
            var picked = engine.TensorIndexSelect(flat, new Tensor<int>(keptPositions.ToArray(), new[] { keptPositions.Count }), 0);
            grad = engine.TensorIndexAdd(zeros, 0, new Tensor<int>(keptRows.ToArray(), new[] { keptRows.Count }), picked);
        }
        DifferentiableOps.AccumulateGrad(grads, table, engine.Reshape(grad, (int[])table._shape.Clone()), engine);
    }

    private static void ParallelClearArray<T>(T[] array, int offset, int length)
    {
        if (length <= 0) return;
        int chunkLen = Math.Max(MinParallelClearChunkElements, (length + Environment.ProcessorCount - 1) / Environment.ProcessorCount);
        int nChunks = (length + chunkLen - 1) / chunkLen;
        if (nChunks >= 2)
        {
            CpuParallelSettings.ParallelForOrSerial(0, nChunks, length, ch =>
            {
                int s = ch * chunkLen;
                int c = Math.Min(chunkLen, length - s);
                if (c > 0) Array.Clear(array, offset + s, c);
            }, deterministicSafe: true);
        }
        else
        {
            Array.Clear(array, offset, length);
        }
    }

    private static void AccumulateGatherRowsDirect<T>(
        Tensor<T> gradOutput, long[] ids, T[] dstArr, int dstOff, int vocab, int rowSize)
    {
        if (ids.Length == 0 || rowSize == 0) return;
        var gContig = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
        var srcArr = gContig.GetCpuBackingForStridedRead(out int srcOff);
        if (srcArr is null)
        {
            srcArr = ReadOnlyKernelArray.Of(gContig.ReadFlattened());
            srcOff = 0;
        }

        if (srcArr is float[] srcF && dstArr is float[] dstF)
        {
            int vecW = System.Numerics.Vector<float>.Count;
            long work = (long)ids.Length * rowSize;
            int partitions = Math.Min(MaxScatterRowPartitions, Math.Min(Environment.ProcessorCount, vocab));
            if (partitions >= 2 && work >= MinParallelClearChunkElements)
            {
                int rowsPerPart = (int)(((long)vocab + partitions - 1) / partitions);
                int actualParts = (int)(((long)vocab + rowsPerPart - 1) / rowsPerPart);
                CpuParallelSettings.ParallelForOrSerial(0, actualParts, work, p =>
                {
                    int rStart = p * rowsPerPart;
                    int rEnd = Math.Min(vocab, rStart + rowsPerPart);
                    for (int k = 0; k < ids.Length; k++)
                    {
                        long row = ids[k];
                        if (row < rStart || row >= rEnd) continue;
                        int s = srcOff + k * rowSize;
                        int d = dstOff + (int)row * rowSize;
                        int j = 0;
                        for (; j + vecW <= rowSize; j += vecW)
                            (new System.Numerics.Vector<float>(dstF, d + j) + new System.Numerics.Vector<float>(srcF, s + j)).CopyTo(dstF, d + j);
                        for (; j < rowSize; j++)
                            dstF[d + j] += srcF[s + j];
                    }
                }, deterministicSafe: true);
            }
            else
            {
                for (int k = 0; k < ids.Length; k++)
                {
                    long row = ids[k];
                    if (row < 0 || row >= vocab) continue;
                    int s = srcOff + k * rowSize;
                    int d = dstOff + (int)row * rowSize;
                    int j = 0;
                    for (; j + vecW <= rowSize; j += vecW)
                        (new System.Numerics.Vector<float>(dstF, d + j) + new System.Numerics.Vector<float>(srcF, s + j)).CopyTo(dstF, d + j);
                    for (; j < rowSize; j++)
                        dstF[d + j] += srcF[s + j];
                }
            }
        }
        else if (srcArr is double[] srcD && dstArr is double[] dstD)
        {
            int vecW = System.Numerics.Vector<double>.Count;
            long work = (long)ids.Length * rowSize;
            int partitions = Math.Min(MaxScatterRowPartitions, Math.Min(Environment.ProcessorCount, vocab));
            if (partitions >= 2 && work >= MinParallelClearChunkElements)
            {
                int rowsPerPart = (int)(((long)vocab + partitions - 1) / partitions);
                int actualParts = (int)(((long)vocab + rowsPerPart - 1) / rowsPerPart);
                CpuParallelSettings.ParallelForOrSerial(0, actualParts, work, p =>
                {
                    int rStart = p * rowsPerPart;
                    int rEnd = Math.Min(vocab, rStart + rowsPerPart);
                    for (int k = 0; k < ids.Length; k++)
                    {
                        long row = ids[k];
                        if (row < rStart || row >= rEnd) continue;
                        int s = srcOff + k * rowSize;
                        int d = dstOff + (int)row * rowSize;
                        int j = 0;
                        for (; j + vecW <= rowSize; j += vecW)
                            (new System.Numerics.Vector<double>(dstD, d + j) + new System.Numerics.Vector<double>(srcD, s + j)).CopyTo(dstD, d + j);
                        for (; j < rowSize; j++)
                            dstD[d + j] += srcD[s + j];
                    }
                }, deterministicSafe: true);
            }
            else
            {
                for (int k = 0; k < ids.Length; k++)
                {
                    long row = ids[k];
                    if (row < 0 || row >= vocab) continue;
                    int s = srcOff + k * rowSize;
                    int d = dstOff + (int)row * rowSize;
                    int j = 0;
                    for (; j + vecW <= rowSize; j += vecW)
                        (new System.Numerics.Vector<double>(dstD, d + j) + new System.Numerics.Vector<double>(srcD, s + j)).CopyTo(dstD, d + j);
                    for (; j < rowSize; j++)
                        dstD[d + j] += srcD[s + j];
                }
            }
        }
    }
}
