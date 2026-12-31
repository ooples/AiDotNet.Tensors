using System;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    // Repeating one axis repeats whole contiguous slabs. For [B,1,C] -> [B,L,C] the
    // slab has C elements. For [1,L,C] -> [B,L,C] it contains the whole input.
    // Consecutive singleton axes form one run of the same slab. For example,
    // [B,C,1,1] -> [B,C,H,W] repeats each channel's value H * W times.
    internal static bool TryGetTileSlab(int[] input, int[] output, out int width, out int repeats)
    {
        width = 1;
        repeats = 1;
        if (input.Length != output.Length) return false;
        bool contiguousSingletons = true;
        for (int d = input.Length - 1; d >= 0; d--)
        {
            if (input[d] <= 0 || output[d] <= 0) return false;
            if (repeats == 1) width *= input[d];
            else if (input[d] != 1) contiguousSingletons = false;
            if (input[d] == output[d]) continue;
            if (!contiguousSingletons || output[d] % input[d] != 0) return false;
            repeats *= output[d] / input[d];
            contiguousSingletons = input[d] == 1;
        }
        return true;
    }

    private static bool TryCopyTileInto<T>(Tensor<T> source, Tensor<T> destination, int[] expectedShape)
    {
        if (source.IsSparse || destination.IsSparse || !source.IsContiguous || !destination.IsContiguous
            || !destination._shape.AsSpan().SequenceEqual(expectedShape)) return false;

        int rank = source._shape.Length;
        if (rank != expectedShape.Length) return false;

        using var output = destination.LeaseWritable();
        using var input = source.Lease();
        if (input.Span.Overlaps(output.Span)) return false;

        const int tileParallelElementThreshold = 65536;
        if (TryGetTileSlab(source._shape, expectedShape, out int width, out int repeats))
        {
            int targetWidth = width * repeats;
            int outerCount = source.Length / width;
            var srcMem = source.ReadOnlyDataUnmarked;
            var dstMem = destination.DataUnmarked;

            if (outerCount > 1 && destination.Length >= tileParallelElementThreshold)
            {
                CpuParallelSettings.ParallelForOrSerial(0, outerCount, destination.Length, b =>
                {
                    var srcSpan = srcMem.Span;
                    var dstSpan = dstMem.Span;
                    var block = dstSpan.Slice(b * targetWidth, targetWidth);
                    if (width == 1)
                    {
                        block.Fill(srcSpan[b]);
                        return;
                    }
                    srcSpan.Slice(b * width, width).CopyTo(block);
                    for (int filled = width; filled < targetWidth;)
                    {
                        int count = Math.Min(filled, targetWidth - filled);
                        block.Slice(0, count).CopyTo(block.Slice(filled));
                        filled += count;
                    }
                });
            }
            else if (outerCount == 1 && repeats > 1 && destination.Length >= tileParallelElementThreshold)
            {
                if (width == 1)
                {
                    output.Span.Slice(0, targetWidth).Fill(input.Span[0]);
                }
                else
                {
                    CpuParallelSettings.ParallelForOrSerial(0, repeats, destination.Length, r =>
                    {
                        srcMem.Span.Slice(0, width).CopyTo(dstMem.Span.Slice(r * width, width));
                    });
                }
            }
            else
            {
                for (int src = 0, dst = 0; src < source.Length; src += width, dst += targetWidth)
                {
                    var block = output.Span.Slice(dst, targetWidth);
                    if (width == 1)
                    {
                        block.Fill(input.Span[src]);
                        continue;
                    }
                    input.Span.Slice(src, width).CopyTo(block);
                    for (int filled = width; filled < targetWidth;)
                    {
                        int count = Math.Min(filled, targetWidth - filled);
                        block.Slice(0, count).CopyTo(block.Slice(filled));
                        filled += count;
                    }
                }
            }
            destination.IncrementVersion();
            return true;
        }

        // General multi-axis tile/broadcast: avoid per-element modulo/division by copying/filling
        // innermost contiguous runs in parallel across outer rows.
        if (destination.Length == 0 || source.Length == 0)
        {
            destination.IncrementVersion();
            return true;
        }

        var inShape = source._shape;
        var outShape = expectedShape;
        for (int d = 0; d < rank; d++)
        {
            if (inShape[d] <= 0 || outShape[d] <= 0 || outShape[d] % inShape[d] != 0)
                return false;
        }

        int lastAxis = rank - 1;
        bool innerBroadcast = inShape[lastAxis] == 1 && outShape[lastAxis] > 1;
        int innerOutLen = outShape[lastAxis];
        int innerInLen = inShape[lastAxis];
        int totalRows = destination.Length / innerOutLen;

        // Precompute input strides for axes 0..lastAxis-1
        var inStrides = new int[rank];
        inStrides[lastAxis] = 1;
        for (int d = lastAxis - 1; d >= 0; d--)
            inStrides[d] = inStrides[d + 1] * inShape[d + 1];

        var srcMemGen = source.ReadOnlyDataUnmarked;
        var dstMemGen = destination.DataUnmarked;

        if (innerBroadcast)
        {
            CpuParallelSettings.ParallelForOrSerial(0, totalRows, destination.Length, row =>
            {
                int rem = row;
                int srcIdx = 0;
                for (int d = lastAxis - 1; d >= 0; d--)
                {
                    int coord = rem % outShape[d];
                    rem /= outShape[d];
                    srcIdx += (coord % inShape[d]) * inStrides[d];
                }
                T val = srcMemGen.Span[srcIdx];
                dstMemGen.Span.Slice(row * innerOutLen, innerOutLen).Fill(val);
            });
        }
        else
        {
            int innerRepeats = innerOutLen / innerInLen;
            CpuParallelSettings.ParallelForOrSerial(0, totalRows, destination.Length, row =>
            {
                int rem = row;
                int srcBase = 0;
                for (int d = lastAxis - 1; d >= 0; d--)
                {
                    int coord = rem % outShape[d];
                    rem /= outShape[d];
                    srcBase += (coord % inShape[d]) * inStrides[d];
                }
                var dstRow = dstMemGen.Span.Slice(row * innerOutLen, innerOutLen);
                srcMemGen.Span.Slice(srcBase, innerInLen).CopyTo(dstRow);
                for (int filled = innerInLen; filled < innerOutLen;)
                {
                    int count = Math.Min(filled, innerOutLen - filled);
                    dstRow.Slice(0, count).CopyTo(dstRow.Slice(filled));
                    filled += count;
                }
            });
        }

        destination.IncrementVersion();
        return true;
    }
}
