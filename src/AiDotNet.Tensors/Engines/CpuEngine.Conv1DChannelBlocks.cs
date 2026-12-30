using System;
using System.Buffers;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    [ThreadStatic] private static int t_conv1DChannelBlockRuns;
    internal static int Conv1DChannelBlockRunsOnThisThread => t_conv1DChannelBlockRuns;

    // A fixed channel-block/tap/channel reduction order exposes adjacent input channels to the
    // GEMM packer. Scratch is independent of waveform length and batch: one shared <=16MiB
    // filter tile, and <=2MiB column/product panels per joined worker. No activation is retained.
    internal static bool TryConv1DChannelBlocks([ReadOnlyOperand] float[] input, int inputOffset, [ReadOnlyOperand] float[] kernel, int kernelOffset,
        float[] output, int outputOffset, int batch, int inChannels, int width, int outChannels,
        int kernelWidth, int stride, int padding, int dilation, int outputWidth, bool splitChannels = true)
    {
        const int channelBlock = 16, aBudget = 4_194_304, workerBudget = 524_288;
        const int maxBatchedOutputWidth = 256, maxBatchedTotalColumns = 4096;
        if (inChannels < channelBlock || kernelWidth <= 1 || width <= 0 || outputWidth <= 0
            || batch <= 0 || outChannels <= 0 || stride <= 0 || dilation <= 0 || padding < 0)
            return false;
        int reduction = checked(inChannels * kernelWidth);
        if (reduction > workerBudget) return false;
        int inputCount = checked(batch * inChannels * width);
        int kernelCount = checked(outChannels * reduction);
        int outputCount = checked(batch * outChannels * outputWidth);
        var destination = output.AsSpan(outputOffset, outputCount);
        if ((ReferenceEquals(input, output) && new ReadOnlySpan<float>(input, inputOffset, inputCount).Overlaps(destination))
            || (ReferenceEquals(kernel, output) && new ReadOnlySpan<float>(kernel, kernelOffset, kernelCount).Overlaps(destination)))
            return false;
#if NET5_0_OR_GREATER
        if (splitChannels && TryConv1DPackedWaveform(input, inputOffset, kernel, kernelOffset, output, outputOffset,
                batch, inChannels, width, outChannels, kernelWidth, stride, padding, dilation, outputWidth))
        {
            t_conv1DChannelBlockRuns++;
            t_conv1DColumnPanelRuns++;
            return true;
        }
#endif
        int rows = Math.Min(outChannels, Math.Max(1, (aBudget / reduction) / 16 * 16));
        int totalColumns = checked(batch * outputWidth);

        // Short/medium-sequence batched Conv1D (e.g. TS2Vec / Audio / TimeSeries with
        // outputWidth <= 256): partition one image per task so each worker writes its
        // [outChannels, outputWidth] GEMM directly into `output` (zero product buffer,
        // zero copy-back, zero per-row division, and full batch parallelism).
        if (batch > 1 && outputWidth <= maxBatchedOutputWidth && rows == outChannels
            && reduction * outputWidth <= workerBudget
            && totalColumns <= maxBatchedTotalColumns)
        {
            int imageWorkers = Math.Min(Math.Max(1, CpuParallelSettings.MaxDegreeOfParallelism), batch);
            var packedFilter = CpuStorageAllocationDiagnostics.RentWorkspace<float>(checked(outChannels * reduction), "workspace.conv1d_channel_block_filter");
            try
            {
                for (int oc = 0; oc < outChannels; oc++)
                {
                    int packedRow = 0;
                    int kBase = kernelOffset + oc * reduction;
                    for (int block = 0; block < inChannels; block += channelBlock)
                    {
                        int blockEnd = Math.Min(inChannels, block + channelBlock);
                        for (int tap = 0; tap < kernelWidth; tap++)
                            for (int channel = block; channel < blockEnd; channel++, packedRow++)
                                packedFilter[oc * reduction + packedRow] = kernel[kBase + channel * kernelWidth + tap];
                    }
                }

                using var filterPackingImg = new BlasManaged.ConvGemmPacking<float>(packedFilter, outChannels, reduction, imageWorkers);
                CpuParallelSettings.ParallelForOrSerial(0, imageWorkers, (long)outChannels * reduction * totalColumns, worker =>
                {
                    using var packing = new BlasManaged.ConvGemmPacking<float>.Worker(filterPackingImg, worker);
                    var options = new BlasManaged.BlasOptions<float>
                    {
                        ConvPacking = packing,
                        NumThreads = imageWorkers == 1 ? 0 : 1,
                        PackingMode = outputWidth % 16 == 0 ? BlasManaged.PackingMode.DisableAutotune : BlasManaged.PackingMode.ForcePackBoth,
                        BetaZero = true,
                    };
                    var panel = CpuStorageAllocationDiagnostics.RentWorkspace<float>(checked(reduction * outputWidth), "workspace.conv1d_channel_block_columns");
                    try
                    {
                        int inImageStride = inChannels * width;
                        int outImageStride = outChannels * outputWidth;
                        for (int image = worker; image < batch; image += imageWorkers)
                        {
                            int imgInBase = inputOffset + image * inImageStride;
                            int row = 0;
                            if (stride == 1)
                            {
                                for (int block = 0; block < inChannels; block += channelBlock)
                                {
                                    int blockEnd = Math.Min(inChannels, block + channelBlock);
                                    for (int tap = 0; tap < kernelWidth; tap++)
                                    {
                                        long first = (long)tap * dilation - padding;
                                        int left = BoundConv1DCeiling(-first, 1, outputWidth);
                                        int right = Math.Max(left, BoundConv1DCeiling(width - first, 1, outputWidth));
                                        int copyLen = right - left;
                                        int srcShift = copyLen > 0 ? (int)(first + left) : 0;
                                        for (int channel = block; channel < blockEnd; channel++, row++)
                                        {
                                            var dst = panel.AsSpan(row * outputWidth, outputWidth);
                                            if (left > 0) dst.Slice(0, left).Clear();
                                            if (copyLen > 0)
                                                new ReadOnlySpan<float>(input, imgInBase + channel * width + srcShift, copyLen).CopyTo(dst.Slice(left, copyLen));
                                            if (right < outputWidth) dst.Slice(right, outputWidth - right).Clear();
                                        }
                                    }
                                }
                            }
                            else
                            {
                                int from = image * outputWidth;
                                for (int block = 0; block < inChannels; block += channelBlock)
                                {
                                    int blockEnd = Math.Min(inChannels, block + channelBlock);
                                    for (int tap = 0; tap < kernelWidth; tap++)
                                        for (int channel = block; channel < blockEnd; channel++, row++)
                                            FillConv1DChannelBlockRow(input, inputOffset, panel.AsSpan(row * outputWidth, outputWidth),
                                                from, outputWidth, inChannels, channel, width, tap, stride, padding, dilation);
                                }
                            }

                            BlasManaged.BlasManaged.Gemm<float>(
                                packedFilter.AsSpan(0, outChannels * reduction), reduction, false,
                                panel.AsSpan(0, reduction * outputWidth), outputWidth, false,
                                output.AsSpan(outputOffset + image * outImageStride, outImageStride), outputWidth,
                                outChannels, outputWidth, reduction, options);
                        }
                    }
                    finally
                    {
                        ArrayPool<float>.Shared.Return(panel);
                    }
                }, deterministicSafe: true);

                t_conv1DChannelBlockRuns++;
                t_conv1DColumnPanelRuns++;
                return true;
            }
            finally { ArrayPool<float>.Shared.Return(packedFilter); }
        }

        int columns = Math.Min(256, Math.Min(workerBudget / reduction, workerBudget / rows));
        if (totalColumns > columns && columns >= 16) columns = columns / 16 * 16;
        columns = Math.Min(columns, totalColumns);
        int blocks = (totalColumns - 1) / columns + 1;
        int workerBudgetCount = Math.Max(1, CpuParallelSettings.MaxDegreeOfParallelism);
        // The default dispatcher can select either packed strategy. Align to both
        // row tiles so a partition cannot turn an interior row into a different tail kernel.
        int bothMr = BlasManaged.BlasManaged.GetEvolutionTuningTile<float>(
            BlasManaged.PackingMode.ForcePackBoth, BlasProvider.IsDeterministicMode).Mr;
        int onlyMr = BlasManaged.BlasManaged.GetEvolutionTuningTile<float>(
            BlasManaged.PackingMode.ForcePackAOnly, BlasProvider.IsDeterministicMode).Mr;
        int divisor = bothMr, remainder = onlyMr;
        while (remainder != 0) { int next = divisor % remainder; divisor = remainder; remainder = next; }
        int rowAlignment = checked(bothMr / divisor * onlyMr);
        bool UsesDeterministicGoto(int m, int n) => BlasProvider.IsDeterministicMode
            && !BlasManaged.BlasManaged.s_disableGotoGemm && !BlasManaged.BlasManaged.s_disableDeterministicGoto
            && BlasManaged.GotoGemmFp32.IsAvailable && BlasManaged.GotoGemmFp32.IsThreadCountInvariant(n)
            && BlasManaged.GotoGemmFp32.PreferShape(m, n, reduction, Environment.ProcessorCount);
        var packedKernel = CpuStorageAllocationDiagnostics.RentWorkspace<float>(checked(rows * reduction), "workspace.conv1d_channel_block_filter");
        try
        {
            for (int rowFrom = 0; rowFrom < outChannels; rowFrom += rows)
            {
                int rowCount = Math.Min(rows, outChannels - rowFrom);
                for (int oc = 0; oc < rowCount; oc++)
                {
                    int packedRow = 0;
                    for (int block = 0; block < inChannels; block += channelBlock)
                        for (int tap = 0; tap < kernelWidth; tap++)
                            for (int channel = block; channel < Math.Min(inChannels, block + channelBlock); channel++, packedRow++)
                                packedKernel[oc * reduction + packedRow] = kernel[kernelOffset + ((rowFrom + oc) * inChannels + channel) * kernelWidth + tap];
                }
                int currentRowFrom = rowFrom;
                // Short time axes expose too few spatial tasks. Partition independent output
                // rows too; aligned boundaries preserve the GEMM microkernels' row grouping.
                // The reduction axis and the pre-existing channel/tap order remain unchanged.
                int taskRows = rowCount;
                // A single spatial task already delegates the full worker budget to GEMM.
                // Preserve that dispatch; only the multi-task/serial-inner gap needs this grid.
                if (splitChannels && blocks > 1 && blocks < workerBudgetCount && rowCount >= 192)
                {
                    int partitions = Math.Min((workerBudgetCount + blocks - 1) / blocks, rowCount / 96);
                    taskRows = Math.Min(rowCount, ((rowCount + partitions * rowAlignment - 1) / (partitions * rowAlignment)) * rowAlignment);
                    // An aligned panel can change from packed GEMM to Goto or back when M
                    // changes. Keep the original row block unless every slice uses the
                    // same deterministic Goto kernel, including the final spatial panel.
                    if (taskRows < rowCount && totalColumns % 16 == 0)
                    {
                        int lastRows = (rowCount - 1) % taskRows + 1;
                        int lastColumns = (totalColumns - 1) % columns + 1;
                        bool PreservesPanelWidths(int m) => UsesDeterministicGoto(m, columns)
                            && (lastColumns == columns || UsesDeterministicGoto(m, lastColumns));
                        if (!PreservesPanelWidths(rowCount) || !PreservesPanelWidths(taskRows)
                            || (lastRows != taskRows && !PreservesPanelWidths(lastRows)))
                            taskRows = rowCount;
                    }
                }
                int rowTasks = (rowCount + taskRows - 1) / taskRows;
                int tasks = checked(blocks * rowTasks);
                int workers = Math.Min(workerBudgetCount, tasks);
                using var filterPacking = blocks > 1
                    ? new BlasManaged.ConvGemmPacking<float>(packedKernel, rowCount, reduction, workers) : null;
                CpuParallelSettings.ParallelForOrSerial(0, workers, (long)rowCount * reduction * totalColumns, worker =>
                {
                    // Match the regular deterministic TensorMatMul dispatch. A logical N-tail
                    // keeps its packed reduction across every bounded panel, including aligned ones.
                    using BlasManaged.ConvGemmPacking<float>.Worker? packing = filterPacking is null ? null
                        : new BlasManaged.ConvGemmPacking<float>.Worker(filterPacking, worker);
                    var options = new BlasManaged.BlasOptions<float>
                    {
                        ConvPacking = packing,
                        NumThreads = workers == 1 ? 0 : 1,
                        PackingMode = totalColumns % 16 == 0 ? BlasManaged.PackingMode.DisableAutotune : BlasManaged.PackingMode.ForcePackBoth,
                        BetaZero = true,
                    };
                    var panel = CpuStorageAllocationDiagnostics.RentWorkspace<float>(checked(reduction * columns), "workspace.conv1d_channel_block_columns");
                    float[]? product = null;
                    try
                    {
                        product = CpuStorageAllocationDiagnostics.RentWorkspace<float>(checked(taskRows * columns), "workspace.conv1d_channel_block_product");
                        for (int task = worker; task < tasks; task += workers)
                        {
                            int rowStart = task / blocks * taskRows;
                            int countRows = Math.Min(taskRows, rowCount - rowStart);
                            int tile = task % blocks;
                            int from = tile * columns, count = Math.Min(columns, totalColumns - from), row = 0;
                            for (int block = 0; block < inChannels; block += channelBlock)
                                for (int tap = 0; tap < kernelWidth; tap++)
                                    for (int channel = block; channel < Math.Min(inChannels, block + channelBlock); channel++, row++)
                                        FillConv1DChannelBlockRow(input, inputOffset, panel.AsSpan(row * count, count),
                                            from, outputWidth, inChannels, channel, width, tap, stride, padding, dilation);
                            BlasManaged.BlasManaged.Gemm<float>(packedKernel.AsSpan(rowStart * reduction, countRows * reduction), reduction, false,
                                panel.AsSpan(0, reduction * count), count, false, product.AsSpan(0, countRows * count), count,
                                countRows, count, reduction, options);
                            for (int oc = 0; oc < countRows; oc++)
                                for (int column = 0; column < count;)
                                {
                                    int flat = from + column, image = flat / outputWidth;
                                    int time = flat - image * outputWidth;
                                    int take = Math.Min(count - column, outputWidth - time);
                                    product.AsSpan(oc * count + column, take).CopyTo(output.AsSpan(
                                        outputOffset + (image * outChannels + currentRowFrom + rowStart + oc) * outputWidth + time, take));
                                    column += take;
                                }
                        }
                    }
                    finally
                    {
                        if (product is not null) ArrayPool<float>.Shared.Return(product);
                        ArrayPool<float>.Shared.Return(panel);
                    }
                }, deterministicSafe: true);
            }
            t_conv1DChannelBlockRuns++;
            // The existing counter covers waveform column-panel executions, including this ordering.
            t_conv1DColumnPanelRuns++;
            return true;
        }
        finally { ArrayPool<float>.Shared.Return(packedKernel); }
    }

    // Each batch segment has a single contiguous valid interval. Divide only at batch/padding
    // boundaries; the stride-one body copies the input plane without per-element index arithmetic.
    private static void FillConv1DChannelBlockRow([ReadOnlyOperand] float[] input, int inputOffset, Span<float> destination,
        int from, int outputWidth, int inChannels, int channel, int width, int tap, int stride, int padding, int dilation)
    {
        for (int column = 0; column < destination.Length;)
        {
            int flat = from + column, image = flat / outputWidth;
            int time = flat - image * outputWidth;
            int take = Math.Min(destination.Length - column, outputWidth - time);
            long first = (long)time * stride - padding + (long)tap * dilation;
            int left = BoundConv1DCeiling(-first, stride, take);
            int right = Math.Max(left, BoundConv1DCeiling(width - first, stride, take));
            destination.Slice(column, left).Clear();
            destination.Slice(column + right, take - right).Clear();
            if (right > left)
            {
                int source = inputOffset + (image * inChannels + channel) * width + (int)(first + (long)left * stride);
                var valid = destination.Slice(column + left, right - left);
                if (stride == 1) new ReadOnlySpan<float>(input, source, valid.Length).CopyTo(valid);
                else
                    for (int index = 0; index < valid.Length; index++, source += stride)
                        valid[index] = input[source];
            }
            column += take;
        }
    }

    private static int BoundConv1DCeiling(long numerator, int denominator, int upper)
    {
        if (numerator <= 0) return 0;
        long quotient = (numerator + denominator - 1) / denominator;
        return quotient >= upper ? upper : (int)quotient;
    }
}
