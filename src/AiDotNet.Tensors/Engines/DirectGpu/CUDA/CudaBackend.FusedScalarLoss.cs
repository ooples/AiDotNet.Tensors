using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

public sealed partial class CudaBackend : IFusedScalarLossBackend
{
    private const int ScalarLossMaxBlocks = 256;
    private readonly object _scalarLossLock = new();
    private IGpuBuffer? _scalarLossPartials;
    private IGpuBuffer? _scalarLossOut;

    private IGpuBuffer GetScalarLossPartials(int minSize)
    {
        if (_scalarLossPartials is not null && _scalarLossPartials.Size >= minSize)
            return _scalarLossPartials;
        var old = _scalarLossPartials;
        _scalarLossPartials = null;
        old?.Dispose();
        _scalarLossPartials = AllocateBuffer(Math.Max(minSize, ScalarLossMaxBlocks));
        return _scalarLossPartials;
    }

    private IGpuBuffer GetScalarLossOut()
    {
        return _scalarLossOut ??= AllocateBuffer(1);
    }

    private void DisposeScalarLossScratch()
    {
        lock (_scalarLossLock)
        {
            var partials = _scalarLossPartials;
            _scalarLossPartials = null;
            partials?.Dispose();

            var output = _scalarLossOut;
            _scalarLossOut = null;
            output?.Dispose();
        }
    }

    private unsafe void LaunchScalarMeanFromPartials(IGpuBuffer partials, IGpuBuffer outputScalar, int count, float invTotal)
    {
        if (!_kernelCache.TryGetValue("scalar_mean_from_partials", out var reduceKernel))
            throw new GpuCapabilityUnavailableException("CUDA kernel not found: scalar_mean_from_partials");

        IntPtr partPtr = partials.Handle;
        IntPtr outPtr = outputScalar.Handle;
        void** args = stackalloc void*[4];
        args[0] = &partPtr;
        args[1] = &outPtr;
        args[2] = &count;
        args[3] = &invTotal;
        LaunchKernel(reduceKernel, 1, DefaultBlockSize, args);
    }

    internal unsafe void MseLossScalar(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer outputScalar, int size)
    {
        if (!_kernelCache.TryGetValue("mse_loss_reduce_sum", out var kernel))
            throw new GpuCapabilityUnavailableException("CUDA kernel not found: mse_loss_reduce_sum");

        lock (_scalarLossLock)
        {
            using var _ = PushContext();
            int numBlocks = Math.Min(ScalarLossMaxBlocks, (size + DefaultBlockSize - 1) / DefaultBlockSize);
            if (numBlocks < 1) numBlocks = 1;
            var partials = GetScalarLossPartials(numBlocks);

            IntPtr pPtr = predictions.Handle;
            IntPtr tPtr = targets.Handle;
            IntPtr partPtr = partials.Handle;
            void** args = stackalloc void*[4];
            args[0] = &pPtr;
            args[1] = &tPtr;
            args[2] = &partPtr;
            args[3] = &size;
            LaunchKernel(kernel, (uint)numBlocks, DefaultBlockSize, args);

            LaunchScalarMeanFromPartials(partials, outputScalar, numBlocks, 1.0f / size);
        }
    }

    internal unsafe void HuberLossScalar(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer outputScalar, int size, float delta)
    {
        if (!_kernelCache.TryGetValue("huber_loss_reduce_sum", out var kernel))
            throw new GpuCapabilityUnavailableException("CUDA kernel not found: huber_loss_reduce_sum");

        lock (_scalarLossLock)
        {
            using var _ = PushContext();
            int numBlocks = Math.Min(ScalarLossMaxBlocks, (size + DefaultBlockSize - 1) / DefaultBlockSize);
            if (numBlocks < 1) numBlocks = 1;
            var partials = GetScalarLossPartials(numBlocks);

            IntPtr pPtr = predictions.Handle;
            IntPtr tPtr = targets.Handle;
            IntPtr partPtr = partials.Handle;
            void** args = stackalloc void*[5];
            args[0] = &pPtr;
            args[1] = &tPtr;
            args[2] = &partPtr;
            args[3] = &size;
            args[4] = &delta;
            LaunchKernel(kernel, (uint)numBlocks, DefaultBlockSize, args);

            LaunchScalarMeanFromPartials(partials, outputScalar, numBlocks, 1.0f / size);
        }
    }

    internal unsafe void BceWithLogitsLossScalar(IGpuBuffer logits, IGpuBuffer targets, IGpuBuffer outputScalar, int size)
    {
        if (!_kernelCache.TryGetValue("bce_with_logits_loss_reduce_sum", out var kernel))
            throw new GpuCapabilityUnavailableException("CUDA kernel not found: bce_with_logits_loss_reduce_sum");

        lock (_scalarLossLock)
        {
            using var _ = PushContext();
            int numBlocks = Math.Min(ScalarLossMaxBlocks, (size + DefaultBlockSize - 1) / DefaultBlockSize);
            if (numBlocks < 1) numBlocks = 1;
            var partials = GetScalarLossPartials(numBlocks);

            IntPtr lPtr = logits.Handle;
            IntPtr tPtr = targets.Handle;
            IntPtr partPtr = partials.Handle;
            void** args = stackalloc void*[4];
            args[0] = &lPtr;
            args[1] = &tPtr;
            args[2] = &partPtr;
            args[3] = &size;
            LaunchKernel(kernel, (uint)numBlocks, DefaultBlockSize, args);

            LaunchScalarMeanFromPartials(partials, outputScalar, numBlocks, 1.0f / size);
        }
    }

    internal unsafe void CrossEntropyLossClampedScalar(IGpuBuffer logits, IGpuBuffer targets, IGpuBuffer outputScalar, int batchSize, int numClasses)
    {
        if (!_kernelCache.TryGetValue("cross_entropy_loss_clamped_row_reduce", out var kernel))
            throw new GpuCapabilityUnavailableException("CUDA kernel not found: cross_entropy_loss_clamped_row_reduce");

        lock (_scalarLossLock)
        {
            using var _ = PushContext();
            var rowLosses = GetScalarLossPartials(batchSize);

            IntPtr lPtr = logits.Handle;
            IntPtr tPtr = targets.Handle;
            IntPtr rowPtr = rowLosses.Handle;
            void** args = stackalloc void*[5];
            args[0] = &lPtr;
            args[1] = &tPtr;
            args[2] = &rowPtr;
            args[3] = &batchSize;
            args[4] = &numClasses;
            LaunchKernel(kernel, (uint)batchSize, DefaultBlockSize, args);

            LaunchScalarMeanFromPartials(rowLosses, outputScalar, batchSize, 1.0f / batchSize);
        }
    }

    void IFusedScalarLossBackend.MseLossScalar(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer outputScalar, int size)
        => MseLossScalar(predictions, targets, outputScalar, size);
    void IFusedScalarLossBackend.HuberLossScalar(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer outputScalar, int size, float delta)
        => HuberLossScalar(predictions, targets, outputScalar, size, delta);
    void IFusedScalarLossBackend.BceWithLogitsLossScalar(IGpuBuffer logits, IGpuBuffer targets, IGpuBuffer outputScalar, int size)
        => BceWithLogitsLossScalar(logits, targets, outputScalar, size);
    void IFusedScalarLossBackend.CrossEntropyLossClampedScalar(IGpuBuffer logits, IGpuBuffer targets, IGpuBuffer outputScalar, int batchSize, int numClasses)
        => CrossEntropyLossClampedScalar(logits, targets, outputScalar, batchSize, numClasses);
}
