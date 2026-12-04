#if NET7_0_OR_GREATER
// Copyright (c) CrowdTrainer LLC. All rights reserved.
// IAsyncGpuBackend over this backend's single in-order queue (#1142).
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Engines.Gpu;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

public sealed partial class WebGpuBackend : IAsyncGpuBackend
{
    private IGpuStream? _inOrderDefaultStream;

    public bool SupportsMultiStream => false;
    public bool SupportsEvents => true;
    public bool SupportsAsyncTransfer => false;
    public bool SupportsGraphCapture => false;
    public int MaxConcurrentStreams => 1;

    public IGpuStream CreateStream(GpuStreamType streamType) => InOrderAsyncGpu.CreateStream(this, streamType, 0);
    public IGpuStream CreateStream(GpuStreamType streamType, int priority) => InOrderAsyncGpu.CreateStream(this, streamType, priority);
    public IGpuStream DefaultStream => _inOrderDefaultStream ??= InOrderAsyncGpu.CreateDefaultStream(this);

    public IGpuEvent CreateEvent() => new InOrderAsyncGpu.InOrderGpuEvent();
    public IGpuEvent CreateEvent(bool enableTiming) => new InOrderAsyncGpu.InOrderGpuEvent();
    public void RecordEvent(IGpuEvent gpuEvent, IGpuStream stream) => InOrderAsyncGpu.RecordEvent(this, gpuEvent, stream);
    public void StreamWaitEvent(IGpuStream stream, IGpuEvent gpuEvent) => InOrderAsyncGpu.StreamWaitEvent(stream, gpuEvent);

    public GpuSyncPoint CreateSyncPoint(IGpuStream stream) => InOrderAsyncGpu.CreateSyncPoint(stream);
    public GpuSyncPoint CreateSyncPoint() => InOrderAsyncGpu.CreateSyncPoint(DefaultStream);

    public void UploadBufferAsync([ReadOnlyOperand] float[] data, IGpuBuffer buffer, IGpuStream stream)
        => InOrderAsyncGpu.UploadBufferAsync(this, data, buffer, stream);
    // Written straight into the destination: the bytes cross to the device queue before this returns (see
    // WebGpuNativeBindings.WriteBufferBytes), ordered after every dispatch submitted so far and before every later one,
    // as UploadBufferInPlace is. It used to copy the span to a new array and stage that through a second device buffer:
    // a host array the size of every upload (each re-upload of an evicted bf16 weight).
    public void UploadBufferAsync(ReadOnlySpan<float> data, IGpuBuffer buffer, IGpuStream stream)
    {
        if (buffer is null) throw new ArgumentNullException(nameof(buffer));
        if (stream is null) throw new ArgumentNullException(nameof(stream));
        ThrowIfNotInitialized();
        if (data.Length > buffer.Size)
            throw new ArgumentException($"Host data ({data.Length}) exceeds buffer capacity ({buffer.Size}).", nameof(data));
        if (data.IsEmpty) return;
        AsWebGpu(buffer).CopyFrom(data);
        GpuLaunchProbe.OnUpload((long)data.Length * sizeof(float), GpuBackendType.WebGpu);
    }
    public void DownloadBufferAsync(IGpuBuffer buffer, float[] destination, IGpuStream stream)
        => InOrderAsyncGpu.DownloadBufferAsync(this, buffer, destination, stream);
    public IGpuBuffer AllocateBufferAsync(float[] data, IGpuStream stream) => InOrderAsyncGpu.AllocateBufferAsync(this, data, stream);
    public void CopyBufferAsync(IGpuBuffer source, IGpuBuffer destination, int size, IGpuStream stream)
        => InOrderAsyncGpu.CopyBufferAsync(this, source, destination, size, stream);

    public void GemmAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha, float beta, IGpuStream stream)
        => InOrderAsyncGpu.GemmAsync(this, A, B, C, M, N, K, alpha, beta, stream);
    public void FusedGemmBiasActivationAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, IGpuBuffer output,
        int M, int N, int K, FusedActivationType activation, IGpuStream stream)
        => InOrderAsyncGpu.FusedGemmBiasActivationAsync(this, A, B, bias, output, M, N, K, activation, stream);
    public void SynchronizeStream(IGpuStream stream)
    {
        if (stream is null) throw new ArgumentNullException(nameof(stream));
        Synchronize();
    }

    public bool QueryStreamComplete(IGpuStream stream) => stream?.Query() ?? throw new ArgumentNullException(nameof(stream));
    public bool QueryEventComplete(IGpuEvent gpuEvent) => gpuEvent?.Query() ?? throw new ArgumentNullException(nameof(gpuEvent));
    public float GetEventElapsedTime(IGpuEvent start, IGpuEvent end) => InOrderAsyncGpu.GetEventElapsedTime(start, end);
}
#endif

