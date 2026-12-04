// Copyright (c) CrowdTrainer LLC. All rights reserved.
// IAsyncGpuBackend over this backend's single in-order queue (#1142).
using AiDotNet.Tensors.Helpers;
using System;
using AiDotNet.Tensors.Engines.Gpu;

namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

public sealed partial class MetalBackend : IAsyncGpuBackend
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
    // The span is written straight into a staging buffer's unified memory and copied in queue order: no array copy of
    // it (a bf16 weight re-uploaded under a device budget allocated its whole size each time).
    public unsafe void UploadBufferAsync(ReadOnlySpan<float> data, IGpuBuffer buffer, IGpuStream stream)
    {
        if (buffer is null) throw new ArgumentNullException(nameof(buffer));
        if (stream is null) throw new ArgumentNullException(nameof(stream));
        if (data.Length > buffer.Size)
            throw new ArgumentException($"Host data ({data.Length}) exceeds buffer capacity ({buffer.Size}).", nameof(data));
        if (data.Length == 0) return;
        using var staged = AllocateBufferCore(data.Length, zeroInitialize: false);   // every element is written
        if (staged is not MetalGpuBuffer metalStaged)
            throw new InvalidOperationException("Metal allocated a staging buffer that is not a MetalGpuBuffer.");
        // A span copy: no int byte count, which would overflow at 2 GiB (536,870,912 floats).
        data.CopyTo(metalStaged.AsSpan());
        GpuLaunchProbe.OnUpload((long)data.Length * sizeof(float), GpuBackendType.Metal);
        Copy(staged, buffer, data.Length);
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

