using System;
using AiDotNet.Tensors.Helpers;
namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Optional capability: refresh a device buffer from the host without the copy waiting its turn on the compute stream.
/// The host data is copied on a separate copy stream into a staging buffer while earlier work still runs, and the
/// compute stream only copies device-to-device from it. A compiled training step refreshes its input this way between
/// graph replays, where an in-stream host copy left the device idle.
/// </summary>
[BackendSpecificRoute("CUDA copy-stream upload overlapped with the running step; every backend refreshes a buffer from the host natively",
    nameof(IDirectGpuBackend.UploadBufferInPlace))]
internal interface IOverlappedUploadBackend
{
    /// <summary>
    /// Makes <paramref name="destination"/> hold <paramref name="data"/> for all work queued on the compute stream
    /// after this call, exactly as <see cref="IDirectGpuBackend.UploadBufferInPlace"/> would. False -- nothing done --
    /// when the backend cannot overlap the copy now (e.g. during stream capture); the caller then uploads in place.
    /// </summary>
    bool TryUploadOverlapped([ReadOnlyOperand] float[] data, IGpuBuffer destination);

    /// <summary>
    /// Frees the staging memory the backend keeps for uploads to the buffer at <paramref name="destination"/>. Whoever
    /// uploads to a buffer calls this when it is done with it: the backend can outlive every model that ran on it. A
    /// later upload to the same address sets the staging up again.
    /// </summary>
    void ReleaseOverlappedUploads(IntPtr destination);
}
