// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// A backend that streams a bf16 weight it does not keep on the device: the weight's bytes go through page-locked
/// staging on a copy stream into a reused device slot, and the widen into fp32 is ordered after that copy on the compute
/// stream (a device-side wait, no host block). The host stages the next weight while the device computes, and the copy
/// engine moves it while the compute stream runs.
/// </summary>
[BackendSpecificRoute("CUDA copy-stream weight streaming overlapped with compute; every backend uploads a weight's bytes natively",
    nameof(IDirectGpuBackend.UploadBufferInPlace))]
internal interface IBf16WeightStreamBackend
{
    /// <summary>Whether <see cref="TryStreamBf16Widen"/> is available now (not under a stream capture).</summary>
    bool CanStreamBf16Weights { get; }

    /// <summary>
    /// Widens <paramref name="count"/> bf16 values, given as their raw bytes (<c>2 * count</c>, rounded up to whole
    /// 32-bit words), into <paramref name="fp32"/> on the compute stream. The bytes are copied out before this returns.
    /// </summary>
    bool TryStreamBf16Widen(ReadOnlySpan<byte> bf16Bytes, IGpuBuffer fp32, int count);

    /// <summary>
    /// The bytes (<paramref name="words"/> 32-bit words, the last possibly half filled) in a device slot for an op that
    /// reads bf16 directly, ordered on the compute stream after their copy; null when no slot is free. The slot is the
    /// caller's until <see cref="ReleaseStreamedBf16"/>, which it calls once every op that reads it is queued.
    /// </summary>
    IGpuBuffer? TryStreamBf16Bits(ReadOnlySpan<byte> bf16Bytes, int words);

    /// <summary>
    /// Whether <see cref="TryRegisterWeightHost"/> may page-lock store bytes now: false once the driver has refused one
    /// (page-locked memory exhausted), so the caller does not pin bytes it will only stage.
    /// </summary>
    bool CanRegisterWeightHost { get; }

    /// <summary>
    /// Page-locks <paramref name="bytes"/> of host memory the caller keeps pinned in place (once per address), so the
    /// *FromHost methods copy straight from it with no staging copy. False when the driver refuses; the caller stages.
    /// </summary>
    bool TryRegisterWeightHost(IntPtr host, long bytes);

    /// <summary>Waits for every copy queued from <paramref name="host"/>, then unlocks it: before the bytes go or move.</summary>
    void ReleaseWeightHost(IntPtr host);

    /// <summary><see cref="TryStreamBf16Widen"/> from registered page-locked bytes; false when not registered.</summary>
    bool TryStreamBf16WidenFromHost(IntPtr host, long byteLength, IGpuBuffer fp32, int count);

    /// <summary><see cref="TryStreamBf16Bits"/> from registered page-locked bytes; null when not registered.</summary>
    IGpuBuffer? TryStreamBf16BitsFromHost(IntPtr host, long byteLength, int words);

    /// <summary>
    /// Copies <paramref name="byteLength"/> registered page-locked bytes into <paramref name="destination"/> on the compute
    /// stream, ahead of the ops that read it; false when not registered.
    /// </summary>
    bool TryUploadFromWeightHost(IntPtr host, long byteLength, IGpuBuffer destination);

    /// <summary>Returns a slot from <see cref="TryStreamBf16Bits"/>; its next copy waits for the ops queued so far.</summary>
    void ReleaseStreamedBf16(IGpuBuffer bits);

    /// <summary>
    /// Device bytes the streaming slots hold: each slot keeps the size of the largest weight it has carried, outside any
    /// bf16 weight budget.
    /// </summary>
    long StreamSlotBytes { get; }
}
