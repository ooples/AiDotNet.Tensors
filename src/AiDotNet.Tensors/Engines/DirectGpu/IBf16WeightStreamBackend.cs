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
}
