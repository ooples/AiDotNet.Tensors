using System.Runtime.CompilerServices;

namespace AiDotNet.Tensors.Engines.Autodiff;

/// <summary>
/// The attention-dropout mask of the fused attention kernels. Whether weight (i, j) of attention slice
/// <c>bh</c> survives depends only on the seed and those three indices, so the forward and the backward kernel
/// regenerate the same mask without storing it, and every backend (CPU, CUDA, HIP, OpenCL, Metal, Vulkan, WebGPU)
/// draws the same one. The hash uses 32-bit unsigned arithmetic only, which every kernel language has.
/// </summary>
/// <remarks>
/// A weight is kept when its hash is at least <see cref="Threshold"/>, i.e. with probability <c>1 - rate</c>, and a
/// kept weight is scaled by the reciprocal of that probability, <c>1 / (1 - rate)</c> to within 2^-32 (inverted dropout), so the expected output equals the output
/// without dropout. The GPU kernels carry exact copies of <see cref="Hash"/>; keep them in step.
/// </remarks>
internal static class AttentionDropoutMask
{
    /// <summary>MurmurHash3's 32-bit finalizer: every input bit affects every output bit.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static uint Mix(uint x)
    {
        x ^= x >> 16;
        x *= 0x85EBCA6Bu;
        x ^= x >> 13;
        x *= 0xC2B2AE35u;
        x ^= x >> 16;
        return x;
    }

    /// <summary>The 32-bit hash of weight (<paramref name="row"/>, <paramref name="col"/>) of slice <paramref name="slice"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static uint Hash(uint seedLo, uint seedHi, int slice, int row, int col)
    {
        uint h = seedLo ^ Mix(seedHi + (uint)slice * 0x9E3779B1u);
        h = Mix(h ^ ((uint)row * 0x85EBCA77u));
        return Mix(h ^ ((uint)col * 0xC2B2AE3Du));
    }

    /// <summary>The hash a weight must reach to be kept: <c>rate · 2^32</c>, saturated. Zero keeps every weight.</summary>
    internal static uint Threshold(double rate)
    {
        if (double.IsNaN(rate) || rate <= 0) return 0;
        double t = rate * 4294967296.0;
        return t >= 4294967295.0 ? 4294967295u : (uint)t;
    }

    /// <summary>
    /// The factor a kept weight is multiplied by: the reciprocal of the probability the mask actually keeps a weight,
    /// <c>2^32 / (2^32 - Threshold)</c>, which is <c>1 / (1 - rate)</c> to within the mask's 2^-32 resolution.
    /// </summary>
    /// <remarks>
    /// Derived from the quantized threshold, not from the rate, so the expected multiplier stays exactly 1 for every
    /// rate. A rate within 2^-32 of 1 saturates the threshold (one hash in 2^32 is kept); <c>1 / (1 - rate)</c> would
    /// then be about 1e11 for rate 0.99999999999 and the expected multiplier about 23 instead of 1.
    /// </remarks>
    internal static double KeepScale(double rate)
    {
        uint threshold = Threshold(rate);
        return threshold == 0 ? 1.0 : 4294967296.0 / (4294967296.0 - threshold);
    }

    /// <summary>Rejects a rate outside [0, 1).</summary>
    internal static void Validate(double rate, string paramName)
    {
        if (double.IsNaN(rate) || rate < 0 || rate >= 1)
            throw new System.ArgumentOutOfRangeException(paramName, rate, "Attention dropout rate must be in [0, 1).");
    }
}

/// <summary>The resolved dropout of one fused attention call; <see cref="None"/> when dropout is off.</summary>
internal readonly struct AttentionDropout
{
    internal readonly uint Threshold;
    internal readonly uint SeedLo;
    internal readonly uint SeedHi;
    internal readonly double KeepScale;

    internal AttentionDropout(double rate, ulong seed)
    {
        AttentionDropoutMask.Validate(rate, nameof(rate));
        Threshold = AttentionDropoutMask.Threshold(rate);
        SeedLo = (uint)seed;
        SeedHi = (uint)(seed >> 32);
        KeepScale = AttentionDropoutMask.KeepScale(rate);
    }

    internal static AttentionDropout None => default;

    internal bool IsActive => Threshold != 0;

    /// <summary><see cref="KeepScale"/> when active, otherwise exactly 1.</summary>
    internal double KeepScaleOrOne => IsActive ? KeepScale : 1.0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal bool Keeps(int slice, int row, int col)
        => AttentionDropoutMask.Hash(SeedLo, SeedHi, slice, row, col) >= Threshold;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal float Factor(int slice, int row, int col)
        => AttentionDropoutMask.Hash(SeedLo, SeedHi, slice, row, col) >= Threshold ? (float)KeepScale : 0f;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal double FactorDouble(int slice, int row, int col)
        => AttentionDropoutMask.Hash(SeedLo, SeedHi, slice, row, col) >= Threshold ? KeepScale : 0.0;
}
