// Copyright (c) CrowdTrainer LLC. All rights reserved.
// The engine's route from scaled low-precision matrix multiplies to a backend's matrix-core GEMMs (#1747).
using System;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>How a scaled matrix multiply runs on a backend's matrix cores.</summary>
internal enum MatrixCoreRouteKind
{
    /// <summary>Not on the matrix cores: the engine's own composition runs.</summary>
    None,

    /// <summary><see cref="IMatrixCoreGemmBackend.TryMatrixCoreGemm"/> over <see cref="MatrixCoreRoute.Input"/>.</summary>
    Narrow,

    /// <summary><see cref="IMatrixCoreGemmBackend.TryMxGemm"/> in <see cref="MatrixCoreRoute.MxFormat"/>.</summary>
    Mx,
}

/// <summary>The matrix-core route of one scaled matrix multiply and its encoded operands.</summary>
internal sealed class MatrixCoreRoute
{
    internal static readonly MatrixCoreRoute None = new MatrixCoreRoute { Kind = MatrixCoreRouteKind.None };

    internal MatrixCoreRouteKind Kind { get; private set; }
    internal MatrixCoreGemmInput Input { get; private set; }
    internal MxElementFormat MxFormat { get; private set; }
    internal float Alpha { get; private set; } = 1f;

    /// <summary>A [M x K] (narrow: its element codes; MX: the packed bit stream), as 32-bit words.</summary>
    internal float[] A { get; private set; } = Array.Empty<float>();

    /// <summary>Narrow: B [K x N] codes. MX: Bt [N x K] packed.</summary>
    internal float[] B { get; private set; } = Array.Empty<float>();

    /// <summary>MX: E8M0 scale codes [M x K/32] and [N x K/32].</summary>
    internal float[] ScaleA { get; private set; } = Array.Empty<float>();
    internal float[] ScaleB { get; private set; } = Array.Empty<float>();

    internal static MatrixCoreRoute Narrow(MatrixCoreGemmInput input, float alpha, float[] a, float[] b) =>
        new MatrixCoreRoute { Kind = MatrixCoreRouteKind.Narrow, Input = input, Alpha = alpha, A = a, B = b };

    internal static MatrixCoreRoute Mx(MxElementFormat format, float[] a, float[] scaleA, float[] bt, float[] scaleB) =>
        new MatrixCoreRoute { Kind = MatrixCoreRouteKind.Mx, MxFormat = format, A = a, ScaleA = scaleA, B = bt, ScaleB = scaleB };
}

/// <summary>
/// Routes <see cref="IEngine.TensorScaledMatMul{T}"/> (and the 3-D form of
/// <see cref="IEngine.TensorScaledGroupedMatMul{T}"/>) to a backend's matrix-core GEMMs
/// (<see cref="IMatrixCoreGemmBackend"/>) when that computes exactly what the engine's composition computes.
/// </summary>
/// <remarks>
/// <para>The operands arrive as their decoded values (the library has no 8- or 4-bit element type). A route is taken
/// only when every element is exactly representable in the narrow type, so the GEMM sees the same values the
/// composition would, and the result differs only by FP32 summation order (the bound of
/// <see cref="HipMatrixCoreNumerics"/>):</para>
/// <list type="bullet">
/// <item>Tensor-wise scales on both operands: the scales fold into alpha, and the operands go to the narrowest of
/// the device's FP8 E4M3 (its native encoding), BF16 or FP16 GEMM that holds all of them exactly.</item>
/// <item>1x32 block scales (MX) on both, unswizzled, K a multiple of 32, on a device with the MX GEMM: every scale a
/// power of two 2^-127..2^127 (E8M0), and the elements in the narrowest MX element format (E2M1, E3M2, E2M3, E4M3,
/// E5M2) that holds all of them exactly.</item>
/// </list>
/// <para>Anything else (row-wise or other block recipes, swizzled scales, values no narrow type holds, a subnormal on
/// a device that flushes them) returns <see cref="MatrixCoreRoute.None"/>. The check and the encoding run on the
/// host over the operands' values.</para>
/// </remarks>
internal static class MatrixCoreScaledGemm
{
    private static readonly MxElementFormat[] MxFormatsNarrowestFirst =
    {
        MxElementFormat.E2M1, MxElementFormat.E3M2, MxElementFormat.E2M3, MxElementFormat.E4M3, MxElementFormat.E5M2,
    };

    /// <summary>The route for a = [M x K] and b = [K x N] (row-major decoded values) with their scales.</summary>
    internal static MatrixCoreRoute Select(IMatrixCoreGemmBackend backend, float[] a, float[] b, int m, int k, int n,
        float[] scaleA, ScalingRecipe recipeA, ScaleSwizzle swizzleA, float[] scaleB, ScalingRecipe recipeB,
        ScaleSwizzle swizzleB)
    {
        if (backend is null) throw new ArgumentNullException(nameof(backend));
        if (m <= 0 || n <= 0 || k <= 0 || a.Length != m * k || b.Length != k * n) return MatrixCoreRoute.None;

        if (recipeA == ScalingRecipe.TensorWise && recipeB == ScalingRecipe.TensorWise)
        {
            if (scaleA.Length != 1 || scaleB.Length != 1) return MatrixCoreRoute.None;
            double alpha = (double)scaleA[0] * scaleB[0];
            if (double.IsNaN(alpha) || double.IsInfinity(alpha) || Math.Abs(alpha) > float.MaxValue) return MatrixCoreRoute.None;
            foreach (var input in new[] { MatrixCoreGemmInput.Float8E4M3, MatrixCoreGemmInput.BFloat16, MatrixCoreGemmInput.Float16 })
            {
                if (!backend.SupportsMatrixCoreGemm(input)) continue;
                var fp8 = backend.NativeFp8Format;
                if (input == MatrixCoreGemmInput.Float8E4M3 && fp8 is null) continue;
                bool subnormals = !backend.FlushesDenormals(input);
                var codesA = TryEncode(a, input, fp8 ?? Fp8E4M3Format.Fn, subnormals);
                if (codesA is null) continue;
                var codesB = TryEncode(b, input, fp8 ?? Fp8E4M3Format.Fn, subnormals);
                if (codesB is null) continue;
                return MatrixCoreRoute.Narrow(input, (float)alpha, codesA, codesB);
            }

            return MatrixCoreRoute.None;
        }

        if (recipeA == ScalingRecipe.BlockWise1x32 && recipeB == ScalingRecipe.BlockWise1x32
            && swizzleA == ScaleSwizzle.None && swizzleB == ScaleSwizzle.None && k % 32 == 0 && backend.SupportsMxGemm)
        {
            int kBlocks = k / 32;
            if (scaleA.Length != m * kBlocks || scaleB.Length != n * kBlocks) return MatrixCoreRoute.None;
            var sa = TryEncodeScales(scaleA);
            var sb = TryEncodeScales(scaleB);
            if (sa is null || sb is null) return MatrixCoreRoute.None;
            var bt = new float[n * k];
            for (int kk = 0; kk < k; kk++)
                for (int j = 0; j < n; j++) bt[j * k + kk] = b[kk * n + j];
            foreach (var format in MxFormatsNarrowestFirst)
            {
                var codesA = TryEncodeMx(a, format);
                if (codesA is null) continue;
                var codesBt = TryEncodeMx(bt, format);
                if (codesBt is null) continue;
                return MatrixCoreRoute.Mx(format,
                    AsWords(HipMatrixCoreNumerics.PackMxCodes(codesA, m, k, format)), AsWords(sa),
                    AsWords(HipMatrixCoreNumerics.PackMxCodes(codesBt, n, k, format)), AsWords(sb));
            }
        }

        return MatrixCoreRoute.None;
    }

    /// <summary>
    /// Runs <paramref name="route"/> on the device: C [M x N] (without bias), or null when the backend declined
    /// (switched off, unverified on this device, a failed launch).
    /// </summary>
    internal static float[]? Run(IMatrixCoreGemmBackend backend, IDirectGpuBackend device, MatrixCoreRoute route, int m, int k, int n)
    {
        if (route.Kind == MatrixCoreRouteKind.None) return null;
        using var a = device.AllocateBuffer(route.A);
        using var b = device.AllocateBuffer(route.B);
        using var c = device.AllocateBuffer(checked(m * n));
        bool ran;
        if (route.Kind == MatrixCoreRouteKind.Narrow)
        {
            ran = backend.TryMatrixCoreGemm(route.Input, a, b, c, m, n, k, route.Alpha, 0f);
        }
        else
        {
            using var sa = device.AllocateBuffer(route.ScaleA);
            using var sb = device.AllocateBuffer(route.ScaleB);
            ran = backend.TryMxGemm(route.MxFormat, a, sa, b, sb, c, m, n, k, 1f, 0f);
        }

        if (!ran) return null;
        var result = device.DownloadBuffer(c);
        if (result.Length == m * n) return result;
        var exact = new float[m * n];
        Array.Copy(result, exact, exact.Length);
        return exact;
    }

    /// <summary>Bytes as the 32-bit words of a float buffer (zero-padded), bit for bit.</summary>
    internal static float[] AsWords(byte[] bytes)
    {
        var words = new float[(bytes.Length + 3) / 4];
        Buffer.BlockCopy(bytes, 0, words, 0, bytes.Length);
        return words;
    }

    /// <summary>32-bit words as the words of a float buffer, bit for bit.</summary>
    internal static float[] AsWords(uint[] values)
    {
        var words = new float[values.Length];
        Buffer.BlockCopy(values, 0, words, 0, values.Length * sizeof(uint));
        return words;
    }

    private static float[]? TryEncode(float[] values, MatrixCoreGemmInput input, Fp8E4M3Format fp8, bool allowSubnormal)
    {
        int bytesPer = input == MatrixCoreGemmInput.Float8E4M3 ? 1 : 2;
        var bytes = new byte[values.Length * bytesPer];
        for (int i = 0; i < values.Length; i++)
        {
            if (!HipMatrixCoreNumerics.TryEncodeExact(values[i], input, fp8, allowSubnormal, out uint code)) return null;
            bytes[i * bytesPer] = (byte)code;
            if (bytesPer == 2) bytes[i * bytesPer + 1] = (byte)(code >> 8);
        }

        return AsWords(bytes);
    }

    private static uint[]? TryEncodeMx(float[] values, MxElementFormat format)
    {
        var codes = new uint[values.Length];
        for (int i = 0; i < values.Length; i++)
            if (!HipMatrixCoreNumerics.TryEncodeExact(values[i], format, out codes[i])) return null;
        return codes;
    }

    private static byte[]? TryEncodeScales(float[] scales)
    {
        var codes = new byte[scales.Length];
        for (int i = 0; i < scales.Length; i++)
            if (!HipMatrixCoreNumerics.TryEncodeE8M0(scales[i], out codes[i])) return null;
        return codes;
    }
}
