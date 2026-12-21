using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
#if NET8_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// Quantization mode for tensor compression.
/// </summary>
public enum QuantizationMode
{
    /// <summary>Symmetric quantization: zero_point = 0, range = [-max, max].</summary>
    Symmetric,

    /// <summary>Asymmetric quantization: zero_point != 0, range = [min, max].</summary>
    Asymmetric
}

/// <summary>
/// Parameters for quantizing/dequantizing tensors.
/// </summary>
public sealed class QuantizationParams
{
    /// <summary>Scale factor: float_value = (quantized_value - ZeroPoint) * Scale.</summary>
    public float Scale { get; }

    /// <summary>Zero point offset for asymmetric quantization.</summary>
    public int ZeroPoint { get; }

    /// <summary>Quantization mode.</summary>
    public QuantizationMode Mode { get; }

    /// <summary>Number of bits (8 for INT8, 16 for FP16).</summary>
    public int Bits { get; }

    public QuantizationParams(float scale, int zeroPoint, QuantizationMode mode, int bits = 8)
    {
        Scale = scale;
        ZeroPoint = zeroPoint;
        Mode = mode;
        Bits = bits;
    }

    /// <summary>
    /// Computes quantization parameters from tensor statistics.
    /// </summary>
    public static QuantizationParams FromTensor(Tensor<float> tensor, QuantizationMode mode = QuantizationMode.Symmetric, int bits = 8)
    {
        using var spanLease = tensor.Lease();
        var span = spanLease.Span;
        float min = float.MaxValue, max = float.MinValue;
        int i = 0;
        int len = span.Length;
        int simdWidth = System.Numerics.Vector<float>.Count;
        if (len >= simdWidth)
        {
            ref float srcRef = ref MemoryMarshal.GetReference(span);
            var vMin = new System.Numerics.Vector<float>(float.MaxValue);
            var vMax = new System.Numerics.Vector<float>(float.MinValue);
            int limit = len - simdWidth;
            for (; i <= limit; i += simdWidth)
            {
                var v = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref srcRef, i)));
                vMin = System.Numerics.Vector.Min(vMin, v);
                vMax = System.Numerics.Vector.Max(vMax, v);
            }
            for (int lane = 0; lane < simdWidth; lane++)
            {
                if (vMin[lane] < min) min = vMin[lane];
                if (vMax[lane] > max) max = vMax[lane];
            }
        }
        for (; i < len; i++)
        {
            if (span[i] < min) min = span[i];
            if (span[i] > max) max = span[i];
        }

        int qmin = -(1 << (bits - 1));
        int qmax = (1 << (bits - 1)) - 1;

        if (mode == QuantizationMode.Symmetric)
        {
            float absMax = Math.Max(Math.Abs(min), Math.Abs(max));
            float scale = absMax / qmax;
            if (scale == 0) scale = 1f;
            return new QuantizationParams(scale, 0, mode, bits);
        }
        else
        {
            float scale = (max - min) / (qmax - qmin);
            if (scale == 0) scale = 1f;
            int zeroPoint = (int)Math.Round(qmin - min / scale);
            zeroPoint = Math.Max(qmin, Math.Min(qmax, zeroPoint));
            return new QuantizationParams(scale, zeroPoint, mode, bits);
        }
    }
}

/// <summary>
/// Quantization and dequantization operations for tensor compression.
/// Supports INT8 symmetric/asymmetric quantization for inference acceleration.
/// </summary>
public static class Quantization
{
    /// <summary>
    /// Quantizes a float tensor to INT8.
    /// </summary>
    public static Tensor<sbyte> QuantizeInt8(Tensor<float> input, QuantizationParams qparams)
    {
        if (qparams.Scale <= 0)
            throw new ArgumentException("Scale must be positive.", nameof(qparams));

        var srcTensor = input.IsContiguous ? input : input.Contiguous();
        using var srcLease = srcTensor.Lease();
        var src = srcLease.Span;
        var result = new Tensor<sbyte>(input._shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        float invScale = 1f / qparams.Scale;
        int zp = qparams.ZeroPoint;

        int length = src.Length;
        int i = 0;
#if NET8_0_OR_GREATER
        if (Avx2.IsSupported && length >= 32)
        {
            unsafe
            {
                fixed (float* pSrc = src)
                fixed (sbyte* pDst = dst)
                {
                    var vInvScale = Vector256.Create(invScale);
                    var vZp = Vector256.Create((float)zp);
                    var vMin = Vector256.Create(-128f);
                    var vMax = Vector256.Create(127f);
                    int limit32 = length & ~31;
                    for (; i < limit32; i += 32)
                    {
                        var f0 = Avx.Min(vMax, Avx.Max(vMin, Avx.RoundToNearestInteger(Avx.Add(Avx.Multiply(Avx.LoadVector256(pSrc + i), vInvScale), vZp))));
                        var f1 = Avx.Min(vMax, Avx.Max(vMin, Avx.RoundToNearestInteger(Avx.Add(Avx.Multiply(Avx.LoadVector256(pSrc + i + 8), vInvScale), vZp))));
                        var f2 = Avx.Min(vMax, Avx.Max(vMin, Avx.RoundToNearestInteger(Avx.Add(Avx.Multiply(Avx.LoadVector256(pSrc + i + 16), vInvScale), vZp))));
                        var f3 = Avx.Min(vMax, Avx.Max(vMin, Avx.RoundToNearestInteger(Avx.Add(Avx.Multiply(Avx.LoadVector256(pSrc + i + 24), vInvScale), vZp))));

                        var i0 = Avx.ConvertToVector256Int32(f0);
                        var i1 = Avx.ConvertToVector256Int32(f1);
                        var i2 = Avx.ConvertToVector256Int32(f2);
                        var i3 = Avx.ConvertToVector256Int32(f3);

                        var s01 = Avx2.Permute4x64(Avx2.PackSignedSaturate(i0, i1).AsInt64(), 0b11_01_10_00).AsInt16();
                        var s23 = Avx2.Permute4x64(Avx2.PackSignedSaturate(i2, i3).AsInt64(), 0b11_01_10_00).AsInt16();
                        var b0123 = Avx2.Permute4x64(Avx2.PackSignedSaturate(s01, s23).AsInt64(), 0b11_01_10_00).AsSByte();
                        Avx.Store(pDst + i, b0123);
                    }
                }
            }
        }
#endif
        for (; i < length; i++)
        {
            float val = src[i] * invScale + zp;
            val = MathF.Round(val);
            dst[i] = (sbyte)Math.Max(-128, Math.Min(127, (int)val));
        }

        return result;
    }

    /// <summary>
    /// Dequantizes an INT8 tensor back to float.
    /// </summary>
    public static Tensor<float> DequantizeInt8(Tensor<sbyte> input, QuantizationParams qparams)
    {
        var srcTensor = input.IsContiguous ? input : input.Contiguous();
        using var srcLease = srcTensor.Lease();
        var src = srcLease.Span;
        var result = new Tensor<float>(input._shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        float scale = qparams.Scale;
        int zp = qparams.ZeroPoint;

        int length = src.Length;
        int i = 0;
#if NET8_0_OR_GREATER
        if (Avx2.IsSupported && length >= 16)
        {
            unsafe
            {
                fixed (sbyte* pSrc = src)
                fixed (float* pDst = dst)
                {
                    var vScale = Vector256.Create(scale);
                    var vZp = Vector256.Create((float)zp);
                    int limit16 = length & ~15;
                    for (; i < limit16; i += 16)
                    {
                        var bytes16 = Sse2.LoadVector128(pSrc + i);
                        var lo = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(bytes16));
                        var hi = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(bytes16, 8)));
                        Avx.Store(pDst + i, Avx.Multiply(Avx.Subtract(lo, vZp), vScale));
                        Avx.Store(pDst + i + 8, Avx.Multiply(Avx.Subtract(hi, vZp), vScale));
                    }
                }
            }
        }
#endif
        for (; i < length; i++)
        {
            dst[i] = (src[i] - zp) * scale;
        }

        return result;
    }

    /// <summary>
    /// Quantizes a float tensor to FP16 (Half precision).
    /// </summary>
    public static Tensor<Half> QuantizeFP16(Tensor<float> input)
    {
        var srcTensor = input.IsContiguous ? input : input.Contiguous();
        using var srcLease = srcTensor.Lease();
        var src = srcLease.Span;
        var result = new Tensor<Half>(input._shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;

        for (int i = 0; i < src.Length; i++)
        {
            dst[i] = (Half)src[i];
        }

        return result;
    }

    /// <summary>
    /// Dequantizes an FP16 tensor back to float.
    /// </summary>
    public static Tensor<float> DequantizeFP16(Tensor<Half> input)
    {
        var srcTensor = input.IsContiguous ? input : input.Contiguous();
        using var srcLease = srcTensor.Lease();
        var src = srcLease.Span;
        var result = new Tensor<float>(input._shape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;

        for (int i = 0; i < src.Length; i++)
        {
            dst[i] = (float)src[i];
        }

        return result;
    }

    /// <summary>
    /// Computes quantization error (MSE) between original and quantized+dequantized tensor.
    /// </summary>
    public static double ComputeQuantizationError(Tensor<float> original, Tensor<float> dequantized)
    {
        using var aLease = original.Lease();
        var a = aLease.Span;
        using var bLease = dequantized.Lease();
        var b = bLease.Span;
        int len = a.Length;
        // The AVX path reads b with unchecked loads, so a short b must be rejected up front.
        if (b.Length < len)
            throw new ArgumentException(
                $"dequantized has {b.Length} elements but original has {len}.", nameof(dequantized));
        double sumSqErr = 0;
        int i = 0;
#if NET8_0_OR_GREATER
        if (Avx.IsSupported && len >= 8)
        {
            unsafe
            {
                fixed (float* pA = a)
                fixed (float* pB = b)
                {
                    var vSumLo = Vector256<double>.Zero;
                    var vSumHi = Vector256<double>.Zero;
                    int limit = len & ~7;
                    for (; i < limit; i += 8)
                    {
                        var diff = Avx.Subtract(Avx.LoadVector256(pA + i), Avx.LoadVector256(pB + i));
                        var dLo = Avx.ConvertToVector256Double(diff.GetLower());
                        var dHi = Avx.ConvertToVector256Double(diff.GetUpper());
                        vSumLo = Avx.Add(vSumLo, Avx.Multiply(dLo, dLo));
                        vSumHi = Avx.Add(vSumHi, Avx.Multiply(dHi, dHi));
                    }
                    var vTot = Avx.Add(vSumLo, vSumHi);
                    sumSqErr = vTot.GetElement(0) + vTot.GetElement(1) + vTot.GetElement(2) + vTot.GetElement(3);
                }
            }
        }
#endif
        for (; i < len; i++)
        {
            double diff = a[i] - b[i];
            sumSqErr += diff * diff;
        }
        return sumSqErr / len;
    }
}
