using System;

namespace AiDotNet.Tensors.Engines.DirectGpu;

internal static class DequantGemvMoeValidation
{
    internal const int GroupSize = 128;

    internal static bool ValidateBlockRht128(
        IGpuBuffer x,
        IGpuBuffer signs,
        IGpuBuffer? invDiagH,
        IGpuBuffer xRot,
        int cols)
    {
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (signs is null) throw new ArgumentNullException(nameof(signs));
        if (xRot is null) throw new ArgumentNullException(nameof(xRot));
        if (cols < 0) throw new ArgumentOutOfRangeException(nameof(cols), "cols must be non-negative.");
        if (cols == 0) return false;
        if (cols % GroupSize != 0)
            throw new ArgumentException($"cols ({cols}) must be a multiple of {GroupSize}.", nameof(cols));

        long vecBytes = (long)cols * sizeof(float);
        long signBytes = (long)GroupSize * sizeof(float);
        if (x.SizeInBytes < vecBytes)
            throw new ArgumentException($"x buffer too small: {x.SizeInBytes} < {vecBytes} bytes.", nameof(x));
        if (signs.SizeInBytes < signBytes)
            throw new ArgumentException($"signs buffer too small: {signs.SizeInBytes} < {signBytes} bytes.", nameof(signs));
        if (invDiagH is not null && invDiagH.SizeInBytes < vecBytes)
            throw new ArgumentException($"invDiagH buffer too small: {invDiagH.SizeInBytes} < {vecBytes} bytes.", nameof(invDiagH));
        if (xRot.SizeInBytes < vecBytes)
            throw new ArgumentException($"xRot buffer too small: {xRot.SizeInBytes} < {vecBytes} bytes.", nameof(xRot));
        return true;
    }

    internal static bool ValidateDequantGemv(
        int bits,
        IGpuBuffer codes,
        IGpuBuffer scalesFp16,
        IGpuBuffer xRot,
        IGpuBuffer y,
        int rows,
        int cols,
        out int groupsPerRow)
    {
        if (codes is null) throw new ArgumentNullException(nameof(codes));
        if (scalesFp16 is null) throw new ArgumentNullException(nameof(scalesFp16));
        if (xRot is null) throw new ArgumentNullException(nameof(xRot));
        if (y is null) throw new ArgumentNullException(nameof(y));
        if (bits != 4 && bits != 3 && bits != 2)
            throw new ArgumentOutOfRangeException(nameof(bits), bits, "Supported bit widths are 4, 3, and 2.");
        if (rows < 0) throw new ArgumentOutOfRangeException(nameof(rows), "rows must be non-negative.");
        if (cols < 0) throw new ArgumentOutOfRangeException(nameof(cols), "cols must be non-negative.");
        groupsPerRow = 0;
        if (rows == 0) return false;
        if (cols == 0)
            throw new ArgumentOutOfRangeException(nameof(cols), "cols must be positive when rows > 0.");
        if (cols % GroupSize != 0)
            throw new ArgumentException($"cols ({cols}) must be a multiple of {GroupSize}.", nameof(cols));

        groupsPerRow = cols / GroupSize;
        long totalGroups = (long)rows * groupsPerRow;
        long codeBytesPerGroup = bits * 16L; // 64 (INT4), 48 (INT3), 32 (INT2)
        long requiredCodes = totalGroups * codeBytesPerGroup;
        long requiredScales = totalGroups * sizeof(ushort);
        long requiredX = (long)cols * sizeof(float);
        long requiredY = (long)rows * sizeof(float);

        if (codes.SizeInBytes < requiredCodes)
            throw new ArgumentException($"codes buffer too small: {codes.SizeInBytes} < {requiredCodes} bytes.", nameof(codes));
        if (scalesFp16.SizeInBytes < requiredScales)
            throw new ArgumentException($"scalesFp16 buffer too small: {scalesFp16.SizeInBytes} < {requiredScales} bytes.", nameof(scalesFp16));
        if (xRot.SizeInBytes < requiredX)
            throw new ArgumentException($"xRot buffer too small: {xRot.SizeInBytes} < {requiredX} bytes.", nameof(xRot));
        if (y.SizeInBytes < requiredY)
            throw new ArgumentException($"y buffer too small: {y.SizeInBytes} < {requiredY} bytes.", nameof(y));
        return true;
    }

    internal static bool ValidateRmsNormVector(
        IGpuBuffer x,
        IGpuBuffer weight,
        IGpuBuffer y,
        int dim,
        float epsilon)
    {
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        if (y is null) throw new ArgumentNullException(nameof(y));
        if (dim < 0) throw new ArgumentOutOfRangeException(nameof(dim), "dim must be non-negative.");
        if (float.IsNaN(epsilon) || float.IsInfinity(epsilon) || epsilon < 0f)
            throw new ArgumentOutOfRangeException(nameof(epsilon), "epsilon must be non-negative and finite.");
        if (dim == 0) return false;

        long bytes = (long)dim * sizeof(float);
        if (x.SizeInBytes < bytes)
            throw new ArgumentException($"x buffer too small: {x.SizeInBytes} < {bytes} bytes.", nameof(x));
        if (weight.SizeInBytes < bytes)
            throw new ArgumentException($"weight buffer too small: {weight.SizeInBytes} < {bytes} bytes.", nameof(weight));
        if (y.SizeInBytes < bytes)
            throw new ArgumentException($"y buffer too small: {y.SizeInBytes} < {bytes} bytes.", nameof(y));
        return true;
    }

    internal static bool ValidateSwiGluPair(
        IGpuBuffer gate,
        IGpuBuffer up,
        IGpuBuffer output,
        int length)
    {
        if (gate is null) throw new ArgumentNullException(nameof(gate));
        if (up is null) throw new ArgumentNullException(nameof(up));
        if (output is null) throw new ArgumentNullException(nameof(output));
        if (length < 0) throw new ArgumentOutOfRangeException(nameof(length), "length must be non-negative.");
        if (length == 0) return false;

        long bytes = (long)length * sizeof(float);
        if (gate.SizeInBytes < bytes)
            throw new ArgumentException($"gate buffer too small: {gate.SizeInBytes} < {bytes} bytes.", nameof(gate));
        if (up.SizeInBytes < bytes)
            throw new ArgumentException($"up buffer too small: {up.SizeInBytes} < {bytes} bytes.", nameof(up));
        if (output.SizeInBytes < bytes)
            throw new ArgumentException($"output buffer too small: {output.SizeInBytes} < {bytes} bytes.", nameof(output));
        return true;
    }

    internal static bool ValidateMoeWeightedAccum(
        IGpuBuffer dst,
        IGpuBuffer expertOut,
        int length)
    {
        if (dst is null) throw new ArgumentNullException(nameof(dst));
        if (expertOut is null) throw new ArgumentNullException(nameof(expertOut));
        if (length < 0) throw new ArgumentOutOfRangeException(nameof(length), "length must be non-negative.");
        if (length == 0) return false;

        long bytes = (long)length * sizeof(float);
        if (dst.SizeInBytes < bytes)
            throw new ArgumentException($"dst buffer too small: {dst.SizeInBytes} < {bytes} bytes.", nameof(dst));
        if (expertOut.SizeInBytes < bytes)
            throw new ArgumentException($"expertOut buffer too small: {expertOut.SizeInBytes} < {bytes} bytes.", nameof(expertOut));
        return true;
    }
}
