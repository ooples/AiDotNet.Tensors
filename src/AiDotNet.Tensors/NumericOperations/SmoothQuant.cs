using System;
using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace AiDotNet.Tensors.NumericOperations;

/// <summary>
/// Activation-to-weight scale migration — the pre-quantization transform
/// proposed by SmoothQuant (Xiao et al., 2023) that migrates the
/// activation range into the weight range so both tensors become
/// quantization-friendly. For a linear layer <c>Y = X · W</c> the
/// transform is:
/// <code>
/// s_j = max|X_j|^α / max|W_j|^(1-α)     per output feature j
/// X' = X · diag(1/s),  W' = diag(s) · W
/// Y = X' · W'                             (algebraically identical to X · W)
/// </code>
/// The scale vector <c>s</c> is chosen so that after the transform both
/// X and W have balanced per-channel magnitudes — so int8 / int4
/// quantization of either wastes fewer levels on outliers.
///
/// <para><b>α</b> is the migration strength in [0, 1]. α=0 leaves W
/// unchanged (pure activation-side quant); α=1 leaves X unchanged.
/// The paper recommends 0.5 for LLMs; 0.75–0.85 for models with sharper
/// activation outliers.</para>
///
/// <para>Integration path: compute <c>s</c> from calibration data, then
/// multiply weights by <c>diag(s)</c> once at build time and multiply
/// activations by <c>diag(1/s)</c> at runtime (or fold into the layer's
/// input normalization).</para>
/// </summary>
public static class SmoothQuant
{
    /// <summary>
    /// Compute the per-channel smoothing factor <c>s</c>.
    /// </summary>
    /// <param name="activationAbsMax">Per-channel max absolute value of
    /// the activation tensor, length C (input feature count).</param>
    /// <param name="weightAbsMax">Per-channel max absolute value of
    /// the weight tensor along the same axis, length C.</param>
    /// <param name="alpha">Migration strength in [0, 1]. 0.5 default.</param>
    /// <param name="eps">Numerical floor added to both magnitudes so
    /// zero-columns don't blow up the division.</param>
    public static float[] ComputeSmoothingFactor(
        ReadOnlySpan<float> activationAbsMax,
        ReadOnlySpan<float> weightAbsMax,
        float alpha = 0.5f,
        float eps = 1e-5f)
    {
        if (activationAbsMax.Length != weightAbsMax.Length)
            throw new ArgumentException(
                $"Length mismatch: activation {activationAbsMax.Length} vs weight {weightAbsMax.Length}.");
        if (alpha < 0f || alpha > 1f)
            throw new ArgumentOutOfRangeException(nameof(alpha), "alpha must be in [0, 1].");
        // eps is the numerical floor for both magnitudes and the
        // denominator of a 1/eps clamp. Zero, negative, NaN, or Inf all
        // poison the clamp range silently; reject at the boundary.
        // Using IsNaN || IsInfinity (not IsFinite) for net471 compat.
        if (eps <= 0f || float.IsNaN(eps) || float.IsInfinity(eps))
            throw new ArgumentOutOfRangeException(
                nameof(eps), "eps must be finite and > 0.");

        int c = activationAbsMax.Length;
        var s = new float[c];
        float inv = 1f / eps;
        if (alpha == 0.5f)
        {
            for (int j = 0; j < c; j++)
            {
                float ax = Math.Max(activationAbsMax[j], eps);
                float wx = Math.Max(weightAbsMax[j], eps);
                // s_j = sqrt(ax / wx) avoids two Math.Pow calls on the default LLM path. The ratio stays in double:
                // a float ax / wx overflows (1e38 / 1e-5) where the clamped result is still finite.
                float v = (float)Math.Sqrt((double)ax / wx);
                if (float.IsNaN(v) || float.IsInfinity(v)) v = 1f;
                if (v < eps) v = eps;
                else if (v > inv) v = inv;
                s[j] = v;
            }
        }
        else if (alpha == 0f)
        {
            for (int j = 0; j < c; j++)
            {
                float ax = Math.Max(activationAbsMax[j], eps);
                float wx = Math.Max(weightAbsMax[j], eps);
                float v = float.IsNaN(ax) ? float.NaN : 1f / wx;
                if (float.IsNaN(v) || float.IsInfinity(v)) v = 1f;
                if (v < eps) v = eps;
                else if (v > inv) v = inv;
                s[j] = v;
            }
        }
        else if (alpha == 1f)
        {
            for (int j = 0; j < c; j++)
            {
                float ax = Math.Max(activationAbsMax[j], eps);
                float wx = Math.Max(weightAbsMax[j], eps);
                float v = float.IsNaN(wx) ? float.NaN : ax;
                if (float.IsNaN(v) || float.IsInfinity(v)) v = 1f;
                if (v < eps) v = eps;
                else if (v > inv) v = inv;
                s[j] = v;
            }
        }
        else
        {
            double oneMinusAlpha = 1.0 - alpha;
            for (int j = 0; j < c; j++)
            {
                float ax = Math.Max(activationAbsMax[j], eps);
                float wx = Math.Max(weightAbsMax[j], eps);
                // Clamp result to [eps, 1/eps] so a degenerate column doesn't
                // produce NaN / Inf downstream.
                float v = (float)(Math.Pow(ax, alpha) / Math.Pow(wx, oneMinusAlpha));
                if (float.IsNaN(v) || float.IsInfinity(v)) v = 1f;
                // Manual clamp for net471 compatibility (Math.Clamp is net5+).
                if (v < eps) v = eps;
                else if (v > inv) v = inv;
                s[j] = v;
            }
        }
        return s;
    }

    /// <summary>
    /// Apply the smoothing factor to a weight tensor in place. Weight
    /// layout is row-major <c>[outC, inC]</c>; we multiply each column
    /// <c>j</c> by <c>s[j]</c>.
    /// </summary>
    public static void ApplyToWeights(
        Span<float> weights, int outC, int inC, ReadOnlySpan<float> smoothingFactor)
    {
        if (outC < 0)
            throw new ArgumentOutOfRangeException(nameof(outC), "must be non-negative.");
        if (inC < 0)
            throw new ArgumentOutOfRangeException(nameof(inC), "must be non-negative.");
        if (smoothingFactor.Length != inC)
            throw new ArgumentException(
                $"smoothingFactor length {smoothingFactor.Length} must match inC {inC}.");
        // int multiplication wraps silently on realistic LLM shapes
        // (e.g. 50k × 50k overflows int32), which would let an
        // undersized weights buffer slip past the length check. Do the
        // product in long.
        long required = (long)outC * inC;
        if (weights.Length < required)
            throw new ArgumentException(
                $"weights length {weights.Length} < outC*inC = {required}.", nameof(weights));
        if (outC == 0 || inC == 0)
            return;

        MultiplyRowsInPlace(weights, outC, inC, smoothingFactor);
    }

    /// <summary>
    /// Apply the inverse smoothing factor to an activation tensor in
    /// place. Activation layout is <c>[batch, inC]</c>; we divide each
    /// column <c>j</c> by <c>s[j]</c>.
    /// </summary>
    public static void ApplyToActivations(
        Span<float> activations, int batch, int inC, ReadOnlySpan<float> smoothingFactor)
    {
        if (batch < 0)
            throw new ArgumentOutOfRangeException(nameof(batch), "must be non-negative.");
        if (inC < 0)
            throw new ArgumentOutOfRangeException(nameof(inC), "must be non-negative.");
        if (smoothingFactor.Length != inC)
            throw new ArgumentException(
                $"smoothingFactor length {smoothingFactor.Length} must match inC {inC}.");
        long required = (long)batch * inC;
        if (activations.Length < required)
            throw new ArgumentException(
                $"activations length {activations.Length} < batch*inC = {required}.",
                nameof(activations));
        if (batch == 0 || inC == 0)
            return;

        if (batch == 1)
        {
            DivideRowInPlace(activations, inC, smoothingFactor);
            return;
        }

        // Precompute 1/s[j] once so the batch*inC loop uses SIMD multiplies instead of divisions.
        if (inC <= 256)
        {
            Span<float> invS = stackalloc float[inC];
            ComputeReciprocals(smoothingFactor, invS);
            ScaleRowsInPlace(activations, batch, inC, smoothingFactor, invS);
        }
        else
        {
            float[] rented = ArrayPool<float>.Shared.Rent(inC);
            try
            {
                Span<float> invS = rented.AsSpan(0, inC);
                ComputeReciprocals(smoothingFactor, invS);
                ScaleRowsInPlace(activations, batch, inC, smoothingFactor, invS);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(rented);
            }
        }
    }

    /// <summary>
    /// Convenience helper: compute per-channel absmax of a
    /// <c>[rows, cols]</c> row-major float tensor along the column
    /// axis. Used to feed
    /// <see cref="ComputeSmoothingFactor"/>.
    /// </summary>
    public static float[] PerColumnAbsMax(ReadOnlySpan<float> data, int rows, int cols)
    {
        if (rows < 0)
            throw new ArgumentOutOfRangeException(nameof(rows), "must be non-negative.");
        if (cols < 0)
            throw new ArgumentOutOfRangeException(nameof(cols), "must be non-negative.");
        long required = (long)rows * cols;
        if (data.Length < required)
            throw new ArgumentException(
                $"data length {data.Length} < rows*cols = {required}.", nameof(data));
        var result = new float[cols];
        if (rows == 0 || cols == 0)
            return result;

        int vecWidth = Vector<float>.Count;
        int simdEnd = cols - (cols % vecWidth);
        ref float dataRef = ref MemoryMarshal.GetReference(data);
        ref float resRef = ref result[0];

        for (int i = 0; i < rows; i++)
        {
            int rowBase = i * cols;
            int j = 0;
            if (Vector.IsHardwareAccelerated && simdEnd > 0)
            {
                for (; j < simdEnd; j += vecWidth)
                {
                    var vData = Unsafe.ReadUnaligned<Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dataRef, rowBase + j)));
                    var vRes = Unsafe.ReadUnaligned<Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref resRef, j)));
                    var vMax = Vector.Max(vRes, Vector.Abs(vData));
                    Unsafe.WriteUnaligned(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref resRef, j)), vMax);
                }
            }
            for (; j < cols; j++)
            {
                float a = Math.Abs(Unsafe.Add(ref dataRef, rowBase + j));
                ref float r = ref Unsafe.Add(ref resRef, j);
                if (a > r) r = a;
            }
        }
        return result;
    }

    private static void ComputeReciprocals(ReadOnlySpan<float> src, Span<float> dst)
    {
        int n = src.Length;
        int vecWidth = Vector<float>.Count;
        int j = 0;
        if (Vector.IsHardwareAccelerated && n >= vecWidth)
        {
            var vOne = Vector<float>.One;
            int simdEnd = n - (n % vecWidth);
            ref float srcRef = ref MemoryMarshal.GetReference(src);
            ref float dstRef = ref MemoryMarshal.GetReference(dst);
            for (; j < simdEnd; j += vecWidth)
            {
                var v = Unsafe.ReadUnaligned<Vector<float>>(
                    ref Unsafe.As<float, byte>(ref Unsafe.Add(ref srcRef, j)));
                Unsafe.WriteUnaligned(
                    ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dstRef, j)), vOne / v);
            }
        }
        for (; j < n; j++)
            dst[j] = 1f / src[j];
    }

    // Multiplies by the precomputed reciprocals when every one is a normal float; a factor whose reciprocal
    // overflows or goes subnormal (|s| near float.MinValue or float.MaxValue) loses the quotient, so those
    // batches divide directly, exactly like the single-row path.
    private static void ScaleRowsInPlace(Span<float> activations, int batch, int inC, ReadOnlySpan<float> smoothingFactor, ReadOnlySpan<float> invS)
    {
        for (int j = 0; j < invS.Length; j++)
        {
            float r = Math.Abs(invS[j]);
            if (float.IsNaN(r) || float.IsInfinity(r) || (r != 0f && r < 1.17549435e-38f))
            {
                for (int b = 0; b < batch; b++)
                    DivideRowInPlace(activations.Slice(b * inC, inC), inC, smoothingFactor);
                return;
            }
        }
        // A normal reciprocal above 1 can still overflow x * (1/s) where x / s is finite (3.6e31 * 9.5e6). The
        // product of two floats is exact in double, so one absmax pass decides whether any element could.
        double maxInv = 0;
        for (int j = 0; j < invS.Length; j++) maxInv = Math.Max(maxInv, Math.Abs((double)invS[j]));
        if (maxInv > 1.0)
        {
            float absMax = 0f;
            var all = activations.Slice(0, batch * inC);
            for (int k = 0; k < all.Length; k++)
            {
                float a = Math.Abs(all[k]);
                if (a > absMax && !float.IsInfinity(a)) absMax = a;
            }
            if ((double)absMax * maxInv > float.MaxValue)
            {
                for (int b = 0; b < batch; b++)
                    DivideRowInPlace(activations.Slice(b * inC, inC), inC, smoothingFactor);
                return;
            }
        }
        MultiplyRowsInPlace(activations, batch, inC, invS);
    }

    private static void DivideRowInPlace(Span<float> row, int cols, ReadOnlySpan<float> denom)
    {
        int vecWidth = Vector<float>.Count;
        int j = 0;
        if (Vector.IsHardwareAccelerated && cols >= vecWidth)
        {
            int simdEnd = cols - (cols % vecWidth);
            ref float rowRef = ref MemoryMarshal.GetReference(row);
            ref float denRef = ref MemoryMarshal.GetReference(denom);
            for (; j < simdEnd; j += vecWidth)
            {
                var vR = Unsafe.ReadUnaligned<Vector<float>>(
                    ref Unsafe.As<float, byte>(ref Unsafe.Add(ref rowRef, j)));
                var vD = Unsafe.ReadUnaligned<Vector<float>>(
                    ref Unsafe.As<float, byte>(ref Unsafe.Add(ref denRef, j)));
                Unsafe.WriteUnaligned(
                    ref Unsafe.As<float, byte>(ref Unsafe.Add(ref rowRef, j)), vR / vD);
            }
        }
        for (; j < cols; j++)
            row[j] /= denom[j];
    }

    private static void MultiplyRowsInPlace(Span<float> matrix, int rows, int cols, ReadOnlySpan<float> scale)
    {
        int vecWidth = Vector<float>.Count;
        int simdEnd = cols - (cols % vecWidth);
        ref float matRef = ref MemoryMarshal.GetReference(matrix);
        ref float scaleRef = ref MemoryMarshal.GetReference(scale);

        for (int i = 0; i < rows; i++)
        {
            int rowBase = i * cols;
            int j = 0;
            if (Vector.IsHardwareAccelerated && simdEnd > 0)
            {
                for (; j < simdEnd; j += vecWidth)
                {
                    var vM = Unsafe.ReadUnaligned<Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref matRef, rowBase + j)));
                    var vS = Unsafe.ReadUnaligned<Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref scaleRef, j)));
                    Unsafe.WriteUnaligned(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref matRef, rowBase + j)), vM * vS);
                }
            }
            for (; j < cols; j++)
                Unsafe.Add(ref matRef, rowBase + j) *= Unsafe.Add(ref scaleRef, j);
        }
    }
}
