using System;
using System.Runtime.InteropServices;
using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Engines.BlasManaged;

/// <summary>
/// Applies an element-wise activation to each cell of the C output matrix.
/// Supports the activations enumerated in <see cref="FusedActivationType"/>.
/// </summary>
internal static class ActivationEpilogue
{
    public static void Apply<T>(Span<T> c, int ldc, int m, int n, FusedActivationType activation, FusedActivationParams? p = null)
        where T : unmanaged
    {
        if (activation == FusedActivationType.None) return;

        if (typeof(T) == typeof(double))
        {
            var cd = MemoryMarshal.Cast<T, double>(c);
            // Channel/row-wise (PReLU, softmax family, Sparsemax, Squash, …) via the
            // shared helper so this path matches CpuFusedOperations exactly.
            if (AiDotNet.Tensors.Helpers.RowwiseFusedActivations.Handles(activation))
                AiDotNet.Tensors.Helpers.RowwiseFusedActivations.ApplyDouble(cd, ldc, m, n, activation, p);
            else
                ApplyFp64(cd, ldc, m, n, activation, p);
            return;
        }
        if (typeof(T) == typeof(float))
        {
            var cf = MemoryMarshal.Cast<T, float>(c);
            if (AiDotNet.Tensors.Helpers.RowwiseFusedActivations.Handles(activation))
                AiDotNet.Tensors.Helpers.RowwiseFusedActivations.ApplyFloat(cf, ldc, m, n, activation, p);
            else
                ApplyFp32(cf, ldc, m, n, activation, p);
            return;
        }
        throw new NotSupportedException($"ActivationEpilogue does not support T={typeof(T).Name}.");
    }

    [MethodImpl(Hot)]
    private static void ApplyFp64(Span<double> c, int ldc, int m, int n, FusedActivationType activation, FusedActivationParams? p = null)
    {
        switch (activation)
        {
            case FusedActivationType.ReLU:
                if (m > 0 && n > 0)
                {
                    ref double cRef = ref MemoryMarshal.GetReference(c);
                    int w = System.Numerics.Vector<double>.Count;
                    bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= w;
                    var vZero = System.Numerics.Vector<double>.Zero;
                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * ldc;
                        int j = 0;
#if NET5_0_OR_GREATER
                        if (useSimd)
                        {
                            for (; j <= n - w; j += w)
                            {
                                var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, rowOff + j)));
                                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, rowOff + j)), ClampBelow(v, vZero));
                            }
                        }
#endif
                        for (; j < n; j++)
                        {
                            double v = Unsafe.Add(ref cRef, rowOff + j);
                            if (v < 0) Unsafe.Add(ref cRef, rowOff + j) = 0;
                        }
                    }
                }
                break;
            case FusedActivationType.LeakyReLU:
            {
                double slope = p?.Alpha ?? 0.01; // default leaky slope 0.01
                if (m > 0 && n > 0)
                {
                    ref double cRef = ref MemoryMarshal.GetReference(c);
                    int w = System.Numerics.Vector<double>.Count;
                    bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= w;
                    var vZero = System.Numerics.Vector<double>.Zero;
                    var vSlope = new System.Numerics.Vector<double>(slope);
                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * ldc;
                        int j = 0;
#if NET5_0_OR_GREATER
                        if (useSimd)
                        {
                            for (; j <= n - w; j += w)
                            {
                                var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, rowOff + j)));
                                var mask = System.Numerics.Vector.GreaterThanOrEqual(v, vZero);
                                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, rowOff + j)), System.Numerics.Vector.ConditionalSelect(mask, v, v * vSlope));
                            }
                        }
#endif
                        for (; j < n; j++)
                        {
                            double v = Unsafe.Add(ref cRef, rowOff + j);
                            Unsafe.Add(ref cRef, rowOff + j) = v >= 0 ? v : slope * v;
                        }
                    }
                }
                break;
            }
            case FusedActivationType.Sigmoid:
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                    {
                        double v = c[i * ldc + j];
                        c[i * ldc + j] = 1.0 / (1.0 + Math.Exp(-v));
                    }
                break;
            case FusedActivationType.Tanh:
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                        c[i * ldc + j] = Math.Tanh(c[i * ldc + j]);
                break;
            case FusedActivationType.GELU:
                // Approximate GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
                const double sqrt2OverPi = 0.7978845608028654;
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                    {
                        double x = c[i * ldc + j];
                        double inner = sqrt2OverPi * (x + 0.044715 * x * x * x);
                        c[i * ldc + j] = 0.5 * x * (1.0 + Math.Tanh(inner));
                    }
                break;
            case FusedActivationType.Swish:
                // f(x) = x * sigmoid(x)
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                    {
                        double x = c[i * ldc + j];
                        c[i * ldc + j] = x / (1.0 + Math.Exp(-x));
                    }
                break;
            case FusedActivationType.Mish:
                // f(x) = x * tanh(softplus(x)) = x * tanh(log(1 + exp(x)))
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                    {
                        double x = c[i * ldc + j];
                        double sp = Math.Log(1.0 + Math.Exp(x));
                        c[i * ldc + j] = x * Math.Tanh(sp);
                    }
                break;
            case FusedActivationType.ELU:
            {
                // f(x) = x if x > 0 else alpha * (exp(x) - 1); alpha default 1.
                double a = p?.Alpha ?? 1.0;
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                    {
                        double x = c[i * ldc + j];
                        c[i * ldc + j] = x > 0 ? x : a * (Math.Exp(x) - 1.0);
                    }
                break;
            }
            case FusedActivationType.CELU:
            {
                // max(0,x)+min(0,a*(exp(x/a)-1)) → piecewise: x>=0 ? x : a*(exp(x/a)-1).
                double a = p?.Alpha ?? 1.0;
                if (!(a > 0.0))
                    throw new ArgumentOutOfRangeException(nameof(p), "CELU alpha must be > 0 (the activation divides by it).");
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                    {
                        double x = c[i * ldc + j];
                        c[i * ldc + j] = x >= 0 ? x : a * (Math.Exp(x / a) - 1.0);
                    }
                break;
            }
            case FusedActivationType.ThresholdedReLU:
            {
                double t = p?.Theta ?? 1.0;
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                    {
                        double x = c[i * ldc + j];
                        c[i * ldc + j] = x > t ? x : 0.0;
                    }
                break;
            }
            case FusedActivationType.ScaledTanh:
            {
                double a = p?.Alpha ?? 1.0, b = p?.Beta ?? 1.0;
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                        c[i * ldc + j] = a * Math.Tanh(b * c[i * ldc + j]);
                break;
            }
            case FusedActivationType.SELU:
                // scale * (x>0 ? x : alpha*(exp(x)-1)); Klambauer et al. 2017 constants.
                const double seluAlpha = 1.6732632423543772, seluScale = 1.0507009873554805;
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                    {
                        double x = c[i * ldc + j];
                        c[i * ldc + j] = seluScale * (x > 0 ? x : seluAlpha * (Math.Exp(x) - 1.0));
                    }
                break;
            case FusedActivationType.Softplus:
                // max(x, 0) + log(1 + exp(-|x|)): exp never overflows, and exact to double precision on both tails.
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                    {
                        double x = c[i * ldc + j];
                        c[i * ldc + j] = Math.Max(x, 0.0) + Math.Log(1.0 + Math.Exp(-Math.Abs(x)));
                    }
                break;
            case FusedActivationType.HardSwish:
                if (m > 0 && n > 0)
                {
                    ref double cRef = ref MemoryMarshal.GetReference(c);
                    int w = System.Numerics.Vector<double>.Count;
                    bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= w;
                    var vZero = System.Numerics.Vector<double>.Zero;
                    var vOne = System.Numerics.Vector<double>.One;
                    var vThree = new System.Numerics.Vector<double>(3.0);
                    var vInvSix = new System.Numerics.Vector<double>(1.0 / 6.0);
                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * ldc;
                        int j = 0;
#if NET5_0_OR_GREATER
                        if (useSimd)
                        {
                            for (; j <= n - w; j += w)
                            {
                                var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, rowOff + j)));
                                var vt = ClampAbove(ClampBelow((vx + vThree) * vInvSix, vZero), vOne);
                                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, rowOff + j)), vx * vt);
                            }
                        }
#endif
                        for (; j < n; j++)
                        {
                            double x = Unsafe.Add(ref cRef, rowOff + j);
                            double t = (x + 3.0) / 6.0;
                            t = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
                            Unsafe.Add(ref cRef, rowOff + j) = x * t;
                        }
                    }
                }
                break;
            case FusedActivationType.HardSigmoid:
                if (m > 0 && n > 0)
                {
                    ref double cRef = ref MemoryMarshal.GetReference(c);
                    int w = System.Numerics.Vector<double>.Count;
                    bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= w;
                    var vZero = System.Numerics.Vector<double>.Zero;
                    var vOne = System.Numerics.Vector<double>.One;
                    var vThree = new System.Numerics.Vector<double>(3.0);
                    var vInvSix = new System.Numerics.Vector<double>(1.0 / 6.0);
                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * ldc;
                        int j = 0;
#if NET5_0_OR_GREATER
                        if (useSimd)
                        {
                            for (; j <= n - w; j += w)
                            {
                                var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, rowOff + j)));
                                var vt = ClampAbove(ClampBelow((vx + vThree) * vInvSix, vZero), vOne);
                                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, rowOff + j)), vt);
                            }
                        }
#endif
                        for (; j < n; j++)
                        {
                            double t = (Unsafe.Add(ref cRef, rowOff + j) + 3.0) / 6.0;
                            Unsafe.Add(ref cRef, rowOff + j) = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
                        }
                    }
                }
                break;
            case FusedActivationType.HardTanh:
                if (m > 0 && n > 0)
                {
                    ref double cRef = ref MemoryMarshal.GetReference(c);
                    int w = System.Numerics.Vector<double>.Count;
                    bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= w;
                    var vLo = new System.Numerics.Vector<double>(-1.0);
                    var vHi = System.Numerics.Vector<double>.One;
                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * ldc;
                        int j = 0;
#if NET5_0_OR_GREATER
                        if (useSimd)
                        {
                            for (; j <= n - w; j += w)
                            {
                                var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, rowOff + j)));
                                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, rowOff + j)), ClampAbove(ClampBelow(vx, vLo), vHi));
                            }
                        }
#endif
                        for (; j < n; j++)
                        {
                            double x = Unsafe.Add(ref cRef, rowOff + j);
                            Unsafe.Add(ref cRef, rowOff + j) = x < -1.0 ? -1.0 : (x > 1.0 ? 1.0 : x);
                        }
                    }
                }
                break;
            case FusedActivationType.ReLU6:
                if (m > 0 && n > 0)
                {
                    ref double cRef = ref MemoryMarshal.GetReference(c);
                    int w = System.Numerics.Vector<double>.Count;
                    bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= w;
                    var vLo = System.Numerics.Vector<double>.Zero;
                    var vHi = new System.Numerics.Vector<double>(6.0);
                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * ldc;
                        int j = 0;
#if NET5_0_OR_GREATER
                        if (useSimd)
                        {
                            for (; j <= n - w; j += w)
                            {
                                var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, rowOff + j)));
                                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, rowOff + j)), ClampAbove(ClampBelow(vx, vLo), vHi));
                            }
                        }
#endif
                        for (; j < n; j++)
                        {
                            double x = Unsafe.Add(ref cRef, rowOff + j);
                            Unsafe.Add(ref cRef, rowOff + j) = x < 0.0 ? 0.0 : (x > 6.0 ? 6.0 : x);
                        }
                    }
                }
                break;
            case FusedActivationType.SoftSign:
                if (m > 0 && n > 0)
                {
                    ref double cRef = ref MemoryMarshal.GetReference(c);
                    int w = System.Numerics.Vector<double>.Count;
                    bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= w;
                    var vOne = System.Numerics.Vector<double>.One;
                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * ldc;
                        int j = 0;
#if NET5_0_OR_GREATER
                        if (useSimd)
                        {
                            for (; j <= n - w; j += w)
                            {
                                var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, rowOff + j)));
                                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, rowOff + j)), vx / (vOne + System.Numerics.Vector.Abs(vx)));
                            }
                        }
#endif
                        for (; j < n; j++)
                        {
                            double x = Unsafe.Add(ref cRef, rowOff + j);
                            Unsafe.Add(ref cRef, rowOff + j) = x / (1.0 + Math.Abs(x));
                        }
                    }
                }
                break;
            case FusedActivationType.None:
                break;
            default:
            {
                // Any other pointwise activation (RReLU, Sign, BentIdentity, Gaussian,
                // LiSHT, ISRU, SQRBF, BinarySpiking, …) — resolve the scalar map once
                // from the shared registry. Row/channel-wise types never reach here
                // (intercepted in Apply<T> via RowwiseFusedActivations).
                var fn = Helpers.CpuFusedOperations.GetDoubleActivation(activation, p);
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                        c[i * ldc + j] = fn(c[i * ldc + j]);
                break;
            }
        }
    }

    [MethodImpl(Hot)]
    private static void ApplyFp32(Span<float> c, int ldc, int m, int n, FusedActivationType activation, FusedActivationParams? p = null)
    {
        switch (activation)
        {
            case FusedActivationType.ReLU:
                if (m > 0 && n > 0)
                {
                    ref float cRef = ref MemoryMarshal.GetReference(c);
                    int w = System.Numerics.Vector<float>.Count;
                    bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= w;
                    var vZero = System.Numerics.Vector<float>.Zero;
                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * ldc;
                        int j = 0;
#if NET5_0_OR_GREATER
                        if (useSimd)
                        {
                            for (; j <= n - w; j += w)
                            {
                                var v = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, rowOff + j)));
                                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, rowOff + j)), ClampBelow(v, vZero));
                            }
                        }
#endif
                        for (; j < n; j++)
                        {
                            float v = Unsafe.Add(ref cRef, rowOff + j);
                            if (v < 0) Unsafe.Add(ref cRef, rowOff + j) = 0;
                        }
                    }
                }
                break;
            case FusedActivationType.LeakyReLU:
            {
                float slope = p?.Alpha ?? 0.01f;
                if (m > 0 && n > 0)
                {
                    ref float cRef = ref MemoryMarshal.GetReference(c);
                    int w = System.Numerics.Vector<float>.Count;
                    bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= w;
                    var vZero = System.Numerics.Vector<float>.Zero;
                    var vSlope = new System.Numerics.Vector<float>(slope);
                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * ldc;
                        int j = 0;
#if NET5_0_OR_GREATER
                        if (useSimd)
                        {
                            for (; j <= n - w; j += w)
                            {
                                var v = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, rowOff + j)));
                                var mask = System.Numerics.Vector.GreaterThanOrEqual(v, vZero);
                                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, rowOff + j)), System.Numerics.Vector.ConditionalSelect(mask, v, v * vSlope));
                            }
                        }
#endif
                        for (; j < n; j++)
                        {
                            float v = Unsafe.Add(ref cRef, rowOff + j);
                            Unsafe.Add(ref cRef, rowOff + j) = v >= 0 ? v : slope * v;
                        }
                    }
                }
                break;
            }
            case FusedActivationType.Sigmoid:
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                    {
                        float v = c[i * ldc + j];
                        c[i * ldc + j] = (float)(1.0 / (1.0 + Math.Exp(-v)));
                    }
                break;
            case FusedActivationType.Tanh:
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                        c[i * ldc + j] = (float)Math.Tanh(c[i * ldc + j]);
                break;
            case FusedActivationType.GELU:
                const float sqrt2OverPiF = 0.79788458f;
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                    {
                        float x = c[i * ldc + j];
                        float inner = sqrt2OverPiF * (x + 0.044715f * x * x * x);
                        c[i * ldc + j] = 0.5f * x * (1.0f + (float)Math.Tanh(inner));
                    }
                break;
            case FusedActivationType.Swish:
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                    {
                        float x = c[i * ldc + j];
                        c[i * ldc + j] = (float)(x / (1.0 + Math.Exp(-x)));
                    }
                break;
            case FusedActivationType.Mish:
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                    {
                        float x = c[i * ldc + j];
                        float sp = (float)Math.Log(1.0 + Math.Exp(x));
                        c[i * ldc + j] = x * (float)Math.Tanh(sp);
                    }
                break;
            case FusedActivationType.ELU:
            {
                float a = p?.Alpha ?? 1f;
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                    {
                        float x = c[i * ldc + j];
                        c[i * ldc + j] = x > 0 ? x : a * (float)(Math.Exp(x) - 1.0);
                    }
                break;
            }
            case FusedActivationType.CELU:
            {
                float a = p?.Alpha ?? 1f;
                if (!(a > 0f))
                    throw new ArgumentOutOfRangeException(nameof(p), "CELU alpha must be > 0 (the activation divides by it).");
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                    {
                        float x = c[i * ldc + j];
                        c[i * ldc + j] = x >= 0 ? x : a * (float)(Math.Exp(x / a) - 1.0);
                    }
                break;
            }
            case FusedActivationType.ThresholdedReLU:
            {
                float t = p?.Theta ?? 1f;
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                    {
                        float x = c[i * ldc + j];
                        c[i * ldc + j] = x > t ? x : 0f;
                    }
                break;
            }
            case FusedActivationType.ScaledTanh:
            {
                float a = p?.Alpha ?? 1f, b = p?.Beta ?? 1f;
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                        c[i * ldc + j] = a * (float)Math.Tanh(b * c[i * ldc + j]);
                break;
            }
            case FusedActivationType.SELU:
                const float seluAlphaF = 1.6732632f, seluScaleF = 1.0507010f;
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                    {
                        float x = c[i * ldc + j];
                        c[i * ldc + j] = seluScaleF * (x > 0 ? x : seluAlphaF * (float)(Math.Exp(x) - 1.0));
                    }
                break;
            case FusedActivationType.Softplus:
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                    {
                        float x = c[i * ldc + j];
                        c[i * ldc + j] = x > 20f ? x : (float)Math.Log(1.0 + Math.Exp(x));
                    }
                break;
            case FusedActivationType.HardSwish:
                if (m > 0 && n > 0)
                {
                    ref float cRef = ref MemoryMarshal.GetReference(c);
                    int w = System.Numerics.Vector<float>.Count;
                    bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= w;
                    var vZero = System.Numerics.Vector<float>.Zero;
                    var vOne = System.Numerics.Vector<float>.One;
                    var vThree = new System.Numerics.Vector<float>(3f);
                    var vInvSix = new System.Numerics.Vector<float>(1f / 6f);
                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * ldc;
                        int j = 0;
#if NET5_0_OR_GREATER
                        if (useSimd)
                        {
                            for (; j <= n - w; j += w)
                            {
                                var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, rowOff + j)));
                                var vt = ClampAbove(ClampBelow((vx + vThree) * vInvSix, vZero), vOne);
                                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, rowOff + j)), vx * vt);
                            }
                        }
#endif
                        for (; j < n; j++)
                        {
                            float x = Unsafe.Add(ref cRef, rowOff + j);
                            float t = (x + 3f) / 6f;
                            t = t < 0f ? 0f : (t > 1f ? 1f : t);
                            Unsafe.Add(ref cRef, rowOff + j) = x * t;
                        }
                    }
                }
                break;
            case FusedActivationType.HardSigmoid:
                if (m > 0 && n > 0)
                {
                    ref float cRef = ref MemoryMarshal.GetReference(c);
                    int w = System.Numerics.Vector<float>.Count;
                    bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= w;
                    var vZero = System.Numerics.Vector<float>.Zero;
                    var vOne = System.Numerics.Vector<float>.One;
                    var vThree = new System.Numerics.Vector<float>(3f);
                    var vInvSix = new System.Numerics.Vector<float>(1f / 6f);
                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * ldc;
                        int j = 0;
#if NET5_0_OR_GREATER
                        if (useSimd)
                        {
                            for (; j <= n - w; j += w)
                            {
                                var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, rowOff + j)));
                                var vt = ClampAbove(ClampBelow((vx + vThree) * vInvSix, vZero), vOne);
                                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, rowOff + j)), vt);
                            }
                        }
#endif
                        for (; j < n; j++)
                        {
                            float t = (Unsafe.Add(ref cRef, rowOff + j) + 3f) / 6f;
                            Unsafe.Add(ref cRef, rowOff + j) = t < 0f ? 0f : (t > 1f ? 1f : t);
                        }
                    }
                }
                break;
            case FusedActivationType.HardTanh:
                if (m > 0 && n > 0)
                {
                    ref float cRef = ref MemoryMarshal.GetReference(c);
                    int w = System.Numerics.Vector<float>.Count;
                    bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= w;
                    var vLo = new System.Numerics.Vector<float>(-1f);
                    var vHi = System.Numerics.Vector<float>.One;
                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * ldc;
                        int j = 0;
#if NET5_0_OR_GREATER
                        if (useSimd)
                        {
                            for (; j <= n - w; j += w)
                            {
                                var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, rowOff + j)));
                                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, rowOff + j)), ClampAbove(ClampBelow(vx, vLo), vHi));
                            }
                        }
#endif
                        for (; j < n; j++)
                        {
                            float x = Unsafe.Add(ref cRef, rowOff + j);
                            Unsafe.Add(ref cRef, rowOff + j) = x < -1f ? -1f : (x > 1f ? 1f : x);
                        }
                    }
                }
                break;
            case FusedActivationType.ReLU6:
                if (m > 0 && n > 0)
                {
                    ref float cRef = ref MemoryMarshal.GetReference(c);
                    int w = System.Numerics.Vector<float>.Count;
                    bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= w;
                    var vLo = System.Numerics.Vector<float>.Zero;
                    var vHi = new System.Numerics.Vector<float>(6f);
                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * ldc;
                        int j = 0;
#if NET5_0_OR_GREATER
                        if (useSimd)
                        {
                            for (; j <= n - w; j += w)
                            {
                                var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, rowOff + j)));
                                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, rowOff + j)), ClampAbove(ClampBelow(vx, vLo), vHi));
                            }
                        }
#endif
                        for (; j < n; j++)
                        {
                            float x = Unsafe.Add(ref cRef, rowOff + j);
                            Unsafe.Add(ref cRef, rowOff + j) = x < 0f ? 0f : (x > 6f ? 6f : x);
                        }
                    }
                }
                break;
            case FusedActivationType.SoftSign:
                if (m > 0 && n > 0)
                {
                    ref float cRef = ref MemoryMarshal.GetReference(c);
                    int w = System.Numerics.Vector<float>.Count;
                    bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= w;
                    var vOne = System.Numerics.Vector<float>.One;
                    for (int i = 0; i < m; i++)
                    {
                        int rowOff = i * ldc;
                        int j = 0;
#if NET5_0_OR_GREATER
                        if (useSimd)
                        {
                            for (; j <= n - w; j += w)
                            {
                                var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, rowOff + j)));
                                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, rowOff + j)), vx / (vOne + System.Numerics.Vector.Abs(vx)));
                            }
                        }
#endif
                        for (; j < n; j++)
                        {
                            float x = Unsafe.Add(ref cRef, rowOff + j);
                            Unsafe.Add(ref cRef, rowOff + j) = x / (1f + Math.Abs(x));
                        }
                    }
                }
                break;
            case FusedActivationType.None:
                break;
            default:
            {
                // Other pointwise activations resolved from the shared registry
                // (row/channel-wise types are intercepted in Apply<T>).
                var fn = Helpers.CpuFusedOperations.GetFloatActivation(activation, p);
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                        c[i * ldc + j] = fn(c[i * ldc + j]);
                break;
            }
        }
    }

#if NET5_0_OR_GREATER
    // Lane-wise x < lo ? lo : x and x > hi ? hi : x, matching the scalar tails: a NaN lane stays NaN and -0 stays -0.
    // Vector.Max/Min differ across runtimes (net8 returns the bound for NaN), so they cannot be used here.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static System.Numerics.Vector<T> ClampBelow<T>(System.Numerics.Vector<T> x, System.Numerics.Vector<T> lo) where T : struct
        => System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.LessThan<T>(x, lo), lo, x);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static System.Numerics.Vector<T> ClampAbove<T>(System.Numerics.Vector<T> x, System.Numerics.Vector<T> hi) where T : struct
        => System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.GreaterThan<T>(x, hi), hi, x);
#endif
}
