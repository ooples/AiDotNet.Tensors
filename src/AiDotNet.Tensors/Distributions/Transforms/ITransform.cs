using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Distributions.Constraints;

namespace AiDotNet.Tensors.Distributions.Transforms;

/// <summary>
/// Bijective transform with a tractable log-absolute-determinant of the Jacobian.
/// Composing distributions with transforms is the foundation of normalising flows
/// (e.g. RealNVP, MAF) and the <c>TransformedDistribution</c> wrapper.
/// </summary>
public interface ITransform
{
    /// <summary>Domain of the forward map.</summary>
    IConstraint Domain { get; }
    /// <summary>Codomain (= range) of the forward map.</summary>
    IConstraint Codomain { get; }
    /// <summary>True if the Jacobian determinant is constant in <c>x</c>.</summary>
    bool ConstantJacobian { get; }

    /// <summary>True iff <c>Forward(x)</c> produces an output of the same length as <c>x</c>.
    /// Dimension-changing transforms (e.g. <c>StickBreakingTransform</c>: K-1 → K, or
    /// <c>CorrCholeskyTransform</c>: N(N-1)/2 → N²) report <c>false</c>; <c>TransformedDistribution</c>
    /// uses this to refuse to score samples through chains it cannot index correctly.</summary>
    bool IsDimensionPreserving { get; }

    /// <summary>Forward map y = f(x).</summary>
    float[] Forward(float[] x);
    /// <summary>Inverse map x = f⁻¹(y).</summary>
    float[] Inverse(float[] y);
    /// <summary>log |det df/dx| evaluated at x. Same length as <paramref name="x"/>.</summary>
    float[] LogAbsDetJacobian(float[] x, float[] y);
}

/// <summary>Affine transform y = loc + scale · x.</summary>
public sealed class AffineTransform : ITransform
{
    /// <summary>Translation.</summary>
    public float Loc { get; }
    /// <summary>Scaling factor (must be non-zero).</summary>
    public float Scale { get; }
    /// <summary>Build an affine transform.</summary>
    public AffineTransform(float loc, float scale)
    {
        if (scale == 0f) throw new ArgumentException("scale must be non-zero.");
        Loc = loc; Scale = scale;
    }
    /// <inheritdoc />
    public IConstraint Domain => RealConstraint.Instance;
    /// <inheritdoc />
    public IConstraint Codomain => RealConstraint.Instance;
    /// <inheritdoc />
    public bool ConstantJacobian => true;
    /// <inheritdoc />
    public bool IsDimensionPreserving => true;
    /// <inheritdoc />
    public float[] Forward(float[] x)
    {
        int n = x.Length;
        var y = new float[n];
        int i = 0;
#if NET5_0_OR_GREATER
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
        {
            int wv = System.Numerics.Vector<float>.Count;
            var vLoc = new System.Numerics.Vector<float>(Loc);
            var vScale = new System.Numerics.Vector<float>(Scale);
            ref float xRef = ref MemoryMarshal.GetArrayDataReference(x);
            ref float yRef = ref MemoryMarshal.GetArrayDataReference(y);
            for (; i <= n - wv; i += wv)
            {
                var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref xRef, i)));
                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref yRef, i)), vLoc + vScale * vx);
            }
        }
#endif
        for (; i < n; i++) y[i] = Loc + Scale * x[i];
        return y;
    }
    /// <inheritdoc />
    public float[] Inverse(float[] y)
    {
        int n = y.Length;
        var x = new float[n];
        float invScale = 1f / Scale;
        // A subnormal scale has no finite reciprocal; divide directly in that case.
        if (float.IsInfinity(invScale))
        {
            for (int k = 0; k < n; k++) x[k] = (y[k] - Loc) / Scale;
            return x;
        }
        int i = 0;
#if NET5_0_OR_GREATER
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
        {
            int wv = System.Numerics.Vector<float>.Count;
            var vLoc = new System.Numerics.Vector<float>(Loc);
            var vInv = new System.Numerics.Vector<float>(invScale);
            ref float yRef = ref MemoryMarshal.GetArrayDataReference(y);
            ref float xRef = ref MemoryMarshal.GetArrayDataReference(x);
            for (; i <= n - wv; i += wv)
            {
                var vy = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref yRef, i)));
                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref xRef, i)), (vy - vLoc) * vInv);
            }
        }
#endif
        for (; i < n; i++) x[i] = (y[i] - Loc) * invScale;
        return x;
    }
    /// <inheritdoc />
    public float[] LogAbsDetJacobian(float[] x, float[] y)
    {
        float v = MathF.Log(MathF.Abs(Scale));
        var r = new float[x.Length];
#if NET5_0_OR_GREATER
        Array.Fill(r, v);
#else
        for (int i = 0; i < r.Length; i++) r[i] = v;
#endif
        return r;
    }
}

/// <summary>Exponential transform y = exp(x). Maps ℝ → (0, ∞).</summary>
public sealed class ExpTransform : ITransform
{
    /// <summary>Singleton instance.</summary>
    public static readonly ExpTransform Instance = new ExpTransform();
    /// <inheritdoc />
    public IConstraint Domain => RealConstraint.Instance;
    /// <inheritdoc />
    public IConstraint Codomain => PositiveConstraint.Instance;
    /// <inheritdoc />
    public bool ConstantJacobian => false;
    /// <inheritdoc />
    public bool IsDimensionPreserving => true;
    /// <inheritdoc />
    public float[] Forward(float[] x)
    {
        var y = new float[x.Length];
        for (int i = 0; i < x.Length; i++) y[i] = MathF.Exp(x[i]);
        return y;
    }
    /// <inheritdoc />
    public float[] Inverse(float[] y)
    {
        var x = new float[y.Length];
        for (int i = 0; i < y.Length; i++) x[i] = MathF.Log(y[i]);
        return x;
    }
    /// <inheritdoc />
    public float[] LogAbsDetJacobian(float[] x, float[] y)
    {
        // d(exp x)/dx = exp(x) = y. log|det| = x.
        var r = new float[x.Length];
        Array.Copy(x, r, x.Length);
        return r;
    }
}

/// <summary>Sigmoid transform y = σ(x). Maps ℝ → (0, 1).</summary>
public sealed class SigmoidTransform : ITransform
{
    /// <summary>Singleton instance.</summary>
    public static readonly SigmoidTransform Instance = new SigmoidTransform();
    /// <inheritdoc />
    public IConstraint Domain => RealConstraint.Instance;
    /// <inheritdoc />
    public IConstraint Codomain => UnitIntervalConstraint.Instance;
    /// <inheritdoc />
    public bool ConstantJacobian => false;
    /// <inheritdoc />
    public bool IsDimensionPreserving => true;
    /// <inheritdoc />
    public float[] Forward(float[] x)
    {
        var y = new float[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            float xi = x[i];
            y[i] = xi >= 0
                ? 1f / (1f + MathF.Exp(-xi))
                : MathF.Exp(xi) / (1f + MathF.Exp(xi));
        }
        return y;
    }
    /// <inheritdoc />
    public float[] Inverse(float[] y)
    {
        var x = new float[y.Length];
        for (int i = 0; i < y.Length; i++) x[i] = MathF.Log(y[i] / (1f - y[i]));
        return x;
    }
    /// <inheritdoc />
    public float[] LogAbsDetJacobian(float[] x, float[] y)
    {
        // log σ'(x) = -x - 2·softplus(-x) = log y + log(1-y)
        var r = new float[x.Length];
        for (int i = 0; i < r.Length; i++) r[i] = MathF.Log(y[i]) + MathF.Log(1f - y[i]);
        return r;
    }
}

/// <summary>Tanh transform y = tanh(x). Maps ℝ → (-1, 1).</summary>
public sealed class TanhTransform : ITransform
{
    /// <summary>Singleton instance.</summary>
    public static readonly TanhTransform Instance = new TanhTransform();
    /// <inheritdoc />
    public IConstraint Domain => RealConstraint.Instance;
    /// <inheritdoc />
    public IConstraint Codomain => new IntervalConstraint(-1f, 1f);
    /// <inheritdoc />
    public bool ConstantJacobian => false;
    /// <inheritdoc />
    public bool IsDimensionPreserving => true;
    /// <inheritdoc />
    public float[] Forward(float[] x)
    {
        var y = new float[x.Length];
        for (int i = 0; i < x.Length; i++) y[i] = MathF.Tanh(x[i]);
        return y;
    }
    /// <inheritdoc />
    public float[] Inverse(float[] y)
    {
        var x = new float[y.Length];
        for (int i = 0; i < y.Length; i++) x[i] = 0.5f * MathF.Log((1f + y[i]) / (1f - y[i]));
        return x;
    }
    /// <inheritdoc />
    public float[] LogAbsDetJacobian(float[] x, float[] y)
    {
        // log(1 - tanh(x)²) = log(sech(x)²) — written using softplus for numerical stability.
        var r = new float[x.Length];
        for (int i = 0; i < r.Length; i++)
        {
            float xi = x[i];
            // 2·log(2) - x - 2·softplus(-x) using log1p(exp(-2|x|)) for numerical stability
            float absX = MathF.Abs(xi);
            r[i] = 2f * (MathF.Log(2f) - absX - Softplus(-2f * absX));
        }
        return r;
    }
    private static float Softplus(float v) => v > 20f ? v : MathF.Log(1f + MathF.Exp(v));
}

/// <summary>Power transform y = x^exponent. Maps (0, ∞) → (0, ∞) when exponent ≠ 0.</summary>
public sealed class PowerTransform : ITransform
{
    /// <summary>Exponent.</summary>
    public float Exponent { get; }
    /// <summary>Build a power transform.</summary>
    public PowerTransform(float exponent)
    {
        if (exponent == 0f) throw new ArgumentException("exponent must be non-zero.");
        Exponent = exponent;
    }
    /// <inheritdoc />
    public IConstraint Domain => PositiveConstraint.Instance;
    /// <inheritdoc />
    public IConstraint Codomain => PositiveConstraint.Instance;
    /// <inheritdoc />
    public bool ConstantJacobian => false;
    /// <inheritdoc />
    public bool IsDimensionPreserving => true;
    /// <inheritdoc />
    public float[] Forward(float[] x)
    {
        int n = x.Length;
        var y = new float[n];
        if (Exponent == 2f)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
            {
                int wv = System.Numerics.Vector<float>.Count;
                ref float xRef = ref MemoryMarshal.GetArrayDataReference(x);
                ref float yRef = ref MemoryMarshal.GetArrayDataReference(y);
                for (; i <= n - wv; i += wv)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref xRef, i)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref yRef, i)), vx * vx);
                }
            }
#endif
            for (; i < n; i++) y[i] = x[i] * x[i];
            return y;
        }
        if (Exponent == 0.5f)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
            {
                int wv = System.Numerics.Vector<float>.Count;
                ref float xRef = ref MemoryMarshal.GetArrayDataReference(x);
                ref float yRef = ref MemoryMarshal.GetArrayDataReference(y);
                for (; i <= n - wv; i += wv)
                {
                    var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref xRef, i)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref yRef, i)), System.Numerics.Vector.SquareRoot(vx));
                }
            }
#endif
            for (; i < n; i++) y[i] = MathF.Sqrt(x[i]);
            return y;
        }
        for (int i = 0; i < n; i++) y[i] = MathF.Pow(x[i], Exponent);
        return y;
    }
    /// <inheritdoc />
    public float[] Inverse(float[] y)
    {
        int n = y.Length;
        var x = new float[n];
        if (Exponent == 2f)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
            {
                int wv = System.Numerics.Vector<float>.Count;
                ref float yRef = ref MemoryMarshal.GetArrayDataReference(y);
                ref float xRef = ref MemoryMarshal.GetArrayDataReference(x);
                for (; i <= n - wv; i += wv)
                {
                    var vy = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref yRef, i)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref xRef, i)), System.Numerics.Vector.SquareRoot(vy));
                }
            }
#endif
            for (; i < n; i++) x[i] = MathF.Sqrt(y[i]);
            return x;
        }
        if (Exponent == 0.5f)
        {
            int i = 0;
#if NET5_0_OR_GREATER
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
            {
                int wv = System.Numerics.Vector<float>.Count;
                ref float yRef = ref MemoryMarshal.GetArrayDataReference(y);
                ref float xRef = ref MemoryMarshal.GetArrayDataReference(x);
                for (; i <= n - wv; i += wv)
                {
                    var vy = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref yRef, i)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref xRef, i)), vy * vy);
                }
            }
#endif
            for (; i < n; i++) x[i] = y[i] * y[i];
            return x;
        }
        float invExp = 1f / Exponent;
        for (int i = 0; i < n; i++) x[i] = MathF.Pow(y[i], invExp);
        return x;
    }
    /// <inheritdoc />
    public float[] LogAbsDetJacobian(float[] x, float[] y)
    {
        // d(x^e)/dx = e · x^(e-1). log|det| = log|e| + (e-1) log x.
        var r = new float[x.Length];
        float logE = MathF.Log(MathF.Abs(Exponent));
        for (int i = 0; i < r.Length; i++) r[i] = logE + (Exponent - 1f) * MathF.Log(x[i]);
        return r;
    }
}

/// <summary>Composition of a list of transforms applied left-to-right.</summary>
public sealed class ComposeTransform : ITransform
{
    /// <summary>Sub-transforms applied in order.</summary>
    public ITransform[] Parts { get; }
    /// <summary>Build a composition.</summary>
    public ComposeTransform(params ITransform[] parts)
    {
        if (parts == null || parts.Length == 0) throw new ArgumentException("at least one transform required.");
        Parts = parts;
    }
    /// <inheritdoc />
    public IConstraint Domain => Parts[0].Domain;
    /// <inheritdoc />
    public IConstraint Codomain => Parts[Parts.Length - 1].Codomain;
    /// <inheritdoc />
    public bool ConstantJacobian
    {
        get { foreach (var p in Parts) if (!p.ConstantJacobian) return false; return true; }
    }
    /// <inheritdoc />
    public bool IsDimensionPreserving
    {
        get { foreach (var p in Parts) if (!p.IsDimensionPreserving) return false; return true; }
    }
    /// <inheritdoc />
    public float[] Forward(float[] x)
    {
        var v = x;
        foreach (var p in Parts) v = p.Forward(v);
        return v;
    }
    /// <inheritdoc />
    public float[] Inverse(float[] y)
    {
        var v = y;
        for (int i = Parts.Length - 1; i >= 0; i--) v = Parts[i].Inverse(v);
        return v;
    }
    /// <inheritdoc />
    public float[] LogAbsDetJacobian(float[] x, float[] y)
    {
        // Walk left-to-right, accumulating log|det| at each intermediate step.
        var sum = new float[x.Length];
        var v = x;
        foreach (var p in Parts)
        {
            var next = p.Forward(v);
            var ld = p.LogAbsDetJacobian(v, next);
            int n = sum.Length;
            int i = 0;
#if NET5_0_OR_GREATER
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
            {
                int wv = System.Numerics.Vector<float>.Count;
                ref float sRef = ref MemoryMarshal.GetArrayDataReference(sum);
                ref float lRef = ref MemoryMarshal.GetArrayDataReference(ld);
                for (; i <= n - wv; i += wv)
                {
                    var vs = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref sRef, i)));
                    var vl = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref lRef, i)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref sRef, i)), vs + vl);
                }
            }
#endif
            for (; i < n; i++) sum[i] += ld[i];
            v = next;
        }
        return sum;
    }
}
