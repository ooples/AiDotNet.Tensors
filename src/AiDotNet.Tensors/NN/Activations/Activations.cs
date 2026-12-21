// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.NN.Activations;

/// <summary>
/// Activations missing from the engine surface, plus the newer GLU
/// family that powers modern LLMs (SwiGLU, GEGLU, ReGLU). Engine
/// already covers ReLU / Sigmoid / Tanh / GELU / Mish / Softplus /
/// HardSwish / HardSigmoid / ELU / SELU; this file fills in the
/// long-tail PyTorch ships under <c>torch.nn.functional</c>.
/// </summary>
public static class Activations
{
    /// <summary>
    /// Largest float <c>f</c> with <c>(double)f &lt;= t</c>. For any float <c>x</c>,
    /// <c>x &gt; f</c> exactly when <c>(double)x &gt; t</c>, so float kernels keep the public
    /// double threshold semantics (a plain <c>(float)t</c> can round up past <c>x</c>).
    /// </summary>
    private static float FloatAtOrBelow(double t)
    {
        float f = (float)t;
        if ((double)f > t)
        {
            if (f == 0f) return -float.Epsilon;
            int bits = Unsafe.As<float, int>(ref f);
            bits += f > 0f ? -1 : 1;
            f = Unsafe.As<int, float>(ref bits);
        }
        return f;
    }

    /// <summary>Hard shrinkage: <c>x</c> when <c>|x| &gt; lambda</c>, else 0.</summary>
    public static Tensor<T> Hardshrink<T>(Tensor<T> input, double lambda = 0.5)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var ops = MathHelper.GetNumericOperations<T>();
        var output = new Tensor<T>((int[])input._shape.Clone());
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;
        if (typeof(T) == typeof(float))
        {
            if (src.Length > 0)
                HardshrinkFloat(ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(src)),
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dst)), src.Length, FloatAtOrBelow(lambda));
        }
        else if (typeof(T) == typeof(double))
        {
            if (src.Length > 0)
                HardshrinkDouble(ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(src)),
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dst)), src.Length, lambda);
        }
        else
        {
            for (int i = 0; i < src.Length; i++)
            {
                double v = ops.ToDouble(src[i]);
                dst[i] = Math.Abs(v) > lambda ? src[i] : ops.Zero;
            }
        }
        return output;
    }

    private static void HardshrinkFloat([ReadOnlyOperand] ref float sRef, ref float dRef, int n, float lambda)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
        {
            int w = System.Numerics.Vector<float>.Count;
            var vLam = new System.Numerics.Vector<float>(lambda);
            var vZero = System.Numerics.Vector<float>.Zero;
            for (; i <= n - w; i += w)
            {
                var v = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref sRef, i)));
                var mask = System.Numerics.Vector.GreaterThan(System.Numerics.Vector.Abs(v), vLam);
                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dRef, i)), System.Numerics.Vector.ConditionalSelect(mask, v, vZero));
            }
        }
#endif
        for (; i < n; i++) { float v = Unsafe.Add(ref sRef, i); Unsafe.Add(ref dRef, i) = Math.Abs(v) > lambda ? v : 0f; }
    }

    private static void HardshrinkDouble([ReadOnlyOperand] ref double sRef, ref double dRef, int n, double lambda)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<double>.Count)
        {
            int w = System.Numerics.Vector<double>.Count;
            var vLam = new System.Numerics.Vector<double>(lambda);
            var vZero = System.Numerics.Vector<double>.Zero;
            for (; i <= n - w; i += w)
            {
                var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sRef, i)));
                var mask = System.Numerics.Vector.GreaterThan(System.Numerics.Vector.Abs(v), vLam);
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dRef, i)), System.Numerics.Vector.ConditionalSelect(mask, v, vZero));
            }
        }
#endif
        for (; i < n; i++) { double v = Unsafe.Add(ref sRef, i); Unsafe.Add(ref dRef, i) = Math.Abs(v) > lambda ? v : 0.0; }
    }

    /// <summary>Soft shrinkage: <c>x − sign(x) · lambda</c> when
    /// <c>|x| &gt; lambda</c>, else 0.</summary>
    /// <remarks>Runs <see cref="Engines.IEngine.TensorSoftShrink{T}"/> on the current engine: one fused pass (SIMD on the
    /// CPU, a kernel on a GPU), recorded for autodiff.</remarks>
    public static Tensor<T> Softshrink<T>(Tensor<T> input, double lambda = 0.5)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        return Engines.AiDotNetEngine.Current.TensorSoftShrink(input, MathHelper.GetNumericOperations<T>().FromDouble(lambda));
    }

    /// <summary>Tanh shrinkage: <c>x − tanh(x)</c>.</summary>
    public static Tensor<T> Tanhshrink<T>(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var ops = MathHelper.GetNumericOperations<T>();
        var output = new Tensor<T>((int[])input._shape.Clone());
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;
        for (int i = 0; i < src.Length; i++)
        {
            double v = ops.ToDouble(src[i]);
            dst[i] = ops.FromDouble(v - Math.Tanh(v));
        }
        return output;
    }

    /// <summary>Threshold: <c>x</c> when <c>x &gt; threshold</c>, else
    /// <paramref name="value"/>.</summary>
    public static Tensor<T> Threshold<T>(Tensor<T> input, double threshold, double value)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var ops = MathHelper.GetNumericOperations<T>();
        var output = new Tensor<T>((int[])input._shape.Clone());
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;
        T fill = ops.FromDouble(value);
        if (typeof(T) == typeof(float))
        {
            if (src.Length > 0)
                ThresholdFloat(ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(src)),
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dst)), src.Length, FloatAtOrBelow(threshold), (float)value);
        }
        else if (typeof(T) == typeof(double))
        {
            if (src.Length > 0)
                ThresholdDouble(ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(src)),
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dst)), src.Length, threshold, value);
        }
        else
        {
            for (int i = 0; i < src.Length; i++)
            {
                double v = ops.ToDouble(src[i]);
                dst[i] = v > threshold ? src[i] : fill;
            }
        }
        return output;
    }

    private static void ThresholdFloat([ReadOnlyOperand] ref float sRef, ref float dRef, int n, float threshold, float value)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
        {
            int w = System.Numerics.Vector<float>.Count;
            var vT = new System.Numerics.Vector<float>(threshold);
            var vFill = new System.Numerics.Vector<float>(value);
            for (; i <= n - w; i += w)
            {
                var v = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref sRef, i)));
                var mask = System.Numerics.Vector.GreaterThan(v, vT);
                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dRef, i)), System.Numerics.Vector.ConditionalSelect(mask, v, vFill));
            }
        }
#endif
        for (; i < n; i++) { float v = Unsafe.Add(ref sRef, i); Unsafe.Add(ref dRef, i) = v > threshold ? v : value; }
    }

    private static void ThresholdDouble([ReadOnlyOperand] ref double sRef, ref double dRef, int n, double threshold, double value)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<double>.Count)
        {
            int w = System.Numerics.Vector<double>.Count;
            var vT = new System.Numerics.Vector<double>(threshold);
            var vFill = new System.Numerics.Vector<double>(value);
            for (; i <= n - w; i += w)
            {
                var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sRef, i)));
                var mask = System.Numerics.Vector.GreaterThan(v, vT);
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dRef, i)), System.Numerics.Vector.ConditionalSelect(mask, v, vFill));
            }
        }
#endif
        for (; i < n; i++) { double v = Unsafe.Add(ref sRef, i); Unsafe.Add(ref dRef, i) = v > threshold ? v : value; }
    }

    /// <summary>Quick GELU — <c>x · sigmoid(1.702 · x)</c>. Cheaper
    /// than the standard GELU and used in CLIP / GPT-2.</summary>
    public static Tensor<T> QuickGelu<T>(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var ops = MathHelper.GetNumericOperations<T>();
        var output = new Tensor<T>((int[])input._shape.Clone());
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;
        for (int i = 0; i < src.Length; i++)
        {
            double v = ops.ToDouble(src[i]);
            double sig = 1.0 / (1.0 + Math.Exp(-1.702 * v));
            dst[i] = ops.FromDouble(v * sig);
        }
        return output;
    }

    /// <summary>GELU with the tanh approximation —
    /// <c>0.5 · x · (1 + tanh(sqrt(2/π) · (x + 0.044715 · x³)))</c>.
    /// Mirrors PyTorch's <c>F.gelu(x, approximate="tanh")</c>.</summary>
    public static Tensor<T> GeluTanh<T>(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var ops = MathHelper.GetNumericOperations<T>();
        var output = new Tensor<T>((int[])input._shape.Clone());
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;
        const double C = 0.7978845608028654; // sqrt(2/π)
        for (int i = 0; i < src.Length; i++)
        {
            double v = ops.ToDouble(src[i]);
            double inner = C * (v + 0.044715 * v * v * v);
            dst[i] = ops.FromDouble(0.5 * v * (1.0 + Math.Tanh(inner)));
        }
        return output;
    }

    /// <summary>SwiGLU: <c>silu(x_a) · x_b</c> where the input's last
    /// axis is split in half (a, b). Used in LLaMA, PaLM, Mistral.</summary>
    public static Tensor<T> SwiGLU<T>(Tensor<T> input)
        => GLUFamily(input, GLUKind.SwiGLU);

    /// <summary>GEGLU: <c>gelu(x_a) · x_b</c>. Used in T5-v1.1,
    /// Gemma, GLaM.</summary>
    public static Tensor<T> GEGLU<T>(Tensor<T> input)
        => GLUFamily(input, GLUKind.GEGLU);

    /// <summary>ReGLU: <c>relu(x_a) · x_b</c>. Used in Noam
    /// Shazeer's "GLU Variants Improve Transformer" study.</summary>
    public static Tensor<T> ReGLU<T>(Tensor<T> input)
        => GLUFamily(input, GLUKind.ReGLU);

    private enum GLUKind { SwiGLU, GEGLU, ReGLU }

    private static Tensor<T> GLUFamily<T>(Tensor<T> input, GLUKind kind)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank == 0)
            throw new ArgumentException("GLU family requires rank ≥ 1.", nameof(input));
        int last = input._shape[input.Rank - 1];
        if (last == 0)
            throw new ArgumentException("GLU family requires last dim > 0.", nameof(input));
        if (last % 2 != 0)
            throw new ArgumentException(
                $"GLU family requires last dim be even; got {last}.", nameof(input));
        var ops = MathHelper.GetNumericOperations<T>();
        int half = last / 2;
        var newShape = (int[])input._shape.Clone();
        newShape[input.Rank - 1] = half;
        var output = new Tensor<T>(newShape);

        int outer = 1;
        for (int d = 0; d < input.Rank - 1; d++) outer *= input._shape[d];
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;

        if (typeof(T) == typeof(float))
        {
            if (outer > 0 && half > 0)
                GluFamilyFloat(ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(src)),
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dst)), outer, last, half, kind);
        }
        else if (typeof(T) == typeof(double))
        {
            if (outer > 0 && half > 0)
                GluFamilyDouble(ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(src)),
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dst)), outer, last, half, kind);
        }
        else
        {
            for (int o = 0; o < outer; o++)
            {
                for (int j = 0; j < half; j++)
                {
                    double a = ops.ToDouble(src[o * last + j]);
                    double b = ops.ToDouble(src[o * last + half + j]);
                    double act = kind switch
                    {
                        GLUKind.SwiGLU => a / (1.0 + Math.Exp(-a)),
                        GLUKind.GEGLU => 0.5 * a * (1.0 + Math.Tanh(0.7978845608028654 * (a + 0.044715 * a * a * a))),
                        GLUKind.ReGLU => Math.Max(0, a),
                        _ => a,
                    };
                    dst[o * half + j] = ops.FromDouble(act * b);
                }
            }
        }
        return output;
    }

    private static void GluFamilyFloat([ReadOnlyOperand] ref float sRef, ref float dRef, int outer, int last, int half, GLUKind kind)
    {
        if (kind == GLUKind.ReGLU)
        {
            int w = System.Numerics.Vector<float>.Count;
            bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && half >= w;
            var vZero = System.Numerics.Vector<float>.Zero;
            for (int o = 0; o < outer; o++)
            {
                int aOff = o * last;
                int bOff = aOff + half;
                int dOff = o * half;
                int j = 0;
#if NET5_0_OR_GREATER
                if (useSimd)
                {
                    for (; j <= half - w; j += w)
                    {
                        var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref sRef, aOff + j)));
                        var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref sRef, bOff + j)));
                        // Keep a where a > 0 or a is NaN (Vector.Max drops NaN on some hardware).
                        var keep = System.Numerics.Vector.GreaterThan(va, vZero)
                                 | System.Numerics.Vector.OnesComplement(System.Numerics.Vector.Equals(va, va));
                        Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dRef, dOff + j)), System.Numerics.Vector.ConditionalSelect(keep, va, vZero) * vb);
                    }
                }
#endif
                for (; j < half; j++)
                {
                    float a = Unsafe.Add(ref sRef, aOff + j);
                    Unsafe.Add(ref dRef, dOff + j) = (a > 0f || float.IsNaN(a) ? a : 0f) * Unsafe.Add(ref sRef, bOff + j);
                }
            }
            return;
        }
        if (kind == GLUKind.SwiGLU)
        {
            for (int o = 0; o < outer; o++)
            {
                int aOff = o * last, bOff = aOff + half, dOff = o * half;
                for (int j = 0; j < half; j++)
                {
                    double a = Unsafe.Add(ref sRef, aOff + j);
                    Unsafe.Add(ref dRef, dOff + j) = (float)((a / (1.0 + Math.Exp(-a))) * Unsafe.Add(ref sRef, bOff + j));
                }
            }
            return;
        }
        for (int o = 0; o < outer; o++)
        {
            int aOff = o * last, bOff = aOff + half, dOff = o * half;
            for (int j = 0; j < half; j++)
            {
                double a = Unsafe.Add(ref sRef, aOff + j);
                double act = 0.5 * a * (1.0 + Math.Tanh(0.7978845608028654 * (a + 0.044715 * a * a * a)));
                Unsafe.Add(ref dRef, dOff + j) = (float)(act * Unsafe.Add(ref sRef, bOff + j));
            }
        }
    }

    private static void GluFamilyDouble([ReadOnlyOperand] ref double sRef, ref double dRef, int outer, int last, int half, GLUKind kind)
    {
        if (kind == GLUKind.ReGLU)
        {
            int w = System.Numerics.Vector<double>.Count;
            bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && half >= w;
            var vZero = System.Numerics.Vector<double>.Zero;
            for (int o = 0; o < outer; o++)
            {
                int aOff = o * last;
                int bOff = aOff + half;
                int dOff = o * half;
                int j = 0;
#if NET5_0_OR_GREATER
                if (useSimd)
                {
                    for (; j <= half - w; j += w)
                    {
                        var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sRef, aOff + j)));
                        var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sRef, bOff + j)));
                        // Keep a where a > 0 or a is NaN (Vector.Max drops NaN on some hardware).
                        var keep = System.Numerics.Vector.GreaterThan(va, vZero)
                                 | System.Numerics.Vector.OnesComplement(System.Numerics.Vector.Equals(va, va));
                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dRef, dOff + j)), System.Numerics.Vector.ConditionalSelect(keep, va, vZero) * vb);
                    }
                }
#endif
                for (; j < half; j++)
                {
                    double a = Unsafe.Add(ref sRef, aOff + j);
                    Unsafe.Add(ref dRef, dOff + j) = (a > 0.0 || double.IsNaN(a) ? a : 0.0) * Unsafe.Add(ref sRef, bOff + j);
                }
            }
            return;
        }
        if (kind == GLUKind.SwiGLU)
        {
            for (int o = 0; o < outer; o++)
            {
                int aOff = o * last, bOff = aOff + half, dOff = o * half;
                for (int j = 0; j < half; j++)
                {
                    double a = Unsafe.Add(ref sRef, aOff + j);
                    Unsafe.Add(ref dRef, dOff + j) = (a / (1.0 + Math.Exp(-a))) * Unsafe.Add(ref sRef, bOff + j);
                }
            }
            return;
        }
        for (int o = 0; o < outer; o++)
        {
            int aOff = o * last, bOff = aOff + half, dOff = o * half;
            for (int j = 0; j < half; j++)
            {
                double a = Unsafe.Add(ref sRef, aOff + j);
                double act = 0.5 * a * (1.0 + Math.Tanh(0.7978845608028654 * (a + 0.044715 * a * a * a)));
                Unsafe.Add(ref dRef, dOff + j) = act * Unsafe.Add(ref sRef, bOff + j);
            }
        }
    }
}
