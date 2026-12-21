using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    private static int[] CloneShape(int[] shape)
    {
        var copy = new int[shape.Length];
        Array.Copy(shape, copy, shape.Length);
        return copy;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorReal<T>(Tensor<Complex<T>> input)
    {
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        if (input == null) throw new ArgumentNullException(nameof(input));
        var src = input.IsContiguous ? input : input.Contiguous();
        var span = src.AsSpan();
        int n = span.Length;
        var dst = new T[n];
        for (int i = 0; i < n; i++) dst[i] = span[i].Real;
        return new Tensor<T>(dst, CloneShape(input._shape));
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorImag<T>(Tensor<Complex<T>> input)
    {
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        if (input == null) throw new ArgumentNullException(nameof(input));
        var src = input.IsContiguous ? input : input.Contiguous();
        var span = src.AsSpan();
        int n = span.Length;
        var dst = new T[n];
        for (int i = 0; i < n; i++) dst[i] = span[i].Imaginary;
        return new Tensor<T>(dst, CloneShape(input._shape));
    }

    /// <inheritdoc/>
    public virtual Tensor<Complex<T>> TensorComplex<T>(Tensor<T> real, Tensor<T> imag)
    {
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HeterogeneousOutput);
        if (real == null) throw new ArgumentNullException(nameof(real));
        if (imag == null) throw new ArgumentNullException(nameof(imag));
        if (real._shape.Length != imag._shape.Length)
            throw new ArgumentException("real and imag must have the same shape.", nameof(imag));
        for (int d = 0; d < real._shape.Length; d++)
            if (real._shape[d] != imag._shape[d])
                throw new ArgumentException("real and imag must have the same shape.", nameof(imag));
        var re = (real.IsContiguous ? real : real.Contiguous()).AsSpan();
        var im = (imag.IsContiguous ? imag : imag.Contiguous()).AsSpan();
        int n = re.Length;
        var dst = new Complex<T>[n];
        for (int i = 0; i < n; i++) dst[i] = new Complex<T>(re[i], im[i]);
        return new Tensor<Complex<T>>(dst, CloneShape(real._shape));
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorViewAsReal<T>(Tensor<Complex<T>> input)
    {
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        if (input == null) throw new ArgumentNullException(nameof(input));
        var z = (input.IsContiguous ? input : input.Contiguous()).AsSpan();
        int n = z.Length;
        var pairs = new T[n * 2];
        for (int i = 0; i < n; i++)
        {
            pairs[2 * i] = z[i].Real;
            pairs[2 * i + 1] = z[i].Imaginary;
        }
        int rank = input._shape.Length;
        var outShape = new int[rank + 1];
        Array.Copy(input._shape, outShape, rank);
        outShape[rank] = 2;
        return new Tensor<T>(pairs, outShape);
    }

    /// <inheritdoc/>
    public virtual Tensor<Complex<T>> TensorViewAsComplex<T>(Tensor<T> input)
    {
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HeterogeneousOutput);
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (input.Rank == 0 || input._shape[input.Rank - 1] != 2)
            throw new ArgumentException("view_as_complex needs a trailing axis of size 2.", nameof(input));
        var v = (input.IsContiguous ? input : input.Contiguous()).AsSpan();
        int count = v.Length / 2;
        var z = new Complex<T>[count];
        for (int i = 0; i < count; i++) z[i] = new Complex<T>(v[2 * i], v[2 * i + 1]);
        int outRank = input.Rank - 1;
        var outShape = new int[outRank];
        Array.Copy(input._shape, outShape, outRank);
        return new Tensor<Complex<T>>(z, outShape);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorAngle<T>(Tensor<T> input)
    {
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HostBoundary);
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (typeof(T) == typeof(float)) return TensorAngleFloat(input);
        if (typeof(T) == typeof(double)) return TensorAngleDouble(input);
        var ops = MathHelper.GetNumericOperations<T>();
        var v = (input.IsContiguous ? input : input.Contiguous()).AsSpan().ToArray();
        // PyTorch: NaN propagates, negatives (including -inf) give π, everything else 0; -0.0 gives 0.
        return new Tensor<T>(v.Select(x =>
        {
            double d = ops.ToDouble(x);
            return ops.FromDouble(double.IsNaN(d) ? double.NaN : d < 0 ? Math.PI : 0.0);
        }).ToArray(), input._shape.ToArray());
    }

    private static Tensor<T> TensorAngleFloat<T>(Tensor<T> input)
    {
        var span = (input.IsContiguous ? input : input.Contiguous()).AsSpan();
        int n = span.Length;
        var result = new Tensor<T>(CloneShape(input._shape));
        if (n == 0) return result;
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        const float pi = (float)Math.PI;
        for (int i = 0; i < n; i++)
        {
            float x = Unsafe.Add(ref src, i);
            Unsafe.Add(ref dst, i) = float.IsNaN(x) ? float.NaN : x < 0f ? pi : 0f;
        }
        return result;
    }

    private static Tensor<T> TensorAngleDouble<T>(Tensor<T> input)
    {
        var span = (input.IsContiguous ? input : input.Contiguous()).AsSpan();
        int n = span.Length;
        var result = new Tensor<T>(CloneShape(input._shape));
        if (n == 0) return result;
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        for (int i = 0; i < n; i++)
        {
            double x = Unsafe.Add(ref src, i);
            Unsafe.Add(ref dst, i) = double.IsNaN(x) ? double.NaN : x < 0.0 ? Math.PI : 0.0;
        }
        return result;
    }
}
