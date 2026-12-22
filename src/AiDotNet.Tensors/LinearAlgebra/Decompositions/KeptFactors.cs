using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Tensors.LinearAlgebra.Decompositions;

/// <summary>
/// The singular value decompositions a method computed on the way to its result, for its backward pass. Exists only while a
/// tape records; otherwise the singular values alone are enough, which are faster to compute.
/// </summary>
internal sealed class KeptFactors<T> where T : unmanaged, IEquatable<T>, IComparable<T>
{
    private readonly List<(double[] U, double[] S, double[] Vh)> _factors = new();

    internal static KeptFactors<T>? WhileRecording() => DifferentiableOps.IsRecording<T>() ? new KeptFactors<T>() : null;

    /// <summary>The singular values of the matrices, after keeping their vectors as well when a store is given.</summary>
    internal static Tensor<T> Values(Tensor<T> matrices, SvdMethod method, KeptFactors<T>? store)
    {
        if (store is null) return SvdWrapper.ValuesOnly(matrices, method);
        var (u, s, vh) = SvdWrapper.Full(matrices, false, method);
        store.Add(u, s, vh);
        return s;
    }

    internal void Add(Tensor<T> u, Tensor<T> s, Tensor<T> vh)
    {
        int m = u.Shape[u.Rank - 2], n = vh.Shape[vh.Rank - 1], k = s.Shape[s.Rank - 1];
        double[] left = ToDoubles(u), values = ToDoubles(s), right = ToDoubles(vh);
        for (int b = 0; k > 0 && b < values.Length / k; b++)
            _factors.Add((left.AsSpan(b * m * k, m * k).ToArray(), values.AsSpan(b * k, k).ToArray(), right.AsSpan(b * k * n, k * n).ToArray()));
    }

    internal (double[] U, double[] S, double[] Vh) this[int block] => _factors[block];

    private static double[] ToDoubles(Tensor<T> source)
    {
        if (typeof(T) == typeof(double)) return (double[])(object)source.ReadFlattened().ToArray();
        var ops = Helpers.MathHelper.GetNumericOperations<T>();
        return source.ReadFlattened().ToArray().Select(ops.ToDouble).ToArray();
    }
}
