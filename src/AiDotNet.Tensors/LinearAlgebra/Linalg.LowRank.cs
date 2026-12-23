using System;
using System.Diagnostics.CodeAnalysis;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.LinearAlgebra;

public static partial class Linalg
{
    /// <summary>Returns the leading components of the reduced SVD, in descending order.</summary>
    /// <param name="input">A matrix or batch of matrices.</param>
    /// <param name="rank">Number of components to keep, capped at the smaller matrix dimension.</param>
    /// <param name="q">Reserved for compatibility. Use <see cref="SvdLowRankRandomized{T}"/> for subspace iteration.</param>
    public static (Tensor<T> U, Tensor<T> S, Tensor<T> Vh) SvdLowRank<T>(
        Tensor<T> input, int rank, int q = 2)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (rank < 1) throw new ArgumentException("rank must be positive.", nameof(rank));
        _ = q;
        var (u, s, vh) = SvdWithGradientLimit(input, fullMatrices: false, kept: rank);
        if (rank >= s.Shape[s.Rank - 1]) return (u, s, vh);

        // Slice through the engine so training and compiled plans see all three truncations.
        var engine = AiDotNetEngine.Current;
        Tensor<T> Leading(Tensor<T> tensor, int axis)
        {
            var size = tensor.Shape.ToArray();
            size[axis] = rank;
            return engine.TensorSlice(tensor, new int[tensor.Rank], size);
        }
        return (Leading(u, u.Rank - 1), Leading(s, s.Rank - 1), Leading(vh, vh.Rank - 2));
    }

    /// <summary>
    /// Approximates the <paramref name="q"/> largest singular values of a matrix and their vectors by a randomized method,
    /// as torch.svd_lowrank (Halko et al. 2011, algorithms 4.4 and 5.1). Much faster than <see cref="Svd{T}(Tensor{T}, bool)"/>
    /// when q is small compared with both dimensions. Returns Vh, where PyTorch returns V.
    /// </summary>
    /// <param name="input">The matrix, or a batch of matrices.</param>
    /// <param name="q">
    /// The number of components, from 1 to the smaller dimension. The last ones are the least accurate: to get k good ones, ask
    /// for 5 to 10 more and drop them.
    /// </param>
    /// <param name="niter">
    /// The number of subspace iterations. More of them help when the singular values decrease slowly.
    /// </param>
    /// <param name="mean">
    /// Subtracted from the matrix without forming the difference, for example the column means as one row, or null for nothing.
    /// It must broadcast to the shape of <paramref name="input"/>.
    /// </param>
    /// <param name="seed">Fixes the random start. Null draws another one in every call.</param>
    /// <remarks>
    /// The gradient is that of the computed approximation for its random start, and needs a matrix of rank q or more.
    /// </remarks>
    public static (Tensor<T> U, Tensor<T> S, Tensor<T> Vh) SvdLowRankRandomized<T>(
        Tensor<T> input, int q = 6, int niter = 2, Tensor<T>? mean = null, int? seed = null)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank < 2) throw new ArgumentException("SvdLowRankRandomized needs a matrix.", nameof(input));
        int m = input.Shape[input.Rank - 2], n = input.Shape[input.Rank - 1];
        if (q < 1 || q > Math.Min(m, n))
            throw new ArgumentOutOfRangeException(nameof(q), q, $"q must be from 1 to {Math.Min(m, n)}, the smaller dimension of the matrix.");
        if (niter < 0) throw new ArgumentOutOfRangeException(nameof(niter), niter, "niter must not be negative.");
        for (int back = 1; back <= mean?.Rank; back++)
            if (back > input.Rank || (mean.Shape[mean.Rank - back] != 1 && mean.Shape[mean.Rank - back] != input.Shape[input.Rank - back]))
                throw new ArgumentException("mean does not broadcast to the shape of the input.", nameof(mean));
        if (mean?.Rank < 2) mean = AiDotNetEngine.Current.Reshape(mean, new[] { 1, mean.Length });

        if (GraphMode.IsActive && TracedLowRank(input, q, niter, mean, seed, out var traced))
        {
            int offset = 0;
            return (Next(traced, ref offset, Like(input, m, q)), Next(traced, ref offset, Like(input, q)), Next(traced, ref offset, Like(input, q, n)));
        }

        return LowRankFrom(Computed(input), StartVectors<T>(Math.Min(m, n), q, seed ?? RandomHelper.ThreadSafeRandom.Next()), niter, Computed(mean));
    }

    // Without a seed each step draws another start, and its backward pass uses the one that its forward pass drew.
    private static bool TracedLowRank<T>(
        Tensor<T> input, int q, int niter, Tensor<T>? mean, int? seed, [NotNullWhen(true)] out Tensor<T>? result)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        result = null;
        if (!AiDotNetEngine.Current.TryGet<CpuEngine>(out var cpu)) return false;
        var inputs = new[] { input, mean };
        if (seed is int given)
            return cpu.TryRecordCompiledOp("Linalg.SvdLowRankRandomized", inputs, e => LowRankPacked(e, input, q, niter, mean, given), out result, inInferenceTrace: true);
        var seeds = RandomHelper.CreateSeededRandom(RandomHelper.ThreadSafeRandom.Next());
        int drawn = 0;
        return cpu.TryRecordCompiledOp(
            "Linalg.SvdLowRankRandomized", inputs,
            e =>
            {
                drawn = seeds.Next();
                return LowRankPacked(e, input, q, niter, mean, drawn);
            },
            out result, e => LowRankPacked(e, input, q, niter, mean, drawn), replaysHostState: true, inInferenceTrace: true);
    }

    private static Tensor<T> LowRankPacked<T>(IEngine engine, Tensor<T> input, int q, int niter, Tensor<T>? mean, int seed)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var (u, s, vh) = SvdLowRankRandomized(input, q, niter, mean, seed);
        return Packed(engine, u, s, vh);
    }

    // Every step is recorded on the tape by itself, so the gradient is the one of the whole computation.
    internal static (Tensor<T> U, Tensor<T> S, Tensor<T> Vh) LowRankFrom<T>(Tensor<T> input, Tensor<T> start, int niter, Tensor<T>? mean)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        int m = input.Shape[input.Rank - 2], n = input.Shape[input.Rank - 1];
        bool wide = m < n;
        int[] shape = input._shape;
        var engine = AiDotNetEngine.Current;

        // The input, or with across the transposed one, times the vectors.
        Tensor<T> Times(Tensor<T> vectors, bool across)
        {
            var product = LowRankProduct(input, shape, vectors, across, false);
            return mean is null ? product : engine.TensorSubtract(product, LowRankProduct(mean, shape, vectors, across, false));
        }

        var basis = QR(Times(start, wide)).Q;
        for (int i = 0; i < niter; i++)
        {
            basis = QR(Times(basis, !wide)).Q;
            basis = QR(Times(basis, wide)).Q;
        }

        var (near, s, inner) = Svd(Times(basis, !wide), false);
        var far = LowRankProduct(basis, basis._shape, inner, false, true);
        var axes = new int[near.Rank];
        for (int i = 0; i < axes.Length; i++) axes[i] = i;
        (axes[axes.Length - 1], axes[axes.Length - 2]) = (axes[axes.Length - 2], axes[axes.Length - 1]);
        return wide ? (near, s, engine.TensorPermute(far, axes)) : (far, s, engine.TensorPermute(near, axes));
    }

    private static Tensor<T> LowRankProduct<T>(Tensor<T> a, int[] shape, Tensor<T> vectors, bool transpose, bool transposeVectors)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => WithGradient(
            "Linalg.SvdLowRankRandomized", LinalgBackward.BroadcastProduct(a, shape, vectors, transpose, transposeVectors),
            LinalgBackward.BroadcastProductBackward<T>(shape, transpose, transposeVectors), a, vectors);

    private static Tensor<T> StartVectors<T>(int length, int q, int seed) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var random = RandomHelper.CreateSeededRandom(seed);
        var values = new double[length * q];
        for (int i = 0; i < values.Length; i++)
            values[i] = Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        return LinalgBackward.ToTensor<T>(values, new[] { length, q });
    }
}
