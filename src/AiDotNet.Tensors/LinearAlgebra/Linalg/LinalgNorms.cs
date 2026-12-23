using System;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// Norms — <see cref="Linalg.Norm"/>, <see cref="Linalg.VectorNorm"/>,
/// <see cref="Linalg.MatrixNorm"/>. All p-orders including fro/nuc/±1/±2/±inf.
/// </summary>
internal static class LinalgNorms
{
    internal static Tensor<T> Norm<T>(
        Tensor<T> input, object? ord, int[]? dim, bool keepDim, SvdMethod method = SvdMethod.Auto, KeptFactors<T>? kept = null)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (input is null) throw new ArgumentNullException(nameof(input));

        // Without an order and dimensions every entry counts, as in numpy.linalg.norm and torch.linalg.norm.
        if (ord is null && dim is null) return VectorNorm(input, 2.0, dim, keepDim);

        // Dispatch: 1D or dim[0] is a single axis → vector norm; 2D+ with two dims → matrix norm.
        if (input.Rank == 1 || (dim != null && dim.Length == 1))
        {
            double p = ToDoubleOrd(ord, defaultValue: 2.0);
            return VectorNorm(input, p, dim!, keepDim);
        }

        return MatrixNorm(input, ord, dim, keepDim, method, kept);
    }

    internal static Tensor<T> VectorNorm<T>(Tensor<T> input, double ord, int[]? dim, bool keepDim)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        // Reduce over specified dims (default: all).
        int rank = input.Rank;
        int[] axes = dim ?? AllAxes(rank);
        foreach (int a in axes)
            if (a < -rank || a >= rank) throw new ArgumentException($"dim {a} out of range.");
        var normAxes = new int[axes.Length];
        for (int i = 0; i < axes.Length; i++) normAxes[i] = axes[i] < 0 ? axes[i] + rank : axes[i];

        // Output shape: reduce specified axes (keepDim preserves them as size 1).
        var outShape = BuildReducedShape(input._shape, normAxes, keepDim);
        var result = new Tensor<T>(outShape);

        if (outShape.Length == 1 && outShape[0] == 1)
        {
            // Global reduction fast path without unnecessary Math.Pow for common norms.
            using var dataLease = input.LeaseReadMemory();
            var data = ReadOnlyKernelArray.Of(dataLease.Memory);
            int len = input.Length;
            double normVal;
            if (ord == 2.0)
            {
                double acc = 0;
                for (int i = 0; i < len; i++) { double v = ToDouble(data[i]); acc += v * v; }
                normVal = Math.Sqrt(acc);
            }
            else if (ord == 1.0)
            {
                double acc = 0;
                for (int i = 0; i < len; i++) acc += Math.Abs(ToDouble(data[i]));
                normVal = acc;
            }
            else if (double.IsPositiveInfinity(ord))
            {
                double maxAbs = 0;
                for (int i = 0; i < len; i++) maxAbs = Math.Max(maxAbs, Math.Abs(ToDouble(data[i])));
                normVal = maxAbs;
            }
            else if (double.IsNegativeInfinity(ord))
            {
                double minAbs = double.PositiveInfinity;
                for (int i = 0; i < len; i++) minAbs = Math.Min(minAbs, Math.Abs(ToDouble(data[i])));
                normVal = minAbs;
            }
            else if (ord == 0.0)
            {
                double nz = 0;
                for (int i = 0; i < len; i++) if (ToDouble(data[i]) != 0.0) nz++;
                normVal = nz;
            }
            else
            {
                double acc = 0;
                for (int i = 0; i < len; i++) acc += Math.Pow(Math.Abs(ToDouble(data[i])), ord);
                normVal = Math.Pow(acc, 1.0 / ord);
            }
            result.GetDataArray()[0] = FromDouble<T>(normVal);
            return result;
        }

        // General reduction along specified axes — streaming accumulator (zero per-element List/array allocations).
        ReduceVectorNormAlongAxes(input, result, normAxes, keepDim, ord);

        return result;
    }

    internal static Tensor<T> MatrixNorm<T>(
        Tensor<T> input, object? ord, int[]? dim, bool keepDim, SvdMethod method = SvdMethod.Auto, KeptFactors<T>? kept = null)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank < 2) throw new ArgumentException("MatrixNorm requires at least 2D.");

        // ord defaults to fro.
        var ordVal = ord ?? "fro";
        int rank = input.Rank;

        // Default dim = (-2, -1) i.e., last two axes.
        int[] axes = dim ?? new[] { -2, -1 };
        if (axes.Length != 2) throw new ArgumentException("MatrixNorm needs exactly 2 axes.");
        int a0 = axes[0] < 0 ? axes[0] + rank : axes[0];
        int a1 = axes[1] < 0 ? axes[1] + rank : axes[1];

        if (a0 < 0 || a0 >= rank || a1 < 0 || a1 >= rank || a0 == a1)
            throw new ArgumentException($"dim ({axes[0]}, {axes[1]}) must be two different dimensions of a tensor that has {rank}.", nameof(dim));

        var outShape = BuildReducedShape(input._shape, new[] { a0, a1 }, keepDim);
        var result = new Tensor<T>(outShape);

        // The two axes become the last ones, so that every matrix is one block of the data.
        if (a0 != rank - 2 || a1 != rank - 1)
        {
            var permutation = new int[rank];
            int target = 0;
            for (int i = 0; i < rank; i++)
                if (i != a0 && i != a1) permutation[target++] = i;
            permutation[rank - 2] = a0;
            permutation[rank - 1] = a1;
            using var notRecorded = new NoGradScope<T>();
            input = input.Transpose(permutation).Contiguous();
            input.RealizeLazySource();
        }

        int m = input.Shape[rank - 2];
        int n = input.Shape[rank - 1];
        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= input._shape[i];
        using var inDataLease = input.LeaseArray();
        var inData = inDataLease.Array;
        using var rDataLease = result.LeaseArray();
        var rData = rDataLease.Array;

        for (int b = 0; b < batch; b++)
        {
            int off = b * m * n;
            double val;
            if (ordVal is string s)
            {
                if (s == "fro")
                {
                    double sum = 0;
                    for (int i = 0; i < m * n; i++)
                    {
                        double v = ToDouble(inData[off + i]);
                        sum += v * v;
                    }
                    val = Math.Sqrt(sum);
                }
                else if (s == "nuc")
                {
                    var slice = SliceBatch(input, b, m, n);
                    var sv = KeptFactors<T>.Values(slice, method, kept);
                    double sum = 0;
                    using var svDLease = sv.LeaseReadMemory();
                    var svD = ReadOnlyKernelArray.Of(svDLease.Memory);
                    for (int i = 0; i < sv.Length; i++) sum += ToDouble(svD[i]);
                    val = sum;
                }
                else throw new ArgumentException($"Unknown matrix norm '{s}'.");
            }
            else
            {
                double p = ToDoubleOrd(ordVal, defaultValue: 2.0);
                if (Math.Abs(p) == 2.0)
                {
                    // The largest or the smallest singular value.
                    var sv = KeptFactors<T>.Values(SliceBatch(input, b, m, n), method, kept);
                    using var svLease = sv.LeaseReadMemory();
                    var svD = ReadOnlyKernelArray.Of(svLease.Memory);
                    if (sv.Length == 0 && p < 0.0)
                        throw new ArgumentException("The norm of order -2 is the smallest singular value, and an empty matrix has none.", nameof(input));
                    val = sv.Length == 0 ? 0.0 : ToDouble(svD[p > 0.0 ? 0 : sv.Length - 1]);
                }
                else
                {
                    val = MatrixPNorm(inData, off, m, n, p);
                }
            }

            rData[b] = FromDouble<T>(val);
        }

        return result;
    }

    private static double MatrixPNorm<T>(T[] data, int off, int m, int n, double p)
    {
        // 1-norm: max column sum
        // -1-norm: min column sum
        // inf-norm: max row sum
        // -inf-norm: min row sum
        if (p == 1.0)
        {
            double max = 0;
            for (int j = 0; j < n; j++)
            {
                double s = 0;
                for (int i = 0; i < m; i++) s += Math.Abs(ToDouble(data[off + i * n + j]));
                max = Math.Max(max, s);
            }
            return max;
        }
        if (p == -1.0)
        {
            double min = double.PositiveInfinity;
            for (int j = 0; j < n; j++)
            {
                double s = 0;
                for (int i = 0; i < m; i++) s += Math.Abs(ToDouble(data[off + i * n + j]));
                min = Math.Min(min, s);
            }
            return min;
        }
        if (double.IsPositiveInfinity(p))
        {
            double max = 0;
            for (int i = 0; i < m; i++)
            {
                double s = 0;
                for (int j = 0; j < n; j++) s += Math.Abs(ToDouble(data[off + i * n + j]));
                max = Math.Max(max, s);
            }
            return max;
        }
        if (double.IsNegativeInfinity(p))
        {
            double min = double.PositiveInfinity;
            for (int i = 0; i < m; i++)
            {
                double s = 0;
                for (int j = 0; j < n; j++) s += Math.Abs(ToDouble(data[off + i * n + j]));
                min = Math.Min(min, s);
            }
            return min;
        }
        throw new ArgumentException($"Unsupported matrix-norm p = {p}. Use 1, -1, 2, -2, inf, -inf, 'fro' or 'nuc'.");
    }

    // ── Helpers ─────────────────────────────────────────────────────────────

    private static Tensor<T> SliceBatch<T>(Tensor<T> input, int batchIdx, int m, int n)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var slice = new Tensor<T>(new[] { m, n });
        using var srcLease = input.LeaseReadMemory();
        var src = ReadOnlyKernelArray.Of(srcLease.Memory);
        using var dstLease = slice.LeaseArray();
        var dst = dstLease.Array;
        int off = batchIdx * m * n;
        for (int i = 0; i < m * n; i++) dst[i] = src[off + i];
        return slice;
    }

    private static int[] AllAxes(int rank)
    {
        var axes = new int[rank];
        for (int i = 0; i < rank; i++) axes[i] = i;
        return axes;
    }

    private static int[] BuildReducedShape(int[] shape, int[] axes, bool keepDim)
    {
        var mark = new bool[shape.Length];
        foreach (int a in axes) mark[a] = true;
        if (keepDim)
        {
            var r = new int[shape.Length];
            for (int i = 0; i < shape.Length; i++) r[i] = mark[i] ? 1 : shape[i];
            return r;
        }
        int count = 0;
        for (int i = 0; i < shape.Length; i++) if (!mark[i]) count++;
        if (count == 0) return new[] { 1 };
        var result = new int[count];
        int idx = 0;
        for (int i = 0; i < shape.Length; i++) if (!mark[i]) result[idx++] = shape[i];
        return result;
    }

    private static void ReduceVectorNormAlongAxes<T>(Tensor<T> input, Tensor<T> result, int[] axes, bool keepDim, double ord)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // For each output position, walk all source positions where the non-reduced
        // coordinates match using a single hoisted odometer without per-output allocations.
        int rank = input.Rank;
        Span<bool> reduced = rank <= 16 ? stackalloc bool[rank] : new bool[rank];
        reduced.Clear();
        for (int i = 0; i < axes.Length; i++) reduced[axes[i]] = true;

        using var outDataLease = result.LeaseArray();
        var outData = outDataLease.Array;
        using var inDataLease = input.LeaseReadMemory();
        var inData = ReadOnlyKernelArray.Of(inDataLease.Memory);
        var outShape = result._shape;
        var inShape = input._shape;
        // The data is in logical order, also for a view.
        Span<int> inStrides = rank <= 16 ? stackalloc int[rank] : new int[rank];
        for (int i = rank - 1, step = 1; i >= 0; step *= inShape[i--]) inStrides[i] = step;

        int totalOut = result.Length;
        Span<int> outCoord = outShape.Length <= 16 ? stackalloc int[outShape.Length] : new int[outShape.Length];
        Span<int> inCoord = rank <= 16 ? stackalloc int[rank] : new int[rank];

        Span<int> redAxes = rank <= 16 ? stackalloc int[rank] : new int[rank];
        int redCount = 0;
        long redTotal = 1;
        for (int i = 0; i < rank; i++)
        {
            if (reduced[i])
            {
                redAxes[redCount++] = i;
                redTotal *= inShape[i];
            }
        }

        int mode = ord == 2.0 ? 0
            : ord == 1.0 ? 1
            : double.IsPositiveInfinity(ord) ? 2
            : double.IsNegativeInfinity(ord) ? 3
            : ord == 0.0 ? 4
            : 5;

        for (int outIdx = 0; outIdx < totalOut; outIdx++)
        {
            int tmp = outIdx;
            for (int i = outShape.Length - 1; i >= 0; i--)
            {
                outCoord[i] = outShape[i] > 0 ? (tmp % outShape[i]) : 0;
                if (outShape[i] > 0) tmp /= outShape[i];
            }

            int baseOff = 0;
            int oi = 0;
            for (int i = 0; i < rank; i++)
            {
                if (!reduced[i])
                {
                    int srcOutAxis = keepDim ? i : oi++;
                    int c = outShape[srcOutAxis] > 0 ? outCoord[srcOutAxis] : 0;
                    inCoord[i] = c;
                    baseOff += c * inStrides[i];
                }
                else
                {
                    inCoord[i] = 0;
                }
            }

            double acc = mode == 3 ? double.PositiveInfinity : 0.0;
            int redOff = 0;
            for (long step = 0; step < redTotal; step++)
            {
                double v = ToDouble(inData[baseOff + redOff]);
                switch (mode)
                {
                    case 0: acc += v * v; break;
                    case 1: acc += Math.Abs(v); break;
                    case 2: acc = Math.Max(acc, Math.Abs(v)); break;
                    case 3: acc = Math.Min(acc, Math.Abs(v)); break;
                    case 4: if (v != 0.0) acc += 1.0; break;
                    default: acc += Math.Pow(Math.Abs(v), ord); break;
                }

                for (int ai = redCount - 1; ai >= 0; ai--)
                {
                    int a = redAxes[ai];
                    inCoord[a]++;
                    redOff += inStrides[a];
                    if (inCoord[a] < inShape[a]) break;
                    redOff -= inCoord[a] * inStrides[a];
                    inCoord[a] = 0;
                }
            }

            double finalVal = mode == 0 ? Math.Sqrt(acc)
                : mode == 5 ? Math.Pow(acc, 1.0 / ord)
                : acc;
            outData[outIdx] = FromDouble<T>(finalVal);
        }
    }

    internal static double ToDoubleOrd(object? ord, double defaultValue)
    {
        if (ord is null) return defaultValue;
        if (ord is double d) return d;
        if (ord is int i) return i;
        if (ord is float f) return f;
        if (ord is string s)
        {
            if (s == "inf") return double.PositiveInfinity;
            if (s == "-inf") return double.NegativeInfinity;
        }
        throw new ArgumentException($"Unsupported ord: {ord}.");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double ToDouble<T>(T v)
    {
        if (typeof(T) == typeof(float)) return Unsafe.As<T, float>(ref v);
        if (typeof(T) == typeof(double)) return Unsafe.As<T, double>(ref v);
        throw new NotSupportedException();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static T FromDouble<T>(double v)
    {
        if (typeof(T) == typeof(float))
        {
            float f = (float)v;
            return Unsafe.As<float, T>(ref f);
        }
        if (typeof(T) == typeof(double)) return Unsafe.As<double, T>(ref v);
        throw new NotSupportedException();
    }
}
