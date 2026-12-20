using System;
using System.Buffers;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// The batched tridiagonal solve (Thomas algorithm) behind <see cref="IEngine.TensorTridiagonalSolve{T}"/>: one tape
/// node whose backward is the same op on the transposed system, so a GPU engine runs both directions on the device
/// (<see cref="DirectGpuTensorEngine"/> overrides <see cref="TensorTridiagonalSolve{T}"/> with the backend's
/// <see cref="DirectGpu.INumericRecurrenceBackend"/>).
/// </summary>
public partial class CpuEngine
{
    /// <inheritdoc />
    public virtual Tensor<T> TensorTridiagonalSolve<T>(Tensor<T> lower, Tensor<T> diagonal, Tensor<T> upper, Tensor<T> rhs)
    {
        var (batch, n) = TridiagonalShape(lower, diagonal, upper, rhs);
        if (GraphMode.IsActive && GraphMode.Current is { } scope && scope.BindEngine(this))
        {
            var cl = lower; var cd = diagonal; var cu = upper; var cr = rhs;
            Action<IEngine, Tensor<T>> execute = (eng, result) =>
                DirectGpuTensorEngine.CopyResultInto(eng, eng.TensorTridiagonalSolve(cl, cd, cu, cr), result);
            return scope.RecordVariadic(LazyNodeType.Custom, "TridiagonalSolve", new[] { lower, diagonal, upper, rhs },
                (int[])diagonal._shape.Clone(), execute, TridiagonalSolveBackward<T>);
        }

        var x = RoIAlignPlan.FromDoubles<T>(
            TridiagonalSolveHost(RoIAlignPlan.ToDoubles(lower), RoIAlignPlan.ToDoubles(diagonal),
                RoIAlignPlan.ToDoubles(upper), RoIAlignPlan.ToDoubles(rhs), batch, n),
            (int[])diagonal._shape.Clone());
        RecordTridiagonalSolve(x, lower, diagonal, upper, rhs);
        return x;
    }

    /// <summary>Validates the four operands and returns (number of systems, system size).</summary>
    internal static (int Batch, int N) TridiagonalShape<T>(Tensor<T> lower, Tensor<T> diagonal, Tensor<T> upper, Tensor<T> rhs)
    {
        if (lower is null) throw new ArgumentNullException(nameof(lower));
        if (diagonal is null) throw new ArgumentNullException(nameof(diagonal));
        if (upper is null) throw new ArgumentNullException(nameof(upper));
        if (rhs is null) throw new ArgumentNullException(nameof(rhs));
        if (diagonal.Rank < 1)
            throw new ArgumentException("diagonal must have at least one dimension [..., n].", nameof(diagonal));
        int rank = diagonal.Rank, n = diagonal._shape[rank - 1];
        if (n < 1) throw new ArgumentException("Each tridiagonal system needs at least one unknown.", nameof(diagonal));
        if (!SameShape(rhs._shape, diagonal._shape))
            throw new ArgumentException($"rhs must have the diagonal's shape [{string.Join(", ", diagonal._shape)}]; got [{string.Join(", ", rhs._shape)}].", nameof(rhs));
        CheckOffDiagonal(lower, diagonal, nameof(lower));
        CheckOffDiagonal(upper, diagonal, nameof(upper));
        return (diagonal.Length / n, n);
    }

    private static bool SameShape(int[] a, int[] b)
    {
        if (a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++) if (a[i] != b[i]) return false;
        return true;
    }

    private static void CheckOffDiagonal<T>(Tensor<T> band, Tensor<T> diagonal, string name)
    {
        int rank = diagonal.Rank;
        bool ok = band.Rank == rank && band._shape[rank - 1] == diagonal._shape[rank - 1] - 1;
        for (int d = 0; ok && d < rank - 1; d++) ok = band._shape[d] == diagonal._shape[d];
        if (!ok)
        {
            var expected = (int[])diagonal._shape.Clone();
            expected[rank - 1]--;
            throw new ArgumentException($"{name} must have shape [{string.Join(", ", expected)}] (the diagonal's leading dimensions and n - 1); got [{string.Join(", ", band._shape)}].", name);
        }
    }

    /// <summary>
    /// The Thomas algorithm on every system, systems in parallel: forward elimination keeps the scaled super-diagonal
    /// <c>c'[i] = upper[i] / beta[i]</c> and <c>x[i] = (rhs[i] - lower[i-1] x[i-1]) / beta[i]</c> with
    /// <c>beta[i] = diagonal[i] - lower[i-1] c'[i-1]</c>; back substitution then <c>x[i] -= c'[i] x[i+1]</c>. The device
    /// kernels (<see cref="DirectGpu.NumericRecurrenceKernelTemplate"/>) run the same steps in the same order.
    /// <para>Each equation is first divided by the power of two at or below its largest coefficient. Row scaling leaves
    /// the solution unchanged, and a power-of-two divide is exact, so the result is bit-identical wherever the unscaled
    /// elimination stays finite; a near-overflow system (diagonal 1e308, bands 9e307) no longer forms
    /// <c>rhs[i] - lower x[i-1]</c> past double's range.</para>
    /// </summary>
    internal static double[] TridiagonalSolveHost(double[] lower, double[] diagonal, double[] upper, double[] rhs, int batch, int n)
    {
        var x = new double[batch * n];
        var pool = ArrayPool<double>.Shared;
        int cpLen = Math.Max(1, n - 1);
        CpuParallelSettings.ParallelForOrSerial(0, batch, (long)batch * n * 8, b =>
        {
            int o = b * n, ob = b * (n - 1);
            var cp = pool.Rent(cpLen);
            try
            {
                double previousScale = RowScale(0.0, diagonal[o], n > 1 ? upper[ob] : 0.0);
                double beta = diagonal[o] / previousScale;
                x[o] = rhs[o] / previousScale / beta;
                for (int i = 1; i < n; i++)
                {
                    double s = RowScale(lower[ob + i - 1], diagonal[o + i], i < n - 1 ? upper[ob + i] : 0.0);
                    double c = upper[ob + i - 1] / previousScale / beta;
                    previousScale = s;
                    cp[i - 1] = c;
                    double a = lower[ob + i - 1] / s;
                    beta = diagonal[o + i] / s - a * c;
                    x[o + i] = (rhs[o + i] / s - a * x[o + i - 1]) / beta;
                }
                for (int i = n - 2; i >= 0; i--) x[o + i] -= cp[i] * x[o + i + 1];
            }
            finally
            {
                pool.Return(cp);
            }
        }, deterministicSafe: true);
        return x;
    }

    // The power of two at or below the row's largest coefficient magnitude: 1 for an all-zero, non-finite or subnormal
    // row, which is left as given.
    private static double RowScale(double lower, double diagonal, double upper)
    {
        double s = Math.Abs(diagonal);
        double l = Math.Abs(lower), u = Math.Abs(upper);
        if (l > s) s = l;
        if (u > s) s = u;
        if (!(s > 0.0) || double.IsInfinity(s)) return 1.0;
        long exponentBits = BitConverter.DoubleToInt64Bits(s) & 0x7FF0000000000000L;
        return exponentBits == 0 ? 1.0 : BitConverter.Int64BitsToDouble(exponentBits);
    }

    /// <summary>Records the solve's tape node (four inputs).</summary>
    private protected static void RecordTridiagonalSolve<T>(Tensor<T> x, Tensor<T> lower, Tensor<T> diagonal, Tensor<T> upper, Tensor<T> rhs)
    {
        if (DifferentiableOps.IsRecording<T>())
            DifferentiableOps.RecordIfActive("TridiagonalSolve", x, new[] { lower, diagonal, upper, rhs }, TridiagonalSolveBackward<T>);
    }

    /// <summary>
    /// Backward of <see cref="TensorTridiagonalSolve{T}"/>: <c>g = A^-T dx</c> is the solve of the transposed system
    /// (sub- and super-diagonal swapped), then <c>d rhs = g</c>, <c>d diagonal = -g x</c>,
    /// <c>d upper[i] = -g[i] x[i+1]</c> and <c>d lower[i] = -g[i+1] x[i]</c> (the tridiagonal band of <c>-g x^T</c>).
    /// Every step is an engine op, so a createGraph backward stays differentiable.
    /// </summary>
    internal static void TridiagonalSolveBackward<T>(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        Tensor<T> lower = inputs[0], diagonal = inputs[1], upper = inputs[2], rhs = inputs[3];
        var g = engine.TensorTridiagonalSolve(upper, diagonal, lower, gradOutput);
        if (DifferentiableOps.IsGradientRequired(rhs))
            DifferentiableOps.AccumulateGrad(grads, rhs, g, engine);
        if (DifferentiableOps.IsGradientRequired(diagonal))
            DifferentiableOps.AccumulateGrad(grads, diagonal, engine.TensorNegate(engine.TensorMultiply(g, output)), engine);
        int axis = output.Rank - 1, n = output._shape[axis];
        bool needUpper = DifferentiableOps.IsGradientRequired(upper), needLower = DifferentiableOps.IsGradientRequired(lower);
        if (n == 1)
        {
            // Empty bands: their gradient is the empty tensor of their shape.
            if (needUpper) DifferentiableOps.AccumulateGrad(grads, upper, new Tensor<T>((int[])upper._shape.Clone()), engine);
            if (needLower) DifferentiableOps.AccumulateGrad(grads, lower, new Tensor<T>((int[])lower._shape.Clone()), engine);
            return;
        }
        if (needUpper)
            DifferentiableOps.AccumulateGrad(grads, upper, engine.TensorNegate(engine.TensorMultiply(
                engine.TensorNarrow(g, axis, 0, n - 1), engine.TensorNarrow(output, axis, 1, n - 1))), engine);
        if (needLower)
            DifferentiableOps.AccumulateGrad(grads, lower, engine.TensorNegate(engine.TensorMultiply(
                engine.TensorNarrow(g, axis, 1, n - 1), engine.TensorNarrow(output, axis, 0, n - 1))), engine);
    }
}
