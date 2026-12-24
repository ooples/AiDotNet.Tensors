using System;
using static AiDotNet.Tensors.LinearAlgebra.Decompositions.DenseKernels;

namespace AiDotNet.Tensors.LinearAlgebra.Decompositions;

/// <summary>
/// Products with Q = H₀ H₁ … and Hⱼ = I - τⱼ vⱼ vⱼᵀ, where vⱼ is column j of a matrix stored by row, below an implied 1.
/// </summary>
internal sealed class Reflectors
{
    private readonly int _m;
    private readonly double[] _vectors; // One after the other, with the implied 1 and the zeros before it.
    private readonly double[] _tau;

    internal Reflectors(ReadOnlySpan<double> a, int m, int n, ReadOnlySpan<double> tau)
    {
        _m = m;
        _tau = tau.ToArray();
        _vectors = new double[_tau.Length * m];
        for (int j = 0; j < _tau.Length; j++)
        {
            _vectors[j * m + j] = 1.0;
            for (int i = j + 1; i < m; i++) _vectors[j * m + i] = a[i * n + j];
        }
    }

    /// <summary>The first columns of the identity, by row.</summary>
    internal static double[] Identity(int m, int columns)
    {
        var result = new double[m * columns];
        for (int i = 0; i < Math.Min(m, columns); i++) result[i * columns + i] = 1.0;
        return result;
    }

    /// <summary>The columns x rows transposed matrix, by row.</summary>
    internal static double[] Transpose(ReadOnlySpan<double> a, int rows, int columns)
    {
        var result = new double[rows * columns];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < columns; j++) result[j * rows + i] = a[i * columns + j];
        return result;
    }

    /// <summary>C, m x columns by row, becomes Q C, or Qᵀ C.</summary>
    internal void Apply(double[] c, int columns, bool transpose, Action<int>? before = null)
    {
        for (int step = 0; step < _tau.Length; step++)
        {
            int j = Reflector(step, transpose);
            before?.Invoke(step);
            if (_tau[j] != 0.0) Subtract(j, _tau[j], c, columns);
        }
    }

    /// <summary>
    /// The gradients for the vectors (m x n by row, zero outside them) and factors of a loss with gradient
    /// <paramref name="g"/> for the result <paramref name="c"/> of <see cref="Apply"/> to <paramref name="start"/>.
    /// Overwrites C, and G becomes the gradient for the start.
    /// </summary>
    internal (double[] Vectors, double[] Tau) Backward(
        double[] start, double[] c, double[] g, int columns, bool transpose, int n)
    {
        int count = _tau.Length;
        double[] gradA = new double[_m * n], gradTau = new double[count];
        double[][]? kept = Orthogonal() ? null : Replay(start, columns, transpose);
        for (int step = count - 1; step >= 0; step--)
        {
            int j = Reflector(step, transpose);
            double tau = _tau[j];
            // An orthogonal reflection undoes itself.
            if (kept is not null) Array.Copy(kept[step], c, c.Length);
            else if (tau != 0.0) Subtract(j, tau, c, columns);

            double[] alongC = Along(j, c, columns), alongG = Along(j, g, columns);
            gradTau[j] = -Dot(alongC, 0, alongG, 0, columns);
            if (tau == 0.0) continue;
            for (int i = j + 1; i < _m; i++)
                gradA[i * n + j] = -tau * (Dot(c, i * columns, alongG, 0, columns) + Dot(g, i * columns, alongC, 0, columns));
            Subtract(j, tau, g, columns);
        }

        return (gradA, gradTau);
    }

    private int Reflector(int step, bool transpose) => transpose ? step : _tau.Length - 1 - step;

    private bool Orthogonal()
    {
        for (int j = 0; j < _tau.Length; j++)
            if (_tau[j] != 0.0 && !(Math.Abs(_tau[j] * Dot(_vectors, j * _m + j, _vectors, j * _m + j, _m - j) - 2.0) < 1e-12)) return false;
        return true;
    }

    // The matrix before each step.
    private double[][] Replay(double[] start, int columns, bool transpose)
    {
        var states = new double[_tau.Length][];
        var c = (double[])start.Clone();
        Apply(c, columns, transpose, step => states[step] = (double[])c.Clone());
        return states;
    }

    private double[] Along(int j, double[] c, int columns)
    {
        var sum = new double[columns];
        for (int i = j; i < _m; i++) AddScaled(_vectors[j * _m + i], c, i * columns, sum, 0, columns);
        return sum;
    }

    private void Subtract(int j, double tau, double[] c, int columns)
    {
        double[] along = Along(j, c, columns);
        for (int i = j; i < _m; i++) AddScaled(-tau * _vectors[j * _m + i], along, 0, c, i * columns, columns);
    }
}
