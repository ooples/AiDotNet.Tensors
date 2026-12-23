using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>The gradients of the solves against finite differences, for one and several right-hand sides and batches.</summary>
public class LinalgSolveGradientTests
{
    private static readonly Func<Tensor<double>, Tensor<double>, Tensor<double>>[] Solves =
    {
        (a, b) => Linalg.SolveTriangular(a, b, false),
        (a, b) => Linalg.SolveTriangular(a, b, true),
        (a, b) => Linalg.SolveTriangular(a, b, false, true),
        (a, b) => Linalg.SolveTriangular(a, b, true, true),
        (a, b) => Linalg.CholeskySolve(b, a),
        (a, b) => Linalg.CholeskySolve(b, a, true),
        (a, b) => Linalg.SolveEx(a, b).Solution,
    };

    public static IEnumerable<object[]> Cases =>
        from solve in Enumerable.Range(0, 7)
        from shape in new[] { "4", "4,2", "3,4,2", "3,4" }
        select new object[] { solve, shape };

    [Theory]
    [MemberData(nameof(Cases))]
    public void Gradient_MatchesFiniteDifferences(int solve, string rightShape)
    {
        int[] shape = rightShape.Split(',').Select(int.Parse).ToArray();
        var a = shape[0] == 3 ? Matrices(3, 4, 4) : Matrices(4, 4);
        Check(Solves[solve], a, Matrices(shape));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void InvEx_GradientMatchesFiniteDifferences(bool batch)
        => Check((a, b) => Linalg.InvEx(a).Inverse, batch ? Matrices(3, 4, 4) : Matrices(4, 4), null);

    // X = B/L² for a factor L of 1e-110 and B of 1e-90 is 1e130, so gradB·Xᵀ would be 1e350.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CholeskySolve_ATinyFactorDoesNotOverflow(bool upper)
    {
        const double l = 1e-110, b = 1e-90, seed = 1e-20;
        var factor = new Tensor<double>(new[] { l, 0, 0, l }, new[] { 2, 2 });
        var right = new Tensor<double>(new[] { b, b }, new[] { 2, 1 });
        var engine = AiDotNetEngine.Current;
        using var tape = new GradientTape<double>();
        var loss = engine.ReduceSum(engine.TensorMultiplyScalar(Linalg.CholeskySolve(right, factor, upper), seed));
        double[] actual = tape.ComputeGradients(loss, new[] { factor })[factor].ReadFlattened().ToArray();

        // Loss = seed·Σ Bᵢ/L² on a diagonal factor: −2·seed·b/l³ on the diagonal, and as much on the triangle that is read.
        const double expected = -2 * seed * b / l / l / l;
        int other = upper ? 1 : 2;
        foreach (int i in new[] { 0, 3, other }) Assert.Equal(1.0, actual[i] / expected, 12);
        Assert.Equal(0.0, actual[3 - other]);
    }

    [Fact]
    public void RidgeRegression_TrainsThroughItsKernel()
    {
        // (K + I)^-1 Y by a Cholesky factorization, with K = Z Z'.
        Check((z, y) =>
        {
            var engine = AiDotNetEngine.Current;
            var system = engine.TensorAdd(engine.TensorMatMul(z, engine.TensorTranspose(z)), engine.TensorEye<double>(4));
            return Linalg.CholeskySolve(y, Linalg.Cholesky(system));
        }, Matrices(4, 4), Matrices(4, 2));
    }

    private static void Check(Func<Tensor<double>, Tensor<double>, Tensor<double>> solve, Tensor<double> a, Tensor<double>? b)
    {
        var right = b ?? new Tensor<double>(new[] { 1 });
        var factors = Matrices(solve(a, right).Shape.ToArray());
        double Loss() => solve(a, right).ReadFlattened().ToArray().Zip(factors.GetDataArray(), (x, y) => x * y).Sum();
        var inputs = b is null ? new[] { a } : new[] { a, b };
        Dictionary<Tensor<double>, Tensor<double>> gradients;
        using (var tape = new GradientTape<double>())
        {
            var engine = AiDotNetEngine.Current;
            gradients = tape.ComputeGradients(engine.ReduceSum(engine.TensorMultiply(solve(a, right), factors)), inputs);
        }

        foreach (var input in inputs)
        {
            double[] data = input.GetDataArray(), actual = gradients[input].ReadFlattened().ToArray();
            for (int i = 0; i < data.Length; i++)
            {
                double value = data[i];
                data[i] = value + 1e-6;
                double above = Loss();
                data[i] = value - 1e-6;
                double below = Loss();
                data[i] = value;
                Assert.InRange(actual[i] - (above - below) / 2e-6, -1e-8, 1e-8);
            }
        }
    }

    // Well-conditioned: a dominant diagonal in the last two dimensions.
    private static Tensor<double> Matrices(params int[] shape)
    {
        var tensor = new Tensor<double>(shape);
        int n = shape[shape.Length - 1];
        for (int i = 0; i < tensor.Length; i++)
            tensor.GetDataArray()[i] = (7 * i % 11 - 5) / 10.0 + (n == 4 && i / n % 4 == i % n ? 3.0 : 0.1);
        return tensor;
    }
}
