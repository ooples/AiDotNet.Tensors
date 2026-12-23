using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>Linalg with empty matrices, views, numbers near the limits of double, and batches of which the loss uses a part.</summary>
public class LinalgEdgeCaseTests
{
    private static IEngine Engine => AiDotNetEngine.Current;

    [Fact]
    public void Svd_OfAnEmptyMatrix_CanBeTraced()
    {
        var empty = new Tensor<double>(new[] { 0, 3 });
        using var scope = GraphMode.EnableInference();
        var (u, s, vh) = Linalg.Svd(empty, fullMatrices: false);
        Assert.Equal(new[] { 0, 0 }, u.Shape.ToArray());
        Assert.Equal(new[] { 0 }, s.Shape.ToArray());
        Assert.Equal(new[] { 0, 3 }, vh.Shape.ToArray());
    }

    [Fact]
    public void Norm_KeepsItsDimensions_WhenTheCallerReusesTheArray()
    {
        var x = Values(new[] { 2, 1 }, 3, 4);
        var dim = new[] { 0 };
        using var tape = new GradientTape<double>();
        var loss = Engine.ReduceSum(Linalg.VectorNorm(x, 2.0, dim));
        dim[0] = 1;
        AssertClose(new[] { 0.6, 0.8 }, tape.ComputeGradients(loss, new[] { x })[x], 1e-15);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Norm_OfAView_FollowsItsStrides(bool keepDim)
    {
        // The second and the third column of a 2 x 3 matrix.
        var view = Engine.TensorTranspose(Values(new[] { 2, 3 }, 1, 3, 4, 2, 6, 8)).Slice(1, 0, 1);
        AssertClose(new[] { Math.Sqrt(26) }, Linalg.Norm(view, keepDim: keepDim), 1e-15);
        var transposed = Values(new[] { 2, 3 }, 1, 3, 4, 2, 6, 8).Transpose(new[] { 1, 0 });
        AssertClose(new[] { Math.Sqrt(5), Math.Sqrt(45), Math.Sqrt(80) }, Linalg.VectorNorm(transposed, 2.0, new[] { 1 }, keepDim), 1e-14);
    }

    [Fact]
    public void Norm_OfAnEmptyMatrix_HasNoSmallestSingularValue()
    {
        // As numpy.linalg.norm.
        var empty = new Tensor<double>(new[] { 0, 3 });
        Assert.Equal(0.0, Linalg.Norm(empty, 2.0).GetDataArray()[0]);
        Assert.Throws<ArgumentException>(() => Linalg.Norm(empty, -2.0));
    }

    [Theory]
    [InlineData(SvdMethod.Auto)]
    [InlineData(SvdMethod.Jacobi)]
    [InlineData(SvdMethod.DivideAndConquer)]
    public void NuclearNorm_OfABadlyScaledMatrix_HasAFullGradient(SvdMethod method)
    {
        double[] Gradient(params double[] values)
        {
            var x = Values(new[] { 2, 2 }, values);
            using var tape = new GradientTape<double>();
            return tape.ComputeGradients(Engine.ReduceSum(Linalg.MatrixNorm(x, method, "nuc")), new[] { x })[x].ReadFlattened().ToArray();
        }

        AssertClose(new[] { 1.0, 0.0, 0.0, 1.0 }, Gradient(1, 0, 0, 1e-20), 1e-14);
        // Of rank one, also up to rounding only: the part that does not depend on the vectors of the zero.
        AssertClose(new[] { 0.5, 0.5, 0.5, 0.5 }, Gradient(1, 1, 1, 1), 1e-14);
        AssertClose(new[] { 0.1, 0.3, 0.3, 0.9 }, Gradient(0.1, 0.3, 0.3, 0.9), 1e-14);
    }

    [Fact]
    public void MultiDot_OfOneVector_PassesTheGradientOn()
    {
        var x = Values(new[] { 3 }, 1, 2, 3);
        using var tape = new GradientTape<double>();
        var loss = Engine.ReduceSum(Engine.TensorMultiply(Linalg.MultiDot(new[] { x }), Values(new[] { 3 }, 4, 5, 6)));
        AssertClose(new[] { 4.0, 5.0, 6.0 }, tape.ComputeGradients(loss, new[] { x })[x], 0.0);
    }

    [Theory]
    [InlineData("Eigh")]
    [InlineData("SvdU")]
    [InlineData("SvdVh")]
    [InlineData("Eig")]
    [InlineData("QR")]
    [InlineData("LU")]
    [InlineData("LuFactor")]
    [InlineData("Lstsq")]
    [InlineData("Pinv")]
    [InlineData("Cond")]
    public void UnusedMatrixOfABatch_NeedsNoGradient(string method)
    {
        // The second matrix has no gradient: equal values, or dependent columns.
        bool singular = method is "QR" or "LU" or "LuFactor" or "Lstsq" or "Pinv" or "Cond";
        double[] first = { 3, 1, 1, 2 }, second = singular ? new double[] { 1, 0, 1, 0 } : new double[] { 1, 0, 0, 1 };

        Tensor<double> Call(Tensor<double> x) => method switch
        {
            "Eigh" => Linalg.Eigh(x).Eigenvectors,
            "SvdU" => Linalg.Svd(x).U,
            "SvdVh" => Linalg.Svd(x).Vh,
            "Eig" => Linalg.Eig(x).EigenvectorsReIm,
            "QR" => Linalg.QR(x).R,
            "LU" => Linalg.LU(x).U,
            "LuFactor" => Linalg.LuFactor(x).LU,
            "Lstsq" => Linalg.Lstsq(x, Tensor<double>.CreateDefault(new[] { x.Shape[0], 2, 1 }, 1.0)).Solution,
            "Pinv" => Linalg.Pinv(x),
            _ => Linalg.Cond(x),
        };

        double[] Gradient(double[] values, double secondWeight)
        {
            var x = Values(new[] { values.Length / 4, 2, 2 }, values);
            using var tape = new GradientTape<double>();
            var result = Call(x);
            var weights = new Tensor<double>(result.Shape.ToArray());
            int length = result.Length / (values.Length / 4);
            for (int i = 0; i < result.Length; i++) weights.GetDataArray()[i] = i < length ? 1.0 : secondWeight;
            // Squares, so that the phase of a vector does not matter; the condition number can be infinite.
            if (method != "Cond") result = Engine.TensorMultiply(result, result);
            var loss = Engine.ReduceSum(Engine.TensorMultiply(weights, result));
            return tape.ComputeGradients(loss, new[] { x })[x].ReadFlattened().ToArray();
        }

        double[] both = first.Concat(second).ToArray();
        AssertClose(Gradient(first, 0.0).Concat(new double[4]).ToArray(), Gradient(both, 0.0), 1e-14);
        Assert.Throws<InvalidOperationException>(() => Gradient(both, 1.0));
    }

    [Fact]
    public void MatrixExp_OfHugeEntriesThatCancel_IsFinite()
    {
        // The square of the matrix is zero, so exp(A) = I + A.
        var x = Values(new[] { 3, 3 }, 0, 1e308, 1e308, 0, 0, 0, 0, 0, 0);
        double[] actual = Linalg.MatrixExp(x).GetDataArray();
        AssertClose(new[] { 1, 1e308, 1e308, 0, 1, 0, 0, 0, 1 }.Select(v => v > 1.0 ? 1.0 : v).ToArray(),
            actual.Select(v => v > 1e300 ? v / 1e308 : v).ToArray(), 1e-12);
    }

    [Theory]
    [InlineData(1e3)]
    [InlineData(1e10)]
    [InlineData(1e100)]
    public void MatrixExp_WithOneLargeEntry_KeepsItsDigits(double large)
    {
        // exp([1, b; 0, -1]) = [e, b sinh(1); 0, 1/e]. Scaling by the norm squares about log2(b) times and loses digits each time.
        double[] actual = Linalg.MatrixExp(Values(new[] { 2, 2 }, 1, large, 0, -1)).GetDataArray();
        AssertClose(new[] { Math.E, Math.Sinh(1), 0, 1 / Math.E }, new[] { actual[0], actual[1] / large, actual[2], actual[3] }, 1e-14);
    }

    [Fact]
    public void MatrixExp_KeepsSmallEntriesThatFaceHugeOnes()
    {
        // The third power is zero, so exp(A) = I + A + A^2 / 2, with products h t of 1.
        double h = Math.Pow(2, 1023), t = 1 / h;
        double[] actual = Linalg.MatrixExp(Values(new[] { 3, 3 }, 0, h, h, t, 0, 0, -t, 0, 0)).GetDataArray();
        AssertClose(new[] { 1, 1, 1, 1, 1.5, 0.5, -1, -0.5, 0.5 },
            new[] { actual[0], actual[1] / h, actual[2] / h, actual[3] * h, actual[4], actual[5], actual[6] * h, actual[7], actual[8] }, 1e-14);
    }

    [Theory]
    [InlineData(1e100, 1e-250)]
    [InlineData(1e300, 1e-290)]
    public void MatrixExp_PassesAGradientOfVerySmallAndLargeEntries(double first, double second)
    {
        // At zero the gradient comes through unchanged.
        var x = new Tensor<double>(new[] { 2, 2 });
        using var tape = new GradientTape<double>();
        var loss = Engine.ReduceSum(Engine.TensorMultiply(Values(new[] { 2, 2 }, first, 0, 0, second), Linalg.MatrixExp(x)));
        double[] gradient = tape.ComputeGradients(loss, new[] { x })[x].ReadFlattened().ToArray();
        AssertClose(new[] { 1.0, 0, 0, 1 }, new[] { gradient[0] / first, gradient[1], gradient[2], gradient[3] / second }, 1e-14);
    }

    [Theory]
    [InlineData(1e300)]
    [InlineData(1e-300)]
    public void MatrixExp_PassesAGradientOfAnySize(double size)
    {
        var x = Values(new[] { 1, 1 }, 0.0);
        using var tape = new GradientTape<double>();
        var loss = Engine.ReduceSum(Engine.TensorMultiplyScalar(Linalg.MatrixExp(x), size));
        Assert.InRange(tape.ComputeGradients(loss, new[] { x })[x].ReadFlattened().ToArray()[0] / size, 1.0 - 1e-14, 1.0 + 1e-14);
    }

    [Fact]
    public void Lstsq_RefusesIntegers_AndKeepsTheSmallestNumberWithoutACutoff()
    {
        Assert.Throws<NotSupportedException>(() => Linalg.Lstsq(
            new Tensor<int>(new[] { 2 }, new[] { 1, 1 }), new Tensor<int>(new[] { 1 }, new[] { 1 }), driver: "gels"));
        foreach (string driver in new[] { "gelsd", "gelss" })
        {
            var result = Linalg.Lstsq(Values(new[] { 1, 1 }, double.Epsilon), Values(new[] { 1 }, double.Epsilon), 0.0, driver);
            Assert.Equal(1, result.Rank.GetDataArray()[0]);
            Assert.Equal(1.0, result.Solution.GetDataArray()[0]);
            Assert.Equal(0, Linalg.Lstsq(Values(new[] { 1, 1 }, 0.0), Values(new[] { 1 }, 1.0), 0.0, driver).Rank.GetDataArray()[0]);
        }
    }

    [Fact]
    public void Reflector_OfNumbersNearTheLargestDouble_IsFinite()
    {
        // H x = (-sqrt(2) 1e308, 0) with v = (1, 1 / (1 + sqrt(2))).
        double[] x = { 1e308, 1e308 };
        var (beta, tau) = DenseKernels.MakeReflector(x, 0, 2);
        AssertClose(new[] { -Math.Sqrt(2), 1.0 + Math.Sqrt(0.5), 1.0, Math.Sqrt(2) - 1.0 }, new[] { beta / 1e308, tau, x[0], x[1] }, 1e-14);
    }

    private static Tensor<double> Values(int[] shape, params double[] values) => new(values, shape);

    private static void AssertClose(double[] expected, Tensor<double> actual, double tolerance)
        => AssertClose(expected, actual.ReadFlattened().ToArray(), tolerance);

    private static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(actual[i], expected[i] - tolerance, expected[i] + tolerance);
    }
}
