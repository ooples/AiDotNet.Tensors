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
    public void Eigh_NegligibleCouplingsIsolateASmallBlockAtTheDividePoint()
    {
        const int n = 48;
        var a = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            a[i * n + i] = i == 23 || i == 24 ? 2e-300 : 1e-140;
            if (i + 1 < n)
                a[i * n + i + 1] = a[(i + 1) * n + i] = i == 23 ? 1e-300 : 1e-310;
        }
        var values = HouseholderEigen.Eigh(a, n).Values;
        Assert.InRange(values[0] / 1e-300, 1 - 1e-12, 1 + 1e-12);
        Assert.InRange(values[1] / 3e-300, 1 - 1e-12, 1 + 1e-12);
    }

    [Fact]
    public void Svd_PreservesSmallRowWhenReflectorTailWouldUnderflow()
    {
        // Column major. The product of the two singular values is the absolute determinant.
        var s = JacobiSvd.Compute(new[] { 1e300, 1e-25, 1e300, 0.0 }, 2, 2, full: false).S;
        Assert.InRange(s[0] / (Math.Sqrt(2) * 1e300), 1 - 1e-12, 1 + 1e-12);
        Assert.InRange(s[1] / (1e-25 / Math.Sqrt(2)), 1 - 1e-12, 1 + 1e-12);
    }

    [Fact]
    public void MatrixExp_RetainsDirectionScaleThroughSquaringWithoutBalancing()
    {
        double tiny = Math.Pow(2, -1040);
        var a = new[] { 700.0, 0, 0, 700.0 };
        var direction = new[] { 1.0, 0, 0, tiny };
        var derivative = MatrixExponential.Compute(a, 2, direction).Derivative!;
        Assert.InRange(derivative[0] / Math.Exp(700), 1 - 1e-11, 1 + 1e-11);
        Assert.InRange(derivative[3] / (Math.Exp(700) * tiny), 1 - 1e-11, 1 + 1e-11);
    }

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
            return tape.ComputeGradients(Engine.ReduceSum(Linalg.MatrixNorm(method, x, "nuc")), new[] { x })[x].ReadFlattened().ToArray();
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
        actual[1] /= 1e308;
        actual[2] /= 1e308;
        AssertClose(new double[] { 1, 1, 1, 0, 1, 0, 0, 0, 1 }, actual, 1e-12);
    }

    [Theory]
    [InlineData(2, 750, 2.0087984319852305e-18)]
    [InlineData(4, 2000, 3.617049780369032e54)]
    public void MatrixExp_RestoresBalanceBeforeRoundingTinyEntries(int n, int decay, double corner)
    {
        // For the path adjacency matrix P the top-right entry is
        // exp(-decay) * 2^(1023*(n-1)) * sum_k (P^k)[0,n-1]/k!, evaluated at 80-digit precision.
        double h = Math.Pow(2, 1023);
        var a = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            a[i * n + i] = -decay;
            if (i == 0) continue;
            a[(i - 1) * n + i] = h;
            a[i * n + i - 1] = 1 / h;
        }
        var actual = Linalg.MatrixExp(Values(new[] { n, n }, a)).GetDataArray();
        Assert.All(actual, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
        Assert.InRange(actual[n - 1] / corner, 1 - 1e-11, 1 + 1e-11);
        if (n == 4) Assert.InRange(actual[2] / 1.3252758860713958e-253, 1 - 1e-11, 1 + 1e-11);
        Assert.Equal(0.0, actual[n * (n - 1)]);
    }

    [Fact]
    public void MatrixExp_BalancedDerivativePreservesASeparateDampedBlock()
    {
        // Column major. The third diagonal entry stays at one. L_exp(A, I) = exp(A).
        double h = Math.Pow(2, 1023);
        var a = new double[] { -750, 1 / h, 0, h, -750, 0, 0, 0, 0 };
        var identity = new double[] { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
        var (value, derivative) = MatrixExponential.Compute(a, 3, identity);
        Assert.InRange(value[3] / 2.0087984319852305e-18, 1 - 1e-11, 1 + 1e-11);
        Assert.InRange(derivative![3] / value[3], 1 - 1e-11, 1 + 1e-11);
        Assert.Equal(1.0, value[8]);
        Assert.Equal(1.0, derivative[8], 12);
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
    public void Lstsq_RetriesWhenBackSubstitutionOverflowsDespiteFiniteOperands()
    {
        const double v = 1e-110;
        var a = Values(new[] { 3, 2 }, v, 1, 0, v, 0, 0);
        var b = Values(new[] { 3 }, 0, 0, v);
        using var tape = new GradientTape<double>();
        var x = Linalg.Lstsq(a, b, driver: "gels").Solution;
        var loss = Engine.ReduceSum(Engine.TensorMultiply(x, Values(new[] { 2 }, v, 0)));
        var da = tape.ComputeGradients(loss, new[] { a })[a].ReadFlattened().ToArray();
        AssertClose(new[] { 0.0, 0, 0, 0, 1, -1 },
            new[] { da[0], da[1], da[2], da[3], da[4] / 1e220, da[5] / 1e110 }, 1e-13);
    }

    [Fact]
    public void Lstsq_RepresentableGradientsDoNotRequireARepresentableInverseSquare()
    {
        var a = Values(new[] { 2, 1 }, 1e-200, 0);
        var b = Values(new[] { 2 }, 1e-200, 1e-200);
        using (var tape = new GradientTape<double>())
        {
            var loss = Engine.ReduceSum(Linalg.Lstsq(a, b, driver: "gels").Solution);
            var gradients = tape.ComputeGradients(loss, new[] { a, b });
            var da = gradients[a].ReadFlattened().ToArray();
            Assert.Equal(-1.0, da[0] / 1e200, 13);
            Assert.Equal(1.0, da[1] / 1e200, 13);
            Assert.Equal(1.0, gradients[b].ReadFlattened().ToArray()[0] / 1e200, 13);
        }

        // Wide A has x = [1e200, 0]. R^-1 Q^T x overflows before the
        // orthogonal component of gradX brings it back into range.
        a = Values(new[] { 1, 2 }, 1e-200, 0);
        b = Values(new[] { 1 }, 1);
        using (var tape = new GradientTape<double>())
        {
            var x = Linalg.Lstsq(a, b, driver: "gels").Solution;
            var loss = Engine.ReduceSum(Engine.TensorMultiply(x, Values(new[] { 2 }, 0, 1e-200)));
            var da = tape.ComputeGradients(loss, new[] { a })[a].ReadFlattened().ToArray();
            Assert.Equal(0.0, da[0]);
            Assert.Equal(1.0, da[1] / 1e200, 13);
        }
    }

    [Fact]
    public void CG_CancellationDoesNotHideAnUnconvergedFloatGradient()
    {
        const float r = 1.1920929e-7f;
        var a = new Tensor<float>(new[] { 1f, -1 + r, -1 + r, 1 }, new[] { 2, 2 });
        var b = new Tensor<float>(new[] { 1f, 1 + r }, new[] { 2 });
        using var tape = new GradientTape<float>();
        var loss = Engine.ReduceSum(Linalg.CG(a, b, maxIter: 1));
        Assert.Throws<InvalidOperationException>(() => tape.ComputeGradients(loss, new[] { b }));
    }

    [Fact]
    public void IterativeSolvers_ReturnIncompleteIteratesButRejectTheirExactSolveGradients()
    {
        var a = Values(new[] { 2, 2 }, 1, 0, 0, 2);
        var b = Values(new[] { 2 }, 1, 1);
        foreach (var solve in new Func<Tensor<double>>[]
        {
            () => Linalg.CG(a, b, maxIter: 1),
            () => Linalg.GMRES(a, b, maxIter: 1, restart: 1),
            () => Linalg.BiCGSTAB(a, b, maxIter: 1)
        })
        {
            var partial = solve().ReadFlattened().ToArray();
            Assert.True(Math.Abs(partial[0] - 1) > 1e-6 || Math.Abs(partial[1] - 0.5) > 1e-6);
            using var tape = new GradientTape<double>();
            var loss = Engine.ReduceSum(solve());
            var error = Assert.Throws<InvalidOperationException>(() => tape.ComputeGradients(loss, new[] { b }));
            Assert.Contains("did not converge", error.Message);
        }
    }

    [Fact]
    public void MatrixExp_BalancingPreservesAnIndependentTinyDirection()
    {
        double h = Math.Pow(2, 1023);
        var x = Values(new[] { 3, 3 }, -750, 1 / h, 0, h, -750, 0, 0, 0, 0);
        using var tape = new GradientTape<double>();
        var weights = Values(new[] { 3, 3 }, 0, 0, 0, 2, 0, 0, 0, 0, 1e-307);
        var loss = Engine.ReduceSum(Engine.TensorMultiply(weights, Linalg.MatrixExp(x)));
        var gradient = tape.ComputeGradients(loss, new[] { x })[x].ReadFlattened().ToArray();
        Assert.Equal(1.0, gradient[1] / 5.652170046067444e289, 10);
        Assert.Equal(1.0, gradient[8] / 1e-307, 11);
    }

    [Fact]
    public void MatrixExp_NormalizesTheDirectionBeforeBalancingCanOverflow()
    {
        double h = Math.Pow(2, 1023);
        var x = Values(new[] { 2, 2 }, -750, 1 / h, h, -750);
        using var tape = new GradientTape<double>();
        var loss = Engine.ReduceSum(Engine.TensorMultiply(Values(new[] { 2, 2 }, 0, 0, 2, 0), Linalg.MatrixExp(x)));
        double[] gradient = tape.ComputeGradients(loss, new[] { x })[x].ReadFlattened().ToArray();
        // h^2 * exp(-751), with both factors outside the normal range of double.
        Assert.InRange(gradient[1] / 5.652170046067444e289, 1.0 - 1e-11, 1.0 + 1e-11);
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
