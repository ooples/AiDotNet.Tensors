using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>
/// Values and gradients of the norms, the condition number, the pseudoinverse and the products and functions of matrices
/// against PyTorch, and the errors where there is no gradient. The reference values come from
/// tools/reference-data/generate_matrix_gradient_reference.py.
/// </summary>
public class MatrixGradientTests
{
    private static IEngine Engine => AiDotNetEngine.Current;

    public static IEnumerable<object[]> Names => MatrixGradientData.Cases.Keys.Select(name => new object[] { name });

    [Theory]
    [MemberData(nameof(Names))]
    public void ValueAndGradient_MatchPyTorch(string name)
    {
        var (value, inputs) = MatrixGradientData.Cases[name];
        Check(name, value, inputs, v => v, 1e-11);
        // The exponential of a large matrix has entries near 1e4, and its rounding errors grow with the squarings.
        Check(name, value, inputs, v => (float)v, name == "exp Large" ? 1e-4 : 2e-5);
    }

    [Theory]
    [InlineData(SvdMethod.Jacobi)]
    [InlineData(SvdMethod.DivideAndConquer)]
    public void SingularValueOrders_AgreeForEveryMethod(SvdMethod method)
    {
        foreach (string name in MatrixGradientData.Cases.Keys)
        {
            string[] parts = name.Split(' ');
            Func<Tensor<double>, Tensor<double>>? call = parts[0] switch
            {
                "pinv" => x => Linalg.Pinv(x, method),
                "cond" => x => Linalg.Cond(x, method, Order(parts[1])),
                "matrix" => x => Linalg.MatrixNorm(x, method, Order(parts[1]), Dimensions(parts[2])),
                _ => null,
            };
            if (call is null) continue;
            var (value, inputs) = MatrixGradientData.Cases[name];
            var (actual, gradients) = Run(x => call(x[0]), inputs, v => v);
            AssertClose(value, actual, 1e-11, name);
            AssertClose(inputs[0].Gradient, gradients[0], 1e-11, name);
        }
    }

    [Fact]
    public void Pinv_BelowFullRank_HasNoGradient()
    {
        // The pseudoinverse jumps from 1 / s to 0 where a singular value s vanishes.
        var x = Matrix(3, 2, 1, 2, 2, 4, 3, 6);
        using var tape = new GradientTape<double>();
        var loss = Engine.ReduceSum(Linalg.Pinv(x));
        var error = Assert.Throws<InvalidOperationException>(() => tape.ComputeGradients(loss, new[] { x }));
        Assert.Contains("Linalg.Pinv", error.Message, StringComparison.Ordinal);
        Assert.Contains("rank", error.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(1.0)]
    [InlineData(-1.0)]
    [InlineData(2.0)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void Cond_OfASingularMatrix_IsInfiniteAndHasNoGradient(double order)
    {
        // As torch.linalg.cond, which used to be an error here for the orders that need the inverse.
        var x = Matrix(2, 2, 1, 0, 0, 0);
        using var tape = new GradientTape<double>();
        var cond = Linalg.Cond(x, order);
        Assert.Equal(double.PositiveInfinity, cond.GetDataArray()[0]);
        var loss = Engine.ReduceSum(cond);
        Assert.Throws<InvalidOperationException>(() => tape.ComputeGradients(loss, new[] { x }));
    }

    [Fact]
    public void Lu_OfASingularMatrix_HasNoGradient()
        => AssertRefused("LU factors", x => Linalg.LuFactor(x).LU, Matrix(2, 2, 1, 2, 2, 4));

    [Fact]
    public void EigenvectorsThatAreNotDetermined_HaveNoGradient()
    {
        var a = Matrix(2, 2, 1, 1, 0, 1);
        AssertRefused("linearly dependent", x => Linalg.Eigvals(x), a);
        AssertRefused("equal up to rounding", x => Linalg.Eig(x).EigenvectorsReIm, a);
        // Conjugate pair: the sum of the entries depends on the phase of the vectors.
        AssertRefused("phase", x => Linalg.Eig(x).EigenvectorsReIm, Matrix(3, 3, 1, 2, 0.5, -3, 0.5, -0.2, 0.1, 0.7, -2));
    }

    [Fact]
    public void Eigenvalues_ThatAreEqualButHaveIndependentVectors_HaveAGradient()
    {
        // The sum is the trace.
        var x = Matrix(2, 2, 3, 0, 0, 3);
        using var tape = new GradientTape<double>();
        var loss = Engine.ReduceSum(Linalg.Eigvals(x));
        AssertClose(new[] { 1.0, 0.0, 0.0, 1.0 }, tape.ComputeGradients(loss, new[] { x })[x].ReadFlattened().ToArray(), 1e-14, "trace");
    }

    [Fact]
    public void SvdLowRank_OfAMatrixOfThatRank_HasAGradient()
    {
        // The singular values that were cut off are all zero, which does not matter to the first vector.
        var x = Matrix(3, 3, 1, 2, 2, 2, 4, 4, 2, 4, 4);
        using var tape = new GradientTape<double>();
        var u = Linalg.SvdLowRank(x, 1).U;
        var first = Engine.TensorSlice(Engine.TensorMultiply(u, u), new[] { 0, 0 }, new[] { 1, 1 });
        // u u' = A A' / |A|^2 at first order: with u = v = (1, 2, 2) / 3 and s = 9, d(u0^2) = 2 u0 (dA v - u u' dA v)0 / s.
        double[] expected = new double[9];
        double[] w = { 1 / 3.0, 2 / 3.0, 2 / 3.0 };
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) expected[i * 3 + j] = 2 * w[0] * ((i == 0 ? 1 : 0) - w[0] * w[i]) * w[j] / 9;
        AssertClose(expected, tape.ComputeGradients(Engine.ReduceSum(first), new[] { x })[x].ReadFlattened().ToArray(), 1e-13, "rank 1");
    }

    [Fact]
    public void LdlSolve_HasAGradientForTheRightSideOnly()
    {
        var a = Matrix(3, 3, 4, 1, 2, 1, -3, 0.5, 2, 0.5, 2);
        var b = Matrix(3, 2, 1, 2, 3, 4, 5, 6);
        var (ld, pivots) = Linalg.LdlFactor(a);
        double[] expected;
        using (var tape = new GradientTape<double>())
            expected = tape.ComputeGradients(Engine.ReduceSum(Linalg.Solve(a, b)), new[] { b })[b].ReadFlattened().ToArray();
        using (var tape = new GradientTape<double>())
        {
            var loss = Engine.ReduceSum(Linalg.LdlSolve(ld, pivots, b));
            AssertClose(expected, tape.ComputeGradients(loss, new[] { b })[b].ReadFlattened().ToArray(), 1e-13, "ldl");
        }

        using (var tape = new GradientTape<double>())
        {
            var loss = Engine.ReduceSum(Linalg.LdlSolve(ld, pivots, b));
            var error = Assert.Throws<NotSupportedException>(() => tape.ComputeGradients(loss, new[] { ld }));
            Assert.Contains("Linalg.Solve", error.Message, StringComparison.Ordinal);
        }
    }

    private static void AssertRefused(string words, Func<Tensor<double>, Tensor<double>> call, Tensor<double> x)
    {
        using var tape = new GradientTape<double>();
        var loss = Engine.ReduceSum(call(x));
        var error = Assert.Throws<InvalidOperationException>(() => tape.ComputeGradients(loss, new[] { x }));
        Assert.Contains(words, error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ConstantWithoutAGradient_LeavesTheOthersAlone()
    {
        var singular = Matrix(2, 2, 1, 2, 2, 4);
        var weight = Tensor<double>.CreateDefault(new[] { 2, 2 }, 1.5);
        double[] expected = Linalg.Pinv(singular).ReadFlattened().ToArray();
        using var tape = new GradientTape<double>();
        var loss = Engine.ReduceSum(Engine.TensorMultiply(weight, Linalg.Pinv(singular)));
        Assert.Equal(expected, tape.ComputeGradients(loss, new[] { weight })[weight].ReadFlattened().ToArray());
    }

    [Fact]
    public void NuclearNorm_OfASingularMatrix_IgnoresTheVanishingValue()
    {
        // U Vh over the nonzero singular values is the shortest of the possible slopes.
        var x = Matrix(2, 2, 3, 0, 4, 0);
        using var tape = new GradientTape<double>();
        var loss = Engine.ReduceSum(Linalg.MatrixNorm(x, "nuc"));
        AssertClose(new[] { 0.6, 0.0, 0.8, 0.0 }, tape.ComputeGradients(loss, new[] { x })[x].ReadFlattened().ToArray(), 1e-14, "nuc");
    }

    [Fact]
    public void EveryInput_KeepsItsEntries()
    {
        foreach (var (name, (_, inputs)) in MatrixGradientData.Cases.Select(c => (c.Key, c.Value)))
        {
            var tensors = inputs.Select(input => ToTensor(input.Shape, input.Data, v => v)).ToArray();
            using var tape = new GradientTape<double>();
            tape.ComputeGradients(Engine.ReduceSum(Call(name, tensors)), tensors);
            for (int i = 0; i < inputs.Length; i++) Assert.Equal(inputs[i].Data, tensors[i].ReadFlattened().ToArray());
        }
    }

    private static void Check<T>(
        string name, double[] value, (int[] Shape, double[] Data, double[] Gradient)[] inputs, Func<double, T> convert, double tolerance)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var (actual, gradients) = Run(x => Call(name, x), inputs, convert);
        AssertClose(value, actual, tolerance, name);
        for (int i = 0; i < inputs.Length; i++) AssertClose(inputs[i].Gradient, gradients[i], tolerance, name);
    }

    private static (double[] Value, double[][] Gradients) Run<T>(
        Func<Tensor<T>[], Tensor<T>> call, (int[] Shape, double[] Data, double[] Gradient)[] inputs, Func<double, T> convert)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var tensors = inputs.Select(input => ToTensor(input.Shape, input.Data, convert)).ToArray();
        using var tape = new GradientTape<T>();
        var result = call(tensors);
        var weights = ToTensor(result.Shape.ToArray(), MatrixGradientData.Weights.Take(result.Length).ToArray(), convert);
        var gradients = tape.ComputeGradients(Engine.ReduceSum(Engine.TensorMultiply(result, weights)), tensors);
        return (ToDoubles(result), tensors.Select(x => ToDoubles(gradients[x])).ToArray());
    }

    private static Tensor<T> Call<T>(string name, Tensor<T>[] x) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        string[] parts = name.Split(' ');
        int Number(int index) => int.Parse(parts[index], CultureInfo.InvariantCulture);
        return parts[0] switch
        {
            "vector" when parts[2] == "all" => Linalg.VectorNorm(x[0], (double)Order(parts[1])),
            "vector" => Linalg.VectorNorm(x[0], (double)Order(parts[1]), Dimensions(parts[2])),
            "matrix" => Linalg.MatrixNorm(x[0], Order(parts[1]), Dimensions(parts[2])),
            "cond" => Linalg.Cond(x[0], Order(parts[1])),
            "pinv" => Linalg.Pinv(x[0]),
            "exp" => Linalg.MatrixExp(x[0]),
            "chain" => Linalg.MultiDot(x),
            "cross" => Linalg.Cross(x[0], x[1], Number(1)),
            "vander" => Linalg.Vander(x[0], Number(1), bool.Parse(parts[2])),
            "diagonal" => Linalg.Diagonal(x[0], Number(1), Number(2), Number(3)),
            "vecdot" => Linalg.VecDot(x[0], x[1], Number(1)),
            "tensorinv" => Linalg.TensorInv(x[0], Number(1)),
            "tensorsolve" => Linalg.TensorSolve(x[0], x[1]),
            "lu" => parts[1] == "L" ? Linalg.LU(x[0]).L : Linalg.LU(x[0]).U,
            "lufactor" => Linalg.LuFactor(x[0]).LU,
            "luunpack" => parts[1] == "L" ? Linalg.LuUnpack(x[0], LastRow(x[0])).L : Linalg.LuUnpack(x[0], LastRow(x[0])).U,
            "lowrank" => LowRank(x[0], Number(1)),
            "lusolve" => Linalg.LuSolve(x[0], new Tensor<int>(new[] { 2, 3, 2, 3 }, new[] { 4 }), x[1]),
            "householder" => Linalg.HouseholderProduct(x[0], x[1]),
            "ormqr" => Linalg.Ormqr(x[0], x[1], x[2], bool.Parse(parts[1]), bool.Parse(parts[2])),
            "eigenvalues" => OfEigenvalues(parts[1] == "Real" ? Linalg.Eig(x[0]).EigenvaluesReIm : Linalg.Eigvals(x[0])),
            "eigenvectors" => OfEigenvectors(x[0]),
            "cg" => Linalg.CG(x[0], x[1], tol: 1e-14),
            "gmres" => Linalg.GMRES(x[0], x[1], tol: 1e-14),
            "bicgstab" => Linalg.BiCGSTAB(x[0], x[1], tol: 1e-14),
            _ => throw new ArgumentException(name),
        };
    }

    // Row exchanges that all name the last row of the square part, 0-based.
    private static Tensor<int> LastRow<T>(Tensor<T> lu)
    {
        int k = Math.Min(lu.Shape[lu.Rank - 2], lu.Shape[lu.Rank - 1]);
        int[] shape = lu.Shape.ToArray().Take(lu.Rank - 2).Append(k).ToArray();
        return new Tensor<int>(Enumerable.Repeat(k - 1, shape.Aggregate(1, (a, b) => a * b)).ToArray(), shape);
    }

    // The vectors are squared, because their signs are free.
    private static Tensor<T> LowRank<T>(Tensor<T> x, int part) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var (u, s, vh) = Linalg.SvdLowRank(x, 2);
        return part == 1 ? s : part == 0 ? Engine.TensorMultiply(u, u) : Engine.TensorMultiply(vh, vh);
    }

    private static Tensor<T> Real<T>(Tensor<T> pairs, int part)
    {
        int[] shape = pairs.Shape.ToArray(), start = new int[shape.Length], length = (int[])shape.Clone();
        start[shape.Length - 1] = part;
        length[shape.Length - 1] = 1;
        return Engine.Reshape(Engine.TensorSlice(pairs, start, length), shape.Take(shape.Length - 1).ToArray());
    }

    // Sum of re³ + 0.7 re im² + im⁴, which does not depend on the order.
    private static Tensor<T> OfEigenvalues<T>(Tensor<T> values) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        Tensor<T> re = Real(values, 0), im = Real(values, 1), im2 = Engine.TensorMultiply(im, im);
        var seven = (T)Convert.ChangeType(0.7, typeof(T), CultureInfo.InvariantCulture);
        var sum = Engine.TensorAdd(
            Engine.TensorMultiply(re, Engine.TensorAdd(Engine.TensorMultiply(re, re), Engine.TensorMultiplyScalar(im2, seven))),
            Engine.TensorMultiply(im2, im2));
        return Engine.Reshape(Engine.ReduceSum(sum, new[] { sum.Rank - 1 }, false), new[] { sum.Length / sum.Shape[sum.Rank - 1] });
    }

    // Sum over the vectors of |v|² re, which does not depend on their order and phase.
    private static Tensor<T> OfEigenvectors<T>(Tensor<T> x) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var (values, vectors) = Linalg.Eig(x);
        Tensor<T> re = Real(vectors, 0), im = Real(vectors, 1);
        var squares = Engine.TensorAdd(Engine.TensorMultiply(re, re), Engine.TensorMultiply(im, im));
        int[] shape = x.Shape.ToArray();
        shape[shape.Length - 2] = 1;
        var factors = Engine.TensorBroadcastTo(Engine.Reshape(Real(values, 0), shape), x.Shape.ToArray());
        return Engine.ReduceSum(Engine.TensorMultiply(squares, factors), new[] { x.Rank - 1 }, false);
    }

    private static object Order(string text) => text switch
    {
        "inf" => double.PositiveInfinity,
        "-inf" => double.NegativeInfinity,
        "fro" or "nuc" => text,
        _ => double.Parse(text, CultureInfo.InvariantCulture),
    };

    private static int[] Dimensions(string text)
        => text.Split(',').Select(d => int.Parse(d, CultureInfo.InvariantCulture)).ToArray();

    private static Tensor<double> Matrix(int rows, int columns, params double[] data) => ToTensor(new[] { rows, columns }, data, v => v);

    private static Tensor<T> ToTensor<T>(int[] shape, double[] data, Func<double, T> convert) where T : unmanaged
        => new(data.Select(convert).ToArray(), (int[])shape.Clone());

    private static double[] ToDoubles<T>(Tensor<T> tensor)
        => tensor.ReadFlattened().ToArray().Select(v => Convert.ToDouble(v, CultureInfo.InvariantCulture)).ToArray();

    // Relative to the largest expected entry.
    private static void AssertClose(double[] expected, double[] actual, double tolerance, string name)
    {
        Assert.Equal(expected.Length, actual.Length);
        double scale = Math.Max(1e-3, expected.Select(Math.Abs).DefaultIfEmpty().Max());
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * scale, $"{name} [{i}]: expected {expected[i]:R}, actual {actual[i]:R}");
    }
}
