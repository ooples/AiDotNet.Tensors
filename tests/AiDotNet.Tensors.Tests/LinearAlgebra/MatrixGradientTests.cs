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
            _ => throw new ArgumentException(name),
        };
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
