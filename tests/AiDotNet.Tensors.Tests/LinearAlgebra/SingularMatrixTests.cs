using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>
/// Singular systems throw, as in numpy.linalg and torch.linalg; SolveEx and InvEx report them, and the rest of the batch
/// keeps its results and gradients.
/// </summary>
public class SingularMatrixTests
{
    private static IEngine Engine => AiDotNetEngine.Current;

    // Each takes another way through Solve: LU, the two triangular solves and Cholesky.
    private static readonly double[][] Singular =
    {
        new double[] { 1, 2, 3, 2, 4, 6, 1, 0, 5 },
        new double[] { 1, 2, 3, 0, 0, 4, 0, 0, 5 },
        new double[] { 1, 0, 0, 2, 3, 0, 4, 5, 0 },
        new double[] { 1, 1, 0, 1, 1, 0, 0, 0, 2 },
        new double[] { 0, 0, 0, 0, 0, 0, 0, 0, 0 },
        new double[] { 0, 1, 0, 1, 0, 0, 0, 0, 0 },
    };

    private static readonly double[] Regular = { 2, 1, 0, 1, 3, 1, 0, 1, 4 };

    public static IEnumerable<object[]> Indices => Enumerable.Range(0, Singular.Length).Select(i => new object[] { i });

    [Theory]
    [MemberData(nameof(Indices))]
    public void EverySolver_Throws(int index)
    {
        CheckAll(index, v => v);
        CheckAll(index, v => (float)v);
        CheckAll(index, v => (decimal)v);
        CheckAll(index, v => (Half)v);
    }

    private static void CheckAll<T>(int index, Func<double, T> convert) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        Tensor<T> Make(double[] data, params int[] shape) => new(data.Select(convert).ToArray(), shape);
        var a = Make(Singular[index], 3, 3);
        double[] ones = Enumerable.Repeat(1.0, 27).ToArray();
        void Throws(string method, Action call) => Assert.StartsWith(method + ": the matrix is singular", Assert.Throws<ArgumentException>(call).Message, StringComparison.Ordinal);
        Throws("Linalg.Solve", () => Linalg.Solve(a, Make(ones.Take(3).ToArray(), 3)));
        Throws("Linalg.Solve", () => Linalg.Solve(a, Make(ones.Take(6).ToArray(), 3, 2)));
        Throws("Linalg.Inv", () => Linalg.Inv(a));
        if (typeof(T) == typeof(double) || typeof(T) == typeof(float))
        {
            Throws("Linalg.MatrixPower", () => Linalg.MatrixPower(a, -2));
            Throws("Linalg.TensorInv", () => Linalg.TensorInv(a, 1));
            Throws("Linalg.TensorSolve", () => Linalg.TensorSolve(a, Make(ones.Take(3).ToArray(), 3)));
        }

        var batch = Make(Regular.Concat(Singular[index]).Concat(Regular).ToArray(), 3, 3, 3);
        var error = Assert.Throws<ArgumentException>(() => Linalg.Solve(batch, Make(ones.Take(9).ToArray(), 3, 3)));
        Assert.Contains("matrix 1 of the batch is singular", error.Message, StringComparison.Ordinal);
        Assert.Contains("matrix 1 of the batch is singular", Assert.Throws<ArgumentException>(() => Linalg.Inv(batch)).Message, StringComparison.Ordinal);

        int[] info = Linalg.SolveEx(batch, Make(ones.Take(9).ToArray(), 3, 3)).Info.GetDataArray();
        Assert.Equal(new[] { true, false, true }, info.Select(i => i == 0));
        Assert.Equal(info, Linalg.InvEx(batch).Info.GetDataArray());
    }

    [Fact]
    public void OneByOne_AndEmpty()
    {
        Assert.Throws<ArgumentException>(() => Linalg.Inv(Matrix(1, 1, 0)));
        Assert.Throws<ArgumentException>(() => Linalg.Inv(Matrix(1, 1, -0.0)));
        Assert.Equal(new[] { 0.5 }, Linalg.Inv(Matrix(1, 1, 2)).GetDataArray());
        Assert.Equal(0, Linalg.Inv(new Tensor<double>(new[] { 0, 0 })).Length);
        Assert.Equal(0, Linalg.Inv(new Tensor<double>(new[] { 0, 2, 2 })).Length);
    }

    [Fact]
    public void NaN_IsNotReportedAsSingular()
    {
        // As NumPy and PyTorch: the result is NaN like the input.
        Assert.All(Linalg.Inv(Matrix(2, 2, double.NaN, 1, 2, 3)).GetDataArray(), v => Assert.True(double.IsNaN(v)));
    }

    [Fact]
    public void BadlyScaledMatrix_IsNotSingular()
    {
        double[] inverse = Linalg.Inv(Matrix(2, 2, 1e-200, 0, 0, 1e200)).GetDataArray();
        Assert.Equal(new[] { 1e200, 0, 0, 1e-200 }, inverse);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ReportedMatrices_LeaveTheGradientsOfTheOthersAlone(bool solve)
    {
        Tensor<double> Result(Tensor<double> a, Tensor<double> b) => solve ? Linalg.SolveEx(a, b).Solution : Linalg.InvEx(a).Inverse;
        var regular = new Tensor<double>(Regular.ToArray(), new[] { 1, 3, 3 });
        var batch = new Tensor<double>(Singular[0].Concat(Regular).ToArray(), new[] { 2, 3, 3 });
        var right = new Tensor<double>(Enumerable.Range(1, 18).Select(v => (double)v).ToArray(), new[] { 2, 3, 3 });
        var second = Engine.TensorSlice(right, new[] { 1, 0, 0 }, new[] { 1, 3, 3 });

        double[] expected;
        using (var tape = new GradientTape<double>())
        {
            var loss = Engine.ReduceSum(Engine.TensorMultiply(Result(regular, second), second));
            expected = tape.ComputeGradients(loss, new[] { regular })[regular].ReadFlattened().ToArray();
        }

        using (var tape = new GradientTape<double>())
        {
            var used = Engine.TensorSlice(Result(batch, right), new[] { 1, 0, 0 }, new[] { 1, 3, 3 });
            var loss = Engine.ReduceSum(Engine.TensorMultiply(used, second));
            double[] actual = tape.ComputeGradients(loss, new[] { batch })[batch].ReadFlattened().ToArray();
            Assert.All(actual.Take(9), v => Assert.Equal(0.0, v));
            for (int i = 0; i < 9; i++) Assert.Equal(expected[i], actual[9 + i], 12);
        }

        using (var tape = new GradientTape<double>())
        {
            var loss = Engine.ReduceSum(Result(batch, right));
            var error = Assert.Throws<InvalidOperationException>(() => tape.ComputeGradients(loss, new[] { batch }));
            Assert.Contains("matrix 0", error.Message, StringComparison.Ordinal);
        }
    }

    [Theory]
    [MemberData(nameof(Indices))]
    public void Det_OfASingularMatrix_HasTheCofactorsAsGradient(int index)
    {
        double[] a = Singular[index];
        double Cofactor(int i, int j)
        {
            int r1 = (i + 1) % 3, r2 = (i + 2) % 3, c1 = (j + 1) % 3, c2 = (j + 2) % 3;
            return a[r1 * 3 + c1] * a[r2 * 3 + c2] - a[r1 * 3 + c2] * a[r2 * 3 + c1];
        }

        var x = new Tensor<double>(a.Concat(Regular).ToArray(), new[] { 2, 3, 3 });
        using var tape = new GradientTape<double>();
        var loss = Engine.ReduceSum(Linalg.Det(x));
        double[] actual = tape.ComputeGradients(loss, new[] { x })[x].ReadFlattened().ToArray();
        for (int i = 0; i < 9; i++) Assert.Equal(Cofactor(i / 3, i % 3), actual[i], 12);
        a = Regular;
        for (int i = 0; i < 9; i++) Assert.Equal(Cofactor(i / 3, i % 3), actual[9 + i], 12);
    }

    [Fact]
    public void SlogDet_OfASingularMatrix_HasNoGradient()
    {
        var x = Matrix(2, 2, 1, 2, 2, 4);
        using var tape = new GradientTape<double>();
        var loss = Engine.ReduceSum(Linalg.SlogDet(x).LogAbsDet);
        var error = Assert.Throws<InvalidOperationException>(() => tape.ComputeGradients(loss, new[] { x }));
        Assert.Contains("Linalg.SlogDet", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void CompiledPlan_ThrowsWhenTheMatrixBecomesSingular()
    {
        var x = Matrix(2, 2, 2, 1, 1, 3);
        Engine.RegisterPersistentTensor(x, PersistentTensorRole.Weights);
        using var scope = GraphMode.Enable();
        Engine.ReduceSum(Linalg.Inv(x));
        using var plan = scope.CompileTraining(new[] { x });
        Assert.Equal(0.6, plan.Step().ReadFlattened().ToArray()[0], 12);
        x[0, 0] = 1;
        x[1, 1] = 1;
        Assert.Contains("singular", Assert.Throws<ArgumentException>(() => plan.Step()).Message, StringComparison.Ordinal);
    }

    private static Tensor<double> Matrix(int rows, int columns, params double[] data) => new(data, new[] { rows, columns });
}
