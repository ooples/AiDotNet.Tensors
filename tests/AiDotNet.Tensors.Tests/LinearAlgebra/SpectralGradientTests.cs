using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>
/// The gradients of <see cref="Linalg.Eigh"/>, <see cref="Linalg.Eigvalsh"/>, <see cref="Linalg.SvdVals{T}(Tensor{T})"/> and
/// Linalg.Svd against PyTorch and central differences, and the errors where the vectors have none. The reference values
/// come from tools/reference-data/generate_spectral_gradient_reference.py.
/// </summary>
public class SpectralGradientTests
{
    private static IEngine Engine => AiDotNetEngine.Current;

    public static IEnumerable<object[]> EighCases => SpectralGradientData.Eigh.Keys.Select(name => new object[] { name });

    public static IEnumerable<object[]> SvdCases
        => from name in SpectralGradientData.Svd.Keys
           from method in new[] { SvdMethod.Auto, SvdMethod.Jacobi, SvdMethod.DivideAndConquer }
           select new object[] { name, method };

    [Theory]
    [MemberData(nameof(EighCases))]
    public void Eigh_MatchesPyTorch(string name)
    {
        var (a, w, values, vectors, both) = SpectralGradientData.Eigh[name];
        int n = a.GetLength(0);
        var first = Block(w, 1, n)[0];
        foreach (bool upper in new[] { false, true })
        {
            AssertClose(values, Gradient(a, x => Weighted(first, Linalg.Eigh(x, upper).Eigenvalues)), 1e-12);
            AssertClose(values, Gradient(a, x => Weighted(first, Linalg.Eigvalsh(x, upper))), 1e-12);
            AssertClose(vectors, Gradient(a, x => Weighted(w, Squared(Linalg.Eigh(x, upper).Eigenvectors))), 1e-9);
            AssertClose(both, Gradient(a, x => Weighted(w, SquareOfInput(x, upper))), 1e-9);
        }
    }

    [Theory]
    [MemberData(nameof(EighCases))]
    public void Eigh_InFloat_MatchesPyTorch(string name)
    {
        var (a, w, values, vectors, _) = SpectralGradientData.Eigh[name];
        var x = ToTensor(a, v => (float)v);
        if (name == "CloseValues")
        {
            // Equal in float, so the vectors have no gradient.
            var error = Assert.Throws<InvalidOperationException>(() => FloatGradient(x, t => Linalg.Eigh(t).Eigenvectors, w, true));
            Assert.Contains("equal up to rounding", error.Message, StringComparison.Ordinal);
            return;
        }

        AssertClose(values, FloatGradient(x, t => Linalg.Eigh(t).Eigenvalues, Block(w, 1, a.GetLength(0)), false), 1e-5);
        AssertClose(vectors, FloatGradient(x, t => Linalg.Eigh(t).Eigenvectors, w, true), 1e-4);
    }

    [Theory]
    [MemberData(nameof(SvdCases))]
    public void Svd_MatchesPyTorch(string name, SvdMethod method)
    {
        var (a, w, s, u, vh, both) = SpectralGradientData.Svd[name];
        int m = a.GetLength(0), n = a.GetLength(1), k = Math.Min(m, n);
        var ws = Block(w, 1, k)[0];
        // A singular value has a kink where it is zero, so its gradient there depends on the signs of the computed vectors.
        bool kink = name == "SquareSingular";
        if (!kink) AssertClose(s, Gradient(a, x => Weighted(ws, Linalg.SvdVals(x, method))), 1e-12);
        foreach (bool full in new[] { false, true })
        {
            if (!kink) AssertClose(s, Gradient(a, x => Weighted(ws, Linalg.Svd(x, method, full).S)), 1e-12);
            // The added vectors of the full factors get a gradient of zero.
            AssertClose(u, Gradient(a, x => Weighted(Block(w, m, k).Matrix, Squared(Leading(Linalg.Svd(x, method, full).U, m, k)))), 1e-10);
            AssertClose(vh, Gradient(a, x => Weighted(Block(w, k, n).Matrix, Squared(Leading(Linalg.Svd(x, method, full).Vh, k, n)))), 1e-10);
        }

        // The signs of the two vectors of a singular value that is zero are independent, so U Vh is no function of A then.
        if (kink) return;
        AssertClose(both, Gradient(a, x =>
        {
            var factors = Linalg.Svd(x, method, false);
            return Weighted(Block(w, m, n).Matrix, Engine.TensorMatMul(factors.U, factors.Vh));
        }), 1e-10);
    }

    [Fact]
    public void SvdVals_InFloat_MatchesPyTorch()
    {
        var (a, w, s, u, _, _) = SpectralGradientData.Svd["Tall"];
        var x = ToTensor(a, v => (float)v);
        AssertClose(s, FloatGradient(x, t => Linalg.SvdVals(t), Block(w, 1, 3), false), 1e-5);
        AssertClose(u, FloatGradient(x, t => Linalg.Svd(t, false).U, Block(w, 5, 3).Matrix, true), 1e-4);
    }

    [Fact]
    public void Batch_GetsTheGradientOfEachMatrix()
    {
        var (a, w, s, u, vh, _) = SpectralGradientData.Svd["Wide"];
        var single = ToTensor(a, v => v).GetDataArray();
        var batch = new Tensor<double>(new[] { 2, 3, 5 });
        for (int i = 0; i < 15; i++)
        {
            batch.GetDataArray()[i] = single[i];
            batch.GetDataArray()[15 + i] = 2.0 * single[i];
        }

        Tensor<double> Twice(double[,] weights)
        {
            var t = ToTensor(weights, v => v);
            return Engine.TensorBroadcastTo(Engine.Reshape(t, new[] { 1, t.Shape[0], t.Shape[1] }), new[] { 2, t.Shape[0], t.Shape[1] });
        }

        double[] fromU = Gradient(batch, x => Sum(Engine.TensorMultiply(Twice(Block(w, 3, 3).Matrix), Squared(Linalg.Svd(x, false).U))));
        double[] fromVh = Gradient(batch, x => Sum(Engine.TensorMultiply(Twice(Block(w, 3, 5).Matrix), Squared(Linalg.Svd(x, false).Vh))));
        double[] fromS = Gradient(batch, x => Sum(Engine.TensorMultiply(Engine.Reshape(Twice(Block(w, 1, 3)), new[] { 2, 3 }), Linalg.SvdVals(x))));
        for (int i = 0; i < 15; i++)
        {
            // The vectors of 2A are those of A, so their gradients are halved; the values double, so theirs stay.
            Assert.Equal(u[i / 5, i % 5], fromU[i], 10);
            Assert.Equal(u[i / 5, i % 5] / 2, fromU[15 + i], 10);
            Assert.Equal(vh[i / 5, i % 5], fromVh[i], 10);
            Assert.Equal(vh[i / 5, i % 5] / 2, fromVh[15 + i], 10);
            Assert.Equal(s[i / 5, i % 5], fromS[i], 10);
            Assert.Equal(s[i / 5, i % 5], fromS[15 + i], 10);
        }
    }

    [Theory]
    [InlineData(70, 70)]
    [InlineData(90, 66)]
    [InlineData(66, 90)]
    public void LargerMatrix_MatchesCentralDifferences(int m, int n)
    {
        var random = new Random(7);
        double[,] Fill(int rows, int columns)
        {
            var filled = new double[rows, columns];
            for (int i = 0; i < rows; i++)
                for (int j = 0; j < columns; j++) filled[i, j] = random.NextDouble() - 0.5;
            return filled;
        }

        // A few leading vectors, which are well separated by the added diagonal.
        var a = Fill(m, n);
        for (int i = 0; i < Math.Min(m, n); i++) a[i, i] += 20.0 + i;
        var direction = Fill(m, n);
        var weights = Fill(Math.Max(m, n), Math.Max(m, n));
        Tensor<double> Loss(Tensor<double> x)
        {
            var (u, s, vh) = Linalg.Svd(x, false);
            var sum = Engine.TensorAdd(
                Weighted(Block(weights, m, Math.Min(m, n)).Matrix, Squared(u)), Weighted(Block(weights, Math.Min(m, n), n).Matrix, Squared(vh)));
            return Engine.TensorAdd(sum, Weighted(Block(weights, 1, Math.Min(m, n))[0], s));
        }

        double[] gradient = Gradient(ToTensor(a, v => v), Loss);
        double actual = 0;
        for (int i = 0; i < gradient.Length; i++) actual += gradient[i] * direction[i / n, i % n];
        const double Step = 1e-4;
        double[,] Moved(double by)
        {
            var moved = (double[,])a.Clone();
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++) moved[i, j] += by * direction[i, j];
            return moved;
        }

        double Value(double by) => Loss(ToTensor(Moved(by), v => v)).ReadFlattened().ToArray()[0];
        double expected = (8 * (Value(Step) - Value(-Step)) - (Value(2 * Step) - Value(-2 * Step))) / (12 * Step);
        Assert.InRange(actual - expected, -1e-7 * Math.Max(1, Math.Abs(expected)), 1e-7 * Math.Max(1, Math.Abs(expected)));
    }

    [Fact]
    public void EqualValues_HaveAGradientButTheirVectorsDoNot()
    {
        var identity = new double[,] { { 2, 0, 0 }, { 0, 2, 0 }, { 0, 0, 5 } };
        var ones = new double[] { 1, 1, 1 };
        var trace = new double[,] { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } };
        AssertClose(trace, Gradient(identity, x => Weighted(ones, Linalg.Eigh(x).Eigenvalues)), 1e-14);
        AssertClose(trace, Gradient(identity, x => Weighted(ones, Linalg.SvdVals(x))), 1e-14);
        AssertClose(trace, Gradient(identity, x => Weighted(ones, Linalg.Svd(x).S)), 1e-14);

        var error = Assert.Throws<InvalidOperationException>(() => Gradient(identity, x => Weighted(identity, Linalg.Eigh(x).Eigenvectors)));
        Assert.Contains("Linalg.Eigh does not exist for matrix 0", error.Message, StringComparison.Ordinal);
        Assert.Contains("eigenvalues 0 and 1", error.Message, StringComparison.Ordinal);
        error = Assert.Throws<InvalidOperationException>(() => Gradient(identity, x => Weighted(identity, Linalg.Svd(x).U)));
        Assert.Contains("singular values 1 and 2", error.Message, StringComparison.Ordinal);
        Assert.Throws<InvalidOperationException>(() => Gradient(identity, x => Weighted(identity, Linalg.Svd(x).Vh)));
    }

    [Theory]
    [InlineData(3)]
    [InlineData(20)]
    [InlineData(100)]
    public void ComputedEqualValues_AreRecognised(int n)
    {
        // Q diag(1, 1, 2, ..., n - 1) Q^T, whose two equal values differ by rounding once computed.
        var random = new Random(n);
        var noise = new Tensor<double>(new[] { n, n });
        for (int i = 0; i < n * n; i++) noise.GetDataArray()[i] = random.NextDouble() - 0.5;
        var q = Linalg.QR(noise).Q;
        var scaled = new Tensor<double>(new[] { n, n });
        for (int i = 0; i < n * n; i++) scaled.GetDataArray()[i] = q.GetDataArray()[i] * Math.Max(1, i % n);
        var a = Engine.TensorMatMul(scaled, Engine.TensorTranspose(q));
        Assert.Throws<InvalidOperationException>(() => Gradient(a, x => Sum(Squared(Linalg.Eigh(x).Eigenvectors))));
        Assert.Throws<InvalidOperationException>(() => Gradient(a, x => Sum(Squared(Linalg.Svd(x).U))));
        Assert.Throws<InvalidOperationException>(() => Gradient(a, x => Sum(Squared(Linalg.Svd(x, SvdMethod.Jacobi).Vh))));
    }

    [Fact]
    public void UndeterminedVectors_Throw()
    {
        var tall = SpectralGradientData.Svd["Tall"].A;
        var wide = SpectralGradientData.Svd["Wide"].A;
        var error = Assert.Throws<InvalidOperationException>(() => Gradient(tall, x => Sum(Squared(Linalg.Svd(x).U))));
        Assert.Contains("column 3 of U", error.Message, StringComparison.Ordinal);
        error = Assert.Throws<InvalidOperationException>(() => Gradient(wide, x => Sum(Squared(Linalg.Svd(x).Vh))));
        Assert.Contains("row 3 of Vh", error.Message, StringComparison.Ordinal);

        // Rank one: the second vector on the long side belongs to a singular value of zero.
        var deficient = new double[,] { { 1, 2 }, { 2, 4 }, { 3, 6 } };
        error = Assert.Throws<InvalidOperationException>(() => Gradient(deficient, x => Sum(Squared(Linalg.Svd(x, false).U))));
        Assert.Contains("singular value 1 is zero", error.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ConstantInputWithEqualValues_LeavesOtherGradientsAlone(bool nameSources)
    {
        var constant = ToTensor(new double[,] { { 2, 0 }, { 0, 2 } }, v => v);
        double[] expected = Linalg.Eigh(constant).Eigenvectors.ReadFlattened().ToArray();
        using var tape = new GradientTape<double>();
        var weight = Tensor<double>.CreateDefault(new[] { 2, 2 }, 1.5);
        if (!nameSources) Engine.RegisterPersistentTensor(weight, PersistentTensorRole.Weights);
        var loss = Sum(Engine.TensorMultiply(weight, Linalg.Eigh(constant).Eigenvectors));
        var gradients = tape.ComputeGradients(loss, nameSources ? new[] { weight } : null);
        Assert.Equal(expected, gradients[weight].ReadFlattened().ToArray());
    }

    private static Tensor<double> SquareOfInput(Tensor<double> x, bool upper)
    {
        var (w, v) = Linalg.Eigh(x, upper);
        var scaled = Engine.TensorMultiply(v, Engine.TensorBroadcastTo(Engine.Reshape(Squared(w), new[] { 1, w.Length }), v.Shape.ToArray()));
        return Engine.TensorMatMul(scaled, Engine.TensorTranspose(v));
    }

    private static Tensor<double> Squared(Tensor<double> x) => Engine.TensorMultiply(x, x);

    private static Tensor<double> Sum(Tensor<double> x) => Engine.ReduceSum(x);

    private static Tensor<double> Leading(Tensor<double> x, int rows, int columns)
        => Engine.TensorSlice(x, new[] { 0, 0 }, new[] { rows, columns });

    private static Tensor<double> Weighted(double[,] weights, Tensor<double> x) => Sum(Engine.TensorMultiply(ToTensor(weights, v => v), x));

    private static Tensor<double> Weighted(double[] weights, Tensor<double> x)
        => Sum(Engine.TensorMultiply(new Tensor<double>(weights, new[] { weights.Length }), x));

    private static LeadingBlock Block(double[,] a, int rows, int columns) => new(a, rows, columns);

    private sealed class LeadingBlock
    {
        internal LeadingBlock(double[,] a, int rows, int columns)
        {
            Matrix = new double[rows, columns];
            for (int i = 0; i < rows; i++)
                for (int j = 0; j < columns; j++) Matrix[i, j] = a[i, j];
        }

        internal double[,] Matrix { get; }

        internal double[] this[int row] => Enumerable.Range(0, Matrix.GetLength(1)).Select(j => Matrix[row, j]).ToArray();

        public static implicit operator double[,](LeadingBlock block) => block.Matrix;
    }

    private static double[] Gradient(double[,] a, Func<Tensor<double>, Tensor<double>> loss) => Gradient(ToTensor(a, v => v), loss);

    private static double[] Gradient(Tensor<double> a, Func<Tensor<double>, Tensor<double>> loss)
    {
        using var tape = new GradientTape<double>();
        return tape.ComputeGradients(loss(a), new[] { a })[a].ReadFlattened().ToArray();
    }

    private static double[] FloatGradient(Tensor<float> a, Func<Tensor<float>, Tensor<float>> call, double[,] weights, bool squared)
    {
        using var tape = new GradientTape<float>();
        var result = call(a);
        if (squared) result = Engine.TensorMultiply(result, result);
        var w = Engine.Reshape(ToTensor(weights, v => (float)v), result.Shape.ToArray());
        var gradient = tape.ComputeGradients(Engine.ReduceSum(Engine.TensorMultiply(w, result)), new[] { a })[a];
        return gradient.ReadFlattened().ToArray().Select(v => (double)v).ToArray();
    }

    private static Tensor<T> ToTensor<T>(double[,] a, Func<double, T> convert) where T : unmanaged
        => new(a.Cast<double>().Select(convert).ToArray(), new[] { a.GetLength(0), a.GetLength(1) });

    private static void AssertClose(double[,] expected, double[] actual, double tolerance)
    {
        double[] flat = expected.Cast<double>().ToArray();
        double limit = tolerance * Math.Max(1.0, flat.Max(v => Math.Abs(v)));
        Assert.Equal(flat.Length, actual.Length);
        for (int i = 0; i < flat.Length; i++) Assert.InRange(actual[i], flat[i] - limit, flat[i] + limit);
    }
}
