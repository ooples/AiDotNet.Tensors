using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>
/// <see cref="Linalg.QR"/> against NumPy (LAPACK) and its gradient against PyTorch and central differences. The
/// reference values come from tools/reference-data/generate_qr_reference.py.
/// </summary>
public class QrReferenceTests
{
    public static IEnumerable<object[]> FactorCases => QrReferenceData.Factors.Keys.Select(name => new object[] { name });

    public static IEnumerable<object[]> GradientCases => QrReferenceData.Gradients.Keys.Select(name => new object[] { name });

    [Theory]
    [MemberData(nameof(FactorCases))]
    public void Factors_MatchLapack_Double(string name)
    {
        var (a, q, r) = QrReferenceData.Factors[name];
        var (actualQ, actualR) = Linalg.QR(ToTensor(a, x => x));
        AssertClose(q, actualQ, x => x, 1e-13);
        AssertClose(r, actualR, x => x, 1e-13);
        AssertClose(r, Linalg.QR(ToTensor(a, x => x), "r").R, x => x, 1e-13);
    }

    [Theory]
    [MemberData(nameof(FactorCases))]
    public void Factors_MatchLapack_Float(string name)
    {
        // 1e-200 and 1e200 are not floats; the same matrices at 1e-30 and 1e30 are, and their squares are not.
        double scale = name == "TinyEntries" ? 1e170 : name == "HugeEntries" ? 1e-170 : 1.0;
        var (a, q, r) = QrReferenceData.Factors[name];
        var (actualQ, actualR) = Linalg.QR(ToTensor(a, x => (float)(x * scale)));
        AssertClose(q, actualQ, x => x, 1e-6);
        AssertClose(r, actualR, x => x / scale, 1e-6);
    }

    [Theory]
    [InlineData("Tall")]
    [InlineData("Square")]
    [InlineData("Wide")]
    [InlineData("Identity")]
    [InlineData("UpperTriangular")]
    [InlineData("ZeroLeadingEntry")]
    [InlineData("ZeroFirstColumn")]
    [InlineData("OneByOne")]
    public void Factors_MatchLapack_Decimal(string name)
    {
        var (a, q, r) = QrReferenceData.Factors[name];
        var (actualQ, actualR) = Linalg.QR(ToTensor(a, x => (decimal)x));
        AssertClose(q, actualQ, x => (double)x, 1e-13);
        AssertClose(r, actualR, x => (double)x, 1e-13);
    }

    [Fact]
    public void BadlyScaledRows_GiveOrthogonalFactorsOfTheInput()
    {
        // Q's digits depend on rounding here (LAPACK's own are off by 2e-8), so only its defining properties are tested.
        double[] rowScale = { 1e-9, 1.0, 1e9, 1e-3, 1e3 };
        var a = (double[,])QrReferenceData.Factors["Tall"].A.Clone();
        for (int i = 0; i < 5; i++)
            for (int j = 0; j < 3; j++) a[i, j] *= rowScale[i];
        var (q, r) = Linalg.QR(ToTensor(a, x => x));
        double[] qD = q.GetDataArray(), rD = r.GetDataArray();
        for (int j = 0; j < 3; j++)
        {
            double largest = Enumerable.Range(0, 5).Max(row => Math.Abs(a[row, j]));
            for (int i = 0; i < 5; i++)
            {
                double product = 0;
                for (int k = 0; k < 3; k++) product += qD[i * 3 + k] * rD[k * 3 + j];
                Assert.True(Math.Abs(product - a[i, j]) <= 1e-14 * largest, $"QR differs from A at [{i}, {j}]");
            }

            for (int other = 0; other < 3; other++)
            {
                double dot = 0;
                for (int row = 0; row < 5; row++) dot += qD[row * 3 + j] * qD[row * 3 + other];
                Assert.Equal(j == other ? 1.0 : 0.0, dot, 13);
            }
        }
    }

    [Fact]
    public void Complete_ExtendsTheReducedFactors()
    {
        var (a, q, r) = QrReferenceData.Factors["Tall"];
        var (actualQ, actualR) = Linalg.QR(ToTensor(a, x => x), "complete");
        double[] full = actualQ.GetDataArray(), upper = actualR.GetDataArray();
        for (int i = 0; i < 5; i++)
            for (int j = 0; j < 5; j++)
            {
                double dot = 0;
                for (int row = 0; row < 5; row++) dot += full[row * 5 + i] * full[row * 5 + j];
                Assert.Equal(i == j ? 1.0 : 0.0, dot, 12);
                if (j < 3) Assert.Equal(q[i, j], full[i * 5 + j], 12);
                if (j < 3) Assert.Equal(i < 3 ? r[i, j] : 0.0, upper[i * 3 + j], 12);
            }
    }

    [Theory]
    [MemberData(nameof(GradientCases))]
    public void Gradient_MatchesTorch(string name)
    {
        var (a, wq, wr, fromQ, fromR) = QrReferenceData.Gradients[name];
        AssertClose(fromQ, Gradient(ToTensor(a, x => x), wq, null), x => x, 1e-11);
        AssertClose(fromR, Gradient(ToTensor(a, x => x), null, wr), x => x, 1e-11);
        AssertClose(fromR, Gradient(ToTensor(a, x => x), null, wr, "r"), x => x, 1e-11);
        AssertClose(Sum(fromQ, fromR), Gradient(ToTensor(a, x => x), wq, wr), x => x, 1e-11);
        AssertClose(Sum(fromQ, fromR), Gradient(ToTensor(a, x => (float)x), wq, wr), x => x, 1e-4);
    }

    [Theory]
    [MemberData(nameof(GradientCases))]
    public void Gradient_MatchesCentralDifferences(string name)
    {
        var (a, wq, wr, _, _) = QrReferenceData.Gradients[name];
        const double Step = 1e-6;
        var expected = new double[a.GetLength(0), a.GetLength(1)];
        for (int i = 0; i < a.GetLength(0); i++)
            for (int j = 0; j < a.GetLength(1); j++)
            {
                var shifted = (double[,])a.Clone();
                shifted[i, j] = a[i, j] + Step;
                double above = Loss(shifted, wq, wr);
                shifted[i, j] = a[i, j] - Step;
                expected[i, j] = (above - Loss(shifted, wq, wr)) / (2 * Step);
            }

        AssertClose(expected, Gradient(ToTensor(a, x => x), wq, wr), x => x, 1e-7);
    }

    [Fact]
    public void Gradient_OfABatch_IsThatOfEachMatrix()
    {
        var (a, wq, wr, fromQ, fromR) = QrReferenceData.Gradients["Tall"];
        var single = ToTensor(a, x => x).GetDataArray();
        var batch = new Tensor<double>(new[] { 2, 5, 3 });
        for (int i = 0; i < 15; i++)
        {
            batch.GetDataArray()[i] = single[i];
            batch.GetDataArray()[15 + i] = 2.0 * single[i];
        }

        double[] actual = Gradient(batch, wq, wr).GetDataArray();
        for (int i = 0; i < 15; i++)
        {
            // Q(2A) = Q(A) and R(2A) = 2 R(A), so their gradients are divided by 2 and unchanged.
            double q = fromQ[i / 3, i % 3], r = fromR[i / 3, i % 3];
            Assert.Equal(q + r, actual[i], 10);
            Assert.Equal(q / 2 + r, actual[15 + i], 10);
        }
    }

    [Fact]
    public void Gradient_ThrowsWhereNoneExists()
    {
        var dependent = new double[,] { { 0, 1 }, { 0, 2 }, { 0, 3 } };
        var ones = new double[,] { { 1, 1 }, { 1, 1 }, { 1, 1 } };
        var corner = new double[5, 5];
        corner[4, 4] = 1;
        Assert.Throws<InvalidOperationException>(() => Gradient(ToTensor(dependent, x => x), ones, null));
        Assert.Throws<InvalidOperationException>(
            () => Gradient(ToTensor(dependent, x => x), null, new double[,] { { 1, 1 }, { 1, 1 } }));
        Assert.Throws<NotSupportedException>(
            () => Gradient(ToTensor(QrReferenceData.Gradients["Tall"].A, x => x), corner, null, "complete"));
    }

    [Theory]
    [InlineData("reduced", false)]
    [InlineData("reduced", true)]
    [InlineData("complete", false)]
    [InlineData("complete", true)]
    public void ConstantInput_WithoutAGradient_LeavesOtherGradientsAlone(string mode, bool nameSources)
    {
        var dependent = ToTensor(new double[,] { { 0, 1 }, { 0, 2 }, { 0, 3 } }, x => x);
        double[] expected = Linalg.QR(dependent, mode).R.ReadFlattened().ToArray();
        var engine = AiDotNetEngine.Current;
        using var tape = new GradientTape<double>();
        var r = Linalg.QR(dependent, mode).R;
        var weight = Tensor<double>.CreateDefault(r.Shape.ToArray(), 1.5);
        if (!nameSources) engine.RegisterPersistentTensor(weight, PersistentTensorRole.Weights);
        var loss = engine.ReduceSum(engine.TensorMultiply(weight, r), null);
        var gradients = tape.ComputeGradients(loss, nameSources ? new[] { weight } : null);
        Assert.Equal(expected, gradients[weight].ReadFlattened().ToArray());
    }

    private static double Loss(double[,] a, double[,] wq, double[,] wr)
    {
        var (q, r) = Linalg.QR(ToTensor(a, x => x));
        double sum = 0;
        for (int i = 0; i < wq.Length; i++) sum += wq[i / wq.GetLength(1), i % wq.GetLength(1)] * q.GetDataArray()[i];
        for (int i = 0; i < wr.Length; i++) sum += wr[i / wr.GetLength(1), i % wr.GetLength(1)] * r.GetDataArray()[i];
        return sum;
    }

    private static Tensor<T> Gradient<T>(Tensor<T> a, double[,]? wq, double[,]? wr, string mode = "reduced")
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        using var tape = new GradientTape<T>();
        var (q, r) = Linalg.QR(a, mode);
        Tensor<T>? loss = null;
        if (wq is not null) loss = engine.ReduceSum(engine.TensorMultiply(q, Weights(wq, q)));
        if (wr is not null)
        {
            var part = engine.ReduceSum(engine.TensorMultiply(r, Weights(wr, r)));
            loss = loss is null ? part : engine.TensorAdd(loss, part);
        }

        Assert.NotNull(loss);
        return tape.ComputeGradients(loss ?? a, new[] { a })[a];
    }

    /// <summary>The weights, repeated for every matrix of the batch.</summary>
    private static Tensor<T> Weights<T>(double[,] weights, Tensor<T> like)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var result = new Tensor<T>(like.Shape.ToArray());
        T[] data = result.GetDataArray();
        int columns = weights.GetLength(1);
        for (int i = 0; i < result.Length; i++)
        {
            int entry = i % weights.Length;
            data[i] = (T)Convert.ChangeType(weights[entry / columns, entry % columns], typeof(T));
        }

        return result;
    }

    private static Tensor<T> ToTensor<T>(double[,] a, Func<double, T> convert)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        int m = a.GetLength(0), n = a.GetLength(1);
        var result = new Tensor<T>(new[] { m, n });
        T[] data = result.GetDataArray();
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) data[i * n + j] = convert(a[i, j]);
        return result;
    }

    private static double[,] Sum(double[,] a, double[,] b)
    {
        var sum = (double[,])a.Clone();
        for (int i = 0; i < a.GetLength(0); i++)
            for (int j = 0; j < a.GetLength(1); j++) sum[i, j] += b[i, j];
        return sum;
    }

    /// <summary>Every entry within <paramref name="tolerance"/> of the reference, relative to the largest entry.</summary>
    private static void AssertClose<T>(double[,] expected, Tensor<T> actual, Func<T, double> toDouble, double tolerance)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        Assert.Equal(new[] { expected.GetLength(0), expected.GetLength(1) }, actual.Shape.ToArray());
        double largest = expected.Cast<double>().Max(Math.Abs);
        T[] data = actual.GetDataArray();
        for (int i = 0; i < data.Length; i++)
        {
            double wanted = expected[i / expected.GetLength(1), i % expected.GetLength(1)];
            double got = toDouble(data[i]);
            Assert.True(Math.Abs(got - wanted) <= tolerance * largest, $"entry {i}: expected {wanted:R}, got {got:R}");
        }
    }
}
