using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>
/// A <see cref="Linalg"/> method without a gradient used to leave everything behind it untrained without a word, and the
/// 2-norms over some dimensions used the gradient of the first norm for all of them. Now the methods throw as soon as a
/// gradient for a trained tensor reaches them, and stay usable on constants.
/// </summary>
public class LinalgMissingGradientTests
{
    private sealed record Case(string Method, Func<Tensor<double>, Tensor<double>, Tensor<double>> Call, bool Second = false);

    // x is a symmetric positive definite 4x4 matrix and y a 4x2 matrix; Second: y takes part too.
    private static readonly Case[] Cases =
    {
        new("Eigh", (x, y) => Linalg.Eigh(x).Eigenvalues),
        new("Eigh", (x, y) => Linalg.Eigh(x).Eigenvectors),
        new("Eigvalsh", (x, y) => Linalg.Eigvalsh(x)),
        new("Eig", (x, y) => Linalg.Eig(x).EigenvaluesReIm),
        new("Eig", (x, y) => Linalg.Eig(x).EigenvectorsReIm),
        new("Eigvals", (x, y) => Linalg.Eigvals(x)),
        new("QR", (x, y) => Linalg.QR(x).Q),
        new("QR", (x, y) => Linalg.QR(x).R),
        new("LU", (x, y) => Linalg.LU(x).L),
        new("LU", (x, y) => Linalg.LU(x).U),
        new("LuFactor", (x, y) => Linalg.LuFactor(x).LU),
        new("LuSolve", (x, y) => Linalg.LuSolve(x, Pivots(), y), true),
        new("LuUnpack", (x, y) => Linalg.LuUnpack(x, Pivots()).L),
        new("LuUnpack", (x, y) => Linalg.LuUnpack(x, Pivots()).U),
        new("LdlFactor", (x, y) => Linalg.LdlFactor(x).LD),
        new("LdlSolve", (x, y) => Linalg.LdlSolve(x, Pivots(), y), true),
        new("Svd", (x, y) => Linalg.Svd(x).U),
        new("Svd", (x, y) => Linalg.Svd(x).S),
        new("Svd", (x, y) => Linalg.Svd(x).Vh),
        new("SvdVals", (x, y) => Linalg.SvdVals(x)),
        new("SvdLowRank", (x, y) => Linalg.SvdLowRank(x, 2).S),
        new("Lstsq", (x, y) => Linalg.Lstsq(x, y).Solution, true),
        new("Pinv", (x, y) => Linalg.Pinv(x)),
        new("Cond", (x, y) => Linalg.Cond(x)),
        new("Norm", (x, y) => Linalg.Norm(x, "nuc")),
        new("Norm", (x, y) => Linalg.Norm(x, 1.0, new[] { 0 })),
        new("VectorNorm", (x, y) => Linalg.VectorNorm(x, 1.0)),
        new("VectorNorm", (x, y) => Linalg.VectorNorm(x, 3.0, new[] { 0 })),
        new("MatrixNorm", (x, y) => Linalg.MatrixNorm(x, 1.0)),
        new("MatrixNorm", (x, y) => Linalg.MatrixNorm(x, "nuc")),
        new("MatrixExp", (x, y) => Linalg.MatrixExp(x)),
        new("MultiDot", (x, y) => Linalg.MultiDot(new[] { x, x, y }), true),
        new("Cross", (x, y) => Linalg.Cross(Three(x), Three(x))),
        new("Vander", (x, y) => Linalg.Vander(Column(x))),
        new("HouseholderProduct", (x, y) => Linalg.HouseholderProduct(x, Constant(4))),
        new("Geqrf", (x, y) => Linalg.Geqrf(x).A),
        new("Geqrf", (x, y) => Linalg.Geqrf(x).Tau),
        new("Ormqr", (x, y) => Linalg.Ormqr(x, Constant(4), y), true),
        new("Diagonal", (x, y) => Linalg.Diagonal(x)),
        new("VecDot", (x, y) => Linalg.VecDot(x, x)),
        new("TensorInv", (x, y) => Linalg.TensorInv(AiDotNetEngine.Current.Reshape(x, new[] { 2, 2, 2, 2 }))),
        new("TensorSolve", (x, y) => Linalg.TensorSolve(x, Column(y)), true),
        new("CG", (x, y) => Linalg.CG(x, Column(y)), true),
        new("GMRES", (x, y) => Linalg.GMRES(x, Column(y)), true),
        new("BiCGSTAB", (x, y) => Linalg.BiCGSTAB(x, Column(y)), true),
    };

    // Logdet and CholeskyEx pass through Det and Cholesky; MatrixRank returns integers.
    private static readonly string[] WithGradient =
    {
        "Cholesky", "CholeskyEx", "CholeskyInverse", "Solve", "Inv", "Det", "SlogDet", "Logdet", "MatrixPower", "MatrixRank",
        "SolveEx", "SolveTriangular", "CholeskySolve", "InvEx",
    };

    public static IEnumerable<object[]> Indices => Enumerable.Range(0, Cases.Length).Select(i => new object[] { i });

    public static IEnumerable<object[]> IndicesWithTwoInputs
        => Enumerable.Range(0, Cases.Length).Where(i => Cases[i].Second).Select(i => new object[] { i });

    [Fact]
    public void EveryPublicMethod_IsCovered()
    {
        var methods = typeof(Linalg).GetMethods(BindingFlags.Public | BindingFlags.Static).Select(m => m.Name).Distinct();
        Assert.Empty(methods.Except(Cases.Select(c => c.Method)).Except(WithGradient));
    }

    [Theory]
    [MemberData(nameof(Indices))]
    public void TrainedInput_ThrowsNamingTheMethod(int index)
        => AssertThrows(index, Spd(), Constant(4, 2), (x, y) => x);

    [Theory]
    [MemberData(nameof(IndicesWithTwoInputs))]
    public void TrainedSecondInput_Throws(int index)
        => AssertThrows(index, Spd(), Constant(4, 2), (x, y) => y);

    private static void AssertThrows(
        int index, Tensor<double> x, Tensor<double> y, Func<Tensor<double>, Tensor<double>, Tensor<double>> trained)
    {
        foreach (bool nameSources in new[] { true, false })
        {
            using var tape = new GradientTape<double>();
            var engine = AiDotNetEngine.Current;
            // One step away from the trained tensor, so that its dependence has to be followed.
            var loss = Sum(Cases[index].Call(engine.TensorMultiplyScalar(x, 2.0), engine.TensorMultiplyScalar(y, 2.0)));
            var error = Assert.Throws<NotSupportedException>(
                () => tape.ComputeGradients(loss, nameSources ? new[] { trained(x, y) } : null));
            Assert.StartsWith("Linalg." + Cases[index].Method + " has no gradient", error.Message, StringComparison.Ordinal);
        }
    }

    [Theory]
    [MemberData(nameof(Indices))]
    public void ConstantInput_LeavesOtherGradientsAlone(int index)
    {
        var x = Spd();
        var y = Constant(4, 2);
        var expected = Cases[index].Call(x, y).ReadFlattened().ToArray();
        foreach (bool nameSources in new[] { true, false })
        {
            var weight = Tensor<double>.CreateDefault(Cases[index].Call(x, y).Shape.ToArray(), 1.5);
            // As a model does with its layers' weights; needed when the caller names no sources.
            if (!nameSources) AiDotNetEngine.Current.RegisterPersistentTensor(weight, PersistentTensorRole.Weights);
            using var tape = new GradientTape<double>();
            var loss = Sum(AiDotNetEngine.Current.TensorMultiply(weight, Cases[index].Call(x, y)));
            var gradients = tape.ComputeGradients(loss, nameSources ? new[] { weight } : null);
            Assert.Equal(expected, gradients[weight].ReadFlattened().ToArray());
        }
    }

    [Theory]
    [MemberData(nameof(Indices))]
    public void InsideANoGradScope_NothingThrows(int index)
    {
        var x = Spd();
        var y = Constant(4, 2);
        using var tape = new GradientTape<double>();
        Tensor<double> constant;
        using (new NoGradScope<double>()) constant = Cases[index].Call(x, y);
        var gradients = tape.ComputeGradients(Sum(AiDotNetEngine.Current.TensorAdd(constant, constant)));
        Assert.False(gradients.ContainsKey(x));
    }

    [Fact]
    public void RegisteredWeight_ThrowsWithoutNamedSources()
    {
        var x = Spd();
        AiDotNetEngine.Current.RegisterPersistentTensor(x, PersistentTensorRole.Weights);
        using var tape = new GradientTape<double>();
        var loss = Sum(Linalg.SvdVals(AiDotNetEngine.Current.TensorMultiplyScalar(x, 2.0)));
        Assert.Throws<NotSupportedException>(() => tape.ComputeGradients(loss));
    }

    [Fact]
    public void PersistentTape_KeepsTheRuleWhenItsBackwardIsCompiled()
    {
        // The same step often enough for the tape's backward compiler to take over.
        var x = Spd();
        var weight = Tensor<double>.CreateDefault(new[] { 4 }, 1.5);
        double[] expected = Linalg.SvdVals(x).ReadFlattened().ToArray();
        for (int step = 0; step < 8; step++)
        {
            using var tape = new GradientTape<double>(new GradientTapeOptions { Persistent = true });
            var loss = Sum(AiDotNetEngine.Current.TensorMultiply(weight, Linalg.SvdVals(x)));
            for (int pass = 0; pass < 4; pass++)
                Assert.Equal(expected, tape.ComputeGradients(loss, new[] { weight })[weight].ReadFlattened().ToArray());
            Assert.Throws<NotSupportedException>(() => tape.ComputeGradients(loss, new[] { x }));
        }
    }

    [Theory]
    [MemberData(nameof(Indices))]
    public void CompiledStep_ThrowsForATrainedInput_AndKeepsConstants(int index)
    {
        var x = Spd();
        var y = Constant(4, 2);
        var engine = AiDotNetEngine.Current;
        var trained = new[] { x };
        using (var scope = GraphMode.EnableTraining(trained))
        {
            Sum(Cases[index].Call(engine.TensorMultiplyScalar(x, 2.0), y));
            var error = Assert.Throws<NotSupportedException>(() => scope.CompileTraining(trained));
            Assert.StartsWith("Linalg." + Cases[index].Method + " cannot be part of a compiled", error.Message, StringComparison.Ordinal);
        }

        double[] expected = Cases[index].Call(x, y).ReadFlattened().ToArray();
        var weight = Tensor<double>.CreateDefault(Cases[index].Call(x, y).Shape.ToArray(), 1.5);
        var weights = new[] { weight };
        using (var scope = GraphMode.EnableTraining(weights))
        {
            Sum(engine.TensorMultiply(weight, Cases[index].Call(x, y)));
            using var plan = scope.CompileTraining(weights);
            plan.Step();
            Assert.Equal(expected, plan.Gradients[0].AsSpan().ToArray());
        }
    }

    [Fact]
    public void CompiledStep_ThrowsForMethodsWithAGradientToo()
    {
        // The plan would hold their first result as a constant as well.
        var x = Spd();
        var trained = new[] { x };
        foreach (var call in new Func<Tensor<double>, Tensor<double>>[]
        {
            a => Linalg.Cholesky(a), a => Linalg.CholeskyInverse(a), a => Linalg.Solve(a, Constant(4, 2)), a => Linalg.Inv(a),
            a => Linalg.Det(a), a => Linalg.SlogDet(a).LogAbsDet, a => Linalg.MatrixPower(a, 2), a => Linalg.Norm(a),
            a => Linalg.VectorNorm(a), a => Linalg.MatrixNorm(a),
        })
        {
            using var scope = GraphMode.EnableTraining(trained);
            Sum(call(AiDotNetEngine.Current.TensorMultiplyScalar(x, 2.0)));
            Assert.Throws<NotSupportedException>(() => scope.CompileTraining(trained));
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void CompiledStep_FollowsWritesThroughAViewOnlyBeforeTheRead(bool writeFirst)
    {
        var engine = AiDotNetEngine.Current;
        var weight = Tensor<double>.CreateDefault(new[] { 4, 4 }, 1.5);
        var trained = new[] { weight };
        using var scope = GraphMode.EnableTraining(trained);
        var buffer = Spd();
        var view = buffer.Reshape(4, 4);
        if (writeFirst) engine.TensorAddInPlace(buffer, weight);
        var inverse = Linalg.Inv(view);
        if (!writeFirst) engine.TensorAddInPlace(buffer, weight);
        Sum(engine.TensorMultiply(weight, inverse));
        if (writeFirst)
            Assert.Throws<NotSupportedException>(() => scope.CompileTraining(trained));
        else
        {
            using var plan = scope.CompileTraining(trained);
            Assert.NotNull(plan);
        }
    }

    [Fact]
    public void CompiledStep_AllowsAnInputOverwrittenWithTrainedValuesAfterwards()
    {
        var engine = AiDotNetEngine.Current;
        var weight = Tensor<double>.CreateDefault(new[] { 4, 4 }, 1.5);
        var trained = new[] { weight };

        // The inverse is taken before the trained values are written, so it is a constant.
        using (var scope = GraphMode.EnableTraining(trained))
        {
            var buffer = Spd();
            var inverse = Linalg.Inv(buffer);
            engine.TensorAddInPlace(buffer, weight);
            Sum(engine.TensorAdd(engine.TensorMultiply(weight, inverse), buffer));
            using var plan = scope.CompileTraining(trained);
            Assert.NotNull(plan);
        }

        // Taken after the write, it depends on the weight.
        using (var scope = GraphMode.EnableTraining(trained))
        {
            var buffer = Spd();
            engine.TensorAddInPlace(buffer, weight);
            Sum(engine.TensorMultiply(weight, Linalg.Inv(buffer)));
            Assert.Throws<NotSupportedException>(() => scope.CompileTraining(trained));
        }
    }

    [Fact]
    public void CompiledStep_AbandonsTheTraceWhenItIsRefused()
    {
        var x = Spd();
        var trained = new[] { x };
        using var scope = GraphMode.EnableTraining(trained);
        var doubled = AiDotNetEngine.Current.TensorMultiplyScalar(x, 2.0);
        Sum(Linalg.Inv(doubled));
        Assert.Throws<NotSupportedException>(() => scope.CompileTraining(trained));
        Assert.False(GraphMode.IsActive);
    }

    [Fact]
    public void RegisteredScale_CountsAsTrained()
    {
        var x = Spd();
        AiDotNetEngine.Current.RegisterPersistentTensor(x, PersistentTensorRole.ScaleParameters);
        using var tape = new GradientTape<double>();
        var loss = Sum(Linalg.SvdVals(AiDotNetEngine.Current.TensorMultiplyScalar(x, 2.0)));
        Assert.Throws<NotSupportedException>(() => tape.ComputeGradients(loss));
    }

    [Fact]
    public void TwoNorm_TheCallerMayReuseItsDimensions()
    {
        var x = Constant(4, 2);
        var dimensions = new[] { 0 };
        using var tape = new GradientTape<double>();
        var loss = Sum(Linalg.VectorNorm(x, 2.0, dimensions));
        dimensions[0] = 1;
        double[] actual = tape.ComputeGradients(loss, new[] { x })[x].ReadFlattened().ToArray();
        using var again = new GradientTape<double>();
        double[] expected = again.ComputeGradients(Sum(Linalg.VectorNorm(x, 2.0, new[] { 0 })), new[] { x })[x].ReadFlattened().ToArray();
        Assert.Equal(expected, actual);
    }

    private static readonly Func<Tensor<double>, Tensor<double>>[] Differentiable =
    {
        a => Linalg.Cholesky(a), a => Linalg.CholeskyInverse(a), a => Linalg.Solve(a, Constant(4, 2)), a => Linalg.Inv(a),
        a => Linalg.Det(a), a => Linalg.SlogDet(a).LogAbsDet, a => Linalg.MatrixPower(a, 2), a => Linalg.Norm(a),
        a => Linalg.VectorNorm(a), a => Linalg.MatrixNorm(a), a => Linalg.SolveTriangular(a, Constant(4, 2), false),
        a => Linalg.CholeskySolve(Constant(4, 2), a), a => Linalg.SolveEx(a, Constant(4, 2)).Solution, a => Linalg.InvEx(a).Inverse,
    };

    public static IEnumerable<object[]> DifferentiableIndices
        => Enumerable.Range(0, Differentiable.Length).Select(i => new object[] { i });

    [Theory]
    [MemberData(nameof(DifferentiableIndices))]
    public void SecondDerivative_ThrowsInsteadOfStayingZero(int index)
    {
        var engine = AiDotNetEngine.Current;
        var x = Spd();
        using var tape = new GradientTape<double>(new GradientTapeOptions { Persistent = true });
        var result = Differentiable[index](x);
        var gradient = tape.ComputeGradients(Sum(engine.TensorMultiply(result, result)), new[] { x }, createGraph: true)[x];
        var loss = Sum(engine.TensorMultiply(gradient, gradient));
        var error = Assert.Throws<NotSupportedException>(() => tape.ComputeGradients(loss, new[] { x }));
        Assert.Contains("has no second derivative", error.Message, StringComparison.Ordinal);
    }

    [Theory]
    [MemberData(nameof(DifferentiableIndices))]
    public void SecondDerivative_OfTheRest_SurvivesNextToAConstantResult(int index)
    {
        // d/dw of (d/dw sum(w^3 c))^2 / 2 = 18 w^3 c^2, with c a result of the method that does not depend on w.
        var engine = AiDotNetEngine.Current;
        var constant = Differentiable[index](Spd());
        var w = Tensor<double>.CreateDefault(constant.Shape.ToArray(), 2.0);
        using var tape = new GradientTape<double>(new GradientTapeOptions { Persistent = true });
        var c = Differentiable[index](Spd());
        var cube = engine.TensorMultiply(w, engine.TensorMultiply(w, w));
        var gradient = tape.ComputeGradients(Sum(engine.TensorMultiply(cube, c)), new[] { w }, createGraph: true)[w];
        var loss = engine.TensorMultiplyScalar(Sum(engine.TensorMultiply(gradient, gradient)), 0.5);
        double[] actual = tape.ComputeGradients(loss, new[] { w })[w].ReadFlattened().ToArray();
        double[] values = constant.ReadFlattened().ToArray();
        for (int i = 0; i < values.Length; i++)
        {
            double expected = 18 * 8 * values[i] * values[i];
            Assert.InRange(actual[i], expected * (1 - 1e-12), expected * (1 + 1e-12));
        }
    }

    public static IEnumerable<object[]> Norms => Enumerable.Range(0, 12).Select(i => new object[] { i });

    [Theory]
    [MemberData(nameof(Norms))]
    public void TwoNorm_GradientMatchesFiniteDifferences(int index)
    {
        var norms = new Func<Tensor<double>, Tensor<double>>[]
        {
            t => Linalg.MatrixNorm(t),
            t => Linalg.MatrixNorm(t, "fro", keepDim: true),
            t => Linalg.MatrixNorm(t, "fro", new[] { 0, 1 }),
            t => Linalg.MatrixNorm(t, "fro", new[] { 0, 2 }, true),
            t => Linalg.MatrixNorm(t, "fro", new[] { 2, 1 }),
            t => Linalg.Norm(t, dim: new[] { 0 }),
            t => Linalg.Norm(t, 2, new[] { 1 }),
            t => Linalg.Norm(t, 2.0, new[] { -1 }, true),
            t => Linalg.Norm(t, "fro", new[] { 0, 1 }),
            t => Linalg.VectorNorm(t, 2.0, new[] { 0, 2 }),
            t => Linalg.VectorNorm(t, 2.0, new[] { 1 }, true),
            t => Linalg.VectorNorm(t),
        };
        var norm = norms[index];
        var x = Constant(2, 3, 4);
        double[] data = x.GetDataArray();
        var factors = Constant(norm(x).Shape.ToArray());
        double Loss() => norm(x).ReadFlattened().ToArray().Zip(factors.GetDataArray(), (a, b) => a * b).Sum();

        double[] actual;
        using (var tape = new GradientTape<double>())
        {
            var loss = Sum(AiDotNetEngine.Current.TensorMultiply(norm(x), factors));
            actual = tape.ComputeGradients(loss, new[] { x })[x].ReadFlattened().ToArray();
        }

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

    public static IEnumerable<object[]> OrdersAndDimensions =>
        from order in new object[] { "fro", "nuc", 1.0, -1.0, double.PositiveInfinity, double.NegativeInfinity }
        from dimensions in new[] { "0,1", "1,0", "0,2", "2,0", "1,2", "2,1", "-1,-2" }
        from traced in new[] { false, true }
        select new object[] { order, dimensions, traced };

    [Theory]
    [MemberData(nameof(OrdersAndDimensions))]
    public void MatrixNorm_OverAnyDimensions_IsTheNormOfEachMatrix(object order, string dimensions, bool traced)
    {
        var x = Constant(2, 3, 4);
        int[] shape = { 2, 3, 4 }, steps = { 12, 4, 1 };
        int[] dim = dimensions.Split(',').Select(int.Parse).ToArray();
        int rows = (dim[0] + 3) % 3, columns = (dim[1] + 3) % 3, rest = 3 - rows - columns;
        double[] data = x.GetDataArray(), norms;
        using (traced ? GraphMode.EnableTraining(new[] { x }) : null)
            norms = Linalg.MatrixNorm(x, order, dim).ReadFlattened().ToArray();

        Assert.Equal(shape[rest], norms.Length);
        for (int k = 0; k < norms.Length; k++)
        {
            var matrix = new Tensor<double>(new[] { shape[rows], shape[columns] });
            for (int i = 0; i < shape[rows]; i++)
                for (int j = 0; j < shape[columns]; j++)
                    matrix.GetDataArray()[i * shape[columns] + j] = data[k * steps[rest] + i * steps[rows] + j * steps[columns]];
            Assert.Equal(Linalg.MatrixNorm(matrix, order).GetDataArray()[0], norms[k], 13);
        }
    }

    [Fact]
    public void MatrixNorm_RefusesDimensionsThatAreNoMatrix()
    {
        foreach (int[] dim in new[] { new[] { 1, 1 }, new[] { 0, 3 }, new[] { -4, 1 } })
            Assert.Throws<ArgumentException>(() => Linalg.MatrixNorm(Constant(2, 3, 4), "fro", dim));
    }

    [Fact]
    public void TwoNorm_OfAZeroVector_HasAZeroGradient()
    {
        // As torch.linalg.vector_norm.
        var x = new Tensor<double>(new[] { 2, 3 });
        x.GetDataArray()[4] = 2.0;
        using var tape = new GradientTape<double>();
        var gradient = tape.ComputeGradients(Sum(Linalg.VectorNorm(x, 2.0, new[] { 1 })), new[] { x })[x];
        Assert.Equal(new[] { 0.0, 0.0, 0.0, 0.0, 1.0, 0.0 }, gradient.ReadFlattened().ToArray());
    }

    private static Tensor<double> Sum(Tensor<double> tensor) => AiDotNetEngine.Current.ReduceSum(tensor);

    private static Tensor<int> Pivots()
    {
        var pivots = new Tensor<int>(new[] { 4 });
        for (int i = 0; i < 4; i++) pivots.GetDataArray()[i] = i;
        return pivots;
    }

    // The first column of a matrix as a vector, by operations that have a gradient.
    private static Tensor<double> Column(Tensor<double> matrix)
    {
        var engine = AiDotNetEngine.Current;
        return engine.Reshape(engine.TensorSlice(matrix, new[] { 0, 0 }, new[] { 4, 1 }), new[] { 4 });
    }

    private static Tensor<double> Three(Tensor<double> matrix)
        => AiDotNetEngine.Current.TensorSlice(matrix, new[] { 0, 0 }, new[] { 2, 3 });

    private static Tensor<double> Constant(params int[] shape)
    {
        var tensor = new Tensor<double>(shape);
        for (int i = 0; i < tensor.Length; i++) tensor.GetDataArray()[i] = (7 * i % 11 - 5) / 4.0 + 0.1;
        return tensor;
    }

    private static Tensor<double> Spd()
    {
        var a = new Tensor<double>(new[] { 4, 4 });
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) a.GetDataArray()[i * 4 + j] = i == j ? 5 + i : 1.0 / (1 + i + j);
        return a;
    }
}
