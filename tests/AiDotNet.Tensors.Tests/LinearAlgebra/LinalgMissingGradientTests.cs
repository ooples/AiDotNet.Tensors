using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Optimization;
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
    private sealed record Case(string Method, Func<Tensor<double>, Tensor<double>, Tensor<double>> Call);

    // x is a symmetric positive definite 4x4 matrix and y a 4x2 matrix.
    private static readonly Case[] Cases =
    {
        new("LdlFactor", (x, y) => Linalg.LdlFactor(x).LD),
        new("LdlSolve", (x, y) => Linalg.LdlSolve(x, Pivots(), y)),
        new("Lstsq", (x, y) => Linalg.Lstsq(x, y).SingularValues),
        new("LstsqWithoutResiduals", (x, y) => Linalg.LstsqWithoutResiduals(x, y).SingularValues),
        new("Geqrf", (x, y) => Linalg.Geqrf(x).A),
        new("Geqrf", (x, y) => Linalg.Geqrf(x).Tau),
    };

    // Logdet and CholeskyEx pass through Det and Cholesky; MatrixRank returns integers.
    private static readonly string[] WithGradient =
    {
        "Cholesky", "CholeskyEx", "CholeskyInverse", "Solve", "Inv", "Det", "SlogDet", "Logdet", "MatrixPower", "MatrixRank",
        "SolveEx", "SolveTriangular", "CholeskySolve", "InvEx", "QR", "Eigh", "Eigvalsh", "Svd", "SvdVals",
        "Pinv", "Cond", "Norm", "VectorNorm", "MatrixNorm", "MatrixExp", "MultiDot", "Cross", "Vander", "Diagonal", "VecDot",
        "TensorInv", "TensorSolve", "Eig", "Eigvals", "LU", "LuFactor", "LuSolve", "LuUnpack", "SvdLowRank", "SvdLowRankRandomized", "HouseholderProduct",
        "Ormqr", "CG", "GMRES", "BiCGSTAB",
    };

    public static IEnumerable<object[]> Indices => Enumerable.Range(0, Cases.Length).Select(i => new object[] { i });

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
    [InlineData(true)]
    [InlineData(false)]
    public void LstsqResiduals_ThrowForEitherTrainedInput(bool trainMatrix)
    {
        // Only a matrix with more rows than columns has residuals.
        var engine = AiDotNetEngine.Current;
        var a = engine.TensorSlice(Spd(), new[] { 0, 0 }, new[] { 4, 2 });
        var b = engine.TensorSlice(Spd(), new[] { 0, 2 }, new[] { 4, 2 });
        var trained = trainMatrix ? a : b;
        using var tape = new GradientTape<double>();
        var residuals = Linalg.Lstsq(a, b).Residuals;
        Assert.Equal(2, residuals.Length);
        var loss = Sum(residuals);
        var error = Assert.Throws<NotSupportedException>(() => tape.ComputeGradients(loss, new[] { trained }));
        Assert.StartsWith("Linalg.Lstsq has no gradient", error.Message, StringComparison.Ordinal);
    }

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
        var loss = Sum(Linalg.Geqrf(AiDotNetEngine.Current.TensorMultiplyScalar(x, 2.0)).A);
        Assert.Throws<NotSupportedException>(() => tape.ComputeGradients(loss));
    }

    [Fact]
    public void PersistentTape_KeepsTheRuleWhenItsBackwardIsCompiled()
    {
        // The same step often enough for the tape's backward compiler to take over.
        var x = Spd();
        var weight = Tensor<double>.CreateDefault(new[] { 4, 4 }, 1.5);
        double[] expected = Linalg.Geqrf(x).A.ReadFlattened().ToArray();
        for (int step = 0; step < 8; step++)
        {
            using var tape = new GradientTape<double>(new GradientTapeOptions { Persistent = true });
            var loss = Sum(AiDotNetEngine.Current.TensorMultiply(weight, Linalg.Geqrf(x).A));
            for (int pass = 0; pass < 4; pass++)
                Assert.Equal(expected, tape.ComputeGradients(loss, new[] { weight })[weight].ReadFlattened().ToArray());
            Assert.Throws<NotSupportedException>(() => tape.ComputeGradients(loss, new[] { x }));
        }
    }

    [Theory]
    [MemberData(nameof(Indices))]
    public void PooledCompiledStep_PreservesTheTrainedAndConstantGradientContract(int index)
    {
        using var restore = TensorCodecOptions.Save();
        var options = TensorCodecOptions.Default;
        options.EnableBackwardGradientPooling = true;
        TensorCodecOptions.SetCurrent(options);
        CheckCompiledStep(index);
    }

    [Theory]
    [MemberData(nameof(Indices))]
    public void CompiledStep_ThrowsForATrainedInput_AndKeepsConstants(int index)
        => CheckCompiledStep(index);

    private static void CheckCompiledStep(int index)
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

    [Theory]
    [MemberData(nameof(DifferentiableIndices))]
    public void CompiledStep_ComputesTheMethodAgain_WithTheGradientOfTheTape(int index)
    {
        var engine = AiDotNetEngine.Current;
        var x = Spd();
        var trained = new[] { x };
        var weights = Constant(Differentiable[index](x).Shape.ToArray());
        Tensor<double> Loss() => Sum(engine.TensorMultiply(weights, Differentiable[index](engine.TensorMultiplyScalar(x, 2.0))));

        using var scope = GraphMode.EnableTraining(trained);
        Loss();
        using var plan = scope.CompileTraining(trained);
        for (int step = 0; step < 3; step++)
        {
            double loss = plan.Step().ReadFlattened().ToArray()[0];
            double expectedLoss;
            double[] expected;
            using (var tape = new GradientTape<double>())
            {
                var value = Loss();
                expectedLoss = value.ReadFlattened().ToArray()[0];
                expected = tape.ComputeGradients(value, trained)[x].ReadFlattened().ToArray();
            }

            AssertClose(new[] { expectedLoss }, new[] { loss });
            AssertClose(expected, plan.Gradients[0].AsSpan().ToArray());
            // As an optimizer would; the matrix stays symmetric and positive definite.
            for (int i = 0; i < 4; i++) x.GetDataArray()[i * 5] += 0.25 * (i + 1);
        }
    }

    [Theory]
    [MemberData(nameof(Indices))]
    public void CompiledStep_ComputesMethodsWithoutAGradientAgain(int index)
    {
        // The data changes between the steps, as a batch does.
        var engine = AiDotNetEngine.Current;
        Tensor<double> data = Spd(), y = Constant(4, 2);
        var weight = Tensor<double>.CreateDefault(Cases[index].Call(data, y).Shape.ToArray(), 1.5);
        var weights = new[] { weight };
        using var scope = GraphMode.EnableTraining(weights);
        Sum(engine.TensorMultiply(weight, Cases[index].Call(engine.TensorMultiplyScalar(data, 2.0), y)));
        using var plan = scope.CompileTraining(weights);
        for (int step = 0; step < 3; step++)
        {
            plan.Step();
            AssertClose(
                Cases[index].Call(engine.TensorMultiplyScalar(data, 2.0), y).ReadFlattened().ToArray(), plan.Gradients[0].AsSpan().ToArray());
            for (int i = 0; i < 4; i++) data.GetDataArray()[i * 5] += 0.25 * (i + 1);
        }
    }

    [Theory]
    [MemberData(nameof(Indices))]
    public void CompiledStep_ComputesAResultBehindStopGradientAgain(int index)
    {
        // The method depends on the trained matrix, but the loss asks for no gradient through it.
        var engine = AiDotNetEngine.Current;
        Tensor<double> x = Spd(), y = Constant(4, 2);
        var trained = new[] { x };
        Tensor<double> Loss() => Sum(engine.TensorAdd(x, engine.ReduceSum(engine.StopGradient(Cases[index].Call(x, y)))));

        using var scope = GraphMode.EnableTraining(trained);
        Loss();
        using var plan = scope.CompileTraining(trained);
        for (int step = 0; step < 3; step++)
        {
            double loss = plan.Step().ReadFlattened().ToArray()[0];
            Assert.All(plan.Gradients[0].AsSpan().ToArray(), v => Assert.Equal(1.0, v));
            AssertClose(Loss().ReadFlattened().ToArray(), new[] { loss });
            for (int i = 0; i < 4; i++) x.GetDataArray()[i * 5] += 0.25 * (i + 1);
        }
    }

    [Fact]
    public void CompiledLdlSolve_GradientsRespectNoGradOnFactorsOrSolve()
    {
        var engine = AiDotNetEngine.Current;
        foreach (bool suppressSolve in new[] { false, true })
        {
            var x = Spd();
            var b = Constant(4, 4);
            var trained = new[] { x, b };
            Tensor<double> Loss()
            {
                Tensor<double> solve;
                if (suppressSolve)
                {
                    using (new NoGradScope<double>()) solve = Linalg.LdlSolve(x, Pivots(), b);
                }
                else
                {
                    (Tensor<double> LD, Tensor<int> Pivots) factor;
                    using (new NoGradScope<double>()) factor = Linalg.LdlFactor(x);
                    solve = Linalg.LdlSolve(factor.LD, factor.Pivots, b);
                }
                return Sum(engine.TensorAdd(engine.TensorAdd(x, b), solve));
            }

            using var scope = GraphMode.EnableTraining(trained);
            Loss();
            using var plan = scope.CompileTraining(trained);
            for (int step = 0; step < 2; step++)
            {
                double loss = plan.Step().ReadFlattened().ToArray()[0];
                using var tape = new GradientTape<double>();
                var value = Loss();
                var expected = tape.ComputeGradients(value, trained);
                AssertClose(value.ReadFlattened().ToArray(), new[] { loss });
                for (int i = 0; i < trained.Length; i++)
                    AssertClose(expected[trained[i]].ReadFlattened().ToArray(), plan.Gradients[i].AsSpan().ToArray());
                x.GetDataArray()[0] += 1.0;
            }
        }
    }

    [Fact]
    public void CompiledStep_ReplaysLdlFactorInsideAnExplicitNoGradScope()
    {
        var engine = AiDotNetEngine.Current;
        var x = Spd();
        var trained = new[] { x };
        Tensor<double> Loss()
        {
            Tensor<double> factor;
            using (new NoGradScope<double>()) factor = Linalg.LdlFactor(x).LD;
            return Sum(engine.TensorAdd(x, factor));
        }

        using var scope = GraphMode.EnableTraining(trained);
        Loss();
        using var plan = scope.CompileTraining(trained);
        for (int step = 0; step < 3; step++)
        {
            double loss = plan.Step().ReadFlattened().ToArray()[0];
            AssertClose(Loss().ReadFlattened().ToArray(), new[] { loss });
            Assert.All(plan.Gradients[0].AsSpan().ToArray(), v => Assert.Equal(1.0, v));
            x.GetDataArray()[0] += 1.0;
        }
    }

    [Fact]
    public void CompiledStep_AcceptsAResultThatOnlySelects()
    {
        // The condition of TensorWhere has no gradient; the other two inputs do.
        var engine = AiDotNetEngine.Current;
        var x = Spd();
        var trained = new[] { x };
        var zeros = new Tensor<double>(new[] { 4, 4 });
        using (var scope = GraphMode.EnableTraining(trained))
        {
            Sum(engine.TensorWhere(Linalg.LdlFactor(x).LD, x, zeros));
            using var plan = scope.CompileTraining(trained);
            plan.Step();
            double[] condition = Linalg.LdlFactor(x).LD.ReadFlattened().ToArray();
            Assert.Equal(condition.Select(v => v != 0.0 ? 1.0 : 0.0).ToArray(), plan.Gradients[0].AsSpan().ToArray());
        }

        using (var scope = GraphMode.EnableTraining(trained))
        {
            Sum(engine.TensorWhere(x, Linalg.LdlFactor(x).LD, zeros));
            Assert.Throws<NotSupportedException>(() => scope.CompileTraining(trained));
        }
    }

    [Fact]
    public void RefusedCompilation_AbandonsACompatibilityTrace()
    {
        var x = Spd();
        var outer = GraphMode.Current;
        int runs = 0;
        using (var scope = GraphMode.Enable())
        {
            scope.RecordUnary<double>(LazyNodeType.Custom, "Counted", x, new[] { 4, 4 }, (_, _) => runs++);
            Sum(Linalg.LdlFactor(x).LD);
            Assert.Throws<NotSupportedException>(() => scope.CompileTraining(new[] { x }));
            Assert.Same(outer, GraphMode.Current);
        }

        Assert.Equal(0, runs);
    }

    [Fact]
    public void ScaleParameters_CountAsTrained()
    {
        var engine = AiDotNetEngine.Current;
        var x = Spd();
        engine.RegisterPersistentTensor(x, PersistentTensorRole.ScaleParameters);
        using var tape = new GradientTape<double>();
        var loss = Sum(Linalg.LdlFactor(x).LD);
        Assert.Throws<NotSupportedException>(() => tape.ComputeGradients(loss, sources: null));
        engine.UnregisterPersistentTensor(x);
    }

    [Fact]
    public void CompiledStep_UsesSeveralResultsOfOneCall_AndItsIntegers()
    {
        var engine = AiDotNetEngine.Current;
        var x = Spd();
        var trained = new[] { x };
        Tensor<double> Loss()
        {
            var (u, s, vh) = Linalg.Svd(x);
            var (lu, pivots) = Linalg.LuFactor(x);
            var product = engine.TensorMatMul(engine.TensorMultiply(u, engine.Reshape(s, new[] { 1, 4 })), vh);
            return Sum(engine.TensorMultiply(product, engine.TensorAdd(product, Linalg.LuSolve(lu, pivots, x))));
        }

        // Rows in the opposite order change the pivots between the steps.
        using var scope = GraphMode.EnableTraining(trained);
        Loss();
        using var plan = scope.CompileTraining(trained);
        for (int step = 0; step < 3; step++)
        {
            plan.Step();
            using (var tape = new GradientTape<double>())
                AssertClose(tape.ComputeGradients(Loss(), trained)[x].ReadFlattened().ToArray(), plan.Gradients[0].AsSpan().ToArray());
            Array.Reverse(x.GetDataArray());
            for (int j = 0; j < 4; j++) (x.GetDataArray()[j], x.GetDataArray()[12 + j]) = (x.GetDataArray()[12 + j], x.GetDataArray()[j]);
        }
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(1.0)]
    public void CompiledInference_LstsqSolutionFollowsRankChanges(double initial)
    {
        var a = new Tensor<double>(new[] { 3, 2 });
        a[0] = 1.0;
        a[3] = initial;
        var b = new Tensor<double>(new[] { 3 });
        b[0] = 2.0;
        b[1] = 3.0;
        b[2] = 4.0;
        using var scope = GraphMode.EnableInference();
        var solve = Linalg.LstsqWithoutResiduals(AiDotNetEngine.Current.TensorMultiplyScalar(a, 1.0), b);
        using var plan = scope.CompileInference(solve.Solution);
        foreach (double diagonal in new[] { 1.0, 0.0, 2.0 })
        {
            a[3] = diagonal;
            AssertClose(new[] { 2.0, diagonal == 0 ? 0.0 : 3.0 / diagonal }, plan.Execute().ReadFlattened().ToArray());
            Assert.Equal(diagonal == 0 ? 1 : 2, solve.Rank[0]);
        }
    }

    [Theory]
    [MemberData(nameof(DifferentiableIndices))]
    public void CompiledInference_ComputesTheMethodAgain(int index)
    {
        var x = Spd();
        using var scope = GraphMode.EnableInference();
        var output = Differentiable[index](AiDotNetEngine.Current.TensorMultiplyScalar(x, 2.0));
        using var plan = scope.CompileInference(output);
        for (int step = 0; step < 3; step++)
        {
            double[] actual = plan.Execute().ReadFlattened().ToArray();
            AssertClose(Differentiable[index](AiDotNetEngine.Current.TensorMultiplyScalar(x, 2.0)).ReadFlattened().ToArray(), actual);
            for (int i = 0; i < 4; i++) x.GetDataArray()[i * 5] += 0.25 * (i + 1);
        }
    }

    private static void AssertClose(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        double scale = expected.Max(Math.Abs);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(actual[i] - expected[i], -1e-12 * scale, 1e-12 * scale);
    }

    private static readonly Func<Tensor<double>, Tensor<double>>[] Differentiable =
    {
        a => Linalg.Cholesky(a), a => Linalg.CholeskyInverse(a), a => Linalg.Solve(a, Constant(4, 2)), a => Linalg.Inv(a),
        a => Linalg.Det(a), a => Linalg.SlogDet(a).LogAbsDet, a => Linalg.MatrixPower(a, 2), a => Linalg.Norm(a),
        a => Linalg.VectorNorm(a), a => Linalg.MatrixNorm(a), a => Linalg.SolveTriangular(a, Constant(4, 2), false),
        a => Linalg.CholeskySolve(Constant(4, 2), a), a => Linalg.SolveEx(a, Constant(4, 2)).Solution, a => Linalg.InvEx(a).Inverse,
        a => Linalg.QR(a).Q, a => Linalg.QR(a).R, a => Linalg.QR(a, "r").R,
        a => Linalg.Eigh(a).Eigenvalues, a => Linalg.Eigh(a).Eigenvectors, a => Linalg.Eigvalsh(a),
        a => Linalg.Svd(a).U, a => Linalg.Svd(a).S, a => Linalg.Svd(a).Vh, a => Linalg.SvdVals(a),
        a => Linalg.Lstsq(a, Constant(4, 2)).Solution, a => Linalg.Lstsq(Spd(), a).Solution,
        a => Linalg.LstsqWithoutResiduals(a, Constant(4, 2)).Solution, a => Linalg.LstsqWithoutResiduals(Spd(), a).Solution,
        a => Linalg.Pinv(a), a => Linalg.Pinv(SvdMethod.Jacobi, a), a => Linalg.Cond(a), a => Linalg.Cond(a, 1.0),
        a => Linalg.Norm(a, "nuc"), a => Linalg.MatrixNorm(a, 1.0), a => Linalg.VectorNorm(a, 3.0, new[] { 0 }),
        a => Linalg.MatrixExp(a), a => Linalg.MultiDot(new[] { a, a, Constant(4, 2) }), a => Linalg.Cross(Three(a), Three(Spd())),
        a => Linalg.Vander(Column(a)), a => Linalg.Diagonal(a), a => Linalg.VecDot(a, a),
        a => Linalg.TensorInv(AiDotNetEngine.Current.Reshape(a, new[] { 2, 2, 2, 2 })), a => Linalg.TensorSolve(a, Column(Constant(4, 2))),
        a => Linalg.Eigvals(a), a => Linalg.Eig(a).EigenvaluesReIm, a => Linalg.LU(a).L, a => Linalg.LU(a).U,
        a => Linalg.LuFactor(a).LU, a => Linalg.LuSolve(a, Pivots(), Constant(4, 2)), a => Linalg.LuUnpack(a, Pivots()).L,
        a => Linalg.LuUnpack(a, Pivots()).U, a => Linalg.SvdLowRank(a, 2).S, a => Linalg.SvdLowRankRandomized(a, 2, seed: 1).S, a => Linalg.HouseholderProduct(a, Constant(4)),
        a => Linalg.Ormqr(a, Constant(4), Constant(4, 2)), a => Linalg.CG(a, Column(Constant(4, 2))),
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
        var weighted = engine.TensorMultiply(result, Constant(result.Shape.ToArray()));
        var gradient = tape.ComputeGradients(Sum(weighted), new[] { x }, createGraph: true)[x];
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
        var factors = Linalg.Geqrf(view).A;
        if (!writeFirst) engine.TensorAddInPlace(buffer, weight);
        Sum(engine.TensorMultiply(weight, factors));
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

        // The factorization is computed before the trained values are written, so it is a constant.
        using (var scope = GraphMode.EnableTraining(trained))
        {
            var buffer = Spd();
            var factors = Linalg.Geqrf(buffer).A;
            engine.TensorAddInPlace(buffer, weight);
            Sum(engine.TensorAdd(engine.TensorMultiply(weight, factors), buffer));
            using var plan = scope.CompileTraining(trained);
            Assert.NotNull(plan);
        }

        // Taken after the write, it depends on the weight.
        using (var scope = GraphMode.EnableTraining(trained))
        {
            var buffer = Spd();
            engine.TensorAddInPlace(buffer, weight);
            Sum(engine.TensorMultiply(weight, Linalg.Geqrf(buffer).A));
            Assert.Throws<NotSupportedException>(() => scope.CompileTraining(trained));
        }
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
}
