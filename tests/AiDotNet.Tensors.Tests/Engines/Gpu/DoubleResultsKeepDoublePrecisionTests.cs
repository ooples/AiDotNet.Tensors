#if NETCOREAPP
using System.Collections;
using System.Reflection;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Tests.Engines.Autodiff;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.Gpu;

/// <summary>
/// Every engine method, called with <c>double</c> on the GPU engine, must return what the CPU engine returns to double
/// precision. The GPU kernels compute in single precision, so a result about 1e-8 off means a double silently went
/// through one of them.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class DoubleResultsKeepDoublePrecisionTests
{
    // Far above double rounding differences between two CPU paths, far below the 6e-8 of a float.
    private const double Tolerance = 1e-11;

    /// <summary>Methods this test cannot check, with the reason. Any other method it fails to call fails the test.</summary>
    private static readonly Dictionary<string, string> NotCheckable = new(StringComparer.Ordinal)
    {
        ["RegisterPersistentTensor"] = "bookkeeping without a result; the test itself calls it",
        ["UnregisterPersistentTensor"] = "bookkeeping without a result; the test itself calls it",
        ["InvalidatePersistentTensor"] = "bookkeeping without a result",
        ["TensorBitwiseAnd"] = "defined for integers only",
        ["TensorBitwiseLeftShift"] = "defined for integers only",
        ["TensorBitwiseNot"] = "defined for integers only",
        ["TensorBitwiseOr"] = "defined for integers only",
        ["TensorBitwiseRightShift"] = "defined for integers only",
        ["TensorBitwiseXor"] = "defined for integers only",
        ["TensorGcd"] = "defined for integers only",
        ["TensorLcm"] = "defined for integers only",
    };

    // One shape per tensor argument, the last repeating. Large enough that the engine would choose the GPU for them.
    private static readonly int[][][] LargeShapes =
    {
        new[] { new[] { 64, 48 } },
        new[] { new[] { 48, 48 } },
        new[] { new[] { 64, 48 }, new[] { 48, 32 }, new[] { 32 } },
        new[] { new[] { 64, 48 }, new[] { 48 } },
        new[] { new[] { 1024 } },
        new[] { new[] { 2, 4, 24, 24 } },
        new[] { new[] { 2, 4, 24, 24 }, new[] { 4, 4, 3, 3 }, new[] { 4 } },
        new[] { new[] { 2, 4, 24, 24 }, new[] { 4, 1, 3, 3 }, new[] { 4 } },
        new[] { new[] { 2, 4, 24, 24 }, new[] { 4 } },
        new[] { new[] { 2, 16, 32 } },
        new[] { new[] { 2, 16, 32 }, new[] { 2, 32, 16 } },
        new[] { new[] { 2, 4, 64 }, new[] { 4, 4, 3 }, new[] { 4 } },
        new[] { new[] { 2, 2, 8, 12, 12 } },
        new[] { new[] { 2, 2, 8, 12, 12 }, new[] { 2, 2, 3, 3, 3 }, new[] { 2 } },
        new[] { new[] { 64, 48 }, new[] { 64, 1 } },
        new[] { new[] { 64, 48 }, new[] { 1, 48 } },
    };

    private readonly ITestOutputHelper _out;

    public DoubleResultsKeepDoublePrecisionTests(ITestOutputHelper output) => _out = output;

    [SkippableFact]
    public void EveryEngineMethod_ReturnsTheCpuResultForDouble()
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.IfNot(gpu.IsGpuAvailable, "No GPU backend.");
        using var policy = new GpuExecutionPolicyScope(GpuExecutionPolicy.Preserve);
        var cpu = new CpuEngine();
        var imprecise = new List<string>();
        var threw = new List<string>();
        var notCalled = new List<string>();
        var callable = new HashSet<string>(StringComparer.Ordinal);
        int compared = 0;

        foreach (var definition in EngineMethods())
        {
            MethodInfo method;
            try { method = definition.MakeGenericMethod(typeof(double)); }
            catch (ArgumentException) { continue; } // The constraint excludes double, so nobody can call it with one.

            int accepted = 0;
            foreach (var factory in Factories(method))
            {
                if (!TryCall(cpu, method, factory, persistent: false, out var expected, out _) || expected.Count == 0) continue;
                bool random = !TryCall(cpu, method, factory, persistent: false, out var again, out _)
                    || Difference(expected, again) != 0;
                foreach (bool persistent in new[] { false, true })
                {
                    if (!TryCall(gpu, method, factory, persistent, out var actual, out var error))
                    {
                        threw.Add($"{method}: {error?.GetType().Name}: {error?.Message}");
                        continue;
                    }
                    if (random)
                    {
                        // Two draws cannot be compared by value, but every value of a float draw fits in a float.
                        if (HoldsOnlyFloats(actual) && !HoldsOnlyFloats(expected))
                            imprecise.Add($"{method}: a random result that holds only float values");
                    }
                    else if (Difference(expected, actual) is var difference && !(difference <= Tolerance))
                    {
                        imprecise.Add($"{method}: relative difference {difference:E1}" + (persistent ? " (persistent weights)" : ""));
                    }
                }
                if (++accepted == 4) break;
            }

            if (accepted > 0) { compared++; callable.Add(definition.Name); }
            else if (!NotCheckable.ContainsKey(definition.Name)) notCalled.Add(method.ToString() ?? method.Name);
        }

        _out.WriteLine($"{compared} methods compared with the CPU engine");
        foreach (var name in notCalled) _out.WriteLine("not called  " + name);
        Assert.True(imprecise.Count == 0 && threw.Count == 0 && notCalled.Count == 0,
            Section("return a double with less than double precision", imprecise)
            + Section("throw for double arguments the CPU engine accepts", threw)
            + Section("were never called; add a case to DifferentiableOpsGradCheckSweep, or a reason to NotCheckable", notCalled));
        Assert.Empty(NotCheckable.Keys.Where(callable.Contains));
    }

    [SkippableFact]
    public void ContextUpload_RefusesDouble()
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.IfNot(gpu.IsGpuAvailable, "No GPU backend.");
        using var policy = new GpuExecutionPolicyScope(GpuExecutionPolicy.Preserve);
        using var context = gpu.BeginGpuContext();
        Skip.If(context is null, "No execution context on this backend.");

        Assert.Throws<NotSupportedException>(() => gpu.UploadToContext(new Tensor<double>(new[] { 0.1, 0.2 }, new[] { 2 })));
        Assert.Throws<NotSupportedException>(() => gpu.UploadToContext(new[] { 0.1, 0.2 }, new[] { 2 }));
    }

    private static string Section(string problem, List<string> methods) =>
        methods.Count == 0 ? "" : $"{methods.Distinct().Count()} method(s) {problem}:\n{string.Join("\n", methods.Distinct())}\n";

    private static IEnumerable<MethodInfo> EngineMethods() => typeof(IEngine).GetInterfaces().Append(typeof(IEngine))
        .SelectMany(i => i.GetMethods())
        .Where(m => m.IsGenericMethodDefinition && m.GetGenericArguments().Length == 1)
        .OrderBy(m => m.ToString(), StringComparer.Ordinal);

    private static IEnumerable<Func<object?[]?>> Factories(MethodInfo method)
    {
        // At most two large cases, so the hand-written small ones always get their turn.
        var large = from positive in new[] { true, false }
                    from shapes in LargeShapes
                    from variant in new[] { 0, 1 }
                    select (Func<object?[]?>)(() => LargeArguments(method, shapes, positive, variant));
        var cpu = new CpuEngine();
        return large.Where(f => TryCall(cpu, method, f, persistent: false, out var result, out _) && result.Count > 0).Take(2)
            .Concat(DifferentiableOpsGradCheckSweep.ArgumentFactories(method)
                .Select<Func<object[]?>, Func<object?[]?>>(factory => () => factory()));
    }

    private static object?[]? LargeArguments(MethodInfo method, int[][] shapes, bool positive, int variant)
    {
        var parameters = method.GetParameters();
        var arguments = new object?[parameters.Length];
        int tensors = 0;
        for (int i = 0; i < parameters.Length; i++)
        {
            var type = parameters[i].ParameterType;
            string name = (parameters[i].Name ?? "").ToLowerInvariant();
            bool Named(params string[] parts) => parts.Any(name.Contains);
            int[] NextShape() => shapes[Math.Min(tensors++, shapes.Length - 1)];
            if (type.IsByRef)
            {
                if (!parameters[i].IsOut) return null;
            }
            else if (type == typeof(Tensor<double>)) arguments[i] = Values(NextShape(), i, positive);
            else if (type == typeof(Tensor<Complex<double>>))
            {
                var shape = NextShape();
                var re = Values(shape, i, positive).ToArray();
                var im = Values(shape, i + 100, positive).ToArray();
                arguments[i] = new Tensor<Complex<double>>(re.Select((x, k) => new Complex<double>(x, im[k])).ToArray(), (int[])shape.Clone());
            }
            else if (type == typeof(Vector<double>)) arguments[i] = new Vector<double>(Values(new[] { 1024 }, i, positive).ToArray());
            else if (type == typeof(Matrix<double>))
            {
                var values = Values(new[] { 48, 48 }, i, positive).ToArray();
                var matrix = new Matrix<double>(48, 48);
                for (int k = 0; k < values.Length; k++) matrix[k / 48, k % 48] = values[k];
                arguments[i] = matrix;
            }
            else if (type == typeof(Tensor<int>))
                arguments[i] = new Tensor<int>(Enumerable.Range(0, shapes[0][0]).Select(k => k % 4).ToArray(), new[] { shapes[0][0] });
            else if (type == typeof(double)) arguments[i] = Named("eps") ? 1e-5 : Named("min", "low") ? -0.3 : 0.3;
            else if (type == typeof(float)) arguments[i] = 0.3f;
            else if (type == typeof(int))
                arguments[i] = Named("axis", "dim") && !Named("head") ? (variant == 0 ? 0 : -1)
                    : Named("stride", "dilation", "group", "step") ? 1
                    : Named("pad") ? 0
                    : Named("head", "kernel", "pool", "scale", "factor", "num") || name is "n" or "k" ? 2
                    : parameters[i].HasDefaultValue ? parameters[i].DefaultValue : 1;
            else if (type == typeof(int[]))
                arguments[i] = Named("ax", "dim") ? new[] { variant }
                    : Named("stride", "dil") ? new[] { 1, 1 }
                    : Named("pad") ? new[] { 0, 0 }
                    : Named("shape", "size") ? (variant == 0 ? (int[])shapes[0].Clone() : new[] { 2, 2 })
                    : new[] { 0 };
            else if (parameters[i].HasDefaultValue) arguments[i] = parameters[i].DefaultValue;
            else if (type == typeof(bool)) arguments[i] = variant == 1;
            else if (type.IsEnum) arguments[i] = Enum.GetValues(type).GetValue(0);
            else if (type.IsValueType) arguments[i] = Activator.CreateInstance(type);
        }
        return arguments;
    }

    private static Tensor<double> Values(int[] shape, int seed, bool positive)
    {
        var random = new Random(100 + seed);
        var values = new double[shape.Aggregate(1, (x, y) => x * y)];
        for (int i = 0; i < values.Length; i++)
            values[i] = positive ? 0.1 + 0.8 * random.NextDouble() : 2 * random.NextDouble() - 1;
        return new Tensor<double>(values, (int[])shape.Clone());
    }

    // Calls the method on new arguments and collects every double it returned or wrote.
    private static bool TryCall(IEngine engine, MethodInfo method, Func<object?[]?> factory, bool persistent,
        out List<double[]> results, out Exception? error)
    {
        results = new List<double[]>();
        error = null;
        var registered = new List<Tensor<double>>();
        try
        {
            if (factory() is not { } arguments) return false;
            if (persistent)
            {
                foreach (var tensor in arguments.OfType<Tensor<double>>())
                {
                    engine.RegisterPersistentTensor(tensor, PersistentTensorRole.Weights);
                    registered.Add(tensor);
                }
            }
            Collect(method.Invoke(engine, arguments), results);
            foreach (var argument in arguments) Collect(argument, results);
            return true;
        }
        catch (Exception ex)
        {
            error = ex is TargetInvocationException { InnerException: { } inner } ? inner : ex;
            return false;
        }
        finally
        {
            foreach (var tensor in registered) engine.UnregisterPersistentTensor(tensor);
        }
    }

    private static void Collect(object? value, List<double[]> into)
    {
        switch (value)
        {
            case Tensor<double> tensor: into.Add(tensor.ReadFlattened().ToArray()); break;
            case Tensor<Complex<double>> tensor:
                var complex = tensor.ReadFlattened().ToArray();
                into.Add(complex.Select(c => c.Real).ToArray());
                into.Add(complex.Select(c => c.Imaginary).ToArray());
                break;
            case Vector<double> vector: into.Add(vector.ToArray()); break;
            case Matrix<double> matrix:
                var cells = new double[matrix.Rows * matrix.Columns];
                for (int k = 0; k < cells.Length; k++) cells[k] = matrix[k / matrix.Columns, k % matrix.Columns];
                into.Add(cells);
                break;
            case double number: into.Add(new[] { number }); break;
            case double[] numbers: into.Add((double[])numbers.Clone()); break;
            case ITuple tuple:
                for (int i = 0; i < tuple.Length; i++) Collect(tuple[i], into);
                break;
            case Array { Rank: 1 } or IList:
                foreach (var item in (IEnumerable)value) Collect(item, into);
                break;
        }
    }

    // The largest difference relative to the largest expected value of the same result; infinite when the results do
    // not match in number, length or in which elements are finite.
    private static double Difference(List<double[]> expected, List<double[]> actual)
    {
        if (expected.Count != actual.Count) return double.PositiveInfinity;
        double worst = 0;
        for (int r = 0; r < expected.Count; r++)
        {
            var want = expected[r];
            var got = actual[r];
            if (want.Length != got.Length) return double.PositiveInfinity;
            double scale = want.Where(double.IsFinite).Select(Math.Abs).DefaultIfEmpty(0).Max();
            for (int i = 0; i < want.Length; i++)
            {
                if (want[i].Equals(got[i]) || want[i] == got[i]) continue;
                if (!double.IsFinite(want[i]) || !double.IsFinite(got[i]) || scale == 0) return double.PositiveInfinity;
                worst = Math.Max(worst, Math.Abs(want[i] - got[i]) / scale);
            }
        }
        return worst;
    }

    private static bool HoldsOnlyFloats(List<double[]> results) =>
        results.All(r => r.All(v => double.IsNaN(v) || (double)(float)v == v));
}
#endif
