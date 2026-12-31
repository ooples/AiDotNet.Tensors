using System.Collections;
using System.Reflection;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DevicePrimitives;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Tests.Engines.Autodiff;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.Gpu;

#if NETCOREAPP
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

    // Arguments for methods the GPU engine implements itself and the sweep has none for, by name, or by name and number
    // of parameters. The backwards get independent values as gradients; only the shapes have to fit.
    private static readonly Dictionary<string, Func<object?[]>> OwnCases = new(StringComparer.Ordinal)
    {
        ["GLUBackward"] = () => new object?[] { V(4, 6), V(4, 12), -1 },
        ["GeGLUBackward"] = () => new object?[] { V(4, 6), V(4, 12), -1 },
        ["SwiGLUBackward"] = () => new object?[] { V(4, 6), V(4, 12), -1 },
        ["ReGLUBackward"] = () => new object?[] { V(4, 6), V(4, 12), -1 },
        ["VarBackward"] = () => new object?[] { V(1), V(4, 6), V(1), null },
        ["StdBackward"] = () => new object?[] { V(1), V(4, 6), V(1), V(1), null },
        ["ConcatInto"] = () => new object?[] { V(5, 3), new[] { V(2, 3), V(3, 3) }, 0 },
        ["TransposeInto"] = () => new object?[] { V(4, 3), V(3, 4), A(1, 0) },
        ["StridedScatter"] = () => new object?[] { new Vector<double>(V(12).ToArray()), new Vector<double>(V(5).ToArray()), 1, 2 },
        ["TensorTrilinearInterpolateBackward"] = () => new object?[] { V(5, 2), V(4, 4, 4, 2), V(5, 3) },
        ["Conv1DBackwardInput"] = () => new object?[] { V(2, 3, 10), V(3, 2, 3), A(2, 2, 12), 1, 0, 1 },
        ["Conv1DBackwardKernel"] = () => new object?[] { V(2, 3, 10), V(2, 2, 12), A(3, 2, 3), 1, 0, 1 },
        ["DepthwiseConv1DBackwardInput"] = () => new object?[] { V(2, 3, 10), V(3, 1, 3), A(2, 3, 12), 1, 0 },
        ["DepthwiseConv1DBackwardKernel"] = () => new object?[] { V(2, 3, 10), V(2, 3, 12), A(3, 1, 3), 1, 0 },
        ["Conv2DInto"] = () => new object?[] { V(2, 3, 6, 6), V(2, 2, 8, 8), V(3, 2, 3, 3), 1, 0, 1 },
        ["Conv2DBackwardInput"] = () => new object?[] { V(2, 3, 6, 6), V(3, 2, 3, 3), A(2, 2, 8, 8), A(1, 1), A(0, 0), A(1, 1) },
        ["Conv2DBackwardKernel"] = () => new object?[] { V(2, 3, 6, 6), V(2, 2, 8, 8), A(3, 2, 3, 3), A(1, 1), A(0, 0), A(1, 1) },
        ["LocallyConnectedConv2DBackwardInput"] = () => new object?[] { V(2, 3, 2, 2), V(2, 2, 3, 2, 3, 3), A(2, 2, 4, 4), A(1, 1) },
        ["LocallyConnectedConv2DBackwardWeights"] = () => new object?[] { V(2, 3, 2, 2), V(2, 2, 4, 4), A(2, 2, 3, 2, 3, 3), A(1, 1) },
        ["MaxPool2DBackward"] = () => new object?[] { V(2, 3, 4, 4), new int[2, 3, 4, 4, 2], A(2, 3, 8, 8), A(2, 2), A(2, 2) },
        ["MaxPool2DBackwardWithTensorIndices"] = () => new object?[] { V(2, 3, 4, 4), I(64, 2, 3, 4, 4), A(2, 3, 8, 8), A(2, 2), A(2, 2) },
        ["AvgPool2DBackward"] = () => new object?[] { V(2, 3, 4, 4), A(2, 3, 8, 8), A(2, 2), A(2, 2), A(0, 0), true },
        ["DepthwiseConv2DBackwardInput"] = () => new object?[] { V(2, 3, 6, 6), V(3, 1, 3, 3), A(2, 3, 8, 8), A(1, 1), A(0, 0) },
        ["DepthwiseConv2DBackwardKernel"] = () => new object?[] { V(2, 3, 6, 6), V(2, 3, 8, 8), A(3, 1, 3, 3), A(1, 1), A(0, 0) },
        ["ConvTranspose2DBackwardInput"] = () => new object?[] { V(2, 3, 8, 8), V(2, 3, 3, 3), A(2, 2, 6, 6), A(1, 1), A(0, 0) },
        ["ConvTranspose2DBackwardKernel"] = () => new object?[] { V(2, 3, 8, 8), V(2, 2, 6, 6), A(2, 3, 3, 3), A(1, 1), A(0, 0) },
        ["DeformableConv2DBackwardInput"] = () => new object?[] { V(1, 3, 4, 4), V(1, 2, 6, 6), V(3, 2, 3, 3), V(1, 18, 4, 4), V(1, 9, 4, 4), A(1, 2, 6, 6), A(1, 1), A(0, 0), A(1, 1) },
        ["DeformableConv2DBackwardKernel"] = () => new object?[] { V(1, 3, 4, 4), V(1, 2, 6, 6), V(1, 18, 4, 4), V(1, 9, 4, 4), A(3, 2, 3, 3), A(1, 1), A(0, 0), A(1, 1) },
        ["DeformableConv2DBackwardOffset"] = () => new object?[] { V(1, 3, 4, 4), V(1, 2, 6, 6), V(3, 2, 3, 3), V(1, 18, 4, 4), V(1, 9, 4, 4), A(1, 1), A(0, 0), A(1, 1) },
        ["DeformableConv2DBackwardMask"] = () => new object?[] { V(1, 3, 4, 4), V(1, 2, 6, 6), V(3, 2, 3, 3), V(1, 18, 4, 4), V(1, 9, 4, 4), A(1, 1), A(0, 0), A(1, 1) },
        ["DeformableConv2DGroupedBackwardInput"] = () => new object?[] { V(1, 4, 4, 4), V(1, 2, 6, 6), V(4, 1, 3, 3), V(1, 36, 4, 4), V(1, 18, 4, 4), A(1, 2, 6, 6), A(1, 1), A(0, 0), A(1, 1), 2, 2 },
        ["DeformableConv2DGroupedBackwardKernel"] = () => new object?[] { V(1, 4, 4, 4), V(1, 2, 6, 6), V(1, 36, 4, 4), V(1, 18, 4, 4), A(4, 1, 3, 3), A(1, 1), A(0, 0), A(1, 1), 2, 2 },
        ["DeformableConv2DGroupedBackwardOffset"] = () => new object?[] { V(1, 4, 4, 4), V(1, 2, 6, 6), V(4, 1, 3, 3), V(1, 36, 4, 4), V(1, 18, 4, 4), A(1, 1), A(0, 0), A(1, 1), 2, 2 },
        ["DeformableConv2DGroupedBackwardMask"] = () => new object?[] { V(1, 4, 4, 4), V(1, 2, 6, 6), V(4, 1, 3, 3), V(1, 36, 4, 4), V(1, 18, 4, 4), A(1, 1), A(0, 0), A(1, 1), 2, 2 },
        ["GridSampleBackwardInput/3"] = () => new object?[] { V(1, 2, 3, 3), V(1, 3, 3, 2), A(1, 2, 4, 4) },
        ["GridSampleBackwardGrid/3"] = () => new object?[] { V(1, 2, 3, 3), V(1, 2, 4, 4), V(1, 3, 3, 2) },
        ["GridSampleBackwardInput/6"] = () => new object?[] { V(1, 2, 3, 3), V(1, 3, 3, 2), A(1, 2, 4, 4), GridSampleMode.Bilinear, GridSamplePadding.Zeros, false },
        ["GridSampleBackwardGrid/6"] = () => new object?[] { V(1, 2, 3, 3), V(1, 2, 4, 4), V(1, 3, 3, 2), GridSampleMode.Bilinear, GridSamplePadding.Zeros, false },
        ["Conv3DBackwardInput"] = () => new object?[] { V(1, 3, 4, 4, 4), V(3, 2, 3, 3, 3), A(1, 2, 6, 6, 6), A(1, 1, 1), A(0, 0, 0), A(1, 1, 1) },
        ["Conv3DBackwardKernel"] = () => new object?[] { V(1, 3, 4, 4, 4), V(1, 2, 6, 6, 6), A(3, 2, 3, 3, 3), A(1, 1, 1), A(0, 0, 0), A(1, 1, 1) },
        ["ConvTranspose3DBackwardInput"] = () => new object?[] { V(1, 3, 6, 6, 6), V(2, 3, 3, 3, 3), A(1, 2, 4, 4, 4), A(1, 1, 1), A(0, 0, 0) },
        ["ConvTranspose3DBackwardKernel"] = () => new object?[] { V(1, 3, 6, 6, 6), V(1, 2, 4, 4, 4), A(2, 3, 3, 3, 3), A(1, 1, 1), A(0, 0, 0) },
        ["MaxPool3DBackward"] = () => new object?[] { V(1, 2, 2, 2, 2), new int[1, 2, 2, 2, 2, 3], A(1, 2, 4, 4, 4), A(2, 2, 2), A(2, 2, 2) },
        ["MaxPool3DBackwardWithTensorIndices"] = () => new object?[] { V(1, 2, 2, 2, 2), I(64, 1, 2, 2, 2, 2), A(1, 2, 4, 4, 4), A(2, 2, 2), A(2, 2, 2) },
        ["AvgPool3DBackward"] = () => new object?[] { V(1, 2, 2, 2, 2), A(1, 2, 4, 4, 4), A(2, 2, 2), A(2, 2, 2), A(0, 0, 0) },
        ["UpsampleBackward"] = () => new object?[] { V(1, 2, 4, 4), A(1, 2, 2, 2), 2, 2 },
        ["Upsample3DBackward"] = () => new object?[] { V(1, 2, 4, 4, 4), A(1, 2, 2, 2, 2), 2, 2, 2 },
        ["FlashAttentionBackward"] = () => new object?[] { V(1, 2, 5, 4), V(1, 2, 5, 4), V(1, 2, 6, 4), V(1, 2, 6, 4), V(1, 2, 5, 4), V(1, 2, 5), 0.5, false, null, null, null, null, 0.0, 0UL },
        ["GraphAttentionBackward"] = () => new object?[] { V(2, 4, 3), V(2, 4, 3), I(4, 6), I(4, 6), V(3), V(3), V(2, 6), 0.2, null, null, null },
        ["CreateWindow"] = () => new object?[] { "hann", 16 },
        ["EmbeddingBackward"] = () => new object?[] { V(6, 3), I(5, 6), 5, 3 },
        ["ReduceMaxBackwardWithTensorIndices"] = () => new object?[] { V(4, 1), I(6, 4, 1), A(4, 6), A(1) },
        ["CropBackward"] = () => new object?[] { V(1, 2, 3, 3), A(1, 2, 6, 6), 1, 2 },
        ["RBFKernelBackward"] = () => new object?[] { V(4, 3), V(4, 2), V(3, 2), V(3), V(4, 3) },
        ["TensorLinspace"] = () => new object?[] { 0.1, 0.7, 9 },
        ["TensorMeshgrid"] = () => new object?[] { new[] { V(3), V(4) }, "ij" },
        ["TensorHistogramDD"] = () => new object?[] { V(20, 2), A(3, 4), new[] { 0.0, 0.0 }, new[] { 1.0, 1.0 } },
        ["PositionalEncodingBackward"] = () => new object?[] { V(5, 3), V(5, 12), 2 },
        ["EvaluateSphericalHarmonicsBackward"] = () => new object?[] { V(5, 4, 3), V(5, 3), 1, V(5, 3) },
        ["MultiresolutionHashEncodingBackward"] = () => new object?[] { V(5, 3), new[] { V(32, 2), V(32, 2) }, 4, 2.0, 2, V(5, 4), default(HashGridAlignment) },
        ["SampleRaysWithOccupancy"] = () => new object?[] { V(3, 3), V(3, 3), new Tensor<uint>(new[] { uint.MaxValue, uint.MaxValue }, new[] { 2 }), 4, new Vector<double>(new[] { -1.0, -1.0, -1.0 }), new Vector<double>(new[] { 3.0, 3.0, 3.0 }), 0.1, 2.0, 8 },
        ["SpiralConvBackwardInput"] = () => new object?[] { V(5, 3), I(5, 5, 4), V(3, 8), 2 },
        ["SpiralConvBackwardWeights"] = () => new object?[] { V(5, 3), V(5, 2), I(5, 5, 4) },
        ["GenerateSpiralIndices"] = () => new object?[] { V(4, 3), new Tensor<int>(new[] { 0, 1, 2, 0, 2, 3 }, new[] { 2, 3 }), 3 },
        ["TensorCTCForwardBackward"] = () => new object?[] { new CpuEngine().TensorLogSoftmax(V(6, 1, 4), -1), new Tensor<int>(new[] { 1, 2 }, new[] { 1, 2 }), A(6), A(2), 0 },
        ["Nms"] = () => new object?[] { Boxes(), V(4), 0.5 },
        ["BatchedNms"] = () => new object?[] { Boxes(), V(4), I(2, 4), 0.5 },
        ["TensorViewAsComplex"] = () => new object?[] { V(4, 2) },
        ["TensorRandint"] = () => new object?[] { 0L, 100L, A(4, 5), 7 },
        ["TensorLstmCell"] = () => new object?[] { V(2, 3), V(2, 4), V(2, 4), V(16, 3), V(16, 4), V(16), V(16) },
        ["TensorRecurrent"] = () => new object?[] { RnnCellType.RnnTanh, V(5, 2, 3), V(1, 2, 4), new[] { V(4, 3), V(4, 4), V(4), V(4) }, true, 1, 0.0, false, false, false },
    };

    private static int[] A(params int[] values) => values;

    private static Tensor<double> V(params int[] shape) => Values(shape, shape.Length + shape[0], positive: true);

    private static Tensor<int> I(int below, params int[] shape) =>
        new(Enumerable.Range(0, shape.Aggregate(1, (x, y) => x * y)).Select(k => k % below).ToArray(), shape);

    private static Tensor<double> Boxes() =>
        new(new[] { 0.1, 0.1, 1.1, 1.1, 0.2, 0.1, 1.2, 1.1, 2.1, 2.1, 3.1, 3.1, 0.1, 2.2, 1.1, 3.2 }, new[] { 4, 4 });

    // Unseeded draws. Two CPU calls can still agree: a clock tick seeds the first, and a short permutation repeats by chance.
    private static readonly HashSet<string> RandomMethods = new(StringComparer.Ordinal) { "ImportanceSampling", "TensorRandperm" };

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

    [Fact]
    public void TwoInputMeshgrid_FlattensMatricesWithAndWithoutATape()
    {
        var engine = new CpuEngine();
        var x = V(2, 3);
        var y = V(2, 2);
        var expected = engine.TensorMeshgrid(x, y);
        using var tape = new GradientTape<double>();
        var actual = engine.TensorMeshgrid(x, y);
        Assert.Equal(expected.X.ToArray(), actual.X.ToArray());
        Assert.Equal(expected.Y.ToArray(), actual.Y.ToArray());
        var loss = engine.ReduceSum(engine.TensorAdd(actual.X, actual.Y), null);
        var grads = tape.ComputeGradients(loss, new[] { x, y });
        Assert.Equal(x.Shape.ToArray(), grads[x].Shape.ToArray());
        Assert.Equal(y.Shape.ToArray(), grads[y].Shape.ToArray());
        Assert.All(grads[x].ToArray(), value => Assert.Equal((double)y.Length, value));
        Assert.All(grads[y].ToArray(), value => Assert.Equal((double)x.Length, value));
    }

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
                bool random = RandomMethods.Contains(method.Name) || !TryCall(cpu, method, factory, persistent: false, out var again, out _)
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

            if (accepted > 0) compared++;
        }

        _out.WriteLine($"{compared} methods compared with the CPU engine");
        Assert.True(imprecise.Count == 0 && threw.Count == 0,
            Section("return a double with less than double precision", imprecise)
            + Section("throw for double arguments the CPU engine accepts", threw));
    }

    /// <summary>
    /// The coverage of the test above, which needs no GPU: every method the GPU engine implements itself has a case that
    /// returns or writes something. The others are the CPU engine's own code, so the two cannot differ.
    /// </summary>
    [Fact]
    public void EveryMethodTheGpuEngineImplements_HasACaseWithAResult()
    {
        var cpu = new CpuEngine();
        var own = typeof(IEngine).GetInterfaces().Append(typeof(IEngine))
            .Select(i => typeof(DirectGpuTensorEngine).GetInterfaceMap(i))
            .SelectMany(map => map.InterfaceMethods.Where((_, k) => map.TargetMethods[k].DeclaringType == typeof(DirectGpuTensorEngine)))
            .ToHashSet();
        Assert.True(own.Count > 300, $"Only {own.Count} methods found; the search no longer matches them.");
        var notCalled = new List<string>();
        var callable = new HashSet<string>(StringComparer.Ordinal);
        foreach (var definition in EngineMethods())
        {
            MethodInfo method;
            try { method = definition.MakeGenericMethod(typeof(double)); }
            catch (ArgumentException) { continue; }
            // Reflection cannot pass a span; SpanMethods_ReturnTheCpuResultForDouble calls these.
            if (method.GetParameters().Any(p => p.ParameterType.IsByRefLike)) continue;
            if (Factories(method).Any(f => TryCall(cpu, method, f, persistent: false, out var result, out _) && result.Count > 0))
                callable.Add(definition.Name);
            else if (own.Contains(definition) && !NotCheckable.ContainsKey(definition.Name))
                notCalled.Add(method.ToString() ?? method.Name);
        }

        Assert.True(notCalled.Count == 0,
            Section("were never called; add a case to OwnCases, or a reason to NotCheckable", notCalled));
        Assert.Empty(NotCheckable.Keys.Where(callable.Contains));
    }

    // These have a float kernel only and used to throw for double. Differentiable: takes part in the gradient check.
    public static TheoryData<string, bool> FloatOnlyKernels => new()
    {
        { "DropoutBackward", false }, { "GraphAttentionCsr", true }, { "XLstmScanForward", true },
        { "TensorMeshgrid", false }, { "TensorRfftMagnitude", true },
    };

    private static Tensor<T> CallFloatOnlyKernel<T>(CpuEngine engine, string name, Tensor<T>[] x) => name switch
    {
        "DropoutBackward" => ((IEngine)engine).DropoutBackward(x[0], x[1], 0.25),
        "GraphAttentionCsr" => engine.GraphAttentionCsr(x[0], x[1], Ring(), 0.2),
        "XLstmScanForward" => engine.XLstmScanForward(x[0], x[1], x[2], x[3], x[4], x[5], 2),
        "TensorMeshgrid" => ((IEngine)engine).TensorMeshgrid(x[0], x[1]).X,
        "TensorRfftMagnitude" => engine.TensorRfftMagnitude(x[0]),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    private static CsrGraph Ring() => new(3, new[] { 0, 2, 4, 6 }, new[] { 0, 1, 1, 2, 0, 2 });

    // Meshgrid gets two matrices in double, the inputs it refused, and two vectors in float, which its kernel takes.
    private static int[][] FloatOnlyKernelShapes(string name, bool vectors) => name switch
    {
        "DropoutBackward" => new[] { A(64, 64), A(64, 64) },
        "GraphAttentionCsr" => new[] { A(64, 3, 2, 8), A(2, 16) },
        "XLstmScanForward" => new[] { A(8, 16, 32), A(8, 16, 32), A(8, 16, 32), A(8, 16, 2), A(8, 16, 2), A(8, 16, 2) },
        "TensorMeshgrid" => vectors ? new[] { A(64), A(48) } : new[] { A(8, 8), A(6, 8) },
        "TensorRfftMagnitude" => new[] { A(32, 256) },
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    private static Tensor<double>[] FloatOnlyKernelInputs(string name, bool vectors) =>
        FloatOnlyKernelShapes(name, vectors).Select((shape, i) => Values(shape, i, positive: false)).ToArray();

    [SkippableTheory]
    [MemberData(nameof(FloatOnlyKernels))]
    public void FloatOnlyKernel_ReturnsAnOrdinaryTensorForDouble(string name, bool differentiable)
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.IfNot(gpu.IsGpuAvailable, "No GPU backend.");
        var cpu = new CpuEngine();
        var previous = AiDotNetEngine.Current;
        try
        {
            List<double[]> Run(CpuEngine engine, out Tensor<double> result)
            {
                AiDotNetEngine.Current = engine;
                var x = FloatOnlyKernelInputs(name, vectors: false);
                using var policy = new GpuExecutionPolicyScope(GpuExecutionPolicy.Preserve);
                using var tape = new GradientTape<double>();
                result = CallFloatOnlyKernel(engine, name, x);
                var next = ((IEngine)engine).TensorMultiply(result, result);
                var values = new List<double[]> { result.ReadFlattened().ToArray(), next.ReadFlattened().ToArray() };
                if (!differentiable) return values;
                var gradients = tape.ComputeGradients(((IEngine)engine).ReduceSum(next), x);
                values.AddRange(x.Select(input => gradients[input].ReadFlattened().ToArray()));
                return values;
            }

            var expected = Run(cpu, out _);
            double difference = Difference(expected, Run(gpu, out var onGpu));
            Assert.True(difference <= Tolerance, $"{name}: relative difference {difference:E1}");

            // A later operation that may run in single precision uploads the result like any other tensor.
            using var speed = new GpuExecutionPolicyScope(GpuExecutionPolicy.Default);
            var later = ((IEngine)gpu).TensorMultiply(onGpu, onGpu).ReadFlattened().ToArray();
            difference = Difference(new List<double[]> { expected[1] }, new List<double[]> { later });
            Assert.True(difference <= 1e-6, $"{name}: relative difference {difference:E1} in the next operation");
        }
        finally { AiDotNetEngine.Current = previous; }
    }

    [SkippableTheory]
    [MemberData(nameof(FloatOnlyKernels))]
    public void FloatOnlyKernel_StillRunsOnTheGpuForFloat(string name, bool differentiable)
    {
        _ = differentiable;
        using var gpu = new DirectGpuTensorEngine();
        Skip.IfNot(gpu.IsGpuAvailable, "No GPU backend.");
        Skip.IfNot(name switch
        {
            "GraphAttentionCsr" => gpu.QueryBackend is IGraphAttentionBackend,
            "XLstmScanForward" => gpu.QueryBackend is IFusedLstmSequenceTraining,
            "TensorRfftMagnitude" => gpu.QueryBackend is IRfftMagnitudeKernels,
            _ => true,
        }, "This backend has no kernel for it.");
        var x = FloatOnlyKernelInputs(name, vectors: true)
            .Select(t => new Tensor<float>(t.ToArray().Select(v => (float)v).ToArray(), t.Shape.ToArray())).ToArray();
        var result = CallFloatOnlyKernel<float>(gpu, name, x);
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(result.DataVector), name + " did not leave its result on the GPU.");
        var expected = CallFloatOnlyKernel(new CpuEngine(), name, x).ToArray().Select(v => (double)v).ToArray();
        double difference = Difference(new List<double[]> { expected },
            new List<double[]> { result.ToArray().Select(v => (double)v).ToArray() });
        Assert.True(difference <= 1e-4, $"{name}: relative difference {difference:E1}");
    }

    [SkippableFact]
    public void SpanMethods_ReturnTheCpuResultForDouble()
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.IfNot(gpu.IsGpuAvailable, "No GPU backend.");
        using var policy = new GpuExecutionPolicyScope(GpuExecutionPolicy.Preserve);
        const int n = 4096, rows = 64, columns = n / rows;
        double[] a = V(n).ToArray(), b = V(n, 1).ToArray(), c = V(n, 1, 1).ToArray(), d = V(n, 1, 1, 1).ToArray();
        int[] picks = Enumerable.Range(0, rows).Select(i => i * 7 % rows).ToArray();
        var problems = new List<string>();
        foreach (var (name, call) in new (string, Func<IEngine, List<double[]>>)[]
        {
            ("NativeComplexPointwiseMultiply", e => Two(n, (x, y) => e.NativeComplexPointwiseMultiply<double>(a, b, c, d, x, y))),
            ("NativeGather", e => Two(rows, (x, _) => e.NativeGather<double>(a, picks, x))),
            ("NativeUnitPhaseCodebook", e => Two(n, (x, y) => e.NativeUnitPhaseCodebook<double>(x, y, 3, rows, columns))),
            ("NativeComplexPhaseCoherenceDecode", e => Two(rows, (x, _) =>
                e.NativeComplexPhaseCoherenceDecode<double>(a, b, c.AsSpan(0, columns), d.AsSpan(0, columns), x, rows, columns))),
            ("NativeHRRBindAccumulate", e => Two(columns, (x, y) =>
                e.NativeHRRBindAccumulate<double>(a, b, c, d, picks, picks, x, y, columns))),
        })
        {
            double difference = Difference(call(new CpuEngine()), call(gpu));
            if (!(difference <= Tolerance)) problems.Add($"{name}: relative difference {difference:E1}");
        }
        Assert.True(problems.Count == 0, string.Join("\n", problems));

        static List<double[]> Two(int length, Action<double[], double[]> call)
        {
            var results = new List<double[]> { new double[length], new double[length] };
            call(results[0], results[1]);
            return results;
        }
    }

    [Fact]
    public void FusedBiasDropout_ComputesDoublesInDouble()
    {
        using var engine = new DirectGpuTensorEngine();
        using var policy = new GpuExecutionPolicyScope(GpuExecutionPolicy.Preserve);
        var result = engine.FusedBiasDropout(new Tensor<double>(new[] { 0.1, 0.2 }, new[] { 1, 2 }),
            new Tensor<double>(new[] { 0.3, 0.7 }, new[] { 2 }), 0.0, training: false, out _);
        Assert.Equal(new[] { 0.1 + 0.3, 0.2 + 0.7 }, result.ReadFlattened().ToArray());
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
        // Unseeded dropout can zero every entry of a tiny tensor. An all-zero result
        // cannot distinguish a double kernel from a float kernel.
        if (method.Name == nameof(IEngine.DropoutInPlace))
            return new Func<object?[]?>[]
            {
                () => new object?[] { V(1024), 0.3, true },
                () => new object?[] { V(32, 64), 0.5, true },
                () => new object?[] { V(2, 3), 0.3, false },
                () => new object?[] { V(8, 32, 32), 0.0, true },
            };
        // At most two large cases, so the hand-written small ones always get their turn.
        var large = from positive in new[] { true, false }
                    from shapes in LargeShapes
                    from variant in new[] { 0, 1 }
                    select (Func<object?[]?>)(() => LargeArguments(method, shapes, positive, variant));
        var cpu = new CpuEngine();
        var own = OwnCases.TryGetValue($"{method.Name}/{method.GetParameters().Length}", out var withCount) ? withCount
            : OwnCases.TryGetValue(method.Name, out var byName) ? byName : null;
        return (own is null ? Array.Empty<Func<object?[]?>>() : new Func<object?[]?>[] { own }).Concat(large.Where(f => TryCall(cpu, method, f, persistent: false, out var result, out _) && result.Count > 0).Take(2))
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

    // Calls the method on new arguments and collects what it returned or wrote. An argument it left alone is no result:
    // counting it would make a method without a result look checked, and a random float draw look like doubles.
    private static bool TryCall(IEngine engine, MethodInfo method, Func<object?[]?> factory, bool persistent,
        out List<double[]> results, out Exception? error)
    {
        results = new List<double[]>();
        error = null;
        var registered = new List<Tensor<double>>();
        try
        {
            if (factory() is not { } arguments) return false;
            // Short unseeded samples can agree twice on CPU by chance, then differ on GPU.
            // Use the same random stream for both engines whenever the API accepts a seed.
            var parameters = method.GetParameters();
            for (int i = 0; i < parameters.Length; i++)
                if (parameters[i].Name == "seed" && parameters[i].ParameterType == typeof(int?) && arguments[i] is null)
                    arguments[i] = 137;
            if (persistent)
            {
                foreach (var tensor in arguments.OfType<Tensor<double>>())
                {
                    engine.RegisterPersistentTensor(tensor, PersistentTensorRole.Weights);
                    registered.Add(tensor);
                }
            }
            var before = arguments.Select(Collected).ToArray();
            Collect(method.Invoke(engine, arguments), results);
            for (int i = 0; i < arguments.Length; i++)
            {
                var after = Collected(arguments[i]);
                if (after.Count != before[i].Count || after.Zip(before[i], (x, y) => !x.SequenceEqual(y)).Any(changed => changed))
                    results.AddRange(after);
            }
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

    private static List<double[]> Collected(object? value)
    {
        var results = new List<double[]>();
        Collect(value, results);
        return results;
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
            case Tensor<int> indices: into.Add(indices.ReadFlattened().ToArray().Select(i => (double)i).ToArray()); break;
            case Tensor<bool> flags: into.Add(flags.ReadFlattened().ToArray().Select(f => f ? 1.0 : 0.0).ToArray()); break;
            case Tensor<Bit> bits: into.Add(bits.ReadFlattened().ToArray().Select(b => (bool)b ? 1.0 : 0.0).ToArray()); break;
            case bool or int or long or float: into.Add(new[] { Convert.ToDouble(value) }); break;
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

/// <summary>
/// The public device-only methods (<c>...Gpu</c>) compute in single precision and have no CPU version, so they must
/// refuse <c>double</c> instead of returning float-accurate doubles. The methods are found by reflection, so a new one
/// without the check fails here. No GPU is needed: the check comes before anything else in the method.
/// </summary>
public sealed class DeviceOnlyMethodsRefuseDoubleTests
{
    private static List<MethodInfo> DeviceOnlyMethods() => typeof(DirectGpuTensorEngine)
        .GetMethods(BindingFlags.Public | BindingFlags.Instance)
        .Where(m => m.IsGenericMethodDefinition && m.GetGenericArguments().Length == 1)
        // An override of a CPU method returns the CPU result for double; only methods without one must refuse.
        .Where(m => m.GetBaseDefinition().DeclaringType == typeof(DirectGpuTensorEngine))
        .Where(m => m.Name.Contains("Gpu"))
        .Where(m => m.GetParameters().Select(p => p.ParameterType).Concat(new[] { m.ReturnType }).Any(MentionsTheElementType))
        .OrderBy(m => m.Name, StringComparer.Ordinal)
        .ToList();

    // WithGpuContext<TResult>(Func<..., TResult>) has a result type, not an element type.
    private static bool MentionsTheElementType(Type type)
    {
        if (type.IsByRef || type.IsArray) return type.GetElementType() is { } element && (element.IsGenericParameter || MentionsTheElementType(element));
        if (!type.IsGenericType) return false;
        var definition = type.GetGenericTypeDefinition();
        bool holdsElements = definition == typeof(Tensor<>) || definition == typeof(SparseTensor<>)
            || definition == typeof(Vector<>) || definition == typeof(Matrix<>);
        return type.GetGenericArguments().Any(a => holdsElements && a.IsGenericParameter || MentionsTheElementType(a));
    }

    // The engine without its constructor, which would look for a device. A method that touches the engine before the
    // check fails on it, and the test reports that method.
    private static object EngineWithoutState()
    {
#if NETFRAMEWORK
        var engine = System.Runtime.Serialization.FormatterServices.GetUninitializedObject(typeof(DirectGpuTensorEngine));
#else
        var engine = System.Runtime.CompilerServices.RuntimeHelpers.GetUninitializedObject(typeof(DirectGpuTensorEngine));
#endif
        GC.SuppressFinalize(engine);
        return engine;
    }

    private static Exception? Call(object engine, MethodInfo definition)
    {
        var method = definition.MakeGenericMethod(typeof(double));
        try
        {
            method.Invoke(engine, new object?[method.GetParameters().Length]);
            return null;
        }
        catch (TargetInvocationException ex)
        {
            return ex.InnerException;
        }
    }

    [Fact]
    public void EveryDeviceOnlyMethod_RefusesDouble()
    {
        var methods = DeviceOnlyMethods();
        Assert.True(methods.Count >= 100, $"Only {methods.Count} device-only methods found; the search no longer matches them.");
        var engine = EngineWithoutState();
        var wrong = new List<string>();
        using (new GpuExecutionPolicyScope(GpuExecutionPolicy.Preserve))
        {
            foreach (var method in methods)
            {
                var thrown = Call(engine, method);
                if (thrown is not NotSupportedException || !thrown.Message.Contains("does not accept double"))
                    wrong.Add($"{method}: {thrown?.GetType().Name ?? "returned a result"}");
                else if (!thrown.Message.Contains("float") || !thrown.Message.Contains("CPU engine"))
                    wrong.Add($"{method}: the message does not name float and the CPU engine as the ways out");
            }
        }

        Assert.True(wrong.Count == 0,
            $"{wrong.Count} public device-only method(s) take double without refusing it. Make "
            + "ThrowIfDoubleHasNoCpuVersion<T>(nameof(Method)) the first statement of each:\n" + string.Join("\n", wrong));
    }

    [Fact]
    public void SpeedFirstPolicy_AcceptsDouble()
    {
        var engine = EngineWithoutState();
        using var policy = new GpuExecutionPolicyScope(GpuExecutionPolicy.Default);
        // The engine has no state, so each call still fails, but not because of the element type.
        var refused = DeviceOnlyMethods()
            .Where(m => Call(engine, m) is NotSupportedException ex && ex.Message.Contains("does not accept double"))
            .Select(m => m.Name).ToList();
        Assert.True(refused.Count == 0, "Refuse double although the caller chose speed: " + string.Join(", ", refused));
    }
}
