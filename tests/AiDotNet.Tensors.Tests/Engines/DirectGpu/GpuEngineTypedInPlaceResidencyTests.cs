using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// In-place and "Into" members called on a <see cref="DirectGpuTensorEngine"/>-typed reference bind to the public
/// <see cref="CpuEngine"/> method (the GPU engine implements <see cref="IEngine"/> explicitly). Those host kernels
/// must still leave a GPU-resident destination holding the written values: a host write that does not mark the
/// device copy stale was lost on the next read.
/// </summary>
[Collection("VulkanGlobalState")]
public sealed class GpuEngineTypedInPlaceResidencyTests : IClassFixture<DirectGpuTensorEngineTestFixture>
{
    private readonly DirectGpuTensorEngineTestFixture _fixture;
    public GpuEngineTypedInPlaceResidencyTests(DirectGpuTensorEngineTestFixture fixture) => _fixture = fixture;

    private static Tensor<float> Host(int seed, params int[] shape)
    {
        var rng = new Random(seed);
        var t = new Tensor<float>(shape);
        for (int i = 0; i < t.Length; i++) t.SetFlat(i, (float)(rng.NextDouble() * 4.0 - 2.0));
        return t;
    }

    /// <summary>A destination whose authoritative copy is on the device (a deferred GPU result filled with 7).</summary>
    private static Tensor<float> Resident(DirectGpuTensorEngine gpu, params int[] shape)
        => gpu.TensorAddScalar(new Tensor<float>(shape), 7f);

    public static TheoryData<string> Ops => new()
    {
        "TensorSetSliceAxis", "TensorSetSlice", "TensorAddInto", "TensorSubtractInto", "TensorMultiplyInto",
        "TensorMultiplyScalarInto", "TensorMultiplyScalarInPlace", "TensorBroadcastAddInPlace", "ReLUInto",
        "SigmoidInto", "TanhInto", "SwishInto", "MishInto", "GELUInto", "LeakyReLUInto", "SoftmaxInto",
        "LogSoftmaxInto", "TransposeInto", "ConcatInto", "MatMulInto",
    };

    [SkippableTheory]
    [MemberData(nameof(Ops))]
    public void GpuTypedCall_WritesIntoResidentDestination(string op)
    {
        Skip.IfNot(_fixture.IsAvailable, "No GPU device.");
        var gpu = _fixture.Engine!;
        var cpu = new CpuEngine();
        var a = Host(1, 4, 6);
        var b = Host(2, 4, 6);
        var row = Host(3, 6);
        var m = Host(4, 6, 5);

        Tensor<float> expected, dst;
        switch (op)
        {
            case "TensorSetSliceAxis":
                expected = cpu.TensorAddScalar(new Tensor<float>(new[] { 4, 6 }), 7f); cpu.TensorSetSliceAxis(expected, row, 0, 2);
                dst = Resident(gpu, 4, 6); gpu.TensorSetSliceAxis(dst, row, 0, 2); break;
            case "TensorSetSlice":
                var patch = Host(5, 2, 6);
                expected = cpu.TensorAddScalar(new Tensor<float>(new[] { 4, 6 }), 7f); expected = cpu.TensorSetSlice(expected, patch, new[] { 1, 0 });
                dst = Resident(gpu, 4, 6); var ret = gpu.TensorSetSlice(dst, patch, new[] { 1, 0 });
                Assert.Equal(expected.ToArray(), ret.ToArray());
                if (!ReferenceEquals(ret, dst)) return;
                break;
            case "TensorAddInto":
                expected = new Tensor<float>(new[] { 4, 6 }); cpu.TensorAddInto(expected, a, b);
                dst = Resident(gpu, 4, 6); gpu.TensorAddInto(dst, a, b); break;
            case "TensorSubtractInto":
                expected = new Tensor<float>(new[] { 4, 6 }); cpu.TensorSubtractInto(expected, a, b);
                dst = Resident(gpu, 4, 6); gpu.TensorSubtractInto(dst, a, b); break;
            case "TensorMultiplyInto":
                expected = new Tensor<float>(new[] { 4, 6 }); cpu.TensorMultiplyInto(expected, a, b);
                dst = Resident(gpu, 4, 6); gpu.TensorMultiplyInto(dst, a, b); break;
            case "TensorMultiplyScalarInto":
                expected = new Tensor<float>(new[] { 4, 6 }); cpu.TensorMultiplyScalarInto(expected, a, 3f);
                dst = Resident(gpu, 4, 6); gpu.TensorMultiplyScalarInto(dst, a, 3f); break;
            case "TensorMultiplyScalarInPlace":
                expected = cpu.TensorAddScalar(new Tensor<float>(new[] { 4, 6 }), 7f); cpu.TensorMultiplyScalarInPlace(expected, 3f);
                dst = Resident(gpu, 4, 6); gpu.TensorMultiplyScalarInPlace(dst, 3f); break;
            case "TensorBroadcastAddInPlace":
                expected = cpu.TensorAddScalar(new Tensor<float>(new[] { 4, 6 }), 7f); cpu.TensorBroadcastAddInPlace(expected, row);
                dst = Resident(gpu, 4, 6); gpu.TensorBroadcastAddInPlace(dst, row); break;
            case "ReLUInto":
                expected = new Tensor<float>(new[] { 4, 6 }); cpu.ReLUInto(expected, a);
                dst = Resident(gpu, 4, 6); gpu.ReLUInto(dst, a); break;
            case "SigmoidInto":
                expected = new Tensor<float>(new[] { 4, 6 }); cpu.SigmoidInto(expected, a);
                dst = Resident(gpu, 4, 6); gpu.SigmoidInto(dst, a); break;
            case "TanhInto":
                expected = new Tensor<float>(new[] { 4, 6 }); cpu.TanhInto(expected, a);
                dst = Resident(gpu, 4, 6); gpu.TanhInto(dst, a); break;
            case "SwishInto":
                expected = new Tensor<float>(new[] { 4, 6 }); cpu.SwishInto(expected, a);
                dst = Resident(gpu, 4, 6); gpu.SwishInto(dst, a); break;
            case "MishInto":
                expected = new Tensor<float>(new[] { 4, 6 }); cpu.MishInto(expected, a);
                dst = Resident(gpu, 4, 6); gpu.MishInto(dst, a); break;
            case "GELUInto":
                expected = new Tensor<float>(new[] { 4, 6 }); cpu.GELUInto(expected, a);
                dst = Resident(gpu, 4, 6); gpu.GELUInto(dst, a); break;
            case "LeakyReLUInto":
                expected = new Tensor<float>(new[] { 4, 6 }); cpu.LeakyReLUInto(expected, a, 0.1f);
                dst = Resident(gpu, 4, 6); gpu.LeakyReLUInto(dst, a, 0.1f); break;
            case "SoftmaxInto":
                expected = new Tensor<float>(new[] { 4, 6 }); cpu.SoftmaxInto(expected, a, 1);
                dst = Resident(gpu, 4, 6); gpu.SoftmaxInto(dst, a, 1); break;
            case "LogSoftmaxInto":
                expected = new Tensor<float>(new[] { 4, 6 }); cpu.LogSoftmaxInto(expected, a, 1);
                dst = Resident(gpu, 4, 6); gpu.LogSoftmaxInto(dst, a, 1); break;
            case "TransposeInto":
                expected = new Tensor<float>(new[] { 6, 4 }); cpu.TransposeInto(expected, a, new[] { 1, 0 });
                dst = Resident(gpu, 6, 4); gpu.TransposeInto(dst, a, new[] { 1, 0 }); break;
            case "ConcatInto":
                expected = new Tensor<float>(new[] { 8, 6 }); cpu.ConcatInto(expected, new[] { a, b }, 0);
                dst = Resident(gpu, 8, 6); gpu.ConcatInto(dst, new[] { a, b }, 0); break;
            case "MatMulInto":
                expected = new Tensor<float>(new[] { 4, 5 }); cpu.MatMulInto(expected, a, m);
                dst = Resident(gpu, 4, 5); gpu.MatMulInto(dst, a, m); break;
            default: throw new ArgumentOutOfRangeException(nameof(op), op, null);
        }

        var want = expected.ToArray();
        var got = dst.ToArray();
        Assert.Equal(want.Length, got.Length);
        for (int i = 0; i < want.Length; i++)
            Assert.True(Math.Abs(want[i] - got[i]) <= 1e-5f * Math.Max(1f, Math.Abs(want[i])),
                $"{op}: element {i} is {got[i]}, expected {want[i]} (7 means the host write was lost).");
    }

    [SkippableFact]
    public void GpuTypedRandomInto_OverwritesResidentDestination()
    {
        Skip.IfNot(_fixture.IsAvailable, "No GPU device.");
        var gpu = _fixture.Engine!;
        var uniform = Resident(gpu, 64, 64);
        gpu.TensorRandomUniformRangeInto(uniform, -1f, 1f, 5);
        var u = uniform.ToArray();
        Assert.All(u, v => Assert.InRange(v, -1f, 1f));

        var normal = Resident(gpu, 64, 64);
        gpu.TensorRandomNormalInto(normal, 0f, 1f);
        var n = normal.ToArray();
        double mean = n.Average();
        Assert.True(Math.Abs(mean) < 0.1, $"normal mean {mean}: the resident 7s were not overwritten.");
    }
}
