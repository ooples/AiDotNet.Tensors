using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// Every in-place op applied to a tensor whose current values live on the device (a GPU matmul result) must change the
/// values the caller reads back, whether the op is reached through <see cref="IEngine"/> or through a
/// <see cref="CpuEngine"/>-typed reference to the GPU engine (the way <see cref="CpuEngine"/>'s own composite ops call
/// it). A broadcast add used to write only the host copy on the second route, so the device values never got the bias.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class InPlaceOnDeviceResidentTensorTests
{
    private const int Rows = 6, Inner = 5, Cols = 8;

    private static bool RequireGpu =>
        string.Equals(Environment.GetEnvironmentVariable("AIDOTNET_REQUIRE_GPU_TESTS"), "1", StringComparison.Ordinal);

    private static DirectGpuTensorEngine? Gpu()
    {
        DirectGpuTensorEngine gpu;
        try
        {
            gpu = new DirectGpuTensorEngine();
        }
        catch (Exception e) when (!RequireGpu)
        {
            Skip.If(true, "No GPU backend: " + e.Message);
            return null;
        }

        if (RequireGpu) Assert.True(gpu.IsGpuAvailable, "The required GPU backend failed to initialize.");
        if (!gpu.IsGpuAvailable)
        {
            gpu.Dispose();
            Skip.If(true, "No GPU available.");
            return null;
        }

        return gpu;
    }

    private static Tensor<float> Rand(int seed, params int[] shape)
    {
        var rng = new Random(seed);
        var t = new Tensor<float>(shape);
        var d = t.GetDataArray();
        for (int i = 0; i < d.Length; i++) d[i] = (float)(rng.NextDouble() * 2 - 1);
        return t;
    }

    public static IEnumerable<object[]> Ops()
    {
        foreach (var op in new[]
        {
            "BroadcastAdd[C]", "BroadcastAdd[1,C]", "BroadcastAdd[R,1]", "BroadcastAdd[R,C]", "BroadcastAdd[1,C,1,1]",
            "Add", "Subtract", "Multiply", "MultiplyScalar",
            "Sigmoid", "ReLU", "Swish", "GELU", "Tanh", "Mish", "LeakyReLU",
        })
        {
            yield return new object[] { op, true };
            yield return new object[] { op, false };
        }
    }

    private static void Apply(IEngine viaInterface, CpuEngine viaClass, bool useInterface, string op, Tensor<float> a)
    {
        Tensor<float> Other(params int[] shape) => Rand(17, shape);
        switch (op)
        {
            case "BroadcastAdd[C]": Run(e => e.TensorBroadcastAddInPlace(a, Other(Cols)), c => c.TensorBroadcastAddInPlace(a, Other(Cols))); break;
            case "BroadcastAdd[1,C]": Run(e => e.TensorBroadcastAddInPlace(a, Other(1, Cols)), c => c.TensorBroadcastAddInPlace(a, Other(1, Cols))); break;
            case "BroadcastAdd[R,1]": Run(e => e.TensorBroadcastAddInPlace(a, Other(Rows, 1)), c => c.TensorBroadcastAddInPlace(a, Other(Rows, 1))); break;
            case "BroadcastAdd[R,C]": Run(e => e.TensorBroadcastAddInPlace(a, Other(Rows, Cols)), c => c.TensorBroadcastAddInPlace(a, Other(Rows, Cols))); break;
            case "BroadcastAdd[1,C,1,1]":
                // [R, C] viewed as [R/2, 2, C/4, 4] so the per-channel pattern applies to a device matmul result.
                var a4 = a.Reshape(Rows / 2, 2, Cols / 4, 4);
                Run(e => e.TensorBroadcastAddInPlace(a4, Other(1, 2, 1, 1)), c => c.TensorBroadcastAddInPlace(a4, Other(1, 2, 1, 1)));
                break;
            case "Add": Run(e => e.TensorAddInPlace(a, Other(Rows, Cols)), c => c.TensorAddInPlace(a, Other(Rows, Cols))); break;
            case "Subtract": Run(e => e.TensorSubtractInPlace(a, Other(Rows, Cols)), c => c.TensorSubtractInPlace(a, Other(Rows, Cols))); break;
            case "Multiply": Run(e => e.TensorMultiplyInPlace(a, Other(Rows, Cols)), c => c.TensorMultiplyInPlace(a, Other(Rows, Cols))); break;
            case "MultiplyScalar": Run(e => e.TensorMultiplyScalarInPlace(a, 2.5f), c => c.TensorMultiplyScalarInPlace(a, 2.5f)); break;
            case "Sigmoid": Run(e => e.SigmoidInPlace(a), c => c.SigmoidInPlace(a)); break;
            case "ReLU": Run(e => e.ReLUInPlace(a), c => c.ReLUInPlace(a)); break;
            case "Swish": Run(e => e.SwishInPlace(a), c => c.SwishInPlace(a)); break;
            case "GELU": Run(e => e.GELUInPlace(a), c => c.GELUInPlace(a)); break;
            case "Tanh": Run(e => e.TanhInPlace(a), c => c.TanhInPlace(a)); break;
            case "Mish": Run(e => e.MishInPlace(a), c => c.MishInPlace(a)); break;
            case "LeakyReLU": Run(e => e.LeakyReLUInPlace(a, 0.1f), c => c.LeakyReLUInPlace(a, 0.1f)); break;
            default: throw new ArgumentOutOfRangeException(nameof(op), op, null);
        }

        void Run(Action<IEngine> interfaceCall, Action<CpuEngine> classCall)
        {
            if (useInterface) interfaceCall(viaInterface);
            else classCall(viaClass);
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Ops))]
    public void In_place_op_changes_the_values_of_a_device_resident_tensor(string op, bool throughInterface)
    {
        using var gpu = Gpu();
        if (gpu is null) return;
        var cpu = new CpuEngine();
        var left = Rand(1, Rows, Inner);
        var right = Rand(2, Inner, Cols);

        var want = cpu.TensorMatMul(left, right);
        Apply(cpu, cpu, throughInterface, op, want);

        var got = gpu.TensorMatMul(gpu.UploadToGpu(left, AiDotNet.Tensors.Engines.Gpu.GpuTensorRole.Input),
            gpu.UploadToGpu(right, AiDotNet.Tensors.Engines.Gpu.GpuTensorRole.Weight));
        Apply(gpu, gpu, throughInterface, op, got);

        // Read twice: through a device op that consumes the tensor's device buffer (where a host-only write leaves the
        // old values), and on the host.
        var zeros = gpu.UploadToGpu(new Tensor<float>(new[] { Rows, Cols }), AiDotNet.Tensors.Engines.Gpu.GpuTensorRole.Input);
        var throughDevice = gpu.TensorAdd(got, zeros);
        var w = want.ToArray();
        Compare(w, throughDevice.ToArray(), "read through a device op");
        Compare(w, got.ToArray(), "read on the host");

        void Compare(float[] expected, float[] actual, string route)
        {
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++)
                Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-4f + 1e-4f * Math.Abs(expected[i]),
                    $"{op} ({(throughInterface ? "IEngine" : "CpuEngine reference")}, {route}): element {i} is {actual[i]}, expected {expected[i]}.");
        }
    }
}
