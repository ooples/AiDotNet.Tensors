using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Every in-place op must advance the tensor's version. The version is what marks a cached device copy stale: an op
/// that writes the host values without advancing it leaves a GPU engine reading the old device buffer the next time a
/// device op consumes the tensor. CPU-only, so the contract is checked on every runner.
/// </summary>
public sealed class InPlaceOpsBumpTensorVersionTests
{
    private const int Rows = 6, Cols = 8;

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
            "BroadcastAdd[C]", "BroadcastAdd[1,C]", "BroadcastAdd[R,1]", "BroadcastAdd[R,C]",
            "Add", "Subtract", "Multiply", "MultiplyScalar",
            "Sigmoid", "ReLU", "Swish", "GELU", "Tanh", "Mish", "LeakyReLU",
        })
            yield return new object[] { op };
    }

    [Theory]
    [MemberData(nameof(Ops))]
    public void In_place_op_advances_the_tensor_version(string op)
    {
        var cpu = new CpuEngine();
        var a = Rand(1, Rows, Cols);
        Tensor<float> Other(params int[] shape) => Rand(17, shape);
        int before = a.Version;
        switch (op)
        {
            case "BroadcastAdd[C]": cpu.TensorBroadcastAddInPlace(a, Other(Cols)); break;
            case "BroadcastAdd[1,C]": cpu.TensorBroadcastAddInPlace(a, Other(1, Cols)); break;
            case "BroadcastAdd[R,1]": cpu.TensorBroadcastAddInPlace(a, Other(Rows, 1)); break;
            case "BroadcastAdd[R,C]": cpu.TensorBroadcastAddInPlace(a, Other(Rows, Cols)); break;
            case "Add": cpu.TensorAddInPlace(a, Other(Rows, Cols)); break;
            case "Subtract": cpu.TensorSubtractInPlace(a, Other(Rows, Cols)); break;
            case "Multiply": cpu.TensorMultiplyInPlace(a, Other(Rows, Cols)); break;
            case "MultiplyScalar": cpu.TensorMultiplyScalarInPlace(a, 2.5f); break;
            case "Sigmoid": cpu.SigmoidInPlace(a); break;
            case "ReLU": cpu.ReLUInPlace(a); break;
            case "Swish": cpu.SwishInPlace(a); break;
            case "GELU": cpu.GELUInPlace(a); break;
            case "Tanh": cpu.TanhInPlace(a); break;
            case "Mish": cpu.MishInPlace(a); break;
            case "LeakyReLU": cpu.LeakyReLUInPlace(a, 0.1f); break;
            default: throw new ArgumentOutOfRangeException(nameof(op), op, null);
        }

        Assert.True(a.Version > before, $"{op} wrote the tensor in place without advancing its version ({before} -> {a.Version}).");
    }
}
