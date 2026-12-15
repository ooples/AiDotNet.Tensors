using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.CpuJit;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.NumericOperations;
using Xunit;
#if NET8_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif

namespace AiDotNet.Tensors.Tests.Engines.Simd;

/// <summary>
/// Sigmoid (and the activations built on it or on a clamped exp) must propagate NaN and saturate
/// +/-infinity, as PyTorch does: sigmoid(NaN) = NaN, sigmoid(+inf) = 1, sigmoid(-inf) = 0.
/// </summary>
/// <remarks>
/// x86 MINPS/MAXPS return their SECOND operand when either operand is NaN. A clamp written as
/// <c>max(x, lo)</c> therefore turns NaN into <c>lo</c>; the runtime-emitted AVX2 sigmoid kernel
/// clamped <c>-x</c> that way and returned sigmoid(NaN) = 1. Every length below is tested with the
/// special values at the head, in the middle and in the tail, so the 32-wide unrolled loop, the
/// 8-wide remainder loop, the runtime JIT kernel (length 64 and up) and the scalar tail are each hit.
/// </remarks>
public sealed class SigmoidNonFiniteTests
{
    private static readonly float[] Specials =
    {
        float.NaN, float.PositiveInfinity, float.NegativeInfinity, 100f, -100f, 0f, 20.5f, -20.5f, 88.9f, -88.9f,
    };

    public static readonly TheoryData<int> Lengths = new() { 1, 7, 8, 33, 64, 100, 257 };

    private static float[] BuildInput(int length, int offset)
    {
        var input = new float[length];
        for (int i = 0; i < length; i++) input[i] = (i % 5) * 0.25f - 0.5f;
        // Place one special value at a position that walks through head, body and tail.
        input[offset % length] = Specials[offset % Specials.Length];
        return input;
    }

    private static void AssertSigmoid(float x, float actual, string where)
    {
        if (float.IsNaN(x))
        {
            Assert.True(float.IsNaN(actual), $"{where}: sigmoid(NaN) returned {actual:R}, expected NaN");
            return;
        }

        double expected = 1.0 / (1.0 + Math.Exp(-(double)x));
        Assert.False(float.IsNaN(actual), $"{where}: sigmoid({x:R}) returned NaN");
        Assert.True(Math.Abs(actual - expected) <= 1e-6, $"{where}: sigmoid({x:R}) = {actual:R}, expected {expected:R}");
    }

    private static void CheckAllPositions(int length, Action<float[], float[]> sigmoid, string name)
    {
        // Every position is tried for every special value (small lengths), or a spread of
        // positions (large ones), so lanes in every code path see each special value.
        int step = length <= 40 ? 1 : 3;
        foreach (var special in Specials)
        {
            for (int pos = 0; pos < length; pos += step)
            {
                var input = new float[length];
                for (int i = 0; i < length; i++) input[i] = (i % 5) * 0.25f - 0.5f;
                input[pos] = special;
                var output = new float[length];
                sigmoid(input, output);
                for (int i = 0; i < length; i++)
                    AssertSigmoid(input[i], output[i], $"{name} length {length} index {i}");
            }
        }
    }

    [Theory]
    [MemberData(nameof(Lengths))]
    public void CpuEngineSigmoid_PropagatesNaN_AndSaturatesInfinity(int length)
    {
        var engine = new CpuEngine();
        CheckAllPositions(length, (input, output) =>
        {
            var result = engine.Sigmoid(new Tensor<float>(input, new[] { length })).ToArray();
            Array.Copy(result, output, length);
        }, "CpuEngine.Sigmoid");
    }

    [Theory]
    [MemberData(nameof(Lengths))]
    public void SimdKernelsSigmoidSpan_PropagatesNaN(int length)
        => CheckAllPositions(length, (input, output) => SimdKernels.Sigmoid(input, output), "SimdKernels.Sigmoid");

    [Theory]
    [MemberData(nameof(Lengths))]
    public unsafe void SimdKernelsSigmoidUnsafe_PropagatesNaN(int length)
        => CheckAllPositions(length, (input, output) =>
        {
            fixed (float* pi = input) fixed (float* po = output) SimdKernels.SigmoidUnsafe(pi, po, length);
        }, "SimdKernels.SigmoidUnsafe");

    [Theory]
    [MemberData(nameof(Lengths))]
    public unsafe void CpuSigmoidKernel_PropagatesNaN(int length)
        => CheckAllPositions(length, (input, output) =>
        {
            fixed (float* pi = input) fixed (float* po = output) CpuSigmoidKernel.Execute(pi, po, length);
        }, "CpuSigmoidKernel");

    [Theory]
    [MemberData(nameof(Lengths))]
    public unsafe void RuntimeJitSigmoidKernel_PropagatesNaN(int length)
    {
        int jitLength = length & ~7;
        if (jitLength == 0 || !CpuJitSelfTest.IsVerified) return;
        var kernel = CpuJitKernels.GetSigmoidKernel(jitLength);
        CheckAllPositions(jitLength, (input, output) =>
        {
            fixed (float* pi = input) fixed (float* po = output) kernel(pi, po, jitLength);
        }, "CpuJitKernels.Sigmoid");
    }

    [Theory]
    [MemberData(nameof(Lengths))]
    public unsafe void PadeSigmoidArray_PropagatesNaN(int length)
        => CheckAllPositions(length, (input, output) =>
        {
            fixed (float* pi = input) fixed (float* po = output) PadeSigmoid.SigmoidArray(pi, po, length);
        }, "PadeSigmoid.SigmoidArray");

#if !NET5_0_OR_GREATER
    [Theory]
    [MemberData(nameof(Lengths))]
    public void VectorBridgeSigmoid_PropagatesNaN(int length)
        => CheckAllPositions(length, (input, output) => SystemNumericsVectorBridge.Sigmoid(input, output), "SystemNumericsVectorBridge.Sigmoid");
#endif

    [Fact]
    public void ScalarPadeSigmoid_PropagatesNaN_AndSaturates()
    {
        foreach (var x in Specials)
            AssertSigmoid(x, PadeSigmoid.Sigmoid(x), "PadeSigmoid.Sigmoid");
        // The scalar clamp used to be +/-20, so the scalar tail saturated at sigmoid(-20) = 2.06e-9
        // while the vector lanes continued to ~0: the same input gave different answers by position.
        Assert.True(PadeSigmoid.Sigmoid(-30f) < 1e-12f, $"sigmoid(-30) = {PadeSigmoid.Sigmoid(-30f):R}");
    }

#if NET8_0_OR_GREATER
    [Fact]
    public void Sigmoid8_And_Sigmoid16_PropagateNaN()
    {
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            for (int start = 0; start < Specials.Length; start += 8)
            {
                var lanes = new float[8];
                for (int l = 0; l < 8; l++) lanes[l] = Specials[(start + l) % Specials.Length];
                var r = PadeSigmoid.Sigmoid8(Vector256.Create(lanes));
                for (int l = 0; l < 8; l++) AssertSigmoid(lanes[l], r.GetElement(l), "Sigmoid8");
            }
        }

        if (Avx512F.IsSupported)
        {
            var lanes = new float[16];
            for (int l = 0; l < 16; l++) lanes[l] = Specials[l % Specials.Length];
            var r = PadeSigmoid.Sigmoid16(Vector512.Create(lanes));
            for (int l = 0; l < 16; l++) AssertSigmoid(lanes[l], r.GetElement(l), "Sigmoid16");
        }
    }
#endif

    [Theory]
    [MemberData(nameof(Lengths))]
    public void CpuEngineSwish_PropagatesNaN(int length)
    {
        var engine = new CpuEngine();
        var input = BuildInput(length, 0);
        input[0] = float.NaN;
        input[length - 1] = length > 1 ? float.PositiveInfinity : float.NaN;
        var output = engine.Swish(new Tensor<float>(input, new[] { length })).ToArray();
        Assert.True(float.IsNaN(output[0]), $"swish(NaN) = {output[0]:R}");
        if (length > 1) Assert.True(float.IsPositiveInfinity(output[length - 1]), $"swish(+inf) = {output[length - 1]:R}");
    }

    [Theory]
    [MemberData(nameof(Lengths))]
    public void CpuEngineGelu_PropagatesNaN(int length)
    {
        var engine = new CpuEngine();
        var input = BuildInput(length, 0);
        input[length / 2] = float.NaN;
        var output = engine.GELU(new Tensor<float>(input, new[] { length })).ToArray();
        Assert.True(float.IsNaN(output[length / 2]), $"gelu(NaN) = {output[length / 2]:R}");

        var inputD = new double[length];
        for (int i = 0; i < length; i++) inputD[i] = input[i];
        var outputD = engine.GELU(new Tensor<double>(inputD, new[] { length })).ToArray();
        Assert.True(double.IsNaN(outputD[length / 2]), $"gelu<double>(NaN) = {outputD[length / 2]:R}");
    }

    [Theory]
    [MemberData(nameof(Lengths))]
    public void DoubleSigmoidAndTanh_PropagateNaN(int length)
    {
        var engine = new CpuEngine();
        var input = new double[length];
        for (int i = 0; i < length; i++) input[i] = (i % 5) * 0.25 - 0.5;
        input[length / 2] = double.NaN;
        var sig = engine.Sigmoid(new Tensor<double>(input, new[] { length })).ToArray();
        var tanh = engine.Tanh(new Tensor<double>(input, new[] { length })).ToArray();
        Assert.True(double.IsNaN(sig[length / 2]), $"sigmoid<double>(NaN) = {sig[length / 2]:R}");
        Assert.True(double.IsNaN(tanh[length / 2]), $"tanh<double>(NaN) = {tanh[length / 2]:R}");

        var tanhSpan = new double[length];
        SimdKernels.Tanh(input, tanhSpan);
        Assert.True(double.IsNaN(tanhSpan[length / 2]), $"SimdKernels.Tanh<double>(NaN) = {tanhSpan[length / 2]:R}");
        var geluSpan = new double[length];
        SimdKernels.GELU(input, geluSpan);
        Assert.True(double.IsNaN(geluSpan[length / 2]), $"SimdKernels.GELU<double>(NaN) = {geluSpan[length / 2]:R}");
    }

    [Theory]
    [MemberData(nameof(Lengths))]
    public void FloatTanh_PropagatesNaN(int length)
    {
        var engine = new CpuEngine();
        var input = BuildInput(length, 0);
        input[length / 2] = float.NaN;
        var tanh = engine.Tanh(new Tensor<float>(input, new[] { length })).ToArray();
        Assert.True(float.IsNaN(tanh[length / 2]), $"tanh(NaN) = {tanh[length / 2]:R}");
    }
}
