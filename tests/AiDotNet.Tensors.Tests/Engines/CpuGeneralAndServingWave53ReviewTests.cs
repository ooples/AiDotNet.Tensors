using System;
using System.IO;
using System.Text;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Compilation.Serialization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra.Fft;
using AiDotNet.Tensors.NumericOperations;
using AiDotNet.Tensors.Serialization.HuggingFace;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Edge cases where the waves 28-53 fast paths must agree with their scalar reference: overflow ordering,
/// NaN handling, reciprocal overflow, unchecked span writes and crafted checkpoint lengths.
/// </summary>
public sealed class CpuGeneralAndServingWave53ReviewTests
{
    [Fact]
    public void BitAndBool_MultiplyAdd_FalseScalar_ReturnsX()
    {
        var bits = new BitOperations();
        var bitDst = new Bit[1];
        bits.MultiplyAdd(new[] { Bit.True }, new[] { Bit.False }, Bit.False, bitDst);
        Assert.Equal(Bit.True, bitDst[0]);

        var bools = new BoolOperations();
        var boolDst = new bool[1];
        bools.MultiplyAdd(new[] { true }, new[] { false }, false, boolDst);
        Assert.True(boolDst[0]);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(33)]
    [InlineData(64)]
    public void BitAndBool_VectorOps_RejectShortSpans(int n)
    {
        var bits = new BitOperations();
        var bx = new Bit[n];
        var bshort = new Bit[n - 1];   // one shorter than x
        Assert.Throws<ArgumentException>(() => bits.Add(bx, bx, new Bit[n - 1]));
        Assert.Throws<ArgumentException>(() => bits.Subtract(bx, bshort, new Bit[n]));
        Assert.Throws<ArgumentException>(() => bits.Multiply(bx, bx, new Bit[n - 1]));
        Assert.Throws<ArgumentException>(() => bits.Negate(bx, new Bit[n - 1]));
        Assert.Throws<ArgumentException>(() => bits.Dot(bx, bshort));

        var bools = new BoolOperations();
        var x = new bool[n];
        Assert.Throws<ArgumentException>(() => bools.Add(x, x, new bool[n - 1]));
        Assert.Throws<ArgumentException>(() => bools.Subtract(x, new bool[n - 1], new bool[n]));
        Assert.Throws<ArgumentException>(() => bools.Multiply(x, x, new bool[n - 1]));
        Assert.Throws<ArgumentException>(() => bools.Negate(x, new bool[n - 1]));
        Assert.Throws<ArgumentException>(() => bools.Dot(x, new bool[n - 1]));
        Assert.Throws<ArgumentException>(() => bools.Dot(x, new bool[n + 1]));
        Assert.Throws<ArgumentException>(() => bits.Dot(bx, new Bit[n + 1]));
    }

    [Theory]
    [InlineData(3)]    // scalar tail only
    [InlineData(67)]   // vector loop plus tail
    public void Bool_SubtractAndNegate_TreatAnyNonzeroByteAsTrue(int n)
    {
        var xBytes = new byte[n];
        var yBytes = new byte[n];
        for (int i = 0; i < n; i++)
        {
            xBytes[i] = (byte)(i % 3);         // 0, 1, 2
            yBytes[i] = (byte)(i / 3 % 3);
        }
        var x = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, bool>(xBytes);
        var y = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, bool>(yBytes);
        var ops = new BoolOperations();
        var difference = new bool[n];
        var negated = new bool[n];
        ops.Subtract(x, y, difference);
        ops.Negate(x, negated);

        // Compare the raw bytes, so a non-canonical true in the output is caught too.
        var differenceBytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(difference.AsSpan()).ToArray();
        var negatedBytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(negated.AsSpan()).ToArray();
        for (int i = 0; i < n; i++)
        {
            Assert.Equal((xBytes[i] != 0) != (yBytes[i] != 0) ? 1 : 0, differenceBytes[i]);
            Assert.Equal(xBytes[i] == 0 ? 1 : 0, negatedBytes[i]);
        }
    }

    [Fact]
    public void SmoothQuant_HugeRatio_StaysFiniteAndClamps()
    {
        var s = SmoothQuant.ComputeSmoothingFactor(new[] { 1e38f }, new[] { 1e-5f });
        Assert.Equal(1f / 1e-5f, s[0], 0);   // sqrt(1e43) clamps to 1/eps instead of falling back to 1
    }

    [Fact]
    public void SmoothQuant_ApplyToActivations_ReciprocalOverflow_DividesDirectly()
    {
        var act = new[] { 1e-40f, 1e-40f };
        SmoothQuant.ApplyToActivations(act, batch: 2, inC: 1, smoothingFactor: new[] { 1e-40f });
        Assert.Equal(1f, act[0], 3);
        Assert.Equal(1f, act[1], 3);
    }

    [Fact]
    public void SmoothQuant_ApplyToActivations_ProductOverflow_DividesDirectly()
    {
        var act = new[] { 3.57730144e31f, 3.57730144e31f };
        SmoothQuant.ApplyToActivations(act, batch: 2, inC: 1, smoothingFactor: new[] { 1.05127448e-7f });
        float expected = 3.57730144e31f / 1.05127448e-7f;
        Assert.False(float.IsInfinity(act[0]));
        Assert.Equal(expected, act[0]);
        Assert.Equal(expected, act[1]);
    }

    [Fact]
    public void Windows_SubnormalWidth_KeepsCenterAtOne()
    {
        var g = Windows.Gaussian<double>(2, 1e-310);
        Assert.Equal(1.0, g[1]);
        Assert.Equal(0.0, g[0]);
        var e = Windows.Exponential<double>(3, tau: 1e-310, periodic: false);
        Assert.Equal(1.0, e[1]);
        Assert.Equal(0.0, e[0]);
    }

    [Fact]
    public unsafe void HardSwish_NearMaxFloat_DoesNotOverflow()
    {
        const int n = 41;   // a 32-wide block, an 8-wide block and a scalar tail
        var input = new float[n];
        var output = new float[n];
        for (int i = 0; i < n; i++) input[i] = (i % 2 == 0 ? 1f : -1f) * 3e38f;
        fixed (float* pIn = input)
        fixed (float* pOut = output)
            SimdKernels.HardSwishUnsafe(pIn, pOut, n);
        for (int i = 0; i < n; i++)
            Assert.Equal(input[i] > 0 ? input[i] : 0f, output[i]);
    }

    [Fact]
    public void FusedScaledSoftmax_HugeIdenticalLogits_Uniform()
    {
        const int n = 9;   // one AVX block plus a scalar tail
        var input = new float[n];
        for (int i = 0; i < n; i++) input[i] = 1e10f;
        var output = new float[n];
        CpuFusedOperations.FusedScaledSoftmax(input, output, 1, n, 0.1f);
        for (int i = 0; i < n; i++) Assert.Equal(1f / n, output[i], 4);
    }

    [Fact]
    public void FusedRowKernels_RejectShortBuffers()
    {
        var x = new float[8];
        var p = new float[8];
        Assert.Throws<ArgumentException>(() => CpuFusedOperations.FusedResidualLayerNorm(x, x, p, p, new float[1], 1, 8, 1e-5f));
        Assert.Throws<ArgumentException>(() => CpuFusedOperations.FusedResidualLayerNorm(x, new float[1], p, p, new float[8], 1, 8, 1e-5f));
        Assert.Throws<ArgumentException>(() => CpuFusedOperations.FusedScaledSoftmax(x, new float[1], 1, 8, 1f));
    }

    [Fact]
    public void SequentialLr_CraftedChildLength_RejectedWithoutAllocating()
    {
        int[] ints = { 1, (int)FusedLrScheduleKind.Constant, 0, int.MaxValue };
        Assert.Throws<ArgumentOutOfRangeException>(() => SequentialLr.FromCheckpoint(Array.Empty<double>(), ints, 0));
        // A header cut off before its three fields is rejected too, not read out of range.
        Assert.Throws<ArgumentOutOfRangeException>(() => SequentialLr.FromCheckpoint(Array.Empty<double>(), new[] { 1, 1 }, 0));
    }

    [Fact]
    public unsafe void RMSpropCentered_LargeGradient_VectorLanesMatchScalarTail()
    {
        const int n = 9;
        var param = new float[n];
        var grad = new float[n];
        var v = new float[n];
        var gAvg = new float[n];
        for (int i = 0; i < n; i++) grad[i] = 3e19f;   // g*g overflows float; (1-rho)*g*g does not
        fixed (float* pp = param)
        fixed (float* pg = grad)
        fixed (float* pv = v)
        fixed (float* pa = gAvg)
            FusedOptimizer.RMSpropCenteredUpdate(pp, pg, pv, pa, n, 1e-3f, 0.99f, 1e-8f);
        for (int i = 0; i < n; i++)
        {
            Assert.False(float.IsInfinity(v[i]), $"v[{i}] overflowed");
            Assert.Equal(v[n - 1], v[i], v[n - 1] * 1e-6f);
            Assert.Equal(param[n - 1], param[i], Math.Abs(param[n - 1]) * 1e-5f);
        }
    }

    [Fact]
    public void FusedOptimizerCheckpoint_StateLargerThanOneBulkChunk_RoundTripsExactly()
    {
        // 300,001 floats = 1.2 MB of Adam moment state per array: several bulk chunks plus a partial one.
        const int n = 300_001;
        var data = new float[n];
        for (int i = 0; i < n; i++) data[i] = (i % 97) * 0.01f - 0.5f;
        var engine = new CpuEngine();
        var weight = new Tensor<float>(data, new[] { n });
        ICompiledTrainingPlan<float> plan;
        using (var scope = GraphMode.Enable())
        {
            engine.ReduceSum(engine.TensorMultiply(weight, weight), null);
            plan = scope.CompileTraining(new[] { weight });
        }
        using (plan)
        {
            plan.ConfigureOptimizer(OptimizerType.Adam, 0.01f, 0.9f, 0.999f, 1e-8f, 0f);
            plan.Step();
            var checkpoint = Assert.IsType<FusedOptimizerCheckpoint>(
                Assert.IsType<CompiledTrainingPlan<float>>(plan).CaptureFusedOptimizerCheckpoint());

            using var stream = new MemoryStream();
            using (var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true))
                FusedOptimizerCheckpointSerializer.Write(writer, checkpoint);
            stream.Position = 0;
            using var reader = new BinaryReader(stream);
            var restored = FusedOptimizerCheckpointSerializer.Read(reader);
            Assert.NotNull(restored);
            Assert.Equal(stream.Length, stream.Position);
            for (int p = 0; p < checkpoint.Parameters.Length; p++)
            {
                Assert.Equal(checkpoint.Parameters[p].MFloat, restored!.Parameters[p].MFloat);
                Assert.Equal(checkpoint.Parameters[p].VFloat, restored.Parameters[p].VFloat);
            }
            Assert.Contains(checkpoint.Parameters, s => s.MFloat is { Length: n });
        }
    }

    [Fact]
    public void HfConfig_Load_Utf16WithBom_Parses()
    {
        string path = Path.Combine(Path.GetTempPath(), "hfcfg-utf16-" + Guid.NewGuid().ToString("N") + ".json");
        try
        {
            File.WriteAllText(path, "{\"model_type\":\"llama\",\"hidden_size\":64}", new UnicodeEncoding(false, true));
            var cfg = HfConfig.Load(path);
            Assert.Equal("llama", cfg.ModelType);
            Assert.Equal(64, cfg.HiddenSize);

            File.WriteAllText(path, "{\"model_type\":\"gpt2\"}", new UTF8Encoding(true));
            Assert.Equal("gpt2", HfConfig.Load(path).ModelType);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

#if NET5_0_OR_GREATER
    [Fact]
    public void BFloat16_Silu_HugeNegative_SaturatesToZeroLikeScalar()
    {
        var x = new BFloat16[9];
        for (int i = 0; i < x.Length; i++) x[i] = BFloat16.MinValue;
        var dst = new BFloat16[9];
        BFloat16Kernels.Silu(x, dst);
        for (int i = 0; i < dst.Length; i++) Assert.Equal(0f, (float)dst[i]);

        // Just below the sigmoid approximation's clamp the scalar result is tiny but representable; every lane
        // (vector block and tail) must keep it.
        for (int i = 0; i < x.Length; i++) x[i] = BFloat16.FromFloat(-88f);
        BFloat16Kernels.Silu(x, dst);
        float tail = (float)dst[8];
        Assert.True(tail < 0f, $"scalar tail {tail}");
        for (int i = 0; i < dst.Length; i++) Assert.Equal(tail, (float)dst[i]);
    }

    [Fact]
    public void BFloat16_Matmul_ZeroActivationTimesNaNWeight_IsNaN()
    {
        var a = new[] { BFloat16.FromFloat(0f) };
        var b = new[] { BFloat16.FromFloat(float.NaN) };
        var c = new BFloat16[1];
        BFloat16Kernels.Matmul(a, 1, b, 1, c, 1, 1, 1, 1);
        Assert.True(float.IsNaN((float)c[0]));
    }
#endif
}
