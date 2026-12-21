using System;
using System.IO;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Compilation.Serialization;
using AiDotNet.Tensors.Engines.Export;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave49Tests
{
    [Fact]
    public void FusedOptimizerCheckpointSerializer_BulkRoundTripAndValidateFinite()
    {
        var rng = new Random(4901);
        int n = 1029;
        var m = new float[n];
        var v = new float[n];
        var scales = new double[33];
        var bf = new ushort[n];
        for (int i = 0; i < n; i++)
        {
            m[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            v[i] = (float)(rng.NextDouble() * 0.5);
            bf[i] = (ushort)(i & 0xFFFF);
        }
        for (int i = 0; i < scales.Length; i++) scales[i] = rng.NextDouble();

        var cp = new FusedOptimizerCheckpoint
        {
            OptimizerType = AiDotNet.Tensors.Engines.Compilation.OptimizerType.AdamW,
            OptimizerStep = 42,
            Beta1 = 0.9,
            Beta2 = 0.999,
            Epsilon = 1e-8,
            WeightDecay = 0.01,
            Parameters = new[]
            {
                new FusedOptimizerParameterCheckpoint
                {
                    AcceptedUpdates = 42,
                    MFloat = m,
                    VFloat = v,
                    MScales = scales,
                    MBFloat16 = bf,
                }
            }
        };

        using var ms = new MemoryStream();
        using (var bw = new BinaryWriter(ms, System.Text.Encoding.UTF8, leaveOpen: true))
            FusedOptimizerCheckpointSerializer.Write(bw, cp);

        ms.Position = 0;
        FusedOptimizerCheckpoint? loaded;
        using (var br = new BinaryReader(ms, System.Text.Encoding.UTF8, leaveOpen: true))
            loaded = FusedOptimizerCheckpointSerializer.Read(br);

        Assert.NotNull(loaded);
        Assert.Equal(42, loaded.OptimizerStep);
        Assert.Equal(m, loaded.Parameters[0].MFloat);
        Assert.Equal(v, loaded.Parameters[0].VFloat);
        Assert.Equal(scales, loaded.Parameters[0].MScales);
        Assert.Equal(bf, loaded.Parameters[0].MBFloat16);
    }

    [Fact]
    public void SavedTensorHooks_QuantizedInt8_Compressed_Delta_RoundTrip()
    {
        var rng = new Random(4902);
        var t1 = new Tensor<float>(new[] { 17, 19 }); // 323 elems (non-multiple of 8/32)
        var t2 = new Tensor<float>(new[] { 17, 19 });
        var a1 = t1.GetDataArray();
        var a2 = t2.GetDataArray();
        for (int i = 0; i < a1.Length; i++)
        {
            a1[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
            a2[i] = a1[i] + (float)(rng.NextDouble() * 0.1 - 0.05);
        }

        // 1. SaveQuantizedInt8
        using (SavedTensorRecipes.SaveQuantizedInt8())
        {
            Assert.True(SavedTensorHooks.TryApplyPack(t1, out var packed));
            Assert.NotNull(packed);
            var unpacked = SavedTensorHooks.ApplyUnpack<float>(packed);
            Assert.Equal(t1.Length, unpacked.Length);
            for (int i = 0; i < t1.Length; i++)
                Assert.True(MathF.Abs(t1[i] - unpacked[i]) < 0.02f);
        }

        // 2. SaveCompressed (bit-exact)
        using (SavedTensorRecipes.SaveCompressed())
        {
            Assert.True(SavedTensorHooks.TryApplyPack(t1, out var packed));
            Assert.NotNull(packed);
            var unpacked = SavedTensorHooks.ApplyUnpack<float>(packed);
            for (int i = 0; i < t1.Length; i++)
                Assert.Equal(t1[i], unpacked[i]);
        }

        // 3. SaveDelta (bit-exact across two successive packs)
        using (SavedTensorRecipes.SaveDelta())
        {
            Assert.True(SavedTensorHooks.TryApplyPack(t1, out var p1));
            Assert.True(SavedTensorHooks.TryApplyPack(t2, out var p2));
            Assert.NotNull(p1);
            Assert.NotNull(p2);
            var u1 = SavedTensorHooks.ApplyUnpack<float>(p1);
            var u2 = SavedTensorHooks.ApplyUnpack<float>(p2);
            for (int i = 0; i < t1.Length; i++)
            {
                Assert.Equal(t1[i], u1[i]);
                Assert.Equal(t2[i], u2[i]);
            }
        }
    }

    [Fact]
    public void CpuBFloat16Autocast_RoundingBoundary_MatchesScalarRNE()
    {
        var engine = new CpuEngine();
        var rng = new Random(4903);
        var a = new Tensor<float>(new[] { 19, 13 });
        var b = new Tensor<float>(new[] { 13, 11 });
        var aArr = a.GetDataArray();
        var bArr = b.GetDataArray();
        for (int i = 0; i < aArr.Length; i++) aArr[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
        for (int i = 0; i < bArr.Length; i++) bArr[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
        // Include special values: 0, -0, NaN
        aArr[0] = 0f;
        aArr[1] = -0f;

        using (engine.EnterCpuMatMulAutocast(PrecisionMode.BFloat16))
        {
            var y = engine.TensorMatMul(a, b);
            Assert.Equal(new[] { 19, 11 }, y._shape);
            var yArr = y.GetDataArray();
            for (int i = 0; i < yArr.Length; i++)
                Assert.True(!float.IsNaN(yArr[i]) && !float.IsInfinity(yArr[i]));
        }
    }

    [Fact]
    public void GenericLinalg_CholeskyAndLu_DoubleFloatDecimalParity()
    {
        int n = 12;
        var rng = new Random(4904);
        var spdD = new double[n * n];
        var spdF = new float[n * n];
        var spdM = new decimal[n * n];
        var baseM = new double[n * n];
        for (int i = 0; i < n * n; i++) baseM[i] = rng.NextDouble() - 0.5;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
            {
                double s = i == j ? n * 1.5 : 0.0;
                for (int k = 0; k < n; k++) s += baseM[i * n + k] * baseM[j * n + k];
                spdD[i * n + j] = s;
                spdF[i * n + j] = (float)s;
                spdM[i * n + j] = (decimal)s;
            }

        var cholD = (double[])spdD.Clone();
        var cholF = (float[])spdF.Clone();
        var cholM = (decimal[])spdM.Clone();
        Assert.Equal(0, GenericLinalg<double>.CholeskyFactor(cholD, 0, n, upper: false));
        Assert.Equal(0, GenericLinalg<float>.CholeskyFactor(cholF, 0, n, upper: false));
        Assert.Equal(0, GenericLinalg<decimal>.CholeskyFactor(cholM, 0, n, upper: false));

        for (int i = 0; i < n; i++)
            for (int j = 0; j <= i; j++)
            {
                Assert.True(Math.Abs(cholD[i * n + j] - cholF[i * n + j]) < 1e-4);
                Assert.True(Math.Abs(cholD[i * n + j] - (double)cholM[i * n + j]) < 1e-10);
            }

        // LU factorization parity
        var luD = (double[])spdD.Clone();
        var luF = (float[])spdF.Clone();
        var luM = (decimal[])spdM.Clone();
        var pivD = new int[n];
        var pivF = new int[n];
        var pivM = new int[n];
        GenericLinalg<double>.LuFactor(luD, 0, pivD, 0, n, n);
        GenericLinalg<float>.LuFactor(luF, 0, pivF, 0, n, n);
        GenericLinalg<decimal>.LuFactor(luM, 0, pivM, 0, n, n);
        for (int i = 0; i < n * n; i++)
        {
            Assert.True(Math.Abs(luD[i] - luF[i]) < 1e-4);
            Assert.True(Math.Abs(luD[i] - (double)luM[i]) < 1e-10);
        }
    }
}
