// Copyright (c) CrowdTrainer LLC. All rights reserved.

#nullable enable

using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>A mock device that also has matrix-core GEMMs (the proxy forwards those members to a fake).</summary>
internal interface IMatrixCoreMockBackend : IDirectGpuBackend, IMatrixCoreGemmBackend
{
}

/// <summary>
/// A matrix-core GEMM backend computed on the host from the encoded operands, recording what the engine asked for.
/// It decodes exactly what a device would read, so a wrong encoding or layout in the route shows up as a wrong product.
/// </summary>
internal sealed class FakeMatrixCore : IMatrixCoreGemmBackend
{
    public HashSet<MatrixCoreGemmInput> Inputs { get; } = new();
    public bool Mx { get; set; }
    public bool Flushes { get; set; }
    public Fp8E4M3Format? Fp8 { get; set; } = Fp8E4M3Format.Fn;
    public bool Decline { get; set; }
    public List<string> Calls { get; } = new();

    public bool SupportsMatrixCoreGemm(MatrixCoreGemmInput input) => Inputs.Contains(input);
    public bool FlushesDenormals(MatrixCoreGemmInput input) => Flushes;
    public Fp8E4M3Format? NativeFp8Format => Fp8;
    public bool SupportsMxGemm => Mx;

    private static byte[] Bytes(IGpuBuffer buffer)
    {
        var data = ((MockGpuBuffer)buffer).Data;
        var bytes = new byte[data.Length * 4];
        Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length);
        return bytes;
    }

    private static uint[] Words(IGpuBuffer buffer)
    {
        var data = ((MockGpuBuffer)buffer).Data;
        var words = new uint[data.Length];
        Buffer.BlockCopy(data, 0, words, 0, data.Length * 4);
        return words;
    }

    private double Decode(byte[] bytes, int index, MatrixCoreGemmInput input)
    {
        switch (input)
        {
            case MatrixCoreGemmInput.Float8E4M3:
                return HipMatrixCoreNumerics.DecodeFp8(bytes[index], Fp8!.Value);
            case MatrixCoreGemmInput.BFloat16:
                return HipMatrixCoreNumerics.DecodeBf16((ushort)(bytes[2 * index] | bytes[2 * index + 1] << 8));
            default:
                int bits = bytes[2 * index] | bytes[2 * index + 1] << 8;
                int e = (bits >> 10) & 31, m = bits & 1023;
                double v = e == 0 ? m * Math.Pow(2, -24) : (1024 + m) * Math.Pow(2, e - 25);
                return (bits & 0x8000) != 0 ? -v : v;
        }
    }

    public bool TryMatrixCoreGemm(MatrixCoreGemmInput input, IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, int m, int n, int k,
        float alpha, float beta)
    {
        Calls.Add($"{input} {m}x{n}x{k} alpha {alpha}");
        if (Decline) return false;
        var ab = Bytes(a);
        var bb = Bytes(b);
        var cd = ((MockGpuBuffer)c).Data;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                double s = 0;
                for (int kk = 0; kk < k; kk++) s += Decode(ab, i * k + kk, input) * Decode(bb, kk * n + j, input);
                cd[i * n + j] = (float)(alpha * s + (beta == 0 ? 0 : beta * cd[i * n + j]));
            }

        return true;
    }

    public bool TryMxGemm(MxElementFormat format, IGpuBuffer a, IGpuBuffer scaleA, IGpuBuffer bt, IGpuBuffer scaleB, IGpuBuffer c,
        int m, int n, int k, float alpha, float beta)
    {
        Calls.Add($"mx {format} {m}x{n}x{k}");
        if (Decline) return false;
        var aw = Words(a);
        var bw = Words(bt);
        var sa = Bytes(scaleA);
        var sb = Bytes(scaleB);
        var cd = ((MockGpuBuffer)c).Data;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                double s = 0;
                for (int kk = 0; kk < k; kk++)
                    s += HipMatrixCoreNumerics.UnpackMx(aw, sa, k, format, i, kk) * HipMatrixCoreNumerics.UnpackMx(bw, sb, k, format, j, kk);
                cd[i * n + j] = (float)(alpha * s + (beta == 0 ? 0 : beta * cd[i * n + j]));
            }

        return true;
    }
}

/// <summary>
/// The engine's scaled low-precision matrix multiplies on matrix-core GEMMs (#1747): which route each operand set
/// takes (<see cref="MatrixCoreScaledGemm.Select"/>), that the routed product is the composition's, and that
/// <see cref="DirectGpuTensorEngine"/> takes the route on a backend that has it and only then.
/// </summary>
[Collection("CompilationGlobalState")]
public sealed class MatrixCoreRoutingTests
{
    private static float[] Values(int count, float[] pool, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => pool[rng.Next(pool.Length)]).ToArray();
    }

    private static readonly float[] Fp4Values = { -6f, -3f, -1.5f, -0.5f, 0f, 0.5f, 1f, 2f, 4f, 6f };
    private static readonly float[] Fp8Values = { -448f, -13f, -0.875f, 0f, 0.0078125f, 1.125f, 9f, 240f };

    private static MatrixCoreRoute Select(FakeMatrixCore fake, float[] a, float[] b, int m, int k, int n, float[] sa,
        ScalingRecipe ra, float[] sb, ScalingRecipe rb, ScaleSwizzle swizzle = ScaleSwizzle.None) =>
        MatrixCoreScaledGemm.Select(fake, a, b, m, k, n, sa, ra, swizzle, sb, rb, swizzle);

    [Fact]
    public void TensorWise_TakesTheNarrowestExactInput()
    {
        var all = new FakeMatrixCore();
        all.Inputs.UnionWith(new[] { MatrixCoreGemmInput.Float8E4M3, MatrixCoreGemmInput.BFloat16, MatrixCoreGemmInput.Float16 });
        float[] fp8 = Values(6, Fp8Values, 1);
        var route = Select(all, fp8, fp8, 2, 3, 2, new[] { 0.5f }, ScalingRecipe.TensorWise, new[] { 3f }, ScalingRecipe.TensorWise);
        Assert.Equal(MatrixCoreRouteKind.Narrow, route.Kind);
        Assert.Equal(MatrixCoreGemmInput.Float8E4M3, route.Input);
        Assert.Equal(1.5f, route.Alpha);

        // 448 is past FNUZ's 240: a gfx942 FP8 GEMM cannot hold it, BF16 can.
        all.Fp8 = Fp8E4M3Format.Fnuz;
        var big = new[] { 448f, 1f, 1f, 1f };
        Assert.Equal(MatrixCoreGemmInput.BFloat16,
            Select(all, big, big, 2, 2, 2, new[] { 1f }, ScalingRecipe.TensorWise, new[] { 1f }, ScalingRecipe.TensorWise).Input);

        // 1 + 2^-10 needs FP16's mantissa.
        var fine = new[] { 1f + (float)Math.Pow(2, -10), 1f, 1f, 1f };
        Assert.Equal(MatrixCoreGemmInput.Float16,
            Select(all, fine, fine, 2, 2, 2, new[] { 1f }, ScalingRecipe.TensorWise, new[] { 1f }, ScalingRecipe.TensorWise).Input);

        // Nothing narrow holds 1 + 2^-20, nor a NaN scale product.
        var wide = new[] { 1f + (float)Math.Pow(2, -20), 1f, 1f, 1f };
        Assert.Equal(MatrixCoreRouteKind.None,
            Select(all, wide, wide, 2, 2, 2, new[] { 1f }, ScalingRecipe.TensorWise, new[] { 1f }, ScalingRecipe.TensorWise).Kind);
        Assert.Equal(MatrixCoreRouteKind.None,
            Select(all, big, big, 2, 2, 2, new[] { float.NaN }, ScalingRecipe.TensorWise, new[] { 1f }, ScalingRecipe.TensorWise).Kind);
    }

    [Fact]
    public void TensorWise_SkipsSubnormalsOnAFlushingDevice()
    {
        var bf16Only = new FakeMatrixCore();
        bf16Only.Inputs.Add(MatrixCoreGemmInput.BFloat16);
        var tiny = new[] { (float)Math.Pow(2, -130), 1f, 1f, 1f };
        Assert.Equal(MatrixCoreGemmInput.BFloat16,
            Select(bf16Only, tiny, tiny, 2, 2, 2, new[] { 1f }, ScalingRecipe.TensorWise, new[] { 1f }, ScalingRecipe.TensorWise).Input);
        bf16Only.Flushes = true;
        Assert.Equal(MatrixCoreRouteKind.None,
            Select(bf16Only, tiny, tiny, 2, 2, 2, new[] { 1f }, ScalingRecipe.TensorWise, new[] { 1f }, ScalingRecipe.TensorWise).Kind);
    }

    [Fact]
    public void BlockWise1x32_TakesTheNarrowestExactMxFormat()
    {
        var mx = new FakeMatrixCore { Mx = true };
        const int m = 3, k = 64, n = 5;
        var sa = Enumerable.Range(0, m * 2).Select(i => (float)Math.Pow(2, i % 3 - 1)).ToArray();
        var sb = Enumerable.Range(0, n * 2).Select(i => (float)Math.Pow(2, 1 - i % 4)).ToArray();
        var a4 = Values(m * k, Fp4Values, 2);
        var b4 = Values(k * n, Fp4Values, 3);
        var route = Select(mx, a4, b4, m, k, n, sa, ScalingRecipe.BlockWise1x32, sb, ScalingRecipe.BlockWise1x32);
        Assert.Equal(MatrixCoreRouteKind.Mx, route.Kind);
        Assert.Equal(MxElementFormat.E2M1, route.MxFormat);

        var a8 = Values(m * k, Fp8Values, 4);
        Assert.Equal(MxElementFormat.E4M3,
            Select(mx, a8, b4, m, k, n, sa, ScalingRecipe.BlockWise1x32, sb, ScalingRecipe.BlockWise1x32).MxFormat);

        var notPow2 = (float[])sa.Clone();
        notPow2[1] = 3f;
        Assert.Equal(MatrixCoreRouteKind.None,
            Select(mx, a4, b4, m, k, n, notPow2, ScalingRecipe.BlockWise1x32, sb, ScalingRecipe.BlockWise1x32).Kind);
        Assert.Equal(MatrixCoreRouteKind.None,
            Select(mx, a4, b4, m, k, n, sa, ScalingRecipe.BlockWise1x32, sb, ScalingRecipe.BlockWise1x32, ScaleSwizzle.Swizzle32x4x4).Kind);
        Assert.Equal(MatrixCoreRouteKind.None,
            Select(new FakeMatrixCore(), a4, b4, m, k, n, sa, ScalingRecipe.BlockWise1x32, sb, ScalingRecipe.BlockWise1x32).Kind);
        Assert.Equal(MatrixCoreRouteKind.None,
            Select(mx, a4, b4, m, k, n, new float[m], ScalingRecipe.RowWise, new float[n], ScalingRecipe.RowWise).Kind);
    }

    public static IEnumerable<object[]> RoutedShapes()
    {
        foreach (var (m, k, n) in new[] { (1, 32, 1), (3, 64, 5), (7, 96, 4), (2, 32, 9) })
            foreach (int recipe in new[] { (int)ScalingRecipe.TensorWise, (int)ScalingRecipe.BlockWise1x32 })
                yield return new object[] { m, k, n, recipe };
    }

    [Theory]
    [MemberData(nameof(RoutedShapes))]
    public void Run_MatchesTheComposition(int m, int k, int n, int recipeCode)
    {
        var recipe = (ScalingRecipe)recipeCode;
        var fake = new FakeMatrixCore { Mx = true };
        fake.Inputs.UnionWith(new[] { MatrixCoreGemmInput.Float8E4M3, MatrixCoreGemmInput.BFloat16, MatrixCoreGemmInput.Float16 });
        var device = MockDirectGpuBackend.Create(new MockBackendState());
        var a = Values(m * k, Fp8Values, m + k);
        var b = Values(k * n, Fp4Values, n + k);
        float[] sa, sb;
        if (recipe == ScalingRecipe.TensorWise) { sa = new[] { 0.25f }; sb = new[] { 3f }; }
        else
        {
            sa = Enumerable.Range(0, m * (k / 32)).Select(i => (float)Math.Pow(2, i % 5 - 2)).ToArray();
            sb = Enumerable.Range(0, n * (k / 32)).Select(i => (float)Math.Pow(2, 2 - i % 3)).ToArray();
        }

        var route = MatrixCoreScaledGemm.Select(fake, a, b, m, k, n, sa, recipe, ScaleSwizzle.None, sb, recipe, ScaleSwizzle.None);
        Assert.NotEqual(MatrixCoreRouteKind.None, route.Kind);
        var c = MatrixCoreScaledGemm.Run(fake, device, route, m, k, n);
        Assert.NotNull(c);
        Assert.Single(fake.Calls);

        var cpu = new CpuEngine();
        var expected = cpu.TensorScaledMatMul(new Tensor<float>(a, new[] { m, k }), new Tensor<float>(b, new[] { k, n }),
            new Tensor<float>(sa, recipe == ScalingRecipe.TensorWise ? new[] { 1 } : new[] { m, k / 32 }), recipe,
            new Tensor<float>(sb, recipe == ScalingRecipe.TensorWise ? new[] { 1 } : new[] { n, k / 32 }), recipe).ToArray();
        AssertWithinContract(a, b, sa, sb, recipe, m, k, n, expected, c!);

        // A backend that declines (switched off, failed self-test) gives no result, so the engine composes instead.
        fake.Decline = true;
        Assert.Null(MatrixCoreScaledGemm.Run(fake, device, route, m, k, n));
    }

    // |routed - composition| within the FP32 dot-product bound of the scaled products (both are FP32 sums of the
    // same exact products in different orders).
    private static void AssertWithinContract(float[] a, float[] b, float[] sa, float[] sb, ScalingRecipe recipe, int m, int k, int n,
        float[] expected, float[] actual)
    {
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                double mag = 0;
                for (int kk = 0; kk < k; kk++)
                {
                    double s = recipe == ScalingRecipe.TensorWise ? (double)sa[0] * sb[0] : (double)sa[i * (k / 32) + kk / 32] * sb[j * (k / 32) + kk / 32];
                    mag += Math.Abs(a[i * k + kk] * (double)b[kk * n + j] * s);
                }

                double bound = 2 * HipMatrixCoreNumerics.Tolerance(k, mag) + 1e-30;
                Assert.True(Math.Abs(expected[i * n + j] - actual[i * n + j]) <= bound,
                    $"C[{i},{j}] = {actual[i * n + j]}, composition {expected[i * n + j]}, bound {bound}");
            }
    }

#if NETCOREAPP
    private static DirectGpuEngine CreateMatrixCoreEngine(FakeMatrixCore fake, out MockBackendState state)
    {
        string? prior = Environment.GetEnvironmentVariable("AIDOTNET_DIRECTGPU_BACKENDS");
        DirectGpuEngine directGpu;
        try
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DIRECTGPU_BACKENDS", "none");
            directGpu = new DirectGpuEngine();
        }
        finally
        {
            Environment.SetEnvironmentVariable("AIDOTNET_DIRECTGPU_BACKENDS", prior);
        }

        state = new MockBackendState { Extension = fake };
        SetField(directGpu, "_backend", MockDirectGpuBackend.CreateAs<IMatrixCoreMockBackend>(state));
        SetField(directGpu, "_isAvailable", true);
        return directGpu;
    }

    private static void SetField(object target, string name, object value)
    {
        var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"Field not found: {name}");
        field.SetValue(target, value);
    }

    [Theory]
    [InlineData((int)ScalingRecipe.TensorWise)]
    [InlineData((int)ScalingRecipe.BlockWise1x32)]
    public void Engine_RoutesScaledMatMulToTheMatrixCores(int recipeCode)
    {
        var recipe = (ScalingRecipe)recipeCode;
        var fake = new FakeMatrixCore { Mx = true };
        fake.Inputs.Add(MatrixCoreGemmInput.Float8E4M3);
        using var directGpu = CreateMatrixCoreEngine(fake, out _);
        using var engine = new DirectGpuTensorEngine(directGpu);
        const int m = 3, k = 64, n = 4;
        var a = Values(m * k, Fp8Values, 7);
        var b = Values(k * n, Fp4Values, 8);
        var sa = recipe == ScalingRecipe.TensorWise ? new[] { 0.5f } : Enumerable.Range(0, m * 2).Select(i => (float)Math.Pow(2, i % 3)).ToArray();
        var sb = recipe == ScalingRecipe.TensorWise ? new[] { 2f } : Enumerable.Range(0, n * 2).Select(i => (float)Math.Pow(2, -(i % 2))).ToArray();
        int[] saShape = recipe == ScalingRecipe.TensorWise ? new[] { 1 } : new[] { m, 2 };
        int[] sbShape = recipe == ScalingRecipe.TensorWise ? new[] { 1 } : new[] { n, 2 };

        var result = engine.TensorScaledMatMul(new Tensor<float>(a, new[] { m, k }), new Tensor<float>(b, new[] { k, n }),
            new Tensor<float>(sa, saShape), recipe, new Tensor<float>(sb, sbShape), recipe);

        Assert.Equal(new[] { recipe == ScalingRecipe.TensorWise ? $"Float8E4M3 {m}x{n}x{k} alpha 1" : $"mx E4M3 {m}x{n}x{k}" }, fake.Calls);
        var expected = new CpuEngine().TensorScaledMatMul(new Tensor<float>(a, new[] { m, k }), new Tensor<float>(b, new[] { k, n }),
            new Tensor<float>(sa, saShape), recipe, new Tensor<float>(sb, sbShape), recipe).ToArray();
        AssertWithinContract(a, b, sa, sb, recipe, m, k, n, expected, result.ToArray());
    }

    [Fact]
    public void Engine_RoutesEachGroupOfAScaledGroupedMatMul()
    {
        var fake = new FakeMatrixCore();
        fake.Inputs.Add(MatrixCoreGemmInput.BFloat16);
        using var directGpu = CreateMatrixCoreEngine(fake, out _);
        using var engine = new DirectGpuTensorEngine(directGpu);
        const int g = 3, m = 2, k = 5, n = 4;
        var a = Values(g * m * k, Fp4Values, 9);
        var b = Values(g * k * n, Fp4Values, 10);
        var result = engine.TensorScaledGroupedMatMul(new Tensor<float>(a, new[] { g, m, k }), new Tensor<float>(b, new[] { g, k, n }),
            new Tensor<float>(new[] { 2f }, new[] { 1 }), ScalingRecipe.TensorWise, new Tensor<float>(new[] { 0.5f }, new[] { 1 }), ScalingRecipe.TensorWise);
        Assert.Equal(g, fake.Calls.Count);
        Assert.All(fake.Calls, c => Assert.StartsWith("BFloat16", c));
        var expected = new CpuEngine().TensorScaledGroupedMatMul(new Tensor<float>(a, new[] { g, m, k }), new Tensor<float>(b, new[] { g, k, n }),
            new Tensor<float>(new[] { 2f }, new[] { 1 }), ScalingRecipe.TensorWise, new Tensor<float>(new[] { 0.5f }, new[] { 1 }), ScalingRecipe.TensorWise);
        Assert.Equal(expected.ToArray(), result.ToArray());   // small exact products: identical in any order
    }

    [Fact]
    public void Engine_LeavesTheMatrixCoresAloneWhenSwitchedOff()
    {
        var fake = new FakeMatrixCore();
        fake.Inputs.Add(MatrixCoreGemmInput.Float8E4M3);
        using var directGpu = CreateMatrixCoreEngine(fake, out _);
        using var engine = new DirectGpuTensorEngine(directGpu);
        bool prior = HipMatrixCoreOptions.EnableTunedKernels;
        try
        {
            HipMatrixCoreOptions.EnableTunedKernels = false;
            try
            {
                engine.TensorScaledMatMul(new Tensor<float>(new[] { 1f, 2f }, new[] { 1, 2 }), new Tensor<float>(new[] { 1f, 2f }, new[] { 2, 1 }),
                    new Tensor<float>(new[] { 1f }, new[] { 1 }), ScalingRecipe.TensorWise, new Tensor<float>(new[] { 1f }, new[] { 1 }), ScalingRecipe.TensorWise);
            }
            catch (Exception ex) when (ex is not Xunit.Sdk.XunitException)
            {
                // The composition may reach mock members that are not implemented; what matters is the route not taken.
                _ = ex;
            }

            Assert.Empty(fake.Calls);
        }
        finally
        {
            HipMatrixCoreOptions.EnableTunedKernels = prior;
        }
    }
#endif
}
