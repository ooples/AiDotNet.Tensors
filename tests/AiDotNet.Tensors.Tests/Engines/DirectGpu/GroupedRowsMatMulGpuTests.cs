#if NETCOREAPP
// GpuCpuCorrectnessFixture (GpuCpuCorrectnessTests.cs) is compiled only off .NET Framework.
using System.Linq;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Ref = AiDotNet.Tensors.Tests.Engines.GroupedRowsMatMulTests;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// The device jagged-rows grouped GEMM (IGroupedGemmBackend, implemented by every backend) and its backward against the
/// double-precision reference: an unbalanced routed load with empty groups and rows past the last offset, plain and
/// transposed b, with and without an [N] or [G, N] bias. No case may fall back to the host.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class GroupedRowsMatMulGpuTests : IClassFixture<GpuCpuCorrectnessFixture>
{
    private readonly GpuCpuCorrectnessFixture _fixture;

    public GroupedRowsMatMulGpuTests(GpuCpuCorrectnessFixture fixture) => _fixture = fixture;

    private static void AssertNoHostFallback() =>
        Assert.DoesNotContain(GpuLaunchProbe.Fallbacks, f => f.Contains("x GroupedRows"));

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Forward_MatchesReference(bool transposeB)
    {
        Skip.IfNot(_fixture.IsGpuReady, "No DirectGpu backend available on this system.");
        int k = 24, n = 20, g = Ref.UnbalancedEnds.Length;
        var a = Ref.Random(1, Ref.UnbalancedRows, k);
        var b = transposeB ? Ref.Random(2, g, n, k) : Ref.Random(2, g, k, n);
        var y = _fixture.Gpu.GroupedRowsMatMul(a, b, Ref.UnbalancedEnds, transposeB);
        Ref.AssertClose(Ref.Reference(a, b, Ref.UnbalancedEnds, transposeB), y, 1e-4, "y");
        AssertNoHostFallback();
    }

    [SkippableTheory]
    [InlineData(0, false)]
    [InlineData(0, true)]
    [InlineData(1, false)]
    [InlineData(2, true)]
    public void Gradients_MatchReference(int biasRank, bool transposeB)
    {
        Skip.IfNot(_fixture.IsGpuReady, "No DirectGpu backend available on this system.");
        var e = _fixture.Gpu;
        int k = 10, n = 9, g = Ref.UnbalancedEnds.Length;
        var a = Ref.Random(5, Ref.UnbalancedRows, k);
        var b = transposeB ? Ref.Random(6, g, n, k) : Ref.Random(6, g, k, n);
        var bias = biasRank == 0 ? null : biasRank == 1 ? Ref.Random(13, n) : Ref.Random(13, g, n);
        var w = Ref.Random(7, Ref.UnbalancedRows, n);
        Tensor<float> y, ga, gb;
        Tensor<float>? gbias = null;
        using (var tape = new GradientTape<float>())
        {
            y = e.GroupedRowsMatMul(a, b, Ref.UnbalancedEnds, transposeB, bias);
            var loss = e.ReduceSum(e.TensorMultiply(y, w), null);
            var grads = tape.ComputeGradients(loss, bias is null ? new[] { a, b } : new[] { a, b, bias });
            ga = grads[a]; gb = grads[b];
            if (bias is not null) gbias = grads[bias];
        }
        Ref.AssertClose(Ref.Reference(a, b, Ref.UnbalancedEnds, transposeB, bias), y, 1e-4, "y");
        var (da, db) = Ref.ReferenceGrads(a, b, w, Ref.UnbalancedEnds, transposeB);
        Ref.AssertClose(da, ga, 1e-4, "da");
        Ref.AssertClose(db, gb, 1e-4, "db");
        if (bias is not null) Ref.AssertClose(Ref.ReferenceBiasGrad(w, Ref.UnbalancedEnds, biasRank == 2), gbias!, 1e-4, "dbias");
        AssertNoHostFallback();
    }

    // No routed rows: the weight gradient is a zero [G, K, N] without uploading the empty inputs.
    [SkippableFact]
    public void WeightGrad_WithNoRows_IsZero()
    {
        Skip.IfNot(_fixture.IsGpuReady, "No DirectGpu backend available on this system.");
        var w = _fixture.Gpu.GroupedRowsWeightGrad(new Tensor<float>(new[] { 0, 3 }), new Tensor<float>(new[] { 0, 2 }), new[] { 0 });
        Assert.Equal(new[] { 1, 3, 2 }, w.Shape.ToArray());
        Assert.All(w.ToArray(), x => Assert.Equal(0f, x));
    }

    // CUDA runs a grouped GEMM as one kernel launch that reads the offsets on the device, so its launch count does not
    // grow with the number of groups (the per-group vendor-BLAS path issued one GEMM per non-empty group). Sizes are
    // off the 64-wide tile grid, groups are unbalanced with empty ones, and rows past the last offset must be zero.
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Cuda_GroupedGemm_IsOneLaunchWhateverTheGroupCount_AndMatchesReference(bool transposeB)
    {
        Skip.IfNot(_fixture.IsGpuReady, "No DirectGpu backend available on this system.");
        Skip.IfNot(_fixture.Gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend, "CUDA-only kernel path.");
        int k = 66, n = 70;
        long LaunchesFor(int groups, out double maxErr)
        {
            var ends = new int[groups];
            int rows = 0;
            for (int i = 0; i < groups; i++) { rows += (i * 37) % 7 == 3 ? 0 : (i * 53) % 90; ends[i] = rows; }
            int m = rows + 5;
            var a = Ref.Random(31 + groups, m, k);
            var b = transposeB ? Ref.Random(32 + groups, groups, n, k) : Ref.Random(32 + groups, groups, k, n);
            _fixture.Gpu.GroupedRowsMatMul(a, b, ends, transposeB).ToArray(); // compile and warm
            long before = GpuLaunchProbe.Count;
            var y = _fixture.Gpu.GroupedRowsMatMul(a, b, ends, transposeB);
            long launches = GpuLaunchProbe.Count - before;
            var expected = Ref.Reference(a, b, ends, transposeB);
            var got = y.ToArray();
            maxErr = 0;
            for (int i = 0; i < expected.Length; i++) maxErr = System.Math.Max(maxErr, System.Math.Abs(expected[i] - got[i]));
            return launches;
        }
        long few = LaunchesFor(4, out double errFew);
        long many = LaunchesFor(64, out double errMany);
        Assert.True(errFew < 1e-3 && errMany < 1e-3, $"max abs error {errFew} (4 groups), {errMany} (64 groups)");
        Assert.True(few >= 1 && many == few, $"{few} launches for 4 groups but {many} for 64.");
        AssertNoHostFallback();
    }

    // Every tile shape the autotuner can pick accumulates in the same order, so each gives the same bits as the default
    // (and matches the reference) - forward with and without transB, and the weight gradient, at ragged sizes.
    [SkippableFact]
    public void Cuda_GroupedGemm_EveryTileShape_IsBitIdenticalToTheDefault()
    {
        Skip.IfNot(_fixture.IsGpuReady, "No DirectGpu backend available on this system.");
        Skip.IfNot(_fixture.Gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend, "CUDA-only kernel path.");
        var ends = new[] { 0, 37, 37, 160, 291, 300 };
        int m = 305, k = 66, n = 70;
        var a = Ref.Random(41, m, k);
        var b = Ref.Random(42, ends.Length, k, n);
        var bt = Ref.Random(43, ends.Length, n, k);
        var c = Ref.Random(44, m, n);
        var previous = AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.GroupedGemmForcedTile;
        try
        {
            float[][] Run(int tile)
            {
                AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.GroupedGemmForcedTile = tile;
                return new[]
                {
                    _fixture.Gpu.GroupedRowsMatMul(a, b, ends, false).ToArray(),
                    _fixture.Gpu.GroupedRowsMatMul(a, bt, ends, true).ToArray(),
                    _fixture.Gpu.GroupedRowsWeightGrad(a, c, ends).ToArray(),
                };
            }
            var baseline = Run(0);
            Ref.AssertClose(Ref.Reference(a, b, ends, false), new Tensor<float>(baseline[0], new[] { m, n }), 1e-4, "y");
            int shapes = System.Math.Max(AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels.CudaGroupedGemmKernels.ForwardTiles.Length,
                AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels.CudaGroupedGemmKernels.WeightGradTiles.Length);
            for (int tile = 1; tile < shapes; tile++)
            {
                var got = Run(tile);
                for (int o = 0; o < got.Length; o++)
                    Assert.True(baseline[o].SequenceEqual(got[o]), $"tile {tile}: output {o} differs from the default tile");
            }
        }
        finally
        {
            AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.GroupedGemmForcedTile = previous;
        }
        AssertNoHostFallback();
    }

    [SkippableTheory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void PublicGroupedMatMul_MatchesReference(int biasRank)
    {
        Skip.IfNot(_fixture.IsGpuReady, "No DirectGpu backend available on this system.");
        int k = 16, n = 12, g = Ref.UnbalancedEnds.Length;
        var a = Ref.Random(3, Ref.UnbalancedRows, k); var b = Ref.Random(4, g, k, n);
        var bias = biasRank == 0 ? null : biasRank == 1 ? Ref.Random(12, n) : Ref.Random(12, g, n);
        var y = _fixture.Gpu.TensorGroupedMatMul(a, b, new Tensor<int>(Ref.UnbalancedEnds, new[] { g }), bias);
        Ref.AssertClose(Ref.Reference(a, b, Ref.UnbalancedEnds, false, bias), y, 1e-4, "y");
        AssertNoHostFallback();
    }
}
#endif
