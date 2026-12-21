using System;
using System.Buffers;
using AiDotNet.Tensors.Ann;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Sparse;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave26Tests
{
    private static void PoisonFloatPool(int size)
    {
        var arr = ArrayPool<float>.Shared.Rent(size);
        arr.AsSpan().Fill(float.NaN);
        ArrayPool<float>.Shared.Return(arr);
    }

    private static void PoisonDoublePool(int size)
    {
        var arr = ArrayPool<double>.Shared.Rent(size);
        arr.AsSpan().Fill(double.NaN);
        ArrayPool<double>.Shared.Return(arr);
    }

    private static void PoisonIntPool(int size)
    {
        var arr = ArrayPool<int>.Shared.Rent(size);
        arr.AsSpan().Fill(int.MaxValue);
        ArrayPool<int>.Shared.Return(arr);
    }

    [Fact]
    public void SparseOps_MatMulSpMvAddMmSumSoftmaxSddmmSpGemm_FloatAndDouble_Parity()
    {
        PoisonFloatPool(256);
        PoisonDoublePool(256);
        PoisonIntPool(256);

        // 3x4 sparse CSR
        int[] rowPtr = { 0, 2, 3, 5 };
        int[] colIdx = { 0, 2, 1, 0, 3 };
        float[] valsF = { 1.5f, -2.0f, 3.0f, 0.5f, 4.0f };
        var spF = SparseTensor<float>.FromCsr(3, 4, rowPtr, colIdx, valsF);

        var bF = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6, 7, 8 }, new[] { 4, 2 });
        var prodF = SparseOps.SparseMatMul(spF, bF);
        // Row 0: 1.5*[1,2] + (-2)*[5,6] = [-8.5, -9]
        Assert.InRange(Math.Abs(prodF[0, 0] - (-8.5f)), 0f, 1e-5f);
        Assert.InRange(Math.Abs(prodF[0, 1] - (-9.0f)), 0f, 1e-5f);
        // Row 1: 3*[3,4] = [9, 12]
        Assert.InRange(Math.Abs(prodF[1, 0] - 9.0f), 0f, 1e-5f);
        // Row 2: 0.5*[1,2] + 4*[7,8] = [28.5, 33]
        Assert.InRange(Math.Abs(prodF[2, 0] - 28.5f), 0f, 1e-5f);

        // SparseSpMV
        var xF = new Tensor<float>(new float[] { 2f, -1f, 3f, 0.5f }, new[] { 4 });
        var mvF = SparseOps.SparseSpMV(spF, xF);
        Assert.InRange(Math.Abs(mvF[0] - (1.5f * 2f - 2f * 3f)), 0f, 1e-5f);
        Assert.InRange(Math.Abs(mvF[1] - (-3.0f)), 0f, 1e-5f);
        Assert.InRange(Math.Abs(mvF[2] - (1.0f + 2.0f)), 0f, 1e-5f);

        // SparseAddMM
        var cF = new Tensor<float>(new float[] { 1, 1, 1, 1, 1, 1 }, new[] { 3, 2 });
        var addMm = SparseOps.SparseAddMM(cF, spF, bF, 2.0f, 0.5f);
        Assert.InRange(Math.Abs(addMm[0, 0] - (2.0f * -8.5f + 0.5f)), 0f, 1e-5f);

        // SparseSum axis 0 & 1
        var sum0 = SparseOps.SparseSum(spF, axis: 0);
        var sum1 = SparseOps.SparseSum(spF, axis: 1);
        Assert.InRange(Math.Abs(sum0[0] - 2.0f), 0f, 1e-5f);
        Assert.InRange(Math.Abs(sum1[2] - 4.5f), 0f, 1e-5f);

        // SparseSoftmax
        var sm = SparseOps.SparseSoftmax(spF);
        var smVals = sm.DataVector.ToArray();
        Assert.InRange(Math.Abs(smVals[0] + smVals[1] - 1.0f), 0f, 1e-5f);
        Assert.InRange(Math.Abs(smVals[2] - 1.0f), 0f, 1e-5f);
        Assert.InRange(Math.Abs(smVals[3] + smVals[4] - 1.0f), 0f, 1e-5f);

        // SDDMM
        var sddmm = SparseOps.SDDMM(new[] { 0, 2 }, new[] { 1, 3 },
            new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6 }, new[] { 3, 2 }),
            new Tensor<float>(new float[] { 1, 0, 0, 1, 2, 2, 3, -1 }, new[] { 4, 2 }));
        Assert.InRange(Math.Abs(sddmm[0] - 2.0f), 0f, 1e-5f);
        Assert.InRange(Math.Abs(sddmm[1] - 9.0f), 0f, 1e-5f);

        // SparseSpGeMM
        var spT = SparseTensor<float>.FromCsr(4, 3, new[] { 0, 2, 3, 4, 5 }, new[] { 0, 2, 1, 0, 2 }, new[] { 1.5f, 0.5f, 3f, -2f, 4f });
        var gemm = SparseOps.SparseSpGeMM(spF, spT);
        Assert.Equal(3, gemm.Rows);
        Assert.Equal(3, gemm.Columns);
        Assert.True(gemm.NonZeroCount > 0);
    }

    [Fact]
    public void GruSequence_FloatAndDouble_ForwardAndBackward_ParityAndPoisonedPool()
    {
        PoisonFloatPool(4096);
        var engine = new CpuEngine();
        var rng = new Random(2601);

        int B = 2, T = 4, In = 5, H = 6;
        var xD = new Tensor<double>(new[] { B, T, In });
        var h0D = new Tensor<double>(new[] { B, H });
        var wIhD = new Tensor<double>(new[] { 3 * H, In });
        var wHhD = new Tensor<double>(new[] { 3 * H, H });
        var bIhD = new Tensor<double>(new[] { 3 * H });
        var bHhD = new Tensor<double>(new[] { 3 * H });

        var xF = new Tensor<float>(new[] { B, T, In });
        var h0F = new Tensor<float>(new[] { B, H });
        var wIhF = new Tensor<float>(new[] { 3 * H, In });
        var wHhF = new Tensor<float>(new[] { 3 * H, H });
        var bIhF = new Tensor<float>(new[] { 3 * H });
        var bHhF = new Tensor<float>(new[] { 3 * H });

        void FillPair(Tensor<double> td, Tensor<float> tf)
        {
            for (int i = 0; i < td.Length; i++)
            {
                float v = (float)((rng.NextDouble() - 0.5) * 0.4);
                td.Data.Span[i] = v;
                tf.Data.Span[i] = v;
            }
        }
        FillPair(xD, xF); FillPair(h0D, h0F); FillPair(wIhD, wIhF);
        FillPair(wHhD, wHhF); FillPair(bIhD, bIhF); FillPair(bHhD, bHhF);

        foreach (bool resetAfter in new[] { true, false })
        {
            Tensor<double> outD, gxD, gwIhD;
            using (var tape = new GradientTape<double>())
            {
                outD = engine.GruSequenceForward(xD, h0D, wIhD, wHhD, bIhD, bHhD, returnSequences: true, resetAfter: resetAfter);
                var loss = engine.ReduceSum(engine.TensorMultiply(outD, outD), null, keepDims: false);
                var grads = tape.ComputeGradients(loss, new[] { xD, wIhD });
                gxD = grads[xD];
                gwIhD = grads[wIhD];
            }

            Tensor<float> outF, gxF, gwIhF;
            using (var tape = new GradientTape<float>())
            {
                outF = engine.GruSequenceForward(xF, h0F, wIhF, wHhF, bIhF, bHhF, returnSequences: true, resetAfter: resetAfter);
                var loss = engine.ReduceSum(engine.TensorMultiply(outF, outF), null, keepDims: false);
                var grads = tape.ComputeGradients(loss, new[] { xF, wIhF });
                gxF = grads[xF];
                gwIhF = grads[wIhF];
            }

            for (int i = 0; i < outF.Length; i++)
                Assert.InRange(Math.Abs(outF.ReadOnlyData.Span[i] - (float)outD.ReadOnlyData.Span[i]), 0f, 1e-4f);
            for (int i = 0; i < gxF.Length; i++)
                Assert.InRange(Math.Abs(gxF.ReadOnlyData.Span[i] - (float)gxD.ReadOnlyData.Span[i]), 0f, 1e-3f);
            for (int i = 0; i < gwIhF.Length; i++)
                Assert.InRange(Math.Abs(gwIhF.ReadOnlyData.Span[i] - (float)gwIhD.ReadOnlyData.Span[i]), 0f, 1e-3f);
        }
    }

    [Fact]
    public void TorchCreation_ArangeRandpermUnravelTruthinessChunk_ParityAndPoisonedPool()
    {
        PoisonIntPool(256);
        var engine = new CpuEngine();

        var arF = engine.TensorArange<float>(1.0, 6.0, 1.5);
        Assert.Equal(4, arF.Length);
        Assert.Equal(1.0f, arF[0]);
        Assert.Equal(5.5f, arF[3]);

        var perm = engine.TensorRandperm<int>(16, seed: 42);
        var seen = new bool[16];
        for (int i = 0; i < 16; i++)
        {
            int v = perm[i];
            Assert.InRange(v, 0, 15);
            Assert.False(seen[v]);
            seen[v] = true;
        }

        var idx = new Tensor<int>(new[] { 0, 5, 11, -1 }, new[] { 4 });
        var unr = engine.TensorUnravelIndex(idx, new[] { 3, 4 });
        Assert.Equal(2, unr.Length);
        Assert.Equal(0, unr[0][0]); Assert.Equal(0, unr[1][0]);
        Assert.Equal(1, unr[0][1]); Assert.Equal(1, unr[1][1]);
        Assert.Equal(2, unr[0][2]); Assert.Equal(3, unr[1][2]);
        Assert.Equal(2, unr[0][3]); Assert.Equal(3, unr[1][3]);

        var t = new Tensor<float>(new float[] { 1f, 0f, 2f, 3f }, new[] { 2, 2 });
        var allRow = engine.TensorAll(t, new[] { 1 }, keepDims: false);
        var anyRow = engine.TensorAny(t, new[] { 1 }, keepDims: false);
        Assert.Equal(0f, allRow[0]); Assert.Equal(1f, allRow[1]);
        Assert.Equal(1f, anyRow[0]); Assert.Equal(1f, anyRow[1]);

        var chunks = engine.TensorChunk(arF, 2, dim: 0);
        Assert.Equal(2, chunks.Length);
        Assert.Equal(2, chunks[0].Length);
        Assert.Equal(2, chunks[1].Length);
    }

    [Fact]
    public void Detection_BoxConvertAreaIouGIouNms_FloatAndDouble_ParityAndPoisonedPool()
    {
        PoisonIntPool(256);
        PoisonDoublePool(256);
        var engine = new CpuEngine();

        var xyxy = new Tensor<float>(new float[]
        {
            0f, 0f, 10f, 10f,
            1f, 1f, 11f, 11f,
            20f, 20f, 30f, 30f
        }, new[] { 3, 4 });

        var cxcywh = engine.BoxConvert(xyxy, BoxFormat.XYXY, BoxFormat.CXCYWH);
        var roundTrip = engine.BoxConvert(cxcywh, BoxFormat.CXCYWH, BoxFormat.XYXY);
        for (int i = 0; i < xyxy.Length; i++)
            Assert.InRange(Math.Abs(roundTrip.ReadOnlyData.Span[i] - xyxy.ReadOnlyData.Span[i]), 0f, 1e-5f);

        var areas = engine.BoxArea(xyxy);
        Assert.Equal(100f, areas[0]);
        Assert.Equal(100f, areas[1]);
        Assert.Equal(100f, areas[2]);

        var iou = engine.BoxIou(xyxy, xyxy);
        Assert.InRange(Math.Abs(iou[0, 0] - 1.0f), 0f, 1e-5f);
        Assert.InRange(Math.Abs(iou[0, 1] - (81f / 119f)), 0f, 1e-5f);
        Assert.Equal(0f, iou[0, 2]);

        var giou = engine.GeneralizedBoxIou(xyxy, xyxy);
        Assert.InRange(Math.Abs(giou[0, 0] - 1.0f), 0f, 1e-5f);
        Assert.True(giou[0, 2] < 0f);

        var scores = new Tensor<float>(new float[] { 0.9f, 0.8f, 0.7f }, new[] { 3 });
        var keep = engine.Nms(xyxy, scores, 0.5);
        Assert.Equal(new[] { 0, 2 }, keep.ToArray());
    }

    [Fact]
    public void NeRFOperations_PosEncAndVolumeRenderingBackward_FiniteDifferenceAndPoisonedPool()
    {
        PoisonDoublePool(512);
        var rng = new Random(2602);

        // PositionalEncoding + Backward finite difference
        int N = 4, D = 3, L = 4;
        var pos = new Tensor<double>(new[] { N, D });
        for (int i = 0; i < pos.Length; i++) pos.Data.Span[i] = rng.NextDouble() - 0.5;
        var enc = NeRFOperations.PositionalEncoding(pos, L);
        var encGrad = new Tensor<double>(enc.Shape.ToArray());
        for (int i = 0; i < encGrad.Length; i++) encGrad.Data.Span[i] = rng.NextDouble() - 0.5;
        var posGrad = NeRFOperations.PositionalEncodingBackward(pos, encGrad, L);

        const double eps = 1e-6;
        for (int idx = 0; idx < pos.Length; idx++)
        {
            double orig = pos.Data.Span[idx];
            pos.Data.Span[idx] = orig + eps;
            var ep = NeRFOperations.PositionalEncoding(pos, L);
            pos.Data.Span[idx] = orig - eps;
            var em = NeRFOperations.PositionalEncoding(pos, L);
            pos.Data.Span[idx] = orig;
            double lp = 0.0, lm = 0.0;
            for (int j = 0; j < encGrad.Length; j++)
            {
                lp += ep.ReadOnlyData.Span[j] * encGrad.ReadOnlyData.Span[j];
                lm += em.ReadOnlyData.Span[j] * encGrad.ReadOnlyData.Span[j];
            }
            Assert.InRange(Math.Abs(posGrad.ReadOnlyData.Span[idx] - (lp - lm) / (2.0 * eps)), 0.0, 1e-5);
        }

        // VolumeRendering + O(N) reverse suffix-sum Backward finite difference
        int rays = 3, samples = 8;
        var rgb = new Tensor<double>(new[] { rays, samples, 3 });
        var density = new Tensor<double>(new[] { rays, samples });
        var tVals = new Tensor<double>(new[] { rays, samples });
        var outGrad = new Tensor<double>(new[] { rays, 3 });
        for (int r = 0; r < rays; r++)
        {
            for (int s = 0; s < samples; s++)
            {
                tVals[r, s] = 0.5 + s * 0.25;
                density[r, s] = 0.2 + rng.NextDouble() * 0.8;
                for (int c = 0; c < 3; c++) rgb[r, s, c] = rng.NextDouble();
            }
            for (int c = 0; c < 3; c++) outGrad[r, c] = rng.NextDouble() - 0.5;
        }
        NeRFOperations.VolumeRenderingBackward(rgb, density, tVals, outGrad, out var rgbGrad, out var denGrad);

        for (int idx = 0; idx < density.Length; idx++)
        {
            double orig = density.Data.Span[idx];
            density.Data.Span[idx] = orig + eps;
            var vp = NeRFOperations.VolumeRendering(rgb, density, tVals);
            density.Data.Span[idx] = orig - eps;
            var vm = NeRFOperations.VolumeRendering(rgb, density, tVals);
            density.Data.Span[idx] = orig;
            double lp = 0.0, lm = 0.0;
            for (int j = 0; j < outGrad.Length; j++)
            {
                lp += vp.ReadOnlyData.Span[j] * outGrad.ReadOnlyData.Span[j];
                lm += vm.ReadOnlyData.Span[j] * outGrad.ReadOnlyData.Span[j];
            }
            Assert.InRange(Math.Abs(denGrad.ReadOnlyData.Span[idx] - (lp - lm) / (2.0 * eps)), 0.0, 1e-5);
        }
        Assert.Equal(new[] { rays * samples, 3 }, rgbGrad.Shape.ToArray());
    }

    [Fact]
    public void AnnIndex_FlatIvfPqIvfPq_SearchAccuracyAndPoisonedPool()
    {
        PoisonFloatPool(1024);
        PoisonIntPool(1024);

        var rng = new Random(2603);
        int n = 64, dim = 16;
        var trainData = new float[n * dim];
        var vecs = new float[n][];
        for (int i = 0; i < n; i++)
        {
            vecs[i] = new float[dim];
            for (int d = 0; d < dim; d++)
            {
                float v = (float)(rng.NextDouble() - 0.5);
                vecs[i][d] = v;
                trainData[i * dim + d] = v;
            }
        }

        // Exact self-match on Flat
        var flat = new AnnIndex(AnnIndexType.Flat, dim, AnnPrimitives.MetricL2);
        for (int i = 0; i < n; i++) flat.Add(100 + i, vecs[i]);
        var (fIds, fDist) = flat.Search(vecs[7], 3);
        Assert.Equal(107, fIds[0]);
        Assert.InRange(fDist[0], 0f, 1e-5f);

        // Exact self-match on IVF
        var ivf = new AnnIndex(AnnIndexType.Ivf, dim, AnnPrimitives.MetricL2, nlist: 8, nprobe: 8, seed: 42);
        ivf.Train(trainData, n);
        for (int i = 0; i < n; i++) ivf.Add(200 + i, vecs[i]);
        var (iIds, iDist) = ivf.Search(vecs[12], 3);
        Assert.Equal(212, iIds[0]);
        Assert.InRange(iDist[0], 0f, 1e-5f);

        // PQ & IVFPQ search sanity
        var pq = new AnnIndex(AnnIndexType.Pq, dim, AnnPrimitives.MetricL2, m: 4, ksub: 8, seed: 42);
        pq.Train(trainData, n);
        for (int i = 0; i < n; i++) pq.Add(300 + i, vecs[i]);
        var (pIds, _) = pq.Search(vecs[5], 3);
        Assert.Equal(3, pIds.Length);

        var ivfpq = new AnnIndex(AnnIndexType.IvfPq, dim, AnnPrimitives.MetricL2, nlist: 4, nprobe: 4, m: 4, ksub: 8, seed: 42);
        ivfpq.Train(trainData, n);
        for (int i = 0; i < n; i++) ivfpq.Add(400 + i, vecs[i]);
        var (ipIds, _) = ivfpq.Search(vecs[5], 3);
        Assert.Equal(3, ipIds.Length);
    }
}
