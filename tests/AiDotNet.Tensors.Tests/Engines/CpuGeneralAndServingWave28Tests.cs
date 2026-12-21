using System;
using System.Buffers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DevicePrimitives;
using AiDotNet.Tensors.Engines.DevicePrimitives.Cpu;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.NN.Losses;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave28Tests
{
    private static void PoisonPools()
    {
        var fd = ArrayPool<double>.Shared.Rent(4096);
        fd.AsSpan().Fill(double.NaN);
        ArrayPool<double>.Shared.Return(fd);
        var ff = ArrayPool<float>.Shared.Rent(4096);
        ff.AsSpan().Fill(float.NaN);
        ArrayPool<float>.Shared.Return(ff);
        var fi = ArrayPool<int>.Shared.Rent(4096);
        fi.AsSpan().Fill(-999999);
        ArrayPool<int>.Shared.Return(fi);
        var fl = ArrayPool<long>.Shared.Rent(4096);
        fl.AsSpan().Fill(-999999L);
        ArrayPool<long>.Shared.Return(fl);
    }

    [Fact]
    public void Losses_AllFastPaths_MatchManualReference_FloatAndDouble()
    {
        PoisonPools();
        var rng = new Random(2801);
        int n = 64, classes = 8, rows = 8;
        var aF = new float[n]; var bF = new float[n]; var vF = new float[n];
        var aD = new double[n]; var bD = new double[n]; var vD = new double[n];
        var ySignF = new float[n]; var ySignD = new double[n];
        var yInt = new int[n];
        var yRow = new int[rows];
        for (int i = 0; i < n; i++)
        {
            double av = rng.NextDouble() * 2.0 - 1.0;
            double bv = rng.NextDouble() * 0.8 + 0.1;
            double vv = rng.NextDouble() * 0.5 + 0.1;
            aF[i] = (float)av; bF[i] = (float)bv; vF[i] = (float)vv;
            aD[i] = av; bD[i] = bv; vD[i] = vv;
            ySignF[i] = (i % 2 == 0) ? 1f : -1f;
            ySignD[i] = (i % 2 == 0) ? 1.0 : -1.0;
            yInt[i] = (i % 2 == 0) ? 1 : -1;
        }
        for (int r = 0; r < rows; r++) yRow[r] = (r % 2 == 0) ? 1 : -1;

        var tAF = new Tensor<float>(aF, new[] { rows, classes });
        var tBF = new Tensor<float>(bF, new[] { rows, classes });
        var tVF = new Tensor<float>(vF, new[] { rows, classes });
        var tAD = new Tensor<double>(aD, new[] { rows, classes });
        var tBD = new Tensor<double>(bD, new[] { rows, classes });
        var tVD = new Tensor<double>(vD, new[] { rows, classes });
        var tYSignF = new Tensor<float>(ySignF, new[] { rows, classes });
        var tYSignD = new Tensor<double>(ySignD, new[] { rows, classes });
        var tYInt = new Tensor<int>(yInt, new[] { rows, classes });
        var tYRow = new Tensor<int>(yRow, new[] { rows });

        Assert.Equal(Losses.SmoothL1Loss(tAD, tBD, 0.5, LossReduction.Mean)[0], Losses.SmoothL1Loss(tAF, tBF, 0.5, LossReduction.Mean)[0], 3);
        Assert.Equal(Losses.SmoothL1Loss(tAD, tBD, 0.0, LossReduction.Sum)[0], Losses.SmoothL1Loss(tAF, tBF, 0.0, LossReduction.Sum)[0], 3);
        Assert.Equal(Losses.PoissonNllLoss(tAD, tBD, true, true, 1e-8, LossReduction.Mean)[0], Losses.PoissonNllLoss(tAF, tBF, true, true, 1e-8, LossReduction.Mean)[0], 3);
        Assert.Equal(Losses.GaussianNllLoss(tAD, tBD, tVD, true, 1e-6, LossReduction.Mean)[0], Losses.GaussianNllLoss(tAF, tBF, tVF, true, 1e-6, LossReduction.Mean)[0], 3);
        Assert.Equal(Losses.MultiLabelSoftMarginLoss(tAD, tBD, null, LossReduction.Mean)[0], Losses.MultiLabelSoftMarginLoss(tAF, tBF, null, LossReduction.Mean)[0], 3);
        Assert.Equal(Losses.TripletMarginLoss(tAD, tBD, tVD, 1.0, 2.0, 1e-6, LossReduction.Mean)[0], Losses.TripletMarginLoss(tAF, tBF, tVF, 1.0, 2.0, 1e-6, LossReduction.Mean)[0], 3);
        Assert.Equal(Losses.MarginRankingLoss(tAD, tBD, tYSignD, 0.5, LossReduction.Mean)[0], Losses.MarginRankingLoss(tAF, tBF, tYSignF, 0.5, LossReduction.Mean)[0], 3);
        Assert.Equal(Losses.CosineEmbeddingLoss(tAD, tBD, tYRow, 0.2, LossReduction.Mean)[0], Losses.CosineEmbeddingLoss(tAF, tBF, tYRow, 0.2, LossReduction.Mean)[0], 3);
        Assert.Equal(Losses.HingeEmbeddingLoss(tAD, tYInt, 1.0, LossReduction.Mean)[0], Losses.HingeEmbeddingLoss(tAF, tYInt, 1.0, LossReduction.Mean)[0], 3);
        Assert.Equal(Losses.KLDiv(tAD, tBD, false, LossReduction.Mean)[0], Losses.KLDiv(tAF, tBF, false, LossReduction.Mean)[0], 3);
        Assert.Equal(Losses.KLDiv(tAD, tBD, true, LossReduction.Sum)[0], Losses.KLDiv(tAF, tBF, true, LossReduction.Sum)[0], 3);

        // Verify None reduction matches Mean
        var klNone = Losses.KLDiv(tAD, tBD, false, LossReduction.None);
        double sum = 0;
        for (int i = 0; i < klNone.Length; i++) sum += klNone.GetFlat(i);
        Assert.Equal(sum / klNone.Length, Losses.KLDiv(tAD, tBD, false, LossReduction.Mean)[0], 10);
    }

    [Fact]
    public void MeshConvolution_SpiralAndDiffusion_ForwardAndBackward_FloatAndDouble()
    {
        PoisonPools();
        var rng = new Random(2802);
        int V = 16, inC = 6, outC = 4, spiralLen = 4;
        var vF = new float[V * inC]; var vD = new double[V * inC];
        var wF = new float[outC * inC * spiralLen]; var wD = new double[outC * inC * spiralLen];
        var bF = new float[outC]; var bD = new double[outC];
        var gF = new float[V * outC]; var gD = new double[V * outC];
        var idx = new int[V * spiralLen];
        for (int i = 0; i < vF.Length; i++) { double x = rng.NextDouble() - 0.5; vF[i] = (float)x; vD[i] = x; }
        for (int i = 0; i < wF.Length; i++) { double x = (rng.NextDouble() - 0.5) * 0.5; wF[i] = (float)x; wD[i] = x; }
        for (int i = 0; i < bF.Length; i++) { double x = rng.NextDouble() - 0.5; bF[i] = (float)x; bD[i] = x; }
        for (int i = 0; i < gF.Length; i++) { double x = rng.NextDouble() - 0.5; gF[i] = (float)x; gD[i] = x; }
        for (int v = 0; v < V; v++)
            for (int s = 0; s < spiralLen; s++)
                idx[v * spiralLen + s] = (s == spiralLen - 1 && v % 5 == 0) ? -1 : (v + s) % V;

        var tvF = new Tensor<float>(vF, new[] { V, inC });
        var tvD = new Tensor<double>(vD, new[] { V, inC });
        var ti = new Tensor<int>(idx, new[] { V, spiralLen });
        var twF = new Tensor<float>(wF, new[] { outC, inC * spiralLen });
        var twD = new Tensor<double>(wD, new[] { outC, inC * spiralLen });
        var tbF = new Tensor<float>(bF, new[] { outC });
        var tbD = new Tensor<double>(bD, new[] { outC });
        var tgF = new Tensor<float>(gF, new[] { V, outC });
        var tgD = new Tensor<double>(gD, new[] { V, outC });

        var sOutF = MeshConvolutionOperations.SpiralConv(tvF, ti, twF, tbF);
        var sOutD = MeshConvolutionOperations.SpiralConv(tvD, ti, twD, tbD);
        for (int i = 0; i < sOutF.Length; i++) Assert.Equal(sOutD.GetFlat(i), sOutF.GetFlat(i), 4);

        var sInGF = MeshConvolutionOperations.SpiralConvBackwardInput(tgF, ti, twF, inC);
        var sInGD = MeshConvolutionOperations.SpiralConvBackwardInput(tgD, ti, twD, inC);
        for (int i = 0; i < sInGF.Length; i++) Assert.Equal(sInGD.GetFlat(i), sInGF.GetFlat(i), 4);

        var sWGF = MeshConvolutionOperations.SpiralConvBackwardWeights(tgF, tvF, ti);
        var sWGD = MeshConvolutionOperations.SpiralConvBackwardWeights(tgD, tvD, ti);
        for (int i = 0; i < sWGF.Length; i++) Assert.Equal(sWGD.GetFlat(i), sWGF.GetFlat(i), 4);

        var sBGF = MeshConvolutionOperations.SpiralConvBackwardBias(tgF);
        var sBGD = MeshConvolutionOperations.SpiralConvBackwardBias(tgD);
        for (int i = 0; i < sBGF.Length; i++) Assert.Equal(sBGD.GetFlat(i), sBGF.GetFlat(i), 4);

        // DiffusionConv + Backward (symmetric Laplacian)
        var lapF = new float[V * V]; var lapD = new double[V * V];
        for (int v = 0; v < V; v++)
        {
            int next = (v + 1) % V, prev = (v + V - 1) % V;
            lapF[v * V + v] = 2f; lapD[v * V + v] = 2.0;
            lapF[v * V + next] = -1f; lapD[v * V + next] = -1.0;
            lapF[v * V + prev] = -1f; lapD[v * V + prev] = -1.0;
        }
        var dwF = new float[outC * inC]; var dwD = new double[outC * inC];
        for (int i = 0; i < dwF.Length; i++) { double x = (rng.NextDouble() - 0.5) * 0.5; dwF[i] = (float)x; dwD[i] = x; }
        var tLapF = new Tensor<float>(lapF, new[] { V, V });
        var tLapD = new Tensor<double>(lapD, new[] { V, V });
        var tDwF = new Tensor<float>(dwF, new[] { outC, inC });
        var tDwD = new Tensor<double>(dwD, new[] { outC, inC });

        var dOutF = MeshConvolutionOperations.DiffusionConv(tvF, tLapF, tDwF, tbF, 0.1f);
        var dOutD = MeshConvolutionOperations.DiffusionConv(tvD, tLapD, tDwD, tbD, 0.1);
        for (int i = 0; i < dOutF.Length; i++) Assert.Equal(dOutD.GetFlat(i), dOutF.GetFlat(i), 4);

        var (dIgF, dWgF, dBgF) = MeshConvolutionOperations.DiffusionConvBackward(tgF, tvF, tLapF, tDwF, 0.1f);
        var (dIgD, dWgD, dBgD) = MeshConvolutionOperations.DiffusionConvBackward(tgD, tvD, tLapD, tDwD, 0.1);
        for (int i = 0; i < dIgF.Length; i++) Assert.Equal(dIgD.GetFlat(i), dIgF.GetFlat(i), 4);
        for (int i = 0; i < dWgF.Length; i++) Assert.Equal(dWgD.GetFlat(i), dWgF.GetFlat(i), 4);
        for (int i = 0; i < dBgF.Length; i++) Assert.Equal(dBgD.GetFlat(i), dBgF.GetFlat(i), 4);
    }

    [Fact]
    public void GaussianSplatting_ProjectRasterizeSH_FloatAndDouble()
    {
        PoisonPools();
        var rng = new Random(2803);
        int N = 12, W = 16, H = 16, C = 3;
        var m3F = new float[N * 3]; var m3D = new double[N * 3];
        var c3F = new float[N * 6]; var c3D = new double[N * 6];
        var colF = new float[N * C]; var colD = new double[N * C];
        var opF = new float[N]; var opD = new double[N];
        for (int i = 0; i < N; i++)
        {
            m3D[i * 3] = rng.NextDouble() * 2 - 1; m3F[i * 3] = (float)m3D[i * 3];
            m3D[i * 3 + 1] = rng.NextDouble() * 2 - 1; m3F[i * 3 + 1] = (float)m3D[i * 3 + 1];
            m3D[i * 3 + 2] = rng.NextDouble() * 2 + 2.0; m3F[i * 3 + 2] = (float)m3D[i * 3 + 2];
            c3D[i * 6] = 0.5; c3D[i * 6 + 3] = 0.5; c3D[i * 6 + 5] = 0.5;
            c3F[i * 6] = 0.5f; c3F[i * 6 + 3] = 0.5f; c3F[i * 6 + 5] = 0.5f;
            for (int c = 0; c < C; c++) { double v = rng.NextDouble(); colD[i * C + c] = v; colF[i * C + c] = (float)v; }
            opD[i] = rng.NextDouble(); opF[i] = (float)opD[i];
        }
        var viewF = Matrix<float>.CreateIdentity(4);
        var projF = Matrix<float>.CreateIdentity(4);
        var viewD = Matrix<double>.CreateIdentity(4);
        var projD = Matrix<double>.CreateIdentity(4);

        GaussianSplattingOperations.ProjectGaussians3DTo2D(
            new Tensor<float>(m3F, new[] { N, 3 }), new Tensor<float>(c3F, new[] { N, 6 }),
            viewF, projF, W, H, out var m2F, out var cov2F, out var dF, out var visF);
        GaussianSplattingOperations.ProjectGaussians3DTo2D(
            new Tensor<double>(m3D, new[] { N, 3 }), new Tensor<double>(c3D, new[] { N, 6 }),
            viewD, projD, W, H, out var m2D, out var cov2D, out var dD, out var visD);
        for (int i = 0; i < N; i++) Assert.Equal(visD[i], visF[i]);
        for (int i = 0; i < m2F.Length; i++) Assert.Equal(m2D.GetFlat(i), m2F.GetFlat(i), 3);

        var imgF = GaussianSplattingOperations.RasterizeGaussians(m2F, cov2F, new Tensor<float>(colF, new[] { N, C }), new Tensor<float>(opF, new[] { N }), dF, W, H, 8);
        var imgD = GaussianSplattingOperations.RasterizeGaussians(m2D, cov2D, new Tensor<double>(colD, new[] { N, C }), new Tensor<double>(opD, new[] { N }), dD, W, H, 8);
        for (int i = 0; i < imgF.Length; i++) Assert.Equal(imgD.GetFlat(i), imgF.GetFlat(i), 3);

        var ogF = new float[H * W * C]; var ogD = new double[H * W * C];
        for (int i = 0; i < ogF.Length; i++) { double v = rng.NextDouble() - 0.5; ogF[i] = (float)v; ogD[i] = v; }
        GaussianSplattingOperations.RasterizeGaussiansBackward(m2F, cov2F, new Tensor<float>(colF, new[] { N, C }), new Tensor<float>(opF, new[] { N }), dF, W, H,
            new Tensor<float>(ogF, new[] { H, W, C }), 8, out var mgF, out var cgF, out var colgF, out var opgF);
        GaussianSplattingOperations.RasterizeGaussiansBackward(m2D, cov2D, new Tensor<double>(colD, new[] { N, C }), new Tensor<double>(opD, new[] { N }), dD, W, H,
            new Tensor<double>(ogD, new[] { H, W, C }), 8, out var mgD, out var cgD, out var colgD, out var opgD);
        for (int i = 0; i < mgF.Length; i++) Assert.Equal(mgD.GetFlat(i), mgF.GetFlat(i), 2);
        for (int i = 0; i < cgF.Length; i++) Assert.Equal(cgD.GetFlat(i), cgF.GetFlat(i), 2);
        for (int i = 0; i < colgF.Length; i++) Assert.Equal(colgD.GetFlat(i), colgF.GetFlat(i), 2);
        for (int i = 0; i < opgF.Length; i++) Assert.Equal(opgD.GetFlat(i), opgF.GetFlat(i), 2);

        // Spherical Harmonics degree 3
        int basisCount = 16;
        var shF = new float[N * basisCount * C]; var shD = new double[N * basisCount * C];
        for (int i = 0; i < shF.Length; i++) { double v = (rng.NextDouble() - 0.5) * 0.5; shF[i] = (float)v; shD[i] = v; }
        var shOutF = GaussianSplattingOperations.EvaluateSphericalHarmonics(new Tensor<float>(shF, new[] { N, basisCount, C }), new Tensor<float>(m3F, new[] { N, 3 }), 3);
        var shOutD = GaussianSplattingOperations.EvaluateSphericalHarmonics(new Tensor<double>(shD, new[] { N, basisCount, C }), new Tensor<double>(m3D, new[] { N, 3 }), 3);
        for (int i = 0; i < shOutF.Length; i++) Assert.Equal(shOutD.GetFlat(i), shOutF.GetFlat(i), 4);
    }

    [Fact]
    public void CpuRnn_LstmGruPlain_ForwardAndBackward_FloatAndDouble()
    {
        PoisonPools();
        var rng = new Random(2804);
        var rnn = new CpuRnn();
        int T = 4, B = 2, I = 5, H = 6;
        var inF = new float[T * B * I]; var inD = new double[T * B * I];
        var goF = new float[T * B * H]; var goD = new double[T * B * H];
        for (int i = 0; i < inF.Length; i++) { double v = rng.NextDouble() - 0.5; inF[i] = (float)v; inD[i] = v; }
        for (int i = 0; i < goF.Length; i++) { double v = rng.NextDouble() - 0.5; goF[i] = (float)v; goD[i] = v; }
        var opts = new RnnOptions { HiddenSize = H, NumLayers = 1, Bidirectional = false };

        foreach (var cell in new[] { RnnCellType.Lstm, RnnCellType.Gru, RnnCellType.RnnTanh })
        {
            int G = cell == RnnCellType.Lstm ? 4 : cell == RnnCellType.Gru ? 3 : 1;
            int wLen = G * H * I + G * H * H + 2 * G * H;
            var wF = new float[wLen]; var wD = new double[wLen];
            for (int i = 0; i < wLen; i++) { double v = (rng.NextDouble() - 0.5) * 0.3; wF[i] = (float)v; wD[i] = v; }
            var h0F = new Tensor<float>(new[] { 1, B, H });
            var h0D = new Tensor<double>(new[] { 1, B, H });
            Tensor<float>? c0F = cell == RnnCellType.Lstm ? new Tensor<float>(new[] { 1, B, H }) : null;
            Tensor<double>? c0D = cell == RnnCellType.Lstm ? new Tensor<double>(new[] { 1, B, H }) : null;

            var (oF, hnF, _) = rnn.ForwardRnn(cell, new Tensor<float>(inF, new[] { T, B, I }), h0F, c0F, new Tensor<float>(wF, new[] { wLen }), opts);
            var (oD, hnD, _) = rnn.ForwardRnn(cell, new Tensor<double>(inD, new[] { T, B, I }), h0D, c0D, new Tensor<double>(wD, new[] { wLen }), opts);
            for (int i = 0; i < oF.Length; i++) Assert.Equal(oD.GetFlat(i), oF.GetFlat(i), 4);
            for (int i = 0; i < hnF.Length; i++) Assert.Equal(hnD.GetFlat(i), hnF.GetFlat(i), 4);

            var (giF, ghF, _, gwF) = rnn.BackwardRnn(cell, new Tensor<float>(inF, new[] { T, B, I }), h0F, c0F,
                new Tensor<float>(goF, new[] { T, B, H }), null, null, new Tensor<float>(wF, new[] { wLen }), opts);
            var (giD, ghD, _, gwD) = rnn.BackwardRnn(cell, new Tensor<double>(inD, new[] { T, B, I }), h0D, c0D,
                new Tensor<double>(goD, new[] { T, B, H }), null, null, new Tensor<double>(wD, new[] { wLen }), opts);
            for (int i = 0; i < giF.Length; i++) Assert.Equal(giD.GetFlat(i), giF.GetFlat(i), 4);
            for (int i = 0; i < ghF.Length; i++) Assert.Equal(ghD.GetFlat(i), ghF.GetFlat(i), 4);
            for (int i = 0; i < gwF.Length; i++) Assert.Equal(gwD.GetFlat(i), gwF.GetFlat(i), 4);
        }
    }

    [Fact]
    public void CpuGeometry_BicubicInterpolateAndGridSample_FloatAndDouble()
    {
        PoisonPools();
        var eng = new CpuEngine();
        var rng = new Random(2805);
        int N = 2, C = 3, H = 8, W = 8, outH = 12, outW = 10;
        var inF = new float[N * C * H * W]; var inD = new double[N * C * H * W];
        for (int i = 0; i < inF.Length; i++) { double v = rng.NextDouble() * 2 - 1; inF[i] = (float)v; inD[i] = v; }
        var tInF = new Tensor<float>(inF, new[] { N, C, H, W });
        var tInD = new Tensor<double>(inD, new[] { N, C, H, W });

        var bicF = eng.Interpolate(tInF, new[] { outH, outW }, InterpolateMode.Bicubic, alignCorners: false);
        var bicD = eng.Interpolate(tInD, new[] { outH, outW }, InterpolateMode.Bicubic, alignCorners: false);
        for (int i = 0; i < bicF.Length; i++) Assert.Equal(bicD.GetFlat(i), bicF.GetFlat(i), 4);

        var gridF = new float[N * outH * outW * 2]; var gridD = new double[N * outH * outW * 2];
        var goF = new float[N * C * outH * outW]; var goD = new double[N * C * outH * outW];
        for (int i = 0; i < gridF.Length; i++) { double v = rng.NextDouble() * 2.2 - 1.1; gridF[i] = (float)v; gridD[i] = v; }
        for (int i = 0; i < goF.Length; i++) { double v = rng.NextDouble() - 0.5; goF[i] = (float)v; goD[i] = v; }
        var tGridF = new Tensor<float>(gridF, new[] { N, outH, outW, 2 });
        var tGridD = new Tensor<double>(gridD, new[] { N, outH, outW, 2 });
        var tGoF = new Tensor<float>(goF, new[] { N, C, outH, outW });
        var tGoD = new Tensor<double>(goD, new[] { N, C, outH, outW });

        foreach (var mode in new[] { GridSampleMode.Bilinear, GridSampleMode.Bicubic, GridSampleMode.Nearest })
        {
            var gsF = eng.GridSample(tInF, tGridF, mode, GridSamplePadding.Border, alignCorners: false);
            var gsD = eng.GridSample(tInD, tGridD, mode, GridSamplePadding.Border, alignCorners: false);
            for (int i = 0; i < gsF.Length; i++) Assert.True(Math.Abs(gsD.GetFlat(i) - gsF.GetFlat(i)) < 1e-4);

            var giF = eng.GridSampleBackwardInput(tGoF, tGridF, new[] { N, C, H, W }, mode, GridSamplePadding.Border, alignCorners: false);
            var giD = eng.GridSampleBackwardInput(tGoD, tGridD, new[] { N, C, H, W }, mode, GridSamplePadding.Border, alignCorners: false);
            for (int i = 0; i < giF.Length; i++) Assert.True(Math.Abs(giD.GetFlat(i) - giF.GetFlat(i)) < 1e-4);

            var ggF = eng.GridSampleBackwardGrid(tGoF, tInF, tGridF, mode, GridSamplePadding.Border, alignCorners: false);
            var ggD = eng.GridSampleBackwardGrid(tGoD, tInD, tGridD, mode, GridSamplePadding.Border, alignCorners: false);
            for (int i = 0; i < ggF.Length; i++) Assert.True(Math.Abs(ggD.GetFlat(i) - ggF.GetFlat(i)) < 1e-4);
        }
    }

    [Fact]
    public void SparseTensor_FromDenseCoalesceCsrCscToDense_FloatAndDouble()
    {
        PoisonPools();
        var rng = new Random(2806);
        int R = 32, C = 24;
        var dF = new float[R * C]; var dD = new double[R * C];
        for (int i = 0; i < dF.Length; i++)
        {
            if (rng.NextDouble() < 0.25)
            {
                double v = rng.NextDouble() * 2 - 1;
                dF[i] = (float)v;
                dD[i] = v;
            }
        }
        var spF = SparseTensor<float>.FromDense(new Tensor<float>(dF, new[] { R, C }));
        var spD = SparseTensor<double>.FromDense(new Tensor<double>(dD, new[] { R, C }));
        Assert.Equal(spD.NonZeroCount, spF.NonZeroCount);

        var csrF = spF.ToCsr();
        var cscF = csrF.ToCsc();
        var backF = cscF.ToDense();
        var backD = spD.ToCsr().ToCsc().ToDense();
        for (int i = 0; i < backF.Length; i++)
        {
            Assert.Equal(dF[i], backF.GetFlat(i), 5);
            Assert.Equal(dD[i], backD.GetFlat(i), 12);
        }

        // Duplicate entries + cancellation in Coalesce
        var dup = new SparseTensor<float>(4, 4, new[] { 1, 0, 1, 2, 2 }, new[] { 2, 1, 2, 3, 3 }, new[] { 1.5f, 2.0f, 0.5f, 3.0f, -3.0f });
        var coal = dup.Coalesce();
        Assert.Equal(2, coal.NonZeroCount);
        var denseCoal = coal.ToDense();
        Assert.Equal(2.0f, denseCoal[0, 1], 5);
        Assert.Equal(2.0f, denseCoal[1, 2], 5);
        Assert.Equal(0.0f, denseCoal[2, 3], 5);
    }
}
