using System;
using System.Buffers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Groups;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Fft;
using AiDotNet.Tensors.NN.Parametrizations;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave29Tests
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
    }

    [Fact]
    public void Parametrizations_WeightSpectralOrthogonal_FloatAndDouble()
    {
        PoisonPools();
        var rng = new Random(2901);
        int rows = 12, cols = 10;
        var wF = new float[rows * cols]; var wD = new double[rows * cols];
        for (int i = 0; i < wF.Length; i++) { double v = rng.NextDouble() * 2 - 1; wF[i] = (float)v; wD[i] = v; }
        var twF = new Tensor<float>(wF, new[] { rows, cols });
        var twD = new Tensor<double>(wD, new[] { rows, cols });

        var wnF = new WeightNorm<float>(twF, dim: 0);
        var wnD = new WeightNorm<double>(twD, dim: 0);
        var wnOutF = wnF.Forward(twF);
        var wnOutD = wnD.Forward(twD);
        for (int i = 0; i < wnOutF.Length; i++) Assert.True(Math.Abs(wnOutD.GetFlat(i) - wnOutF.GetFlat(i)) < 1e-4);

        var snF = new SpectralNorm<float>(rows, iters: 5);
        var snD = new SpectralNorm<double>(rows, iters: 5);
        var snOutF = snF.Forward(twF);
        var snOutD = snD.Forward(twD);
        for (int i = 0; i < snOutF.Length; i++) Assert.True(Math.Abs(snOutD.GetFlat(i) - snOutF.GetFlat(i)) < 1e-4);

        int n = 8;
        var sqF = new float[n * n]; var sqD = new double[n * n];
        for (int i = 0; i < sqF.Length; i++) { double v = (rng.NextDouble() - 0.5) * 0.8; sqF[i] = (float)v; sqD[i] = v; }
        var orthF = new OrthogonalParametrization<float>().Forward(new Tensor<float>(sqF, new[] { n, n }));
        var orthD = new OrthogonalParametrization<double>().Forward(new Tensor<double>(sqD, new[] { n, n }));
        for (int i = 0; i < orthF.Length; i++) Assert.True(Math.Abs(orthD.GetFlat(i) - orthF.GetFlat(i)) < 1e-4);
        // Verify Q^T Q == I
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
            {
                double dot = 0;
                for (int k = 0; k < n; k++) dot += orthD[k, i] * orthD[k, j];
                Assert.True(Math.Abs(dot - (i == j ? 1.0 : 0.0)) < 1e-9);
            }
    }

    [Fact]
    public void TorchModelOps_FakeQuantTopKTimeEmbCrf_FloatAndDouble()
    {
        PoisonPools();
        var eng = new CpuEngine();
        var rng = new Random(2902);

        // FakeQuantize
        int n = 64;
        var aF = new float[n]; var aD = new double[n];
        for (int i = 0; i < n; i++) { double v = rng.NextDouble() * 4 - 2; aF[i] = (float)v; aD[i] = v; }
        var fqF = eng.TensorFakeQuantize(new Tensor<float>(aF, new[] { 8, 8 }), numBits: 8, symmetric: true);
        var fqD = eng.TensorFakeQuantize(new Tensor<double>(aD, new[] { 8, 8 }), numBits: 8, symmetric: true);
        for (int i = 0; i < n; i++) Assert.True(Math.Abs(fqD.GetFlat(i) - fqF.GetFlat(i)) < 1e-4);

        // TopKSoftmax
        var tkF = eng.TensorTopKSoftmax(new Tensor<float>(aF, new[] { 8, 8 }), k: 3);
        var tkD = eng.TensorTopKSoftmax(new Tensor<double>(aD, new[] { 8, 8 }), k: 3);
        for (int i = 0; i < n; i++) Assert.True(Math.Abs(tkD.GetFlat(i) - tkF.GetFlat(i)) < 1e-4);

        // SinusoidalTimeEmbedding
        var tsF = new Tensor<float>(new[] { 0f, 1f, 5f, 100f }, new[] { 4 });
        var tsD = new Tensor<double>(new[] { 0.0, 1.0, 5.0, 100.0 }, new[] { 4 });
        var teF = eng.TensorSinusoidalTimeEmbedding(tsF, 16);
        var teD = eng.TensorSinusoidalTimeEmbedding(tsD, 16);
        for (int i = 0; i < teF.Length; i++) Assert.True(Math.Abs(teD.GetFlat(i) - teF.GetFlat(i)) < 1e-4);

        // CrfForward
        int B = 2, S = 5, T = 4;
        var emF = new float[B * S * T]; var emD = new double[B * S * T];
        var trF = new float[T * T]; var trD = new double[T * T];
        for (int i = 0; i < emF.Length; i++) { double v = rng.NextDouble() - 0.5; emF[i] = (float)v; emD[i] = v; }
        for (int i = 0; i < trF.Length; i++) { double v = rng.NextDouble() - 0.5; trF[i] = (float)v; trD[i] = v; }
        var crfF = eng.TensorCrfForward(new Tensor<float>(emF, new[] { B, S, T }), new Tensor<float>(trF, new[] { T, T }));
        var crfD = eng.TensorCrfForward(new Tensor<double>(emD, new[] { B, S, T }), new Tensor<double>(trD, new[] { T, T }));
        for (int i = 0; i < B; i++) Assert.True(Math.Abs(crfD.GetFlat(i) - crfF.GetFlat(i)) < 1e-4);
    }

    [Fact]
    public void Fft_RealAndComplexRoundTrip_FloatAndDouble()
    {
        PoisonPools();
        var rng = new Random(2903);
        int B = 4, N = 32;
        var xF = new float[B * N]; var xD = new double[B * N];
        for (int i = 0; i < xF.Length; i++) { double v = rng.NextDouble() * 2 - 1; xF[i] = (float)v; xD[i] = v; }
        var tF = new Tensor<float>(xF, new[] { B, N });
        var tD = new Tensor<double>(xD, new[] { B, N });

        var specF = Fft.RFft(tF);
        var specD = Fft.RFft(tD);
        for (int i = 0; i < specF.Length; i++) Assert.True(Math.Abs(specD.GetFlat(i) - specF.GetFlat(i)) < 1e-3);

        var recF = Fft.IRFft(specF, N);
        var recD = Fft.IRFft(specD, N);
        for (int i = 0; i < xF.Length; i++)
        {
            Assert.True(Math.Abs(recF.GetFlat(i) - xF[i]) < 1e-4);
            Assert.True(Math.Abs(recD.GetFlat(i) - xD[i]) < 1e-10);
        }

        // 2D RFft2 round-trip
        var t2F = new Tensor<float>(xF, new[] { 8, 16 });
        var t2D = new Tensor<double>(xD, new[] { 8, 16 });
        var s2F = Fft.RFft2(t2F);
        var s2D = Fft.RFft2(t2D);
        for (int i = 0; i < s2F.Length; i++) Assert.True(Math.Abs(s2D.GetFlat(i) - s2F.GetFlat(i)) < 1e-3);
    }

    [Fact]
    public void LinalgTorchParity_CholeskyInvLuUnpackGeqrfOrmqr_FloatAndDouble()
    {
        PoisonPools();
        var rng = new Random(2904);
        int n = 10;
        var aF = new float[n * n]; var aD = new double[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
            {
                double v = (rng.NextDouble() - 0.5) * 0.4 + (i == j ? 2.5 : 0.0);
                aF[i * n + j] = (float)v;
                aD[i * n + j] = v;
            }
        var tAF = new Tensor<float>(aF, new[] { n, n });
        var tAD = new Tensor<double>(aD, new[] { n, n });

        var (qrF, tauF) = Linalg.Geqrf(tAF);
        var (qrD, tauD) = Linalg.Geqrf(tAD);
        for (int i = 0; i < qrF.Length; i++) Assert.True(Math.Abs(qrD.GetFlat(i) - qrF.GetFlat(i)) < 1e-3);
        for (int i = 0; i < tauF.Length; i++) Assert.True(Math.Abs(tauD.GetFlat(i) - tauF.GetFlat(i)) < 1e-3);

        var ormF = Linalg.Ormqr(qrF, tauF, tAF, left: true, transpose: true);
        var ormD = Linalg.Ormqr(qrD, tauD, tAD, left: true, transpose: true);
        for (int i = 0; i < ormF.Length; i++) Assert.True(Math.Abs(ormD.GetFlat(i) - ormF.GetFlat(i)) < 1e-3);

        // SPD lower Cholesky factor for CholeskyInverse
        var lF = new float[n * n]; var lD = new double[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j <= i; j++)
            {
                double v = i == j ? 2.0 : (rng.NextDouble() - 0.5) * 0.2;
                lF[i * n + j] = (float)v;
                lD[i * n + j] = v;
            }
        var ciF = Linalg.CholeskyInverse(new Tensor<float>(lF, new[] { n, n }));
        var ciD = Linalg.CholeskyInverse(new Tensor<double>(lD, new[] { n, n }));
        for (int i = 0; i < ciF.Length; i++) Assert.True(Math.Abs(ciD.GetFlat(i) - ciF.GetFlat(i)) < 1e-4);

        var (luF, pivF) = Linalg.LuFactor(tAF);
        var (pF, luLF, luUF) = Linalg.LuUnpack(luF, pivF);
        var (luD, pivD) = Linalg.LuFactor(tAD);
        var (pD, luLD, luUD) = Linalg.LuUnpack(luD, pivD);
        for (int i = 0; i < luLF.Length; i++) Assert.True(Math.Abs(luLD.GetFlat(i) - luLF.GetFlat(i)) < 1e-3);
        for (int i = 0; i < luUF.Length; i++) Assert.True(Math.Abs(luUD.GetFlat(i) - luUF.GetFlat(i)) < 1e-3);
    }

    [Fact]
    public void LieGroups_So3AndSe3_ExpLogAdjointRoundTrip_FloatAndDouble()
    {
        var so3F = new So3Group<float>();
        var so3D = new So3Group<double>();
        var wF = new Vector<float>(new[] { 0.3f, -0.4f, 0.5f });
        var wD = new Vector<double>(new[] { 0.3, -0.4, 0.5 });
        var rF = so3F.Exp(wF);
        var rD = so3D.Exp(wD);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                Assert.True(Math.Abs(rD.Matrix[i, j] - rF.Matrix[i, j]) < 1e-5);
        var lwF = so3F.Log(rF);
        var lwD = so3D.Log(rD);
        for (int i = 0; i < 3; i++)
        {
            Assert.True(Math.Abs(lwF[i] - wF[i]) < 1e-5);
            Assert.True(Math.Abs(lwD[i] - wD[i]) < 1e-12);
        }

        var se3F = new Se3Group<float>();
        var se3D = new Se3Group<double>();
        var xiF = new Vector<float>(new[] { 0.3f, -0.4f, 0.5f, 1.2f, -0.7f, 0.9f });
        var xiD = new Vector<double>(new[] { 0.3, -0.4, 0.5, 1.2, -0.7, 0.9 });
        var gF = se3F.Exp(xiF);
        var gD = se3D.Exp(xiD);
        var lxiF = se3F.Log(gF);
        var lxiD = se3D.Log(gD);
        for (int i = 0; i < 6; i++)
        {
            Assert.True(Math.Abs(lxiF[i] - xiF[i]) < 1e-4);
            Assert.True(Math.Abs(lxiD[i] - xiD[i]) < 1e-11);
        }
        var adjF = se3F.Adjoint(gF);
        var adjD = se3D.Adjoint(gD);
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++)
                Assert.True(Math.Abs(adjD[i, j] - adjF[i, j]) < 1e-5);
    }
}
