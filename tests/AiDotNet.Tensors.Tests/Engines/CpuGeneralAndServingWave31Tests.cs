using System;
using System.Buffers;
using System.Collections.Generic;
using AiDotNet.Tensors.Distributions;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave31Tests
{
    private static void PoisonPools()
    {
        var f = ArrayPool<float>.Shared.Rent(4096);
        f.AsSpan().Fill(float.NaN);
        ArrayPool<float>.Shared.Return(f);

        var d = ArrayPool<double>.Shared.Rent(4096);
        d.AsSpan().Fill(double.NaN);
        ArrayPool<double>.Shared.Return(d);
    }

    [Fact]
    public void TorchComplex_FloatAndDouble_RoundTripAndAngle_Parity()
    {
        var engine = new CpuEngine();
        var rng = new Random(311);
        int n = 64;
        var refArr = new float[n]; var imfArr = new float[n];
        var redArr = new double[n]; var imdArr = new double[n];
        for (int i = 0; i < n; i++)
        {
            double r = rng.NextDouble() * 4.0 - 2.0;
            double im = rng.NextDouble() * 4.0 - 2.0;
            refArr[i] = (float)r; imfArr[i] = (float)im;
            redArr[i] = r; imdArr[i] = im;
        }
        refArr[0] = float.NaN; redArr[0] = double.NaN;
        refArr[1] = -0.0f; redArr[1] = -0.0;
        refArr[2] = float.NegativeInfinity; redArr[2] = double.NegativeInfinity;

        var tfRe = new Tensor<float>(refArr, new[] { 8, 8 });
        var tfIm = new Tensor<float>(imfArr, new[] { 8, 8 });
        var tdRe = new Tensor<double>(redArr, new[] { 8, 8 });
        var tdIm = new Tensor<double>(imdArr, new[] { 8, 8 });

        var cf = engine.TensorComplex(tfRe, tfIm);
        var cd = engine.TensorComplex(tdRe, tdIm);
        var outReF = engine.TensorReal(cf);
        var outImF = engine.TensorImag(cf);
        var outReD = engine.TensorReal(cd);
        var outImD = engine.TensorImag(cd);

        var viewRealF = engine.TensorViewAsReal(cf);
        var backCf = engine.TensorViewAsComplex(viewRealF);
        Assert.Equal(new[] { 8, 8, 2 }, viewRealF.Shape.ToArray());
        Assert.Equal(new[] { 8, 8 }, backCf.Shape.ToArray());

        for (int i = 1; i < n; i++)
        {
            Assert.Equal(refArr[i], outReF.AsSpan()[i]);
            Assert.Equal(imfArr[i], outImF.AsSpan()[i]);
            Assert.Equal(redArr[i], outReD.AsSpan()[i]);
            Assert.Equal(imdArr[i], outImD.AsSpan()[i]);
            Assert.Equal(refArr[i], backCf.AsSpan()[i].Real);
            Assert.Equal(imfArr[i], backCf.AsSpan()[i].Imaginary);
        }

        var angF = engine.TensorAngle(tfRe);
        var angD = engine.TensorAngle(tdRe);
        Assert.True(float.IsNaN(angF.AsSpan()[0]));
        Assert.True(double.IsNaN(angD.AsSpan()[0]));
        Assert.Equal(0f, angF.AsSpan()[1]);
        Assert.Equal(0.0, angD.AsSpan()[1]);
        Assert.True(Math.Abs(angF.AsSpan()[2] - (float)Math.PI) < 1e-6);
        Assert.True(Math.Abs(angD.AsSpan()[2] - Math.PI) < 1e-12);
        for (int i = 3; i < n; i++)
            Assert.True(Math.Abs(angF.AsSpan()[i] - angD.AsSpan()[i]) < 1e-6);
    }

    [Fact]
    public void TensorNames_RenameRefineAlignToAlignAsAlignTensors_Parity()
    {
        var t = new Tensor<float>(new[] { 2, 3, 4 });
        Assert.False(t.HasNames());

        var named = t.Rename("N", "C", "W");
        Assert.True(named.HasNames());
        Assert.Equal("C", named.Names[1]);

        var mapped = named.Rename(new Dictionary<string, string> { { "W", "L" } });
        Assert.Equal("L", mapped.Names[2]);

        var partial = t.Rename(null, "C", null);
        var refined = partial.RefineNames("N", "...", "W");
        Assert.Equal("N", refined.Names[0]);
        Assert.Equal("C", refined.Names[1]);
        Assert.Equal("W", refined.Names[2]);

        var aligned = refined.AlignTo("W", "H", "...");
        Assert.Equal(new[] { 4, 1, 2, 3 }, aligned.Shape.ToArray());
        Assert.Equal("W", aligned.Names[0]);
        Assert.Equal("H", aligned.Names[1]);
        Assert.Equal("N", aligned.Names[2]);
        Assert.Equal("C", aligned.Names[3]);

        var alignedAs = refined.AlignAs(aligned);
        Assert.Equal(aligned.Shape.ToArray(), alignedAs.Shape.ToArray());

        var batch = Tensor<float>.AlignTensors(refined, aligned);
        Assert.Equal(2, batch.Length);
        Assert.Equal(aligned.Shape.ToArray(), batch[0].Shape.ToArray());
    }

    [Fact]
    public void Octonion_FloatAndDouble_ArithmeticAndInverse_Parity()
    {
        var af = new Octonion<float>(1.2f, -0.5f, 0.3f, 0.7f, -0.2f, 0.4f, -0.6f, 0.1f);
        var bf = new Octonion<float>(0.8f, 0.2f, -0.4f, 0.5f, 0.3f, -0.1f, 0.2f, -0.7f);
        var ad = new Octonion<double>(1.2, -0.5, 0.3, 0.7, -0.2, 0.4, -0.6, 0.1);
        var bd = new Octonion<double>(0.8, 0.2, -0.4, 0.5, 0.3, -0.1, 0.2, -0.7);

        var prodF = af * bf;
        var prodD = ad * bd;
        Assert.True(Math.Abs(prodF.Scalar - prodD.Scalar) < 1e-5);
        Assert.True(Math.Abs(prodF.E1 - prodD.E1) < 1e-5);
        Assert.True(Math.Abs(prodF.E2 - prodD.E2) < 1e-5);
        Assert.True(Math.Abs(prodF.E3 - prodD.E3) < 1e-5);
        Assert.True(Math.Abs(prodF.E4 - prodD.E4) < 1e-5);
        Assert.True(Math.Abs(prodF.E5 - prodD.E5) < 1e-5);
        Assert.True(Math.Abs(prodF.E6 - prodD.E6) < 1e-5);
        Assert.True(Math.Abs(prodF.E7 - prodD.E7) < 1e-5);

        var idF = af * af.Inverse();
        var idD = ad * ad.Inverse();
        Assert.True(Math.Abs(idF.Scalar - 1f) < 1e-5);
        Assert.True(Math.Abs(idF.VectorMagnitude) < 1e-5);
        Assert.True(Math.Abs(idD.Scalar - 1.0) < 1e-12);
        Assert.True(Math.Abs(idD.VectorMagnitude) < 1e-12);

        var sumF = (af + bf) - bf;
        Assert.True(Math.Abs(sumF.Scalar - af.Scalar) < 1e-6);
        Assert.True(Math.Abs(af.Magnitude - ad.Magnitude) < 1e-5);
    }

    [Fact]
    public void Multivector_FloatAndDouble_ProductsAndOps_Parity()
    {
        var alg = new CliffordAlgebra(3, 0, 0);
        int basis = alg.BasisCount;
        var rng = new Random(314);
        var af = new float[basis]; var bf = new float[basis];
        var ad = new double[basis]; var bd = new double[basis];
        for (int i = 0; i < basis; i++)
        {
            ad[i] = rng.NextDouble() * 2.0 - 1.0;
            bd[i] = rng.NextDouble() * 2.0 - 1.0;
            af[i] = (float)ad[i];
            bf[i] = (float)bd[i];
        }

        var mf1 = new Multivector<float>(alg, af);
        var mf2 = new Multivector<float>(alg, bf);
        var md1 = new Multivector<double>(alg, ad);
        var md2 = new Multivector<double>(alg, bd);

        var gpF = mf1.GeometricProduct(mf2);
        var gpD = md1.GeometricProduct(md2);
        var opF = mf1.OuterProduct(mf2);
        var opD = md1.OuterProduct(md2);
        var ipF = mf1.InnerProduct(mf2);
        var ipD = md1.InnerProduct(md2);
        var addF = mf1 + mf2;
        var addD = md1 + md2;
        var subF = mf1 - mf2;
        var subD = md1 - md2;
        var scF = mf1.Scale(2.5f);
        var scD = md1.Scale(2.5);
        var negF = mf1.Negate();
        var negD = md1.Negate();

        Assert.True(Math.Abs(mf1.Magnitude - md1.Magnitude) < 1e-5);
        for (int i = 0; i < basis; i++)
        {
            Assert.True(Math.Abs(gpF[i] - gpD[i]) < 1e-4);
            Assert.True(Math.Abs(opF[i] - opD[i]) < 1e-4);
            Assert.True(Math.Abs(ipF[i] - ipD[i]) < 1e-4);
            Assert.True(Math.Abs(addF[i] - addD[i]) < 1e-5);
            Assert.True(Math.Abs(subF[i] - subD[i]) < 1e-5);
            Assert.True(Math.Abs(scF[i] - scD[i]) < 1e-5);
            Assert.True(Math.Abs(negF[i] - negD[i]) < 1e-5);
        }
    }

    [Fact]
    public void EigDecomposition_PooledWorkspace_FloatAndDouble_Parity()
    {
        PoisonPools();
        int n = 10;
        var rng = new Random(315);
        var af = new float[2 * n * n];
        var ad = new double[2 * n * n];
        for (int i = 0; i < af.Length; i++)
        {
            ad[i] = rng.NextDouble() * 2.0 - 1.0;
            af[i] = (float)ad[i];
        }
        var tf = new Tensor<float>(af, new[] { 2, n, n });
        var td = new Tensor<double>(ad, new[] { 2, n, n });

        var (wf, vf) = EigDecomposition.Compute(tf);
        var (wd, vd) = EigDecomposition.Compute(td);

        // Verify A * v = lambda * v for every real/complex eigenpair of batch 0 (double)
        var wdSpan = wd.AsSpan();
        var vdSpan = vd.AsSpan();
        for (int k = 0; k < n; k++)
        {
            double lr = wdSpan[k * 2];
            double li = wdSpan[k * 2 + 1];
            Assert.False(double.IsNaN(lr));
            Assert.False(double.IsNaN(li));
            for (int r = 0; r < n; r++)
            {
                double avr = 0.0, avi = 0.0;
                for (int c = 0; c < n; c++)
                {
                    double a = ad[r * n + c];
                    avr += a * vdSpan[(c * n + k) * 2];
                    avi += a * vdSpan[(c * n + k) * 2 + 1];
                }
                double vr = vdSpan[(r * n + k) * 2];
                double vi = vdSpan[(r * n + k) * 2 + 1];
                double lvr = lr * vr - li * vi;
                double lvi = lr * vi + li * vr;
                Assert.True(Math.Abs(avr - lvr) < 1e-9, $"Residual Re mismatch at k={k}, r={r}");
                Assert.True(Math.Abs(avi - lvi) < 1e-9, $"Residual Im mismatch at k={k}, r={r}");
            }
        }
        for (int i = 0; i < wf.Length; i++)
            Assert.False(float.IsNaN(wf.AsSpan()[i]));
    }

    [Fact]
    public void KLDivergence_MvnAndDirichlet_PooledAndTriangular_Parity()
    {
        PoisonPools();
        int batch = 3, d = 8;
        var rng = new Random(316);
        var locP = new float[batch * d];
        var locQ = new float[batch * d];
        var covP = new float[batch * d * d];
        var covQ = new float[batch * d * d];
        for (int b = 0; b < batch; b++)
        {
            for (int i = 0; i < d; i++)
            {
                locP[b * d + i] = (float)(rng.NextDouble() - 0.5);
                locQ[b * d + i] = (float)(rng.NextDouble() - 0.5);
            }
            // Build SPD matrices A*A^T + I
            var ap = new float[d * d]; var aq = new float[d * d];
            for (int i = 0; i < d * d; i++)
            {
                ap[i] = (float)(rng.NextDouble() * 0.4 - 0.2);
                aq[i] = (float)(rng.NextDouble() * 0.4 - 0.2);
            }
            for (int i = 0; i < d; i++)
                for (int j = 0; j < d; j++)
                {
                    float sp = i == j ? 1.0f : 0.0f;
                    float sq = i == j ? 1.2f : 0.0f;
                    for (int k = 0; k < d; k++)
                    {
                        sp += ap[i * d + k] * ap[j * d + k];
                        sq += aq[i * d + k] * aq[j * d + k];
                    }
                    covP[b * d * d + i * d + j] = sp;
                    covQ[b * d * d + i * d + j] = sq;
                }
        }

        var mvnP = new MultivariateNormalDistribution(locP, covP, d);
        var mvnQ = new MultivariateNormalDistribution(locQ, covQ, d);
        var klSelf = KLDivergence.Compute(mvnP, mvnP);
        var klPQ = KLDivergence.Compute(mvnP, mvnQ);
        for (int b = 0; b < batch; b++)
        {
            Assert.True(Math.Abs(klSelf[b]) < 1e-5, $"KL(P||P) should be 0, got {klSelf[b]}");
            Assert.True(klPQ[b] >= 0f && !float.IsNaN(klPQ[b]));
        }

        var concP = new float[] { 1.5f, 2.0f, 3.5f, 0.8f, 2.2f, 1.1f };
        var concQ = new float[] { 1.2f, 2.5f, 3.0f, 1.0f, 1.8f, 1.4f };
        var dirP = new DirichletDistribution(concP, 3);
        var dirQ = new DirichletDistribution(concQ, 3);
        var klDirSelf = KLDivergence.Compute(dirP, dirP);
        var klDirPQ = KLDivergence.Compute(dirP, dirQ);
        for (int b = 0; b < 2; b++)
        {
            Assert.True(Math.Abs(klDirSelf[b]) < 1e-5);
            Assert.True(klDirPQ[b] > 0f && !float.IsNaN(klDirPQ[b]));
        }
    }
}
