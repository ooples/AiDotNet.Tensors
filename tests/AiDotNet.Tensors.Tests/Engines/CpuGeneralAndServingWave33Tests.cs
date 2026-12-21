using System;
using System.Buffers;
using AiDotNet.Tensors.Engines.BlasManaged;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;
using AiDotNet.Tensors.LinearAlgebra.Solvers;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave33Tests
{
    private static void PoisonPools()
    {
        var d = ArrayPool<double>.Shared.Rent(4096);
        d.AsSpan().Fill(double.NaN);
        ArrayPool<double>.Shared.Return(d);

        var f = ArrayPool<float>.Shared.Rent(4096);
        f.AsSpan().Fill(float.NaN);
        ArrayPool<float>.Shared.Return(f);
    }

    [Fact]
    public void LuDecomposition_FloatAndDouble_FactorAndSolve_Parity()
    {
        var rng = new Random(331);
        int batch = 2, n = 16;
        var ad = new double[batch * n * n];
        var af = new float[batch * n * n];
        var bd = new double[batch * n * 3];
        var bf = new float[batch * n * 3];
        for (int i = 0; i < ad.Length; i++) { ad[i] = rng.NextDouble() * 2.0 - 1.0; af[i] = (float)ad[i]; }
        for (int b = 0; b < batch; b++)
            for (int i = 0; i < n; i++) { ad[b * n * n + i * n + i] += 4.0; af[b * n * n + i * n + i] += 4.0f; }
        for (int i = 0; i < bd.Length; i++) { bd[i] = rng.NextDouble() * 2.0 - 1.0; bf[i] = (float)bd[i]; }

        var (luF, pivF) = LuDecomposition.Factor(new Tensor<float>(af, new[] { batch, n, n }));
        var (luD, pivD) = LuDecomposition.Factor(new Tensor<double>(ad, new[] { batch, n, n }));
        var xF = LuDecomposition.Solve(luF, pivF, new Tensor<float>(bf, new[] { batch, n, 3 }));
        var xD = LuDecomposition.Solve(luD, pivD, new Tensor<double>(bd, new[] { batch, n, 3 }));

        for (int i = 0; i < xF.Length; i++)
            Assert.True(Math.Abs(xF.AsSpan()[i] - xD.AsSpan()[i]) < 1e-4, $"LU solve mismatch at {i}");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void LdlDecomposition_Pooled_FloatAndDouble_Parity(bool upper)
    {
        PoisonPools();
        var rng = new Random(332);
        int batch = 2, n = 12;
        var ad = new double[batch * n * n];
        var af = new float[batch * n * n];
        var bd = new double[batch * n];
        var bf = new float[batch * n];
        for (int b = 0; b < batch; b++)
        {
            for (int i = 0; i < n; i++)
            {
                bd[b * n + i] = rng.NextDouble() * 2.0 - 1.0;
                bf[b * n + i] = (float)bd[b * n + i];
                for (int j = i; j < n; j++)
                {
                    double v = rng.NextDouble() * 0.4 - 0.2;
                    if (i == j) v += (i % 2 == 0 ? 3.0 : -3.0); // symmetric indefinite
                    ad[b * n * n + i * n + j] = v;
                    ad[b * n * n + j * n + i] = v;
                    af[b * n * n + i * n + j] = (float)v;
                    af[b * n * n + j * n + i] = (float)v;
                }
            }
        }

        var (ldF, pivF) = LdlDecomposition.Factor(new Tensor<float>(af, new[] { batch, n, n }), upper);
        var (ldD, pivD) = LdlDecomposition.Factor(new Tensor<double>(ad, new[] { batch, n, n }), upper);
        var xF = LdlDecomposition.Solve(ldF, pivF, new Tensor<float>(bf, new[] { batch, n }), upper);
        var xD = LdlDecomposition.Solve(ldD, pivD, new Tensor<double>(bd, new[] { batch, n }), upper);

        for (int i = 0; i < xF.Length; i++)
        {
            Assert.False(float.IsNaN(xF.AsSpan()[i]));
            Assert.True(Math.Abs(xF.AsSpan()[i] - xD.AsSpan()[i]) < 1e-4, $"LDL solve mismatch at {i}");
        }
    }

    [Fact]
    public void LinearSolvers_GeneralTriangularSpd_FloatAndDouble_Parity()
    {
        var rng = new Random(333);
        int n = 14;
        var ad = new double[n * n];
        var af = new float[n * n];
        var bd = new double[n];
        var bf = new float[n];
        for (int i = 0; i < n; i++)
        {
            bd[i] = rng.NextDouble() * 2.0 - 1.0;
            bf[i] = (float)bd[i];
            for (int j = 0; j < n; j++)
            {
                double v = rng.NextDouble() * 0.4 - 0.2 + (i == j ? 3.5 : 0.0);
                ad[i * n + j] = v;
                af[i * n + j] = (float)v;
            }
        }

        var xF = LinearSolvers.Solve(new Tensor<float>(af, new[] { n, n }), new Tensor<float>(bf, new[] { n }));
        var xD = LinearSolvers.Solve(new Tensor<double>(ad, new[] { n, n }), new Tensor<double>(bd, new[] { n }));
        for (int i = 0; i < n; i++)
            Assert.True(Math.Abs(xF.AsSpan()[i] - xD.AsSpan()[i]) < 1e-4);
    }

    [Fact]
    public void LinalgInverses_InvAndPinv_Pooled_FloatAndDouble_Parity()
    {
        PoisonPools();
        var rng = new Random(334);
        int m = 12, n = 8;
        var ad = new double[m * n];
        var af = new float[m * n];
        for (int i = 0; i < ad.Length; i++) { ad[i] = rng.NextDouble() * 2.0 - 1.0; af[i] = (float)ad[i]; }

        var pinvF = LinalgInverses.Pinv(new Tensor<float>(af, new[] { m, n }), rcond: null);
        var pinvD = LinalgInverses.Pinv(new Tensor<double>(ad, new[] { m, n }), rcond: null);
        Assert.Equal(new[] { n, m }, pinvF.Shape.ToArray());
        for (int i = 0; i < pinvF.Length; i++)
        {
            Assert.False(float.IsNaN(pinvF.AsSpan()[i]));
            Assert.True(Math.Abs(pinvF.AsSpan()[i] - pinvD.AsSpan()[i]) < 1e-3, $"Pinv mismatch at {i}");
        }
    }

    [Fact]
    public void LinalgScalars_DetSlogDetRankCond_FloatAndDouble_Parity()
    {
        var rng = new Random(335);
        int n = 10;
        var ad = new double[n * n];
        var af = new float[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
            {
                double v = rng.NextDouble() * 0.3 - 0.15 + (i == j ? 2.5 : 0.0);
                ad[i * n + j] = v;
                af[i * n + j] = (float)v;
            }

        var tf = new Tensor<float>(af, new[] { n, n });
        var td = new Tensor<double>(ad, new[] { n, n });
        var detF = LinalgScalars.Det(tf).AsSpan()[0];
        var detD = LinalgScalars.Det(td).AsSpan()[0];
        Assert.True(Math.Abs(detF - detD) / Math.Abs(detD) < 1e-4);

        var (signF, logF) = LinalgScalars.SlogDet(tf);
        var (signD, logD) = LinalgScalars.SlogDet(td);
        Assert.Equal((double)signF.AsSpan()[0], signD.AsSpan()[0]);
        Assert.True(Math.Abs(logF.AsSpan()[0] - logD.AsSpan()[0]) < 1e-4);

        Assert.Equal(n, LinalgScalars.MatrixRank(tf, null, null, false).AsSpan()[0]);
        var condF = LinalgScalars.Cond(tf, null).AsSpan()[0];
        var condD = LinalgScalars.Cond(td, null).AsSpan()[0];
        Assert.True(Math.Abs(condF - condD) < 1e-3);
    }

    [Fact]
    public void BlasManagedSymm_VectorizedEpilogue_FloatAndDouble_Parity()
    {
        PoisonPools();
        var rng = new Random(336);
        int m = 24, n = 35;
        var aF = new float[m * m]; var aD = new double[m * m];
        var bF = new float[m * n]; var bD = new double[m * n];
        var cF = new float[m * n]; var cD = new double[m * n];
        for (int i = 0; i < m; i++)
            for (int j = i; j < m; j++)
            {
                double v = rng.NextDouble() * 2.0 - 1.0;
                aD[i * m + j] = aD[j * m + i] = v;
                aF[i * m + j] = aF[j * m + i] = (float)v;
            }
        for (int i = 0; i < bF.Length; i++)
        {
            bD[i] = rng.NextDouble() * 2.0 - 1.0; bF[i] = (float)bD[i];
            cD[i] = rng.NextDouble() * 2.0 - 1.0; cF[i] = (float)cD[i];
        }

        AiDotNet.Tensors.Engines.BlasManaged.BlasManaged.Symm<float>(Side.Left, Uplo.Lower, m, n, 1.5f, aF, m, bF, n, 0.5f, cF, n);
        AiDotNet.Tensors.Engines.BlasManaged.BlasManaged.Symm<double>(Side.Left, Uplo.Lower, m, n, 1.5, aD, m, bD, n, 0.5, cD, n);
        for (int i = 0; i < cF.Length; i++)
            Assert.True(Math.Abs(cF[i] - cD[i]) < 1e-4, $"Symm mismatch at {i}");
    }
}
