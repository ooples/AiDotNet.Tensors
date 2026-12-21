using System;
using System.Buffers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Groups;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Manifolds;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave30Tests
{
    private static void PoisonPools()
    {
        var f = ArrayPool<float>.Shared.Rent(4096);
        f.AsSpan().Fill(float.NaN);
        ArrayPool<float>.Shared.Return(f);

        var d = ArrayPool<double>.Shared.Rent(4096);
        d.AsSpan().Fill(double.NaN);
        ArrayPool<double>.Shared.Return(d);

        var iArr = ArrayPool<int>.Shared.Rent(1024);
        iArr.AsSpan().Fill(-999999);
        ArrayPool<int>.Shared.Return(iArr);
    }

    [Theory]
    [InlineData(InterpolateMode.Bilinear, false)]
    [InlineData(InterpolateMode.Bilinear, true)]
    [InlineData(InterpolateMode.Nearest, false)]
    public void Interpolate2D_FloatAndDouble_ForwardAndBackward_Parity(InterpolateMode mode, bool alignCorners)
    {
        PoisonPools();
        var rng = new Random(301);
        int n = 2, c = 3, h = 8, w = 10, oh = 15, ow = 19;
        var xfData = new float[n * c * h * w];
        var xdData = new double[n * c * h * w];
        var gfData = new float[n * c * oh * ow];
        var gdData = new double[n * c * oh * ow];
        for (int i = 0; i < xfData.Length; i++)
        {
            double v = rng.NextDouble() * 2.0 - 1.0;
            xfData[i] = (float)v;
            xdData[i] = v;
        }
        for (int i = 0; i < gfData.Length; i++)
        {
            double v = rng.NextDouble() * 2.0 - 1.0;
            gfData[i] = (float)v;
            gdData[i] = v;
        }

        var xf = new Tensor<float>(xfData, new[] { n, c, h, w });
        var xd = new Tensor<double>(xdData, new[] { n, c, h, w });
        var of = new Tensor<float>(new[] { n, c, oh, ow });
        var od = new Tensor<double>(new[] { n, c, oh, ow });

        Assert.True(InterpolateKernels.TryForward(xf, of, mode, alignCorners));
        Assert.True(InterpolateKernels.TryForward(xd, od, mode, alignCorners));

        var ofSpan = of.AsSpan();
        var odSpan = od.AsSpan();
        for (int i = 0; i < ofSpan.Length; i++)
        {
            Assert.False(float.IsNaN(ofSpan[i]));
            Assert.False(double.IsNaN(odSpan[i]));
            Assert.True(Math.Abs(ofSpan[i] - odSpan[i]) < 1e-5, $"Forward mismatch at {i}: {ofSpan[i]} vs {odSpan[i]}");
        }

        var gf = new Tensor<float>(gfData, new[] { n, c, oh, ow });
        var gd = new Tensor<double>(gdData, new[] { n, c, oh, ow });

        var dxf = InterpolateKernels.TryBackward(gf, xf, mode, alignCorners);
        var dxd = InterpolateKernels.TryBackward(gd, xd, mode, alignCorners);
        Assert.NotNull(dxf);
        Assert.NotNull(dxd);
        if (dxf is null || dxd is null) return;

        var dxfSpan = dxf.AsSpan();
        var dxdSpan = dxd.AsSpan();
        for (int i = 0; i < dxfSpan.Length; i++)
        {
            Assert.False(float.IsNaN(dxfSpan[i]));
            Assert.False(double.IsNaN(dxdSpan[i]));
            Assert.True(Math.Abs(dxfSpan[i] - dxdSpan[i]) < 1e-4, $"Backward mismatch at {i}: {dxfSpan[i]} vs {dxdSpan[i]}");
        }
    }

    [Fact]
    public void PoincareBallManifold_FloatAndDouble_IdentitiesAndParity()
    {
        PoisonPools();
        var mf = new PoincareBallManifold<float>(1.0f);
        var md = new PoincareBallManifold<double>(1.0);
        int dim = 16;
        var rng = new Random(302);
        var xf = new float[dim];
        var yf = new float[dim];
        var vf = new float[dim];
        var xd = new double[dim];
        var yd = new double[dim];
        var vd = new double[dim];
        for (int i = 0; i < dim; i++)
        {
            xd[i] = (rng.NextDouble() * 2.0 - 1.0) * 0.12;
            yd[i] = (rng.NextDouble() * 2.0 - 1.0) * 0.12;
            vd[i] = (rng.NextDouble() * 2.0 - 1.0) * 0.10;
            xf[i] = (float)xd[i];
            yf[i] = (float)yd[i];
            vf[i] = (float)vd[i];
        }

        var vxf = new Vector<float>(xf);
        var vyf = new Vector<float>(yf);
        var vvf = new Vector<float>(vf);
        var vxd = new Vector<double>(xd);
        var vyd = new Vector<double>(yd);
        var vvd = new Vector<double>(vd);

        var addF = mf.MobiusAdd(vxf, vyf);
        var addD = md.MobiusAdd(vxd, vyd);
        var expF = mf.ExpMap(vvf, vxf);
        var expD = md.ExpMap(vvd, vxd);
        var logF = mf.LogMap(expF, vxf);
        var logD = md.LogMap(expD, vxd);
        var ptF = mf.ParallelTransport(vvf, vxf, vyf);
        var ptD = md.ParallelTransport(vvd, vxd, vyd);
        float distF = mf.Distance(vxf, vyf);
        double distD = md.Distance(vxd, vyd);

        Assert.True(Math.Abs(distF - distD) < 1e-4, $"Distance mismatch: {distF} vs {distD}");
        for (int i = 0; i < dim; i++)
        {
            Assert.True(Math.Abs(addF[i] - addD[i]) < 1e-5);
            Assert.True(Math.Abs(expF[i] - expD[i]) < 1e-5);
            Assert.True(Math.Abs(logF[i] - vvf[i]) < 1e-4);
            Assert.True(Math.Abs(logD[i] - vvd[i]) < 1e-10);
            Assert.True(Math.Abs(ptF[i] - ptD[i]) < 1e-4);
        }
    }

    [Fact]
    public void HyperboloidManifold_FloatAndDouble_IdentitiesAndParity()
    {
        PoisonPools();
        var mf = new HyperboloidManifold<float>(1.0f);
        var md = new HyperboloidManifold<double>(1.0);
        int dim = 17; // 1 time + 16 spatial
        var rng = new Random(303);
        var xd = new double[dim];
        var yd = new double[dim];
        var vd = new double[dim];
        double sx = 0, sy = 0;
        for (int i = 1; i < dim; i++)
        {
            xd[i] = (rng.NextDouble() * 2.0 - 1.0) * 0.25;
            yd[i] = (rng.NextDouble() * 2.0 - 1.0) * 0.25;
            vd[i] = (rng.NextDouble() * 2.0 - 1.0) * 0.15;
            sx += xd[i] * xd[i];
            sy += yd[i] * yd[i];
        }
        xd[0] = Math.Sqrt(1.0 + sx);
        yd[0] = Math.Sqrt(1.0 + sy);
        // Make vd tangent at xd: -xd[0]*vd[0] + sum_{i>=1} xd[i]*vd[i] = 0
        double dotSp = 0;
        for (int i = 1; i < dim; i++) dotSp += xd[i] * vd[i];
        vd[0] = dotSp / xd[0];

        var xf = new float[dim];
        var yf = new float[dim];
        var vf = new float[dim];
        for (int i = 0; i < dim; i++) { xf[i] = (float)xd[i]; yf[i] = (float)yd[i]; vf[i] = (float)vd[i]; }

        var vxf = new Vector<float>(xf);
        var vyf = new Vector<float>(yf);
        var vvf = new Vector<float>(vf);
        var vxd = new Vector<double>(xd);
        var vyd = new Vector<double>(yd);
        var vvd = new Vector<double>(vd);

        var expF = mf.ExpMap(vvf, vxf);
        var expD = md.ExpMap(vvd, vxd);
        var logF = mf.LogMap(expF, vxf);
        var logD = md.LogMap(expD, vxd);
        var ptF = mf.ParallelTransport(vvf, vxf, vyf);
        var ptD = md.ParallelTransport(vvd, vxd, vyd);
        float distF = mf.Distance(vxf, vyf);
        double distD = md.Distance(vxd, vyd);

        Assert.True(Math.Abs(distF - distD) < 1e-4, $"Distance mismatch: {distF} vs {distD}");
        for (int i = 0; i < dim; i++)
        {
            Assert.True(Math.Abs(expF[i] - expD[i]) < 1e-5);
            Assert.True(Math.Abs(logF[i] - vvf[i]) < 1e-4);
            Assert.True(Math.Abs(logD[i] - vvd[i]) < 1e-10);
            Assert.True(Math.Abs(ptF[i] - ptD[i]) < 1e-4);
        }
    }

    [Fact]
    public void Su2Group_FloatAndDouble_ExpLogAdjoint_Parity()
    {
        var gf = new Su2Group<float>();
        var gd = new Su2Group<double>();

        var tf = new Vector<float>(new[] { 0.3f, -0.5f, 0.7f });
        var td = new Vector<double>(new[] { 0.3, -0.5, 0.7 });

        var qf = gf.Exp(tf);
        var qd = gd.Exp(td);
        Assert.True(Math.Abs(qf.W - qd.W) < 1e-6);
        Assert.True(Math.Abs(qf.X - qd.X) < 1e-6);
        Assert.True(Math.Abs(qf.Y - qd.Y) < 1e-6);
        Assert.True(Math.Abs(qf.Z - qd.Z) < 1e-6);

        var logf = gf.Log(qf);
        var logd = gd.Log(qd);
        for (int i = 0; i < 3; i++)
        {
            Assert.True(Math.Abs(logf[i] - tf[i]) < 1e-5);
            Assert.True(Math.Abs(logd[i] - td[i]) < 1e-12);
        }

        var adjF = gf.Adjoint(qf);
        var adjD = gd.Adjoint(qd);
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                Assert.True(Math.Abs(adjF[r, c] - adjD[r, c]) < 1e-5);

        // Near-zero tangent branch
        var tinyF = gf.Exp(new Vector<float>(new[] { 1e-10f, -2e-10f, 3e-10f }));
        var tinyLogF = gf.Log(tinyF);
        Assert.Equal(0f, tinyLogF[0]);
    }

    [Fact]
    public void FusedActivationBackwardMath_FloatAndDouble_ForwardBackward_Parity()
    {
        PoisonPools();
        var rng = new Random(305);
        int rows = 16, cols = 32;
        var xfArr = new float[rows * cols];
        var gfArr = new float[rows * cols];
        var xdArr = new double[rows * cols];
        var gdArr = new double[rows * cols];
        for (int i = 0; i < xfArr.Length; i++)
        {
            double x = rng.NextDouble() * 4.0 - 2.0;
            double g = rng.NextDouble() * 2.0 - 1.0;
            xfArr[i] = (float)x;
            gfArr[i] = (float)g;
            xdArr[i] = x;
            gdArr[i] = g;
        }
        var xf = new Tensor<float>(xfArr, new[] { rows, cols });
        var gf = new Tensor<float>(gfArr, new[] { rows, cols });
        var xd = new Tensor<double>(xdArr, new[] { rows, cols });
        var gd = new Tensor<double>(gdArr, new[] { rows, cols });

        AssertClose(FusedActivationBackwardMath.Negate(xf), FusedActivationBackwardMath.Negate(xd), 1e-6);
        AssertClose(FusedActivationBackwardMath.LogSoftmaxForward(xf, false), FusedActivationBackwardMath.LogSoftmaxForward(xd, false), 1e-5);
        AssertClose(FusedActivationBackwardMath.LogSoftmaxForward(xf, true), FusedActivationBackwardMath.LogSoftmaxForward(xd, true), 1e-5);
        AssertClose(FusedActivationBackwardMath.LogSoftmaxBackward(gf, xf, false), FusedActivationBackwardMath.LogSoftmaxBackward(gd, xd, false), 1e-4);
        AssertClose(FusedActivationBackwardMath.LogSoftmaxBackward(gf, xf, true), FusedActivationBackwardMath.LogSoftmaxBackward(gd, xd, true), 1e-4);
        AssertClose(FusedActivationBackwardMath.TaylorSoftmaxForward(xf), FusedActivationBackwardMath.TaylorSoftmaxForward(xd), 1e-5);
        AssertClose(FusedActivationBackwardMath.TaylorSoftmaxBackward(gf, xf), FusedActivationBackwardMath.TaylorSoftmaxBackward(gd, xd), 1e-4);
        AssertClose(FusedActivationBackwardMath.SphericalSoftmaxForward(xf), FusedActivationBackwardMath.SphericalSoftmaxForward(xd), 1e-5);
        AssertClose(FusedActivationBackwardMath.SphericalSoftmaxBackward(gf, xf), FusedActivationBackwardMath.SphericalSoftmaxBackward(gd, xd), 1e-4);
        AssertClose(FusedActivationBackwardMath.SquashForward(xf), FusedActivationBackwardMath.SquashForward(xd), 1e-5);
        AssertClose(FusedActivationBackwardMath.SquashBackward(gf, xf), FusedActivationBackwardMath.SquashBackward(gd, xd), 1e-4);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void FlashAttention_FloatAndDouble_PooledScratch_ForwardAndBackward_Parity(bool isCausal)
    {
        PoisonPools();
        var rng = new Random(306);
        int b = 2, h = 2, s = 48, d = 16;
        int n = b * h * s * d;
        var qfArr = new float[n]; var kfArr = new float[n]; var vfArr = new float[n]; var dofArr = new float[n];
        var qdArr = new double[n]; var kdArr = new double[n]; var vdArr = new double[n]; var dodArr = new double[n];
        for (int i = 0; i < n; i++)
        {
            qdArr[i] = (rng.NextDouble() * 2.0 - 1.0) * 0.5;
            kdArr[i] = (rng.NextDouble() * 2.0 - 1.0) * 0.5;
            vdArr[i] = (rng.NextDouble() * 2.0 - 1.0) * 0.5;
            dodArr[i] = (rng.NextDouble() * 2.0 - 1.0) * 0.5;
            qfArr[i] = (float)qdArr[i];
            kfArr[i] = (float)kdArr[i];
            vfArr[i] = (float)vdArr[i];
            dofArr[i] = (float)dodArr[i];
        }

        var shape = new[] { b, h, s, d };
        var qf = new Tensor<float>(qfArr, shape);
        var kf = new Tensor<float>(kfArr, shape);
        var vf = new Tensor<float>(vfArr, shape);
        var dof = new Tensor<float>(dofArr, shape);

        var qd = new Tensor<double>(qdArr, shape);
        var kd = new Tensor<double>(kdArr, shape);
        var vd = new Tensor<double>(vdArr, shape);
        var dod = new Tensor<double>(dodArr, shape);

        var (of, lsef) = FlashAttention<float>.Forward(qf, kf, vf, blockSizeQ: 16, blockSizeKV: 16, isCausal: isCausal);
        var (od, lsed) = FlashAttention<double>.Forward(qd, kd, vd, blockSizeQ: 16, blockSizeKV: 16, isCausal: isCausal);

        AssertClose(of, od, 1e-4);
        AssertClose(lsef, lsed, 1e-4);

        var (dqf, dkf, dvf) = FlashAttention<float>.Backward(dof, qf, kf, vf, of, lsef, blockSizeQ: 16, blockSizeKV: 16, isCausal: isCausal);
        var (dqd, dkd, dvd) = FlashAttention<double>.Backward(dod, qd, kd, vd, od, lsed, blockSizeQ: 16, blockSizeKV: 16, isCausal: isCausal);

        AssertClose(dqf, dqd, 1e-3);
        AssertClose(dkf, dkd, 1e-3);
        AssertClose(dvf, dvd, 1e-3);
    }

    private static void AssertClose(Tensor<float> actual, Tensor<double> expected, double tol)
    {
        var a = actual.AsSpan();
        var e = expected.AsSpan();
        Assert.Equal(e.Length, a.Length);
        for (int i = 0; i < a.Length; i++)
        {
            Assert.False(float.IsNaN(a[i]), $"NaN in float tensor at {i}");
            Assert.False(double.IsNaN(e[i]), $"NaN in double tensor at {i}");
            Assert.True(Math.Abs(a[i] - e[i]) < tol, $"Mismatch at {i}: float={a[i]} vs double={e[i]} (tol={tol})");
        }
    }
}
