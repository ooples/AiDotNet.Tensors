#if NETCOREAPP

using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Tests.Engines.OpParity;

public static partial class OpParityRegistry
{
    // Cases for IEngine ops that had none: AbcScanForward, CausalConv1dStep, ForwardSplatBackwardFlow, MultiHeadAttentionCore, TensorAdaptiveAvgPool1D, TensorAddbmm, TensorAddr, TensorAmin, TensorAsin, TensorAtanh, TensorBesselJ0, TensorBilinear, TensorBitwiseNot, TensorBlackmanWindow, TensorChannelShuffle, TensorChebyshevPolynomialW, TensorConvolution, TensorDeg2Rad, TensorEmptyLike, TensorExp2, TensorFloorDivide, TensorFullLike, TensorGridSample3D, TensorHardtanh, TensorIgamma, TensorIsReal, TensorLegendrePolynomialP, TensorLog1p, TensorLogSigmoid, TensorModifiedBesselI0, TensorMsort, TensorNanQuantile, TensorNormExceptDim, TensorPixelUnshuffle, TensorRad2Deg, TensorRandnLike, TensorRnnCell, TensorScaledModifiedBesselK0, TensorShiftedChebyshevPolynomialU, TensorSinc, TensorSoftsign, TensorTrapezoid, TensorTrunc, TensorViewAs.
    private static IEnumerable<OpCase> CoverageBatchA()
    {
        var s = new[] { 4, 16 };

        // Unary elementwise math, each on inputs inside its domain.
        var unit = OpInput.Rand(9100, s, -0.95, 0.95);
        yield return U("TensorAsin", "arithmetic", (e, t) => e.TensorAsin(t), (e, t) => e.TensorAsin(t), ParityTol.Ulp(64, 1e-6), unit);
        yield return U("TensorAtanh", "arithmetic", (e, t) => e.TensorAtanh(t), (e, t) => e.TensorAtanh(t), ParityTol.Ulp(64, 1e-6), unit);
        var wide = OpInput.Rand(9101, s, -4.0, 4.0);
        yield return U("TensorExp2", "arithmetic", (e, t) => e.TensorExp2(t), (e, t) => e.TensorExp2(t), ParityTol.Ulp(64, 1e-6), wide);
        yield return U("TensorTrunc", "arithmetic", (e, t) => e.TensorTrunc(t), (e, t) => e.TensorTrunc(t), ParityTol.Exact, wide);
        yield return U("TensorDeg2Rad", "arithmetic", (e, t) => e.TensorDeg2Rad(t), (e, t) => e.TensorDeg2Rad(t), ParityTol.Ulp(4, 1e-6),
            OpInput.Rand(9102, s, -360.0, 360.0));
        yield return U("TensorRad2Deg", "arithmetic", (e, t) => e.TensorRad2Deg(t), (e, t) => e.TensorRad2Deg(t), ParityTol.Ulp(4, 1e-5), wide);
        yield return U("TensorLog1p", "arithmetic", (e, t) => e.TensorLog1p(t), (e, t) => e.TensorLog1p(t), ParityTol.Ulp(64, 1e-6),
            OpInput.Rand(9103, s, -0.9, 4.0));
        yield return U("TensorSinc", "special", (e, t) => e.TensorSinc(t), (e, t) => e.TensorSinc(t), ParityTol.Ulp(64, 1e-6), wide);
        yield return U("TensorBesselJ0", "special", (e, t) => e.TensorBesselJ0(t), (e, t) => e.TensorBesselJ0(t), ParityTol.Ulp(256, 1e-5),
            OpInput.Rand(9104, s, -10.0, 10.0));
        yield return U("TensorModifiedBesselI0", "special", (e, t) => e.TensorModifiedBesselI0(t), (e, t) => e.TensorModifiedBesselI0(t),
            ParityTol.Ulp(256, 1e-5), OpInput.Rand(9105, s, -5.0, 5.0));
        yield return U("TensorScaledModifiedBesselK0", "special", (e, t) => e.TensorScaledModifiedBesselK0(t),
            (e, t) => e.TensorScaledModifiedBesselK0(t), ParityTol.Ulp(256, 1e-5), OpInput.RandPositive(9106, s, 0.1, 8.0));
        var act = OpInput.Rand(9107, s, -6.0, 6.0);
        yield return U("TensorLogSigmoid", "activation", (e, t) => e.TensorLogSigmoid(t), (e, t) => e.TensorLogSigmoid(t), ParityTol.Ulp(64, 1e-6), act);
        yield return U("TensorSoftsign", "activation", (e, t) => e.TensorSoftsign(t), (e, t) => e.TensorSoftsign(t), ParityTol.Ulp(8, 1e-6), act);
        var clip = OpInput.Rand(9108, s, -2.0, 2.0);
        yield return new OpCase("TensorHardtanh[4,16;-0.5,0.75]", "activation",
            e => e.TensorHardtanh(clip.F(), -0.5, 0.75), e => e.TensorHardtanh(clip.D(), -0.5, 0.75),
            ParityTol.Exact, opMethod: "TensorHardtanh");

        // Binary elementwise.
        var num = OpInput.Rand(9109, s, -8.0, 8.0);
        var den = OpInput.Rand(9110, s, 0.5, 3.0);
        yield return B("TensorFloorDivide", "arithmetic", (e, u, v) => e.TensorFloorDivide(u, v), (e, u, v) => e.TensorFloorDivide(u, v),
            ParityTol.Exact, num, den);
        // P(a, x) is differentiable in x only (as PyTorch), so the shape a is a plain constant tensor rather than a
        // registry input: the tape audit then checks d/dx without demanding a gradient the op defines for no one.
        var shapeData = OpInput.RandPositive(9111, s, 0.5, 4.0).D().ToArray();
        Tensor<float> ShapeF() => new Tensor<float>(shapeData.Select(v => (float)v).ToArray(), (int[])s.Clone());
        Tensor<double> ShapeD() => new Tensor<double>((double[])shapeData.Clone(), (int[])s.Clone());
        var at = OpInput.RandPositive(9112, s, 0.1, 6.0);
        yield return new OpCase("TensorIgamma[4,16]", "special",
            e => e.TensorIgamma(ShapeF(), at.F()), e => e.TensorIgamma(ShapeD(), at.D()),
            ParityTol.Ulp(256, 1e-5), opMethod: "TensorIgamma");

        // Orthogonal polynomials: x in the polynomial's natural interval, integer degrees 0..7 held fixed.
        var degrees = OpInput.FixedFrom(Enumerable.Range(0, 64).Select(i => (double)(i % 8)).ToArray(), s);
        var sym = OpInput.Rand(9113, s, -1.0, 1.0);
        yield return new OpCase("TensorChebyshevPolynomialW[4,16;n0..7]", "special",
            e => e.TensorChebyshevPolynomialW(sym.F(), degrees.F()), e => e.TensorChebyshevPolynomialW(sym.D(), degrees.D()),
            ParityTol.Ulp(256, 1e-5), opMethod: "TensorChebyshevPolynomialW");
        yield return new OpCase("TensorLegendrePolynomialP[4,16;n0..7]", "special",
            e => e.TensorLegendrePolynomialP(sym.F(), degrees.F()), e => e.TensorLegendrePolynomialP(sym.D(), degrees.D()),
            ParityTol.Ulp(256, 1e-5), opMethod: "TensorLegendrePolynomialP");
        var half = OpInput.Rand(9114, s, 0.0, 1.0);
        yield return new OpCase("TensorShiftedChebyshevPolynomialU[4,16;n0..7]", "special",
            e => e.TensorShiftedChebyshevPolynomialU(half.F(), degrees.F()), e => e.TensorShiftedChebyshevPolynomialU(half.D(), degrees.D()),
            ParityTol.Ulp(256, 1e-5), opMethod: "TensorShiftedChebyshevPolynomialU");

        // Integer-only: ~x of x in [-16, -1] lands in [0, 15], projected through the index table.
        int[] notInput = Enumerable.Range(0, 24).Select(i => -1 - (i * 7) % 16).ToArray();
        yield return new OpCase("TensorBitwiseNot[int;4,6]", "bitwise",
            e => ProjectIndices(e, e.TensorBitwiseNot(new Tensor<int>((int[])notInput.Clone(), new[] { 4, 6 })), 16),
            e => ProjectIndicesDouble(e, e.TensorBitwiseNot(new Tensor<int>((int[])notInput.Clone(), new[] { 4, 6 })), 16),
            ParityTol.Exact, opMethod: "TensorBitwiseNot", gpuMinimumKernelLaunches: 2,
            graphCaptureExpectation: GraphCaptureExpectation.MixedElementTypes);

        // Creation and shape-only ops.
        var like = OpInput.Rand(9115, new[] { 3, 5 });
        yield return new OpCase("TensorFullLike[3,5;2.5]", "creation",
            e => e.TensorFullLike(like.F(), 2.5f), e => e.TensorFullLike(like.D(), 2.5),
            ParityTol.Exact, opMethod: "TensorFullLike", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorEmptyLike[3,5]", "creation",
            e => e.TensorEmptyLike(like.F()), e => e.TensorEmptyLike(like.D()),
            ParityTol.Exact, opMethod: "TensorEmptyLike", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorIsReal[3,5]", "predicate",
            e => e.TensorIsReal(like.F()), e => e.TensorIsReal(like.D()),
            ParityTol.Exact, opMethod: "TensorIsReal", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorBlackmanWindow[16;periodic]", "creation",
            e => e.TensorBlackmanWindow<float>(16), e => e.TensorBlackmanWindow<double>(16),
            ParityTol.Ulp(16, 1e-6), opMethod: "TensorBlackmanWindow", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorBlackmanWindow[16;symmetric]", "creation",
            e => e.TensorBlackmanWindow<float>(16, false), e => e.TensorBlackmanWindow<double>(16, false),
            ParityTol.Ulp(16, 1e-6), opMethod: "TensorBlackmanWindow", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        // The draws differ by engine, so the case checks the contract every draw meets: the input's shape and
        // finite standard-normal values (|z| < 8 fails with probability ~1e-15 per element).
        yield return new OpCase("TensorRandnLike[3,5;seeded;bounded]", "random",
            e => ValidateBoundedNormal(e, e.TensorRandnLike(like.F(), 17)),
            e => ValidateBoundedNormal(e, e.TensorRandnLike(like.D(), 17)),
            ParityTol.Exact, opMethod: "TensorRandnLike", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);
        var viewSrc = OpInput.Rand(9116, new[] { 4, 6 });
        // The other tensor is read for its shape only, so it is a plain tensor rather than a registry input the graph
        // probe would expect the plan to read.
        yield return new OpCase("TensorViewAs[4,6->2,12]", "shape",
            e => e.TensorViewAs(viewSrc.F(), new Tensor<float>(new[] { 2, 12 })),
            e => e.TensorViewAs(viewSrc.D(), new Tensor<double>(new[] { 2, 12 })),
            ParityTol.Exact, opMethod: "TensorViewAs") { GpuProbeExpectation = GpuProbeExpectation.MetadataOnly };
        var img = OpInput.Rand(9118, new[] { 2, 6, 4, 4 });
        yield return new OpCase("TensorChannelShuffle[2,6,4,4;g3]", "shape",
            e => e.TensorChannelShuffle(img.F(), 3), e => e.TensorChannelShuffle(img.D(), 3),
            ParityTol.Exact, opMethod: "TensorChannelShuffle");
        yield return new OpCase("TensorPixelUnshuffle[2,6,4,4;r2]", "shape",
            e => e.TensorPixelUnshuffle(img.F(), 2), e => e.TensorPixelUnshuffle(img.D(), 2),
            ParityTol.Exact, opMethod: "TensorPixelUnshuffle");

        // Reductions.
        var red = OpInput.Rand(9119, new[] { 3, 4, 5 }, -3.0, 3.0);
        yield return new OpCase("TensorAmin[3,4,5;ax1]", "reduction",
            e => e.TensorAmin(red.F(), new[] { 1 }), e => e.TensorAmin(red.D(), new[] { 1 }),
            ParityTol.Exact, opMethod: "TensorAmin");
        yield return new OpCase("TensorAmin[3,4,5;ax0,2;keep]", "reduction",
            e => e.TensorAmin(red.F(), new[] { 0, 2 }, true), e => e.TensorAmin(red.D(), new[] { 0, 2 }, true),
            ParityTol.Exact, opMethod: "TensorAmin");
        yield return new OpCase("TensorMsort[3,4,5]", "reduction",
            e => e.TensorMsort(red.F()), e => e.TensorMsort(red.D()), ParityTol.Exact, opMethod: "TensorMsort", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);
        yield return new OpCase("TensorNormExceptDim[3,4,5;p2;d0]", "reduction",
            e => e.TensorNormExceptDim(red.F()), e => e.TensorNormExceptDim(red.D()),
            ParityTol.Accum(1e-5), opMethod: "TensorNormExceptDim");
        yield return new OpCase("TensorNormExceptDim[3,4,5;p3;d1]", "reduction",
            e => e.TensorNormExceptDim(red.F(), 3, 1), e => e.TensorNormExceptDim(red.D(), 3, 1),
            ParityTol.Accum(1e-5), opMethod: "TensorNormExceptDim");
        var trap = OpInput.Rand(9120, new[] { 4, 9 }, -2.0, 2.0);
        yield return new OpCase("TensorTrapezoid[4,9;dx0.5]", "reduction",
            e => e.TensorTrapezoid(trap.F(), 0.5), e => e.TensorTrapezoid(trap.D(), 0.5),
            ParityTol.Accum(1e-5), opMethod: "TensorTrapezoid");
        yield return new OpCase("TensorTrapezoid[4,9;dim0]", "reduction",
            e => e.TensorTrapezoid(trap.F(), 1, 0), e => e.TensorTrapezoid(trap.D(), 1, 0),
            ParityTol.Accum(1e-5), opMethod: "TensorTrapezoid");
        var nanData = Enumerable.Range(0, 32).Select(i => i % 5 == 3 ? double.NaN : ((i * 37) % 23) / 4.0 - 2.5).ToArray();
        var nanIn = OpInput.From(nanData, new[] { 4, 8 });
        yield return new OpCase("TensorNanQuantile[4,8;q0.3;ax1]", "reduction",
            e => e.TensorNanQuantile(nanIn.F(), 0.3, 1), e => e.TensorNanQuantile(nanIn.D(), 0.3, 1),
            ParityTol.Accum(1e-5), opMethod: "TensorNanQuantile", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);
        yield return new OpCase("TensorNanQuantile[4,8;q0.75;all]", "reduction",
            e => e.TensorNanQuantile(nanIn.F(), 0.75), e => e.TensorNanQuantile(nanIn.D(), 0.75),
            ParityTol.Accum(1e-5), opMethod: "TensorNanQuantile", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);

        // Pooling and linear algebra.
        var seq = OpInput.Rand(9121, new[] { 2, 3, 10 });
        yield return new OpCase("TensorAdaptiveAvgPool1D[2,3,10->4]", "pool",
            e => e.TensorAdaptiveAvgPool1D(seq.F(), 4), e => e.TensorAdaptiveAvgPool1D(seq.D(), 4),
            ParityTol.Accum(1e-5), opMethod: "TensorAdaptiveAvgPool1D", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);
        var addbmmIn = OpInput.Rand(9122, new[] { 3, 5 });
        var b1 = OpInput.Rand(9123, new[] { 4, 3, 6 });
        var b2 = OpInput.Rand(9124, new[] { 4, 6, 5 });
        yield return new OpCase("TensorAddbmm[3,5;4x3,6x6,5;b0.5,a1.5]", "matmul",
            e => e.TensorAddbmm(addbmmIn.F(), b1.F(), b2.F(), 0.5, 1.5), e => e.TensorAddbmm(addbmmIn.D(), b1.D(), b2.D(), 0.5, 1.5),
            ParityTol.Accum(1e-4), opMethod: "TensorAddbmm");
        var v1 = OpInput.Rand(9125, new[] { 3 });
        var v2 = OpInput.Rand(9126, new[] { 5 });
        yield return new OpCase("TensorAddr[3,5;b0.5,a2]", "matmul",
            e => e.TensorAddr(addbmmIn.F(), v1.F(), v2.F(), 0.5, 2), e => e.TensorAddr(addbmmIn.D(), v1.D(), v2.D(), 0.5, 2),
            ParityTol.Ulp(8, 1e-6), opMethod: "TensorAddr");
        var bx1 = OpInput.Rand(9127, new[] { 4, 3 });
        var bx2 = OpInput.Rand(9128, new[] { 4, 5 });
        var bw = OpInput.Rand(9129, new[] { 2, 3, 5 });
        var bb = OpInput.Rand(9130, new[] { 2 });
        yield return new OpCase("TensorBilinear[4,3x4,5->2]", "linear",
            e => e.TensorBilinear(bx1.F(), bx2.F(), bw.F(), bb.F()), e => e.TensorBilinear(bx1.D(), bx2.D(), bw.D(), bb.D()),
            ParityTol.Accum(1e-4), opMethod: "TensorBilinear");
        yield return new OpCase("TensorBilinear[4,3x4,5->2;nobias]", "linear",
            e => e.TensorBilinear(bx1.F(), bx2.F(), bw.F()), e => e.TensorBilinear(bx1.D(), bx2.D(), bw.D()),
            ParityTol.Accum(1e-4), opMethod: "TensorBilinear");

        // Convolution and sampling.
        var convIn = OpInput.Rand(9131, new[] { 1, 2, 6, 6 });
        var convW = OpInput.Rand(9132, new[] { 4, 2, 3, 3 });
        var convB = OpInput.Rand(9133, new[] { 4 });
        yield return new OpCase("TensorConvolution[1,2,6,6;k4,2,3,3;p1]", "conv",
            e => e.TensorConvolution(convIn.F(), convW.F(), convB.F(), new[] { 1, 1 }, new[] { 1, 1 }, new[] { 1, 1 }),
            e => e.TensorConvolution(convIn.D(), convW.D(), convB.D(), new[] { 1, 1 }, new[] { 1, 1 }, new[] { 1, 1 }),
            ParityTol.Accum(1e-4), opMethod: "TensorConvolution");
        var convTW = OpInput.Rand(9134, new[] { 2, 3, 3, 3 });
        yield return new OpCase("TensorConvolution[1,2,6,6;transposed;s2]", "conv",
            e => e.TensorConvolution(convIn.F(), convTW.F(), null, new[] { 2, 2 }, new[] { 1, 1 }, new[] { 1, 1 }, true, new[] { 1, 1 }),
            e => e.TensorConvolution(convIn.D(), convTW.D(), null, new[] { 2, 2 }, new[] { 1, 1 }, new[] { 1, 1 }, true, new[] { 1, 1 }),
            ParityTol.Accum(1e-4), opMethod: "TensorConvolution", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);
        var vol = OpInput.Rand(9135, new[] { 1, 2, 3, 4, 5 });
        var grid3 = OpInput.Rand(9136, new[] { 1, 2, 3, 3, 3 }, -1.1, 1.1);
        yield return new OpCase("TensorGridSample3D[1,2,3,4,5;bilinear;zeros]", "sampling",
            e => e.TensorGridSample3D(vol.F(), grid3.F()), e => e.TensorGridSample3D(vol.D(), grid3.D()),
            ParityTol.Accum(1e-4), opMethod: "TensorGridSample3D", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);
        yield return new OpCase("TensorGridSample3D[1,2,3,4,5;bilinear;border;align]", "sampling",
            e => e.TensorGridSample3D(vol.F(), grid3.F(), GridSampleMode.Bilinear, GridSamplePadding.Border, true),
            e => e.TensorGridSample3D(vol.D(), grid3.D(), GridSampleMode.Bilinear, GridSamplePadding.Border, true),
            ParityTol.Accum(1e-4), opMethod: "TensorGridSample3D", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);

        // Recurrent cells, scans and attention.
        var rx = OpInput.Rand(9137, new[] { 3, 5 });
        var rh = OpInput.Rand(9138, new[] { 3, 4 });
        var rwi = OpInput.Rand(9139, new[] { 4, 5 }, -0.5, 0.5);
        var rwh = OpInput.Rand(9140, new[] { 4, 4 }, -0.5, 0.5);
        var rbi = OpInput.Rand(9141, new[] { 4 }, -0.2, 0.2);
        var rbh = OpInput.Rand(9142, new[] { 4 }, -0.2, 0.2);
        yield return new OpCase("TensorRnnCell[3,5->4;tanh]", "recurrent",
            e => e.TensorRnnCell(rx.F(), rh.F(), rwi.F(), rwh.F(), rbi.F(), rbh.F()),
            e => e.TensorRnnCell(rx.D(), rh.D(), rwi.D(), rwh.D(), rbi.D(), rbh.D()),
            ParityTol.Accum(1e-4), opMethod: "TensorRnnCell");
        yield return new OpCase("TensorRnnCell[3,5->4;relu;nobias]", "recurrent",
            e => e.TensorRnnCell(rx.F(), rh.F(), rwi.F(), rwh.F(), null, null, AiDotNet.Tensors.Engines.DevicePrimitives.RnnCellType.RnnRelu),
            e => e.TensorRnnCell(rx.D(), rh.D(), rwi.D(), rwh.D(), null, null, AiDotNet.Tensors.Engines.DevicePrimitives.RnnCellType.RnnRelu),
            ParityTol.Accum(1e-4), opMethod: "TensorRnnCell");

        const int AbcHeads = 2;
        var aq = OpInput.Rand(9143, new[] { 2, 4, 6 });
        var ak = OpInput.Rand(9144, new[] { 2, 4, 6 });
        var av = OpInput.Rand(9145, new[] { 2, 4, 6 });
        var af = OpInput.Rand(9146, new[] { 2, 4, AbcHeads }, 0.1, 0.9);
        var aslots = OpInput.Rand(9147, new[] { AbcHeads, 3, 3 });
        yield return new OpCase("AbcScanForward[2,4,6;h2;s3]", "scan",
            e => e.AbcScanForward(aq.F(), ak.F(), av.F(), af.F(), aslots.F(), AbcHeads),
            e => e.AbcScanForward(aq.D(), ak.D(), av.D(), af.D(), aslots.D(), AbcHeads),
            ParityTol.Accum(1e-3), opMethod: "AbcScanForward");

        var mq = OpInput.Rand(9148, new[] { 2, 4, 8 });
        var mk = OpInput.Rand(9149, new[] { 2, 5, 8 });
        var mv = OpInput.Rand(9150, new[] { 2, 5, 6 });
        yield return new OpCase("MultiHeadAttentionCore[2,4x5,8;h2]", "attention",
            e => e.MultiHeadAttentionCore(mq.F(), mk.F(), mv.F(), 2),
            e => e.MultiHeadAttentionCore(mq.D(), mk.D(), mv.D(), 2),
            ParityTol.Accum(1e-4), opMethod: "MultiHeadAttentionCore");
        yield return new OpCase("MultiHeadAttentionCore[2,4x5,8;h2;causal;s0.3]", "attention",
            e => e.MultiHeadAttentionCore(mq.F(), mk.F(), mv.F(), 2, 0.3, true),
            e => e.MultiHeadAttentionCore(mq.D(), mk.D(), mv.D(), 2, 0.3, true),
            ParityTol.Accum(1e-4), opMethod: "MultiHeadAttentionCore");

        // Causal depthwise conv decode step, K = 3: history [2, batch 2, channels 3] is shifted in place, so the
        // two-step case reads the first step's write through the second step's output. The op is forward-only: the
        // first step's input reaches that output only through the in-place history, which carries no gradient, so it
        // is a plain constant tensor rather than a registry input the tape audit would expect a gradient for.
        var hist = OpInput.Rand(9151, new[] { 2, 2, 3 });
        var cx1 = OpInput.Rand(9152, new[] { 2, 3 });
        var warmData = cx1.D().ToArray();
        Tensor<float> WarmF() => new Tensor<float>(warmData.Select(v => (float)v).ToArray(), new[] { 2, 3 });
        Tensor<double> WarmD() => new Tensor<double>((double[])warmData.Clone(), new[] { 2, 3 });
        var cx2 = OpInput.Rand(9153, new[] { 2, 3 });
        var cw = OpInput.Rand(9154, new[] { 3, 3 });
        var cb = OpInput.Rand(9155, new[] { 3 });
        yield return new OpCase("CausalConv1dStep[k3;2,3;bias]", "conv",
            e => e.CausalConv1dStep(hist.F(), cx1.F(), cw.F(), cb.F(), false),
            e => e.CausalConv1dStep(hist.D(), cx1.D(), cw.D(), cb.D(), false),
            ParityTol.Ulp(16, 1e-6), opMethod: "CausalConv1dStep");
        yield return new OpCase("CausalConv1dStep[k3;2,3;silu;two-steps]", "conv",
            e =>
            {
                var h = hist.F();
                var w = cw.F();
                e.CausalConv1dStep(h, WarmF(), w, null, true);
                return e.CausalConv1dStep(h, cx2.F(), w, null, true);
            },
            e =>
            {
                var h = hist.D();
                var w = cw.D();
                e.CausalConv1dStep(h, WarmD(), w, null, true);
                return e.CausalConv1dStep(h, cx2.D(), w, null, true);
            },
            ParityTol.Ulp(64, 1e-6), opMethod: "CausalConv1dStep");

        // ForwardSplat flow gradient: NCHW input, two-channel pixel flow, gradient shaped like the output.
        var spIn = OpInput.Rand(9156, new[] { 1, 2, 5, 5 });
        var spFlow = OpInput.Rand(9157, new[] { 1, 2, 5, 5 }, -1.5, 1.5);
        var spGrad = OpInput.Rand(9158, new[] { 1, 2, 5, 5 });
        // The summed splat needs no forward output; the normalized one divides by the forward's weights.
        yield return new OpCase("ForwardSplatBackwardFlow[1,2,5,5;sum]", "geometry",
            e => e.ForwardSplatBackwardFlow(spGrad.F(), spIn.F(), spFlow.F(), null, false),
            e => e.ForwardSplatBackwardFlow(spGrad.D(), spIn.D(), spFlow.D(), null, false),
            ParityTol.Accum(1e-3), opMethod: "ForwardSplatBackwardFlow", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("ForwardSplatBackwardFlow[1,2,5,5;normalized;output]", "geometry",
            e =>
            {
                var input = spIn.F();
                var flow = spFlow.F();
                return e.ForwardSplatBackwardFlow(spGrad.F(), input, flow, e.ForwardSplat(input, flow, true), true);
            },
            e =>
            {
                var input = spIn.D();
                var flow = spFlow.D();
                return e.ForwardSplatBackwardFlow(spGrad.D(), input, flow, e.ForwardSplat(input, flow, true), true);
            },
            ParityTol.Accum(1e-3), opMethod: "ForwardSplatBackwardFlow", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
    }

    private static Tensor<T> ValidateBoundedNormal<T>(IEngine engine, Tensor<T> values)
    {
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        // Nothing is disposed here: under a recording tape (the tape-gradient run) these tensors are the tape's inputs and
        // saved state, read and released by the harness after the backward. A device engine frees a disposed tensor's
        // buffer at once, so disposing them broke that read on the GPU only.
        var magnitude = engine.TensorAbs(values);
        return engine.TensorLessThan(magnitude, ops.FromDouble(8.0));
    }
}
#endif
