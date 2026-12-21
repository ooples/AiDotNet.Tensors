#if NETCOREAPP

using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Tests.Engines.OpParity;

public static partial class OpParityRegistry
{
    // Cases for IEngine ops that had none: BatchNormActivationConv2D, FftGeneric, GatedDeltaNetStep, TensorAcos, TensorAdaptiveMaxPool1D, TensorAddcmul, TensorAll, TensorAny, TensorAtan, TensorBartlettWindow, TensorBesselY0, TensorBitwiseAnd, TensorBitwiseRightShift, TensorCelu, TensorChebyshevPolynomialU, TensorConvTbc, TensorCov, TensorDiagonalScatter, TensorErf, TensorExponential, TensorFmin, TensorGeometric, TensorHammingWindow, TensorHermitePolynomialH, TensorIsNegInf, TensorLaguerrePolynomialL, TensorLocalResponseNorm, TensorLogNdtr, TensorLogspace, TensorModifiedBesselK0, TensorMvlgamma, TensorNdtr, TensorOnesLike, TensorPositive, TensorRandint, TensorRange, TensorRsub, TensorSelect, TensorShiftedChebyshevPolynomialW, TensorSoftmaxCrossEntropy, TensorSumToSize, TensorTrilIndices, TensorUniform, TensorZerosLike.
    private static IEnumerable<OpCase> CoverageBatchC()
    {
        var s = new[] { 4, 16 };

        // Unary elementwise math and special functions, each inside its domain.
        yield return U("TensorAcos", "arithmetic", (e, t) => e.TensorAcos(t), (e, t) => e.TensorAcos(t), ParityTol.Ulp(64, 1e-6),
            OpInput.Rand(8400, s, -0.95, 0.95));
        yield return U("TensorAtan", "arithmetic", (e, t) => e.TensorAtan(t), (e, t) => e.TensorAtan(t), ParityTol.Ulp(64, 1e-6),
            OpInput.Rand(8401, s, -4.0, 4.0));
        yield return U("TensorErf", "special", (e, t) => e.TensorErf(t), (e, t) => e.TensorErf(t), ParityTol.Ulp(256, 1e-5),
            OpInput.Rand(8402, s, -3.0, 3.0));
        yield return U("TensorNdtr", "special", (e, t) => e.TensorNdtr(t), (e, t) => e.TensorNdtr(t), ParityTol.Ulp(256, 1e-5),
            OpInput.Rand(8403, s, -4.0, 4.0));
        yield return U("TensorLogNdtr", "special", (e, t) => e.TensorLogNdtr(t), (e, t) => e.TensorLogNdtr(t), ParityTol.Ulp(256, 1e-5),
            OpInput.Rand(8404, s, -6.0, 4.0));
        yield return U("TensorBesselY0", "special", (e, t) => e.TensorBesselY0(t), (e, t) => e.TensorBesselY0(t), ParityTol.Ulp(256, 1e-5),
            OpInput.RandPositive(8405, s, 0.2, 8.0));
        yield return U("TensorModifiedBesselK0", "special", (e, t) => e.TensorModifiedBesselK0(t), (e, t) => e.TensorModifiedBesselK0(t),
            ParityTol.Ulp(256, 1e-5), OpInput.RandPositive(8406, s, 0.2, 6.0));
        yield return U("TensorCelu", "activation", (e, t) => e.TensorCelu(t, 1.5), (e, t) => e.TensorCelu(t, 1.5), ParityTol.Ulp(64, 1e-6),
            OpInput.Rand(8407, s, -4.0, 4.0));
        // torch.positive returns its argument itself (an alias, no kernel), so the case feeds it a computed tensor: a
        // captured graph then has a node to replay, and the negate's single launch stays below the two-launch minimum.
        var positive = OpInput.Rand(8408, s, -4.0, 4.0);
        yield return new OpCase($"TensorPositive[{Dims(positive)};of-negate]", "arithmetic",
            e => e.TensorPositive(e.TensorNegate(positive.F())), e => e.TensorPositive(e.TensorNegate(positive.D())),
            ParityTol.Exact, opMethod: "TensorPositive", gpuMinimumKernelLaunches: 2)
        { GpuProbeExpectation = GpuProbeExpectation.MetadataOnly };
        // mvlgamma(x, p) is defined for x > (p - 1) / 2.
        var mvl = OpInput.RandPositive(8409, s, 1.2, 6.0);
        yield return new OpCase($"TensorMvlgamma[{Dims(mvl)};p3]", "special",
            e => e.TensorMvlgamma(mvl.F(), 3), e => e.TensorMvlgamma(mvl.D(), 3), ParityTol.Ulp(256, 1e-5), opMethod: "TensorMvlgamma");

        var negInf = OpInput.From(new[]
        {
            double.NegativeInfinity, double.PositiveInfinity, double.NaN, -0.0,
            -1e30, 3.5, double.NegativeInfinity, -2.0,
        }, new[] { 2, 4 });
        yield return new OpCase("TensorIsNegInf[2,4;inf-nan]", "comparison",
            e => e.TensorIsNegInf(negInf.F()), e => e.TensorIsNegInf(negInf.D()), ParityTol.Exact, opMethod: "TensorIsNegInf");

        // Binary / ternary elementwise.
        var a = OpInput.Rand(8410, s);
        var b = OpInput.Rand(8411, s);
        var c = OpInput.Rand(8412, s);
        yield return B("TensorFmin", "arithmetic", (e, x, y) => e.TensorFmin(x, y), (e, x, y) => e.TensorFmin(x, y), ParityTol.Exact, a, b);
        var fminNan = OpInput.From(new[] { double.NaN, 1.0, double.NaN, -2.0, 0.5, -0.5 }, new[] { 6 });
        var fminOther = OpInput.From(new[] { 3.0, double.NaN, -4.0, -1.0, 0.25, -0.75 }, new[] { 6 });
        yield return Bb("TensorFmin", "nan", "arithmetic", (e, x, y) => e.TensorFmin(x, y), (e, x, y) => e.TensorFmin(x, y),
            ParityTol.Exact, fminNan, fminOther);
        yield return new OpCase($"TensorRsub[{Dims(a)};alpha2]", "arithmetic",
            e => e.TensorRsub(a.F(), b.F(), 2.0), e => e.TensorRsub(a.D(), b.D(), 2.0), ParityTol.Ulp(4, 1e-6), opMethod: "TensorRsub");
        yield return new OpCase($"TensorAddcmul[{Dims(a)};v0.5]", "arithmetic",
            e => e.TensorAddcmul(a.F(), b.F(), c.F(), 0.5), e => e.TensorAddcmul(a.D(), b.D(), c.D(), 0.5),
            ParityTol.Ulp(4, 1e-6), opMethod: "TensorAddcmul");

        // Orthogonal polynomials: x inside each family's natural interval, integral degrees 0..5 (fixed metadata).
        var degrees = OpInput.FixedFrom(Enumerable.Range(0, 24).Select(i => (double)(i % 6)).ToArray(), new[] { 4, 6 });
        var chebX = OpInput.Rand(8413, new[] { 4, 6 }, -1.0, 1.0);
        yield return new OpCase("TensorChebyshevPolynomialU[4,6;n0-5]", "special",
            e => e.TensorChebyshevPolynomialU(chebX.F(), degrees.F()), e => e.TensorChebyshevPolynomialU(chebX.D(), degrees.D()),
            ParityTol.Ulp(256, 1e-5), opMethod: "TensorChebyshevPolynomialU");
        var shiftedX = OpInput.Rand(8414, new[] { 4, 6 }, 0.0, 1.0);
        yield return new OpCase("TensorShiftedChebyshevPolynomialW[4,6;n0-5]", "special",
            e => e.TensorShiftedChebyshevPolynomialW(shiftedX.F(), degrees.F()),
            e => e.TensorShiftedChebyshevPolynomialW(shiftedX.D(), degrees.D()),
            ParityTol.Ulp(256, 1e-5), opMethod: "TensorShiftedChebyshevPolynomialW");
        var hermiteX = OpInput.Rand(8415, new[] { 4, 6 }, -2.0, 2.0);
        yield return new OpCase("TensorHermitePolynomialH[4,6;n0-5]", "special",
            e => e.TensorHermitePolynomialH(hermiteX.F(), degrees.F()), e => e.TensorHermitePolynomialH(hermiteX.D(), degrees.D()),
            ParityTol.Ulp(256, 1e-5), opMethod: "TensorHermitePolynomialH");
        var laguerreX = OpInput.Rand(8416, new[] { 4, 6 }, 0.0, 4.0);
        yield return new OpCase("TensorLaguerrePolynomialL[4,6;n0-5]", "special",
            e => e.TensorLaguerrePolynomialL(laguerreX.F(), degrees.F()), e => e.TensorLaguerrePolynomialL(laguerreX.D(), degrees.D()),
            ParityTol.Ulp(256, 1e-5), opMethod: "TensorLaguerrePolynomialL");

        // Integer-only bitwise ops (fixed int operands); the int result is projected through an embedding lookup (ids stay
        // inside the table), so the case graph crosses element types.
        Tensor<int> BitsA() => new Tensor<int>(new[] { 0, 1, 7, 12, 15, 9, 6, 3, 10, 5, 14, 8 }, new[] { 3, 4 });
        Tensor<int> BitsB() => new Tensor<int>(new[] { 15, 3, 5, 10, 6, 9, 12, 1, 7, 0, 11, 2 }, new[] { 3, 4 });
        yield return new OpCase("TensorBitwiseAnd[3,4;int]", "bitwise",
            e => ProjectIndices(e, e.TensorBitwiseAnd(BitsA(), BitsB()), 16),
            e => ProjectIndicesDouble(e, e.TensorBitwiseAnd(BitsA(), BitsB()), 16),
            ParityTol.Exact, opMethod: "TensorBitwiseAnd", gpuMinimumKernelLaunches: 2,
            graphCaptureExpectation: GraphCaptureExpectation.MixedElementTypes);
        Tensor<int> Shifted() => new Tensor<int>(new[] { 63, 32, 17, 8, 1, 0, 40, 55, 12, 31, 7, 60 }, new[] { 3, 4 });
        Tensor<int> Shifts() => new Tensor<int>(new[] { 0, 1, 2, 3, 0, 4, 5, 1, 2, 3, 0, 6 }, new[] { 3, 4 });
        yield return new OpCase("TensorBitwiseRightShift[3,4;int]", "bitwise",
            e => ProjectIndices(e, e.TensorBitwiseRightShift(Shifted(), Shifts()), 64),
            e => ProjectIndicesDouble(e, e.TensorBitwiseRightShift(Shifted(), Shifts()), 64),
            ParityTol.Exact, opMethod: "TensorBitwiseRightShift", gpuMinimumKernelLaunches: 2,
            graphCaptureExpectation: GraphCaptureExpectation.MixedElementTypes);

        // Truthiness reductions: a host-boundary contract under graph capture (the CPU rejects capture).
        var truth = OpInput.From(new[]
        {
            1.0, 2.0, -3.0, 0.5,
            0.0, 1.0, 1.0, 1.0,
            0.0, 0.0, 0.0, 0.0,
        }, new[] { 3, 4 });
        yield return new OpCase("TensorAll[3,4;ax1]", "reduction",
            e => e.TensorAll(truth.F(), new[] { 1 }), e => e.TensorAll(truth.D(), new[] { 1 }), ParityTol.Exact,
            opMethod: "TensorAll", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);
        yield return new OpCase("TensorAll[3,4;all;keep]", "reduction",
            e => e.TensorAll(truth.F(), null, true), e => e.TensorAll(truth.D(), null, true), ParityTol.Exact,
            opMethod: "TensorAll", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);
        yield return new OpCase("TensorAny[3,4;ax1]", "reduction",
            e => e.TensorAny(truth.F(), new[] { 1 }), e => e.TensorAny(truth.D(), new[] { 1 }), ParityTol.Exact,
            opMethod: "TensorAny", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);
        yield return new OpCase("TensorAny[3,4;ax0;keep]", "reduction",
            e => e.TensorAny(truth.F(), new[] { 0 }, true), e => e.TensorAny(truth.D(), new[] { 0 }, true), ParityTol.Exact,
            opMethod: "TensorAny", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);

        // Shape / reduction helpers.
        var m = OpInput.Rand(8417, new[] { 4, 6 });
        yield return new OpCase("TensorSelect[4,6;d1,i2]", "shape",
            e => e.TensorSelect(m.F(), 1, 2), e => e.TensorSelect(m.D(), 1, 2), ParityTol.Exact, opMethod: "TensorSelect")
        { GpuProbeExpectation = GpuProbeExpectation.MetadataOnly };
        yield return new OpCase("TensorSelect[4,6;d0,i-1]", "shape",
            e => e.TensorSelect(m.F(), 0, -1), e => e.TensorSelect(m.D(), 0, -1), ParityTol.Exact, opMethod: "TensorSelect")
        { GpuProbeExpectation = GpuProbeExpectation.MetadataOnly };
        var sumTo = OpInput.Rand(8418, new[] { 2, 4, 6 });
        yield return new OpCase("TensorSumToSize[2,4,6->4,1]", "reduction",
            e => e.TensorSumToSize(sumTo.F(), new[] { 4, 1 }), e => e.TensorSumToSize(sumTo.D(), new[] { 4, 1 }),
            ParityTol.Accum(1e-5), opMethod: "TensorSumToSize");
        var cov = OpInput.Rand(8419, new[] { 3, 10 });
        yield return new OpCase("TensorCov[3,10]", "statistics",
            e => e.TensorCov(cov.F()), e => e.TensorCov(cov.D()), ParityTol.Accum(1e-4), opMethod: "TensorCov");
        yield return new OpCase("TensorCov[3,10;corr0]", "statistics",
            e => e.TensorCov(cov.F(), 0), e => e.TensorCov(cov.D(), 0), ParityTol.Accum(1e-4), opMethod: "TensorCov");
        var diagInput = OpInput.Rand(8420, new[] { 4, 5 });
        var diagSrc = OpInput.Rand(8421, new[] { 4 });
        yield return new OpCase("TensorDiagonalScatter[4,5;off0]", "shape",
            e => e.TensorDiagonalScatter(diagInput.F(), diagSrc.F()), e => e.TensorDiagonalScatter(diagInput.D(), diagSrc.D()),
            ParityTol.Exact, opMethod: "TensorDiagonalScatter", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);
        var diagSrcOffset = OpInput.Rand(8422, new[] { 3 });
        yield return new OpCase("TensorDiagonalScatter[4,5;off-1]", "shape",
            e => e.TensorDiagonalScatter(diagInput.F(), diagSrcOffset.F(), -1),
            e => e.TensorDiagonalScatter(diagInput.D(), diagSrcOffset.D(), -1),
            ParityTol.Exact, opMethod: "TensorDiagonalScatter", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);

        // Pooling, normalization and convolution.
        var pool = OpInput.Rand(8423, new[] { 2, 3, 10 });
        yield return new OpCase("TensorAdaptiveMaxPool1D[2,3,10->4]", "pool",
            e => e.TensorAdaptiveMaxPool1D(pool.F(), 4), e => e.TensorAdaptiveMaxPool1D(pool.D(), 4), ParityTol.Exact,
            opMethod: "TensorAdaptiveMaxPool1D", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);
        var lrn = OpInput.Rand(8424, new[] { 2, 6, 3, 3 }, -2.0, 2.0);
        yield return new OpCase("TensorLocalResponseNorm[2,6,3,3;size3]", "norm",
            e => e.TensorLocalResponseNorm(lrn.F(), 3, 0.5, 0.75, 1.0),
            e => e.TensorLocalResponseNorm(lrn.D(), 3, 0.5, 0.75, 1.0), ParityTol.Accum(1e-4), opMethod: "TensorLocalResponseNorm");
        var tbcIn = OpInput.Rand(8425, new[] { 6, 2, 3 });
        var tbcW = OpInput.Rand(8426, new[] { 3, 3, 4 });
        var tbcB = OpInput.Rand(8427, new[] { 4 });
        yield return new OpCase("TensorConvTbc[6,2,3;k3,4;pad1]", "conv",
            e => e.TensorConvTbc(tbcIn.F(), tbcW.F(), tbcB.F(), 1), e => e.TensorConvTbc(tbcIn.D(), tbcW.D(), tbcB.D(), 1),
            ParityTol.Accum(1e-4), opMethod: "TensorConvTbc");

        var bnIn = OpInput.Rand(8428, new[] { 1, 2, 6, 6 });
        var bnGamma = OpInput.Rand(8429, new[] { 2 }, 0.5, 1.5);
        var bnBeta = OpInput.Rand(8430, new[] { 2 }, -0.5, 0.5);
        var bnMean = OpInput.Rand(8431, new[] { 2 }, -0.3, 0.3);
        var bnVar = OpInput.RandPositive(8432, new[] { 2 }, 0.5, 2.0);
        var bnK = OpInput.Rand(8433, new[] { 3, 2, 3, 3 });
        var bnB = OpInput.Rand(8434, new[] { 3 });
        yield return new OpCase("BatchNormActivationConv2D[1,2,6,6;k3,2,3,3;relu]", "conv",
            e => e.BatchNormActivationConv2D(bnIn.F(), bnGamma.F(), bnBeta.F(), bnMean.F(), bnVar.F(), 1e-5,
                bnK.F(), bnB.F(), 1, 1, 1, 1, 1, 1, FusedActivationType.ReLU),
            e => e.BatchNormActivationConv2D(bnIn.D(), bnGamma.D(), bnBeta.D(), bnMean.D(), bnVar.D(), 1e-5,
                bnK.D(), bnB.D(), 1, 1, 1, 1, 1, 1, FusedActivationType.ReLU),
            ParityTol.Accum(1e-3), opMethod: "BatchNormActivationConv2D");
        yield return new OpCase("BatchNormActivationConv2D[1,2,6,6;k3,2,3,3;s2;nobias]", "conv",
            e => e.BatchNormActivationConv2D(bnIn.F(), bnGamma.F(), bnBeta.F(), bnMean.F(), bnVar.F(), 1e-5,
                bnK.F(), null, 2, 2, 0, 0, 1, 1, FusedActivationType.None),
            e => e.BatchNormActivationConv2D(bnIn.D(), bnGamma.D(), bnBeta.D(), bnMean.D(), bnVar.D(), 1e-5,
                bnK.D(), null, 2, 2, 0, 0, 1, 1, FusedActivationType.None),
            ParityTol.Accum(1e-3), opMethod: "BatchNormActivationConv2D");

        // Loss: soft targets, including a negative target value and an all-zero (ignored) row.
        var logits = OpInput.Rand(8435, new[] { 4, 6 }, -3.0, 3.0);
        var softTarget = OpInput.From(new[]
        {
            0.1, 0.2, 0.3, 0.1, 0.2, 0.1,
            0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.5, -0.1, 0.2, 0.1, 0.2, 0.1,
        }, new[] { 4, 6 });
        yield return new OpCase("TensorSoftmaxCrossEntropy[4,6;ignored-row]", "loss",
            e => e.TensorSoftmaxCrossEntropy(logits.F(), softTarget.F()), e => e.TensorSoftmaxCrossEntropy(logits.D(), softTarget.D()),
            ParityTol.Accum(1e-4), opMethod: "TensorSoftmaxCrossEntropy");

        // Gated delta rule decode step: the state is written in place; one case checks the output, one the new state.
        var gdnState = OpInput.Rand(8436, new[] { 4, 3, 5 });
        var gdnQ = OpInput.Rand(8437, new[] { 4, 5 });
        var gdnK = OpInput.Rand(8438, new[] { 4, 5 });
        var gdnV = OpInput.Rand(8439, new[] { 4, 3 });
        var gdnAlpha = OpInput.Rand(8440, new[] { 4 }, 0.2, 1.0);
        var gdnBeta = OpInput.Rand(8441, new[] { 4 }, 0.0, 1.0);
        yield return new OpCase("GatedDeltaNetStep[4,3,5;scaled;output]", "scan",
            e => e.GatedDeltaNetStep(gdnState.F(), gdnQ.F(), gdnK.F(), gdnV.F(), gdnAlpha.F(), gdnBeta.F(), GatedDeltaRule.ScaledKeys),
            e => e.GatedDeltaNetStep(gdnState.D(), gdnQ.D(), gdnK.D(), gdnV.D(), gdnAlpha.D(), gdnBeta.D(), GatedDeltaRule.ScaledKeys),
            ParityTol.Accum(1e-4), opMethod: "GatedDeltaNetStep");
        yield return new OpCase("GatedDeltaNetStep[4,3,5;standard;state]", "scan",
            e =>
            {
                var state = gdnState.F();
                using (e.GatedDeltaNetStep(state, gdnQ.F(), gdnK.F(), gdnV.F(), gdnAlpha.F(), gdnBeta.F(), GatedDeltaRule.Standard))
                    return state;
            },
            e =>
            {
                var state = gdnState.D();
                using (e.GatedDeltaNetStep(state, gdnQ.D(), gdnK.D(), gdnV.D(), gdnAlpha.D(), gdnBeta.D(), GatedDeltaRule.Standard))
                    return state;
            },
            ParityTol.Accum(1e-4), opMethod: "GatedDeltaNetStep");

        // Generic FFT over interleaved [re, im] pairs (float-only signature). The double oracle splits the pairs and
        // runs the split-component FFT/IFFT, then interleaves the result again.
        var fftIn = OpInput.Rand(8442, new[] { 2, 16 });
        yield return new OpCase("FftGeneric[2,16;forward]", "complex",
            e => e.FftGeneric(fftIn.F()), e => InterleavedFftOracle(e, fftIn.D(), inverse: false),
            ParityTol.Accum(4e-3), opMethod: "FftGeneric");
        yield return new OpCase("FftGeneric[2,16;inverse]", "complex",
            e => e.FftGeneric(fftIn.F(), inverse: true), e => InterleavedFftOracle(e, fftIn.D(), inverse: true),
            ParityTol.Accum(4e-3), opMethod: "FftGeneric");

        // Creation ops: the result depends only on the scalar arguments / the input's shape.
        var like = OpInput.Rand(8443, new[] { 3, 5 });
        yield return new OpCase("TensorZerosLike[3,5]", "creation",
            e => e.TensorZerosLike(like.F()), e => e.TensorZerosLike(like.D()), ParityTol.Exact,
            opMethod: "TensorZerosLike", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorOnesLike[3,5]", "creation",
            e => e.TensorOnesLike(like.F()), e => e.TensorOnesLike(like.D()), ParityTol.Exact,
            opMethod: "TensorOnesLike", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorRange[0,3,0.25]", "creation",
            e => e.TensorRange<float>(0.0, 3.0, 0.25), e => e.TensorRange<double>(0.0, 3.0, 0.25), ParityTol.Exact,
            opMethod: "TensorRange", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorRange[5,-1,-1.5]", "creation",
            e => e.TensorRange<float>(5.0, -1.0, -1.5), e => e.TensorRange<double>(5.0, -1.0, -1.5), ParityTol.Exact,
            opMethod: "TensorRange", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorLogspace[-1,2,10]", "creation",
            e => e.TensorLogspace<float>(-1.0, 2.0, 10), e => e.TensorLogspace<double>(-1.0, 2.0, 10), ParityTol.Ulp(16, 1e-6),
            opMethod: "TensorLogspace", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorLogspace[0,3,7;base2]", "creation",
            e => e.TensorLogspace<float>(0.0, 3.0, 7, 2.0), e => e.TensorLogspace<double>(0.0, 3.0, 7, 2.0), ParityTol.Ulp(16, 1e-6),
            opMethod: "TensorLogspace", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorTrilIndices[4,5;off0]", "creation",
            e => e.TensorTrilIndices<float>(4, 5), e => e.TensorTrilIndices<double>(4, 5), ParityTol.Exact,
            opMethod: "TensorTrilIndices", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorTrilIndices[4,5;off-1]", "creation",
            e => e.TensorTrilIndices<float>(4, 5, -1), e => e.TensorTrilIndices<double>(4, 5, -1), ParityTol.Exact,
            opMethod: "TensorTrilIndices", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorBartlettWindow[16;periodic]", "audio",
            e => e.TensorBartlettWindow<float>(16), e => e.TensorBartlettWindow<double>(16), ParityTol.Ulp(16, 1e-6),
            opMethod: "TensorBartlettWindow", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorBartlettWindow[9;symmetric]", "audio",
            e => e.TensorBartlettWindow<float>(9, false), e => e.TensorBartlettWindow<double>(9, false), ParityTol.Ulp(16, 1e-6),
            opMethod: "TensorBartlettWindow", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorHammingWindow[16;periodic]", "audio",
            e => e.TensorHammingWindow<float>(16), e => e.TensorHammingWindow<double>(16), ParityTol.Ulp(64, 1e-6),
            opMethod: "TensorHammingWindow", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorHammingWindow[9;symmetric;a0.5,b0.5]", "audio",
            e => e.TensorHammingWindow<float>(9, false, 0.5, 0.5), e => e.TensorHammingWindow<double>(9, false, 0.5, 0.5),
            ParityTol.Ulp(64, 1e-6), opMethod: "TensorHammingWindow", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);

        // Seeded sampling. The device generator is not System.Random, so the cases check the distribution contract
        // (support, integrality, sample mean) rather than individual draws: every validation entry must be 0.
        const int Samples = 20000;
        yield return new OpCase("TensorUniform[20000;-2,3;seeded-contract]", "random",
            e => ValidateSamples(e, e.TensorUniform<float>(new[] { Samples }, -2.0, 3.0, 8450), -2.0, 3.0, false, 0.5, 0.05),
            e => ValidateSamples(e, e.TensorUniform<double>(new[] { Samples }, -2.0, 3.0, 8450), -2.0, 3.0, false, 0.5, 0.05),
            ParityTol.Exact, opMethod: "TensorUniform", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorExponential[20000;rate1.5;seeded-contract]", "random",
            e => ValidateSamples(e, e.TensorExponential<float>(new[] { Samples }, 1.5, 8451), 0.0, double.MaxValue, false, 1 / 1.5, 0.03),
            e => ValidateSamples(e, e.TensorExponential<double>(new[] { Samples }, 1.5, 8451), 0.0, double.MaxValue, false, 1 / 1.5, 0.03),
            ParityTol.Exact, opMethod: "TensorExponential", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorGeometric[20000;p0.3;seeded-contract]", "random",
            e => ValidateSamples(e, e.TensorGeometric<float>(new[] { Samples }, 0.3, 8452), 1.0, double.MaxValue, true, 1 / 0.3, 0.15),
            e => ValidateSamples(e, e.TensorGeometric<double>(new[] { Samples }, 0.3, 8452), 1.0, double.MaxValue, true, 1 / 0.3, 0.15),
            ParityTol.Exact, opMethod: "TensorGeometric", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorRandint[20000;-3,7;seeded-contract]", "random",
            e => ValidateSamples(e, e.TensorRandint<float>(-3, 7, new[] { Samples }, 8453), -3.0, 6.0, true, 1.5, 0.15),
            e => ValidateSamples(e, e.TensorRandint<double>(-3, 7, new[] { Samples }, 8453), -3.0, 6.0, true, 1.5, 0.15),
            ParityTol.Exact, opMethod: "TensorRandint", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
    }

    /// <summary>
    /// Distribution contract of a 1-D sample tensor as indicators that are all 0 when it holds: one per sample for a draw
    /// outside [lo, hi] (or, when <paramref name="integral"/>, its absolute fractional part), plus one for a sample mean
    /// farther than <paramref name="meanTolerance"/> from <paramref name="expectedMean"/>.
    /// </summary>
    private static Tensor<T> ValidateSamples<T>(IEngine engine, Tensor<T> values, double lo, double hi, bool integral,
        double expectedMean, double meanTolerance)
    {
        // Non-differentiable validation helper over random draws: suppress tape recording so CPU (System.Random) and
        // GPU (Philox) streams are not compared by content key as synthetic tape leaves.
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        // Nothing here is disposed: under a recording tape (the tape-gradient run) the samples and these intermediates
        // are the tape's inputs and saved state, which the harness reads and releases after the backward. A device
        // engine frees a disposed tensor's buffer at once, so disposing them here broke that read on the GPU only.
        var below = engine.TensorLessThan(values, ops.FromDouble(lo));
        var above = engine.TensorGreaterThan(values, ops.FromDouble(hi));
        var outside = engine.TensorAdd(below, above);
        var fraction = engine.TensorAbs(engine.TensorFrac(values));
        var integrality = engine.TensorMultiplyScalar(fraction, integral ? ops.One : ops.Zero);
        var support = engine.TensorAdd(outside, integrality);
        var mean = engine.ReduceMean(values, new[] { 0 }, true);
        var deviation = engine.TensorAbs(engine.TensorAddScalar(mean, ops.FromDouble(-expectedMean)));
        var meanOff = engine.TensorGreaterThan(deviation, ops.FromDouble(meanTolerance));
        return engine.TensorConcatenate(new[] { support, meanOff }, 0);
    }

    /// <summary>Double oracle of <see cref="IEngine.FftGeneric"/>: split [.., 2n] into components, transform, re-interleave.</summary>
    private static Tensor<double> InterleavedFftOracle(IEngine engine, Tensor<double> interleaved, bool inverse)
    {
        int[] shape = interleaved.Shape.ToArray();
        int n = shape[^1] / 2;
        var pairShape = shape.Take(shape.Length - 1).Concat(new[] { n, 2 }).ToArray();
        var componentShape = shape.Take(shape.Length - 1).Concat(new[] { n }).ToArray();
        using (interleaved)
        using (var pairs = engine.Reshape(interleaved, pairShape))
        using (var real = engine.Reshape(engine.TensorNarrow(pairs, pairShape.Length - 1, 0, 1).Contiguous(), componentShape))
        using (var imaginary = engine.Reshape(engine.TensorNarrow(pairs, pairShape.Length - 1, 1, 1).Contiguous(), componentShape))
        {
            Tensor<double> outReal, outImaginary;
            if (inverse) engine.IFFT(real, imaginary, out outReal, out outImaginary);
            else engine.FFT(real, imaginary, out outReal, out outImaginary);
            using (outReal)
            using (outImaginary)
            using (var stacked = engine.TensorStack(new[] { outReal, outImaginary }, componentShape.Length))
                return engine.Reshape(stacked, shape);
        }
    }
}
#endif
