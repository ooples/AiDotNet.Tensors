#if NETCOREAPP

using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Tests.Engines.OpParity;

public static partial class OpParityRegistry
{
    // Cases for IEngine ops that had none: BatchNormActivationConv2DBatchNorm, ForwardSplat, KvCacheAppend, TensorAcosh, TensorAdaptiveMaxPool3D, TensorAddmv, TensorAlphaDropout, TensorArange, TensorAtan2, TensorBernoulli, TensorBesselY1, TensorBitwiseLeftShift, TensorBitwiseXor, TensorChannelDropout, TensorChebyshevPolynomialV, TensorConvTranspose1D, TensorCumulativeTrapezoid, TensorDiff, TensorErfcx, TensorFeatureAlphaDropout, TensorFritschCarlsonLimit, TensorGreaterEqual, TensorHannWindow, TensorHermitePolynomialHe, TensorIsPosInf, TensorLcm, TensorLog10, TensorLogNormal, TensorLpPool, TensorModifiedBesselK1, TensorNanMean, TensorNdtri, TensorPadSequence, TensorQuantile, TensorRandintLike, TensorRenorm, TensorScaledMatMul, TensorShiftedChebyshevPolynomialT, TensorSignbit, TensorSoftmin, TensorTan, TensorTriuIndices, TensorUniqueDim.
    private static IEnumerable<OpCase> CoverageBatchD()
    {
        var s = new[] { 4, 16 };

        // ---- Elementwise transcendentals, inside each function's domain ----
        yield return U("TensorAcosh", "arithmetic", (e, t) => e.TensorAcosh(t), (e, t) => e.TensorAcosh(t),
            ParityTol.Ulp(64, 1e-6), OpInput.RandPositive(9400, s, 1.05, 6.0));
        yield return U("TensorTan", "arithmetic", (e, t) => e.TensorTan(t), (e, t) => e.TensorTan(t),
            ParityTol.Ulp(64, 1e-6), OpInput.Rand(9401, s, -1.3, 1.3));
        yield return U("TensorLog10", "arithmetic", (e, t) => e.TensorLog10(t), (e, t) => e.TensorLog10(t),
            ParityTol.Ulp(64, 1e-6), OpInput.RandPositive(9402, s, 0.05, 100.0));
        yield return U("TensorErfcx", "special", (e, t) => e.TensorErfcx(t), (e, t) => e.TensorErfcx(t),
            ParityTol.Ulp(256, 1e-5), OpInput.Rand(9403, s, -2.0, 6.0));
        yield return U("TensorNdtri", "special", (e, t) => e.TensorNdtri(t), (e, t) => e.TensorNdtri(t),
            ParityTol.Ulp(256, 1e-5), OpInput.Rand(9404, s, 0.02, 0.98));
        yield return U("TensorBesselY1", "special", (e, t) => e.TensorBesselY1(t), (e, t) => e.TensorBesselY1(t),
            ParityTol.Ulp(256, 1e-5), OpInput.RandPositive(9405, s, 0.2, 10.0));
        yield return U("TensorModifiedBesselK1", "special", (e, t) => e.TensorModifiedBesselK1(t), (e, t) => e.TensorModifiedBesselK1(t),
            ParityTol.Ulp(256, 1e-5), OpInput.RandPositive(9406, s, 0.1, 8.0));

        // ---- Indicators: signed zeros, infinities and NaN are the interesting elements ----
        var specials = OpInput.From(new[]
        {
            -0.0, 0.0, -1.5, 2.0, double.NegativeInfinity, double.PositiveInfinity, 3.0, -7.25,
            1e-30, -1e-30, double.MaxValue, -double.MaxValue, 0.5, -0.5, double.PositiveInfinity, 4.0,
        }, new[] { 2, 8 });
        yield return U("TensorSignbit", "comparison", (e, t) => e.TensorSignbit(t), (e, t) => e.TensorSignbit(t),
            ParityTol.Exact, specials);
        // The largest finite value of the float run (double.MaxValue rounds to +inf in float, so the float and double
        // runs would see different inputs): finite in both precisions, so not +inf.
        var infinities = OpInput.From(new[]
        {
            double.PositiveInfinity, double.NegativeInfinity, double.NaN, 0.0, -0.0, 1.0, (double)float.MaxValue, -3.0,
            5.0, double.PositiveInfinity, -2.0, double.NaN, 7.0, double.NegativeInfinity, 8.0, double.PositiveInfinity,
        }, new[] { 2, 8 });
        yield return U("TensorIsPosInf", "comparison", (e, t) => e.TensorIsPosInf(t), (e, t) => e.TensorIsPosInf(t),
            ParityTol.Exact, infinities);

        // ---- Binary elementwise ----
        var atanY = OpInput.Rand(9410, s, -3.0, 3.0);
        var atanX = OpInput.Rand(9411, s, -3.0, 3.0);
        yield return B("TensorAtan2", "arithmetic", (e, y, x) => e.TensorAtan2(y, x), (e, y, x) => e.TensorAtan2(y, x),
            ParityTol.Ulp(64, 1e-6), atanY, atanX);
        // Ties in every row: the "equal" half of greater-or-equal is what separates it from TensorGreaterThan.
        var geA = OpInput.From(new[] { 1.0, 2.0, 3.0, -1.0, 0.0, -0.0, 5.5, 2.25, 4.0, -3.0, 6.0, 1.0 }, new[] { 2, 6 });
        var geB = OpInput.From(new[] { 1.0, 3.0, 2.0, -1.0, -0.0, 0.0, 5.0, 2.25, 4.5, -3.0, 6.0, 1.5 }, new[] { 2, 6 });
        yield return B("TensorGreaterEqual", "comparison", (e, a, b) => e.TensorGreaterEqual(a, b), (e, a, b) => e.TensorGreaterEqual(a, b),
            ParityTol.Exact, geA, geB);

        // ---- Orthogonal polynomials: x in each family's natural interval, integral degrees 0..6 (fixed metadata) ----
        double[] Degrees(int count) => Enumerable.Range(0, count).Select(i => (double)(i % 7)).ToArray();
        var degrees = OpInput.FixedFrom(Degrees(32), new[] { 4, 8 });
        var chebX = OpInput.Rand(9420, new[] { 4, 8 }, -1.0, 1.0);
        yield return new OpCase("TensorChebyshevPolynomialV[4,8;n0..6]", "special",
            e => e.TensorChebyshevPolynomialV(chebX.F(), degrees.F()), e => e.TensorChebyshevPolynomialV(chebX.D(), degrees.D()),
            ParityTol.Ulp(64, 1e-5), opMethod: "TensorChebyshevPolynomialV");
        var shiftedX = OpInput.Rand(9421, new[] { 4, 8 }, 0.0, 1.0);
        yield return new OpCase("TensorShiftedChebyshevPolynomialT[4,8;n0..6]", "special",
            e => e.TensorShiftedChebyshevPolynomialT(shiftedX.F(), degrees.F()), e => e.TensorShiftedChebyshevPolynomialT(shiftedX.D(), degrees.D()),
            ParityTol.Ulp(64, 1e-5), opMethod: "TensorShiftedChebyshevPolynomialT");
        var hermiteX = OpInput.Rand(9422, new[] { 4, 8 }, -2.0, 2.0);
        yield return new OpCase("TensorHermitePolynomialHe[4,8;n0..6]", "special",
            e => e.TensorHermitePolynomialHe(hermiteX.F(), degrees.F()), e => e.TensorHermitePolynomialHe(hermiteX.D(), degrees.D()),
            ParityTol.Ulp(64, 1e-5), opMethod: "TensorHermitePolynomialHe");

        // ---- Integer-only ops (floating tensors are refused, as in PyTorch): int operands, the int result projected
        //      through an embedding table so the case compares float values ----
        static Tensor<int> Ints(int[] values, params int[] shape) => new Tensor<int>((int[])values.Clone(), shape);
        int[] xorA = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
        int[] xorB = { 15, 3, 2, 0, 9, 5, 12, 1, 8, 6, 7, 11, 4, 2, 14, 10 };
        yield return new OpCase("TensorBitwiseXor[2,8;int]", "integer",
            e => ProjectIndices(e, e.TensorBitwiseXor(Ints(xorA, 2, 8), Ints(xorB, 2, 8)), 16),
            e => ProjectIndicesDouble(e, e.TensorBitwiseXor(Ints(xorA, 2, 8), Ints(xorB, 2, 8)), 16),
            ParityTol.Exact, opMethod: "TensorBitwiseXor", gpuMinimumKernelLaunches: 2,
            graphCaptureExpectation: GraphCaptureExpectation.MixedElementTypes);
        int[] shiftA = { 0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 1, 0 };
        int[] shiftB = { 0, 1, 2, 3, 3, 2, 1, 0, 3, 3, 3, 3, 0, 1, 2, 3 };
        yield return new OpCase("TensorBitwiseLeftShift[2,8;int]", "integer",
            e => ProjectIndices(e, e.TensorBitwiseLeftShift(Ints(shiftA, 2, 8), Ints(shiftB, 2, 8)), 64),
            e => ProjectIndicesDouble(e, e.TensorBitwiseLeftShift(Ints(shiftA, 2, 8), Ints(shiftB, 2, 8)), 64),
            ParityTol.Exact, opMethod: "TensorBitwiseLeftShift", gpuMinimumKernelLaunches: 2,
            graphCaptureExpectation: GraphCaptureExpectation.MixedElementTypes);
        // Includes a zero operand (lcm 0) and negatives (lcm is non-negative).
        int[] lcmA = { 0, 1, 2, 3, 4, 6, -4, 5, 6, 2, 3, 5, -6, 4, 1, 3 };
        int[] lcmB = { 5, 7, 3, 4, 6, 4, 6, 3, 0, 2, 9, 5, 4, -6, 1, 7 };
        yield return new OpCase("TensorLcm[2,8;int]", "integer",
            e => ProjectIndices(e, e.TensorLcm(Ints(lcmA, 2, 8), Ints(lcmB, 2, 8)), 64),
            e => ProjectIndicesDouble(e, e.TensorLcm(Ints(lcmA, 2, 8), Ints(lcmB, 2, 8)), 64),
            ParityTol.Exact, opMethod: "TensorLcm", gpuMinimumKernelLaunches: 2,
            graphCaptureExpectation: GraphCaptureExpectation.MixedElementTypes);

        // ---- Reductions / scans ----
        var row = OpInput.Rand(9430, new[] { 3, 9 }, -2.0, 2.0);
        yield return new OpCase("TensorDiff[3,9;n2]", "shape",
            e => e.TensorDiff(row.F(), 2), e => e.TensorDiff(row.D(), 2), ParityTol.Ulp(4, 1e-6), opMethod: "TensorDiff");
        yield return new OpCase("TensorDiff[3,9;n1;ax0]", "shape",
            e => e.TensorDiff(row.F(), 1, 0), e => e.TensorDiff(row.D(), 1, 0), ParityTol.Ulp(4, 1e-6), opMethod: "TensorDiff");
        yield return new OpCase("TensorCumulativeTrapezoid[3,9;dx0.5]", "reduction",
            e => e.TensorCumulativeTrapezoid(row.F(), 0.5), e => e.TensorCumulativeTrapezoid(row.D(), 0.5),
            ParityTol.Accum(1e-5), opMethod: "TensorCumulativeTrapezoid");
        yield return new OpCase("TensorCumulativeTrapezoid[3,9;ax0]", "reduction",
            e => e.TensorCumulativeTrapezoid(row.F(), 1, 0), e => e.TensorCumulativeTrapezoid(row.D(), 1, 0),
            ParityTol.Accum(1e-5), opMethod: "TensorCumulativeTrapezoid");
        // At most one NaN per row, so every mean is over real values.
        var withNan = OpInput.From(new[]
        {
            1.0, double.NaN, 3.0, -2.0, 0.5, 4.0,
            -1.0, 2.0, 2.5, 3.5, double.NaN, -0.25,
            0.75, 1.25, -3.0, 2.0, 6.0, 1.0,
        }, new[] { 3, 6 });
        yield return new OpCase("TensorNanMean[3,6;ax1]", "reduction",
            e => e.TensorNanMean(withNan.F(), new[] { 1 }), e => e.TensorNanMean(withNan.D(), new[] { 1 }),
            ParityTol.Accum(1e-5), opMethod: "TensorNanMean");
        yield return new OpCase("TensorNanMean[3,6;all]", "reduction",
            e => e.TensorNanMean(withNan.F()), e => e.TensorNanMean(withNan.D()),
            ParityTol.Accum(1e-5), opMethod: "TensorNanMean");
        // TensorQuantile, TensorAdaptiveMaxPool3D and TensorLpPool declare a host boundary under inference capture
        // (GraphCaptureLimitation.HostBoundary), so their capture contract is fail-closed.
        var quant = OpInput.Rand(9431, new[] { 4, 9 }, -3.0, 3.0);
        yield return new OpCase("TensorQuantile[4,9;q0.3;ax1]", "reduction",
            e => e.TensorQuantile(quant.F(), 0.3, 1), e => e.TensorQuantile(quant.D(), 0.3, 1),
            ParityTol.Accum(1e-5), opMethod: "TensorQuantile", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);
        yield return new OpCase("TensorQuantile[4,9;q0.75;all]", "reduction",
            e => e.TensorQuantile(quant.F(), 0.75), e => e.TensorQuantile(quant.D(), 0.75),
            ParityTol.Accum(1e-5), opMethod: "TensorQuantile", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);
        // The normalized block Walsh-Hadamard transform: each output is a signed sum of blockSize inputs, scaled once.
        var fwht = OpInput.Rand(9433, new[] { 6, 32 }, -3.0, 3.0);
        yield return new OpCase("TensorFastWalshHadamard[6,32;b8;-1]", "arithmetic",
            e => e.TensorFastWalshHadamard(fwht.F(), 8), e => e.TensorFastWalshHadamard(fwht.D(), 8),
            ParityTol.Accum(1e-5), opMethod: "TensorFastWalshHadamard");
        yield return new OpCase("TensorFastWalshHadamard[6,32;b2;ax0]", "arithmetic",
            e => e.TensorFastWalshHadamard(fwht.F(), 2, 0), e => e.TensorFastWalshHadamard(fwht.D(), 2, 0),
            ParityTol.Accum(1e-5), opMethod: "TensorFastWalshHadamard");
        // Lookup-table GEMV: each row a scaled sum of codebook entries times the input, with a short tail group. The
        // byte index matrix makes the signature heterogeneous, and the op is a host boundary under capture.
        var lutX = OpInput.Rand(9434, new[] { 7 }, -2.0, 2.0);
        var lutCb = OpInput.Rand(9435, new[] { 5, 3 }, -1.0, 1.0);
        var lutScale = OpInput.Rand(9436, new[] { 4 }, 0.5, 1.5);
        byte[] lutIdx = { 0, 4, 2, 1, 3, 0, 4, 4, 1, 2, 0, 3 };
        Tensor<byte> LutIndices() => new Tensor<byte>((byte[])lutIdx.Clone(), new[] { 4, 3 });
        yield return new OpCase("TensorLookupTableGemv[4x7;d3;cb5]", "linalg",
            e => e.TensorLookupTableGemv(lutX.F(), LutIndices(), lutCb.F(), lutScale.F(), 4, 7, 3),
            e => e.TensorLookupTableGemv(lutX.D(), LutIndices(), lutCb.D(), lutScale.D(), 4, 7, 3),
            ParityTol.Accum(1e-5), opMethod: "TensorLookupTableGemv",
            graphCaptureExpectation: GraphCaptureExpectation.HeterogeneousInput);
        var soft = OpInput.Rand(9432, new[] { 4, 16 }, -4.0, 4.0);
        yield return new OpCase("TensorSoftmin[4,16;-1]", "activation",
            e => e.TensorSoftmin(soft.F()), e => e.TensorSoftmin(soft.D()), ParityTol.Accum(1e-5), opMethod: "TensorSoftmin");
        yield return new OpCase("TensorSoftmin[4,16;0]", "activation",
            e => e.TensorSoftmin(soft.F(), 0), e => e.TensorSoftmin(soft.D(), 0), ParityTol.Accum(1e-5), opMethod: "TensorSoftmin");
        // Rows of norm above and below maxNorm: only the former are rescaled.
        var renorm = OpInput.Rand(9433, new[] { 4, 6 }, -1.0, 1.0);
        yield return new OpCase("TensorRenorm[4,6;p2;dim0;max1.2]", "norm",
            e => e.TensorRenorm(renorm.F(), 2, 0, 1.2), e => e.TensorRenorm(renorm.D(), 2, 0, 1.2),
            ParityTol.Ulp(16, 1e-6), opMethod: "TensorRenorm");
        // FritschCarlson limits the slopes whose (a, b) leave the radius-3 circle; slopes up to 4x the secants do.
        var fcSlopes = OpInput.Rand(9434, new[] { 3, 8 }, -4.0, 4.0);
        var fcSecants = OpInput.Rand(9435, new[] { 3, 7 }, 0.3, 1.0);
        yield return new OpCase("TensorFritschCarlsonLimit[3,8]", "interpolation",
            e => e.TensorFritschCarlsonLimit(fcSlopes.F(), fcSecants.F()), e => e.TensorFritschCarlsonLimit(fcSlopes.D(), fcSecants.D()),
            ParityTol.Ulp(16, 1e-6), opMethod: "TensorFritschCarlsonLimit");

        // ---- Matrix products ----
        var mvInput = OpInput.Rand(9440, new[] { 5 });
        var mvMat = OpInput.Rand(9441, new[] { 5, 7 });
        var mvVec = OpInput.Rand(9442, new[] { 7 });
        yield return new OpCase("TensorAddmv[5;5,7;b0.5,a1.5]", "matmul",
            e => e.TensorAddmv(mvInput.F(), mvMat.F(), mvVec.F(), 0.5, 1.5),
            e => e.TensorAddmv(mvInput.D(), mvMat.D(), mvVec.D(), 0.5, 1.5),
            ParityTol.Accum(1e-4), opMethod: "TensorAddmv");
        var smA = OpInput.Rand(9443, new[] { 5, 6 });
        var smB = OpInput.Rand(9444, new[] { 6, 4 });
        var smScaleA = OpInput.Rand(9445, new[] { 5 }, 0.5, 2.0);
        var smScaleB = OpInput.Rand(9446, new[] { 4 }, 0.5, 2.0);
        var smBias = OpInput.Rand(9447, new[] { 4 });
        yield return new OpCase("TensorScaledMatMul[5,6x6,4;rowwise;bias]", "matmul",
            e => e.TensorScaledMatMul(smA.F(), smB.F(), smScaleA.F(), ScalingRecipe.RowWise, smScaleB.F(), ScalingRecipe.RowWise, bias: smBias.F()),
            e => e.TensorScaledMatMul(smA.D(), smB.D(), smScaleA.D(), ScalingRecipe.RowWise, smScaleB.D(), ScalingRecipe.RowWise, bias: smBias.D()),
            ParityTol.Accum(1e-4), opMethod: "TensorScaledMatMul");
        var smScalarA = OpInput.Rand(9448, new[] { 1 }, 0.5, 2.0);
        var smScalarB = OpInput.Rand(9449, new[] { 1 }, 0.5, 2.0);
        yield return new OpCase("TensorScaledMatMul[5,6x6,4;tensorwise]", "matmul",
            e => e.TensorScaledMatMul(smA.F(), smB.F(), smScalarA.F(), ScalingRecipe.TensorWise, smScalarB.F(), ScalingRecipe.TensorWise),
            e => e.TensorScaledMatMul(smA.D(), smB.D(), smScalarA.D(), ScalingRecipe.TensorWise, smScalarB.D(), ScalingRecipe.TensorWise),
            ParityTol.Accum(1e-4), opMethod: "TensorScaledMatMul");

        // ---- Convolution / pooling ----
        var ctIn = OpInput.Rand(9450, new[] { 2, 3, 7 });
        var ctK = OpInput.Rand(9451, new[] { 3, 4, 3 });
        yield return new OpCase("TensorConvTranspose1D[2,3,7;k3,4,3;s2,p1,op1]", "conv",
            e => e.TensorConvTranspose1D(ctIn.F(), ctK.F(), 2, 1, 1), e => e.TensorConvTranspose1D(ctIn.D(), ctK.D(), 2, 1, 1),
            ParityTol.Accum(1e-4), opMethod: "TensorConvTranspose1D");
        var pool3 = OpInput.Rand(9452, new[] { 1, 2, 5, 6, 7 });
        yield return new OpCase("TensorAdaptiveMaxPool3D[1,2,5,6,7->2,3,4]", "pool",
            e => e.TensorAdaptiveMaxPool3D(pool3.F(), new[] { 2, 3, 4 }), e => e.TensorAdaptiveMaxPool3D(pool3.D(), new[] { 2, 3, 4 }),
            ParityTol.Exact, opMethod: "TensorAdaptiveMaxPool3D", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);
        var lpIn = OpInput.Rand(9453, new[] { 1, 2, 6, 6 }, -2.0, 2.0);
        yield return new OpCase("TensorLpPool[1,2,6,6;p2;k2]", "pool",
            e => e.TensorLpPool(lpIn.F(), 2, new[] { 2, 2 }), e => e.TensorLpPool(lpIn.D(), 2, new[] { 2, 2 }),
            ParityTol.Accum(1e-5), opMethod: "TensorLpPool", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);
        // An odd power: positive inputs keep the power sum in the root's domain.
        var lpPos = OpInput.RandPositive(9454, new[] { 1, 2, 7, 7 }, 0.1, 2.0);
        yield return new OpCase("TensorLpPool[1,2,7,7;p3;k3;s2]", "pool",
            e => e.TensorLpPool(lpPos.F(), 3, new[] { 3, 3 }, new[] { 2, 2 }), e => e.TensorLpPool(lpPos.D(), 3, new[] { 3, 3 }, new[] { 2, 2 }),
            ParityTol.Accum(1e-5), opMethod: "TensorLpPool", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);

        // batchnorm1 -> ReLU -> conv -> batchnorm2 (folded) -> ReLU.
        var bnIn = OpInput.Rand(9460, new[] { 1, 2, 8, 8 });
        var preGamma = OpInput.Rand(9461, new[] { 2 }, 0.5, 1.5);
        var preBeta = OpInput.Rand(9462, new[] { 2 });
        var preMean = OpInput.Rand(9463, new[] { 2 });
        var preVar = OpInput.Rand(9464, new[] { 2 }, 0.1, 2.0);
        var bnK = OpInput.Rand(9465, new[] { 3, 2, 3, 3 });
        var bnB = OpInput.Rand(9466, new[] { 3 });
        var postGamma = OpInput.Rand(9467, new[] { 3 }, 0.5, 1.5);
        var postBeta = OpInput.Rand(9468, new[] { 3 });
        var postMean = OpInput.Rand(9469, new[] { 3 });
        var postVar = OpInput.Rand(9470, new[] { 3 }, 0.1, 2.0);
        yield return new OpCase("BatchNormActivationConv2DBatchNorm[1,2,8,8;k3,2,3,3;relu]", "conv",
            e => e.BatchNormActivationConv2DBatchNorm(bnIn.F(), preGamma.F(), preBeta.F(), preMean.F(), preVar.F(), 1e-5,
                bnK.F(), bnB.F(), postGamma.F(), postBeta.F(), postMean.F(), postVar.F(), 1e-5,
                1, 1, 1, 1, 1, 1, FusedActivationType.ReLU),
            e => e.BatchNormActivationConv2DBatchNorm(bnIn.D(), preGamma.D(), preBeta.D(), preMean.D(), preVar.D(), 1e-5,
                bnK.D(), bnB.D(), postGamma.D(), postBeta.D(), postMean.D(), postVar.D(), 1e-5,
                1, 1, 1, 1, 1, 1, FusedActivationType.ReLU),
            ParityTol.Accum(1e-3), opMethod: "BatchNormActivationConv2DBatchNorm");
        yield return new OpCase("BatchNormActivationConv2DBatchNorm[1,2,8,8;k3,2,3,3;s2;nobias]", "conv",
            e => e.BatchNormActivationConv2DBatchNorm(bnIn.F(), preGamma.F(), preBeta.F(), preMean.F(), preVar.F(), 1e-5,
                bnK.F(), null, postGamma.F(), postBeta.F(), postMean.F(), postVar.F(), 1e-5,
                2, 2, 0, 0, 1, 1, FusedActivationType.None),
            e => e.BatchNormActivationConv2DBatchNorm(bnIn.D(), preGamma.D(), preBeta.D(), preMean.D(), preVar.D(), 1e-5,
                bnK.D(), null, postGamma.D(), postBeta.D(), postMean.D(), postVar.D(), 1e-5,
                2, 2, 0, 0, 1, 1, FusedActivationType.None),
            ParityTol.Accum(1e-3), opMethod: "BatchNormActivationConv2DBatchNorm");

        // Forward splatting: bilinear contributions accumulated at the flowed destinations.
        var splatIn = OpInput.Rand(9471, new[] { 1, 2, 6, 6 });
        var splatFlow = OpInput.Rand(9472, new[] { 1, 2, 6, 6 }, -1.5, 1.5);
        yield return new OpCase("ForwardSplat[1,2,6,6;sum]", "geometry",
            e => e.ForwardSplat(splatIn.F(), splatFlow.F(), false), e => e.ForwardSplat(splatIn.D(), splatFlow.D(), false),
            ParityTol.Accum(1e-4), opMethod: "ForwardSplat");
        yield return new OpCase("ForwardSplat[1,2,6,6;normalized]", "geometry",
            e => e.ForwardSplat(splatIn.F(), splatFlow.F()), e => e.ForwardSplat(splatIn.D(), splatFlow.D()),
            ParityTol.Accum(1e-4), opMethod: "ForwardSplat");

        // ---- Sequence / set ops ----
        var seqA = OpInput.Rand(9480, new[] { 3, 4 });
        var seqB = OpInput.Rand(9481, new[] { 5, 4 });
        var seqC = OpInput.Rand(9482, new[] { 2, 4 });
        yield return new OpCase("TensorPadSequence[3,5,2x4;batchFirst;pad-1]", "shape",
            e => e.TensorPadSequence(new[] { seqA.F(), seqB.F(), seqC.F() }, true, -1),
            e => e.TensorPadSequence(new[] { seqA.D(), seqB.D(), seqC.D() }, true, -1),
            ParityTol.Exact, opMethod: "TensorPadSequence");
        yield return new OpCase("TensorPadSequence[3,5,2x4;timeFirst]", "shape",
            e => e.TensorPadSequence(new[] { seqA.F(), seqB.F(), seqC.F() }),
            e => e.TensorPadSequence(new[] { seqA.D(), seqB.D(), seqC.D() }),
            ParityTol.Exact, opMethod: "TensorPadSequence");
        // Rows 0/3 and 1/4 repeat: the unique rows come back sorted lexicographically.
        var dupRows = OpInput.From(new[]
        {
            2.0, 1.0, 0.0,
            -1.0, 4.0, 3.0,
            2.0, 0.5, 9.0,
            2.0, 1.0, 0.0,
            -1.0, 4.0, 3.0,
        }, new[] { 5, 3 });
        yield return new OpCase("TensorUniqueDim[5,3;dim0]", "index",
            e => e.TensorUniqueDim(dupRows.F(), 0), e => e.TensorUniqueDim(dupRows.D(), 0),
            ParityTol.Exact, opMethod: "TensorUniqueDim")
        {
            GraphCaptureExpectation = GraphCaptureExpectation.DataDependentOutputShape,
            GpuReadbackContract = GpuReadbackContract.DynamicResultShape
        };

        // ---- Creation ops (no tensor input) ----
        yield return new OpCase("TensorArange[-2,3,0.5]", "creation",
            e => e.TensorArange<float>(-2, 3, 0.5), e => e.TensorArange<double>(-2, 3, 0.5),
            ParityTol.Exact, opMethod: "TensorArange", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorArange[0,10,3]", "creation",
            e => e.TensorArange<float>(0, 10, 3), e => e.TensorArange<double>(0, 10, 3),
            ParityTol.Exact, opMethod: "TensorArange", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorHannWindow[16;periodic]", "creation",
            e => e.TensorHannWindow<float>(16), e => e.TensorHannWindow<double>(16),
            ParityTol.Ulp(16, 1e-6), opMethod: "TensorHannWindow", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorHannWindow[15;symmetric]", "creation",
            e => e.TensorHannWindow<float>(15, false), e => e.TensorHannWindow<double>(15, false),
            ParityTol.Ulp(16, 1e-6), opMethod: "TensorHannWindow", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorTriuIndices[4,5;off1]", "creation",
            e => e.TensorTriuIndices<float>(4, 5, 1), e => e.TensorTriuIndices<double>(4, 5, 1),
            ParityTol.Exact, opMethod: "TensorTriuIndices", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorTriuIndices[5,3;off-1]", "creation",
            e => e.TensorTriuIndices<float>(5, 3, -1), e => e.TensorTriuIndices<double>(5, 3, -1),
            ParityTol.Exact, opMethod: "TensorTriuIndices", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);

        // ---- Random sampling: the CPU (System.Random) and device (Philox) streams differ by design, so each case
        //      picks parameters whose result does not depend on the draws ----
        // std 0: every draw is exp(mean).
        yield return new OpCase("TensorLogNormal[4,8;std0]", "random",
            e => e.TensorLogNormal<float>(new[] { 4, 8 }, 0.5, 0, 17), e => e.TensorLogNormal<double>(new[] { 4, 8 }, 0.5, 0, 17),
            ParityTol.Ulp(4, 1e-6), opMethod: "TensorLogNormal", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        // Probabilities of exactly 0 or 1: every draw is decided.
        var certain = OpInput.From(Enumerable.Range(0, 32).Select(i => (i * 7 % 3 == 0) ? 1.0 : 0.0).ToArray(), new[] { 4, 8 });
        yield return new OpCase("TensorBernoulli[4,8;p0or1;seed]", "random",
            e => e.TensorBernoulli(certain.F(), 23), e => e.TensorBernoulli(certain.D(), 23),
            ParityTol.Exact, opMethod: "TensorBernoulli", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary)
        {
            GpuReadbackContract = GpuReadbackContract.ElementValidation
        };
        // [low, low + 1): one possible integer.
        var likeShape = OpInput.Rand(9490, new[] { 4, 8 });
        yield return new OpCase("TensorRandintLike[4,8;3..4;seed]", "random",
            e => e.TensorRandintLike(likeShape.F(), 3, 4, 29), e => e.TensorRandintLike(likeShape.D(), 3, 4, 29),
            ParityTol.Exact, opMethod: "TensorRandintLike", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);
        // Alpha dropout maps a dropped element to SELU's saturation value α' before the affine a·x + b; an input that
        // already holds α' everywhere gives a·α' + b whichever elements are dropped, so the training path is checked
        // exactly, keep mask and all.
        const double SeluSaturation = -1.7580993408473766;
        var saturated = OpInput.From(Enumerable.Repeat(SeluSaturation, 2 * 3 * 4 * 4).ToArray(), new[] { 2, 3, 4, 4 });
        yield return new OpCase("TensorAlphaDropout[2,3,4,4;p0.4;train;saturated]", "random",
            e => e.TensorAlphaDropout(saturated.F(), 0.4, true, 31), e => e.TensorAlphaDropout(saturated.D(), 0.4, true, 31),
            ParityTol.Ulp(16, 1e-6), opMethod: "TensorAlphaDropout", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);
        yield return new OpCase("TensorFeatureAlphaDropout[2,3,4,4;p0.4;train;saturated]", "random",
            e => e.TensorFeatureAlphaDropout(saturated.F(), 0.4, true, 37), e => e.TensorFeatureAlphaDropout(saturated.D(), 0.4, true, 37),
            ParityTol.Ulp(16, 1e-6), opMethod: "TensorFeatureAlphaDropout", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);
        // p = 1 drops every channel: zeros whatever the draws.
        var channels = OpInput.Rand(9491, new[] { 2, 3, 4, 4 });
        yield return new OpCase("TensorChannelDropout[2,3,4,4;p1;train;2d]", "random",
            e => e.TensorChannelDropout(channels.F(), 1.0, true, 2, 41), e => e.TensorChannelDropout(channels.D(), 1.0, true, 2, 41),
            ParityTol.Exact, opMethod: "TensorChannelDropout", graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);

        // ---- Stateful decode cache: appends at the position held in a tensor (fixed metadata), increments it, and
        //      returns the additive mask. The result folds the mask (as exp: 1 for live slots, 0 after) into the
        //      updated cache, so both the in-place write and the mask are compared ----
        var kvCache = OpInput.Rand(9495, new[] { 2, 4, 3 });
        var kvPosition = OpInput.FixedFrom(new[] { 1.0 }, new[] { 1 });
        var kvValue = OpInput.Rand(9496, new[] { 2, 3 });
        static Tensor<TT> KvAppendAndMask<TT>(IEngine e, Tensor<TT> cache, Tensor<TT> position, Tensor<TT> value)
        {
            var mask = e.KvCacheAppend(cache, position, value);
            var live = e.TensorBroadcastTo(e.Reshape(e.TensorExp(mask), new[] { 1, 4, 1 }), new[] { 2, 4, 3 });
            return e.TensorMultiply(cache, live);
        }
        yield return new OpCase("KvCacheAppend[2,4,3;pos1]", "attention",
            e => KvAppendAndMask(e, kvCache.F(), kvPosition.F(), kvValue.F()),
            e => KvAppendAndMask(e, kvCache.D(), kvPosition.D(), kvValue.D()),
            ParityTol.Exact, opMethod: "KvCacheAppend");
    }
}
#endif
