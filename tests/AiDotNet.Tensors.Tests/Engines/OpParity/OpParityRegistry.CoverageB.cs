#if NETCOREAPP

using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.NN.Losses;

namespace AiDotNet.Tensors.Tests.Engines.OpParity;

public static partial class OpParityRegistry
{
    // Cases for IEngine ops that had none: ApplyRoPEInterleaved, DepthwiseConv2DBatchNorm, ForwardSplatBackwardInput, PartialCorrelationVolume, TensorAdaptiveAvgPool3D, TensorAddcdiv, TensorAiryAi, TensorAngle, TensorAsinh, TensorBaddbmm, TensorBesselJ1, TensorBinomial, TensorBitwiseOr, TensorCauchy, TensorChebyshevPolynomialT, TensorCombinations, TensorCorrcoef, TensorDiagflat, TensorEntr, TensorExpm1, TensorFmax, TensorGcd, TensorGruCell, TensorHeaviside, TensorIgammac, TensorKaiserWindow, TensorLessEqual, TensorLog2, TensorLogit, TensorModifiedBesselI1, TensorMultinomial, TensorNanSum, TensorNormal, TensorPoisson, TensorRandLike, TensorRandperm, TensorRsqrt, TensorScaledModifiedBesselK1, TensorShiftedChebyshevPolynomialV, TensorSoftMarginLoss, TensorSphericalBesselJ0, TensorTridiagonalSolve, TensorUnflatten, TensorWeightNorm.
    private static IEnumerable<OpCase> CoverageBatchB()
    {
        return CoverageBatchBElementwise()
            .Concat(CoverageBatchBStructured())
            .Concat(CoverageBatchBRandom());
    }

    private static IEnumerable<OpCase> CoverageBatchBElementwise()
    {
        var s = new[] { 4, 8 };

        yield return U("TensorAsinh", "arithmetic", (e, t) => e.TensorAsinh(t), (e, t) => e.TensorAsinh(t),
            ParityTol.Ulp(64, 1e-6), OpInput.Rand(8200, s, -4.0, 4.0));
        yield return U("TensorExpm1", "arithmetic", (e, t) => e.TensorExpm1(t), (e, t) => e.TensorExpm1(t),
            ParityTol.Ulp(64, 1e-6), OpInput.Rand(8201, s, -2.0, 2.0));
        yield return U("TensorLog2", "arithmetic", (e, t) => e.TensorLog2(t), (e, t) => e.TensorLog2(t),
            ParityTol.Ulp(64, 1e-6), OpInput.RandPositive(8202, s, 0.1, 8.0));
        yield return U("TensorRsqrt", "arithmetic", (e, t) => e.TensorRsqrt(t), (e, t) => e.TensorRsqrt(t),
            ParityTol.Ulp(16, 1e-6), OpInput.RandPositive(8203, s, 0.01, 8.0));
        yield return U("TensorEntr", "special", (e, t) => e.TensorEntr(t), (e, t) => e.TensorEntr(t),
            ParityTol.Ulp(64, 1e-6), OpInput.RandPositive(8204, s, 0.01, 3.0));

        var logitInput = OpInput.Rand(8205, s, 0.05, 0.95);
        yield return U("TensorLogit", "special", (e, t) => e.TensorLogit(t), (e, t) => e.TensorLogit(t),
            ParityTol.Ulp(64, 1e-6), logitInput);
        var logitClamped = OpInput.Rand(8206, s, 0.0, 1.0);
        yield return new OpCase("TensorLogit[4,8;eps0.1]", "special",
            e => e.TensorLogit(logitClamped.F(), 0.1), e => e.TensorLogit(logitClamped.D(), 0.1),
            ParityTol.Ulp(64, 1e-6), opMethod: "TensorLogit");

        // Special functions: series / asymptotic expansions, a few hundred ULP as the existing special cases.
        yield return U("TensorAiryAi", "special", (e, t) => e.TensorAiryAi(t), (e, t) => e.TensorAiryAi(t),
            ParityTol.Ulp(256, 1e-5), OpInput.Rand(8207, s, -4.0, 4.0));
        yield return U("TensorBesselJ1", "special", (e, t) => e.TensorBesselJ1(t), (e, t) => e.TensorBesselJ1(t),
            ParityTol.Ulp(256, 1e-5), OpInput.Rand(8208, s, -8.0, 8.0));
        yield return U("TensorModifiedBesselI1", "special", (e, t) => e.TensorModifiedBesselI1(t), (e, t) => e.TensorModifiedBesselI1(t),
            ParityTol.Ulp(256, 1e-5), OpInput.Rand(8209, s, -5.0, 5.0));
        yield return U("TensorScaledModifiedBesselK1", "special", (e, t) => e.TensorScaledModifiedBesselK1(t), (e, t) => e.TensorScaledModifiedBesselK1(t),
            ParityTol.Ulp(256, 1e-5), OpInput.RandPositive(8210, s, 0.1, 8.0));
        yield return U("TensorSphericalBesselJ0", "special", (e, t) => e.TensorSphericalBesselJ0(t), (e, t) => e.TensorSphericalBesselJ0(t),
            ParityTol.Ulp(256, 1e-5), OpInput.Rand(8211, s, -10.0, 10.0));

        var igammaA = OpInput.RandPositive(8212, s, 0.5, 4.0);
        var igammaX = OpInput.RandPositive(8213, s, 0.1, 6.0);
        yield return B("TensorIgammac", "special", (e, a, x) => e.TensorIgammac(a, x), (e, a, x) => e.TensorIgammac(a, x),
            ParityTol.Ulp(256, 1e-5), igammaA, igammaX);

        // Orthogonal polynomials: the degree is structural metadata, truncated to an integer by the op.
        var degrees = OpInput.FixedFrom(Enumerable.Range(0, 32).Select(i => (double)(i % 8)).ToArray(), s);
        var chebyshevX = OpInput.Rand(8214, s, -1.0, 1.0);
        yield return B("TensorChebyshevPolynomialT", "special",
            (e, x, n) => e.TensorChebyshevPolynomialT(x, n), (e, x, n) => e.TensorChebyshevPolynomialT(x, n),
            ParityTol.Ulp(256, 1e-5), chebyshevX, degrees);
        var shiftedX = OpInput.Rand(8215, s, 0.0, 1.0);
        yield return B("TensorShiftedChebyshevPolynomialV", "special",
            (e, x, n) => e.TensorShiftedChebyshevPolynomialV(x, n), (e, x, n) => e.TensorShiftedChebyshevPolynomialV(x, n),
            ParityTol.Ulp(256, 1e-5), shiftedX, degrees);

        // Binary elementwise with the edge values each op defines: ties, signed zeros, NaN operands.
        var tieLeft = OpInput.From(new[] { -1.0, 0.0, 2.5, 3.0, -0.0, 7.0, -2.0, 4.0 }, new[] { 8 });
        var tieRight = OpInput.From(new[] { -1.0, 1.0, 2.0, 3.0, 0.0, 6.5, -3.0, 4.5 }, new[] { 8 });
        yield return B("TensorLessEqual", "comparison", (e, a, b) => e.TensorLessEqual(a, b), (e, a, b) => e.TensorLessEqual(a, b),
            ParityTol.Exact, tieLeft, tieRight);

        var heavisideInput = OpInput.From(new[] { -2.0, -0.0, 0.0, 0.5, 3.0, -0.25, 0.0, 1.0 }, new[] { 8 });
        var heavisideValues = OpInput.From(new[] { 0.3, 0.7, 0.5, 0.9, 0.1, 0.2, -0.4, 0.6 }, new[] { 8 });
        yield return B("TensorHeaviside", "comparison", (e, x, v) => e.TensorHeaviside(x, v), (e, x, v) => e.TensorHeaviside(x, v),
            ParityTol.Exact, heavisideInput, heavisideValues);

        var fmaxLeft = OpInput.From(new[] { 1.0, double.NaN, -3.0, 2.0, double.NaN, -0.5, 4.0, 0.0 }, new[] { 8 });
        var fmaxRight = OpInput.From(new[] { 2.0, 5.0, double.NaN, 2.0, -1.0, -0.75, 3.0, 0.25 }, new[] { 8 });
        yield return B("TensorFmax", "arithmetic", (e, a, b) => e.TensorFmax(a, b), (e, a, b) => e.TensorFmax(a, b),
            ParityTol.Exact, fmaxLeft, fmaxRight);

        var addcdivInput = OpInput.Rand(8216, s);
        var addcdivNumerator = OpInput.Rand(8217, s);
        var addcdivDenominator = OpInput.Rand(8218, s, 0.5, 2.0);
        yield return new OpCase("TensorAddcdiv[4,8;v0.5]", "arithmetic",
            e => e.TensorAddcdiv(addcdivInput.F(), addcdivNumerator.F(), addcdivDenominator.F(), 0.5),
            e => e.TensorAddcdiv(addcdivInput.D(), addcdivNumerator.D(), addcdivDenominator.D(), 0.5),
            ParityTol.Ulp(8, 1e-6), opMethod: "TensorAddcdiv");

        // Integer-only ops: Tensor<int> operands, projected to float through the index lookup (an int-to-float
        // graph, which inference capture refuses).
        Tensor<int> OrLeft() => new Tensor<int>(new[] { 0, 1, 2, 5, 8, 12, 3, 15, 6, 9, 10, 4 }, new[] { 3, 4 });
        Tensor<int> OrRight() => new Tensor<int>(new[] { 0, 2, 2, 10, 7, 3, 12, 0, 9, 6, 5, 11 }, new[] { 3, 4 });
        yield return new OpCase("TensorBitwiseOr[3,4;int]", "integer",
            e => ProjectIndices(e, e.TensorBitwiseOr(OrLeft(), OrRight()), 16),
            e => ProjectIndicesDouble(e, e.TensorBitwiseOr(OrLeft(), OrRight()), 16),
            ParityTol.Exact, opMethod: "TensorBitwiseOr", gpuMinimumKernelLaunches: 2,
            graphCaptureExpectation: GraphCaptureExpectation.MixedElementTypes);

        Tensor<int> GcdLeft() => new Tensor<int>(new[] { 0, 12, 18, 7, 30, 9, 0, 21, 16, 25, 14, 27 }, new[] { 3, 4 });
        Tensor<int> GcdRight() => new Tensor<int>(new[] { 5, 8, 27, 13, 12, 0, 0, 14, 24, 15, 28, 18 }, new[] { 3, 4 });
        yield return new OpCase("TensorGcd[3,4;int]", "integer",
            e => ProjectIndices(e, e.TensorGcd(GcdLeft(), GcdRight()), 32),
            e => ProjectIndicesDouble(e, e.TensorGcd(GcdLeft(), GcdRight()), 32),
            ParityTol.Exact, opMethod: "TensorGcd", gpuMinimumKernelLaunches: 2,
            graphCaptureExpectation: GraphCaptureExpectation.MixedElementTypes);

        // A real input has angle 0 (non-negative, including -0.0) or pi (negative).
        var angleInput = OpInput.From(new[] { -2.0, -0.0, 0.0, 0.5, 3.0, -0.25, -7.0, 1.0 }, new[] { 8 });
        yield return new OpCase("TensorAngle[8;real]", "complex",
            e => e.TensorAngle(angleInput.F()), e => e.TensorAngle(angleInput.D()),
            ParityTol.Ulp(1, 0.0), opMethod: "TensorAngle",
            graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);
    }

    private static IEnumerable<OpCase> CoverageBatchBStructured()
    {
        // RoPE (GPT-J interleaving): input [batch, seq, headDim], cos/sin cached [maxPos, headDim/2].
        var ropeInput = OpInput.Rand(8230, new[] { 2, 4, 8 });
        var ropeCos = OpInput.Rand(8231, new[] { 6, 4 });
        var ropeSin = OpInput.Rand(8232, new[] { 6, 4 });
        yield return new OpCase("ApplyRoPEInterleaved[2,4,8;start2]", "attention",
            e => e.ApplyRoPEInterleaved(ropeInput.F(), ropeCos.F(), ropeSin.F(), 2),
            e => e.ApplyRoPEInterleaved(ropeInput.D(), ropeCos.D(), ropeSin.D(), 2),
            ParityTol.Ulp(16, 1e-6), opMethod: "ApplyRoPEInterleaved");

        var dwInput = OpInput.Rand(8233, new[] { 1, 4, 8, 8 });
        var dwKernel = OpInput.Rand(8234, new[] { 4, 1, 3, 3 });
        var dwGamma = OpInput.Rand(8235, new[] { 4 }, 0.5, 1.5);
        var dwBeta = OpInput.Rand(8236, new[] { 4 }, -0.2, 0.2);
        var dwMean = OpInput.Rand(8237, new[] { 4 }, -0.3, 0.3);
        var dwVariance = OpInput.RandPositive(8238, new[] { 4 }, 0.5, 2.0);
        yield return new OpCase("DepthwiseConv2DBatchNorm[1,4,8,8;k3;relu]", "conv",
            e => e.DepthwiseConv2DBatchNorm(dwInput.F(), dwKernel.F(), new[] { 1, 1 }, new[] { 1, 1 },
                dwGamma.F(), dwBeta.F(), dwMean.F(), dwVariance.F(), 1e-5, FusedActivationType.ReLU),
            e => e.DepthwiseConv2DBatchNorm(dwInput.D(), dwKernel.D(), new[] { 1, 1 }, new[] { 1, 1 },
                dwGamma.D(), dwBeta.D(), dwMean.D(), dwVariance.D(), 1e-5, FusedActivationType.ReLU),
            ParityTol.Accum(1e-3), opMethod: "DepthwiseConv2DBatchNorm");
        yield return new OpCase("DepthwiseConv2DBatchNorm[1,4,8,8;k3;s2;none]", "conv",
            e => e.DepthwiseConv2DBatchNorm(dwInput.F(), dwKernel.F(), new[] { 2, 2 }, new[] { 0, 0 },
                dwGamma.F(), dwBeta.F(), dwMean.F(), dwVariance.F(), 1e-5, FusedActivationType.None),
            e => e.DepthwiseConv2DBatchNorm(dwInput.D(), dwKernel.D(), new[] { 2, 2 }, new[] { 0, 0 },
                dwGamma.D(), dwBeta.D(), dwMean.D(), dwVariance.D(), 1e-5, FusedActivationType.None),
            ParityTol.Accum(1e-3), opMethod: "DepthwiseConv2DBatchNorm");

        // Fractional flows keep every destination off the integer grid, so float and double agree on its cell.
        var splatGrad = OpInput.Rand(8239, new[] { 1, 2, 4, 4 });
        var splatInput = OpInput.Rand(8240, new[] { 1, 2, 4, 4 });
        var splatFlow = OpInput.Rand(8241, new[] { 1, 2, 4, 4 }, -1.4, 1.4);
        yield return new OpCase("ForwardSplatBackwardInput[1,2,4,4;normalize]", "warp",
            e => e.ForwardSplatBackwardInput(splatGrad.F(), splatInput.F(), splatFlow.F(), true),
            e => e.ForwardSplatBackwardInput(splatGrad.D(), splatInput.D(), splatFlow.D(), true),
            ParityTol.Accum(1e-3), opMethod: "ForwardSplatBackwardInput",
            graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("ForwardSplatBackwardInput[1,2,4,4;sum]", "warp",
            e => e.ForwardSplatBackwardInput(splatGrad.F(), splatInput.F(), splatFlow.F(), false),
            e => e.ForwardSplatBackwardInput(splatGrad.D(), splatInput.D(), splatFlow.D(), false),
            ParityTol.Accum(1e-3), opMethod: "ForwardSplatBackwardInput",
            graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        var corrFirst = OpInput.Rand(8242, new[] { 1, 3, 5, 5 });
        var corrSecond = OpInput.Rand(8243, new[] { 1, 3, 5, 5 });
        yield return new OpCase("PartialCorrelationVolume[1,3,5,5;r1]", "warp",
            e => e.PartialCorrelationVolume(corrFirst.F(), corrSecond.F(), 1),
            e => e.PartialCorrelationVolume(corrFirst.D(), corrSecond.D(), 1),
            ParityTol.Accum(1e-3), opMethod: "PartialCorrelationVolume");

        var pool3d = OpInput.Rand(8244, new[] { 1, 2, 4, 6, 5 });
        yield return new OpCase("TensorAdaptiveAvgPool3D[1,2,4,6,5->2,3,2]", "pool",
            e => e.TensorAdaptiveAvgPool3D(pool3d.F(), new[] { 2, 3, 2 }),
            e => e.TensorAdaptiveAvgPool3D(pool3d.D(), new[] { 2, 3, 2 }),
            ParityTol.Accum(1e-3), opMethod: "TensorAdaptiveAvgPool3D",
            graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);

        var baddInput = OpInput.Rand(8245, new[] { 2, 3, 4 });
        var baddLeft = OpInput.Rand(8246, new[] { 2, 3, 5 });
        var baddRight = OpInput.Rand(8247, new[] { 2, 5, 4 });
        yield return new OpCase("TensorBaddbmm[2,3,5x2,5,4;b0.5;a1.5]", "matmul",
            e => e.TensorBaddbmm(baddInput.F(), baddLeft.F(), baddRight.F(), 0.5, 1.5),
            e => e.TensorBaddbmm(baddInput.D(), baddLeft.D(), baddRight.D(), 0.5, 1.5),
            ParityTol.Accum(1e-3), opMethod: "TensorBaddbmm");

        // Gathered through an int index tensor (TensorTake), which inference capture refuses.
        var combinationsInput = OpInput.Rand(8248, new[] { 5 });
        yield return new OpCase("TensorCombinations[5;r2]", "shape",
            e => e.TensorCombinations(combinationsInput.F(), 2),
            e => e.TensorCombinations(combinationsInput.D(), 2),
            ParityTol.Exact, opMethod: "TensorCombinations",
            graphCaptureExpectation: GraphCaptureExpectation.MixedElementTypes);
        yield return new OpCase("TensorCombinations[4;r2;replacement]", "shape",
            e => e.TensorCombinations(OpInput.Rand(8249, new[] { 4 }).F(), 2, true),
            e => e.TensorCombinations(OpInput.Rand(8249, new[] { 4 }).D(), 2, true),
            ParityTol.Exact, opMethod: "TensorCombinations",
            graphCaptureExpectation: GraphCaptureExpectation.MixedElementTypes);

        var corrcoefInput = OpInput.Rand(8250, new[] { 3, 8 });
        yield return new OpCase("TensorCorrcoef[3,8]", "statistics",
            e => e.TensorCorrcoef(corrcoefInput.F()), e => e.TensorCorrcoef(corrcoefInput.D()),
            ParityTol.Accum(1e-3), opMethod: "TensorCorrcoef");

        var diagflatInput = OpInput.Rand(8251, new[] { 2, 3 });
        yield return new OpCase("TensorDiagflat[2,3;offset1]", "linalg",
            e => e.TensorDiagflat(diagflatInput.F(), 1), e => e.TensorDiagflat(diagflatInput.D(), 1),
            ParityTol.Exact, opMethod: "TensorDiagflat",
            graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);
        yield return new OpCase("TensorDiagflat[2,3;offset-2]", "linalg",
            e => e.TensorDiagflat(diagflatInput.F(), -2), e => e.TensorDiagflat(diagflatInput.D(), -2),
            ParityTol.Exact, opMethod: "TensorDiagflat",
            graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);

        var nanData = Enumerable.Range(0, 24).Select(i => i % 5 == 2 ? double.NaN : (i % 7) * 0.375 - 1.0).ToArray();
        var nanInput = OpInput.From(nanData, new[] { 4, 6 });
        yield return new OpCase("TensorNanSum[4,6;ax1]", "reduction",
            e => e.TensorNanSum(nanInput.F(), new[] { 1 }), e => e.TensorNanSum(nanInput.D(), new[] { 1 }),
            ParityTol.Accum(1e-4), opMethod: "TensorNanSum");
        yield return new OpCase("TensorNanSum[4,6;all]", "reduction",
            e => e.TensorNanSum(nanInput.F()), e => e.TensorNanSum(nanInput.D()),
            ParityTol.Accum(1e-4), opMethod: "TensorNanSum");

        var marginInput = OpInput.Rand(8252, new[] { 4, 8 }, -3.0, 3.0);
        var marginTarget = OpInput.FixedFrom(
            Enumerable.Range(0, 32).Select(i => (i * 7) % 3 == 0 ? 1.0 : -1.0).ToArray(), new[] { 4, 8 });
        yield return new OpCase("TensorSoftMarginLoss[4,8;mean]", "loss",
            e => e.TensorSoftMarginLoss(marginInput.F(), marginTarget.F()),
            e => e.TensorSoftMarginLoss(marginInput.D(), marginTarget.D()),
            ParityTol.Accum(1e-4), opMethod: "TensorSoftMarginLoss");
        yield return new OpCase("TensorSoftMarginLoss[4,8;none]", "loss",
            e => e.TensorSoftMarginLoss(marginInput.F(), marginTarget.F(), LossReduction.None),
            e => e.TensorSoftMarginLoss(marginInput.D(), marginTarget.D(), LossReduction.None),
            ParityTol.Ulp(64, 1e-6), opMethod: "TensorSoftMarginLoss");

        // Diagonally dominant systems, so the Thomas recurrence is well conditioned on every engine.
        var triLower = OpInput.Rand(8253, new[] { 2, 5 });
        var triDiagonal = OpInput.Rand(8254, new[] { 2, 6 }, 3.0, 4.0);
        var triUpper = OpInput.Rand(8255, new[] { 2, 5 });
        var triRhs = OpInput.Rand(8256, new[] { 2, 6 });
        yield return new OpCase("TensorTridiagonalSolve[2,6]", "linalg",
            e => e.TensorTridiagonalSolve(triLower.F(), triDiagonal.F(), triUpper.F(), triRhs.F()),
            e => e.TensorTridiagonalSolve(triLower.D(), triDiagonal.D(), triUpper.D(), triRhs.D()),
            ParityTol.Accum(1e-4), opMethod: "TensorTridiagonalSolve");

        var unflattenInput = OpInput.Rand(8257, new[] { 4, 12 });
        yield return new OpCase("TensorUnflatten[4,12;dim1;3,-1]", "shape",
            e => e.TensorUnflatten(unflattenInput.F(), 1, new[] { 3, -1 }),
            e => e.TensorUnflatten(unflattenInput.D(), 1, new[] { 3, -1 }),
            ParityTol.Exact, opMethod: "TensorUnflatten")
        { GpuProbeExpectation = GpuProbeExpectation.MetadataOnly };

        var weightDirection = OpInput.Rand(8258, new[] { 4, 6 });
        var weightGain = OpInput.Rand(8259, new[] { 4 }, 0.5, 2.0);
        yield return new OpCase("TensorWeightNorm[4,6]", "norm",
            e => e.TensorWeightNorm(weightDirection.F(), weightGain.F()),
            e => e.TensorWeightNorm(weightDirection.D(), weightGain.D()),
            ParityTol.Accum(1e-4), opMethod: "TensorWeightNorm");
        var convDirection = OpInput.Rand(8260, new[] { 3, 2, 2, 2 });
        var convGain = OpInput.Rand(8261, new[] { 3 }, 0.5, 2.0);
        yield return new OpCase("TensorWeightNorm[3,2,2,2]", "norm",
            e => e.TensorWeightNorm(convDirection.F(), convGain.F()),
            e => e.TensorWeightNorm(convDirection.D(), convGain.D()),
            ParityTol.Accum(1e-4), opMethod: "TensorWeightNorm");

        var gruInput = OpInput.Rand(8262, new[] { 2, 3 });
        var gruHidden = OpInput.Rand(8263, new[] { 2, 4 });
        var gruWih = OpInput.Rand(8264, new[] { 12, 3 }, -0.5, 0.5);
        var gruWhh = OpInput.Rand(8265, new[] { 12, 4 }, -0.5, 0.5);
        var gruBih = OpInput.Rand(8266, new[] { 12 }, -0.2, 0.2);
        var gruBhh = OpInput.Rand(8267, new[] { 12 }, -0.2, 0.2);
        yield return new OpCase("TensorGruCell[2,3;h4;bias]", "recurrent",
            e => e.TensorGruCell(gruInput.F(), gruHidden.F(), gruWih.F(), gruWhh.F(), gruBih.F(), gruBhh.F()),
            e => e.TensorGruCell(gruInput.D(), gruHidden.D(), gruWih.D(), gruWhh.D(), gruBih.D(), gruBhh.D()),
            ParityTol.Accum(1e-4), opMethod: "TensorGruCell");
        yield return new OpCase("TensorGruCell[2,3;h4;nobias]", "recurrent",
            e => e.TensorGruCell(gruInput.F(), gruHidden.F(), gruWih.F(), gruWhh.F()),
            e => e.TensorGruCell(gruInput.D(), gruHidden.D(), gruWih.D(), gruWhh.D()),
            ParityTol.Accum(1e-4), opMethod: "TensorGruCell");

        yield return new OpCase("TensorKaiserWindow[16;periodic;b12]", "audio",
            e => e.TensorKaiserWindow<float>(16), e => e.TensorKaiserWindow<double>(16),
            ParityTol.Ulp(256, 1e-6), opMethod: "TensorKaiserWindow",
            graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
        yield return new OpCase("TensorKaiserWindow[9;symmetric;b5]", "audio",
            e => e.TensorKaiserWindow<float>(9, false, 5.0), e => e.TensorKaiserWindow<double>(9, false, 5.0),
            ParityTol.Ulp(256, 1e-6), opMethod: "TensorKaiserWindow",
            graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
    }

    // Samplers draw from each backend's own generator, so a case compares a draw only where it is determined by the
    // parameters (a degenerate distribution) or projects it onto an invariant every valid draw satisfies.
    private static IEnumerable<OpCase> CoverageBatchBRandom()
    {
        // p in {0, 1}: every draw is exactly 0 or the count.
        var binomialCount = OpInput.FixedFrom(new[] { 0.0, 1.0, 5.0, 12.0, 7.0, 3.0, 20.0, 9.0 }, new[] { 2, 4 });
        var binomialProbability = OpInput.FixedFrom(new[] { 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0 }, new[] { 2, 4 });
        yield return new OpCase("TensorBinomial[2,4;p0or1]", "random",
            e => e.TensorBinomial(binomialCount.F(), binomialProbability.F(), 8270),
            e => e.TensorBinomial(binomialCount.D(), binomialProbability.D(), 8270),
            ParityTol.Exact, opMethod: "TensorBinomial",
            graphCaptureExpectation: GraphCaptureExpectation.HostBoundary)
        { GpuReadbackContract = GpuReadbackContract.ElementValidation };
        // A genuine draw: every Binomial(n, p) sample is a whole number in [0, n].
        var drawCount = OpInput.FixedFrom(Enumerable.Range(0, 64).Select(i => (double)(i % 4 == 0 ? 40 : 1 + i % 9)).ToArray(), new[] { 64 });
        var drawProbability = OpInput.FixedFrom(Enumerable.Range(0, 64).Select(i => 0.05 + (i % 10) * 0.1).ToArray(), new[] { 64 });
        yield return new OpCase("TensorBinomial[64;draw-invariant]", "random",
            e => GapBValidateCounts(e, e.TensorBinomial(drawCount.F(), drawProbability.F(), 8271), drawCount.F()),
            e => GapBValidateCounts(e, e.TensorBinomial(drawCount.D(), drawProbability.D(), 8271), drawCount.D()),
            ParityTol.Exact, opMethod: "TensorBinomial", gpuMinimumKernelLaunches: 2,
            graphCaptureExpectation: GraphCaptureExpectation.HostBoundary)
        { GpuReadbackContract = GpuReadbackContract.ElementValidation };

        var zeroRates = OpInput.FixedFrom(new double[8], new[] { 2, 4 });
        yield return new OpCase("TensorPoisson[2,4;rate0]", "random",
            e => e.TensorPoisson(zeroRates.F(), 8272), e => e.TensorPoisson(zeroRates.D(), 8272),
            ParityTol.Exact, opMethod: "TensorPoisson",
            graphCaptureExpectation: GraphCaptureExpectation.HostBoundary)
        { GpuReadbackContract = GpuReadbackContract.ElementValidation };
        // Knuth below rate 10, PTRS above: every sample is a non-negative whole number.
        var poissonRates = OpInput.FixedFrom(Enumerable.Range(0, 64).Select(i => i % 3 == 0 ? 25.0 + i : 0.25 * i).ToArray(), new[] { 64 });
        yield return new OpCase("TensorPoisson[64;draw-invariant]", "random",
            e => GapBValidateCounts(e, e.TensorPoisson(poissonRates.F(), 8273), null),
            e => GapBValidateCounts(e, e.TensorPoisson(poissonRates.D(), 8273), null),
            ParityTol.Exact, opMethod: "TensorPoisson", gpuMinimumKernelLaunches: 2,
            graphCaptureExpectation: GraphCaptureExpectation.HostBoundary)
        { GpuReadbackContract = GpuReadbackContract.ElementValidation };

        // std = 0: mean + 0 * epsilon is the mean exactly.
        var normalMean = OpInput.Rand(8274, new[] { 4, 8 });
        var normalStd = OpInput.FixedFrom(new double[32], new[] { 4, 8 });
        yield return new OpCase("TensorNormal[4,8;std0]", "random",
            e => e.TensorNormal(normalMean.F(), normalStd.F(), 8275),
            e => e.TensorNormal(normalMean.D(), normalStd.D(), 8275),
            ParityTol.Exact, opMethod: "TensorNormal",
            graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);

        // sigma = 0: every draw is the median.
        yield return new OpCase("TensorCauchy[4,8;sigma0]", "random",
            e => e.TensorCauchy<float>(new[] { 4, 8 }, 1.5, 0.0, 8276),
            e => e.TensorCauchy<double>(new[] { 4, 8 }, 1.5, 0.0, 8276),
            ParityTol.Exact, opMethod: "TensorCauchy",
            graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);

        var randLikeTemplate = OpInput.Rand(8277, new[] { 4, 8 });
        yield return new OpCase("TensorRandLike[4,8;range-invariant]", "random",
            e => ValidateUnitInterval(e, e.TensorRandLike(randLikeTemplate.F(), 8278)),
            e => ValidateUnitInterval(e, e.TensorRandLike(randLikeTemplate.D(), 8278)),
            ParityTol.Exact, opMethod: "TensorRandLike", gpuMinimumKernelLaunches: 2,
            graphCaptureExpectation: GraphCaptureExpectation.HostBoundary);

        // A permutation of 0..n-1 holds each of those values exactly once.
        yield return new OpCase("TensorRandperm[37;value-counts]", "random",
            e => GapBValueCounts(e, e.TensorRandperm<float>(37, 8279)),
            e => GapBValueCounts(e, e.TensorRandperm<double>(37, 8279)),
            ParityTol.Exact, opMethod: "TensorRandperm", gpuMinimumKernelLaunches: 2,
            graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);

        // One-hot rows with replacement: every draw picks the hot category.
        var oneHot = OpInput.FixedFrom(new[]
        {
            0.0, 0.0, 3.0, 0.0, 0.0,
            1.0, 0.0, 0.0, 0.0, 0.0,
        }, new[] { 2, 5 });
        yield return new OpCase("TensorMultinomial[2,5;onehot;replacement]", "random",
            e => e.TensorMultinomial(oneHot.F(), 4, true, 8280),
            e => e.TensorMultinomial(oneHot.D(), 4, true, 8280),
            ParityTol.Exact, opMethod: "TensorMultinomial",
            graphCaptureExpectation: GraphCaptureExpectation.HostBoundary)
        { GpuReadbackContract = GpuReadbackContract.ElementValidation };
        // Without replacement, k draws from k positive categories are those categories in some order.
        var threeHot = OpInput.FixedFrom(new[]
        {
            0.0, 1.0, 2.0, 0.0, 0.5,
            4.0, 0.0, 1.0, 1.0, 0.0,
        }, new[] { 2, 5 });
        yield return new OpCase("TensorMultinomial[2,5;3of3;sorted]", "random",
            e => GapBSorted(e, e.TensorMultinomial(threeHot.F(), 3, false, 8281)),
            e => GapBSorted(e, e.TensorMultinomial(threeHot.D(), 3, false, 8281)),
            ParityTol.Exact, opMethod: "TensorMultinomial", gpuMinimumKernelLaunches: 2,
            graphCaptureExpectation: GraphCaptureExpectation.HostBoundary)
        { GpuReadbackContract = GpuReadbackContract.ElementValidation };
    }

    // Values sorted ascending along the last axis.
    private static Tensor<T> GapBSorted<T>(IEngine engine, Tensor<T> values)
    {
        // Nothing is disposed here: under a recording tape (the tape-gradient run) these tensors are the tape's inputs and
        // saved state, read and released by the harness after the backward. A device engine frees a disposed tensor's
        // buffer at once, so disposing them broke that read on the GPU only.
        var (sorted, _) = engine.TensorSort(values, -1, false);
        return sorted;
    }

    // How many elements of a length-n vector equal each of 0..n-1 (a 0/1 comparison matrix summed per value).
    private static Tensor<T> GapBValueCounts<T>(IEngine engine, Tensor<T> values)
    {
        // Non-differentiable validation helper over random draws: suppress tape recording so CPU (System.Random) and
        // GPU (Philox) streams are not compared by content key as synthetic tape leaves.
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        int n = values.Length;
        var targets = Enumerable.Range(0, n).Select(i => ops.FromDouble(i)).ToArray();
        // Nothing is disposed here: under a recording tape (the tape-gradient run) these tensors are the tape's inputs and
        // saved state, read and released by the harness after the backward. A device engine frees a disposed tensor's
        // buffer at once, so disposing them broke that read on the GPU only.
        var column = engine.Reshape(values, new[] { n, 1 });
        var columns = engine.TensorBroadcastTo(column, new[] { n, n });
        var row = new Tensor<T>(targets, new[] { 1, n });
        var rows = engine.TensorBroadcastTo(row, new[] { n, n });
        var difference = engine.TensorSubtract(columns, rows);
        var distance = engine.TensorAbs(difference);
        var hits = engine.TensorLessThan(distance, ops.FromDouble(0.5));
        return engine.ReduceSum(hits, new[] { 0 });
    }

    // 0 where a draw is a non-negative whole number (no more than its count when one is given), positive otherwise.
    private static Tensor<T> GapBValidateCounts<T>(IEngine engine, Tensor<T> draws, Tensor<T>? counts)
    {
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        // Nothing is disposed here: under a recording tape (the tape-gradient run) these tensors are the tape's inputs and
        // saved state, read and released by the harness after the backward. A device engine frees a disposed tensor's
        // buffer at once, so disposing them broke that read on the GPU only.
        var negative = engine.TensorLessThan(draws, ops.Zero);
        var floor = engine.TensorFloor(draws);
        var fraction = engine.TensorSubtract(draws, floor);
        var invalid = engine.TensorAdd(negative, fraction);
        if (counts is null) return invalid;
        var above = engine.TensorGreaterThan(draws, counts);
        return engine.TensorAdd(invalid, above);
    }
}
#endif
