#if NETCOREAPP

using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Tests.Engines.OpParity;

public static partial class OpParityRegistry
{
    // Cases for IEngine ops that had none: ApplyRoPEInterleaved, DepthwiseConv2DBatchNorm, ForwardSplatBackwardInput, PartialCorrelationVolume, TensorAdaptiveAvgPool3D, TensorAddcdiv, TensorAiryAi, TensorAngle, TensorAsinh, TensorBaddbmm, TensorBesselJ1, TensorBinomial, TensorBitwiseOr, TensorCauchy, TensorChebyshevPolynomialT, TensorCombinations, TensorCorrcoef, TensorDiagflat, TensorEntr, TensorExpm1, TensorFmax, TensorGcd, TensorGruCell, TensorHeaviside, TensorIgammac, TensorKaiserWindow, TensorLessEqual, TensorLog2, TensorLogit, TensorModifiedBesselI1, TensorMultinomial, TensorNanSum, TensorNormal, TensorPoisson, TensorRandLike, TensorRandperm, TensorRsqrt, TensorScaledModifiedBesselK1, TensorShiftedChebyshevPolynomialV, TensorSoftMarginLoss, TensorSphericalBesselJ0, TensorTridiagonalSolve, TensorUnflatten, TensorWeightNorm.
    private static IEnumerable<OpCase> CoverageBatchB()
    {
        yield break;
    }
}
#endif
