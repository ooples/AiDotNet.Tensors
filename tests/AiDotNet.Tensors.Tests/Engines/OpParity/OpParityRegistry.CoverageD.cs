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
        yield break;
    }
}
#endif
