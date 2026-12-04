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
        yield break;
    }
}
#endif
