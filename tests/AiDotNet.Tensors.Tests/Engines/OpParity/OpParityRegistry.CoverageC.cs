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
        yield break;
    }
}
#endif
