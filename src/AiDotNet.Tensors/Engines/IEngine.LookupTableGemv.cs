// Copyright (c) CrowdTrainer LLC. All rights reserved.
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial interface IEngine
{
    /// <summary>
    /// Computes a lookup-table matrix-vector product without materializing the dense weight matrix:
    /// <c>y[m] = rowScales[m] * sum_t dot(codebook[packedIndices[m, t], :], input[t * vecDim .. min((t + 1) * vecDim, inFeatures)])</c>.
    /// </summary>
    /// <typeparam name="T">The numeric element type.</typeparam>
    /// <param name="input">Input vector with shape <c>[inFeatures]</c> or <c>[1, inFeatures]</c>.</param>
    /// <param name="packedIndices">Byte codebook indices with shape <c>[outFeatures, ceil(inFeatures / vecDim)]</c>.</param>
    /// <param name="codebook">Lookup codebook with shape <c>[codebookSize, vecDim]</c> (or <c>[codebookSize]</c> when <paramref name="vecDim"/> is 1).</param>
    /// <param name="rowScales">Per-row output scales with shape <c>[outFeatures]</c>.</param>
    /// <param name="outFeatures">Number of output features (rows).</param>
    /// <param name="inFeatures">Number of input features (columns).</param>
    /// <param name="vecDim">Vector dimension per codebook entry (&gt;= 1). Defaults to 1.</param>
    /// <returns>Output tensor with shape <c>[outFeatures]</c> or <c>[1, outFeatures]</c> matching <paramref name="input"/> rank.</returns>
    Tensor<T> TensorLookupTableGemv<T>(
        Tensor<T> input,
        Tensor<byte> packedIndices,
        Tensor<T> codebook,
        Tensor<T> rowScales,
        int outFeatures,
        int inFeatures,
        int vecDim = 1);
}
