#nullable disable
using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Operators;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Provides CPU implementations of mesh convolution operations for 3D surface learning.
/// </summary>
/// <remarks>
/// <para>
/// This class implements vectorized mesh convolution algorithms including:
/// - Spiral convolution for irregular mesh connectivity
/// - Diffusion convolution using heat equation on surfaces
/// - Mesh Laplacian computation for geometry-aware processing
/// </para>
/// <para>
/// All operations are optimized using SIMD vectorization via System.Numerics.Vector
/// where applicable, and parallel processing for batch operations.
/// </para>
/// </remarks>
public static class MeshConvolutionOperations
{
    #region Spiral Convolution

    /// <summary>
    /// Performs spiral convolution on mesh vertex features.
    /// </summary>
    /// <typeparam name="T">The numeric type of tensor elements.</typeparam>
    /// <param name="vertexFeatures">Input vertex features [numVertices, inputChannels].</param>
    /// <param name="spiralIndices">Spiral neighbor indices [numVertices, spiralLength].</param>
    /// <param name="weights">Convolution weights [outputChannels, inputChannels * spiralLength].</param>
    /// <param name="biases">Bias values [outputChannels].</param>
    /// <returns>Output vertex features [numVertices, outputChannels].</returns>
    /// <remarks>
    /// <para>
    /// The algorithm:
    /// 1. For each vertex, gather features from neighbors in spiral order
    /// 2. Concatenate gathered features into a single vector
    /// 3. Apply linear transformation (matrix multiply with weights)
    /// 4. Add bias
    /// </para>
    /// <para>
    /// Uses SIMD vectorization for the matrix multiplication and parallel processing
    /// across vertices for optimal performance.
    /// </para>
    /// </remarks>
    public static Tensor<T> SpiralConv<T>(
        Tensor<T> vertexFeatures,
        Tensor<int> spiralIndices,
        Tensor<T> weights,
        Tensor<T> biases)
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            ValidateSpiralForward(vertexFeatures, spiralIndices, weights, biases);
        if (typeof(T) == typeof(float))
            return SpiralConvFloat(vertexFeatures, spiralIndices, weights, biases);
        if (typeof(T) == typeof(double))
            return SpiralConvDouble(vertexFeatures, spiralIndices, weights, biases);

        var numOps = MathHelper.GetNumericOperations<T>();
        int numVertices = vertexFeatures._shape[0];
        int inputChannels = vertexFeatures._shape[1];
        int spiralLength = spiralIndices._shape[1];
        int outputChannels = weights._shape[0];
        int gatheredSize = inputChannels * spiralLength;

        var output = new T[numVertices * outputChannels];
        var vertexData = vertexFeatures.ToArray();
        var indicesData = spiralIndices.ToArray();
        using var weightsDataLease = weights.LeaseReadMemory();
        var weightsData = ReadOnlyKernelArray.Of(weightsDataLease.Memory);
        var biasData = biases.ToArray();

        // Process vertices in parallel
        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numVertices, numVertices, v =>
        {
            // Step 1: Gather features from spiral neighbors
            var gathered = new T[gatheredSize];

            for (int s = 0; s < spiralLength; s++)
            {
                int neighborIdx = indicesData[v * spiralLength + s];
                int gatherOffset = s * inputChannels;

                if (neighborIdx >= 0 && neighborIdx < numVertices)
                {
                    // Copy neighbor features
                    for (int c = 0; c < inputChannels; c++)
                    {
                        gathered[gatherOffset + c] = vertexData[neighborIdx * inputChannels + c];
                    }
                }
                // Invalid indices default to zero (already initialized)
            }

            // Step 2: Apply linear transformation with SIMD
            for (int oc = 0; oc < outputChannels; oc++)
            {
                T sum = biasData[oc];
                int weightRowOffset = oc * gatheredSize;

                // Use SIMD for inner product
                int simdWidth = System.Numerics.Vector<float>.Count;
                int i = 0;

                if (typeof(T) == typeof(float))
                {
                    var sumVec = System.Numerics.Vector<float>.Zero;
                    float[] gatheredFloat = (float[])(object)gathered;
                    float[] weightsFloat = (float[])(object)weightsData;

                    for (; i <= gatheredSize - simdWidth; i += simdWidth)
                    {
                        var gVec = new System.Numerics.Vector<float>(gatheredFloat, i);
                        var wVec = new System.Numerics.Vector<float>(weightsFloat, weightRowOffset + i);
                        sumVec += gVec * wVec;
                    }

                    float scalarSum = 0f;
                    for (int j = 0; j < simdWidth; j++)
                    {
                        scalarSum += sumVec[j];
                    }
                    sum = numOps.Add(sum, numOps.FromDouble(scalarSum));
                }
                else if (typeof(T) == typeof(double))
                {
                    var sumVec = System.Numerics.Vector<double>.Zero;
                    double[] gatheredDouble = (double[])(object)gathered;
                    double[] weightsDouble = (double[])(object)weightsData;
                    int simdWidthDouble = System.Numerics.Vector<double>.Count;

                    for (; i <= gatheredSize - simdWidthDouble; i += simdWidthDouble)
                    {
                        var gVec = new System.Numerics.Vector<double>(gatheredDouble, i);
                        var wVec = new System.Numerics.Vector<double>(weightsDouble, weightRowOffset + i);
                        sumVec += gVec * wVec;
                    }

                    double scalarSum = 0.0;
                    for (int j = 0; j < simdWidthDouble; j++)
                    {
                        scalarSum += sumVec[j];
                    }
                    sum = numOps.Add(sum, numOps.FromDouble(scalarSum));
                }

                // Handle remaining elements
                for (; i < gatheredSize; i++)
                {
                    sum = numOps.Add(sum, numOps.Multiply(gathered[i], weightsData[weightRowOffset + i]));
                }

                output[v * outputChannels + oc] = sum;
            }
        });

        return new Tensor<T>(output, [numVertices, outputChannels]);
    }

    /// <summary>
    /// Computes the backward pass for spiral convolution with respect to input features.
    /// </summary>
    /// <typeparam name="T">The numeric type of tensor elements.</typeparam>
    /// <param name="outputGradient">Gradient with respect to output [numVertices, outputChannels].</param>
    /// <param name="spiralIndices">Spiral neighbor indices [numVertices, spiralLength].</param>
    /// <param name="weights">Convolution weights [outputChannels, inputChannels * spiralLength].</param>
    /// <param name="inputChannels">Number of input channels.</param>
    /// <returns>Gradient with respect to input features [numVertices, inputChannels].</returns>
    public static Tensor<T> SpiralConvBackwardInput<T>(
        Tensor<T> outputGradient,
        Tensor<int> spiralIndices,
        Tensor<T> weights,
        int inputChannels)
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            ValidateSpiralBackwardInput(outputGradient, spiralIndices, weights, inputChannels);
        if (typeof(T) == typeof(float))
            return SpiralConvBackwardInputFloat(outputGradient, spiralIndices, weights, inputChannels);
        if (typeof(T) == typeof(double))
            return SpiralConvBackwardInputDouble(outputGradient, spiralIndices, weights, inputChannels);

        var numOps = MathHelper.GetNumericOperations<T>();
        int numVertices = outputGradient._shape[0];
        int outputChannels = outputGradient._shape[1];
        int spiralLength = spiralIndices._shape[1];
        int gatheredSize = inputChannels * spiralLength;

        var inputGrad = new T[numVertices * inputChannels];
        // Per-vertex gradient accumulation via the shared striped lock pool (no per-call alloc).

        var gradData = outputGradient.ToArray();
        var indicesData = spiralIndices.ToArray();
        using var weightsDataLease = weights.LeaseReadMemory();
        var weightsData = ReadOnlyKernelArray.Of(weightsDataLease.Memory);

        // Process vertices in parallel
        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numVertices, numVertices, v =>
        {
            // Compute gradient for gathered features first
            var gatheredGrad = new T[gatheredSize];

            for (int oc = 0; oc < outputChannels; oc++)
            {
                T grad = gradData[v * outputChannels + oc];
                int weightRowOffset = oc * gatheredSize;

                // Use SIMD for gradient computation
                int simdWidth = System.Numerics.Vector<float>.Count;
                int i = 0;

                if (typeof(T) == typeof(float))
                {
                    float gradFloat = (float)(object)grad;
                    var gradVec = new System.Numerics.Vector<float>(gradFloat);
                    float[] gatheredGradFloat = (float[])(object)gatheredGrad;
                    float[] weightsFloat = (float[])(object)weightsData;

                    for (; i <= gatheredSize - simdWidth; i += simdWidth)
                    {
                        var wVec = new System.Numerics.Vector<float>(weightsFloat, weightRowOffset + i);
                        var existingVec = new System.Numerics.Vector<float>(gatheredGradFloat, i);
                        var resultVec = existingVec + gradVec * wVec;
                        resultVec.CopyTo(gatheredGradFloat, i);
                    }
                }
                else if (typeof(T) == typeof(double))
                {
                    double gradDouble = (double)(object)grad;
                    var gradVec = new System.Numerics.Vector<double>(gradDouble);
                    double[] gatheredGradDouble = (double[])(object)gatheredGrad;
                    double[] weightsDouble = (double[])(object)weightsData;
                    int simdWidthDouble = System.Numerics.Vector<double>.Count;

                    for (; i <= gatheredSize - simdWidthDouble; i += simdWidthDouble)
                    {
                        var wVec = new System.Numerics.Vector<double>(weightsDouble, weightRowOffset + i);
                        var existingVec = new System.Numerics.Vector<double>(gatheredGradDouble, i);
                        var resultVec = existingVec + gradVec * wVec;
                        resultVec.CopyTo(gatheredGradDouble, i);
                    }
                }

                // Handle remaining elements
                for (; i < gatheredSize; i++)
                {
                    gatheredGrad[i] = numOps.Add(gatheredGrad[i],
                        numOps.Multiply(grad, weightsData[weightRowOffset + i]));
                }
            }

            // Scatter gradients back to input according to spiral indices
            for (int s = 0; s < spiralLength; s++)
            {
                int neighborIdx = indicesData[v * spiralLength + s];
                int gatherOffset = s * inputChannels;

                if (neighborIdx >= 0 && neighborIdx < numVertices)
                {
                    lock (ScatterLockPool.For(neighborIdx))
                    {
                        for (int c = 0; c < inputChannels; c++)
                        {
                            int inputIdx = neighborIdx * inputChannels + c;
                            inputGrad[inputIdx] = numOps.Add(inputGrad[inputIdx],
                                gatheredGrad[gatherOffset + c]);
                        }
                    }
                }
            }
        });

        return new Tensor<T>(inputGrad, [numVertices, inputChannels]);
    }

    /// <summary>
    /// Computes the backward pass for spiral convolution with respect to weights.
    /// </summary>
    /// <typeparam name="T">The numeric type of tensor elements.</typeparam>
    /// <param name="outputGradient">Gradient with respect to output [numVertices, outputChannels].</param>
    /// <param name="vertexFeatures">Input vertex features from forward pass [numVertices, inputChannels].</param>
    /// <param name="spiralIndices">Spiral neighbor indices [numVertices, spiralLength].</param>
    /// <returns>Gradient with respect to weights [outputChannels, inputChannels * spiralLength].</returns>
    public static Tensor<T> SpiralConvBackwardWeights<T>(
        Tensor<T> outputGradient,
        Tensor<T> vertexFeatures,
        Tensor<int> spiralIndices)
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            ValidateSpiralBackwardWeights(outputGradient, vertexFeatures, spiralIndices);
        if (typeof(T) == typeof(float))
            return SpiralConvBackwardWeightsFloat(outputGradient, vertexFeatures, spiralIndices);
        if (typeof(T) == typeof(double))
            return SpiralConvBackwardWeightsDouble(outputGradient, vertexFeatures, spiralIndices);

        var numOps = MathHelper.GetNumericOperations<T>();
        int numVertices = outputGradient._shape[0];
        int outputChannels = outputGradient._shape[1];
        int inputChannels = vertexFeatures._shape[1];
        int spiralLength = spiralIndices._shape[1];
        int gatheredSize = inputChannels * spiralLength;

        var weightGrad = new T[outputChannels * gatheredSize];
        // Per-output-channel weight-gradient accumulation via the shared striped lock pool (no per-call alloc).

        var gradData = outputGradient.ToArray();
        var vertexData = vertexFeatures.ToArray();
        var indicesData = spiralIndices.ToArray();

        // Process vertices in parallel
        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numVertices, numVertices, v =>
        {
            // Gather features from spiral neighbors
            var gathered = new T[gatheredSize];

            for (int s = 0; s < spiralLength; s++)
            {
                int neighborIdx = indicesData[v * spiralLength + s];
                int gatherOffset = s * inputChannels;

                if (neighborIdx >= 0 && neighborIdx < numVertices)
                {
                    for (int c = 0; c < inputChannels; c++)
                    {
                        gathered[gatherOffset + c] = vertexData[neighborIdx * inputChannels + c];
                    }
                }
            }

            // Compute weight gradient contribution from this vertex
            for (int oc = 0; oc < outputChannels; oc++)
            {
                T grad = gradData[v * outputChannels + oc];
                int weightRowOffset = oc * gatheredSize;

                lock (ScatterLockPool.For(oc))
                {
                    // Use SIMD for gradient accumulation
                    int simdWidth = System.Numerics.Vector<float>.Count;
                    int i = 0;

                    if (typeof(T) == typeof(float))
                    {
                        float gradFloat = (float)(object)grad;
                        var gradVec = new System.Numerics.Vector<float>(gradFloat);
                        float[] gatheredFloat = (float[])(object)gathered;
                        float[] weightGradFloat = (float[])(object)weightGrad;

                        for (; i <= gatheredSize - simdWidth; i += simdWidth)
                        {
                            var gVec = new System.Numerics.Vector<float>(gatheredFloat, i);
                            var existingVec = new System.Numerics.Vector<float>(weightGradFloat, weightRowOffset + i);
                            var resultVec = existingVec + gradVec * gVec;
                            resultVec.CopyTo(weightGradFloat, weightRowOffset + i);
                        }
                    }
                    else if (typeof(T) == typeof(double))
                    {
                        double gradDouble = (double)(object)grad;
                        var gradVec = new System.Numerics.Vector<double>(gradDouble);
                        double[] gatheredDouble = (double[])(object)gathered;
                        double[] weightGradDouble = (double[])(object)weightGrad;
                        int simdWidthDouble = System.Numerics.Vector<double>.Count;

                        for (; i <= gatheredSize - simdWidthDouble; i += simdWidthDouble)
                        {
                            var gVec = new System.Numerics.Vector<double>(gatheredDouble, i);
                            var existingVec = new System.Numerics.Vector<double>(weightGradDouble, weightRowOffset + i);
                            var resultVec = existingVec + gradVec * gVec;
                            resultVec.CopyTo(weightGradDouble, weightRowOffset + i);
                        }
                    }

                    // Handle remaining elements
                    for (; i < gatheredSize; i++)
                    {
                        weightGrad[weightRowOffset + i] = numOps.Add(weightGrad[weightRowOffset + i],
                            numOps.Multiply(grad, gathered[i]));
                    }
                }
            }
        });

        return new Tensor<T>(weightGrad, [outputChannels, gatheredSize]);
    }

    /// <summary>
    /// Computes the backward pass for spiral convolution with respect to biases.
    /// </summary>
    /// <typeparam name="T">The numeric type of tensor elements.</typeparam>
    /// <param name="outputGradient">Gradient with respect to output [numVertices, outputChannels].</param>
    /// <returns>Gradient with respect to biases [outputChannels].</returns>
    public static Tensor<T> SpiralConvBackwardBias<T>(Tensor<T> outputGradient)
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            RequireRank2(outputGradient, nameof(outputGradient), "[numVertices, outputChannels]");
        if (typeof(T) == typeof(float))
            return SpiralConvBackwardBiasFloat(outputGradient);
        if (typeof(T) == typeof(double))
            return SpiralConvBackwardBiasDouble(outputGradient);

        var numOps = MathHelper.GetNumericOperations<T>();
        int numVertices = outputGradient._shape[0];
        int outputChannels = outputGradient._shape[1];

        var biasGrad = new T[outputChannels];
        var gradData = outputGradient.ToArray();

        // Sum gradients across all vertices for each output channel
        // Using SIMD for the reduction
        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, outputChannels, outputChannels, oc =>
        {
            T sum = numOps.Zero;

            int simdWidth = System.Numerics.Vector<float>.Count;
            int v = 0;

            if (typeof(T) == typeof(float))
            {
                var sumVec = System.Numerics.Vector<float>.Zero;
                float[] gradFloat = (float[])(object)gradData;

                for (; v <= numVertices - simdWidth; v += simdWidth)
                {
                    // Gather elements at stride outputChannels
                    var values = new float[simdWidth];
                    for (int j = 0; j < simdWidth; j++)
                    {
                        values[j] = gradFloat[(v + j) * outputChannels + oc];
                    }
                    sumVec += new System.Numerics.Vector<float>(values);
                }

                float scalarSum = 0f;
                for (int j = 0; j < simdWidth; j++)
                {
                    scalarSum += sumVec[j];
                }
                sum = numOps.FromDouble(scalarSum);
            }

            // Handle remaining elements
            for (; v < numVertices; v++)
            {
                sum = numOps.Add(sum, gradData[v * outputChannels + oc]);
            }

            biasGrad[oc] = sum;
        });

        return new Tensor<T>(biasGrad, [outputChannels]);
    }

    #endregion

    #region Diffusion Convolution

    /// <summary>
    /// Performs diffusion convolution on mesh vertex features using the Laplacian operator.
    /// </summary>
    /// <typeparam name="T">The numeric type of tensor elements.</typeparam>
    /// <param name="vertexFeatures">Input vertex features [numVertices, inputChannels].</param>
    /// <param name="laplacian">Mesh Laplacian matrix [numVertices, numVertices].</param>
    /// <param name="weights">Diffusion weights [outputChannels, inputChannels].</param>
    /// <param name="biases">Bias values [outputChannels].</param>
    /// <param name="diffusionTime">Diffusion time parameter controlling spatial extent.</param>
    /// <returns>Output vertex features [numVertices, outputChannels].</returns>
    /// <remarks>
    /// <para>
    /// Implements diffusion convolution using Taylor series approximation of exp(-t*L):
    /// exp(-t*L) ≈ I - t*L + (t²/2)*L² - (t³/6)*L³ + ...
    /// 
    /// Using 4 terms provides good accuracy for reasonable diffusion times.
    /// </para>
    /// </remarks>
    public static Tensor<T> DiffusionConv<T>(
        Tensor<T> vertexFeatures,
        Tensor<T> laplacian,
        Tensor<T> weights,
        Tensor<T> biases,
        T diffusionTime)
    {
        if (vertexFeatures is null) throw new ArgumentNullException(nameof(vertexFeatures));
        if (laplacian is null) throw new ArgumentNullException(nameof(laplacian));
        if (weights is null) throw new ArgumentNullException(nameof(weights));
        if (biases is null) throw new ArgumentNullException(nameof(biases));
        if (vertexFeatures.Rank != 2)
            throw new ArgumentException("Vertex features must have shape [numVertices, inputChannels].", nameof(vertexFeatures));
        int numVertices = vertexFeatures._shape[0];
        int inputChannels = vertexFeatures._shape[1];
        if (laplacian.Rank != 2 || laplacian._shape[0] != numVertices || laplacian._shape[1] != numVertices)
            throw new ArgumentException("Laplacian must have shape [numVertices, numVertices].", nameof(laplacian));
        if (weights.Rank != 2 || weights._shape[1] != inputChannels)
            throw new ArgumentException("Weights must have shape [outputChannels, inputChannels].", nameof(weights));
        int outputChannels = weights._shape[0];
        if (biases.Rank != 1 || biases._shape[0] != outputChannels)
            throw new ArgumentException("Biases must have shape [outputChannels].", nameof(biases));

        if (typeof(T) == typeof(float))
            return DiffusionConvFloat(vertexFeatures, laplacian, weights, biases, Unsafe.As<T, float>(ref diffusionTime));
        if (typeof(T) == typeof(double))
            return DiffusionConvDouble(vertexFeatures, laplacian, weights, biases, Unsafe.As<T, double>(ref diffusionTime));

        var numOps = MathHelper.GetNumericOperations<T>();

        double t = numOps.ToDouble(diffusionTime);
        double t2 = t * t / 2.0;
        double t3 = t * t * t / 6.0;
        double t4 = t * t * t * t / 24.0;

        var vertexData = vertexFeatures.ToArray();
        var lapData = laplacian.ToArray();
        using var weightsDataLease = weights.LeaseReadMemory();
        var weightsData = ReadOnlyKernelArray.Of(weightsDataLease.Memory);
        var biasData = biases.ToArray();

        // Extract sparse structure once (O(E) where E = edges) to avoid O(V²) in each multiply
        var sparseStructure = ExtractSparseStructure(lapData, numVertices, numOps);

        // Step 1: Apply diffusion using Taylor series
        var diffused = new T[numVertices * inputChannels];

        // Compute L*x, L²*x, L³*x, L⁴*x using sparse multiplication
        var Lx = new T[numVertices * inputChannels];
        var L2x = new T[numVertices * inputChannels];
        var L3x = new T[numVertices * inputChannels];
        var L4x = new T[numVertices * inputChannels];

        // L*x
        ComputeSparseLaplacianProduct(sparseStructure, vertexData, Lx, numVertices, inputChannels, numOps);

        // L²*x = L*(L*x)
        ComputeSparseLaplacianProduct(sparseStructure, Lx, L2x, numVertices, inputChannels, numOps);

        // L³*x = L*(L²*x)
        ComputeSparseLaplacianProduct(sparseStructure, L2x, L3x, numVertices, inputChannels, numOps);

        // L⁴*x = L*(L³*x)
        ComputeSparseLaplacianProduct(sparseStructure, L3x, L4x, numVertices, inputChannels, numOps);

        // Combine: exp(-t*L)*x ≈ x - t*L*x + (t²/2)*L²*x - (t³/6)*L³*x + (t⁴/24)*L⁴*x
        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numVertices * inputChannels, (long)numVertices * inputChannels, i =>
        {
            double val = numOps.ToDouble(vertexData[i]);
            val -= t * numOps.ToDouble(Lx[i]);
            val += t2 * numOps.ToDouble(L2x[i]);
            val -= t3 * numOps.ToDouble(L3x[i]);
            val += t4 * numOps.ToDouble(L4x[i]);
            diffused[i] = numOps.FromDouble(val);
        });

        // Step 2: Apply linear transformation
        var output = new T[numVertices * outputChannels];

        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numVertices, numVertices, v =>
        {
            for (int oc = 0; oc < outputChannels; oc++)
            {
                T sum = biasData[oc];

                for (int ic = 0; ic < inputChannels; ic++)
                {
                    sum = numOps.Add(sum, numOps.Multiply(
                        diffused[v * inputChannels + ic],
                        weightsData[oc * inputChannels + ic]));
                }

                output[v * outputChannels + oc] = sum;
            }
        });

        return new Tensor<T>(output, [numVertices, outputChannels]);
    }

    /// <summary>
    /// Extracts sparse structure from a dense Laplacian matrix.
    /// The sparse structure stores only non-zero entries for each row.
    /// </summary>
    /// <returns>Array of neighbor lists, where each list contains (index, weight) tuples.</returns>
    private static List<(int index, double weight)>[] ExtractSparseStructure<T>(
        T[] laplacian, int numVertices, INumericOperations<T> numOps)
    {
        var neighbors = new List<(int index, double weight)>[numVertices];

        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numVertices, numVertices, v =>
        {
            var vertexNeighbors = new List<(int index, double weight)>();
            for (int j = 0; j < numVertices; j++)
            {
                double w = numOps.ToDouble(laplacian[v * numVertices + j]);
                if (Math.Abs(w) > 1e-15)
                {
                    vertexNeighbors.Add((j, w));
                }
            }
            neighbors[v] = vertexNeighbors;
        });

        return neighbors;
    }

    /// <summary>
    /// Computes sparse matrix-vector product using pre-computed sparse structure.
    /// Complexity is O(E*C) where E is edges and C is channels, instead of O(V²*C).
    /// </summary>
    private static void ComputeSparseLaplacianProduct<T>(
        List<(int index, double weight)>[] sparseStructure,
        T[] input, T[] output,
        int numVertices, int channels,
        INumericOperations<T> numOps)
    {
        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numVertices, numVertices, v =>
        {
            var vertexNeighbors = sparseStructure[v];

            for (int c = 0; c < channels; c++)
            {
                double sum = 0.0;

                foreach (var (j, w) in vertexNeighbors)
                {
                    sum += w * numOps.ToDouble(input[j * channels + c]);
                }

                output[v * channels + c] = numOps.FromDouble(sum);
            }
        });
    }

    /// <summary>
    /// Computes the product of Laplacian matrix with a feature matrix.
    /// Uses sparse-aware multiplication that skips zero entries for O(E) complexity
    /// instead of O(V²) where E is the number of edges.
    /// </summary>
    private static void ComputeLaplacianProduct<T>(
        T[] laplacian, T[] input, T[] output,
        int numVertices, int channels,
        INumericOperations<T> numOps)
    {
        // Extract sparse structure and compute product
        var sparseStructure = ExtractSparseStructure(laplacian, numVertices, numOps);
        ComputeSparseLaplacianProduct(sparseStructure, input, output, numVertices, channels, numOps);
    }

    /// <summary>
    /// Computes the backward pass for diffusion convolution.
    /// </summary>
    /// <typeparam name="T">The numeric type of tensor elements.</typeparam>
    /// <param name="outputGradient">Gradient with respect to output [numVertices, outputChannels].</param>
    /// <param name="vertexFeatures">Input vertex features from forward pass.</param>
    /// <param name="laplacian">Mesh Laplacian matrix from forward pass.</param>
    /// <param name="weights">Diffusion weights from forward pass.</param>
    /// <param name="diffusionTime">Diffusion time from forward pass.</param>
    /// <returns>Tuple of (input gradient, weight gradient, bias gradient).</returns>
    public static (Tensor<T> inputGrad, Tensor<T> weightGrad, Tensor<T> biasGrad) DiffusionConvBackward<T>(
        Tensor<T> outputGradient,
        Tensor<T> vertexFeatures,
        Tensor<T> laplacian,
        Tensor<T> weights,
        T diffusionTime)
    {
        if (outputGradient is null) throw new ArgumentNullException(nameof(outputGradient));
        if (vertexFeatures is null) throw new ArgumentNullException(nameof(vertexFeatures));
        if (laplacian is null) throw new ArgumentNullException(nameof(laplacian));
        if (weights is null) throw new ArgumentNullException(nameof(weights));
        if (vertexFeatures.Rank != 2)
            throw new ArgumentException("Vertex features must have shape [numVertices, inputChannels].", nameof(vertexFeatures));
        int featureVertices = vertexFeatures._shape[0];
        int inputChannels = vertexFeatures._shape[1];
        if (outputGradient.Rank != 2 || outputGradient._shape[0] != featureVertices)
            throw new ArgumentException("Output gradient must have shape [numVertices, outputChannels].", nameof(outputGradient));
        int outputChannels = outputGradient._shape[1];
        if (laplacian.Rank != 2 || laplacian._shape[0] != featureVertices || laplacian._shape[1] != featureVertices)
            throw new ArgumentException("Laplacian must have shape [numVertices, numVertices].", nameof(laplacian));
        if (weights.Rank != 2 || weights._shape[0] != outputChannels || weights._shape[1] != inputChannels)
            throw new ArgumentException("Weights must have shape [outputChannels, inputChannels].", nameof(weights));

        if (typeof(T) == typeof(float))
            return DiffusionConvBackwardFloat(outputGradient, vertexFeatures, laplacian, weights, Unsafe.As<T, float>(ref diffusionTime));
        if (typeof(T) == typeof(double))
            return DiffusionConvBackwardDouble(outputGradient, vertexFeatures, laplacian, weights, Unsafe.As<T, double>(ref diffusionTime));

        var numOps = MathHelper.GetNumericOperations<T>();
        int numVertices = featureVertices;

        double t = numOps.ToDouble(diffusionTime);
        double t2 = t * t / 2.0;
        double t3 = t * t * t / 6.0;
        double t4 = t * t * t * t / 24.0;

        var gradData = outputGradient.ToArray();
        var vertexData = vertexFeatures.ToArray();
        var lapData = laplacian.ToArray();
        using var weightsDataLease = weights.LeaseReadMemory();
        var weightsData = ReadOnlyKernelArray.Of(weightsDataLease.Memory);

        // Compute diffused features for weight gradient
        var Lx = new T[numVertices * inputChannels];
        var L2x = new T[numVertices * inputChannels];
        var L3x = new T[numVertices * inputChannels];
        var L4x = new T[numVertices * inputChannels];
        var diffused = new T[numVertices * inputChannels];

        ComputeLaplacianProduct(lapData, vertexData, Lx, numVertices, inputChannels, numOps);
        ComputeLaplacianProduct(lapData, Lx, L2x, numVertices, inputChannels, numOps);
        ComputeLaplacianProduct(lapData, L2x, L3x, numVertices, inputChannels, numOps);
        ComputeLaplacianProduct(lapData, L3x, L4x, numVertices, inputChannels, numOps);

        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numVertices * inputChannels, (long)numVertices * inputChannels, i =>
        {
            double val = numOps.ToDouble(vertexData[i]);
            val -= t * numOps.ToDouble(Lx[i]);
            val += t2 * numOps.ToDouble(L2x[i]);
            val -= t3 * numOps.ToDouble(L3x[i]);
            val += t4 * numOps.ToDouble(L4x[i]);
            diffused[i] = numOps.FromDouble(val);
        });

        // Compute bias gradient
        var biasGrad = new T[outputChannels];
        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, outputChannels, outputChannels, oc =>
        {
            T sum = numOps.Zero;
            for (int v = 0; v < numVertices; v++)
            {
                sum = numOps.Add(sum, gradData[v * outputChannels + oc]);
            }
            biasGrad[oc] = sum;
        });

        // Compute weight gradient
        var weightGrad = new T[outputChannels * inputChannels];
        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, outputChannels, outputChannels, oc =>
        {
            for (int ic = 0; ic < inputChannels; ic++)
            {
                T sum = numOps.Zero;
                for (int v = 0; v < numVertices; v++)
                {
                    sum = numOps.Add(sum, numOps.Multiply(
                        gradData[v * outputChannels + oc],
                        diffused[v * inputChannels + ic]));
                }
                weightGrad[oc * inputChannels + ic] = sum;
            }
        });

        // Compute input gradient: backprop through linear then through diffusion
        var linearGrad = new T[numVertices * inputChannels];
        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numVertices, numVertices, v =>
        {
            for (int ic = 0; ic < inputChannels; ic++)
            {
                T sum = numOps.Zero;
                for (int oc = 0; oc < outputChannels; oc++)
                {
                    sum = numOps.Add(sum, numOps.Multiply(
                        gradData[v * outputChannels + oc],
                        weightsData[oc * inputChannels + ic]));
                }
                linearGrad[v * inputChannels + ic] = sum;
            }
        });

        // Backprop through diffusion (exp(-t*L) is symmetric for symmetric L)
        var inputGrad = new T[numVertices * inputChannels];
        var LTg = new T[numVertices * inputChannels];
        var L2Tg = new T[numVertices * inputChannels];
        var L3Tg = new T[numVertices * inputChannels];
        var L4Tg = new T[numVertices * inputChannels];

        // L^T = L for symmetric Laplacian
        ComputeLaplacianProduct(lapData, linearGrad, LTg, numVertices, inputChannels, numOps);
        ComputeLaplacianProduct(lapData, LTg, L2Tg, numVertices, inputChannels, numOps);
        ComputeLaplacianProduct(lapData, L2Tg, L3Tg, numVertices, inputChannels, numOps);
        ComputeLaplacianProduct(lapData, L3Tg, L4Tg, numVertices, inputChannels, numOps);

        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numVertices * inputChannels, (long)numVertices * inputChannels, i =>
        {
            double val = numOps.ToDouble(linearGrad[i]);
            val -= t * numOps.ToDouble(LTg[i]);
            val += t2 * numOps.ToDouble(L2Tg[i]);
            val -= t3 * numOps.ToDouble(L3Tg[i]);
            val += t4 * numOps.ToDouble(L4Tg[i]);
            inputGrad[i] = numOps.FromDouble(val);
        });

        return (
            new Tensor<T>(inputGrad, [numVertices, inputChannels]),
            new Tensor<T>(weightGrad, [outputChannels, inputChannels]),
            new Tensor<T>(biasGrad, [outputChannels])
        );
    }

    #endregion

    #region Mesh Laplacian

    /// <summary>
    /// Computes the mesh Laplacian matrix from vertex positions and face indices.
    /// </summary>
    /// <typeparam name="T">The numeric type of tensor elements.</typeparam>
    /// <param name="vertices">Vertex positions [numVertices, 3].</param>
    /// <param name="faces">Face indices [numFaces, 3] for triangular mesh.</param>
    /// <param name="laplacianType">Type of Laplacian operator to compute.</param>
    /// <returns>Laplacian matrix [numVertices, numVertices].</returns>
    public static Tensor<T> ComputeMeshLaplacian<T>(
        Tensor<T> vertices,
        Tensor<int> faces,
        LaplacianType laplacianType = LaplacianType.Cotangent)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int numVertices = vertices._shape[0];
        int numFaces = faces._shape[0];

        using var vertexDataLease = vertices.LeaseReadMemory();
        var vertexData = ReadOnlyKernelArray.Of(vertexDataLease.Memory);
        var faceData = faces.ToArray();
        var laplacian = new double[numVertices * numVertices];
        var lapLocks = new object[numVertices];
        for (int i = 0; i < numVertices; i++) lapLocks[i] = new object();

        bool useCotangent = laplacianType != LaplacianType.Uniform;

        // Process faces in parallel
        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numFaces, numFaces, f =>
        {
            int v0 = faceData[f * 3 + 0];
            int v1 = faceData[f * 3 + 1];
            int v2 = faceData[f * 3 + 2];

            if (useCotangent)
            {
                // Get vertex positions
                double x0 = numOps.ToDouble(vertexData[v0 * 3 + 0]);
                double y0 = numOps.ToDouble(vertexData[v0 * 3 + 1]);
                double z0 = numOps.ToDouble(vertexData[v0 * 3 + 2]);
                double x1 = numOps.ToDouble(vertexData[v1 * 3 + 0]);
                double y1 = numOps.ToDouble(vertexData[v1 * 3 + 1]);
                double z1 = numOps.ToDouble(vertexData[v1 * 3 + 2]);
                double x2 = numOps.ToDouble(vertexData[v2 * 3 + 0]);
                double y2 = numOps.ToDouble(vertexData[v2 * 3 + 1]);
                double z2 = numOps.ToDouble(vertexData[v2 * 3 + 2]);

                // Compute cotangent weights
                double cot0 = ComputeCotangent(x1 - x0, y1 - y0, z1 - z0, x2 - x0, y2 - y0, z2 - z0);
                double cot1 = ComputeCotangent(x0 - x1, y0 - y1, z0 - z1, x2 - x1, y2 - y1, z2 - z1);
                double cot2 = ComputeCotangent(x0 - x2, y0 - y2, z0 - z2, x1 - x2, y1 - y2, z1 - z2);

                // Add cotangent weights (symmetric, negative off-diagonal)
                AddSymmetricWeight(laplacian, lapLocks, v1, v2, -0.5 * cot0, numVertices);
                AddSymmetricWeight(laplacian, lapLocks, v0, v2, -0.5 * cot1, numVertices);
                AddSymmetricWeight(laplacian, lapLocks, v0, v1, -0.5 * cot2, numVertices);
            }
            else
            {
                // Uniform Laplacian: just mark adjacency
                AddSymmetricWeight(laplacian, lapLocks, v0, v1, -1.0, numVertices);
                AddSymmetricWeight(laplacian, lapLocks, v1, v2, -1.0, numVertices);
                AddSymmetricWeight(laplacian, lapLocks, v2, v0, -1.0, numVertices);
            }
        });

        // Set diagonal to negative sum of row
        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numVertices, numVertices, v =>
        {
            double sum = 0.0;
            for (int j = 0; j < numVertices; j++)
            {
                if (j != v)
                {
                    sum += laplacian[v * numVertices + j];
                }
            }
            laplacian[v * numVertices + v] = -sum;
        });

        // Normalize if requested
        if (laplacianType == LaplacianType.Normalized)
        {
            // Compute D^(-1/2) * L * D^(-1/2) where D is the diagonal of L (each vertex's total weight; the off-diagonal
            // entries are the negated weights, so the diagonal is positive). Taking it from -L made D negative, every
            // scale 0, and the normalized Laplacian identically zero.
            var diagInvSqrt = new double[numVertices];
            for (int v = 0; v < numVertices; v++)
            {
                double d = laplacian[v * numVertices + v];
                diagInvSqrt[v] = d > 1e-10 ? 1.0 / Math.Sqrt(d) : 0.0;
            }

            AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numVertices, numVertices, i =>
            {
                for (int j = 0; j < numVertices; j++)
                {
                    laplacian[i * numVertices + j] *= diagInvSqrt[i] * diagInvSqrt[j];
                }
            });
        }

        // Convert to tensor
        var result = new T[numVertices * numVertices];
        for (int i = 0; i < result.Length; i++)
        {
            result[i] = numOps.FromDouble(laplacian[i]);
        }

        return new Tensor<T>(result, [numVertices, numVertices]);
    }

    /// <summary>
    /// Computes the cotangent of the angle between two edge vectors.
    /// </summary>
    private static double ComputeCotangent(
        double e1x, double e1y, double e1z,
        double e2x, double e2y, double e2z)
    {
        double dot = e1x * e2x + e1y * e2y + e1z * e2z;
        double crossX = e1y * e2z - e1z * e2y;
        double crossY = e1z * e2x - e1x * e2z;
        double crossZ = e1x * e2y - e1y * e2x;
        double crossMag = Math.Sqrt(crossX * crossX + crossY * crossY + crossZ * crossZ);

        return crossMag > 1e-10 ? dot / crossMag : 0.0;
    }

    /// <summary>
    /// Adds a symmetric weight to the Laplacian matrix with thread-safe locking.
    /// </summary>
    private static void AddSymmetricWeight(
        double[] laplacian, object[] locks,
        int i, int j, double weight, int numVertices)
    {
        // Handle degenerate case where i == j (prevents self-deadlock)
        if (i == j)
        {
            lock (locks[i])
            {
                // For diagonal elements in a symmetric matrix update
                laplacian[i * numVertices + i] += weight;
            }
            return;
        }

        // Use consistent lock ordering (min before max) to prevent deadlock
        int minIdx = Math.Min(i, j);
        int maxIdx = Math.Max(i, j);

        lock (locks[minIdx])
        {
            lock (locks[maxIdx])
            {
                laplacian[i * numVertices + j] += weight;
                laplacian[j * numVertices + i] += weight;
            }
        }
    }

    #endregion

    #region Spiral Index Generation

    /// <summary>
    /// Generates spiral indices for mesh vertices based on connectivity.
    /// </summary>
    /// <typeparam name="T">The numeric type for vertex positions.</typeparam>
    /// <param name="vertices">Vertex positions [numVertices, 3].</param>
    /// <param name="faces">Face indices [numFaces, 3].</param>
    /// <param name="spiralLength">Number of neighbors in each spiral.</param>
    /// <returns>Spiral indices [numVertices, spiralLength].</returns>
    public static Tensor<int> GenerateSpiralIndices<T>(
        Tensor<T> vertices,
        Tensor<int> faces,
        int spiralLength)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int numVertices = vertices._shape[0];
        int numFaces = faces._shape[0];

        using var vertexDataLease = vertices.LeaseArray();
        var vertexData = vertexDataLease.Array;
        var faceData = faces.ToArray();

        // Build adjacency list using HashSet for O(1) lookups during construction
        var adjacencySet = new HashSet<int>[numVertices];
        for (int i = 0; i < numVertices; i++)
        {
            adjacencySet[i] = new HashSet<int>();
        }

        for (int f = 0; f < numFaces; f++)
        {
            int v0 = faceData[f * 3 + 0];
            int v1 = faceData[f * 3 + 1];
            int v2 = faceData[f * 3 + 2];

            adjacencySet[v0].Add(v1);
            adjacencySet[v0].Add(v2);
            adjacencySet[v1].Add(v0);
            adjacencySet[v1].Add(v2);
            adjacencySet[v2].Add(v0);
            adjacencySet[v2].Add(v1);
        }

        // Convert to List for spiral generation (needs ordering)
        var adjacency = new List<int>[numVertices];
        for (int i = 0; i < numVertices; i++)
        {
            adjacency[i] = new List<int>(adjacencySet[i]);
        }

        var spiralIndices = new int[numVertices * spiralLength];

        // Generate spiral for each vertex
        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numVertices, numVertices, v =>
        {
            var spiral = GenerateVertexSpiral(v, adjacency, vertexData, spiralLength, numOps);

            for (int s = 0; s < spiralLength; s++)
            {
                spiralIndices[v * spiralLength + s] = spiral[s];
            }
        });

        return new Tensor<int>(spiralIndices, [numVertices, spiralLength]);
    }

    /// <summary>
    /// Generates spiral ordering for a single vertex.
    /// </summary>
    private static int[] GenerateVertexSpiral<T>(
        int centerVertex,
        List<int>[] adjacency,
        T[] vertexData,
        int spiralLength,
        INumericOperations<T> numOps)
    {
        var spiral = new int[spiralLength];
        var visited = new HashSet<int> { centerVertex };
        var currentRing = new List<int>(adjacency[centerVertex]);
        int spiralIdx = 0;

        // Get center position
        double cx = numOps.ToDouble(vertexData[centerVertex * 3 + 0]);
        double cy = numOps.ToDouble(vertexData[centerVertex * 3 + 1]);
        double cz = numOps.ToDouble(vertexData[centerVertex * 3 + 2]);

        // Sort first ring by angle (spiral ordering)
        if (currentRing.Count > 0)
        {
            // Use first neighbor as reference
            int refNeighbor = currentRing[0];
            double rx = numOps.ToDouble(vertexData[refNeighbor * 3 + 0]) - cx;
            double ry = numOps.ToDouble(vertexData[refNeighbor * 3 + 1]) - cy;
            double rz = numOps.ToDouble(vertexData[refNeighbor * 3 + 2]) - cz;

            // Sort by angle around normal
            currentRing.Sort((a, b) =>
            {
                double ax = numOps.ToDouble(vertexData[a * 3 + 0]) - cx;
                double ay = numOps.ToDouble(vertexData[a * 3 + 1]) - cy;
                double az = numOps.ToDouble(vertexData[a * 3 + 2]) - cz;
                double bx = numOps.ToDouble(vertexData[b * 3 + 0]) - cx;
                double by = numOps.ToDouble(vertexData[b * 3 + 1]) - cy;
                double bz = numOps.ToDouble(vertexData[b * 3 + 2]) - cz;

                double angleA = Math.Atan2(
                    ax * ry - ay * rx,
                    ax * rx + ay * ry + az * rz);
                double angleB = Math.Atan2(
                    bx * ry - by * rx,
                    bx * rx + by * ry + bz * rz);

                return angleA.CompareTo(angleB);
            });
        }

        // Expand spiral outward
        while (spiralIdx < spiralLength && currentRing.Count > 0)
        {
            var nextRing = new List<int>();
            var nextRingSet = new HashSet<int>();  // O(1) lookup for deduplication

            foreach (int neighbor in currentRing)
            {
                if (spiralIdx >= spiralLength) break;
                if (visited.Contains(neighbor)) continue;

                spiral[spiralIdx++] = neighbor;
                visited.Add(neighbor);

                // Add neighbor's neighbors to next ring
                foreach (int nn in adjacency[neighbor])
                {
                    if (!visited.Contains(nn) && !nextRingSet.Contains(nn))
                    {
                        nextRing.Add(nn);
                        nextRingSet.Add(nn);
                    }
                }
            }

            currentRing = nextRing;
        }

        // Fill remaining with -1 (invalid/padding)
        for (; spiralIdx < spiralLength; spiralIdx++)
        {
            spiral[spiralIdx] = -1;
        }

        return spiral;
    }

    #endregion

    #region Typed Fast Paths

    // The typed spiral kernels read through unchecked refs, so every cross-tensor shape relation they rely on is
    // checked here first (the generic path's indexers did this implicitly).
    private static void RequireRank2<TT>(Tensor<TT> t, string name, string expected)
    {
        if (t is null) throw new ArgumentNullException(name);
        if (t.Rank != 2) throw new ArgumentException($"{name} must have shape {expected}; got [{string.Join(", ", t._shape)}].", name);
    }

    private static void ValidateSpiralForward<T>(Tensor<T> vertexFeatures, Tensor<int> spiralIndices, Tensor<T> weights, Tensor<T> biases)
    {
        RequireRank2(vertexFeatures, nameof(vertexFeatures), "[numVertices, inputChannels]");
        RequireRank2(spiralIndices, nameof(spiralIndices), "[numVertices, spiralLength]");
        RequireRank2(weights, nameof(weights), "[outputChannels, inputChannels * spiralLength]");
        if (biases is null) throw new ArgumentNullException(nameof(biases));
        if (spiralIndices._shape[0] != vertexFeatures._shape[0])
            throw new ArgumentException($"spiralIndices needs one row per vertex ({vertexFeatures._shape[0]}); got {spiralIndices._shape[0]}.", nameof(spiralIndices));
        if ((long)weights._shape[1] != (long)vertexFeatures._shape[1] * spiralIndices._shape[1])
            throw new ArgumentException($"weights must have inputChannels * spiralLength = {(long)vertexFeatures._shape[1] * spiralIndices._shape[1]} columns; got {weights._shape[1]}.", nameof(weights));
        if (biases.Length != weights._shape[0])
            throw new ArgumentException($"biases must have outputChannels = {weights._shape[0]} values; got {biases.Length}.", nameof(biases));
    }

    private static void ValidateSpiralBackwardInput<T>(Tensor<T> outputGradient, Tensor<int> spiralIndices, Tensor<T> weights, int inputChannels)
    {
        RequireRank2(outputGradient, nameof(outputGradient), "[numVertices, outputChannels]");
        RequireRank2(spiralIndices, nameof(spiralIndices), "[numVertices, spiralLength]");
        RequireRank2(weights, nameof(weights), "[outputChannels, inputChannels * spiralLength]");
        if (inputChannels < 0) throw new ArgumentOutOfRangeException(nameof(inputChannels));
        if (spiralIndices._shape[0] != outputGradient._shape[0])
            throw new ArgumentException($"spiralIndices needs one row per vertex ({outputGradient._shape[0]}); got {spiralIndices._shape[0]}.", nameof(spiralIndices));
        if (weights._shape[0] != outputGradient._shape[1] || (long)weights._shape[1] != (long)inputChannels * spiralIndices._shape[1])
            throw new ArgumentException($"weights must have shape [{outputGradient._shape[1]}, {(long)inputChannels * spiralIndices._shape[1]}]; got [{string.Join(", ", weights._shape)}].", nameof(weights));
    }

    private static void ValidateSpiralBackwardWeights<T>(Tensor<T> outputGradient, Tensor<T> vertexFeatures, Tensor<int> spiralIndices)
    {
        RequireRank2(outputGradient, nameof(outputGradient), "[numVertices, outputChannels]");
        RequireRank2(vertexFeatures, nameof(vertexFeatures), "[numVertices, inputChannels]");
        RequireRank2(spiralIndices, nameof(spiralIndices), "[numVertices, spiralLength]");
        if (spiralIndices._shape[0] != outputGradient._shape[0] || vertexFeatures._shape[0] != outputGradient._shape[0])
            throw new ArgumentException($"outputGradient, vertexFeatures and spiralIndices must all have {outputGradient._shape[0]} rows; got {vertexFeatures._shape[0]} and {spiralIndices._shape[0]}.", nameof(spiralIndices));
    }

    private static Tensor<T> SpiralConvFloat<T>(
        Tensor<T> vertexFeatures, Tensor<int> spiralIndices, Tensor<T> weights, Tensor<T> biases)
    {
        int numVertices = vertexFeatures._shape[0];
        int inputChannels = vertexFeatures._shape[1];
        int spiralLength = spiralIndices._shape[1];
        int outputChannels = weights._shape[0];
        int gatheredSize = inputChannels * spiralLength;

        var output = new Tensor<T>(new[] { numVertices, outputChannels });
        using var vLease = vertexFeatures.Lease();
        using var iLease = spiralIndices.Lease();
        using var wLease = weights.Lease();
        using var bLease = biases.Lease();
        using var oLease = output.LeaseWritable();

        ref float vRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(vLease.Span));
        ref int iRef = ref MemoryMarshal.GetReference(iLease.Span);
        ref float wRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(wLease.Span));
        ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(bLease.Span));
        ref float oRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(oLease.Span));

        float[] gathered = ArrayPool<float>.Shared.Rent(gatheredSize);
        try
        {
            int vw = System.Numerics.Vector<float>.Count;
            for (int v = 0; v < numVertices; v++)
            {
                int idxBase = v * spiralLength;
                for (int s = 0; s < spiralLength; s++)
                {
                    int neighborIdx = Unsafe.Add(ref iRef, idxBase + s);
                    int gatherOffset = s * inputChannels;
                    if ((uint)neighborIdx < (uint)numVertices)
                    {
                        int nBase = neighborIdx * inputChannels;
                        for (int c = 0; c < inputChannels; c++)
                            gathered[gatherOffset + c] = Unsafe.Add(ref vRef, nBase + c);
                    }
                    else
                    {
                        Array.Clear(gathered, gatherOffset, inputChannels);
                    }
                }

                int outBase = v * outputChannels;
                for (int oc = 0; oc < outputChannels; oc++)
                {
                    float sum = Unsafe.Add(ref bRef, oc);
                    int wBase = oc * gatheredSize;
                    int i = 0;
                    if (System.Numerics.Vector.IsHardwareAccelerated && gatheredSize >= vw)
                    {
                        var sumVec = System.Numerics.Vector<float>.Zero;
                        for (; i <= gatheredSize - vw; i += vw)
                        {
                            var gVec = new System.Numerics.Vector<float>(gathered, i);
                            var wVec = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                                ref Unsafe.As<float, byte>(ref Unsafe.Add(ref wRef, wBase + i)));
                            sumVec += gVec * wVec;
                        }
                        sum += System.Numerics.Vector.Dot(sumVec, System.Numerics.Vector<float>.One);
                    }
                    for (; i < gatheredSize; i++)
                        sum += gathered[i] * Unsafe.Add(ref wRef, wBase + i);
                    Unsafe.Add(ref oRef, outBase + oc) = sum;
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(gathered);
        }
        return output;
    }

    private static Tensor<T> SpiralConvDouble<T>(
        Tensor<T> vertexFeatures, Tensor<int> spiralIndices, Tensor<T> weights, Tensor<T> biases)
    {
        int numVertices = vertexFeatures._shape[0];
        int inputChannels = vertexFeatures._shape[1];
        int spiralLength = spiralIndices._shape[1];
        int outputChannels = weights._shape[0];
        int gatheredSize = inputChannels * spiralLength;

        var output = new Tensor<T>(new[] { numVertices, outputChannels });
        using var vLease = vertexFeatures.Lease();
        using var iLease = spiralIndices.Lease();
        using var wLease = weights.Lease();
        using var bLease = biases.Lease();
        using var oLease = output.LeaseWritable();

        ref double vRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(vLease.Span));
        ref int iRef = ref MemoryMarshal.GetReference(iLease.Span);
        ref double wRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(wLease.Span));
        ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(bLease.Span));
        ref double oRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(oLease.Span));

        double[] gathered = ArrayPool<double>.Shared.Rent(gatheredSize);
        try
        {
            int vw = System.Numerics.Vector<double>.Count;
            for (int v = 0; v < numVertices; v++)
            {
                int idxBase = v * spiralLength;
                for (int s = 0; s < spiralLength; s++)
                {
                    int neighborIdx = Unsafe.Add(ref iRef, idxBase + s);
                    int gatherOffset = s * inputChannels;
                    if ((uint)neighborIdx < (uint)numVertices)
                    {
                        int nBase = neighborIdx * inputChannels;
                        for (int c = 0; c < inputChannels; c++)
                            gathered[gatherOffset + c] = Unsafe.Add(ref vRef, nBase + c);
                    }
                    else
                    {
                        Array.Clear(gathered, gatherOffset, inputChannels);
                    }
                }

                int outBase = v * outputChannels;
                for (int oc = 0; oc < outputChannels; oc++)
                {
                    double sum = Unsafe.Add(ref bRef, oc);
                    int wBase = oc * gatheredSize;
                    int i = 0;
                    if (System.Numerics.Vector.IsHardwareAccelerated && gatheredSize >= vw)
                    {
                        var sumVec = System.Numerics.Vector<double>.Zero;
                        for (; i <= gatheredSize - vw; i += vw)
                        {
                            var gVec = new System.Numerics.Vector<double>(gathered, i);
                            var wVec = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                                ref Unsafe.As<double, byte>(ref Unsafe.Add(ref wRef, wBase + i)));
                            sumVec += gVec * wVec;
                        }
                        sum += System.Numerics.Vector.Dot(sumVec, System.Numerics.Vector<double>.One);
                    }
                    for (; i < gatheredSize; i++)
                        sum += gathered[i] * Unsafe.Add(ref wRef, wBase + i);
                    Unsafe.Add(ref oRef, outBase + oc) = sum;
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(gathered);
        }
        return output;
    }

    private static Tensor<T> SpiralConvBackwardInputFloat<T>(
        Tensor<T> outputGradient, Tensor<int> spiralIndices, Tensor<T> weights, int inputChannels)
    {
        int numVertices = outputGradient._shape[0];
        int outputChannels = outputGradient._shape[1];
        int spiralLength = spiralIndices._shape[1];
        int gatheredSize = inputChannels * spiralLength;

        var inputGrad = new Tensor<T>(new[] { numVertices, inputChannels });
        using var gLease = outputGradient.Lease();
        using var iLease = spiralIndices.Lease();
        using var wLease = weights.Lease();
        using var igLease = inputGrad.LeaseWritable();

        ref float gRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gLease.Span));
        ref int iRef = ref MemoryMarshal.GetReference(iLease.Span);
        ref float wRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(wLease.Span));
        ref float igRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(igLease.Span));

        float[] gatheredGrad = ArrayPool<float>.Shared.Rent(gatheredSize);
        try
        {
            int vw = System.Numerics.Vector<float>.Count;
            for (int v = 0; v < numVertices; v++)
            {
                Array.Clear(gatheredGrad, 0, gatheredSize);
                int gBase = v * outputChannels;
                for (int oc = 0; oc < outputChannels; oc++)
                {
                    float grad = Unsafe.Add(ref gRef, gBase + oc);
                    if (grad == 0f) continue;
                    int wBase = oc * gatheredSize;
                    int i = 0;
                    if (System.Numerics.Vector.IsHardwareAccelerated && gatheredSize >= vw)
                    {
                        var gv = new System.Numerics.Vector<float>(grad);
                        for (; i <= gatheredSize - vw; i += vw)
                        {
                            var wv = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                                ref Unsafe.As<float, byte>(ref Unsafe.Add(ref wRef, wBase + i)));
                            var ev = new System.Numerics.Vector<float>(gatheredGrad, i);
                            (ev + gv * wv).CopyTo(gatheredGrad, i);
                        }
                    }
                    for (; i < gatheredSize; i++)
                        gatheredGrad[i] += grad * Unsafe.Add(ref wRef, wBase + i);
                }

                int idxBase = v * spiralLength;
                for (int s = 0; s < spiralLength; s++)
                {
                    int neighborIdx = Unsafe.Add(ref iRef, idxBase + s);
                    if ((uint)neighborIdx < (uint)numVertices)
                    {
                        int gatherOffset = s * inputChannels;
                        int inBase = neighborIdx * inputChannels;
                        for (int c = 0; c < inputChannels; c++)
                            Unsafe.Add(ref igRef, inBase + c) += gatheredGrad[gatherOffset + c];
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(gatheredGrad);
        }
        return inputGrad;
    }

    private static Tensor<T> SpiralConvBackwardInputDouble<T>(
        Tensor<T> outputGradient, Tensor<int> spiralIndices, Tensor<T> weights, int inputChannels)
    {
        int numVertices = outputGradient._shape[0];
        int outputChannels = outputGradient._shape[1];
        int spiralLength = spiralIndices._shape[1];
        int gatheredSize = inputChannels * spiralLength;

        var inputGrad = new Tensor<T>(new[] { numVertices, inputChannels });
        using var gLease = outputGradient.Lease();
        using var iLease = spiralIndices.Lease();
        using var wLease = weights.Lease();
        using var igLease = inputGrad.LeaseWritable();

        ref double gRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gLease.Span));
        ref int iRef = ref MemoryMarshal.GetReference(iLease.Span);
        ref double wRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(wLease.Span));
        ref double igRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(igLease.Span));

        double[] gatheredGrad = ArrayPool<double>.Shared.Rent(gatheredSize);
        try
        {
            int vw = System.Numerics.Vector<double>.Count;
            for (int v = 0; v < numVertices; v++)
            {
                Array.Clear(gatheredGrad, 0, gatheredSize);
                int gBase = v * outputChannels;
                for (int oc = 0; oc < outputChannels; oc++)
                {
                    double grad = Unsafe.Add(ref gRef, gBase + oc);
                    if (grad == 0.0) continue;
                    int wBase = oc * gatheredSize;
                    int i = 0;
                    if (System.Numerics.Vector.IsHardwareAccelerated && gatheredSize >= vw)
                    {
                        var gv = new System.Numerics.Vector<double>(grad);
                        for (; i <= gatheredSize - vw; i += vw)
                        {
                            var wv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                                ref Unsafe.As<double, byte>(ref Unsafe.Add(ref wRef, wBase + i)));
                            var ev = new System.Numerics.Vector<double>(gatheredGrad, i);
                            (ev + gv * wv).CopyTo(gatheredGrad, i);
                        }
                    }
                    for (; i < gatheredSize; i++)
                        gatheredGrad[i] += grad * Unsafe.Add(ref wRef, wBase + i);
                }

                int idxBase = v * spiralLength;
                for (int s = 0; s < spiralLength; s++)
                {
                    int neighborIdx = Unsafe.Add(ref iRef, idxBase + s);
                    if ((uint)neighborIdx < (uint)numVertices)
                    {
                        int gatherOffset = s * inputChannels;
                        int inBase = neighborIdx * inputChannels;
                        for (int c = 0; c < inputChannels; c++)
                            Unsafe.Add(ref igRef, inBase + c) += gatheredGrad[gatherOffset + c];
                    }
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(gatheredGrad);
        }
        return inputGrad;
    }

    private static Tensor<T> SpiralConvBackwardWeightsFloat<T>(
        Tensor<T> outputGradient, Tensor<T> vertexFeatures, Tensor<int> spiralIndices)
    {
        int numVertices = outputGradient._shape[0];
        int outputChannels = outputGradient._shape[1];
        int inputChannels = vertexFeatures._shape[1];
        int spiralLength = spiralIndices._shape[1];
        int gatheredSize = inputChannels * spiralLength;

        var weightGrad = new Tensor<T>(new[] { outputChannels, gatheredSize });
        using var gLease = outputGradient.Lease();
        using var vLease = vertexFeatures.Lease();
        using var iLease = spiralIndices.Lease();
        using var wgLease = weightGrad.LeaseWritable();

        ref float gRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gLease.Span));
        ref float vRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(vLease.Span));
        ref int iRef = ref MemoryMarshal.GetReference(iLease.Span);
        ref float wgRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(wgLease.Span));

        float[] gathered = ArrayPool<float>.Shared.Rent(gatheredSize);
        try
        {
            int vw = System.Numerics.Vector<float>.Count;
            for (int v = 0; v < numVertices; v++)
            {
                int idxBase = v * spiralLength;
                for (int s = 0; s < spiralLength; s++)
                {
                    int neighborIdx = Unsafe.Add(ref iRef, idxBase + s);
                    int gatherOffset = s * inputChannels;
                    if ((uint)neighborIdx < (uint)numVertices)
                    {
                        int nBase = neighborIdx * inputChannels;
                        for (int c = 0; c < inputChannels; c++)
                            gathered[gatherOffset + c] = Unsafe.Add(ref vRef, nBase + c);
                    }
                    else
                    {
                        Array.Clear(gathered, gatherOffset, inputChannels);
                    }
                }

                int gBase = v * outputChannels;
                for (int oc = 0; oc < outputChannels; oc++)
                {
                    float grad = Unsafe.Add(ref gRef, gBase + oc);
                    if (grad == 0f) continue;
                    int wBase = oc * gatheredSize;
                    int i = 0;
                    if (System.Numerics.Vector.IsHardwareAccelerated && gatheredSize >= vw)
                    {
                        var gv = new System.Numerics.Vector<float>(grad);
                        for (; i <= gatheredSize - vw; i += vw)
                        {
                            var fv = new System.Numerics.Vector<float>(gathered, i);
                            ref byte dstB = ref Unsafe.As<float, byte>(ref Unsafe.Add(ref wgRef, wBase + i));
                            var ev = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref dstB);
                            Unsafe.WriteUnaligned(ref dstB, ev + gv * fv);
                        }
                    }
                    for (; i < gatheredSize; i++)
                        Unsafe.Add(ref wgRef, wBase + i) += grad * gathered[i];
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(gathered);
        }
        return weightGrad;
    }

    private static Tensor<T> SpiralConvBackwardWeightsDouble<T>(
        Tensor<T> outputGradient, Tensor<T> vertexFeatures, Tensor<int> spiralIndices)
    {
        int numVertices = outputGradient._shape[0];
        int outputChannels = outputGradient._shape[1];
        int inputChannels = vertexFeatures._shape[1];
        int spiralLength = spiralIndices._shape[1];
        int gatheredSize = inputChannels * spiralLength;

        var weightGrad = new Tensor<T>(new[] { outputChannels, gatheredSize });
        using var gLease = outputGradient.Lease();
        using var vLease = vertexFeatures.Lease();
        using var iLease = spiralIndices.Lease();
        using var wgLease = weightGrad.LeaseWritable();

        ref double gRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gLease.Span));
        ref double vRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(vLease.Span));
        ref int iRef = ref MemoryMarshal.GetReference(iLease.Span);
        ref double wgRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(wgLease.Span));

        double[] gathered = ArrayPool<double>.Shared.Rent(gatheredSize);
        try
        {
            int vw = System.Numerics.Vector<double>.Count;
            for (int v = 0; v < numVertices; v++)
            {
                int idxBase = v * spiralLength;
                for (int s = 0; s < spiralLength; s++)
                {
                    int neighborIdx = Unsafe.Add(ref iRef, idxBase + s);
                    int gatherOffset = s * inputChannels;
                    if ((uint)neighborIdx < (uint)numVertices)
                    {
                        int nBase = neighborIdx * inputChannels;
                        for (int c = 0; c < inputChannels; c++)
                            gathered[gatherOffset + c] = Unsafe.Add(ref vRef, nBase + c);
                    }
                    else
                    {
                        Array.Clear(gathered, gatherOffset, inputChannels);
                    }
                }

                int gBase = v * outputChannels;
                for (int oc = 0; oc < outputChannels; oc++)
                {
                    double grad = Unsafe.Add(ref gRef, gBase + oc);
                    if (grad == 0.0) continue;
                    int wBase = oc * gatheredSize;
                    int i = 0;
                    if (System.Numerics.Vector.IsHardwareAccelerated && gatheredSize >= vw)
                    {
                        var gv = new System.Numerics.Vector<double>(grad);
                        for (; i <= gatheredSize - vw; i += vw)
                        {
                            var fv = new System.Numerics.Vector<double>(gathered, i);
                            ref byte dstB = ref Unsafe.As<double, byte>(ref Unsafe.Add(ref wgRef, wBase + i));
                            var ev = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref dstB);
                            Unsafe.WriteUnaligned(ref dstB, ev + gv * fv);
                        }
                    }
                    for (; i < gatheredSize; i++)
                        Unsafe.Add(ref wgRef, wBase + i) += grad * gathered[i];
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(gathered);
        }
        return weightGrad;
    }

    private static Tensor<T> SpiralConvBackwardBiasFloat<T>(Tensor<T> outputGradient)
    {
        int numVertices = outputGradient._shape[0];
        int outputChannels = outputGradient._shape[1];
        var biasGrad = new Tensor<T>(new[] { outputChannels });
        using var gLease = outputGradient.Lease();
        using var bLease = biasGrad.LeaseWritable();
        ref float gRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gLease.Span));
        ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(bLease.Span));
        int vw = System.Numerics.Vector<float>.Count;
        for (int v = 0; v < numVertices; v++)
        {
            int rowBase = v * outputChannels;
            int oc = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && outputChannels >= vw)
            {
                for (; oc <= outputChannels - vw; oc += vw)
                {
                    ref byte dstB = ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bRef, oc));
                    var bv = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref dstB);
                    var gv = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref gRef, rowBase + oc)));
                    Unsafe.WriteUnaligned(ref dstB, bv + gv);
                }
            }
            for (; oc < outputChannels; oc++)
                Unsafe.Add(ref bRef, oc) += Unsafe.Add(ref gRef, rowBase + oc);
        }
        return biasGrad;
    }

    private static Tensor<T> SpiralConvBackwardBiasDouble<T>(Tensor<T> outputGradient)
    {
        int numVertices = outputGradient._shape[0];
        int outputChannels = outputGradient._shape[1];
        var biasGrad = new Tensor<T>(new[] { outputChannels });
        using var gLease = outputGradient.Lease();
        using var bLease = biasGrad.LeaseWritable();
        ref double gRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gLease.Span));
        ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(bLease.Span));
        int vw = System.Numerics.Vector<double>.Count;
        for (int v = 0; v < numVertices; v++)
        {
            int rowBase = v * outputChannels;
            int oc = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && outputChannels >= vw)
            {
                for (; oc <= outputChannels - vw; oc += vw)
                {
                    ref byte dstB = ref Unsafe.As<double, byte>(ref Unsafe.Add(ref bRef, oc));
                    var bv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref dstB);
                    var gv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref gRef, rowBase + oc)));
                    Unsafe.WriteUnaligned(ref dstB, bv + gv);
                }
            }
            for (; oc < outputChannels; oc++)
                Unsafe.Add(ref bRef, oc) += Unsafe.Add(ref gRef, rowBase + oc);
        }
        return biasGrad;
    }

    private static void BuildLaplacianCsrFloat<T>(
        ReadOnlySpan<T> lapSpan, int numVertices,
        out int[] rowOffsets, out int[] colIndices, out double[] values)
    {
        ref float lap = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lapSpan));
        rowOffsets = ArrayPool<int>.Shared.Rent(numVertices + 1);
        int nnz = 0;
        for (int v = 0; v < numVertices; v++)
        {
            rowOffsets[v] = nnz;
            int rowBase = v * numVertices;
            for (int j = 0; j < numVertices; j++)
            {
                double w = Unsafe.Add(ref lap, rowBase + j);
                if (Math.Abs(w) > 1e-15) nnz++;
            }
        }
        rowOffsets[numVertices] = nnz;
        colIndices = ArrayPool<int>.Shared.Rent(nnz > 0 ? nnz : 1);
        values = ArrayPool<double>.Shared.Rent(nnz > 0 ? nnz : 1);
        int pos = 0;
        for (int v = 0; v < numVertices; v++)
        {
            int rowBase = v * numVertices;
            for (int j = 0; j < numVertices; j++)
            {
                double w = Unsafe.Add(ref lap, rowBase + j);
                if (Math.Abs(w) > 1e-15)
                {
                    colIndices[pos] = j;
                    values[pos] = w;
                    pos++;
                }
            }
        }
    }

    private static void BuildLaplacianCsrDouble<T>(
        ReadOnlySpan<T> lapSpan, int numVertices,
        out int[] rowOffsets, out int[] colIndices, out double[] values)
    {
        ref double lap = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lapSpan));
        rowOffsets = ArrayPool<int>.Shared.Rent(numVertices + 1);
        int nnz = 0;
        for (int v = 0; v < numVertices; v++)
        {
            rowOffsets[v] = nnz;
            int rowBase = v * numVertices;
            for (int j = 0; j < numVertices; j++)
            {
                double w = Unsafe.Add(ref lap, rowBase + j);
                if (Math.Abs(w) > 1e-15) nnz++;
            }
        }
        rowOffsets[numVertices] = nnz;
        colIndices = ArrayPool<int>.Shared.Rent(nnz > 0 ? nnz : 1);
        values = ArrayPool<double>.Shared.Rent(nnz > 0 ? nnz : 1);
        int pos = 0;
        for (int v = 0; v < numVertices; v++)
        {
            int rowBase = v * numVertices;
            for (int j = 0; j < numVertices; j++)
            {
                double w = Unsafe.Add(ref lap, rowBase + j);
                if (Math.Abs(w) > 1e-15)
                {
                    colIndices[pos] = j;
                    values[pos] = w;
                    pos++;
                }
            }
        }
    }

    private static void SpMmCsrDouble(
        int[] rowOffsets, int[] colIndices, double[] values,
        double[] src, double[] dst, int numVertices, int channels)
    {
        Array.Clear(dst, 0, numVertices * channels);
        for (int v = 0; v < numVertices; v++)
        {
            int start = rowOffsets[v], end = rowOffsets[v + 1];
            int dstBase = v * channels;
            for (int e = start; e < end; e++)
            {
                int j = colIndices[e];
                double w = values[e];
                int srcBase = j * channels;
                for (int c = 0; c < channels; c++)
                    dst[dstBase + c] += w * src[srcBase + c];
            }
        }
    }

    private static void ApplyTaylorDiffusionDouble(
        int[] rowOffsets, int[] colIndices, double[] values,
        double[] src, double[] diffused, double[] bufA, double[] bufB,
        int numVertices, int channels, double t)
    {
        int total = numVertices * channels;
        double t2 = t * t / 2.0;
        double t3 = t * t * t / 6.0;
        double t4 = t * t * t * t / 24.0;
        Array.Copy(src, diffused, total);

        SpMmCsrDouble(rowOffsets, colIndices, values, src, bufA, numVertices, channels);
        for (int i = 0; i < total; i++) diffused[i] -= t * bufA[i];

        SpMmCsrDouble(rowOffsets, colIndices, values, bufA, bufB, numVertices, channels);
        for (int i = 0; i < total; i++) diffused[i] += t2 * bufB[i];

        SpMmCsrDouble(rowOffsets, colIndices, values, bufB, bufA, numVertices, channels);
        for (int i = 0; i < total; i++) diffused[i] -= t3 * bufA[i];

        SpMmCsrDouble(rowOffsets, colIndices, values, bufA, bufB, numVertices, channels);
        for (int i = 0; i < total; i++) diffused[i] += t4 * bufB[i];
    }

    private static Tensor<T> DiffusionConvFloat<T>(
        Tensor<T> vertexFeatures, Tensor<T> laplacian, Tensor<T> weights, Tensor<T> biases, float t)
    {
        int numVertices = vertexFeatures._shape[0];
        int inputChannels = vertexFeatures._shape[1];
        int outputChannels = weights._shape[0];
        int totalIn = numVertices * inputChannels;

        using var vLease = vertexFeatures.Lease();
        using var lLease = laplacian.Lease();
        using var wLease = weights.Lease();
        using var bLease = biases.Lease();

        ref float vRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(vLease.Span));
        ref float wRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(wLease.Span));
        ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(bLease.Span));

        BuildLaplacianCsrFloat(lLease.Span, numVertices, out var rowOff, out var colIdx, out var vals);
        double[] srcD = ArrayPool<double>.Shared.Rent(totalIn);
        double[] diffusedD = ArrayPool<double>.Shared.Rent(totalIn);
        double[] bufA = ArrayPool<double>.Shared.Rent(totalIn);
        double[] bufB = ArrayPool<double>.Shared.Rent(totalIn);
        try
        {
            for (int i = 0; i < totalIn; i++) srcD[i] = Unsafe.Add(ref vRef, i);
            ApplyTaylorDiffusionDouble(rowOff, colIdx, vals, srcD, diffusedD, bufA, bufB, numVertices, inputChannels, t);

            var output = new Tensor<T>(new[] { numVertices, outputChannels });
            using var oLease = output.LeaseWritable();
            ref float oRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(oLease.Span));
            for (int v = 0; v < numVertices; v++)
            {
                int dBase = v * inputChannels;
                int oBase = v * outputChannels;
                for (int oc = 0; oc < outputChannels; oc++)
                {
                    float sum = Unsafe.Add(ref bRef, oc);
                    int wBase = oc * inputChannels;
                    for (int ic = 0; ic < inputChannels; ic++)
                        sum += (float)diffusedD[dBase + ic] * Unsafe.Add(ref wRef, wBase + ic);
                    Unsafe.Add(ref oRef, oBase + oc) = sum;
                }
            }
            return output;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rowOff);
            ArrayPool<int>.Shared.Return(colIdx);
            ArrayPool<double>.Shared.Return(vals);
            ArrayPool<double>.Shared.Return(srcD);
            ArrayPool<double>.Shared.Return(diffusedD);
            ArrayPool<double>.Shared.Return(bufA);
            ArrayPool<double>.Shared.Return(bufB);
        }
    }

    private static Tensor<T> DiffusionConvDouble<T>(
        Tensor<T> vertexFeatures, Tensor<T> laplacian, Tensor<T> weights, Tensor<T> biases, double t)
    {
        int numVertices = vertexFeatures._shape[0];
        int inputChannels = vertexFeatures._shape[1];
        int outputChannels = weights._shape[0];
        int totalIn = numVertices * inputChannels;

        using var vLease = vertexFeatures.Lease();
        using var lLease = laplacian.Lease();
        using var wLease = weights.Lease();
        using var bLease = biases.Lease();

        ref double vRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(vLease.Span));
        ref double wRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(wLease.Span));
        ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(bLease.Span));

        BuildLaplacianCsrDouble(lLease.Span, numVertices, out var rowOff, out var colIdx, out var vals);
        double[] srcD = ArrayPool<double>.Shared.Rent(totalIn);
        double[] diffusedD = ArrayPool<double>.Shared.Rent(totalIn);
        double[] bufA = ArrayPool<double>.Shared.Rent(totalIn);
        double[] bufB = ArrayPool<double>.Shared.Rent(totalIn);
        try
        {
            for (int i = 0; i < totalIn; i++) srcD[i] = Unsafe.Add(ref vRef, i);
            ApplyTaylorDiffusionDouble(rowOff, colIdx, vals, srcD, diffusedD, bufA, bufB, numVertices, inputChannels, t);

            var output = new Tensor<T>(new[] { numVertices, outputChannels });
            using var oLease = output.LeaseWritable();
            ref double oRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(oLease.Span));
            for (int v = 0; v < numVertices; v++)
            {
                int dBase = v * inputChannels;
                int oBase = v * outputChannels;
                for (int oc = 0; oc < outputChannels; oc++)
                {
                    double sum = Unsafe.Add(ref bRef, oc);
                    int wBase = oc * inputChannels;
                    for (int ic = 0; ic < inputChannels; ic++)
                        sum += diffusedD[dBase + ic] * Unsafe.Add(ref wRef, wBase + ic);
                    Unsafe.Add(ref oRef, oBase + oc) = sum;
                }
            }
            return output;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rowOff);
            ArrayPool<int>.Shared.Return(colIdx);
            ArrayPool<double>.Shared.Return(vals);
            ArrayPool<double>.Shared.Return(srcD);
            ArrayPool<double>.Shared.Return(diffusedD);
            ArrayPool<double>.Shared.Return(bufA);
            ArrayPool<double>.Shared.Return(bufB);
        }
    }

    private static (Tensor<T> inputGrad, Tensor<T> weightGrad, Tensor<T> biasGrad) DiffusionConvBackwardFloat<T>(
        Tensor<T> outputGradient, Tensor<T> vertexFeatures, Tensor<T> laplacian, Tensor<T> weights, float t)
    {
        int numVertices = vertexFeatures._shape[0];
        int inputChannels = vertexFeatures._shape[1];
        int outputChannels = outputGradient._shape[1];
        int totalIn = numVertices * inputChannels;

        using var gLease = outputGradient.Lease();
        using var vLease = vertexFeatures.Lease();
        using var lLease = laplacian.Lease();
        using var wLease = weights.Lease();

        ref float gRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gLease.Span));
        ref float vRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(vLease.Span));
        ref float wRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(wLease.Span));

        BuildLaplacianCsrFloat(lLease.Span, numVertices, out var rowOff, out var colIdx, out var vals);
        double[] srcD = ArrayPool<double>.Shared.Rent(totalIn);
        double[] diffusedD = ArrayPool<double>.Shared.Rent(totalIn);
        double[] bufA = ArrayPool<double>.Shared.Rent(totalIn);
        double[] bufB = ArrayPool<double>.Shared.Rent(totalIn);
        try
        {
            for (int i = 0; i < totalIn; i++) srcD[i] = Unsafe.Add(ref vRef, i);
            ApplyTaylorDiffusionDouble(rowOff, colIdx, vals, srcD, diffusedD, bufA, bufB, numVertices, inputChannels, t);

            var biasGrad = new Tensor<T>(new[] { outputChannels });
            var weightGrad = new Tensor<T>(new[] { outputChannels, inputChannels });
            var inputGrad = new Tensor<T>(new[] { numVertices, inputChannels });
            using var bgLease = biasGrad.LeaseWritable();
            using var wgLease = weightGrad.LeaseWritable();
            using var igLease = inputGrad.LeaseWritable();
            ref float bgRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(bgLease.Span));
            ref float wgRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(wgLease.Span));
            ref float igRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(igLease.Span));

            for (int v = 0; v < numVertices; v++)
            {
                int gBase = v * outputChannels;
                int dBase = v * inputChannels;
                for (int oc = 0; oc < outputChannels; oc++)
                {
                    float g = Unsafe.Add(ref gRef, gBase + oc);
                    Unsafe.Add(ref bgRef, oc) += g;
                    int wgBase = oc * inputChannels;
                    for (int ic = 0; ic < inputChannels; ic++)
                        Unsafe.Add(ref wgRef, wgBase + ic) += g * (float)diffusedD[dBase + ic];
                }
            }

            Array.Clear(srcD, 0, totalIn);
            for (int v = 0; v < numVertices; v++)
            {
                int gBase = v * outputChannels;
                int lBase = v * inputChannels;
                for (int oc = 0; oc < outputChannels; oc++)
                {
                    double g = Unsafe.Add(ref gRef, gBase + oc);
                    int wBase = oc * inputChannels;
                    for (int ic = 0; ic < inputChannels; ic++)
                        srcD[lBase + ic] += g * Unsafe.Add(ref wRef, wBase + ic);
                }
            }

            ApplyTaylorDiffusionDouble(rowOff, colIdx, vals, srcD, diffusedD, bufA, bufB, numVertices, inputChannels, t);
            for (int i = 0; i < totalIn; i++) Unsafe.Add(ref igRef, i) = (float)diffusedD[i];
            return (inputGrad, weightGrad, biasGrad);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rowOff);
            ArrayPool<int>.Shared.Return(colIdx);
            ArrayPool<double>.Shared.Return(vals);
            ArrayPool<double>.Shared.Return(srcD);
            ArrayPool<double>.Shared.Return(diffusedD);
            ArrayPool<double>.Shared.Return(bufA);
            ArrayPool<double>.Shared.Return(bufB);
        }
    }

    private static (Tensor<T> inputGrad, Tensor<T> weightGrad, Tensor<T> biasGrad) DiffusionConvBackwardDouble<T>(
        Tensor<T> outputGradient, Tensor<T> vertexFeatures, Tensor<T> laplacian, Tensor<T> weights, double t)
    {
        int numVertices = vertexFeatures._shape[0];
        int inputChannels = vertexFeatures._shape[1];
        int outputChannels = outputGradient._shape[1];
        int totalIn = numVertices * inputChannels;

        using var gLease = outputGradient.Lease();
        using var vLease = vertexFeatures.Lease();
        using var lLease = laplacian.Lease();
        using var wLease = weights.Lease();

        ref double gRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gLease.Span));
        ref double vRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(vLease.Span));
        ref double wRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(wLease.Span));

        BuildLaplacianCsrDouble(lLease.Span, numVertices, out var rowOff, out var colIdx, out var vals);
        double[] srcD = ArrayPool<double>.Shared.Rent(totalIn);
        double[] diffusedD = ArrayPool<double>.Shared.Rent(totalIn);
        double[] bufA = ArrayPool<double>.Shared.Rent(totalIn);
        double[] bufB = ArrayPool<double>.Shared.Rent(totalIn);
        try
        {
            for (int i = 0; i < totalIn; i++) srcD[i] = Unsafe.Add(ref vRef, i);
            ApplyTaylorDiffusionDouble(rowOff, colIdx, vals, srcD, diffusedD, bufA, bufB, numVertices, inputChannels, t);

            var biasGrad = new Tensor<T>(new[] { outputChannels });
            var weightGrad = new Tensor<T>(new[] { outputChannels, inputChannels });
            var inputGrad = new Tensor<T>(new[] { numVertices, inputChannels });
            using var bgLease = biasGrad.LeaseWritable();
            using var wgLease = weightGrad.LeaseWritable();
            using var igLease = inputGrad.LeaseWritable();
            ref double bgRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(bgLease.Span));
            ref double wgRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(wgLease.Span));
            ref double igRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(igLease.Span));

            for (int v = 0; v < numVertices; v++)
            {
                int gBase = v * outputChannels;
                int dBase = v * inputChannels;
                for (int oc = 0; oc < outputChannels; oc++)
                {
                    double g = Unsafe.Add(ref gRef, gBase + oc);
                    Unsafe.Add(ref bgRef, oc) += g;
                    int wgBase = oc * inputChannels;
                    for (int ic = 0; ic < inputChannels; ic++)
                        Unsafe.Add(ref wgRef, wgBase + ic) += g * diffusedD[dBase + ic];
                }
            }

            Array.Clear(srcD, 0, totalIn);
            for (int v = 0; v < numVertices; v++)
            {
                int gBase = v * outputChannels;
                int lBase = v * inputChannels;
                for (int oc = 0; oc < outputChannels; oc++)
                {
                    double g = Unsafe.Add(ref gRef, gBase + oc);
                    int wBase = oc * inputChannels;
                    for (int ic = 0; ic < inputChannels; ic++)
                        srcD[lBase + ic] += g * Unsafe.Add(ref wRef, wBase + ic);
                }
            }

            ApplyTaylorDiffusionDouble(rowOff, colIdx, vals, srcD, diffusedD, bufA, bufB, numVertices, inputChannels, t);
            for (int i = 0; i < totalIn; i++) Unsafe.Add(ref igRef, i) = diffusedD[i];
            return (inputGrad, weightGrad, biasGrad);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rowOff);
            ArrayPool<int>.Shared.Return(colIdx);
            ArrayPool<double>.Shared.Return(vals);
            ArrayPool<double>.Shared.Return(srcD);
            ArrayPool<double>.Shared.Return(diffusedD);
            ArrayPool<double>.Shared.Return(bufA);
            ArrayPool<double>.Shared.Return(bufB);
        }
    }

    #endregion
}
