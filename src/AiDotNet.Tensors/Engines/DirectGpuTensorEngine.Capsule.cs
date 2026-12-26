using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Partial class containing GPU-resident capsule network operations.
/// </summary>
public partial class DirectGpuTensorEngine
{
    /// <summary>
    /// GPU-resident Squash activation for capsule networks.
    /// Formula: squash(v) = ||v||^2 / (1 + ||v||^2) * v / ||v||
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="input">The GPU-resident input tensor with shape [..., capsuleDim].</param>
    /// <param name="axis">The axis over which to compute squash (default: -1 for last axis).</param>
    /// <param name="epsilon">Small value for numerical stability (default: 1e-8).</param>
    /// <returns>The GPU-resident output tensor with the same shape as input.</returns>
    /// <exception cref="InvalidOperationException">Thrown when no GPU backend is available.</exception>
    /// <remarks>
    /// <para>
    /// The squash function is the standard non-linear activation used in capsule networks.
    /// It ensures that the output vector length is between 0 and 1, representing the probability
    /// that the entity represented by the capsule exists.
    /// </para>
    /// </remarks>
    public Tensor<T> SquashGpu<T>(Tensor<T> input, int axis = -1, float epsilon = 1e-8f)
    {
        ThrowIfDoubleHasNoCpuVersion<T>(nameof(SquashGpu));
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend))
            throw new InvalidOperationException("No GPU backend available for SquashGpu");

        int rank = input.Shape.Length;
        if (axis < 0) axis = rank + axis;
        if (axis < 0 || axis >= rank)
            throw new ArgumentOutOfRangeException(nameof(axis), "Axis out of range");

        // For squash over the last dimension (most common case)
        if (axis == rank - 1)
        {
            int capsuleDim = input.Shape[rank - 1];
            int numCapsules = input.Length / capsuleDim;

            OwnedBuffer outputBuffer = default;
            try
            {
                outputBuffer = AllocateFullyWrittenOutputBuffer(backend, input.Length);
                backend.Squash(input.Buffer, outputBuffer.Buffer, numCapsules, capsuleDim, epsilon);
                var resultLast = DeferTensorResult<T>(backend, outputBuffer.Buffer, input.Length, input.Shape.ToArray());
                outputBuffer.RelinquishOwnership();
                return resultLast;
            }
            finally
            {
                outputBuffer.DisposeAfterQueuedUse(backend);
            }
        }

        // For squash over a non-last axis, we need to permute the tensor
        // to move the target axis to the end, apply squash, then permute back
        var permutation = new int[rank];
        int j = 0;
        for (int i = 0; i < rank; i++)
        {
            if (i != axis) permutation[j++] = i;
        }
        permutation[rank - 1] = axis;

        // Permute input to move axis to end
        var permutedInput = PermuteGpu(input, permutation);

        int permutedCapsuleDim = permutedInput.Shape[rank - 1];
        int permutedNumCapsules = permutedInput.Length / permutedCapsuleDim;

        OwnedBuffer permutedOutputBuffer = default;
        Tensor<T>? permutedOutput = null;
        try
        {
            permutedOutputBuffer = AllocateFullyWrittenOutputBuffer(backend, permutedInput.Length);
            backend.Squash(permutedInput.Buffer, permutedOutputBuffer.Buffer, permutedNumCapsules, permutedCapsuleDim, epsilon);
            permutedOutput = DeferTensorResult<T>(backend, permutedOutputBuffer.Buffer, permutedInput.Length, permutedInput.Shape.ToArray());
            permutedOutputBuffer.RelinquishOwnership();

            // Build inverse permutation and permute back
            var inversePermutation = new int[rank];
            for (int i = 0; i < rank; i++)
            {
                inversePermutation[permutation[i]] = i;
            }

            return PermuteGpu(permutedOutput, inversePermutation);
        }
        finally
        {
            permutedOutputBuffer.DisposeAfterQueuedUse(backend);
            permutedInput.Dispose();
            permutedOutput?.Dispose();
        }
    }

    /// <summary>
    /// GPU-resident Squash backward operation for capsule networks.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="gradOutput">The GPU-resident gradient from the next layer.</param>
    /// <param name="input">The GPU-resident input tensor from the forward pass.</param>
    /// <param name="axis">The axis over which squash was computed (default: -1 for last axis).</param>
    /// <param name="epsilon">Small value for numerical stability (default: 1e-8).</param>
    /// <returns>The gradient with respect to the input.</returns>
    /// <exception cref="InvalidOperationException">Thrown when no GPU backend is available.</exception>
    public Tensor<T> SquashBackwardGpu<T>(
        Tensor<T> gradOutput,
        Tensor<T> input,
        int axis = -1,
        float epsilon = 1e-8f)
    {
        ThrowIfDoubleHasNoCpuVersion<T>(nameof(SquashBackwardGpu));
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend))
            throw new InvalidOperationException("No GPU backend available for SquashBackwardGpu");

        int rank = input.Shape.Length;
        if (axis < 0) axis = rank + axis;
        if (axis < 0 || axis >= rank)
            throw new ArgumentOutOfRangeException(nameof(axis), "Axis out of range");

        // For squash backward over the last dimension
        if (axis == rank - 1)
        {
            int capsuleDim = input.Shape[rank - 1];
            int numCapsules = input.Length / capsuleDim;

            OwnedBuffer gradInputBuffer = default;
            try
            {
                gradInputBuffer = AllocateFullyWrittenOutputBuffer(backend, input.Length);
                backend.SquashBackward(gradOutput.Buffer, input.Buffer, gradInputBuffer.Buffer, numCapsules, capsuleDim, epsilon);
                var resultLast = DeferTensorResult<T>(backend, gradInputBuffer.Buffer, input.Length, input.Shape.ToArray());
                gradInputBuffer.RelinquishOwnership();
                return resultLast;
            }
            finally
            {
                gradInputBuffer.DisposeAfterQueuedUse(backend);
            }
        }

        // For squash backward over a non-last axis, permute to move axis to end
        var permutation = new int[rank];
        int j = 0;
        for (int i = 0; i < rank; i++)
        {
            if (i != axis) permutation[j++] = i;
        }
        permutation[rank - 1] = axis;

        var permutedGradOutput = PermuteGpu(gradOutput, permutation);
        var permutedInput = PermuteGpu(input, permutation);

        int permutedCapsuleDim = permutedInput.Shape[rank - 1];
        int permutedNumCapsules = permutedInput.Length / permutedCapsuleDim;

        OwnedBuffer permutedGradInputBuffer = default;
        Tensor<T>? permutedGradInput = null;
        try
        {
            permutedGradInputBuffer = AllocateFullyWrittenOutputBuffer(backend, permutedInput.Length);
            backend.SquashBackward(permutedGradOutput.Buffer, permutedInput.Buffer, permutedGradInputBuffer.Buffer,
                permutedNumCapsules, permutedCapsuleDim, epsilon);
            permutedGradInput = DeferTensorResult<T>(backend, permutedGradInputBuffer.Buffer, permutedInput.Length,
                permutedInput.Shape.ToArray());
            permutedGradInputBuffer.RelinquishOwnership();

            // Build inverse permutation and permute back
            var inversePermutation = new int[rank];
            for (int i = 0; i < rank; i++)
            {
                inversePermutation[permutation[i]] = i;
            }

            return PermuteGpu(permutedGradInput, inversePermutation);
        }
        finally
        {
            permutedGradInputBuffer.DisposeAfterQueuedUse(backend);
            permutedGradOutput.Dispose();
            permutedInput.Dispose();
            permutedGradInput?.Dispose();
        }
    }

    /// <summary>
    /// GPU-resident dynamic routing between capsules.
    /// This performs the iterative routing-by-agreement algorithm.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="predictions">Prediction vectors from lower capsules [batch, inputCapsules, outputCapsules, capsuleDim].</param>
    /// <param name="numIterations">Number of routing iterations (typically 3).</param>
    /// <param name="epsilon">Small value for numerical stability.</param>
    /// <returns>A tuple of (output capsules, coupling coefficients).</returns>
    /// <exception cref="InvalidOperationException">Thrown when no GPU backend is available.</exception>
    public (Tensor<T> Output, Tensor<T> Couplings) DynamicRoutingGpu<T>(
        Tensor<T> predictions,
        int numIterations = 3,
        float epsilon = 1e-8f)
    {
        ThrowIfDoubleHasNoCpuVersion<T>(nameof(DynamicRoutingGpu));
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend))
            throw new InvalidOperationException("No GPU backend available for DynamicRoutingGpu");

        // predictions shape: [batch, inputCapsules, outputCapsules, capsuleDim]
        if (predictions.Shape.Length != 4)
            throw new ArgumentException("Predictions must be 4D [batch, inputCapsules, outputCapsules, capsuleDim]");

        int batchSize = predictions.Shape[0];
        int inputCapsules = predictions.Shape[1];
        int outputCapsules = predictions.Shape[2];
        int capsuleDim = predictions.Shape[3];

        // Initialize coupling logits (b_ij) to zero: [batch, inputCapsules, outputCapsules]
        int couplingsSize = batchSize * inputCapsules * outputCapsules;
        Tensor<T> couplings;
        OwnedBuffer couplingsBuffer = default;
        try
        {
            couplingsBuffer = AllocateFullyWrittenOutputBuffer(backend, couplingsSize);
            backend.Fill(couplingsBuffer.Buffer, 0.0f, couplingsSize);
            couplings = DeferTensorResult<T>(backend, couplingsBuffer.Buffer, couplingsSize,
                new[] { batchSize, inputCapsules, outputCapsules });
            couplingsBuffer.RelinquishOwnership();
        }
        finally
        {
            couplingsBuffer.DisposeAfterQueuedUse(backend);
        }

        Tensor<T>? output = null;

        for (int iter = 0; iter < numIterations; iter++)
        {
            // Step 1: softmax over output capsules to get routing weights c_ij
            // couplings: [B, I, C] -> routingWeights: [B, I, C]
            var routingWeights = SoftmaxAxisGpu(couplings, axis: 2);

            // Step 2: weighted sum of predictions
            // routingWeights: [B, I, C] -> expand to [B, I, C, 1]
            // predictions: [B, I, C, D]
            // weightedPredictions = routingWeights * predictions -> [B, I, C, D]
            var routingExpanded = ReshapeGpu(routingWeights, [batchSize, inputCapsules, outputCapsules, 1]);
            var weightedPred = MultiplyGpu(predictions, routingExpanded);

            // Step 3: sum over input capsules to get s_j: [B, C, D]
            var summed = SumAxisGpu(weightedPred, axis: 1);

            // Step 4: squash to get output capsules v_j - dispose old output before reassignment
            var newOutput = SquashGpu(summed, axis: -1, epsilon);
            output?.Dispose();
            output = newOutput;

            // Step 5: update couplings (except on last iteration)
            if (iter < numIterations - 1)
            {
                // agreement = predictions dot output
                // predictions: [B, I, C, D], output: [B, C, D] -> expand to [B, 1, C, D]
                var outputExpanded = ReshapeGpu(output, [batchSize, 1, outputCapsules, capsuleDim]);
                var agreement = MultiplyGpu(predictions, outputExpanded);
                var agreementSum = SumAxisGpu(agreement, axis: 3); // [B, I, C]

                // couplings += agreement - dispose old couplings before reassignment
                var oldCouplings = couplings;
                couplings = AddGpu(couplings, agreementSum);
                oldCouplings.Dispose();

                // Dispose intermediate tensors from agreement computation
                outputExpanded.Dispose();
                agreement.Dispose();
                agreementSum.Dispose();
            }

            // Dispose intermediate tensors to free GPU memory
            routingWeights.Dispose();
            routingExpanded.Dispose();
            weightedPred.Dispose();
            summed.Dispose();
        }

        if (output is null)
            throw new InvalidOperationException("Dynamic routing failed to produce output. This indicates numIterations was 0 or an internal error occurred.");

        return (output, couplings);
    }

    /// <summary>
    /// GPU-resident capsule prediction computation.
    /// Computes predictions from input capsules to output capsules using learned weight matrices.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="input">GPU-resident input tensor [batch, inputCapsules, inputDim].</param>
    /// <param name="weights">Weight tensor [inputCapsules, outputCapsules, inputDim, outputDim].</param>
    /// <returns>GPU-resident predictions tensor [batch, inputCapsules, outputCapsules, outputDim].</returns>
    /// <remarks>
    /// <para>
    /// This computes: predictions[b,i,c,d] = sum_k(input[b,i,k] * weights[i,c,k,d])
    /// Uses a dedicated GPU kernel for maximum parallelism.
    /// </para>
    /// </remarks>
    public Tensor<T> CapsulePredictionsGpu<T>(Tensor<T> input, Tensor<T> weights)
    {
        ThrowIfDoubleHasNoCpuVersion<T>(nameof(CapsulePredictionsGpu));
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend))
            throw new InvalidOperationException("No GPU backend available for CapsulePredictionsGpu");

        if (input.Shape.Length != 3)
            throw new ArgumentException("Input must be 3D [batch, inputCapsules, inputDim]", nameof(input));

        if (weights.Shape.Length != 4)
            throw new ArgumentException("Weights must be 4D [inputCapsules, outputCapsules, inputDim, outputDim]", nameof(weights));

        int batchSize = input.Shape[0];
        int inputCapsules = input.Shape[1];
        int inputDim = input.Shape[2];

        int weightsInputCapsules = weights.Shape[0];
        int outputCapsules = weights.Shape[1];
        int weightsInputDim = weights.Shape[2];
        int outputDim = weights.Shape[3];

        if (inputCapsules != weightsInputCapsules)
            throw new ArgumentException($"Input capsules mismatch: input has {inputCapsules}, weights has {weightsInputCapsules}");

        if (inputDim != weightsInputDim)
            throw new ArgumentException($"Input dim mismatch: input has {inputDim}, weights has {weightsInputDim}");

        // Reuse resident GPU weights directly when available (no host readback or per-element float conversion).
        var weightsContiguous = weights.IsContiguous ? weights : weights.Contiguous();
        int outputSize = batchSize * inputCapsules * outputCapsules * outputDim;
        OwnedBuffer weightsBuffer = default, outputBuffer = default;
        try
        {
            weightsBuffer = GetWeightBufferPreferResident(backend, weightsContiguous, PersistentTensorRole.Weights);
            outputBuffer = AllocateFullyWrittenOutputBuffer(backend, outputSize);
            backend.CapsulePredictions(input.Buffer, weightsBuffer.Buffer, outputBuffer.Buffer,
                batchSize, inputCapsules, inputDim, outputCapsules, outputDim);
            var result = DeferTensorResult<T>(backend, outputBuffer.Buffer, outputSize,
                new[] { batchSize, inputCapsules, outputCapsules, outputDim });
            outputBuffer.RelinquishOwnership();
            return result;
        }
        finally
        {
            outputBuffer.DisposeAfterQueuedUse(backend);
            weightsBuffer.DisposeAfterQueuedUse(backend);
        }
    }

    /// <summary>
    /// GPU-resident capsule prediction computation with cached GPU weights.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="input">GPU-resident input tensor [batch, inputCapsules, inputDim].</param>
    /// <param name="weightsBuffer">GPU buffer containing weights [inputCapsules, outputCapsules, inputDim, outputDim].</param>
    /// <param name="outputCapsules">Number of output capsules.</param>
    /// <param name="outputDim">Dimension of each output capsule.</param>
    /// <returns>GPU-resident predictions tensor [batch, inputCapsules, outputCapsules, outputDim].</returns>
    public Tensor<T> CapsulePredictionsGpu<T>(Tensor<T> input, IGpuBuffer weightsBuffer, int outputCapsules, int outputDim)
    {
        ThrowIfDoubleHasNoCpuVersion<T>(nameof(CapsulePredictionsGpu));
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend))
            throw new InvalidOperationException("No GPU backend available for CapsulePredictionsGpu");

        if (input.Shape.Length != 3)
            throw new ArgumentException("Input must be 3D [batch, inputCapsules, inputDim]", nameof(input));

        int batchSize = input.Shape[0];
        int inputCapsules = input.Shape[1];
        int inputDim = input.Shape[2];

        int outputSize = batchSize * inputCapsules * outputCapsules * outputDim;
        OwnedBuffer outputBuffer = default;
        try
        {
            outputBuffer = AllocateFullyWrittenOutputBuffer(backend, outputSize);
            backend.CapsulePredictions(input.Buffer, weightsBuffer, outputBuffer.Buffer,
                batchSize, inputCapsules, inputDim, outputCapsules, outputDim);
            var result = DeferTensorResult<T>(backend, outputBuffer.Buffer, outputSize,
                new[] { batchSize, inputCapsules, outputCapsules, outputDim });
            outputBuffer.RelinquishOwnership();
            return result;
        }
        finally
        {
            outputBuffer.DisposeAfterQueuedUse(backend);
        }
    }

    /// <summary>
    /// GPU-resident capsule transform for CapsuleLayer.
    /// Transforms input capsules using per-capsule transformation matrices.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="input">GPU-resident input tensor [batch, inputCapsules, inputDim].</param>
    /// <param name="weights">Weight tensor [inputCapsules, inputDim, numCapsules, capsuleDim].</param>
    /// <returns>GPU-resident transformed tensor [batch, inputCapsules, numCapsules, capsuleDim].</returns>
    /// <remarks>
    /// <para>
    /// This computes: transformed[b,i,j,d] = sum_k(input[b,i,k] * weights[i,k,j,d])
    /// Uses a dedicated GPU kernel for maximum parallelism.
    /// </para>
    /// </remarks>
    public Tensor<T> CapsuleTransformGpu<T>(Tensor<T> input, Tensor<T> weights)
    {
        ThrowIfDoubleHasNoCpuVersion<T>(nameof(CapsuleTransformGpu));
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend))
            throw new InvalidOperationException("No GPU backend available for CapsuleTransformGpu");

        if (input.Shape.Length != 3)
            throw new ArgumentException("Input must be 3D [batch, inputCapsules, inputDim]", nameof(input));

        if (weights.Shape.Length != 4)
            throw new ArgumentException("Weights must be 4D [inputCapsules, inputDim, numCapsules, capsuleDim]", nameof(weights));

        int batchSize = input.Shape[0];
        int inputCapsules = input.Shape[1];
        int inputDim = input.Shape[2];

        int weightsInputCapsules = weights.Shape[0];
        int weightsInputDim = weights.Shape[1];
        int numCapsules = weights.Shape[2];
        int capsuleDim = weights.Shape[3];

        if (inputCapsules != weightsInputCapsules)
            throw new ArgumentException($"Input capsules mismatch: input has {inputCapsules}, weights has {weightsInputCapsules}");

        if (inputDim != weightsInputDim)
            throw new ArgumentException($"Input dim mismatch: input has {inputDim}, weights has {weightsInputDim}");

        // Reuse resident GPU weights directly when available (no host readback or per-element float conversion).
        var weightsContiguous = weights.IsContiguous ? weights : weights.Contiguous();
        int outputSize = batchSize * inputCapsules * numCapsules * capsuleDim;
        OwnedBuffer weightsBuffer = default, outputBuffer = default;
        try
        {
            weightsBuffer = GetWeightBufferPreferResident(backend, weightsContiguous, PersistentTensorRole.Weights);
            outputBuffer = AllocateFullyWrittenOutputBuffer(backend, outputSize);
            backend.CapsuleTransform(input.Buffer, weightsBuffer.Buffer, outputBuffer.Buffer,
                batchSize, inputCapsules, inputDim, numCapsules, capsuleDim);
            var result = DeferTensorResult<T>(backend, outputBuffer.Buffer, outputSize,
                new[] { batchSize, inputCapsules, numCapsules, capsuleDim });
            outputBuffer.RelinquishOwnership();
            return result;
        }
        finally
        {
            outputBuffer.DisposeAfterQueuedUse(backend);
            weightsBuffer.DisposeAfterQueuedUse(backend);
        }
    }

    /// <summary>
    /// GPU-resident capsule transform with cached GPU weights.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="input">GPU-resident input tensor [batch, inputCapsules, inputDim].</param>
    /// <param name="weightsBuffer">GPU buffer containing weights [inputCapsules, inputDim, numCapsules, capsuleDim].</param>
    /// <param name="numCapsules">Number of output capsules.</param>
    /// <param name="capsuleDim">Dimension of each output capsule.</param>
    /// <returns>GPU-resident transformed tensor [batch, inputCapsules, numCapsules, capsuleDim].</returns>
    public Tensor<T> CapsuleTransformGpu<T>(Tensor<T> input, IGpuBuffer weightsBuffer, int numCapsules, int capsuleDim)
    {
        ThrowIfDoubleHasNoCpuVersion<T>(nameof(CapsuleTransformGpu));
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend))
            throw new InvalidOperationException("No GPU backend available for CapsuleTransformGpu");

        if (input.Shape.Length != 3)
            throw new ArgumentException("Input must be 3D [batch, inputCapsules, inputDim]", nameof(input));

        int batchSize = input.Shape[0];
        int inputCapsules = input.Shape[1];
        int inputDim = input.Shape[2];

        int outputSize = batchSize * inputCapsules * numCapsules * capsuleDim;
        OwnedBuffer outputBuffer = default;
        try
        {
            outputBuffer = AllocateFullyWrittenOutputBuffer(backend, outputSize);
            backend.CapsuleTransform(input.Buffer, weightsBuffer, outputBuffer.Buffer,
                batchSize, inputCapsules, inputDim, numCapsules, capsuleDim);
            var result = DeferTensorResult<T>(backend, outputBuffer.Buffer, outputSize,
                new[] { batchSize, inputCapsules, numCapsules, capsuleDim });
            outputBuffer.RelinquishOwnership();
            return result;
        }
        finally
        {
            outputBuffer.DisposeAfterQueuedUse(backend);
        }
    }

    /// <summary>
    /// GPU-resident general capsule routing.
    /// Performs dynamic routing with given transformed inputs and initial coupling coefficients.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="transformedInput">Transformed capsule predictions [batch, inputCapsules, numCapsules, capsuleDim].</param>
    /// <param name="bias">Bias tensor [numCapsules * capsuleDim] to add after weighted sum.</param>
    /// <param name="numIterations">Number of routing iterations.</param>
    /// <param name="epsilon">Small value for numerical stability.</param>
    /// <returns>Output capsules [batch, numCapsules, capsuleDim].</returns>
    public Tensor<T> CapsuleRoutingGpu<T>(
        Tensor<T> transformedInput,
        Tensor<T> bias,
        int numIterations = 3,
        float epsilon = 1e-8f)
    {
        ThrowIfDoubleHasNoCpuVersion<T>(nameof(CapsuleRoutingGpu));
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend))
            throw new InvalidOperationException("No GPU backend available for CapsuleRoutingGpu");

        if (transformedInput.Shape.Length != 4)
            throw new ArgumentException("Transformed input must be 4D [batch, inputCapsules, numCapsules, capsuleDim]");

        int batchSize = transformedInput.Shape[0];
        int inputCapsules = transformedInput.Shape[1];
        int numCapsules = transformedInput.Shape[2];
        int capsuleDim = transformedInput.Shape[3];

        // Initialize coupling coefficients to uniform: [batch, inputCapsules, numCapsules]
        int couplingsSize = batchSize * inputCapsules * numCapsules;
        var biasContiguous = bias.IsContiguous ? bias : bias.Contiguous();
        OwnedBuffer couplingsBuffer = default, biasBuffer = default;
        Tensor<T>? couplings = null;
        try
        {
            couplingsBuffer = AllocateFullyWrittenOutputBuffer(backend, couplingsSize);
            float uniformCoeff = 1.0f / numCapsules;
            backend.Fill(couplingsBuffer.Buffer, uniformCoeff, couplingsSize);
            couplings = DeferTensorResult<T>(backend, couplingsBuffer.Buffer, couplingsSize,
                new[] { batchSize, inputCapsules, numCapsules });
            couplingsBuffer.RelinquishOwnership();

            // Reuse resident GPU bias directly when available (reshape [numCapsules*capsuleDim] -> [1, numCapsules, capsuleDim]).
            biasBuffer = GetWeightBufferPreferResident(backend, biasContiguous, PersistentTensorRole.Biases);
            var biasGpu = Lent(Tensor<T>.FromGpuBuffer(backend, biasBuffer.Buffer,
                new[] { 1, numCapsules, capsuleDim }, GpuTensorRole.Bias, ownsBuffer: false));

            Tensor<T>? output = null;

            for (int iter = 0; iter < numIterations; iter++)
            {
                // Step 1: Softmax over numCapsules (axis 2) to normalize couplings
                var routingWeights = SoftmaxAxisGpu(couplings, axis: 2);

                // Step 2: Weighted sum of transformed inputs
                var routingExpanded = ReshapeGpu(routingWeights, new[] { batchSize, inputCapsules, numCapsules, 1 });
                var weightedPred = MultiplyGpu(transformedInput, routingExpanded);

                // Step 3: Sum over input capsules (axis 1) to get s_j: [B, J, D]
                var weightedSum = SumAxisGpu(weightedPred, axis: 1);

                // Step 4: Add bias: [B, J, D] + [1, J, D]
                var withBias = AddGpu(weightedSum, biasGpu);

                // Step 5: Squash activation - dispose old output before reassignment
                var newOutput = SquashGpu(withBias, axis: -1, epsilon);
                output?.Dispose();
                output = newOutput;

                // Step 6: Update couplings (except on last iteration)
                if (iter < numIterations - 1)
                {
                    var outputExpanded = ReshapeGpu(output, new[] { batchSize, 1, numCapsules, capsuleDim });
                    var agreement = MultiplyGpu(transformedInput, outputExpanded);
                    var agreementSum = SumAxisGpu(agreement, axis: 3);

                    var oldCouplings = couplings;
                    couplings = AddGpu(couplings, agreementSum);
                    oldCouplings.Dispose();

                    outputExpanded.Dispose();
                    agreement.Dispose();
                    agreementSum.Dispose();
                }

                routingWeights.Dispose();
                routingExpanded.Dispose();
                weightedPred.Dispose();
                weightedSum.Dispose();
                withBias.Dispose();
            }

            if (output is null)
                throw new InvalidOperationException("Capsule routing failed to produce output. This indicates numIterations was 0 or an internal error occurred.");

            return output;
        }
        finally
        {
            couplings?.Dispose();
            biasBuffer.DisposeAfterQueuedUse(backend);
            couplingsBuffer.DisposeAfterQueuedUse(backend);
        }
    }

    /// <summary>
    /// GPU-resident softmax over a specific axis.
    /// </summary>
    private Tensor<T> SoftmaxAxisGpu<T>(Tensor<T> input, int axis)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend))
            throw new InvalidOperationException("No GPU backend available for SoftmaxAxisGpu");

        int rank = input.Shape.Length;
        if (axis < 0) axis = rank + axis;

        // If softmax is over the last axis, use the standard softmax
        if (axis == rank - 1)
        {
            return SoftmaxGpu<T>(input);
        }

        // Otherwise, permute to move axis to end, apply softmax, permute back
        var permutation = new int[rank];
        int j = 0;
        for (int i = 0; i < rank; i++)
        {
            if (i != axis) permutation[j++] = i;
        }
        permutation[rank - 1] = axis;

        var permuted = PermuteGpu(input, permutation);
        var softmaxed = SoftmaxGpu<T>(permuted);

        // Build inverse permutation
        var inversePermutation = new int[rank];
        for (int i = 0; i < rank; i++)
        {
            inversePermutation[permutation[i]] = i;
        }

        var result = PermuteGpu(softmaxed, inversePermutation);
        permuted.Dispose();
        softmaxed.Dispose();

        return result;
    }

}
