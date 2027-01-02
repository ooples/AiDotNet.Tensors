using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

// GPU-residency audit follow-ups: ops that CpuEngine exposes but DirectGpuTensorEngine
// did NOT override, so on a GPU device they silently ran on the CpuEngine base — which
// downloads every input from VRAM, computes on the host, and forces the next GPU op to
// re-upload (the "kernels missing on the GPU side fall back to CPU and the data keeps
// transferring back and forth" problem).
//
// These overrides keep the result GPU-resident by COMPOSING the op out of the existing
// GPU-resident primitive overrides (GEMM, scaled-add, etc.). That is also the maximum-
// performance path for this family: the heavy work is the GEMM, which already runs the
// tuned backend kernel; the only thing the fallback added was host transfers. Each
// primitive sub-op records its own backward on the tape, so the composed autodiff graph
// is gradient-equivalent to the fused CPU backward.
public partial class DirectGpuTensorEngine
{
    Tensor<T> IEngine.ImportanceSampling<T>(
        Tensor<T> tValuesCoarse,
        Tensor<T> weightsCoarse,
        int numFineSamples)
    {
        using var __gpuOp = EnterGpuOp();
        if (tValuesCoarse is null) throw new ArgumentNullException(nameof(tValuesCoarse));
        if (weightsCoarse is null) throw new ArgumentNullException(nameof(weightsCoarse));
        if (numFineSamples <= 0)
            throw new ArgumentOutOfRangeException(nameof(numFineSamples),
                "Number of fine samples must be positive.");
        if (tValuesCoarse.Rank != 2 || weightsCoarse.Rank != 2)
            throw new ArgumentException(
                "Importance sampling expects rank-2 [numRays, numCoarseSamples] tensors.");
        if (tValuesCoarse._shape[0] != weightsCoarse._shape[0] ||
            tValuesCoarse._shape[1] != weightsCoarse._shape[1])
            throw new ArgumentException("Coarse t-values and weights must have identical shapes.");
        int numRays = tValuesCoarse._shape[0];
        int numCoarseSamples = tValuesCoarse._shape[1];
        if (numCoarseSamples <= 0)
            throw new ArgumentException(
                "Importance sampling requires at least one coarse sample per ray.");
        if (typeof(T) != typeof(float) || numRays == 0 || !TryGetBackend(out var backend) ||
            backend is not IImportanceSamplingBackend importanceBackend)
            return base.ImportanceSampling(tValuesCoarse, weightsCoarse, numFineSamples);

        using var tBuffer = GetOrAllocateBuffer(backend, tValuesCoarse);
        using var weightBuffer = GetOrAllocateBuffer(backend, weightsCoarse);
        return DispatchDeferredGpuOp<T>(backend, checked(numRays * numFineSamples),
            new[] { numRays, numFineSamples }, output =>
                importanceBackend.ImportanceSampling(
                    tBuffer.Buffer,
                    weightBuffer.Buffer,
                    output,
                    numRays,
                    numCoarseSamples,
                    numFineSamples,
                    GpuRandomSeed.StatelessImportanceSampling));
    }

    Tensor<int> IEngine.GenerateSpiralIndices<T>(
        Tensor<T> vertices,
        Tensor<int> faces,
        int spiralLength)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.MixedElementTypes);

        if (vertices is null) throw new ArgumentNullException(nameof(vertices));
        if (faces is null) throw new ArgumentNullException(nameof(faces));
        if (vertices.Rank != 2 || vertices._shape[1] != 3)
            throw new ArgumentException("Vertices must have shape [numVertices, 3].", nameof(vertices));
        if (faces.Rank != 2 || faces._shape[1] != 3)
            throw new ArgumentException("Faces must have shape [numFaces, 3].", nameof(faces));
        if (spiralLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(spiralLength),
                "Spiral length must be positive.");
        int numVertices = vertices._shape[0];
        int numFaces = faces._shape[0];
        if (typeof(T) != typeof(float) || numVertices == 0 || numVertices > 16_777_216 ||
            !TryGetBackend(out var backend) || backend is not ISpiralIndicesBackend spiralBackend)
            return base.GenerateSpiralIndices(vertices, faces, spiralLength);

        using var vertexBuffer = GetOrAllocateBuffer(backend, vertices);
        using var faceBuffer = GetOrAllocateBuffer(backend, faces);
        using var visited = AllocateOutputBuffer(backend, numVertices);
        using var currentRing = AllocateOutputBuffer(backend, numVertices);
        using var nextRing = AllocateOutputBuffer(backend, numVertices);
        int outputLength = checked(numVertices * spiralLength);
        return DispatchDeferredGpuOp<int>(backend, outputLength,
            new[] { numVertices, spiralLength }, output =>
                spiralBackend.GenerateSpiralIndices(
                    vertexBuffer.Buffer,
                    faceBuffer.Buffer,
                    visited.Buffer,
                    currentRing.Buffer,
                    nextRing.Buffer,
                    output,
                    numVertices,
                    numFaces,
                    spiralLength));
    }

    /// <inheritdoc/>
    public override Tensor<T> MultiresolutionHashEncoding<T>(
        Tensor<T> positions,
        Tensor<T>[] hashTables,
        int baseResolution,
        double perLevelScale,
        int featuresPerLevel,
        HashGridAlignment alignment = HashGridAlignment.TinyCudaNn)
    {
        using var __gpuOp = EnterGpuOp();
        InstantNGPOperations.ValidateHashEncodingArguments(positions, hashTables, featuresPerLevel);
        var levels = InstantNGPOperations.ComputeHashGridLevels(
            hashTables.Length, baseResolution, perLevelScale, alignment);
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive ||
            positions.Length == 0 || !TryGetBackend(out var backend) ||
            backend is not IInstantNgpBackend instantNgp)
            return base.MultiresolutionHashEncoding(
                positions, hashTables, baseResolution, perLevelScale, featuresPerLevel, alignment);

        int numPoints = positions._shape[0];
        int totalFeatures = checked(hashTables.Length * featuresPerLevel);

        using var positionBuffer = GetOrAllocateBuffer(backend, positions);
        var tableBuffers = new OwnedBuffer[hashTables.Length];
        int initializedBuffers = 0;
        try
        {
            for (int level = 0; level < hashTables.Length; level++)
            {
                tableBuffers[level] = GetOrAllocateBuffer(backend, hashTables[level]);
                initializedBuffers++;
            }

            return DispatchDeferredGpuOp<T>(backend, checked(numPoints * totalFeatures),
                new[] { numPoints, totalFeatures }, output =>
                {
                    for (int level = 0; level < hashTables.Length; level++)
                    {
                        instantNgp.HashGridEncodeLevel(
                            positionBuffer.Buffer,
                            tableBuffers[level].Buffer,
                            output,
                            numPoints,
                            levels[level].Scale,
                            levels[level].PositionOffset,
                            levels[level].GridResolution,
                            hashTables[level]._shape[0],
                            featuresPerLevel,
                            level * featuresPerLevel,
                            totalFeatures);
                    }
                });
        }
        finally
        {
            for (int level = 0; level < initializedBuffers; level++)
                tableBuffers[level].Dispose();
        }
    }

    /// <inheritdoc/>
    public override Tensor<T>[] MultiresolutionHashEncodingBackward<T>(
        Tensor<T> positions,
        Tensor<T>[] hashTables,
        int baseResolution,
        double perLevelScale,
        int featuresPerLevel,
        Tensor<T> outputGradient,
        HashGridAlignment alignment = HashGridAlignment.TinyCudaNn)
    {
        using var __gpuOp = EnterGpuOp();
        InstantNGPOperations.ValidateHashEncodingArguments(positions, hashTables, featuresPerLevel);
        if (outputGradient is null) throw new ArgumentNullException(nameof(outputGradient));
        var levels = InstantNGPOperations.ComputeHashGridLevels(
            hashTables.Length, baseResolution, perLevelScale, alignment);
        int numPoints = positions._shape[0];
        int totalFeatures = checked(hashTables.Length * featuresPerLevel);
        if (outputGradient.Length != checked(numPoints * totalFeatures))
            throw new ArgumentException(
                "Output gradient must have N * levels * featuresPerLevel elements.",
                nameof(outputGradient));
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive || positions.Length == 0 ||
            !TryGetBackend(out var backend) || backend is not IInstantNgpBackend instantNgp)
            return base.MultiresolutionHashEncodingBackward(
                positions, hashTables, baseResolution, perLevelScale, featuresPerLevel, outputGradient, alignment);

        using var positionBuffer = GetOrAllocateBuffer(backend, positions);
        using var gradientBuffer = GetOrAllocateBuffer(backend, outputGradient);
        var results = new Tensor<T>[hashTables.Length];
        try
        {
            for (int level = 0; level < hashTables.Length; level++)
            {
                int capturedLevel = level;
                int tableSize = hashTables[level]._shape[0];
                results[level] = DispatchDeferredGpuOp<T>(backend,
                    checked(tableSize * featuresPerLevel),
                    new[] { tableSize, featuresPerLevel }, tableGradient =>
                    {
                        instantNgp.HashGridEncodeLevelBackward(
                            positionBuffer.Buffer,
                            gradientBuffer.Buffer,
                            tableGradient,
                            numPoints,
                            levels[capturedLevel].Scale,
                            levels[capturedLevel].PositionOffset,
                            levels[capturedLevel].GridResolution,
                            tableSize,
                            featuresPerLevel,
                            capturedLevel * featuresPerLevel,
                            totalFeatures);
                    });
            }
            return results;
        }
        catch
        {
            foreach (var result in results)
                result?.Dispose();
            throw;
        }
    }

    Tensor<T> IEngine.TensorCTCLoss<T>(
        Tensor<T> logProbs,
        Tensor<int> targets,
        int[] inputLengths,
        int[] targetLengths,
        int blank)
    {
        using var __gpuOp = EnterGpuOp();
        if (logProbs is null) throw new ArgumentNullException(nameof(logProbs));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (inputLengths is null) throw new ArgumentNullException(nameof(inputLengths));
        if (targetLengths is null) throw new ArgumentNullException(nameof(targetLengths));
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        if (logProbs.Rank != 3)
            throw new ArgumentException("logProbs must be 3D [T, N, C].");

        int maxTime = logProbs._shape[0];
        int batchSize = logProbs._shape[1];
        int numClasses = logProbs._shape[2];
        if (inputLengths.Length != batchSize || targetLengths.Length != batchSize)
            throw new ArgumentException("inputLengths and targetLengths must have length == batchSize.");
        if (blank < 0 || blank >= numClasses)
            throw new ArgumentOutOfRangeException(nameof(blank),
                $"Blank index {blank} must be in [0, {numClasses}).");

        int totalTargets = 0;
        int maxTargetLength = 0;
        for (int n = 0; n < batchSize; n++)
        {
            int inputLength = inputLengths[n];
            int targetLength = targetLengths[n];
            if (inputLength < 0 || inputLength > maxTime)
                throw new ArgumentOutOfRangeException(nameof(inputLengths),
                    $"inputLengths[{n}]={inputLength} must be in [0, {maxTime}].");
            if (targetLength < 0)
                throw new ArgumentOutOfRangeException(nameof(targetLengths),
                    $"targetLengths[{n}]={targetLength} must be non-negative.");
            totalTargets = checked(totalTargets + targetLength);
            maxTargetLength = Math.Max(maxTargetLength, targetLength);
        }
        if (totalTargets > targets.Length)
            throw new ArgumentException(
                $"Sum of targetLengths ({totalTargets}) exceeds targets length ({targets.Length}).");

        var targetValues = new float[Math.Max(1, totalTargets)];
        for (int i = 0; i < totalTargets; i++)
        {
            int label = targets.GetFlat(i);
            if (label < 0 || label >= numClasses)
                throw new ArgumentOutOfRangeException(nameof(targets),
                    $"Target label {label} must be in [0, {numClasses}).");
            targetValues[i] = label;
        }

        if (typeof(T) != typeof(float) || IsTapeActive<T>() || Compilation.GraphMode.IsActive ||
            batchSize == 0 || maxTime == 0 || inputLengths.Any(static length => length == 0) ||
            !TryGetBackend(out var backend) || backend is not ICtcLossBackend ctcBackend)
            return base.TensorCTCLoss(logProbs, targets, inputLengths, targetLengths, blank);

        var inputLengthValues = new float[batchSize];
        var targetLengthValues = new float[batchSize];
        for (int n = 0; n < batchSize; n++)
        {
            inputLengthValues[n] = inputLengths[n];
            targetLengthValues[n] = targetLengths[n];
        }

        int maxStates = checked(2 * maxTargetLength + 1);
        using var logProbBuffer = GetOrAllocateBuffer(backend, logProbs);
        using var targetBuffer = GetOrAllocateBuffer(backend, targetValues);
        using var inputLengthBuffer = GetOrAllocateBuffer(backend, inputLengthValues);
        using var targetLengthBuffer = GetOrAllocateBuffer(backend, targetLengthValues);
        // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
        using var workspaceLease = AllocateTransientScratch(backend, checked(batchSize * 2 * maxStates));
        var workspace = workspaceLease.Buffer;
        return DispatchDeferredGpuOp<T>(backend, batchSize, new[] { batchSize }, losses =>
            ctcBackend.CtcLoss(
                logProbBuffer.Buffer,
                targetBuffer.Buffer,
                inputLengthBuffer.Buffer,
                targetLengthBuffer.Buffer,
                workspace,
                losses,
                maxTime,
                batchSize,
                numClasses,
                maxTargetLength,
                blank));
    }

    Tensor<T> IEngine.TensorMax<T>(Tensor<T> tensor, T value)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (typeof(T) != typeof(float) || tensor.Length == 0 || Compilation.GraphMode.IsActive || !TryGetBackend(out var backend))
            return base.TensorMax(tensor, value);

        float minF = Convert.ToSingle(value);
        if (ResidentStepActive && !AutocastUsesTypedElementwise)
        {
            var rout = CreateResidentOutput<T>(backend, tensor.Shape._dims);
            if (TryUnaryResidentInto(rout, tensor, (b, i, o, n) =>
                {
                    using var scalarLease = AllocateTransientScratch(b, n, fullyWritten: true);
                    b.Fill(scalarLease.Buffer, minF, n);
                    b.Max(i, scalarLease.Buffer, o, n);
                }, "TensorMaxScalarResident"))
            {
                Autodiff.DifferentiableOps.RecordUnary("TensorMax", rout, tensor, Autodiff.BackwardFunctions<T>.ClampMinBackward,
                    savedState: new[] { (object?)value ?? throw new InvalidOperationException("TensorMax value must not be null") });
                return rout;
            }
        }

        using var input = GetOrAllocateBuffer(backend, tensor);
        // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
        // Must use backend.Fill + backend.Max rather than Clamp(minF, +Inf): IEEE Max propagates NaN scalar bounds
        // and orders signed zeros (+0 vs -0), whereas Clamp ignores NaN bounds.
        using var scalarScratch = AllocateTransientScratch(backend, tensor.Length, fullyWritten: true);
        var scalar = scalarScratch.Buffer;
        backend.Fill(scalar, minF, tensor.Length);
        var result = DispatchDeferredGpuOp<T>(
            backend,
            tensor.Length,
            tensor.Shape.ToArray(),
            output => backend.Max(input.Buffer, scalar, output, tensor.Length),
            fullyWritten: true);
        Autodiff.DifferentiableOps.RecordUnary("TensorMax", result, tensor, Autodiff.BackwardFunctions<T>.ClampMinBackward,
            savedState: new[] { (object?)value ?? throw new InvalidOperationException("TensorMax value must not be null") });
        return result;
    }

    Tensor<T> IEngine.TensorMin<T>(Tensor<T> tensor, T value)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (typeof(T) != typeof(float) || tensor.Length == 0 || Compilation.GraphMode.IsActive || !TryGetBackend(out var backend))
            return base.TensorMin(tensor, value);

        float maxF = Convert.ToSingle(value);
        if (ResidentStepActive && !AutocastUsesTypedElementwise)
        {
            var rout = CreateResidentOutput<T>(backend, tensor.Shape._dims);
            if (TryUnaryResidentInto(rout, tensor, (b, i, o, n) =>
                {
                    using var scalarLease = AllocateTransientScratch(b, n, fullyWritten: true);
                    b.Fill(scalarLease.Buffer, maxF, n);
                    b.Min(i, scalarLease.Buffer, o, n);
                }, "TensorMinScalarResident"))
            {
                Autodiff.DifferentiableOps.RecordUnary("TensorMin", rout, tensor, Autodiff.BackwardFunctions<T>.ClampMaxBackward,
                    savedState: new[] { (object?)value ?? throw new InvalidOperationException("TensorMin value must not be null") });
                return rout;
            }
        }

        using var input = GetOrAllocateBuffer(backend, tensor);
        // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
        // Must use backend.Fill + backend.Min rather than Clamp(-Inf, maxF): IEEE Min propagates NaN scalar bounds
        // and orders signed zeros (-0 vs +0), whereas Clamp ignores NaN bounds.
        using var scalarScratch = AllocateTransientScratch(backend, tensor.Length, fullyWritten: true);
        var scalar = scalarScratch.Buffer;
        backend.Fill(scalar, maxF, tensor.Length);
        var result = DispatchDeferredGpuOp<T>(
            backend,
            tensor.Length,
            tensor.Shape.ToArray(),
            output => backend.Min(input.Buffer, scalar, output, tensor.Length),
            fullyWritten: true);
        Autodiff.DifferentiableOps.RecordUnary("TensorMin", result, tensor, Autodiff.BackwardFunctions<T>.ClampMaxBackward,
            savedState: new[] { (object?)value ?? throw new InvalidOperationException("TensorMin value must not be null") });
        return result;
    }

    Tensor<T> IEngine.RasterizeGaussians<T>(
        Tensor<T> means2D,
        Tensor<T> covariances2D,
        Tensor<T> colors,
        Tensor<T> opacities,
        Tensor<T> depths,
        int imageWidth,
        int imageHeight,
        int tileSize)
    {
        using var __gpuOp = EnterGpuOp();
        if (means2D is null) throw new ArgumentNullException(nameof(means2D));
        if (covariances2D is null) throw new ArgumentNullException(nameof(covariances2D));
        if (colors is null) throw new ArgumentNullException(nameof(colors));
        if (opacities is null) throw new ArgumentNullException(nameof(opacities));
        if (depths is null) throw new ArgumentNullException(nameof(depths));
        int numGaussians = means2D._shape[0];
        int numChannels = colors._shape[1];
        long imageLength = (long)imageWidth * imageHeight * numChannels;
        if (typeof(T) != typeof(float) || IsTapeActive<T>() || Compilation.GraphMode.IsActive ||
            !TryGetBackend(out var backend) || imageWidth <= 0 || imageHeight <= 0 ||
            imageLength > int.MaxValue || means2D.Rank != 2 || means2D._shape[1] != 2 ||
            covariances2D.Rank != 2 || covariances2D._shape[0] != numGaussians ||
            covariances2D._shape[1] != 3 || colors.Rank != 2 || colors._shape[0] != numGaussians ||
            opacities.Length != numGaussians || depths.Length != numGaussians)
            return base.RasterizeGaussians(means2D, covariances2D, colors, opacities, depths,
                imageWidth, imageHeight, tileSize);

        int numPixels = imageWidth * imageHeight;
        if (numGaussians == 0)
            return DispatchDeferredGpuOp<T>(backend, (int)imageLength,
                new[] { imageHeight, imageWidth, numChannels },
                output => backend.Fill(output, 0f, (int)imageLength));

        static T F(float value) => (T)(object)value;
        IEngine engine = this;
        Tensor<T> EqualMask(Tensor<T> left, Tensor<T> right) => engine.ScalarMinusTensor(
            F(1f), engine.TensorAdd(
                engine.TensorLessThan(left, right), engine.TensorGreaterThan(left, right)));

        // Stable front-to-back ordering without downloading depths. rank[i] counts
        // strictly smaller depths plus equal-depth Gaussians with a lower source index.
        var depthRows = engine.TensorBroadcastTo(
            engine.Reshape(depths, new[] { numGaussians, 1 }),
            new[] { numGaussians, numGaussians });
        var depthColumns = engine.TensorBroadcastTo(
            engine.Reshape(depths, new[] { 1, numGaussians }),
            new[] { numGaussians, numGaussians });
        var lessDepth = engine.TensorLessThan(depthColumns, depthRows);
        var equalDepth = EqualMask(depthRows, depthColumns);
        var earlierIndexData = new float[numGaussians * numGaussians];
        for (int i = 0; i < numGaussians; i++)
            for (int j = 0; j < i; j++)
                earlierIndexData[i * numGaussians + j] = 1f;
        var earlierIndex = new Tensor<T>((T[])(object)earlierIndexData,
            new[] { numGaussians, numGaussians });
        var ranks = ReduceAxisGpu(
            engine.TensorAdd(lessDepth, engine.TensorMultiply(equalDepth, earlierIndex)),
            new[] { 1 }, keepDims: false, backend, ReduceOperation.Sum);
        var positionsData = new float[numGaussians];
        for (int i = 0; i < numGaussians; i++) positionsData[i] = i;
        var sortedPositions = engine.TensorBroadcastTo(
            engine.Reshape(new Tensor<T>((T[])(object)positionsData, new[] { numGaussians }),
                new[] { numGaussians, 1 }),
            new[] { numGaussians, numGaussians });
        var rankColumns = engine.TensorBroadcastTo(
            engine.Reshape(ranks, new[] { 1, numGaussians }),
            new[] { numGaussians, numGaussians });
        var sortMatrix = EqualMask(sortedPositions, rankColumns);

        var sortedMeans = engine.TensorMatMul(sortMatrix, means2D);
        var sortedCovariances = engine.TensorMatMul(sortMatrix, covariances2D);
        var sortedColors = engine.TensorMatMul(sortMatrix, colors);
        var sortedOpacities = engine.Reshape(
            engine.TensorMatMul(sortMatrix,
                engine.Reshape(opacities, new[] { numGaussians, 1 })),
            new[] { numGaussians });

        var pixelXData = new float[numPixels];
        var pixelYData = new float[numPixels];
        for (int y = 0; y < imageHeight; y++)
            for (int x = 0; x < imageWidth; x++)
            {
                int pixel = y * imageWidth + x;
                pixelXData[pixel] = x;
                pixelYData[pixel] = y;
            }

        Tensor<T> PixelValues(float[] values) => engine.TensorBroadcastTo(
            engine.Reshape(new Tensor<T>((T[])(object)values, new[] { numPixels }),
                new[] { numPixels, 1 }),
            new[] { numPixels, numGaussians });
        Tensor<T> GaussianColumn(Tensor<T> matrix, int column) => engine.TensorBroadcastTo(
            engine.Reshape(
                engine.TensorSlice(matrix, new[] { 0, column }, new[] { numGaussians, 1 }),
                new[] { 1, numGaussians }),
            new[] { numPixels, numGaussians });

        var dx = engine.TensorSubtract(PixelValues(pixelXData), GaussianColumn(sortedMeans, 0));
        var dy = engine.TensorSubtract(PixelValues(pixelYData), GaussianColumn(sortedMeans, 1));
        var covarianceA = GaussianColumn(sortedCovariances, 0);
        var covarianceB = GaussianColumn(sortedCovariances, 1);
        var covarianceC = GaussianColumn(sortedCovariances, 2);
        var determinant = engine.TensorMax(
            engine.TensorSubtract(
                engine.TensorMultiply(covarianceA, covarianceC),
                engine.TensorMultiply(covarianceB, covarianceB)),
            F(1e-10f));
        var invA = engine.TensorDivide(covarianceC, determinant);
        var invB = engine.TensorNegate(engine.TensorDivide(covarianceB, determinant));
        var invC = engine.TensorDivide(covarianceA, determinant);
        var radius = engine.TensorMultiplyScalar(
            engine.TensorSqrt(engine.TensorMax(covarianceA, covarianceC)), F(3f));
        var insideX = engine.ScalarMinusTensor(F(1f),
            engine.TensorGreaterThan(engine.TensorAbs(dx), radius));
        var insideY = engine.ScalarMinusTensor(F(1f),
            engine.TensorGreaterThan(engine.TensorAbs(dy), radius));
        var quadratic = engine.TensorAdd(
            engine.TensorAdd(
                engine.TensorMultiply(invA, engine.TensorMultiply(dx, dx)),
                engine.TensorMultiplyScalar(
                    engine.TensorMultiply(invB, engine.TensorMultiply(dx, dy)), F(2f))),
            engine.TensorMultiply(invC, engine.TensorMultiply(dy, dy)));
        var exponent = engine.TensorMultiplyScalar(quadratic, F(-0.5f));
        var exponentActive = engine.ScalarMinusTensor(F(1f),
            engine.TensorLessThan(exponent, F(-20f)));
        var opacity = engine.TensorBroadcastTo(
            engine.Reshape(engine.TensorSigmoid(sortedOpacities), new[] { 1, numGaussians }),
            new[] { numPixels, numGaussians });
        var alpha = engine.TensorMultiply(
            engine.TensorMultiply(engine.TensorMultiply(opacity, engine.TensorExp(exponent)), insideX),
            engine.TensorMultiply(insideY, exponentActive));
        var alphaActive = engine.ScalarMinusTensor(F(1f),
            engine.TensorLessThan(alpha, F(1e-6f)));
        var effectiveAlpha = engine.TensorMultiply(alpha, alphaActive);
        var oneMinusAlpha = engine.ScalarMinusTensor(F(1f), effectiveAlpha);

        var ones = engine.TensorAddScalar(
            engine.TensorMultiplyScalar(
                engine.TensorSlice(effectiveAlpha,
                    new[] { 0, 0 }, new[] { numPixels, 1 }), F(0f)), F(1f));
        Tensor<T> transmittance;
        if (numGaussians == 1)
        {
            transmittance = ones;
        }
        else
        {
            var inclusive = engine.TensorCumProd(oneMinusAlpha, 1);
            var prior = engine.TensorSlice(inclusive,
                new[] { 0, 0 }, new[] { numPixels, numGaussians - 1 });
            transmittance = engine.TensorConcatenate(new[] { ones, prior }, 1);
        }
        var rayActive = engine.ScalarMinusTensor(F(1f),
            engine.TensorLessThan(transmittance, F(1e-4f)));
        var blendWeights = engine.TensorMultiply(
            engine.TensorMultiply(transmittance, effectiveAlpha), rayActive);
        var image = engine.TensorClamp(
            engine.TensorMatMul(blendWeights, sortedColors), F(0f), F(1f));
        return engine.Reshape(image, new[] { imageHeight, imageWidth, numChannels });
    }

    Tensor<T> IEngine.UpdateOccupancyGrid<T>(
        Tensor<T> occupancyGrid,
        Tensor<T> densities,
        Tensor<T> positions,
        int gridSize,
        T threshold,
        T decayFactor)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || IsTapeActive<T>() || Compilation.GraphMode.IsActive ||
            !TryGetBackend(out var backend) || gridSize <= 0 || positions.Rank != 2 ||
            positions._shape[1] != 3 || densities.Length != positions._shape[0] ||
            occupancyGrid.Length != gridSize * gridSize * gridSize)
            return base.UpdateOccupancyGrid(
                occupancyGrid, densities, positions, gridSize, threshold, decayFactor);

        static T F(float value) => (T)(object)value;
        IEngine engine = this;
        int numSamples = positions._shape[0];
        int numCells = gridSize * gridSize * gridSize;
        var gridX = new float[numCells];
        var gridY = new float[numCells];
        var gridZ = new float[numCells];
        for (int x = 0; x < gridSize; x++)
            for (int y = 0; y < gridSize; y++)
                for (int z = 0; z < gridSize; z++)
                {
                    int index = (x * gridSize + y) * gridSize + z;
                    gridX[index] = x;
                    gridY[index] = y;
                    gridZ[index] = z;
                }

        Tensor<T> CellCoordinates(int axis)
        {
            var column = engine.TensorSlice(
                positions, new[] { 0, axis }, new[] { numSamples, 1 });
            var scaled = engine.TensorMultiplyScalar(
                engine.TensorClamp(column, F(0f), F(1f)), F(gridSize));
            return engine.TensorBroadcastTo(
                engine.Reshape(
                    engine.TensorClamp(engine.TensorFloor(scaled), F(0f), F(gridSize - 1)),
                    new[] { 1, numSamples }),
                new[] { numCells, numSamples });
        }

        Tensor<T> GridCoordinates(float[] values) => engine.TensorBroadcastTo(
            engine.Reshape(new Tensor<T>((T[])(object)values, new[] { numCells }),
                new[] { numCells, 1 }),
            new[] { numCells, numSamples });

        Tensor<T> EqualMask(Tensor<T> left, Tensor<T> right) => engine.ScalarMinusTensor(
            F(1f), engine.TensorAdd(
                engine.TensorLessThan(left, right), engine.TensorGreaterThan(left, right)));

        var matchX = EqualMask(CellCoordinates(0), GridCoordinates(gridX));
        var matchY = EqualMask(CellCoordinates(1), GridCoordinates(gridY));
        var matchZ = EqualMask(CellCoordinates(2), GridCoordinates(gridZ));
        var match = engine.TensorMultiply(engine.TensorMultiply(matchX, matchY), matchZ);
        var alpha = engine.ScalarMinusTensor(F(1f), engine.TensorExp(engine.TensorNegate(densities)));
        var alphaByCell = engine.TensorBroadcastTo(
            engine.Reshape(alpha, new[] { 1, numSamples }),
            new[] { numCells, numSamples });
        var unmatched = engine.ScalarMinusTensor(F(1f), match);
        var candidates = engine.TensorAdd(
            engine.TensorMultiply(match, alphaByCell),
            engine.TensorMultiplyScalar(unmatched, F(-float.MaxValue)));
        var maxAlpha = ReduceAxisGpu(candidates, new[] { 1 }, keepDims: false,
            backend, ReduceOperation.Max);
        var decayed = engine.TensorMultiplyScalar(occupancyGrid, decayFactor);
        return engine.Reshape(engine.TensorMax(decayed, maxAlpha),
            new[] { gridSize, gridSize, gridSize });
    }

    Tensor<T> IEngine.ComputeMeshLaplacian<T>(
        Tensor<T> vertices, Tensor<int> faces, LaplacianType laplacianType)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);

        if (typeof(T) != typeof(float) || laplacianType != LaplacianType.Uniform ||
            IsTapeActive<T>() || Compilation.GraphMode.IsActive || !TryGetBackend(out var backend) ||
            backend is not IResidentIndexBackend indexBackend)
            return base.ComputeMeshLaplacian(vertices, faces, laplacianType);
        if (vertices.Rank != 2 || vertices._shape[1] != 3 || faces.Rank != 2 || faces._shape[1] != 3)
            return base.ComputeMeshLaplacian(vertices, faces, laplacianType);

        try
        {
            int numVertices = vertices._shape[0];
            int numFaces = faces._shape[0];
            int outputLength = checked(numVertices * numVertices);
            var contiguousFaces = faces.IsContiguous ? faces : faces.Contiguous();
            if (!HasResidentIndexStorage(contiguousFaces))
            {
                using var faceDataLease = contiguousFaces.LeaseReadMemory();
                var faceData = ReadOnlyKernelArray.Of(faceDataLease.Memory);
                for (int i = 0; i < contiguousFaces.Length; i++)
                    if (faceData[i] < 0 || faceData[i] >= numVertices)
                        throw new ArgumentOutOfRangeException(nameof(faces),
                            $"Face vertex {faceData[i]} at position {i} is out of bounds for {numVertices} vertices.");
            }

            using var faceBuffer = GetOrAllocateInt32IndexBuffer(backend, contiguousFaces);
            return DispatchDeferredGpuOp<T>(backend, outputLength,
                new[] { numVertices, numVertices }, output =>
                    indexBackend.UniformMeshLaplacian(
                        faceBuffer.Buffer, output, numFaces, numVertices));
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.ComputeMeshLaplacian(vertices, faces, laplacianType);
        }
    }

    private Tensor<int> CreateBatchedGraphIndices(
        IDirectGpuBackend backend, Tensor<int> edgeIndices, int batchSize, int nodesPerBatch)
    {
        int edgeCount = edgeIndices.Length;
        int total = checked(batchSize * edgeCount);
        var contiguousIndices = edgeIndices.IsContiguous
            ? edgeIndices
            : (Tensor<int>)edgeIndices.Contiguous();
        using var input = GetOrAllocateBuffer(backend, contiguousIndices);
        return DispatchDeferredGpuOp<int>(backend, total, new[] { total }, output =>
        {
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var offsetBatchLease = AllocateTransientScratch(backend, edgeCount);
            var offsetBatch = offsetBatchLease.Buffer;
            for (int batch = 0; batch < batchSize; batch++)
            {
                backend.AddScalar(input.Buffer, offsetBatch, batch * nodesPerBatch, edgeCount);
                backend.Copy(offsetBatch, 0, output, batch * edgeCount, edgeCount);
            }
        });
    }

    Tensor<T> IEngine.GraphAttention<T>(
        Tensor<T> nodeFeatures,
        Tensor<int> edgeSourceIndices,
        Tensor<int> edgeTargetIndices,
        Tensor<T> attentionWeightSource,
        Tensor<T> attentionWeightTarget,
        double leakyReluAlpha,
        out Tensor<T> attentionCoeffs)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);

        if (typeof(T) != typeof(float) || IsTapeActive<T>() || Compilation.GraphMode.IsActive ||
            !TryGetBackend(out var backend))
            return base.GraphAttention(nodeFeatures, edgeSourceIndices, edgeTargetIndices,
                attentionWeightSource, attentionWeightTarget, leakyReluAlpha, out attentionCoeffs);

        int batchSize = nodeFeatures._shape[0];
        int numNodes = nodeFeatures._shape[1];
        int features = nodeFeatures._shape[2];
        int numEdges = edgeSourceIndices._shape[0];
        if (nodeFeatures.Rank != 3 || edgeSourceIndices.Length != numEdges ||
            edgeTargetIndices.Length != numEdges || attentionWeightSource.Length != features ||
            attentionWeightTarget.Length != features || batchSize <= 0 || numEdges <= 0 ||
            (long)batchSize * numNodes > 1 << 24)
            return base.GraphAttention(nodeFeatures, edgeSourceIndices, edgeTargetIndices,
                attentionWeightSource, attentionWeightTarget, leakyReluAlpha, out attentionCoeffs);

        IEngine engine = this;
        var flatNodes = engine.Reshape(nodeFeatures, new[] { batchSize * numNodes, features });
        var groupedSources = CreateBatchedGraphIndices(
            backend, edgeSourceIndices, batchSize, numNodes);
        var groupedTargets = CreateBatchedGraphIndices(
            backend, edgeTargetIndices, batchSize, numNodes);
        var sourceFeatures = engine.Reshape(
            engine.TensorIndexSelect(flatNodes, groupedSources, 0),
            new[] { batchSize, numEdges, features });
        var targetFeatures = engine.Reshape(
            engine.TensorIndexSelect(flatNodes, groupedTargets, 0),
            new[] { batchSize, numEdges, features });
        var sourceWeights = engine.TensorBroadcastTo(
            engine.Reshape(attentionWeightSource, new[] { 1, 1, features }),
            new[] { batchSize, numEdges, features });
        var targetWeights = engine.TensorBroadcastTo(
            engine.Reshape(attentionWeightTarget, new[] { 1, 1, features }),
            new[] { batchSize, numEdges, features });
        var scores = engine.TensorLeakyReLU(
            engine.TensorAdd(
                engine.ReduceSum(engine.TensorMultiply(sourceFeatures, sourceWeights), new[] { 2 }, false),
                engine.ReduceSum(engine.TensorMultiply(targetFeatures, targetWeights), new[] { 2 }, false)),
            (T)(object)(float)leakyReluAlpha);

        // Scatter kernels group along dim 0. Flatten [batch, edge] and offset each
        // target by its batch so every ray gets an independent incoming-edge softmax.
        var flatScores = engine.Reshape(scores, new[] { batchSize * numEdges });
        var flatCoeffs = engine.ScatterSoftmax(
            flatScores, groupedTargets, 0, batchSize * numNodes);
        attentionCoeffs = engine.Reshape(flatCoeffs, new[] { batchSize, numEdges });

        var coefficientWeights = engine.TensorBroadcastTo(
            engine.TensorExpandDims(attentionCoeffs, 2),
            new[] { batchSize, numEdges, features });
        var flatMessages = engine.Reshape(
            engine.TensorMultiply(sourceFeatures, coefficientWeights),
            new[] { batchSize * numEdges, features });
        var flatOutput = engine.ScatterAdd(
            flatMessages, groupedTargets, 0, batchSize * numNodes);
        return engine.Reshape(flatOutput, new[] { batchSize, numNodes, features });
    }

    Tensor<T> IEngine.MultiHeadGraphAttention<T>(
        Tensor<T> nodeFeatures,
        Tensor<int> edgeSourceIndices,
        Tensor<int> edgeTargetIndices,
        Tensor<T> headWeights,
        Tensor<T> attentionWeightsSource,
        Tensor<T> attentionWeightsTarget,
        double leakyReluAlpha,
        bool concatenate,
        out Tensor<T> attentionCoeffs)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);

        if (typeof(T) != typeof(float) || IsTapeActive<T>() || Compilation.GraphMode.IsActive ||
            !TryGetBackend(out _))
            return base.MultiHeadGraphAttention(nodeFeatures, edgeSourceIndices, edgeTargetIndices,
                headWeights, attentionWeightsSource, attentionWeightsTarget, leakyReluAlpha,
                concatenate, out attentionCoeffs);

        int batchSize = nodeFeatures._shape[0];
        int numNodes = nodeFeatures._shape[1];
        int inFeatures = nodeFeatures._shape[2];
        int numHeads = headWeights._shape[0];
        int headDim = headWeights._shape[2];
        int numEdges = edgeSourceIndices._shape[0];
        if (nodeFeatures.Rank != 3 || headWeights.Rank != 3 ||
            headWeights._shape[1] != inFeatures || attentionWeightsSource.Length != numHeads * headDim ||
            attentionWeightsTarget.Length != numHeads * headDim)
            return base.MultiHeadGraphAttention(nodeFeatures, edgeSourceIndices, edgeTargetIndices,
                headWeights, attentionWeightsSource, attentionWeightsTarget, leakyReluAlpha,
                concatenate, out attentionCoeffs);

        IEngine engine = this;
        var flattenedNodes = engine.Reshape(nodeFeatures, new[] { batchSize * numNodes, inFeatures });
        var headOutputs = new Tensor<T>[numHeads];
        var headCoefficients = new Tensor<T>[numHeads];
        for (int head = 0; head < numHeads; head++)
        {
            var weight = engine.Reshape(
                engine.TensorSlice(headWeights,
                    new[] { head, 0, 0 }, new[] { 1, inFeatures, headDim }),
                new[] { inFeatures, headDim });
            var transformed = engine.Reshape(
                engine.TensorMatMul(flattenedNodes, weight),
                new[] { batchSize, numNodes, headDim });
            var sourceWeight = engine.Reshape(
                engine.TensorSlice(attentionWeightsSource,
                    new[] { head, 0 }, new[] { 1, headDim }),
                new[] { headDim });
            var targetWeight = engine.Reshape(
                engine.TensorSlice(attentionWeightsTarget,
                    new[] { head, 0 }, new[] { 1, headDim }),
                new[] { headDim });
            headOutputs[head] = engine.GraphAttention(
                transformed, edgeSourceIndices, edgeTargetIndices, sourceWeight, targetWeight,
                leakyReluAlpha, out headCoefficients[head]);
        }

        attentionCoeffs = engine.TensorStack(headCoefficients, 1);
        if (concatenate)
            return engine.TensorConcatenate(headOutputs, 2);

        var averaged = headOutputs[0];
        for (int head = 1; head < numHeads; head++)
            averaged = engine.TensorAdd(averaged, headOutputs[head]);
        return engine.TensorDivideScalar(averaged, (T)(object)(float)numHeads);
    }

    Tensor<T> IEngine.GraphAttentionBackward<T>(
        Tensor<T> gradOutput,
        Tensor<T> nodeFeatures,
        Tensor<int> edgeSourceIndices,
        Tensor<int> edgeTargetIndices,
        Tensor<T> attentionWeightSource,
        Tensor<T> attentionWeightTarget,
        Tensor<T> attentionCoeffs,
        double leakyReluAlpha,
        out Tensor<T> gradNodeFeatures,
        out Tensor<T> gradAttentionWeightSource,
        out Tensor<T> gradAttentionWeightTarget)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || IsTapeActive<T>() || Compilation.GraphMode.IsActive ||
            !TryGetBackend(out var backend))
            return base.GraphAttentionBackward(gradOutput, nodeFeatures, edgeSourceIndices,
                edgeTargetIndices, attentionWeightSource, attentionWeightTarget, attentionCoeffs,
                leakyReluAlpha, out gradNodeFeatures, out gradAttentionWeightSource,
                out gradAttentionWeightTarget);

        int batchSize = nodeFeatures._shape[0];
        int numNodes = nodeFeatures._shape[1];
        int features = nodeFeatures._shape[2];
        int numEdges = edgeSourceIndices._shape[0];
        if (nodeFeatures.Rank != 3 || gradOutput.Length != nodeFeatures.Length ||
            edgeTargetIndices.Length != numEdges || attentionCoeffs.Length != batchSize * numEdges ||
            attentionWeightSource.Length != features || attentionWeightTarget.Length != features ||
            batchSize <= 0 || numEdges <= 0 || (long)batchSize * numNodes > 1 << 24)
            return base.GraphAttentionBackward(gradOutput, nodeFeatures, edgeSourceIndices,
                edgeTargetIndices, attentionWeightSource, attentionWeightTarget, attentionCoeffs,
                leakyReluAlpha, out gradNodeFeatures, out gradAttentionWeightSource,
                out gradAttentionWeightTarget);

        IEngine engine = this;
        var groupedSources = CreateBatchedGraphIndices(
            backend, edgeSourceIndices, batchSize, numNodes);
        var groupedTargets = CreateBatchedGraphIndices(
            backend, edgeTargetIndices, batchSize, numNodes);
        var flatNodes = engine.Reshape(nodeFeatures, new[] { batchSize * numNodes, features });
        var flatGradOutput = engine.Reshape(gradOutput, new[] { batchSize * numNodes, features });
        var sourceFeatures = engine.Reshape(
            engine.TensorIndexSelect(flatNodes, groupedSources, 0),
            new[] { batchSize, numEdges, features });
        var targetFeatures = engine.Reshape(
            engine.TensorIndexSelect(flatNodes, groupedTargets, 0),
            new[] { batchSize, numEdges, features });
        var targetGradOutput = engine.Reshape(
            engine.TensorIndexSelect(flatGradOutput, groupedTargets, 0),
            new[] { batchSize, numEdges, features });
        var coefficients = engine.Reshape(attentionCoeffs, new[] { batchSize, numEdges });

        var gradCoeffs = engine.ReduceSum(
            engine.TensorMultiply(targetGradOutput, sourceFeatures), new[] { 2 }, false);
        var weightedGradCoeffs = engine.TensorMultiply(coefficients, gradCoeffs);
        var groupedDot = engine.ScatterAdd(
            engine.Reshape(weightedGradCoeffs, new[] { batchSize * numEdges }),
            groupedTargets, 0, batchSize * numNodes);
        var edgeDot = engine.Reshape(
            engine.TensorIndexSelect(
                engine.Reshape(groupedDot, new[] { batchSize * numNodes, 1 }), groupedTargets, 0),
            new[] { batchSize, numEdges });
        var gradScores = engine.TensorMultiply(
            coefficients, engine.TensorSubtract(gradCoeffs, edgeDot));

        var sourceWeights = engine.TensorBroadcastTo(
            engine.Reshape(attentionWeightSource, new[] { 1, 1, features }),
            new[] { batchSize, numEdges, features });
        var targetWeights = engine.TensorBroadcastTo(
            engine.Reshape(attentionWeightTarget, new[] { 1, 1, features }),
            new[] { batchSize, numEdges, features });
        var rawScores = engine.TensorAdd(
            engine.ReduceSum(engine.TensorMultiply(sourceFeatures, sourceWeights), new[] { 2 }, false),
            engine.ReduceSum(engine.TensorMultiply(targetFeatures, targetWeights), new[] { 2 }, false));
        var negative = engine.TensorLessThan(rawScores, (T)(object)0f);
        var leakyGradient = engine.TensorAddScalar(
            engine.TensorMultiplyScalar(negative, (T)(object)((float)leakyReluAlpha - 1f)),
            (T)(object)1f);
        gradScores = engine.TensorMultiply(gradScores, leakyGradient);

        var flatGradScores = engine.Reshape(gradScores, new[] { 1, batchSize * numEdges });
        var flatSourceFeatures = engine.Reshape(sourceFeatures, new[] { batchSize * numEdges, features });
        var flatTargetFeatures = engine.Reshape(targetFeatures, new[] { batchSize * numEdges, features });
        gradAttentionWeightSource = engine.Reshape(
            engine.TensorMatMul(flatGradScores, flatSourceFeatures), new[] { features });
        gradAttentionWeightTarget = engine.Reshape(
            engine.TensorMatMul(flatGradScores, flatTargetFeatures), new[] { features });

        var coefficientWeights = engine.TensorBroadcastTo(
            engine.TensorExpandDims(coefficients, 2),
            new[] { batchSize, numEdges, features });
        var aggregationMessages = engine.Reshape(
            engine.TensorMultiply(coefficientWeights, targetGradOutput),
            new[] { batchSize * numEdges, features });
        var scoreWeights = engine.TensorBroadcastTo(
            engine.TensorExpandDims(gradScores, 2),
            new[] { batchSize, numEdges, features });
        var sourceScoreMessages = engine.Reshape(
            engine.TensorMultiply(scoreWeights, sourceWeights),
            new[] { batchSize * numEdges, features });
        var targetScoreMessages = engine.Reshape(
            engine.TensorMultiply(scoreWeights, targetWeights),
            new[] { batchSize * numEdges, features });

        var aggregationGradient = engine.ScatterAdd(
            aggregationMessages, groupedSources, 0, batchSize * numNodes);
        var sourceScoreGradient = engine.ScatterAdd(
            sourceScoreMessages, groupedSources, 0, batchSize * numNodes);
        var targetScoreGradient = engine.ScatterAdd(
            targetScoreMessages, groupedTargets, 0, batchSize * numNodes);
        gradNodeFeatures = engine.Reshape(
            engine.TensorAdd(engine.TensorAdd(aggregationGradient, sourceScoreGradient), targetScoreGradient),
            new[] { batchSize, numNodes, features });
        return gradOutput;
    }

    Tensor<T> IEngine.VolumeRendering<T>(Tensor<T> rgbSamples, Tensor<T> densitySamples, Tensor<T> tValues)
    {
        using var __gpuOp = EnterGpuOp();
        if (rgbSamples is null) throw new ArgumentNullException(nameof(rgbSamples));
        if (densitySamples is null) throw new ArgumentNullException(nameof(densitySamples));
        if (tValues is null) throw new ArgumentNullException(nameof(tValues));
        if (rgbSamples.Rank != 2 && rgbSamples.Rank != 3)
            throw new ArgumentException("RGB samples must be 2D or 3D tensor.", nameof(rgbSamples));
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive || !TryGetBackend(out _))
            return base.VolumeRendering(rgbSamples, densitySamples, tValues);

        int numSamples = tValues._shape[1];
        int numRays = rgbSamples.Rank == 3
            ? rgbSamples._shape[0]
            : rgbSamples._shape[0] / numSamples;
        if (numSamples <= 0 || tValues.Rank != 2 || tValues._shape[0] != numRays ||
            densitySamples.Length != numRays * numSamples || rgbSamples.Length != numRays * numSamples * 3)
            return base.VolumeRendering(rgbSamples, densitySamples, tValues);

        static T F(float value) => (T)(object)value;
        IEngine engine = this;
        var firstColumn = engine.TensorSlice(tValues, new[] { 0, 0 }, new[] { numRays, 1 });
        var lastDelta = engine.TensorAddScalar(engine.TensorMultiplyScalar(firstColumn, F(0f)), F(0.01f));
        Tensor<T> deltas;
        if (numSamples == 1)
        {
            deltas = lastDelta;
        }
        else
        {
            var left = engine.TensorSlice(tValues, new[] { 0, 0 }, new[] { numRays, numSamples - 1 });
            var right = engine.TensorSlice(tValues, new[] { 0, 1 }, new[] { numRays, numSamples - 1 });
            var interior = engine.TensorClamp(engine.TensorSubtract(right, left), F(0f), F(float.MaxValue));
            deltas = engine.TensorConcatenate(new[] { interior, lastDelta }, 1);
        }

        var attenuation = engine.TensorExp(
            engine.TensorNegate(engine.TensorMultiply(densitySamples, deltas)));
        var alpha = engine.ScalarMinusTensor(F(1f), attenuation);
        var alphaActive = engine.TensorGreaterThan(alpha, F(1e-10f));
        var effectiveAlpha = engine.TensorMultiply(alpha, alphaActive);
        var oneMinusAlpha = engine.ScalarMinusTensor(F(1f), effectiveAlpha);

        var ones = engine.TensorAddScalar(engine.TensorMultiplyScalar(firstColumn, F(0f)), F(1f));
        Tensor<T> transmittance;
        if (numSamples == 1)
        {
            transmittance = ones;
        }
        else
        {
            var inclusive = engine.TensorCumProd(oneMinusAlpha, 1);
            var prior = engine.TensorSlice(inclusive, new[] { 0, 0 }, new[] { numRays, numSamples - 1 });
            transmittance = engine.TensorConcatenate(new[] { ones, prior }, 1);
        }

        // The CPU loop stops before processing a sample when the prior transmittance
        // fell below 1e-4. Apply that same condition to the vectorized weights.
        var terminated = engine.TensorLessThan(transmittance, F(1e-4f));
        var activeRay = engine.ScalarMinusTensor(F(1f), terminated);
        var weights = engine.TensorMultiply(
            engine.TensorMultiply(transmittance, effectiveAlpha), activeRay);
        var rgb = rgbSamples.Rank == 3
            ? rgbSamples
            : engine.Reshape(rgbSamples, new[] { numRays, numSamples, 3 });
        var channels = new Tensor<T>[3];
        for (int channel = 0; channel < 3; channel++)
        {
            var sliced = engine.TensorSlice(rgb,
                new[] { 0, 0, channel }, new[] { numRays, numSamples, 1 });
            var flattened = engine.Reshape(sliced, new[] { numRays, numSamples });
            channels[channel] = engine.ReduceSum(
                engine.TensorMultiply(flattened, weights), new[] { 1 }, keepDims: false);
        }
        return engine.TensorStack(channels, 1);
    }

    // fullyWritten: `dispatch` writes every element of the output, so it need not start zero-filled (#1106).
    private Tensor<T> DispatchDeferredGpuOp<T>(
        IDirectGpuBackend backend,
        int elementCount,
        int[] shape,
        Action<IGpuBuffer> dispatch,
        bool fullyWritten = false)
    {
        // Inside a compiled step's action the output comes from the step's scratch pool (a stable buffer, no allocation
        // node in a captured graph); otherwise it is a fresh buffer the result owns.
        var output = fullyWritten ? AllocateFullyWrittenOutputBuffer(backend, elementCount) : AllocateOutputBuffer(backend, elementCount);
        bool handedOff = false;
        try
        {
            dispatch(output.Buffer);
            var result = DeferTensorResult<T>(backend, output.Buffer, elementCount, shape);
            output.RelinquishOwnership();
            handedOff = true;
            return result;
        }
        finally
        {
            if (!handedOff)
                output.Dispose();
        }
    }

    /// <summary>
    /// GPU-executed adjoint of IRFFT, or null when the GPU path is unavailable.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Mirrors <see cref="BackwardFunctions{T}.IRFFTAdjointBackward"/>: zero-pad the real gradient to
    /// nFft, take the UNNORMALIZED FORWARD transform, then keep the one-sided bins scaled by c_k/nFft
    /// where c_k is 1 at DC and Nyquist and 2 elsewhere — the transpose of the Hermitian doubling the
    /// forward applies. The Nyquist bin's imaginary part does not influence the forward output, so its
    /// gradient is zero.
    /// </para>
    /// <para>
    /// The per-bin coefficient is not uniform, so a single Scale cannot express it; the weights are
    /// built once on the host and applied with an elementwise Multiply. Composed entirely from
    /// primitives every backend implements, so no new kernels are needed on any of the six.
    /// </para>
    /// </remarks>
    internal Tensor<T>? IrfftAdjointGpu<T>(Tensor<T> gradOutput, int numFreqs, int nFft, int outputLength, int[] inputShape)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || !TryGetBackend(out var backend)) return null;
        if (outputLength <= 0 || nFft <= 0 || numFreqs <= 0 || (nFft & (nFft - 1)) != 0) return null;
        if (gradOutput.Length % outputLength != 0) return null;
        int batch = gradOutput.Length / outputLength;
        if (batch <= 0) return null;

        try
        {
            var gc = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
            using var bufGrad = GetOrAllocateBuffer(backend, gc);
            using var padRe = AllocateTransientScratch(backend, batch * nFft);
            using var padIm = AllocateTransientScratch(backend, batch * nFft);
            using var fftRe = AllocateTransientScratch(backend, batch * nFft, fullyWritten: true);
            using var fftIm = AllocateTransientScratch(backend, batch * nFft, fullyWritten: true);
            using var oneRe = AllocateTransientScratch(backend, batch * numFreqs, fullyWritten: true);
            using var oneIm = AllocateTransientScratch(backend, batch * numFreqs, fullyWritten: true);
            using var interleaved = AllocateTransientScratch(backend, batch * numFreqs * 2, fullyWritten: true);
            using var scaled = AllocateFullyWrittenOutputBuffer(backend, batch * numFreqs * 2);
            // Zero-pad the real gradient to nFft; the imaginary part is zero throughout.
            backend.Fill(padRe.Buffer, 0f, batch * nFft);
            backend.Fill(padIm.Buffer, 0f, batch * nFft);
            backend.CopyRows(bufGrad.Buffer, padRe.Buffer, outputLength, nFft, batch,
                System.Math.Min(outputLength, nFft));

            // FORWARD transform (inverse: false) applies no 1/nFft, so this is the unnormalized sum
            // the adjoint needs — the mirror of RfftAdjointGpu, which undoes the inverse's 1/nFft.
            backend.BatchedFFT(padRe.Buffer, padIm.Buffer, fftRe.Buffer, fftIm.Buffer, batch, nFft, inverse: false);

            // Keep the one-sided bins.
            backend.CopyRows(fftRe.Buffer, oneRe.Buffer, nFft, numFreqs, batch, numFreqs);
            backend.CopyRows(fftIm.Buffer, oneIm.Buffer, nFft, numFreqs, batch, numFreqs);
            backend.InterleaveComplex(oneRe.Buffer, oneIm.Buffer, interleaved.Buffer, batch * numFreqs);

            // c_k/nFft per bin, with the Nyquist imaginary slot zeroed (1-row constant broadcast across batch).
            int weightCount = batch * numFreqs * 2;
            using var weights = CachedSpectrumConstant(backend, SpectrumConstant.IrfftAdjointWeights, 1, numFreqs, nFft);
            backend.BroadcastMultiplyLastAxis(interleaved.Buffer, weights.Buffer, scaled.Buffer, batch, numFreqs * 2);

            var result = DeferTensorResult<T>(backend, scaled.Buffer, weightCount, (int[])inputShape.Clone());
            scaled.RelinquishOwnership();
            return result;
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
    }

    /// <summary>
    /// GPU-executed ADJOINT of RFFT: maps a gradient shaped like the interleaved one-sided spectrum
    /// back onto the real input signal. Returns null when the GPU path is unavailable, so the caller
    /// can fall back to the managed adjoint.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Mirrors <c>BackwardFunctions.RFFTAdjointBackward</c>: scatter the one-sided bins into a full
    /// nFft complex spectrum with the bins above Nyquist left at ZERO (no Hermitian mirroring — that
    /// is what makes this the transpose rather than the inverse), apply the UNNORMALISED inverse
    /// transform, then take the real part's first <paramref name="signalLength"/> samples.
    /// </para>
    /// <para>
    /// No new kernel is needed on any backend. <c>BatchedFFT(inverse: true)</c> already applies the
    /// 1/nFft that the true inverse carries (CudaBackend dispatches <c>scale_inverse</c> for it), so
    /// the adjoint is exactly <c>nFft x</c> that result — recovered with the existing <c>Scale</c>.
    /// Every primitive used here (<c>DeinterleaveComplex</c>, <c>Fill</c>, <c>CopyRows</c>,
    /// <c>BatchedFFT</c>, <c>Scale</c>) is on IDirectGpuBackend, so this works on all six backends
    /// from one implementation.
    /// </para>
    /// </remarks>
    internal Tensor<T>? RfftAdjointGpu<T>(Tensor<T> gradOutput, int signalLength, int nFft, int[] inputShape)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || !TryGetBackend(out var backend)) return null;
        int numFreqs = nFft / 2 + 1;
        if (gradOutput.Length % (numFreqs * 2) != 0) return null;
        int batch = gradOutput.Length / (numFreqs * 2);
        if (batch <= 0) return null;

        try
        {
            var gc = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
            using var bufGrad = GetOrAllocateBuffer(backend, gc);
            using var oneSidedRe = AllocateOutputBuffer(backend, batch * numFreqs);
            using var oneSidedIm = AllocateOutputBuffer(backend, batch * numFreqs);
            using var fullRe = AllocateOutputBuffer(backend, batch * nFft);
            using var fullIm = AllocateOutputBuffer(backend, batch * nFft);
            using var outRe = AllocateOutputBuffer(backend, batch * nFft);
            using var outIm = AllocateOutputBuffer(backend, batch * nFft);

            // Interleaved [re,im,re,im,...] -> separate planes, the GPU-native complex layout.
            backend.DeinterleaveComplex(bufGrad.Buffer, oneSidedRe.Buffer, oneSidedIm.Buffer, batch * numFreqs);

            // Zero the full spectrum, then place the one-sided bins. Bins above Nyquist stay ZERO.
            backend.Fill(fullRe.Buffer, 0f, batch * nFft);
            backend.Fill(fullIm.Buffer, 0f, batch * nFft);
            backend.CopyRows(oneSidedRe.Buffer, fullRe.Buffer, numFreqs, nFft, batch, numFreqs);
            backend.CopyRows(oneSidedIm.Buffer, fullIm.Buffer, numFreqs, nFft, batch, numFreqs);

            // Unnormalised inverse transform: run the inverse (which divides by nFft) and undo it.
            backend.BatchedFFT(fullRe.Buffer, fullIm.Buffer, outRe.Buffer, outIm.Buffer, batch, nFft, inverse: true);
            backend.Scale(outRe.Buffer, outRe.Buffer, nFft, batch * nFft);

            // Real part, first signalLength samples per batch row.
            // try/finally rather than a bare local: the catch below swallows the exception and returns
            // null, so anything thrown by CopyRows/Synchronize/DeferTensorResult would leak a
            // batch*signalLength device buffer, and every repeated fallback would leak another.
            // RelinquishOwnership on the success path hands the buffer to the deferred result, after
            // which Dispose is a no-op. Mirrors DispatchDeferredGpuOp.
            var resultBuf = AllocateOutputBuffer(backend, batch * signalLength);
            try
            {
                backend.CopyRows(outRe.Buffer, resultBuf.Buffer, nFft, signalLength, batch, signalLength);

                // Clone: inputShape is the caller's LIVE shape array (inputs[0]._shape), and handing it
                // to the result would alias it. IrfftAdjointGpu already clones.
                var res = DeferTensorResult<T>(
                    backend, resultBuf.Buffer, batch * signalLength, (int[])inputShape.Clone());
                resultBuf.RelinquishOwnership();
                return res;
            }
            finally { resultBuf.Dispose(); }
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
    }

    Tensor<T> IEngine.RFFT<T>(Tensor<T> input)
    {
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        // NOTE: deliberately does NOT bail on IsTapeActive. The tape node is recorded below instead, the
        // same way Spectrogram/TensorTake do it, so the GPU path stays usable while training. Bailing here
        // meant every training step fell back to the managed CPU transform — the GPU FFT kernels on all
        // seven backends were dead code in exactly the scenario they matter most for.
        if (Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || input.Rank == 0 || input.Length == 0 || input._shape[^1] <= 0
            || !TryGetBackend(out var backend))
            return base.RFFT(input);

        int signalLength = input._shape[^1];
        int nFft = 1;
        while (nFft < signalLength) nFft <<= 1;
        int numFreqs = nFft / 2 + 1;
        int batchSize = input.Length / signalLength;
        var outputShape = input.Shape.ToArray();
        outputShape[^1] = numFreqs * 2;
        using var inputBuffer = GetOrAllocateBuffer(backend, input);

        // Batched throughout: a fixed number of kernel launches regardless of batchSize.
        //
        // The previous shape of this was one backend.RFFT PER SIGNAL, then TWO backend.Copy calls PER
        // FREQUENCY BIN to weave the split real/imag results into the interleaved layout IEngine.RFFT
        // returns. At numFreqs=129 and batchSize=4096 that is 4096 transform launches plus ~1.06 MILLION
        // single-element device-to-device copies for ONE call — the copies, not the transforms, dominated.
        //
        // BatchedFFT was already on IDirectGpuBackend and simply unused here. The interleave had no
        // primitive at all (every SplitComplex* op works on separate real/imag buffers, which is the
        // GPU-native layout), so InterleaveComplex was added to all backends to close that gap.
        var gpuResult = DispatchDeferredGpuOp<T>(backend, batchSize * numFreqs * 2, outputShape, output =>
        {
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var padRealLease = AllocateTransientScratch(backend, batchSize * nFft);
            var padReal = padRealLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var padImagLease = AllocateTransientScratch(backend, batchSize * nFft);
            var padImag = padImagLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var specRealLease = AllocateTransientScratch(backend, batchSize * nFft);
            var specReal = specRealLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var specImagLease = AllocateTransientScratch(backend, batchSize * nFft);
            var specImag = specImagLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var packRealLease = AllocateTransientScratch(backend, batchSize * numFreqs);
            var packReal = packRealLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var packImagLease = AllocateTransientScratch(backend, batchSize * numFreqs);
            var packImag = packImagLease.Buffer;

            // Zero-pad every signal from signalLength up to nFft in one strided copy.
            backend.Fill(padReal, 0f, batchSize * nFft);
            backend.Fill(padImag, 0f, batchSize * nFft);
            backend.CopyRows(inputBuffer.Buffer, padReal, signalLength, nFft, batchSize, signalLength);

            backend.BatchedFFT(padReal, padImag, specReal, specImag, batchSize, nFft, inverse: false);

            // Keep only the positive frequencies (0..Nyquist) of each row, then weave to interleaved.
            backend.CopyRows(specReal, packReal, nFft, numFreqs, batchSize, numFreqs);
            backend.CopyRows(specImag, packImag, nFft, numFreqs, batchSize, numFreqs);
            backend.InterleaveComplex(packReal, packImag, output, batchSize * numFreqs);
            // No host sync: scratch is released in stream order like every other op's, and the result stays
            // resident. A Synchronize here stalled the host once per transform (forward and adjoint alike).
        });

        // Same backward as CpuEngine.RFFT: the ADJOINT, not the inverse. This previously routed the
        // gradient through engine.IRFFT, which is the INVERSE transform (1/N scaling plus Hermitian
        // doubling) rather than the transpose — the same adjoint-vs-inverse confusion fixed on the CPU
        // side earlier in this branch. RecordUnary is a no-op when no tape is active, so this costs
        // nothing outside training.
        //
        // Prefers a GPU-EXECUTED adjoint so the backward stays on the device the forward ran on;
        // RfftAdjointGpu returns null when the GPU path is unavailable and the managed adjoint takes
        // over, so the gradient is identical either way, only the device differs.
        Autodiff.DifferentiableOps.RecordUnary("RFFT", gpuResult, input,
            static (gradOutput, inputs, output, savedState, engine, grads) =>
            {
                int n = (int)savedState[0];
                int nf = (int)savedState[1];
                if (engine.TryGet<DirectGpuTensorEngine>(out var gpu))
                {
                    var gpuGrad = gpu.RfftAdjointGpu(gradOutput, n, nf, inputs[0]._shape);
                    if (gpuGrad is not null)
                    {
                        Autodiff.DifferentiableOps.AccumulateGrad(grads, inputs[0], gpuGrad, engine);
                        return;
                    }
                }
                Autodiff.BackwardFunctions<T>.RFFTAdjointBackward(
                    gradOutput, inputs, output, savedState, engine, grads);
            },
            new object[] { signalLength, nFft });
        return gpuResult;
    }

    Tensor<T> IEngine.IRFFT<T>(Tensor<T> input, int outputLength)
    {
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (outputLength <= 0) throw new ArgumentException("outputLength must be positive", nameof(outputLength));
        // As with RFFT: record the tape node rather than bailing, so training keeps the GPU path.
        if (Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || input.Rank == 0 || input.Length == 0 || (input._shape[^1] & 1) != 0
            || !TryGetBackend(out var backend))
            return base.IRFFT(input, outputLength);

        int interleavedLength = input._shape[^1];
        int numFreqs = interleavedLength / 2;
        int nFft = (numFreqs - 1) * 2;
        // BatchedFFT is radix-2 on every backend and does not reject other lengths (CUDA/HIP take a truncated
        // log2 and run too few stages), so a non-power-of-two transform must use the CPU path.
        if (numFreqs < 2 || outputLength > nFft || (nFft & (nFft - 1)) != 0)
        {
            if (ThrowOnGpuKernelFallback)
                throw new NotSupportedException("IRFFT has no eligible GPU route for this transform length.");
            return base.IRFFT(input, outputLength);
        }
        int batchSize = input.Length / interleavedLength;
        var outputShape = input.Shape.ToArray();
        outputShape[^1] = outputLength;
        using var inputBuffer = GetOrAllocateBuffer(backend, input);

        var gpuResult = DispatchDeferredGpuOp<T>(backend, batchSize * outputLength, outputShape, output =>
        {
            // The de-interleave is now ONE kernel over the whole batch instead of two single-element
            // device copies per frequency bin per signal (~1.06M copies at numFreqs=129, batchSize=4096).
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var allRealLease = AllocateTransientScratch(backend, batchSize * numFreqs, fullyWritten: true);
            var allReal = allRealLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var allImagLease = AllocateTransientScratch(backend, batchSize * numFreqs, fullyWritten: true);
            var allImag = allImagLease.Buffer;
            backend.DeinterleaveComplex(inputBuffer.Buffer, allReal, allImag, batchSize * numFreqs);

            // Batched: a FIXED number of launches regardless of batchSize. The previous loop ran four launches
            // PER SIGNAL (copy real, copy imag, per-signal IRFFT, copy out) because the backend has no batched
            // IRFFT -- 4096 launches for 1024 signals. The conjugate-symmetric expansion that per-signal IRFFT did
            // internally is a GATHER: full[b, k] = half[b, k] for k <= nFft/2 and conj(half[b, nFft - k]) above,
            // so one index gather per component (plus a sign flip of the mirrored imaginary part) builds every
            // full spectrum, and one BatchedFFT inverse transforms them all. Taking the real part afterwards also
            // discards the imaginary part of the DC and Nyquist bins, exactly as a real inverse transform does.
            // The index table depends on (batch, numFreqs, nFft), while the sign row [nFft] is 1D and broadcast across batch.
            int fullCount = batchSize * nFft;
            using var indexBuffer = CachedSpectrumConstant(backend, SpectrumConstant.IrfftGatherIndex, batchSize, numFreqs, nFft);
            using var signBuffer = CachedSpectrumConstant(backend, SpectrumConstant.IrfftImagSign, 1, numFreqs, nFft);
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var fullRealLease = AllocateTransientScratch(backend, fullCount, fullyWritten: true);
            var fullReal = fullRealLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var fullImagRawLease = AllocateTransientScratch(backend, fullCount, fullyWritten: true);
            var fullImagRaw = fullImagRawLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var fullImagLease = AllocateTransientScratch(backend, fullCount, fullyWritten: true);
            var fullImag = fullImagLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var timeRealLease = AllocateTransientScratch(backend, fullCount, fullyWritten: true);
            var timeReal = timeRealLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var timeImagLease = AllocateTransientScratch(backend, fullCount, fullyWritten: true);
            var timeImag = timeImagLease.Buffer;
            backend.Gather(allReal, indexBuffer.Buffer, fullReal, fullCount, 1);
            backend.Gather(allImag, indexBuffer.Buffer, fullImagRaw, fullCount, 1);
            backend.BroadcastMultiplyLastAxis(fullImagRaw, signBuffer.Buffer, fullImag, batchSize, nFft);
            backend.BatchedFFT(fullReal, fullImag, timeReal, timeImag, batchSize, nFft, inverse: true);
            backend.CopyRows(timeReal, output, nFft, outputLength, batchSize, outputLength);
        }, fullyWritten: true);

        // Mirrors CpuEngine.IRFFT: the backward of IRFFT is its ADJOINT, not RFFT. Routing the
        // gradient through engine.RFFT treated the inverse transform's transpose as a forward
        // transform, dropping the 1/N scaling and the Hermitian-doubling structure — the same
        // adjoint-vs-inverse defect fixed on the CPU side earlier in this branch.
        //
        // Prefers a GPU-EXECUTED adjoint, as RFFT above does, so the backward stays on the device the
        // forward ran on. Recording BackwardFunctions.IRFFTAdjointBackward unconditionally meant every
        // IRFFT training step materialised host arrays and ran the transform on the CPU even under the
        // GPU engine. IrfftAdjointGpu returns null when the GPU path is unavailable and the managed
        // adjoint takes over, so the gradient is identical either way — only the device differs.
        Autodiff.DifferentiableOps.RecordUnary("IRFFT", gpuResult, input,
            static (gradOutput, inputs, output, savedState, engine, grads) =>
            {
                int nf = (int)savedState[0];
                int n = (int)savedState[1];
                int outLen = (int)savedState[2];
                if (engine.TryGet<DirectGpuTensorEngine>(out var gpu))
                {
                    var gpuGrad = gpu.IrfftAdjointGpu(gradOutput, nf, n, outLen, inputs[0]._shape);
                    if (gpuGrad is not null)
                    {
                        Autodiff.DifferentiableOps.AccumulateGrad(grads, inputs[0], gpuGrad, engine);
                        return;
                    }
                }
                Autodiff.BackwardFunctions<T>.IRFFTAdjointBackward(
                    gradOutput, inputs, output, savedState, engine, grads);
            },
            new object[] { numFreqs, nFft, outputLength });
        return gpuResult;
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorAddMM<T>(Tensor<T> input, Tensor<T> a, Tensor<T> b, T alpha, T beta)
    {
        using var __gpuOp = EnterGpuOp();
        // Null contract matches the base (throw, don't silently no-op).
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));

        // Fall back to the CpuEngine base (which records the LazyNode in GraphMode / the
        // fused AddMMBackward on the tape, and validates shapes) when:
        //  - GraphMode is tracing or no GPU is available (TryGetBackend == false), or
        //  - the operands are not the 2-D matrices the GPU GEMM path handles.
        if (a.Rank != 2 || b.Rank != 2 || !TryGetBackend(out _))
        {
            return base.TensorAddMM(input, a, b, alpha, beta);
        }

        try
        {
            // result = alpha*(a@b) + beta*input, entirely on the device.
            // TensorMatMul and TensorAddScaled are GPU-resident overrides that each record
            // their own backward (MatMulBackward, AddScaledBackward), so AddScaled∘MatMul is
            // gradient-equivalent to the single fused AddMMBackward the base records.
            var mm = TensorMatMul(a, b);
            return TensorAddScaled(mm, input, alpha, beta);
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorAddMM", capabilityGap);
            // Any shape/dtype/GPU error: defer to the correct, fully-validated CPU path.
            return base.TensorAddMM(input, a, b, alpha, beta);
        }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorMatMul2DWithPrePackedB<T>(
        Tensor<T> a, Tensor<T> b, BlasManaged.WeightPackHandle prePackedB)
    {
        using var __gpuOp = EnterGpuOp();
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (prePackedB is null) throw new ArgumentNullException(nameof(prePackedB));

        // prePackedB is a CPU managed-BLAS panel layout — meaningless on the GPU; `b` is the
        // original right-hand matrix. The CPU path downloads a/b to run the managed pre-packed
        // GEMM; route to the GPU GEMM (a@b) instead so the op stays device-resident. The pre-pack
        // was only a CPU speedup, so dropping it on the GPU changes nothing about the result.
        // Non-2-D / GraphMode / no-GPU defer to base (which also falls back to TensorMatMul for
        // unsupported dtypes).
        if (a.Rank != 2 || b.Rank != 2 || !TryGetBackend(out _))
            return base.TensorMatMul2DWithPrePackedB(a, b, prePackedB);

        try { return TensorMatMul(a, b); }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorMatMul2DWithPrePackedB", capabilityGap); return base.TensorMatMul2DWithPrePackedB(a, b, prePackedB); }
    }

    /// <inheritdoc/>
    public override T TensorVecDot<T>(Tensor<T> a, Tensor<T> b)
    {
        BeginHostScalarRead(a);
        BeginHostScalarRead(b);
        using var __gpuOp = EnterGpuOp();
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));

        // VecDot(a,b) = sum(a[i]*b[i]) over two equal-length 1-D vectors, returning a scalar.
        // The CPU base downloads BOTH whole vectors to multiply-accumulate on the host; instead
        // do the elementwise multiply + full reduction on the GPU (the expensive O(n) part) and
        // download only the single scalar result. Defer non-conforming shapes / no-GPU to base.
        // Half/BFloat16: the composition below would round every product to T before the sum (a product above 65,504
        // is +Inf in Half); the CPU engine multiplies and accumulates in float32 and rounds once.
        if (a.Rank != 1 || b.Rank != 1 || a.Length != b.Length || CpuEngine.IsLowPrecisionFloat<T>() || !TryGetBackend(out _))
            return base.TensorVecDot(a, b);

        try
        {
            var prod = TensorMultiply(a, b);           // GPU elementwise [n]
            var sum = ReduceSum(prod, null, false);    // GPU reduce-all -> 1 element
            using var spanLease = sum.Lease();
            var span = spanLease.Span;
            if (span.Length != 1) return base.TensorVecDot(a, b);
            return span[0];
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorVecDot", capabilityGap);
            return base.TensorVecDot(a, b);
        }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorMultiDot<T>(Tensor<T>[] matrices)
    {
        using var __gpuOp = EnterGpuOp();
        if (matrices is null) throw new ArgumentNullException(nameof(matrices));
        if (matrices.Length == 0) throw new ArgumentException("MultiDot requires at least one matrix");
        if (matrices.Length == 1) return matrices[0];

        // The CPU base routes the chain through TensorEinsum (host). Multiply the chain with the
        // device-resident GPU GEMM instead. Require all-2-D with chained inner dims (the GPU GEMM
        // path); otherwise defer to base. GraphMode / no-GPU also defer.
        if (!TryGetBackend(out _))
            return base.TensorMultiDot(matrices);
        foreach (var mt in matrices)
            if (mt is null || mt.Rank != 2)
                return base.TensorMultiDot(matrices);
        for (int i = 1; i < matrices.Length; i++)
            if (matrices[i - 1]._shape[1] != matrices[i]._shape[0])
                return base.TensorMultiDot(matrices);

        try
        {
            // Classic matrix-chain DP to pick the parenthesization that minimizes total GEMM
            // FLOPs (same optimization the CPU einsum greedy-path does), then multiply on the GPU.
            int nM = matrices.Length;
            var dims = new int[nM + 1];
            dims[0] = matrices[0]._shape[0];
            for (int i = 0; i < nM; i++) dims[i + 1] = matrices[i]._shape[1];

            var cost = new long[nM, nM];
            var split = new int[nM, nM];
            for (int len = 2; len <= nM; len++)
                for (int i = 0; i + len - 1 < nM; i++)
                {
                    int j = i + len - 1;
                    cost[i, j] = long.MaxValue;
                    for (int s = i; s < j; s++)
                    {
                        long c = cost[i, s] + cost[s + 1, j] + (long)dims[i] * dims[s + 1] * dims[j + 1];
                        if (c < cost[i, j]) { cost[i, j] = c; split[i, j] = s; }
                    }
                }

            return MultiplyChainOnGpu(matrices, split, 0, nM - 1);
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorMultiDot", capabilityGap);
            return base.TensorMultiDot(matrices);
        }
    }

    // Recursively multiply matrices[i..j] in the optimal order from the chain-DP split table,
    // using the GPU-resident TensorMatMul (which records MatMulBackward for each product).
    private Tensor<T> MultiplyChainOnGpu<T>(Tensor<T>[] m, int[,] split, int i, int j)
    {
        if (i == j) return m[i];
        int s = split[i, j];
        var left = MultiplyChainOnGpu(m, split, i, s);
        var right = MultiplyChainOnGpu(m, split, s + 1, j);
        return TensorMatMul(left, right);
    }

    // A non-empty rank-4 input whose every normalization parameter has an entry per channel: the batch-norm kernels
    // divide by batch * channels and index each parameter by channel.
    private static bool BatchNormParametersCoverChannels<T>(Tensor<T> x, Tensor<T> gamma, Tensor<T> beta, Tensor<T> mean,
        Tensor<T> variance)
    {
        int channels = x.Shape._dims[1];
        return x.Length > 0 && gamma.Length >= channels && beta.Length >= channels && mean.Length >= channels
            && variance.Length >= channels;
    }

    /// <inheritdoc/>
    public override Tensor<T> BatchNormInference<T>(Tensor<T> x, Tensor<T> gamma, Tensor<T> beta, Tensor<T> mean,
        Tensor<T> variance, double epsilon, FusedActivationType activation)
    {
        using var __gpuOp = EnterGpuOp();
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (activation == FusedActivationType.None)
            return BatchNormInference(x, gamma, beta, mean, variance, epsilon);
        if (gamma is null) throw new ArgumentNullException(nameof(gamma));
        if (beta is null) throw new ArgumentNullException(nameof(beta));
        if (mean is null) throw new ArgumentNullException(nameof(mean));
        if (variance is null) throw new ArgumentNullException(nameof(variance));
        if (IsTapeActive<T>() || x.Rank != 4 || !TryGetBackend(out var backend))
            return base.BatchNormInference(x, gamma, beta, mean, variance, epsilon, activation);
        // An empty tensor has nothing to activate: the six-argument overload validates the parameters and returns it.
        // (The base would also run the activation, and a device activation cannot allocate an empty buffer.)
        if (x.Length == 0)
            return BatchNormInference(x, gamma, beta, mean, variance, epsilon);
        // A parameter shorter than the channel count: the CPU path validates it and applies the activation after the
        // six-argument overload, which repeats this check before any kernel runs.
        if (!BatchNormParametersCoverChannels(x, gamma, beta, mean, variance))
            return base.BatchNormInference(x, gamma, beta, mean, variance, epsilon, activation);

        var bufOut = default(OwnedBuffer);
        bool ownershipTransferred = false;
        try
        {
            int batch = x.Shape._dims[0];
            int channels = x.Shape._dims[1];
            int spatial = x.Length / (batch * channels);
            using var bufIn = GetOrAllocateBuffer(backend, x);
            using var bufGamma = GetWeightBufferPreferResident(backend, gamma, PersistentTensorRole.NormalizationParams);
            using var bufBeta = GetWeightBufferPreferResident(backend, beta, PersistentTensorRole.NormalizationParams);
            using var bufMean = GetWeightBufferPreferResident(backend, mean, PersistentTensorRole.NormalizationParams);
            using var bufVar = GetWeightBufferPreferResident(backend, variance, PersistentTensorRole.NormalizationParams);
            bufOut = AllocateFullyWrittenOutputBuffer(backend, x.Length);
            using var bufSaveMean = AllocateFullyWrittenOutputBuffer(backend, channels);
            using var bufSaveInvVar = AllocateFullyWrittenOutputBuffer(backend, channels);
            // One pass: normalize with the running statistics and apply the activation (batchnorm_relu and kin).
            if (!backend.TryFusedBatchNormActivation(bufIn.Buffer, bufOut.Buffer, bufGamma.Buffer, bufBeta.Buffer,
                    bufMean.Buffer, bufVar.Buffer, bufSaveMean.Buffer, bufSaveInvVar.Buffer,
                    batch, channels, spatial, (float)epsilon, 0.1f, /*training:*/ false, activation))
            {
                bufOut.Dispose();
                bufOut = default;
                // No fused kernel for this activation: the device batch norm, then the activation through this engine,
                // so the value stays on the device. The base ran both on the host (a download and an upload per call).
                var normalized = BatchNormInference(x, gamma, beta, mean, variance, epsilon);
                // ReLU6 as a device clamp: its registry handler is a host loop (a download and an upload per call).
                if (activation == FusedActivationType.ReLU6)
                    return TensorClamp(normalized, MathHelper.GetNumericOperations<T>().Zero,
                        MathHelper.GetNumericOperations<T>().FromDouble(6.0));
                return ActivationRegistry.Get(activation) is { } handler ? handler.Apply(this, normalized) : normalized;
            }
            var result = DeferTensorResult<T>(backend, bufOut.Buffer, x.Length, x.Shape.ToArray());
            bufOut.RelinquishOwnership();
            ownershipTransferred = true;
            return result;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("BatchNormInferenceActivation", capabilityGap);
            if (!ownershipTransferred) bufOut.Dispose();
            return base.BatchNormInference(x, gamma, beta, mean, variance, epsilon, activation);
        }
    }

    /// <inheritdoc/>
    public override Tensor<T> BatchNormInference<T>(
        Tensor<T> x, Tensor<T> gamma, Tensor<T> beta, Tensor<T> mean, Tensor<T> variance, double epsilon)
    {
        using var __gpuOp = EnterGpuOp();
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (gamma is null) throw new ArgumentNullException(nameof(gamma));
        if (beta is null) throw new ArgumentNullException(nameof(beta));
        if (mean is null) throw new ArgumentNullException(nameof(mean));
        if (variance is null) throw new ArgumentNullException(nameof(variance));

        // The CPU base normalizes (x-mean)/sqrt(var+eps)*gamma+beta on the host, downloading x.
        // The backend BatchNorm kernel with training:false does exactly this using the PROVIDED
        // running mean/variance — a single on-device kernel. The op's contract is rank-4 NCHW;
        // defer non-rank-4 to base (it throws the proper error). Tape-active / no-GPU also defer
        // (BatchNormInference is an eval-mode op, so the tape is normally inactive).
        if (IsTapeActive<T>() || x.Rank != 4 || !TryGetBackend(out var backend))
            return base.BatchNormInference(x, gamma, beta, mean, variance, epsilon);
        // An empty tensor or a parameter shorter than the channel count goes to the base implementation, which
        // validates it: the kernel would divide by zero or read past a parameter. The fused-activation overload's
        // fallback reaches this override too (the base composes it from this one), so the check lives here.
        if (!BatchNormParametersCoverChannels(x, gamma, beta, mean, variance))
            return base.BatchNormInference(x, gamma, beta, mean, variance, epsilon);

        var bufOut = default(OwnedBuffer);
        bool ownershipTransferred = false;
        try
        {
            int batch = x.Shape._dims[0];
            int channels = x.Shape._dims[1];
            int spatial = x.Length / (batch * channels);
            using var bufIn = GetOrAllocateBuffer(backend, x);
            // The affine parameters and running statistics are the layer's persistent state: fetch them the way
            // FusedBatchNorm does, through the resident weight cache (version-checked against host writes), not
            // the activation path, which uploaded all four on every call and blocked on each upload.
            using var bufGamma = GetWeightBufferPreferResident(backend, gamma, PersistentTensorRole.NormalizationParams);
            using var bufBeta = GetWeightBufferPreferResident(backend, beta, PersistentTensorRole.NormalizationParams);
            using var bufMean = GetWeightBufferPreferResident(backend, mean, PersistentTensorRole.NormalizationParams);
            using var bufVar = GetWeightBufferPreferResident(backend, variance, PersistentTensorRole.NormalizationParams);
            bufOut = AllocateFullyWrittenOutputBuffer(backend, x.Length);
            // saveMean/saveInvVar are training-only outputs; the inference path ignores them but
            // the kernel signature requires the buffers, so hand it scratch of size [channels]. Inference writes every
            // output element and never reads the save buffers, so none of the three is zero-filled first: each fill was a
            // driver call of its own (~5 us on WDDM), three per batch norm, a sixth of a MobileNetV2 b1 predict.
            using var bufSaveMean = AllocateFullyWrittenOutputBuffer(backend, channels);
            using var bufSaveInvVar = AllocateFullyWrittenOutputBuffer(backend, channels);
            backend.BatchNorm(bufIn.Buffer, bufOut.Buffer, bufGamma.Buffer, bufBeta.Buffer,
                bufMean.Buffer, bufVar.Buffer, bufSaveMean.Buffer, bufSaveInvVar.Buffer,
                batch, channels, spatial, (float)epsilon, 0.1f, /*training:*/ false);
            var result = DeferTensorResult<T>(backend, bufOut.Buffer, x.Length, x.Shape.ToArray());
            bufOut.RelinquishOwnership();
            ownershipTransferred = true;
            return result;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("BatchNormInference", capabilityGap);
            if (!ownershipTransferred) bufOut.Dispose();
            return base.BatchNormInference(x, gamma, beta, mean, variance, epsilon);
        }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorInner<T>(Tensor<T> a, Tensor<T> b)
    {
        using var __gpuOp = EnterGpuOp();
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));

        int ra = a.Rank, rb = b.Rank;
        // Inner product contracts the LAST axis of each operand (sizes must match) and produces
        // out-shape a.shape[:-1] ++ b.shape[:-1]. Flatten the free dims: a -> [Ma,K], b -> [Mb,K],
        // then out2d = a2 @ b2ᵀ (= TensorMatMulTransposed, GPU-resident) reshaped to the full out-shape.
        // Reshape preserves GPU residency (the view shares the cached buffer), so the whole chain stays
        // on the device — no host round-trip, unlike the CPU base's TensorEinsum path. The rank-1×rank-1
        // pure scalar dot (empty out-shape / rank-0) is left to base; TensorVecDot covers that case.
        if (ra < 1 || rb < 1 || (ra == 1 && rb == 1)
            || a._shape[ra - 1] != b._shape[rb - 1]
            || !TryGetBackend(out _))
        {
            return base.TensorInner(a, b);
        }

        try
        {
            int k = a._shape[ra - 1];
            int ma = a.Length / k;
            int mb = b.Length / k;
            var a2 = ra == 2 ? a : a.Reshape(ma, k);
            var b2 = rb == 2 ? b : b.Reshape(mb, k);
            var r2 = TensorMatMulTransposed(a2, b2);   // [ma, mb], device-resident

            if (ra == 2 && rb == 2) return r2;          // already the right shape

            var outShape = new int[(ra - 1) + (rb - 1)];
            for (int i = 0; i < ra - 1; i++) outShape[i] = a._shape[i];
            for (int i = 0; i < rb - 1; i++) outShape[ra - 1 + i] = b._shape[i];
            return r2.Reshape(outShape);
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorInner", capabilityGap); return base.TensorInner(a, b); }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorDot<T>(Tensor<T> a, Tensor<T> b, int[] axesA, int[] axesB)
    {
        using var __gpuOp = EnterGpuOp();
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (axesA is null) throw new ArgumentNullException(nameof(axesA));
        if (axesB is null) throw new ArgumentNullException(nameof(axesB));

        int ra = a.Rank, rb = b.Rank, na = axesA.Length;

        // The CPU base routes through TensorEinsum (host). Implement the general contraction on the
        // GPU as permute(a)→reshape→GEMM→reshape, which stays device-resident (GPU TensorPermute +
        // residency-preserving Reshape + GPU TensorMatMul). Defer to base for: mismatched axis counts,
        // the no-contraction (outer-product, na==0) and full-contraction-to-scalar (rank-0 output)
        // edges, invalid/negative/duplicate axes, int-overflowing sizes, and no-GPU.
        if (na != axesB.Length || na == 0 || !TryGetBackend(out _))
            return base.TensorDot(a, b, axesA, axesB);

        var inA = new bool[ra];
        var inB = new bool[rb];
        long k = 1;
        for (int i = 0; i < na; i++)
        {
            int ax = axesA[i], bx = axesB[i];
            if (ax < 0 || ax >= ra || bx < 0 || bx >= rb || inA[ax] || inB[bx]
                || a._shape[ax] != b._shape[bx])
                return base.TensorDot(a, b, axesA, axesB);
            inA[ax] = true; inB[bx] = true;
            k *= a._shape[ax];
        }

        var freeA = new List<int>(ra - na);
        for (int i = 0; i < ra; i++) if (!inA[i]) freeA.Add(i);
        var freeB = new List<int>(rb - na);
        for (int i = 0; i < rb; i++) if (!inB[i]) freeB.Add(i);
        if (freeA.Count == 0 && freeB.Count == 0)
            return base.TensorDot(a, b, axesA, axesB);   // scalar (rank-0) result → base

        long faL = 1; foreach (var ax in freeA) faL *= a._shape[ax];
        long fbL = 1; foreach (var bx in freeB) fbL *= b._shape[bx];
        if (faL > int.MaxValue || fbL > int.MaxValue || k > int.MaxValue)
            return base.TensorDot(a, b, axesA, axesB);

        try
        {
            // Permute a to [free_a..., contracted...] and b to [contracted..., free_b...] so the
            // contraction becomes a plain 2-D GEMM aP[Fa,K] @ bP[K,Fb].
            var permA = new int[ra];
            { int p = 0; foreach (var ax in freeA) permA[p++] = ax; for (int i = 0; i < na; i++) permA[p++] = axesA[i]; }
            var permB = new int[rb];
            { int p = 0; for (int i = 0; i < na; i++) permB[p++] = axesB[i]; foreach (var bx in freeB) permB[p++] = bx; }

            var aP = IsIdentityPerm(permA) ? a : TensorPermute(a, permA);
            var bP = IsIdentityPerm(permB) ? b : TensorPermute(b, permB);
            var a2 = aP.Reshape((int)faL, (int)k);
            var b2 = bP.Reshape((int)k, (int)fbL);
            var r2 = TensorMatMul(a2, b2);   // [Fa, Fb], device-resident

            var outShape = new int[freeA.Count + freeB.Count];
            int oi = 0;
            foreach (var ax in freeA) outShape[oi++] = a._shape[ax];
            foreach (var bx in freeB) outShape[oi++] = b._shape[bx];
            return r2.Reshape(outShape);
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorDot", capabilityGap); return base.TensorDot(a, b, axesA, axesB); }
    }

    private static bool IsIdentityPerm(int[] perm)
    {
        for (int i = 0; i < perm.Length; i++) if (perm[i] != i) return false;
        return true;
    }

    // ----- Category F: shape / view / layout -----
    // The CPU base implements these as tensor.Transpose(perm), which returns a STRIDED view.
    // Feeding a strided view to a GPU op forces a host materialization (download + CPU permute +
    // re-upload). Routing through the GPU TensorPermute override physically reorders on the device
    // into a contiguous resident buffer instead — same permutation, no host round-trip.
    // The metadata-only and stack aliases below already preserve residency through Reshape,
    // TensorFlip, TensorConcatenate, and TensorBroadcastTo. Keep explicit overrides so the interface
    // map records that this behavior is intentional and future CpuEngine changes cannot silently
    // replace the resident composition with host work.

    /// <inheritdoc/>
    public override Tensor<T> TensorFliplr<T>(Tensor<T> tensor)
    {
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (tensor.Rank < 2)
            throw new ArgumentException("Fliplr requires a tensor with at least 2 dimensions");
        return TensorFlip(tensor, new[] { tensor.Rank - 1 });
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorFlipud<T>(Tensor<T> tensor)
    {
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (tensor.Rank < 1)
            throw new ArgumentException("Flipud requires a tensor with at least 1 dimension");
        return TensorFlip(tensor, new[] { 0 });
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorAtLeast1D<T>(Tensor<T> tensor)
    {
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        return tensor.Rank >= 1 ? tensor : tensor.Reshape(new[] { 1 });
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorAtLeast2D<T>(Tensor<T> tensor)
    {
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (tensor.Rank >= 2) return tensor;
        return tensor.Rank == 0
            ? tensor.Reshape(new[] { 1, 1 })
            : tensor.Reshape(new[] { 1, tensor.Shape._dims[0] });
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorAtLeast3D<T>(Tensor<T> tensor)
    {
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (tensor.Rank >= 3) return tensor;
        if (tensor.Rank == 0) return tensor.Reshape(new[] { 1, 1, 1 });
        if (tensor.Rank == 1) return tensor.Reshape(new[] { 1, tensor.Shape._dims[0], 1 });
        return tensor.Reshape(new[] { 1, tensor.Shape._dims[0], tensor.Shape._dims[1] });
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorHStack<T>(Tensor<T>[] tensors)
    {
        if (tensors is null || tensors.Length == 0)
            throw new ArgumentNullException(nameof(tensors));
        return TensorConcatenate(tensors, tensors[0].Rank == 1 ? 0 : 1);
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorVStack<T>(Tensor<T>[] tensors)
    {
        if (tensors is null || tensors.Length == 0)
            throw new ArgumentNullException(nameof(tensors));
        var promoted = new Tensor<T>[tensors.Length];
        for (int i = 0; i < tensors.Length; i++)
            promoted[i] = tensors[i].Rank == 1
                ? tensors[i].Reshape(new[] { 1, tensors[i].Shape._dims[0] })
                : tensors[i];
        return TensorConcatenate(promoted, 0);
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorDStack<T>(Tensor<T>[] tensors)
    {
        if (tensors is null || tensors.Length == 0)
            throw new ArgumentNullException(nameof(tensors));
        var promoted = new Tensor<T>[tensors.Length];
        for (int i = 0; i < tensors.Length; i++)
            promoted[i] = TensorAtLeast3D(tensors[i]);
        return TensorConcatenate(promoted, 2);
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorColumnStack<T>(Tensor<T>[] tensors)
    {
        if (tensors is null || tensors.Length == 0)
            throw new ArgumentNullException(nameof(tensors));
        var promoted = new Tensor<T>[tensors.Length];
        for (int i = 0; i < tensors.Length; i++)
            promoted[i] = tensors[i].Rank == 1
                ? tensors[i].Reshape(new[] { tensors[i].Shape._dims[0], 1 })
                : tensors[i];
        return TensorConcatenate(promoted, 1);
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorRowStack<T>(Tensor<T>[] tensors) => TensorVStack(tensors);

    /// <inheritdoc/>
    public override Tensor<T> TensorExpandAs<T>(Tensor<T> tensor, Tensor<T> other)
    {
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (other is null) throw new ArgumentNullException(nameof(other));
        return TensorBroadcastTo(tensor, other.Shape.ToArray());
    }

    /// <inheritdoc/>
    public override Tensor<T> ReorderToNchwc<T>(Tensor<T> tensor, LinearAlgebra.TensorLayout targetLayout)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (!targetLayout.IsChannelPacked())
            throw new ArgumentException($"Target layout {targetLayout} is not a channel-packed layout.",
                nameof(targetLayout));
        if (tensor.Layout == targetLayout) return tensor;
        if (tensor.Rank != 4)
            throw new ArgumentException($"NCHWc reorder requires rank-4 input, got rank {tensor.Rank}.");

        int block = targetLayout.CBlock();
        int n = tensor.Shape._dims[0], c = tensor.Shape._dims[1];
        int h = tensor.Shape._dims[2], w = tensor.Shape._dims[3];
        if (c % block != 0)
            throw new ArgumentException($"NCHWc reorder requires C ({c}) divisible by cBlock ({block}).");
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive || !TryGetBackend(out var backend))
            return base.ReorderToNchwc(tensor, targetLayout);

        // Interpret NCHW as [N,Cb,block,H,W], then materialize [N,Cb,H,W,block]. Supplying
        // the physical and public shapes directly avoids metadata-only reshape views losing
        // the authoritative resident buffer on either side of the permutation kernel.
        var packed = PermuteResidentGpu(backend, tensor, new[] { 0, 1, 3, 4, 2 },
            new[] { n, c / block, block, h, w }, new[] { n, c, h, w });
        packed.Layout = targetLayout;
        return packed;
    }

    /// <inheritdoc/>
    public override Tensor<T> ReorderToNchw<T>(Tensor<T> tensor)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (tensor.Layout == LinearAlgebra.TensorLayout.Nchw) return tensor;
        if (tensor.Rank != 4)
            throw new ArgumentException($"NCHWc -> NCHW reorder requires rank-4 input, got rank {tensor.Rank}.");

        int block = tensor.Layout.CBlock();
        int n = tensor.Shape._dims[0], c = tensor.Shape._dims[1];
        int h = tensor.Shape._dims[2], w = tensor.Shape._dims[3];
        if (c % block != 0)
            throw new ArgumentException($"NCHWc -> NCHW reorder requires C ({c}) divisible by cBlock ({block}).");
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive || !TryGetBackend(out var backend))
            return base.ReorderToNchw(tensor);

        // Interpret the packed physical buffer as [N,Cb,H,W,block], then materialize NCHW.
        var unpacked = PermuteResidentGpu(backend, tensor, new[] { 0, 1, 4, 2, 3 },
            new[] { n, c / block, h, w, block }, new[] { n, c, h, w });
        unpacked.Layout = LinearAlgebra.TensorLayout.Nchw;
        return unpacked;
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorSwapAxes<T>(Tensor<T> tensor, int axis1, int axis2)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        int rank = tensor.Rank;
        if (axis1 < 0) axis1 += rank;
        if (axis2 < 0) axis2 += rank;
        if (axis1 < 0 || axis1 >= rank || axis2 < 0 || axis2 >= rank || !TryGetBackend(out _))
            return base.TensorSwapAxes(tensor, axis1, axis2);

        try
        {
            var perm = new int[rank];
            for (int i = 0; i < rank; i++) perm[i] = i;
            perm[axis1] = axis2;
            perm[axis2] = axis1;
            return TensorPermute(tensor, perm);
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorSwapAxes", capabilityGap); return base.TensorSwapAxes(tensor, axis1, axis2); }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorMoveDim<T>(Tensor<T> tensor, int source, int destination)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        int rank = tensor.Rank;
        if (source < 0) source += rank;
        if (destination < 0) destination += rank;
        if (source < 0 || source >= rank || destination < 0 || destination >= rank || !TryGetBackend(out _))
            return base.TensorMoveDim(tensor, source, destination);

        try
        {
            // Build the SAME permutation the CPU base does (pull out `source`, insert at
            // `destination`), then materialize it on the GPU.
            var perm = new int[rank];
            int w = 0;
            for (int i = 0; i < rank; i++)
            {
                if (w == destination) { perm[w++] = source; }
                if (i != source)
                {
                    if (w == destination) { perm[w++] = source; }
                    perm[w++] = i;
                }
            }
            if (w < rank) perm[w++] = source;
            return TensorPermute(tensor, perm);
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorMoveDim", capabilityGap); return base.TensorMoveDim(tensor, source, destination); }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorRot90<T>(Tensor<T> tensor, int k = 1, int[]? axes = null)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        axes ??= new[] { 0, 1 };

        // WHEN THE TAPE IS RECORDING, TAKE THE BASE PATH. The GPU rotation below is built from
        // PermuteResidentGpu, which materializes a fresh device buffer through DeferTensorResult
        // and wires no gradient, so the chain from output back to input is cut. The op then looks
        // correct — the values are right — while contributing NOTHING to a backward pass, which is
        // the worst way for an autodiff bug to present. Measured: TensorRot90[4,8] recorded one
        // differentiable leaf on CPU and zero on GPU.
        //
        // This is the same guard the other ops in this file use for the same reason (see
        // TensorCTCLoss and its neighbours): the GPU fast path is an optimization, and an
        // optimization that silently drops gradients is not one.
        if (axes.Length != 2 || axes[0] == axes[1]
            || IsTapeActive<T>() || Compilation.GraphMode.IsActive
            || !TryGetBackend(out var backend))
            return base.TensorRot90(tensor, k, axes);

        int steps = ((k % 4) + 4) % 4;
        if (steps == 0)
            return base.TensorRot90(tensor, k, axes);

        try
        {
            int a0 = axes[0], a1 = axes[1];
            if (a0 < 0) a0 += tensor.Rank;
            if (a1 < 0) a1 += tensor.Rank;
            if (a0 < 0 || a0 >= tensor.Rank || a1 < 0 || a1 >= tensor.Rank)
                return base.TensorRot90(tensor, k, axes);

            // Each 90° step = swap the two axes + flip the (new) axes[0]. Use the MATERIALIZING GPU
            // permute (PermuteResidentGpu), NOT the view-returning TensorPermute: the strided permute
            // view shares the un-permuted buffer, and interleaving that with TensorFlip across multiple
            // steps fed the next op a stale/mis-laid-out buffer (the root-caused deep-chain divergence).
            // Materializing each permute hands TensorFlip a correctly-laid-out contiguous resident buffer.
            var result = tensor;
            for (int s = 0; s < steps; s++)
            {
                var perm = new int[result.Rank];
                for (int i = 0; i < result.Rank; i++) perm[i] = i;
                perm[a0] = a1;
                perm[a1] = a0;
                result = PermuteResidentGpu(backend, result, perm);
                result = TensorFlip(result, new[] { a0 });
            }
            return result;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorRot90", capabilityGap); return base.TensorRot90(tensor, k, axes); }
    }

    /// <inheritdoc/>
    public override Tensor<T>[] TensorTensorSplit<T>(Tensor<T> tensor, int[] indices, int dim = 0)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        int rank = tensor.Rank;
        if (dim < 0) dim += rank;
        if (dim < 0 || dim >= rank || !TryGetBackend(out _))
            return base.TensorTensorSplit(tensor, indices, dim);

        // The CPU base slices each chunk on the host (SliceAlongAxis → GetDataArray loops). Extract
        // every chunk with the GPU-resident TensorSlice instead. The sections/H/V/D-split variants
        // all funnel through this virtual overload, so they ride along automatically. Empty chunks
        // (degenerate split points) fall back to base, which handles the zero-length-dim case.
        try
        {
            int dimSize = tensor._shape[dim];
            var result = new Tensor<T>[indices.Length + 1];
            int prev = 0;
            for (int i = 0; i <= indices.Length; i++)
            {
                int cur = i < indices.Length ? Math.Min(Math.Max(indices[i], prev), dimSize) : dimSize;
                int len = cur - prev;
                if (len <= 0)
                    return base.TensorTensorSplit(tensor, indices, dim);

                var start = new int[rank];
                var length = new int[rank];
                for (int k = 0; k < rank; k++) { start[k] = 0; length[k] = tensor._shape[k]; }
                start[dim] = prev;
                length[dim] = len;
                result[i] = TensorSlice(tensor, start, length);
                prev = cur;
            }
            return result;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorTensorSplit", capabilityGap); return base.TensorTensorSplit(tensor, indices, dim); }
    }

    /// <inheritdoc/>
    public override Tensor<T>[] TensorSplit<T>(Tensor<T> tensor, int numSplits, int axis = 0)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (numSplits <= 0) throw new ArgumentException("Number of splits must be positive", nameof(numSplits));
        int rank = tensor.Rank;
        if (axis < 0) axis += rank;

        // Defer: GraphMode/no-GPU (TryGetBackend false → base records the lazy nodes), the packed
        // NCHWc8 layout (its slicing is physical-layout-specific), and non-divisible sizes (base
        // throws the proper error). TensorHSplit/VSplit/DSplit funnel through this virtual overload.
        if (axis < 0 || axis >= rank
            || tensor.Layout == LinearAlgebra.TensorLayout.Nchwc8
            || !TryGetBackend(out _))
            return base.TensorSplit(tensor, numSplits, axis);

        int axisSize = tensor._shape[axis];
        if (axisSize % numSplits != 0)
            return base.TensorSplit(tensor, numSplits, axis);

        try
        {
            int splitSize = axisSize / numSplits;
            var result = new Tensor<T>[numSplits];
            for (int i = 0; i < numSplits; i++)
            {
                var start = new int[rank];
                var length = new int[rank];
                for (int k = 0; k < rank; k++) { start[k] = 0; length[k] = tensor._shape[k]; }
                start[axis] = i * splitSize;
                length[axis] = splitSize;
                result[i] = TensorSlice(tensor, start, length);   // GPU-resident chunk
            }
            return result;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorSplit", capabilityGap); return base.TensorSplit(tensor, numSplits, axis); }
    }

    /// <inheritdoc/>
    public override Tensor<T>[] TensorUnstack<T>(Tensor<T> tensor, int axis)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (axis < 0) axis += tensor.Rank;
        if (axis < 0 || axis >= tensor.Rank)
            throw new ArgumentOutOfRangeException(nameof(axis));
        if (typeof(T) != typeof(float) || !TryGetBackend(out _))
            return base.TensorUnstack(tensor, axis);

        try
        {
            int count = tensor._shape[axis];
            var outputShape = new int[tensor.Rank - 1];
            for (int source = 0, target = 0; source < tensor.Rank; source++)
                if (source != axis) outputShape[target++] = tensor._shape[source];

            var result = new Tensor<T>[count];
            for (int index = 0; index < count; index++)
            {
                var start = new int[tensor.Rank];
                var length = (int[])tensor._shape.Clone();
                start[axis] = index;
                length[axis] = 1;
                result[index] = TensorSlice(tensor, start, length).Reshape(outputShape);
            }
            return result;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorUnstack", capabilityGap); return base.TensorUnstack(tensor, axis); }
    }

    // ----- Category D: elementwise (wiring existing backend kernels) -----
    // (Reciprocal/Sin/Tanh in the audit are Vector<T> helpers, not Tensor ops — not GPU-residency
    // gaps. The Tensor<Bit>/bool predicates (Eq/IsNan/…) don't fit the float-buffer residency model
    // cleanly and are deferred.)

    /// <inheritdoc/>
    public override Tensor<T> TensorClampMin<T>(Tensor<T> tensor, T min)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        // Graph traces / anomaly mode take the base path. Under a plain tape the device result records the same
        // tape node as the CPU path (ClampMinBackward, boxed T bound), instead of sending the op to the host.
        if (Compilation.GraphMode.IsActive || Autodiff.AnomalyModeScope.IsActive || !TryGetBackend(out var backend))
            return base.TensorClampMin(tensor, min);

        try
        {
            // clamp(x, min, +inf) == max(x, min) exactly (no MaxValue capping of large/inf inputs).
            float minF = ToFloatScalar(min);
            if (ResidentStepActive && !AutocastUsesTypedElementwise && typeof(T) == typeof(float))
            {
                var rout = CreateResidentOutput<T>(backend, tensor.Shape._dims);
                if (TryUnaryResidentInto(rout, tensor, (b, i, o, n) => b.Clamp(i, o, minF, float.PositiveInfinity, n), "TensorClampMinResident"))
                {
                    Autodiff.DifferentiableOps.RecordUnary("TensorClampMin", rout, tensor,
                        Autodiff.BackwardFunctions<T>.ClampMinBackward, savedState: new[] { (object?)min ?? throw new InvalidOperationException("Clamp min must not be null") });
                    return rout;
                }
            }
            using var bufA = GetOrAllocateBuffer(backend, tensor);
            var result = DispatchDeferredGpuOp<T>(
                backend,
                tensor.Length,
                (int[])tensor._shape.Clone(),
                outBuf => backend.Clamp(bufA.Buffer, outBuf, minF, float.PositiveInfinity, tensor.Length),
                fullyWritten: true);
            // Same node and boxed bound CpuEngine records, so the backward sees an identical saved state.
            Autodiff.DifferentiableOps.RecordUnary("TensorClampMin", result, tensor,
                Autodiff.BackwardFunctions<T>.ClampMinBackward, savedState: new[] { (object?)min ?? throw new InvalidOperationException("Clamp min must not be null") });
            return result;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorClampMin", capabilityGap); return base.TensorClampMin(tensor, min); }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorClampMax<T>(Tensor<T> tensor, T max)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (Compilation.GraphMode.IsActive || Autodiff.AnomalyModeScope.IsActive || !TryGetBackend(out var backend))
            return base.TensorClampMax(tensor, max);

        try
        {
            // clamp(x, -inf, max) == min(x, max) exactly.
            float maxF = ToFloatScalar(max);
            if (ResidentStepActive && !AutocastUsesTypedElementwise && typeof(T) == typeof(float))
            {
                var rout = CreateResidentOutput<T>(backend, tensor.Shape._dims);
                if (TryUnaryResidentInto(rout, tensor, (b, i, o, n) => b.Clamp(i, o, float.NegativeInfinity, maxF, n), "TensorClampMaxResident"))
                {
                    Autodiff.DifferentiableOps.RecordUnary("TensorClampMax", rout, tensor,
                        Autodiff.BackwardFunctions<T>.ClampMaxBackward, savedState: new[] { (object?)max ?? throw new InvalidOperationException("Clamp max must not be null") });
                    return rout;
                }
            }
            using var bufA = GetOrAllocateBuffer(backend, tensor);
            var result = DispatchDeferredGpuOp<T>(
                backend,
                tensor.Length,
                (int[])tensor._shape.Clone(),
                outBuf => backend.Clamp(bufA.Buffer, outBuf, float.NegativeInfinity, maxF, tensor.Length),
                fullyWritten: true);
            Autodiff.DifferentiableOps.RecordUnary("TensorClampMax", result, tensor,
                Autodiff.BackwardFunctions<T>.ClampMaxBackward, savedState: new[] { (object?)max ?? throw new InvalidOperationException("Clamp max must not be null") });
            return result;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorClampMax", capabilityGap); return base.TensorClampMax(tensor, max); }
    }

    // ----- Category C: gather / scatter (wiring existing backend kernels) -----
    // Gather ops are read-only (no atomics) so they wire safely. Scatter-add (atomicAdd) is
    // deliberately NOT wired here — a prior engine-level ScatterAdd wiring diverged from CPU
    // (see the note at DirectGpuTensorEngine.TensorGather), so it needs careful A/B validation
    // across the shape grid before re-adding; until then it stays on the correct CPU base.

    /// <inheritdoc/>
    public override Tensor<T> TensorTake<T>(Tensor<T> tensor, Tensor<int> indices)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        if (typeof(T) != typeof(float) || !TryGetBackend(out var backend))
            return base.TensorTake(tensor, indices);

        // Flat gather: dst[i] = flat(tensor)[indices[i]]. The backend Gather kernel with featureSize=1
        // is exactly this (output[i] = source[indices[i]]). Output shape = indices.shape.
        try
        {
            var src = tensor.IsContiguous ? tensor : tensor.Contiguous();
            int n = indices.Length;
            using var bufSrc = GetOrAllocateBuffer(backend, src);
            using var bufIdx = GetOrAllocateInt32IndexBuffer(backend, indices);
            var output = DispatchDeferredGpuOp<T>(backend, n, (int[])indices._shape.Clone(),
                result => backend.Gather(bufSrc.Buffer, bufIdx.Buffer, result, n, 1));
            Autodiff.DifferentiableOps.RecordUnary("TensorTake", output, tensor,
                Autodiff.BackwardFunctions<T>.TakeBackward,
                new object[] { indices, (int[])tensor._shape.Clone() });
            return output;
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorTake(tensor, indices);
        }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorDiagonal<T>(Tensor<T> tensor)
    {
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        // A graph records the base op's node, whose replay comes back here once capture has ended. The base op reads
        // each element through the host indexer, a full readback of a resident matrix (TensorCorrcoef's covariance).
        if (GraphMode.IsActive || tensor.Rank != 2 || typeof(T) != typeof(float) || !TryGetBackend(out _))
            return base.TensorDiagonal(tensor);
        int rows = tensor._shape[0], columns = tensor._shape[1], n = Math.Min(rows, columns);
        if (n == 0) return base.TensorDiagonal(tensor);
        // The diagonal of a row-major [rows, columns] matrix is its flat elements i * (columns + 1): a device gather,
        // whose recorded backward scatters the gradient back onto the diagonal.
        var positions = new int[n];
        for (int i = 0; i < n; i++) positions[i] = i * (columns + 1);
        var flat = Reshape(tensor, new[] { rows * columns });
        return TensorTake(flat, new Tensor<int>(positions, new[] { n }));
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorScatterAdd<T>(Tensor<T> destination, Tensor<int> indices, Tensor<T> updates, int axis = 0)
    {
        if (destination is null) throw new ArgumentNullException(nameof(destination));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        if (updates is null) throw new ArgumentNullException(nameof(updates));
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        if (axis < 0) axis += destination.Rank;

        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive)
            return base.TensorScatterAdd(destination, indices, updates, axis);

        try
        {
            if (TryIndexAddOnDevice(destination, axis, indices, updates) is { } output)
                return output;
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorScatterAdd(destination, indices, updates, axis);
        }
        return base.TensorScatterAdd(destination, indices, updates, axis);
    }

    Tensor<T> IEngine.ScatterAdd<T>(Tensor<T> input, Tensor<int> indices, Tensor<T> values, int axis)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        if (values is null) throw new ArgumentNullException(nameof(values));
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        int normalizedAxis = axis < 0 ? axis + input.Rank : axis;

        // This overload has exactly index_add semantics: clone input, then add each values slice
        // into the destination slice named by the one-dimensional indices tensor.
        if (normalizedAxis >= 0 && normalizedAxis < input.Rank)
            CpuEngine.ValidateIndexedValuesShape("ScatterAdd", input._shape, indices.Length, values._shape, normalizedAxis);
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive)
            return base.ScatterAdd(input, indices, values, axis);
        try
        {
            if (TryIndexAddOnDevice(input, normalizedAxis, indices, values) is { } output)
                return output;
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.ScatterAdd(input, indices, values, axis);
        }
        return base.ScatterAdd(input, indices, values, axis);
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorIndexAdd<T>(Tensor<T> tensor, int axis, Tensor<int> indices, Tensor<T> source)
    {
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        if (source is null) throw new ArgumentNullException(nameof(source));
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        if (axis < 0) axis += tensor.Rank;

        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive)
            return base.TensorIndexAdd(tensor, axis, indices, source);

        try
        {
            if (TryIndexAddOnDevice(tensor, axis, indices, source) is { } output)
                return output;
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorIndexAdd(tensor, axis, indices, source);
        }
        return base.TensorIndexAdd(tensor, axis, indices, source);
    }

    private Tensor<T>? TryIndexAddOnDevice<T>(
        Tensor<T> destination, int axis, Tensor<int> indices, Tensor<T> source)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || axis < 0 || axis >= destination.Rank
            || indices.Rank != 1 || source.Rank != destination.Rank
            || source._shape[axis] != indices.Length
            || !destination.IsContiguous || !source.IsContiguous || !TryGetBackend(out var backend)
            || backend is not IResidentIndexBackend indexBackend)
            return null;

        for (int d = 0; d < destination.Rank; d++)
            if (d != axis && source._shape[d] != destination._shape[d])
                return null;

        int outerSize = 1;
        for (int d = 0; d < axis; d++) outerSize *= destination._shape[d];
        int innerSize = 1;
        for (int d = axis + 1; d < destination.Rank; d++) innerSize *= destination._shape[d];
        int destinationAxis = destination._shape[axis];
        int sourceAxis = source._shape[axis];
        var contiguousIndices = indices.IsContiguous ? indices : indices.Contiguous();
        if (!HasResidentIndexStorage(contiguousIndices))
        {
            using var indexDataLease = contiguousIndices.LeaseReadMemory();
            var indexData = ReadOnlyKernelArray.Of(indexDataLease.Memory);
            for (int i = 0; i < contiguousIndices.Length; i++)
                if ((uint)indexData[i] >= (uint)destinationAxis)
                    throw new ArgumentOutOfRangeException(nameof(indices),
                        $"indices[{i}]={indexData[i]} is out of range for axis length {destinationAxis}.");
        }

        using var destinationBuffer = GetOrAllocateBuffer(backend, destination);
        using var sourceBuffer = GetOrAllocateBuffer(backend, source);
        using var indexBuffer = GetOrAllocateInt32IndexBuffer(backend, contiguousIndices, originalIndices: indices, upperBound: destinationAxis);
        return DispatchDeferredGpuOp<T>(backend, destination.Length,
            (int[])destination._shape.Clone(), output =>
                indexBackend.IndexAdd(destinationBuffer.Buffer, indexBuffer.Buffer,
                    sourceBuffer.Buffer, output, outerSize, sourceAxis, destinationAxis, innerSize));
    }

    internal Tensor<T>? TryIndexSelectBackwardOnDevice<T>(
        int[] inShape, int axis, Tensor<int> indices, Tensor<T> source)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive
            || axis < 0 || axis >= inShape.Length
            || indices.Rank != 1 || source.Rank != inShape.Length
            || source._shape[axis] != indices.Length
            || !source.IsContiguous || !TryGetBackend(out var backend)
            || backend is not IResidentIndexBackend indexBackend)
            return null;

        for (int d = 0; d < inShape.Length; d++)
            if (d != axis && source._shape[d] != inShape[d])
                return null;

        int outerSize = 1;
        for (int d = 0; d < axis; d++) outerSize = checked(outerSize * inShape[d]);
        int innerSize = 1;
        for (int d = axis + 1; d < inShape.Length; d++) innerSize = checked(innerSize * inShape[d]);
        int destinationAxis = inShape[axis];
        int sourceAxis = source._shape[axis];
        int total = checked(outerSize * destinationAxis * innerSize);
        if (total == 0)
            return new Tensor<T>((int[])inShape.Clone());

        var contiguousIndices = indices.IsContiguous ? indices : indices.Contiguous();
        if (!HasResidentIndexStorage(contiguousIndices))
        {
            using var indexDataLease = contiguousIndices.LeaseReadMemory();
            var indexData = ReadOnlyKernelArray.Of(indexDataLease.Memory);
            for (int i = 0; i < contiguousIndices.Length; i++)
                if ((uint)indexData[i] >= (uint)destinationAxis)
                    throw new ArgumentOutOfRangeException(nameof(indices),
                        $"indices[{i}]={indexData[i]} is out of range for axis length {destinationAxis}.");
        }

        using var sourceBuffer = GetOrAllocateBuffer(backend, source);
        using var indexBuffer = GetOrAllocateInt32IndexBuffer(backend, contiguousIndices, originalIndices: indices, upperBound: destinationAxis);
        if (outerSize == 1)
        {
            return DispatchDeferredGpuOp<T>(backend, total, (int[])inShape.Clone(), output =>
                indexBackend.ScatterAddRows(
                    sourceBuffer.Buffer, indexBuffer.Buffer, output,
                    sourceAxis, innerSize, destinationAxis),
                fullyWritten: true);
        }

        var zeroDestination = AllocateFullyWrittenOutputBuffer(backend, total);
        try
        {
            backend.Fill(zeroDestination.Buffer, 0f, total);
            return DispatchDeferredGpuOp<T>(backend, total, (int[])inShape.Clone(), output =>
                indexBackend.IndexAdd(
                    zeroDestination.Buffer, indexBuffer.Buffer, sourceBuffer.Buffer, output,
                    outerSize, sourceAxis, destinationAxis, innerSize),
                fullyWritten: true);
        }
        finally
        {
            zeroDestination.DisposeAfterQueuedUse(backend);
        }
    }

    // ----- Category F: repeat -----

    /// <inheritdoc/>
    public override Tensor<T> TensorRepeatInterleave<T>(Tensor<T> tensor, int repeats, int dim)
    {
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (repeats < 1) throw new ArgumentOutOfRangeException(nameof(repeats), "repeats must be >= 1");
        int rank = tensor.Rank;
        if (dim < 0) dim += rank;

        if (dim < 0 || dim >= rank)
            return base.TensorRepeatInterleave(tensor, repeats, dim);

        if (TryRepeatAxisOnDevice(tensor, repeats, dim) is { } output)
        {
            Autodiff.DifferentiableOps.RecordUnary("TensorRepeatInterleave", output, tensor,
                Autodiff.BackwardFunctions<T>.RepeatInterleaveBackward, new object[] { repeats, dim });
            return output;
        }
        return base.TensorRepeatInterleave(tensor, repeats, dim);
    }

    // ----- Category E: cosine similarity (last-axis reduction) -----

    /// <inheritdoc/>
    public override Tensor<T> TensorCosineSimilarity<T>(Tensor<T> x1, Tensor<T> x2, int dim = -1, double eps = 1e-8)
    {
        using var __gpuOp = EnterGpuOp();
        if (x1 is null) throw new ArgumentNullException(nameof(x1));
        if (x2 is null) throw new ArgumentNullException(nameof(x2));
        int rank = x1.Rank;
        if (dim < 0) dim += rank;

        // The cross-backend composition reduces the last axis. Middle-axis reductions and invalid
        // shapes defer to the base implementation, which owns their validation contract.
        if (dim != rank - 1 || dim < 0 || x2.Rank != rank || x1.Length != x2.Length
            || !ShapesEqual(x1._shape, x2._shape)
            || typeof(T) != typeof(float) || !x1.IsContiguous || !x2.IsContiguous
            || !TryGetBackend(out var backend))
            return base.TensorCosineSimilarity(x1, x2, dim, eps);

        try
        {
            int axisLen = x1._shape[dim];
            int batchSize = x1.Length / axisLen;
            var outShape = new int[rank - 1];
            for (int i = 0; i < rank - 1; i++) outShape[i] = x1._shape[i];

            using var a = GetOrAllocateBuffer(backend, x1);
            using var b = GetOrAllocateBuffer(backend, x2);
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var productLease = AllocateTransientScratch(backend, x1.Length);
            var product = productLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var squareALease = AllocateTransientScratch(backend, x1.Length);
            var squareA = squareALease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var squareBLease = AllocateTransientScratch(backend, x1.Length);
            var squareB = squareBLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var dotLease = AllocateTransientScratch(backend, batchSize);
            var dot = dotLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var sumSquareALease = AllocateTransientScratch(backend, batchSize);
            var sumSquareA = sumSquareALease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var sumSquareBLease = AllocateTransientScratch(backend, batchSize);
            var sumSquareB = sumSquareBLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var normALease = AllocateTransientScratch(backend, batchSize);
            var normA = normALease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var normBLease = AllocateTransientScratch(backend, batchSize);
            var normB = normBLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var clampedALease = AllocateTransientScratch(backend, batchSize);
            var clampedA = clampedALease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var clampedBLease = AllocateTransientScratch(backend, batchSize);
            var clampedB = clampedBLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var denominatorLease = AllocateTransientScratch(backend, batchSize);
            var denominator = denominatorLease.Buffer;

            var cosRes = DispatchDeferredGpuOp<T>(backend, batchSize, outShape, output =>
            {
                backend.Multiply(a.Buffer, b.Buffer, product, x1.Length);
                backend.Multiply(a.Buffer, a.Buffer, squareA, x1.Length);
                backend.Multiply(b.Buffer, b.Buffer, squareB, x1.Length);
                backend.SumAxis(product, dot, batchSize, axisLen);
                backend.SumAxis(squareA, sumSquareA, batchSize, axisLen);
                backend.SumAxis(squareB, sumSquareB, batchSize, axisLen);
                backend.Sqrt(sumSquareA, normA, batchSize);
                backend.Sqrt(sumSquareB, normB, batchSize);
                backend.Clamp(normA, clampedA, (float)eps, float.PositiveInfinity, batchSize);
                backend.Clamp(normB, clampedB, (float)eps, float.PositiveInfinity, batchSize);
                backend.Multiply(clampedA, clampedB, denominator, batchSize);
                backend.Divide(dot, denominator, output, batchSize);
            });
            // Uses the DIM-AWARE backward, matching CpuEngine — CosineSimilarityBackward belongs to
            // TensorCosineSimilarityLoss (a whole-tensor scalar loss) and would be wrong here.
            DifferentiableOps.RecordBinary("TensorCosineSimilarity", cosRes, x1, x2,
                BackwardFunctions<T>.CosineSimilarityDimBackward,
                savedState: new object[] { dim < 0 ? dim + x1.Rank : dim, eps });
            return cosRes;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorCosineSimilarity", capabilityGap); return base.TensorCosineSimilarity(x1, x2, dim, eps); }
    }

    private static bool ShapesEqual(int[] a, int[] b)
    {
        if (a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++) if (a[i] != b[i]) return false;
        return true;
    }

    Tensor<T> IEngine.TensorCosineSimilarityLoss<T>(Tensor<T> a, Tensor<T> b)
    {
        using var __gpuOp = EnterGpuOp();
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || !a.IsContiguous || !b.IsContiguous || a.Length != b.Length
            || !ShapesEqual(a._shape, b._shape) || !TryGetBackend(out var backend))
            return base.TensorCosineSimilarityLoss(a, b);

        try
        {
            using var inputA = GetOrAllocateBuffer(backend, a);
            using var inputB = GetOrAllocateBuffer(backend, b);
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var productLease = AllocateTransientScratch(backend, a.Length);
            var product = productLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var squareALease = AllocateTransientScratch(backend, a.Length);
            var squareA = squareALease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var squareBLease = AllocateTransientScratch(backend, a.Length);
            var squareB = squareBLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var dotLease = AllocateTransientScratch(backend, 1);
            var dot = dotLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var sumSquareALease = AllocateTransientScratch(backend, 1);
            var sumSquareA = sumSquareALease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var sumSquareBLease = AllocateTransientScratch(backend, 1);
            var sumSquareB = sumSquareBLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var normALease = AllocateTransientScratch(backend, 1);
            var normA = normALease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var normBLease = AllocateTransientScratch(backend, 1);
            var normB = normBLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var normProductLease = AllocateTransientScratch(backend, 1);
            var normProduct = normProductLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var denominatorLease = AllocateTransientScratch(backend, 1);
            var denominator = denominatorLease.Buffer;

            return DispatchDeferredGpuOp<T>(backend, 1, new[] { 1 }, output =>
            {
                backend.Multiply(inputA.Buffer, inputB.Buffer, product, a.Length);
                backend.Multiply(inputA.Buffer, inputA.Buffer, squareA, a.Length);
                backend.Multiply(inputB.Buffer, inputB.Buffer, squareB, a.Length);
                backend.SumAxis(product, dot, 1, a.Length);
                backend.SumAxis(squareA, sumSquareA, 1, a.Length);
                backend.SumAxis(squareB, sumSquareB, 1, a.Length);
                backend.Sqrt(sumSquareA, normA, 1);
                backend.Sqrt(sumSquareB, normB, 1);
                backend.Multiply(normA, normB, normProduct, 1);
                backend.AddScalar(normProduct, denominator, 1e-8f, 1);
                backend.Divide(dot, denominator, output, 1);
            });
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("ShapesEqual", capabilityGap); return base.TensorCosineSimilarityLoss(a, b); }
    }

    Tensor<T> IEngine.TensorEmbeddingLookupFromFloatIndices<T>(Tensor<T> embeddings, Tensor<T> floatIndices)
    {
        using var __gpuOp = EnterGpuOp();
        if (embeddings is null) throw new ArgumentNullException(nameof(embeddings));
        if (floatIndices is null) throw new ArgumentNullException(nameof(floatIndices));
        // No bail on a plain tape: the device result records the same backward as the CPU path. Under a tape the
        // base converted the ids to ints and ran the CPU lookup -- downloading the whole [V, E] table every
        // training step (and without a tape this path issued one copy launch per id). Graph traces and anomaly
        // mode keep the base path; the traced node replays onto this one.
        // CUDA gathers straight from the float ids; every other backend converts them to int32 on the device and
        // selects rows (IResidentIndexBackend).
        if (Compilation.GraphMode.IsActive || Autodiff.AnomalyModeScope.IsActive || typeof(T) != typeof(float)
            || embeddings.Rank != 2 || !TryGetBackend(out var backend))
            return base.TensorEmbeddingLookupFromFloatIndices(embeddings, floatIndices);
        var cuda = backend as IFusedIndexKernels;
        bool fusedFloatIds = cuda is not null && cuda.HasFloatIdEmbeddingKernels;
        var indexBackend = backend as IResidentIndexBackend;
        if (!fusedFloatIds && indexBackend is null)
            return base.TensorEmbeddingLookupFromFloatIndices(embeddings, floatIndices);

        int vocabSize = embeddings._shape[0];
        int embeddingDim = embeddings._shape[1];
        int numIndices = floatIndices.Length;
        var ids = floatIndices.IsContiguous ? floatIndices : floatIndices.Contiguous();
        ValidateHostFloatIds(ids, vocabSize);
        try
        {
            var outputShape = new int[floatIndices.Rank + 1];
            for (int i = 0; i < floatIndices.Rank; i++) outputShape[i] = floatIndices._shape[i];
            outputShape[floatIndices.Rank] = embeddingDim;

            using var table = GetOrAllocateBuffer(backend, embeddings.IsContiguous ? embeddings : embeddings.Contiguous());
            using var idBuffer = GetOrAllocateBuffer(backend, ids);
            // Released after the queued kernels (DisposeAfterQueuedUse), not when this method returns.
            var ids32 = fusedFloatIds ? null : new DeviceFloatIds(backend, numIndices);
            Tensor<T> output;
            try
            {
                var rowOnes = fusedFloatIds ? null : GetCachedOnesBuffer(backend, embeddingDim);   // engine-owned
                if (!fusedFloatIds && rowOnes is null) return base.TensorEmbeddingLookupFromFloatIndices(embeddings, floatIndices);
                output = DispatchDeferredGpuOp<T>(backend, checked(numIndices * embeddingDim), outputShape, result =>
                {
                    if (fusedFloatIds && cuda is not null)
                    {
                        cuda.EmbeddingFromFloatIds(idBuffer.Buffer, table.Buffer, result, numIndices, embeddingDim, vocabSize);
                        return;
                    }
                    // Read each id as the CPU does (round half to even, NaN ignored), select rows through ids clamped into
                    // the table, then zero the rows whose id was outside it. The clamp is kept now that every
                    // resident_index_select bounds its own index: it is what makes this result independent of the
                    // backend's policy, and HipBackend.IndexSelect resolves a kernel its sources do not define.
                    ids32!.Normalize(idBuffer.Buffer);
                    ids32.ClampAndMarkInvalid(vocabSize);
                    indexBackend!.ConvertIndicesToInt32(ids32.Clamped, ids32.Int32, numIndices);
                    indexBackend.IndexSelect(table.Buffer, ids32.Int32, result,
                        outerSize: 1, sourceAxis: vocabSize, indexAxis: numIndices, innerSize: embeddingDim);
                    ids32.ZeroInvalidRows(result, rowOnes!, embeddingDim);
                });
            }
            finally
            {
                ids32?.DisposeAfterQueuedUse();
            }
            Autodiff.DifferentiableOps.RecordUnary("TensorEmbeddingLookupFromFloatIndices", output, embeddings,
                Autodiff.BackwardFunctions<T>.TensorEmbeddingLookupFromFloatIndicesBackward,
                new object[] { floatIndices, vocabSize, embeddingDim });
            return output;
        }
        catch (Exception ex)
        {
            if (ThrowOnGpuKernelFallback) throw;
            GpuLaunchProbe.OnFallback("TensorEmbeddingLookupFromFloatIndices", ex);
            return base.TensorEmbeddingLookupFromFloatIndices(embeddings, floatIndices);
        }
    }

    /// <summary>
    /// Dense [V, E] gradient of a float-id embedding lookup, scattered on the device (no id conversion, no
    /// download of the upstream gradient). Bit-deterministic mode (the default) sums each id's positions in a fixed
    /// order; otherwise an atomicAdd scatter. Null when the device path does not apply; the caller then takes the
    /// host path.
    /// </summary>
    internal Tensor<T>? TryEmbeddingBackwardFromFloatIds<T>(Tensor<T> gradOutput, Tensor<T> floatIndices, int vocabSize, int embeddingDim)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || !TryGetBackend(out var backend))
            return null;
        int numIndices = floatIndices.Length;
        if (gradOutput.Length != (long)numIndices * embeddingDim) return null;
        if (backend is not IFusedIndexKernels cuda || !cuda.HasFloatIdEmbeddingKernels)
            return backend is IResidentIndexBackend indexBackend
                ? EmbeddingBackwardFromFloatIdsByIndexAdd(backend, indexBackend, gradOutput, floatIndices, vocabSize, embeddingDim)
                : null;
        try
        {
            var ids = floatIndices.IsContiguous ? floatIndices : floatIndices.Contiguous();
            using var gradBuffer = GetOrAllocateBuffer(backend, gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous());
            using var idBuffer = GetOrAllocateBuffer(backend, ids);
            bool deterministic = global::AiDotNet.Tensors.Engines.DirectGpu.GpuDeterminism.IsActive;
            var links = deterministic ? backend.AllocateIntBuffer(FloatIdEmbeddingLinks.Length(numIndices)) : null;
            try
            {
                return DispatchDeferredGpuOp<T>(backend, checked(vocabSize * embeddingDim), new[] { vocabSize, embeddingDim }, result =>
                {
                    backend.Fill(result, 0f, vocabSize * embeddingDim);
                    if (links is not null)
                        cuda.EmbeddingBackwardFromFloatIdsDeterministic(gradBuffer.Buffer, idBuffer.Buffer, links, result, numIndices, embeddingDim, vocabSize);
                    else
                        cuda.EmbeddingBackwardFromFloatIds(gradBuffer.Buffer, idBuffer.Buffer, result, numIndices, embeddingDim, vocabSize);
                }, fullyWritten: true);
            }
            finally
            {
                if (links is not null) DisposeBufferAfterQueuedUse(backend, links);
            }
        }
        catch (Exception ex)
        {
            if (ThrowOnGpuKernelFallback) throw;
            GpuLaunchProbe.OnFallback("TryEmbeddingBackwardFromFloatIds", ex);
            return null;
        }
    }

    /// <summary>
    /// Float ids (token ids, class labels) on the device, read the way the CPU reads them (CpuEngine.ClassIndexOf):
    /// rounded half to even, NaN treated as no id (-1). Built from primitives every backend has, for the backends
    /// without CUDA's fused float-id kernels. Owns its scratch buffers.
    /// </summary>
    private sealed class DeviceFloatIds : IDisposable
    {
        private readonly IDirectGpuBackend _backend;
        private readonly int _count;
        private readonly OwnedBuffer _normalized, _mask, _clamped, _invalid;
        private readonly IGpuBuffer _int32;
        private int _rowWidth;

        internal DeviceFloatIds(IDirectGpuBackend backend, int count)
        {
            _backend = backend;
            _count = count;
            // Five allocations in a row: if a later one throws (device OOM), the ones already made would never reach
            // Dispose, because the caller's `using` never receives an object, and both callers catch and fall back. Under
            // memory pressure that leaked up to four count-sized buffers per call. Release the partial set, then rethrow.
            try
            {
                _normalized = AllocateOutputBuffer(backend, count);
                _mask = AllocateOutputBuffer(backend, count);
                _clamped = AllocateOutputBuffer(backend, count);
                _invalid = AllocateOutputBuffer(backend, count);
                _int32 = backend.AllocateIntBuffer(count);
            }
            catch
            {
                _normalized.Dispose();
                _mask.Dispose();
                _clamped.Dispose();
                _invalid.Dispose();
                throw;
            }
        }

        private OwnedBuffer _rows;
        private bool _hasRows;

        internal IGpuBuffer Normalized => _normalized.Buffer;
        internal IGpuBuffer Clamped => _clamped.Buffer;
        internal IGpuBuffer Int32 => _int32;

        /// <summary>Normalized = round-half-even(ids), with NaN ids set to -1.</summary>
        internal void Normalize(IGpuBuffer ids)
        {
            _backend.Round(ids, _normalized.Buffer, _count);
            _backend.ClassifyFloat(ids, _mask.Buffer, (int)FloatClassification.IsNaN, _count);
            _backend.MaskedFillKernel(_normalized.Buffer, _mask.Buffer, _normalized.Buffer, NoId, _count);
        }

        /// <summary>Clamped = the normalized ids clipped into [0, size); invalid = 1 where that changed the id.</summary>
        internal void ClampAndMarkInvalid(int size)
        {
            _backend.ClipKernel(_normalized.Buffer, _clamped.Buffer, 0f, size - 1, _count);
            _backend.Equal(_normalized.Buffer, _clamped.Buffer, _invalid.Buffer, _count);   // 1 where valid
            _backend.Scale(_invalid.Buffer, _invalid.Buffer, -1f, _count);
            _backend.AddScalar(_invalid.Buffer, _invalid.Buffer, 1f, _count);               // 1 where invalid
        }

        /// <summary>Sets to zero every row of <paramref name="rows"/> ([count, width]) whose id was invalid.</summary>
        internal void ZeroInvalidRows(IGpuBuffer rows, IGpuBuffer onesOfWidth, int width)
        {
            if (!_hasRows || _rowWidth != width)
            {
                if (_hasRows) _rows.Dispose();
                _rows = AllocateOutputBuffer(_backend, checked(_count * width));
                _hasRows = true;
                _rowWidth = width;
            }
            _backend.OuterProduct(_invalid.Buffer, onesOfWidth, _rows.Buffer, _count, width);
            _backend.MaskedFillKernel(rows, _rows.Buffer, rows, 0f, _count * width);
        }

        public void Dispose()
        {
            _normalized.Dispose();
            _mask.Dispose();
            _clamped.Dispose();
            _invalid.Dispose();
            _int32.Dispose();
            if (_hasRows) _rows.Dispose();
        }

        /// <summary>
        /// Releases every scratch buffer only after work already queued on the backend can no longer read it, for a
        /// caller that returns while the kernels using these buffers are still queued.
        /// </summary>
        internal void DisposeAfterQueuedUse()
        {
            _normalized.DisposeAfterQueuedUse(_backend);
            _mask.DisposeAfterQueuedUse(_backend);
            _clamped.DisposeAfterQueuedUse(_backend);
            _invalid.DisposeAfterQueuedUse(_backend);
            DisposeBufferAfterQueuedUse(_backend, _int32);
            if (_hasRows) _rows.DisposeAfterQueuedUse(_backend);
        }

        private const float NoId = -1f;
    }

    /// <summary>
    /// The float-id embedding gradient on a backend without CUDA's float-id kernels: the ids are converted to int32 on
    /// the device and the upstream rows are index-added into a zeroed [V, E] table gradient.
    /// </summary>
    private Tensor<T>? EmbeddingBackwardFromFloatIdsByIndexAdd<T>(IDirectGpuBackend backend, IResidentIndexBackend indexBackend,
        Tensor<T> gradOutput, Tensor<T> floatIndices, int vocabSize, int embeddingDim)
    {
        int numIndices = floatIndices.Length;
        try
        {
            var ids = floatIndices.IsContiguous ? floatIndices : floatIndices.Contiguous();
            using var gradBuffer = GetOrAllocateBuffer(backend, gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous());
            using var idBuffer = GetOrAllocateBuffer(backend, ids);
            // Released after the queued kernels (DisposeAfterQueuedUse), not when this method returns.
            var ids32 = new DeviceFloatIds(backend, numIndices);
            try
            {
                return DispatchDeferredGpuOp<T>(backend, checked(vocabSize * embeddingDim), new[] { vocabSize, embeddingDim }, result =>
                {
                    backend.Fill(result, 0f, vocabSize * embeddingDim);
                    // resident_index_add gathers per destination row, so an id outside the table (-1 for NaN) matches none.
                    ids32.Normalize(idBuffer.Buffer);
                    indexBackend.ConvertIndicesToInt32(ids32.Normalized, ids32.Int32, numIndices);
                    indexBackend.IndexAdd(result, ids32.Int32, gradBuffer.Buffer, result,
                        outerSize: 1, sourceAxis: numIndices, destinationAxis: vocabSize, innerSize: embeddingDim);
                });
            }
            finally
            {
                ids32.DisposeAfterQueuedUse();
            }
        }
        catch (Exception ex)
        {
            if (ThrowOnGpuKernelFallback) throw;
            GpuLaunchProbe.OnFallback("EmbeddingBackwardFromFloatIdsByIndexAdd", ex);
            return null;
        }
    }

    /// <summary>
    /// Range-checks ids that live on the host (the usual case: a data batch), matching the CPU path's error. Ids
    /// that are only on the device are not read back for this; the kernel gathers zeros for an out-of-range id.
    /// </summary>
    private static void ValidateHostFloatIds<T>(Tensor<T> ids, int vocabSize)
    {
        if (ids.HasPendingGpuData || ids.IsGpuResident) return;
        var values = (float[])(object)ReadOnlyKernelArray.Of(ids.ReadRealized());
        for (int i = 0; i < ids.Length; i++)
        {
            double rounded = Math.Round((double)values[i]);
            if (!(rounded >= 0 && rounded < vocabSize))
                throw new ArgumentOutOfRangeException("floatIndices",
                    $"Index {values[i]} at position {i} out of bounds for vocab {vocabSize}.");
        }
    }

    Tensor<T> IEngine.PairwiseDistanceSquared<T>(Tensor<T> x, Tensor<T> y)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || x.Rank != 2 || y.Rank != 2
            || x._shape[1] != y._shape[1] || !x.IsContiguous || !y.IsContiguous
            || !TryGetBackend(out var backend))
            return base.PairwiseDistanceSquared(x, y);

        try
        {
            int rowsX = x._shape[0];
            int rowsY = y._shape[0];
            int features = x._shape[1];
            int outputLength = checked(rowsX * rowsY);
            using var inputX = GetOrAllocateBuffer(backend, x);
            using var inputY = GetOrAllocateBuffer(backend, y);
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var squareXLease = AllocateTransientScratch(backend, x.Length);
            var squareX = squareXLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var squareYLease = AllocateTransientScratch(backend, y.Length);
            var squareY = squareYLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var normXLease = AllocateTransientScratch(backend, rowsX);
            var normX = normXLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var normYLease = AllocateTransientScratch(backend, rowsY);
            var normY = normYLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var onesXLease = AllocateTransientScratch(backend, rowsX);
            var onesX = onesXLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var onesYLease = AllocateTransientScratch(backend, rowsY);
            var onesY = onesYLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var expandedXLease = AllocateTransientScratch(backend, outputLength);
            var expandedX = expandedXLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var expandedYLease = AllocateTransientScratch(backend, outputLength);
            var expandedY = expandedYLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var normSumLease = AllocateTransientScratch(backend, outputLength);
            var normSum = normSumLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var dotLease = AllocateTransientScratch(backend, outputLength);
            var dot = dotLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var twiceDotLease = AllocateTransientScratch(backend, outputLength);
            var twiceDot = twiceDotLease.Buffer;

            var distances = DispatchDeferredGpuOp<T>(backend, outputLength, new[] { rowsX, rowsY }, output =>
            {
                backend.Multiply(inputX.Buffer, inputX.Buffer, squareX, x.Length);
                backend.Multiply(inputY.Buffer, inputY.Buffer, squareY, y.Length);
                backend.SumAxis(squareX, normX, rowsX, features);
                backend.SumAxis(squareY, normY, rowsY, features);
                backend.Fill(onesX, 1f, rowsX);
                backend.Fill(onesY, 1f, rowsY);
                backend.OuterProduct(normX, onesY, expandedX, rowsX, rowsY);
                backend.OuterProduct(onesX, normY, expandedY, rowsX, rowsY);
                backend.Add(expandedX, expandedY, normSum, outputLength);
                backend.MatMulTransposed(inputX.Buffer, inputY.Buffer, dot, rowsX, rowsY, features);
                backend.Scale(dot, twiceDot, 2f, outputLength);
                backend.Subtract(normSum, twiceDot, output, outputLength);
            });
            // The same node CpuEngine records (its backward is built from engine ops, which run on this engine).
            Autodiff.DifferentiableOps.RecordBinary("PairwiseDistanceSquared", distances, x, y,
                Autodiff.BackwardFunctions<T>.PairwiseDistanceSquaredTwoSetBackward);
            return distances;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("ValidateHostFloatIds", capabilityGap); return base.PairwiseDistanceSquared(x, y); }
    }

    Tensor<T> IEngine.ReduceMaxBackward<T>(Tensor<T> gradOutput, int[] maxIndices, int[] inputShape)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || !gradOutput.IsContiguous
            || !TryGetBackend(out var backend))
            return base.ReduceMaxBackward(gradOutput, maxIndices, inputShape);

        try
        {
            int inputSize = 1;
            for (int i = 0; i < inputShape.Length; i++) inputSize = checked(inputSize * inputShape[i]);
            if (gradOutput.Length < maxIndices.Length)
                return base.ReduceMaxBackward(gradOutput, maxIndices, inputShape);

            // An index outside the input contributes nothing (the CPU path skips it too); the scatter kernel does not
            // bounds-check, so such a call stays on the CPU path.
            for (int i = 0; i < maxIndices.Length; i++)
                if ((uint)maxIndices[i] >= (uint)inputSize)
                    return base.ReduceMaxBackward(gradOutput, maxIndices, inputShape);

            // One scatter-add launch: output[maxIndices[i]] += gradOutput[i]. This was four one-element launches per
            // index, which for Informer's ProbSparse attention (tens of thousands of indices per call) held a single
            // training step for minutes (AiDotNet#1804).
            using var gradient = GetOrAllocateBuffer(backend, gradOutput);
            using var indices = backend.AllocateIntBuffer(maxIndices);
            return DispatchDeferredGpuOp<T>(backend, inputSize, (int[])inputShape.Clone(), output =>
            {
                backend.Fill(output, 0f, inputSize);
                if (maxIndices.Length > 0)
                    backend.ScatterAdd(gradient.Buffer, indices, output, maxIndices.Length, inputSize);
            });
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("ValidateHostFloatIds", capabilityGap); return base.ReduceMaxBackward(gradOutput, maxIndices, inputShape); }
    }

    Tensor<T> IEngine.ReduceLogVarianceBackward<T>(
        Tensor<T> gradOutput, Tensor<T> input, Tensor<T> mean, Tensor<T> variance, int[] axes)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || !gradOutput.IsContiguous || !input.IsContiguous
            || !mean.IsContiguous || !variance.IsContiguous || gradOutput.Length != 1
            || mean.Length != 1 || variance.Length != 1
            || !TryGetBackend(out var backend))
            return base.ReduceLogVarianceBackward(gradOutput, input, mean, variance, axes);

        try
        {
            var reduced = new bool[input.Rank];
            for (int i = 0; i < axes.Length; i++)
            {
                int axis = axes[i] < 0 ? axes[i] + input.Rank : axes[i];
                if (axis < 0 || axis >= input.Rank || reduced[axis])
                    return base.ReduceLogVarianceBackward(gradOutput, input, mean, variance, axes);
                reduced[axis] = true;
            }
            for (int i = 0; i < reduced.Length; i++)
                if (!reduced[i])
                    return base.ReduceLogVarianceBackward(gradOutput, input, mean, variance, axes);

            using var gradient = GetOrAllocateBuffer(backend, gradOutput);
            using var inputBuffer = GetOrAllocateBuffer(backend, input);
            using var meanBuffer = GetOrAllocateBuffer(backend, mean);
            using var varianceBuffer = GetOrAllocateBuffer(backend, variance);
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var differencesLease = AllocateTransientScratch(backend, input.Length);
            var differences = differencesLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var safeVarianceLease = AllocateTransientScratch(backend, 1);
            var safeVariance = safeVarianceLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var scaleLease = AllocateTransientScratch(backend, 1);
            var scale = scaleLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var gradientScaleLease = AllocateTransientScratch(backend, 1);
            var gradientScale = gradientScaleLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var scaledDifferencesLease = AllocateTransientScratch(backend, input.Length);
            var scaledDifferences = scaledDifferencesLease.Buffer;
            backend.Fill(scale, 2f / input.Length, 1);

            return DispatchDeferredGpuOp<T>(backend, input.Length,
                (int[])input._shape.Clone(), output =>
                {
                    backend.BroadcastSubLast(inputBuffer.Buffer, meanBuffer.Buffer,
                        differences, input.Length, 1);
                    backend.Clamp(varianceBuffer.Buffer, safeVariance,
                        1e-8f, float.PositiveInfinity, 1);
                    backend.Divide(scale, safeVariance, gradientScale, 1);
                    backend.BroadcastMulLast(differences, gradientScale,
                        scaledDifferences, input.Length, 1);
                    backend.BroadcastMulLast(scaledDifferences, gradient.Buffer,
                        output, input.Length, 1);
                });
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("ValidateHostFloatIds", capabilityGap); return base.ReduceLogVarianceBackward(gradOutput, input, mean, variance, axes); }
    }

    Tensor<T> IEngine.ReduceVarianceBackward<T>(
        Tensor<T> gradOutput, Tensor<T> input, Tensor<T> mean, int[] axes)
    {
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || input.Rank != 2 || axes.Length != 1)
            return base.ReduceVarianceBackward(gradOutput, input, mean, axes);

        int axis = axes[0] < 0 ? input.Rank + axes[0] : axes[0];
        if (axis != 1 || mean.Length != input.Shape._dims[0]
            || gradOutput.Length != input.Shape._dims[0])
            return base.ReduceVarianceBackward(gradOutput, input, mean, axes);

        var broadcastShape = new[] { input.Shape._dims[0], 1 };
        var expandedMean = mean.Reshape(broadcastShape);
        var expandedGradient = gradOutput.Reshape(broadcastShape);
        var numOps = MathHelper.GetNumericOperations<T>();
        var scale = numOps.FromDouble(2.0 / input.Shape._dims[1]);
        var centered = TensorBroadcastSubtract(input, expandedMean);
        var scaled = TensorMultiplyScalar(centered, scale);
        return TensorBroadcastMultiply(scaled, expandedGradient);
    }

    Tensor<T> IEngine.GroupNormBackward<T>(
        Tensor<T> gradOutput, Tensor<T> input, int numGroups, Tensor<T> gamma,
        Tensor<T> mean, Tensor<T> variance, double epsilon,
        out Tensor<T> gradGamma, out Tensor<T> gradBeta)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || IsTapeActive<T>() || Compilation.GraphMode.IsActive
            || input.Rank < 2 || numGroups <= 0 || input.Shape._dims[1] % numGroups != 0
            || gradOutput.Length != input.Length || gamma.Length != input.Shape._dims[1]
            || mean.Length != input.Shape._dims[0] * numGroups
            || variance.Length != input.Shape._dims[0] * numGroups
            || !input.IsContiguous || !gradOutput.IsContiguous || !gamma.IsContiguous
            || !mean.IsContiguous || !variance.IsContiguous || !TryGetBackend(out var backend))
        {
            return base.GroupNormBackward(gradOutput, input, numGroups, gamma, mean, variance,
                epsilon, out gradGamma, out gradBeta);
        }

        int batch = input.Shape._dims[0];
        int channels = input.Shape._dims[1];
        int spatial = input.Length / (batch * channels);
        int groupSize = (channels / numGroups) * spatial;
        int groupCount = batch * numGroups;
        try
        {
            using var gradient = GetOrAllocateBuffer(backend, gradOutput);
            using var inputBuffer = GetOrAllocateBuffer(backend, input);
            using var gammaBuffer = GetOrAllocateBuffer(backend, gamma);
            using var meanBuffer = GetOrAllocateBuffer(backend, mean);
            using var varianceBuffer = GetOrAllocateBuffer(backend, variance);
            // #890 phase 4a: the declared program at ANY shape, before the shape-locked unit64 cell and before the
            // ~30 elementwise launches below. It takes rstd, which the declared forward writes, where this contract
            // carries the true variance, so epsilon folds in here over batch*groups values.
            if (backend is IDirectPtxBackend declaredBackend)
            {
                // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
                using var declaredRstdLease = AllocateTransientScratch(backend, groupCount);
                var declaredRstd = declaredRstdLease.Buffer;
                backend.AddScalar(varianceBuffer.Buffer, declaredRstd, (float)epsilon, groupCount);
                backend.Sqrt(declaredRstd, declaredRstd, groupCount);
                backend.Reciprocal(declaredRstd, declaredRstd, groupCount);
                using var declaredGradInput = AllocateOutputBuffer(backend, input.Length);
                using var declaredGradGamma = AllocateOutputBuffer(backend, channels);
                using var declaredGradBeta = AllocateOutputBuffer(backend, channels);
                if (declaredBackend.TryDeclaredGroupNormBackward(
                        gradient.Buffer, inputBuffer.Buffer, gammaBuffer.Buffer, meanBuffer.Buffer, declaredRstd,
                        declaredGradInput.Buffer, declaredGradGamma.Buffer, declaredGradBeta.Buffer,
                        batch, numGroups, channels, spatial))
                {
                    gradGamma = DeferTensorResult<T>(
                        backend, declaredGradGamma.Buffer, channels, gamma.Shape.ToArray());
                    declaredGradGamma.RelinquishOwnership();
                    gradBeta = DeferTensorResult<T>(
                        backend, declaredGradBeta.Buffer, channels, gamma.Shape.ToArray());
                    declaredGradBeta.RelinquishOwnership();
                    var declaredInput = DeferTensorResult<T>(
                        backend, declaredGradInput.Buffer, input.Length, input.Shape.ToArray());
                    declaredGradInput.RelinquishOwnership();
                    return declaredInput;
                }
            }
            if (backend is IDirectPtxBackend cudaBackend &&
                batch == Engines.DirectGpu.CUDA.Ptx.PtxChannelNormalizationD64Kernel.GroupNormBatch &&
                numGroups == Engines.DirectGpu.CUDA.Ptx.PtxChannelNormalizationD64Kernel.GroupNormGroups &&
                channels == Engines.DirectGpu.CUDA.Ptx.PtxChannelNormalizationD64Kernel.GroupNormChannels &&
                spatial == Engines.DirectGpu.CUDA.Ptx.PtxChannelNormalizationD64Kernel.GroupNormSpatial)
            {
                using var directGradInput = AllocateOutputBuffer(backend, input.Length);
                using var directGradGamma = AllocateOutputBuffer(backend, channels);
                using var directGradBeta = AllocateOutputBuffer(backend, channels);
                if (cudaBackend.TryDirectPtxGroupNormBackwardUnit64(
                        gradient.Buffer, inputBuffer.Buffer, gammaBuffer.Buffer,
                        meanBuffer.Buffer, varianceBuffer.Buffer,
                        directGradInput.Buffer, directGradGamma.Buffer, directGradBeta.Buffer,
                        batch, numGroups, channels, spatial, (float)epsilon))
                {
                    gradGamma = DeferTensorResult<T>(
                        backend, directGradGamma.Buffer, channels, gamma.Shape.ToArray());
                    directGradGamma.RelinquishOwnership();
                    gradBeta = DeferTensorResult<T>(
                        backend, directGradBeta.Buffer, channels, gamma.Shape.ToArray());
                    directGradBeta.RelinquishOwnership();
                    var directInput = DeferTensorResult<T>(
                        backend, directGradInput.Buffer, input.Length, input.Shape.ToArray());
                    directGradInput.RelinquishOwnership();
                    return directInput;
                }
            }
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var onesGroupLease = AllocateTransientScratch(backend, groupSize);
            var onesGroup = onesGroupLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var onesSpatialLease = AllocateTransientScratch(backend, spatial);
            var onesSpatial = onesSpatialLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var onesBatchLease = AllocateTransientScratch(backend, batch);
            var onesBatch = onesBatchLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var meanExpandedLease = AllocateTransientScratch(backend, input.Length);
            var meanExpanded = meanExpandedLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var centeredLease = AllocateTransientScratch(backend, input.Length);
            var centered = centeredLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var safeVarianceLease = AllocateTransientScratch(backend, groupCount);
            var safeVariance = safeVarianceLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var standardDeviationLease = AllocateTransientScratch(backend, groupCount);
            var standardDeviation = standardDeviationLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var inverseStandardDeviationLease = AllocateTransientScratch(backend, groupCount);
            var inverseStandardDeviation = inverseStandardDeviationLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var inverseStandardDeviationExpandedLease = AllocateTransientScratch(backend, input.Length);
            var inverseStandardDeviationExpanded = inverseStandardDeviationExpandedLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var normalizedLease = AllocateTransientScratch(backend, input.Length);
            var normalized = normalizedLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var gammaSpatialLease = AllocateTransientScratch(backend, channels * spatial);
            var gammaSpatial = gammaSpatialLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var gammaExpandedLease = AllocateTransientScratch(backend, input.Length);
            var gammaExpanded = gammaExpandedLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var scaledGradientLease = AllocateTransientScratch(backend, input.Length);
            var scaledGradient = scaledGradientLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var scaledGradientNormLease = AllocateTransientScratch(backend, input.Length);
            var scaledGradientNorm = scaledGradientNormLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var sumGradientLease = AllocateTransientScratch(backend, groupCount);
            var sumGradient = sumGradientLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var sumGradientNormLease = AllocateTransientScratch(backend, groupCount);
            var sumGradientNorm = sumGradientNormLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var sumGradientExpandedLease = AllocateTransientScratch(backend, input.Length);
            var sumGradientExpanded = sumGradientExpandedLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var sumGradientNormExpandedLease = AllocateTransientScratch(backend, input.Length);
            var sumGradientNormExpanded = sumGradientNormExpandedLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var groupScaledGradientLease = AllocateTransientScratch(backend, input.Length);
            var groupScaledGradient = groupScaledGradientLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var firstDifferenceLease = AllocateTransientScratch(backend, input.Length);
            var firstDifference = firstDifferenceLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var normalizedProjectionLease = AllocateTransientScratch(backend, input.Length);
            var normalizedProjection = normalizedProjectionLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var groupDifferenceLease = AllocateTransientScratch(backend, input.Length);
            var groupDifference = groupDifferenceLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var inputScaleLease = AllocateTransientScratch(backend, input.Length);
            var inputScale = inputScaleLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var gammaProductsLease = AllocateTransientScratch(backend, input.Length);
            var gammaProducts = gammaProductsLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var gammaProductsPermutedLease = AllocateTransientScratch(backend, input.Length);
            var gammaProductsPermuted = gammaProductsPermutedLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var gradientPermutedLease = AllocateTransientScratch(backend, input.Length);
            var gradientPermuted = gradientPermutedLease.Buffer;
            using var gradInputBuffer = AllocateOutputBuffer(backend, input.Length);
            using var gradGammaBuffer = AllocateOutputBuffer(backend, channels);
            using var gradBetaBuffer = AllocateOutputBuffer(backend, channels);

            backend.Fill(onesGroup, 1f, groupSize);
            backend.Fill(onesSpatial, 1f, spatial);
            backend.Fill(onesBatch, 1f, batch);
            backend.OuterProduct(meanBuffer.Buffer, onesGroup, meanExpanded, groupCount, groupSize);
            backend.Subtract(inputBuffer.Buffer, meanExpanded, centered, input.Length);
            backend.AddScalar(varianceBuffer.Buffer, safeVariance, (float)epsilon, groupCount);
            backend.Sqrt(safeVariance, standardDeviation, groupCount);
            backend.Reciprocal(standardDeviation, inverseStandardDeviation, groupCount);
            backend.OuterProduct(inverseStandardDeviation, onesGroup,
                inverseStandardDeviationExpanded, groupCount, groupSize);
            backend.Multiply(centered, inverseStandardDeviationExpanded, normalized, input.Length);

            backend.OuterProduct(gammaBuffer.Buffer, onesSpatial, gammaSpatial, channels, spatial);
            backend.OuterProduct(onesBatch, gammaSpatial, gammaExpanded, batch, channels * spatial);
            backend.Multiply(gradient.Buffer, gammaExpanded, scaledGradient, input.Length);
            backend.Multiply(scaledGradient, normalized, scaledGradientNorm, input.Length);
            backend.SumAxis(scaledGradient, sumGradient, groupCount, groupSize);
            backend.SumAxis(scaledGradientNorm, sumGradientNorm, groupCount, groupSize);
            backend.OuterProduct(sumGradient, onesGroup, sumGradientExpanded, groupCount, groupSize);
            backend.OuterProduct(sumGradientNorm, onesGroup, sumGradientNormExpanded, groupCount, groupSize);
            backend.Scale(scaledGradient, groupScaledGradient, groupSize, input.Length);
            backend.Subtract(groupScaledGradient, sumGradientExpanded, firstDifference, input.Length);
            backend.Multiply(normalized, sumGradientNormExpanded, normalizedProjection, input.Length);
            backend.Subtract(firstDifference, normalizedProjection, groupDifference, input.Length);
            backend.Scale(inverseStandardDeviationExpanded, inputScale, 1f / groupSize, input.Length);
            backend.Multiply(inputScale, groupDifference, gradInputBuffer.Buffer, input.Length);

            backend.Multiply(gradient.Buffer, normalized, gammaProducts, input.Length);
            var collapsedShape = new[] { batch, channels, spatial };
            var channelFirst = new[] { 1, 0, 2 };
            backend.Permute(gammaProducts, gammaProductsPermuted, collapsedShape, channelFirst);
            backend.Permute(gradient.Buffer, gradientPermuted, collapsedShape, channelFirst);
            backend.SumAxis(gammaProductsPermuted, gradGammaBuffer.Buffer, channels, batch * spatial);
            backend.SumAxis(gradientPermuted, gradBetaBuffer.Buffer, channels, batch * spatial);

            gradGamma = DeferTensorResult<T>(backend, gradGammaBuffer.Buffer, channels, gamma.Shape.ToArray());
            gradGammaBuffer.RelinquishOwnership();
            gradBeta = DeferTensorResult<T>(backend, gradBetaBuffer.Buffer, channels, gamma.Shape.ToArray());
            gradBetaBuffer.RelinquishOwnership();
            var gradInput = DeferTensorResult<T>(backend, gradInputBuffer.Buffer, input.Length, input.Shape.ToArray());
            gradInputBuffer.RelinquishOwnership();
            return gradInput;
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.GroupNormBackward(gradOutput, input, numGroups, gamma, mean, variance,
                epsilon, out gradGamma, out gradBeta);
        }
    }

    Tensor<T> IEngine.RBFKernel<T>(Tensor<T> input, Tensor<T> centers, Tensor<T> epsilons)
    {
        using var __gpuOp = EnterGpuOp();
        // No tape bail: the node is recorded below so the GPU kernel survives training. Matches
        // CpuEngine.RBFKernel — same (input, centers, epsilons) overload, RecordIfActive over all THREE
        // inputs, RBFKernelBackward, saved state { (double)epsilons[0] }.
        //
        // NOTE on that saved state: CpuEngine stores ONLY epsilons[0], so RBFKernelBackward treats the
        // width as shared across every center. If epsilons vary per center the CPU backward is already
        // wrong for centers 1..n — a pre-existing question in the CPU path, not introduced here. This
        // override reproduces the CPU contract exactly rather than silently diverging from it; the
        // gradient test therefore uses UNIFORM epsilons, so it verifies the GPU against a reference that
        // is itself correct.
        if (Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || input.Rank != 2 || centers.Rank != 2 || epsilons.Rank != 1
            || input._shape[1] != centers._shape[1] || centers._shape[0] != epsilons._shape[0]
            || !input.IsContiguous || !centers.IsContiguous || !epsilons.IsContiguous
            || !TryGetBackend(out var backend))
            return base.RBFKernel(input, centers, epsilons);

        try
        {
            int batchSize = input._shape[0];
            int features = input._shape[1];
            int numCenters = centers._shape[0];
            int centerElements = checked(numCenters * features);
            int outputLength = checked(batchSize * numCenters);
            using var inputBuffer = GetOrAllocateBuffer(backend, input);
            using var centerBuffer = GetOrAllocateBuffer(backend, centers);
            using var epsilonBuffer = GetOrAllocateBuffer(backend, epsilons);
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var sampleLease = AllocateTransientScratch(backend, features);
            var sample = sampleLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var differencesLease = AllocateTransientScratch(backend, centerElements);
            var differences = differencesLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var squaresLease = AllocateTransientScratch(backend, centerElements);
            var squares = squaresLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var distancesLease = AllocateTransientScratch(backend, numCenters);
            var distances = distancesLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var weightedLease = AllocateTransientScratch(backend, numCenters);
            var weighted = weightedLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var negatedLease = AllocateTransientScratch(backend, numCenters);
            var negated = negatedLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var rowLease = AllocateTransientScratch(backend, numCenters);
            var row = rowLease.Buffer;

            var rbfResult = DispatchDeferredGpuOp<T>(backend, outputLength,
                new[] { batchSize, numCenters }, output =>
                {
                    for (int batch = 0; batch < batchSize; batch++)
                    {
                        backend.Copy(inputBuffer.Buffer, batch * features, sample, 0, features);
                        backend.BroadcastSubLast(centerBuffer.Buffer, sample, differences,
                            numCenters, features);
                        backend.Multiply(differences, differences, squares, centerElements);
                        backend.SumAxis(squares, distances, numCenters, features);
                        backend.Multiply(distances, epsilonBuffer.Buffer, weighted, numCenters);
                        backend.Scale(weighted, negated, -1f, numCenters);
                        backend.Exp(negated, row, numCenters);
                        backend.Copy(row, 0, output, batch * numCenters, numCenters);
                    }
                });

            // epsilons is a caller-supplied host tensor here, so reading element 0 costs no device sync.
            var rbfSaved = epsilons.Length > 0
                ? new object[] { Convert.ToDouble(epsilons[0]) }
                : Array.Empty<object>();
            DifferentiableOps.RecordIfActive("RBFKernel", rbfResult,
                new[] { input, centers, epsilons }, BackwardFunctions<T>.RBFKernelBackward, rbfSaved);
            return rbfResult;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("ValidateHostFloatIds", capabilityGap); return base.RBFKernel(input, centers, epsilons); }
    }

    (Tensor<T> gradInput, Tensor<T> gradCenters, Tensor<T> gradEpsilons) IEngine.RBFKernelBackward<T>(
        Tensor<T> gradOutput, Tensor<T> input, Tensor<T> centers, Tensor<T> epsilons, Tensor<T> output)
    {
        using var __gpuOp = EnterGpuOp();
        if (gradOutput is null) throw new ArgumentNullException(nameof(gradOutput));
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (centers is null) throw new ArgumentNullException(nameof(centers));
        if (epsilons is null) throw new ArgumentNullException(nameof(epsilons));
        if (output is null) throw new ArgumentNullException(nameof(output));

        if (Compilation.GraphMode.IsActive || typeof(T) != typeof(float) ||
            input.Rank != 2 || centers.Rank != 2 || epsilons.Rank != 1 ||
            gradOutput.Rank != 2 || output.Rank != 2 ||
            input._shape[1] != centers._shape[1] ||
            centers._shape[0] != epsilons._shape[0] ||
            gradOutput._shape[0] != input._shape[0] ||
            gradOutput._shape[1] != centers._shape[0] ||
            output._shape[0] != input._shape[0] ||
            output._shape[1] != centers._shape[0] ||
            !input.IsContiguous || !centers.IsContiguous || !epsilons.IsContiguous ||
            !gradOutput.IsContiguous || !output.IsContiguous ||
            input.Length == 0 || centers.Length == 0 || !TryGetBackend(out var backend))
            return base.RBFKernelBackward(gradOutput, input, centers, epsilons, output);

        try
        {
            int batch = input._shape[0];
            int features = input._shape[1];
            int numCenters = centers._shape[0];
            int pairCount = batch * numCenters;

            using var gradOutputBuffer = GetOrAllocateBuffer(backend, gradOutput);
            using var inputBuffer = GetOrAllocateBuffer(backend, input);
            using var centersBuffer = GetOrAllocateBuffer(backend, centers);
            using var epsilonsBuffer = GetOrAllocateBuffer(backend, epsilons);
            using var outputBuffer = GetOrAllocateBuffer(backend, output);

            // W[b,c] = dL/dK[b,c] * K[b,c]
            using var weightedKernel = AllocateOutputBuffer(backend, pairCount);
            using var epsilonWeighted = AllocateOutputBuffer(backend, pairCount);
            backend.Multiply(
                gradOutputBuffer.Buffer, outputBuffer.Buffer, weightedKernel.Buffer, pairCount);
            backend.BroadcastMultiplyLastAxis(
                weightedKernel.Buffer, epsilonsBuffer.Buffer, epsilonWeighted.Buffer,
                batch, numCenters);

            // dL/dx = -2 * (x * rowSum(E) - E @ centers), E = W * epsilon.
            using var rowSums = AllocateOutputBuffer(backend, batch);
            using var scaledInput = AllocateOutputBuffer(backend, batch * features);
            using var weightedCenters = AllocateOutputBuffer(backend, batch * features);
            using var gradInputBuffer = AllocateOutputBuffer(backend, batch * features);
            backend.SumAxis(epsilonWeighted.Buffer, rowSums.Buffer, batch, numCenters);
            backend.BroadcastMultiplyFirstAxis(
                inputBuffer.Buffer, rowSums.Buffer, scaledInput.Buffer, batch, features);
            backend.Gemm(
                epsilonWeighted.Buffer, centersBuffer.Buffer, weightedCenters.Buffer,
                batch, features, numCenters);
            backend.Subtract(
                scaledInput.Buffer, weightedCenters.Buffer, gradInputBuffer.Buffer,
                batch * features);
            backend.Scale(
                gradInputBuffer.Buffer, gradInputBuffer.Buffer, -2f, batch * features);

            // dL/dc = 2 * (E^T @ x - c * rowSum(E^T)).
            using var epsilonWeightedTranspose = AllocateOutputBuffer(backend, pairCount);
            using var centerSums = AllocateOutputBuffer(backend, numCenters);
            using var weightedInputs = AllocateOutputBuffer(backend, numCenters * features);
            using var scaledCenters = AllocateOutputBuffer(backend, numCenters * features);
            using var gradCentersBuffer = AllocateOutputBuffer(backend, numCenters * features);
            backend.Transpose(
                epsilonWeighted.Buffer, epsilonWeightedTranspose.Buffer, batch, numCenters);
            backend.SumAxis(
                epsilonWeightedTranspose.Buffer, centerSums.Buffer, numCenters, batch);
            backend.Gemm(
                epsilonWeightedTranspose.Buffer, inputBuffer.Buffer, weightedInputs.Buffer,
                numCenters, features, batch);
            backend.BroadcastMultiplyFirstAxis(
                centersBuffer.Buffer, centerSums.Buffer, scaledCenters.Buffer,
                numCenters, features);
            backend.Subtract(
                weightedInputs.Buffer, scaledCenters.Buffer, gradCentersBuffer.Buffer,
                numCenters * features);
            backend.Scale(
                gradCentersBuffer.Buffer, gradCentersBuffer.Buffer, 2f,
                numCenters * features);

            // ||x-c||^2 = ||x||^2 + ||c||^2 - 2*x*c^T, then
            // dL/depsilon[c] = -sum_b W[b,c] * ||x_b-c_c||^2.
            using var inputSquares = AllocateOutputBuffer(backend, batch * features);
            using var centerSquares = AllocateOutputBuffer(backend, numCenters * features);
            using var inputNorms = AllocateOutputBuffer(backend, batch);
            using var centerNorms = AllocateOutputBuffer(backend, numCenters);
            using var centersTranspose = AllocateOutputBuffer(backend, numCenters * features);
            using var distances = AllocateOutputBuffer(backend, pairCount);
            using var tiledInputNorms = AllocateOutputBuffer(backend, pairCount);
            using var epsilonContributions = AllocateOutputBuffer(backend, pairCount);
            using var epsilonContributionsTranspose = AllocateOutputBuffer(backend, pairCount);
            using var gradEpsilonsBuffer = AllocateOutputBuffer(backend, numCenters);
            backend.Multiply(inputBuffer.Buffer, inputBuffer.Buffer, inputSquares.Buffer, batch * features);
            backend.Multiply(
                centersBuffer.Buffer, centersBuffer.Buffer, centerSquares.Buffer,
                numCenters * features);
            backend.SumAxis(inputSquares.Buffer, inputNorms.Buffer, batch, features);
            backend.SumAxis(centerSquares.Buffer, centerNorms.Buffer, numCenters, features);
            backend.Transpose(centersBuffer.Buffer, centersTranspose.Buffer, numCenters, features);
            backend.Gemm(
                inputBuffer.Buffer, centersTranspose.Buffer, distances.Buffer,
                batch, numCenters, features, -2f, 0f);
            backend.TileAxis(
                inputNorms.Buffer, tiledInputNorms.Buffer,
                outerSize: 1, axisSize: batch, innerSize: 1, repeats: numCenters);
            backend.Add(distances.Buffer, tiledInputNorms.Buffer, distances.Buffer, pairCount);
            backend.BroadcastAddLast(
                distances.Buffer, centerNorms.Buffer, distances.Buffer, batch, numCenters);
            backend.Multiply(
                weightedKernel.Buffer, distances.Buffer, epsilonContributions.Buffer, pairCount);
            backend.Transpose(
                epsilonContributions.Buffer, epsilonContributionsTranspose.Buffer,
                batch, numCenters);
            backend.SumAxis(
                epsilonContributionsTranspose.Buffer, gradEpsilonsBuffer.Buffer,
                numCenters, batch);
            backend.Scale(
                gradEpsilonsBuffer.Buffer, gradEpsilonsBuffer.Buffer, -1f, numCenters);

            Tensor<T> gradInputResult = DeferTensorResult<T>(
                backend, gradInputBuffer.Buffer, batch * features, (int[])input._shape.Clone());
            Tensor<T> gradCentersResult = DeferTensorResult<T>(
                backend, gradCentersBuffer.Buffer, numCenters * features,
                (int[])centers._shape.Clone());
            Tensor<T> gradEpsilonsResult = DeferTensorResult<T>(
                backend, gradEpsilonsBuffer.Buffer, numCenters, (int[])epsilons._shape.Clone());
            gradInputBuffer.RelinquishOwnership();
            gradCentersBuffer.RelinquishOwnership();
            gradEpsilonsBuffer.RelinquishOwnership();
            return (gradInputResult, gradCentersResult, gradEpsilonsResult);
        }
        catch (Exception ex)
        {
            if (ThrowOnGpuKernelFallback) throw;
            LogGpuFallback(nameof(IEngine.RBFKernelBackward), ex);
            return base.RBFKernelBackward(gradOutput, input, centers, epsilons, output);
        }
    }

    Tensor<T> IEngine.Upsample3D<T>(Tensor<T> input, int scaleD, int scaleH, int scaleW)
    {
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        // No tape bail: the node is recorded below so the GPU path survives training. Signature and saved
        // state match CpuEngine.Upsample3D exactly — same (input, scaleD, scaleH, scaleW) overload, same
        // Upsample3DBackward, same object[] { scaleD, scaleH, scaleW }. Upsample3DBackward's own GPU
        // override does not gate on the tape, so backprop reaches the device kernel.
        if (Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || input.Rank != 5 || scaleD <= 0 || scaleH <= 0 || scaleW <= 0
            || !input.IsContiguous || !TryGetBackend(out var backend))
            return base.Upsample3D(input, scaleD, scaleH, scaleW);

        try
        {
            int batch = input._shape[0], channels = input._shape[1];
            int inputDepth = input._shape[2], inputHeight = input._shape[3], inputWidth = input._shape[4];
            int outputDepth = checked(inputDepth * scaleD);
            int outputHeight = checked(inputHeight * scaleH);
            int outputWidth = checked(inputWidth * scaleW);
            int outputLength = checked(batch * channels * outputDepth * outputHeight * outputWidth);
            using var source = GetOrAllocateBuffer(backend, input);
            var up3dResult = DispatchDeferredGpuOp<T>(backend, outputLength,
                new[] { batch, channels, outputDepth, outputHeight, outputWidth }, output =>
                {
                    for (int b = 0; b < batch; b++)
                    for (int c = 0; c < channels; c++)
                    for (int d = 0; d < inputDepth; d++)
                    for (int h = 0; h < inputHeight; h++)
                    for (int w = 0; w < inputWidth; w++)
                    {
                        int sourceIndex = ((((b * channels + c) * inputDepth + d)
                            * inputHeight + h) * inputWidth + w);
                        for (int sd = 0; sd < scaleD; sd++)
                        for (int sh = 0; sh < scaleH; sh++)
                        for (int sw = 0; sw < scaleW; sw++)
                        {
                            int outputIndex = ((((b * channels + c) * outputDepth + d * scaleD + sd)
                                * outputHeight + h * scaleH + sh) * outputWidth + w * scaleW + sw);
                            backend.Copy(source.Buffer, sourceIndex, output, outputIndex, 1);
                        }
                    }
                });

            DifferentiableOps.RecordUnary("Upsample3D", up3dResult, input,
                BackwardFunctions<T>.Upsample3DBackward, new object[] { scaleD, scaleH, scaleW });
            return up3dResult;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("ValidateHostFloatIds", capabilityGap); return base.Upsample3D(input, scaleD, scaleH, scaleW); }
    }

    Tensor<T> IEngine.Upsample3DBackward<T>(
        Tensor<T> gradOutput, int[] inputShape, int scaleD, int scaleH, int scaleW)
    {
        using var __gpuOp = EnterGpuOp();
        if (gradOutput is null) throw new ArgumentNullException(nameof(gradOutput));
        if (typeof(T) != typeof(float) || inputShape.Length != 5 || gradOutput.Rank != 5
            || scaleD <= 0 || scaleH <= 0 || scaleW <= 0 || !gradOutput.IsContiguous
            || !TryGetBackend(out var backend))
            return base.Upsample3DBackward(gradOutput, inputShape, scaleD, scaleH, scaleW);

        try
        {
            int batch = inputShape[0], channels = inputShape[1];
            int inputDepth = inputShape[2], inputHeight = inputShape[3], inputWidth = inputShape[4];
            int outputDepth = checked(inputDepth * scaleD);
            int outputHeight = checked(inputHeight * scaleH);
            int outputWidth = checked(inputWidth * scaleW);
            if (!ShapesEqual(gradOutput._shape,
                new[] { batch, channels, outputDepth, outputHeight, outputWidth }))
                return base.Upsample3DBackward(gradOutput, inputShape, scaleD, scaleH, scaleW);

            int inputLength = checked(batch * channels * inputDepth * inputHeight * inputWidth);
            int gradientLength = checked(inputLength * scaleD * scaleH * scaleW);
            // Each output gradient flows to the one input cell it was copied from: a fixed index map, applied with one
            // scatter-add launch instead of four one-element launches per output cell.
            var target = new int[gradientLength];
            for (int b = 0; b < batch; b++)
            for (int c = 0; c < channels; c++)
            for (int d = 0; d < outputDepth; d++)
            for (int h = 0; h < outputHeight; h++)
            for (int w = 0; w < outputWidth; w++)
            {
                int gradientIndex = (((b * channels + c) * outputDepth + d) * outputHeight + h) * outputWidth + w;
                target[gradientIndex] = (((b * channels + c) * inputDepth + d / scaleD)
                    * inputHeight + h / scaleH) * inputWidth + w / scaleW;
            }
            using var gradient = GetOrAllocateBuffer(backend, gradOutput);
            using var indices = backend.AllocateIntBuffer(target);
            return DispatchDeferredGpuOp<T>(backend, inputLength, (int[])inputShape.Clone(), output =>
            {
                backend.Fill(output, 0f, inputLength);
                backend.ScatterAdd(gradient.Buffer, indices, output, gradientLength, inputLength);
            });
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("ValidateHostFloatIds", capabilityGap); return base.Upsample3DBackward(gradOutput, inputShape, scaleD, scaleH, scaleW); }
    }

    Tensor<T> IEngine.PositionalEncoding<T>(Tensor<T> positions, int numFrequencies)
    {
        using var __gpuOp = EnterGpuOp();
        if (positions is null) throw new ArgumentNullException(nameof(positions));
        // The CPU reference forms angles in double precision and rounds once to float. The GPU path below
        // reproduces that precision with a Dekker two-product split and angle-addition identities. CUDA's
        // sin/cos dispatch is registered from CudaPreciseTrigKernels (compiled without --use_fast_math),
        // which removed the former 415-ULP mismatch while retaining the registry's 64-ULP contract.
        if (typeof(T) != typeof(float) || positions.Rank != 2 || numFrequencies <= 0
            || !positions.IsContiguous || !TryGetBackend(out var backend))
            return base.PositionalEncoding(positions, numFrequencies);

        try
        {
            int points = positions._shape[0];
            int dimensions = positions._shape[1];
            int inputLength = positions.Length;
            int outputDimensions = checked(dimensions * 2 * numFrequencies);
            int outputLength = checked(points * outputDimensions);
            using var input = GetOrAllocateBuffer(backend, positions);
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var highAnglesLease = AllocateTransientScratch(backend, inputLength);
            var highAngles = highAnglesLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var lowAnglesLease = AllocateTransientScratch(backend, inputLength);
            var lowAngles = lowAnglesLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var splitInputLease = AllocateTransientScratch(backend, inputLength);
            var splitInput = splitInputLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var inputBigLease = AllocateTransientScratch(backend, inputLength);
            var inputBig = inputBigLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var inputHighLease = AllocateTransientScratch(backend, inputLength);
            var inputHigh = inputHighLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var inputLowLease = AllocateTransientScratch(backend, inputLength);
            var inputLow = inputLowLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var scratchALease = AllocateTransientScratch(backend, inputLength);
            var scratchA = scratchALease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var scratchBLease = AllocateTransientScratch(backend, inputLength);
            var scratchB = scratchBLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var sinHighLease = AllocateTransientScratch(backend, inputLength);
            var sinHigh = sinHighLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var cosHighLease = AllocateTransientScratch(backend, inputLength);
            var cosHigh = cosHighLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var sinLowLease = AllocateTransientScratch(backend, inputLength);
            var sinLow = sinLowLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var cosLowLease = AllocateTransientScratch(backend, inputLength);
            var cosLow = cosLowLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var trigTermALease = AllocateTransientScratch(backend, inputLength);
            var trigTermA = trigTermALease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var trigTermBLease = AllocateTransientScratch(backend, inputLength);
            var trigTermB = trigTermBLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var sinesLease = AllocateTransientScratch(backend, inputLength);
            var sines = sinesLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var cosinesLease = AllocateTransientScratch(backend, inputLength);
            var cosines = cosinesLease.Buffer;

            return DispatchDeferredGpuOp<T>(backend, outputLength,
                new[] { points, outputDimensions }, output =>
                {
                    const float splitter = 4097f;
                    backend.Scale(input.Buffer, splitInput, splitter, inputLength);
                    backend.Subtract(splitInput, input.Buffer, inputBig, inputLength);
                    backend.Subtract(splitInput, inputBig, inputHigh, inputLength);
                    backend.Subtract(input.Buffer, inputHigh, inputLow, inputLength);

                    for (int frequencyIndex = 0; frequencyIndex < numFrequencies; frequencyIndex++)
                    {
                        double exactFrequency = Math.Pow(2.0, frequencyIndex) * Math.PI;
                        float frequency = (float)exactFrequency;
                        float frequencyRemainder = (float)(exactFrequency - frequency);
                        float splitFrequency = splitter * frequency;
                        float frequencyBig = splitFrequency - frequency;
                        float frequencyHigh = splitFrequency - frequencyBig;
                        float frequencyLow = frequency - frequencyHigh;

                        // Two-product expansion: highAngles + lowAngles closely represents the
                        // double-precision CPU angle without materializing positions on the host.
                        backend.Scale(input.Buffer, highAngles, frequency, inputLength);
                        backend.Scale(inputHigh, scratchA, frequencyHigh, inputLength);
                        backend.Subtract(scratchA, highAngles, scratchB, inputLength);
                        backend.Scale(inputHigh, scratchA, frequencyLow, inputLength);
                        backend.Add(scratchB, scratchA, lowAngles, inputLength);
                        backend.Scale(inputLow, scratchA, frequencyHigh, inputLength);
                        backend.Add(lowAngles, scratchA, scratchB, inputLength);
                        backend.Scale(inputLow, scratchA, frequencyLow, inputLength);
                        backend.Add(scratchB, scratchA, lowAngles, inputLength);
                        backend.Scale(input.Buffer, scratchA, frequencyRemainder, inputLength);
                        backend.Add(lowAngles, scratchA, scratchB, inputLength);
                        backend.Copy(scratchB, 0, lowAngles, 0, inputLength);

                        backend.Sin(highAngles, sinHigh, inputLength);
                        backend.Cos(highAngles, cosHigh, inputLength);
                        backend.Sin(lowAngles, sinLow, inputLength);
                        backend.Cos(lowAngles, cosLow, inputLength);
                        backend.Multiply(sinHigh, cosLow, trigTermA, inputLength);
                        backend.Multiply(cosHigh, sinLow, trigTermB, inputLength);
                        backend.Add(trigTermA, trigTermB, sines, inputLength);
                        backend.Multiply(cosHigh, cosLow, trigTermA, inputLength);
                        backend.Multiply(sinHigh, sinLow, trigTermB, inputLength);
                        backend.Subtract(trigTermA, trigTermB, cosines, inputLength);
                        for (int point = 0; point < points; point++)
                        for (int dimension = 0; dimension < dimensions; dimension++)
                        {
                            int sourceIndex = point * dimensions + dimension;
                            int destinationIndex = point * outputDimensions
                                + dimension * 2 * numFrequencies + frequencyIndex * 2;
                            backend.Copy(sines, sourceIndex, output, destinationIndex, 1);
                            backend.Copy(cosines, sourceIndex, output, destinationIndex + 1, 1);
                        }
                    }
                });
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("ValidateHostFloatIds", capabilityGap); return base.PositionalEncoding(positions, numFrequencies); }
    }

    Tensor<T> IEngine.PositionalEncodingBackward<T>(
        Tensor<T> positions, Tensor<T> encodedGradient, int numFrequencies)
    {
        using var __gpuOp = EnterGpuOp();
        if (positions is null) throw new ArgumentNullException(nameof(positions));
        if (encodedGradient is null) throw new ArgumentNullException(nameof(encodedGradient));
        if (typeof(T) != typeof(float) || positions.Rank != 2 || encodedGradient.Rank != 2
            || numFrequencies <= 0 || !positions.IsContiguous || !encodedGradient.IsContiguous
            || !TryGetBackend(out var backend))
            return base.PositionalEncodingBackward(positions, encodedGradient, numFrequencies);

        try
        {
            int points = positions._shape[0];
            int dimensions = positions._shape[1];
            int inputLength = positions.Length;
            int encodedDimensions = checked(dimensions * 2 * numFrequencies);
            if (encodedGradient._shape[0] != points || encodedGradient._shape[1] != encodedDimensions)
                return base.PositionalEncodingBackward(positions, encodedGradient, numFrequencies);

            using var input = GetOrAllocateBuffer(backend, positions);
            using var gradient = GetOrAllocateBuffer(backend, encodedGradient);
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var highAnglesLease = AllocateTransientScratch(backend, inputLength);
            var highAngles = highAnglesLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var lowAnglesLease = AllocateTransientScratch(backend, inputLength);
            var lowAngles = lowAnglesLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var splitInputLease = AllocateTransientScratch(backend, inputLength);
            var splitInput = splitInputLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var inputBigLease = AllocateTransientScratch(backend, inputLength);
            var inputBig = inputBigLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var inputHighLease = AllocateTransientScratch(backend, inputLength);
            var inputHigh = inputHighLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var inputLowLease = AllocateTransientScratch(backend, inputLength);
            var inputLow = inputLowLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var scratchALease = AllocateTransientScratch(backend, inputLength);
            var scratchA = scratchALease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var scratchBLease = AllocateTransientScratch(backend, inputLength);
            var scratchB = scratchBLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var sinHighLease = AllocateTransientScratch(backend, inputLength);
            var sinHigh = sinHighLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var cosHighLease = AllocateTransientScratch(backend, inputLength);
            var cosHigh = cosHighLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var sinLowLease = AllocateTransientScratch(backend, inputLength);
            var sinLow = sinLowLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var cosLowLease = AllocateTransientScratch(backend, inputLength);
            var cosLow = cosLowLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var trigTermALease = AllocateTransientScratch(backend, inputLength);
            var trigTermA = trigTermALease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var trigTermBLease = AllocateTransientScratch(backend, inputLength);
            var trigTermB = trigTermBLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var sinesLease = AllocateTransientScratch(backend, inputLength);
            var sines = sinesLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var cosinesLease = AllocateTransientScratch(backend, inputLength);
            var cosines = cosinesLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var gradientSinesLease = AllocateTransientScratch(backend, inputLength);
            var gradientSines = gradientSinesLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var gradientCosinesLease = AllocateTransientScratch(backend, inputLength);
            var gradientCosines = gradientCosinesLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var rawSineTermsLease = AllocateTransientScratch(backend, inputLength);
            var rawSineTerms = rawSineTermsLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var rawCosineTermsLease = AllocateTransientScratch(backend, inputLength);
            var rawCosineTerms = rawCosineTermsLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var sineTermsLease = AllocateTransientScratch(backend, inputLength);
            var sineTerms = sineTermsLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var cosineTermsLease = AllocateTransientScratch(backend, inputLength);
            var cosineTerms = cosineTermsLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var accumulatedLease = AllocateTransientScratch(backend, inputLength);
            var accumulated = accumulatedLease.Buffer;

            return DispatchDeferredGpuOp<T>(backend, inputLength,
                (int[])positions._shape.Clone(), output =>
                {
                    backend.Fill(output, 0f, inputLength);
                    const float splitter = 4097f;
                    backend.Scale(input.Buffer, splitInput, splitter, inputLength);
                    backend.Subtract(splitInput, input.Buffer, inputBig, inputLength);
                    backend.Subtract(splitInput, inputBig, inputHigh, inputLength);
                    backend.Subtract(input.Buffer, inputHigh, inputLow, inputLength);

                    for (int frequencyIndex = 0; frequencyIndex < numFrequencies; frequencyIndex++)
                    {
                        double exactFrequency = Math.Pow(2.0, frequencyIndex) * Math.PI;
                        float frequency = (float)exactFrequency;
                        float frequencyRemainder = (float)(exactFrequency - frequency);
                        float splitFrequency = splitter * frequency;
                        float frequencyBig = splitFrequency - frequency;
                        float frequencyHigh = splitFrequency - frequencyBig;
                        float frequencyLow = frequency - frequencyHigh;

                        backend.Scale(input.Buffer, highAngles, frequency, inputLength);
                        backend.Scale(inputHigh, scratchA, frequencyHigh, inputLength);
                        backend.Subtract(scratchA, highAngles, scratchB, inputLength);
                        backend.Scale(inputHigh, scratchA, frequencyLow, inputLength);
                        backend.Add(scratchB, scratchA, lowAngles, inputLength);
                        backend.Scale(inputLow, scratchA, frequencyHigh, inputLength);
                        backend.Add(lowAngles, scratchA, scratchB, inputLength);
                        backend.Scale(inputLow, scratchA, frequencyLow, inputLength);
                        backend.Add(scratchB, scratchA, lowAngles, inputLength);
                        backend.Scale(input.Buffer, scratchA, frequencyRemainder, inputLength);
                        backend.Add(lowAngles, scratchA, scratchB, inputLength);
                        backend.Copy(scratchB, 0, lowAngles, 0, inputLength);

                        backend.Sin(highAngles, sinHigh, inputLength);
                        backend.Cos(highAngles, cosHigh, inputLength);
                        backend.Sin(lowAngles, sinLow, inputLength);
                        backend.Cos(lowAngles, cosLow, inputLength);
                        backend.Multiply(sinHigh, cosLow, trigTermA, inputLength);
                        backend.Multiply(cosHigh, sinLow, trigTermB, inputLength);
                        backend.Add(trigTermA, trigTermB, sines, inputLength);
                        backend.Multiply(cosHigh, cosLow, trigTermA, inputLength);
                        backend.Multiply(sinHigh, sinLow, trigTermB, inputLength);
                        backend.Subtract(trigTermA, trigTermB, cosines, inputLength);
                        for (int point = 0; point < points; point++)
                        for (int dimension = 0; dimension < dimensions; dimension++)
                        {
                            int destinationIndex = point * dimensions + dimension;
                            int sourceIndex = point * encodedDimensions
                                + dimension * 2 * numFrequencies + frequencyIndex * 2;
                            backend.Copy(gradient.Buffer, sourceIndex,
                                gradientSines, destinationIndex, 1);
                            backend.Copy(gradient.Buffer, sourceIndex + 1,
                                gradientCosines, destinationIndex, 1);
                        }

                        backend.Multiply(gradientSines, cosines, rawSineTerms, inputLength);
                        backend.Multiply(gradientCosines, sines, rawCosineTerms, inputLength);
                        backend.Scale(rawSineTerms, sineTerms, frequency, inputLength);
                        backend.Scale(rawCosineTerms, cosineTerms, -frequency, inputLength);
                        backend.Add(output, sineTerms, accumulated, inputLength);
                        backend.Add(accumulated, cosineTerms, output, inputLength);
                    }
                });
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("ValidateHostFloatIds", capabilityGap); return base.PositionalEncodingBackward(positions, encodedGradient, numFrequencies); }
    }

    Tensor<T> IEngine.Sparsemax<T>(Tensor<T> input, int axis)
    {
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        int normalizedAxis = axis < 0 ? axis + input.Rank : axis;
        // The device path records CpuEngine's node below; SparsemaxBackward reads only the output and has a device
        // implementation.
        if (typeof(T) != typeof(float) || normalizedAxis != input.Rank - 1
            || input.Length == 0 || !input.IsContiguous
            || Compilation.GraphMode.IsActive || !TryGetBackend(out var backend)
            || (backend is IFusedIndexKernels { HasWhereSelectKernel: false }))
            return base.Sparsemax(input, axis);

        int columns = input._shape[normalizedAxis];
        if (columns <= 0) return base.Sparsemax(input, axis);
        int rows = input.Length / columns;
        int length = input.Length;
        using var inputBuffer = GetOrAllocateBuffer(backend, input);
        var (sortedValues, sortedIndices) = BitonicSortRowsToBuffers(
            backend, inputBuffer.Buffer, rows, columns, descending: true);
        var rowOps = backend as IGpuBatchExecution;
        using (sortedValues)
        using (sortedIndices)
        using (var cumulative = backend.AllocateBuffer(length))
        using (var shifted = backend.AllocateBuffer(length))
        using (var current = backend.AllocateBuffer(1))
        using (var update = backend.AllocateBuffer(1))
        using (var sum = backend.AllocateBuffer(1))
        using (var expandedThresholds = backend.AllocateBuffer(length))
        using (var denominators = backend.AllocateBuffer(
            Enumerable.Range(1, columns).Select(i => (float)i).ToArray()))
        using (var candidates = backend.AllocateBuffer(length))
        using (var supportMask = backend.AllocateBuffer(length))
        using (var falseCandidates = backend.AllocateBuffer(length))
        using (var maskedCandidates = backend.AllocateBuffer(length))
        using (var thresholds = backend.AllocateBuffer(rows))
        using (var shiftedInput = backend.AllocateBuffer(length))
        {
            var sparsemaxResult = DispatchDeferredGpuOp<T>(backend, length, (int[])input._shape.Clone(), output =>
            {
                // One row-wise prefix sum where the backend has it. The element-by-element fallback costs 4 launches per
                // element (305 for a 6x10 input), which now that a tape keeps Sparsemax on the device would make training
                // launch-bound; backends without CumSumAxis (OpenCL today) still take it.
                if (rowOps is not null)
                {
                    rowOps.CumSumAxis(sortedValues.Buffer, cumulative, rows, columns);
                }
                else
                {
                    for (int row = 0; row < rows; row++)
                    {
                        int rowOffset = row * columns;
                        backend.Copy(sortedValues.Buffer, rowOffset, cumulative, rowOffset, 1);
                        for (int column = 1; column < columns; column++)
                        {
                            backend.Copy(cumulative, rowOffset + column - 1, current, 0, 1);
                            backend.Copy(sortedValues.Buffer, rowOffset + column, update, 0, 1);
                            backend.Add(current, update, sum, 1);
                            backend.Copy(sum, 0, cumulative, rowOffset + column, 1);
                        }
                    }
                }

                backend.SubScalar(cumulative, shifted, 1f, length);
                backend.BroadcastDivLast(shifted, denominators, candidates, rows, columns);
                backend.GreaterThan(sortedValues.Buffer, candidates, supportMask, length);
                backend.Fill(falseCandidates, float.NegativeInfinity, length);
                backend.Where(supportMask, candidates, falseCandidates, maskedCandidates, length);
                backend.MaxAxis(maskedCandidates, thresholds, rows, columns);
                if (rowOps is not null)
                {
                    // z - tau_row as one broadcast: negate the per-row thresholds and add them across each row.
                    rowOps.ScalarMinusTensor(thresholds, thresholds, 0f, rows);
                    rowOps.BroadcastAddFirst(thresholds, inputBuffer.Buffer, shiftedInput, rows, columns);
                }
                else
                {
                    for (int row = 0; row < rows; row++)
                        for (int column = 0; column < columns; column++)
                            backend.Copy(thresholds, row, expandedThresholds, row * columns + column, 1);
                    backend.Subtract(inputBuffer.Buffer, expandedThresholds, shiftedInput, length);
                }
                backend.Relu(shiftedInput, output, length);
            });

            Autodiff.DifferentiableOps.RecordUnary("Sparsemax", sparsemaxResult, input,
                Autodiff.BackwardFunctions<T>.SparsemaxBackward, new object[] { normalizedAxis });
            return sparsemaxResult;
        }
    }

    Tensor<T> IEngine.SparsemaxBackward<T>(Tensor<T> gradOutput, Tensor<T> output, int axis)
    {
        if (gradOutput is null) throw new ArgumentNullException(nameof(gradOutput));
        if (output is null) throw new ArgumentNullException(nameof(output));
        ValidateSameShapePair("SparsemaxBackward", gradOutput, output);
        using var __gpuOp = EnterGpuOp();
        if (!output.IsContiguous) output = output.Contiguous();
        int normalizedAxis = axis < 0 ? axis + output.Rank : axis;
        if (typeof(T) != typeof(float) || normalizedAxis != output.Rank - 1
            || gradOutput.Length != output.Length || !gradOutput.IsContiguous
            || output.Length == 0 || IsTapeActive<T>() || Compilation.GraphMode.IsActive
            || !TryGetBackend(out var backend))
            return base.SparsemaxBackward(gradOutput, output, axis);

        int columns = output._shape[normalizedAxis];
        if (columns <= 0) return base.SparsemaxBackward(gradOutput, output, axis);
        int rows = output.Length / columns;
        int length = output.Length;
        using var gradient = GetOrAllocateBuffer(backend, gradOutput);
        using var sparsemaxOutput = GetOrAllocateBuffer(backend, output);
        // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
        using var zerosLease = AllocateTransientScratch(backend, length);
        var zeros = zerosLease.Buffer;
        // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
        using var supportMaskLease = AllocateTransientScratch(backend, length);
        var supportMask = supportMaskLease.Buffer;
        // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
        using var supportedGradientLease = AllocateTransientScratch(backend, length);
        var supportedGradient = supportedGradientLease.Buffer;
        // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
        using var gradientSumsLease = AllocateTransientScratch(backend, rows);
        var gradientSums = gradientSumsLease.Buffer;
        // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
        using var supportCountsLease = AllocateTransientScratch(backend, rows);
        var supportCounts = supportCountsLease.Buffer;
        // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
        using var safeSupportCountsLease = AllocateTransientScratch(backend, rows);
        var safeSupportCounts = safeSupportCountsLease.Buffer;
        // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
        using var meanGradientLease = AllocateTransientScratch(backend, rows);
        var meanGradient = meanGradientLease.Buffer;
        // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
        using var expandedMeanGradientLease = AllocateTransientScratch(backend, length);
        var expandedMeanGradient = expandedMeanGradientLease.Buffer;
        // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
        using var centeredGradientLease = AllocateTransientScratch(backend, length);
        var centeredGradient = centeredGradientLease.Buffer;

        return DispatchDeferredGpuOp<T>(backend, length, (int[])output._shape.Clone(), result =>
        {
            backend.Fill(zeros, 0f, length);
            backend.GreaterThan(sparsemaxOutput.Buffer, zeros, supportMask, length);
            backend.Multiply(gradient.Buffer, supportMask, supportedGradient, length);
            backend.SumAxis(supportedGradient, gradientSums, rows, columns);
            backend.SumAxis(supportMask, supportCounts, rows, columns);
            backend.Clamp(supportCounts, safeSupportCounts, 1f, float.MaxValue, rows);
            backend.Divide(gradientSums, safeSupportCounts, meanGradient, rows);
            for (int row = 0; row < rows; row++)
                for (int column = 0; column < columns; column++)
                    backend.Copy(meanGradient, row, expandedMeanGradient, row * columns + column, 1);
            backend.Subtract(gradient.Buffer, expandedMeanGradient, centeredGradient, length);
            backend.Multiply(centeredGradient, supportMask, result, length);
        });
    }

    /// <inheritdoc/>
    public override Tensor<Bit> TensorIsIn<T>(Tensor<T> elements, Tensor<T> testElements, bool invert = false)
    {
        using var __gpuOp = EnterGpuOp();
        if (elements is null) throw new ArgumentNullException(nameof(elements));
        if (testElements is null) throw new ArgumentNullException(nameof(testElements));
        if (typeof(T) != typeof(float) || elements.Length == 0 || testElements.Length == 0 || !TryGetBackend(out var backend))
            return base.TensorIsIn(elements, testElements, invert);
        try
        {
            var ce = elements.IsContiguous ? elements : elements.Contiguous();
            var ct = testElements.IsContiguous ? testElements : testElements.Contiguous();
            int testLen = testElements.Length, n = elements.Length;
            using var bufElem = GetOrAllocateBuffer(backend, ce);
            using var testInput = GetOrAllocateBuffer(backend, ct);
            var (sortedTest, sortedIndices) = BitonicSortRowsToBuffers(
                backend, testInput.Buffer, 1, testLen, descending: false);
            using (sortedTest)
            using (sortedIndices)
            {
                var bufMask = AllocateFullyWrittenOutputBuffer(backend, n);
                backend.IsIn(bufElem.Buffer, sortedTest.Buffer, bufMask.Buffer, n, testLen);
                return PackMaskResident(backend, bufMask, elements._shape, n, invert);
            }
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorIsIn(elements, testElements, invert);
        }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorUnfold<T>(Tensor<T> tensor, int dim, int size, int step)
    {
        // Under GraphMode the CpuEngine op records the compiled node; each replay re-enters here outside
        // graph mode and runs the GPU kernel.
        if (Compilation.GraphMode.IsActive) return base.TensorUnfold(tensor, dim, size, step);
        var result = TensorUnfoldOnGpu(tensor, dim, size, step);
        // The CPU op's tape edge, on a result the kernel produced (#1680): without it every input got a zero
        // gradient on the GPU engine. A result the CPU fallback produced already carries the edge.
        // The backward indexes the input shape with the saved axis, so it is saved normalized, as the CPU op saves it.
        if (result.GradFn is null)
        {
            // Binds the tape to this engine, so the backward of a device result runs on the device.
            BindTapeIfRecording<T>();
            Autodiff.DifferentiableOps.RecordUnary("TensorUnfold", result, tensor, Autodiff.BackwardFunctions<T>.UnfoldParity210Backward,
                savedState: new object[] { dim < 0 ? dim + tensor.Rank : dim, size, step, (int[])tensor._shape.Clone() });
        }
        return result;
    }

    private Tensor<T> TensorUnfoldOnGpu<T>(Tensor<T> tensor, int dim, int size, int step)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (size <= 0) throw new ArgumentOutOfRangeException(nameof(size), "size must be positive");
        if (step <= 0) throw new ArgumentOutOfRangeException(nameof(step), "step must be positive");
        int rank = tensor.Rank;
        int d = dim < 0 ? dim + rank : dim;
        if (typeof(T) != typeof(float) || d < 0 || d >= rank || size > tensor._shape[d] || !TryGetBackend(out var backend))
            return base.TensorUnfold(tensor, dim, size, step);
        try
        {
            int dimSize = tensor._shape[d];
            int nWindows = (dimSize - size) / step + 1;
            int outerSize = 1; for (int k = 0; k < d; k++) outerSize *= tensor._shape[k];
            int innerSize = 1; for (int k = d + 1; k < rank; k++) innerSize *= tensor._shape[k];
            int outN = outerSize * nWindows * innerSize * size;
            var c = tensor.IsContiguous ? tensor : tensor.Contiguous();
            using var bufSrc = GetOrAllocateBuffer(backend, c);
            var bufOut = AllocateOutputBuffer(backend, outN);
            backend.Unfold(bufSrc.Buffer, bufOut.Buffer, outerSize, dimSize, innerSize, nWindows, size, step);
            var arr = FinishGpuOp<T>(backend, bufOut, outN);
            var outShape = new int[rank + 1];
            for (int i = 0; i < rank; i++) outShape[i] = tensor._shape[i];
            outShape[d] = nWindows; outShape[rank] = size;
            return new Tensor<T>(arr, outShape);
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorUnfold", capabilityGap); return base.TensorUnfold(tensor, dim, size, step); }
    }

    // ----- Misc reductions / construction -----

    /// <inheritdoc/>
    public override int TensorCountNonzero<T>(Tensor<T> tensor)
    {
        BeginHostScalarRead(tensor);
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (typeof(T) != typeof(float) || tensor.Length == 0 || !TryGetBackend(out var backend))
            return base.TensorCountNonzero(tensor);
        try
        {
            var c = tensor.IsContiguous ? tensor : tensor.Contiguous();
            int n = tensor.Length;
            using var bufX = GetOrAllocateBuffer(backend, c);
            using var bufMask = AllocateFullyWrittenOutputBuffer(backend, n);
            using var count = AllocateOutputBuffer(backend, 1);
            backend.NotEqualScalar(bufX.Buffer, bufMask.Buffer, 0f, n);
            backend.SumAxis(bufMask.Buffer, count.Buffer, 1, n);
            return (int)System.Math.Round(DownloadScalar(backend, count.Buffer));
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorCountNonzero", capabilityGap); return base.TensorCountNonzero(tensor); }
    }

    /// <inheritdoc/>
    public override T TensorNanMedian<T>(Tensor<T> input)
    {
        BeginHostScalarRead(input);
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Length == 0) throw new ArgumentException("NanMedian requires a non-empty tensor");
        if (typeof(T) != typeof(float) || !ShouldReduceOnDevice(input) || !TryGetBackend(out var backend))
            return base.TensorNanMedian(input);
        try
        {
            var c = input.IsContiguous ? input : input.Contiguous();
            int L = input.Length;
            using var source = GetOrAllocateBuffer(backend, c);
            var (sortedValues, sortedIndices) = BitonicSortRowsToBuffers(
                backend, source.Buffer, 1, L, descending: false);
            using (sortedValues)
            using (sortedIndices)
            using (var nanMask = AllocateOutputBuffer(backend, L))
            using (var nanCount = AllocateOutputBuffer(backend, 1))
            {
                backend.ClassifyFloat(sortedValues.Buffer, nanMask.Buffer, 0, L);
                backend.SumAxis(nanMask.Buffer, nanCount.Buffer, 1, L);
                int nonNanCount = L - (int)System.Math.Round(
                    DownloadScalar(backend, nanCount.Buffer));
                if (nonNanCount == 0) return (T)(object)float.NaN;
                int medianIndex = (nonNanCount - 1) / 2;
                return (T)(object)DownloadScalar(backend, sortedValues.Buffer, medianIndex);
            }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorNanMedian", capabilityGap); return base.TensorNanMedian(input); }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorBlockDiag<T>(Tensor<T>[] matrices)
    {
        using var __gpuOp = EnterGpuOp();
        if (matrices is null) throw new ArgumentNullException(nameof(matrices));
        if (matrices.Length == 0) throw new ArgumentException("BlockDiag requires at least one matrix");
        if (typeof(T) != typeof(float) || !TryGetBackend(out var backend))
            return base.TensorBlockDiag(matrices);
        foreach (var m in matrices)
        {
            if (m is null) throw new ArgumentNullException(nameof(matrices));
            if (m.Rank != 2) return base.TensorBlockDiag(matrices);
        }
        int totalRows = 0, totalCols = 0;
        foreach (var m in matrices) { totalRows += m._shape[0]; totalCols += m._shape[1]; }
        try
        {
            int outN = totalRows * totalCols;
            var bufOut = AllocateFullyWrittenOutputBuffer(backend, outN);
            backend.Fill(bufOut.Buffer, 0f, outN);
            var blockBufs = new List<OwnedBuffer>();
            int rowOff = 0, colOff = 0;
            foreach (var m in matrices)
            {
                int r = m._shape[0], c = m._shape[1];
                var cm = m.IsContiguous ? m : m.Contiguous();
                var bufBlock = GetOrAllocateBuffer(backend, cm);
                blockBufs.Add(bufBlock);
                backend.CopyBlock2D(bufBlock.Buffer, bufOut.Buffer, r, c, totalCols, rowOff, colOff);
                rowOff += r; colOff += c;
            }
            var arr = FinishGpuOp<T>(backend, bufOut, outN);
            foreach (var b in blockBufs) b.Dispose();
            var res = new Tensor<T>(arr, new[] { totalRows, totalCols });
            DifferentiableOps.RecordIfActive("TensorBlockDiag", res, matrices,
                BackwardFunctions<T>.BlockDiagBackward);
            return res;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorBlockDiag", capabilityGap); return base.TensorBlockDiag(matrices); }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorCartesianProd<T>(Tensor<T>[] tensors)
    {
        if (TryRecordCompiledOp("TensorCartesianProd", Combine(tensors), e => e.TensorCartesianProd(tensors), out var compiledNode))
            return compiledNode;
        using var __gpuOp = EnterGpuOp();
        if (tensors is null) throw new ArgumentNullException(nameof(tensors));
        if (tensors.Length < 2 || typeof(T) != typeof(float) || !TryGetBackend(out _))
            return base.TensorCartesianProd(tensors);
        foreach (var t in tensors)
        {
            if (t is null) throw new ArgumentNullException(nameof(tensors));
            if (t.Rank != 1) return base.TensorCartesianProd(tensors);
        }
        try
        {
            // ij-meshgrid, give each grid a trailing size-1 axis, concatenate along it, then flatten to
            // [prod, numInputs] — all GPU-resident (Meshgrid + Reshape + Concatenate).
            int m = tensors.Length;
            Tensor<T> res;
            // The composition runs under NoGrad so the op owns exactly one tape edge, the record below. Whether its
            // primitives chain back to the inputs depends on residency: a host input's Reshape is a view the tape does
            // not link, a device-resident one's is linked. With the primitives recorded, a compiled step (whose inputs
            // are resident) got the composition's gradient AND this edge's: twice the gradient (#1680).
            using (GradientTape<T>.NoGrad())
            {
                var grids = TensorMeshgrid(tensors, "ij");
                var gshape = grids[0]._shape;
                var withOne = new int[gshape.Length + 1];
                for (int i = 0; i < gshape.Length; i++) withOne[i] = gshape[i];
                withOne[gshape.Length] = 1;
                var reshaped = new Tensor<T>[m];
                for (int k = 0; k < m; k++) reshaped[k] = grids[k].Reshape(withOne);
                var stacked = TensorConcatenate(reshaped, gshape.Length);
                int prod = 1; foreach (var t in tensors) prod *= t._shape[0];
                res = stacked.Reshape(new[] { prod, m });
            }
            // CartesianProdGpuTapeParityTests pins the closed form on both engines: d(sum)/da[i] == b.Length and
            // d(sum)/db[j] == a.Length.
            DifferentiableOps.RecordIfActive("TensorCartesianProd", res, tensors,
                BackwardFunctions<T>.CartesianProdBackward);
            return res;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorCartesianProd", capabilityGap); return base.TensorCartesianProd(tensors); }
    }

    /// <inheritdoc/>
    public override Tensor<int> TensorHistogram<T>(Tensor<T> input, int bins, T min, T max)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.MixedElementTypes);

        if (input is null) throw new ArgumentNullException(nameof(input));
        if (typeof(T) != typeof(float) || bins <= 0 || !TryGetBackend(out var backend))
            return base.TensorHistogram(input, bins, min, max);
        float mn = ToFloatScalar(min), mx = ToFloatScalar(max);
        if (!(mn < mx)) return base.TensorHistogram(input, bins, min, max);
        try
        {
            var c = input.IsContiguous ? input : input.Contiguous();
            int n = input.Length;
            using var bufIn = GetOrAllocateBuffer(backend, c);
            return DispatchDeferredGpuOp<int>(backend, bins, new[] { bins }, output =>
            {
                backend.Fill(output, 0f, bins);
                backend.Histc(bufIn.Buffer, output, n, bins, mn, mx);
            });
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorHistogram", capabilityGap); return base.TensorHistogram(input, bins, min, max); }
    }

    // ----- Stream-compaction family -----

    /// <inheritdoc/>
    public override Tensor<T> TensorMaskedSelect<T>(Tensor<T> tensor, Tensor<Bit> mask)
    {
        // Under GraphMode the CpuEngine op records the compiled node; each replay re-enters here outside
        // graph mode and runs the GPU kernel.
        if (Compilation.GraphMode.IsActive) return base.TensorMaskedSelect(tensor, mask);
        var result = TensorMaskedSelectOnGpu(tensor, mask);
        // The CPU op's tape edge, on a result the kernel produced (#1680): without it every input got a zero
        // gradient on the GPU engine. A result the CPU fallback produced already carries the edge.
        if (result.GradFn is null && Autodiff.DifferentiableOps.IsRecording<T>())
        {
            // Binds the tape to this engine, so the backward of a device result runs on the device. The saved mask is
            // a copy: the backward scatters by it, and the caller may edit its own tensor before backward runs.
            BindTapeIfRecording<T>();
            Autodiff.DifferentiableOps.RecordUnary("TensorMaskedSelect", result, tensor, Autodiff.BackwardFunctions<T>.MaskedSelectBackward, savedState: new object[] { mask.IsContiguous ? mask.Clone() : mask.Contiguous(), (int[])tensor._shape.Clone() });
        }
        return result;
    }

    private Tensor<T> TensorMaskedSelectOnGpu<T>(Tensor<T> tensor, Tensor<Bit> mask)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (mask is null) throw new ArgumentNullException(nameof(mask));
        if (typeof(T) != typeof(float) || !ShapesEqual(tensor._shape, mask._shape) ||
            tensor.Length > 16_777_216 || !TryGetBackend(out var backend) ||
            backend is not INonzeroBackend compaction)
            return base.TensorMaskedSelect(tensor, mask);
        try
        {
            var cm = mask.IsContiguous ? mask : mask.Contiguous();
            int n = tensor.Length;
            if (n == 0) return new Tensor<T>(System.Array.Empty<T>(), new[] { 0 });

            bool countKnown = TryCountHostMask(cm, out int count);
            using var maskBuffer = GetOrAllocateBuffer(backend, cm);
            using var strideBuffer = backend.AllocateIntBuffer(new[] { 1 });
            using var indexCapacity = AllocateOutputBuffer(backend, n);
            using var countBuffer = AllocateOutputBuffer(backend, 1);
            compaction.Nonzero(maskBuffer.Buffer, strideBuffer, indexCapacity.Buffer,
                countBuffer.Buffer, n, rank: 1);

            // The result shape is host-owned, so only the selected count crosses back. The mask,
            // stable compacted indices, selected values, and input tensor remain device-resident.
            if (!countKnown)
                count = checked((int)DownloadScalar(backend, countBuffer.Buffer));
            if (count < 0 || count > n)
                throw new InvalidOperationException(
                    $"GPU masked-select returned invalid count {count} for input length {n}.");
            if (count == 0) return new Tensor<T>(System.Array.Empty<T>(), new[] { 0 });

            var ct = tensor.IsContiguous ? tensor : tensor.Contiguous();
            using var inBuf = GetOrAllocateBuffer(backend, ct);
            return DispatchDeferredGpuOp<T>(backend, count, new[] { count }, output =>
                backend.TakeAlongDim(inBuf.Buffer, indexCapacity.Buffer, output,
                    outerSize: 1, axisOut: count, innerSize: 1, axisIn: n));
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorMaskedSelect(tensor, mask);
        }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorUnique<T>(Tensor<T> input, bool sorted = true)
    {
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        // Only the sorted form maps to the bitonic sort; unsorted / non-float defer to base.
        if (typeof(T) != typeof(float) || !sorted || input.Length == 0 || !TryGetBackend(out var backend)
            || backend is not IUniqueConsecutiveBackend compaction)
            return base.TensorUnique(input, sorted);
        try
        {
            var c = input.IsContiguous ? input : input.Contiguous();
            int length = input.Length;
            using var source = GetOrAllocateBuffer(backend, c);
            var (sortedValues, sortedIndices) = BitonicSortRowsToBuffers(
                backend, source.Buffer, 1, length, descending: false);
            using (sortedValues)
            using (sortedIndices)
            using (var capacity = AllocateOutputBuffer(backend, length))
            using (var countBuffer = AllocateOutputBuffer(backend, 1))
            {
                compaction.UniqueConsecutive(
                    sortedValues.Buffer, capacity.Buffer, countBuffer.Buffer, length);
                backend.Synchronize();
                int count = checked((int)backend.DownloadBuffer(countBuffer.Buffer)[0]);
                if (count < 1 || count > length)
                    throw new InvalidOperationException(
                        $"GPU sorted-unique returned invalid count {count} for length {length}.");

                var exactOutput = backend.AllocateBuffer(count);
                bool handedOff = false;
                try
                {
                    backend.Copy(capacity.Buffer, 0, exactOutput, 0, count);
                    var result = DeferTensorResult<T>(backend, exactOutput, count, new[] { count });
                    handedOff = true;
                    return result;
                }
                finally
                {
                    if (!handedOff) exactOutput.Dispose();
                }
            }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorUnique", capabilityGap); return base.TensorUnique(input, sorted); }
    }

    /// <inheritdoc/>
    public override (Tensor<T> Values, Tensor<int>? Inverse, Tensor<int>? Counts) TensorUniqueWithInfo<T>(
        Tensor<T> input, bool sorted = true, bool returnInverse = false, bool returnCounts = false)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.DataDependentOutputShape);

        if (input is null) throw new ArgumentNullException(nameof(input));
        if (!returnInverse && !returnCounts)
            return (TensorUnique(input, sorted), null, null);
        if (typeof(T) != typeof(float) || !sorted || input.Length == 0 ||
            input.Length > 16_777_216 || !TryGetBackend(out var backend) ||
            backend is not IUniqueConsecutiveBackend compaction)
            return base.TensorUniqueWithInfo(input, sorted, returnInverse, returnCounts);

        var contiguous = input.IsContiguous ? input : input.Contiguous();
        int length = input.Length;
        try
        {
            using var source = GetOrAllocateBuffer(backend, contiguous);
            var (sortedValues, sortedIndices) = BitonicSortRowsToBuffers(
                backend, source.Buffer, 1, length, descending: false);
            using (sortedValues)
            using (sortedIndices)
            using (var valuesCapacity = AllocateOutputBuffer(backend, length))
            using (var countBuffer = AllocateOutputBuffer(backend, 1))
            {
                var inverseCapacity = AllocateOutputBuffer(backend, returnInverse ? length : 1);
                var countsCapacity = AllocateOutputBuffer(backend, returnCounts ? length : 1);
                try
                {
                    compaction.UniqueSortedWithInfo(
                        sortedValues.Buffer, sortedIndices.Buffer, valuesCapacity.Buffer,
                        inverseCapacity.Buffer, countsCapacity.Buffer, countBuffer.Buffer,
                        length, returnInverse, returnCounts);

                    int count = checked((int)DownloadScalar(backend, countBuffer.Buffer));
                    if (count < 1 || count > length)
                        throw new InvalidOperationException(
                            $"GPU sorted-unique returned invalid count {count} for length {length}.");

                    var exactValues = new OwnedBuffer(backend.AllocateBuffer(count), ownsBuffer: true);
                    try
                    {
                        backend.Copy(valuesCapacity.Buffer, 0, exactValues.Buffer, 0, count);
                        var values = DeferTensorResult<T>(
                            backend, exactValues.Buffer, count, new[] { count });
                        exactValues.RelinquishOwnership();

                        Tensor<int>? inverse = null;
                        if (returnInverse)
                        {
                            inverse = DeferTensorResult<int>(backend, inverseCapacity.Buffer,
                                length, (int[])input._shape.Clone());
                            inverseCapacity.RelinquishOwnership();
                        }

                        Tensor<int>? counts = null;
                        if (returnCounts)
                        {
                            var exactCounts = new OwnedBuffer(
                                backend.AllocateBuffer(count), ownsBuffer: true);
                            try
                            {
                                backend.Copy(countsCapacity.Buffer, 0,
                                    exactCounts.Buffer, 0, count);
                                counts = DeferTensorResult<int>(
                                    backend, exactCounts.Buffer, count, new[] { count });
                                exactCounts.RelinquishOwnership();
                            }
                            finally
                            {
                                exactCounts.Dispose();
                            }
                        }

                        return (values, inverse, counts);
                    }
                    finally
                    {
                        exactValues.Dispose();
                    }
                }
                finally
                {
                    inverseCapacity.Dispose();
                    countsCapacity.Dispose();
                }
            }
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorUniqueWithInfo(input, sorted, returnInverse, returnCounts);
        }
    }

    /// <inheritdoc/>
    public override (Tensor<T> Values, Tensor<int>? Inverse, Tensor<int>? Counts) TensorUniqueConsecutiveWithInfo<T>(
        Tensor<T> input, bool returnInverse = false, bool returnCounts = false)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.DataDependentOutputShape);

        if (input is null) throw new ArgumentNullException(nameof(input));
        if (!returnInverse && !returnCounts)
            return (TensorUniqueConsecutive(input), null, null);
        if (typeof(T) != typeof(float) || input.Length == 0 ||
            input.Length > 16_777_216 || !TryGetBackend(out var backend) ||
            backend is not IUniqueConsecutiveBackend compaction)
            return base.TensorUniqueConsecutiveWithInfo(input, returnInverse, returnCounts);

        var contiguous = input.IsContiguous ? input : input.Contiguous();
        int length = input.Length;
        try
        {
            using var source = GetOrAllocateBuffer(backend, contiguous);
            using var valuesCapacity = AllocateOutputBuffer(backend, length);
            using var countBuffer = AllocateOutputBuffer(backend, 1);
            var inverseCapacity = AllocateOutputBuffer(backend, returnInverse ? length : 1);
            var countsCapacity = AllocateOutputBuffer(backend, returnCounts ? length : 1);
            try
            {
                compaction.UniqueConsecutiveWithInfo(
                    source.Buffer, valuesCapacity.Buffer, inverseCapacity.Buffer,
                    countsCapacity.Buffer, countBuffer.Buffer, length,
                    returnInverse, returnCounts);

                int count = checked((int)DownloadScalar(backend, countBuffer.Buffer));
                if (count < 1 || count > length)
                    throw new InvalidOperationException(
                        $"GPU unique-consecutive returned invalid count {count} for length {length}.");

                var exactValues = new OwnedBuffer(backend.AllocateBuffer(count), ownsBuffer: true);
                try
                {
                    backend.Copy(valuesCapacity.Buffer, 0, exactValues.Buffer, 0, count);
                    var values = DeferTensorResult<T>(
                        backend, exactValues.Buffer, count, new[] { count });
                    exactValues.RelinquishOwnership();

                    Tensor<int>? inverse = null;
                    if (returnInverse)
                    {
                        inverse = DeferTensorResult<int>(backend, inverseCapacity.Buffer,
                            length, (int[])input._shape.Clone());
                        inverseCapacity.RelinquishOwnership();
                    }

                    Tensor<int>? counts = null;
                    if (returnCounts)
                    {
                        var exactCounts = new OwnedBuffer(
                            backend.AllocateBuffer(count), ownsBuffer: true);
                        try
                        {
                            backend.Copy(countsCapacity.Buffer, 0,
                                exactCounts.Buffer, 0, count);
                            counts = DeferTensorResult<int>(
                                backend, exactCounts.Buffer, count, new[] { count });
                            exactCounts.RelinquishOwnership();
                        }
                        finally
                        {
                            exactCounts.Dispose();
                        }
                    }

                    return (values, inverse, counts);
                }
                finally
                {
                    exactValues.Dispose();
                }
            }
            finally
            {
                inverseCapacity.Dispose();
                countsCapacity.Dispose();
            }
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorUniqueConsecutiveWithInfo(input, returnInverse, returnCounts);
        }
    }

    // ----- Sort family (GPU bitonic sort) -----

    // Sorts numRows contiguous rows of length L on the GPU (NaN-aware, torch order) and returns the
    // sorted values and original-position indices in the SAME [numRows*L] layout. Rows are padded to a
    // power of two on the device (ascending pad = NaN -> +inf -> tail; descending pad = -inf -> tail);
    // the host drives the O(log^2 P) bitonic (k, j) schedule. Indices ride along as floats, exact only while
    // every position is at most 2^24 (MaxFloatExactSortIndexColumns columns); longer rows lose index bits, so a
    // caller that returns indices must route them elsewhere. Verified against the CPU reference.
    // Sorts numRows rows of length L on the GPU and returns the un-padded sorted VALUE + INDEX buffers
    // (index buffer holds the original positions as float; caller owns both — NOT downloaded). This is
    // the resident core; download wrappers and FinishGpuOp callers build on it.
    /// <summary>Longest row whose positions 0..L-1 a float holds exactly (2^24 + 1 columns: the last index is 2^24).</summary>
    internal const int MaxFloatExactSortIndexColumns = (1 << 24) + 1;

    private (OwnedBuffer outVal, OwnedBuffer outIdx) BitonicSortRowsToBuffers(
        IDirectGpuBackend backend, IGpuBuffer source, int numRows, int L, bool descending)
    {
        int P = 1; while (P < L) P <<= 1;
        float padVal = descending ? float.NegativeInfinity : float.NaN;
        using var valBuf = AllocateOutputBuffer(backend, numRows * P);
        using var idxBuf = AllocateOutputBuffer(backend, numRows * P);
        backend.Fill(valBuf.Buffer, padVal, numRows * P);
        backend.CopyRows(source, valBuf.Buffer, L, P, numRows, L);   // pad rows L -> P
        backend.IotaPad(idxBuf.Buffer, L, P, numRows);
        int desc = descending ? 1 : 0;
        for (int k = 2; k <= P; k <<= 1)
            for (int j = k >> 1; j > 0; j >>= 1)
                backend.BitonicStep(valBuf.Buffer, idxBuf.Buffer, P, k, j, numRows, desc);
        var outVal = AllocateOutputBuffer(backend, numRows * L);
        var outIdx = AllocateOutputBuffer(backend, numRows * L);
        backend.CopyRows(valBuf.Buffer, outVal.Buffer, P, L, numRows, L);   // un-pad P -> L (drop tail)
        backend.CopyRows(idxBuf.Buffer, outIdx.Buffer, P, L, numRows, L);
        return (outVal, outIdx);
    }

    private static float DownloadScalar(IDirectGpuBackend backend, IGpuBuffer source, int offset = 0)
    {
        // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
        using var scalarLease = AllocateTransientScratch(backend, 1);
        var scalar = scalarLease.Buffer;
        backend.Copy(source, offset, scalar, 0, 1);
        backend.Synchronize();
        return backend.DownloadBuffer(scalar)[0];
    }

    private static bool TryCountHostMask(Tensor<Bit> mask, out int count)
    {
        count = 0;
        var backingArray = mask.GetBackingArrayForCacheLookupUnsafe();
        if (backingArray is null
            || Helpers.HostSync.IsPending(backingArray)
            || Helpers.HostSync.IsPending(mask.DataVector))
            return false;

        using var valuesLease = mask.Lease();
        var values = valuesLease.Span;
        for (int i = 0; i < values.Length; i++)
            if ((bool)values[i]) count++;
        return true;
    }

    private OwnedBuffer GetOrAllocateInt32IndexBuffer(
        IDirectGpuBackend backend, Tensor<int> indices, Tensor<int>? originalIndices = null, int upperBound = 0, bool requireUnique = false)
    {
        if (ResidentStepActive && originalIndices is not null && !HasResidentIndexStorage(originalIndices))
            indices = originalIndices;
        if (!HasResidentIndexStorage(indices))
        {
            // On the resident (compiled) step, host ids get a device copy kept across steps: a fresh allocation and
            // upload per call is a cuMemAlloc and a synchronous copy inside the captured step, which aborts the capture
            // and sent the op to the host path, whose read of its device-resident input aborted it again.
            if (ResidentStepActive)
                return new OwnedBuffer(GetHostIndexDeviceCopy(backend, indices, upperBound, requireUnique), ownsBuffer: false);
            return new OwnedBuffer(backend.AllocateIntBuffer(indices.GetDataArray()), ownsBuffer: true);
        }

        if (indices._gpuBufferContainsRawInt32)
            return GetOrAllocateBuffer(backend, indices);

        using var numericIndices = GetOrAllocateBuffer(backend, indices);
        return ConvertNumericIndicesToInt32(backend, numericIndices.Buffer, indices.Length);
    }

    /// <summary>
    /// A copy of <paramref name="indices"/> for a tape entry, so a caller editing its tensor after the forward does not
    /// change the gradient: on the device (numeric floats, the resident index form) for device-resident indices, a host
    /// array otherwise.
    /// </summary>
    internal Tensor<int> SnapshotIndices(IDirectGpuBackend backend, Tensor<int> indices)
    {
        var shape = (int[])indices._shape.Clone();
        if (indices.Length == 0 || !HasResidentIndexStorage(indices))
            return new Tensor<int>(indices.ToArray(), shape);
        if (indices._gpuBufferContainsRawInt32)
        {
            // Raw int32 storage is copied as it is: converting to floats would round an index past 2^24.
            using var raw = GetOrAllocateInt32IndexBuffer(backend, indices);
            // Until the snapshot owns it, a failed copy must not leave the buffer held; disposal after
            // RelinquishOwnership is a no-op.
            using var rawCopy = AllocateFullyWrittenOutputBuffer(backend, indices.Length);
            backend.Copy(raw.Buffer, rawCopy.Buffer, indices.Length);
            var rawSnapshot = Tensor<int>.FromGpuBuffer(backend, rawCopy.Buffer, shape, Gpu.GpuTensorRole.Intermediate,
                ownsBuffer: true, bufferContainsRawInt32: true);
            rawCopy.RelinquishOwnership();
            return rawSnapshot;
        }
        using var numeric = GetOrAllocateNumericIndexBuffer(backend, indices);
        // Until the snapshot owns it, a failed copy must not leave the buffer held; disposal after
        // RelinquishOwnership is a no-op.
        using var copy = AllocateFullyWrittenOutputBuffer(backend, indices.Length);
        backend.Copy(numeric.Buffer, copy.Buffer, indices.Length);
        var snapshot = DeferTensorResult<int>(backend, copy.Buffer, indices.Length, shape);
        copy.RelinquishOwnership();
        return snapshot;
    }

    /// <summary>
    /// The indices as numeric floats, the form the float-indexed kernels (take-along-dim) read. Device-resident indices
    /// stored as raw int32 (argmax indices) are converted on the device; their raw bits read as floats would be
    /// denormals that truncate to 0.
    /// </summary>
    private OwnedBuffer GetOrAllocateNumericIndexBuffer(IDirectGpuBackend backend, Tensor<int> indices)
    {
        if (!indices._gpuBufferContainsRawInt32 || !HasResidentIndexStorage(indices))
            return GetOrAllocateBuffer(backend, indices);
        // The capability is resolved before anything is allocated, so a backend without it costs no buffer; a conversion
        // that still fails releases the output before the caller falls back to the CPU.
        var conversion = IndexConversion.Resolve(backend);
        using var raw = GetOrAllocateBuffer(backend, indices);
        var numeric = AllocateOutputBuffer(backend, Math.Max(1, indices.Length));
        try
        {
            conversion.Int32ToFloat(raw.Buffer, numeric.Buffer, indices.Length);
            return numeric;
        }
        catch
        {
            numeric.DisposeAfterQueuedUse(backend);
            throw;
        }
    }

    /// <summary>A host <see cref="Tensor{T}"/> of ids and its device copy, re-uploaded when the host storage version
    /// moves.</summary>
    private sealed class HostIndexDeviceCopy
    {
        internal readonly WeakReference<Tensor<int>> Source;
        internal IGpuBuffer? Buffer;
        internal int Capacity;
        internal object? Storage;
        internal int Version;
        internal HostIndexDeviceCopy(Tensor<int> source) => Source = new WeakReference<Tensor<int>>(source);
    }

    // Keyed weakly by the host index tensor: a copy (and, through its buffer's finalizer, its device memory) lives
    // as long as the tensor - the plan node that captured it.
    private readonly System.Runtime.CompilerServices.ConditionalWeakTable<Tensor<int>, HostIndexDeviceCopy> _hostIndexCopies = new();
    private readonly List<WeakReference<HostIndexDeviceCopy>> _hostIndexCopyList = new();
    private readonly object _hostIndexLock = new();

    /// <summary>
    /// The device copy of host ids <paramref name="indices"/>, uploaded on first use and again only after the host
    /// storage version changed (a constant id table uploads once). A captured step reads it through a stable pointer;
    /// <see cref="RefreshHostIndexDeviceCopiesNow"/> brings every copy up to date before a replay.
    /// </summary>
    private IGpuBuffer GetHostIndexDeviceCopy(IDirectGpuBackend backend, Tensor<int> indices, int upperBound = 0, bool requireUnique = false)
    {
        HostIndexDeviceCopy copy;
        lock (_hostIndexLock)
        {
            if (!_hostIndexCopies.TryGetValue(indices, out copy!))
            {
                // A copy first created inside a capture is not what the replayed graph reads (measured: every replay of
                // a captured fused cross-entropy kept the captured batch's labels). Refuse, so the capture fails and the
                // step runs uncaptured; the resident steps before a capture create the copies it needs.
                if (backend is DirectGpu.IGpuGraphCapture capture && capture.IsStreamCapturing())
                    throw new NotSupportedException(
                        "A host index tensor's device copy cannot be created inside a graph capture: run the step " +
                        "uncaptured first so the copy exists before the capture.");
                copy = new HostIndexDeviceCopy(indices);
                _hostIndexCopies.Add(indices, copy);
                _hostIndexCopyList.RemoveAll(w => !w.TryGetTarget(out var c) || !c.Source.TryGetTarget(out _));
                _hostIndexCopyList.Add(new WeakReference<HostIndexDeviceCopy>(copy));
            }
        }
        // The same checks every later replay makes (IndexReplay): a pre-capture or capture run that accepted duplicate
        // destinations would build a graph whose replays then throw.
        RefreshHostIndexDeviceCopy(backend, copy, indices, upperBound, requireUnique);
        RecordHostIndexBinding(copy, indices, upperBound, requireUnique);
        return copy.Buffer!;
    }

    /// <summary>
    /// Whether no id repeats, without a per-call set (this runs before every replay): a pooled bitset over the ids' range,
    /// or, for a range too sparse for one, a pooled sorted copy.
    /// </summary>
    internal static bool AllDistinct(int[] ids)
    {
        int n = ids.Length;
        if (n < 2) return true;
        int min = ids[0], max = ids[0];
        for (int i = 1; i < n; i++)
        {
            if (ids[i] < min) min = ids[i];
            else if (ids[i] > max) max = ids[i];
        }
        long range = (long)max - min + 1;
        if (range < n) return false;
        if (range <= Math.Max(1L << 16, 64L * n))
        {
            int words = (int)((range + 63) >> 6);
            var bits = System.Buffers.ArrayPool<ulong>.Shared.Rent(words);
            try
            {
                Array.Clear(bits, 0, words);
                for (int i = 0; i < n; i++)
                {
                    long offset = (long)ids[i] - min;
                    ulong mask = 1UL << (int)(offset & 63);
                    ref ulong word = ref bits[offset >> 6];
                    if ((word & mask) != 0) return false;
                    word |= mask;
                }
                return true;
            }
            finally
            {
                System.Buffers.ArrayPool<ulong>.Shared.Return(bits);
            }
        }
        var sorted = System.Buffers.ArrayPool<int>.Shared.Rent(n);
        try
        {
            Array.Copy(ids, sorted, n);
            Array.Sort(sorted, 0, n);
            for (int i = 1; i < n; i++)
                if (sorted[i] == sorted[i - 1]) return false;
            return true;
        }
        finally
        {
            System.Buffers.ArrayPool<int>.Shared.Return(sorted);
        }
    }

    private static void RefreshHostIndexDeviceCopy(IDirectGpuBackend backend, HostIndexDeviceCopy copy, Tensor<int> indices, int upperBound = 0, bool requireUnique = false)
    {
        int n = indices.Length;
        object storage = indices.StorageIdentity;
        int version = indices.GpuCacheVersion;
        lock (copy)
        {
            int[]? data = null;
            if (upperBound > 0 || requireUnique)
            {
                data = indices.ToArray();
                if (requireUnique && !AllDistinct(data))
                    throw new InvalidOperationException("Captured index writes require distinct destinations.");
                for (int i = 0; i < n; i++)
                    if (upperBound > 0 && (data[i] < 0 || data[i] >= upperBound))
                        throw new ArgumentOutOfRangeException(nameof(indices),
                            $"Target ID {data[i]} at position {i} is out of bounds for vocabulary size {upperBound}.");
            }
            if (copy.Buffer is not null && copy.Capacity == n && ReferenceEquals(copy.Storage, storage)
                && copy.Version == version) return;
            if (copy.Buffer is not null && copy.Capacity != n)
                throw new InvalidOperationException("A captured host-index device copy cannot be resized.");
            data ??= indices.ToArray();
            if (copy.Buffer is null)
            {
                var buffer = backend.AllocateIntBuffer(Math.Max(n, 1));
                try
                {
                    if (n > 0) backend.UploadIntBufferInPlace(data, buffer);
                }
                catch
                {
                    DisposeBufferAfterQueuedUse(backend, buffer);
                    throw;
                }
                copy.Buffer = buffer;
                copy.Capacity = n;
            }
            else if (n > 0) backend.UploadIntBufferInPlace(data, copy.Buffer);
            copy.Storage = storage;
            copy.Version = version;
        }
    }

    /// <summary>
    /// Re-uploads every live host-id device copy whose host tensor changed since its last upload. A compiled plan
    /// calls it before each captured replay, outside the capture: the graph reads the copies through baked pointers,
    /// so ids the caller rewrote between steps would otherwise replay with their captured values.
    /// </summary>
    internal void RefreshHostIndexDeviceCopiesNow(IntPtr graphExec = default)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend)) return;
        if (graphExec != IntPtr.Zero)
        {
            RefreshIndexGraphBindings(backend, graphExec);
            return;
        }
        HostIndexDeviceCopy[] copies;
        lock (_hostIndexLock)
        {
            var live = new List<HostIndexDeviceCopy>(_hostIndexCopyList.Count);
            foreach (var w in _hostIndexCopyList)
                if (w.TryGetTarget(out var c)) live.Add(c);
            copies = live.ToArray();
        }
        foreach (var copy in copies)
            if (copy.Source.TryGetTarget(out var source)) RefreshHostIndexDeviceCopy(backend, copy, source);
        RefreshCapturedResidentIndicesNow(backend);
    }

    // Device-resident index tensors a capture read through their own buffer (a captured fused cross-entropy's target
    // ids), with the buffer handle the graph baked. A host write to such a tensor bumps its version; eager steps then
    // re-upload it, but a replay reads the baked buffer, so RefreshCapturedResidentIndicesNow uploads a host-newer
    // tensor into that buffer in place before each replay, as RefreshGraphInputInPlace does for float leaves.
    private sealed class CapturedResidentIndex
    {
        public WeakReference<Tensor<int>> Tensor = null!;
        public IntPtr Handle;
    }
    private readonly List<CapturedResidentIndex> _capturedResidentIndices = new();

    /// <summary>
    /// On a compiled step, for a device-resident int tensor read through its own buffer: uploads a host write into that
    /// buffer (outside a capture) and records the tensor so RefreshHostIndexDeviceCopiesNow repeats it before every
    /// replay. Covers every int consumer (index select, gather, scatter, the fused cross-entropy's labels), since all of
    /// them resolve a resident tensor through GetOrAllocateBuffer.
    /// </summary>
    internal void PrepareResidentIndexForCompiledStep(IDirectGpuBackend backend, Tensor<int> indices)
    {
        // Whole-vector tensors only (the caller checks): a view's device data is a slice of its base's buffer, which
        // the view paths resolve from the base, and its version is not the shared device state's.
        bool capturing = backend is DirectGpu.IGpuGraphCapture capture && capture.IsStreamCapturing();
        if (!capturing) RefreshResidentIndexInPlace(backend, indices, IntPtr.Zero);
        RecordCapturedResidentIndex(indices, capturing);
    }

    /// <summary>Number of live device-resident index tensors recorded for the pre-replay refresh (tests).</summary>
    internal int CapturedResidentIndexCount
    {
        get
        {
            lock (_hostIndexLock)
            {
                int live = 0;
                foreach (var r in _capturedResidentIndices) if (r.Tensor.TryGetTarget(out _)) live++;
                return live;
            }
        }
    }

    // One entry per tensor. The handle is the one a capture read (set only while capturing): a later uncaptured step
    // that sees a different buffer must not overwrite it, or the pre-replay handle check could not catch the graph
    // reading the old buffer. A tensor no capture read keeps a zero handle and is only refreshed, never checked.
    private void RecordCapturedResidentIndex(Tensor<int> indices, bool capturing)
    {
        if (indices._gpuBuffer is not { } buffer || buffer.Handle == IntPtr.Zero) return;
        RecordResidentIndexBinding(indices, buffer.Handle);
        lock (_hostIndexLock)
        {
            _capturedResidentIndices.RemoveAll(r => !r.Tensor.TryGetTarget(out _));
            foreach (var r in _capturedResidentIndices)
                if (r.Tensor.TryGetTarget(out var t) && ReferenceEquals(t, indices))
                {
                    if (capturing) r.Handle = buffer.Handle;
                    return;
                }
            // Zero until a capture reads it: only a handle a graph baked is checked before a replay.
            _capturedResidentIndices.Add(new CapturedResidentIndex
            {
                Tensor = new WeakReference<Tensor<int>>(indices),
                Handle = capturing ? buffer.Handle : IntPtr.Zero,
            });
        }
    }

    internal bool IsCapturedWithBakedHandle(Tensor<int> indices)
    {
        lock (_hostIndexLock)
        {
            foreach (var r in _capturedResidentIndices)
            {
                if (r.Handle != IntPtr.Zero && r.Tensor.TryGetTarget(out var t) && ReferenceEquals(t, indices))
                    return true;
            }
            return false;
        }
    }

    private void RefreshCapturedResidentIndicesNow(IDirectGpuBackend backend)
    {
        CapturedResidentIndex[] entries;
        lock (_hostIndexLock) entries = _capturedResidentIndices.ToArray();
        foreach (var entry in entries)
            if (entry.Tensor.TryGetTarget(out var indices)) RefreshResidentIndexInPlace(backend, indices, entry.Handle);
    }

    /// <summary>
    /// Uploads a device-resident index tensor's host contents into its own device buffer, in place, when a host write
    /// left that buffer stale (its version moved and the host holds the newer values). A compiled resident step reads
    /// the buffer without the eager path's version check, and a replay reads it through a baked pointer: both need it
    /// current before they run. Never inside a capture (a synchronous upload). <paramref name="expectedHandle"/>, when
    /// set, is the buffer a captured graph baked.
    /// </summary>
    private static void RefreshResidentIndexInPlace(IDirectGpuBackend backend, Tensor<int> indices, IntPtr expectedHandle)
    {
        // A graph that read this tensor reads the buffer it baked whether or not the version moved (a re-placement or a
        // pool reassignment need not bump it): check that first.
        if (expectedHandle != IntPtr.Zero && indices._gpuBuffer?.Handle != expectedHandle)
            throw new InvalidOperationException(
                "A device-resident index tensor read by a captured graph was given a new device buffer: the graph " +
                "reads the old one through a baked pointer.");
        int version = indices.GpuCacheVersion;
        if (indices._gpuBufferVersion == version) return;   // the device buffer is current (or newer)
        var host = indices.GetBackingArrayForCacheLookupUnsafe();
        if (host is null || Helpers.HostSync.IsPending(host)) return;   // the device holds the newer values
        if (indices._gpuBuffer is not { } buffer || buffer.Handle == IntPtr.Zero) return;
        var data = indices.GetDataArray();
        if (indices._gpuBufferContainsRawInt32) backend.UploadIntBufferInPlace(data, buffer);
        else backend.UploadBufferInPlace(global::AiDotNet.Tensors.Engines.DirectGpu.DirectGpuEngine.ToFloatArray(data), buffer);
        indices._gpuBufferVersion = version;
    }

    private static bool HasResidentIndexStorage(Tensor<int> indices)
    {
        if (indices.IsGpuResident) return true;
        var backingArray = indices.GetBackingArrayForCacheLookupUnsafe();
        if (backingArray is not null && Helpers.HostSync.IsPending(backingArray)) return true;
        return indices.LazySource is null && indices.DataVector is { } dataVec && Helpers.HostSync.IsPending(dataVec);
    }

    private static OwnedBuffer ConvertNumericIndicesToInt32(
        IDirectGpuBackend backend, IGpuBuffer numericIndices, int length)
    {
        if (backend is not IResidentIndexBackend converter)
            throw new NotSupportedException(
                $"{backend.BackendName} cannot consume resident numeric indices without a host readback.");

        var int32Indices = new OwnedBuffer(
            backend.AllocateIntBuffer(length), ownsBuffer: true);
        try
        {
            converter.ConvertIndicesToInt32(
                numericIndices, int32Indices.Buffer, length);
            return int32Indices;
        }
        catch
        {
            int32Indices.Dispose();
            throw;
        }
    }

    /// <inheritdoc/>
    public override (Tensor<T> Values, Tensor<int> Indices) TensorSort<T>(Tensor<T> input, int axis = -1, bool descending = false)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        int rank = input.Rank;
        int ax = axis < 0 ? axis + rank : axis;
        if (ax >= 0 && ax < rank && TryRecordInferenceSort(input, ax, descending, out var recorded)) return recorded;
        using var __gpuOp = EnterGpuOp();
        // GPU bitonic handles the contiguous last-axis case (torch default); other axes defer to base.
        if (typeof(T) != typeof(float) || ax != rank - 1 || !TryGetBackend(out var backend))
            return base.TensorSort(input, axis, descending);
        try
        {
            int L = input._shape[rank - 1];
            int numRows = L == 0 ? 0 : input.Length / L;
            // The bitonic network carries positions as floats: past MaxFloatExactSortIndexColumns a position (and so the
            // index tie-break that makes the sort stable) is no longer exact, so such rows sort on the host. Decided
            // before any contiguous copy, which the host sort does not need.
            if (numRows == 0 || L > MaxFloatExactSortIndexColumns) return base.TensorSort(input, axis, descending);
            var c = input.IsContiguous ? input : input.Contiguous();
            // Resident: keep the sorted values AND the int indices on the GPU (FinishGpuOp). The index
            // tensor rides as a float buffer (int-as-float); downstream TakeAlongDim/gather reuse it in
            // place (no re-upload) — completing the argsort -> gather int-residency chain.
            using var inputBuffer = GetOrAllocateBuffer(backend, c);
            var (outVal, outIdx) = BitonicSortRowsToBuffers(
                backend, inputBuffer.Buffer, numRows, L, descending);
            var valuesArr = FinishGpuOp<T>(backend, outVal, numRows * L);
            var indicesArr = FinishGpuOp<int>(backend, outIdx, numRows * L);
            var valuesT = new Tensor<T>(valuesArr, (int[])input._shape.Clone());
            var indicesT = new Tensor<int>(indicesArr, (int[])input._shape.Clone());
            return (valuesT, indicesT);
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("ConvertNumericIndicesToInt32", capabilityGap); return base.TensorSort(input, axis, descending); }
    }

    /// <inheritdoc/>
    public override Tensor<int> TensorArgsort<T>(Tensor<T> input, int axis = -1, bool descending = false)
    {
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.MixedElementTypes);

        // Argsort = Sort's indices; the GPU Sort override above carries it.
        var (_, indices) = TensorSort(input, axis, descending);
        return indices;
    }

    Tensor<int> IEngine.ArgSort<T>(Tensor<T> input, int axis, bool descending)
    {
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.MixedElementTypes);
        return TensorArgsort(input, axis, descending);
    }

    private const int TopKChunk = 128;
    // Above this a row is long enough that one thread scanning it is slower than the sort (or the tournament).
    private const int SmallTopKMaxColumns = 1024;
    private int _topKSmallRowsCompleted;
    /// <summary>Number of TensorTopK calls the one-launch small-row kernel served (tests).</summary>
    internal int TopKSmallRowsCompleted => Volatile.Read(ref _topKSmallRowsCompleted);

    private int _topKTournamentsCompleted;

    /// <summary>
    /// Top-k calls on this engine whose rows went through the chunk tournament and came back from the device, for tests
    /// telling that route apart from the full row sort and the CPU fallback.
    /// </summary>
    internal int TopKTournamentsCompleted => Volatile.Read(ref _topKTournamentsCompleted);

    /// <summary>
    /// Exact top-k of each row by a chunk tournament. Each round sorts every TopKChunk-wide chunk (bitonic, indices
    /// co-permuted) and keeps each chunk's best k, so a row shrinks by TopKChunk / k per round. It is exact because an
    /// element in the row's top k has at most k - 1 larger elements in the row, so at most k - 1 in its chunk: it
    /// survives every round. Indices travel with their values, so the survivors carry their original column. Pads are
    /// -inf with index -1, the same contract as <see cref="BitonicSortRowsToBuffers"/>. Returns rows sorted best-first
    /// over their first <paramref name="stride"/> (= TopKChunk) columns. Work: about
    /// log2(C)(log2(C) + 1)/2 compare passes over a geometrically shrinking row, against log2(P)(log2(P) + 1)/2 over
    /// the padded row P for a full sort (P = 65,536 for a 49,152-token vocabulary).
    /// </summary>
    private (OwnedBuffer outVal, OwnedBuffer outIdx) ChunkedTopKRowsToBuffers(
        IDirectGpuBackend backend, IGpuBuffer source, int rows, int columns, int k, out int stride)
    {
        const int C = TopKChunk;
        int n = (columns + C - 1) / C * C;
        // Each buffer goes into its round's owner as it is allocated, so any failure (a partner's allocation, a
        // kernel) disposes everything the round holds; only the final round's pair is handed to the caller.
        using var round = new TopKRoundBuffers();
        round.Values = AllocateOutputBuffer(backend, rows * n);
        round.Indices = AllocateOutputBuffer(backend, rows * n);
        backend.Fill(round.Values.Buffer, float.NegativeInfinity, rows * n);
        backend.CopyRows(source, round.Values.Buffer, columns, n, rows, columns);
        backend.IotaPad(round.Indices.Buffer, columns, n, rows);
        while (true)
        {
            int chunks = n / C;
            for (int size = 2; size <= C; size <<= 1)
                for (int j = size >> 1; j > 0; j >>= 1)
                    backend.BitonicStep(round.Values.Buffer, round.Indices.Buffer, C, size, j, rows * chunks, 1);
            if (chunks == 1)
            {
                stride = C;
                return round.Release();
            }
            int next = chunks * k, nextPad = (next + C - 1) / C * C;
            using (var nextRound = new TopKRoundBuffers())
            {
                nextRound.Values = AllocateOutputBuffer(backend, rows * nextPad);
                nextRound.Indices = AllocateOutputBuffer(backend, rows * nextPad);
                backend.Fill(nextRound.Values.Buffer, float.NegativeInfinity, rows * nextPad);
                backend.Fill(nextRound.Indices.Buffer, -1f, rows * nextPad);
                using (var packed = new TopKRoundBuffers())
                {
                    packed.Values = AllocateOutputBuffer(backend, rows * next);
                    packed.Indices = AllocateOutputBuffer(backend, rows * next);
                    // Best k of every chunk, packed row-major: [rows * chunks, k] == [rows, chunks * k].
                    backend.CopyRows(round.Values.Buffer, packed.Values.Buffer, C, k, rows * chunks, k);
                    backend.CopyRows(round.Indices.Buffer, packed.Indices.Buffer, C, k, rows * chunks, k);
                    backend.CopyRows(packed.Values.Buffer, nextRound.Values.Buffer, next, nextPad, rows, next);
                    backend.CopyRows(packed.Indices.Buffer, nextRound.Indices.Buffer, next, nextPad, rows, next);
                }
                round.TakeFrom(nextRound);
            }
            n = nextPad;
        }
    }

    /// <summary>
    /// The value and index buffers of one tournament round. Disposing releases whatever it still holds, so a round
    /// is released on every path; <see cref="TakeFrom"/> and <see cref="Release"/> move ownership out of it.
    /// </summary>
    private sealed class TopKRoundBuffers : IDisposable
    {
        internal OwnedBuffer Values;
        internal OwnedBuffer Indices;

        /// <summary>Releases this round's buffers and takes <paramref name="next"/>'s, leaving it empty.</summary>
        internal void TakeFrom(TopKRoundBuffers next)
        {
            Dispose();
            (Values, Indices) = next.Release();
        }

        /// <summary>Hands the buffers to the caller; this round no longer releases them.</summary>
        internal (OwnedBuffer values, OwnedBuffer indices) Release()
        {
            var held = (Values, Indices);
            Values = default;
            Indices = default;
            return held;
        }

        public void Dispose()
        {
            Values.Dispose();
            Indices.Dispose();
            Values = default;
            Indices = default;
        }
    }

    Tensor<T> IEngine.TensorTopK<T>(Tensor<T> tensor, int k, int axis, out Tensor<int> indices)
    {
        using var __gpuOp = EnterGpuOp();

        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        int normalizedAxis = axis < 0 ? axis + tensor.Rank : axis;
        // Graph capture records its node in the host implementation (the node replays through this engine).
        // An empty tensor has no rows to sort (an empty last axis would also divide by zero below), and the row sort
        // carries indices as floats, which are exact only up to 2^24: the CPU selection handles both.
        if (Compilation.GraphMode.IsActive || tensor.Length == 0
            || (normalizedAxis >= 0 && normalizedAxis < tensor.Rank && tensor._shape[normalizedAxis] > MaxFloatExactSortIndexColumns))
            return base.TensorTopK(tensor, k, axis, out indices);
        // Last axis of a higher-rank contiguous tensor (e.g. [B, S, V] logits): the same rows-on-device kernel over
        // [outer, V], with the leading shape restored on the outputs.
        if (typeof(T) == typeof(float) && tensor.Rank > 2 && normalizedAxis == tensor.Rank - 1 && k > 0 && tensor.IsContiguous)
        {
            int columns = tensor._shape[normalizedAxis];
            var rowValues = ((IEngine)this).TensorTopK(Reshape(tensor, new[] { tensor.Length / columns, columns }), k, 1, out var rowIndices);
            var outShape = (int[])tensor._shape.Clone();
            outShape[normalizedAxis] = rowValues._shape[1];
            indices = rowIndices.Reshape(outShape);
            return Reshape(rowValues, outShape);
        }
        if (typeof(T) != typeof(float) || tensor.Rank != 2 || normalizedAxis != 1
            || k <= 0 || !tensor.IsContiguous || !TryGetBackend(out var backend))
            return base.TensorTopK(tensor, k, axis, out indices);

        try
        {
            int rows = tensor._shape[0];
            int columns = tensor._shape[1];
            int selected = Math.Min(k, columns);
            using var input = GetOrAllocateBuffer(backend, tensor);
            // Small k over a short row (a router's top-2 of 8): one launch, one thread per row, in the row sort's order.
            if (columns <= SmallTopKMaxColumns && backend is DirectGpu.ISmallTopKRowsBackend small && selected <= small.MaxSmallTopK)
            {
                using var smallValues = AllocateFullyWrittenOutputBuffer(backend, rows * selected);
                using var smallIndices = AllocateFullyWrittenOutputBuffer(backend, rows * selected);
                small.TopKRowsSmall(input.Buffer, smallValues.Buffer, smallIndices.Buffer, rows, columns, selected);
                var smallTop = DeferTensorResult<T>(backend, smallValues.Buffer, rows * selected, new[] { rows, selected });
                smallValues.RelinquishOwnership();
                indices = DeferTensorResult<int>(backend, smallIndices.Buffer, rows * selected, new[] { rows, selected });
                smallIndices.RelinquishOwnership();
                Interlocked.Increment(ref _topKSmallRowsCompleted);
                if (Autodiff.DifferentiableOps.IsRecording<T>())
                {
                    var savedIndices = SnapshotIndices(backend, indices);
                    Autodiff.DifferentiableOps.RecordUnary("TopK", smallTop, tensor,
                        Autodiff.BackwardFunctions<T>.TopKBackward, new object[] { savedIndices, 1 });
                }
                return smallTop;
            }
            // Small k over a long row (LM logits: k = 32 of 49,152): exact chunk tournament instead of sorting the row.
            int sortedStride = columns;
            bool tournament = selected * 2 <= TopKChunk && columns >= 4 * TopKChunk;
            var (sortedValues, sortedIndices) = tournament
                ? ChunkedTopKRowsToBuffers(backend, input.Buffer, rows, columns, selected, out sortedStride)
                : BitonicSortRowsToBuffers(backend, input.Buffer, rows, columns, descending: true);
            using (sortedValues)
            using (sortedIndices)
            {
                // Each output is disposed on failure; once a deferred result owns it, RelinquishOwnership turns the
                // using's Dispose into a no-op.
                using var valueOutput = AllocateFullyWrittenOutputBuffer(backend, rows * selected);
                using var indexOutput = AllocateFullyWrittenOutputBuffer(backend, rows * selected);
                {
                    backend.CopyRows(sortedValues.Buffer, valueOutput.Buffer,
                        sortedStride, selected, rows, selected);
                    backend.CopyRows(sortedIndices.Buffer, indexOutput.Buffer,
                        sortedStride, selected, rows, selected);
                    var topValues = DeferTensorResult<T>(backend, valueOutput.Buffer, rows * selected, new[] { rows, selected });
                    valueOutput.RelinquishOwnership();
                    indices = DeferTensorResult<int>(backend, indexOutput.Buffer, rows * selected, new[] { rows, selected });
                    indexOutput.RelinquishOwnership();
                    if (tournament) Interlocked.Increment(ref _topKTournamentsCompleted);
                    if (Autodiff.DifferentiableOps.IsRecording<T>())
                    {
                        var savedIndices = SnapshotIndices(backend, indices);
                        Autodiff.DifferentiableOps.RecordUnary("TopK", topValues, tensor,
                            Autodiff.BackwardFunctions<T>.TopKBackward, new object[] { savedIndices, 1 });
                    }
                    return topValues;
                }
            }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorArgsort", capabilityGap); return base.TensorTopK(tensor, k, axis, out indices); }
    }

    (Tensor<T> values, Tensor<int> indices) IEngine.TopK<T>(
        Tensor<T> input, int k, int axis, bool largest)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousOutput);
        int normalizedAxis = axis < 0 ? axis + input.Rank : axis;
        if (normalizedAxis < 0 || normalizedAxis >= input.Rank)
            throw new ArgumentException($"Invalid axis {axis} for tensor with {input.Rank} dimensions", nameof(axis));
        if (k > input._shape[normalizedAxis])
            throw new ArgumentException(
                $"k ({k}) cannot be greater than axis size ({input._shape[normalizedAxis]})", nameof(k));

        if (!largest)
            return base.TopK(input, k, axis, largest);

        var values = ((IEngine)this).TensorTopK(input, k, axis, out var indices);
        return (values, indices);
    }

    /// <inheritdoc/>
    public override T TensorMedian<T>(Tensor<T> input)
    {
        BeginHostScalarRead(input);
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Length == 0) throw new ArgumentException("Median requires a non-empty tensor");
        if (typeof(T) != typeof(float) || !ShouldReduceOnDevice(input) || !TryGetBackend(out var backend))
            return base.TensorMedian(input);
        try
        {
            var c = input.IsContiguous ? input : input.Contiguous();
            int L = input.Length;
            using var source = GetOrAllocateBuffer(backend, c);
            var (sortedValues, sortedIndices) = BitonicSortRowsToBuffers(
                backend, source.Buffer, 1, L, descending: false);
            using (sortedValues)
            using (sortedIndices)
                return (T)(object)DownloadScalar(backend, sortedValues.Buffer, (L - 1) / 2);
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorMedian", capabilityGap); return base.TensorMedian(input); }
    }

    /// <inheritdoc/>
    public override (T Value, int Index) TensorKthvalue<T>(Tensor<T> input, int k)
    {
        BeginHostScalarRead(input);
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (k < 1 || k > input.Length) throw new ArgumentOutOfRangeException(nameof(k));
        if (typeof(T) != typeof(float) || !TryGetBackend(out var backend))
            return base.TensorKthvalue(input, k);
        try
        {
            var c = input.IsContiguous ? input : input.Contiguous();
            int L = input.Length;
            using var source = GetOrAllocateBuffer(backend, c);
            var (sortedValues, sortedIndices) = BitonicSortRowsToBuffers(
                backend, source.Buffer, 1, L, descending: false);
            using (sortedValues)
            using (sortedIndices)
            {
                float value = DownloadScalar(backend, sortedValues.Buffer, k - 1);
                int index = checked((int)DownloadScalar(backend, sortedIndices.Buffer, k - 1));
                return ((T)(object)value, index);
            }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorMedian", capabilityGap); return base.TensorKthvalue(input, k); }
    }

    /// <inheritdoc/>
    public override (T Value, int Count) TensorMode<T>(Tensor<T> input)
    {
        BeginHostScalarRead(input);
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Length == 0) throw new ArgumentException("Mode requires a non-empty tensor");
        if (typeof(T) != typeof(float) || input.Length > 16_777_216 ||
            !TryGetBackend(out var backend) || backend is not IModeBackend modeBackend)
            return base.TensorMode(input);
        try
        {
            var c = input.IsContiguous ? input : input.Contiguous();
            int L = input.Length;
            using var source = GetOrAllocateBuffer(backend, c);
            using var output = AllocateOutputBuffer(backend, 2);
            modeBackend.Mode(source.Buffer, output.Buffer, L);
            backend.Synchronize();
            var result = backend.DownloadBuffer(output.Buffer);
            return ((T)(object)result[0], checked((int)result[1]));
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorMode(input);
        }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorTakeAlongDim<T>(Tensor<T> tensor, Tensor<int> indices, int dim)
    {
        // Under GraphMode the CpuEngine op records the compiled node; each replay re-enters here outside
        // graph mode and runs the GPU kernel.
        if (Compilation.GraphMode.IsActive) return base.TensorTakeAlongDim(tensor, indices, dim);
        var result = TensorTakeAlongDimOnGpu(tensor, indices, dim);
        // The CPU op's tape edge, on a result the kernel produced (#1680): without it every input got a zero
        // gradient on the GPU engine. A result the CPU fallback produced already carries the edge.
        if (result.GradFn is null)
        {
            // Binds the tape to this engine, so the backward of a device result runs on the device.
            BindTapeIfRecording<T>();
            Autodiff.DifferentiableOps.RecordUnary("TensorTakeAlongDim", result, tensor, TakeAlongDimDeviceBackward<T>, savedState: new object[] { indices, dim });
        }
        return result;
    }

    // The gradient of a gather is a scatter-add into zeros: dx[outer, idx, inner] += dy[outer, i, inner], the ScatterReduce
    // kernel in sum mode. The host loop of BackwardFunctions.TakeAlongDimBackward downloaded dy and left dx on the host,
    // so the gradient of a gathered [rows x vocabulary] input crossed the bus twice and was accumulated on the host.
    // A second-order backward keeps the CPU function, which records its own differentiable graph.
    private static void TakeAlongDimDeviceBackward<T>(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (!Autodiff.BackwardFunctions<T>.CreatesGraph && engine.TryGet<DirectGpuTensorEngine>(out var gpu)
            && gpu.TryTakeAlongDimBackwardOnDevice(gradOutput, inputs[0], (Tensor<int>)savedState[0], (int)savedState[1]) is { } onDevice)
        {
            DifferentiableOps.AccumulateGrad(grads, inputs[0], onDevice, engine);
            return;
        }
        if (engine.Is<DirectGpuTensorEngine>() && !Autodiff.BackwardFunctions<T>.CreatesGraph)
            GpuLaunchProbe.OnFallback("TensorTakeAlongDim backward: host loop", null);
        Autodiff.BackwardFunctions<T>.TakeAlongDimBackward(gradOutput, inputs, output, savedState, engine, grads);
    }

    private Tensor<T>? TryTakeAlongDimBackwardOnDevice<T>(Tensor<T> gradOutput, Tensor<T> input, Tensor<int> indices, int dim)
    {
        using var __gpuOp = EnterGpuOp();
        int rank = input.Rank;
        int d = dim < 0 ? dim + rank : dim;
        if (typeof(T) != typeof(float) || input.Length == 0 || indices.Length == 0 || d < 0 || d >= rank
            || indices.Rank != rank || gradOutput.Length != indices.Length || !TryGetBackend(out var backend))
            return null;
        for (int k = 0; k < rank; k++)
            if (k != d && indices._shape[k] != input._shape[k]) return null;
        try
        {
            int dstDim = input._shape[d], srcDim = indices._shape[d], n = input.Length;
            int outerSize = 1; for (int k = 0; k < d; k++) outerSize *= input._shape[k];
            int innerSize = 1; for (int k = d + 1; k < rank; k++) innerSize *= input._shape[k];
            var cg = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
            var ci = indices.IsContiguous ? indices : indices.Contiguous();
            using var bufG = GetOrAllocateBuffer(backend, cg);
            using var bufIdx = GetOrAllocateInt32IndexBuffer(backend, ci, originalIndices: indices, upperBound: dstDim);
            // The kernel adds only at the gathered positions, so the output is zeroed first: AllocateOutputBuffer rents
            // from the pool, whose buffers keep an earlier op's values (a repeated step's same-sized gradient doubled dz).
            return DispatchDeferredGpuOp<T>(backend, n, (int[])input._shape.Clone(), output =>
            {
                backend.Fill(output, 0f, n);
                backend.ScatterReduce(output, bufG.Buffer, bufIdx.Buffer, outerSize, srcDim, dstDim, innerSize, 0);
            });
        }
        catch (NotSupportedException ex)
        {
            if (ThrowOnGpuKernelFallback) throw;
            GpuLaunchProbe.OnFallback("TensorTakeAlongDim backward", ex);
            return null;
        }
    }

    private Tensor<T> TensorTakeAlongDimOnGpu<T>(Tensor<T> tensor, Tensor<int> indices, int dim)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        int rank = tensor.Rank;
        int d = dim < 0 ? dim + rank : dim;
        if (typeof(T) != typeof(float) || d < 0 || d >= rank || indices.Rank != rank || !TryGetBackend(out var backend))
            return base.TensorTakeAlongDim(tensor, indices, dim);
        for (int k = 0; k < rank; k++)
            if (k != d && indices._shape[k] != tensor._shape[k])
                return base.TensorTakeAlongDim(tensor, indices, dim);
        // No indices gather nothing; a backend may reject the zero-sized index buffer.
        if (indices.Length == 0) return new Tensor<T>((int[])indices._shape.Clone());

        // Gather along axis d on the device with the new TakeAlongDim kernel: view as
        // [outer, axisIn, inner] / [outer, axisOut, inner]. Indices upload as an int buffer.
        try
        {
            var ct = tensor.IsContiguous ? tensor : tensor.Contiguous();
            var ci = indices.IsContiguous ? indices : indices.Contiguous();
            int axisIn = tensor._shape[d];
            int axisOut = indices._shape[d];
            int outerSize = 1; for (int k = 0; k < d; k++) outerSize *= tensor._shape[k];
            int innerSize = 1; for (int k = d + 1; k < rank; k++) innerSize *= tensor._shape[k];
            int outN = outerSize * axisOut * innerSize;

            using var bufIn = GetOrAllocateBuffer(backend, ct);
            // Indices ride as a FLOAT buffer (int values, cast in-kernel) so a RESIDENT int-index tensor
            // (e.g. from Argsort) is reused in place instead of re-uploaded — the int-residency chain.
            // The kernel reads indices as floats, exact only up to 2^24: a longer axis could select the wrong slot.
            if (axisIn > MaxExactScatterPositions)
                throw new NotSupportedException(
                    $"TensorTakeAlongDim along an axis of {axisIn} exceeds the {MaxExactScatterPositions} indices a float holds exactly.");
            using var bufIdx = GetOrAllocateNumericIndexBuffer(backend, ci);
            var bufOut = AllocateOutputBuffer(backend, outN);
            backend.TakeAlongDim(bufIn.Buffer, bufIdx.Buffer, bufOut.Buffer, outerSize, axisOut, innerSize, axisIn);
            var arr = FinishGpuOp<T>(backend, bufOut, outN);
            return new Tensor<T>(arr, (int[])indices._shape.Clone());
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorTakeAlongDim", capabilityGap); return base.TensorTakeAlongDim(tensor, indices, dim); }
    }

    /// <inheritdoc/>
    public override Tensor<int> TensorSearchSorted<T>(Tensor<T> sortedSequence, Tensor<T> values, bool right = false)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.MixedElementTypes);

        if (sortedSequence is null) throw new ArgumentNullException(nameof(sortedSequence));
        if (values is null) throw new ArgumentNullException(nameof(values));
        if (typeof(T) != typeof(float) || sortedSequence.Rank != 1 || !TryGetBackend(out var backend))
            return base.TensorSearchSorted(sortedSequence, values, right);
        try
        {
            var seq = sortedSequence.IsContiguous ? sortedSequence : sortedSequence.Contiguous();
            var vals = values.IsContiguous ? values : values.Contiguous();
            int seqLen = sortedSequence.Length;
            int nv = values.Length;
            using var bufSeq = GetOrAllocateBuffer(backend, seq);
            using var bufVal = GetOrAllocateBuffer(backend, vals);
            using var bufOut = AllocateOutputBuffer(backend, nv);
            backend.SearchSorted(bufSeq.Buffer, bufVal.Buffer, bufOut.Buffer, seqLen, nv, right ? 1 : 0);
            var result = DeferTensorResult<int>(backend, bufOut.Buffer, nv, values.Shape.ToArray());
            bufOut.RelinquishOwnership();
            return result;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorSearchSorted", capabilityGap); return base.TensorSearchSorted(sortedSequence, values, right); }
    }

    /// <inheritdoc/>
    public override Tensor<int> TensorBucketize<T>(Tensor<T> input, Tensor<T> boundaries, bool right = false)
    {
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.MixedElementTypes);
        return TensorSearchSorted(boundaries, input, right);
    }

    /// <inheritdoc/>
    public new (Tensor<T> X, Tensor<T> Y) TensorMeshgrid<T>(Tensor<T> x, Tensor<T> y)
    {
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (y is null) throw new ArgumentNullException(nameof(y));
        if (x.Rank != 1 || y.Rank != 1) return base.TensorMeshgrid(x, y); // which reads them flattened
        Tensor<T>[] grids = TensorMeshgrid([x, y], "xy");
        return (grids[0], grids[1]);
    }

    (Tensor<T> X, Tensor<T> Y) IEngine.TensorMeshgrid<T>(Tensor<T> x, Tensor<T> y) =>
        TensorMeshgrid(x, y);

    /// <inheritdoc/>
    public override Tensor<T>[] TensorMeshgrid<T>(Tensor<T>[] tensors, string indexing = "ij")
    {
        using var __gpuOp = EnterGpuOp();
        if (tensors is null) throw new ArgumentNullException(nameof(tensors));
        if (tensors.Length == 0) return System.Array.Empty<Tensor<T>>();
        foreach (var t in tensors)
        {
            if (t is null) throw new ArgumentNullException(nameof(tensors));
            if (t.Rank != 1) return base.TensorMeshgrid(tensors, indexing);
        }
        if (indexing != "ij" && indexing != "xy")
            throw new ArgumentException("indexing must be 'ij' or 'xy'");
        if (typeof(T) != typeof(float) || !TryGetBackend(out var backend))
            return base.TensorMeshgrid(tensors, indexing);

        // Each output grid k = input k reshaped onto its output axis (size n_k, 1s elsewhere) then
        // broadcast to the full grid shape — both GPU-resident ops, so the grids stay on the device.
        try
        {
            int d = tensors.Length;
            var outShape = new int[d];
            for (int i = 0; i < d; i++) outShape[i] = tensors[i]._shape[0];
            bool xy = indexing == "xy" && d >= 2;
            if (xy) { int tmp = outShape[0]; outShape[0] = outShape[1]; outShape[1] = tmp; }

            if (d == 2 && !IsTapeActive<T>() &&
                backend is IDirectPtxVisionBackend directPtx &&
                directPtx.CanDirectPtxMeshgrid2D(
                    tensors[0]._shape[0], tensors[1]._shape[0], xy))
            {
                int n0 = tensors[0]._shape[0], n1 = tensors[1]._shape[0];
                int outputLength = checked(n0 * n1);
                using var source0 = GetOrAllocateBuffer(backend, tensors[0]);
                using var source1 = GetOrAllocateBuffer(backend, tensors[1]);
                IGpuBuffer? output0 = null, output1 = null;
                Tensor<T>? direct0 = null, direct1 = null;
                try
                {
                    output0 = backend.AllocateBuffer(outputLength);
                    output1 = backend.AllocateBuffer(outputLength);
                    if (directPtx.TryDirectPtxMeshgrid2DPair(
                            source0.Buffer, source1.Buffer, output0, output1,
                            n0, n1, xy))
                    {
                        direct0 = DeferTensorResult<T>(backend, output0, outputLength, outShape);
                        output0 = null;
                        direct1 = DeferTensorResult<T>(backend, output1, outputLength, outShape);
                        output1 = null;
                        return [direct0, direct1];
                    }
                }
                catch
                {
                    direct0?.Dispose();
                    direct1?.Dispose();
                    throw;
                }
                finally
                {
                    output0?.Dispose();
                    output1?.Dispose();
                }
            }

            // Fused two-grid kernel (#922): one launch instead of two broadcasts. Measured against this composed
            // route at (256, 256) and (1024, 256), both indexings: 1.25-1.48x median on OpenCL and ~2x on HIP, p95
            // lower too, so it clears the >= 1.10x stability gate. Under an active tape the composed route stays so
            // the reshape and broadcast record their gradients.
            if (d == 2 && !IsTapeActive<T>() && backend is IMeshgridBackend fused)
            {
                int n0 = tensors[0]._shape[0], n1 = tensors[1]._shape[0];
                int outputLength = checked(n0 * n1);
                using var source0 = GetOrAllocateBuffer(backend, tensors[0]);
                using var source1 = GetOrAllocateBuffer(backend, tensors[1]);
                IGpuBuffer? output0 = null, output1 = null;
                Tensor<T>? grid0 = null;
                try
                {
                    output0 = backend.AllocateBuffer(outputLength);
                    output1 = backend.AllocateBuffer(outputLength);
                    fused.Meshgrid2DPair(source0.Buffer, source1.Buffer, output0, output1, n0, n1, xy);
                    grid0 = DeferTensorResult<T>(backend, output0, outputLength, outShape);
                    output0 = null;
                    var grid1 = DeferTensorResult<T>(backend, output1, outputLength, outShape);
                    output1 = null;
                    return [grid0, grid1];
                }
                catch
                {
                    grid0?.Dispose();
                    throw;
                }
                finally
                {
                    output0?.Dispose();
                    output1?.Dispose();
                }
            }

            var result = new Tensor<T>[d];
            for (int k = 0; k < d; k++)
            {
                int axis = k;
                if (xy) { if (k == 0) axis = 1; else if (k == 1) axis = 0; }
                var rshape = new int[d];
                for (int i = 0; i < d; i++) rshape[i] = 1;
                rshape[axis] = tensors[k]._shape[0];
                result[k] = TensorBroadcastTo(Reshape(tensors[k], rshape), outShape);
            }
            return result;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorMeshgrid", capabilityGap); return base.TensorMeshgrid(tensors, indexing); }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorKron<T>(Tensor<T> a, Tensor<T> b)
    {
        // Under GraphMode the CpuEngine op records the compiled node; each replay re-enters here outside
        // graph mode and runs the GPU kernel.
        if (Compilation.GraphMode.IsActive) return base.TensorKron(a, b);
        var result = TensorKronOnGpu(a, b);
        // The CPU op's tape edge, on a result the kernel produced (#1680): without it every input got a zero
        // gradient on the GPU engine. A result the CPU fallback produced already carries the edge.
        if (result.GradFn is null)
        {
            // Binds the tape to this engine, so the backward of a device result runs on the device.
            BindTapeIfRecording<T>();
            Autodiff.DifferentiableOps.RecordBinary("TensorKron", result, a, b, Autodiff.BackwardFunctions<T>.KronBackward);
        }
        return result;
    }

    private Tensor<T> TensorKronOnGpu<T>(Tensor<T> a, Tensor<T> b)
    {
        using var __gpuOp = EnterGpuOp();
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        // GPU path handles the classic 2-D Kronecker product; general N-D defers to base.
        if (typeof(T) != typeof(float) || a.Rank != 2 || b.Rank != 2 || !TryGetBackend(out var backend))
            return base.TensorKron(a, b);
        try
        {
            var ca = a.IsContiguous ? a : a.Contiguous();
            var cb = b.IsContiguous ? b : b.Contiguous();
            int am = a._shape[0], an = a._shape[1], bp = b._shape[0], bq = b._shape[1];
            int outN = am * bp * an * bq;
            using var bufA = GetOrAllocateBuffer(backend, ca);
            using var bufB = GetOrAllocateBuffer(backend, cb);
            var bufOut = AllocateOutputBuffer(backend, outN);
            backend.Kron2D(bufA.Buffer, bufB.Buffer, bufOut.Buffer, am, an, bp, bq);
            var arr = FinishGpuOp<T>(backend, bufOut, outN);
            return new Tensor<T>(arr, new[] { am * bp, an * bq });
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorKron", capabilityGap); return base.TensorKron(a, b); }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorHistc<T>(Tensor<T> input, int bins, T min, T max)
    {
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (typeof(T) != typeof(float) || bins <= 0 || !TryGetBackend(out var backend))
            return base.TensorHistc(input, bins, min, max);
        float mn = ToFloatScalar(min), mx = ToFloatScalar(max);
        // min==max means "use the data's own range" — that needs a reduction first, so defer to base.
        if (!(mn < mx))
            return base.TensorHistc(input, bins, min, max);
        try
        {
            var c = input.IsContiguous ? input : input.Contiguous();
            int n = input.Length;
            using var bufIn = GetOrAllocateBuffer(backend, c);
            var bufHist = AllocateFullyWrittenOutputBuffer(backend, bins);
            backend.Fill(bufHist.Buffer, 0f, bins);
            backend.Histc(bufIn.Buffer, bufHist.Buffer, n, bins, mn, mx);
            var arr = FinishGpuOp<T>(backend, bufHist, bins);
            return new Tensor<T>(arr, new[] { bins });
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorHistc", capabilityGap); return base.TensorHistc(input, bins, min, max); }
    }

    /// <summary>
    /// The p the cdist/pdist kernels take: +inf travels as -1, because finite-math compiler flags may assume a float
    /// is never infinite; 0 (count of differing coordinates) passes through. A finite positive p keeps the p-norm
    /// branch even where float cannot hold it: one that underflows becomes the smallest positive float rather than the
    /// count, and one that overflows the largest float rather than the max-norm.
    /// </summary>
    internal static float KernelNormOrder(double p)
    {
        if (double.IsPositiveInfinity(p)) return -1f;
        float f = (float)p;
        if (p > 0 && f < float.Epsilon) return float.Epsilon;   // underflowed to 0: f is never negative here
        return float.IsPositiveInfinity(f) ? float.MaxValue : f;
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorPDist<T>(Tensor<T> input, double p = 2.0)
    {
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        CpuEngine.ValidateNormOrder(p);
        if (typeof(T) != typeof(float) || input.Rank != 2 || input._shape[0] < 2 || !TryGetBackend(out var backend))
            return base.TensorPDist(input, p);
        try
        {
            var c = input.IsContiguous ? input : input.Contiguous();
            int n = input._shape[0], d = input._shape[1];
            int outN = n * (n - 1) / 2;
            using var bufIn = GetOrAllocateBuffer(backend, c);
            var bufOut = AllocateOutputBuffer(backend, outN);
            backend.PDist(bufIn.Buffer, bufOut.Buffer, n, d, KernelNormOrder(p));
            var arr = FinishGpuOp<T>(backend, bufOut, outN);
            var res = new Tensor<T>(arr, new[] { outN });
            // Record against the ORIGINAL input, not the Contiguous() copy, and with the same
            // backward the CPU path uses — otherwise the GPU override silently drops the gradient
            // the CPU engine now provides.
            DifferentiableOps.RecordUnary("TensorPDist", res, input,
                BackwardFunctions<T>.PDistBackward, savedState: new object[] { p });
            return res;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorPDist", capabilityGap); return base.TensorPDist(input, p); }
    }

    /// <inheritdoc/>
    /// <inheritdoc/>
    public override Tensor<T> TensorCDist<T>(Tensor<T> x1, Tensor<T> x2, double p = 2.0)
    {
        using var __gpuOp = EnterGpuOp();
        if (x1 is null) throw new ArgumentNullException(nameof(x1));
        if (x2 is null) throw new ArgumentNullException(nameof(x2));
        CpuEngine.ValidateNormOrder(p);
        // Shapes the host rejects go there for its descriptive error; every float [..., P, M] x [..., R, M] runs here.
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive || x1.Rank < 2 || x2.Rank < 2
            || x1._shape[x1.Rank - 1] != x2._shape[x2.Rank - 1] || !TryGetBackend(out var backend))
            return base.TensorCDist(x1, x2, p);
        // torch.cdist: the leading batch dims broadcast; each output batch reads one matrix of each input.
        var batchShape = CpuEngine.CDistBatchLayout(x1._shape, x2._shape, out var base1, out var base2);
        int m = x1._shape[x1.Rank - 2], n = x2._shape[x2.Rank - 2], d = x1._shape[x1.Rank - 1];
        var outShape = new int[batchShape.Length + 2];
        Array.Copy(batchShape, outShape, batchShape.Length);
        outShape[batchShape.Length] = m;
        outShape[batchShape.Length + 1] = n;
        // An overflowing size throws here, before any buffer is allocated. The copy offsets base * matrix stay inside
        // an input's Length, and bi * pairs inside total, so they cannot overflow once these do not.
        int batches = base1.Length, pairs = checked(m * n), total = checked(batches * pairs);
        int matrix1 = checked(m * d), matrix2 = checked(n * d);
        var leases = new List<OwnedBuffer>();
        try
        {
            Tensor<T> res;
            if (total == 0 || d == 0)
            {
                // No pairs, or pairs of empty vectors (every distance 0): nothing for the kernel to read.
                res = new Tensor<T>(outShape);
            }
            else
            {
                // CPU reference (CpuEngine.Parity210.PNormCross) accumulates in float, as the kernels do.
                var c1 = x1.IsContiguous ? x1 : x1.Contiguous();
                var c2 = x2.IsContiguous ? x2 : x2.Contiguous();
                using var buf1 = GetOrAllocateBuffer(backend, c1);
                using var buf2 = GetOrAllocateBuffer(backend, c2);
                float kernelP = KernelNormOrder(p);
                bool single = batches == 1 && base1[0] == 0 && base2[0] == 0;
                IGpuBuffer Scratch(int size) => RentOpScratch(backend, size, leases);
                var a = single ? buf1.Buffer : Scratch(matrix1);
                var b = single ? buf2.Buffer : Scratch(matrix2);
                var pairOut = single ? null : Scratch(pairs);
                res = DispatchDeferredGpuOp<T>(backend, total, outShape, output =>
                {
                    if (pairOut is null)
                    {
                        backend.CDist(a, b, output, m, n, d, kernelP);
                        return;
                    }
                    // One kernel per output batch over the two matrices it reads; every copy stays on the device.
                    for (int bi = 0; bi < batches; bi++)
                    {
                        backend.Copy(buf1.Buffer, base1[bi] * matrix1, a, 0, matrix1);
                        backend.Copy(buf2.Buffer, base2[bi] * matrix2, b, 0, matrix2);
                        backend.CDist(a, b, pairOut, m, n, d, kernelP);
                        backend.Copy(pairOut, 0, output, bi * pairs, pairs);
                    }
                });
            }
            // Record against the ORIGINAL operands, not the Contiguous() copies.
            DifferentiableOps.RecordBinary("TensorCDist", res, x1, x2,
                BackwardFunctions<T>.CDistBackward, savedState: new object[] { p });
            return res;
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback("TensorCDist", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorCDist(x1, x2, p);
        }
        finally
        {
            foreach (var lease in leases) lease.DisposeAfterQueuedUse(backend);
        }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorPut<T>(Tensor<T> tensor, Tensor<int> indices, Tensor<T> source)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        if (source is null) throw new ArgumentNullException(nameof(source));
        if (indices.Length != source.Length)
            throw new ArgumentException("indices and source must have the same element count");
        // NOTE: deliberately does NOT bail on IsTapeActive — the tape node is recorded below with the
        // same backward and saved state CpuEngine uses, so the kernel stays live during training.
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive
            || !TryGetBackend(out var backend))
            return base.TensorPut(tensor, indices, source);
        try
        {
            var ct = tensor.IsContiguous ? tensor : tensor.Contiguous();
            var cs = source.IsContiguous ? source : source.Contiguous();
            var ci = indices.IsContiguous ? indices : indices.Contiguous();
            int n = tensor.Length, count = indices.Length;
            if (!HasResidentIndexStorage(ci))
            {
                using var indexDataLease = ci.LeaseReadMemory();
                var indexData = ReadOnlyKernelArray.Of(indexDataLease.Memory);
                for (int i = 0; i < count; i++)
                    if (indexData[i] < 0 || indexData[i] >= n)
                        throw new IndexOutOfRangeException(
                            $"indices[{i}]={indexData[i]} out of range for flattened length {n}");
            }
            using var bufIn = GetOrAllocateBuffer(backend, ct);
            using var bufSrc = GetOrAllocateBuffer(backend, cs);
            using var bufIdx = GetOrAllocateInt32IndexBuffer(backend, ci, originalIndices: indices, upperBound: n);
            var putResult = DispatchDeferredGpuOp<T>(backend, n, (int[])tensor._shape.Clone(), output =>
            {
                backend.Copy(bufIn.Buffer, output, n);
                backend.IndexWrite(output, bufIdx.Buffer, bufSrc.Buffer, 0f, mode: 0,
                    outerSize: 1, idxAxis: count, innerSize: 1, dstAxis: n);
            });
            // Same node CpuEngine.TensorPut records. Read the flattened indices off the CONTIGUOUS copy:
            // the backward needs the same flat positions the kernel wrote to, and a non-contiguous
            // `indices` would flatten in a different order.
            //
            // Guarded on IsTapeActive because GetFlattenedData FORCES A DOWNLOAD of device-resident
            // indices. Doing it unconditionally cost a device-to-host round trip on every call and broke
            // GpuCpuConsistencyTests.ResidentIndices_WriteOperationsStayOnDeviceAndPreserveOrdering.
            if (IsTapeActive<T>())
            {
                DifferentiableOps.RecordBinary(
                    "TensorPut", putResult, tensor, source,
                    BackwardFunctions<T>.PutBackward,
                    savedState: new object[] { ci.ReadFlattened().ToArray() });
            }
            return putResult;
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorPut(tensor, indices, source);
        }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorMaskedScatter<T>(Tensor<T> tensor, Tensor<Bit> mask, Tensor<T> source)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (mask is null) throw new ArgumentNullException(nameof(mask));
        if (source is null) throw new ArgumentNullException(nameof(source));
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive
            || !ShapesEqual(tensor._shape, mask._shape) || tensor.Length > 16_777_216
            || !TryGetBackend(out var backend) || backend is not INonzeroBackend compaction)
            return base.TensorMaskedScatter(tensor, mask, source);
        try
        {
            var cm = mask.IsContiguous ? mask : mask.Contiguous();
            int n = tensor.Length;
            var ct = tensor.IsContiguous ? tensor : tensor.Contiguous();
            var cs = source.IsContiguous ? source : source.Contiguous();
            if (TryCountHostMask(cm, out int hostCount) && hostCount > source.Length)
                throw new ArgumentException("source has fewer elements than mask-true count", nameof(source));
            using var bufIdx = CompactMaskPositions(backend, compaction, cm, n, out int count);
            if (count > source.Length)
                throw new ArgumentException("source has fewer elements than mask-true count", nameof(source));

            using var bufIn = GetOrAllocateBuffer(backend, ct);
            using var bufSrc = GetOrAllocateBuffer(backend, cs);
            var result = DispatchDeferredGpuOp<T>(backend, n, (int[])tensor._shape.Clone(), output =>
            {
                backend.Copy(bufIn.Buffer, output, n);
                if (bufIdx is { } positions)
                    backend.IndexWrite(output, positions.Buffer, bufSrc.Buffer, 0f, mode: 0,
                        outerSize: 1, idxAxis: count, innerSize: 1, dstAxis: n);
            });
            // Same node and saved state CpuEngine records.
            Autodiff.DifferentiableOps.RecordBinary("TensorMaskedScatter", result, tensor, source,
                Autodiff.BackwardFunctions<T>.MaskedScatterBackward, savedState: new object[] { mask });
            return result;
        }
        catch (ArgumentException ex) when (ex.ParamName == nameof(source)) { throw; }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorMaskedScatter(tensor, mask, source);
        }
    }

    /// <summary>
    /// Flat positions of the mask's true elements, in row-major order, as an int32 device buffer (null when
    /// there are none). The count comes from the host mask when it is on the host, so a resident mask is the
    /// only case that reads the count back.
    /// </summary>
    private OwnedBuffer? CompactMaskPositions(IDirectGpuBackend backend, INonzeroBackend compaction,
        Tensor<Bit> mask, int n, out int count)
    {
        bool countKnown = TryCountHostMask(mask, out count);
        using var maskBuffer = GetOrAllocateBuffer(backend, mask);
        using var strideBuffer = backend.AllocateIntBuffer(new[] { 1 });
        using var indexCapacity = AllocateOutputBuffer(backend, n);
        using var countBuffer = AllocateOutputBuffer(backend, 1);
        compaction.Nonzero(maskBuffer.Buffer, strideBuffer, indexCapacity.Buffer,
            countBuffer.Buffer, n, rank: 1);
        if (!countKnown)
            count = checked((int)DownloadScalar(backend, countBuffer.Buffer));
        if (count < 0 || count > n)
            throw new InvalidOperationException(
                $"GPU masked-scatter returned invalid count {count} for input length {n}.");
        return count == 0 ? null : ConvertNumericIndicesToInt32(backend, indexCapacity.Buffer, count);
    }

    /// <summary>
    /// masked_scatter backward on the device: the input gradient is <paramref name="gradOutput"/> with the masked
    /// positions zeroed, and the source gradient gathers <paramref name="gradOutput"/> at those positions into the
    /// first <c>count</c> source elements (the rest stay zero). Null when the device path cannot take it.
    /// </summary>
    internal (Tensor<T> InputGrad, Tensor<T> SourceGrad)? TryMaskedScatterBackwardOnDevice<T>(
        Tensor<T> gradOutput, Tensor<Bit> mask, int[] sourceShape)
    {
        using var __gpuOp = EnterGpuOp();
        int n = gradOutput.Length;
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive || mask.Length != n || n > 16_777_216
            || !TryGetBackend(out var backend) || backend is not INonzeroBackend compaction
            || backend is not IResidentIndexBackend indexBackend)
            return null;
        try
        {
            int sourceLength = 1;
            for (int i = 0; i < sourceShape.Length; i++) sourceLength = checked(sourceLength * sourceShape[i]);
            var cm = mask.IsContiguous ? mask : mask.Contiguous();
            var upstream = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
            using var bufIdx = CompactMaskPositions(backend, compaction, cm, n, out int count);
            if (count > sourceLength) return null;
            using var bufG = GetOrAllocateBuffer(backend, upstream);
            var inputGrad = DispatchDeferredGpuOp<T>(backend, n, (int[])gradOutput._shape.Clone(), output =>
            {
                backend.Copy(bufG.Buffer, output, n);
                if (bufIdx is { } positions)
                    backend.IndexWrite(output, positions.Buffer, bufG.Buffer, 0f, mode: 1,
                        outerSize: 1, idxAxis: count, innerSize: 1, dstAxis: n);
            });
            var sourceGrad = DispatchDeferredGpuOp<T>(backend, sourceLength, (int[])sourceShape.Clone(), output =>
            {
                backend.Fill(output, 0f, sourceLength);
                if (bufIdx is { } positions)
                    indexBackend.IndexSelect(bufG.Buffer, positions.Buffer, output, 1, n, count, 1);
            });
            return (inputGrad, sourceGrad);
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
    }
    /// <inheritdoc/>
    public override Tensor<T> TensorScatterReduce<T>(
        Tensor<T> tensor, int dim, Tensor<int> indices, Tensor<T> source, ScatterReduceMode mode, bool includeSelf = true)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);

        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        if (source is null) throw new ArgumentNullException(nameof(source));
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        int rank = tensor.Rank;
        int d = dim < 0 ? dim + rank : dim;
        // kernel modes: 0=sum,1=prod,2=amax,3=amin. Mean / includeSelf=false defer to base.
        int kmode = mode switch
        {
            ScatterReduceMode.Sum => 0,
            ScatterReduceMode.Prod => 1,
            ScatterReduceMode.AMax => 2,
            ScatterReduceMode.AMin => 3,
            _ => -1,
        };
        // NOTE: deliberately does NOT bail on IsTapeActive — the tape node is recorded below with the
        // same backward and saved state CpuEngine uses, so the kernel stays live during training.
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive
            || !includeSelf || kmode < 0 || d < 0 || d >= rank
            || indices.Rank != rank || !ShapesEqual(indices._shape, source._shape) || !TryGetBackend(out var backend))
            return base.TensorScatterReduce(tensor, dim, indices, source, mode, includeSelf);
        for (int k = 0; k < rank; k++)
            if (k != d && source._shape[k] != tensor._shape[k])
                return base.TensorScatterReduce(tensor, dim, indices, source, mode, includeSelf);
        try
        {
            int dstDim = tensor._shape[d], srcDim = source._shape[d], n = tensor.Length;
            int outerSize = 1; for (int k = 0; k < d; k++) outerSize *= tensor._shape[k];
            int innerSize = 1; for (int k = d + 1; k < rank; k++) innerSize *= tensor._shape[k];
            var ct = tensor.IsContiguous ? tensor : tensor.Contiguous();
            var cs = source.IsContiguous ? source : source.Contiguous();
            var ci = indices.IsContiguous ? indices : indices.Contiguous();
            using var bufIn = GetOrAllocateBuffer(backend, ct);
            using var bufSrc = GetOrAllocateBuffer(backend, cs);
            using var bufIdx = GetOrAllocateInt32IndexBuffer(backend, ci, originalIndices: indices, upperBound: dstDim);
            var scatterResult = DispatchDeferredGpuOp<T>(backend, n, (int[])tensor._shape.Clone(), output =>
            {
                backend.Copy(bufIn.Buffer, output, n);
                backend.ScatterReduce(output, bufSrc.Buffer, bufIdx.Buffer, outerSize, srcDim, dstDim, innerSize, kmode);
            });
            // Same node CpuEngine.TensorScatterReduce records, with the normalised dim and the flattened
            // indices taken off the contiguous copy so they match what the kernel consumed. Guarded on
            // IsTapeActive because GetFlattenedData forces a download of device-resident indices.
            if (IsTapeActive<T>())
            {
                DifferentiableOps.RecordBinary(
                    "TensorScatterReduce", scatterResult, tensor, source,
                    BackwardFunctions<T>.ScatterReduceBackward,
                    savedState: new object[] { d, ci.ReadFlattened().ToArray(), (int)mode, includeSelf });
            }
            return scatterResult;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorScatterReduce", capabilityGap); return base.TensorScatterReduce(tensor, dim, indices, source, mode, includeSelf); }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorIndexPut<T>(
        Tensor<T> tensor, Tensor<int>[] indices, Tensor<T> source, bool accumulate = false)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);

        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        if (source is null) throw new ArgumentNullException(nameof(source));
        int rank = tensor.Rank;
        // NOTE: deliberately does NOT bail on IsTapeActive — the tape node is recorded below with the
        // same backward and saved state CpuEngine uses, so the kernel stays live during training.
        if (typeof(T) != typeof(float) || accumulate || Compilation.GraphMode.IsActive
            || indices.Length != rank || tensor.Length > 16_777_216 || !TryGetBackend(out var backend))
            return base.TensorIndexPut(tensor, indices, source, accumulate);

        try
        {
            int count = indices.Length == 0 ? 0 : indices[0].Length;
            if (source.Length != count)
                return base.TensorIndexPut(tensor, indices, source, accumulate);
            var contiguousIndices = new Tensor<int>[rank];
            for (int axis = 0; axis < rank; axis++)
            {
                if (indices[axis] is null || indices[axis].Rank != 1 || indices[axis].Length != count)
                    return base.TensorIndexPut(tensor, indices, source, accumulate);
                contiguousIndices[axis] = indices[axis].IsContiguous
                    ? indices[axis]
                    : (Tensor<int>)indices[axis].Contiguous();
            }

            for (int axis = 0; axis < rank; axis++)
            {
                if (HasResidentIndexStorage(contiguousIndices[axis])) continue;
                var indexData = ReadOnlyKernelArray.Of(contiguousIndices[axis].ReadFlattened());
                for (int i = 0; i < count; i++)
                {
                    int index = indexData[i];
                    if (index < 0 || index >= tensor.Shape._dims[axis])
                        throw new IndexOutOfRangeException(
                            $"indices[{axis}][{i}]={index} out of range for axis size {tensor.Shape._dims[axis]}");
                }
            }

            var ct = tensor.IsContiguous ? tensor : tensor.Contiguous();
            var cs = source.IsContiguous ? source : source.Contiguous();
            using var inputBuffer = GetOrAllocateBuffer(backend, ct);

            // CpuEngine saves the RESOLVED flat destination positions so the backward need not redo the
            // index arithmetic. The kernel below computes those positions on the DEVICE, so recompute
            // them host-side for the tape — guarded on IsTapeActive so inference pays nothing, and using
            // the same row-major strides over tensor.Shape that CpuEngine.TensorIndexPut uses.
            // ONE stride vector for both the device positions computed below and the host positions the
            // backward needs. They were two independently written loops: the kernel writes at the
            // device-computed cells while IndexPutBackward credits the host-computed ones, so any drift
            // between them is a silently wrong gradient rather than an error.
            var rowMajorStrides = new int[rank];
            int strideAcc = 1;
            for (int axis = rank - 1; axis >= 0; axis--)
            {
                rowMajorStrides[axis] = strideAcc;
                strideAcc = checked(strideAcc * tensor._shape[axis]);
            }

            int[] ResolvePositions()
            {
                var strides = rowMajorStrides;
                var positions = new int[count];
                for (int axis = 0; axis < rank; axis++)
                {
                    var axisData = ReadOnlyKernelArray.Of(contiguousIndices[axis].ReadFlattened());
                    for (int i = 0; i < count; i++) positions[i] += axisData[i] * strides[axis];
                }
                return positions;
            }

            if (count == 0)
            {
                var emptyResult = DispatchDeferredGpuOp<T>(backend, tensor.Length,
                    (int[])tensor._shape.Clone(), output =>
                        backend.Copy(inputBuffer.Buffer, output, tensor.Length));
                // No positions written, so the gradient is identity wrt tensor and empty wrt source.
                DifferentiableOps.RecordBinary(
                    "TensorIndexPut", emptyResult, tensor, source,
                    BackwardFunctions<T>.IndexPutBackward,
                    savedState: new object[] { System.Array.Empty<int>(), accumulate });
                return emptyResult;
            }

            using var sourceBuffer = GetOrAllocateBuffer(backend, cs);
            var indexBuffers = new OwnedBuffer[rank];
            int allocatedIndexBuffers = 0;
            try
            {
                for (int axis = 0; axis < rank; axis++)
                {
                    indexBuffers[axis] = GetOrAllocateBuffer(backend, contiguousIndices[axis]);
                    allocatedIndexBuffers++;
                }

                using var flatPositions = AllocateFullyWrittenOutputBuffer(backend, count);
                using var scaledAxis = AllocateOutputBuffer(backend, count);
                backend.Fill(flatPositions.Buffer, 0f, count);
                for (int axis = rank - 1; axis >= 0; axis--)
                {
                    backend.Scale(indexBuffers[axis].Buffer, scaledAxis.Buffer, rowMajorStrides[axis], count);
                    backend.Add(flatPositions.Buffer, scaledAxis.Buffer, flatPositions.Buffer, count);
                }

                using var nativePositions = ConvertNumericIndicesToInt32(
                    backend, flatPositions.Buffer, count);
                var indexPutResult = DispatchDeferredGpuOp<T>(backend, tensor.Length,
                    (int[])tensor._shape.Clone(), output =>
                    {
                        backend.Copy(inputBuffer.Buffer, output, tensor.Length);
                        backend.IndexWrite(output, nativePositions.Buffer, sourceBuffer.Buffer,
                            0f, mode: 0, outerSize: 1, idxAxis: count, innerSize: 1,
                            dstAxis: tensor.Length);
                    });
                // Same node CpuEngine.TensorIndexPut records.
                if (IsTapeActive<T>())
                {
                    DifferentiableOps.RecordBinary(
                        "TensorIndexPut", indexPutResult, tensor, source,
                        BackwardFunctions<T>.IndexPutBackward,
                        savedState: new object[] { ResolvePositions(), accumulate });
                }
                return indexPutResult;
            }
            finally
            {
                for (int i = 0; i < allocatedIndexBuffers; i++) indexBuffers[i].Dispose();
            }
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorIndexPut(tensor, indices, source, accumulate);
        }
    }

    /// <summary>
    /// Slice backward on the device: a zero tensor of <paramref name="inputShape"/> with <paramref name="gradOutput"/>
    /// written at <paramref name="start"/>. The host version pulled the whole upstream gradient back
    /// (GetFlattenedData) - a sync per step and, inside a whole-step capture, CUDA 900. Zero-fill (a memset) and
    /// row copies are both capture-safe. Null when the device path cannot run.
    /// </summary>
    internal Tensor<T>? TrySliceBackwardOnDevice<T>(Tensor<T> gradOutput, int[] inputShape, int[] start)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive || !TryGetBackend(out var backend))
            return null;
        int rank = inputShape.Length;
        if (rank == 0 || gradOutput.Rank != rank || start.Length != rank) return null;
        for (int d = 0; d < rank; d++)
            if (start[d] < 0 || start[d] + gradOutput._shape[d] > inputShape[d]) return null;
        try
        {
            int total = 1; for (int d = 0; d < rank; d++) total = checked(total * inputShape[d]);
            // GetOrAllocateBuffer gathers strided views on the device. Calling
            // Contiguous here would download broadcast/strided adjoints first.
            var source = gradOutput;
            int rowSize = source._shape[rank - 1];
            int rowCount = rowSize == 0 ? 0 : source.Length / rowSize;
            var sourceShape = (int[])source._shape.Clone();
            using var sourceBuffer = GetOrAllocateBuffer(backend, source);
            var rect = rank <= RectSliceLimits.MaxRank ? backend as IRectSliceKernels : null;
            // The explicit zero Fill below covers the whole output, so the allocation need not zero it as well.
            return DispatchDeferredGpuOp<T>(backend, total, (int[])inputShape.Clone(), output =>
            {
                backend.Fill(output, 0f, total);
                // One scatter launch instead of one device copy per contiguous row (see TryDeviceRectSlice).
                if (rect is not null)
                {
                    rect.RectSlice(output, sourceBuffer.Buffer, inputShape, start, sourceShape, scatter: true);
                    return;
                }
                for (int row = 0; row < rowCount; row++)
                {
                    int remaining = row;
                    int destinationOffset = start[rank - 1];
                    int stride = inputShape[rank - 1];
                    for (int axis = rank - 2; axis >= 0; axis--)
                    {
                        int sourceIndex = remaining % sourceShape[axis];
                        remaining /= sourceShape[axis];
                        destinationOffset += (start[axis] + sourceIndex) * stride;
                        stride *= inputShape[axis];
                    }
                    backend.Copy(sourceBuffer.Buffer, row * rowSize, output, destinationOffset, rowSize);
                }
            }, fullyWritten: true);
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
    }

    /// <summary>
    /// The adjoint of <c>TensorNarrow</c> on the device: a zero tensor of <paramref name="inputShape"/> with
    /// <paramref name="gradOutput"/> copied into positions [start, start+length) of <paramref name="dim"/>.
    /// </summary>
    /// <remarks>
    /// NarrowBackward built this with host spans, so a resident gradient was DOWNLOADED on every narrow in the
    /// graph and the input gradient came back as a host tensor — which then kept the grad-accumulation in-place
    /// add off its resident path too (measured in AutoformerModel training: RentZeroed + DtoH per sample). Here
    /// the output is zero-filled on the device and each contiguous outer slab is one device-to-device copy: no
    /// host array, no upload, no download. Null when the device path cannot take it, so the caller falls back.
    /// </remarks>
    internal Tensor<T>? TryNarrowBackwardOnDevice<T>(Tensor<T> gradOutput, int[] inputShape, int dim, int start, int length)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive || !TryGetBackend(out var backend))
            return null;
        try
        {
            int rank = inputShape.Length;
            int n = 1; for (int k = 0; k < rank; k++) n *= inputShape[k];
            int dimSize = inputShape[dim];
            int outerSize = 1; for (int k = 0; k < dim; k++) outerSize *= inputShape[k];
            int innerSize = 1; for (int k = dim + 1; k < rank; k++) innerSize *= inputShape[k];
            int copyLength = checked(length * innerSize);
            if (gradOutput.Length != checked(outerSize * copyLength)) return null;
            using var bufSrc = GetOrAllocateBuffer(backend, gradOutput);
            var rect = backend as IRectSliceKernels;
            int dstRowCols = checked(dimSize * innerSize);
            int dstColStart = checked(start * innerSize);
            // Pools on OpenCL and other backends may return arbitrary old values.
            // Clear on device before the partial scatter; request uninitialized
            // storage so capture-aware allocators do not clear the output twice.
            return DispatchDeferredGpuOp<T>(backend, n, (int[])inputShape.Clone(), output =>
            {
                backend.Fill(output, 0f, n);
                if (copyLength == 0 || outerSize == 0)
                    return;
                if (outerSize == 1)
                {
                    backend.Copy(bufSrc.Buffer, 0, output, dstColStart, copyLength);
                    return;
                }
                if (rect is not null)
                {
                    // Collapse arbitrary rank into 2D [outerSize, dimSize * innerSize] so one RectSlice scatter
                    // kernel handles all outer slabs across all 6 backends instead of outerSize DtoD copy launches.
                    rect.RectSlice(
                        output,
                        bufSrc.Buffer,
                        new[] { outerSize, dstRowCols },
                        new[] { 0, dstColStart },
                        new[] { outerSize, copyLength },
                        scatter: true);
                    return;
                }
                for (int outer = 0; outer < outerSize; outer++)
                    backend.Copy(bufSrc.Buffer, outer * copyLength,
                        output, checked((outer * dimSize + start) * innerSize), copyLength);
            }, fullyWritten: true);
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
    }

    /// <summary>
    /// Input gradient of index_copy / index_fill on the device: <paramref name="gradOutput"/> with the positions the
    /// forward overwrote along <paramref name="axis"/> set to zero, using the same IndexWrite kernel as the forward.
    /// Null when the device path cannot take it, so the caller falls back to the host loop.
    /// </summary>
    internal Tensor<T>? TryIndexWriteInputGradOnDevice<T>(Tensor<T> gradOutput, int axis, Tensor<int> indices)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryIndexAxisGeometry(gradOutput, axis, indices, out int outer, out int axisSize, out int inner)
            || !TryGetBackend(out var backend))
            return null;
        try
        {
            int n = gradOutput.Length;
            var upstream = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
            var ci = indices.IsContiguous ? indices : indices.Contiguous();
            using var bufG = GetOrAllocateBuffer(backend, upstream);
            using var bufIdx = GetOrAllocateInt32IndexBuffer(backend, ci, originalIndices: indices, upperBound: axisSize);
            return DispatchDeferredGpuOp<T>(backend, n, (int[])gradOutput._shape.Clone(), output =>
            {
                backend.Copy(bufG.Buffer, output, n);
                backend.IndexWrite(output, bufIdx.Buffer, bufG.Buffer, 0f, mode: 1,
                    outer, indices.Length, inner, axisSize);
            });
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
    }

    /// <summary>
    /// Source gradient of index_copy on the device: <paramref name="gradOutput"/> gathered along
    /// <paramref name="axis"/> at <paramref name="indices"/>, with the <paramref name="overwritten"/> positions (a later
    /// duplicate index replaced their write; the forward is last-write-wins) zeroed. Null when the device path cannot
    /// take it.
    /// </summary>
    internal Tensor<T>? TryIndexCopySourceGradOnDevice<T>(Tensor<T> gradOutput, int axis, Tensor<int> indices,
        int[] overwritten)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryIndexAxisGeometry(gradOutput, axis, indices, out int outer, out int axisSize, out int inner)
            || !TryGetBackend(out var backend) || backend is not IResidentIndexBackend indexBackend)
            return null;
        try
        {
            int ax = axis < 0 ? axis + gradOutput.Rank : axis;
            var upstream = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
            var ci = indices.IsContiguous ? indices : indices.Contiguous();
            var shape = (int[])gradOutput._shape.Clone();
            shape[ax] = indices.Length;
            using var bufG = GetOrAllocateBuffer(backend, upstream);
            using var bufIdx = GetOrAllocateInt32IndexBuffer(backend, ci, originalIndices: indices, upperBound: axisSize);
            using var bufOverwritten = overwritten.Length == 0
                ? default
                : new OwnedBuffer(backend.AllocateIntBuffer(overwritten), ownsBuffer: true);
            return DispatchDeferredGpuOp<T>(backend, checked(outer * indices.Length * inner), shape, output =>
            {
                indexBackend.IndexSelect(bufG.Buffer, bufIdx.Buffer, output, outer, axisSize, indices.Length, inner);
                if (overwritten.Length > 0)
                    backend.IndexWrite(output, bufOverwritten.Buffer, output, 0f, mode: 1,
                        outer, overwritten.Length, inner, indices.Length);
            });
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
    }

    private static bool TryIndexAxisGeometry<T>(Tensor<T> tensor, int axis, Tensor<int> indices,
        out int outer, out int axisSize, out int inner)
    {
        outer = axisSize = inner = 0;
        int rank = tensor.Rank;
        int ax = axis < 0 ? axis + rank : axis;
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive || ax < 0 || ax >= rank
            || indices.Rank != 1)
            return false;
        outer = 1; for (int k = 0; k < ax; k++) outer *= tensor._shape[k];
        inner = 1; for (int k = ax + 1; k < rank; k++) inner *= tensor._shape[k];
        axisSize = tensor._shape[ax];
        return true;
    }

    /// <summary>
    /// PadNd backward on the device: every output gradient element is scatter-added into the input offset the
    /// forward read it from (<see cref="Autodiff.BackwardFunctions{T}.PadNdSourceMap"/>, shared with the host
    /// loop). Constant-mode fill positions are routed to one extra dump slot past the end, which is dropped.
    /// Null when the device path cannot take it, so the caller falls back to the host loop.
    /// </summary>
    internal Tensor<T>? TryPadNdBackwardOnDevice<T>(Tensor<T> gradOutput, int[] inputShape, int[] pad, PadMode mode)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive || inputShape.Length == 0
            || !TryGetBackend(out var backend))
            return null;
        try
        {
            int n = 1;
            for (int i = 0; i < inputShape.Length; i++) n = checked(n * inputShape[i]);
            var map = Autodiff.BackwardFunctions<T>.PadNdSourceMap(inputShape, gradOutput._shape, pad, mode);
            if (map.Length != gradOutput.Length || n == 0) return null;
            for (int k = 0; k < map.Length; k++)
                if (map[k] < 0) map[k] = n;
            var upstream = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
            using var bufG = GetOrAllocateBuffer(backend, upstream);
            using var bufMap = new OwnedBuffer(backend.AllocateIntBuffer(map), ownsBuffer: true);
            int outLength = map.Length;
            return DispatchDeferredGpuOp<T>(backend, n, (int[])inputShape.Clone(), output =>
            {
                using var accumulator = AllocateStreamOrderedScratch(backend, checked(n + 1));
                backend.Fill(accumulator, 0f, n + 1);
                backend.ScatterAdd(bufG.Buffer, bufMap.Buffer, accumulator, outLength, n + 1);
                backend.Copy(accumulator, output, n);
            });
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
    }

    /// <summary>
    /// AdaptiveAvgPool2D backward on the device. Adaptive average pooling is separable — each output cell averages
    /// a row window times a column window, and its area is the product of the two lengths — so the input gradient
    /// of every [H, W] plane is <c>A_Hᵀ · dY · A_W</c>, where <c>A_H[oh, ih] = 1 / hLen(oh)</c> inside the window and
    /// zero outside (likewise <c>A_W</c>). Overlapping windows add, exactly as the host loop's accumulation does.
    /// Null when the device path cannot take it, so the caller falls back to the host loop.
    /// </summary>
    internal Tensor<T>? TryAdaptiveAvgPool2DBackwardOnDevice<T>(Tensor<T> gradOutput, int[] inputShape,
        int outH, int outW)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive || inputShape.Length != 4
            || !TryGetBackend(out var backend))
            return null;
        try
        {
            int planes = checked(inputShape[0] * inputShape[1]);
            int inH = inputShape[2], inW = inputShape[3];
            if (gradOutput.Length != checked(planes * outH * outW)) return null;
            var upstream = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
            using var bufG = GetOrAllocateBuffer(backend, upstream);
            var rowPool = new OwnedBuffer(CachedAdaptivePoolMatrix(backend, inH, outH), ownsBuffer: false);
            var colPool = new OwnedBuffer(CachedAdaptivePoolMatrix(backend, inW, outW), ownsBuffer: false);
            int total = checked(planes * inH * inW);
            return DispatchDeferredGpuOp<T>(backend, total, (int[])inputShape.Clone(), output =>
            {
                using var right = AllocateStreamOrderedScratch(backend, checked(planes * outH * inW));
                using var rightT = AllocateStreamOrderedScratch(backend, checked(planes * inW * outH));
                using var planesT = AllocateStreamOrderedScratch(backend, total);
                // dY · A_W : [planes*outH, outW] x [outW, inW]
                backend.Gemm(bufG.Buffer, colPool.Buffer, right, planes * outH, inW, outW);
                // (A_Hᵀ · R)ᵀ = Rᵀ · A_H per plane, so transpose, multiply by A_H, transpose back.
                backend.BatchedTranspose(right, rightT, planes, outH, inW);
                backend.Gemm(rightT, rowPool.Buffer, planesT, planes * inW, inH, outH);
                backend.BatchedTranspose(planesT, output, planes, inW, inH);
            });
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
    }

    /// <summary>
    /// Row-major [outSize, inSize] pooling matrix of adaptive average pooling along one axis: row o holds
    /// 1 / windowLength over [floor(o*in/out), ceil((o+1)*in/out)), the same window CpuEngine uses.
    /// </summary>
    // The pooling matrices depend only on the sizes, which a training step repeats: uploaded once per backend and size
    // pair instead of on every backward (ResNet-18's last two host/device crossings per step).
    private readonly System.Collections.Concurrent.ConcurrentDictionary<(IDirectGpuBackend, int, int), IGpuBuffer> _adaptivePoolMatrices = new();
    private readonly object _adaptivePoolMatricesGate = new();

    // Created under a lock: GetOrAdd may run its factory on several threads and keep one result, which leaked the
    // device buffers the others allocated.
    private IGpuBuffer CachedAdaptivePoolMatrix(IDirectGpuBackend backend, int inSize, int outSize)
    {
        var key = (backend, inSize, outSize);
        if (_adaptivePoolMatrices.TryGetValue(key, out var cached)) return cached;
        lock (_adaptivePoolMatricesGate)
        {
            if (_adaptivePoolMatrices.TryGetValue(key, out cached)) return cached;
            var created = backend.AllocateBuffer(AdaptivePoolMatrix(inSize, outSize));
            _adaptivePoolMatrices[key] = created;
            return created;
        }
    }

    // The IRFFT's Hermitian-expansion gather index and mirrored-imaginary sign, and its adjoint's one-sided bin weights,
    // depend only on the transform shape, which a training step repeats. Rebuilding a batch*nFft table on the host and
    // uploading it on every call was the spectral layers' largest per-step host cost, so each table is uploaded once per
    // backend and shape. Bounded so a workload with ever-changing shapes falls back to a per-call upload instead of
    // growing the cache without limit. The byte budget caps device memory: one entry holds up to batch*nFft elements,
    // so the entry count alone bounds nothing.
    private enum SpectrumConstant { IrfftGatherIndex, IrfftImagSign, IrfftAdjointWeights }
    private const int MaxCachedSpectrumConstants = 64;
    private const long MaxCachedSpectrumConstantBytes = 64L * 1024 * 1024;
    private long _spectrumConstantBytes;
    internal int CachedSpectrumConstantCount => _spectrumConstants.Count;
    private readonly System.Collections.Concurrent.ConcurrentDictionary<(IDirectGpuBackend Backend, SpectrumConstant Kind, int Batch, int NumFreqs, int NFft), IGpuBuffer> _spectrumConstants = new();
    private readonly object _spectrumConstantsGate = new();

    // Owns the buffer only when the cache is full, so callers always dispose the result. Keyed and allocated on the
    // physical backend: under a DeferredScope the caller's backend is that scope's recording wrapper, which would give
    // every scope its own entries and, implementing no queued release, have disposal free tables a queued graph reads.
    private OwnedBuffer CachedSpectrumConstant(IDirectGpuBackend backend, SpectrumConstant kind, int batch, int numFreqs, int nFft)
    {
        while (backend is Gpu.DelegatingGpuBackend wrapper) backend = wrapper.InnerBackend;
        int effectiveBatch = kind == SpectrumConstant.IrfftGatherIndex ? batch : 1;
        var key = (backend, kind, effectiveBatch, numFreqs, nFft);
        if (_spectrumConstants.TryGetValue(key, out var cached)) return new OwnedBuffer(cached, ownsBuffer: false);
        lock (_spectrumConstantsGate)
        {
            if (_spectrumConstants.TryGetValue(key, out cached)) return new OwnedBuffer(cached, ownsBuffer: false);
            var created = kind switch
            {
                SpectrumConstant.IrfftGatherIndex => backend.AllocateIntBuffer(IrfftGatherIndex(effectiveBatch, numFreqs, nFft)),
                SpectrumConstant.IrfftImagSign => backend.AllocateBuffer(IrfftImagSign(nFft)),
                _ => backend.AllocateBuffer(IrfftAdjointWeights(numFreqs, nFft)),
            };
            long bytes = (long)created.Size * sizeof(float);
            if (_spectrumConstants.Count >= MaxCachedSpectrumConstants
                || _spectrumConstantBytes + bytes > MaxCachedSpectrumConstantBytes)
                return new OwnedBuffer(created, ownsBuffer: true);
            _spectrumConstants[key] = created;
            _spectrumConstantBytes += bytes;
            return new OwnedBuffer(created, ownsBuffer: false);
        }
    }

    // full[b, k] = half[b, k] for k <= nFft/2 and half[b, nFft - k] above; IrfftImagSign supplies the conjugate.
    private static int[] IrfftGatherIndex(int batch, int numFreqs, int nFft)
    {
        var index = new int[checked(batch * nFft)];
        for (int b = 0; b < batch; b++)
        {
            int rowHalf = b * numFreqs, rowFull = b * nFft;
            for (int k = 0; k < nFft; k++) index[rowFull + k] = rowHalf + (k > nFft / 2 ? nFft - k : k);
        }
        return index;
    }

    private static float[] IrfftImagSign(int nFft)
    {
        var sign = new float[nFft];
        for (int k = 0; k < nFft; k++) sign[k] = k > nFft / 2 ? -1f : 1f;
        return sign;
    }

    // c_k/nFft per interleaved one-sided bin (c_k = 1 at DC and Nyquist, 2 elsewhere), Nyquist imaginary slot zeroed.
    private static float[] IrfftAdjointWeights(int numFreqs, int nFft)
    {
        var w = new float[checked(numFreqs * 2)];
        float invN = 1f / nFft;
        for (int k = 0; k < numFreqs; k++)
        {
            float ck = (k == 0 || k == numFreqs - 1) ? 1f : 2f;
            w[k * 2] = ck * invN;
            w[k * 2 + 1] = (k == numFreqs - 1) ? 0f : ck * invN;
        }
        return w;
    }

    // A strided view's shape/stride metadata repeats every step (the transformer's Q/K/V narrows are gathered on each
    // reshape). Uploading it per call made three host/device crossings per warm step (#1570). Bounded so a workload
    // with ever-changing view layouts falls back to a per-call upload instead of growing the cache without limit.
    private const int MaxCachedStridedViewLayouts = 1024;
    private readonly System.Runtime.CompilerServices.ConditionalWeakTable<IDirectGpuBackend,
        System.Collections.Concurrent.ConcurrentDictionary<int[], IGpuBuffer>> _stridedViewLayouts = new();
    private int _stridedViewLayoutCount;
    private readonly object _stridedViewLayoutsGate = new();

    // layout = the view's shape then its strides, as int32 words; the kernel reads them through a float-typed buffer.
    private IGpuBuffer CachedStridedViewLayout(IDirectGpuBackend backend, int[] layout, out bool cached)
    {
        var map = _stridedViewLayouts.GetValue(backend, static _ =>
            new System.Collections.Concurrent.ConcurrentDictionary<int[], IGpuBuffer>(Int32WordsComparer.Instance));
        cached = true;
        if (map.TryGetValue(layout, out var existing)) return existing;
        lock (_stridedViewLayoutsGate)
        {
            if (map.TryGetValue(layout, out existing)) return existing;
            var created = backend.AllocateBuffer(Int32WordsComparer.AsFloatBits(layout, layout.Length));
            if (_stridedViewLayoutCount >= MaxCachedStridedViewLayouts)
            {
                cached = false;
                return created;
            }
            map[layout] = created;
            _stridedViewLayoutCount++;
            _stridedViewLayoutBuffers.Add((backend, created));
            return created;
        }
    }

    // Every cached layout buffer with its backend, for Dispose (a ConditionalWeakTable cannot be enumerated on net471).
    private readonly System.Collections.Generic.List<(IDirectGpuBackend Backend, IGpuBuffer Buffer)> _stridedViewLayoutBuffers = new();

    private static float[] AdaptivePoolMatrix(int inSize, int outSize)
    {
        var matrix = new float[checked(outSize * inSize)];
        for (int o = 0; o < outSize; o++)
        {
            int start = (int)Math.Floor((double)o * inSize / outSize);
            int end = (int)Math.Ceiling((double)(o + 1) * inSize / outSize);
            float weight = 1f / (end - start);
            for (int i = start; i < end; i++) matrix[o * inSize + i] = weight;
        }
        return matrix;
    }

    /// <summary>
    /// Backward of a one-sided clamp: <paramref name="gradOutput"/> where the input passed the bound
    /// (<c>x &gt;= bound</c> for a lower bound, <c>x &lt;= bound</c> for an upper one), zero elsewhere. Built as
    /// strict-compare + equality so a NaN input gets zero, matching the host loop's comparison. Null when
    /// the device path cannot take it, so the caller falls back to the host loop.
    /// </summary>
    internal Tensor<T>? TryOneSidedClampBackwardOnDevice<T>(Tensor<T> gradOutput, Tensor<T> input, float bound,
        bool lowerBound)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive
            || gradOutput.Length != input.Length || !TryGetBackend(out var backend))
            return null;
        try
        {
            int n = input.Length;
            if (ResidentStepActive)
            {
                var xR = ResolveResidentBufferNoUpload(backend, input, n);
                var gR = ResolveResidentBufferNoUpload(backend, gradOutput, n);
                if (xR is not null && gR is not null)
                {
                    var outTensor = CreateResidentOutput<T>(backend, input._shape.ToArray());
                    var outBuf = GetOrCreateResidentBuffer(backend, outTensor, n, fullyWritten: true);
                    if (outBuf.Handle != IntPtr.Zero)
                    {
                        using var bounds = AllocateTransientScratch(backend, n, fullyWritten: true);
                        using var rejected = AllocateTransientScratch(backend, n, fullyWritten: true);
                        backend.Fill(bounds.Buffer, bound, n);
                        if (lowerBound) backend.LessThan(xR, bounds.Buffer, rejected.Buffer, n);
                        else backend.GreaterThan(xR, bounds.Buffer, rejected.Buffer, n);
                        backend.Fill(bounds.Buffer, 0f, n);
                        backend.Where(rejected.Buffer, bounds.Buffer, gR, outBuf, n);
                        ResidentSyncCheck("OneSidedClampBackwardResident");
                        BindResidentBuffer(outTensor, outBuf, backend);
                        return outTensor;
                    }
                }
            }
            var source = input.IsContiguous ? input : input.Contiguous();
            var upstream = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
            using var bufX = GetOrAllocateBuffer(backend, source);
            using var bufG = GetOrAllocateBuffer(backend, upstream);
            return DispatchDeferredGpuOp<T>(backend, n, input._shape.ToArray(), output =>
            {
                using var bounds = AllocateStreamOrderedScratch(backend, n);
                using var pass = AllocateStreamOrderedScratch(backend, n);
                using var equal = AllocateStreamOrderedScratch(backend, n);
                backend.Fill(bounds, bound, n);
                if (lowerBound) backend.GreaterThan(bufX.Buffer, bounds, pass, n);
                else backend.LessThan(bufX.Buffer, bounds, pass, n);
                backend.Equal(bufX.Buffer, bounds, equal, n);
                // Strict and equal are disjoint, so their sum is the 0/1 predicate.
                backend.Add(pass, equal, pass, n);
                backend.Fill(bounds, 0f, n);
                backend.Where(pass, bufG.Buffer, bounds, output, n);
            }, fullyWritten: true);
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
    }

    /// <summary>
    /// The adjoint of <c>TensorClamp</c> on the device: passes <paramref name="gradOutput"/> where
    /// <c>clamp(input, min, max)</c> equals <paramref name="input"/> (i.e. <c>min &lt;= x &lt;= max</c>),
    /// and zeros elsewhere. The mask is rebuilt from the input and the saved bounds, never from the forward
    /// <paramref name="output"/>: the tape version-checks inputs only, so a caller that writes into the output
    /// after the forward would otherwise change the gradient. Replaces the 8-op engine fallback chain with 3
    /// device kernels and 2 scratch buffers across all backends. Null when the device path cannot take it.
    /// </summary>
    internal Tensor<T>? TryClampBackwardOnDevice<T>(Tensor<T> gradOutput, Tensor<T> input, Tensor<T>? output,
        float minBound, float maxBound)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive || !(minBound <= maxBound)
            || output is null || input.Length == 0 || gradOutput.Length != input.Length
            || output.Length != input.Length || !TryGetBackend(out var backend))
            return null;
        try
        {
            int n = input.Length;
            // A view's resident binding names its parent storage, read in storage order: a transposed or offset
            // operand would pair the wrong elements. Views take the eager path below, which materializes them.
            if (ResidentStepActive && IsWholeStorage(input) && IsWholeStorage(gradOutput))
            {
                var xR = ResolveResidentBufferNoUpload(backend, input, n);
                var gR = ResolveResidentBufferNoUpload(backend, gradOutput, n);
                if (xR is not null && gR is not null)
                {
                    var outTensor = CreateResidentOutput<T>(backend, input._shape.ToArray());
                    var outBuf = GetOrCreateResidentBuffer(backend, outTensor, n, fullyWritten: true);
                    if (outBuf.Handle != IntPtr.Zero)
                    {
                        using var reclamped = AllocateTransientScratch(backend, n, fullyWritten: true);
                        using var mask = AllocateTransientScratch(backend, n, fullyWritten: true);
                        backend.Clamp(xR, reclamped.Buffer, minBound, maxBound, n);
                        backend.Equal(reclamped.Buffer, xR, mask.Buffer, n);
                        backend.Multiply(gR, mask.Buffer, outBuf, n);
                        ResidentSyncCheck("ClampBackwardResident");
                        BindResidentBuffer(outTensor, outBuf, backend);
                        return outTensor;
                    }
                }
            }
            var source = input.IsContiguous ? input : input.Contiguous();
            var upstream = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
            OwnedBuffer bufX = default, bufG = default;
            try
            {
                bufX = GetOrAllocateBuffer(backend, source);
                bufG = GetOrAllocateBuffer(backend, upstream);
                return DispatchDeferredGpuOp<T>(backend, n, input._shape.ToArray(), dst =>
                {
                    using var reclamped = AllocateStreamOrderedScratch(backend, n);
                    using var mask = AllocateStreamOrderedScratch(backend, n);
                    backend.Clamp(bufX.Buffer, reclamped, minBound, maxBound, n);
                    backend.Equal(reclamped, bufX.Buffer, mask, n);
                    backend.Multiply(bufG.Buffer, mask, dst, n);
                }, fullyWritten: true);
            }
            finally
            {
                bufG.DisposeAfterQueuedUse(backend);
                bufX.DisposeAfterQueuedUse(backend);
            }
        }
        catch (Exception ex)
        {
            GpuLaunchProbe.OnFallback("ClampBackward", ex);
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
    }

    /// <summary>A dense tensor spanning its whole storage from element 0: its resident buffer is its own layout.</summary>
    private static bool IsWholeStorage<T>(Tensor<T> t) => t.IsContiguous && t._storageOffset == 0 && !t.IsPrefixView;

    /// <summary>
    /// The adjoint of <c>TensorDiagonal</c> on the device: a zero [rows, cols] matrix with
    /// <paramref name="gradOutput"/> scattered onto its main diagonal (stride cols + 1). Null when the
    /// device path cannot take it, so the caller falls back to the host loop.
    /// </summary>
    internal Tensor<T>? TryDiagonalBackwardOnDevice<T>(Tensor<T> gradOutput, int[] inputShape)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive || inputShape.Length != 2
            || !TryGetBackend(out var backend))
            return null;
        try
        {
            int rows = inputShape[0], columns = inputShape[1];
            int n = Math.Min(rows, columns);
            if (gradOutput.Length != n) return null;
            int total = checked(rows * columns);
            var source = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
            using var bufSrc = GetOrAllocateBuffer(backend, source);
            return DispatchDeferredGpuOp<T>(backend, total, new[] { rows, columns }, output =>
            {
                backend.Fill(output, 0f, total);
                backend.StridedScatter(bufSrc.Buffer, output, offset: 0, stride: columns + 1, count: n);
            });
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
    }

    /// <summary>
    /// Backward of the fused linear + cross-entropy head on the device: recompute logits = hidden·W + b, take the
    /// row softmax, subtract the target (a one-hot by index, or the dense target), scale by gradOutput[0] / N without
    /// reading it on the host, then dHidden = dLogits·Wᵀ, dWeight = hiddenᵀ·dLogits and dBias = column sums.
    /// Exactly one of <paramref name="targetIds"/> and <paramref name="denseTarget"/> is given. False when the device
    /// path cannot take it, so the caller runs the host version.
    /// </summary>
    internal bool TryFusedLinearCrossEntropyBackwardOnDevice<T>(Tensor<T> gradOutput, Tensor<T> hidden,
        Tensor<T> weight, Tensor<T> bias, int[]? targetIds, Tensor<T>? denseTarget,
        bool needHidden, bool needWeight, bool needBias,
        out Tensor<T> gradHidden, out Tensor<T> gradWeight, out Tensor<T> gradBias, Tensor<int>? targetIdTensor = null)
    {
        using var __gpuOp = EnterGpuOp();
        gradHidden = gradWeight = gradBias = hidden;
        if (!needHidden && !needWeight && !needBias)
            return true;
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive || hidden.Rank != 2 || weight.Rank != 2
            || (targetIds is null) == (denseTarget is null) || !TryGetBackend(out var backend))
            return false;
        try
        {
            // On a resident step (captured or not) the chunked backward reads the same per-step device ids as the
            // forward: inside a capture the host ids cannot be uploaded (the copy would be baked into the graph as this
            // batch's labels), and the uncaptured resident steps must create that device copy before the capture.
            if (targetIdTensor is not null && (ResidentStepActive
                    || (backend is DirectGpu.IGpuGraphCapture capture && capture.IsStreamCapturing())))
            {
                // Declining here would send the caller to the host backward, which a capture would bake in with the
                // captured batch's labels: fail the capture instead, so the step runs uncaptured.
                bool ran = false;
                if (TryFusedCeCapturedIds(backend, targetIdTensor, weight._shape[1], out var capturedIds))
                    using (capturedIds)
                        ran = TryFusedLinearCrossEntropyIndexBackwardChunked(gradOutput, hidden, weight, bias, null,
                            needHidden, needWeight, needBias, out gradHidden, out gradWeight, out gradBias, capturedIds.Buffer);
                if (!ran && backend is DirectGpu.IGpuGraphCapture c2 && c2.IsStreamCapturing())
                    throw new NotSupportedException(
                        "The fused cross-entropy backward cannot run on the device inside this capture; the host " +
                        "backward would replay the captured batch's labels.");
                return ran;
            }
            if (targetIds is not null && TryFusedLinearCrossEntropyIndexBackwardChunked(gradOutput, hidden, weight, bias,
                    targetIds, needHidden, needWeight, needBias, out gradHidden, out gradWeight, out gradBias))
                return true;
            int n = hidden._shape[0], vocab = weight._shape[1];
            int total = checked(n * vocab);
            var logitShape = new[] { n, vocab };
            using (new Autodiff.NoGradScope<T>())
            {
                var probabilities = Softmax(TensorBroadcastAdd(TensorMatMul(hidden, weight), bias), -1);
                Tensor<T> difference;
                if (targetIds is not null)
                {
                    // probabilities[r, id_r] -= 1 as one scatter-add of -1 at the flat target positions.
                    var positions = new int[n];
                    var minusOnes = new float[n];
                    for (int r = 0; r < n; r++)
                    {
                        positions[r] = r * vocab + targetIds[r];
                        minusOnes[r] = -1f;
                    }
                    var source = probabilities.IsContiguous ? probabilities : probabilities.Contiguous();
                    using var probabilityBuffer = GetOrAllocateBuffer(backend, source);
                    using var positionBuffer = new OwnedBuffer(backend.AllocateIntBuffer(positions), ownsBuffer: true);
                    using var minusOneBuffer = new OwnedBuffer(backend.AllocateBuffer(minusOnes), ownsBuffer: true);
                    difference = DispatchDeferredGpuOp<T>(backend, total, logitShape, output =>
                    {
                        backend.Copy(probabilityBuffer.Buffer, output, total);
                        if (backend is DirectGpu.IUniquePositionAddBackend unique)   // one position per row: distinct
                            unique.AddAtUniquePositions(minusOneBuffer.Buffer, positionBuffer.Buffer, output, n, total);
                        else
                            backend.ScatterAdd(minusOneBuffer.Buffer, positionBuffer.Buffer, output, n, total);
                    });
                }
                else
                {
                    difference = TensorSubtract(probabilities, denseTarget ?? probabilities);
                }

                if (TryScaleByDeviceScalar(difference, logitShape, gradOutput, 1f / n) is not { } dLogits)
                    return false;
                if (needHidden) gradHidden = TensorMatMulTransposed(dLogits, weight);
                if (needWeight) gradWeight = TensorMatMul(TensorTranspose(hidden), dLogits);
                if (needBias) gradBias = ReduceSum(dLogits, new[] { 0 }, keepDims: false);
            }
            return true;
        }
        catch (Exception)
        {
            // Inside a capture a false would run the host backward, baked in with the captured labels: fail the capture.
            if (ThrowOnGpuKernelFallback || (backend is DirectGpu.IGpuGraphCapture capturing && capturing.IsStreamCapturing())) throw;
            return false;
        }
    }

    // Scratch per row chunk of the chunked fused CE, so a V=49152 head takes row chunks instead of [N, V] tensors:
    // elements of one [chunk, vocab] block (128 MiB of fp32; 672 rows at V = 49152). A backend that transforms rows in
    // place (IInPlaceRowTransformsBackend) holds one block per direction; any other holds two (the logits and their
    // exponentials or probabilities). Two blocks were 254 MiB, the largest transient of a 16-layer LM's training step
    // and its peak, in the forward and again in the backward. Halving the block instead (16M elements) also halved the
    // pair, but doubled the row chunks: 66 more nodes in each captured step and 2.8 ms a step (of 106) of launch time.
    private const int FusedCeBlockElements = 32 * 1024 * 1024;

    /// <summary>Row chunks the last chunked fused-CE backward ran (tests: proves the multi-chunk path executed).</summary>
    internal static int LastFusedCeBackwardChunks;

    /// <summary>Row chunks the last chunked fused-CE forward ran (tests: proves the chunked forward executed).</summary>
    internal static int LastFusedCeForwardChunks;

    /// <summary>
    /// Set when the chunked forward threw a resource or capability failure and the fused kernel ran instead; a test
    /// expecting chunks reads it to tell that supported fallback from a chunking regression. Tests reset it.
    /// </summary>
    internal static bool LastFusedCeForwardChunkedDeclined;

    /// <summary>
    /// The index-target fused linear + cross-entropy FORWARD in row chunks: per chunk of rows, logits = h_c·W + b
    /// (a backend GEMM), minus each row's max (a rank-1 GEMM), then lse_r = log(sum exp) and the shifted target logit
    /// (a gather); ones-vector GEMMs accumulate sum(lse_r - target_r) across chunks (beta = 1 after the first), and the
    /// mean loss is that sum / N. Only primitives every backend implements. The backend's
    /// fused_linear_ce_index kernel ran one thread per row with a scalar dot product per logit, twice (max, then
    /// sum of exponentials): 3.68 s per call at N=4096, d=256, V=49152 on an RTX 3080 (Nsight), 44% of a training step.
    /// </summary>
    private bool TryFusedLinearCrossEntropyIndexForwardChunked(IDirectGpuBackend backend, IGpuBuffer h, IGpuBuffer w,
        IGpuBuffer b, int[]? targetIds, IGpuBuffer meanLoss, int n, int d, int vocab, IGpuBuffer? deviceIds = null)
    {
        if (n <= 0 || d <= 0 || vocab <= 0 || (deviceIds is null && targetIds?.Length != n)) return false;
        int chunk = Math.Max(1, Math.Min(n, FusedCeBlockElements / vocab));
        if (chunk >= 32) chunk &= ~31;
        checked { _ = chunk * vocab; _ = n * d; }

        // Each row's target position inside its chunk's [chunk, vocab] block, as int bits (the gather reads the bits).
        if (!TryFusedCeTargetPositions(backend, targetIds, deviceIds, n, chunk, vocab, out var positions)) return false;
        using var _positions = positions;
        // In place, the block holds h_c·W, then the logits, then their exponentials; otherwise a second block takes the
        // GEMM's output and the exponentials. The values are the same either way.
        var inPlace = backend as DirectGpu.IInPlaceRowTransformsBackend;
        using var logits = AllocateStreamOrderedScratch(backend, chunk * vocab);
        using var workBlock = inPlace is not null ? null : AllocateStreamOrderedScratch(backend, chunk * vocab);
        var work = workBlock ?? logits;
        using var hChunk = AllocateStreamOrderedScratch(backend, chunk * d);
        using var ones = AllocateStreamOrderedScratch(backend, chunk);
        using var picked = AllocateStreamOrderedScratch(backend, chunk);
        using var rowStat = AllocateStreamOrderedScratch(backend, chunk);
        using var onesV = AllocateStreamOrderedScratch(backend, vocab);
        using var chunkPositions = AllocateStreamOrderedScratch(backend, chunk);
        using var chunkFlags = deviceIds is not null ? AllocateStreamOrderedScratch(backend, chunk) : null;
        var labelError = deviceIds is not null ? FusedCeLabelErrorWord(backend) : null;
        backend.Fill(ones, 1f, chunk);
        backend.Fill(onesV, 1f, vocab);
        for (int r0 = 0; r0 < n; r0 += chunk)
        {
            int c = Math.Min(chunk, n - r0), cv = c * vocab;
            float beta = r0 == 0 ? 0f : 1f;
            backend.Copy(h, r0 * d, hChunk, 0, c * d);
            backend.Copy(positions.Buffer, r0, chunkPositions, 0, c);
            backend.Gemm(hChunk, w, work, c, vocab, d);                    // h_c·W
            if (inPlace is not null) inPlace.BiasAddInPlace(logits, b, c, vocab);   // logits = h_c·W + b
            else backend.BiasAdd(work, b, logits, c, vocab);
            backend.MaxAxis(logits, rowStat, c, vocab);                    // m_r
            using (GemmAutocastExemption.Enter())   // a sum or broadcast: FP32 under autocast
                backend.Gemm(rowStat, onesV, logits, c, vocab, 1, -1f, 1f);    // logits - m_r (rank-1 update)
            backend.Gather(logits, chunkPositions, picked, c, 1);          // shifted target logit
            if (inPlace is not null) inPlace.ExpInPlace(logits, cv);
            else backend.Exp(logits, work, cv);
            backend.SumAxis(work, rowStat, c, vocab);
            backend.Log(rowStat, rowStat, c);                              // shifted lse_r
            using (GemmAutocastExemption.Enter())   // a sum or broadcast: FP32 under autocast
                backend.Gemm(ones, rowStat, meanLoss, 1, 1, c, 1f, beta);      // sum += 1ᵀ·lse
            using (GemmAutocastExemption.Enter())   // a sum or broadcast: FP32 under autocast
                backend.Gemm(ones, picked, meanLoss, 1, 1, c, -1f, 1f);        // sum -= 1ᵀ·target
            if (chunkFlags is not null)
            {
                backend.Copy(positions.Buffer, n + r0, chunkFlags, 0, c);
                using (GemmAutocastExemption.Enter())   // a sum or broadcast: FP32 under autocast
                    backend.Gemm(ones, chunkFlags, meanLoss, 1, 1, c, 1f, 1f); // NaN when a row's id was out of range
                // Finite 0/1 flags, so the count holds even where a backend assumes no NaN. Sticky until read.
                backend.Copy(positions.Buffer, 2 * n + r0, chunkFlags, 0, c);
                using (GemmAutocastExemption.Enter())   // a sum or broadcast: FP32 under autocast
                    backend.Gemm(ones, chunkFlags, labelError!, 1, 1, c, 1f, 1f);
            }
        }
        backend.Scale(meanLoss, meanLoss, 1f / n, 1);
        RecordFusedCeForwardChunks((n + chunk - 1) / chunk);
        return true;
    }

    /// <summary>
    /// The index-target fused linear + cross-entropy backward in row chunks, never forming <c>[N, vocab]</c>:
    /// per chunk of rows, logits = h_c·W + b, softmax, minus the one-hot (a scatter-add of -1), times
    /// gradOutput[0] / N (read on the device), then dHidden_c = dLogits_c·Wᵀ, dWeight += h_cᵀ·dLogits_c and
    /// dBias += 1ᵀ·dLogits_c (GEMMs accumulating with beta = 1). The whole-tensor version kept the logits, the
    /// probabilities, their copy, the scaled difference and dLogits alive at once: five [N, V] tensors (4096 x 49152
    /// floats = 805 MB each), which filled a 12 GB device and made every training step wait on their frees.
    /// </summary>
    private bool TryFusedLinearCrossEntropyIndexBackwardChunked<T>(Tensor<T> gradOutput, Tensor<T> hidden,
        Tensor<T> weight, Tensor<T> bias, int[]? targetIds,
        bool needHidden, bool needWeight, bool needBias,
        out Tensor<T> gradHidden, out Tensor<T> gradWeight, out Tensor<T> gradBias, IGpuBuffer? deviceIds = null)
    {
        gradHidden = gradWeight = gradBias = hidden;
        if (!TryGetBackend(out var backend) || gradOutput.Length != 1 || bias.Length != weight._shape[1])
            return false;
        var transposedA = backend as DirectGpu.ITransposedAGemm;
        if (needWeight && transposedA is null)
            return false;
        int n = hidden._shape[0], d = hidden._shape[1], vocab = weight._shape[1];
        if (n <= 0 || d <= 0 || vocab <= 0 || weight._shape[0] != d || (deviceIds is null && targetIds?.Length != n))
            return false;
        int chunk = Math.Max(1, Math.Min(n, FusedCeBlockElements / vocab));
        if (chunk >= 32) chunk &= ~31;
        checked { _ = chunk * vocab; _ = n * d; _ = d * vocab; }

        // Target positions inside a chunk's [chunk, vocab] block, as int bits in a float buffer (the scatter reads
        // the bits).
        if (!TryFusedCeTargetPositions(backend, targetIds, deviceIds, n, chunk, vocab, out var positions)) return false;
        using var _positions = positions;

        var h = hidden.IsContiguous ? hidden : hidden.Contiguous();
        var w = weight.IsContiguous ? weight : weight.Contiguous();
        var b = bias.IsContiguous ? bias : bias.Contiguous();
        var g = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
        using var hB = GetOrAllocateBuffer(backend, h);
        using var wB = GetOrAllocateBuffer(backend, w);
        using var bB = GetOrAllocateBuffer(backend, b);
        using var gB = GetOrAllocateBuffer(backend, g);
        // Allocate only the gradient outputs actually requested on this tape pass: detached shared readouts skip both
        // the [d, vocab] dWeight buffer and its h_c^T * dL_c GEMM across all intermediate layers.
        using var dHidden = needHidden ? AllocateOutputBuffer(backend, n * d) : default;
        using var dWeight = needWeight ? AllocateOutputBuffer(backend, d * vocab) : default;
        using var dBias = needBias ? AllocateOutputBuffer(backend, vocab) : default;
        // Stream-ordered scratch: still read by queued kernels when this returns.
        // In place, one block holds the logits, then the probabilities, then dLogits; otherwise the second block takes
        // the biased logits and dLogits. The values are the same either way.
        var inPlace = backend as DirectGpu.IInPlaceRowTransformsBackend;
        using var logits = AllocateStreamOrderedScratch(backend, chunk * vocab);
        using var workBlock = inPlace is not null ? null : AllocateStreamOrderedScratch(backend, chunk * vocab);
        var work = workBlock ?? logits;
        using var hChunk = AllocateStreamOrderedScratch(backend, chunk * d);
        using var dhChunk = needHidden ? AllocateStreamOrderedScratch(backend, chunk * d) : default;
        using var ones = needBias ? AllocateStreamOrderedScratch(backend, chunk) : default;
        using var minusOnes = AllocateStreamOrderedScratch(backend, chunk);
        using var chunkPositions = AllocateStreamOrderedScratch(backend, chunk);
        using var chunkFlags = deviceIds is not null ? AllocateStreamOrderedScratch(backend, chunk) : null;
        using var onesV = deviceIds is not null ? AllocateStreamOrderedScratch(backend, vocab) : null;
        if (needBias) backend.Fill(ones!, 1f, chunk);
        backend.Fill(minusOnes, -1f, chunk);
        if (onesV is not null) backend.Fill(onesV, 1f, vocab);
        for (int r0 = 0; r0 < n; r0 += chunk)
        {
            int c = Math.Min(chunk, n - r0), cv = c * vocab;
            float beta = r0 == 0 ? 0f : 1f;
            backend.Copy(hB.Buffer, r0 * d, hChunk, 0, c * d);
            backend.Copy(positions.Buffer, r0, chunkPositions, 0, c);
            backend.Gemm(hChunk, wB.Buffer, logits, c, vocab, d);                // logits = h_c·W
            if (inPlace is not null)
            {
                inPlace.BiasAddInPlace(logits, bB.Buffer, c, vocab);             // + b
                inPlace.SoftmaxInPlace(logits, c, vocab);                        // probabilities
            }
            else
            {
                backend.BiasAdd(logits, bB.Buffer, work, c, vocab);
                backend.Softmax(work, logits, c, vocab);
            }
            // - one-hot. Each row has one target position inside its own row, so the positions are distinct.
            if (backend is DirectGpu.IUniquePositionAddBackend unique)
                unique.AddAtUniquePositions(minusOnes, chunkPositions, logits, c, cv);
            else
                backend.ScatterAdd(minusOnes, chunkPositions, logits, c, cv);
            backend.Scale(logits, logits, 1f / n, cv);                           // / N
            if (inPlace is not null) inPlace.BroadcastMultiplyLastAxisInPlace(logits, gB.Buffer, cv, 1);   // * gradOutput[0] = dLogits_c
            else backend.BroadcastMultiplyLastAxis(logits, gB.Buffer, work, cv, 1);
            if (chunkFlags is not null)
            {
                // A row whose id was out of range gets NaN gradients, as its loss term is NaN.
                backend.Copy(positions.Buffer, n + r0, chunkFlags, 0, c);
                backend.Gemm(chunkFlags, onesV!, work, c, vocab, 1, 1f, 1f);
            }
            if (needHidden)
            {
                backend.MatMulTransposed(work, wB.Buffer, dhChunk!, c, d, vocab); // dHidden_c = dLogits_c·Wᵀ
                backend.Copy(dhChunk!, 0, dHidden.Buffer, r0 * d, c * d);
            }
            if (needWeight)
                transposedA!.MatMulTransposedA(hChunk, work, dWeight.Buffer, d, vocab, c, 1f, beta); // dW += h_cᵀ·dL_c
            if (needBias)
                using (GemmAutocastExemption.Enter())   // a sum or broadcast: FP32 under autocast
                    backend.Gemm(ones!, work, dBias.Buffer, 1, vocab, c, 1f, beta);   // dB += 1ᵀ·dL_c
        }
        RecordFusedCeBackwardChunks((n + chunk - 1) / chunk);
        if (needHidden)
        {
            gradHidden = DeferTensorResult<T>(backend, dHidden.Buffer, n * d, new[] { n, d });
            dHidden.RelinquishOwnership();
        }
        if (needWeight)
        {
            gradWeight = DeferTensorResult<T>(backend, dWeight.Buffer, d * vocab, new[] { d, vocab });
            dWeight.RelinquishOwnership();
        }
        if (needBias)
        {
            gradBias = DeferTensorResult<T>(backend, dBias.Buffer, vocab, new[] { vocab });
            dBias.RelinquishOwnership();
        }
        return true;
    }

    /// <summary>
    /// The chunked fused CE's per-row target positions, <c>(r % chunk) * vocab + id_r</c> as int bits in a float buffer.
    /// From host ids they are validated and uploaded (a pooled float buffer, returned to the pool instead of a blocking
    /// free). From device ids (<paramref name="deviceIds"/>, int32) the backend computes them on the device into
    /// stream-ordered scratch, with no host read or upload, so the call can run inside a captured step. Null when an id
    /// is out of range or the backend cannot compute positions from device ids.
    /// </summary>
    private static bool TryFusedCeTargetPositions(IDirectGpuBackend backend, int[]? targetIds, IGpuBuffer? deviceIds,
        int n, int chunk, int vocab, out OwnedBuffer positions)
    {
        positions = default;
        if (deviceIds is not null)
        {
            if (backend is not DirectGpu.IFusedCrossEntropyPositionsBackend positionsBackend) return false;
            // [0, n): positions; [n, 2n): row flags (0, or NaN for an out-of-range id); [2n, 3n): count flags (0 or 1).
            var scratch = AllocateStreamOrderedScratch(backend, checked(3 * n));
            var owner = new OwnedBuffer(scratch, ownsBuffer: true);
            try
            {
                positionsBackend.FusedCrossEntropyTargetPositions(deviceIds, scratch, n, chunk, vocab);
                positions = owner;
                return true;
            }
            catch
            {
                owner.DisposeAfterQueuedUse(backend);
                throw;
            }
        }
        if (targetIds is null || targetIds.Length != n) return false;
        var positionBits = new float[n];
        for (int r = 0; r < n; r++)
        {
            int id = targetIds[r];
            if (id < 0 || id >= vocab) return false;
            positionBits[r] = AiDotNet.Tensors.Engines.DirectGpu.CUDA.Ptx.PtxCompat.Int32BitsToSingle((r % chunk) * vocab + id);
        }
        using var _scratch = Engines.DirectGpu.DeviceMemoryReclaim.EnterScopedScratch();
        positions = new OwnedBuffer(backend.AllocateBuffer(positionBits), ownsBuffer: true);
        return true;
    }

    /// <summary>
    /// The device int32 ids of a fused CE's targets for a captured step: a host tensor's per-replay device copy (checked
    /// against <paramref name="vocab"/> at every upload) or a resident tensor's own buffer. False outside a resident
    /// step for host ids.
    /// </summary>
    private bool TryFusedCeCapturedIds(IDirectGpuBackend backend, Tensor<int> targetIds, int vocab, out OwnedBuffer ids)
    {
        ids = default;
        if (!HasResidentIndexStorage(targetIds))
        {
            if (!ResidentStepActive) return false;
            ids = new OwnedBuffer(GetHostIndexDeviceCopy(backend, targetIds, vocab), ownsBuffer: false);
            return true;
        }
        ids = GetOrAllocateInt32IndexBuffer(backend, targetIds);
        return true;
    }

    // One float: the number of device-id fused cross-entropy rows whose id was outside [0, vocab), summed from finite
    // 0/1 flags (no NaN semantics needed, so it holds on fast-math and WGSL backends; exact below 2^24, and only ever
    // tested against zero). Allocated on the first (uncaptured) resident step. A compiled Step() clears it before the
    // step, so after the step it holds only that step's rows, and copies it into the plan's own readback
    // (ClearFusedCeLabelError / QueueFusedCeLabelErrorCheck): one plan never sees another's labels. A step discarded
    // as non-finite reads it at once (TakeFusedCeLabelError), so where the NaN row flags do propagate the bad step
    // itself throws. Only a compiled step reaches the device-id path (it needs ResidentStepActive or a capture), and
    // every compiled step goes through Step(); a forward outside the plan (the one TryApplyGradients takes gradients
    // from) runs eagerly, where the ids are checked on the host.
    private IGpuBuffer? _fusedCeLabelError;
    private readonly object _fusedCeLabelErrorLock = new();

    private IGpuBuffer FusedCeLabelErrorWord(IDirectGpuBackend backend)
    {
        lock (_fusedCeLabelErrorLock)
        {
            if (_fusedCeLabelError is { } word) return word;
            if (backend is DirectGpu.IGpuGraphCapture capture && capture.IsStreamCapturing())
                throw new NotSupportedException(
                    "The fused cross-entropy label-error word cannot be created inside a graph capture: run the step " +
                    "uncaptured first.");
            var buffer = backend.AllocateBuffer(1);
            try
            {
                backend.Fill(buffer, 0f, 1);
                return _fusedCeLabelError = buffer;
            }
            catch
            {
                DisposeBufferAfterQueuedUse(backend, buffer);
                throw;
            }
        }
    }

    /// <summary>The label-error word if a device-id fused cross-entropy has created it, else null (never allocates).</summary>
    internal IGpuBuffer? ExistingFusedCeLabelErrorWord
    {
        get { lock (_fusedCeLabelErrorLock) return _fusedCeLabelError; }
    }

    /// <summary>
    /// True (and the word cleared) when a device-id fused cross-entropy saw an out-of-range id since the word was last
    /// cleared. One blocking 4-byte read; a compiled plan calls it when it discards a step as non-finite.
    /// </summary>
    internal bool TakeFusedCeLabelError()
    {
        using var __gpuOp = EnterGpuOp();
        IGpuBuffer? word;
        lock (_fusedCeLabelErrorLock) word = _fusedCeLabelError;
        if (word is null || !TryGetBackend(out var backend)) return false;
        if (backend.DownloadBuffer(word)[0] == 0f) return false;
        backend.Fill(word, 0f, 1);
        return true;
    }

    /// <summary>Zeroes the label-error word, stream-ordered, before a compiled step. No-op until it exists.</summary>
    internal void ClearFusedCeLabelError()
    {
        using var __gpuOp = EnterGpuOp();
        IGpuBuffer? word;
        lock (_fusedCeLabelErrorLock) word = _fusedCeLabelError;
        if (word is null || !TryGetBackend(out var backend)) return;
        backend.Fill(word, 0f, 1);
    }

    /// <summary>
    /// Queues the label-error word's copy into <paramref name="readback"/> (created on first use) behind the work
    /// submitted so far, without waiting. No-op until a device-id fused cross-entropy has run.
    /// </summary>
    internal void QueueFusedCeLabelErrorCheck(ref DirectGpu.IDeviceReadback? readback)
    {
        using var __gpuOp = EnterGpuOp();
        IGpuBuffer? word;
        lock (_fusedCeLabelErrorLock) word = _fusedCeLabelError;
        if (word is null || !TryGetBackend(out var backend)) return;
        readback ??= backend is DirectGpu.IDeviceReadbackFactory factory
            ? factory.CreateReadback(sizeof(float))
            : new DirectGpu.SynchronousDeviceReadback(backend, sizeof(float));
        readback.Enqueue(word, sizeof(float));
    }

    /// <summary>
    /// Reads a copy queued by <see cref="QueueFusedCeLabelErrorCheck"/>, consuming it: true when the step it followed
    /// saw an out-of-range id. Waits only for that copy, which the device has normally finished by the next step.
    /// </summary>
    internal bool ReadFusedCeLabelErrorCheck(DirectGpu.IDeviceReadback? readback)
    {
        if (readback is not { HasUnreadValue: true }) return false;
        using var __gpuOp = EnterGpuOp();
        return System.Runtime.InteropServices.MemoryMarshal.Read<float>(readback.Read()) != 0f;
    }

    private static void RecordFusedCeBackwardChunks(int chunks) => LastFusedCeBackwardChunks = chunks;

    private static void RecordFusedCeForwardChunks(int chunks) => LastFusedCeForwardChunks = chunks;

    private static void RecordFusedCeForwardChunkedDeclined() => LastFusedCeForwardChunkedDeclined = true;

    /// <summary>
    /// <c>factor * scalar[0] * tensor</c> — or, with a null <paramref name="tensor"/>, <c>factor * scalar[0]</c> filled
    /// to <paramref name="shape"/> — computed without reading the one-element <paramref name="scalar"/> on the host.
    /// </summary>
    /// <remarks>
    /// Loss and mean backwards scaled their result by <c>gradOutput[0]</c>: an indexer read of a device-resident
    /// upstream gradient, i.e. a blocking device-to-host sync in every backward pass (once per SAMPLE in the
    /// per-sample time-series models). Here the scale stays on the device: fill or scale into a stream-ordered
    /// temporary, then one broadcast multiply by the scalar buffer (inner extent 1). The kernel's operands are
    /// __restrict__, hence the temporary rather than an in-place multiply. Null when the device path cannot run.
    /// </remarks>
    internal Tensor<T>? TryScaleByDeviceScalar<T>(Tensor<T>? tensor, int[] shape, Tensor<T> scalar, float factor)
    {
        using var __gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive || scalar.Length != 1
            || !TryGetBackend(out var backend))
            return null;
        try
        {
            int n = 1; for (int k = 0; k < shape.Length; k++) n = checked(n * shape[k]);
            if (tensor is not null && tensor.Length != n) return null;
            var s = scalar.IsContiguous ? scalar : scalar.Contiguous();
            using var bufS = GetOrAllocateBuffer(backend, s);
            bool hasTensor = tensor is not null;
            var bufT = default(OwnedBuffer);
            if (hasTensor)
            {
                var c = tensor!.IsContiguous ? tensor : (Tensor<T>)tensor.Contiguous();
                bufT = GetOrAllocateBuffer(backend, c);
            }
            try
            {
                return DispatchDeferredGpuOp<T>(backend, n, (int[])shape.Clone(), output =>
                {
                    // Read by the broadcast multiply still queued when this callback returns: stream-ordered
                    // scratch keeps it out of the reuse pool until that work completes.
                    using var scaled = AllocateStreamOrderedScratch(backend, n);
                    if (hasTensor) backend.Scale(bufT.Buffer, scaled, factor, n);
                    else backend.Fill(scaled, factor, n);
                    backend.BroadcastMultiplyLastAxis(scaled, bufS.Buffer, output, n, 1);
                });
            }
            finally
            {
                if (hasTensor) bufT.Dispose();
            }
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorSliceScatter<T>(Tensor<T> tensor, Tensor<T> source, int dim, int start, int length)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (source is null) throw new ArgumentNullException(nameof(source));
        int rank = tensor.Rank;
        int d = dim < 0 ? dim + rank : dim;
        // NOTE: deliberately does NOT bail on IsTapeActive — the tape node is recorded below with the
        // same backward and saved state CpuEngine uses, so the kernel stays live during training.
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive
            || d < 0 || d >= rank || source.Rank != rank
            || source._shape[d] != length || start < 0 || start + length > tensor._shape[d]
            || !TryGetBackend(out var backend))
            return base.TensorSliceScatter(tensor, source, dim, start, length);
        for (int k = 0; k < rank; k++)
            if (k != d && source._shape[k] != tensor._shape[k])
                return base.TensorSliceScatter(tensor, source, dim, start, length);
        try
        {
            var ct = tensor.IsContiguous ? tensor : tensor.Contiguous();
            var cs = source.IsContiguous ? source : source.Contiguous();
            int dstAxis = tensor._shape[d], n = tensor.Length;
            int outerSize = 1; for (int k = 0; k < d; k++) outerSize *= tensor._shape[k];
            int innerSize = 1; for (int k = d + 1; k < rank; k++) innerSize *= tensor._shape[k];
            using var bufIn = GetOrAllocateBuffer(backend, ct);
            using var bufSrc = GetOrAllocateBuffer(backend, cs);
            var sliceResult = DispatchDeferredGpuOp<T>(backend, n, (int[])tensor._shape.Clone(), output =>
            {
                backend.Copy(bufIn.Buffer, output, n);
                for (int outer = 0; outer < outerSize; outer++)
                    for (int i = 0; i < length; i++)
                        backend.Copy(
                            bufSrc.Buffer, (outer * length + i) * innerSize,
                            output, (outer * dstAxis + start + i) * innerSize,
                            innerSize);
            });
            // Same node CpuEngine.TensorSliceScatter records, with the normalised dim.
            DifferentiableOps.RecordBinary(
                "TensorSliceScatter", sliceResult, tensor, source,
                BackwardFunctions<T>.SliceScatterBackward,
                savedState: new object[] { d, start, length });
            return sliceResult;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorSliceScatter", capabilityGap); return base.TensorSliceScatter(tensor, source, dim, start, length); }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorSelectScatter<T>(Tensor<T> tensor, Tensor<T> source, int dim, int index)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (source is null) throw new ArgumentNullException(nameof(source));
        int rank = tensor.Rank;
        int d = dim < 0 ? dim + rank : dim;
        int ix = index < 0 ? index + (d >= 0 && d < rank ? tensor._shape[d] : 0) : index;
        // NOTE: deliberately does NOT bail on IsTapeActive — the tape node is recorded below with the
        // same backward and saved state CpuEngine uses, so the kernel stays live during training.
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive
            || d < 0 || d >= rank || source.Rank != rank - 1
            || ix < 0 || ix >= tensor._shape[d] || !TryGetBackend(out var backend))
            return base.TensorSelectScatter(tensor, source, dim, index);
        try
        {
            for (int k = 0, sk = 0; k < rank; k++)
            {
                if (k == d) continue;
                if (source._shape[sk++] != tensor._shape[k])
                    return base.TensorSelectScatter(tensor, source, dim, index);
            }
            var ct = tensor.IsContiguous ? tensor : tensor.Contiguous();
            var cs = source.IsContiguous ? source : source.Contiguous();
            int dstAxis = tensor._shape[d], n = tensor.Length;
            int outerSize = 1; for (int k = 0; k < d; k++) outerSize *= tensor._shape[k];
            int innerSize = 1; for (int k = d + 1; k < rank; k++) innerSize *= tensor._shape[k];
            using var bufIn = GetOrAllocateBuffer(backend, ct);
            using var bufSrc = GetOrAllocateBuffer(backend, cs);
            var selResult = DispatchDeferredGpuOp<T>(backend, n, (int[])tensor._shape.Clone(), output =>
            {
                backend.Copy(bufIn.Buffer, output, n);
                for (int outer = 0; outer < outerSize; outer++)
                    backend.Copy(bufSrc.Buffer, outer * innerSize,
                        output, (outer * dstAxis + ix) * innerSize, innerSize);
            });
            // Same node CpuEngine.TensorSelectScatter records: normalised dim and index, and the
            // CALLER's tensors (not the contiguous copies) so the tape links to what it was handed.
            DifferentiableOps.RecordBinary(
                "TensorSelectScatter", selResult, tensor, source,
                BackwardFunctions<T>.SelectScatterBackward,
                savedState: new object[] { d, ix });
            return selResult;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorSelectScatter", capabilityGap); return base.TensorSelectScatter(tensor, source, dim, index); }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorIndexCopy<T>(Tensor<T> tensor, int axis, Tensor<int> indices, Tensor<T> source)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        if (source is null) throw new ArgumentNullException(nameof(source));
        int rank = tensor.Rank;
        int ax = axis < 0 ? axis + rank : axis;
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive
            || ax < 0 || ax >= rank || indices.Rank != 1 || !TryGetBackend(out var backend))
            return base.TensorIndexCopy(tensor, axis, indices, source);
        try
        {
            if (source.Rank != rank || source._shape[ax] != indices.Length)
                return base.TensorIndexCopy(tensor, axis, indices, source);
            for (int k = 0; k < rank; k++)
                if (k != ax && source._shape[k] != tensor._shape[k])
                    return base.TensorIndexCopy(tensor, axis, indices, source);
            var ct = tensor.IsContiguous ? tensor : tensor.Contiguous();
            var cs = source.IsContiguous ? source : source.Contiguous();
            var ci = indices.IsContiguous ? indices : indices.Contiguous();
            int dstAxis = tensor._shape[ax], idxAxis = indices.Length, n = tensor.Length;
            int outerSize = 1; for (int k = 0; k < ax; k++) outerSize *= tensor._shape[k];
            int innerSize = 1; for (int k = ax + 1; k < rank; k++) innerSize *= tensor._shape[k];

            if (!HasResidentIndexStorage(ci))
            {
                using var indexDataLease = ci.LeaseReadMemory();
                var indexData = ReadOnlyKernelArray.Of(indexDataLease.Memory);
                for (int i = 0; i < idxAxis; i++)
                    if (indexData[i] < 0 || indexData[i] >= dstAxis)
                        throw new IndexOutOfRangeException(
                            $"indices[{i}]={indexData[i]} out of range for axis size {dstAxis}");
            }
            // Duplicate indices: the CPU writes them in order (last wins); the device kernel's order is unspecified.
            // Keep the result, and the gradient that assumes last-write-wins, defined by taking the CPU path.
            if (!HasResidentIndexStorage(ci) && Autodiff.BackwardFunctions<T>.OverwrittenIndexPositions(ci.ReadFlattened().Span).Length > 0)
                return base.TensorIndexCopy(tensor, axis, indices, source);
            using var bufIn = GetOrAllocateBuffer(backend, ct);
            using var bufSrc = GetOrAllocateBuffer(backend, cs);
            using var bufIdx = GetOrAllocateInt32IndexBuffer(backend, ci, originalIndices: indices, upperBound: dstAxis, requireUnique: true);
            var result = DispatchDeferredGpuOp<T>(backend, n, (int[])tensor._shape.Clone(), output =>
            {
                backend.Copy(bufIn.Buffer, output, n);
                backend.IndexWrite(output, bufIdx.Buffer, bufSrc.Buffer, 0f, mode: 0,
                    outerSize, idxAxis, innerSize, dstAxis);
            });
            // Same node and saved state CpuEngine records.
            Autodiff.DifferentiableOps.RecordBinary("TensorIndexCopy", result, tensor, source,
                Autodiff.BackwardFunctions<T>.IndexCopyBackward, savedState: new object[] { axis, indices });
            return result;
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorIndexCopy(tensor, axis, indices, source);
        }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorIndexFill<T>(Tensor<T> tensor, int axis, Tensor<int> indices, T value)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);

        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        int rank = tensor.Rank;
        int ax = axis < 0 ? axis + rank : axis;
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive
            || ax < 0 || ax >= rank || indices.Rank != 1 || !TryGetBackend(out var backend))
            return base.TensorIndexFill(tensor, axis, indices, value);
        try
        {
            var ct = tensor.IsContiguous ? tensor : tensor.Contiguous();
            var ci = indices.IsContiguous ? indices : indices.Contiguous();
            int dstAxis = tensor._shape[ax], idxAxis = indices.Length, n = tensor.Length;
            int outerSize = 1; for (int k = 0; k < ax; k++) outerSize *= tensor._shape[k];
            int innerSize = 1; for (int k = ax + 1; k < rank; k++) innerSize *= tensor._shape[k];
            float fill = ToFloatScalar(value);

            if (!HasResidentIndexStorage(ci))
            {
                using var indexDataLease = ci.LeaseReadMemory();
                var indexData = ReadOnlyKernelArray.Of(indexDataLease.Memory);
                for (int i = 0; i < idxAxis; i++)
                    if (indexData[i] < 0 || indexData[i] >= dstAxis)
                        throw new IndexOutOfRangeException(
                            $"indices[{i}]={indexData[i]} out of range for axis size {dstAxis}");
            }
            using var bufIn = GetOrAllocateBuffer(backend, ct);
            using var bufIdx = GetOrAllocateInt32IndexBuffer(backend, ci, originalIndices: indices, upperBound: dstAxis);
            var result = DispatchDeferredGpuOp<T>(backend, n, (int[])tensor._shape.Clone(), output =>
            {
                backend.Copy(bufIn.Buffer, output, n);
                backend.IndexWrite(output, bufIdx.Buffer, bufIn.Buffer, fill, mode: 1,
                    outerSize, idxAxis, innerSize, dstAxis);
            });
            Autodiff.DifferentiableOps.RecordUnary("TensorIndexFill", result, tensor,
                Autodiff.BackwardFunctions<T>.IndexFillBackward, savedState: new object[] { axis, indices });
            return result;
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorIndexFill(tensor, axis, indices, value);
        }
    }

    /// <inheritdoc/>
    public override Tensor<int> Nms<T>(Tensor<T> boxes, Tensor<T> scores, double iouThreshold)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.DataDependentOutputShape);

        if (boxes is null) throw new ArgumentNullException(nameof(boxes));
        if (scores is null) throw new ArgumentNullException(nameof(scores));
        if (boxes.Rank != 2 || boxes._shape[1] != 4)
            throw new ArgumentException("Nms requires rank-2 boxes [N, 4].", nameof(boxes));
        if (scores.Rank != 1 || scores._shape[0] != boxes._shape[0])
            throw new ArgumentException("scores must be rank-1 with length N.");
        if (typeof(T) != typeof(float) || boxes._shape[0] == 0 || boxes._shape[0] > 16_777_216 ||
            !TryGetBackend(out var backend) ||
            backend is not INmsBackend nmsBackend)
            return base.Nms(boxes, scores, iouThreshold);
        return NmsResident(boxes, scores, null, (float)iouThreshold, backend, nmsBackend);
    }

    /// <inheritdoc/>
    public override Tensor<int> BatchedNms<T>(
        Tensor<T> boxes, Tensor<T> scores, Tensor<int> classIds, double iouThreshold)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.DataDependentOutputShape);

        if (boxes is null) throw new ArgumentNullException(nameof(boxes));
        if (scores is null) throw new ArgumentNullException(nameof(scores));
        if (classIds is null) throw new ArgumentNullException(nameof(classIds));
        if (boxes.Rank != 2 || boxes._shape[1] != 4)
            throw new ArgumentException("BatchedNms requires rank-2 boxes [N, 4].", nameof(boxes));
        int length = boxes._shape[0];
        if (scores.Rank != 1 || scores._shape[0] != length)
            throw new ArgumentException("scores must be rank-1 with length N.", nameof(scores));
        if (classIds.Rank != 1 || classIds.Length != length)
            throw new ArgumentException("classIds must be rank-1 with length N.", nameof(classIds));
        if (typeof(T) != typeof(float) || length == 0 || length > 16_777_216 ||
            !TryGetBackend(out var backend) || backend is not INmsBackend nmsBackend)
            return base.BatchedNms(boxes, scores, classIds, iouThreshold);
        return NmsResident(boxes, scores, classIds, (float)iouThreshold, backend, nmsBackend);
    }

    private Tensor<int> NmsResident<T>(
        Tensor<T> boxes,
        Tensor<T> scores,
        Tensor<int>? classIds,
        float iouThreshold,
        IDirectGpuBackend backend,
        INmsBackend nmsBackend)
    {
        int length = boxes._shape[0];
        using var boxBuffer = GetOrAllocateBuffer(backend, boxes);
        using var scoreBuffer = GetOrAllocateBuffer(backend, scores);
        using var classBuffer = classIds is null
            ? AllocateOutputBuffer(backend, 1)
            : GetOrAllocateBuffer(backend, classIds);
        using var suppressed = AllocateFullyWrittenOutputBuffer(backend, length);
        using var capacity = AllocateOutputBuffer(backend, length);
        using var countBuffer = AllocateOutputBuffer(backend, 1);
        backend.Fill(suppressed.Buffer, 0f, length);
        if (classIds is null) backend.Fill(classBuffer.Buffer, 0f, 1);
        nmsBackend.Nms(
            boxBuffer.Buffer,
            scoreBuffer.Buffer,
            classBuffer.Buffer,
            suppressed.Buffer,
            capacity.Buffer,
            countBuffer.Buffer,
            length,
            iouThreshold,
            classIds is null ? 0 : 1);
        backend.Synchronize();
        int count = checked((int)backend.DownloadBuffer(countBuffer.Buffer)[0]);
        if (count < 0 || count > length)
            throw new InvalidOperationException(
                $"GPU NMS returned invalid count {count} for input length {length}.");
        if (count == 0) return new Tensor<int>(new[] { 0 });

        var exactOutput = backend.AllocateBuffer(count);
        bool handedOff = false;
        try
        {
            backend.Copy(capacity.Buffer, 0, exactOutput, 0, count);
            var result = DeferTensorResult<int>(backend, exactOutput, count, new[] { count });
            handedOff = true;
            return result;
        }
        finally
        {
            if (!handedOff) exactOutput.Dispose();
        }
    }

    /// <inheritdoc/>
    public override Tensor<int> MasksToBoxes<T>(Tensor<T> masks)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.MixedElementTypes);

        if (masks is null) throw new ArgumentNullException(nameof(masks));
        if (masks.Rank != 3) throw new ArgumentException("MasksToBoxes requires rank-3 masks [N, H, W].");
        if (typeof(T) != typeof(float) || !TryGetBackend(out var backend))
            return base.MasksToBoxes(masks);
        int N = masks._shape[0], H = masks._shape[1], W = masks._shape[2];
        if (N == 0) return base.MasksToBoxes(masks);
        try
        {
            var c = masks.IsContiguous ? masks : masks.Contiguous();
            using var bufIn = GetOrAllocateBuffer(backend, c);
            return DispatchDeferredGpuOp<int>(backend, N * 4, new[] { N, 4 }, output =>
                backend.MasksToBoxes(bufIn.Buffer, output, N, H, W));
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("MasksToBoxes", capabilityGap); return base.MasksToBoxes(masks); }
    }

    /// <inheritdoc/>
    public override Tensor<int> TensorHistogramDD<T>(Tensor<T> samples, int[] bins, T[] mins, T[] maxs)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.MixedElementTypes);

        if (samples is null) throw new ArgumentNullException(nameof(samples));
        if (bins is null) throw new ArgumentNullException(nameof(bins));
        if (mins is null) throw new ArgumentNullException(nameof(mins));
        if (maxs is null) throw new ArgumentNullException(nameof(maxs));
        if (typeof(T) != typeof(float) || samples.Rank != 2 || bins.Length != samples._shape[1]
            || mins.Length != samples._shape[1] || maxs.Length != samples._shape[1] || !TryGetBackend(out var backend))
            return base.TensorHistogramDD(samples, bins, mins, maxs);
        int n = samples._shape[0], d = samples._shape[1];
        int total = 1; foreach (var bb in bins) total *= bb;
        if (total <= 0) return base.TensorHistogramDD(samples, bins, mins, maxs);
        try
        {
            var cs = samples.IsContiguous ? samples : samples.Contiguous();
            using var bufSamp = GetOrAllocateBuffer(backend, cs);
            using var bufBins = new OwnedBuffer(backend.AllocateIntBuffer(bins), true);
            using var bufMins = GetOrAllocateBuffer(backend, (T[])(object)((float[])(object)mins).Clone());
            using var bufMaxs = GetOrAllocateBuffer(backend, (T[])(object)((float[])(object)maxs).Clone());
            return DispatchDeferredGpuOp<int>(backend, total, (int[])bins.Clone(), output =>
            {
                backend.Fill(output, 0f, total);
                backend.HistogramDD(bufSamp.Buffer, output, bufBins.Buffer,
                    bufMins.Buffer, bufMaxs.Buffer, n, d);
            });
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorHistogramDD", capabilityGap); return base.TensorHistogramDD(samples, bins, mins, maxs); }
    }

    /// <inheritdoc/>
    public override Tensor<int> TensorBinCount(Tensor<int> input, int? minLength = null)
    {
        using var __gpuOp = EnterGpuOp();
        Compilation.GraphMode.ThrowIfInferenceUnsupported(
            Compilation.GraphCaptureLimitation.DataDependentOutputShape);

        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank != 1) throw new ArgumentException("BinCount requires a 1-D int tensor");
        if (minLength < 0)
            throw new ArgumentOutOfRangeException(nameof(minLength), "BinCount minLength must be non-negative.");
        if (!TryGetBackend(out var backend))
            return base.TensorBinCount(input, minLength);

        int minimumLength = minLength ?? 0;
        if (input.Length == 0)
        {
            if (minimumLength == 0) return new Tensor<int>(new[] { 0 });
            return DispatchDeferredGpuOp<int>(backend, minimumLength, new[] { minimumLength },
                output => backend.Fill(output, 0f, minimumLength));
        }

        // IEEE-754 binary32 exact integer cutoff (2^24): counts and float-compared indices remain exact below/at this bound.
        const int MaxExactFloatBinCount = 1 << 24;

        if (input.Length > MaxExactFloatBinCount)
        {
            if (ThrowOnGpuKernelFallback)
                throw new NotSupportedException(
                    "Resident BinCount requires at most 16,777,216 inputs because counts use the common exact float-integer GPU representation.");
            return base.TensorBinCount(input, minLength);
        }

        var contiguousInput = input.IsContiguous ? input : input.Contiguous();
        if (AiDotNet.Tensors.Engines.DirectGpu.SparseRoutingResolver.Resolve(backend) is { } sr)
        {
            try
            {
                using var rawInput = GetOrAllocateInt32IndexBuffer(backend, contiguousInput);
                using var intBounds = AllocateFullyWrittenOutputBuffer(backend, 2);
                sr.MinMaxInt32(rawInput.Buffer, intBounds.Buffer, contiguousInput.Length);
                backend.Synchronize();
                float[] rawMinMax = backend.DownloadBuffer(intBounds.Buffer);
                if (rawMinMax is null || rawMinMax.Length < 2)
                    throw new InvalidOperationException("MinMaxInt32 returned fewer than 2 elements.");
                var unpackedMinMax = new int[2];
                Buffer.BlockCopy(rawMinMax, 0, unpackedMinMax, 0, 2 * sizeof(int));
                int minInt = unpackedMinMax[0];
                int maxInt = unpackedMinMax[1];
                if (minInt < 0)
                    throw new ArgumentException(
                        $"BinCount requires non-negative ints; got {minInt}", nameof(input));

                int exactObservedLength = checked(maxInt + 1);
                int exactOutputLength = Math.Max(minimumLength, exactObservedLength);
                if (exactOutputLength == 0)
                    return new Tensor<int>(new[] { 0 });

                using var outBuf = AllocateFullyWrittenOutputBuffer(backend, exactOutputLength);
                sr.CountIndicesInt32(rawInput.Buffer, outBuf.Buffer, contiguousInput.Length, exactOutputLength);
                var counted = DeferTensorResult<int>(backend, outBuf.Buffer, exactOutputLength, new[] { exactOutputLength });
                outBuf.RelinquishOwnership();
                return counted;
            }
            catch (NotSupportedException capabilityGap)
            {
                GpuLaunchProbe.OnFallback("TensorBinCount", capabilityGap);
            }
        }

        if (!HasResidentIndexStorage(contiguousInput))
        {
            var hostData = contiguousInput.ReadFlattened().Span;
            int hostMin = hostData[0], hostMax = hostData[0];
            for (int i = 1; i < hostData.Length; i++)
            {
                int v = hostData[i];
                if (v < hostMin) hostMin = v;
                if (v > hostMax) hostMax = v;
            }
            if (hostMin < 0)
                throw new ArgumentException(
                    $"BinCount requires non-negative ints; got {hostMin}", nameof(input));
            if (hostMax >= MaxExactFloatBinCount)
            {
                if (ThrowOnGpuKernelFallback)
                    throw new NotSupportedException(
                        "Float-comparison BinCount fallback requires values below 16,777,216.");
                return base.TensorBinCount(input, minLength);
            }
        }

        // Fallback when ISparseRoutingBackend is unavailable (e.g. non-eager deferred recording or custom backend).
        using var inputBuffer = GetOrAllocateBuffer(backend, input);
        using var negated = AllocateOutputBuffer(backend, input.Length);
        using var maximum = AllocateOutputBuffer(backend, 1);
        using var negatedMaximum = AllocateOutputBuffer(backend, 1);
        using var bounds = AllocateOutputBuffer(backend, 2);
        backend.MaxAxis(inputBuffer.Buffer, maximum.Buffer, 1, input.Length);
        backend.Negate(inputBuffer.Buffer, negated.Buffer, input.Length);
        backend.MaxAxis(negated.Buffer, negatedMaximum.Buffer, 1, input.Length);
        backend.Copy(maximum.Buffer, 0, bounds.Buffer, 0, 1);
        backend.Copy(negatedMaximum.Buffer, 0, bounds.Buffer, 1, 1);
        backend.Synchronize();
        float[] observedBounds = backend.DownloadBuffer(bounds.Buffer);
        float maxValue = observedBounds[0];
        float minValue = -observedBounds[1];
        if (minValue < 0f)
            throw new ArgumentException(
                $"BinCount requires non-negative ints; got {(int)minValue}", nameof(input));
        if (maxValue >= MaxExactFloatBinCount)
        {
            if (ThrowOnGpuKernelFallback)
                throw new NotSupportedException(
                    "Float-comparison BinCount fallback requires values below 16,777,216.");
            return base.TensorBinCount(input, minLength);
        }

        int observedLength = checked((int)maxValue + 1);
        int outputLength = Math.Max(minimumLength, observedLength);

        using var scalar = AllocateOutputBuffer(backend, input.Length);
        using var matches = AllocateOutputBuffer(backend, input.Length);
        using var count = AllocateOutputBuffer(backend, 1);
        return DispatchDeferredGpuOp<int>(backend, outputLength, new[] { outputLength }, output =>
        {
            for (int bin = 0; bin < outputLength; bin++)
            {
                backend.Fill(scalar.Buffer, bin, input.Length);
                backend.Equal(inputBuffer.Buffer, scalar.Buffer, matches.Buffer, input.Length);
                backend.SumAxis(matches.Buffer, count.Buffer, 1, input.Length);
                backend.Copy(count.Buffer, 0, output, bin, 1);
            }
        });
    }

    /// <inheritdoc/>
    public override Tensor<T> TimeStretch<T>(Tensor<T> waveform, double rate, int nFft = 512, int hopLength = 128)
    {
        // Single-precision kernel: a preserved double is computed by the CPU engine.
        if (RefusesDoubleNarrowing<T>())
            return base.TimeStretch(waveform, rate, nFft, hopLength);
        using var __gpuOp = EnterGpuOp();
        if (waveform is null) throw new ArgumentNullException(nameof(waveform));
        if (rate <= 0) throw new ArgumentException("rate must be positive.");
        if (nFft < 2) throw new ArgumentException("nFft must be at least 2 (Hann window divides by nFft-1).");
        if (hopLength <= 0) throw new ArgumentException("hopLength must be positive.");
        if (System.Math.Abs(rate - 1.0) < 1e-12)
        {
            if (typeof(T) == typeof(float) && TryGetBackend(out var copyBackend))
            {
                using var inputBuffer = GetOrAllocateBuffer(copyBackend, waveform);
                return DispatchDeferredGpuOp<T>(copyBackend, waveform.Length, waveform.Shape.ToArray(),
                    output => copyBackend.Copy(inputBuffer.Buffer, output, waveform.Length));
            }
            return (Tensor<T>)waveform.Clone();
        }
        if (typeof(T) != typeof(float) || !TryGetBackend(out var backend))
            return base.TimeStretch(waveform, rate, nFft, hopLength);
        try
        {
            int rank0 = waveform.Rank;
            int L = waveform._shape[rank0 - 1];
            int pad = nFft / 2; int Lp = L + 2 * pad;
            int batch = L == 0 ? 0 : waveform.Length / L;
            int numFrames = (Lp - nFft) / hopLength + 1;
            int numFreqs = nFft / 2 + 1;
            if (batch == 0 || numFrames <= 0 || pad >= L)
                return base.TimeStretch(waveform, rate, nFft, hopLength);
            // STFT output is [.., numFreqs, numFrames] with TIME contiguous-inner, and PhaseVocoder now
            // uses that layout directly. This used to pass the two swapped (nFramesV = numFreqs,
            // nFreqV = numFrames) to reproduce a CPU defect that interpolated across frequency bins;
            // both the CPU vocoder and every backend kernel now interpolate along time, so the values
            // are passed with their natural meaning and outFrames comes from the FRAME count.
            int leading = batch;
            int outFrames = (int)System.Math.Floor(numFrames / rate);
            if (outFrames < 1) outFrames = 1;
            int targetLen = (int)System.Math.Round((double)L / rate);
            // CpuEngine.TimeStretch ends with ISTFT(..., center: true, length: targetLen), and an
            // explicitly requested length is now honoured VERBATIM. This used to read
            // `targetLen - nFft` to compensate for ISTFT subtracting nFft even when length was given —
            // that subtraction was the ISTFT length bug fixed earlier in this branch, so the
            // compensation now double-subtracts and truncates the output by nFft samples
            // (TimeStretch[128;r1.5;n16] gave gpu=69 against cpu=85 and oracle=85).
            int outputLength = targetLen;
            if (outFrames <= 0 || outputLength <= 0)
                return base.TimeStretch(waveform, rate, nFft, hopLength);

            var warr = new float[nFft];
            for (int i = 0; i < nFft; i++) warr[i] = (float)(0.5 - 0.5 * System.Math.Cos(2.0 * System.Math.PI * i / (nFft - 1)));
            var cw = waveform.IsContiguous ? waveform : waveform.Contiguous();
            using var bufWave = GetOrAllocateBuffer(backend, cw);
            using var bufWin = GetOrAllocateBuffer(backend, (T[])(object)warr);
            using var bufPadded = AllocateOutputBuffer(backend, batch * Lp);
            backend.ReflectPad1d(bufWave.Buffer, bufPadded.Buffer, batch, L, Lp, pad);
            int stftLen = batch * numFreqs * numFrames;
            using var bufMag = AllocateOutputBuffer(backend, stftLen);
            using var bufPhase = AllocateOutputBuffer(backend, stftLen);
            backend.StftMagPhase(bufPadded.Buffer, bufWin.Buffer, bufMag.Buffer, bufPhase.Buffer, batch, Lp, nFft, hopLength, numFrames, numFreqs);
            // Vocoder output is [leading, numFreqs, outFrames] — same layout as the input with only
            // the TIME axis resized.
            int newLen = leading * numFreqs * outFrames;
            using var bufNewMag = AllocateOutputBuffer(backend, newLen);
            using var bufNewPhase = AllocateOutputBuffer(backend, newLen);
            backend.PhaseVocoder(bufMag.Buffer, bufPhase.Buffer, bufNewMag.Buffer, bufNewPhase.Buffer, leading, numFrames, numFreqs, outFrames, (float)rate);
            int outTotal = batch * outputLength;
            // ISTFT sees the vocoder output as [numFreqs, outFrames]. Build the full
            // conj-symmetric spectrum first (replays the CPU two passes in order), then inverse-DFT it.
            // One nFft-point spectrum per OUTPUT frame.
            using var bufSpecRe = AllocateOutputBuffer(backend, batch * outFrames * nFft);
            using var bufSpecIm = AllocateOutputBuffer(backend, batch * outFrames * nFft);
            backend.BuildSpectrum(bufNewMag.Buffer, bufNewPhase.Buffer, bufSpecRe.Buffer, bufSpecIm.Buffer, batch, numFreqs, outFrames, nFft);
            using var bufWinSum = AllocateOutputBuffer(backend, outTotal);
            var bufResult = AllocateFullyWrittenOutputBuffer(backend, outTotal);
            backend.Fill(bufResult.Buffer, 0f, outTotal);
            backend.Fill(bufWinSum.Buffer, 0f, outTotal);
            backend.IstftFromSpectrum(bufSpecRe.Buffer, bufSpecIm.Buffer, bufWin.Buffer, bufResult.Buffer, bufWinSum.Buffer, batch, outFrames, nFft, hopLength, outputLength, 1);
            backend.IstftNormalize(bufResult.Buffer, bufWinSum.Buffer, outTotal);
            backend.Synchronize();   // all `using` intermediates feed the deferred result — force compute first
            var outShape = new int[rank0];
            for (int i = 0; i < rank0 - 1; i++) outShape[i] = waveform._shape[i];
            outShape[rank0 - 1] = outputLength;
            var result = DeferTensorResult<T>(backend, bufResult.Buffer, outTotal, outShape);
            bufResult.RelinquishOwnership();
            return result;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TimeStretch", capabilityGap); return base.TimeStretch(waveform, rate, nFft, hopLength); }
    }

    /// <inheritdoc/>
    public override Tensor<T> PitchShift<T>(Tensor<T> waveform, int sampleRate, double nSteps,
        int nFft = 512, int hopLength = 128)
    {
        using var __gpuOp = EnterGpuOp();
        if (waveform is null) throw new ArgumentNullException(nameof(waveform));
        double rate = System.Math.Pow(2.0, nSteps / 12.0);
        if (typeof(T) != typeof(float) || !TryGetBackend(out _))
            return base.PitchShift(waveform, sampleRate, nSteps, nFft, hopLength);

        var stretched = TimeStretch(waveform, 1.0 / rate, nFft, hopLength);
        int shiftedRate = (int)System.Math.Round(sampleRate * rate);
        return Resample(stretched, shiftedRate, sampleRate);
    }

    /// <inheritdoc/>
    public override Tensor<T> Spectrogram<T>(Tensor<T> waveform, int nFft, int hopLength, int winLength, Tensor<T>? window = null)
    {
        using var __gpuOp = EnterGpuOp();
        if (waveform is null) throw new ArgumentNullException(nameof(waveform));
        if (typeof(T) != typeof(float) || nFft <= 0 || hopLength <= 0 || !TryGetBackend(out var backend))
            return base.Spectrogram(waveform, nFft, hopLength, winLength, window);
        // Build the window (must be length nFft for STFT). Match CpuEngine.HannWindow exactly.
        Tensor<T> win;
        if (window is not null) win = window;
        else
        {
            var warr = new T[winLength];
            var wf = (float[])(object)warr;
            for (int i = 0; i < winLength; i++)
                wf[i] = (float)(0.5 - 0.5 * System.Math.Cos(2.0 * System.Math.PI * i / System.Math.Max(1, winLength - 1)));
            win = new Tensor<T>(warr, new[] { winLength });
        }
        if (win.Length != nFft)
            return base.Spectrogram(waveform, nFft, hopLength, winLength, window);
        try
        {
            int rank = waveform.Rank;
            int L = waveform._shape[rank - 1];
            int pad = nFft / 2;                 // Spectrogram always uses STFT center:true
            int Lp = L + 2 * pad;
            int batch = L == 0 ? 0 : waveform.Length / L;
            int numFrames = (Lp - nFft) / hopLength + 1;
            int numFreqs = nFft / 2 + 1;
            if (batch == 0 || numFrames <= 0 || pad >= L)   // reflect needs pad < L
                return base.Spectrogram(waveform, nFft, hopLength, winLength, window);
            var newShape = new int[rank + 1];
            for (int i = 0; i < rank - 1; i++) newShape[i] = waveform._shape[i];
            newShape[rank - 1] = numFreqs;
            newShape[rank] = numFrames;
            int outLen = batch * numFreqs * numFrames;

            var cw = waveform.IsContiguous ? waveform : waveform.Contiguous();
            var cwin = win.IsContiguous ? win : win.Contiguous();
            using var bufWave = GetOrAllocateBuffer(backend, cw);
            using var bufWin = GetOrAllocateBuffer(backend, cwin);
            using var bufPadded = AllocateOutputBuffer(backend, batch * Lp);
            backend.ReflectPad1d(bufWave.Buffer, bufPadded.Buffer, batch, L, Lp, pad);
            var bufMag = AllocateOutputBuffer(backend, outLen);
            var bufPhase = AllocateOutputBuffer(backend, outLen);
            // FinishGpuOp takes ownership of the buffer it is handed, so these two are only safe to
            // leave undisposed once it has returned for each. Anything before that - the kernel
            // launch, the synchronize, or the first handoff - throws into the catch below, which
            // falls back to the CPU path and would otherwise strand the allocations on the device.
            // A repeatedly failing GPU path would then exhaust device memory rather than degrade.
            bool magHandedOff = false;
            bool phaseHandedOff = false;
            try
            {
                backend.StftMagPhase(bufPadded.Buffer, bufWin.Buffer, bufMag.Buffer, bufPhase.Buffer, batch, Lp, nFft, hopLength, numFrames, numFreqs);
                // Force the stft compute to finish while the intermediate `bufPadded` is still alive (it is
                // `using` and feeds the kernel). FinishGpuOp only defers the DOWNLOAD, not the compute, so
                // without this the padded buffer could be freed before a deferred materialization runs the
                // kernel — a use-after-free. mag/phase still stay GPU-resident (deferred download).
                backend.Synchronize();
                var magArr = FinishGpuOp<T>(backend, bufMag, outLen);
                magHandedOff = true;
                var mag = new Tensor<T>(magArr, newShape);

                // The companion output is only needed to seed the backward pass, and RecordUnary
                // returns on its first line when no tape is active. Materialising it during
                // inference therefore buys nothing and costs something: FinishGpuOp registers a
                // pending device-to-host download and puts the buffer in the activation cache,
                // where it can displace an activation that is actually wanted and be paid for
                // again on eviction. Left unclaimed, the finally block below frees it outright.
                if (DifferentiableOps.IsRecording<T>())
                {
                    var phaseArr = FinishGpuOp<T>(backend, bufPhase, outLen);
                    phaseHandedOff = true;
                    var phase = new Tensor<T>(phaseArr, (int[])newShape.Clone());
                    int origLength = waveform._shape[rank - 1];
                    DifferentiableOps.RecordUnary("Spectrogram", mag, waveform,
                        BackwardFunctions<T>.SpectrogramBackward, new object[] { nFft, hopLength, win, phase, origLength });
                }

                return mag;
            }
            finally
            {
                if (!magHandedOff) { bufMag.Dispose(); }
                if (!phaseHandedOff) { bufPhase.Dispose(); }
            }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("Spectrogram", capabilityGap); return base.Spectrogram(waveform, nFft, hopLength, winLength, window); }
    }

    /// <summary>
    /// GPU phase spectrogram. The same <c>StftMagPhase</c> kernel Spectrogram already runs, keeping
    /// the output that one discards.
    /// </summary>
    public override Tensor<T> StftPhase<T>(Tensor<T> waveform, int nFft, int hopLength, int winLength, Tensor<T>? window = null)
    {
        using var __gpuOp = EnterGpuOp();
        if (waveform is null) throw new ArgumentNullException(nameof(waveform));

        // IsInferenceTrace defers to the base, which is the only implementation that calls
        // CaptureInferenceKernel. Computing here instead would produce the right tensor and add
        // nothing to the inference graph, so a compiled replay would reuse this trace-time result
        // in place of the live waveform and window. GroupNorm bails on the same condition for the
        // same reason. Note GraphCaptureParityTests cannot catch this: it builds a CpuEngine, so it
        // exercises the base path and never reaches this override.
        if (Compilation.GraphMode.IsInferenceTrace
            || typeof(T) != typeof(float) || nFft <= 0 || hopLength <= 0 || !TryGetBackend(out var backend))
            return base.StftPhase(waveform, nFft, hopLength, winLength, window);
        // Build the window (must be length nFft for STFT). Match CpuEngine.HannWindow exactly.
        Tensor<T> win;
        if (window is not null) win = window;
        else
        {
            var warr = new T[winLength];
            var wf = (float[])(object)warr;
            for (int i = 0; i < winLength; i++)
                wf[i] = (float)(0.5 - 0.5 * System.Math.Cos(2.0 * System.Math.PI * i / System.Math.Max(1, winLength - 1)));
            win = new Tensor<T>(warr, new[] { winLength });
        }
        if (win.Length != nFft)
            return base.StftPhase(waveform, nFft, hopLength, winLength, window);
        try
        {
            int rank = waveform.Rank;
            int L = waveform._shape[rank - 1];
            int pad = nFft / 2;                 // StftPhase always uses STFT center:true
            int Lp = L + 2 * pad;
            int batch = L == 0 ? 0 : waveform.Length / L;
            int numFrames = (Lp - nFft) / hopLength + 1;
            int numFreqs = nFft / 2 + 1;
            if (batch == 0 || numFrames <= 0 || pad >= L)   // reflect needs pad < L
                return base.StftPhase(waveform, nFft, hopLength, winLength, window);
            var newShape = new int[rank + 1];
            for (int i = 0; i < rank - 1; i++) newShape[i] = waveform._shape[i];
            newShape[rank - 1] = numFreqs;
            newShape[rank] = numFrames;
            int outLen = batch * numFreqs * numFrames;

            var cw = waveform.IsContiguous ? waveform : waveform.Contiguous();
            var cwin = win.IsContiguous ? win : win.Contiguous();
            using var bufWave = GetOrAllocateBuffer(backend, cw);
            using var bufWin = GetOrAllocateBuffer(backend, cwin);
            using var bufPadded = AllocateOutputBuffer(backend, batch * Lp);
            backend.ReflectPad1d(bufWave.Buffer, bufPadded.Buffer, batch, L, Lp, pad);
            var bufMag = AllocateOutputBuffer(backend, outLen);
            var bufPhase = AllocateOutputBuffer(backend, outLen);
            // FinishGpuOp takes ownership of the buffer it is handed, so these two are only safe to
            // leave undisposed once it has returned for each. Anything before that - the kernel
            // launch, the synchronize, or the first handoff - throws into the catch below, which
            // falls back to the CPU path and would otherwise strand the allocations on the device.
            // A repeatedly failing GPU path would then exhaust device memory rather than degrade.
            bool magHandedOff = false;
            bool phaseHandedOff = false;
            try
            {
                backend.StftMagPhase(bufPadded.Buffer, bufWin.Buffer, bufMag.Buffer, bufPhase.Buffer, batch, Lp, nFft, hopLength, numFrames, numFreqs);
                // Finish the compute while `bufPadded` is still alive: FinishGpuOp defers only the
                // DOWNLOAD, so without this the padded buffer could be freed before a deferred
                // materialization runs the kernel. Same reasoning as Spectrogram above.
                backend.Synchronize();
                var phaseArr = FinishGpuOp<T>(backend, bufPhase, outLen);
                phaseHandedOff = true;
                var phase = new Tensor<T>(phaseArr, newShape);

                // The companion output is only needed to seed the backward pass, and RecordUnary
                // returns on its first line when no tape is active. Materialising it during
                // inference therefore buys nothing and costs something: FinishGpuOp registers a
                // pending device-to-host download and puts the buffer in the activation cache,
                // where it can displace an activation that is actually wanted and be paid for
                // again on eviction. Left unclaimed, the finally block below frees it outright.
                // Mirror of the Spectrogram contract: that one saves the phase it discards, this
                // one saves the magnitude, which the phase adjoint needs to scale each bin by 1/|C|.
                if (DifferentiableOps.IsRecording<T>())
                {
                    var magArr = FinishGpuOp<T>(backend, bufMag, outLen);
                    magHandedOff = true;
                    var mag = new Tensor<T>(magArr, (int[])newShape.Clone());
                    int origLength = waveform._shape[rank - 1];
                    DifferentiableOps.RecordUnary("StftPhase", phase, waveform,
                        BackwardFunctions<T>.StftPhaseBackward, new object[] { nFft, hopLength, win, mag, origLength });
                }

                return phase;
            }
            finally
            {
                if (!magHandedOff) { bufMag.Dispose(); }
                if (!phaseHandedOff) { bufPhase.Dispose(); }
            }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("StftPhase", capabilityGap); return base.StftPhase(waveform, nFft, hopLength, winLength, window); }
    }

    // The 3-argument backward entry points are the adjoint of the 3-argument (narrow) GridSample
    // forward, which uses torchvision's DEFAULTS: align_corners=false, padding_mode='zeros'.
    // These passed alignCorners: true, matching the narrow CPU forward's old (size-1)/2 mapping.
    // Once CpuEngine was corrected to the documented defaults these became the adjoint of a forward
    // that no longer exists, which is what the OpParity oracle caught: CPU 6-71 ULP vs GPU ~1e9 ULP.
    // The underlying GPU kernels need no change — they take alignCorners and paddingMode as runtime
    // parameters and already implement both conventions, including gradMult = 0.5 * size for the
    // align_corners=false branch.

    /// <inheritdoc/>
    Tensor<T> IEngine.GridSampleBackwardInput<T>(Tensor<T> gradOutput, Tensor<T> grid, int[] inputShape)
        => GridSampleBackwardInput(
            gradOutput, grid, inputShape, GridSampleMode.Bilinear, GridSamplePadding.Zeros, alignCorners: false);

    /// <inheritdoc/>
    Tensor<T> IEngine.GridSampleBackwardGrid<T>(Tensor<T> gradOutput, Tensor<T> input, Tensor<T> grid)
        => GridSampleBackwardGrid(
            gradOutput, input, grid, GridSampleMode.Bilinear, GridSamplePadding.Zeros, alignCorners: false);

    /// <inheritdoc/>
    public override Tensor<T> GridSampleBackwardInput<T>(Tensor<T> gradOutput, Tensor<T> grid, int[] inputShape,
        GridSampleMode mode, GridSamplePadding padding, bool alignCorners)
    {
        using var __gpuOp = EnterGpuOp();
        if (gradOutput is null) throw new ArgumentNullException(nameof(gradOutput));
        if (grid is null) throw new ArgumentNullException(nameof(grid));
        if (inputShape is null) throw new ArgumentNullException(nameof(inputShape));
        // NCHW (PyTorch): inputShape [N,C,H,W], gradOutput [N,C,outH,outW], grid [N,outH,outW,2].
        //
        // The kernel hardcodes the align_corners=TRUE mapping src = (g+1)*(S-1)/2. It used to bail
        // whenever alignCorners was false, which is the torchvision DEFAULT and the convention this
        // engine standardised on — so the kernel never ran and GpuResidencyProbeTests measured 0/1
        // launches for this op.
        //
        // No kernel change is needed, because the two conventions differ by a pure RESCALE of the grid:
        //     align=false: src = (g+1)*S/2 - 0.5
        //     align=true : src = (g'+1)*(S-1)/2
        // Equating them gives g' = g * S/(S-1), independently per axis. So pre-scaling the grid makes the
        // align-true kernel compute the align-false mapping exactly. Composed from portable primitives
        // (DeinterleaveComplex/Scale/InterleaveComplex), so it works on all six backends at once rather
        // than threading a flag through six kernel sources and six wrappers.
        //
        // S == 1 makes S/(S-1) undefined; align_corners=false with a size-1 axis is degenerate, so defer.
        //
        // Every mode and padding first runs the geometry backend's mode-aware kernel, the exact derivative of its
        // GridSample2D forward with PyTorch's padding rules (#1680). This kernel is the fallback for a backend
        // without one; it zeroes the grid gradient at a coordinate exactly on pixel -1, where PyTorch's is one-sided.
        if (TryGridSampleModeBackwardInput(gradOutput, grid, inputShape, mode, padding, alignCorners, out var modeGrad))
            return modeGrad;
        if (typeof(T) != typeof(float) || mode != GridSampleMode.Bilinear || padding != GridSamplePadding.Zeros
            || inputShape.Length != 4 || gradOutput.Rank != 4 || grid.Rank != 4
            || (!alignCorners && (inputShape[2] <= 1 || inputShape[3] <= 1))
            || !TryGetBackend(out var backend))
            return base.GridSampleBackwardInput(gradOutput, grid, inputShape, mode, padding, alignCorners);
        int N = inputShape[0], C = inputShape[1], H = inputShape[2], W = inputShape[3];
        int outH = gradOutput._shape[2], outW = gradOutput._shape[3];
        int inSize = N * H * W * C;
        using var bufGO = GetOrAllocateBuffer(backend, gradOutput);
        using var bufGrid = GetOrAllocateBuffer(backend, grid);
        // g' = g * S/(S-1) per axis; see the derivation above. Identity when alignCorners is already true.
        using var bufGridAdj = AlignFalseGridToAlignTrue(
            backend, bufGrid.Buffer, N * outH * outW, H, W, alignCorners);
        var gridForKernel = bufGridAdj?.Buffer ?? bufGrid.Buffer;
        return DispatchDeferredGpuOp<T>(backend, inSize, (int[])inputShape.Clone(), output =>
        {
            backend.Fill(output, 0f, inSize);
            backend.GridSampleBackwardInputNhwc(
                bufGO.Buffer, gridForKernel, output, N, H, W, C, outH, outW);
            // Same lifetime hazard as the chain-rule scratch in GridSampleBackwardGrid below: the
            // rescaled grid is a `using` buffer that returns to the pool once this method returns,
            // while the launch above may still be reading it.
            if (bufGridAdj is not null) backend.Synchronize();
        });
    }

    /// <summary>
    /// GridSample input gradient on the device for any mode and padding, through
    /// <see cref="IGeometryBackwardBackend.GridSample2DBackwardInput"/>. False when the backend has no geometry
    /// kernels or the shapes are not 4D float, so the caller falls back to the CpuEngine reference.
    /// </summary>
    private bool TryGridSampleModeBackwardInput<T>(Tensor<T> gradOutput, Tensor<T> grid, int[] inputShape,
        GridSampleMode mode, GridSamplePadding padding, bool alignCorners, [NotNullWhen(true)] out Tensor<T>? result)
    {
        result = null;
        if (typeof(T) != typeof(float) || inputShape.Length != 4 || gradOutput.Rank != 4
            || grid.Rank != 4 || grid._shape[3] != 2
            || !TryGetBackend(out var backend) || backend is not IGeometryBackwardBackend geom)
            return false;
        int N = inputShape[0], C = inputShape[1], H = inputShape[2], W = inputShape[3];
        int outH = grid._shape[1], outW = grid._shape[2];
        // A mismatched shape would read out of bounds on the device; the CPU reference reports it.
        if (grid._shape[0] != N || !ShapesEqual(gradOutput._shape, new[] { N, C, outH, outW })) return false;
        int inSize = N * C * H * W;
        // An empty input, or no sampling points, has an all-zero (possibly empty) gradient, as on the CPU. A
        // zero-length device buffer cannot be allocated, so it is answered here.
        if (inSize == 0 || gradOutput.Length == 0)
        {
            result = new Tensor<T>((int[])inputShape.Clone());
            return true;
        }

        try
        {
            using var bufGO = GetOrAllocateBuffer(backend, gradOutput);
            using var bufGrid = GetOrAllocateBuffer(backend, grid);
            result = DispatchDeferredGpuOp<T>(backend, inSize, (int[])inputShape.Clone(), output =>
            {
                // The kernel accumulates: several sampling points can read one pixel.
                backend.Fill(output, 0f, inSize);
                geom.GridSample2DBackwardInput(bufGO.Buffer, bufGrid.Buffer, output,
                    N, H, W, C, outH, outW, (int)mode, (int)padding, alignCorners);
            });
            return true;
        }
        catch (NotSupportedException capabilityGap)
        {
            if (ThrowOnGpuKernelFallback) throw;
            GpuLaunchProbe.OnFallback("GridSampleBackwardInput", capabilityGap);
            return false;
        }
    }

    /// <summary>
    /// GridSample grid gradient on the device for any mode and padding, through
    /// <see cref="IGeometryBackwardBackend.GridSample2DBackwardGrid"/>. Falls back like
    /// <see cref="TryGridSampleModeBackwardInput{T}"/>.
    /// </summary>
    private bool TryGridSampleModeBackwardGrid<T>(Tensor<T> gradOutput, Tensor<T> input, Tensor<T> grid,
        GridSampleMode mode, GridSamplePadding padding, bool alignCorners, [NotNullWhen(true)] out Tensor<T>? result)
    {
        result = null;
        if (typeof(T) != typeof(float) || input.Rank != 4 || gradOutput.Rank != 4
            || grid.Rank != 4 || grid._shape[3] != 2
            || !TryGetBackend(out var backend) || backend is not IGeometryBackwardBackend geom)
            return false;
        int N = input._shape[0], C = input._shape[1], H = input._shape[2], W = input._shape[3];
        int outH = grid._shape[1], outW = grid._shape[2];
        if (grid._shape[0] != N || !ShapesEqual(gradOutput._shape, new[] { N, C, outH, outW })) return false;
        // No sampling points, or nothing to sample: the grid gradient is all zero (possibly empty), as on the CPU,
        // and a zero-length device buffer cannot be allocated.
        if (grid.Length == 0 || gradOutput.Length == 0 || input.Length == 0)
        {
            result = new Tensor<T>((int[])grid._shape.Clone());
            return true;
        }

        try
        {
            using var bufGO = GetOrAllocateBuffer(backend, gradOutput);
            using var bufIn = GetOrAllocateBuffer(backend, input);
            using var bufGrid = GetOrAllocateBuffer(backend, grid);
            result = DispatchDeferredGpuOp<T>(backend, N * outH * outW * 2, (int[])grid._shape.Clone(),
                output => geom.GridSample2DBackwardGrid(bufGO.Buffer, bufIn.Buffer, bufGrid.Buffer, output,
                    N, H, W, C, outH, outW, (int)mode, (int)padding, alignCorners),
                fullyWritten: true);
            return true;
        }
        catch (NotSupportedException capabilityGap)
        {
            if (ThrowOnGpuKernelFallback) throw;
            GpuLaunchProbe.OnFallback("GridSampleBackwardGrid", capabilityGap);
            return false;
        }
    }

    /// <summary>
    /// Rescales an <c>align_corners=false</c> grid so an <c>align_corners=true</c> kernel evaluates the
    /// same sampling positions, or returns null when no adjustment is needed.
    /// </summary>
    /// <remarks>
    /// <para>
    /// align=false maps src = (g+1)*S/2 - 0.5 and align=true maps src = (g'+1)*(S-1)/2. Equating them
    /// gives g' = g * S/(S-1), one factor per axis. Component 0 of each grid pair is x (paired with W)
    /// and component 1 is y (paired with H), matching how the kernels read gridBase and gridBase+1.
    /// </para>
    /// <para>
    /// Built from DeinterleaveComplex/Scale/InterleaveComplex, which every backend already implements, so
    /// the two conventions are supported everywhere without duplicating a kernel six times.
    /// </para>
    /// </remarks>
    private OwnedBuffer? AlignFalseGridToAlignTrue(
        IDirectGpuBackend backend, IGpuBuffer gridBuffer, int pairCount, int h, int w, bool alignCorners)
    {
        if (alignCorners || pairCount <= 0) return null;
        var gx = AllocateOutputBuffer(backend, pairCount);
        try
        {
            using var gy = AllocateOutputBuffer(backend, pairCount);
            var adjusted = AllocateOutputBuffer(backend, pairCount * 2);
            try
            {
                backend.DeinterleaveComplex(gridBuffer, gx.Buffer, gy.Buffer, pairCount);
                backend.Scale(gx.Buffer, gx.Buffer, (float)w / (w - 1), pairCount);
                backend.Scale(gy.Buffer, gy.Buffer, (float)h / (h - 1), pairCount);
                backend.InterleaveComplex(gx.Buffer, gy.Buffer, adjusted.Buffer, pairCount);
            }
            catch { adjusted.Dispose(); throw; }
            return adjusted;
        }
        finally { gx.Dispose(); }
    }

    /// <inheritdoc/>
    public override Tensor<T> GridSampleBackwardGrid<T>(Tensor<T> gradOutput, Tensor<T> input, Tensor<T> grid,
        GridSampleMode mode, GridSamplePadding padding, bool alignCorners)
    {
        using var __gpuOp = EnterGpuOp();
        if (gradOutput is null) throw new ArgumentNullException(nameof(gradOutput));
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (grid is null) throw new ArgumentNullException(nameof(grid));
        // Same align_corners handling as GridSampleBackwardInput above — see the derivation there.
        if (TryGridSampleModeBackwardGrid(gradOutput, input, grid, mode, padding, alignCorners, out var modeGrad))
            return modeGrad;
        if (typeof(T) != typeof(float) || mode != GridSampleMode.Bilinear || padding != GridSamplePadding.Zeros
            || input.Rank != 4 || gradOutput.Rank != 4 || grid.Rank != 4
            || (!alignCorners && (input._shape[2] <= 1 || input._shape[3] <= 1))
            || !TryGetBackend(out var backend))
            return base.GridSampleBackwardGrid(gradOutput, input, grid, mode, padding, alignCorners);
        int N = input._shape[0], C = input._shape[1], H = input._shape[2], W = input._shape[3];
        int outH = grid._shape[1], outW = grid._shape[2];
        int pairs = N * outH * outW;
        int gridSize = pairs * 2;
        using var bufGO = GetOrAllocateBuffer(backend, gradOutput);
        using var bufIn = GetOrAllocateBuffer(backend, input);
        using var bufGrid = GetOrAllocateBuffer(backend, grid);
        using var bufGridAdj = AlignFalseGridToAlignTrue(backend, bufGrid.Buffer, pairs, H, W, alignCorners);
        var gridForKernel = bufGridAdj?.Buffer ?? bufGrid.Buffer;
        return DispatchDeferredGpuOp<T>(backend, gridSize, (int[])grid._shape.Clone(), output =>
        {
            backend.GridSampleBackwardGridNhwc(
                bufGO.Buffer, bufIn.Buffer, gridForKernel, output, N, H, W, C, outH, outW);
            if (bufGridAdj is null) return;
            // The kernel differentiated with respect to g', so the chain rule carries the SAME per-axis
            // factor back: dL/dg = dL/dg' * dg'/dg = dL/dg' * S/(S-1). Skipping this would leave the
            // position mapping right and the gradient magnitudes wrong.
            using var gx = AllocateOutputBuffer(backend, pairs);
            using var gy = AllocateOutputBuffer(backend, pairs);
            backend.DeinterleaveComplex(output, gx.Buffer, gy.Buffer, pairs);
            backend.Scale(gx.Buffer, gx.Buffer, (float)W / (W - 1), pairs);
            backend.Scale(gy.Buffer, gy.Buffer, (float)H / (H - 1), pairs);
            backend.InterleaveComplex(gx.Buffer, gy.Buffer, output, pairs);
            // gx/gy are `using` scratch: their `using` declarations return them to the backend pool the
            // moment this callback returns. DispatchDeferredGpuOp only DISPATCHES, and DeferTensorResult
            // defers the download rather than the compute, so these launches can still be in flight at
            // that point — a later allocation could reuse the memory while they are still writing it and
            // corrupt the grid gradient non-deterministically. IEngine.RFFT guards the same hazard the
            // same way.
            backend.Synchronize();
        });
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorZeta<T>(Tensor<T> x, Tensor<T> q)
    {
        // Under GraphMode the CpuEngine op records the compiled node; each replay re-enters here outside
        // graph mode and runs the GPU kernel.
        if (Compilation.GraphMode.IsActive) return base.TensorZeta(x, q);
        var result = TensorZetaOnGpu(x, q);
        // The CPU op's tape edge, on a result the kernel produced (#1680): without it every input got a zero
        // gradient on the GPU engine. A result the CPU fallback produced already carries the edge.
        if (result.GradFn is null)
        {
            // Binds the tape to this engine, so the backward of a device result runs on the device.
            BindTapeIfRecording<T>();
            Autodiff.DifferentiableOps.RecordBinary("TensorZeta", result, x, q, Autodiff.BackwardFunctions<T>.ZetaBackward);
        }
        return result;
    }

    private Tensor<T> TensorZetaOnGpu<T>(Tensor<T> x, Tensor<T> q)
    {
        using var __gpuOp = EnterGpuOp();
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (q is null) throw new ArgumentNullException(nameof(q));
        if (typeof(T) != typeof(float) || !ShapesEqual(x._shape, q._shape) || !TryGetBackend(out var backend))
            return base.TensorZeta(x, q);
        try
        {
            var cx = x.IsContiguous ? x : x.Contiguous();
            var cq = q.IsContiguous ? q : q.Contiguous();
            int n = x.Length;
            using var bufX = GetOrAllocateBuffer(backend, cx);
            using var bufQ = GetOrAllocateBuffer(backend, cq);
            var bufOut = AllocateFullyWrittenOutputBuffer(backend, n);
            backend.Zeta(bufX.Buffer, bufQ.Buffer, bufOut.Buffer, n);
            var arr = FinishGpuOp<T>(backend, bufOut, n);
            return new Tensor<T>(arr, (int[])x._shape.Clone());
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorZeta", capabilityGap); return base.TensorZeta(x, q); }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorPolygamma<T>(int n, Tensor<T> tensor)
    {
        // Under GraphMode the CpuEngine op records the compiled node; each replay re-enters here outside
        // graph mode and runs the GPU kernel.
        if (Compilation.GraphMode.IsActive) return base.TensorPolygamma(n, tensor);
        var result = TensorPolygammaOnGpu(n, tensor);
        // The CPU op's tape edge, on a result the kernel produced (#1680): without it every input got a zero
        // gradient on the GPU engine. A result the CPU fallback produced already carries the edge.
        if (result.GradFn is null)
        {
            // Binds the tape to this engine, so the backward of a device result runs on the device.
            BindTapeIfRecording<T>();
            Autodiff.DifferentiableOps.RecordUnary("TensorPolygamma", result, tensor, Autodiff.BackwardFunctions<T>.PolygammaBackward, savedState: new object[] { n });
        }
        return result;
    }

    private Tensor<T> TensorPolygammaOnGpu<T>(int n, Tensor<T> tensor)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (typeof(T) != typeof(float) || n < 1 || !TryGetBackend(out var backend))
            return base.TensorPolygamma(n, tensor);
        try
        {
            var c = tensor.IsContiguous ? tensor : tensor.Contiguous();
            int len = tensor.Length;
            using var bufX = GetOrAllocateBuffer(backend, c);
            var bufOut = AllocateFullyWrittenOutputBuffer(backend, len);
            backend.Polygamma(bufX.Buffer, bufOut.Buffer, n, len);
            var arr = FinishGpuOp<T>(backend, bufOut, len);
            return new Tensor<T>(arr, (int[])tensor._shape.Clone());
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorPolygamma", capabilityGap); return base.TensorPolygamma(n, tensor); }
    }

    /// <inheritdoc/>
    public override Tensor<int> TensorNonzero<T>(Tensor<T> tensor)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.DataDependentOutputShape);

        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (tensor.Length == 0) return new Tensor<int>(new[] { 0, tensor.Rank });
        if (typeof(T) != typeof(float) || tensor.Length > 16_777_216 ||
            !TryGetBackend(out var backend) || backend is not INonzeroBackend compaction)
            return base.TensorNonzero(tensor);
        try
        {
            var c = tensor.IsContiguous ? tensor : tensor.Contiguous();
            int len = tensor.Length, rank = tensor.Rank;
            var strides = new int[rank];
            if (rank > 0)
            {
                strides[rank - 1] = 1;
                for (int d = rank - 2; d >= 0; d--)
                    strides[d] = checked(strides[d + 1] * tensor._shape[d + 1]);
            }

            using var bufIn = GetOrAllocateBuffer(backend, c);
            using var bufStrides = backend.AllocateIntBuffer(strides);
            using var capacity = AllocateOutputBuffer(backend, checked(len * rank));
            using var countBuffer = AllocateOutputBuffer(backend, 1);
            compaction.Nonzero(bufIn.Buffer, bufStrides, capacity.Buffer, countBuffer.Buffer, len, rank);

            // Tensor.Shape is synchronously host-owned, so only the dynamic row count crosses back.
            // The input predicate and all coordinate values remain on the device.
            backend.Synchronize();
            int count = checked((int)backend.DownloadBuffer(countBuffer.Buffer)[0]);
            if (count < 0 || count > len)
                throw new InvalidOperationException(
                    $"GPU nonzero returned invalid count {count} for input length {len}.");
            if (count == 0) return new Tensor<int>(new[] { 0, rank });

            int resultLength = checked(count * rank);
            var exactOutput = backend.AllocateBuffer(resultLength);
            bool handedOff = false;
            try
            {
                backend.Copy(capacity.Buffer, 0, exactOutput, 0, resultLength);
                var result = DeferTensorResult<int>(backend, exactOutput, resultLength, new[] { count, rank });
                handedOff = true;
                return result;
            }
            finally
            {
                if (!handedOff) exactOutput.Dispose();
            }
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorNonzero(tensor);
        }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorUniqueConsecutive<T>(Tensor<T> input)
    {
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (typeof(T) != typeof(float) || input.Length == 0 || !TryGetBackend(out var backend) ||
            backend is not IUniqueConsecutiveBackend compaction)
            return base.TensorUniqueConsecutive(input);
        var c = input.IsContiguous ? input : input.Contiguous();
        int n = input.Length;
        using var bufIn = GetOrAllocateBuffer(backend, c);
        using var capacity = AllocateOutputBuffer(backend, n);
        using var countBuffer = AllocateOutputBuffer(backend, 1);
        compaction.UniqueConsecutive(bufIn.Buffer, capacity.Buffer, countBuffer.Buffer, n);

        // Tensor.Shape is synchronously host-owned, so a dynamic-length result requires one
        // scalar metadata read. Values and compaction intermediates never leave the device.
        backend.Synchronize();
        var countData = backend.DownloadBuffer(countBuffer.Buffer);
        int count = checked((int)countData[0]);
        if (count < 1 || count > n)
            throw new InvalidOperationException(
                $"GPU unique-consecutive returned invalid count {count} for length {n}.");

        var exactOutput = backend.AllocateBuffer(count);
        bool handedOff = false;
        try
        {
            backend.Copy(capacity.Buffer, 0, exactOutput, 0, count);
            var result = DeferTensorResult<T>(backend, exactOutput, count, new[] { count });
            handedOff = true;
            return result;
        }
        finally
        {
            if (!handedOff) exactOutput.Dispose();
        }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorNextAfter<T>(Tensor<T> a, Tensor<T> b)
    {
        using var __gpuOp = EnterGpuOp();
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (typeof(T) != typeof(float) || !ShapesEqual(a._shape, b._shape) || !TryGetBackend(out var backend))
            return base.TensorNextAfter(a, b);
        try
        {
            var ca = a.IsContiguous ? a : a.Contiguous();
            var cb = b.IsContiguous ? b : b.Contiguous();
            int n = a.Length;
            using var bufA = GetOrAllocateBuffer(backend, ca);
            using var bufB = GetOrAllocateBuffer(backend, cb);
            var bufOut = AllocateFullyWrittenOutputBuffer(backend, n);
            backend.NextAfter(bufA.Buffer, bufB.Buffer, bufOut.Buffer, n);
            var arr = FinishGpuOp<T>(backend, bufOut, n);
            var res = new Tensor<T>(arr, (int[])a._shape.Clone());
            DifferentiableOps.RecordBinary("TensorNextAfter", res, a, b,
                BackwardFunctions<T>.NextAfterBackward);
            return res;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorNextAfter", capabilityGap); return base.TensorNextAfter(a, b); }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorCross<T>(Tensor<T> a, Tensor<T> b, int dim = -1)
    {
        // Under GraphMode the CpuEngine op records the compiled node; each replay re-enters here outside
        // graph mode and runs the GPU kernel.
        if (Compilation.GraphMode.IsActive) return base.TensorCross(a, b, dim);
        var result = TensorCrossOnGpu(a, b, dim);
        // The CPU op's tape edge, on a result the kernel produced (#1680): without it every input got a zero
        // gradient on the GPU engine. A result the CPU fallback produced already carries the edge.
        if (result.GradFn is null)
        {
            // Binds the tape to this engine, so the backward of a device result runs on the device.
            BindTapeIfRecording<T>();
            Autodiff.DifferentiableOps.RecordBinary("TensorCross", result, a, b, Autodiff.BackwardFunctions<T>.CrossBackward, savedState: new object[] { dim });
        }
        return result;
    }

    private Tensor<T> TensorCrossOnGpu<T>(Tensor<T> a, Tensor<T> b, int dim = -1)
    {
        using var __gpuOp = EnterGpuOp();
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        int rank = a.Rank;
        int d = dim < 0 ? dim + rank : dim;
        if (typeof(T) != typeof(float) || !ShapesEqual(a._shape, b._shape)
            || d < 0 || d >= rank || a._shape[d] != 3 || !TryGetBackend(out var backend))
            return base.TensorCross(a, b, dim);
        try
        {
            var ca = a.IsContiguous ? a : a.Contiguous();
            var cb = b.IsContiguous ? b : b.Contiguous();
            int outerSize = 1; for (int k = 0; k < d; k++) outerSize *= a._shape[k];
            int innerSize = 1; for (int k = d + 1; k < rank; k++) innerSize *= a._shape[k];
            int n = a.Length;
            using var bufA = GetOrAllocateBuffer(backend, ca);
            using var bufB = GetOrAllocateBuffer(backend, cb);
            var bufOut = AllocateOutputBuffer(backend, n);
            backend.Cross3(bufA.Buffer, bufB.Buffer, bufOut.Buffer, outerSize, innerSize);
            var arr = FinishGpuOp<T>(backend, bufOut, n);
            return new Tensor<T>(arr, (int[])a._shape.Clone());
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorCross", capabilityGap); return base.TensorCross(a, b, dim); }
    }

    /// <inheritdoc/>
    public override (Tensor<T> Mantissa, Tensor<int> Exponent) TensorFrexp<T>(Tensor<T> tensor)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.MixedElementTypes);

        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (typeof(T) != typeof(float) || !TryGetBackend(out var backend) ||
            backend is not IFrexpBackend frexp)
            return base.TensorFrexp(tensor);

        int length = tensor.Length;
        if (length == 0)
            return (new Tensor<T>((int[])tensor._shape.Clone()),
                new Tensor<int>((int[])tensor._shape.Clone()));

        var contiguous = tensor.IsContiguous ? tensor : tensor.Contiguous();
        using var input = GetOrAllocateBuffer(backend, contiguous);
        var mantissaBuffer = AllocateOutputBuffer(backend, length);
        var exponentBuffer = AllocateOutputBuffer(backend, length);
        bool mantissaHandedOff = false;
        bool exponentHandedOff = false;
        try
        {
            frexp.Frexp(input.Buffer, mantissaBuffer.Buffer, exponentBuffer.Buffer, length);
            var shape = (int[])tensor._shape.Clone();
            var mantissa = DeferTensorResult<T>(
                backend, mantissaBuffer.Buffer, length, shape);
            mantissaBuffer.RelinquishOwnership();
            mantissaHandedOff = true;

            var exponent = DeferTensorResult<int>(
                backend, exponentBuffer.Buffer, length, (int[])shape.Clone());
            exponentBuffer.RelinquishOwnership();
            exponentHandedOff = true;
            return (mantissa, exponent);
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorFrexp(tensor);
        }
        finally
        {
            if (!mantissaHandedOff) mantissaBuffer.Dispose();
            if (!exponentHandedOff) exponentBuffer.Dispose();
        }
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorLdexp<T>(Tensor<T> x, Tensor<int> exp)
    {
        // Under GraphMode the CpuEngine op records the compiled node; each replay re-enters here outside
        // graph mode and runs the GPU kernel.
        if (Compilation.GraphMode.IsActive) return base.TensorLdexp(x, exp);
        var result = TensorLdexpOnGpu(x, exp);
        // The CPU op's tape edge, on a result the kernel produced (#1680): without it every input got a zero
        // gradient on the GPU engine. A result the CPU fallback produced already carries the edge.
        if (result.GradFn is null)
        {
            // Binds the tape to this engine, so the backward of a device result runs on the device.
            BindTapeIfRecording<T>();
            Autodiff.DifferentiableOps.RecordUnary("TensorLdexp", result, x, Autodiff.BackwardFunctions<T>.LdexpBackward, new object[] { exp });
        }
        return result;
    }

    private Tensor<T> TensorLdexpOnGpu<T>(Tensor<T> x, Tensor<int> exp)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);

        if (x is null) throw new ArgumentNullException(nameof(x));
        if (exp is null) throw new ArgumentNullException(nameof(exp));
        if (typeof(T) != typeof(float) || !ShapesEqual(x._shape, exp._shape) || !TryGetBackend(out var backend))
            return base.TensorLdexp(x, exp);
        try
        {
            var cx = x.IsContiguous ? x : x.Contiguous();
            var ce = exp.IsContiguous ? exp : exp.Contiguous();
            int n = x.Length;
            using var bufX = GetOrAllocateBuffer(backend, cx);
            using var bufE = GetOrAllocateInt32IndexBuffer(backend, ce);
            var bufOut = AllocateFullyWrittenOutputBuffer(backend, n);
            backend.Ldexp(bufX.Buffer, bufE.Buffer, bufOut.Buffer, n);
            var arr = FinishGpuOp<T>(backend, bufOut, n);
            return new Tensor<T>(arr, (int[])x._shape.Clone());
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorLdexp", capabilityGap); return base.TensorLdexp(x, exp); }
    }

    // ----- Category D: Tensor<Bit> comparison predicates -----
    // The backend comparison kernels write a FLOAT mask (1.0/0.0). The result is a Tensor<Bit> (one
    // byte/elem), which leaves the device — but computing the compare on the GPU keeps the (often
    // resident) input tensors on the device instead of forcing the base to download them to scan on
    // the host. We download only the mask and pack it into Bit. `invert` flips the predicate (used for
    // Eq-via-NotEqual). Float-only. Caller disposes maskBuf.

    // ----- Logical ops on Tensor<Bit> (GPU-RESIDENT boolean expressions) -----
    // Bit masks ride the GPU as float-0/1 buffers (BitOperations converts Bit<->float). Inputs use the
    // tensor overload of GetOrAllocateBuffer (resident masks stay on-device, no re-download), and the
    // result is a DEFERRED Tensor<Bit> via FinishGpuOp<Bit> — so chains like (a==b) & (c<d) | !e keep
    // every intermediate on the GPU and only materialize at the final CPU read.
    private Tensor<Bit> LogicalBinaryGpu(Tensor<Bit> a, Tensor<Bit> b, int mode, System.Func<Tensor<Bit>, Tensor<Bit>, Tensor<Bit>> fallback)
    {
        using var __gpuOp = EnterGpuOp();
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (!ShapesEqual(a._shape, b._shape) || !TryGetBackend(out var backend))
            return fallback(a, b);
        try
        {
            var ca = a.IsContiguous ? a : a.Contiguous();
            var cb = b.IsContiguous ? b : b.Contiguous();
            int n = a.Length;
            using var bufA = GetOrAllocateBuffer(backend, ca);
            using var bufB = GetOrAllocateBuffer(backend, cb);
            var bufOut = AllocateFullyWrittenOutputBuffer(backend, n);
            backend.LogicalOp(bufA.Buffer, bufB.Buffer, bufOut.Buffer, mode, n);
            var arr = FinishGpuOp<Bit>(backend, bufOut, n);
            return new Tensor<Bit>(arr, (int[])a._shape.Clone());
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("LogicalBinaryGpu", capabilityGap); return fallback(a, b); }
    }

    /// <inheritdoc/>
    public override Tensor<Bit> TensorLogicalAnd(Tensor<Bit> a, Tensor<Bit> b) => LogicalBinaryGpu(a, b, 0, base.TensorLogicalAnd);
    /// <inheritdoc/>
    public override Tensor<Bit> TensorLogicalOr(Tensor<Bit> a, Tensor<Bit> b) => LogicalBinaryGpu(a, b, 1, base.TensorLogicalOr);
    /// <inheritdoc/>
    public override Tensor<Bit> TensorLogicalXor(Tensor<Bit> a, Tensor<Bit> b) => LogicalBinaryGpu(a, b, 2, base.TensorLogicalXor);

    /// <inheritdoc/>
    public override Tensor<Bit> TensorLogicalNot(Tensor<Bit> a)
    {
        using var __gpuOp = EnterGpuOp();
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (!TryGetBackend(out var backend)) return base.TensorLogicalNot(a);
        try
        {
            var ca = a.IsContiguous ? a : a.Contiguous();
            int n = a.Length;
            using var bufA = GetOrAllocateBuffer(backend, ca);
            var bufOut = AllocateFullyWrittenOutputBuffer(backend, n);
            backend.LogicalNot(bufA.Buffer, bufOut.Buffer, n);
            var arr = FinishGpuOp<Bit>(backend, bufOut, n);
            return new Tensor<Bit>(arr, (int[])a._shape.Clone());
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorLogicalNot", capabilityGap); return base.TensorLogicalNot(a); }
    }

    // Deferred (GPU-RESIDENT) variant of PackMask: keeps the float-0/1 mask on the device as a
    // Tensor<Bit> (materialized on first CPU read via FinishGpuOp<Bit> + BitOperations), so
    // predicate -> logical chains stay resident. `invert` flips 0<->1 in-place on the GPU first.
    // Takes ownership of maskBuf (do NOT `using` it at the call site).
    private Tensor<Bit> PackMaskResident(IDirectGpuBackend backend, OwnedBuffer maskBuf, int[] shape, int n, bool invert)
    {
        if (invert) backend.LogicalNot(maskBuf.Buffer, maskBuf.Buffer, n);
        var arr = FinishGpuOp<Bit>(backend, maskBuf, n);
        return new Tensor<Bit>(arr, (int[])shape.Clone());
    }

    /// <inheritdoc/>
    public override Tensor<Bit> TensorEq<T>(Tensor<T> a, Tensor<T> b)
    {
        using var __gpuOp = EnterGpuOp();
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (typeof(T) != typeof(float) || !ShapesEqual(a._shape, b._shape) || !TryGetBackend(out var backend))
            return base.TensorEq(a, b);
        try
        {
            var ca = a.IsContiguous ? a : a.Contiguous();
            var cb = b.IsContiguous ? b : b.Contiguous();
            int n = a.Length;
            using var bufA = GetOrAllocateBuffer(backend, ca);
            using var bufB = GetOrAllocateBuffer(backend, cb);
            var bufOut = AllocateFullyWrittenOutputBuffer(backend, n);
            backend.Equal(bufA.Buffer, bufB.Buffer, bufOut.Buffer, n);
            return PackMaskResident(backend, bufOut, a._shape, n, invert: false);
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorEq", capabilityGap); return base.TensorEq(a, b); }
    }

    /// <inheritdoc/>
    public override Tensor<Bit> TensorEqScalar<T>(Tensor<T> a, T scalar)
    {
        using var __gpuOp = EnterGpuOp();
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (typeof(T) != typeof(float) || !TryGetBackend(out var backend))
            return base.TensorEqScalar(a, scalar);
        try
        {
            var ca = a.IsContiguous ? a : a.Contiguous();
            int n = a.Length;
            float s = ToFloatScalar(scalar);
            using var bufA = GetOrAllocateBuffer(backend, ca);
            var bufOut = AllocateFullyWrittenOutputBuffer(backend, n);
            // NotEqualScalar gives (a != s); invert to get equality.
            backend.NotEqualScalar(bufA.Buffer, bufOut.Buffer, s, n);
            return PackMaskResident(backend, bufOut, a._shape, n, invert: true);
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorEqScalar", capabilityGap); return base.TensorEqScalar(a, scalar); }
    }

    // IEEE classification predicates via the new ClassifyFloat backend kernel (bit-pattern based, so it
    // survives the GPU compilers' fast/finite-math that folds isnan/x!=x away). Backends without the
    // kernel yet throw NotSupportedException, which the try/catch turns into the correct CPU fallback.
    /// <inheritdoc/>
    public override Tensor<Bit> TensorIsNan<T>(Tensor<T> tensor) => ClassifyToBit(tensor, 0, base.TensorIsNan);
    /// <inheritdoc/>
    public override Tensor<Bit> TensorIsInf<T>(Tensor<T> tensor) => ClassifyToBit(tensor, 1, base.TensorIsInf);
    /// <inheritdoc/>
    public override Tensor<Bit> TensorIsFinite<T>(Tensor<T> tensor) => ClassifyToBit(tensor, 2, base.TensorIsFinite);

    /// <inheritdoc/>
    public override Tensor<T> TensorClampTensor<T>(Tensor<T> tensor, Tensor<T>? min, Tensor<T>? max)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (min is null && max is null)
            throw new ArgumentException("At least one of min / max must be supplied");

        // clamp(x, min, max) = min(max(x, min), max), elementwise via the GPU binary Max/Min. Only the
        // same-shape (no-broadcast) bound case maps cleanly; broadcast bounds / dtype / no-GPU defer.
        if (typeof(T) != typeof(float) || !TryGetBackend(out _)
            || (min is not null && !ShapesEqual(min._shape, tensor._shape))
            || (max is not null && !ShapesEqual(max._shape, tensor._shape)))
            return base.TensorClampTensor(tensor, min, max);

        try
        {
            var cur = tensor;
            // The bound goes FIRST: Max(lo, x) is lo > x ? lo : x, which is the CPU clamp's x < lo ? lo : x exactly (a NaN x
            // stays NaN, a zero x keeps its sign). Max(x, lo) returned the bound for a NaN x and for a zero tie.
            if (min is not null) cur = TensorMax(min, cur);   // lower bound
            if (max is not null) cur = TensorMin(max, cur);   // upper bound: max < c ? max : c, the CPU's c > max ? max : c
            return cur;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorClampTensor", capabilityGap); return base.TensorClampTensor(tensor, min, max); }
    }

    /// <inheritdoc/>
    public override bool TensorEqual<T>(Tensor<T> a, Tensor<T> b)
    {
        BeginHostScalarRead(a);
        BeginHostScalarRead(b);
        using var __gpuOp = EnterGpuOp();
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (typeof(T) != typeof(float) || !ShapesEqual(a._shape, b._shape) || !TryGetBackend(out var backend))
            return base.TensorEqual(a, b);

        // all-equal iff min over the equality mask == 1. Compute the mask on the GPU (Equal), then
        // min = -max(-mask) via Negate+MaxAxis; only the scalar comes back (the base downloaded both
        // tensors to compare on the host).
        try
        {
            var ca = a.IsContiguous ? a : a.Contiguous();
            var cb = b.IsContiguous ? b : b.Contiguous();
            int n = a.Length;
            using var bufA = GetOrAllocateBuffer(backend, ca);
            using var bufB = GetOrAllocateBuffer(backend, cb);
            using var bufMask = AllocateFullyWrittenOutputBuffer(backend, n);
            using var bufNeg = AllocateOutputBuffer(backend, n);
            using var bufMin = AllocateOutputBuffer(backend, 1);
            backend.Equal(bufA.Buffer, bufB.Buffer, bufMask.Buffer, n);   // 1.0 where equal
            backend.Negate(bufMask.Buffer, bufNeg.Buffer, n);
            backend.MaxAxis(bufNeg.Buffer, bufMin.Buffer, 1, n);          // = -min(mask)
            backend.Synchronize();
            float minMask = -backend.DownloadBuffer(bufMin.Buffer)[0];
            return minMask > 0.5f;   // mask is 0/1; min==1 iff every element matched
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorEqual", capabilityGap); return base.TensorEqual(a, b); }
    }

    /// <inheritdoc/>
    public override Tensor<Bit> TensorIsClose<T>(Tensor<T> a, Tensor<T> b, T rtol, T atol, bool equalNan = false)
    {
        using var __gpuOp = EnterGpuOp();
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (typeof(T) != typeof(float) || !ShapesEqual(a._shape, b._shape) || !TryGetBackend(out var backend))
            return base.TensorIsClose(a, b, rtol, atol, equalNan);
        try
        {
            var maskBuf = AllocCloseMask(backend, a, b, rtol, atol, equalNan, out int n);
            return PackMaskResident(backend, maskBuf, a._shape, n, invert: false);
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorIsClose", capabilityGap); return base.TensorIsClose(a, b, rtol, atol, equalNan); }
    }

    /// <inheritdoc/>
    public override bool TensorAllClose<T>(Tensor<T> a, Tensor<T> b, T rtol, T atol, bool equalNan = false)
    {
        BeginHostScalarRead(a);
        BeginHostScalarRead(b);
        using var __gpuOp = EnterGpuOp();
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (typeof(T) != typeof(float) || !ShapesEqual(a._shape, b._shape) || !TryGetBackend(out var backend))
            return base.TensorAllClose(a, b, rtol, atol, equalNan);
        try
        {
            using var maskBuf = AllocCloseMask(backend, a, b, rtol, atol, equalNan, out int n);
            // allclose iff EVERY element is close (mask all 1) iff min(mask) == 1.  min = -max(-mask).
            using var bufNeg = AllocateFullyWrittenOutputBuffer(backend, n);
            using var bufMin = AllocateOutputBuffer(backend, 1);
            backend.Negate(maskBuf.Buffer, bufNeg.Buffer, n);
            backend.MaxAxis(bufNeg.Buffer, bufMin.Buffer, 1, n);
            backend.Synchronize();
            float minMask = -backend.DownloadBuffer(bufMin.Buffer)[0];
            return minMask > 0.5f;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorAllClose", capabilityGap); return base.TensorAllClose(a, b, rtol, atol, equalNan); }
    }

    // Builds the CPU-equivalent <= tolerance mask entirely on-device. Exact equality handles the
    // boundary without inverting a comparison (which would incorrectly accept NaN under fast-math).
    private OwnedBuffer AllocCloseMask<T>(IDirectGpuBackend backend, Tensor<T> a, Tensor<T> b,
        T rtol, T atol, bool equalNan, out int n)
    {
        n = a.Length;
        var diff = TensorAbs(TensorSubtract(a, b));                                  // |a-b|, GPU
        var thr = TensorAddScalar(TensorMultiplyScalar(TensorAbs(b), rtol), atol);   // atol + rtol*|b|, GPU
        using var diffBuf = GetOrAllocateBuffer(backend, diff);
        using var thrBuf = GetOrAllocateBuffer(backend, thr);
        using var lessMask = AllocateFullyWrittenOutputBuffer(backend, n);
        using var equalMask = AllocateOutputBuffer(backend, n);
        var closeMask = AllocateOutputBuffer(backend, n);
        backend.LessThan(diffBuf.Buffer, thrBuf.Buffer, lessMask.Buffer, n);
        backend.Equal(diffBuf.Buffer, thrBuf.Buffer, equalMask.Buffer, n);
        backend.LogicalOp(lessMask.Buffer, equalMask.Buffer, closeMask.Buffer, 1, n);

        if (equalNan)
        {
            var ca = a.IsContiguous ? a : a.Contiguous();
            var cb = b.IsContiguous ? b : b.Contiguous();
            using var aBuf = GetOrAllocateBuffer(backend, ca);
            using var bBuf = GetOrAllocateBuffer(backend, cb);
            using var aNan = AllocateOutputBuffer(backend, n);
            using var bNan = AllocateOutputBuffer(backend, n);
            using var bothNan = AllocateOutputBuffer(backend, n);
            var result = AllocateOutputBuffer(backend, n);
            backend.ClassifyFloat(aBuf.Buffer, aNan.Buffer, 0, n);
            backend.ClassifyFloat(bBuf.Buffer, bNan.Buffer, 0, n);
            backend.LogicalOp(aNan.Buffer, bNan.Buffer, bothNan.Buffer, 0, n);
            backend.LogicalOp(closeMask.Buffer, bothNan.Buffer, result.Buffer, 1, n);
            closeMask.Dispose();
            closeMask = result;
        }

        backend.Synchronize();
        return closeMask;
    }

    private Tensor<Bit> ClassifyToBit<T>(Tensor<T> tensor, int mode, System.Func<Tensor<T>, Tensor<Bit>> fallback)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (typeof(T) != typeof(float) || !TryGetBackend(out var backend))
            return fallback(tensor);
        try
        {
            var ct = tensor.IsContiguous ? tensor : tensor.Contiguous();
            int n = tensor.Length;
            using var bufA = GetOrAllocateBuffer(backend, ct);
            var bufOut = AllocateFullyWrittenOutputBuffer(backend, n);
            backend.ClassifyFloat(bufA.Buffer, bufOut.Buffer, mode, n);
            return PackMaskResident(backend, bufOut, tensor._shape, n, invert: false);
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("ClassifyToBit", capabilityGap); return fallback(tensor); }
    }

    // ----- Category B: composite forwards -----

    /// <inheritdoc/>
    public override Tensor<T> FusedHierarchicalSoftmax<T>(Tensor<T> input, Tensor<T> nodeWeights, int numClasses)
    {
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (nodeWeights is null) throw new ArgumentNullException(nameof(nodeWeights));
        if (numClasses < 2) throw new ArgumentException("numClasses must be >= 2.", nameof(numClasses));
        if (typeof(T) != typeof(float) || nodeWeights.Rank != 2 || !TryGetBackend(out var backend))
            return base.FusedHierarchicalSoftmax(input, nodeWeights, numClasses);
        int d = input._shape[input.Rank - 1];
        int treeDepth = nodeWeights._shape[0];
        int minDepth = 0; while ((1 << minDepth) < numClasses) minDepth++;
        if (nodeWeights._shape[1] != d || treeDepth < minDepth)
            return base.FusedHierarchicalSoftmax(input, nodeWeights, numClasses);
        try
        {
            // Per-level node activations on the GPU (input · nodeWeightsᵀ), then the leaf-probability
            // path products (sigmoid folded into the kernel). The kernel was previously diverging
            // from CPU at treeDepth > 32 because `1 << (treeDepth - level - 1)` is undefined for
            // shift counts ≥ 32 — C# masks to 5 bits (returning 1) while CUDA PTX returns 0.
            // Both reference paths now clamp `sh < 32` so any bit past int's width is treated as
            // 0 (semantic: a tree deeper than the integer's bit-width can't address those bits).
            int rows = input.Length / d;
            var input2d = (input.IsContiguous ? input : input.Contiguous()).Reshape(new[] { rows, d });
            var acts = TensorMatMulTransposed(input2d, nodeWeights);   // [rows, treeDepth]
            var actsC = acts.IsContiguous ? acts : acts.Contiguous();
            using var bufActs = GetOrAllocateBuffer(backend, actsC);
            var bufOut = AllocateOutputBuffer(backend, rows * numClasses);
            backend.HierarchicalSoftmaxPaths(bufActs.Buffer, bufOut.Buffer, rows, treeDepth, numClasses);
            var outShape = (int[])input._shape.Clone();
            outShape[outShape.Length - 1] = numClasses;
            var result = DeferTensorResult<T>(backend, bufOut.Buffer, rows * numClasses, outShape);
            bufOut.RelinquishOwnership();
            return result;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("FusedHierarchicalSoftmax", capabilityGap); return base.FusedHierarchicalSoftmax(input, nodeWeights, numClasses); }
    }

    /// <inheritdoc/>
    public override Tensor<T> FusedLinearMaxout<T>(Tensor<T> input, Tensor<T> weights, Tensor<T>? bias, int numPieces)
    {
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (weights is null) throw new ArgumentNullException(nameof(weights));
        if (numPieces < 2) throw new ArgumentException("numPieces must be >= 2.", nameof(numPieces));
        if (typeof(T) != typeof(float) || !TryGetBackend(out var backend))
            return base.FusedLinearMaxout(input, weights, bias, numPieces);
        try
        {
            // GEMM+bias on the GPU, then maxout = max over each unit's numPieces consecutive features
            // (MaxAxis with reduceSize = numPieces).
            var pre = FusedLinear(input, weights, bias, FusedActivationType.None);
            int n = pre._shape[pre.Rank - 1];
            if (n % numPieces != 0) return base.FusedLinearMaxout(input, weights, bias, numPieces);
            int units = n / numPieces;
            int rows = pre.Length / n;
            var preC = pre.IsContiguous ? pre : pre.Contiguous();
            using var bufPre = GetOrAllocateBuffer(backend, preC);
            var bufOut = AllocateOutputBuffer(backend, rows * units);
            backend.MaxAxis(bufPre.Buffer, bufOut.Buffer, rows * units, numPieces);
            var outShape = (int[])pre._shape.Clone();
            outShape[outShape.Length - 1] = units;
            var result = DeferTensorResult<T>(backend, bufOut.Buffer, rows * units, outShape);
            bufOut.RelinquishOwnership();
            return result;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("FusedLinearMaxout", capabilityGap); return base.FusedLinearMaxout(input, weights, bias, numPieces); }
    }

    /// <inheritdoc/>
    public override Tensor<T> Rwkv7SequenceForward<T>(
        Tensor<T> rProj, Tensor<T> kappa, Tensor<T> kTilde, Tensor<T> vProj,
        Tensor<T> decayLogit, Tensor<T> iclRate, int numHeads)
    {
        using var __gpuOp = EnterGpuOp();
        if (rProj is null) throw new ArgumentNullException(nameof(rProj));
        if (kappa is null) throw new ArgumentNullException(nameof(kappa));
        if (kTilde is null) throw new ArgumentNullException(nameof(kTilde));
        if (vProj is null) throw new ArgumentNullException(nameof(vProj));
        if (decayLogit is null) throw new ArgumentNullException(nameof(decayLogit));
        if (iclRate is null) throw new ArgumentNullException(nameof(iclRate));
        // IsTapeActive / GraphMode MUST be part of the fallback condition, matching the other
        // overrides in this file. This GPU path returns a plain Tensor<T> and records NO backward,
        // whereas the CPU base calls DifferentiableOps.RecordIfActive(..., Rwkv7SequenceBackward).
        // Taking the GPU path under an active tape would therefore leave rProj / kappa / kTilde /
        // vProj / decayLogit / iclRate with ZERO gradients — training would silently not learn
        // rather than fail, which is the worst possible failure mode for an autodiff op.
        if (typeof(T) != typeof(float) || rProj.Rank != 3 || numHeads < 1
            || IsTapeActive<T>() || Compilation.GraphMode.IsActive
            || !TryGetBackend(out var backend))
            return base.Rwkv7SequenceForward(rProj, kappa, kTilde, vProj, decayLogit, iclRate, numHeads);
        int batch = rProj._shape[0], seqLen = rProj._shape[1], modelDim = rProj._shape[2];
        if (modelDim % numHeads != 0
            || !ShapesEqual(kappa._shape, rProj._shape) || !ShapesEqual(kTilde._shape, rProj._shape)
            || !ShapesEqual(vProj._shape, rProj._shape) || !ShapesEqual(decayLogit._shape, rProj._shape)
            || !ShapesEqual(iclRate._shape, rProj._shape))
            return base.Rwkv7SequenceForward(rProj, kappa, kTilde, vProj, decayLogit, iclRate, numHeads);
        int headDim = modelDim / numHeads;
        try
        {
            var cr = rProj.IsContiguous ? rProj : rProj.Contiguous();
            var ckap = kappa.IsContiguous ? kappa : kappa.Contiguous();
            var ckt = kTilde.IsContiguous ? kTilde : kTilde.Contiguous();
            var cv = vProj.IsContiguous ? vProj : vProj.Contiguous();
            var cd = decayLogit.IsContiguous ? decayLogit : decayLogit.Contiguous();
            var ca = iclRate.IsContiguous ? iclRate : iclRate.Contiguous();
            int total = batch * seqLen * modelDim;
            using var bufR = GetOrAllocateBuffer(backend, cr);
            using var bufKap = GetOrAllocateBuffer(backend, ckap);
            using var bufKt = GetOrAllocateBuffer(backend, ckt);
            using var bufV = GetOrAllocateBuffer(backend, cv);
            using var bufD = GetOrAllocateBuffer(backend, cd);
            using var bufA = GetOrAllocateBuffer(backend, ca);
            // Scratch per (batch, head): the headDim x headDim state S followed by the three
            // per-step gate vectors (kappaHat, w, a) the kernel needs — GPU kernels cannot size
            // local arrays from a runtime headDim, so they live in this buffer.
            using var bufS = AllocateOutputBuffer(backend,
                batch * numHeads * (headDim * headDim + 3 * headDim));
            var bufOut = AllocateOutputBuffer(backend, total);
            backend.Rwkv7Forward(bufR.Buffer, bufKap.Buffer, bufKt.Buffer, bufV.Buffer, bufD.Buffer,
                bufA.Buffer, bufOut.Buffer, bufS.Buffer, batch, seqLen, modelDim, numHeads, headDim);
            var arr = FinishGpuOp<T>(backend, bufOut, total);
            return new Tensor<T>(arr, new[] { batch, seqLen, modelDim });
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("Rwkv7SequenceForward", capabilityGap);
            return base.Rwkv7SequenceForward(rProj, kappa, kTilde, vProj, decayLogit, iclRate, numHeads);
        }
    }

    /// <inheritdoc/>
    public override Tensor<T> LstmSequenceForward<T>(
        Tensor<T> input, Tensor<T>? h0, Tensor<T>? c0, Tensor<T> wIh, Tensor<T> wHh,
        Tensor<T>? bIh, Tensor<T>? bHh, bool returnSequences = false)
        => LstmSequenceForwardGpu(
            input, h0, c0, wIh, wHh, bIh, bHh,
            wantState: false, out _, out _, returnSequences);

    /// <inheritdoc/>
    public override Tensor<T> LstmSequenceForward<T>(
        Tensor<T> input, Tensor<T>? h0, Tensor<T>? c0, Tensor<T> wIh, Tensor<T> wHh,
        Tensor<T>? bIh, Tensor<T>? bHh,
        out Tensor<T> finalHidden, out Tensor<T> finalCell,
        bool returnSequences = false)
    {
        Tensor<T> output = LstmSequenceForwardGpu(
            input, h0, c0, wIh, wHh, bIh, bHh,
            wantState: true, out Tensor<T>? hidden, out Tensor<T>? cell, returnSequences);
        finalHidden = hidden ?? throw new InvalidOperationException("GPU LSTM did not return its final hidden state.");
        finalCell = cell ?? throw new InvalidOperationException("GPU LSTM did not return its final cell state.");
        return output;
    }

    private Tensor<T> LstmSequenceForwardGpu<T>(
        Tensor<T> input, Tensor<T>? h0, Tensor<T>? c0, Tensor<T> wIh, Tensor<T> wHh,
        Tensor<T>? bIh, Tensor<T>? bHh, bool wantState,
        out Tensor<T>? finalHidden, out Tensor<T>? finalCell,
        bool returnSequences)
    {
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (wIh is null) throw new ArgumentNullException(nameof(wIh));
        if (wHh is null) throw new ArgumentNullException(nameof(wHh));
        if (wantState && TryStatefulLstmTraining(input, h0, c0, wIh, wHh, bIh, bHh,
            returnSequences, out finalHidden, out finalCell) is { } stateful)
            return stateful;
        // Compiled training: one fused forward + BPTT node in place of the per-timestep op chain (see
        // TryRecordLstmSequenceTrain). The returnSequences = false slice is recorded after it, as the eager path does.
        // A last-step-only model gets a node whose output is h_T itself where the backend can differentiate that alone.
        bool lastStepNode = !returnSequences && wIh.Rank == 2 && PlacementBackend is ILstmLastStepTraining lastStep
            && lastStep.SupportsLstmLastStepBackward(wIh._shape[0] / 4);
        if (GraphMode.IsActive && !GraphMode.IsInferenceTrace && !wantState && h0 is null && c0 is null
            && GraphMode.Current is { } trainScope
            && TryRecordLstmSequenceTrain(trainScope, input, wIh, wHh, bIh, bHh, lastStepNode) is { } recorded)
        {
            finalHidden = null;
            finalCell = null;
            if (lastStepNode) return recorded;
            int recordedSteps = input._shape[1], recordedHidden = wIh._shape[0] / 4;
            return returnSequences ? recorded
                : Reshape(TensorSlice(recorded, new[] { 0, recordedSteps - 1, 0 }, new[] { input._shape[0], 1, recordedHidden }),
                    new[] { input._shape[0], recordedHidden });
        }
        if (GraphMode.IsActive ||
            (wantState && DifferentiableOps.IsRecording<T>()) ||
            typeof(T) != typeof(float) || input.Rank != 3 || !TryGetBackend(out var backend))
            return LstmSequenceForwardFallback(
                input, h0, c0, wIh, wHh, bIh, bHh,
                wantState, out finalHidden, out finalCell, returnSequences);

        int B = input._shape[0], S = input._shape[1], In = input._shape[2];
        int gateRows = wIh._shape[0];
        if (gateRows % 4 != 0 || wIh._shape[1] != In || wHh._shape[0] != gateRows || wHh._shape[1] != gateRows / 4)
            return LstmSequenceForwardFallback(
                input, h0, c0, wIh, wHh, bIh, bHh,
                wantState, out finalHidden, out finalCell, returnSequences);
        int Hd = gateRows / 4;
        if (B == 0 || S == 0)
            return LstmSequenceForwardFallback(
                input, h0, c0, wIh, wHh, bIh, bHh,
                wantState, out finalHidden, out finalCell, returnSequences);

        // Training from a zero initial state: the device forward + BPTT pair (TryLstmSequenceTrain), whose backward
        // stays on the device. The recording path further down downloads the gates and computes every gradient on
        // the host, so a GPU training step left the device at each LSTM. Biases fold into the one [4H] bias that op
        // takes, through a recorded add, so each still receives its gradient.
        if (!wantState && h0 is null && c0 is null && DifferentiableOps.IsRecording<T>())
        {
            var bias = bIh is not null && bHh is not null ? TensorAdd(bIh, bHh)
                : bIh ?? bHh ?? new Tensor<T>(new[] { gateRows });
            if (TryLstmSequenceTrain(input, wIh, wHh, bias) is { } sequence)
            {
                finalHidden = null;
                finalCell = null;
                // The last step through a device slice (contiguous): a narrowed view of the time axis is strided, and
                // reshaping it materialized the view on the host.
                return returnSequences ? sequence
                    : Reshape(TensorSlice(sequence, new[] { 0, S - 1, 0 }, new[] { B, 1, Hd }), new[] { B, Hd });
            }
        }

        // Engine weights/bias/gates (PyTorch i,f,g,o; [4*hidden, *]) match the kernel exactly. The kernel
        // ALSO reads input and writes output in [batch, seq, *] order (inputOffset/output use
        // (b*timeSteps+t)), which is the engine's native layout — so NO sequence transpose is needed. The
        // previous [B,S]->[S,B] permute (in AND out) corrupted results whenever batch != seq.
        var inBSI = input.IsContiguous ? input : input.Contiguous();

        using var bufInput = GetOrAllocateBuffer(backend, inBSI);
        using var bufWih = GetOrAllocateBuffer(backend, wIh);
        using var bufWhh = GetOrAllocateBuffer(backend, wHh);
        using var bufH0 = h0 is null
            ? DeviceZeros(backend, B * Hd)
            : GetOrAllocateBuffer(backend, h0);
        using var bufC0 = c0 is null
            ? DeviceZeros(backend, B * Hd)
            : GetOrAllocateBuffer(backend, c0);
        using var bufBih = bIh is null
            ? DeviceZeros(backend, gateRows)
            : GetOrAllocateBuffer(backend, bIh);
        using var bufBhh = bHh is null
            ? DeviceZeros(backend, gateRows)
            : GetOrAllocateBuffer(backend, bHh);

        IGpuBuffer? bufHf = null;
        IGpuBuffer? bufCf = null;
        IGpuBuffer? bufOut = null;
        bool hFinalHandedOff = false;
        bool cFinalHandedOff = false;
        bool sequenceHandedOff = false;
        IGpuBuffer? cacheH = null;
        IGpuBuffer? cacheC = null;
        IGpuBuffer? cacheGates = null;
        bool cachesHandedOff = false;
        try
        {
            bufHf = backend.AllocateBuffer(B * Hd);
            bufOut = backend.AllocateBuffer(S * B * Hd);
            bufCf = backend.AllocateBuffer(B * Hd);
            var bufAllH = cacheH = backend.AllocateBuffer((S + 1) * B * Hd);
            var bufAllC = cacheC = backend.AllocateBuffer((S + 1) * B * Hd);
            var bufGates = cacheGates = backend.AllocateBuffer(S * B * Hd * 4);

            backend.LstmForwardSequence(
                bufInput.Buffer, bufH0.Buffer, bufC0.Buffer, bufWih.Buffer, bufWhh.Buffer, bufBih.Buffer, bufBhh.Buffer,
                bufOut, bufHf, bufCf, bufAllH, bufAllC, bufGates,
                S, B, In, Hd);
            // The fused kernel also writes transient caches. Finish before those buffers
            // return to backend pools; no host data is read.
            backend.Synchronize();

            // Kernel wrote output b-major [B, S, Hd] (output[(b*timeSteps+t)*hidden + h_idx]) — no permute.
            Tensor<T> output;
            if (returnSequences)
            {
                output = DeferTensorResult<T>(backend, bufOut, S * B * Hd, new[] { B, S, Hd });
                sequenceHandedOff = true;
            }
            else
            {
                output = DeferTensorResult<T>(backend, bufHf, B * Hd, new[] { B, Hd });
                hFinalHandedOff = true;
            }

            if (wantState)
            {
                if (returnSequences)
                {
                    finalHidden = DeferTensorResult<T>(backend, bufHf, B * Hd, new[] { B, Hd });
                    hFinalHandedOff = true;
                }
                else
                {
                    // The primary result is h_n for the non-sequence form. Reuse the same resident
                    // tensor rather than copying or reading it back solely to manufacture an alias.
                    finalHidden = output;
                }

                finalCell = DeferTensorResult<T>(backend, bufCf, B * Hd, new[] { B, Hd });
                cFinalHandedOff = true;
            }
            else
            {
                finalHidden = null;
                finalCell = null;
            }

            // Training: if a float tape is recording, keep the forward caches on the device and record a fused
            // GPU-BPTT backward node (mirrors the CPU fused #1566 node). Without this the GPU forward runs
            // under a tape but records NOTHING, silently dropping all LSTM gradients. float-only (the whole
            // override is float-gated above). The caches become device-resident tensors the node holds, so a
            // training step never reads them back to the host.
            if (typeof(T) == typeof(float) && Autodiff.DifferentiableOps.IsRecording<float>())
            {
                var gatesCache = DeferTensorResult<float>(backend, bufGates, S * B * Hd * 4, new[] { S * B * Hd * 4 });
                var allHCache = DeferTensorResult<float>(backend, bufAllH, (S + 1) * B * Hd, new[] { (S + 1) * B * Hd });
                var allCCache = DeferTensorResult<float>(backend, bufAllC, (S + 1) * B * Hd, new[] { (S + 1) * B * Hd });
                cachesHandedOff = true;

                // Differentiable-input array, fixed order input, wIh, wHh, [bIh], [bHh], [h0], [c0].
                int nInputs = 3 + (bIh is not null ? 1 : 0) + (bHh is not null ? 1 : 0)
                                + (h0 is not null ? 1 : 0) + (c0 is not null ? 1 : 0);
                var inputsArr = new Tensor<float>[nInputs];
                int idx = 0;
                inputsArr[idx++] = (Tensor<float>)(object)input;
                inputsArr[idx++] = (Tensor<float>)(object)wIh;
                inputsArr[idx++] = (Tensor<float>)(object)wHh;
                int idxBIh = bIh is not null ? idx : -1; if (bIh is not null) inputsArr[idx++] = (Tensor<float>)(object)bIh;
                int idxBHh = bHh is not null ? idx : -1; if (bHh is not null) inputsArr[idx++] = (Tensor<float>)(object)bHh;
                int idxH0 = h0 is not null ? idx : -1; if (h0 is not null) inputsArr[idx++] = (Tensor<float>)(object)h0;
                int idxC0 = c0 is not null ? idx : -1; if (c0 is not null) inputsArr[idx++] = (Tensor<float>)(object)c0;

                var meta = new int[] { B, S, In, Hd, returnSequences ? 1 : 0, idxBIh, idxBHh, idxH0, idxC0 };
                var savedState = new object[] { gatesCache, allHCache, allCCache, meta };
                Autodiff.DifferentiableOps.RecordIfActive<float>(
                    "LstmSequenceForward", (Tensor<float>)(object)output, inputsArr, LstmSequenceBackwardGpuFloat, savedState);
            }

            return output;
        }
        finally
        {
            if (!hFinalHandedOff) bufHf?.Dispose();
            if (!cFinalHandedOff) bufCf?.Dispose();
            if (!sequenceHandedOff) bufOut?.Dispose();
            if (!cachesHandedOff)
            {
                cacheH?.Dispose();
                cacheC?.Dispose();
                cacheGates?.Dispose();
            }
        }
    }

    // A zero-filled device buffer for an absent state or bias: filled on the device, where a host array of zeros
    // would be uploaded on every call.
    private static OwnedBuffer DeviceZeros(IDirectGpuBackend backend, int count)
    {
        var buffer = backend.AllocateBuffer(count);
        backend.Fill(buffer, 0f, count);
        return new OwnedBuffer(buffer, ownsBuffer: true);
    }

    private Tensor<T> LstmSequenceForwardFallback<T>(
        Tensor<T> input, Tensor<T>? h0, Tensor<T>? c0, Tensor<T> wIh, Tensor<T> wHh,
        Tensor<T>? bIh, Tensor<T>? bHh, bool wantState,
        out Tensor<T>? finalHidden, out Tensor<T>? finalCell,
        bool returnSequences)
    {
        if (wantState)
        {
            Tensor<T> output = base.LstmSequenceForward(
                input, h0, c0, wIh, wHh, bIh, bHh,
                out Tensor<T> hidden, out Tensor<T> cell, returnSequences);
            finalHidden = hidden;
            finalCell = cell;
            return output;
        }

        finalHidden = null;
        finalCell = null;
        return base.LstmSequenceForward(input, h0, c0, wIh, wHh, bIh, bHh, returnSequences);
    }

    // Fused GPU BPTT backward for LstmSequenceForward. Uploads the host-saved forward caches (gates,
    // h_states, c_states, h0, c0) and runs the whole-sequence lstm_backward_sequence kernel, then downloads
    // and accumulates gradients for input, wIh, wHh and (when present) bIh, bHh, h0, c0. Runs with the tape
    // suppressed (standard backward context); the kernel's internal reductions are plain compute.
    private static void LstmSequenceBackwardGpuFloat(
        Tensor<float> gradOutput, Tensor<float>[] inp, Tensor<float> output,
        object[] savedState, IEngine engine, System.Collections.Generic.Dictionary<Tensor<float>, Tensor<float>> grads)
    {
        var gatesCache = (Tensor<float>)savedState[0];
        var allHCache = (Tensor<float>)savedState[1];
        var allCCache = (Tensor<float>)savedState[2];
        var meta = (int[])savedState[3];
        int B = meta[0], S = meta[1], In = meta[2], Hd = meta[3];
        bool returnSequences = meta[4] != 0;
        int idxBIh = meta[5], idxBHh = meta[6], idxH0 = meta[7], idxC0 = meta[8];
        int G = 4 * Hd;

        if (!engine.TryGet<DirectGpuTensorEngine>(out var gpu) || !gpu.TryGetBackend(out var backend))
            throw new InvalidOperationException("GPU LSTM backward requires the DirectGpu backend.");

        static Tensor<float> Dense(Tensor<float> t) => t.IsContiguous ? t : t.Contiguous();

        // A zero-filled device buffer: the kernel accumulates into its gradient targets, and a missing h0/c0 is zero.
        IGpuBuffer Zeros(int n)
        {
            var buffer = backend.AllocateBuffer(n);
            backend.Fill(buffer, 0f, n);
            return buffer;
        }

        // Every operand stays on the device: the saved caches are device-resident tensors, the upstream gradient and
        // the weights are already there, and the gradients are handed back as device tensors.
        using var ownGates = gpu.GetOrAllocateBuffer(backend, gatesCache);
        using var ownAllH = gpu.GetOrAllocateBuffer(backend, allHCache);
        using var ownAllC = gpu.GetOrAllocateBuffer(backend, allCCache);
        using var ownInput = gpu.GetOrAllocateBuffer(backend, Dense(inp[0]));
        using var ownWih = gpu.GetOrAllocateBuffer(backend, Dense(inp[1]));
        using var ownWhh = gpu.GetOrAllocateBuffer(backend, Dense(inp[2]));
        using var ownGradOutput = gpu.GetOrAllocateBuffer(backend, Dense(gradOutput));
        // Buffers this backward owns: scratch, and gradient buffers not (yet) handed to a tensor. All are released
        // in the finally, after a Synchronize, whether the step succeeds or throws partway.
        var transient = new System.Collections.Generic.List<IGpuBuffer>();
        try
        {
            IGpuBuffer Transient(IGpuBuffer buffer) { transient.Add(buffer); return buffer; }

            // gradOutput -> dense [B, S, Hd] b-major. For returnSequences it already is; for the final-hidden
            // overload ([B, Hd]) it lands at timestep S-1 and every earlier step gets zero upstream gradient.
            IGpuBuffer gradOut;
            if (returnSequences)
            {
                gradOut = ownGradOutput.Buffer;
            }
            else
            {
                gradOut = Transient(Zeros(B * S * Hd));
                backend.Copy2DStrided(ownGradOutput.Buffer, gradOut, B, Hd, S * Hd, (S - 1) * Hd);
            }

            var h0 = idxH0 >= 0 ? gpu.GetOrAllocateBuffer(backend, Dense(inp[idxH0])) : default;
            var c0 = idxC0 >= 0 ? gpu.GetOrAllocateBuffer(backend, Dense(inp[idxC0])) : default;
            try
            {
                var bufH0 = idxH0 >= 0 ? h0.Buffer : Transient(Zeros(B * Hd));
                var bufC0 = idxC0 >= 0 ? c0.Buffer : Transient(Zeros(B * Hd));
                var bufGradInput = Transient(Zeros(B * S * In));
                var bufDWih = Transient(Zeros(G * In));
                var bufDWhh = Transient(Zeros(G * Hd));
                var bufDBih = Transient(Zeros(G));
                var bufDBhh = Transient(Zeros(G));
                var bufDH0 = Transient(Zeros(B * Hd));
                var bufDC0 = Transient(Zeros(B * Hd));

                if (meta.Length > 9 && meta[9] != 0)
                {
                    int offset = (returnSequences ? B * S : B) * Hd;
                    var terminalH = Transient(backend.AllocateBuffer(B * Hd));
                    var terminalC = Transient(backend.AllocateBuffer(B * Hd));
                    backend.Copy(ownGradOutput.Buffer, offset, terminalH, 0, B * Hd);
                    backend.Copy(ownGradOutput.Buffer, offset + B * Hd, terminalC, 0, B * Hd);
                    if (backend is not IFusedLstmSequenceTraining statefulBackend)
                        throw new InvalidOperationException($"Stateful LSTM backward requires fused training support from {backend.GetType().Name}.");
                    PortableLstmSequence.Backward(backend,
                        statefulBackend.StatefulLstmLauncher,
                        gradOut, ownAllH.Buffer, ownAllC.Buffer, ownGates.Buffer,
                        ownWih.Buffer, ownWhh.Buffer, ownInput.Buffer,
                        bufGradInput, bufDH0, bufDC0, bufDWih, bufDWhh, bufDBih, bufDBhh,
                        S, B, In, Hd, terminalH, terminalC);
                }
                else
                backend.LstmBackwardSequence(
                    gradOut, ownAllH.Buffer, ownAllC.Buffer, ownGates.Buffer, bufH0, bufC0,
                    ownWih.Buffer, ownWhh.Buffer, ownInput.Buffer,
                    bufGradInput, bufDH0, bufDC0, bufDWih, bufDWhh, bufDBih, bufDBhh,
                    S, B, In, Hd);
                // The kernel must finish before any buffer it touches is handed off or returns to the pool (h0/c0
                // uploaded from the host, gradients nobody receives).
                backend.Synchronize();

                // Each received gradient buffer becomes the device tensor handed to the tape and leaves the cleanup
                // list; one nobody receives stays on it and is freed in the finally.
                void Accum(Tensor<float>? key, IGpuBuffer gradBuf, int[] shape)
                {
                    if (key is null) return;
                    int n = 1;
                    for (int d = 0; d < shape.Length; d++) n *= shape[d];
                    var gradient = gpu.DeferTensorResult<float>(backend, gradBuf, n, shape);
                    transient.Remove(gradBuf);
                    Autodiff.DifferentiableOps.AccumulateGrad(grads, key, gradient, engine);
                }

                Accum(inp[0], bufGradInput, new[] { B, S, In });
                Accum(inp[1], bufDWih, new[] { G, In });
                Accum(inp[2], bufDWhh, new[] { G, Hd });
                Accum(idxBIh >= 0 ? inp[idxBIh] : null, bufDBih, new[] { G });
                Accum(idxBHh >= 0 ? inp[idxBHh] : null, bufDBhh, new[] { G });
                Accum(idxH0 >= 0 ? inp[idxH0] : null, bufDH0, new[] { B, Hd });
                Accum(idxC0 >= 0 ? inp[idxC0] : null, bufDC0, new[] { B, Hd });
            }
            finally
            {
                if (idxH0 >= 0) h0.Dispose();
                if (idxC0 >= 0) c0.Dispose();
            }
        }
        finally
        {
            // A throw between the launch and its Synchronize lands here: wait before freeing what the kernel uses.
            backend.Synchronize();
            foreach (var buffer in transient) buffer.Dispose();
        }
    }

    // Row-wise softmax over the last axis, GPU-resident.
    private Tensor<T> SoftmaxLastAxisGpu<T>(IDirectGpuBackend backend, Tensor<T> x)
    {
        int cols = x._shape[x.Rank - 1];
        int rows = cols == 0 ? 0 : x.Length / cols;
        var c = x.IsContiguous ? x : x.Contiguous();
        using var inBuf = GetOrAllocateBuffer(backend, c);
        using var outBuf = AllocateFullyWrittenOutputBuffer(backend, x.Length);
        backend.SoftmaxRows(inBuf.Buffer, outBuf.Buffer, rows, cols);
        var result = DeferTensorResult<T>(backend, outBuf.Buffer, x.Length, (int[])x._shape.Clone());
        outBuf.RelinquishOwnership();
        return result;
    }

    // [B*S, D] -> [B,S,H,d] -> (materialized) [B,H,S,d] -> [B*H, S, d].
    private Tensor<T> ReshapePermuteHeads<T>(IDirectGpuBackend backend, Tensor<T> x, int B, int S, int H, int d)
    {
        var bshd = x.Reshape(new[] { B, S, H, d });
        var bhsd = PermuteResidentGpu(backend, bshd, new[] { 0, 2, 1, 3 });   // [B,H,S,d]
        return bhsd.Reshape(new[] { B * H, S, d });
    }

    // Largest [B*H, S, S] score tensor (elements) the unmasked MHA forward materialises for its batched-GEMM route.
    // Three tensors that size are live at once (scores, scaled scores, probabilities): 32M floats is 3 x 128 MB.
    // Longer sequences take the fused kernel, which keeps O(S) state per row.
    // Settable for tests, which drive the fused branch at small shapes.
    internal static long MhaBatchedScoreElementBudget { get; set; } = 32L * 1024 * 1024;

    // PR #638 diag: pin the residual MHA leak source — count tape-active vs tapeless MHA-forward calls (the
    // tapeless ones get DropTransientActivationsCreatedAfter; tape-active are skipped). AIDOTNET_MHA_DIAG=1.
    private static bool s_mhaDiag => AiDotNet.Tensors.Engines.DirectGpu.DirectGpuEngineOptions.TraceAttentionTape;
    private static long s_mhaTotal, s_mhaTapeActive;
    private const int MhaDiagDumpInterval = 500;                    // dump every N MHA calls
    private const string MhaDiagFileName = "aidotnet_mha_diag.txt"; // under Path.GetTempPath()
    private static void MhaDiag(bool tapeActive)
    {
        long tot = System.Threading.Interlocked.Increment(ref s_mhaTotal);
        if (tapeActive) System.Threading.Interlocked.Increment(ref s_mhaTapeActive);
        if (tot % MhaDiagDumpInterval == 0)
            try { System.IO.File.AppendAllText(System.IO.Path.Combine(System.IO.Path.GetTempPath(), MhaDiagFileName),
                $"MHA calls={tot} tapeActive={System.Threading.Interlocked.Read(ref s_mhaTapeActive)} dropFreedTotal={System.Threading.Interlocked.Read(ref s_dropFreedTotal)}" + System.Environment.NewLine); } catch { }
    }

    /// <inheritdoc/>
    public override Tensor<T> MultiHeadAttentionForward<T>(
        Tensor<T> input, Tensor<T> qWeight, Tensor<T> kWeight, Tensor<T> vWeight, Tensor<T> outWeight,
        int numHeads, Tensor<bool>? mask = null)
    {
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (qWeight is null) throw new ArgumentNullException(nameof(qWeight));
        if (kWeight is null) throw new ArgumentNullException(nameof(kWeight));
        if (vWeight is null) throw new ArgumentNullException(nameof(vWeight));
        if (outWeight is null) throw new ArgumentNullException(nameof(outWeight));
        if (mask is not null)
            GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);

        // GPU path: float, rank-3 input and divisible heads. Anything else uses the validated CPU base.
        if (typeof(T) != typeof(float) || input.Rank != 3 || numHeads <= 0
            || input._shape[2] % numHeads != 0 || !TryGetBackend(out var backend))
            return base.MultiHeadAttentionForward(input, qWeight, kWeight, vWeight, outWeight, numHeads, mask);

        int B = input._shape[0], S = input._shape[1], D = input._shape[2];
        int H = numHeads, d = D / H;
        if (mask is not null)
        {
            if (mask.Rank != 4)
                throw new ArgumentException("Attention mask must be rank 4.", nameof(mask));
            int[] target = { B, H, S, S };
            for (int axis = 0; axis < target.Length; axis++)
                if (mask._shape[axis] != 1 && mask._shape[axis] != target[axis])
                    throw new ArgumentException(
                        $"Attention mask axis {axis} has extent {mask._shape[axis]}; expected 1 or {target[axis]}.",
                        nameof(mask));
        }
        if (qWeight.Rank != 2 || qWeight._shape[0] != D || qWeight._shape[1] != D ||
            kWeight.Rank != 2 || kWeight._shape[0] != D || kWeight._shape[1] != D ||
            vWeight.Rank != 2 || vWeight._shape[0] != D || vWeight._shape[1] != D ||
            outWeight.Rank != 2 || outWeight._shape[0] != D || outWeight._shape[1] != D)
            return base.MultiHeadAttentionForward(input, qWeight, kWeight, vWeight, outWeight, numHeads, mask);

        try
        {
            // Snapshot the activation cache so the dead intermediates this fused op caches (qh/kh/vh, the per-head
            // scores/attn/headOuts, oBHSD/oBSHD) can be released on the way out. This is a TAPELESS inference op
            // (reached via MultiHeadAttentionLayer.TryFusedAttentionInference) — no GradientTape brackets it, so
            // NOTHING else releases those entries, and with the compiled step's eviction suspended they accumulate
            // every step → the d128/L1 async-pool-OOM CUDA-700 that aborts whole-step capture. (Leak localized via
            // GpuMemoryTracker: x536-540 MHA-forward intermediates/step.) We free them WITHOUT a download (they are
            // never read) so it is capture-safe; the resident result is preserved via its keep-key.
            long actSnapshot = ActivationCacheTimestampSnapshot();
            float scale = (float)(1.0 / System.Math.Sqrt(d));
            T scaleT = (T)(object)scale;
            var input2d = (input.IsContiguous ? input : input.Contiguous()).Reshape(new[] { B * S, D });
            // Unmasked inference self-attention over a short sequence: the three projections as one GEMM over the cached
            // [W_q | W_k | W_v], and the short-sequence kernel reading the packed rows in place.
            if (mask is null && !IsTapeActive<T>()
                && TryPackedShortSelfAttention(input2d, qWeight, kWeight, vWeight, B, H, S, d, 1.0 / System.Math.Sqrt(d)) is { } packedHeads)
            {
                var packedProj = TensorMatMul(packedHeads.Reshape(new[] { B * S, D }), outWeight);
                var packedResult = packedProj.Reshape(new[] { B, S, D });
                // As the short kernel's route below: only this thread's transients, in queue order, no device sync.
                DropTransientActivationsCreatedAfter(actSnapshot, packedProj.DataVector, allThreads: false);
                if (s_mhaDiag) MhaDiag(tapeActive: false);
                return packedResult;
            }
            // The same with the backend's fused kernel (CUDA), reading the packed projections through views.
            if (mask is null && !IsTapeActive<T>()
                && TryPackedFusedSelfAttention(input2d, qWeight, kWeight, vWeight, B, H, S, d, 1.0 / System.Math.Sqrt(d)) is { } fusedHeads)
            {
                var fusedProj = TensorMatMul(fusedHeads.Reshape(new[] { B * S, D }), outWeight);
                var fusedResult = fusedProj.Reshape(new[] { B, S, D });
                DropTransientActivationsCreatedAfter(actSnapshot, fusedProj.DataVector, allThreads: false);
                if (s_mhaDiag) MhaDiag(tapeActive: false);
                return fusedResult;
            }
            // Q/K/V projections on the GPU (2-D GEMM), [B*S, D] each.
            var q2d = TensorMatMul(input2d, qWeight);
            var k2d = TensorMatMul(input2d, kWeight);
            var v2d = TensorMatMul(input2d, vWeight);

            // #2384: without a mask, attend over all B*H heads at once. The per-(batch, head) loop below launches ~7
            // kernels per pair, so its cost grew linearly with batch (Transformer b128 with 4 heads: 512 iterations
            // per layer, 85x PyTorch). While the [B*H, S, S] scores fit the budget: one batched GEMM for Q K^T, one
            // softmax and one batched GEMM with V, on the tuned GEMM kernels. Past it: the fused FlashAttention kernel,
            // which never materialises the scores (the portable fused kernel recomputes each score per output column,
            // so it lost to the loop at head width 64 on OpenCL). The loop remains for masks (it zeroes fully masked
            // rows explicitly) and for a backend that has neither. Tapeless only: this is the inference route
            // (MultiHeadAttentionLayer.TryFusedAttentionInference), and its softmax and permutes record no backward,
            // so a recording tape keeps the path it had.
            if (mask is null && !IsTapeActive<T>())
            {
                // The short-sequence kernel reads the projections in place and writes [B, S, H*d]: no head permutes,
                // no score tensor, one launch (see IShortAttentionForwardBackend).
                Tensor<T>? headsOut = TryShortAttentionOnDevice(q2d.Reshape(new[] { B, S, D }), k2d.Reshape(new[] { B, S, D }),
                    v2d.Reshape(new[] { B, S, D }), B, H, S, S, d, 1.0 / System.Math.Sqrt(d), causal: false, causalOffset: 0,
                    new[] { B, S, D });
                // Composed when the scores fit the budget, and also past it when the backend declines its fused kernel
                // for this size (IFusedAttentionPreference: the portable fused kernels lose to the composed form until
                // the scores are 64M elements). Declining there sent the shape to the per-(batch, head) loop instead.
                // A backend that prefers its fused kernel at this size runs it first, whether or not the scores fit: CUDA's
                // native kernel is one launch where the composed form is eight with their allocations, and a GPU ViT
                // forward is launch-bound (b1 1.30 -> 1.01 ms, b16 3.35 -> 2.39 ms best of three on an RTX 1000 Ada).
                bool fusedPreferred = backend is DirectGpu.CUDA.IFusedAttentionPreference fusedPreference
                    && fusedPreference.PrefersFusedAttention(B, H, S, S, d);
                bool fusedDeclined = backend is DirectGpu.CUDA.IFusedAttentionPreference && !fusedPreferred;
                if (headsOut is null && fusedPreferred)
                    headsOut = TryFusedAttentionOnDevice("MultiHeadAttentionForward", q2d.Reshape(new[] { B, S, D }),
                        k2d.Reshape(new[] { B, S, D }), v2d.Reshape(new[] { B, S, D }), null, B, H, S, S, d,
                        interleaved: true, 1.0 / System.Math.Sqrt(d), 0.0, causal: false, causalOffset: 0,
                        new[] { B, S, D });
                bool composed = false;
                if (headsOut is null && ((long)B * H * S * S <= MhaBatchedScoreElementBudget || fusedDeclined))
                {
                    composed = true;
                    var qhB = ReshapePermuteHeads(backend, q2d, B, S, H, d);                                    // [B*H, S, d]
                    var khT = PermuteResidentGpu(backend, k2d.Reshape(new[] { B, S, H, d }), new[] { 0, 2, 3, 1 })
                        .Reshape(new[] { B * H, d, S });                                                       // [B*H, d, S]
                    var vhB = ReshapePermuteHeads(backend, v2d, B, S, H, d);                                    // [B*H, S, d]
                    var scoresB = TensorMultiplyScalar(BatchMatMul(qhB, khT), scaleT);                         // [B*H, S, S]
                    var attnB = SoftmaxLastAxisGpu(backend, scoresB);
                    headsOut = PermuteResidentGpu(backend, BatchMatMul(attnB, vhB).Reshape(new[] { B, H, S, d }),
                        new[] { 0, 2, 1, 3 });                                                                 // [B, S, H, d]
                }
                else if (headsOut is null && !fusedPreferred)
                {
                    headsOut = TryFusedAttentionOnDevice("MultiHeadAttentionForward", q2d.Reshape(new[] { B, S, D }),
                        k2d.Reshape(new[] { B, S, D }), v2d.Reshape(new[] { B, S, D }), null, B, H, S, S, d,
                        interleaved: true, 1.0 / System.Math.Sqrt(d), 0.0, causal: false, causalOffset: 0,
                        new[] { B, S, D });
                }

                if (headsOut is not null)
                {
                    var batchedProj = TensorMatMul(headsOut.Reshape(new[] { B * S, D }), outWeight);
                    var batchedResult = batchedProj.Reshape(new[] { B, S, D });
                    // The route is tapeless. The composed attention leaves intermediates on BLAS pool threads, so
                    // it drops every thread's and synchronizes the device first. The short and fused kernels leave
                    // only this thread's (the projections), which the per-thread drop frees in queue order with no
                    // device sync: a sync per attention layer made the drop 38% of a GPU ViT b32 forward.
                    DropTransientActivationsCreatedAfter(actSnapshot, batchedProj.DataVector, allThreads: composed);
                    if (s_mhaDiag) MhaDiag(tapeActive: false);
                    return batchedResult;
                }
            }
            // Split into [B*H, S, d] for the per-head loop.
            var qh = ReshapePermuteHeads(backend, q2d, B, S, H, d);
            var kh = ReshapePermuteHeads(backend, k2d, B, S, H, d);
            var vh = ReshapePermuteHeads(backend, v2d, B, S, H, d);

            var headOuts = new Tensor<T>[B * H];
            Tensor<T>? maskFill = null;
            Tensor<T>? maskZeros = null;
            Tensor<bool>?[] maskSlices = Array.Empty<Tensor<bool>?>();
            int maskHeadExtent = 0;
            if (mask is not null)
            {
                var fillData = new T[S * S];
                for (int i = 0; i < fillData.Length; i++)
                    fillData[i] = (T)(object)float.NegativeInfinity;
                maskFill = new Tensor<T>(fillData, new[] { S, S });
                maskZeros = new Tensor<T>(new T[S * S], new[] { S, S });
                maskHeadExtent = mask._shape[1];
                maskSlices = new Tensor<bool>?[checked(mask._shape[0] * maskHeadExtent)];
            }

            try
            {
                for (int bh = 0; bh < B * H; bh++)
                {
                    var qbh = TensorSlice(qh, new[] { bh, 0, 0 }, new[] { 1, S, d }).Reshape(new[] { S, d });
                    var kbh = TensorSlice(kh, new[] { bh, 0, 0 }, new[] { 1, S, d }).Reshape(new[] { S, d });
                    var vbh = TensorSlice(vh, new[] { bh, 0, 0 }, new[] { 1, S, d }).Reshape(new[] { S, d });
                    var scores = TensorMultiplyScalar(TensorMatMulTransposed(qbh, kbh), scaleT);
                    Tensor<T> attn;
                    if (mask is null)
                    {
                        attn = SoftmaxLastAxisGpu(backend, scores);
                    }
                    else
                    {
                        int effectiveBatch = mask._shape[0] == 1 ? 0 : bh / H;
                        int effectiveHead = mask._shape[1] == 1 ? 0 : bh % H;
                        int cacheIndex = effectiveBatch * maskHeadExtent + effectiveHead;
                        Tensor<bool>? headMask = maskSlices[cacheIndex];
                        if (headMask is null)
                        {
                            var headMaskData = new bool[S * S];
                            for (int q = 0; q < S; q++)
                                for (int k = 0; k < S; k++)
                                    headMaskData[q * S + k] = mask[
                                        effectiveBatch,
                                        effectiveHead,
                                        mask._shape[2] == 1 ? 0 : q,
                                        mask._shape[3] == 1 ? 0 : k];
                            headMask = new Tensor<bool>(headMaskData, new[] { S, S });
                            maskSlices[cacheIndex] = headMask;
                        }

                        var maskedScores = ((IEngine)this).TensorWhere(headMask, scores, maskFill!);
                        var rawAttention = SoftmaxLastAxisGpu(backend, maskedScores);
                        // A row whose mask is entirely false makes softmax(-inf,...) undefined. Select
                        // through the same mask once more so those rows—and every masked element—are
                        // exactly zero, matching the CPU contract without a host-side score readback.
                        attn = ((IEngine)this).TensorWhere(headMask, rawAttention, maskZeros!);
                    }
                    headOuts[bh] = TensorMatMul(attn, vbh).Reshape(new[] { 1, S, d });
                }
            }
            finally
            {
                foreach (Tensor<bool>? maskSlice in maskSlices)
                    maskSlice?.Dispose();
                maskFill?.Dispose();
                maskZeros?.Dispose();
            }

            var oBHSD = TensorConcatenate(headOuts, 0).Reshape(new[] { B, H, S, d });
            var oBSHD = PermuteResidentGpu(backend, oBHSD, new[] { 0, 2, 1, 3 }).Reshape(new[] { B * S, D });
            var outProj = TensorMatMul(oBSHD, outWeight);                    // [B*S, D] — the live result buffer
            var result = outProj.Reshape(new[] { B, S, D });
            // Release the dead intermediates (keep the result's resident buffer). Only when no tape depends on
            // them; if a tape is recording (the sub-ops registered backwards), their lifetime is the tape's.
            bool tapeActive = IsTapeActive<T>();
            if (!tapeActive)
                // Tapeless MHA calls: drop the dead intermediates (caller-thread; measured: they are NOT cached on
                // pool threads, so the allThreads variant gives no gain here). The tape-ACTIVE MHA calls are
                // released via the tape-dispose path instead — see GradientTape.
                DropTransientActivationsCreatedAfter(
                    actSnapshot, outProj.DataVector, allThreads: true);
            if (s_mhaDiag) MhaDiag(tapeActive);   // PR #638 diag: count tape-active vs tapeless MHA calls
            return result;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("MultiHeadAttentionForward", capabilityGap);
            return base.MultiHeadAttentionForward(input, qWeight, kWeight, vWeight, outWeight, numHeads, mask);
        }
    }

    /// <inheritdoc/>
    public override Tensor<T> MlpForward<T>(
        Tensor<T> input,
        System.Collections.Generic.IReadOnlyList<Tensor<T>> weights,
        System.Collections.Generic.IReadOnlyList<Tensor<T>?> biases,
        FusedActivationType hiddenActivation,
        FusedActivationType outputActivation = FusedActivationType.None,
        FusedActivationParams? hiddenActivationParams = null,
        FusedActivationParams? outputActivationParams = null)
    {
        using var __gpuOp = EnterGpuOp();
        // The CPU base runs a native-BLAS GEMM chain on the host (downloads input, the whole MLP
        // forward computes on CPU). Decompose into per-layer GPU FusedLinear instead so every layer's
        // GEMM+bias+activation runs on the device and the intermediates stay resident between layers
        // (safe now that strided/chained buffers are handled). Inference-only contract is unchanged:
        // GraphMode disables the GPU backend, so we fall back to base (which throws for tape use).
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (weights is null) throw new ArgumentNullException(nameof(weights));
        if (biases is null) throw new ArgumentNullException(nameof(biases));
        if (weights.Count == 0 || biases.Count != weights.Count || !TryGetBackend(out _))
        {
            return base.MlpForward(input, weights, biases, hiddenActivation, outputActivation,
                hiddenActivationParams, outputActivationParams);
        }

        try
        {
            int last = weights.Count - 1;
            var cur = input;
            int rowFrom = RowMlpSuffixStart(input, weights);
            for (int i = 0; i < weights.Count; i++)
            {
                if (i == rowFrom && TryRowMlpForward(cur, weights, biases, i, hiddenActivation, outputActivation) is { } row)
                    return row;
                var act = (i == last) ? outputActivation : hiddenActivation;
                var ap = (i == last) ? outputActivationParams : hiddenActivationParams;
                cur = FusedLinear(cur, weights[i], biases[i], act, ap);   // GPU-resident per layer
            }
            return cur;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("MlpForward", capabilityGap);
            return base.MlpForward(input, weights, biases, hiddenActivation, outputActivation,
                hiddenActivationParams, outputActivationParams);
        }
    }

    // The most weight elements a layer may have to run in the one-work-group batch-1 kernel. It reads every weight through
    // one compute unit, about 23 GB/s on gfx1012: the parity MLP (784-512-128-10, 1.8 MB of weights) runs in ~70 us as
    // one launch, 0.26-0.28 ms end to end against 0.26-0.34 ms with its first layer on the split-K GEMV (two launches)
    // and 0.40 ms layer by layer. Past ~2 MB a layer reads faster across the whole device than it saves in launches.
    private const int RowMlpMaxLayerWeights = 1 << 19;

    // The first layer of the batch-1 suffix the one-launch kernel runs: every layer from it on is small enough
    // (RowMlpMaxLayerWeights). weights.Count when there is none; the earlier layers run as FusedLinear.
    private static int RowMlpSuffixStart<T>(Tensor<T> input, System.Collections.Generic.IReadOnlyList<Tensor<T>> weights)
    {
        if (input.Rank != 2 || input._shape[0] != 1) return weights.Count;
        int start = weights.Count;
        while (start > 0 && weights[start - 1] is { } w && w.Length <= RowMlpMaxLayerWeights) start--;
        return start;
    }

    // One input row through layers [from, Count) of an MLP in one launch (IRowMlpForwardBackend), or null to run them
    // layer by layer. At batch 1 each layer was about three launches around a few thousand multiply-adds.
    private Tensor<T>? TryRowMlpForward<T>(Tensor<T> input, System.Collections.Generic.IReadOnlyList<Tensor<T>> weights,
        System.Collections.Generic.IReadOnlyList<Tensor<T>?> biases, int from, FusedActivationType hiddenActivation,
        FusedActivationType outputActivation)
    {
        using var __gpuOp = EnterGpuOp();
        int layers = weights.Count - from;
        if (typeof(T) != typeof(float) || IsTapeActive<T>() || layers < 1 || input.Rank != 2 || input._shape[0] != 1
            || !TryGetBackend(out var backend) || backend is not IRowMlpForwardBackend rowMlp)
            return null;
        var widths = new int[layers + 1];
        widths[0] = input._shape[1];
        for (int i = 0; i < layers; i++)
        {
            var w = weights[from + i];
            if (w is null || w.Rank != 2 || w._shape[0] != widths[i]) return null;
            widths[i + 1] = w._shape[1];
            if (biases[from + i] is { } b && b.Length != widths[i + 1]) return null;
        }

        using var inputBuffer = GetOrAllocateBuffer(backend, input);
        var owned = new System.Collections.Generic.List<OwnedBuffer>(2 * layers);
        try
        {
            var weightBuffers = new IGpuBuffer[layers];
            var biasBuffers = new IGpuBuffer?[layers];
            for (int i = 0; i < layers; i++)
            {
                var wb = GetWeightBufferPreferResident(backend, weights[from + i], PersistentTensorRole.Weights);
                owned.Add(wb);
                weightBuffers[i] = wb.Buffer;
                if (biases[from + i] is { } bias)
                {
                    var bb = GetWeightBufferPreferResident(backend, bias, PersistentTensorRole.Biases);
                    owned.Add(bb);
                    biasBuffers[i] = bb.Buffer;
                }
            }
            int outputs = widths[layers];
            // Disposed unless handed to the result (RelinquishOwnership makes the dispose a no-op).
            using var output = AllocateFullyWrittenOutputBuffer(backend, outputs);
            if (!rowMlp.TryRowMlpForward(inputBuffer.Buffer, weightBuffers, biasBuffers, widths, hiddenActivation,
                    outputActivation, output.Buffer))
                return null;
            var result = DeferTensorResult<T>(backend, output.Buffer, outputs, new[] { 1, outputs });
            output.RelinquishOwnership();
            return result;
        }
        finally
        {
            foreach (var buffer in owned) buffer.Dispose();
        }
    }

    // Materializing GPU permute: unlike the public TensorPermute (a metadata-only STRIDED VIEW that
    // shares the input's buffer — whose cached contiguous data does NOT reflect the permuted strides,
    // the source of the deep interleaved-chain divergence), this runs the backend Permute kernel into a
    // fresh CONTIGUOUS device buffer and returns a deferred GPU-resident result. Use this for multi-step
    // GPU compositions so each stage hands the next a correctly-laid-out resident buffer.
    /// <inheritdoc/>
    public override Tensor<T> TensorBroadcastTo<T>(Tensor<T> input, int[] targetShape)
    {
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (targetShape is null) throw new ArgumentNullException(nameof(targetShape));

        // Graph-capture / non-float / rank-shrink / no-GPU defer to base (which validates and handles CPU/GraphMode).
        if (Compilation.GraphMode.IsActive || typeof(T) != typeof(float) || targetShape.Length < input.Rank || !TryGetBackend(out _))
            return base.TensorBroadcastTo(input, targetShape);

        // Tier 1: exact shape match -> identity (zero allocation, zero kernel, zero tape node).
        if (ShapesEqual(input._shape, targetShape))
            return input;

        // Tier 2: pure size-1 leading prepend -> Reshape (zero data copy, records ReshapeBackward when tape is active).
        int rankDiff = targetShape.Length - input.Rank;
        bool leadingAllOne = true;
        for (int i = 0; i < rankDiff; i++)
        {
            if (targetShape[i] != 1) { leadingAllOne = false; break; }
        }
        if (leadingAllOne)
        {
            bool tailMatches = true;
            for (int i = 0; i < input.Rank; i++)
            {
                if (targetShape[rankDiff + i] != input._shape[i]) { tailMatches = false; break; }
            }
            if (tailMatches)
                return Reshape(input, targetShape);
        }

        // Validate broadcast compatibility up front; incompatible or zero-sized target axes defer to base.
        for (int i = 0; i < targetShape.Length; i++)
        {
            int srcDim = i < rankDiff ? 1 : input._shape[i - rankDiff];
            int tgtDim = targetShape[i];
            if (tgtDim <= 0 || (srcDim != tgtDim && srcDim != 1))
                return base.TensorBroadcastTo(input, targetShape);
        }

        try
        {
            Tensor<T> cur;
            bool fallbackToBase = false;
            using (new Autodiff.NoGradScope<T>())
            {
                // Align to the target rank by prepending size-1 axes (a residency-preserving reshape).
                cur = input;
                if (rankDiff > 0)
                {
                    var aligned = new int[targetShape.Length];
                    for (int i = 0; i < rankDiff; i++) aligned[i] = 1;
                    for (int i = 0; i < input.Rank; i++) aligned[rankDiff + i] = input._shape[i];
                    cur = Reshape(cur, aligned);
                }

                // Expand each broadcast axis (size 1 -> target) with the GPU TileAxis kernel without allocating a host zero tensor.
                for (int d = 0; d < targetShape.Length; d++)
                {
                    if (cur._shape[d] == targetShape[d]) continue;
                    if (cur._shape[d] != 1) { fallbackToBase = true; break; }

                    if (TryRepeatAxisOnDevice(cur, targetShape[d], d) is not { } expanded)
                    {
                        fallbackToBase = true;
                        break;
                    }
                    cur = expanded;
                }
            }

            if (fallbackToBase)
                return base.TensorBroadcastTo(input, targetShape);

            var originalShape = (int[])input._shape.Clone();
            Autodiff.DifferentiableOps.RecordUnary(
                "Expand",
                cur,
                input,
                Autodiff.BackwardFunctions<T>.ExpandBackward,
                new object[] { originalShape });
            return cur;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorBroadcastTo", capabilityGap); return base.TensorBroadcastTo(input, targetShape); }
    }

    // ----- Category E: full min/max reduction -----

    /// <inheritdoc/>
    public override (T Min, T Max) TensorAminmax<T>(Tensor<T> tensor)
    {
        BeginHostScalarRead(tensor);
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        // float-only (the backend reduce kernels are float); other dtypes / no-GPU defer to base.
        if (typeof(T) != typeof(float) || tensor.Length == 0 || !TryGetBackend(out var backend))
            return base.TensorAminmax(tensor);

        // max via MaxAxis over the whole tensor (outerSize=1); min via -max(-x) using Negate.
        // The O(n) reduction runs on the GPU; only the two scalars come back, instead of the base
        // downloading the entire tensor to scan on the host.
        try
        {
            var src = tensor.IsContiguous ? tensor : tensor.Contiguous();
            int n = tensor.Length;
            using var bufIn = GetOrAllocateBuffer(backend, src);
            using var bufMax = AllocateOutputBuffer(backend, 1);
            using var bufNeg = AllocateOutputBuffer(backend, n);
            using var bufNegMax = AllocateOutputBuffer(backend, 1);

            backend.MaxAxis(bufIn.Buffer, bufMax.Buffer, 1, n);
            backend.Negate(bufIn.Buffer, bufNeg.Buffer, n);
            backend.MaxAxis(bufNeg.Buffer, bufNegMax.Buffer, 1, n);
            backend.Synchronize();

            float maxV = backend.DownloadBuffer(bufMax.Buffer)[0];
            float minV = -backend.DownloadBuffer(bufNegMax.Buffer)[0];
            return ((T)(object)minV, (T)(object)maxV);
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorBroadcastTo", capabilityGap); return base.TensorAminmax(tensor); }
    }

    /// <inheritdoc/>
    public override T TensorTrace<T>(Tensor<T> tensor)
    {
        BeginHostScalarRead(tensor);
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (typeof(T) != typeof(float) || tensor.Rank != 2 || !ShouldReduceOnDevice(tensor) || !TryGetBatchBackend(out var backend))
            return base.TensorTrace(tensor);

        // trace = sum of the diagonal. Extract the diagonal with the GPU kernel, then GPU reduce-sum;
        // only the scalar comes back instead of the host scanning the whole matrix.
        try
        {
            int rows = tensor._shape[0], cols = tensor._shape[1];
            int n = System.Math.Min(rows, cols);
            var src = tensor.IsContiguous ? tensor : tensor.Contiguous();
            using var bufIn = GetOrAllocateBuffer(backend, src);
            var bufDiag = AllocateOutputBuffer(backend, n);
            backend.ExtractDiagKernel(bufIn.Buffer, bufDiag.Buffer, n, cols);
            var diagArr = FinishGpuOp<T>(backend, bufDiag, n);
            var diag = new Tensor<T>(diagArr, new[] { n });
            var sum = ReduceSum(diag, null, false);
            return sum.AsSpan()[0];
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorTrace", capabilityGap); return base.TensorTrace(tensor); }
    }

    private Tensor<T> PermuteResidentGpu<T>(IDirectGpuBackend backend, Tensor<T> tensor, int[] axes,
        int[]? physicalInputShape = null, int[]? resultShape = null)
    {
        var src = tensor.IsContiguous ? tensor : tensor.Contiguous();
        using var bufIn = GetOrAllocateBuffer(backend, src);
        using var bufOut = AllocateFullyWrittenOutputBuffer(backend, tensor.Length);
        var kernelShape = physicalInputShape ?? src.Shape._dims;
        backend.Permute(bufIn.Buffer, bufOut.Buffer, kernelShape, axes);
        var outShape = resultShape ?? new int[kernelShape.Length];
        if (resultShape is null)
            for (int i = 0; i < kernelShape.Length; i++) outShape[i] = kernelShape[axes[i]];
        var result = DeferTensorResult<T>(backend, bufOut.Buffer, tensor.Length, outShape);
        bufOut.RelinquishOwnership();
        return result;
    }

    // CpuEngine.MaxPool3D is non-virtual, so these are explicit IEngine re-implementations. The scalar
    // overload resolves its defaults then routes through the interface so the int[] GPU path is hit.
    Tensor<T> IEngine.MaxPool3D<T>(Tensor<T> input, int poolSize, int stride, int padding)
    {
        if (stride == 0) stride = poolSize;
        return ((IEngine)this).MaxPool3D(input, new[] { poolSize, poolSize, poolSize },
            new[] { stride, stride, stride }, new[] { padding, padding, padding });
    }

    /// <inheritdoc/>
    Tensor<T> IEngine.MaxPool3D<T>(Tensor<T> input, int[] poolSize, int[] stride, int[] padding)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() && typeof(T) == typeof(float)
            && input.Rank == 5 && poolSize is { Length: 3 } && stride is { Length: 3 }
            && padding is { Length: 3 } && padding[0] == 0 && padding[1] == 0 && padding[2] == 0
            && TryGetBackend(out _))
            return MaxPool3DWithTensorIndices(input, poolSize, stride, out _);

        // GPU maxpool3d kernel handles the no-padding float case; defer everything else (tape/graph,
        // non-float, padded, wrong rank) to the base, which also records the backward.
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || input.Rank != 5 || poolSize is not { Length: 3 } || stride is not { Length: 3 }
            || padding is not { Length: 3 } || padding[0] != 0 || padding[1] != 0 || padding[2] != 0
            || !TryGetBackend(out var backend))
            return base.MaxPool3D(input, poolSize, stride, padding);
        try
        {
            int batch = input.Shape._dims[0], channels = input.Shape._dims[1];
            int inD = input.Shape._dims[2], inH = input.Shape._dims[3], inW = input.Shape._dims[4];
            int kD = poolSize[0], kH = poolSize[1], kW = poolSize[2];
            int sD = stride[0], sH = stride[1], sW = stride[2];
            if (sD <= 0 || sH <= 0 || sW <= 0) return base.MaxPool3D(input, poolSize, stride, padding);
            int outD = (inD - kD) / sD + 1, outH = (inH - kH) / sH + 1, outW = (inW - kW) / sW + 1;
            if (outD <= 0 || outH <= 0 || outW <= 0) return base.MaxPool3D(input, poolSize, stride, padding);
            int outLen = batch * channels * outD * outH * outW;
            using var inBuf = GetOrAllocateBuffer(backend, input);
            var outBuf = AllocateOutputBuffer(backend, outLen);
            try
            {
                backend.MaxPool3D(inBuf.Buffer, outBuf.Buffer, null, batch, channels,
                    inD, inH, inW, outD, outH, outW, kD, kH, kW, sD, sH, sW);
                var result = DeferTensorResult<T>(backend, outBuf.Buffer, outLen,
                    new[] { batch, channels, outD, outH, outW });
                outBuf.RelinquishOwnership();
                return result;
            }
            catch { outBuf.Dispose(); throw; }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("PermuteResidentGpu", capabilityGap); return base.MaxPool3D(input, poolSize, stride, padding); }
    }

    /// <inheritdoc/>
    Tensor<T> IEngine.ScaledDotProductAttention<T>(Tensor<T> query, Tensor<T> key, Tensor<T> value,
        Tensor<bool>? mask, double? scale, out Tensor<T> attentionWeights, double softcap)
    {
        using var __gpuOp = EnterGpuOp();
        if (mask is not null)
            GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        // GPU SDPA kernel: [batch, numHeads, seqQ/seqK, headDim]. Non-float, wrong rank, or unequal
        // Q/K/V feature depths defer to the base (CPU) implementation. The attention-logit soft-cap
        // (Gemma-2) is threaded into every backend kernel below.
        //
        // A LIVE TAPE NO LONGER DEFERS. The forward previously bailed whenever IsTapeActive was true, so
        // attention ran on the CPU for every training step — the case it matters most for. The tape node is
        // recorded on the GPU result instead (see the end of the try block). The backward it names,
        // IEngine.ScaledDotProductAttentionBackward, has its own on-device kernel and IS reachable during
        // backprop: GradientTape.ComputeGradients sets the current tape to null before replaying, so
        // IsTapeActive is FALSE inside backward closures and the GPU backward override takes its normal path.
        if (Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || query.Rank != 4 || key.Rank != 4 || value.Rank != 4 || !TryGetBackend(out var backend))
            return base.ScaledDotProductAttention(query, key, value, mask, scale, out attentionWeights, softcap);
        try
        {
            int batch = query.Shape._dims[0], numHeads = query.Shape._dims[1];
            int seqQ = query.Shape._dims[2], seqK = key.Shape._dims[2], headDim = query.Shape._dims[3];
            if (key.Shape._dims[0] != batch || key.Shape._dims[1] != numHeads || key.Shape._dims[3] != headDim
                || value.Shape._dims[0] != batch || value.Shape._dims[1] != numHeads
                || value.Shape._dims[2] != seqK || value.Shape._dims[3] != headDim
                || (mask is not null && (mask.Rank != 4 || mask.Shape._dims[0] != batch
                    || mask.Shape._dims[1] != numHeads || mask.Shape._dims[2] != seqQ
                    || mask.Shape._dims[3] != seqK)))
                return base.ScaledDotProductAttention(query, key, value, mask, scale, out attentionWeights);
            float sc = (float)(scale ?? (1.0 / System.Math.Sqrt(headDim)));
            int outLen = checked(batch * numHeads * seqQ * headDim);
            int awLen = checked(batch * numHeads * seqQ * seqK);
            using var qB = GetOrAllocateBuffer(backend, query);
            using var kB = GetOrAllocateBuffer(backend, key);
            using var vB = GetOrAllocateBuffer(backend, value);
            using var maskB = mask is null ? default(OwnedBuffer?) : GetOrAllocateBuffer(backend, mask);
            using var outB = AllocateOutputBuffer(backend, outLen);
            using var awB = AllocateOutputBuffer(backend, awLen);
            backend.ScaledDotProductAttention(qB.Buffer, kB.Buffer, vB.Buffer, outB.Buffer, awB.Buffer, maskB?.Buffer,
                batch, numHeads, seqQ, seqK, headDim, sc, false, (float)softcap);
            var result = DeferTensorResult<T>(backend, outB.Buffer, outLen,
                new[] { batch, numHeads, seqQ, headDim });
            attentionWeights = DeferTensorResult<T>(backend, awB.Buffer, awLen,
                new[] { batch, numHeads, seqQ, seqK });
            outB.RelinquishOwnership();
            awB.RelinquishOwnership();

            // Same node CpuEngine records, so gradients are identical in form; RecordIfActive is a no-op
            // when no tape is live, leaving inference untouched.
            float scaleForBackward = sc;
            DifferentiableOps.RecordIfActive("ScaledDotProductAttention", result,
                new[] { query, key, value },
                BackwardFunctions<T>.ScaledDotProductAttentionBackward,
                new object[] { attentionWeights, (double)scaleForBackward });
            return result;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("PermuteResidentGpu", capabilityGap); return base.ScaledDotProductAttention(query, key, value, mask, scale, out attentionWeights); }
    }

    /// <inheritdoc/>
    Tensor<T> IEngine.ScaledDotProductAttentionBackward<T>(
        Tensor<T> gradOutput,
        Tensor<T> query,
        Tensor<T> key,
        Tensor<T> value,
        Tensor<T> attentionWeights,
        double scale,
        out Tensor<T> gradQuery,
        out Tensor<T> gradKey,
        out Tensor<T> gradValue)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || gradOutput.Rank != 4 || query.Rank != 4 || key.Rank != 4 || value.Rank != 4
            || attentionWeights.Rank != 4 || !TryGetBackend(out var backend))
            return base.ScaledDotProductAttentionBackward(gradOutput, query, key, value,
                attentionWeights, scale, out gradQuery, out gradKey, out gradValue);

        try
        {
            int batch = query.Shape._dims[0], numHeads = query.Shape._dims[1];
            int seqQ = query.Shape._dims[2], seqK = key.Shape._dims[2], headDim = query.Shape._dims[3];
            bool SameQueryShape(Tensor<T> tensor) =>
                tensor.Shape._dims[0] == batch && tensor.Shape._dims[1] == numHeads
                && tensor.Shape._dims[2] == seqQ && tensor.Shape._dims[3] == headDim;
            bool SameKeyShape(Tensor<T> tensor) =>
                tensor.Shape._dims[0] == batch && tensor.Shape._dims[1] == numHeads
                && tensor.Shape._dims[2] == seqK && tensor.Shape._dims[3] == headDim;
            bool weightsShapeMatches = attentionWeights.Shape._dims[0] == batch
                && attentionWeights.Shape._dims[1] == numHeads
                && attentionWeights.Shape._dims[2] == seqQ
                && attentionWeights.Shape._dims[3] == seqK;
            if (batch <= 0 || numHeads <= 0 || seqQ <= 0 || seqK <= 0 || headDim <= 0
                || !SameQueryShape(gradOutput) || !SameKeyShape(key) || !SameKeyShape(value)
                || !weightsShapeMatches)
                return base.ScaledDotProductAttentionBackward(gradOutput, query, key, value,
                    attentionWeights, scale, out gradQuery, out gradKey, out gradValue);

            int queryLength = checked(batch * numHeads * seqQ * headDim);
            int keyLength = checked(batch * numHeads * seqK * headDim);
            using var gradOutputBuffer = GetOrAllocateBuffer(backend, gradOutput);
            using var queryBuffer = GetOrAllocateBuffer(backend, query);
            using var keyBuffer = GetOrAllocateBuffer(backend, key);
            using var valueBuffer = GetOrAllocateBuffer(backend, value);
            using var weightsBuffer = GetOrAllocateBuffer(backend, attentionWeights);
            using var gradQueryBuffer = AllocateOutputBuffer(backend, queryLength);
            using var gradKeyBuffer = AllocateOutputBuffer(backend, keyLength);
            using var gradValueBuffer = AllocateOutputBuffer(backend, keyLength);

            backend.ScaledDotProductAttentionBackward(
                gradOutputBuffer.Buffer, queryBuffer.Buffer, keyBuffer.Buffer, valueBuffer.Buffer,
                weightsBuffer.Buffer, gradQueryBuffer.Buffer, gradKeyBuffer.Buffer, gradValueBuffer.Buffer,
                batch, numHeads, seqQ, seqK, headDim, (float)scale, false);

            int[] queryGradientShape = [batch, numHeads, seqQ, headDim];
            int[] keyGradientShape = [batch, numHeads, seqK, headDim];
            gradQuery = DeferTensorResult<T>(backend, gradQueryBuffer.Buffer, queryLength, queryGradientShape);
            gradKey = DeferTensorResult<T>(backend, gradKeyBuffer.Buffer, keyLength, keyGradientShape);
            gradValue = DeferTensorResult<T>(backend, gradValueBuffer.Buffer, keyLength, keyGradientShape);
            gradQueryBuffer.RelinquishOwnership();
            gradKeyBuffer.RelinquishOwnership();
            gradValueBuffer.RelinquishOwnership();
            return gradOutput;
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("PermuteResidentGpu", capabilityGap);
            return base.ScaledDotProductAttentionBackward(gradOutput, query, key, value,
                attentionWeights, scale, out gradQuery, out gradKey, out gradValue);
        }
    }

    /// <inheritdoc/>
    Tensor<T> IEngine.Gather<T>(Tensor<T> input, Tensor<int> indices, int axis)
    {
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        int normalizedAxis = axis < 0 ? axis + input.Rank : axis;
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || normalizedAxis < 0 || normalizedAxis >= input.Rank || !TryGetBackend(out var backend)
            || backend is not IResidentIndexBackend indexBackend)
            return base.Gather(input, indices, axis);
        try
        {
            var contiguousInput = input.IsContiguous ? input : input.Contiguous();
            var contiguousIndices = indices.IsContiguous ? indices : indices.Contiguous();
            int axisSize = input.Shape._dims[normalizedAxis];
            int outerSize = 1;
            for (int i = 0; i < normalizedAxis; i++) outerSize *= input.Shape._dims[i];
            int innerSize = 1;
            for (int i = normalizedAxis + 1; i < input.Rank; i++) innerSize *= input.Shape._dims[i];
            if (!HasResidentIndexStorage(contiguousIndices))
            {
                using var indexDataLease = contiguousIndices.LeaseReadMemory();
                var indexData = ReadOnlyKernelArray.Of(indexDataLease.Memory);
                for (int i = 0; i < contiguousIndices.Length; i++)
                    if (indexData[i] < 0 || indexData[i] >= axisSize)
                        throw new ArgumentException(
                            $"Index {indexData[i]} is out of bounds for axis size {axisSize}");
            }

            var outShape = input.Shape.ToArray();
            outShape[normalizedAxis] = indices.Length;
            int outputLength = outerSize * indices.Length * innerSize;
            using var sourceBuffer = GetOrAllocateBuffer(backend, contiguousInput);
            // Gather only reads: repeated source indices are valid, so only the bounds are checked.
            using var indexBuffer = GetOrAllocateInt32IndexBuffer(backend, contiguousIndices, originalIndices: indices, upperBound: axisSize);
            // Every output element is gathered (the indices were bounds-checked): no zero fill.
            return DispatchDeferredGpuOp<T>(backend, outputLength, outShape, output =>
                indexBackend.IndexSelect(sourceBuffer.Buffer, indexBuffer.Buffer, output,
                    outerSize, axisSize, indices.Length, innerSize), fullyWritten: true);
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.Gather(input, indices, axis);
        }
    }

    Tensor<T> IEngine.Scatter<T>(Tensor<T> input, Tensor<int> indices, Tensor<T> values, int axis)
    {
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        if (values is null) throw new ArgumentNullException(nameof(values));
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        int normalizedAxis = axis < 0 ? axis + input.Rank : axis;
        // Scatter OVERWRITES input at the scattered positions, so d/d(input) is zero there and 1 elsewhere, and
        // d/d(values) gathers the upstream gradient at them. An earlier recording got d(input) wrong by 3.14e-01;
        // this one saves the NORMALISED axis the backward indexes with and runs the same device helpers as
        // index_copy, and GpuTapeGradientParityTests proves BOTH operands against the CPU.
        if (normalizedAxis >= 0 && normalizedAxis < input.Rank)
            CpuEngine.ValidateIndexedValuesShape("Scatter", input._shape, indices.Length, values._shape, normalizedAxis);
        if (Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || normalizedAxis < 0 || normalizedAxis >= input.Rank || !TryGetBackend(out var backend))
            return base.Scatter(input, indices, values, axis);
        try
        {
            int axisSize = input.Shape._dims[normalizedAxis];
            int outerSize = 1;
            for (int i = 0; i < normalizedAxis; i++) outerSize *= input.Shape._dims[i];
            int innerSize = 1;
            for (int i = normalizedAxis + 1; i < input.Rank; i++) innerSize *= input.Shape._dims[i];
            if (values.Length != outerSize * indices.Length * innerSize)
                return base.Scatter(input, indices, values, axis);
            var contiguousIndices = indices.IsContiguous ? indices : indices.Contiguous();
            if (!HasResidentIndexStorage(contiguousIndices)
                && Autodiff.BackwardFunctions<T>.OverwrittenIndexPositions(contiguousIndices.ReadFlattened().Span).Length > 0)
                return base.Scatter(input, indices, values, axis);   // duplicates: see TensorIndexCopy
            if (!HasResidentIndexStorage(contiguousIndices))
            {
                using var indexDataLease = contiguousIndices.LeaseReadMemory();
                var indexData = ReadOnlyKernelArray.Of(indexDataLease.Memory);
                for (int i = 0; i < contiguousIndices.Length; i++)
                    if (indexData[i] < 0 || indexData[i] >= axisSize)
                        throw new ArgumentException(
                            $"Index {indexData[i]} is out of bounds for axis size {axisSize}");
            }

            var contiguousInput = input.IsContiguous ? input : input.Contiguous();
            var contiguousValues = values.IsContiguous ? values : values.Contiguous();
            using var inputBuffer = GetOrAllocateBuffer(backend, contiguousInput);
            using var valuesBuffer = GetOrAllocateBuffer(backend, contiguousValues);
            using var indexBuffer = GetOrAllocateInt32IndexBuffer(backend, contiguousIndices, originalIndices: indices, upperBound: axisSize);
            var scatterResult = DispatchDeferredGpuOp<T>(backend, input.Length, input.Shape.ToArray(), output =>
            {
                backend.Copy(inputBuffer.Buffer, output, input.Length);
                backend.IndexWrite(output, indexBuffer.Buffer, valuesBuffer.Buffer, 0f, mode: 0,
                    outerSize, indices.Length, innerSize, axisSize);
            });
            Autodiff.DifferentiableOps.RecordBinary("Scatter", scatterResult, input, values,
                Autodiff.BackwardFunctions<T>.ScatterBackward, new object[] { indices, normalizedAxis });
            return scatterResult;
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.Scatter(input, indices, values, axis);
        }
    }

    Tensor<T> IEngine.TensorScatter<T>(Tensor<T> destination, Tensor<int> indices, Tensor<T> source, int axis)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);

        if (destination is null) throw new ArgumentNullException(nameof(destination));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        if (source is null) throw new ArgumentNullException(nameof(source));
        int rank = destination.Rank;
        int d = axis < 0 ? axis + rank : axis;
        // Graph capture records its node in the host implementation (the node replays through this engine). Shapes the
        // host rejects go there for its descriptive error. Every other float call runs on the device, training included.
        if (Compilation.GraphMode.IsActive || typeof(T) != typeof(float) || d < 0 || d >= rank
            || indices.Rank != rank || !ShapesEqual(indices._shape, source._shape) || !TryGetBackend(out var backend))
            return base.TensorScatter(destination, indices, source, axis);
        for (int k = 0; k < rank; k++)
            if (k != d && indices._shape[k] != destination._shape[k])
                return base.TensorScatter(destination, indices, source, axis);

        int dstDim = destination._shape[d], srcDim = indices._shape[d];
        int outer = 1; for (int k = 0; k < d; k++) outer *= destination._shape[k];
        int inner = 1; for (int k = d + 1; k < rank; k++) inner *= destination._shape[k];
        int n = destination.Length, m = indices.Length;
        var ci = indices.IsContiguous ? indices : indices.Contiguous();
        if (!HasResidentIndexStorage(ci))
        {
            // Host indices are validated here, as the host implementation does; device-resident ones are not read
            // back, and the kernels skip an out-of-range entry.
            using var indexLease = ci.LeaseReadMemory();
            var indexData = ReadOnlyKernelArray.Of(indexLease.Memory);
            for (int i = 0; i < m; i++)
                if ((uint)indexData[i] >= (uint)dstDim)
                    throw new IndexOutOfRangeException($"Index {indexData[i]} is out of bounds for axis size {dstDim}");
        }

        var leases = new List<OwnedBuffer>();
        try
        {
            var cd = destination.IsContiguous ? destination : destination.Contiguous();
            Tensor<T> result;
            if (m == 0 || n == 0)
            {
                // Nothing is written: the result is the destination. The empty source and indices are never given a
                // buffer (a backend may reject a zero-sized one).
                if (n == 0)
                {
                    result = new Tensor<T>((int[])destination._shape.Clone());
                }
                else
                {
                    using var emptyScatterDestination = GetOrAllocateBuffer(backend, cd);
                    result = DispatchDeferredGpuOp<T>(backend, n, (int[])destination._shape.Clone(),
                        output => backend.Copy(emptyScatterDestination.Buffer, output, n));
                }
                if (IsTapeActive<T>())
                    Autodiff.DifferentiableOps.RecordBinary("TensorScatter", result, destination, source,
                        Autodiff.BackwardFunctions<T>.TensorScatterBackward,
                        new object[] { new Tensor<int>((int[])ci._shape.Clone()), d });
                return result;
            }
            // The last-write test compares float positions along the axis and gathers through float indices; past
            // 2^24 + 1 two positions (or two destination slots) share a float.
            if (Math.Max(srcDim, dstDim) > MaxExactScatterPositions)
                throw new NotSupportedException(
                    $"TensorScatter of {srcDim} writes into an axis of {dstDim} exceeds the {MaxExactScatterPositions} positions a float holds exactly.");
            var cs = source.IsContiguous ? source : source.Contiguous();
            using var destinationBuffer = GetOrAllocateBuffer(backend, cd);
            using var sourceBuffer = GetOrAllocateBuffer(backend, cs);
            using var int32Index = GetOrAllocateInt32IndexBuffer(backend, ci, originalIndices: indices, upperBound: dstDim);
            var floatIndex = RentOpScratch(backend, Math.Max(1, indices.Length), leases);
            IndexConversion.Resolve(backend).Int32ToFloat(int32Index.Buffer, floatIndex, indices.Length);
            IGpuBuffer Scratch(int size) => RentOpScratch(backend, size, leases);
            var claims = Scratch(n);
            var winners = Scratch(m);
            var positions = Scratch(m);
            var zeros = Scratch(m);
            var winningSource = Scratch(m);
            var scattered = Scratch(n);
            var unwritten = Scratch(n);
            var minusOne = Scratch(n);

            result = DispatchDeferredGpuOp<T>(backend, n, (int[])destination._shape.Clone(), output =>
            {
                ScatterLastWritesOnDevice(backend, int32Index.Buffer, floatIndex, positions, claims, winners,
                    outer, srcDim, dstDim, inner);
                // torch.scatter keeps the last write to a slot. Only the winning writes carry their source value into
                // a zeroed buffer, so each written slot receives exactly one non-zero term and the atomic sum is exact.
                backend.Fill(zeros, 0f, m);
                backend.Where(winners, sourceBuffer.Buffer, zeros, winningSource, m);
                backend.Fill(scattered, 0f, n);
                backend.ScatterReduce(scattered, winningSource, int32Index.Buffer, outer, srcDim, dstDim, inner, 0);
                // Slots nothing writes keep the destination.
                backend.Fill(minusOne, -1f, n);
                backend.Equal(claims, minusOne, unwritten, n);
                backend.Where(unwritten, destinationBuffer.Buffer, scattered, output, n);
            });
            if (IsTapeActive<T>())
            {
                // The backward reads the indices this forward used: a caller editing its tensor afterwards must not
                // change the gradient, so the tape keeps a copy.
                var savedIndices = SnapshotIndices(backend, ci);
                Autodiff.DifferentiableOps.RecordBinary("TensorScatter", result, destination, source,
                    Autodiff.BackwardFunctions<T>.TensorScatterBackward, new object[] { savedIndices, d });
            }
            return result;
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback("TensorScatter", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorScatter(destination, indices, source, axis);
        }
        finally
        {
            foreach (var lease in leases) lease.DisposeAfterQueuedUse(backend);
        }
    }

    /// <summary>
    /// Scratch an op's kernels fill completely and drop when the op returns. Inside a compiled step it is a stable
    /// buffer from the step's transient arena, so a captured graph allocates nothing; elsewhere it is an owned buffer
    /// the caller releases after the work queued on it (<see cref="OwnedBuffer.DisposeAfterQueuedUse"/>). Each call
    /// gets a distinct buffer.
    /// </summary>
    private static IGpuBuffer RentOpScratch(IDirectGpuBackend backend, int size, List<OwnedBuffer> leases)
    {
        var lease = AllocateTransientScratch(backend, size, fullyWritten: true);
        leases.Add(lease);
        return lease.Buffer;
    }

    /// <summary>
    /// The largest scatter axis whose write positions (0 .. srcDim - 1) are all distinct floats: every integer up to
    /// 2^24 is exact, so 2^24 + 1 positions.
    /// </summary>
    private const int MaxExactScatterPositions = (1 << 24) + 1;

    /// <summary>
    /// For a scatter of [outer, srcDim, inner] writes into [outer, dstDim, inner]: <paramref name="claims"/> gets, per
    /// destination slot, the position j of the last write to it (-1 where nothing writes), and <paramref name="winners"/>
    /// gets, per write, 1 when it is that last write and 0 when a later write in its fibre overwrites it. All on the
    /// device: an amax scatter of the positions, then a gather of the claims back along the same indices.
    /// </summary>
    private static void ScatterLastWritesOnDevice(IDirectGpuBackend backend, IGpuBuffer int32Index, IGpuBuffer floatIndex,
        IGpuBuffer positions, IGpuBuffer claims, IGpuBuffer winners, int outer, int srcDim, int dstDim, int inner)
    {
        int n = outer * dstDim * inner, m = outer * srcDim * inner;
        // Each write's position j along the axis, generated on the device (no host upload, so graph capture holds).
        IndexConversion.Resolve(backend).ScatterPositions(positions, srcDim, inner, m);
        backend.Fill(claims, -1f, n);
        backend.ScatterReduce(claims, positions, int32Index, outer, srcDim, dstDim, inner, 2);
        backend.TakeAlongDim(claims, floatIndex, winners, outer, srcDim, inner, dstDim);
        backend.Equal(winners, positions, winners, m);
    }

    /// <summary>
    /// The scatter backward's last-write mask (1 for a write that survives, 0 for one a later write overwrote) computed
    /// on the device, shaped like <paramref name="indices"/>. Null when the device cannot compute it.
    /// </summary>
    internal Tensor<T>? TryScatterLastWriteMask<T>(Tensor<int> indices, int axis, int[] destinationShape)
    {
        using var __gpuOp = EnterGpuOp();
        int rank = destinationShape.Length;
        if (typeof(T) != typeof(float) || indices.Rank != rank || axis < 0 || axis >= rank || !TryGetBackend(out var backend))
            return null;
        int dstDim = destinationShape[axis], srcDim = indices._shape[axis];
        int outer = 1; for (int k = 0; k < axis; k++) outer *= destinationShape[k];
        int inner = 1; for (int k = axis + 1; k < rank; k++) inner *= destinationShape[k];
        int n = outer * dstDim * inner, m = indices.Length;
        if (m == 0) return new Tensor<T>((int[])indices._shape.Clone());
        // Positions or indices past a float's exact range would merge; the host mask is exact.
        if (Math.Max(srcDim, dstDim) > MaxExactScatterPositions) return null;
        var ci = indices.IsContiguous ? indices : indices.Contiguous();
        var leases = new List<OwnedBuffer>();
        try
        {
            using var int32Index = GetOrAllocateInt32IndexBuffer(backend, ci, originalIndices: indices, upperBound: dstDim);
            var floatIndex = RentOpScratch(backend, Math.Max(1, indices.Length), leases);
            IndexConversion.Resolve(backend).Int32ToFloat(int32Index.Buffer, floatIndex, indices.Length);
            var claims = RentOpScratch(backend, n, leases);
            var positions = RentOpScratch(backend, m, leases);
            return DispatchDeferredGpuOp<T>(backend, m, (int[])indices._shape.Clone(), winners =>
                ScatterLastWritesOnDevice(backend, int32Index.Buffer, floatIndex, positions, claims, winners,
                    outer, srcDim, dstDim, inner));
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback("TensorScatterBackward", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
        finally
        {
            foreach (var lease in leases) lease.DisposeAfterQueuedUse(backend);
        }
    }

    Tensor<byte> IEngine.TensorGatherPacked(
        Tensor<byte> packed, Tensor<int> indices, int axis, int valuesPerByte)
    {
        using var __gpuOp = EnterGpuOp();
        if (packed is null) throw new ArgumentNullException(nameof(packed));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        if (valuesPerByte is not (1 or 2 or 4 or 8))
            throw new ArgumentOutOfRangeException(nameof(valuesPerByte),
                "valuesPerByte must be 1, 2, 4 or 8");
        int normalizedAxis = axis < 0 ? packed.Rank + axis : axis;
        if (normalizedAxis < 0 || normalizedAxis >= packed.Rank)
            throw new ArgumentOutOfRangeException(nameof(axis));
        if (normalizedAxis == packed.Rank - 1 && valuesPerByte > 1)
            throw new ArgumentException(
                "Packed gather does not support axis == last-dim when valuesPerByte > 1 " +
                "(would cross the packing boundary). Pack on a different axis.");
        if (!TryGetBackend(out var backend) || backend is not IResidentIndexBackend indexBackend)
            return base.TensorGatherPacked(packed, indices, axis, valuesPerByte);
        try
        {
            var contiguousPacked = packed.IsContiguous ? packed : packed.Contiguous();
            var contiguousIndices = indices.IsContiguous ? indices : indices.Contiguous();
            int sourceAxis = packed.Shape._dims[normalizedAxis];
            if (!HasResidentIndexStorage(contiguousIndices))
            {
                using var indexDataLease = contiguousIndices.LeaseReadMemory();
                int[] indexData = ReadOnlyKernelArray.Of(indexDataLease.Memory);
                for (int i = 0; i < contiguousIndices.Length; i++)
                    if (indexData[i] < 0 || indexData[i] >= sourceAxis)
                        throw new IndexOutOfRangeException(
                            $"indices[{i}]={indexData[i]} out of range for axis size {sourceAxis}");
            }

            int outerSize = 1;
            int innerSize = 1;
            for (int i = 0; i < normalizedAxis; i++) outerSize *= packed.Shape._dims[i];
            for (int i = normalizedAxis + 1; i < packed.Rank; i++) innerSize *= packed.Shape._dims[i];
            var outputShape = packed.Shape.ToArray();
            outputShape[normalizedAxis] = indices.Length;
            int outputLength = checked(outerSize * indices.Length * innerSize);
            using var inputBuffer = GetOrAllocateBuffer(backend, contiguousPacked);
            using var indexBuffer = GetOrAllocateInt32IndexBuffer(backend, contiguousIndices, originalIndices: indices, upperBound: sourceAxis);
            return DispatchDeferredGpuOp<byte>(backend, outputLength, outputShape, output =>
                indexBackend.IndexSelect(inputBuffer.Buffer, indexBuffer.Buffer, output,
                    outerSize, sourceAxis, indices.Length, innerSize));
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorGatherPacked(packed, indices, axis, valuesPerByte);
        }
    }

    Tensor<byte> IEngine.TensorScatterPacked(
        Tensor<byte> packed, Tensor<int> indices, Tensor<byte> source, int axis, int valuesPerByte)
    {
        using var __gpuOp = EnterGpuOp();
        if (packed is null) throw new ArgumentNullException(nameof(packed));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        if (source is null) throw new ArgumentNullException(nameof(source));
        if (valuesPerByte is not (1 or 2 or 4 or 8))
            throw new ArgumentOutOfRangeException(nameof(valuesPerByte));
        int normalizedAxis = axis < 0 ? packed.Rank + axis : axis;
        if (normalizedAxis < 0 || normalizedAxis >= packed.Rank)
            throw new ArgumentOutOfRangeException(nameof(axis));
        if (normalizedAxis == packed.Rank - 1 && valuesPerByte > 1)
            throw new ArgumentException(
                "Packed scatter does not support axis == last-dim when valuesPerByte > 1.");
        if (source.Rank != packed.Rank)
            throw new ArgumentException("source rank must match packed rank.", nameof(source));
        if (!TryGetBackend(out var backend))
            return base.TensorScatterPacked(packed, indices, source, axis, valuesPerByte);
        try
        {
            var contiguousPacked = packed.IsContiguous ? packed : packed.Contiguous();
            var contiguousSource = source.IsContiguous ? source : source.Contiguous();
            var contiguousIndices = indices.IsContiguous ? indices : indices.Contiguous();
            int destinationAxis = packed.Shape._dims[normalizedAxis];
            int sourceAxis = source.Shape._dims[normalizedAxis];
            if (sourceAxis != indices.Length)
                throw new ArgumentException(
                    $"source.shape[{normalizedAxis}]={sourceAxis} must match indices.length={indices.Length}");
            for (int dimension = 0; dimension < packed.Rank; dimension++)
                if (dimension != normalizedAxis && source.Shape._dims[dimension] != packed.Shape._dims[dimension])
                    throw new ArgumentException("source shape must match packed outside the scatter axis.",
                        nameof(source));
            if (!HasResidentIndexStorage(contiguousIndices))
            {
                using var indexDataLease = contiguousIndices.LeaseReadMemory();
                int[] indexData = ReadOnlyKernelArray.Of(indexDataLease.Memory);
                for (int i = 0; i < contiguousIndices.Length; i++)
                    if (indexData[i] < 0 || indexData[i] >= destinationAxis)
                        throw new IndexOutOfRangeException(
                            $"indices[{i}]={indexData[i]} out of range for axis size {destinationAxis}");
            }

            int outerSize = 1;
            int innerSize = 1;
            for (int i = 0; i < normalizedAxis; i++) outerSize *= packed.Shape._dims[i];
            for (int i = normalizedAxis + 1; i < packed.Rank; i++) innerSize *= packed.Shape._dims[i];
            using var destinationBuffer = GetOrAllocateBuffer(backend, contiguousPacked);
            using var sourceBuffer = GetOrAllocateBuffer(backend, contiguousSource);
            using var indexBuffer = GetOrAllocateInt32IndexBuffer(backend, contiguousIndices, originalIndices: indices, upperBound: destinationAxis);
            return DispatchDeferredGpuOp<byte>(backend, packed.Length, packed.Shape.ToArray(), output =>
            {
                backend.Copy(destinationBuffer.Buffer, output, packed.Length);
                backend.IndexWrite(output, indexBuffer.Buffer, sourceBuffer.Buffer, 0f, mode: 0,
                    outerSize, sourceAxis, innerSize, destinationAxis);
            });
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorScatterPacked(packed, indices, source, axis, valuesPerByte);
        }
    }

    // Explicit interface aliases keep the interface map on this engine and route directly to the
    // resident primitives used by their CpuEngine definitions.

    Tensor<T> IEngine.TensorIndexSelectDiff<T>(Tensor<T> source, Tensor<int> indices, int axis)
    {
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        return TensorIndexSelect(source, indices, axis);
    }

    Tensor<T> IEngine.TensorStackDiff<T>(Tensor<T>[] tensors, int axis)
        => TensorStack(tensors, axis);

    Tensor<T> IEngine.TensorSquare<T>(Tensor<T> tensor)
        => TensorMultiply(tensor, tensor);

    Tensor<T> IEngine.OctonionAddTensor<T>(Tensor<T> a, Tensor<T> b)
        => TensorAdd(a, b);

    Tensor<T> IEngine.TensorScaledDotProductAttention<T>(Tensor<T> query, Tensor<T> key, Tensor<T> value)
    {
        if (typeof(T) != typeof(float) || query.Rank != 4 || key.Rank != 4 || value.Rank != 4
            || AiDotNet.Tensors.Engines.DirectGpu.DirectGpuEngineOptions.DecomposeScaledDotProductAttention)
            return base.TensorScaledDotProductAttention(query, key, value);
        return ScaledDotProductAttention(query, key, value, mask: null, scale: null, isCausal: false, softcap: 0.0);
    }

    Tensor<T> IEngine.TensorEinsum<T>(string subscripts, params Tensor<T>[] tensors)
    {
        if (subscripts is null) throw new ArgumentNullException(nameof(subscripts));
        if (tensors is null || tensors.Length == 0)
            throw new ArgumentNullException(nameof(tensors));

        string normalized = subscripts.Replace(" ", string.Empty);
        if (tensors.Length == 2)
        {
            if (normalized == "bij,bjk->bik") return BatchMatMul(tensors[0], tensors[1]);
            if (normalized == "ij,jk->ik") return TensorMatMul(tensors[0], tensors[1]);
            if (normalized == "bi,bj->bij")
                return ((IEngine)this).TensorBatchOuterProduct(tensors[0], tensors[1]);
            if (normalized == "i,j->ij")
                return ((IEngine)this).TensorOuterProduct(tensors[0], tensors[1]);
        }
        return base.TensorEinsum(subscripts, tensors);
    }

    Tensor<int> IEngine.TensorArgMax<T>(Tensor<T> tensor, int axis)
    {
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.MixedElementTypes);
        return TensorArgExtremaResident(tensor, axis, findMaximum: true);
    }

    Tensor<int> IEngine.TensorArgMin<T>(Tensor<T> tensor, int axis)
    {
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.MixedElementTypes);
        return TensorArgExtremaResident(tensor, axis, findMaximum: false);
    }

    private Tensor<int> TensorArgExtremaResident<T>(Tensor<T> tensor, int axis, bool findMaximum)
    {
        using var __gpuOp = EnterGpuOp();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        int normalizedAxis = axis < 0 ? tensor.Rank + axis : axis;
        if (typeof(T) != typeof(float) || normalizedAxis < 0 || normalizedAxis >= tensor.Rank
            || tensor.Shape._dims[normalizedAxis] > 16_777_216
            || !TryGetBackend(out var backend))
            return findMaximum ? base.TensorArgMax(tensor, axis) : base.TensorArgMin(tensor, axis);

        try
        {
            Tensor<T> source = tensor;
            if (normalizedAxis != tensor.Rank - 1)
            {
                var permutation = new int[tensor.Rank];
                int destination = 0;
                for (int i = 0; i < tensor.Rank; i++)
                    if (i != normalizedAxis) permutation[destination++] = i;
                permutation[^1] = normalizedAxis;
                source = PermuteResidentGpu(backend, tensor, permutation);
            }

            int reduceSize = tensor.Shape._dims[normalizedAxis];
            int outputLength = tensor.Length / reduceSize;
            var outputShape = tensor.Shape._dims.Where((_, i) => i != normalizedAxis).ToArray();
            if (outputShape.Length == 0) outputShape = new[] { 1 };
            using var sourceBuffer = GetOrAllocateBuffer(backend, source);
            using var outputBuffer = AllocateOutputBuffer(backend, outputLength);
            if (findMaximum)
                backend.ArgMaxAxis(sourceBuffer.Buffer, outputBuffer.Buffer, outputLength, reduceSize);
            else
                backend.ArgMin(sourceBuffer.Buffer, outputBuffer.Buffer, outputLength, reduceSize);
            var result = DeferTensorResult<int>(backend, outputBuffer.Buffer, outputLength, outputShape);
            outputBuffer.RelinquishOwnership();
            return result;
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return findMaximum ? base.TensorArgMax(tensor, axis) : base.TensorArgMin(tensor, axis);
        }
    }

    Tensor<TValue> IEngine.TensorEmbeddingLookup<TValue, TIndex>(
        Tensor<TValue> embeddings, Tensor<TIndex> indices)
    {
        using var __gpuOp = EnterGpuOp();
        if (embeddings is null) throw new ArgumentNullException(nameof(embeddings));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.MixedElementTypes);
        if (embeddings.Rank != 2)
            throw new ArgumentException(
                $"Embeddings must be a 2D tensor [vocab_size, embedding_dim]. Got rank {embeddings.Rank}.");
        if (typeof(TValue) != typeof(float)
            || (typeof(TIndex) != typeof(int) && typeof(TIndex) != typeof(byte))
            || Compilation.GraphMode.IsActive
            || !TryGetBackend(out var backend))
            return base.TensorEmbeddingLookup(embeddings, indices);

        try
        {
            int vocabSize = embeddings.Shape._dims[0];
            int embeddingDim = embeddings.Shape._dims[1];
            int numIndices = indices.Length;
            // A taped lookup snapshots its ids for the backward anyway; reading them before dispatch also range-checks
            // device-resident ids (an argmax result, say), which the device kernel would otherwise read out of bounds.
            long[]? tapeIndices = null;
            // Anomaly mode without a tape used to take the validating CPU path; it is validated here as well.
            if (DifferentiableOps.IsTapeActiveForThread<TValue>() || Autodiff.AnomalyModeScope.IsActive)
            {
                tapeIndices = SnapshotIndicesToLongArray(indices);
                for (int i = 0; i < tapeIndices.Length; i++)
                    if (tapeIndices[i] < 0 || tapeIndices[i] >= vocabSize)
                        throw new ArgumentOutOfRangeException(nameof(indices),
                            $"Embedding index {tapeIndices[i]} at position {i} is outside [0, {vocabSize}).");
            }
            OwnedBuffer indexBuffer;
            if (typeof(TIndex) == typeof(int))
            {
                var intIndices = (Tensor<int>)(object)indices;
                var contiguousIndices = intIndices.IsContiguous
                    ? intIndices
                    : (Tensor<int>)intIndices.Contiguous();
                if (!HasResidentIndexStorage(contiguousIndices))
                {
                    using var indexValuesLease = contiguousIndices.LeaseArray();
                    var indexValues = indexValuesLease.Array;
                    ValidateEmbeddingIndices(indexValues, vocabSize, nameof(indices));
                }
                indexBuffer = GetOrAllocateInt32IndexBuffer(backend, contiguousIndices, originalIndices: intIndices, upperBound: vocabSize);
            }
            else
            {
                var byteIndices = (Tensor<byte>)(object)indices;
                var contiguousIndices = byteIndices.IsContiguous
                    ? byteIndices
                    : (Tensor<byte>)byteIndices.Contiguous();
                bool resident = HasResidentTensorStorage(contiguousIndices);
                if (!resident)
                {
                    using var valuesLease = contiguousIndices.LeaseReadMemory();
                    byte[] values = ReadOnlyKernelArray.Of(valuesLease.Memory);
                    var nativeValues = new int[contiguousIndices.Length];
                    for (int i = 0; i < contiguousIndices.Length; i++)
                    {
                        nativeValues[i] = values[i];
                        if (nativeValues[i] >= vocabSize)
                            throw new ArgumentOutOfRangeException(nameof(indices),
                                $"Index {nativeValues[i]} at position {i} is out of bounds for embedding table with vocabulary size {vocabSize}.");
                    }
                    indexBuffer = new OwnedBuffer(
                        backend.AllocateIntBuffer(nativeValues), ownsBuffer: true);
                }
                else
                {
                    using var numericIndices = GetOrAllocateBuffer(backend, contiguousIndices);
                    indexBuffer = ConvertNumericIndicesToInt32(
                        backend, numericIndices.Buffer, numIndices);
                }
            }

            var outputShape = new int[indices.Rank + 1];
            Array.Copy(indices.Shape._dims, outputShape, indices.Rank);
            outputShape[^1] = embeddingDim;
            using var embeddingBuffer = GetOrAllocateBuffer(backend, embeddings);
            using (indexBuffer)
            using (var outputBuffer = AllocateOutputBuffer(
                backend, checked(numIndices * embeddingDim)))
            {
                backend.Embedding(indexBuffer.Buffer, embeddingBuffer.Buffer, outputBuffer.Buffer,
                    numIndices, embeddingDim);
                var result = DeferTensorResult<TValue>(backend, outputBuffer.Buffer,
                    numIndices * embeddingDim, outputShape);
                outputBuffer.RelinquishOwnership();
                if (tapeIndices is not null && DifferentiableOps.IsTapeActiveForThread<TValue>())
                {
                    var indicesSnap = tapeIndices;
                    var indicesShapeSnap = (int[])indices._shape.Clone();
                    DifferentiableOps.RecordUnary(
                        "TensorEmbeddingLookup",
                        result,
                        embeddings,
                        BackwardFunctions<TValue>.TensorEmbeddingLookupBackward,
                        new object[] { indicesSnap, indicesShapeSnap, vocabSize, embeddingDim });
                }
                return result;
            }
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorEmbeddingLookup(embeddings, indices);
        }
    }

    private static bool HasResidentTensorStorage<T>(Tensor<T> tensor)
    {
        if (tensor.IsGpuResident) return true;
        var backingArray = tensor.GetBackingArrayForCacheLookupUnsafe();
        return backingArray is not null &&
            Helpers.HostSync.IsPending(backingArray);
    }

    private static void ValidateEmbeddingIndices(
        int[] values, int vocabularySize, string parameterName)
    {
        for (int i = 0; i < values.Length; i++)
            if (values[i] < 0 || values[i] >= vocabularySize)
                throw new ArgumentOutOfRangeException(parameterName,
                    $"Index {values[i]} at position {i} is out of bounds for embedding table with vocabulary size {vocabularySize}.");
    }

    private static Tensor<int> NarrowIndices(Tensor<long> indices, int vocabSize)
    {
        var wide = indices.ReadFlattened().Span;
        var narrow = new int[indices.Length];
        for (int i = 0; i < narrow.Length; i++)
        {
            long id = wide[i];
            if (id < 0 || id >= vocabSize)
                throw new ArgumentOutOfRangeException(nameof(indices),
                    $"Index {id} at position {i} is out of bounds for vocabulary size {vocabSize}.");
            narrow[i] = (int)id;
        }
        return new Tensor<int>(narrow, (int[])indices._shape.Clone());
    }

    Tensor<TValue> IEngine.TensorEmbeddingLookupBackward<TValue, TIndex>(
        Tensor<TValue> gradOutput, Tensor<TIndex> indices, int vocabSize, int embeddingDim)
    {
        using var __gpuOp = EnterGpuOp();
        if (gradOutput is null) throw new ArgumentNullException(nameof(gradOutput));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        if (vocabSize <= 0) throw new ArgumentOutOfRangeException(nameof(vocabSize));
        if (embeddingDim <= 0) throw new ArgumentOutOfRangeException(nameof(embeddingDim));
        if (typeof(TValue) != typeof(float) || (typeof(TIndex) != typeof(int) && typeof(TIndex) != typeof(long))
            || !TryGetBackend(out var backend) || backend is not IResidentIndexBackend indexBackend)
            return base.TensorEmbeddingLookupBackward(gradOutput, indices, vocabSize, embeddingDim);

        try
        {
            int numIndices = indices.Length;
            if (gradOutput.Length != checked(numIndices * embeddingDim))
                return base.TensorEmbeddingLookupBackward(gradOutput, indices, vocabSize, embeddingDim);
            // The tape's backward (and a sparse gradient made dense) hands host long ids: narrow them to the int32 ids
            // the scatter kernel reads. A vocabulary index always fits, and one out of range is rejected below.
            var intIndices = typeof(TIndex) == typeof(int)
                ? (Tensor<int>)(object)indices
                : NarrowIndices((Tensor<long>)(object)indices, vocabSize);
            var contiguousIndices = intIndices.IsContiguous
                ? intIndices
                : (Tensor<int>)intIndices.Contiguous();
            if (!HasResidentIndexStorage(contiguousIndices))
            {
                using var indexValuesLease = contiguousIndices.LeaseReadMemory();
                var indexValues = ReadOnlyKernelArray.Of(indexValuesLease.Memory);
                for (int i = 0; i < numIndices; i++)
                    if (indexValues[i] < 0 || indexValues[i] >= vocabSize)
                        throw new ArgumentOutOfRangeException(nameof(indices),
                            $"Index {indexValues[i]} at position {i} is out of bounds for vocabulary size {vocabSize}.");
            }

            using var gradientBuffer = GetOrAllocateBuffer(backend, gradOutput);
            using var indexBuffer = GetOrAllocateInt32IndexBuffer(backend, contiguousIndices, originalIndices: intIndices, upperBound: vocabSize);
            return DispatchDeferredGpuOp<TValue>(backend, checked(vocabSize * embeddingDim),
                new[] { vocabSize, embeddingDim }, output =>
                {
                    backend.Fill(output, 0f, vocabSize * embeddingDim);
                    indexBackend.IndexAdd(output, indexBuffer.Buffer, gradientBuffer.Buffer, output,
                        outerSize: 1, sourceAxis: numIndices, destinationAxis: vocabSize,
                        innerSize: embeddingDim);
                });
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.TensorEmbeddingLookupBackward(gradOutput, indices, vocabSize, embeddingDim);
        }
    }

    // #775: GPU compositions for genuinely CPU-bound element-wise ops. Each CpuEngine body runs a raw
    // NumOps span loop (it reaches no virtual primitive), so without these it executes on the CPU even
    // on a GPU engine — a silent CPU fallback the parity harness would score as a false CPU-vs-CPU pass.
    // Composing from the GPU-resident public overrides (TensorMultiply/Add/Negate/AddScalar) moves them
    // on-device for EVERY backend at once (each backend supplies its own primitives), and mirrors the
    // CpuEngine op ORDER so the fp32 result is bit-identical. Defer to base under a live tape / GraphMode
    // so the recorded backward graph is unchanged.

    Tensor<T> IEngine.ComplexMagnitudeSquared<T>(Tensor<T> real, Tensor<T> imag)
    {
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive)
            return base.ComplexMagnitudeSquared(real, imag);
        // re*re + im*im — same two-multiply-then-add order as CpuEngine.
        return TensorAdd(TensorMultiply(real, real), TensorMultiply(imag, imag));
    }

    Tensor<T> IEngine.SigmoidDerivative<T>(Tensor<T> sigmoidOutput)
    {
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive)
            return base.SigmoidDerivative(sigmoidOutput);
        // y * (1 - y): negate, +1, multiply — mirrors CpuEngine's op sequence exactly.
        var numOps = MathHelper.GetNumericOperations<T>();
        var oneMinusY = TensorAddScalar(TensorNegate(sigmoidOutput), numOps.One);
        return TensorMultiply(sigmoidOutput, oneMinusY);
    }

    Tensor<T> IEngine.TanhDerivative<T>(Tensor<T> tanhOutput)
    {
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive)
            return base.TanhDerivative(tanhOutput);
        // 1 - y*y: square, negate, +1 — mirrors CpuEngine's op sequence exactly.
        var numOps = MathHelper.GetNumericOperations<T>();
        return TensorAddScalar(TensorNegate(TensorMultiply(tanhOutput, tanhOutput)), numOps.One);
    }

    Tensor<T> IEngine.ScalarMinusTensor<T>(T scalar, Tensor<T> tensor)
    {
        // A plain tape needs no bail: Negate and AddScalar each record their own node, so the composition carries
        // the gradient (-1). The bail downloaded the input.
        if (Compilation.GraphMode.IsActive || Autodiff.AnomalyModeScope.IsActive)
            return base.ScalarMinusTensor(scalar, tensor);
        // scalar - x = (-x) + scalar — negate then AddScalar, mirroring CpuEngine exactly.
        return TensorAddScalar(TensorNegate(tensor), scalar);
    }

    Tensor<T> IEngine.TensorOuterProduct<T>(Tensor<T> a, Tensor<T> b)
    {
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive)
            return base.TensorOuterProduct(a, b);
        // outer(a,b)[i,j] = a_i * b_j == (a as [n,1]) @ (b as [1,m]). The contraction dim is 1, so it
        // is a single multiply per element (no accumulation) — bit-identical to the CpuEngine loop and
        // fully GPU-resident via TensorMatMul. Flatten to 1-D first (OuterProduct treats both as vectors).
        int n = a.Length, m = b.Length;
        var af = a.IsContiguous ? a : a.Contiguous();
        var bf = b.IsContiguous ? b : b.Contiguous();
        return TensorMatMul(af.Reshape(new[] { n, 1 }), bf.Reshape(new[] { 1, m }));
    }

    // #775: BatchNormAffine is inference-mode affine batch-norm — y = gamma*(x-mean)/sqrt(var+eps)+beta
    // using the PROVIDED running mean/variance. That is exactly BatchNormInference, which has a dedicated
    // on-device kernel. CpuEngine.BatchNormAffine instead routes through BatchNormInferenceInto, whose
    // allocate-free Into variant has no GPU override, so it runs on the host even on a GPU engine. Route
    // to the resident BatchNormInference override (identical computation → same result). Defer under
    // tape/GraphMode/non-rank-4 to base, which BatchNormInference itself also does.
    public override Tensor<T> BatchNormAffine<T>(Tensor<T> x, Tensor<T> gamma, Tensor<T> beta, Tensor<T> mean, Tensor<T> variance, double epsilon)
    {
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || x.Rank != 4)
            return base.BatchNormAffine(x, gamma, beta, mean, variance, epsilon);
        return BatchNormInference(x, gamma, beta, mean, variance, epsilon);
    }

    // #775: population variance over the given axes, composed to run on-device. Mirrors CpuEngine's
    // TWO-PASS algorithm E[(x-mean)^2] (not the one-pass E[x^2]-E[x]^2, which cancels), so it tracks
    // the CPU result tightly: reduce the mean keeping dims, broadcast-subtract, square, reduce again.
    // ReduceMean and the elementwise ops are GPU-resident; the per-outer-group broadcast-subtract runs
    // on the host but stays deterministic. Defer to base under a live tape/GraphMode (which also records
    // the dedicated ReduceVariance backward node).
    Tensor<T> IEngine.ReduceVariance<T>(Tensor<T> input, int[] axes, bool keepDims)
    {
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive)
            return base.ReduceVariance(input, axes, keepDims);
        var mean = ReduceMean(input, axes, keepDims: true);
        var centered = TensorBroadcastSubtract(input, mean);
        var sq = TensorMultiply(centered, centered);
        return ReduceMean(sq, axes, keepDims);
    }

    // #775: log-variance = log(variance + eps). Reuse the on-device ReduceVariance compose (via the
    // interface so the explicit override is hit, not the inherited CpuEngine method), then AddScalar +
    // TensorLog — same op order as CpuEngine.ReduceLogVariance. Defer to base under tape/GraphMode.
    Tensor<T> IEngine.ReduceLogVariance<T>(Tensor<T> input, int[] axes, bool keepDims, double epsilon)
    {
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive)
            return base.ReduceLogVariance(input, axes, keepDims, epsilon);
        var numOps = MathHelper.GetNumericOperations<T>();
        var variance = ((IEngine)this).ReduceVariance(input, axes, keepDims);
        return TensorLog(TensorAddScalar(variance, numOps.FromDouble(epsilon)));
    }

    // #775: reduce-std = sqrt(reduce-variance), exactly as CpuEngine. On a GPU engine CpuEngine.ReduceStd's
    // `this.ReduceVariance` binds to the CPU method (ReduceVariance is an explicit-interface override), so
    // ReduceStd ran on the host; route ReduceVariance through the interface to hit the on-device compose,
    // then TensorSqrt. Defer to base under tape/GraphMode.
    Tensor<T> IEngine.ReduceStd<T>(Tensor<T> input, int[] axes, bool keepDims)
    {
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive)
            return base.ReduceStd(input, axes, keepDims);
        return TensorSqrt(((IEngine)this).ReduceVariance(input, axes, keepDims));
    }

    // #775: whole-tensor population variance/std (output [1]). Reduce over ALL axes via the on-device
    // ReduceVariance compose (through the interface), reshape to [1]; std = sqrt(var). Same two-pass
    // population formula as CpuEngine. Defer to base under tape/GraphMode.
    Tensor<T> IEngine.TensorVar<T>(Tensor<T> tensor)
    {
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive)
            return base.TensorVar(tensor);
        var allAxes = new int[tensor.Rank];
        for (int i = 0; i < tensor.Rank; i++) allAxes[i] = i;
        return ((IEngine)this).ReduceVariance(tensor, allAxes, keepDims: false).Reshape(new[] { 1 });
    }

    Tensor<T> IEngine.TensorStd<T>(Tensor<T> tensor)
    {
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive)
            return base.TensorStd(tensor);
        return TensorSqrt(((IEngine)this).TensorVar(tensor));
    }

    // #775: MSE loss = mean((pred - target)^2), output [1]. Subtract -> square -> reduce-mean over all
    // axes (all GPU-resident), reshape to [1]. Defer to base under tape/GraphMode.
    Tensor<T> IEngine.TensorMSELoss<T>(Tensor<T> predictions, Tensor<T> targets)
        => TensorMSELoss(predictions, targets);   // one implementation for IEngine and concrete-type callers

    // #775: order-2 Taylor softmax = normalize(1 + s + s^2/2) along `axis`, s = x - max(x). Only order 2
    // is accelerated: its polynomial 0.5*(s+1)^2 + 0.5 >= 0.5 > 0, so the axis-sum is strictly positive
    // and CpuEngine's sumExp==0 fallback is provably dead — matching the CPU value under Accum(1e-3).
    // Other orders (polynomial may vanish/negate) and tape/GraphMode defer to base. The per-row
    // max/sum broadcast runs on the host (deterministic); the poly + reductions are GPU-resident.
    Tensor<T> IEngine.TaylorSoftmax<T>(Tensor<T> input, int order, int axis)
    {
        using var __gpuOp = EnterGpuOp();
        int ax = axis < 0 ? input.Rank + axis : axis;
        if (order != 2 || IsTapeActive<T>() || Compilation.GraphMode.IsActive || ax < 0 || ax >= input.Rank)
            return base.TaylorSoftmax(input, order, axis);
        var axes = new[] { ax };
        var numOps = MathHelper.GetNumericOperations<T>();
        if (typeof(T) != typeof(float) || !TryGetBackend(out var backend))
            return base.TaylorSoftmax(input, order, axis);
        var max = ReduceAxisGpu(input, axes, keepDims: true, backend, ReduceOperation.Max);
        var shifted = TensorBroadcastSubtract(input, max);                 // s = x - max
        var sq = TensorMultiply(shifted, shifted);                         // s^2
        // 1 + s + s^2/2 (0.5 is exact, so *0.5 == CpuEngine's /2!).
        var poly = TensorAddScalar(TensorAdd(shifted, TensorMultiplyScalar(sq, numOps.FromDouble(0.5))), numOps.One);
        var sum = ReduceSum(poly, axes, keepDims: true);
        return TensorBroadcastDivide(poly, sum);
    }

    Tensor<T> IEngine.TaylorSoftmaxBackward<T>(
        Tensor<T> gradOutput, Tensor<T> input, Tensor<T> output, int order, int axis)
    {
        using var __gpuOp = EnterGpuOp();
        int ax = axis < 0 ? input.Rank + axis : axis;
        // Order 2 only, as the forward: g(z) = 1 + z + z^2/2 >= 1/2 never vanishes, so g'/g is finite everywhere.
        if (order != 2 || IsTapeActive<T>() || Compilation.GraphMode.IsActive || ax < 0 || ax >= input.Rank
            || typeof(T) != typeof(float) || input.Shape._dims[ax] == 0 || !TryGetBackend(out _))
            return base.TaylorSoftmaxBackward(gradOutput, input, output, order, axis);

        // The CPU backward's exact formula, on the device. The forward evaluates g at z = x - max(x) (the FIRST maximum
        // along the axis) and normalises, y = g(z) / sum g(z), so
        //   dL/dz_i = y_i (dL/dy_i - sum_j dL/dy_j y_j) g'(z_i) / g(z_i),   dL/dx_k = dL/dz_k - [k = argmax] sum_i dL/dz_i.
        // g is not shift-invariant the way exp is: evaluating it at x and dropping the argmax term (as this path did)
        // is the gradient of a different function. The row ops work on the last axis; another axis is moved there and
        // back, on the device.
        int last = input.Rank - 1;
        if (ax != last)
        {
            var perm = AxisLastPermutation(input.Rank, ax);
            var moved = TaylorSoftmaxBackwardLastAxis(
                PermutedContiguous(gradOutput, perm), PermutedContiguous(input, perm), PermutedContiguous(output, perm));
            return PermutedContiguous(moved, InversePermutation(perm));
        }
        return TaylorSoftmaxBackwardLastAxis(gradOutput, input, output);
    }

    /// <summary>The order-2 Taylor-softmax backward along the last axis, every step a GPU-resident primitive.</summary>
    private Tensor<T> TaylorSoftmaxBackwardLastAxis<T>(Tensor<T> gradOutput, Tensor<T> input, Tensor<T> output)
    {
        var engine = (IEngine)this;
        var numOps = MathHelper.GetNumericOperations<T>();
        int last = input.Rank - 1;
        int axisSize = input.Shape._dims[last];
        var axes = new[] { last };

        var max = ReduceMax(input, axes, keepDims: true);
        var z = TensorBroadcastSubtract(input, max);
        var g = TensorAddScalar(TensorAdd(z, TensorMultiplyScalar(TensorMultiply(z, z), numOps.FromDouble(0.5))), numOps.One);
        var gPrime = TensorAddScalar(z, numOps.One);

        var dot = ReduceSum(TensorMultiply(gradOutput, output), axes, keepDims: true);
        var dz = TensorMultiply(TensorMultiply(output, TensorBroadcastSubtract(gradOutput, dot)), TensorDivide(gPrime, g));

        // The shift's gradient goes to the first argmax, the element the forward subtracted (TensorArgMax keeps the
        // first of equal maxima, as the CPU scan does).
        var shiftGrad = ReduceSum(dz, axes, keepDims: true);
        var firstMax = engine.TensorOneHot<T>(engine.TensorArgMax(input, last), axisSize);
        var correction = TensorBroadcastMultiply(Reshape(firstMax, input.Shape.ToArray()), shiftGrad);
        return TensorSubtract(dz, correction);
    }

    // #775: spherical softmax = Softmax(x / ||x||_2) along `axis`. L2-normalize on-device (square ->
    // axis-sum -> sqrt -> broadcast-divide) then the GPU-resident TensorSoftmax. For Rand inputs the
    // norm is strictly positive so CpuEngine's norm==0 guard is dead; defer to base under tape/GraphMode.
    Tensor<T> IEngine.SphericalSoftmax<T>(Tensor<T> input, int axis)
    {
        int ax = axis < 0 ? input.Rank + axis : axis;
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || ax < 0 || ax >= input.Rank)
            return base.SphericalSoftmax(input, axis);
        var axes = new[] { ax };
        var sumSq = ReduceSum(TensorMultiply(input, input), axes, keepDims: true);
        var normalized = TensorBroadcastDivide(input, TensorSqrt(sumSq));
        return ((IEngine)this).TensorSoftmax(normalized, ax);
    }

    Tensor<T> IEngine.SphericalSoftmaxBackward<T>(
        Tensor<T> gradOutput, Tensor<T> input, Tensor<T> output, int axis)
    {
        using var __gpuOp = EnterGpuOp();
        int ax = axis < 0 ? input.Rank + axis : axis;
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || ax != input.Rank - 1 || !input.IsContiguous || !gradOutput.IsContiguous
            || !output.IsContiguous || !TryGetBackend(out var backend))
            return base.SphericalSoftmaxBackward(gradOutput, input, output, axis);

        int innerSize = input.Shape._dims[ax];
        int outerSize = input.Length / innerSize;
        try
        {
            using var inputBuffer = GetOrAllocateBuffer(backend, input);
            using var gradientBuffer = GetOrAllocateBuffer(backend, gradOutput);
            using var outputBuffer = GetOrAllocateBuffer(backend, output);
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var squaredLease = AllocateTransientScratch(backend, input.Length);
            var squared = squaredLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var sumSquaresLease = AllocateTransientScratch(backend, outerSize);
            var sumSquares = sumSquaresLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var normLease = AllocateTransientScratch(backend, outerSize);
            var norm = normLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var onesLease = AllocateTransientScratch(backend, innerSize);
            var ones = onesLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var expandedNormLease = AllocateTransientScratch(backend, input.Length);
            var expandedNorm = expandedNormLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var normalizedLease = AllocateTransientScratch(backend, input.Length);
            var normalized = normalizedLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var softmaxGradientLease = AllocateTransientScratch(backend, input.Length);
            var softmaxGradient = softmaxGradientLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var productsLease = AllocateTransientScratch(backend, input.Length);
            var products = productsLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var dotLease = AllocateTransientScratch(backend, outerSize);
            var dot = dotLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var expandedDotLease = AllocateTransientScratch(backend, input.Length);
            var expandedDot = expandedDotLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var projectionLease = AllocateTransientScratch(backend, input.Length);
            var projection = projectionLease.Buffer;
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var numeratorLease = AllocateTransientScratch(backend, input.Length);
            var numerator = numeratorLease.Buffer;

            backend.Multiply(inputBuffer.Buffer, inputBuffer.Buffer, squared, input.Length);
            backend.SumAxis(squared, sumSquares, outerSize, innerSize);
            backend.Sqrt(sumSquares, norm, outerSize);
            backend.Fill(ones, 1f, innerSize);
            backend.OuterProduct(norm, ones, expandedNorm, outerSize, innerSize);
            backend.Divide(inputBuffer.Buffer, expandedNorm, normalized, input.Length);
            backend.SoftmaxBackward(
                gradientBuffer.Buffer, outputBuffer.Buffer, softmaxGradient, outerSize, innerSize);
            backend.Multiply(inputBuffer.Buffer, softmaxGradient, products, input.Length);
            backend.SumAxis(products, dot, outerSize, innerSize);
            backend.OuterProduct(dot, ones, expandedDot, outerSize, innerSize);
            // grad_x = (grad_u - u·⟨x, grad_u⟩/‖x‖) / ‖x‖ with u = x/‖x‖: the projection term carries one more 1/‖x‖
            // (dropping it was the CPU kernel's bug too).
            backend.Multiply(normalized, expandedDot, projection, input.Length);
            backend.Divide(projection, expandedNorm, numerator, input.Length);
            backend.Subtract(softmaxGradient, numerator, projection, input.Length);
            return DispatchDeferredGpuOp<T>(backend, input.Length, input.Shape.ToArray(), result =>
                backend.Divide(projection, expandedNorm, result, input.Length));
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.SphericalSoftmaxBackward(gradOutput, input, output, axis);
        }
    }

    // #775: element-wise binary cross-entropy -(t*log(pc) + (1-t)*log(1-pc)), pc = clamp(p, eps, 1-eps).
    // Composes from GPU-resident TensorClamp/Log/Multiply/Add/Negate (1-x via Negate+AddScalar), matching
    // CpuEngine's clamp bounds and term order under Accum(1e-3). Defer to base under tape/GraphMode.
    Tensor<T> IEngine.TensorBinaryCrossEntropy<T>(Tensor<T> predictions, Tensor<T> targets, T epsilon)
    {
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive)
            return base.TensorBinaryCrossEntropy(predictions, targets, epsilon);
        targets = PairedTargets(predictions, targets);
        var numOps = MathHelper.GetNumericOperations<T>();
        var upper = numOps.Subtract(numOps.One, epsilon);
        var pc = TensorClamp(predictions, epsilon, upper);                                 // clamp(p, eps, 1-eps)
        var logP = TensorLog(pc);
        var log1mP = TensorLog(TensorAddScalar(TensorNegate(pc), numOps.One));             // log(1 - pc)
        var oneMinusT = TensorAddScalar(TensorNegate(targets), numOps.One);                // 1 - t
        var loss = TensorAdd(TensorMultiply(targets, logP), TensorMultiply(oneMinusT, log1mP));
        return TensorNegate(loss);
    }

    // The CPU loss pairs predictions and targets element by element in row-major order. The composition below
    // broadcasts instead, so targets [1, 2] against predictions [2, 1] gave a [2, 2] loss (and a compiled replay
    // could not copy it into the recorded [2, 1] output). Viewing the targets in the predictions' shape pairs them
    // as the CPU does.
    private Tensor<T> PairedTargets<T>(Tensor<T> predictions, Tensor<T> targets)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (targets.Length != predictions.Length)
            throw new ArgumentException(
                $"Binary cross-entropy pairs predictions and targets element by element: {predictions.Length} predictions, {targets.Length} targets.",
                nameof(targets));
        return targets._shape.AsSpan().SequenceEqual(predictions._shape)
            ? targets
            : Reshape(targets, (int[])predictions._shape.Clone());
    }

    // #775: BCE gradient d/dp = (1-t)/(1-pc) - t/pc, pc = clamp(p, eps, 1-eps). Element-wise compose
    // from GPU-resident TensorClamp/Divide/Subtract (1-x via Negate+AddScalar), same clamp + term order
    // as CpuEngine. Defer to base under tape/GraphMode.
    Tensor<T> IEngine.TensorBinaryCrossEntropyBackward<T>(Tensor<T> predictions, Tensor<T> targets, T epsilon)
    {
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive)
            return base.TensorBinaryCrossEntropyBackward(predictions, targets, epsilon);
        targets = PairedTargets(predictions, targets);
        var numOps = MathHelper.GetNumericOperations<T>();
        var upper = numOps.Subtract(numOps.One, epsilon);
        var pc = TensorClamp(predictions, epsilon, upper);
        var oneMinusPc = TensorAddScalar(TensorNegate(pc), numOps.One);                    // 1 - pc
        var oneMinusT = TensorAddScalar(TensorNegate(targets), numOps.One);                // 1 - t
        return TensorSubtract(TensorDivide(oneMinusT, oneMinusPc), TensorDivide(targets, pc));
    }

    // #775: GLU backward. GLU(input) = a * sigmoid(b) where a,b are the halves of `input` split along
    // `dim`. So d/da = sigmoid(b)*gradOut and d/db = a*sigmoid(b)*(1-sigmoid(b))*gradOut, concatenated
    // back. Fully on-device: TensorNarrow (split) + TensorSigmoid + elementwise + TensorConcatenate are
    // Single-kernel fused GLU-family backward on all 6 GPU backends when gating the last axis in float32,
    // with on-device decomposed fallback for non-last-axis or non-float, and CPU fallback under tape/GraphMode.
    private bool TryDispatchFusedGluBackward<T>(
        string opName, Tensor<T> gradOutput, Tensor<T> input, int actualDim,
        Action<IGpuBatchExecution, IGpuBuffer, IGpuBuffer, IGpuBuffer, int, int> kernel,
        out Tensor<T>? result)
    {
        result = null;
        if (typeof(T) != typeof(float) || InnerSize(input, actualDim) != 1)
            return false;
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var b) || b is not IGpuBatchExecution batch)
            return false;
        try
        {
            int halfDim = input.Shape._dims[actualDim] / 2;
            int outerSize = 1;
            for (int i = 0; i < actualDim; i++) outerSize *= input.Shape._dims[i];
            int outputLen = outerSize * halfDim * 2;
            var go = UploadTensorRaw(b, gradOutput);
            var gi = UploadTensorRaw(b, input);
            int[] outShape = (int[])input.Shape._dims.Clone();
            result = DispatchDeferredGpuOp<T>(b, outputLen, outShape,
                output => kernel(batch, go, gi, output, outerSize, halfDim));
            return true;
        }
        catch (Exception ex)
        {
            GpuLaunchProbe.OnFallback(opName, ex);
            if (ThrowOnGpuKernelFallback) throw;
            result = null;
            return false;
        }
    }

    internal override bool TryDispatchGpuGLUBackward<T>(Tensor<T> gradOutput, Tensor<T> input, int dim, out Tensor<T>? result)
    {
        int actualDim = dim < 0 ? input.Rank + dim : dim;
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || actualDim < 0 || actualDim >= input.Rank
            || input.Shape._dims[actualDim] % 2 != 0)
        {
            result = null;
            return false;
        }
        if (TryDispatchFusedGluBackward("GLUBackward", gradOutput, input, actualDim,
            static (b, go, gi, output, outer, half) => b.GluBackward(go, gi, output, outer, half), out result))
            return true;
        int half = input.Shape._dims[actualDim] / 2;
        var numOps = MathHelper.GetNumericOperations<T>();
        var a = TensorNarrow(input, actualDim, 0, half);
        var bHalf = TensorNarrow(input, actualDim, half, half);
        var sigB = TensorSigmoid(bHalf);
        var gradA = TensorMultiply(sigB, gradOutput);
        var oneMinusSig = TensorAddScalar(TensorNegate(sigB), numOps.One);
        var gradB = TensorMultiply(TensorMultiply(TensorMultiply(a, sigB), oneMinusSig), gradOutput);
        result = TensorConcatenate(new[] { gradA, gradB }, actualDim);
        return true;
    }

    Tensor<T> IEngine.GLUBackward<T>(Tensor<T> gradOutput, Tensor<T> input, int dim)
        => GLUBackward(gradOutput, input, dim);

    internal override bool TryDispatchGpuSwiGLUBackward<T>(Tensor<T> gradOutput, Tensor<T> input, int dim, out Tensor<T>? result)
    {
        int actualDim = dim < 0 ? input.Rank + dim : dim;
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || actualDim < 0 || actualDim >= input.Rank
            || input.Shape._dims[actualDim] % 2 != 0)
        {
            result = null;
            return false;
        }
        if (TryDispatchFusedGluBackward("SwiGLUBackward", gradOutput, input, actualDim,
            static (b, go, gi, output, outer, half) => b.SwiGluBackward(go, gi, output, outer, half), out result))
            return true;
        int half = input.Shape._dims[actualDim] / 2;
        var numOps = MathHelper.GetNumericOperations<T>();
        var a = TensorNarrow(input, actualDim, 0, half);
        var bHalf = TensorNarrow(input, actualDim, half, half);
        var sigB = TensorSigmoid(bHalf);
        var swishB = TensorMultiply(bHalf, sigB);
        var oneMinusSig = TensorAddScalar(TensorNegate(sigB), numOps.One);
        var swishDeriv = TensorAdd(sigB, TensorMultiply(swishB, oneMinusSig));
        var gradA = TensorMultiply(swishB, gradOutput);
        var gradB = TensorMultiply(TensorMultiply(a, swishDeriv), gradOutput);
        result = TensorConcatenate(new[] { gradA, gradB }, actualDim);
        return true;
    }

    Tensor<T> IEngine.SwiGLUBackward<T>(Tensor<T> gradOutput, Tensor<T> input, int dim)
        => SwiGLUBackward(gradOutput, input, dim);

    internal override bool TryDispatchGpuReGLUBackward<T>(Tensor<T> gradOutput, Tensor<T> input, int dim, out Tensor<T>? result)
    {
        int actualDim = dim < 0 ? input.Rank + dim : dim;
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || actualDim < 0 || actualDim >= input.Rank
            || input.Shape._dims[actualDim] % 2 != 0)
        {
            result = null;
            return false;
        }
        if (TryDispatchFusedGluBackward("ReGLUBackward", gradOutput, input, actualDim,
            static (b, go, gi, output, outer, half) => b.ReGluBackward(go, gi, output, outer, half), out result))
            return true;
        int half = input.Shape._dims[actualDim] / 2;
        var a = TensorNarrow(input, actualDim, 0, half);
        var bHalf = TensorNarrow(input, actualDim, half, half);
        var gradA = ReluBackward(TensorMultiply(bHalf, gradOutput), bHalf);
        var gradB = ReluBackward(TensorMultiply(a, gradOutput), bHalf);
        result = TensorConcatenate(new[] { gradA, gradB }, actualDim);
        return true;
    }

    Tensor<T> IEngine.ReGLUBackward<T>(Tensor<T> gradOutput, Tensor<T> input, int dim)
        => ReGLUBackward(gradOutput, input, dim);

    internal override bool TryDispatchGpuGeGLUBackward<T>(Tensor<T> gradOutput, Tensor<T> input, int dim, out Tensor<T>? result)
    {
        int actualDim = dim < 0 ? input.Rank + dim : dim;
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || actualDim < 0 || actualDim >= input.Rank
            || input.Shape._dims[actualDim] % 2 != 0)
        {
            result = null;
            return false;
        }
        if (TryDispatchFusedGluBackward("GeGLUBackward", gradOutput, input, actualDim,
            static (b, go, gi, output, outer, half) => b.GeGluBackward(go, gi, output, outer, half), out result))
            return true;
        int half = input.Shape._dims[actualDim] / 2;
        var a = TensorNarrow(input, actualDim, 0, half);
        var bHalf = TensorNarrow(input, actualDim, half, half);
        var gradA = TensorMultiply(GELU(bHalf), gradOutput);
        var gradB = GeluBackward(TensorMultiply(a, gradOutput), bHalf);
        result = TensorConcatenate(new[] { gradA, gradB }, actualDim);
        return true;
    }

    Tensor<T> IEngine.GeGLUBackward<T>(Tensor<T> gradOutput, Tensor<T> input, int dim)
        => GeGLUBackward(gradOutput, input, dim);

    // #775: Gumbel-softmax composed from resident primitives. Keeping this out of the backend-specific
    // fused kernel also gives every backend the same Philox/uniform -> transform -> softmax contract.
    Tensor<T> IEngine.GumbelSoftmax<T>(Tensor<T> input, double temperature, bool hard, int axis)
    {
        using var __gpuOp = EnterGpuOp();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (temperature <= 0 || double.IsNaN(temperature) || double.IsInfinity(temperature))
            throw new ArgumentOutOfRangeException(nameof(temperature), temperature,
                "Temperature must be a positive finite number.");
        int normalizedAxis = axis < 0 ? input.Rank + axis : axis;
        if (normalizedAxis < 0 || normalizedAxis >= input.Rank)
            throw new ArgumentOutOfRangeException(nameof(axis));
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive
            || !TryGetBackend(out var backend))
            return base.GumbelSoftmax(input, temperature, hard, axis);

        Tensor<T> softResult;
        Tensor<T> result;
        using (new NoGradScope<T>())
        {
            var numOps = MathHelper.GetNumericOperations<T>();
            int innerSize = input.Shape._dims[normalizedAxis];
            bool contiguousLastAxis = normalizedAxis == input.Rank - 1 && input.IsContiguous;
            if (contiguousLastAxis && backend is IGpuBatchExecution batchBackend)
            {
                int outerSize = input.Length / innerSize;
                using var inputBuffer = GetOrAllocateBuffer(backend, input);
                ulong seed = (ulong)System.Threading.Interlocked.Increment(ref _gpuRngSeed);
                softResult = DispatchDeferredGpuOp<T>(
                    backend,
                    input.Length,
                    input.Shape.ToArray(),
                    output => batchBackend.GumbelSoftmax(
                        inputBuffer.Buffer, output, outerSize, innerSize,
                        Convert.ToSingle(temperature), seed));
            }
            else
            {
                var uniform = ((IEngine)this).TensorRandomUniform<T>(input.Shape.ToArray());
                var clamped = TensorClamp(uniform, numOps.FromDouble(1e-10), numOps.FromDouble(1.0 - 1e-10));
                var gumbel = TensorNegate(TensorLog(TensorNegate(TensorLog(clamped))));
                var perturbed = TensorDivideScalar(TensorAdd(input, gumbel), numOps.FromDouble(temperature));
                softResult = ((IEngine)this).TensorSoftmax(perturbed, normalizedAxis);
            }

            if (!hard)
            {
                result = softResult;
            }
            else
            {
                var maximum = ReduceAxisGpu(softResult, new[] { normalizedAxis }, keepDims: true,
                    backend, ReduceOperation.Max);
                var expandedMaximum = TensorBroadcastTo(maximum, input.Shape.ToArray());
                using var softBuffer = GetOrAllocateBuffer(backend, softResult);
                using var maximumBuffer = GetOrAllocateBuffer(backend, expandedMaximum);
                result = DispatchDeferredGpuOp<T>(backend, input.Length, input.Shape.ToArray(),
                    output => backend.Equal(softBuffer.Buffer, maximumBuffer.Buffer, output, input.Length));
            }
        }

        if (hard)
            DifferentiableOps.RecordUnary("GumbelSoftmax", result, input,
                BackwardFunctions<T>.GumbelSoftmaxStraightThroughBackward,
                new object[] { temperature, normalizedAxis, softResult });
        else
            DifferentiableOps.RecordUnary("GumbelSoftmax", result, input,
                BackwardFunctions<T>.GumbelSoftmaxBackward,
                new object[] { temperature, normalizedAxis });
        return result;
    }

    Tensor<T> IEngine.TensorCategoricalSample<T>(
        Tensor<T> probabilities,
        int axis,
        int? seed)
    {
        using var __gpuOp = EnterGpuOp();
        if (probabilities is null) throw new ArgumentNullException(nameof(probabilities));
        int normalizedAxis = axis < 0 ? probabilities.Rank + axis : axis;
        if (normalizedAxis < 0 || normalizedAxis >= probabilities.Rank)
            throw new ArgumentOutOfRangeException(nameof(axis));
        if (typeof(T) != typeof(float) || Compilation.GraphMode.IsActive ||
            normalizedAxis != probabilities.Rank - 1 || !probabilities.IsContiguous ||
            !TryGetBackend(out var backend))
            return base.TensorCategoricalSample(probabilities, axis, seed);

        int classes = probabilities.Shape[normalizedAxis];
        int rows = probabilities.Length / classes;
        ulong deviceSeed = seed.HasValue
            ? unchecked((ulong)(uint)seed.Value)
            : (ulong)System.Threading.Interlocked.Increment(ref _gpuRngSeed);

        if (backend is ICategoricalSamplingBackend categorical &&
            categorical.CanCategoricalSample(rows, classes))
        {
            using var probabilityBuffer = GetOrAllocateBuffer(backend, probabilities);
            return DispatchDeferredGpuOp<T>(
                backend,
                probabilities.Length,
                probabilities.Shape.ToArray(),
                output =>
                {
                    if (!categorical.TryCategoricalSample(
                            probabilityBuffer.Buffer, output, rows, classes, deviceSeed))
                        throw new NotSupportedException(
                            "The current backend does not admit this categorical PTX specialization.");
                });
        }

        // The direct-PTX rollout is disabled by default. Preserve a resident CUDA/Vulkan
        // fallback by applying the Gumbel-max identity:
        // argmax(log(probability) + Gumbel(0, 1)) is an exact categorical draw.
        // This keeps the operation on device and honors the public seed without creating
        // a global CDF; the fallback needs only a compact one-index-per-row scratch buffer.
        var seededGumbelBackend = backend as ISeededGumbelSoftmaxBackend;
        var batchBackend = backend as IGpuBatchExecution;
        if (seededGumbelBackend is null && batchBackend is null)
            return base.TensorCategoricalSample(probabilities, axis, seed);
        using (new NoGradScope<T>())
        {
            using var logProbabilities = TensorLog(probabilities);
            using var logBuffer = GetOrAllocateBuffer(backend, logProbabilities);
            using var softSample = DispatchDeferredGpuOp<T>(
                backend,
                probabilities.Length,
                probabilities.Shape.ToArray(),
                output =>
                {
                    if (seededGumbelBackend is not null)
                        seededGumbelBackend.GumbelSoftmax(
                            logBuffer.Buffer, output, rows, classes, 1f, deviceSeed);
                    else
                        batchBackend!.GumbelSoftmax(
                            logBuffer.Buffer, output, rows, classes, 1f, deviceSeed);
                });
            using var softBuffer = GetOrAllocateBuffer(backend, softSample);
            // Transient scratch: shared by the step's actions, so a CUDA-graph capture allocates nothing (AiDotNet#1804).
            using var selectedIndicesLease = AllocateTransientScratch(backend, rows);
            var selectedIndices = selectedIndicesLease.Buffer;
            backend.ArgMaxAxis(softBuffer.Buffer, selectedIndices, rows, classes);
            return DispatchDeferredGpuOp<T>(
                backend,
                probabilities.Length,
                probabilities.Shape.ToArray(),
                output => backend.OneHotKernel(selectedIndices, output, rows, classes));
        }
    }

    // #775: Gumbel-softmax backward = softmax backward scaled by 1/temperature (the gradient flows
    // through the softmax, divided by the temperature). Reuse the GPU-resident SoftmaxBackward (via the
    // interface so the override is hit) then TensorMultiplyScalar. Defer to base under tape/GraphMode.
    Tensor<T> IEngine.GumbelSoftmaxBackward<T>(Tensor<T> gradOutput, Tensor<T> output, double temperature, int axis)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || temperature <= 0)
            return base.GumbelSoftmaxBackward(gradOutput, output, temperature, axis);
        int normalizedAxis = axis < 0 ? output.Rank + axis : axis;
        if (typeof(T) == typeof(float) && normalizedAxis >= 0 &&
            normalizedAxis == output.Rank - 1 &&
            output.IsContiguous && gradOutput.IsContiguous &&
            TryGetBackend(out var backend) && backend is IGumbelSoftmaxBackwardBackend gumbelBackward)
        {
            int classes = output.Shape[normalizedAxis];
            int rows = output.Length / classes;
            if (gumbelBackward.CanGumbelSoftmaxBackward(rows, classes))
            {
                using var gradOutputBuffer = GetOrAllocateBuffer(backend, gradOutput);
                using var outputBuffer = GetOrAllocateBuffer(backend, output);
                return DispatchDeferredGpuOp<T>(
                    backend,
                    output.Length,
                    output.Shape.ToArray(),
                    gradInput =>
                    {
                        if (!gumbelBackward.TryGumbelSoftmaxBackward(
                                gradOutputBuffer.Buffer, outputBuffer.Buffer, gradInput,
                                rows, classes, Convert.ToSingle(temperature)))
                            throw new NotSupportedException(
                                "The admitted Gumbel-softmax backward PTX specialization rejected dispatch.");
                    });
            }
        }
        var numOps = MathHelper.GetNumericOperations<T>();
        var softmaxGrad = ((IEngine)this).SoftmaxBackward(gradOutput, output, axis);
        return TensorMultiplyScalar(softmaxGrad, numOps.FromDouble(1.0 / temperature));
    }

    // #775: complex conjugate of an interleaved [.., re, im, re, im, ...] tensor negates every imaginary
    // (odd) element. When the last axis is even the pairs live within it, so split it into (pairs, 2),
    // negate the imaginary column, and re-interleave — all exact, GPU-resident data moves + TensorNegate.
    // Odd last-axis (pairs straddle rows) and tape/GraphMode defer to base.
    Tensor<T> IEngine.TensorComplexConjugate<T>(Tensor<T> a)
    {
        int rank = a.Rank;
        int lastDim = rank > 0 ? a.Shape._dims[rank - 1] : 0;
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || rank == 0 || lastDim % 2 != 0)
            return base.TensorComplexConjugate(a);
        var pairShape = new int[rank + 1];
        for (int i = 0; i < rank - 1; i++) pairShape[i] = a.Shape._dims[i];
        pairShape[rank - 1] = lastDim / 2;
        pairShape[rank] = 2;
        var reshaped = (a.IsContiguous ? a : a.Contiguous()).Reshape(pairShape);
        var re = TensorNarrow(reshaped, rank, 0, 1);                 // real column
        var im = TensorNarrow(reshaped, rank, 1, 1);                 // imaginary column
        var conj = TensorConcatenate(new[] { re, TensorNegate(im) }, rank);
        return conj.Reshape(a.Shape._dims);
    }

    // #775: complex magnitude sqrt(re^2 + im^2) per interleaved pair. Same even-last-axis de-interleave
    // (split into (pairs, 2), square + add the two columns, sqrt), then flatten to the CpuEngine's 1-D
    // [pairs] output. Fully GPU-resident (Narrow/Multiply/Add/Sqrt). Defers to base otherwise.
    Tensor<T> IEngine.TensorComplexMagnitude<T>(Tensor<T> a)
    {
        int rank = a.Rank;
        int lastDim = rank > 0 ? a.Shape._dims[rank - 1] : 0;
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || rank == 0 || lastDim % 2 != 0)
            return base.TensorComplexMagnitude(a);
        var pairShape = new int[rank + 1];
        for (int i = 0; i < rank - 1; i++) pairShape[i] = a.Shape._dims[i];
        pairShape[rank - 1] = lastDim / 2;
        pairShape[rank] = 2;
        var reshaped = (a.IsContiguous ? a : a.Contiguous()).Reshape(pairShape);
        var re = TensorNarrow(reshaped, rank, 0, 1);
        var im = TensorNarrow(reshaped, rank, 1, 1);
        var mag = TensorSqrt(TensorAdd(TensorMultiply(re, re), TensorMultiply(im, im)));
        return mag.Reshape(new[] { a.Length / 2 });   // CpuEngine returns a flat [pairs] vector
    }

    // #775: complex multiply (aRe+aIm i)(bRe+bIm i) = (aRe*bRe - aIm*bIm) + (aRe*bIm + aIm*bRe) i, both
    // operands interleaved. De-interleave the even last axis of each (metadata reshape + TensorNarrow),
    // form the real/imag results with GPU-resident Multiply/Subtract/Add in CpuEngine's order, then
    // re-interleave. Defers to base on odd last-axis / length-mismatch / tape / GraphMode.
    Tensor<T> IEngine.TensorComplexMultiply<T>(Tensor<T> a, Tensor<T> b)
    {
        int rank = a.Rank;
        int lastDim = rank > 0 ? a.Shape._dims[rank - 1] : 0;
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || rank == 0 || lastDim % 2 != 0 || a.Length != b.Length)
            return base.TensorComplexMultiply(a, b);
        var pairShape = new int[rank + 1];
        for (int i = 0; i < rank - 1; i++) pairShape[i] = a.Shape._dims[i];
        pairShape[rank - 1] = lastDim / 2;
        pairShape[rank] = 2;
        var ra = (a.IsContiguous ? a : a.Contiguous()).Reshape(pairShape);
        var rb = (b.IsContiguous ? b : b.Contiguous()).Reshape(pairShape);
        var aRe = TensorNarrow(ra, rank, 0, 1); var aIm = TensorNarrow(ra, rank, 1, 1);
        var bRe = TensorNarrow(rb, rank, 0, 1); var bIm = TensorNarrow(rb, rank, 1, 1);
        var outRe = TensorSubtract(TensorMultiply(aRe, bRe), TensorMultiply(aIm, bIm));
        var outIm = TensorAdd(TensorMultiply(aRe, bIm), TensorMultiply(aIm, bRe));
        return TensorConcatenate(new[] { outRe, outIm }, rank).Reshape(a.Shape._dims);
    }

    // #775: fused linear backward for the no-activation case. With FusedActivationType.None the activation
    // gradient is a passthrough (gradActivation = gradOutput), so gradInput = gradOut @ Wᵀ, gradWeights =
    // inputᵀ @ gradOut, gradBias = sum over batch — all GPU-resident (TensorMatMul/TensorTranspose/ReduceSum),
    // matching CpuEngine's steps. Fused activations and non-2D defer to base (which runs its activation-backward).
    Tensor<T> IEngine.FusedLinearBackward<T>(Tensor<T> gradOutput, Tensor<T> input, Tensor<T> weights,
        Tensor<T> preActivation, FusedActivationType activation, out Tensor<T> gradWeights, out Tensor<T>? gradBias)
    {
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || activation != FusedActivationType.None
            || gradOutput.Rank != 2)
            return base.FusedLinearBackward(gradOutput, input, weights, preActivation, activation, out gradWeights, out gradBias);
        gradBias = ReduceSum(gradOutput, new[] { 0 }, false);                       // sum over batch
        gradWeights = TensorMatMul(TensorTranspose(input), gradOutput);            // inputᵀ @ gradOut
        return TensorMatMul(gradOutput, TensorTranspose(weights));                 // gradOut @ Wᵀ
    }

    /// <inheritdoc/>
    public override Tensor<T> MaxPool3DWithTensorIndices<T>(
        Tensor<T> input, int[] poolSize, int[] stride, out Tensor<int> maxIndices)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousOutput);

        if (Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || input.Rank != 5 || poolSize is not { Length: 3 } || stride is not { Length: 3 }
            || !TryGetBackend(out var backend))
            return base.MaxPool3DWithTensorIndices(input, poolSize, stride, out maxIndices);

        try
        {
            int batch = input.Shape._dims[0], channels = input.Shape._dims[1];
            int inD = input.Shape._dims[2], inH = input.Shape._dims[3], inW = input.Shape._dims[4];
            int kD = poolSize[0], kH = poolSize[1], kW = poolSize[2];
            int sD = stride[0], sH = stride[1], sW = stride[2];
            if (sD <= 0 || sH <= 0 || sW <= 0)
                return base.MaxPool3DWithTensorIndices(input, poolSize, stride, out maxIndices);
            int outD = (inD - kD) / sD + 1;
            int outH = (inH - kH) / sH + 1;
            int outW = (inW - kW) / sW + 1;
            if (outD <= 0 || outH <= 0 || outW <= 0)
                return base.MaxPool3DWithTensorIndices(input, poolSize, stride, out maxIndices);

            int outLen = checked(batch * channels * outD * outH * outW);
            using var inBuf = GetOrAllocateBuffer(backend, input);
            using var outBuf = AllocateOutputBuffer(backend, outLen);
            using var idxBuf = AllocateOutputBuffer(backend, outLen);
            backend.MaxPool3D(inBuf.Buffer, outBuf.Buffer, idxBuf.Buffer, batch, channels,
                inD, inH, inW, outD, outH, outW, kD, kH, kW, sD, sH, sW);

            var outputShape = new[] { batch, channels, outD, outH, outW };
            var result = DeferTensorResult<T>(backend, outBuf.Buffer, outLen, outputShape);
            outBuf.RelinquishOwnership();
            maxIndices = Tensor<int>.FromGpuBuffer(
                backend, idxBuf.Buffer, outputShape, Gpu.GpuTensorRole.Intermediate,
                ownsBuffer: true, bufferContainsRawInt32: true);
            idxBuf.RelinquishOwnership();

            BindTapeIfRecording<T>();
            Autodiff.DifferentiableOps.RecordUnary("MaxPool3DWithIndices", result, input,
                Autodiff.BackwardFunctions<T>.MaxPool3DTensorIndicesBackward,
                new object[] { maxIndices, poolSize, stride });
            return result;
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.MaxPool3DWithTensorIndices(input, poolSize, stride, out maxIndices);
        }
    }

    /// <inheritdoc/>
    public override Tensor<T> MaxPool3DBackwardWithTensorIndices<T>(
        Tensor<T> gradOutput, Tensor<int> maxIndices, int[] inputShape, int[] poolSize, int[] stride)
    {
        using var __gpuOp = EnterGpuOp();
        if (Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || inputShape is not { Length: 5 } || maxIndices.Length != gradOutput.Length
            || !TryGetBackend(out var backend))
            return base.MaxPool3DBackwardWithTensorIndices(
                gradOutput, maxIndices, inputShape, poolSize, stride);

        try
        {
            int batch = inputShape[0], channels = inputShape[1];
            int depth = inputShape[2], height = inputShape[3], width = inputShape[4];
            int outD = gradOutput.Shape._dims[2];
            int outH = gradOutput.Shape._dims[3];
            int outW = gradOutput.Shape._dims[4];
            int inLen = checked(batch * channels * depth * height * width);
            using var gradOutBuf = GetOrAllocateBuffer(backend, gradOutput);
            using var idxBuf = GetOrAllocateInt32IndexBuffer(backend, maxIndices);
            using var gradInBuf = AllocateFullyWrittenOutputBuffer(backend, inLen);
            backend.Fill(gradInBuf.Buffer, 0f, inLen);
            backend.MaxPool3DBackward(gradOutBuf.Buffer, idxBuf.Buffer, gradInBuf.Buffer,
                batch, channels, depth, height, width, outD, outH, outW);
            var result = DeferTensorResult<T>(
                backend, gradInBuf.Buffer, inLen, (int[])inputShape.Clone());
            gradInBuf.RelinquishOwnership();
            return result;
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.MaxPool3DBackwardWithTensorIndices(
                gradOutput, maxIndices, inputShape, poolSize, stride);
        }
    }

    // #775: MaxPool3D backward on the existing maxpool3d_backward kernel. The kernel scatters each output
    // gradient into gradInput at a precomputed FLAT input index; the engine gets a 6D maxIndices[b,c,od,oh,
    // ow,{0,1,2}] = the (d,h,w) of the max, so flatten it to that per-output flat index (host, small) then
    // scatter on-device. gradInput is zeroed first (scatter-add). Non-float / tape / GraphMode defer to base.
    Tensor<T> IEngine.MaxPool3DBackward<T>(Tensor<T> gradOutput, int[,,,,,] maxIndices,
        int[] inputShape, int[] poolSize, int[] stride)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || inputShape is not { Length: 5 } || !TryGetBackend(out var backend))
            return base.MaxPool3DBackward(gradOutput, maxIndices, inputShape, poolSize, stride);
        try
        {
            int batch = inputShape[0], channels = inputShape[1], depth = inputShape[2], height = inputShape[3], width = inputShape[4];
            int outD = maxIndices.GetLength(2), outH = maxIndices.GetLength(3), outW = maxIndices.GetLength(4);
            int outLen = batch * channels * outD * outH * outW;
            int inLen = batch * channels * depth * height * width;
            var flat = new int[outLen];
            int p = 0;
            for (int b = 0; b < batch; b++)
                for (int c = 0; c < channels; c++)
                    for (int od = 0; od < outD; od++)
                        for (int oh = 0; oh < outH; oh++)
                            for (int ow = 0; ow < outW; ow++)
                            {
                                int id = maxIndices[b, c, od, oh, ow, 0];
                                int ih = maxIndices[b, c, od, oh, ow, 1];
                                int iw = maxIndices[b, c, od, oh, ow, 2];
                                // maxpool3d_backward decodes indices[] as a SPATIAL-only flat index
                                // (id*inH*inW + ih*inW + iw) and adds the b,c offset itself.
                                flat[p++] = (id * height + ih) * width + iw;
                            }
            using var gradOutBuf = GetOrAllocateBuffer(backend, gradOutput);
            using var idxBuf = new OwnedBuffer(backend.AllocateIntBuffer(flat), ownsBuffer: true);
            var gradInBuf = AllocateFullyWrittenOutputBuffer(backend, inLen);
            try
            {
                backend.Fill(gradInBuf.Buffer, 0f, inLen);
                backend.MaxPool3DBackward(gradOutBuf.Buffer, idxBuf.Buffer, gradInBuf.Buffer,
                    batch, channels, depth, height, width, outD, outH, outW);
                var result = DeferTensorResult<T>(backend, gradInBuf.Buffer, inLen, (int[])inputShape.Clone());
                gradInBuf.RelinquishOwnership();
                return result;
            }
            catch { gradInBuf.Dispose(); throw; }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("MaxPool3DBackwardWithTensorIndices", capabilityGap); return base.MaxPool3DBackward(gradOutput, maxIndices, inputShape, poolSize, stride); }
    }

    // #775: MaxPool3D with indices. backend.MaxPool3D writes the SPATIAL flat argmax (id*inH*inW+ih*inW+iw)
    // into the indices buffer; download it (int reinterpreted from the float buffer) and decode into the
    // 6D maxIndices[b,c,od,oh,ow,{id,ih,iw}] the CpuEngine/MaxPool3DBackward contract expects. No padding.
    Tensor<T> IEngine.MaxPool3DWithIndices<T>(Tensor<T> input, int[] poolSize, int[] stride, out int[,,,,,] maxIndices)
    {
        using var __gpuOp = EnterGpuOp();
        // No tape bail: the node is recorded below so the GPU kernel survives training. Matches
        // CpuEngine.MaxPool3DWithIndices — same (input, poolSize, stride, out maxIndices) overload,
        // RecordUnary over input, MaxPool3DBackward, saved { maxIndices, poolSize, stride }.
        //
        // WHY THIS IS SAFE WHERE Scatter WAS NOT: Scatter's gradient mask came from EXTERNALLY supplied
        // indices and the reused CPU recording failed to reproduce it against the GPU result. Here
        // maxIndices is produced by THIS forward (decoded from the kernel's own idxBuf below), so the
        // recorded backward routes gradient to exactly the positions this forward selected — it cannot
        // disagree with itself. Residual risks are the index decode (spatial / hw) and CPU-vs-GPU tie
        // breaking on equal pooled values; the gradient test uses continuous random input so ties do not
        // occur, and a decode error would show as a gross mismatch.
        if (Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || input.Rank != 5 || poolSize is not { Length: 3 } || stride is not { Length: 3 } || !TryGetBackend(out var backend))
            return base.MaxPool3DWithIndices(input, poolSize, stride, out maxIndices);
        try
        {
            int batch = input.Shape._dims[0], channels = input.Shape._dims[1];
            int inD = input.Shape._dims[2], inH = input.Shape._dims[3], inW = input.Shape._dims[4];
            int kD = poolSize[0], kH = poolSize[1], kW = poolSize[2];
            int sD = stride[0], sH = stride[1], sW = stride[2];
            if (sD <= 0 || sH <= 0 || sW <= 0) return base.MaxPool3DWithIndices(input, poolSize, stride, out maxIndices);
            int outD = (inD - kD) / sD + 1, outH = (inH - kH) / sH + 1, outW = (inW - kW) / sW + 1;
            if (outD <= 0 || outH <= 0 || outW <= 0) return base.MaxPool3DWithIndices(input, poolSize, stride, out maxIndices);
            int outLen = batch * channels * outD * outH * outW;
            using var inBuf = GetOrAllocateBuffer(backend, input);
            var outBuf = AllocateOutputBuffer(backend, outLen);
            var idxBuf = AllocateOutputBuffer(backend, outLen);
            try
            {
                backend.MaxPool3D(inBuf.Buffer, outBuf.Buffer, idxBuf.Buffer, batch, channels,
                    inD, inH, inW, outD, outH, outW, kD, kH, kW, sD, sH, sW);
                float[] idxRaw = backend.DownloadBuffer(idxBuf.Buffer);
                int hw = inH * inW;
                maxIndices = new int[batch, channels, outD, outH, outW, 3];
                int p = 0;
                for (int b = 0; b < batch; b++)
                    for (int c = 0; c < channels; c++)
                        for (int od = 0; od < outD; od++)
                            for (int oh = 0; oh < outH; oh++)
                                for (int ow = 0; ow < outW; ow++)
                                {
                                    // net471-safe bit reinterpret (no BitConverter.SingleToInt32Bits pre-net-core).
                                    int spatial = System.BitConverter.ToInt32(System.BitConverter.GetBytes(idxRaw[p++]), 0);
                                    int id = spatial / hw, rem = spatial % hw;
                                    maxIndices[b, c, od, oh, ow, 0] = id;
                                    maxIndices[b, c, od, oh, ow, 1] = rem / inW;
                                    maxIndices[b, c, od, oh, ow, 2] = rem % inW;
                                }
                var result = DeferTensorResult<T>(backend, outBuf.Buffer, outLen,
                    new[] { batch, channels, outD, outH, outW });
                outBuf.RelinquishOwnership();
                DifferentiableOps.RecordUnary("MaxPool3DWithIndices", result, input,
                    BackwardFunctions<T>.MaxPool3DBackward, new object[] { maxIndices, poolSize, stride });
                return result;
            }
            finally { idxBuf.Dispose(); }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("MaxPool3DWithIndices", capabilityGap); return base.MaxPool3DWithIndices(input, poolSize, stride, out maxIndices); }
    }

    // #775: AvgPool3D (NCDHW, no-padding). Scalar overload routes to the int[] one through the interface
    // (a direct this.AvgPool3D call would bypass the explicit impl). Padded / non-float / wrong-rank /
    // tape / GraphMode defer to base.
    Tensor<T> IEngine.AvgPool3D<T>(Tensor<T> input, int poolSize, int stride, int padding)
    {
        if (stride == 0) stride = poolSize;
        return ((IEngine)this).AvgPool3D(input, new[] { poolSize, poolSize, poolSize },
            new[] { stride, stride, stride }, new[] { padding, padding, padding });
    }

    Tensor<T> IEngine.AvgPool3D<T>(Tensor<T> input, int[] poolSize, int[] stride, int[] padding)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || input.Rank != 5 || poolSize is not { Length: 3 } || stride is not { Length: 3 }
            || padding is not { Length: 3 } || padding[0] != 0 || padding[1] != 0 || padding[2] != 0
            || !TryGetBackend(out var backend) || backend is not IPool3DKernels gpu)
            return base.AvgPool3D(input, poolSize, stride, padding);
        try
        {
            int batch = input.Shape._dims[0], channels = input.Shape._dims[1];
            int inD = input.Shape._dims[2], inH = input.Shape._dims[3], inW = input.Shape._dims[4];
            int kD = poolSize[0], kH = poolSize[1], kW = poolSize[2];
            int sD = stride[0], sH = stride[1], sW = stride[2];
            if (sD <= 0 || sH <= 0 || sW <= 0) return base.AvgPool3D(input, poolSize, stride, padding);
            int outD = (inD - kD) / sD + 1, outH = (inH - kH) / sH + 1, outW = (inW - kW) / sW + 1;
            if (outD <= 0 || outH <= 0 || outW <= 0) return base.AvgPool3D(input, poolSize, stride, padding);
            int outLen = batch * channels * outD * outH * outW;
            using var inBuf = GetOrAllocateBuffer(backend, input);
            var outBuf = AllocateOutputBuffer(backend, outLen);
            try
            {
                // No padding, so every window is full -> countIncludePad is irrelevant; pass 1.
                gpu.AvgPool3D(inBuf.Buffer, outBuf.Buffer, batch, channels, inD, inH, inW,
                    outD, outH, outW, kD, kH, kW, sD, sH, sW, countIncludePad: 1);
                var arr = FinishGpuOp<T>(backend, outBuf, outLen);
                return new Tensor<T>(arr, new[] { batch, channels, outD, outH, outW });
            }
            catch { outBuf.Dispose(); throw; }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("AvgPool3D", capabilityGap); return base.AvgPool3D(input, poolSize, stride, padding); }
    }

    // #775: AvgPool3D backward (NCDHW, no-padding). The avgpool3d_backward kernel parallelizes over input
    // elements and WRITES each gradInput cell (gather, not scatter) so no pre-zeroing. Defer padded /
    // non-float / wrong-rank / tape / GraphMode to base.
    Tensor<T> IEngine.AvgPool3DBackward<T>(Tensor<T> gradOutput, int[] inputShape, int[] poolSize, int[] stride, int[] padding)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || inputShape is not { Length: 5 } || poolSize is not { Length: 3 } || stride is not { Length: 3 }
            || padding is not { Length: 3 } || padding[0] != 0 || padding[1] != 0 || padding[2] != 0
            || gradOutput.Rank != 5 || !TryGetBackend(out var backend) || backend is not IPool3DKernels gpu)
            return base.AvgPool3DBackward(gradOutput, inputShape, poolSize, stride, padding);
        try
        {
            int batch = inputShape[0], channels = inputShape[1], inD = inputShape[2], inH = inputShape[3], inW = inputShape[4];
            int outD = gradOutput.Shape._dims[2], outH = gradOutput.Shape._dims[3], outW = gradOutput.Shape._dims[4];
            int kD = poolSize[0], kH = poolSize[1], kW = poolSize[2];
            int sD = stride[0], sH = stride[1], sW = stride[2];
            int inLen = batch * channels * inD * inH * inW;
            using var gradOutBuf = GetOrAllocateBuffer(backend, gradOutput);
            var gradInBuf = AllocateOutputBuffer(backend, inLen);
            try
            {
                gpu.AvgPool3DBackward(gradOutBuf.Buffer, gradInBuf.Buffer, batch, channels, inD, inH, inW,
                    outD, outH, outW, kD, kH, kW, sD, sH, sW, countIncludePad: 1);
                var arr = FinishGpuOp<T>(backend, gradInBuf, inLen);
                return new Tensor<T>(arr, (int[])inputShape.Clone());
            }
            catch { gradInBuf.Dispose(); throw; }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("AvgPool3DBackward", capabilityGap); return base.AvgPool3DBackward(gradOutput, inputShape, poolSize, stride, padding); }
    }

    // #775: ConvTranspose2D backward w.r.t. input. Backend kernel gathers per gradInput element (1D over
    // input, no zeroing). inputShape=[N,inC,inH,inW]; gradOutput=[N,outC,outH,outW]; kernel=[inC,outC,kH,kW].
    // The output padding is the gradient's extent past (in - 1) * s - 2p + k, recovered and checked by
    // ConvBackwardShapeGuard. Non-float / wrong-rank / tape / GraphMode -> base.
    Tensor<T> IEngine.ConvTranspose2DBackwardInput<T>(Tensor<T> gradOutput, Tensor<T> kernel, int[] inputShape, int[] stride, int[] padding)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || inputShape is not { Length: 4 } || gradOutput.Rank != 4 || kernel.Rank != 4
            || stride is not { Length: 2 } || padding is not { Length: 2 } || !TryGetBackend(out var backend))
            return base.ConvTranspose2DBackwardInput(gradOutput, kernel, inputShape, stride, padding);
        try
        {
            int batch = inputShape[0], inChannels = inputShape[1], inH = inputShape[2], inW = inputShape[3];
            int outChannels = gradOutput.Shape._dims[1], outH = gradOutput.Shape._dims[2], outW = gradOutput.Shape._dims[3];
            int kH = kernel.Shape._dims[2], kW = kernel.Shape._dims[3];
            int inLen = batch * inChannels * inH * inW;
            var outputPadding = ConvBackwardShapeGuard.TransposedOutputPadding(nameof(IEngine.ConvTranspose2DBackwardInput),
                gradOutput._shape, inputShape, kernel._shape, stride, padding, 2);
            using var gradOutBuf = GetOrAllocateBuffer(backend, gradOutput);
            using var kBuf = GetOrAllocateBuffer(backend, kernel);
            var gradInBuf = AllocateOutputBuffer(backend, inLen);
            try
            {
                // Under FP16/BF16 autocast the data gradient runs in that precision and writes its whole output.
                if (TryAutocastConvTranspose2DBackwardInput(backend, gradOutBuf.Buffer, kBuf.Buffer, gradInBuf.Buffer,
                        batch, inChannels, inH, inW, outChannels, outH, outW, kH, kW, stride[0], stride[1], padding[0],
                        padding[1]))
                    return new Tensor<T>(FinishGpuOp<T>(backend, gradInBuf, inLen), (int[])inputShape.Clone());
                backend.ConvTranspose2DBackwardInput(gradOutBuf.Buffer, kBuf.Buffer, gradInBuf.Buffer,
                    batch, inChannels, inH, inW, outChannels, outH, outW, kH, kW,
                    stride[0], stride[1], padding[0], padding[1], outputPadding[0], outputPadding[1]);
                var arr = FinishGpuOp<T>(backend, gradInBuf, inLen);
                return new Tensor<T>(arr, (int[])inputShape.Clone());
            }
            catch { gradInBuf.Dispose(); throw; }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("ConvTranspose2DBackwardInput", capabilityGap); return base.ConvTranspose2DBackwardInput(gradOutput, kernel, inputShape, stride, padding); }
    }

    // #775: ConvTranspose2D backward w.r.t. the kernel. Backend zeroes gradKernel + atomic-accumulates.
    // kernelShape=[inC,outC,kH,kW]; input=[N,inC,inH,inW]; gradOutput=[N,outC,outH,outW]. Backend arg order
    // is (input, gradOutput, ...). The output padding is recovered from the shapes, as for the data gradient.
    Tensor<T> IEngine.ConvTranspose2DBackwardKernel<T>(Tensor<T> gradOutput, Tensor<T> input, int[] kernelShape, int[] stride, int[] padding)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || kernelShape is not { Length: 4 } || input.Rank != 4 || gradOutput.Rank != 4
            || stride is not { Length: 2 } || padding is not { Length: 2 } || !TryGetBackend(out var backend))
            return base.ConvTranspose2DBackwardKernel(gradOutput, input, kernelShape, stride, padding);
        try
        {
            int batch = input.Shape._dims[0], inChannels = input.Shape._dims[1], inH = input.Shape._dims[2], inW = input.Shape._dims[3];
            int outChannels = gradOutput.Shape._dims[1], outH = gradOutput.Shape._dims[2], outW = gradOutput.Shape._dims[3];
            int kH = kernelShape[2], kW = kernelShape[3];
            int kLen = kernelShape[0] * kernelShape[1] * kernelShape[2] * kernelShape[3];
            var outputPadding = ConvBackwardShapeGuard.TransposedOutputPadding(nameof(IEngine.ConvTranspose2DBackwardKernel),
                gradOutput._shape, input._shape, kernelShape, stride, padding, 2);
            using var inBuf = GetOrAllocateBuffer(backend, input);
            using var gradOutBuf = GetOrAllocateBuffer(backend, gradOutput);
            var gradKBuf = AllocateOutputBuffer(backend, kLen);
            try
            {
                // Under FP16/BF16 autocast the kernel gradient runs in that precision and writes its whole output.
                if (TryAutocastConvTranspose2DBackwardKernel(backend, inBuf.Buffer, gradOutBuf.Buffer, gradKBuf.Buffer,
                        batch, inChannels, inH, inW, outChannels, outH, outW, kH, kW, stride[0], stride[1], padding[0],
                        padding[1]))
                    return new Tensor<T>(FinishGpuOp<T>(backend, gradKBuf, kLen), (int[])kernelShape.Clone());
                backend.ConvTranspose2DBackwardKernel(inBuf.Buffer, gradOutBuf.Buffer, gradKBuf.Buffer,
                    batch, inChannels, inH, inW, outChannels, outH, outW, kH, kW,
                    stride[0], stride[1], padding[0], padding[1], outputPadding[0], outputPadding[1]);
                var arr = FinishGpuOp<T>(backend, gradKBuf, kLen);
                return new Tensor<T>(arr, (int[])kernelShape.Clone());
            }
            catch { gradKBuf.Dispose(); throw; }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("ConvTranspose2DBackwardKernel", capabilityGap); return base.ConvTranspose2DBackwardKernel(gradOutput, input, kernelShape, stride, padding); }
    }

    // #775: Conv3D backward w.r.t. input (no dilation). weights=[outC,inC,kD,kH,kW]; inputShape=[N,inC,D,H,W];
    // gradOutput=[N,outC,outD,outH,outW]. Kernel gathers per gradInput element. Dilated/non-float/wrong-rank -> base.
    Tensor<T> IEngine.Conv3DBackwardInput<T>(Tensor<T> gradOutput, Tensor<T> kernel, int[] inputShape, int[] stride, int[] padding, int[] dilation)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || inputShape is not { Length: 5 } || gradOutput.Rank != 5 || kernel.Rank != 5
            || stride is not { Length: 3 } || padding is not { Length: 3 }
            || dilation is not { Length: 3 } || dilation[0] != 1 || dilation[1] != 1 || dilation[2] != 1
            || !TryGetBackend(out var backend) || backend is not IConv3DBackwardKernels gpu)
            return base.Conv3DBackwardInput(gradOutput, kernel, inputShape, stride, padding, dilation);
        try
        {
            int n = inputShape[0], inC = inputShape[1], inD = inputShape[2], inH = inputShape[3], inW = inputShape[4];
            int outC = gradOutput.Shape._dims[1], outD = gradOutput.Shape._dims[2], outH = gradOutput.Shape._dims[3], outW = gradOutput.Shape._dims[4];
            int kD = kernel.Shape._dims[2], kH = kernel.Shape._dims[3], kW = kernel.Shape._dims[4];
            int inLen = n * inC * inD * inH * inW;
            using var gradOutBuf = GetOrAllocateBuffer(backend, gradOutput);
            using var kBuf = GetOrAllocateBuffer(backend, kernel);
            var gradInBuf = AllocateOutputBuffer(backend, inLen);
            try
            {
                gpu.Conv3DBackwardInput(gradOutBuf.Buffer, kBuf.Buffer, gradInBuf.Buffer,
                    n, inC, inD, inH, inW, outC, outD, outH, outW, kD, kH, kW,
                    stride[0], stride[1], stride[2], padding[0], padding[1], padding[2]);
                var arr = FinishGpuOp<T>(backend, gradInBuf, inLen);
                return new Tensor<T>(arr, (int[])inputShape.Clone());
            }
            catch { gradInBuf.Dispose(); throw; }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("Conv3DBackwardInput", capabilityGap); return base.Conv3DBackwardInput(gradOutput, kernel, inputShape, stride, padding, dilation); }
    }

    // #775: Conv3D backward w.r.t. weights (no dilation). kernelShape=[outC,inC,kD,kH,kW]; input=[N,inC,D,H,W].
    // Kernel gathers per gradKernel element (backend arg order: gradOutput, input, gradKernel).
    Tensor<T> IEngine.Conv3DBackwardKernel<T>(Tensor<T> gradOutput, Tensor<T> input, int[] kernelShape, int[] stride, int[] padding, int[] dilation)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || kernelShape is not { Length: 5 } || input.Rank != 5 || gradOutput.Rank != 5
            || stride is not { Length: 3 } || padding is not { Length: 3 }
            || dilation is not { Length: 3 } || dilation[0] != 1 || dilation[1] != 1 || dilation[2] != 1
            || !TryGetBackend(out var backend) || backend is not IConv3DBackwardKernels gpu)
            return base.Conv3DBackwardKernel(gradOutput, input, kernelShape, stride, padding, dilation);
        try
        {
            int n = input.Shape._dims[0], inC = input.Shape._dims[1], inD = input.Shape._dims[2], inH = input.Shape._dims[3], inW = input.Shape._dims[4];
            int outC = gradOutput.Shape._dims[1], outD = gradOutput.Shape._dims[2], outH = gradOutput.Shape._dims[3], outW = gradOutput.Shape._dims[4];
            int kD = kernelShape[2], kH = kernelShape[3], kW = kernelShape[4];
            int kLen = kernelShape[0] * kernelShape[1] * kD * kH * kW;
            using var gradOutBuf = GetOrAllocateBuffer(backend, gradOutput);
            using var inBuf = GetOrAllocateBuffer(backend, input);
            var gradKBuf = AllocateOutputBuffer(backend, kLen);
            try
            {
                gpu.Conv3DBackwardKernel(gradOutBuf.Buffer, inBuf.Buffer, gradKBuf.Buffer,
                    n, inC, inD, inH, inW, outC, outD, outH, outW, kD, kH, kW,
                    stride[0], stride[1], stride[2], padding[0], padding[1], padding[2]);
                var arr = FinishGpuOp<T>(backend, gradKBuf, kLen);
                return new Tensor<T>(arr, (int[])kernelShape.Clone());
            }
            catch { gradKBuf.Dispose(); throw; }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("Conv3DBackwardKernel", capabilityGap); return base.Conv3DBackwardKernel(gradOutput, input, kernelShape, stride, padding, dilation); }
    }

    // #775: Conv1D backward == Conv2D backward with a singleton height (exactly how CpuEngine implements
    // it), so route to the on-device Conv2DBackwardInput/Kernel (the correct, validated conv2d_backward_*
    // kernels) instead of backend.Conv1DBackwardInput (which wrongly launches the im2col kernel and
    // corrupts GPU state). Reshape the 1D tensors to [N,C,1,L], go through the interface to hit the GPU
    // override, reshape the result back. Defer to base under tape/GraphMode/wrong-rank.
    Tensor<T> IEngine.Conv1DBackwardInput<T>(Tensor<T> gradOutput, Tensor<T> kernel, int[] inputShape, int stride, int padding, int dilation)
    {
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive
            || inputShape is not { Length: 3 } || gradOutput.Rank != 3 || kernel.Rank != 3)
            return base.Conv1DBackwardInput(gradOutput, kernel, inputShape, stride, padding, dilation);
        var g = gradOutput.Shape._dims; var kd = kernel.Shape._dims;
        var grad4D = gradOutput.Reshape(new[] { g[0], g[1], 1, g[2] });
        var kernel4D = kernel.Reshape(new[] { kd[0], kd[1], 1, kd[2] });
        var result4D = ((IEngine)this).Conv2DBackwardInput(grad4D, kernel4D,
            new[] { inputShape[0], inputShape[1], 1, inputShape[2] },
            new[] { 1, stride }, new[] { 0, padding }, new[] { 1, dilation });
        return result4D.Reshape((int[])inputShape.Clone());
    }

    Tensor<T> IEngine.Conv1DBackwardKernel<T>(Tensor<T> gradOutput, Tensor<T> input, int[] kernelShape, int stride, int padding, int dilation)
    {
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive
            || kernelShape is not { Length: 3 } || input.Rank != 3 || gradOutput.Rank != 3)
            return base.Conv1DBackwardKernel(gradOutput, input, kernelShape, stride, padding, dilation);
        var g = gradOutput.Shape._dims; var ind = input.Shape._dims;
        var grad4D = gradOutput.Reshape(new[] { g[0], g[1], 1, g[2] });
        var input4D = input.Reshape(new[] { ind[0], ind[1], 1, ind[2] });
        var result4D = ((IEngine)this).Conv2DBackwardKernel(grad4D, input4D,
            new[] { kernelShape[0], kernelShape[1], 1, kernelShape[2] },
            new[] { 1, stride }, new[] { 0, padding }, new[] { 1, dilation });
        return result4D.Reshape((int[])kernelShape.Clone());
    }

    // #775: Depthwise Conv2D backward (new depthwise_conv2d_backward_* kernels, per-channel oc=ic*M+m).
    // kernel=[inC,M,kH,kW]; inputShape=[N,inC,H,W]; gradOutput=[N,inC*M,outH,outW]. Both kernels gather.
    Tensor<T> IEngine.DepthwiseConv2DBackwardInput<T>(Tensor<T> gradOutput, Tensor<T> kernel, int[] inputShape, int[] stride, int[] padding)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || inputShape is not { Length: 4 } || gradOutput.Rank != 4 || kernel.Rank != 4
            || stride is not { Length: 2 } || padding is not { Length: 2 } || !TryGetBackend(out var backend) || backend is not IDepthwiseConv2DBackwardKernels gpu)
            return base.DepthwiseConv2DBackwardInput(gradOutput, kernel, inputShape, stride, padding);
        try
        {
            int n = inputShape[0], inC = inputShape[1], h = inputShape[2], w = inputShape[3];
            int m = kernel.Shape._dims[1], kH = kernel.Shape._dims[2], kW = kernel.Shape._dims[3];
            int outH = gradOutput.Shape._dims[2], outW = gradOutput.Shape._dims[3];
            int inLen = n * inC * h * w;
            using var gradOutBuf = GetOrAllocateBuffer(backend, gradOutput);
            using var kBuf = GetOrAllocateBuffer(backend, kernel);
            return DispatchDeferredGpuOp<T>(backend, inLen, (int[])inputShape.Clone(), gradInBuf =>
                gpu.DepthwiseConv2DBackwardInput(gradOutBuf.Buffer, kBuf.Buffer, gradInBuf,
                    n, inC, h, w, m, outH, outW, kH, kW, stride[0], stride[1], padding[0], padding[1]));
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("DepthwiseConv2DBackwardInput", capabilityGap); return base.DepthwiseConv2DBackwardInput(gradOutput, kernel, inputShape, stride, padding); }
    }

    Tensor<T> IEngine.DepthwiseConv2DBackwardKernel<T>(Tensor<T> gradOutput, Tensor<T> input, int[] kernelShape, int[] stride, int[] padding)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || kernelShape is not { Length: 4 } || input.Rank != 4 || gradOutput.Rank != 4
            || stride is not { Length: 2 } || padding is not { Length: 2 } || !TryGetBackend(out var backend) || backend is not IDepthwiseConv2DBackwardKernels gpu)
            return base.DepthwiseConv2DBackwardKernel(gradOutput, input, kernelShape, stride, padding);
        try
        {
            int n = input.Shape._dims[0], inC = input.Shape._dims[1], h = input.Shape._dims[2], w = input.Shape._dims[3];
            int m = kernelShape[1], kH = kernelShape[2], kW = kernelShape[3];
            int outH = gradOutput.Shape._dims[2], outW = gradOutput.Shape._dims[3];
            int kLen = kernelShape[0] * kernelShape[1] * kernelShape[2] * kernelShape[3];
            using var gradOutBuf = GetOrAllocateBuffer(backend, gradOutput);
            using var inBuf = GetOrAllocateBuffer(backend, input);
            return DispatchDeferredGpuOp<T>(backend, kLen, (int[])kernelShape.Clone(), gradKBuf =>
                gpu.DepthwiseConv2DBackwardKernel(gradOutBuf.Buffer, inBuf.Buffer, gradKBuf,
                    n, inC, h, w, m, outH, outW, kH, kW, stride[0], stride[1], padding[0], padding[1]));
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("DepthwiseConv2DBackwardKernel", capabilityGap); return base.DepthwiseConv2DBackwardKernel(gradOutput, input, kernelShape, stride, padding); }
    }

    // #775: DepthwiseConv1D backward == 2D with a singleton height (mirrors CpuEngine). Route to the 2D path.
    Tensor<T> IEngine.DepthwiseConv1DBackwardInput<T>(Tensor<T> gradOutput, Tensor<T> kernel, int[] inputShape, int stride, int padding)
    {
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive
            || inputShape is not { Length: 3 } || gradOutput.Rank != 3 || kernel.Rank != 3)
            return base.DepthwiseConv1DBackwardInput(gradOutput, kernel, inputShape, stride, padding);
        var g = gradOutput.Shape._dims; var kd = kernel.Shape._dims;
        var result4D = ((IEngine)this).DepthwiseConv2DBackwardInput(
            gradOutput.Reshape(new[] { g[0], g[1], 1, g[2] }),
            kernel.Reshape(new[] { kd[0], kd[1], 1, kd[2] }),
            new[] { inputShape[0], inputShape[1], 1, inputShape[2] },
            new[] { 1, stride }, new[] { 0, padding });
        return result4D.Reshape((int[])inputShape.Clone());
    }

    Tensor<T> IEngine.DepthwiseConv1DBackwardKernel<T>(Tensor<T> gradOutput, Tensor<T> input, int[] kernelShape, int stride, int padding)
    {
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive
            || kernelShape is not { Length: 3 } || input.Rank != 3 || gradOutput.Rank != 3)
            return base.DepthwiseConv1DBackwardKernel(gradOutput, input, kernelShape, stride, padding);
        var g = gradOutput.Shape._dims; var ind = input.Shape._dims;
        var result4D = ((IEngine)this).DepthwiseConv2DBackwardKernel(
            gradOutput.Reshape(new[] { g[0], g[1], 1, g[2] }),
            input.Reshape(new[] { ind[0], ind[1], 1, ind[2] }),
            new[] { kernelShape[0], kernelShape[1], 1, kernelShape[2] },
            new[] { 1, stride }, new[] { 0, padding });
        return result4D.Reshape((int[])kernelShape.Clone());
    }

    // #775: trilinear interpolation on the new trilinear_interpolate kernel. grid=[D,H,W,C], positions=[P,3]
    // (z,y,x) -> output [P,C]. upperEps = CpuEngine.SampleUpperIndexEpsilon (1e-3).
    Tensor<T> IEngine.TensorTrilinearInterpolate<T>(Tensor<T> grid, Tensor<T> positions)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || grid.Rank != 4 || positions.Rank != 2 || positions.Shape._dims[1] != 3 || !TryGetBackend(out var backend) || backend is not ITrilinearInterpolationKernels gpu)
            return base.TensorTrilinearInterpolate(grid, positions);
        try
        {
            int d = grid.Shape._dims[0], h = grid.Shape._dims[1], w = grid.Shape._dims[2], c = grid.Shape._dims[3];
            int p = positions.Shape._dims[0];
            int outLen = p * c;
            using var gridBuf = GetOrAllocateBuffer(backend, grid);
            using var posBuf = GetOrAllocateBuffer(backend, positions);
            var outBuf = AllocateOutputBuffer(backend, outLen);
            try
            {
                gpu.TrilinearInterpolate(gridBuf.Buffer, posBuf.Buffer, outBuf.Buffer, d, h, w, c, p, 1e-3f);
                var arr = FinishGpuOp<T>(backend, outBuf, outLen);
                return new Tensor<T>(arr, new[] { p, c });
            }
            catch { outBuf.Dispose(); throw; }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorTrilinearInterpolate", capabilityGap); return base.TensorTrilinearInterpolate(grid, positions); }
    }

    // #775: trilinear-interpolate backward w.r.t. the grid -> gradGrid [D,H,W,C], via the gather-form kernel.
    Tensor<T> IEngine.TensorTrilinearInterpolateBackward<T>(Tensor<T> gradOutput, Tensor<T> grid, Tensor<T> positions)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || grid.Rank != 4 || positions.Rank != 2 || positions.Shape._dims[1] != 3 || !TryGetBackend(out var backend) || backend is not ITrilinearInterpolationKernels gpu)
            return base.TensorTrilinearInterpolateBackward(gradOutput, grid, positions);
        try
        {
            int d = grid.Shape._dims[0], h = grid.Shape._dims[1], w = grid.Shape._dims[2], c = grid.Shape._dims[3];
            int p = positions.Shape._dims[0];
            int gridLen = d * h * w * c;
            using var gradOutBuf = GetOrAllocateBuffer(backend, gradOutput);
            using var posBuf = GetOrAllocateBuffer(backend, positions);
            var gradGridBuf = AllocateOutputBuffer(backend, gridLen);
            try
            {
                gpu.TrilinearInterpolateBackward(gradOutBuf.Buffer, posBuf.Buffer, gradGridBuf.Buffer, d, h, w, c, p, 1e-3f);
                var arr = FinishGpuOp<T>(backend, gradGridBuf, gridLen);
                return new Tensor<T>(arr, new[] { d, h, w, c });
            }
            catch { gradGridBuf.Dispose(); throw; }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorTrilinearInterpolateBackward", capabilityGap); return base.TensorTrilinearInterpolateBackward(gradOutput, grid, positions); }
    }

    // #775: ConvTranspose3D forward on the new conv_transpose3d kernel. weights=[inC,outC,kD,kH,kW];
    // input=[N,inC,iD,iH,iW] -> [N,outC,outD,outH,outW], outD=(iD-1)*s+kD. No-padding / no-output-padding
    // only (the kernel doesn't crop); padded cases + non-float / wrong-rank / tape / GraphMode defer to base.
    Tensor<T> IEngine.ConvTranspose3D<T>(Tensor<T> input, Tensor<T> kernel, int[] stride, int[] padding, int[] outputPadding)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || input.Rank != 5 || kernel.Rank != 5 || stride is not { Length: 3 }
            || padding is not { Length: 3 } || padding[0] != 0 || padding[1] != 0 || padding[2] != 0
            || outputPadding is not { Length: 3 } || outputPadding[0] != 0 || outputPadding[1] != 0 || outputPadding[2] != 0
            || !TryGetBackend(out var backend) || backend is not IConvTranspose3DKernels gpu)
            return base.ConvTranspose3D(input, kernel, stride, padding, outputPadding);
        try
        {
            int n = input.Shape._dims[0], inC = input.Shape._dims[1], iD = input.Shape._dims[2], iH = input.Shape._dims[3], iW = input.Shape._dims[4];
            int outC = kernel.Shape._dims[1], kD = kernel.Shape._dims[2], kH = kernel.Shape._dims[3], kW = kernel.Shape._dims[4];
            int sD = stride[0], sH = stride[1], sW = stride[2];
            if (sD <= 0 || sH <= 0 || sW <= 0) return base.ConvTranspose3D(input, kernel, stride, padding, outputPadding);
            int outD = (iD - 1) * sD + kD, outH = (iH - 1) * sH + kH, outW = (iW - 1) * sW + kW;
            int outLen = n * outC * outD * outH * outW;
            using var inBuf = GetOrAllocateBuffer(backend, input);
            using var kBuf = GetOrAllocateBuffer(backend, kernel);
            var outBuf = AllocateOutputBuffer(backend, outLen);
            try
            {
                gpu.ConvTranspose3D(inBuf.Buffer, kBuf.Buffer, outBuf.Buffer, n, inC, iD, iH, iW,
                    outC, outD, outH, outW, kD, kH, kW, sD, sH, sW, 0, 0, 0);
                var arr = FinishGpuOp<T>(backend, outBuf, outLen);
                return new Tensor<T>(arr, new[] { n, outC, outD, outH, outW });
            }
            catch { outBuf.Dispose(); throw; }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("ConvTranspose3D", capabilityGap); return base.ConvTranspose3D(input, kernel, stride, padding, outputPadding); }
    }

    // #775: ConvTranspose3D backward w.r.t. input. weights=[inC,outC,kD,kH,kW]; inputShape=[N,inC,iD,iH,iW];
    // gradOutput=[N,outC,outD,outH,outW]. The kernel gathers over the whole gradient, so an output padding (checked by
    // ConvBackwardShapeGuard) needs no argument: it takes the padded extents as given.
    Tensor<T> IEngine.ConvTranspose3DBackwardInput<T>(Tensor<T> gradOutput, Tensor<T> kernel, int[] inputShape, int[] stride, int[] padding)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || inputShape is not { Length: 5 } || gradOutput.Rank != 5 || kernel.Rank != 5
            || stride is not { Length: 3 } || padding is not { Length: 3 } || !TryGetBackend(out var backend) || backend is not IConvTranspose3DKernels gpu)
            return base.ConvTranspose3DBackwardInput(gradOutput, kernel, inputShape, stride, padding);
        try
        {
            int n = inputShape[0], inC = inputShape[1], iD = inputShape[2], iH = inputShape[3], iW = inputShape[4];
            int outC = gradOutput.Shape._dims[1], outD = gradOutput.Shape._dims[2], outH = gradOutput.Shape._dims[3], outW = gradOutput.Shape._dims[4];
            int kD = kernel.Shape._dims[2], kH = kernel.Shape._dims[3], kW = kernel.Shape._dims[4];
            int inLen = n * inC * iD * iH * iW;
            ConvBackwardShapeGuard.TransposedOutputPadding(nameof(IEngine.ConvTranspose3DBackwardInput), gradOutput._shape, inputShape, kernel._shape, stride, padding, 3);
            using var gradOutBuf = GetOrAllocateBuffer(backend, gradOutput);
            using var kBuf = GetOrAllocateBuffer(backend, kernel);
            var gradInBuf = AllocateOutputBuffer(backend, inLen);
            try
            {
                gpu.ConvTranspose3DBackwardInput(gradOutBuf.Buffer, kBuf.Buffer, gradInBuf.Buffer,
                    n, inC, iD, iH, iW, outC, outD, outH, outW, kD, kH, kW,
                    stride[0], stride[1], stride[2], padding[0], padding[1], padding[2]);
                var arr = FinishGpuOp<T>(backend, gradInBuf, inLen);
                return new Tensor<T>(arr, (int[])inputShape.Clone());
            }
            catch { gradInBuf.Dispose(); throw; }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("ConvTranspose3DBackwardInput", capabilityGap); return base.ConvTranspose3DBackwardInput(gradOutput, kernel, inputShape, stride, padding); }
    }

    // #775: ConvTranspose3D backward w.r.t. weights. kernelShape=[inC,outC,kD,kH,kW]; input=[N,inC,iD,iH,iW].
    Tensor<T> IEngine.ConvTranspose3DBackwardKernel<T>(Tensor<T> gradOutput, Tensor<T> input, int[] kernelShape, int[] stride, int[] padding)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || kernelShape is not { Length: 5 } || input.Rank != 5 || gradOutput.Rank != 5
            || stride is not { Length: 3 } || padding is not { Length: 3 } || !TryGetBackend(out var backend) || backend is not IConvTranspose3DKernels gpu)
            return base.ConvTranspose3DBackwardKernel(gradOutput, input, kernelShape, stride, padding);
        try
        {
            int n = input.Shape._dims[0], inC = input.Shape._dims[1], iD = input.Shape._dims[2], iH = input.Shape._dims[3], iW = input.Shape._dims[4];
            int outC = gradOutput.Shape._dims[1], outD = gradOutput.Shape._dims[2], outH = gradOutput.Shape._dims[3], outW = gradOutput.Shape._dims[4];
            int kD = kernelShape[2], kH = kernelShape[3], kW = kernelShape[4];
            int kLen = kernelShape[0] * kernelShape[1] * kD * kH * kW;
            ConvBackwardShapeGuard.TransposedOutputPadding(nameof(IEngine.ConvTranspose3DBackwardKernel), gradOutput._shape, input._shape, kernelShape, stride, padding, 3);
            using var gradOutBuf = GetOrAllocateBuffer(backend, gradOutput);
            using var inBuf = GetOrAllocateBuffer(backend, input);
            var gradKBuf = AllocateOutputBuffer(backend, kLen);
            try
            {
                gpu.ConvTranspose3DBackwardKernel(gradOutBuf.Buffer, inBuf.Buffer, gradKBuf.Buffer,
                    n, inC, iD, iH, iW, outC, outD, outH, outW, kD, kH, kW,
                    stride[0], stride[1], stride[2], padding[0], padding[1], padding[2]);
                var arr = FinishGpuOp<T>(backend, gradKBuf, kLen);
                return new Tensor<T>(arr, (int[])kernelShape.Clone());
            }
            catch { gradKBuf.Dispose(); throw; }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("ConvTranspose3DBackwardKernel", capabilityGap); return base.ConvTranspose3DBackwardKernel(gradOutput, input, kernelShape, stride, padding); }
    }

    // #775: SpiralConv (mesh conv) on the new spiral_conv kernel. vertexFeatures=[V,inC],
    // spiralIndices=[V,spiralLength] (int), weights=[outC, inC*spiralLength], biases=[outC] -> [V,outC].
    Tensor<T> IEngine.SpiralConv<T>(Tensor<T> vertexFeatures, Tensor<int> spiralIndices, Tensor<T> weights, Tensor<T> biases)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);

        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || vertexFeatures.Rank != 2 || spiralIndices.Rank != 2 || weights.Rank != 2 || biases.Rank != 1
            || !TryGetBackend(out var backend) || backend is not ISpiralConvKernels gpu)
            return base.SpiralConv(vertexFeatures, spiralIndices, weights, biases);
        try
        {
            int v = vertexFeatures.Shape._dims[0], inC = vertexFeatures.Shape._dims[1];
            int spiralLength = spiralIndices.Shape._dims[1];
            int outC = weights.Shape._dims[0];
            int outLen = v * outC;
            using var vfBuf = GetOrAllocateBuffer(backend, vertexFeatures);
            using var idxBuf = GetOrAllocateInt32IndexBuffer(backend, spiralIndices);
            using var wBuf = GetOrAllocateBuffer(backend, weights);
            using var bBuf = GetOrAllocateBuffer(backend, biases);
            var outBuf = AllocateOutputBuffer(backend, outLen);
            try
            {
                gpu.SpiralConv(vfBuf.Buffer, idxBuf.Buffer, wBuf.Buffer, bBuf.Buffer, outBuf.Buffer, v, inC, spiralLength, outC);
                var arr = FinishGpuOp<T>(backend, outBuf, outLen);
                return new Tensor<T>(arr, new[] { v, outC });
            }
            catch { outBuf.Dispose(); throw; }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("SpiralConv", capabilityGap); return base.SpiralConv(vertexFeatures, spiralIndices, weights, biases); }
    }

    // #775: SpiralConv backward w.r.t. vertex features on the spiral_conv_backward_input kernel.
    // outputGradient=[V,outC], spiralIndices=[V,spiralLength] (int), weights=[outC, inC*spiralLength] -> [V,inC].
    Tensor<T> IEngine.SpiralConvBackwardInput<T>(Tensor<T> outputGradient, Tensor<int> spiralIndices, Tensor<T> weights, int inputChannels)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || outputGradient.Rank != 2 || spiralIndices.Rank != 2 || weights.Rank != 2
            || !TryGetBackend(out var backend) || backend is not ISpiralConvKernels gpu)
            return base.SpiralConvBackwardInput(outputGradient, spiralIndices, weights, inputChannels);
        try
        {
            int v = outputGradient.Shape._dims[0], outC = outputGradient.Shape._dims[1];
            int spiralLength = spiralIndices.Shape._dims[1];
            int inC = inputChannels;
            int outLen = v * inC;
            using var gradBuf = GetOrAllocateBuffer(backend, outputGradient);
            using var idxBuf = GetOrAllocateInt32IndexBuffer(backend, spiralIndices);
            using var wBuf = GetOrAllocateBuffer(backend, weights);
            var outBuf = AllocateOutputBuffer(backend, outLen);
            try
            {
                gpu.SpiralConvBackwardInput(gradBuf.Buffer, idxBuf.Buffer, wBuf.Buffer, outBuf.Buffer, v, inC, spiralLength, outC);
                var arr = FinishGpuOp<T>(backend, outBuf, outLen);
                return new Tensor<T>(arr, new[] { v, inC });
            }
            catch { outBuf.Dispose(); throw; }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("SpiralConvBackwardInput", capabilityGap); return base.SpiralConvBackwardInput(outputGradient, spiralIndices, weights, inputChannels); }
    }

    // #775: SpiralConv backward w.r.t. weights on the spiral_conv_backward_weights kernel.
    // outputGradient=[V,outC], vertexFeatures=[V,inC], spiralIndices=[V,spiralLength] (int) -> [outC, inC*spiralLength].
    Tensor<T> IEngine.SpiralConvBackwardWeights<T>(Tensor<T> outputGradient, Tensor<T> vertexFeatures, Tensor<int> spiralIndices)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || outputGradient.Rank != 2 || vertexFeatures.Rank != 2 || spiralIndices.Rank != 2
            || !TryGetBackend(out var backend) || backend is not ISpiralConvKernels gpu)
            return base.SpiralConvBackwardWeights(outputGradient, vertexFeatures, spiralIndices);
        try
        {
            int v = vertexFeatures.Shape._dims[0], inC = vertexFeatures.Shape._dims[1];
            int outC = outputGradient.Shape._dims[1];
            int spiralLength = spiralIndices.Shape._dims[1];
            int gatheredSize = inC * spiralLength;
            int outLen = outC * gatheredSize;
            using var gradBuf = GetOrAllocateBuffer(backend, outputGradient);
            using var vfBuf = GetOrAllocateBuffer(backend, vertexFeatures);
            using var idxBuf = GetOrAllocateInt32IndexBuffer(backend, spiralIndices);
            var outBuf = AllocateOutputBuffer(backend, outLen);
            try
            {
                gpu.SpiralConvBackwardWeights(gradBuf.Buffer, vfBuf.Buffer, idxBuf.Buffer, outBuf.Buffer, v, inC, spiralLength, outC);
                var arr = FinishGpuOp<T>(backend, outBuf, outLen);
                return new Tensor<T>(arr, new[] { outC, gatheredSize });
            }
            catch { outBuf.Dispose(); throw; }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("SpiralConvBackwardWeights", capabilityGap); return base.SpiralConvBackwardWeights(outputGradient, vertexFeatures, spiralIndices); }
    }

    // #775: SpiralConv backward w.r.t. bias = sum of outputGradient[V,outC] over vertices -> [outC].
    // Composed on-device via the existing GPU ReduceSum kernel (axis 0); no new kernel needed.
    Tensor<T> IEngine.SpiralConvBackwardBias<T>(Tensor<T> outputGradient)
    {
        if (outputGradient.Rank != 2)
            return base.SpiralConvBackwardBias(outputGradient);
        return ((IEngine)this).ReduceSum(outputGradient, new[] { 0 }, false);
    }

    // #775: DiffusionConv = exp(-t*L) @ x @ Wᵀ + b, order-4 Taylor of the matrix exponential
    // (DiffusionNet, Sharp et al.). The CpuEngine path is a raw sparse-Laplacian + NumOps span loop
    // reaching no virtual primitive, so it ran entirely on the host. Compose from GPU-resident
    // primitives: dense MatMul(L, x) equals the CPU's sparse L@x, so
    //   diffused = x - t*(Lx) + (t²/2)*(L²x) - (t³/6)*(L³x) + (t⁴/24)*(L⁴x);  out = diffused @ Wᵀ + b.
    // Runs on all 6 backends; Taylor coefficients are formed in double to mirror the CpuEngine order.
    Tensor<T> IEngine.DiffusionConv<T>(Tensor<T> vertexFeatures, Tensor<T> laplacian,
        Tensor<T> weights, Tensor<T> biases, T diffusionTime)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || vertexFeatures.Rank != 2 || laplacian.Rank != 2 || weights.Rank != 2 || biases.Rank != 1
            || !TryGetBackend(out _))
            return base.DiffusionConv(vertexFeatures, laplacian, weights, biases, diffusionTime);
        try
        {
            var e = (IEngine)this;
            var ops = MathHelper.GetNumericOperations<T>();
            double td = ops.ToDouble(diffusionTime);
            T t = ops.FromDouble(td);
            T t2 = ops.FromDouble(td * td / 2.0);
            T t3 = ops.FromDouble(td * td * td / 6.0);
            T t4 = ops.FromDouble(td * td * td * td / 24.0);

            // Lⁿx via repeated dense Laplacian multiply ([V,V] @ [V,ic] = [V,ic]).
            var lx = e.TensorMatMul(laplacian, vertexFeatures);
            var l2x = e.TensorMatMul(laplacian, lx);
            var l3x = e.TensorMatMul(laplacian, l2x);
            var l4x = e.TensorMatMul(laplacian, l3x);

            var diffused = e.TensorSubtract(vertexFeatures, e.TensorMultiplyScalar(lx, t));
            diffused = e.TensorAdd(diffused, e.TensorMultiplyScalar(l2x, t2));
            diffused = e.TensorSubtract(diffused, e.TensorMultiplyScalar(l3x, t3));
            diffused = e.TensorAdd(diffused, e.TensorMultiplyScalar(l4x, t4));

            // Linear transform: [V,ic] @ [ic,oc] = [V,oc], then broadcast-add bias[oc] over vertices.
            var dw = e.TensorMatMul(diffused, e.TensorTranspose(weights));
            return e.TensorAdd(dw, biases);
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("DiffusionConv", capabilityGap); return base.DiffusionConv(vertexFeatures, laplacian, weights, biases, diffusionTime); }
    }

    // #775: AffineGrid (spatial-transformer sampling grid). theta [batch,2,3] -> grid
    // [batch,outH,outW,2], grid[b,h,w] = theta[b] @ [xNorm,yNorm,1] with align_corners normalization.
    // The affine_grid OpenCL kernel + backend method already existed but no engine override wired them,
    // so it ran on the host. Tape/GraphMode defer to the base so it records AffineGridBackward.
    Tensor<T> IEngine.AffineGrid<T>(Tensor<T> theta, int outputHeight, int outputWidth)
    {
        using var __gpuOp = EnterGpuOp();
        // No tape bail: the node is recorded below so the GPU kernel survives training. Matches
        // CpuEngine.AffineGrid exactly — same (theta, outputHeight, outputWidth) overload, RecordUnary over
        // theta, AffineGridBackward, saved state { outputHeight, outputWidth }. Unlike Scatter this op does
        // not overwrite or select: the grid is computed FROM theta, so d/d(theta) is a scale rather than an
        // index-dependent mask — the failure mode that broke Scatter does not apply. Verified by the
        // gradient test in GpuTapeGradientParityTests, not by that reasoning alone.
        if (Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || theta.Rank != 3 || theta.Shape._dims[1] != 2 || theta.Shape._dims[2] != 3
            || outputHeight <= 0 || outputWidth <= 0
            || !TryGetBackend(out var backend))
            return base.AffineGrid(theta, outputHeight, outputWidth);
        try
        {
            int batch = theta.Shape._dims[0];
            int outLen = batch * outputHeight * outputWidth * 2;
            using var thetaBuf = GetOrAllocateBuffer(backend, theta);
            var gridBuf = AllocateOutputBuffer(backend, outLen);
            try
            {
                backend.AffineGrid(thetaBuf.Buffer, gridBuf.Buffer, batch, outputHeight, outputWidth);
                var arr = FinishGpuOp<T>(backend, gridBuf, outLen);
                var grid = new Tensor<T>(arr, new[] { batch, outputHeight, outputWidth, 2 });
                DifferentiableOps.RecordUnary("AffineGrid", grid, theta,
                    BackwardFunctions<T>.AffineGridBackward, new object[] { outputHeight, outputWidth });
                return grid;
            }
            catch { gridBuf.Dispose(); throw; }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("AffineGrid", capabilityGap); return base.AffineGrid(theta, outputHeight, outputWidth); }
    }

    // NOTE: PairwiseDistanceSquared was reverted to the CPU base. Its GPU compose (even a single
    // TensorMultiply) deterministically tripped NativeMagnitudeAndPhase[4,6]'s parity in the full suite:
    // NativeMagnitudeAndPhase runs EARLIER in the registry, so this is not direct corruption but a
    // pre-existing GPU-pool/singleton-state fragility in NativeMagnitudeAndPhase's own kernel that the
    // extra allocations expose. Needs a dedicated audit of that kernel before re-enabling this op.

    // #775: TensorCosh on the existing backend.Cosh (cosh_vector) unary kernel — kernel existed but no
    // engine override called it. Tape/GraphMode/strided defer to the base.
    Tensor<T> IEngine.TensorCosh<T>(Tensor<T> tensor)
    {
        // No tape bail: the node is recorded below, so training keeps the GPU kernel. The backward is the
        // same one CpuEngine names, and it is reachable during backprop because ComputeGradients nulls the
        // current tape before replaying (so IsTapeActive is false inside backward closures).
        if (Compilation.GraphMode.IsActive || typeof(T) != typeof(float) || !tensor.IsContiguous)
            return base.TensorCosh(tensor);
        try
        {
            var result = TryRunUnary(tensor, static (backend, input, output, size) => backend.Cosh(input, output, size));
            if (result != null)
            {
                var gpuOut = new Tensor<T>(result, tensor.Shape._dims);
                DifferentiableOps.RecordUnary("TensorCosh", gpuOut, tensor, BackwardFunctions<T>.CoshBackward);
                return gpuOut;
            }
            return base.TensorCosh(tensor);
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorCosh", capabilityGap); return base.TensorCosh(tensor); }
    }

    // #775: TensorSinh on the existing backend.Sinh (sinh_vector) unary kernel — same as TensorCosh.
    Tensor<T> IEngine.TensorSinh<T>(Tensor<T> tensor)
    {
        // No tape bail: the node is recorded below, so training keeps the GPU kernel. The backward is the
        // same one CpuEngine names, and it is reachable during backprop because ComputeGradients nulls the
        // current tape before replaying (so IsTapeActive is false inside backward closures).
        if (Compilation.GraphMode.IsActive || typeof(T) != typeof(float) || !tensor.IsContiguous)
            return base.TensorSinh(tensor);
        try
        {
            var result = TryRunUnary(tensor, static (backend, input, output, size) => backend.Sinh(input, output, size));
            if (result != null)
            {
                var gpuOut = new Tensor<T>(result, tensor.Shape._dims);
                DifferentiableOps.RecordUnary("TensorSinh", gpuOut, tensor, BackwardFunctions<T>.SinhBackward);
                return gpuOut;
            }
            return base.TensorSinh(tensor);
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorSinh", capabilityGap); return base.TensorSinh(tensor); }
    }

    // #775: TensorReciprocal on the existing backend.Reciprocal (reciprocal_vector = 1/x) unary kernel. The result stays
    // on the device and the tape records the same node CpuEngine does: this used to return to the host whenever a tape
    // was active, so every training step's RMSNorm 1/rms ran on the CPU (with a download of rms per layer).
    Tensor<T> IEngine.TensorReciprocal<T>(Tensor<T> tensor)
    {
        if (Compilation.GraphMode.IsActive || typeof(T) != typeof(float))
            return base.TensorReciprocal(tensor);
        try
        {
            var output = TryRunUnaryTensor(tensor, static (backend, input, output, size) => backend.Reciprocal(input, output, size));
            if (output != null)
            {
                DifferentiableOps.RecordUnary("Reciprocal", output, tensor, BackwardFunctions<T>.ReciprocalBackward);
                return output;
            }
            return base.TensorReciprocal(tensor);
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("TensorReciprocal", capabilityGap); return base.TensorReciprocal(tensor); }
    }

    /// <inheritdoc/>
    public override void ProjectGaussians3DTo2D<T>(
        Tensor<T> means3D,
        Tensor<T> covariances3D,
        Matrix<T> viewMatrix,
        Matrix<T> projMatrix,
        int imageWidth,
        int imageHeight,
        out Tensor<T> means2D,
        out Tensor<T> covariances2D,
        out Tensor<T> depths,
        out Tensor<bool> visible)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HostBoundary);

        if (means3D is null) throw new ArgumentNullException(nameof(means3D));
        if (covariances3D is null) throw new ArgumentNullException(nameof(covariances3D));
        if (viewMatrix is null) throw new ArgumentNullException(nameof(viewMatrix));
        if (projMatrix is null) throw new ArgumentNullException(nameof(projMatrix));

        bool packedCovariance = covariances3D.Rank == 2 && covariances3D._shape[1] == 6;
        bool matrixCovariance = covariances3D.Rank == 3 &&
            covariances3D._shape[1] == 3 && covariances3D._shape[2] == 3;
        int numGaussians = means3D.Rank == 2 ? means3D._shape[0] : 0;
        if (typeof(T) != typeof(float) || means3D.Rank != 2 || means3D._shape[1] != 3 ||
            (!packedCovariance && !matrixCovariance) || covariances3D._shape[0] != numGaussians ||
            viewMatrix.Rows < 4 || viewMatrix.Columns < 4 ||
            projMatrix.Rows < 4 || projMatrix.Columns < 4 ||
            numGaussians > int.MaxValue / 9 || !TryGetBackend(out var backend) ||
            backend is not IRenderingGeometryBackend geometry)
        {
            base.ProjectGaussians3DTo2D(
                means3D, covariances3D, viewMatrix, projMatrix, imageWidth, imageHeight,
                out means2D, out covariances2D, out depths, out visible);
            return;
        }

        if (numGaussians == 0)
        {
            means2D = new Tensor<T>(Array.Empty<T>(), new[] { 0, 2 });
            covariances2D = new Tensor<T>(Array.Empty<T>(), new[] { 0, 3 });
            depths = new Tensor<T>(Array.Empty<T>(), new[] { 0 });
            visible = new Tensor<bool>(Array.Empty<bool>(), new[] { 0 });
            return;
        }

        var contiguousMeans = means3D.IsContiguous ? means3D : means3D.Contiguous();
        var contiguousCovariance = covariances3D.IsContiguous
            ? covariances3D
            : (Tensor<T>)covariances3D.Contiguous();
        using var meansBuffer = GetOrAllocateBuffer(backend, contiguousMeans);
        using var covarianceBuffer = GetOrAllocateBuffer(backend, contiguousCovariance);
        var means2DBuffer = AllocateOutputBuffer(backend, checked(numGaussians * 2));
        var covariance2DBuffer = AllocateOutputBuffer(backend, checked(numGaussians * 3));
        var depthsBuffer = AllocateOutputBuffer(backend, numGaussians);
        var visibleBuffer = AllocateOutputBuffer(backend, numGaussians);
        try
        {
            static float Scalar(T value) => (float)(object)value!;
            geometry.ProjectGaussians3DTo2D(
                meansBuffer.Buffer, covarianceBuffer.Buffer,
                means2DBuffer.Buffer, covariance2DBuffer.Buffer,
                depthsBuffer.Buffer, visibleBuffer.Buffer,
                numGaussians, packedCovariance ? 6 : 9, imageWidth, imageHeight,
                Scalar(viewMatrix[0, 0]), Scalar(viewMatrix[0, 1]),
                Scalar(viewMatrix[0, 2]), Scalar(viewMatrix[0, 3]),
                Scalar(viewMatrix[1, 0]), Scalar(viewMatrix[1, 1]),
                Scalar(viewMatrix[1, 2]), Scalar(viewMatrix[1, 3]),
                Scalar(viewMatrix[2, 0]), Scalar(viewMatrix[2, 1]),
                Scalar(viewMatrix[2, 2]), Scalar(viewMatrix[2, 3]),
                Scalar(projMatrix[0, 0]), Scalar(projMatrix[1, 1]));

            means2D = DeferTensorResult<T>(backend, means2DBuffer.Buffer,
                numGaussians * 2, new[] { numGaussians, 2 });
            means2DBuffer.RelinquishOwnership();
            covariances2D = DeferTensorResult<T>(backend, covariance2DBuffer.Buffer,
                numGaussians * 3, new[] { numGaussians, 3 });
            covariance2DBuffer.RelinquishOwnership();
            depths = DeferTensorResult<T>(backend, depthsBuffer.Buffer,
                numGaussians, new[] { numGaussians });
            depthsBuffer.RelinquishOwnership();
            visible = DeferTensorResult<bool>(backend, visibleBuffer.Buffer,
                numGaussians, new[] { numGaussians });
            visibleBuffer.RelinquishOwnership();
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            base.ProjectGaussians3DTo2D(
                means3D, covariances3D, viewMatrix, projMatrix, imageWidth, imageHeight,
                out means2D, out covariances2D, out depths, out visible);
        }
        finally
        {
            means2DBuffer.Dispose();
            covariance2DBuffer.Dispose();
            depthsBuffer.Dispose();
            visibleBuffer.Dispose();
        }
    }

    private IGpuBuffer GetOrCreateOccupancyBuffer(
        IDirectGpuBackend backend,
        Tensor<uint> occupancyBitfield)
    {
        // Caller holds _occupancyBufferCacheGate through the consuming kernel enqueue. That makes
        // replacement safe: a superseded CUDA buffer's event is recorded only after every prior
        // enqueue that can reference it.
        if (ReferenceEquals(_occupancyBufferCacheTensor, occupancyBitfield) &&
            ReferenceEquals(_occupancyBufferCacheBackend, backend) &&
            _occupancyBufferCacheVersion == occupancyBitfield.Version &&
            _occupancyBufferCacheBuffer is IGpuBuffer cached &&
            cached.Handle != IntPtr.Zero &&
            cached.Size >= occupancyBitfield.Length)
        {
            return cached;
        }

        using var occupancySpanLease = occupancyBitfield.Lease();
        ReadOnlySpan<uint> occupancySpan = occupancySpanLease.Span;
        var occupancyWords = new int[occupancySpan.Length];
        for (int i = 0; i < occupancyWords.Length; i++)
            occupancyWords[i] = unchecked((int)occupancySpan[i]);
        IGpuBuffer replacement = backend.AllocateIntBuffer(occupancyWords);

        IGpuBuffer? retired = _occupancyBufferCacheBuffer;
        IDirectGpuBackend? retiredBackend = _occupancyBufferCacheBackend;
        _occupancyBufferCacheTensor = occupancyBitfield;
        _occupancyBufferCacheBackend = backend;
        _occupancyBufferCacheBuffer = replacement;
        _occupancyBufferCacheVersion = occupancyBitfield.Version;
        if (retired is not null && retiredBackend is not null)
            DisposeBufferAfterQueuedUse(retiredBackend, retired);
        return replacement;
    }

    /// <inheritdoc/>
    public override (Tensor<T> positions, Tensor<T> directions, Tensor<bool> validMask, Tensor<T> tValues)
        SampleRaysWithOccupancy<T>(
            Tensor<T> rayOrigins,
            Tensor<T> rayDirections,
            Tensor<uint> occupancyBitfield,
            int gridSize,
            Vector<T> sceneBoundsMin,
            Vector<T> sceneBoundsMax,
            T nearBound,
            T farBound,
            int maxSamples)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);

        if (rayOrigins is null) throw new ArgumentNullException(nameof(rayOrigins));
        if (rayDirections is null) throw new ArgumentNullException(nameof(rayDirections));
        if (occupancyBitfield is null) throw new ArgumentNullException(nameof(occupancyBitfield));
        if (sceneBoundsMin is null) throw new ArgumentNullException(nameof(sceneBoundsMin));
        if (sceneBoundsMax is null) throw new ArgumentNullException(nameof(sceneBoundsMax));
        int numRays = rayOrigins.Rank == 2 ? rayOrigins._shape[0] : 0;
        long totalSamplesLong = (long)numRays * maxSamples;
        long totalCellsLong = (long)gridSize * gridSize * gridSize;
        if (typeof(T) != typeof(float) || rayOrigins.Rank != 2 || rayDirections.Rank != 2 ||
            rayOrigins._shape[1] != 3 || rayDirections._shape[1] != 3 ||
            rayDirections._shape[0] != numRays ||
            sceneBoundsMin.Length < 3 || sceneBoundsMax.Length < 3 ||
            gridSize <= 0 || maxSamples <= 0 || totalSamplesLong > int.MaxValue / 3 ||
            totalCellsLong > int.MaxValue || !TryGetBackend(out var backend) ||
            backend is not IRenderingGeometryBackend geometry)
            return base.SampleRaysWithOccupancy(
                rayOrigins, rayDirections, occupancyBitfield, gridSize,
                sceneBoundsMin, sceneBoundsMax, nearBound, farBound, maxSamples);

        int totalSamples = (int)totalSamplesLong;
        if (totalSamples == 0)
            return base.SampleRaysWithOccupancy(
                rayOrigins, rayDirections, occupancyBitfield, gridSize,
                sceneBoundsMin, sceneBoundsMax, nearBound, farBound, maxSamples);

        var contiguousOrigins = rayOrigins.IsContiguous
            ? rayOrigins
            : (Tensor<T>)rayOrigins.Contiguous();
        var contiguousDirections = rayDirections.IsContiguous
            ? rayDirections
            : (Tensor<T>)rayDirections.Contiguous();
        using var originsBuffer = GetOrAllocateBuffer(backend, contiguousOrigins);
        using var directionsInputBuffer = GetOrAllocateBuffer(backend, contiguousDirections);

        var positionsBuffer = AllocateOutputBuffer(backend, checked(totalSamples * 3));
        var directionsBuffer = AllocateOutputBuffer(backend, checked(totalSamples * 3));
        var maskBuffer = AllocateOutputBuffer(backend, totalSamples);
        var tValuesBuffer = AllocateOutputBuffer(backend, totalSamples);
        try
        {
            static float Scalar(T value) => (float)(object)value!;
            lock (_occupancyBufferCacheGate)
            {
                IGpuBuffer occupancyBuffer = GetOrCreateOccupancyBuffer(backend, occupancyBitfield);
                geometry.SampleRaysWithOccupancy(
                    originsBuffer.Buffer, directionsInputBuffer.Buffer, occupancyBuffer,
                    positionsBuffer.Buffer, directionsBuffer.Buffer, maskBuffer.Buffer,
                    tValuesBuffer.Buffer, numRays, occupancyBitfield.Length, gridSize, maxSamples,
                    Scalar(sceneBoundsMin[0]), Scalar(sceneBoundsMin[1]), Scalar(sceneBoundsMin[2]),
                    Scalar(sceneBoundsMax[0]), Scalar(sceneBoundsMax[1]), Scalar(sceneBoundsMax[2]),
                    Scalar(nearBound), Scalar(farBound));
            }

            var positions = DeferTensorResult<T>(backend, positionsBuffer.Buffer,
                totalSamples * 3, new[] { totalSamples, 3 });
            positionsBuffer.RelinquishOwnership();
            var directions = DeferTensorResult<T>(backend, directionsBuffer.Buffer,
                totalSamples * 3, new[] { totalSamples, 3 });
            directionsBuffer.RelinquishOwnership();
            var validMask = DeferTensorResult<bool>(backend, maskBuffer.Buffer,
                totalSamples, new[] { totalSamples });
            maskBuffer.RelinquishOwnership();
            var tValues = DeferTensorResult<T>(backend, tValuesBuffer.Buffer,
                totalSamples, new[] { numRays, maxSamples });
            tValuesBuffer.RelinquishOwnership();
            return (positions, directions, validMask, tValues);
        }
        catch (Exception)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.SampleRaysWithOccupancy(
                rayOrigins, rayDirections, occupancyBitfield, gridSize,
                sceneBoundsMin, sceneBoundsMax, nearBound, farBound, maxSamples);
        }
        finally
        {
            positionsBuffer.Dispose();
            directionsBuffer.Dispose();
            maskBuffer.Dispose();
            tValuesBuffer.Dispose();
        }
    }

    // #775: 3D Gaussian-splat covariance on the new gaussian_covariance kernel. rotations [N,4]
    // (quaternion w,x,y,z), scales [N,3] -> covariances [N,6] upper triangular of R*S^2*R^T. Gather
    // over gaussians; mirrors GaussianSplattingOperations. Tape/GraphMode/non-float defer to the base.
    Tensor<T> IEngine.ComputeGaussianCovariance<T>(Tensor<T> rotations, Tensor<T> scales)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || rotations.Rank != 2 || scales.Rank != 2
            || rotations.Shape._dims[1] != 4 || scales.Shape._dims[1] != 3
            || rotations.Shape._dims[0] != scales.Shape._dims[0]
            || !TryGetBackend(out var backend) || backend is not IGaussianSplatKernels gpu)
            return base.ComputeGaussianCovariance(rotations, scales);
        try
        {
            int n = rotations.Shape._dims[0];
            int outLen = n * 6;
            using var rotBuf = GetOrAllocateBuffer(backend, rotations);
            using var scaleBuf = GetOrAllocateBuffer(backend, scales);
            var outBuf = AllocateOutputBuffer(backend, outLen);
            try
            {
                gpu.GaussianCovariance(rotBuf.Buffer, scaleBuf.Buffer, outBuf.Buffer, n);
                var arr = FinishGpuOp<T>(backend, outBuf, outLen);
                return new Tensor<T>(arr, new[] { n, 6 });
            }
            catch { outBuf.Dispose(); throw; }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("Scalar", capabilityGap); return base.ComputeGaussianCovariance(rotations, scales); }
    }

    // #775: spherical-harmonics color eval on the new spherical_harmonics kernel. shCoefficients
    // [N,basisCount,numChannels], viewDirections [N or 1,3] -> [N,numChannels]. Gather over N*channels.
    Tensor<T> IEngine.EvaluateSphericalHarmonics<T>(Tensor<T> shCoefficients, Tensor<T> viewDirections, int degree)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || shCoefficients.Rank != 3 || viewDirections.Rank != 2 || degree < 0 || degree > 3
            || viewDirections.Shape._dims[1] != 3
            || !TryGetBackend(out var backend) || backend is not IGaussianSplatKernels gpu)
            return base.EvaluateSphericalHarmonics(shCoefficients, viewDirections, degree);
        int n = shCoefficients.Shape._dims[0];
        int basisCount = shCoefficients.Shape._dims[1];
        int numChannels = shCoefficients.Shape._dims[2];
        int dirRows = viewDirections.Shape._dims[0];
        if (basisCount != (degree + 1) * (degree + 1) || (dirRows != n && dirRows != 1))
            return base.EvaluateSphericalHarmonics(shCoefficients, viewDirections, degree);
        try
        {
            int broadcastDir = dirRows == 1 ? 1 : 0;
            int outLen = n * numChannels;
            using var shBuf = GetOrAllocateBuffer(backend, shCoefficients);
            using var dirBuf = GetOrAllocateBuffer(backend, viewDirections);
            var outBuf = AllocateOutputBuffer(backend, outLen);
            try
            {
                gpu.SphericalHarmonics(shBuf.Buffer, dirBuf.Buffer, outBuf.Buffer, n, basisCount, numChannels, degree, broadcastDir);
                var arr = FinishGpuOp<T>(backend, outBuf, outLen);
                return new Tensor<T>(arr, new[] { n, numChannels });
            }
            catch { outBuf.Dispose(); throw; }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("Scalar", capabilityGap); return base.EvaluateSphericalHarmonics(shCoefficients, viewDirections, degree); }
    }

    // #775: SH backward w.r.t. coefficients on the spherical_harmonics_backward kernel -> shGrad
    // [N,basisCount,numChannels]. clamp01 derivative masks the gradient where the pre-clamp color left [0,1].
    Tensor<T> IEngine.EvaluateSphericalHarmonicsBackward<T>(Tensor<T> shCoefficients, Tensor<T> viewDirections, int degree, Tensor<T> outputGradient)
    {
        using var __gpuOp = EnterGpuOp();
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || shCoefficients.Rank != 3 || viewDirections.Rank != 2 || outputGradient.Rank != 2
            || degree < 0 || degree > 3 || viewDirections.Shape._dims[1] != 3
            || !TryGetBackend(out var backend) || backend is not IGaussianSplatKernels gpu)
            return base.EvaluateSphericalHarmonicsBackward(shCoefficients, viewDirections, degree, outputGradient);
        int n = shCoefficients.Shape._dims[0];
        int basisCount = shCoefficients.Shape._dims[1];
        int numChannels = shCoefficients.Shape._dims[2];
        int dirRows = viewDirections.Shape._dims[0];
        if (basisCount != (degree + 1) * (degree + 1) || (dirRows != n && dirRows != 1)
            || outputGradient.Shape._dims[0] != n || outputGradient.Shape._dims[1] != numChannels)
            return base.EvaluateSphericalHarmonicsBackward(shCoefficients, viewDirections, degree, outputGradient);
        try
        {
            int broadcastDir = dirRows == 1 ? 1 : 0;
            int outLen = n * basisCount * numChannels;
            using var shBuf = GetOrAllocateBuffer(backend, shCoefficients);
            using var dirBuf = GetOrAllocateBuffer(backend, viewDirections);
            using var gradBuf = GetOrAllocateBuffer(backend, outputGradient);
            var outBuf = AllocateOutputBuffer(backend, outLen);
            try
            {
                gpu.SphericalHarmonicsBackward(shBuf.Buffer, dirBuf.Buffer, gradBuf.Buffer, outBuf.Buffer, n, basisCount, numChannels, degree, broadcastDir);
                var arr = FinishGpuOp<T>(backend, outBuf, outLen);
                return new Tensor<T>(arr, new[] { n, basisCount, numChannels });
            }
            catch { outBuf.Dispose(); throw; }
        }
        catch (NotSupportedException capabilityGap) { GpuLaunchProbe.OnFallback("Scalar", capabilityGap); return base.EvaluateSphericalHarmonicsBackward(shCoefficients, viewDirections, degree, outputGradient); }
    }

    // #775: GNN scatter-add (index_add) along dim 0 on the new scatter_add_rows kernel (gather over the
    // output, no atomics; ascending source-row order matches CpuEngine bit-for-bit). Only the dim-0 case
    // with an explicit outputSize and a long-enough index is taken; everything else defers to the base.
    Tensor<T> IEngine.ScatterAdd<T>(Tensor<T> source, Tensor<int> indices, int dim, int? outputSize)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        int actualDim = dim < 0 ? source.Rank + dim : dim;
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || source.Rank < 1 || actualDim != 0 || !outputSize.HasValue || outputSize.Value <= 0
            || indices.Length < source.Shape._dims[0]
            || !TryGetBackend(out var backend) || backend is not IResidentIndexBackend indexBackend)
            return base.ScatterAdd(source, indices, dim, outputSize);
        try
        {
            int srcDimSize = source.Shape._dims[0];
            int innerSize = source.Length / srcDimSize;
            int outDimSize = outputSize.Value;
            int outLen = outDimSize * innerSize;
            var outShape = source.Shape.ToArray();
            outShape[0] = outDimSize;
            using var srcBuf = GetOrAllocateBuffer(backend, source);
            using var idxBuf = GetOrAllocateInt32IndexBuffer(backend, indices);
            return DispatchDeferredGpuOp<T>(backend, outLen, outShape, result =>
                indexBackend.ScatterAddRows(srcBuf.Buffer, idxBuf.Buffer, result,
                    srcDimSize, innerSize, outDimSize));
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.ScatterAdd(source, indices, dim, outputSize);
        }
    }

    // #775: GNN scatter-max along dim 0. One device thread owns each output cell and scans source
    // rows in ascending order, so strict greater-than preserves CPU first-on-ties behavior.
    Tensor<T> IEngine.ScatterMax<T>(Tensor<T> source, Tensor<int> indices, out Tensor<int>? argmax, int dim, int? outputSize)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousOutput);

        int actualDim = dim < 0 ? source.Rank + dim : dim;
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || source.Rank < 1 || actualDim != 0 || !outputSize.HasValue || outputSize.Value <= 0
            || indices.Length < source.Shape._dims[0]
            || !TryGetBackend(out var backend) || backend is not IResidentIndexBackend indexBackend)
            return base.ScatterMax(source, indices, out argmax, dim, outputSize);
        try
        {
            int srcDimSize = source.Shape._dims[0];
            int innerSize = source.Length / srcDimSize;
            int outDimSize = outputSize.Value;
            int outLen = outDimSize * innerSize;
            var outShape = source.Shape.ToArray();
            outShape[0] = outDimSize;
            using var srcBuf = GetOrAllocateBuffer(backend, source);
            using var idxBuf = GetOrAllocateInt32IndexBuffer(backend, indices);
            using var outBuf = AllocateOutputBuffer(backend, outLen);
            using var argmaxBuf = AllocateOutputBuffer(backend, outLen);
            indexBackend.ScatterMaxWithArgmaxRows(srcBuf.Buffer, idxBuf.Buffer,
                outBuf.Buffer, argmaxBuf.Buffer, srcDimSize, innerSize, outDimSize);
            var result = DeferTensorResult<T>(backend, outBuf.Buffer, outLen, outShape);
            outBuf.RelinquishOwnership();
            argmax = DeferTensorResult<int>(backend, argmaxBuf.Buffer, outLen, outShape);
            argmaxBuf.RelinquishOwnership();
            return result;
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.ScatterMax(source, indices, out argmax, dim, outputSize);
        }
    }

    // #775: GNN scatter-softmax on the scatter_softmax_rows kernel (softmax within each index-group;
    // output keeps the source shape; invalid group -> 0). Non-dim-0 / tape / GraphMode defer to base.
    Tensor<T> IEngine.ScatterSoftmax<T>(Tensor<T> source, Tensor<int> indices, int dim, int? outputSize)
    {
        using var __gpuOp = EnterGpuOp();
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);

        int actualDim = dim < 0 ? source.Rank + dim : dim;
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || source.Rank < 1 || actualDim != 0 || !outputSize.HasValue || outputSize.Value <= 0
            || indices.Length < source.Shape._dims[0]
            || !TryGetBackend(out var backend) || backend is not IResidentIndexBackend indexBackend)
            return base.ScatterSoftmax(source, indices, dim, outputSize);
        try
        {
            int srcDimSize = source.Shape._dims[0];
            int innerSize = source.Length / srcDimSize;
            int numGroups = outputSize.Value;
            int outLen = source.Length;
            using var srcBuf = GetOrAllocateBuffer(backend, source);
            using var idxBuf = GetOrAllocateInt32IndexBuffer(backend, indices);
            return DispatchDeferredGpuOp<T>(backend, outLen, source.Shape.ToArray(), result =>
                indexBackend.ScatterSoftmaxRows(srcBuf.Buffer, idxBuf.Buffer, result,
                    srcDimSize, innerSize, numGroups));
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.ScatterSoftmax(source, indices, dim, outputSize);
        }
    }

    // #775: ScatterAdd backward = gather on the scatter_add_backward_rows kernel. Dim-0 float; else base.
    Tensor<T> IEngine.ScatterAddBackward<T>(Tensor<T> gradOutput, Tensor<int> indices, int[] sourceShape, int dim)
    {
        using var __gpuOp = EnterGpuOp();
        int actualDim = dim < 0 ? sourceShape.Length + dim : dim;
        int srcDimSize = sourceShape.Length > 0 ? sourceShape[0] : 0;
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || sourceShape.Length < 1 || actualDim != 0 || gradOutput.Rank < 1 || srcDimSize <= 0
            || indices.Length < srcDimSize
            || !TryGetBackend(out var backend) || backend is not IResidentIndexBackend indexBackend)
            return base.ScatterAddBackward(gradOutput, indices, sourceShape, dim);
        try
        {
            int srcLen = 1; for (int i = 0; i < sourceShape.Length; i++) srcLen *= sourceShape[i];
            int innerSize = srcLen / srcDimSize;
            int outDimSize = gradOutput.Shape._dims[0];
            using var goBuf = GetOrAllocateBuffer(backend, gradOutput);
            using var idxBuf = GetOrAllocateInt32IndexBuffer(backend, indices);
            return DispatchDeferredGpuOp<T>(backend, srcLen, (int[])sourceShape.Clone(), output =>
                indexBackend.ScatterAddBackwardRows(
                    goBuf.Buffer, idxBuf.Buffer, output, srcDimSize, innerSize, outDimSize));
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.ScatterAddBackward(gradOutput, indices, sourceShape, dim);
        }
    }

    // #775: ScatterMean backward = gather / count on the scatter_mean_backward_rows kernel.
    Tensor<T> IEngine.ScatterMeanBackward<T>(Tensor<T> gradOutput, Tensor<int> indices, Tensor<int> counts, int[] sourceShape, int dim)
    {
        using var __gpuOp = EnterGpuOp();
        int actualDim = dim < 0 ? sourceShape.Length + dim : dim;
        int srcDimSize = sourceShape.Length > 0 ? sourceShape[0] : 0;
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || sourceShape.Length < 1 || actualDim != 0 || gradOutput.Rank < 1 || srcDimSize <= 0
            || indices.Length < srcDimSize
            || !TryGetBackend(out var backend) || backend is not IResidentIndexBackend indexBackend)
            return base.ScatterMeanBackward(gradOutput, indices, counts, sourceShape, dim);
        try
        {
            int srcLen = 1; for (int i = 0; i < sourceShape.Length; i++) srcLen *= sourceShape[i];
            int innerSize = srcLen / srcDimSize;
            int outDimSize = gradOutput.Shape._dims[0];
            if (counts.Length < outDimSize)
                return base.ScatterMeanBackward(gradOutput, indices, counts, sourceShape, dim);
            using var goBuf = GetOrAllocateBuffer(backend, gradOutput);
            using var idxBuf = GetOrAllocateInt32IndexBuffer(backend, indices);
            using var cntBuf = GetOrAllocateInt32IndexBuffer(backend, counts);
            return DispatchDeferredGpuOp<T>(backend, srcLen, (int[])sourceShape.Clone(), output =>
                indexBackend.ScatterMeanBackwardRows(
                    goBuf.Buffer, idxBuf.Buffer, cntBuf.Buffer, output,
                    srcDimSize, innerSize, outDimSize));
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.ScatterMeanBackward(gradOutput, indices, counts, sourceShape, dim);
        }
    }

    // #775: ScatterMax backward on the scatter_max_backward_rows kernel (route each output's grad to its
    // argmax source row). Dim-0 float; else base.
    Tensor<T> IEngine.ScatterMaxBackward<T>(Tensor<T> gradOutput, Tensor<int> argmax, int[] sourceShape, int dim)
    {
        using var __gpuOp = EnterGpuOp();
        int actualDim = dim < 0 ? sourceShape.Length + dim : dim;
        int srcDimSize = sourceShape.Length > 0 ? sourceShape[0] : 0;
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || sourceShape.Length < 1 || actualDim != 0 || gradOutput.Rank < 1 || srcDimSize <= 0
            || !TryGetBackend(out var backend) || backend is not IResidentIndexBackend indexBackend)
            return base.ScatterMaxBackward(gradOutput, argmax, sourceShape, dim);
        try
        {
            int srcLen = 1; for (int i = 0; i < sourceShape.Length; i++) srcLen *= sourceShape[i];
            int innerSize = srcLen / srcDimSize;
            int outDimSize = gradOutput.Shape._dims[0];
            if (argmax.Length < outDimSize * innerSize)
                return base.ScatterMaxBackward(gradOutput, argmax, sourceShape, dim);
            using var goBuf = GetOrAllocateBuffer(backend, gradOutput);
            using var amBuf = GetOrAllocateInt32IndexBuffer(backend, argmax);
            return DispatchDeferredGpuOp<T>(backend, srcLen, (int[])sourceShape.Clone(), output =>
                indexBackend.ScatterMaxBackwardRows(
                    goBuf.Buffer, amBuf.Buffer, output, srcDimSize, innerSize, outDimSize));
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.ScatterMaxBackward(gradOutput, argmax, sourceShape, dim);
        }
    }

    // #775: ScatterSoftmax backward (softmax jacobian per index-group) on scatter_softmax_backward_rows.
    // The kernel groups directly by index equality, so no host max-index scan is required.
    Tensor<T> IEngine.ScatterSoftmaxBackward<T>(Tensor<T> gradOutput, Tensor<T> output, Tensor<int> indices, int dim)
    {
        using var __gpuOp = EnterGpuOp();
        int actualDim = dim < 0 ? output.Rank + dim : dim;
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive || typeof(T) != typeof(float)
            || output.Rank < 1 || actualDim != 0 || gradOutput.Length != output.Length
            || indices.Length < output.Shape._dims[0]
            || !TryGetBackend(out var backend) || backend is not IResidentIndexBackend indexBackend)
            return base.ScatterSoftmaxBackward(gradOutput, output, indices, dim);
        try
        {
            int srcDimSize = output.Shape._dims[0];
            int innerSize = output.Length / srcDimSize;
            int outLen = output.Length;
            using var goBuf = GetOrAllocateBuffer(backend, gradOutput);
            using var outBufIn = GetOrAllocateBuffer(backend, output);
            using var idxBuf = GetOrAllocateInt32IndexBuffer(backend, indices);
            return DispatchDeferredGpuOp<T>(backend, outLen, output.Shape.ToArray(), result =>
                indexBackend.ScatterSoftmaxBackwardRows(goBuf.Buffer, outBufIn.Buffer, idxBuf.Buffer,
                    result, srcDimSize, innerSize, int.MaxValue));
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return base.ScatterSoftmaxBackward(gradOutput, output, indices, dim);
        }
    }

    // #775: whole-tensor mean (output [1]) via the GPU-resident ReduceMean over all axes.
    Tensor<T> IEngine.TensorMeanDiff<T>(Tensor<T> tensor)
    {
        if (IsTapeActive<T>() || Compilation.GraphMode.IsActive)
            return base.TensorMeanDiff(tensor);
        var allAxes = new int[tensor.Rank];
        for (int i = 0; i < tensor.Rank; i++) allAxes[i] = i;
        return ReduceMean(tensor, allAxes, keepDims: false).Reshape(new[] { 1 });
    }

}
