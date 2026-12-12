// Copyright (c) CrowdTrainer LLC. All rights reserved.
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    /// <inheritdoc/>
    public virtual Tensor<T> TensorLookupTableGemv<T>(
        Tensor<T> input,
        Tensor<byte> packedIndices,
        Tensor<T> codebook,
        Tensor<T> rowScales,
        int outFeatures,
        int inFeatures,
        int vecDim = 1)
    {
        ValidateLookupTableGemv(input, packedIndices, codebook, rowScales, outFeatures, inFeatures, vecDim,
            out int numGroups, out int codebookSize, out bool rank2Input);

        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HostBoundary);

        var outShape = rank2Input ? new[] { 1, outFeatures } : new[] { outFeatures };
        var output = new Tensor<T>(outShape);

        var inputContig = input.IsContiguous ? input : input.Contiguous();
        var indicesContig = packedIndices.IsContiguous ? packedIndices : packedIndices.Contiguous();
        var codebookContig = codebook.IsContiguous ? codebook : codebook.Contiguous();
        var scalesContig = rowScales.IsContiguous ? rowScales : rowScales.Contiguous();

        using var idxLease = indicesContig.Lease();

        var outArr = output.GetDataArray();
        if (outArr is float[] outFloat
            && (object)inputContig.ReadFlattened() is ReadOnlyMemory<float> inFloatMem
            && (object)codebookContig.ReadFlattened() is ReadOnlyMemory<float> cbFloatMem
            && (object)scalesContig.ReadFlattened() is ReadOnlyMemory<float> scFloatMem)
        {
            LookupTableGemvFloat(
                inFloatMem.Span,
                idxLease.Span,
                cbFloatMem.Span,
                scFloatMem.Span,
                outFloat.AsSpan(0, outFeatures),
                outFeatures, inFeatures, numGroups, codebookSize, vecDim);
        }
        else if (outArr is double[] outDouble
            && (object)inputContig.ReadFlattened() is ReadOnlyMemory<double> inDoubleMem
            && (object)codebookContig.ReadFlattened() is ReadOnlyMemory<double> cbDoubleMem
            && (object)scalesContig.ReadFlattened() is ReadOnlyMemory<double> scDoubleMem)
        {
            LookupTableGemvDouble(
                inDoubleMem.Span,
                idxLease.Span,
                cbDoubleMem.Span,
                scDoubleMem.Span,
                outDouble.AsSpan(0, outFeatures),
                outFeatures, inFeatures, numGroups, codebookSize, vecDim);
        }
        else
        {
            using var inLease = inputContig.Lease();
            using var cbLease = codebookContig.Lease();
            using var scLease = scalesContig.Lease();
            if (IsLowPrecisionFloat<T>())
            {
                LookupTableGemvLowPrecision(
                    inLease.Span, idxLease.Span, cbLease.Span, scLease.Span,
                    outArr.AsSpan(), outFeatures, inFeatures, numGroups, codebookSize, vecDim);
            }
            else
            {
                LookupTableGemvGeneric(
                    inLease.Span, idxLease.Span, cbLease.Span, scLease.Span,
                    outArr.AsSpan(), outFeatures, inFeatures, numGroups, codebookSize, vecDim);
            }
        }

        return output;
    }

    internal static void ValidateLookupTableGemv<T>(
        Tensor<T> input,
        Tensor<byte> packedIndices,
        Tensor<T> codebook,
        Tensor<T> rowScales,
        int outFeatures,
        int inFeatures,
        int vecDim,
        out int numGroups,
        out int codebookSize,
        out bool rank2Input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (packedIndices is null) throw new ArgumentNullException(nameof(packedIndices));
        if (codebook is null) throw new ArgumentNullException(nameof(codebook));
        if (rowScales is null) throw new ArgumentNullException(nameof(rowScales));
        if (outFeatures < 1) throw new ArgumentOutOfRangeException(nameof(outFeatures), outFeatures, "outFeatures must be >= 1.");
        if (inFeatures < 1) throw new ArgumentOutOfRangeException(nameof(inFeatures), inFeatures, "inFeatures must be >= 1.");
        if (vecDim < 1) throw new ArgumentOutOfRangeException(nameof(vecDim), vecDim, "vecDim must be >= 1.");

        if (GradientTape<T>.Current is not null && !NoGradScope<T>.IsSuppressed)
        {
            throw new NotSupportedException(
                "TensorLookupTableGemv does not support gradient tape recording; wrap inference calls in a NoGradScope<T>.");
        }

        if (input.Rank == 1)
        {
            if (input._shape[0] != inFeatures)
                throw new ArgumentException($"Input shape [{input._shape[0]}] does not match inFeatures ({inFeatures}).", nameof(input));
            rank2Input = false;
        }
        else if (input.Rank == 2)
        {
            if (input._shape[0] != 1 || input._shape[1] != inFeatures)
                throw new ArgumentException($"2D input must have shape [1, {inFeatures}], got [{input._shape[0]}, {input._shape[1]}].", nameof(input));
            rank2Input = true;
        }
        else
        {
            throw new ArgumentException($"Input must have rank 1 or 2, got rank {input.Rank}.", nameof(input));
        }

        numGroups = checked((inFeatures + vecDim - 1) / vecDim);
        if (packedIndices.Rank != 2 || packedIndices._shape[0] != outFeatures || packedIndices._shape[1] != numGroups)
        {
            throw new ArgumentException(
                $"packedIndices must have shape [{outFeatures}, {numGroups}], got rank {packedIndices.Rank}.",
                nameof(packedIndices));
        }

        if (codebook.Rank == 2)
        {
            if (codebook._shape[1] != vecDim)
                throw new ArgumentException($"codebook second dimension ({codebook._shape[1]}) must equal vecDim ({vecDim}).", nameof(codebook));
            codebookSize = codebook._shape[0];
        }
        else if (codebook.Rank == 1 && vecDim == 1)
        {
            codebookSize = codebook._shape[0];
        }
        else
        {
            throw new ArgumentException($"codebook must have shape [codebookSize, {vecDim}].", nameof(codebook));
        }

        if (codebookSize < 1 || codebookSize > 256)
            throw new ArgumentOutOfRangeException(nameof(codebook), codebookSize, "codebookSize must be in [1, 256].");

        if (rowScales.Rank != 1 || rowScales._shape[0] != outFeatures)
            throw new ArgumentException($"rowScales must have shape [{outFeatures}].", nameof(rowScales));
    }

    private static void LookupTableGemvFloat(
        ReadOnlySpan<float> input,
        ReadOnlySpan<byte> packedIndices,
        ReadOnlySpan<float> codebook,
        ReadOnlySpan<float> rowScales,
        Span<float> output,
        int outFeatures, int inFeatures, int numGroups, int codebookSize, int vecDim)
    {
        int fullGroups = inFeatures / vecDim;
        for (int m = 0; m < outFeatures; m++)
        {
            float acc = 0f;
            int rowBase = m * numGroups;
            for (int t = 0; t < fullGroups; t++)
            {
                int idx = packedIndices[rowBase + t];
                if (idx >= codebookSize)
                    throw new ArgumentOutOfRangeException(nameof(packedIndices), idx, $"Codebook index {idx} out of range [0, {codebookSize}).");
                int cbBase = idx * vecDim;
                int kBase = t * vecDim;
                for (int d = 0; d < vecDim; d++)
                    acc += codebook[cbBase + d] * input[kBase + d];
            }
            if (fullGroups < numGroups)
            {
                int idx = packedIndices[rowBase + fullGroups];
                if (idx >= codebookSize)
                    throw new ArgumentOutOfRangeException(nameof(packedIndices), idx, $"Codebook index {idx} out of range [0, {codebookSize}).");
                int cbBase = idx * vecDim;
                int kStart = fullGroups * vecDim;
                int tail = inFeatures - kStart;
                for (int d = 0; d < tail; d++)
                    acc += codebook[cbBase + d] * input[kStart + d];
            }
            output[m] = acc * rowScales[m];
        }
    }

    private static void LookupTableGemvDouble(
        ReadOnlySpan<double> input,
        ReadOnlySpan<byte> packedIndices,
        ReadOnlySpan<double> codebook,
        ReadOnlySpan<double> rowScales,
        Span<double> output,
        int outFeatures, int inFeatures, int numGroups, int codebookSize, int vecDim)
    {
        int fullGroups = inFeatures / vecDim;
        for (int m = 0; m < outFeatures; m++)
        {
            double acc = 0.0;
            int rowBase = m * numGroups;
            for (int t = 0; t < fullGroups; t++)
            {
                int idx = packedIndices[rowBase + t];
                if (idx >= codebookSize)
                    throw new ArgumentOutOfRangeException(nameof(packedIndices), idx, $"Codebook index {idx} out of range [0, {codebookSize}).");
                int cbBase = idx * vecDim;
                int kBase = t * vecDim;
                for (int d = 0; d < vecDim; d++)
                    acc += codebook[cbBase + d] * input[kBase + d];
            }
            if (fullGroups < numGroups)
            {
                int idx = packedIndices[rowBase + fullGroups];
                if (idx >= codebookSize)
                    throw new ArgumentOutOfRangeException(nameof(packedIndices), idx, $"Codebook index {idx} out of range [0, {codebookSize}).");
                int cbBase = idx * vecDim;
                int kStart = fullGroups * vecDim;
                int tail = inFeatures - kStart;
                for (int d = 0; d < tail; d++)
                    acc += codebook[cbBase + d] * input[kStart + d];
            }
            output[m] = acc * rowScales[m];
        }
    }

    [ScalarKernel("Low-precision float types accumulate in FP32 and round once after row scaling.")]
    private static void LookupTableGemvLowPrecision<T>(
        ReadOnlySpan<T> input,
        ReadOnlySpan<byte> packedIndices,
        ReadOnlySpan<T> codebook,
        ReadOnlySpan<T> rowScales,
        Span<T> output,
        int outFeatures, int inFeatures, int numGroups, int codebookSize, int vecDim)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int fullGroups = inFeatures / vecDim;
        for (int m = 0; m < outFeatures; m++)
        {
            float acc = 0f;
            int rowBase = m * numGroups;
            for (int t = 0; t < fullGroups; t++)
            {
                int idx = packedIndices[rowBase + t];
                if (idx >= codebookSize)
                    throw new ArgumentOutOfRangeException(nameof(packedIndices), idx, $"Codebook index {idx} out of range [0, {codebookSize}).");
                int cbBase = idx * vecDim;
                int kBase = t * vecDim;
                for (int d = 0; d < vecDim; d++)
                    acc += ops.ToFloat(codebook[cbBase + d]) * ops.ToFloat(input[kBase + d]);
            }
            if (fullGroups < numGroups)
            {
                int idx = packedIndices[rowBase + fullGroups];
                if (idx >= codebookSize)
                    throw new ArgumentOutOfRangeException(nameof(packedIndices), idx, $"Codebook index {idx} out of range [0, {codebookSize}).");
                int cbBase = idx * vecDim;
                int kStart = fullGroups * vecDim;
                int tail = inFeatures - kStart;
                for (int d = 0; d < tail; d++)
                    acc += ops.ToFloat(codebook[cbBase + d]) * ops.ToFloat(input[kStart + d]);
            }
            output[m] = LowPrecisionFromFloat<T>(acc * ops.ToFloat(rowScales[m]));
        }
    }

    [ScalarKernel("Generic fallback for non-float/double T; float and double use specialized fast loops.")]
    private static void LookupTableGemvGeneric<T>(
        ReadOnlySpan<T> input,
        ReadOnlySpan<byte> packedIndices,
        ReadOnlySpan<T> codebook,
        ReadOnlySpan<T> rowScales,
        Span<T> output,
        int outFeatures, int inFeatures, int numGroups, int codebookSize, int vecDim)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int fullGroups = inFeatures / vecDim;
        for (int m = 0; m < outFeatures; m++)
        {
            T acc = ops.Zero;
            int rowBase = m * numGroups;
            for (int t = 0; t < fullGroups; t++)
            {
                int idx = packedIndices[rowBase + t];
                if (idx >= codebookSize)
                    throw new ArgumentOutOfRangeException(nameof(packedIndices), idx, $"Codebook index {idx} out of range [0, {codebookSize}).");
                int cbBase = idx * vecDim;
                int kBase = t * vecDim;
                for (int d = 0; d < vecDim; d++)
                    acc = ops.Add(acc, ops.Multiply(codebook[cbBase + d], input[kBase + d]));
            }
            if (fullGroups < numGroups)
            {
                int idx = packedIndices[rowBase + fullGroups];
                if (idx >= codebookSize)
                    throw new ArgumentOutOfRangeException(nameof(packedIndices), idx, $"Codebook index {idx} out of range [0, {codebookSize}).");
                int cbBase = idx * vecDim;
                int kStart = fullGroups * vecDim;
                int tail = inFeatures - kStart;
                for (int d = 0; d < tail; d++)
                    acc = ops.Add(acc, ops.Multiply(codebook[cbBase + d], input[kStart + d]));
            }
            output[m] = ops.Multiply(acc, rowScales[m]);
        }
    }
}
