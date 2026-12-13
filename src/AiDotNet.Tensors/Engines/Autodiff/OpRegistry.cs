using System.Runtime.CompilerServices;

namespace AiDotNet.Tensors.Engines.Autodiff;

/// <summary>
/// Static catalog classifying every IEngine Tensor-returning method as Differentiable,
/// NonDifferentiable, or Delegator. Used by TapeCompletenessTests to enforce that no
/// future op can silently skip gradient tape recording.
/// </summary>
/// <remarks>
/// <para>When adding a new Tensor-returning method to IEngine, you MUST add it to exactly
/// one of the three sets below. The TapeCompletenessTests reflection test will fail CI
/// if any method is unclassified.</para>
/// </remarks>
internal static class OpRegistry
{
    /// <summary>
    /// Ops that have DifferentiableOps.Record* calls and BackwardFunction delegates.
    /// These participate in gradient computation when a tape is active.
    /// </summary>
    internal static readonly HashSet<string> DifferentiableOps = new(StringComparer.Ordinal)
    {
        "LstmCellFromGates",
        // Batched tridiagonal solve: backward is the transposed solve plus the band of -g x^T (CpuEngine.TridiagonalSolve)
        "TensorTridiagonalSolve",
        // Fused GRU sequence: one node, fused BPTT on the host and the device (#1568)
        "GruSequenceForward",
        // Sparse multi-head graph attention: one node, fused CSR forward/backward on the host and the device
        "GraphAttentionCsr",

        // Tensor-level unary maths with their own backward (CpuEngine.ElementwiseExtra)
        "TensorAcosh", "TensorAsinh", "TensorExp2", "TensorExpm1", "TensorLog10", "TensorLog1p", "TensorLog2",
        "TensorRsqrt", "TensorTan", "TensorTrunc",
        // Activations and index-map ops with their own backward (CpuEngine.TorchMisc)
        "TensorCelu", "TensorHardtanh", "TensorLogSigmoid", "TensorSoftsign",
        // Soft-shrink records its own node: the gradient is the |x| > lambda mask (CpuEngine, DirectGpuTensorEngine)
        "TensorSoftShrink",
        "TensorRrelu", "TensorMsort", "TensorDiagflat", "TensorDiagonalScatter",
        // Model-level ops with their own backward (CpuEngine.TorchModelOps): CRF log-partition (forward-backward),
        // fake quantization (range-masked straight-through), surrogate spikes, top-k routing softmax, time
        // embeddings, and the fused-activation kernels as standalone activations
        "TensorCrfForward", "TensorFakeQuantize", "TensorSurrogateSpike", "TensorTopKSoftmax",
        "TensorSinusoidalTimeEmbedding", "TensorLisht", "TensorBentIdentity", "TensorGaussian",
        "TensorScaledTanh", "TensorThresholdedRelu", "TensorIsru", "TensorSqrbf",

        // Window pooling with its own backward: max routes to the argmax, average splits, Lp scales by
        // (x/y)^(p-1); unpooling is an index map (CpuEngine.TorchPool)
        "TensorAdaptiveAvgPool1D", "TensorAdaptiveAvgPool3D", "TensorAdaptiveMaxPool1D", "TensorAdaptiveMaxPool3D",
        "TensorAdaptiveMaxPoolWithIndices", "TensorMaxPool1DWithIndices", "TensorLpPool", "TensorFractionalMaxPool",
        "TensorMaxUnpool",

        // Volumetric grid sampling with input and grid adjoints (CpuEngine.TorchGridSample)
        "TensorGridSample3D",

        // Quantiles: backward to the two order statistics read (CpuEngine.TorchCreation)
        "TensorQuantile", "TensorNanQuantile",
        // Normalized block Fast Walsh-Hadamard Transform: self-adjoint orthogonal butterfly (CpuEngine.FastWalshHadamard)
        "TensorFastWalshHadamard",
        // Lookup-table GEMV: linear in the input, the codebook and the row scales; the byte indices are structural
        // (CpuEngine.LookupTableGemv)
        "TensorLookupTableGemv",

        // torch.special / element-wise parity ops (backward from the derivative, CpuEngine.TorchSpecial)
        "TensorErf", "TensorLogit", "TensorSinc", "TensorDeg2Rad",
        "TensorRad2Deg", "TensorFmax", "TensorFmin", "TensorIgamma",
        "TensorIgammac", "TensorMvlgamma", "TensorEntr", "TensorErfcx",
        "TensorNdtr", "TensorLogNdtr", "TensorNdtri", "TensorBesselJ0",
        "TensorBesselJ1", "TensorBesselY0", "TensorBesselY1", "TensorModifiedBesselI0",
        "TensorModifiedBesselI1", "TensorModifiedBesselK0", "TensorModifiedBesselK1", "TensorScaledModifiedBesselK0",
        "TensorScaledModifiedBesselK1", "TensorSphericalBesselJ0", "TensorAiryAi",

        // Arithmetic
        "TensorAdd", "TensorSubtract", "TensorMultiply", "TensorDivide",
        "TensorNegate", "TensorAbs", "TensorSign",
        "TensorMultiplyScalar", "TensorDivideScalar", "TensorAddScalar", "TensorSubtractScalar",
        "TensorAddMany", "TensorMultiplyMany", "TensorAddScaled",
        "TensorBroadcastAdd", "TensorBroadcastSubtract", "TensorBroadcastMultiply", "TensorBroadcastDivide",
        "TensorMax", "TensorMin", "TensorClamp",

        // Math
        "TensorExp", "TensorLog", "TensorSqrt", "TensorPower", "TensorPowerTensor",
        "TensorSin", "TensorCos", "TensorCosh", "TensorSinh",
        "TensorAsin", "TensorAcos", "TensorAtan", "TensorAtan2", "TensorAtanh",
        "TensorFrac", "TensorPow",

        // Matrix
        "TensorMatMul", "TensorMatMulTransposed", "BatchMatMul", "TensorOuterProduct", "TensorBatchOuterProduct", "TensorOuter",

        // Activations
        "ReLU", "Sigmoid", "Tanh", "GELU", "LeakyReLU", "Swish", "Mish",
        "Softplus", "SELU", "ELU", "HardSigmoid", "HardSwish", "ReLU6",
        "Softmax", "LogSoftmax", "TensorSoftmaxRows",
        "GLU", "Sparsemax", "TaylorSoftmax",

        // Shape
        "Reshape", "TensorTranspose", "TensorPermute", "TensorSqueeze", "TensorExpandDims",
        "TensorFlatten", "TensorSlice", "TensorSliceAxis", "TensorNarrow",
        "TensorConcatenate", "Concat", "TensorSplit", "TensorStack",
        "TensorTile", "TensorDiagonal",

        // Reduction
        "ReduceSum", "ReduceMean", "ReduceMax", "ReduceMaxWithTensorIndices", "ReduceLogVariance",
        "TensorMean", "Std", "Var",

        // Pooling
        "MaxPool2D", "AvgPool2D", "MaxPool2DWithIndices", "MaxPool2DWithTensorIndices",
        "MaxPool3DWithIndices", "MaxPool3DWithTensorIndices", "AvgPool3D",
        "MaxPool1D", "AvgPool1D",
        "AdaptiveAvgPool2D", "AdaptiveMaxPool2D",

        // Convolution
        "Conv2D", "Conv1D", "Conv3D",
        "DepthwiseConv2D", "DepthwiseConv1D", "ConvTranspose2D", "ConvTranspose3D", "LocallyConnectedConv2D",

        // Normalization
        // Weight normalization w = g * v / sqrt(sum(v^2) + eps): native VJP, composite under create-graph
        "TensorWeightNorm",
        "BatchNorm", "BatchNormAffine", "LayerNorm", "GroupNorm", "RMSNorm", "InstanceNorm",

        // Attention/Embedding
        "Embedding", "Dropout",
        "MultiHeadAttentionCore",   // fused kernel with its own backward on host float; GPU/other T compose recorded ops
        // Interleaved RoPE: orthogonal rotation, records with ApplyRoPEInterleavedBackward (inverse rotation).
        "ApplyRoPEInterleaved",
        "GridSample", "Unfold", "Fold", "ForwardSplat",

        // Spatial
        "Upsample", "Upsample3D", "PixelShuffle", "Crop", "Pad",
        "TensorCumSum", "TensorRepeatElements",

        // Scatter/Gather
        "Gather", "Scatter", "ScatterAdd", "ScatterMean", "ScatterMax", "ScatterSoftmax",
        "TensorScatter", "TensorTopK",
        "TensorIndexSelect", "TensorMaskedFill", "TensorMaskedSelect",

        // Parity-210 movement / cumulative / clamp
        "TensorRoll", "TensorFlip", "TensorRepeatInterleave",
        "TensorDot", "TensorVecDot", "TensorCross", "TensorMeshgrid",
        "TensorMultiDot", "TensorTrace", "TensorDiagEmbed", "TensorAddMM",
        "TensorCartesianProd", "TensorKron", "TensorInner",
        "TensorPDist", "TensorCDist", "TensorCosineSimilarity",
        "TensorFliplr", "TensorFlipud", "TensorRot90",
        "TensorSwapAxes", "TensorMoveDim",
        "TensorAtLeast1D", "TensorAtLeast2D", "TensorAtLeast3D",
        "TensorHStack", "TensorVStack", "TensorDStack",
        "TensorColumnStack", "TensorRowStack",
        "TensorHSplit", "TensorVSplit", "TensorDSplit",
        "TensorCumProd", "TensorCumMax", "TensorCumMin", "TensorLogCumSumExp",
        "TensorClampMin", "TensorClampMax", "TensorClampTensor",
        "TensorSelectScatter",

        // Parity-210 element-wise binary (forward only in v1; backward TBD)
        "TensorHypot", "TensorCopysign", "TensorFmod", "TensorRemainder",
        "TensorFloatPower", "TensorLdexp", "TensorNextAfter",
        "TensorLogAddExp", "TensorLogAddExp2",

        // Parity-210 special math (forward only in v1)
        "TensorErfc", "TensorXlogy", "TensorXlog1py",
        "TensorLgamma", "TensorDigamma",
        "TensorErfinv", "TensorI0", "TensorI1", "TensorI0e", "TensorI1e",
        "TensorFrexp", "TensorPolygamma",

        // Parity-210 sort / order stats (non-differentiable category below
        // also lists the scalar-returning ones; the tensor-returning ones
        // sit here as stubs with no backward).
        "TensorSort",

        // Parity-210 indexing family (forward only in v1).
        // TensorBroadcastTo deliberately omitted here — it's classified under
        // "composed from recorded sub-ops" below because our implementation
        // dispatches through Reshape or TensorAdd (both record
        // their own autograd steps), so it gets backward for free.
        "TensorIndexAdd", "TensorIndexFill", "TensorIndexCopy", "TensorIndexPut",
        "TensorGatherPacked", "TensorScatterPacked",
        "TensorMaskedScatter", "TensorScatterReduce",
        // TensorBroadcastTo belongs to the Delegator set below (composed
        // from Reshape / TensorAdd which record themselves) —
        // listing it here too tripped the duplicate-check in
        // TapeCompletenessTests.OpRegistry_HasNoDuplicates.
        "TensorExpandAs", "TensorBroadcastTensors",
        "TensorTake", "TensorTakeAlongDim", "TensorPut",
        "TensorBlockDiag", "TensorSliceScatter",

        // Parity-210 ops with autograd added in 2026-04
        "TensorTriu", "TensorTril",
        "TensorNanToNum",
        "TensorZeta", "TensorUnfold", "TensorPolygamma",
        "TensorFliplr", "TensorFlipud", "TensorRot90",
        "TensorSwapAxes", "TensorMoveDim",
        "TensorAtLeast1D", "TensorAtLeast2D", "TensorAtLeast3D",
        "TensorHStack", "TensorVStack", "TensorDStack",
        "TensorColumnStack", "TensorRowStack",
        "TensorCross", "TensorDiagEmbed",
        "TensorRoll", "TensorFlip", "TensorRepeatInterleave",
        "TensorCumProd", "TensorCumMax", "TensorCumMin", "TensorLogCumSumExp",
        "TensorHypot", "TensorCopysign", "TensorFmod", "TensorRemainder",
        "TensorFloatPower", "TensorLogAddExp", "TensorLogAddExp2",
        "TensorXlogy", "TensorXlog1py", "TensorLdexp",
        "TensorErfc", "TensorErfinv", "TensorLgamma", "TensorDigamma",
        "TensorI0", "TensorI1", "TensorI0e", "TensorI1e",
        "TensorKron", "TensorInner", "TensorAddMM", "TensorDot",
        "TensorCosineSimilarity", "TensorPDist", "TensorCDist",

        // Complex
        "TensorComplexMultiply", "TensorComplexConjugate", "TensorComplexMagnitude",
        "ComplexMagnitudeSquared",

        // Loss
        "TensorMSELoss", "TensorBCEWithLogitsLoss", "TensorCrossEntropyLoss",
        "TensorBinaryCrossEntropy", "TensorL1Loss", "TensorHuberLoss",
        "TensorKLDivLoss", "TensorNLLLoss", "TensorCTCLoss", "TensorSoftmaxCrossEntropy",
        "TensorDistillationKlCrossEntropy", "TensorSparseTopKTailDistillationLoss", "TensorTemperatureSoftmaxTopK",

        // Fused
        "FusedLinearReLU", "FusedLinearSigmoid", "FusedLinearTanh",
        "FusedLinearGELU", "FusedLinearSwish",

        // Fused RWKV-7 sequence kernel — records ONE tape node for the whole
        // recurrence via DifferentiableOps.RecordIfActive with a custom BPTT
        // backward (Rwkv7SequenceBackward), replacing the per-timestep tape
        // micro-ops. Differentiable (unlike the inference-only fused
        // LstmSequenceForward / MultiHeadAttentionForward primitives).
        "Rwkv7SequenceForward",

        // Fused forward+backward recurrence kernels for the LM family (#1464). Each records ONE tape
        // node for the whole recurrence via DifferentiableOps.RecordIfActive with a custom BPTT
        // backward, replacing the per-timestep tape micro-ops. All differentiable.
        "Rwkv4WkvForward",
        "MambaSelectiveScanForward",
        "ComplexDiagonalSsmScanForward",
        "MesaScanForward",
        "RoutedDiagonalSsmScanForward",
        "RgLruScanForward",
        "GlaScanForward",
        "AbcScanForward",
        "GatedDeltaNetScanForward",
        "XLstmScanForward",
        "Mamba2SsdScanForward",
        // Fused linear (LM head) + cross-entropy-with-logits — avoids materializing the [N, vocab]
        // logits on the tape for huge-vocab heads.
        "FusedLinearCrossEntropyWithLogits",
        // Fused linear readout + sparse Top-K + tail-bucket distillation loss, in row chunks.
        "FusedLinearSparseTopKTailDistillationLoss",

        // Signal
        "RFFT", "IRFFT", "FftGeneric",

        // Other differentiable ops
        "TensorWhere", "TensorTrilinearInterpolate",
        "RBFKernel", "OctonionMatMulTensor",
        "CosineSimilarity", "TensorReciprocal",
        "ScalarMinusTensor",
        "TensorConstantPad",
        "TensorCosineSimilarityLoss",
        "TensorUpsampleBilinear",

        // Vision Detection IoU family (Issue #217) — record through
        // DifferentiableOps.RecordBinary inside each CpuEngine.Detection.cs
        // method; backward is in BackwardFunctions<T>.*IouBackward.
        "BoxIou", "GeneralizedBoxIou", "DistanceBoxIou", "CompleteBoxIou",

        // Geometry / sampling (Issue #217) — backward wired in
        // BackwardFunctions<T>.{InterpolateBackward, PadNdBackward,
        // AffineGrid3DBackward}. InterpolateByScale is a delegator to
        // Interpolate.
        "Interpolate", "PadNd", "AffineGrid3D", "AffineGrid",

        // Vision RoI family (Issue #217 tail) — backward wired
        // in BackwardFunctions<T>.{RoIAlign,RoIPool,PsRoIAlign,PsRoIPool}Backward.
        "RoIAlign", "RoIPool", "PsRoIAlign", "PsRoIPool",

        // Audio element-wise / linear ops — backward wired.
        "Spectrogram", "AmplitudeToDB", "ComputeDeltas", "Resample",
        "ISTFT", "StftPhase",
        // STFT records one edge per out result (magnitude, phase) whose inputs are the waveform and the window
        // (BackwardFunctions<T>.StftMagnitudeBackward / StftPhaseOutputBackward), as torch.stft is differentiable.
        "STFT",
        // The complex transforms record one edge per out part, each with both input parts as inputs; the backward is
        // the adjoint transform (BackwardFunctions<T>.FftBackward), as torch.fft.fft/ifft/fft2/ifft2 are differentiable.
        "FFT", "IFFT", "FFT2D", "IFFT2D",

        // Mel spectrogram — |STFT|^2, mel filterbank matmul and the optional dB conversion are
        // all differentiable, so the op records one node with BackwardFunctions<T>.
        // MelSpectrogramBackward. Was previously misclassified as non-differentiable, which
        // silently zeroed the gradient for every mel-based objective.
        "MelSpectrogram",
    };

    /// <summary>
    /// Ops that are correctly non-differentiable — comparisons, constructors, backward helpers,
    /// random generators, masks, and explicit gradient stops.
    /// </summary>
    internal static readonly HashSet<string> NonDifferentiableOps = new(StringComparer.Ordinal)
    {
        // Decode steps that write their state in place (forward only, recorded under no-grad): the gated delta rule,
        // the causal convolution's history shift, and the decode cache append at a device-side position.
        "GatedDeltaNetStep", "CausalConv1dStep", "KvCacheAppend",
        // Numeric recurrences without a gradient: the branch-selected Fritsch-Carlson limiter, the CTC lattice variables
        // and posteriors (the CTC loss's own backward consumes the posteriors), and the discrete assignment
        "TensorFritschCarlsonLimit", "TensorCTCForwardBackward", "TensorCTCLabelPosteriors", "TensorLinearSumAssignment",
        // Scaled low-precision GEMMs: not differentiable, as torch's scaled_mm (CpuEngine.GroupedScaledMatMul)
        "TensorScaledMatMul", "TensorScaledGroupedMatMul",
        // Random draws, nonzero_static and unique(dim): constants (CpuEngine.TorchRandom)
        "TensorBernoulli", "TensorBinomial", "TensorPoisson", "TensorUniform",
        "TensorCauchy", "TensorExponential", "TensorGeometric", "TensorLogNormal",
        "TensorMultinomial", "TensorNonzeroStatic", "TensorUniqueDim",

        // Creation, random, window, index and truth-value ops: constants
        "TensorAll", "TensorAny", "TensorArange", "TensorRange",
        "TensorLogspace", "TensorZerosLike", "TensorOnesLike", "TensorFullLike",
        "TensorEmptyLike", "TensorRandLike", "TensorRandnLike", "TensorRandint",
        "TensorRandintLike", "TensorRandperm", "TensorHannWindow", "TensorHammingWindow",
        "TensorBlackmanWindow", "TensorBartlettWindow", "TensorKaiserWindow", "TensorTrilIndices",
        "TensorTriuIndices", "TensorUnravelIndex",

        // Comparisons, indicators, bitwise/integer ops and orthogonal polynomials (PyTorch defines no gradient)
        "TensorSignbit", "TensorIsPosInf", "TensorIsNegInf", "TensorIsReal",
        "TensorGreaterEqual", "TensorLessEqual", "TensorHeaviside", "TensorFloorDivide",
        "TensorGcd", "TensorLcm", "TensorBitwiseAnd", "TensorBitwiseOr",
        "TensorBitwiseXor", "TensorBitwiseNot", "TensorBitwiseLeftShift", "TensorBitwiseRightShift",
        "TensorChebyshevPolynomialT", "TensorChebyshevPolynomialU", "TensorChebyshevPolynomialV", "TensorChebyshevPolynomialW",
        "TensorShiftedChebyshevPolynomialT", "TensorShiftedChebyshevPolynomialU", "TensorShiftedChebyshevPolynomialV", "TensorShiftedChebyshevPolynomialW",
        "TensorHermitePolynomialH", "TensorHermitePolynomialHe", "TensorLaguerrePolynomialL", "TensorLegendrePolynomialP",

        // Comparison (return bool-like tensors, not differentiable)
        "TensorEquals", "TensorNotEquals", "TensorGreaterThan", "TensorLessThan",
        "TensorGreaterOrEqual", "TensorLessOrEqual",
        "TensorIsClose", "TensorAllClose", "TensorIsIn", "TensorAminmax",
        "TensorIsFinite", "TensorIsNan", "TensorIsInf",
        "TensorEqual", "TensorEq", "TensorEqScalar",
        "TensorLogicalAnd", "TensorLogicalOr", "TensorLogicalXor", "TensorLogicalNot",
        "TensorNonzero", "TensorCountNonzero",
        "TensorKthvalue", "TensorMedian", "TensorNanMedian", "TensorMode",
        "TensorUnique", "TensorUniqueConsecutive",
        "TensorUniqueWithInfo", "TensorUniqueConsecutiveWithInfo",
        "TensorSearchSorted", "TensorBucketize",
        "TensorHistogram", "TensorHistogramDD", "TensorBinCount", "TensorHistc",
        "TensorArgsort",

        // Constructors / initializers
        "TensorRandomUniform", "TensorRandomNormal", "TensorRandomUniformRange",
        "TensorEye", "TensorDiag", "TensorOneHot", "TensorLinspace",
        "TensorTriangularMask", "TensorDropoutMask",
        "PositionalEncoding", "CreateMelFilterbank", "CreateWindow",

        // Explicit gradient stop
        "StopGradient",

        // Stochastic (Gumbel uses STE)
        "GumbelSoftmax",
        // Categorical sampling returns discrete class indices drawn from the
        // probabilities, so no gradient flows back to them: the sample is a
        // step function of the input. Unlike GumbelSoftmax it records no tape
        // node and applies no straight-through estimator. Callers who need a
        // differentiable relaxation should use GumbelSoftmax instead.
        "TensorCategoricalSample",

        // Arbitrary user function (cannot auto-diff)
        "TensorMap",

        // In-place mutation semantics
        "TensorSetSlice",

        // Shape-splitting — each split output is a differentiable slice, but
        // the multi-tensor return type is currently treated as
        // non-differentiable at the tape level.
        "TensorTensorSplit",

        // NeRF/3D ops (typically not differentiated through in training)
        "VolumeRendering", "ImportanceSampling", "RasterizeGaussians",
        "EvaluateSphericalHarmonics", "ComputeGaussianCovariance",
        "MultiresolutionHashEncoding", "UpdateOccupancyGrid",

        // Backward helper methods (implementation details, not forward ops)
        "ReluBackward", "SigmoidBackward", "TanhBackward", "GeluBackward",
        "LeakyReluBackward", "SwishBackward", "MishBackward", "SoftplusBackward",
        "HardswishBackward", "SeluBackward", "HardsigmoidBackward", "Relu6Backward",
        "EluBackward", "ThresholdBackward", "ReciprocalBackward",
        "SoftmaxBackward", "TensorSoftmaxBackward",
        "GLUBackward", "GeGLUBackward", "SwiGLUBackward", "ReGLUBackward",
        "SparsemaxBackward", "TaylorSoftmaxBackward", "SphericalSoftmaxBackward",
        "GumbelSoftmaxBackward",
        "MaxPool2DBackward", "MaxPool2DBackwardWithTensorIndices", "AvgPool2DBackward",
        "MaxPool3DBackward", "MaxPool3DBackwardWithTensorIndices", "AvgPool3DBackward",
        "Conv1DBackwardInput", "Conv1DBackwardKernel",
        "Conv2DBackwardInput", "Conv2DBackwardKernel",
        "Conv3DBackwardInput", "Conv3DBackwardKernel",
        "ConvTranspose2DBackwardInput", "ConvTranspose2DBackwardKernel",
        "ConvTranspose3DBackwardInput", "ConvTranspose3DBackwardKernel",
        "DepthwiseConv2DBackwardInput", "DepthwiseConv2DBackwardKernel",
        "DepthwiseConv1DBackwardInput", "DepthwiseConv1DBackwardKernel",
        "LocallyConnectedConv2DBackwardInput", "LocallyConnectedConv2DBackwardWeights", "LocallyConnectedConv2DBackwardBias",
        "DeformableConv2DBackwardInput", "DeformableConv2DBackwardKernel",
        "DeformableConv2DBackwardOffset", "DeformableConv2DBackwardMask",
        "DeformableConv2DGroupedBackwardInput", "DeformableConv2DGroupedBackwardKernel",
        "DeformableConv2DGroupedBackwardOffset", "DeformableConv2DGroupedBackwardMask",
        "GridSampleBackwardInput", "GridSampleBackwardGrid",
        "ForwardSplatBackwardInput", "ForwardSplatBackwardFlow",
        "BatchNormBackward", "LayerNormBackward", "GroupNormBackward", "RMSNormBackward", "InstanceNormBackward",
        "DropoutBackward", "EmbeddingBackward",
        "ReduceMaxBackward", "ReduceMaxBackwardWithTensorIndices", "ReduceMeanBackward",
        "ReduceVarianceBackward", "ReduceLogVarianceBackward",
        "UpsampleBackward", "Upsample3DBackward",
        "CropBackward", "PadBackward", "PixelShuffleBackward",
        "ScatterAddBackward", "ScatterMeanBackward", "ScatterMaxBackward", "ScatterSoftmaxBackward",
        "RBFKernelBackward",
        "TensorBinaryCrossEntropyBackward", "TensorTrilinearInterpolateBackward",
        "TensorSquashBackward", "TensorEmbeddingLookupBackward",
        "CrossEntropyBackward", "MseBackward",
        "ScaledDotProductAttentionBackward", "FlashAttentionBackward",
        "GraphAttentionBackward", "GroupedQueryAttentionBackward",
        "FusedLinearBackward",
        "SpiralConvBackwardInput", "SpiralConvBackwardWeights", "SpiralConvBackwardBias",
        "DiffusionConvBackward",
        "PositionalEncodingBackward",
        "VolumeRenderingBackward", "RasterizeGaussiansBackward",
        "ComputeGaussianCovarianceBackward", "EvaluateSphericalHarmonicsBackward",
        "MultiresolutionHashEncodingBackward",
        "PReLUBackward",
        "TanhDerivative", "SigmoidDerivative", "ReLUDerivative",
        "VarBackward", "StdBackward",

        // Discrete / non-differentiable outputs
        "TensorArgMax", "TensorArgMin", "ArgSort",
        "GenerateSpiralIndices",

        // Signal processing.
        //
        // GriffinLim is an iterative phase-reconstruction ALGORITHM (60 fixed-point iterations
        // by default), not a single differentiable op.
        //
        // MelSpectrogram moved to DifferentiableOps — every stage of it is differentiable and
        // mel-based objectives need the gradient.
        //
        // ISTFT moved to DifferentiableOps as well (issue #905 item 2). It was classified here on
        // the grounds that synthesis is a reconstruction operator rather than a training-path op,
        // and that it is specifically NOT the adjoint of STFT analysis. The second point still
        // stands and is why BackwardFunctions keeps MagnitudeStftAdjoint separate; the first did
        // not survive contact with STFT-consistency objectives, which are defined across the
        // round trip and need the gradient through synthesis itself. IstftBackward is the genuine
        // transpose of overlap-add synthesis, derived there in full.
        "GriffinLim",

        // Ops that write their results into caller tensors. The FFT family and STFT once sat here on the claim that
        // out-parameter results cannot flow through the Record* helpers, which was false: each out result records as its
        // own edge. DifferentiableOpsGradCheckSweep.EveryNonDifferentiableOp_HasNoSmoothDerivative finite-differences
        // every op in this set and fails for one whose output moves smoothly with its input.
        "GroupNormInto", "ProjectGaussians3DTo2D",

        // Real/complex conversions (CpuEngine.TorchComplex); TensorAngle of a real input is piecewise constant,
        // so its derivative is zero wherever it exists, as in PyTorch
        "TensorReal", "TensorImag", "TensorComplex", "TensorViewAsReal", "TensorViewAsComplex", "TensorAngle",

        // Native Complex<T> operations (no backward functions implemented yet)
        "NativeComplexFFT", "NativeComplexIFFT", "NativeComplexIFFTReal",
        "NativeComplexMultiply", "NativeComplexConjugate",
        "NativeComplexScale", "NativeComplexAdd",
        "NativeComplexMagnitude", "NativeComplexMagnitudeSquared",
        "NativeComplexPhase", "NativeComplexFromPolar",
        "NativeComplexFFTComplex", "NativeComplexTopK",
        "NativeComplexCrossSpectral",
        "NativeComplexFFT2D", "NativeComplexIFFT2DReal",
        "NativeComplexFFTND", "NativeComplexIFFTNDReal",
        "NativeAnalyticSignal",
        "NativeNormalizeRows",
        "NativeComplexFFTSpan", "NativeComplexIFFTSpan", "NativeComplexFFTComplexSpan", "NativeComplexIFFTRealSpan",
        "NativeTanh", "NativeExp", "NativeAtan2", "NativeMagnitudeAndPhase",
        "NativeBispectrum", "NativeTrispectrum",
        "NativeBatchedCavityForward",
        "NativeMfccFeatures", "NativeWidebandFeatures", "NativePacFeatures",

        // Rounding (non-differentiable, STE would need explicit annotation)
        "TensorFloor", "TensorCeiling", "TensorRound",

        // Layout reorders (pure data movement, not a differentiable op —
        // any gradient propagates through the inverse layout reorder)
        "ReorderToNchwc", "ReorderToNchw",

        // Inference-only BatchNorm (training-mode BatchNorm uses the
        // separate BatchNormBackward path above)
        "BatchNormInference",

        // Inference-only fused sequence/attention/MLP primitives (#436, PR #437):
        // forward-only fast paths that throw on an active GradientTape. Training
        // keeps using the decomposed LSTMLayer / MultiHeadAttention / DenseLayer
        // paths, whose constituent ops (MatMul/Softmax/FusedLinear/etc.) record
        // normally — same precedent as BatchNormInference above.
        "LstmSequenceForward", "MultiHeadAttentionForward", "MlpForward",

        // Shape-changing fused output primitives (#499): forward/inference-only.
        // Under a tape the caller decomposes into per-layer ops (linear +
        // grouped-max / per-level sigmoids) which record normally — same
        // precedent as the fused sequence/MLP primitives above.
        "FusedLinearMaxout", "FusedHierarchicalSoftmax",

        // Vision Detection — Issue #217. The four IoU variants (BoxIou,
        // GeneralizedBoxIou, DistanceBoxIou, CompleteBoxIou) ARE
        // differentiable and have explicit backward functions registered
        // in BackwardFunctions — they're not in this list. BoxConvert /
        // BoxArea are linear-ish but not yet wired. NMS / BatchedNms
        // (score-ordered discrete index selection) and MasksToBoxes
        // (hard argmin/argmax of a boolean region) are inherently
        // non-differentiable.
        "BoxConvert", "BoxArea",
        "Nms", "BatchedNms",
        "MasksToBoxes",

        // PitchShift / TimeStretch: phase-vocoder compositions that
        // manipulate mag/phase arrays outside the tape; their backward
        // would require a non-trivial inverse phase-vocoder pass. These
        // ops are typically used at preprocessing/augmentation time, not
        // inside a loss, so marking them non-differentiable is
        // operationally correct until explicit training demand appears.
        "PitchShift", "TimeStretch",

        // μ-law encode/decode — the encoded domain is discrete int codes
        // (not floats), so gradients are meaningless across the quantiser.
        // Use it pre-/post-training only.
        "MuLawEncoding", "MuLawDecoding",

        // Image codec — byte-level I/O, not meaningfully differentiable.
        "ImageDecode",
    };

    /// <summary>
    /// Ops that delegate to another method which already records.
    /// These do NOT need their own recording to avoid double-recording.
    /// Format: "DelegatorName" — the target method handles recording.
    /// </summary>
    internal static readonly HashSet<string> DelegatorOps = new(StringComparer.Ordinal)
    {
        // InterpolateByScale delegates directly to Interpolate (in DifferentiableOps), which records.
        "InterpolateByScale",
        // Advanced indexing (TensorTake) and grouped GEMM (narrow / matmul / concat): composed from recorded ops
        "TensorIndex", "TensorGroupedMatMul",
        // Conv, inference batch norm and activation: recorded as the unfused ops under a tape, folded otherwise (#1432)
        "FusedConv2DBatchNorm",
        // Pre-activated convolutions: recorded as batch norm, ReLU and the (batch-norm-folded) convolution under a tape
        "BatchNormActivationConv2D", "BatchNormActivationConv2DBatchNorm",
        // Depthwise convolution with inference batch norm: BatchNormAffine and a recorded activation under a tape
        "DepthwiseConv2DBatchNorm",
        // Composed from recorded ops (reparameterized normal, constant masks, reshape/permute, matmul, conv, scatter_reduce)
        "TensorNormal", "TensorAlphaDropout", "TensorFeatureAlphaDropout", "TensorChannelDropout",
        "TensorBilinear", "TensorChannelShuffle", "TensorPixelUnshuffle", "TensorLocalResponseNorm",
        "TensorSoftMarginLoss", "TensorRenorm", "TensorNormExceptDim", "TensorGradient",
        "TensorPadSequence", "TensorIndexReduce", "TensorConvTranspose1D", "TensorConvTbc",

        // Recurrent wrappers record their component ops; float/double LSTM cells
        // delegate to the fused sequence node, other numeric types to gate ops.
        "TensorRnnCell", "TensorLstmCell", "TensorGruCell", "TensorRecurrent",

        // General convolution: index-map spread, flip/permute, narrow and Conv2D/Conv3D (CpuEngine.TorchConvolution)
        "TensorConvolution",

        // Composed from recorded ops (softmax, add/multiply/divide, matmul, batch matmul, reductions)
        "TensorSoftmin", "TensorRsub", "TensorAddcmul", "TensorAddcdiv",
        "TensorAddmv", "TensorAddr", "TensorBaddbmm", "TensorAddbmm",

        // Model-level ops composed from recorded ops (CpuEngine.TorchModelOps): log-softmin (negate + log-softmax),
        // the Poincaré-ball linear layer (log/exp maps, matmul, Möbius addition), the soft split (one-hot read,
        // sigmoid, blend) and soft k-NN / locally-weighted regression (distances, softmax, matmul)
        "TensorLogSoftmin", "TensorHyperbolicLinear", "TensorSoftSplit", "TensorSoftKnn", "TensorSoftLocallyWeighted",

        // Shape and statistics ops composed from recorded ops (narrow, reshape, reductions, matmul, index select)
        "TensorAmin", "TensorChunk", "TensorSplitWithSizes", "TensorUnflatten",
        "TensorSelect", "TensorViewAs", "TensorSumToSize", "TensorStdMean",
        "TensorVarMean", "TensorCov", "TensorCorrcoef", "TensorDiff",
        "TensorTrapezoid", "TensorCumulativeTrapezoid", "TensorCombinations",

        // Composed from recorded ops (where + ReduceSum / TensorDivide) or the identity
        "TensorPositive", "TensorNanSum", "TensorNanMean",

        // Expressed entirely through tape-connected Unfold/reshape/multiply/reduce primitives.
        "PartialCorrelationVolume",
        // IEngine wrappers that delegate to internal methods
        "TensorSigmoid",     // -> Sigmoid (records)
        "TensorReLU",        // -> ReLU (records)
        "TensorGELU",        // -> GELU (records)
        "TensorSiLU",        // -> Swish (records)
        "TensorTanh",        // -> Tanh (records)
        "TensorLeakyReLU",   // -> LeakyReLU (records)
        "TensorMish",        // -> Mish (records)
        "TensorHardSwish",   // -> HardSwish (records)
        "TensorLayerNorm",   // -> LayerNorm (records)
        "TensorMaxPool2D",   // -> MaxPool2D (records)
        "TensorAvgPool2D",   // -> AvgPool2D (records)
        "TensorConv2D",      // -> Conv2D (records)

        // Composed from recorded sub-ops (backward through constituents)
        "TensorBroadcastTo", // -> Reshape or TensorAdd (both record)
        "TensorLogSumExp",   // ReduceMax + BroadcastSubtract + TensorExp + ReduceSum + TensorLog + TensorAdd
        "TensorNorm",        // TensorMultiply + ReduceSum + TensorSqrt
        "TensorNormalize",   // TensorNorm + TensorDivide
        "TensorClip",        // TensorClamp (records)
        "TensorSquare",      // TensorMultiply(x, x) (records)
        "TensorSquash",      // TensorMultiply + TensorAdd + TensorDivide + ReduceSum (all record)
        "TensorSoftmax",     // -> Softmax (records)
        "ReduceStd",         // ReduceVariance + TensorSqrt
        "ReduceVariance",    // ReduceMean (records) + composed
        "GlobalAvgPool2D",   // reshape + ReduceMean
        "GlobalMaxPool2D",   // reshape + ReduceMax
        "TensorLerp",        // TensorAdd + TensorSubtract + TensorMultiplyScalar
        "FusedLinear",       // TensorMatMul + TensorAdd (both record)
        "TensorEinsum",      // TensorMatMul / BatchMatMul / Split (record)
        "OctonionAddTensor",  // TensorAdd (records)
        "GeGLU",             // composed with GELU + Tanh
        "SwiGLU",            // composed with Swish
        "ReGLU",             // composed with ReLU
        "SphericalSoftmax",  // composed with Softmax
        "PairwiseDistance",   // TensorSqrt(PairwiseDistanceSquared)
        "PairwiseDistanceSquared", // direct computation, backward via engine ops

        // MaxPool3D scalar overload delegates to array overload
        "MaxPool3D",         // -> MaxPool3D(int[]) which records via MaxPool3DWithIndices

        // Attention ops (composed from recorded sub-ops)
        "TensorScaledDotProductAttention", // TensorMatMul + TensorMultiplyScalar + Softmax
        "ScaledDotProductAttention",       // composed
        "ScaledDotProductAttentionGqa",    // delegates to ScaledDotProductAttention (records)
        "FlashAttention",                  // composed
        "GroupedQueryAttention",           // composed
        "GraphAttention",                  // composed
        "MultiHeadGraphAttention",         // composed

        // Loss functions (use NoGradScope + single composite record)
        "TensorIoULoss",    // composed from TensorMultiply + ReLU + etc.
        "TensorGIoULoss",
        "TensorDIoULoss",
        "TensorCIoULoss",

        // Mesh/graph ops (composed)
        "SpiralConv", "DiffusionConv", "ComputeMeshLaplacian",

        // Deformable conv (complex, delegates to sub-ops)
        "DeformableConv2D",
        "DeformableConv2DGrouped", // DCNv3 grouped/depthwise (#1691)

        // Additional delegators for IEngine wrappers
        "TensorSELU",          // -> SELU (records)
        "TensorHardSigmoid",   // -> HardSigmoid (records)
        "TensorReLU6",         // -> ReLU6 (records)
        "TensorPReLU",         // -> PReLU (records)
        "TensorRReLU",         // -> RReLU (records)
        "TensorThreshold",     // -> Threshold (records)
        "TensorAvgPool1D",     // -> AvgPool1D (records)
        "TensorMaxPool1D",     // -> MaxPool1D (records)
        "TensorAdaptiveMaxPool2D", // -> AdaptiveMaxPool2D (records)
        "TensorBatchMatMul",   // -> BatchMatMul (records)
        "TensorLogSoftmax",    // -> LogSoftmax (records)
        "TensorEmbeddingLookup", // -> Embedding (records)
        "TensorGatherClassValues", // class-index CE/NLL core; records BackwardFunctions<T>.GatherClassValuesBackward (eager, GPU, and a lazy node that captures the class indices by ref)
        "TensorEmbeddingLookupFromFloatIndices", // AiDotNet#1331 — float-indices variant; lazy node captures indices by ref + records BackwardFunctions<T>.TensorEmbeddingLookupFromFloatIndicesBackward (eager path delegates to TensorEmbeddingLookup which records normally)
        "TensorScatterAdd",    // -> ScatterAdd (records)
        "TensorGather",        // -> Gather (records)
        "TensorVar",           // -> Var (records)
        "TensorStd",           // -> Std (records)
        "TensorUnstack",       // inverse of TensorStack, composed

        // Diff variants (recorded through base ops)
        "TensorMeanDiff",      // composed
        "TensorStackDiff",     // composed
        "TensorIndexSelectDiff", // composed

        // Fused ops (record as single composite entries)
        "FusedConv2D",         // composed from Conv2D + BatchNorm + activation
        "FusedConv3D",         // composed
        "FusedConvTranspose2D", // composed
        "FusedBatchNorm",      // composed from BatchNorm + activation

        // Spectral filter ops (composed from FFT2D + inline complex multiply + IFFT2DReal)
        "NativeSpectralFilter",       // FFT2D → multiply → IFFT2DReal
        "NativeSpectralFilterBatch",  // batched across [B, C, H, W] → IFFT2DReal
    };

    /// <summary>
    /// Returns true if the op name is classified in any category.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool IsClassified(string opName)
    {
        return DifferentiableOps.Contains(opName)
            || NonDifferentiableOps.Contains(opName)
            || DelegatorOps.Contains(opName);
    }
}
