namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>
/// Type-safe enum for all tensor operations, replacing error-prone string comparisons
/// in compiled plans. Each value maps 1:1 to the string OpName used in DifferentiableOps.Record*.
/// </summary>
internal enum OpType : byte
{
    Unknown = 0,

    // Elementwise binary
    TensorAdd,
    TensorSubtract,
    TensorMultiply,
    TensorDivide,
    TensorMax,

    // Broadcast binary
    TensorBroadcastAdd,
    TensorBroadcastSubtract,
    TensorBroadcastMultiply,

    // Unary math
    TensorExp,
    TensorLog,
    TensorSqrt,
    TensorAbs,
    TensorPower,
    TensorNegate,

    // Activations
    ReLU,
    LeakyReLU,
    Sigmoid,
    Tanh,
    GELU,
    Swish,
    Mish,
    ELU,
    SELU,
    Softmax,
    LogSoftmax,
    Softplus,
    HardSwish,
    HardSigmoid,

    // Unary element ops
    Sin,
    Cos,
    Sign,
    Reciprocal,
    Floor,
    Ceiling,
    Round,
    Clamp,

    // Reductions
    ReduceSum,
    ReduceMax,
    Mean,

    // Linear algebra
    TensorMatMul,
    TensorTranspose,

    // Convolution
    Conv2D,
    DepthwiseConv2D,
    ConvTranspose2D,

    // Normalization
    BatchNorm,
    LayerNorm,
    GroupNorm,
    InstanceNorm,

    // Pooling
    MaxPool2D,
    AvgPool2D,

    // Attention
    ScaledDotProductAttention,
    BatchMatMul,

    // Fused
    FusedLinear,

    // Loss
    MSELoss,
    CrossEntropyLoss,
    BinaryCrossEntropy,

    // Embedding (int→float gather; a host op the captured GPU graph cannot replay — run eagerly)
    Embedding,

    // Appended to preserve the serialized byte ordinals of every existing operation.
    Expand,

    // Composite inference kernels. Appended to preserve serialized ordinals.
    MultiHeadAttentionForward,
    MlpForward,
    LstmSequenceForward,
    ScaledDotProductAttentionGqa,
    FusedLinearMaxout,
    FusedHierarchicalSoftmax,
    TensorRepeatInterleave,
    TensorMaskedFill,
    TensorPermute,
    TensorMultiplyScalar,
    GroupedQueryAttention,
    TensorScatter,
    TensorIndexSelect,
    // Training-gradient boundaries and in-place history; appended without changing existing ordinals.
    StopGradient,
    TensorAddInPlace,
    TensorWeightNorm,
    TensorRfftMagnitude,
    // Append only: every existing serialized ordinal remains unchanged.
    GroupedConv2D,
    FusedElementwiseChain,
    FusedAddActivation,
    FusedBiasActivation,
    RMSNorm,
    FusedRmsNormResidual,
    FusedSwiGlu,
    FusedGeGlu,
    FusedLayerNormResidual,
    Reshape,
    GlaScan,
    FusedSparseLinear,
    // Keep the persisted ordinal of every existing operation.
    RBFKernel,
    TensorCDist,
    TensorBroadcastDivide,
}

internal static class OpTypeParser
{
    /// <summary>
    /// Parses a string operation name to its OpType enum value.
    /// Returns OpType.Unknown for unrecognized names.
    /// </summary>
    internal static OpType Parse(string opName) => opName switch
    {
        "TensorWeightNorm" => OpType.TensorWeightNorm,
        "TensorRfftMagnitude" => OpType.TensorRfftMagnitude,
        "GroupedConv2D" => OpType.GroupedConv2D,
        "FusedElementwiseChain" => OpType.FusedElementwiseChain,
        "FusedAddActivation" => OpType.FusedAddActivation,
        "FusedBiasActivation" => OpType.FusedBiasActivation,
        "TensorAdd" => OpType.TensorAdd,
        "TensorSubtract" => OpType.TensorSubtract,
        "TensorMultiply" => OpType.TensorMultiply,
        "TensorDivide" => OpType.TensorDivide,
        "TensorMax" => OpType.TensorMax,
        "TensorBroadcastAdd" => OpType.TensorBroadcastAdd,
        "TensorBroadcastSubtract" => OpType.TensorBroadcastSubtract,
        "TensorBroadcastMultiply" => OpType.TensorBroadcastMultiply,
        "TensorBroadcastDivide" => OpType.TensorBroadcastDivide,
        "RBFKernel" => OpType.RBFKernel,
        "TensorCDist" => OpType.TensorCDist,
        "TensorExp" => OpType.TensorExp,
        "TensorLog" => OpType.TensorLog,
        "TensorSqrt" => OpType.TensorSqrt,
        "TensorAbs" => OpType.TensorAbs,
        "TensorPower" => OpType.TensorPower,
        "TensorNegate" => OpType.TensorNegate,
        "ReLU" => OpType.ReLU,
        "LeakyReLU" => OpType.LeakyReLU,
        "Sigmoid" => OpType.Sigmoid,
        "Tanh" => OpType.Tanh,
        "GELU" => OpType.GELU,
        "Swish" => OpType.Swish,
        "Mish" => OpType.Mish,
        "ELU" => OpType.ELU,
        "SELU" => OpType.SELU,
        "Softmax" => OpType.Softmax,
        "LogSoftmax" => OpType.LogSoftmax,
        "Softplus" => OpType.Softplus,
        "HardSwish" => OpType.HardSwish,
        "HardSigmoid" => OpType.HardSigmoid,
        "Sin" => OpType.Sin,
        "Cos" => OpType.Cos,
        "Sign" => OpType.Sign,
        "Reciprocal" => OpType.Reciprocal,
        "Floor" => OpType.Floor,
        "Ceiling" => OpType.Ceiling,
        "Round" => OpType.Round,
        "Clamp" => OpType.Clamp,
        "ReduceSum" => OpType.ReduceSum,
        "ReduceMax" => OpType.ReduceMax,
        "Mean" or "ReduceMean" => OpType.Mean,
        "TensorMatMul" => OpType.TensorMatMul,
        "TensorTranspose" => OpType.TensorTranspose,
        "Conv2D" => OpType.Conv2D,
        "DepthwiseConv2D" => OpType.DepthwiseConv2D,
        "ConvTranspose2D" => OpType.ConvTranspose2D,
        "BatchNorm" or "BatchNormInference" or "BatchNormAffine" => OpType.BatchNorm,
        "LayerNorm" => OpType.LayerNorm,
        "RMSNorm" => OpType.RMSNorm,
        "FusedRmsNormResidual" => OpType.FusedRmsNormResidual,
        "FusedSwiGlu" => OpType.FusedSwiGlu,
        "FusedGeGlu" => OpType.FusedGeGlu,
        "FusedLayerNormResidual" => OpType.FusedLayerNormResidual,
        "Reshape" or "TensorReshape" => OpType.Reshape,
        "GlaScan" or "GlaScanForward" => OpType.GlaScan,
        "GroupNorm" => OpType.GroupNorm,
        "InstanceNorm" => OpType.InstanceNorm,
        "MaxPool2D" or "MaxPool2DWithIndices" => OpType.MaxPool2D,
        "AvgPool2D" => OpType.AvgPool2D,
        "ScaledDotProductAttention" or "TensorScaledDotProductAttention" => OpType.ScaledDotProductAttention,
        "BatchMatMul" or "TensorBatchMatMul" => OpType.BatchMatMul,
        "FusedLinear" => OpType.FusedLinear,
        "FusedSparseLinear" => OpType.FusedSparseLinear,
        "MSELoss" => OpType.MSELoss,
        "TensorCrossEntropyLoss" or "CrossEntropyLoss" => OpType.CrossEntropyLoss,
        "TensorBinaryCrossEntropy" => OpType.BinaryCrossEntropy,
        "Embedding" or "TensorEmbeddingLookup" or "TensorEmbeddingLookupFromFloatIndices" => OpType.Embedding,
        "Expand" => OpType.Expand,
        "MultiHeadAttentionForward" => OpType.MultiHeadAttentionForward,
        "MlpForward" => OpType.MlpForward,
        "LstmSequenceForward" => OpType.LstmSequenceForward,
        "ScaledDotProductAttentionGqa" => OpType.ScaledDotProductAttentionGqa,
        "FusedLinearMaxout" => OpType.FusedLinearMaxout,
        "FusedHierarchicalSoftmax" => OpType.FusedHierarchicalSoftmax,
        "TensorRepeatInterleave" => OpType.TensorRepeatInterleave,
        "TensorMaskedFill" => OpType.TensorMaskedFill,
        "TensorPermute" => OpType.TensorPermute,
        "TensorMultiplyScalar" => OpType.TensorMultiplyScalar,
        "GroupedQueryAttention" => OpType.GroupedQueryAttention,
        "TensorScatter" => OpType.TensorScatter,
        "TensorIndexSelect" => OpType.TensorIndexSelect,
        "StopGradient" => OpType.StopGradient,
        "TensorAddInPlace" => OpType.TensorAddInPlace,
        _ => OpType.Unknown,
    };
}
