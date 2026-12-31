namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Optional GPU backend capability for fused single-scalar loss forward passes
/// (MSE, Huber, BCEWithLogits, CrossEntropy) that reduce directly on-device into a
/// 1-element scalar buffer without allocating full-size intermediate tensors.
/// </summary>
[BackendSpecificRoute("CUDA fused single-scalar loss forward reductions (MSE, Huber, BCEWithLogits, CrossEntropy); other backends compose from standard IDirectGpuBackend loss and reduction primitives",
    nameof(IDirectGpuBackend.HuberLoss), nameof(IDirectGpuBackend.BceWithLogitsLoss), nameof(IDirectGpuBackend.SumAxis))]
internal interface IFusedScalarLossBackend
{
    void MseLossScalar(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer outputScalar, int size);
    void HuberLossScalar(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer outputScalar, int size, float delta);
    void BceWithLogitsLossScalar(IGpuBuffer logits, IGpuBuffer targets, IGpuBuffer outputScalar, int size);
    void CrossEntropyLossClampedScalar(IGpuBuffer logits, IGpuBuffer targets, IGpuBuffer outputScalar, int batchSize, int numClasses);
}
