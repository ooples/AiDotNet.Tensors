namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Internal backend capability for fused KL-divergence forward reduction,
/// computing the mean KL divergence directly into a 1-element device buffer
/// without allocating an intermediate N-element per-element loss buffer.
/// </summary>
internal interface IFusedKlDivLossBackend
{
    void KlDivLossMean(IGpuBuffer input, IGpuBuffer target, IGpuBuffer scalarOutput, int size);
}
