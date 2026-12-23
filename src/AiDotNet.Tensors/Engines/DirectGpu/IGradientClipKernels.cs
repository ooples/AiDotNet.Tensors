using System.Collections.Generic;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>Clips a list of fp32 gradients in place with one launch per pass over all of them. Elements that are NaN or
/// infinite, and tensors that hold one, are left as they are.</summary>
internal interface IGradientClipKernels
{
    /// <summary>Scales every tensor by <c>limit / max(norm, limit)</c>, its own L2 norm.</summary>
    void ClipEachTensorByNorm(IReadOnlyList<IGpuBuffer> tensors, IReadOnlyList<int> sizes, double limit);

    /// <summary>Limits every element to <c>[-limit, limit]</c>.</summary>
    void ClipElements(IReadOnlyList<IGpuBuffer> tensors, IReadOnlyList<int> sizes, float limit);
}
