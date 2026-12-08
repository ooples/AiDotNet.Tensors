using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    /// <inheritdoc/>
    public override Tensor<T> TensorFastWalshHadamard<T>(Tensor<T> input, int blockSize = 64, int axis = -1)
        => base.TensorFastWalshHadamard(input, blockSize, axis);
}
