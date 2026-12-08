using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial interface IEngine
{
    /// <summary>
    /// Applies the normalized block Fast Walsh–Hadamard Transform (<c>1 / sqrt(blockSize)</c> orthogonal
    /// involutory butterfly) along <paramref name="axis"/>.
    /// </summary>
    /// <typeparam name="T">The numeric element type.</typeparam>
    /// <param name="input">Input tensor with rank &gt;= 1 whose length along <paramref name="axis"/> is divisible by <paramref name="blockSize"/>.</param>
    /// <param name="blockSize">Power-of-two block size (&gt;= 2). Defaults to 64.</param>
    /// <param name="axis">Axis along which to apply the block transform (negative indices count from the end). Defaults to -1.</param>
    /// <returns>Transformed tensor with the same shape as <paramref name="input"/>.</returns>
    Tensor<T> TensorFastWalshHadamard<T>(Tensor<T> input, int blockSize = 64, int axis = -1);
}
