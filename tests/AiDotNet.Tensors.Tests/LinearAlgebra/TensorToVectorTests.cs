using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>
/// ToVector flattens in row-major order of the logical shape, for contiguous, offset and strided views alike.
/// </summary>
public class TensorToVectorTests
{
    private static Tensor<float> Iota(params int[] shape)
    {
        var t = new Tensor<float>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = i;
        return t;
    }

    private static void AssertRowMajor(Tensor<float> t)
    {
        var v = t.ToVector();
        Assert.Equal(t.Length, v.Length);
        var idx = new int[t.Shape.Length];
        for (int flat = 0; flat < t.Length; flat++)
        {
            Assert.Equal(t[idx], v[flat]);
            for (int d = idx.Length - 1; d >= 0; d--)
            {
                if (++idx[d] < t.Shape[d]) break;
                idx[d] = 0;
            }
        }
    }

    [Fact]
    public void Contiguous_tensor_flattens_in_storage_order() => AssertRowMajor(Iota(3, 4, 5));

    [Fact]
    public void Offset_view_flattens_only_its_elements() => AssertRowMajor(Iota(4, 3, 5).Slice(0, 1, 3));

    [Fact]
    public void Strided_view_flattens_in_logical_row_major_order()
    {
        var t = Iota(2, 3, 4).Transpose(new[] { 2, 0, 1 });
        Assert.False(t.IsContiguous, "the permuted tensor must be a strided view for this test to mean anything");
        AssertRowMajor(t);
    }
}
