using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// The GPU-resident TopKGpu (the backend's row top-k kernel) returns exactly the host reference: the k largest values
/// of each row best-first, ties to the lower index, for all-negative, mixed-sign and tied rows, with k at and above
/// the small-k kernel's limit.
/// </summary>
public class TopKGpuSelectionTests
{
    private static float[] Rows(int rows, int columns, int seed, float scale, float shift, bool ties)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var data = new float[rows * columns];
        for (int r = 0; r < rows; r++)
        {
            var perm = Enumerable.Range(0, columns).OrderBy(_ => rng.Next()).ToArray();
            for (int c = 0; c < columns; c++)
                data[r * columns + c] = (ties ? perm[c] / 4 : perm[c]) * scale + shift;
        }
        return data;
    }

    [SkippableTheory]
    [InlineData(4, 300, 4, false, false)]     // small-k kernel, mixed signs
    [InlineData(4, 300, 8, true, false)]      // small-k kernel, all negative
    [InlineData(5, 1000, 16, true, false)]    // all negative
    [InlineData(5, 1000, 16, false, false)]   // mixed signs
    [InlineData(3, 50304, 64, false, false)]  // vocabulary-sized rows
    [InlineData(3, 4096, 64, true, false)]
    [InlineData(4, 777, 33, false, true)]     // ties (every value four times)
    [InlineData(2, 100, 100, true, false)]    // k equal to the row length
    public void TopKGpu_matches_the_host_reference(int rows, int columns, int k, bool allNegative, bool ties)
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.IfNot(gpu.IsGpuAvailable, "No DirectGpu backend available");
        var data = Rows(rows, columns, rows * 7919 + columns + k, 0.5f, allNegative ? -0.5f * columns - 3f : -0.25f * columns, ties);
        int[] shape = { rows, columns };
        using var scope = AiDotNetEngine.UseInCurrentContext(gpu);
        var input = new Tensor<float>(data, shape).Gpu();
        var values = gpu.TopKGpu(input, k, out var indices);
        var (ev, ei) = TopKAnyAxisTests.Reference(data, shape, 1, k, largest: true);
        Assert.Equal(ev, values.ToArray());
        Assert.Equal(ei, indices.ToArray());
    }
}
