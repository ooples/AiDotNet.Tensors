using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuFlashAttentionTileTests
{
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void RectangularTilesMatchDenseReferenceIncludingMaskedRows(bool doublePrecision, bool causal)
    {
        if (doublePrecision) Check<double>(x => x, x => x, 2e-12, causal);
        else Check<float>(x => (float)x, x => x, 3e-6, causal);
    }

    private static void Check<T>(Func<double, T> cast, Func<T, double> read, double tolerance, bool causal)
    {
        const int batch = 2, heads = 2, nq = 75, nk = 69, dim = 5;
        const double scale = 0.37;
        var cpu = new CpuEngine();
        Tensor<T> Make(int[] shape, Func<int, double> value) => new(shape,
            new Vector<T>(Enumerable.Range(0, shape.Aggregate(1, (x, y) => x * y)).Select(i => cast(value(i))).ToArray()));
        var q = Make(new[] { batch, heads, nq, dim }, i => Math.Cos(i * 0.37));
        var k = Make(new[] { batch, heads, nk, dim }, i => Math.Sin(i * 0.32));
        var v = Make(new[] { batch, heads, nk, dim }, i => Math.Cos(i * 0.43));
        // Rank three broadcasts across batches, rank four carries a distinct bias per batch.
        var bias = Make(causal ? new[] { heads, nq, nk } : new[] { batch, heads, nq, nk }, i =>
            (i / nk) % nq == 7 || ((i / nk) % nq == 70 && i % nk < 64)
                ? double.NegativeInfinity : Math.Sin(i * 0.07) * 0.1);
        var result = cpu.FlashAttention(q, k, v, scale, causal, out var lse, bias);
        for (int h = 0; h < batch * heads; h++)
        for (int i = 0; i < nq; i++)
        {
            var scores = new double[nk];
            for (int j = 0; j < nk; j++)
            {
                double dot = 0;
                for (int d = 0; d < dim; d++)
                    dot += read(q.GetFlat((h * nq + i) * dim + d)) * read(k.GetFlat((h * nk + j) * dim + d));
                scores[j] = causal && j > i ? double.NegativeInfinity
                    : dot * scale + read(bias.GetFlat(((causal ? h % heads : h) * nq + i) * nk + j));
            }
            double max = scores.Max();
            if (double.IsNegativeInfinity(max))
            {
                Assert.Equal(double.NegativeInfinity, read(lse.GetFlat(h * nq + i)));
                for (int d = 0; d < dim; d++) Assert.Equal(0.0, read(result.GetFlat((h * nq + i) * dim + d)));
                continue;
            }
            double sum = scores.Sum(score => Math.Exp(score - max));
            Assert.InRange(Math.Abs(read(lse.GetFlat(h * nq + i)) - (max + Math.Log(sum))), 0, tolerance);
            for (int d = 0; d < dim; d++)
            {
                double expected = 0;
                for (int j = 0; j < nk; j++)
                    expected += Math.Exp(scores[j] - max) / sum * read(v.GetFlat((h * nk + j) * dim + d));
                Assert.InRange(Math.Abs(read(result.GetFlat((h * nq + i) * dim + d)) - expected), 0, tolerance);
            }
        }
    }
}
