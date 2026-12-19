using System;
using AiDotNet.Tensors.Ann;
using AiDotNet.Tensors.Engines.Einsum;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class Pr1987Round2DTests
{
    private static float[] Vec(int dim, float v)
    {
        var a = new float[dim];
        for (int i = 0; i < dim; i++) a[i] = v + i * 0.01f;
        return a;
    }

    // A failed Add must not leave its id (or list assignment) ahead of the stored vectors: a later successful
    // add would otherwise land in the failed add's slot and Search would report the failed id for it.
    [Theory]
    [InlineData(AnnIndexType.Flat)]
    [InlineData(AnnIndexType.Ivf)]
    [InlineData(AnnIndexType.Pq)]
    [InlineData(AnnIndexType.IvfPq)]
    public void AnnIndexAdd_FailureBeforeCommit_LeavesIdsAndStorageConsistent(AnnIndexType type)
    {
        const int dim = 4;
        var index = new AnnIndex(type, dim, nlist: 2, nprobe: 2, m: 2, ksub: 4);
        if (type != AnnIndexType.Flat)
        {
            var train = new float[32 * dim];
            var rng = new Random(7);
            for (int i = 0; i < train.Length; i++) train[i] = (float)rng.NextDouble();
            index.Train(train, 32);
        }

        index.FailNextAddBeforeCommitForTesting = true;
        Assert.Throws<InvalidOperationException>(() => index.Add(111, Vec(dim, 5f)));
        Assert.Equal(0, index.Count);

        var good = Vec(dim, 0.25f);
        index.Add(222, good);
        Assert.Equal(1, index.Count);

        var (ids, _) = index.Search(good, 1);
        Assert.Equal(new long[] { 222 }, ids);
    }

    [Fact]
    public void EinsumExecute_OperandSmallerThanBinding_ThrowsInsteadOfReadingOutOfBounds()
    {
        var eq = EinsumEquation.Parse("ij->i");
        var bind = EinsumShapeBinding.Bind(eq, new[] { new[] { 4, 8 } });
        var path = EinsumPathOptimizer.Optimize(bind);

        var smallF = new Tensor<float>(new float[4 * 2], new[] { 4, 2 });
        Assert.Throws<ArgumentException>(() => EinsumExecutor.Execute(bind, path, new[] { smallF }));
        var smallD = new Tensor<double>(new double[4 * 2], new[] { 4, 2 });
        Assert.Throws<ArgumentException>(() => EinsumExecutor.Execute(bind, path, new[] { smallD }));
    }

    [Fact]
    public void EinsumExecute_MatchingOperand_StillReduces()
    {
        var eq = EinsumEquation.Parse("ij->i");
        var bind = EinsumShapeBinding.Bind(eq, new[] { new[] { 2, 3 } });
        var path = EinsumPathOptimizer.Optimize(bind);
        var x = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6 }, new[] { 2, 3 });
        var r = EinsumExecutor.Execute(bind, path, new[] { x });
        Assert.Equal(6f, r[0]);
        Assert.Equal(15f, r[1]);
    }
}
