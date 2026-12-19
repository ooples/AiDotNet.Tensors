using System;
using AiDotNet.Tensors.Ann;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Einsum;
using AiDotNet.Tensors.Engines.Simd.Sparse;
using AiDotNet.Tensors.LinearAlgebra.Sparse;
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
    // Identity einsum over a sparse operand must materialize a dense result through the indexer, not return the
    // sparse source (whose Clone()/Contiguous() throw).
    [Fact]
    public void Einsum_IdentityOverSparse_ReturnsDenseCopy()
    {
        var x = new SparseTensor<float>(2, 2, new[] { 0, 1 }, new[] { 1, 0 }, new Vector<float>(new[] { 3f, 4f }));
        var r = new CpuEngine().TensorEinsum("ij->ij", x);
        Assert.False(r.IsSparse);
        Assert.Equal(new[] { 0f, 3f, 4f, 0f }, r.ToArray());
    }

    [Fact]
    public void EinsumExecute_SparseTimesDense_ContractsThroughDenseNormalization()
    {
        var a = new SparseTensor<double>(2, 2, new[] { 0, 1 }, new[] { 0, 1 }, new Vector<double>(new[] { 2.0, 5.0 }));
        var b = new Tensor<double>(new[] { 1.0, 2.0, 3.0, 4.0 }, new[] { 2, 2 });
        var eq = EinsumEquation.Parse("ij,jk->ik");
        var bind = EinsumShapeBinding.Bind(eq, new[] { new[] { 2, 2 }, new[] { 2, 2 } });
        var path = EinsumPathOptimizer.Optimize(bind);
        var c = EinsumExecutor.Execute(bind, path, new Tensor<double>[] { a, b });
        Assert.Equal(new[] { 2.0, 4.0, 15.0, 20.0 }, c.ToArray());
    }

    // A zero-width product is valid and empty: the CSR column check must not reject it.
    [Fact]
    public void SparseMatMul_ZeroWidthDense_ReturnsEmptyProduct()
    {
        var af = SparseTensor<float>.FromCsr(1, 1, new[] { 0, 1 }, new[] { 0 }, new[] { 1f });
        var cf = SparseOps.SparseMatMul(af, new Tensor<float>(new float[0], new[] { 1, 0 }));
        Assert.Equal(new[] { 1, 0 }, cf.Shape.ToArray());
        var ad = SparseTensor<double>.FromCsr(1, 1, new[] { 0, 1 }, new[] { 0 }, new[] { 1.0 });
        var cd = SparseOps.SparseMatMul(ad, new Tensor<double>(new double[0], new[] { 1, 0 }));
        Assert.Equal(new[] { 1, 0 }, cd.Shape.ToArray());

        // The kernels themselves, which SparseMatMul only reaches on SIMD-capable hosts.
        CsrDenseSimd.Multiply(new[] { 0, 1 }, new[] { 0 }, new[] { 1f }, ReadOnlySpan<float>.Empty, Span<float>.Empty, rows: 1, n: 0);
        CsrDenseSimd.MultiplyDouble(new[] { 0, 1 }, new[] { 0 }, new[] { 1.0 }, ReadOnlySpan<double>.Empty, Span<double>.Empty, rows: 1, n: 0);
    }
}
