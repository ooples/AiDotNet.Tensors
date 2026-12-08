// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>
/// Issue #624 Stage 1 — copy-on-write <see cref="TensorBase{T}.CloneShared"/> isolation guarantee.
/// CloneShared() shares the backing storage O(1)-until-write; the first in-place write on either
/// side must privatize so neither observes the other's mutation. These tests drive EVERY write path
/// through the clone (and the source) and assert the peer is unchanged — the completeness guard
/// against a missed gate. Reads must NOT privatize.
/// </summary>
public class TensorCowCloneTests
{
    private static readonly float[] Original = { 1, 2, 3, 4, 5, 6 };

    private static Tensor<float> MakeTensor() => new Tensor<float>((float[])Original.Clone(), new[] { 2, 3 });

    [Fact]
    public void CloneShared_SharesStorage_BothFlaggedCow()
    {
        var src = MakeTensor();
        var clone = (Tensor<float>)src.CloneShared();

        Assert.True(src.IsCowShared, "source should be flagged COW after CloneShared");
        Assert.True(clone.IsCowShared, "clone should be flagged COW after CloneShared");
        Assert.Equal(Original, clone.ToArray());
        Assert.Equal(Original, src.ToArray());
    }

    [Fact]
    public void CloneShared_ReadsDoNotPrivatize()
    {
        var src = MakeTensor();
        var clone = (Tensor<float>)src.CloneShared();

        // Pure reads on both sides — none of these is a write path.
        _ = clone[new[] { 0, 0 }];
        _ = clone.GetFlat(2);
        _ = clone.ToArray();
        _ = clone.AsSpan().Length;
        _ = src[new[] { 1, 2 }];

        Assert.True(src.IsCowShared, "reads must not privatize the source");
        Assert.True(clone.IsCowShared, "reads must not privatize the clone");
    }

    // ---------- every write path must isolate the clone from the source ----------

    private static void AssertCloneWriteIsolates(Action<Tensor<float>> mutateClone, int changedFlat, float expected)
    {
        var src = MakeTensor();
        var clone = (Tensor<float>)src.CloneShared();

        mutateClone(clone);

        Assert.Equal(Original, src.ToArray());                                  // source untouched
        Assert.False(clone.IsCowShared, "clone must privatize on first write");  // privatized
        Assert.Equal(expected, clone.ToArray()[changedFlat]);                   // write landed
    }

    [Fact] public void Write_Indexer_Isolates() => AssertCloneWriteIsolates(t => t[new[] { 0, 0 }] = 99f, 0, 99f);
    [Fact] public void Write_FlatIndexer_Isolates() => AssertCloneWriteIsolates(t => t[2] = 99f, 2, 99f);
    [Fact] public void Write_SetFlat_Isolates() => AssertCloneWriteIsolates(t => t.SetFlat(3, 99f), 3, 99f);
    [Fact] public void Write_SetFlatIndex_Isolates() => AssertCloneWriteIsolates(t => t.SetFlatIndex(4, 99f), 4, 99f);
    [Fact] public void Write_SetFlatIndexValue_Isolates() => AssertCloneWriteIsolates(t => t.SetFlatIndexValue(5, 99f), 5, 99f);
    [Fact] public void Write_CopyFromArray_Isolates() => AssertCloneWriteIsolates(t => t.CopyFromArray(new float[] { 9, 9, 9, 9, 9, 9 }), 0, 9f);
    [Fact] public void Write_Fill_Isolates() => AssertCloneWriteIsolates(t => t.Fill(7f), 0, 7f);
    [Fact] public void Write_AsWritableSpan_Isolates() => AssertCloneWriteIsolates(t => t.AsWritableSpan()[1] = 99f, 1, 99f);
    [Fact] public void Write_GetDataArray_Isolates() => AssertCloneWriteIsolates(t => t.GetDataArray()[1] = 99f, 1, 99f);
    [Fact] public void Write_RawWritableStorageSpan_Isolates() => AssertCloneWriteIsolates(t => t.RawWritableStorageSpan[1] = 99f, 1, 99f);
    [Fact] public void Write_Memory_Isolates() => AssertCloneWriteIsolates(t => t.Memory.Span[1] = 99f, 1, 99f);

    [Fact]
    public void Write_AsVector_Isolates()
    {
        var src = new Tensor<float>(new float[] { 1, 2, 3, 4 }, new[] { 4 });
        var clone = (Tensor<float>)src.CloneShared();

        var vec = clone.AsVector();
        vec[0] = 99f;

        Assert.Equal(new float[] { 1, 2, 3, 4 }, src.ToArray());
        Assert.Equal(99f, clone.ToArray()[0]);
    }

    // ---------- the reverse: writing the SOURCE must not disturb the clone ----------

    [Fact]
    public void Write_Source_DoesNotDisturbClone()
    {
        var src = MakeTensor();
        var clone = (Tensor<float>)src.CloneShared();

        src[new[] { 0, 0 }] = 42f;

        Assert.Equal(Original, clone.ToArray());     // clone still original
        Assert.Equal(42f, src.ToArray()[0]);
        Assert.False(src.IsCowShared, "source must privatize on its own first write");
    }

    [Fact]
    public void DoubleWrite_OnSamePeer_IsStable()
    {
        var src = MakeTensor();
        var clone = (Tensor<float>)src.CloneShared();

        clone[0] = 10f;   // privatizes
        clone[1] = 20f;   // already owned — must still write correctly
        Assert.Equal(Original, src.ToArray());
        Assert.Equal(10f, clone.ToArray()[0]);
        Assert.Equal(20f, clone.ToArray()[1]);
    }

    // ---------- non-shareable layouts fall back to a correct deep copy ----------

    [Fact]
    public void CloneShared_OnView_FallsBackToDeepCopy()
    {
        var src = MakeTensor();
        var view = src.Transpose(new[] { 1, 0 }); // non-contiguous view → not shareable

        var clone = (Tensor<float>)((TensorBase<float>)view).CloneShared();

        Assert.False(clone.IsCowShared, "a view must deep-copy, not COW-share");
        // Deep copy is value-correct and independent of the source.
        var expected = view.ToArray();
        clone[0] = 123f;
        Assert.Equal(expected, src.Transpose(new[] { 1, 0 }).ToArray());
    }

    // ---------- Stage 3 (#624): the public Clone() itself routes through COW by default ----------

    [Fact]
    public void Clone_RoutesThroughCow_SharesUntilWrite()
    {
        Assert.True(TensorBase<float>.UseCopyOnWriteClone, "COW clone is the default");
        var src = MakeTensor();
        var clone = (Tensor<float>)src.Clone();

        // O(1) proof: CloneShared only attaches a COW family when it actually shared storage (the eager
        // CloneDeepCopy fallback never does), so IsCowShared==true means no full-buffer copy happened.
        Assert.True(clone.IsCowShared, "Clone() must share storage (O(1)) by default");
        Assert.True(src.IsCowShared, "the source is flagged COW too");
        Assert.Equal(Original, clone.ToArray());
    }

    [Fact]
    public void Clone_ThenWrite_IsolatesLikeDeepCopy()
    {
        var src = MakeTensor();
        var clone = (Tensor<float>)src.Clone();

        clone[2] = 77f;                                  // first write privatizes

        Assert.Equal(Original, src.ToArray());           // source untouched — deep-copy semantics preserved
        Assert.False(clone.IsCowShared);
        Assert.Equal(77f, clone.ToArray()[2]);
    }

    [Fact]
    public void Clone_LargeTensor_IsCheapShare()
    {
        // A 4M-element tensor: an eager Clone would copy 16 MB; COW shares at O(1). We assert the
        // share happened (IsCowShared) rather than timing, then prove isolation still holds.
        var big = new Tensor<float>(new float[4_000_000], new[] { 4_000_000 });
        var clone = (Tensor<float>)big.Clone();

        Assert.True(clone.IsCowShared, "large Clone() must be an O(1) share, not a 16 MB copy");
        clone[0] = 5f;
        Assert.Equal(0f, big.ToArray()[0]);              // privatized write didn't touch the source
    }

    [Fact]
    public void CloneDeepCopy_AlwaysEager_NeverShares()
    {
        var src = MakeTensor();
        var eager = (Tensor<float>)src.CloneDeepCopy();

        Assert.False(eager.IsCowShared, "CloneDeepCopy is always an independent eager copy");
        Assert.False(src.IsCowShared, "an eager copy must not flag the source COW");
        eager[0] = 55f;
        Assert.Equal(Original, src.ToArray());
    }

    [Fact]
    public void CloneShared_SourceWithRetainedView_UsesEagerIndependentCopy()
    {
        var source = MakeTensor();
        var retainedView = source.Reshape(6);

        var clone = (Tensor<float>)source.CloneShared();

        Assert.False(source.IsCowShared);
        Assert.False(clone.IsCowShared);

        retainedView[0] = 41f;
        Assert.Equal(41f, source[0]);
        Assert.Equal(Original[0], clone[0]);

        clone[1] = 73f;
        Assert.Equal(Original[1], retainedView[1]);
    }

    [Fact]
    public void ViewCreatedAfterCloneShared_AliasesRequestedSource_NotCowPeer()
    {
        var source = MakeTensor();
        var clone = (Tensor<float>)source.CloneShared();

        // Metadata view creation remains O(1): source and view form one alias family while the
        // independent clone is a second family over the same storage.
        var sourceView = source.Reshape(6);

        Assert.True(source.IsCowShared);
        Assert.True(sourceView.IsCowShared);
        Assert.Same(source._storage, sourceView._storage);
        Assert.Same(source._storage, clone._storage);
        sourceView[2] = 52f;
        Assert.False(source.IsCowShared);
        Assert.False(sourceView.IsCowShared);
        Assert.Equal(52f, source[2]);
        Assert.Equal(Original[2], clone[2]);

        clone[3] = 63f;
        Assert.Equal(Original[3], sourceView[3]);
    }

    [Fact]
    public void ViewCreatedFromClone_AfterCloneShared_AliasesCloneOnly()
    {
        var source = MakeTensor();
        var clone = (Tensor<float>)source.CloneShared();

        var cloneView = clone.Transpose(new[] { 1, 0 });
        Assert.True(clone.IsCowShared);
        Assert.True(cloneView.IsCowShared);
        cloneView[0] = 84f;

        Assert.Equal(84f, clone[0]);
        Assert.Equal(Original[0], source[0]);
    }

    [Fact]
    public void SourceWrite_AfterCowViewCreation_MovesWholeAliasFamily()
    {
        var source = MakeTensor();
        var peer = (Tensor<float>)source.CloneShared();
        var sourceView = source.Reshape(6);

        source[4] = 95f;

        Assert.Equal(95f, sourceView[4]);
        Assert.Equal(Original[4], peer[4]);
        Assert.False(source.IsCowShared);
        Assert.False(sourceView.IsCowShared);
    }

    [Fact]
    public async Task ViewCreation_ConcurrentWithFirstWrite_RemainsInSourceAliasFamily()
    {
        for (int iteration = 0; iteration < 32; iteration++)
        {
            var source = MakeTensor();
            var peer = (Tensor<float>)source.CloneShared();
            using var start = new System.Threading.ManualResetEventSlim(false);
            Tensor<float> sourceView = null!;

            var createView = Task.Run(() =>
            {
                start.Wait();
                sourceView = source.Reshape(6);
            });
            var firstWrite = Task.Run(() =>
            {
                start.Wait();
                source[0] = 100f + iteration;
            });

            start.Set();
            await Task.WhenAll(createView, firstWrite);

            var retainedView = Assert.IsType<Tensor<float>>(sourceView);
            source[1] = 200f + iteration;
            Assert.Equal(source[1], retainedView[1]);
            Assert.Equal(Original[0], peer[0]);
            Assert.Equal(Original[1], peer[1]);
        }
    }

    [Fact]
    public void ThirdClone_WhileTwoCowPeersExist_IsIndependentEagerCopy()
    {
        var source = MakeTensor();
        var firstClone = (Tensor<float>)source.CloneShared();

        var secondClone = (Tensor<float>)source.CloneShared();

        Assert.False(secondClone.IsCowShared);
        firstClone[0] = 91f;
        source[1] = 92f;
        Assert.Equal(Original, secondClone.ToArray());
    }

    [Fact]
    public void SubTensorView_FromCowSource_AliasesOnlyRequestedSource()
    {
        AssertViewExposureIsolatesPeer(tensor => tensor.SubTensor(1), sourceFlatIndex: 3);
    }

    [Fact]
    public void AxisSliceView_FromCowSource_AliasesOnlyRequestedSource()
    {
        AssertViewExposureIsolatesPeer(
            tensor => tensor.GetSliceAlongDimension(1, 1),
            sourceFlatIndex: 1);
    }

    [Fact]
    public void NarrowView_FromCowSource_AliasesOnlyRequestedSource()
    {
        AssertViewExposureIsolatesPeer(
            tensor => tensor.Slice(axis: 1, start: 1, end: 3),
            sourceFlatIndex: 1);
    }

    [Fact]
    public void ParameterlessTransposeView_FromCowSource_AliasesOnlyRequestedSource()
    {
        AssertViewExposureIsolatesPeer(tensor => tensor.Transpose(), sourceFlatIndex: 0);
    }

    private static void AssertViewExposureIsolatesPeer(
        Func<Tensor<float>, Tensor<float>> createView,
        int sourceFlatIndex)
    {
        var source = MakeTensor();
        var peer = (Tensor<float>)source.CloneShared();

        var view = createView(source);
        Assert.True(source.IsCowShared);
        Assert.True(view.IsCowShared);
        view[0] = 123f;

        Assert.False(source.IsCowShared);
        Assert.Equal(123f, source[sourceFlatIndex]);
        Assert.Equal(Original[sourceFlatIndex], peer[sourceFlatIndex]);
    }

    // ---------- flattened reads of a COW peer whose DataVector was read ----------

    [Fact]
    public void ReadFlattened_AfterDataVectorRead_OnCowPeer_ReadsWithoutPrivatizing()
    {
        var src = MakeTensor();
        _ = src.DataVector; // engine code reads DataVector; it arms the backing vector's write guard
        var clone = (Tensor<float>)src.CloneShared();

        Assert.Equal(Original, src.ReadFlattened().ToArray());
        Assert.Equal(Original, clone.ReadFlattened().ToArray());
        Assert.True(src.IsCowShared, "a flattened read must not privatize the source");
        Assert.True(clone.IsCowShared, "a flattened read must not privatize the clone");

        src[new[] { 0, 1 }] = 99f; // a real write still isolates
        Assert.Equal(Original, clone.ToArray());
        Assert.Equal(99f, src.ToArray()[1]);
    }

    [Fact]
    public void CpuDepthwiseConv2D_ReadsCowSharedKernel_AfterDataVectorRead()
    {
        var engine = new AiDotNet.Tensors.Engines.CpuEngine();
        var input = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 0, 1, 0, 1, 0, 1, 0, 1 }, new[] { 1, 2, 3, 3 });
        var kernel = new Tensor<float>(new float[] { 1, 0, 0, -1, 0.5f, 0.5f, 0.5f, 0.5f }, new[] { 2, 1, 2, 2 });
        var expected = engine.DepthwiseConv2D(input, (Tensor<float>)kernel.CloneDeepCopy(), new[] { 1, 1 }, new[] { 0, 0 }).ToArray();

        _ = kernel.DataVector;
        var peer = (Tensor<float>)kernel.CloneShared(); // a DeepCopy'd network's weight shares this storage

        Assert.Equal(expected, engine.DepthwiseConv2D(input, kernel, new[] { 1, 1 }, new[] { 0, 0 }).ToArray());
        Assert.Equal(expected, engine.DepthwiseConv2D(input, peer, new[] { 1, 1 }, new[] { 0, 0 }).ToArray());
    }

    // ---------- engine fast paths read a COW-shared operand through its storage ----------

    private static Tensor<float> ArmedCowPair(float[] data, int[] shape, out Tensor<float> peer)
    {
        var source = new Tensor<float>((float[])data.Clone(), shape);
        _ = source.DataVector; // engine code reads DataVector; it arms the backing vector's write guard
        peer = (Tensor<float>)source.CloneShared(); // a DeepCopy'd network's weight shares this storage
        return source;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CpuMatMulTransposed_ReadsCowSharedOperands_AndAWriteStillIsolates(bool readPeer)
    {
        var engine = new AiDotNet.Tensors.Engines.CpuEngine();
        var activations = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6 }, new[] { 2, 3 });
        float[] weightData = { 0.5f, -1, 2, 1, 0, -0.5f };
        var expected = engine.TensorMatMulTransposed(activations, new Tensor<float>((float[])weightData.Clone(), new[] { 2, 3 })).ToArray();

        var weight = ArmedCowPair(weightData, new[] { 2, 3 }, out var peer);
        var operand = readPeer ? peer : weight;
        Assert.Equal(expected, engine.TensorMatMulTransposed(activations, operand).ToArray());
        Assert.True(weight.IsCowShared, "reading an operand must not privatize the source");
        Assert.True(peer.IsCowShared, "reading an operand must not privatize the peer");

        weight[new[] { 0, 0 }] = 99f; // a real write still detaches
        Assert.Equal(weightData, peer.ToArray());
        Assert.Equal(99f, weight.ToArray()[0]);
    }

    [Theory]
    [InlineData(8)]
    [InlineData(250_000)] // past the parallel-chunk threshold
    public void CpuTensorSum_OfARowView_SumsOnlyThatRow_AndKeepsACowSourceShared(int columns)
    {
        var engine = new AiDotNet.Tensors.Engines.CpuEngine();
        var data = new float[2 * columns];
        double expected = 0;
        for (int i = 0; i < data.Length; i++)
        {
            data[i] = i < columns ? 1000f : (i % 7) - 3;
            if (i >= columns) expected += data[i];
        }
        var source = ArmedCowPair(data, new[] { 2, columns }, out var peer);

        var row = source.Slice(1);

        Assert.Equal(expected, engine.TensorSum(row), 1);
        Assert.True(source.IsCowShared, "summing a view must not privatize the source");
        Assert.True(peer.IsCowShared, "summing a view must not privatize the peer");
    }

    [Fact]
    public void CpuTensorSum_OfADeferredTensor_RunsItsInitializerFirst()
    {
        var engine = new AiDotNet.Tensors.Engines.CpuEngine();
        var floats = Tensor<float>.CreateDeferred(new[] { 3 }, t => t.CopyFromArray(new float[] { 10, 20, 30 }));
        var doubles = Tensor<double>.CreateDeferred(new[] { 3 }, t => t.CopyFromArray(new double[] { 1, 2, 4 }));

        Assert.Equal(60f, engine.TensorSum(floats));
        Assert.Equal(7d, engine.TensorSum(doubles));
    }

    [Fact]
    public void CpuElementwiseAndReductionFastPaths_ReadCowSharedOperands()
    {
        var engine = new AiDotNet.Tensors.Engines.CpuEngine();
        float[] data = { -1.5f, 2, -0.25f, 4, 0.5f, -3 };
        var plain = new Tensor<float>((float[])data.Clone(), new[] { 2, 3 });
        var source = ArmedCowPair(data, new[] { 2, 3 }, out var peer);

        void StillShared(string op)
        {
            Assert.True(source.IsCowShared, $"{op} privatized the source");
            Assert.True(peer.IsCowShared, $"{op} privatized the peer");
        }

        foreach (var operand in new[] { source, peer })
        {
            Assert.Equal(engine.ReLU(plain).ToArray(), engine.ReLU(operand).ToArray());
            StillShared("ReLU");
            Assert.Equal(engine.Sigmoid(plain).ToArray(), engine.Sigmoid(operand).ToArray());
            StillShared("Sigmoid");
            Assert.Equal(engine.TensorAbs(plain).ToArray(), engine.TensorAbs(operand).ToArray());
            StillShared("TensorAbs");
            Assert.Equal(engine.TensorMultiplyScalar(plain, 2f).ToArray(), engine.TensorMultiplyScalar(operand, 2f).ToArray());
            StillShared("TensorMultiplyScalar");
            Assert.Equal(engine.TensorSum(plain), engine.TensorSum(operand));
            StillShared("TensorSum");
            Assert.Equal(engine.ReduceMean(plain, new[] { 1 }, false).ToArray(), engine.ReduceMean(operand, new[] { 1 }, false).ToArray());
            StillShared("ReduceMean");
            Assert.Equal(engine.BatchMatMul(plain.Reshape(new[] { 1, 2, 3 }), plain.Reshape(new[] { 1, 3, 2 })).ToArray(),
                engine.BatchMatMul(operand.Reshape(new[] { 1, 2, 3 }), operand.Reshape(new[] { 1, 3, 2 })).ToArray());
            StillShared("BatchMatMul");
        }

        source[new[] { 0, 0 }] = 99f; // a write after the reads still leaves the peer unchanged
        Assert.Equal(data, peer.ToArray());
        Assert.Equal(99f, source.ToArray()[0]);
    }
}
