using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuBackwardWave3Tests
{
    [Fact]
    public void SoftmaxCrossEntropy_PersistentTapeDoubleReplay_ProducesIdenticalGradients()
    {
        var engine = new CpuEngine();
        var rng = new Random(42);
        int rows = 64, cols = 256;
        var zData = new float[rows * cols];
        var tData = new float[rows * cols];
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
                zData[r * cols + c] = (float)(rng.NextDouble() * 4.0 - 2.0);
            tData[r * cols + rng.Next(cols)] = 1f;
        }

        var z = new Tensor<float>(new[] { rows, cols }, new Vector<float>(zData));
        var t = new Tensor<float>(new[] { rows, cols }, new Vector<float>(tData));

        using var tape = new GradientTape<float>(new GradientTapeOptions { Persistent = true });
        var loss = engine.TensorSoftmaxCrossEntropy(z, t);
        var grads1 = tape.ComputeGradients(loss, new[] { z });
        var g1 = grads1[z].GetDataArray().ToArray();

        var grads2 = tape.ComputeGradients(loss, new[] { z });
        var g2 = grads2[z].GetDataArray().ToArray();

        Assert.Equal(g1.Length, g2.Length);
        for (int i = 0; i < g1.Length; i++)
            Assert.Equal(g1[i], g2[i]);
    }

    [Fact]
    public void SoftmaxCrossEntropy_PersistentTapeWithExternalArenaReset_PreservesGradients()
    {
        var engine = new CpuEngine();
        var rng = new Random(99);
        int rows = 32, cols = 128;
        var zData = new float[rows * cols];
        var tData = new float[rows * cols];
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
                zData[r * cols + c] = (float)(rng.NextDouble() * 4.0 - 2.0);
            tData[r * cols + rng.Next(cols)] = 1f;
        }

        var z = new Tensor<float>(new[] { rows, cols }, new Vector<float>(zData));
        var t = new Tensor<float>(new[] { rows, cols }, new Vector<float>(tData));

        using var externalArena = AiDotNet.Tensors.Helpers.TensorArena.Create();
        using var tape = new GradientTape<float>(new GradientTapeOptions { Persistent = true });
        var loss = engine.TensorSoftmaxCrossEntropy(z, t);
        var g1 = tape.ComputeGradients(loss, new[] { z })[z].GetDataArray().ToArray();

        // Reset external arena and overwrite a same-size rental before replaying the persistent tape.
        externalArena.Reset();
        var clobber = AiDotNet.Tensors.Helpers.TensorAllocator.RentUninitialized<float>(new[] { rows * cols });
        var clobberArr = clobber.GetDataArray();
        for (int i = 0; i < clobberArr.Length; i++) clobberArr[i] = -999f;

        var g2 = tape.ComputeGradients(loss, new[] { z })[z].GetDataArray().ToArray();
        Assert.Equal(g1.Length, g2.Length);
        for (int i = 0; i < g1.Length; i++)
            Assert.Equal(g1[i], g2[i]);
    }

    [Fact]
    public void SoftmaxCrossEntropy_PersistentTapeWithNestedOtherTypeTape_PreservesGradients()
    {
        var engine = new CpuEngine();
        var rng = new Random(101);
        int rows = 32, cols = 128;
        var zData = new float[rows * cols];
        var tData = new float[rows * cols];
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
                zData[r * cols + c] = (float)(rng.NextDouble() * 4.0 - 2.0);
            tData[r * cols + rng.Next(cols)] = 1f;
        }

        var z = new Tensor<float>(new[] { rows, cols }, new Vector<float>(zData));
        var t = new Tensor<float>(new[] { rows, cols }, new Vector<float>(tData));

        using var tape = new GradientTape<float>(new GradientTapeOptions { Persistent = true });
        var loss = engine.TensorSoftmaxCrossEntropy(z, t);
        var g1 = tape.ComputeGradients(loss, new[] { z })[z].GetDataArray().ToArray();

        // A nested tape of a different element type must not reset the outer tape's owned arena.
        using (var otherTypeTape = new GradientTape<double>())
        {
            var d = new Tensor<double>(new[] { 4 }, new Vector<double>(new double[] { 1.0, 2.0, 3.0, 4.0 }));
            var dOut = engine.ReduceSum(d, null, keepDims: false);
            _ = otherTypeTape.ComputeGradients(dOut, new[] { d });
        }

        var clobber = AiDotNet.Tensors.Helpers.TensorAllocator.RentUninitialized<float>(new[] { rows * cols });
        var clobberArr = clobber.GetDataArray();
        for (int i = 0; i < clobberArr.Length; i++) clobberArr[i] = -777f;

        var g2 = tape.ComputeGradients(loss, new[] { z })[z].GetDataArray().ToArray();
        Assert.Equal(g1.Length, g2.Length);
        for (int i = 0; i < g1.Length; i++)
            Assert.Equal(g1[i], g2[i]);
    }

    [Fact]
    public void GatherRowsBackward_LargeVocabParallelPartition_MatchesReferenceWithDuplicatesAndOutOfRange()
    {
        var engine = new CpuEngine();
        var rng = new Random(123);
        int vocab = 512, rowSize = 192, count = 512;
        var tblData = new float[vocab * rowSize];
        for (int i = 0; i < tblData.Length; i++) tblData[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        var idData = new long[count];
        for (int i = 0; i < count; i++)
            idData[i] = i % 17 == 0 ? -1 : (i % 23 == 0 ? vocab + 5 : rng.Next(vocab));
        var dyData = new float[count * rowSize];
        for (int i = 0; i < dyData.Length; i++) dyData[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        var tbl = new Tensor<float>(new[] { vocab, rowSize }, new Vector<float>(tblData));
        var ids = new Tensor<long>(new[] { count }, new Vector<long>(idData));
        var dy = new Tensor<float>(new[] { count, rowSize }, new Vector<float>(dyData));

        float[] actual;
        using (var tape = new GradientTape<float>())
        {
            var y = engine.TensorGatherRows(tbl, ids);
            var loss = engine.ReduceSum(engine.TensorMultiply(y, dy), new[] { 0, 1 }, keepDims: false);
            var grads = tape.ComputeGradients(loss, new[] { tbl });
            actual = grads[tbl].GetDataArray().ToArray();
        }

        var expected = new float[vocab * rowSize];
        for (int k = 0; k < count; k++)
        {
            long row = idData[k];
            if (row < 0 || row >= vocab) continue;
            int s = k * rowSize;
            int d = (int)row * rowSize;
            for (int j = 0; j < rowSize; j++)
                expected[d + j] += dyData[s + j];
        }

        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-4f,
                $"Mismatch at {i}: expected={expected[i]}, actual={actual[i]}");
    }

    [Fact]
    public void GatherRowsBackward_AliasedFromMemoryWrappers_DoNotCorruptAccumulatedGradient()
    {
        var engine = new CpuEngine();
        var backing = new float[] { 1f, 1f };
        var wrapperA = Tensor<float>.FromMemory(new Memory<float>(backing), new[] { 2, 1 });
        var wrapperB = Tensor<float>.FromMemory(new Memory<float>(backing), new[] { 2, 1 });

        var table = new Tensor<float>(new[] { 2, 1 }, new Vector<float>(new float[] { 10f, 20f }));
        var ids = new long[] { 1, 0 };
        var output = new Tensor<float>(new[] { 2, 1 });
        var grads = new Dictionary<Tensor<float>, Tensor<float>>(ReferenceEqualityComparer<Tensor<float>>.Instance)
        {
            [table] = wrapperA
        };

        // Simulates a hook returning distinct FromMemory wrappers over the same backing array.
        CpuEngine.GatherRowsBackward(wrapperB, new[] { table }, output, new object[] { ids }, engine, grads);

        var result = grads[table].GetDataArray();
        Assert.Equal(2f, result[0], precision: 5);
        Assert.Equal(2f, result[1], precision: 5);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ReduceSum_AllAxesExplicit_MatchesFullReductionAndBackward(bool keepDims)
    {
        var engine = new CpuEngine();
        var rng = new Random(77);
        var xData = new float[32 * 64];
        float expectedSum = 0f;
        for (int i = 0; i < xData.Length; i++)
        {
            xData[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            expectedSum += xData[i];
        }

        var x = new Tensor<float>(new[] { 32, 64 }, new Vector<float>(xData));
        using var tape = new GradientTape<float>();
        var y = engine.ReduceSum(x, new[] { 0, 1 }, keepDims);
        Assert.Equal(keepDims ? new[] { 1, 1 } : Array.Empty<int>(), y.Shape.ToArray());
        Assert.True(Math.Abs(y.GetDataArray()[0] - expectedSum) <= 1e-3f);

        var grads = tape.ComputeGradients(y, new[] { x });
        var gx = grads[x].GetDataArray();
        for (int i = 0; i < gx.Length; i++)
            Assert.Equal(1f, gx[i], precision: 5);
    }
}
