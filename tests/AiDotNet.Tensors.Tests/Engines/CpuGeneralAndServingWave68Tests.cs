using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DevicePrimitives;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave68Tests
{
    private sealed class DummyGpuBuffer : IGpuBuffer
    {
        public int Size { get; }
        public long SizeInBytes => (long)Size * sizeof(float);
        public GpuElementType ElementType => GpuElementType.Float32;
        public IntPtr Handle => IntPtr.Zero;
        public DummyGpuBuffer(int size) { Size = size; }
        public void Dispose() { }
    }

    [Fact]
    public void ObjectiveSignature_BuildShapeKey_EqualForSameGeometryAndDifferentForDifferentShape()
    {
        var eng = AiDotNetEngine.Current;
        var a1 = new Tensor<float>(new[] { 4, 8 });
        var b1 = new Tensor<float>(new[] { 8, 6 });
        var a2 = new Tensor<float>(new[] { 4, 8 });
        var b2 = new Tensor<float>(new[] { 8, 6 });
        var bDiff = new Tensor<float>(new[] { 8, 5 });

        Func<Tensor<float>, Tensor<float>, Tensor<float>> fn = (x, y) => eng.TensorMatMul(x, y);
        var s1 = ObjectiveSignature.BuildShapeKey("MatMul", eng, new[] { a1, b1 }, fn);
        var s2 = ObjectiveSignature.BuildShapeKey("MatMul", eng, new[] { a2, b2 }, fn);
        var sDiff = ObjectiveSignature.BuildShapeKey("MatMul", eng, new[] { a1, bDiff }, fn);

        Assert.True(s1.Signable);
        Assert.Equal(s1, s2);
        Assert.Equal(s1.GetHashCode(), s2.GetHashCode());
        Assert.NotEqual(s1, sDiff);
    }

    [Fact]
    public void ParameterBuffer_SparseCopyAndFlattenGradients_MatchesExpectedValues()
    {
        int rows = 16, cols = 16;
        int[] rowIdx = { 0, 1, 3, 7, 12, 15 };
        int[] colIdx = { 2, 5, 0, 14, 9, 15 };
        var sparsity = new SparsityLayout(rows, cols, rowIdx, colIdx);
        var buffer = new ParameterBuffer<float>(new[] { new ParameterLayout(new[] { rows, cols }, sparsity) });

        var vals = new float[] { 1.5f, -2.0f, 3.25f, 4.5f, -0.5f, 6.0f };
        var sparseSrc = new SparseTensor<float>(rows, cols, rowIdx, colIdx, vals);
        buffer.CopyFrom(new Tensor<float>[] { sparseSrc });
        var span = buffer.GetSparseValuesReadOnlySpan(0);
        for (int i = 0; i < vals.Length; i++)
            Assert.Equal(vals[i], span[i]);

        // Dense contiguous gradient gather fast path
        var denseGrad = new Tensor<float>(new[] { rows, cols });
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                denseGrad[r, c] = r * 100f + c;

        var views = buffer.CreateAllViews();
        var flatDense = buffer.FlattenGradients(views, new Dictionary<Tensor<float>, Tensor<float>> { [views[0]] = denseGrad });
        for (int k = 0; k < rowIdx.Length; k++)
            Assert.Equal(rowIdx[k] * 100f + colIdx[k], flatDense[k]);

        // Matching sparse gradient fast path
        var sparseGrad = new SparseTensor<float>(rows, cols, rowIdx, colIdx, new float[] { 10f, 20f, 30f, 40f, 50f, 60f });
        var flatSparse = buffer.FlattenGradients(views, new Dictionary<Tensor<float>, Tensor<float>> { [views[0]] = sparseGrad });
        for (int k = 0; k < rowIdx.Length; k++)
            Assert.Equal((k + 1) * 10f, flatSparse[k]);
    }

    [Fact]
    public void FirstWriteRedirectTable_SteadyStateAndSecondConsumerBlock_Works()
    {
        var table = new FirstWriteRedirectTable();
        var c1 = new DummyGpuBuffer(64);
        var a1 = new DummyGpuBuffer(64);
        long slot1 = (1L << 32) | 0L;

        table.BeginRun();
        table.NoteContribution(c1, 1);
        table.Offer(slot1, c1, a1);
        table.EndRun(executed: true);
        Assert.Equal(1, table.Count);
        Assert.True(table.TryGetTarget(slot1, out var target));
        Assert.Same(a1, target);

        // Steady state: single consumer keeps redirect
        table.BeginRun();
        table.NoteContribution(a1, 1);
        table.EndRun(executed: true);
        Assert.Equal(1, table.Count);

        // Second consumer blocks slot permanently
        table.BeginRun();
        table.NoteContribution(a1, 1);
        table.NoteContribution(a1, 1);
        table.EndRun(executed: true);
        Assert.Equal(0, table.Count);
    }

    [Fact]
    public void ShapeInstrumenter_TracksAndFormatsCatalog()
    {
        using var probe = new ShapeInstrumenter();
        var hook = BlasProvider.ShapeLogHook;
        Assert.NotNull(hook);
        hook.Invoke(16, 32, 64, false, false);
        hook.Invoke(16, 32, 64, false, false);
        hook.Invoke(8, 8, 8, true, false);

        Assert.Equal(3, probe.TotalCalls);
        Assert.Equal(2, probe.UniqueShapes);
        var catalog = probe.GetCatalog();
        Assert.Equal(2, catalog.Count);
        Assert.Equal(2, catalog[0].Calls);
        Assert.Equal(16, catalog[0].M);
        Assert.Contains("Total calls: 3", probe.FormatCatalog());
    }

    [Fact]
    public void GpuMemoryStats_StatsAndDeviceNames_ReturnExpectedKeys()
    {
        var stats = GpuMemoryStats.Stats();
        Assert.True(stats.ContainsKey("allocated_bytes.current"));
        Assert.True(stats.ContainsKey("reserved_bytes.all.current"));
        var byAlloc = GpuMemoryStats.StatsByAllocator();
        Assert.NotNull(byAlloc);
        var devices = GpuMemoryStats.DeviceNames;
        Assert.NotNull(devices);
    }
}
