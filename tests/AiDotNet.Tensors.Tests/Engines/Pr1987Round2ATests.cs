using System;
using System.IO;
using System.IO.Compression;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Regressions for PR #1987 round-2 review findings: NMS with a negative threshold, read-only borrows that must not mark
/// tracked arrays escaped (GRU, sparse SpMV), PNG short-raster rejection, TensorChunk near int.MaxValue and SpSpMM float
/// arithmetic on both sides of the workspace width cutoff.
/// </summary>
// Shares the tracker's collection: these observe process-wide tracking state.
[Collection("ResultBufferTracker")]
public sealed class Pr1987Round2ATests
{
    // ---- NMS -------------------------------------------------------------------------------------------------------

    private static int[] RunNms<T>(double threshold, Func<double, T> from)
    {
        var boxes = new Tensor<T>(new[] { 2, 4 });
        double[] coords = { 0, 0, 1, 1, 2, 2, 3, 3 };   // disjoint unit boxes
        for (int i = 0; i < coords.Length; i++) boxes[i / 4, i % 4] = from(coords[i]);
        var scores = new Tensor<T>(new[] { 2 });
        scores.SetFlat(0, from(2));
        scores.SetFlat(1, from(1));
        var keep = new CpuEngine().Nms(boxes, scores, threshold);
        var result = new int[keep.Length];
        for (int i = 0; i < result.Length; i++) result[i] = keep.GetFlat(i);
        return result;
    }

    [Fact]
    public void Nms_DisjointBoxes_NegativeThreshold_SuppressesLikeTheGenericPath()
    {
        // IoU 0 exceeds -0.1, so the lower-scored box is suppressed on every element type.
        Assert.Equal(new[] { 0 }, RunNms(-0.1, v => (float)v));
        Assert.Equal(new[] { 0 }, RunNms(-0.1, v => v));
        Assert.Equal(new[] { 0 }, RunNms(-0.1, v => (decimal)v));
    }

    [Fact]
    public void Nms_DisjointBoxes_ZeroThreshold_KeepsBoth()
    {
        Assert.Equal(new[] { 0, 1 }, RunNms(0.0, v => (float)v));
        Assert.Equal(new[] { 0, 1 }, RunNms(0.0, v => v));
        Assert.Equal(new[] { 0, 1 }, RunNms(0.0, v => (decimal)v));
    }

    // ---- Escape tracking -------------------------------------------------------------------------------------------

    // Large enough (> the 85,000-byte default threshold) that the tracker tracks it where recycling is enabled.
    private static float[] Filled(int length, float scale)
    {
        var array = new float[length];
        for (int i = 0; i < length; i++) array[i] = (float)Math.Sin(i * 0.37) * scale;
        return array;
    }

    private static bool IsTracked(float[] array) => ResultBufferTracker.Find(array) is not null;

    [Fact]
    public void GruSequence_ForwardAndBackward_DoNotMarkTrackedWeightsEscaped()
    {
        var engine = new CpuEngine();
        int B = 2, T = 3, In = 64, H = 128;
        var wIhArr = Filled(3 * H * In, 0.05f);
        var wHhArr = Filled(3 * H * H, 0.05f);
        var wIh = Tensor<float>.FromPooledMemory(wIhArr.AsMemory(), new[] { 3 * H, In }, wIhArr);
        var wHh = Tensor<float>.FromPooledMemory(wHhArr.AsMemory(), new[] { 3 * H, H }, wHhArr);
        Assert.Equal(ResultBufferTracker.Enabled, IsTracked(wIhArr));
        Assert.Equal(ResultBufferTracker.Enabled, IsTracked(wHhArr));
        bool trackedBefore = IsTracked(wIhArr) && IsTracked(wHhArr);

        var x = new Tensor<float>(new[] { B, T, In });
        for (int i = 0; i < x.Length; i++) x.SetFlat(i, (float)Math.Cos(i * 0.11));
        var bIh = new Tensor<float>(new[] { 3 * H });
        var bHh = new Tensor<float>(new[] { 3 * H });

        // Forward without a tape.
        var plain = engine.GruSequenceForward(x, null, wIh, wHh, bIh, bHh, returnSequences: true);
        Assert.Equal(trackedBefore, IsTracked(wIhArr));
        Assert.Equal(trackedBefore, IsTracked(wHhArr));

        // Forward and backward on a tape: the backward borrows both weights again.
        Tensor<float> taped;
        using (var tape = new GradientTape<float>())
        {
            taped = engine.GruSequenceForward(x, null, wIh, wHh, bIh, bHh, returnSequences: true);
            var loss = engine.ReduceSum(engine.TensorMultiply(taped, taped), null, keepDims: false);
            var grads = tape.ComputeGradients(loss, new[] { x, wIh, wHh });
            Assert.Equal(new[] { B, T, In }, grads[x]._shape);
        }
        Assert.Equal(trackedBefore, IsTracked(wIhArr));
        Assert.Equal(trackedBefore, IsTracked(wHhArr));
        for (int i = 0; i < plain.Length; i++) Assert.Equal(plain.GetFlat(i), taped.GetFlat(i));
        GC.KeepAlive(wIh);
        GC.KeepAlive(wHh);
    }

    [Fact]
    public void SpMV_AndTranspose_DoNotMarkTrackedDenseVectorEscaped()
    {
        var engine = CpuSparseEngine.Instance;
        const int N = 30000;
        var sparse = new SparseTensor<float>(N, N, new[] { 0, 5, N - 1 }, new[] { 3, N - 1, 0 }, new[] { 2f, 3f, 4f });
        var dArr = Filled(N, 1f);
        var dense = Vector<float>.FromPooledMemory(dArr.AsMemory(), dArr);
        Assert.Equal(ResultBufferTracker.Enabled, IsTracked(dArr));
        bool trackedBefore = IsTracked(dArr);

        var y = engine.SpMV(sparse, dense);
        Assert.Equal(trackedBefore, IsTracked(dArr));
        Assert.Equal(2f * dArr[3], y[0]);
        Assert.Equal(3f * dArr[N - 1], y[5]);
        Assert.Equal(4f * dArr[0], y[N - 1]);

        var yt = engine.SpMVTranspose(sparse, dense);
        Assert.Equal(trackedBefore, IsTracked(dArr));
        Assert.Equal(2f * dArr[0], yt[3]);
        Assert.Equal(3f * dArr[5], yt[N - 1]);
        Assert.Equal(4f * dArr[N - 1], yt[0]);

        var dDArr = new double[N];
        for (int i = 0; i < N; i++) dDArr[i] = dArr[i];
        var denseD = Vector<double>.FromPooledMemory(dDArr.AsMemory(), dDArr);
        bool trackedBeforeD = ResultBufferTracker.Find(dDArr) is not null;
        Assert.Equal(ResultBufferTracker.Enabled, trackedBeforeD);
        var sparseD = new SparseTensor<double>(N, N, new[] { 0, 5, N - 1 }, new[] { 3, N - 1, 0 }, new[] { 2.0, 3.0, 4.0 });
        var yd = engine.SpMV(sparseD, denseD);
        var ytd = engine.SpMVTranspose(sparseD, denseD);
        Assert.Equal(trackedBeforeD, ResultBufferTracker.Find(dDArr) is not null);
        Assert.Equal(2.0 * dDArr[3], yd[0]);
        Assert.Equal(4.0 * dDArr[N - 1], ytd[0]);
        GC.KeepAlive(dense);
        GC.KeepAlive(denseD);
    }

    // ---- PNG -------------------------------------------------------------------------------------------------------

    private static void WriteChunk(MemoryStream png, string type, byte[] data)
    {
        void Be(int v) { png.WriteByte((byte)(v >> 24)); png.WriteByte((byte)(v >> 16)); png.WriteByte((byte)(v >> 8)); png.WriteByte((byte)v); }
        Be(data.Length);
        var t = System.Text.Encoding.ASCII.GetBytes(type);
        png.Write(t, 0, 4);
        png.Write(data, 0, data.Length);
        Be(0);   // CRC (not checked)
    }

    [Fact]
    public void PngDecode_EmptyRaster_RejectedBeforeAllocatingTheOutput()
    {
        const int W = 4096, Hgt = 4096;   // RGBA: a 64 MB output buffer if allocated
        var png = new MemoryStream();
        png.Write(new byte[] { 137, 80, 78, 71, 13, 10, 26, 10 }, 0, 8);
        var ihdr = new byte[13];
        ihdr[0] = W >> 24; ihdr[1] = (W >> 16) & 0xFF; ihdr[2] = (W >> 8) & 0xFF; ihdr[3] = W & 0xFF;
        ihdr[4] = Hgt >> 24; ihdr[5] = (Hgt >> 16) & 0xFF; ihdr[6] = (Hgt >> 8) & 0xFF; ihdr[7] = Hgt & 0xFF;
        ihdr[8] = 8; ihdr[9] = 6;
        WriteChunk(png, "IHDR", ihdr);
        var deflated = new MemoryStream();
        using (var d = new DeflateStream(deflated, CompressionMode.Compress, leaveOpen: true)) { }
        var idat = new MemoryStream();
        idat.WriteByte(0x78); idat.WriteByte(0x9C);
        var body = deflated.ToArray();
        idat.Write(body, 0, body.Length);
        WriteChunk(png, "IDAT", idat.ToArray());
        WriteChunk(png, "IEND", Array.Empty<byte>());
        var bytes = png.ToArray();

#if NET5_0_OR_GREATER
        long before = GC.GetAllocatedBytesForCurrentThread();
#endif
        var ex = Assert.Throws<InvalidDataException>(() => PngCodec.Decode(bytes));
        Assert.Contains("truncated raster", ex.Message);
#if NET5_0_OR_GREATER
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.True(allocated < 16L * 1024 * 1024, $"a short raster allocated {allocated} bytes before it was rejected");
#endif
    }

    // ---- TensorChunk -----------------------------------------------------------------------------------------------

    [Fact]
    public void TensorChunk_ExtentNearIntMax_AdvancesByTheActualChunkSize()
    {
        var tensor = new Tensor<float>(new[] { int.MaxValue, 0 });
        var parts = new CpuEngine().TensorChunk(tensor, 2, 0);
        Assert.Equal(2, parts.Length);
        Assert.Equal(new[] { 1073741824, 0 }, parts[0]._shape);
        Assert.Equal(new[] { 1073741823, 0 }, parts[1]._shape);
    }

    // ---- SpSpMM ----------------------------------------------------------------------------------------------------

    private static SparseTensor<float> SpSpMMAtWidth(int width)
    {
        var a = new SparseTensor<float>(1, 3, new[] { 0, 0, 0 }, new[] { 0, 1, 2 }, new[] { 16777216f, 1f, -16777216f });
        var b = new SparseTensor<float>(3, width, new[] { 0, 1, 2 }, new[] { 0, 0, 0 }, new[] { 1f, 1f, 1f });
        return CpuSparseEngine.Instance.SpSpMM(a, b);
    }

    [Fact]
    public void SpSpMM_Float_SameArithmeticOnBothSidesOfTheWorkspaceCutoff()
    {
        // In float, 16777216 + 1 rounds back to 16777216, so the sum is exactly 0 and the entry is omitted.
        var pooled = SpSpMMAtWidth(65536);
        var dictionary = SpSpMMAtWidth(65537);
        Assert.Equal(dictionary.NonZeroCount, pooled.NonZeroCount);
        Assert.Equal(0, pooled.NonZeroCount);
    }
}
