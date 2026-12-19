// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>PR #1987 review round 2 (B): GPU validation overflow, einsum sparse/alias, hash-grid tape, RoIAlign memory.</summary>
public class Pr1987Round2BTests
{
    private sealed class Buffer : IGpuBuffer
    {
        internal Buffer(long bytes) => SizeInBytes = bytes;
        public GpuElementType ElementType => GpuElementType.Float32;
        public int Size => 4;
        public long SizeInBytes { get; }
        public IntPtr Handle => IntPtr.Zero;
        public void Dispose() { }
    }

    // ---- Shared convolution validator (HIP / Metal / OpenCL / CUDA / Vulkan / WebGPU) --------------------------------

    [Fact]
    public void CausalConvValidation_ByteCountOverflow_IsRejected()
    {
        // total = 2^30 * 2^30 * 4 = 2^62 fits in long, but total * sizeof(float) = 2^64 wraps to 0, which every
        // four-float buffer "satisfied" before, so the kernel's grid-stride loop ran far past the buffers.
        var small = new Buffer(16);
        Assert.ThrowsAny<ArgumentException>(() => QuantDequantValidation.ValidateCausalDepthwiseConv1dSilu(
            small, small, small, 1073741824, 1073741824, 4, 1, out _));
    }

    [Fact]
    public void CausalConvValidation_WeightByteCountOverflow_IsRejected()
    {
        var small = new Buffer(16);
        // channels * kernelSize * sizeof(float) = (2^31 - 1)^2 * 4 passes long.MaxValue and used to wrap.
        Assert.ThrowsAny<ArgumentException>(() => QuantDequantValidation.ValidateCausalDepthwiseConv1dSilu(
            new Buffer(long.MaxValue), small, new Buffer(long.MaxValue), 1, 1, int.MaxValue, int.MaxValue, out _));
    }

    [Fact]
    public void Fp8Validation_ByteCountOverflow_IsRejected()
    {
        var small = new Buffer(16);
        Assert.ThrowsAny<ArgumentException>(() => QuantDequantValidation.ValidateDequantFp8E4M3Scaled2D(
            new Buffer(long.MaxValue), new Buffer(long.MaxValue), small, int.MaxValue, int.MaxValue, int.MaxValue, 1, out _));
    }

    [Fact]
    public void CausalConvValidation_ExactSizes_StillAccepted()
    {
        Assert.True(QuantDequantValidation.ValidateCausalDepthwiseConv1dSilu(
            new Buffer(2 * 3 * 4 * 4), new Buffer(4 * 2 * 4), new Buffer(2 * 3 * 4 * 4), 2, 3, 4, 2, out long total));
        Assert.Equal(24, total);
    }

    // ---- Einsum ------------------------------------------------------------------------------------------------------

    [Fact]
    public void Einsum_FullReduction_OfSparseFloat_SumsThroughIndexer()
    {
        var x = new SparseTensor<float>(3, 3, new[] { 0, 1 }, new[] { 0, 2 }, new Vector<float>(new[] { 7f, 8f }));
        var r = new CpuEngine().TensorEinsum("ij->", x);
        Assert.Equal(15f, r.ToArray()[0]);
    }

    [Fact]
    public void Einsum_FullReduction_OfSparseDouble_SumsThroughIndexer()
    {
        var x = new SparseTensor<double>(2, 4, new[] { 1, 0 }, new[] { 3, 1 }, new Vector<double>(new[] { 2.5, -1.0 }));
        var r = new CpuEngine().TensorEinsum("ij->", x);
        Assert.Equal(1.5, r.ToArray()[0]);
    }

    [Fact]
    public void Einsum_EllipsisIdentity_ResultDoesNotAliasInput()
    {
        var x = new Tensor<float>(new[] { 2, 3 });
        for (int i = 0; i < x.Length; i++) x[i] = i + 1;
        var r = new CpuEngine().TensorEinsum("...i->...i", x);
        Assert.Equal(x.ToArray(), r.ToArray());
        for (int i = 0; i < r.Length; i++) r[i] = -100f;
        for (int i = 0; i < x.Length; i++) Assert.Equal(i + 1f, x[i]);
    }

    [Fact]
    public void Einsum_PlainIdentity_ResultDoesNotAliasInput()
    {
        var x = new Tensor<double>(new[] { 4 });
        for (int i = 0; i < x.Length; i++) x[i] = i + 0.5;
        var r = new CpuEngine().TensorEinsum("i->i", x);
        r[0] = 99.0;
        Assert.Equal(0.5, x[0]);
    }

    // ---- Instant-NGP hash grid ---------------------------------------------------------------------------------------

    private static Tensor<float> Strided(int rows, int cols, int seed)
    {
        // A [cols, rows] tensor transposed to a non-contiguous [rows, cols] view.
        var rng = new Random(seed);
        var baseT = new Tensor<float>(new[] { cols, rows });
        for (int i = 0; i < baseT.Length; i++) baseT[i] = (float)rng.NextDouble();
        var view = baseT.Transpose(new[] { 1, 0 });
        Assert.False(view.IsContiguous);
        return view;
    }

    private static Tensor<float> Copy(Tensor<float> t)
    {
        var c = new Tensor<float>(t.Shape.ToArray());
        var src = t.ToArray();
        for (int i = 0; i < src.Length; i++) c[i] = src[i];
        return c;
    }

    [Fact]
    public void HashEncoding_StridedOperands_RecordNothingOnTape_AndMatchContiguous()
    {
        const int points = 5, levels = 2, features = 2, tableSize = 16;
        var positions = Strided(points, 3, 1);
        var tables = new Tensor<float>[levels];
        for (int l = 0; l < levels; l++) tables[l] = Strided(tableSize, features, 10 + l);
        var gradOut = Strided(points, levels * features, 99);

        var denseTables = new Tensor<float>[levels];
        for (int l = 0; l < levels; l++) denseTables[l] = Copy(tables[l]);
        var expectedEnc = InstantNGPOperations.MultiresolutionHashEncoding(Copy(positions), denseTables, 4, 1.5, features);
        var expectedGrad = InstantNGPOperations.MultiresolutionHashEncodingBackward(
            Copy(positions), denseTables, 4, 1.5, features, Copy(gradOut));

        Tensor<float> enc;
        Tensor<float>[] grads;
        using (var tape = new GradientTape<float>())
        {
            enc = InstantNGPOperations.MultiresolutionHashEncoding(positions, tables, 4, 1.5, features);
            grads = InstantNGPOperations.MultiresolutionHashEncodingBackward(positions, tables, 4, 1.5, features, gradOut);
            Assert.Equal(0, tape.EntryCount);
        }

        Assert.Equal(expectedEnc.ToArray(), enc.ToArray());
        for (int l = 0; l < levels; l++) Assert.Equal(expectedGrad[l].ToArray(), grads[l].ToArray());
    }

    [Fact]
    public void HashEncoding_StridedDouble_RecordsNothingOnTape()
    {
        const int points = 4, features = 2, tableSize = 8;
        var posBase = new Tensor<double>(new[] { 3, points });
        var tblBase = new Tensor<double>(new[] { features, tableSize });
        var rng = new Random(3);
        for (int i = 0; i < posBase.Length; i++) posBase[i] = rng.NextDouble();
        for (int i = 0; i < tblBase.Length; i++) tblBase[i] = rng.NextDouble() - 0.5;
        var positions = posBase.Transpose(new[] { 1, 0 });
        var table = tblBase.Transpose(new[] { 1, 0 });

        using var tape = new GradientTape<double>();
        var enc = InstantNGPOperations.MultiresolutionHashEncoding(positions, new[] { table }, 4, 1.5, features);
        Assert.Equal(0, tape.EntryCount);
        Assert.Equal(new[] { points, features }, enc.Shape.ToArray());
    }

    // ---- RoIAlign ----------------------------------------------------------------------------------------------------

    private static long AllocatedBytes()
    {
#if NETCOREAPP
        return GC.GetAllocatedBytesForCurrentThread();
#else
        AppDomain.MonitoringIsEnabled = true;
        return AppDomain.CurrentDomain.MonitoringTotalAllocatedMemorySize;
#endif
    }

    [Fact]
    public void RoIAlign_UnlimitedBudget_LargeBoundOffImage_DoesNotRentTheWholeBound()
    {
        // One bin, ratio 4096: a bound of 4 * 4096 * 4096 = 67,108,864 taps (about 805 MB of offsets and weights), but the
        // RoI lies wholly outside the 4x4 image, so it stores no taps at all.
        double[] boxes = { 0, 1000, 1000, 1001, 1001 };
        var input = new double[16];
        for (int i = 0; i < input.Length; i++) input[i] = i;

        long before = AllocatedBytes();
        var output = RoIAlignPlan.Forward(boxes, 1, 4, 4, 1, 1, 1.0f, 4096, false, input, 1, long.MaxValue);
        long allocated = AllocatedBytes() - before;

        Assert.Equal(0.0, output[0]);
        Assert.True(allocated < 256L * 1024 * 1024, $"Forward allocated {allocated} bytes for a run that stores no taps.");
    }

    [Fact]
    public void RoIAlign_UnlimitedBudget_MatchesDefaultBudget()
    {
        double[] boxes = { 0, 0.5, 0.5, 3.0, 2.5, 0, 1.0, 0.0, 3.5, 3.5 };
        var input = new double[2 * 5 * 5];
        for (int i = 0; i < input.Length; i++) input[i] = Math.Sin(i * 0.3);
        var a = RoIAlignPlan.Forward(boxes, 1, 5, 5, 2, 2, 1.0f, 64, true, input, 2, long.MaxValue);
        var b = RoIAlignPlan.Forward(boxes, 1, 5, 5, 2, 2, 1.0f, 64, true, input, 2);
        Assert.Equal(b, a);
    }

    [Fact]
    public void RoIAlign_Backward_FewImagesOfLargeBatch_UsesSparseSlotsAndScattersCorrectly()
    {
        const int images = 1_000_000, size = 2;
        Assert.True(images > RoIAlignPlan.DenseSlotRange(1));
        // One RoI on the last image, covering the whole 2x2 plane, one output bin.
        double[] boxes = { images - 1, 0, 0, 1, 1 };
        var gradOut = new[] { 1.0 };
        var grad = RoIAlignPlan.Backward(boxes, images, size, size, 1, 1, 1.0f, 2, true, gradOut, 1);

        // Same RoI on a one-image batch (dense slots) gives the reference plane.
        double[] oneBox = { 0, 0, 0, 1, 1 };
        var reference = RoIAlignPlan.Backward(oneBox, 1, size, size, 1, 1, 1.0f, 2, true, gradOut, 1);

        int last = (images - 1) * size * size;
        double sum = 0;
        for (int p = 0; p < size * size; p++)
        {
            Assert.Equal(reference[p], grad[last + p]);
            sum += grad[last + p];
        }
        Assert.Equal(1.0, sum, 12);
        Assert.Equal(-1, Array.FindIndex(grad, 0, last, v => v != 0));
    }

    [Fact]
    public void RoIAlign_Backward_SparseAndDenseSlotPaths_Agree()
    {
        // RoIs on images 0 and 300 of a 301-image batch: 3 RoIs give a dense range of 76 < 301, so the sparse map runs.
        const int images = 301, size = 3;
        Assert.True(images > RoIAlignPlan.DenseSlotRange(3));
        double[] boxes = { 300, 0.2, 0.4, 2.1, 1.8, 0, 0.0, 0.0, 2.0, 2.0, 300, 1.0, 0.5, 2.5, 2.5 };
        var gradOut = new double[3 * 2 * 2 * 2];
        for (int i = 0; i < gradOut.Length; i++) gradOut[i] = 0.1 * (i + 1);
        var sparse = RoIAlignPlan.Backward(boxes, images, size, size, 2, 2, 1.0f, 0, false, gradOut, 2);

        // The same RoIs remapped to images 0/1 of a 2-image batch run the dense path.
        double[] remapped = (double[])boxes.Clone();
        remapped[0] = 1; remapped[10] = 1;
        var dense = RoIAlignPlan.Backward(remapped, 2, size, size, 2, 2, 1.0f, 0, false, gradOut, 2);

        int planeSet = 2 * size * size;
        for (int i = 0; i < planeSet; i++)
        {
            Assert.Equal(dense[i], sparse[i], 12);                        // image 0
            Assert.Equal(dense[planeSet + i], sparse[300 * planeSet + i], 12); // image 300 <-> 1
        }
    }
}
