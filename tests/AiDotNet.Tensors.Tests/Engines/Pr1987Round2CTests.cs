using System;
using System.Buffers;
using System.Reflection;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using AiDotNet.Tensors.Engines.Simd.Sparse;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Fft;
using AiDotNet.Tensors.LinearAlgebra.Sparse;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class Pr1987Round2CTests
{
    // A readback that cannot copy must throw so AnnGpuDispatch's catch takes the CPU fallback instead of handing back
    // the stale contents of a pooled destination. A buffer that is not host-visible cannot be mapped for reading;
    // building one needs no GPU because neither the constructor nor the failing read touches the device.
    private static VulkanBuffer CreateDeviceLocalBufferWithoutDevice(int elementCount)
    {
        var ctor = typeof(VulkanBuffer).GetConstructor(
            BindingFlags.Instance | BindingFlags.NonPublic, null,
            new[] { typeof(VulkanDevice), typeof(int), typeof(uint), typeof(bool) }, null);
        Assert.NotNull(ctor);
        return (VulkanBuffer)ctor!.Invoke(new object?[] { null, elementCount, 0u, false });
    }

    [Fact]
    public void VulkanReadData_FromUnreadableBuffer_ThrowsInsteadOfLeavingDestinationUntouched()
    {
        var buffer = CreateDeviceLocalBufferWithoutDevice(4);
        var destination = new float[] { 7f, 7f, 7f, 7f };
        Assert.Throws<InvalidOperationException>(() => buffer.ReadData(destination));
    }

    [Fact]
    public void VulkanReadRawBytes_FromUnreadableBuffer_Throws()
    {
        var buffer = CreateDeviceLocalBufferWithoutDevice(4);
        Assert.Throws<InvalidOperationException>(() => buffer.ReadRawBytes(new byte[16]));
    }

    [Fact]
    public void RFftN_NegativeNonTrailingAxis_GradientMatchesFiniteDifference()
    {
        var engine = new CpuEngine();
        var xData = new double[] { 0.3, -0.7, 1.1, 0.25 };
        var x = new Tensor<double>((double[])xData.Clone(), new[] { 4, 1 });
        var s = new[] { 4 };
        var axes = new[] { -2 };

        var y0 = Fft.RFftN(x, s, axes);
        Assert.Equal(new[] { 6, 1 }, y0.Shape.ToArray());
        var wData = new double[] { 0.5, -0.2, 0.9, 0.4, -0.6, 0.15 };
        var weights = new Tensor<double>(wData, new[] { 6, 1 });

        Tensor<double> gradX;
        using (var tape = new GradientTape<double>())
        {
            var y = Fft.RFftN(x, s, axes);
            var loss = engine.ReduceSum(engine.TensorMultiply(y, weights), null, keepDims: false);
            gradX = tape.ComputeGradients(loss, new[] { x })[x];
        }

        const double eps = 1e-6;
        for (int idx = 0; idx < xData.Length; idx++)
        {
            var xp = (double[])xData.Clone(); xp[idx] += eps;
            var xm = (double[])xData.Clone(); xm[idx] -= eps;
            var yp = Fft.RFftN(new Tensor<double>(xp, new[] { 4, 1 }), s, axes);
            var ym = Fft.RFftN(new Tensor<double>(xm, new[] { 4, 1 }), s, axes);
            double lp = 0, lm = 0;
            for (int j = 0; j < wData.Length; j++)
            {
                lp += yp.ReadOnlyData.Span[j] * wData[j];
                lm += ym.ReadOnlyData.Span[j] * wData[j];
            }
            double fd = (lp - lm) / (2 * eps);
            Assert.InRange(Math.Abs(gradX.ReadOnlyData.Span[idx] - fd), 0.0, 1e-6);
        }
    }

    [Fact]
    public void Gmres_StartAlreadyWithinTolerance_ReturnsZeroWithoutSizingHessenberg()
    {
        var a = new Tensor<double>(new[] { 1.0 }, new[] { 1, 1 });
        var b = new Tensor<double>(new[] { 1.0 }, new[] { 1 });
        // (46341 + 1) * 46341 exceeds int.MaxValue; the solver needs no Arnoldi step here, so it must not size one.
        var x = Linalg.GMRES(a, b, maxIter: 46341, restart: 46341, tol: 2.0);
        Assert.Equal(new[] { 1 }, x.Shape.ToArray());
        Assert.Equal(0.0, x.ReadOnlyData.Span[0]);
    }

    private static void PoisonPool<T>(int size, T value)
    {
        var arr = ArrayPool<T>.Shared.Rent(size);
        arr.AsSpan().Fill(value);
        ArrayPool<T>.Shared.Return(arr);
    }

    [Fact]
    public void SparseMatMul_Float_ColumnOutsideDenseOperand_ThrowsInsteadOfReadingPool()
    {
        PoisonPool(2, 1234f);
        // 1x2 CSR whose single entry names column 2 of a 2-column matrix: B has rows 0..1 only.
        var a = SparseTensor<float>.FromCsr(1, 2, new[] { 0, 1 }, new[] { 2 }, new[] { 1f });
        var b = new Tensor<float>(new[] { 1f, 2f }, new[] { 2, 1 });
        Assert.ThrowsAny<ArgumentException>(() => SparseOps.SparseMatMul(a, b));
    }

    [Fact]
    public void SparseMatMul_Double_ColumnOutsideDenseOperand_Throws()
    {
        PoisonPool(2, 1234.0);
        var a = SparseTensor<double>.FromCsr(1, 2, new[] { 0, 1 }, new[] { 2 }, new[] { 1.0 });
        var b = new Tensor<double>(new[] { 1.0, 2.0 }, new[] { 2, 1 });
        Assert.ThrowsAny<ArgumentException>(() => SparseOps.SparseMatMul(a, b));
    }

    [Fact]
    public void SparseMatMul_NegativeColumn_Throws()
    {
        var a = SparseTensor<float>.FromCsr(1, 2, new[] { 0, 1 }, new[] { -1 }, new[] { 1f });
        var b = new Tensor<float>(new[] { 1f, 2f }, new[] { 2, 1 });
        Assert.ThrowsAny<ArgumentException>(() => SparseOps.SparseMatMul(a, b));
    }

    [Fact]
    public void CsrDenseSimd_ColumnPastLogicalOperand_ThrowsEvenWithLargerBackingArray()
    {
        var rented = new float[16];
        rented.AsSpan().Fill(1234f);
        rented[0] = 1f; rented[1] = 2f;
        var output = new float[1];
        Assert.Throws<ArgumentOutOfRangeException>(() => CsrDenseSimd.Multiply(
            new[] { 0, 1 }, new[] { 2 }, new[] { 1f }, rented.AsSpan(0, 2), output, rows: 1, n: 1));
    }

    [Fact]
    public void SparseMatMul_ValidCsr_StillMatchesDense()
    {
        // [[1, 0, 2], [0, 3, 0]] x [[1, 2], [3, 4], [5, 6]] = [[11, 14], [9, 12]]
        var a = SparseTensor<float>.FromCsr(2, 3, new[] { 0, 2, 3 }, new[] { 0, 2, 1 }, new[] { 1f, 2f, 3f });
        var b = new Tensor<float>(new[] { 1f, 2f, 3f, 4f, 5f, 6f }, new[] { 3, 2 });
        var c = SparseOps.SparseMatMul(a, b);
        Assert.Equal(new[] { 11f, 14f, 9f, 12f }, c.ReadOnlyData.Span.ToArray());
    }

    [Fact]
    public void SparseSpMV_TypedPaths_MatchExpectedAndRejectBadColumns()
    {
        var af = SparseTensor<float>.FromCsr(2, 3, new[] { 0, 2, 3 }, new[] { 0, 2, 1 }, new[] { 1f, 2f, 3f });
        var yf = SparseOps.SparseSpMV(af, new Tensor<float>(new[] { 1f, 2f, 3f }, new[] { 3 }));
        Assert.Equal(new[] { 7f, 6f }, yf.ReadOnlyData.Span.ToArray());

        var ad = SparseTensor<double>.FromCsr(2, 3, new[] { 0, 2, 3 }, new[] { 0, 2, 1 }, new[] { 1.0, 2.0, 3.0 });
        var yd = SparseOps.SparseSpMV(ad, new Tensor<double>(new[] { 1.0, 2.0, 3.0 }, new[] { 3 }));
        Assert.Equal(new[] { 7.0, 6.0 }, yd.ReadOnlyData.Span.ToArray());

        var bad = SparseTensor<float>.FromCsr(1, 3, new[] { 0, 1 }, new[] { 3 }, new[] { 1f });
        Assert.ThrowsAny<ArgumentException>(() => SparseOps.SparseSpMV(bad, new Tensor<float>(new[] { 1f, 2f, 3f }, new[] { 3 })));
    }
}
