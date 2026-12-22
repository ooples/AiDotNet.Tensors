using System;
using System.Buffers;
using System.Collections.Generic;
using System.Threading;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.BlasManaged;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.NumericOperations;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    private readonly AsyncLocal<CpuProductScope[]?> _cpuProductScopes = new();

    /// <summary>
    /// Selects the operand precision for float matmul, linear and Conv2D in this execution context.
    /// Inside a BF16 or FP16 scope an eager product and a graph traced inside the scope store both operands
    /// in that 16-bit format and run a reduced-precision kernel that accumulates in FP32 (see
    /// <see cref="CpuReducedPrecision"/> for the kernel this machine runs). Each backward product also rounds
    /// its incoming gradient and runs the same kernel. Bias, reduction and optimizer arithmetic retain FP32.
    /// A graph keeps the precision in which it was traced on later replays.
    /// <para>On CPUs with native BF16 dot products (AVX-512-BF16, AMX-BF16) BF16 subnormal operands count as zero and
    /// subnormal results flush, as in other native BF16 GEMMs (see <see cref="CpuReducedPrecision.IsFasterThanFloat32"/>).</para>
    /// </summary>
    /// <param name="precision">BFloat16 or Float16, or Float32 to suspend narrowing in a nested scope.</param>
    public IDisposable EnterCpuMatMulAutocast(PrecisionMode precision)
    {
        if (SupportsGpu)
            throw new NotSupportedException("CPU matmul autocast requires a CPU engine.");
        if (precision is not (PrecisionMode.BFloat16 or PrecisionMode.Float16 or PrecisionMode.Float32))
            throw new NotSupportedException($"CPU matmul autocast supports BF16, FP16 and FP32, requested {precision}.");
        var scope = new CpuProductScope(this, precision);
        var previous = _cpuProductScopes.Value ?? Array.Empty<CpuProductScope>();
        var scopes = new CpuProductScope[previous.Length + 1];
        previous.CopyTo(scopes, 0);
        scopes[previous.Length] = scope;
        _cpuProductScopes.Value = scopes;
        return scope;
    }

    private sealed class CpuProductScope : IDisposable
    {
        private readonly CpuEngine _engine;
        internal readonly PrecisionMode Precision;

        internal CpuProductScope(CpuEngine engine, PrecisionMode precision)
        {
            _engine = engine;
            Precision = precision;
        }

        public void Dispose()
        {
            var scopes = _engine._cpuProductScopes.Value;
            if (scopes is null) return;
            int index = Array.IndexOf(scopes, this);
            if (index < 0) return;
            if (scopes.Length == 1)
            {
                _engine._cpuProductScopes.Value = null;
                return;
            }
            var remaining = new CpuProductScope[scopes.Length - 1];
            Array.Copy(scopes, remaining, index);
            Array.Copy(scopes, index + 1, remaining, index, remaining.Length - index);
            _engine._cpuProductScopes.Value = remaining;
        }
    }

    /// <summary>The 16-bit operand format of float products in this context, or null for FP32.</summary>
    internal ReducedPrecisionFormat? CpuReducedProductFormat<T>()
    {
        if (typeof(T) != typeof(float) || _cpuProductScopes.Value is not { Length: > 0 } scopes || GemmAutocastExemption.Active)
            return null;
        return scopes[scopes.Length - 1].Precision switch
        {
            PrecisionMode.BFloat16 => ReducedPrecisionFormat.BFloat16,
            PrecisionMode.Float16 => ReducedPrecisionFormat.Float16,
            _ => null,
        };
    }

    /// <summary>Float products in this context run a reduced-precision kernel.</summary>
    internal bool CpuReducedPrecisionProducts<T>() => CpuReducedProductFormat<T>() is not null;

    // ── MatMul ─────────────────────────────────────────────────────────────────────────────

    private sealed class MatMulPlan
    {
        internal ReducedPrecisionFormat Format;
        internal bool Transposed;
        internal int Batches, M, N, K;
        internal bool BroadcastB;
    }

    // a: [..., M, K]; b: [K, N] (or [N, K] transposed), or the same batch dims as a, or batch dims all 1.
    private static MatMulPlan? PlanReducedMatMul(int[] a, int[] b, bool transposed, ReducedPrecisionFormat format)
    {
        int aRank = a.Length, bRank = b.Length;
        int m = a[aRank - 2], k = a[aRank - 1];
        int n = transposed ? b[bRank - 2] : b[bRank - 1];
        int kb = transposed ? b[bRank - 1] : b[bRank - 2];
        if (k != kb) throw new ArgumentException($"Matmul inner dimensions differ: {k} and {kb}.");
        long aBatch = 1, bBatch = 1;
        for (int i = 0; i < aRank - 2; i++) aBatch *= a[i];
        for (int i = 0; i < bRank - 2; i++) bBatch *= b[i];
        var plan = new MatMulPlan { Format = format, Transposed = transposed, N = n, K = k };
        if (bRank == 2)
        {
            long rows = aBatch * m;
            if (rows > int.MaxValue) return null;
            plan.Batches = 1;
            plan.M = (int)rows;
            return plan;
        }
        if (bBatch != 1)
        {
            if (aRank != bRank) return null;
            for (int i = 0; i < aRank - 2; i++) if (a[i] != b[i]) return null;
        }
        if (aRank < bRank || aBatch > int.MaxValue) return null;
        plan.Batches = (int)aBatch;
        plan.M = m;
        plan.BroadcastB = bBatch == 1 && aBatch > 1;
        return plan;
    }

    private static int[] MatMulOutputShape(int[] a, int n)
    {
        var shape = (int[])a.Clone();
        shape[shape.Length - 1] = n;
        return shape;
    }

    private Tensor<T> ReducedPrecisionMatMul<T>(Tensor<T> a, Tensor<T> b, bool transposed)
    {
        var format = CpuReducedProductFormat<T>()!.Value;
        var left = CastTensorReference<float>(a)!;
        var right = CastTensorReference<float>(b)!;
        // Packed (NCHWc) operands keep the rounding path, whose boundaries restore each operand's layout in backward.
        var plan = left.Layout == LinearAlgebra.TensorLayout.Nchw && right.Layout == LinearAlgebra.TensorLayout.Nchw
            ? PlanReducedMatMul(left._shape, right._shape, transposed, format) : null;
        if (plan is null) return RoundedOperandMatMul(a, b, transposed, format);
        var shape = MatMulOutputShape(left._shape, plan.N);
        string name = format == ReducedPrecisionFormat.BFloat16 ? "CpuBFloat16MatMul" : "CpuFloat16MatMul";
        var saved = new object[] { plan };
        Tensor<float> result;
        if (GraphMode.Current is { } graph)
        {
            graph.BindEngineIfUnset(this);
            result = graph.RecordBinary(LazyNodeType.Custom, name, left, right, shape,
                (engine, output) => ReducedMatMulInto(engine, plan, left, right, output), ReducedMatMulBackward, saved);
        }
        else
        {
            result = AutoTensorCache.RentOrAllocate<float>(shape);
            ReducedMatMulInto(this, plan, left, right, result);
            DifferentiableOps.RecordBinary(name, result, left, right, ReducedMatMulBackward, saved);
        }
        return CastTensorReference<T>(result)!;
    }

    private static unsafe void ReducedMatMulInto(IEngine engine, MatMulPlan plan, Tensor<float> a, Tensor<float> b, Tensor<float> output)
    {
        var a16 = ToReducedPrecision(engine, plan.Format, a, out int aLength);
        var b16 = ToReducedPrecision(engine, plan.Format, b, out _);
        try
        {
            var destination = output.AsWritableSpan();
            long aStride = (long)plan.M * plan.K, bStride = plan.BroadcastB ? 0 : (long)plan.K * plan.N;
            long cStride = (long)plan.M * plan.N;
            fixed (ushort* pa = a16)
            fixed (ushort* pb = b16)
            fixed (float* pc = destination)
            {
                for (int batch = 0; batch < plan.Batches; batch++)
                {
                    ReducedPrecisionGemm.Gemm(plan.Format, pa + batch * aStride, plan.K, 1,
                        pb + batch * bStride, plan.Transposed ? 1 : plan.N, plan.Transposed ? plan.K : 1,
                        pc + batch * cStride, plan.N, plan.M, plan.N, plan.K);
                }
            }
        }
        finally
        {
            ArrayPool<ushort>.Shared.Return(a16);
            ArrayPool<ushort>.Shared.Return(b16);
        }
    }

    // dA = dY·Bᵀ (dY·B when B is stored transposed); dB = Aᵀ·dY (dYᵀ·A when transposed). Both run the kernel.
    private static unsafe void ReducedMatMulBackward(Tensor<float> grad, Tensor<float>[] inputs, Tensor<float> output,
        object[] saved, IEngine engine, Dictionary<Tensor<float>, Tensor<float>> grads)
    {
        var plan = (MatMulPlan)saved[0];
        bool needA = DifferentiableOps.IsGradientRequired(inputs[0]);
        bool needB = DifferentiableOps.IsGradientRequired(inputs[1]);
        if (!needA && !needB) return;
        var a = inputs[0];
        var b = inputs[1];
        // Under create-graph the gradients are differentiated again, so they come from recorded ops.
        if (DifferentiableOps._isBackwardCreateGraph)
        {
            RecordedMatMulBackward(plan, grad, a, b, needA, needB, engine, grads);
            return;
        }
        var g16 = ToReducedPrecision(engine, plan.Format, grad, out _);
        var a16 = needB ? ToReducedPrecision(engine, plan.Format, a, out _) : null;
        var b16 = needA ? ToReducedPrecision(engine, plan.Format, b, out _) : null;
        try
        {
            int m = plan.M, n = plan.N, k = plan.K;
            long aStride = (long)m * k, bStride = plan.BroadcastB ? 0 : (long)k * n, gStride = (long)m * n;
            fixed (ushort* pg = g16)
            fixed (ushort* pa = a16)
            fixed (ushort* pb = b16)
            {
                if (needA)
                {
                    var dA = new Tensor<float>((int[])a._shape.Clone());
                    fixed (float* pd = dA.AsWritableSpan())
                    {
                        for (int batch = 0; batch < plan.Batches; batch++)
                        {
                            ushort* bb = pb + batch * bStride;
                            ReducedPrecisionGemm.Gemm(plan.Format, pg + batch * gStride, n, 1,
                                bb, plan.Transposed ? k : 1, plan.Transposed ? 1 : n,
                                pd + batch * aStride, k, m, k, n);
                        }
                    }
                    DifferentiableOps.AccumulateGrad(grads, a, dA, engine);
                }
                if (needB)
                {
                    var dB = new Tensor<float>((int[])b._shape.Clone());
                    int rows = plan.Transposed ? n : k, cols = plan.Transposed ? k : n;
                    float[]? partial = plan.BroadcastB && plan.Batches > 1 ? new float[rows * cols] : null;
                    fixed (float* pd = dB.AsWritableSpan())
                    fixed (float* pp = partial)
                    {
                        for (int batch = 0; batch < plan.Batches; batch++)
                        {
                            float* target = partial is not null && batch > 0 ? pp
                                : pd + (plan.BroadcastB ? 0 : batch * bStride);
                            ushort* ga = pg + batch * gStride, aa = pa + batch * aStride;
                            if (plan.Transposed)
                                ReducedPrecisionGemm.Gemm(plan.Format, ga, 1, n, aa, k, 1, target, k, n, k, m);
                            else
                                ReducedPrecisionGemm.Gemm(plan.Format, aa, 1, k, ga, n, 1, target, n, k, n, m);
                            if (target == pp)
                                for (int i = 0; i < rows * cols; i++) pd[i] += pp[i];
                        }
                    }
                    DifferentiableOps.AccumulateGrad(grads, b, dB, engine);
                }
            }
        }
        finally
        {
            ArrayPool<ushort>.Shared.Return(g16);
            if (a16 is not null) ArrayPool<ushort>.Shared.Return(a16);
            if (b16 is not null) ArrayPool<ushort>.Shared.Return(b16);
        }
    }

    // Create-graph backward: dA = dY·Bᵀ and dB = Aᵀ·dY as recorded FP32 products of the operands and dY rounded to the
    // format through recorded boundaries, so each gradient stays connected to the other operand and to dY.
    private static void RecordedMatMulBackward(MatMulPlan plan, Tensor<float> grad, Tensor<float> a, Tensor<float> b,
        bool needA, bool needB, IEngine engine, Dictionary<Tensor<float>, Tensor<float>> grads)
    {
        if (!engine.TryGet<CpuEngine>(out var cpu))
            throw new InvalidOperationException("The reduced-precision CPU product must be differentiated with a CPU engine.");
        var format = plan.Format;
        var g = cpu.RoundingBoundary(grad, roundForward: true, format);
        var left = needB ? cpu.RoundingBoundary(a, roundForward: true, format) : null;
        var right = needA ? cpu.RoundingBoundary(b, roundForward: true, format) : null;
        Tensor<float>? dA = null, dB = null;
        using (GemmAutocastExemption.Enter())
        {
            if (plan.Batches == 1 || plan.BroadcastB)
            {
                int rows = plan.Batches * plan.M;
                var g2 = cpu.Reshape(g, new[] { rows, plan.N });
                if (right is not null)
                {
                    var b2 = cpu.Reshape(right, plan.Transposed ? new[] { plan.N, plan.K } : new[] { plan.K, plan.N });
                    dA = cpu.Reshape(cpu.TensorMatMul(g2, plan.Transposed ? b2 : cpu.TensorTranspose(b2)), a._shape);
                }
                if (left is not null)
                {
                    var a2 = cpu.Reshape(left, new[] { rows, plan.K });
                    var product = plan.Transposed ? cpu.TensorMatMul(cpu.TensorTranspose(g2), a2)
                        : cpu.TensorMatMul(cpu.TensorTranspose(a2), g2);
                    dB = cpu.Reshape(product, b._shape);
                }
            }
            else
            {
                int rank = a.Rank;
                var swap = new int[rank];
                for (int i = 0; i < rank; i++) swap[i] = i;
                swap[rank - 2] = rank - 1;
                swap[rank - 1] = rank - 2;
                if (right is not null) dA = cpu.TensorMatMul(g, plan.Transposed ? right : cpu.TensorPermute(right, swap));
                if (left is not null)
                    dB = plan.Transposed ? cpu.TensorMatMul(cpu.TensorPermute(g, swap), left)
                        : cpu.TensorMatMul(cpu.TensorPermute(left, swap), g);
            }
        }
        if (dA is not null) DifferentiableOps.AccumulateGrad(grads, a, dA, engine);
        if (dB is not null) DifferentiableOps.AccumulateGrad(grads, b, dB, engine);
    }

    // Rounds a tensor's logical (NCHW, row-major) elements into a pooled 16-bit buffer.
    private static ushort[] ToReducedPrecision(IEngine engine, ReducedPrecisionFormat format, Tensor<float> tensor, out int length)
    {
        length = tensor.Length;
        var buffer = ArrayPool<ushort>.Shared.Rent(Math.Max(length, 1));
        if (tensor.Layout != LinearAlgebra.TensorLayout.Nchw) tensor = engine.ReorderToNchw(tensor);
        if (tensor.IsContiguous)
        {
            ReducedPrecisionGemm.Convert(format, tensor.AsSpan(), buffer);
            return buffer;
        }
        for (int i = 0; i < length; i++)
        {
            float value = tensor.GetFlat(i);
            buffer[i] = format == ReducedPrecisionFormat.BFloat16
                ? ReducedPrecisionGemm.ToBFloat16Bits(value) : ReducedPrecisionGemm.ToHalfBits(value);
        }
        return buffer;
    }

    // ── Conv2D ─────────────────────────────────────────────────────────────────────────────

    // 32 Mi elements: 64 MiB of 16-bit columns and 128 MiB for the FP32 product or column gradient.
    private const long MaxReducedIm2ColElements = 32L << 20;

    private sealed class ConvPlan
    {
        internal ReducedPrecisionFormat Format;
        internal int Batch, Channels, Height, Width, Filters, KernelH, KernelW, OutH, OutW;
        internal int StrideH, StrideW, PadH, PadW, DilationH, DilationW;
        internal object[] RecordedState => new object[]
            { new[] { StrideH, StrideW }, new[] { PadH, PadW }, new[] { DilationH, DilationW } };
        internal int Depth => Channels * KernelH * KernelW;
        internal int Pixels => OutH * OutW;
    }

    private Tensor<T> ReducedPrecisionConv2D<T>(Tensor<T> input, Tensor<T> kernel, int[] stride, int[] padding, int[] dilation)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (kernel is null) throw new ArgumentNullException(nameof(kernel));
        var format = CpuReducedProductFormat<T>()!.Value;
        var x = CastTensorReference<float>(input)!;
        var w = CastTensorReference<float>(kernel)!;
        if (stride is null) throw new ArgumentException("Conv2D stride cannot be null.", nameof(stride));
        if (padding is null) throw new ArgumentException("Conv2D padding cannot be null.", nameof(padding));
        if (dilation is null) throw new ArgumentException("Conv2D dilation cannot be null.", nameof(dilation));
        // A packed kernel keeps the rounding path, whose boundary restores its layout in backward.
        if (x.Rank != 4 || w.Rank != 4 || stride.Length != 2 || padding.Length != 2 || dilation.Length != 2
            || w.Layout != LinearAlgebra.TensorLayout.Nchw)
            return RoundedOperandConv2D(input, kernel, stride, padding, dilation, format);
        var logical = x.Layout != LinearAlgebra.TensorLayout.Nchw ? ReorderToNchw(x)._shape : x._shape;
        var plan = new ConvPlan
        {
            Format = format, Batch = logical[0], Channels = logical[1], Height = logical[2], Width = logical[3],
            Filters = w._shape[0], KernelH = w._shape[2], KernelW = w._shape[3],
            StrideH = stride[0], StrideW = stride[1], PadH = padding[0], PadW = padding[1],
            DilationH = dilation[0], DilationW = dilation[1],
        };
        if (w._shape[1] != plan.Channels)
            throw new ArgumentException($"Conv2D kernel expects {w._shape[1]} input channels, the input has {plan.Channels}.");
        if (plan.StrideH <= 0 || plan.StrideW <= 0 || plan.DilationH <= 0 || plan.DilationW <= 0)
            throw new ArgumentException("Conv2D stride and dilation must be positive.");
        plan.OutH = (plan.Height + 2 * plan.PadH - plan.DilationH * (plan.KernelH - 1) - 1) / plan.StrideH + 1;
        plan.OutW = (plan.Width + 2 * plan.PadW - plan.DilationW * (plan.KernelW - 1) - 1) / plan.StrideW + 1;
        if (plan.OutH <= 0 || plan.OutW <= 0)
            throw new ArgumentException("Conv2D output would be empty for this input, kernel, padding and dilation.");
        // The im2col columns (16-bit) and the FP32 product / column gradient are whole buffers: above the budget the
        // rounding path runs the engine's tiled FP32 convolution instead.
        long columns = (long)plan.Batch * plan.Pixels;
        if ((long)plan.Depth * columns > MaxReducedIm2ColElements || (long)plan.Filters * columns > MaxReducedIm2ColElements)
            return RoundedOperandConv2D(input, kernel, stride, padding, dilation, format);
        var shape = new[] { plan.Batch, plan.Filters, plan.OutH, plan.OutW };
        string name = format == ReducedPrecisionFormat.BFloat16 ? "CpuBFloat16Conv2D" : "CpuFloat16Conv2D";
        var saved = new object[] { plan };
        Tensor<float> result;
        if (GraphMode.Current is { } graph)
        {
            graph.BindEngineIfUnset(this);
            result = graph.RecordBinary(LazyNodeType.Custom, name, x, w, shape,
                (engine, output) => ReducedConvInto(engine, plan, x, w, output), ReducedConvBackward, saved);
        }
        else
        {
            result = AutoTensorCache.RentOrAllocate<float>(shape);
            ReducedConvInto(this, plan, x, w, result);
            DifferentiableOps.RecordBinary(name, result, x, w, ReducedConvBackward, saved);
        }
        return CastTensorReference<T>(result)!;
    }

    // Columns [Depth × (Batch·Pixels)]: column n·Pixels + s holds the receptive field of output pixel s of image n.
    private static ushort[] Im2Col(ConvPlan plan, ushort[] x16)
    {
        int depth = plan.Depth, pixels = plan.Pixels, columns = plan.Batch * pixels;
        var col = ArrayPool<ushort>.Shared.Rent(Math.Max(1, depth * columns));
        int hw = plan.Height * plan.Width;
        System.Threading.Tasks.Parallel.For(0, depth, q =>
        {
            int c = q / (plan.KernelH * plan.KernelW), r = q % (plan.KernelH * plan.KernelW);
            int kh = r / plan.KernelW, kw = r % plan.KernelW;
            int row = q * columns;
            for (int n = 0; n < plan.Batch; n++)
            {
                int image = (n * plan.Channels + c) * hw;
                for (int oh = 0; oh < plan.OutH; oh++)
                {
                    int ih = oh * plan.StrideH - plan.PadH + kh * plan.DilationH;
                    int dst = row + n * pixels + oh * plan.OutW;
                    for (int ow = 0; ow < plan.OutW; ow++)
                    {
                        int iw = ow * plan.StrideW - plan.PadW + kw * plan.DilationW;
                        col[dst + ow] = (uint)ih < (uint)plan.Height && (uint)iw < (uint)plan.Width
                            ? x16[image + ih * plan.Width + iw] : (ushort)0;
                    }
                }
            }
        });
        return col;
    }

    private static unsafe void ReducedConvInto(IEngine engine, ConvPlan plan, Tensor<float> input, Tensor<float> kernel, Tensor<float> output)
    {
        var x16 = ToReducedPrecision(engine, plan.Format, input, out _);
        var w16 = ToReducedPrecision(engine, plan.Format, kernel, out _);
        ushort[]? col = null;
        int pixels = plan.Pixels, columns = plan.Batch * pixels, filters = plan.Filters;
        var product = ArrayPool<float>.Shared.Rent(Math.Max(1, filters * columns));
        try
        {
            col = Im2Col(plan, x16);
            fixed (ushort* pw = w16)
            fixed (ushort* pcol = col)
            fixed (float* pp = product)
                ReducedPrecisionGemm.Gemm(plan.Format, pw, plan.Depth, 1, pcol, columns, 1, pp, columns,
                    filters, columns, plan.Depth);
            // [Filters × (Batch·Pixels)] -> [Batch, Filters, Pixels].
            var destination = output.AsWritableSpan();
            for (int f = 0; f < filters; f++)
                for (int n = 0; n < plan.Batch; n++)
                    new ReadOnlySpan<float>(product, f * columns + n * pixels, pixels)
                        .CopyTo(destination.Slice((n * filters + f) * pixels, pixels));
        }
        finally
        {
            ArrayPool<ushort>.Shared.Return(x16);
            ArrayPool<ushort>.Shared.Return(w16);
            if (col is not null) ArrayPool<ushort>.Shared.Return(col);
            ArrayPool<float>.Shared.Return(product);
        }
    }

    // dW = G·colsᵀ (A·Bᵀ), dCols = Wᵀ·G (Aᵀ·B) scattered back by col2im; G is dY as [Filters × (Batch·Pixels)].
    private static unsafe void ReducedConvBackward(Tensor<float> grad, Tensor<float>[] inputs, Tensor<float> output,
        object[] saved, IEngine engine, Dictionary<Tensor<float>, Tensor<float>> grads)
    {
        var plan = (ConvPlan)saved[0];
        bool needInput = DifferentiableOps.IsGradientRequired(inputs[0]);
        bool needKernel = DifferentiableOps.IsGradientRequired(inputs[1]);
        if (!needInput && !needKernel) return;
        if (DifferentiableOps._isBackwardCreateGraph)
        {
            RecordedConvBackward(plan, grad, inputs, needInput, needKernel, engine, grads);
            return;
        }
        int pixels = plan.Pixels, columns = plan.Batch * pixels, filters = plan.Filters, depth = plan.Depth;
        var gy = ToReducedPrecision(engine, plan.Format, grad, out _);
        var g16 = ArrayPool<ushort>.Shared.Rent(Math.Max(1, filters * columns));
        ushort[]? x16 = null, col = null, w16 = null;
        float[]? dCol = null;
        try
        {
            for (int n = 0; n < plan.Batch; n++)
                for (int f = 0; f < filters; f++)
                    Array.Copy(gy, (n * filters + f) * pixels, g16, f * columns + n * pixels, pixels);
            if (needKernel)
            {
                x16 = ToReducedPrecision(engine, plan.Format, inputs[0], out _);
                col = Im2Col(plan, x16);
                var dW = new Tensor<float>((int[])inputs[1]._shape.Clone());
                fixed (ushort* pg = g16)
                fixed (ushort* pcol = col)
                fixed (float* pd = dW.AsWritableSpan())
                    ReducedPrecisionGemm.Gemm(plan.Format, pg, columns, 1, pcol, 1, columns, pd, depth, filters, depth, columns);
                DifferentiableOps.AccumulateGrad(grads, inputs[1], dW, engine);
            }
            if (needInput)
            {
                w16 = ToReducedPrecision(engine, plan.Format, inputs[1], out _);
                dCol = ArrayPool<float>.Shared.Rent(Math.Max(1, depth * columns));
                fixed (ushort* pw = w16)
                fixed (ushort* pg = g16)
                fixed (float* pd = dCol)
                    ReducedPrecisionGemm.Gemm(plan.Format, pw, 1, depth, pg, columns, 1, pd, columns, depth, columns, filters);
                var dX = new Tensor<float>(new[] { plan.Batch, plan.Channels, plan.Height, plan.Width });
                Col2Im(plan, dCol, dX.AsWritableSpan());
                Tensor<float> dInput = dX;
                if (inputs[0].Layout != LinearAlgebra.TensorLayout.Nchw) dInput = engine.ReorderToNchwc(dX, inputs[0].Layout);
                DifferentiableOps.AccumulateGrad(grads, inputs[0], dInput, engine);
            }
        }
        finally
        {
            ArrayPool<ushort>.Shared.Return(gy);
            ArrayPool<ushort>.Shared.Return(g16);
            if (x16 is not null) ArrayPool<ushort>.Shared.Return(x16);
            if (col is not null) ArrayPool<ushort>.Shared.Return(col);
            if (w16 is not null) ArrayPool<ushort>.Shared.Return(w16);
            if (dCol is not null) ArrayPool<float>.Shared.Return(dCol);
        }
    }

    // Create-graph backward: the recorded Conv2D gradient ops on the rounded operands and dY, so dX stays connected
    // to the kernel and dW to the input.
    private static void RecordedConvBackward(ConvPlan plan, Tensor<float> grad, Tensor<float>[] inputs, bool needInput,
        bool needKernel, IEngine engine, Dictionary<Tensor<float>, Tensor<float>> grads)
    {
        if (!engine.TryGet<CpuEngine>(out var cpu))
            throw new InvalidOperationException("The reduced-precision CPU convolution must be differentiated with a CPU engine.");
        var g = cpu.RoundingBoundary(grad, roundForward: true, plan.Format);
        var state = plan.RecordedState;
        using (GemmAutocastExemption.Enter())
        {
            if (needInput)
            {
                var w = cpu.RoundingBoundary(inputs[1], roundForward: true, plan.Format);
                var dX = BackwardFunctions<float>.Conv2DInputGradRecorded(g, w,
                    new[] { plan.Batch, plan.Channels, plan.Height, plan.Width }, state, engine);
                if (inputs[0].Layout != LinearAlgebra.TensorLayout.Nchw) dX = engine.ReorderToNchwc(dX, inputs[0].Layout);
                DifferentiableOps.AccumulateGrad(grads, inputs[0], dX, engine);
            }
            if (needKernel)
            {
                // The boundary records inputs[0] itself (it reorders packed storage while copying), so dW stays
                // connected to the input even when the input is NCHWc.
                var xr = cpu.RoundingBoundary(inputs[0], roundForward: true, plan.Format);
                var dW = BackwardFunctions<float>.Conv2DKernelGradRecorded(g, xr, inputs[1]._shape, state, engine);
                DifferentiableOps.AccumulateGrad(grads, inputs[1], dW, engine);
            }
        }
    }

    private static void Col2Im(ConvPlan plan, float[] dCol, Span<float> dx)
    {
        int columns = plan.Batch * plan.Pixels, hw = plan.Height * plan.Width, kk = plan.KernelH * plan.KernelW;
        for (int n = 0; n < plan.Batch; n++)
            for (int c = 0; c < plan.Channels; c++)
            {
                int image = (n * plan.Channels + c) * hw;
                for (int r = 0; r < kk; r++)
                {
                    int kh = r / plan.KernelW, kw = r % plan.KernelW;
                    int row = (c * kk + r) * columns + n * plan.Pixels;
                    for (int oh = 0; oh < plan.OutH; oh++)
                    {
                        int ih = oh * plan.StrideH - plan.PadH + kh * plan.DilationH;
                        if ((uint)ih >= (uint)plan.Height) continue;
                        for (int ow = 0; ow < plan.OutW; ow++)
                        {
                            int iw = ow * plan.StrideW - plan.PadW + kw * plan.DilationW;
                            if ((uint)iw < (uint)plan.Width) dx[image + ih * plan.Width + iw] += dCol[row + oh * plan.OutW + ow];
                        }
                    }
                }
            }
    }

    // ── Shapes the kernels do not cover: round operands to the format and run the FP32 product ─────────

    private Tensor<T> RoundedOperandMatMul<T>(Tensor<T> a, Tensor<T> b, bool transposed, ReducedPrecisionFormat format)
    {
        using var inner = GemmAutocastExemption.Enter();
        var left = RoundingBoundary(a, roundForward: true, format);
        var right = RoundingBoundary(b, roundForward: true, format);
        var product = transposed ? TensorMatMulTransposed(left, right) : TensorMatMul(left, right);
        return RoundingBoundary(product, roundForward: false, format);
    }

    private Tensor<T> RoundedOperandConv2D<T>(Tensor<T> input, Tensor<T> kernel, int[] stride, int[] padding, int[] dilation,
        ReducedPrecisionFormat format)
    {
        using var inner = GemmAutocastExemption.Enter();
        var product = Conv2D(RoundingBoundary(input, roundForward: true, format), RoundingBoundary(kernel, roundForward: true, format),
            stride, padding, dilation);
        return RoundingBoundary(product, roundForward: false, format);
    }

    // A forward boundary rounds the operand; a product boundary passes the value and rounds dY in backward.
    private Tensor<T> RoundingBoundary<T>(Tensor<T> tensor, bool roundForward, ReducedPrecisionFormat format)
    {
        var source = CastTensorReference<float>(tensor)!;
        string name = roundForward ? "CpuReducedPrecisionOperand" : "CpuReducedPrecisionProductGradient";
        BackwardFunction<float> backward = roundForward ? PassGradient : RoundGradient;
        var saved = new object[] { format };
        Tensor<float> result;
        if (GraphMode.Current is { } graph)
        {
            graph.BindEngineIfUnset(this);
            result = graph.RecordUnary(LazyNodeType.Custom, name, source, source._shape,
                (engine, output) => CopyRoundingBoundary(engine, source, output, roundForward, format), backward, saved);
        }
        else
        {
            result = AutoTensorCache.RentOrAllocate<float>(source._shape);
            CopyRoundingBoundary(this, source, result, roundForward, format);
            DifferentiableOps.RecordUnary(name, result, source, backward, saved);
        }
        return CastTensorReference<T>(result)!;
    }

    private static void CopyRoundingBoundary(IEngine engine, Tensor<float> input, Tensor<float> output, bool round,
        ReducedPrecisionFormat format)
    {
        if (input.Layout != LinearAlgebra.TensorLayout.Nchw) input = engine.ReorderToNchw(input);
        var destination = output.AsWritableSpan();
        if (input.IsContiguous)
        {
            var source = input.AsSpan();
            if (!round)
            {
                source.CopyTo(destination);
                return;
            }
            if (format == ReducedPrecisionFormat.BFloat16)
            {
                RoundToBFloat16InFloat32(source, destination);
                return;
            }
            for (int i = 0; i < source.Length; i++)
                destination[i] = ReducedPrecisionGemm.HalfBitsToSingle(ReducedPrecisionGemm.ToHalfBits(source[i]));
            return;
        }
        for (int i = 0; i < input.Length; i++)
            destination[i] = round ? Round(input.GetFlat(i)) : input.GetFlat(i);

        float Round(float value) => format == ReducedPrecisionFormat.BFloat16
            ? ReducedPrecisionGemm.BFloat16BitsToSingle(ReducedPrecisionGemm.ToBFloat16Bits(value))
            : ReducedPrecisionGemm.HalfBitsToSingle(ReducedPrecisionGemm.ToHalfBits(value));
    }

    private static void RoundToBFloat16InFloat32(ReadOnlySpan<float> source, Span<float> destination)
    {
        int len = source.Length;
        int i = 0;
#if NET5_0_OR_GREATER
        if (System.Runtime.Intrinsics.X86.Avx2.IsSupported && len >= 8)
        {
            var v7FFF = System.Runtime.Intrinsics.Vector256.Create(0x7FFFu);
            var vOne = System.Runtime.Intrinsics.Vector256.Create(1u);
            var vUpperMask = System.Runtime.Intrinsics.Vector256.Create(0xFFFF0000u);
            var vExpMask = System.Runtime.Intrinsics.Vector256.Create(0x7F800000u);
            var vMantMask = System.Runtime.Intrinsics.Vector256.Create(0x007FFFFFu);
            var vQuietBit = System.Runtime.Intrinsics.Vector256.Create(0x00400000u);
            var vZero = System.Runtime.Intrinsics.Vector256<uint>.Zero;
            ref float srcRef = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(source);
            ref float dstRef = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(destination);
            int simdLen = len & ~7;
            for (; i < simdLen; i += 8)
            {
                var u = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref srcRef, (nuint)i).AsUInt32();
                var lsb = System.Runtime.Intrinsics.X86.Avx2.And(System.Runtime.Intrinsics.X86.Avx2.ShiftRightLogical(u, 16), vOne);
                var rounded = System.Runtime.Intrinsics.X86.Avx2.And(
                    System.Runtime.Intrinsics.X86.Avx2.Add(u, System.Runtime.Intrinsics.X86.Avx2.Add(v7FFF, lsb)),
                    vUpperMask);
                // NaN check: exp == 0x7F800000 and mantissa != 0 -> preserve quiet NaN payload
                var isExpAllOnes = System.Runtime.Intrinsics.X86.Avx2.CompareEqual(
                    System.Runtime.Intrinsics.X86.Avx2.And(u, vExpMask), vExpMask);
                var isMantZero = System.Runtime.Intrinsics.X86.Avx2.CompareEqual(
                    System.Runtime.Intrinsics.X86.Avx2.And(u, vMantMask), vZero);
                var isNan = System.Runtime.Intrinsics.X86.Avx2.AndNot(isMantZero, isExpAllOnes);
                var nanVal = System.Runtime.Intrinsics.X86.Avx2.And(
                    System.Runtime.Intrinsics.X86.Avx2.Or(u, vQuietBit), vUpperMask);
                var result = System.Runtime.Intrinsics.X86.Avx2.BlendVariable(rounded.AsByte(), nanVal.AsByte(), isNan.AsByte()).AsSingle();
                System.Runtime.Intrinsics.Vector256.StoreUnsafe(result, ref dstRef, (nuint)i);
            }
        }
#endif
        for (; i < len; i++)
            destination[i] = ReducedPrecisionGemm.BFloat16BitsToSingle(ReducedPrecisionGemm.ToBFloat16Bits(source[i]));
    }

    private static void PassGradient(Tensor<float> grad, Tensor<float>[] inputs, Tensor<float> output,
        object[] saved, IEngine engine, Dictionary<Tensor<float>, Tensor<float>> grads)
    {
        if (!DifferentiableOps.IsGradientRequired(inputs[0])) return;
        if (inputs[0].Layout != LinearAlgebra.TensorLayout.Nchw) grad = engine.ReorderToNchwc(grad, inputs[0].Layout);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    private static void RoundGradient(Tensor<float> grad, Tensor<float>[] inputs, Tensor<float> output,
        object[] saved, IEngine engine, Dictionary<Tensor<float>, Tensor<float>> grads)
    {
        if (!DifferentiableOps.IsGradientRequired(inputs[0])) return;
        var rounded = new Tensor<float>((int[])grad._shape.Clone());
        CopyRoundingBoundary(engine, grad, rounded, round: true, (ReducedPrecisionFormat)saved[0]);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], rounded, engine);
    }
}
