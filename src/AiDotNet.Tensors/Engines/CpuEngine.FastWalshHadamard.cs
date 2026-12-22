using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    /// <inheritdoc/>
    public virtual Tensor<T> TensorFastWalshHadamard<T>(Tensor<T> input, int blockSize = 64, int axis = -1)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));

        if (GraphMode.IsActive && TryRecordCompiledOp(
                "TensorFastWalshHadamard",
                new Tensor<T>?[] { input },
                e => e.TensorFastWalshHadamard(input, blockSize, axis),
                out var compiledNode,
                // A pure function of its input, so an inference trace replays it like a training trace does.
                inInferenceTrace: true))
        {
            return compiledNode;
        }

        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HostBoundary);

        int d = ValidateFastWalshHadamard(input, blockSize, axis, out int outer, out int axisLen, out int inner);

        var outShape = (int[])input._shape.Clone();
        var output = new Tensor<T>(outShape);

        if (input.Length > 0)
        {
            var source = input.IsContiguous ? input : input.Contiguous();
            int numBlocks = axisLen / blockSize;

            using var srcLease = source.Lease();
            var srcSpan = srcLease.Span;
            var dstArr = output.GetDataArrayForWrite();
            var dstSpan = dstArr.AsSpan();
            srcSpan.CopyTo(dstSpan);

            if (dstArr is float[] dstFloat)
            {
                FastWalshHadamardInPlaceFloat(dstFloat.AsSpan(), outer, axisLen, inner, blockSize, numBlocks);
            }
            else if (dstArr is double[] dstDouble)
            {
                FastWalshHadamardInPlaceDouble(dstDouble.AsSpan(), outer, axisLen, inner, blockSize, numBlocks);
            }
            else
            {
                FastWalshHadamardInPlaceGeneric(dstSpan, outer, axisLen, inner, blockSize, numBlocks);
            }
        }

        DifferentiableOps.RecordUnary(
            "TensorFastWalshHadamard",
            output,
            input,
            FastWalshHadamardBackward<T>,
            new object[] { blockSize, d });

        return output;
    }

    /// <summary>
    /// Validates a <see cref="TensorFastWalshHadamard{T}"/> request and returns the normalized axis, with the tensor
    /// viewed as [<paramref name="outer"/>, <paramref name="axisLen"/>, <paramref name="inner"/>] around it.
    /// </summary>
    internal static int ValidateFastWalshHadamard<T>(Tensor<T> input, int blockSize, int axis,
        out int outer, out int axisLen, out int inner)
    {
        if (input.Rank == 0)
            throw new ArgumentException("Input tensor must have rank >= 1.", nameof(input));

        // The transform scales by 1/sqrt(blockSize), which an integer element type rounds to zero.
        if (typeof(T) != typeof(float) && typeof(T) != typeof(double))
        {
            var ops = MathHelper.GetNumericOperations<T>();
            // An integer type rounds 0.5 to 0 or 1; any fractional type keeps it to well within a quarter.
            if (Math.Abs(ops.ToDouble(ops.FromDouble(0.5)) - 0.5) >= 0.25)
                throw new NotSupportedException(
                    $"TensorFastWalshHadamard needs a fractional element type to apply its 1/sqrt(blockSize) scale; {typeof(T).Name} cannot represent it.");
        }

        int d = axis < 0 ? axis + input.Rank : axis;
        if (d < 0 || d >= input.Rank)
            throw new ArgumentOutOfRangeException(nameof(axis), axis, $"Axis {axis} is out of bounds for rank {input.Rank}.");

        if (blockSize < 2 || (blockSize & (blockSize - 1)) != 0)
            throw new ArgumentOutOfRangeException(nameof(blockSize), blockSize, "blockSize must be a power of 2 >= 2.");

        axisLen = input._shape[d];
        if (axisLen <= 0 || axisLen % blockSize != 0)
            throw new ArgumentException($"Axis {d} length ({axisLen}) must be a positive multiple of blockSize ({blockSize}).", nameof(blockSize));

        outer = 1;
        for (int i = 0; i < d; i++)
            outer *= input._shape[i];
        inner = 1;
        for (int i = d + 1; i < input.Rank; i++)
            inner *= input._shape[i];
        return d;
    }

    private static void FastWalshHadamardInPlaceFloat(
        Span<float> data,
        int outer,
        int axisLen,
        int inner,
        int blockSize,
        int numBlocks)
    {
        float scale = (float)(1.0 / Math.Sqrt(blockSize));
        int blockElements = blockSize * inner;

        if (inner == 1)
        {
            int totalBlocks = outer * numBlocks;
            for (int blk = 0; blk < totalBlocks; blk++)
            {
                int baseOff = blk * blockSize;
                for (int h = 1; h < blockSize; h <<= 1)
                {
                    int step = h << 1;
                    for (int i = 0; i < blockSize; i += step)
                    {
                        int offA = baseOff + i;
                        int offB = offA + h;
                        for (int j = 0; j < h; j++)
                        {
                            float u = data[offA + j];
                            float v = data[offB + j];
                            data[offA + j] = u + v;
                            data[offB + j] = u - v;
                        }
                    }
                }

                for (int k = 0; k < blockSize; k++)
                    data[baseOff + k] *= scale;
            }
            return;
        }

        for (int o = 0; o < outer; o++)
        {
            int outerBase = o * axisLen * inner;
            for (int b = 0; b < numBlocks; b++)
            {
                int baseOff = outerBase + b * blockElements;
                for (int h = 1; h < blockSize; h <<= 1)
                {
                    int step = h << 1;
                    int hStride = h * inner;
                    for (int i = 0; i < blockSize; i += step)
                    {
                        for (int j = 0; j < h; j++)
                        {
                            int offA = baseOff + (i + j) * inner;
                            int offB = offA + hStride;
                            for (int s = 0; s < inner; s++)
                            {
                                float u = data[offA + s];
                                float v = data[offB + s];
                                data[offA + s] = u + v;
                                data[offB + s] = u - v;
                            }
                        }
                    }
                }

                for (int k = 0; k < blockElements; k++)
                    data[baseOff + k] *= scale;
            }
        }
    }

    private static void FastWalshHadamardInPlaceDouble(
        Span<double> data,
        int outer,
        int axisLen,
        int inner,
        int blockSize,
        int numBlocks)
    {
        double scale = 1.0 / Math.Sqrt(blockSize);
        int blockElements = blockSize * inner;

        if (inner == 1)
        {
            int totalBlocks = outer * numBlocks;
            for (int blk = 0; blk < totalBlocks; blk++)
            {
                int baseOff = blk * blockSize;
                for (int h = 1; h < blockSize; h <<= 1)
                {
                    int step = h << 1;
                    for (int i = 0; i < blockSize; i += step)
                    {
                        int offA = baseOff + i;
                        int offB = offA + h;
                        for (int j = 0; j < h; j++)
                        {
                            double u = data[offA + j];
                            double v = data[offB + j];
                            data[offA + j] = u + v;
                            data[offB + j] = u - v;
                        }
                    }
                }

                for (int k = 0; k < blockSize; k++)
                    data[baseOff + k] *= scale;
            }
            return;
        }

        for (int o = 0; o < outer; o++)
        {
            int outerBase = o * axisLen * inner;
            for (int b = 0; b < numBlocks; b++)
            {
                int baseOff = outerBase + b * blockElements;
                for (int h = 1; h < blockSize; h <<= 1)
                {
                    int step = h << 1;
                    int hStride = h * inner;
                    for (int i = 0; i < blockSize; i += step)
                    {
                        for (int j = 0; j < h; j++)
                        {
                            int offA = baseOff + (i + j) * inner;
                            int offB = offA + hStride;
                            for (int s = 0; s < inner; s++)
                            {
                                double u = data[offA + s];
                                double v = data[offB + s];
                                data[offA + s] = u + v;
                                data[offB + s] = u - v;
                            }
                        }
                    }
                }

                for (int k = 0; k < blockElements; k++)
                    data[baseOff + k] *= scale;
            }
        }
    }

    [ScalarKernel("Generic fallback for non-float/double T; float and double use specialized span loops.")]
    private static void FastWalshHadamardInPlaceGeneric<T>(
        Span<T> data,
        int outer,
        int axisLen,
        int inner,
        int blockSize,
        int numBlocks)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int blockElements = blockSize * inner;
        if (typeof(T) == typeof(Half) || typeof(T) == typeof(NumericOperations.BFloat16)
            || typeof(T) == typeof(NumericOperations.Float8E4M3) || typeof(T) == typeof(NumericOperations.Float8E5M2))
        {
            // Half, BFloat16, the 8-bit floats: the unnormalized butterflies grow by sqrt(blockSize) past the input
            // (64 values of 8 sum to 512, past Float8E4M3's 448) and the scale itself can underflow the type (1/sqrt(8192)
            // in Float8E4M3), so each block is transformed in double and rounded to T once, as the result.
            var block = ArrayPool<double>.Shared.Rent(blockElements);
            try
            {
                var blockSpan = block.AsSpan(0, blockElements);
                for (int o = 0; o < outer; o++)
                    for (int b = 0; b < numBlocks; b++)
                    {
                        int baseOff = o * axisLen * inner + b * blockElements;
                        for (int k = 0; k < blockElements; k++) block[k] = ops.ToDouble(data[baseOff + k]);
                        FastWalshHadamardInPlaceDouble(blockSpan, 1, blockSize, inner, blockSize, 1);
                        for (int k = 0; k < blockElements; k++) data[baseOff + k] = ops.FromDouble(block[k]);
                    }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(block);
            }
            return;
        }
        if (ComplexFastWalshHadamard<T>.Run is { } complex)
        {
            // The transform has real coefficients, so a complex block is two real transforms: each component takes its own
            // type's path (a narrow component is widened and rounded once, like the real narrow types above).
            int len = data.Length;
            var all = ArrayPool<T>.Shared.Rent(len);
#if NETCOREAPP2_1_OR_GREATER || NETSTANDARD2_1_OR_GREATER
            bool clear = RuntimeHelpers.IsReferenceOrContainsReferences<T>();
#else
            bool clear = !typeof(T).IsValueType;
#endif
            try
            {
                data.CopyTo(all);
                complex(all, outer, axisLen, inner, blockSize, numBlocks);
                all.AsSpan(0, len).CopyTo(data);
            }
            finally
            {
                ArrayPool<T>.Shared.Return(all, clear);
            }
            return;
        }
        // decimal and the other fractional types: their own arithmetic (wider than double).
        T scale = ops.FromDouble(1.0 / Math.Sqrt(blockSize));

        for (int o = 0; o < outer; o++)
        {
            int outerBase = o * axisLen * inner;
            for (int b = 0; b < numBlocks; b++)
            {
                int baseOff = outerBase + b * blockElements;
                for (int h = 1; h < blockSize; h <<= 1)
                {
                    int step = h << 1;
                    int hStride = h * inner;
                    for (int i = 0; i < blockSize; i += step)
                    {
                        for (int j = 0; j < h; j++)
                        {
                            int offA = baseOff + (i + j) * inner;
                            int offB = offA + hStride;
                            for (int s = 0; s < inner; s++)
                            {
                                T u = data[offA + s];
                                T v = data[offB + s];
                                data[offA + s] = ops.Add(u, v);
                                data[offB + s] = ops.Subtract(u, v);
                            }
                        }
                    }
                }

                for (int k = 0; k < blockElements; k++)
                    data[baseOff + k] = ops.Multiply(data[baseOff + k], scale);
            }
        }
    }

    private static class ComplexFastWalshHadamard<T>
    {
        // Null unless T is Complex<C>; then the split-component transform over C.
        public static readonly Action<T[], int, int, int, int, int>? Run =
            typeof(T).IsGenericType && typeof(T).GetGenericTypeDefinition() == typeof(Complex<>)
                ? (Action<T[], int, int, int, int, int>)typeof(CpuEngine)
                    .GetMethod(nameof(FastWalshHadamardComplex), System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!
                    .MakeGenericMethod(typeof(T).GetGenericArguments()[0])
                    .CreateDelegate(typeof(Action<T[], int, int, int, int, int>))
                : null;
    }

    private static void FastWalshHadamardComplex<C>(Complex<C>[] data, int outer, int axisLen, int inner, int blockSize, int numBlocks)
    {
        var re = new C[data.Length];
        var im = new C[data.Length];
        for (int i = 0; i < data.Length; i++) { re[i] = data[i].Real; im[i] = data[i].Imaginary; }
        FastWalshHadamardComponent(re, outer, axisLen, inner, blockSize, numBlocks);
        FastWalshHadamardComponent(im, outer, axisLen, inner, blockSize, numBlocks);
        for (int i = 0; i < data.Length; i++) data[i] = new Complex<C>(re[i], im[i]);
    }

    private static void FastWalshHadamardComponent<C>(C[] part, int outer, int axisLen, int inner, int blockSize, int numBlocks)
    {
        if (part is float[] single)
            FastWalshHadamardInPlaceFloat(single.AsSpan(), outer, axisLen, inner, blockSize, numBlocks);
        else if (part is double[] wide)
            FastWalshHadamardInPlaceDouble(wide.AsSpan(), outer, axisLen, inner, blockSize, numBlocks);
        else
            FastWalshHadamardInPlaceGeneric(part.AsSpan(), outer, axisLen, inner, blockSize, numBlocks);
    }

    // Normalized FWHT is symmetric and orthogonal (H^T = H, H^2 = I), so the VJP is FWHT itself.
    internal static void FastWalshHadamardBackward<T>(
        Tensor<T> gradOutput,
        Tensor<T>[] inputs,
        Tensor<T> output,
        object[] savedState,
        IEngine engine,
        Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (!DifferentiableOps.IsGradientRequired(inputs[0]))
            return;

        int blockSize = (int)savedState[0];
        int axis = (int)savedState[1];
        var gradInput = engine.TensorFastWalshHadamard(gradOutput, blockSize, axis);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], gradInput, engine);
    }
}
