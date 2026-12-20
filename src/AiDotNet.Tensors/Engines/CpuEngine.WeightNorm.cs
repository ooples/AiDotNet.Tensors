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
    public virtual Tensor<T> TensorWeightNorm<T>(Tensor<T> direction, Tensor<T> gain, double epsilon = 1e-24)
    {
        ValidateWeightNorm(direction, gain, epsilon);
        if (GraphMode.IsActive && GraphMode.Current is { } scope)
        {
            scope.BindEngineIfUnset(this);
            return scope.RecordBinary(LazyNodeType.Custom, "TensorWeightNorm", direction, gain, direction._shape,
                (engine, output) => engine.TensorWeightNormInto(output, direction, gain, epsilon),
                BackwardFunctions<T>.WeightNormBackward, new object[] { epsilon });
        }
        var result = TensorAllocator.RentUninitialized<T>(direction._shape);
        TensorWeightNormInto(result, direction, gain, epsilon);
        if (DifferentiableOps.IsRecording<T>())
            DifferentiableOps.RecordBinary("TensorWeightNorm", result, direction, gain,
                BackwardFunctions<T>.WeightNormBackward, new object[] { epsilon });
        return result;
    }

    internal static (int Rows, int Columns) ValidateWeightNorm<T>(Tensor<T> direction, Tensor<T> gain, double epsilon)
    {
        if (direction is null) throw new ArgumentNullException(nameof(direction));
        if (gain is null) throw new ArgumentNullException(nameof(gain));
        if (double.IsNaN(epsilon) || double.IsInfinity(epsilon) || epsilon < 0)
            throw new ArgumentOutOfRangeException(nameof(epsilon), "Weight normalization epsilon must be finite and nonnegative.");
        if (direction.Rank < 1) throw new ArgumentException("Direction must have a row dimension.", nameof(direction));
        int rows = direction._shape[0], columns = 1;
        for (int i = 1; i < direction.Rank; i++) columns = checked(columns * direction._shape[i]);
        if (gain.Rank != 1 || gain.Length != rows)
            throw new ArgumentException("Gain must be rank one with one value per first-dimension row.", nameof(gain));
        return (rows, columns);
    }

    internal static (int Rows, int Columns) ValidateWeightNormBackward<T>(Tensor<T> gradOutput,
        Tensor<T> direction, Tensor<T> gain, Tensor<T>? gradDirection, Tensor<T>? gradGain, double epsilon)
    {
        var geometry = ValidateWeightNorm(direction, gain, epsilon);
        RequireWeightNormShape(gradOutput, direction, nameof(gradOutput));
        if (gradDirection is not null) RequireWeightNormShape(gradDirection, direction, nameof(gradDirection));
        if (gradGain is not null) RequireWeightNormShape(gradGain, gain, nameof(gradGain));
        return geometry;
    }

    private static void RequireWeightNormShape<T>(Tensor<T> value, Tensor<T> expected, string name)
    {
        if (value is null) throw new ArgumentNullException(name);
        if (!value._shape.AsSpan().SequenceEqual(expected._shape))
            throw new ArgumentException("Weight normalization destination and upstream shapes must match their corresponding source exactly.", name);
    }

    /// <inheritdoc/>
    public virtual void TensorWeightNormInto<T>(Tensor<T> output, Tensor<T> direction, Tensor<T> gain, double epsilon = 1e-24)
    {
        var (rows, columns) = ValidateWeightNorm(direction, gain, epsilon);
        RequireWeightNormShape(output, direction, nameof(output));
        using var keepDirection = new KeepAliveScope(direction);
        using var keepGain = new KeepAliveScope(gain);
        using var keepOutput = new KeepAliveScope(output);
        if (!output.IsContiguous || !direction.IsContiguous || !gain.IsContiguous)
        {
            WeightNormForwardFallback(output, direction, gain, rows, columns, epsilon);
            return;
        }
        var source = direction.ReadOnlyDataUnmarked;
        var scales = gain.ReadOnlyDataUnmarked;
        var destination = output.DataUnmarked;
        if (source.Span.Overlaps(destination.Span) || scales.Span.Overlaps(destination.Span))
        {
            WeightNormForwardFallback(output, direction, gain, rows, columns, epsilon);
            return;
        }
        WeightNormForwardRows(source, scales, destination, rows, columns, epsilon);
        output.IncrementVersion();
    }

    /// <inheritdoc/>
    public virtual void TensorWeightNormBackwardInto<T>(Tensor<T> gradOutput, Tensor<T> direction, Tensor<T> gain,
        Tensor<T>? gradDirection, Tensor<T>? gradGain, double epsilon = 1e-24,
        bool accumulateDirection = false, bool accumulateGain = false)
    {
        var (rows, columns) = ValidateWeightNormBackward(gradOutput, direction, gain, gradDirection, gradGain, epsilon);
        if (gradDirection is null && gradGain is null) return;
        using var keepDirection = new KeepAliveScope(direction);
        using var keepGain = new KeepAliveScope(gain);
        using var keepGradOutput = new KeepAliveScope(gradOutput);
        using var keepGradDirection = new KeepAliveScope(gradDirection);
        using var keepGradGain = new KeepAliveScope(gradGain);
        if (!direction.IsContiguous || !gain.IsContiguous || !gradOutput.IsContiguous
            || gradDirection is { IsContiguous: false } || gradGain is { IsContiguous: false })
        {
            WeightNormBackwardFallback(gradOutput, direction, gain, gradDirection, gradGain, rows, columns,
                epsilon, accumulateDirection, accumulateGain);
            return;
        }
        var source = direction.ReadOnlyDataUnmarked;
        var scales = gain.ReadOnlyDataUnmarked;
        var upstream = gradOutput.ReadOnlyDataUnmarked;
        var directionDestination = gradDirection is null ? Memory<T>.Empty : gradDirection.DataUnmarked;
        var gainDestination = gradGain is null ? Memory<T>.Empty : gradGain.DataUnmarked;
        bool OverlapsInput(Memory<T> destination) => source.Span.Overlaps(destination.Span)
            || scales.Span.Overlaps(destination.Span) || upstream.Span.Overlaps(destination.Span);
        if (OverlapsInput(directionDestination) || OverlapsInput(gainDestination)
            || directionDestination.Span.Overlaps(gainDestination.Span))
        {
            WeightNormBackwardFallback(gradOutput, direction, gain, gradDirection, gradGain, rows, columns,
                epsilon, accumulateDirection, accumulateGain);
            return;
        }
        WeightNormBackwardRows(upstream, source, scales, directionDestination, gainDestination,
            gradDirection is not null, gradGain is not null, rows, columns, epsilon, accumulateDirection, accumulateGain);
        gradDirection?.IncrementVersion();
        gradGain?.IncrementVersion();
    }

    private static void WeightNormForwardRows<T>(ReadOnlyMemory<T> direction, ReadOnlyMemory<T> gain,
        Memory<T> output, int rows, int columns, double epsilon)
    {
        if (rows == 0 || columns == 0) return;
        if (typeof(T) == typeof(float))
        {
            var v = AsFloatReadOnlyMemory(direction);
            var g = AsFloatReadOnlyMemory(gain);
            var w = AsFloatMemory(output);
            CpuParallelSettings.ParallelForOrSerial(0, rows, (long)rows * columns, row =>
            {
                var values = v.Span.Slice(row * columns, columns);
                double squared = (double)Simd.SimdKernels.DotProduct(values, values) + epsilon;
                if (double.IsInfinity(squared) || squared == 0)
                {
                    WeightNormForwardScaled(values, g.Span[row], epsilon, w.Span.Slice(row * columns, columns));
                    return;
                }
                float inverse = (float)(1.0 / Math.Sqrt(squared));
                Simd.SimdKernels.MultiplyScalar(values, g.Span[row] * inverse, w.Span.Slice(row * columns, columns));
            }, deterministicSafe: true);
            return;
        }
        if (typeof(T) == typeof(double))
        {
            var v = AsDoubleReadOnlyMemory(direction);
            var g = AsDoubleReadOnlyMemory(gain);
            var w = AsDoubleMemory(output);
            CpuParallelSettings.ParallelForOrSerial(0, rows, (long)rows * columns, row =>
            {
                var values = v.Span.Slice(row * columns, columns);
                double squared = (double)Simd.SimdKernels.DotProduct(values, values) + epsilon;
                if (double.IsInfinity(squared) || squared == 0)
                {
                    WeightNormForwardScaled(values, g.Span[row], epsilon, w.Span.Slice(row * columns, columns));
                    return;
                }
                double inverse = (double)(1.0 / Math.Sqrt(squared));
                Simd.SimdKernels.MultiplyScalar(values, g.Span[row] * inverse, w.Span.Slice(row * columns, columns));
            }, deterministicSafe: true);
            return;
        }
        WeightNormForwardRowsGeneric(direction, gain, output, rows, columns, epsilon);
    }

    [ScalarKernel("Element types other than float and double require their numeric operations; float and double use the SIMD row kernels above.")]
    private static void WeightNormForwardRowsGeneric<T>(ReadOnlyMemory<T> direction, ReadOnlyMemory<T> gain,
        Memory<T> output, int rows, int columns, double epsilon)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var epsilonValue = ops.FromDouble(epsilon);
        CpuParallelSettings.ParallelForOrSerial(0, rows, (long)rows * columns, row =>
        {
            var values = direction.Span.Slice(row * columns, columns);
            var result = output.Span.Slice(row * columns, columns);
            var squared = ops.Zero;
            for (int i = 0; i < columns; i++) squared = ops.Add(squared, ops.Multiply(values[i], values[i]));
            var scale = ops.Divide(gain.Span[row], ops.Sqrt(ops.Add(squared, epsilonValue)));
            for (int i = 0; i < columns; i++) result[i] = ops.Multiply(values[i], scale);
        }, deterministicSafe: true);
    }

    private static void WeightNormBackwardRows<T>(ReadOnlyMemory<T> gradOutput, ReadOnlyMemory<T> direction,
        ReadOnlyMemory<T> gain, Memory<T> gradDirection, Memory<T> gradGain, bool writeDirection, bool writeGain,
        int rows, int columns, double epsilon, bool accumulateDirection, bool accumulateGain)
    {
        if (rows == 0) return;
        if (columns == 0)
        {
            if (writeGain && !accumulateGain) gradGain.Span.Fill(MathHelper.GetNumericOperations<T>().Zero);
            return;
        }
        if (typeof(T) == typeof(float))
        {
            var v = AsFloatReadOnlyMemory(direction);
            var g = AsFloatReadOnlyMemory(gain);
            var h = AsFloatReadOnlyMemory(gradOutput);
            var dv = AsFloatMemory(gradDirection);
            var dg = AsFloatMemory(gradGain);
            CpuParallelSettings.ParallelForOrSerial(0, rows, (long)rows * columns, row =>
            {
                var values = v.Span.Slice(row * columns, columns);
                var upstream = h.Span.Slice(row * columns, columns);
                double squared = (double)Simd.SimdKernels.DotProduct(values, values) + epsilon;
                float dot = Simd.SimdKernels.DotProduct(upstream, values);
                if (double.IsInfinity(squared) || squared == 0 || float.IsInfinity(dot))
                {
                    WeightNormBackwardScaled(values, upstream, g.Span[row], epsilon, writeDirection ? dv.Span.Slice(row * columns, columns) : default, writeGain ? dg.Span.Slice(row, 1) : default, accumulateDirection, accumulateGain);
                    return;
                }
                float inverse = (float)(1.0 / Math.Sqrt(squared));
                if (writeDirection)
                {
                    var destination = dv.Span.Slice(row * columns, columns);
                    float scale = g.Span[row] * inverse;
                    float projection = dot * inverse * inverse;
                    if (accumulateDirection)
                    {
                        for (int i = 0; i < columns; i++)
                            destination[i] += scale * (upstream[i] - values[i] * projection);
                    }
                    else
                    {
                        Simd.SimdKernels.ScalarMultiplyAdd(upstream, values, -projection, destination);
                        Simd.SimdKernels.MultiplyScalar(destination, scale, destination);
                    }
                }
                if (writeGain) dg.Span[row] = (accumulateGain ? dg.Span[row] : 0f) + inverse * dot;
            }, deterministicSafe: true);
            return;
        }
        if (typeof(T) == typeof(double))
        {
            var v = AsDoubleReadOnlyMemory(direction);
            var g = AsDoubleReadOnlyMemory(gain);
            var h = AsDoubleReadOnlyMemory(gradOutput);
            var dv = AsDoubleMemory(gradDirection);
            var dg = AsDoubleMemory(gradGain);
            CpuParallelSettings.ParallelForOrSerial(0, rows, (long)rows * columns, row =>
            {
                var values = v.Span.Slice(row * columns, columns);
                var upstream = h.Span.Slice(row * columns, columns);
                double squared = (double)Simd.SimdKernels.DotProduct(values, values) + epsilon;
                double dot = Simd.SimdKernels.DotProduct(upstream, values);
                if (double.IsInfinity(squared) || squared == 0 || double.IsInfinity(dot))
                {
                    WeightNormBackwardScaled(values, upstream, g.Span[row], epsilon, writeDirection ? dv.Span.Slice(row * columns, columns) : default, writeGain ? dg.Span.Slice(row, 1) : default, accumulateDirection, accumulateGain);
                    return;
                }
                double inverse = (double)(1.0 / Math.Sqrt(squared));
                if (writeDirection)
                {
                    var destination = dv.Span.Slice(row * columns, columns);
                    double scale = g.Span[row] * inverse;
                    double projection = dot * inverse * inverse;
                    if (accumulateDirection)
                    {
                        for (int i = 0; i < columns; i++)
                            destination[i] += scale * (upstream[i] - values[i] * projection);
                    }
                    else
                    {
                        Simd.SimdKernels.ScalarMultiplyAdd(upstream, values, -projection, destination);
                        Simd.SimdKernels.MultiplyScalar(destination, scale, destination);
                    }
                }
                if (writeGain) dg.Span[row] = (accumulateGain ? dg.Span[row] : 0.0) + inverse * dot;
            }, deterministicSafe: true);
            return;
        }
        WeightNormBackwardRowsGeneric(gradOutput, direction, gain, gradDirection, gradGain, writeDirection, writeGain,
            rows, columns, epsilon, accumulateDirection, accumulateGain);
    }

    [ScalarKernel("Element types other than float and double require their numeric operations; float and double use the SIMD row VJP above.")]
    private static void WeightNormBackwardRowsGeneric<T>(ReadOnlyMemory<T> gradOutput, ReadOnlyMemory<T> direction,
        ReadOnlyMemory<T> gain, Memory<T> gradDirection, Memory<T> gradGain, bool writeDirection, bool writeGain,
        int rows, int columns, double epsilon, bool accumulateDirection, bool accumulateGain)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var epsilonValue = ops.FromDouble(epsilon);
        CpuParallelSettings.ParallelForOrSerial(0, rows, (long)rows * columns, row =>
        {
            var values = direction.Span.Slice(row * columns, columns);
            var upstream = gradOutput.Span.Slice(row * columns, columns);
            var squared = ops.Zero;
            var dot = ops.Zero;
            for (int i = 0; i < columns; i++)
            {
                squared = ops.Add(squared, ops.Multiply(values[i], values[i]));
                dot = ops.Add(dot, ops.Multiply(upstream[i], values[i]));
            }
            var inverse = ops.Divide(ops.One, ops.Sqrt(ops.Add(squared, epsilonValue)));
            if (writeDirection)
            {
                var result = gradDirection.Span.Slice(row * columns, columns);
                var scale = ops.Multiply(gain.Span[row], inverse);
                var projection = ops.Multiply(ops.Multiply(dot, inverse), inverse);
                for (int i = 0; i < columns; i++)
                {
                    var value = ops.Multiply(scale, ops.Subtract(upstream[i], ops.Multiply(values[i], projection)));
                    result[i] = accumulateDirection ? ops.Add(result[i], value) : value;
                }
            }
            if (writeGain)
            {
                var value = ops.Multiply(inverse, dot);
                gradGain.Span[row] = accumulateGain ? ops.Add(gradGain.Span[row], value) : value;
            }
        }, deterministicSafe: true);
    }

    // Actual overlaps or strided layouts take owned logical snapshots. The ordinary contiguous path above never
    // allocates a weight-sized intermediate, even when accumulating into an existing gradient.
    private static T[] RentWeightNormSnapshot<T>(Tensor<T> tensor, out int length)
    {
        length = tensor.Length;
        if (length == 0) return Array.Empty<T>();
        T[] buffer = ArrayPool<T>.Shared.Rent(length);
        if (tensor.IsContiguous) tensor.AsSpan().CopyTo(buffer.AsSpan(0, length));
        else CopyWeightNormStridedSnapshot(tensor, buffer, length);
        return buffer;
    }

    [ScalarKernel("Only the strided alias fallback copies logical tensor elements into a pooled buffer to preserve arbitrary layout and copy-on-write.")]
    private static void CopyWeightNormStridedSnapshot<T>(Tensor<T> tensor, T[] buffer, int length)
    {
        for (int i = 0; i < length; i++) buffer[i] = tensor[i];
    }

    private static void ReturnWeightNormBuffer<T>(T[] buffer)
    {
        if (buffer.Length == 0) return;
#if NETCOREAPP2_1_OR_GREATER || NETSTANDARD2_1_OR_GREATER
        ArrayPool<T>.Shared.Return(buffer, RuntimeHelpers.IsReferenceOrContainsReferences<T>());
#else
        ArrayPool<T>.Shared.Return(buffer, !typeof(T).IsValueType);
#endif
    }

    private static void WeightNormForwardFallback<T>(Tensor<T> output, Tensor<T> direction, Tensor<T> gain,
        int rows, int columns, double epsilon)
    {
        T[] dirBuf = RentWeightNormSnapshot(direction, out int dirLen);
        T[] gainBuf = Array.Empty<T>();
        T[] result = Array.Empty<T>();
        try
        {
            gainBuf = RentWeightNormSnapshot(gain, out int gainLen);
            result = dirLen == 0 ? Array.Empty<T>() : ArrayPool<T>.Shared.Rent(dirLen);
            WeightNormForwardRows<T>(dirBuf.AsMemory(0, dirLen), gainBuf.AsMemory(0, gainLen),
                result.AsMemory(0, dirLen), rows, columns, epsilon);
            CommitWeightNormResult(output, result.AsSpan(0, dirLen), false);
        }
        finally
        {
            ReturnWeightNormBuffer(result);
            ReturnWeightNormBuffer(gainBuf);
            ReturnWeightNormBuffer(dirBuf);
        }
    }

    private static void WeightNormBackwardFallback<T>(Tensor<T> gradOutput, Tensor<T> direction, Tensor<T> gain,
        Tensor<T>? gradDirection, Tensor<T>? gradGain, int rows, int columns, double epsilon,
        bool accumulateDirection, bool accumulateGain)
    {
        T[] goBuf = RentWeightNormSnapshot(gradOutput, out int goLen);
        T[] dirBuf = Array.Empty<T>();
        T[] gainBuf = Array.Empty<T>();
        T[] dv = Array.Empty<T>();
        T[] dg = Array.Empty<T>();
        try
        {
            dirBuf = RentWeightNormSnapshot(direction, out int dirLen);
            gainBuf = RentWeightNormSnapshot(gain, out int gainLen);
            dv = gradDirection is null || dirLen == 0 ? Array.Empty<T>() : ArrayPool<T>.Shared.Rent(dirLen);
            dg = gradGain is null || gainLen == 0 ? Array.Empty<T>() : ArrayPool<T>.Shared.Rent(gainLen);
            WeightNormBackwardRows<T>(goBuf.AsMemory(0, goLen), dirBuf.AsMemory(0, dirLen),
                gainBuf.AsMemory(0, gainLen), dv.AsMemory(0, gradDirection is null ? 0 : dirLen),
                dg.AsMemory(0, gradGain is null ? 0 : gainLen),
                gradDirection is not null, gradGain is not null, rows, columns, epsilon, false, false);
            // Preserve complete logical dV-then-dG writes when caller destinations themselves overlap.
            if (gradDirection is not null) CommitWeightNormResult(gradDirection, dv.AsSpan(0, dirLen), accumulateDirection);
            if (gradGain is not null) CommitWeightNormResult(gradGain, dg.AsSpan(0, gainLen), accumulateGain);
        }
        finally
        {
            ReturnWeightNormBuffer(dg);
            ReturnWeightNormBuffer(dv);
            ReturnWeightNormBuffer(gainBuf);
            ReturnWeightNormBuffer(dirBuf);
            ReturnWeightNormBuffer(goBuf);
        }
    }

    private static void CommitWeightNormResult<T>(Tensor<T> output, ReadOnlySpan<T> values, bool accumulate)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        if (output.IsContiguous)
        {
            var destination = output.AsWritableSpanUnmarked();
            if (accumulate) ops.Add(destination, values, destination);
            else values.CopyTo(destination);
        }
        else
        {
            CommitWeightNormStridedResult(output, values, accumulate);
        }
        output.IncrementVersion();
    }

    [ScalarKernel("Only the strided alias fallback uses logical tensor writes to preserve arbitrary layout and copy-on-write; contiguous destinations use span operations above.")]
    private static void CommitWeightNormStridedResult<T>(Tensor<T> output, ReadOnlySpan<T> values, bool accumulate)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        for (int i = 0; i < values.Length; i++) output[i] = accumulate ? ops.Add(output[i], values[i]) : values[i];
    }

    // Exceptional rows use scaled coordinates when a native squared sum or projection overflows.
    [ScalarKernel("Exceptional float and double rows need scaled double coordinates when the vectorized reduction overflows or underflows.")]
    private static (double Divisor, double Norm) WeightNormScaledCoordinates<T>(ReadOnlySpan<T> values, double epsilon)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        double regularizer = Math.Sqrt(epsilon);
        double divisor = regularizer;
        foreach (var value in values) divisor = Math.Max(divisor, Math.Abs(ops.ToDouble(value)));
        double e = regularizer / divisor;
        double sum = e * e;
        foreach (var value in values)
        {
            double component = ops.ToDouble(value) / divisor;
            sum += component * component;
        }
        return (divisor, Math.Sqrt(sum));
    }

    [ScalarKernel("Exceptional float and double rows need scaled double coordinates when the vectorized reduction overflows or underflows.")]
    private static void WeightNormForwardScaled<T>(ReadOnlySpan<T> values, T gain, double epsilon, Span<T> result)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var (divisor, norm) = WeightNormScaledCoordinates(values, epsilon);
        double gainValue = ops.ToDouble(gain);
        for (int i = 0; i < values.Length; i++)
            result[i] = ops.FromDouble((ops.ToDouble(values[i]) / divisor / norm) * gainValue);
    }

    [ScalarKernel("Exceptional float and double rows need scaled double coordinates when the vectorized reduction overflows or underflows.")]
    private static void WeightNormBackwardScaled<T>(ReadOnlySpan<T> values, ReadOnlySpan<T> upstream, T gain, double epsilon,
        Span<T> result, Span<T> gainResult, bool accumulateDirection, bool accumulateGain)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var (divisor, norm) = WeightNormScaledCoordinates(values, epsilon);
        double gainGradient = 0;
        for (int i = 0; i < values.Length; i++)
            gainGradient += ops.ToDouble(upstream[i]) * (ops.ToDouble(values[i]) / divisor / norm);
        for (int i = 0; i < result.Length; i++)
        {
            double normalized = ops.ToDouble(values[i]) / divisor / norm;
            double contribution = ((ops.ToDouble(upstream[i]) - normalized * gainGradient) / norm) * (ops.ToDouble(gain) / divisor);
            result[i] = ops.FromDouble((accumulateDirection ? ops.ToDouble(result[i]) : 0) + contribution);
        }
        if (!gainResult.IsEmpty)
            gainResult[0] = ops.FromDouble((accumulateGain ? ops.ToDouble(gainResult[0]) : 0) + gainGradient);
    }
}
