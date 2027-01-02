using AiDotNet.Tensors.Engines.Compilation;
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

/// <summary>Adaptive, Lp, fractional and indexed pooling, and max-unpooling (see the matching <see cref="IEngine"/> members).</summary>
public partial class CpuEngine
{
    private enum WindowReduce { Max, Average, Power }

    /// <summary>One window along one spatial axis: <c>Length</c> taps from <c>Start</c>, <c>Step</c> apart.</summary>
    internal readonly struct PoolWindow
    {
        public PoolWindow(int start, int length, int step = 1) { Start = start; Length = length; Step = step; }
        public int Start { get; }
        public int Length { get; }
        public int Step { get; }
    }

    // Pools the trailing outputSize.Length axes of x; window(plane, axis, outputIndex) gives each window (taps outside
    // the input are skipped). Returns the pooled tensor and, per output, the argmax's flat index in its plane.
    private (Tensor<T> Output, Tensor<int> Indices) WindowPool<T>(string opName, Tensor<T> x, int[] outputSize,
        Func<int, int, int, PoolWindow> window, WindowReduce mode, double power = 2)
    {
        if (x == null) throw new ArgumentNullException(nameof(x));
        int dims = outputSize.Length;
        if (x.Rank < dims + 1) throw new ArgumentException($"{opName} expects at least {dims + 1} dimensions.", nameof(x));
        var ops = MathHelper.GetNumericOperations<T>();
        var source = x.IsContiguous ? x : x.Contiguous();
        int srcLen = source.Length;
        var spatial = new int[dims];
        int planeSize = 1, outPlane = 1;
        for (int d = 0; d < dims; d++)
        {
            spatial[d] = source._shape[source.Rank - dims + d];
            planeSize *= spatial[d];
            outPlane *= outputSize[d];
        }
        int planes = planeSize == 0 ? 0 : srcLen / planeSize;
        int outLen = planes * outPlane;
        var outShape = new int[source.Rank];
        for (int d = 0; d < source.Rank - dims; d++) outShape[d] = source._shape[d];
        for (int d = 0; d < dims; d++) outShape[source.Rank - dims + d] = outputSize[d];

        double[] values = srcLen == 0 ? Array.Empty<double>() : ArrayPool<double>.Shared.Rent(srcLen);
        double[] result = Array.Empty<double>();
        var argmax = new int[outLen];
        Tensor<T> output;
        try
        {
            if (srcLen > 0)
            {
                ReadOnlySpan<T> srcSpan = source.AsSpan();
                if (typeof(T) == typeof(float))
                {
                    ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                    for (int i = 0; i < srcLen; i++) values[i] = Unsafe.Add(ref srcRef, i);
                }
                else if (typeof(T) == typeof(double))
                {
                    ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                    for (int i = 0; i < srcLen; i++) values[i] = Unsafe.Add(ref srcRef, i);
                }
                else
                {
                    for (int i = 0; i < srcLen; i++) values[i] = ops.ToDouble(srcSpan[i]);
                }
            }
            result = outLen == 0 ? Array.Empty<double>() : ArrayPool<double>.Shared.Rent(outLen);
            var taps = new List<int>();
            var position = new int[dims];
            for (int plane = 0; plane < planes; plane++)
            {
                for (int o = 0; o < outPlane; o++)
                {
                    for (int d = dims - 1, rest = o; d >= 0; d--) { position[d] = rest % outputSize[d]; rest /= outputSize[d]; }
                    taps.Clear();
                    CollectTaps(plane, 0, 0, position, spatial, window, taps);
                    double acc = mode == WindowReduce.Max ? double.NegativeInfinity : 0;
                    int best = taps.Count > 0 ? taps[0] : -1;
                    for (int ti = 0; ti < taps.Count; ti++)
                    {
                        int t = taps[ti];
                        double v = values[plane * planeSize + t];
                        if (mode == WindowReduce.Max) { if (v > acc || double.IsNaN(v)) { acc = v; best = t; if (double.IsNaN(v)) break; } }
                        else acc += mode == WindowReduce.Power ? Math.Pow(v, power) : v;
                    }
                    result[plane * outPlane + o] = mode switch
                    {
                        WindowReduce.Max => acc,
                        WindowReduce.Average => taps.Count == 0 ? 0 : acc / taps.Count,
                        _ => Math.Pow(acc, 1 / power),
                    };
                    argmax[plane * outPlane + o] = best;
                }
            }
            output = CreateTensorFromPoolDoubles(outShape, result, outLen, ops);
        }
        finally
        {
            if (result.Length > 0) ArrayPool<double>.Shared.Return(result);
            if (values.Length > 0) ArrayPool<double>.Shared.Return(values);
        }
        if (DifferentiableOps.IsRecording<T>())
        {
            var state = new object[] { mode, power, window, outputSize, spatial, argmax };
            DifferentiableOps.RecordUnary(opName, output, x, WindowPoolBackward<T>, state);
        }
        return (output, new Tensor<int>(argmax, outShape));
    }

    [ScalarKernel("Generic element fallback after float and double span fast paths.")]
    private static Tensor<T> CreateTensorFromPoolDoubles<T>(int[] shape, double[] values, int length, Interfaces.INumericOperations<T> ops)
    {
        var tensor = new Tensor<T>(shape);
        if (length == 0) return tensor;
        using var write = tensor.LeaseWritable();
        Span<T> dst = write.Span;
        if (typeof(T) == typeof(float))
        {
            ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dst));
            for (int i = 0; i < length; i++) Unsafe.Add(ref dstRef, i) = (float)values[i];
        }
        else if (typeof(T) == typeof(double))
        {
            ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dst));
            for (int i = 0; i < length; i++) Unsafe.Add(ref dstRef, i) = values[i];
        }
        else
        {
            for (int i = 0; i < length; i++) dst[i] = ops.FromDouble(values[i]);
        }
        return tensor;
    }

    internal static void CollectTaps(int plane, int axis, int offset, int[] position, int[] spatial,
        Func<int, int, int, PoolWindow> window, List<int> taps)
    {
        if (axis == spatial.Length) { taps.Add(offset); return; }
        var w = window(plane, axis, position[axis]);
        for (int k = 0; k < w.Length; k++)
        {
            int i = w.Start + k * w.Step;
            if (i < 0 || i >= spatial[axis]) continue;
            CollectTaps(plane, axis + 1, offset * spatial[axis] + i, position, spatial, window, taps);
        }
    }

    private static void WindowPoolBackward<T>(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var mode = (WindowReduce)savedState[0];
        double power = (double)savedState[1];
        var window = (Func<int, int, int, PoolWindow>)savedState[2];
        var outputSize = (int[])savedState[3];
        var spatial = (int[])savedState[4];
        var argmax = (int[])savedState[5];
        if (BackwardFunctions<T>.CreatesGraph)
        {
            WindowPoolBackwardRecorded(gradOutput, inputs[0], mode, power, window, outputSize, spatial, argmax, engine, grads);
            return;
        }
        var ops = MathHelper.GetNumericOperations<T>();
        var x = inputs[0].IsContiguous ? inputs[0] : inputs[0].Contiguous();
        var goT = gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous();
        var yT = output.IsContiguous ? output : output.Contiguous();
        int xLen = x.Length, goLen = goT.Length, yLen = yT.Length;
        double[] xs = xLen == 0 ? Array.Empty<double>() : ArrayPool<double>.Shared.Rent(xLen);
        double[] g = Array.Empty<double>();
        double[] y = Array.Empty<double>();
        double[] dx = Array.Empty<double>();
        try
        {
            g = goLen == 0 ? Array.Empty<double>() : ArrayPool<double>.Shared.Rent(goLen);
            y = yLen == 0 ? Array.Empty<double>() : ArrayPool<double>.Shared.Rent(yLen);
            dx = xLen == 0 ? Array.Empty<double>() : ArrayPool<double>.Shared.Rent(xLen);
            if (xLen > 0) Array.Clear(dx, 0, xLen);
            ReadOnlySpan<T> xSpan = x.AsSpan();
            ReadOnlySpan<T> gSpan = goT.AsSpan();
            ReadOnlySpan<T> ySpan = yT.AsSpan();
            if (typeof(T) == typeof(float))
            {
                if (xLen > 0) { ref float r = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(xSpan)); for (int i = 0; i < xLen; i++) xs[i] = Unsafe.Add(ref r, i); }
                if (goLen > 0) { ref float r = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gSpan)); for (int i = 0; i < goLen; i++) g[i] = Unsafe.Add(ref r, i); }
                if (yLen > 0) { ref float r = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan)); for (int i = 0; i < yLen; i++) y[i] = Unsafe.Add(ref r, i); }
            }
            else if (typeof(T) == typeof(double))
            {
                if (xLen > 0) { ref double r = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(xSpan)); for (int i = 0; i < xLen; i++) xs[i] = Unsafe.Add(ref r, i); }
                if (goLen > 0) { ref double r = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gSpan)); for (int i = 0; i < goLen; i++) g[i] = Unsafe.Add(ref r, i); }
                if (yLen > 0) { ref double r = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan)); for (int i = 0; i < yLen; i++) y[i] = Unsafe.Add(ref r, i); }
            }
            else
            {
                for (int i = 0; i < xLen; i++) xs[i] = ops.ToDouble(xSpan[i]);
                for (int i = 0; i < goLen; i++) g[i] = ops.ToDouble(gSpan[i]);
                for (int i = 0; i < yLen; i++) y[i] = ops.ToDouble(ySpan[i]);
            }
            int dims = outputSize.Length, planeSize = 1, outPlane = 1;
            for (int d = 0; d < dims; d++) { planeSize *= spatial[d]; outPlane *= outputSize[d]; }
            int planes = planeSize == 0 ? 0 : xLen / planeSize;
            var taps = new List<int>();
            var position = new int[dims];
            for (int plane = 0; plane < planes; plane++)
                for (int o = 0; o < outPlane; o++)
                {
                    int k = plane * outPlane + o;
                    if (mode == WindowReduce.Max) { if (argmax[k] >= 0) dx[plane * planeSize + argmax[k]] += g[k]; continue; }
                    for (int d = dims - 1, rest = o; d >= 0; d--) { position[d] = rest % outputSize[d]; rest /= outputSize[d]; }
                    taps.Clear();
                    CollectTaps(plane, 0, 0, position, spatial, window, taps);
                    for (int ti = 0; ti < taps.Count; ti++)
                    {
                        int i = plane * planeSize + taps[ti];
                        dx[i] += mode == WindowReduce.Average
                            ? g[k] / taps.Count
                            : g[k] * Math.Pow(xs[i], power - 1) * Math.Pow(y[k], 1 - power);   // ∂(Σxᵖ)^{1/p}/∂x = x^{p-1}·y^{1-p}
                    }
                }
            DifferentiableOps.AccumulateGrad(grads, inputs[0], CreateTensorFromPoolDoubles((int[])x._shape.Clone(), dx, xLen, ops), engine);
        }
        finally
        {
            if (dx.Length > 0) ArrayPool<double>.Shared.Return(dx);
            if (y.Length > 0) ArrayPool<double>.Shared.Return(y);
            if (g.Length > 0) ArrayPool<double>.Shared.Return(g);
            if (xs.Length > 0) ArrayPool<double>.Shared.Return(xs);
        }
    }

    // The create-graph backward of a window pool, differentiable again: a max pool's gradient is the recorded scatter to
    // its winners (the gather as adjoint), an average pool's the recorded window-average map's adjoint, and an Lp pool's
    // comes from differentiating (Σ_window xᵖ)^{1/p} built from recorded ops.
    private static void WindowPoolBackwardRecorded<T>(Tensor<T> gradOutput, Tensor<T> x, WindowReduce mode, double power,
        Func<int, int, int, PoolWindow> window, int[] outputSize, int[] spatial, int[] argmax, IEngine engine,
        Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int dims = outputSize.Length, planeSize = spatial.Aggregate(1, (a, b) => a * b), outPlane = outputSize.Aggregate(1, (a, b) => a * b);
        if (mode == WindowReduce.Max)
        {
            BackwardFunctions<T>.TrySelectionBackward("WindowPoolBackward", gradOutput, x,
                BackwardFunctions<T>.PlaneIndicesToGlobal(argmax, outPlane, planeSize), engine, grads);
            return;
        }
        int planes = x.Length / planeSize;
        var taps = new int[planes * outPlane][];
        var weight = new double[taps.Length];
        var list = new List<int>();
        var position = new int[dims];
        for (int plane = 0; plane < planes; plane++)
            for (int o = 0; o < outPlane; o++)
            {
                for (int d = dims - 1, rest = o; d >= 0; d--) { position[d] = rest % outputSize[d]; rest /= outputSize[d]; }
                list.Clear();
                CollectTaps(plane, 0, 0, position, spatial, window, list);
                int k = plane * outPlane + o;
                taps[k] = list.Select(t => plane * planeSize + t).ToArray();
                weight[k] = mode == WindowReduce.Average ? (list.Count == 0 ? 0 : 1.0 / list.Count) : 1.0;
            }
        var outShape = (int[])gradOutput._shape.Clone();
        if (mode == WindowReduce.Average)
        {
            // The average is linear: the gradient is its adjoint applied to the upstream gradient, recorded with the
            // average itself as that adjoint's adjoint.
            var inputShape = (int[])x._shape.Clone();
            var grad = BackwardFunctions<T>.RecordedLinearMap("WindowPoolBackward", gradOutput,
                g => BackwardFunctions<T>.WindowSumTranspose(g, taps, weight, inputShape),
                w => BackwardFunctions<T>.WindowSumApply(w, taps, weight, outShape));
            DifferentiableOps.AccumulateGrad(grads, x, grad, engine);
            return;
        }
        var ops = MathHelper.GetNumericOperations<T>();
        BackwardFunctions<T>.TryCompositeBackward(gradOutput, new[] { x }, engine, grads, e =>
            e.TensorPower(BackwardFunctions<T>.RecordedWindowSum("WindowPowerSum", e.TensorPower(x, ops.FromDouble(power)), taps, weight, outShape),
                ops.FromDouble(1 / power)));
    }

    // Adaptive windows: output o covers [⌊o·I/O⌋, ⌈(o+1)·I/O⌉).
    private static PoolWindow AdaptiveWindow(int input, int output, int o)
    {
        int start = (int)Math.Floor((double)o * input / output), end = (int)Math.Ceiling((double)(o + 1) * input / output);
        return new PoolWindow(start, end - start);
    }

    private (Tensor<T> Output, Tensor<int> Indices) AdaptivePool<T>(string opName, Tensor<T> x, int[] outputSize, WindowReduce mode)
    {
        var plan = AdaptivePoolPlan(x, outputSize);
        return WindowPool(opName, x, plan.OutputSize, plan.Window, mode);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorAdaptiveAvgPool1D<T>(Tensor<T> input, int outputSize)
    {
        if (GraphMode.IsActive && TryRecordCompiledOp("TensorAdaptiveAvgPool1D", new Tensor<T>?[] { input }, e => e.TensorAdaptiveAvgPool1D(input, outputSize), out var compiledNode, inInferenceTrace: true))
            return compiledNode;
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HostBoundary);
        return AdaptivePool("TensorAdaptiveAvgPool1D", input, new[] { outputSize }, WindowReduce.Average).Output;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorAdaptiveAvgPool3D<T>(Tensor<T> input, int[] outputSize)
    {
        if (GraphMode.IsActive && TryRecordCompiledOp("TensorAdaptiveAvgPool3D", new Tensor<T>?[] { input }, e => e.TensorAdaptiveAvgPool3D(input, outputSize), out var compiledNode, inInferenceTrace: true))
            return compiledNode;
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HostBoundary);
        return AdaptivePool("TensorAdaptiveAvgPool3D", input, CheckSize(outputSize, 3), WindowReduce.Average).Output;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorAdaptiveMaxPool1D<T>(Tensor<T> input, int outputSize)
    {
        if (GraphMode.IsActive && TryRecordCompiledOp("TensorAdaptiveMaxPool1D", new Tensor<T>?[] { input }, e => e.TensorAdaptiveMaxPool1D(input, outputSize), out var compiledNode, inInferenceTrace: true))
            return compiledNode;
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HostBoundary);
        return AdaptivePool("TensorAdaptiveMaxPool1D", input, new[] { outputSize }, WindowReduce.Max).Output;
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorAdaptiveMaxPool3D<T>(Tensor<T> input, int[] outputSize)
    {
        if (GraphMode.IsActive && TryRecordCompiledOp("TensorAdaptiveMaxPool3D", new Tensor<T>?[] { input }, e => e.TensorAdaptiveMaxPool3D(input, outputSize), out var compiledNode, inInferenceTrace: true))
            return compiledNode;
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HostBoundary);
        return AdaptivePool("TensorAdaptiveMaxPool3D", input, CheckSize(outputSize, 3), WindowReduce.Max).Output;
    }

    /// <inheritdoc/>
    public virtual (Tensor<T> Output, Tensor<int> Indices) TensorAdaptiveMaxPoolWithIndices<T>(Tensor<T> input, int[] outputSize)
    {
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HeterogeneousOutput);
        return AdaptivePool("TensorAdaptiveMaxPoolWithIndices", input, outputSize ?? throw new ArgumentNullException(nameof(outputSize)), WindowReduce.Max);
    }

    private static int[] CheckSize(int[] size, int dims)
    {
        if (size == null || size.Length != dims) throw new ArgumentException($"expected {dims} output sizes.", nameof(size));
        return size;
    }

    /// <inheritdoc/>
    public virtual (Tensor<T> Output, Tensor<int> Indices) TensorMaxPool1DWithIndices<T>(Tensor<T> input, int kernelSize,
        int stride = 0, int padding = 0, int dilation = 1, bool ceilMode = false)
    {
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HeterogeneousOutput);
        var plan = MaxPool1DPlan(input, kernelSize, stride, padding, dilation, ceilMode);
        return WindowPool("TensorMaxPool1DWithIndices", input, plan.OutputSize, plan.Window, WindowReduce.Max);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorLpPool<T>(Tensor<T> input, double power, int[] kernelSize, int[]? stride = null)
    {
        if (GraphMode.IsActive && TryRecordCompiledOp("TensorLpPool", new Tensor<T>?[] { input }, e => e.TensorLpPool(input, power, kernelSize, stride), out var compiledNode, inInferenceTrace: true))
            return compiledNode;
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HostBoundary);
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (kernelSize == null || kernelSize.Length == 0) throw new ArgumentException("kernelSize is required.", nameof(kernelSize));
        var steps = stride ?? kernelSize;
        int dims = kernelSize.Length;
        if (steps.Length != dims) throw new ArgumentException($"stride needs {dims} entries, one per kernel axis.", nameof(stride));
        if (kernelSize.Any(k => k <= 0) || steps.Any(v => v <= 0)) throw new ArgumentOutOfRangeException(nameof(kernelSize), "kernel sizes and strides must be positive.");
        if (power == 0 || double.IsNaN(power)) throw new ArgumentOutOfRangeException(nameof(power), "power must be a non-zero number.");
        if (input.Rank < dims + 1) throw new ArgumentException($"lp pooling over {dims} axes needs at least {dims + 1} dimensions.", nameof(input));
        var spatial = input._shape.Skip(input.Rank - dims).ToArray();
        for (int d = 0; d < dims; d++)
            if (kernelSize[d] > spatial[d]) throw new ArgumentException($"kernel {kernelSize[d]} is larger than input axis {spatial[d]}.", nameof(kernelSize));
        var outputSize = spatial.Select((n, d) => (n - kernelSize[d]) / steps[d] + 1).ToArray();
        return WindowPool("TensorLpPool", input, outputSize, (_, d, o) => new PoolWindow(o * steps[d], kernelSize[d]), WindowReduce.Power, power).Output;
    }

    /// <inheritdoc/>
    public virtual (Tensor<T> Output, Tensor<int> Indices) TensorFractionalMaxPool<T>(Tensor<T> input, int[] kernelSize, int[] outputSize, int? seed = null)
    {
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HeterogeneousOutput);
        var plan = FractionalPoolPlan(input, kernelSize, outputSize, seed);
        return WindowPool("TensorFractionalMaxPool", input, plan.OutputSize, plan.Window, WindowReduce.Max);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorMaxUnpool<T>(Tensor<T> input, Tensor<int> indices, int[] outputSize)
    {
        if (GraphMode.IsActive && TryRecordCompiledOp("TensorMaxUnpool", new Tensor<T>?[] { input }, e => e.TensorMaxUnpool(input, indices, outputSize), out var compiledNode))
            return compiledNode;
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        var source = MaxUnpoolSource(input, indices, outputSize, out int[] shape);
        return IndexMap("TensorMaxUnpool", input, shape, source);
    }

    // The windows a pooling op reads: the pooled trailing axes' output sizes and window(plane, axis, outputIndex).
    internal readonly struct PoolPlan
    {
        public PoolPlan(int[] outputSize, Func<int, int, int, PoolWindow> window) { OutputSize = outputSize; Window = window; }
        public int[] OutputSize { get; }
        public Func<int, int, int, PoolWindow> Window { get; }
    }

    internal static PoolPlan AdaptivePoolPlan<T>(Tensor<T> x, int[] outputSize)
    {
        if (x == null) throw new ArgumentNullException(nameof(x));
        if (outputSize == null || outputSize.Length == 0) throw new ArgumentException("outputSize is required.", nameof(outputSize));
        if (outputSize.Any(o => o <= 0)) throw new ArgumentOutOfRangeException(nameof(outputSize), "output sizes must be positive.");
        if (x.Rank < outputSize.Length + 1) throw new ArgumentException($"pooling {outputSize.Length} axes needs at least {outputSize.Length + 1} dimensions.", nameof(x));
        var spatial = x._shape.Skip(x.Rank - outputSize.Length).ToArray();
        return new PoolPlan(outputSize, (_, axis, o) => AdaptiveWindow(spatial[axis], outputSize[axis], o));
    }

    internal static PoolPlan MaxPool1DPlan<T>(Tensor<T> input, int kernelSize, int stride, int padding, int dilation, bool ceilMode)
    {
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (kernelSize <= 0) throw new ArgumentOutOfRangeException(nameof(kernelSize), "kernelSize must be positive.");
        if (stride < 0) throw new ArgumentOutOfRangeException(nameof(stride), "stride must be positive (0 means the kernel size).");
        if (dilation <= 0) throw new ArgumentOutOfRangeException(nameof(dilation), "dilation must be positive.");
        // PyTorch: padding at most half the effective kernel, so no window holds only padding.
        if (padding < 0 || padding > ((kernelSize - 1) * dilation + 1) / 2)
            throw new ArgumentOutOfRangeException(nameof(padding), "padding must be between 0 and half the effective kernel size.");
        int s = stride <= 0 ? kernelSize : stride, length = input._shape[input.Rank - 1];
        double span = length + 2.0 * padding - dilation * (kernelSize - 1) - 1;
        int outLength = (int)(ceilMode ? Math.Ceiling(span / s) : Math.Floor(span / s)) + 1;
        // With ceil mode, the last window must start inside the (left-padded) input.
        if (ceilMode && (outLength - 1) * s >= length + padding) outLength--;
        if (outLength < 1) throw new ArgumentException($"input length {length} is too short for kernel {kernelSize} with dilation {dilation} and padding {padding}.", nameof(input));
        return new PoolPlan(new[] { outLength }, (_, _, o) => new PoolWindow(o * s - padding, kernelSize, dilation));
    }

    // PyTorch's pseudo-random intervals: per plane and axis, u ~ U[0,1), α = (in - k)/(out - 1),
    // start_i = ⌊(i + u)α⌋ - ⌊uα⌋, the last window flush with the end. Drawn once, so a plan is one sample.
    internal static PoolPlan FractionalPoolPlan<T>(Tensor<T> input, int[] kernelSize, int[] outputSize, int? seed)
    {
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (kernelSize == null || outputSize == null || kernelSize.Length != outputSize.Length)
            throw new ArgumentException("kernelSize and outputSize must have one entry per pooled axis.");
        int dims = kernelSize.Length;
        if (input.Rank < dims + 1) throw new ArgumentException($"pooling {dims} axes needs at least {dims + 1} dimensions.", nameof(input));
        var spatial = input._shape.Skip(input.Rank - dims).ToArray();
        for (int d = 0; d < dims; d++)
        {
            if (kernelSize[d] <= 0 || outputSize[d] <= 0) throw new ArgumentOutOfRangeException(nameof(kernelSize), "kernel and output sizes must be positive.");
            if (outputSize[d] + kernelSize[d] - 1 > spatial[d])
                throw new ArgumentException($"output size {outputSize[d]} with kernel {kernelSize[d]} does not fit input size {spatial[d]}.");
        }
        int planes = input.Length / spatial.Aggregate(1, (a, b) => a * b);
        var rng = RandomSource(seed);
        var starts = new int[planes, dims][];
        for (int plane = 0; plane < planes; plane++)
            for (int d = 0; d < dims; d++)
            {
                int outN = outputSize[d], k = kernelSize[d], inN = spatial[d];
                double u = rng.NextDouble(), alpha = outN > 1 ? (inN - k) / (double)(outN - 1) : 0;
                var seq = new int[outN];
                for (int i = 0; i < outN - 1; i++) seq[i] = (int)(Math.Floor((i + u) * alpha) - Math.Floor(u * alpha));
                seq[outN - 1] = inN - k;
                starts[plane, d] = seq;
            }
        var kernels = (int[])kernelSize.Clone();
        return new PoolPlan(outputSize, (plane, d, o) => new PoolWindow(starts[plane, d][o], kernels[d]));
    }

    // Each unpooled position's source: the input element whose plane-local index names it, or -1 (a zero). As in
    // PyTorch, an index repeated within a plane keeps the last value written (and its gradient).
    internal static int[] MaxUnpoolSource<T>(Tensor<T> input, Tensor<int> indices, int[] outputSize, out int[] shape)
    {
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (indices == null) throw new ArgumentNullException(nameof(indices));
        if (outputSize == null || outputSize.Length == 0) throw new ArgumentException("outputSize is required.", nameof(outputSize));
        if (!indices._shape.SequenceEqual(input._shape)) throw new ArgumentException("indices must match the input's shape.", nameof(indices));
        // As PyTorch's max_unpool and every pooling plan here: at least one leading (batch or channel) axis.
        if (input.Rank < outputSize.Length + 1) throw new ArgumentException($"unpooling {outputSize.Length} axes needs an input of rank ≥ {outputSize.Length + 1}, got {input.Rank}.", nameof(input));
        int dims = outputSize.Length, inPlane = 1, outPlane = 1;
        for (int d = 0; d < dims; d++) { inPlane *= input._shape[input.Rank - dims + d]; outPlane *= outputSize[d]; }
        int planes = inPlane == 0 ? 0 : input.Length / inPlane;
        ReadOnlySpan<int> idx = (indices.IsContiguous ? indices : indices.Contiguous()).AsSpan();
        var source = new int[planes * outPlane];
        source.AsSpan().Fill(-1);
        for (int plane = 0; plane < planes; plane++)
            for (int i = 0; i < inPlane; i++)
            {
                int target = idx[plane * inPlane + i];
                if (target < 0 || target >= outPlane) throw new ArgumentOutOfRangeException(nameof(indices), $"index {target} is outside the output plane.");
                source[plane * outPlane + target] = plane * inPlane + i;
            }
        shape = new int[input.Rank];
        for (int d = 0; d < input.Rank - dims; d++) shape[d] = input._shape[d];
        for (int d = 0; d < dims; d++) shape[input.Rank - dims + d] = outputSize[d];
        return source;
    }

    // Every output's in-plane tap offsets, plane-major, for the windows of a plan over x's trailing axes.
    internal static List<int>[] WindowTapTable<T>(Tensor<T> x, PoolPlan plan, out int planeSize)
    {
        int dims = plan.OutputSize.Length;
        var spatial = x._shape.Skip(x.Rank - dims).ToArray();
        planeSize = spatial.Aggregate(1, (a, b) => a * b);
        int outPlane = plan.OutputSize.Aggregate(1, (a, b) => a * b), planes = planeSize == 0 ? 0 : x.Length / planeSize;
        var table = new List<int>[planes * outPlane];
        var position = new int[dims];
        for (int plane = 0; plane < planes; plane++)
            for (int o = 0; o < outPlane; o++)
            {
                for (int d = dims - 1, rest = o; d >= 0; d--) { position[d] = rest % plan.OutputSize[d]; rest /= plan.OutputSize[d]; }
                var taps = new List<int>();
                CollectTaps(plane, 0, 0, position, spatial, plan.Window, taps);
                table[plane * outPlane + o] = taps;
            }
        return table;
    }
}
