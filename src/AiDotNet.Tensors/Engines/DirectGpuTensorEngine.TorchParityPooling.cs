using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Device paths for the parity pooling ops that computed on the host (#1112 tier 1): adaptive max pooling over 1 and 3
/// axes reuses <see cref="DeviceWindowMax{T}"/>; adaptive average pooling over 1 and 3 axes and Lp pooling gather each
/// window's taps (padded with an appended zero) on the device, sum the rows, and finish with the window's 1/count or
/// the 1/p power -- the CPU's WindowPool reductions. Under an active tape they defer to the CPU implementation, which
/// records the backward.
/// </summary>
public partial class DirectGpuTensorEngine
{
    /// <inheritdoc/>
    public override Tensor<T> TensorAdaptiveMaxPool1D<T>(Tensor<T> input, int outputSize)
    {
        if (TryRecordCompiledOp("TensorAdaptiveMaxPool1D", new Tensor<T>?[] { input }, e => e.TensorAdaptiveMaxPool1D(input, outputSize), out var compiledNode))
            return compiledNode;
        return AdaptiveMaxOnDevice(input, new[] { outputSize }, "TensorAdaptiveMaxPool1D") ?? HostFallback("TensorAdaptiveMaxPool1D", () => base.TensorAdaptiveMaxPool1D(input, outputSize));
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorAdaptiveMaxPool3D<T>(Tensor<T> input, int[] outputSize)
    {
        if (TryRecordCompiledOp("TensorAdaptiveMaxPool3D", new Tensor<T>?[] { input }, e => e.TensorAdaptiveMaxPool3D(input, outputSize), out var compiledNode))
            return compiledNode;
        return (outputSize is { Length: 3 } ? AdaptiveMaxOnDevice(input, outputSize, "TensorAdaptiveMaxPool3D") : null)
           ?? HostFallback("TensorAdaptiveMaxPool3D", () => base.TensorAdaptiveMaxPool3D(input, outputSize));
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorAdaptiveAvgPool1D<T>(Tensor<T> input, int outputSize)
    {
        if (TryRecordCompiledOp("TensorAdaptiveAvgPool1D", new Tensor<T>?[] { input }, e => e.TensorAdaptiveAvgPool1D(input, outputSize), out var compiledNode))
            return compiledNode;
        return AdaptiveAverageOnDevice(input, new[] { outputSize }, "TensorAdaptiveAvgPool1D") ?? HostFallback("TensorAdaptiveAvgPool1D", () => base.TensorAdaptiveAvgPool1D(input, outputSize));
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorAdaptiveAvgPool3D<T>(Tensor<T> input, int[] outputSize)
    {
        if (TryRecordCompiledOp("TensorAdaptiveAvgPool3D", new Tensor<T>?[] { input }, e => e.TensorAdaptiveAvgPool3D(input, outputSize), out var compiledNode, inInferenceTrace: true))
            return compiledNode;
        return (outputSize is { Length: 3 } ? AdaptiveAverageOnDevice(input, outputSize, "TensorAdaptiveAvgPool3D") : null)
           ?? HostFallback("TensorAdaptiveAvgPool3D", () => base.TensorAdaptiveAvgPool3D(input, outputSize));
    }

    /// <inheritdoc/>
    public override Tensor<T> TensorLpPool<T>(Tensor<T> input, double power, int[] kernelSize, int[]? stride = null)
    {
        if (TryRecordCompiledOp("TensorLpPool", new Tensor<T>?[] { input }, e => e.TensorLpPool(input, power, kernelSize, stride), out var compiledNode, inInferenceTrace: true))
            return compiledNode;
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HostBoundary);
        // The zero pad contributes 0^p, which is 0 only for p > 0; other powers (and invalid arguments) take the CPU path.
        if (input is not null && power > 0 && !double.IsInfinity(power) && kernelSize is { Length: > 0 }
            && (stride is null || stride.Length == kernelSize.Length)
            && input.Rank >= kernelSize.Length + 1)
        {
            int dims = kernelSize.Length;
            var steps = stride ?? kernelSize;
            int prefix = input.Rank - dims;
            bool valid = true;
            for (int d = 0; d < dims; d++)
            {
                if (kernelSize[d] <= 0 || steps[d] <= 0 || kernelSize[d] > input._shape[prefix + d])
                {
                    valid = false;
                    break;
                }
            }
            if (valid)
            {
                var outSize = new int[dims];
                for (int d = 0; d < dims; d++)
                    outSize[d] = (input._shape[prefix + d] - kernelSize[d]) / steps[d] + 1;
                var plan = new PoolPlan(outSize, (_, d, o) => new PoolWindow(o * steps[d], kernelSize[d]));
                if (WindowSumOnDevice(input, plan, "TensorLpPool", power) is { } onDevice) return onDevice;
            }
        }
        return HostFallback("TensorLpPool", () => base.TensorLpPool(input!, power, kernelSize, stride));
    }

    // The CPU path for an op whose device path declined: recorded, as every host-computed parity op is.
    private static Tensor<T> HostFallback<T>(string opName, Func<Tensor<T>> host)
    {
        GpuLaunchProbe.OnFallback(opName + ": no device kernel", null);
        return host();
    }

    private Tensor<T>? AdaptiveMaxOnDevice<T>(Tensor<T> input, int[] outputSize, string opName)
    {
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HostBoundary);
        if (input is null || IsTapeActive<T>(opName) || outputSize.Any(o => o <= 0) || input.Rank < outputSize.Length + 1) return null;
        return DeviceWindowMaxValues(input, AdaptivePoolPlan(input, outputSize), opName);
    }

    private Tensor<T>? AdaptiveAverageOnDevice<T>(Tensor<T> input, int[] outputSize, string opName)
    {
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HostBoundary);
        if (input is null || outputSize.Any(o => o <= 0) || input.Rank < outputSize.Length + 1) return null;
        return WindowSumOnDevice(input, AdaptivePoolPlan(input, outputSize), opName, power: null);
    }

    // Sum over each window of a pooling plan on the device, finished as an average (power null) or as the Lp norm
    // (sum of x^p, then ^(1/p)). The taps (built from shapes alone) are padded to a common width with the index of a
    // zero appended to the input, which contributes nothing to either sum.
    private Tensor<T>? WindowSumOnDevice<T>(Tensor<T> x, PoolPlan plan, string opName, double? power)
    {
        using var __gpuOp = EnterGpuOp();
        if (x.Length == 0 || IsTapeActive<T>(opName) || !TryGetBackend(out _) || DirectGpuEngine.ShouldFallbackForPrecision<T>()) return null;
        try
        {
            var table = WindowTapTable(x, plan, out int planeSize);
            int dims = plan.OutputSize.Length, n = table.Length, width = 0, minWidth = int.MaxValue;
            int outPlane = 1;
            for (int d = 0; d < dims; d++) outPlane *= plan.OutputSize[d];
            foreach (var taps in table)
            {
                if (taps.Count == 0) return null;
                if (taps.Count > width) width = taps.Count;
                if (taps.Count < minWidth) minWidth = taps.Count;
            }
            bool uniformWidth = minWidth == width;
            int zero = x.Length;
            var flat = new int[n * width];
            var ops = MathHelper.GetNumericOperations<T>();
            bool needPerWindowInverse = !power.HasValue && !uniformWidth;
            var inverseCount = needPerWindowInverse ? new T[n] : null;
            for (int o = 0; o < n; o++)
            {
                int planeBase = o / outPlane * planeSize;
                var taps = table[o];
                int rowOffset = o * width;
                int count = taps.Count;
                for (int j = 0; j < count; j++) flat[rowOffset + j] = planeBase + taps[j];
                for (int j = count; j < width; j++) flat[rowOffset + j] = zero;
                if (inverseCount is not null) inverseCount[o] = ops.FromDouble(1.0 / count);
            }
            var flatInput = Reshape(x, new[] { x.Length });
            var source = uniformWidth
                ? flatInput
                : TensorConcatenate(new[] { flatInput, new Tensor<T>(new[] { 1 }) }, 0);
            var gathered = Reshape(TensorTake(source, new Tensor<int>(flat, new[] { n * width })), new[] { n, width });
            // TensorPow through IEngine: the device kernel is an explicit interface member; the class-level overload is
            // the host CpuEngine loop, which downloaded the gathered windows and the sums.
            IEngine engine = this;
            if (power is double p) gathered = engine.TensorPow(gathered, ops.FromDouble(p));
            var sums = ReduceSum(gathered, new[] { 1 }, keepDims: false);
            Tensor<T> reduced;
            if (power is double q)
                reduced = engine.TensorPow(sums, ops.FromDouble(1.0 / q));
            else if (inverseCount is not null)
                reduced = TensorMultiply(sums, new Tensor<T>(inverseCount, new[] { n }));
            else
                reduced = TensorMultiplyScalar(sums, ops.FromDouble(1.0 / width));
            int prefix = x.Rank - dims;
            var outShape = new int[prefix + dims];
            Array.Copy(x._shape, 0, outShape, 0, prefix);
            Array.Copy(plan.OutputSize, 0, outShape, prefix, dims);
            return Reshape(reduced, outShape);
        }
        catch (NotSupportedException ex) {
            GpuLaunchProbe.OnFallback(opName, ex);
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
    }
}
