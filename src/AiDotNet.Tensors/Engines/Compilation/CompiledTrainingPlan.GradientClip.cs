using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using DoubleVector = System.Numerics.Vector<double>;
using FloatVector = System.Numerics.Vector<float>;
using SimdOps = System.Numerics.Vector;

namespace AiDotNet.Tensors.Engines.Compilation;

// The clip of each gradient on its own (ICompiledTrainingPlanGradientClip): per tensor by its norm, or per element.
internal sealed partial class CompiledTrainingPlan<T>
{
    private GradientClipKind _gradientClipKind = GradientClipKind.None;
    private double _gradientClipLimit;

    /// <inheritdoc/>
    public void SetGradientClip(GradientClipKind kind, double limit)
    {
        if (kind != GradientClipKind.None && kind != GradientClipKind.NormPerTensor && kind != GradientClipKind.Value)
            throw new ArgumentOutOfRangeException(nameof(kind), kind, "Unknown gradient clip.");
        if (kind != GradientClipKind.None && (double.IsNaN(limit) || double.IsInfinity(limit) || limit <= 0))
            throw new ArgumentOutOfRangeException(nameof(limit), limit, "The gradient clip limit must be positive and finite.");
        _gradientClipKind = kind;
        _gradientClipLimit = kind == GradientClipKind.None ? 0.0 : limit;
        RetireCapturedOptimizerIfIneligible();   // a captured clip baked the previous one in
    }

    private readonly List<IGpuBuffer> _eachClipBuffers = new();
    private readonly List<int> _eachClipSizes = new();
    private readonly List<Tensor<T>> _eachClipHost = new();

    // Every gradient is clipped where it lives, so unlike the global norm a mix of host and device gradients is fine.
    private void ClipEachGradient(Tensor<T>[] gradients)
    {
        if (_gradientClipKind == GradientClipKind.None) return;
        _eachClipBuffers.Clear();
        _eachClipSizes.Clear();
        _eachClipHost.Clear();
        IDirectGpuBackend? backend = null;
        for (int p = 0; p < gradients.Length; p++)
        {
            var gradient = gradients[p];
            if (gradient is null || gradient.Length == 0) continue;
            if (gradient.TryGetGpuBuffer() is { } buffer)
            {
                // A device pass reads fp32: over another element type it would corrupt the gradient.
                if (typeof(T) != typeof(float) || gradient._gpuBackend is not IDirectGpuBackend owner)
                    throw new NotSupportedException(
                        $"Gradient {p} lives on backend '{gradient._gpuBackend?.BackendName}', where only fp32 gradients can be "
                        + "clipped. Move the model to the CPU for training, or call SetGradientClip(GradientClipKind.None, 0).");
                if (backend is not null && !ReferenceEquals(owner, backend))
                {
                    ClipEachOnDevice(backend);
                    _eachClipBuffers.Clear();
                    _eachClipSizes.Clear();
                }
                backend = owner;
                _eachClipBuffers.Add(buffer);
                _eachClipSizes.Add(gradient.Length);
                continue;
            }
            // The gradient of a parameter whose storage was never needed is zero (see ClipGradientsGlobalL2).
            if (gradients.Length == _parameters.Length && _parameters[p] is not { HasMaterializedOptimizerStorage: true }) continue;
            _eachClipHost.Add(gradient);
        }
        if (backend is not null)
        {
            ClipEachOnDevice(backend);
            // A device write: re-arm the host copies' pending downloads, or a host reader keeps the unclipped values.
            var engine = _engine.As<DirectGpuTensorEngine>();
            foreach (var gradient in gradients)
                if (gradient is { Length: > 0 } && gradient.TryGetGpuBuffer() is { } buffer && gradient._gpuBackend is IDirectGpuBackend owner)
                    engine?.BindResidentBuffer(gradient, buffer, owner);
        }
        if (_eachClipHost.Count == 0) return;
        if (_gradientClipKind == GradientClipKind.Value) ClipHostElements(_eachClipHost, _gradientClipLimit);
        else ClipHostTensorsByNorm(_eachClipHost, _gradientClipLimit);
        _eachClipHost.Clear();
    }

    private void ClipEachOnDevice(IDirectGpuBackend backend)
    {
        if (backend is IGradientClipKernels kernels)
        {
            if (_gradientClipKind == GradientClipKind.Value) kernels.ClipElements(_eachClipBuffers, _eachClipSizes, (float)_gradientClipLimit);
            else kernels.ClipEachTensorByNorm(_eachClipBuffers, _eachClipSizes, _gradientClipLimit);
            return;
        }
        for (int i = 0; i < _eachClipBuffers.Count; i++)
        {
            if (_gradientClipKind == GradientClipKind.Value) ClipDeviceElements(backend, _eachClipBuffers[i], _eachClipSizes[i]);
            else ClipDeviceTensorByNorm(backend, _eachClipBuffers[i], _eachClipSizes[i]);
        }
    }

    // Plan-owned scratch: a buffer released with work on it still queued can be handed out and overwritten.
    private IGpuBuffer? _eachClipRecord, _eachClipNorm, _eachClipLimitBuffer, _eachClipElements;
    private IDirectGpuBackend? _eachClipScratchBackend;

    private void ReleaseEachClipScratch()
    {
        _eachClipRecord?.Dispose(); _eachClipNorm?.Dispose(); _eachClipLimitBuffer?.Dispose(); _eachClipElements?.Dispose();
        _eachClipRecord = _eachClipNorm = _eachClipLimitBuffer = _eachClipElements = null;
        _eachClipScratchBackend = null;
    }

    private IGpuBuffer EachClipElements(IDirectGpuBackend backend, int size)
    {
        if (_eachClipElements is { } existing && existing.Size >= size) return existing;
        _eachClipElements?.Dispose();
        return _eachClipElements = backend.AllocateBuffer(size);
    }

    private void UseEachClipScratch(IDirectGpuBackend backend)
    {
        if (_eachClipScratchBackend is not null && !ReferenceEquals(_eachClipScratchBackend, backend)) ReleaseEachClipScratch();
        _eachClipScratchBackend = backend;
    }

    private void ClipDeviceElements(IDirectGpuBackend backend, IGpuBuffer gradient, int size)
    {
        UseEachClipScratch(backend);
        // x - x is 0, or NaN for a NaN or infinite element, which the clamp would otherwise hide from the finiteness check.
        var nonFinite = EachClipElements(backend, size);
        backend.Subtract(gradient, gradient, nonFinite, size);
        backend.ClipByValue(gradient, gradient, (float)_gradientClipLimit, size);
        backend.Add(gradient, nonFinite, gradient, size);
    }

    private void ClipDeviceTensorByNorm(IDirectGpuBackend backend, IGpuBuffer gradient, int size)
    {
        UseEachClipScratch(backend);
        var norm = _eachClipNorm ??= backend.AllocateBuffer(1);
        var limit = _eachClipLimitBuffer ??= backend.AllocateBuffer(1);
        if (backend is IMultiTensorKernels multi)
        {
            var record = _eachClipRecord ??= backend.AllocateBuffer(Gpu.DeterministicGradientNorm.RecordWords);
            multi.MultiTensorSumOfSquares(new[] { gradient }, new[] { size }, record);
            backend.Copy(record, Gpu.DeterministicGradientNorm.WordNorm, norm, 0, 1);
        }
        else
        {
            var squares = EachClipElements(backend, size);
            backend.Multiply(gradient, gradient, squares, size);
            backend.SumAxis(squares, norm, 1, size);
            backend.Sqrt(norm, norm, 1);
        }
        // limit / max(norm, limit): exactly 1 when the limit is not reached, and no division by a zero norm.
        backend.Fill(limit, (float)_gradientClipLimit, 1);
        backend.Max(norm, limit, norm, 1);
        backend.Divide(limit, norm, norm, 1);
        if (backend is IDeviceScalarOps scalars) scalars.ScaleByDeviceScalar(gradient, norm, size);
        else backend.BroadcastMultiplyFirstAxis(gradient, norm, gradient, 1, size);
    }

    private void ClipHostTensorsByNorm(List<Tensor<T>> gradients, double limit)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        _clipFloatItems.Clear();
        foreach (var gradient in gradients)
            if (DenseArray(gradient) is float[] floats) _clipFloatItems.Add((floats, gradient.Length));
        if (_clipFloatSums.Length < _clipFloatItems.Count) _clipFloatSums = new double[_clipFloatItems.Count];
        SumSquaresMany(_clipFloatItems, _clipFloatSums, ref _clipPartials, ref _clipUnits);
        _clipFloatItems.Clear();
        int floatItem = 0;
        foreach (var gradient in gradients)
        {
            double sum = DenseArray(gradient) switch
            {
                float[] => _clipFloatSums[floatItem++],
                double[] doubles => SumSquaresVectorized(doubles, gradient.Length),
                _ => ScaledSumOfSquares(gradient, 1.0, numOps),
            };
            double norm = Math.Sqrt(sum);
            if (double.IsInfinity(sum))
            {
                // Finite double gradients can overflow the sum: measure them again, scaled by the largest one.
                double largest = 0.0;
                for (int i = 0; i < gradient.Length; i++) largest = Math.Max(largest, Math.Abs(numOps.ToDouble(gradient.GetFlat(i))));
                norm = double.IsNaN(largest) || double.IsInfinity(largest)
                    ? double.NaN
                    : Math.Sqrt(ScaledSumOfSquares(gradient, largest, numOps)) * largest;
            }
            if (!(norm > limit)) continue;   // also a NaN norm
            double scale = limit / norm;
            switch (gradient.GetCpuBackingForContiguousWrite(out int offset))
            {
                case float[] floats when offset == 0:
                    ScaleInPlaceChunked(floats, gradient.Length, (float)scale);
                    gradient.IncrementVersion();
                    break;
                case double[] doubles when offset == 0:
                    ScaleInPlaceVectorized(doubles, gradient.Length, scale);
                    gradient.IncrementVersion();
                    break;
                default:
                    gradient.ScaleLogicalInPlace(numOps.FromDouble(scale));
                    break;
            }
        }
    }

    // The array holding exactly this gradient's elements from index 0, or null for a view.
    private static T[]? DenseArray(Tensor<T> gradient)
        => gradient.IsContiguous && gradient.GetCpuBackingForStridedRead(out int offset) is { } array && offset == 0 ? array : null;

    private static double ScaledSumOfSquares(Tensor<T> gradient, double divisor, Interfaces.INumericOperations<T> numOps)
    {
        double sum = 0.0;
        for (int i = 0; i < gradient.Length; i++)
        {
            double v = numOps.ToDouble(gradient.GetFlat(i)) / divisor;
            sum += v * v;
        }
        return sum;
    }

    private const int ElementClipChunk = 64 * 1024;

    private static void ClipHostElements(List<Tensor<T>> gradients, double limit)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        foreach (var gradient in gradients)
        {
            int length = gradient.Length;
            var array = gradient.GetCpuBackingForContiguousWrite(out int offset);
            if (array is float[] || array is double[])
            {
                int chunks = (length + ElementClipChunk - 1) / ElementClipChunk;
                CpuParallelSettings.ParallelForOrSerial(0, chunks, length, c =>
                {
                    int start = offset + c * ElementClipChunk, count = Math.Min(ElementClipChunk, length - c * ElementClipChunk);
                    if (array is float[] floats) ClipElements(floats, start, count, (float)limit);
                    else if (array is double[] doubles) ClipElements(doubles, start, count, limit);
                }, deterministicSafe: true);
                gradient.IncrementVersion();
                continue;
            }
            bool changed = false;
            T upper = numOps.FromDouble(limit), lower = numOps.FromDouble(-limit);
            for (int i = 0; i < length; i++)
            {
                double v = numOps.ToDouble(gradient.GetFlat(i));
                if (double.IsInfinity(v) || !(Math.Abs(v) > limit)) continue;
                gradient.SetFlat(i, v > 0 ? upper : lower);
                changed = true;
            }
            if (changed) gradient.IncrementVersion();
        }
    }

    private static void ClipElements(float[] values, int start, int count, float limit)
    {
        int i = start, end = start + count;
        if (SimdOps.IsHardwareAccelerated)
        {
            var upper = new FloatVector(limit);
            var infinity = new FloatVector(float.PositiveInfinity);
            for (; i <= end - FloatVector.Count; i += FloatVector.Count)
            {
                var v = new FloatVector(values, i);
                var magnitude = SimdOps.Abs(v);
                var clip = SimdOps.BitwiseAnd(SimdOps.GreaterThan(magnitude, upper), SimdOps.LessThan(magnitude, infinity));
                if (SimdOps.EqualsAll(clip, System.Numerics.Vector<int>.Zero)) continue;
                var bound = SimdOps.ConditionalSelect(SimdOps.GreaterThan(v, FloatVector.Zero), upper, -upper);
                SimdOps.ConditionalSelect(clip, bound, v).CopyTo(values, i);
            }
        }
        for (; i < end; i++)
        {
            float v = values[i];
            if (Math.Abs(v) > limit && !float.IsInfinity(v)) values[i] = v > 0 ? limit : -limit;
        }
    }

    private static void ClipElements(double[] values, int start, int count, double limit)
    {
        int i = start, end = start + count;
        if (SimdOps.IsHardwareAccelerated)
        {
            var upper = new DoubleVector(limit);
            var infinity = new DoubleVector(double.PositiveInfinity);
            for (; i <= end - DoubleVector.Count; i += DoubleVector.Count)
            {
                var v = new DoubleVector(values, i);
                var magnitude = SimdOps.Abs(v);
                var clip = SimdOps.BitwiseAnd(SimdOps.GreaterThan(magnitude, upper), SimdOps.LessThan(magnitude, infinity));
                if (SimdOps.EqualsAll(clip, System.Numerics.Vector<long>.Zero)) continue;
                var bound = SimdOps.ConditionalSelect(SimdOps.GreaterThan(v, DoubleVector.Zero), upper, -upper);
                SimdOps.ConditionalSelect(clip, bound, v).CopyTo(values, i);
            }
        }
        for (; i < end; i++)
        {
            double v = values[i];
            if (Math.Abs(v) > limit && !double.IsInfinity(v)) values[i] = v > 0 ? limit : -limit;
        }
    }
}
