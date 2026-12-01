// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

[assembly: AwaitableKernelExclusion("LinalgCholeskyAsync",
    "Cholesky is the static Linalg.Cholesky/CholeskyEx (which records its own backward), not an IEngine operation: no engine op computes it.")]
[assembly: AwaitableKernelExclusion("LinalgEighAsync",
    "The symmetric eigendecomposition is the static Linalg.Eigh, not an IEngine operation: no engine op computes it.")]
[assembly: AwaitableKernelExclusion("LinalgLuFactorAsync",
    "The LU factorization is the static Linalg.LuFactor, not an IEngine operation: no engine op computes it.")]
[assembly: AwaitableKernelExclusion("MatMulLhsTransposedAsync",
    "C = Aᵀ·B with A stored [K, M] is the gradient-of-B term of the FP16 matmul backward, which the tape owns; no IEngine operation contracts over the left operand's leading axis.")]

namespace AiDotNet.Tensors.Engines;

// Shape, scan and index operations (#1811). Each runs on the device in float32 for the shapes its kernel handles and
// on the CPU otherwise, as the operations in AwaitableGpuTensorEngine.cs do. Arguments the CPU rejects (an axis out
// of range, an index out of bounds, mismatched shapes) go to the CPU, so the caller sees the CPU's exception; a kernel
// never sees them.
public sealed partial class AwaitableGpuTensorEngine
{
    private delegate Task AxisKernel(IAwaitableGpuBackend backend, IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize,
        int innerSize);

    // ---- Cumulative scans --------------------------------------------------------------------------------------

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorCumSumAsync<T>(Tensor<T> tensor, int axis, CancellationToken cancellationToken = default)
        => Cumulative(tensor, axis, cancellationToken, (be, x, o, outer, n, inner) => be.Parity210CumSumAsync(x, o, outer, n, inner),
            () => _cpu.TensorCumSum(tensor, axis));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorCumProdAsync<T>(Tensor<T> tensor, int axis, CancellationToken cancellationToken = default)
        => Cumulative(tensor, axis, cancellationToken, (be, x, o, outer, n, inner) => be.Parity210CumProdAsync(x, o, outer, n, inner),
            () => _cpu.TensorCumProd(tensor, axis));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorCumMaxAsync<T>(Tensor<T> tensor, int axis, CancellationToken cancellationToken = default)
        => Cumulative(tensor, axis, cancellationToken, (be, x, o, outer, n, inner) => be.Parity210CumMaxAsync(x, o, outer, n, inner),
            () => _cpu.TensorCumMax(tensor, axis));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorCumMinAsync<T>(Tensor<T> tensor, int axis, CancellationToken cancellationToken = default)
        => Cumulative(tensor, axis, cancellationToken, (be, x, o, outer, n, inner) => be.Parity210CumMinAsync(x, o, outer, n, inner),
            () => _cpu.TensorCumMin(tensor, axis));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorLogCumSumExpAsync<T>(Tensor<T> tensor, int axis, CancellationToken cancellationToken = default)
        => Cumulative(tensor, axis, cancellationToken,
            (be, x, o, outer, n, inner) => be.Parity210LogCumSumExpAsync(x, o, outer, n, inner),
            () => _cpu.TensorLogCumSumExp(tensor, axis));

    private ValueTask<Tensor<T>> Cumulative<T>(Tensor<T> tensor, int axis, CancellationToken cancellationToken, AxisKernel kernel,
        Func<Tensor<T>> onCpu)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        var shape = tensor.Shape.ToArray();
        int normalized = axis < 0 ? axis + shape.Length : axis;
        if (DeviceKind<T>() != GpuElementType.Float32 || normalized < 0 || normalized >= shape.Length || tensor.Length == 0)
            return Completed(onCpu);
        var (outer, size, inner) = AxisLayout(shape, normalized);
        return OnDevice(new[] { tensor }, tensor.Length, shape, GpuElementType.Float32,
            (be, inputs, output) => kernel(be, inputs[0], output, outer, size, inner), onCpu);
    }

    // ---- Flip and roll -----------------------------------------------------------------------------------------

    /// <inheritdoc/>
    /// <remarks>Several axes run the single-axis kernel once per distinct axis; an axis named twice flips once, as on the CPU.</remarks>
    public ValueTask<Tensor<T>> TensorFlipAsync<T>(Tensor<T> tensor, int[] axes, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (axes is null) throw new ArgumentNullException(nameof(axes));
        var shape = tensor.Shape.ToArray();
        var distinct = new List<int>();
        bool valid = true;
        foreach (int a in axes)
        {
            if (a < 0 || a >= shape.Length) valid = false;
            else if (!distinct.Contains(a)) distinct.Add(a);
        }
        if (DeviceKind<T>() != GpuElementType.Float32 || !valid || distinct.Count == 0 || tensor.Length == 0)
            return Completed(() => _cpu.TensorFlip(tensor, axes));
        var passes = new List<AxisPass>();
        foreach (int a in distinct)
        {
            var (outer, size, inner) = AxisLayout(shape, a);
            passes.Add((be, x, o) => be.Parity210FlipAxisAsync(x, o, outer, size, inner));
        }
        return Chained(tensor, shape, passes, () => _cpu.TensorFlip(tensor, axes));
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The shifts of an axis named more than once add up, as on the CPU; each axis with a net shift runs the single-axis
    /// kernel once.
    /// </remarks>
    public ValueTask<Tensor<T>> TensorRollAsync<T>(Tensor<T> tensor, int[] shifts, int[] axes, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (shifts is null) throw new ArgumentNullException(nameof(shifts));
        if (axes is null) throw new ArgumentNullException(nameof(axes));
        var shape = tensor.Shape.ToArray();
        bool valid = shifts.Length == axes.Length;
        var net = new int[shape.Length];
        for (int i = 0; valid && i < axes.Length; i++)
        {
            int a = axes[i];
            if (a < 0 || a >= shape.Length) { valid = false; break; }
            int d = shape[a];
            if (d == 0) continue;
            int s = shifts[i] % d;
            if (s < 0) s += d;
            net[a] = (int)(((long)net[a] + s) % d);
        }
        var passes = new List<AxisPass>();
        for (int a = 0; valid && a < shape.Length; a++)
        {
            if (net[a] == 0) continue;
            var (outer, size, inner) = AxisLayout(shape, a);
            int shift = net[a];
            passes.Add((be, x, o) => be.Parity210Roll1DAsync(x, o, outer, size, inner, shift));
        }
        // No net shift is a copy: the CPU makes it.
        if (DeviceKind<T>() != GpuElementType.Float32 || !valid || passes.Count == 0 || tensor.Length == 0)
            return Completed(() => _cpu.TensorRoll(tensor, shifts, axes));
        return Chained(tensor, shape, passes, () => _cpu.TensorRoll(tensor, shifts, axes));
    }

    private delegate Task AxisPass(IAwaitableGpuBackend backend, IGpuBuffer input, IGpuBuffer output);

    // Runs the passes one after another, each reading the previous one's output.
    private ValueTask<Tensor<T>> Chained<T>(Tensor<T> tensor, int[] shape, List<AxisPass> passes, Func<Tensor<T>> onCpu)
        => OnDeviceScope(async (be, buffers) =>
        {
            int size = tensor.Length;
            var current = Track(buffers, UploadFloat(tensor));
            var next = Track(buffers, be.AllocateBuffer(size));
            foreach (var pass in passes)
            {
                await pass(be, current, next).ConfigureAwait(false);
                (current, next) = (next, current);
            }
            return await DownloadTensor<T>(current, size, shape).ConfigureAwait(false);
        }, onCpu);

    // ---- Triangles and diagonals -------------------------------------------------------------------------------

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorTriuAsync<T>(Tensor<T> tensor, int diagonal = 0, CancellationToken cancellationToken = default)
        => Triangle(tensor, cancellationToken, (be, x, o, batch, rows, cols) => be.Parity210TriuAsync(x, o, batch, rows, cols, diagonal),
            () => _cpu.TensorTriu(tensor, diagonal));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorTrilAsync<T>(Tensor<T> tensor, int diagonal = 0, CancellationToken cancellationToken = default)
        => Triangle(tensor, cancellationToken, (be, x, o, batch, rows, cols) => be.Parity210TrilAsync(x, o, batch, rows, cols, diagonal),
            () => _cpu.TensorTril(tensor, diagonal));

    private ValueTask<Tensor<T>> Triangle<T>(Tensor<T> tensor, CancellationToken cancellationToken, AxisKernel kernel,
        Func<Tensor<T>> onCpu)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        var shape = tensor.Shape.ToArray();
        int rank = shape.Length;
        if (DeviceKind<T>() != GpuElementType.Float32 || rank < 2 || tensor.Length == 0)
            return Completed(onCpu);
        int rows = shape[rank - 2], cols = shape[rank - 1];
        int batch = tensor.Length / (rows * cols);
        return OnDevice(new[] { tensor }, tensor.Length, shape, GpuElementType.Float32,
            (be, inputs, output) => kernel(be, inputs[0], output, batch, rows, cols), onCpu);
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorDiagEmbedAsync<T>(Tensor<T> tensor, int offset = 0, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        var shape = tensor.Shape.ToArray();
        int rank = shape.Length;
        if (DeviceKind<T>() != GpuElementType.Float32 || rank < 1 || tensor.Length == 0)
            return Completed(() => _cpu.TensorDiagEmbed(tensor, offset));
        int diagLen = shape[rank - 1];
        long matSize = diagLen + Math.Abs((long)offset);
        int batch = tensor.Length / diagLen;
        // matSize is below 2^32, so its square fits a long; the batch is checked by division, not by multiplying.
        if (matSize > int.MaxValue || matSize * matSize > int.MaxValue / batch)
            return Completed(() => _cpu.TensorDiagEmbed(tensor, offset));
        long outLength = batch * matSize * matSize;
        var outShape = new int[rank + 1];
        Array.Copy(shape, outShape, rank - 1);
        outShape[rank - 1] = outShape[rank] = (int)matSize;
        return OnDevice(new[] { tensor }, (int)outLength, outShape, GpuElementType.Float32,
            (be, inputs, output) => be.Parity210DiagEmbedAsync(inputs[0], output, batch, diagLen, (int)matSize, offset),
            () => _cpu.TensorDiagEmbed(tensor, offset));
    }

    // ---- Index gathers and writes ------------------------------------------------------------------------------

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorTakeAsync<T>(Tensor<T> tensor, Tensor<int> indices, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        Func<Tensor<T>> onCpu = () => _cpu.TensorTake(tensor, indices);
        if (DeviceKind<T>() != GpuElementType.Float32 || tensor.Length == 0 || indices.Length == 0)
            return Completed(onCpu);
        var positions = indices.ToArray();
        if (!AllWithin(positions, tensor.Length)) return Completed(onCpu);
        int outSize = positions.Length, inputLength = tensor.Length;
        return OnDeviceScope(async (be, buffers) =>
        {
            var input = Track(buffers, UploadFloat(tensor));
            var index = Track(buffers, be.AllocateIntBuffer(positions));
            var output = Track(buffers, be.AllocateBuffer(outSize));
            await be.Parity210TakeLinearAsync(input, index, output, outSize, inputLength).ConfigureAwait(false);
            return await DownloadTensor<T>(output, outSize, indices.Shape.ToArray()).ConfigureAwait(false);
        }, onCpu);
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorTakeAlongDimAsync<T>(Tensor<T> tensor, Tensor<int> indices, int dim,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        Func<Tensor<T>> onCpu = () => _cpu.TensorTakeAlongDim(tensor, indices, dim);
        var shape = tensor.Shape.ToArray();
        var indexShape = indices.Shape.ToArray();
        int rank = shape.Length;
        int axis = dim < 0 ? dim + rank : dim;
        if (DeviceKind<T>() != GpuElementType.Float32 || axis < 0 || axis >= rank || indexShape.Length != rank
            || tensor.Length == 0 || indices.Length == 0)
            return Completed(onCpu);
        for (int k = 0; k < rank; k++)
            if (k != axis && indexShape[k] != shape[k]) return Completed(onCpu);
        var positions = indices.ToArray();
        int srcAxis = shape[axis];
        if (!AllWithin(positions, srcAxis)) return Completed(onCpu);
        var (outer, _, inner) = AxisLayout(shape, axis);
        int idxAxis = indexShape[axis], outSize = positions.Length;
        return OnDeviceScope(async (be, buffers) =>
        {
            var input = Track(buffers, UploadFloat(tensor));
            var index = Track(buffers, be.AllocateIntBuffer(positions));
            var output = Track(buffers, be.AllocateBuffer(outSize));
            await be.Parity210TakeAlongDimAsync(input, index, output, outer, idxAxis, inner, srcAxis).ConfigureAwait(false);
            return await DownloadTensor<T>(output, outSize, indexShape).ConfigureAwait(false);
        }, onCpu);
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorIndexFillAsync<T>(Tensor<T> tensor, int axis, Tensor<int> indices, T value,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        Func<Tensor<T>> onCpu = () => _cpu.TensorIndexFill(tensor, axis, indices, value);
        var shape = tensor.Shape.ToArray();
        int rank = shape.Length;
        int normalized = axis < 0 ? axis + rank : axis;
        if (DeviceKind<T>() != GpuElementType.Float32 || normalized < 0 || normalized >= rank || indices.Rank != 1
            || tensor.Length == 0 || indices.Length == 0)
            return Completed(onCpu);
        var positions = indices.ToArray();
        int dstAxis = shape[normalized];
        // The WebGPU fill kernel uses atomic stores: all occurrences of an index publish the same bits.
        if (!AllWithin(positions, dstAxis)) return Completed(onCpu);
        var (outer, _, inner) = AxisLayout(shape, normalized);
        float fill = (float)(object)value!;
        return OnDeviceScope(async (be, buffers) =>
        {
            var output = Track(buffers, UploadFloat(tensor));
            var index = Track(buffers, be.AllocateIntBuffer(positions));
            await be.Parity210IndexFillAsync(output, index, fill, outer, dstAxis, inner, positions.Length).ConfigureAwait(false);
            return await DownloadTensor<T>(output, tensor.Length, shape).ConfigureAwait(false);
        }, onCpu);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Repeated indices go to the CPU: there the last copy wins, while the kernel's writes of one target race.
    /// </remarks>
    public ValueTask<Tensor<T>> TensorIndexCopyAsync<T>(Tensor<T> tensor, int axis, Tensor<int> indices, Tensor<T> source,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (indices is null) throw new ArgumentNullException(nameof(indices));
        if (source is null) throw new ArgumentNullException(nameof(source));
        Func<Tensor<T>> onCpu = () => _cpu.TensorIndexCopy(tensor, axis, indices, source);
        var shape = tensor.Shape.ToArray();
        var sourceShape = source.Shape.ToArray();
        int rank = shape.Length;
        int normalized = axis < 0 ? axis + rank : axis;
        if (DeviceKind<T>() != GpuElementType.Float32 || normalized < 0 || normalized >= rank || indices.Rank != 1
            || sourceShape.Length != rank || tensor.Length == 0 || indices.Length == 0)
            return Completed(onCpu);
        var positions = indices.ToArray();
        if (sourceShape[normalized] != positions.Length) return Completed(onCpu);
        for (int k = 0; k < rank; k++)
            if (k != normalized && sourceShape[k] != shape[k]) return Completed(onCpu);
        int dstAxis = shape[normalized];
        if (!AllWithin(positions, dstAxis) || !Distinct(positions, dstAxis)) return Completed(onCpu);
        var (outer, _, inner) = AxisLayout(shape, normalized);
        return OnDeviceScope(async (be, buffers) =>
        {
            var output = Track(buffers, UploadFloat(tensor));
            var index = Track(buffers, be.AllocateIntBuffer(positions));
            var values = Track(buffers, UploadFloat(source));
            await be.Parity210IndexCopyAsync(output, index, values, outer, dstAxis, inner, positions.Length).ConfigureAwait(false);
            return await DownloadTensor<T>(output, tensor.Length, shape).ConfigureAwait(false);
        }, onCpu);
    }

    // ---- Pairwise ----------------------------------------------------------------------------------------------

    /// <inheritdoc/>
    /// <remarks>The device computes the Euclidean distance (p = 2) between two [rows, features] matrices.</remarks>
    public ValueTask<Tensor<T>> TensorCDistAsync<T>(Tensor<T> x1, Tensor<T> x2, double p = 2.0, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (x1 is null) throw new ArgumentNullException(nameof(x1));
        if (x2 is null) throw new ArgumentNullException(nameof(x2));
        var left = x1.Shape.ToArray();
        var right = x2.Shape.ToArray();
        if (DeviceKind<T>() != GpuElementType.Float32 || p != 2.0 || left.Length != 2 || right.Length != 2
            || left[1] != right[1] || x1.Length == 0 || x2.Length == 0 || (long)left[0] * right[0] > int.MaxValue)
            return Completed(() => _cpu.TensorCDist(x1, x2, p));
        int n = left[0], m = right[0], d = left[1];
        return OnDevice(new[] { x1, x2 }, n * m, new[] { n, m }, GpuElementType.Float32,
            (be, inputs, output) => be.Parity210CdistL2Async(inputs[0], inputs[1], output, n, m, d),
            () => _cpu.TensorCDist(x1, x2, p));
    }

    /// <inheritdoc/>
    /// <remarks>The device computes the similarity along the last axis.</remarks>
    public ValueTask<Tensor<T>> TensorCosineSimilarityAsync<T>(Tensor<T> x1, Tensor<T> x2, int dim = -1, double eps = 1e-8,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (x1 is null) throw new ArgumentNullException(nameof(x1));
        if (x2 is null) throw new ArgumentNullException(nameof(x2));
        Func<Tensor<T>> onCpu = () => _cpu.TensorCosineSimilarity(x1, x2, dim, eps);
        var shape = x1.Shape.ToArray();
        int rank = shape.Length;
        int normalized = dim < 0 ? dim + rank : dim;
        if (DeviceKind<T>() != GpuElementType.Float32 || rank < 1 || normalized != rank - 1 || !SameShape(shape, x2.Shape.ToArray())
            || x1.Length == 0)
            return Completed(onCpu);
        int d = shape[rank - 1];
        int n = x1.Length / d;
        var outShape = new int[rank - 1];
        Array.Copy(shape, outShape, rank - 1);
        float epsilon = (float)eps;
        return OnDeviceScope(async (be, buffers) =>
        {
            var a = Track(buffers, UploadFloat(x1));
            var b = Track(buffers, UploadFloat(x2));
            var output = Track(buffers, be.AllocateBuffer(n));
            await be.Parity210CosineSimilarityLastAsync(a, b, output, n, d, epsilon).ConfigureAwait(false);
            // A vector's similarity is a scalar, as on the CPU.
            var result = await DownloadTensor<T>(output, n, rank == 1 ? new[] { 1 } : outShape).ConfigureAwait(false);
            return rank == 1 ? result.Reshape(Array.Empty<int>()) : result;
        }, onCpu);
    }

    // ---- Normalization -----------------------------------------------------------------------------------------

    /// <inheritdoc/>
    /// <remarks>
    /// The kernel normalizes each row; the row statistics come from the device too: the mean and the mean square of
    /// the centred row are row sums taken as products with a column of ones, two passes as on the CPU.
    /// </remarks>
    public ValueTask<(Tensor<T> Output, Tensor<T> Mean, Tensor<T> Variance)> LayerNormAsync<T>(Tensor<T> input, Tensor<T> gamma,
        Tensor<T> beta, double epsilon, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (gamma is null) throw new ArgumentNullException(nameof(gamma));
        if (beta is null) throw new ArgumentNullException(nameof(beta));
        Func<(Tensor<T>, Tensor<T>, Tensor<T>)> onCpu = () =>
        {
            var output = _cpu.LayerNorm(input, gamma, beta, epsilon, out var mean, out var variance);
            return (output, mean, variance);
        };
        var shape = input.Shape.ToArray();
        var gammaShape = gamma.Shape.ToArray();
        int normalizedDims = gammaShape.Length, batchDims = shape.Length - normalizedDims;
        bool valid = batchDims >= 0 && beta.Length == gamma.Length && gamma.Length > 0 && input.Length > 0;
        for (int i = 0; valid && i < normalizedDims; i++)
            valid = gammaShape[i] == shape[batchDims + i];
        if (DeviceKind<T>() != GpuElementType.Float32 || !valid)
            return new ValueTask<(Tensor<T>, Tensor<T>, Tensor<T>)>(onCpu());
        int features = gamma.Length, rows = input.Length / features;
        var statShape = new int[Math.Max(1, batchDims)];
        if (batchDims == 0) statShape[0] = 1;
        else Array.Copy(shape, statShape, batchDims);
        float eps = (float)epsilon;
        return OnDeviceScope<(Tensor<T>, Tensor<T>, Tensor<T>)>(async (be, buffers) =>
        {
            // One host copy for both uploads: the second happens after awaits, when the caller may have written input.
            var inputData = (float[])(object)input.ToArray();
            var x = Track(buffers, be.AllocateBuffer(inputData));
            var g = Track(buffers, UploadFloat(gamma));
            var b = Track(buffers, UploadFloat(beta));
            var y = Track(buffers, be.AllocateBuffer(input.Length));
            await be.LayerNormAsync(x, g, b, y, rows, features, eps).ConfigureAwait(false);

            var ones = new float[features];
            for (int i = 0; i < features; i++) ones[i] = 1f;
            var column = Track(buffers, be.AllocateBuffer(ones));
            var mean = Track(buffers, be.AllocateBuffer(rows));
            float inverse = 1f / features;
            await be.GemmAsync(x, column, mean, rows, 1, features, inverse).ConfigureAwait(false);
            // centred = x - mean · onesᵀ, then the mean of its squares.
            var centred = Track(buffers, be.AllocateBuffer(inputData));
            await be.GemmAsync(mean, column, centred, rows, features, 1, -1f, 1f).ConfigureAwait(false);
            var squares = Track(buffers, be.AllocateBuffer(input.Length));
            await be.SquareAsync(centred, squares, input.Length).ConfigureAwait(false);
            var variance = Track(buffers, be.AllocateBuffer(rows));
            await be.GemmAsync(squares, column, variance, rows, 1, features, inverse).ConfigureAwait(false);

            var output = await DownloadTensor<T>(y, input.Length, shape).ConfigureAwait(false);
            var meanTensor = await DownloadTensor<T>(mean, rows, statShape).ConfigureAwait(false);
            var varianceTensor = await DownloadTensor<T>(variance, rows, (int[])statShape.Clone()).ConfigureAwait(false);
            return (output, meanTensor, varianceTensor);
        }, onCpu);
    }

    // ---- Padding -----------------------------------------------------------------------------------------------

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> PadAsync<T>(Tensor<T> input, int padTop, int padBottom, int padLeft, int padRight, T padValue,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (input is null) throw new ArgumentNullException(nameof(input));
        Func<Tensor<T>> onCpu = () => _cpu.Pad(input, padTop, padBottom, padLeft, padRight, padValue);
        var shape = input.Shape.ToArray();
        int rank = shape.Length;
        if (DeviceKind<T>() != GpuElementType.Float32 || rank < 2 || padTop < 0 || padBottom < 0 || padLeft < 0 || padRight < 0
            || input.Length == 0)
            return Completed(onCpu);
        int height = shape[rank - 2], width = shape[rank - 1];
        int planes = input.Length / (height * width);
        var outShape = (int[])shape.Clone();
        long outHeight = (long)height + padTop + padBottom, outWidth = (long)width + padLeft + padRight;
        // Each extent is below 2^32, so their product fits a long only once both are checked.
        if (outHeight > int.MaxValue || outWidth > int.MaxValue || outHeight * outWidth > int.MaxValue / planes)
            return Completed(onCpu);
        long outLength = planes * outHeight * outWidth;
        outShape[rank - 2] = (int)outHeight;
        outShape[rank - 1] = (int)outWidth;
        float fill = (float)(object)padValue!;
        // The leading axes, which are not padded, fold into the kernel's N.
        return OnDevice(new[] { input }, (int)outLength, outShape, GpuElementType.Float32,
            (be, inputs, output) => be.Pad4DAsync(inputs[0], output, planes, 1, height, width,
                0, 0, 0, 0, padTop, padBottom, padLeft, padRight, (int)PadMode.Constant, fill),
            onCpu);
    }

    /// <inheritdoc/>
    /// <remarks>The device pads tensors of rank 1 to 4, in every <see cref="PadMode"/>.</remarks>
    public ValueTask<Tensor<T>> PadNdAsync<T>(Tensor<T> input, int[] pad, PadMode mode, T value = default!,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (pad is null) throw new ArgumentNullException(nameof(pad));
        Func<Tensor<T>> onCpu = () => _cpu.PadNd(input, pad, mode, value);
        var shape = input.Shape.ToArray();
        int rank = shape.Length;
        int padAxes = pad.Length / 2;
        if (DeviceKind<T>() != GpuElementType.Float32 || (pad.Length & 1) != 0 || padAxes > rank || rank < 1 || rank > 4
            || input.Length == 0)
            return Completed(onCpu);
        var dimensions = new[] { 1, 1, 1, 1 };
        var before = new int[4];
        var after = new int[4];
        int axisOffset = 4 - rank;
        for (int axis = 0; axis < rank; axis++) dimensions[axisOffset + axis] = shape[axis];
        for (int i = 0; i < padAxes; i++)
        {
            int axis = rank - 1 - i;
            if (pad[i * 2] < 0 || pad[i * 2 + 1] < 0) return Completed(onCpu);
            before[axisOffset + axis] = pad[i * 2];
            after[axisOffset + axis] = pad[i * 2 + 1];
        }
        var outShape = new int[rank];
        long outLength = 1;
        for (int axis = 0; axis < rank; axis++)
        {
            long extent = (long)shape[axis] + before[axisOffset + axis] + after[axisOffset + axis];
            outLength *= extent;
            if (extent > int.MaxValue || outLength > int.MaxValue) return Completed(onCpu);
            outShape[axis] = (int)extent;
        }
        float fill = (float)(object)value!;
        return OnDevice(new[] { input }, (int)outLength, outShape, GpuElementType.Float32,
            (be, inputs, output) => be.Pad4DAsync(inputs[0], output, dimensions[0], dimensions[1], dimensions[2], dimensions[3],
                before[0], after[0], before[1], after[1], before[2], after[2], before[3], after[3], (int)mode, fill),
            onCpu);
    }

    // ---- Products and strided copies ---------------------------------------------------------------------------

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorMatMulTransposedAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        var left = a.Shape.ToArray();
        var right = b.Shape.ToArray();
        if (DeviceKind<T>() != GpuElementType.Float32 || left.Length != 2 || right.Length != 2 || left[1] != right[1]
            || a.Length == 0 || b.Length == 0 || (long)left[0] * right[0] > int.MaxValue)
            return Completed(() => _cpu.TensorMatMulTransposed(a, b));
        int m = left[0], n = right[0], k = left[1];
        return OnDevice(new[] { a, b }, m * n, new[] { m, n }, GpuElementType.Float32,
            (be, inputs, output) => be.MatMulTransposedAsync(inputs[0], inputs[1], output, m, n, k),
            () => _cpu.TensorMatMulTransposed(a, b));
    }

    /// <inheritdoc/>
    public ValueTask<Vector<T>> StridedGatherAsync<T>(Vector<T> source, int offset, int stride, int count = -1,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (source is null) throw new ArgumentNullException(nameof(source));
        Func<Vector<T>> onCpu = () => _cpu.StridedGather(source, offset, stride, count);
        if (DeviceKind<T>() != GpuElementType.Float32 || offset < 0 || stride <= 0 || source.Length == 0)
            return new ValueTask<Vector<T>>(onCpu());
        int taken = count >= 0 ? count : offset < source.Length ? 1 + (source.Length - offset - 1) / stride : 0;
        if (taken == 0 || offset + (long)(taken - 1) * stride >= source.Length)
            return new ValueTask<Vector<T>>(onCpu());
        var data = (float[])(object)source.ToArray();
        return OnDeviceScope(async (be, buffers) =>
        {
            var src = Track(buffers, be.AllocateBuffer(data));
            var dst = Track(buffers, be.AllocateBuffer(taken));
            await be.StridedGatherAsync(src, dst, offset, stride, taken).ConfigureAwait(false);
            var floats = Exact(await be.DownloadBufferAsync(dst).ConfigureAwait(false), taken);
            return (Vector<T>)(object)new Vector<float>(floats);
        }, onCpu);
    }

    /// <inheritdoc/>
    public ValueTask StridedScatterAsync<T>(Vector<T> destination, Vector<T> source, int offset, int stride,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (destination is null) throw new ArgumentNullException(nameof(destination));
        if (source is null) throw new ArgumentNullException(nameof(source));
        int count = source.Length;
        if (DeviceKind<T>() != GpuElementType.Float32 || offset < 0 || stride <= 0 || count == 0
            || offset + (long)(count - 1) * stride >= destination.Length)
        {
            _cpu.StridedScatter(destination, source, offset, stride);
            return default;
        }
        var target = (float[])(object)destination.ToArray();
        var snapshot = source.ToArray();
        var values = (float[])(object)snapshot;
        return new ValueTask(OnDeviceScope<object?>(async (be, buffers) =>
        {
            var src = Track(buffers, be.AllocateBuffer(values));
            var dst = Track(buffers, be.AllocateBuffer(target));
            await be.StridedScatterAsync(src, dst, offset, stride, count).ConfigureAwait(false);
            var written = await be.DownloadBufferAsync(dst).ConfigureAwait(false);
            WriteScattered((Vector<float>)(object)destination, written, offset, stride, count);
            return null;
        }, () =>
        {
            _cpu.StridedScatter(destination, new Vector<T>(snapshot), offset, stride);
            return null;
        }).AsTask());
    }

    // ---- FFT ---------------------------------------------------------------------------------------------------

    /// <inheritdoc/>
    /// <remarks>The device transforms rows whose length is a power of two.</remarks>
    public ValueTask<(Tensor<T> Real, Tensor<T> Imaginary)> FFTAsync<T>(Tensor<T> inputReal, Tensor<T> inputImag,
        CancellationToken cancellationToken = default)
        => Fft(inputReal, inputImag, inverse: false, cancellationToken);

    /// <inheritdoc/>
    /// <remarks>The device transforms rows whose length is a power of two.</remarks>
    public ValueTask<(Tensor<T> Real, Tensor<T> Imaginary)> IFFTAsync<T>(Tensor<T> inputReal, Tensor<T> inputImag,
        CancellationToken cancellationToken = default)
        => Fft(inputReal, inputImag, inverse: true, cancellationToken);

    private ValueTask<(Tensor<T> Real, Tensor<T> Imaginary)> Fft<T>(Tensor<T> inputReal, Tensor<T> inputImag, bool inverse,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (inputReal is null) throw new ArgumentNullException(nameof(inputReal));
        if (inputImag is null) throw new ArgumentNullException(nameof(inputImag));
        Func<(Tensor<T>, Tensor<T>)> onCpu = () =>
        {
            Tensor<T> real, imaginary;
            if (inverse) _cpu.IFFT(inputReal, inputImag, out real, out imaginary);
            else _cpu.FFT(inputReal, inputImag, out real, out imaginary);
            return (real, imaginary);
        };
        var shape = inputReal.Shape.ToArray();
        int rank = shape.Length;
        if (DeviceKind<T>() != GpuElementType.Float32 || rank < 1 || !SameShape(shape, inputImag.Shape.ToArray())
            || inputReal.Length == 0 || (shape[rank - 1] & (shape[rank - 1] - 1)) != 0 || (long)inputReal.Length * 2 > int.MaxValue)
            return new ValueTask<(Tensor<T>, Tensor<T>)>(onCpu());
        int n = shape[rank - 1], length = inputReal.Length, batch = length / n;
        var re = (float[])(object)inputReal.ToArray();
        var im = (float[])(object)inputImag.ToArray();
        return OnDeviceScope<(Tensor<T>, Tensor<T>)>(async (be, buffers) =>
        {
            var interleaved = new float[length * 2];
            for (int i = 0; i < length; i++)
            {
                interleaved[2 * i] = re[i];
                interleaved[2 * i + 1] = im[i];
            }
            var buffer = Track(buffers, be.AllocateBuffer(interleaved));
            await be.LaunchFftAsync(buffer, batch, n, inverse).ConfigureAwait(false);
            var result = await be.DownloadBufferAsync(buffer).ConfigureAwait(false);
            var real = new float[length];
            var imaginary = new float[length];
            for (int i = 0; i < length; i++)
            {
                real[i] = result[2 * i];
                imaginary[i] = result[2 * i + 1];
            }
            return ((Tensor<T>)(object)new Tensor<float>(real, shape), (Tensor<T>)(object)new Tensor<float>(imaginary, (int[])shape.Clone()));
        }, onCpu);
    }

    // ---- Routing -----------------------------------------------------------------------------------------------

    private delegate Task<TResult> DeviceWork<TResult>(IAwaitableGpuBackend backend, List<IGpuBuffer> buffers);

    // Runs work that allocates its own buffers (recorded in the list, released here) and answers with the CPU when the
    // device lacks a capability or a buffer is past its cap, as OnDevice does.
    private async ValueTask<TResult> OnDeviceScope<TResult>(DeviceWork<TResult> work, Func<TResult> onCpu)
    {
        ThrowIfDisposed();
        var buffers = new List<IGpuBuffer>();
        bool computed = false;
        TResult result = default!;
        try
        {
            result = await work(_backend, buffers).ConfigureAwait(false);
            computed = true;
        }
        catch (NotSupportedException)
        {
        }
        catch (GpuBufferTooLargeException) when (BufferCapFallsBackToCpu)
        {
        }
        finally
        {
            foreach (var buffer in buffers) buffer.Dispose();
        }
        return computed ? result : onCpu();
    }

    private static IGpuBuffer Track(List<IGpuBuffer> buffers, IGpuBuffer buffer)
    {
        buffers.Add(buffer);
        return buffer;
    }

    private IGpuBuffer UploadFloat<T>(Tensor<T> tensor) => _backend.AllocateBuffer((float[])(object)tensor.ToArray());

    private async Task<Tensor<T>> DownloadTensor<T>(IGpuBuffer buffer, int size, int[] shape)
        => FromDevice<T>(await _backend.DownloadBufferAsync(buffer).ConfigureAwait(false), size, shape);

    // A pooled buffer can be longer than asked for: keep the first size elements.
    private static float[] Exact(float[] data, int size)
    {
        if (data.Length == size) return data;
        var exact = new float[size];
        Array.Copy(data, exact, size);
        return exact;
    }

    // The [outer, axis, inner] factorization of a row-major shape around one axis.
    private static (int Outer, int Axis, int Inner) AxisLayout(int[] shape, int axis)
    {
        int outer = 1, inner = 1;
        for (int i = 0; i < axis; i++) outer *= shape[i];
        for (int i = axis + 1; i < shape.Length; i++) inner *= shape[i];
        return (outer, shape[axis], inner);
    }

    private static bool AllWithin(int[] indices, int bound)
    {
        foreach (int index in indices)
            if (index < 0 || index >= bound) return false;
        return true;
    }

    // Only the scattered elements change. Written through the destination's own span (a view's elements, not a copy),
    // then its write observer runs, so a cached device copy of the old values is not reused.
    private static void WriteScattered(Vector<float> destination, float[] written, int offset, int stride, int count)
    {
        try
        {
            using var lease = destination.LeaseWritable();
            var span = lease.Span;
            for (int i = 0, index = offset; i < count; i++, index += stride) span[index] = written[index];
        }
        finally
        {
            destination.NotifyWrittenThroughLease();
        }
    }

    // Indices already known to lie in [0, bound). The set grows with the indices, not with the axis.
    private static bool Distinct(int[] indices, int bound)
    {
        if (indices.Length < 2) return true;
        var seen = new HashSet<int>();
        foreach (int index in indices)
            if (!seen.Add(index)) return false;
        return true;
    }
}
