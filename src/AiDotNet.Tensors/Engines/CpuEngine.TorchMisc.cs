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

/// <summary>Activations, fused add-multiply ops, index-mapping ops and predicates (see the matching <see cref="IEngine"/> members).</summary>
public partial class CpuEngine
{
    /// <inheritdoc/>
    public virtual Tensor<T> TensorCelu<T>(Tensor<T> tensor, double alpha = 1.0)
    {
        if (alpha == 0) throw new ArgumentOutOfRangeException(nameof(alpha), "alpha must be non-zero.");
        return SpecialUnaryCore("TensorCelu", tensor, SpecialUnaryFastKind.Celu, alpha, 0.0,
            x => x > 0 ? x : alpha * (Math.Exp(x / alpha) - 1),
            (x, _) => x > 0 ? 1 : Math.Exp(x / alpha), e => e.TensorCelu(tensor, alpha), (e, x, _) => DCelu(e, x, alpha));
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorHardtanh<T>(Tensor<T> tensor, double minValue = -1.0, double maxValue = 1.0)
        => SpecialUnaryCore("TensorHardtanh", tensor, SpecialUnaryFastKind.Hardtanh, minValue, maxValue,
            x => Math.Min(Math.Max(x, minValue), maxValue),
            (x, _) => x > minValue && x < maxValue ? 1 : 0, e => e.TensorHardtanh(tensor, minValue, maxValue),
            (_, x, _) => BackwardFunctions<T>.HostMask(x, v => v > minValue && v < maxValue));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorLogSigmoid<T>(Tensor<T> tensor)
        => SpecialUnaryCore("TensorLogSigmoid", tensor, SpecialUnaryFastKind.LogSigmoid, 0.0, 0.0,
            x => Math.Min(x, 0) - Math.Log(1 + Math.Exp(-Math.Abs(x))),
            (x, _) => 1 / (1 + Math.Exp(x)), e => e.TensorLogSigmoid(tensor), (e, x, _) => e.TensorSigmoid(e.TensorNegate(x)));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorSoftsign<T>(Tensor<T> tensor)
        => SpecialUnaryCore("TensorSoftsign", tensor, SpecialUnaryFastKind.Softsign, 0.0, 0.0,
            x => x / (1 + Math.Abs(x)),
            (x, _) => 1 / ((1 + Math.Abs(x)) * (1 + Math.Abs(x))), e => e.TensorSoftsign(tensor), DSoftsign<T>);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorSoftmin<T>(Tensor<T> tensor, int axis = -1) => Softmax(TensorNegate(tensor), axis);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorRrelu<T>(Tensor<T> tensor, double lower = 1.0 / 8, double upper = 1.0 / 3, bool training = false, int? seed = null)
    {
        if (!training)
        {
            // Evaluation RReLU is leaky_relu with the slope range's midpoint, as torch.nn.functional.rrelu computes it.
            // Routing it there gives it LeakyReLU's graph node, so an inference trace captures it instead of freezing
            // the trace's values.
            if (tensor == null) throw new ArgumentNullException(nameof(tensor));
            if (lower > upper) throw new ArgumentException("lower must not exceed upper.", nameof(lower));
            return TensorLeakyReLU(tensor, Scalar<T>((lower + upper) / 2));
        }
        if (seed is null && GraphMode.IsActive && !GraphMode.IsInferenceTrace)
        {
            // Unseeded training draws new slopes every step. The compiled backward re-runs the op under a tape, so
            // each replay draws one seed for its forward and the backward reuses it: the gradient then uses the slopes
            // the forward applied, as the eager tape does. Replays of one plan share this source, so they must not
            // run concurrently (System.Random is not thread-safe).
            var seeds = RandomSource(null);
            int stepSeed = 0;
            if (TryRecordCompiledOp("TensorRrelu", new Tensor<T>?[] { tensor },
                    e => { stepSeed = seeds.Next(); return e.TensorRrelu(tensor, lower, upper, training: true, stepSeed); },
                    out var unseededNode,
                    backwardForward: e => e.TensorRrelu(tensor, lower, upper, training: true, stepSeed),
                    replaysHostState: true))
                return unseededNode;
        }
        else if (seed is not null && GraphMode.IsActive
            && TryRecordCompiledOp("TensorRrelu", new Tensor<T>?[] { tensor }, e => e.TensorRrelu(tensor, lower, upper, training, seed), out var compiledNode))
            return compiledNode;
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HostBoundary);
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (lower > upper) throw new ArgumentException("lower must not exceed upper.", nameof(lower));
        var ops = MathHelper.GetNumericOperations<T>();
        var rng = RandomSource(seed);
        var source = tensor.IsContiguous ? tensor : tensor.Contiguous();
        int len = source.Length;
        bool recording = DifferentiableOps.IsRecording<T>();
        double[]? slopes = recording ? new double[len] : null;
        var result = new Tensor<T>((int[])source._shape.Clone());
        if (len > 0)
        {
            using var sourceKeep1 = new KeepAliveScope(source);
            ReadOnlySpan<T> srcSpan = source.AsSpanUnmarked();
            using var dstLease = result.LeaseWritable();
            Span<T> dstSpan = dstLease.Span;
            double spanRange = upper - lower;
            if (typeof(T) == typeof(float))
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < len; i++)
                {
                    float v = Unsafe.Add(ref sRef, i);
                    double sl = v > 0f ? 1.0 : lower + spanRange * rng.NextDouble();
                    if (slopes is not null) slopes[i] = sl;
                    Unsafe.Add(ref dRef, i) = (float)(sl * v);
                }
            }
            else if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < len; i++)
                {
                    double v = Unsafe.Add(ref sRef, i);
                    double sl = v > 0.0 ? 1.0 : lower + spanRange * rng.NextDouble();
                    if (slopes is not null) slopes[i] = sl;
                    Unsafe.Add(ref dRef, i) = sl * v;
                }
            }
            else
            {
                for (int i = 0; i < len; i++)
                {
                    double v = ops.ToDouble(srcSpan[i]);
                    double sl = v > 0 ? 1.0 : lower + spanRange * rng.NextDouble();
                    if (slopes is not null) slopes[i] = sl;
                    StoreRreluGeneric(dstSpan, i, ops, sl * v);
                }
            }
        }
        if (recording && slopes is not null)
            DifferentiableOps.RecordUnary("TensorRrelu", result, tensor, RreluBackward<T>, new object[] { slopes });
        return result;
    }

    [ScalarKernel("Generic non-float/double element store after float and double span fast paths.")]
    private static void StoreRreluGeneric<T>(Span<T> dst, int index, Interfaces.INumericOperations<T> ops, double value)
        => dst[index] = ops.FromDouble(value);

    private static void RreluBackward<T>(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var slopes = (double[])savedState[0];
        if (BackwardFunctions<T>.CreatesGraph)
        {
            // g ⊙ (the forward's per-element slope) as a recorded multiply by a constant, so the gradient stays
            // connected to g under create-graph (its derivative in x is zero, the slopes being fixed by the forward).
            var slopeTensor = RoIAlignPlan.FromDoubles<T>(slopes, (int[])inputs[0]._shape.Clone());
            DifferentiableOps.AccumulateGrad(grads, inputs[0], engine.TensorMultiply(gradOutput, slopeTensor), engine);
            return;
        }
        var g = (gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous()).AsSpan().ToArray();
        DifferentiableOps.AccumulateGrad(grads, inputs[0],
            FromDoubles<T>((int[])inputs[0]._shape.Clone(), i => ops.ToDouble(g[i]) * slopes[i]), engine);
    }

    private static T Scalar<T>(double value) => MathHelper.GetNumericOperations<T>().FromDouble(value);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorRsub<T>(Tensor<T> input, Tensor<T> other, double alpha = 1)
        => TensorSubtract(other, alpha == 1 ? input : TensorMultiplyScalar(input, Scalar<T>(alpha)));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorAddcmul<T>(Tensor<T> input, Tensor<T> tensor1, Tensor<T> tensor2, double value = 1)
        => TensorAdd(input, TensorMultiplyScalar(TensorMultiply(tensor1, tensor2), Scalar<T>(value)));

    /// <inheritdoc/>
    public virtual Tensor<T> TensorAddcdiv<T>(Tensor<T> input, Tensor<T> tensor1, Tensor<T> tensor2, double value = 1)
        => TensorAdd(input, TensorMultiplyScalar(TensorDivide(tensor1, tensor2), Scalar<T>(value)));

    // β·input + α·product; as in PyTorch, β = 0 ignores input entirely (NaN or ∞ there does not propagate).
    private Tensor<T> ScaledSum<T>(Tensor<T> input, Tensor<T> product, double beta, double alpha)
    {
        var scaled = alpha == 1 ? product : TensorMultiplyScalar(product, Scalar<T>(alpha));
        if (beta == 0) return scaled;
        return TensorAdd(beta == 1 ? input : TensorMultiplyScalar(input, Scalar<T>(beta)), scaled);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorAddmv<T>(Tensor<T> input, Tensor<T> mat, Tensor<T> vec, double beta = 1, double alpha = 1)
    {
        if (mat == null) throw new ArgumentNullException(nameof(mat));
        if (vec == null) throw new ArgumentNullException(nameof(vec));
        var product = Reshape(TensorMatMul(mat, Reshape(vec, new[] { vec.Length, 1 })), new[] { mat._shape[0] });
        return ScaledSum(input, product, beta, alpha);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorAddr<T>(Tensor<T> input, Tensor<T> vec1, Tensor<T> vec2, double beta = 1, double alpha = 1)
    {
        if (vec1 == null) throw new ArgumentNullException(nameof(vec1));
        if (vec2 == null) throw new ArgumentNullException(nameof(vec2));
        var product = TensorMatMul(Reshape(vec1, new[] { vec1.Length, 1 }), Reshape(vec2, new[] { 1, vec2.Length }));
        return ScaledSum(input, product, beta, alpha);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorBaddbmm<T>(Tensor<T> input, Tensor<T> batch1, Tensor<T> batch2, double beta = 1, double alpha = 1)
        => ScaledSum(input, BatchMatMul(batch1, batch2), beta, alpha);

    /// <inheritdoc/>
    public virtual Tensor<T> TensorAddbmm<T>(Tensor<T> input, Tensor<T> batch1, Tensor<T> batch2, double beta = 1, double alpha = 1)
        => ScaledSum(input, ReduceSum(BatchMatMul(batch1, batch2), new[] { 0 }, keepDims: false), beta, alpha);

    // output[o] = input[source[o]] (0 where source[o] < 0); the backward scatter-adds the gradient back.
    private static Tensor<T> IndexMap<T>(string opName, Tensor<T> input, int[] outputShape, int[] source)
    {
        var contig = input.IsContiguous ? input : input.Contiguous();
        ReadOnlySpan<T> values = contig.AsSpan();
        var ops = MathHelper.GetNumericOperations<T>();
        T zero = ops.Zero;
        var result = new Tensor<T>(outputShape);
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        for (int o = 0; o < source.Length; o++) dst[o] = source[o] < 0 ? zero : values[source[o]];
        if (DifferentiableOps.IsRecording<T>())
            DifferentiableOps.RecordUnary(opName, result, input, IndexMapBackward<T>, new object[] { source });
        return result;
    }

    private static void IndexMapBackward<T>(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var source = (int[])savedState[0];
        if (BackwardFunctions<T>.CreatesGraph)
        {
            // The same scatter-add as a recorded sparse map, so the gradient stays connected to the upstream gradient.
            var to = new List<int>(source.Length);
            var from = new List<int>(source.Length);
            for (int o = 0; o < source.Length; o++)
                if (source[o] >= 0) { to.Add(source[o]); from.Add(o); }
            DifferentiableOps.AccumulateGrad(grads, inputs[0], BackwardFunctions<T>.SparseMap(gradOutput,
                (int[])inputs[0]._shape.Clone(), to.ToArray(), from.ToArray(), null), engine);
            return;
        }
        var ops = MathHelper.GetNumericOperations<T>();
        var g = (gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous()).AsSpan();
        var gx = new Tensor<T>((int[])inputs[0]._shape.Clone());
        using var dstLease = gx.LeaseWritable();
        var dst = dstLease.Span;
        for (int o = 0; o < source.Length; o++)
            if (source[o] >= 0) dst[source[o]] = ops.Add(dst[source[o]], g[o]);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], gx, engine);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorMsort<T>(Tensor<T> tensor)
    {
        if (GraphMode.IsActive && TryRecordCompiledOp("TensorMsort", new Tensor<T>?[] { tensor }, e => e.TensorMsort(tensor), out var compiledNode))
            return compiledNode;
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HostBoundary);
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (tensor.Rank == 0) return tensor;
        var ops = MathHelper.GetNumericOperations<T>();
        var contig = tensor.IsContiguous ? tensor : tensor.Contiguous();
        int totalLen = contig.Length;
        int extent = tensor._shape[0], inner = totalLen / Math.Max(1, extent);
        var source = new int[totalLen];
        double[] keys = totalLen == 0 ? Array.Empty<double>() : ArrayPool<double>.Shared.Rent(totalLen);
        int[] column = extent == 0 ? Array.Empty<int>() : ArrayPool<int>.Shared.Rent(extent);
        try
        {
            if (totalLen > 0)
            {
                ReadOnlySpan<T> span = contig.AsSpan();
                if (typeof(T) == typeof(float))
                {
                    ref float r = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
                    for (int i = 0; i < totalLen; i++) keys[i] = Unsafe.Add(ref r, i);
                }
                else if (typeof(T) == typeof(double))
                {
                    ref double r = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
                    for (int i = 0; i < totalLen; i++) keys[i] = Unsafe.Add(ref r, i);
                }
                else
                {
                    for (int i = 0; i < totalLen; i++) keys[i] = ops.ToDouble(span[i]);
                }
            }
            // NaN sorts last; break ties by original index to preserve stability.
            var cmp = Comparer<int>.Create((a, b) =>
            {
                double ka = keys[a], kb = keys[b];
                if (double.IsNaN(ka)) return double.IsNaN(kb) ? a.CompareTo(b) : 1;
                if (double.IsNaN(kb)) return -1;
                int c = ka.CompareTo(kb);
                return c != 0 ? c : a.CompareTo(b);
            });
            for (int c = 0; c < inner; c++)
            {
                for (int k = 0; k < extent; k++) column[k] = k * inner + c;
                Array.Sort(column, 0, extent, cmp);
                for (int k = 0; k < extent; k++) source[k * inner + c] = column[k];
            }
        }
        finally
        {
            if (column.Length > 0) ArrayPool<int>.Shared.Return(column);
            if (keys.Length > 0) ArrayPool<double>.Shared.Return(keys);
        }
        return IndexMap("TensorMsort", tensor, (int[])tensor._shape.Clone(), source);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorDiagflat<T>(Tensor<T> tensor, int offset = 0)
    {
        if (GraphMode.IsActive && TryRecordCompiledOp("TensorDiagflat", new Tensor<T>?[] { tensor }, e => e.TensorDiagflat(tensor, offset), out var compiledNode))
            return compiledNode;
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HostBoundary);
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        int n = tensor.Length, size = n + Math.Abs(offset);
        var source = new int[size * size];
        source.AsSpan().Fill(-1);
        for (int i = 0; i < n; i++)
        {
            int row = offset >= 0 ? i : i - offset, col = offset >= 0 ? i + offset : i;
            source[row * size + col] = i;
        }
        return IndexMap("TensorDiagflat", tensor, new[] { size, size }, source);
    }

    /// <inheritdoc/>
    public virtual Tensor<T> TensorDiagonalScatter<T>(Tensor<T> input, Tensor<T> src, int offset = 0, int dim1 = 0, int dim2 = 1)
    {
        if (GraphMode.IsActive && TryRecordCompiledOp("TensorDiagonalScatter", new Tensor<T>?[] { input, src }, e => e.TensorDiagonalScatter(input, src, offset, dim1, dim2), out var compiledNode))
            return compiledNode;
        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HostBoundary);
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (src == null) throw new ArgumentNullException(nameof(src));
        int d1 = NormalizeDim(dim1, input.Rank), d2 = NormalizeDim(dim2, input.Rank);
        if (d1 == d2) throw new ArgumentException("dim1 and dim2 must differ.");
        var shape = input._shape;
        int rank = shape.Length;
        Span<int> strides = rank <= 16 ? stackalloc int[rank] : new int[rank];
        for (int k = rank - 1, s = 1; k >= 0; s *= shape[k], k--) strides[k] = s;
        int diagonal = Math.Max(0, Math.Min(shape[d1] - Math.Max(0, -offset), shape[d2] - Math.Max(0, offset)));
        // torch.diagonal's layout: the other axes in order, then the diagonal.
        int otherRank = rank - 2;
        Span<int> others = otherRank <= 16 ? stackalloc int[otherRank] : new int[otherRank];
        int otherCount = 1, oi = 0;
        for (int k = 0; k < rank; k++)
            if (k != d1 && k != d2) { others[oi++] = k; otherCount *= shape[k]; }
        if (src.Length != otherCount * diagonal)
            throw new ArgumentException($"src has {src.Length} elements; the diagonal has {otherCount * diagonal}.", nameof(src));
        bool recording = DifferentiableOps.IsRecording<T>();
        int[] fromSrc = recording ? new int[input.Length] : ArrayPool<int>.Shared.Rent(input.Length);
        try
        {
            fromSrc.AsSpan(0, input.Length).Fill(-1);
            for (int o = 0; o < otherCount; o++)
            {
                int baseIndex = 0, rest = o;
                for (int j = otherRank - 1; j >= 0; j--) { baseIndex += rest % shape[others[j]] * strides[others[j]]; rest /= shape[others[j]]; }
                for (int t = 0; t < diagonal; t++)
                {
                    int i1 = t + Math.Max(0, -offset), i2 = t + Math.Max(0, offset);
                    fromSrc[baseIndex + i1 * strides[d1] + i2 * strides[d2]] = o * diagonal + t;
                }
            }
            ReadOnlySpan<T> inputValues = (input.IsContiguous ? input : input.Contiguous()).AsSpan();
            ReadOnlySpan<T> srcValues = (src.IsContiguous ? src : src.Contiguous()).AsSpan();
            var result = new Tensor<T>((int[])shape.Clone());
            using var dstLease = result.LeaseWritable();
            var dst = dstLease.Span;
            for (int i = 0; i < dst.Length; i++) dst[i] = fromSrc[i] < 0 ? inputValues[i] : srcValues[fromSrc[i]];
            if (recording)
                DifferentiableOps.RecordBinary("TensorDiagonalScatter", result, input, src, DiagonalScatterBackward<T>, new object[] { fromSrc });
            return result;
        }
        finally
        {
            if (!recording && fromSrc.Length > 0) ArrayPool<int>.Shared.Return(fromSrc);
        }
    }

    private static void DiagonalScatterBackward<T>(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var fromSrc = (int[])savedState[0];
        if (BackwardFunctions<T>.CreatesGraph)
        {
            // The same split of the upstream gradient (kept positions to the input, the diagonal to src) as recorded
            // sparse maps.
            var keepTo = new List<int>(fromSrc.Length);
            var srcTo = new List<int>();
            var srcFrom = new List<int>();
            for (int i = 0; i < fromSrc.Length; i++)
            {
                if (fromSrc[i] < 0) keepTo.Add(i);
                else { srcTo.Add(fromSrc[i]); srcFrom.Add(i); }
            }
            var kept = keepTo.ToArray();
            if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], BackwardFunctions<T>.SparseMap(gradOutput,
                (int[])inputs[0]._shape.Clone(), kept, kept, null), engine);
            if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], BackwardFunctions<T>.SparseMap(gradOutput,
                (int[])inputs[1]._shape.Clone(), srcTo.ToArray(), srcFrom.ToArray(), null), engine);
            return;
        }
        var g = (gradOutput.IsContiguous ? gradOutput : gradOutput.Contiguous()).AsSpan();
        var gInput = new Tensor<T>((int[])inputs[0]._shape.Clone());
        var gSrc = new Tensor<T>((int[])inputs[1]._shape.Clone());
        using var giLease = gInput.LeaseWritable();
        var gi = giLease.Span;
        using var gsLease = gSrc.LeaseWritable();
        var gs = gsLease.Span;
        for (int i = 0; i < fromSrc.Length; i++)
        {
            if (fromSrc[i] < 0) gi[i] = g[i];
            else gs[fromSrc[i]] = g[i];
        }
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], gInput, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], gSrc, engine);
    }

    /// <inheritdoc/>
    [HostValueFromMetadata]
    public virtual bool TensorIsFloatingPoint<T>(Tensor<T> tensor) => MathHelper.IsFloatingPoint<T>();

    /// <inheritdoc/>
    [HostValueFromMetadata]
    public virtual bool TensorIsSigned<T>(Tensor<T> tensor)
        => !(typeof(T) == typeof(byte) || typeof(T) == typeof(ushort) || typeof(T) == typeof(uint) || typeof(T) == typeof(ulong) || typeof(T) == typeof(bool));

    /// <inheritdoc/>
    [HostValueFromMetadata]
    public virtual bool TensorIsComplex<T>(Tensor<T> tensor)
        => typeof(T).IsGenericType && typeof(T).GetGenericTypeDefinition() == typeof(Complex<>);

    /// <inheritdoc/>
    public virtual bool TensorIsNonzero<T>(Tensor<T> tensor)
    {
        BeginHostScalarRead(tensor);
        if (tensor == null) throw new ArgumentNullException(nameof(tensor));
        if (tensor.Length != 1) throw new InvalidOperationException("TensorIsNonzero is defined only for a single-element tensor.");
        var ops = MathHelper.GetNumericOperations<T>();
        return !ops.Equals(tensor.GetFlat(0), ops.Zero);
    }

    /// <inheritdoc/>
    [HostValueFromMetadata]
    public virtual bool TensorIsSameSize<T>(Tensor<T> a, Tensor<T> b)
    {
        if (a == null) throw new ArgumentNullException(nameof(a));
        if (b == null) throw new ArgumentNullException(nameof(b));
        return a._shape.SequenceEqual(b._shape);
    }

    /// <inheritdoc/>
    public virtual int[] BroadcastShapes(params int[][] shapes)
    {
        if (shapes == null) throw new ArgumentNullException(nameof(shapes));
        int rank = 0;
        for (int i = 0; i < shapes.Length; i++)
            if (shapes[i].Length > rank) rank = shapes[i].Length;
        var result = new int[rank];
        result.AsSpan().Fill(1);
        for (int i = 0; i < shapes.Length; i++)
        {
            var shape = shapes[i];
            for (int k = 0; k < shape.Length; k++)
            {
                int r = rank - shape.Length + k, d = shape[k];
                if (d == 1) continue;
                if (result[r] != 1 && result[r] != d)
                    throw new ArgumentException($"Shapes cannot broadcast: {result[r]} vs {d} at dimension {r}.");
                result[r] = d;
            }
        }
        return result;
    }
}
