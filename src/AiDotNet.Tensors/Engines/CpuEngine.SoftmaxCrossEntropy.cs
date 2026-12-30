using System;
using System.Buffers;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    /// <inheritdoc/>
    /// <remarks>On the host, float32 runs as ONE recorded op: a forward pass over the logits that keeps each row's
    /// softmax, and a backward that writes (rowMass * softmax - target) * g / count straight into the logits' gradient.
    /// The composed primitives (log-softmax, multiply, four reductions, abs, sign, clamp, divide, negate) cost a
    /// classifier ~270 us of every training step on the parity MLP, more than PyTorch's whole loss. Other element types,
    /// engines and device-resident inputs run the composed primitives.</remarks>
    public virtual Tensor<T> TensorSoftmaxCrossEntropy<T>(Tensor<T> logits, Tensor<T> target)
    {
        ValidateSoftmaxCrossEntropy(logits, target);
        if (typeof(T) != typeof(float) || IsDeviceEngine || logits.Length == 0
            || IsDeviceResident(logits) || IsDeviceResident(target))
            return SoftmaxCrossEntropyDecomposed(logits, target);

        var z = (Tensor<float>)(object)logits;
        var t = (Tensor<float>)(object)target;
        int cols = z._shape[z.Rank - 1];
        int rows = z.Length / cols;

        if (GraphMode.IsActive)
        {
            if (GraphMode.Current is not { } scope || !scope.BindEngine(this))
                return SoftmaxCrossEntropyDecomposed(logits, target);
            var state = new SoftmaxCrossEntropyState(rows, cols);
            var inputs = new[] { z.IsContiguous ? z : z.Contiguous(), t.IsContiguous ? t : t.Contiguous() };
            return (Tensor<T>)(object)scope.RecordVariadic(LazyNodeType.Custom, "SoftmaxCrossEntropy", inputs,
                Array.Empty<int>(),
                (eng, output) =>
                {
                    float loss = SoftmaxCrossEntropyForwardFloat(inputs[0], inputs[1], rows, cols, state);
                    if (output.IsContiguous && output._gpuBuffer is null && !output.HasPendingGpuData
                        && output.GetCpuBackingForContiguousWrite(out int oOff) is { } oArr)
                    {
                        oArr[oOff] = loss;
                        output.IncrementVersion();
                    }
                    else
                    {
                        DirectGpuTensorEngine.CopyResultInto(eng, new Tensor<float>(new[] { loss }, Array.Empty<int>()), output);
                    }
                },
                SoftmaxCrossEntropyBackwardFloat, new object[] { state });
        }

        var zc = z.IsContiguous ? z : z.Contiguous();
        var tc = t.IsContiguous ? t : t.Contiguous();
        if (!DifferentiableOps.IsRecording<T>())
        {
            return (Tensor<T>)(object)new Tensor<float>(
                new[] { SoftmaxCrossEntropyInferenceFloat(zc, tc, rows, cols) },
                Array.Empty<int>());
        }

        // Keep saved state unpooled so persistent GradientTape replays always see the original forward state.
        var eagerState = new SoftmaxCrossEntropyState(rows, cols);
        var result = new Tensor<float>(new[] { SoftmaxCrossEntropyForwardFloat(zc, tc, rows, cols, eagerState) },
            Array.Empty<int>());
        var resultT = (Tensor<T>)(object)result;
        DifferentiableOps.RecordIfActive("SoftmaxCrossEntropy", resultT, new[] { logits, target },
            (BackwardFunction<T>)(object)(BackwardFunction<float>)SoftmaxCrossEntropyBackwardFloat,
            new object[] { eagerState });
        return resultT;
    }

    private static bool IsDeviceResident<T>(Tensor<T> tensor) => tensor.HasPendingGpuData || tensor.TryGetGpuBuffer() is not null;

    private protected static void ValidateSoftmaxCrossEntropy<T>(Tensor<T> logits, Tensor<T> target)
    {
        if (logits is null) throw new ArgumentNullException(nameof(logits));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (logits.Rank < 2)
            throw new ArgumentException($"Softmax cross-entropy expects logits of rank 2 or more; got rank {logits.Rank}.", nameof(logits));
        if (!logits._shape.SequenceEqual(target._shape))
            throw new ArgumentException(
                $"target shape [{string.Join(", ", target._shape)}] must equal logits shape [{string.Join(", ", logits._shape)}].",
                nameof(target));
    }

    /// <summary>
    /// The objective as recorded primitives -- log-softmax, the target-weighted sum, and a detached supervised-row
    /// count -- so every engine and element type differentiates it with the ops it already has.
    /// </summary>
    private Tensor<T> SoftmaxCrossEntropyDecomposed<T>(Tensor<T> logits, Tensor<T> target)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int classAxis = logits.Rank - 1;
        var batchAxes = new int[classAxis];
        for (int i = 0; i < classAxis; i++) batchAxes[i] = i;
        var logSoftmax = TensorLogSoftmax(logits, classAxis);
        var perSample = ReduceSum(TensorMultiply(target, logSoftmax), new[] { classAxis }, keepDims: false);
        var total = ReduceSum(perSample, batchAxes, keepDims: false);
        // A row with target mass is supervised; the count depends only on the target, so it is detached.
        var supervised = ReduceSum(TensorSign(ReduceSum(TensorAbs(target), new[] { classAxis }, keepDims: false)),
            batchAxes, keepDims: false);
        var safeCount = StopGradient(TensorClampMin(supervised, numOps.One));
        return TensorNegate(TensorDivide(total, safeCount));
    }

    /// <summary>What the fused forward leaves for its backward: each row's softmax, log-sum-exp and target mass, and
    /// the supervised-row count the loss was divided by. A compiled step reuses one instance on every replay.</summary>
    internal sealed class SoftmaxCrossEntropyState : ISignatureScratch
    {
        private readonly bool _pooled;
        private readonly int _signatureLength;
        private bool _released;

        // Every forward rewrites all of it from the logits and the target, which are the node's inputs, before the
        // backward reads any of it. So a closure-objective signature compares only the size.
        int ISignatureScratch.SignatureLength => _signatureLength;

        public SoftmaxCrossEntropyState(int rows, int cols, bool pooled = false)
        {
            _pooled = pooled;
            _signatureLength = rows * cols;
            if (pooled)
            {
                var pool = ArrayPool<float>.Shared;
                Probabilities = pool.Rent(Math.Max(1, rows * cols));
                LogSumExp = pool.Rent(Math.Max(1, rows));
                RowMass = pool.Rent(Math.Max(1, rows));
                RowLoss = pool.Rent(Math.Max(1, rows));
                RowAbsMass = pool.Rent(Math.Max(1, rows));
            }
            else
            {
                Probabilities = new float[rows * cols];
                LogSumExp = new float[rows];
                RowMass = new float[rows];
                RowLoss = new float[rows];
                RowAbsMass = new float[rows];
            }
        }

        public float[] Probabilities { get; }
        public float[] LogSumExp { get; }
        public float[] RowMass { get; }
        public float[] RowLoss { get; }
        public float[] RowAbsMass { get; }
        public float Count { get; set; }

        public void ReleasePooled()
        {
            if (!_pooled || _released) return;
            _released = true;
            var pool = ArrayPool<float>.Shared;
            pool.Return(Probabilities);
            pool.Return(LogSumExp);
            pool.Return(RowMass);
            pool.Return(RowLoss);
            pool.Return(RowAbsMass);
        }
    }

    /// <summary>
    /// loss = -(sum over rows of sum_j t_j * (z_j - lse)) / max(1, supervised rows), where a row is supervised when its
    /// target has any absolute mass -- the composed objective's value. A NaN target mass makes the count NaN, as the
    /// composed sign(sum|t|) does. Rows are independent and the total is summed in row order, so the result does not
    /// depend on the thread count.
    /// </summary>
    internal static float SoftmaxCrossEntropyForwardFloat(
        Tensor<float> logits, Tensor<float> target, int rows, int cols, SoftmaxCrossEntropyState state)
    {
        var z = ReadableBacking(logits, out int zOff);
        var t = ReadableBacking(target, out int tOff);
        CpuParallelSettings.ParallelForOrSerial(0, rows, 4L * rows * cols,
            r => SoftmaxCrossEntropyForwardRow(z, zOff + r * cols, t, tOff + r * cols, cols, state, r),
            deterministicSafe: true);
        double total = 0, count = 0;
        for (int r = 0; r < rows; r++)
        {
            total += state.RowLoss[r];
            float abs = state.RowAbsMass[r];
            count += float.IsNaN(abs) ? double.NaN : abs > 0f ? 1 : 0;
        }
        state.Count = double.IsNaN(count) ? float.NaN : (float)Math.Max(1, count);
        return (float)(-total / state.Count);
    }

    private static float SoftmaxCrossEntropyInferenceFloat(Tensor<float> logits, Tensor<float> target, int rows, int cols)
    {
        var z = ReadableBacking(logits, out int zOff);
        var t = ReadableBacking(target, out int tOff);
        var pool = ArrayPool<float>.Shared;
        var rowLosses = pool.Rent(rows);
        var rowAbsMasses = pool.Rent(rows);
        try
        {
            CpuParallelSettings.ParallelForOrSerial(0, rows, 4L * rows * cols, r =>
            {
                int zo = zOff + r * cols, to = tOff + r * cols;
                int w = System.Numerics.Vector<float>.Count, c = 0;
                float max = float.NegativeInfinity;
                if (cols >= w)
                {
                    var vmax = new System.Numerics.Vector<float>(z, zo);
                    for (c = w; c + w <= cols; c += w) vmax = System.Numerics.Vector.Max(vmax, new System.Numerics.Vector<float>(z, zo + c));
                    for (int l = 0; l < w; l++) max = Math.Max(max, vmax[l]);
                }
                for (; c < cols; c++) max = Math.Max(max, z[zo + c]);

                var p = pool.Rent(cols);
                try
                {
                    c = 0;
                    if (cols >= w)
                    {
                        var vMax = new System.Numerics.Vector<float>(max);
                        for (; c + w <= cols; c += w)
                            (new System.Numerics.Vector<float>(z, zo + c) - vMax).CopyTo(p, c);
                    }
                    for (; c < cols; c++) p[c] = z[zo + c] - max;
                    var pSpan = new Span<float>(p, 0, cols);
                    Simd.SimdKernels.Exp(pSpan, pSpan);
                    float sum = 0f;
                    c = 0;
                    if (cols >= w)
                    {
                        var acc = System.Numerics.Vector<float>.Zero;
                        for (; c + w <= cols; c += w) acc += new System.Numerics.Vector<float>(p, c);
                        sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<float>.One);
                    }
                    for (; c < cols; c++) sum += p[c];
                    float lse = max + (float)Math.Log(sum);

                    float rowLoss = 0f, absMass = 0f;
                    c = 0;
                    if (cols >= w)
                    {
                        var vLse = new System.Numerics.Vector<float>(lse);
                        var vLoss = System.Numerics.Vector<float>.Zero;
                        var vAbs = System.Numerics.Vector<float>.Zero;
                        for (; c + w <= cols; c += w)
                        {
                            var vt = new System.Numerics.Vector<float>(t, to + c);
                            vLoss += vt * (new System.Numerics.Vector<float>(z, zo + c) - vLse);
                            vAbs += System.Numerics.Vector.Abs(vt);
                        }
                        rowLoss = System.Numerics.Vector.Dot(vLoss, System.Numerics.Vector<float>.One);
                        absMass = System.Numerics.Vector.Dot(vAbs, System.Numerics.Vector<float>.One);
                    }
                    for (; c < cols; c++)
                    {
                        float tv = t[to + c];
                        rowLoss += tv * (z[zo + c] - lse);
                        absMass += Math.Abs(tv);
                    }
                    rowLosses[r] = rowLoss;
                    rowAbsMasses[r] = absMass;
                }
                finally
                {
                    pool.Return(p);
                }
            }, deterministicSafe: true);

            double total = 0, count = 0;
            for (int r = 0; r < rows; r++)
            {
                total += rowLosses[r];
                float abs = rowAbsMasses[r];
                count += float.IsNaN(abs) ? double.NaN : abs > 0f ? 1 : 0;
            }
            float denom = double.IsNaN(count) ? float.NaN : (float)Math.Max(1, count);
            return (float)(-total / denom);
        }
        finally
        {
            pool.Return(rowLosses);
            pool.Return(rowAbsMasses);
        }
    }

    private static void SoftmaxCrossEntropyForwardRow(
        float[] z, int zo, float[] t, int to, int cols, SoftmaxCrossEntropyState state, int r)
    {
        int w = System.Numerics.Vector<float>.Count, c = 0;
        float max = float.NegativeInfinity;
        if (cols >= w)
        {
            var vmax = new System.Numerics.Vector<float>(z, zo);
            for (c = w; c + w <= cols; c += w) vmax = System.Numerics.Vector.Max(vmax, new System.Numerics.Vector<float>(z, zo + c));
            for (int l = 0; l < w; l++) max = Math.Max(max, vmax[l]);
        }
        for (; c < cols; c++) max = Math.Max(max, z[zo + c]);

        // exp(z - max) goes straight into this row's softmax slot; normalized below, the backward reads it back, so
        // each logit is exponentiated once per step. Fused AVX2+FMA pass combines (z - max), FastExp256, and sum
        // in one memory sweep over the row.
        var p = state.Probabilities;
        int po = r * cols;
        float sum = 0f;
        c = 0;
#if NET8_0_OR_GREATER
        if (System.Runtime.Intrinsics.X86.Avx2.IsSupported && System.Runtime.Intrinsics.X86.Fma.IsSupported && cols >= System.Runtime.Intrinsics.Vector256<float>.Count)
        {
            int simdWidth = System.Runtime.Intrinsics.Vector256<float>.Count;
            var vMax256 = System.Runtime.Intrinsics.Vector256.Create(max);
            var vSum256 = System.Runtime.Intrinsics.Vector256<float>.Zero;
            for (; c + simdWidth <= cols; c += simdWidth)
            {
                var ev = Simd.SimdKernels.FastExp256(System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref z[zo + c]) - vMax256);
                System.Runtime.Intrinsics.Vector256.StoreUnsafe(ev, ref p[po + c]);
                vSum256 += ev;
            }
            sum = System.Runtime.Intrinsics.Vector256.Sum(vSum256);
            for (; c < cols; c++)
            {
                float ev = MathF.Exp(z[zo + c] - max);
                p[po + c] = ev;
                sum += ev;
            }
        }
        else
#endif
        {
            if (cols >= w)
            {
                var vMax = new System.Numerics.Vector<float>(max);
                for (; c + w <= cols; c += w)
                    (new System.Numerics.Vector<float>(z, zo + c) - vMax).CopyTo(p, po + c);
            }
            for (; c < cols; c++) p[po + c] = z[zo + c] - max;
            var pSpan = new Span<float>(p, po, cols);
            Simd.SimdKernels.Exp(pSpan, pSpan);
            c = 0;
            if (cols >= w)
            {
                var acc = System.Numerics.Vector<float>.Zero;
                for (; c + w <= cols; c += w) acc += new System.Numerics.Vector<float>(p, po + c);
                sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<float>.One);
            }
            for (; c < cols; c++) sum += p[po + c];
        }
        float lse = max + (float)Math.Log(sum);
        float inv = 1f / sum;
        c = 0;
        if (cols >= w)
        {
            var vInv = new System.Numerics.Vector<float>(inv);
            for (; c + w <= cols; c += w)
                (new System.Numerics.Vector<float>(p, po + c) * vInv).CopyTo(p, po + c);
        }
        for (; c < cols; c++) p[po + c] *= inv;

        float rowLoss = 0f, mass = 0f, absMass = 0f;
        c = 0;
        if (cols >= w)
        {
            var vLse = new System.Numerics.Vector<float>(lse);
            var vLoss = System.Numerics.Vector<float>.Zero;
            var vMass = System.Numerics.Vector<float>.Zero;
            var vAbs = System.Numerics.Vector<float>.Zero;
            for (; c + w <= cols; c += w)
            {
                var vt = new System.Numerics.Vector<float>(t, to + c);
                vLoss += vt * (new System.Numerics.Vector<float>(z, zo + c) - vLse);
                vMass += vt;
                vAbs += System.Numerics.Vector.Abs(vt);
            }
            rowLoss = System.Numerics.Vector.Dot(vLoss, System.Numerics.Vector<float>.One);
            mass = System.Numerics.Vector.Dot(vMass, System.Numerics.Vector<float>.One);
            absMass = System.Numerics.Vector.Dot(vAbs, System.Numerics.Vector<float>.One);
        }
        for (; c < cols; c++)
        {
            float tv = t[to + c];
            rowLoss += tv * (z[zo + c] - lse);
            mass += tv;
            absMass += Math.Abs(tv);
        }
        state.LogSumExp[r] = lse;
        state.RowMass[r] = mass;
        state.RowLoss[r] = rowLoss;
        state.RowAbsMass[r] = absMass;
    }

    /// <summary>
    /// dL/dz_j = (g / count) * (rowMass * softmax_j - t_j); dL/dt_j = -(g / count) * (z_j - lse), the count being detached.
    /// The logits' gradient is written straight into its accumulator when there is one.
    /// </summary>
    private static void SoftmaxCrossEntropyBackwardFloat(
        Tensor<float> gradOutput, Tensor<float>[] inputs, Tensor<float> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<float>, Tensor<float>> grads)
    {
        var state = (SoftmaxCrossEntropyState)savedState[0];
        try
        {
            Tensor<float> logits = inputs[0], target = inputs[1];
            bool needZ = DifferentiableOps.IsGradientRequired(logits);
            bool needT = DifferentiableOps.IsGradientRequired(target);
            if (!needZ && !needT) return;

            var g = ReadableBacking(gradOutput, out int gOff);
            float scale = g[gOff] / state.Count;
            var z = ReadableBacking(logits, out int zOff);
            var t = ReadableBacking(target, out int tOff);
            var p = state.Probabilities;
            int cols = logits._shape[logits.Rank - 1];
            int rows = logits.Length / cols;
            bool distinct = !ReferenceEquals(logits, target);
            var dZ = GradTarget(needZ, logits, grads, engine, distinct, uninitialized: true);
            var dT = GradTarget(needT, target, grads, engine, distinct, uninitialized: true);
            if (distinct && dZ.Array is not null && Overlap(dZ, dT))
                dZ = GradTarget(needZ, logits, grads, engine, distinct: false, uninitialized: true);

            int vecW = System.Numerics.Vector<float>.Count;
            var vScale = new System.Numerics.Vector<float>(scale);
            var vNegScale = new System.Numerics.Vector<float>(-scale);
            CpuParallelSettings.ParallelForOrSerial(0, rows, 2L * rows * cols, r =>
            {
                int zo = zOff + r * cols, to = tOff + r * cols, po = r * cols;
                if (dZ.Array is { } dz)
                {
                    float rowScale = scale * state.RowMass[r];
                    var vRowScale = new System.Numerics.Vector<float>(rowScale);
                    int o = dZ.Offset + r * cols;
                    int c = 0;
                    if (dZ.Overwrite)
                    {
                        for (; c + vecW <= cols; c += vecW)
                            (vRowScale * new System.Numerics.Vector<float>(p, po + c) - vScale * new System.Numerics.Vector<float>(t, to + c)).CopyTo(dz, o + c);
                        for (; c < cols; c++)
                            dz[o + c] = rowScale * p[po + c] - scale * t[to + c];
                    }
                    else
                    {
                        for (; c + vecW <= cols; c += vecW)
                            (new System.Numerics.Vector<float>(dz, o + c) + vRowScale * new System.Numerics.Vector<float>(p, po + c) - vScale * new System.Numerics.Vector<float>(t, to + c)).CopyTo(dz, o + c);
                        for (; c < cols; c++)
                            dz[o + c] += rowScale * p[po + c] - scale * t[to + c];
                    }
                }
                if (dT.Array is { } dt)
                {
                    float lse = state.LogSumExp[r];
                    var vLse = new System.Numerics.Vector<float>(lse);
                    int o = dT.Offset + r * cols;
                    int c = 0;
                    if (dT.Overwrite)
                    {
                        for (; c + vecW <= cols; c += vecW)
                            (vNegScale * (new System.Numerics.Vector<float>(z, zo + c) - vLse)).CopyTo(dt, o + c);
                        for (; c < cols; c++)
                            dt[o + c] = -scale * (z[zo + c] - lse);
                    }
                    else
                    {
                        for (; c + vecW <= cols; c += vecW)
                            (new System.Numerics.Vector<float>(dt, o + c) + vNegScale * (new System.Numerics.Vector<float>(z, zo + c) - vLse)).CopyTo(dt, o + c);
                        for (; c < cols; c++)
                            dt[o + c] += -scale * (z[zo + c] - lse);
                    }
                }
            }, deterministicSafe: true);

            dZ.Commit(grads, logits, engine);
            dT.Commit(grads, target, engine);
        }
        finally
        {
            state.ReleasePooled();
        }
    }
}
