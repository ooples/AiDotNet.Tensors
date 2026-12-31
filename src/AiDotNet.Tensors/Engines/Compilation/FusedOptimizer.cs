using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;
using AiDotNet.Tensors.Engines.Simd;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif

namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>
/// Production-quality fused optimizer with AVX2/FMA vectorized update kernels.
///
/// Each optimizer update is a single SIMD pass over parameter + gradient arrays.
/// Supported: SGD, SGD+Momentum, Adam, AdamW, Adagrad, RMSprop, Lion.
///
/// All kernels use 4x unrolled AVX2 FMA for maximum throughput (256 bits = 8 floats/cycle).
/// Scalar fallback for non-AVX hardware and net471.
/// </summary>
internal static partial class FusedOptimizer
{
    // ── Element-parallel dispatch (foundation-scale optimizer step) ───────────
    // The per-tensor update kernels below are single SIMD passes over param/grad/
    // m/v. For foundation-scale models the optimizer state is several GB and COLD
    // each step (evicted from cache by the forward+backward), so a single-thread
    // pass is memory-latency-bound and dominates the training step (measured ~48%
    // of a 385M-param step). Splitting the element range across the pool issues
    // many concurrent loads — latency hiding + more of the machine's memory
    // bandwidth — a 2-4x win on large tensors. Each worker owns a DISJOINT
    // [start,end) slice and chunk boundaries are multiples of the SIMD width, so
    // the AVX region [0,length&~(w-1)) tiles exactly across full-width chunks and
    // the scalar tail stays in the last chunk: the result is BIT-IDENTICAL to the
    // serial loop (no cross-chunk state; bias corrections are step-global). Small
    // tensors (biases, norms) run inline on the caller thread with NO closure
    // allocation. Kill switch: AIDOTNET_FUSED_OPT_PARALLEL=0.
    /// <summary>
    /// Elements per SIMD register for <see cref="float"/> kernels: Vector256&lt;float&gt; holds
    /// 8 lanes. Chunk boundaries are aligned to this so every non-final chunk's AVX region
    /// tiles exactly and the scalar tail stays in the last chunk, keeping the parallel result
    /// BIT-IDENTICAL to the serial loop.
    /// </summary>
    private const int FloatSimdWidth = 8;

    /// <summary>Elements per SIMD register for <see cref="double"/> kernels: Vector256&lt;double&gt; holds 4 lanes.</summary>
    private const int DoubleSimdWidth = 4;

    /// <summary>
    /// Minimum element count per worker before parallel dispatch pays for itself. Below this
    /// the tensor runs inline on the caller thread with no closure allocation. Overridable via
    /// AIDOTNET_FUSED_OPT_PARALLEL_MIN.
    /// </summary>
    /// <remarks>2^15: AdamW is bound by its per-element divide and square root, not memory -- a 401K-element
    /// dense weight measured 352 us serial and 40 us over 12 pool chunks of >= 32K elements (~25 us of work each,
    /// several times the pool dispatch). The previous 2^18 floor left any tensor under 512K elements serial.</remarks>
    private const int DefaultParallelThreshold = 1 << 15; // 32768 elements

    // CompiledTrainingOptions.FusedOptimizerParallelMinElements (default DefaultParallelThreshold) and
    // FusedOptimizerParallel; the deprecated AIDOTNET_FUSED_OPT_PARALLEL_MIN / AIDOTNET_FUSED_OPT_PARALLEL before they are set.
    internal static int ParallelThreshold => CompiledTrainingOptions.FusedOptimizerParallelMinElements;
    internal static int ParallelMaxDop =>
        CompiledTrainingOptions.FusedOptimizerParallel ? System.Environment.ProcessorCount : 1;

    /// <summary>
    /// Number of disjoint SIMD-width-aligned chunks to split [0,length) into, or 1
    /// to run inline. Keeps each chunk &gt;= <see cref="ParallelThreshold"/> so tiny
    /// partitions never pay dispatch overhead for no bandwidth gain.
    /// </summary>
    [MethodImpl(HotInline)]
    private static int ChunkPlan(int length, int simdWidth, out int chunk)
    {
        chunk = length;
        if (ParallelMaxDop <= 1 || length < ParallelThreshold) return 1;
        int workers = System.Math.Min(ParallelMaxDop, length / ParallelThreshold);
        if (workers <= 1) return 1;
        int mask = simdWidth - 1;
        chunk = ((length + workers - 1) / workers + mask) & ~mask;
        return (length + chunk - 1) / chunk;
    }

    /// <summary>
    /// Returns <c>false</c> as soon as any element is NaN or infinite. Used to gate a fused
    /// optimizer step on the gradients being usable BEFORE any parameter is written.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Every update kernel below reads <c>grad</c> and writes <c>param</c> in a single pass, so a
    /// non-finite gradient is not merely a bad step -- it is written into the weights and every
    /// later step inherits it. The damage is permanent and silent: the loss reports NaN from then
    /// on, with nothing to indicate which step poisoned it.
    /// </para>
    /// <para>
    /// PyTorch handles this with <c>torch.amp.GradScaler</c>, which inspects the gradients for inf
    /// and NaN each iteration and SKIPS the optimizer step when it finds any, leaving the
    /// parameters untouched so training can continue from the last good state. The skip is free
    /// there because backward and the update are separate phases. Fusing them removes that natural
    /// checkpoint, so the check has to be reinstated explicitly -- which is what this provides.
    /// </para>
    /// <para>
    /// The test is <c>x - x == 0</c>: finite values give exactly zero, NaN gives NaN (which fails
    /// every comparison) and both infinities give NaN as well. That catches all three cases in one
    /// vector op, without the mask-and-compare an <c>Abs(x) &lt;= MaxValue</c> formulation needs.
    /// Cost is one streaming pass over the gradients with an early exit, against a backward pass
    /// that is orders of magnitude more expensive.
    /// </para>
    /// </remarks>
    [MethodImpl(HotInline)]
    internal static unsafe bool AllFiniteSimd(float* values, int length)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && length >= 8)
        {
            for (; i <= length - 8; i += 8)
            {
                var v = Avx.LoadVector256(values + i);
                var diff = Avx.Subtract(v, v);
                // OrderedNonSignaling equality: NaN operands compare false, so a zero mask bit
                // marks a non-finite lane.
                var cmp = Avx.Compare(diff, Vector256<float>.Zero, FloatComparisonMode.OrderedEqualNonSignaling);
                if (Avx.MoveMask(cmp) != 0xFF) return false;
            }
        }
#endif
        for (; i < length; i++)
        {
            float x = values[i];
            if (float.IsNaN(x) || float.IsInfinity(x)) return false;
        }

        return true;
    }

    /// <summary>
    /// <see cref="AllFiniteSimd(float*, int)"/> split over the persistent pool for a large gradient, with the same
    /// element-parallel chunking (<see cref="ChunkPlan"/>) as the update kernels. A boolean, so the answer cannot
    /// depend on the split; a chunk that finds a non-finite value lets the others skip their scan.
    /// </summary>
    [MethodImpl(Hot)]
    internal static unsafe bool AllFiniteParallel(float* values, int length)
    {
        int nChunks = ChunkPlan(length, FloatSimdWidth, out int chunk);
        if (nChunks <= 1) return AllFiniteSimd(values, length);
        nint pv = (nint)values;
        var nonFinite = new int[1];
        AiDotNet.Tensors.Helpers.PersistentParallelExecutor.Instance.Execute(nChunks, c =>
        {
            if (System.Threading.Volatile.Read(ref nonFinite[0]) != 0) return;
            int s = c * chunk;
            int e = s + chunk; if (e > length) e = length;
            if (s < e && !AllFiniteSimd((float*)pv + s, e - s))
                System.Threading.Volatile.Write(ref nonFinite[0], 1);
        });
        return nonFinite[0] == 0;
    }

    /// <summary>
    /// Double-precision counterpart to <see cref="AllFiniteSimd(float*, int)"/>.
    /// </summary>
    [MethodImpl(HotInline)]
    internal static unsafe bool AllFiniteSimd(double* values, int length)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && length >= 4)
        {
            for (; i <= length - 4; i += 4)
            {
                var v = Avx.LoadVector256(values + i);
                var diff = Avx.Subtract(v, v);
                var cmp = Avx.Compare(diff, Vector256<double>.Zero, FloatComparisonMode.OrderedEqualNonSignaling);
                if (Avx.MoveMask(cmp) != 0xF) return false;
            }
        }
#endif
        for (; i < length; i++)
        {
            double x = values[i];
            if (double.IsNaN(x) || double.IsInfinity(x)) return false;
        }

        return true;
    }

    /// <summary>AVX2 SGD: param -= lr * grad</summary>
    [MethodImpl(Hot)]
    internal static unsafe void SgdUpdateSimd(float* param, float* grad, int length, float lr)
    {
        int nChunks = ChunkPlan(length, FloatSimdWidth, out int chunk);
        if (nChunks <= 1)
        {
            SgdUpdateRangeF(param, grad, 0, length, lr);
            return;
        }
        SgdUpdateSimdParallel(param, grad, length, lr, nChunks, chunk);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static unsafe void SgdUpdateSimdParallel(float* param, float* grad, int length, float lr, int nChunks, int chunk)
    {
        nint pP = (nint)param, pG = (nint)grad;
        AiDotNet.Tensors.Helpers.PersistentParallelExecutor.Instance.Execute(nChunks, c =>
        {
            int s = c * chunk;
            int e = s + chunk; if (e > length) e = length;
            unsafe
            {
                SgdUpdateRangeF((float*)pP, (float*)pG, s, e, lr);
            }
        });
    }

    [MethodImpl(Hot)]
    private static unsafe void SgdUpdateRangeF(float* param, float* grad, int start, int end, float lr)
    {
        int i = start;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && end - start >= 32)
        {
            var vLr = Vector256.Create(-lr);
            int simdLen = start + ((end - start) & ~31);
            for (; i < simdLen; i += 32)
            {
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, Avx.LoadVector256(grad + i), Avx.LoadVector256(param + i)));
                Avx.Store(param + i + 8, Fma.MultiplyAdd(vLr, Avx.LoadVector256(grad + i + 8), Avx.LoadVector256(param + i + 8)));
                Avx.Store(param + i + 16, Fma.MultiplyAdd(vLr, Avx.LoadVector256(grad + i + 16), Avx.LoadVector256(param + i + 16)));
                Avx.Store(param + i + 24, Fma.MultiplyAdd(vLr, Avx.LoadVector256(grad + i + 24), Avx.LoadVector256(param + i + 24)));
            }
        }
        if (Fma.IsSupported && end - i >= 8)
        {
            var vLr = Vector256.Create(-lr);
            int simdLen = i + ((end - i) & ~7);
            for (; i < simdLen; i += 8)
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, Avx.LoadVector256(grad + i), Avx.LoadVector256(param + i)));
        }
#endif
        for (; i < end; i++)
            param[i] -= lr * grad[i];
    }

    /// <summary>AVX2 SGD+Momentum: v = mu*v + grad; param -= lr*v</summary>
    [MethodImpl(Hot)]
    internal static unsafe void SgdMomentumUpdateSimd(
        float* param, float* grad, float* velocity, int length,
        float lr, float momentum, bool nesterov, float weightDecay = 0f)
    {
        int nChunks = ChunkPlan(length, FloatSimdWidth, out int chunk);
        if (nChunks <= 1)
        {
            SgdMomentumUpdateRangeF(param, grad, velocity, 0, length, lr, momentum, nesterov, weightDecay);
            return;
        }
        SgdMomentumUpdateSimdParallel(param, grad, velocity, length, lr, momentum, nesterov, weightDecay, nChunks, chunk);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static unsafe void SgdMomentumUpdateSimdParallel(
        float* param, float* grad, float* velocity, int length,
        float lr, float momentum, bool nesterov, float weightDecay, int nChunks, int chunk)
    {
        nint pP = (nint)param, pG = (nint)grad, pV = (nint)velocity;
        AiDotNet.Tensors.Helpers.PersistentParallelExecutor.Instance.Execute(nChunks, c =>
        {
            int s = c * chunk;
            int e = s + chunk; if (e > length) e = length;
            unsafe
            {
                SgdMomentumUpdateRangeF((float*)pP, (float*)pG, (float*)pV, s, e, lr, momentum, nesterov, weightDecay);
            }
        });
    }

    [MethodImpl(Hot)]
    private static unsafe void SgdMomentumUpdateRangeF(
        float* param, float* grad, float* velocity, int start, int end,
        float lr, float momentum, bool nesterov, float weightDecay)
    {
        int i = start;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && end - start >= 8)
        {
            var vMu = Vector256.Create(momentum);
            var vLr = Vector256.Create(-lr);
            int simdLen = start + ((end - start) & ~7);
            if (weightDecay == 0f)
            {
                for (; i < simdLen; i += 8)
                {
                    var g = Avx.LoadVector256(grad + i);
                    var v = Fma.MultiplyAdd(vMu, Avx.LoadVector256(velocity + i), g);
                    Avx.Store(velocity + i, v);
                    if (nesterov)
                        v = Fma.MultiplyAdd(vMu, v, g);
                    Avx.Store(param + i, Fma.MultiplyAdd(vLr, v, Avx.LoadVector256(param + i)));
                }
            }
            else
            {
                var vWd = Vector256.Create(weightDecay);
                for (; i < simdLen; i += 8)
                {
                    var p = Avx.LoadVector256(param + i);
                    var g = Fma.MultiplyAdd(vWd, p, Avx.LoadVector256(grad + i));
                    var v = Fma.MultiplyAdd(vMu, Avx.LoadVector256(velocity + i), g);
                    Avx.Store(velocity + i, v);
                    if (nesterov)
                        v = Fma.MultiplyAdd(vMu, v, g);
                    Avx.Store(param + i, Fma.MultiplyAdd(vLr, v, p));
                }
            }
        }
#endif
        if (weightDecay == 0f)
        {
            for (; i < end; i++)
            {
                velocity[i] = momentum * velocity[i] + grad[i];
                float update = nesterov ? grad[i] + momentum * velocity[i] : velocity[i];
                param[i] -= lr * update;
            }
        }
        else
        {
            for (; i < end; i++)
            {
                float g = grad[i] + weightDecay * param[i];
                velocity[i] = momentum * velocity[i] + g;
                float update = nesterov ? g + momentum * velocity[i] : velocity[i];
                param[i] -= lr * update;
            }
        }
    }

    /// <summary>
    /// Momentum whose velocity carries the learning rate: v = momentum*v + lr*g; p -= v. Equal to the classical form
    /// (v = momentum*v + g; p -= lr*v) only at a constant rate: under a schedule the classical form re-scales the whole
    /// accumulated history by the current rate, this one keeps each gradient at the rate it arrived with (AiDotNet's
    /// MomentumOptimizer).
    /// </summary>
    [MethodImpl(HotInline)]
    internal static unsafe void SgdMomentumLearningRateVelocityUpdateSimd(
        float* param, float* grad, float* velocity, int length, float lr, float momentum)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vMu = Vector256.Create(momentum);
            var vLr = Vector256.Create(lr);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var v = Fma.MultiplyAdd(vMu, Avx.LoadVector256(velocity + i), Avx.Multiply(vLr, Avx.LoadVector256(grad + i)));
                Avx.Store(velocity + i, v);
                Avx.Store(param + i, Avx.Subtract(Avx.LoadVector256(param + i), v));
            }
        }
#endif
        for (; i < length; i++)
        {
            velocity[i] = momentum * velocity[i] + lr * grad[i];
            param[i] -= velocity[i];
        }
    }

    /// <summary>AVX2 Adam: m = b1*m + (1-b1)*g; v = b2*v + (1-b2)*g^2; p -= lr*mhat/(sqrt(vhat)+eps)</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void AdamUpdateSimd(
        float* param, float* grad, float* m, float* v, int length,
        float lr, float beta1, float beta2, float eps, int step)
    {
        // Thin wrapper — hoist the step-global bias-correction MathF.Pow (see the
        // double AdamUpdateSimd wrapper) so a per-parameter loop pays it once/step.
        float bc1 = 1f - MathF.Pow(beta1, step);
        float bc2 = 1f - MathF.Pow(beta2, step);
        AdamUpdateSimd(param, grad, m, v, length, lr, beta1, beta2, eps, bc1, bc2);
    }

    /// <summary>Adam (float) with precomputed step-global bias corrections. Bit-identical
    /// to the step overload; lets a per-parameter loop pay the two MathF.Pow once/step.</summary>
    /// <remarks>Element-parallel like <see cref="AdamWUpdateSimd(float*, float*, float*, float*, int, float, float, float, float, float, float, float)"/>:
    /// disjoint SIMD-aligned chunks, so the result is bit-identical to the serial pass. Serial, this
    /// kernel was the largest phase of a CPU training step on a 7.2M-parameter N-BEATS (13.7 ms of
    /// 44.6 ms on 32 cores).</remarks>
    [MethodImpl(Hot)]
    internal static unsafe void AdamUpdateSimd(
        float* param, float* grad, float* m, float* v, int length,
        float lr, float beta1, float beta2, float eps, float bc1, float bc2)
    {
        int nChunks = ChunkPlan(length, FloatSimdWidth, out int chunk);
        if (nChunks <= 1)
        {
            AdamUpdateRangeF(param, grad, m, v, 0, length, lr, beta1, beta2, eps, bc1, bc2);
            return;
        }
        nint pP = (nint)param, pG = (nint)grad, pM = (nint)m, pV = (nint)v;
        AiDotNet.Tensors.Helpers.PersistentParallelExecutor.Instance.Execute(nChunks, c =>
        {
            int s = c * chunk;
            int e = s + chunk; if (e > length) e = length;
            unsafe
            {
                AdamUpdateRangeF((float*)pP, (float*)pG, (float*)pM, (float*)pV, s, e,
                    lr, beta1, beta2, eps, bc1, bc2);
            }
        });
    }

    /// <summary>The float Adam update over the element range [start, end).</summary>
    [MethodImpl(Hot)]
    internal static unsafe void AdamUpdateRangeF(
        float* param, float* grad, float* m, float* v, int start, int end,
        float lr, float beta1, float beta2, float eps, float bc1, float bc2)
    {
        float lrAdj = lr / bc1;

        int i = start;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && end - start >= 8)
        {
            var vB1 = Vector256.Create(beta1);
            var v1mB1 = Vector256.Create(1f - beta1);
            var vB2 = Vector256.Create(beta2);
            var v1mB2 = Vector256.Create(1f - beta2);
            var vLr = Vector256.Create(-lrAdj);
            var vEps = Vector256.Create(eps);
            var vBc2Inv = Vector256.Create(1f / bc2);
            int simdLen = end & ~7;

            for (; i < simdLen; i += 8)
            {
                var g = Avx.LoadVector256(grad + i);
                var mNew = Fma.MultiplyAdd(vB1, Avx.LoadVector256(m + i), Avx.Multiply(v1mB1, g));
                Avx.Store(m + i, mNew);
                var vNew = Fma.MultiplyAdd(vB2, Avx.LoadVector256(v + i), Avx.Multiply(v1mB2, Avx.Multiply(g, g)));
                Avx.Store(v + i, vNew);
                var vHat = Avx.Multiply(vNew, vBc2Inv);
                var denom = Avx.Add(Avx.Sqrt(vHat), vEps);
                var update = Avx.Divide(mNew, denom);
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, update, Avx.LoadVector256(param + i)));
            }
        }
#endif
        for (; i < end; i++)
        {
            m[i] = beta1 * m[i] + (1f - beta1) * grad[i];
            v[i] = beta2 * v[i] + (1f - beta2) * grad[i] * grad[i];
            float mHat = m[i] / bc1;
            float vHat = v[i] / bc2;
            param[i] -= lr * mHat / (MathF.Sqrt(vHat) + eps);
        }
    }

    // ────────────────────────────────────────────────────────────────────
    // BF16 moment-storage Adam/AdamW (#1745 follow-up). The Adam moment
    // buffers m, v are the dominant training-step memory cost — 2x the model
    // weights at fp32. Storing them as bfloat16 halves that to 1x while keeping
    // the FULL float32 exponent (only the mantissa shortens 23→7 bits), so
    // Adam's trajectory changes negligibly and — unlike int8 block-quant — no
    // per-block scales are needed. These kernels widen each stored bf16 moment
    // to fp32, run the EXACT same update math as the fp32 kernels, and narrow
    // the result back to bf16 with round-to-nearest-even. Compute stays fp32;
    // only the resident moment storage is halved. This lets large models keep
    // the fused fast path AND the halved optimizer-state footprint, instead of
    // falling off the fused path onto the eager tape when memory matters.
    //
    // Parameters and gradients remain fp32 (their precision is load-bearing for
    // the weight update); bf16 applies only to the m/v accumulators, exactly as
    // bitsandbytes / DeepSpeed store the optimizer state at reduced precision.
    // Scalar-only: bf16 widen/narrow has no broad AVX2 intrinsic (AVX512-BF16
    // is not assumed), and the win here is resident bytes, not peak throughput —
    // this path is still far faster than the eager autograd tape it replaces.
    // ────────────────────────────────────────────────────────────────────

    /// <summary>Widen a bfloat16 (the top 16 bits of a float32) to float32.</summary>
    [MethodImpl(HotInline)]
    private static unsafe float Bf16ToFloat(ushort b)
    {
        uint u = (uint)b << 16;
        return *(float*)&u;
    }

    /// <summary>
    /// Narrow a float32 to bfloat16 with round-to-nearest-even. NaN is mapped to a
    /// quiet bf16 NaN (never silently truncated into an infinity), matching the
    /// IEEE/​PyTorch bf16 cast.
    /// </summary>
    [MethodImpl(HotInline)]
    private static unsafe ushort Bf16FromFloat(float f)
    {
        uint bits = *(uint*)&f;
        if ((bits & 0x7FFFFFFFu) > 0x7F800000u)
            return (ushort)((bits >> 16) | 0x0040u); // preserve sign, force quiet NaN
        uint rounding = 0x7FFFu + ((bits >> 16) & 1u); // round-to-nearest-even bias
        return (ushort)((bits + rounding) >> 16);
    }

    /// <summary>Adam update with bfloat16 moment storage (fp32 params/grads, fp32 math).</summary>
    [MethodImpl(Hot)]
    internal static unsafe void AdamUpdateBf16Simd(
        float* param, float* grad, ushort* m, ushort* v, int length,
        float lr, float beta1, float beta2, float eps, int step)
    {
        float bc1 = 1f - MathF.Pow(beta1, step);
        float bc2 = 1f - MathF.Pow(beta2, step);
        for (int i = 0; i < length; i++)
        {
            float mi = beta1 * Bf16ToFloat(m[i]) + (1f - beta1) * grad[i];
            float vi = beta2 * Bf16ToFloat(v[i]) + (1f - beta2) * grad[i] * grad[i];
            m[i] = Bf16FromFloat(mi);
            v[i] = Bf16FromFloat(vi);
            float mHat = mi / bc1;
            float vHat = vi / bc2;
            param[i] -= lr * mHat / (MathF.Sqrt(vHat) + eps);
        }
    }

    /// <summary>AdamW (decoupled weight decay) with bfloat16 moment storage.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void AdamWUpdateBf16Simd(
        float* param, float* grad, ushort* m, ushort* v, int length,
        float lr, float beta1, float beta2, float eps, float weightDecay, int step)
    {
        for (int i = 0; i < length; i++)
            param[i] *= (1f - weightDecay * lr);
        AdamUpdateBf16Simd(param, grad, m, v, length, lr, beta1, beta2, eps, step);
    }

    /// <summary>
    /// Adam update with true block-quantized int8 moment storage. The resident
    /// state is one byte per m/v element plus one fp64 scale per block; update
    /// math widens to fp32 and then requantizes the new moments.
    /// </summary>
    [MethodImpl(Hot)]
    internal static unsafe void AdamUpdateInt8BlockQuantized(
        float* param,
        float* grad,
        byte* mQuant,
        byte* vQuant,
        double* mScales,
        double* vScales,
        int length,
        int blockSize,
        float lr,
        float beta1,
        float beta2,
        float eps,
        int step,
        float weightDecay = 0f,
        bool decoupledWeightDecay = false)
    {
        // blockSize == 0 makes `start += blockSize` spin forever; a negative value walks `start`
        // backwards and grows `block` unbounded → out-of-bounds scale access. Reject up front.
        if (blockSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(blockSize), blockSize,
                "int8 block-quantized moment update requires blockSize > 0.");

        float bc1 = 1f - MathF.Pow(beta1, step);
        float bc2 = 1f - MathF.Pow(beta2, step);
        float oneMinusBeta1 = 1f - beta1;
        float oneMinusBeta2 = 1f - beta2;

        for (int block = 0, start = 0; start < length; block++, start += blockSize)
        {
            int end = Math.Min(start + blockSize, length);
            // A stored scale of 0 is the natural ALL-ZERO moment state (initial state / an untouched
            // block). Decode those as exactly 0 rather than flooring the scale to 1e-10 — the floor
            // would turn the default/zero quantized bytes into spurious non-zero moments (e.g. an M
            // byte of 0 decodes to (0-128)*1e-10) and nudge parameters on the first step.
            double mScaleRaw = mScales[block];
            double vScaleRaw = vScales[block];
            bool mHasHistory = mScaleRaw > 0.0;
            bool vHasHistory = vScaleRaw > 0.0;
            float oldMScale = (float)mScaleRaw;
            float oldVScale = (float)vScaleRaw;
            float maxAbsM = 0f;
            float maxAbsV = 0f;

            for (int i = start; i < end; i++)
            {
                float oldM = mHasHistory ? DynamicQuantizationCodebook.Signed[mQuant[i]] * oldMScale : 0f;
                float oldV = vHasHistory ? DynamicQuantizationCodebook.Unsigned[vQuant[i]] * oldVScale : 0f;
                // L2 decay joins the gradient (Adam); AdamW's decoupled decay scales the parameter below.
                float g = decoupledWeightDecay ? grad[i] : grad[i] + weightDecay * param[i];
                float newM = beta1 * oldM + oneMinusBeta1 * g;
                float newV = beta2 * oldV + oneMinusBeta2 * g * g;
                maxAbsM = MathF.Max(maxAbsM, MathF.Abs(newM));
                maxAbsV = MathF.Max(maxAbsV, MathF.Abs(newV));
            }

            // Block-wise dynamic quantization (Dettmers et al.): scale = block absmax, value = nearest codebook entry.
            // Linear /127 and /255 rounded small second moments to zero and exploded the update.
            float newMScale = MathF.Max(maxAbsM, 1e-30f);
            float newVScale = MathF.Max(maxAbsV, 1e-30f);
            mScales[block] = newMScale;
            vScales[block] = newVScale;

            for (int i = start; i < end; i++)
            {
                float oldM = mHasHistory ? DynamicQuantizationCodebook.Signed[mQuant[i]] * oldMScale : 0f;
                float oldV = vHasHistory ? DynamicQuantizationCodebook.Unsigned[vQuant[i]] * oldVScale : 0f;
                float g = decoupledWeightDecay ? grad[i] : grad[i] + weightDecay * param[i];
                float newM = beta1 * oldM + oneMinusBeta1 * g;
                float newV = beta2 * oldV + oneMinusBeta2 * g * g;
                float mHat = newM / bc1;
                float vHat = newV / bc2;
                param[i] = (decoupledWeightDecay ? param[i] * (1f - lr * weightDecay) : param[i])
                    - lr * mHat / (MathF.Sqrt(vHat) + eps);

                mQuant[i] = DynamicQuantizationCodebook.Encode(newM / newMScale, DynamicQuantizationCodebook.Signed);
                vQuant[i] = DynamicQuantizationCodebook.Encode(newV / newVScale, DynamicQuantizationCodebook.Unsigned);
            }
        }
    }

    // ────────────────────────────────────────────────────────────────────
    // Double-precision overloads — engaged for `Tensor<double>` models on
    // the fused-compiled training path. PR #319 follow-up: the
    // CompiledTrainingPlan / CompiledTapeTrainingStep fast paths used to
    // gate `typeof(T) != typeof(float)` returning false, so models with
    // `Tensor<double>` parameters fell back to the eager autograd tape —
    // a 7-10× wall-clock penalty on ViT-Base scale (most of the
    // 3024 ms/iter "tape framework overhead" the consumer harness
    // measured). Adding double mirrors lets those models hit the same
    // compile-once-replay-many path.
    //
    // Vector256<double> is 4-wide vs Vector256<float>'s 8-wide, so the
    // unroll factor halves and the SIMD-bound length thresholds halve
    // accordingly. Hardware support: same Avx + Fma + Sse intrinsics.
    // ────────────────────────────────────────────────────────────────────

    /// <summary>AVX2 SGD (double): param -= lr * grad</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void SgdUpdateSimd(double* param, double* grad, int length, double lr)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 16)
        {
            var vLr = Vector256.Create(-lr);
            int simdLen = length & ~15;
            for (; i < simdLen; i += 16)
            {
                Avx.Store(param + i,      Fma.MultiplyAdd(vLr, Avx.LoadVector256(grad + i),      Avx.LoadVector256(param + i)));
                Avx.Store(param + i + 4,  Fma.MultiplyAdd(vLr, Avx.LoadVector256(grad + i + 4),  Avx.LoadVector256(param + i + 4)));
                Avx.Store(param + i + 8,  Fma.MultiplyAdd(vLr, Avx.LoadVector256(grad + i + 8),  Avx.LoadVector256(param + i + 8)));
                Avx.Store(param + i + 12, Fma.MultiplyAdd(vLr, Avx.LoadVector256(grad + i + 12), Avx.LoadVector256(param + i + 12)));
            }
        }
        else if (Fma.IsSupported && length >= 4)
        {
            var vLr = Vector256.Create(-lr);
            int simdLen = length & ~3;
            for (; i < simdLen; i += 4)
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, Avx.LoadVector256(grad + i), Avx.LoadVector256(param + i)));
        }
#endif
        for (; i < length; i++)
            param[i] -= lr * grad[i];
    }

    /// <summary>AVX2 Adam (double): m = β1·m + (1-β1)·g; v = β2·v + (1-β2)·g²; param -= lr·m̂/(√v̂ + ε)</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void AdamUpdateSimd(
        double* param, double* grad, double* m, double* v, int length,
        double lr, double beta1, double beta2, double eps, int step)
    {
        // Thin wrapper: bc1 = 1-β1^step, bc2 = 1-β2^step are STEP-GLOBAL (identical
        // for every parameter in a step), but this kernel runs once PER PARAMETER —
        // so the two Math.Pow here cost ~2×(param count) transcendental calls per
        // step, concentrated on a deep model's many small tensors. A per-parameter
        // loop should compute bc1/bc2 ONCE and call the bc-taking overload below.
        double bc1 = 1.0 - System.Math.Pow(beta1, step);
        double bc2 = 1.0 - System.Math.Pow(beta2, step);
        AdamUpdateSimd(param, grad, m, v, length, lr, beta1, beta2, eps, bc1, bc2);
    }

    /// <summary>Adam update with the STEP-GLOBAL bias corrections precomputed by the
    /// caller (bc1 = 1-β1^step, bc2 = 1-β2^step). Bit-identical to the step overload;
    /// exists so a per-parameter loop pays the two Math.Pow once per step, not per
    /// parameter.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void AdamUpdateSimd(
        double* param, double* grad, double* m, double* v, int length,
        double lr, double beta1, double beta2, double eps, double bc1, double bc2)
    {
        int nChunks = ChunkPlan(length, DoubleSimdWidth, out int chunk);
        if (nChunks <= 1)
        {
            AdamUpdateRangeD(param, grad, m, v, 0, length, lr, beta1, beta2, eps, bc1, bc2);
            return;
        }
        nint pP = (nint)param, pG = (nint)grad, pM = (nint)m, pV = (nint)v;
        AiDotNet.Tensors.Helpers.PersistentParallelExecutor.Instance.Execute(nChunks, c =>
        {
            int s = c * chunk;
            int e = s + chunk; if (e > length) e = length;
            unsafe
            {
                AdamUpdateRangeD((double*)pP, (double*)pG, (double*)pM, (double*)pV, s, e, lr, beta1, beta2, eps, bc1, bc2);
            }
        });
    }

    /// <summary>The element range [start, end) of the kernel above; chunks start on a SIMD-width multiple.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void AdamUpdateRangeD(
        double* param, double* grad, double* m, double* v, int start, int end,
        double lr, double beta1, double beta2, double eps, double bc1, double bc2)
    {
        double lrAdj = lr / bc1;

        int i = start;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && end - start >= 4)
        {
            var vB1 = Vector256.Create(beta1);
            var v1mB1 = Vector256.Create(1.0 - beta1);
            var vB2 = Vector256.Create(beta2);
            var v1mB2 = Vector256.Create(1.0 - beta2);
            var vLr = Vector256.Create(-lrAdj);
            var vEps = Vector256.Create(eps);
            var vBc2Inv = Vector256.Create(1.0 / bc2);
            int simdLen = end & ~3;

            for (; i < simdLen; i += 4)
            {
                var g = Avx.LoadVector256(grad + i);
                var mNew = Fma.MultiplyAdd(vB1, Avx.LoadVector256(m + i), Avx.Multiply(v1mB1, g));
                Avx.Store(m + i, mNew);
                var vNew = Fma.MultiplyAdd(vB2, Avx.LoadVector256(v + i), Avx.Multiply(v1mB2, Avx.Multiply(g, g)));
                Avx.Store(v + i, vNew);
                var vHat = Avx.Multiply(vNew, vBc2Inv);
                var denom = Avx.Add(Avx.Sqrt(vHat), vEps);
                var update = Avx.Divide(mNew, denom);
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, update, Avx.LoadVector256(param + i)));
            }
        }
#endif
        for (; i < end; i++)
        {
            m[i] = beta1 * m[i] + (1.0 - beta1) * grad[i];
            v[i] = beta2 * v[i] + (1.0 - beta2) * grad[i] * grad[i];
            double mHat = m[i] / bc1;
            double vHat = v[i] / bc2;
            param[i] -= lr * mHat / (System.Math.Sqrt(vHat) + eps);
        }
    }

    /// <summary>AVX2 AdamW (double): Adam with decoupled weight decay</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void AdamWUpdateSimd(
        double* param, double* grad, double* m, double* v, int length,
        double lr, double beta1, double beta2, double eps, double weightDecay, int step)
    {
        // Thin wrapper — hoist the step-global bias-correction Math.Pow (see the
        // AdamUpdateSimd wrapper) so a per-parameter loop pays it once per step.
        double bc1 = 1.0 - System.Math.Pow(beta1, step);
        double bc2 = 1.0 - System.Math.Pow(beta2, step);
        AdamWUpdateSimd(param, grad, m, v, length, lr, beta1, beta2, eps, weightDecay, bc1, bc2);
    }

    // The AdamW host steps hand raw pointers to the SIMD kernel, so a bad offset or short buffer would read and
    // write past the array (heap corruption, not an exception). Reject it before any pointer arithmetic.
    private static void ValidateHostRange<TElement>(TElement[] array, int offset, int length, string name)
    {
        if (array is null) throw new System.ArgumentNullException(name);
        if (offset < 0 || length < 0 || offset > array.Length - length)
            throw new System.ArgumentOutOfRangeException(name,
                $"[{offset}, {offset}+{length}) is outside the {array.Length}-element array.");
    }
    // Elements per parallel chunk of SgdStepHost (256 KB of each array). SGD is bandwidth-bound, so a large layer's
    // update needs several cores to reach memory bandwidth; small parameters fall to the serial path.
    private const int SgdHostChunk = 64 * 1024;

    /// <summary>
    /// One plain-SGD step (param -= lr * grad) over host arrays, the SIMD kernel split into fixed chunks across the
    /// pool. Element-wise, so the result does not depend on the thread count.
    /// </summary>
    [MethodImpl(Hot)]
    internal static unsafe void SgdStepHost(float[] param, float[] grad, int length, float lr)
    {
        ValidateHostRange(param, 0, length, nameof(param));
        ValidateHostRange(grad, 0, length, nameof(grad));
        int chunks = System.Math.Max(1, (length + SgdHostChunk - 1) / SgdHostChunk);
        Helpers.CpuParallelSettings.ParallelForOrSerial(0, chunks, (long)length * 3, c =>
        {
            int start = c * SgdHostChunk, count = System.Math.Min(SgdHostChunk, length - start);
            fixed (float* pp = param, pg = grad)
                SgdUpdateSimd(pp + start, pg + start, count, lr);
        }, deterministicSafe: true);
    }
    // Elements per parallel chunk of AdamWStepHost: a ~1 MB slice of each of the four arrays.
    private const int AdamWHostChunk = 256 * 1024;

    /// <summary>
    /// One AdamW step over host arrays (array + offset form, no unsafe code at the caller): the single-pass
    /// <see cref="AdamWUpdateSimd(float*, float*, float*, float*, int, float, float, float, float, float, float, float)"/>
    /// kernel split into fixed chunks across the pool. For eager optimizers that update a parameter tensor in place.
    /// </summary>
    [MethodImpl(Hot)]
    internal static unsafe void AdamWStepHost(
        float[] param, int paramOffset, float[] grad, int gradOffset, float[] m, int mOffset, float[] v, int vOffset,
        int length, float lr, float beta1, float beta2, float eps, float weightDecay, float bc1, float bc2)
    {
        ValidateHostRange(param, paramOffset, length, nameof(param));
        ValidateHostRange(grad, gradOffset, length, nameof(grad));
        ValidateHostRange(m, mOffset, length, nameof(m));
        ValidateHostRange(v, vOffset, length, nameof(v));
        int chunks = System.Math.Max(1, (length + AdamWHostChunk - 1) / AdamWHostChunk);
        Helpers.CpuParallelSettings.ParallelForOrSerial(0, chunks, (long)length * 4, c =>
        {
            int start = c * AdamWHostChunk, count = System.Math.Min(AdamWHostChunk, length - start);
            fixed (float* pp = param, pg = grad, pm = m, pv = v)
                AdamWUpdateSimd(pp + paramOffset + start, pg + gradOffset + start, pm + mOffset + start,
                    pv + vOffset + start, count, lr, beta1, beta2, eps, weightDecay, bc1, bc2);
        }, deterministicSafe: true);
    }

    // Elements per parallel chunk of the gradient-norm helpers. Fixed (not derived from the core count), so the
    // chunk partials -- and therefore the summation order -- are the same on every machine.
    private const int GradNormHostChunk = 64 * 1024;
    // Below 1M elements (4 MB float / 8 MB double), single-thread SIMD finishes in tens of microseconds while waking
    // PersistentParallelExecutor's worker pool costs thread-spin overhead and heap allocations for partial-sum arrays.
    private const int GradNormParallelThreshold = 1_048_576;

    /// <summary>
    /// Sum of squares of a host float/double tensor, accumulated in double: SIMD within fixed chunks, chunks in
    /// parallel above <see cref="GradNormParallelThreshold"/>, partials added in chunk order (deterministic). The result
    /// is non-finite exactly when some element is NaN or infinite (a finite float squared cannot overflow a double), so
    /// one pass serves both a global-norm clip and a NaN/Inf probe. False (nothing computed) for another element type or
    /// a tensor without a contiguous host backing; the caller keeps its own loop for those.
    /// </summary>
    internal static bool TrySumOfSquaresHost<T>(LinearAlgebra.Tensor<T> tensor, out double sumOfSquares)
    {
        sumOfSquares = 0;
        if (tensor.Length == 0) return true;
        if (!tensor.IsContiguous) return false;
        int length = tensor.Length;
        if (typeof(T) == typeof(float))
        {
            var a = ((LinearAlgebra.Tensor<float>)(object)tensor).GetCpuBackingForStridedRead(out int off);
            if (a is null) return false;
            if (length < GradNormParallelThreshold || Helpers.CpuParallelSettings.MaxDegreeOfParallelism <= 1)
            {
                double total = 0;
                for (int s = 0; s < length; s += GradNormHostChunk)
                    total += SumSquaresFloat(a, off + s, System.Math.Min(GradNormHostChunk, length - s));
                sumOfSquares = total;
                return true;
            }
            sumOfSquares = SumSquaresFloatParallel(a, off, length);
            return true;
        }
        if (typeof(T) == typeof(double))
        {
            var a = ((LinearAlgebra.Tensor<double>)(object)tensor).GetCpuBackingForStridedRead(out int off);
            if (a is null) return false;
            if (length < GradNormParallelThreshold || Helpers.CpuParallelSettings.MaxDegreeOfParallelism <= 1)
            {
                double total = 0;
                for (int s = 0; s < length; s += GradNormHostChunk)
                    total += SumSquaresDouble(a, off + s, System.Math.Min(GradNormHostChunk, length - s));
                sumOfSquares = total;
                return true;
            }
            sumOfSquares = SumSquaresDoubleParallel(a, off, length);
            return true;
        }
        return false;
    }

    private static double SumSquaresFloatParallel(float[] a, int off, int length)
        => ChunkedSum(length, (s, n) => SumSquaresFloat(a, off + s, n));

    private static double SumSquaresDoubleParallel(double[] a, int off, int length)
        => ChunkedSum(length, (s, n) => SumSquaresDouble(a, off + s, n));

    /// <summary>
    /// Multiplies a host float/double tensor by <paramref name="scale"/> in place (SIMD; parallel above
    /// <see cref="GradNormParallelThreshold"/>) and bumps its version. False (nothing done) under the same conditions as
    /// <see cref="TrySumOfSquaresHost{T}"/>.
    /// </summary>
    internal static bool TryScaleHost<T>(LinearAlgebra.Tensor<T> tensor, double scale)
    {
        if (tensor.Length == 0) return true;
        if (!tensor.IsContiguous) return false;
        int length = tensor.Length;
        if (typeof(T) == typeof(float))
        {
            var a = ((LinearAlgebra.Tensor<float>)(object)tensor).GetCpuBackingForContiguousWrite(out int off);
            if (a is null) return false;
            float s = (float)scale;
            if (length < GradNormParallelThreshold || Helpers.CpuParallelSettings.MaxDegreeOfParallelism <= 1)
            {
                unsafe
                {
                    fixed (float* p = a)
                        SimdKernels.MultiplyScalarUnsafe(p + off, s, p + off, length);
                }
            }
            else
            {
                ScaleFloatParallel(a, off, length, s);
            }
        }
        else if (typeof(T) == typeof(double))
        {
            var a = ((LinearAlgebra.Tensor<double>)(object)tensor).GetCpuBackingForContiguousWrite(out int off);
            if (a is null) return false;
            if (length < GradNormParallelThreshold || Helpers.CpuParallelSettings.MaxDegreeOfParallelism <= 1)
            {
                ScaleDoubleRange(a, off, length, scale);
            }
            else
            {
                ScaleDoubleParallel(a, off, length, scale);
            }
        }
        else return false;
        tensor.IncrementVersion();
        return true;
    }

    private static void ScaleFloatParallel(float[] a, int off, int length, float s)
    {
        int chunks = System.Math.Max(1, (length + GradNormHostChunk - 1) / GradNormHostChunk);
        Helpers.CpuParallelSettings.ParallelForOrSerial(0, chunks, length, c =>
        {
            int start = c * GradNormHostChunk;
            unsafe
            {
                fixed (float* p = a)
                    SimdKernels.MultiplyScalarUnsafe(p + off + start, s, p + off + start, System.Math.Min(GradNormHostChunk, length - start));
            }
        }, deterministicSafe: true);
    }

    private static void ScaleDoubleParallel(double[] a, int off, int length, double scale)
    {
        int chunks = System.Math.Max(1, (length + GradNormHostChunk - 1) / GradNormHostChunk);
        Helpers.CpuParallelSettings.ParallelForOrSerial(0, chunks, length, c =>
        {
            int start = c * GradNormHostChunk, n = System.Math.Min(GradNormHostChunk, length - start);
            ScaleDoubleRange(a, off + start, n, scale);
        }, deterministicSafe: true);
    }

    [MethodImpl(Hot)]
    private static unsafe void ScaleDoubleRange(double[] a, int start, int n, double scale)
    {
        int i = 0;
        fixed (double* p0 = a)
        {
            double* p = p0 + start;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && n >= 8)
            {
                var sv = Vector256.Create(scale);
                for (; i + 8 <= n; i += 8)
                {
                    Avx.Store(p + i, Avx.Multiply(Avx.LoadVector256(p + i), sv));
                    Avx.Store(p + i + 4, Avx.Multiply(Avx.LoadVector256(p + i + 4), sv));
                }
            }
#endif
            for (; i < n; i++) p[i] *= scale;
        }
    }

    private static double ChunkedSum(int length, System.Func<int, int, double> chunkSum)
    {
        int chunks = System.Math.Max(1, (length + GradNormHostChunk - 1) / GradNormHostChunk);
        var partials = new double[chunks];
        Helpers.CpuParallelSettings.ParallelForOrSerial(0, chunks, length, c =>
        {
            int start = c * GradNormHostChunk;
            partials[c] = chunkSum(start, System.Math.Min(GradNormHostChunk, length - start));
        }, deterministicSafe: true);
        double total = 0;
        for (int c = 0; c < partials.Length; c++) total += partials[c];
        return total;
    }

    [MethodImpl(Hot)]
    private static unsafe double SumSquaresFloat(float[] a, int start, int n)
    {
        double s = 0;
        int i = 0;
        fixed (float* p0 = a)
        {
            float* p = p0 + start;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && n >= 8)
            {
                var acc0 = Vector256<double>.Zero;
                var acc1 = Vector256<double>.Zero;
                for (; i + 8 <= n; i += 8)
                {
                    var lo = Avx.ConvertToVector256Double(Sse.LoadVector128(p + i));
                    var hi = Avx.ConvertToVector256Double(Sse.LoadVector128(p + i + 4));
                    acc0 = Avx.Add(acc0, Avx.Multiply(lo, lo));
                    acc1 = Avx.Add(acc1, Avx.Multiply(hi, hi));
                }
                var acc = Avx.Add(acc0, acc1);
                s = acc.GetElement(0) + acc.GetElement(1) + acc.GetElement(2) + acc.GetElement(3);
            }
#endif
            for (; i < n; i++) { double v = p[i]; s += v * v; }
        }
        return s;
    }

    [MethodImpl(Hot)]
    private static unsafe double SumSquaresDouble(double[] a, int start, int n)
    {
        double s = 0;
        int i = 0;
        fixed (double* p0 = a)
        {
            double* p = p0 + start;
#if NET5_0_OR_GREATER
            if (Avx.IsSupported && n >= 8)
            {
                var acc0 = Vector256<double>.Zero;
                var acc1 = Vector256<double>.Zero;
                for (; i + 8 <= n; i += 8)
                {
                    var x0 = Avx.LoadVector256(p + i);
                    var x1 = Avx.LoadVector256(p + i + 4);
                    acc0 = Avx.Add(acc0, Avx.Multiply(x0, x0));
                    acc1 = Avx.Add(acc1, Avx.Multiply(x1, x1));
                }
                var acc = Avx.Add(acc0, acc1);
                s = acc.GetElement(0) + acc.GetElement(1) + acc.GetElement(2) + acc.GetElement(3);
            }
#endif
            for (; i < n; i++) s += p[i] * p[i];
        }
        return s;
    }

    /// <inheritdoc cref="AdamWStepHost(float[], int, float[], int, float[], int, float[], int, int, float, float, float, float, float, float, float)"/>
    [MethodImpl(Hot)]
    internal static unsafe void AdamWStepHost(
        double[] param, int paramOffset, double[] grad, int gradOffset, double[] m, int mOffset, double[] v, int vOffset,
        int length, double lr, double beta1, double beta2, double eps, double weightDecay, double bc1, double bc2)
    {
        ValidateHostRange(param, paramOffset, length, nameof(param));
        ValidateHostRange(grad, gradOffset, length, nameof(grad));
        ValidateHostRange(m, mOffset, length, nameof(m));
        ValidateHostRange(v, vOffset, length, nameof(v));
        int chunks = System.Math.Max(1, (length + AdamWHostChunk - 1) / AdamWHostChunk);
        Helpers.CpuParallelSettings.ParallelForOrSerial(0, chunks, (long)length * 4, c =>
        {
            int start = c * AdamWHostChunk, count = System.Math.Min(AdamWHostChunk, length - start);
            fixed (double* pp = param, pg = grad, pm = m, pv = v)
                AdamWUpdateSimd(pp + paramOffset + start, pg + gradOffset + start, pm + mOffset + start,
                    pv + vOffset + start, count, lr, beta1, beta2, eps, weightDecay, bc1, bc2);
        }, deterministicSafe: true);
    }

    /// <summary>Single-pass fused AdamW with precomputed step-global bias corrections
    /// (bc1 = 1-β1^step, bc2 = 1-β2^step). Bit-identical to the step overload.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void AdamWUpdateSimd(
        double* param, double* grad, double* m, double* v, int length,
        double lr, double beta1, double beta2, double eps, double weightDecay, double bc1, double bc2)
    {
        int nChunks = ChunkPlan(length, DoubleSimdWidth, out int chunk);
        if (nChunks <= 1)
        {
            AdamWUpdateRangeD(param, grad, m, v, 0, length, lr, beta1, beta2, eps, weightDecay, bc1, bc2);
            return;
        }
        nint pP = (nint)param, pG = (nint)grad, pM = (nint)m, pV = (nint)v;
        AiDotNet.Tensors.Helpers.PersistentParallelExecutor.Instance.Execute(nChunks, c =>
        {
            int s = c * chunk;
            int e = s + chunk; if (e > length) e = length;
            unsafe
            {
                AdamWUpdateRangeD((double*)pP, (double*)pG, (double*)pM, (double*)pV, s, e, lr, beta1, beta2, eps, weightDecay, bc1, bc2);
            }
        });
    }

    /// <summary>The element range [start, end) of the kernel above; chunks start on a SIMD-width multiple.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void AdamWUpdateRangeD(
        double* param, double* grad, double* m, double* v, int start, int end,
        double lr, double beta1, double beta2, double eps, double weightDecay, double bc1, double bc2)
    {
        // SINGLE-PASS fused AdamW. The prior form did a separate full pass over
        // `param` (read+write every element) to apply the decoupled weight decay,
        // then called AdamUpdateSimd which read+wrote `param` AGAIN — two
        // memory-bound passes over the parameter array where Adam does one. Fold
        // the decay (param *= 1 - wd*lr) into the Adam update loop so `param` is
        // touched once. Bit-identical to the two-pass form: the scaled parameter
        // is a double, so keeping it in a register is exactly the value the old
        // pre-scale pass stored to memory and the Adam pass reloaded. Mirrors the
        // single-pass structure Adam already had (the optimization AdamW missed).
        double lrAdj = lr / bc1;
        double wdScale = 1.0 - weightDecay * lr;   // hoisted out of the loop

        int i = start;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && end - start >= 4)
        {
            var vB1 = Vector256.Create(beta1);
            var v1mB1 = Vector256.Create(1.0 - beta1);
            var vB2 = Vector256.Create(beta2);
            var v1mB2 = Vector256.Create(1.0 - beta2);
            var vLr = Vector256.Create(-lrAdj);
            var vEps = Vector256.Create(eps);
            var vBc2Inv = Vector256.Create(1.0 / bc2);
            var vWd = Vector256.Create(wdScale);
            int simdLen = end & ~3;

            for (; i < simdLen; i += 4)
            {
                var g = Avx.LoadVector256(grad + i);
                var mNew = Fma.MultiplyAdd(vB1, Avx.LoadVector256(m + i), Avx.Multiply(v1mB1, g));
                Avx.Store(m + i, mNew);
                var vNew = Fma.MultiplyAdd(vB2, Avx.LoadVector256(v + i), Avx.Multiply(v1mB2, Avx.Multiply(g, g)));
                Avx.Store(v + i, vNew);
                var vHat = Avx.Multiply(vNew, vBc2Inv);
                var denom = Avx.Add(Avx.Sqrt(vHat), vEps);
                var update = Avx.Divide(mNew, denom);
                var pScaled = Avx.Multiply(Avx.LoadVector256(param + i), vWd);   // decoupled wd, in-register
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, update, pScaled));
            }
        }
#endif
        for (; i < end; i++)
        {
            m[i] = beta1 * m[i] + (1.0 - beta1) * grad[i];
            v[i] = beta2 * v[i] + (1.0 - beta2) * grad[i] * grad[i];
            double mHat = m[i] / bc1;
            double vHat = v[i] / bc2;
            double pScaled = param[i] * wdScale;
            param[i] = pScaled - lr * mHat / (System.Math.Sqrt(vHat) + eps);
        }
    }

    /// <summary>
    /// Multi-tensor (PyTorch <c>foreach</c>-style) fused AdamW over a LIST of parameter
    /// tensors. Builds the step-global SIMD constant vectors ONCE and reuses them for
    /// every parameter, instead of rebuilding all eight broadcasts (and paying a method
    /// call + the per-call bias-correction) once per tensor — the redundancy that a deep
    /// model with hundreds of parameter tensors pays every step. Bit-identical to calling
    /// the single-tensor bc1/bc2 overload per parameter: identical arithmetic, identical
    /// SIMD / scalar-tail split per tensor. Tensors with <c>lengths[t] == 0</c> (unexercised
    /// params with no live gradient) are skipped, matching the per-param loop's guard.
    /// </summary>
    [MethodImpl(Hot)]
    internal static unsafe void AdamWUpdateSimdMulti(
        double[][] paramArrays, double[][] gradArrays, double[][] mArrays, double[][] vArrays,
        int[] lengths, int count,
        double lr, double beta1, double beta2, double eps, double weightDecay, double bc1, double bc2)
    {
        double lrAdj = lr / bc1;
        double wdScale = 1.0 - weightDecay * lr;
#if NET5_0_OR_GREATER
        bool useSimd = Fma.IsSupported;
        var vB1 = Vector256.Create(beta1);
        var v1mB1 = Vector256.Create(1.0 - beta1);
        var vB2 = Vector256.Create(beta2);
        var v1mB2 = Vector256.Create(1.0 - beta2);
        var vLr = Vector256.Create(-lrAdj);
        var vEps = Vector256.Create(eps);
        var vBc2Inv = Vector256.Create(1.0 / bc2);
        var vWd = Vector256.Create(wdScale);
#endif
        for (int t = 0; t < count; t++)
        {
            int length = lengths[t];
            if (length == 0) continue;
            var pa = paramArrays[t]; var ga = gradArrays[t]; var ma = mArrays[t]; var va = vArrays[t];
            if (pa.Length == 0 || ga.Length == 0) continue;
            fixed (double* param = pa, grad = ga, m = ma, v = va)
            {
                int i = 0;
#if NET5_0_OR_GREATER
                if (useSimd && length >= 4)
                {
                    int simdLen = length & ~3;
                    for (; i < simdLen; i += 4)
                    {
                        var g = Avx.LoadVector256(grad + i);
                        var mNew = Fma.MultiplyAdd(vB1, Avx.LoadVector256(m + i), Avx.Multiply(v1mB1, g));
                        Avx.Store(m + i, mNew);
                        var vNew = Fma.MultiplyAdd(vB2, Avx.LoadVector256(v + i), Avx.Multiply(v1mB2, Avx.Multiply(g, g)));
                        Avx.Store(v + i, vNew);
                        var vHat = Avx.Multiply(vNew, vBc2Inv);
                        var denom = Avx.Add(Avx.Sqrt(vHat), vEps);
                        var update = Avx.Divide(mNew, denom);
                        var pScaled = Avx.Multiply(Avx.LoadVector256(param + i), vWd);
                        Avx.Store(param + i, Fma.MultiplyAdd(vLr, update, pScaled));
                    }
                }
#endif
                for (; i < length; i++)
                {
                    m[i] = beta1 * m[i] + (1.0 - beta1) * grad[i];
                    v[i] = beta2 * v[i] + (1.0 - beta2) * grad[i] * grad[i];
                    double mHat = m[i] / bc1;
                    double vHat = v[i] / bc2;
                    double pScaled = param[i] * wdScale;
                    param[i] = pScaled - lr * mHat / (System.Math.Sqrt(vHat) + eps);
                }
            }
        }
    }

    /// <summary>Multi-tensor (foreach-style) Adam over a LIST of double parameter tensors.
    /// Builds the SIMD constants once, reuses across every tensor; bit-identical to the
    /// per-parameter bc1/bc2 Adam overload. (Adam == AdamW without the decoupled decay.)</summary>
    [MethodImpl(Hot)]
    internal static unsafe void AdamUpdateSimdMulti(
        double[][] paramArrays, double[][] gradArrays, double[][] mArrays, double[][] vArrays,
        int[] lengths, int count,
        double lr, double beta1, double beta2, double eps, double bc1, double bc2)
    {
        double lrAdj = lr / bc1;
#if NET5_0_OR_GREATER
        bool useSimd = Fma.IsSupported;
        var vB1 = Vector256.Create(beta1);
        var v1mB1 = Vector256.Create(1.0 - beta1);
        var vB2 = Vector256.Create(beta2);
        var v1mB2 = Vector256.Create(1.0 - beta2);
        var vLr = Vector256.Create(-lrAdj);
        var vEps = Vector256.Create(eps);
        var vBc2Inv = Vector256.Create(1.0 / bc2);
#endif
        for (int t = 0; t < count; t++)
        {
            int length = lengths[t];
            if (length == 0) continue;
            var pa = paramArrays[t]; var ga = gradArrays[t]; var ma = mArrays[t]; var va = vArrays[t];
            if (pa.Length == 0 || ga.Length == 0) continue;
            fixed (double* param = pa, grad = ga, m = ma, v = va)
            {
                int i = 0;
#if NET5_0_OR_GREATER
                if (useSimd && length >= 4)
                {
                    int simdLen = length & ~3;
                    for (; i < simdLen; i += 4)
                    {
                        var g = Avx.LoadVector256(grad + i);
                        var mNew = Fma.MultiplyAdd(vB1, Avx.LoadVector256(m + i), Avx.Multiply(v1mB1, g));
                        Avx.Store(m + i, mNew);
                        var vNew = Fma.MultiplyAdd(vB2, Avx.LoadVector256(v + i), Avx.Multiply(v1mB2, Avx.Multiply(g, g)));
                        Avx.Store(v + i, vNew);
                        var vHat = Avx.Multiply(vNew, vBc2Inv);
                        var denom = Avx.Add(Avx.Sqrt(vHat), vEps);
                        var update = Avx.Divide(mNew, denom);
                        Avx.Store(param + i, Fma.MultiplyAdd(vLr, update, Avx.LoadVector256(param + i)));
                    }
                }
#endif
                for (; i < length; i++)
                {
                    m[i] = beta1 * m[i] + (1.0 - beta1) * grad[i];
                    v[i] = beta2 * v[i] + (1.0 - beta2) * grad[i] * grad[i];
                    double mHat = m[i] / bc1;
                    double vHat = v[i] / bc2;
                    param[i] -= lr * mHat / (System.Math.Sqrt(vHat) + eps);
                }
            }
        }
    }

    // ---- Contiguous single-buffer (PyTorch fused=True-style) path (double) --------------
    // The multi-tensor foreach kernels above run the SIMD body once PER TENSOR, so a deep model
    // with many small parameter tensors pays one scalar remainder tail (up to 3 elements for a
    // 4-wide double vector) plus a loop preamble per tensor. The contiguous path packs every
    // parameter's param+grad into ONE flat staging buffer, runs the SIMD update over the whole
    // model in a SINGLE pass (ONE scalar tail total), then scatters the updated weights back.
    // Moments (m,v) are flat and RESIDENT — only param+grad are re-gathered each step (the
    // caller owns those jagged backings).
    //
    // MEASURED, NOT SHIPPED AS THE CPU DEFAULT: benchmarking (FusedOptimizerPathBenchmark)
    // across few-large, many-small, and many-tiny-non-aligned shapes shows this is ~2x SLOWER
    // than the jagged multi kernel on CPU — the 3xN gather/scatter memory traffic dwarfs the
    // tail savings. PyTorch's fused=True win is GPU kernel-LAUNCH amortization, which a
    // direct-call CPU foreach does not have. These kernels are retained as (a) the tested,
    // bit-comparable CPU reference/oracle for the GPU multi_tensor_apply path, and (b) a ready
    // implementation should a future ISA (e.g. wide AVX-512 with cheap gather) flip the tradeoff.
    // Production CPU Adam/AdamW stays on AdamUpdateSimdMulti / AdamWUpdateSimdMulti.
    //
    // NOT bit-identical to the per-tensor kernels, by design: an element that sits in a
    // tensor's scalar remainder tail in the per-tensor kernels (separate multiply + add = two
    // roundings) instead lands inside a SIMD lane in the single contiguous pass and gets an
    // FMA (fused multiply-add = one rounding). That is a ≤1-ULP difference and is, if anything,
    // MORE accurate — the exact tradeoff PyTorch's fused=True optimizer makes by applying FMA
    // uniformly. Everywhere else (the SIMD body, and Adam being elementwise across the packed
    // boundaries) the result matches the per-tensor kernels exactly.

    /// <summary>Multi-tensor AdamW (double) with FLAT resident moments: same per-tensor loop
    /// as <see cref="AdamWUpdateSimdMulti"/> (so skipped/inactive tensors leave their moment
    /// slots untouched — bit-identical), but m/v are read from the single flat buffers at
    /// <paramref name="offsets"/>[t] instead of per-tensor arrays. This is the correctness
    /// fallback for the contiguous path when NOT every tensor is active this step: a single
    /// pass over the whole flat range would decay the moments of grad-absent tensors, which
    /// the per-tensor loop must not do.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void AdamWUpdateSimdMultiFlatMoments(
        double[][] paramArrays, double[][] gradArrays, double[] mFlat, double[] vFlat,
        int[] lengths, int[] offsets, int count,
        double lr, double beta1, double beta2, double eps, double weightDecay, double bc1, double bc2)
    {
        fixed (double* mBase = mFlat, vBase = vFlat)
        {
            for (int t = 0; t < count; t++)
            {
                int length = lengths[t];
                if (length == 0) continue;
                var pa = paramArrays[t]; var ga = gradArrays[t];
                if (pa.Length == 0 || ga.Length == 0) continue;
                fixed (double* param = pa, grad = ga)
                    AdamWUpdateSimd(param, grad, mBase + offsets[t], vBase + offsets[t], length,
                        lr, beta1, beta2, eps, weightDecay, bc1, bc2);
            }
        }
    }

    /// <summary>Multi-tensor Adam (double, no weight decay) with FLAT resident moments.
    /// Fallback for the contiguous Adam path when some tensors are inactive. Bit-identical
    /// to <see cref="AdamUpdateSimdMulti"/>.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void AdamUpdateSimdMultiFlatMoments(
        double[][] paramArrays, double[][] gradArrays, double[] mFlat, double[] vFlat,
        int[] lengths, int[] offsets, int count,
        double lr, double beta1, double beta2, double eps, double bc1, double bc2)
    {
        fixed (double* mBase = mFlat, vBase = vFlat)
        {
            for (int t = 0; t < count; t++)
            {
                int length = lengths[t];
                if (length == 0) continue;
                var pa = paramArrays[t]; var ga = gradArrays[t];
                if (pa.Length == 0 || ga.Length == 0) continue;
                fixed (double* param = pa, grad = ga)
                    AdamUpdateSimd(param, grad, mBase + offsets[t], vBase + offsets[t], length,
                        lr, beta1, beta2, eps, bc1, bc2);
            }
        }
    }

    /// <summary>Contiguous fused AdamW (double): gather jagged param+grad into the flat
    /// staging buffers, run ONE SIMD pass over <paramref name="totalLen"/>, scatter param back.
    /// <paramref name="mFlat"/>/<paramref name="vFlat"/> are the resident flat moments (length
    /// <paramref name="totalLen"/>); <paramref name="offsets"/>[t] is tensor t's start in the
    /// flat layout. Matches <see cref="AdamWUpdateSimdMulti"/> to ≤1 ULP (uniform FMA on the
    /// tails; see the section comment above).</summary>
    [MethodImpl(Hot)]
    internal static unsafe void AdamWUpdateSimdContiguous(
        double[][] paramArrays, double[][] gradArrays, int[] lengths, int[] offsets, int count,
        double[] paramFlat, double[] gradFlat, double[] mFlat, double[] vFlat, int totalLen,
        double lr, double beta1, double beta2, double eps, double weightDecay, double bc1, double bc2)
    {
        GatherParamGrad(paramArrays, gradArrays, lengths, offsets, count, paramFlat, gradFlat);
        fixed (double* p = paramFlat, g = gradFlat, m = mFlat, v = vFlat)
            AdamWUpdateSimd(p, g, m, v, totalLen, lr, beta1, beta2, eps, weightDecay, bc1, bc2);
        ScatterParam(paramArrays, lengths, offsets, count, paramFlat);
    }

    /// <summary>Contiguous fused Adam (double, no weight decay). Matches
    /// <see cref="AdamUpdateSimdMulti"/> to ≤1 ULP (uniform FMA on the tails).</summary>
    [MethodImpl(Hot)]
    internal static unsafe void AdamUpdateSimdContiguous(
        double[][] paramArrays, double[][] gradArrays, int[] lengths, int[] offsets, int count,
        double[] paramFlat, double[] gradFlat, double[] mFlat, double[] vFlat, int totalLen,
        double lr, double beta1, double beta2, double eps, double bc1, double bc2)
    {
        GatherParamGrad(paramArrays, gradArrays, lengths, offsets, count, paramFlat, gradFlat);
        fixed (double* p = paramFlat, g = gradFlat, m = mFlat, v = vFlat)
            AdamUpdateSimd(p, g, m, v, totalLen, lr, beta1, beta2, eps, bc1, bc2);
        ScatterParam(paramArrays, lengths, offsets, count, paramFlat);
    }

    [MethodImpl(Hot)]
    private static void GatherParamGrad(
        double[][] paramArrays, double[][] gradArrays, int[] lengths, int[] offsets, int count,
        double[] paramFlat, double[] gradFlat)
    {
        for (int t = 0; t < count; t++)
        {
            int len = lengths[t];
            if (len == 0) continue;
            var pa = paramArrays[t]; var ga = gradArrays[t];
            if (pa.Length == 0 || ga.Length == 0) continue;
            Array.Copy(pa, 0, paramFlat, offsets[t], len);
            Array.Copy(ga, 0, gradFlat, offsets[t], len);
        }
    }

    [MethodImpl(Hot)]
    private static void ScatterParam(
        double[][] paramArrays, int[] lengths, int[] offsets, int count, double[] paramFlat)
    {
        for (int t = 0; t < count; t++)
        {
            int len = lengths[t];
            if (len == 0) continue;
            var pa = paramArrays[t];
            if (pa.Length == 0) continue;
            Array.Copy(paramFlat, offsets[t], pa, 0, len);
        }
    }

    /// <summary>AVX2 AdamW: Adam with decoupled weight decay</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void AdamWUpdateSimd(
        float* param, float* grad, float* m, float* v, int length,
        float lr, float beta1, float beta2, float eps, float weightDecay, int step)
    {
        // Thin wrapper — hoist the step-global bias-correction MathF.Pow so a
        // per-parameter loop pays it once/step (see the double overloads).
        float bc1 = 1f - MathF.Pow(beta1, step);
        float bc2 = 1f - MathF.Pow(beta2, step);
        AdamWUpdateSimd(param, grad, m, v, length, lr, beta1, beta2, eps, weightDecay, bc1, bc2);
    }

    /// <summary>Single-pass fused AdamW (float) with precomputed step-global bias
    /// corrections. Bit-identical to the step overload.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void AdamWUpdateSimd(
        float* param, float* grad, float* m, float* v, int length,
        float lr, float beta1, float beta2, float eps, float weightDecay, float bc1, float bc2)
    {
        // Element-parallel dispatch: inline (no closure) for small tensors, else
        // disjoint FloatSimdWidth-aligned chunks across the pool. See ChunkPlan / the
        // class header — bit-identical to the serial loop.
        int nChunks = ChunkPlan(length, FloatSimdWidth, out int chunk);
        if (nChunks <= 1)
        {
            AdamWUpdateRangeF(param, grad, m, v, 0, length, lr, beta1, beta2, eps, weightDecay, bc1, bc2);
            return;
        }
        nint pP = (nint)param, pG = (nint)grad, pM = (nint)m, pV = (nint)v;
        // The persistent pool, not the TPL: Parallel.For paid its scheduling and worker wake-up on every call,
        // which ate most of the gain (401K-element AdamW: 384 us serial, 208 us over a 16-way Parallel.For).
        AiDotNet.Tensors.Helpers.PersistentParallelExecutor.Instance.Execute(nChunks, c =>
        {
            int s = c * chunk;
            int e = s + chunk; if (e > length) e = length;
            unsafe
            {
                AdamWUpdateRangeF((float*)pP, (float*)pG, (float*)pM, (float*)pV, s, e,
                    lr, beta1, beta2, eps, weightDecay, bc1, bc2);
            }
        });
    }

    /// <summary>Elements per segment of <see cref="AdamWUpdateMultiParallel"/> (a multiple of <see cref="FloatSimdWidth"/>).</summary>
    private const int MultiTensorSegmentElements = 1 << 13;

    /// <summary>
    /// Fused AdamW over every parameter tensor in ONE pool dispatch: each tensor's [0, length) is cut into
    /// <see cref="FloatSimdWidth"/>-aligned segments of at most <see cref="MultiTensorSegmentElements"/> (its scalar tail
    /// in its last segment), and the segments of all tensors run across the pool. Per tensor the result is bit-identical
    /// to <see cref="AdamWUpdateSimd(float*, float*, float*, float*, int, float, float, float, float, float, float, float)"/>:
    /// that call dispatched only a tensor of at least <see cref="ParallelThreshold"/> elements, so a model of many small
    /// tensors (the parity Transformer: 30 tensors, 69K elements) updated them one after another on one thread: its
    /// optimizer step went from ~93 to ~63 us (Ryzen 7 4800H, steps 100-200). A tensor whose gradient or parameter backing is empty is skipped, as the
    /// per-parameter loop does. <paramref name="units"/> is caller-owned scratch for the segment list (reused while the
    /// shapes do not change).
    /// </summary>
    internal static unsafe void AdamWUpdateMultiParallel(
        float[][] paramArrays, int[] paramOffsets, float[][] gradArrays, int[] gradOffsets, float[][] mArrays, float[][] vArrays,
        int[] lengths, int count, float lr, float beta1, float beta2, float eps, float weightDecay, float bc1, float bc2,
        ref int[]? units)
    {
        long total = 0;
        int unitCount = 0;
        for (int t = 0; t < count; t++)
        {
            if (lengths[t] == 0 || gradArrays[t].Length == 0 || paramArrays[t].Length == 0) continue;
            total += lengths[t];
            unitCount += (lengths[t] + MultiTensorSegmentElements - 1) / MultiTensorSegmentElements;
        }
        if (ParallelMaxDop <= 1 || total < ParallelThreshold || unitCount <= 1)
        {
            for (int t = 0; t < count; t++)
            {
                if (lengths[t] == 0 || gradArrays[t].Length == 0 || paramArrays[t].Length == 0) continue;
                fixed (float* p = &paramArrays[t][paramOffsets[t]], g = &gradArrays[t][gradOffsets[t]], m = mArrays[t], v = vArrays[t])
                    AdamWUpdateRangeF(p, g, m, v, 0, lengths[t], lr, beta1, beta2, eps, weightDecay, bc1, bc2);
            }
            return;
        }
        // (tensor, start, end) triples.
        var list = units is { } owned && owned.Length >= 3 * unitCount ? owned : (units = new int[3 * unitCount]);
        int u = 0;
        for (int t = 0; t < count; t++)
        {
            int len = lengths[t];
            if (len == 0 || gradArrays[t].Length == 0 || paramArrays[t].Length == 0) continue;
            for (int s = 0; s < len; s += MultiTensorSegmentElements)
            {
                list[u++] = t; list[u++] = s; list[u++] = System.Math.Min(len, s + MultiTensorSegmentElements);
            }
        }
        AiDotNet.Tensors.Helpers.PersistentParallelExecutor.Instance.Execute(unitCount, k =>
        {
            int t = list[3 * k], s = list[3 * k + 1], e = list[3 * k + 2];
            unsafe
            {
                fixed (float* p = &paramArrays[t][paramOffsets[t]], g = &gradArrays[t][gradOffsets[t]], m = mArrays[t], v = vArrays[t])
                    AdamWUpdateRangeF(p, g, m, v, s, e, lr, beta1, beta2, eps, weightDecay, bc1, bc2);
            }
        });
    }

    /// <summary>Single-pass fused AdamW (float) over the element range [start,end).
    /// Folds decoupled weight decay into the Adam update so `param` is read+written
    /// once. SIMD head runs from `start` (8-aligned for every non-final chunk) + a
    /// scalar tail, so it is bit-identical to the whole-tensor serial loop.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void AdamWUpdateRangeF(
        float* param, float* grad, float* m, float* v, int start, int end,
        float lr, float beta1, float beta2, float eps, float weightDecay, float bc1, float bc2)
    {
        float lrAdj = lr / bc1;
        float wdScale = 1f - weightDecay * lr;

        int i = start;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && end - start >= 8)
        {
            var vB1 = Vector256.Create(beta1);
            var v1mB1 = Vector256.Create(1f - beta1);
            var vB2 = Vector256.Create(beta2);
            var v1mB2 = Vector256.Create(1f - beta2);
            var vLr = Vector256.Create(-lrAdj);
            var vEps = Vector256.Create(eps);
            var vBc2Inv = Vector256.Create(1f / bc2);
            var vWd = Vector256.Create(wdScale);
            int simdEnd = start + ((end - start) & ~7);

            for (; i < simdEnd; i += 8)
            {
                var g = Avx.LoadVector256(grad + i);
                var mNew = Fma.MultiplyAdd(vB1, Avx.LoadVector256(m + i), Avx.Multiply(v1mB1, g));
                Avx.Store(m + i, mNew);
                var vNew = Fma.MultiplyAdd(vB2, Avx.LoadVector256(v + i), Avx.Multiply(v1mB2, Avx.Multiply(g, g)));
                Avx.Store(v + i, vNew);
                var vHat = Avx.Multiply(vNew, vBc2Inv);
                var denom = Avx.Add(Avx.Sqrt(vHat), vEps);
                var update = Avx.Divide(mNew, denom);
                var pScaled = Avx.Multiply(Avx.LoadVector256(param + i), vWd);
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, update, pScaled));
            }
        }
#endif
        for (; i < end; i++)
        {
            m[i] = beta1 * m[i] + (1f - beta1) * grad[i];
            v[i] = beta2 * v[i] + (1f - beta2) * grad[i] * grad[i];
            float mHat = m[i] / bc1;
            float vHat = v[i] / bc2;
            float pScaled = param[i] * wdScale;
            param[i] = pScaled - lr * mHat / (MathF.Sqrt(vHat) + eps);
        }
    }

    /// <summary>Multi-tensor (foreach-style) fused AdamW over a LIST of float parameter
    /// tensors — see the double overload. Builds the SIMD constants once, reuses across
    /// every tensor; bit-identical to the per-parameter bc1/bc2 overload.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void AdamWUpdateSimdMulti(
        float[][] paramArrays, float[][] gradArrays, float[][] mArrays, float[][] vArrays,
        int[] lengths, int count,
        float lr, float beta1, float beta2, float eps, float weightDecay, float bc1, float bc2)
    {
        float lrAdj = lr / bc1;
        float wdScale = 1f - weightDecay * lr;
#if NET5_0_OR_GREATER
        bool useSimd = Fma.IsSupported;
        var vB1 = Vector256.Create(beta1);
        var v1mB1 = Vector256.Create(1f - beta1);
        var vB2 = Vector256.Create(beta2);
        var v1mB2 = Vector256.Create(1f - beta2);
        var vLr = Vector256.Create(-lrAdj);
        var vEps = Vector256.Create(eps);
        var vBc2Inv = Vector256.Create(1f / bc2);
        var vWd = Vector256.Create(wdScale);
#endif
        for (int t = 0; t < count; t++)
        {
            int length = lengths[t];
            if (length == 0) continue;
            var pa = paramArrays[t]; var ga = gradArrays[t]; var ma = mArrays[t]; var va = vArrays[t];
            if (pa.Length == 0 || ga.Length == 0) continue;
            fixed (float* param = pa, grad = ga, m = ma, v = va)
            {
                int i = 0;
#if NET5_0_OR_GREATER
                if (useSimd && length >= 8)
                {
                    int simdLen = length & ~7;
                    for (; i < simdLen; i += 8)
                    {
                        var g = Avx.LoadVector256(grad + i);
                        var mNew = Fma.MultiplyAdd(vB1, Avx.LoadVector256(m + i), Avx.Multiply(v1mB1, g));
                        Avx.Store(m + i, mNew);
                        var vNew = Fma.MultiplyAdd(vB2, Avx.LoadVector256(v + i), Avx.Multiply(v1mB2, Avx.Multiply(g, g)));
                        Avx.Store(v + i, vNew);
                        var vHat = Avx.Multiply(vNew, vBc2Inv);
                        var denom = Avx.Add(Avx.Sqrt(vHat), vEps);
                        var update = Avx.Divide(mNew, denom);
                        var pScaled = Avx.Multiply(Avx.LoadVector256(param + i), vWd);
                        Avx.Store(param + i, Fma.MultiplyAdd(vLr, update, pScaled));
                    }
                }
#endif
                for (; i < length; i++)
                {
                    m[i] = beta1 * m[i] + (1f - beta1) * grad[i];
                    v[i] = beta2 * v[i] + (1f - beta2) * grad[i] * grad[i];
                    float mHat = m[i] / bc1;
                    float vHat = v[i] / bc2;
                    float pScaled = param[i] * wdScale;
                    param[i] = pScaled - lr * mHat / (MathF.Sqrt(vHat) + eps);
                }
            }
        }
    }

    /// <summary>Multi-tensor (foreach-style) Adam over a LIST of float parameter tensors —
    /// constants built once, bit-identical to the per-parameter bc1/bc2 Adam overload.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void AdamUpdateSimdMulti(
        float[][] paramArrays, float[][] gradArrays, float[][] mArrays, float[][] vArrays,
        int[] lengths, int count,
        float lr, float beta1, float beta2, float eps, float bc1, float bc2)
    {
        float lrAdj = lr / bc1;
#if NET5_0_OR_GREATER
        bool useSimd = Fma.IsSupported;
        var vB1 = Vector256.Create(beta1);
        var v1mB1 = Vector256.Create(1f - beta1);
        var vB2 = Vector256.Create(beta2);
        var v1mB2 = Vector256.Create(1f - beta2);
        var vLr = Vector256.Create(-lrAdj);
        var vEps = Vector256.Create(eps);
        var vBc2Inv = Vector256.Create(1f / bc2);
#endif
        for (int t = 0; t < count; t++)
        {
            int length = lengths[t];
            if (length == 0) continue;
            var pa = paramArrays[t]; var ga = gradArrays[t]; var ma = mArrays[t]; var va = vArrays[t];
            if (pa.Length == 0 || ga.Length == 0) continue;
            fixed (float* param = pa, grad = ga, m = ma, v = va)
            {
                int i = 0;
#if NET5_0_OR_GREATER
                if (useSimd && length >= 8)
                {
                    int simdLen = length & ~7;
                    for (; i < simdLen; i += 8)
                    {
                        var g = Avx.LoadVector256(grad + i);
                        var mNew = Fma.MultiplyAdd(vB1, Avx.LoadVector256(m + i), Avx.Multiply(v1mB1, g));
                        Avx.Store(m + i, mNew);
                        var vNew = Fma.MultiplyAdd(vB2, Avx.LoadVector256(v + i), Avx.Multiply(v1mB2, Avx.Multiply(g, g)));
                        Avx.Store(v + i, vNew);
                        var vHat = Avx.Multiply(vNew, vBc2Inv);
                        var denom = Avx.Add(Avx.Sqrt(vHat), vEps);
                        var update = Avx.Divide(mNew, denom);
                        Avx.Store(param + i, Fma.MultiplyAdd(vLr, update, Avx.LoadVector256(param + i)));
                    }
                }
#endif
                for (; i < length; i++)
                {
                    m[i] = beta1 * m[i] + (1f - beta1) * grad[i];
                    v[i] = beta2 * v[i] + (1f - beta2) * grad[i] * grad[i];
                    float mHat = m[i] / bc1;
                    float vHat = v[i] / bc2;
                    param[i] -= lr * mHat / (MathF.Sqrt(vHat) + eps);
                }
            }
        }
    }

    /// <summary>AVX2 Adagrad: accum += g^2; param -= lr*g/(sqrt(accum)+eps)</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void AdagradUpdateSimd(
        float* param, float* grad, float* accumSq, int length, float lr, float eps)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vLr = Vector256.Create(-lr);
            var vEps = Vector256.Create(eps);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var g = Avx.LoadVector256(grad + i);
                var acc = Fma.MultiplyAdd(g, g, Avx.LoadVector256(accumSq + i));
                Avx.Store(accumSq + i, acc);
                var update = Avx.Divide(g, Avx.Add(Avx.Sqrt(acc), vEps));
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, update, Avx.LoadVector256(param + i)));
            }
        }
#endif
        for (; i < length; i++)
        {
            accumSq[i] += grad[i] * grad[i];
            param[i] -= lr * grad[i] / (MathF.Sqrt(accumSq[i]) + eps);
        }
    }

    /// <summary>RMSprop with centered variant. Tracks a running mean of gradients g_avg
    /// and uses the variance estimate v − g_avg² in the denominator (Graves, 2013):
    ///   g_avg = ρ·g_avg + (1−ρ)·g
    ///   v     = ρ·v + (1−ρ)·g²
    ///   denom = sqrt(v − g_avg²) + eps
    /// Falls back to plain RMSprop when <paramref name="gradAvg"/> is <c>null</c>.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void RMSpropCenteredUpdate(
        float* param, float* grad, float* v, float* gradAvg, int length,
        float lr, float rho, float eps)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vRho = Vector256.Create(rho);
            var v1mRho = Vector256.Create(1f - rho);
            var vNegLr = Vector256.Create(-lr);
            var vEps = Vector256.Create(eps);
            var vZero = Vector256<float>.Zero;
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var g = Avx.LoadVector256(grad + i);
                // ((1-rho)*g)*g, the scalar tail's order: squaring g first overflows a decade sooner.
                var vNew = Fma.MultiplyAdd(vRho, Avx.LoadVector256(v + i), Avx.Multiply(Avx.Multiply(v1mRho, g), g));
                Avx.Store(v + i, vNew);
                var gAvgNew = Fma.MultiplyAdd(vRho, Avx.LoadVector256(gradAvg + i), Avx.Multiply(v1mRho, g));
                Avx.Store(gradAvg + i, gAvgNew);
                var variance = Avx.Max(Fma.MultiplyAddNegated(gAvgNew, gAvgNew, vNew), vZero);
                var update = Avx.Divide(g, Avx.Add(Avx.Sqrt(variance), vEps));
                Avx.Store(param + i, Fma.MultiplyAdd(vNegLr, update, Avx.LoadVector256(param + i)));
            }
        }
#endif
        for (; i < length; i++)
        {
            v[i] = rho * v[i] + (1f - rho) * grad[i] * grad[i];
            gradAvg[i] = rho * gradAvg[i] + (1f - rho) * grad[i];
            float variance = v[i] - gradAvg[i] * gradAvg[i];
            // Numerical safety: variance can be slightly negative due to FP error.
            if (variance < 0f) variance = 0f;
            param[i] -= lr * grad[i] / (MathF.Sqrt(variance) + eps);
        }
    }

    /// <summary>AVX2 RMSprop: v = rho*v + (1-rho)*g^2; param -= lr*g/(sqrt(v)+eps)</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void RMSpropUpdateSimd(
        float* param, float* grad, float* v, int length,
        float lr, float rho, float eps)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vRho = Vector256.Create(rho);
            var v1mRho = Vector256.Create(1f - rho);
            var vLr = Vector256.Create(-lr);
            var vEps = Vector256.Create(eps);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var g = Avx.LoadVector256(grad + i);
                var vNew = Fma.MultiplyAdd(vRho, Avx.LoadVector256(v + i), Avx.Multiply(v1mRho, Avx.Multiply(g, g)));
                Avx.Store(v + i, vNew);
                var update = Avx.Divide(g, Avx.Add(Avx.Sqrt(vNew), vEps));
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, update, Avx.LoadVector256(param + i)));
            }
        }
#endif
        for (; i < length; i++)
        {
            v[i] = rho * v[i] + (1f - rho) * grad[i] * grad[i];
            param[i] -= lr * grad[i] / (MathF.Sqrt(v[i]) + eps);
        }
    }

    /// <summary>
    /// Generalized AVX2 RMSprop supporting TensorFlow 1's <c>RMSPropOptimizer</c> (<c>epsilonInsideRoot=true</c>,
    /// <c>momentum&gt;0</c>, <c>velocityIncludesLearningRate=true</c>) and PyTorch's <c>RMSprop(momentum=...)</c>:
    /// <c>v = rho*v + (1-rho)*g^2</c>, <c>d = epsilonInsideRoot ? sqrt(v + eps) : sqrt(v) + eps</c>, then either
    /// plain update (<c>momentum == 0</c>), TF velocity (<c>m = mu*m + lr*g/d; p -= m</c>), or PyTorch velocity
    /// (<c>m = mu*m + g/d; p -= lr*m</c>).
    /// </summary>
    [MethodImpl(HotInline)]
    internal static unsafe void RMSpropUpdateSimd(
        float* param, float* grad, float* v, float* m, int length,
        float lr, float rho, float eps, float momentum,
        bool epsilonInsideRoot, bool velocityIncludesLearningRate)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vRho = Vector256.Create(rho);
            var v1mRho = Vector256.Create(1f - rho);
            var vLr = Vector256.Create(lr);
            var vNegLr = Vector256.Create(-lr);
            var vEps = Vector256.Create(eps);
            var vMom = Vector256.Create(momentum);
            int simdLen = length & ~7;
            if (momentum == 0f)
            {
                for (; i < simdLen; i += 8)
                {
                    var g = Avx.LoadVector256(grad + i);
                    var vNew = Fma.MultiplyAdd(vRho, Avx.LoadVector256(v + i), Avx.Multiply(Avx.Multiply(v1mRho, g), g));
                    Avx.Store(v + i, vNew);
                    var denom = epsilonInsideRoot ? Avx.Sqrt(Avx.Add(vNew, vEps)) : Avx.Add(Avx.Sqrt(vNew), vEps);
                    var update = Avx.Divide(g, denom);
                    Avx.Store(param + i, Fma.MultiplyAdd(vNegLr, update, Avx.LoadVector256(param + i)));
                }
            }
            else if (velocityIncludesLearningRate)
            {
                for (; i < simdLen; i += 8)
                {
                    var g = Avx.LoadVector256(grad + i);
                    var vNew = Fma.MultiplyAdd(vRho, Avx.LoadVector256(v + i), Avx.Multiply(Avx.Multiply(v1mRho, g), g));
                    Avx.Store(v + i, vNew);
                    var denom = epsilonInsideRoot ? Avx.Sqrt(Avx.Add(vNew, vEps)) : Avx.Add(Avx.Sqrt(vNew), vEps);
                    var step = Avx.Divide(Avx.Multiply(vLr, g), denom);
                    var mNew = Fma.MultiplyAdd(vMom, Avx.LoadVector256(m + i), step);
                    Avx.Store(m + i, mNew);
                    Avx.Store(param + i, Avx.Subtract(Avx.LoadVector256(param + i), mNew));
                }
            }
            else
            {
                for (; i < simdLen; i += 8)
                {
                    var g = Avx.LoadVector256(grad + i);
                    var vNew = Fma.MultiplyAdd(vRho, Avx.LoadVector256(v + i), Avx.Multiply(Avx.Multiply(v1mRho, g), g));
                    Avx.Store(v + i, vNew);
                    var denom = epsilonInsideRoot ? Avx.Sqrt(Avx.Add(vNew, vEps)) : Avx.Add(Avx.Sqrt(vNew), vEps);
                    var mNew = Fma.MultiplyAdd(vMom, Avx.LoadVector256(m + i), Avx.Divide(g, denom));
                    Avx.Store(m + i, mNew);
                    Avx.Store(param + i, Fma.MultiplyAdd(vNegLr, mNew, Avx.LoadVector256(param + i)));
                }
            }
        }
#endif
        if (momentum == 0f)
        {
            for (; i < length; i++)
            {
                v[i] = rho * v[i] + (1f - rho) * grad[i] * grad[i];
                float denom = epsilonInsideRoot ? MathF.Sqrt(v[i] + eps) : (MathF.Sqrt(v[i]) + eps);
                param[i] -= lr * grad[i] / denom;
            }
        }
        else if (velocityIncludesLearningRate)
        {
            for (; i < length; i++)
            {
                v[i] = rho * v[i] + (1f - rho) * grad[i] * grad[i];
                float denom = epsilonInsideRoot ? MathF.Sqrt(v[i] + eps) : (MathF.Sqrt(v[i]) + eps);
                m[i] = momentum * m[i] + (lr * grad[i]) / denom;
                param[i] -= m[i];
            }
        }
        else
        {
            for (; i < length; i++)
            {
                v[i] = rho * v[i] + (1f - rho) * grad[i] * grad[i];
                float denom = epsilonInsideRoot ? MathF.Sqrt(v[i] + eps) : (MathF.Sqrt(v[i]) + eps);
                m[i] = momentum * m[i] + grad[i] / denom;
                param[i] -= lr * m[i];
            }
        }
    }

    /// <summary>AVX2 Lion: sign-based optimizer (Chen et al., 2023)</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void LionUpdateSimd(
        float* param, float* grad, float* m, int length,
        float lr, float beta1, float beta2, float weightDecay)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        // The momentum blend below is Fma.MultiplyAdd: Avx alone (kept on with AVX2/FMA switched off) threw.
        if (Avx.IsSupported && Fma.IsSupported && length >= 8)
        {
            var vB1 = Vector256.Create(beta1);
            var v1mB1 = Vector256.Create(1f - beta1);
            var vB2 = Vector256.Create(beta2);
            var v1mB2 = Vector256.Create(1f - beta2);
            var vLr = Vector256.Create(lr);
            var vWd = Vector256.Create(weightDecay);
            var zero = Vector256<float>.Zero;
            var one = Vector256.Create(1f);
            var negOne = Vector256.Create(-1f);
            int simdLen = length & ~7;

            for (; i < simdLen; i += 8)
            {
                var g = Avx.LoadVector256(grad + i);
                var mOld = Avx.LoadVector256(m + i);
                var c = Fma.MultiplyAdd(vB1, mOld, Avx.Multiply(v1mB1, g));
                var signPos = Avx.Compare(c, zero, FloatComparisonMode.OrderedGreaterThanSignaling);
                var signNeg = Avx.Compare(c, zero, FloatComparisonMode.OrderedLessThanSignaling);
                var signC = Avx.BlendVariable(zero, one, signPos);
                signC = Avx.BlendVariable(signC, negOne, signNeg);
                var p = Avx.LoadVector256(param + i);
                var update = Avx.Add(signC, Avx.Multiply(vWd, p));
                Avx.Store(param + i, Fma.MultiplyAddNegated(vLr, update, p));
                Avx.Store(m + i, Fma.MultiplyAdd(vB2, mOld, Avx.Multiply(v1mB2, g)));
            }
        }
#endif
        for (; i < length; i++)
        {
            float c = beta1 * m[i] + (1f - beta1) * grad[i];
            float signC = c > 0f ? 1f : (c < 0f ? -1f : 0f);
            param[i] -= lr * (signC + weightDecay * param[i]);
            m[i] = beta2 * m[i] + (1f - beta2) * grad[i];
        }
    }

    /// <summary>AVX2 AdaMax: Adam variant with infinity norm (max instead of L2).
    /// Caller-supplied <paramref name="eps"/> matches PyTorch <c>torch.optim.Adamax(eps=)</c>.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void AdaMaxUpdateSimd(
        float* param, float* grad, float* m, float* u, int length,
        float lr, float beta1, float beta2, float eps, int step)
    {
        float bc1 = 1f - MathF.Pow(beta1, step);
        float lrAdj = lr / bc1;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vB1 = Vector256.Create(beta1);
            var v1mB1 = Vector256.Create(1f - beta1);
            var vB2 = Vector256.Create(beta2);
            var vLr = Vector256.Create(-lrAdj);
            var vEps = Vector256.Create(eps);
            var signMask = Vector256.Create(0x7FFFFFFFu).AsSingle(); // abs mask
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var g = Avx.LoadVector256(grad + i);
                var mNew = Fma.MultiplyAdd(vB1, Avx.LoadVector256(m + i), Avx.Multiply(v1mB1, g));
                Avx.Store(m + i, mNew);
                var absG = Avx.And(g, signMask);
                var uScaled = Avx.Multiply(vB2, Avx.LoadVector256(u + i));
                var uNew = Avx.Max(uScaled, absG);
                Avx.Store(u + i, uNew);
                var update = Avx.Divide(mNew, Avx.Add(uNew, vEps));
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, update, Avx.LoadVector256(param + i)));
            }
        }
#endif
        for (; i < length; i++)
        {
            m[i] = beta1 * m[i] + (1f - beta1) * grad[i];
            u[i] = MathF.Max(beta2 * u[i], MathF.Abs(grad[i]));
            float mHat = m[i] / bc1;
            param[i] -= lr * mHat / (u[i] + eps);
        }
    }

    /// <summary>
    /// Rescales the learning rate and epsilon so the bias-corrected AMSGrad kernels compute the UNCORRECTED update
    /// (Reddi et al. 2018, Algorithm 2). The corrected kernel computes lr*(m/bc1)/(sqrt(vMax/bc2)+eps); with
    /// lr' = lr*bc1/sqrt(bc2) and eps' = eps/sqrt(bc2) that is exactly lr*m/(sqrt(vMax)+eps). This keeps one kernel
    /// per backend (CPU and every GPU) instead of a second shader variant. L2 decay is folded into the gradient
    /// before the kernel and decoupled decay is applied with the unscaled rate, so neither is affected.
    /// <para>
    /// <paramref name="exactBeta1"/>/<paramref name="exactBeta2"/> are the caller's betas before float narrowing.
    /// The kernels weight each gradient by 1 - beta computed from the narrowed beta (1 - (float)0.999 is 0.00099998713,
    /// not 0.001). Bias correction divides that error out, but the uncorrected update keeps it, so with the exact
    /// betas m and vMax are rescaled by c1 = (1 - beta1)/(1 - (float)beta1) and c2 = (1 - beta2)/(1 - (float)beta2):
    /// both moments are linear in those coefficients (the decay factors are unchanged), so lr·c1/sqrt(c2) and
    /// eps/sqrt(c2) give the exact-coefficient update.
    /// </para>
    /// </summary>
    internal static void ToUncorrectedAmsgrad(ref float lr, ref float eps, float beta1, float beta2, int step,
        double? exactBeta1 = null, double? exactBeta2 = null)
    {
        double scaledLr = lr, scaledEps = eps;
        ToUncorrectedAmsgrad(ref scaledLr, ref scaledEps, beta1, beta2, step, exactBeta1, exactBeta2);
        lr = (float)scaledLr;
        eps = (float)scaledEps;
    }

    /// <inheritdoc cref="ToUncorrectedAmsgrad(ref float, ref float, float, float, int, double?, double?)"/>
    internal static void ToUncorrectedAmsgrad(ref double lr, ref double eps, double beta1, double beta2, int step,
        double? exactBeta1 = null, double? exactBeta2 = null)
    {
        double bc1 = 1.0 - System.Math.Pow(beta1, step);
        double sqrtBc2 = System.Math.Sqrt(1.0 - System.Math.Pow(beta2, step));
        double c1 = exactBeta1 is double e1 ? (1.0 - e1) / (1.0 - beta1) : 1.0;
        double sqrtC2 = exactBeta2 is double e2 ? System.Math.Sqrt((1.0 - e2) / (1.0 - beta2)) : 1.0;
        lr = lr * bc1 * c1 / (sqrtBc2 * sqrtC2);
        eps = eps / (sqrtBc2 * sqrtC2);
    }
    /// <summary>AVX2 AMSGrad: Adam with max of past squared gradients</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void AMSGradUpdateSimd(
        float* param, float* grad, float* m, float* v, float* vMax, int length,
        float lr, float beta1, float beta2, float eps, int step)
    {
        float bc1 = 1f - MathF.Pow(beta1, step);
        float bc2 = 1f - MathF.Pow(beta2, step);
        float lrAdj = lr / bc1;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vB1 = Vector256.Create(beta1);
            var v1mB1 = Vector256.Create(1f - beta1);
            var vB2 = Vector256.Create(beta2);
            var v1mB2 = Vector256.Create(1f - beta2);
            var vLr = Vector256.Create(-lrAdj);
            var vEps = Vector256.Create(eps);
            var vBc2Inv = Vector256.Create(1f / bc2);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var g = Avx.LoadVector256(grad + i);
                var mNew = Fma.MultiplyAdd(vB1, Avx.LoadVector256(m + i), Avx.Multiply(v1mB1, g));
                Avx.Store(m + i, mNew);
                var vNew = Fma.MultiplyAdd(vB2, Avx.LoadVector256(v + i), Avx.Multiply(v1mB2, Avx.Multiply(g, g)));
                Avx.Store(v + i, vNew);
                var vmNew = Avx.Max(Avx.LoadVector256(vMax + i), vNew);
                Avx.Store(vMax + i, vmNew);
                var vMaxHat = Avx.Multiply(vmNew, vBc2Inv);
                var denom = Avx.Add(Avx.Sqrt(vMaxHat), vEps);
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, Avx.Divide(mNew, denom), Avx.LoadVector256(param + i)));
            }
        }
#endif
        for (; i < length; i++)
        {
            m[i] = beta1 * m[i] + (1f - beta1) * grad[i];
            v[i] = beta2 * v[i] + (1f - beta2) * grad[i] * grad[i];
            vMax[i] = MathF.Max(vMax[i], v[i]);
            float mHat = m[i] / bc1;
            float vMaxHat = vMax[i] / bc2;
            param[i] -= lr * mHat / (MathF.Sqrt(vMaxHat) + eps);
        }
    }

    /// <summary>AVX2 AMSGrad (double): Adam with max of past squared gradients.
    /// Mirrors the float <see cref="AMSGradUpdateSimd(float*,float*,float*,float*,float*,int,float,float,float,float,int)"/>
    /// exactly so a double-precision CompiledTrainingPlan keeps the same
    /// non-increasing-denominator guarantee (Reddi, Kale, Kumar 2018) that the
    /// FeedForwardNeuralNetwork default relies on (drift fix, AiDotNet #1332).</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void AMSGradUpdateSimd(
        double* param, double* grad, double* m, double* v, double* vMax, int length,
        double lr, double beta1, double beta2, double eps, int step)
    {
        double bc1 = 1.0 - System.Math.Pow(beta1, step);
        double bc2 = 1.0 - System.Math.Pow(beta2, step);
        double lrAdj = lr / bc1;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 4)
        {
            var vB1 = Vector256.Create(beta1);
            var v1mB1 = Vector256.Create(1.0 - beta1);
            var vB2 = Vector256.Create(beta2);
            var v1mB2 = Vector256.Create(1.0 - beta2);
            var vLr = Vector256.Create(-lrAdj);
            var vEps = Vector256.Create(eps);
            var vBc2Inv = Vector256.Create(1.0 / bc2);
            int simdLen = length & ~3;
            for (; i < simdLen; i += 4)
            {
                var g = Avx.LoadVector256(grad + i);
                var mNew = Fma.MultiplyAdd(vB1, Avx.LoadVector256(m + i), Avx.Multiply(v1mB1, g));
                Avx.Store(m + i, mNew);
                var vNew = Fma.MultiplyAdd(vB2, Avx.LoadVector256(v + i), Avx.Multiply(v1mB2, Avx.Multiply(g, g)));
                Avx.Store(v + i, vNew);
                var vmNew = Avx.Max(Avx.LoadVector256(vMax + i), vNew);
                Avx.Store(vMax + i, vmNew);
                var vMaxHat = Avx.Multiply(vmNew, vBc2Inv);
                var denom = Avx.Add(Avx.Sqrt(vMaxHat), vEps);
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, Avx.Divide(mNew, denom), Avx.LoadVector256(param + i)));
            }
        }
#endif
        for (; i < length; i++)
        {
            m[i] = beta1 * m[i] + (1.0 - beta1) * grad[i];
            v[i] = beta2 * v[i] + (1.0 - beta2) * grad[i] * grad[i];
            vMax[i] = System.Math.Max(vMax[i], v[i]);
            double mHat = m[i] / bc1;
            double vMaxHat = vMax[i] / bc2;
            param[i] -= lr * mHat / (System.Math.Sqrt(vMaxHat) + eps);
        }
    }

    /// <summary>AVX2 Nadam: Adam with Nesterov momentum</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void NadamUpdateSimd(
        float* param, float* grad, float* m, float* v, int length,
        float lr, float beta1, float beta2, float eps, int step)
    {
        float bc1 = 1f - MathF.Pow(beta1, step);
        float bc2 = 1f - MathF.Pow(beta2, step);
        float bc1Next = 1f - MathF.Pow(beta1, step + 1);
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vB1 = Vector256.Create(beta1);
            var v1mB1 = Vector256.Create(1f - beta1);
            var vB2 = Vector256.Create(beta2);
            var v1mB2 = Vector256.Create(1f - beta2);
            var vLr = Vector256.Create(-lr);
            var vEps = Vector256.Create(eps);
            var vBc1Inv = Vector256.Create(1f / bc1);
            var vBc2Inv = Vector256.Create(1f / bc2);
            var vBc1NextInv = Vector256.Create(1f / bc1Next);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var g = Avx.LoadVector256(grad + i);
                var mNew = Fma.MultiplyAdd(vB1, Avx.LoadVector256(m + i), Avx.Multiply(v1mB1, g));
                Avx.Store(m + i, mNew);
                var vNew = Fma.MultiplyAdd(vB2, Avx.LoadVector256(v + i), Avx.Multiply(v1mB2, Avx.Multiply(g, g)));
                Avx.Store(v + i, vNew);
                var vHat = Avx.Multiply(vNew, vBc2Inv);
                // Dozat (2016) Alg. 8: momentum term / (1 - b1^(t+1)), gradient term / (1 - b1^t).
                // These were swapped.
                var mNesterovMom = Avx.Multiply(mNew, vBc1NextInv);
                var mNesterov = Avx.Add(Avx.Multiply(vB1, mNesterovMom), Avx.Multiply(Avx.Multiply(v1mB1, g), vBc1Inv));
                var denom = Avx.Add(Avx.Sqrt(vHat), vEps);
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, Avx.Divide(mNesterov, denom), Avx.LoadVector256(param + i)));
            }
        }
#endif
        for (; i < length; i++)
        {
            m[i] = beta1 * m[i] + (1f - beta1) * grad[i];
            v[i] = beta2 * v[i] + (1f - beta2) * grad[i] * grad[i];
            float vHat = v[i] / bc2;
            // Dozat (2016) Alg. 8: momentum term / (1 - b1^(t+1)), gradient term / (1 - b1^t).
            float mNesterov = beta1 * (m[i] / bc1Next) + (1f - beta1) * grad[i] / bc1;
            param[i] -= lr * mNesterov / (MathF.Sqrt(vHat) + eps);
        }
    }

    /// <summary>AVX2 AdaDelta. Matches torch.optim.Adadelta:
    ///   v_t = ρ·v_{t-1} + (1-ρ)·g²
    ///   Δx  = √(u_{t-1}+eps) / √(v_t+eps) · g          (scale-free magnitude)
    ///   u_t = ρ·u_{t-1} + (1-ρ)·Δx²                     (accumulator tracks unscaled Δx)
    ///   p   ← p - lr · Δx
    /// The lr scaling is applied only on the final parameter write so that the
    /// running-RMS-of-updates accumulator remains scale-invariant. This makes
    /// param-group LR overrides and LR schedulers actually take effect.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void AdaDeltaUpdateSimd(
        float* param, float* grad, float* accumGrad, float* accumUpdate, int length,
        float lr, float rho, float eps)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vRho = Vector256.Create(rho);
            var v1mRho = Vector256.Create(1f - rho);
            var vEps = Vector256.Create(eps);
            var vLr = Vector256.Create(lr);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var g = Avx.LoadVector256(grad + i);
                var ag = Fma.MultiplyAdd(vRho, Avx.LoadVector256(accumGrad + i), Avx.Multiply(v1mRho, Avx.Multiply(g, g)));
                Avx.Store(accumGrad + i, ag);
                var rmsGrad = Avx.Sqrt(Avx.Add(ag, vEps));
                var rmsUpd = Avx.Sqrt(Avx.Add(Avx.LoadVector256(accumUpdate + i), vEps));
                // Δx magnitude (unscaled by lr); negative because we descend.
                var deltaX = Avx.Subtract(Vector256<float>.Zero, Avx.Multiply(Avx.Divide(rmsUpd, rmsGrad), g));
                var au = Fma.MultiplyAdd(vRho, Avx.LoadVector256(accumUpdate + i), Avx.Multiply(v1mRho, Avx.Multiply(deltaX, deltaX)));
                Avx.Store(accumUpdate + i, au);
                // Apply lr scaling only on the parameter write.
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, deltaX, Avx.LoadVector256(param + i)));
            }
        }
#endif
        for (; i < length; i++)
        {
            accumGrad[i] = rho * accumGrad[i] + (1f - rho) * grad[i] * grad[i];
            float rmsGrad = MathF.Sqrt(accumGrad[i] + eps);
            float rmsUpdate = MathF.Sqrt(accumUpdate[i] + eps);
            float deltaX = -(rmsUpdate / rmsGrad) * grad[i];
            accumUpdate[i] = rho * accumUpdate[i] + (1f - rho) * deltaX * deltaX;
            param[i] += lr * deltaX;
        }
    }

    /// <summary>AVX2 LARS: Layer-wise Adaptive Rate Scaling (You, Gitman &amp; Ginsburg, 2017, Algorithm 1).
    /// <code>
    /// local_lr = lr * trust * ||w|| / (||g|| + wd*||w|| + eps)
    /// v        = momentum*v + local_lr*(g + wd*w)
    /// w       -= v
    /// </code></summary>
    /// <remarks>
    /// <para>
    /// Three details separate this from "SGD-with-momentum at a rescaled learning rate", and getting any of
    /// them wrong changes training rather than breaking it:
    /// </para>
    /// <list type="number">
    /// <item><description>
    /// The trust ratio is recomputed every step from the current norms, so <c>local_lr</c> is a different
    /// number each step. That makes it wrong to leave the rate outside the velocity: <c>v = m*v + g</c>
    /// followed by <c>w -= local_lr*v</c> re-scales the ENTIRE accumulated history by whatever the ratio
    /// happens to be now, whereas the paper scales each gradient by the rate that was current when it
    /// arrived. The two agree only if the trust ratio never moves, which is exactly what LARS exists to
    /// avoid.
    /// </description></item>
    /// <item><description>
    /// Weight decay appears twice and means different things: inside the ratio's denominator it bounds the
    /// step, and inside the velocity it is the actual decay applied to the weights. Folding it into only
    /// one of the two leaves the other behaviour missing.
    /// </description></item>
    /// <item><description>
    /// The <c>eps</c> guard is a floor on the denominator, and a layer whose weights or gradients are
    /// smaller than it falls back to the unscaled base rate — a trust ratio computed from a numerically
    /// zero norm is noise, and for a freshly zero-initialised bias vector it is 0/0.
    /// </description></item>
    /// </list>
    /// </remarks>
    [MethodImpl(HotInline)]
    internal static unsafe void LARSUpdateSimd(
        float* param, float* grad, float* velocity, int length,
        float lr, float momentum, float weightDecay, float trustCoeff, float eps)
    {
        // Compute layer-wise norms with AVX2
        float paramNorm = 0f, gradNorm = 0f;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var pAcc = Vector256<float>.Zero;
            var gAcc = Vector256<float>.Zero;
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var p = Avx.LoadVector256(param + i);
                var g = Avx.LoadVector256(grad + i);
                pAcc = Fma.MultiplyAdd(p, p, pAcc);
                gAcc = Fma.MultiplyAdd(g, g, gAcc);
            }
            paramNorm = SimdKernels.HorizontalSum(pAcc);
            gradNorm = SimdKernels.HorizontalSum(gAcc);
        }
#endif
        for (; i < length; i++)
        {
            paramNorm += param[i] * param[i];
            gradNorm += grad[i] * grad[i];
        }
        paramNorm = MathF.Sqrt(paramNorm);
        gradNorm = MathF.Sqrt(gradNorm);

        // Trust ratio. A layer with a numerically zero weight or gradient norm keeps the base rate. The > 0 tests keep
        // that true at eps = 0, where 0 >= 0 would take the ratio 0 / 0 (as the reference LARS applies it only to
        // positive norms).
        float localLr = lr;
        if (paramNorm >= eps && gradNorm >= eps && paramNorm > 0f && gradNorm > 0f)
            localLr = lr * trustCoeff * paramNorm / (gradNorm + weightDecay * paramNorm + eps);

        // v = momentum*v + local_lr*(g + wd*w);  w -= v
        i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vMomentum = Vector256.Create(momentum);
            var vLocalLr = Vector256.Create(localLr);
            var vWd = Vector256.Create(weightDecay);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var p = Avx.LoadVector256(param + i);
                var g = Fma.MultiplyAdd(vWd, p, Avx.LoadVector256(grad + i));
                var v = Fma.MultiplyAdd(vMomentum, Avx.LoadVector256(velocity + i), Avx.Multiply(vLocalLr, g));
                Avx.Store(velocity + i, v);
                Avx.Store(param + i, Avx.Subtract(p, v));
            }
        }
#endif
        for (; i < length; i++)
        {
            float g = grad[i] + weightDecay * param[i];
            velocity[i] = momentum * velocity[i] + localLr * g;
            param[i] -= velocity[i];
        }
    }

    /// <summary>AVX2 LAMB: Layer-wise Adaptive Moments (LARS + Adam)</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void LAMBUpdateSimd(
        float* param, float* grad, float* m, float* v, int length,
        float lr, float beta1, float beta2, float eps, float weightDecay, int step,
        float maxTrustRatio = 0f, bool biasCorrection = true)
    {
        // biasCorrection = false runs the bias-uncorrected variant (You et al., 2020, Alg. 2 without step 7).
        float bc1 = biasCorrection ? 1f - MathF.Pow(beta1, step) : 1f;
        float bc2 = biasCorrection ? 1f - MathF.Pow(beta2, step) : 1f;

        // Pass 1: update moments + compute param norm (AVX2)
        float paramNormSq = 0f;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vB1 = Vector256.Create(beta1);
            var v1mB1 = Vector256.Create(1f - beta1);
            var vB2 = Vector256.Create(beta2);
            var v1mB2 = Vector256.Create(1f - beta2);
            var pNormAcc = Vector256<float>.Zero;
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var g = Avx.LoadVector256(grad + i);
                var p = Avx.LoadVector256(param + i);
                Avx.Store(m + i, Fma.MultiplyAdd(vB1, Avx.LoadVector256(m + i), Avx.Multiply(v1mB1, g)));
                Avx.Store(v + i, Fma.MultiplyAdd(vB2, Avx.LoadVector256(v + i), Avx.Multiply(v1mB2, Avx.Multiply(g, g))));
                pNormAcc = Fma.MultiplyAdd(p, p, pNormAcc);
            }
            paramNormSq = SimdKernels.HorizontalSum(pNormAcc);
        }
#endif
        for (; i < length; i++)
        {
            m[i] = beta1 * m[i] + (1f - beta1) * grad[i];
            v[i] = beta2 * v[i] + (1f - beta2) * grad[i] * grad[i];
            paramNormSq += param[i] * param[i];
        }
        float paramNorm = MathF.Sqrt(paramNormSq);

        // Pass 2: compute update norm
        float updateNormSq = 0f;
        for (i = 0; i < length; i++)
        {
            float mHat = m[i] / bc1;
            float vHat = v[i] / bc2;
            float update = mHat / (MathF.Sqrt(vHat) + eps) + weightDecay * param[i];
            updateNormSq += update * update;
        }
        float updateNorm = MathF.Sqrt(updateNormSq);

        // Trust ratio + apply update
        float trustRatio = (paramNorm > 0f && updateNorm > 0f) ? paramNorm / updateNorm : 1f;
        // Optional upper clip of the layer-wise trust ratio (<= 0 disables it), as the eager optimizer applies.
        if (maxTrustRatio > 0f && trustRatio > maxTrustRatio) trustRatio = maxTrustRatio;
        float effectiveLr = lr * trustRatio;
        i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vLr = Vector256.Create(-effectiveLr);
            var vEps = Vector256.Create(eps);
            var vWd = Vector256.Create(weightDecay);
            var vBc1Inv = Vector256.Create(1f / bc1);
            var vBc2Inv = Vector256.Create(1f / bc2);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var mHat = Avx.Multiply(Avx.LoadVector256(m + i), vBc1Inv);
                var vHat = Avx.Multiply(Avx.LoadVector256(v + i), vBc2Inv);
                var adamUpdate = Avx.Divide(mHat, Avx.Add(Avx.Sqrt(vHat), vEps));
                var p = Avx.LoadVector256(param + i);
                var fullUpdate = Avx.Add(adamUpdate, Avx.Multiply(vWd, p));
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, fullUpdate, p));
            }
        }
#endif
        for (; i < length; i++)
        {
            float mHat = m[i] / bc1;
            float vHat = v[i] / bc2;
            float update = mHat / (MathF.Sqrt(vHat) + eps) + weightDecay * param[i];
            param[i] -= effectiveLr * update;
        }
    }

    /// <summary>AVX2 RAdam: Rectified Adam (Liu et al., 2020).
    /// Variance-rectification: when ρ_t > 4, use the corrected adaptive term;
    /// otherwise fall back to plain SGD-like momentum step.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void RAdamUpdateSimd(
        float* param, float* grad, float* m, float* v, int length,
        float lr, float beta1, float beta2, float eps, int step)
    {
        // These are PER-STEP scalars, not per-element, so double costs nothing measurable and buys real
        // accuracy where it matters most. In float, rho_t carries ~0.4% error (at beta2 = 0.999, step 3:
        // 3.0112 against a true 2.9987), and r_t depends on sqrt(rho_t - 4) — a term that is near ZERO on
        // the first rectified step, so that relative error is amplified rather than damped. Measured
        // against AiDotNet's eager RAdam, which computes these in double, the float version diverged by
        // 2.4e-3 after 40 steps versus a 6e-7 float-ordering control: a real trajectory difference, not
        // rounding.
        double bc1d = 1.0 - Math.Pow(beta1, step);
        double bc2d = 1.0 - Math.Pow(beta2, step);
        double rhoInfd = 2.0 / (1.0 - beta2) - 1.0;
        double rhoTd = rhoInfd - 2.0 * step * Math.Pow(beta2, step) / bc2d;
        bool rectified = rhoTd > 4.0;
        float bc1 = (float)bc1d;
        float bc2 = (float)bc2d;
        float rt = rectified
            ? (float)Math.Sqrt(((rhoTd - 4.0) * (rhoTd - 2.0) * rhoInfd) /
                               ((rhoInfd - 4.0) * (rhoInfd - 2.0) * rhoTd))
            : 0f;

        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vB1 = Vector256.Create(beta1);
            var v1mB1 = Vector256.Create(1f - beta1);
            var vB2 = Vector256.Create(beta2);
            var v1mB2 = Vector256.Create(1f - beta2);
            var vBc1Inv = Vector256.Create(1f / bc1);
            int simdLen = length & ~7;

            if (rectified)
            {
                var vBc2Inv = Vector256.Create(1f / bc2);
                var vEps = Vector256.Create(eps);
                var vLr = Vector256.Create(-lr * rt);
                for (; i < simdLen; i += 8)
                {
                    var g = Avx.LoadVector256(grad + i);
                    var mNew = Fma.MultiplyAdd(vB1, Avx.LoadVector256(m + i), Avx.Multiply(v1mB1, g));
                    Avx.Store(m + i, mNew);
                    var vNew = Fma.MultiplyAdd(vB2, Avx.LoadVector256(v + i), Avx.Multiply(v1mB2, Avx.Multiply(g, g)));
                    Avx.Store(v + i, vNew);
                    var mHat = Avx.Multiply(mNew, vBc1Inv);
                    var vHat = Avx.Multiply(vNew, vBc2Inv);
                    var denom = Avx.Add(Avx.Sqrt(vHat), vEps);
                    Avx.Store(param + i, Fma.MultiplyAdd(vLr, Avx.Divide(mHat, denom), Avx.LoadVector256(param + i)));
                }
            }
            else
            {
                var vLr = Vector256.Create(-lr);
                for (; i < simdLen; i += 8)
                {
                    var g = Avx.LoadVector256(grad + i);
                    var mNew = Fma.MultiplyAdd(vB1, Avx.LoadVector256(m + i), Avx.Multiply(v1mB1, g));
                    Avx.Store(m + i, mNew);
                    var vNew = Fma.MultiplyAdd(vB2, Avx.LoadVector256(v + i), Avx.Multiply(v1mB2, Avx.Multiply(g, g)));
                    Avx.Store(v + i, vNew);
                    var mHat = Avx.Multiply(mNew, vBc1Inv);
                    Avx.Store(param + i, Fma.MultiplyAdd(vLr, mHat, Avx.LoadVector256(param + i)));
                }
            }
        }
#endif
        for (; i < length; i++)
        {
            m[i] = beta1 * m[i] + (1f - beta1) * grad[i];
            v[i] = beta2 * v[i] + (1f - beta2) * grad[i] * grad[i];
            float mHat = m[i] / bc1;
            if (rectified)
            {
                float vHat = v[i] / bc2;
                param[i] -= lr * rt * mHat / (MathF.Sqrt(vHat) + eps);
            }
            else
            {
                param[i] -= lr * mHat;
            }
        }
    }

    /// <summary>SparseAdam: Adam restricted to indices with non-zero gradients.
    /// Caller supplies <paramref name="indices"/> (compact view) of length <paramref name="nnz"/>;
    /// <paramref name="values"/> are the corresponding gradient values. Only those
    /// (param, m, v) entries are updated; bias correction uses <paramref name="step"/>.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void SparseAdamUpdate(
        float* param, int* indices, float* values, float* m, float* v, int nnz,
        float lr, float beta1, float beta2, float eps, int step)
    {
        float bc1 = 1f - MathF.Pow(beta1, step);
        float bc2 = 1f - MathF.Pow(beta2, step);
        float lrAdj = lr / bc1;
        float bc2Inv = 1f / bc2;
        for (int k = 0; k < nnz; k++)
        {
            int idx = indices[k];
            float g = values[k];
            float mNew = beta1 * m[idx] + (1f - beta1) * g;
            float vNew = beta2 * v[idx] + (1f - beta2) * g * g;
            m[idx] = mNew;
            v[idx] = vNew;
            float vHat = vNew * bc2Inv;
            param[idx] -= lrAdj * mNew / (MathF.Sqrt(vHat) + eps);
        }
    }

    // ----------------------------------------------------------------------
    // SPARSE SCATTER-UPDATE KERNELS  (paired with OptimizerBase.SetSparseGradient)
    //
    // Each kernel below is the sparse counterpart of an existing dense optimizer
    // kernel: instead of iterating over the full parameter buffer, only the
    // (index, value) pairs supplied by the autodiff side are visited. The dense
    // state buffers (m, v, accum, ...) keep their full size — only the touched
    // positions are read & written, so the rest of the buffers remain valid
    // across the call. Math matches the corresponding dense fused kernel
    // verbatim (no SIMD — the workload is small by construction, so the
    // managed scalar loop is faster than packing-then-AVX dance).
    // ----------------------------------------------------------------------

    /// <summary>SparseAdamW: AdamW restricted to non-zero indices.
    /// Decoupled weight decay (PyTorch parity) applies at touched positions only.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void SparseAdamWUpdate(
        float* param, int* indices, float* values, float* m, float* v, int nnz,
        float lr, float beta1, float beta2, float eps, float wd, int step)
    {
        float bc1 = 1f - MathF.Pow(beta1, step);
        float bc2 = 1f - MathF.Pow(beta2, step);
        float lrAdj = lr / bc1;
        float bc2Inv = 1f / bc2;
        for (int k = 0; k < nnz; k++)
        {
            int idx = indices[k];
            float g = values[k];
            float p = param[idx];
            if (wd != 0f) p -= lr * wd * p;                       // decoupled weight decay
            float mNew = beta1 * m[idx] + (1f - beta1) * g;
            float vNew = beta2 * v[idx] + (1f - beta2) * g * g;
            m[idx] = mNew;
            v[idx] = vNew;
            float vHat = vNew * bc2Inv;
            param[idx] = p - lrAdj * mNew / (MathF.Sqrt(vHat) + eps);
        }
    }

    /// <summary>SparseSGD: SGD + optional momentum + Nesterov + weight decay, restricted to non-zero indices.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void SparseSgdUpdate(
        float* param, int* indices, float* values, float* momentum, int nnz,
        float lr, float mom, float dampening, float wd, bool nesterov, bool hasMomentum)
    {
        for (int k = 0; k < nnz; k++)
        {
            int idx = indices[k];
            float g = values[k];
            if (wd != 0f) g += wd * param[idx];
            if (hasMomentum && mom != 0f)
            {
                float buf = momentum[idx] * mom + g * (1f - dampening);
                momentum[idx] = buf;
                g = nesterov ? g + mom * buf : buf;
            }
            param[idx] -= lr * g;
        }
    }

    /// <summary>SparseNadam: Nesterov-momentum Adam, restricted to non-zero indices.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void SparseNadamUpdate(
        float* param, int* indices, float* values, float* m, float* v, int nnz,
        float lr, float beta1, float beta2, float eps, float wd, int step)
    {
        float bc1 = 1f - MathF.Pow(beta1, step);
        float bc2 = 1f - MathF.Pow(beta2, step);
        float bc2Inv = 1f / bc2;
        float bc1Next = 1f - MathF.Pow(beta1, step + 1);
        for (int k = 0; k < nnz; k++)
        {
            int idx = indices[k];
            float g = values[k];
            if (wd != 0f) g += wd * param[idx];
            float mNew = beta1 * m[idx] + (1f - beta1) * g;
            float vNew = beta2 * v[idx] + (1f - beta2) * g * g;
            m[idx] = mNew;
            v[idx] = vNew;
            float mHat = beta1 * mNew / bc1Next + (1f - beta1) * g / bc1;  // Nesterov look-ahead, as NadamUpdateSimd
            float vHat = vNew * bc2Inv;
            param[idx] -= lr * mHat / (MathF.Sqrt(vHat) + eps);
        }
    }

    /// <summary>SparseAdamax: Adam with L∞ norm (u-state), restricted to non-zero indices.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void SparseAdamaxUpdate(
        float* param, int* indices, float* values, float* m, float* u, int nnz,
        float lr, float beta1, float beta2, float eps, float wd, int step)
    {
        float bc1 = 1f - MathF.Pow(beta1, step);
        float lrAdj = lr / bc1;
        for (int k = 0; k < nnz; k++)
        {
            int idx = indices[k];
            float g = values[k];
            if (wd != 0f) g += wd * param[idx];
            float mNew = beta1 * m[idx] + (1f - beta1) * g;
            float uOld = u[idx];
            float uNew = MathF.Max(beta2 * uOld, MathF.Abs(g));
            m[idx] = mNew;
            u[idx] = uNew;
            param[idx] -= lrAdj * mNew / (uNew + eps);
        }
    }

    /// <summary>SparseAdagrad: per-parameter accumulator update, restricted to non-zero indices.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void SparseAdagradUpdate(
        float* param, int* indices, float* values, float* accum, int nnz,
        float lr, float eps, float wd, float lrDecay, int step)
    {
        float effLr = lr / (1f + step * lrDecay);
        for (int k = 0; k < nnz; k++)
        {
            int idx = indices[k];
            float g = values[k];
            if (wd != 0f) g += wd * param[idx];
            float a = accum[idx] + g * g;
            accum[idx] = a;
            param[idx] -= effLr * g / (MathF.Sqrt(a) + eps);
        }
    }

    /// <summary>SparseRmsProp: RMSProp restricted to non-zero indices.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void SparseRmsPropUpdate(
        float* param, int* indices, float* values, float* sqAvg, float* momentumBuf, int nnz,
        float lr, float alpha, float eps, float wd, float momentum, bool centered, float* gradAvg,
        bool hasMomentum)
    {
        for (int k = 0; k < nnz; k++)
        {
            int idx = indices[k];
            float g = values[k];
            if (wd != 0f) g += wd * param[idx];
            float sq = alpha * sqAvg[idx] + (1f - alpha) * g * g;
            sqAvg[idx] = sq;
            float denom;
            if (centered)
            {
                float ga = alpha * gradAvg[idx] + (1f - alpha) * g;
                gradAvg[idx] = ga;
                denom = MathF.Sqrt(sq - ga * ga) + eps;
            }
            else
            {
                denom = MathF.Sqrt(sq) + eps;
            }
            if (hasMomentum && momentum != 0f)
            {
                float buf = momentumBuf[idx] * momentum + g / denom;
                momentumBuf[idx] = buf;
                param[idx] -= lr * buf;
            }
            else
            {
                param[idx] -= lr * g / denom;
            }
        }
    }

    /// <summary>SparseAdaDelta: AdaDelta restricted to non-zero indices. Maintains EMA of
    /// squared grad and squared update.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void SparseAdaDeltaUpdate(
        float* param, int* indices, float* values, float* sqAvg, float* accDelta, int nnz,
        float lr, float rho, float eps, float wd)
    {
        float oneMinusRho = 1f - rho;
        for (int k = 0; k < nnz; k++)
        {
            int idx = indices[k];
            float g = values[k];
            if (wd != 0f) g += wd * param[idx];
            float sq = rho * sqAvg[idx] + oneMinusRho * g * g;
            sqAvg[idx] = sq;
            float dx = MathF.Sqrt(accDelta[idx] + eps) / MathF.Sqrt(sq + eps) * g;
            accDelta[idx] = rho * accDelta[idx] + oneMinusRho * dx * dx;
            param[idx] -= lr * dx;
        }
    }

    /// <summary>SparseLion: sign-of-EMA update restricted to non-zero indices.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void SparseLionUpdate(
        float* param, int* indices, float* values, float* m, int nnz,
        float lr, float beta1, float beta2, float wd)
    {
        for (int k = 0; k < nnz; k++)
        {
            int idx = indices[k];
            float g = values[k];
            float c = beta1 * m[idx] + (1f - beta1) * g;
            float update = MathF.Sign(c);
            if (wd != 0f)
                param[idx] -= lr * (update + wd * param[idx]);
            else
                param[idx] -= lr * update;
            m[idx] = beta2 * m[idx] + (1f - beta2) * g;
        }
    }

    /// <summary>SparseFtrl: FTRL-proximal restricted to non-zero indices.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void SparseFtrlUpdate(
        float* param, int* indices, float* values, float* accumulator, float* linear, int nnz,
        float lr, float lrPower, float lambda1, float lambda2)
    {
        if (lr == 0f) return;
        for (int k = 0; k < nnz; k++)
        {
            int idx = indices[k];
            float g = values[k];
            float prevAccum = accumulator[idx];
            float newAccum = prevAccum + g * g;
            float sigma = (MathF.Pow(newAccum, -lrPower) - MathF.Pow(prevAccum, -lrPower)) / lr;
            if (float.IsNaN(sigma) || float.IsInfinity(sigma)) sigma = 0f;
            linear[idx] += g - sigma * param[idx];
            accumulator[idx] = newAccum;
            float z = linear[idx];
            if (MathF.Abs(z) <= lambda1) { param[idx] = 0f; continue; }
            float pre = MathF.Pow(newAccum, -lrPower) / lr + lambda2;
            param[idx] = (MathF.Sign(z) * lambda1 - z) / pre;
        }
    }

    /// <summary>SparseRAdam: Rectified Adam restricted to non-zero indices.
    /// When variance rectification is inactive (early-step), falls back to plain momentum.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void SparseRAdamUpdate(
        float* param, int* indices, float* values, float* m, float* v, int nnz,
        float lr, float beta1, float beta2, float eps, float wd, int step)
    {
        // Per-step scalars in double, for the same reason as the dense kernel: r_t depends on
        // sqrt(rho_t - 4), which is near zero on the first rectified step, so float error in rho_t is
        // amplified there rather than damped. Kept identical to the dense path so a parameter does not
        // take a different trajectory depending on whether its gradient arrived sparse — the divergence
        // that made the LARS kernel wrong.
        double bc1d = 1.0 - Math.Pow(beta1, step);
        double bc2d = 1.0 - Math.Pow(beta2, step);
        double rhoInfd = 2.0 / (1.0 - beta2) - 1.0;
        double rhoTd = rhoInfd - 2.0 * step * Math.Pow(beta2, step) / bc2d;
        bool rect = rhoTd > 4.0;
        float bc1 = (float)bc1d;
        float bc2 = (float)bc2d;
        float r = 0f;
        if (rect)
        {
            double num = (rhoTd - 4.0) * (rhoTd - 2.0) * rhoInfd;
            double den = (rhoInfd - 4.0) * (rhoInfd - 2.0) * rhoTd;
            r = (float)Math.Sqrt(num / den);
        }
        for (int k = 0; k < nnz; k++)
        {
            int idx = indices[k];
            float g = values[k];
            if (wd != 0f) g += wd * param[idx];
            float mNew = beta1 * m[idx] + (1f - beta1) * g;
            float vNew = beta2 * v[idx] + (1f - beta2) * g * g;
            m[idx] = mNew;
            v[idx] = vNew;
            float mHat = mNew / bc1;
            if (rect)
            {
                float vHat = MathF.Sqrt(vNew / bc2);
                param[idx] -= lr * r * mHat / (vHat + eps);
            }
            else
            {
                param[idx] -= lr * mHat;
            }
        }
    }

    // ==========================================================================
    // Sparse trust-ratio & exotic-state kernels (LAMB / LARS / BF16Adam / Rprop /
    // FP8Lion / ASGD-lazy / D-Adapt / Prodigy / Shampoo). The trust-ratio family
    // needs a full-param ‖p‖ reduction once per step but does only sparse
    // scatter-updates on (m, v, velocity) and the param at touched indices.
    // Sparse-history semantics on Rprop preserve per-index step-size adaptation
    // across the gaps when an index is rarely updated.
    // ==========================================================================

    /// <summary>SparseLAMB: trust-ratio scaled Adam restricted to non-zero indices.
    /// ‖p‖₂ is computed over the FULL param vector (single O(N) reduction); the
    /// Adam moments and parameter step are scatter-updated at touched indices only.
    /// Since untouched indices have zero update, ‖update‖₂ across all i equals
    /// ‖update_sparse‖₂ across touched i — both yield the same trust ratio.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void SparseLAMBUpdate(
        float* param, int* indices, float* values, float* m, float* v, int paramLen, int nnz,
        float lr, float beta1, float beta2, float eps, float wd, int step)
    {
        float bc1 = 1f - MathF.Pow(beta1, step);
        float bc2 = 1f - MathF.Pow(beta2, step);

        // Full ‖p‖₂ reduction — one O(paramLen) read.
        float pNormSq = 0f;
        for (int i = 0; i < paramLen; i++) pNormSq += param[i] * param[i];
        float pNorm = MathF.Sqrt(pNormSq);

        // Sparse Adam-like update + collect ‖update‖₂² over touched i.
        // Stage updates in a temp buffer so we can apply the trust-ratio scale uniformly.
        var updates = new float[nnz];
        float uNormSq = 0f;
        for (int k = 0; k < nnz; k++)
        {
            int idx = indices[k];
            float g = values[k];
            float mNew = beta1 * m[idx] + (1f - beta1) * g;
            float vNew = beta2 * v[idx] + (1f - beta2) * g * g;
            m[idx] = mNew;
            v[idx] = vNew;
            float mHat = mNew / bc1;
            float vHat = vNew / bc2;
            float u = mHat / (MathF.Sqrt(vHat) + eps);
            if (wd != 0f) u += wd * param[idx];
            updates[k] = u;
            uNormSq += u * u;
        }
        float uNorm = MathF.Sqrt(uNormSq);

        // LAMB trust ratio: 1.0 if either norm is zero (no scaling), else ‖p‖ / ‖u‖.
        float trustRatio = (pNorm > 0f && uNorm > 0f) ? (pNorm / uNorm) : 1f;
        float effLr = lr * trustRatio;
        for (int k = 0; k < nnz; k++)
        {
            param[indices[k]] -= effLr * updates[k];
        }
    }

    /// <summary>SparseLARS: trust-ratio scaled SGD-momentum restricted to non-zero
    /// indices. ‖p‖₂ via full reduction; ‖g_sparse‖₂² = sum over touched values²
    /// (equals dense ‖g‖₂² since untouched indices have zero gradient).</summary>
    [MethodImpl(Hot)]
    internal static unsafe void SparseLARSUpdate(
        float* param, int* indices, float* values, float* velocity, int paramLen, int nnz,
        float lr, float momentum, float wd, float trustCoeff, float eps)
    {
        // Full ‖p‖₂ reduction.
        float pNormSq = 0f;
        for (int i = 0; i < paramLen; i++) pNormSq += param[i] * param[i];
        float pNorm = MathF.Sqrt(pNormSq);

        // ‖g‖₂² over touched (= dense, since untouched g = 0).
        float gNormSq = 0f;
        for (int k = 0; k < nnz; k++) gNormSq += values[k] * values[k];
        float gNorm = MathF.Sqrt(gNormSq);

        // Same trust ratio and eps floor as the dense kernel, so a parameter does not change algorithm
        // depending on whether its gradient happened to arrive sparse.
        float localLr = (pNorm >= eps && gNorm >= eps && pNorm > 0f && gNorm > 0f)
            ? (lr * trustCoeff * pNorm / (gNorm + wd * pNorm + eps))
            : lr;

        for (int k = 0; k < nnz; k++)
        {
            int idx = indices[k];
            float g = values[k];
            if (wd != 0f) g += wd * param[idx];
            float v = momentum * velocity[idx] + localLr * g;
            velocity[idx] = v;
            param[idx] -= v;
        }
    }

    /// <summary>SparseRprop: per-element step-size adaptation at touched indices
    /// only. Untouched indices keep their (prev_grad, step_size) state — this is
    /// "sparse-history" semantics, preserving the per-index adaptation across
    /// gaps when an embedding row is rarely touched. Differs from dense Rprop
    /// (which writes prev_grad[i] = grad[i] = 0 at every untouched i), but is
    /// the right behavior for sparse use cases.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void SparseRpropUpdate(
        float* param, int* indices, float* values, float* prevGrad, float* stepSize, int nnz,
        float etaPlus, float etaMinus, float stepMin, float stepMax)
    {
        for (int k = 0; k < nnz; k++)
        {
            int idx = indices[k];
            float g = values[k];
            float prev = prevGrad[idx];
            float ss = stepSize[idx];
            float signProduct = prev * g;
            if (signProduct > 0f)
            {
                ss = MathF.Min(ss * etaPlus, stepMax);
            }
            else if (signProduct < 0f)
            {
                ss = MathF.Max(ss * etaMinus, stepMin);
                g = 0f;  // reset gradient memory on sign change (paper convention)
            }
            stepSize[idx] = ss;
            prevGrad[idx] = g;
            if (g > 0f)        param[idx] -= ss;
            else if (g < 0f)   param[idx] += ss;
        }
    }

    /// <summary>SparseASGD: lazy averaging — only touched indices update both p and ax.
    /// Untouched ax[i] drift via lazy catch-up: caller maintains last-touch step per
    /// index and applies missed (1 - mu) decays when next touched. This kernel does
    /// the per-touched-index update assuming caller has already applied lazy catch-up
    /// to ax[idx] for the missed steps.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void SparseASGDUpdate(
        float* param, int* indices, float* values, float* ax, int nnz,
        float eta, float lambd, float wd, float mu)
    {
        for (int k = 0; k < nnz; k++)
        {
            int idx = indices[k];
            float g = values[k];
            if (wd != 0f) g += wd * param[idx];
            float pNew = param[idx] * (1f - eta * lambd) - eta * g;
            param[idx] = pNew;
            ax[idx] += mu * (pNew - ax[idx]);
        }
    }

    /// <summary>SparseBF16Adam helper: dequantize one BF16-packed slot.</summary>
    internal static float SparseBF16Unpack(float[] packed, int i)
    {
        int cell = i >> 1;
        uint cellBits = (uint)BitConverter.ToInt32(BitConverter.GetBytes(packed[cell]), 0);
        ushort bf = (i & 1) == 0 ? (ushort)(cellBits & 0xFFFFu) : (ushort)(cellBits >> 16);
        var bytes = BitConverter.GetBytes((uint)bf << 16);
        return BitConverter.ToSingle(bytes, 0);
    }

    /// <summary>SparseBF16Adam helper: quantize one FP32 value back to BF16-packed slot.</summary>
    internal static void SparseBF16Pack(float[] packed, int i, float v)
    {
        uint bits = (uint)BitConverter.ToInt32(BitConverter.GetBytes(v), 0);
        uint rounding = ((bits >> 16) & 1u) + 0x7FFFu;
        ushort bf = (ushort)((bits + rounding) >> 16);
        int cell = i >> 1;
        uint cellBits = (uint)BitConverter.ToInt32(BitConverter.GetBytes(packed[cell]), 0);
        if ((i & 1) == 0) cellBits = (cellBits & 0xFFFF0000u) | bf;
        else              cellBits = (cellBits & 0x0000FFFFu) | ((uint)bf << 16);
        packed[cell] = BitConverter.ToSingle(BitConverter.GetBytes(cellBits), 0);
    }

    /// <summary>AVX2 ASGD: Averaged SGD (Polyak/Ruppert).
    /// Step decay <c>η_t = lr / (1 + λ·lr·t)^α</c>, weight decay applied to gradient,
    /// and exponential moving average of params written to <paramref name="ax"/>.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void ASGDUpdateSimd(
        float* param, float* grad, float* ax, int length,
        float lr, float lambd, float alpha, float weightDecay, float mu)
    {
        // Effective learning rate uses the per-call lr (decayed externally).
        // mu controls how fast the running average ax is pulled toward param.
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vLr = Vector256.Create(-lr);
            var vWd = Vector256.Create(weightDecay);
            var vLambd = Vector256.Create(lr * lambd);
            var vMu = Vector256.Create(mu);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var p = Avx.LoadVector256(param + i);
                var g = Avx.LoadVector256(grad + i);
                if (weightDecay != 0f)
                    g = Fma.MultiplyAdd(vWd, p, g);
                // p ← p · (1 − lr·λ) − lr · g
                var decayed = Fma.MultiplyAddNegated(vLambd, p, p);
                var pNew = Fma.MultiplyAdd(vLr, g, decayed);
                Avx.Store(param + i, pNew);
                var axOld = Avx.LoadVector256(ax + i);
                // ax += mu * (p − ax)
                var axNew = Fma.MultiplyAdd(vMu, Avx.Subtract(pNew, axOld), axOld);
                Avx.Store(ax + i, axNew);
            }
        }
#endif
        for (; i < length; i++)
        {
            float g = grad[i] + weightDecay * param[i];
            param[i] = param[i] * (1f - lr * lambd) - lr * g;
            ax[i] += mu * (param[i] - ax[i]);
        }
        _ = alpha; // alpha is consumed by external schedule when lr is computed
    }

    /// <summary>
    /// AVX2 Proximal Gradient Descent with an L1 proximal operator (ISTA).
    /// <c>z = param - lr*grad; param = sign(z) * max(|z| - lr*l1, 0)</c>.
    /// </summary>
    /// <remarks>
    /// The soft-threshold is the whole method. Folding the L1 penalty into the gradient instead would only
    /// shrink coordinates toward zero and leave them oscillating around it at a scale set by lr; the prox
    /// sets them to EXACTLY zero, which is what makes the solution genuinely sparse.
    ///
    /// Branchless in the SIMD body: the sign is recovered by masking off the sign bit and re-applying it,
    /// so no per-element compare/branch is needed and the shrink is a single max against zero.
    /// </remarks>
    [MethodImpl(HotInline)]
    internal static unsafe void ProximalL1UpdateSimd(
        float* param, float* grad, int length, float lr, float l1Strength)
    {
        float threshold = lr * l1Strength;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vNegLr = Vector256.Create(-lr);
            var vThreshold = Vector256.Create(threshold);
            var vZero = Vector256<float>.Zero;
            // Mask with the sign bit cleared: AND extracts |x|, ANDNOT extracts the sign.
            var vAbsMask = Vector256.Create(0x7FFFFFFF).AsSingle();
            var vSignMask = Vector256.Create(unchecked((int)0x80000000)).AsSingle();
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                // z = param - lr*grad
                var z = Fma.MultiplyAdd(vNegLr, Avx.LoadVector256(grad + i), Avx.LoadVector256(param + i));
                var magnitude = Avx.And(z, vAbsMask);
                var sign = Avx.And(z, vSignMask);
                // max(|z| - lr*l1, 0), sign re-applied.
                var shrunk = Avx.Max(Avx.Subtract(magnitude, vThreshold), vZero);
                Avx.Store(param + i, Avx.Or(shrunk, sign));
            }
        }
#endif
        for (; i < length; i++)
        {
            float z = param[i] - lr * grad[i];
            float magnitude = MathF.Abs(z) - threshold;
            param[i] = magnitude <= 0f ? 0f : (z > 0f ? magnitude : -magnitude);
        }
    }


    /// <summary>AVX2 linearized ADMM (Boyd et al., 2011, §3.1 and §6.3) with an L1 prox on the split
    /// variable.
    /// <code>
    /// x = x - lr*(g + rho*((x - z) + u))
    /// z = soft_threshold(x + u, l1)        // caller passes l1 = Strength/rho
    /// u = u + (x - z)
    /// </code></summary>
    /// <remarks>
    /// <para>
    /// ADMM splits the objective in two and alternates: a gradient step on the augmented Lagrangian
    /// (linearized here, so it is one step rather than an inner solve), a proximal step on the split
    /// variable, and a dual ascent step on the multiplier. All three are elementwise given z and u, which
    /// is why this fits a fused kernel despite not being an SGD-shaped update.
    /// </para>
    /// <para>
    /// The <c>rho</c> term in the x-step is what couples x to z; drop it and the whole thing degenerates
    /// into plain gradient descent with two unused buffers — the failure mode that still converges and so
    /// looks like it is working.
    /// </para>
    /// <para>
    /// <c>rho</c> scales the STRENGTH of the prox, not its argument: Boyd's z-step is
    /// <c>prox_{g/rho}(x + u)</c>, so for an L1 split the threshold is <c>Strength/rho</c> and the caller
    /// passes that as <c>l1</c>. Thresholding <c>(x + u)/rho</c> at <c>Strength</c> instead is a different
    /// function — it equals <c>(1/rho)·soft_threshold(x + u, Strength·rho)</c> — and the two coincide only
    /// at rho = 1.
    /// </para>
    /// <para>
    /// <c>l1 = 0</c> makes the soft-threshold the identity, which is the correct prox for an unregularized
    /// split, so one parameter covers both cases without a mode flag.
    /// </para>
    /// </remarks>
    [MethodImpl(HotInline)]
    internal static unsafe void AdmmUpdateSimd(
        float* param, float* grad, float* z, float* u, int length,
        float lr, float rho, float l1)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vNegLr = Vector256.Create(-lr);
            var vRho = Vector256.Create(rho);
            var vL1 = Vector256.Create(l1);
            var vZero = Vector256<float>.Zero;
            var vAbsMask = Vector256.Create(0x7FFFFFFF).AsSingle();
            var vSignMask = Vector256.Create(unchecked((int)0x80000000)).AsSingle();
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var x = Avx.LoadVector256(param + i);
                var zi = Avx.LoadVector256(z + i);
                var ui = Avx.LoadVector256(u + i);

                // x -= lr*(g + rho*((x - z) + u))
                var coupling = Avx.Add(Avx.Subtract(x, zi), ui);
                var total = Fma.MultiplyAdd(vRho, coupling, Avx.LoadVector256(grad + i));
                x = Fma.MultiplyAdd(vNegLr, total, x);
                Avx.Store(param + i, x);

                // z = soft_threshold(x + u, l1)
                var t = Avx.Add(x, ui);
                var magnitude = Avx.And(t, vAbsMask);
                var sign = Avx.And(t, vSignMask);
                var zNew = Avx.Or(Avx.Max(Avx.Subtract(magnitude, vL1), vZero), sign);
                Avx.Store(z + i, zNew);

                // u += x - z
                Avx.Store(u + i, Avx.Add(ui, Avx.Subtract(x, zNew)));
            }
        }
#endif
        for (; i < length; i++)
        {
            float coupling = (param[i] - z[i]) + u[i];
            param[i] -= lr * (grad[i] + rho * coupling);

            float t = param[i] + u[i];
            float magnitude = MathF.Abs(t) - l1;
            z[i] = magnitude <= 0f ? 0f : (t > 0f ? magnitude : -magnitude);

            u[i] += param[i] - z[i];
        }
    }

    /// <summary>
    /// Rprop: Resilient backpropagation. Per-element step sizes adapt based on
    /// sign changes of consecutive gradients.
    /// Reference: Riedmiller &amp; Braun, 1993.
    /// </summary>
    [MethodImpl(Hot)]
    internal static unsafe void RpropUpdate(
        float* param, float* grad, float* prevGrad, float* stepSize, int length,
        float etaPlus, float etaMinus, float stepMin, float stepMax)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && length >= 8)
        {
            var vZero = Vector256<float>.Zero;
            var vOne = Vector256.Create(1f);
            var vNegOne = Vector256.Create(-1f);
            var vEtaPlus = Vector256.Create(etaPlus);
            var vEtaMinus = Vector256.Create(etaMinus);
            var vStepMin = Vector256.Create(stepMin);
            var vStepMax = Vector256.Create(stepMax);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var gPrev = Avx.LoadVector256(prevGrad + i);
                var g = Avx.LoadVector256(grad + i);
                var step = Avx.LoadVector256(stepSize + i);
                var prod = Avx.Multiply(gPrev, g);

                var posMask = Avx.Compare(prod, vZero, FloatComparisonMode.OrderedGreaterThanNonSignaling);
                var negMask = Avx.Compare(prod, vZero, FloatComparisonMode.OrderedLessThanNonSignaling);

                var stepInc = Avx.Min(Avx.Multiply(step, vEtaPlus), vStepMax);
                var stepDec = Avx.Max(Avx.Multiply(step, vEtaMinus), vStepMin);
                var newStep = Avx.BlendVariable(step, stepInc, posMask);
                newStep = Avx.BlendVariable(newStep, stepDec, negMask);
                Avx.Store(stepSize + i, newStep);

                // sign(g): +1 where g>0, -1 where g<0, 0 where g==0
                var gPos = Avx.Compare(g, vZero, FloatComparisonMode.OrderedGreaterThanNonSignaling);
                var gNeg = Avx.Compare(g, vZero, FloatComparisonMode.OrderedLessThanNonSignaling);
                var signG = Avx.BlendVariable(vZero, vOne, gPos);
                signG = Avx.BlendVariable(signG, vNegOne, gNeg);

                // Update param where prod >= 0 (i.e. not negMask); skip where negMask
                var p = Avx.LoadVector256(param + i);
                var pUpdated = Avx.Subtract(p, Avx.Multiply(signG, newStep));
                Avx.Store(param + i, Avx.BlendVariable(pUpdated, p, negMask));

                // Reset prevGrad to 0 where negMask, else g
                Avx.Store(prevGrad + i, Avx.BlendVariable(g, vZero, negMask));
            }
        }
#endif
        for (; i < length; i++)
        {
            float gPrev = prevGrad[i];
            float g = grad[i];
            float sgnChange = gPrev * g;
            float step = stepSize[i];
            if (sgnChange > 0f)
            {
                step = MathF.Min(step * etaPlus, stepMax);
                stepSize[i] = step;
                param[i] -= MathF.Sign(g) * step;
                prevGrad[i] = g;
            }
            else if (sgnChange < 0f)
            {
                step = MathF.Max(step * etaMinus, stepMin);
                stepSize[i] = step;
                // Skip this update; reset gradient memory so next step is treated as a fresh sign.
                prevGrad[i] = 0f;
            }
            else
            {
                param[i] -= MathF.Sign(g) * step;
                prevGrad[i] = g;
            }
        }
    }

    /// <summary>AVX2 FTRL: Follow The Regularized Leader.
    /// Full SIMD vectorization via Avx.Sqrt when lrPower == -0.5f (the standard FTRL default);
    /// deduplicated MathF.Pow for general lrPower.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void FTRLUpdateSimd(
        float* param, float* grad, float* z, float* n, int length,
        float lr, float l1Reg, float l2Reg, float lrPower, float beta = 0f)
    {
        if (lr == 0f) return;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vL1 = Vector256.Create(l1Reg);
            var vNegOne = Vector256.Create(-1f);
            var vOne = Vector256.Create(1f);
            var vZero = Vector256<float>.Zero;
            var absMask = Vector256.Create(0x7FFFFFFFu).AsSingle();
            int simdLen = length & ~7;

            if (lrPower == -0.5f)
            {
                // Standard FTRL default (-lrPower == 0.5f -> sqrt): 100% pure AVX2+FMA, zero scalar Pow calls
                var vInvLr = Vector256.Create(1f / lr);
                var vBeta = Vector256.Create(beta);
                var vL2 = Vector256.Create(l2Reg);
                for (; i < simdLen; i += 8)
                {
                    var g = Avx.LoadVector256(grad + i);
                    var nOld = Avx.LoadVector256(n + i);
                    var nNew = Fma.MultiplyAdd(g, g, nOld);
                    Avx.Store(n + i, nNew);

                    var sqrtNew = Avx.Sqrt(nNew);
                    var sqrtOld = Avx.Sqrt(nOld);
                    var sigma = Avx.Multiply(Avx.Subtract(sqrtNew, sqrtOld), vInvLr);

                    var p = Avx.LoadVector256(param + i);
                    var zOld = Avx.LoadVector256(z + i);
                    var zNew = Avx.Add(zOld, Fma.MultiplyAddNegated(sigma, p, g));
                    Avx.Store(z + i, zNew);

                    var absZ = Avx.And(zNew, absMask);
                    var belowThreshold = Avx.Compare(absZ, vL1, FloatComparisonMode.OrderedLessThanOrEqualSignaling);

                    var posM = Avx.Compare(zNew, vZero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var negM = Avx.Compare(zNew, vZero, FloatComparisonMode.OrderedLessThanSignaling);
                    var signZ = Avx.BlendVariable(vZero, vOne, posM);
                    signZ = Avx.BlendVariable(signZ, vNegOne, negM);

                    var denom = Fma.MultiplyAdd(Avx.Add(vBeta, sqrtNew), vInvLr, vL2);
                    var numerator = Fma.MultiplyAddNegated(signZ, vL1, zNew);
                    var result = Avx.Subtract(vZero, Avx.Divide(numerator, denom));
                    result = Avx.BlendVariable(result, vZero, belowThreshold);
                    Avx.Store(param + i, result);
                }
            }
            else
            {
                // General lrPower: cache pow(nNew, -lrPower) once per element instead of computing twice
                var sigmaArr = stackalloc float[8];
                var nNewArr = stackalloc float[8];
                var nOldArr = stackalloc float[8];
                var denomArr = stackalloc float[8];
                float negPower = -lrPower;
                float invLr = 1f / lr;

                for (; i < simdLen; i += 8)
                {
                    var g = Avx.LoadVector256(grad + i);
                    var nOld = Avx.LoadVector256(n + i);
                    var nNew = Fma.MultiplyAdd(g, g, nOld);
                    Avx.Store(n + i, nNew);

                    Avx.Store(nNewArr, nNew);
                    Avx.Store(nOldArr, nOld);
                    for (int j = 0; j < 8; j++)
                    {
                        float powNew = MathF.Pow(nNewArr[j], negPower);
                        float powOld = MathF.Pow(nOldArr[j], negPower);
                        sigmaArr[j] = (powNew - powOld) * invLr;
                        denomArr[j] = (beta + powNew) * invLr + l2Reg;
                    }
                    var sigma = Avx.LoadVector256(sigmaArr);
                    var denom = Avx.LoadVector256(denomArr);

                    var p = Avx.LoadVector256(param + i);
                    var zOld = Avx.LoadVector256(z + i);
                    var zNew = Avx.Add(zOld, Fma.MultiplyAddNegated(sigma, p, g));
                    Avx.Store(z + i, zNew);

                    var absZ = Avx.And(zNew, absMask);
                    var belowThreshold = Avx.Compare(absZ, vL1, FloatComparisonMode.OrderedLessThanOrEqualSignaling);

                    var posM = Avx.Compare(zNew, vZero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var negM = Avx.Compare(zNew, vZero, FloatComparisonMode.OrderedLessThanSignaling);
                    var signZ = Avx.BlendVariable(vZero, vOne, posM);
                    signZ = Avx.BlendVariable(signZ, vNegOne, negM);

                    var numerator = Fma.MultiplyAddNegated(signZ, vL1, zNew);
                    var result = Avx.Subtract(vZero, Avx.Divide(numerator, denom));
                    result = Avx.BlendVariable(result, vZero, belowThreshold);
                    Avx.Store(param + i, result);
                }
            }
        }
#endif
        for (; i < length; i++)
        {
            float g = grad[i];
            float nOld = n[i];
            n[i] += g * g;
            float powNew = lrPower == -0.5f ? MathF.Sqrt(n[i]) : MathF.Pow(n[i], -lrPower);
            float powOld = lrPower == -0.5f ? MathF.Sqrt(nOld) : MathF.Pow(nOld, -lrPower);
            float sigma = (powNew - powOld) / lr;
            z[i] += g - sigma * param[i];

            // Soft-thresholding with L1
            if (MathF.Abs(z[i]) <= l1Reg)
                param[i] = 0f;
            else
            {
                float sign = z[i] > 0f ? 1f : -1f;
                param[i] = -(z[i] - sign * l1Reg) / ((beta + powNew) / lr + l2Reg);
            }
        }
    }

    // ────────────────────────────────────────────────────────────────────
    // Adaptive learning-rate kernels (Issue #348)
    //
    // These three kernels self-tune the learning rate inside the fused
    // pass — no scheduler call needed, no managed-side hyperparameter
    // search. PyTorch has no fused equivalent for any of them:
    //   - Hypergradient: not built in; community implementations are
    //     all eager Python (per-element loops in Python).
    //   - Schedule-Free (Defazio 2024): the `schedulefree` package
    //     ships an eager-Python implementation; CUDA fused is not
    //     released as of 2024.
    //   - D-Adaptation: the `dadaptation` package is eager Python +
    //     external reductions.
    //
    // Because these write learning-rate / distance state through
    // `ref` (or via a single-element scratch buffer), the caller owns
    // the state lifetime — same pattern as Adam's `m`/`v` buffers but
    // a single scalar.
    // ────────────────────────────────────────────────────────────────────

    /// <summary>Hypergradient SGD (Baydin et al., 2018).
    /// Tunes <paramref name="lr"/> online via the inner product of the
    /// current and previous gradients:
    ///   lr_t = lr_{t-1} + hyperLr · ⟨g_t, g_{t-1}⟩
    ///   p   -= lr_t · g_t
    /// The +sign on the inner product is correct: ∂L/∂lr = -⟨g_t, g_{t-1}⟩,
    /// so descent on lr adds the inner product to lr. Returns the new lr
    /// so the caller can persist it across steps.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe float HypergradientSgdUpdateSimd(
        float* param, float* grad, float* prevGrad, int length,
        float lr, float hyperLr)
    {
        // Pass 1: inner product g·g_prev. AVX2 FMA reduction.
        float innerProduct = 0f;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var acc = Vector256<float>.Zero;
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var g = Avx.LoadVector256(grad + i);
                var gp = Avx.LoadVector256(prevGrad + i);
                acc = Fma.MultiplyAdd(g, gp, acc);
            }
            innerProduct = SimdKernels.HorizontalSum(acc);
        }
#endif
        for (; i < length; i++)
            innerProduct += grad[i] * prevGrad[i];

        float newLr = lr + hyperLr * innerProduct;

        // Pass 2: param -= newLr * grad ; prevGrad = grad
        i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vLr = Vector256.Create(-newLr);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var g = Avx.LoadVector256(grad + i);
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, g, Avx.LoadVector256(param + i)));
                Avx.Store(prevGrad + i, g);
            }
        }
#endif
        for (; i < length; i++)
        {
            param[i] -= newLr * grad[i];
            prevGrad[i] = grad[i];
        }
        return newLr;
    }

    /// <summary>Schedule-Free SGD (Defazio et al., 2024 — "The Road Less Scheduled").
    /// Maintains two parameter copies: <paramref name="z"/> is the "primary"
    /// (SGD-on-z trajectory) and <paramref name="x"/> is the
    /// weighted-average evaluation copy returned for inference.
    ///   y      = (1-β) z + β x         — done by ScheduleFreeYUpdateSimd, before the forward
    ///   z      -= lr · grad             — standard SGD on z
    ///   w_t    = lr²                    — weight for this step (p=2, q=0 default)
    ///   c_t    = w_t / (weightSum + w_t)
    ///   x      = (1-c_t) x + c_t z      — running weighted average
    /// Caller persists <paramref name="weightSum"/> across steps. Returns
    /// the new weightSum.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe float ScheduleFreeSgdUpdateSimd(
        float* z, float* x, float* grad, int length,
        float lr, float weightSum)
    {
        // weight_t = lr^2 — Defazio default (p=2, q=0). Empirically the
        // most stable choice from the paper; we expose it as the default
        // and let users tune via overloads if they need other (p, q).
        float w_t = lr * lr;
        // A step with rate 0 has no weight, also when it is the first one and the sum is still 0.
        float c_t = w_t > 0f ? w_t / (weightSum + w_t) : 0f;
        float oneMinusC = 1f - c_t;

        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vLr = Vector256.Create(-lr);
            var vC = Vector256.Create(c_t);
            var vOneMinusC = Vector256.Create(oneMinusC);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var g = Avx.LoadVector256(grad + i);
                var zNew = Fma.MultiplyAdd(vLr, g, Avx.LoadVector256(z + i));
                Avx.Store(z + i, zNew);
                var xNew = Fma.MultiplyAdd(vOneMinusC, Avx.LoadVector256(x + i), Avx.Multiply(vC, zNew));
                Avx.Store(x + i, xNew);
            }
        }
#endif
        for (; i < length; i++)
        {
            z[i] -= lr * grad[i];
            x[i] = oneMinusC * x[i] + c_t * z[i];
        }
        return weightSum + w_t;
    }

    /// <summary>Schedule-Free y-update — caller must run this BEFORE the
    /// forward pass each step. Writes <c>y[i] = (1-β) z[i] + β x[i]</c>
    /// into the supplied <paramref name="y"/> buffer; the forward then
    /// reads from <paramref name="y"/>. PyTorch's eager implementation
    /// does this per-element in Python, which dominates wall time on
    /// small models — fusing it removes that overhead entirely.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void ScheduleFreeYUpdateSimd(
        float* y, float* z, float* x, int length, float beta)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vBeta = Vector256.Create(beta);
            var vOneMinusBeta = Vector256.Create(1f - beta);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var zV = Avx.LoadVector256(z + i);
                var xV = Avx.LoadVector256(x + i);
                Avx.Store(y + i, Fma.MultiplyAdd(vBeta, xV, Avx.Multiply(vOneMinusBeta, zV)));
            }
        }
#endif
        for (; i < length; i++)
            y[i] = (1f - beta) * z[i] + beta * x[i];
    }

    /// <summary>D-Adaptation SGD (Defazio &amp; Mishchenko, 2023 — "Learning-Rate-Free
    /// Learning by D-Adaptation"; growth-bounded variant from Prodigy,
    /// Mishchenko &amp; Defazio 2024). Provably converges to the optimal SGD
    /// lr without any tuning. State per parameter group:
    ///   d_k        — current distance estimate (scalar; caller persists)
    ///   s_buf      — running weighted-grad accumulator (same shape as params)
    ///   r_scalar   — accumulator for d update (scalar; caller persists)
    /// Update rule (per step):
    ///   γ_k    = d_k · lr                   — effective step (lr ≈ 1.0 typical)
    ///   s_buf += γ_k · g
    ///   r     += γ_k² · ⟨g, g⟩
    ///   d_hat  = ||s_buf||² / (√r + 1e-30)
    ///   d_{k+1}= max(d_k, min(d_hat, d_k · growthRate))
    ///   p     -= γ_{k+1} · g
    /// <paramref name="growthRate"/> caps per-step growth so a too-small
    /// initial d_0 can't blow up the trajectory on steep problems —
    /// matches the Prodigy "growth_rate" hyperparameter.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe float DAdaptationSgdUpdateSimd(
        float* param, float* grad, float* sBuf, int length,
        float d, ref float rAccum, float lr, float growthRate)
    {
        // γ_k = d * lr. Paper's "step at iteration k" — separate from the
        // updated γ_{k+1} we'll use to write parameters at the END of the
        // step, which uses the new d.
        float gammaCur = d * lr;

        // Pass 1: update s_buf with current γ, accumulate ||g||² and ||s||².
        float gNorm2 = 0f;
        float sNorm2 = 0f;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vGamma = Vector256.Create(gammaCur);
            var gAcc = Vector256<float>.Zero;
            var sAcc = Vector256<float>.Zero;
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var g = Avx.LoadVector256(grad + i);
                var s = Fma.MultiplyAdd(vGamma, g, Avx.LoadVector256(sBuf + i));
                Avx.Store(sBuf + i, s);
                gAcc = Fma.MultiplyAdd(g, g, gAcc);
                sAcc = Fma.MultiplyAdd(s, s, sAcc);
            }
            gNorm2 = SimdKernels.HorizontalSum(gAcc);
            sNorm2 = SimdKernels.HorizontalSum(sAcc);
        }
#endif
        for (; i < length; i++)
        {
            sBuf[i] += gammaCur * grad[i];
            gNorm2 += grad[i] * grad[i];
            sNorm2 += sBuf[i] * sBuf[i];
        }

        rAccum += gammaCur * gammaCur * gNorm2;
        // 1e-30 (not eps) — numerical floor only; we don't want to dampen
        // the distance signal.
        float dHat = sNorm2 / (MathF.Sqrt(rAccum) + 1e-30f);
        // Cap per-step growth (Prodigy growth_rate). Without this bound,
        // an initial d_0 ≪ d* causes d to leap orders of magnitude per
        // step and blow up before s/r catch up.
        float dCapped = MathF.Min(dHat, d * growthRate);
        float dNew = MathF.Max(d, dCapped);

        // Pass 2: param -= d_new · lr · g.
        float gammaNew = dNew * lr;
        i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 8)
        {
            var vStep = Vector256.Create(-gammaNew);
            int simdLen = length & ~7;
            for (; i < simdLen; i += 8)
            {
                var g = Avx.LoadVector256(grad + i);
                Avx.Store(param + i, Fma.MultiplyAdd(vStep, g, Avx.LoadVector256(param + i)));
            }
        }
#endif
        for (; i < length; i++)
            param[i] -= gammaNew * grad[i];

        return dNew;
    }
}

/// <summary>
/// Extra per-optimizer hyperparameters that don't fit the generic
/// (learningRate, beta1, beta2, eps, weightDecay) slots of
/// <c>CompiledTrainingPlan.ConfigureOptimizer</c>. Pass an instance to configure
/// AdaDelta / LARS / FTRL / ASGD / Rprop; omit it to use the per-field defaults.
/// All other optimizers ignore it.
/// </summary>
/// <remarks>
/// A class with property initializers (not a record struct) so <c>new
/// FusedOptimizerExtras()</c> reliably yields the documented defaults — a
/// <c>default</c> record-struct would zero every field, which is wrong for e.g.
/// LARS <c>TrustCoefficient</c> or Rprop step bounds.
/// </remarks>
public sealed class FusedOptimizerExtras
{
    private float _momentum = 0.9f;
    internal bool HasExplicitMomentum { get; set; }

    /// <summary>
    /// Momentum coefficient (LARS default 0.9; RMSprop uses momentum only when set explicitly,
    /// preserving PyTorch's default 0 for plain RMSprop and legacy v3–v6 checkpoints).
    /// </summary>
    public float Momentum
    {
        get => _momentum;
        init
        {
            _momentum = value;
            HasExplicitMomentum = true;
        }
    }

    internal float EffectiveRmspropMomentum => HasExplicitMomentum ? _momentum : 0f;
    /// <summary>LARS trust coefficient (η in the layer-wise trust ratio). Default 0.001.</summary>
    public float TrustCoefficient { get; init; } = 0.001f;
    /// <summary>FTRL L1 regularization strength. Default 0.</summary>
    public float L1 { get; init; } = 0f;
    /// <summary>FTRL L2 regularization strength. Default 0.</summary>
    public float L2 { get; init; } = 0f;
    /// <summary>FTRL learning-rate power (β in n^β). Default -0.5.</summary>
    public float LrPower { get; init; } = -0.5f;
    /// <summary>ASGD decay term λ in η_t = lr/(1+λ·lr·t)^α. Default 1e-4.</summary>
    public float Lambd { get; init; } = 1e-4f;
    /// <summary>ASGD decay exponent α. Default 0.75.</summary>
    public float Alpha { get; init; } = 0.75f;
    /// <summary>ASGD averaging start step t0 (μ_t = 1/max(1, t−t0)). Default 1e6.</summary>
    public float T0 { get; init; } = 1e6f;
    /// <summary>Rprop step-increase factor η⁺. Default 1.2.</summary>
    public float RpropEtaPlus { get; init; } = 1.2f;
    /// <summary>Rprop step-decrease factor η⁻. Default 0.5.</summary>
    public float RpropEtaMinus { get; init; } = 0.5f;
    /// <summary>Rprop minimum step size. Default 1e-6.</summary>
    public float RpropStepMin { get; init; } = 1e-6f;
    /// <summary>Rprop maximum step size. Default 50.</summary>
    public float RpropStepMax { get; init; } = 50f;
    /// <summary>Rprop initial per-element step size. Default 0.01.</summary>
    public float RpropInitialStep { get; init; } = 0.01f;
    /// <summary>Hypergradient-SGD learning rate of the learning rate (β). Default 1e-7.</summary>
    public float HyperLr { get; init; } = 1e-7f;
    /// <summary>D-Adaptation initial distance estimate d0. Default 1e-6.</summary>
    public float D0 { get; init; } = 1e-6f;
    /// <summary>D-Adaptation per-step growth cap (Prodigy growth_rate). Default +inf (uncapped).</summary>
    public float DGrowthRate { get; init; } = float.PositiveInfinity;
    /// <summary>Schedule-Free SGD interpolation factor β for the y-update
    /// <c>y = (1-β)z + βx</c> (Defazio et al., 2024). Default 0.9 — the
    /// paper's momentum-equivalent default.</summary>
    public float SfBeta { get; init; } = 0.9f;

    /// <summary>
    /// L-BFGS history size m: how many (s, y) curvature pairs are retained. Default 10.
    /// </summary>
    /// <remarks>
    /// This is the memory/quality knob and the reason L-BFGS exists at all — full BFGS stores a dense n-by-n
    /// inverse Hessian, which is impossible at network scale, while L-BFGS reconstructs its action from the
    /// last m curvature pairs. Cost is 2*m float vectors the size of the whole parameter set, so m = 10 on a
    /// 10M-parameter model is 800 MB of optimizer state. Nocedal and Wright recommend m in [3, 20]; larger
    /// values buy diminishing curvature accuracy for strictly linear memory growth.
    /// </remarks>
    public int LbfgsMemorySize { get; init; } = 10;

    /// <summary>
    /// Trust-region radius used by the Cauchy-point step. Default 1.
    /// </summary>
    /// <remarks>
    /// Held FIXED across fused steps. Classical trust region rescales the radius from the ratio of actual to
    /// predicted reduction, which needs the loss at the trial point; the fused step has one gradient and no
    /// loss evaluation, so the radius is whatever the caller set. Callers that adapt it do so between
    /// configurations, which is also where AiDotNet's TrustRegionOptimizer updates it (per epoch, in
    /// UpdateAdaptiveParameters, not per step).
    /// </remarks>
    public float TrustRegionRadius { get; init; } = 1f;

    /// <summary>
    /// SGD-with-momentum: use Nesterov accelerated gradient rather than classical momentum.
    /// Default <c>false</c> (classical).
    /// </summary>
    /// <remarks>
    /// <c>SgdMomentumUpdateSimd</c> has always accepted a nesterov flag, but the plan passed a
    /// hardcoded <c>false</c>, so a Nesterov optimizer routed through the fused path silently ran
    /// CLASSICAL momentum instead — a different algorithm, with no error. This surfaces the flag so
    /// the caller's choice reaches the kernel.
    /// </remarks>
    public bool Nesterov { get; init; }

    /// <summary>
    /// SGD-momentum and RMSprop: the velocity carries the learning rate (SGD: <c>v = momentum*v + lr*g; p -= v</c>;
    /// RMSprop: <c>m = momentum*m + lr*g/denom; p -= m</c>) instead of factoring the learning rate out at the
    /// parameter update. Matches TensorFlow 1's <c>RMSPropOptimizer</c> and optimizers that scale each gradient as it
    /// arrives under a learning-rate schedule. Not combinable with <see cref="Nesterov"/>.
    /// </summary>
    public bool VelocityIncludesLearningRate { get; init; }

    /// <summary>
    /// RMSprop only: starting value of the running mean-square buffer <c>v</c>. Default <c>0</c> (PyTorch
    /// <c>RMSprop</c>). TensorFlow 1's <c>RMSPropOptimizer</c> starts the mean square at <c>1</c>. Must be finite
    /// and &gt;= 0.
    /// </summary>
    public float InitialMeanSquare { get; init; }

    /// <summary>
    /// RMSprop only: when <c>true</c>, adds <c>eps</c> inside the square root (<c>sqrt(v + eps)</c>, matching
    /// TensorFlow 1's <c>RMSPropOptimizer</c>) instead of outside (<c>sqrt(v) + eps</c>, PyTorch's default).
    /// </summary>
    public bool EpsilonInsideRoot { get; init; }

    /// <summary>
    /// FTRL-Proximal's β term in the per-coordinate learning rate <c>α / (β + √n)</c>. Default 0.
    /// </summary>
    /// <remarks>
    /// The kernel previously computed <c>√n / α</c> for the denominator, i.e. it assumed β = 0.
    /// Callers whose FTRL uses a non-zero β (McMahan et al. 2013 uses β = 1) therefore could not be
    /// expressed, and fusing them would have changed the effective learning-rate schedule. Keeping the
    /// default at 0 preserves the previous behaviour exactly for existing callers.
    /// </remarks>
    public float FtrlBeta { get; init; }

    /// <summary>
    /// ADMM's penalty parameter ρ, which sets how hard the primal variable is pulled toward the split
    /// variable z. Default 1.
    /// </summary>
    /// <remarks>
    /// ρ scales the augmented-Lagrangian coupling term in the x-step. The z-step receives the already
    /// normalized L1 threshold through <see cref="L1"/>: callers that start from a regularization strength
    /// λ pass λ/ρ. The prox argument remains <c>x + u</c>; dividing that argument by ρ would implement a
    /// different algorithm.
    /// </remarks>
    public float AdmmRho { get; init; } = 1f;

    /// <summary>
    /// LAMB: upper clip applied to the layer-wise trust ratio <c>||w|| / ||update||</c>. Default 0: no clip.
    /// </summary>
    /// <remarks>
    /// Clipping changes the step LAMB takes for any layer whose ratio exceeds the bound, so a caller whose eager LAMB
    /// clips (AiDotNet's defaults to 10) must pass the same bound or the fused and eager paths diverge.
    /// </remarks>
    public float LambMaxTrustRatio { get; init; }

    /// <summary>
    /// LAMB: run the bias-uncorrected variant (no <c>1 - beta^t</c> division of the moments). Default <c>false</c>,
    /// i.e. bias-corrected, as in the paper.
    /// </summary>
    public bool LambDisableBiasCorrection { get; init; }

    /// <summary>
    /// AMSGrad only: apply the weight decay DECOUPLED (AdamW, Loshchilov &amp; Hutter 2019) instead of as an L2
    /// term folded into the gradient. When true the step first scales the parameter by <c>1 - lr·wd</c> and then
    /// runs AMSGrad with no decay - PyTorch <c>AdamW(amsgrad=True)</c>'s order. Default false keeps
    /// <c>Adam(amsgrad=True)</c>'s coupled <c>g += wd·p</c>. Without it an AdamW+AMSGrad caller had its decoupled
    /// decay silently turned into L2 regularization, a different optimizer from the eager one.
    /// </summary>
    public bool DecoupledWeightDecay { get; init; }

    /// <summary>
    /// AMSGrad without bias correction: Reddi, Kale and Kumar (2018), Algorithm 2. Default <c>false</c> keeps
    /// PyTorch's <c>amsgrad=True</c> (first moment over 1 - beta1^t, running max over 1 - beta2^t). Every backend's
    /// AMSGrad kernel implements the corrected form, so the uncorrected one is reached exactly through
    /// <see cref="FusedOptimizer.ToUncorrectedAmsgrad(ref float, ref float, float, float, int)"/>.
    /// </summary>
    public bool AmsgradDisableBiasCorrection { get; init; }

    /// <summary>
    /// With <see cref="AmsgradDisableBiasCorrection"/>: the caller's beta1 before it was narrowed to float. The plan
    /// then weights gradients by the exact 1 - beta1 instead of 1 - (float)beta1, an error bias correction would
    /// cancel but the uncorrected update keeps. Null (default) uses the float beta as given.
    /// </summary>
    public double? AmsgradExactBeta1 { get; init; }

    /// <summary>As <see cref="AmsgradExactBeta1"/>, for beta2 (1 - (float)0.999 is 1.3e-5 relative off 0.001).</summary>
    public double? AmsgradExactBeta2 { get; init; }
    /// <summary>
    /// Validates the hyperparameters that would otherwise produce undefined or
    /// divergent fused-optimizer math, throwing <see cref="ArgumentOutOfRangeException"/>
    /// at configuration time rather than silently corrupting a training run.
    /// Called by <c>CompiledTrainingPlan.ConfigureOptimizer*</c> before the
    /// per-step closures capture these values.
    /// </summary>
    public void Validate()
    {
        if (VelocityIncludesLearningRate && Nesterov)
            throw new ArgumentException(
                "VelocityIncludesLearningRate is defined for classical momentum only; it cannot be combined with Nesterov.");
        if (!(HyperLr >= 0f) || float.IsNaN(HyperLr))
            throw new ArgumentOutOfRangeException(nameof(HyperLr), HyperLr,
                "Hypergradient-SGD HyperLr (β) must be >= 0.");
        if (!(D0 > 0f) || float.IsNaN(D0))
            throw new ArgumentOutOfRangeException(nameof(D0), D0,
                "D-Adaptation initial distance estimate D0 must be > 0.");
        if (!(DGrowthRate >= 1f))   // +inf is allowed (uncapped); only < 1 (incl. NaN) is rejected
            throw new ArgumentOutOfRangeException(nameof(DGrowthRate), DGrowthRate,
                "D-Adaptation DGrowthRate must be >= 1 (per-step growth cap; +inf = uncapped).");
        if (!(SfBeta >= 0f && SfBeta <= 1f))
            throw new ArgumentOutOfRangeException(nameof(SfBeta), SfBeta,
                "Schedule-Free SfBeta must be in [0, 1].");
        // float.IsFinite is .NET Core 2.1+ / netstandard2.1 and does not exist on net471, which this
        // library still targets. float.IsInfinity does, and the negated comparison already rejects NaN
        // (!(NaN > 0) is true) and -inf, so this covers the same set on every target.
        if (!(AdmmRho > 0f) || float.IsInfinity(AdmmRho))
            throw new ArgumentOutOfRangeException(nameof(AdmmRho), AdmmRho,
                "ADMM penalty parameter AdmmRho must be finite and > 0.");
        if (!(LambMaxTrustRatio >= 0f) || float.IsInfinity(LambMaxTrustRatio))
            throw new ArgumentOutOfRangeException(nameof(LambMaxTrustRatio), LambMaxTrustRatio,
                "LAMB LambMaxTrustRatio must be finite and >= 0 (0 disables the clip).");
        if (!(InitialMeanSquare >= 0f) || float.IsInfinity(InitialMeanSquare))
            throw new ArgumentOutOfRangeException(nameof(InitialMeanSquare), InitialMeanSquare,
                "RMSprop InitialMeanSquare must be finite and >= 0.");
        if (!(Momentum >= 0f) || float.IsInfinity(Momentum))
            throw new ArgumentOutOfRangeException(nameof(Momentum), Momentum,
                "Momentum must be finite and >= 0.");
        // The exact betas divide (1 - beta) by (1 - (float)beta) and take a square root of the beta2 ratio: a value
        // of 1 zeroes the learning rate and one above 1 makes it NaN. The negated range check also rejects NaN.
        if (AmsgradExactBeta1 is double exactBeta1 && !(exactBeta1 >= 0.0 && exactBeta1 < 1.0))
            throw new ArgumentOutOfRangeException(nameof(AmsgradExactBeta1), exactBeta1,
                "AMSGrad AmsgradExactBeta1 must be in [0, 1).");
        if (AmsgradExactBeta2 is double exactBeta2 && !(exactBeta2 >= 0.0 && exactBeta2 < 1.0))
            throw new ArgumentOutOfRangeException(nameof(AmsgradExactBeta2), exactBeta2,
                "AMSGrad AmsgradExactBeta2 must be in [0, 1).");
    }
}

/// <summary>Optimizer type for fused parameter updates.</summary>
public enum OptimizerType
{
    /// <summary>SGD: param -= lr * grad</summary>
    SGD = 0,
    /// <summary>SGD with momentum (classical or Nesterov)</summary>
    SGDMomentum = 1,
    /// <summary>Adam: adaptive learning rate with momentum + RMSprop</summary>
    Adam = 2,
    /// <summary>AdamW: Adam with decoupled weight decay</summary>
    AdamW = 3,
    /// <summary>Adagrad: accumulated squared gradients</summary>
    Adagrad = 4,
    /// <summary>RMSprop: running average of squared gradients</summary>
    RMSprop = 5,
    /// <summary>Lion: sign-based optimizer (Google Brain, 2023)</summary>
    Lion = 6,
    /// <summary>AdaMax: Adam with infinity norm</summary>
    AdaMax = 7,
    /// <summary>AMSGrad: Adam with max past squared gradients</summary>
    AMSGrad = 8,
    /// <summary>Nadam: Adam with Nesterov momentum</summary>
    Nadam = 9,
    /// <summary>AdaDelta: adaptive without global learning rate</summary>
    AdaDelta = 10,
    /// <summary>LARS: Layer-wise Adaptive Rate Scaling</summary>
    LARS = 11,
    /// <summary>LAMB: Layer-wise Adaptive Moments</summary>
    LAMB = 12,
    /// <summary>FTRL: Follow The Regularized Leader</summary>
    FTRL = 13,
    /// <summary>RAdam: Rectified Adam (Liu et al., 2020)</summary>
    RAdam = 14,
    /// <summary>SparseAdam: Adam variant for sparse gradients</summary>
    SparseAdam = 15,
    /// <summary>ASGD: Averaged Stochastic Gradient Descent (Polyak/Ruppert)</summary>
    ASGD = 16,
    /// <summary>Rprop: Resilient back-propagation (Riedmiller, 1993)</summary>
    Rprop = 17,
    /// <summary>LBFGS: Limited-memory BFGS (closure-based, see <c>LBFGSOptimizer</c>)</summary>
    LBFGS = 18,
    /// <summary>Hypergradient SGD: online lr tuning via gradient inner product (Baydin et al., 2018)</summary>
    HypergradientSGD = 19,
    /// <summary>Schedule-Free SGD: scheduler-free, weighted-average evaluation (Defazio et al., 2024)</summary>
    ScheduleFreeSGD = 20,
    /// <summary>D-Adaptation SGD: learning-rate-free SGD (Defazio &amp; Mishchenko, 2023)</summary>
    DAdaptationSGD = 21,

    /// <summary>Proximal gradient descent with an L1 proximal operator (ISTA):
    /// <c>z = param - lr*grad; param = sign(z) * max(|z| - lr*l1, 0)</c>.
    /// The L1 strength travels in <see cref="FusedOptimizerExtras.L1"/>.</summary>
    /// <remarks>
    /// The soft-threshold is what makes this proximal gradient descent rather than SGD with an L1 penalty
    /// added to the gradient: it drives coordinates to EXACTLY zero instead of merely shrinking them, which
    /// is the entire reason to choose the method. A subgradient step cannot do that — it oscillates around
    /// zero at a scale set by the learning rate.
    /// </remarks>
    ProximalL1 = 22,

    /// <summary>Trust-region Cauchy-point step with B = I:
    /// <c>alpha = min(radius/||g||, lr); param -= alpha*g</c>.
    /// Radius travels in <see cref="FusedOptimizerExtras.TrustRegionRadius"/>.</summary>
    /// <remarks>
    /// A global reduction (||g|| couples every parameter) followed by an elementwise step — the same
    /// two-phase shape HypergradientSGD uses. The radius is fixed per configuration: adapting it requires
    /// the loss at the trial point, which a fused step has no way to obtain.
    /// </remarks>
    TrustRegion = 23,

    /// <summary>Fletcher-Reeves conjugate gradient:
    /// <c>beta = (g.g)/(g_prev.g_prev); d = -g + beta*d_prev; x += lr*d</c>,
    /// with a Powell restart to steepest descent whenever <c>d.g &gt;= 0</c>.</summary>
    /// <remarks>
    /// Structurally SGD-with-momentum where the momentum coefficient is RECOMPUTED every step from a global
    /// reduction, which is exactly why it cannot reuse the SGDMomentum kernel: that one bakes beta1 in when
    /// the plan is built. Two reductions per step (g.g for beta, d.g for the restart test) followed by an
    /// elementwise update - the same two-phase shape HypergradientSGD uses.
    ///
    /// No line search: the step length is the schedule's lr. Classical CG line-searches along d, which needs
    /// loss evaluations the fused step has no way to obtain.
    /// </remarks>
    ConjugateGradient = 24,

    /// <summary>
    /// Linearized ADMM (Boyd et al., 2011) with an L1 prox on the split variable: a gradient step on the
    /// augmented Lagrangian, a proximal step on z, and a dual ascent step on u.
    /// </summary>
    /// <remarks>
    /// Buffer slots: z = m, u = v. The penalty parameter travels in
    /// <see cref="FusedOptimizerExtras.AdmmRho"/> and the prox threshold in
    /// <see cref="FusedOptimizerExtras.L1"/>, where 0 means an unregularized split (the soft-threshold
    /// becomes the identity). Callers starting from a regularization strength lambda pass lambda/rho,
    /// because Boyd's z-step is prox_{g/rho}(x + u) — rho scales the threshold, not the argument.
    /// </remarks>
    ADMM = 25
}
