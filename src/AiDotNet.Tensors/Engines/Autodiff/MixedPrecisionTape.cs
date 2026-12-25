using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Autodiff;

/// <summary>
/// Mixed-dtype reverse-mode autograd over a paired FP32 / FP16 tape — the industry-standard AMP
/// graph (docs/fp16-activation-storage-design.md, Tensors #555 Phase 1). Activations on autocast-
/// eligible ops live as <see cref="Tensor{Half}"/> nodes recorded on an inner FP16
/// <see cref="GradientTape{T}"/>; everything else (params, norms, softmax, loss) stays FP32 on a
/// second inner tape. The two tapes are joined at differentiable cast boundaries by
/// <see cref="MixedPrecisionCast"/>: a cast's local Jacobian is the identity, so its backward simply
/// moves the gradient across the dtype boundary.
///
/// <para><b>Why a fixpoint and not one pass.</b> A single-type <see cref="GradientTape{T}"/> cannot
/// record a cast edge — the FP32 tape sees an up-cast output as a parentless leaf and the FP16 tape
/// sees a down-cast output as a leaf. So the backward is driven as a Gauss-Seidel sweep over the cast
/// boundaries: run the FP32 backward (ones at loss + any grads bridged in from FP16 at down-cast
/// inputs), bridge the FP32 grads at up-cast outputs down into FP16 seeds, run the FP16 backward,
/// bridge the FP16 grads at down-cast outputs up into FP32 seeds, repeat. Each boundary tensor's grad
/// depends only on strictly-downstream boundaries, so the sweep reaches the exact reverse-mode result
/// in at most (#cast boundaries + 1) rounds. Each round recomputes from a fresh grad dict given the
/// current boundary seeds, so there is no double-counting. A down-cast input's only consumer is the
/// cast into FP16, so seeding it with the bridged grad is its complete gradient (plus any FP32-side
/// consumers, which the walk accumulates).</para>
///
/// <para>The default all-FP32 training path never constructs this type, so it is byte-identical; this
/// is opt-in behind autocast. Gated by MixedPrecisionTapeGradientCheckTests (finite-difference vs an
/// all-FP32 reference, within FP16 tolerance) on a multi-layer interleaved chain.</para>
/// </summary>
internal sealed class MixedPrecisionTape : IDisposable
{
    private readonly GradientTape<float> _fp32;
    private readonly GradientTape<Half> _fp16;

    // Cast boundary edges, captured at forward time.
    // up-cast:   FP16 activation -> FP32 (e.g. matmul output consumed by an FP32 norm).
    private readonly List<(Tensor<Half> HalfInput, Tensor<float> FloatOutput)> _upCasts = new();
    // down-cast: FP32 activation -> FP16 (e.g. an FP32 norm output feeding an FP16 matmul).
    private readonly List<(Tensor<float> FloatInput, Tensor<Half> HalfOutput)> _downCasts = new();

    private readonly IEngine _engine;
    private bool _disposed;

    public MixedPrecisionTape(GradientTapeOptions? options = null)
    {
        _engine = AiDotNetEngine.Current;
        // The Gauss-Seidel sweep in RunSweep calls ComputeGradients on BOTH inner tapes
        // once per round. A non-persistent GradientTape clears its entries after the
        // first ComputeGradients, so every later round would silently no-op and
        // truncate the boundary propagation — gradients would be WRONG, not slow.
        // Persistent inner tapes are therefore a hard requirement, not a preference.
        var tapeOptions = options ?? GradientTapeOptions.Default;
        if (!tapeOptions.Persistent)
        {
            throw new ArgumentException(
                "MixedPrecisionTape requires GradientTapeOptions.Persistent=true: its multi-round " +
                "cast-boundary sweep re-runs ComputeGradients over the same recorded graph, which a " +
                "non-persistent tape clears after the first call.", nameof(options));
        }
        // Order matters only for disposal symmetry; both set their own ThreadStatic Current<T>.
        _fp32 = new GradientTape<float>(tapeOptions);
        _fp16 = new GradientTape<Half>(tapeOptions);
    }

    public GradientTape<float> Fp32Tape => _fp32;
    public GradientTape<Half> Fp16Tape => _fp16;

    /// <summary>Down-cast an FP32 activation into FP16 storage and record the bridge edge.</summary>
    public Tensor<Half> CastToFp16(Tensor<float> x)
    {
        if (x is null) throw new ArgumentNullException(nameof(x));
        var h = MixedPrecisionCast.CastToFp16(x);
        _downCasts.Add((x, h));
        return h;
    }

    /// <summary>Up-cast an FP16 activation to FP32 (e.g. at a norm/softmax boundary) and record the edge.</summary>
    public Tensor<float> CastToFp32(Tensor<Half> h)
    {
        if (h is null) throw new ArgumentNullException(nameof(h));
        var f = MixedPrecisionCast.CastToFp32(h);
        _upCasts.Add((h, f));
        return f;
    }

    /// <summary>Result of a mixed-precision backward: FP32 grads (inputs, FP32 params) and FP16 grads (FP16 params).</summary>
    public sealed class MixedGrads
    {
        public Dictionary<Tensor<float>, Tensor<float>> Fp32 { get; }
        public Dictionary<Tensor<Half>, Tensor<Half>> Fp16 { get; }
        public MixedGrads(Dictionary<Tensor<float>, Tensor<float>> fp32, Dictionary<Tensor<Half>, Tensor<Half>> fp16)
        {
            Fp32 = fp32;
            Fp16 = fp16;
        }
    }

    /// <summary>Result of a loss-scaled mixed-precision backward. All gradients are FP32 (the
    /// optimizer's master-weight space), already unscaled by the loss scale. <see cref="FoundInfNan"/>
    /// signals an FP16 overflow this step (drives <see cref="GradScaler.Update"/> backoff; the caller
    /// should skip the optimizer step).</summary>
    public sealed class ScaledMixedGrads
    {
        public Dictionary<Tensor<float>, Tensor<float>> Fp32 { get; }
        public Dictionary<Tensor<Half>, Tensor<float>> Fp16Params { get; }
        public bool FoundInfNan { get; }
        public ScaledMixedGrads(Dictionary<Tensor<float>, Tensor<float>> fp32, Dictionary<Tensor<Half>, Tensor<float>> fp16Params, bool foundInfNan)
        {
            Fp32 = fp32;
            Fp16Params = fp16Params;
            FoundInfNan = foundInfNan;
        }
    }

    /// <summary>
    /// Reverse-mode gradients of <paramref name="loss"/> (FP32 scalar) across the mixed-dtype graph.
    /// Returns the last sweep's FP32 and FP16 grad dictionaries (exact reverse-mode values).
    /// </summary>
    public MixedGrads ComputeGradients(Tensor<float> loss)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(MixedPrecisionTape));
        if (loss is null) throw new ArgumentNullException(nameof(loss));
        return RunSweep(loss, 1f);
    }

    /// <summary>
    /// Loss-scaled mixed-precision backward (Micikevicius et al. AMP). The backward seed is multiplied
    /// by <paramref name="scaler"/>.Scale so small FP16 gradients stay in FP16's representable range
    /// instead of flushing to zero; the returned gradients are cast UP to FP32 and then unscaled, so the
    /// unscale itself cannot re-underflow (PyTorch keeps the grad accumulator in FP32 for exactly this
    /// reason). An FP16 overflow surfaces as inf/nan after the up-cast and is reported in
    /// <see cref="ScaledMixedGrads.FoundInfNan"/> for the dynamic backoff schedule.
    /// </summary>
    public ScaledMixedGrads ComputeGradients(Tensor<float> loss, GradScaler scaler)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(MixedPrecisionTape));
        if (loss is null) throw new ArgumentNullException(nameof(loss));
        if (scaler is null) throw new ArgumentNullException(nameof(scaler));

        var scaled = RunSweep(loss, scaler.Scale);

        // Move everything into FP32 (optimizer master space) BEFORE unscaling.
        var fp32 = scaled.Fp32;
        var fp16Params = new Dictionary<Tensor<Half>, Tensor<float>>(scaled.Fp16.Count, ReferenceEqualityComparer<Tensor<Half>>.Instance);
        foreach (var kv in scaled.Fp16)
            fp16Params[kv.Key] = MixedPrecisionCast.CastToFp16Backward(kv.Value); // FP16 grad -> FP32 (lossless up-cast)

        // Unscale in FP32; OR the inf/nan flags from both spaces. fp16Params has Half keys / float
        // values (already up-cast above), so it isn't a Tensor<T>->Tensor<T> map — unscale its float
        // values directly with the same 1/scale factor.
        bool infNan = scaler.UnscaleGradients(fp32);
        float invScale = 1f / scaler.Scale;
        foreach (var kv in fp16Params)
        {
            using var spanLease = kv.Value.LeaseWritable();
            var span = spanLease.Span;
            int len = span.Length;
            int i = 0;
#if NET5_0_OR_GREATER
            if (len >= System.Numerics.Vector<float>.Count)
            {
                ref float dstRef = ref MemoryMarshal.GetReference(span);
                int width = System.Numerics.Vector<float>.Count;
                var vScale = new System.Numerics.Vector<float>(invScale);
                var vZero = System.Numerics.Vector<float>.Zero;
                for (; i <= len - width; i += width)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dstRef, i))) * vScale;
                    Unsafe.WriteUnaligned(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dstRef, i)), v);
                    if (!infNan)
                    {
                        // (v - v) == 0 iff every lane is finite (NaN - NaN = NaN, Inf - Inf = NaN).
                        var diff = v - v;
                        if (!System.Numerics.Vector.EqualsAll(diff, vZero))
                            infNan = true;
                    }
                }
            }
#endif
            for (; i < len; i++)
            {
                float val = span[i] * invScale;
                span[i] = val;
                if (float.IsNaN(val) || float.IsInfinity(val)) infNan = true;
            }
        }
        return new ScaledMixedGrads(fp32, fp16Params, infNan);
    }

    private MixedGrads RunSweep(Tensor<float> loss, float seedValue)
    {
        // Seed at the loss (FP32) = seedValue * dL/dL. seedValue folds in the loss scale (1 when unscaled).
        var onesData = new float[loss.Length];
        onesData.AsSpan().Fill(seedValue);
        var lossSeed = new Tensor<float>(onesData, loss._shape);

        // Boundary seeds carried across sweeps (double-buffered to avoid per-round allocations).
        // bridgedToFp32: grad bridged FROM FP16 INTO the FP32 tape at each down-cast's FP32 input.
        var bridgedToFp32 = new Dictionary<Tensor<float>, Tensor<float>>(
            _downCasts.Count, ReferenceEqualityComparer<Tensor<float>>.Instance);
        var nextToFp32 = new Dictionary<Tensor<float>, Tensor<float>>(
            _downCasts.Count, ReferenceEqualityComparer<Tensor<float>>.Instance);
        // bridgedToFp16: grad bridged FROM FP32 INTO the FP16 tape at each up-cast's FP16 input.
        var bridgedToFp16 = new Dictionary<Tensor<Half>, Tensor<Half>>(
            _upCasts.Count, ReferenceEqualityComparer<Tensor<Half>>.Instance);
        var nextToFp16 = new Dictionary<Tensor<Half>, Tensor<Half>>(
            _upCasts.Count, ReferenceEqualityComparer<Tensor<Half>>.Instance);

        var seeds32 = new List<KeyValuePair<Tensor<float>, Tensor<float>>>(1 + _downCasts.Count);
        var seeds16 = new List<KeyValuePair<Tensor<Half>, Tensor<Half>>>(_upCasts.Count);

        Dictionary<Tensor<float>, Tensor<float>> fp32Grads = new(ReferenceEqualityComparer<Tensor<float>>.Instance);
        Dictionary<Tensor<Half>, Tensor<Half>> fp16Grads = new(ReferenceEqualityComparer<Tensor<Half>>.Instance);

        int maxRounds = _upCasts.Count + _downCasts.Count + 2;
        int prevToFp32Keys = -1, prevToFp16Keys = -1;

        for (int round = 0; round < maxRounds; round++)
        {
            // ── FP32 backward: ones at loss + everything bridged up from FP16 so far. ──
            seeds32.Clear();
            seeds32.Add(new KeyValuePair<Tensor<float>, Tensor<float>>(loss, lossSeed));
            foreach (var kv in bridgedToFp32) seeds32.Add(kv);

            if (_fp32.EntryCount > 0)
                fp32Grads = _fp32.ComputeGradients(loss, sources: null, createGraph: false, seedOverride: seeds32);

            // Bridge FP32 -> FP16 at up-cast outputs: grad at the FP32 cast output, cast DOWN to FP16,
            // accumulated at the FP16 cast input (several up-casts may share one FP16 input).
            nextToFp16.Clear();
            for (int u = 0; u < _upCasts.Count; u++)
            {
                var (halfIn, floatOut) = _upCasts[u];
                if (!fp32Grads.TryGetValue(floatOut, out var gOut)) continue;
                var bridged = MixedPrecisionCast.CastToFp32Backward(gOut); // FP32 grad -> FP16 grad
                nextToFp16[halfIn] = nextToFp16.TryGetValue(halfIn, out var ex)
                    ? _engine.TensorAdd(ex, bridged)
                    : bridged;
            }
            var tmp16 = bridgedToFp16;
            bridgedToFp16 = nextToFp16;
            nextToFp16 = tmp16;

            // ── FP16 backward: seeded at the up-cast FP16 inputs. ──
            if (_fp16.EntryCount > 0 && bridgedToFp16.Count > 0)
            {
                seeds16.Clear();
                foreach (var kv in bridgedToFp16) seeds16.Add(kv);
                // `loss` arg is unused on the seeded slow path (guards bypass it); pass a recorded
                // FP16 tensor as a harmless placeholder.
                var placeholder = seeds16[0].Key;
                fp16Grads = _fp16.ComputeGradients(placeholder, sources: null, createGraph: false, seedOverride: seeds16);
            }

            // Bridge FP16 -> FP32 at down-cast outputs: grad at the FP16 cast output, cast UP to FP32,
            // accumulated at the FP32 cast input.
            nextToFp32.Clear();
            for (int d = 0; d < _downCasts.Count; d++)
            {
                var (floatIn, halfOut) = _downCasts[d];
                if (!fp16Grads.TryGetValue(halfOut, out var gHalf)) continue;
                var bridged = MixedPrecisionCast.CastToFp16Backward(gHalf); // FP16 grad -> FP32 grad
                nextToFp32[floatIn] = nextToFp32.TryGetValue(floatIn, out var ex)
                    ? _engine.TensorAdd(ex, bridged)
                    : bridged;
            }
            var tmp32 = bridgedToFp32;
            bridgedToFp32 = nextToFp32;
            nextToFp32 = tmp32;

            // Convergence: once the set of seeded boundaries stops growing, one more round has already
            // refreshed values from fully-seeded downstream, so the result is exact.
            if (bridgedToFp32.Count == prevToFp32Keys && bridgedToFp16.Count == prevToFp16Keys && round > 0)
                break;
            prevToFp32Keys = bridgedToFp32.Count;
            prevToFp16Keys = bridgedToFp16.Count;
        }

        return new MixedGrads(fp32Grads, fp16Grads);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        // Dispose in reverse construction order so each restores the correct ThreadStatic Current<T>.
        _fp16.Dispose();
        _fp32.Dispose();
    }
}
