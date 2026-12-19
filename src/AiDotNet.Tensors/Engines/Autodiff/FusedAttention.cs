using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Autodiff;

/// <summary>
/// Config for <see cref="FusedAttention{T}.Forward"/> — softmax scale,
/// causal mask, per-axis block sizes, dropout, and whether to return
/// the (large) attention-weight matrix.
///
/// <para>Uses nullable properties + industry-standard defaults so a
/// zero-config call still runs sensibly. Defaults match PyTorch's
/// <c>torch.nn.functional.scaled_dot_product_attention</c>: scale is
/// <c>1/sqrt(headDim)</c>, causal is false, block size is auto (picked
/// by the kernel based on seqLen), no dropout.</para>
/// </summary>
public sealed class FlashAttentionConfig
{
    /// <summary>Softmax scale. When null, defaults to <c>1 / sqrt(headDim)</c>.</summary>
    public double? Scale { get; set; }

    /// <summary>Synonym for <see cref="Scale"/> — the issue spec uses
    /// <c>ScaleFactor</c>; we accept either.</summary>
    public double? ScaleFactor { get => Scale; set => Scale = value; }

    /// <summary>When true, applies the autoregressive causal mask.
    /// Honours <see cref="QueryOffset"/> so <c>q_i</c> attends to all
    /// <c>k_j</c> where <c>j &lt;= queryOffset + i</c>.</summary>
    public bool IsCausal { get; set; }

    /// <summary>When true, returns the attention-weight matrix. Allocates
    /// an extra <c>[B, H, seqQ, seqK]</c> tensor; leave false for inference
    /// when you only need the output.</summary>
    public bool ReturnAttentionWeights { get; set; }

    /// <summary>Block size along the query axis. Null = auto.
    /// <para><b>RESERVED.</b> Forward currently dispatches to the engine's
    /// tuned SDPA kernel (no bias) or a GEMM chain (with bias); neither
    /// reads this value today. Persisted on the config so existing callers
    /// and the future block-tiled fast path agree on the knob — setting it
    /// is harmless but has no effect on the hot path. Wire-through lands
    /// with the block-tiled bias-aware kernel.</para></summary>
    public int? BlockSizeQ { get; set; }

    /// <summary>Block size along the key / value axis. Null = auto.
    /// <para><b>RESERVED.</b> Same status as <see cref="BlockSizeQ"/>:
    /// unread by the current Forward paths, persisted for future block-
    /// tiled kernels.</para></summary>
    public int? BlockSizeKV { get; set; }

    /// <summary>Back-compat single knob — sets both <see cref="BlockSizeQ"/>
    /// and <see cref="BlockSizeKV"/> at once. Reads <see cref="BlockSizeQ"/>.
    /// <para><b>RESERVED</b> — see <see cref="BlockSizeQ"/>.</para></summary>
    public int? BlockSize
    {
        get => BlockSizeQ;
        set { BlockSizeQ = value; BlockSizeKV = value; }
    }

    /// <summary>Offset of the query sequence within the full KV history.
    /// For KV-cache / autoregressive inference where Q is a slice (often
    /// length 1 at decode time) and K/V represent the full past-plus-
    /// current context. Causal mask honours the offset so the query
    /// token correctly attends to every past key.
    /// <para>Only meaningful together with <see cref="IsCausal"/>: the offset
    /// positions the causal window, and noncausal attention already sees every
    /// key. A nonzero offset with <see cref="IsCausal"/> false is rejected
    /// rather than silently ignored. When causal, it must satisfy
    /// <c>QueryOffset + seqQ &lt;= seqKV</c>; when noncausal, seqQ and seqKV are
    /// independent and queries may outnumber memory tokens.</para></summary>
    public int QueryOffset { get; set; }

    /// <summary>Dropout rate applied to the post-softmax weights. Null
    /// means "no dropout"; 0.0 matches but preserves explicit intent.
    /// Applied only during training — inference callers should leave
    /// this null.</summary>
    public double? DropoutRate { get; set; }

    /// <summary>
    /// When true, dispatch through the block-tiled online-softmax
    /// <see cref="FlashAttention2"/> kernel (forward + backward) instead
    /// of materialising the full score matrix. O(seqLen) intermediate
    /// memory — required for long-context (seq ≥ 4k). Today gated to
    /// <c>T == float</c>; falls back to the standard path for other T.
    /// </summary>
    public bool UseFlashAttention2 { get; set; }

    /// <summary>
    /// Mixed-precision opt-in for <c>T == double</c> callers: run the attention
    /// kernel internally in <c>float</c> (FlashAttention-2), then upcast the result
    /// back to <c>double</c>. AVX2 packs 8 floats vs 4 doubles per register, so the
    /// FP32-internal kernel is ~2× the throughput of the full FP64 path, and it
    /// inherits FlashAttention-2's O(seqLen) memory — the win that dominates SD-UNet
    /// self-attention at seqLen≥1024 on the FP64 model surface (#467 Phase A).
    /// <para>
    /// This is LOSSY (FP32 accumulation, ~1e-3 relative vs the FP64 reference), so
    /// it is opt-in and intended for inference where FP32 accuracy suffices. No-op
    /// when <c>T != double</c> (float already runs the float kernel; Half is
    /// unaffected). Like the FlashAttention-2 path it cannot return attention
    /// weights (the block-tiled kernel never materialises the score matrix).
    /// </para>
    /// </summary>
    public bool Float32Precision { get; set; }

    /// <summary>Default configuration — every field at its spec default.</summary>
    public static FlashAttentionConfig Default => new();
}

/// <summary>
/// Generic CPU-path fused attention with the full PyTorch-parity feature
/// set the existing <see cref="IEngine.ScaledDotProductAttention{T}"/>
/// lacks:
/// <list type="bullet">
/// <item>Rank-3 input support — <c>[batch, seqLen, headDim]</c> is
///       promoted to <c>[batch, 1, seqLen, headDim]</c>.</item>
/// <item>Optional <c>attentionBias</c> added to the score matrix
///       before softmax — covers ALiBi, T5 relative-position, and
///       custom additive masks.</item>
/// <item>Causal toggle, block-size override, optional weights return.</item>
/// </list>
///
/// <para>Delegates to the engine's tuned
/// <see cref="IEngine.ScaledDotProductAttention{T}"/> for the common
/// bias-free case. When <paramref name="attentionBias"/> is supplied
/// the routine composes the path manually via MatMul + bias add +
/// softmax + MatMul, which is still GEMM-dominated but loses the fast
/// block-tiled softmax. Fine for correctness / infrequent bias use;
/// block-tiled bias-aware kernel is future work.</para>
/// </summary>
public static class FusedAttention<T>
{
    // Supported element types. Attention uses fractional scale
    // (1/sqrt(headDim)), softmax probabilities, and -Inf causal masks —
    // none of which are meaningful for integer T. The IEngine's
    // ScaledDotProductAttention and the engine's softmax only ship
    // float / double / Half code paths; passing int/long would either
    // quantize the scale to zero or throw deep inside numOps.FromDouble.
    // Fail fast at entry with an actionable message instead of producing
    // silent garbage or a misleading exception from the numeric-ops layer.
    private static readonly HashSet<Type> s_supportedTypes = new()
    {
        typeof(float), typeof(double), typeof(System.Half),
    };

    private static void EnsureSupportedElementType()
    {
        if (!s_supportedTypes.Contains(typeof(T)))
            throw new NotSupportedException(
                $"FusedAttention<{typeof(T).Name}> is not supported. The implementation relies on " +
                "fractional softmax scale, softmax probabilities, and -Inf causal masks — use " +
                "float, double, or System.Half as the element type.");
    }

    /// <summary>
    /// Forward pass. Returns (Output, AttentionWeights) — weights is null
    /// unless <see cref="FlashAttentionConfig.ReturnAttentionWeights"/> is
    /// set.
    /// </summary>
    /// <exception cref="NotSupportedException">
    /// <typeparamref name="T"/> is not a floating-point type
    /// (<c>float</c>, <c>double</c>, or <c>System.Half</c>).
    /// </exception>
    public static (Tensor<T> Output, Tensor<T>? AttentionWeights) Forward(
        Tensor<T> query,
        Tensor<T> key,
        Tensor<T> value,
        FlashAttentionConfig? config = null,
        Tensor<T>? attentionBias = null,
        IEngine? engine = null)
    {
        EnsureSupportedElementType();
        if (query is null) throw new ArgumentNullException(nameof(query));
        if (key   is null) throw new ArgumentNullException(nameof(key));
        if (value is null) throw new ArgumentNullException(nameof(value));
        config ??= new FlashAttentionConfig();
        engine ??= new CpuEngine();

        // #467 Phase A — mixed-precision opt-in for double callers: re-run the WHOLE
        // attention path in float (8 AVX2 lanes vs 4 for double, via the float
        // SimdGemm-backed SDPA / FlashAttention-2 / bias path), then upcast the
        // result. Reusing the float Forward means rank-3 promotion, causal masking,
        // additive bias and attention-weights all behave identically — just faster
        // and lossy (FP32 accumulation). The flag is a no-op for T==float (this
        // branch is gated to double), so the recursive call can't re-enter.
        if (config.Float32Precision && typeof(T) == typeof(double))
        {
            var qf = DoubleToFloat((Tensor<double>)(object)query);
            var kf = DoubleToFloat((Tensor<double>)(object)key);
            var vf = DoubleToFloat((Tensor<double>)(object)value);
            var biasF = attentionBias is null ? null : DoubleToFloat((Tensor<double>)(object)attentionBias);
            var (fOut, fWeights) = FusedAttention<float>.Forward(qf, kf, vf, config, biasF, engine);
            var outD = (Tensor<T>)(object)FloatToDouble(fOut);
            var weightsD = fWeights is null ? null : (Tensor<T>)(object)FloatToDouble(fWeights);
            return (outD, weightsD);
        }

        // Rank normalisation — 3D [B, S, D] → 4D [B, 1, S, D]. Dispatcher
        // below always sees 4D so shape-validation lives in one place.
        bool was3D = query.Rank == 3;
        if (was3D)
        {
            if (key.Rank != 3 || value.Rank != 3)
                throw new ArgumentException(
                    "When query is rank-3, key and value must also be rank-3.");
            query = PromoteToFourD(engine, query);
            key = PromoteToFourD(engine, key);
            value = PromoteToFourD(engine, value);
        }
        if (query.Rank != 4 || key.Rank != 4 || value.Rank != 4)
            throw new ArgumentException(
                $"Attention inputs must be rank-3 or rank-4; got query rank {query.Rank}.");

        // Per-dim shape agreement. The bias path below derives B/H/headDim/Sk
        // from `query` and then reshapes `key`/`value` using those dims —
        // without this check, inputs like q:[1,2,S,D] vs k:[2,1,S,D] would be
        // silently reinterpreted into a wrong batch/head split rather than
        // rejected, producing numerically wrong attention with no exception.
        if (query._shape[0] != key._shape[0] || query._shape[0] != value._shape[0])
            throw new ArgumentException(
                $"query/key/value batch dims must match: query[0]={query._shape[0]}, " +
                $"key[0]={key._shape[0]}, value[0]={value._shape[0]}.");
        if (query._shape[1] != key._shape[1] || query._shape[1] != value._shape[1])
            throw new ArgumentException(
                $"query/key/value head dims must match: query[1]={query._shape[1]}, " +
                $"key[1]={key._shape[1]}, value[1]={value._shape[1]}.");
        if (query._shape[3] != key._shape[3])
            throw new ArgumentException(
                $"query and key must share headDim (last axis): query[3]={query._shape[3]}, " +
                $"key[3]={key._shape[3]}.");
        if (key._shape[2] != value._shape[2])
            throw new ArgumentException(
                $"key and value must share sequence length (axis 2): key[2]={key._shape[2]}, " +
                $"value[2]={value._shape[2]}.");

        // KV-cache / query-offset support (issue #198 gap D): when the caller
        // supplies a queryOffset, q_i must attend to keys k_j where
        // j <= queryOffset + i. That window is only ever consulted on the causal
        // path -- BuildCausalBias and ApplyCausalMask both run under IsCausal, and
        // every kernel read of the offset is likewise causal-gated -- so the bound
        // belongs to causal attention, and ordinary noncausal queries may outnumber
        // memory tokens. A noncausal offset is silently ignored by the kernels, so
        // it is reported here rather than accepted as a no-op.
        int queryOffset = config.QueryOffset;
        if (queryOffset < 0)
            throw new ArgumentException(
                $"QueryOffset={queryOffset} must be nonnegative.", nameof(config));
        if (!config.IsCausal && queryOffset != 0)
            throw new ArgumentException(
                $"QueryOffset={queryOffset} is only meaningful when IsCausal is true; noncausal " +
                "attention ignores the offset, so set IsCausal = true or QueryOffset = 0.",
                nameof(config));
        // Subtraction rather than queryOffset + seqQ, which overflows for a large offset.
        if (config.IsCausal && queryOffset > key._shape[2] - query._shape[2])
            throw new ArgumentException(
                $"QueryOffset={queryOffset} + seqQ={query._shape[2]} must be <= seqKV={key._shape[2]} for causal attention.",
                nameof(config));

        // FlashAttention-2 block-tiled dispatch: O(seqLen) memory, uses
        // online softmax so long-context inference (seq ≥ 4k) stays
        // tractable. Gated to T=float today (the kernel is float-only in
        // the paper; bf16 / fp16 Tensor-Core variants follow).
        if (config.UseFlashAttention2 && typeof(T) == typeof(float))
        {
            var qf = (Tensor<float>)(object)query;
            var kf = (Tensor<float>)(object)key;
            var vf = (Tensor<float>)(object)value;
            var biasF = attentionBias is null ? null : (Tensor<float>)(object)attentionBias;
            int bsQ = config.BlockSizeQ ?? 64;
            int bsKV = config.BlockSizeKV ?? 64;
            var (fOut, _lse) = FlashAttention2.Forward(
                qf, kf, vf, bsQ, bsKV, config.Scale, config.IsCausal, queryOffset, biasF);
            var outT = (Tensor<T>)(object)fOut;
            if (was3D) outT = DemoteToThreeD(engine, outT);
            // The block-tiled kernel deliberately never materialises the
            // full weights matrix; if the caller needed weights they must
            // use the standard bias path.
            if (config.ReturnAttentionWeights)
                throw new ArgumentException(
                    "UseFlashAttention2 = true does not support ReturnAttentionWeights " +
                    "(the block-tiled kernel never materialises the [B,H,Sq,Sk] matrix).",
                    nameof(config));
            return (outT, null);
        }


        // Causal no-bias → synthesize the offset-aware -inf upper-triangle
        // bias and route through the bias path. Honours queryOffset so the
        // KV-cache decoder case (seqQ=1, queryOffset=t, seqKV=t+1) masks
        // only positions > t — which is none — letting the single decode
        // token attend to every past key as expected.
        if (attentionBias is null && config.IsCausal)
        {
            attentionBias = BuildCausalBias(
                engine, query._shape[2], key._shape[2], queryOffset);
        }

        // No bias → use the engine's tuned SDPA kernel. Engine handles the
        // fast float/double BLAS path; returns attention weights via out.
        //
        // Note on memory: the engine overload always materializes the
        // [B,H,Sq,Sk] weights tensor internally via the out parameter; we
        // discard it when ReturnAttentionWeights is false. A
        // true weights-less engine overload is a follow-up — flagged so the
        // public config docstring doesn't overclaim the memory win for
        // ReturnAttentionWeights=false on the no-bias path.
        if (attentionBias is null)
        {
            var result = engine.ScaledDotProductAttention(
                query, key, value, mask: null, scale: config.Scale,
                out var weights);
            if (was3D)
                result = DemoteToThreeD(engine, result);
            // Respect ReturnAttentionWeights: if caller didn't ask, null out
            // to avoid leaking a potentially large tensor to the caller
            // (the engine still allocated it internally — see note above).
            Tensor<T>? returnedWeights = config.ReturnAttentionWeights
                ? (was3D ? DemoteToThreeD(engine, weights) : weights)
                : null;
            return (result, returnedWeights);
        }

        // Bias path: compose manually. Output = softmax(Q @ K^T * scale + bias) @ V.
        // Uses engine primitives so it still goes through tuned GEMMs.
        // TensorBatchMatMul wants rank-3 [batch, M, K]; 4D [B,H,Sq,D] is
        // collapsed to [B*H, Sq, D] and reshaped back afterwards.
        var numOps = MathHelper.GetNumericOperations<T>();
        int B = query._shape[0], H = query._shape[1];
        int Sq = query._shape[2], headDim = query._shape[3];
        int Sk = key._shape[2], Dv = value._shape[3];
        double scaleVal = config.Scale ?? 1.0 / Math.Sqrt(headDim);

        var qFlat  = engine.Reshape(query, new[] { B * H, Sq, headDim });
        var kFlat  = engine.Reshape(key,   new[] { B * H, Sk, headDim });
        var vFlat  = engine.Reshape(value, new[] { B * H, Sk, Dv });
        var kFlatT = kFlat.TransposeLast2D();                       // [B*H, headDim, Sk]

        var scoresFlat = engine.TensorBatchMatMul(qFlat, kFlatT);   // [B*H, Sq, Sk]
        scoresFlat = engine.TensorMultiplyScalar(scoresFlat, numOps.FromDouble(scaleVal));
        var scores = engine.Reshape(scoresFlat, new[] { B, H, Sq, Sk });
        scores = AddBroadcastBias(engine, scores, attentionBias);
        // IsCausal is now handled via BuildCausalBias → attentionBias above,
        // so we skip a redundant ApplyCausalMask pass when attentionBias is
        // the synthesized causal bias. For the (bias + isCausal) case the
        // caller supplied an additive bias AND wants causal — layer both.
        if (config.IsCausal && attentionBias is not null)
        {
            // Only apply the offset-aware causal mask when the caller gave
            // us their own bias; otherwise the BuildCausalBias result
            // already handles masking and re-applying would be a no-op.
            // We detect "caller-supplied bias" by checking the bias shape
            // doesn't match BuildCausalBias's canonical [1,1,Sq,Sk] form.
            if (!(attentionBias._shape.Length == 4
                  && attentionBias._shape[0] == 1
                  && attentionBias._shape[1] == 1))
            {
                scores = ApplyCausalMask(engine, scores, numOps, config.QueryOffset);
            }
        }
        var weightsFull = engine.TensorSoftmax(scores, axis: 3);

        var weightsFlat = engine.Reshape(weightsFull, new[] { B * H, Sq, Sk });
        var resultFlat = engine.TensorBatchMatMul(weightsFlat, vFlat); // [B*H, Sq, Dv]
        var result2 = engine.Reshape(resultFlat, new[] { B, H, Sq, Dv });
        if (was3D)
            result2 = DemoteToThreeD(engine, result2);
        Tensor<T>? maybeWeights = config.ReturnAttentionWeights
            ? (was3D ? DemoteToThreeD(engine, weightsFull) : weightsFull)
            : null;
        return (result2, maybeWeights);
    }

    private static Tensor<T> PromoteToFourD(IEngine engine, Tensor<T> t)
    {
        var newShape = new[] { t._shape[0], 1, t._shape[1], t._shape[2] };
        return engine.Reshape(t, newShape);
    }

    private static Tensor<T> DemoteToThreeD(IEngine engine, Tensor<T> t)
    {
        // Collapse the 1-head dim. When heads > 1 we leave the tensor 4D
        // — the caller asked for 3D input but the computation legitimately
        // produced a head-aware result; downstream should reshape itself.
        if (t._shape.Length == 4 && t._shape[1] == 1)
        {
            return engine.Reshape(t, new[] { t._shape[0], t._shape[2], t._shape[3] });
        }
        return t;
    }

    // #467 Phase A: contiguous element-wise narrowing/widening for the
    // Float32Precision mixed-precision path. Plain loops — the cost is O(elements)
    // and dwarfed by the GEMM-heavy attention kernel; the win is running that kernel
    // in float (8 AVX2 lanes) instead of double (4).
    private static Tensor<float> DoubleToFloat(Tensor<double> t)
    {
        using var srcLease = t.Lease();
        var src = srcLease.Span;
        var result = Tensor<float>.CreateZeros((int[])t._shape.Clone());
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        for (int i = 0; i < src.Length; i++) dst[i] = (float)src[i];
        return result;
    }

    private static Tensor<double> FloatToDouble(Tensor<float> t)
    {
        using var srcLease = t.Lease();
        var src = srcLease.Span;
        var result = Tensor<double>.CreateZeros((int[])t._shape.Clone());
        using var dstLease = result.LeaseWritable();
        var dst = dstLease.Span;
        for (int i = 0; i < src.Length; i++) dst[i] = src[i];
        return result;
    }

    private static Tensor<T> TransposeLastTwo(IEngine engine, Tensor<T> t)
    {
        // Tensor.TransposeLast2D returns a contiguous-on-demand view that
        // swaps the last two dims — exactly the K^T we need for Q @ K^T.
        return t.TransposeLast2D();
    }

    private static Tensor<T> AddBroadcastBias(IEngine engine, Tensor<T> scores, Tensor<T> bias)
    {
        // Engine TensorAdd handles the broadcast rules —
        // bias can be [B, H, Sq, Sk], [H, Sq, Sk], [1, 1, Sq, Sk], etc.
        return engine.TensorAdd(scores, bias);
    }

    private static Tensor<T> BuildCausalBias(IEngine engine, int sq, int sk, int queryOffset = 0)
    {
        // Offset-aware causal bias: position (q, k) is visible iff
        // k <= queryOffset + q. For the classic self-attention case
        // (queryOffset=0, sq=sk) this collapses to the usual lower-
        // triangular mask. For KV-cache decode (sq=1, queryOffset=t,
        // sk=t+1) only column t+0 is visible to the single query row.
        var numOps = MathHelper.GetNumericOperations<T>();
        T zero = numOps.Zero;
        T negInf = numOps.FromDouble(double.NegativeInfinity);
        var data = new T[sq * sk];
        for (int q = 0; q < sq; q++)
        {
            int rowBase = q * sk;
            int maxVisible = queryOffset + q;
            for (int k = 0; k < sk; k++)
                data[rowBase + k] = k <= maxVisible ? zero : negInf;
        }
        return new Tensor<T>(data, new[] { 1, 1, sq, sk });
    }

    private static Tensor<T> ApplyCausalMask(IEngine engine, Tensor<T> scores, INumericOperations<T> numOps, int queryOffset = 0)
    {
        // Offset-aware causal mask: positions k > queryOffset + q are masked.
        int[] shape = scores._shape;
        int b = shape[0], h = shape[1], sq = shape[2], sk = shape[3];
        if (!scores.IsContiguous) scores = scores.Contiguous();
        // Scores are normally a reshape view. Array access returns a snapshot for views;
        // the causal mask must write through the tensor's COW-aware storage instead.
        using var dataLease = scores.LeaseWritable();
        var data = dataLease.Span;
        T negInf = numOps.FromDouble(double.NegativeInfinity);
        for (int i = 0; i < b; i++)
        {
            for (int j = 0; j < h; j++)
            {
                int baseIdx = ((i * h) + j) * sq * sk;
                for (int q = 0; q < sq; q++)
                {
                    int rowBase = baseIdx + q * sk;
                    int firstMasked = queryOffset + q + 1;
                    for (int k = firstMasked; k < sk; k++)
                        data[rowBase + k] = negInf;
                }
            }
        }
        scores.IncrementVersion();
        return scores;
    }

    /// <summary>
    /// Backward pass — computes dQ / dK / dV given gradOutput, saved
    /// (Q, K, V, Output) from forward, and the same config used at forward.
    /// Uses the analytic formulation of softmax + matmul chain-rule; no
    /// reliance on the engine's autodiff tape, so it composes with any
    /// external gradient framework.
    ///
    /// <para><b>Derivation:</b> let <c>S = Q K^T * scale (+ bias)</c>,
    /// <c>P = softmax(S)</c>, <c>O = P V</c>. Then:
    /// <code>
    /// dV = P^T dO
    /// dP = dO V^T
    /// dS = softmax_backward(dP, P) = P * (dP - sum_row(dP * P))
    /// dQ = dS K * scale
    /// dK = dS^T Q * scale
    /// </code>
    /// </para>
    ///
    /// <para>Memory: for small/medium key lengths (<c>Sk &lt;= 128</c>) the straightforward path
    /// materialises the full <c>[B, H, Sq, Sk]</c> attention-weight matrix. For longer sequences
    /// (<c>Sk &gt; 128</c>) the backward is tiled over key blocks (<see cref="BackwardTiled"/>) in
    /// the FlashAttention-2 style — including the causal and additive-bias cases — so the full
    /// <c>Sq×Sk</c> intermediates are never resident: peak extra memory is O(Sq·tile), not
    /// O(Sq·Sk).</para>
    /// </summary>
    /// <exception cref="NotSupportedException">
    /// <typeparamref name="T"/> is not a floating-point type
    /// (<c>float</c>, <c>double</c>, or <c>System.Half</c>).
    /// </exception>
    /// <summary>
    /// #1662 bench-only switch: force the full-matrix backward even when the tiled path would
    /// engage, so <c>ConvParallelProbe --flashbwd</c> can measure tiled-vs-full peak memory at
    /// the same shape. Never set in production. Not thread-safe; for single-threaded benchmarking.
    /// </summary>
    internal static bool ForceFullBackwardForBench;

    public static (Tensor<T> GradQuery, Tensor<T> GradKey, Tensor<T> GradValue) Backward(
        Tensor<T> gradOutput,
        Tensor<T> query,
        Tensor<T> key,
        Tensor<T> value,
        FlashAttentionConfig? config = null,
        Tensor<T>? attentionBias = null,
        IEngine? engine = null)
    {
        EnsureSupportedElementType();
        if (gradOutput is null) throw new ArgumentNullException(nameof(gradOutput));
        if (query is null) throw new ArgumentNullException(nameof(query));
        if (key is null) throw new ArgumentNullException(nameof(key));
        if (value is null) throw new ArgumentNullException(nameof(value));
        config ??= new FlashAttentionConfig();
        engine ??= new CpuEngine();

        bool was3D = query.Rank == 3;
        if (was3D)
        {
            query = PromoteToFourD(engine, query);
            key = PromoteToFourD(engine, key);
            value = PromoteToFourD(engine, value);
            gradOutput = PromoteToFourD(engine, gradOutput);
        }

        // Recompute the forward softmax to get P — we need it for every
        // gradient below. Same pipeline as Forward's bias path.
        var numOps = MathHelper.GetNumericOperations<T>();
        int B = query._shape[0], H = query._shape[1];
        int Sq = query._shape[2], headDim = query._shape[3];
        int Sk = key._shape[2], Dv = value._shape[3];
        double scaleVal = config.Scale ?? 1.0 / Math.Sqrt(headDim);
        T scaleT = numOps.FromDouble(scaleVal);

        Tensor<T> gradQ, gradK, gradV;

        // #1662 lever #3: for long key sequences, tile the backward over key blocks so the full
        // [Sq, Sk] score/prob matrices are NEVER materialized — peak extra memory is O(Sq*tile)
        // instead of O(Sq*Sk). Handles plain, CAUSAL (fully-masked key tiles skipped — the LLM
        // long-context win), AND additive-bias attention (the bias is sliced per key tile and
        // broadcast-added to each tile's scores). Matching the full path, bias takes precedence
        // over the causal flag. Small/medium Sk keeps the full path (faster when S^2 fits).
        const int TileBk = 128;
        if (Sk > TileBk && !ForceFullBackwardForBench)
        {
            (gradQ, gradK, gradV) = BackwardTiled(
                engine, numOps, query, key, value, gradOutput,
                B, H, Sq, Sk, headDim, Dv, scaleVal, TileBk,
                isCausal: attentionBias is null && config.IsCausal, // bias precedence: no causal mask when bias present
                config.QueryOffset, attentionBias);
        }
        else
        {
            // ===== Full-matrix path (small/medium Sk only; Sk>128 — incl. causal/bias — tiles) =====
            // Recompute the forward softmax to get P — needed for every gradient below.
            var qFlat  = engine.Reshape(query, new[] { B * H, Sq, headDim });
            var kFlat  = engine.Reshape(key,   new[] { B * H, Sk, headDim });
            var vFlat  = engine.Reshape(value, new[] { B * H, Sk, Dv });
            var kFlatT = kFlat.TransposeLast2D();

            var scoresFlat = engine.TensorBatchMatMul(qFlat, kFlatT);
            scoresFlat = engine.TensorMultiplyScalar(scoresFlat, scaleT);
            var scores = engine.Reshape(scoresFlat, new[] { B, H, Sq, Sk });
            if (attentionBias is not null)
                scores = AddBroadcastBias(engine, scores, attentionBias);
            else if (config.IsCausal)
                scores = ApplyCausalMask(engine, scores, numOps, config.QueryOffset);
            var P = engine.TensorSoftmax(scores, axis: 3);                       // [B, H, Sq, Sk]

            var pFlat = engine.Reshape(P, new[] { B * H, Sq, Sk });
            var pFlatT = pFlat.TransposeLast2D();                                // [B*H, Sk, Sq]
            var goFlat = engine.Reshape(gradOutput, new[] { B * H, Sq, Dv });

            // dV = P^T @ dO                                                    [B*H, Sk, Dv]
            var dvFlat = engine.TensorBatchMatMul(pFlatT, goFlat);

            // dP = dO @ V^T                                                    [B*H, Sq, Sk]
            var vFlatT = vFlat.TransposeLast2D();
            var dpFlat = engine.TensorBatchMatMul(goFlat, vFlatT);

            // dS = P * (dP - rowsum(dP * P)) — softmax backward
            var dP = engine.Reshape(dpFlat, new[] { B, H, Sq, Sk });
            var dS = SoftmaxBackward(engine, numOps, dP, P);

            var dsFlat = engine.Reshape(dS, new[] { B * H, Sq, Sk });

            // dQ = dS @ K * scale                                              [B*H, Sq, headDim]
            var dqFlat = engine.TensorBatchMatMul(dsFlat, kFlat);
            dqFlat = engine.TensorMultiplyScalar(dqFlat, scaleT);

            // dK = dS^T @ Q * scale                                            [B*H, Sk, headDim]
            var dsFlatT = dsFlat.TransposeLast2D();
            var dkFlat = engine.TensorBatchMatMul(dsFlatT, qFlat);
            dkFlat = engine.TensorMultiplyScalar(dkFlat, scaleT);

            gradQ = engine.Reshape(dqFlat, new[] { B, H, Sq, headDim });
            gradK = engine.Reshape(dkFlat, new[] { B, H, Sk, headDim });
            gradV = engine.Reshape(dvFlat, new[] { B, H, Sk, Dv });
        }

        if (was3D)
        {
            gradQ = DemoteToThreeD(engine, gradQ);
            gradK = DemoteToThreeD(engine, gradK);
            gradV = DemoteToThreeD(engine, gradV);
        }
        return (gradQ, gradK, gradV);
    }

    /// <summary>
    /// #1662 lever #3 — FlashAttention-2 style tiled backward. Tiles over key blocks so the
    /// full [Sq, Sk] score / probability matrices are never materialized; peak extra memory is
    /// O(Sq * tile) instead of O(Sq * Sk). Three streaming passes over key tiles:
    ///   1. online softmax normalizers m_i (row max) and l_i (row sum-exp);
    ///   2. the softmax-backward correction D_i = Σ_j P_ij·(dO_i·v_j);
    ///   3. dQ / dK / dV from P_ij = exp(s_ij − m_i)/l_i and dS_ij = P_ij·(dP_ij − D_i).
    /// The heavy GEMMs (scores, dP, dQ, dK, dV) run through the engine's batched matmul; only the
    /// O(Sq*tile) per-row softmax elementwise is done inline. Supports plain, causal (fully-masked
    /// key tiles skipped), and additive-bias attention (bias sliced + broadcast-added per key tile
    /// via <see cref="ScoresTileWithBias"/>); bias takes precedence over the causal flag.
    /// </summary>
    private static (Tensor<T> GradQuery, Tensor<T> GradKey, Tensor<T> GradValue) BackwardTiled(
        IEngine engine, INumericOperations<T> numOps,
        Tensor<T> query, Tensor<T> key, Tensor<T> value, Tensor<T> gradOutput,
        int B, int H, int Sq, int Sk, int headDim, int Dv, double scaleVal, int tileBk,
        bool isCausal, int queryOffset, Tensor<T>? attentionBias)
    {
        if (typeof(T) == typeof(float))
        {
            return BackwardTiledFloat(engine, query, key, value, gradOutput,
                B, H, Sq, Sk, headDim, Dv, (float)scaleVal, tileBk, isCausal, queryOffset, attentionBias);
        }
        if (typeof(T) == typeof(double))
        {
            return BackwardTiledDouble(engine, query, key, value, gradOutput,
                B, H, Sq, Sk, headDim, Dv, scaleVal, tileBk, isCausal, queryOffset, attentionBias);
        }

        int BH = B * H;
        T scaleT = numOps.FromDouble(scaleVal);
        // Causal: key kg is visible to query i iff kg <= queryOffset + i (matches ApplyCausalMask).
        // A whole key tile [j0, j0+bk) is fully masked for EVERY query when j0 > queryOffset+(Sq-1);
        // such tiles are skipped (their dK/dV stay zero, dQ contribution zero).
        bool TileFullyMasked(int j0) => isCausal && j0 > queryOffset + (Sq - 1);

        var qf  = engine.Reshape(query,      new[] { BH, Sq, headDim }); // [BH, Sq, Dh]
        var kf  = engine.Reshape(key,        new[] { BH, Sk, headDim }); // [BH, Sk, Dh]
        var vf  = engine.Reshape(value,      new[] { BH, Sk, Dv });      // [BH, Sk, Dv]
        var dof = engine.Reshape(gradOutput, new[] { BH, Sq, Dv });      // [BH, Sq, Dv]

        int totalRows = BH * Sq;

        var m = new T[totalRows];
        var l = new T[BH * Sq];
        for (int i = 0; i < m.Length; i++) { m[i] = numOps.MinValue; l[i] = numOps.Zero; }

        // ---- Pass 1: online softmax normalizers (m, l) ----
        for (int j0 = 0; j0 < Sk; j0 += tileBk)
        {
            if (TileFullyMasked(j0)) continue;
            int bk = Math.Min(tileBk, Sk - j0);
            var kt = SliceAxis1(numOps, kf, BH, Sk, headDim, j0, bk);                       // [BH, bk, Dh]
            var sTile = ScoresTileWithBias(engine, qf, kt, scaleT, attentionBias, B, H, Sq, bk, j0); // [BH, Sq, bk]
            using var sLease = sTile.Lease();
            var s = sLease.Span;
            for (int row = 0; row < BH * Sq; row++)
            {
                int b0 = row * bk;
                int i = row % Sq;                       // query position within [0, Sq)
                int jMax = isCausal ? Math.Min(bk, queryOffset + i - j0 + 1) : bk; // visible cols in this tile
                if (jMax <= 0) continue;                // this row sees nothing in this tile
                T tmax = numOps.MinValue;
                for (int j = 0; j < jMax; j++)
                    if (numOps.GreaterThan(s[b0 + j], tmax)) tmax = s[b0 + j];
                T mOld = m[row];
                T mNew = numOps.GreaterThan(mOld, tmax) ? mOld : tmax;
                T alpha = numOps.Exp(numOps.Subtract(mOld, mNew)); // 0 on the first (mOld = MinValue) tile
                T sumExp = numOps.Zero;
                for (int j = 0; j < jMax; j++)
                    sumExp = numOps.Add(sumExp, numOps.Exp(numOps.Subtract(s[b0 + j], mNew)));
                l[row] = numOps.Add(numOps.Multiply(l[row], alpha), sumExp);
                m[row] = mNew;
            }
        }

        // ---- Pass 2: softmax-backward correction D_i = Σ_j P_ij · dP_ij ----
        var D = new T[BH * Sq]; // zero-init
        for (int j0 = 0; j0 < Sk; j0 += tileBk)
        {
            if (TileFullyMasked(j0)) continue;
            int bk = Math.Min(tileBk, Sk - j0);
            var kt = SliceAxis1(numOps, kf, BH, Sk, headDim, j0, bk);                       // [BH, bk, Dh]
            var vt = SliceAxis1(numOps, vf, BH, Sk, Dv, j0, bk);                            // [BH, bk, Dv]
            var sTile = ScoresTileWithBias(engine, qf, kt, scaleT, attentionBias, B, H, Sq, bk, j0); // [BH, Sq, bk]
            var dpTile = engine.TensorBatchMatMul(dof, vt.TransposeLast2D());               // [BH, Sq, bk]
            using var sLease = sTile.Lease();
            var s = sLease.Span;
            using var dpLease = dpTile.Lease();
            var dp = dpLease.Span;
            for (int row = 0; row < BH * Sq; row++)
            {
                int b0 = row * bk;
                int i = row % Sq;
                int jMax = isCausal ? Math.Min(bk, queryOffset + i - j0 + 1) : bk;
                for (int j = 0; j < jMax; j++)
                {
                    T p = numOps.Divide(numOps.Exp(numOps.Subtract(s[b0 + j], m[row])), l[row]);
                    D[row] = numOps.Add(D[row], numOps.Multiply(p, dp[b0 + j]));
                }
            }
        }

        // ---- Pass 3: dQ (accumulated), dK / dV (per-tile, disjoint keys) ----
        var dQacc = new T[BH * Sq * headDim]; // zero-init, accumulated across tiles
        var dKfull = new T[BH * Sk * headDim];
        var dVfull = new T[BH * Sk * Dv];
        for (int j0 = 0; j0 < Sk; j0 += tileBk)
        {
            if (TileFullyMasked(j0)) continue;
            int bk = Math.Min(tileBk, Sk - j0);
            var kt = SliceAxis1(numOps, kf, BH, Sk, headDim, j0, bk);                       // [BH, bk, Dh]
            var vt = SliceAxis1(numOps, vf, BH, Sk, Dv, j0, bk);                            // [BH, bk, Dv]
            var sTile = ScoresTileWithBias(engine, qf, kt, scaleT, attentionBias, B, H, Sq, bk, j0); // [BH, Sq, bk]
            var dpTile = engine.TensorBatchMatMul(dof, vt.TransposeLast2D());               // [BH, Sq, bk]
            using var sLease = sTile.Lease();
            var s = sLease.Span;
            using var dpLease = dpTile.Lease();
            var dp = dpLease.Span;

            // Masked (j >= jMax) entries stay zero-init, so they contribute nothing to the
            // dV / dK / dQ GEMMs below — exactly the causal mask.
            var pData = new T[BH * Sq * bk];
            var dsData = new T[BH * Sq * bk];
            for (int row = 0; row < BH * Sq; row++)
            {
                int b0 = row * bk;
                int i = row % Sq;
                int jMax = isCausal ? Math.Min(bk, queryOffset + i - j0 + 1) : bk;
                for (int j = 0; j < jMax; j++)
                {
                    T p = numOps.Divide(numOps.Exp(numOps.Subtract(s[b0 + j], m[row])), l[row]);
                    pData[b0 + j] = p;
                    dsData[b0 + j] = numOps.Multiply(p, numOps.Subtract(dp[b0 + j], D[row]));
                }
            }
            var pTile = new Tensor<T>(pData, new[] { BH, Sq, bk });
            var dsTile = new Tensor<T>(dsData, new[] { BH, Sq, bk });

            // dV_j = Σ_i P_ij · dO_i  -> [BH, bk, Dv]; keys are disjoint per tile, so write.
            var dVtile = engine.TensorBatchMatMul(pTile.TransposeLast2D(), dof);            // [BH, bk, Dv]
            using var dVtileKeep1 = new KeepAliveScope(dVtile);
            CopyTileIntoAxis1(dVfull, dVtile.AsSpanUnmarked(), BH, Sk, Dv, j0, bk);
            // dK_j = scale · Σ_i dS_ij · q_i -> [BH, bk, Dh]
            var dKtile = engine.TensorMultiplyScalar(
                engine.TensorBatchMatMul(dsTile.TransposeLast2D(), qf), scaleT);            // [BH, bk, Dh]
            using var dKtileKeep1 = new KeepAliveScope(dKtile);
            CopyTileIntoAxis1(dKfull, dKtile.AsSpanUnmarked(), BH, Sk, headDim, j0, bk);
            // dQ_i += scale · Σ_j dS_ij · k_j -> [BH, Sq, Dh] (accumulate across tiles)
            var dQtile = engine.TensorMultiplyScalar(
                engine.TensorBatchMatMul(dsTile, kt), scaleT);                              // [BH, Sq, Dh]
            using var dqLease = dQtile.Lease();
            var dq = dqLease.Span;
            for (int idx = 0; idx < dQacc.Length; idx++)
                dQacc[idx] = numOps.Add(dQacc[idx], dq[idx]);
        }

        var gradQ = engine.Reshape(new Tensor<T>(dQacc, new[] { BH, Sq, headDim }), new[] { B, H, Sq, headDim });
        var gradK = engine.Reshape(new Tensor<T>(dKfull, new[] { BH, Sk, headDim }), new[] { B, H, Sk, headDim });
        var gradV = engine.Reshape(new Tensor<T>(dVfull, new[] { BH, Sk, Dv }), new[] { B, H, Sk, Dv });
        return (gradQ, gradK, gradV);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ExpF(float x)
    {
#if NETCOREAPP2_0_OR_GREATER || NETSTANDARD2_1_OR_GREATER
        return MathF.Exp(x);
#else
        return (float)Math.Exp(x);
#endif
    }

    private static (Tensor<T> GradQuery, Tensor<T> GradKey, Tensor<T> GradValue) BackwardTiledFloat(
        IEngine engine, Tensor<T> query, Tensor<T> key, Tensor<T> value, Tensor<T> gradOutput,
        int B, int H, int Sq, int Sk, int headDim, int Dv, float scaleVal, int tileBk,
        bool isCausal, int queryOffset, Tensor<T>? attentionBias)
    {
        int BH = B * H;
        int totalRows = BH * Sq;
        T scaleT = Unsafe.As<float, T>(ref scaleVal);
        bool TileFullyMasked(int j0) => isCausal && j0 > queryOffset + (Sq - 1);

        var qf = engine.Reshape(query, new[] { BH, Sq, headDim });
        var kf = engine.Reshape(key, new[] { BH, Sk, headDim });
        var vf = engine.Reshape(value, new[] { BH, Sk, Dv });
        var dof = engine.Reshape(gradOutput, new[] { BH, Sq, Dv });
        var numOps = MathHelper.GetNumericOperations<T>();

        var pool = ArrayPool<float>.Shared;
        float[] m = pool.Rent(totalRows);
        float[] l = pool.Rent(totalRows);
        float[] D = pool.Rent(totalRows);
        try
        {
            m.AsSpan(0, totalRows).Fill(float.MinValue);
            Array.Clear(l, 0, totalRows);
            Array.Clear(D, 0, totalRows);

            for (int j0 = 0; j0 < Sk; j0 += tileBk)
            {
                if (TileFullyMasked(j0)) continue;
                int bk = Math.Min(tileBk, Sk - j0);
                var kt = SliceAxis1(numOps, kf, BH, Sk, headDim, j0, bk);
                var sTile = ScoresTileWithBias(engine, qf, kt, scaleT, attentionBias, B, H, Sq, bk, j0);
                using var sLease = sTile.Lease();
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sLease.Span));
                for (int row = 0; row < totalRows; row++)
                {
                    int b0 = row * bk;
                    int i = row % Sq;
                    int jMax = isCausal ? Math.Min(bk, queryOffset + i - j0 + 1) : bk;
                    if (jMax <= 0) continue;
                    float tmax = float.MinValue;
                    for (int j = 0; j < jMax; j++)
                    {
                        float sv = Unsafe.Add(ref sRef, b0 + j);
                        if (sv > tmax) tmax = sv;
                    }
                    float mOld = m[row];
                    float mNew = mOld > tmax ? mOld : tmax;
                    float alpha = ExpF(mOld - mNew);
                    float sumExp = 0f;
                    for (int j = 0; j < jMax; j++)
                        sumExp += ExpF(Unsafe.Add(ref sRef, b0 + j) - mNew);
                    l[row] = l[row] * alpha + sumExp;
                    m[row] = mNew;
                }
            }

            for (int j0 = 0; j0 < Sk; j0 += tileBk)
            {
                if (TileFullyMasked(j0)) continue;
                int bk = Math.Min(tileBk, Sk - j0);
                var kt = SliceAxis1(numOps, kf, BH, Sk, headDim, j0, bk);
                var vt = SliceAxis1(numOps, vf, BH, Sk, Dv, j0, bk);
                var sTile = ScoresTileWithBias(engine, qf, kt, scaleT, attentionBias, B, H, Sq, bk, j0);
                var dpTile = engine.TensorBatchMatMul(dof, vt.TransposeLast2D());
                using var sLease = sTile.Lease();
                using var dpLease = dpTile.Lease();
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sLease.Span));
                ref float dpRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dpLease.Span));
                for (int row = 0; row < totalRows; row++)
                {
                    int b0 = row * bk;
                    int i = row % Sq;
                    int jMax = isCausal ? Math.Min(bk, queryOffset + i - j0 + 1) : bk;
                    float mRow = m[row];
                    float invL = 1f / l[row];
                    float dAcc = D[row];
                    for (int j = 0; j < jMax; j++)
                    {
                        float p = ExpF(Unsafe.Add(ref sRef, b0 + j) - mRow) * invL;
                        dAcc += p * Unsafe.Add(ref dpRef, b0 + j);
                    }
                    D[row] = dAcc;
                }
            }

            var dQacc = new float[BH * Sq * headDim];
            var dKfull = new T[BH * Sk * headDim];
            var dVfull = new T[BH * Sk * Dv];
            for (int j0 = 0; j0 < Sk; j0 += tileBk)
            {
                if (TileFullyMasked(j0)) continue;
                int bk = Math.Min(tileBk, Sk - j0);
                var kt = SliceAxis1(numOps, kf, BH, Sk, headDim, j0, bk);
                var vt = SliceAxis1(numOps, vf, BH, Sk, Dv, j0, bk);
                var sTile = ScoresTileWithBias(engine, qf, kt, scaleT, attentionBias, B, H, Sq, bk, j0);
                var dpTile = engine.TensorBatchMatMul(dof, vt.TransposeLast2D());
                var pData = new float[BH * Sq * bk];
                var dsData = new float[BH * Sq * bk];
                using (var sLease = sTile.Lease())
                using (var dpLease = dpTile.Lease())
                {
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sLease.Span));
                    ref float dpRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dpLease.Span));
                    for (int row = 0; row < totalRows; row++)
                    {
                        int b0 = row * bk;
                        int i = row % Sq;
                        int jMax = isCausal ? Math.Min(bk, queryOffset + i - j0 + 1) : bk;
                        float mRow = m[row];
                        float invL = 1f / l[row];
                        float dRow = D[row];
                        for (int j = 0; j < jMax; j++)
                        {
                            float p = ExpF(Unsafe.Add(ref sRef, b0 + j) - mRow) * invL;
                            pData[b0 + j] = p;
                            dsData[b0 + j] = p * (Unsafe.Add(ref dpRef, b0 + j) - dRow);
                        }
                    }
                }
                var pTile = (Tensor<T>)(object)new Tensor<float>(pData, new[] { BH, Sq, bk });
                var dsTile = (Tensor<T>)(object)new Tensor<float>(dsData, new[] { BH, Sq, bk });

                var dVtile = engine.TensorBatchMatMul(pTile.TransposeLast2D(), dof);
                using var dVtileKeep1 = new KeepAliveScope(dVtile);
                CopyTileIntoAxis1(dVfull, dVtile.AsSpanUnmarked(), BH, Sk, Dv, j0, bk);
                var dKtile = engine.TensorMultiplyScalar(engine.TensorBatchMatMul(dsTile.TransposeLast2D(), qf), scaleT);
                using var dKtileKeep1 = new KeepAliveScope(dKtile);
                CopyTileIntoAxis1(dKfull, dKtile.AsSpanUnmarked(), BH, Sk, headDim, j0, bk);
                var dQtile = engine.TensorMultiplyScalar(engine.TensorBatchMatMul(dsTile, kt), scaleT);
                using var dqLease = dQtile.Lease();
                ref float dqRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dqLease.Span));
                for (int idx = 0; idx < dQacc.Length; idx++) dQacc[idx] += Unsafe.Add(ref dqRef, idx);
            }

            var gradQ = engine.Reshape((Tensor<T>)(object)new Tensor<float>(dQacc, new[] { BH, Sq, headDim }), new[] { B, H, Sq, headDim });
            var gradK = engine.Reshape(new Tensor<T>(dKfull, new[] { BH, Sk, headDim }), new[] { B, H, Sk, headDim });
            var gradV = engine.Reshape(new Tensor<T>(dVfull, new[] { BH, Sk, Dv }), new[] { B, H, Sk, Dv });
            return (gradQ, gradK, gradV);
        }
        finally
        {
            pool.Return(m);
            pool.Return(l);
            pool.Return(D);
        }
    }

    private static (Tensor<T> GradQuery, Tensor<T> GradKey, Tensor<T> GradValue) BackwardTiledDouble(
        IEngine engine, Tensor<T> query, Tensor<T> key, Tensor<T> value, Tensor<T> gradOutput,
        int B, int H, int Sq, int Sk, int headDim, int Dv, double scaleVal, int tileBk,
        bool isCausal, int queryOffset, Tensor<T>? attentionBias)
    {
        int BH = B * H;
        int totalRows = BH * Sq;
        T scaleT = Unsafe.As<double, T>(ref scaleVal);
        bool TileFullyMasked(int j0) => isCausal && j0 > queryOffset + (Sq - 1);

        var qf = engine.Reshape(query, new[] { BH, Sq, headDim });
        var kf = engine.Reshape(key, new[] { BH, Sk, headDim });
        var vf = engine.Reshape(value, new[] { BH, Sk, Dv });
        var dof = engine.Reshape(gradOutput, new[] { BH, Sq, Dv });
        var numOps = MathHelper.GetNumericOperations<T>();

        var pool = ArrayPool<double>.Shared;
        double[] m = pool.Rent(totalRows);
        double[] l = pool.Rent(totalRows);
        double[] D = pool.Rent(totalRows);
        try
        {
            m.AsSpan(0, totalRows).Fill(double.MinValue);
            Array.Clear(l, 0, totalRows);
            Array.Clear(D, 0, totalRows);

            for (int j0 = 0; j0 < Sk; j0 += tileBk)
            {
                if (TileFullyMasked(j0)) continue;
                int bk = Math.Min(tileBk, Sk - j0);
                var kt = SliceAxis1(numOps, kf, BH, Sk, headDim, j0, bk);
                var sTile = ScoresTileWithBias(engine, qf, kt, scaleT, attentionBias, B, H, Sq, bk, j0);
                using var sLease = sTile.Lease();
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sLease.Span));
                for (int row = 0; row < totalRows; row++)
                {
                    int b0 = row * bk;
                    int i = row % Sq;
                    int jMax = isCausal ? Math.Min(bk, queryOffset + i - j0 + 1) : bk;
                    if (jMax <= 0) continue;
                    double tmax = double.MinValue;
                    for (int j = 0; j < jMax; j++)
                    {
                        double sv = Unsafe.Add(ref sRef, b0 + j);
                        if (sv > tmax) tmax = sv;
                    }
                    double mOld = m[row];
                    double mNew = mOld > tmax ? mOld : tmax;
                    double alpha = Math.Exp(mOld - mNew);
                    double sumExp = 0.0;
                    for (int j = 0; j < jMax; j++)
                        sumExp += Math.Exp(Unsafe.Add(ref sRef, b0 + j) - mNew);
                    l[row] = l[row] * alpha + sumExp;
                    m[row] = mNew;
                }
            }

            for (int j0 = 0; j0 < Sk; j0 += tileBk)
            {
                if (TileFullyMasked(j0)) continue;
                int bk = Math.Min(tileBk, Sk - j0);
                var kt = SliceAxis1(numOps, kf, BH, Sk, headDim, j0, bk);
                var vt = SliceAxis1(numOps, vf, BH, Sk, Dv, j0, bk);
                var sTile = ScoresTileWithBias(engine, qf, kt, scaleT, attentionBias, B, H, Sq, bk, j0);
                var dpTile = engine.TensorBatchMatMul(dof, vt.TransposeLast2D());
                using var sLease = sTile.Lease();
                using var dpLease = dpTile.Lease();
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sLease.Span));
                ref double dpRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dpLease.Span));
                for (int row = 0; row < totalRows; row++)
                {
                    int b0 = row * bk;
                    int i = row % Sq;
                    int jMax = isCausal ? Math.Min(bk, queryOffset + i - j0 + 1) : bk;
                    double mRow = m[row];
                    double invL = 1.0 / l[row];
                    double dAcc = D[row];
                    for (int j = 0; j < jMax; j++)
                    {
                        double p = Math.Exp(Unsafe.Add(ref sRef, b0 + j) - mRow) * invL;
                        dAcc += p * Unsafe.Add(ref dpRef, b0 + j);
                    }
                    D[row] = dAcc;
                }
            }

            var dQacc = new double[BH * Sq * headDim];
            var dKfull = new T[BH * Sk * headDim];
            var dVfull = new T[BH * Sk * Dv];
            for (int j0 = 0; j0 < Sk; j0 += tileBk)
            {
                if (TileFullyMasked(j0)) continue;
                int bk = Math.Min(tileBk, Sk - j0);
                var kt = SliceAxis1(numOps, kf, BH, Sk, headDim, j0, bk);
                var vt = SliceAxis1(numOps, vf, BH, Sk, Dv, j0, bk);
                var sTile = ScoresTileWithBias(engine, qf, kt, scaleT, attentionBias, B, H, Sq, bk, j0);
                var dpTile = engine.TensorBatchMatMul(dof, vt.TransposeLast2D());
                var pData = new double[BH * Sq * bk];
                var dsData = new double[BH * Sq * bk];
                using (var sLease = sTile.Lease())
                using (var dpLease = dpTile.Lease())
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sLease.Span));
                    ref double dpRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dpLease.Span));
                    for (int row = 0; row < totalRows; row++)
                    {
                        int b0 = row * bk;
                        int i = row % Sq;
                        int jMax = isCausal ? Math.Min(bk, queryOffset + i - j0 + 1) : bk;
                        double mRow = m[row];
                        double invL = 1.0 / l[row];
                        double dRow = D[row];
                        for (int j = 0; j < jMax; j++)
                        {
                            double p = Math.Exp(Unsafe.Add(ref sRef, b0 + j) - mRow) * invL;
                            pData[b0 + j] = p;
                            dsData[b0 + j] = p * (Unsafe.Add(ref dpRef, b0 + j) - dRow);
                        }
                    }
                }
                var pTile = (Tensor<T>)(object)new Tensor<double>(pData, new[] { BH, Sq, bk });
                var dsTile = (Tensor<T>)(object)new Tensor<double>(dsData, new[] { BH, Sq, bk });

                var dVtile = engine.TensorBatchMatMul(pTile.TransposeLast2D(), dof);
                using var dVtileKeep1 = new KeepAliveScope(dVtile);
                CopyTileIntoAxis1(dVfull, dVtile.AsSpanUnmarked(), BH, Sk, Dv, j0, bk);
                var dKtile = engine.TensorMultiplyScalar(engine.TensorBatchMatMul(dsTile.TransposeLast2D(), qf), scaleT);
                using var dKtileKeep1 = new KeepAliveScope(dKtile);
                CopyTileIntoAxis1(dKfull, dKtile.AsSpanUnmarked(), BH, Sk, headDim, j0, bk);
                var dQtile = engine.TensorMultiplyScalar(engine.TensorBatchMatMul(dsTile, kt), scaleT);
                using var dqLease = dQtile.Lease();
                ref double dqRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dqLease.Span));
                for (int idx = 0; idx < dQacc.Length; idx++) dQacc[idx] += Unsafe.Add(ref dqRef, idx);
            }

            var gradQ = engine.Reshape((Tensor<T>)(object)new Tensor<double>(dQacc, new[] { BH, Sq, headDim }), new[] { B, H, Sq, headDim });
            var gradK = engine.Reshape(new Tensor<T>(dKfull, new[] { BH, Sk, headDim }), new[] { B, H, Sk, headDim });
            var gradV = engine.Reshape(new Tensor<T>(dVfull, new[] { BH, Sk, Dv }), new[] { B, H, Sk, Dv });
            return (gradQ, gradK, gradV);
        }
        finally
        {
            pool.Return(m);
            pool.Return(l);
            pool.Return(D);
        }
    }

    /// <summary>Scaled scores for one key tile: <c>scale · (Q @ Kt^T)</c> as [BH, Sq, bk], plus
    /// the additive attention bias sliced to the tile's key columns when present. The bias slice
    /// preserves the bias's broadcast shape (last axis Sk → [j0, j0+bk)); TensorAdd then
    /// applies the same broadcast rules as the full-matrix path's AddBroadcastBias.</summary>
    private static Tensor<T> ScoresTileWithBias(
        IEngine engine, Tensor<T> qf, Tensor<T> kt, T scaleT, Tensor<T>? bias,
        int B, int H, int Sq, int bk, int j0)
    {
        var s = engine.TensorMultiplyScalar(engine.TensorBatchMatMul(qf, kt.TransposeLast2D()), scaleT); // [BH, Sq, bk]
        if (bias is null) return s;

        int br = bias.Rank;
        var start = new int[br];
        var len = new int[br];
        for (int d = 0; d < br; d++) { start[d] = 0; len[d] = bias._shape[d]; }
        start[br - 1] = j0;   // slice the key axis to this tile
        len[br - 1] = bk;
        var biasTile = engine.TensorSlice(bias, start, len);                 // [.., Sq, bk] (broadcastable)
        var s4 = engine.Reshape(s, new[] { B, H, Sq, bk });
        s4 = engine.TensorAdd(s4, biasTile);
        return engine.Reshape(s4, new[] { B * H, Sq, bk });
    }

    /// <summary>Copies the key/value slice [:, j0:j0+bk, :] out of a contiguous [BH, S, D]
    /// tensor into a fresh contiguous [BH, bk, D] tile.</summary>
    private static Tensor<T> SliceAxis1(INumericOperations<T> numOps, Tensor<T> src, int BH, int S, int D, int j0, int bk)
    {
        if (!src.IsContiguous) src = src.Contiguous();
        using var srcDataLease = src.Lease();
        var srcData = srcDataLease.Span;
        var dst = new T[BH * bk * D];
        for (int b = 0; b < BH; b++)
            srcData.Slice((b * S + j0) * D, bk * D).CopyTo(dst.AsSpan(b * bk * D, bk * D));
        return new Tensor<T>(dst, new[] { BH, bk, D });
    }

    /// <summary>Writes a [BH, bk, D] tile into the [:, j0:j0+bk, :] slice of a flat [BH, S, D]
    /// destination buffer (keys are disjoint across tiles, so a copy is correct).</summary>
    private static void CopyTileIntoAxis1(T[] dst, ReadOnlySpan<T> tile, int BH, int S, int D, int j0, int bk)
    {
        for (int b = 0; b < BH; b++)
            tile.Slice(b * bk * D, bk * D).CopyTo(dst.AsSpan((b * S + j0) * D, bk * D));
    }

    /// <summary>
    /// Softmax backward: dS = P * (dP - sum_row(dP * P)).
    /// Implemented element-wise because TensorSoftmaxBackward is tape-
    /// aware and we're outside the tape here.
    /// </summary>
    private static Tensor<T> SoftmaxBackward(IEngine engine, INumericOperations<T> numOps, Tensor<T> dP, Tensor<T> P)
    {
        if (!dP.IsContiguous) dP = dP.Contiguous();
        if (!P.IsContiguous) P = P.Contiguous();
        var shape = P._shape;
        int b = shape[0], h = shape[1], sq = shape[2], sk = shape[3];
        using var pDataLease = P.Lease();
        var pData = pDataLease.Span;
        using var dpDataLease = dP.Lease();
        var dpData = dpDataLease.Span;
        var dsData = new T[pData.Length];
        int totalRows = b * h * sq;
        if (typeof(T) == typeof(float))
        {
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pData));
            ref float dpRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dpData));
            ref float dsRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dsData.AsSpan()));
            for (int row = 0; row < totalRows; row++)
            {
                int rowBase = row * sk;
                float rowSum = 0f;
                for (int k = 0; k < sk; k++)
                    rowSum += Unsafe.Add(ref dpRef, rowBase + k) * Unsafe.Add(ref pRef, rowBase + k);
                for (int k = 0; k < sk; k++)
                    Unsafe.Add(ref dsRef, rowBase + k) = Unsafe.Add(ref pRef, rowBase + k) * (Unsafe.Add(ref dpRef, rowBase + k) - rowSum);
            }
            return new Tensor<T>(dsData, shape);
        }
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pData));
            ref double dpRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dpData));
            ref double dsRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dsData.AsSpan()));
            for (int row = 0; row < totalRows; row++)
            {
                int rowBase = row * sk;
                double rowSum = 0.0;
                for (int k = 0; k < sk; k++)
                    rowSum += Unsafe.Add(ref dpRef, rowBase + k) * Unsafe.Add(ref pRef, rowBase + k);
                for (int k = 0; k < sk; k++)
                    Unsafe.Add(ref dsRef, rowBase + k) = Unsafe.Add(ref pRef, rowBase + k) * (Unsafe.Add(ref dpRef, rowBase + k) - rowSum);
            }
            return new Tensor<T>(dsData, shape);
        }
        for (int i = 0; i < b; i++)
        {
            for (int j = 0; j < h; j++)
            {
                int batchBase = ((i * h) + j) * sq * sk;
                for (int q = 0; q < sq; q++)
                {
                    int rowBase = batchBase + q * sk;
                    // rowSum = Σ_k (dP[row, k] * P[row, k])
                    T rowSum = numOps.Zero;
                    for (int k = 0; k < sk; k++)
                        rowSum = numOps.Add(rowSum,
                            numOps.Multiply(dpData[rowBase + k], pData[rowBase + k]));
                    for (int k = 0; k < sk; k++)
                        dsData[rowBase + k] = numOps.Multiply(
                            pData[rowBase + k],
                            numOps.Subtract(dpData[rowBase + k], rowSum));
                }
            }
        }
        return new Tensor<T>(dsData, shape);
    }
}
