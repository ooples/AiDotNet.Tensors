// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Autodiff;

/// <summary>
/// Generic-T rank-N FlashAttention-2 forward + backward (issue #294
/// Phase 3). Implements the Dao 2023 block-tiled online-softmax
/// algorithm — same math as <see cref="FlashAttention2"/> — but
/// generalized two ways:
///
/// <list type="number">
/// <item><b>Generic over <c>T : unmanaged</c></b>: float gets the
/// paper-faithful single-precision kernel; double gets a
/// double-precision kernel for research / scientific computing; other
/// T fall through to a generic <see cref="INumericOperations{T}"/>
/// path. Same shape as <c>MathF</c> vs <c>Math</c> in the BCL.</item>
/// <item><b>Rank-N inputs</b>: accepts any rank ≥ 2. The last two
/// dims of <c>query</c> are <c>[Sq, D]</c>; <c>[Sk, D]</c> for
/// <c>key</c>; <c>[Sk, Dv]</c> for <c>value</c>. All preceding dims
/// are flattened into a single batchProduct and iterated by the
/// outer loop. Subsumes:
/// <list type="bullet">
/// <item>Rank 2: <c>[Sq, D]</c> — single-sequence, batchProduct = 1.</item>
/// <item>Rank 3: <c>[B, Sq, D]</c> — single-head batched.</item>
/// <item>Rank 4: <c>[B, H, Sq, D]</c> — canonical multi-head.</item>
/// <item>Rank 5+: video <c>[B, F, H, Sq, D]</c>, MoE
/// <c>[E, B, H, Sq, D]</c>, Swin <c>[B, W, H, Sq, D]</c>, etc.</item>
/// </list>
/// </item>
/// </list>
///
/// <para><b>Bias broadcast</b>: optional <paramref name="attentionBias"/>
/// has last two dims <c>[Sq, Sk]</c>; leading dims broadcast
/// NumPy-style against query's leading dims. Subsumes ALiBi
/// <c>[Sq, Sk]</c>, per-batch <c>[B, Sq, Sk]</c>, per-head
/// <c>[B, H, Sq, Sk]</c>, head-only-batch-broadcast
/// <c>[1, H, Sq, Sk]</c>, video-per-frame
/// <c>[B, F, H, Sq, Sk]</c> — no special cases in the kernel.</para>
///
/// <para><b>Constraint</b>: query, key, value must share their
/// leading-prefix shape (they don't broadcast against each other).
/// This keeps the inner kernel simple and matches the realistic
/// usage pattern — the NumPy-broadcast surface is the bias, where
/// it's actually needed.</para>
///
/// <para><b>LogSumExp shape</b>: <see cref="Tensor{T}"/> of shape
/// <c>[...prefix..., Sq]</c>, not <c>float[B*H*Sq]</c> like the
/// rank-fixed predecessor. Cleaner, generic-T, naturally rank-N.</para>
/// </summary>
public static class FlashAttention<T> where T : unmanaged
{
    /// <summary>
    /// Tiled forward producing <c>(Output, LogSumExp)</c>. See class
    /// remarks for the rank-N input contract and broadcast rules.
    /// </summary>
    /// <param name="query">Query tensor with last two dims <c>[Sq, D]</c>.</param>
    /// <param name="key">Key tensor with last two dims <c>[Sk, D]</c>.</param>
    /// <param name="value">Value tensor with last two dims <c>[Sk, Dv]</c>.</param>
    /// <param name="blockSizeQ">Row-block size. Default 64.</param>
    /// <param name="blockSizeKV">Col-block size. Default 64.</param>
    /// <param name="scale">Softmax scale. Null → <c>1/sqrt(D)</c>.</param>
    /// <param name="isCausal">Apply upper-triangular mask (queryOffset-aware).</param>
    /// <param name="queryOffset">Position of the query block inside KV history,
    /// for KV-cache decode. Only meaningful with <paramref name="isCausal"/>:
    /// it positions the causal window, must satisfy queryOffset + Sq &lt;= Sk,
    /// and a nonzero value without causal masking is rejected rather than
    /// silently ignored. Noncausal Sq and Sk are independent.</param>
    /// <param name="attentionBias">Optional additive bias with last
    /// two dims <c>[Sq, Sk]</c>; leading dims broadcast NumPy-style
    /// against query's leading dims.</param>
    public static (Tensor<T> Output, Tensor<T> LogSumExp) Forward(
        Tensor<T> query, Tensor<T> key, Tensor<T> value,
        int blockSizeQ = 0, int blockSizeKV = 0,
        double? scale = null, bool isCausal = false, int queryOffset = 0,
        Tensor<T>? attentionBias = null)
        => ForwardCore(query, key, value, blockSizeQ, blockSizeKV, scale, isCausal, queryOffset, attentionBias,
            requireCausalWindowWithinKeys: true);

    // The engine's rank-four API accepts rectangular causal attention with more queries than keys.
    // Its mask is j <= i, so rows beyond the last key see all keys. The offset-based public API
    // additionally requires a query window that fits inside its KV history.
    internal static (Tensor<T> Output, Tensor<T> LogSumExp) ForwardCore(
        Tensor<T> query, Tensor<T> key, Tensor<T> value, int blockSizeQ, int blockSizeKV,
        double? scale, bool isCausal, int queryOffset, Tensor<T>? attentionBias, bool requireCausalWindowWithinKeys,
        AttentionDropout dropout = default)
    {
        ValidateInputs(query, key, value, attentionBias, queryOffset, isCausal,
            out int batchProduct, out int Sq, out int Sk, out int headDim, out int Dv,
            out int[] prefixShape, out int[] biasPrefixStrides, requireCausalWindowWithinKeys);

        // #294 Phase 4 wiring: 0 means "use CacheOptimizer-derived
        // L1-aware tile size for T". Previously the defaults were
        // hardcoded to 64, which is right for ~A100-class L1 on
        // single-precision but wrong for AMD Zen / ARM / double-
        // precision workloads. CacheOptimizer.ComputeOptimalTiling<T>
        // is the single source of truth across the codebase.
        // blockSizeQ caps the Q-tile along Sq; blockSizeKV caps the
        // KV-tile along Sk. Pass the relevant SEQUENCE dim (not
        // headDim) so a small-head long-sequence shape (e.g. D=16,
        // Sq=512) gets a 64-tile, not a 16-tile that would multiply
        // block-loop overhead 4× over the historical default.
        if (blockSizeQ == 0) blockSizeQ = ResolveDefaultBlockSize(Sq);
        if (blockSizeKV == 0) blockSizeKV = ResolveDefaultBlockSize(Sk);
        if (blockSizeQ < 0) throw new ArgumentOutOfRangeException(nameof(blockSizeQ));
        if (blockSizeKV < 0) throw new ArgumentOutOfRangeException(nameof(blockSizeKV));

        double scaleVal = scale ?? 1.0 / Math.Sqrt(headDim);

        // Output shape: prefix ⊕ [Sq, Dv]. LogSumExp: prefix ⊕ [Sq].
        var outShape = new int[prefixShape.Length + 2];
        Array.Copy(prefixShape, outShape, prefixShape.Length);
        outShape[prefixShape.Length] = Sq;
        outShape[prefixShape.Length + 1] = Dv;
        var lseShape = new int[prefixShape.Length + 1];
        Array.Copy(prefixShape, lseShape, prefixShape.Length);
        lseShape[prefixShape.Length] = Sq;

        var output = new Tensor<T>(outShape);
        var logsumexp = new Tensor<T>(lseShape);

        using var qArrLease = query.LeaseArray();
        var qArr = qArrLease.Array;
        using var kArrLease = key.LeaseArray();
        var kArr = kArrLease.Array;
        using var vArrLease = value.LeaseArray();
        var vArr = vArrLease.Array;
        using var outArrLease = output.LeaseArray();
        var outArr = outArrLease.Array;
        using var lseArrLease = logsumexp.LeaseArray();
        var lseArr = lseArrLease.Array;

        // Float / double primitive fast paths run the same kernel as
        // the rank-fixed FlashAttention2 — just looped over
        // batchProduct rather than the explicit B,H pair. Other T
        // fall through to the generic INumericOperations<T> path.
        if (typeof(T) == typeof(float))
        {
            ForwardFloat(
                (float[])(object)qArr, (float[])(object)kArr, (float[])(object)vArr,
                AttentionBiasReader<float>.From(attentionBias),
                (float[])(object)outArr, (float[])(object)lseArr,
                batchProduct, Sq, Sk, headDim, Dv,
                blockSizeQ, blockSizeKV, (float)scaleVal, isCausal, queryOffset,
                prefixShape, biasPrefixStrides, dropout);
        }
        else if (typeof(T) == typeof(double))
        {
            ForwardDouble(
                (double[])(object)qArr, (double[])(object)kArr, (double[])(object)vArr,
                AttentionBiasReader<double>.From(attentionBias),
                (double[])(object)outArr, (double[])(object)lseArr,
                batchProduct, Sq, Sk, headDim, Dv,
                blockSizeQ, blockSizeKV, scaleVal, isCausal, queryOffset,
                prefixShape, biasPrefixStrides, dropout);
        }
        else
        {
            ForwardGeneric(
                qArr, kArr, vArr, attentionBias?.GetDataArray(), outArr, lseArr,
                batchProduct, Sq, Sk, headDim, Dv,
                blockSizeQ, blockSizeKV, scaleVal, isCausal, queryOffset,
                prefixShape, biasPrefixStrides, dropout);
        }

        return (output, logsumexp);
    }

    /// <summary>
    /// Tiled backward using the saved <paramref name="logsumexp"/>
    /// from <see cref="Forward"/>. Recomputes P per block (O(blockSize²)
    /// memory) rather than materialising the whole attention matrix.
    /// </summary>
    public static (Tensor<T> GradQuery, Tensor<T> GradKey, Tensor<T> GradValue) Backward(
        Tensor<T> gradOutput,
        Tensor<T> query, Tensor<T> key, Tensor<T> value,
        Tensor<T> output, Tensor<T> logsumexp,
        int blockSizeQ = 0, int blockSizeKV = 0,
        double? scale = null, bool isCausal = false, int queryOffset = 0,
        Tensor<T>? attentionBias = null)
        => BackwardCore(gradOutput, query, key, value, output, logsumexp, blockSizeQ, blockSizeKV, scale, isCausal,
            queryOffset, attentionBias, AttentionDropout.None, requireCausalWindowWithinKeys: true);

    /// <summary>
    /// <see cref="Backward"/> of a forward that applied attention dropout: <paramref name="dropout"/> must be the
    /// forward's, so the kernel regenerates the same mask.
    /// </summary>
    internal static (Tensor<T> GradQuery, Tensor<T> GradKey, Tensor<T> GradValue) BackwardCore(
        Tensor<T> gradOutput,
        Tensor<T> query, Tensor<T> key, Tensor<T> value,
        Tensor<T> output, Tensor<T> logsumexp,
        int blockSizeQ, int blockSizeKV,
        double? scale, bool isCausal, int queryOffset,
        Tensor<T>? attentionBias, AttentionDropout dropout, bool requireCausalWindowWithinKeys)
    {
        if (gradOutput is null) throw new ArgumentNullException(nameof(gradOutput));
        if (output is null) throw new ArgumentNullException(nameof(output));
        if (logsumexp is null) throw new ArgumentNullException(nameof(logsumexp));

        ValidateInputs(query, key, value, attentionBias, queryOffset, isCausal,
            out int batchProduct, out int Sq, out int Sk, out int headDim, out int Dv,
            out int[] prefixShape, out int[] biasPrefixStrides, requireCausalWindowWithinKeys);

        // Validate gradOutput / output / logsumexp shapes match what
        // the forward produced for this (query, key, value) triple.
        // Without this, a tensor with the right total element count
        // but wrong rank or dim ordering silently writes through
        // GetDataArray + raw offset arithmetic, producing wrong
        // gradients instead of failing fast on the shape error.
        // Expected:
        //   gradOutput, output: [...prefix..., Sq, Dv]
        //   logsumexp:          [...prefix..., Sq]
        EnsureBackwardShape(gradOutput, prefixShape, Sq, Dv, nameof(gradOutput));
        EnsureBackwardShape(output, prefixShape, Sq, Dv, nameof(output));
        EnsureLseShape(logsumexp, prefixShape, Sq);

        // Cap by sequence dim, not headDim — see Forward.
        if (blockSizeQ == 0) blockSizeQ = ResolveDefaultBlockSize(Sq);
        if (blockSizeKV == 0) blockSizeKV = ResolveDefaultBlockSize(Sk);
        if (blockSizeQ < 0) throw new ArgumentOutOfRangeException(nameof(blockSizeQ));
        if (blockSizeKV < 0) throw new ArgumentOutOfRangeException(nameof(blockSizeKV));

        double scaleVal = scale ?? 1.0 / Math.Sqrt(headDim);

        var dQ = new Tensor<T>((int[])query._shape.Clone());
        var dK = new Tensor<T>((int[])key._shape.Clone());
        var dV = new Tensor<T>((int[])value._shape.Clone());

        using var qArrLease = query.LeaseArray();
        var qArr = qArrLease.Array;
        using var kArrLease = key.LeaseArray();
        var kArr = kArrLease.Array;
        using var vArrLease = value.LeaseArray();
        var vArr = vArrLease.Array;
        using var oArrLease = output.LeaseArray();
        var oArr = oArrLease.Array;
        using var dOArrLease = gradOutput.LeaseArray();
        var dOArr = dOArrLease.Array;
        using var lseArrLease = logsumexp.LeaseArray();
        var lseArr = lseArrLease.Array;
        using var dQArrLease = dQ.LeaseArray();
        var dQArr = dQArrLease.Array;
        using var dKArrLease = dK.LeaseArray();
        var dKArr = dKArrLease.Array;
        using var dVArrLease = dV.LeaseArray();
        var dVArr = dVArrLease.Array;

        if (typeof(T) == typeof(float))
        {
            BackwardFloat(
                (float[])(object)dOArr, (float[])(object)qArr, (float[])(object)kArr,
                (float[])(object)vArr, (float[])(object)oArr, (float[])(object)lseArr,
                AttentionBiasReader<float>.From(attentionBias),
                (float[])(object)dQArr, (float[])(object)dKArr, (float[])(object)dVArr,
                batchProduct, Sq, Sk, headDim, Dv,
                blockSizeQ, blockSizeKV, (float)scaleVal, isCausal, queryOffset,
                prefixShape, biasPrefixStrides, dropout);
        }
        else if (typeof(T) == typeof(double))
        {
            BackwardDouble(
                (double[])(object)dOArr, (double[])(object)qArr, (double[])(object)kArr,
                (double[])(object)vArr, (double[])(object)oArr, (double[])(object)lseArr,
                AttentionBiasReader<double>.From(attentionBias),
                (double[])(object)dQArr, (double[])(object)dKArr, (double[])(object)dVArr,
                batchProduct, Sq, Sk, headDim, Dv,
                blockSizeQ, blockSizeKV, scaleVal, isCausal, queryOffset,
                prefixShape, biasPrefixStrides, dropout);
        }
        else
        {
            BackwardGeneric(
                dOArr, qArr, kArr, vArr, oArr, lseArr, attentionBias?.GetDataArray(),
                dQArr, dKArr, dVArr,
                batchProduct, Sq, Sk, headDim, Dv,
                blockSizeQ, blockSizeKV, scaleVal, isCausal, queryOffset,
                prefixShape, biasPrefixStrides, dropout);
        }

        return (dQ, dK, dV);
    }

    /// <summary>
    /// Rejects integer types in the generic ForwardGeneric /
    /// BackwardGeneric paths. Softmax outputs are in (0, 1); writing
    /// them back through <see cref="INumericOperations{T}.FromDouble"/>
    /// for an integer T would truncate every probability to 0, so
    /// the API would silently return meaningless results. Fail fast
    /// with a clear NotSupportedException — callers should pick
    /// float / double / Half / BFloat16 instead.
    /// </summary>
    private static void ThrowIfIntegralT()
    {
        if (typeof(T) == typeof(int) || typeof(T) == typeof(long)
            || typeof(T) == typeof(short) || typeof(T) == typeof(byte)
            || typeof(T) == typeof(uint) || typeof(T) == typeof(ulong)
            || typeof(T) == typeof(ushort) || typeof(T) == typeof(sbyte))
        {
            throw new NotSupportedException(
                $"FlashAttention<{typeof(T).Name}> is not supported: softmax outputs in (0, 1) " +
                "would truncate to 0 when written back through an integer type. " +
                "Use float, double, Half, or BFloat16.");
        }
    }

    /// <summary>
    /// L1-aware default block size for FlashAttention's Q/KV tiles
    /// along the SEQUENCE axis. <paramref name="seqDim"/> is the
    /// sequence dim being tiled (Sq for Q-tiles, Sk for KV-tiles);
    /// the returned tile is bounded by it so we never dispatch a
    /// tile larger than the matrix dimension itself.
    ///
    /// <para>Delegates to <see cref="AiDotNet.Tensors.Engines.Optimization.CacheOptimizer.ComputeOptimalTiling{T}"/>
    /// for the float / double primitives — matching the rest of the
    /// codebase's tile-sizing convention. For other T (BFloat16 /
    /// Half) falls back to 64, which is the historical default and
    /// matches FlashAttention2's hardcoded value.</para>
    /// </summary>
    private static int ResolveDefaultBlockSize(int seqDim)
    {
        if (typeof(T) == typeof(float))
        {
            var (m, _, _) = AiDotNet.Tensors.Engines.Optimization.CacheOptimizer
                .ComputeOptimalTiling<float>(seqDim, seqDim, seqDim);
            return Math.Max(16, Math.Min(m, 128));
        }
        if (typeof(T) == typeof(double))
        {
            var (m, _, _) = AiDotNet.Tensors.Engines.Optimization.CacheOptimizer
                .ComputeOptimalTiling<double>(seqDim, seqDim, seqDim);
            return Math.Max(16, Math.Min(m, 128));
        }
        return Math.Max(16, Math.Min(64, seqDim));
    }

    /// <summary>
    /// Validates that <paramref name="t"/> has shape
    /// <c>[...prefix..., Sq, Dv]</c>. Used by <see cref="Backward"/>
    /// to fail fast when <c>gradOutput</c> or <c>output</c> doesn't
    /// match the forward's contract.
    /// </summary>
    private static void EnsureBackwardShape(Tensor<T> t, int[] prefixShape, int Sq, int Dv, string paramName)
    {
        int expectedRank = prefixShape.Length + 2;
        if (t.Rank != expectedRank)
            throw new ArgumentException(
                $"{paramName} must have rank {expectedRank} ([...prefix..., Sq, Dv]); got rank {t.Rank}.",
                paramName);
        for (int i = 0; i < prefixShape.Length; i++)
        {
            if (t._shape[i] != prefixShape[i])
                throw new ArgumentException(
                    $"{paramName} prefix dim {i} = {t._shape[i]} but query/key/value have {prefixShape[i]}.",
                    paramName);
        }
        if (t._shape[expectedRank - 2] != Sq)
            throw new ArgumentException(
                $"{paramName} second-to-last dim must equal Sq={Sq}; got {t._shape[expectedRank - 2]}.",
                paramName);
        if (t._shape[expectedRank - 1] != Dv)
            throw new ArgumentException(
                $"{paramName} last dim must equal Dv={Dv}; got {t._shape[expectedRank - 1]}.",
                paramName);
    }

    /// <summary>
    /// Validates that <paramref name="lse"/> has shape
    /// <c>[...prefix..., Sq]</c>. Used by <see cref="Backward"/> to
    /// fail fast when <c>logsumexp</c> doesn't match the forward's
    /// contract.
    /// </summary>
    private static void EnsureLseShape(Tensor<T> lse, int[] prefixShape, int Sq)
    {
        int expectedRank = prefixShape.Length + 1;
        if (lse.Rank != expectedRank)
            throw new ArgumentException(
                $"logsumexp must have rank {expectedRank} ([...prefix..., Sq]); got rank {lse.Rank}.",
                nameof(lse));
        for (int i = 0; i < prefixShape.Length; i++)
        {
            if (lse._shape[i] != prefixShape[i])
                throw new ArgumentException(
                    $"logsumexp prefix dim {i} = {lse._shape[i]} but query/key/value have {prefixShape[i]}.",
                    nameof(lse));
        }
        if (lse._shape[expectedRank - 1] != Sq)
            throw new ArgumentException(
                $"logsumexp last dim must equal Sq={Sq}; got {lse._shape[expectedRank - 1]}.",
                nameof(lse));
    }

    /// <summary>
    /// Validates rank-N inputs and computes the batch flattening
    /// shape + strides used by all three kernels (float / double /
    /// generic). The bias broadcast strides are computed once here so
    /// the inner kernel just multiplies them — same shape as
    /// NumPy's broadcast iterator but specialized for the
    /// "leading-prefix broadcast against shared q/k/v prefix"
    /// case that attention bias actually uses.
    /// </summary>
    private static void ValidateInputs(
        Tensor<T> query, Tensor<T> key, Tensor<T> value, Tensor<T>? attentionBias,
        int queryOffset, bool isCausal,
        out int batchProduct, out int Sq, out int Sk, out int headDim, out int Dv,
        out int[] prefixShape, out int[] biasPrefixStrides, bool requireCausalWindowWithinKeys = true)
    {
        if (query is null) throw new ArgumentNullException(nameof(query));
        if (key is null) throw new ArgumentNullException(nameof(key));
        if (value is null) throw new ArgumentNullException(nameof(value));

        int qRank = query.Rank;
        int kRank = key.Rank;
        int vRank = value.Rank;
        if (qRank < 2) throw new ArgumentException($"FlashAttention requires query rank >= 2; got {qRank}.", nameof(query));
        if (kRank != qRank) throw new ArgumentException($"key rank ({kRank}) must equal query rank ({qRank}).", nameof(key));
        if (vRank != qRank) throw new ArgumentException($"value rank ({vRank}) must equal query rank ({qRank}).", nameof(value));

        // Last two dims define [Sq, D] / [Sk, D] / [Sk, Dv]. Leading
        // dims are the shared batch prefix.
        Sq = query._shape[qRank - 2];
        headDim = query._shape[qRank - 1];
        Sk = key._shape[kRank - 2];
        Dv = value._shape[vRank - 1];

        if (key._shape[kRank - 1] != headDim)
            throw new ArgumentException($"query/key headDim mismatch: {headDim} vs {key._shape[kRank - 1]}.", nameof(key));
        if (value._shape[vRank - 2] != Sk)
            throw new ArgumentException($"key/value seq len mismatch: {Sk} vs {value._shape[vRank - 2]}.", nameof(value));
        // queryOffset positions the query block inside KV history, and every kernel
        // read of it sits behind an `isCausal` test -- noncausal attention ignores
        // it entirely. So the window bound belongs to the causal path, and ordinary
        // noncausal attention may have more queries than memory tokens. A noncausal
        // caller who supplies an offset is silently getting no window at all, which
        // is reported rather than ignored.
        if (queryOffset < 0)
            throw new ArgumentException($"queryOffset={queryOffset} must be nonnegative.", nameof(queryOffset));
        if (!isCausal && queryOffset != 0)
            throw new ArgumentException($"queryOffset={queryOffset} is only meaningful for causal attention, which is off here; noncausal attention ignores the offset, so pass isCausal: true or queryOffset: 0.", nameof(queryOffset));
        // Subtraction rather than queryOffset + Sq, which overflows for a large offset.
        if (requireCausalWindowWithinKeys && isCausal && queryOffset > Sk - Sq)
            throw new ArgumentException($"queryOffset={queryOffset} + Sq={Sq} must be <= Sk={Sk} for causal attention.", nameof(queryOffset));

        // Build the shared prefix shape and verify q/k/v share it.
        prefixShape = new int[qRank - 2];
        batchProduct = 1;
        for (int i = 0; i < prefixShape.Length; i++)
        {
            int qd = query._shape[i];
            if (key._shape[i] != qd)
                throw new ArgumentException($"key prefix shape mismatch at axis {i}: query={qd} vs key={key._shape[i]}.", nameof(key));
            if (value._shape[i] != qd)
                throw new ArgumentException($"value prefix shape mismatch at axis {i}: query={qd} vs value={value._shape[i]}.", nameof(value));
            prefixShape[i] = qd;
            batchProduct *= qd;
        }

        // Bias broadcast: last two dims are [Sq, Sk]; leading dims
        // broadcast NumPy-style against prefixShape.
        biasPrefixStrides = Array.Empty<int>();
        if (attentionBias is not null)
        {
            int bRank = attentionBias.Rank;
            if (bRank < 2)
                throw new ArgumentException($"attentionBias rank must be >= 2; got {bRank}.", nameof(attentionBias));
            if (attentionBias._shape[bRank - 2] != Sq)
                throw new ArgumentException($"attentionBias last-two[-2] must be Sq={Sq}; got {attentionBias._shape[bRank - 2]}.", nameof(attentionBias));
            if (attentionBias._shape[bRank - 1] != Sk)
                throw new ArgumentException($"attentionBias last-two[-1] must be Sk={Sk}; got {attentionBias._shape[bRank - 1]}.", nameof(attentionBias));

            int biasPrefixRank = bRank - 2;
            // NumPy-broadcast contract: bias's prefix rank may be
            // EQUAL TO or LESS THAN the output prefix rank (left-pad
            // with implicit size-1 broadcasts). It cannot exceed —
            // a bias that's "wider" than the query/key prefix can't
            // broadcast meaningfully against query's leading dims.
            // Without this guard, leftPad goes negative and the
            // broadcast-stride computation indexes prefixShape with
            // a negative offset, throwing IndexOutOfRangeException
            // instead of a clear shape error.
            if (biasPrefixRank > prefixShape.Length)
                throw new ArgumentException(
                    $"attentionBias has {biasPrefixRank} prefix dim(s) (rank {bRank} minus the trailing [Sq, Sk]), " +
                    $"but query/key/value share only {prefixShape.Length} prefix dim(s). " +
                    $"Bias prefix rank must be <= query prefix rank for NumPy-style broadcasting.",
                    nameof(attentionBias));


            // NumPy-broadcast check: align trailing-prefix-axis-by-axis;
            // bias prefix shape can have fewer dims (left-padded with
            // size-1) and any size-1 axis broadcasts. Compute strides
            // such that each output prefix index maps to a flat bias
            // prefix offset, with stride 0 wherever a dim broadcasts.
            biasPrefixStrides = new int[prefixShape.Length];
            int leftPad = prefixShape.Length - biasPrefixRank;
            int biasStride = Sq * Sk; // last-two product = stride for the
                                       // last bias-prefix axis
            for (int i = biasPrefixRank - 1; i >= 0; i--)
            {
                int outAxis = leftPad + i;
                int bDim = attentionBias._shape[i];
                int oDim = prefixShape[outAxis];
                if (bDim == oDim)
                {
                    biasPrefixStrides[outAxis] = biasStride;
                }
                else if (bDim == 1)
                {
                    biasPrefixStrides[outAxis] = 0; // broadcast along this axis
                }
                else
                {
                    throw new ArgumentException(
                        $"attentionBias prefix dim {i} (size {bDim}) must equal " +
                        $"output prefix dim {outAxis} (size {oDim}) or be 1 to broadcast.",
                        nameof(attentionBias));
                }
                biasStride *= bDim;
            }
            // Left-padded axes of the bias prefix (where bias has fewer
            // leading dims than the output) implicitly broadcast — set
            // their stride to 0.
            for (int i = 0; i < leftPad; i++) biasPrefixStrides[i] = 0;
        }
    }

    /// <summary>
    /// Maps a flat batchProduct index <paramref name="b"/> to the
    /// equivalent flat bias prefix offset using the precomputed
    /// per-axis strides (entries with stride 0 cause broadcasting on
    /// that axis).
    /// </summary>
    private static int BiasPrefixOffsetFor(int b, int[] prefixShape, int[] biasPrefixStrides)
    {
        if (biasPrefixStrides.Length == 0) return 0;
        int offset = 0;
        int rem = b;
        for (int i = prefixShape.Length - 1; i >= 0; i--)
        {
            int axisIdx = rem % prefixShape[i];
            rem /= prefixShape[i];
            offset += axisIdx * biasPrefixStrides[i];
        }
        return offset;
    }

    // ── Float kernel (paper-faithful Dao 2023, GEMM-dispatch + AVX2/FMA SIMD) ──
    //
    // Score tile and PV update are dispatched through SimdGemm —
    // AiDotNet's BLIS-style FMA register-tiled SGEMM (Avx512Sgemm
    // when available, AVX2 otherwise). Per-row online-softmax + alpha
    // rescale stays on FlashAttentionFloatSimd's Vector256<float>
    // primitives (FastExp256, HorizontalMax, broadcast multiply).
    //
    // Why GEMM-dispatch beats per-row dot products:
    //   - Score: qLen × kLen separate 32-element dot products = 4096
    //     per-call dispatches with limited cache reuse on K. SgemmAdd
    //     batches the same work as one register-tiled call with K
    //     reused across all qLen output rows.
    //   - PV:    qLen × Dv updates accumulating across kLen V rows.
    //     Same locality argument; SgemmAdd uses MKL-class blocking.
    //
    // The remaining SIMD primitives handle the per-row work that
    // GEMM can't subsume: bias add, causal mask, online softmax max
    // + FastExp + alpha rescale.

    private static unsafe void ForwardFloat(
        float[] q, float[] k, float[] v, AttentionBiasReader<float>? bias,
        float[] o, float[] lse,
        int batchProduct, int Sq, int Sk, int headDim, int Dv,
        int blockSizeQ, int blockSizeKV, float scale, bool isCausal, int queryOffset,
        int[] prefixShape, int[] biasPrefixStrides, AttentionDropout dropout)
    {
        int Br = Math.Min(blockSizeQ, Sq);
        int Bc = Math.Min(blockSizeKV, Sk);
        int scoreLen = checked(Br * Bc);
        var scoreScratch = ArrayPool<float>.Shared.Rent(scoreLen);
        // A strided bias is gathered one tile at a time so the SIMD path retains the same arithmetic.
        var biasTile = bias is { IsContiguous: false } ? ArrayPool<float>.Shared.Rent(scoreLen) : null;
        var mRow = ArrayPool<float>.Shared.Rent(Br);
        var lRow = ArrayPool<float>.Shared.Rent(Br);
        // oBlock and sBlockPacked are sized Br × Dv and Br × Bc respectively.
        // sBlockPacked is the score buffer with row stride kLen at the
        // largest tile (Bc); when kLen < Bc we use a fresh per-call
        // packing — see the K-loop body. oBlock is Br × Dv contiguous;
        // when qLen < Br we use the prefix.
        var oBlock = ArrayPool<float>.Shared.Rent(checked(Br * Dv));

        try
        {
            fixed (float* pQ = q)
            fixed (float* pK = k)
            fixed (float* pV = v)
            fixed (float* pO = o)
            fixed (float* pLse = lse)
            fixed (float* pBias = biasTile is not null ? biasTile.AsSpan(0, scoreLen) : bias is null ? default(ReadOnlySpan<float>) : bias.ContiguousData.Span)
            fixed (float* pOBlock = oBlock)
            {
            for (int b = 0; b < batchProduct; b++)
            {
                int qBase = b * Sq * headDim;
                int kBase = b * Sk * headDim;
                int vBase = b * Sk * Dv;
                // The narrow path folds the keep scale into the kept weights (see DropAndScaleWeights), so its bound on
                // |V| shrinks by that scale; past it the wide accumulator applies the scale to the exact mean instead.
                float safeMagnitude = dropout.IsActive
                    ? (float)(float.MaxValue / (2.0 * Sk) / dropout.KeepScale)
                    : float.MaxValue / (2.0f * Sk);
                ScaledNumerator[]? wide = null;
                for (int j = vBase; j < vBase + Sk * Dv; j++)
                {
                    float mag = Math.Abs(v[j]);
                    if (mag <= safeMagnitude && (mag == 0 || mag >= 1.17549435e-38f)) continue;
                    wide = new ScaledNumerator[Br * Dv];
                    break;
                }
                // Empty when the narrow path runs: only the wide path reads the per-row mass.
                double[] wideMass = wide is null ? Array.Empty<double>() : new double[Br];
                int oBase = b * Sq * Dv;
                int lseBase = b * Sq;
                int biasBase = bias is not null ? BiasPrefixOffsetFor(b, prefixShape, biasPrefixStrides) : 0;

                for (int qStart = 0; qStart < Sq; qStart += Br)
                {
                    int qEnd = Math.Min(qStart + Br, Sq);
                    int qLen = qEnd - qStart;

                    for (int i = 0; i < qLen; i++)
                    {
                        mRow[i] = float.NegativeInfinity;
                        lRow[i] = 0f;
                    }
                    Array.Clear(oBlock, 0, qLen * Dv);
                    if (wide is not null)
                    {
                        Array.Clear(wide, 0, qLen * Dv);
                        Array.Clear(wideMass, 0, qLen);
                    }

                    for (int kStart = 0; kStart < Sk; kStart += Bc)
                    {
                        int kEnd = Math.Min(kStart + Bc, Sk);
                        int kLen = kEnd - kStart;
                        if (isCausal && kStart > queryOffset + qEnd - 1) break;

                        // SGEMM overwrites its output. Pack the tail tile with the actual kLen stride.
                        var sTile = scoreScratch.AsSpan(0, qLen * kLen);

                        // ── Score tile: S = Q_block @ K_block^T * scale
                        // Sgemm overwrite-version with stride+transpose: A=Q has
                        // row stride headDim, B=K has row stride headDim and is
                        // transposed; result is C=S with row stride kLen.
                        // Multi-thousand-element FMA register-tiled kernel —
                        // dramatically better cache reuse than qLen*kLen
                        // separate per-row dot products.
                        var qSpan = new ReadOnlySpan<float>(q, qBase + qStart * headDim, qLen * headDim);
                        var kSpan = new ReadOnlySpan<float>(k, kBase + kStart * headDim, kLen * headDim);
                        AiDotNet.Tensors.Engines.Simd.SimdGemm.Sgemm(
                            qSpan, headDim, transA: false,
                            kSpan, headDim, transB: true,
                            sTile, qLen, headDim, kLen);

                        // ── Apply scale + bias + causal mask in-place on S.
                        // Vector256<float> multiply for scale; per-row add for
                        // bias; scalar mask for causal positions (rare branch).
                        fixed (float* pSTile = sTile)
                        {
                            float* tileBias = null;
                            int biasRowStride = Sk;
                            // biasTile exists only for a strided bias, so a gathered tile always has its source.
                            if (biasTile is not null && bias is not null)
                            {
                                for (int i = 0; i < qLen; i++)
                                    for (int j = 0; j < kLen; j++)
                                        biasTile[i * kLen + j] = bias[biasBase + (qStart + i) * Sk + kStart + j];
                                tileBias = pBias;
                                biasRowStride = kLen;
                            }
                            else if (bias is not null)
                            {
                                tileBias = pBias + biasBase + qStart * Sk + kStart;
                            }
                            ApplyScaleBiasMaskFloat(
                                pSTile, qLen, kLen, scale,
                                tileBias,
                                biasRowStride, kStart,
                                isCausal, queryOffset, qStart);

                            // Accumulate unnormalized weights and divide the output only after the last tile.
                            for (int ii = 0; ii < qLen; ii++)
                            {
                                float* sRowPtr = pSTile + ii * kLen;
                                float* oRowPtr = pOBlock + ii * Dv;

                                if (wide is not null)
                                {
                                    // The SIMD exponential clamps its input. Preserve exact zero for masked weights
                                    // because even a tiny spurious probability times a near-limit V can be large.
                                    var scores = sTile.Slice(ii * kLen, kLen);
                                    float previousMax = mRow[ii], max = previousMax;
                                    for (int j = 0; j < kLen; j++) max = Math.Max(max, scores[j]);
                                    if (float.IsNegativeInfinity(max)) continue;
                                    double rescale = Math.Exp((double)previousMax - max);
                                    double mass = rescale * wideMass[ii];
                                    for (int j = 0; j < kLen; j++)
                                    {
                                        scores[j] = MathF.Exp(scores[j] - max);
                                        mass += scores[j];
                                    }
                                    if (dropout.IsActive)
                                        DropWeights(scores, dropout, b, qStart + ii, kStart);
                                    AccumulateScaled<float>(scores, v.AsSpan(vBase + kStart * Dv, kLen * Dv),
                                        wide.AsSpan(ii * Dv, Dv), rescale);
                                    wideMass[ii] = mass;
                                    mRow[ii] = max;
                                    lRow[ii] = (float)mass;
                                    continue;
                                }

                                FlashAttentionFloatSimd.RowMaxAndExp(
                                    sRowPtr, kLen, mRow[ii],
                                    out float mNew, out float alpha, out float lUpdate);

                                if (alpha != 1f) FlashAttentionFloatSimd.NormalizeRow(oRowPtr, alpha, Dv);
                                mRow[ii] = mNew;
                                lRow[ii] = alpha * lRow[ii] + lUpdate;
                                // The mass above is the softmax normalizer, taken before dropout; only P @ V drops.
                                if (dropout.IsActive)
                                    DropAndScaleWeights(new Span<float>(sRowPtr, kLen), dropout, b, qStart + ii, kStart);
                            }
                        }

                        if (wide is not null) continue;

                        // ── PV: oBlock += P @ V_block via SgemmAdd (β=1
                        // semantic). P is sTile with row stride kLen;
                        // V_block is v[vBase + kStart*Dv...] with row
                        // stride Dv; output oBlock has row stride Dv.
                        // SgemmAdd is the C += A·B BLAS-3 form — one
                        // register-tiled FMA dispatch instead of qLen*kLen
                        // per-row broadcast-FMAs.
                        var vSpan = new ReadOnlySpan<float>(v, vBase + kStart * Dv, kLen * Dv);
                        var oSpan = new Span<float>(oBlock, 0, qLen * Dv);
                        AiDotNet.Tensors.Engines.Simd.SimdGemm.SgemmAdd(
                            sTile, kLen, transA: false,
                            vSpan, Dv, transB: false,
                            oSpan, qLen, kLen, Dv);
                    }

                    // The narrow path already carries the keep scale in its weights, so each weighted product is formed
                    // at its final magnitude and a product the scale lifts out of the subnormal range is never rounded
                    // there first; the quotient is formed in double and rounded to float once. The wide path applies
                    // the keep scale to its exact mean.
                    double keepScale = dropout.KeepScaleOrOne;
                    for (int ii = 0; ii < qLen; ii++)
                    {
                        float* oRowPtr = pO + oBase + (qStart + ii) * Dv;
                        float* oBlockRowPtr = pOBlock + ii * Dv;
                        for (int d = 0; d < Dv; d++)
                            oRowPtr[d] = wide is null
                                ? (lRow[ii] <= 0f ? 0f : (float)((double)oBlockRowPtr[d] / lRow[ii]))
                                : (float)wide[ii * Dv + d].Mean(wideMass[ii], keepScale);
                        pLse[lseBase + qStart + ii] = mRow[ii] + MathF.Log(lRow[ii] == 0f ? 1e-30f : lRow[ii]);
                    }
                }
            }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(scoreScratch);
            if (biasTile is not null) ArrayPool<float>.Shared.Return(biasTile);
            ArrayPool<float>.Shared.Return(mRow);
            ArrayPool<float>.Shared.Return(lRow);
            ArrayPool<float>.Shared.Return(oBlock);
        }
    }

    /// <summary>
    /// Applies score-scale + optional bias + optional causal mask to a
    /// freshly-computed S tile in place. Vector256-multiply for scale;
    /// per-row add for bias (bias stride = Sk); scalar set-to-NegInf
    /// for the causal mask. Factored out of <see cref="ForwardFloat"/>
    /// to keep the GEMM-dispatch loop body readable.
    /// </summary>
    private static unsafe void ApplyScaleBiasMaskFloat(
        float* sTile, int qLen, int kLen, float scale,
        [ReadOnlyOperand] float* biasRowBase, int biasRowStride, int kStart,
        bool isCausal, int queryOffset, int qStart)
    {
        // Scale + optional bias in one pass.
        for (int ii = 0; ii < qLen; ii++)
        {
            float* sRow = sTile + ii * kLen;
            int jj = 0;
#if NET5_0_OR_GREATER
            if (System.Runtime.Intrinsics.X86.Avx.IsSupported && kLen >= 8)
            {
                var vScale = System.Runtime.Intrinsics.Vector256.Create(scale);
                int bulkEnd = kLen - (kLen & 7);
                if (biasRowBase is not null)
                {
                    float* biasRow = biasRowBase + ii * biasRowStride;
                    for (; jj < bulkEnd; jj += 8)
                    {
                        var s = System.Runtime.Intrinsics.X86.Avx.LoadVector256(sRow + jj);
                        var bv = System.Runtime.Intrinsics.X86.Avx.LoadVector256(biasRow + jj);
                        s = System.Runtime.Intrinsics.X86.Avx.Add(System.Runtime.Intrinsics.X86.Avx.Multiply(s, vScale), bv);
                        System.Runtime.Intrinsics.X86.Avx.Store(sRow + jj, s);
                    }
                }
                else
                {
                    for (; jj < bulkEnd; jj += 8)
                    {
                        var s = System.Runtime.Intrinsics.X86.Avx.LoadVector256(sRow + jj);
                        s = System.Runtime.Intrinsics.X86.Avx.Multiply(s, vScale);
                        System.Runtime.Intrinsics.X86.Avx.Store(sRow + jj, s);
                    }
                }
            }
#endif
            if (biasRowBase is not null)
            {
                float* biasRow = biasRowBase + ii * biasRowStride;
                for (; jj < kLen; jj++) sRow[jj] = sRow[jj] * scale + biasRow[jj];
            }
            else
            {
                for (; jj < kLen; jj++) sRow[jj] *= scale;
            }
        }

        // Causal mask — rare branch; skip the entire loop when not
        // requested. Per-row scalar set-to-NegInf for keys beyond
        // the visible position. This must run AFTER scale+bias because
        // a NegInf score must dominate any finite bias.
        if (isCausal)
        {
            for (int ii = 0; ii < qLen; ii++)
            {
                float* sRow = sTile + ii * kLen;
                int maxVisible = queryOffset + qStart + ii; // inclusive
                for (int jj = 0; jj < kLen; jj++)
                {
                    if ((kStart + jj) > maxVisible) sRow[jj] = float.NegativeInfinity;
                }
            }
        }
    }

    private static unsafe void BackwardFloat(
        float[] dO, float[] q, float[] k, float[] v, float[] o, float[] lse,
        AttentionBiasReader<float>? bias,
        float[] dQ, float[] dK, float[] dV,
        int batchProduct, int Sq, int Sk, int headDim, int Dv,
        int blockSizeQ, int blockSizeKV, float scale, bool isCausal, int queryOffset,
        int[] prefixShape, int[] biasPrefixStrides, AttentionDropout dropout)
    {
        // D_i = row-wise sum(dO * O) across Dv — used in dS. Inner sum
        // is a SIMD dot product (same primitive as the forward Q·K^T).
        int Br = Math.Min(blockSizeQ, Sq);
        int Bc = Math.Min(blockSizeKV, Sk);
        var D = ArrayPool<float>.Shared.Rent(checked(batchProduct * Sq));
        var sBlock = ArrayPool<float>.Shared.Rent(checked(Br * Bc));
        var pBlock = ArrayPool<float>.Shared.Rent(checked(Br * Bc));

        try
        {
            fixed (float* pdO_pre = dO)
            fixed (float* pO_pre = o)
            fixed (float* pD_pre = D)
            {
                for (int b = 0; b < batchProduct; b++)
                {
                    int oBase = b * Sq * Dv;
                    int dBase = b * Sq;
                    for (int i = 0; i < Sq; i++)
                    {
                        int oRow = oBase + i * Dv;
                        pD_pre[dBase + i] = FlashAttentionFloatSimd.DotProduct(
                            pdO_pre + oRow, pO_pre + oRow, Dv);
                    }
                }
            }

            fixed (float* pQ = q)
        fixed (float* pK = k)
        fixed (float* pV = v)
        fixed (float* pO = o)
        fixed (float* pdO = dO)
        fixed (float* pLse = lse)
        fixed (float* pdQ = dQ)
        fixed (float* pdK = dK)
        fixed (float* pdV = dV)
        fixed (float* pD = D)
        fixed (float* pSBlock = sBlock)
        fixed (float* pPBlock = pBlock)
        {
            for (int b = 0; b < batchProduct; b++)
            {
                int qBase = b * Sq * headDim;
                int kBase = b * Sk * headDim;
                int vBase = b * Sk * Dv;
                int oBase = b * Sq * Dv;
                int lseBase = b * Sq;
                int biasBase = bias is not null ? BiasPrefixOffsetFor(b, prefixShape, biasPrefixStrides) : 0;

                for (int qStart = 0; qStart < Sq; qStart += Br)
                {
                    int qEnd = Math.Min(qStart + Br, Sq);
                    int qLen = qEnd - qStart;
                    for (int kStart = 0; kStart < Sk; kStart += Bc)
                    {
                        int kEnd = Math.Min(kStart + Bc, Sk);
                        int kLen = kEnd - kStart;
                        if (isCausal && kStart > queryOffset + qEnd - 1) break;

                        // ── Recompute S = Q @ K^T * scale + bias  (SIMD dot)
                        for (int ii = 0; ii < qLen; ii++)
                        {
                            float* qRowPtr = pQ + qBase + (qStart + ii) * headDim;
                            float* sRowPtr = pSBlock + ii * Bc;
                            for (int jj = 0; jj < kLen; jj++)
                            {
                                float* kRowPtr = pK + kBase + (kStart + jj) * headDim;
                                float dot = FlashAttentionFloatSimd.DotProduct(qRowPtr, kRowPtr, headDim);
                                float score = dot * scale;
                                if (bias is not null)
                                    score += bias[biasBase + (qStart + ii) * Sk + (kStart + jj)];
                                if (isCausal && (kStart + jj) > queryOffset + qStart + ii)
                                    score = float.NegativeInfinity;
                                sRowPtr[jj] = score;
                            }
                        }

                        // ── P = exp(S - lse) using SIMD vector exp.
                        // Same FastExp256 pattern as forward; pBlock is
                        // freshly written so we don't need an alpha rescale.
                        for (int ii = 0; ii < qLen; ii++)
                        {
                            float lseV = pLse[lseBase + qStart + ii];
                            float* sRowPtr = pSBlock + ii * Bc;
                            float* pRowPtr = pPBlock + ii * Bc;
                            if (float.IsNegativeInfinity(lseV))
                            {
                                new Span<float>(pRowPtr, kLen).Clear();
                                continue;
                            }
                            int jj = 0;
#if NET5_0_OR_GREATER
                            // FastExp256 needs Avx2 and Fma (not just Avx): see FlashAttentionFloatSimd.RowMaxAndExp.
                            if (System.Runtime.Intrinsics.X86.Avx2.IsSupported && System.Runtime.Intrinsics.X86.Fma.IsSupported
                                && kLen >= 8)
                            {
                                var vLse = System.Runtime.Intrinsics.Vector256.Create(lseV);
                                int bulkEnd = kLen - (kLen & 7);
                                for (; jj < bulkEnd; jj += 8)
                                {
                                    var s = System.Runtime.Intrinsics.X86.Avx.LoadVector256(sRowPtr + jj);
                                    var p = AiDotNet.Tensors.Engines.Simd.SimdKernels.FastExp256(
                                        System.Runtime.Intrinsics.X86.Avx.Subtract(s, vLse));
                                    var masked = System.Runtime.Intrinsics.X86.Avx.CompareEqual(s,
                                        System.Runtime.Intrinsics.Vector256.Create(float.NegativeInfinity));
                                    System.Runtime.Intrinsics.X86.Avx.Store(pRowPtr + jj, System.Runtime.Intrinsics.X86.Avx.AndNot(masked, p));
                                }
                            }
#endif
                            for (; jj < kLen; jj++)
                                pRowPtr[jj] = MathF.Exp(sRowPtr[jj] - lseV);
                        }

                        // ── dV += P^T @ dO  — for each (jj, d), accumulate
                        // sum_ii P[ii,jj] · dO[ii,d]. Equivalent to: for
                        // each ii, AXPY add P[ii,jj] · dO[ii,:] into
                        // dV[jj, :]. AXPY is a textbook SIMD primitive.
                        for (int jj = 0; jj < kLen; jj++)
                        {
                            float* dvRowPtr = pdV + vBase + (kStart + jj) * Dv;
                            for (int ii = 0; ii < qLen; ii++)
                            {
                                float pij = pPBlock[ii * Bc + jj];
                                if (dropout.IsActive) pij *= dropout.Factor(b, qStart + ii, kStart + jj);
                                if (pij == 0f) continue;
                                float* dORowPtr = pdO + oBase + (qStart + ii) * Dv;
                                FlashAttentionFloatSimd.AxpyAccumulate(dvRowPtr, dORowPtr, pij, Dv);
                            }
                        }

                        // ── dQ, dK chain.
                        // dP[ii,jj] = dO[ii,:] · V[jj,:]   (SIMD dot)
                        // dS[ii,jj] = P[ii,jj] · (dP - D[ii]) · scale
                        // dQ[ii,:] += sum_jj dS[ii,jj] · K[jj,:]   (AXPY)
                        // dK[jj,:] += sum_ii dS[ii,jj] · Q[ii,:]   (AXPY)
                        for (int ii = 0; ii < qLen; ii++)
                        {
                            float* dORowPtr = pdO + oBase + (qStart + ii) * Dv;
                            if (float.IsNegativeInfinity(pLse[lseBase + qStart + ii])) continue;
                            float dI = pD[lseBase + qStart + ii];
                            float* dqRowPtr = pdQ + qBase + (qStart + ii) * headDim;
                            float* qRowPtr = pQ + qBase + (qStart + ii) * headDim;
                            double wideD = double.NaN; // the row's D in double, formed only if a dS overflows
                            for (int jj = 0; jj < kLen; jj++)
                            {
                                float p = pPBlock[ii * Bc + jj];
                                if (p == 0f) continue;
                                float* vRowPtr = pV + vBase + (kStart + jj) * Dv;
                                float dS;
                                if (!dropout.IsActive)
                                {
                                    dS = p * (FlashAttentionFloatSimd.DotProduct(dORowPtr, vRowPtr, Dv) - dI) * scale;
                                }
                                else
                                {
                                    // A dropped key's dP is zero by definition; its dot product is never formed, so an
                                    // overflowing dO·V cannot turn into Inf·0 = NaN. dS still runs: -p·dI is the softmax
                                    // contribution of the other keys. A kept key's float keep scale meets the probability
                                    // first: k·dO·V alone can overflow where p·k·dO·V - p·dI is in range. Both terms stay
                                    // in float, like dI (formed from the float output), so they cancel exactly when the
                                    // output does not depend on the key (one surviving key: dS must be 0, not a rounding
                                    // residue that a large K or Q would multiply up).
                                    float pk = dropout.Keeps(b, qStart + ii, kStart + jj) ? p * (float)dropout.KeepScale : 0f;
                                    float pkdP = pk > 0f ? pk * FlashAttentionFloatSimd.DotProduct(dORowPtr, vRowPtr, Dv) : 0f;
                                    dS = (pkdP - p * dI) * scale;
                                    if (float.IsNaN(dS) || float.IsInfinity(dS))
                                    {
                                        if (double.IsNaN(wideD))
                                            wideD = WideDropoutD(pQ + qBase + (qStart + ii) * headDim, pK + kBase, pV + vBase,
                                                dORowPtr, Sk, headDim, Dv, scale, bias, biasBase + (qStart + ii) * Sk,
                                                isCausal ? queryOffset + qStart + ii : int.MaxValue,
                                                pLse[lseBase + qStart + ii], dropout, b, qStart + ii);
                                        dS = WideDropoutDS(dORowPtr, vRowPtr, Dv, p, pk, wideD, scale);
                                    }
                                }
                                if (dS == 0f) continue;
                                float* kRowPtr = pK + kBase + (kStart + jj) * headDim;
                                float* dkRowPtr = pdK + kBase + (kStart + jj) * headDim;
                                FlashAttentionFloatSimd.AxpyAccumulate(dqRowPtr, kRowPtr, dS, headDim);
                                FlashAttentionFloatSimd.AxpyAccumulate(dkRowPtr, qRowPtr, dS, headDim);
                            }
                        }
                    }
                }
            }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(D);
            ArrayPool<float>.Shared.Return(sBlock);
            ArrayPool<float>.Shared.Return(pBlock);
        }
    }

    /// <summary>
    /// A float dropout dS whose fast form went nonfinite, re-formed in double (float products, dots and the keep scale all
    /// fit): <c>(pk·dP - p·D)·scale</c> with <paramref name="wideD"/> from <see cref="WideDropoutD"/>, so both cancelling
    /// terms come from the same float-rounded p·k and the same double dP. A dropped key (<paramref name="pk"/> 0) never
    /// forms dO·V.
    /// </summary>
    private static unsafe float WideDropoutDS(float* dORow, float* vRow, int Dv, float p, float pk, double wideD, float scale)
    {
        double dP = pk > 0f ? WideDot(dORow, vRow, Dv) : 0.0;
        return (float)(((double)pk * dP - (double)p * wideD) * scale);
    }

    private static unsafe double WideDot(float* a, float* b, int n)
    {
        double sum = 0.0;
        for (int d = 0; d < n; d++) sum += (double)a[d] * b[d];
        return sum;
    }

    /// <summary>
    /// D = dO·O of one query row in double, from its definition <c>Σ_j p_j·k_j·dP_j</c> over the kept keys rather than from
    /// the float-rounded output: each term is the same <c>pk·dP</c> the row's dS forms, so a row whose output depends on one
    /// surviving key gets dS = pk·dP - 1·(pk·dP) = 0 exactly, which a large K or Q would otherwise multiply up from a
    /// rounding residue. p and pk are formed as the tile loop forms them (MathF.Exp, float keep scale).
    /// </summary>
    private static unsafe double WideDropoutD(float* qRow, float* kSlice, float* vSlice, float* dORow, int Sk, int headDim,
        int Dv, float scale, AttentionBiasReader<float>? bias, int biasRow, int lastVisibleKey, float lse,
        AttentionDropout dropout, int slice, int row)
    {
        float keep = (float)dropout.KeepScale;
        double D = 0.0;
        for (int j = 0; j < Sk && j <= lastVisibleKey; j++)
        {
            if (!dropout.Keeps(slice, row, j)) continue;
            float score = FlashAttentionFloatSimd.DotProduct(qRow, kSlice + j * headDim, headDim) * scale;
            if (bias is not null) score += bias[biasRow + j];
            float p = MathF.Exp(score - lse);
            // exp underflowed to 0 (p is never negative). A NaN p (NaN inputs) is kept, so it propagates into D as the
            // fast path propagates it, rather than the fallback quietly dropping it.
            if (p <= 0f) continue;
            D += (double)(p * keep) * WideDot(dORow, vSlice + j * Dv, Dv);
        }
        return D;
    }

    // ── Double kernel (research / scientific) ──────────────────────────

    private static void ForwardDouble(
        double[] q, double[] k, double[] v, AttentionBiasReader<double>? bias,
        double[] o, double[] lse,
        int batchProduct, int Sq, int Sk, int headDim, int Dv,
        int blockSizeQ, int blockSizeKV, double scale, bool isCausal, int queryOffset,
        int[] prefixShape, int[] biasPrefixStrides, AttentionDropout dropout)
    {
        int Br = Math.Min(blockSizeQ, Sq);
        int Bc = Math.Min(blockSizeKV, Sk);
        // Each batch/head owns disjoint output rows. Give each worker its tile workspace,
        // as the original CPU double kernel parallelized over these heads too.
        CpuParallelSettings.ParallelForOrSerial(0, batchProduct, (long)batchProduct * Sq * Sk * headDim, b =>
        {
            var mRow = ArrayPool<double>.Shared.Rent(Br);
            var lRow = ArrayPool<double>.Shared.Rent(Br);
            var oBlock = ArrayPool<double>.Shared.Rent(checked(Br * Dv));
            var sBlock = ArrayPool<double>.Shared.Rent(checked(Br * Bc));
            try
            {
            int qBase = b * Sq * headDim;
            int kBase = b * Sk * headDim;
            int vBase = b * Sk * Dv;
            // As in ForwardFloat: the narrow path's kept weights carry the keep scale, so its bound shrinks by it.
            double safeMagnitude = dropout.IsActive
                ? double.MaxValue / (2.0 * Sk) / dropout.KeepScale
                : double.MaxValue / (2.0 * Sk);
            ScaledNumerator[]? wide = null;
            for (int j = vBase; j < vBase + Sk * Dv; j++)
            {
                double mag = Math.Abs(v[j]);
                if (mag <= safeMagnitude && (mag == 0 || mag >= 2.2250738585072014e-308)) continue;
                wide = new ScaledNumerator[Br * Dv];
                break;
            }
            int oBase = b * Sq * Dv;
            int lseBase = b * Sq;
            int biasBase = bias is not null ? BiasPrefixOffsetFor(b, prefixShape, biasPrefixStrides) : 0;

            for (int qStart = 0; qStart < Sq; qStart += Br)
            {
                int qEnd = Math.Min(qStart + Br, Sq);
                int qLen = qEnd - qStart;
                for (int i = 0; i < qLen; i++) { mRow[i] = double.NegativeInfinity; lRow[i] = 0.0; }
                Array.Clear(oBlock, 0, qLen * Dv);
                if (wide is not null) Array.Clear(wide, 0, qLen * Dv);

                for (int kStart = 0; kStart < Sk; kStart += Bc)
                {
                    int kEnd = Math.Min(kStart + Bc, Sk);
                    int kLen = kEnd - kStart;
                    if (isCausal && kStart > queryOffset + qEnd - 1) break;

                    for (int ii = 0; ii < qLen; ii++)
                    {
                        int qRow = qBase + (qStart + ii) * headDim;
                        for (int jj = 0; jj < kLen; jj++)
                        {
                            int kRow = kBase + (kStart + jj) * headDim;
                            double acc = 0.0;
                            for (int d = 0; d < headDim; d++) acc += q[qRow + d] * k[kRow + d];
                            double score = acc * scale;
                            if (bias is not null)
                                score += bias[biasBase + (qStart + ii) * Sk + (kStart + jj)];
                            if (isCausal && (kStart + jj) > queryOffset + qStart + ii)
                                score = double.NegativeInfinity;
                            sBlock[ii * Bc + jj] = score;
                        }
                    }

                    for (int ii = 0; ii < qLen; ii++)
                    {
                        int sRowBase = ii * Bc;
                        double rowMax = double.NegativeInfinity;
                        for (int jj = 0; jj < kLen; jj++)
                            if (sBlock[sRowBase + jj] > rowMax) rowMax = sBlock[sRowBase + jj];
                        double mPrev = mRow[ii];
                        // A completely masked tile contributes zero, including when it is the first tile.
                        if (double.IsNegativeInfinity(rowMax)) continue;
                        double mNew = Math.Max(mPrev, rowMax);
                        double alpha = double.IsNegativeInfinity(mPrev) ? 0.0 : Math.Exp(mPrev - mNew);
                        int oRowBase = ii * Dv;
                        double oldMass = alpha * lRow[ii];
                        double lNew = oldMass;
                        for (int jj = 0; jj < kLen; jj++)
                        {
                            double p = Math.Exp(sBlock[sRowBase + jj] - mNew);
                            sBlock[sRowBase + jj] = p;
                            lNew += p;
                        }
                        if (dropout.IsActive)
                        {
                            // Narrow: the keep scale meets each kept weight before it meets V, so a product that only
                            // the scale lifts out of the subnormal range is not rounded there first. Wide: the scale
                            // is applied to the exact mean (ScaledNumerator.Mean).
                            if (wide is null)
                                DropAndScaleWeights(sBlock.AsSpan(sRowBase, kLen), dropout, b, qStart + ii, kStart);
                            else
                                DropWeights(sBlock.AsSpan(sRowBase, kLen), dropout, b, qStart + ii, kStart);
                        }
                        mRow[ii] = mNew;
                        lRow[ii] = lNew;
                        if (wide is not null)
                        {
                            AccumulateScaled<double>(sBlock.AsSpan(sRowBase, kLen),
                                v.AsSpan(vBase + kStart * Dv, kLen * Dv), wide.AsSpan(oRowBase, Dv), alpha);
                            continue;
                        }
                        if (alpha != 1.0)
                            for (int d = 0; d < Dv; d++) oBlock[oRowBase + d] *= alpha;
                        for (int jj = 0; jj < kLen; jj++)
                        {
                            double weight = sBlock[sRowBase + jj];
                            int vRow = vBase + (kStart + jj) * Dv;
                            for (int d = 0; d < Dv; d++)
                                oBlock[oRowBase + d] += weight * v[vRow + d];
                        }
                    }
                }

                for (int ii = 0; ii < qLen; ii++)
                {
                    int oRow = oBase + (qStart + ii) * Dv;
                    for (int d = 0; d < Dv; d++)
                        o[oRow + d] = wide is null
                            ? (lRow[ii] <= 0 ? 0 : oBlock[ii * Dv + d] / lRow[ii])
                            : wide[ii * Dv + d].Mean(lRow[ii], dropout.KeepScaleOrOne);
                    lse[lseBase + qStart + ii] = mRow[ii] + Math.Log(lRow[ii] == 0.0 ? 1e-300 : lRow[ii]);
                }
            }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(mRow);
                ArrayPool<double>.Shared.Return(lRow);
                ArrayPool<double>.Shared.Return(oBlock);
                ArrayPool<double>.Shared.Return(sBlock);
            }
        });
    }

    /// <summary>
    /// dS for one (query, key) weight: <c>p·(dP - dI)·scale</c> without dropout. With dropout, a kept key contributes
    /// <c>p·k·dP</c> with the probability meeting the keep scale k before dO·V, so k·dO·V overflowing alone cannot
    /// make the gradient infinite (and then NaN in dS·Q, dS·K) when the product is in range; a dropped key contributes
    /// only <c>-p·dI</c>.
    /// </summary>
    private static double DropoutDS(AttentionDropout dropout, bool kept, double p, double dP, double dI, double scale)
        => dropout.IsActive
            ? ((kept ? p * dropout.KeepScale * dP : 0.0) - p * dI) * scale
            : p * (dP - dI) * scale;

    /// <summary>
    /// <see cref="DropoutDS"/> once its fast form went nonfinite. Each operand row is scaled down by the power of two of its
    /// largest magnitude (exact, apart from elements too small to matter beside it), so the dots dP and D = dO·O and every
    /// product stay in range whatever the inputs; the two terms are aligned to the larger exponent, scaled by the keep and
    /// score scales, and the exponents are restored with one exact power-of-two scaling. A dropped key never forms dO·V.
    /// </summary>
    private static double ScaledDropoutDS(AttentionDropout dropout, bool kept, double p, double[] dO, int dORow,
        double[] v, int vRow, double[] o, int Dv, double scale)
    {
        int eg = RowExponent(dO, dORow, Dv), ev = kept ? RowExponent(v, vRow, Dv) : int.MinValue, eo = RowExponent(o, dORow, Dv);
        double gs = ScaledNumerator.ScaleByPowerOfTwo(1.0, -eg), vs = kept ? ScaledNumerator.ScaleByPowerOfTwo(1.0, -ev) : 0, os = ScaledNumerator.ScaleByPowerOfTwo(1.0, -eo);
        double dP = 0.0, dI = 0.0;
        for (int d = 0; d < Dv; d++)
        {
            double g = dO[dORow + d] * gs;
            if (kept) dP += g * (v[vRow + d] * vs);
            dI += g * (o[dORow + d] * os);
        }
        // dP carries 2^(eg+ev), dI 2^(eg+eo): align both to the larger exponent (scaling the other down).
        int top = kept ? Math.Max(ev, eo) : eo;
        double dPa = kept ? ScaledNumerator.ScaleByPowerOfTwo(dP, ev - top) : 0.0;
        double dIa = ScaledNumerator.ScaleByPowerOfTwo(dI, eo - top);
        double scaled = DropoutDS(dropout, kept, p, dPa, dIa, scale);
        return ScaledNumerator.ScaleByPowerOfTwo(scaled, eg + top);
    }

    // The binary exponent of the largest |x| in a row (0 for an all-zero row), clamped to the normal range so 2^-e exists.
    private static int RowExponent(double[] x, int start, int count)
    {
        double max = 0.0;
        for (int i = start; i < start + count; i++) max = Math.Max(max, Math.Abs(x[i]));
        // All zero, NaN or infinite: no scaling; a NaN or infinite operand then propagates through the dots unchanged.
        if (max <= 0.0 || double.IsNaN(max) || double.IsInfinity(max)) return 0;
        int e = (int)((BitConverter.DoubleToInt64Bits(max) >> 52) & 0x7FF) - 1023;
        return Math.Max(e, -1022);
    }

    // Accumulate sum(weight * V) as a binary mantissa and an unbounded exponent, so neither a tiny rescale
    // factor nor a tiny quotient underflows a contribution whose final mean is still representable.
    // _magnitude is the largest |V| with positive weight and bounds the mean, because rounding must not
    // push a weighted mean of finite values past them (for example to infinity for equal MaxValue inputs).
    // Masked keys never contribute. One set of accumulators persists across the key tiles of a query block.
    private struct ScaledNumerator
    {
        // Below 2^-2200 a numerator divided by a mass of at least one cannot round to a nonzero double,
        // and adding it to any representable contribution cannot change that sum's rounding.
        private const int NegligibleExponent = -2200;
        private double _magnitude, _mantissa;
        private int _exponent;

        public void Rescale(double alpha)
        {
            if (alpha == 0)
            {
                this = default;
                return;
            }
            if (_mantissa == 0 || double.IsInfinity(_mantissa) || double.IsNaN(_mantissa)) return;
            _mantissa *= SplitExponent(alpha, out int exponent);
            _exponent += exponent;
            Normalize();
        }

        public void Add(double value, double weight)
        {
            if (double.IsInfinity(value) || double.IsNaN(value))
            {
                _mantissa += value;
                return;
            }
            if (value == 0 || double.IsInfinity(_mantissa) || double.IsNaN(_mantissa)) return;
            _magnitude = Math.Max(_magnitude, Math.Abs(value));
            double term = SplitExponent(weight, out int weightExponent) * SplitExponent(value, out int valueExponent);
            int termExponent = weightExponent + valueExponent;
            if (_mantissa == 0)
            {
                _mantissa = term;
                _exponent = termExponent;
            }
            else if (_exponent >= termExponent)
            {
                _mantissa += ScaleByPowerOfTwo(term, termExponent - _exponent);
            }
            else
            {
                _mantissa = term + ScaleByPowerOfTwo(_mantissa, _exponent - termExponent);
                _exponent = termExponent;
            }
            Normalize();
        }

        public double Mean(double mass) => Mean(mass, 1.0);

        /// <summary>
        /// The weighted mean times <paramref name="factor"/> (the dropout keep scale), rounded once: the factor is applied
        /// to the exact mantissa and exponent, so a mean that would round to zero or a subnormal on its own and is then
        /// lifted back by the factor keeps its value. The bound that a mean cannot exceed the largest contributing
        /// magnitude is applied to the unscaled mean; a factor of exactly 1 gives the plain mean.
        /// </summary>
        public double Mean(double mass, double factor)
        {
            if (mass == 0 || _mantissa == 0) return 0;
            if (double.IsInfinity(_mantissa) || double.IsNaN(_mantissa)) return _mantissa;
            double quotient = _mantissa / SplitExponent(mass, out int massExponent);
            int exponent = _exponent - massExponent;
            // A finite weighted mean cannot exceed the largest contributing magnitude: compare in (mantissa, exponent)
            // form, where neither side has rounded.
            double boundMantissa = SplitExponent(_magnitude, out int boundExponent);
            double normalized = SplitExponent(quotient, out int quotientExponent);
            exponent += quotientExponent;
            if (exponent > boundExponent || exponent == boundExponent && Math.Abs(normalized) > boundMantissa)
            {
                normalized = Math.Sign(normalized) * boundMantissa;
                exponent = boundExponent;
            }
            // A factor of 1 splits to (1, 0), so the plain mean is unchanged.
            double factorMantissa = SplitExponent(factor, out int factorExponent);
            return ScaleByPowerOfTwo(normalized * factorMantissa, exponent + factorExponent);
        }

        private void Normalize()
        {
            if (_mantissa == 0 || double.IsInfinity(_mantissa) || double.IsNaN(_mantissa))
            {
                if (_mantissa == 0) _exponent = 0;
                return;
            }
            _mantissa = SplitExponent(_mantissa, out int exponent);
            _exponent += exponent;
            if (_exponent < NegligibleExponent)
            {
                _mantissa = 0;
                _exponent = 0;
            }
        }

        // Returns m with 1 <= |m| < 2 and x == m * 2^exponent, for finite nonzero x including subnormals.
        private static double SplitExponent(double x, out int exponent)
        {
            long bits = BitConverter.DoubleToInt64Bits(x);
            int biased = (int)((bits >> 52) & 0x7FF);
            if (biased == 0)
            {
                bits = BitConverter.DoubleToInt64Bits(x * 18014398509481984.0); // 2^54
                biased = (int)((bits >> 52) & 0x7FF);
                exponent = biased - 1023 - 54;
            }
            else
            {
                exponent = biased - 1023;
            }
            return BitConverter.Int64BitsToDouble((bits & ~(0x7FFL << 52)) | (1023L << 52));
        }

        // x * 2^n with a single rounding, including into the subnormal range (as in C scalbn).
        internal static double ScaleByPowerOfTwo(double x, int n)
        {
            double twoTo1023 = BitConverter.Int64BitsToDouble(0x7FEL << 52);
            double twoToMinus969 = BitConverter.Int64BitsToDouble(54L << 52); // 2^-1022 * 2^53
            if (n > 1023)
            {
                x *= twoTo1023;
                n -= 1023;
                if (n > 1023)
                {
                    x *= twoTo1023;
                    n -= 1023;
                    if (n > 1023) n = 1023;
                }
            }
            else if (n < -1022)
            {
                x *= twoToMinus969;
                n += 1022 - 53;
                if (n < -1022)
                {
                    x *= twoToMinus969;
                    n += 1022 - 53;
                    if (n < -1022) n = -1022;
                }
            }
            return x * BitConverter.Int64BitsToDouble((long)(1023 + n) << 52);
        }
    }

    private static void AccumulateScaled<TValue>(ReadOnlySpan<TValue> weights, ReadOnlySpan<TValue> values,
        Span<ScaledNumerator> sums, double alpha) where TValue : unmanaged
    {
        static double Read(TValue value) => typeof(TValue) == typeof(float)
            ? Unsafe.As<TValue, float>(ref value) : Unsafe.As<TValue, double>(ref value);
        if (alpha != 1)
            for (int d = 0; d < sums.Length; d++) sums[d].Rescale(alpha);
        for (int j = 0; j < weights.Length; j++)
        {
            double weight = Read(weights[j]);
            if (weight == 0) continue;
            for (int d = 0; d < sums.Length; d++) sums[d].Add(Read(values[j * sums.Length + d]), weight);
        }
    }

    private static void BackwardDouble(
        double[] dO, double[] q, double[] k, double[] v, double[] o, double[] lse,
        AttentionBiasReader<double>? bias,
        double[] dQ, double[] dK, double[] dV,
        int batchProduct, int Sq, int Sk, int headDim, int Dv,
        int blockSizeQ, int blockSizeKV, double scale, bool isCausal, int queryOffset,
        int[] prefixShape, int[] biasPrefixStrides, AttentionDropout dropout)
    {
        int Br = Math.Min(blockSizeQ, Sq);
        int Bc = Math.Min(blockSizeKV, Sk);
        var D = ArrayPool<double>.Shared.Rent(checked(batchProduct * Sq));
        var sBlock = ArrayPool<double>.Shared.Rent(checked(Br * Bc));
        var pBlock = ArrayPool<double>.Shared.Rent(checked(Br * Bc));
        try
        {
        for (int b = 0; b < batchProduct; b++)
        {
            int oBase = b * Sq * Dv;
            int dBase = b * Sq;
            for (int i = 0; i < Sq; i++)
            {
                int oRow = oBase + i * Dv;
                double acc = 0.0;
                for (int d = 0; d < Dv; d++) acc += dO[oRow + d] * o[oRow + d];
                D[dBase + i] = acc;
            }
        }

        for (int b = 0; b < batchProduct; b++)
        {
            int qBase = b * Sq * headDim;
            int kBase = b * Sk * headDim;
            int vBase = b * Sk * Dv;
            int oBase = b * Sq * Dv;
            int lseBase = b * Sq;
            int biasBase = bias is not null ? BiasPrefixOffsetFor(b, prefixShape, biasPrefixStrides) : 0;

            for (int qStart = 0; qStart < Sq; qStart += Br)
            {
                int qEnd = Math.Min(qStart + Br, Sq);
                int qLen = qEnd - qStart;
                for (int kStart = 0; kStart < Sk; kStart += Bc)
                {
                    int kEnd = Math.Min(kStart + Bc, Sk);
                    int kLen = kEnd - kStart;
                    if (isCausal && kStart > queryOffset + qEnd - 1) break;

                    for (int ii = 0; ii < qLen; ii++)
                    {
                        int qRow = qBase + (qStart + ii) * headDim;
                        for (int jj = 0; jj < kLen; jj++)
                        {
                            int kRow = kBase + (kStart + jj) * headDim;
                            double acc = 0.0;
                            for (int d = 0; d < headDim; d++) acc += q[qRow + d] * k[kRow + d];
                            double score = acc * scale;
                            if (bias is not null)
                                score += bias[biasBase + (qStart + ii) * Sk + (kStart + jj)];
                            if (isCausal && (kStart + jj) > queryOffset + qStart + ii)
                                score = double.NegativeInfinity;
                            sBlock[ii * Bc + jj] = score;
                        }
                    }

                    for (int ii = 0; ii < qLen; ii++)
                    {
                        double lseV = lse[lseBase + qStart + ii];
                        for (int jj = 0; jj < kLen; jj++)
                            pBlock[ii * Bc + jj] = double.IsNegativeInfinity(lseV) ? 0.0 : Math.Exp(sBlock[ii * Bc + jj] - lseV);
                    }

                    for (int jj = 0; jj < kLen; jj++)
                    {
                        int vRow = vBase + (kStart + jj) * Dv;
                        for (int d = 0; d < Dv; d++)
                        {
                            double acc = 0.0;
                            for (int ii = 0; ii < qLen; ii++)
                            {
                                double probability = pBlock[ii * Bc + jj];
                                if (dropout.IsActive)
                                    probability *= dropout.FactorDouble(b, qStart + ii, kStart + jj);
                                if (probability != 0.0)
                                    acc += probability * dO[oBase + (qStart + ii) * Dv + d];
                            }
                            dV[vRow + d] += acc;
                        }
                    }

                    for (int ii = 0; ii < qLen; ii++)
                    {
                        int dORow = oBase + (qStart + ii) * Dv;
                        if (double.IsNegativeInfinity(lse[lseBase + qStart + ii])) continue;
                        double dI = D[lseBase + qStart + ii];
                        for (int jj = 0; jj < kLen; jj++)
                        {
                            int vRow = vBase + (kStart + jj) * Dv;
                            double p = pBlock[ii * Bc + jj];
                            if (p == 0.0) continue;
                            // A dropped key's dP is zero without forming dO·V (Inf·0 would be NaN); dS still runs. A kept
                            // key's keep scale meets the probability first (DropoutDS): k·dO·V alone can overflow where
                            // p·k·dO·V - p·dI is in range.
                            bool kept = !dropout.IsActive || dropout.Keeps(b, qStart + ii, kStart + jj);
                            double dP = 0.0;
                            if (kept)
                                for (int d = 0; d < Dv; d++) dP += dO[dORow + d] * v[vRow + d];
                            double dS = DropoutDS(dropout, kept, p, dP, dI, scale);
                            if (dropout.IsActive && (double.IsNaN(dS) || double.IsInfinity(dS)))
                                dS = ScaledDropoutDS(dropout, kept, p, dO, dORow, v, vRow, o, Dv, scale);
                            int qRow = qBase + (qStart + ii) * headDim;
                            int kRow = kBase + (kStart + jj) * headDim;
                            for (int d = 0; d < headDim; d++)
                            {
                                dQ[qRow + d] += dS * k[kRow + d];
                                dK[kRow + d] += dS * q[qRow + d];
                            }
                        }
                    }
                }
            }
        }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(D);
            ArrayPool<double>.Shared.Return(sBlock);
            ArrayPool<double>.Shared.Return(pBlock);
        }
    }

    /// <summary>
    /// Zeroes the dropped weights of one row of a score tile (columns <paramref name="col0"/> onward). Kept weights stay
    /// unscaled: the kernels multiply the normalized output by the keep scale once, which also keeps the wide
    /// accumulator's bound (a weighted mean never exceeds its largest value) valid.
    /// </summary>
    private static void DropWeights<TW>(Span<TW> weights, AttentionDropout dropout, int slice, int row, int col0)
        where TW : unmanaged
    {
        for (int j = 0; j < weights.Length; j++)
            if (!dropout.Keeps(slice, row, col0 + j)) weights[j] = default;
    }

    /// <summary>
    /// The narrow forward paths' form of <see cref="DropWeights{TW}"/>: dropped weights become zero and kept weights are
    /// multiplied by the keep scale (rounded to the weight's type), so P Z V is formed term by term at its final
    /// magnitude. The callers bound |V| by the keep scale before choosing this path, so the sum cannot overflow.
    /// </summary>
    private static void DropAndScaleWeights<TW>(Span<TW> weights, AttentionDropout dropout, int slice, int row, int col0)
        where TW : unmanaged
    {
        if (typeof(TW) == typeof(float))
        {
            var w = System.Runtime.InteropServices.MemoryMarshal.Cast<TW, float>(weights);
            float keep = (float)dropout.KeepScale;
            for (int j = 0; j < w.Length; j++) w[j] = dropout.Keeps(slice, row, col0 + j) ? w[j] * keep : 0f;
        }
        else
        {
            var w = System.Runtime.InteropServices.MemoryMarshal.Cast<TW, double>(weights);
            double keep = dropout.KeepScale;
            for (int j = 0; j < w.Length; j++) w[j] = dropout.Keeps(slice, row, col0 + j) ? w[j] * keep : 0.0;
        }
    }

    // ── Generic-T fallback (correct-but-slow via INumericOperations<T>) ──

    private static void ForwardGeneric(
        T[] q, T[] k, T[] v, T[]? bias, T[] o, T[] lse,
        int batchProduct, int Sq, int Sk, int headDim, int Dv,
        int blockSizeQ, int blockSizeKV, double scale, bool isCausal, int queryOffset,
        int[] prefixShape, int[] biasPrefixStrides, AttentionDropout dropout)
    {
        // Generic path: convert each tile through ToDouble, run the
        // double kernel inline, FromDouble for output. Slower than
        // the typed path but covers BFloat16 / Half / custom numerics.
        // Reject integral T (int / long) up front: softmax produces
        // probabilities in (0, 1), and FromDouble would truncate them
        // all to 0, returning meaningless gradients/outputs. Fail
        // fast with a clear NotSupportedException instead of silently
        // producing wrong values.
        ThrowIfIntegralT();
        var ops = MathHelper.GetNumericOperations<T>();

        int Br = Math.Min(blockSizeQ, Sq);
        int Bc = Math.Min(blockSizeKV, Sk);
        var mRow = new double[Br];
        var lRow = new double[Br];
        var oBlock = new double[Br * Dv];
        var sBlock = new double[Br * Bc];

        for (int b = 0; b < batchProduct; b++)
        {
            int qBase = b * Sq * headDim;
            int kBase = b * Sk * headDim;
            int vBase = b * Sk * Dv;
            int oBase = b * Sq * Dv;
            int lseBase = b * Sq;
            int biasBase = bias is not null ? BiasPrefixOffsetFor(b, prefixShape, biasPrefixStrides) : 0;

            for (int qStart = 0; qStart < Sq; qStart += Br)
            {
                int qEnd = Math.Min(qStart + Br, Sq);
                int qLen = qEnd - qStart;
                for (int i = 0; i < qLen; i++) { mRow[i] = double.NegativeInfinity; lRow[i] = 0.0; }
                Array.Clear(oBlock, 0, qLen * Dv);

                for (int kStart = 0; kStart < Sk; kStart += Bc)
                {
                    int kEnd = Math.Min(kStart + Bc, Sk);
                    int kLen = kEnd - kStart;
                    if (isCausal && kStart > queryOffset + qEnd - 1) break;

                    for (int ii = 0; ii < qLen; ii++)
                    {
                        int qRow = qBase + (qStart + ii) * headDim;
                        for (int jj = 0; jj < kLen; jj++)
                        {
                            int kRow = kBase + (kStart + jj) * headDim;
                            double acc = 0.0;
                            for (int d = 0; d < headDim; d++)
                                acc += ops.ToDouble(q[qRow + d]) * ops.ToDouble(k[kRow + d]);
                            double score = acc * scale;
                            if (bias is not null)
                                score += ops.ToDouble(bias[biasBase + (qStart + ii) * Sk + (kStart + jj)]);
                            if (isCausal && (kStart + jj) > queryOffset + qStart + ii)
                                score = double.NegativeInfinity;
                            sBlock[ii * Bc + jj] = score;
                        }
                    }

                    for (int ii = 0; ii < qLen; ii++)
                    {
                        int sRowBase = ii * Bc;
                        double rowMax = double.NegativeInfinity;
                        for (int jj = 0; jj < kLen; jj++)
                            if (sBlock[sRowBase + jj] > rowMax) rowMax = sBlock[sRowBase + jj];
                        double mPrev = mRow[ii];
                        double mNew = Math.Max(mPrev, rowMax);
                        double alpha = double.IsNegativeInfinity(mPrev) ? 0.0 : Math.Exp(mPrev - mNew);
                        int oRowBase = ii * Dv;
                        double lNew = alpha * lRow[ii];
                        for (int jj = 0; jj < kLen; jj++)
                        {
                            double p = Math.Exp(sBlock[sRowBase + jj] - mNew);
                            lNew += p;
                            if (dropout.IsActive && !dropout.Keeps(b, qStart + ii, kStart + jj)) p = 0.0;
                            int vRow = vBase + (kStart + jj) * Dv;
                            if (jj == 0 && alpha != 1.0)
                            {
                                for (int d = 0; d < Dv; d++)
                                    oBlock[oRowBase + d] = alpha * oBlock[oRowBase + d] + p * ops.ToDouble(v[vRow + d]);
                            }
                            else
                            {
                                for (int d = 0; d < Dv; d++)
                                    oBlock[oRowBase + d] += p * ops.ToDouble(v[vRow + d]);
                            }
                        }
                        mRow[ii] = mNew;
                        lRow[ii] = lNew;
                    }
                }

                for (int ii = 0; ii < qLen; ii++)
                {
                    double invL = lRow[ii] > 0.0 ? dropout.KeepScaleOrOne / lRow[ii] : 0.0;
                    int oRow = oBase + (qStart + ii) * Dv;
                    for (int d = 0; d < Dv; d++) o[oRow + d] = ops.FromDouble(oBlock[ii * Dv + d] * invL);
                    lse[lseBase + qStart + ii] = ops.FromDouble(mRow[ii] + Math.Log(lRow[ii] == 0.0 ? 1e-300 : lRow[ii]));
                }
            }
        }
    }

    private static void BackwardGeneric(
        T[] dO, T[] q, T[] k, T[] v, T[] o, T[] lse, T[]? bias,
        T[] dQ, T[] dK, T[] dV,
        int batchProduct, int Sq, int Sk, int headDim, int Dv,
        int blockSizeQ, int blockSizeKV, double scale, bool isCausal, int queryOffset,
        int[] prefixShape, int[] biasPrefixStrides, AttentionDropout dropout)
    {
        // Same integral-T guard as ForwardGeneric — see that comment.
        ThrowIfIntegralT();
        var ops = MathHelper.GetNumericOperations<T>();

        var D = new double[batchProduct * Sq];
        for (int b = 0; b < batchProduct; b++)
        {
            int oBase = b * Sq * Dv;
            int dBase = b * Sq;
            for (int i = 0; i < Sq; i++)
            {
                int oRow = oBase + i * Dv;
                double acc = 0.0;
                for (int d = 0; d < Dv; d++) acc += ops.ToDouble(dO[oRow + d]) * ops.ToDouble(o[oRow + d]);
                D[dBase + i] = acc;
            }
        }

        int Br = Math.Min(blockSizeQ, Sq);
        int Bc = Math.Min(blockSizeKV, Sk);
        var sBlock = new double[Br * Bc];
        var pBlock = new double[Br * Bc];

        for (int b = 0; b < batchProduct; b++)
        {
            int qBase = b * Sq * headDim;
            int kBase = b * Sk * headDim;
            int vBase = b * Sk * Dv;
            int oBase = b * Sq * Dv;
            int lseBase = b * Sq;
            int biasBase = bias is not null ? BiasPrefixOffsetFor(b, prefixShape, biasPrefixStrides) : 0;

            for (int qStart = 0; qStart < Sq; qStart += Br)
            {
                int qEnd = Math.Min(qStart + Br, Sq);
                int qLen = qEnd - qStart;
                for (int kStart = 0; kStart < Sk; kStart += Bc)
                {
                    int kEnd = Math.Min(kStart + Bc, Sk);
                    int kLen = kEnd - kStart;
                    if (isCausal && kStart > queryOffset + qEnd - 1) break;

                    for (int ii = 0; ii < qLen; ii++)
                    {
                        int qRow = qBase + (qStart + ii) * headDim;
                        for (int jj = 0; jj < kLen; jj++)
                        {
                            int kRow = kBase + (kStart + jj) * headDim;
                            double acc = 0.0;
                            for (int d = 0; d < headDim; d++)
                                acc += ops.ToDouble(q[qRow + d]) * ops.ToDouble(k[kRow + d]);
                            double score = acc * scale;
                            if (bias is not null)
                                score += ops.ToDouble(bias[biasBase + (qStart + ii) * Sk + (kStart + jj)]);
                            if (isCausal && (kStart + jj) > queryOffset + qStart + ii)
                                score = double.NegativeInfinity;
                            sBlock[ii * Bc + jj] = score;
                        }
                    }

                    for (int ii = 0; ii < qLen; ii++)
                    {
                        double lseV = ops.ToDouble(lse[lseBase + qStart + ii]);
                        for (int jj = 0; jj < kLen; jj++)
                            pBlock[ii * Bc + jj] = double.IsNegativeInfinity(lseV) ? 0.0 : Math.Exp(sBlock[ii * Bc + jj] - lseV);
                    }

                    for (int jj = 0; jj < kLen; jj++)
                    {
                        int vRow = vBase + (kStart + jj) * Dv;
                        for (int d = 0; d < Dv; d++)
                        {
                            double acc = 0.0;
                            for (int ii = 0; ii < qLen; ii++)
                            {
                                double probability = pBlock[ii * Bc + jj];
                                if (dropout.IsActive) probability *= dropout.FactorDouble(b, qStart + ii, kStart + jj);
                                acc += probability * ops.ToDouble(dO[oBase + (qStart + ii) * Dv + d]);
                            }
                            dV[vRow + d] = ops.Add(dV[vRow + d], ops.FromDouble(acc));
                        }
                    }

                    for (int ii = 0; ii < qLen; ii++)
                    {
                        int dORow = oBase + (qStart + ii) * Dv;
                        double dI = D[lseBase + qStart + ii];
                        for (int jj = 0; jj < kLen; jj++)
                        {
                            int vRow = vBase + (kStart + jj) * Dv;
                            // A dropped key's dP is zero without forming dO·V (Inf·0 would be NaN); dS still runs. A kept
                            // key's keep scale meets the probability first (DropoutDS): k·dO·V alone can overflow where
                            // p·k·dO·V - p·dI is in range.
                            bool kept = !dropout.IsActive || dropout.Keeps(b, qStart + ii, kStart + jj);
                            double dP = 0.0;
                            if (kept)
                                for (int d = 0; d < Dv; d++) dP += ops.ToDouble(dO[dORow + d]) * ops.ToDouble(v[vRow + d]);
                            double p = pBlock[ii * Bc + jj];
                            double dS = DropoutDS(dropout, kept, p, dP, dI, scale);
                            int qRow = qBase + (qStart + ii) * headDim;
                            int kRow = kBase + (kStart + jj) * headDim;
                            for (int d = 0; d < headDim; d++)
                            {
                                dQ[qRow + d] = ops.Add(dQ[qRow + d], ops.FromDouble(dS * ops.ToDouble(k[kRow + d])));
                                dK[kRow + d] = ops.Add(dK[kRow + d], ops.FromDouble(dS * ops.ToDouble(q[qRow + d])));
                            }
                        }
                    }
                }
            }
        }
    }
}

/// <summary>A logical, read-only bias. Contiguous tensors keep their shared storage and views use their own strides.</summary>
internal sealed class AttentionBiasReader<T>
{
    private readonly Tensor<T> _tensor;

    private AttentionBiasReader(Tensor<T> tensor)
    {
        _tensor = tensor;
        if (tensor.IsContiguous)
            ContiguousData = tensor.ReadOnlyData;
    }

    internal static AttentionBiasReader<T>? From(object? tensor) => tensor is null ? null : new AttentionBiasReader<T>((Tensor<T>)tensor);

    internal bool IsContiguous => _tensor.IsContiguous;
    internal ReadOnlyMemory<T> ContiguousData { get; }
    internal T this[int index] => IsContiguous ? ContiguousData.Span[index] : _tensor.GetFlat(index);
}
