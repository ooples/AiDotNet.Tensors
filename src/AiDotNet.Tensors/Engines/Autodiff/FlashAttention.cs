// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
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
    // Scratch tiles are fresh (zeroed) arrays rather than ArrayPool rentals: the kernels pin them and index with raw
    // pointers, and a pool's Rent is a virtual call whose returned length that pointer arithmetic cannot rely on.
    private static TS[] AllocateScratch<TS>(int length) where TS : unmanaged => new TS[length];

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
        if (blockSizeQ == 0)
            blockSizeQ = (typeof(T) == typeof(float) || typeof(T) == typeof(double))
                ? Math.Min(CpuEngine.AttentionCoreQueryBlock, Sq)
                : ResolveDefaultBlockSize(Sq);
        if (blockSizeKV == 0)
            blockSizeKV = (typeof(T) == typeof(float) || typeof(T) == typeof(double))
                ? Math.Min(CpuEngine.AttentionCoreKeyBlock, Sk)
                : ResolveDefaultBlockSize(Sk);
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

        using var outArrLease = output.LeaseArray();
        var outArr = outArrLease.Array;
        using var lseArrLease = logsumexp.LeaseArray();
        var lseArr = lseArrLease.Array;

        // Float / double primitive fast paths read strided views with unit-stride last dim
        // in place (zero copy for permuted [B, H, S, D] tensors) and parallelize across
        // (batchProduct, queryBlock) tiles with thread-local scratch and register-blocked GEMM.
        if (typeof(T) == typeof(float))
        {
            var qOp = new StridedOperand<float>((Tensor<float>)(object)query, prefixShape, Sq, headDim);
            var kOp = new StridedOperand<float>((Tensor<float>)(object)key, prefixShape, Sk, headDim);
            var vOp = new StridedOperand<float>((Tensor<float>)(object)value, prefixShape, Sk, Dv);
            ForwardFloat(
                qOp, kOp, vOp,
                AttentionBiasReader<float>.From(attentionBias),
                (float[])(object)outArr, (float[])(object)lseArr,
                batchProduct, Sq, Sk, headDim, Dv,
                blockSizeQ, blockSizeKV, (float)scaleVal, isCausal, queryOffset,
                prefixShape, biasPrefixStrides, dropout);
            qOp.KeepAlive();
            kOp.KeepAlive();
            vOp.KeepAlive();
        }
        else if (typeof(T) == typeof(double))
        {
            var qOp = new StridedOperand<double>((Tensor<double>)(object)query, prefixShape, Sq, headDim);
            var kOp = new StridedOperand<double>((Tensor<double>)(object)key, prefixShape, Sk, headDim);
            var vOp = new StridedOperand<double>((Tensor<double>)(object)value, prefixShape, Sk, Dv);
            ForwardDouble(
                qOp, kOp, vOp,
                AttentionBiasReader<double>.From(attentionBias),
                (double[])(object)outArr, (double[])(object)lseArr,
                batchProduct, Sq, Sk, headDim, Dv,
                blockSizeQ, blockSizeKV, scaleVal, isCausal, queryOffset,
                prefixShape, biasPrefixStrides, dropout);
            qOp.KeepAlive();
            kOp.KeepAlive();
            vOp.KeepAlive();
        }
        else
        {
            using var qArrLease = query.LeaseArray();
            using var kArrLease = key.LeaseArray();
            using var vArrLease = value.LeaseArray();
            ForwardGeneric(
                qArrLease.Array, kArrLease.Array, vArrLease.Array, attentionBias?.GetDataArray(), outArr, lseArr,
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

        if (blockSizeQ == 0)
            blockSizeQ = (typeof(T) == typeof(float) || typeof(T) == typeof(double))
                ? Math.Min(CpuEngine.AttentionCoreQueryBlock, Sq)
                : ResolveDefaultBlockSize(Sq);
        if (blockSizeKV == 0)
            blockSizeKV = (typeof(T) == typeof(float) || typeof(T) == typeof(double))
                ? Math.Min(CpuEngine.AttentionCoreKeyBlock, Sk)
                : ResolveDefaultBlockSize(Sk);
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

    /// <summary>
    /// Zero-copy strided reader for rank-N tensors whose innermost axis is unit-stride
    /// (e.g. permuted [B, H, S, D] views from [B, S, H, D] projections). Materializes a
    /// contiguous copy only when the innermost stride is not 1 or the tensor has no CPU array.
    /// </summary>
    private readonly struct StridedOperand<TElem> where TElem : unmanaged
    {
        public readonly TElem[] Data;
        public readonly int Offset;
        public readonly int RowStride;
        private readonly Tensor<TElem> _owner;
        private readonly bool _contiguous;
        private readonly int _batchStride;
        private readonly int _prefixRank;
        private readonly int _p1;
        private readonly int _s0;
        private readonly int _s1;
        private readonly int[] _prefixShape;
        private readonly int[] _prefixStrides;

        public StridedOperand(Tensor<TElem> tensor, int[] prefixShape, int seqLen, int lastDim)
        {
            int rank = tensor.Rank;
            if (tensor.IsContiguous)
            {
                var arr = tensor.GetCpuBackingForStridedReadUnmarked(out int off);
                if (arr is not null)
                {
                    _owner = tensor;
                    Data = arr;
                    Offset = off;
                    RowStride = lastDim;
                    _contiguous = true;
                    _batchStride = seqLen * lastDim;
                    _prefixRank = 0;
                    _p1 = 1;
                    _s0 = 0;
                    _s1 = 0;
                    _prefixShape = Array.Empty<int>();
                    _prefixStrides = Array.Empty<int>();
                    return;
                }
            }
            if (tensor._strides[rank - 1] == 1)
            {
                var arr = tensor.GetCpuBackingForStridedReadUnmarked(out int off);
                if (arr is not null)
                {
                    _owner = tensor;
                    Data = arr;
                    Offset = off;
                    RowStride = tensor._strides[rank - 2];
                    _contiguous = false;
                    _batchStride = 0;
                    _prefixRank = prefixShape.Length;
                    _prefixShape = prefixShape;
                    if (_prefixRank == 2)
                    {
                        _p1 = prefixShape[1];
                        _s0 = tensor._strides[0];
                        _s1 = tensor._strides[1];
                        _prefixStrides = Array.Empty<int>();
                    }
                    else if (_prefixRank == 1)
                    {
                        _p1 = 1;
                        _s0 = tensor._strides[0];
                        _s1 = 0;
                        _prefixStrides = Array.Empty<int>();
                    }
                    else
                    {
                        _p1 = 1;
                        _s0 = 0;
                        _s1 = 0;
                        var ps = new int[_prefixRank];
                        for (int i = 0; i < _prefixRank; i++) ps[i] = tensor._strides[i];
                        _prefixStrides = ps;
                    }
                    return;
                }
            }

            var contig = tensor.Contiguous();
            _owner = contig;
            Data = contig.GetCpuBackingForStridedReadUnmarked(out int contigOff) ?? contig.GetDataArray();
            Offset = contigOff;
            RowStride = lastDim;
            _contiguous = true;
            _batchStride = seqLen * lastDim;
            _prefixRank = 0;
            _p1 = 1;
            _s0 = 0;
            _s1 = 0;
            _prefixShape = Array.Empty<int>();
            _prefixStrides = Array.Empty<int>();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void KeepAlive() => GC.KeepAlive(_owner);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public int BatchBase(int b)
        {
            if (_contiguous) return Offset + b * _batchStride;
            if (_prefixRank == 2) return Offset + (b / _p1) * _s0 + (b % _p1) * _s1;
            if (_prefixRank == 1) return Offset + b * _s0;
            int off = Offset;
            int rem = b;
            for (int i = _prefixRank - 1; i >= 0; i--)
            {
                int idx = rem % _prefixShape[i];
                rem /= _prefixShape[i];
                off += idx * _prefixStrides[i];
            }
            return off;
        }
    }

    private sealed class DoubleAttentionScratch
    {
        [ThreadStatic] private static DoubleAttentionScratch? t_instance;
        private readonly double[][] _slots = new double[6][];

        public static DoubleAttentionScratch ForThread() => t_instance ??= new DoubleAttentionScratch();

        public double[] Get(int slot, int length)
        {
            var a = _slots[slot];
            if (a is null || a.Length < length) _slots[slot] = a = new double[length];
            return a;
        }
    }

    private static unsafe bool HasExtremeOrSubnormalFloat(
        float[] v, int vBase, int Sk, int Dv, int vRowStride, float safeMagnitude)
    {
        const float minNormal = 1.17549435e-38f;
        if (vRowStride == Dv)
        {
            int total = Sk * Dv;
            int j = 0;
#if NET5_0_OR_GREATER
            if (System.Runtime.Intrinsics.X86.Avx.IsSupported && total >= 8)
            {
                var absMask = System.Runtime.Intrinsics.Vector256.AsSingle(
                    System.Runtime.Intrinsics.Vector256.Create(0x7FFFFFFF));
                var vSafe = System.Runtime.Intrinsics.Vector256.Create(safeMagnitude);
                var vMin = System.Runtime.Intrinsics.Vector256.Create(minNormal);
                var vZero = System.Runtime.Intrinsics.Vector256<float>.Zero;
                int bulk = total & ~7;
                fixed (float* pv = &v[vBase])
                {
                    for (; j < bulk; j += 8)
                    {
                        var mag = System.Runtime.Intrinsics.X86.Avx.And(
                            System.Runtime.Intrinsics.X86.Avx.LoadVector256(pv + j), absMask);
                        var tooBig = System.Runtime.Intrinsics.X86.Avx.CompareGreaterThan(mag, vSafe);
                        var nonZero = System.Runtime.Intrinsics.X86.Avx.CompareNotEqual(mag, vZero);
                        var sub = System.Runtime.Intrinsics.X86.Avx.And(
                            nonZero, System.Runtime.Intrinsics.X86.Avx.CompareLessThan(mag, vMin));
                        var isNan = System.Runtime.Intrinsics.X86.Avx.CompareUnordered(mag, mag);
                        var bad = System.Runtime.Intrinsics.X86.Avx.Or(
                            System.Runtime.Intrinsics.X86.Avx.Or(tooBig, sub), isNan);
                        if (System.Runtime.Intrinsics.X86.Avx.MoveMask(bad) != 0) return true;
                    }
                }
            }
#endif
            for (; j < total; j++)
            {
                float mag = Math.Abs(v[vBase + j]);
                if (float.IsNaN(mag) || mag > safeMagnitude || (mag != 0f && mag < minNormal)) return true;
            }
            return false;
        }

        for (int r = 0; r < Sk; r++)
        {
            int rowOff = vBase + r * vRowStride;
            for (int d = 0; d < Dv; d++)
            {
                float mag = Math.Abs(v[rowOff + d]);
                if (float.IsNaN(mag) || mag > safeMagnitude || (mag != 0f && mag < minNormal)) return true;
            }
        }
        return false;
    }

    private static bool HasExtremeOrSubnormalDouble(
        double[] v, int vBase, int Sk, int Dv, int vRowStride, double safeMagnitude)
    {
        const double minNormal = 2.2250738585072014e-308;
        for (int r = 0; r < Sk; r++)
        {
            int rowOff = vBase + r * vRowStride;
            for (int d = 0; d < Dv; d++)
            {
                double mag = Math.Abs(v[rowOff + d]);
                if (double.IsNaN(mag) || mag > safeMagnitude || (mag != 0.0 && mag < minNormal)) return true;
            }
        }
        return false;
    }

    private static unsafe float ExpShiftedSumZeroNegInf(float[] x, int off, int n, float shift)
    {
#if NET5_0_OR_GREATER
        if (System.Runtime.Intrinsics.X86.Avx2.IsSupported && System.Runtime.Intrinsics.X86.Fma.IsSupported && n >= 8)
        {
            int n8 = n & ~7;
            var vs = System.Runtime.Intrinsics.Vector256.Create(shift);
            var vNegInf = System.Runtime.Intrinsics.Vector256.Create(float.NegativeInfinity);
            var acc = System.Runtime.Intrinsics.Vector256<float>.Zero;
            fixed (float* px = &x[off])
            {
                for (int i = 0; i < n8; i += 8)
                {
                    var raw = System.Runtime.Intrinsics.X86.Avx.LoadVector256(px + i);
                    var e = AiDotNet.Tensors.Engines.Simd.SimdKernels.FastExp256(
                        System.Runtime.Intrinsics.X86.Avx.Subtract(raw, vs));
                    e = System.Runtime.Intrinsics.X86.Avx.AndNot(
                        System.Runtime.Intrinsics.X86.Avx.CompareEqual(raw, vNegInf), e);
                    System.Runtime.Intrinsics.X86.Avx.Store(px + i, e);
                    acc = System.Runtime.Intrinsics.X86.Avx.Add(acc, e);
                }
                float* lanes = stackalloc float[8];
                System.Runtime.Intrinsics.X86.Avx.Store(lanes, acc);
                float sum = 0f;
                for (int l = 0; l < 8; l++) sum += lanes[l];
                for (int i = n8; i < n; i++)
                {
                    float e = MathF.Exp(px[i] - shift);
                    px[i] = e;
                    sum += e;
                }
                return sum;
            }
        }
#endif
        float total = 0f;
        for (int c = 0; c < n; c++)
        {
            float e = (float)Math.Exp(x[off + c] - shift);
            x[off + c] = e;
            total += e;
        }
        return total;
    }

    // ── Float kernel (parallel over (batchProduct, queryBlock), register-blocked TileGemm) ──
    private static void ForwardFloat(
        StridedOperand<float> q, StridedOperand<float> k, StridedOperand<float> v, AttentionBiasReader<float>? bias,
        float[] o, float[] lse,
        int batchProduct, int Sq, int Sk, int headDim, int Dv,
        int blockSizeQ, int blockSizeKV, float scale, bool isCausal, int queryOffset,
        int[] prefixShape, int[] biasPrefixStrides, AttentionDropout dropout)
    {
        if (batchProduct == 0 || Sq == 0) return;
        int Br = Math.Min(blockSizeQ, Sq);
        int Bc = Math.Min(blockSizeKV, Sk);
        int queryBlocks = (Sq + Br - 1) / Br;
        int tasks = batchProduct * queryBlocks;
        long work = (long)batchProduct * Sq * Sk * (headDim + Dv);
        float safeMagnitude = dropout.IsActive
            ? (float)(float.MaxValue / (2.0 * Math.Max(1, Sk)) / dropout.KeepScale)
            : float.MaxValue / (2.0f * Math.Max(1, Sk));
        bool mayHaveNegInf = isCausal || bias is not null;

        CpuParallelSettings.ParallelForOrSerial(0, tasks, work, unit =>
        {
            int b = unit / queryBlocks;
            int qStart = (unit % queryBlocks) * Br;
            int qEnd = Math.Min(qStart + Br, Sq);
            int qLen = qEnd - qStart;

            int qBase = q.BatchBase(b);
            int kBase = k.BatchBase(b);
            int vBase = v.BatchBase(b);
            int oBase = b * Sq * Dv;
            int lseBase = b * Sq;
            int biasBase = bias is not null ? BiasPrefixOffsetFor(b, prefixShape, biasPrefixStrides) : 0;

            var ws = CpuEngine.AttentionScratch.ForThread();
            float[] qs = ws.Get(0, Br * headDim);
            float[] kt = ws.Get(1, headDim * Bc);
            float[] sc = ws.Get(2, Br * Bc);
            float[] acc = ws.Get(3, Br * Dv);
            float[] mRow = ws.Get(4, Br);
            float[] lRow = ws.Get(5, Br);

            bool deferScale = false;
            float absScale = Math.Abs(scale);
            if (absScale > 1f)
            {
                float limit = float.MaxValue / absScale;
                for (int r = 0; r < qLen && !deferScale; r++)
                {
                    int qRow = qBase + (qStart + r) * q.RowStride;
                    for (int d = 0; d < headDim; d++)
                    {
                        float vq = Math.Abs(q.Data[qRow + d]);
                        if (vq > limit && !float.IsInfinity(vq)) { deferScale = true; break; }
                    }
                }
            }
            for (int r = 0; r < qLen; r++)
            {
                if (deferScale)
                    Array.Copy(q.Data, qBase + (qStart + r) * q.RowStride, qs, r * headDim, headDim);
                else
                    CpuEngine.ScaleCopy(q.Data, qBase + (qStart + r) * q.RowStride, qs, r * headDim, headDim, scale);
                mRow[r] = float.NegativeInfinity;
                lRow[r] = 0f;
            }
            Array.Clear(acc, 0, qLen * Dv);

            bool needsWide = Sk > 0 && HasExtremeOrSubnormalFloat(v.Data, vBase, Sk, Dv, v.RowStride, safeMagnitude);
            ScaledNumerator[]? wide = needsWide ? new ScaledNumerator[qLen * Dv] : null;
            double[] wideMass = needsWide ? new double[qLen] : Array.Empty<double>();
            float[]? vContigTile = (needsWide && v.RowStride != Dv) ? new float[Bc * Dv] : null;

            for (int kStart = 0; kStart < Sk; kStart += Bc)
            {
                int kEnd = Math.Min(kStart + Bc, Sk);
                int kLen = kEnd - kStart;
                if (isCausal && kStart > queryOffset + qEnd - 1) break;

                CpuEngine.TransposeKeyBlock(k.Data, kBase + kStart * k.RowStride, k.RowStride, kt, headDim, kLen, Bc);
                CpuEngine.TileGemm(qs, 0, headDim, kt, 0, Bc, sc, 0, Bc, qLen, kLen, headDim, accumulate: false);
                if (deferScale)
                {
                    for (int r = 0; r < qLen; r++)
                        CpuEngine.Scale(sc, r * Bc, kLen, scale);
                }

                if (bias is not null)
                {
                    if (bias.IsContiguous)
                    {
                        var bSpan = bias.ContiguousData.Span;
                        for (int r = 0; r < qLen; r++)
                        {
                            int sOff = r * Bc;
                            int bOff = biasBase + (qStart + r) * Sk + kStart;
                            int c = 0;
#if NET5_0_OR_GREATER
                            int w = System.Numerics.Vector<float>.Count;
                            for (; c <= kLen - w; c += w)
                            {
                                var sv = new System.Numerics.Vector<float>(sc, sOff + c);
                                var bv = new System.Numerics.Vector<float>(bSpan.Slice(bOff + c, w));
                                (sv + bv).CopyTo(sc, sOff + c);
                            }
#endif
                            for (; c < kLen; c++) sc[sOff + c] += bSpan[bOff + c];
                        }
                    }
                    else
                    {
                        for (int r = 0; r < qLen; r++)
                        {
                            int sOff = r * Bc;
                            int bRow = biasBase + (qStart + r) * Sk + kStart;
                            for (int c = 0; c < kLen; c++) sc[sOff + c] += bias[bRow + c];
                        }
                    }
                }

                if (isCausal && kEnd - 1 > queryOffset + qStart)
                {
                    for (int r = 0; r < qLen; r++)
                    {
                        int firstMasked = queryOffset + qStart + r - kStart + 1;
                        if (firstMasked < 0) firstMasked = 0;
                        if (firstMasked < kLen)
                        {
                            int sOff = r * Bc;
                            for (int c = firstMasked; c < kLen; c++) sc[sOff + c] = float.NegativeInfinity;
                        }
                    }
                }

                if (wide is not null)
                {
                    ReadOnlySpan<float> vTileSpan;
                    if (vContigTile is not null)
                    {
                        for (int jj = 0; jj < kLen; jj++)
                            Array.Copy(v.Data, vBase + (kStart + jj) * v.RowStride, vContigTile, jj * Dv, Dv);
                        vTileSpan = vContigTile.AsSpan(0, kLen * Dv);
                    }
                    else
                    {
                        vTileSpan = v.Data.AsSpan(vBase + kStart * Dv, kLen * Dv);
                    }

                    for (int r = 0; r < qLen; r++)
                    {
                        var scores = sc.AsSpan(r * Bc, kLen);
                        float previousMax = mRow[r], max = previousMax;
                        for (int j = 0; j < kLen; j++)
                            if (scores[j] > max) max = scores[j];
                        if (float.IsNegativeInfinity(max)) continue;
                        double rescale = Math.Exp((double)previousMax - max);
                        double mass = rescale * wideMass[r];
                        for (int j = 0; j < kLen; j++)
                        {
                            scores[j] = (float)Math.Exp(scores[j] - max);
                            mass += scores[j];
                        }
                        if (dropout.IsActive)
                            DropWeights(scores, dropout, b, qStart + r, kStart);
                        AccumulateScaled<float>(scores, vTileSpan, wide.AsSpan(r * Dv, Dv), rescale);
                        wideMass[r] = mass;
                        mRow[r] = max;
                        lRow[r] = (float)mass;
                    }
                    continue;
                }

                bool anyActive = false;
                for (int r = 0; r < qLen; r++)
                {
                    int sOff = r * Bc;
                    float blockMax = CpuEngine.RowMax(sc, sOff, kLen);
                    if (float.IsNegativeInfinity(blockMax))
                    {
                        Array.Clear(sc, sOff, kLen);
                        continue;
                    }
                    anyActive = true;
                    float mPrev = mRow[r];
                    float mNew = mPrev > blockMax ? mPrev : blockMax;
                    float alpha = float.IsNegativeInfinity(mPrev) ? 0f : (float)Math.Exp(mPrev - mNew);
                    float blockSum = mayHaveNegInf
                        ? ExpShiftedSumZeroNegInf(sc, sOff, kLen, mNew)
                        : CpuEngine.ExpShiftedSum(sc, sOff, kLen, mNew);
                    if (alpha != 1f) CpuEngine.Scale(acc, r * Dv, Dv, alpha);
                    mRow[r] = mNew;
                    lRow[r] = alpha * lRow[r] + blockSum;
                    if (dropout.IsActive)
                        DropAndScaleWeights(sc.AsSpan(sOff, kLen), dropout, b, qStart + r, kStart);
                }

                if (anyActive)
                {
                    CpuEngine.TileGemm(sc, 0, Bc, v.Data, vBase + kStart * v.RowStride, v.RowStride,
                        acc, 0, Dv, qLen, Dv, kLen, accumulate: true);
                }
            }

            double keepScale = dropout.KeepScaleOrOne;
            for (int r = 0; r < qLen; r++)
            {
                int oRow = oBase + (qStart + r) * Dv;
                float sum = lRow[r];
                if (wide is not null)
                {
                    for (int d = 0; d < Dv; d++)
                        o[oRow + d] = (float)wide[r * Dv + d].Mean(wideMass[r], keepScale);
                }
                else if (sum <= 0f)
                {
                    Array.Clear(o, oRow, Dv);
                }
                else
                {
                    CpuEngine.ScaleCopy(acc, r * Dv, o, oRow, Dv, 1f / sum);
                }
                lse[lseBase + qStart + r] = mRow[r] + (float)Math.Log(sum == 0f ? 1e-30f : sum);
            }
        }, deterministicSafe: true);
    }

    private sealed class DoubleBackwardScratch
    {
        [ThreadStatic] private static DoubleBackwardScratch? t_instance;
        private readonly double[][] _slots = new double[7][];

        public static DoubleBackwardScratch ForThread() => t_instance ??= new DoubleBackwardScratch();

        public double[] Get(int slot, int length)
        {
            var a = _slots[slot];
            if (a is null || a.Length < length) _slots[slot] = a = new double[length];
            return a;
        }
    }

    private static void ScaleCopyDoubleBwd(double[] src, int sOff, double[] dst, int dOff, int n, double a)
    {
        int w = System.Numerics.Vector<double>.Count, i = 0;
        var va = new System.Numerics.Vector<double>(a);
        for (; i <= n - w; i += w) (new System.Numerics.Vector<double>(src, sOff + i) * va).CopyTo(dst, dOff + i);
        for (; i < n; i++) dst[dOff + i] = src[sOff + i] * a;
    }

    private static void TransposeBlockDoubleBwd(
        double[] src, int srcOff, int rowStride, double[] block, int depth, int cols, int stride)
    {
        for (int c = 0; c < cols; c++)
        {
            int sRow = srcOff + c * rowStride;
            for (int d = 0; d < depth; d++) block[d * stride + c] = src[sRow + d];
        }
    }

    private static unsafe void TileGemmDoubleBwd(
        [ReadOnlyOperand] double[] a, int aOff, int lda,
        [ReadOnlyOperand] double[] b, int bOff, int ldb,
        double[] c, int cOff, int ldc,
        int M, int N, int K, bool accumulate, int aStep = 1)
    {
        if (M <= 0 || N <= 0) return;
        fixed (double* pa0 = a, pb0 = b, pc0 = c)
        {
            double* pa = pa0 + aOff, pb = pb0 + bOff, pc = pc0 + cOff;
#if NET5_0_OR_GREATER
            if (System.Runtime.Intrinsics.X86.Fma.IsSupported)
            {
                int i = 0;
                for (; i + 4 <= M; i += 4)
                    TileRows4AvxDoubleBwd(pa + (long)i * lda, lda, aStep, pb, ldb, pc + (long)i * ldc, ldc, N, K, accumulate);
                for (; i < M; i++)
                    TileRows1AvxDoubleBwd(pa + (long)i * lda, aStep, pb, ldb, pc + (long)i * ldc, N, K, accumulate);
                return;
            }
#endif
            int w = System.Numerics.Vector<double>.Count;
            for (int i = 0; i < M; i++)
            {
                double* ar = pa + (long)i * lda, cr = pc + (long)i * ldc;
                int j = 0;
                for (; j + w <= N; j += w)
                {
                    var acc = accumulate ? Unsafe.Read<System.Numerics.Vector<double>>(cr + j)
                                         : System.Numerics.Vector<double>.Zero;
                    for (int p = 0; p < K; p++)
                        acc += new System.Numerics.Vector<double>(ar[(long)p * aStep])
                               * Unsafe.Read<System.Numerics.Vector<double>>(pb + (long)p * ldb + j);
                    Unsafe.Write(cr + j, acc);
                }
                for (; j < N; j++)
                {
                    double sum = accumulate ? cr[j] : 0.0;
                    for (int p = 0; p < K; p++) sum += ar[(long)p * aStep] * pb[(long)p * ldb + j];
                    cr[j] = sum;
                }
            }
        }
    }

#if NET5_0_OR_GREATER
    private static unsafe void TileRows4AvxDoubleBwd(
        [ReadOnlyOperand] double* a, int lda, int aStep, [ReadOnlyOperand] double* b, int ldb,
        double* c, int ldc, int N, int K, bool accumulate)
    {
        double* a1 = a + lda, a2 = a1 + lda, a3 = a2 + lda;
        double* c1 = c + ldc, c2 = c1 + ldc, c3 = c2 + ldc;
        int j = 0;
        for (; j + 8 <= N; j += 8)
        {
            System.Runtime.Intrinsics.Vector256<double> x00, x01, x10, x11, x20, x21, x30, x31;
            if (accumulate)
            {
                x00 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(c + j);
                x01 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(c + j + 4);
                x10 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(c1 + j);
                x11 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(c1 + j + 4);
                x20 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(c2 + j);
                x21 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(c2 + j + 4);
                x30 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(c3 + j);
                x31 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(c3 + j + 4);
            }
            else
            {
                x00 = x01 = x10 = x11 = x20 = x21 = x30 = x31 = System.Runtime.Intrinsics.Vector256<double>.Zero;
            }
            double* bp = b + j;
            double* ap0 = a, ap1 = a1, ap2 = a2, ap3 = a3;
            for (int p = 0; p < K; p++, bp += ldb, ap0 += aStep, ap1 += aStep, ap2 += aStep, ap3 += aStep)
            {
                var b0 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(bp);
                var b1 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(bp + 4);
                var s = System.Runtime.Intrinsics.Vector256.Create(*ap0);
                x00 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(s, b0, x00);
                x01 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(s, b1, x01);
                s = System.Runtime.Intrinsics.Vector256.Create(*ap1);
                x10 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(s, b0, x10);
                x11 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(s, b1, x11);
                s = System.Runtime.Intrinsics.Vector256.Create(*ap2);
                x20 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(s, b0, x20);
                x21 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(s, b1, x21);
                s = System.Runtime.Intrinsics.Vector256.Create(*ap3);
                x30 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(s, b0, x30);
                x31 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(s, b1, x31);
            }
            System.Runtime.Intrinsics.X86.Avx.Store(c + j, x00);
            System.Runtime.Intrinsics.X86.Avx.Store(c + j + 4, x01);
            System.Runtime.Intrinsics.X86.Avx.Store(c1 + j, x10);
            System.Runtime.Intrinsics.X86.Avx.Store(c1 + j + 4, x11);
            System.Runtime.Intrinsics.X86.Avx.Store(c2 + j, x20);
            System.Runtime.Intrinsics.X86.Avx.Store(c2 + j + 4, x21);
            System.Runtime.Intrinsics.X86.Avx.Store(c3 + j, x30);
            System.Runtime.Intrinsics.X86.Avx.Store(c3 + j + 4, x31);
        }
        for (; j + 4 <= N; j += 4)
        {
            var x0 = accumulate ? System.Runtime.Intrinsics.X86.Avx.LoadVector256(c + j) : System.Runtime.Intrinsics.Vector256<double>.Zero;
            var x1 = accumulate ? System.Runtime.Intrinsics.X86.Avx.LoadVector256(c1 + j) : System.Runtime.Intrinsics.Vector256<double>.Zero;
            var x2 = accumulate ? System.Runtime.Intrinsics.X86.Avx.LoadVector256(c2 + j) : System.Runtime.Intrinsics.Vector256<double>.Zero;
            var x3 = accumulate ? System.Runtime.Intrinsics.X86.Avx.LoadVector256(c3 + j) : System.Runtime.Intrinsics.Vector256<double>.Zero;
            double* bp = b + j;
            double* ap0 = a, ap1 = a1, ap2 = a2, ap3 = a3;
            for (int p = 0; p < K; p++, bp += ldb, ap0 += aStep, ap1 += aStep, ap2 += aStep, ap3 += aStep)
            {
                var b0 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(bp);
                x0 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(System.Runtime.Intrinsics.Vector256.Create(*ap0), b0, x0);
                x1 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(System.Runtime.Intrinsics.Vector256.Create(*ap1), b0, x1);
                x2 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(System.Runtime.Intrinsics.Vector256.Create(*ap2), b0, x2);
                x3 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(System.Runtime.Intrinsics.Vector256.Create(*ap3), b0, x3);
            }
            System.Runtime.Intrinsics.X86.Avx.Store(c + j, x0);
            System.Runtime.Intrinsics.X86.Avx.Store(c1 + j, x1);
            System.Runtime.Intrinsics.X86.Avx.Store(c2 + j, x2);
            System.Runtime.Intrinsics.X86.Avx.Store(c3 + j, x3);
        }
        for (; j < N; j++)
        {
            double s0 = accumulate ? c[j] : 0.0, s1 = accumulate ? c1[j] : 0.0;
            double s2 = accumulate ? c2[j] : 0.0, s3 = accumulate ? c3[j] : 0.0;
            for (int p = 0; p < K; p++)
            {
                double bv = b[(long)p * ldb + j];
                long ap = (long)p * aStep;
                s0 += a[ap] * bv; s1 += a1[ap] * bv; s2 += a2[ap] * bv; s3 += a3[ap] * bv;
            }
            c[j] = s0; c1[j] = s1; c2[j] = s2; c3[j] = s3;
        }
    }

    private static unsafe void TileRows1AvxDoubleBwd(
        [ReadOnlyOperand] double* a, int aStep, [ReadOnlyOperand] double* b, int ldb,
        double* c, int N, int K, bool accumulate)
    {
        int j = 0;
        for (; j + 4 <= N; j += 4)
        {
            var x = accumulate ? System.Runtime.Intrinsics.X86.Avx.LoadVector256(c + j) : System.Runtime.Intrinsics.Vector256<double>.Zero;
            double* bp = b + j, ap = a;
            for (int p = 0; p < K; p++, bp += ldb, ap += aStep)
                x = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(
                    System.Runtime.Intrinsics.Vector256.Create(*ap),
                    System.Runtime.Intrinsics.X86.Avx.LoadVector256(bp), x);
            System.Runtime.Intrinsics.X86.Avx.Store(c + j, x);
        }
        for (; j < N; j++)
        {
            double sum = accumulate ? c[j] : 0.0;
            for (int p = 0; p < K; p++) sum += a[(long)p * aStep] * b[(long)p * ldb + j];
            c[j] = sum;
        }
    }
#endif

    private static unsafe void BackwardFloat(
        float[] dO, float[] q, float[] k, float[] v, float[] o, float[] lse,
        AttentionBiasReader<float>? bias,
        float[] dQ, float[] dK, float[] dV,
        int batchProduct, int Sq, int Sk, int headDim, int Dv,
        int blockSizeQ, int blockSizeKV, float scale, bool isCausal, int queryOffset,
        int[] prefixShape, int[] biasPrefixStrides, AttentionDropout dropout)
    {
        if (batchProduct == 0 || Sq == 0) return;
        int Br = Math.Min(blockSizeQ, Sq);
        int Bc = Math.Min(blockSizeKV, Sk);
        long work = (long)batchProduct * Sq * Sk * (2L * headDim + Dv);

        // Each batch/head owns disjoint output slices of dQ, dK, dV — zero locks, deterministic.
        CpuParallelSettings.ParallelForOrSerial(0, batchProduct, work, b =>
        {
            int qBase = b * Sq * headDim;
            int kBase = b * Sk * headDim;
            int vBase = b * Sk * Dv;
            int oBase = b * Sq * Dv;
            int lseBase = b * Sq;
            int biasBase = bias is not null ? BiasPrefixOffsetFor(b, prefixShape, biasPrefixStrides) : 0;

            var ws = CpuEngine.AttentionScratch.ForThread();
            float[] qs = ws.Get(0, Br * headDim);
            float[] kt = ws.Get(1, headDim * Bc);
            float[] sBlock = ws.Get(2, Br * Bc);
            float[] pBlock = ws.Get(3, Br * Bc);
            float[] dRow = ws.Get(4, Sq);
            float[] vt = ws.Get(5, Dv * Bc);
            float[] dOBlock = ws.Get(6, Br * Dv);

            for (int i = 0; i < Sq; i++)
                dRow[i] = float.IsNegativeInfinity(lse[lseBase + i])
                    ? 0f
                    : CpuEngine.Dot(dO, oBase + i * Dv, o, oBase + i * Dv, Dv);

            for (int qStart = 0; qStart < Sq; qStart += Br)
            {
                int qEnd = Math.Min(qStart + Br, Sq);
                int qLen = qEnd - qStart;
                bool deferScale = false;
                float absScale = Math.Abs(scale);
                if (absScale > 1f)
                {
                    float limit = float.MaxValue / absScale;
                    int qOff = qBase + qStart * headDim;
                    int qCount = qLen * headDim;
                    for (int idx = 0; idx < qCount; idx++)
                    {
                        float vq = Math.Abs(q[qOff + idx]);
                        if (vq > limit && !float.IsInfinity(vq)) { deferScale = true; break; }
                    }
                }
                if (deferScale)
                    Array.Copy(q, qBase + qStart * headDim, qs, 0, qLen * headDim);
                else
                    CpuEngine.ScaleCopy(q, qBase + qStart * headDim, qs, 0, qLen * headDim, scale);
                bool hasMaskedQRow = false;
                for (int ii = 0; ii < qLen; ii++)
                {
                    if (float.IsNegativeInfinity(lse[lseBase + qStart + ii])) { hasMaskedQRow = true; break; }
                }
                float[] dOSrc = dO;
                int dOSrcOff = oBase + qStart * Dv;
                if (hasMaskedQRow)
                {
                    for (int ii = 0; ii < qLen; ii++)
                    {
                        if (float.IsNegativeInfinity(lse[lseBase + qStart + ii]))
                            Array.Clear(dOBlock, ii * Dv, Dv);
                        else
                            Array.Copy(dO, oBase + (qStart + ii) * Dv, dOBlock, ii * Dv, Dv);
                    }
                    dOSrc = dOBlock;
                    dOSrcOff = 0;
                }
                bool dOHasNonFinite = false;
                int dOElems = qLen * Dv;
                for (int idx = 0; idx < dOElems; idx++)
                {
                    float dvVal = dOSrc[dOSrcOff + idx];
                    if (float.IsInfinity(dvVal) || float.IsNaN(dvVal)) { dOHasNonFinite = true; break; }
                }
                bool qTileHasNonFinite = false;
                int qTileElems = qLen * headDim;
                int qTileOff = qBase + qStart * headDim;
                for (int idx = 0; idx < qTileElems; idx++)
                {
                    float qVal = q[qTileOff + idx];
                    if (float.IsInfinity(qVal) || float.IsNaN(qVal)) { qTileHasNonFinite = true; break; }
                }

                for (int kStart = 0; kStart < Sk; kStart += Bc)
                {
                    int kEnd = Math.Min(kStart + Bc, Sk);
                    int kLen = kEnd - kStart;
                    if (isCausal && kStart > queryOffset + qEnd - 1) break;

                    // Recompute S = (Q * scale) @ K^T via register-blocked TileGemm.
                    CpuEngine.TransposeKeyBlock(k, kBase + kStart * headDim, headDim, kt, headDim, kLen, Bc);
                    CpuEngine.TileGemm(qs, 0, headDim, kt, 0, Bc, sBlock, 0, Bc, qLen, kLen, headDim, accumulate: false);
                    if (deferScale)
                    {
                        for (int ii = 0; ii < qLen; ii++)
                            CpuEngine.Scale(sBlock, ii * Bc, kLen, scale);
                    }

                    if (bias is not null)
                    {
                        for (int ii = 0; ii < qLen; ii++)
                        {
                            int sOff = ii * Bc;
                            int bRow = biasBase + (qStart + ii) * Sk + kStart;
                            for (int jj = 0; jj < kLen; jj++) sBlock[sOff + jj] += bias[bRow + jj];
                        }
                    }
                    if (isCausal && kEnd - 1 > queryOffset + qStart)
                    {
                        for (int ii = 0; ii < qLen; ii++)
                        {
                            int firstMasked = queryOffset + qStart + ii - kStart + 1;
                            if (firstMasked < 0) firstMasked = 0;
                            if (firstMasked < kLen)
                            {
                                int sOff = ii * Bc;
                                for (int jj = firstMasked; jj < kLen; jj++) sBlock[sOff + jj] = float.NegativeInfinity;
                            }
                        }
                    }

                    // P = exp(S - lse) with exact zero for masked (-inf) scores.
                    fixed (float* pS = sBlock, pP = pBlock)
                    {
                        for (int ii = 0; ii < qLen; ii++)
                        {
                            float lseV = lse[lseBase + qStart + ii];
                            float* sRowPtr = pS + ii * Bc;
                            float* pRowPtr = pP + ii * Bc;
                            if (float.IsNegativeInfinity(lseV))
                            {
                                new Span<float>(pRowPtr, kLen).Clear();
                                continue;
                            }
                            int jj = 0;
#if NET5_0_OR_GREATER
                            if (System.Runtime.Intrinsics.X86.Avx2.IsSupported && System.Runtime.Intrinsics.X86.Fma.IsSupported
                                && kLen >= 8)
                            {
                                var vLse = System.Runtime.Intrinsics.Vector256.Create(lseV);
                                var vNegInf = System.Runtime.Intrinsics.Vector256.Create(float.NegativeInfinity);
                                int bulkEnd = kLen - (kLen & 7);
                                for (; jj < bulkEnd; jj += 8)
                                {
                                    var s = System.Runtime.Intrinsics.X86.Avx.LoadVector256(sRowPtr + jj);
                                    var p = AiDotNet.Tensors.Engines.Simd.SimdKernels.FastExp256(
                                        System.Runtime.Intrinsics.X86.Avx.Subtract(s, vLse));
                                    var masked = System.Runtime.Intrinsics.X86.Avx.CompareEqual(s, vNegInf);
                                    System.Runtime.Intrinsics.X86.Avx.Store(pRowPtr + jj, System.Runtime.Intrinsics.X86.Avx.AndNot(masked, p));
                                }
                            }
#endif
                            for (; jj < kLen; jj++)
                                pRowPtr[jj] = (float)Math.Exp(sRowPtr[jj] - lseV);
                        }
                    }

                    if (!dropout.IsActive)
                    {
                        // dV += P^T @ dO  (skip p == 0 when dO has Inf/NaN so 0 * Inf never produces NaN)
                        if (dOHasNonFinite)
                        {
                            for (int jj = 0; jj < kLen; jj++)
                            {
                                int dvRow = vBase + (kStart + jj) * Dv;
                                for (int ii = 0; ii < qLen; ii++)
                                {
                                    float pij = pBlock[ii * Bc + jj];
                                    if (pij == 0f) continue;
                                    int doRow = dOSrcOff + ii * Dv;
                                    for (int d = 0; d < Dv; d++)
                                        dV[dvRow + d] += pij * dOSrc[doRow + d];
                                }
                            }
                        }
                        else
                        {
                            CpuEngine.TileGemm(pBlock, 0, 1, dOSrc, dOSrcOff, Dv,
                                dV, vBase + kStart * Dv, Dv, kLen, Dv, qLen, accumulate: true, aStep: Bc);
                        }

                        // dP = dO @ V^T  (reuses sBlock)
                        CpuEngine.TransposeKeyBlock(v, vBase + kStart * Dv, Dv, vt, Dv, kLen, Bc);
                        CpuEngine.TileGemm(dOSrc, dOSrcOff, Dv, vt, 0, Bc,
                            sBlock, 0, Bc, qLen, kLen, Dv, accumulate: false);

                        // dS = P * (dP - D) * scale, forcing exact 0 when P == 0 so masked Inf in V never produces NaN,
                        // and exact 0 on finite single-key rows where softmax Jacobian diag(p) - p*p^T == 0.
                        int w = System.Numerics.Vector<float>.Count;
                        var vScale = new System.Numerics.Vector<float>(scale);
                        var vZero = System.Numerics.Vector<float>.Zero;
                        for (int ii = 0; ii < qLen; ii++)
                        {
                            int sOff = ii * Bc;
                            if (float.IsNegativeInfinity(lse[lseBase + qStart + ii]))
                            {
                                Array.Clear(sBlock, sOff, kLen);
                                continue;
                            }
                            float dI = dRow[qStart + ii];
                            if ((Sk == 1 || (isCausal && queryOffset + qStart + ii == 0))
                                && !float.IsNaN(dI) && !float.IsInfinity(dI))
                            {
                                Array.Clear(sBlock, sOff, kLen);
                                continue;
                            }
                            var vD = new System.Numerics.Vector<float>(dI);
                            int jj = 0;
                            for (; jj <= kLen - w; jj += w)
                            {
                                var vp = new System.Numerics.Vector<float>(pBlock, sOff + jj);
                                var vdp = new System.Numerics.Vector<float>(sBlock, sOff + jj);
                                var vds = vp * (vdp - vD) * vScale;
                                System.Numerics.Vector.ConditionalSelect(
                                    System.Numerics.Vector.Equals(vp, vZero), vZero, vds).CopyTo(sBlock, sOff + jj);
                            }
                            for (; jj < kLen; jj++)
                            {
                                float p = pBlock[sOff + jj];
                                sBlock[sOff + jj] = p == 0f ? 0f : p * (sBlock[sOff + jj] - dI) * scale;
                            }
                        }

                        // dQ += dS @ K; dK += dS^T @ Q
                        // Skip zero dS terms when K or Q contains nonfinite entries so 0 * Inf does not yield NaN.
                        bool kTileHasNonFinite = false;
                        int kTileElems = kLen * headDim;
                        int kTileOff = kBase + kStart * headDim;
                        for (int idx = 0; idx < kTileElems; idx++)
                        {
                            float kVal = k[kTileOff + idx];
                            if (float.IsInfinity(kVal) || float.IsNaN(kVal)) { kTileHasNonFinite = true; break; }
                        }
                        if (kTileHasNonFinite)
                        {
                            for (int ii = 0; ii < qLen; ii++)
                            {
                                int sOff = ii * Bc;
                                int dqRow = qBase + (qStart + ii) * headDim;
                                for (int jj = 0; jj < kLen; jj++)
                                {
                                    float dS = sBlock[sOff + jj];
                                    if (dS == 0f) continue;
                                    int kRow = kBase + (kStart + jj) * headDim;
                                    for (int d = 0; d < headDim; d++) dQ[dqRow + d] += dS * k[kRow + d];
                                }
                            }
                        }
                        else
                        {
                            CpuEngine.TileGemm(sBlock, 0, Bc, k, kTileOff, headDim,
                                dQ, qTileOff, headDim, qLen, headDim, kLen, accumulate: true);
                        }
                        if (qTileHasNonFinite)
                        {
                            for (int ii = 0; ii < qLen; ii++)
                            {
                                int sOff = ii * Bc;
                                int qRow = qBase + (qStart + ii) * headDim;
                                for (int jj = 0; jj < kLen; jj++)
                                {
                                    float dS = sBlock[sOff + jj];
                                    if (dS == 0f) continue;
                                    int dkRow = kBase + (kStart + jj) * headDim;
                                    for (int d = 0; d < headDim; d++) dK[dkRow + d] += dS * q[qRow + d];
                                }
                            }
                        }
                        else
                        {
                            CpuEngine.TileGemm(sBlock, 0, 1, q, qTileOff, headDim,
                                dK, kTileOff, headDim, kLen, headDim, qLen, accumulate: true, aStep: Bc);
                        }
                        continue;
                    }

                    // Dropout backward path: preserves exact overflow-safe WideDropoutD / WideDropoutDS semantics.
                    fixed (float* pQ = q, pK = k, pV = v, pdO = dO, pdQ = dQ, pdK = dK, pdV = dV, pPBlock = pBlock)
                    {
                        for (int jj = 0; jj < kLen; jj++)
                        {
                            float* dvRowPtr = pdV + vBase + (kStart + jj) * Dv;
                            for (int ii = 0; ii < qLen; ii++)
                            {
                                float pij = pPBlock[ii * Bc + jj] * dropout.Factor(b, qStart + ii, kStart + jj);
                                if (pij == 0f) continue;
                                float* dORowPtr = pdO + oBase + (qStart + ii) * Dv;
                                FlashAttentionFloatSimd.AxpyAccumulate(dvRowPtr, dORowPtr, pij, Dv);
                            }
                        }

                        for (int ii = 0; ii < qLen; ii++)
                        {
                            float* dORowPtr = pdO + oBase + (qStart + ii) * Dv;
                            if (float.IsNegativeInfinity(lse[lseBase + qStart + ii])) continue;
                            float dI = dRow[qStart + ii];
                            float* dqRowPtr = pdQ + qBase + (qStart + ii) * headDim;
                            float* qRowPtr = pQ + qBase + (qStart + ii) * headDim;
                            double wideD = double.NaN;
                            for (int jj = 0; jj < kLen; jj++)
                            {
                                float p = pPBlock[ii * Bc + jj];
                                if (p == 0f) continue;
                                float* vRowPtr = pV + vBase + (kStart + jj) * Dv;
                                float pk = dropout.Keeps(b, qStart + ii, kStart + jj) ? p * (float)dropout.KeepScale : 0f;
                                float pkdP = pk > 0f ? pk * FlashAttentionFloatSimd.DotProduct(dORowPtr, vRowPtr, Dv) : 0f;
                                float dS = (pkdP - p * dI) * scale;
                                if (float.IsNaN(dS) || float.IsInfinity(dS))
                                {
                                    if (double.IsNaN(wideD))
                                        wideD = WideDropoutD(pQ + qBase + (qStart + ii) * headDim, pK + kBase, pV + vBase,
                                            dORowPtr, Sk, headDim, Dv, scale, bias, biasBase + (qStart + ii) * Sk,
                                            isCausal ? queryOffset + qStart + ii : int.MaxValue,
                                            lse[lseBase + qStart + ii], dropout, b, qStart + ii);
                                    dS = WideDropoutDS(dORowPtr, vRowPtr, Dv, p, pk, wideD, scale);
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
        }, deterministicSafe: true);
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

    // ── Double kernel (parallel over (batchProduct, queryBlock), AVX2/FMA register-blocked TileGemmDouble) ──

    private static void ScaleCopyDouble(double[] src, int sOff, double[] dst, int dOff, int n, double a)
    {
        int w = System.Numerics.Vector<double>.Count, i = 0;
        var va = new System.Numerics.Vector<double>(a);
        for (; i <= n - w; i += w) (new System.Numerics.Vector<double>(src, sOff + i) * va).CopyTo(dst, dOff + i);
        for (; i < n; i++) dst[dOff + i] = src[sOff + i] * a;
    }

    private static void ScaleDouble(double[] x, int off, int n, double a)
    {
        int w = System.Numerics.Vector<double>.Count, i = 0;
        var va = new System.Numerics.Vector<double>(a);
        for (; i <= n - w; i += w) (new System.Numerics.Vector<double>(x, off + i) * va).CopyTo(x, off + i);
        for (; i < n; i++) x[off + i] *= a;
    }

    private static void TransposeKeyBlockDouble(
        double[] src, int srcOff, int rowStride, double[] block, int depth, int cols, int stride)
    {
        for (int c = 0; c < cols; c++)
        {
            int sRow = srcOff + c * rowStride;
            for (int d = 0; d < depth; d++) block[d * stride + c] = src[sRow + d];
        }
    }

    private static unsafe void TileGemmDouble(
        [ReadOnlyOperand] double[] a, int aOff, int lda,
        [ReadOnlyOperand] double[] b, int bOff, int ldb,
        double[] c, int cOff, int ldc,
        int M, int N, int K, bool accumulate)
    {
        if (M <= 0 || N <= 0) return;
        fixed (double* pa0 = a, pb0 = b, pc0 = c)
        {
            double* pa = pa0 + aOff, pb = pb0 + bOff, pc = pc0 + cOff;
#if NET5_0_OR_GREATER
            if (System.Runtime.Intrinsics.X86.Fma.IsSupported)
            {
                int i = 0;
                for (; i + 4 <= M; i += 4)
                    TileRows4AvxDouble(pa + (long)i * lda, lda, pb, ldb, pc + (long)i * ldc, ldc, N, K, accumulate);
                for (; i < M; i++)
                    TileRows1AvxDouble(pa + (long)i * lda, pb, ldb, pc + (long)i * ldc, N, K, accumulate);
                return;
            }
#endif
            int w = System.Numerics.Vector<double>.Count;
            for (int i = 0; i < M; i++)
            {
                double* ar = pa + (long)i * lda, cr = pc + (long)i * ldc;
                int j = 0;
                for (; j + w <= N; j += w)
                {
                    var acc = accumulate ? Unsafe.Read<System.Numerics.Vector<double>>(cr + j)
                                         : System.Numerics.Vector<double>.Zero;
                    for (int p = 0; p < K; p++)
                        acc += new System.Numerics.Vector<double>(ar[p])
                               * Unsafe.Read<System.Numerics.Vector<double>>(pb + (long)p * ldb + j);
                    Unsafe.Write(cr + j, acc);
                }
                for (; j < N; j++)
                {
                    double sum = accumulate ? cr[j] : 0.0;
                    for (int p = 0; p < K; p++) sum += ar[p] * pb[(long)p * ldb + j];
                    cr[j] = sum;
                }
            }
        }
    }

#if NET5_0_OR_GREATER
    private static unsafe void TileRows4AvxDouble(
        [ReadOnlyOperand] double* a, int lda, [ReadOnlyOperand] double* b, int ldb,
        double* c, int ldc, int N, int K, bool accumulate)
    {
        double* a1 = a + lda, a2 = a1 + lda, a3 = a2 + lda;
        double* c1 = c + ldc, c2 = c1 + ldc, c3 = c2 + ldc;
        int j = 0;
        for (; j + 8 <= N; j += 8)
        {
            System.Runtime.Intrinsics.Vector256<double> x00, x01, x10, x11, x20, x21, x30, x31;
            if (accumulate)
            {
                x00 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(c + j);
                x01 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(c + j + 4);
                x10 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(c1 + j);
                x11 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(c1 + j + 4);
                x20 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(c2 + j);
                x21 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(c2 + j + 4);
                x30 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(c3 + j);
                x31 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(c3 + j + 4);
            }
            else
            {
                x00 = x01 = x10 = x11 = x20 = x21 = x30 = x31 = System.Runtime.Intrinsics.Vector256<double>.Zero;
            }
            double* bp = b + j;
            for (int p = 0; p < K; p++, bp += ldb)
            {
                var b0 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(bp);
                var b1 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(bp + 4);
                var s = System.Runtime.Intrinsics.Vector256.Create(a[p]);
                x00 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(s, b0, x00);
                x01 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(s, b1, x01);
                s = System.Runtime.Intrinsics.Vector256.Create(a1[p]);
                x10 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(s, b0, x10);
                x11 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(s, b1, x11);
                s = System.Runtime.Intrinsics.Vector256.Create(a2[p]);
                x20 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(s, b0, x20);
                x21 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(s, b1, x21);
                s = System.Runtime.Intrinsics.Vector256.Create(a3[p]);
                x30 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(s, b0, x30);
                x31 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(s, b1, x31);
            }
            System.Runtime.Intrinsics.X86.Avx.Store(c + j, x00);
            System.Runtime.Intrinsics.X86.Avx.Store(c + j + 4, x01);
            System.Runtime.Intrinsics.X86.Avx.Store(c1 + j, x10);
            System.Runtime.Intrinsics.X86.Avx.Store(c1 + j + 4, x11);
            System.Runtime.Intrinsics.X86.Avx.Store(c2 + j, x20);
            System.Runtime.Intrinsics.X86.Avx.Store(c2 + j + 4, x21);
            System.Runtime.Intrinsics.X86.Avx.Store(c3 + j, x30);
            System.Runtime.Intrinsics.X86.Avx.Store(c3 + j + 4, x31);
        }
        for (; j + 4 <= N; j += 4)
        {
            var x0 = accumulate ? System.Runtime.Intrinsics.X86.Avx.LoadVector256(c + j) : System.Runtime.Intrinsics.Vector256<double>.Zero;
            var x1 = accumulate ? System.Runtime.Intrinsics.X86.Avx.LoadVector256(c1 + j) : System.Runtime.Intrinsics.Vector256<double>.Zero;
            var x2 = accumulate ? System.Runtime.Intrinsics.X86.Avx.LoadVector256(c2 + j) : System.Runtime.Intrinsics.Vector256<double>.Zero;
            var x3 = accumulate ? System.Runtime.Intrinsics.X86.Avx.LoadVector256(c3 + j) : System.Runtime.Intrinsics.Vector256<double>.Zero;
            double* bp = b + j;
            for (int p = 0; p < K; p++, bp += ldb)
            {
                var b0 = System.Runtime.Intrinsics.X86.Avx.LoadVector256(bp);
                x0 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(System.Runtime.Intrinsics.Vector256.Create(a[p]), b0, x0);
                x1 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(System.Runtime.Intrinsics.Vector256.Create(a1[p]), b0, x1);
                x2 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(System.Runtime.Intrinsics.Vector256.Create(a2[p]), b0, x2);
                x3 = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(System.Runtime.Intrinsics.Vector256.Create(a3[p]), b0, x3);
            }
            System.Runtime.Intrinsics.X86.Avx.Store(c + j, x0);
            System.Runtime.Intrinsics.X86.Avx.Store(c1 + j, x1);
            System.Runtime.Intrinsics.X86.Avx.Store(c2 + j, x2);
            System.Runtime.Intrinsics.X86.Avx.Store(c3 + j, x3);
        }
        for (; j < N; j++)
        {
            double s0 = accumulate ? c[j] : 0.0, s1 = accumulate ? c1[j] : 0.0;
            double s2 = accumulate ? c2[j] : 0.0, s3 = accumulate ? c3[j] : 0.0;
            for (int p = 0; p < K; p++)
            {
                double bv = b[(long)p * ldb + j];
                s0 += a[p] * bv; s1 += a1[p] * bv; s2 += a2[p] * bv; s3 += a3[p] * bv;
            }
            c[j] = s0; c1[j] = s1; c2[j] = s2; c3[j] = s3;
        }
    }

    private static unsafe void TileRows1AvxDouble(
        [ReadOnlyOperand] double* a, [ReadOnlyOperand] double* b, int ldb,
        double* c, int N, int K, bool accumulate)
    {
        int j = 0;
        for (; j + 4 <= N; j += 4)
        {
            var x = accumulate ? System.Runtime.Intrinsics.X86.Avx.LoadVector256(c + j) : System.Runtime.Intrinsics.Vector256<double>.Zero;
            double* bp = b + j;
            for (int p = 0; p < K; p++, bp += ldb)
                x = System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(
                    System.Runtime.Intrinsics.Vector256.Create(a[p]),
                    System.Runtime.Intrinsics.X86.Avx.LoadVector256(bp), x);
            System.Runtime.Intrinsics.X86.Avx.Store(c + j, x);
        }
        for (; j < N; j++)
        {
            double sum = accumulate ? c[j] : 0.0;
            for (int p = 0; p < K; p++) sum += a[p] * b[(long)p * ldb + j];
            c[j] = sum;
        }
    }
#endif

    private static void ForwardDouble(
        StridedOperand<double> q, StridedOperand<double> k, StridedOperand<double> v, AttentionBiasReader<double>? bias,
        double[] o, double[] lse,
        int batchProduct, int Sq, int Sk, int headDim, int Dv,
        int blockSizeQ, int blockSizeKV, double scale, bool isCausal, int queryOffset,
        int[] prefixShape, int[] biasPrefixStrides, AttentionDropout dropout)
    {
        if (batchProduct == 0 || Sq == 0) return;
        int Br = Math.Min(blockSizeQ, Sq);
        int Bc = Math.Min(blockSizeKV, Sk);
        int queryBlocks = (Sq + Br - 1) / Br;
        int tasks = batchProduct * queryBlocks;
        long work = (long)batchProduct * Sq * Sk * (headDim + Dv);
        double safeMagnitude = dropout.IsActive
            ? double.MaxValue / (2.0 * Math.Max(1, Sk)) / dropout.KeepScale
            : double.MaxValue / (2.0 * Math.Max(1, Sk));

        CpuParallelSettings.ParallelForOrSerial(0, tasks, work, unit =>
        {
            int b = unit / queryBlocks;
            int qStart = (unit % queryBlocks) * Br;
            int qEnd = Math.Min(qStart + Br, Sq);
            int qLen = qEnd - qStart;

            int qBase = q.BatchBase(b);
            int kBase = k.BatchBase(b);
            int vBase = v.BatchBase(b);
            int oBase = b * Sq * Dv;
            int lseBase = b * Sq;
            int biasBase = bias is not null ? BiasPrefixOffsetFor(b, prefixShape, biasPrefixStrides) : 0;

            var ws = DoubleAttentionScratch.ForThread();
            double[] qs = ws.Get(0, Br * headDim);
            double[] kt = ws.Get(1, headDim * Bc);
            double[] sc = ws.Get(2, Br * Bc);
            double[] acc = ws.Get(3, Br * Dv);
            double[] mRow = ws.Get(4, Br);
            double[] lRow = ws.Get(5, Br);

            bool deferScale = false;
            double absScale = Math.Abs(scale);
            if (absScale > 1.0)
            {
                double limit = double.MaxValue / absScale;
                for (int r = 0; r < qLen && !deferScale; r++)
                {
                    int qRow = qBase + (qStart + r) * q.RowStride;
                    for (int d = 0; d < headDim; d++)
                    {
                        double vq = Math.Abs(q.Data[qRow + d]);
                        if (vq > limit && !double.IsInfinity(vq)) { deferScale = true; break; }
                    }
                }
            }
            for (int r = 0; r < qLen; r++)
            {
                if (deferScale)
                    Array.Copy(q.Data, qBase + (qStart + r) * q.RowStride, qs, r * headDim, headDim);
                else
                    ScaleCopyDouble(q.Data, qBase + (qStart + r) * q.RowStride, qs, r * headDim, headDim, scale);
                mRow[r] = double.NegativeInfinity;
                lRow[r] = 0.0;
            }
            Array.Clear(acc, 0, qLen * Dv);

            bool needsWide = Sk > 0 && HasExtremeOrSubnormalDouble(v.Data, vBase, Sk, Dv, v.RowStride, safeMagnitude);
            ScaledNumerator[]? wide = needsWide ? new ScaledNumerator[qLen * Dv] : null;
            double[]? vContigTile = (needsWide && v.RowStride != Dv) ? new double[Bc * Dv] : null;

            for (int kStart = 0; kStart < Sk; kStart += Bc)
            {
                int kEnd = Math.Min(kStart + Bc, Sk);
                int kLen = kEnd - kStart;
                if (isCausal && kStart > queryOffset + qEnd - 1) break;

                TransposeKeyBlockDouble(k.Data, kBase + kStart * k.RowStride, k.RowStride, kt, headDim, kLen, Bc);
                TileGemmDouble(qs, 0, headDim, kt, 0, Bc, sc, 0, Bc, qLen, kLen, headDim, accumulate: false);
                if (deferScale)
                {
                    for (int r = 0; r < qLen; r++)
                        ScaleDouble(sc, r * Bc, kLen, scale);
                }

                if (bias is not null)
                {
                    for (int r = 0; r < qLen; r++)
                    {
                        int sOff = r * Bc;
                        int bRow = biasBase + (qStart + r) * Sk + kStart;
                        for (int c = 0; c < kLen; c++) sc[sOff + c] += bias[bRow + c];
                    }
                }

                if (isCausal && kEnd - 1 > queryOffset + qStart)
                {
                    for (int r = 0; r < qLen; r++)
                    {
                        int firstMasked = queryOffset + qStart + r - kStart + 1;
                        if (firstMasked < 0) firstMasked = 0;
                        if (firstMasked < kLen)
                        {
                            int sOff = r * Bc;
                            for (int c = firstMasked; c < kLen; c++) sc[sOff + c] = double.NegativeInfinity;
                        }
                    }
                }

                ReadOnlySpan<double> vTileSpan = default;
                if (wide is not null)
                {
                    if (vContigTile is not null)
                    {
                        for (int jj = 0; jj < kLen; jj++)
                            Array.Copy(v.Data, vBase + (kStart + jj) * v.RowStride, vContigTile, jj * Dv, Dv);
                        vTileSpan = vContigTile.AsSpan(0, kLen * Dv);
                    }
                    else
                    {
                        vTileSpan = v.Data.AsSpan(vBase + kStart * Dv, kLen * Dv);
                    }
                }

                bool anyActive = false;
                for (int r = 0; r < qLen; r++)
                {
                    int sOff = r * Bc;
                    double rowMax = double.NegativeInfinity;
                    for (int c = 0; c < kLen; c++)
                        if (sc[sOff + c] > rowMax) rowMax = sc[sOff + c];
                    if (double.IsNegativeInfinity(rowMax))
                    {
                        Array.Clear(sc, sOff, kLen);
                        continue;
                    }
                    anyActive = true;
                    double mPrev = mRow[r];
                    double mNew = Math.Max(mPrev, rowMax);
                    double alpha = double.IsNegativeInfinity(mPrev) ? 0.0 : Math.Exp(mPrev - mNew);
                    double lNew = alpha * lRow[r];
                    for (int c = 0; c < kLen; c++)
                    {
                        double p = Math.Exp(sc[sOff + c] - mNew);
                        sc[sOff + c] = p;
                        lNew += p;
                    }
                    if (dropout.IsActive)
                    {
                        if (wide is null)
                            DropAndScaleWeights(sc.AsSpan(sOff, kLen), dropout, b, qStart + r, kStart);
                        else
                            DropWeights(sc.AsSpan(sOff, kLen), dropout, b, qStart + r, kStart);
                    }
                    mRow[r] = mNew;
                    lRow[r] = lNew;
                    if (wide is not null)
                    {
                        AccumulateScaled<double>(sc.AsSpan(sOff, kLen), vTileSpan, wide.AsSpan(r * Dv, Dv), alpha);
                        continue;
                    }
                    if (alpha != 1.0) ScaleDouble(acc, r * Dv, Dv, alpha);
                }

                if (wide is null && anyActive)
                {
                    TileGemmDouble(sc, 0, Bc, v.Data, vBase + kStart * v.RowStride, v.RowStride,
                        acc, 0, Dv, qLen, Dv, kLen, accumulate: true);
                }
            }

            double keepScale = dropout.KeepScaleOrOne;
            for (int r = 0; r < qLen; r++)
            {
                int oRow = oBase + (qStart + r) * Dv;
                double sum = lRow[r];
                if (wide is not null)
                {
                    for (int d = 0; d < Dv; d++)
                        o[oRow + d] = wide[r * Dv + d].Mean(sum, keepScale);
                }
                else if (sum <= 0.0)
                {
                    Array.Clear(o, oRow, Dv);
                }
                else
                {
                    ScaleCopyDouble(acc, r * Dv, o, oRow, Dv, 1.0 / sum);
                }
                lse[lseBase + qStart + r] = mRow[r] + Math.Log(sum == 0.0 ? 1e-300 : sum);
            }
        }, deterministicSafe: true);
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
        if (batchProduct == 0 || Sq == 0) return;
        int Br = Math.Min(blockSizeQ, Sq);
        int Bc = Math.Min(blockSizeKV, Sk);
        long work = (long)batchProduct * Sq * Sk * (2L * headDim + Dv);

        CpuParallelSettings.ParallelForOrSerial(0, batchProduct, work, b =>
        {
            int qBase = b * Sq * headDim;
            int kBase = b * Sk * headDim;
            int vBase = b * Sk * Dv;
            int oBase = b * Sq * Dv;
            int lseBase = b * Sq;
            int biasBase = bias is not null ? BiasPrefixOffsetFor(b, prefixShape, biasPrefixStrides) : 0;

            var ws = DoubleBackwardScratch.ForThread();
            double[] qs = ws.Get(0, Br * headDim);
            double[] kt = ws.Get(1, headDim * Bc);
            double[] sBlock = ws.Get(2, Br * Bc);
            double[] pBlock = ws.Get(3, Br * Bc);
            double[] dRow = ws.Get(4, Sq);
            double[] vt = ws.Get(5, Dv * Bc);
            double[] dOBlock = ws.Get(6, Br * Dv);

            for (int i = 0; i < Sq; i++)
            {
                if (double.IsNegativeInfinity(lse[lseBase + i])) { dRow[i] = 0.0; continue; }
                int oRow = oBase + i * Dv;
                double acc = 0.0;
                for (int d = 0; d < Dv; d++) acc += dO[oRow + d] * o[oRow + d];
                dRow[i] = acc;
            }

            for (int qStart = 0; qStart < Sq; qStart += Br)
            {
                int qEnd = Math.Min(qStart + Br, Sq);
                int qLen = qEnd - qStart;
                bool deferScale = false;
                double absScale = Math.Abs(scale);
                if (absScale > 1.0)
                {
                    double limit = double.MaxValue / absScale;
                    int qOff = qBase + qStart * headDim;
                    int qCount = qLen * headDim;
                    for (int idx = 0; idx < qCount; idx++)
                    {
                        double vq = Math.Abs(q[qOff + idx]);
                        if (vq > limit && !double.IsInfinity(vq)) { deferScale = true; break; }
                    }
                }
                if (deferScale)
                    Array.Copy(q, qBase + qStart * headDim, qs, 0, qLen * headDim);
                else
                    ScaleCopyDoubleBwd(q, qBase + qStart * headDim, qs, 0, qLen * headDim, scale);
                bool hasMaskedQRow = false;
                for (int ii = 0; ii < qLen; ii++)
                {
                    if (double.IsNegativeInfinity(lse[lseBase + qStart + ii])) { hasMaskedQRow = true; break; }
                }
                double[] dOSrc = dO;
                int dOSrcOff = oBase + qStart * Dv;
                if (hasMaskedQRow)
                {
                    for (int ii = 0; ii < qLen; ii++)
                    {
                        if (double.IsNegativeInfinity(lse[lseBase + qStart + ii]))
                            Array.Clear(dOBlock, ii * Dv, Dv);
                        else
                            Array.Copy(dO, oBase + (qStart + ii) * Dv, dOBlock, ii * Dv, Dv);
                    }
                    dOSrc = dOBlock;
                    dOSrcOff = 0;
                }
                bool dOHasNonFinite = false;
                int dOElems = qLen * Dv;
                for (int idx = 0; idx < dOElems; idx++)
                {
                    double dvVal = dOSrc[dOSrcOff + idx];
                    if (double.IsInfinity(dvVal) || double.IsNaN(dvVal)) { dOHasNonFinite = true; break; }
                }
                bool qTileHasNonFinite = false;
                int qTileElems = qLen * headDim;
                int qTileOff = qBase + qStart * headDim;
                for (int idx = 0; idx < qTileElems; idx++)
                {
                    double qVal = q[qTileOff + idx];
                    if (double.IsInfinity(qVal) || double.IsNaN(qVal)) { qTileHasNonFinite = true; break; }
                }

                for (int kStart = 0; kStart < Sk; kStart += Bc)
                {
                    int kEnd = Math.Min(kStart + Bc, Sk);
                    int kLen = kEnd - kStart;
                    if (isCausal && kStart > queryOffset + qEnd - 1) break;

                    TransposeBlockDoubleBwd(k, kBase + kStart * headDim, headDim, kt, headDim, kLen, Bc);
                    TileGemmDoubleBwd(qs, 0, headDim, kt, 0, Bc, sBlock, 0, Bc, qLen, kLen, headDim, accumulate: false);
                    if (deferScale)
                    {
                        for (int ii = 0; ii < qLen; ii++)
                            ScaleDouble(sBlock, ii * Bc, kLen, scale);
                    }

                    if (bias is not null)
                    {
                        for (int ii = 0; ii < qLen; ii++)
                        {
                            int sOff = ii * Bc;
                            int bRow = biasBase + (qStart + ii) * Sk + kStart;
                            for (int jj = 0; jj < kLen; jj++) sBlock[sOff + jj] += bias[bRow + jj];
                        }
                    }
                    if (isCausal && kEnd - 1 > queryOffset + qStart)
                    {
                        for (int ii = 0; ii < qLen; ii++)
                        {
                            int firstMasked = queryOffset + qStart + ii - kStart + 1;
                            if (firstMasked < 0) firstMasked = 0;
                            if (firstMasked < kLen)
                            {
                                int sOff = ii * Bc;
                                for (int jj = firstMasked; jj < kLen; jj++) sBlock[sOff + jj] = double.NegativeInfinity;
                            }
                        }
                    }

                    for (int ii = 0; ii < qLen; ii++)
                    {
                        double lseV = lse[lseBase + qStart + ii];
                        int sOff = ii * Bc;
                        if (double.IsNegativeInfinity(lseV))
                        {
                            Array.Clear(pBlock, sOff, kLen);
                            continue;
                        }
                        for (int jj = 0; jj < kLen; jj++)
                            pBlock[sOff + jj] = Math.Exp(sBlock[sOff + jj] - lseV);
                    }

                    if (!dropout.IsActive)
                    {
                        if (dOHasNonFinite)
                        {
                            for (int jj = 0; jj < kLen; jj++)
                            {
                                int dvRow = vBase + (kStart + jj) * Dv;
                                for (int ii = 0; ii < qLen; ii++)
                                {
                                    double pij = pBlock[ii * Bc + jj];
                                    if (pij == 0.0) continue;
                                    int doRow = dOSrcOff + ii * Dv;
                                    for (int d = 0; d < Dv; d++)
                                        dV[dvRow + d] += pij * dOSrc[doRow + d];
                                }
                            }
                        }
                        else
                        {
                            TileGemmDoubleBwd(pBlock, 0, 1, dOSrc, dOSrcOff, Dv,
                                dV, vBase + kStart * Dv, Dv, kLen, Dv, qLen, accumulate: true, aStep: Bc);
                        }

                        TransposeBlockDoubleBwd(v, vBase + kStart * Dv, Dv, vt, Dv, kLen, Bc);
                        TileGemmDoubleBwd(dOSrc, dOSrcOff, Dv, vt, 0, Bc,
                            sBlock, 0, Bc, qLen, kLen, Dv, accumulate: false);

                        for (int ii = 0; ii < qLen; ii++)
                        {
                            int sOff = ii * Bc;
                            if (double.IsNegativeInfinity(lse[lseBase + qStart + ii]))
                            {
                                Array.Clear(sBlock, sOff, kLen);
                                continue;
                            }
                            double dI = dRow[qStart + ii];
                            if ((Sk == 1 || (isCausal && queryOffset + qStart + ii == 0))
                                && !double.IsNaN(dI) && !double.IsInfinity(dI))
                            {
                                Array.Clear(sBlock, sOff, kLen);
                                continue;
                            }
                            for (int jj = 0; jj < kLen; jj++)
                            {
                                double p = pBlock[sOff + jj];
                                sBlock[sOff + jj] = p == 0.0 ? 0.0 : p * (sBlock[sOff + jj] - dI) * scale;
                            }
                        }

                        bool kTileHasNonFinite = false;
                        int kTileElems = kLen * headDim;
                        int kTileOff = kBase + kStart * headDim;
                        for (int idx = 0; idx < kTileElems; idx++)
                        {
                            double kVal = k[kTileOff + idx];
                            if (double.IsInfinity(kVal) || double.IsNaN(kVal)) { kTileHasNonFinite = true; break; }
                        }
                        if (kTileHasNonFinite)
                        {
                            for (int ii = 0; ii < qLen; ii++)
                            {
                                int sOff = ii * Bc;
                                int dqRow = qBase + (qStart + ii) * headDim;
                                for (int jj = 0; jj < kLen; jj++)
                                {
                                    double dS = sBlock[sOff + jj];
                                    if (dS == 0.0) continue;
                                    int kRow = kBase + (kStart + jj) * headDim;
                                    for (int d = 0; d < headDim; d++) dQ[dqRow + d] += dS * k[kRow + d];
                                }
                            }
                        }
                        else
                        {
                            TileGemmDoubleBwd(sBlock, 0, Bc, k, kTileOff, headDim,
                                dQ, qTileOff, headDim, qLen, headDim, kLen, accumulate: true);
                        }
                        if (qTileHasNonFinite)
                        {
                            for (int ii = 0; ii < qLen; ii++)
                            {
                                int sOff = ii * Bc;
                                int qRow = qBase + (qStart + ii) * headDim;
                                for (int jj = 0; jj < kLen; jj++)
                                {
                                    double dS = sBlock[sOff + jj];
                                    if (dS == 0.0) continue;
                                    int dkRow = kBase + (kStart + jj) * headDim;
                                    for (int d = 0; d < headDim; d++) dK[dkRow + d] += dS * q[qRow + d];
                                }
                            }
                        }
                        else
                        {
                            TileGemmDoubleBwd(sBlock, 0, 1, q, qTileOff, headDim,
                                dK, kTileOff, headDim, kLen, headDim, qLen, accumulate: true, aStep: Bc);
                        }
                        continue;
                    }

                    for (int jj = 0; jj < kLen; jj++)
                    {
                        int vRow = vBase + (kStart + jj) * Dv;
                        for (int d = 0; d < Dv; d++)
                        {
                            double acc = 0.0;
                            for (int ii = 0; ii < qLen; ii++)
                            {
                                double probability = pBlock[ii * Bc + jj] * dropout.FactorDouble(b, qStart + ii, kStart + jj);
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
                        double dI = dRow[qStart + ii];
                        for (int jj = 0; jj < kLen; jj++)
                        {
                            int vRow = vBase + (kStart + jj) * Dv;
                            double p = pBlock[ii * Bc + jj];
                            if (p == 0.0) continue;
                            bool kept = dropout.Keeps(b, qStart + ii, kStart + jj);
                            double dP = 0.0;
                            if (kept)
                                for (int d = 0; d < Dv; d++) dP += dO[dORow + d] * v[vRow + d];
                            double dS = DropoutDS(dropout, kept, p, dP, dI, scale);
                            if (double.IsNaN(dS) || double.IsInfinity(dS))
                                dS = ScaledDropoutDS(dropout, kept, p, dO, dORow, v, vRow, o, Dv, scale);
                            if (dS == 0.0) continue;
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
        }, deterministicSafe: true);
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
