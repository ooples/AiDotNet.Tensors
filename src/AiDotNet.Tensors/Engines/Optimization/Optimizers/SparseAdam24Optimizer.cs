using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Optimization.Optimizers;

/// <summary>
/// SparseAdam on NVIDIA 2:4 structured sparsity.
///
/// In 2:4 sparse format, every 4-element block has exactly 2 zeros at known
/// positions, encoded as a 4-bit nibble per block: bits 0-1 select the first
/// non-zero index, bits 2-3 select the second. The dense gradient buffer of
/// length <c>N</c> is therefore equivalently represented by:
///   * <c>values</c>      — packed array of length <c>N/2</c> with the two non-zero values per block
///   * <c>indices_nibble</c> — array of length <c>N/4</c> with one 4-bit nibble per block
///
/// SparseAdam-2:4 only touches the 2 of 4 positions per block that the sparsity
/// pattern marks live, mirroring the savings of NVIDIA's <c>cuSPARSELt</c> 2:4
/// matmul. Compared to dense Adam, this halves both the FLOPs and the moment-buffer
/// reads/writes; compared to <see cref="SparseAdamOptimizer"/> (which scans for
/// zeros at runtime) the structured 2:4 layout is branch-free and CUDA-Graph safe.
///
/// This is the implementation of the issue #224 bullet:
/// <i>"SparseAdam on sub-byte sparsity: when gradients come out of a 2:4 structured
/// path, SparseAdam update touches only the live channels in the packed
/// representation. Unique."</i>
/// </summary>
[CudaGraphSafe(Note = "sparsity pattern is metadata, not a runtime tensor decision")]
public sealed class SparseAdam24Optimizer : OptimizerBase
{
    private static readonly Dictionary<string, double> _defaults = new Dictionary<string, double>
    {
        ["lr"] = 1e-3, ["beta1"] = 0.9, ["beta2"] = 0.999, ["eps"] = 1e-8,
    };
    private static readonly string[] _stateNames = new[] { "step", "exp_avg", "exp_avg_sq" };
    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, double> Defaults => _defaults;
    /// <inheritdoc />
    protected override IReadOnlyList<string> StateNames => _stateNames;

    private readonly Dictionary<(int gi, int pi), byte[]> _patterns = new();

    /// <summary>
    /// Add a 2:4-sparse parameter. <paramref name="parameter"/> length must be a
    /// multiple of 4. <paramref name="gradient"/> follows the same dense layout but
    /// only the two positions per block selected by <paramref name="patternNibbles"/>
    /// are read/updated. <paramref name="patternNibbles"/> packs two 2-bit indices per
    /// nibble, two nibbles per byte → length = <c>parameter.Length / 8</c>.
    /// </summary>
    public ParamGroup AddSparse24Parameter(
        float[] parameter, float[] gradient, byte[] patternNibbles,
        IDictionary<string, double>? overrides = null)
    {
        if (parameter == null) throw new ArgumentNullException(nameof(parameter));
        if (gradient == null) throw new ArgumentNullException(nameof(gradient));
        if (patternNibbles == null) throw new ArgumentNullException(nameof(patternNibbles));
        var patternCopy = ValidatedPattern(parameter.Length, patternNibbles);

        var grp = AddParamGroup(overrides);
        grp.AddParameter(parameter, gradient);
        _patterns[(ParamGroups.Count - 1, grp.Parameters.Count - 1)] = patternCopy;
        return grp;
    }

    /// <summary>
    /// Add a 2:4-sparse parameter tensor, updated in place; its gradient comes from
    /// <see cref="OptimizerBase.Step(IReadOnlyDictionary{Tensor{float}, Tensor{float}})"/> (see
    /// <see cref="ParamGroup.AddParameter(Tensor{float})"/>). Same layout rules as the array overload.
    /// </summary>
    public ParamGroup AddSparse24Parameter(
        Tensor<float> parameter, byte[] patternNibbles, IDictionary<string, double>? overrides = null)
    {
        if (parameter == null) throw new ArgumentNullException(nameof(parameter));
        if (patternNibbles == null) throw new ArgumentNullException(nameof(patternNibbles));
        var patternCopy = ValidatedPattern(parameter.Length, patternNibbles);

        var grp = AddParamGroup(overrides);
        grp.AddParameter(parameter);
        _patterns[(ParamGroups.Count - 1, grp.Parameters.Count - 1)] = patternCopy;
        return grp;
    }

    private static byte[] ValidatedPattern(int length, byte[] patternNibbles)
    {
        if (length == 0)
            throw new ArgumentException("parameter must not be empty.", "parameter");
        if (length % 4 != 0)
            throw new ArgumentException("2:4 sparsity requires parameter length to be a multiple of 4.");
        int blocks = length / 4;
        int expectedPatternBytes = (blocks + 1) / 2;
        if (patternNibbles.Length != expectedPatternBytes)
            throw new ArgumentException(
                $"patternNibbles length {patternNibbles.Length} != expected {expectedPatternBytes}.");

        // Validate every block's nibble: the two 2-bit indices must be distinct (2:4 sparsity
        // demands TWO live positions per block of four). A repeated index would silently degrade
        // to 1:4 sparsity.
        for (int blk = 0; blk < blocks; blk++)
        {
            byte b = patternNibbles[blk >> 1];
            byte nib = (blk & 1) == 0 ? (byte)(b & 0x0F) : (byte)((b >> 4) & 0x0F);
            int idx0 = nib & 0x3;
            int idx1 = (nib >> 2) & 0x3;
            if (idx0 == idx1)
                throw new ArgumentException(
                    $"block {blk}: nibble 0x{nib:X1} encodes a repeated live index ({idx0}); " +
                    "2:4 sparsity requires two distinct positions per block.",
                    nameof(patternNibbles));
        }

        // Defensive copy — the caller may reuse / mutate their pattern buffer; the optimizer
        // assumes the pattern is immutable for the lifetime of the parameter.
        var patternCopy = new byte[patternNibbles.Length];
        Array.Copy(patternNibbles, patternCopy, patternNibbles.Length);

        return patternCopy;
    }

    /// <inheritdoc />
    public override void Step()
    {
        BeginStep();
        try
        {
        for (int gi = 0; gi < ParamGroups.Count; gi++)
        {
            var g = ParamGroups[gi];
            float lr  = (float)g.LearningRate;
            float b1  = (float)g.GetOption("beta1", 0.9);
            float b2  = (float)g.GetOption("beta2", 0.999);
            float eps = (float)g.GetOption("eps", 1e-8);

            for (int pi = 0; pi < g.Parameters.Count; pi++)
            {
                if (!_patterns.TryGetValue((gi, pi), out var pattern))
                    throw new InvalidOperationException(
                        $"param[{gi},{pi}] was not added via AddSparse24Parameter.");

                if (!ShouldStep(gi, pi) || StepOnDevice(gi, pi)) continue;
                float[] p = HostParameter(gi, pi);
                var grad = DenseGradient(gi, pi, p);
                var slot = GetOrCreateState(gi, pi, p.Length);
                int step = (slot["step"].IntValue ?? 0) + 1;
                slot["step"].IntValue = step;
                var m = slot["exp_avg"].Tensor!;
                var v = slot["exp_avg_sq"].Tensor!;

                float bc1 = 1f - MathF.Pow(b1, step);
                float bc2 = 1f - MathF.Pow(b2, step);
                float lrAdj = lr / bc1;
                float bc2Inv = 1f / bc2;
                float oneMinusB1 = 1f - b1;
                float oneMinusB2 = 1f - b2;
                float[] gradArray = grad.Array;
                int gradOffset = grad.Offset;

                int blocks = p.Length / 4;
                ForEachChunk(blocks, (start, count) =>
                {
                    int end = start + count;
                    int blk = start;
                    // Align to even block index so paired blocks share a single pattern-byte load.
                    if ((blk & 1) != 0 && blk < end)
                    {
                        byte nib = (byte)((pattern[blk >> 1] >> 4) & 0x0F);
                        int blockBase = blk << 2;
                        UpdateOne(blockBase + (nib & 0x3), gradArray, gradOffset, m, v, p, b1, oneMinusB1, b2, oneMinusB2, eps, lrAdj, bc2Inv);
                        UpdateOne(blockBase + ((nib >> 2) & 0x3), gradArray, gradOffset, m, v, p, b1, oneMinusB1, b2, oneMinusB2, eps, lrAdj, bc2Inv);
                        blk++;
                    }
                    int pairEnd = end - 1;
                    for (; blk < pairEnd; blk += 2)
                    {
                        byte b = pattern[blk >> 1];
                        int b0 = blk << 2;
                        UpdateOne(b0 + (b & 0x3), gradArray, gradOffset, m, v, p, b1, oneMinusB1, b2, oneMinusB2, eps, lrAdj, bc2Inv);
                        UpdateOne(b0 + ((b >> 2) & 0x3), gradArray, gradOffset, m, v, p, b1, oneMinusB1, b2, oneMinusB2, eps, lrAdj, bc2Inv);
                        int b1Base = b0 + 4;
                        UpdateOne(b1Base + ((b >> 4) & 0x3), gradArray, gradOffset, m, v, p, b1, oneMinusB1, b2, oneMinusB2, eps, lrAdj, bc2Inv);
                        UpdateOne(b1Base + ((b >> 6) & 0x3), gradArray, gradOffset, m, v, p, b1, oneMinusB1, b2, oneMinusB2, eps, lrAdj, bc2Inv);
                    }
                    if (blk < end)
                    {
                        byte nib = (byte)(pattern[blk >> 1] & 0x0F);
                        int blockBase = blk << 2;
                        UpdateOne(blockBase + (nib & 0x3), gradArray, gradOffset, m, v, p, b1, oneMinusB1, b2, oneMinusB2, eps, lrAdj, bc2Inv);
                        UpdateOne(blockBase + ((nib >> 2) & 0x3), gradArray, gradOffset, m, v, p, b1, oneMinusB1, b2, oneMinusB2, eps, lrAdj, bc2Inv);
                    }
                });
            }
        }
        }
        finally { EndStep(); }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void UpdateOne(int i, float[] grad, int gradOffset, float[] m, float[] v, float[] p,
                                  float b1, float oneMinusB1, float b2, float oneMinusB2, float eps, float lrAdj, float bc2Inv)
    {
        float gi = grad[gradOffset + i];
        float mNew = b1 * m[i] + oneMinusB1 * gi;
        float vNew = b2 * v[i] + oneMinusB2 * gi * gi;
        m[i] = mNew;
        v[i] = vNew;
        float vHat = vNew * bc2Inv;
        p[i] -= lrAdj * mNew / (MathF.Sqrt(vHat) + eps);
    }
}
