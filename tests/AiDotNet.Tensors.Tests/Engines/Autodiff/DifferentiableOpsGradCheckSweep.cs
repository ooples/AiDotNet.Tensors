using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.Autodiff;

/// <summary>
/// Sweeps every op classified <c>DifferentiableOps</c> and checks its recorded gradient against
/// central finite differences.
/// </summary>
/// <remarks>
/// <para>
/// The existing coverage checks that ops are CLASSIFIED (TapeCompletenessTests) and that GPU
/// matches CPU (GpuCpuAutoDifferentialTests). Neither checks that a gradient claimed to exist is
/// actually CORRECT. That gap is not hypothetical: Spectrogram recorded a tape node whose backward
/// delegated to ISTFT, a synthesis operator, and returned gradients ~1/nFft off with varying sign;
/// MelSpectrogram was classified non-differentiable and returned none at all; three GPU audio
/// overrides returned results without recording. Every one of those passed the existing suites.
/// </para>
/// <para>
/// This sweep is deliberately reported rather than asserted per-op: it invokes ops reflectively,
/// so it cannot construct valid arguments for all of them. Ops it cannot drive are listed as
/// SKIPPED with the reason, so the coverage gap is visible instead of silent. Only genuine
/// disagreements fail the test.
/// </para>
/// </remarks>
public partial class DifferentiableOpsGradCheckSweep
{
    private readonly ITestOutputHelper _out;
    private readonly CpuEngine _engine = new();

    public DifferentiableOpsGradCheckSweep(ITestOutputHelper output) => _out = output;

    private sealed class BiasOnlyEngine : CpuEngine
    {
        public override Tensor<T> LocallyConnectedConv2DBackwardInput<T>(Tensor<T> gradOutput, Tensor<T> weights,
            int[] inputShape, int[] stride) => throw new InvalidOperationException("Unexpected input gradient.");

        public override Tensor<T> LocallyConnectedConv2DBackwardWeights<T>(Tensor<T> gradOutput, Tensor<T> input,
            int[] weightsShape, int[] stride) => throw new InvalidOperationException("Unexpected weight gradient.");
    }

    [Fact]
    public void LocallyConnectedConv2D_BiasOnlySkipsBothConvolutionGradients()
    {
        var engine = new BiasOnlyEngine();
        var input = new Tensor<double>(new[] { 1, 1, 4, 4 });
        var weights = new Tensor<double>(new[] { 2, 2, 1, 1, 3, 3 });
        var bias = new Tensor<double>(new[] { 1 });
        using var tape = new GradientTape<double>();
        tape.BindEngineIfUnset(engine);
        var output = engine.LocallyConnectedConv2D(input, weights, bias, new[] { 1, 1 });
        var gradients = tape.ComputeGradients(output, new[] { bias });
        Assert.Equal(4.0, gradients[bias][0]);
    }

    /// <summary>
    /// Ops excluded from the numeric check, with the reason. Anything here is a deliberate,
    /// documented exclusion — not a silent gap.
    /// </summary>
    internal static readonly Dictionary<string, string> Exempt = new(StringComparer.Ordinal)
    {
        // Non-smooth at points a random probe can land on. Finite differences straddle the kink
        // and disagree with any one-sided subgradient choice.
        ["TensorAbs"] = "non-smooth at 0",
        ["TensorSign"] = "piecewise constant",
        ["TensorReLU"] = "kink at 0",
        ["TensorLeakyReLU"] = "kink at 0",
        ["TensorMaximum"] = "kink where operands tie",
        ["TensorMinimum"] = "kink where operands tie",
        ["TensorClamp"] = "kink at the clamp bounds",
        ["TensorFloor"] = "piecewise constant",
        ["TensorCeiling"] = "piecewise constant",
        ["TensorRound"] = "piecewise constant",
        ["TensorTruncate"] = "piecewise constant",
        ["TensorHardTanh"] = "kink at the saturation bounds",
        ["TensorHardSigmoid"] = "kink at the saturation bounds",
        ["TensorReLU6"] = "kink at 0 and 6",

        // Stochastic — the forward differs between the taped call and each probe call.
        ["TensorDropout"] = "stochastic forward",
        ["TensorRandomLike"] = "stochastic forward",

        // Reductions over indices: the gradient is a selection, and a probe can move which
        // index wins.
        ["TensorMax"] = "argmax can switch between probes",
        ["TensorMin"] = "argmin can switch between probes",

        // Iterative algorithms rather than single ops.
        ["GriffinLim"] = "iterative phase reconstruction, not a single op",

        // Designed gradients that are not the forward's derivative (each is pinned against its formula in
        // TorchModelOpsTests instead).
        ["TensorSurrogateSpike"] = "surrogate gradient: a sigmoid derivative stands in for the step's zero derivative",
        ["TensorFakeQuantize"] = "straight-through estimator: the forward is piecewise constant",
    };

    /// <summary>
    /// Per-op argument tables: the semantically valid shapes and couplings each op actually
    /// requires.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is the real fix for the coverage gap. Reflective synthesis cannot infer that
    /// <c>TensorMatMul</c> needs the last dim of <c>a</c> to equal the first of <c>b</c>, that
    /// convolutions want NCHW plus a matching kernel, or that a spectrum's bin count is tied to a
    /// transform length — so 79 ops were skipped with "threw ArgumentException" and another 31 for
    /// parameter types no heuristic can invent. Name-based heuristics helped with scalars but
    /// cannot express shape relationships.
    /// </para>
    /// <para>
    /// Entries win over the heuristic path. Ops with neither a working entry nor a working
    /// heuristic are reported individually as NEEDS TABLE ENTRY, so the remaining gap is an
    /// explicit, shrinkable list rather than a silent skip count.
    /// </para>
    /// </remarks>
    private static readonly Dictionary<string, Func<Random, object[]>> BaseOpCases = new(StringComparer.Ordinal)
    {
        // --- matmul family: inner dimensions must agree ---
        ["TensorMatMul"] = r => [SafeTensor([2, 3], r), SafeTensor([3, 2], r)],
        ["TensorMatMulTransposed"] = r => [SafeTensor([2, 3], r), SafeTensor([2, 3], r)],
        ["BatchMatMul"] = r => [SafeTensor([2, 2, 3], r), SafeTensor([2, 3, 2], r)],
        ["TensorOuterProduct"] = r => [SafeTensor([3], r), SafeTensor([4], r)],
        ["TensorOuter"] = r => [SafeTensor([3], r), SafeTensor([4], r)],
        ["TensorVecDot"] = r => [SafeTensor([4], r), SafeTensor([4], r)],
        ["TensorInner"] = r => [SafeTensor([4], r), SafeTensor([4], r)],
        ["TensorKron"] = r => [SafeTensor([2, 2], r), SafeTensor([2, 2], r)],
        ["TensorTrace"] = r => [SafeTensor([3, 3], r)],
        ["TensorCosineSimilarity"] = r => [SafeTensor([2, 4], r), SafeTensor([2, 4], r), 1, 1e-8],
        // --- Walsh-Hadamard: every axis length is a multiple of the (power-of-two) block size, so the axis variants run ---
        ["TensorFastWalshHadamard"] = r => [SafeTensor([4, 8], r), 4, -1],
        // 3 rows over 5 inputs in groups of 3 (a short tail group), codebook of 4 entries.
        ["TensorLookupTableGemv"] = r => [SafeTensor([5], r), new Tensor<byte>(new byte[] { 0, 3, 2, 1, 3, 0 }, new[] { 3, 2 }),
            SafeTensor([4, 3], r), SafeTensor([3], r), 3, 5, 3],

        // --- diagonal_scatter: src is sized to the chosen diagonal (offset 1 of a 3 x 4 input has 3 elements) ---
        ["TensorDiagonalScatter"] = r => [SafeTensor([3, 4], r), SafeTensor([3], r), 1, 0, 1],
        // --- pooling over trailing axes; unpool indices must be distinct within each plane ---
        ["TensorAdaptiveAvgPool3D"] = r => [SafeTensor([1, 3, 4, 5], r), new[] { 2, 3, 2 }],
        ["TensorAdaptiveMaxPool3D"] = r => [SafeTensor([1, 3, 4, 5], r), new[] { 2, 3, 2 }],
        ["TensorGridSample3D"] = r => [SafeTensor([1, 2, 3, 4, 3], r), SafeTensor([1, 2, 2, 2, 3], r), GridSampleMode.Bilinear, GridSamplePadding.Reflection, false],
        ["TensorMaxUnpool"] = r => [SafeTensor([2, 3], r), new Tensor<int>(new[] { 0, 2, 4, 1, 3, 0 }, new[] { 2, 3 }), new[] { 5 }],

        // --- model-level ops (CpuEngine.TorchModelOps) ---
        // CRF: batched emissions [batch, seqLen, numTags], transitions [numTags, numTags], start/end [numTags].
        ["TensorCrfForward"] = r => [SafeTensor([2, 3, 3], r), SafeTensor([3, 3], r), SafeTensor([3], r), SafeTensor([3], r)],
        // Top-2 of 6 distinct scores: a probe of 1e-6 cannot change the selection.
        ["TensorTopKSoftmax"] = r => [SafeTensor([2, 6], r), 2],
        ["TensorSinusoidalTimeEmbedding"] = r => [SafeTensor([3], r), 6],

        // acosh is defined from 1: SafeTensor's [0.35, 0.95] gives NaN on both sides, which the old inline harness let
        // through (NaN never compares greater than a tolerance) and the GradCheck criterion reports, as torch's does.
        ["TensorAcosh"] = r => [Shifted(SafeTensor([6], r), 1.0)],

        // --- elementwise binaries needing matched shapes ---
        ["TensorAddMany"] = r => [new[] { SafeTensor([4], r), SafeTensor([4], r), SafeTensor([4], r) }],
        ["TensorMultiplyMany"] = r => [new[] { SafeTensor([4], r), SafeTensor([4], r) }],
        // Ldexp's second operand is a Tensor<int> EXPONENT, not a float tensor — the previous entry
        // passed two SafeTensors and threw.
        ["TensorLdexp"] = r => [SafeTensor([4], r), IdxTensor([4], 3, r)],

        // --- detection: IoU family takes [N,4] and [M,4] boxes in (x1,y1,x2,y2) order ---
        ["BoxIou"] = r => [Boxes(2, r), Boxes(3, r)],
        ["GeneralizedBoxIou"] = r => [Boxes(2, r), Boxes(3, r)],
        ["DistanceBoxIou"] = r => [Boxes(2, r), Boxes(3, r)],
        ["CompleteBoxIou"] = r => [Boxes(2, r), Boxes(3, r)],

        // --- RoI ops: boxes are [K,5] = (batchIdx, x1, y1, x2, y2) ---
        ["RoIAlign"] = r => [SafeTensor([1, 2, 4, 4], r), RoiBoxes(2), 2, 2, 1.0f, 2, false],
        ["RoIPool"] = r => [SafeTensor([1, 2, 4, 4], r), RoiBoxes(2), 2, 2, 1.0f],
        // Position-sensitive variants require C == outH * outW * outChannels (2*2*2 = 8).
        ["PsRoIAlign"] = r => [SafeTensor([1, 8, 4, 4], r), RoiBoxes(2), 2, 2, 2, 1.0f, 2],
        ["PsRoIPool"] = r => [SafeTensor([1, 8, 4, 4], r), RoiBoxes(2), 2, 2, 2, 1.0f],

        // --- fused linear: out = act(input @ weight + bias), so weight is [in, out] ---
        // The generic fused linear: its activation is enumerated over every FusedActivationType by the gradgrad sweep.
        ["FusedLinear"] = r => [SafeTensor([2, 3], r), SafeTensor([3, 4], r), SafeTensor([4], r), FusedActivationType.Tanh, null!],
        ["FusedLinearGELU"] = r => [SafeTensor([2, 3], r), SafeTensor([3, 4], r), SafeTensor([4], r)],
        ["FusedLinearReLU"] = r => [SafeTensor([2, 3], r), SafeTensor([3, 4], r), SafeTensor([4], r)],
        ["FusedLinearSigmoid"] = r => [SafeTensor([2, 3], r), SafeTensor([3, 4], r), SafeTensor([4], r)],
        ["FusedLinearSwish"] = r => [SafeTensor([2, 3], r), SafeTensor([3, 4], r), SafeTensor([4], r)],
        ["FusedLinearTanh"] = r => [SafeTensor([2, 3], r), SafeTensor([3, 4], r), SafeTensor([4], r)],
        ["FusedLinearCrossEntropyWithLogits"] = r => [SafeTensor([2, 3], r), SafeTensor([3, 4], r),
                                                      SafeTensor([4], r), IdxTensor([2], 4, r)],

        // --- misc ---
        ["TensorAddMM|T,T,T"] = r => [SafeTensor([2, 2], r), SafeTensor([2, 3], r), SafeTensor([3, 2], r)],
        ["TensorAddMM|T,T,T,double,double"] = r => [SafeTensor([2, 2], r), SafeTensor([2, 3], r),
                                                    SafeTensor([3, 2], r), 1.0, 1.0],
        ["RBFKernel"] = r => [SafeTensor([2, 3], r), SafeTensor([4, 3], r), SafeTensor([4], r)],
        // Octonions are 8-dimensional, so the feature axis must be a multiple of 8.
        // RoPE: [B, H, S, D] with cos/sin tables of [S, D/2] for the interleaved variant.
        ["ApplyRoPEInterleaved"] = r => [SafeTensor([1, 1, 4, 4], r), SafeTensor([4, 2], r), SafeTensor([4, 2], r), 0],
        ["PadNd"] = r => [SafeTensor([1, 1, 3, 3], r), new[] { 1, 1, 1, 1 }, PadMode.Constant, 0.0],
        ["Interpolate"] = r => [SafeTensor([1, 2, 2, 2], r), new[] { 4, 4 }, InterpolateMode.Bilinear, false],
        ["InterpolateByScale"] = r => [SafeTensor([1, 2, 2, 2], r), new[] { 2.0, 2.0 }, InterpolateMode.Bilinear, false],
        // Dropout at rate 0 is deterministic, so it CAN be gradient-checked (unlike TensorDropout,
        // which is exempted as stochastic). training:true keeps the real code path.
        ["Dropout"] = r => [SafeTensor([2, 3], r), 0.0, true, null!],
        ["TensorScatterReduce"] = r => [SafeTensor([3, 2], r), 0, IdxTensor([3, 2], 3, r),
                                        SafeTensor([3, 2], r), ScatterReduceMode.Sum, true],
        // CTC needs real log-probabilities and NON-BLANK targets (0 is the blank label).
        ["CTCLoss"] = r => [LogProbs(4, 1, 3, r), CtcTargets(2, 3, r), new[] { 4 }, new[] { 2 }, 0],
        ["TensorCTCLoss"] = r => [LogProbs(4, 1, 3, r), CtcTargets(2, 3, r), new[] { 4 }, new[] { 2 }, 0],
        // Tridiagonal solve: bands [2, 2], diagonal and rhs [2, 3]; the diagonal is shifted to dominate the bands.
        ["TensorTridiagonalSolve"] = r => [SafeTensor([2, 2], r), Shifted(SafeTensor([2, 3], r), 2.0), SafeTensor([2, 2], r),
                                           SafeTensor([2, 3], r)],

        // --- fused GRU sequence: input [B, T, in], h0 [B, H], stacked gate weights [3H, in] / [3H, H], biases [3H] ---
        // Each form once: the reset-before form GRULayer uses, and PyTorch's reset-after form through the overload that
        // also returns the final state (its out slot gets a placeholder; reflection writes the result over it).
        ["GruSequenceForward|T,T,T,T,T,T,bool,bool"] = r => [SafeTensor([2, 3, 2], r), SafeTensor([2, 3], r),
            SafeTensor([9, 2], r), SafeTensor([9, 3], r), SafeTensor([9], r), SafeTensor([9], r), true, false],
        ["GruSequenceForward|T,T,T,T,T,T,T,bool,bool"] = r => [SafeTensor([2, 3, 2], r), SafeTensor([2, 3], r),
            SafeTensor([9, 2], r), SafeTensor([9, 3], r), SafeTensor([9], r), SafeTensor([9], r), SafeTensor([2, 3], r),
            true, true],
        // --- normalization: last-dim normalized shapes ---
        // These carry `out` parameters, which still need an args slot for Invoke: LayerNorm's
        // signature is (input, gamma, beta, epsilon, out mean, out variance) = 6, and RMSNorm's is
        // (input, gamma, epsilon, out rms) = 4. The previous 4- and 3-argument entries threw
        // TargetParameterCountException, so both ops were silently unchecked.
        ["LayerNorm"] = r => [SafeTensor([2, 4], r), SafeTensor([4], r), SafeTensor([4], r), 1e-5, null!, null!],
        ["RMSNorm"] = r => [SafeTensor([2, 4], r), SafeTensor([4], r), 1e-6, null!],

        // --- normalization over NCHW, all with trailing out-params ---
        ["BatchNorm"] = r => [SafeTensor([2, 3, 2, 2], r), SafeTensor([3], r), SafeTensor([3], r), 1e-5, null!, null!],
        ["InstanceNorm"] = r => [SafeTensor([2, 3, 2, 2], r), SafeTensor([3], r), SafeTensor([3], r), 1e-5, null!, null!],
        ["GroupNorm"] = r => [SafeTensor([2, 4, 2, 2], r), 2, SafeTensor([4], r), SafeTensor([4], r), 1e-5, null!, null!],
        // BatchNormAffine takes mean/variance as INPUTS (no out-params). SafeTensor is already
        // strictly positive ([0.35, 0.95]), so it is a valid variance.
        ["BatchNormAffine"] = r => [SafeTensor([2, 3, 2, 2], r), SafeTensor([3], r), SafeTensor([3], r),
                                    SafeTensor([3], r), SafeTensor([3], r), 1e-5],

        // --- convolutions: NCHW/NCL/NCDHW input with a matching OIHW-style kernel ---
        // Conv2D/Conv3D/AvgPool2D/AvgPool3D each have two same-arity overloads differing only in
        // int vs int[], so these are keyed by parameter fingerprint.
        ["Conv1D|T,T,int,int,int"] = r => [SafeTensor([1, 2, 6], r), SafeTensor([3, 2, 3], r), 1, 0, 1],
        ["Conv2D|T,T,int,int,int"] = r => [SafeTensor([1, 2, 5, 5], r), SafeTensor([3, 2, 3, 3], r), 1, 0, 1],
        ["Conv2D|T,T,int[],int[],int[]"] = r => [SafeTensor([1, 2, 5, 5], r), SafeTensor([3, 2, 3, 3], r),
                                                 new[] { 1, 1 }, new[] { 0, 0 }, new[] { 1, 1 }],
        ["Conv3D|T,T,int,int,int"] = r => [SafeTensor([1, 2, 4, 4, 4], r), SafeTensor([2, 2, 2, 2, 2], r), 1, 0, 1],
        ["Conv3D|T,T,int[],int[],int[]"] = r => [SafeTensor([1, 2, 4, 4, 4], r), SafeTensor([2, 2, 2, 2, 2], r),
                                                 new[] { 1, 1, 1 }, new[] { 0, 0, 0 }, new[] { 1, 1, 1 }],
        ["ConvTranspose2D"] = r => [SafeTensor([1, 2, 4, 4], r), SafeTensor([2, 3, 3, 3], r),
                                    new[] { 1, 1 }, new[] { 0, 0 }, new[] { 0, 0 }],
        ["ConvTranspose3D"] = r => [SafeTensor([1, 2, 3, 3, 3], r), SafeTensor([2, 2, 2, 2, 2], r),
                                    new[] { 1, 1, 1 }, new[] { 0, 0, 0 }, new[] { 0, 0, 0 }],
        // Depthwise: one kernel per input channel (groups == channels).
        ["DepthwiseConv1D"] = r => [SafeTensor([1, 3, 6], r), SafeTensor([3, 1, 3], r), 1, 0],
        ["DepthwiseConv2D"] = r => [SafeTensor([1, 3, 5, 5], r), SafeTensor([3, 1, 3, 3], r),
                                    new[] { 1, 1 }, new[] { 0, 0 }],

        // --- pooling ---
        ["MaxPool2D|T,int,int,int"] = r => [SafeTensor([1, 2, 4, 4], r), 2, 2, 0],
        // padding 1 so the sweep also checks the padded backward (it walked unpadded windows before)
        ["AvgPool2D|T,int,int,int,bool"] = r => [SafeTensor([1, 2, 4, 4], r), 2, 2, 1, false],
        ["AvgPool2D|T,int[],int[]"] = r => [SafeTensor([1, 2, 4, 4], r), new[] { 2, 2 }, new[] { 2, 2 }],
        ["AvgPool3D|T,int,int,int"] = r => [SafeTensor([1, 2, 4, 4, 4], r), 2, 2, 0],
        ["AvgPool3D|T,int[],int[],int[]"] = r => [SafeTensor([1, 2, 4, 4, 4], r),
                                                  new[] { 2, 2, 2 }, new[] { 2, 2, 2 }, new[] { 0, 0, 0 }],
        ["AdaptiveAvgPool2D"] = r => [SafeTensor([1, 2, 4, 4], r), 2, 2],

        // --- resampling / spatial rearrangement ---
        ["PixelShuffle"] = r => [SafeTensor([1, 4, 2, 2], r), 2],   // C must be divisible by r^2
        ["Upsample3D"] = r => [SafeTensor([1, 2, 2, 2, 2], r), 2, 2, 2],
        ["TensorUpsampleBilinear"] = r => [SafeTensor([1, 2, 2, 2], r), new[] { 4, 4 }],
        ["Crop"] = r => [SafeTensor([1, 2, 4, 4], r), 1, 1, 2, 2],
        ["Unfold"] = r => [SafeTensor([1, 2, 4, 4], r), new[] { 2, 2 }, new[] { 1, 1 }, new[] { 0, 0 }],
        // Fold is Unfold's inverse: input is the [N, C*prod(kernel), L] column matrix.
        ["Fold"] = r => [SafeTensor([1, 2 * 2 * 2, 9], r), new[] { 4, 4 }, new[] { 2, 2 },
                         new[] { 1, 1 }, new[] { 0, 0 }],

        // --- sparse graph attention: transformed is [batch, nodes, heads, features], attention [heads, 2 * features];
        // every node of the 3-node graph has an edge (dropout off: rate 0 ignores the generator) ---
        ["GraphAttentionCsr|T,T,CsrGraph,double,double,Random"] = r =>
        [
            SafeTensor([1, 3, 2, 2], r), SafeTensor([2, 4], r),
            new CsrGraph(3, new[] { 0, 2, 4, 6 }, new[] { 0, 1, 1, 2, 0, 2 }), 0.2, 0.0, new Random(7),
        ],

        // --- sampling grids: grid is [N, H, W, 2] for 2-D, theta is [N, 2, 3] ---
        ["GridSample|T,T"] = r => [SafeTensor([1, 2, 4, 4], r), SafeTensor([1, 3, 3, 2], r)],
        ["ForwardSplat|T,T,bool"] = r =>
        [
            SafeTensor([1, 2, 3, 3], r),
            SafeTensor([1, 2, 3, 3], r),
            // Exercise the unnormalized branch here; VideoWarpOperationsTests performs
            // full input-and-flow finite differences for both false and true.
            false
        ],
        ["AffineGrid"] = r => [SafeTensor([1, 2, 3], r), 3, 3],
        ["AffineGrid3D"] = r => [SafeTensor([1, 3, 4], r), 2, 2, 2, false],

        // --- shape ops: the target shape must be consistent with the input ---
        ["Reshape"] = r => [SafeTensor([2, 3], r), new[] { 3, 2 }],
        ["TensorSqueeze"] = r => [SafeTensor([1, 4], r), 0],
        ["TensorTile"] = r => [SafeTensor([2, 2], r), new[] { 2, 1 }],
        ["TensorConcatenate"] = r => [new[] { SafeTensor([2, 2], r), SafeTensor([2, 2], r) }, 0],
        ["Concat"] = r => [new[] { SafeTensor([2, 2], r), SafeTensor([2, 2], r) }, 0],
        ["TensorStack"] = r => [new[] { SafeTensor([2, 2], r), SafeTensor([2, 2], r) }, 0],
        ["TensorHStack"] = r => [new[] { SafeTensor([2, 2], r), SafeTensor([2, 2], r) }],
        ["TensorVStack"] = r => [new[] { SafeTensor([2, 2], r), SafeTensor([2, 2], r) }],
        ["TensorColumnStack"] = r => [new[] { SafeTensor([3], r), SafeTensor([3], r) }],
        ["TensorRowStack"] = r => [new[] { SafeTensor([3], r), SafeTensor([3], r) }],
        ["TensorRot90"] = r => [SafeTensor([3, 3], r), 1, new[] { 0, 1 }],
        ["TensorSlice"] = r => [SafeTensor([4, 4], r), new[] { 0, 0 }, new[] { 2, 2 }],
        ["TensorBlockDiag"] = r => [new[] { SafeTensor([2, 2], r), SafeTensor([2, 2], r) }],
        ["TensorCartesianProd"] = r => [new[] { SafeTensor([2], r), SafeTensor([2], r) }],

        // --- spectral: bin count is tied to the transform length ---
        ["IRFFT"] = r => [SafeTensor([2 * (8 / 2 + 1)], r), 8],
        ["Spectrogram"] = r => [SafeTensor([64], r), 16, 4, 16, HannWindowFor(16)],

        // StftPhase needs a waveform, not noise. Its output is WRAPPED phase, so finite differences
        // across the atan2 branch cut measure a 2*pi jump rather than a derivative -- with
        // SafeTensor input the numerical gradient came back as 3.14158e6, which is exactly
        // 2*pi / (2*eps). A signal with every bin strongly excited keeps each bin away from the cut
        // under a 1e-6 perturbation. Same nFft/hop/window coupling as Spectrogram, whose bins these
        // must match one for one.
        ["StftPhase"] = _ => [WellExcitedWaveform(64), 16, 4, 16, HannWindowFor(16)],
        // STFT writes magnitude and phase to out slots; the sweep differentiates a weighted sum of both, so the
        // waveform and the window (both inputs) are checked through each output's edge.
        ["STFT"] = _ => [WellExcitedWaveform(64), 16, 4, HannWindowFor(16), true, OutSlot(), OutSlot()],
        // The complex transforms at non-power-of-two lengths: each must be the exact n-point DFT (a zero-padded one is
        // a different map, whose adjoint the recorded backward is not), checked through both out parts.
        ["FFT"] = rng => [SafeTensor([2, 6], rng), SafeTensor([2, 6], rng), OutSlot(), OutSlot()],
        ["IFFT"] = rng => [SafeTensor([2, 6], rng), SafeTensor([2, 6], rng), OutSlot(), OutSlot()],
        ["FFT2D"] = rng => [SafeTensor([2, 3, 5], rng), SafeTensor([2, 3, 5], rng), OutSlot(), OutSlot()],
        ["IFFT2D"] = rng => [SafeTensor([2, 3, 5], rng), SafeTensor([2, 3, 5], rng), OutSlot(), OutSlot()],

        // --- reductions with explicit axes. ReduceMax is overloaded 3-param / 4-param
        //     (the latter with `out int[] maxIndices`), hence the arity-keyed pair. ---
        ["ReduceMax/3"] = r => [SafeTensor([2, 3], r), new[] { 1 }, false],
        ["ReduceMax/4"] = r => [SafeTensor([2, 3], r), new[] { 1 }, false, null!],
        ["ReduceMaxWithTensorIndices"] = r => [SafeTensor([2, 3], r), new[] { 1 }, false, null!],

        // --- gather / scatter / index: the index tensor must stay in range for its axis ---
        ["Gather"] = r => [SafeTensor([2, 3], r), IdxTensor([2, 2], 3, r), 1],
        // Scatter / ScatterAdd's index+value form: `indices` is 1-D along the scatter axis (length
        // <= that axis) and `values` is the input shape with the axis replaced by indices.Length —
        // the loop walks `idx < indices.Length` against innerSize, so a full-size index grid overruns
        // the values array.
        ["Scatter"] = r => [SafeTensor([2, 3], r), IdxTensor([2], 3, r), SafeTensor([2, 2], r), 1],
        ["TensorScatter"] = r => [SafeTensor([2, 3], r), new Tensor<int>(new[] { 0, 2, 1, 0 }, new[] { 2, 2 }), SafeTensor([2, 2], r), 1],
        ["TensorTopK"] = _ => [new Tensor<double>(new[] { 0.2, 0.45, 0.7, 0.95, 0.3, 0.55, 0.8, 1.05 }, new[] { 2, 4 }), 2, 1, new Tensor<int>(new[] { 1 })],
        ["ScatterAdd|T,Ti,T,int"] = r => [SafeTensor([2, 3], r), IdxTensor([2], 3, r), SafeTensor([2, 2], r), 1],
        // Segment-style scatter family: source rows are grouped by indices along dim.
        ["ScatterAdd|T,Ti,int,int?"] = r => [SafeTensor([4, 2], r), IdxTensor([4], 3, r), 0, 3],
        ["ScatterSoftmax"] = r => [SafeTensor([4, 2], r), IdxTensor([4], 3, r), 0, 3],
        ["ScatterMax"] = r => [SafeTensor([4, 2], r), IdxTensor([4], 3, r), null!, 0, 3],
        ["ScatterMean"] = r => [SafeTensor([4, 2], r), IdxTensor([4], 3, r), null!, 0, 3],
        ["TensorIndexAdd"] = r => [SafeTensor([3, 2], r), 0, IdxRange(3), SafeTensor([3, 2], r)],
        ["TensorIndexCopy"] = r => [SafeTensor([3, 2], r), 0, IdxRange(3), SafeTensor([3, 2], r)],
        ["TensorIndexFill"] = r => [SafeTensor([3, 2], r), 0, IdxRange(2), 0.5],
        ["TensorIndexSelect"] = r => [SafeTensor([3, 2], r), IdxRange(2), 0],
        ["TensorTake"] = r => [SafeTensor([2, 3], r), IdxRange(4)],
        ["TensorTakeAlongDim"] = r => [SafeTensor([2, 3], r), IdxTensor([2, 3], 3, r), 1],
        ["TensorPut"] = r => [SafeTensor([2, 3], r), IdxRange(3), SafeTensor([3], r)],
        ["TensorSelectScatter"] = r => [SafeTensor([3, 2], r), SafeTensor([2], r), 0, 1],
        ["TensorSliceScatter"] = r => [SafeTensor([4, 2], r), SafeTensor([2, 2], r), 0, 1, 2],
        ["Embedding"] = r => [IdxTensor([2, 3], 5, r), SafeTensor([5, 4], r)],

        // --- masked ops. Three TensorMaskedFill overloads share arity 3 and differ only in the
        //     mask type, so all three are keyed by fingerprint. ---
        ["TensorMaskedFill|T,Tb,double"] = r => [SafeTensor([2, 3], r), BoolMask([2, 3]), 0.25],
        ["TensorMaskedFill|T,TBit,double"] = r => [SafeTensor([2, 3], r), BitMask([2, 3]), 0.25],
        ["TensorMaskedFill|T,bool[],double"] = r => [SafeTensor([2, 3], r), AltBools(6), 0.25],

        // --- TensorWhere: the MASK is the leading parameter, so all four overloads differ in slot 0 ---
        ["TensorWhere|Tb,T,T"] = r => [BoolMask([2, 3]), SafeTensor([2, 3], r), SafeTensor([2, 3], r)],
        ["TensorWhere|TBit,T,T"] = r => [BitMask([2, 3]), SafeTensor([2, 3], r), SafeTensor([2, 3], r)],
        ["TensorWhere|bool[],T,T"] = r => [AltBools(6), SafeTensor([2, 3], r), SafeTensor([2, 3], r)],

        // --- pooling variants returning indices. The index buffer is an `out` parameter, so it only
        //     needs a slot; MaxPool2DWithIndices' is a 5-DIMENSIONAL int array that no heuristic
        //     could ever synthesize. ---
        ["MaxPool2DWithIndices"] = r => [SafeTensor([1, 2, 4, 4], r), new[] { 2, 2 }, new[] { 2, 2 }, null!],
        ["MaxPool2DWithTensorIndices"] = r => [SafeTensor([1, 2, 4, 4], r), new[] { 2, 2 }, new[] { 2, 2 }, null!],
        ["MaxPool3DWithIndices"] = r => [SafeTensor([1, 2, 4, 4, 4], r), new[] { 2, 2, 2 }, new[] { 2, 2, 2 }, null!],
        ["MaxPool3DWithTensorIndices"] = r => [SafeTensor([1, 2, 4, 4, 4], r), new[] { 2, 2, 2 }, new[] { 2, 2, 2 }, null!],

        // --- GridSample's mode/padding overload ---
        ["GridSample|T,T,GridSampleMode,GridSamplePadding,bool"] = r =>
            [SafeTensor([1, 2, 4, 4], r), SafeTensor([1, 3, 3, 2], r),
             GridSampleMode.Bilinear, GridSamplePadding.Zeros, false],

        // --- fused linear cross-entropy: one overload takes class INDICES, the other a float
        //     target distribution over classes ---
        ["FusedLinearCrossEntropyWithLogits|T,T,T,Ti"] = r => [SafeTensor([2, 3], r), SafeTensor([3, 4], r),
                                                               SafeTensor([4], r), IdxTensor([2], 4, r)],
        ["FusedLinearCrossEntropyWithLogits|T,T,T,T"] = r => [SafeTensor([2, 3], r), SafeTensor([3, 4], r),
                                                              SafeTensor([4], r), RowNormalized([2, 4], r)],

        // --- ops whose shapes are dictated by their own validation ---
        // Octonions: input [B, F, 8] and weight [O, F, 8] — rank-3 with last dim 8 and matching F.
        ["OctonionMatMulTensor"] = r => [SafeTensor([1, 2, 8], r), SafeTensor([3, 2, 8], r)],
        // Locally-connected: rank-6 weights lead with the OUTPUT SPATIAL dims —
        // [outH, outW, outC, inC, kh, kw] — which the op's own error message confirms
        // ("Calculated output dimensions (2x2) do not match weights dimensions (3x2)"). A 4x4 input
        // with a 3x3 kernel at stride 1 gives outH = outW = 2.
        ["LocallyConnectedConv2D"] = r => [SafeTensor([1, 2, 4, 4], r), SafeTensor([2, 2, 3, 2, 3, 3], r),
                                           SafeTensor([3], r), new[] { 1, 1 }],
        // Trilinear: grid is [D, H, W, C] and positions are [N, 3].
        ["TensorTrilinearInterpolate"] = r => [SafeTensor([2, 2, 2, 1], r), TrilinearPositions()],
        // IndexPut takes ONE index tensor PER DIMENSION (indices.Length == rank), so a rank-2 target
        // needs two, and they jointly address source.Length points.
        ["TensorIndexPut"] = r => [SafeTensor([3, 2], r), new[] { IdxRange(2), IdxRange(2) },
                                   SafeTensor([2], r), false],

        // --- fused sequence-scan kernels: rank-3 [batch, seqLen, modelDim] with per-head gates
        //     shaped [batch, seqLen, numHeads]; modelDim must divide by numHeads ---
        ["Rwkv4WkvForward"] = r => [SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r),
                                    SafeTensor([4], r), SafeTensor([4], r)],
        // RWKV-7's decayLogit and iclRate are per-CHANNEL ([B, L, modelDim]), not per-head — unlike
        // the GLA / GatedDeltaNet / xLSTM gates, which are [B, L, numHeads].
        ["Rwkv7SequenceForward"] = r => [SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r),
                                         SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r), 2],
        // Fused multi-head attention: rank-3 [batch, seq, heads*headDim]; causal with a longer key sequence so the
        // bottom-right mask alignment is exercised, and an explicit scale.
        ["MultiHeadAttentionCore"] = r => [SafeTensor([1, 2, 4], r), SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r), 2, 0.7, true],
        ["GlaScanForward"] = r => [SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r),
                                   SafeTensor([1, 3, 2], r), 2],
        // ABC additionally takes per-head slot keys [numHeads, numSlots, headDim] and an initial-state scale.
        ["AbcScanForward"] = r => [SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r),
                                   SafeTensor([1, 3, 2], r), SafeTensor([2, 3, 2], r), 2, 0.1],
        ["GatedDeltaNetScanForward"] = r => [SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r),
                                             SafeTensor([1, 3, 2], r), SafeTensor([1, 3, 2], r), 2],
        // The rule overload, under the paper's rule (the ScaledKeys value is the overload above).
        ["GatedDeltaNetScanForward|T,T,T,T,T,int,GatedDeltaRule"] = r => [SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r),
            SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 2], r), SafeTensor([1, 3, 2], r), 2, GatedDeltaRule.Standard],
        ["LstmCellFromGates"] = r => [SafeTensor([2, 12], r), SafeTensor([2, 3], r), null!],
        ["XLstmScanForward"] = r => [SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r),
                                     SafeTensor([1, 3, 2], r), SafeTensor([1, 3, 2], r), SafeTensor([1, 3, 2], r), 2],
        // RgLru: [batch, seqLen, recDim] with a per-recDim decay vector.
        ["RgLruScanForward"] = r => [SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r),
                                     SafeTensor([4], r)],
        // Mamba S6: x/delta [B, L, innerDim]; aLog [innerDim, stateDim]; b/c [B, L, stateDim];
        // d [innerDim].
        ["MambaSelectiveScanForward"] = r => [SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r), SafeTensor([4, 2], r),
                                              SafeTensor([1, 3, 2], r), SafeTensor([1, 3, 2], r), SafeTensor([4], r)],
        ["ComplexDiagonalSsmScanForward"] = r => [SafeTensor([1, 3, 2, 2], r), SafeTensor([2, 3], r), SafeTensor([2, 3], r),
                                                   SafeTensor([2, 3, 2], r), SafeTensor([2, 3, 2], r),
                                                   SafeTensor([2, 2, 3], r), SafeTensor([2, 2, 3], r), SafeTensor([2, 2], r)],
        ["MesaScanForward"] = r => [SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 4], r),
                                     SafeTensor([2, 2, 2], r), 0.7, 2],
        ["RoutedDiagonalSsmScanForward"] = r => [SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 2], r),
                                                  SafeTensor([2, 3], r), SafeTensor([2, 3, 4], r),
                                                  SafeTensor([2, 4, 3], r), SafeTensor([2, 4], r)],
        // Mamba-2 SSD is per-HEAD where Mamba S6 is per-channel: delta is [B, L, numHeads], and aLog
        // and dParam are per-head SCALAR vectors of length numHeads rather than S6's
        // [innerDim, stateDim] matrix and [innerDim] vector. That is the "scalar-decay"
        // simplification SSD makes to obtain its matmul-based form.
        ["Mamba2SsdScanForward"] = r => [SafeTensor([1, 3, 4], r), SafeTensor([1, 3, 2], r), SafeTensor([2], r),
                                         SafeTensor([1, 3, 2], r), SafeTensor([1, 3, 2], r), SafeTensor([2], r), 2],
        ["TensorMaskedScatter"] = r => [SafeTensor([2, 3], r), BitMask([2, 3]), SafeTensor([2, 3], r)],
        ["TensorMaskedSelect"] = r => [SafeTensor([2, 3], r), BitMask([2, 3])],

        // --- variadic shape ops needing consistent member shapes ---
        ["TensorDStack"] = r => [new[] { SafeTensor([2, 2], r), SafeTensor([2, 2], r) }],
        // MultiDot chains matmuls, so adjacent inner dimensions must agree: (2x3)(3x4)(4x2).
        ["TensorMultiDot"] = r => [new[] { SafeTensor([2, 3], r), SafeTensor([3, 4], r), SafeTensor([4, 2], r) }],
    };

    /// <summary>
    /// <see cref="BaseOpCases"/> plus the entries the per-area partial files add (DifferentiableOpsGradCheckSweep.Cases*.cs),
    /// so areas can grow the table without editing one shared initializer.
    /// </summary>
    private static readonly Dictionary<string, Func<Random, object[]>> OpCases = BuildOpCases();

    private static Dictionary<string, Func<Random, object[]>> BuildOpCases()
    {
        var all = new Dictionary<string, Func<Random, object[]>>(BaseOpCases, StringComparer.Ordinal);
        AddCasesFusedActivations(all);
        AddCasesReductionsAndIndexing(all);
        AddCasesSpatialAndAttention(all);
        AddCasesLinearAlgebraAndLosses(all);
        AddCasesVariants(all);
        AddCasesNonDifferentiableAudit(all);
        return all;
    }

    /// <summary>
    /// The argument factory of a parameter variant, keyed "<c>Op|Fingerprint|param=Value</c>" (one overload) or
    /// "<c>Op|param=Value</c>": arguments valid for that value when the base ones are not.
    /// </summary>
    internal static bool TryGetVariantCase(MethodInfo m, string variantLabel, out Func<Random, object[]> factory)
    {
        var name = m.Name.Contains('`') ? m.Name.Substring(0, m.Name.IndexOf('`')) : m.Name;
        return OpCases.TryGetValue($"{name}|{ParamFingerprint(m)}|{variantLabel}", out factory!)
            || OpCases.TryGetValue($"{name}|{variantLabel}", out factory!);
    }

    static partial void AddCasesVariants(Dictionary<string, Func<Random, object[]>> cases);
    static partial void AddCasesNonDifferentiableAudit(Dictionary<string, Func<Random, object[]>> cases);

    static partial void AddCasesFusedActivations(Dictionary<string, Func<Random, object[]>> cases);
    static partial void AddCasesReductionsAndIndexing(Dictionary<string, Func<Random, object[]>> cases);
    static partial void AddCasesSpatialAndAttention(Dictionary<string, Func<Random, object[]>> cases);
    static partial void AddCasesLinearAlgebraAndLosses(Dictionary<string, Func<Random, object[]>> cases);

    /// <summary>
    /// Compact parameter-type fingerprint used to key table entries to a SPECIFIC overload,
    /// e.g. <c>T,T,int[],int[],int[]</c>. <c>T</c> denotes <c>Tensor&lt;double&gt;</c>.
    /// </summary>
    internal static string ParamFingerprint(MethodInfo m)
        => string.Join(",", m.GetParameters().Select(p => TypeToken(p.ParameterType)));

    /// <summary>
    /// Stable short token per parameter type. Generic tensors MUST be distinguished by their element
    /// type — <c>Tensor&lt;bool&gt;</c> and <c>Tensor&lt;Bit&gt;</c> both render as "Tensor`1" under
    /// <c>Type.Name</c>, which would collide and make the three TensorMaskedFill overloads
    /// indistinguishable.
    /// </summary>
    private static string TypeToken(Type t)
    {
        if (t.IsByRef) t = t.GetElementType()!;
        if (t.IsArray && t.GetElementType() is { } el && el != typeof(int) && el != typeof(bool))
            return TypeToken(el) + "[]";
        if (t == typeof(Tensor<double>)) return "T";
        if (t == typeof(Tensor<int>)) return "Ti";
        if (t == typeof(Tensor<bool>)) return "Tb";
        if (t == typeof(Tensor<Bit>)) return "TBit";
        if (t == typeof(int)) return "int";
        if (t == typeof(int[])) return "int[]";
        if (t == typeof(bool)) return "bool";
        if (t == typeof(bool[])) return "bool[]";
        if (t == typeof(double)) return "double";
        if (t == typeof(int?)) return "int?";
        if (t == typeof(double?)) return "double?";
        if (t.IsGenericType) return t.Name + "<" + string.Join(",", t.GetGenericArguments().Select(TypeToken)) + ">";
        return t.Name;
    }

    /// <summary>
    /// A deterministic waveform whose every STFT bin carries real energy.
    /// </summary>
    /// <remarks>
    /// Phase is only well conditioned where the magnitude is not near zero -- its derivative carries
    /// a 1/|C| factor -- and it is only finite-difference-checkable where the wrapped value stays
    /// clear of the branch cut. Two tones and a chirp over a DC offset satisfy both, which uniform
    /// noise in [0.35, 0.95] does not. At the sweeps' nFft = 16, hop = 4, centered Hann framing of
    /// 64 samples, every bin's magnitude is at least 0.18 and every non-real bin's phase is at least
    /// 0.035 from the cut. The two tones alone (0.6 + sin(0.37 i) + 0.4 cos(1.13 i)) left one bin at
    /// magnitude 8.7e-5, where a float STFT's phase carries rounding error times 1/|C| ~ 1e4, so a GPU
    /// tape and the CPU tape disagreed by 0.7% on the phase gradient without either being wrong.
    /// </remarks>
    private static Tensor<double> WellExcitedWaveform(int n)
    {
        var t = new Tensor<double>([n]);
        for (int i = 0; i < n; i++)
            t[i] = 0.6 + Math.Sin(0.71 * i) + 0.4 * Math.Cos(2.7 * i) + 0.3 * Math.Sin(0.23 * i * i);
        return t;
    }

    /// <summary>Hann window of exactly nFft samples, matching CpuEngine's own definition.</summary>
    private static Tensor<double> HannWindowFor(int nFft)
    {
        var w = new Tensor<double>([nFft]);
        for (int i = 0; i < nFft; i++)
            w[i] = 0.5 - 0.5 * Math.Cos(2.0 * Math.PI * i / Math.Max(1, nFft - 1));
        return w;
    }

    private static Tensor<double> Shifted(Tensor<double> t, double by)
    {
        for (int i = 0; i < t.Length; i++) t[i] += by;
        return t;
    }

    private static Tensor<double> SafeTensor(int[] shape, Random rng)
    {
        // Values in [0.35, 0.95]: away from 0 (log/sqrt/reciprocal domains, |.| kink) and away
        // from 1 (acos/atanh edges), all strictly positive so domain-restricted ops are valid.
        var t = new Tensor<double>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = 0.35 + rng.NextDouble() * 0.6;
        return t;
    }

    /// <summary>
    /// Boxes as <c>[n, 4]</c> in (x1, y1, x2, y2) order with x2 &gt; x1 and y2 &gt; y1.
    /// </summary>
    /// <remarks>
    /// SafeTensor's uniform [0.35, 0.95] values cannot be used for boxes: they would frequently give
    /// x2 &lt; x1, producing degenerate/negative areas where the IoU formulae are not differentiable
    /// (and often not even meaningful). Boxes are spread apart so intersections are non-degenerate and
    /// finite differences do not straddle a kink.
    /// </remarks>
    private static Tensor<double> Boxes(int n, Random rng, double spread = 3.0)
    {
        var t = new Tensor<double>([n, 4]);
        for (int i = 0; i < n; i++)
        {
            double x1 = i * spread + 0.25 + rng.NextDouble() * 0.2;
            double y1 = i * spread + 0.35 + rng.NextDouble() * 0.2;
            t[i * 4 + 0] = x1;
            t[i * 4 + 1] = y1;
            t[i * 4 + 2] = x1 + 1.5 + rng.NextDouble() * 0.3;   // strictly > x1
            t[i * 4 + 3] = y1 + 1.6 + rng.NextDouble() * 0.3;   // strictly > y1
        }
        return t;
    }

    /// <summary>
    /// Genuine log-probabilities of shape <c>[T, N, C]</c>: log-softmax over the class axis, so every
    /// value is negative and each timestep's classes sum to 1 in probability space.
    /// </summary>
    /// <remarks>
    /// CTC consumes LOG-probabilities. Feeding it SafeTensor's positive [0.35, 0.95] values puts it
    /// outside its domain entirely, which is not a fair test of its gradient.
    /// </remarks>
    private static Tensor<double> LogProbs(int timeSteps, int batch, int classes, Random rng)
    {
        var t = new Tensor<double>([timeSteps, batch, classes]);
        for (int i = 0; i < timeSteps * batch; i++)
        {
            var logits = new double[classes];
            double max = double.NegativeInfinity;
            for (int c = 0; c < classes; c++) { logits[c] = -1.0 + rng.NextDouble() * 2.0; max = Math.Max(max, logits[c]); }
            double sumExp = 0;
            for (int c = 0; c < classes; c++) sumExp += Math.Exp(logits[c] - max);
            double lse = max + Math.Log(sumExp);
            for (int c = 0; c < classes; c++) t[i * classes + c] = logits[c] - lse;
        }
        return t;
    }

    /// <summary>
    /// CTC target labels in <c>[1, classes)</c> — index 0 is the BLANK and is not a legal target.
    /// </summary>
    private static Tensor<int> CtcTargets(int length, int classes, Random rng)
    {
        var t = new Tensor<int>([length]);
        for (int i = 0; i < length; i++) t[i] = 1 + rng.Next(classes - 1);
        return t;
    }

    /// <summary>
    /// Sample positions strictly INSIDE a 2x2x2 grid, so trilinear interpolation stays in its smooth
    /// interior rather than clamping at a boundary (where the gradient is one-sided).
    /// </summary>
    private static Tensor<double> TrilinearPositions()
    {
        var t = new Tensor<double>([1, 3]);
        t[0] = 0.4; t[1] = 0.5; t[2] = 0.6;
        return t;
    }

    /// <summary>RoI boxes as <c>[k, 5]</c> = (batchIndex, x1, y1, x2, y2), torchvision's layout.</summary>
    private static Tensor<double> RoiBoxes(int k)
    {
        var t = new Tensor<double>([k, 5]);
        for (int i = 0; i < k; i++)
        {
            t[i * 5 + 0] = 0;      // single-image batch
            t[i * 5 + 1] = 0.5;
            t[i * 5 + 2] = 0.5;
            t[i * 5 + 3] = 2.5;
            t[i * 5 + 4] = 2.5;
        }
        return t;
    }

    /// <summary>Index tensor with every value in [0, maxExclusive) — valid for gather/scatter axes.</summary>
    private static Tensor<int> IdxTensor(int[] shape, int maxExclusive, Random rng)
    {
        var t = new Tensor<int>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = rng.Next(maxExclusive);
        return t;
    }

    /// <summary>Index tensor covering 0..n-1 exactly once, for ops requiring a permutation-like map.</summary>
    private static Tensor<int> IdxRange(int n)
    {
        var t = new Tensor<int>([n]);
        for (int i = 0; i < n; i++) t[i] = i;
        return t;
    }

    /// <summary>Alternating Bit mask — guarantees both branches are exercised and is deterministic.</summary>
    private static Tensor<Bit> BitMask(int[] shape)
    {
        var t = new Tensor<Bit>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = i % 2 == 0;   // implicit bool -> Bit
        return t;
    }

    /// <summary>Alternating raw bool[] mask, for the overloads taking a plain array.</summary>
    private static bool[] AltBools(int n)
    {
        var m = new bool[n];
        for (int i = 0; i < n; i++) m[i] = i % 2 == 0;
        return m;
    }

    /// <summary>
    /// Rows that sum to 1 — a valid target DISTRIBUTION for the soft-label cross-entropy overload.
    /// </summary>
    private static Tensor<double> RowNormalized(int[] shape, Random rng)
    {
        var t = new Tensor<double>(shape);
        int cols = shape[shape.Length - 1];
        int rows = t.Length / cols;
        for (int r0 = 0; r0 < rows; r0++)
        {
            double sum = 0;
            for (int c = 0; c < cols; c++) { t[r0 * cols + c] = 0.1 + rng.NextDouble(); sum += t[r0 * cols + c]; }
            for (int c = 0; c < cols; c++) t[r0 * cols + c] /= sum;
        }
        return t;
    }

    /// <summary>Alternating bool mask, for the Tensor&lt;bool&gt; overloads.</summary>
    private static Tensor<bool> BoolMask(int[] shape)
    {
        var t = new Tensor<bool>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = i % 2 == 0;
        return t;
    }

    private static bool IsTensorDouble(Type t) =>
        t == typeof(Tensor<double>) ||
        (t.IsGenericType && t.GetGenericTypeDefinition() == typeof(Tensor<>)
         && t.GetGenericArguments()[0].IsGenericParameter);

    private static bool IsDifferentiableOutTensor(Type t) =>
        t == typeof(Tensor<double>) ||
        t == typeof(Tensor<float>) ||
        (t.IsGenericType && t.GetGenericTypeDefinition() == typeof(Tensor<>)
         && t.GetGenericArguments()[0].IsGenericParameter);

    /// <summary>
    /// True when <paramref name="m"/> produces a tensor to differentiate: it returns one, or it returns nothing and
    /// writes its results to <c>out</c> tensor parameters (STFT, FFT). Every sweep selected ops by a tensor RETURN
    /// type, so out-parameter ops were invisible to all of them: STFT shipped with no backward, and the FFT family sat
    /// in NonDifferentiableOps on the claim that out parameters cannot be recorded, with nothing to contradict it.
    /// </summary>
    internal static bool HasTensorOutput(MethodInfo m) =>
        IsTensorDouble(m.ReturnType) || (m.ReturnType == typeof(void) && m.GetParameters().Any(IsTensorOut));

    private static bool IsTensorOut(ParameterInfo p) =>
        p.IsOut && p.ParameterType.IsByRef && p.ParameterType.GetElementType() is { } e
        && IsDifferentiableOutTensor(e);

    /// <summary>A value for an out slot: reflection overwrites it, and a tensor of the slot's type is accepted.</summary>
    internal static Tensor<double> OutSlot() => new(new[] { 1 });

    /// <summary>
    /// Invokes the op and returns what the sweeps differentiate: its returned tensor or, for an op whose results are
    /// all out tensors, Σ_j Σ_e w_j[e]·out_j[e] with weights that differ per output and per element. A plain sum would
    /// seed every element alike, which for a transform checks a single adjoint direction (an FFT's only the DC bin's),
    /// and equal output weights would let an error in one output's gradient cancel another's.
    /// Auxiliary out results of a tensor-returning op (a norm's mean and variance, a max's indices) are statistics, not
    /// differentiated outputs, as torch marks them.
    /// </summary>
    internal static Tensor<T> InvokeOutput<T>(IEngine engine, MethodInfo m, object[] args)
    {
        var call = CopyArgs(args);
        var returned = m.Invoke(engine, call);
        if (m.ReturnType != typeof(void))
            return returned as Tensor<T> ?? throw new InvalidOperationException($"{m.Name} returned no tensor.");
        var ps = m.GetParameters();
        Tensor<T>? total = null;
        int j = 0;
        for (int i = 0; i < ps.Length; i++)
        {
            if (!IsTensorOut(ps[i]) || call[i] is not Tensor<T> output) continue;
            var term = engine.ReduceSum(engine.TensorMultiply(output, OutputWeights<T>(output._shape, j++)), null);
            total = total is null ? term : engine.TensorAdd(total, term);
        }
        return total ?? throw new InvalidOperationException($"{m.Name} wrote no out tensor.");
    }

    // Nonuniform, deterministic weights for out result j: no two elements and no two outputs share a weight pattern.
    private static Tensor<T> OutputWeights<T>(int[] shape, int j)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var weights = new Tensor<T>((int[])shape.Clone());
        for (int e = 0; e < weights.Length; e++)
            weights[e] = ops.FromDouble(1.0 + 0.37 * j + 0.29 * Math.Sin(1.7 * e + 0.9 * j));
        return weights;
    }

    /// <summary>The tensor arguments a gradient can flow to: every tensor argument except the out slots.</summary>
    internal static Tensor<T>[] InputTensors<T>(MethodInfo m, object[] args)
    {
        var ps = m.GetParameters();
        var result = new List<Tensor<T>>();
        for (int i = 0; i < args.Length; i++)
        {
            if (i < ps.Length && ps[i].IsOut) continue;
            switch (args[i])
            {
                case Tensor<T> t: result.Add(t); break;
                case Tensor<T>[] arr: result.AddRange(arr); break;
                case IEnumerable<Tensor<T>> seq: result.AddRange(seq); break;
            }
        }
        return result.Distinct().ToArray();
    }

    /// <summary>
    /// Best-effort argument construction. Returns null when a parameter type is not something
    /// this harness can synthesize, which is reported as a skip.
    /// </summary>
    private static object[]? BuildArgs(MethodInfo m, int[] shape, Random rng, out int firstTensorIdx)
    {
        firstTensorIdx = -1;
        var ps = m.GetParameters();
        var args = new object[ps.Length];

        for (int i = 0; i < ps.Length; i++)
        {
            var pt = ps[i].ParameterType;

            if (pt.IsByRef)
            {
                // An out slot only needs a value of its type; ref parameters are not synthesized.
                if (!ps[i].IsOut) return null;
                var element = pt.GetElementType();
                if (element == typeof(Tensor<double>)) { args[i] = OutSlot(); continue; }
                if (element == typeof(Tensor<int>)) { args[i] = new Tensor<int>(new[] { 1 }); continue; }
                if (element == typeof(Tensor<Bit>)) { args[i] = new Tensor<Bit>(new[] { 1 }); continue; }
                if (element == typeof(int[])) { args[i] = Array.Empty<int>(); continue; }
                return null;
            }

            if (IsTensorDouble(pt))
            {
                args[i] = SafeTensor(shape, rng);
                if (firstTensorIdx < 0) firstTensorIdx = i;
                continue;
            }

            // Name-aware synthesis. Blanket values are actively harmful for semantically loaded
            // parameters: 0.5 for an `epsilon` is not a stabilizer but a large additive constant
            // (it produced a bogus ReduceLogVariance mismatch and collapsed BinaryCrossEntropy's
            // [eps, 1-eps] clamp to a point, making its forward constant), and 1 for an
            // `outputLength` desynchronizes a transform from its own spectrum.
            var pname = (ps[i].Name ?? string.Empty).ToLowerInvariant();
            bool IsEpsilon() => pname.Contains("epsilon") || pname == "eps" || pname.Contains("tolerance");
            bool IsLength() => pname.Contains("outputlength") || pname == "n" || pname == "nfft" || pname.Contains("signallength");
            bool IsAxis() => pname is "axis" or "dim" or "dimension";

            if (pt == typeof(double)) { args[i] = IsEpsilon() ? 1e-7 : 0.5; continue; }
            if (pt == typeof(float)) { args[i] = IsEpsilon() ? 1e-7f : 0.5f; continue; }
            if (pt == typeof(bool)) { args[i] = ps[i].HasDefaultValue && ps[i].DefaultValue is bool b ? b : false; continue; }
            if (pt == typeof(int))
            {
                if (IsLength()) { args[i] = shape[^1]; continue; }
                if (IsAxis()) { args[i] = shape.Length - 1; continue; }
                args[i] = ps[i].HasDefaultValue && ps[i].DefaultValue is int d ? d : 1;
                continue;
            }
            if (pt == typeof(int?) || pt == typeof(double?) || pt == typeof(float?))
            {
                var inner = Nullable.GetUnderlyingType(pt)!;
                if (IsEpsilon() && inner == typeof(double)) { args[i] = 1e-7; continue; }
                if (IsLength() && inner == typeof(int)) { args[i] = shape[^1]; continue; }
                args[i] = ps[i].HasDefaultValue ? ps[i].DefaultValue! : null!;
                continue;
            }
            if (pt == typeof(int[]))
            {
                // axes/dims default to the last axis, which is valid for any rank.
                args[i] = new[] { shape.Length - 1 };
                continue;
            }

            // A generic-T scalar (e.g. TensorBinaryCrossEntropy's `T epsilon`) — bind by name too.
            if (pt == typeof(double) || pt.IsGenericParameter)
            {
                args[i] = IsEpsilon() ? 1e-7 : 0.5;
                continue;
            }

            if (ps[i].HasDefaultValue) { args[i] = ps[i].DefaultValue!; continue; }

            return null;                                      // unsupported parameter type
        }

        return firstTensorIdx >= 0 ? args : null;
    }

    [Fact]
    public void EveryDifferentiableOp_GradientMatchesFiniteDifferences()
    {
        var engineType = typeof(IEngine);
        var candidates = engineType.GetMethods(BindingFlags.Public | BindingFlags.Instance)
            .Where(m => !m.IsSpecialName && m.IsGenericMethodDefinition)
            .Where(m => m.GetGenericArguments().Length == 1)
            .Where(HasTensorOutput)
            .ToList();

        var shapes = new[] { new[] { 6 }, new[] { 2, 3 } };
        var mismatches = new List<string>();
        var noGradient = new List<string>();
        var skipped = new List<string>();
        var checkedOk = new List<string>();
        var exempted = new List<string>();

        foreach (var def in candidates)
        {
            var name = def.Name;
            if (name.Contains('`')) name = name.Substring(0, name.IndexOf('`'));

            if (!OpRegistry.DifferentiableOps.Contains(name)) continue;
            if (Exempt.TryGetValue(name, out var why)) { exempted.Add($"{name} ({why})"); continue; }

            MethodInfo m;
            try { m = def.MakeGenericMethod(typeof(double)); }
            catch (Exception ex) { skipped.Add($"{name}: cannot bind <double> ({ex.GetType().Name})"); continue; }

            bool handled = false;
            string lastSkip = "no shape produced a valid invocation";

            // The per-op table wins over reflective synthesis: it is the only way to express shape
            // relationships (matmul inner dims, spectrum/transform-length coupling, NCHW layouts).
            // Overload-aware lookup, most specific first:
            //   1. "Conv2D|T,T,int[],int[],int[]"  — exact parameter-type fingerprint
            //   2. "ReduceMax/4"                   — arity
            //   3. "TensorMatMul"                  — bare name
            //
            // A name-only key cannot serve an overloaded op. ReduceMax has a 3-param form and a
            // 4-param form taking `out int[] maxIndices`; LayerNorm/BatchNorm/GroupNorm/InstanceNorm
            // carry `out` params that still need an Invoke slot each (their entries were short and
            // died with TargetParameterCountException, so those ops went silently unchecked); and
            // Conv2D, Conv3D and AvgPool2D/3D each have TWO overloads of the SAME arity that differ
            // only in int-vs-int[] parameters, which arity cannot distinguish.
            string fingerprint = $"{name}|{ParamFingerprint(m)}";
            bool hasTable = OpCases.TryGetValue(fingerprint, out var caseFactory)
                         || OpCases.TryGetValue($"{name}/{m.GetParameters().Length}", out caseFactory)
                         || OpCases.TryGetValue(name, out caseFactory);
            var shapesToTry = hasTable ? new[] { Array.Empty<int>() } : shapes;

            foreach (var shape in shapesToTry)
            {
                var rng = new Random(1234);
                object[]? args;
                if (hasTable)
                {
                    try { args = caseFactory!(rng); }
                    catch (Exception ex) { lastSkip = $"table entry threw {ex.GetType().Name}"; continue; }
                }
                else
                {
                    args = BuildArgs(m, shape, rng, out _);
                }
                if (args is null) { lastSkip = "unsupported parameter types (NEEDS TABLE ENTRY)"; continue; }

                // Sanity: does it even run untaped on this shape?
                try { _ = m.Invoke(_engine, CopyArgs(args)); }
                // Include the exception MESSAGE, not just its type: these ops validate their own shape
                // requirements and say precisely what they wanted, which is what a table entry needs.
                catch (Exception ex)
                {
                    lastSkip = $"{shape.Length}D threw {Inner(ex).GetType().Name}: {Inner(ex).Message}";
                    continue;
                }

                // Check EVERY tensor parameter, not just the first. Taking the first is wrong for
                // ops whose leading tensor is not a differentiable input — TensorWhere's leading
                // argument is the condition mask, which correctly receives no gradient. Only flag
                // an op when NO tensor input receives one.
                // FLATTEN Tensor<double>[] parameters. OfType<Tensor<double>>() sees only
                // directly-typed arguments, so every variadic op (TensorStack, Concat,
                // TensorHStack/VStack, TensorBlockDiag, TensorAddMany, …) reported
                // "no gradient for ANY of its 0 tensor input(s)" — a harness blind spot that read
                // exactly like a real missing backward and hid whether one existed. That is a false
                // accusation against a working op, not a caught regression.
                //
                // The IEnumerable case is deliberate and covers more than Tensor<double>[]: an op
                // declaring IReadOnlyList<Tensor<double>> would otherwise slip back into the blind
                // spot the array case was added to close.
                var tensorInputs = InputTensors<double>(m, args);
                Tensor<double> input;
                Tensor<double> analytical;
                try
                {
                    using var tape = new GradientTape<double>();
                    var outT = InvokeOutput<double>(_engine, m, args);
                    var loss = _engine.ReduceSum(outT, null);
                    var grads = tape.ComputeGradients(loss, tensorInputs);

                    var got = tensorInputs.FirstOrDefault(t => grads.TryGetValue(t, out var gg) && gg is not null);
                    if (got is null)
                    {
                        noGradient.Add($"{name}: no gradient for ANY of its {tensorInputs.Length} tensor input(s)");
                        handled = true;
                        break;
                    }
                    input = got;
                    analytical = grads[got];
                }
                catch (Exception ex)
                {
                    lastSkip = $"backward threw {Inner(ex).GetType().Name}: {Inner(ex).Message}";
                    continue;
                }

                if (analytical.Length != input.Length)
                {
                    mismatches.Add($"{name}: gradient shape [{string.Join(",", analytical.Shape.ToArray())}] " +
                                   $"does not match input [{string.Join(",", input.Shape.ToArray())}] " +
                                   $"| args: {DescribeArgs(m, args)}");
                    handled = true;
                    break;
                }

                // Central finite differences on a few elements of that input, through the library's public checker
                // (GradCheck): the gradient of the plain sum, |analytical - numerical| <= 1e-4 + 1e-4·|numerical|.
                // The op reads its tensors from args, which the checker perturbs in place.
                var check = GradCheck.CheckMany<double>(_ => InvokeOutput<double>(_engine, m, args), tensorInputs,
                    new GradCheckOptions
                    {
                        Engine = _engine,
                        Epsilon = 1e-6,
                        AbsoluteTolerance = 1e-4,
                        RelativeTolerance = 1e-4,
                        RandomOutputGradient = false,
                        InputsToCheck = new[] { Array.IndexOf(tensorInputs, input) },
                        MaxElementsPerInput = 4,
                    });
                var bad = check.WorstMismatches
                    .Select(x => $"[{x.ElementIndex}] analytical {x.Analytical:G6} vs numerical {x.Numerical:G6}")
                    .ToList();

                if (bad.Count > 0)
                    mismatches.Add($"{name} on {shape.Length}D: " + string.Join("; ", bad.Take(3)));
                else
                    checkedOk.Add(name);

                handled = true;
                break;
            }

            // Include the fingerprint so a table entry can be keyed to this EXACT overload without
            // guessing at the token spelling.
            if (!handled) skipped.Add($"{name}|{ParamFingerprint(m)}: {lastSkip}");
        }

        _out.WriteLine($"gradient-checked OK : {checkedOk.Count}");
        _out.WriteLine($"MISMATCH            : {mismatches.Count}");
        _out.WriteLine($"NO GRADIENT         : {noGradient.Count}");
        _out.WriteLine($"exempt (documented) : {exempted.Count}");
        _out.WriteLine($"skipped (harness)   : {skipped.Count}");
        _out.WriteLine("");
        foreach (var s in mismatches) _out.WriteLine("MISMATCH   " + s);
        foreach (var s in noGradient) _out.WriteLine("NO-GRAD    " + s);
        _out.WriteLine("");
        foreach (var s in skipped.OrderBy(x => x)) _out.WriteLine("skip  " + s);

        // A SKIP is an op the harness could not drive at all, so its gradient is simply UNVERIFIED.
        // That is materially different from a pass, and it is invisible in a green build unless it
        // is asserted on: this suite went from 114 skips to 0 by adding per-op argument tables, and
        // without a ratchet the next op whose parameters the synthesizer cannot handle would slip
        // back in silently and CI would stay green while coverage rotted.
        //
        // Measured 0 skips on BOTH target frameworks (net10.0 and net471, 252 ops verified on each),
        // so 0 is the honest floor rather than a number chosen to make the assertion pass.
        //
        // An op that genuinely cannot be gradient-checked has a supported escape hatch — add it to
        // the Exempt table above with the reason, which keeps it visible as a deliberate exclusion
        // instead of an accident. So the ratchet does not block legitimate work; it forces a new op
        // to be either COVERED or DOCUMENTED, never silently unchecked.
        if (mismatches.Count > 0 || noGradient.Count > 0 || skipped.Count > 0)
        {
            var problems = new List<string>();
            if (mismatches.Count > 0)
                problems.Add($"{mismatches.Count} op(s) disagree with finite differences");
            if (noGradient.Count > 0)
                problems.Add($"{noGradient.Count} record no gradient despite being classified differentiable");
            if (skipped.Count > 0)
                problems.Add($"{skipped.Count} could not be driven by the harness at all, leaving their " +
                             "gradients unverified (add a per-op entry to the argument table so the op can be " +
                             "invoked, or add it to the Exempt table with a documented reason)");

            Assert.Fail(
                string.Join("; ", problems) + ".\n" +
                string.Join("\n", mismatches
                    .Concat(noGradient)
                    .Concat(skipped.OrderBy(x => x).Select(s => "SKIPPED " + s))
                    .Take(40)));
        }
    }

    /// <summary>
    /// Every op the sweep above can drive, with arguments that run: (name, bound method, arguments).
    /// </summary>
    internal IEnumerable<(string Name, MethodInfo Method, object[] Args)> DrivableOps(List<string> skipped, bool includeDelegators = false)
    {
        var candidates = typeof(IEngine).GetMethods(BindingFlags.Public | BindingFlags.Instance)
            .Where(m => !m.IsSpecialName && m.IsGenericMethodDefinition)
            .Where(m => m.GetGenericArguments().Length == 1)
            .Where(HasTensorOutput)
            .ToList();
        var shapes = new[] { new[] { 6 }, new[] { 2, 3 } };
        foreach (var def in candidates)
        {
            var name = def.Name;
            if (name.Contains('`')) name = name.Substring(0, name.IndexOf('`'));
            // Delegators (FusedLinear, fused convolutions, norms composed of recorded ops) are differentiable too; they
            // record through other ops or their own entry, and their backward has to be just as correct.
            if (!OpRegistry.DifferentiableOps.Contains(name) && !(includeDelegators && OpRegistry.DelegatorOps.Contains(name))) continue;
            MethodInfo m;
            try { m = def.MakeGenericMethod(typeof(double)); }
            catch { skipped.Add($"{name}: cannot bind <double>"); continue; }
            string fingerprint = $"{name}|{ParamFingerprint(m)}";
            bool hasTable = OpCases.TryGetValue(fingerprint, out var caseFactory)
                         || OpCases.TryGetValue($"{name}/{m.GetParameters().Length}", out caseFactory)
                         || OpCases.TryGetValue(name, out caseFactory);
            object[]? found = null;
            foreach (var shape in hasTable ? new[] { Array.Empty<int>() } : shapes)
            {
                var rng = new Random(1234);
                object[]? args;
                try { args = hasTable ? caseFactory!(rng) : BuildArgs(m, shape, rng, out _); }
                catch { continue; }
                if (args is null) continue;
                try { _ = m.Invoke(_engine, CopyArgs(args)); }
                catch { continue; }
                found = args;
                break;
            }

            if (found is null) { skipped.Add($"{fingerprint}: no valid invocation"); continue; }
            yield return (name, m, found);
        }
    }

    /// <summary>
    /// A compiled training step must give every differentiable op the gradients the tape gives it. An op with a tape
    /// edge but no GraphMode node runs once at trace time and is frozen into the plan as a constant: every input
    /// feeding it then gets a zero gradient from compiled training while the eager tape is correct (AffineGrid,
    /// AffineGrid3D and the mode GridSample did this, #1680). This checks all of them, not the ones someone noticed.
    /// </summary>
    [Fact]
    public void EveryDifferentiableOp_CompiledTrainingGradientMatchesTheTape()
    {
        var prior = AiDotNetEngine.Current;
        AiDotNetEngine.Current = _engine;
        var skipped = new List<string>();
        var failures = new List<string>();
        var refused = new List<string>();
        int ok = 0, noTapeGradient = 0;
        try
        {
            foreach (var (name, m, args) in DrivableOps(skipped))
            {
                var inputs = InputTensors<double>(m, args);
                Dictionary<Tensor<double>, double[]> expected;
                try
                {
                    using var tape = new GradientTape<double>();
                    var outT = InvokeOutput<double>(_engine, m, args);
                    var grads = tape.ComputeGradients(_engine.ReduceSum(outT, null), inputs);
                    expected = inputs.Where(x => grads.TryGetValue(x, out var g) && g is not null)
                        .ToDictionary(x => x, x => grads[x].ReadFlattened().ToArray().Select(v => v).ToArray());
                }
                catch (Exception ex) { failures.Add($"{name}: tape backward threw {Inner(ex).GetType().Name}: {Inner(ex).Message}"); continue; }

                if (expected.Count == 0) { noTapeGradient++; continue; }
                var parameters = expected.Keys.ToArray();
                ICompiledTrainingPlan<double>? plan = null;
                try
                {
                    using (var scope = GraphMode.EnableTraining(parameters))
                    {
                        var outT = InvokeOutput<double>(_engine, m, args);
                        _engine.ReduceSum(outT, null);
                        plan = scope.CompileTraining(parameters);
                    }

                    plan.Step();
                    var bad = new List<string>();
                    for (int i = 0; i < parameters.Length; i++)
                    {
                        var want = expected[parameters[i]];
                        var got = plan.Gradients[i].AsSpan();
                        if (got.Length != want.Length) { bad.Add($"input {i}: length {got.Length} vs {want.Length}"); continue; }
                        for (int k = 0; k < want.Length; k++)
                        {
                            if (double.IsNaN(want[k]) && double.IsNaN(got[k])) continue;
                            double denom = Math.Max(1.0, Math.Abs(want[k]));
                            // Negated <= so a NaN on either side (and not both) is a mismatch.
                            if (!(Math.Abs(got[k] - want[k]) / denom <= 1e-6))
                            {
                                bad.Add($"input {i}[{k}]: tape {want[k]:G6} compiled {got[k]:G6}");
                                break;
                            }
                        }
                    }

                    if (bad.Count > 0) failures.Add($"{name}|{ParamFingerprint(m)}: " + string.Join("; ", bad.Take(3)));
                    else ok++;
                }
                catch (Exception ex) when (IsRefusedByDesign(Inner(ex)))
                {
                    refused.Add($"{name}|{ParamFingerprint(m)}: {Inner(ex).Message}");
                }
                catch (Exception ex)
                {
                    failures.Add($"{name}|{ParamFingerprint(m)}: compiled step threw {Inner(ex).GetType().Name}: {Inner(ex).Message}");
                }
                finally
                {
                    plan?.Dispose();
                }
            }
        }
        finally
        {
            AiDotNetEngine.Current = prior;
        }

        _out.WriteLine($"compiled == tape : {ok}");
        _out.WriteLine($"FAILED           : {failures.Count}");
        _out.WriteLine($"no tape gradient : {noTapeGradient} (the finite-difference sweep owns these)");
        _out.WriteLine($"skipped          : {skipped.Count}");
        _out.WriteLine($"refused by design: {refused.Count} (a loud GraphCaptureNotSupportedException, never a frozen value)");
        foreach (var f in refused.OrderBy(x => x)) _out.WriteLine("REFUSED  " + f);
        foreach (var f in failures.OrderBy(x => x)) _out.WriteLine("FAIL  " + f);
        foreach (var s in skipped.OrderBy(x => x)) _out.WriteLine("skip  " + s);
        Assert.True(failures.Count == 0,
            $"{failures.Count} op(s) differ between compiled training and the tape:\n" + string.Join("\n", failures.OrderBy(x => x).Take(60)));
    }

    /// <summary>
    /// An op whose output shape depends on its data (MaskedSelect) refuses a graph trace by design (#365): a static
    /// plan cannot hold it, and the refusal is loud. That is not the frozen-constant failure these sweeps look for.
    /// </summary>
    internal static bool IsRefusedByDesign(Exception ex) =>
        ex is GraphCaptureNotSupportedException { Limitation: GraphCaptureLimitation.DataDependentOutputShape };

    /// <summary>
    /// The compiled-training check above in <c>float</c>: the CPU's float-only fused paths and saved states boxed as
    /// <c>T</c> are invisible to a double sweep (#1680).
    /// </summary>
    [Fact]
    public void EveryDifferentiableOp_FloatCompiledTrainingGradientMatchesTheTape()
    {
        var result = FloatGradientSweep.Run(_engine, _out);
        result.Report(_out, "CPU float");
        var all = result.AllFailures;
        Assert.True(all.Count == 0, $"{all.Count} op(s) differ in float:\n" + string.Join("\n", all.Take(60)));
    }

    /// <summary>
    /// Factories for arguments this sweep knows or guesses for <paramref name="m"/> (closed over <c>double</c>). Each
    /// call builds the same values in new tensors, so an op that writes its arguments can be called again. A factory
    /// may return <c>null</c> or arguments the op rejects.
    /// </summary>
    internal static IEnumerable<Func<object[]?>> ArgumentFactories(MethodInfo m)
    {
        if ((OpCases.TryGetValue($"{m.Name}|{ParamFingerprint(m)}", out var fromTable)
                || OpCases.TryGetValue($"{m.Name}/{m.GetParameters().Length}", out fromTable)
                || OpCases.TryGetValue(m.Name, out fromTable))
            && fromTable is not null)
        {
            var table = fromTable;
            yield return () => table(new Random(1234));
        }
        foreach (var shape in new[] { new[] { 6 }, new[] { 2, 3 }, new[] { 4, 4 }, new[] { 2, 3, 4 }, new[] { 1, 2, 4, 4 }, new[] { 1, 2, 4, 4, 4 } })
            yield return () => BuildArgs(m, shape, new Random(1234), out _);
    }

    internal static object[] CopyArgs(object[] args) => (object[])args.Clone();

    /// <summary>
    /// Renders the synthesized arguments so a reported finding is reproducible by hand. Without
    /// this, a mismatch says nothing about WHICH configuration produced it, and this sweep has
    /// already generated several findings that were artifacts of its own argument choices.
    /// </summary>
    private static string DescribeArgs(MethodInfo m, object[] args)
    {
        var ps = m.GetParameters();
        var parts = new List<string>(args.Length);
        for (int i = 0; i < args.Length; i++)
        {
            string v = args[i] switch
            {
                null => "null",
                Tensor<double> t => $"Tensor[{string.Join(",", t.Shape.ToArray())}]",
                int[] a => $"[{string.Join(",", a)}]",
                _ => Convert.ToString(args[i], System.Globalization.CultureInfo.InvariantCulture) ?? "?",
            };
            parts.Add($"{ps[i].Name}={v}");
        }
        return string.Join(", ", parts);
    }

    internal static Exception Inner(Exception ex) => ex is TargetInvocationException { InnerException: { } inner } ? inner : ex;
}
