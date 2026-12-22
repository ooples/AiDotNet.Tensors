using System;
using System.Buffers;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>
/// Zero-toolchain, zero-warmup, near-allocation-free compiled MLP inference
/// primitive (compiled-inference plan, Phase 3). Steady-state <see cref="Run"/>
/// allocates only a small bounded constant (incidental GEMM thread-cache
/// bookkeeping), never a per-call buffer or Tensor — vs the eager path's
/// KB-per-layer. Prepacks every weight once at
/// <see cref="Create"/> (persistent cached-B — no per-call PackB), owns two
/// ping-pong scratch buffers, and <see cref="Run"/> executes the whole forward
/// with no per-call allocation and no per-op dispatch: each layer is a managed
/// cached-B GEMM + in-place bias/activation, ping-ponging through the scratch
/// buffers, then one copy of the final buffer into the caller's output.
///
/// <para>This is the serving-grade analog of a <c>torch.compile</c>'d module, but
/// built entirely in-process with the .NET JIT — no external C++ compiler
/// (TorchInductor CPU requires <c>cl.exe</c>/<c>gcc</c>) and no multi-second
/// first-call compile. <see cref="Create"/> is the only place state is allocated;
/// after that, steady-state inference is allocation-free, so a long-lived serving
/// process keeps prepacked weights + scratch hot across requests.</para>
///
/// <para>Output is numerically identical to <c>CpuEngine.MlpForward</c> (same GEMM
/// kernel + same epilogue) — verified by parity tests.</para>
/// </summary>
internal sealed class CompiledMlp
{
    private readonly float[][] _weights;
    private readonly float[]?[] _biases;
    private readonly int[] _inFeat;   // K per layer
    private readonly int[] _outFeat;  // N per layer
    private readonly FusedActivationType[] _act;
    private readonly FusedActivationParams?[] _actParams;
    private readonly int _maxBatch;
    private readonly float[] _bufA;
    private readonly float[] _bufB;
    // Guards the shared ping-pong buffers (_bufA/_bufB)
    // against concurrent Run calls on the same instance. Uncontended (the common
    // single-threaded inference path) this is near-free; it only serializes
    // accidental concurrent use of one CompiledMlp, preventing buffer corruption.
    private readonly object _runGate = new object();

    /// <summary>Input feature count (K of the first layer).</summary>
    public int InputFeatures => _inFeat[0];

    /// <summary>Output feature count (N of the last layer).</summary>
    public int OutputFeatures => _outFeat[_outFeat.Length - 1];

    /// <summary>Maximum batch size this plan was sized for.</summary>
    public int MaxBatch => _maxBatch;

    private CompiledMlp(float[][] weights, float[]?[] biases, int[] inFeat, int[] outFeat,
        FusedActivationType[] act, FusedActivationParams?[] actParams, int maxBatch,
        float[] bufA, float[] bufB)
    {
        _weights = weights; _biases = biases; _inFeat = inFeat; _outFeat = outFeat;
        _act = act; _actParams = actParams; _maxBatch = maxBatch; _bufA = bufA; _bufB = bufB;
    }

    /// <summary>
    /// Builds a compiled MLP plan and prepacks all weights for batches up to
    /// <paramref name="maxBatch"/>. The hidden activation applies to every layer
    /// except the last, which uses the output activation (default: none / raw
    /// logits — the common classification head).
    /// </summary>
    public static CompiledMlp Create(
        IReadOnlyList<float[]> weights,
        IReadOnlyList<float[]?> biases,
        IReadOnlyList<int> inFeatures,
        IReadOnlyList<int> outFeatures,
        FusedActivationType hiddenActivation,
        FusedActivationType outputActivation = FusedActivationType.None,
        int maxBatch = 256,
        FusedActivationParams? hiddenActivationParams = null,
        FusedActivationParams? outputActivationParams = null)
    {
        if (weights is null) throw new ArgumentNullException(nameof(weights));
        if (biases is null) throw new ArgumentNullException(nameof(biases));
        if (inFeatures is null) throw new ArgumentNullException(nameof(inFeatures));
        if (outFeatures is null) throw new ArgumentNullException(nameof(outFeatures));
        int layers = weights.Count;
        if (layers == 0) throw new ArgumentException("CompiledMlp requires at least one layer.", nameof(weights));
        if (biases.Count != layers || inFeatures.Count != layers || outFeatures.Count != layers)
            throw new ArgumentException("weights/biases/inFeatures/outFeatures counts must match.");
        if (maxBatch < 1) throw new ArgumentOutOfRangeException(nameof(maxBatch));

        var w = new float[layers][];
        float[]?[] b = new float[layers][];
        var inF = new int[layers];
        var outF = new int[layers];
        var act = new FusedActivationType[layers];
        var ap = new FusedActivationParams?[layers];
        int last = layers - 1;
        int runK = inFeatures[0];
        int maxN = 0;
        for (int i = 0; i < layers; i++)
        {
            int k = inFeatures[i], n = outFeatures[i];
            if (k != runK)
                throw new ArgumentException($"Layer {i} in-features ({k}) must equal previous out-features ({runK}).");
            if (weights[i] is null || weights[i].Length < (long)k * n)
                throw new ArgumentException($"Layer {i} weight must have at least {k}*{n} elements.");
            if (biases[i] is not null && biases[i]!.Length < n)
                throw new ArgumentException($"Layer {i} bias must have at least {n} elements.");
            w[i] = weights[i];
            b[i] = biases[i];
            inF[i] = k; outF[i] = n;
            act[i] = i == last ? outputActivation : hiddenActivation;
            ap[i] = i == last ? outputActivationParams : hiddenActivationParams;
            runK = n;
            if (n > maxN) maxN = n;
        }

        // Two ping-pong buffers, each sized to the largest layer output at maxBatch.
        long bufLen = (long)maxBatch * maxN;
        if (bufLen > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(maxBatch), "maxBatch * maxN exceeds array limit.");
        var bufA = new float[(int)bufLen];
        var bufB = new float[(int)bufLen];
        var plan = new CompiledMlp(w, b, inF, outF, act, ap, maxBatch, bufA, bufB);

        // Warm the batch-1 route (BlasManaged), then the persistent prepacked-B cache (keyed by weight-array identity)
        // that RunLayerGemm uses between BlasManagedMaxSmallRows and BlasManagedMinRows. Batch 1 no longer reaches the
        // cached-B route, so without the second warmup the first intermediate batch paid every layer's PackB. Outputs
        // discarded.
        var pool = ArrayPool<float>.Shared;
        float[] dummyIn = pool.Rent(inF[0]);
        float[] dummyOut = pool.Rent(plan.OutputFeatures);
        try
        {
            Array.Clear(dummyIn, 0, inF[0]);
            plan.Run(dummyIn, 1, dummyOut);
        }
        finally
        {
            pool.Return(dummyIn);
            pool.Return(dummyOut);
        }

        int warmRows = BlasManagedMaxSmallRows + 1;
        if (maxBatch >= warmRows)
        {
            int warmALen = warmRows * maxIn(inF);
            int warmCLen = warmRows * maxN;
            float[] warmA = pool.Rent(warmALen);
            float[] warmC = pool.Rent(warmCLen);
            try
            {
                Array.Clear(warmA, 0, warmALen);
                for (int i = 0; i < layers; i++)
                    SimdGemm.SgemmWithCachedB(warmA.AsSpan(0, warmRows * inF[i]), w[i], warmC.AsSpan(0, warmRows * outF[i]),
                        warmRows, inF[i], outF[i]);
            }
            finally
            {
                pool.Return(warmA);
                pool.Return(warmC);
            }
        }
        return plan;

        // The widest layer input, or 0 for no layers.
        static int maxIn(int[] features)
        {
            int max = 0;
            for (int i = 0; i < features.Length; i++)
                if (features[i] > max) max = features[i];
            return max;
        }
    }

    /// <summary>
    /// Runs the forward pass for <paramref name="batch"/> rows. <paramref name="input"/>
    /// is [batch, InputFeatures] row-major; <paramref name="output"/> receives
    /// [batch, OutputFeatures]. Allocation-free in steady state (writes the final
    /// layer directly into <paramref name="output"/> when unaliased).
    /// </summary>
    public void Run(float[] input, int batch, float[] output)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (output is null) throw new ArgumentNullException(nameof(output));
        if (batch < 1 || batch > _maxBatch)
            throw new ArgumentOutOfRangeException(nameof(batch), $"batch must be in [1, {_maxBatch}].");
        if (input.Length < (long)batch * _inFeat[0])
            throw new ArgumentException($"input must have at least batch*{_inFeat[0]} elements.", nameof(input));
        if (output.Length < (long)batch * OutputFeatures)
            throw new ArgumentException($"output must have at least batch*{OutputFeatures} elements.", nameof(output));

        // Shared ping-pong buffers make Run non-reentrant; serialize
        // concurrent calls on the same instance to prevent interleaved buffer writes.
        lock (_runGate)
        {
            int layers = _weights.Length;
            int lastLayer = layers - 1;
            float[] src = input;
            int curK = _inFeat[0];
            bool wroteDirectToOutput = false;
            // Ping-pong: layer i writes into dst, which becomes the next src.
            // On the final layer, write directly into output when it does not alias src,
            // avoiding an extra [batch, OutputFeatures] Array.Copy.
            for (int i = 0; i < layers; i++)
            {
                int n = _outFeat[i];
                float[] dst;
                // Write the final layer straight into output unless output aliases something the layer still reads:
                // its input, or its own weight or bias (GEMM would overwrite them before they are consumed).
                if (i == lastLayer && !ReferenceEquals(output, src)
                    && !ReferenceEquals(output, _weights[i]) && !ReferenceEquals(output, _biases[i]))
                {
                    dst = output;
                    wroteDirectToOutput = true;
                }
                else
                {
                    dst = (i % 2 == 0) ? _bufA : _bufB;   // src=input(layer0) → bufA → bufB → bufA …
                }

                RunLayerGemm(src, _weights[i], dst, batch, curK, n);

                var bArr = _biases[i];
                if (bArr is not null || _act[i] != FusedActivationType.None)
                    CpuFusedOperations.ApplyBiasActivationInPlace(dst, bArr, batch, n, _act[i], _actParams[i]);

                src = dst;
                curK = n;
            }

            // Only copy out when the final layer could not write directly to output (e.g. single-layer in-place alias).
            if (!wroteDirectToOutput)
                Array.Copy(src, 0, output, 0, batch * OutputFeatures);
        }
    }

    // The batch from which a layer's GEMM goes through BlasManaged rather than the cached-B route (RunLayerGemm).
    private const int BlasManagedMinRows = 128;
    private const int BlasManagedMaxSmallRows = 8;

    private static void RunLayerGemm(float[] src, float[] weight, float[] dst, int m, int k, int n)
    {
#if NETCOREAPP
        // JIT'd AVX2 kernel first (opt-in, gated inside TryMultiply). CompiledMlp is
        // the path the AIsEval MLP actually takes; without this hook the JIT never
        // reached it.
        if (Simd.JitGemmAvx2.TryMultiply(src.AsSpan(0, m * k), weight.AsSpan(0, k * n), dst.AsSpan(0, m * n), m, n, k))
            return;
#endif
        // From 128 rows, and up to 8, BlasManaged's dispatcher: the cached-B route took about twice as long there on a
        // 16-core Ryzen (128 x 784 x 512: 389 against 169 us; a batch-1 MLP forward 0.088 against 0.043 ms; 8 x 784 x 512
        // 41 against 31 us). In between the cached-B route wins (32 x 784 x 512: 56 against 277 us; 64 x 512 x 128: 25
        // against 46).
        if (m >= BlasManagedMinRows || m <= BlasManagedMaxSmallRows)
        {
            BlasManaged.BlasManaged.Gemm<float>(src.AsSpan(0, m * k), k, false, weight.AsSpan(0, k * n), n, false,
                dst.AsSpan(0, m * n), n, m, n, k);
            return;
        }
        // Managed cached-B (prepacked, low dispatch overhead).
        SimdGemm.SgemmWithCachedB(src.AsSpan(0, m * k), weight, dst.AsSpan(0, m * n), m, k, n);
    }
}
