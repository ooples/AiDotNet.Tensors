// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Matrix-core GEMMs on HIP (#1747 steps C-E): the tuned MFMA GEMM (CDNA), the MX GEMM (gfx950), the WMMA GEMM (RDNA3/4).
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

/// <summary>
/// A backend with matrix-core GEMMs over narrow operand types. Numerics: <see cref="HipMatrixCoreNumerics"/>. The
/// engine's scaled low-precision matrix multiplies route here (<see cref="MatrixCoreScaledGemm"/>).
/// </summary>
/// <remarks>
/// Every <c>Try</c> member returns false, leaving the caller's own path in charge, when the device cannot run the
/// GEMM, when <see cref="HipMatrixCoreOptions.EnableTunedKernels"/> is off, when the kernel disagreed with the CPU
/// reference in its one-time self-test on this device, or when a launch fails.
/// </remarks>
[BackendSpecificRoute("AMD matrix-core GEMMs over FP8 / BF16 / FP16 / MX element codes (MFMA on CDNA, WMMA on RDNA3/4); every backend runs the scaled low-precision matrix multiplies natively as device scaling and its FP32 GEMM",
    nameof(IDirectGpuBackend.Gemm))]
internal interface IMatrixCoreGemmBackend
{
    /// <summary>Whether <paramref name="input"/> runs on this device's matrix cores.</summary>
    bool SupportsMatrixCoreGemm(MatrixCoreGemmInput input);

    /// <summary>Whether the device's GEMM for <paramref name="input"/> flushes denormal inputs to zero.</summary>
    bool FlushesDenormals(MatrixCoreGemmInput input);

    /// <summary>The FP8 E4M3 encoding the device's FP8 GEMM reads (null without one).</summary>
    Fp8E4M3Format? NativeFp8Format { get; }

    /// <summary>
    /// <c>C = alpha * A x B + beta * C</c>: A [M x K] and B [K x N] row-major in <paramref name="input"/>'s element type
    /// (16-bit patterns, FP8 codes), C [M x N] FP32; beta == 0 never reads C. Complete on return.
    /// </summary>
    bool TryMatrixCoreGemm(MatrixCoreGemmInput input, IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, int m, int n, int k,
        float alpha, float beta);

    /// <summary>Whether the MX GEMM runs (gfx950).</summary>
    bool SupportsMxGemm { get; }

    /// <summary>The MX GEMM of <see cref="HipMfmaMxKernel"/>; K a multiple of 32. Complete on return.</summary>
    bool TryMxGemm(MxElementFormat format, IGpuBuffer a, IGpuBuffer scaleA, IGpuBuffer bt, IGpuBuffer scaleB, IGpuBuffer c,
        int m, int n, int k, float alpha, float beta);
}

public sealed partial class HipBackend : IMatrixCoreGemmBackend
{
    private readonly object _matrixCoreLock = new object();
    private IntPtr _mfmaTunedModule;
    private IntPtr _mfmaMxModule;
    private IntPtr _wmmaModule;
    // 0 not yet asked, 1 ready, 2 unavailable.
    private int _mfmaTunedState;
    private int _mfmaMxState;
    private int _wmmaState;

    // Self-test verdicts per kernel family and input (MatrixCoreGemmInput / MxElementFormat): 0 not yet run, 1 agrees
    // with the CPU reference, 2 disagreed or failed to launch, so not used on this device.
    private readonly int[] _tunedVerdict = new int[4];
    private readonly int[] _wmmaVerdict = new int[4];
    private readonly int[] _mxVerdict = new int[5];

    // The split-K workspace, shared by every stream: a launch on any stream first waits (on the device) for the event
    // recorded after the previous split-K reduce that read it, so no call blocks the host for it.
    private readonly object _splitKLock = new object();
    private IGpuBuffer? _splitKWorkspace;
    private IntPtr _splitKDone;

    private bool EnsureMatrixCoreModule(ref int state, ref IntPtr module, string name, string source, string[] kernels)
    {
        int cached = System.Threading.Volatile.Read(ref state);
        if (cached != 0) return cached == 1;
        lock (_matrixCoreLock)
        {
            if (state == 0)
            {
                var failure = CompileKernelModule(source, name, ref module, kernels, useFastMath: false);
                bool ok = failure is null;
                foreach (var kernel in kernels) ok &= _kernelCache.ContainsKey(kernel);
                if (!ok)
                    System.Diagnostics.Trace.TraceWarning($"HIP {name} kernels unavailable: {failure?.Message ?? "missing kernels"}");
                System.Threading.Volatile.Write(ref state, ok ? 1 : 2);
            }

            return state == 1;
        }
    }

    private bool MfmaTunedReady => HipMfmaKernel.SupportsMfma(_architecture)
        && EnsureMatrixCoreModule(ref _mfmaTunedState, ref _mfmaTunedModule, HipMfmaTunedKernel.ModuleName,
            HipMfmaTunedKernel.GetSource(), HipMfmaTunedKernel.GetKernelNames());

    private bool WmmaReady => HipWmmaKernel.Supports(_architecture)
        && EnsureMatrixCoreModule(ref _wmmaState, ref _wmmaModule, HipWmmaKernel.ModuleName, HipWmmaKernel.GetSource(),
            HipWmmaKernel.GetKernelNames());

    private bool MxReady => HipMfmaMxKernel.Supports(_architecture)
        && EnsureMatrixCoreModule(ref _mfmaMxState, ref _mfmaMxModule, HipMfmaMxKernel.ModuleName,
            HipMfmaMxKernel.GetSource(), HipMfmaMxKernel.GetKernelNames());

    bool IMatrixCoreGemmBackend.SupportsMatrixCoreGemm(MatrixCoreGemmInput input) =>
        HipMatrixCoreOptions.EnableTunedKernels
        && (HipMfmaTunedKernel.Supports(_architecture, input) || (HipWmmaKernel.Supports(_architecture) && IsSixteenBit(input)));

    bool IMatrixCoreGemmBackend.FlushesDenormals(MatrixCoreGemmInput input) =>
        HipMatrixCoreNumerics.FlushesDenormals(_architectureTarget, input);

    Fp8E4M3Format? IMatrixCoreGemmBackend.NativeFp8Format => HipMatrixCoreNumerics.NativeFp8Format(_architectureTarget);

    bool IMatrixCoreGemmBackend.SupportsMxGemm => HipMatrixCoreOptions.EnableTunedKernels && HipMfmaMxKernel.Supports(_architecture);

    private static bool IsSixteenBit(MatrixCoreGemmInput input) =>
        input is MatrixCoreGemmInput.Float16 or MatrixCoreGemmInput.BFloat16;

    bool IMatrixCoreGemmBackend.TryMatrixCoreGemm(MatrixCoreGemmInput input, IGpuBuffer a, IGpuBuffer b, IGpuBuffer c,
        int m, int n, int k, float alpha, float beta)
    {
        ValidateGemm(a, b, c, m, n, k, ElementBytes(input));
        if (HipMfmaTunedKernel.Supports(_architecture, input))
            return TryTunedMfmaGemm(input, a, b, c, m, n, k, alpha, beta, _stream, synchronize: true);
        if (HipWmmaKernel.Supports(_architecture) && IsSixteenBit(input))
            return TryWmmaGemm(input, a, b, c, m, n, k, alpha, beta);
        return false;
    }

    private static int ElementBytes(MatrixCoreGemmInput input) => input switch
    {
        MatrixCoreGemmInput.Float32 => 4,
        MatrixCoreGemmInput.Float16 or MatrixCoreGemmInput.BFloat16 => 2,
        _ => 1,
    };

    private static void ValidateGemm(IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, int m, int n, int k, int elementBytes)
    {
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (c is null) throw new ArgumentNullException(nameof(c));
        if (m <= 0 || n <= 0 || k <= 0) throw new ArgumentOutOfRangeException(nameof(m), "GEMM extents must be positive.");
        if (a.SizeInBytes < (long)m * k * elementBytes) throw new ArgumentException("A is smaller than M x K.", nameof(a));
        if (b.SizeInBytes < (long)k * n * elementBytes) throw new ArgumentException("B is smaller than K x N.", nameof(b));
        if (c.SizeInBytes < (long)m * n * sizeof(float)) throw new ArgumentException("C is smaller than M x N.", nameof(c));
    }

    // ---- self-test ---------------------------------------------------------------------------------------------

    // The verdict for one kernel, running its self-test the first time. A failure is reported once and sticks.
    private bool Verified(int[] verdicts, int index, Func<string?> selfTest, string what)
    {
        int cached = System.Threading.Volatile.Read(ref verdicts[index]);
        if (cached != 0) return cached == 1;
        lock (_matrixCoreLock)
        {
            if (verdicts[index] == 0)
            {
                string? failure;
                try { failure = selfTest(); }
                catch (Exception ex) when (ex is not OutOfMemoryException) { failure = $"{ex.GetType().Name}: {ex.Message}"; }
                if (failure is not null)
                    System.Diagnostics.Trace.TraceWarning(
                        $"HIP {what} is not used on {_architectureTarget}: its self-test against the CPU reference failed ({failure}).");
                System.Threading.Volatile.Write(ref verdicts[index], failure is null ? 1 : 2);
            }

            return verdicts[index] == 1;
        }
    }

    private void Disable(int[] verdicts, int index, string what, Exception ex)
    {
        System.Threading.Volatile.Write(ref verdicts[index], 2);
        System.Diagnostics.Trace.TraceWarning(
            $"HIP {what} is not used on {_architectureTarget} any more: a launch failed ({ex.GetType().Name}: {ex.Message}).");
    }

    // Values every input type holds exactly (FP16, BF16, both FP8 E4M3 encodings, every MX element format), so the
    // reference is exact and a mismatch is the kernel's.
    private static readonly float[] SelfTestValues = { -2f, -1.5f, -1f, -0.5f, 0f, 0.5f, 1f, 1.5f, 2f };

    private static float[] SelfTestMatrix(int count, int seed)
    {
        var values = new float[count];
        uint state = (uint)seed * 2654435761u + 1u;
        for (int i = 0; i < count; i++)
        {
            state = state * 1664525u + 1013904223u;
            values[i] = SelfTestValues[(state >> 16) % (uint)SelfTestValues.Length];
        }

        return values;
    }

    // Element codes of values (exact by construction) in the input's storage, as the words a float buffer carries.
    private float[] EncodeOperand(float[] values, MatrixCoreGemmInput input)
    {
        if (input == MatrixCoreGemmInput.Float32) return values;
        int bytesPer = ElementBytes(input);
        var fp8 = HipMatrixCoreNumerics.NativeFp8Format(_architectureTarget) ?? Fp8E4M3Format.Fn;
        var bytes = new byte[values.Length * bytesPer];
        for (int i = 0; i < values.Length; i++)
        {
            if (!HipMatrixCoreNumerics.TryEncodeExact(values[i], input, fp8, allowSubnormal: true, out uint code))
                throw new InvalidOperationException($"Self-test value {values[i]} is not exact in {input}.");
            bytes[i * bytesPer] = (byte)code;
            if (bytesPer == 2) bytes[i * bytesPer + 1] = (byte)(code >> 8);
        }

        return MatrixCoreScaledGemm.AsWords(bytes);
    }

    // C = alpha * A x B + beta * C0 on the device against the reference; null when every element is within the bound.
    private string? CompareGemm(int m, int n, int k, float[] a, float[] b, float alpha, float beta, float[] c0,
        Func<IGpuBuffer, bool> run, MatrixCoreGemmInput? flushInput)
    {
        using var c = AllocateBuffer(c0);
        if (!run(c)) return "the kernel did not run";
        Synchronize();
        var result = DownloadBuffer(c);
        var (reference, bound) = HipMatrixCoreNumerics.ReferenceGemm(m, n, k, (i, kk) => a[i * k + kk], (kk, j) => b[kk * n + j],
            alpha, beta, c0, flushInput);
        for (int i = 0; i < m * n; i++)
        {
            if (!(Math.Abs(result[i] - reference[i]) <= bound[i]))
                return $"{m}x{n}x{k}: C[{i / n}, {i % n}] = {result[i]}, reference {reference[i]}";
        }

        return null;
    }

    // Both tile tiers, ragged M / N / K, split-K with a ragged last split, alpha and beta: every code path of the module.
    private string? SelfTestTuned(MatrixCoreGemmInput input)
    {
        int bk = HipMfmaTunedKernel.KTile(input);
        var cases = new (int M, int N, int K, int Tile, int KChunk)[]
        {
            (37, 45, 2 * bk + 3, 64, 0),
            (150, 131, 2 * bk + 7, 128, 0),
            (70, 33, 5 * bk + 3, 64, 2 * bk),     // 3 splits, the last one short
            (130, 140, 4 * bk + 1, 128, 3 * bk),  // 2 splits
        };
        var flush = HipMatrixCoreNumerics.FlushesDenormals(_architectureTarget, input) ? input : (MatrixCoreGemmInput?)null;
        int seed = 1;
        foreach (var (m, n, k, tile, kChunk) in cases)
        {
            int chunk = kChunk == 0 ? CeilTo(k, bk) : kChunk;
            var plan = new MfmaTunedGemmPlan(HipMfmaTunedKernel.KernelName(input, tile), tile, (k + chunk - 1) / chunk, chunk,
                (m + tile - 1) / tile, (n + tile - 1) / tile);
            var a = SelfTestMatrix(m * k, seed++);
            var b = SelfTestMatrix(k * n, seed++);
            var c0 = SelfTestMatrix(m * n, seed++);
            using var da = AllocateBuffer(EncodeOperand(a, input));
            using var db = AllocateBuffer(EncodeOperand(b, input));
            string? failure = CompareGemm(m, n, k, a, b, 1.5f, 0.5f, c0,
                c => LaunchTuned(plan, da, db, c, m, n, k, 1.5f, 0.5f, _stream, synchronize: true), flush);
            if (failure is not null) return failure;
        }

        return null;
    }

    private string? SelfTestWmma(MatrixCoreGemmInput input)
    {
        int seed = 11;
        foreach (var (m, n, k) in new[] { (37, 45, 35), (130, 70, 67) })
        {
            var a = SelfTestMatrix(m * k, seed++);
            var b = SelfTestMatrix(k * n, seed++);
            var c0 = SelfTestMatrix(m * n, seed++);
            using var da = AllocateBuffer(EncodeOperand(a, input));
            using var db = AllocateBuffer(EncodeOperand(b, input));
            string? failure = CompareGemm(m, n, k, a, b, 1.5f, 0.5f, c0,
                c => LaunchWmma(input, da, db, c, m, n, k, 1.5f, 0.5f), null);
            if (failure is not null) return failure;
        }

        return null;
    }

    private string? SelfTestMx(MxElementFormat format)
    {
        int seed = 21;
        foreach (var (m, n, k) in new[] { (70, 45, 96), (33, 130, 64) })
        {
            var a = SelfTestMatrix(m * k, seed++);
            var b = SelfTestMatrix(k * n, seed++);
            var c0 = SelfTestMatrix(m * n, seed++);
            int kBlocks = k / 32;
            var codesA = new uint[m * k];
            var codesBt = new uint[n * k];
            var scaleA = new byte[m * kBlocks];
            var scaleB = new byte[n * kBlocks];
            for (int i = 0; i < m * k; i++) HipMatrixCoreNumerics.TryEncodeExact(a[i], format, out codesA[i]);
            for (int kk = 0; kk < k; kk++)
                for (int j = 0; j < n; j++) HipMatrixCoreNumerics.TryEncodeExact(b[kk * n + j], format, out codesBt[j * k + kk]);
            for (int i = 0; i < scaleA.Length; i++) scaleA[i] = (byte)(125 + (i * 7 % 5));
            for (int i = 0; i < scaleB.Length; i++) scaleB[i] = (byte)(125 + (i * 3 % 5));
            using var da = AllocateBuffer(MatrixCoreScaledGemm.AsWords(HipMatrixCoreNumerics.PackMxCodes(codesA, m, k, format)));
            using var db = AllocateBuffer(MatrixCoreScaledGemm.AsWords(HipMatrixCoreNumerics.PackMxCodes(codesBt, n, k, format)));
            using var dsa = AllocateBuffer(MatrixCoreScaledGemm.AsWords(scaleA));
            using var dsb = AllocateBuffer(MatrixCoreScaledGemm.AsWords(scaleB));
            // The reference over the scaled values: a[i, kk] * 2^(scaleA - 127), b[kk, j] * 2^(scaleB - 127).
            var sa = new float[m * k];
            var sb = new float[k * n];
            for (int i = 0; i < m; i++)
                for (int kk = 0; kk < k; kk++) sa[i * k + kk] = a[i * k + kk] * (float)HipMatrixCoreNumerics.DecodeE8M0(scaleA[i * kBlocks + kk / 32]);
            for (int kk = 0; kk < k; kk++)
                for (int j = 0; j < n; j++) sb[kk * n + j] = b[kk * n + j] * (float)HipMatrixCoreNumerics.DecodeE8M0(scaleB[j * kBlocks + kk / 32]);
            string? failure = CompareGemm(m, n, k, sa, sb, 1.5f, 0.5f, c0,
                c => LaunchMx(format, da, dsa, db, dsb, c, m, n, k, 1.5f, 0.5f), null);
            if (failure is not null) return failure;
        }

        return null;
    }

    // ---- tuned MFMA GEMM ---------------------------------------------------------------------------------------

    /// <summary>
    /// The tuned MFMA GEMM (shape tier, fixed-order split-K, XCD swizzle) on <paramref name="stream"/>. False when it is
    /// switched off, unavailable, failed its self-test or fails to launch, leaving the caller's fallback in charge.
    /// With <paramref name="synchronize"/> false nothing blocks the host: the split-K workspace is ordered by an event.
    /// </summary>
    private bool TryTunedMfmaGemm(MatrixCoreGemmInput input, IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, int m, int n,
        int k, float alpha, float beta, IntPtr stream, bool synchronize)
    {
        if (!HipMatrixCoreOptions.EnableTunedKernels) return false;
        if (m <= 0 || n <= 0 || k <= 0 || !HipMfmaTunedKernel.Supports(_architecture, input) || !MfmaTunedReady) return false;
        string what = $"tuned MFMA GEMM ({input})";
        if (!Verified(_tunedVerdict, (int)input, () => SelfTestTuned(input), what)) return false;

        var plan = HipMfmaTunedKernel.Plan(input, m, n, k, ComputeUnits);
        if (plan.Splits > 1 && (long)plan.Splits * m * n > int.MaxValue) plan = SingleSplit(plan, input, k);
        if ((long)plan.GridX * plan.Splits > int.MaxValue) return false;
        try
        {
            return LaunchTuned(plan, a, b, c, m, n, k, alpha, beta, stream, synchronize);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Disable(_tunedVerdict, (int)input, what, ex);
            return false;
        }
    }

    private static MfmaTunedGemmPlan SingleSplit(MfmaTunedGemmPlan plan, MatrixCoreGemmInput input, int k) =>
        new MfmaTunedGemmPlan(plan.Kernel, plan.Tile, 1, CeilTo(k, HipMfmaTunedKernel.KTile(input)), plan.TilesM, plan.TilesN);

    // Launches one plan. Every failure surfaces before C is written: the GEMM launch writes C only without split-K, and
    // with split-K it writes the workspace, which only the reduce (launched last) turns into C.
    private unsafe bool LaunchTuned(MfmaTunedGemmPlan plan, IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, int m, int n, int k,
        float alpha, float beta, IntPtr stream, bool synchronize)
    {
        IntPtr pa = a.Handle, pb = b.Handle, pc = c.Handle, pw = IntPtr.Zero;
        int numXcd = HipMfmaTunedKernel.XcdCount(_architectureTarget, ComputeUnits);
        if (plan.Splits == 1)
        {
            LaunchTunedKernel(plan, pa, pb, pc, pw, m, n, k, alpha, beta, numXcd, stream);
        }
        else
        {
            lock (_splitKLock)
            {
                var workspace = EnsureSplitKWorkspace((long)plan.Splits * m * n);
                if (workspace is null)
                {
                    // No workspace: the same GEMM without a split, still deterministic.
                    plan = new MfmaTunedGemmPlan(plan.Kernel, plan.Tile, 1, CeilTo(k, plan.KChunk), plan.TilesM, plan.TilesN);
                    LaunchTunedKernel(plan, pa, pb, pc, pw, m, n, k, alpha, beta, numXcd, stream);
                }
                else
                {
                    pw = workspace.Handle;
                    if (_splitKDone != IntPtr.Zero)
                        HipNativeBindings.CheckError(HipNativeBindings.hipStreamWaitEvent(stream, _splitKDone, 0), "hipStreamWaitEvent");
                    LaunchTunedKernel(plan, pa, pb, pc, pw, m, n, k, alpha, beta, numXcd, stream);
                    int splits = plan.Splits;
                    long total = (long)m * n;
                    uint groups = (uint)Math.Min(65535L, (total + HipMfmaTunedKernel.BlockSize - 1) / HipMfmaTunedKernel.BlockSize);
                    void** rargs = stackalloc void*[7];
                    rargs[0] = &pw; rargs[1] = &pc; rargs[2] = &m; rargs[3] = &n; rargs[4] = &splits; rargs[5] = &alpha;
                    rargs[6] = &beta;
                    LaunchOn(_kernelCache[HipMfmaTunedKernel.SplitKReduce], groups, 1, HipMfmaTunedKernel.BlockSize, rargs, stream);
                    if (_splitKDone == IntPtr.Zero)
                        HipNativeBindings.CheckError(
                            HipNativeBindings.hipEventCreateWithFlags(ref _splitKDone, (uint)HipEvent.HipEventFlags.DisableTiming),
                            "hipEventCreateWithFlags");
                    HipNativeBindings.CheckError(HipNativeBindings.hipEventRecord(_splitKDone, stream), "hipEventRecord");
                }
            }
        }

        if (synchronize)
            HipNativeBindings.CheckError(HipNativeBindings.hipStreamSynchronize(stream), "hipStreamSynchronize");
        return true;
    }

    private unsafe void LaunchTunedKernel(MfmaTunedGemmPlan plan, IntPtr pa, IntPtr pb, IntPtr pc, IntPtr pw, int m, int n,
        int k, float alpha, float beta, int numXcd, IntPtr stream)
    {
        int kChunk = plan.KChunk;
        void** args = stackalloc void*[11];
        args[0] = &pa; args[1] = &pb; args[2] = &pc; args[3] = &pw;
        args[4] = &m; args[5] = &n; args[6] = &k; args[7] = &alpha; args[8] = &beta;
        args[9] = &kChunk; args[10] = &numXcd;
        LaunchOn(_kernelCache[plan.Kernel], (uint)plan.GridX, (uint)plan.Splits, HipMfmaTunedKernel.BlockSize, args, stream);
    }

    // The shared workspace with room for `floats`, or null when it cannot be had. Growing waits for the last split-K
    // reduce that read the old one (the only host wait, once per growth).
    private IGpuBuffer? EnsureSplitKWorkspace(long floats)
    {
        if (floats > int.MaxValue) return null;
        if (_splitKWorkspace is { } current && current.Size >= floats) return current;
        long size = Math.Min(int.MaxValue, Math.Max(floats, 2L * (_splitKWorkspace?.Size ?? 0)));
        if (_splitKWorkspace is not null)
        {
            if (_splitKDone != IntPtr.Zero)
                HipNativeBindings.CheckError(HipNativeBindings.hipEventSynchronize(_splitKDone), "hipEventSynchronize");
            _splitKWorkspace.Dispose();
            _splitKWorkspace = null;
        }

        try
        {
            _splitKWorkspace = AllocateBufferUninitialized((int)size);
        }
        catch (Exception ex)   // device out-of-memory included: the GEMM still runs, unsplit
        {
            System.Diagnostics.Trace.TraceWarning($"HIP split-K workspace of {size} floats unavailable ({ex.Message}); running unsplit.");
            return null;
        }

        return _splitKWorkspace;
    }

    // ---- WMMA (RDNA3/4) ------------------------------------------------------------------------------------------

    private bool TryWmmaGemm(MatrixCoreGemmInput input, IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, int m, int n, int k,
        float alpha, float beta)
    {
        if (!HipMatrixCoreOptions.EnableTunedKernels || !IsSixteenBit(input) || !WmmaReady) return false;
        string what = $"WMMA GEMM ({input})";
        if (!Verified(_wmmaVerdict, (int)input, () => SelfTestWmma(input), what)) return false;
        try
        {
            return LaunchWmma(input, a, b, c, m, n, k, alpha, beta);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Disable(_wmmaVerdict, (int)input, what, ex);
            return false;
        }
    }

    private unsafe bool LaunchWmma(MatrixCoreGemmInput input, IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, int m, int n, int k,
        float alpha, float beta)
    {
        string name = input == MatrixCoreGemmInput.BFloat16 ? HipWmmaKernel.BF16 : HipWmmaKernel.F16;
        IntPtr pa = a.Handle, pb = b.Handle, pc = c.Handle;
        void** args = stackalloc void*[8];
        args[0] = &pa; args[1] = &pb; args[2] = &pc; args[3] = &m; args[4] = &n; args[5] = &k; args[6] = &alpha; args[7] = &beta;
        LaunchOn(_kernelCache[name], (uint)((m + HipWmmaKernel.Tile - 1) / HipWmmaKernel.Tile),
            (uint)((n + HipWmmaKernel.Tile - 1) / HipWmmaKernel.Tile), HipWmmaKernel.BlockSize, args, _stream);
        HipNativeBindings.CheckError(HipNativeBindings.hipStreamSynchronize(_stream), "hipStreamSynchronize");
        return true;
    }

    // ---- MX (gfx950) ---------------------------------------------------------------------------------------------

    bool IMatrixCoreGemmBackend.TryMxGemm(MxElementFormat format, IGpuBuffer a, IGpuBuffer scaleA, IGpuBuffer bt,
        IGpuBuffer scaleB, IGpuBuffer c, int m, int n, int k, float alpha, float beta)
    {
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (scaleA is null) throw new ArgumentNullException(nameof(scaleA));
        if (bt is null) throw new ArgumentNullException(nameof(bt));
        if (scaleB is null) throw new ArgumentNullException(nameof(scaleB));
        if (c is null) throw new ArgumentNullException(nameof(c));
        if (m <= 0 || n <= 0 || k <= 0 || k % 32 != 0)
            throw new ArgumentOutOfRangeException(nameof(k), "M, N must be positive and K a positive multiple of 32.");
        long rowBytes = (long)k * HipMatrixCoreNumerics.MxBits(format) / 8;
        if (a.SizeInBytes < m * rowBytes || bt.SizeInBytes < n * rowBytes)
            throw new ArgumentException("An MX operand is smaller than its packed rows.");
        if (scaleA.SizeInBytes < (long)m * (k / 32) || scaleB.SizeInBytes < (long)n * (k / 32))
            throw new ArgumentException("A scale operand is smaller than rows x K/32.");
        if (c.SizeInBytes < (long)m * n * sizeof(float)) throw new ArgumentException("C is smaller than M x N.", nameof(c));

        if (!HipMatrixCoreOptions.EnableTunedKernels || !MxReady) return false;
        string what = $"MX GEMM ({format})";
        if (!Verified(_mxVerdict, (int)format, () => SelfTestMx(format), what)) return false;
        try
        {
            return LaunchMx(format, a, scaleA, bt, scaleB, c, m, n, k, alpha, beta);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Disable(_mxVerdict, (int)format, what, ex);
            return false;
        }
    }

    private unsafe bool LaunchMx(MxElementFormat format, IGpuBuffer a, IGpuBuffer scaleA, IGpuBuffer bt, IGpuBuffer scaleB,
        IGpuBuffer c, int m, int n, int k, float alpha, float beta)
    {
        IntPtr pa = a.Handle, psa = scaleA.Handle, pb = bt.Handle, psb = scaleB.Handle, pc = c.Handle;
        void** args = stackalloc void*[10];
        args[0] = &pa; args[1] = &psa; args[2] = &pb; args[3] = &psb; args[4] = &pc;
        args[5] = &m; args[6] = &n; args[7] = &k; args[8] = &alpha; args[9] = &beta;
        LaunchOn(_kernelCache[HipMfmaMxKernel.KernelName(format)], (uint)((m + HipMfmaMxKernel.Tile - 1) / HipMfmaMxKernel.Tile),
            (uint)((n + HipMfmaMxKernel.Tile - 1) / HipMfmaMxKernel.Tile), HipMfmaMxKernel.BlockSize, args, _stream);
        HipNativeBindings.CheckError(HipNativeBindings.hipStreamSynchronize(_stream), "hipStreamSynchronize");
        return true;
    }

    private unsafe void LaunchOn(IntPtr kernel, uint gridX, uint gridY, int blockSize, void** args, IntPtr stream)
    {
        EnsureLaunchableGrid(gridY, 1, "hipModuleLaunchKernel (matrix core)");
        GpuLaunchProbe.OnLaunch();
        var result = HipNativeBindings.hipModuleLaunchKernel(kernel, gridX, gridY, 1, (uint)blockSize, 1, 1, 0, stream,
            (IntPtr)args, IntPtr.Zero);
        HipNativeBindings.CheckError(result, "hipModuleLaunchKernel");
    }

    private void DisposeMatrixCoreModules()
    {
        lock (_splitKLock)
        {
            if (_splitKDone != IntPtr.Zero)
            {
                HipNativeBindings.hipEventSynchronize(_splitKDone);
                HipNativeBindings.hipEventDestroy(_splitKDone);
                _splitKDone = IntPtr.Zero;
            }

            _splitKWorkspace?.Dispose();
            _splitKWorkspace = null;
        }

        if (_mfmaTunedModule != IntPtr.Zero) { UnloadModule(_mfmaTunedModule); _mfmaTunedModule = IntPtr.Zero; }
        if (_mfmaMxModule != IntPtr.Zero) { UnloadModule(_mfmaMxModule); _mfmaMxModule = IntPtr.Zero; }
        if (_wmmaModule != IntPtr.Zero) { UnloadModule(_wmmaModule); _wmmaModule = IntPtr.Zero; }
    }
}
