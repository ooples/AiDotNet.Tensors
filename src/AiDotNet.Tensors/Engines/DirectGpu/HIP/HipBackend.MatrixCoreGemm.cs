// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Matrix-core GEMMs on HIP (#1747 steps C-E): the tuned MFMA GEMM (CDNA), the MX GEMM (gfx950), the WMMA GEMM (RDNA3/4).
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

/// <summary>
/// A backend with matrix-core GEMMs over narrow operand types. Numerics: <see cref="HipMatrixCoreNumerics"/>.
/// </summary>
internal interface IMatrixCoreGemmBackend
{
    /// <summary>Whether <paramref name="input"/> runs on this device's matrix cores.</summary>
    bool SupportsMatrixCoreGemm(MatrixCoreGemmInput input);

    /// <summary>The FP8 E4M3 encoding the device's FP8 GEMM reads (null without one).</summary>
    Fp8E4M3Format? NativeFp8Format { get; }

    /// <summary>
    /// <c>C = alpha * A x B + beta * C</c>: A [M x K] and B [K x N] row-major in <paramref name="input"/>'s element type
    /// (16-bit patterns, FP8 codes), C [M x N] FP32; beta == 0 never reads C. False when the device cannot.
    /// </summary>
    bool TryMatrixCoreGemm(MatrixCoreGemmInput input, IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, int m, int n, int k,
        float alpha, float beta);

    /// <summary>Whether the MX GEMM runs (gfx950).</summary>
    bool SupportsMxGemm { get; }

    /// <summary>The MX GEMM of <see cref="HipMfmaMxKernel"/>; K a multiple of 32. False when the device cannot.</summary>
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

    bool IMatrixCoreGemmBackend.SupportsMatrixCoreGemm(MatrixCoreGemmInput input) =>
        HipMfmaTunedKernel.Supports(_architecture, input)
        || (HipWmmaKernel.Supports(_architecture) && input is MatrixCoreGemmInput.Float16 or MatrixCoreGemmInput.BFloat16);

    Fp8E4M3Format? IMatrixCoreGemmBackend.NativeFp8Format => HipMatrixCoreNumerics.NativeFp8Format(_architectureTarget);

    bool IMatrixCoreGemmBackend.SupportsMxGemm => HipMfmaMxKernel.Supports(_architecture);

    bool IMatrixCoreGemmBackend.TryMatrixCoreGemm(MatrixCoreGemmInput input, IGpuBuffer a, IGpuBuffer b, IGpuBuffer c,
        int m, int n, int k, float alpha, float beta)
    {
        ValidateGemm(a, b, c, m, n, k, ElementBytes(input));
        if (HipMfmaTunedKernel.Supports(_architecture, input))
            return TryTunedMfmaGemm(input, a, b, c, m, n, k, alpha, beta, _stream, synchronize: true);
        if (HipWmmaKernel.Supports(_architecture) && input is MatrixCoreGemmInput.Float16 or MatrixCoreGemmInput.BFloat16)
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

    /// <summary>
    /// The tuned MFMA GEMM (shape tier, fixed-order split-K, XCD swizzle) on <paramref name="stream"/>. False when the
    /// module is unavailable, leaving the caller's fallback in charge.
    /// </summary>
    private unsafe bool TryTunedMfmaGemm(MatrixCoreGemmInput input, IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, int m, int n,
        int k, float alpha, float beta, IntPtr stream, bool synchronize)
    {
        if (m <= 0 || n <= 0 || k <= 0 || !HipMfmaTunedKernel.Supports(_architecture, input) || !MfmaTunedReady) return false;
        var plan = HipMfmaTunedKernel.Plan(input, m, n, k, ComputeUnits);
        long workspace = (long)plan.Splits * m * n;
        if (plan.Splits > 1 && workspace > int.MaxValue)
            plan = new MfmaTunedGemmPlan(plan.Kernel, plan.Tile, 1, CeilTo(k, HipMfmaTunedKernel.KTile(input)), plan.TilesM, plan.TilesN);
        if ((long)plan.TilesM * plan.TilesN > int.MaxValue) return false;

        IGpuBuffer? w = plan.Splits > 1 ? AllocateBuffer((int)((long)plan.Splits * m * n)) : null;
        try
        {
            IntPtr pa = a.Handle, pb = b.Handle, pc = c.Handle, pw = w?.Handle ?? IntPtr.Zero;
            int kChunk = plan.KChunk, numXcd = HipMfmaTunedKernel.XcdCount(_architectureTarget, ComputeUnits);
            void** args = stackalloc void*[11];
            args[0] = &pa; args[1] = &pb; args[2] = &pc; args[3] = &pw;
            args[4] = &m; args[5] = &n; args[6] = &k; args[7] = &alpha; args[8] = &beta;
            args[9] = &kChunk; args[10] = &numXcd;
            LaunchOn(_kernelCache[plan.Kernel], (uint)plan.GridX, (uint)plan.Splits, HipMfmaTunedKernel.BlockSize, args, stream);

            if (plan.Splits > 1)
            {
                int splits = plan.Splits;
                long total = (long)m * n;
                uint groups = (uint)Math.Min(65535L, (total + HipMfmaTunedKernel.BlockSize - 1) / HipMfmaTunedKernel.BlockSize);
                void** rargs = stackalloc void*[7];
                rargs[0] = &pw; rargs[1] = &pc; rargs[2] = &m; rargs[3] = &n; rargs[4] = &splits; rargs[5] = &alpha;
                rargs[6] = &beta;
                LaunchOn(_kernelCache[HipMfmaTunedKernel.SplitKReduce], groups, 1, HipMfmaTunedKernel.BlockSize, rargs, stream);
            }

            // The workspace goes back to the pool on dispose, so the launches must be done with it first.
            if (synchronize || w is not null)
                HipNativeBindings.CheckError(HipNativeBindings.hipStreamSynchronize(stream), "hipStreamSynchronize");
            return true;
        }
        finally
        {
            w?.Dispose();
        }
    }

    private unsafe bool TryWmmaGemm(MatrixCoreGemmInput input, IGpuBuffer a, IGpuBuffer b, IGpuBuffer c, int m, int n, int k,
        float alpha, float beta)
    {
        if (!WmmaReady) return false;
        string name = input == MatrixCoreGemmInput.BFloat16 ? HipWmmaKernel.BF16 : HipWmmaKernel.F16;
        IntPtr pa = a.Handle, pb = b.Handle, pc = c.Handle;
        void** args = stackalloc void*[8];
        args[0] = &pa; args[1] = &pb; args[2] = &pc; args[3] = &m; args[4] = &n; args[5] = &k; args[6] = &alpha; args[7] = &beta;
        LaunchOn(_kernelCache[name], (uint)((m + HipWmmaKernel.Tile - 1) / HipWmmaKernel.Tile),
            (uint)((n + HipWmmaKernel.Tile - 1) / HipWmmaKernel.Tile), HipWmmaKernel.BlockSize, args, _stream);
        HipNativeBindings.CheckError(HipNativeBindings.hipStreamSynchronize(_stream), "hipStreamSynchronize");
        return true;
    }

    unsafe bool IMatrixCoreGemmBackend.TryMxGemm(MxElementFormat format, IGpuBuffer a, IGpuBuffer scaleA, IGpuBuffer bt,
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

        if (!HipMfmaMxKernel.Supports(_architecture)
            || !EnsureMatrixCoreModule(ref _mfmaMxState, ref _mfmaMxModule, HipMfmaMxKernel.ModuleName,
                HipMfmaMxKernel.GetSource(), HipMfmaMxKernel.GetKernelNames()))
            return false;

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
        if (_mfmaTunedModule != IntPtr.Zero) { UnloadModule(_mfmaTunedModule); _mfmaTunedModule = IntPtr.Zero; }
        if (_mfmaMxModule != IntPtr.Zero) { UnloadModule(_mfmaMxModule); _mfmaMxModule = IntPtr.Zero; }
        if (_wmmaModule != IntPtr.Zero) { UnloadModule(_wmmaModule); _wmmaModule = IntPtr.Zero; }
    }
}
