// The JIT machine-code GEMM generator is net5+ only (it needs System.Runtime.Intrinsics),
// so the BlasManaged.Jit namespace does not exist on net471. Guard the whole file to match
// the src guard on JitGemmGenerator (#if NET5_0_OR_GREATER); otherwise net471 fails CS0234.
#if NET5_0_OR_GREATER
using System;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using AiDotNet.Tensors.Engines.BlasManaged;
using AiDotNet.Tensors.Engines.BlasManaged.Jit;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.BlasManaged;

/// <summary>
/// #475 Phase 1/2/4: locks in the libxsmm-style JIT GEMM generator — the specialized FP32/FP64
/// kernels (and the fused bias + ReLU epilogue) must match a double-precision scalar reference and
/// must actually fire. This is the regression gate that protects the "we exceed OpenBLAS" win.
/// </summary>
[Collection("CpuParallelSettings")]
public class JitGemmGeneratorTests
{
    // The ISA/OS contract JitGemmGenerator.IsSupported must honor (everything EXCEPT the Enabled
    // master switch). On a runner that meets this, IsSupported MUST be true — otherwise a silent
    // support-gate regression has disabled the JIT path; the tests assert that rather than skipping.
    // On a runner that does NOT meet it (no AVX2/FMA, non-x64), the JIT path must report unsupported
    // and the TryRun* entrypoints must return false so callers fall back to the managed kernels.
    private static bool HardwareSupportsJit =>
        Fma.IsSupported && Avx2.IsSupported &&
        RuntimeInformation.ProcessArchitecture == Architecture.X64 &&
        (RuntimeInformation.IsOSPlatform(OSPlatform.Windows) || RuntimeInformation.IsOSPlatform(OSPlatform.Linux));
    private static float[] Rand(int n, int seed)
    {
        var r = new Random(seed);
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float)(r.NextDouble() * 2 - 1);
        return a;
    }

    private static double MaxAbsErr(float[] got, double[] reference)
    {
        double e = 0;
        for (int i = 0; i < got.Length; i++) e = Math.Max(e, Math.Abs((double)got[i] - reference[i]));
        return e;
    }

    // C := relu?(A·B + bias?), row-major, double accumulation reference.
    private static double[] ScalarRef(float[] a, float[] b, int m, int n, int k, float[] bias, bool relu)
    {
        var c = new double[m * n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                double s = 0;
                for (int p = 0; p < k; p++) s += (double)a[i * k + p] * b[p * n + j];
                if (bias != null) s += bias[j];
                if (relu && s < 0) s = 0;
                c[i * n + j] = s;
            }
        return c;
    }

    public static TheoryData<int, int, int> Shapes() => new()
    {
        { 6, 16, 64 }, { 6, 8, 32 }, { 12, 32, 128 }, { 24, 48, 96 },
        { 48, 64, 256 }, { 64, 64, 128 }, { 96, 96, 200 }, { 128, 128, 64 },
        { 7, 8, 50 }, { 13, 24, 17 }, { 1, 16, 33 }, { 5, 40, 1 },
    };

    [Theory]
    [MemberData(nameof(Shapes))]
    public unsafe void Fp32_MatchesScalarReference(int m, int n, int k)
    {
        var a = Rand(m * k, 1); var b = Rand(k * n, 2); var c = new float[m * n];
        bool ok;
        fixed (float* pa = a, pb = b, pc = c)
            ok = JitGemmGenerator.TryRunFp32(pa, k, pb, n, pc, n, m, n, k);
        if (!HardwareSupportsJit)
        {
            // No AVX2/FMA or non-x64: the JIT path must report unsupported and decline so the caller
            // takes the managed kernel. (Asserts the fallback contract instead of silently passing.)
            Assert.False(JitGemmGenerator.IsSupported);
            Assert.False(ok);
            return;
        }
        Assert.True(JitGemmGenerator.IsSupported, "JIT must report supported on this AVX2/FMA x64 host");
        Assert.True(ok, $"JIT FP32 must fire for {m}x{n}x{k} (n%8==0)");
        Assert.True(MaxAbsErr(c, ScalarRef(a, b, m, n, k, null, false)) < 1e-3, "FP32 result must match scalar ref");
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public unsafe void Fp32_FusedBiasRelu_MatchesScalarReference(int m, int n, int k)
    {
        var a = Rand(m * k, 3); var b = Rand(k * n, 4); var bias = Rand(n, 5); var c = new float[m * n];
        bool ok;
        fixed (float* pa = a, pb = b, pc = c, pbias = bias)
            ok = JitGemmGenerator.TryRunFp32(pa, k, pb, n, pc, n, m, n, k, pbias, relu: true);
        if (!HardwareSupportsJit)
        {
            Assert.False(JitGemmGenerator.IsSupported);
            Assert.False(ok);
            return;
        }
        Assert.True(JitGemmGenerator.IsSupported, "JIT must report supported on this AVX2/FMA x64 host");
        Assert.True(ok, $"fused JIT must fire for {m}x{n}x{k}");
        Assert.True(MaxAbsErr(c, ScalarRef(a, b, m, n, k, bias, relu: true)) < 1e-3, "fused relu(A·B+bias) must match scalar ref");
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public unsafe void Fp64_MatchesScalarReference(int m, int n, int k)
    {
        var af = Rand(m * k, 6); var bf = Rand(k * n, 7);
        var a = Array.ConvertAll(af, x => (double)x);
        var b = Array.ConvertAll(bf, x => (double)x);
        var c = new double[m * n];
        bool ok;
        fixed (double* pa = a, pb = b, pc = c)
            ok = JitGemmGenerator.TryRunFp64(pa, k, pb, n, pc, n, m, n, k);
        if (!HardwareSupportsJit)
        {
            Assert.False(JitGemmGenerator.IsSupported);
            Assert.False(ok);
            return;
        }
        Assert.True(JitGemmGenerator.IsSupported, "JIT must report supported on this AVX2/FMA x64 host");
        if ((n & 3) != 0)
        {
            // FP64 lane is 4: partial-4 columns are out of the JIT envelope, so it must DECLINE
            // (return false) and let the managed path handle it — verify the decline, don't skip.
            Assert.False(ok, $"JIT FP64 must decline n%4!=0 ({m}x{n}x{k})");
            return;
        }
        Assert.True(ok, $"JIT FP64 must fire for {m}x{n}x{k} (n%4==0)");
        double e = 0;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                double s = 0;
                for (int p = 0; p < k; p++) s += a[i * k + p] * b[p * n + j];
                e = Math.Max(e, Math.Abs(c[i * n + j] - s));
            }
        Assert.True(e < 1e-9, "FP64 result must match scalar ref");
    }

    // ── #475 Phase 2: native BF16 path (vdpbf16ps) — encoding-verified here; correctness/perf on
    //    AVX-512-BF16 hardware or under Intel SDE (--verify-bf16gemm). ──────────────────────────

    [Fact]
    public void Bf16Microkernel_EmitsValidEncoding()
    {
        if (!HardwareSupportsJit)
        {
            // Non-x64 / no AVX2: the JIT path is unsupported; the x64 EVEX emitter is not exercised.
            Assert.False(JitGemmGenerator.IsSupported);
            return;
        }
        byte[] code = MachineCodeBf16Kernel.EmitGemmMicrokernelWindows();
        Assert.True(code.Length > 16, "BF16 microkernel must emit a non-trivial body");
        Assert.Equal(0xC3, code[^1]);          // ret
        Assert.Contains((byte)0x62, code);     // EVEX prefix — vdpbf16ps is raw EVEX (no .NET intrinsic)
    }

    /// <summary>
    /// The generator runs on one thread, so inside the thin-M box (a batch-64 linear layer) Gemm leaves the shape to
    /// the parallel direct kernel: [64,512]x[512,128] ran 90 us on the generator against 42 us there. Outside the box
    /// (32 rows) the generator still takes it. The strides are unusual so no other test's kernels match them. The
    /// stand-aside depends on the thread budget, a process-wide setting, so the test sets it (two threads) instead of
    /// reading whatever the machine or a concurrent test left: the class runs in the serial CpuParallelSettings
    /// collection, apart from every test that changes it.
    /// </summary>
    [Fact]
    public void Gemm_LeavesAThinMBatchShapeToTheParallelKernel()
    {
        const int k = 520, n = 120; // n inside the generator's n <= 128 bound
        if (!HardwareSupportsJit)
        {
            Assert.False(JitGemmGenerator.IsSupported);
            return;
        }
        int previous = AiDotNet.Tensors.Helpers.CpuParallelSettings.MaxDegreeOfParallelism;
        try
        {
            AiDotNet.Tensors.Helpers.CpuParallelSettings.MaxDegreeOfParallelism = 2;
            var b = Rand(k * n, 7);

            var aBatch = Rand(64 * k, 6); var cBatch = new float[64 * n];
            AiDotNet.Tensors.Engines.BlasManaged.BlasManaged.Gemm<float>(aBatch, k, false, b, n, false, cBatch, n, 64, n, k);
            Assert.True(MaxAbsErr(cBatch, ScalarRef(aBatch, b, 64, n, k, null, false)) < 1e-3, "batch-64 result must match scalar ref");
            Assert.False(JitGemmGenerator.HasKernelForStrides(k, n, n), "the generator ran a shape the parallel kernel serves");

            var aThin = Rand(32 * k, 8); var cThin = new float[32 * n];
            AiDotNet.Tensors.Engines.BlasManaged.BlasManaged.Gemm<float>(aThin, k, false, b, n, false, cThin, n, 32, n, k);
            Assert.True(MaxAbsErr(cThin, ScalarRef(aThin, b, 32, n, k, null, false)) < 1e-3, "32-row result must match scalar ref");
            Assert.True(JitGemmGenerator.HasKernelForStrides(k, n, n), "the generator must still take a 32-row GEMM");
        }
        finally
        {
            AiDotNet.Tensors.Helpers.CpuParallelSettings.MaxDegreeOfParallelism = previous;
        }
    }

    /// <summary>
    /// With one thread there is no parallel kernel to stand aside for, so the generator keeps the batch-64 shape it
    /// would otherwise leave. Its own strides, so the two-thread case above cannot have compiled them first.
    /// </summary>
    [Fact]
    public void Gemm_KeepsAThinMBatchShapeOnTheGeneratorWithOneThread()
    {
        const int k = 536, n = 112;
        if (!HardwareSupportsJit)
        {
            Assert.False(JitGemmGenerator.IsSupported);
            return;
        }
        int previous = AiDotNet.Tensors.Helpers.CpuParallelSettings.MaxDegreeOfParallelism;
        try
        {
            AiDotNet.Tensors.Helpers.CpuParallelSettings.MaxDegreeOfParallelism = 1;
            var b = Rand(k * n, 9);
            var a = Rand(64 * k, 10); var c = new float[64 * n];
            AiDotNet.Tensors.Engines.BlasManaged.BlasManaged.Gemm<float>(a, k, false, b, n, false, c, n, 64, n, k);
            Assert.True(MaxAbsErr(c, ScalarRef(a, b, 64, n, k, null, false)) < 1e-3, "batch-64 result must match scalar ref");
            Assert.True(JitGemmGenerator.HasKernelForStrides(k, n, n), "with one thread the generator must keep the shape");
        }
        finally
        {
            AiDotNet.Tensors.Helpers.CpuParallelSettings.MaxDegreeOfParallelism = previous;
        }
    }

    [Fact]
    public void Bf16_StaysOffUntilExplicitlyEnabled()
    {
        // vdpbf16ps faults (#UD) without AVX-512-BF16, so the JIT BF16 path must never auto-run.
        Assert.False(JitGemmGenerator.EnableBf16);
        var a = new ushort[16]; var b = new ushort[16]; var c = new float[4];
        Assert.False(JitGemmGenerator.TryRunBf16(a, b, c, 2, 8, 2));
    }
}
#endif
