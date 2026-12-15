using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Helpers;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics.X86;
using AiDotNet.Tensors.Engines.BlasManaged.Jit;
#endif

namespace AiDotNet.Tensors.Engines.BlasManaged;

/// <summary>The 16-bit storage format a reduced-precision GEMM reads.</summary>
internal enum ReducedPrecisionFormat
{
    BFloat16,
    Float16,
}

/// <summary>The kernel family that runs a reduced-precision GEMM.</summary>
internal enum ReducedPrecisionKernelKind
{
    /// <summary>Managed scalar loops: no x64 AVX2, no dynamic code, or a .NET Framework / .NET Standard build.</summary>
    Portable,
    /// <summary>AVX2 + FMA 6×16 machine kernel; BF16 widened by shift, FP16 by F16C.</summary>
    Avx2,
    /// <summary>AVX-512 6×32 machine kernel: VDPBF16PS for BF16, AVX-512F VCVTPH2PS + FMA for FP16.</summary>
    Avx512,
    /// <summary>AMX-BF16 32×32 tile kernel.</summary>
    Amx,
}

/// <summary>
/// The CPU features the reduced-precision kernels use, read once from CPUID, XGETBV and the runtime.
/// </summary>
internal static class ReducedPrecisionIsa
{
    internal static readonly bool X64;
    internal static readonly bool DynamicCode;
    internal static readonly bool Avx2Fma;
    internal static readonly bool F16c;
    internal static readonly bool Avx512F;
    internal static readonly bool Avx512Bf16;
    internal static readonly bool Avx512Fp16;
    internal static readonly bool AmxBf16Cpu;
    /// <summary>XCR0 enables the tile configuration and tile data state (read passively; no permission request).</summary>
    internal static readonly bool AmxOsEnabled;

    static ReducedPrecisionIsa()
    {
#if NET5_0_OR_GREATER
        X64 = RuntimeInformation.ProcessArchitecture == Architecture.X64;
        DynamicCode = NativeAotDetector.IsDynamicCodeSupported;
        if (!X64 || !X86Base.IsSupported) return;
        Avx2Fma = Avx2.IsSupported && Fma.IsSupported;
        var leaf0 = X86Base.CpuId(0, 0);
        int maxLeaf = leaf0.Eax;
        var leaf1 = X86Base.CpuId(1, 0);
        F16c = Avx.IsSupported && (leaf1.Ecx & (1 << 29)) != 0;
        if (maxLeaf < 7) return;
        var leaf7 = X86Base.CpuId(7, 0);
        bool osxsave = (leaf1.Ecx & (1 << 27)) != 0;
        uint? xcr0 = osxsave && DynamicCode ? ReadXcr0() : null;
        // AVX-512F in CPUID and the OS saving opmask + ZMM state (XCR0 bits 1, 2, 5, 6, 7). XCR0 is read directly so
        // the kernels follow the CPU, including one Intel SDE emulates; without dynamic code to run XGETBV the
        // runtime's own OS-aware check stands in.
        const uint avx512State = 0xE6;
        bool avx512Os = xcr0 is { } bits ? (bits & avx512State) == avx512State
#if NET8_0_OR_GREATER
            : System.Runtime.Intrinsics.X86.Avx512F.IsSupported;
#else
            : false;
#endif
        Avx512F = Avx2Fma && (leaf7.Ebx & (1 << 16)) != 0 && avx512Os;
        if (leaf7.Eax >= 1)
            Avx512Bf16 = Avx512F && (X86Base.CpuId(7, 1).Eax & (1 << 5)) != 0;
        Avx512Fp16 = Avx512F && (leaf7.Edx & (1 << 23)) != 0;
        AmxBf16Cpu = (leaf7.Edx & (1 << 22)) != 0 && (leaf7.Edx & (1 << 24)) != 0;
        const uint tileState = (1u << 17) | (1u << 18);
        AmxOsEnabled = AmxBf16Cpu && xcr0 is { } tiles && (tiles & tileState) == tileState
            && (RuntimeInformation.IsOSPlatform(OSPlatform.Linux) || RuntimeInformation.IsOSPlatform(OSPlatform.Windows));
#endif
    }

#if NET5_0_OR_GREATER
    private static unsafe uint? ReadXcr0()
    {
        using var mem = ExecutableMemory.TryAllocate(MachineCodeReducedPrecisionKernel.EmitXgetbv0());
        if (mem is null || mem.Pointer == IntPtr.Zero) return null;
        return ((delegate* unmanaged<uint>)mem.Pointer)();
    }

    private const long SysArchPrctl = 158;          // x86-64 syscall number of arch_prctl
    private const long ArchReqXcompPerm = 0x1023;   // ARCH_REQ_XCOMP_PERM
    private const long XfeatureXtileData = 18;      // XFEATURE_XTILEDATA

    // Linux grants the AMX tile-data state per process on request; Windows enables it for every process that uses it.
    // The request enlarges the process's signal frames, so it is made only when an AMX GEMM is about to run.
    private static readonly Lazy<bool> TilePermission = new(() =>
    {
        if (!RuntimeInformation.IsOSPlatform(OSPlatform.Linux)) return true;
        try { return syscall(SysArchPrctl, ArchReqXcompPerm, XfeatureXtileData) == 0; }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException) { return false; }
    });

    [DllImport("libc", SetLastError = true)]
    private static extern long syscall(long number, long arg1, long arg2);
#endif

    /// <summary>The CPU (AMX-BF16 + AMX-TILE) and OS (XCR0 tile state) support AMX. Passive: requests nothing.</summary>
    internal static bool AmxSupported => AmxBf16Cpu && AmxOsEnabled && X64 && DynamicCode;

    /// <summary>
    /// The AMX kernel may run in this process: <see cref="AmxSupported"/> and, on Linux, the tile-data permission
    /// granted. The first read requests that permission, so only code about to run (or select) an AMX GEMM reads it.
    /// </summary>
    internal static bool Amx
    {
        get
        {
#if NET5_0_OR_GREATER
            return AmxSupported && TilePermission.Value;
#else
            return false;
#endif
        }
    }
}

/// <summary>
/// Reduced-precision CPU GEMM: <c>C = A·B</c> with A and B stored as BF16 or FP16 and every product
/// accumulated in FP32. Strides express A·B, A·Bᵀ and Aᵀ·B without a transpose copy.
/// </summary>
/// <remarks>
/// <para>The kernel is chosen at run time from the detected ISA: AMX-BF16, then AVX-512 (VDPBF16PS for BF16,
/// VCVTPH2PS + FMA for FP16), then AVX2 + FMA (BF16 widened in registers by a shift, FP16 by F16C), then a
/// managed loop. AVX-512-FP16 arithmetic accumulates in FP16, so the FP16 kernel uses the FP32-accumulating
/// AVX-512F route on those CPUs.</para>
/// <para>Each output accumulates its K products in order. The product of two BF16 or two FP16 values is exact in FP32
/// unless it overflows or underflows FP32, so in that range the AVX2, AVX-512 and managed kernels (the managed loop
/// rounds each product before adding it, the FMA kernels fuse it) give the same bits (VDPBF16PS adds the high pair
/// element first, and the packing puts the earlier K step there). A product that overflows or underflows FP32 on its
/// own can differ between the fused and unfused paths.</para>
/// <para>AVX-512-BF16 and AMX treat BF16 subnormal inputs as zero and flush subnormal results regardless of MXCSR,
/// like other native BF16 GEMMs; AMX also sums each K pair in its own order and runs only for products of at least
/// 64 in each dimension.</para>
/// </remarks>
internal static unsafe class ReducedPrecisionGemm
{
    private const int Kc = 256;
    // K rows packed per pass, and the packed-B budget (16-bit words, 32 MiB) that bounds the column chunk.
    private const int KChunk = Kc * 16;
    private const long PackedBudgetWords = 1L << 24;
    private const long ParallelWork = 64L * 64 * 64;
    internal const int AmxMinDimension = 64;

    // ── Conversions ────────────────────────────────────────────────────────────────────────

    /// <summary>FP32 to BF16 bits, round to nearest even; NaN stays NaN (quieted).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static ushort ToBFloat16Bits(float value)
    {
        uint raw = *(uint*)&value;
        if ((raw & 0x7fffffffu) > 0x7f800000u) return (ushort)((raw | 0x00400000u) >> 16);
        return (ushort)((raw + 0x7fffu + ((raw >> 16) & 1u)) >> 16);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float BFloat16BitsToSingle(ushort bits)
    {
        uint raw = (uint)bits << 16;
        return *(float*)&raw;
    }

    /// <summary>FP32 to IEEE binary16 bits, round to nearest even, overflow to infinity, NaN to quiet NaN.</summary>
    internal static ushort ToHalfBits(float value)
    {
        uint f = *(uint*)&value;
        uint sign = f & 0x80000000u;
        f ^= sign;
        uint o;
        if (f >= (127u + 16u) << 23) o = f > 0x7f800000u ? 0x7e00u : 0x7c00u;
        else if (f < 113u << 23)
        {
            uint magicBits = 126u << 23; // 0.5f: its ulp is the smallest FP16 subnormal
            float fv = *(float*)&f + *(float*)&magicBits;
            o = *(uint*)&fv - magicBits;
        }
        else
        {
            uint odd = (f >> 13) & 1u;
            f += unchecked((uint)((15 - 127) << 23)) + 0xfffu + odd;
            o = f >> 13;
        }
        return (ushort)(o | (sign >> 16));
    }

    internal static float HalfBitsToSingle(ushort bits)
    {
        uint sign = (uint)(bits & 0x8000) << 16;
        uint exponent = (uint)(bits >> 10) & 0x1fu;
        uint mantissa = bits & 0x3ffu;
        uint raw;
        if (exponent == 0x1f) raw = sign | 0x7f800000u | (mantissa << 13);
        else if (exponent != 0) raw = sign | ((exponent + 112u) << 23) | (mantissa << 13);
        else
        {
            float magnitude = mantissa * (1f / 16777216f);
            return sign != 0 ? -magnitude : magnitude;
        }
        return *(float*)&raw;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float Widen(ReducedPrecisionFormat format, ushort bits)
        => format == ReducedPrecisionFormat.BFloat16 ? BFloat16BitsToSingle(bits) : HalfTable[bits];

    private static float[]? _halfTable;
    private static float[] HalfTable => _halfTable ?? InitHalfTable();
    private static float[] InitHalfTable()
    {
        var table = new float[65536];
        for (int i = 0; i < table.Length; i++) table[i] = HalfBitsToSingle((ushort)i);
        return _halfTable = table;
    }

    /// <summary>Rounds FP32 values to the 16-bit format (round to nearest even).</summary>
    internal static void Convert(ReducedPrecisionFormat format, ReadOnlySpan<float> source, Span<ushort> destination)
    {
        if (destination.Length < source.Length) throw new ArgumentException("Destination is shorter than the source.");
        const int chunk = 1 << 16;
        if (source.Length >= 4 * chunk && Environment.ProcessorCount > 1)
        {
            fixed (float* s = source)
            fixed (ushort* d = destination)
            {
                float* sp = s;
                ushort* dp = d;
                int length = source.Length;
                Parallel.For(0, Blocks(length, chunk), block =>
                {
                    int start = block * chunk, count = Math.Min(chunk, length - start);
                    ConvertRange(format, new ReadOnlySpan<float>(sp + start, count), new Span<ushort>(dp + start, count));
                });
            }
            return;
        }
        ConvertRange(format, source, destination);
    }

    private static void ConvertRange(ReducedPrecisionFormat format, ReadOnlySpan<float> source, Span<ushort> destination)
    {
        int i = 0;
        if (format == ReducedPrecisionFormat.BFloat16)
        {
#if NET8_0_OR_GREATER
            if (System.Numerics.Vector.IsHardwareAccelerated)
            {
                var bits = MemoryMarshal.Cast<float, uint>(source);
                var ones = new System.Numerics.Vector<uint>(1u);
                var bias = new System.Numerics.Vector<uint>(0x7fffu);
                var magnitude = new System.Numerics.Vector<uint>(0x7fffffffu);
                var infinity = new System.Numerics.Vector<uint>(0x7f800000u);
                var quietNaN = new System.Numerics.Vector<uint>(0x00400000u);
                int width = System.Numerics.Vector<uint>.Count;
                for (; i <= source.Length - 2 * width; i += 2 * width)
                {
                    var lo = Round(new System.Numerics.Vector<uint>(bits.Slice(i)));
                    var hi = Round(new System.Numerics.Vector<uint>(bits.Slice(i + width)));
                    System.Numerics.Vector.Narrow(lo, hi).CopyTo(destination.Slice(i));
                }

                System.Numerics.Vector<uint> Round(System.Numerics.Vector<uint> raw)
                {
                    var rounded = raw + bias + ((raw >> 16) & ones);
                    var nan = System.Numerics.Vector.GreaterThan(raw & magnitude, infinity);
                    return System.Numerics.Vector.ConditionalSelect(nan, raw | quietNaN, rounded) >> 16;
                }
            }
#endif
            for (; i < source.Length; i++) destination[i] = ToBFloat16Bits(source[i]);
            return;
        }
#if NET5_0_OR_GREATER
        var cvt = ReducedPrecisionIsa.F16c && source.Length >= 8 ? F16cConverter() : null;
        if (cvt != null)
        {
            int blocks = source.Length / 8;
            fixed (float* s = source)
            fixed (ushort* d = destination)
                ConvertF16c(cvt, s, d, blocks);
            i = blocks * 8;
        }
#endif
        for (; i < source.Length; i++) destination[i] = ToHalfBits(source[i]);
    }

    // ── Kernel selection ───────────────────────────────────────────────────────────────────

    /// <summary>The kernel <see cref="Gemm"/> uses for a product of this format and shape on this machine.</summary>
    internal static ReducedPrecisionKernelKind Select(ReducedPrecisionFormat format, int m, int n, int k)
    {
        if (format == ReducedPrecisionFormat.BFloat16 && ReducedPrecisionIsa.Amx
            && m >= AmxMinDimension && n >= AmxMinDimension && k >= AmxMinDimension && IsAvailable(ReducedPrecisionKernelKind.Amx, format))
            return ReducedPrecisionKernelKind.Amx;
        return BestVectorKernel(format);
    }

    /// <summary>The best non-tile kernel for the format on this machine.</summary>
    internal static ReducedPrecisionKernelKind BestVectorKernel(ReducedPrecisionFormat format)
    {
        if (IsAvailable(ReducedPrecisionKernelKind.Avx512, format)) return ReducedPrecisionKernelKind.Avx512;
        if (IsAvailable(ReducedPrecisionKernelKind.Avx2, format)) return ReducedPrecisionKernelKind.Avx2;
        return ReducedPrecisionKernelKind.Portable;
    }

    /// <summary>Whether the kernel runs on this machine (ISA present and its machine code emitted).</summary>
    internal static bool IsAvailable(ReducedPrecisionKernelKind kind, ReducedPrecisionFormat format)
    {
#if NET5_0_OR_GREATER
        bool isa = kind switch
        {
            ReducedPrecisionKernelKind.Portable => true,
            ReducedPrecisionKernelKind.Avx2 => ReducedPrecisionIsa.Avx2Fma
                && (format == ReducedPrecisionFormat.BFloat16 || ReducedPrecisionIsa.F16c),
            ReducedPrecisionKernelKind.Avx512 => format == ReducedPrecisionFormat.BFloat16
                ? ReducedPrecisionIsa.Avx512Bf16 : ReducedPrecisionIsa.Avx512F,
            ReducedPrecisionKernelKind.Amx => format == ReducedPrecisionFormat.BFloat16 && ReducedPrecisionIsa.Amx,
            _ => false,
        };
        if (!isa) return false;
        return kind == ReducedPrecisionKernelKind.Portable
            || (ReducedPrecisionIsa.X64 && ReducedPrecisionIsa.DynamicCode && Kernel(kind, format) != null);
#else
        return kind == ReducedPrecisionKernelKind.Portable;
#endif
    }

#if NET5_0_OR_GREATER
    private static readonly object EmitLock = new();
    private static readonly ExecutableMemory?[] Kernels = new ExecutableMemory?[8];
    private static readonly bool[] Emitted = new bool[8];
    private static ExecutableMemory? _f16cConverter;
    private static bool _f16cEmitted;

    private static void ConvertF16c(delegate* unmanaged<float*, ushort*, nint, void> fn, [ReadOnlyOperand] float* source,
        ushort* destination, nint blocks) => fn(source, destination, blocks);

    private static delegate* unmanaged<float*, ushort*, nint, void> F16cConverter()
    {
        if (!Volatile.Read(ref _f16cEmitted))
        {
            lock (EmitLock)
            {
                if (!_f16cEmitted)
                {
                    if (ReducedPrecisionIsa.X64 && ReducedPrecisionIsa.DynamicCode)
                        _f16cConverter = ExecutableMemory.TryAllocate(MachineCodeReducedPrecisionKernel.EmitF16cConvert(IsWindows));
                    Volatile.Write(ref _f16cEmitted, true);
                }
            }
        }
        var mem = _f16cConverter;
        return mem is null || mem.Pointer == IntPtr.Zero ? null : (delegate* unmanaged<float*, ushort*, nint, void>)mem.Pointer;
    }

    private static bool IsWindows => RuntimeInformation.IsOSPlatform(OSPlatform.Windows);

    private static delegate* unmanaged<void*, void*, float*, nint, void> Kernel(ReducedPrecisionKernelKind kind, ReducedPrecisionFormat format)
    {
        int slot = (int)kind * 2 + (int)format;
        if (!Volatile.Read(ref Emitted[slot]))
        {
            lock (EmitLock)
            {
                if (!Emitted[slot])
                {
                    bool fp16 = format == ReducedPrecisionFormat.Float16;
                    byte[]? code = kind switch
                    {
                        ReducedPrecisionKernelKind.Avx2 => MachineCodeReducedPrecisionKernel.EmitAvx2(fp16, IsWindows),
                        ReducedPrecisionKernelKind.Avx512 => MachineCodeReducedPrecisionKernel.EmitAvx512(fp16, IsWindows),
                        ReducedPrecisionKernelKind.Amx when !fp16 => MachineCodeReducedPrecisionKernel.EmitAmx(IsWindows),
                        _ => null,
                    };
                    if (code is not null) Kernels[slot] = ExecutableMemory.TryAllocate(code);
                    Volatile.Write(ref Emitted[slot], true);
                }
            }
        }
        var mem = Kernels[slot];
        return mem is null || mem.Pointer == IntPtr.Zero ? null : (delegate* unmanaged<void*, void*, float*, nint, void>)mem.Pointer;
    }
#endif

    // ── GEMM ──────────────────────────────────────────────────────────────────────────────

    /// <summary>
    /// <c>C[m×n] = op(A)·op(B)</c> over 16-bit storage. With <paramref name="transA"/> false A is stored [m, k],
    /// otherwise [k, m]; with <paramref name="transB"/> false B is stored [k, n], otherwise [n, k]. C is
    /// row-major [m, n] and is overwritten.
    /// </summary>
    internal static void Gemm(ReducedPrecisionFormat format, ReadOnlySpan<ushort> a, bool transA,
        ReadOnlySpan<ushort> b, bool transB, Span<float> c, int m, int n, int k,
        ReducedPrecisionKernelKind? kind = null)
    {
        if (m < 0 || n < 0 || k < 0) throw new ArgumentOutOfRangeException(nameof(m), "Dimensions must be non-negative.");
        if (a.Length < (long)m * k || b.Length < (long)k * n || c.Length < (long)m * n)
            throw new ArgumentException("A, B or C is smaller than its shape.");
        fixed (ushort* pa = a)
        fixed (ushort* pb = b)
        fixed (float* pc = c)
            Gemm(format, pa, transA ? 1 : k, transA ? m : 1, pb, transB ? 1 : n, transB ? k : 1, pc, n, m, n, k, kind);
    }

    /// <summary>
    /// Strided form: A[i, p] = <paramref name="a"/>[i·rsA + p·csA], B[p, j] = <paramref name="b"/>[p·rsB + j·csB],
    /// C[i, j] = <paramref name="c"/>[i·ldc + j] (overwritten).
    /// </summary>
    internal static void Gemm(ReducedPrecisionFormat format, [ReadOnlyOperand] ushort* a, long rsA, long csA,
        [ReadOnlyOperand] ushort* b, long rsB, long csB, float* c, long ldc, int m, int n, int k,
        ReducedPrecisionKernelKind? kind = null)
    {
        if (m == 0 || n == 0) return;
        var selected = kind ?? Select(format, m, n, k);
        if (!IsAvailable(selected, format))
            throw new PlatformNotSupportedException($"The {selected} {format} kernel is not available on this machine.");
        if (k == 0)
        {
            for (int i = 0; i < m; i++) new Span<float>(c + i * ldc, n).Clear();
            return;
        }
        var g = Geometry.For(selected, format);
#if NET5_0_OR_GREATER
        if (selected != ReducedPrecisionKernelKind.Portable)
        {
            // Bound the packed-B workspace: column chunks × K chunks of at most PackedBudgetWords words. Each column
            // range accumulates its K chunks in order, so the result equals one pass over K.
            int kChunk = Math.Min(k, KChunk);
            int allColumns = Blocks(n, g.Nr) * g.Nr;
            int colChunk = (int)Math.Min(allColumns, Math.Max(g.Nr, PackedBudgetWords / kChunk / g.Nr * g.Nr));
            // Advance by the chunk just done (never past n or k), so the loops cannot wrap near int.MaxValue.
            for (int j0 = 0, cols; j0 < n; j0 += cols)
            {
                cols = Math.Min(colChunk, n - j0);
                for (int k0 = 0, depth; k0 < k; k0 += depth)
                {
                    depth = Math.Min(KChunk, k - k0);
                    RunMachineChunk(format, selected, g, a + k0 * csA, rsA, csA, b + k0 * rsB + j0 * csB, rsB, csB,
                        c + j0, ldc, m, cols, depth, accumulate: k0 > 0);
                }
            }
            return;
        }
#endif
        bool parallel = (long)m * n * k >= ParallelWork && Environment.ProcessorCount > 1;
        int mc = g.Mr * 16;
        int nc = Blocks(n, g.Nr) * g.Nr;
        if (parallel)
            while (Blocks(m, mc) * Blocks(n, nc) < Environment.ProcessorCount && mc > g.Mr) mc = Math.Max(g.Mr, mc / 2 / g.Mr * g.Mr);
        int nBlocks = Blocks(n, nc);
        var job = new Job(format, selected, g, a, rsA, csA, b, rsB, csB, c, ldc, m, n, k, mc, nc, accumulate: false);
        RunTasks(job, Blocks(m, mc) * nBlocks, nBlocks, parallel);
    }

#if NET5_0_OR_GREATER
    private static void RunMachineChunk(ReducedPrecisionFormat format, ReducedPrecisionKernelKind selected, Geometry g,
        [ReadOnlyOperand] ushort* a, long rsA, long csA, [ReadOnlyOperand] ushort* b, long rsB, long csB,
        float* c, long ldc, int m, int n, int k, bool accumulate)
    {
        int threads = Math.Max(1, Environment.ProcessorCount);
        bool parallel = (long)m * n * k >= ParallelWork && threads > 1;
        // Row blocks share the packed B; split rows first (A packing repeats per column block), then columns.
        int mc = g.Mr * (selected == ReducedPrecisionKernelKind.Amx ? 4 : 16);
        int nc = Blocks(n, g.Nr) * g.Nr;
        if (parallel)
        {
            int minMc = selected == ReducedPrecisionKernelKind.Amx ? g.Mr : g.Mr * 2;
            while (Blocks(m, mc) < threads && mc > minMc) mc = Math.Max(minMc, mc / 2 / g.Mr * g.Mr);
            while (Blocks(m, mc) * Blocks(n, nc) < threads && nc > 4 * g.Nr) nc = Math.Max(4 * g.Nr, nc / 2 / g.Nr * g.Nr);
        }
        int mBlocks = Blocks(m, mc), nBlocks = Blocks(n, nc), tasks = mBlocks * nBlocks;
        var job = new Job(format, selected, g, a, rsA, csA, b, rsB, csB, c, ldc, m, n, k, mc, nc, accumulate);
        var packedB = System.Buffers.ArrayPool<ushort>.Shared.Rent(job.PackedBWords);
        try
        {
            fixed (ushort* pb = packedB)
            {
                job.PackedB = pb;
                int panels = Blocks(n, g.Nr) * Blocks(k, Kc);
                if (parallel) Parallel.For(0, panels, job.PackBPanel);
                else for (int panel = 0; panel < panels; panel++) job.PackBPanel(panel);
                RunTasks(job, tasks, nBlocks, parallel);
            }
        }
        finally
        {
            System.Buffers.ArrayPool<ushort>.Shared.Return(packedB);
        }
    }
#endif

    private static void RunTasks(Job job, int tasks, int nBlocks, bool parallel)
    {
        if (!parallel || tasks == 1)
        {
            for (int t = 0; t < tasks; t++) job.Run(t, nBlocks);
            return;
        }
        Parallel.For(0, tasks, t => job.Run(t, nBlocks));
    }

    private static int Blocks(int size, int block) => (size + block - 1) / block;

    private readonly struct Geometry
    {
        internal readonly int Mr, Nr, KStep, Unroll;
        internal readonly bool PairPacked;
        private Geometry(int mr, int nr, int kStep, bool pairPacked, int unroll = 1)
        { Mr = mr; Nr = nr; KStep = kStep; PairPacked = pairPacked; Unroll = unroll; }

        /// <summary>Packed K steps for <paramref name="kc"/> rows: a multiple of the kernel's unroll, zero-padded.</summary>
        internal int Steps(int kc) => Blocks(kc, KStep * Unroll) * Unroll;

        internal static Geometry For(ReducedPrecisionKernelKind kind, ReducedPrecisionFormat format) => kind switch
        {
#if NET5_0_OR_GREATER
            ReducedPrecisionKernelKind.Avx2 => new(MachineCodeReducedPrecisionKernel.Avx2Mr, MachineCodeReducedPrecisionKernel.Avx2Nr, 1, false,
                MachineCodeReducedPrecisionKernel.Unroll),
            ReducedPrecisionKernelKind.Avx512 => format == ReducedPrecisionFormat.BFloat16
                ? new(MachineCodeReducedPrecisionKernel.Avx512Mr, MachineCodeReducedPrecisionKernel.Avx512Nr, 2, true,
                    MachineCodeReducedPrecisionKernel.Unroll)
                : new(MachineCodeReducedPrecisionKernel.Avx512Mr, MachineCodeReducedPrecisionKernel.Avx512Nr, 1, false,
                    MachineCodeReducedPrecisionKernel.Unroll),
            ReducedPrecisionKernelKind.Amx => new(MachineCodeReducedPrecisionKernel.AmxMr, MachineCodeReducedPrecisionKernel.AmxNr,
                MachineCodeReducedPrecisionKernel.AmxK, false),
#endif
            _ => new(8, 64, 1, false),
        };
    }

    /// <summary>Per-thread packing buffers, reused across GEMM calls on the same thread.</summary>
    private static class Scratch
    {
        [ThreadStatic] private static float[]? t_panel;
        [ThreadStatic] private static float[]? t_tile;

        internal static float[] Panel(int length) => Get(ref t_panel, length);
        internal static float[] Tile(int length) => Get(ref t_tile, length);

        private static float[] Get(ref float[]? slot, int length)
        {
            if (slot is { } existing && existing.Length >= length) return existing;
            return slot = new float[Math.Max(length, 1024)];
        }
    }

    private sealed class Job
    {
        private readonly ReducedPrecisionFormat _format;
        private readonly ReducedPrecisionKernelKind _kind;
        private readonly Geometry _g;
        [ReadOnlyOperand] private readonly ushort* _a;
        [ReadOnlyOperand] private readonly ushort* _b;
        private readonly long _rsA, _csA, _rsB, _csB, _ldc;
        private readonly float* _c;
        private readonly int _m, _n, _k, _mc, _nc;
        // C already holds the earlier K chunks of this product: load it instead of starting from zero.
        private readonly bool _accumulate;
        private readonly int _nPanels, _bPanelWords;

#if NET5_0_OR_GREATER
        /// <summary>B packed once for every K block and NR panel: [kBlock][panel][bPanelWords].</summary>
        internal ushort* PackedB;
        internal int PackedBWords => checked(Blocks(_k, Kc) * _nPanels * _bPanelWords);
#endif

        internal Job(ReducedPrecisionFormat format, ReducedPrecisionKernelKind kind, Geometry g, [ReadOnlyOperand] ushort* a,
            long rsA, long csA, [ReadOnlyOperand] ushort* b, long rsB, long csB, float* c, long ldc, int m, int n, int k, int mc, int nc,
            bool accumulate)
        {
            _accumulate = accumulate;
            _format = format; _kind = kind; _g = g; _a = a; _rsA = rsA; _csA = csA; _b = b; _rsB = rsB; _csB = csB;
            _c = c; _ldc = ldc; _m = m; _n = n; _k = k; _mc = mc; _nc = nc;
            _nPanels = Blocks(n, g.Nr);
            _bPanelWords = g.Steps(Math.Min(Kc, k)) * g.KStep * g.Nr;
        }


        internal void Run(int task, int nBlocks)
        {
            int i0 = task / nBlocks * _mc, j0 = task % nBlocks * _nc;
            int rows = Math.Min(_mc, _m - i0), cols = Math.Min(_nc, _n - j0);
            if (_kind == ReducedPrecisionKernelKind.Portable) { RunPortable(i0, rows, j0, cols); return; }
#if NET5_0_OR_GREATER
            RunMachine(i0, rows, j0, cols);
#endif
        }

        private void RunPortable(int i0, int rows, int j0, int cols)
        {
            var bRow = Scratch.Panel(cols);
            for (int i = i0; i < i0 + rows; i++)
                for (int j = j0; j < j0 + cols; j++) _c[i * _ldc + j] = 0f;
            for (int p = 0; p < _k; p++)
            {
                ushort* bp = _b + p * _rsB;
                for (int j = 0; j < cols; j++) bRow[j] = Widen(_format, bp[(j0 + j) * _csB]);
                for (int i = i0; i < i0 + rows; i++)
                {
                    float av = Widen(_format, _a[i * _rsA + p * _csA]);
                    float* crow = _c + i * _ldc + j0;
                    for (int j = 0; j < cols; j++) crow[j] += av * bRow[j];
                }
            }
        }

#if NET5_0_OR_GREATER
        internal void PackBPanel(int index)
        {
            int kBlock = index / _nPanels, panel = index % _nPanels;
            int p0 = kBlock * Kc, kc = Math.Min(Kc, _k - p0);
            int j = panel * _g.Nr;
            PackB(PackedB + (long)index * _bPanelWords, p0, kc, _g.Steps(kc), j, Math.Min(_g.Nr, _n - j));
        }

        private void RunMachine(int i0, int rows, int j0, int cols)
        {
            var fn = Kernel(_kind, _format);
            int mr = _g.Mr, nr = _g.Nr, step = _g.KStep;
            int mPanels = Blocks(rows, mr), nPanels = Blocks(cols, nr), firstPanel = j0 / nr;
            int stepsMax = _g.Steps(Math.Min(Kc, _k));
            bool amx = _kind == ReducedPrecisionKernelKind.Amx;
            int aPanelFloats = amx ? stepsMax * mr * step / 2 : stepsMax * mr;
            var aPack = Scratch.Panel(mPanels * aPanelFloats);
            int cOffset = amx ? MachineCodeReducedPrecisionKernel.AmxConfigBytes / 4 : 0;
            var cTile = Scratch.Tile(cOffset + mr * nr);
            fixed (float* pa = aPack)
            fixed (float* pc = cTile)
            {
                if (amx)
                {
                    var cfg = MachineCodeReducedPrecisionKernel.AmxTileConfig();
                    Marshal.Copy(cfg, 0, (IntPtr)pc, cfg.Length);
                }
                float* tile = pc + cOffset;
                for (int p0 = 0, kBlock = 0; p0 < _k; p0 += Kc, kBlock++)
                {
                    int kc = Math.Min(Kc, _k - p0);
                    int steps = _g.Steps(kc);
                    for (int ip = 0; ip < mPanels; ip++)
                        PackA(pa + ip * aPanelFloats, p0, kc, steps, i0 + ip * mr, Math.Min(mr, rows - ip * mr));
                    ushort* blockB = PackedB + (long)kBlock * _nPanels * _bPanelWords;
                    for (int jp = 0; jp < nPanels; jp++)
                    {
                        int jj = j0 + jp * nr, nCols = Math.Min(nr, cols - jp * nr);
                        ushort* panelB = blockB + (long)(firstPanel + jp) * _bPanelWords;
                        for (int ip = 0; ip < mPanels; ip++)
                        {
                            int ii = i0 + ip * mr, nRows = Math.Min(mr, rows - ip * mr);
                            for (int r = 0; r < mr; r++)
                            {
                                float* trow = tile + r * nr;
                                if ((p0 == 0 && !_accumulate) || r >= nRows) new Span<float>(trow, nr).Clear();
                                else
                                {
                                    float* crow = _c + (ii + r) * _ldc + jj;
                                    for (int j = 0; j < nCols; j++) trow[j] = crow[j];
                                    for (int j = nCols; j < nr; j++) trow[j] = 0f;
                                }
                            }
                            fn(pa + ip * aPanelFloats, panelB, amx ? pc : tile, steps / _g.Unroll);
                            for (int r = 0; r < nRows; r++)
                            {
                                float* trow = tile + r * nr, crow = _c + (ii + r) * _ldc + jj;
                                for (int j = 0; j < nCols; j++) crow[j] = trow[j];
                            }
                        }
                    }
                }
            }
        }

        // A panel for rows [i, i + nRows) and K [p0, p0 + kc); rows past nRows and K past kc are zero.
        private void PackA(float* dst, int p0, int kc, int steps, int i, int nRows)
        {
            int mr = _g.Mr;
            if (_kind == ReducedPrecisionKernelKind.Amx)
            {
                // [step][AmxMr rows][AmxK k] BF16.
                const int depth = MachineCodeReducedPrecisionKernel.AmxK;
                ushort* d = (ushort*)dst;
                for (int s = 0; s < steps; s++)
                    for (int r = 0; r < mr; r++)
                    {
                        ushort* drow = d + (s * mr + r) * depth;
                        for (int q = 0; q < depth; q++)
                        {
                            int p = s * depth + q;
                            drow[q] = r < nRows && p < kc ? _a[(i + r) * _rsA + (p0 + p) * _csA] : (ushort)0;
                        }
                    }
                return;
            }
            if (_g.PairPacked)
            {
                // [pair][mr] of (A[k] << 16 | A[k + 1]).
                uint* d = (uint*)dst;
                for (int s = 0; s < steps; s++)
                    for (int r = 0; r < mr; r++)
                    {
                        uint hi = 0, lo = 0;
                        if (r < nRows)
                        {
                            ushort* row = _a + (i + r) * _rsA;
                            int p = 2 * s;
                            if (p < kc) hi = row[(p0 + p) * _csA];
                            if (p + 1 < kc) lo = row[(p0 + p + 1) * _csA];
                        }
                        d[s * mr + r] = (hi << 16) | lo;
                    }
                return;
            }
            // [k][mr] FP32.
            for (int r = 0; r < mr; r++)
            {
                if (r >= nRows)
                {
                    for (int p = 0; p < steps; p++) dst[p * mr + r] = 0f;
                    continue;
                }
                ushort* row = _a + (i + r) * _rsA + p0 * _csA;
                for (int p = 0; p < kc; p++) dst[p * mr + r] = Widen(_format, row[p * _csA]);
                for (int p = kc; p < steps; p++) dst[p * mr + r] = 0f;
            }
        }

        // B panel for columns [j, j + nCols) and K [p0, p0 + kc); columns past nCols and K past kc are zero.
        private void PackB(ushort* dst, int p0, int kc, int steps, int j, int nCols)
        {
            int nr = _g.Nr;
            if (_kind == ReducedPrecisionKernelKind.Amx)
            {
                // [step][half][pairs][cols][2]: column c of half h is j + cols·h + c (VNNI layout of one B tile).
                const int pairs = MachineCodeReducedPrecisionKernel.AmxTileRows;
                const int tileCols = MachineCodeReducedPrecisionKernel.AmxTileCols;
                const int halves = MachineCodeReducedPrecisionKernel.AmxNr / tileCols;
                const int depth = MachineCodeReducedPrecisionKernel.AmxK;
                for (int s = 0; s < steps; s++)
                    for (int h = 0; h < halves; h++)
                        for (int pr = 0; pr < pairs; pr++)
                        {
                            ushort* drow = dst + ((s * halves + h) * pairs + pr) * tileCols * 2;
                            for (int e = 0; e < 2; e++)
                            {
                                int p = s * depth + 2 * pr + e;
                                ushort* brow = _b + (p0 + p) * _rsB;
                                for (int col = 0; col < tileCols; col++)
                                {
                                    int cc = h * tileCols + col;
                                    drow[col * 2 + e] = p < kc && cc < nCols ? brow[(j + cc) * _csB] : (ushort)0;
                                }
                            }
                        }
                return;
            }
            if (_g.PairPacked)
            {
                uint* d = (uint*)dst;
                for (int s = 0; s < steps; s++)
                {
                    int p = 2 * s;
                    ushort* r0 = _b + (p0 + p) * _rsB;
                    ushort* r1 = p + 1 < kc ? r0 + _rsB : null;
                    for (int cc = 0; cc < nr; cc++)
                    {
                        uint hi = 0, lo = 0;
                        if (cc < nCols && p < kc)
                        {
                            hi = r0[(j + cc) * _csB];
                            if (r1 != null) lo = r1[(j + cc) * _csB];
                        }
                        d[s * nr + cc] = (hi << 16) | lo;
                    }
                }
                return;
            }
            if (_kind == ReducedPrecisionKernelKind.Avx2 && _format == ReducedPrecisionFormat.BFloat16)
            {
                // Word 2i = column i, word 2i + 1 = column 8 + i (see MachineCodeReducedPrecisionKernel.EmitAvx2).
                for (int p = 0; p < kc; p++)
                {
                    ushort* brow = _b + (p0 + p) * _rsB + j * _csB;
                    ushort* drow = dst + p * nr;
                    for (int cc = 0; cc < nr; cc++)
                        drow[cc < 8 ? 2 * cc : 2 * (cc - 8) + 1] = cc < nCols ? brow[cc * _csB] : (ushort)0;
                }
                new Span<ushort>(dst + kc * nr, (steps - kc) * nr).Clear();
                return;
            }
            for (int p = 0; p < kc; p++)
            {
                ushort* brow = _b + (p0 + p) * _rsB + j * _csB;
                ushort* drow = dst + p * nr;
                if (_csB == 1 && nCols == nr)
                {
                    new ReadOnlySpan<ushort>(brow, nr).CopyTo(new Span<ushort>(drow, nr));
                    continue;
                }
                for (int cc = 0; cc < nCols; cc++) drow[cc] = brow[cc * _csB];
                for (int cc = nCols; cc < nr; cc++) drow[cc] = 0;
            }
            new Span<ushort>(dst + kc * nr, (steps - kc) * nr).Clear();
        }
#endif
    }
}
