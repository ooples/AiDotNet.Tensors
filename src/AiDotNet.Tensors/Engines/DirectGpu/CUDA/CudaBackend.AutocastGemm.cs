using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Gpu;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

/// <summary>
/// The route an autocast GEMM takes. Under CUBLAS_COMPUTE_32F_FAST_16F/_16BF, cuBLASLt's deterministic reduction
/// schemes (no in-place atomic split-K) leave it with few candidates for a long reduction over a small output -- the
/// language-model head's input gradient, 256 x 672 over K = 49152, ran a SIMT split-K sgemm in 1.48 ms -- while the
/// classic cublasGemmEx serves the same FP16 problem with a tensor-core kernel in 0.48 ms, and a fixed-order split-K
/// (a strided-batched GEMM into per-slice partials, then one FP32 GEMM against a ones vector that sums them in a
/// fixed order) serves BF16 in 0.67-0.71 ms where cuBLASLt took 1.76 ms and the classic call 1.67 ms. Every route is
/// deterministic. Which one serves a problem is measured once on the device and recorded on disk, like cuBLASLt's own
/// choice, so every later process runs the same route.
/// </summary>
public sealed partial class CudaBackend
{
    private enum AutocastGemmRoute { Lt = 0, Classic = 1, SplitK = 2 }

    // InputType is A's and B's element type: CUDA_R_32F (the fast compute type reads FP32 operands) or the 16-bit type
    // the operands were cast to (CastOperands, under CUBLAS_COMPUTE_32F).
    private readonly record struct AutocastGemmProblem(bool TransA, bool TransB, int M, int N, int K, int Lda, int Ldb,
        int Ldd, int Compute, int InputType = CuBlasNative.CUDA_R_32F);

    private readonly Dictionary<AutocastGemmProblem, (AutocastGemmRoute Route, int Splits)> _autocastGemmRoutes = new();
    private readonly object _autocastGemmLock = new();

    // Routes chosen while a model's budget had no room to try every split-K candidate, with the bytes that were lacking.
    // They serve that model only, and only until it has the room.
    private readonly System.Runtime.CompilerServices.ConditionalWeakTable<ModelGpuMemory,
        Dictionary<AutocastGemmProblem, ((AutocastGemmRoute Route, int Splits) Route, long LackingBytes)>> _budgetLimitedRoutes = new();
    private int _autocastRouteMeasurements;

    /// <summary>How often this backend timed the routes of an autocast GEMM (tests).</summary>
    internal int AutocastRouteMeasurementsForTest => System.Threading.Volatile.Read(ref _autocastRouteMeasurements);

    // Split-K slices tried, and the bounds on the partial buffer and on when a reduction counts as long.
    private static readonly int[] s_splitKSlices = { 8, 16, 32 };
    private const long SplitKMaxPartialFloats = 8L * 1024 * 1024;
    private const int SplitKOnesLength = 64;

    /// <summary>
    /// An autocast column-major GEMM (cublasSgemm semantics) on its measured route. False when no autocast scope is
    /// open or cuBLAS/cuBLASLt cannot serve the problem; the caller then runs its own path.
    /// </summary>
    private bool TryAutocastGemmColumnMajor(bool transA, bool transB, int m, int n, int k,
        IntPtr a, int lda, IntPtr b, int ldb, IntPtr d, int ldd, float alpha, float beta, int autocastState)
    {
        if (AutocastCastTypeOf(autocastState) is int castType and not 0
            && TryCastAutocastGemm(transA, transB, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, d, ldd, 0, 1, castType,
                "autocast GEMM"))
            return true;
        return RunAutocastGemmOnRoute(new AutocastGemmProblem(transA, transB, m, n, k, lda, ldb, ldd,
            AutocastComputeOf(autocastState)), a, b, d, alpha, beta);
    }

    private bool RunAutocastGemmOnRoute(in AutocastGemmProblem problem, IntPtr a, IntPtr b, IntPtr d, float alpha,
        float beta)
    {
        bool transA = problem.TransA, transB = problem.TransB;
        int m = problem.M, n = problem.N, k = problem.K, lda = problem.Lda, ldb = problem.Ldb, ldd = problem.Ldd;
        (AutocastGemmRoute Route, int Splits) route;
        bool known;
        lock (_autocastGemmLock) known = _autocastGemmRoutes.TryGetValue(problem, out route);
        if (!known && !TryGetBudgetLimitedRoute(problem, out route))
        {
            // A route chosen during a capture is the unmeasured fallback: kept for this call only, so the first
            // uncaptured call measures.
            bool capturing = IsStreamCapturing();
            route = ChooseAutocastGemmRoute(problem, a, b, out long lackingBytes);
            if (lackingBytes > 0) KeepBudgetLimitedRoute(problem, route, lackingBytes);
            else if (!capturing) lock (_autocastGemmLock) _autocastGemmRoutes[problem] = route;
        }
        switch (route.Route)
        {
            case AutocastGemmRoute.Classic:
                return RunAutocastClassic(problem, a, b, d, alpha, beta);
            case AutocastGemmRoute.SplitK when route.Splits > 1 && EnsureSplitKBuffers(problem, route.Splits):
                return RunAutocastSplitK(problem, route.Splits, a, b, d, alpha, beta);
            default:
                // cuBLASLt serves both FP32 and 16-bit (BF16/FP16) cast operands with FP32 accumulation;
                // fall back to classic cublasGemmEx if cuBLASLt declines a shape or is unavailable.
                return TryLtMatmulCore(transA, transB, m, n, k, a, lda, b, ldb, d, ldd, alpha, beta,
                    problem.Compute, problem.InputType)
                    || RunAutocastClassic(problem, a, b, d, alpha, beta);
        }
    }

    private (Helpers.Autotune.KernelId Id, Helpers.Autotune.ShapeProfile Shape) AutocastGemmKey(in AutocastGemmProblem p)
    {
        // No cuBLASLt (not installed, or .NET Framework, which has no resolver for it) keys as "lt0": its candidate set
        // has no cuBLASLt route, so its recorded winner must not be confused with a build that has one.
        ulong version = TryGetCuBlasLt() is null ? 0 : CuBlasLtNative.cublasLtGetVersion().ToUInt64();
        string input = p.InputType == CuBlasNative.CUDA_R_32F ? string.Empty : "-i" + p.InputType;
        var id = new Helpers.Autotune.KernelId("cublas-autocast-gemm", $"{DeviceName}-sm{_ccMajor}{_ccMinor}-lt{version}-c{p.Compute}{input}");
        return (id, new Helpers.Autotune.ShapeProfile(p.TransA ? 1 : 0, p.TransB ? 1 : 0, p.M, p.N, p.K, p.Lda, p.Ldb, p.Ldd));
    }

    private bool TryGetBudgetLimitedRoute(in AutocastGemmProblem problem, out (AutocastGemmRoute Route, int Splits) route)
    {
        route = default;
        if (ModelGpuMemory.For(this) is not { } memory || !_budgetLimitedRoutes.TryGetValue(memory, out var routes)) return false;
        lock (_autocastGemmLock)
        {
            if (!routes.TryGetValue(problem, out var kept)) return false;
            route = kept.Route;
            if (!memory.CanFit(kept.LackingBytes)) return true;
            routes.Remove(problem);   // there is room now: measured again, with every candidate
            return false;
        }
    }

    private void KeepBudgetLimitedRoute(in AutocastGemmProblem problem, (AutocastGemmRoute, int) route, long lackingBytes)
    {
        if (ModelGpuMemory.For(this) is not { } memory) return;
        var routes = _budgetLimitedRoutes.GetOrCreateValue(memory);
        lock (_autocastGemmLock) routes[problem] = (route, lackingBytes);
    }

    private static string RouteName((AutocastGemmRoute Route, int Splits) r)
        => r.Route switch { AutocastGemmRoute.Classic => "classic", AutocastGemmRoute.SplitK => "splitk:" + r.Splits, _ => "lt" };

    private static (AutocastGemmRoute, int)? ParseRoute(string variant)
    {
        if (variant == "lt") return (AutocastGemmRoute.Lt, 0);
        if (variant == "classic") return (AutocastGemmRoute.Classic, 0);
        if (variant.StartsWith("splitk:", StringComparison.Ordinal)
            && int.TryParse(variant.Substring(7), System.Globalization.NumberStyles.None,
                System.Globalization.CultureInfo.InvariantCulture, out int s) && s > 1)
            return (AutocastGemmRoute.SplitK, s);
        return null;
    }

    // Split-K serves a long reduction over an output that leaves most SMs idle, written contiguously (ldd == m).
    private static IEnumerable<int> SplitKCandidates(AutocastGemmProblem p)
    {
        if (p.Ldd != p.M || p.K < 4L * Math.Max(p.M, p.N)) yield break;
        foreach (int s in s_splitKSlices)
            if (p.K % s == 0 && p.K / s >= 512 && (long)s * p.M * p.N <= SplitKMaxPartialFloats)
                yield return s;
    }

    // lackingBytes: not zero when the calling thread's model had no room to try a split-K candidate, the most one lacked.
    private (AutocastGemmRoute, int) ChooseAutocastGemmRoute(AutocastGemmProblem p, IntPtr a, IntPtr b, out long lackingBytes)
    {
        lackingBytes = 0;
        // cuBLASLt serves FP32 and 16-bit (BF16/FP16) operands with FP32 accumulation when available.
        bool noLtRoute = TryGetCuBlasLt() is null
            || (p.InputType != CuBlasNative.CUDA_R_32F
                && p.InputType != CuBlasNative.CUDA_R_16BF
                && p.InputType != CuBlasNative.CUDA_R_16F);
        var lt = noLtRoute ? (AutocastGemmRoute.Classic, 0) : (AutocastGemmRoute.Lt, 0);
        var (id, shape) = AutocastGemmKey(p);
        if (Helpers.Autotune.AutotuneCache.Lookup(id, shape) is { } recorded && ParseRoute(recorded.Variant) is { } parsed)
            return parsed;
        // A capture cannot time (or allocate): cuBLASLt runs and nothing is recorded, so a later uncaptured call measures.
        if (IsStreamCapturing()) return lt;

        var candidates = noLtRoute
            ? new List<(AutocastGemmRoute, int)> { lt }
            : new List<(AutocastGemmRoute, int)> { lt, (AutocastGemmRoute.Classic, 0) };
        foreach (int s in SplitKCandidates(p)) candidates.Add((AutocastGemmRoute.SplitK, s));
        if (candidates.Count == 1) return candidates[0];   // nothing to choose between

        ulong bytes = (ulong)p.Ldd * (ulong)p.N * sizeof(float);
        IntPtr scratch = IntPtr.Zero, start = IntPtr.Zero, stop = IntPtr.Zero;
        (AutocastGemmRoute, int) best = lt;
        float bestMs = float.MaxValue;
        System.Threading.Interlocked.Increment(ref _autocastRouteMeasurements);
        try
        {
            CountHostTransferIfCapturing();   // a synchronous allocation
            CountRawHostTransferIfCapturing();
            if (CudaNativeBindings.cuMemAlloc(out scratch, bytes) != CudaResult.Success
                || CudaNativeBindings.cuEventCreate(out start, 0) != CudaResult.Success
                || CudaNativeBindings.cuEventCreate(out stop, 0) != CudaResult.Success)
                return lt;
            foreach (var candidate in candidates)
            {
                if (candidate.Item1 == AutocastGemmRoute.SplitK && !EnsureSplitKBuffers(p, candidate.Item2, out long lacking))
                {
                    lackingBytes = Math.Max(lackingBytes, lacking);
                    continue;
                }
                bool Run() => candidate.Item1 switch
                {
                    AutocastGemmRoute.Classic => RunAutocastClassic(p, a, b, scratch, 1f, 0f),
                    AutocastGemmRoute.SplitK => RunAutocastSplitK(p, candidate.Item2, a, b, scratch, 1f, 0f),
                    _ => TryLtMatmulCore(p.TransA, p.TransB, p.M, p.N, p.K, a, p.Lda, b, p.Ldb, scratch, p.Ldd, 1f, 0f, p.Compute, p.InputType),
                };
                bool ok = Run() && Run();   // warm (cuBLASLt measures its own candidates on its first call)
                float candidateMs = float.MaxValue;
                for (int batch = 0; batch < 3 && ok; batch++)
                {
                    CudaNativeBindings.cuEventRecord(start, _stream);
                    for (int i = 0; i < 4 && ok; i++) ok = Run();
                    CudaNativeBindings.cuEventRecord(stop, _stream);
                    if (!ok || CudaNativeBindings.cuEventSynchronize(stop) != CudaResult.Success
                        || CudaNativeBindings.cuEventElapsedTime(out float ms, start, stop) != CudaResult.Success)
                    {
                        ok = false;
                        break;
                    }
                    candidateMs = Math.Min(candidateMs, ms);
                }
                if (ok && candidateMs < bestMs)
                {
                    bestMs = candidateMs;
                    best = candidate;
                }
            }
        }
        finally
        {
            if (stop != IntPtr.Zero) CudaNativeBindings.cuEventSynchronize(stop);
            if (start != IntPtr.Zero) CudaNativeBindings.cuEventDestroy(start);
            if (stop != IntPtr.Zero) CudaNativeBindings.cuEventDestroy(stop);
            if (scratch != IntPtr.Zero) CudaNativeBindings.cuMemFree(scratch);
        }
        // Not after a refused candidate: one model's tight budget would settle the route every later process uses.
        bool stored = lackingBytes == 0 && bestMs < float.MaxValue && Helpers.Autotune.AutotuneCache.TryStore(id, shape,
            new Helpers.Autotune.KernelChoice { Variant = RouteName(best), MeasuredTimeMs = bestMs });
        // As for cuBLASLt's own choice: an unrecorded measurement could differ in the next process, so under
        // GpuDeterminism the fixed route (cuBLASLt) runs instead.
        if (!stored && GpuDeterminism.IsActive) best = lt;
        return best;
    }

    private unsafe bool RunAutocastClassic(in AutocastGemmProblem p, IntPtr a, IntPtr b, IntPtr d, float alpha, float beta)
    {
        float alphaValue = alpha, betaValue = beta;
        return CuBlasNative.cublasGemmEx(_cublasHandle,
            p.TransA ? CublasOperation.Transpose : CublasOperation.None,
            p.TransB ? CublasOperation.Transpose : CublasOperation.None,
            p.M, p.N, p.K, (IntPtr)(&alphaValue), a, p.InputType, p.Lda, b, p.InputType, p.Ldb,
            (IntPtr)(&betaValue), d, CuBlasNative.CUDA_R_32F, p.Ldd, p.Compute, CuBlasNative.CUBLAS_GEMM_DEFAULT)
            == Engines.CublasStatus.Success;
    }

    // The K slices as a strided batch: slice s reads A's and B's columns (or rows, transposed) [s*kc, (s+1)*kc).
    private unsafe bool RunAutocastSplitK(in AutocastGemmProblem p, int splits, IntPtr a, IntPtr b, IntPtr d,
        float alpha, float beta)
    {
        int kc = p.K / splits;
        long strideA = p.TransA ? kc : (long)kc * p.Lda;   // A is k x m (transposed) or m x k
        long strideB = p.TransB ? (long)kc * p.Ldb : kc;   // B is n x k (transposed) or k x n
        long outputs = (long)p.M * p.N;
        float alphaValue = alpha, zero = 0f, one = 1f, betaValue = beta;
        IntPtr handle = _cublasHandle;
        // EnsureSplitKBuffers gave this thread's scratch both buffers before any split-K route is run.
        if (_threadCublas?.Value?.Current is not { SplitKPartials: { } partials, SplitKOnes: { } ones }) return false;
        if (CuBlasNative.cublasGemmStridedBatchedEx(handle,
                p.TransA ? CublasOperation.Transpose : CublasOperation.None,
                p.TransB ? CublasOperation.Transpose : CublasOperation.None,
                p.M, p.N, kc, (IntPtr)(&alphaValue), a, p.InputType, p.Lda, strideA,
                b, p.InputType, p.Ldb, strideB, (IntPtr)(&zero),
                partials.Handle, CuBlasNative.CUDA_R_32F, p.M, outputs, splits, p.Compute,
                CuBlasNative.CUBLAS_GEMM_DEFAULT) != Engines.CublasStatus.Success)
            return false;
        // D = partials[outputs x splits] * ones[splits] + beta * D, in strict FP32 and a fixed order.
        return CuBlasNative.cublasGemmEx(handle, CublasOperation.None, CublasOperation.None,
            checked((int)outputs), 1, splits, (IntPtr)(&one), partials.Handle, CuBlasNative.CUDA_R_32F,
            checked((int)outputs), ones.Handle, CuBlasNative.CUDA_R_32F, splits, (IntPtr)(&betaValue),
            d, CuBlasNative.CUDA_R_32F, checked((int)outputs), CuBlasNative.CUBLAS_COMPUTE_32F_PEDANTIC,
            CuBlasNative.CUBLAS_GEMM_DEFAULT) == Engines.CublasStatus.Success;
    }

    // The partial and ones buffers beside the workspace this thread is using (CudaBackend.CublasScratch), grown outside
    // a capture only (a capture cannot allocate): threads issuing split-K GEMMs at once (one capturing, one eager, on
    // different streams) never share partials. A buffer outgrown is retired, not freed: a
    // graph captured with it keeps its address and replays into it until the backend is disposed.
    private bool EnsureSplitKBuffers(in AutocastGemmProblem p, int splits) => EnsureSplitKBuffers(p, splits, out _);

    // lackingBytes: not zero when false was returned because the model's budget had no room, what it needs room for.
    private bool EnsureSplitKBuffers(in AutocastGemmProblem p, int splits, out long lackingBytes)
    {
        lackingBytes = 0;
        long need = (long)splits * p.M * p.N;
        if (!IsCublasAvailable || GemmLaunchStream != IntPtr.Zero) return false;   // a fan-out slice: no workspace either
        _ = _cublasHandle;
        long bytes = (SplitKPartialFloats(need) + SplitKOnesLength) * sizeof(float);
        if (_threadCublas?.Value is not { } tc) return false;
        if (tc.Current is not { } scratch)
        {
            if (tc.OverBudget) lackingBytes = bytes + (long)(CublasWorkspaceFloats + SkinnyCounterSlots) * sizeof(float);
            return false;
        }
        // Remembered for the next capture, which has to find its own buffers large enough.
        long seen;
        while (need > (seen = System.Threading.Interlocked.Read(ref _splitKPartialFloats)))
            if (System.Threading.Interlocked.CompareExchange(ref _splitKPartialFloats, need, seen) == seen) break;
        // A capture, which cannot allocate, says nothing about the budget.
        if (TryGrowSplitKBuffers(scratch, need, out bool overBudget)) return true;
        if (overBudget) lackingBytes = bytes;
        return false;
    }

    // Partials are grown to a power of two (at most SplitKMaxPartialFloats) so a thread retires few buffers.
    private static long SplitKPartialFloats(long need)
    {
        long size = 1;
        while (size < need) size <<= 1;
        return Math.Min(size, Math.Max(need, SplitKMaxPartialFloats));
    }

    private bool TryGrowSplitKBuffers(CublasScratch tc, long need) => TryGrowSplitKBuffers(tc, need, out _);

    // False also when the calling thread's model has no room for them: another route computes the same GEMM without.
    private bool TryGrowSplitKBuffers(CublasScratch tc, long need, out bool overBudget)
    {
        overBudget = false;
        try
        {
            using var optional = ModelGpuMemory.OptionalRequests();
            return GrowSplitKBuffers(tc, need);
        }
        catch (ModelGpuMemory.OptionalMemoryRefused)
        {
            overBudget = true;
            return false;
        }
    }

    private bool GrowSplitKBuffers(CublasScratch tc, long need)
    {
        if (tc.SplitKOnes is null)
        {
            if (IsStreamCapturing()) return false;
            var ones = new float[SplitKOnesLength];
            for (int i = 0; i < ones.Length; i++) ones[i] = 1f;
            tc.SplitKOnes = AllocateBuffer(ones);
        }
        if (tc.SplitKPartials is null || tc.SplitKPartials.Size < need)
        {
            if (IsStreamCapturing()) return false;
            var grown = AllocateBuffer(checked((int)SplitKPartialFloats(need)));   // may be refused: the old one then stays in use
            if (tc.SplitKPartials is not null) (tc.RetiredSplitKPartials ??= new List<IGpuBuffer>()).Add(tc.SplitKPartials);
            tc.SplitKPartials = grown;
        }
        return true;
    }

    private long _autocastCastDeclines;
    private int _autocastCastDeclineWarned;

    /// <summary>Tests: this backend's autocast GEMMs that could not cast their operands and ran the fast compute type.</summary>
    internal long AutocastCastDeclinesForTest => System.Threading.Interlocked.Read(ref _autocastCastDeclines);

    // Elements a column-major operand of `rows` x `cols` with leading dimension `ld` spans, over `batch` matrices
    // `stride` apart (stride 0: one matrix every batch entry reads).
    private static long OperandSpan(int rows, int cols, int ld, long stride, int batch)
    {
        if (rows <= 0 || cols <= 0) return 0;
        long one = (long)(cols - 1) * ld + rows;
        return batch <= 1 || stride == 0 ? one : stride * (batch - 1) + one;
    }

    // Whole floats holding `count` 16-bit elements, as the backend's 16-bit buffers are sized.
    private static int HalfWords(long count, string what)
    {
        long words = (count + 1) / 2;
        if (words > int.MaxValue)
            throw new NotSupportedException(
                $"{what} (autocast, cast operands): an operand of {count} elements is beyond one 16-bit scratch buffer.");
        return (int)words;
    }

    /// <summary>
    /// The autocast GEMM with its operands cast (PyTorch's autocast): A and B rounded to <paramref name="castType"/>
    /// (round to nearest even) into stream-ordered scratch on the GEMM's stream, then multiplied by cuBLAS on 16-bit
    /// inputs under CUBLAS_COMPUTE_32F (FP32 accumulation) into the FP32 result, so the products are those of the rounded
    /// operands whatever kernel cuBLAS picks. A single GEMM takes its measured route (the classic GemmEx or a fixed-order
    /// split-K); a strided batch runs cublasGemmStridedBatchedEx; a GEMM fan-out slice runs the classic GemmEx on its
    /// own stream, with its scratch in that stream's order. The scratch comes from the backend's allocator (its OOM
    /// reclamation, memory accounting and budget); an allocation that still fails throws, as any other allocation does,
    /// rather than run the GEMM unrounded. BF16 below compute capability 8.0 (no cvt.rn.bf16.f32, no BF16 tensor cores)
    /// rounds the operands in FP32 instead (<see cref="TryGetAutocastCast"/>) and multiplies them with FP32
    /// accumulation: the same products. False -- nothing launched -- for an empty GEMM (nothing to round) and on a
    /// device with no rounding kernel for the type: the caller then runs the fast compute type, counted and warned about
    /// once per backend.
    /// </summary>
    private unsafe bool TryCastAutocastGemm(bool transA, bool transB, int m, int n, int k, float alpha,
        IntPtr a, int lda, long strideA, IntPtr b, int ldb, long strideB, float beta, IntPtr c, int ldc, long strideC,
        int batch, int castType, string what)
    {
        if (m <= 0 || n <= 0 || k <= 0 || batch <= 0) return false;
        var storage = castType == CuBlasNative.CUDA_R_16BF ? FftElementType.BFloat16 : FftElementType.Float16;
        if (!TryGetAutocastCast(castType, out AutocastCast cast, out string? why))
        {
            System.Threading.Interlocked.Increment(ref _autocastCastDeclines);
            if (System.Threading.Interlocked.Exchange(ref _autocastCastDeclineWarned, 1) == 0)
                System.Diagnostics.Trace.TraceWarning(
                    $"Matmul autocast cannot round GEMM operands to {storage} on {DeviceName} ({why}); its GEMMs run the "
                    + "fast compute type instead, which cuBLAS may serve in FP32 for some shapes.");
            return false;
        }
        CastGemmObserver?.Invoke(new CastGemmRecord(castType, transA, transB, m, n, k, batch));
        long aCount = OperandSpan(transA ? k : m, transA ? m : k, lda, strideA, batch);
        long bCount = OperandSpan(transB ? n : k, transB ? k : n, ldb, strideB, batch);
        IntPtr kernel = cast.Kernel;
        bool widened = cast.Widened;
        int aWords = CastWords(aCount, widened, what), bWords = CastWords(bCount, widened, what);

        IntPtr fanout = GemmLaunchStream;
        if (fanout == IntPtr.Zero)
        {
            // A cast kept by the caller's GemmCastOperands (a compiled step's linear layer, #1751) when it has one:
            // already filled, or filled here and kept. Otherwise scratch, released in the main stream's order once the
            // GEMM queued on it has read it.
            var reuse = GemmCastOperands.Current;
            bool aFilled = false, bFilled = false;
            var keptA = reuse?.Resolve(this, a, aCount, castType, aWords, out aFilled);
            var keptB = reuse?.Resolve(this, b, bCount, castType, bWords, out bFilled);
            using var a16 = keptA is null ? AllocateStreamOrderedScratchBufferUninitialized(aWords) : null;
            using var b16 = keptB is null ? AllocateStreamOrderedScratchBufferUninitialized(bWords) : null;
            IntPtr a16h = keptA?.Handle ?? a16!.Handle, b16h = keptB?.Handle ?? b16!.Handle;
            if (keptA is null || !aFilled) LaunchCast(kernel, a, a16h, aCount, _stream, widened);
            if (keptB is null || !bFilled) LaunchCast(kernel, b, b16h, bCount, _stream, widened);
            RunCastGemm(transA, transB, m, n, k, alpha, a16h, lda, strideA, b16h, ldb, strideB, beta, c, ldc,
                strideC, batch, castType, what, routed: true, widened);
            return true;
        }

        // A fan-out slice runs on a leased stream the main stream joins only at the fan-out's end: its scratch is
        // allocated, read and freed in the slice stream's own order.
        IntPtr a16p = IntPtr.Zero, b16p = IntPtr.Zero;
        try
        {
            a16p = AllocCastScratchOnStream(fanout, aWords, what);
            b16p = AllocCastScratchOnStream(fanout, bWords, what);
            LaunchCast(kernel, a, a16p, aCount, fanout, widened);
            LaunchCast(kernel, b, b16p, bCount, fanout, widened);
            RunCastGemm(transA, transB, m, n, k, alpha, a16p, lda, strideA, b16p, ldb, strideB, beta, c, ldc, strideC,
                batch, castType, what, routed: false, widened);
            return true;
        }
        finally
        {
            FreeCastScratchOnStream(b16p, fanout);
            FreeCastScratchOnStream(a16p, fanout);
        }
    }

    private unsafe void RunCastGemm(bool transA, bool transB, int m, int n, int k, float alpha, IntPtr a16, int lda,
        long strideA, IntPtr b16, int ldb, long strideB, float beta, IntPtr c, int ldc, long strideC, int batch,
        int castType, string what, bool routed, bool widened)
    {
        // Widened operands are the 16-bit values held in FP32: an FP32 GEMM under the pedantic compute type (no TF32,
        // no down-conversion) multiplies them exactly -- a product of two BF16 values fits FP32's significand -- and
        // accumulates in FP32, as the 16-bit-input GEMM does. It takes the classic GemmEx: the measured routes are
        // chosen for 16-bit inputs.
        int inputType = widened ? CuBlasNative.CUDA_R_32F : castType;
        int compute = widened ? CuBlasNative.CUBLAS_COMPUTE_32F_PEDANTIC : CuBlasNative.CUBLAS_COMPUTE_32F;
        if (batch == 1)
        {
            var problem = new AutocastGemmProblem(transA, transB, m, n, k, lda, ldb, ldc, compute, inputType);
            bool ok = routed && !widened ? RunAutocastGemmOnRoute(problem, a16, b16, c, alpha, beta)
                : RunAutocastClassic(problem, a16, b16, c, alpha, beta);
            // The operands are already rounded: an FP32 GEMM on the original operands would silently drop the cast.
            if (!ok) throw new InvalidOperationException(what + " (autocast, cast operands): cuBLAS declined the GEMM.");
            return;
        }
        float alphaValue = alpha, betaValue = beta;
        CuBlasNative.CheckCublasStatus(
            CuBlasNative.cublasGemmStridedBatchedEx(_cublasHandle,
                transA ? CublasOperation.Transpose : CublasOperation.None,
                transB ? CublasOperation.Transpose : CublasOperation.None,
                m, n, k, (IntPtr)(&alphaValue), a16, inputType, lda, strideA, b16, inputType, ldb, strideB,
                (IntPtr)(&betaValue), c, CuBlasNative.CUDA_R_32F, ldc, strideC, batch,
                compute, CuBlasNative.CUBLAS_GEMM_DEFAULT), what + " (autocast, cast operands)");
    }

    /// <summary>
    /// How this device rounds an autocast GEMM's operands: <see cref="Kernel"/> takes (const float* source,
    /// destination, int count). Not <see cref="Widened"/>: the destination is 16-bit storage (fftg_from_f32*, cvt.rn),
    /// multiplied by cuBLAS on 16-bit inputs. <see cref="Widened"/>: the destination is FP32 holding the 16-bit value
    /// (nfround_*, round to nearest even on the bits, every compute capability), multiplied by cuBLAS on FP32 inputs.
    /// </summary>
    private readonly record struct AutocastCast(IntPtr Kernel, bool Widened);

    /// <summary>
    /// The rounding an autocast GEMM's operands take to <paramref name="castType"/> (CUDA_R_16F or CUDA_R_16BF). BF16
    /// below compute capability 8.0 -- Turing and older have neither cvt.rn.bf16.f32 nor BF16 tensor cores -- rounds in
    /// FP32 (<see cref="AutocastCast.Widened"/>), as PyTorch emulates BF16 there: the products are those of the BF16
    /// operands, accumulated in FP32. A device that has the BF16 type but whose conversion module failed to build is a
    /// defect, and declines with its reason rather than fall back.
    /// </summary>
    private bool TryGetAutocastCast(int castType, out AutocastCast cast, out string? why)
    {
        var storage = castType == CuBlasNative.CUDA_R_16BF ? FftElementType.BFloat16 : FftElementType.Float16;
        if (TryGetCastKernel(storage, out IntPtr kernel, out why))
        {
            cast = new AutocastCast(kernel, false);
            return true;
        }
        cast = default;
        if (storage != FftElementType.BFloat16 || !IsAvailable || FftElementTypeHardwareSupported(storage)) return false;
        string round = GpuNarrowFloatKernelSource.Round(GpuElementType.BFloat16);
        if (NarrowFloatKernelsReady(GpuElementType.BFloat16)
            && _kernelCache.TryGetValue(round, out IntPtr rounding) && rounding != IntPtr.Zero)
        {
            cast = new AutocastCast(rounding, true);
            why = null;
            return true;
        }
        why += $"; the FP32 BF16 rounding kernel ({round}) is not loaded either";
        return false;
    }

    // Whole floats of cast scratch for `count` operand elements: 16-bit storage, or FP32 when widened.
    private static int CastWords(long count, bool widened, string what)
    {
        if (!widened) return HalfWords(count, what);
        if (count > int.MaxValue)
            throw new NotSupportedException(
                $"{what} (autocast, cast operands): an operand of {count} elements is beyond one FP32 scratch buffer.");
        return (int)count;
    }

    private bool TryGetCastKernel(FftElementType storage, out IntPtr kernel, out string? why)
    {
        kernel = IntPtr.Zero;
        why = null;
        // The device check first: a device without the 16-bit type (BF16 below compute capability 8.0) declines without
        // building and catching an exception on every GEMM.
        if (!SupportsFftElementType(storage))
        {
            why = $"the device has no {storage} conversion";
            return false;
        }
        try
        {
            kernel = RequireGenericFftKernel("fftg_from_f32" + storage.KernelSuffix(), storage);
            if (kernel == IntPtr.Zero) why = "the conversion kernel did not load";
            return kernel != IntPtr.Zero;
        }
        catch (Exception ex) when (ex is InvalidOperationException or NotSupportedException)
        {
            why = ex.Message;
            return false;
        }
    }

    // 16-bit scratch in `stream`'s order (a GEMM fan-out slice's lease stream; fan-out does not run inside a capture).
    // Admitted under a GpuMemoryBudget like any stream-ordered request. On OOM the backend reclaims as its own allocator
    // does -- pooled and peer buffers released, unreachable results finalized, the context synchronized and the pool
    // trimmed -- and retries once; a second failure throws.
    private IntPtr AllocCastScratchOnStream(IntPtr stream, int words, string what)
    {
        ulong bytes = (ulong)words * sizeof(float);
        bool budgeted = _memoryAccount.LimitBytes is not null;
        if (budgeted) AdmitUnderBudget(PoolGrowthBound(bytes));
        CudaResult r;
        IntPtr pointer;
        try
        {
            r = CuBlasNative.cuMemAllocAsync(out pointer, bytes, stream);
            if (r == CudaResult.OutOfMemory && !IsStreamCapturing())
            {
                _bufferPool.DrainAll();
                DrainPeerPools();
                ReclaimUnreachableForRetry();
                CuBlasNative.CheckCudaResult(SynchronizeContextOutsideCapture(_cudaContext),
                    "cuCtxSynchronize (autocast operand scratch OOM reclamation)");
                if (_asyncMemPool != IntPtr.Zero) TrimPool(_asyncMemPool);
                r = CuBlasNative.cuMemAllocAsync(out pointer, bytes, stream);
            }
        }
        finally
        {
            if (budgeted) AiDotNet.Tensors.Engines.DevicePrimitives.DeviceMemoryAccount.SettleAdmission();
        }
        if (r == CudaResult.OutOfMemory)
            throw CudaAllocationError(r, $"{what} (autocast, cast operands): cuMemAllocAsync of {bytes} bytes failed.");
        CuBlasNative.CheckCudaResult(r, "cuMemAllocAsync (autocast operand scratch)");
        GpuMemoryTracker.OnAlloc(pointer, (long)bytes);
        return pointer;
    }

    private static void FreeCastScratchOnStream(IntPtr pointer, IntPtr stream)
    {
        if (pointer == IntPtr.Zero) return;
        GpuMemoryTracker.OnFree(pointer);
        CuBlasNative.cuMemFreeAsync(pointer, stream);
    }

    // The conversion kernel over `count` elements, in launches of at most 2^30 elements (its count is an int). The
    // destination holds 16-bit elements, or FP32 ones when `widened` (TryGetAutocastCast).
    private unsafe void LaunchCast(IntPtr kernel, IntPtr source, IntPtr destination, long count, IntPtr stream,
        bool widened = false)
    {
        int destinationBytes = widened ? sizeof(float) : 2;
        const long chunk = 1L << 30;
        void** args = stackalloc void*[3];
        for (long offset = 0; offset < count; offset += chunk)
        {
            IntPtr src = (IntPtr)((long)source + offset * sizeof(float));
            IntPtr dst = (IntPtr)((long)destination + offset * destinationBytes);
            int n = (int)Math.Min(chunk, count - offset);
            args[0] = &src;
            args[1] = &dst;
            args[2] = &n;
            LaunchKernelOnStream(kernel, GridFor(n), DefaultBlockSize, args, stream);
        }
    }

    /// <summary>Runs one route (-1 the one a GEMM would take, 0 cuBLASLt, 1 classic, 2 split-K over <paramref name="splits"/>) for tests.</summary>
    internal bool RunAutocastGemmRouteForTest(int route, int splits, bool transA, bool transB, int m, int n, int k,
        IGpuBuffer a, int lda, IGpuBuffer b, int ldb, IGpuBuffer d, int ldd, float alpha, float beta, PrecisionMode precision,
        bool castOperands = false)
    {
        int compute = precision == PrecisionMode.BFloat16 ? (int)CublasComputeType.Float32FastBF16 : (int)CublasComputeType.Float32Fast16F;
        using var _ = PushContext();
        if (castOperands)
        {
            // The operands rounded to 16 bits (as TryCastAutocastGemm does), then the route on 16-bit inputs.
            int castType = precision == PrecisionMode.BFloat16 ? CuBlasNative.CUDA_R_16BF : CuBlasNative.CUDA_R_16F;
            var storage = precision == PrecisionMode.BFloat16 ? FftElementType.BFloat16 : FftElementType.Float16;
            if (!TryGetCastKernel(storage, out IntPtr kernel, out string? _unused)) return false;
            long aCount = OperandSpan(transA ? k : m, transA ? m : k, lda, 0, 1);
            long bCount = OperandSpan(transB ? n : k, transB ? k : n, ldb, 0, 1);
            using var a16 = AllocateStreamOrderedScratchBufferUninitialized(HalfWords(aCount, "test"));
            using var b16 = AllocateStreamOrderedScratchBufferUninitialized(HalfWords(bCount, "test"));
            LaunchCast(kernel, a.Handle, a16.Handle, aCount, _stream);
            LaunchCast(kernel, b.Handle, b16.Handle, bCount, _stream);
            var cast = new AutocastGemmProblem(transA, transB, m, n, k, lda, ldb, ldd, CuBlasNative.CUBLAS_COMPUTE_32F, castType);
            bool castOk = route switch
            {
                1 => RunAutocastClassic(cast, a16.Handle, b16.Handle, d.Handle, alpha, beta),
                2 => EnsureSplitKBuffers(cast, splits) && RunAutocastSplitK(cast, splits, a16.Handle, b16.Handle, d.Handle, alpha, beta),
                _ => TryLtMatmulCore(transA, transB, m, n, k, a16.Handle, lda, b16.Handle, ldb, d.Handle, ldd, alpha, beta,
                    CuBlasNative.CUBLAS_COMPUTE_32F, castType),
            };
            Synchronize();
            return castOk;
        }
        var p = new AutocastGemmProblem(transA, transB, m, n, k, lda, ldb, ldd, compute);
        using var scope = ((IGemmAutocastBackend)this).EnterGemmAutocast(precision);
        if (route < 0) return RunAutocastGemmOnRoute(p, a.Handle, b.Handle, d.Handle, alpha, beta);   // as dispatched
        bool ok = route switch
        {
            1 => RunAutocastClassic(p, a.Handle, b.Handle, d.Handle, alpha, beta),
            2 => EnsureSplitKBuffers(p, splits) && RunAutocastSplitK(p, splits, a.Handle, b.Handle, d.Handle, alpha, beta),
            _ => TryLtMatmulCore(transA, transB, m, n, k, a.Handle, lda, b.Handle, ldb, d.Handle, ldd, alpha, beta),
        };
        Synchronize();
        return ok;
    }
}
