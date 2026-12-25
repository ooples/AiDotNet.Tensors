#pragma warning disable CS0618 // SimdGemm.Sgemm (no-trans shim) is [Obsolete] — pending migration to BlasManaged.Gemm<T> in a later K task.
using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.Engines.Simd.Sparse;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Sparse;

namespace AiDotNet.Tensors.Helpers.Autotune;

/// <summary>
/// Tensors-internal kernel inventory — the catalog entries that
/// <see cref="AutotuneCache.WarmupCommonKernelsAsync"/> populates when no
/// external registrations are present.
///
/// <para>Registered at module init so consumers who only call the new
/// public warmup API don't need to know internal KernelIds or variant
/// spaces. Today: one GEMM family (parallel-vs-sequential). Each new
/// tunable kernel (Conv2D variants, SDPA block sizes, …) plugs in here
/// as its integration lands.</para>
///
/// <para><b>Acceptance contract (issue #200):</b> "After
/// WarmupCommonKernelsAsync completes, <c>Lookup(id, shape)</c> returns
/// a non-null KernelChoice for every common kernel at every supplied
/// shape." Empty catalog trivially satisfies this; this class makes the
/// claim load-bearing by actually registering a kernel that benchmarks
/// and stores.</para>
///
/// <para>The SGEMM benchmark uses an explicit per-call execution mode. It never
/// mutates <see cref="SimdGemm.UseParallelGemm"/>, so startup and background
/// warmup cannot change the policy observed by concurrent production calls.</para>
/// </summary>
internal static class BuiltInCatalog
{
    private enum SgemmVariant
    {
        Sequential = 0,
        Parallel = 1
    }

    private enum SparseMmVariant
    {
        Csr = 0,
        Dense = 1
    }

    public static readonly KernelId SGEMM = new("gemm", "cpu-simd-sgemm");

    /// <summary>Sparse vs dense matmul crossover. PyTorch users have to
    /// pick manually; we measure per shape × density and stash the
    /// winner so subsequent runs flip automatically. ShapeProfile is
    /// (rows, cols, k, density-per-thousand) — density encoded as a
    /// permille int so the existing int[] dimensions field carries the
    /// signal without boxing.</summary>
    public static readonly KernelId SPARSE_MM = new("sparse_mm", "cpu-csr-vs-dense");

    // Registration latch MUST be set only AFTER Register() successfully
    // completes. The previous Interlocked.Exchange-then-Register ordering
    // had two failure modes: (a) a concurrent caller could observe
    // _registered == 1 while Register() was still in flight and call
    // AutotuneCache.Lookup before the catalog entry was installed, and
    // (b) if Register() threw, _registered stayed at 1 forever and the
    // registration could never be retried. Fix via double-checked locking
    // with Volatile.Write after the successful registration completes.
    private static readonly object _registerGate = new();
    private static int _registered;

    /// <summary>Idempotently registers the built-in catalog entries.
    /// Called from <see cref="AutotuneCache"/>'s module init so the
    /// registry is warm before any Warmup call.</summary>
    public static void EnsureRegistered()
    {
        if (Volatile.Read(ref _registered) == 1) return;
        lock (_registerGate)
        {
            if (_registered == 1) return;
            AutotuneKernelCatalog.Register(new AutotuneCatalogEntry(
                SGEMM,
                variants: SgemmVariants,
                benchmarkVariant: BenchmarkSgemmVariant));
            AutotuneKernelCatalog.Register(new AutotuneCatalogEntry(
                SPARSE_MM,
                variants: SparseMmVariants,
                benchmarkVariant: BenchmarkSparseMmVariant));
            // Publish only after Register() succeeds. If Register throws,
            // _registered stays 0 and the next caller retries.
            Volatile.Write(ref _registered, 1);
        }
    }

    /// <summary>Test hook — forces re-registration on the next EnsureRegistered
    /// call. Needed by AutotuneKernelCatalog.Clear tests so the module-init
    /// registrations don't shadow a Clear.</summary>
    public static void ResetRegistrationForTests() => Volatile.Write(ref _registered, 0);

    private static IEnumerable<string> SgemmVariants(ShapeProfile shape)
    {
        // Shape[0]*[1]*[2] = M*N*K — effective work in FMAs. Parallel dispatch
        // only makes sense when work justifies the thread-pool overhead; we
        // still ENUMERATE both so the benchmark can record that sequential
        // won at small shapes (consumers may still want that data).
        yield return Serialize(SgemmVariant.Sequential);
        yield return Serialize(SgemmVariant.Parallel);
    }

    private static Task<double> BenchmarkSgemmVariant(ShapeProfile shape, string variant, CancellationToken ct)
    {
        if (!TryParseSgemmVariant(variant, out SgemmVariant typedVariant))
            throw new ArgumentException($"Unknown SGEMM variant '{variant}'.", nameof(variant));

        // Shape profile for GEMM is (M, N, K). Other ranks fall back to a
        // square-ish heuristic — pick the geometric mean as the side length
        // so the benchmark still runs something meaningful. Returning 0
        // would make the warmup skip this variant at that shape, which is
        // also acceptable.
        int[] dims = shape.Dimensions;
        int m, n, k;
        if (dims.Length >= 3)
        {
            m = dims[0]; n = dims[1]; k = dims[2];
        }
        else if (dims.Length == 2)
        {
            // [M, features] — treat features as N=K for square-ish GEMM.
            m = dims[0]; n = dims[1]; k = dims[1];
        }
        else
        {
            return Task.FromResult(0.0);
        }
        if (m <= 0 || n <= 0 || k <= 0) return Task.FromResult(0.0);

        // Compute allocation sizes in long so we can detect int-overflow
        // from large shapes BEFORE calling `new float[...]`. Overflowing
        // sizes would either wrap to a small/negative allocation (wrong
        // benchmark output) or push memory pressure into the tens of GB.
        // Return 0.0 (the agreed "not applicable" signal) so the warmup
        // driver skips this variant at this shape instead of throwing.
        long aLen = (long)m * k;
        long bLen = (long)k * n;
        long cLen = (long)m * n;
        if (aLen > int.MaxValue || bLen > int.MaxValue || cLen > int.MaxValue)
            return Task.FromResult(0.0);

        var a = new float[(int)aLen];
        var b = new float[(int)bLen];
        var c = new float[(int)cLen];
        var rng = new Random(0x515EE + (int)typedVariant);
        for (int i = 0; i < a.Length; i++) a[i] = (float)rng.NextDouble();
        for (int i = 0; i < b.Length; i++) b[i] = (float)rng.NextDouble();

        // Warm up — let JIT compile and L1 prime.
        SgemmExecutionMode executionMode = typedVariant == SgemmVariant.Parallel
            ? SgemmExecutionMode.Parallel
            : SgemmExecutionMode.Sequential;
        SimdGemm.SgemmForAutotune(a, b, c, m, k, n, executionMode);
        SimdGemm.SgemmForAutotune(a, b, c, m, k, n, executionMode);
        ct.ThrowIfCancellationRequested();

        const int iters = 5;
        long t0 = Stopwatch.GetTimestamp();
        for (int i = 0; i < iters; i++)
        {
            ct.ThrowIfCancellationRequested();
            SimdGemm.SgemmForAutotune(a, b, c, m, k, n, executionMode);
        }
        double secsPerIter = (Stopwatch.GetTimestamp() - t0) / (double)Stopwatch.Frequency / iters;
        if (secsPerIter <= 0) return Task.FromResult(0.0);
        double flops = 2.0 * m * k * n;
        return Task.FromResult(flops / 1e9 / secsPerIter);
    }

    private static IEnumerable<string> SparseMmVariants(ShapeProfile shape)
    {
        // CSR · dense vs dense · dense. Both are valid for any shape; the
        // benchmark times each at the supplied (rows, cols, k, density).
        yield return Serialize(SparseMmVariant.Csr);
        yield return Serialize(SparseMmVariant.Dense);
    }

    private static Task<double> BenchmarkSparseMmVariant(ShapeProfile shape, string variant, CancellationToken ct)
    {
        if (!TryParseSparseMmVariant(variant, out SparseMmVariant typedVariant))
            throw new ArgumentException($"Unknown sparse-matmul variant '{variant}'.", nameof(variant));

        // Shape profile is (rows, cols, k, densityPermille) where rows×k
        // is the sparse-LHS shape, k×cols is dense-RHS, densityPermille is
        // the fraction of A's entries that are non-zero (per-thousand so
        // the int[] dims slot doesn't need a float).
        int[] dims = shape.Dimensions;
        if (dims.Length < 4) return Task.FromResult(0.0);
        int rows = dims[0], cols = dims[1], k = dims[2];
        int permille = dims[3];
        if (rows <= 0 || cols <= 0 || k <= 0 || permille <= 0 || permille > 1000)
            return Task.FromResult(0.0);

        long aLen = (long)rows * k;
        long bLen = (long)k * cols;
        if (aLen > int.MaxValue || bLen > int.MaxValue) return Task.FromResult(0.0);

        var rng = new Random(0x5BA5E5 + (int)typedVariant);
        // Build a sparse A at the requested density.
        int nnzPerRow = (int)Math.Max(1, (long)k * permille / 1000);
        var rowPtr = new int[rows + 1];
        var colIdx = new int[rows * nnzPerRow];
        var values = new float[rows * nnzPerRow];
        int p = 0;
        for (int r = 0; r < rows; r++)
        {
            rowPtr[r] = p;
            // Sparse — sample nnzPerRow distinct columns.
            for (int j = 0; j < nnzPerRow; j++)
            {
                colIdx[p] = (int)(((long)j * k) / nnzPerRow);
                values[p] = (float)rng.NextDouble();
                p++;
            }
        }
        rowPtr[rows] = p;

        var bDense = new float[k * cols];
        for (int i = 0; i < bDense.Length; i++) bDense[i] = (float)rng.NextDouble();

        var output = new float[rows * cols];
        const int iters = 5;

        // Materialise the dense form ONCE outside the timed region.
        // Including ToDense inside the dense branch's timer would
        // charge the format-conversion cost to every dense iteration
        // and bias the autotuner toward "csr" for the wrong reason —
        // a real caller already has the dense representation when
        // they're choosing a kernel.
        float[] aDense = typedVariant == SparseMmVariant.Dense
            ? ToDense(rowPtr, colIdx, values, rows, k)
            : Array.Empty<float>();

        // Warm up.
        if (typedVariant == SparseMmVariant.Csr)
        {
            CsrDenseSimd.Multiply(rowPtr, colIdx, values, bDense, output, rows, cols);
            CsrDenseSimd.Multiply(rowPtr, colIdx, values, bDense, output, rows, cols);
        }
        else
        {
            SimdGemm.Sgemm(aDense, bDense, output, rows, k, cols);
            SimdGemm.Sgemm(aDense, bDense, output, rows, k, cols);
        }
        ct.ThrowIfCancellationRequested();

        long t0 = Stopwatch.GetTimestamp();
        if (typedVariant == SparseMmVariant.Csr)
        {
            for (int i = 0; i < iters; i++)
            {
                ct.ThrowIfCancellationRequested();
                CsrDenseSimd.Multiply(rowPtr, colIdx, values, bDense, output, rows, cols);
            }
        }
        else
        {
            for (int i = 0; i < iters; i++)
            {
                ct.ThrowIfCancellationRequested();
                SimdGemm.Sgemm(aDense, bDense, output, rows, k, cols);
            }
        }
        double secsPerIter = (Stopwatch.GetTimestamp() - t0) / (double)Stopwatch.Frequency / iters;
        if (secsPerIter <= 0) return Task.FromResult(0.0);
        // GFLOPs/s — sparse counts 2·nnz·cols, dense counts 2·rows·k·cols.
        double flops = typedVariant == SparseMmVariant.Csr
            ? 2.0 * (rows * (long)nnzPerRow) * cols
            : 2.0 * rows * k * cols;
        return Task.FromResult(flops / 1e9 / secsPerIter);
    }

    private static string Serialize(SgemmVariant variant) => variant switch
    {
        SgemmVariant.Sequential => "sequential",
        SgemmVariant.Parallel => "parallel",
        _ => throw new ArgumentOutOfRangeException(nameof(variant))
    };

    private static bool TryParseSgemmVariant(string value, out SgemmVariant variant)
    {
        switch (value)
        {
            case "sequential":
                variant = SgemmVariant.Sequential;
                return true;
            case "parallel":
                variant = SgemmVariant.Parallel;
                return true;
            default:
                variant = default;
                return false;
        }
    }

    private static string Serialize(SparseMmVariant variant) => variant switch
    {
        SparseMmVariant.Csr => "csr",
        SparseMmVariant.Dense => "dense",
        _ => throw new ArgumentOutOfRangeException(nameof(variant))
    };

    private static bool TryParseSparseMmVariant(string value, out SparseMmVariant variant)
    {
        switch (value)
        {
            case "csr":
                variant = SparseMmVariant.Csr;
                return true;
            case "dense":
                variant = SparseMmVariant.Dense;
                return true;
            default:
                variant = default;
                return false;
        }
    }

    private static float[] ToDense(int[] rowPtr, int[] colIdx, float[] values, int rows, int k)
    {
        var d = new float[rows * k];
        for (int r = 0; r < rows; r++)
            for (int p = rowPtr[r]; p < rowPtr[r + 1]; p++)
                d[r * k + colIdx[p]] = values[p];
        return d;
    }
}
