using AiDotNet.Tensors.Helpers;
using System;
using System.Collections.Concurrent;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// Intel oneDNN (Deep Neural Network Library) provider for optimized convolution operations.
/// Uses P/Invoke to call native oneDNN library for highly optimized CPU convolution.
///
/// Performance optimizations:
/// 1. Primitive caching - caches primitives by dimension key to avoid recreation overhead
/// 2. Pinned memory - uses GCHandle.Pinned to avoid buffer copies
/// 3. Memory object pooling - reuses memory objects and updates data handles
/// </summary>
internal static class OneDnnProvider
{
    private static readonly object InitLock = new object();
    private static bool _initialized;
    private static bool _available;
    private static IntPtr _engine;
    private static IntPtr _stream;
    private static bool TraceEnabled => AiDotNet.Tensors.Engines.CpuEngineOptions.TraceOneDnn;
    private static bool _resolverRegistered;

    // Primitive cache for avoiding recreation overhead
    private static readonly ConcurrentDictionary<Conv2DKey, CachedConv2D> _conv2DCache = new();
    private static readonly ConcurrentDictionary<EltwiseKey, CachedEltwise> _eltwiseCache = new();
    private static readonly ConcurrentDictionary<BinaryKey, CachedBinary> _binaryCache = new();
    private const int MaxCacheSize = 32; // Limit cache size to avoid memory bloat
    private const int MaxEltwiseCacheSize = 16; // Limit eltwise cache size
    private const int MaxBinaryCacheSize = 16; // Limit binary cache size
    private static readonly ConcurrentDictionary<SoftmaxKey, CachedSoftmax> _softmaxCache = new();
    private const int MaxSoftmaxCacheSize = 8;
    private static readonly ReaderWriterLockSlim _softmaxCacheLock = new(LockRecursionPolicy.NoRecursion);

    // Reader-writer locks to prevent use-after-free during cache eviction
    // These ensure that eviction doesn't happen while cached objects are in use
    private static readonly ReaderWriterLockSlim _eltwiseCacheLock = new(LockRecursionPolicy.NoRecursion);
    private static readonly ReaderWriterLockSlim _binaryCacheLock = new(LockRecursionPolicy.NoRecursion);

    // Serializes primitive EXECUTION. A cached primitive owns shared dnnl_memory
    // objects whose data handles are rebound per call (dnnl_memory_set_data_handle),
    // and the engine has a single shared _stream — neither is safe for concurrent
    // use. Without this, two threads executing the same cached primitive (or any two
    // sharing _stream) stomp each other's data handles → silently wrong results
    // (e.g. concurrent TensorAddInPlace in independent backward passes). The cache
    // R/W locks only guard eviction, NOT the set-handle+execute+wait sequence, which
    // the read lock lets run concurrently. Each execute already calls
    // dnnl_stream_wait (synchronous), so serializing here adds ~zero cost in the
    // common single-threaded case and only serializes genuinely concurrent submits.
    //
    // OPPORTUNISTIC, NON-BLOCKING gate. The bundled dnnl.dll uses a shared internal
    // threadpool, so two oneDNN primitives CANNOT execute at the same time (concurrent
    // dnnl_primitive_execute faults the process — confirmed by a crash dump and by the full
    // suite running clean with oneDNN disabled). Rather than BLOCK (serialize) — which would
    // defeat parallelism — each oneDNN entry does Monitor.TryEnter: if another thread is
    // already in oneDNN, it returns false WITHOUT waiting and the caller falls back to the
    // thread-safe, parallel managed AVX kernel. So one tape gets oneDNN while concurrent tapes
    // run truly in parallel on managed code, and concurrent oneDNN execution never happens.
    private static readonly object _executeLock = new object();

    // Acquire the oneDNN execute lock with mode-aware contention behavior. Returns true if the
    // caller should run the oneDNN primitive (and must Monitor.Exit(_executeLock) when done).
    //
    // In FAST mode: opportunistic (TryEnter). Contended -> false -> caller uses the parallel managed
    // kernel. Maximizes parallelism; the managed result differing in the last ULP doesn't matter.
    // TryEnter keeps oneDNN strictly one-at-a-time (the concurrent-execute crash guard).
    //
    // In DETERMINISTIC mode: SKIP oneDNN entirely (return false -> caller uses the managed kernel).
    // The managed deterministic kernels are bit-exact by contract, so taking the SAME (managed) path
    // every time is what reproducibility requires — and it sidesteps oneDNN completely. (An earlier
    // attempt BLOCKED here to force the oneDNN path instead; that fixed the Conv2D_IsDeterministic
    // flake but drove far more traffic through oneDNN and surfaced a fatal concurrent-oneDNN fault
    // under full-suite load. Skipping is both correct for determinism and strictly less oneDNN.)
    private static bool TryEnterExecute()
    {
        if (BlasProvider.IsDeterministicMode)
            return false;
        return System.Threading.Monitor.TryEnter(_executeLock);
    }

    // Per-thread oneDNN stream. A dnnl_stream is NOT safe to use from multiple threads
    // concurrently, but the engine IS thread-safe to share and primitives are stateless.
    // So each thread gets its own stream (lazily created from the shared engine) and the
    // execute paths bind data via per-call memory objects — enabling genuinely concurrent
    // execution with no global lock. Streams are tiny; per-thread instances are not
    // reclaimed until process exit (bounded by the live thread count).
    [ThreadStatic] private static IntPtr _threadStream;

    private static IntPtr GetThreadStream()
    {
        if (_threadStream == IntPtr.Zero)
        {
            if (_engine == IntPtr.Zero) return IntPtr.Zero;
            int rc = dnnl_stream_create(out _threadStream, _engine, 0 /* default flags */);
            if (rc != DnnlSuccess) { _threadStream = IntPtr.Zero; }
        }
        return _threadStream;
    }

    // USER scratchpad mode (dnnl_scratchpad_mode_user = 1). A shared, immutable attribute
    // handed to every primitive descriptor we create so the primitive does NOT use oneDNN's
    // single global library scratchpad — each EXECUTE provides its own scratchpad instead,
    // which is the only way concurrent executions are safe. Created once at init.
    private const int DnnlScratchpadModeUser = 1;
    private static IntPtr _userScratchpadAttr;

    // Per-thread scratchpad backing buffer (grown to the largest size seen). The scratchpad
    // holds a primitive's transient working memory; one per thread is sufficient because a
    // thread runs one oneDNN execute at a time. Never shared across threads.
    [ThreadStatic] private static IntPtr _scratchpadBuf;
    [ThreadStatic] private static long _scratchpadCap;

    private static IntPtr GetThreadScratchpad(long size)
    {
        if (size <= 0) return IntPtr.Zero;
        if (_scratchpadCap < size)
        {
            // Allocate the new buffer BEFORE freeing the old one. If AllocHGlobal throws
            // (e.g. OOM), the previous buffer and capacity stay valid — otherwise
            // _scratchpadBuf would be left pointing at freed memory and the next call would
            // hand a dangling pointer to dnnl_memory_create (use-after-free).
            IntPtr newBuf = Marshal.AllocHGlobal((IntPtr)size);
            if (_scratchpadBuf != IntPtr.Zero) Marshal.FreeHGlobal(_scratchpadBuf);
            _scratchpadBuf = newBuf;
            _scratchpadCap = size;
        }
        return _scratchpadBuf;
    }

    // Windows API for DLL search path manipulation
    [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
    private static extern bool SetDllDirectory(string lpPathName);

    // No static constructor — registration is lazy in EnsureInitialized().
    // Previous static constructor caused BenchmarkDotNet to hang because SetDllImportResolver
    // ran during type validation in the isolated benchmark process.

    private static void RegisterDllResolver()
    {
        if (_resolverRegistered) return;
        _resolverRegistered = true;

        // Through the shared registry, never SetDllImportResolver directly: .NET takes one resolver per assembly, so a
        // direct registration here, made first by a CPU convolution, left the registry's dispatcher uninstalled and every
        // later cuBLAS load fell through to the build-time name (cublas64_12), absent on a CUDA 13 machine.
        try
        {
            AiDotNet.Tensors.Engines.NativeLibraryResolverRegistry.Register((libraryName, assembly, searchPath) =>
            {
                if (libraryName != "dnnl")
                    return IntPtr.Zero;

                // Try app base directory
                var handle = TryLoadFromDirectory(AppContext.BaseDirectory);
                if (handle != IntPtr.Zero) return handle;

                // Try runtimes/win-x64/native (NuGet RID-specific layout)
                string ridDir = Path.Combine(AppContext.BaseDirectory, "runtimes", "win-x64", "native");
                if (Directory.Exists(ridDir))
                {
                    handle = TryLoadFromDirectory(ridDir);
                    if (handle != IntPtr.Zero) return handle;
                }

                // Try assembly directory
                string? assemblyDir = Path.GetDirectoryName(assembly.Location);
                if (assemblyDir is not null)
                {
                    handle = TryLoadFromDirectory(assemblyDir);
                    if (handle != IntPtr.Zero) return handle;
                }

                // Try default search
                if (NativeLibrary.TryLoad("dnnl", out var defaultHandle))
                    return defaultHandle;

                return IntPtr.Zero;
            });
        }
        catch (InvalidOperationException)
        {
            // Resolver already registered — non-fatal, use default library search.
        }
    }

    private static IntPtr TryLoadFromDirectory(string directory)
    {
        string dnnlPath = Path.Combine(directory, "dnnl.dll");

        if (!File.Exists(dnnlPath))
        {
            if (TraceEnabled) Console.WriteLine($"[oneDNN] dnnl.dll not found in: {directory}");
            return IntPtr.Zero;
        }

        if (TraceEnabled) Console.WriteLine($"[oneDNN] Found dnnl.dll in: {directory}");

        SetDllDirectory(directory);
        if (TraceEnabled) Console.WriteLine($"[oneDNN] Set DLL directory to: {directory}");

        if (NativeLibrary.TryLoad(dnnlPath, out IntPtr handle))
        {
            if (TraceEnabled) Console.WriteLine($"[oneDNN] Successfully loaded dnnl.dll");
            return handle;
        }

        if (TraceEnabled) Console.WriteLine($"[oneDNN] Failed to load dnnl.dll from: {dnnlPath}");
        SetDllDirectory(null!);
        return IntPtr.Zero;
    }

    #region oneDNN Constants

    private const int DnnlSuccess = 0;
    private const int DnnlCpu = 1;
    private const int DnnlForwardInference = 96;
    private const int DnnlConvolutionAuto = 3;
    private const int DnnlConvolutionDirect = 1;
    private const int DnnlConvolutionWinograd = 2;
    private const int DnnlF32 = 3;

    // Eltwise algorithms (from dnnl_types.h)
    private const int DnnlEltwiseRelu = 1;      // relu: max(0, x) or max(alpha*x, x)
    private const int DnnlEltwiseLogistic = 16; // logistic (sigmoid): 1/(1+exp(-x))

    // Binary algorithms (from dnnl_types.h)
    private const int DnnlBinaryAdd = 0x1fff0;  // binary_add = 131056
    private const int DnnlBinaryMul = 0x1fff1;  // binary_mul = 131057

    // Softmax algorithm (from dnnl_types.h — oneDNN 3.x)
    private const int DnnlSoftmaxAccurate = 0x30000;  // dnnl_softmax_accurate
    private const int DnnlSoftmaxLog = 0x30001;        // dnnl_softmax_log

    // Format tags (from dnnl_types.h)
    private const int DnnlFormatTagAny = 1;  // Let oneDNN choose optimal format (format_tag_any = 1, not 0)
    private const int DnnlFormatTagNCHW = 11; // abcd format for 4D tensors
    private const int DnnlFormatTagOIHW = 11; // Same as NCHW for weights

    // Argument indices (from dnnl_types.h)
    private const int DnnlArgSrc = 1;
    private const int DnnlArgSrc0 = 1;   // For binary ops
    private const int DnnlArgSrc1 = 2;   // For binary ops
    private const int DnnlArgBias = 3;
    private const int DnnlArgMean = 4;    // BatchNorm running mean
    private const int DnnlArgDst = 17;
    private const int DnnlArgWeights = 33;
    private const int DnnlArgVariance = 34; // BatchNorm running variance
    private const int DnnlArgScratchpad = 80;
    // Removed: DnnlPropForwardInference = 1 was incorrect. Use DnnlForwardInference = 96.
    private const int DnnlPoolingMax = 1; // max pooling algorithm

    // Query types
    private const int DnnlQuerySrcMd = 129;
    private const int DnnlQueryWeightsMd = 131;
    private const int DnnlQueryDstMd = 133;
    private const int DnnlQueryScratchpadMd = 132;

    #endregion

    #region Structs

    /// <summary>
    /// Execution argument for dnnl_primitive_execute.
    /// </summary>
    [StructLayout(LayoutKind.Explicit, Size = 16)]
    private struct DnnlExecArg
    {
        [FieldOffset(0)]
        public int Arg;
        [FieldOffset(8)]
        public IntPtr Memory;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct DnnlVersion
    {
        public int Major;
        public int Minor;
        public int Patch;
        public IntPtr Hash;
        public uint CpuRuntime;
        public uint GpuRuntime;
    }

    /// <summary>
    /// Cache key for Conv2D primitives.
    /// </summary>
    private readonly struct Conv2DKey : IEquatable<Conv2DKey>
    {
        public readonly int Batch;
        public readonly int InChannels;
        public readonly int Height;
        public readonly int Width;
        public readonly int OutChannels;
        public readonly int KernelH;
        public readonly int KernelW;
        public readonly int StrideH;
        public readonly int StrideW;
        public readonly int PadH;
        public readonly int PadW;
        public readonly int DilationH;
        public readonly int DilationW;

        public Conv2DKey(int batch, int inC, int h, int w, int outC, int kH, int kW,
            int strideH, int strideW, int padH, int padW, int dilH, int dilW)
        {
            Batch = batch;
            InChannels = inC;
            Height = h;
            Width = w;
            OutChannels = outC;
            KernelH = kH;
            KernelW = kW;
            StrideH = strideH;
            StrideW = strideW;
            PadH = padH;
            PadW = padW;
            DilationH = dilH;
            DilationW = dilW;
        }

        public bool Equals(Conv2DKey other) =>
            Batch == other.Batch && InChannels == other.InChannels &&
            Height == other.Height && Width == other.Width &&
            OutChannels == other.OutChannels && KernelH == other.KernelH && KernelW == other.KernelW &&
            StrideH == other.StrideH && StrideW == other.StrideW &&
            PadH == other.PadH && PadW == other.PadW &&
            DilationH == other.DilationH && DilationW == other.DilationW;

        public override bool Equals(object? obj) => obj is Conv2DKey other && Equals(other);

        public override int GetHashCode()
        {
            var hash = new HashCode();
            hash.Add(Batch);
            hash.Add(InChannels);
            hash.Add(Height);
            hash.Add(Width);
            hash.Add(OutChannels);
            hash.Add(KernelH);
            hash.Add(KernelW);
            hash.Add(StrideH);
            hash.Add(StrideW);
            hash.Add(PadH);
            hash.Add(PadW);
            hash.Add(DilationH);
            hash.Add(DilationW);
            return hash.ToHashCode();
        }
    }

    /// <summary>
    /// Cached Conv2D primitive with memory objects for reuse.
    /// Includes reorder primitives for optimal data formats when oneDNN chooses
    /// a different internal format than the user's NCHW format.
    /// </summary>
    private sealed class CachedConv2D : IDisposable
    {
        // Main convolution primitive
        public IntPtr Primitive;
        public IntPtr PrimDesc;

        // User format memory objects (for setting data handles)
        public IntPtr UserSrcMem;
        public IntPtr UserWeightsMem;
        public IntPtr UserDstMem;

        // Optimal format memory objects (for convolution execution)
        // These may point to the same memory as UserXxxMem if no reorder is needed
        public IntPtr ConvSrcMem;
        public IntPtr ConvWeightsMem;
        public IntPtr ConvDstMem;
        public IntPtr ScratchpadMem;

        // Reorder primitives (IntPtr.Zero if no reorder needed)
        public IntPtr SrcReorderPrim;
        public IntPtr WeightsReorderPrim;
        public IntPtr DstReorderPrim;

        // Memory descriptors (user format)
        public IntPtr UserSrcDesc;
        public IntPtr UserWeightsDesc;
        public IntPtr UserDstDesc;

        // Allocated buffers for reordered data (IntPtr.Zero if no reorder)
        public IntPtr ReorderedSrcBuffer;
        public IntPtr ReorderedWeightsBuffer;
        public IntPtr ReorderedDstBuffer;

        // Flags
        public bool NeedsSrcReorder;
        public bool NeedsWeightsReorder;
        public bool NeedsDstReorder;
        public bool WeightsReordered; // True after first weights reorder

        public int OutHeight;
        public int OutWidth;
        private bool _disposed;

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;

            // Free reorder primitives
            if (DstReorderPrim != IntPtr.Zero) dnnl_primitive_destroy(DstReorderPrim);
            if (WeightsReorderPrim != IntPtr.Zero) dnnl_primitive_destroy(WeightsReorderPrim);
            if (SrcReorderPrim != IntPtr.Zero) dnnl_primitive_destroy(SrcReorderPrim);

            // Free memory objects (only free Conv* if they are different from User*)
            if (ScratchpadMem != IntPtr.Zero) dnnl_memory_destroy(ScratchpadMem);
            if (ConvDstMem != IntPtr.Zero && ConvDstMem != UserDstMem) dnnl_memory_destroy(ConvDstMem);
            if (ConvWeightsMem != IntPtr.Zero && ConvWeightsMem != UserWeightsMem) dnnl_memory_destroy(ConvWeightsMem);
            if (ConvSrcMem != IntPtr.Zero && ConvSrcMem != UserSrcMem) dnnl_memory_destroy(ConvSrcMem);
            if (UserDstMem != IntPtr.Zero) dnnl_memory_destroy(UserDstMem);
            if (UserWeightsMem != IntPtr.Zero) dnnl_memory_destroy(UserWeightsMem);
            if (UserSrcMem != IntPtr.Zero) dnnl_memory_destroy(UserSrcMem);

            // Free primitives
            if (Primitive != IntPtr.Zero) dnnl_primitive_destroy(Primitive);
            if (PrimDesc != IntPtr.Zero) dnnl_primitive_desc_destroy(PrimDesc);

            // Free allocated buffers
            if (ReorderedDstBuffer != IntPtr.Zero) Marshal.FreeHGlobal(ReorderedDstBuffer);
            if (ReorderedWeightsBuffer != IntPtr.Zero) Marshal.FreeHGlobal(ReorderedWeightsBuffer);
            if (ReorderedSrcBuffer != IntPtr.Zero) Marshal.FreeHGlobal(ReorderedSrcBuffer);

            // Free memory descriptors
            if (UserDstDesc != IntPtr.Zero) dnnl_memory_desc_destroy(UserDstDesc);
            if (UserWeightsDesc != IntPtr.Zero) dnnl_memory_desc_destroy(UserWeightsDesc);
            if (UserSrcDesc != IntPtr.Zero) dnnl_memory_desc_destroy(UserSrcDesc);
        }
    }

    /// <summary>
    /// Cache key for eltwise primitives, keyed by algorithm and length.
    /// </summary>
    private readonly struct EltwiseKey : IEquatable<EltwiseKey>
    {
        public readonly int Algorithm;
        public readonly int Length;

        public EltwiseKey(int algorithm, int length)
        {
            Algorithm = algorithm;
            Length = length;
        }

        public bool Equals(EltwiseKey other) =>
            Algorithm == other.Algorithm && Length == other.Length;

        public override bool Equals(object? obj) => obj is EltwiseKey other && Equals(other);

        public override int GetHashCode() => HashCode.Combine(Algorithm, Length);
    }

    /// <summary>
    /// Cached eltwise primitive with memory object for reuse.
    /// </summary>
    private sealed class CachedEltwise : IDisposable
    {
        public IntPtr Primitive;
        public IntPtr PrimDesc;
        public IntPtr SrcDesc;
        public IntPtr ScratchpadDesc;   // const md owned by PrimDesc (do not destroy)
        public IntPtr SrcMem;
        private bool _disposed;

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;

            if (SrcMem != IntPtr.Zero) dnnl_memory_destroy(SrcMem);
            if (Primitive != IntPtr.Zero) dnnl_primitive_destroy(Primitive);
            if (PrimDesc != IntPtr.Zero) dnnl_primitive_desc_destroy(PrimDesc);
            if (SrcDesc != IntPtr.Zero) dnnl_memory_desc_destroy(SrcDesc);
        }
    }

    /// <summary>
    /// Cache key for binary primitives, keyed by algorithm and length.
    /// </summary>
    private readonly struct BinaryKey : IEquatable<BinaryKey>
    {
        public readonly int Algorithm;
        public readonly int Length;

        public BinaryKey(int algorithm, int length)
        {
            Algorithm = algorithm;
            Length = length;
        }

        public bool Equals(BinaryKey other) =>
            Algorithm == other.Algorithm && Length == other.Length;

        public override bool Equals(object? obj) => obj is BinaryKey other && Equals(other);

        public override int GetHashCode() => HashCode.Combine(Algorithm, Length);
    }

    /// <summary>
    /// Cached binary primitive with memory objects for reuse.
    /// </summary>
    private sealed class CachedBinary : IDisposable
    {
        public IntPtr Primitive;
        public IntPtr PrimDesc;
        public IntPtr Src0Desc;
        public IntPtr Src1Desc;
        public IntPtr DstDesc;
        public IntPtr ScratchpadDesc;   // const md owned by PrimDesc (do not destroy)
        public IntPtr Src0Mem;
        public IntPtr Src1Mem;
        public IntPtr DstMem;
        private bool _disposed;

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;

            if (Src0Mem != IntPtr.Zero) dnnl_memory_destroy(Src0Mem);
            if (Src1Mem != IntPtr.Zero) dnnl_memory_destroy(Src1Mem);
            if (DstMem != IntPtr.Zero) dnnl_memory_destroy(DstMem);
            if (Primitive != IntPtr.Zero) dnnl_primitive_destroy(Primitive);
            if (PrimDesc != IntPtr.Zero) dnnl_primitive_desc_destroy(PrimDesc);
            if (Src0Desc != IntPtr.Zero) dnnl_memory_desc_destroy(Src0Desc);
            if (Src1Desc != IntPtr.Zero) dnnl_memory_desc_destroy(Src1Desc);
            if (DstDesc != IntPtr.Zero) dnnl_memory_desc_destroy(DstDesc);
        }
    }

    /// <summary>
    /// Cache key for softmax primitives, keyed by outer size and axis size.
    /// </summary>
    private readonly struct SoftmaxKey : IEquatable<SoftmaxKey>
    {
        public readonly int OuterSize;
        public readonly int AxisSize;

        public SoftmaxKey(int outerSize, int axisSize)
        {
            OuterSize = outerSize;
            AxisSize = axisSize;
        }

        public bool Equals(SoftmaxKey other) =>
            OuterSize == other.OuterSize && AxisSize == other.AxisSize;

        public override bool Equals(object? obj) => obj is SoftmaxKey other && Equals(other);
        public override int GetHashCode() => HashCode.Combine(OuterSize, AxisSize);
    }

    /// <summary>
    /// Cached softmax primitive with source and destination memory objects.
    /// </summary>
    private sealed class CachedSoftmax : IDisposable
    {
        public IntPtr Primitive;
        public IntPtr PrimDesc;
        public IntPtr SrcDesc;
        public IntPtr DstDesc;
        public IntPtr ScratchpadDesc;   // const md owned by PrimDesc (do not destroy)
        public IntPtr SrcMem;
        public IntPtr DstMem;
        private bool _disposed;

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;

            if (SrcMem != IntPtr.Zero) dnnl_memory_destroy(SrcMem);
            if (DstMem != IntPtr.Zero) dnnl_memory_destroy(DstMem);
            if (Primitive != IntPtr.Zero) dnnl_primitive_destroy(Primitive);
            if (PrimDesc != IntPtr.Zero) dnnl_primitive_desc_destroy(PrimDesc);
            if (SrcDesc != IntPtr.Zero) dnnl_memory_desc_destroy(SrcDesc);
            if (DstDesc != IntPtr.Zero) dnnl_memory_desc_destroy(DstDesc);
        }
    }

    #endregion

    #region P/Invoke Declarations

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern int dnnl_engine_create(out IntPtr engine, int kind, int index);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern IntPtr dnnl_version();

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern int dnnl_engine_destroy(IntPtr engine);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern int dnnl_stream_create(out IntPtr stream, IntPtr engine, uint flags);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern int dnnl_stream_destroy(IntPtr stream);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern int dnnl_stream_wait(IntPtr stream);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern unsafe int dnnl_memory_desc_create_with_strides(
        out IntPtr memoryDesc,
        int ndims,
        long* dims,
        int dataType,
        long* strides);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern int dnnl_memory_desc_destroy(IntPtr memoryDesc);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern unsafe int dnnl_memory_desc_create_with_tag(
        out IntPtr memoryDesc,
        int ndims,
        long* dims,
        int dataType,
        int formatTag);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern int dnnl_reorder_primitive_desc_create(
        out IntPtr reorderPrimDesc,
        IntPtr srcMemDesc,
        IntPtr srcEngine,
        IntPtr dstMemDesc,
        IntPtr dstEngine,
        IntPtr attr);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern int dnnl_memory_desc_equal(IntPtr lhs, IntPtr rhs);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern long dnnl_memory_desc_get_size(IntPtr memoryDesc);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern int dnnl_memory_get_data_handle(IntPtr memory, out IntPtr handle);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern int dnnl_memory_create(
        out IntPtr memory,
        IntPtr memoryDesc,
        IntPtr engine,
        [ReadOnlyOperand] IntPtr handle);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern int dnnl_memory_destroy(IntPtr memory);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern int dnnl_memory_set_data_handle(IntPtr memory, [ReadOnlyOperand] IntPtr handle);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern unsafe int dnnl_convolution_forward_primitive_desc_create(
        out IntPtr primitiveDesc,
        IntPtr engine,
        int propKind,
        int algKind,
        IntPtr srcDesc,
        IntPtr weightsDesc,
        IntPtr biasDesc,
        IntPtr dstDesc,
        long* strides,
        long* dilates,
        long* paddingL,
        long* paddingR,
        IntPtr attr);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern int dnnl_primitive_desc_destroy(IntPtr primitiveDesc);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern IntPtr dnnl_primitive_desc_query_md(IntPtr primitiveDesc, int what, int index);

    // Primitive attributes — used to request USER scratchpad mode so each execution
    // supplies its own scratchpad (no shared global library scratchpad → concurrency-safe).
    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern int dnnl_primitive_attr_create(out IntPtr attr);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern int dnnl_primitive_attr_set_scratchpad_mode(IntPtr attr, int mode);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern int dnnl_primitive_attr_destroy(IntPtr attr);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern int dnnl_primitive_create(out IntPtr primitive, IntPtr primitiveDesc);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern int dnnl_primitive_destroy(IntPtr primitive);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern unsafe int dnnl_primitive_execute(
        IntPtr primitive,
        IntPtr stream,
        int nargs,
        DnnlExecArg* args);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern unsafe int dnnl_eltwise_forward_primitive_desc_create(
        out IntPtr primitiveDesc,
        IntPtr engine,
        int propKind,
        int algKind,
        IntPtr srcDesc,
        IntPtr dstDesc,
        float alpha,
        float beta,
        IntPtr attr);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern unsafe int dnnl_binary_primitive_desc_create(
        out IntPtr primitiveDesc,
        IntPtr engine,
        int algKind,
        IntPtr src0Desc,
        IntPtr src1Desc,
        IntPtr dstDesc,
        IntPtr attr);

    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern unsafe int dnnl_softmax_forward_primitive_desc_create(
        out IntPtr primitiveDesc,
        IntPtr engine,
        int propKind,
        int algorithm,
        IntPtr srcDesc,
        IntPtr dstDesc,
        int softmaxAxis,
        IntPtr attr);

    // Pooling forward primitive descriptor
    // oneDNN 3.x: dnnl_pooling_forward_primitive_desc_create(
    //   primitive_desc, engine, prop_kind, algorithm,
    //   src_desc, dst_desc,
    //   strides, kernel, dilation, padding_l, padding_r, attr)
    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern unsafe int dnnl_pooling_forward_primitive_desc_create(
        out IntPtr primitiveDesc,
        IntPtr engine,
        int propKind,
        int algorithm,
        IntPtr srcDesc,
        IntPtr dstDesc,
        IntPtr strides,     // int64[] strides
        IntPtr kernel,      // int64[] kernel sizes
        IntPtr dilation,    // int64[] dilations (0 = no dilation)
        IntPtr padL,        // int64[] padding left
        IntPtr padR,        // int64[] padding right
        IntPtr attr);

    // Batch normalization forward primitive descriptor
    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern unsafe int dnnl_batch_normalization_forward_primitive_desc_create(
        out IntPtr primitiveDesc,
        IntPtr engine,
        int propKind,
        IntPtr srcDesc,
        IntPtr dstDesc,
        float epsilon,
        uint flags,
        IntPtr attr);

    // oneDNN's stand-alone GEMM C API (dnnl_sgemm). JIT-compiles a shape-
    // specialized brgemm microkernel for the exact (M,N,K)/ISA — the same
    // mechanism MKL uses to beat a generic kernel on small-K/N shapes. oneDNN's
    // dnnl_sgemm interprets A/B/C as ROW-MAJOR (documented difference from
    // column-major cblas), which matches our Tensor<float> storage directly.
    // Signature: dnnl_status_t dnnl_sgemm(char transa, char transb,
    //   dnnl_dim_t M, N, K, float alpha, const float* A, dnnl_dim_t lda,
    //   const float* B, dnnl_dim_t ldb, float beta, float* C, dnnl_dim_t ldc);
    [DllImport("dnnl", CallingConvention = CallingConvention.Cdecl)]
    private static extern unsafe int dnnl_sgemm(
        byte transa, byte transb,
        long M, long N, long K, float alpha,
        [ReadOnlyOperand] float* A, long lda, [ReadOnlyOperand] float* B, long ldb,
        float beta, float* C, long ldc);

    // Pooling algorithm constants
    private const int DnnlPoolingAvgIncludePadding = 0x200;
    private const int DnnlPoolingAvgExcludePadding = 0x201;

    // BatchNorm flags
    private const uint DnnlUseGlobalStats = 0x1;
    private const uint DnnlUseScaleShift = 0x2; // oneDNN 2.x
    private const uint DnnlUseScale = 0x10;     // oneDNN 3.x
    private const uint DnnlUseShift = 0x20;     // oneDNN 3.x

    #endregion

    /// <summary>
    /// Returns true if oneDNN is available.
    /// </summary>
    // Convolutions oneDNN completed on this thread; tests use it to tell a conv oneDNN took from one no tracked route ran.
    [ThreadStatic] private static int t_conv2DRuns;
    internal static int Conv2DRunsOnThisThread => t_conv2DRuns;

    internal static bool IsAvailable
    {
        get
        {
            EnsureInitialized();
            return _available;
        }
    }

    /// <summary>
    /// Performs Conv2D using oneDNN with cached primitives and pinned memory for maximum performance.
    /// </summary>
    internal static unsafe bool TryConv2D(
        [ReadOnlyOperand] float* input, int batch, int inChannels, int height, int width,
        [ReadOnlyOperand] float* kernel, int outChannels, int kernelH, int kernelW,
        float* output, int outHeight, int outWidth,
        int strideH, int strideW, int padH, int padW, int dilationH, int dilationW)
    {
        // In deterministic mode, skip oneDNN entirely BEFORE any native setup (primitive
        // creation, cache population, descriptor/memory-object building). TryEnterExecute()
        // only gates the final execute step, so the deterministic "skip oneDNN" contract has
        // to be enforced here at the entry point to avoid wasted native work.
        if (BlasProvider.IsDeterministicMode) return false;

        // Gate all chatter behind the trace flag so production output stays clean.
        bool logThis = TraceEnabled;

        if (!EnsureInitialized())
        {
            if (logThis) Console.WriteLine("[oneDNN] TryConv2D: Not initialized");
            return false;
        }

        if (logThis)
        {
            Console.WriteLine($"[oneDNN] TryConv2D: batch={batch}, inC={inChannels}, H={height}, W={width}, outC={outChannels}, kH={kernelH}, kW={kernelW}");
        }

        // Create cache key
        var key = new Conv2DKey(batch, inChannels, height, width, outChannels, kernelH, kernelW,
            strideH, strideW, padH, padW, dilationH, dilationW);

        // Try to get cached primitive or create new one
        if (!_conv2DCache.TryGetValue(key, out var cached))
        {
            cached = CreateConv2DPrimitive(key, outHeight, outWidth, logThis);
            if (cached == null)
            {
                return false;
            }

            // Add to cache (limit cache size)
            if (_conv2DCache.Count >= MaxCacheSize)
            {
                // Remove a random entry to make room
                foreach (var k in _conv2DCache.Keys)
                {
                    if (_conv2DCache.TryRemove(k, out var removed))
                    {
                        removed.Dispose();
                        break;
                    }
                }
            }
            _conv2DCache[key] = cached;
            if (logThis) Console.WriteLine("[oneDNN] Created and cached new primitive");
        }
        else
        {
            if (logThis) Console.WriteLine("[oneDNN] Using cached primitive");
        }

        try
        {
            int status;

            // Conv uses shared cached memory objects + a shared scratchpad + the WeightsReordered
            // flag, so only one oneDNN op may run at a time. Opportunistic (non-blocking): if
            // another oneDNN op is running, bail so the caller uses the managed conv. See _executeLock.
            if (!TryEnterExecute()) return false;
            try
            {
            // Step 1: Set user memory data handles to point to user data
            status = dnnl_memory_set_data_handle(cached.UserSrcMem, (IntPtr)input);
            if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to set src handle: {status}"); return false; }

            status = dnnl_memory_set_data_handle(cached.UserWeightsMem, (IntPtr)kernel);
            if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to set weights handle: {status}"); return false; }

            status = dnnl_memory_set_data_handle(cached.UserDstMem, (IntPtr)output);
            if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to set dst handle: {status}"); return false; }

            // Step 2: Execute source reorder if needed (NCHW -> blocked format)
            if (cached.NeedsSrcReorder)
            {
                DnnlExecArg* srcReorderArgs = stackalloc DnnlExecArg[2];
                srcReorderArgs[0].Arg = DnnlArgSrc;
                srcReorderArgs[0].Memory = cached.UserSrcMem;
                srcReorderArgs[1].Arg = DnnlArgDst;
                srcReorderArgs[1].Memory = cached.ConvSrcMem;

                status = dnnl_primitive_execute(cached.SrcReorderPrim, _stream, 2, srcReorderArgs);
                if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Src reorder failed: {status}"); return false; }
            }

            // Step 3: Execute weights reorder if needed (only first time - weights are cached)
            if (cached.NeedsWeightsReorder && !cached.WeightsReordered)
            {
                DnnlExecArg* weightsReorderArgs = stackalloc DnnlExecArg[2];
                weightsReorderArgs[0].Arg = DnnlArgSrc;
                weightsReorderArgs[0].Memory = cached.UserWeightsMem;
                weightsReorderArgs[1].Arg = DnnlArgDst;
                weightsReorderArgs[1].Memory = cached.ConvWeightsMem;

                status = dnnl_primitive_execute(cached.WeightsReorderPrim, _stream, 2, weightsReorderArgs);
                if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Weights reorder failed: {status}"); return false; }

                cached.WeightsReordered = true;
                if (logThis) Console.WriteLine("[oneDNN] Weights reordered to blocked format (cached for future use)");
            }

            // Step 4: Execute convolution with optimal format memory objects
            DnnlExecArg* convArgs = stackalloc DnnlExecArg[4];
            convArgs[0].Arg = DnnlArgSrc;
            convArgs[0].Memory = cached.ConvSrcMem;
            convArgs[1].Arg = DnnlArgWeights;
            convArgs[1].Memory = cached.ConvWeightsMem;
            convArgs[2].Arg = DnnlArgDst;
            convArgs[2].Memory = cached.ConvDstMem;
            convArgs[3].Arg = DnnlArgScratchpad;
            convArgs[3].Memory = cached.ScratchpadMem;

            status = dnnl_primitive_execute(cached.Primitive, _stream, 4, convArgs);
            if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Conv execute failed: {status}"); return false; }

            // Step 5: Execute destination reorder if needed (blocked format -> NCHW)
            if (cached.NeedsDstReorder)
            {
                DnnlExecArg* dstReorderArgs = stackalloc DnnlExecArg[2];
                dstReorderArgs[0].Arg = DnnlArgSrc;
                dstReorderArgs[0].Memory = cached.ConvDstMem;
                dstReorderArgs[1].Arg = DnnlArgDst;
                dstReorderArgs[1].Memory = cached.UserDstMem;

                status = dnnl_primitive_execute(cached.DstReorderPrim, _stream, 2, dstReorderArgs);
                if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Dst reorder failed: {status}"); return false; }
            }

            dnnl_stream_wait(_stream);
            }
            finally { System.Threading.Monitor.Exit(_executeLock); }

            if (logThis)
            {
                Console.WriteLine("[oneDNN] Conv2D completed successfully");
            }
            t_conv2DRuns++;
            return true;
        }
        catch (Exception ex)
        {
            if (logThis)
            {
                Console.WriteLine($"[oneDNN] Conv2D exception: {ex.Message}");
            }
            return false;
        }
    }

    /// <summary>
    /// Performs in-place ReLU using oneDNN's optimized eltwise primitive with caching.
    /// </summary>
    /// <param name="data">Pointer to float array to transform in-place.</param>
    /// <param name="length">Number of elements.</param>
    /// <returns>True if successful, false if oneDNN not available or operation failed.</returns>
    internal static unsafe bool TryReLU(float* data, int length)
    {
        return TryEltwiseInPlace(data, length, DnnlEltwiseRelu);
    }

    /// <summary>
    /// Row-major single-precision GEMM via oneDNN's JIT'd kernel:
    /// C[M,N] = A[M,K] · B[K,N] (no transpose, alpha=1, beta=0). Returns false
    /// (no mutation) if oneDNN is unavailable so the caller can fall back to the
    /// managed kernel. oneDNN JIT-compiles a brgemm microkernel specialized for
    /// the exact shape/ISA — the head-to-head reference for "can a shape-
    /// specialized kernel close the managed-AVX2 GFLOP/s gap on small-K/N?".
    /// </summary>
    internal static unsafe bool TrySgemm([ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* c, int m, int k, int n)
    {
        if (!EnsureInitialized())
            return false;
        // Opportunistic (non-blocking): one oneDNN op at a time; contended -> managed fallback.
        if (!TryEnterExecute()) return false;
        try
        {
            const byte N = (byte)'N';
            int status = dnnl_sgemm(N, N, m, n, k, 1.0f, a, k, b, n, 0.0f, c, n);
            return status == DnnlSuccess;
        }
        finally { System.Threading.Monitor.Exit(_executeLock); }
    }

    /// <summary>
    /// Performs in-place Sigmoid using oneDNN's optimized eltwise primitive with caching.
    /// </summary>
    /// <param name="data">Pointer to float array to transform in-place.</param>
    /// <param name="length">Number of elements.</param>
    /// <returns>True if successful, false if oneDNN not available or operation failed.</returns>
    internal static unsafe bool TrySigmoid(float* data, int length)
    {
        return TryEltwiseInPlace(data, length, DnnlEltwiseLogistic);
    }

    /// <summary>
    /// Performs in-place eltwise operation using cached oneDNN primitives.
    /// Uses a reader-writer lock to prevent use-after-free during cache eviction.
    /// </summary>
    private static unsafe bool TryEltwiseInPlace(float* data, int length, int algorithm)
    {
        // Deterministic mode: skip oneDNN before any cache lookup or primitive creation.
        if (BlasProvider.IsDeterministicMode) return false;

        if (!EnsureInitialized())
            return false;

        var key = new EltwiseKey(algorithm, length);
        CachedEltwise? cached = null;

        // Acquire read lock to prevent eviction while we're using the cached object
        _eltwiseCacheLock.EnterReadLock();
        try
        {
            // Try to get cached primitive
            if (_eltwiseCache.TryGetValue(key, out cached))
            {
                // Cache hit - execute under read lock
                return ExecuteEltwiseOperation(cached, data);
            }
        }
        finally
        {
            _eltwiseCacheLock.ExitReadLock();
        }

        // Cache miss - need to create a new primitive under write lock
        _eltwiseCacheLock.EnterWriteLock();
        try
        {
            // Double-check after acquiring write lock (another thread may have added it)
            if (!_eltwiseCache.TryGetValue(key, out cached))
            {
                cached = CreateEltwisePrimitive(algorithm, length);
                if (cached == null)
                    return false;

                _eltwiseCache[key] = cached;

                // Perform eviction under write lock (safe - no readers can be using evicted entries)
                if (_eltwiseCache.Count > MaxEltwiseCacheSize)
                {
                    foreach (var k in _eltwiseCache.Keys)
                    {
                        if (!k.Equals(key) && _eltwiseCache.TryRemove(k, out var removed))
                        {
                            removed.Dispose();
                            break;
                        }
                    }
                }
            }

            // Execute the operation while still holding write lock
            // This eliminates the race window between lock release and re-acquisition
            return ExecuteEltwiseOperation(cached, data);
        }
        catch
        {
            return false;
        }
        finally
        {
            _eltwiseCacheLock.ExitWriteLock();
        }
    }

    /// <summary>
    /// Executes the eltwise operation on the given data using the cached primitive.
    /// Must be called while holding either a read or write lock on _eltwiseCacheLock.
    /// </summary>
    private static unsafe bool ExecuteEltwiseOperation(CachedEltwise cached, float* data)
    {
        // True-parallel: per-thread stream + a per-call memory object bound to this call's
        // data (shared primitive/descriptor are stateless/immutable). See ExecuteBinaryOperation.
        if (!TryEnterExecute()) return false;   // opportunistic — see _executeLock
        IntPtr mem = IntPtr.Zero, msp = IntPtr.Zero;
        try
        {
            IntPtr stream = GetThreadStream();
            if (stream == IntPtr.Zero) return false;
            if (dnnl_memory_create(out mem, cached.SrcDesc, _engine, (IntPtr)data) != DnnlSuccess) return false;

            // Execute eltwise in-place (src and dst point to the same memory).
            int nargs = 2;
            DnnlExecArg* args = stackalloc DnnlExecArg[3];
            args[0].Arg = DnnlArgSrc; args[0].Memory = mem;
            args[1].Arg = DnnlArgDst; args[1].Memory = mem;

            long spSize = cached.ScratchpadDesc != IntPtr.Zero ? dnnl_memory_desc_get_size(cached.ScratchpadDesc) : 0;
            if (spSize > 0)
            {
                if (dnnl_memory_create(out msp, cached.ScratchpadDesc, _engine, GetThreadScratchpad(spSize)) != DnnlSuccess) return false;
                args[2].Arg = DnnlArgScratchpad; args[2].Memory = msp;
                nargs = 3;
            }

            if (dnnl_primitive_execute(cached.Primitive, stream, nargs, args) != DnnlSuccess) return false;
            dnnl_stream_wait(stream);
            return true;
        }
        catch
        {
            return false;
        }
        finally
        {
            if (mem != IntPtr.Zero) dnnl_memory_destroy(mem);
            if (msp != IntPtr.Zero) dnnl_memory_destroy(msp);
            System.Threading.Monitor.Exit(_executeLock);
        }
    }

    /// <summary>
    /// Creates a new eltwise primitive for caching.
    /// </summary>
    private static unsafe CachedEltwise? CreateEltwisePrimitive(int algorithm, int length)
    {
        var cached = new CachedEltwise();

        try
        {
            // Create 1D memory descriptor for the data
            long* dims = stackalloc long[1];
            dims[0] = length;

            long* strides = stackalloc long[1];
            strides[0] = 1;

            int status = dnnl_memory_desc_create_with_strides(out cached.SrcDesc, 1, dims, DnnlF32, strides);
            if (status != DnnlSuccess)
            {
                cached.Dispose();
                return null;
            }

            // Create eltwise primitive descriptor (user-scratchpad for concurrency safety)
            status = dnnl_eltwise_forward_primitive_desc_create(
                out cached.PrimDesc, _engine, DnnlForwardInference, algorithm,
                cached.SrcDesc, cached.SrcDesc, 0.0f, 0.0f, _userScratchpadAttr);
            if (status != DnnlSuccess)
            {
                cached.Dispose();
                return null;
            }
            cached.ScratchpadDesc = dnnl_primitive_desc_query_md(cached.PrimDesc, DnnlQueryScratchpadMd, 0);

            // Create primitive
            status = dnnl_primitive_create(out cached.Primitive, cached.PrimDesc);
            if (status != DnnlSuccess)
            {
                cached.Dispose();
                return null;
            }

            // Create memory object with null handle (will be set on each call)
            status = dnnl_memory_create(out cached.SrcMem, cached.SrcDesc, _engine, IntPtr.Zero);
            if (status != DnnlSuccess)
            {
                cached.Dispose();
                return null;
            }

            return cached;
        }
        catch
        {
            cached.Dispose();
            return null;
        }
    }

    /// <summary>
    /// Performs element-wise addition using oneDNN's optimized binary primitive with caching.
    /// </summary>
    internal static unsafe bool TryAdd([ReadOnlyOperand] float* src0, [ReadOnlyOperand] float* src1, float* dst, int length)
    {
        return TryBinary(src0, src1, dst, length, DnnlBinaryAdd);
    }

    /// <summary>
    /// Performs element-wise multiplication using oneDNN's optimized binary primitive with caching.
    /// </summary>
    internal static unsafe bool TryMultiply([ReadOnlyOperand] float* src0, [ReadOnlyOperand] float* src1, float* dst, int length)
    {
        return TryBinary(src0, src1, dst, length, DnnlBinaryMul);
    }

    /// <summary>
    /// Performs softmax using oneDNN's fused SVML-accelerated implementation.
    /// oneDNN softmax is a single fused primitive — max, subtract, exp, sum, divide are all
    /// computed in 2 optimized passes with inlined SVML exp. This matches or beats TorchSharp's
    /// libtorch softmax which uses the same oneDNN/MKLDNN backend.
    /// </summary>
    /// <param name="input">Source data pointer (not modified).</param>
    /// <param name="output">Destination data pointer (receives softmax output).</param>
    /// <param name="outerSize">Number of independent softmax rows (batch * spatial).</param>
    /// <param name="axisSize">Size of the softmax axis (number of classes).</param>
    internal static unsafe bool TrySoftmax([ReadOnlyOperand] float* input, float* output, int outerSize, int axisSize)
    {
        // Deterministic mode: skip oneDNN before any cache lookup or primitive creation.
        if (BlasProvider.IsDeterministicMode) return false;

        if (!EnsureInitialized())
            return false;

        var key = new SoftmaxKey(outerSize, axisSize);
        CachedSoftmax? cached = null;

        _softmaxCacheLock.EnterReadLock();
        try
        {
            if (_softmaxCache.TryGetValue(key, out cached))
                return ExecuteSoftmaxOperation(cached, input, output);
        }
        finally
        {
            _softmaxCacheLock.ExitReadLock();
        }

        _softmaxCacheLock.EnterWriteLock();
        try
        {
            if (!_softmaxCache.TryGetValue(key, out cached))
            {
                cached = CreateSoftmaxPrimitive(outerSize, axisSize);
                if (cached == null)
                    return false;

                _softmaxCache[key] = cached;

                if (_softmaxCache.Count > MaxSoftmaxCacheSize)
                {
                    foreach (var k in _softmaxCache.Keys)
                    {
                        if (!k.Equals(key) && _softmaxCache.TryRemove(k, out var removed))
                        {
                            removed.Dispose();
                            break;
                        }
                    }
                }
            }

            return ExecuteSoftmaxOperation(cached, input, output);
        }
        catch
        {
            return false;
        }
        finally
        {
            _softmaxCacheLock.ExitWriteLock();
        }
    }

    private static unsafe bool ExecuteSoftmaxOperation(CachedSoftmax cached, [ReadOnlyOperand] float* src, float* dst)
    {
        // True-parallel: per-thread stream + per-call memory objects (see ExecuteBinaryOperation).
        if (!TryEnterExecute()) return false;   // opportunistic — see _executeLock
        IntPtr ms = IntPtr.Zero, md = IntPtr.Zero, msp = IntPtr.Zero;
        try
        {
            IntPtr stream = GetThreadStream();
            if (stream == IntPtr.Zero) return false;
            if (dnnl_memory_create(out ms, cached.SrcDesc, _engine, (IntPtr)src) != DnnlSuccess) return false;
            if (dnnl_memory_create(out md, cached.DstDesc, _engine, (IntPtr)dst) != DnnlSuccess) return false;

            int nargs = 2;
            DnnlExecArg* args = stackalloc DnnlExecArg[3];
            args[0].Arg = DnnlArgSrc; args[0].Memory = ms;
            args[1].Arg = DnnlArgDst; args[1].Memory = md;

            long spSize = cached.ScratchpadDesc != IntPtr.Zero ? dnnl_memory_desc_get_size(cached.ScratchpadDesc) : 0;
            if (spSize > 0)
            {
                if (dnnl_memory_create(out msp, cached.ScratchpadDesc, _engine, GetThreadScratchpad(spSize)) != DnnlSuccess) return false;
                args[2].Arg = DnnlArgScratchpad; args[2].Memory = msp;
                nargs = 3;
            }

            if (dnnl_primitive_execute(cached.Primitive, stream, nargs, args) != DnnlSuccess) return false;
            dnnl_stream_wait(stream);
            return true;
        }
        catch
        {
            return false;
        }
        finally
        {
            if (ms != IntPtr.Zero) dnnl_memory_destroy(ms);
            if (md != IntPtr.Zero) dnnl_memory_destroy(md);
            if (msp != IntPtr.Zero) dnnl_memory_destroy(msp);
            System.Threading.Monitor.Exit(_executeLock);
        }
    }

    private static unsafe CachedSoftmax? CreateSoftmaxPrimitive(int outerSize, int axisSize)
    {
        var cached = new CachedSoftmax();

        try
        {
            // Create 2D memory descriptor: [outerSize, axisSize]
            // Softmax is applied along axis 1 (the axisSize dimension)
            long* dims = stackalloc long[2];
            dims[0] = outerSize;
            dims[1] = axisSize;

            long* strides = stackalloc long[2];
            strides[0] = axisSize; // row-major: stride for dim 0 = axisSize
            strides[1] = 1;       // stride for dim 1 = 1

            int status = dnnl_memory_desc_create_with_strides(
                out cached.SrcDesc, 2, dims, DnnlF32, strides);
            if (status != DnnlSuccess) { cached.Dispose(); return null; }

            status = dnnl_memory_desc_create_with_strides(
                out cached.DstDesc, 2, dims, DnnlF32, strides);
            if (status != DnnlSuccess) { cached.Dispose(); return null; }

            // Create softmax primitive descriptor — axis=1 (softmax along the class dimension)
            status = dnnl_softmax_forward_primitive_desc_create(
                out cached.PrimDesc, _engine, DnnlForwardInference, DnnlSoftmaxAccurate,
                cached.SrcDesc, cached.DstDesc, 1, _userScratchpadAttr);
            if (status != DnnlSuccess) { cached.Dispose(); return null; }
            cached.ScratchpadDesc = dnnl_primitive_desc_query_md(cached.PrimDesc, DnnlQueryScratchpadMd, 0);

            // Create primitive
            status = dnnl_primitive_create(out cached.Primitive, cached.PrimDesc);
            if (status != DnnlSuccess) { cached.Dispose(); return null; }

            // Create memory objects with null handle
            status = dnnl_memory_create(out cached.SrcMem, cached.SrcDesc, _engine, IntPtr.Zero);
            if (status != DnnlSuccess) { cached.Dispose(); return null; }

            status = dnnl_memory_create(out cached.DstMem, cached.DstDesc, _engine, IntPtr.Zero);
            if (status != DnnlSuccess) { cached.Dispose(); return null; }

            return cached;
        }
        catch
        {
            cached.Dispose();
            return null;
        }
    }

    /// <summary>
    /// Performs binary operation using cached oneDNN primitives.
    /// Uses a reader-writer lock to prevent use-after-free during cache eviction.
    /// </summary>
    private static unsafe bool TryBinary([ReadOnlyOperand] float* src0, [ReadOnlyOperand] float* src1, float* dst, int length, int algorithm)
    {
        // Deterministic mode: skip oneDNN before any cache lookup or primitive creation.
        if (BlasProvider.IsDeterministicMode) return false;

        if (!EnsureInitialized())
            return false;

        var key = new BinaryKey(algorithm, length);
        CachedBinary? cached = null;

        // Acquire read lock to prevent eviction while we're using the cached object
        _binaryCacheLock.EnterReadLock();
        try
        {
            // Try to get cached primitive
            if (_binaryCache.TryGetValue(key, out cached))
            {
                // Cache hit - execute under read lock
                return ExecuteBinaryOperation(cached, src0, src1, dst);
            }
        }
        finally
        {
            _binaryCacheLock.ExitReadLock();
        }

        // Cache miss - need to create a new primitive under write lock
        _binaryCacheLock.EnterWriteLock();
        try
        {
            // Double-check after acquiring write lock (another thread may have added it)
            if (!_binaryCache.TryGetValue(key, out cached))
            {
                cached = CreateBinaryPrimitive(algorithm, length);
                if (cached == null)
                    return false;

                _binaryCache[key] = cached;

                // Perform eviction under write lock (safe - no readers can be using evicted entries)
                if (_binaryCache.Count > MaxBinaryCacheSize)
                {
                    foreach (var k in _binaryCache.Keys)
                    {
                        // Don't evict the entry we just added
                        if (!k.Equals(key) && _binaryCache.TryRemove(k, out var removed))
                        {
                            removed.Dispose();
                            break;
                        }
                    }
                }
            }

            // Execute the operation while still holding write lock
            // This eliminates the race window between lock release and re-acquisition
            return ExecuteBinaryOperation(cached, src0, src1, dst);
        }
        catch
        {
            return false;
        }
        finally
        {
            _binaryCacheLock.ExitWriteLock();
        }
    }

    /// <summary>
    /// Executes the binary operation on the given data using the cached primitive.
    /// Must be called while holding either a read or write lock on _binaryCacheLock.
    /// </summary>
    private static unsafe bool ExecuteBinaryOperation(CachedBinary cached, [ReadOnlyOperand] float* src0, [ReadOnlyOperand] float* src1, float* dst)
    {
        // TRUE-PARALLEL execution (no global lock). The cached PRIMITIVE and memory
        // DESCRIPTORS are immutable and oneDNN primitives are stateless/thread-safe, so they
        // are shared. The only per-call state — the data handles and the stream — is made
        // thread-local: create fresh dnnl_memory objects bound to THIS call's pointers (from
        // the cached descriptors) and run on a PER-THREAD stream. Nothing mutable is shared
        // across threads, so independent threads execute concurrently. (The old design rebound
        // shared memory handles on a single shared stream — undefined under concurrency and the
        // source of the dnnl.dll access violations.)
        // Opportunistic: if another thread is already in oneDNN, bail (caller uses the managed
        // kernel) — never block, never run two oneDNN executes at once. See _executeLock.
        if (!TryEnterExecute()) return false;
        IntPtr m0 = IntPtr.Zero, m1 = IntPtr.Zero, md = IntPtr.Zero, msp = IntPtr.Zero;
        try
        {
            IntPtr stream = GetThreadStream();
            if (stream == IntPtr.Zero) return false;
            if (dnnl_memory_create(out m0, cached.Src0Desc, _engine, (IntPtr)src0) != DnnlSuccess) return false;
            if (dnnl_memory_create(out m1, cached.Src1Desc, _engine, (IntPtr)src1) != DnnlSuccess) return false;
            if (dnnl_memory_create(out md, cached.DstDesc, _engine, (IntPtr)dst) != DnnlSuccess) return false;

            int nargs = 3;
            DnnlExecArg* args = stackalloc DnnlExecArg[4];
            args[0].Arg = DnnlArgSrc0; args[0].Memory = m0;
            args[1].Arg = DnnlArgSrc1; args[1].Memory = m1;
            args[2].Arg = DnnlArgDst;  args[2].Memory = md;

            // Per-call scratchpad bound to this thread's buffer (user-scratchpad mode).
            long spSize = cached.ScratchpadDesc != IntPtr.Zero ? dnnl_memory_desc_get_size(cached.ScratchpadDesc) : 0;
            if (spSize > 0)
            {
                IntPtr spBuf = GetThreadScratchpad(spSize);
                if (dnnl_memory_create(out msp, cached.ScratchpadDesc, _engine, spBuf) != DnnlSuccess) return false;
                args[3].Arg = DnnlArgScratchpad; args[3].Memory = msp;
                nargs = 4;
            }

            if (dnnl_primitive_execute(cached.Primitive, stream, nargs, args) != DnnlSuccess) return false;
            dnnl_stream_wait(stream);
            return true;
        }
        catch
        {
            return false;
        }
        finally
        {
            if (m0 != IntPtr.Zero) dnnl_memory_destroy(m0);
            if (m1 != IntPtr.Zero) dnnl_memory_destroy(m1);
            if (md != IntPtr.Zero) dnnl_memory_destroy(md);
            if (msp != IntPtr.Zero) dnnl_memory_destroy(msp);
            System.Threading.Monitor.Exit(_executeLock);
        }
    }

    /// <summary>
    /// Creates a new binary primitive for caching.
    /// </summary>
    private static unsafe CachedBinary? CreateBinaryPrimitive(int algorithm, int length)
    {
        var cached = new CachedBinary();

        try
        {
            // Create 1D memory descriptor for the data
            long* dims = stackalloc long[1];
            dims[0] = length;

            long* strides = stackalloc long[1];
            strides[0] = 1;

            int status = dnnl_memory_desc_create_with_strides(out cached.Src0Desc, 1, dims, DnnlF32, strides);
            if (status != DnnlSuccess)
            {
                cached.Dispose();
                return null;
            }

            status = dnnl_memory_desc_create_with_strides(out cached.Src1Desc, 1, dims, DnnlF32, strides);
            if (status != DnnlSuccess)
            {
                cached.Dispose();
                return null;
            }

            status = dnnl_memory_desc_create_with_strides(out cached.DstDesc, 1, dims, DnnlF32, strides);
            if (status != DnnlSuccess)
            {
                cached.Dispose();
                return null;
            }

            // Create binary primitive descriptor
            status = dnnl_binary_primitive_desc_create(
                out cached.PrimDesc, _engine, algorithm,
                cached.Src0Desc, cached.Src1Desc, cached.DstDesc, _userScratchpadAttr);
            if (status != DnnlSuccess)
            {
                cached.Dispose();
                return null;
            }

            // User-scratchpad: record the scratchpad descriptor so each execute can supply its
            // own scratchpad buffer (concurrency-safe). Const md owned by PrimDesc — do not free.
            cached.ScratchpadDesc = dnnl_primitive_desc_query_md(cached.PrimDesc, DnnlQueryScratchpadMd, 0);

            // Create primitive
            status = dnnl_primitive_create(out cached.Primitive, cached.PrimDesc);
            if (status != DnnlSuccess)
            {
                cached.Dispose();
                return null;
            }

            // Create memory objects with null handles (will be set on each call)
            status = dnnl_memory_create(out cached.Src0Mem, cached.Src0Desc, _engine, IntPtr.Zero);
            if (status != DnnlSuccess)
            {
                cached.Dispose();
                return null;
            }

            status = dnnl_memory_create(out cached.Src1Mem, cached.Src1Desc, _engine, IntPtr.Zero);
            if (status != DnnlSuccess)
            {
                cached.Dispose();
                return null;
            }

            status = dnnl_memory_create(out cached.DstMem, cached.DstDesc, _engine, IntPtr.Zero);
            if (status != DnnlSuccess)
            {
                cached.Dispose();
                return null;
            }

            return cached;
        }
        catch
        {
            cached.Dispose();
            return null;
        }
    }

    /// <summary>
    /// Creates a new Conv2D primitive with all associated memory objects.
    /// Uses "any" format descriptors to let oneDNN choose optimal data layouts,
    /// with reorder primitives for format conversion.
    /// </summary>
    private static unsafe CachedConv2D? CreateConv2DPrimitive(Conv2DKey key, int outHeight, int outWidth, bool logThis)
    {
        var cached = new CachedConv2D { OutHeight = outHeight, OutWidth = outWidth };

        IntPtr anySrcDesc = IntPtr.Zero;
        IntPtr anyWeightsDesc = IntPtr.Zero;
        IntPtr anyDstDesc = IntPtr.Zero;

        try
        {
            // Create dimension arrays
            long* srcDims = stackalloc long[4];
            srcDims[0] = key.Batch;
            srcDims[1] = key.InChannels;
            srcDims[2] = key.Height;
            srcDims[3] = key.Width;

            long* weightsDims = stackalloc long[4];
            weightsDims[0] = key.OutChannels;
            weightsDims[1] = key.InChannels;
            weightsDims[2] = key.KernelH;
            weightsDims[3] = key.KernelW;

            long* dstDims = stackalloc long[4];
            dstDims[0] = key.Batch;
            dstDims[1] = key.OutChannels;
            dstDims[2] = outHeight;
            dstDims[3] = outWidth;

            long* stridesArr = stackalloc long[2];
            stridesArr[0] = key.StrideH;
            stridesArr[1] = key.StrideW;

            long* dilatesArr = stackalloc long[2];
            dilatesArr[0] = key.DilationH - 1;
            dilatesArr[1] = key.DilationW - 1;

            long* paddingLArr = stackalloc long[2];
            paddingLArr[0] = key.PadH;
            paddingLArr[1] = key.PadW;

            long* paddingRArr = stackalloc long[2];
            paddingRArr[0] = key.PadH;
            paddingRArr[1] = key.PadW;

            // Create NCHW strides for user format
            long* srcStrides = stackalloc long[4];
            srcStrides[0] = (long)key.InChannels * key.Height * key.Width;
            srcStrides[1] = (long)key.Height * key.Width;
            srcStrides[2] = key.Width;
            srcStrides[3] = 1;

            long* weightsStrides = stackalloc long[4];
            weightsStrides[0] = (long)key.InChannels * key.KernelH * key.KernelW;
            weightsStrides[1] = (long)key.KernelH * key.KernelW;
            weightsStrides[2] = key.KernelW;
            weightsStrides[3] = 1;

            long* dstStrides = stackalloc long[4];
            dstStrides[0] = (long)key.OutChannels * outHeight * outWidth;
            dstStrides[1] = (long)outHeight * outWidth;
            dstStrides[2] = outWidth;
            dstStrides[3] = 1;

            // Create user format memory descriptors (plain NCHW using strides)
            int status = dnnl_memory_desc_create_with_strides(out cached.UserSrcDesc, 4, srcDims, DnnlF32, srcStrides);
            if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create user src desc: {status}"); cached.Dispose(); return null; }

            status = dnnl_memory_desc_create_with_strides(out cached.UserWeightsDesc, 4, weightsDims, DnnlF32, weightsStrides);
            if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create user weights desc: {status}"); cached.Dispose(); return null; }

            status = dnnl_memory_desc_create_with_strides(out cached.UserDstDesc, 4, dstDims, DnnlF32, dstStrides);
            if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create user dst desc: {status}"); cached.Dispose(); return null; }

            // Determine whether to use format_tag_any (blocked formats) or user format (NCHW)
            // Blocked formats enable brgconv algorithm which is ~6x faster than GEMM, even with reorder overhead
            // Only skip for very small tensors where primitive overhead dominates
            long outputElements = (long)key.Batch * key.OutChannels * outHeight * outWidth;
            bool useBlockedFormat = outputElements >= 8 * 1024; // 8K elements (~32KB output) - use blocked for most cases

            if (logThis)
            {
                Console.WriteLine($"[oneDNN] Output elements: {outputElements}, using blocked format: {useBlockedFormat}");
            }

            if (useBlockedFormat)
            {
                // Create "any" format descriptors to let oneDNN choose optimal layout
                // This enables blocked formats (nChw16c) which allow Winograd for 3x3 kernels
                status = dnnl_memory_desc_create_with_tag(out anySrcDesc, 4, srcDims, DnnlF32, DnnlFormatTagAny);
                if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create any src desc: {status}"); cached.Dispose(); return null; }

                status = dnnl_memory_desc_create_with_tag(out anyWeightsDesc, 4, weightsDims, DnnlF32, DnnlFormatTagAny);
                if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create any weights desc: {status}"); cached.Dispose(); return null; }

                status = dnnl_memory_desc_create_with_tag(out anyDstDesc, 4, dstDims, DnnlF32, DnnlFormatTagAny);
                if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create any dst desc: {status}"); cached.Dispose(); return null; }

                // Create convolution primitive descriptor with "any" format descriptors
                status = dnnl_convolution_forward_primitive_desc_create(
                    out cached.PrimDesc, _engine, DnnlForwardInference, DnnlConvolutionAuto,
                    anySrcDesc, anyWeightsDesc, IntPtr.Zero, anyDstDesc,
                    stridesArr, dilatesArr, paddingLArr, paddingRArr, IntPtr.Zero);
            }
            else
            {
                // Use user format (NCHW) directly to avoid reorder overhead for small tensors
                status = dnnl_convolution_forward_primitive_desc_create(
                    out cached.PrimDesc, _engine, DnnlForwardInference, DnnlConvolutionAuto,
                    cached.UserSrcDesc, cached.UserWeightsDesc, IntPtr.Zero, cached.UserDstDesc,
                    stridesArr, dilatesArr, paddingLArr, paddingRArr, IntPtr.Zero);
            }
            if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create conv prim desc: {status}"); cached.Dispose(); return null; }

            // Query the memory descriptors that oneDNN chose
            IntPtr convSrcDesc = dnnl_primitive_desc_query_md(cached.PrimDesc, DnnlQuerySrcMd, 0);
            IntPtr convWeightsDesc = dnnl_primitive_desc_query_md(cached.PrimDesc, DnnlQueryWeightsMd, 0);
            IntPtr convDstDesc = dnnl_primitive_desc_query_md(cached.PrimDesc, DnnlQueryDstMd, 0);
            IntPtr scratchpadDesc = dnnl_primitive_desc_query_md(cached.PrimDesc, DnnlQueryScratchpadMd, 0);

            if (convSrcDesc == IntPtr.Zero || convWeightsDesc == IntPtr.Zero || convDstDesc == IntPtr.Zero)
            {
                if (logThis) Console.WriteLine("[oneDNN] Queried memory descriptors are null");
                cached.Dispose();
                return null;
            }

            // Check if reorders are needed by comparing user format with oneDNN's chosen format
            cached.NeedsSrcReorder = dnnl_memory_desc_equal(cached.UserSrcDesc, convSrcDesc) == 0;
            cached.NeedsWeightsReorder = dnnl_memory_desc_equal(cached.UserWeightsDesc, convWeightsDesc) == 0;
            cached.NeedsDstReorder = dnnl_memory_desc_equal(cached.UserDstDesc, convDstDesc) == 0;

            if (logThis)
            {
                Console.WriteLine($"[oneDNN] Reorder needed: src={cached.NeedsSrcReorder}, weights={cached.NeedsWeightsReorder}, dst={cached.NeedsDstReorder}");
            }

            // Create primitive
            status = dnnl_primitive_create(out cached.Primitive, cached.PrimDesc);
            if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create primitive: {status}"); cached.Dispose(); return null; }

            // Create user format memory objects
            status = dnnl_memory_create(out cached.UserSrcMem, cached.UserSrcDesc, _engine, IntPtr.Zero);
            if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create user src mem: {status}"); cached.Dispose(); return null; }

            status = dnnl_memory_create(out cached.UserWeightsMem, cached.UserWeightsDesc, _engine, IntPtr.Zero);
            if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create user weights mem: {status}"); cached.Dispose(); return null; }

            status = dnnl_memory_create(out cached.UserDstMem, cached.UserDstDesc, _engine, IntPtr.Zero);
            if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create user dst mem: {status}"); cached.Dispose(); return null; }

            // Create reorder primitives and allocate buffers if needed
            if (cached.NeedsSrcReorder)
            {
                long srcSize = dnnl_memory_desc_get_size(convSrcDesc);
                cached.ReorderedSrcBuffer = Marshal.AllocHGlobal((IntPtr)srcSize);

                status = dnnl_memory_create(out cached.ConvSrcMem, convSrcDesc, _engine, cached.ReorderedSrcBuffer);
                if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create conv src mem: {status}"); cached.Dispose(); return null; }

                // Create reorder primitive: user src -> conv src
                status = dnnl_reorder_primitive_desc_create(out IntPtr srcReorderPrimDesc,
                    cached.UserSrcDesc, _engine, convSrcDesc, _engine, IntPtr.Zero);
                if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create src reorder prim desc: {status}"); cached.Dispose(); return null; }

                status = dnnl_primitive_create(out cached.SrcReorderPrim, srcReorderPrimDesc);
                dnnl_primitive_desc_destroy(srcReorderPrimDesc);
                if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create src reorder prim: {status}"); cached.Dispose(); return null; }
            }
            else
            {
                // No reorder needed - conv uses user memory directly
                cached.ConvSrcMem = cached.UserSrcMem;
            }

            if (cached.NeedsWeightsReorder)
            {
                long weightsSize = dnnl_memory_desc_get_size(convWeightsDesc);
                cached.ReorderedWeightsBuffer = Marshal.AllocHGlobal((IntPtr)weightsSize);

                status = dnnl_memory_create(out cached.ConvWeightsMem, convWeightsDesc, _engine, cached.ReorderedWeightsBuffer);
                if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create conv weights mem: {status}"); cached.Dispose(); return null; }

                // Create reorder primitive: user weights -> conv weights
                status = dnnl_reorder_primitive_desc_create(out IntPtr weightsReorderPrimDesc,
                    cached.UserWeightsDesc, _engine, convWeightsDesc, _engine, IntPtr.Zero);
                if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create weights reorder prim desc: {status}"); cached.Dispose(); return null; }

                status = dnnl_primitive_create(out cached.WeightsReorderPrim, weightsReorderPrimDesc);
                dnnl_primitive_desc_destroy(weightsReorderPrimDesc);
                if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create weights reorder prim: {status}"); cached.Dispose(); return null; }
            }
            else
            {
                cached.ConvWeightsMem = cached.UserWeightsMem;
            }

            if (cached.NeedsDstReorder)
            {
                long dstSize = dnnl_memory_desc_get_size(convDstDesc);
                cached.ReorderedDstBuffer = Marshal.AllocHGlobal((IntPtr)dstSize);

                status = dnnl_memory_create(out cached.ConvDstMem, convDstDesc, _engine, cached.ReorderedDstBuffer);
                if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create conv dst mem: {status}"); cached.Dispose(); return null; }

                // Create reorder primitive: conv dst -> user dst
                status = dnnl_reorder_primitive_desc_create(out IntPtr dstReorderPrimDesc,
                    convDstDesc, _engine, cached.UserDstDesc, _engine, IntPtr.Zero);
                if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create dst reorder prim desc: {status}"); cached.Dispose(); return null; }

                status = dnnl_primitive_create(out cached.DstReorderPrim, dstReorderPrimDesc);
                dnnl_primitive_desc_destroy(dstReorderPrimDesc);
                if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create dst reorder prim: {status}"); cached.Dispose(); return null; }
            }
            else
            {
                cached.ConvDstMem = cached.UserDstMem;
            }

            // Create scratchpad memory
            IntPtr scratchpadDescToUse = scratchpadDesc != IntPtr.Zero ? scratchpadDesc : cached.UserDstDesc;
            status = dnnl_memory_create(out cached.ScratchpadMem, scratchpadDescToUse, _engine, IntPtr.Zero);
            if (status != DnnlSuccess) { if (logThis) Console.WriteLine($"[oneDNN] Failed to create scratchpad mem: {status}"); cached.Dispose(); return null; }

            return cached;
        }
        catch (Exception ex)
        {
            if (logThis) Console.WriteLine($"[oneDNN] CreateConv2DPrimitive exception: {ex.Message}");
            cached.Dispose();
            return null;
        }
        finally
        {
            // Clean up "any" format descriptors (they're no longer needed after primitive creation)
            if (anySrcDesc != IntPtr.Zero) dnnl_memory_desc_destroy(anySrcDesc);
            if (anyWeightsDesc != IntPtr.Zero) dnnl_memory_desc_destroy(anyWeightsDesc);
            if (anyDstDesc != IntPtr.Zero) dnnl_memory_desc_destroy(anyDstDesc);
        }
    }

    private static bool EnsureInitialized()
    {
        if (_initialized)
            return _available;

        lock (InitLock)
        {
            if (_initialized)
                return _available;

            // Explicit opt-out: CpuEngineOptions.OneDnn = false (or the deprecated AIDOTNET_DISABLE_ONEDNN=1) forces the
            // managed fallback even when dnnl.dll is present (supply-chain-independence escape hatch / A-B
            // benchmarking). Honored before any native load.
            if (!AiDotNet.Tensors.Engines.CpuEngineOptions.OneDnn)
            {
                _initialized = true;
                _available = false;
                if (TraceEnabled) Console.WriteLine("[oneDNN] Disabled via AIDOTNET_DISABLE_ONEDNN");
                return false;
            }

            // Pre-load dnnl.dll before registering resolver or calling P/Invoke.
            // This prevents P/Invoke from hanging when the dll can't be found.
            IntPtr dnnlHandle = IntPtr.Zero;
            string[] searchPaths = new[]
            {
                Path.Combine(AppContext.BaseDirectory, "dnnl.dll"),
                Path.Combine(AppContext.BaseDirectory, "runtimes", "win-x64", "native", "dnnl.dll"),
            };
            foreach (var path in searchPaths)
            {
                if (File.Exists(path) && NativeLibrary.TryLoad(path, out dnnlHandle))
                    break;
            }
            if (dnnlHandle == IntPtr.Zero)
            {
                // Try default system search as last resort
                NativeLibrary.TryLoad("dnnl", out dnnlHandle);
            }
            if (dnnlHandle == IntPtr.Zero)
            {
                _initialized = true;
                _available = false;
                return false;
            }

            // Register resolver AFTER we know dnnl.dll exists (avoids hang on missing dll)
            RegisterDllResolver();

            _available = TryInitialize();
            _initialized = true;
            return _available;
        }
    }

    private static bool TryInitialize()
    {
        try
        {
            try
            {
                IntPtr versionPtr = dnnl_version();
                if (versionPtr != IntPtr.Zero && TraceEnabled)
                {
                    var version = Marshal.PtrToStructure<DnnlVersion>(versionPtr);
                    Console.WriteLine($"[oneDNN] Version: {version.Major}.{version.Minor}.{version.Patch}");
                }
            }
            catch
            {
                // Version check failed, continue anyway
            }

            Trace("[oneDNN] Initializing...");

            int status = dnnl_engine_create(out _engine, DnnlCpu, 0);
            if (status != DnnlSuccess)
            {
                Trace($"[oneDNN] Failed to create engine: status={status}");
                return false;
            }

            // Shared USER-scratchpad attribute for all primitive descriptors (concurrency-safe).
            if (dnnl_primitive_attr_create(out _userScratchpadAttr) == DnnlSuccess && _userScratchpadAttr != IntPtr.Zero)
                dnnl_primitive_attr_set_scratchpad_mode(_userScratchpadAttr, DnnlScratchpadModeUser);
            else
                _userScratchpadAttr = IntPtr.Zero;

            status = dnnl_stream_create(out _stream, _engine, 0);
            if (status != DnnlSuccess)
            {
                Trace($"[oneDNN] Failed to create stream: status={status}");
                dnnl_engine_destroy(_engine);
                _engine = IntPtr.Zero;
                return false;
            }

            Trace("[oneDNN] Initialized successfully");
            return true;
        }
        catch (DllNotFoundException ex)
        {
            Trace($"[oneDNN] DLL not found: {ex.Message}");
            return false;
        }
        catch (Exception ex)
        {
            Trace($"[oneDNN] Initialization failed: {ex.Message}");
            return false;
        }
    }

    private static void Trace(string message)
    {
        if (TraceEnabled)
        {
            Console.WriteLine(message);
        }
    }

    /// <summary>
    /// Attempts MaxPool2D using oneDNN. Returns false if oneDNN is unavailable
    /// or the primitive creation fails (letting the caller fall back to C#).
    /// </summary>
    internal static unsafe bool TryMaxPool2D(
        float* input, float* output,
        int batch, int channels, int height, int width,
        int poolH, int poolW, int strideH, int strideW, int padH, int padW,
        int outH, int outW)
    {
        // Deterministic mode: skip oneDNN before building any descriptors or memory objects.
        if (BlasProvider.IsDeterministicMode) return false;

        if (!EnsureInitialized()) return false;

        try
        {
            // Create memory descriptors for NCHW layout
            long* srcDims = stackalloc long[] { batch, channels, height, width };
            long* dstDims = stackalloc long[] { batch, channels, outH, outW };
            long* kernel = stackalloc long[] { poolH, poolW };
            long* strides = stackalloc long[] { strideH, strideW };
            long* padding = stackalloc long[] { padH, padW };
            long* dilations = stackalloc long[] { 0, 0 };

            int rc;
            IntPtr srcDesc, dstDesc;
            rc = dnnl_memory_desc_create_with_tag(out srcDesc, 4, srcDims, DnnlF32, DnnlFormatTagNCHW);
            if (rc != 0) return false;
            rc = dnnl_memory_desc_create_with_tag(out dstDesc, 4, dstDims, DnnlF32, DnnlFormatTagNCHW);
            if (rc != 0) { dnnl_memory_desc_destroy(srcDesc); return false; }

            // Create pooling primitive descriptor
            rc = dnnl_pooling_forward_primitive_desc_create(
                out var primDesc, _engine, DnnlForwardInference,
                DnnlPoolingMax,
                srcDesc, dstDesc,
                (IntPtr)strides, (IntPtr)kernel, (IntPtr)dilations,
                (IntPtr)padding, (IntPtr)padding,
                IntPtr.Zero);

            if (rc != 0)
            {
                dnnl_memory_desc_destroy(srcDesc);
                dnnl_memory_desc_destroy(dstDesc);
                return false;
            }

            // Create primitive
            rc = dnnl_primitive_create(out var prim, primDesc);
            dnnl_primitive_desc_destroy(primDesc);
            if (rc != 0)
            {
                dnnl_memory_desc_destroy(srcDesc);
                dnnl_memory_desc_destroy(dstDesc);
                return false;
            }

            // Create memory objects (must happen BEFORE destroying descriptors)
            IntPtr srcMem = IntPtr.Zero, dstMem = IntPtr.Zero;
            rc = dnnl_memory_create(out srcMem, srcDesc, _engine, (IntPtr)input);
            if (rc != 0) { dnnl_memory_desc_destroy(srcDesc); dnnl_memory_desc_destroy(dstDesc); dnnl_primitive_destroy(prim); return false; }
            rc = dnnl_memory_create(out dstMem, dstDesc, _engine, (IntPtr)output);
            if (rc != 0) { dnnl_memory_destroy(srcMem); dnnl_memory_desc_destroy(srcDesc); dnnl_memory_desc_destroy(dstDesc); dnnl_primitive_destroy(prim); return false; }

            // Now safe to destroy descriptors
            dnnl_memory_desc_destroy(srcDesc);
            dnnl_memory_desc_destroy(dstDesc);

            // Execute on the per-thread stream (this path already uses per-call prim + memory,
            // so it is concurrent-safe once the stream is thread-local).
            DnnlExecArg* args = stackalloc DnnlExecArg[2];
            args[0] = new DnnlExecArg { Arg = DnnlArgSrc, Memory = srcMem };
            args[1] = new DnnlExecArg { Arg = DnnlArgDst, Memory = dstMem };
            // This per-call path uses oneDNN's library scratchpad, so only one oneDNN op may run
            // at a time. Opportunistic (non-blocking): bail to the managed path if contended.
            if (!TryEnterExecute())
            {
                dnnl_primitive_destroy(prim); dnnl_memory_destroy(srcMem); dnnl_memory_destroy(dstMem);
                return false;
            }
            try
            {
                IntPtr stream = GetThreadStream();
                rc = dnnl_primitive_execute(prim, stream, 2, args);
                dnnl_stream_wait(stream);
            }
            finally { System.Threading.Monitor.Exit(_executeLock); }
            dnnl_primitive_destroy(prim);
            dnnl_memory_destroy(srcMem);
            dnnl_memory_destroy(dstMem);

            return rc == 0;
        }
        catch
        {
            return false;
        }
    }

    /// <summary>
    /// Attempts BatchNorm inference using oneDNN. Returns false if unavailable.
    /// Uses global stats (running mean/variance) — inference mode only.
    /// </summary>
    internal static unsafe bool TryBatchNorm(
        float* input, float* output,
        float* gamma, float* beta,
        float* runningMean, float* runningVar,
        int batch, int channels, int height, int width,
        float epsilon)
    {
        // Deterministic mode: skip oneDNN before building any descriptors or memory objects.
        if (BlasProvider.IsDeterministicMode) return false;

        if (!EnsureInitialized()) return false;

        try
        {
            long* dims = stackalloc long[] { batch, channels, height, width };
            int rc;
            IntPtr srcDesc, dstDesc;
            rc = dnnl_memory_desc_create_with_tag(out srcDesc, 4, dims, DnnlF32, DnnlFormatTagNCHW);
            if (rc != 0) return false;
            rc = dnnl_memory_desc_create_with_tag(out dstDesc, 4, dims, DnnlF32, DnnlFormatTagNCHW);
            if (rc != 0) { dnnl_memory_desc_destroy(srcDesc); return false; }

            // Create batch norm primitive descriptor
            // Flags: use global stats (inference) + scale + shift
            uint flags = DnnlUseGlobalStats | DnnlUseScale | DnnlUseShift;
            rc = dnnl_batch_normalization_forward_primitive_desc_create(
                out var primDesc, _engine, DnnlForwardInference,
                srcDesc, dstDesc, epsilon, flags, IntPtr.Zero);

            if (rc != 0)
            {
                dnnl_memory_desc_destroy(srcDesc);
                dnnl_memory_desc_destroy(dstDesc);
                return false;
            }

            rc = dnnl_primitive_create(out var prim, primDesc);
            dnnl_primitive_desc_destroy(primDesc);
            if (rc != 0)
            {
                dnnl_memory_desc_destroy(srcDesc);
                dnnl_memory_desc_destroy(dstDesc);
                return false;
            }

            // Create memory objects BEFORE destroying descriptors
            long* cDims = stackalloc long[] { channels };
            long* cStrides = stackalloc long[] { 1 };
            IntPtr scaleDesc;
            rc = dnnl_memory_desc_create_with_strides(out scaleDesc, 1, cDims, DnnlF32, cStrides);
            if (rc != 0) { dnnl_memory_desc_destroy(srcDesc); dnnl_memory_desc_destroy(dstDesc); dnnl_primitive_destroy(prim); return false; }

            IntPtr srcMem = IntPtr.Zero, dstMem = IntPtr.Zero;
            IntPtr meanMem = IntPtr.Zero, varMem = IntPtr.Zero;
            IntPtr scaleMem = IntPtr.Zero, shiftMem = IntPtr.Zero;

            rc = dnnl_memory_create(out srcMem, srcDesc, _engine, (IntPtr)input);
            if (rc != 0) { dnnl_memory_desc_destroy(srcDesc); dnnl_memory_desc_destroy(dstDesc); dnnl_memory_desc_destroy(scaleDesc); dnnl_primitive_destroy(prim); return false; }
            rc = dnnl_memory_create(out dstMem, dstDesc, _engine, (IntPtr)output);
            if (rc != 0) { dnnl_memory_destroy(srcMem); dnnl_memory_desc_destroy(srcDesc); dnnl_memory_desc_destroy(dstDesc); dnnl_memory_desc_destroy(scaleDesc); dnnl_primitive_destroy(prim); return false; }

            // Now safe to destroy 4D descriptors
            dnnl_memory_desc_destroy(srcDesc);
            dnnl_memory_desc_destroy(dstDesc);

            // Scale/shift/mean/var use 1D channel descriptor — check each rc
            if (dnnl_memory_create(out meanMem, scaleDesc, _engine, (IntPtr)runningMean) != 0 ||
                dnnl_memory_create(out varMem, scaleDesc, _engine, (IntPtr)runningVar) != 0 ||
                dnnl_memory_create(out scaleMem, scaleDesc, _engine, (IntPtr)gamma) != 0 ||
                dnnl_memory_create(out shiftMem, scaleDesc, _engine, (IntPtr)beta) != 0)
            {
                dnnl_memory_desc_destroy(scaleDesc);
                if (meanMem != IntPtr.Zero) dnnl_memory_destroy(meanMem);
                if (varMem != IntPtr.Zero) dnnl_memory_destroy(varMem);
                if (scaleMem != IntPtr.Zero) dnnl_memory_destroy(scaleMem);
                if (shiftMem != IntPtr.Zero) dnnl_memory_destroy(shiftMem);
                dnnl_memory_destroy(srcMem); dnnl_memory_destroy(dstMem);
                dnnl_primitive_destroy(prim);
                return false;
            }
            dnnl_memory_desc_destroy(scaleDesc);

            DnnlExecArg* args = stackalloc DnnlExecArg[6];
            args[0] = new DnnlExecArg { Arg = DnnlArgSrc, Memory = srcMem };
            args[1] = new DnnlExecArg { Arg = DnnlArgDst, Memory = dstMem };
            args[2] = new DnnlExecArg { Arg = DnnlArgMean, Memory = meanMem };
            args[3] = new DnnlExecArg { Arg = DnnlArgVariance, Memory = varMem };
            args[4] = new DnnlExecArg { Arg = DnnlArgWeights, Memory = scaleMem };
            args[5] = new DnnlExecArg { Arg = DnnlArgBias, Memory = shiftMem };
            // Library-scratchpad path -> only one oneDNN op at a time. Opportunistic (non-blocking).
            if (!TryEnterExecute())
            {
                dnnl_primitive_destroy(prim);
                dnnl_memory_destroy(srcMem); dnnl_memory_destroy(dstMem);
                dnnl_memory_destroy(meanMem); dnnl_memory_destroy(varMem);
                dnnl_memory_destroy(scaleMem); dnnl_memory_destroy(shiftMem);
                return false;
            }
            try
            {
                IntPtr stream = GetThreadStream();
                rc = dnnl_primitive_execute(prim, stream, 6, args);
                dnnl_stream_wait(stream);
            }
            finally { System.Threading.Monitor.Exit(_executeLock); }

            dnnl_primitive_destroy(prim);
            dnnl_memory_destroy(srcMem);
            dnnl_memory_destroy(dstMem);
            dnnl_memory_destroy(meanMem);
            dnnl_memory_destroy(varMem);
            dnnl_memory_destroy(scaleMem);
            dnnl_memory_destroy(shiftMem);

            return rc == 0;
        }
        catch
        {
            return false;
        }
    }
}
