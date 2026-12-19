using AiDotNet.Tensors.Helpers;
using System;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// cuBLAS status codes returned by cuBLAS functions.
/// </summary>
public enum CublasStatus
{
    Success = 0,
    NotInitialized = 1,
    AllocFailed = 3,
    InvalidValue = 7,
    ArchMismatch = 8,
    MappingError = 11,
    ExecutionFailed = 13,
    InternalError = 14,
    NotSupported = 15,
    LicenseError = 16
}

/// <summary>
/// cuBLAS operation type for matrix transpose.
/// </summary>
public enum CublasOperation
{
    None = 0,      // CUBLAS_OP_N - No transpose
    Transpose = 1,  // CUBLAS_OP_T - Transpose
    ConjugateTranspose = 2  // CUBLAS_OP_C - Conjugate transpose
}

/// <summary>
/// CUDA driver API result codes.
/// </summary>
public enum CudaResult
{
    Success = 0,
    InvalidValue = 1,
    OutOfMemory = 2,
    NotInitialized = 3,
    Deinitialized = 4,
    NoDevice = 100,
    InvalidDevice = 101,
    InvalidContext = 201,
    ContextAlreadyCurrent = 202,
    MapFailed = 205,
    UnmapFailed = 206,
    ArrayIsMapped = 207,
    AlreadyMapped = 208,
    NoBinaryForGpu = 209,
    AlreadyAcquired = 210,
    NotMapped = 211,
    NotMappedAsArray = 212,
    NotMappedAsPointer = 213,
    InvalidPtx = 218,
    LaunchFailed = 719,
    NotReady = 600,
    Unknown = 999
}

/// <summary>
/// Direct P/Invoke bindings for CUDA Driver API and cuBLAS.
/// Provides an explicit cuBLAS path for peak GPU performance (~30,000 GFLOPS).
/// </summary>
/// <remarks>
/// <para><b>Why Direct P/Invoke?</b></para>
/// <para>
/// cuBLAS achieves ~30,000 GFLOPS through:
/// - Hand-tuned PTX/SASS assembly for each GPU architecture
/// - Tensor core utilization (WMMA instructions)
/// - Multi-level tiling (register, shared memory, L2 cache)
/// - Software pipelining and double-buffering
/// </para>
/// <para><b>Usage Pattern:</b></para>
/// <code>
/// using var context = new CudaContext();
/// using var blas = new CuBlasHandle(context);
///
/// var d_A = context.Allocate&lt;float&gt;(m * k);
/// var d_B = context.Allocate&lt;float&gt;(k * n);
/// var d_C = context.Allocate&lt;float&gt;(m * n);
///
/// context.CopyToDevice(d_A, hostA);
/// context.CopyToDevice(d_B, hostB);
///
/// blas.Sgemm(CublasOperation.None, CublasOperation.None,
///            m, n, k, 1.0f, d_A, m, d_B, k, 0.0f, d_C, m);
///
/// context.CopyToHost(hostC, d_C);
/// </code>
/// </remarks>
public static class CuBlasNative
{
    // cuBLAS library name varies by platform and CUDA version
    // The DllImport resolver below handles version fallback at runtime.
#if WINDOWS
    private const string CublasLibrary = "cublas64_12";
    private const string CudaLibrary = "nvcuda";
#else
    private const string CublasLibrary = "libcublas.so.12";
    private const string CudaLibrary = "libcuda.so.1";
#endif

    // BOTH candidate sets are always compiled and selected at RUNTIME: the package ships ONE
    // assembly for every platform, so the consts above reflect the BUILD machine's OS, not the
    // user's. A package built on a Linux CI runner bakes in libcublas/libcuda — without runtime
    // mapping, CUDA silently dies on every Windows machine (and vice versa).
    private static readonly string[] CublasWindowsCandidates =
    [
        "cublas64_13",
        "cublas64_12",
        "cublas64_11"
    ];

    private static readonly string[] CublasLinuxCandidates =
    [
        "libcublas.so.13",
        "libcublas.so.12",
        "libcublas.so.11",
        "libcublas.so"
    ];

#if NETCOREAPP
    static CuBlasNative()
    {
        // Use the shared registry so cuBLAS, cuRAND, cuSparse, rocBLAS,
        // OpenCL, Vulkan, etc. all chain through one assembly-level
        // resolver. Direct SetDllImportResolver throws on second call.
        NativeLibraryResolverRegistry.Register(ResolveCuBlasLibrary);
        // Cross-OS mapping for the driver/nvrtc/cudart names this class P/Invokes
        // (nvcuda vs libcuda etc.) — see GpuDriverCrossPlatformResolver.
        GpuDriverCrossPlatformResolver.EnsureRegistered();
    }

    private static IntPtr ResolveCuBlasLibrary(string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
    {
        // Intercept ANY cuBLAS alias (whichever OS's name was baked in at build time);
        // let nvcuda/libcuda resolve via the cross-platform driver resolver.
        if (!libraryName.StartsWith("cublas64_", StringComparison.Ordinal) &&
            !libraryName.StartsWith("libcublas", StringComparison.Ordinal))
            return IntPtr.Zero;

        var candidates = RuntimeInformation.IsOSPlatform(OSPlatform.Windows)
            ? CublasWindowsCandidates
            : CublasLinuxCandidates;
        // First try standard DLL search (PATH, system dirs, etc.)
        foreach (var candidate in candidates)
        {
            if (NativeLibrary.TryLoad(candidate, assembly, searchPath, out var handle))
                return handle;
        }

        // If not found via standard search, try full paths from CUDA_PATH
        // Name-first, so the newest cuBLAS in any toolkit directory beats an older one in an earlier directory.
        var cudaBinDirs = GetCudaBinDirectories();
        foreach (var candidate in candidates)
        {
            foreach (var dir in cudaBinDirs)
            {
                // Windows candidates are bare names; the Linux ones already end in their suffix (libcublas.so.12).
                bool windows = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows);
                var fullPath = Under(dir, windows ? candidate + ".dll" : candidate);
                if (NativeLibrary.TryLoad(fullPath, out var handle))
                    return handle;
            }
        }

        return IntPtr.Zero;
    }

#endif

    internal static string[] GetCudaBinDirectories()
    {
        bool windows = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows);
        var roots = new System.Collections.Generic.List<string>();
        void AddRoot(string? root)
        {
            if (root is null || root.Length == 0) return;
            foreach (var existing in roots)
                if (string.Equals(existing, root, windows ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal)) return;
            roots.Add(root);
        }

        var cudaPath = Environment.GetEnvironmentVariable("CUDA_PATH");
        if (string.IsNullOrEmpty(cudaPath) && windows)
            cudaPath = Environment.GetEnvironmentVariable("CUDA_PATH", EnvironmentVariableTarget.User);
        if (string.IsNullOrEmpty(cudaPath) && windows)
            cudaPath = Environment.GetEnvironmentVariable("CUDA_PATH", EnvironmentVariableTarget.Machine);
        AddRoot(cudaPath);

        if (windows)
        {
            if (roots.Count == 0)
            {
                // Scan the standard install location for the newest version.
                var basePath = Under(
                    Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),
                    "NVIDIA GPU Computing Toolkit", "CUDA");
                if (System.IO.Directory.Exists(basePath))
                    AddRoot(NewestVersionDirectory(System.IO.Directory.GetDirectories(basePath, "v*"), "v"));
            }
        }
        else
        {
            // Linux: CUDA_HOME is the other conventional root, then the standard symlink and the newest versioned install.
            AddRoot(Environment.GetEnvironmentVariable("CUDA_HOME"));
            AddRoot("/usr/local/cuda");
            if (System.IO.Directory.Exists("/usr/local"))
                AddRoot(NewestVersionDirectory(System.IO.Directory.GetDirectories("/usr/local", "cuda-*"), "cuda-"));
        }

        var dirs = new System.Collections.Generic.List<string>();
        foreach (var root in roots)
        {
            // Windows: CUDA 13+ uses bin\x64; older versions use bin. Linux: lib64 (standard), lib (fallback).
            var subdirs = windows
                ? new[] { Under(root, "bin", "x64"), Under(root, "bin") }
                : new[] { Under(root, "lib64"), Under(root, "lib") };
            dirs.AddRange(subdirs.Where(System.IO.Directory.Exists));
        }

        return dirs.ToArray();
    }

    // root + separator + each part. Not Path.Combine, which discards everything before an argument that is itself
    // rooted: a directory under a root is always under that root here.
    private static string Under(string root, params string[] parts)
    {
        char separator = System.IO.Path.DirectorySeparatorChar;
        var path = new System.Text.StringBuilder(root.TrimEnd(separator, System.IO.Path.AltDirectorySeparatorChar));
        foreach (var part in parts) path.Append(separator).Append(part);
        return path.ToString();
    }

    /// <summary>
    /// The directory whose name (after <paramref name="prefix"/>) is the highest version, compared numerically: an
    /// ordinal sort ranks "v9.2" above "v13.0". Names that are not a version are ignored; null when none is.
    /// </summary>
    internal static string? NewestVersionDirectory(string[] directories, string prefix)
    {
        string? best = null;
        Version? bestVersion = null;
        foreach (var dir in directories)
        {
            var name = System.IO.Path.GetFileName(dir.TrimEnd(System.IO.Path.DirectorySeparatorChar, System.IO.Path.AltDirectorySeparatorChar));
            if (!name.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)) continue;
            var text = name.Substring(prefix.Length);
            if (text.IndexOf('.') < 0) text += ".0";
            if (!Version.TryParse(text, out var version)) continue;
            if (bestVersion is null || version > bestVersion)
            {
                best = dir;
                bestVersion = version;
            }
        }
        return best;
    }

#if !NETCOREAPP
    /// <summary>
    /// cuBLAS on .NET Framework, bound at run time. net5+ maps the build-time name (cublas64_12) onto whichever
    /// cuBLAS is installed through a DllImport resolver; .NET Framework has no resolver, so a DllImport of
    /// cublas64_12 threw DllNotFoundException on every machine with CUDA 13 (cublas64_13) and every cuBLAS
    /// call on net471 failed. This loads the first of cublas64_13/12/11 from the DLL search path or the CUDA
    /// install's bind or bin folder, and binds each entry point once with GetProcAddress.
    /// </summary>
    private static class Net471Cublas
    {
        [DllImport("kernel32", SetLastError = true, CharSet = CharSet.Unicode)]
        private static extern IntPtr LoadLibraryExW(string fileName, IntPtr file, uint flags);

        [DllImport("kernel32", CharSet = CharSet.Ansi, ExactSpelling = true)]
        private static extern IntPtr GetProcAddress(IntPtr module, string procName);

        // Resolve the DLL's own dependencies (cublasLt64_NN.dll) from the folder it is loaded from.
        private const uint LoadWithAlteredSearchPath = 0x00000008;

        private static readonly Lazy<IntPtr> s_module = new(Load);

        private static IntPtr Load()
        {
            foreach (var candidate in CublasWindowsCandidates)
            {
                IntPtr handle = LoadLibraryExW(candidate + ".dll", IntPtr.Zero, 0);
                if (handle != IntPtr.Zero) return handle;
            }
            foreach (var dir in GetCudaBinDirectories())
            {
                foreach (var candidate in CublasWindowsCandidates)
                {
                    var path = System.IO.Path.Combine(dir, candidate + ".dll");
                    if (!System.IO.File.Exists(path)) continue;
                    IntPtr handle = LoadLibraryExW(path, IntPtr.Zero, LoadWithAlteredSearchPath);
                    if (handle != IntPtr.Zero) return handle;
                }
            }
            return IntPtr.Zero;
        }

        private static class Cache<T> where T : class
        {
            internal static T? Value;
        }

        internal static T Get<T>(string entryPoint) where T : class
        {
            var cached = Cache<T>.Value;
            if (cached is not null) return cached;
            IntPtr module = s_module.Value;
            if (module == IntPtr.Zero)
                throw new DllNotFoundException(
                    "cuBLAS not found: none of cublas64_13, cublas64_12, cublas64_11 is on the DLL search path or under CUDA_PATH.");
            IntPtr fn = GetProcAddress(module, entryPoint);
            if (fn == IntPtr.Zero)
                throw new EntryPointNotFoundException($"cuBLAS entry point not found: {entryPoint}");
            var bound = (T)(object)Marshal.GetDelegateForFunctionPointer(fn, typeof(T));
            Cache<T>.Value = bound;
            return bound;
        }
    }
#endif

    #region CUDA Driver API

    /// <summary>
    /// Initialize the CUDA driver API. Must be called before any other CUDA function.
    /// </summary>
    [DllImport(CudaLibrary, EntryPoint = "cuInit")]
    public static extern CudaResult cuInit(uint flags);

    /// <summary>
    /// Returns the number of CUDA-capable devices.
    /// </summary>
    [DllImport(CudaLibrary, EntryPoint = "cuDeviceGetCount")]
    public static extern CudaResult cuDeviceGetCount(out int count);

    /// <summary>
    /// Returns a handle to the specified device.
    /// </summary>
    [DllImport(CudaLibrary, EntryPoint = "cuDeviceGet")]
    public static extern CudaResult cuDeviceGet(out int device, int ordinal);

    /// <summary>
    /// Returns the name of the device.
    /// </summary>
    [DllImport(CudaLibrary, EntryPoint = "cuDeviceGetName")]
    public static extern CudaResult cuDeviceGetName(
        [MarshalAs(UnmanagedType.LPStr)] System.Text.StringBuilder name,
        int len,
        int device);

    /// <summary>
    /// Returns the compute capability of the device.
    /// </summary>
    [DllImport(CudaLibrary, EntryPoint = "cuDeviceGetAttribute")]
    public static extern CudaResult cuDeviceGetAttribute(
        out int value,
        int attribute,
        int device);

    /// <summary>
    /// Creates a CUDA context on the specified device.
    /// </summary>
    [DllImport(CudaLibrary, EntryPoint = "cuCtxCreate_v2")]
    public static extern CudaResult cuCtxCreate(out IntPtr context, uint flags, int device);

    /// <summary>
    /// Destroys a CUDA context.
    /// </summary>
    [DllImport(CudaLibrary, EntryPoint = "cuCtxDestroy_v2")]
    public static extern CudaResult cuCtxDestroy(IntPtr context);

    /// <summary>
    /// Retains the device's PRIMARY context, creating it on first retain and bumping a refcount otherwise.
    /// Unlike cuCtxCreate this does NOT reserve a fresh per-caller context (~200 MB); every retainer shares
    /// the one primary context, so it is the memory-efficient way for a secondary consumer (e.g. the offload
    /// allocator) to get a usable context without proliferating device memory. Balance with
    /// cuDevicePrimaryCtxRelease. The returned context is NOT pushed onto the calling thread.
    /// </summary>
    [DllImport(CudaLibrary, EntryPoint = "cuDevicePrimaryCtxRetain")]
    public static extern CudaResult cuDevicePrimaryCtxRetain(out IntPtr context, int device);

    /// <summary>
    /// Releases one reference to the device's primary context (obtained via cuDevicePrimaryCtxRetain). The
    /// primary context is destroyed only when its retain count reaches zero, so this NEVER tears down a
    /// context another consumer still holds — the counterpart to cuCtxDestroy for the retain/release model.
    /// </summary>
    [DllImport(CudaLibrary, EntryPoint = "cuDevicePrimaryCtxRelease_v2")]
    public static extern CudaResult cuDevicePrimaryCtxRelease(int device);

    /// <summary>
    /// Sets the scheduling flags the device's primary context is created with. Fails with
    /// CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE once it exists (the first retainer's flags then apply).
    /// </summary>
    [DllImport(CudaLibrary, EntryPoint = "cuDevicePrimaryCtxSetFlags_v2")]
    public static extern CudaResult cuDevicePrimaryCtxSetFlags(int device, uint flags);

    /// <summary>
    /// Pushes a context on the current CPU thread's stack.
    /// </summary>
    [DllImport(CudaLibrary, EntryPoint = "cuCtxPushCurrent_v2")]
    public static extern CudaResult cuCtxPushCurrent(IntPtr context);

    /// <summary>
    /// Pops the current context from the CPU thread's stack.
    /// </summary>
    [DllImport(CudaLibrary, EntryPoint = "cuCtxPopCurrent_v2")]
    public static extern CudaResult cuCtxPopCurrent(out IntPtr context);

    /// <summary>Free and total memory of the current context's device.</summary>
    [DllImport(CudaLibrary, EntryPoint = "cuMemGetInfo_v2")]
    internal static extern CudaResult cuMemGetInfo(out ulong free, out ulong total);

    /// <summary>
    /// Allocates device memory.
    /// </summary>
    [DllImport(CudaLibrary, EntryPoint = "cuMemAlloc_v2")]
    public static extern CudaResult cuMemAlloc(out IntPtr devicePtr, ulong byteSize);

    /// <summary>
    /// Frees device memory.
    /// </summary>
    [DllImport(CudaLibrary, EntryPoint = "cuMemFree_v2")]
    public static extern CudaResult cuMemFree(IntPtr devicePtr);

    // ── Stream-ordered memory allocator (CUDA 11.2+; #558 layer 6) ──────────────────────────────────
    // cuMemAllocAsync / cuMemFreeAsync allocate/free from the device's default memory pool, ordered with
    // respect to the stream's work. A cuMemFreeAsync is therefore race-safe (the free happens AFTER prior
    // stream kernels finish, in stream order — no host sync, no CUDA-700) AND the freed memory is reused
    // by a subsequent cuMemAllocAsync on the same stream WITHOUT a host sync, which bounds mid-step peak.
    [DllImport(CudaLibrary, EntryPoint = "cuMemAllocAsync")]
    public static extern CudaResult cuMemAllocAsync(out IntPtr devicePtr, ulong byteSize, IntPtr hStream);

    [DllImport(CudaLibrary, EntryPoint = "cuMemFreeAsync")]
    public static extern CudaResult cuMemFreeAsync(IntPtr devicePtr, IntPtr hStream);

    [DllImport(CudaLibrary, EntryPoint = "cuDeviceGetDefaultMemPool")]
    public static extern CudaResult cuDeviceGetDefaultMemPool(out IntPtr pool, int device);

    // CU_MEMPOOL_ATTR_RELEASE_THRESHOLD = 4: bytes the pool retains (does NOT release to the OS) when the
    // stream syncs — set high so freed activation buffers stay in the pool for reuse (caching-allocator
    // behaviour, like PyTorch). cuMemPoolSetAttribute(pool, attr, &value).
    [DllImport(CudaLibrary, EntryPoint = "cuMemPoolSetAttribute")]
    public static extern CudaResult cuMemPoolSetAttribute(IntPtr pool, int attr, ref ulong value);

    // CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT = 5, _RESERVED_MEM_HIGH = 6 (reset by setting 0): the device memory the
    // stream-ordered pool holds, in use or cached.
    [DllImport(CudaLibrary, EntryPoint = "cuMemPoolGetAttribute")]
    public static extern CudaResult cuMemPoolGetAttribute(IntPtr pool, int attr, out ulong value);

    // Releases memory the stream-ordered pool is RETAINING (above the high release threshold) back to the
    // OS, keeping at least minBytesToKeep. Called on a SYNC-path cuMemAlloc OOM so the async pool's cached
    // bytes (which show up as device free=0) become available to the legacy cuMemAlloc allocator.
    [DllImport(CudaLibrary, EntryPoint = "cuMemPoolTrimTo")]
    public static extern CudaResult cuMemPoolTrimTo(IntPtr pool, ulong minBytesToKeep);

    /// <summary>
    /// Allocates page-locked (pinned) host memory.
    /// Pinned memory enables true async DMA transfers without requiring
    /// a fixed block to keep the source/destination pinned.
    /// </summary>
    [DllImport(CudaLibrary, EntryPoint = "cuMemAllocHost_v2")]
    public static extern CudaResult cuMemAllocHost(out IntPtr hostPtr, ulong byteSize);

    /// <summary>
    /// Frees page-locked (pinned) host memory.
    /// </summary>
    [DllImport(CudaLibrary, EntryPoint = "cuMemFreeHost")]
    public static extern CudaResult cuMemFreeHost(IntPtr hostPtr);

    /// <summary>
    /// Copies memory from host to device.
    /// </summary>
    [DllImport(CudaLibrary, EntryPoint = "cuMemcpyHtoD_v2")]
    private static extern CudaResult cuMemcpyHtoDNative(IntPtr dstDevice, [ReadOnlyOperand] IntPtr srcHost, ulong byteCount);

    /// <summary>Host-to-device copy; counted by <see cref="AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe.OnUpload"/> (every upload goes through here).</summary>
    public static CudaResult cuMemcpyHtoD(IntPtr dstDevice, [ReadOnlyOperand] IntPtr srcHost, ulong byteCount)
    {
        AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe.OnUpload((long)byteCount);
        AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.CountRawHostTransferIfCapturing();
        var stream = DirectGpu.CUDA.CudaCurrentStream.ForCurrentContext();
        return stream != IntPtr.Zero
            ? DirectGpu.CUDA.CudaNativeBindings.cuMemcpyHtoDAsyncNative(dstDevice, srcHost, byteCount, stream)
            : cuMemcpyHtoDNative(dstDevice, srcHost, byteCount);
    }

    /// <summary>
    /// Copies memory from device to host.
    /// </summary>
    [DllImport(CudaLibrary, EntryPoint = "cuMemcpyDtoH_v2")]
    private static extern CudaResult cuMemcpyDtoHNative(IntPtr dstHost, IntPtr srcDevice, ulong byteCount);

    /// <summary>Device-to-host copy on the current stream when there is one (see CudaCurrentStream).</summary>
    public static CudaResult cuMemcpyDtoH(IntPtr dstHost, IntPtr srcDevice, ulong byteCount)
        => DirectGpu.CUDA.CudaNativeBindings.StreamOrdered.CopyDtoH(dstHost, srcDevice, byteCount, cuMemcpyDtoHNative);

    /// <summary>
    /// Copies memory from device to device.
    /// </summary>
    [DllImport(CudaLibrary, EntryPoint = "cuMemcpyDtoD_v2")]
    private static extern CudaResult cuMemcpyDtoDNative(IntPtr dstDevice, IntPtr srcDevice, ulong byteCount);

    /// <summary>Device-to-device copy on the current stream when there is one (see CudaCurrentStream).</summary>
    public static CudaResult cuMemcpyDtoD(IntPtr dstDevice, IntPtr srcDevice, ulong byteCount)
        => DirectGpu.CUDA.CudaNativeBindings.StreamOrdered.CopyDtoD(dstDevice, srcDevice, byteCount, cuMemcpyDtoDNative);

    /// <summary>
    /// Sets device memory to a value.
    /// </summary>
    [DllImport(CudaLibrary, EntryPoint = "cuMemsetD32_v2")]
    private static extern CudaResult cuMemsetD32Native(IntPtr dstDevice, uint value, ulong count);

    /// <summary>32-bit memset on the current stream when there is one (see CudaCurrentStream).</summary>
    public static CudaResult cuMemsetD32(IntPtr dstDevice, uint value, ulong count)
        => DirectGpu.CUDA.CudaNativeBindings.StreamOrdered.MemsetD32(dstDevice, value, count, cuMemsetD32Native);

    #endregion

    #region cuBLAS Handle Management

    /// <summary>
    /// Creates a cuBLAS handle.
    /// </summary>
#if !NETCOREAPP
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate CublasStatus D_cublasCreate(out IntPtr handle);
    public static CublasStatus cublasCreate(out IntPtr handle)
        => Net471Cublas.Get<D_cublasCreate>("cublasCreate_v2")(out handle);
#else
    [DllImport(CublasLibrary, EntryPoint = "cublasCreate_v2")]
    public static extern CublasStatus cublasCreate(out IntPtr handle);
#endif

    /// <summary>
    /// Destroys a cuBLAS handle.
    /// </summary>
#if !NETCOREAPP
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate CublasStatus D_cublasDestroy(IntPtr handle);
    public static CublasStatus cublasDestroy(IntPtr handle)
        => Net471Cublas.Get<D_cublasDestroy>("cublasDestroy_v2")(handle);
#else
    [DllImport(CublasLibrary, EntryPoint = "cublasDestroy_v2")]
    public static extern CublasStatus cublasDestroy(IntPtr handle);
#endif

    /// <summary>
    /// Gives a cuBLAS handle a caller-owned workspace. Without one, cuBLAS allocates internally, which a CUDA stream
    /// capture forbids (strided-batched GEMM then fails with an internal error inside capture).
    /// </summary>
#if !NETCOREAPP
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate CublasStatus D_cublasSetWorkspace(IntPtr handle, IntPtr workspace, UIntPtr workspaceSizeInBytes);
    public static CublasStatus cublasSetWorkspace(IntPtr handle, IntPtr workspace, UIntPtr workspaceSizeInBytes)
        => Net471Cublas.Get<D_cublasSetWorkspace>("cublasSetWorkspace_v2")(handle, workspace, workspaceSizeInBytes);
#else
    [DllImport(CublasLibrary, EntryPoint = "cublasSetWorkspace_v2")]
    public static extern CublasStatus cublasSetWorkspace(IntPtr handle, IntPtr workspace, UIntPtr workspaceSizeInBytes);
#endif

    /// <summary>
    /// Sets the cuBLAS stream.
    /// </summary>
#if !NETCOREAPP
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate CublasStatus D_cublasSetStream(IntPtr handle, IntPtr stream);
    public static CublasStatus cublasSetStream(IntPtr handle, IntPtr stream)
        => Net471Cublas.Get<D_cublasSetStream>("cublasSetStream_v2")(handle, stream);
#else
    [DllImport(CublasLibrary, EntryPoint = "cublasSetStream_v2")]
    public static extern CublasStatus cublasSetStream(IntPtr handle, IntPtr stream);
#endif

    /// <summary>
    /// Gets the cuBLAS version.
    /// </summary>
#if !NETCOREAPP
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate CublasStatus D_cublasGetVersion(IntPtr handle, out int version);
    public static CublasStatus cublasGetVersion(IntPtr handle, out int version)
        => Net471Cublas.Get<D_cublasGetVersion>("cublasGetVersion_v2")(handle, out version);
#else
    [DllImport(CublasLibrary, EntryPoint = "cublasGetVersion_v2")]
    public static extern CublasStatus cublasGetVersion(IntPtr handle, out int version);
#endif

    #endregion

    #region cuBLAS GEMM Operations

    /// <summary>
    /// Single-precision General Matrix Multiply (SGEMM).
    /// C = alpha * op(A) * op(B) + beta * C
    /// </summary>
    /// <remarks>
    /// This is the core operation for DenseLayer forward pass.
    /// Peak performance: ~30,000 GFLOPS on modern GPUs.
    ///
    /// Note: cuBLAS uses column-major order. For row-major matrices:
    /// - Swap A and B
    /// - Swap m and n
    /// - Swap lda and ldb
    /// - Use transpose operations accordingly
    /// </remarks>
#if !NETCOREAPP
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate CublasStatus D_cublasSgemm(IntPtr handle, CublasOperation transa, CublasOperation transb, int m, int n, int k, ref float alpha, IntPtr A, int lda, IntPtr B, int ldb, ref float beta, IntPtr C, int ldc);
    public static CublasStatus cublasSgemm(IntPtr handle, CublasOperation transa, CublasOperation transb, int m, int n, int k, ref float alpha, IntPtr A, int lda, IntPtr B, int ldb, ref float beta, IntPtr C, int ldc)
        => Net471Cublas.Get<D_cublasSgemm>("cublasSgemm_v2")(handle, transa, transb, m, n, k, ref alpha, A, lda, B, ldb, ref beta, C, ldc);
#else
    [DllImport(CublasLibrary, EntryPoint = "cublasSgemm_v2")]
    public static extern CublasStatus cublasSgemm(
        IntPtr handle,
        CublasOperation transa,
        CublasOperation transb,
        int m,          // Rows of op(A) and C
        int n,          // Columns of op(B) and C
        int k,          // Columns of op(A) and rows of op(B)
        ref float alpha,
        IntPtr A,       // Device pointer to matrix A
        int lda,        // Leading dimension of A
        IntPtr B,       // Device pointer to matrix B
        int ldb,        // Leading dimension of B
        ref float beta,
        IntPtr C,       // Device pointer to matrix C
        int ldc);
#endif       // Leading dimension of C

    /// <summary>
    /// Double-precision General Matrix Multiply (DGEMM).
    /// C = alpha * op(A) * op(B) + beta * C
    /// </summary>
#if !NETCOREAPP
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate CublasStatus D_cublasDgemm(IntPtr handle, CublasOperation transa, CublasOperation transb, int m, int n, int k, ref double alpha, IntPtr A, int lda, IntPtr B, int ldb, ref double beta, IntPtr C, int ldc);
    public static CublasStatus cublasDgemm(IntPtr handle, CublasOperation transa, CublasOperation transb, int m, int n, int k, ref double alpha, IntPtr A, int lda, IntPtr B, int ldb, ref double beta, IntPtr C, int ldc)
        => Net471Cublas.Get<D_cublasDgemm>("cublasDgemm_v2")(handle, transa, transb, m, n, k, ref alpha, A, lda, B, ldb, ref beta, C, ldc);
#else
    [DllImport(CublasLibrary, EntryPoint = "cublasDgemm_v2")]
    public static extern CublasStatus cublasDgemm(
        IntPtr handle,
        CublasOperation transa,
        CublasOperation transb,
        int m,
        int n,
        int k,
        ref double alpha,
        IntPtr A,
        int lda,
        IntPtr B,
        int ldb,
        ref double beta,
        IntPtr C,
        int ldc);
#endif

    /// <summary>
    /// Batched single-precision GEMM for processing multiple matrices at once.
    /// </summary>
#if !NETCOREAPP
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate CublasStatus D_cublasSgemmBatched(IntPtr handle, CublasOperation transa, CublasOperation transb, int m, int n, int k, ref float alpha, IntPtr[] Aarray, int lda, IntPtr[] Barray, int ldb, ref float beta, IntPtr[] Carray, int ldc, int batchCount);
    public static CublasStatus cublasSgemmBatched(IntPtr handle, CublasOperation transa, CublasOperation transb, int m, int n, int k, ref float alpha, IntPtr[] Aarray, int lda, IntPtr[] Barray, int ldb, ref float beta, IntPtr[] Carray, int ldc, int batchCount)
        => Net471Cublas.Get<D_cublasSgemmBatched>("cublasSgemmBatched")(handle, transa, transb, m, n, k, ref alpha, Aarray, lda, Barray, ldb, ref beta, Carray, ldc, batchCount);
#else
    [DllImport(CublasLibrary, EntryPoint = "cublasSgemmBatched")]
    public static extern CublasStatus cublasSgemmBatched(
        IntPtr handle,
        CublasOperation transa,
        CublasOperation transb,
        int m, int n, int k,
        ref float alpha,
        IntPtr[] Aarray, int lda,
        IntPtr[] Barray, int ldb,
        ref float beta,
        IntPtr[] Carray, int ldc,
        int batchCount);
#endif

    /// <summary>
    /// Strided batched single-precision GEMM (more efficient for contiguous batches).
    /// </summary>
#if !NETCOREAPP
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate CublasStatus D_cublasSgemmStridedBatched(IntPtr handle, CublasOperation transa, CublasOperation transb, int m, int n, int k, ref float alpha, IntPtr A, int lda, long strideA, IntPtr B, int ldb, long strideB, ref float beta, IntPtr C, int ldc, long strideC, int batchCount);
    public static CublasStatus cublasSgemmStridedBatched(IntPtr handle, CublasOperation transa, CublasOperation transb, int m, int n, int k, ref float alpha, IntPtr A, int lda, long strideA, IntPtr B, int ldb, long strideB, ref float beta, IntPtr C, int ldc, long strideC, int batchCount)
        => Net471Cublas.Get<D_cublasSgemmStridedBatched>("cublasSgemmStridedBatched")(handle, transa, transb, m, n, k, ref alpha, A, lda, strideA, B, ldb, strideB, ref beta, C, ldc, strideC, batchCount);
#else
    [DllImport(CublasLibrary, EntryPoint = "cublasSgemmStridedBatched")]
    public static extern CublasStatus cublasSgemmStridedBatched(
        IntPtr handle,
        CublasOperation transa,
        CublasOperation transb,
        int m, int n, int k,
        ref float alpha,
        IntPtr A, int lda, long strideA,
        IntPtr B, int ldb, long strideB,
        ref float beta,
        IntPtr C, int ldc, long strideC,
        int batchCount);
#endif

    #endregion

    #region cuBLAS Vector Operations (for bias add, etc.)

    /// <summary>
    /// Single-precision scalar-vector multiply and add: y = alpha * x + y
    /// </summary>
#if !NETCOREAPP
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate CublasStatus D_cublasSaxpy(IntPtr handle, int n, ref float alpha, IntPtr x, int incx, IntPtr y, int incy);
    public static CublasStatus cublasSaxpy(IntPtr handle, int n, ref float alpha, IntPtr x, int incx, IntPtr y, int incy)
        => Net471Cublas.Get<D_cublasSaxpy>("cublasSaxpy_v2")(handle, n, ref alpha, x, incx, y, incy);
#else
    [DllImport(CublasLibrary, EntryPoint = "cublasSaxpy_v2")]
    public static extern CublasStatus cublasSaxpy(
        IntPtr handle,
        int n,
        ref float alpha,
        IntPtr x, int incx,
        IntPtr y, int incy);
#endif

    /// <summary>
    /// Single-precision vector copy: y = x
    /// </summary>
#if !NETCOREAPP
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate CublasStatus D_cublasScopy(IntPtr handle, int n, IntPtr x, int incx, IntPtr y, int incy);
    public static CublasStatus cublasScopy(IntPtr handle, int n, IntPtr x, int incx, IntPtr y, int incy)
        => Net471Cublas.Get<D_cublasScopy>("cublasScopy_v2")(handle, n, x, incx, y, incy);
#else
    [DllImport(CublasLibrary, EntryPoint = "cublasScopy_v2")]
    public static extern CublasStatus cublasScopy(
        IntPtr handle,
        int n,
        IntPtr x, int incx,
        IntPtr y, int incy);
#endif

    /// <summary>
    /// Single-precision dot product: result = x · y
    /// </summary>
#if !NETCOREAPP
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate CublasStatus D_cublasSdot(IntPtr handle, int n, IntPtr x, int incx, IntPtr y, int incy, out float result);
    public static CublasStatus cublasSdot(IntPtr handle, int n, IntPtr x, int incx, IntPtr y, int incy, out float result)
        => Net471Cublas.Get<D_cublasSdot>("cublasSdot_v2")(handle, n, x, incx, y, incy, out result);
#else
    [DllImport(CublasLibrary, EntryPoint = "cublasSdot_v2")]
    public static extern CublasStatus cublasSdot(
        IntPtr handle,
        int n,
        IntPtr x, int incx,
        IntPtr y, int incy,
        out float result);
#endif

    /// <summary>
    /// Single-precision vector scaling: x = alpha * x
    /// </summary>
#if !NETCOREAPP
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate CublasStatus D_cublasSscal(IntPtr handle, int n, ref float alpha, IntPtr x, int incx);
    public static CublasStatus cublasSscal(IntPtr handle, int n, ref float alpha, IntPtr x, int incx)
        => Net471Cublas.Get<D_cublasSscal>("cublasSscal_v2")(handle, n, ref alpha, x, incx);
#else
    [DllImport(CublasLibrary, EntryPoint = "cublasSscal_v2")]
    public static extern CublasStatus cublasSscal(
        IntPtr handle,
        int n,
        ref float alpha,
        IntPtr x, int incx);
#endif

    #endregion

    #region Tensor Core Operations (Volta+)

    /// <summary>
    /// Sets the math mode for cuBLAS (enables tensor cores).
    /// </summary>
#if !NETCOREAPP
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate CublasStatus D_cublasSetMathMode(IntPtr handle, int mode);
    public static CublasStatus cublasSetMathMode(IntPtr handle, int mode)
        => Net471Cublas.Get<D_cublasSetMathMode>("cublasSetMathMode")(handle, mode);
#else
    [DllImport(CublasLibrary, EntryPoint = "cublasSetMathMode")]
    public static extern CublasStatus cublasSetMathMode(IntPtr handle, int mode);
#endif

    // Math modes
    public const int CUBLAS_DEFAULT_MATH = 0;
    public const int CUBLAS_TENSOR_OP_MATH = 1;  // Allow tensor core acceleration
    public const int CUBLAS_PEDANTIC_MATH = 2;   // Strict IEEE fp32 — forbids TF32 tensor-core rounding
    public const int CUBLAS_TF32_TENSOR_OP_MATH = 3;  // TF32 for Ampere+

    /// <summary>
    /// Half-precision GEMM (uses tensor cores on Volta+).
    /// </summary>
#if !NETCOREAPP
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate CublasStatus D_cublasHgemm(IntPtr handle, CublasOperation transa, CublasOperation transb, int m, int n, int k, ref ushort alpha, IntPtr A, int lda, IntPtr B, int ldb, ref ushort beta, IntPtr C, int ldc);
    public static CublasStatus cublasHgemm(IntPtr handle, CublasOperation transa, CublasOperation transb, int m, int n, int k, ref ushort alpha, IntPtr A, int lda, IntPtr B, int ldb, ref ushort beta, IntPtr C, int ldc)
        => Net471Cublas.Get<D_cublasHgemm>("cublasHgemm")(handle, transa, transb, m, n, k, ref alpha, A, lda, B, ldb, ref beta, C, ldc);
#else
    [DllImport(CublasLibrary, EntryPoint = "cublasHgemm")]
    public static extern CublasStatus cublasHgemm(
        IntPtr handle,
        CublasOperation transa,
        CublasOperation transb,
        int m, int n, int k,
        ref ushort alpha,  // __half
        IntPtr A, int lda,
        IntPtr B, int ldb,
        ref ushort beta,
        IntPtr C, int ldc);
#endif

    /// <summary>
    /// Mixed-precision GEMM with tensor cores.
    /// Computes in FP16, accumulates in FP32.
    /// </summary>
#if !NETCOREAPP
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate CublasStatus D_cublasGemmEx(IntPtr handle, CublasOperation transa, CublasOperation transb, int m, int n, int k, IntPtr alpha, IntPtr A, int Atype, int lda, IntPtr B, int Btype, int ldb, IntPtr beta, IntPtr C, int Ctype, int ldc, int computeType, int algo);
    public static CublasStatus cublasGemmEx(IntPtr handle, CublasOperation transa, CublasOperation transb, int m, int n, int k, IntPtr alpha, IntPtr A, int Atype, int lda, IntPtr B, int Btype, int ldb, IntPtr beta, IntPtr C, int Ctype, int ldc, int computeType, int algo)
        => Net471Cublas.Get<D_cublasGemmEx>("cublasGemmEx")(handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc, computeType, algo);
#else
    [DllImport(CublasLibrary, EntryPoint = "cublasGemmEx")]
    public static extern CublasStatus cublasGemmEx(
        IntPtr handle,
        CublasOperation transa,
        CublasOperation transb,
        int m, int n, int k,
        IntPtr alpha,
        IntPtr A, int Atype, int lda,
        IntPtr B, int Btype, int ldb,
        IntPtr beta,
        IntPtr C, int Ctype, int ldc,
        int computeType,
        int algo);
#endif

    /// <summary>
    /// Mixed-precision strided-batched GEMM. This is the closest cuBLAS
    /// comparison for a packed batch of attention heads because it performs
    /// the entire Q*K^T fanout with one host launch.
    /// </summary>
#if !NETCOREAPP
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    private delegate CublasStatus D_cublasGemmStridedBatchedEx(IntPtr handle, CublasOperation transa, CublasOperation transb, int m, int n, int k, IntPtr alpha, IntPtr A, int Atype, int lda, long strideA, IntPtr B, int Btype, int ldb, long strideB, IntPtr beta, IntPtr C, int Ctype, int ldc, long strideC, int batchCount, int computeType, int algo);
    public static CublasStatus cublasGemmStridedBatchedEx(IntPtr handle, CublasOperation transa, CublasOperation transb, int m, int n, int k, IntPtr alpha, IntPtr A, int Atype, int lda, long strideA, IntPtr B, int Btype, int ldb, long strideB, IntPtr beta, IntPtr C, int Ctype, int ldc, long strideC, int batchCount, int computeType, int algo)
        => Net471Cublas.Get<D_cublasGemmStridedBatchedEx>("cublasGemmStridedBatchedEx")(handle, transa, transb, m, n, k, alpha, A, Atype, lda, strideA, B, Btype, ldb, strideB, beta, C, Ctype, ldc, strideC, batchCount, computeType, algo);
#else
    [DllImport(CublasLibrary, EntryPoint = "cublasGemmStridedBatchedEx")]
    public static extern CublasStatus cublasGemmStridedBatchedEx(
        IntPtr handle,
        CublasOperation transa,
        CublasOperation transb,
        int m, int n, int k,
        IntPtr alpha,
        IntPtr A, int Atype, int lda, long strideA,
        IntPtr B, int Btype, int ldb, long strideB,
        IntPtr beta,
        IntPtr C, int Ctype, int ldc, long strideC,
        int batchCount,
        int computeType,
        int algo);
#endif

    // CUDA data types for cublasGemmEx
    public const int CUDA_R_16F = 2;   // __half
    public const int CUDA_R_32F = 0;   // float
    public const int CUDA_R_64F = 1;   // double
    public const int CUDA_R_16BF = 14; // __nv_bfloat16

    // Compute types
    public const int CUBLAS_COMPUTE_16F = 64;
    public const int CUBLAS_COMPUTE_32F = 68;
    public const int CUBLAS_COMPUTE_32F_PEDANTIC = 69;  // Strict fp32 — forbids TF32 in cublasGemmEx
    public const int CUBLAS_COMPUTE_32F_FAST_16F = 74;
    public const int CUBLAS_COMPUTE_32F_FAST_16BF = 75;
    public const int CUBLAS_COMPUTE_32F_FAST_TF32 = 77;

    // cublasGemmAlgo_t. DEFAULT is -1 in cublas_api.h; zero is the first fixed algorithm,
    // which can reject otherwise-supported datatype combinations.
    public const int CUBLAS_GEMM_DEFAULT = -1;

    #endregion

    #region Helper Methods

    /// <summary>
    /// Checks if CUDA is available on this system.
    /// </summary>
    public static bool IsCudaAvailable()
    {
        try
        {
            var result = cuInit(0);
            if (result != CudaResult.Success)
                return false;

            int deviceCount;
            result = cuDeviceGetCount(out deviceCount);
            return result == CudaResult.Success && deviceCount > 0;
        }
        catch (DllNotFoundException)
        {
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    /// <summary>
    /// Gets a descriptive error message for a CUDA result.
    /// </summary>
    public static string GetCudaErrorString(CudaResult result)
    {
        return result switch
        {
            CudaResult.Success => "Success",
            CudaResult.InvalidValue => "Invalid value",
            CudaResult.OutOfMemory => "Out of memory",
            CudaResult.NotInitialized => "CUDA not initialized",
            CudaResult.NoDevice => "No CUDA device available",
            CudaResult.InvalidDevice => "Invalid device",
            CudaResult.InvalidContext => "Invalid context",
            CudaResult.InvalidPtx => "Invalid PTX (JIT compilation failed)",
            CudaResult.LaunchFailed => "Kernel launch failed",
            CudaResult.NotReady => "Operation not ready (async operation still in progress)",
            _ => $"Unknown CUDA error ({(int)result})"
        };
    }

    /// <summary>
    /// Gets a descriptive error message for a cuBLAS status.
    /// </summary>
    public static string GetCublasErrorString(CublasStatus status)
    {
        return status switch
        {
            CublasStatus.Success => "Success",
            CublasStatus.NotInitialized => "cuBLAS not initialized",
            CublasStatus.AllocFailed => "Allocation failed",
            CublasStatus.InvalidValue => "Invalid value",
            CublasStatus.ArchMismatch => "Architecture mismatch",
            CublasStatus.MappingError => "Mapping error",
            CublasStatus.ExecutionFailed => "Execution failed",
            CublasStatus.InternalError => "Internal error",
            CublasStatus.NotSupported => "Not supported",
            _ => $"Unknown cuBLAS error ({(int)status})"
        };
    }

    /// <summary>
    /// Throws an exception if the CUDA result is not success.
    /// </summary>
    public static void CheckCudaResult(CudaResult result, string operation = "CUDA operation")
    {
        if (result != CudaResult.Success)
        {
            // Sticky/context-corrupting faults (illegal address 700, context destroyed 709, launch
            // failed 719) leave the CUDA context unusable — every subsequent driver call returns the
            // same error. Trip the GPU circuit breaker so the engine permanently falls back to CPU
            // instead of cascading the fault across the rest of the process.
            int code = (int)result;
            if (code is 700 or 709 or 719)
            {
                AiDotNetEngine.TripGpuCircuitBreaker(operation, code);
            }

            throw new InvalidOperationException($"{operation} failed: {GetCudaErrorString(result)}");
        }
    }

    /// <summary>
    /// Throws an exception if the cuBLAS status is not success.
    /// </summary>
    public static void CheckCublasStatus(CublasStatus status, string operation = "cuBLAS operation")
    {
        // GPU-DISPATCH INSTRUMENTATION. GpuLaunchProbe.OnLaunch() fires at the cuLaunchKernel choke point,
        // which misses every op implemented with cuBLAS — the residency probe then reports those as CPU
        // fallbacks even though they run on-device. Instrumenting the individual gemm call sites proved
        // fragile: they are checked with DIFFERENT message strings ("cublasSgemm" vs
        // "cublasSgemm(MatMulTransposed)"), so a literal-matching pass instrumented 3 of 8 and left
        // TensorMatMulTransposed and TensorInner reporting zero launches. This is the one choke point every
        // cuBLAS call already passes through.
        //
        // Filtered to actual COMPUTE (gemm / gemv). Handle creation, cublasSetStream and math-mode calls are
        // not dispatches and must not inflate the count — the probe's job is distinguishing "ran on the GPU"
        // from "silently fell back to the CPU".
        if (operation.IndexOf("gemm", StringComparison.OrdinalIgnoreCase) >= 0
            || operation.IndexOf("gemv", StringComparison.OrdinalIgnoreCase) >= 0)
        {
            DirectGpu.GpuLaunchProbe.OnLaunch();
        }

        if (status != CublasStatus.Success)
            throw new InvalidOperationException($"{operation} failed: {GetCublasErrorString(status)}");
    }

    #endregion
}

/// <summary>
/// Managed wrapper for a CUDA device memory allocation.
/// </summary>
public sealed class CudaDeviceMemory<T> : IDisposable where T : unmanaged
{
    private IntPtr _devicePtr;
    private readonly long _count;
    private bool _disposed;

    /// <summary>
    /// Gets the device pointer.
    /// </summary>
    public IntPtr DevicePtr => _devicePtr;

    /// <summary>
    /// Gets the number of elements.
    /// </summary>
    public long Count => _count;

    /// <summary>
    /// Gets the size in bytes.
    /// </summary>
    public ulong ByteSize => (ulong)(_count * Marshal.SizeOf<T>());

    internal CudaDeviceMemory(IntPtr devicePtr, long count)
    {
        _devicePtr = devicePtr;
        _count = count;
    }

    public void Dispose()
    {
        if (_disposed) return;

        if (_devicePtr != IntPtr.Zero)
        {
            CuBlasNative.cuMemFree(_devicePtr);
            _devicePtr = IntPtr.Zero;
        }
        _disposed = true;
        GC.SuppressFinalize(this);
    }

    ~CudaDeviceMemory()
    {
        Dispose();
    }
}

/// <summary>
/// Managed wrapper for a CUDA context with cuBLAS support.
/// </summary>
public sealed class CudaBlasContext : IDisposable
{
    private IntPtr _cudaContext;
    private IntPtr _cublasHandle;
    private readonly int _deviceId;
    private bool _disposed;

    /// <summary>
    /// Gets the cuBLAS handle for BLAS operations.
    /// </summary>
    public IntPtr CublasHandle => _cublasHandle;

    /// <summary>Free and total memory of this context's device (cuMemGetInfo with the context current); false when the
    /// context is gone or the driver call fails.</summary>
    internal bool TryGetMemoryInfo(out ulong free, out ulong total)
    {
        free = total = 0;
        if (_disposed || _cudaContext == IntPtr.Zero) return false;
        if (CuBlasNative.cuCtxPushCurrent(_cudaContext) != CudaResult.Success) return false;
        try { return CuBlasNative.cuMemGetInfo(out free, out total) == CudaResult.Success && total > 0; }
        finally { CuBlasNative.cuCtxPopCurrent(out _); }
    }

    /// <summary>
    /// Gets whether this context is valid.
    /// </summary>
    public bool IsValid => !_disposed && _cudaContext != IntPtr.Zero && _cublasHandle != IntPtr.Zero;

    /// <summary>
    /// Creates a new CUDA context with cuBLAS on the specified device.
    /// </summary>
    public CudaBlasContext(int deviceId = 0)
    {
        _deviceId = deviceId;
        uint contextScheduling = CudaContextScheduling.ResolveContextFlags();

        // Initialize CUDA
        CuBlasNative.CheckCudaResult(CuBlasNative.cuInit(0), "cuInit");

        // Get device
        int device;
        CuBlasNative.CheckCudaResult(CuBlasNative.cuDeviceGet(out device, deviceId), "cuDeviceGet");

        // Create context
        CuBlasNative.CheckCudaResult(
            CuBlasNative.cuCtxCreate(out _cudaContext, contextScheduling, device),
            "cuCtxCreate");

        // Create cuBLAS handle
        CuBlasNative.CheckCublasStatus(CuBlasNative.cublasCreate(out _cublasHandle), "cublasCreate");

        // Enable tensor cores if available (Volta+)
        CuBlasNative.cublasSetMathMode(_cublasHandle, CuBlasNative.CUBLAS_TENSOR_OP_MATH);
    }

    /// <summary>
    /// Allocates device memory.
    /// </summary>
    public CudaDeviceMemory<T> Allocate<T>(long count) where T : unmanaged
    {
        ThrowIfDisposed();

        ulong byteSize = (ulong)(count * Marshal.SizeOf<T>());
        IntPtr devicePtr;
        AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.CountRawHostTransferIfCapturing();
        CuBlasNative.CheckCudaResult(CuBlasNative.cuMemAlloc(out devicePtr, byteSize), "cuMemAlloc");

        return new CudaDeviceMemory<T>(devicePtr, count);
    }

    /// <summary>
    /// Copies data from host to device.
    /// </summary>
    public unsafe void CopyToDevice<T>(CudaDeviceMemory<T> dst, T[] src) where T : unmanaged
    {
        ThrowIfDisposed();

        if (src.Length > dst.Count)
            throw new ArgumentException($"Source array ({src.Length}) larger than device memory ({dst.Count})");

        fixed (T* srcPtr = src)
        {
            CuBlasNative.CheckCudaResult(
                CuBlasNative.cuMemcpyHtoD(dst.DevicePtr, (IntPtr)srcPtr, (ulong)(src.Length * sizeof(T))),
                "cuMemcpyHtoD");
        }
    }

    /// <summary>
    /// Copies data from device to host.
    /// </summary>
    public unsafe void CopyToHost<T>(T[] dst, CudaDeviceMemory<T> src) where T : unmanaged
    {
        ThrowIfDisposed();

        if (dst.Length > src.Count)
            throw new ArgumentException($"Destination array ({dst.Length}) larger than device memory ({src.Count})");

        fixed (T* dstPtr = dst)
        {
            CuBlasNative.CheckCudaResult(
                CuBlasNative.cuMemcpyDtoH((IntPtr)dstPtr, src.DevicePtr, (ulong)(dst.Length * sizeof(T))),
                "cuMemcpyDtoH");
        }
    }

    /// <summary>
    /// Copies data from host span to device.
    /// </summary>
    public unsafe void CopyToDevice<T>(CudaDeviceMemory<T> dst, ReadOnlySpan<T> src) where T : unmanaged
    {
        ThrowIfDisposed();

        if (src.Length > dst.Count)
            throw new ArgumentException($"Source span ({src.Length}) larger than device memory ({dst.Count})");

        fixed (T* srcPtr = src)
        {
            CuBlasNative.CheckCudaResult(
                CuBlasNative.cuMemcpyHtoD(dst.DevicePtr, (IntPtr)srcPtr, (ulong)(src.Length * sizeof(T))),
                "cuMemcpyHtoD");
        }
    }

    /// <summary>
    /// Copies data from device to host span.
    /// </summary>
    public unsafe void CopyToHost<T>(Span<T> dst, CudaDeviceMemory<T> src) where T : unmanaged
    {
        ThrowIfDisposed();

        if (dst.Length > src.Count)
            throw new ArgumentException($"Destination span ({dst.Length}) larger than device memory ({src.Count})");

        fixed (T* dstPtr = dst)
        {
            CuBlasNative.CheckCudaResult(
                CuBlasNative.cuMemcpyDtoH((IntPtr)dstPtr, src.DevicePtr, (ulong)(dst.Length * sizeof(T))),
                "cuMemcpyDtoH");
        }
    }

    /// <summary>
    /// Performs SGEMM: C = alpha * A * B + beta * C
    /// </summary>
    /// <remarks>
    /// For row-major matrices (C# default), this computes C = alpha * B^T * A^T + beta * C^T
    /// which is equivalent to C^T = alpha * A * B + beta * C.
    ///
    /// To compute C = A * B in row-major:
    /// - Call Sgemm with A and B swapped, m and n swapped
    /// - Result is correctly in row-major format
    /// </remarks>
    public void Sgemm(
        CublasOperation transa, CublasOperation transb,
        int m, int n, int k,
        float alpha,
        CudaDeviceMemory<float> A, int lda,
        CudaDeviceMemory<float> B, int ldb,
        float beta,
        CudaDeviceMemory<float> C, int ldc)
    {
        ThrowIfDisposed();

        CuBlasNative.CheckCublasStatus(
            CuBlasNative.cublasSgemm(
                _cublasHandle,
                transa, transb,
                m, n, k,
                ref alpha,
                A.DevicePtr, lda,
                B.DevicePtr, ldb,
                ref beta,
                C.DevicePtr, ldc),
            "cublasSgemm");
    }

    /// <summary>
    /// Performs DGEMM: C = alpha * A * B + beta * C
    /// </summary>
    public void Dgemm(
        CublasOperation transa, CublasOperation transb,
        int m, int n, int k,
        double alpha,
        CudaDeviceMemory<double> A, int lda,
        CudaDeviceMemory<double> B, int ldb,
        double beta,
        CudaDeviceMemory<double> C, int ldc)
    {
        ThrowIfDisposed();

        CuBlasNative.CheckCublasStatus(
            CuBlasNative.cublasDgemm(
                _cublasHandle,
                transa, transb,
                m, n, k,
                ref alpha,
                A.DevicePtr, lda,
                B.DevicePtr, ldb,
                ref beta,
                C.DevicePtr, ldc),
            "cublasDgemm");
    }

    /// <summary>
    /// Synchronizes the CUDA context.
    /// </summary>
    public void Synchronize()
    {
        ThrowIfDisposed();
        // Through the capture gate: a context-wide synchronize while another thread captures on this context
        // invalidates that capture (CUDA 901), whatever its capture mode.
        CuBlasNative.CheckCudaResult(CudaNativeBindings.cuCtxGetCurrent(out var context), "cuCtxGetCurrent");
        CuBlasNative.CheckCudaResult(
            DirectGpu.CUDA.CudaBackend.SynchronizeContextOutsideCapture(context), "cuCtxSynchronize");
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(nameof(CudaBlasContext));
    }

    public void Dispose()
    {
        if (_disposed) return;

        if (_cublasHandle != IntPtr.Zero)
        {
            CuBlasNative.cublasDestroy(_cublasHandle);
            _cublasHandle = IntPtr.Zero;
        }

        if (_cudaContext != IntPtr.Zero)
        {
            CuBlasNative.cuCtxDestroy(_cudaContext);
            _cudaContext = IntPtr.Zero;
        }

        _disposed = true;
        GC.SuppressFinalize(this);
    }

    ~CudaBlasContext()
    {
        Dispose();
    }
}

/// <summary>
/// High-level matrix multiplication using cuBLAS.
/// Handles row-major to column-major conversion automatically.
/// </summary>
/// <remarks>
/// <para><b>Performance Target: ~30,000 GFLOPS</b></para>
/// <para>
/// cuBLAS uses column-major storage (Fortran-style), while C#/.NET uses row-major.
/// For row-major C = A × B, we compute via cuBLAS: C^T = B^T × A^T
/// Since row-major C is stored the same as column-major C^T, we get correct results.
/// </para>
/// <para><b>Usage for DenseLayer:</b>
/// <code>
/// // DenseLayer forward: output = input @ weights.T + bias
/// // input: [batch, in_features]
/// // weights: [out_features, in_features]
/// // weights.T: [in_features, out_features]
/// // output: [batch, out_features]
///
/// using var cuBlas = new CuBlasMatMul();
/// var output = cuBlas.MatMul(input, weightsTransposed);
/// </code>
/// </para>
/// </remarks>
public sealed class CuBlasMatMul : IDisposable
{
    private CudaBlasContext? _context;
    private bool _disposed;
    private bool _initialized;
    private readonly object _initLock = new object();

    /// <summary>
    /// Gets whether cuBLAS is available on this system.
    /// </summary>
    public static bool IsAvailable => CuBlasNative.IsCudaAvailable();

    /// <summary>
    /// Gets whether this instance has been successfully initialized.
    /// </summary>
    public bool IsInitialized => _initialized && _context != null && _context.IsValid;

    /// <summary>
    /// Creates a new CuBlasMatMul instance.
    /// Initialization is deferred until first use for lazy loading.
    /// </summary>
    public CuBlasMatMul()
    {
    }

    /// <summary>
    /// Ensures the cuBLAS context is initialized.
    /// Thread-safe lazy initialization.
    /// </summary>
    /// <returns>True if initialization succeeded, false otherwise.</returns>
    private bool EnsureInitialized()
    {
        if (_initialized) return _context != null && _context.IsValid;

        lock (_initLock)
        {
            if (_initialized) return _context != null && _context.IsValid;

            try
            {
                _context = new CudaBlasContext();
                _initialized = true;
                return true;
            }
            catch (Exception ex)
            {
                System.Diagnostics.Debug.WriteLine($"CuBlasMatMul initialization failed: {ex.Message}");
                _initialized = true; // Mark as attempted even if failed
                return false;
            }
        }
    }

    /// <summary>
    /// Performs row-major matrix multiplication: C = A × B
    /// </summary>
    /// <param name="A">Left matrix [m, k]</param>
    /// <param name="B">Right matrix [k, n]</param>
    /// <returns>Result matrix [m, n], or null if cuBLAS is unavailable.</returns>
    /// <remarks>
    /// <para>
    /// For row-major storage, cuBLAS computes: C^T = B^T × A^T
    /// which is equivalent to: C = A × B in row-major format.
    /// </para>
    /// </remarks>
    public float[]? MatMulFloat(float[] A, int m, int k, float[] B, int kB, int n)
    {
        if (k != kB)
            throw new ArgumentException($"Inner dimensions must match: A is [{m},{k}], B is [{kB},{n}]");

        if (!EnsureInitialized() || _context == null)
            return null;

        try
        {
            // Allocate device memory
            using var d_A = _context.Allocate<float>(m * k);
            using var d_B = _context.Allocate<float>(k * n);
            using var d_C = _context.Allocate<float>(m * n);

            // Copy to device
            _context.CopyToDevice(d_A, A);
            _context.CopyToDevice(d_B, B);

            // For row-major C = A × B, call cuBLAS as C^T = B^T × A^T
            // In column-major terms with our row-major data:
            // - What we see as A[m,k] in row-major is A^T[k,m] in column-major
            // - What we see as B[k,n] in row-major is B^T[n,k] in column-major
            // - We want C[m,n] in row-major, which is C^T[n,m] in column-major
            //
            // So we compute: C^T[n,m] = B^T[n,k] × A^T[k,m]
            // Using cuBLAS: cublasSgemm(N, N, n, m, k, alpha, B, n, A, k, beta, C, n)
            //
            // This computes C = B × A in cuBLAS notation (column-major),
            // which gives us C = A × B in row-major when we read C back.

            float alpha = 1.0f;
            float beta = 0.0f;

            _context.Sgemm(
                CublasOperation.None, CublasOperation.None,
                n, m, k,  // Swap m and n for the transpose trick
                alpha,
                d_B, n,   // B is [k, n] row-major = [n, k] col-major, leading dim = n
                d_A, k,   // A is [m, k] row-major = [k, m] col-major, leading dim = k
                beta,
                d_C, n);  // C is [m, n] row-major = [n, m] col-major, leading dim = n

            // Synchronize and copy back
            _context.Synchronize();

            var result = new float[m * n];
            _context.CopyToHost(result, d_C);

            return result;
        }
        catch (Exception)
        {
            return null; // Return null to signal fallback to CPU
        }
    }

    /// <summary>
    /// Performs row-major matrix multiplication: C = A × B (double precision)
    /// </summary>
    /// <param name="A">Left matrix [m, k]</param>
    /// <param name="B">Right matrix [k, n]</param>
    /// <returns>Result matrix [m, n], or null if cuBLAS is unavailable.</returns>
    public double[]? MatMulDouble(double[] A, int m, int k, double[] B, int kB, int n)
    {
        if (k != kB)
            throw new ArgumentException($"Inner dimensions must match: A is [{m},{k}], B is [{kB},{n}]");

        if (!EnsureInitialized() || _context == null)
            return null;

        try
        {
            // Allocate device memory
            using var d_A = _context.Allocate<double>(m * k);
            using var d_B = _context.Allocate<double>(k * n);
            using var d_C = _context.Allocate<double>(m * n);

            // Copy to device
            _context.CopyToDevice(d_A, A);
            _context.CopyToDevice(d_B, B);

            // Same transpose trick as float version
            double alpha = 1.0;
            double beta = 0.0;

            _context.Dgemm(
                CublasOperation.None, CublasOperation.None,
                n, m, k,
                alpha,
                d_B, n,
                d_A, k,
                beta,
                d_C, n);

            _context.Synchronize();

            var result = new double[m * n];
            _context.CopyToHost(result, d_C);

            return result;
        }
        catch (Exception)
        {
            return null;
        }
    }

    /// <summary>
    /// Performs matrix multiplication with persistent GPU weights.
    /// The weights matrix stays on GPU, only input is uploaded per call.
    /// </summary>
    /// <param name="input">Input matrix [batch, inputSize] - uploaded each call.</param>
    /// <param name="cachedWeights">Weights already on GPU [inputSize, outputSize].</param>
    /// <returns>Output matrix [batch, outputSize], or null if failed.</returns>
    /// <remarks>
    /// <para><b>This is the key optimization for DenseLayer:</b></para>
    /// <para>
    /// - Weights (typically large, e.g., 768×3072 = 9MB) stay on GPU
    /// - Only activations (much smaller per batch) transfer each forward pass
    /// - Eliminates 99%+ of memory transfer overhead
    /// </para>
    /// </remarks>
    public float[]? MatMulWithCachedWeightsFloat(
        float[] input, int batch, int inputSize,
        CudaDeviceMemory<float> cachedWeights, int outputSize)
    {
        if (!EnsureInitialized() || _context == null)
            return null;

        try
        {
            // Allocate device memory for input and output
            using var d_input = _context.Allocate<float>(batch * inputSize);
            using var d_output = _context.Allocate<float>(batch * outputSize);

            // Copy input to device (weights already there)
            _context.CopyToDevice(d_input, input);

            // GEMM: output[batch, out] = input[batch, in] × weights[in, out]
            // For row-major with column-major cuBLAS, use the transpose trick
            float alpha = 1.0f;
            float beta = 0.0f;

            // Call with swapped operand order for row-major
            CuBlasNative.CheckCublasStatus(
                CuBlasNative.cublasSgemm(
                    _context.CublasHandle,
                    CublasOperation.None, CublasOperation.None,
                    outputSize, batch, inputSize,  // n, m, k
                    ref alpha,
                    cachedWeights.DevicePtr, outputSize,  // weights [in, out] row-major
                    d_input.DevicePtr, inputSize,          // input [batch, in] row-major
                    ref beta,
                    d_output.DevicePtr, outputSize),       // output [batch, out] row-major
                "cublasSgemm with cached weights");

            _context.Synchronize();

            var result = new float[batch * outputSize];
            _context.CopyToHost(result, d_output);

            return result;
        }
        catch (Exception)
        {
            return null;
        }
    }

    /// <summary>
    /// Allocates and uploads weights to GPU for persistent caching.
    /// </summary>
    /// <param name="weights">Weight matrix [inputSize, outputSize] in row-major order.</param>
    /// <returns>GPU memory handle, or null if allocation failed.</returns>
    public CudaDeviceMemory<float>? AllocateWeightsFloat(float[] weights)
    {
        if (!EnsureInitialized() || _context == null)
            return null;

        try
        {
            var deviceMem = _context.Allocate<float>(weights.Length);
            _context.CopyToDevice(deviceMem, weights);
            return deviceMem;
        }
        catch (Exception)
        {
            return null;
        }
    }

    /// <summary>
    /// Allocates and uploads weights to GPU for persistent caching (double precision).
    /// </summary>
    public CudaDeviceMemory<double>? AllocateWeightsDouble(double[] weights)
    {
        if (!EnsureInitialized() || _context == null)
            return null;

        try
        {
            var deviceMem = _context.Allocate<double>(weights.Length);
            _context.CopyToDevice(deviceMem, weights);
            return deviceMem;
        }
        catch (Exception)
        {
            return null;
        }
    }

    /// <summary>
    /// Gets the device's memory in use (by every process, as the driver reports it: total minus free) and its total, in
    /// bytes, from cuMemGetInfo. (0, 0) when cuBLAS cannot initialize or the driver call fails.
    /// </summary>
    public (long used, long total) GetMemoryInfo()
    {
        if (!EnsureInitialized() || _context is null || !_context.TryGetMemoryInfo(out ulong free, out ulong total))
            return (0, 0);
        return ((long)(total - free), (long)total);
    }

    public void Dispose()
    {
        if (_disposed) return;

        _context?.Dispose();
        _context = null;
        _disposed = true;
        GC.SuppressFinalize(this);
    }

    ~CuBlasMatMul()
    {
        Dispose();
    }
}
