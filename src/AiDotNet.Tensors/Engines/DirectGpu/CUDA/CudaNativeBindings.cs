// Copyright (c) CrowdTrainer LLC. All rights reserved.
// CUDA Driver API bindings for direct kernel execution.
using AiDotNet.Tensors.Helpers;
using System;
using System.Threading;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

/// <summary>
/// CUDA device attributes for querying device properties.
/// Values align with CUdevice_attribute in the CUDA driver API.
/// </summary>
public enum CudaDeviceAttribute
{
    MaxThreadsPerBlock = 1,
    MaxSharedMemoryPerBlock = 8,
    ClockRate = 13,
    MultiprocessorCount = 16,
    MaxThreadsPerMultiprocessor = 39,
    MaxRegistersPerBlock = 12,
    MaxRegistersPerMultiprocessor = 82,
    ComputeCapabilityMajor = 75,
    ComputeCapabilityMinor = 76,
    CooperativeLaunch = 95,
    PciBusId = 33,
    PciDeviceId = 34,
    PciDomainId = 50
}

/// <summary>
/// CUDA function attributes returned by <c>cuFuncGetAttribute</c>.
/// These values are part of the CUDA Driver API ABI.
/// </summary>
internal enum CudaFunctionAttribute
{
    MaxThreadsPerBlock = 0,
    SharedSizeBytes = 1,
    ConstSizeBytes = 2,
    LocalSizeBytes = 3,
    NumRegisters = 4,
    PtxVersion = 5,
    BinaryVersion = 6,
    MaxDynamicSharedSizeBytes = 8
}

[StructLayout(LayoutKind.Sequential)]
internal unsafe struct CudaDeviceUuid
{
    internal fixed byte Bytes[16];
}

/// <summary>CUmemAllocationProp: a pinned device allocation on one device (the fields cuMemCreate reads).</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct CudaMemAllocationProp
{
    internal int Type;                    // CU_MEM_ALLOCATION_TYPE_PINNED = 1
    internal int RequestedHandleTypes;    // CU_MEM_HANDLE_TYPE_NONE = 0
    internal int LocationType;            // CU_MEM_LOCATION_TYPE_DEVICE = 1
    internal int LocationId;              // the device ordinal
    internal IntPtr Win32HandleMetaData;
    internal ulong AllocFlags;            // compression type, RDMA, usage: all zero
}

/// <summary>CUmemAccessDesc: what one device may do with a mapped range.</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct CudaMemAccessDesc
{
    internal int LocationType;            // CU_MEM_LOCATION_TYPE_DEVICE = 1
    internal int LocationId;
    internal int Flags;                   // CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
}

internal static class CudaNativeBindings
{
#if WINDOWS
    private const string CudaLibrary = "nvcuda";
#else
    private const string CudaLibrary = "libcuda";
#endif

#if NET5_0_OR_GREATER
    // The const above is baked at BUILD time, but the package ships one assembly for all
    // platforms — the cross-platform resolver maps whichever name was baked to the current
    // OS's real driver library at runtime (a Linux-built package must still find nvcuda.dll
    // on Windows, and vice versa).
    static CudaNativeBindings()
    {
        GpuDriverCrossPlatformResolver.EnsureRegistered();
    }
#endif

    private static readonly Lazy<bool> Availability = new(CheckAvailability, isThreadSafe: true);

    /// <summary>
    /// Gets whether the CUDA driver API is available on this system.
    /// </summary>
    public static bool IsAvailable => Availability.Value;

    private static readonly Lazy<bool> DriverLibrary = new(() => { _ = Availability.Value; return Volatile.Read(ref s_driverLibraryLoaded); }, isThreadSafe: true);
    private static bool s_driverLibraryLoaded;

    /// <summary>
    /// True when the CUDA driver library itself loads, whether or not it then initializes or finds a device: false only
    /// on a host with no NVIDIA driver installed. A driver that loads and fails (cuInit errors, a driver/runtime
    /// mismatch, CUDA_VISIBLE_DEVICES hiding every device) is present, and is a fault to report, not an absent driver.
    /// </summary>
    internal static bool IsDriverLibraryPresent => DriverLibrary.Value;

    private static bool CheckAvailability()
    {
        try
        {
            var result = CuBlasNative.cuInit(0);
            Volatile.Write(ref s_driverLibraryLoaded, true);
            if (result != CudaResult.Success)
            {
                return false;
            }

            result = CuBlasNative.cuDeviceGetCount(out int count);
            return result == CudaResult.Success && count > 0;
        }
        catch (DllNotFoundException)
        {
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
        catch
        {
            return false;
        }
    }

    [DllImport(CudaLibrary, EntryPoint = "cuDeviceTotalMem_v2")]
    public static extern CudaResult cuDeviceTotalMem(out ulong bytes, int device);

    [DllImport(CudaLibrary, EntryPoint = "cuDeviceGetUuid_v2")]
    internal static extern CudaResult cuDeviceGetUuidV2(out CudaDeviceUuid uuid, int device);

    [DllImport(CudaLibrary, EntryPoint = "cuModuleLoadData")]
    public static extern CudaResult cuModuleLoadData(out IntPtr module, IntPtr image);

    [DllImport(CudaLibrary, EntryPoint = "cuModuleLoadDataEx")]
    public static extern CudaResult cuModuleLoadDataEx(
        out IntPtr module,
        IntPtr image,
        uint numOptions,
        [In] int[] options,
        [In] IntPtr[] optionValues);

    // The driver keeps optionValues and writes the logs' actual sizes back into it (as 32-bit values in the size
    // slots) at cuLinkComplete, so both arrays must stay at a fixed address until cuLinkDestroy. A marshalled managed
    // array is pinned only for this call; the GC can then move it, and cuLinkComplete's write-back lands in whatever
    // object took its place (the CUDA lane's "Internal CLR error 0x80131506" heap corruption). Hence raw pointers.
    [DllImport(CudaLibrary, EntryPoint = "cuLinkCreate_v2")]
    internal static extern unsafe CudaResult cuLinkCreate(
        uint numOptions,
        int* options,
        IntPtr* optionValues,
        out IntPtr state);

    [DllImport(CudaLibrary, EntryPoint = "cuLinkAddData_v2")]
    internal static extern CudaResult cuLinkAddData(
        IntPtr state,
        int inputType,
        IntPtr data,
        UIntPtr size,
        string name,
        uint numOptions,
        IntPtr options,
        IntPtr optionValues);

    [DllImport(CudaLibrary, EntryPoint = "cuLinkComplete")]
    internal static extern CudaResult cuLinkComplete(
        IntPtr state,
        out IntPtr cubin,
        out UIntPtr size);

    [DllImport(CudaLibrary, EntryPoint = "cuLinkDestroy")]
    internal static extern CudaResult cuLinkDestroy(IntPtr state);

    [DllImport(CudaLibrary, EntryPoint = "cuModuleUnload")]
    public static extern CudaResult cuModuleUnload(IntPtr module);

    [DllImport(CudaLibrary, EntryPoint = "cuModuleGetFunction")]
    public static extern CudaResult cuModuleGetFunction(out IntPtr function, IntPtr module, string name);

    [DllImport(CudaLibrary, EntryPoint = "cuFuncGetAttribute")]
    public static extern CudaResult cuFuncGetAttribute(
        out int value, CudaFunctionAttribute attribute, IntPtr function);

    [DllImport(CudaLibrary, EntryPoint = "cuFuncSetAttribute")]
    public static extern CudaResult cuFuncSetAttribute(
        IntPtr function, CudaFunctionAttribute attribute, int value);

    [DllImport(CudaLibrary, EntryPoint = "cuLaunchKernel")]
    private static extern CudaResult cuLaunchKernelNative(
        IntPtr function,
        uint gridDimX, uint gridDimY, uint gridDimZ,
        uint blockDimX, uint blockDimY, uint blockDimZ,
        uint sharedMemBytes,
        IntPtr stream,
        IntPtr kernelParams,
        IntPtr extra);

    /// <summary>
    /// Journals the launch, then forwards to the driver.
    /// </summary>
    /// <remarks>
    /// THE CHOKE POINT. CudaBackend reaches the driver from roughly two dozen call sites, all of
    /// which hold only a kernel handle. Wrapping the single P/Invoke covers every one of them, and
    /// covers whichever site is added next, instead of threading a name through two dozen
    /// signatures. The name comes from the handle registered at kernel registration.
    /// </remarks>
    public static CudaResult cuLaunchKernel(
        IntPtr function,
        uint gridDimX, uint gridDimY, uint gridDimZ,
        uint blockDimX, uint blockDimY, uint blockDimZ,
        uint sharedMemBytes,
        IntPtr stream,
        IntPtr kernelParams,
        IntPtr extra)
    {
        // Grid launches are always a whole number of blocks, so the remaining launch faults are a released handle and
        // an empty block; check those without building a name, so the common path allocates nothing (#996).
        if (function == IntPtr.Zero || (long)blockDimX * blockDimY * blockDimZ == 0)
            GpuKernelDiagnostics.ValidateLaunch("kernel@0x" + function.ToString("x"), handleIsValid: function != IntPtr.Zero,
                stagedArgCount: 0, declaredArgCount: -1,
                globalSize: (long)gridDimX * gridDimY * gridDimZ * blockDimX * blockDimY * blockDimZ,
                localSize: (long)blockDimX * blockDimY * blockDimZ);
        GpuKernelDiagnostics.RecordLaunchByHandle(
            function,
            (long)gridDimX * gridDimY * gridDimZ * blockDimX * blockDimY * blockDimZ,
            (long)blockDimX * blockDimY * blockDimZ,
            -1);

        return cuLaunchKernelNative(
            function, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
            sharedMemBytes, stream, kernelParams, extra);
    }

    [DllImport(CudaLibrary, EntryPoint = "cuLaunchCooperativeKernel")]
    public static extern CudaResult cuLaunchCooperativeKernel(
        IntPtr function,
        uint gridDimX, uint gridDimY, uint gridDimZ,
        uint blockDimX, uint blockDimY, uint blockDimZ,
        uint sharedMemBytes,
        IntPtr stream,
        IntPtr kernelParams);

    [DllImport(CudaLibrary, EntryPoint = "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags")]
    public static extern CudaResult cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        out int numBlocks,
        IntPtr func,
        int blockSize,
        nint dynamicSMemSize,
        uint flags);

    [DllImport(CudaLibrary, EntryPoint = "cuStreamCreate")]
    public static extern CudaResult cuStreamCreate(out IntPtr stream, uint flags);

    [DllImport(CudaLibrary, EntryPoint = "cuStreamGetFlags")]
    public static extern CudaResult cuStreamGetFlags(IntPtr stream, out uint flags);

    [DllImport(CudaLibrary, EntryPoint = "cuStreamDestroy_v2")]
    public static extern CudaResult cuStreamDestroy(IntPtr stream);

    [DllImport(CudaLibrary, EntryPoint = "cuStreamSynchronize")]
    private static extern CudaResult cuStreamSynchronizeNative(IntPtr stream);

    // Every stream synchronization in the backend goes through this binding, so the residency probe counts
    // them all here, after the driver reports success, instead of only the ones a Synchronize() wrapper makes.
    public static CudaResult cuStreamSynchronize(IntPtr stream)
    {
        var result = CudaContextScheduling.EffectivePolicy == GpuHostWaitPolicy.PollThenBlock
            ? PollThenBlockStreamSynchronize(stream)
            : cuStreamSynchronizeNative(stream);
        if (result == CudaResult.Success) GpuLaunchProbe.OnSynchronize(GpuBackendType.Cuda);
        return result;
    }

    // CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING: cuEventSynchronize on it blocks the thread whatever the
    // context's scheduling flag.
    private const uint BlockingWaitEventFlags = 0x1 | 0x2;

    /// <summary>
    /// <see cref="GpuHostWaitPolicy.PollThenBlock"/>: polls the stream for the poll window (a short wait ends as a spin
    /// wait does), then waits on a blocking-sync event recorded behind everything queued so far. Under the context's
    /// spin flag, cuStreamSynchronize itself spins a core for as long as the device takes: a device starved of memory
    /// by other processes left a process spinning for hours with nothing of its own running. Any result other than
    /// finished / not ready, or an event the current context cannot make, falls back to cuStreamSynchronize, so errors
    /// and capture checks surface exactly as before.
    /// </summary>
    /// <remarks>
    /// Every path ends in a native cuStreamSynchronize, which returns at once on a stream already finished: a query or
    /// an event wait reports completion, but only a stream synchronization makes the stream's completed cuMemFreeAsync
    /// frees releasable, so without it a cuMemPoolTrimTo after the wait (empty_cache, an engine reset) freed nothing.
    /// </remarks>
    private static CudaResult PollThenBlockStreamSynchronize(IntPtr stream)
    {
        var result = cuStreamQuery(stream);
        if (result != CudaResult.NotReady) return cuStreamSynchronizeNative(stream);
        long windowTicks = GpuHostWaitOptions.PollWindowTicks;
        if (windowTicks > 0)
        {
            long window = (long)((double)windowTicks * System.Diagnostics.Stopwatch.Frequency / TimeSpan.TicksPerSecond);
            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            while (System.Diagnostics.Stopwatch.GetTimestamp() - start < window)
            {
                System.Threading.Thread.SpinWait(4);
                result = cuStreamQuery(stream);
                if (result != CudaResult.NotReady) return cuStreamSynchronizeNative(stream);
            }
        }
        System.Threading.Interlocked.Increment(ref s_pollThenBlockBlockedWaits);
        var created = cuEventCreate(out IntPtr done, BlockingWaitEventFlags);
        if (created != CudaResult.Success)
        {
            WarnBlockingWaitUnavailable("cuEventCreate", created);
            return cuStreamSynchronizeNative(stream);
        }
        try
        {
            var recorded = cuEventRecord(done, stream);
            if (recorded == CudaResult.Success) cuEventSynchronizeNative(done);
            else WarnBlockingWaitUnavailable("cuEventRecord", recorded);
            // Finished (or failed) by now: the native wait returns at once and reports an error as it always did.
            return cuStreamSynchronizeNative(stream);
        }
        finally
        {
            cuEventDestroy(done);
        }
    }

    private static long s_pollThenBlockBlockedWaits;
    internal static long PollThenBlockBlockedWaitsForTests => System.Threading.Interlocked.Read(ref s_pollThenBlockBlockedWaits);
    private static int s_blockingWaitWarned;

    // The blocking event could not be made or recorded: this wait (and any like it) spins in cuStreamSynchronize, which
    // the poll-then-block policy exists to avoid. Reported once.
    private static void WarnBlockingWaitUnavailable(string call, CudaResult result)
    {
        if (System.Threading.Interlocked.Exchange(ref s_blockingWaitWarned, 1) == 0)
            System.Diagnostics.Trace.TraceWarning(
                $"A poll-then-block stream wait could not block ({call} returned {result}); it waits in cuStreamSynchronize, "
                + "which spins a core with the context's scheduling flag.");
    }

    [DllImport(CudaLibrary, EntryPoint = "cuCtxSynchronize")]
    private static extern CudaResult cuCtxSynchronizeNative();

    // A context-wide wait blocks the host like a stream sync; counted here, after success, like cuStreamSynchronize.
    public static CudaResult cuCtxSynchronize()
    {
        var result = cuCtxSynchronizeNative();
        if (result == CudaResult.Success) GpuLaunchProbe.OnSynchronize(GpuBackendType.Cuda);
        return result;
    }

    [DllImport(CudaLibrary, EntryPoint = "cuStreamQuery")]
    public static extern CudaResult cuStreamQuery(IntPtr stream);

    [DllImport(CudaLibrary, EntryPoint = "cuStreamCreateWithPriority")]
    public static extern CudaResult cuStreamCreateWithPriority(out IntPtr stream, uint flags, int priority);

    [DllImport(CudaLibrary, EntryPoint = "cuStreamWaitEvent")]
    public static extern CudaResult cuStreamWaitEvent(IntPtr stream, IntPtr hEvent, uint flags);

    // Event APIs
    [DllImport(CudaLibrary, EntryPoint = "cuEventCreate")]
    public static extern CudaResult cuEventCreate(out IntPtr phEvent, uint flags);

    [DllImport(CudaLibrary, EntryPoint = "cuEventDestroy_v2")]
    public static extern CudaResult cuEventDestroy(IntPtr hEvent);

    [DllImport(CudaLibrary, EntryPoint = "cuEventRecord")]
    public static extern CudaResult cuEventRecord(IntPtr hEvent, IntPtr stream);

    [DllImport(CudaLibrary, EntryPoint = "cuEventRecordWithFlags")]
    public static extern CudaResult cuEventRecordWithFlags(
        IntPtr hEvent, IntPtr stream, uint flags);

    [DllImport(CudaLibrary, EntryPoint = "cuEventSynchronize")]
    private static extern CudaResult cuEventSynchronizeNative(IntPtr hEvent);

    // Waiting on an event blocks the host until the device reaches it; counted here, after success.
    public static CudaResult cuEventSynchronize(IntPtr hEvent)
    {
        var result = cuEventSynchronizeNative(hEvent);
        if (result == CudaResult.Success) GpuLaunchProbe.OnSynchronize(GpuBackendType.Cuda);
        return result;
    }

    [DllImport(CudaLibrary, EntryPoint = "cuEventQuery")]
    public static extern CudaResult cuEventQuery(IntPtr hEvent);

    [DllImport(CudaLibrary, EntryPoint = "cuEventElapsedTime")]
    public static extern CudaResult cuEventElapsedTime(out float pMilliseconds, IntPtr hStart, IntPtr hEnd);

    // Async memory transfer APIs
    [DllImport(CudaLibrary, EntryPoint = "cuMemcpyHtoDAsync_v2")]
    internal static extern CudaResult cuMemcpyHtoDAsyncNative(IntPtr dstDevice, [ReadOnlyOperand] IntPtr srcHost, ulong byteCount, IntPtr stream);

    /// <summary>Host-to-device copy; counted by <see cref="AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe.OnUpload"/> (every upload goes through here).</summary>
    public static CudaResult cuMemcpyHtoDAsync(IntPtr dstDevice, [ReadOnlyOperand] IntPtr srcHost, ulong byteCount, IntPtr stream)
    {
        AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe.OnUpload((long)byteCount);
        AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.CountRawHostTransferIfCapturing();
        return cuMemcpyHtoDAsyncNative(dstDevice, srcHost, byteCount, stream);
    }

    [DllImport(CudaLibrary, EntryPoint = "cuMemcpyDtoHAsync_v2")]
    private static extern CudaResult cuMemcpyDtoHAsyncNative(IntPtr dstHost, IntPtr srcDevice, ulong byteCount, IntPtr stream);

    /// <summary>Device-to-host copy; counted by <see cref="AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.RawHostTransfersDuringCapture"/>
    /// while a capture is open, so a readback that bypasses <see cref="StreamOrdered.CopyDtoH"/> is still seen.</summary>
    public static CudaResult cuMemcpyDtoHAsync(IntPtr dstHost, IntPtr srcDevice, ulong byteCount, IntPtr stream)
    {
        AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.CountRawHostTransferIfCapturing();
        return cuMemcpyDtoHAsyncNative(dstHost, srcDevice, byteCount, stream);
    }

    [DllImport(CudaLibrary, EntryPoint = "cuMemcpyDtoDAsync_v2")]
    public static extern CudaResult cuMemcpyDtoDAsync(IntPtr dstDevice, IntPtr srcDevice, ulong byteCount, IntPtr stream);

    // Event flag constants
    public const uint CU_EVENT_DEFAULT = 0;
    public const uint CU_EVENT_BLOCKING_SYNC = 1;
    public const uint CU_EVENT_DISABLE_TIMING = 2;
    public const uint CU_EVENT_INTERPROCESS = 4;
    public const uint CU_EVENT_RECORD_EXTERNAL = 1;

    // Stream flag constants
    public const uint CU_STREAM_DEFAULT = 0;
    public const uint CU_STREAM_NON_BLOCKING = 1;

    // ──────────────────────────────────────────────────────────────
    // Driver version detection
    // ──────────────────────────────────────────────────────────────

    [DllImport(CudaLibrary, EntryPoint = "cuDriverGetVersion")]
    public static extern CudaResult cuDriverGetVersion(out int driverVersion);

    /// <summary>
    /// Gets the CUDA driver version. Returns 0 if unavailable.
    /// Version format: major*1000 + minor*10 (e.g., 12040 = CUDA 12.4).
    /// </summary>
    public static int DriverVersion
    {
        get
        {
            try
            {
                if (!IsAvailable) return 0;
                var result = cuDriverGetVersion(out int version);
                return result == CudaResult.Success ? version : 0;
            }
            catch { return 0; }
        }
    }

    /// <summary>
    /// Gets whether the CUDA driver supports graph capture (requires CUDA 10.0+, version >= 10000).
    /// </summary>
    public static bool SupportsGraphCapture => DriverVersion >= 10000;

    /// <summary>
    /// Gets whether the CUDA driver supports peer access (requires CUDA 4.0+, version >= 4000).
    /// </summary>
    public static bool SupportsPeerAccess => DriverVersion >= 4000;

    /// <summary>
    /// Gets whether the CUDA driver supports pinned host memory (requires CUDA 2.0+).
    /// </summary>
    public static bool SupportsPinnedMemory => DriverVersion >= 2000;

    // ──────────────────────────────────────────────────────────────
    // CUDA Graph APIs (cuStreamBeginCapture/cuGraphLaunch)
    // ──────────────────────────────────────────────────────────────

    /// <summary>Stream capture mode for cuStreamBeginCapture.</summary>
    public const int CU_STREAM_CAPTURE_MODE_GLOBAL = 0;
    public const int CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1;
    public const int CU_STREAM_CAPTURE_MODE_RELAXED = 2;

    [DllImport(CudaLibrary, EntryPoint = "cuStreamBeginCapture")]
    public static extern CudaResult cuStreamBeginCapture(IntPtr stream, int mode);

    [DllImport(CudaLibrary, EntryPoint = "cuStreamEndCapture")]
    public static extern CudaResult cuStreamEndCapture(IntPtr stream, out IntPtr graph);

    [DllImport(CudaLibrary, EntryPoint = "cuGraphInstantiateWithFlags")]
    public static extern CudaResult cuGraphInstantiate(
        out IntPtr graphExec, IntPtr graph, ulong flags);

    [DllImport(CudaLibrary, EntryPoint = "cuGraphLaunch")]
    public static extern CudaResult cuGraphLaunch(IntPtr graphExec, IntPtr stream);

    // Pass nodes=IntPtr.Zero to query just the node count (numNodes is in/out).
    [DllImport(CudaLibrary, EntryPoint = "cuGraphGetNodes")]
    public static extern CudaResult cuGraphGetNodes(IntPtr graph, IntPtr nodes, ref ulong numNodes);

    [DllImport(CudaLibrary, EntryPoint = "cuGraphGetNodes")]
    public static extern CudaResult cuGraphGetNodesArray(IntPtr graph, [Out] IntPtr[] nodes, ref ulong numNodes);

    // CUgraphNodeType: 0=KERNEL 1=MEMCPY 2=MEMSET 3=HOST 4=GRAPH 5=EMPTY 6=WAIT_EVENT 7=EVENT_RECORD
    // 8=EXT_SEMAS_SIGNAL 9=EXT_SEMAS_WAIT 10=MEM_ALLOC 11=MEM_FREE 12=BATCH_MEMOP
    [DllImport(CudaLibrary, EntryPoint = "cuGraphNodeGetType")]
    public static extern CudaResult cuGraphNodeGetType(IntPtr node, out int type);

    // Graph node introspection for capture diagnostics: which kernel a memset node zeroes for.
    [DllImport(CudaLibrary, EntryPoint = "cuGraphNodeGetDependentNodes")]
    public static extern CudaResult cuGraphNodeGetDependentNodes(IntPtr node, [Out] IntPtr[]? dependentNodes, ref ulong numDependentNodes);

    [DllImport(CudaLibrary, EntryPoint = "cuGraphNodeGetDependencies")]
    public static extern CudaResult cuGraphNodeGetDependencies(IntPtr node, [Out] IntPtr[]? dependencies, ref ulong numDependencies);

    /// <summary>Writes a CUDA_KERNEL_NODE_PARAMS (v1, 56 bytes) whose first field is the CUfunction.</summary>
    [DllImport(CudaLibrary, EntryPoint = "cuGraphKernelNodeGetParams")]
    public static extern CudaResult cuGraphKernelNodeGetParams(IntPtr node, IntPtr nodeParams);

    /// <summary>Writes a CUDA_MEMSET_NODE_PARAMS: dst@0, pitch@8, value@16, elementSize@20, width@24, height@32.</summary>
    [DllImport(CudaLibrary, EntryPoint = "cuGraphMemsetNodeGetParams")]
    public static extern CudaResult cuGraphMemsetNodeGetParams(IntPtr node, IntPtr nodeParams);

    /// <summary>The mangled name of a CUfunction (driver 12.3+; older drivers lack the export).</summary>
    [DllImport(CudaLibrary, EntryPoint = "cuFuncGetName")]
    public static extern CudaResult cuFuncGetName(out IntPtr name, IntPtr func);

    [DllImport(CudaLibrary, EntryPoint = "cuGraphDestroy")]
    public static extern CudaResult cuGraphDestroy(IntPtr graph);

    [DllImport(CudaLibrary, EntryPoint = "cuGraphExecDestroy")]
    public static extern CudaResult cuGraphExecDestroy(IntPtr graphExec);

    [DllImport(CudaLibrary, EntryPoint = "cuStreamIsCapturing")]
    public static extern CudaResult cuStreamIsCapturing(IntPtr stream, out int captureStatus);

    [DllImport(CudaLibrary, EntryPoint = "cuMemsetD32Async")]
    public static extern CudaResult cuMemsetD32Async(IntPtr dstDevice, uint ui, ulong n, IntPtr stream);

    [DllImport(CudaLibrary, EntryPoint = "cuMemsetD8Async")]
    public static extern CudaResult cuMemsetD8Async(IntPtr dstDevice, byte uc, ulong n, IntPtr stream);

    /// <summary>
    /// Result of cuGraphExecUpdate_v2 (CUgraphExecUpdateResultInfo). `result` 0
    /// (CU_GRAPH_EXEC_UPDATE_SUCCESS) means the existing exec was updated in place
    /// from the new graph — far cheaper than re-instantiating — so a captured step
    /// whose only change is a scalar kernel arg (e.g. Adam's bias-correction step)
    /// can be replayed across steps. Non-zero means topology changed too much and
    /// the caller must re-instantiate.
    /// </summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct CUgraphExecUpdateResultInfo
    {
        public int result;          // CUgraphExecUpdateResult enum
        public IntPtr errorNode;    // CUgraphNode
        public IntPtr errorFromNode;// CUgraphNode
    }

    [DllImport(CudaLibrary, EntryPoint = "cuGraphExecUpdate_v2")]
    public static extern CudaResult cuGraphExecUpdate(
        IntPtr hGraphExec, IntPtr hGraph, ref CUgraphExecUpdateResultInfo resultInfo);

    // ──────────────────────────────────────────────────────────────
    // Multi-GPU context management
    // ──────────────────────────────────────────────────────────────

    [DllImport(CudaLibrary, EntryPoint = "cuCtxSetCurrent")]
    public static extern CudaResult cuCtxSetCurrent(IntPtr ctx);

    [DllImport(CudaLibrary, EntryPoint = "cuCtxGetCurrent")]
    public static extern CudaResult cuCtxGetCurrent(out IntPtr ctx);

    [DllImport(CudaLibrary, EntryPoint = "cuCtxGetDevice")]
    public static extern CudaResult cuCtxGetDevice(out int device);

    [DllImport(CudaLibrary, EntryPoint = "cuCtxPushCurrent_v2")]
    public static extern CudaResult cuCtxPushCurrent(IntPtr ctx);

    [DllImport(CudaLibrary, EntryPoint = "cuCtxPopCurrent_v2")]
    public static extern CudaResult cuCtxPopCurrent(out IntPtr ctx);

    // Virtual memory management: a reserved address range mapped onto physical allocations. Tests map one small
    // allocation many times over, to address a range far larger than the device holds.
    [DllImport(CudaLibrary, EntryPoint = "cuMemGetAllocationGranularity")]
    public static extern CudaResult cuMemGetAllocationGranularity(out ulong granularity, ref CudaMemAllocationProp prop, int option);

    [DllImport(CudaLibrary, EntryPoint = "cuMemCreate")]
    public static extern CudaResult cuMemCreate(out ulong handle, ulong size, ref CudaMemAllocationProp prop, ulong flags);

    [DllImport(CudaLibrary, EntryPoint = "cuMemRelease")]
    public static extern CudaResult cuMemRelease(ulong handle);

    [DllImport(CudaLibrary, EntryPoint = "cuMemAddressReserve")]
    public static extern CudaResult cuMemAddressReserve(out IntPtr ptr, ulong size, ulong alignment, IntPtr addr, ulong flags);

    [DllImport(CudaLibrary, EntryPoint = "cuMemAddressFree")]
    public static extern CudaResult cuMemAddressFree(IntPtr ptr, ulong size);

    [DllImport(CudaLibrary, EntryPoint = "cuMemMap")]
    public static extern CudaResult cuMemMap(IntPtr ptr, ulong size, ulong offset, ulong handle, ulong flags);

    [DllImport(CudaLibrary, EntryPoint = "cuMemUnmap")]
    public static extern CudaResult cuMemUnmap(IntPtr ptr, ulong size);

    [DllImport(CudaLibrary, EntryPoint = "cuMemSetAccess")]
    public static extern CudaResult cuMemSetAccess(IntPtr ptr, ulong size, ref CudaMemAccessDesc desc, ulong count);

    [DllImport(CudaLibrary, EntryPoint = "cuMemcpyPeerAsync")]
    public static extern CudaResult cuMemcpyPeerAsync(
        IntPtr dstDevice, IntPtr dstContext,
        IntPtr srcDevice, IntPtr srcContext,
        ulong byteCount, IntPtr stream);

    [DllImport(CudaLibrary, EntryPoint = "cuCtxEnablePeerAccess")]
    public static extern CudaResult cuCtxEnablePeerAccess(IntPtr peerContext, uint flags);

    [DllImport(CudaLibrary, EntryPoint = "cuDeviceCanAccessPeer")]
    public static extern CudaResult cuDeviceCanAccessPeer(out int canAccessPeer, int device, int peerDevice);

    // ──────────────────────────────────────────────────────────────
    // Pinned (page-locked) memory
    // ──────────────────────────────────────────────────────────────

    [DllImport(CudaLibrary, EntryPoint = "cuMemAllocHost_v2")]
    public static extern CudaResult cuMemAllocHost(out IntPtr pp, ulong bytesize);

    /// <summary>Unified-memory allocation (cudaMallocManaged equivalent at
    /// the driver-API level). Driver handles page migration on access. Used
    /// by <see cref="WeightLifetime.GpuManaged"/> via the offload pool.</summary>
    [DllImport(CudaLibrary, EntryPoint = "cuMemAllocManaged")]
    public static extern CudaResult cuMemAllocManaged(out IntPtr dptr, ulong bytesize, uint flags);

    /// <summary>cuMemAllocManaged flag: attach to global stream context (default).</summary>
    public const uint CU_MEM_ATTACH_GLOBAL = 1;
    /// <summary>cuMemAllocManaged flag: attach to host stream only.</summary>
    public const uint CU_MEM_ATTACH_HOST = 2;

    /// <summary>The device address of page-locked host memory from <see cref="cuMemAllocHost"/> (flags 0).</summary>
    [DllImport(CudaLibrary, EntryPoint = "cuMemHostGetDevicePointer_v2")]
    public static extern CudaResult cuMemHostGetDevicePointer(out IntPtr dptr, IntPtr p, uint flags);

    [DllImport(CudaLibrary, EntryPoint = "cuMemFreeHost")]
    public static extern CudaResult cuMemFreeHost(IntPtr p);

    [DllImport(CudaLibrary, EntryPoint = "cuMemHostRegister_v2")]
    public static extern CudaResult cuMemHostRegister(IntPtr p, ulong bytesize, uint flags);

    [DllImport(CudaLibrary, EntryPoint = "cuMemHostUnregister")]
    public static extern CudaResult cuMemHostUnregister(IntPtr p);

    /// <summary>Flag for cuMemHostRegister: memory is portable across contexts.</summary>
    public const uint CU_MEMHOSTREGISTER_PORTABLE = 1;
    /// <summary>Flag for cuMemHostRegister: memory is mapped into device address space.</summary>
    public const uint CU_MEMHOSTREGISTER_DEVICEMAP = 2;

    /// <summary>Allocates a CUDA device buffer of <paramref name="bytesize"/>
    /// bytes; caller frees with <see cref="cuMemFree"/>. Used by the on-device
    /// dispatch path in <see cref="CuRand"/> / etc.
    /// and by the transport-side wrappers (NCCL, etc.) to stage host tensors.</summary>
    [DllImport(CudaLibrary, EntryPoint = "cuMemAlloc_v2")]
    public static extern CudaResult cuMemAlloc(out IntPtr dptr, ulong bytesize);

    /// <summary>Returns free and total device memory in bytes (diagnostic).</summary>
    [DllImport(CudaLibrary, EntryPoint = "cuMemGetInfo_v2")]
    public static extern CudaResult cuMemGetInfo(out ulong free, out ulong total);

    /// <summary>Frees a device buffer allocated via <see cref="cuMemAlloc"/>.</summary>
    [DllImport(CudaLibrary, EntryPoint = "cuMemFree_v2")]
    public static extern CudaResult cuMemFree(IntPtr dptr);

    /// <summary>Synchronous host-to-device copy.</summary>
    [DllImport(CudaLibrary, EntryPoint = "cuMemcpyHtoD_v2")]
    private static extern CudaResult cuMemcpyHtoDNative(IntPtr dstDevice, [ReadOnlyOperand] IntPtr srcHost, ulong byteCount);

    /// <summary>Host-to-device copy; counted by <see cref="AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe.OnUpload"/> (every upload goes through here).</summary>
    public static CudaResult cuMemcpyHtoD(IntPtr dstDevice, [ReadOnlyOperand] IntPtr srcHost, ulong byteCount)
    {
        AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe.OnUpload((long)byteCount);
        AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.CountRawHostTransferIfCapturing();
        var stream = CudaCurrentStream.ForCurrentContext();
        return stream != IntPtr.Zero
            ? cuMemcpyHtoDAsyncNative(dstDevice, srcHost, byteCount, stream)
            : cuMemcpyHtoDNative(dstDevice, srcHost, byteCount);
    }

    /// <summary>Synchronous device-to-host copy.</summary>
    [DllImport(CudaLibrary, EntryPoint = "cuMemcpyDtoH_v2")]
    private static extern CudaResult cuMemcpyDtoHNative(IntPtr dstHost, IntPtr srcDevice, ulong byteCount);

    /// <summary>Device-to-host copy on the current stream when there is one (see <see cref="CudaCurrentStream"/>).</summary>
    public static CudaResult cuMemcpyDtoH(IntPtr dstHost, IntPtr srcDevice, ulong byteCount)
        => StreamOrdered.CopyDtoH(dstHost, srcDevice, byteCount, cuMemcpyDtoHNative);

    /// <summary>
    /// Legacy-stream copy/memset replacements shared by the binding classes: the stream-ordered form on the current
    /// stream (see <see cref="CudaCurrentStream"/>), or the given legacy call when there is no current stream.
    /// </summary>
    internal static class StreamOrdered
    {
        internal delegate CudaResult Copy(IntPtr dst, IntPtr src, ulong byteCount);
        internal delegate CudaResult Memset32(IntPtr dst, uint value, ulong count);

        internal static CudaResult CopyDtoH(IntPtr dstHost, IntPtr srcDevice, ulong byteCount, Copy legacy)
        {
            CudaBackend.CountRawHostTransferIfCapturing();
            var stream = CudaCurrentStream.ForCurrentContext();
            if (stream == IntPtr.Zero) return legacy(dstHost, srcDevice, byteCount);
            var result = cuMemcpyDtoHAsyncNative(dstHost, srcDevice, byteCount, stream);
            return result != CudaResult.Success ? result : cuStreamSynchronize(stream);
        }

        internal static CudaResult CopyDtoD(IntPtr dstDevice, IntPtr srcDevice, ulong byteCount, Copy legacy)
        {
            var stream = CudaCurrentStream.ForCurrentContext();
            return stream == IntPtr.Zero
                ? legacy(dstDevice, srcDevice, byteCount)
                : cuMemcpyDtoDAsync(dstDevice, srcDevice, byteCount, stream);
        }

        internal static CudaResult MemsetD32(IntPtr dstDevice, uint value, ulong count, Memset32 legacy)
        {
            var stream = CudaCurrentStream.ForCurrentContext();
            return stream == IntPtr.Zero
                ? legacy(dstDevice, value, count)
                : cuMemsetD32Async(dstDevice, value, count, stream);
        }
    }
}
