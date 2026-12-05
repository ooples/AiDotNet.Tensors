// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Pure P/Invoke OpenCL bindings - no managed GPU runtime dependency.
// Works on ALL .NET versions including .NET Framework 4.6.2.

using AiDotNet.Tensors.Helpers;
using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL
{
    /// <summary>
    /// Pure P/Invoke bindings for OpenCL. No managed GPU runtime dependencies.
    /// This allows DirectGpu to work on .NET Framework 4.6.2+.
    /// </summary>
    internal static class OpenClNativeBindings
    {
        // OpenCL library name varies by platform
        private const string OpenClLibrary = "OpenCL";

        static OpenClNativeBindings() => OpenClRuntimeDefaults.Apply();

        // Some AMD OpenCL drivers do not safely tolerate clCreateCommandQueue entering from
        // multiple host threads, even when the calls target different contexts. Keep the gate
        // process-wide so per-context queues, profiling probes, and explicit streams all obey
        // the same native-driver contract. This is initialization-only; steady-state enqueues
        // never take this lock.
        private static readonly object CommandQueueCreationLock = new object();

        #region Error Codes

        public const int CL_SUCCESS = 0;
        public const int CL_DEVICE_NOT_FOUND = -1;
        public const int CL_BUILD_PROGRAM_FAILURE = -11;
        public const int CL_OUT_OF_HOST_MEMORY = -6;
        public const int CL_INVALID_VALUE = -30;

        #endregion

        #region Device Types

        public const ulong CL_DEVICE_TYPE_CPU = 2;
        public const ulong CL_DEVICE_TYPE_GPU = 4;
        public const ulong CL_DEVICE_TYPE_ALL = 0xFFFFFFFF;

        #endregion

        #region Memory Flags

        public const ulong CL_MEM_READ_WRITE = 1;
        public const ulong CL_MEM_WRITE_ONLY = 2;
        public const ulong CL_MEM_READ_ONLY = 4;
        public const ulong CL_MEM_COPY_HOST_PTR = 32;

        #endregion

        #region Command Queue Properties

        /// <summary>
        /// Enable profiling on a command queue.
        /// Required for clGetEventProfilingInfo to work.
        /// </summary>
        public const ulong CL_QUEUE_PROFILING_ENABLE = 2;

        #endregion

        #region Event Profiling Info

        /// <summary>
        /// Timestamp when command was queued.
        /// </summary>
        public const uint CL_PROFILING_COMMAND_QUEUED = 0x1280;

        /// <summary>
        /// Timestamp when command was submitted to device.
        /// </summary>
        public const uint CL_PROFILING_COMMAND_SUBMIT = 0x1281;

        /// <summary>
        /// Timestamp when command started execution on device.
        /// </summary>
        public const uint CL_PROFILING_COMMAND_START = 0x1282;

        /// <summary>
        /// Timestamp when command finished execution on device.
        /// </summary>
        public const uint CL_PROFILING_COMMAND_END = 0x1283;

        /// <summary>
        /// Timestamp when command was completed (OpenCL 2.0+).
        /// </summary>
        public const uint CL_PROFILING_COMMAND_COMPLETE = 0x1284;

        #endregion

        #region Device Info

        public const uint CL_DEVICE_TYPE = 0x1000;
        public const uint CL_DEVICE_NAME = 0x102B;
        public const uint CL_DEVICE_VENDOR = 0x102C;
        public const uint CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002;
        public const uint CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F;
        public const uint CL_DEVICE_MAX_MEM_ALLOC_SIZE = 0x1010;
        public const uint CL_DEVICE_MEM_BASE_ADDR_ALIGN = 0x1019;
        public const uint CL_DEVICE_LOCAL_MEM_SIZE = 0x1023;
        public const uint CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004;
        public const uint CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS = 0x1003;
        public const uint CL_DEVICE_MAX_WORK_ITEM_SIZES = 0x1005;
        public const uint CL_DEVICE_DRIVER_VERSION = 0x102D;
        public const uint CL_DEVICE_VERSION = 0x102F;
        public const uint CL_DEVICE_EXTENSIONS = 0x1030;
        public const uint CL_DEVICE_MAX_CLOCK_FREQUENCY = 0x100C;
        public const uint CL_DEVICE_BOARD_NAME_AMD = 0x4038;
        public const uint CL_DEVICE_COMPUTE_CAPABILITY_MAJOR_NV = 0x4000;
        public const uint CL_DEVICE_COMPUTE_CAPABILITY_MINOR_NV = 0x4001;

        #endregion

        #region Kernel Info

        public const uint CL_KERNEL_WORK_GROUP_SIZE = 0x11B0;

        /// <summary>clGetKernelWorkGroupInfo: the local memory one group of the kernel uses (its static __local arrays plus any
        /// local arguments already set), a cl_ulong.</summary>
        public const uint CL_KERNEL_LOCAL_MEM_SIZE = 0x11B2;

        /// <summary>clGetKernelInfo: the number of arguments the kernel declares.</summary>
        public const uint CL_KERNEL_NUM_ARGS = 0x1191;
        public const uint CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE = 0x11B3;

        public const uint CL_PROGRAM_BINARY_TYPE = 0x1184;
        public const uint CL_PROGRAM_BINARY_TYPE_NONE = 0x0;
        public const uint CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT = 0x1;
        public const uint CL_PROGRAM_BINARY_TYPE_LIBRARY = 0x2;
        public const uint CL_PROGRAM_BINARY_TYPE_EXECUTABLE = 0x4;

        #endregion

        #region Platform Functions

        [DllImport(OpenClLibrary, EntryPoint = "clGetPlatformIDs")]
        public static extern int GetPlatformIDs(
            uint numEntries,
            [Out] IntPtr[]? platforms,
            out uint numPlatforms);

        #endregion

        #region Device Functions

        [DllImport(OpenClLibrary, EntryPoint = "clGetDeviceIDs")]
        public static extern int GetDeviceIDs(
            IntPtr platform,
            ulong deviceType,
            uint numEntries,
            [Out] IntPtr[]? devices,
            out uint numDevices);

        [DllImport(OpenClLibrary, EntryPoint = "clGetDeviceInfo")]
        public static extern int GetDeviceInfo(
            IntPtr device,
            uint paramName,
            UIntPtr paramValueSize,
            IntPtr paramValue,
            out UIntPtr paramValueSizeRet);

        #endregion

        #region Context Functions

        [DllImport(OpenClLibrary, EntryPoint = "clCreateContext")]
        public static extern IntPtr CreateContext(
            IntPtr properties,
            uint numDevices,
            [In] IntPtr[] devices,
            IntPtr pfnNotify,
            IntPtr userData,
            out int errcode);

        [DllImport(OpenClLibrary, EntryPoint = "clReleaseContext")]
        public static extern int ReleaseContext(IntPtr context);

        #endregion

        #region Command Queue Functions

        [DllImport(OpenClLibrary, EntryPoint = "clCreateCommandQueue")]
        private static extern IntPtr CreateCommandQueueNative(
            IntPtr context,
            IntPtr device,
            ulong properties,
            out int errcode);

        public static IntPtr CreateCommandQueue(
            IntPtr context,
            IntPtr device,
            ulong properties,
            out int errcode)
        {
            lock (CommandQueueCreationLock)
            {
                return CreateCommandQueueNative(context, device, properties, out errcode);
            }
        }

        [DllImport(OpenClLibrary, EntryPoint = "clReleaseCommandQueue")]
        private static extern int ReleaseCommandQueueNative(IntPtr commandQueue);

        // A released handle value can be reused by a later queue; drop its drained record first.
        public static int ReleaseCommandQueue(IntPtr commandQueue)
        {
            ForgetQueue(commandQueue);
            return ReleaseCommandQueueNative(commandQueue);
        }

        [DllImport(OpenClLibrary, EntryPoint = "clFinish")]
        private static extern int FinishNative(IntPtr commandQueue);

        // Every queue drain in the backend goes through this binding, so the residency probe counts them all
        // here, after CL_SUCCESS, instead of only the ones a Synchronize() wrapper makes.
        public static int Finish(IntPtr commandQueue)
        {
            var state = s_queueStates.GetOrAdd(commandQueue, _ => new QueueDrainState());
            long enqueued = Volatile.Read(ref state.Enqueued);
            int result = FinishNative(commandQueue);
            if ((OpenClNative.ClError)result == OpenClNative.ClError.Success)
            {
                GpuLaunchProbe.OnSynchronize(GpuBackendType.OpenCl);
                DirectOpenClFlushPolicy.OnHostWaited();
                Volatile.Write(ref state.DrainedAt, enqueued);
            }
            return result;
        }

        // Whether a queue has nothing pending, known without asking the driver. Every clEnqueue* binding counts its
        // queue's enqueues after the call returns, and a successful clFinish records the count it read before draining:
        // while no enqueue on that queue has returned since, the queue is still drained. (An enqueue that returned
        // before the count was read was drained by the clFinish; one that returned later has bumped the count.) A marker
        // cannot answer this reliably: NVIDIA's OpenCL reports even a drained queue's marker through its event thread,
        // which under load (the RTX 3090 runner sharing the GPU with another process) took longer than any poll window.
        private sealed class QueueDrainState
        {
            public long Enqueued;
            public long DrainedAt = -1;
        }

        // Only queues that have been drained at least once get an entry; an enqueue on any other queue costs one lookup.
        private static readonly System.Collections.Concurrent.ConcurrentDictionary<IntPtr, QueueDrainState> s_queueStates = new();

        // Also called by the OpenClNative and ClBlastNative enqueue wrappers, which share these queues.
        internal static void NoteEnqueued(IntPtr commandQueue)
        {
            if (s_queueStates.TryGetValue(commandQueue, out var state)) Interlocked.Increment(ref state.Enqueued);
        }

        internal static bool IsKnownDrained(IntPtr commandQueue) =>
            s_queueStates.TryGetValue(commandQueue, out var state)
            && Volatile.Read(ref state.DrainedAt) == Volatile.Read(ref state.Enqueued);

        /// <summary>Enqueues on <paramref name="commandQueue"/> since it was first drained (tests: proves an answer did not enqueue).</summary>
        internal static long EnqueuedSinceFirstDrain(IntPtr commandQueue) =>
            s_queueStates.TryGetValue(commandQueue, out var state) ? Volatile.Read(ref state.Enqueued) : 0;

        internal static void ForgetQueue(IntPtr commandQueue) => s_queueStates.TryRemove(commandQueue, out _);

        [DllImport(OpenClLibrary, EntryPoint = "clFlush")]
        public static extern int Flush(IntPtr commandQueue);

        #endregion

        #region Event Functions

        [DllImport(OpenClLibrary, EntryPoint = "clWaitForEvents")]
        private static extern int WaitForEventsNative(
            uint numEvents,
            [In] IntPtr[] eventList);

        // Waiting on events blocks the host until the device reaches them; counted here, after CL_SUCCESS.
        public static int WaitForEvents(uint numEvents, IntPtr[] eventList)
        {
            int result = WaitForEventsNative(numEvents, eventList);
            if ((OpenClNative.ClError)result == OpenClNative.ClError.Success) { GpuLaunchProbe.OnSynchronize(GpuBackendType.OpenCl); DirectOpenClFlushPolicy.OnHostWaited(); }
            return result;
        }

        [DllImport(OpenClLibrary, EntryPoint = "clGetEventProfilingInfo")]
        public static extern int GetEventProfilingInfo(
            IntPtr eventHandle,
            uint paramName,
            UIntPtr paramValueSize,
            IntPtr paramValue,
            out UIntPtr paramValueSizeRet);

        [DllImport(OpenClLibrary, EntryPoint = "clReleaseEvent")]
        public static extern int ReleaseEvent(IntPtr eventHandle);

        [DllImport(OpenClLibrary, EntryPoint = "clRetainEvent")]
        public static extern int RetainEvent(IntPtr eventHandle);

        [DllImport(OpenClLibrary, EntryPoint = "clGetEventInfo")]
        public static extern int GetEventInfo(
            IntPtr eventHandle,
            uint paramName,
            UIntPtr paramValueSize,
            IntPtr paramValue,
            out UIntPtr paramValueSizeRet);

        [DllImport(OpenClLibrary, EntryPoint = "clEnqueueMarkerWithWaitList")]
        private static extern int EnqueueMarkerWithWaitListNative(
            IntPtr commandQueue,
            uint numEventsInWaitList,
            [In] IntPtr[]? eventWaitList,
            out IntPtr eventOut);

        public static int EnqueueMarkerWithWaitList(
            IntPtr commandQueue,
            uint numEventsInWaitList,
            [In] IntPtr[]? eventWaitList,
            out IntPtr eventOut)
        {
            int result = EnqueueMarkerWithWaitListNative(commandQueue, numEventsInWaitList, eventWaitList, out eventOut);
            NoteEnqueued(commandQueue);
            return result;
        }

        // Event info constants
        public const uint CL_EVENT_COMMAND_EXECUTION_STATUS = 0x11D3;

        // Event execution status values
        public const int CL_QUEUED = 3;
        public const int CL_SUBMITTED = 2;
        public const int CL_RUNNING = 1;
        public const int CL_COMPLETE = 0;

        #endregion

        #region Memory Functions

        [DllImport(OpenClLibrary, EntryPoint = "clCreateBuffer")]
        public static extern IntPtr CreateBuffer(
            IntPtr context,
            ulong flags,
            UIntPtr size,
            [ReadOnlyOperand] IntPtr hostPtr,
            out int errcode);

        [DllImport(OpenClLibrary, EntryPoint = "clReleaseMemObject")]
        public static extern int ReleaseMemObject(IntPtr memObj);

        [DllImport(OpenClLibrary, EntryPoint = "clRetainMemObject")]
        public static extern int RetainMemObject(IntPtr memObj);

        [DllImport(OpenClLibrary, EntryPoint = "clEnqueueReadBuffer")]
        private static extern int EnqueueReadBufferNative(
            IntPtr commandQueue,
            IntPtr buffer,
            uint blockingRead,
            UIntPtr offset,
            UIntPtr size,
            IntPtr ptr,
            uint numEventsInWaitList,
            IntPtr eventWaitList,
            IntPtr eventOut);

        public static int EnqueueReadBuffer(
            IntPtr commandQueue,
            IntPtr buffer,
            uint blockingRead,
            UIntPtr offset,
            UIntPtr size,
            IntPtr ptr,
            uint numEventsInWaitList,
            IntPtr eventWaitList,
            IntPtr eventOut)
        {
            int result = EnqueueReadBufferNative(commandQueue, buffer, blockingRead, offset, size, ptr, numEventsInWaitList, eventWaitList, eventOut);
            NoteEnqueued(commandQueue);
            return result;
        }

        [DllImport(OpenClLibrary, EntryPoint = "clEnqueueReadBuffer")]
        private static extern int EnqueueReadBufferWithEventNative(
            IntPtr commandQueue,
            IntPtr buffer,
            uint blockingRead,
            UIntPtr offset,
            UIntPtr size,
            IntPtr ptr,
            uint numEventsInWaitList,
            IntPtr eventWaitList,
            out IntPtr eventOut);

        public static int EnqueueReadBufferWithEvent(
            IntPtr commandQueue,
            IntPtr buffer,
            uint blockingRead,
            UIntPtr offset,
            UIntPtr size,
            IntPtr ptr,
            uint numEventsInWaitList,
            IntPtr eventWaitList,
            out IntPtr eventOut)
        {
            int result = EnqueueReadBufferWithEventNative(commandQueue, buffer, blockingRead, offset, size, ptr, numEventsInWaitList, eventWaitList, out eventOut);
            NoteEnqueued(commandQueue);
            return result;
        }

        [DllImport(OpenClLibrary, EntryPoint = "clEnqueueWriteBuffer")]
        private static extern int EnqueueWriteBufferNative(
            IntPtr commandQueue,
            IntPtr buffer,
            uint blockingWrite,
            UIntPtr offset,
            UIntPtr size,
            IntPtr ptr,
            uint numEventsInWaitList,
            IntPtr eventWaitList,
            IntPtr eventOut);

        public static int EnqueueWriteBuffer(
            IntPtr commandQueue,
            IntPtr buffer,
            uint blockingWrite,
            UIntPtr offset,
            UIntPtr size,
            IntPtr ptr,
            uint numEventsInWaitList,
            IntPtr eventWaitList,
            IntPtr eventOut)
        {
            int result = EnqueueWriteBufferNative(commandQueue, buffer, blockingWrite, offset, size, ptr, numEventsInWaitList, eventWaitList, eventOut);
            NoteEnqueued(commandQueue);
            return result;
        }

        [DllImport(OpenClLibrary, EntryPoint = "clEnqueueWriteBuffer")]
        private static extern int EnqueueWriteBufferWithEventNative(
            IntPtr commandQueue,
            IntPtr buffer,
            uint blockingWrite,
            UIntPtr offset,
            UIntPtr size,
            [ReadOnlyOperand] IntPtr ptr,
            uint numEventsInWaitList,
            IntPtr eventWaitList,
            out IntPtr eventOut);

        public static int EnqueueWriteBufferWithEvent(
            IntPtr commandQueue,
            IntPtr buffer,
            uint blockingWrite,
            UIntPtr offset,
            UIntPtr size,
            [ReadOnlyOperand] IntPtr ptr,
            uint numEventsInWaitList,
            IntPtr eventWaitList,
            out IntPtr eventOut)
        {
            int result = EnqueueWriteBufferWithEventNative(commandQueue, buffer, blockingWrite, offset, size, ptr, numEventsInWaitList, eventWaitList, out eventOut);
            NoteEnqueued(commandQueue);
            return result;
        }

        // clCreateSubBuffer - creates a buffer object from a region of an existing buffer. The error code reaches the
        // caller: a region the device refuses (CL_MISALIGNED_SUB_BUFFER_OFFSET most often) is indistinguishable from
        // any other failure once the handle is null, and the offset the device would accept is not derivable from it.
        public static IntPtr CreateSubBuffer(IntPtr buffer, int byteOffset, int byteSize, out int err)
        {
            // CL_BUFFER_CREATE_TYPE_REGION = 0x1220
            var region = new BufferRegion { Origin = (UIntPtr)byteOffset, Size = (UIntPtr)byteSize };
            IntPtr subBuf = clCreateSubBuffer(buffer, (uint)CL_MEM_READ_WRITE, 0x1220, ref region, out err);
            return err == 0 ? subBuf : IntPtr.Zero;
        }

        [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
        private struct BufferRegion { public UIntPtr Origin; public UIntPtr Size; }

        [DllImport(OpenClLibrary, EntryPoint = "clCreateSubBuffer")]
        private static extern IntPtr clCreateSubBuffer(
            IntPtr buffer, uint flags, uint bufferCreateType,
            ref BufferRegion bufferCreateInfo, out int errCode);

        [DllImport(OpenClLibrary, EntryPoint = "clEnqueueCopyBuffer")]
        private static extern int EnqueueCopyBufferNative(
            IntPtr commandQueue,
            IntPtr srcBuffer,
            IntPtr dstBuffer,
            UIntPtr srcOffset,
            UIntPtr dstOffset,
            UIntPtr size,
            uint numEventsInWaitList,
            IntPtr eventWaitList,
            IntPtr eventOut);

        public static int EnqueueCopyBuffer(
            IntPtr commandQueue,
            IntPtr srcBuffer,
            IntPtr dstBuffer,
            UIntPtr srcOffset,
            UIntPtr dstOffset,
            UIntPtr size,
            uint numEventsInWaitList,
            IntPtr eventWaitList,
            IntPtr eventOut)
        {
            int result = EnqueueCopyBufferNative(commandQueue, srcBuffer, dstBuffer, srcOffset, dstOffset, size, numEventsInWaitList, eventWaitList, eventOut);
            NoteEnqueued(commandQueue);
            return result;
        }

        #endregion

        #region Program Functions

        [DllImport(OpenClLibrary, EntryPoint = "clCreateProgramWithSource")]
        public static extern IntPtr CreateProgramWithSource(
            IntPtr context,
            uint count,
            [In] string[] strings,
            [In] UIntPtr[]? lengths,
            out int errcode);

        [DllImport(OpenClLibrary, EntryPoint = "clBuildProgram")]
        public static extern int BuildProgram(
            IntPtr program,
            uint numDevices,
            [In] IntPtr[] deviceList,
            string options,
            IntPtr pfnNotify,
            IntPtr userData);

        [DllImport(OpenClLibrary, EntryPoint = "clGetProgramBuildInfo")]
        public static extern int GetProgramBuildInfo(
            IntPtr program,
            IntPtr device,
            uint paramName,
            UIntPtr paramValueSize,
            IntPtr paramValue,
            out UIntPtr paramValueSizeRet);

        [DllImport(OpenClLibrary, EntryPoint = "clReleaseProgram")]
        public static extern int ReleaseProgram(IntPtr program);

        [DllImport(OpenClLibrary, EntryPoint = "clGetProgramInfo")]
        public static extern int GetProgramInfo(
            IntPtr program,
            uint paramName,
            UIntPtr paramValueSize,
            IntPtr paramValue,
            out UIntPtr paramValueSizeRet);

        [DllImport(OpenClLibrary, EntryPoint = "clCreateProgramWithBinary")]
        public static extern IntPtr CreateProgramWithBinary(
            IntPtr context,
            uint numDevices,
            [In] IntPtr[] deviceList,
            [In] UIntPtr[]? lengths,
            [In] IntPtr[] binaries,
            [In, Out] int[] binaryStatus,
            out int errcode);

        // Program info constants
        public const uint CL_PROGRAM_BINARY_SIZES = 0x1165;
        public const uint CL_PROGRAM_BINARIES = 0x1166;

        // Build info constants
        public const uint CL_PROGRAM_BUILD_LOG = 0x1183;

        #endregion

        #region Kernel Functions

        [DllImport(OpenClLibrary, EntryPoint = "clCreateKernel")]
        public static extern IntPtr CreateKernel(
            IntPtr program,
            string kernelName,
            out int errcode);

        [DllImport(OpenClLibrary, EntryPoint = "clReleaseKernel")]
        public static extern int ReleaseKernel(IntPtr kernel);

        [DllImport(OpenClLibrary, EntryPoint = "clSetKernelArg")]
        public static extern int SetKernelArg(
            IntPtr kernel,
            uint argIndex,
            UIntPtr argSize,
            IntPtr argValue);

        [DllImport(OpenClLibrary, EntryPoint = "clEnqueueNDRangeKernel")]
        private static extern int EnqueueNDRangeKernelNative(
            IntPtr commandQueue,
            IntPtr kernel,
            uint workDim,
            [In] UIntPtr[]? globalWorkOffset,
            [In] UIntPtr[] globalWorkSize,
            [In] UIntPtr[] localWorkSize,
            uint numEventsInWaitList,
            IntPtr eventWaitList,
            IntPtr eventOut);

        public static int EnqueueNDRangeKernel(
            IntPtr commandQueue,
            IntPtr kernel,
            uint workDim,
            [In] UIntPtr[]? globalWorkOffset,
            [In] UIntPtr[] globalWorkSize,
            [In] UIntPtr[] localWorkSize,
            uint numEventsInWaitList,
            IntPtr eventWaitList,
            IntPtr eventOut)
        {
            int result = EnqueueNDRangeKernelNative(commandQueue, kernel, workDim, globalWorkOffset, globalWorkSize, localWorkSize, numEventsInWaitList, eventWaitList, eventOut);
            NoteEnqueued(commandQueue);
            return result;
        }

        [DllImport(OpenClLibrary, EntryPoint = "clGetKernelInfo")]
        public static extern int GetKernelInfo(
            IntPtr kernel,
            uint paramName,
            UIntPtr paramValueSize,
            IntPtr paramValue,
            out UIntPtr paramValueSizeRet);

        [DllImport(OpenClLibrary, EntryPoint = "clGetKernelWorkGroupInfo")]
        public static extern int GetKernelWorkGroupInfo(
            IntPtr kernel,
            IntPtr device,
            uint paramName,
            UIntPtr paramValueSize,
            IntPtr paramValue,
            out UIntPtr paramValueSizeRet);

        #endregion

        #region Helper Methods

        /// <summary>
        /// Prints diagnostic information about OpenCL DLL search paths.
        /// Call this to debug DLL loading issues.
        /// </summary>
        public static void PrintDllSearchDiagnostics()
        {
            Console.WriteLine("[OpenCL DLL Diagnostics] Searching for OpenCL.dll...");

            // Check common Windows locations for OpenCL.dll
            var searchPaths = new[]
            {
                System.IO.Path.Combine(Environment.SystemDirectory, "OpenCL.dll"),  // C:\Windows\System32\OpenCL.dll
                System.IO.Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Windows), "SysWOW64", "OpenCL.dll"),  // C:\Windows\SysWOW64\OpenCL.dll
                System.IO.Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "OpenCL.dll"),  // Application directory
            };

            foreach (var path in searchPaths)
            {
                bool exists = System.IO.File.Exists(path);
                Console.WriteLine($"[OpenCL DLL Diagnostics] {path} - {(exists ? "FOUND" : "not found")}");
            }

            // Check PATH environment variable
            var pathEnv = Environment.GetEnvironmentVariable("PATH") ?? "";
            Console.WriteLine("[OpenCL DLL Diagnostics] Checking PATH directories...");

            var pathDirs = pathEnv.Split(';');
            bool foundInPath = false;
            foreach (var dir in pathDirs)
            {
                if (string.IsNullOrWhiteSpace(dir)) continue;
                try
                {
                    var openClPath = System.IO.Path.Combine(dir.Trim(), "OpenCL.dll");
                    if (System.IO.File.Exists(openClPath))
                    {
                        Console.WriteLine($"[OpenCL DLL Diagnostics] Found in PATH: {openClPath}");
                        foundInPath = true;
                    }
                }
                catch
                {
                    // Skip invalid paths
                }
            }

            if (!foundInPath)
            {
                Console.WriteLine("[OpenCL DLL Diagnostics] OpenCL.dll NOT found in any PATH directory");
            }

            Console.WriteLine("[OpenCL DLL Diagnostics] If OpenCL.dll is missing, install GPU drivers:");
            Console.WriteLine("[OpenCL DLL Diagnostics]   - NVIDIA: Install GeForce or CUDA drivers");
            Console.WriteLine("[OpenCL DLL Diagnostics]   - AMD: Install Adrenalin drivers");
            Console.WriteLine("[OpenCL DLL Diagnostics]   - Intel: Install Intel Graphics drivers or OpenCL Runtime");
        }

        /// <summary>
        /// Gets a string device info value.
        /// </summary>
        public static string GetDeviceInfoString(IntPtr device, uint paramName)
        {
            // First get the size
            int err = GetDeviceInfo(device, paramName, UIntPtr.Zero, IntPtr.Zero, out UIntPtr size);
            if (err != CL_SUCCESS || size == UIntPtr.Zero)
                return string.Empty;

            // Allocate and get the value
            IntPtr buffer = Marshal.AllocHGlobal((int)size);
            try
            {
                err = GetDeviceInfo(device, paramName, size, buffer, out _);
                if (err != CL_SUCCESS)
                    return string.Empty;

                return Marshal.PtrToStringAnsi(buffer) ?? string.Empty;
            }
            finally
            {
                Marshal.FreeHGlobal(buffer);
            }
        }

        /// <summary>
        /// Gets a ulong device info value.
        /// </summary>
        public static ulong GetDeviceInfoULong(IntPtr device, uint paramName)
        {
            IntPtr buffer = Marshal.AllocHGlobal(8);
            try
            {
                int err = GetDeviceInfo(device, paramName, (UIntPtr)8, buffer, out _);
                if (err != CL_SUCCESS)
                    return 0;

                return (ulong)Marshal.ReadInt64(buffer);
            }
            finally
            {
                Marshal.FreeHGlobal(buffer);
            }
        }

        /// <summary>
        /// Gets a uint device info value.
        /// </summary>
        public static uint GetDeviceInfoUInt(IntPtr device, uint paramName)
        {
            IntPtr buffer = Marshal.AllocHGlobal(4);
            try
            {
                int err = GetDeviceInfo(device, paramName, (UIntPtr)4, buffer, out _);
                if (err != CL_SUCCESS)
                    return 0;

                return (uint)Marshal.ReadInt32(buffer);
            }
            finally
            {
                Marshal.FreeHGlobal(buffer);
            }
        }

        /// <summary>
        /// Gets a size_t (UIntPtr) device info value.
        /// </summary>
        public static UIntPtr GetDeviceInfoSizeT(IntPtr device, uint paramName)
        {
            int ptrSize = IntPtr.Size;
            IntPtr buffer = Marshal.AllocHGlobal(ptrSize);
            try
            {
                int err = GetDeviceInfo(device, paramName, (UIntPtr)ptrSize, buffer, out _);
                if (err != CL_SUCCESS)
                    return UIntPtr.Zero;

                if (ptrSize == 8)
                    return (UIntPtr)(ulong)Marshal.ReadInt64(buffer);
                else
                    return (UIntPtr)(uint)Marshal.ReadInt32(buffer);
            }
            finally
            {
                Marshal.FreeHGlobal(buffer);
            }
        }

        /// <summary>
        /// Gets an array of size_t device info values (e.g., max work item sizes).
        /// </summary>
        public static UIntPtr[] GetDeviceInfoSizeTArray(IntPtr device, uint paramName, int count)
        {
            int ptrSize = IntPtr.Size;
            int bufferSize = ptrSize * count;
            IntPtr buffer = Marshal.AllocHGlobal(bufferSize);
            try
            {
                int err = GetDeviceInfo(device, paramName, (UIntPtr)bufferSize, buffer, out _);
                if (err != CL_SUCCESS)
                    return new UIntPtr[count];

                var result = new UIntPtr[count];
                for (int i = 0; i < count; i++)
                {
                    if (ptrSize == 8)
                        result[i] = (UIntPtr)(ulong)Marshal.ReadInt64(buffer, i * ptrSize);
                    else
                        result[i] = (UIntPtr)(uint)Marshal.ReadInt32(buffer, i * ptrSize);
                }
                return result;
            }
            finally
            {
                Marshal.FreeHGlobal(buffer);
            }
        }

        /// <summary>
        /// Gets a size_t kernel work group info value.
        /// </summary>
        /// <summary>
        /// The argument count the kernel declares, or -1 when the device will not report it.
        /// </summary>
        /// <remarks>
        /// Used to catch a launch whose staged arguments disagree with the kernel's signature, which
        /// otherwise runs with whatever the previous launch left in the unset slots.
        /// </remarks>
        public static int GetKernelNumArgs(IntPtr kernel)
        {
            if (kernel == IntPtr.Zero) return -1;

            IntPtr buffer = Marshal.AllocHGlobal(sizeof(uint));
            try
            {
                int err = GetKernelInfo(kernel, CL_KERNEL_NUM_ARGS, (UIntPtr)sizeof(uint), buffer, out _);
                if (err != CL_SUCCESS) return -1;
                return Marshal.ReadInt32(buffer);
            }
            catch (EntryPointNotFoundException)
            {
                return -1;
            }
            finally
            {
                Marshal.FreeHGlobal(buffer);
            }
        }

        /// <summary>A cl_ulong clGetKernelWorkGroupInfo value, or zero when the driver does not report it.</summary>
        public static ulong GetKernelWorkGroupInfoULong(IntPtr kernel, IntPtr device, uint paramName)
        {
            IntPtr buffer = Marshal.AllocHGlobal(8);
            try
            {
                return GetKernelWorkGroupInfo(kernel, device, paramName, (UIntPtr)8, buffer, out _) == CL_SUCCESS
                    ? (ulong)Marshal.ReadInt64(buffer)
                    : 0;
            }
            finally
            {
                Marshal.FreeHGlobal(buffer);
            }
        }

        public static UIntPtr GetKernelWorkGroupInfoSizeT(IntPtr kernel, IntPtr device, uint paramName)
        {
            int ptrSize = IntPtr.Size;
            IntPtr buffer = Marshal.AllocHGlobal(ptrSize);
            try
            {
                int err = GetKernelWorkGroupInfo(kernel, device, paramName, (UIntPtr)ptrSize, buffer, out _);
                if (err != CL_SUCCESS)
                    return UIntPtr.Zero;

                if (ptrSize == 8)
                    return (UIntPtr)(ulong)Marshal.ReadInt64(buffer);
                else
                    return (UIntPtr)(uint)Marshal.ReadInt32(buffer);
            }
            finally
            {
                Marshal.FreeHGlobal(buffer);
            }
        }

        public static bool TryGetProgramBuildInfoUInt(
            IntPtr program,
            IntPtr device,
            uint paramName,
            out uint value)
        {
            value = 0;
            IntPtr buffer = Marshal.AllocHGlobal(sizeof(uint));
            try
            {
                int err = GetProgramBuildInfo(
                    program,
                    device,
                    paramName,
                    (UIntPtr)sizeof(uint),
                    buffer,
                    out UIntPtr returnedSize);
                if (err != CL_SUCCESS || (ulong)returnedSize < sizeof(uint))
                    return false;
                value = unchecked((uint)Marshal.ReadInt32(buffer));
                return true;
            }
            finally
            {
                Marshal.FreeHGlobal(buffer);
            }
        }

        /// <summary>
        /// Gets the build log for a program.
        /// </summary>
        public static string GetBuildLog(IntPtr program, IntPtr device)
        {
            // First get the size
            int err = GetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, UIntPtr.Zero, IntPtr.Zero, out UIntPtr size);
            if (err != CL_SUCCESS || size == UIntPtr.Zero)
                return string.Empty;

            // Allocate and get the log
            IntPtr buffer = Marshal.AllocHGlobal((int)size);
            try
            {
                err = GetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, size, buffer, out _);
                if (err != CL_SUCCESS)
                    return string.Empty;

                return Marshal.PtrToStringAnsi(buffer) ?? string.Empty;
            }
            finally
            {
                Marshal.FreeHGlobal(buffer);
            }
        }

        /// <summary>
        /// Checks if OpenCL is available on this system (any platform / any device type).
        /// Note: returning true here does not mean a real GPU is present — many CPU-only
        /// systems ship with an OpenCL ICD that exposes CPU devices. Use
        /// <see cref="IsGpuAvailable"/> when you only want to trigger GPU code paths
        /// (kernel compilation, backend init) on machines with real GPU hardware.
        /// </summary>
        public static bool IsAvailable
        {
            get
            {
                try
                {
                    int err = GetPlatformIDs(0, null, out uint numPlatforms);
                    bool available = err == CL_SUCCESS && numPlatforms > 0;
                    Trace.WriteLine($"[OpenCL Diagnostics] GetPlatformIDs returned error code: {err}, platforms found: {numPlatforms}, available: {available}");
                    return available;
                }
                catch (DllNotFoundException ex)
                {
                    Trace.WriteLine($"[OpenCL Diagnostics] DllNotFoundException: {ex.Message}");
                    PrintDllSearchDiagnostics();
                    return false;
                }
                catch (Exception ex)
                {
                    Trace.WriteLine($"[OpenCL Diagnostics] Exception during OpenCL availability check: {ex.GetType().Name}: {ex.Message}");
                    return false;
                }
            }
        }

        /// <summary>
        /// Whether a CPU OpenCL device (e.g. POCL, the Intel/AMD CPU runtimes) may stand in
        /// for a GPU when no GPU device is present. Controlled by
        /// <c>AIDOTNET_OPENCL_ALLOW_CPU=1</c>; default <see langword="false"/>, so production
        /// never binds the OpenCL backend to a CPU runtime (which would compile the whole
        /// kernel cache against the CPU for no benefit). Enabled only in GPU-less CI so the
        /// DirectGpu kernels actually EXECUTE on a CPU OpenCL device and CPU-vs-GPU parity can
        /// gate releases — see the <c>gpu-parity-pocl</c> lane in <c>build.yml</c>. GPU is
        /// still preferred everywhere; a CPU device is used only as a fallback when the GPU
        /// scan finds nothing, so real-GPU machines are unaffected whether or not the flag is set.
        /// </summary>
        internal static bool AllowCpuOpenClDevice =>
            AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.OpenClAllowCpuDevice;

        /// <summary>
        /// Checks if a real GPU device is exposed by any OpenCL platform on this system.
        /// Returns false on CPU-only machines that happen to have an OpenCL ICD installed
        /// (Intel CPU runtime, AMD APP CPU runtime, POCL), preventing the OpenCL backend
        /// from compiling its ~591-kernel cache on hardware that has no use for it — UNLESS
        /// <c>AIDOTNET_OPENCL_ALLOW_CPU=1</c> is set (see <see cref="AllowCpuOpenClDevice"/>),
        /// in which case a CPU OpenCL device is accepted as a fallback so GPU kernels can be
        /// parity-checked on a CPU OpenCL runtime in CI.
        /// Honors <c>AIDOTNET_DISABLE_OPENCL=1</c> as a manual opt-out for users who want
        /// to force the CPU path even on machines with a GPU.
        /// </summary>
        public static bool IsGpuAvailable
        {
            get
            {
                if (AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.DisableOpenCl)
                {
                    Trace.WriteLine("[OpenCL Diagnostics] AIDOTNET_DISABLE_OPENCL=1 — skipping GPU probe.");
                    return false;
                }
                if (!IsAvailable) return false;
                try
                {
                    int err = GetPlatformIDs(0, null, out uint numPlatforms);
                    if (err != CL_SUCCESS || numPlatforms == 0) return false;

                    var platforms = new IntPtr[numPlatforms];
                    err = GetPlatformIDs(numPlatforms, platforms, out _);
                    if (err != CL_SUCCESS) return false;

                    for (uint p = 0; p < numPlatforms; p++)
                    {
                        // GetDeviceIDs returns CL_DEVICE_NOT_FOUND (-1) when the platform
                        // has no devices of the requested type; that is not an error here
                        // — it just means this platform has no GPU. Continue scanning.
                        int devErr = GetDeviceIDs(platforms[p], CL_DEVICE_TYPE_GPU, 0, null, out uint numDevices);
                        if (devErr == CL_SUCCESS && numDevices > 0)
                        {
                            Trace.WriteLine($"[OpenCL Diagnostics] Found {numDevices} GPU device(s) on platform {p}.");
                            return true;
                        }
                    }
                    // Opt-in CI/software fallback: no GPU was found, but AIDOTNET_OPENCL_ALLOW_CPU=1
                    // lets a CPU OpenCL device (POCL) stand in so the GPU kernels can execute and be
                    // parity-checked on GPU-less CI. Never reached in production (flag unset).
                    if (AllowCpuOpenClDevice)
                    {
                        for (uint p = 0; p < numPlatforms; p++)
                        {
                            int cpuErr = GetDeviceIDs(platforms[p], CL_DEVICE_TYPE_CPU, 0, null, out uint numCpu);
                            if (cpuErr == CL_SUCCESS && numCpu > 0)
                            {
                                Trace.WriteLine($"[OpenCL Diagnostics] AIDOTNET_OPENCL_ALLOW_CPU=1 — accepting {numCpu} CPU OpenCL device(s) on platform {p} (no GPU present).");
                                return true;
                            }
                        }
                    }
                    Trace.WriteLine("[OpenCL Diagnostics] No GPU devices found across any OpenCL platform.");
                    return false;
                }
                catch (Exception ex)
                {
                    Trace.WriteLine($"[OpenCL Diagnostics] Exception during GPU probe: {ex.GetType().Name}: {ex.Message}");
                    return false;
                }
            }
        }

        /// <summary>
        /// Gets a ulong profiling info value from an event.
        /// Timestamps are in nanoseconds.
        /// </summary>
        public static ulong GetEventProfilingInfoULong(IntPtr eventHandle, uint paramName)
        {
            IntPtr buffer = Marshal.AllocHGlobal(8);
            try
            {
                int err = GetEventProfilingInfo(eventHandle, paramName, (UIntPtr)8, buffer, out _);
                if (err != CL_SUCCESS)
                    return 0;

                return (ulong)Marshal.ReadInt64(buffer);
            }
            finally
            {
                Marshal.FreeHGlobal(buffer);
            }
        }

        #endregion
    }
}
