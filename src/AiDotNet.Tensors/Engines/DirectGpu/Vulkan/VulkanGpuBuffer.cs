// Copyright (c) CrowdTrainer LLC. All rights reserved.
// IGpuBuffer wrapper for Vulkan storage and staging buffer pairs.

using AiDotNet.Tensors.Helpers;
using System;
using AiDotNet.Tensors.Engines.DevicePrimitives;

namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

/// <summary>
/// Wraps a Vulkan device-local storage buffer and host-visible staging buffer
/// as an <see cref="IGpuBuffer"/> for use with <see cref="IDirectGpuBackend"/> operations.
/// </summary>
public sealed class VulkanGpuBuffer : IGpuBuffer, IModelGpuBuffer, IPoolableGpuBuffer, IGpuBufferViewSource, IRetypableGpuBuffer,
    IElementTypedByteBuffer
{
    internal readonly VulkanBuffer Storage;
    internal readonly VulkanBuffer Staging;
    private int _disposed;
    private readonly VulkanGpuBuffer? _viewParent;
    IGpuBuffer? IGpuBufferViewSource.ViewParent => _viewParent;
    private VulkanBackend? _batchUploadOwner;
    // What GpuMemoryStats counts for the device-local storage buffer (the staging buffer is host-visible memory).
    private DeviceMemoryHold _memory;
    void IModelGpuBuffer.AttachModelCharge(ModelGpuMemory.Charge charge) => _memory.AttachModelCharge(charge);

    /// <summary>The device's memory counters. Every Vulkan backend shares one device (VulkanDevice.Instance).</summary>
    internal static readonly DeviceMemoryAccount Account = DeviceMemoryAccount.For("vulkan", 0);

    // Creating and destroying a storage + staging pair costs about 0.7 ms for a small buffer and several
    // milliseconds for a large one, many times the ~80 microseconds a dispatch takes, so a released buffer is kept
    // for the next allocation of the same size (as the CUDA, HIP and OpenCL backends do). Only an exact size match is
    // reused: a Vulkan buffer's logical size is its allocation size everywhere a transfer or a kernel reads it.
    // Every dispatch is submitted and waited for, so a released buffer has no work in flight.
    // As many per size as OpenCL keeps per bucket: a loop that never disposes its results gets them all back at once,
    // when a collection finalizes them. The memory budget below is the real bound.
    private const int MaxPooledBuffersPerBucket = 4096;
    private const int PooledMemoryDivisor = 4;
    private const long MinimumReclaimCharge = 128 * 1024;

    /// <summary>Released buffers kept for reuse. AIDOTNET_VULKAN_BUFFER_POOL=0 disables pooling.</summary>
    internal static readonly GpuBufferPool<VulkanGpuBuffer> Pool =
        new GpuBufferPool<VulkanGpuBuffer>(MaxPooledBuffersPerBucket, int.MaxValue, exactSizes: true);

    internal static bool PoolingEnabled { get; set; } =
        AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.VulkanBufferPooling;

    private static int s_poolBudgetSet;
    private static long s_driverAllocations;

    // What Create charged DeviceMemoryReclaim for this buffer; zero for a view.
    private long _reclaimCharge;
    // The DeviceMemoryReclaim epoch that charge is counted in: a collection reset since then already dropped it.
    private long _reclaimEpoch = -1;

    /// <summary>Buffers created through the driver (pool misses) since the process started.</summary>
    internal static long DriverAllocations => System.Threading.Interlocked.Read(ref s_driverAllocations);

    /// <inheritdoc/>
    int IPoolableGpuBuffer.Capacity => WordCount;

    /// <inheritdoc/>
    /// <remarks>
    /// Nothing to do: a parked object only carries its allocation, and <see cref="Create"/> hands that allocation
    /// out under a new object (see there).
    /// </remarks>
    void IPoolableGpuBuffer.MarkRented(int size)
    {
        // A recycled allocation is a float buffer again until its new owner says otherwise.
        Volatile.Write(ref _elementType, (int)GpuElementType.Float32);
        Volatile.Write(ref _declaredCount, -1);
    }

    /// <inheritdoc/>
    void IPoolableGpuBuffer.Release()
    {
        // Already released: the memory was freed and the hold settled once.
        if (Storage.Handle == IntPtr.Zero && Staging.Handle == IntPtr.Zero) return;
        // Released is final, as OpenCL's pool state, WebGPU's id and Metal's handle make it. A live buffer released by
        // its owner (a compiled plan handing its private gradients back for inference) used to stay undisposed, so the
        // Dispose that followed parked the destroyed storage in the pool, and the next allocation of its size got a
        // null VkBuffer: "Staging buffer handle is invalid after allocation", or a result whose download failed.
        if (System.Threading.Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            GC.SuppressFinalize(this);
            long charge = System.Threading.Interlocked.Exchange(ref _reclaimCharge, 0);
            if (charge > 0) DeviceMemoryReclaim.OnDeviceRelease(charge, _reclaimEpoch);
        }
        _memory.OnFreed();
        Storage.Dispose();
        Staging.Dispose();
    }

    // The pool may park at most a quarter of the device's memory (each parked buffer also holds a host-visible
    // staging buffer of the same size).
    private static void EnsurePoolBudget()
    {
        if (System.Threading.Interlocked.Exchange(ref s_poolBudgetSet, 1) != 0) return;
        long deviceBytes = VulkanDevice.Instance.TotalDeviceLocalMemoryBytes;
        if (deviceBytes > 0) Pool.MaxPooledElements = deviceBytes / PooledMemoryDivisor / sizeof(float);
    }

    /// <summary>Frees of Vulkan buffers collected without Dispose, run by the next allocation.</summary>
    internal static readonly DeviceFreeQueue PendingFrees = new();

    /// <summary>
    /// Releases <paramref name="lastBuffers"/>, then frees every queued and parked buffer. The order matters: a pooled
    /// buffer released after the drain is parked again and outlives the device. The backend calls this on dispose.
    /// </summary>
    internal static void ReleaseAndDrain(params IGpuBuffer?[] lastBuffers)
    {
        // Released now even inside an open DeferredScope: queued, they would be parked after the drain below.
        using (Gpu.GpuBufferReleaseDeferral.Suspend())
        {
            foreach (var buffer in lastBuffers) buffer?.Dispose();
        }
        PendingFrees.Drain();
        Pool.DrainAll();
    }

    /// <inheritdoc/>
    private int _elementType = (int)GpuElementType.Float32;
    public GpuElementType ElementType => (GpuElementType)Volatile.Read(ref _elementType);
    void IRetypableGpuBuffer.SetElementType(GpuElementType type) => Volatile.Write(ref _elementType, (int)type);
    /// <summary>
    /// The element count: 4-byte words, or the elements the allocation was declared to hold (a
    /// <see cref="GpuElementType.Float64"/> buffer of n doubles is 2n words and reports n).
    /// </summary>
    public int Size
    {
        get
        {
            int declared = Volatile.Read(ref _declaredCount);
            return declared >= 0 ? declared : WordCount;
        }
    }

    /// <summary>The 4-byte words the storage holds, whatever they are declared to be.</summary>
    internal int WordCount { get; }
    private int _declaredCount = -1;

    void IElementTypedByteBuffer.DeclareElements(GpuElementType type, int count)
    {
        if (count < 0 || (long)count * GpuElementTypes.SizeInBytes(type) > SizeInBytes)
            throw new ArgumentOutOfRangeException(nameof(count), $"{count} {type} elements do not fit in {SizeInBytes} bytes.");
        Volatile.Write(ref _elementType, (int)type);
        Volatile.Write(ref _declaredCount, count);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Returns the actual byte size of the underlying Vulkan buffer.
    /// For standard float buffers, this is Size * 4.
    /// For FP16 buffers created via ConvertToFp16, the element count remains
    /// the same but each element is 2 bytes instead of 4; callers should
    /// account for this at a higher level.
    /// </remarks>
    public long SizeInBytes => (long)WordCount * sizeof(float);

    /// <inheritdoc/>
    public IntPtr Handle => Storage.Handle;

    /// <summary>
    /// Whether this wrapper, or the buffer it is a view of, was disposed. A disposed buffer's storage is parked in the
    /// pool (its handle stays valid and goes to the next allocation of its size), so the handle alone cannot tell.
    /// </summary>
    internal bool IsDisposed =>
        System.Threading.Volatile.Read(ref _disposed) != 0 || (_viewParent is { } parent && parent.IsDisposed);

    internal VulkanGpuBuffer(VulkanBuffer storage, VulkanBuffer staging, int size)
    {
        Storage = storage ?? throw new ArgumentNullException(nameof(storage));
        Staging = staging ?? throw new ArgumentNullException(nameof(staging));
        if (size <= 0)
            throw new ArgumentOutOfRangeException(nameof(size), "Element count must be positive.");
        WordCount = size;
    }

    /// <summary>A view wrapper: holds <paramref name="parent"/> so its finalizer cannot free memory the view still uses.</summary>
    internal VulkanGpuBuffer(VulkanBuffer storage, VulkanBuffer staging, int size, VulkanGpuBuffer parent)
        : this(storage, staging, size)
    {
        _viewParent = parent;
    }

    /// <summary>
    /// Creates a new VulkanGpuBuffer with the given element count.
    /// </summary>
    internal static VulkanGpuBuffer Create(int size)
        => Create(size, owner: null);

    internal static VulkanGpuBuffer Create(int size, IDirectGpuBackend? owner)
    {
        if (size <= 0)
            throw new ArgumentOutOfRangeException(nameof(size), "Element count must be positive.");
        // Run the frees queued by collected buffers; on out-of-memory collect unreachable buffers, run their frees and
        // retry once (see DeviceMemoryReclaim).
        if (!PendingFrees.IsEmpty) PendingFrees.Drain();
        // Counted like the OpenCL and HIP allocators count theirs, pool hits included: a result nobody disposed comes
        // back only when the GC finalizes it, and a GPU loop allocates too little managed memory to collect often.
        // A small buffer is charged MinimumReclaimCharge: a driver allocation costs Vulkan about 0.7 ms however small it
        // is, so small results have to come back from the collector by count; charged by their bytes alone, sixteen
        // thousand 16 KB results would be created before the first collection returned any.
        long charge = Math.Max((long)size * sizeof(float), MinimumReclaimCharge);
        long reclaimEpoch = DeviceMemoryReclaim.OnDeviceAllocation(charge);
        var buffer = Rent(size, owner);
        // Its owner's Dispose credits the charge back (see Dispose); a view never carries one.
        buffer._reclaimCharge = charge;
        buffer._reclaimEpoch = reclaimEpoch;
        return buffer;
    }

    private static VulkanGpuBuffer Rent(int size, IDirectGpuBackend? owner)
    {
        // A rented allocation goes out under a NEW object, never the parked one. A parked object that sat in the pool
        // through a collection has been promoted, and a result dropped while holding a promoted object is not
        // finalized by the young collections that return results to the pool: it came back only at the next older
        // collection, and the pool ran empty in between (measured: every other 2,000-call stretch of an engine loop
        // paid a driver allocation per call). A new object is young, so the next young collection returns it.
        if (PoolingEnabled && Pool.TryRentForBackend(size, owner, out var pooled) &&
            pooled is not null)
            return FromParked(pooled, size);
        if (PoolingEnabled && DeviceMemoryReclaim.CollectOnPoolMiss())
        {
            PendingFrees.Drain();
            if (Pool.TryRentForBackend(size, owner, out pooled) && pooled is not null)
                return FromParked(pooled, size);
        }
        System.Threading.Interlocked.Increment(ref s_driverAllocations);
        // Out of memory: the parked buffers are the first thing to give back.
        return DeviceMemoryReclaim.AllocateWithRetry(() => CreateCore(size), ex => ex is GpuOutOfMemoryException,
            () =>
            {
                // Buffers whose release is waiting on an unfinished submission are memory this allocation can use.
                VulkanDevice.Instance.WaitForPendingSubmissions();
                PendingFrees.Drain();
                Pool.DrainAll();
            });
    }

    // A rented allocation under its new object, which takes over the parked object's reservation.
    private static VulkanGpuBuffer FromParked(VulkanGpuBuffer parked, int size)
    {
        var rented = new VulkanGpuBuffer(parked.Storage, parked.Staging, size);
        rented._memory = parked._memory.TransferToLease();
        rented._memory.OnRented();
        return rented;
    }

    private static VulkanGpuBuffer CreateCore(int size)
    {
        VulkanBuffer? storage = null;
        VulkanBuffer? staging = null;
        try
        {
            VulkanBuffer.LastAllocationResult = VulkanNativeBindings.VK_SUCCESS;
            // Past this process's GpuMemoryBudget: the out-of-device-memory error a refused allocation raises below. The
            // device's local memory is what a fraction budget is of.
            if (Account.DeviceTotalBytes == 0) Account.DeviceTotalBytes = VulkanDevice.Instance.TotalDeviceLocalMemoryBytes;
            Account.Admit((long)size * sizeof(float), null,
                message => new GpuOutOfMemoryException(message, VulkanNativeBindings.VK_ERROR_OUT_OF_DEVICE_MEMORY));
            storage = VulkanBuffer.CreateStorageBuffer(size);
            staging = storage is null ? null : VulkanBuffer.CreateStagingBuffer(size);
            if (storage is null || staging is null)
            {
                DeviceMemoryAccount.SettleAdmission();   // admitted, not created
                int vk = VulkanBuffer.LastAllocationResult;
                if (vk == VulkanNativeBindings.VK_ERROR_OUT_OF_DEVICE_MEMORY || vk == VulkanNativeBindings.VK_ERROR_OUT_OF_HOST_MEMORY)
                    throw new GpuOutOfMemoryException($"Failed to allocate Vulkan GPU buffer: {vk}", vk);
                throw new InvalidOperationException("Failed to allocate Vulkan GPU buffer.");
            }

            var created = new VulkanGpuBuffer(storage, staging, size);
            created._memory.OnAllocated(Account, (long)size * sizeof(float));
            return created;
        }
        catch
        {
            storage?.Dispose();
            staging?.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Creates a new VulkanGpuBuffer and uploads initial data.
    /// </summary>
    /// <remarks>
    /// The upload is performed synchronously via a staging buffer copy.
    /// For large data sets, consider pre-allocating and uploading in batches.
    /// If upload fails or the staging buffer is not writable, the buffer is
    /// disposed to prevent resource leaks and an exception is thrown.
    /// </remarks>
    internal static VulkanGpuBuffer Create([ReadOnlyOperand] float[] data, VulkanBufferTransfer transfer)
        => Create(data, transfer, owner: null);

    internal static VulkanGpuBuffer Create([ReadOnlyOperand] float[] data, VulkanBufferTransfer transfer, IDirectGpuBackend? owner)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        return Create((ReadOnlySpan<float>)data, transfer, owner);
    }

    /// <summary>A buffer holding <paramref name="data"/>, written straight into its staging memory (no host copy).</summary>
    internal static VulkanGpuBuffer Create(ReadOnlySpan<float> data, VulkanBufferTransfer transfer, IDirectGpuBackend? owner)
    {
        if (data.Length == 0) throw new ArgumentException("Data array must not be empty.", nameof(data));
        if (transfer is null) throw new ArgumentNullException(nameof(transfer));

        var buffer = Create(data.Length, owner);
        try
        {
            // WriteData returns silently if staging is not host-visible or disposed.
            // Since we just created the buffer, these conditions indicate a serious
            // allocation failure, so we verify the staging buffer is valid first.
            if (buffer.Staging.Handle == IntPtr.Zero)
                throw new InvalidOperationException("Staging buffer handle is invalid after allocation.");

            buffer.Staging.WriteData(data);
            transfer.CopyToDevice(buffer.Staging, buffer.Storage);
        }
        catch
        {
            buffer.Dispose();
            throw;
        }
        return buffer;
    }

    internal void HoldForBatchUpload(VulkanBackend owner) =>
        System.Threading.Volatile.Write(ref _batchUploadOwner, owner);

    /// <summary>True while this buffer's upload is recorded in an open batch and has not run yet.</summary>
    /// <remarks>A view reports its parent's pending upload: they share the allocation. Batch uploads only ever target a
    /// freshly allocated buffer (never a view), so the parent chain covers every alias.</remarks>
    internal bool HasPendingBatchUpload =>
        System.Threading.Volatile.Read(ref _batchUploadOwner) is not null || _viewParent?.HasPendingBatchUpload == true;

    internal void ClearBatchUploadHold() =>
        System.Threading.Interlocked.Exchange(ref _batchUploadOwner, null);

    internal static void CompleteDeferredBatchDispose(VulkanGpuBuffer buffer) =>
        ReleaseWhenIdle(buffer);

    /// <inheritdoc/>
    public void Dispose()
    {
        if (System.Threading.Interlocked.Exchange(ref _disposed, 1) != 0) return;
        GC.SuppressFinalize(this);
        // Disposed by its owner, not abandoned to the finalizer: no collection is needed to get it back (as OpenCL credits
        // its buffers). Without the credit a TensorScope's frees still counted toward a forced collection.
        long charge = System.Threading.Interlocked.Exchange(ref _reclaimCharge, 0);
        if (charge > 0) DeviceMemoryReclaim.OnDeviceRelease(charge, _reclaimEpoch);
        var batchOwner = System.Threading.Interlocked.Exchange(ref _batchUploadOwner, null);
        if (batchOwner is not null && batchOwner.TryDeferDisposedBatchUpload(this))
            return;
        // A DeferredScope replays its recorded uploads and kernels at Execute, so a buffer an op disposed while
        // recording is still read by the replay. Pooled now, the next allocation of its size took it while recording:
        // TensorMatMul(a, b) uploaded b, released it, uploaded a into the same buffer, and the replay computed a * a.
        // Hold the release to the scope's end, as CUDA and OpenCL do.
        if (Gpu.GpuBufferReleaseDeferral.IsActive && Gpu.GpuBufferReleaseDeferral.TryDefer(() => ReleaseWhenIdle(this)))
            return;
        ReleaseWhenIdle(this);
    }

    // A dispatch submitted without waiting may still read or write this buffer. Parking it now would let the next
    // allocation of its size take it, and upload into it, before that dispatch runs; destroying it now would pull
    // the memory from under the dispatch. So the release waits for the last submission that bound it (#1191).
    private static void ReleaseWhenIdle(VulkanGpuBuffer buffer)
    {
        long serial = buffer.Storage.LastSubmissionSerial;
        if (serial == 0)
        {
            ReleaseNow(buffer);
            return;
        }
        // A view frees nothing of its own: its parent's memory is counted when the parent is released.
        long bytes = buffer._viewParent is null ? buffer.SizeInBytes : 0;
        VulkanDevice.Instance.ReleaseAfterSubmission(serial, () => ReleaseNow(buffer), bytes);
    }

    private static void ReleaseNow(VulkanGpuBuffer buffer)
    {
        if (buffer._viewParent is not null)
        {
            buffer.Storage.Dispose();
            buffer.Staging.Dispose();
            return;
        }
        buffer._memory.OnReturned();
        if (PoolingEnabled)
        {
            EnsurePoolBudget();
            Pool.Return(buffer); // releases it when the pool is full
            return;
        }
        buffer._memory.OnFreed();
        buffer.Storage.Dispose();
        buffer.Staging.Dispose();
    }

    // An undisposed buffer (a result nothing references any more) frees its device memory through the queue.
    ~VulkanGpuBuffer()
    {
        if (System.Threading.Interlocked.Exchange(ref _disposed, 1) != 0) return;
        long charge = System.Threading.Interlocked.Exchange(ref _reclaimCharge, 0);
        DeviceMemoryReclaim.OnDeviceFinalized(charge, _reclaimEpoch);
        var storage = Storage;
        var staging = Staging;
        int size = WordCount;
        if (_viewParent is not null)
        {
            // Keep the view and its parent rooted until the last referencing submission completes.
            PendingFrees.Enqueue(() => ReleaseWhenIdle(this));
            return;
        }
        var memory = _memory.TransferToLease();
        // This object is gone; its allocation goes back to the pool under a new wrapper, on the next allocation's
        // thread.
        PendingFrees.Enqueue(() =>
        {
            var parked = new VulkanGpuBuffer(storage, staging, size) { _memory = memory };
            System.Threading.Volatile.Write(ref parked._disposed, 1);
            GC.SuppressFinalize(parked);
            ReleaseWhenIdle(parked);
        });
    }
}
