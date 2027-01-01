using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using System.Runtime.InteropServices;
using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// Represents a multi-dimensional array of numeric values used in machine learning and AI computations.
/// </summary>
/// <typeparam name="T">The numeric type of the tensor elements (e.g., float, double, int).</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> A tensor is a mathematical object that can represent data in multiple dimensions. 
/// Think of it as a container that can hold numbers in an organized way:
/// - A 1D tensor is like a list of numbers (a vector)
/// - A 2D tensor is like a table of numbers (a matrix)
/// - A 3D tensor is like a cube of numbers
/// - And so on for higher dimensions
/// 
/// Tensors are fundamental building blocks for many AI algorithms, especially in neural networks.
/// For example, in image processing, a color image can be represented as a 3D tensor:
/// - First dimension: height (rows of pixels)
/// - Second dimension: width (columns of pixels)
/// - Third dimension: color channels (red, green, blue)
/// </para>
/// </remarks>
public partial class Tensor<T> : TensorBase<T>, IEnumerable<T>, Engines.IScopedDeviceTensor, Engines.IScopedHostTensor
{
    void Engines.IScopedDeviceTensor.ReleaseFromScope(Engines.DirectGpuTensorEngine engine)
        => engine.ReleaseDeadDeviceStorage(this, afterQueuedWork: true);

    /// <summary>
    /// Returns this host result's array for reuse at once, as its <see cref="Engines.TensorScope"/> ended without keeping
    /// it, and leaves the tensor (and every view of its storage) throwing on any later access. Left untouched, and to
    /// the tracker, when anything else can still reach the array: raw access escaped it, another vector wraps it, or
    /// it is no longer this result's.
    /// </summary>
    void Engines.IScopedHostTensor.ReleaseHostFromScope()
    {
#if NET5_0_OR_GREATER
        if (IsDisposed || _pooledArray is not { } array) return;
        var vector = _data;
        if (vector.ResultOwner is not { } owner) return;
        var state = owner.State;
        if (state.Escaped || Volatile.Read(ref state.Wrappers) != 1 || !ReferenceEquals(state.TrackedArray, array)) return;

        _pooledArray = null;
        vector.ResultOwner = null;
        vector.ReleaseHostStorage(Engines.TensorScope.ReleasedHostResultMessage);
        RecycleReleasedArray(array, state);
#endif
    }

#if NET5_0_OR_GREATER
    // Hands a released result's array to the thread cache, or (no room there) marks it free with the tracker, so
    // either way the next rent of its size takes it without a collection.
    private static void RecycleReleasedArray(T[] array, Helpers.ResultBufferState state)
    {
        // A deferred GPU download registered against this array must not land in it after it is handed to a new owner.
        Helpers.HostSync.Forget(array);
        if (Helpers.ResultBufferTracker.Stress) Helpers.ResultBufferTracker.Poison(array);
        // Taken: the tracker entry stays (parked) so the next result over the array is tracked again.
        if (!Helpers.ThreadLocalTensorCache<T>.TryReturn(array, state)) Helpers.ResultBufferTracker.MarkFree(state);
    }
#endif
    /// <summary>
    /// Accumulated gradient from backward passes. Null until first backward, then
    /// lazily allocated and reused across training steps to avoid per-step allocation.
    /// </summary>
    internal Tensor<T>? Grad;

    /// <summary>
    /// Computation graph node — stores the backward function and input references.
    /// Set by DifferentiableOps.Record* when a tape is active. Backward traversal
    /// walks GradFn pointers for O(1) gradient lookup (PyTorch architecture).
    /// Null for leaf tensors (inputs, constants) or when no tape is active.
    /// </summary>
    internal Engines.Autodiff.GradNode<T>? GradFn;

    /// <summary>
    /// If this tensor was created from a pooled array, holds a reference to it for return.
    /// Null for non-pooled tensors.
    /// </summary>
    private T[]? _pooledArray;

    /// <summary>
    /// Gets the pooled array backing this tensor, or null if not pooled.
    /// </summary>
    internal T[]? PooledArray => _pooledArray;

    /// <summary>
    /// Detaches the pooled array reference so it can be safely returned to the pool.
    /// After calling this, the tensor still works but the array won't be returned again.
    /// </summary>
    internal void DetachPooledArray()
    {
        _pooledArray = null;
    }

    /// <summary>
    /// Returns this result's pooled array to the thread cache once <see cref="TensorBase{T}.Dispose"/> released its
    /// last storage reference, so <c>using var y = engine.Op(x)</c> in a loop reuses one array instead of allocating
    /// a fresh one per call (#1331). Before, the array came back only through <see cref="Helpers.ResultBufferTracker"/>
    /// after a collection cleared the result's owner.
    /// </summary>
    /// <remarks>
    /// Disposing proves only that no view of this tensor is left. The array is returned only when nothing else can
    /// still read it either:
    /// <list type="bullet">
    /// <item>it is a tracked result (large enough to qualify), so every zero-copy wrap of it went through
    /// <see cref="Helpers.ResultBufferTracker.Find(Array)"/> and is counted in <c>Wrappers</c>; smaller arrays carry no
    /// such record, and the gen-0 allocator already serves them within a fraction of a microsecond;</item>
    /// <item>no raw accessor escaped it (<c>Escaped</c>), and this result's vector is its only wrapper;</item>
    /// <item>no other tensor storage over the same vector is still live (a tensor built over an existing vector gets
    /// a storage of its own).</item>
    /// </list>
    /// Anything else is left to the tracker, exactly as before.
    /// </remarks>
    internal override void OnLastStorageReferenceReleased(TensorStorage<T> storage)
    {
#if NET5_0_OR_GREATER
        if (_pooledArray is not { } array) return;
        var vector = storage.GetVector();
        if (vector.ResultOwner is not { } owner) return;
        var state = owner.State;
        if (state.Escaped || Volatile.Read(ref state.Wrappers) != 1 || !ReferenceEquals(state.TrackedArray, array)) return;
        if (Volatile.Read(ref vector.LiveStorages) != 0) return;

        _pooledArray = null;
        vector.ResultOwner = null;
        RecycleReleasedArray(array, state);
#endif
    }
    /// <summary>
    /// Creates a new tensor with the specified dimensions, initialized with default values.
    /// </summary>
    /// <param name="dimensions">An array specifying the size of each dimension.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This constructor creates an empty tensor with the shape you specify.
    /// All elements will be initialized to their default values (usually 0).
    /// 
    /// For example:
    /// - new Tensor&lt;float&gt;([5]) creates a vector with 5 zeros
    /// - new Tensor&lt;float&gt;([2, 3]) creates a 2ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â3 matrix of zeros
    /// </para>
    /// </remarks>
    public Tensor(int[] dimensions) : base(dimensions)
    {
    }

    private Tensor(int[] dimensions, Action<TensorBase<T>>? initializer, bool deferred)
        : base(dimensions, initializer, deferred)
    {
    }

    /// <summary>
    /// Creates a tensor that knows its shape but has not allocated storage. The buffer is created,
    /// and <paramref name="initializer"/> applied, the first time the tensor's values are touched.
    /// </summary>
    /// <param name="dimensions">Logical shape. <c>Length</c>, <c>Rank</c> and <c>Shape</c> are exact immediately.</param>
    /// <param name="initializer">
    /// Fill applied once, when storage is first created — a weight's He/Xavier fill, for example.
    /// Null leaves the buffer zeroed. Deferring the fill as well as the allocation is the point:
    /// running it eagerly would touch the buffer and allocate anyway.
    /// </param>
    /// <remarks>
    /// <para><b>For Beginners:</b> this is a tensor that costs nothing until you use it. You can
    /// ask how big it is, what shape it is, and how many values it holds, and none of that
    /// allocates any memory. The memory appears the moment you read or write an actual value.</para>
    /// <para>
    /// Useful when you need a model's size before you need its weights: counting parameters,
    /// sizing a checkpoint, or planning a memory budget. Because the count comes from the same
    /// construction that later allocates, it cannot disagree with what you eventually get.
    /// </para>
    /// </remarks>
    /// <summary>A shape-only probe value for an op's side output under a probe trace; reading it aborts the probe.</summary>
    internal static Tensor<T> CreateProbeStandIn(int[] dimensions)
    {
        var t = new Tensor<T>(dimensions, null, deferred: true);
        t.MarkProbeStandIn();
        return t;
    }

    public static Tensor<T> CreateDeferred(int[] dimensions, Action<Tensor<T>>? initializer = null)
    {
        Action<TensorBase<T>>? adapted =
            initializer is null ? null : t => initializer((Tensor<T>)t);
        return new Tensor<T>(dimensions, adapted, deferred: true);
    }

    /// <summary>
    /// Creates a new tensor with the specified dimensions and pre-populated data.
    /// </summary>
    /// <param name="dimensions">An array specifying the size of each dimension.</param>
    /// <param name="data">A vector containing the data to populate the tensor with.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This constructor creates a tensor with a specific shape and fills it with
    /// the values you provide in the data parameter.
    /// 
    /// The data is stored in "row-major order," which means we fill the tensor one row at a time.
    /// For a 2ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â3 matrix, the data would be arranged as:
    /// [row1-col1, row1-col2, row1-col3, row2-col1, row2-col2, row2-col3]
    /// 
    /// The length of your data must match the total number of elements needed for the tensor's shape.
    /// </para>
    /// </remarks>
    public Tensor(int[] dimensions, Vector<T> data) : base(data, dimensions)
    {
    }

    /// <summary>
    /// Creates a new tensor with the specified dimensions that uses <paramref name="data"/> as its storage.
    /// </summary>
    /// <param name="data">The array the tensor uses, in row-major order. It is not copied.</param>
    /// <param name="dimensions">An array specifying the size of each dimension.</param>
    /// <remarks>
    /// <para><b>Writes to the array:</b> the tensor and the array share their contents. After changing the array
    /// directly (not through this tensor's operations), call <see cref="TensorBase{T}.MarkModified"/>; until then an
    /// operation can use the old values. Pass a copy of the array to keep the two apart.</para>
    /// </remarks>
    public Tensor(T[] data, int[] dimensions) : base(data, dimensions)
    {
    }

    /// <summary>
    /// Creates a GPU-resident tensor with zero CPU allocation.
    /// </summary>
    internal static Tensor<T> CreateGpuResident(int[] shape, TensorDevice device = TensorDevice.CUDA)
        => new Tensor<T>(shape, device);

    private Tensor(int[] shape, TensorDevice gpuDevice) : base(shape, gpuDevice) { }

    /// <summary>
    /// Creates a host tensor whose backing array is not allocated until something reads or writes it on the host.
    /// A GPU training trace records its node outputs this way: the compiled plan binds them to device buffers, so
    /// most of them never need a host copy at all.
    /// </summary>
    internal static Tensor<T> CreateHostDeferred(int[] shape) => new Tensor<T>(shape, TensorDevice.CPU);

    /// <summary>
    /// Private constructor for zero-copy tensor creation from a Vector.
    /// </summary>
    private Tensor(Vector<T> data, int[] dimensions) : base(data, dimensions)
    {
    }

    /// <summary>
    /// Internal constructor for creating a VIEW into existing data with custom strides.
    /// No data is copied — the view shares the same underlying memory.
    /// This enables O(1) Transpose, Reshape, and Slice operations.
    /// </summary>
    internal Tensor(Vector<T> data, int[] shape, int[] strides, int storageOffset)
        : base(data, shape, strides, storageOffset, isView: true)
    {
    }

    /// <summary>View constructor that shares the parent tensor's TensorStorage.</summary>
    internal Tensor(Vector<T> data, int[] shape, int[] strides, int storageOffset, TensorStorage<T> parentStorage)
        : base(data, shape, strides, storageOffset, isView: true, parentStorage)
    {
    }

    /// <summary>
    /// Storage-sharing constructor with explicit <paramref name="isView"/> control. Used by the
    /// copy-on-write <see cref="CloneShared"/> (issue #624) with <c>isView: false</c> — a logical
    /// full clone that shares the source's <see cref="TensorStorage{T}"/> until the first write.
    /// </summary>
    internal Tensor(Vector<T> data, int[] shape, int[] strides, int storageOffset, TensorStorage<T> parentStorage, bool isView)
        : base(data, shape, strides, storageOffset, isView, parentStorage)
    {
    }

    /// <summary>
    /// Creates a storage-sharing view and carries any authoritative GPU buffer
    /// through as a non-owning alias. Owned buffer lifetime lives on TensorStorage,
    /// whose refcount already spans every view.
    /// </summary>
    private Tensor<T> CreateStorageView(int[] shape, int[] strides, int storageOffset)
    {
        // A view of a probe value (a shape-only tensor a probe trace recorded) has no storage to share: it is another
        // shape-only tensor with the view's layout, recorded like any other op.
        if (IsStorageDeferred && Engines.Compilation.GraphMode.IsProbe && (LazySource is not null || IsProbeView))
        {
            var probeView = new Tensor<T>(shape, null, deferred: true);
            probeView.SetProbeViewLayout(strides, storageOffset);
            return probeView;
        }

        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        // A normal tensor takes the allocation-free direct path. COW tensors coordinate the
        // vector/storage snapshot and family registration under the detach lock; otherwise a
        // concurrent writer could swap storage between evaluation of the two constructor args.
        Tensor<T> view;
        if (Lifetime != WeightLifetime.Streaming)
        {
            view = HasCowAliasFamily
                ? CreateViewInCowAliasFamily(
                    () => new Tensor<T>(_data, shape, strides, storageOffset, _storage))
                : new Tensor<T>(_data, shape, strides, storageOffset, _storage);
        }
        else
        {
            // A streaming weight's storage is marked in use until the view holds it, so owner shedding skips it, and
            // the view is built under the weight's transition gate (BuildViewOfResidentStorage), so a drop a release
            // already claimed cannot empty the storage between the residency check and the view's reference to it.
            // One whose storage was dropped (paged out, or left on the device by MaterializeForForward) pages back in
            // first: the view shares the storage and is no streaming weight itself, so it could not.
            long ownerUse = WeightRegistry.BeginOwnerUse(this);
            bool pagedIn = false;
            try
            {
                view = BuildViewOfResidentStorage(
                    () => HasCowAliasFamily
                        ? CreateViewInCowAliasFamily(
                            () => new Tensor<T>(_data, shape, strides, storageOffset, _storage))
                        : new Tensor<T>(_data, shape, strides, storageOffset, _storage),
                    out pagedIn);
            }
            finally
            {
                WeightRegistry.EndOwnerUse(ownerUse, shed: pagedIn);
            }
        }
        if (_device == TensorDevice.CPU || _gpuBuffer is null || _gpuBackend is null)
            return view;

        ShareGpuStateWith(view);
        // A metadata-only view borrows the same snapshot; it does not upload current host data.
        // Preserve a stale source stamp so a view created after a host mutation cannot certify
        // the old GPU buffer as current merely by adopting the storage's latest epoch.
        view._gpuBufferVersion = _gpuBufferVersion;
        return view;
    }

    /// <summary>
    /// Everything a view borrowing this tensor's device buffer must carry besides the version stamp (which each caller
    /// sets by its own rule). One helper for both view paths, so a reshape and a storage view of the same resident
    /// tensor behave the same: same materializer (a host read of either refreshes the shared backing through one
    /// registration), same role, never the owner of the buffer.
    /// </summary>
    private void ShareGpuStateWith(Tensor<T> view)
    {
        // A partial view that was uploaded on its own holds ITS elements, packed in logical order. A view of it with
        // other elements (a slice of the slice) would find its own at an offset inside that packed buffer, which
        // nothing records: read as the child's logical upload, the buffer's first elements landed where the child's
        // belong. Such a child is not lent the buffer. The packed copy is brought home first when it is the current
        // one, so the host-backed child reads current values; a view with the same elements (a reshape) still borrows.
        bool packedOwnCopy = !CoversWholeVector && _gpuBuffer is not null && !_viewGpuBufferIsStorageOrder;
        bool sameElements = IsContiguous && view.IsContiguous && view._storageOffset == _storageOffset && view.Length == Length;
        if (packedOwnCopy && !sameElements)
        {
            if (_device != TensorDevice.CPU && _gpuBufferVersion == GpuCacheVersion)
            {
                if (GetBackingArrayForCacheLookupUnsafe() is { } array) Helpers.HostSync.TryMaterialize(array);
                Helpers.HostSync.TryMaterialize(DataVector);
                DownloadBoundBufferIntoHost();
            }
            return;
        }
        view._device = _device;
        view._gpuDeviceIndex = _gpuDeviceIndex;
        view._gpuBuffer = _gpuBuffer;
        view._gpuBackend = _gpuBackend;
        view._gpuBufferIsSplitComplex = _gpuBufferIsSplitComplex;
        view._gpuBufferContainsRawInt32 = _gpuBufferContainsRawInt32;
        view._gpuBufferContainsRawInt64 = _gpuBufferContainsRawInt64;
        view._gpuRole = _gpuRole;
        view._ownsGpuBuffer = false;
        view._gpuMaterializerCallback = _gpuMaterializerCallback;
        view._gpuMaterializerKey = _gpuMaterializerKey;
        view.IsDirty = IsDirty;
        view.Layout = Layout;
        // After the buffer assignment above, which resets it: a partial view of a whole-storage tensor (or of a view
        // that itself borrows) holds the storage's buffer, in storage order.
        if (!view.CoversWholeVector && _gpuBuffer is not null)
            view._viewGpuBufferIsStorageOrder = CoversWholeVector || _viewGpuBufferIsStorageOrder;
    }

    /// <summary>
    /// Completes a reshape-like view by attaching the same inverse reshape
    /// edge to eager GradientTape and compiled GraphMode. Keeping both paths
    /// here prevents metadata-only APIs from silently becoming gradient stops.
    /// </summary>
    /// <summary>
    /// A row-major view of this contiguous tensor's storage with a new shape, recorded on no tape or graph. For plan
    /// builders that alias internal buffers (e.g. a reshape's input gradient over its output gradient).
    /// </summary>
    internal Tensor<T> ReshapeViewUnrecorded(int[] newShape)
    {
        if (!IsContiguous)
            throw new InvalidOperationException("An unrecorded reshape view needs a contiguous tensor.");
        int total = 1;
        for (int i = 0; i < newShape.Length; i++) total *= newShape[i];
        if (total != Length)
            throw new ArgumentException($"Cannot view {Length} elements as [{string.Join(", ", newShape)}].");
        return CreateStorageView((int[])newShape.Clone(), ComputeRowMajorStrides(newShape), _storageOffset);
    }

    private Tensor<T> FinalizeReshapeLikeView(Tensor<T> view, string opName)
    {
        CarryResidencyToShapeOnlyView(view);
        if (!IsDifferentiableRecordingActive)
            return view;

        var originalShape = (int[])_shape.Clone();
        return FinalizeDifferentiableView(
            view,
            Engines.Compilation.LazyNodeType.Reshape,
            opName,
            Engines.Autodiff.BackwardFunctions<T>.ReshapeBackward,
            new object[] { originalShape });
    }

    /// <summary>
    /// A shape-only view (same storage, same offset, both contiguous, same length) has the SAME bytes as its source,
    /// so it carries the source's device buffer. Without this a reshape of a GPU result was a host-only object: a
    /// consumer that needed its device buffer (CopyResultInto aliasing, an in-place op, a GEMM operand) could not
    /// find it and downloaded the data instead — a per-op host round-trip in eager training, and a CUDA 900 that
    /// aborted whole-step graph capture (the MSE loss is ReduceMean(...).Reshape([1])). Sharing the IGpuBuffer
    /// reference is lifetime-safe: the buffer is freed by its own finalizer once nothing references it, so the view
    /// keeps it alive for as long as the view is reachable.
    /// </summary>
    private void CarryResidencyToShapeOnlyView(Tensor<T> view)
    {
        // A view covering the whole vector already SEES the buffer (it lives on the shared vector's device state), but
        // not the per-tensor metadata (materializer, role, ownership, dirty flag, layout): share those too. Returning
        // early on "already has a buffer" left such a reshape claiming no materializer and no role.
        if (_gpuBuffer is null || (view._gpuBuffer is not null && !ReferenceEquals(view._gpuBuffer, _gpuBuffer))) return;
        if (!IsContiguous || !view.IsContiguous || view._storageOffset != _storageOffset || view.Length != Length) return;
        if (!ReferenceEquals(view._storage, _storage)) return;
        ShareGpuStateWith(view);
        // Same storage => same GpuCacheVersion; carry "current" only if the source's buffer was current.
        view._gpuBufferVersion = _gpuBufferVersion == GpuCacheVersion ? view.GpuCacheVersion : -1;
        Helpers.ResidentHostMirror.AttachShapeAlias(this, view);
    }

    /// <summary>Attaches inverse-permutation gradients to a storage view.</summary>
    private Tensor<T> FinalizePermuteView(Tensor<T> view, int[] permutation)
    {
        if (!IsDifferentiableRecordingActive)
            return view;

        var savedPermutation = (int[])permutation.Clone();
        return FinalizeDifferentiableView(
            view,
            Engines.Compilation.LazyNodeType.Transpose,
            "Transpose",
            Engines.Autodiff.BackwardFunctions<T>.PermuteBackward,
            new object[] { savedPermutation });
    }

    /// <summary>
    /// True only while eager or compiled autodiff is recording. Keeping this check ahead of
    /// saved-state construction makes ordinary metadata views allocation-free beyond their
    /// required shape/stride descriptors.
    /// </summary>
    private static bool IsDifferentiableRecordingActive =>
        Engines.Autodiff.GradientTape<T>.Current is not null ||
        Engines.Compilation.GraphMode.Current is not null;

    /// <summary>
    /// Records a storage-materializing contiguous copy as a real unary edge. Unlike a metadata
    /// view, replay must copy the input's current logical values into the independent output.
    /// </summary>
    private Tensor<T> FinalizeContiguousCopy(Tensor<T> result)
    {
        // TensorProgram traces with gradients off. Record the materialization
        // before the differentiation guard, only when a new copy was made.
        if (Engines.AiDotNetEngine.Current.TryGet<Engines.Export.TracingEngine>(out var tracer))
            tracer.RecordContiguousCopy(this, result);

        if (!IsDifferentiableRecordingActive)
            return result;

        var savedState = new object[] { (int[])_shape.Clone() };
        Engines.Autodiff.BackwardFunction<T> backward =
            Engines.Autodiff.BackwardFunctions<T>.ReshapeBackward;
        if (Engines.Autodiff.GradientTape<T>.Current is not null
            && !Engines.Autodiff.DifferentiableOps.IsTensorViewRecordingSuppressed)
        {
            // Views and materialized copies must use the same recording funnel as engine ops.
            // Creating only a GradNode makes the eager DFS backward appear correct, but leaves
            // no TapeEntry for compiled/rebindable replay. A repeated fresh tape would then
            // silently omit this edge and stop the gradient at the view.
            Engines.Autodiff.DifferentiableOps.RecordUnary(
                "Contiguous", result, this, backward, savedState);
        }

        var graphScope = Engines.Compilation.GraphMode.Current;
        if (graphScope is not null)
        {
            return graphScope.RecordMaterializedUnary(
                Engines.Compilation.LazyNodeType.Custom,
                "Contiguous",
                this,
                result,
                (_, output) =>
                {
                    using var outputKeep1 = new KeepAliveScope(output);
                    CopyTo(output.AsWritableSpanUnmarked());
                    output.IncrementVersion();
                },
                backward,
                savedState);
        }

        return result;
    }

    /// <summary>
    /// Applies the common eager/compiled autodiff contract to a metadata-only
    /// storage view. All public storage-sharing paths must pass through this
    /// method so view APIs cannot silently become gradient stops.
    /// </summary>
    private Tensor<T> FinalizeDifferentiableView(
        Tensor<T> view,
        Engines.Compilation.LazyNodeType nodeType,
        string opName,
        Engines.Autodiff.BackwardFunction<T> backward,
        object[] savedState)
    {
        if (Engines.Autodiff.GradientTape<T>.Current is not null
            && !Engines.Autodiff.DifferentiableOps.IsTensorViewRecordingSuppressed)
        {
            // Record both representations atomically: the GradNode used by eager DFS and the
            // TapeEntry used by compiled/rebindable walks. Keeping a graph-only edge here made
            // correctness depend on which backward executor happened to run.
            Engines.Autodiff.DifferentiableOps.RecordUnary(
                opName, view, this, backward, savedState);
        }

        var graphScope = Engines.Compilation.GraphMode.Current;
        if (graphScope is not null)
        {
            return graphScope.RecordView(
                nodeType,
                opName,
                this,
                view,
                backward,
                savedState);
        }

        return view;
    }

    /// <inheritdoc/>
    public override TensorBase<T> CloneShared()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        // O(1) storage share only for the plain dense weight case: CPU-resident, contiguous, zero
        // offset, backing length == logical length, not mmap-backed, not sparse, not already a view.
        // Anything else falls back to a correct eager deep copy.
        if (IsSparse || IsView || !IsContiguous || _storageOffset != 0
            || _storage.Length != Length || _storage.IsReadOnlyMapped || _device != TensorDevice.CPU)
        {
            return CloneDeepCopy();
        }

        EnsureMaterialized();
        // EnsureMaterialized can realize a lazy node or rehydrate a paged-out weight and swap storage
        // or device — re-validate the layout before sharing.
        if (!IsContiguous || _storageOffset != 0 || _storage.Length != Length
            || _storage.IsReadOnlyMapped || _device != TensorDevice.CPU
            || _storage.RefCount != 1)
        {
            return CloneDeepCopy();
        }

        // An arena reissues its arrays: after Reset the next tensor it rents gets this same array and writes it
        // directly, not through this storage, so nothing privatizes a shared clone first and the clone would change
        // under its owner. A clone taken to keep an arena result past the arena's next step (#653: a predictor copying
        // its output out of its inference arena) must own its data.
        // The identity accessor, not the marking one: this asks only WHICH array backs the storage, never reads
        // through it. GetLiveBackingArrayOrNull marks the array escaped before IsArenaIssued can say "not an
        // arena", so for a tracked non-arena result the buffer could no longer return to the thread cache on
        // disposal -- repeated clones lost that reuse while still taking the copy-on-write path below.
        if (GetLiveBackingArrayIdentityOrNull() is { } backing && Helpers.TensorArena.IsArenaIssued(backing))
            return CloneDeepCopy();

        // Share the same TensorStorage (the ctor AddRefs it); flag both sides as COW sharers so the
        // first in-place write on either privatizes via EnsureOwnedForWrite, preserving deep-copy
        // semantics at O(1)-until-write.
        var clone = new Tensor<T>(_data, (int[])_shape.Clone(), (int[])_strides.Clone(),
                                  _storageOffset, _storage, isView: false);
        clone.Layout = Layout;
        MarkCowShared();
        clone.MarkCowShared();
        return clone;
    }

    /// <summary>
    /// Constructor for sparse tensors. The values vector contains only non-zero elements,
    /// while the logical shape represents the full tensor dimensions.
    /// Used by <see cref="SparseTensor{T}"/> which inherits from Tensor.
    /// </summary>
    internal Tensor(Vector<T> values, int[] logicalShape, bool isSparse)
        : base(values, logicalShape, isSparse)
    {
    }

    /// <summary>
    /// Returns a contiguous tensor with the same data. If already contiguous, returns this
    /// (zero-copy). Otherwise, materializes a new tensor with data in row-major order.
    /// </summary>
    /// <remarks>
    /// <para>This follows the PyTorch .contiguous() pattern — call before passing to
    /// BLAS/SIMD operations that require contiguous memory layout.</para>
    /// <para><b>Performance:</b> O(1) when already contiguous (just returns this).
    /// O(n) only when the tensor is a non-contiguous view (e.g., from Transpose).</para>
    /// </remarks>
    // Cached once at type init. Contiguous() is a per-op hot path — every
    // BLAS/permute/reshape operand that isn't already contiguous materializes
    // through here — so reading the env var on every call cost ~5.8% of N-BEATS
    // train wall-clock in a PerfView profile (#728/#1804). The flag is a
    // debug-only diagnostic and env vars don't change mid-process, so reading
    // it once at startup is both correct and free on the hot path.
    private static bool _debugContig => TensorMemoryOptions.DebugContiguous;

    [MethodImpl(Hot)]
    public Tensor<T> Contiguous()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        ThrowIfSparse();
        if (IsContiguous && _storageOffset == 0) return this;

        if (_debugContig && Length >= 256)
        {
            try
            {
                Console.Error.WriteLine($"[CONTIG] off={_storageOffset} contig={IsContiguous} shape=[{string.Join(",", _shape)}] strides=[{string.Join(",", _strides)}] len={Length}\n{new System.Diagnostics.StackTrace(1, false)}");
            }
            catch { }
        }

        // A permuted view of a tensor whose only current copy is on the GPU: permute on the device (and record the
        // same Contiguous node) instead of downloading the base to walk it here -- the host walk made every
        // permute's backward (and any other Contiguous caller) a device-to-host-to-device round trip.
        if (!IsContiguous && _storageOffset >= 0
            && Engines.AiDotNetEngine.Current.TryGet<Engines.DirectGpuTensorEngine>(out var gpuEngine)
            && gpuEngine.TryContiguousOnDevice(this, out var onDevice))
            return FinalizeContiguousCopy(onDevice);

        // Arena-aware output: every element is written below (bulk copy or odometer
        // walk), so an uninitialized pooled/arena buffer is safe — and this makes the
        // materialization reuse across fused-training steps instead of GC-allocating a
        // fresh backing each step (the transpose/permute → Contiguous path is a large
        // slice of the per-step allocation on foundation-scale training).
        var result = Helpers.AutoTensorCache.RentOrAllocate<T>(_shape);
        var dstSpan = result._data.AsWritableSpan();

        if (IsContiguous)
        {
            // Contiguous with offset — simple bulk copy
            _data.AsSpan().Slice(_storageOffset, Length).CopyTo(dstSpan);
            return FinalizeContiguousCopy(result);
        }

        if (Rank == 0 || Length == 0) return FinalizeContiguousCopy(result);

#if NET5_0_OR_GREATER
        // Fast SIMD path for 2D transpose and 4D NCHW<->NHWC permuted views (zero storage offset).
        if (_storageOffset == 0 && (typeof(T) == typeof(float) || typeof(T) == typeof(double)))
        {
            if (Rank == 2 && _strides[0] == 1 && _strides[1] == _shape[0])
            {
                if (typeof(T) == typeof(float))
                    Engines.Simd.SimdTranspose.Transpose(
                        ((Tensor<float>)(object)this)._data.AsSpan(),
                        ((Tensor<float>)(object)result)._data.AsWritableSpan(),
                        _shape[1], _shape[0]);
                else
                    Engines.Simd.SimdTranspose.Transpose(
                        ((Tensor<double>)(object)this)._data.AsSpan(),
                        ((Tensor<double>)(object)result)._data.AsWritableSpan(),
                        _shape[1], _shape[0]);
                return FinalizeContiguousCopy(result);
            }
            if (Rank == 4)
            {
                int d0 = _shape[0], d1 = _shape[1], d2 = _shape[2], d3 = _shape[3];
                // NCHW -> NHWC view: shape [N, H, W, C], strides [C*H*W, W, 1, H*W]
                if (_strides[2] == 1 && _strides[1] == d2 && _strides[3] == d1 * d2 && _strides[0] == d1 * d2 * d3)
                {
                    if (typeof(T) == typeof(float))
                        Engines.Simd.SimdTranspose.TransposeBatched(
                            ((Tensor<float>)(object)this)._data.AsSpan(),
                            ((Tensor<float>)(object)result)._data.AsWritableSpan(),
                            d0, d3, d1 * d2);
                    else
                        Engines.Simd.SimdTranspose.TransposeBatched(
                            ((Tensor<double>)(object)this)._data.AsSpan(),
                            ((Tensor<double>)(object)result)._data.AsWritableSpan(),
                            d0, d3, d1 * d2);
                    return FinalizeContiguousCopy(result);
                }
                // NHWC -> NCHW view: shape [N, C, H, W], strides [H*W*C, 1, W*C, C]
                if (_strides[1] == 1 && _strides[3] == d1 && _strides[2] == d3 * d1 && _strides[0] == d1 * d2 * d3)
                {
                    if (typeof(T) == typeof(float))
                        Engines.Simd.SimdTranspose.TransposeBatched(
                            ((Tensor<float>)(object)this)._data.AsSpan(),
                            ((Tensor<float>)(object)result)._data.AsWritableSpan(),
                            d0, d2 * d3, d1);
                    else
                        Engines.Simd.SimdTranspose.TransposeBatched(
                            ((Tensor<double>)(object)this)._data.AsSpan(),
                            ((Tensor<double>)(object)result)._data.AsWritableSpan(),
                            d0, d2 * d3, d1);
                    return FinalizeContiguousCopy(result);
                }
            }
        }
#endif
        // Large views: tiled / row-chunked copy across threads straight between the backing arrays (#653).
        // (On one thread the span walk below is faster than the tiled copy.)
        if (Length >= ParallelStridedCopyMinElements && Helpers.CpuParallelSettings.MaxDegreeOfParallelism > 1
            && GetCpuBackingForStridedRead(out int srcBase) is { } srcArr
            && result.GetCpuBackingForContiguousWrite(out int dstBase) is { } dstArr)
        {
            CopyStridedToRowMajorParallel(srcArr, srcBase, _shape, _strides, dstArr, dstBase);   // srcBase already includes the view offset
            return FinalizeContiguousCopy(result);
        }
        // Run-wise: block copies (or tight strided loops) per innermost run instead of an odometer step per element.
        CopyStridedToRowMajor(_data.AsSpan(), _storageOffset, _shape, _strides, dstSpan);
        return FinalizeContiguousCopy(result);
    }

    /// <summary>
    /// Copies the tensor's logical contents, in row-major order, into
    /// <paramref name="destination"/>. Handles both contiguous and strided
    /// (e.g., post-<see cref="Transpose()"/> / post-permute) layouts without
    /// allocating an intermediate contiguous tensor.
    /// </summary>
    /// <param name="destination">Destination span. Must have length at least
    /// <see cref="TensorBase{T}.Length"/>.</param>
    /// <exception cref="ArgumentException"><paramref name="destination"/> is shorter than
    /// <see cref="TensorBase{T}.Length"/>.</exception>
    /// <exception cref="NotSupportedException">This tensor is a <see cref="SparseTensor{T}"/>.</exception>
    /// <remarks>
    /// <para>
    /// Use this instead of <c>Contiguous().AsSpan().CopyTo(dst)</c> when the
    /// goal is to spill a logical tensor into a flat buffer. The
    /// materialize-then-copy idiom allocates a second full-size tensor and
    /// does two passes over the data; <c>CopyTo</c> does one pass straight
    /// into the destination. For a strided [3,32,32] permuted-to-HWC tensor
    /// this roughly halves both allocation count and per-element work.
    /// </para>
    /// <para>
    /// Bulk path: when this tensor is contiguous (with or without a storage
    /// offset), the copy reduces to a single <see cref="Span{T}"/>-level
    /// <c>CopyTo</c>, which on modern runtimes lowers to <c>memmove</c>.
    /// Strided path: uses cached row-major strides to decompose the flat
    /// destination index into per-axis indices, matching
    /// <see cref="Contiguous"/>'s fallback arithmetic so behavior is
    /// identical.
    /// </para>
    /// <para>
    /// The destination need not match this tensor's shape rank; only length
    /// matters. Writes exactly <see cref="TensorBase{T}.Length"/> elements
    /// starting at <c>destination[0]</c>; any trailing elements of a larger
    /// destination are left untouched.
    /// </para>
    /// </remarks>
    [MethodImpl(Hot)]
    public void CopyTo(Span<T> destination)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        ThrowIfSparse();
        EnsureMaterialized();
        if (destination.Length < Length)
        {
            throw new ArgumentException(
                $"Destination span is too small: need {Length} elements, got {destination.Length}.",
                nameof(destination));
        }

        if (IsContiguous)
        {
            // Fast path for contiguous tensors (with or without storage
            // offset) — a single Span<T>.CopyTo delegates to Buffer.Memmove.
            _data.AsSpan().Slice(_storageOffset, Length).CopyTo(destination);
            return;
        }

        // Strided fallback. Identical decomposition to Contiguous() so the
        // two methods stay behaviorally consistent — any future
        // optimization that applies to one should be applied to the other.
        CopyStridedToRowMajor(_data.AsSpan(), _storageOffset, _shape, _strides, destination);
    }

    /// <summary>
    /// Overload of <see cref="CopyTo(Span{T})"/> that accepts a
    /// <see cref="Memory{T}"/> destination.
    /// </summary>
    /// <param name="destination">Destination memory. Must have length at least
    /// <see cref="TensorBase{T}.Length"/>.</param>
    public void CopyTo(Memory<T> destination) => CopyTo(destination.Span);

    /// <summary>
    /// Inserts a size-1 dimension at the specified axis. O(1) view — no data copy.
    /// </summary>
    /// <param name="axis">The position at which to insert the new dimension (0 to Rank inclusive).</param>
    /// <returns>A new tensor view with one additional dimension of size 1.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This adds a "trivial" dimension to your tensor. For example,
    /// a tensor with shape [3, 4] becomes [1, 3, 4] with axis=0, or [3, 1, 4] with axis=1,
    /// or [3, 4, 1] with axis=2. The data doesn't change — only the metadata does.</para>
    /// <para>This is the inverse of <see cref="Squeeze(int)"/>.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public Tensor<T> ExpandDims(int axis)
    {
        if (axis < 0 || axis > Rank)
            throw new ArgumentOutOfRangeException(nameof(axis), $"Axis must be between 0 and {Rank}.");

        int newRank = Rank + 1;
        var newShape = new int[newRank];
        var newStrides = new int[newRank];

        for (int i = 0, src = 0; i < newRank; i++)
        {
            if (i == axis)
            {
                newShape[i] = 1;
                // stride for size-1 dim is irrelevant (never used in index calc), but
                // set it to the stride of the next dim for contiguity checks.
                newStrides[i] = src < Rank ? _strides[src] : 1;
            }
            else
            {
                newShape[i] = _shape[src];
                newStrides[i] = _strides[src];
                src++;
            }
        }

        return FinalizeReshapeLikeView(
            CreateStorageView(newShape, newStrides, _storageOffset),
            "ExpandDims");
    }

    /// <summary>
    /// Returns a zero-copy view of this tensor stretched to <paramref name="targetShape"/>.
    /// </summary>
    /// <param name="targetShape">The shape to stretch to. Must be broadcast-compatible with this tensor's.</param>
    /// <returns>
    /// A stride-0 view sharing this tensor's storage, or <c>this</c> when the shapes already match.
    /// </returns>
    /// <exception cref="ArgumentException">
    /// Thrown when a dimension is neither equal to the target nor 1, or when the target has lower rank.
    /// </exception>
    /// <remarks>
    /// <para>
    /// This is the mechanism behind broadcasting, and it copies nothing. An axis being stretched gets
    /// a stride of <b>0</b>, so every position along it reads the same stored element — a <c>[4,1]</c>
    /// column viewed as <c>[4,3]</c> is still four numbers in memory. This is what NumPy's
    /// <c>broadcast_to</c> and PyTorch's <c>expand</c> do, and it is why broadcasting a bias across a
    /// batch costs no memory.
    /// </para>
    /// <para>
    /// The returned view reports <c>IsContiguous == false</c>, so <see cref="TensorBase{T}.AsSpan"/>
    /// throws on it rather than handing back a span that is shorter than the logical length. That is
    /// deliberate: a silently-misread expanded view would produce plausible numbers from the wrong
    /// memory. Kernels that cannot walk strides should call <see cref="Contiguous"/>, which
    /// materializes the stretch honestly and visibly.
    /// </para>
    /// <para><b>For Beginners:</b> "Stretching" here never duplicates data. Picture one row of numbers
    /// and a set of instructions saying "pretend this row repeats 10 times". Reading row 7 quietly
    /// re-reads the only row there is. That is a stride of zero — move forward zero steps when the
    /// index advances.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public Tensor<T> ExpandTo(int[] targetShape)
    {
        ThrowIfSparse();
        if (targetShape == null) throw new ArgumentNullException(nameof(targetShape));

        // The overwhelmingly common case in an element-wise op is that no stretch is needed. Return
        // the receiver untouched so the shape-equal hot path allocates neither view nor descriptors.
        if (ShapeEquals(_shape, targetShape)) return this;

        int targetRank = targetShape.Length;
        if (targetRank < Rank)
            throw new ArgumentException(
                $"Cannot expand a rank-{Rank} tensor [{string.Join(",", _shape)}] to the lower-rank " +
                $"shape [{string.Join(",", targetShape)}].", nameof(targetShape));

        // Right-align: NumPy pads the SMALLER shape with leading 1s, so this tensor's axis j
        // corresponds to target axis j + offset.
        int offset = targetRank - Rank;
        var newStrides = new int[targetRank];

        for (int i = 0; i < targetRank; i++)
        {
            int target = targetShape[i];
            if (target < 0)
                throw new ArgumentException(
                    $"Target shape [{string.Join(",", targetShape)}] has a negative extent at axis {i}.",
                    nameof(targetShape));

            int j = i - offset;
            if (j < 0)
            {
                // A padded leading axis: this tensor has no such dimension, so every position along
                // it reads the same underlying data.
                newStrides[i] = 0;
                continue;
            }

            int mine = _shape[j];
            if (mine == target)
            {
                newStrides[i] = _strides[j];
            }
            else if (mine == 1)
            {
                newStrides[i] = 0;
            }
            else
            {
                throw new ArgumentException(
                    $"Cannot expand [{string.Join(",", _shape)}] to [{string.Join(",", targetShape)}]: " +
                    $"axis {i} is {mine} and cannot stretch to {target}. Only axes of extent 1 stretch — " +
                    "this usually means an operand is transposed or an axis is off by one.",
                    nameof(targetShape));
            }
        }

        var shapeCopy = (int[])targetShape.Clone();
        var view = CreateStorageView(shapeCopy, newStrides, _storageOffset);

        if (!IsDifferentiableRecordingActive) return view;

        var originalShape = (int[])_shape.Clone();
        return FinalizeDifferentiableView(
            view,
            Engines.Compilation.LazyNodeType.Expand,
            "Expand",
            Engines.Autodiff.BackwardFunctions<T>.ExpandBackward,
            new object[] { originalShape });
    }

    /// <summary>
    /// Removes a size-1 dimension at the specified axis. O(1) view — no data copy.
    /// </summary>
    /// <param name="axis">The dimension to remove (must have size 1).</param>
    /// <returns>A new tensor view with that dimension removed.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This removes a "trivial" dimension from your tensor. For example,
    /// a tensor with shape [1, 3, 4] becomes [3, 4] when you squeeze axis 0.</para>
    /// <para>This is the inverse of <see cref="ExpandDims(int)"/>.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public Tensor<T> Squeeze(int axis)
    {
        if (axis < 0 || axis >= Rank)
            throw new ArgumentOutOfRangeException(nameof(axis), $"Axis must be between 0 and {Rank - 1}.");
        if (_shape[axis] != 1)
            throw new ArgumentException($"Can only squeeze dimensions of size 1, but dimension {axis} has size {_shape[axis]}.");

        int newRank = Rank - 1;
        var newShape = new int[newRank];
        var newStrides = new int[newRank];
        for (int i = 0, dst = 0; i < Rank; i++)
        {
            if (i != axis)
            {
                newShape[dst] = _shape[i];
                newStrides[dst] = _strides[i];
                dst++;
            }
        }

        return FinalizeReshapeLikeView(
            CreateStorageView(newShape, newStrides, _storageOffset),
            "Squeeze");
    }

    /// <summary>
    /// Removes all size-1 dimensions. O(1) view — no data copy.
    /// </summary>
    /// <returns>A new tensor view with all size-1 dimensions removed.</returns>
    [MethodImpl(Hot)]
    public Tensor<T> Squeeze()
    {
        // Count non-one dimensions
        int newRank = 0;
        for (int i = 0; i < Rank; i++)
        {
            if (_shape[i] != 1)
                newRank++;
        }

        if (newRank == Rank)
            return this; // No size-1 dims to squeeze

        var newShape = new int[newRank];
        var newStrides = new int[newRank];
        for (int i = 0, dst = 0; i < Rank; i++)
        {
            if (_shape[i] != 1)
            {
                newShape[dst] = _shape[i];
                newStrides[dst] = _strides[i];
                dst++;
            }
        }

        return FinalizeReshapeLikeView(
            CreateStorageView(newShape, newStrides, _storageOffset),
            "Squeeze");
    }

    /// <summary>
    /// Creates a new tensor from existing memory without copying data.
    /// </summary>
    /// <param name="memory">The memory to use as the tensor's backing store.</param>
    /// <param name="dimensions">An array specifying the size of each dimension.</param>
    /// <returns>A new tensor using the provided memory.</returns>
    /// <remarks>
    /// <para><b>Performance:</b> This method does NOT copy data. The tensor directly uses
    /// the provided memory. This is useful for high-performance scenarios where
    /// memory pooling or ArrayPool is used.</para>
    /// <para><b>Warning:</b> The caller must ensure the memory remains valid for the
    /// lifetime of the tensor. If using ArrayPool, do NOT return the array to the pool
    /// until the tensor is no longer in use.</para>
    /// <para><b>Writes through the memory:</b> after changing the contents directly (not through this tensor's
    /// operations), call <see cref="TensorBase{T}.MarkModified"/>. Engines keep data derived from the contents, such as
    /// device copies of weights, and refresh it only when told.</para>
    /// </remarks>
    public static Tensor<T> FromMemory(Memory<T> memory, int[] dimensions)
    {
        var vector = Vector<T>.FromMemory(memory);
        return new Tensor<T>(vector, dimensions);
    }

    /// <summary>
    /// Returns a <see cref="Vector{T}"/> view of this rank-1 tensor — zero-copy
    /// when the backing data length matches, otherwise a trimmed copy.
    /// Only valid for rank-1, contiguous, non-sparse tensors with zero storage
    /// offset. For sparse tensors, use <c>SparseTensor&lt;T&gt;.ToDense()</c>.
    /// </summary>
    /// <exception cref="InvalidOperationException">If the tensor is not rank-1,
    /// not contiguous, has a non-zero storage offset, or is sparse.</exception>
    public Vector<T> AsVector()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (_shape.Length != 1)
            throw new InvalidOperationException(
                $"AsVector requires a rank-1 tensor, got rank {_shape.Length}. " +
                "Use Reshape([Length]) first if you want to flatten.");
        if (IsSparse)
            throw new InvalidOperationException(
                "AsVector does not support sparse tensors. " +
                "Use SparseTensor<T>.ToDense() first.");
        if (!IsContiguous || _storageOffset != 0)
            throw new InvalidOperationException(
                "AsVector requires a contiguous tensor with zero storage offset. " +
                "Call .Contiguous() first to materialize a copy if needed.");
        // The fast path returns the LIVE backing vector (aliases storage); privatize first so a
        // caller mutating the returned vector can't corrupt a COW peer. No-op for normal tensors.
        EnsureMaterialized();
        EnsureOwnedForWrite();
        if (_data.Length == _shape[0])
            return _data;
        return new Vector<T>(_data.AsSpan().Slice(0, _shape[0]).ToArray());
    }

    /// <summary>
    /// Creates a tensor from pooled memory. The pooled array is tracked for return to the pool.
    /// </summary>
    /// <param name="memory">The sliced memory (exact size) to use as backing store.</param>
    /// <param name="dimensions">The tensor shape.</param>
    /// <param name="pooledArray">The original array rented from ArrayPool (may be larger than memory).</param>
    /// <returns>A tensor backed by pooled memory.</returns>
    // track: false for an array that came back from the thread cache. It is in an explicit-return cycle, so tracking
    // its result buys nothing and cost a registration (owner, weak handle, locked map insert) plus an unregistration
    // per call: about 1-2 us on a 1M-element subtract + Return loop. A result the caller drops instead is not lost to
    // recycling: its array is collected, the next rent misses the cache, and that result (from the free list or fresh)
    // is tracked as usual.
    internal static Tensor<T> FromPooledMemory(Memory<T> memory, int[] dimensions, T[] pooledArray, bool track = true,
        Helpers.ResultBufferOwner? owner = null)
    {
        var vector = Vector<T>.FromMemory(memory);
        // This result owns the pooled array: if it is never returned explicitly, the tracker hands the array back to the
        // cache once this tensor, its views (which share this vector through the storage) and any zero-copy wraps has been collected.
        // An owner passed in took over a disposed result's parked entry (ThreadLocalTensorCache.TryRentForResult).
        if (owner is not null)
        {
            // The vector's constructor already found the re-issued owner (and counted itself) unless the lookup missed.
            if (!ReferenceEquals(vector.ResultOwner, owner))
            {
                Interlocked.Increment(ref owner.State.Wrappers);
                vector.ResultOwner = owner;
            }
        }
        else if (track) vector.ResultOwner = Helpers.ResultBufferTracker.Track(pooledArray);
        var tensor = new Tensor<T>(vector, dimensions);
        tensor._pooledArray = pooledArray;
        // Inside a TensorScope a tracked host result goes back for reuse when the scope ends, unless kept.
        if (vector.ResultOwner is not null && Engines.TensorScope.Current is not null) Engines.TensorScope.TrackHost(vector, tensor);
        return tensor;
    }

    /// <summary>
    /// Creates a new tensor with the specified dimensions using data from a matrix.
    /// </summary>
    /// <param name="dimensions">An array specifying the size of each dimension.</param>
    /// <param name="matrix">A matrix containing the data to populate the tensor with.</param>
    /// <exception cref="ArgumentException">Thrown when the matrix dimensions don't match the specified tensor dimensions.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This constructor creates a tensor using a matrix as the data source.
    /// 
    /// This is especially useful when:
    /// - You already have your data organized in a matrix format
    /// - You're converting between matrix operations and tensor operations
    /// - You're building higher-dimensional tensors from multiple matrices
    /// 
    /// The matrix's dimensions must be compatible with the tensor dimensions you specify.
    /// For a rank-2 tensor (a matrix), the dimensions should match exactly.
    /// For higher-rank tensors, the matrix is "reshaped" to fit the specified dimensions.
    /// </para>
    /// </remarks>
    public Tensor(int[] dimensions, Matrix<T> matrix) : base(dimensions)
    {
        int totalSize = dimensions.Aggregate(1, (a, b) => a * b);

        if (matrix.Rows * matrix.Columns != totalSize)
        {
            throw new ArgumentException($"Matrix size ({matrix.Rows}ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â{matrix.Columns} = {matrix.Rows * matrix.Columns}) " +
                                        $"does not match the specified tensor dimensions (total elements: {totalSize})");
        }

        if (dimensions.Length == 2 && (dimensions[0] != matrix.Rows || dimensions[1] != matrix.Columns))
        {
            throw new ArgumentException($"For a 2D tensor, matrix dimensions must match exactly. " +
                                        $"Expected: [{dimensions[0]}, {dimensions[1]}], " +
                                        $"Got: [{matrix.Rows}, {matrix.Columns}]");
        }

        // Use vectorized Copy operation to copy entire matrix data at once (5-10x faster than nested loops)
        // Matrix is stored in row-major order, which matches tensor storage
        using var matrixKeep1 = new KeepAliveScope(matrix);
        _numOps.Copy(matrix.AsSpanUnmarked(), _data.AsWritableSpan());
    }

    /// <summary>
    /// Gets or sets the value at the specified flat (linear) index.
    /// </summary>
    /// <param name="flatIndex">The flat index into the tensor's underlying storage (0 to Length-1).</param>
    /// <returns>The value at the specified flat index.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This indexer allows you to access tensor elements using a single
    /// index that treats the tensor as a 1D array. The flat index corresponds to row-major ordering
    /// where the last dimension varies fastest.
    ///
    /// For example, for a 2x3 tensor:
    /// - Index 0 corresponds to [0,0]
    /// - Index 1 corresponds to [0,1]
    /// - Index 2 corresponds to [0,2]
    /// - Index 3 corresponds to [1,0]
    /// - And so on...
    ///
    /// This is useful when you need to iterate through all elements without worrying about dimensions.
    /// </para>
    /// </remarks>
    public override T this[int flatIndex]
    {
        get => GetFlat(flatIndex);
        set => SetFlat(flatIndex, value);
    }

    // Fixed-arity element indexers. C# binds t[i, j], t[i, j, k] and t[i, j, k, l] to these instead of the
    // `params int[]` indexer, so element access no longer allocates an index array per call. That allocation was
    // the hot spot in per-element loops: an attention mask read as mask[b, h, i, j] inside the softmax allocated an
    // int[4] for every score (PerfView allocation stacks: ~80 MB per training step on a 1024-token LM batch).
    // Same validation, storage-offset/stride addressing and version bump as the params indexer; a SparseTensor still
    // goes through its own override.

    /// <summary>Gets or sets the element at [i0, i1] of a rank-2 tensor.</summary>
    public T this[int i0, int i1]
    {
        get => this is SparseTensor<T> ? this[new[] { i0, i1 }] : ReadElementAt(ElementIndex(2, i0, i1, 0, 0));
        set { if (this is SparseTensor<T>) this[new[] { i0, i1 }] = value; else SetElementAt(ElementIndex(2, i0, i1, 0, 0), value); }
    }

    /// <summary>Gets or sets the element at [i0, i1, i2] of a rank-3 tensor.</summary>
    public T this[int i0, int i1, int i2]
    {
        get => this is SparseTensor<T> ? this[new[] { i0, i1, i2 }] : ReadElementAt(ElementIndex(3, i0, i1, i2, 0));
        set { if (this is SparseTensor<T>) this[new[] { i0, i1, i2 }] = value; else SetElementAt(ElementIndex(3, i0, i1, i2, 0), value); }
    }

    /// <summary>Gets or sets the element at [i0, i1, i2, i3] of a rank-4 tensor.</summary>
    public T this[int i0, int i1, int i2, int i3]
    {
        get => this is SparseTensor<T> ? this[new[] { i0, i1, i2, i3 }] : ReadElementAt(ElementIndex(4, i0, i1, i2, i3));
        set { if (this is SparseTensor<T>) this[new[] { i0, i1, i2, i3 }] = value; else SetElementAt(ElementIndex(4, i0, i1, i2, i3), value); }
    }

    /// <summary>Materializes, validates rank and bounds, and returns the storage index (offset + strides).</summary>
    private int ElementIndex(int rank, int i0, int i1, int i2, int i3)
    {
        EnsureMaterialized();
        ThrowIfSparse("Item");
        if (_shape.Length != rank)
            throw new ArgumentException("Number of indices must match the tensor's rank.");
        int idx = _storageOffset;
        idx += CheckedAxis(0, i0) * _strides[0];
        idx += CheckedAxis(1, i1) * _strides[1];
        if (rank > 2) idx += CheckedAxis(2, i2) * _strides[2];
        if (rank > 3) idx += CheckedAxis(3, i3) * _strides[3];
        return idx;
    }

    private int CheckedAxis(int axis, int index)
    {
        if ((uint)index >= (uint)_shape[axis])
            throw new ArgumentOutOfRangeException("indices", $"Index {axis} is out of range.");
        return index;
    }

    /// <summary>
    /// Reads _data AFTER the index is computed: ElementIndex materializes a dropped streaming weight, which replaces
    /// _data, so `_data[ElementIndex(...)]` (field loaded first) would read the stale, empty storage.
    /// </summary>
    private T ReadElementAt(int storageIndex) => _data[storageIndex];

    /// <summary>Element write with the params indexer's ownership, read-only-alias and version semantics.</summary>
    private void SetElementAt(int storageIndex, T value)
    {
        EnsureOwnedForWrite();
        using var storageKeep1 = new KeepAliveScope(_storage);
        _storage.WriteElementUnreported(storageIndex, value);
        IncrementVersion();
    }

    /// <summary>
    /// Returns an enumerator that iterates through all elements in the tensor.
    /// </summary>
    /// <returns>An enumerator for the tensor's elements.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method allows you to loop through all values in the tensor
    /// one by one, regardless of its shape. This is useful when you want to process each element
    /// without worrying about the tensor's dimensions.
    ///
    /// For example, you can use it in a foreach loop:
    /// <code>
    /// foreach (var value in myTensor)
    /// {
    ///     // Process each value
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    [MethodImpl(Hot)]
    public IEnumerator<T> GetEnumerator()
    {
        // View-safe: iterate logical elements via GetFlat, not raw storage
        for (int i = 0; i < Length; i++)
            yield return GetFlat(i);
    }

    /// <summary>
    /// Returns an enumerator that iterates through all elements in the tensor.
    /// </summary>
    /// <returns>An enumerator for the tensor's elements.</returns>
    IEnumerator IEnumerable.GetEnumerator()
    {
        return GetEnumerator();
    }

    /// <summary>
    /// Converts a multi-dimensional tensor into a one-dimensional vector by placing all elements in a single row.
    /// </summary>
    /// <returns>A vector containing all elements of the tensor in row-major order.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Flattening a tensor means converting it from a multi-dimensional structure
    /// into a 1D structure (a single line of values). This method takes all the values from your tensor
    /// and puts them into a vector (a one-dimensional array), reading in row-major order.
    /// </para>
    /// <para>
    /// For example, if you have a 2ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â2 ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â 2 tensor:
    /// [[[1, 2], [3, 4]],
    ///  [[5, 6], [7, 8]]]
    /// The flattened vector would be: [1, 2, 3, 4, 5, 6, 7, 8]
    /// </para>
    /// <para>
    /// This is commonly used in machine learning when you need to feed a multi-dimensional structure 
    /// (like an image or a 3D volume) into an algorithm that only accepts 1D inputs.
    /// </para>
    /// </remarks>
    public Vector<T> ToVector()
    {
        if (!IsSparse)
        {
            // Dense storage: one row-major bulk copy (a memmove when contiguous) instead of a per-element
            // multi-index read, which costs a residency check per element on large outputs such as logits.
            var dense = new Vector<T>(Length, skipZeroInit: true);
            using var keepDense = new KeepAliveScope(dense);
            CopyTo(dense.AsWritableSpanUnmarked());
            return dense;
        }

        var vector = new Vector<T>(this.Length);
        int index = 0;

        // Use a recursive helper method to traverse all dimensions
        FlattenHelper(new int[Shape.Length], 0, ref index, vector);

        return vector;
    }

    /// <summary>
    /// Converts the tensor to a different numeric type (precision casting).
    /// </summary>
    /// <typeparam name="TOut">The target numeric type to convert to.</typeparam>
    /// <returns>A new tensor with the same shape but elements converted to the target type.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method converts all values in the tensor from one numeric type to another.
    /// This is essential for mixed-precision training where we need to convert between:
    /// - float (32-bit) and Half (16-bit) for memory efficiency
    /// - Half (16-bit) and double (64-bit) for numerical stability
    ///
    /// For example:
    /// - Converting from float to Half reduces memory usage by 50%
    /// - Converting from Half to float allows more precise accumulation
    /// - Converting from Half to double provides maximum numerical precision
    ///
    /// In mixed-precision training:
    /// - Forward/backward passes often use FP16 (Half) for speed
    /// - Gradient accumulation uses FP32 (float) for stability
    /// - Master weights are kept in FP32
    /// </para>
    /// <para><b>Technical Details:</b> The conversion uses the INumericOperations interface to handle
    /// type conversions. The specific conversion path depends on the source and target types:
    /// - Half ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ float: Lossless, expands precision
    /// - float ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ Half: May lose precision and overflow
    /// - float ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ double: Lossless, expands precision
    /// - double ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ float: May lose precision
    /// </para>
    /// </remarks>
    /// <example>
    /// <code>
    /// // Convert FP32 tensor to FP16 for forward pass
    /// Tensor&lt;float&gt; weights = new Tensor&lt;float&gt;([100, 50]);
    /// Tensor&lt;Half&gt; weightsHalf = weights.Cast&lt;Half&gt;();
    ///
    /// // Convert FP16 gradients back to FP32 for accumulation
    /// Tensor&lt;Half&gt; gradientsHalf = layer.Backward(outputGradient);
    /// Tensor&lt;float&gt; gradients = gradientsHalf.Cast&lt;float&gt;();
    /// </code>
    /// </example>
    public Tensor<TOut> Cast<TOut>()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use

        // The loop below reads _data[0..Length), which is this tensor's elements only for a realized, dense,
        // zero-offset row-major layout. A pending lazy result is realized first, and a narrowed, sliced or permuted
        // view is cast through its contiguous copy: reading the backing storage from index 0 converted the wrong
        // elements while every shape still matched.
        EnsureMaterialized();
        if (!IsSparse && (!IsContiguous || _storageOffset != 0))
            return Contiguous().Cast<TOut>();

        var sourceOps = MathHelper.GetNumericOperations<T>();
        var targetOps = MathHelper.GetNumericOperations<TOut>();

        // Create output tensor with same shape
        var resultData = new Vector<TOut>(this.Length);

        // Convert each element
        for (int i = 0; i < this.Length; i++)
        {
            T sourceValue = _data[i];

            // Use the precision conversion methods in INumericOperations
            // Determine the most efficient conversion path
            if (typeof(T) == typeof(TOut))
            {
                // Same type, just copy (this shouldn't normally happen, but handle it)
                resultData[i] = (TOut)(object)sourceValue!;
            }
            else if (typeof(TOut) == typeof(float))
            {
                // Convert to float
                float floatValue = sourceOps.ToFloat(sourceValue);
                resultData[i] = (TOut)(object)floatValue;
            }
            else if (typeof(TOut) == typeof(Half))
            {
                // Convert to Half
                Half halfValue = sourceOps.ToHalf(sourceValue);
                resultData[i] = (TOut)(object)halfValue;
            }
            else if (typeof(TOut) == typeof(double))
            {
                // Convert to double
                double doubleValue = sourceOps.ToDouble(sourceValue);
                resultData[i] = (TOut)(object)doubleValue;
            }
            // Target type is not float/Half/double, check source type for efficient conversion
            else if (typeof(T) == typeof(float))
            {
                // Source is float, convert to target
                float floatValue = (float)(object)sourceValue!;
                resultData[i] = targetOps.FromFloat(floatValue);
            }
            else if (typeof(T) == typeof(Half))
            {
                // Source is Half, convert to target
                Half halfValue = (Half)(object)sourceValue!;
                resultData[i] = targetOps.FromHalf(halfValue);
            }
            else if (typeof(T) == typeof(double))
            {
                // Source is double, preserve precision by converting directly
                double doubleValue = (double)(object)sourceValue!;
                resultData[i] = targetOps.FromDouble(doubleValue);
            }
            else
            {
                // Fallback: convert through double as intermediate type
                double intermediate = sourceOps.ToDouble(sourceValue);
                resultData[i] = targetOps.FromDouble(intermediate);
            }
        }

        return new Tensor<TOut>(this._shape, resultData);
    }

    /// <summary>
    /// Extracts a sub-tensor by fixing the first N dimensions to specific indices.
    /// </summary>
    /// <param name="indices">The indices to fix for the first dimensions.</param>
    /// <returns>A tensor with reduced dimensionality.</returns>
    /// <exception cref="ArgumentException">Thrown when the number of indices exceeds tensor dimensions.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Think of a tensor as a multi-dimensional array. This method allows you to "slice" the tensor
    /// by fixing some of its dimensions to specific values. For example, if you have a 3D tensor representing a video
    /// (width x height x time), fixing the time dimension to a specific value would give you a single 2D frame from that video.
    /// The indices parameter specifies which values to fix for each dimension, starting from the first dimension.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public Tensor<T> SubTensor(params int[] indices)
    {
        if (indices.Length > Rank)
            throw new ArgumentException("Number of indices exceeds tensor dimensions.");

        // Validate against the original leading dimensions before constructing any view. This
        // keeps failures atomic: a later invalid index cannot leave a partially-built view chain
        // (and its storage refcounts / graph nodes) behind.
        for (int i = 0; i < indices.Length; i++)
        {
            if (indices[i] < 0 || indices[i] >= _shape[i])
                throw new ArgumentOutOfRangeException(nameof(indices),
                    $"Index {indices[i]} is out of range for dimension {i} with size {_shape[i]}.");
        }

        // Express a leading-dimension sub-tensor as a chain of axis-zero views.
        // Besides sharing storage, this gives each removed dimension the exact
        // slice-scatter backward in eager and compiled training.
        Tensor<T> result = this;
        for (int i = 0; i < indices.Length; i++)
        {
            result = result.GetSliceAlongDimension(indices[i], 0);
        }

        return result;
    }

    /// <summary>
    /// Sets a sub-tensor at the specified indices.
    /// </summary>
    /// <param name="indices">The starting indices for the sub-tensor.</param>
    /// <param name="subTensor">The sub-tensor to insert.</param>
    /// <exception cref="ArgumentException">Thrown when indices length doesn't match sub-tensor rank.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method lets you replace a portion of your tensor with another smaller tensor.
    /// Think of it like pasting a small image into a specific location of a larger image. The indices parameter
    /// specifies where in the larger tensor you want to place the smaller one.</para>
    /// <para>This method replaces a portion of the tensor with the provided sub-tensor.</para>
    /// </remarks>
    public void SetSubTensor(int[] indices, Tensor<T> subTensor)
    {
        // indices.Length specifies how many dimensions to fix
        // subTensor.Rank is the remaining dimensions
        // Together they must equal the parent tensor's rank
        if (indices.Length + subTensor.Rank != Rank)
            throw new ArgumentException($"Number of indices ({indices.Length}) plus sub-tensor rank ({subTensor.Rank}) must equal tensor rank ({Rank}).");

        int[] currentIndices = new int[Rank];
        Array.Copy(indices, currentIndices, indices.Length);

        SetSubTensorRecursive(subTensor, currentIndices, 0);
    }

    /// <summary>
    /// Creates a tensor with random values of the specified dimensions.
    /// </summary>
    /// <param name="dimensions">The dimensions of the tensor to create.</param>
    /// <returns>A new tensor filled with random values between 0 and 1.</returns>
    /// <exception cref="ArgumentException">Thrown when dimensions are null or empty.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a new tensor with the specified shape and fills it with random values
    /// between 0 and 1. Random initialization is a common practice in machine learning to give the algorithm
    /// a starting point before training. The dimensions parameter determines the shape of the tensor - for example,
    /// [3,4] would create a 3x4 matrix (2D tensor), while [2,3,4] would create a 3D tensor.</para>
    /// </remarks>
    public static Tensor<T> CreateRandom(params int[] dimensions)
    {
        if (dimensions == null || dimensions.Length == 0)
            throw new ArgumentException("Dimensions cannot be null or empty.", nameof(dimensions));

        // Route through the engine which has GPU dispatch when a GPU engine is active
        return Engines.AiDotNetEngine.Current.TensorRandomUniform<T>(dimensions);
    }

    /// <summary>
    /// Creates a tensor with random values using the specified random number generator.
    /// </summary>
    /// <param name="random">The random number generator to use. Pass a seeded Random for reproducible results.</param>
    /// <param name="dimensions">The dimensions of the tensor to create.</param>
    /// <returns>A new tensor filled with random values between 0 and 1.</returns>
    /// <exception cref="ArgumentException">Thrown when dimensions are null or empty.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This overload lets you control the random number generator used for initialization.
    /// By passing a seeded Random (e.g., <c>new Random(42)</c>), you get reproducible results — the same seed
    /// always produces the same tensor values. This is essential for:
    /// - Reproducible experiments and testing
    /// - Debugging neural network training
    /// - Ensuring consistent model initialization across runs
    /// </para>
    /// </remarks>
    public static Tensor<T> CreateRandom(Random random, params int[] dimensions)
    {
        if (random == null)
            throw new ArgumentNullException(nameof(random));
        if (dimensions == null || dimensions.Length == 0)
            throw new ArgumentException("Dimensions cannot be null or empty.", nameof(dimensions));

        var tensor = new Tensor<T>(dimensions);
        var numOps = MathHelper.GetNumericOperations<T>();

        for (int i = 0; i < tensor.Length; i++)
        {
            tensor._data[i] = numOps.FromDouble(random.NextDouble());
        }

        return tensor;
    }

    /// <summary>
    /// Creates a tensor filled with ones with the specified dimensions.
    /// </summary>
    /// <param name="dimensions">An array specifying the size of each dimension.</param>
    /// <returns>A new tensor filled with ones.</returns>
    /// <exception cref="ArgumentException">Thrown when dimensions are null or empty.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a tensor where every element is 1.
    /// Ones tensors are commonly used in neural networks for:
    /// - Creating mask tensors
    /// - Computing (1 - x) operations in gating mechanisms
    /// - Bias initialization
    /// </para>
    /// </remarks>
    public static Tensor<T> CreateOnes(params int[] dimensions)
    {
        if (dimensions == null || dimensions.Length == 0)
            throw new ArgumentException("Dimensions cannot be null or empty.", nameof(dimensions));

        return CreateDefault(dimensions, _numOps.One);
    }

    /// <summary>
    /// Creates a tensor filled with zeros with the specified dimensions.
    /// </summary>
    /// <param name="dimensions">An array specifying the size of each dimension.</param>
    /// <returns>A new tensor filled with zeros.</returns>
    /// <exception cref="ArgumentException">Thrown when dimensions are null or empty.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a tensor where every element is 0.
    /// Zero tensors are commonly used in neural networks for:
    /// - Initializing accumulators
    /// - Padding operations
    /// - Creating empty output tensors before filling them
    /// </para>
    /// </remarks>
    public static Tensor<T> CreateZeros(params int[] dimensions)
    {
        if (dimensions == null || dimensions.Length == 0)
            throw new ArgumentException("Dimensions cannot be null or empty.", nameof(dimensions));

        return CreateDefault(dimensions, _numOps.Zero);
    }

    /// <summary>
    /// Creates an identity matrix as a 2D tensor.
    /// </summary>
    /// <param name="size">The size of the square identity matrix.</param>
    /// <returns>A new 2D tensor representing an identity matrix.</returns>
    /// <exception cref="ArgumentException">Thrown when size is less than 1.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> An identity matrix is a square matrix with 1s on the diagonal
    /// and 0s everywhere else. When you multiply any matrix by the identity matrix, you get
    /// the original matrix back - it's like multiplying by 1 for numbers.
    /// 
    /// For example, a 3x3 identity matrix looks like:
    /// [[1, 0, 0],
    ///  [0, 1, 0],
    ///  [0, 0, 1]]
    /// 
    /// Identity matrices are used in:
    /// - Neural network weight initialization
    /// - Skip connections and residual networks
    /// - Regularization terms
    /// </para>
    /// </remarks>
    [MethodImpl(Hot)]
    public static Tensor<T> CreateIdentity(int size)
    {
        if (size < 1)
            throw new ArgumentException("Size must be at least 1.", nameof(size));

        var tensor = new Tensor<T>([size, size]);

        // Fill with zeros first (default), then set diagonal to 1
        for (int i = 0; i < size; i++)
        {
            tensor[i, i] = _numOps.One;
        }

        return tensor;
    }

    /// <summary>
    /// Gets the complex value from a tensor at the specified index.
    /// </summary>
    /// <param name="tensor">The tensor to retrieve the value from.</param>
    /// <param name="index">The index of the value to retrieve.</param>
    /// <returns>The value at the specified index as a complex number.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Complex numbers have two parts: a real part and an imaginary part.
    /// This method retrieves a value from the tensor and converts it to a complex number.
    /// If the value is already a complex number, it's returned as is.
    /// If not, it creates a complex number where the real part is the original value and the imaginary part is zero.
    /// Complex numbers are used in many advanced AI algorithms, especially those involving signal processing or quantum computing.</para>
    /// </remarks>
    public static Complex<T> GetComplex(Tensor<T> tensor, int index)
    {
        var value = tensor[index];

        // If the value is already a Complex<T>, return it
        if (value is Complex<T> complex)
        {
            return complex;
        }

        // Otherwise, create a new Complex<T> with the value as the real part
        // and zero as the imaginary part
        return new Complex<T>(value, _numOps.Zero);
    }

    /// <summary>
    /// Performs element-wise subtraction with another tensor.
    /// </summary>
    /// <param name="other">The tensor to subtract.</param>
    /// <returns>A new tensor containing the element-wise difference.</returns>
    /// <exception cref="ArgumentException">Thrown when tensors have different shapes.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method subtracts each element in the second tensor from the corresponding 
    /// element in the first tensor. Both tensors must have exactly the same shape.</para>
    /// 
    /// <para>For example, if you have tensor A with values [[1,2],[3,4]] and tensor B with values [[5,6],[7,8]],
    /// the result will be [[-4,-4],[-4,-4]] (each element of A minus the corresponding element of B).</para>
    /// 
    /// <para>This creates a new tensor and doesn't modify the original tensors.</para>
    /// </remarks>
    public Tensor<T> ElementwiseSubtract(Tensor<T> other)
    {
        return AiDotNetEngine.Current.TensorSubtract(this, other);
    }

    /// <summary>
    /// Adds a vector to the last dimension of a 3D tensor.
    /// </summary>
    /// <param name="vector">The vector to add.</param>
    /// <returns>A new tensor containing the result of the addition.</returns>
    /// <exception cref="ArgumentException">Thrown when tensor rank is not 3 or vector length doesn't match the last dimension.</exception>
    /// <remarks>
    /// This method is specifically designed for 3D tensors and adds the vector to each slice along the last dimension.
    /// </remarks>
    public Tensor<T> Add(Vector<T> vector)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        // Support both 2D and 3D tensors
        // For 2D: [batch, features] + [features] -> broadcasts vector across batch
        // For 3D: [batch, seq, features] + [features] -> broadcasts vector across batch and seq
        EnsureMaterialized();
        if (this.Rank == 2)
        {
            if (this._shape[1] != vector.Length)
                throw new ArgumentException($"Vector length ({vector.Length}) must match the last dimension of the tensor ({this._shape[1]}).");

            var result = TensorAllocator.Rent<T>(this._shape);
            int rowLength = this._shape[1];
            // Use vectorized Add for each row (5-15x faster with AVX2)
            var srcSpan = _data.AsSpan();
            var destSpan = result._data.AsWritableSpan();
            for (int i = 0; i < this._shape[0]; i++)
            {
                int offset = i * rowLength;
                var sourceRow = srcSpan.Slice(offset, rowLength);
                var destRow = destSpan.Slice(offset, rowLength);
                using var vectorKeep1 = new KeepAliveScope(vector);
                _numOps.Add(sourceRow, vector.AsSpanUnmarked(), destRow);
            }
            return result;
        }
        else if (this.Rank == 3)
        {
            if (this._shape[2] != vector.Length)
                throw new ArgumentException($"Vector length ({vector.Length}) must match the last dimension of the tensor ({this._shape[2]}).");

            var result = TensorAllocator.Rent<T>(this._shape);
            int lastDimLength = this._shape[2];
            int sliceSize = this._shape[1] * this._shape[2];
            // Use vectorized Add for each row in the last dimension (5-15x faster with AVX2)
            var srcSpan = _data.AsSpan();
            var destSpan = result._data.AsWritableSpan();
            for (int i = 0; i < this._shape[0]; i++)
            {
                for (int j = 0; j < this._shape[1]; j++)
                {
                    int offset = i * sliceSize + j * lastDimLength;
                    var sourceSlice = srcSpan.Slice(offset, lastDimLength);
                    var destSlice = destSpan.Slice(offset, lastDimLength);
                    using var vectorKeep2 = new KeepAliveScope(vector);
                    _numOps.Add(sourceSlice, vector.AsSpanUnmarked(), destSlice);
                }
            }
            return result;
        }
        else
        {
            throw new ArgumentException($"Add(Vector) is only supported for 2D and 3D tensors. Got rank {this.Rank}.");
        }
    }

    /// <summary>
    /// Sets a slice of the tensor at the specified index along the first dimension.
    /// </summary>
    /// <param name="index">The index along the first dimension.</param>
    /// <param name="slice">The tensor slice to set.</param>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when the index is out of range.</exception>
    /// <exception cref="TensorShapeMismatchException">Thrown when the slice shape doesn't match the expected shape.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method lets you replace a portion of your tensor with new values.
    /// 
    /// Imagine a 3D tensor as a stack of 2D matrices. Using SetSlice(2, newMatrix) would replace
    /// the 3rd matrix in the stack with your new matrix. The new matrix must have the same shape
    /// as the slice you're replacing.
    /// 
    /// For example, if you have a tensor with shape [4, 5, 6]:
    /// - It contains 4 slices, each with shape [5, 6]
    /// - SetSlice(2, newSlice) would replace the 3rd slice (index 2)
    /// - The newSlice must have shape [5, 6] to fit correctly
    /// </para>
    /// </remarks>
    public void SetSlice(int index, Tensor<T> slice)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        ThrowIfSparse();
        EnsureMaterialized();
        slice.EnsureMaterialized();
        if (index < 0 || index >= Shape[0])
        {
            throw new ArgumentOutOfRangeException(nameof(index));
        }

        // TensorValidator.ValidateShape(slice, [.._shape.Skip(1)]);

        int sliceSize = slice.Length;
        int offset = index * sliceSize;

        // Use vectorized Copy operation for SIMD acceleration (5-15x faster with AVX2)
        // Use internal AsWritableSpan to get writable span - do NOT use implicit T[] conversion
        var destSpan = _data.AsWritableSpan().Slice(offset, sliceSize);
        _numOps.Copy(slice._data.AsSpan(), destSpan);
    }

    /// <summary>
    /// Computes the dot product of this tensor with another tensor.
    /// </summary>
    /// <param name="other">The other tensor.</param>
    /// <returns>The scalar dot product result.</returns>
    /// <exception cref="ArgumentException">Thrown when tensors have different shapes.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> The dot product is a way to multiply two tensors together to get a single number.
    /// It works by multiplying corresponding elements and then adding all those products together.</para>
    /// 
    /// <para>For example, if you have two tensors [1,2,3] and [4,5,6], the dot product would be:
    /// (1ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â4) + (2ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â5) + (3ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â6) = 4 + 10 + 18 = 32</para>
    /// 
    /// <para>Both tensors must have identical shapes for this operation.</para>
    /// </remarks>
    public T DotProduct(Tensor<T> other)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (!ShapeEquals(_shape, other._shape))
            throw new ArgumentException("Tensors must have the same shape for dot product.");

        EnsureMaterialized();
        other.EnsureMaterialized();
        // Use vectorized Dot product for SIMD acceleration (10-15x faster with AVX2)
        return _numOps.Dot(_data.AsSpan(), other._data.AsSpan());
    }

    /// <summary>
    /// Fills the entire tensor with a specified value.
    /// </summary>
    /// <param name="value">The value to fill the tensor with.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method replaces all elements in the tensor with the same value.
    /// It's like painting all cells in a spreadsheet with the same color.</para>
    /// <para><b>Performance:</b> Uses vectorized Fill operation for SIMD acceleration (5-15x faster with AVX2).</para>
    /// </remarks>
    public void Fill(T value)
    {
        ThrowIfSparse();
        EnsureMaterialized();
        EnsureOwnedForWrite();
        // Only this tensor's elements. Filling the whole data vector also overwrote every other view of the storage
        // (a row of a matrix filled the matrix), and a strided view filled the elements between its own.
        if (IsContiguous)
        {
            _numOps.Fill(AsWritableSpan(), value);
        }
        else
        {
            FillStridedElements(value);   // one ownership check (above) and one version bump (below), not one per element
        }
        IncrementVersion();
        UniformFillValue = _numOps.ToDouble(value);
    }

    /// <summary>
    /// Recursively sets values from a sub-tensor into this tensor at the specified position.
    /// </summary>
    /// <param name="subTensor">The smaller tensor whose values will be copied into this tensor.</param>
    /// <param name="indices">The current position in this tensor where values should be placed.</param>
    /// <param name="dimension">The current dimension being processed in the recursion.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is a helper method that works through each dimension of the sub-tensor
    /// one by one, copying its values to the correct positions in the larger tensor.</para>
    /// 
    /// <para>Think of it like placing a small sticker (sub-tensor) onto the correct position of a larger
    /// sheet of paper (the main tensor). The indices tell us where to start placing the sticker,
    /// and this method makes sure each part of the sticker goes to the right spot.</para>
    /// 
    /// <para>The recursion works by:
    /// 1. If we've processed all dimensions, copy the single value
    /// 2. Otherwise, loop through the current dimension and recursively process the next dimension</para>
    /// </remarks>
    [MethodImpl(Hot)]
    private void SetSubTensorRecursive(Tensor<T> subTensor, int[] indices, int dimension)
    {
        if (dimension == subTensor.Rank)
        {
            this[indices] = subTensor._data[0];
            return;
        }

        for (int i = 0; i < subTensor._shape[dimension]; i++)
        {
            indices[indices.Length - subTensor.Rank + dimension] = i;
            SetSubTensorRecursive(subTensor, indices, dimension + 1);
        }
    }

    /// <summary>
    /// Extracts a slice along the first dimension of the tensor.
    /// </summary>
    /// <param name="index">The index to slice at.</param>
    /// <returns>A tensor with one fewer dimension than the original.</returns>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when the index is out of range.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Think of a tensor as a multi-dimensional array. If you have a 3D tensor 
    /// (like a cube of numbers), slicing it at a specific index along the first dimension gives you a 2D tensor 
    /// (like a single sheet from that cube). This method lets you extract that sheet.</para>
    /// <para>This method reduces the dimensionality of the tensor by fixing the first dimension
    /// to the specified index. For example, slicing a 3D tensor gives a 2D tensor.</para>
    /// </remarks>
    public Tensor<T> Slice(int index)
    {
        ThrowIfSparse();
        if (Rank == 0)
            throw new InvalidOperationException("Cannot slice a scalar (rank-0) tensor.");

        // Slicing axis 0 is identical to GetSliceAlongDimension(index, 0). Delegate so
        // both public entry points (Slice/GetSlice and GetSliceAlongDimension) share the
        // same autodiff-aware path; otherwise Slice/GetSlice would silently drop gradients
        // under an active GradientTape while GetSliceAlongDimension records them.
        return GetSliceAlongDimension(index, 0);
    }

    /// <summary>
    /// Scales the tensor by multiplying each element by a factor.
    /// </summary>
    /// <param name="factor">The scaling factor.</param>
    /// <returns>A new tensor with scaled values.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Scaling a tensor means multiplying every number in it by the same value.
    /// For example, scaling [1,2,3] by 2 gives you [2,4,6].</para>
    ///
    /// <para>This method creates a new tensor and does not modify the original.</para>
    /// <para><b>Performance:</b> Uses vectorized MultiplyScalar operation for SIMD acceleration (5-15x faster with AVX2).</para>
    /// </remarks>
    public Tensor<T> Scale(T factor)
    {
        var src = IsContiguous ? this : Contiguous();
        var result = TensorAllocator.Rent<T>(this._shape);
        using var srcKeep1 = new KeepAliveScope(src);
        _numOps.MultiplyScalar(src.AsSpanUnmarked(), factor, result._data.AsWritableSpan());
        return result;
    }

    /// <summary>
    /// Helper method for flattening a multi-dimensional tensor into a one-dimensional vector.
    /// </summary>
    /// <param name="indices">An array to keep track of the current position in the tensor.</param>
    /// <param name="dimension">The current dimension being processed.</param>
    /// <param name="index">A reference to the current index in the output vector.</param>
    /// <param name="vector">The output vector to store the flattened tensor.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method uses recursion to navigate through all dimensions of the tensor.
    /// Recursion means the method calls itself, each time moving deeper into the tensor's structure.
    /// </para>
    /// <para>
    /// Here's how it works:
    /// 1. If we've reached the deepest level (all dimensions processed), we add the current element to the vector.
    /// 2. If not, we loop through the current dimension and recursively process the next dimension.
    /// 3. This continues until all elements have been added to the vector in the correct order.
    /// </para>
    /// <para>
    /// This approach allows us to flatten tensors of any number of dimensions, making it very flexible.
    /// </para>
    /// </remarks>
    [MethodImpl(Hot)]
    private void FlattenHelper(int[] indices, int dimension, ref int index, Vector<T> vector)
    {
        if (dimension == Shape.Length)
        {
            // We've reached the deepest level, add the element to the vector
            vector[index++] = this[indices];
        }
        else
        {
            // Recursively traverse the current dimension
            for (int i = 0; i < Shape[dimension]; i++)
            {
                indices[dimension] = i;
                FlattenHelper(indices, dimension + 1, ref index, vector);
            }
        }
    }

    /// <summary>
    /// Stacks multiple tensors along the specified axis.
    /// </summary>
    /// <param name="tensors">The array of tensors to stack.</param>
    /// <param name="axis">The axis along which to stack the tensors.</param>
    /// <returns>A new tensor with an additional dimension.</returns>
    /// <exception cref="ArgumentException">Thrown when tensors have different shapes or the axis is invalid.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Stacking tensors is like putting sheets of paper on top of each other to make a stack.
    /// The "axis" parameter tells the method which direction to stack them.</para>
    /// 
    /// <para>For example:
    /// - If you have three 2ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â3 tensors (like three rectangular sheets of paper) and stack them with axis=0,
    ///   you'll get a 3ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â2 ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â 3 tensor (like a stack of three sheets).
    /// - If you stack them with axis=1, you'll get a 2ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â3 ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â 3 tensor (like sheets arranged side by side).
    /// - If you stack them with axis=2, you'll get a 2ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â3 ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â 3 tensor (like sheets arranged in a grid).</para>
    /// 
    /// <para>All input tensors must have the same shape. The resulting tensor will have rank+1 dimensions.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public static Tensor<T> Stack(Tensor<T>[] tensors, int axis = 0)
    {
        if (tensors == null || tensors.Length == 0)
            throw new ArgumentException("At least one tensor must be provided for stacking.");

        int rank = tensors[0].Rank;
        if (axis < 0 || axis > rank)
            throw new ArgumentException($"Invalid axis. Must be between 0 and {rank}.");

        // Validate that all tensors have the same shape
        for (int i = 1; i < tensors.Length; i++)
        {
            if (!ShapeEquals(tensors[i]._shape, tensors[0]._shape))
                throw new ArgumentException("All tensors must have the same shape for stacking.");
        }

        // Calculate the new shape
        int[] newShape = new int[rank + 1];
        int shapeIndex = 0;
        for (int i = 0; i <= rank; i++)
        {
            if (i == axis)
            {
                newShape[i] = tensors.Length;
            }
            else
            {
                newShape[i] = tensors[0]._shape[shapeIndex];
                shapeIndex++;
            }
        }

        // Create the new tensor
        Tensor<T> result = new Tensor<T>(newShape);

        // Copy data from input tensors to the result tensor
        int[] indices = new int[rank + 1];
        for (int i = 0; i < tensors.Length; i++)
        {
            indices[axis] = i;
            CopyTensorToStack(tensors[i], result, indices, axis);
        }

        return result;
    }

    /// <summary>
    /// Transposes the tensor by rearranging its dimensions according to the specified permutation.
    /// </summary>
    /// <param name="permutation">An array specifying the new order of dimensions.</param>
    /// <returns>A new tensor with rearranged dimensions.</returns>
    /// <exception cref="ArgumentException">
    /// Thrown when the permutation array length doesn't match the tensor rank or contains invalid values.
    /// </exception>
    /// <remarks>
    /// <b>For Beginners:</b> Transposing a tensor means rearranging its dimensions.
    /// 
    /// For example, with a 2D tensor (matrix), transposing swaps rows and columns.
    /// For higher-dimensional tensors, you can specify exactly how you want to rearrange the dimensions.
    /// 
    /// The permutation array indicates the new positions of each dimension:
    /// - For a 3D tensor with shape [2,3,4], a permutation [2,0,1] would result in a tensor with shape [4,2,3]
    /// - The value at position i in the permutation array indicates which dimension of the original tensor
    ///   should be placed at position i in the result
    /// </remarks>
    [MethodImpl(Hot)]
    public Tensor<T> Transpose(int[] permutation)
    {
        ThrowIfSparse();
        if (permutation.Length != Rank)
            throw new ArgumentException("Permutation array length must match tensor rank.");

        // Validate permutation is a valid bijection [0..Rank).
        // Uses bitmask for Rank <= 31, bool[] fallback for higher ranks.
        if (Rank <= 31)
        {
            int seen = 0;
            for (int i = 0; i < Rank; i++)
            {
                int p = permutation[i];
                if (p < 0 || p >= Rank || (seen & (1 << p)) != 0)
                    throw new ArgumentException("Invalid permutation array.");
                seen |= (1 << p);
            }
        }
        else
        {
            var seen = new bool[Rank];
            for (int i = 0; i < Rank; i++)
            {
                int p = permutation[i];
                if (p < 0 || p >= Rank || seen[p])
                    throw new ArgumentException("Invalid permutation array.");
                seen[p] = true;
            }
        }

        // O(1) view: permute shape and strides, share storage. Zero data movement.
        var newShape = new int[Rank];
        var newStrides = new int[Rank];
        for (int i = 0; i < Rank; i++)
        {
            newShape[i] = _shape[permutation[i]];
            newStrides[i] = _strides[permutation[i]];
        }

        return FinalizePermuteView(
            CreateStorageView(newShape, newStrides, _storageOffset),
            permutation);
    }

    /// <summary>
    /// Subtracts another tensor from this tensor element-wise.
    /// </summary>
    /// <param name="other">The tensor to subtract.</param>
    /// <returns>A new tensor containing the result of the subtraction.</returns>
    /// <exception cref="ArgumentException">Thrown when tensors have different shapes.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method subtracts each element in the "other" tensor from the corresponding element 
    /// in this tensor.</para>
    /// 
    /// <para>For example, if tensor A is [[5, 6], [7, 8]] and tensor B is [[1, 2], [3, 4]], then A.Subtract(B) would result 
    /// in [[4, 4], [4, 4]].</para>
    /// 
    /// <para>Both tensors must have identical shapes for this operation to work.</para>
    /// </remarks>
    public Tensor<T> Subtract(Tensor<T> other)
    {
        return AiDotNetEngine.Current.TensorSubtract(this, other);
    }

    /// <summary>
    /// Subtracts another tensor from this tensor in-place, modifying this tensor.
    /// </summary>
    /// <param name="other">The tensor to subtract.</param>
    /// <exception cref="ArgumentException">Thrown when tensors have different shapes.</exception>
    /// <remarks>
    /// <para><b>Performance:</b> Zero-allocation SIMD-accelerated subtraction.</para>
    /// </remarks>
    public void SubtractInPlace(Tensor<T> other)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (!ShapeEquals(_shape, other._shape))
            throw new ArgumentException("Tensors must have the same shape for subtraction.");

        EnsureMaterialized();
        other.EnsureMaterialized();
        _numOps.Subtract(_data.AsSpan(), other._data.AsSpan(), _data.AsWritableSpan());
    }

    /// <summary>
    /// Computes the sum of tensor elements along specified axes.
    /// </summary>
    /// <param name="axes">The axes along which to sum. If null or empty, sums all elements.</param>
    /// <returns>A new tensor containing the sum results.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method adds up values along specific dimensions of your tensor.</para>
    /// 
    /// <para>Think of a tensor as a multi-dimensional array. For example, a 2D tensor is like a table with rows and columns:</para>
    /// <para>- Summing along axis 0 (rows) would give you the total for each column</para>
    /// <para>- Summing along axis 1 (columns) would give you the total for each row</para>
    /// 
    /// <para>If you don't specify any axes, it will simply add up all numbers in the tensor and return a single value.</para>
    /// 
    /// <para>This is useful for calculating totals or averages across specific dimensions of your data.</para>
    /// </remarks>
    public Tensor<T> Sum(int[]? axes = null)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        EnsureMaterialized();
        if (axes == null || axes.Length == 0)
        {
            // Sum all elements using vectorized Sum operation for SIMD acceleration (5-15x faster with AVX2)
            T sum = _numOps.Sum(_data.AsSpan());
            return new Tensor<T>([1], new Vector<T>([sum]));
        }

        axes = [.. axes.OrderBy(x => x)];
        int[] newShape = new int[Rank - axes.Length];
        int newIndex = 0;

        for (int i = 0; i < Rank; i++)
        {
            if (!axes.Contains(i))
            {
                newShape[newIndex++] = Shape[i];
            }
        }

        var result = new Tensor<T>(newShape);

        // Fast path: contiguous source with at least one surviving dim. The
        // recursive fallback below allocates a `new int[result.Rank]` and does
        // two multi-dim indexer round-trips PLUS an axes.Contains() scan FOR
        // EVERY ELEMENT — for a [1,64,224,224] gradient reduced over {0,2,3}
        // (every conv bias / BatchNorm / broadcast backward) that is 3.2M heap
        // allocations + millions of virtual dispatches per reduction, which
        // profiled as ~40% of a ResNet CPU train step. This path walks the flat
        // row-major backing once with a reused odometer, advancing the output
        // flat index incrementally (no per-element allocation, no indexer, no
        // Contains). Accumulation order is identical to SumRecursive (source
        // row-major, innermost dim fastest), so results are bit-identical.
        int rank = Rank;
        int outRank = newShape.Length;
        // Every axis named (a loss written ReduceSum(x, {0, 1, 2, 3})): the rank-0 result is one running sum in
        // source row-major order, as the recursive fallback accumulates it, so the result is bit-identical. The
        // fallback allocated an index array and made two indexer round-trips per element: 31 ms for 512K floats.
        if (outRank == 0 && IsContiguous && _storageOffset == 0
            && (typeof(T) == typeof(float) || typeof(T) == typeof(double)))
        {
            if (typeof(T) == typeof(float))
            {
                var s = (float[])(object)ReadOnlyKernelArray.Of(ReadFlattened());
                float acc = 0f;
                for (int i = 0, n = Length; i < n; i++) acc += s[i];
                ((float[])(object)result.GetDataArray())[0] = acc;
            }
            else
            {
                var s = (double[])(object)ReadOnlyKernelArray.Of(ReadFlattened());
                double acc = 0d;
                for (int i = 0, n = Length; i < n; i++) acc += s[i];
                ((double[])(object)result.GetDataArray())[0] = acc;
            }
            return result;
        }
        if (IsContiguous && _storageOffset == 0 && outRank > 0)
        {
            // Row-major strides of the output shape.
            var outStrides = new int[outRank];
            int strideAcc = 1;
            for (int i = outRank - 1; i >= 0; i--) { outStrides[i] = strideAcc; strideAcc *= newShape[i]; }

            // Per-source-dim contribution to the output flat index: a reduced
            // dim contributes 0 (it collapses), a surviving dim contributes its
            // output stride. Surviving dims keep their original relative order,
            // matching how newShape was built above.
            var outStrideForDim = new int[rank];
            int oi = 0;
            for (int d = 0; d < rank; d++)
            {
                bool reduced = false;
                for (int a = 0; a < axes.Length; a++) { if (axes[a] == d) { reduced = true; break; } }
                outStrideForDim[d] = reduced ? 0 : outStrides[oi++];
            }

            var coord = new int[rank];
            int len = Length;
            int outFlat = 0;

            // Keep-one-axis reduction (every conv/BatchNorm bias gradient: [N, C, H, W] summed over {0, 2, 3}):
            // each output sums `outer` contiguous runs of `inner` elements, so parallelise over the kept axis.
            // Each output still accumulates its elements in source row-major order, exactly as the odometer
            // below does, so results are bit-identical; the odometer walked ~1M elements on one thread.
            if (outRank == 1 && (typeof(T) == typeof(float) || typeof(T) == typeof(double)))
            {
                int keep = 0;
                while (outStrideForDim[keep] == 0) keep++;
                int outer = 1, inner = 1, kept = _shape[keep];
                for (int d = 0; d < keep; d++) outer *= _shape[d];
                for (int d = keep + 1; d < rank; d++) inner *= _shape[d];
                if (typeof(T) == typeof(float))
                {
                    var s = (float[])(object)ReadOnlyKernelArray.Of(ReadFlattened());
                    using var rLease = result.LeaseArray();
                    var r = (float[])(object)rLease.Array;
                    CpuParallelSettings.ParallelForOrSerial(0, kept, len, c =>
                    {
                        float acc = 0f;
                        for (int o = 0; o < outer; o++)
                        {
                            int run = (o * kept + c) * inner;
                            for (int j = 0; j < inner; j++) acc += s[run + j];
                        }
                        r[c] = acc;
                    });
                }
                else
                {
                    var s = (double[])(object)ReadOnlyKernelArray.Of(ReadFlattened());
                    using var rLease = result.LeaseArray();
                    var r = (double[])(object)rLease.Array;
                    CpuParallelSettings.ParallelForOrSerial(0, kept, len, c =>
                    {
                        double acc = 0d;
                        for (int o = 0; o < outer; o++)
                        {
                            int run = (o * kept + c) * inner;
                            for (int j = 0; j < inner; j++) acc += s[run + j];
                        }
                        r[c] = acc;
                    });
                }
                return result;
            }

            // Typed fast paths: read the raw backing array (offset-adjusted) and
            // accumulate with the native operator — no INumericOperations virtual
            // dispatch. float/double cover the overwhelmingly common training dtypes.
            if (typeof(T) == typeof(float))
            {
                var s = (float[])(object)ReadOnlyKernelArray.Of(ReadFlattened());
                using var rLease = result.LeaseArray();
                var r = (float[])(object)rLease.Array;
                for (int i = 0; i < len; i++)
                {
                    r[outFlat] += s[i];
                    for (int d = rank - 1; d >= 0; d--)
                    {
                        coord[d]++; outFlat += outStrideForDim[d];
                        if (coord[d] < _shape[d]) break;
                        coord[d] = 0; outFlat -= outStrideForDim[d] * _shape[d];
                    }
                }
                return result;
            }
            if (typeof(T) == typeof(double))
            {
                var s = (double[])(object)ReadOnlyKernelArray.Of(ReadFlattened());
                using var rLease = result.LeaseArray();
                var r = (double[])(object)rLease.Array;
                for (int i = 0; i < len; i++)
                {
                    r[outFlat] += s[i];
                    for (int d = rank - 1; d >= 0; d--)
                    {
                        coord[d]++; outFlat += outStrideForDim[d];
                        if (coord[d] < _shape[d]) break;
                        coord[d] = 0; outFlat -= outStrideForDim[d] * _shape[d];
                    }
                }
                return result;
            }

            // Generic T: still allocation-free / indexer-free; only Add is virtual.
            var src = AsSpan();
            using var rArrLease = result.LeaseArray();
            var rArr = rArrLease.Array;
            for (int i = 0; i < len; i++)
            {
                rArr[outFlat] = _numOps.Add(rArr[outFlat], src[i]);
                for (int d = rank - 1; d >= 0; d--)
                {
                    coord[d]++; outFlat += outStrideForDim[d];
                    if (coord[d] < _shape[d]) break;
                    coord[d] = 0; outFlat -= outStrideForDim[d] * _shape[d];
                }
            }
            return result;
        }

        int[] indices = new int[Rank];
        SumRecursive(result, axes, indices, 0);

        return result;
    }

    /// <summary>
    /// Gets a slice of the tensor's data as a vector.
    /// </summary>
    /// <param name="start">The starting index in the flattened data.</param>
    /// <param name="length">The number of elements to include in the slice.</param>
    /// <returns>A vector containing the requested slice of data.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method extracts a portion of the tensor's data as a simple vector.
    /// It works directly with the flattened (one-dimensional) representation of the tensor.
    /// 
    /// Think of it like cutting out a section from the tensor's internal storage.
    /// This is useful when you need to access a continuous segment of the tensor's data
    /// without worrying about its multi-dimensional structure.
    /// </para>
    /// </remarks>
    public Vector<T> GetSlice(int start, int length)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        ThrowIfSparse();
        EnsureMaterialized();
        if (start < 0 || start >= _data.Length)
            throw new ArgumentOutOfRangeException(nameof(start), "Start index must be within bounds of the tensor data.");
        if (length < 0 || start + length > _data.Length)
            throw new ArgumentOutOfRangeException(nameof(length), "Length must not exceed remaining elements from start.");

        var result = new Vector<T>(length);
        var sourceSpan = _data.AsSpan().Slice(start, length);
        using var destSpanLease = result.LeaseWritable();
        var destSpan = destSpanLease.Span;
        _numOps.Copy(sourceSpan, destSpan);
        return result;
    }

    /// <summary>
    /// Finds the maximum value in the tensor and its corresponding index.
    /// </summary>
    /// <returns>
    /// A tuple containing the maximum value and its index in the flattened tensor.
    /// </returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method finds the largest value in your tensor and tells you where it is.</para>
    /// 
    /// <para>It returns two pieces of information:
    /// 1. The maximum value itself
    /// 2. The position (index) where that value is located</para>
    /// 
    /// <para>The position is given as a "flat index," which means the tensor is treated as if it were
    /// a single long list of values, regardless of its original dimensions.</para>
    /// 
    /// <para>For example, in a tensor of test scores, this could help you find the highest score
    /// and which test it was from.</para>
    /// </remarks>
    public (T maxVal, int maxIndex) Max()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        ThrowIfSparse();
        EnsureMaterialized();
        // Use vectorized Max to find the value quickly (5-15x faster with AVX2)
        T maxVal = _numOps.Max(_data.AsSpan());

        // Find the index of the max value (requires linear scan)
        int maxIndex = 0;
        for (int i = 0; i < _data.Length; i++)
        {
            if (_numOps.Equals(_data[i], maxVal))
            {
                maxIndex = i;
                break;
            }
        }

        return (maxVal, maxIndex);
    }

    /// <summary>
    /// Creates a new tensor with the same data but a different shape.
    /// </summary>
    /// <param name="newShape">The new shape for the tensor.</param>
    /// <returns>A new tensor with the specified shape containing the same data.</returns>
    /// <exception cref="ArgumentException">
    /// Thrown when the total number of elements in the new shape doesn't match the original tensor.
    /// </exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method changes how your data is organized without changing the actual values.</para>
    /// 
    /// <para>Think of it like rearranging items in a container - the items stay the same, but their organization changes.
    /// The total number of elements must remain the same.</para>
    /// 
    /// <para>For example, you could reshape a 4ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â3 tensor (4 rows, 3 columns) into a 2ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â6 tensor (2 rows, 6 columns).
    /// Both shapes contain exactly 12 elements.</para>
    /// 
    /// <para>This is useful when you need to transform your data to fit a specific algorithm's requirements
    /// or to view the same data from a different perspective.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public Tensor<T> Reshape(params int[] newShape)
    {
        ThrowIfSparse();
        int newTotal = 1;
        for (int i = 0; i < newShape.Length; i++)
            newTotal *= newShape[i];

        if (newTotal != Length)
            throw new ArgumentException(
                $"Cannot reshape tensor with {Length} elements to shape [{string.Join(", ", newShape)}] ({newTotal} elements).");

        if (IsContiguous)
        {
            // O(1) view: same storage, new shape, row-major strides, same offset.
            // Guaranteed zero-copy for contiguous tensors (PyTorch can't always guarantee this).
            var newStrides = ComputeRowMajorStrides(newShape);
            return FinalizeReshapeLikeView(
                CreateStorageView(newShape, newStrides, _storageOffset),
                "Reshape");
        }

        // Non-contiguous input: Contiguous() records the storage-materialization edge and the
        // recursive call records exactly one metadata reshape. Do not finalize again here—the
        // former double-finalization replaced the inner GradFn and duplicated the lazy graph.
        return Contiguous().Reshape(newShape);
    }

    /// <summary>
    /// Helper method for recursively computing sums along specified axes.
    /// </summary>
    /// <param name="input">The input tensor.</param>
    /// <param name="result">The result tensor.</param>
    /// <param name="axes">The axes along which to sum.</param>
    /// <param name="indices">Current indices being processed.</param>
    /// <param name="depth">Current recursion depth.</param>
    /// <param name="currentSum">Running sum at the current position.</param>
    /// <remarks>
    /// <para>This is an internal helper method used by the Sum method to perform the actual summation.</para>
    /// 
    /// <para><b>For Beginners:</b> This method uses recursion (a technique where a function calls itself) 
    /// to navigate through all the elements of a multi-dimensional tensor and calculate sums along 
    /// specified dimensions. You don't need to call this method directly - it's used internally by 
    /// the Sum method.</para>
    /// </remarks>
    private void SumRecursive(Tensor<T> result, int[] axes, int[] indices, int depth)
    {
        if (depth == Rank)
        {
            // All indices are now set — read the actual tensor value and accumulate
            // into the result at the position determined by non-axis indices.
            // Previously, the value was read at intermediate axis levels where deeper
            // indices hadn't been set yet, producing wrong results for multi-axis reduction.
            T value = this[indices];
            int[] resultIndices = new int[result.Rank];
            int resultIndex = 0;
            for (int i = 0; i < Rank; i++)
            {
                if (!axes.Contains(i))
                {
                    resultIndices[resultIndex++] = indices[i];
                }
            }
            result[resultIndices] = _numOps.Add(result[resultIndices], value);
            return;
        }

        for (int i = 0; i < Shape[depth]; i++)
        {
            indices[depth] = i;
            SumRecursive(result, axes, indices, depth + 1);
        }
    }

    /// <summary>
    /// Multiplies all elements in the tensor by a scalar value.
    /// </summary>
    /// <param name="scalar">The scalar value to multiply by.</param>
    /// <returns>A new tensor with all elements multiplied by the scalar.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method multiplies every value in your tensor by a single number.</para>
    /// 
    /// <para>A "scalar" is just a fancy word for a single number (as opposed to a vector, matrix, or tensor).</para>
    /// 
    /// <para>For example, if you have a tensor of measurements in inches and want to convert to centimeters,
    /// you could multiply by 2.54 (since 1 inch = 2.54 cm).</para>
    /// 
    /// <para>This is useful for scaling, normalizing, or converting units in your data. It's like
    /// adjusting the volume on a stereo - one control affects all the sound.</para>
    /// </remarks>
    public Tensor<T> Multiply(T scalar)
    {
        return AiDotNetEngine.Current.TensorMultiplyScalar(this, scalar);
    }

    /// <summary>
    /// Multiplies this tensor by a scalar value in-place.
    /// </summary>
    /// <param name="scalar">The scalar value to multiply by.</param>
    /// <remarks>
    /// <para><b>Performance:</b> Zero-allocation SIMD-accelerated multiplication.</para>
    /// </remarks>
    public void MultiplyInPlace(T scalar)
    {
        if (IsContiguous)
        {
            _numOps.MultiplyScalar(AsSpan(), scalar, AsWritableSpan());
        }
        else
        {
            // View-safe: materialize, multiply, copy back
            var contiguous = Contiguous();
            _numOps.MultiplyScalar(contiguous._data.AsSpan(), scalar, contiguous._data.AsWritableSpan());
            // Copy contiguous result back into this view's storage positions
            var src = contiguous._data.ReadMemory().Span;
            for (int i = 0; i < Length; i++)
            {
                SetFlat(i, src[i]);
            }
        }
    }

    /// <summary>
    /// Divides each element of this tensor by a scalar value.
    /// </summary>
    /// <param name="scalar">The scalar value to divide by.</param>
    /// <returns>A new tensor with each element divided by the scalar.</returns>
    /// <remarks>
    /// <para><b>Performance:</b> Uses SIMD-accelerated operations.</para>
    /// </remarks>
    public Tensor<T> Divide(T scalar)
    {
        return AiDotNetEngine.Current.TensorDivideScalar(this, scalar);
    }

    /// <summary>
    /// Divides each element of this tensor by a scalar value in-place.
    /// </summary>
    /// <param name="scalar">The scalar value to divide by.</param>
    /// <remarks>
    /// <para><b>Performance:</b> Zero-allocation SIMD-accelerated division.</para>
    /// </remarks>
    public void DivideInPlace(T scalar)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        EnsureMaterialized();
        _numOps.DivideScalar(_data.AsSpan(), scalar, _data.AsWritableSpan());
    }

    /// <summary>
    /// Multiplies a 3D tensor with a matrix along the last dimension.
    /// </summary>
    /// <param name="matrix">The matrix to multiply with the tensor.</param>
    /// <returns>A new tensor containing the result of the multiplication.</returns>
    /// <exception cref="ArgumentException">
    /// Thrown when the tensor is not 3D or when the matrix rows don't match the last dimension of the tensor.
    /// </exception>
    /// <remarks>
    /// <b>For Beginners:</b> This operation performs matrix multiplication between each 2D slice of the 3D tensor
    /// and the provided matrix. Think of it as applying the same transformation (represented by the matrix)
    /// to each 2D slice of your 3D data.
    /// 
    /// The resulting tensor will have the same first two dimensions as the original tensor,
    /// but the third dimension will match the number of columns in the matrix.
    /// </remarks>
    public Tensor<T> Multiply(Matrix<T> matrix)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (this.Rank != 3 || this._shape[2] != matrix.Rows)
            throw new ArgumentException("Matrix rows must match the last dimension of the tensor.");

        var result = new Tensor<T>([this._shape[0], this._shape[1], matrix.Columns]);
        int lastDim = this._shape[2];

        // Extract a row vector and matrix column for vectorized dot product
        T[] tensorRow = new T[lastDim];
        T[] matrixCol = new T[lastDim];

        for (int i = 0; i < this._shape[0]; i++)
        {
            for (int j = 0; j < this._shape[1]; j++)
            {
                // Extract tensor row [i,j,:] for this position
                int tensorOffset = (i * this._shape[1] + j) * lastDim;
                for (int l = 0; l < lastDim; l++)
                {
                    tensorRow[l] = _data[tensorOffset + l];
                }

                for (int k = 0; k < matrix.Columns; k++)
                {
                    // Extract matrix column [:, k]
                    for (int l = 0; l < lastDim; l++)
                    {
                        matrixCol[l] = matrix[l, k];
                    }

                    // Use vectorized Dot product for sum of element-wise products (10-15x faster with AVX2)
                    result[i, j, k] = _numOps.Dot(new ReadOnlySpan<T>(tensorRow), new ReadOnlySpan<T>(matrixCol));
                }
            }
        }

        return result;
    }

    /// <summary>
    /// Sets the values of a row in the tensor.
    /// </summary>
    /// <param name="rowIndex">The index of the row to set.</param>
    /// <param name="vector">The vector containing the values to set.</param>
    /// <exception cref="InvalidOperationException">
    /// Thrown when the tensor has fewer than 2 dimensions.
    /// </exception>
    /// <exception cref="ArgumentException">
    /// Thrown when the vector length doesn't match the second dimension of the tensor.
    /// </exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method replaces an entire row in your tensor with new values.</para>
    /// 
    /// <para>A tensor can be thought of as a multi-dimensional array. In a 2D tensor, each row represents 
    /// a horizontal line of data (going from left to right).</para>
    /// 
    /// <para>For example, if your tensor represents a dataset where each row is a data sample,
    /// this method would replace one sample with new data.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public void SetRow(int rowIndex, Vector<T> vector)
    {
        if (_shape.Length < 2)
            throw new InvalidOperationException("Tensor must have at least 2 dimensions to set a row.");

        if (vector.Length != Shape[1])
            throw new ArgumentException("Vector length must match the second dimension of the tensor.");

        for (int i = 0; i < vector.Length; i++)
        {
            this[rowIndex, i] = vector[i];
        }
    }

    /// <summary>
    /// Copies data from a source tensor into a destination tensor that is being constructed by the Stack operation.
    /// </summary>
    /// <param name="source">The tensor to copy data from.</param>
    /// <param name="destination">The tensor to copy data to.</param>
    /// <param name="destIndices">The current indices in the destination tensor where data should be placed.</param>
    /// <param name="stackAxis">The axis along which tensors are being stacked.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This helper method is used when combining multiple tensors into a single larger tensor.</para>
    /// 
    /// <para>When stacking tensors (like stacking sheets of paper), we need to carefully copy each value from 
    /// the original tensors to the correct position in the new combined tensor. This method handles that
    /// copying process by recursively traversing through all dimensions of the tensors.</para>
    /// 
    /// <para>For example, when stacking 3 images of size [28ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â28] along a new first dimension, 
    /// the result will be a tensor of shape [3ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â28 ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â 28].</para>
    /// </remarks>
    [MethodImpl(Hot)]
    private static void CopyTensorToStack(Tensor<T> source, Tensor<T> destination, int[] destIndices, int stackAxis)
    {
        int[] _sourceIndices = new int[source.Rank];

        [MethodImpl(Hot)]
        void CopyRecursive(int depth)
        {
            if (depth == source.Rank)
            {
                destination[destIndices] = source[_sourceIndices];
                return;
            }

            int destDepth = depth < stackAxis ? depth : depth + 1;
            for (int i = 0; i < source._shape[depth]; i++)
            {
                _sourceIndices[depth] = i;
                destIndices[destDepth] = i;
                CopyRecursive(depth + 1);
            }
        }

        CopyRecursive(0);
    }

    /// <summary>
    /// Extracts a sub-tensor from a 4D tensor (typically used for image data).
    /// </summary>
    /// <param name="batch">The batch index.</param>
    /// <param name="channel">The channel index.</param>
    /// <param name="startHeight">The starting height position.</param>
    /// <param name="startWidth">The starting width position.</param>
    /// <param name="height">The height of the sub-tensor to extract.</param>
    /// <param name="width">The width of the sub-tensor to extract.</param>
    /// <returns>A new tensor containing the extracted sub-region.</returns>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when any of the indices or dimensions are outside the valid range.
    /// </exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method extracts a smaller region from a 4D tensor, similar to cropping an image.</para>
    /// 
    /// <para>4D tensors are commonly used for image data, where:
    /// - The first dimension (batch) represents multiple images in a set
    /// - The second dimension (channel) represents color channels (like Red, Green, Blue)
    /// - The third and fourth dimensions (height, width) represent the image dimensions</para>
    /// 
    /// <para>For example, if you have a collection of color photos and want to extract just the faces from each photo,
    /// you could use this method to "crop" the relevant portion from each image.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public Tensor<T> GetSubTensor(int batch, int channel, int startHeight, int startWidth, int height, int width)
    {
        if (batch < 0 || batch >= Shape[0]) throw new ArgumentOutOfRangeException(nameof(batch));
        if (channel < 0 || channel >= Shape[1]) throw new ArgumentOutOfRangeException(nameof(channel));
        if (startHeight < 0 || startHeight + height > Shape[2]) throw new ArgumentOutOfRangeException(nameof(startHeight));
        if (startWidth < 0 || startWidth + width > Shape[3]) throw new ArgumentOutOfRangeException(nameof(startWidth));

        var subTensor = new Tensor<T>([1, 1, height, width]);

        for (int h = 0; h < height; h++)
        {
            for (int w = 0; w < width; w++)
            {
                subTensor[0, 0, h, w] = this[batch, channel, startHeight + h, startWidth + w];
            }
        }

        return subTensor;
    }

    /// <summary>
    /// Extracts a vector from the tensor at the specified index.
    /// </summary>
    /// <param name="index">The index of the vector to extract.</param>
    /// <returns>A vector containing the data at the specified index.</returns>
    /// <exception cref="InvalidOperationException">
    /// Thrown when the tensor has fewer than 2 dimensions.
    /// </exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method extracts a single row from your tensor as a vector.</para>
    /// 
    /// <para>Think of a tensor as a multi-dimensional table. If it's a 2D tensor (like a spreadsheet),
    /// this method would extract an entire row of data at the position you specify.</para>
    /// 
    /// <para>For example, in a dataset where each row represents a data sample (like information about 
    /// a person), this method would extract all the information for a single sample.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public Vector<T> GetVector(int index)
    {
        if (_shape.Length < 2)
            throw new InvalidOperationException("Tensor must have at least 2 dimensions to get a vector.");

        int vectorSize = Shape[1];
        var vector = new Vector<T>(vectorSize);
        for (int i = 0; i < vectorSize; i++)
        {
            vector[i] = this[index, i];
        }

        return vector;
    }

    /// <summary>
    /// Performs element-wise multiplication with broadcasting support.
    /// </summary>
    /// <param name="other">The tensor to multiply with.</param>
    /// <returns>A new tensor containing the element-wise product.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method multiplies each element in this tensor with the corresponding element in the other tensor.
    /// 
    /// Broadcasting allows tensors of different shapes to be multiplied together by automatically expanding
    /// smaller dimensions to match larger ones. For example, you can multiply a 3ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â4 tensor with a 1ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â4 tensor
    /// (which will be treated as if it were repeated 3 times).
    /// 
    /// This is particularly useful in machine learning when applying the same operation across multiple
    /// data points or features.
    /// </remarks>
    public Tensor<T> PointwiseMultiply(Tensor<T> other)
    {
        // Route through engine for SIMD performance + gradient tape recording
        return AiDotNetEngine.Current.TensorMultiply(this, other);
    }

    /// <summary>
    /// Performs matrix multiplication between two tensors with support for N-dimensional batched operations.
    /// </summary>
    /// <param name="other">The second tensor to multiply with.</param>
    /// <returns>A new tensor containing the result of the matrix multiplication.</returns>
    /// <exception cref="ArgumentException">
    /// Thrown when either tensor has fewer than 2 dimensions or when the inner dimensions don't match.
    /// </exception>
    /// <remarks>
    /// <para>
    /// This method supports both 2D matrix multiplication and N-dimensional batched matrix multiplication
    /// following NumPy-style broadcasting semantics. For tensors with shapes [..., M, K] and [..., K, N],
    /// the result has shape [..., M, N].
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Matrix multiplication is a fundamental operation in linear algebra and machine learning.
    /// </para>
    /// <para>
    /// For two matrices A and B to be multiplied:
    /// </para>
    /// <para>
    /// - The number of columns in A must equal the number of rows in B
    /// - The result will have dimensions: (rows of A) x (columns of B)
    /// </para>
    /// <para>
    /// For batched operations, shape [2, 3, 4] @ [2, 4, 5] results in [2, 3, 5].
    /// </para>
    /// <para>
    /// This is different from element-wise multiplication where corresponding elements are simply multiplied together.
    /// </para>
    /// </remarks>
    public Tensor<T> MatrixMultiply(Tensor<T> other)
    {
        // Route through engine for BLAS performance + gradient tape recording.
        // Engine.TensorMatMul handles all rank combinations and records on tape.
        return AiDotNetEngine.Current.TensorMatMul(this, other);
    }

    /// <summary>
    /// <summary>
    /// Generates all possible index combinations for iterating through a tensor.
    /// </summary>
    /// <returns>An enumerable sequence of index arrays, each representing a position in the tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a list of all possible positions (indices) in the tensor.
    /// Think of it as generating all possible coordinates to access each element in the tensor.</para>
    /// 
    /// <para>For example, in a 2ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â3 tensor, this would generate the coordinates: [0,0], [0,1], [0,2], [1,0], [1,1], [1,2].</para>
    /// 
    /// <para>This is primarily used internally to efficiently loop through all elements in a tensor.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    private IEnumerable<int[]> GetIndices()
    {
        int[] index = new int[this.Rank];
        int totalElements = this.Length;

        for (int i = 0; i < totalElements; i++)
        {
            yield return index;

            // Update index
            for (int j = this.Rank - 1; j >= 0; j--)
            {
                if (++index[j] < this._shape[j])
                    break;
                index[j] = 0;
            }
        }
    }

    /// <summary>
    /// Calculates the shape that results from broadcasting two tensors together.
    /// </summary>
    /// <param name="shape1">The shape of the first tensor.</param>
    /// <param name="shape2">The shape of the second tensor.</param>
    /// <returns>The resulting broadcast shape as an array of integers.</returns>
    /// <exception cref="ArgumentException">Thrown when the shapes cannot be broadcast together.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Broadcasting is a way to perform operations between tensors of different shapes.
    /// This method determines what shape will result when two tensors are combined.</para>
    /// 
    /// <para>The broadcasting rules are:</para>
    /// <list type="number">
    ///   <item>Start comparing dimensions from the right (last dimension)</item>
    ///   <item>Two dimensions are compatible when they are equal or one of them is 1</item>
    ///   <item>The output dimension will be the larger of the two input dimensions</item>
    /// </list>
    /// 
    /// <para>For example, broadcasting shapes [3,1,5] and [1,4,5] results in shape [3,4,5].</para>
    /// </remarks>
    /// <summary>
    /// SIMD inner kernel for the [N, M] + [M] bias-add fast path.
    /// Vector256 (AVX2) hot path processes 8 floats per iteration;
    /// Vector128 (SSE/NEON) fallback for narrower-vector hosts; scalar
    /// tail for the cols % vectorWidth remainder. The bias bf is read
    /// once per row's prologue for each vector lane (broadcast in
    /// register), cutting bias loads from O(N×M) to O(M).
    ///
    /// <para>#319: was a scalar loop. At ViT-Base shape [197, 768]
    /// this measured 711 µs/call before SIMD. The single-threaded
    /// SIMD body should be ~10× faster (memory-bandwidth bound).</para>
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static void BiasAddRowsFloatSimd(float[] af, float[] bf, float[] rf, int rows, int cols)
    {
        for (int r = 0; r < rows; r++)
        {
            int off = r * cols;
            int c = 0;
#if NET5_0_OR_GREATER
            if (Vector256.IsHardwareAccelerated && cols >= Vector256<float>.Count)
            {
                int vectorEnd = cols - (cols % Vector256<float>.Count);
                for (; c < vectorEnd; c += Vector256<float>.Count)
                {
                    var va = Vector256.LoadUnsafe(
                        ref MemoryMarshal.GetArrayDataReference(af), (nuint)(off + c));
                    var vb = Vector256.LoadUnsafe(
                        ref MemoryMarshal.GetArrayDataReference(bf), (nuint)c);
                    Vector256.Add(va, vb).StoreUnsafe(
                        ref MemoryMarshal.GetArrayDataReference(rf), (nuint)(off + c));
                }
            }
            else if (Vector128.IsHardwareAccelerated && cols >= Vector128<float>.Count)
            {
                int vectorEnd = cols - (cols % Vector128<float>.Count);
                for (; c < vectorEnd; c += Vector128<float>.Count)
                {
                    var va = Vector128.LoadUnsafe(
                        ref MemoryMarshal.GetArrayDataReference(af), (nuint)(off + c));
                    var vb = Vector128.LoadUnsafe(
                        ref MemoryMarshal.GetArrayDataReference(bf), (nuint)c);
                    Vector128.Add(va, vb).StoreUnsafe(
                        ref MemoryMarshal.GetArrayDataReference(rf), (nuint)(off + c));
                }
            }
#endif
            for (; c < cols; c++)
                rf[off + c] = af[off + c] + bf[c];
        }
    }

    [MethodImpl(Hot)]
    private static int[] GetBroadcastShape(int[] shape1, int[] shape2)
    {
        int maxRank = Math.Max(shape1.Length, shape2.Length);
        var broadcastShape = new int[maxRank];

        for (int i = 0; i < maxRank; i++)
        {
            int dim1 = i < shape1.Length ? shape1[shape1.Length - 1 - i] : 1;
            int dim2 = i < shape2.Length ? shape2[shape2.Length - 1 - i] : 1;

            if (dim1 == dim2 || dim1 == 1 || dim2 == 1)
            {
                // An extent of 1 stretches to the OTHER extent — including 0. Math.Max(dim1, dim2)
                // agrees with that for every pair of positive extents but turns (0, 1) into 1, which
                // sized [0,2,2,2] + [1,2,1,1] as eight elements drawn from an operand with none.
                broadcastShape[maxRank - 1 - i] = dim1 == 1 ? dim2 : dim1;
            }
            else
            {
                throw new ArgumentException(
                    $"Tensors with shapes [{string.Join(", ", shape1)}] and [{string.Join(", ", shape2)}] cannot be broadcast: dimension {maxRank - 1 - i} has sizes {dim1} and {dim2} (must be equal or one must be 1).");
            }
        }

        return broadcastShape;
    }

    /// <summary>
    /// Linear-span broadcast elementwise op. Replaces the previous
    /// <c>foreach (var index in result.GetIndices())</c> indexer-per-element
    /// loops that dominated broadcast wall clock at orders-of-magnitude slower
    /// than the engine fast path.
    /// <para>
    /// Walks <paramref name="result"/>'s span linearly and computes each
    /// operand's source offset from pre-computed broadcast strides — a stride
    /// of 0 on a broadcast axis means the operand is read from the same offset
    /// for every value of that axis. No per-element index array allocation, no
    /// indexer dispatch. Still scalar-per-element at the innermost level since
    /// the broadcast layout is general; when the pattern is "trailing-repeat"
    /// the engine's TensorBroadcast* fast path handles it via SIMD span ops
    /// before this is reached.
    /// </para>
    /// </summary>
    /// <summary>Element-wise binary operation kind for the broadcast fast path.</summary>
    internal enum BroadcastOp { Add, Subtract, Multiply, Divide }

    /// <summary>
    /// Writes <c>a op b</c> into <paramref name="result"/> using the coalescing SIMD kernel,
    /// consuming non-contiguous operands where they lie.
    /// </summary>
    /// <remarks>
    /// The engine's element-wise ops call this for their strided path. Walking operands element by
    /// element through <c>LogicalToStorageIndex</c> instead costs roughly 7x on a Conv+BN shape,
    /// which implicit broadcasting turned from a rare case into the common one.
    /// </remarks>
    internal static void ElementwiseInto(Tensor<T> a, Tensor<T> b, Tensor<T> result, BroadcastOp op)
    {
        ValidateBroadcastOperandShape(a._shape, result._shape, nameof(a));
        ValidateBroadcastOperandShape(b._shape, result._shape, nameof(b));
        BroadcastElementwise(a, b, result, result._shape, op);
    }

    [MethodImpl(Hot)]
    private static void ValidateBroadcastOperandShape(
        int[] operandShape, int[] resultShape, string operandName)
    {
        if (operandShape.Length > resultShape.Length)
        {
            throw new ArgumentException(
                $"Tensor with shape [{string.Join(", ", operandShape)}] cannot be broadcast to " +
                $"result shape [{string.Join(", ", resultShape)}]: operand rank exceeds result rank.",
                operandName);
        }

        int offset = resultShape.Length - operandShape.Length;
        for (int i = 0; i < operandShape.Length; i++)
        {
            int operandDim = operandShape[i];
            int resultDim = resultShape[offset + i];
            if (operandDim != 1 && operandDim != resultDim)
            {
                throw new ArgumentException(
                    $"Tensor with shape [{string.Join(", ", operandShape)}] cannot be broadcast to " +
                    $"result shape [{string.Join(", ", resultShape)}]: dimension {offset + i} has " +
                    $"sizes {operandDim} and {resultDim} (operand must equal result or be 1).",
                    operandName);
            }
        }
    }

    /// <summary>Result size from which <see cref="BroadcastElementwise"/> splits its outer loop across workers.</summary>
    private const int ParallelBroadcastMinElements = 1 << 16;

    [MethodImpl(Hot)]
    private static void BroadcastElementwise(
        Tensor<T> a, Tensor<T> b, Tensor<T> result, int[] broadcastShape, BroadcastOp op)
    {
        int maxRank = broadcastShape.Length;
        int aRank = a.Rank;
        int bRank = b.Rank;
        int aOff = maxRank - aRank;
        int bOff = maxRank - bRank;

        // Operands are addressed by explicit per-axis stride, so a non-contiguous view — a
        // transpose, a slice, or the stride-0 view ExpandTo returns — is consumed exactly where it
        // lies. Materializing here instead would turn every stretched operand into a full-size
        // temporary, which is precisely the cost broadcasting exists to avoid.
        //
        // Sparse is the one layout this walk cannot address, so it still densifies. Everything else
        // is handled by starting each operand's index at its own _storageOffset (rather than
        // forcing offset 0) and indexing the FULL backing span, since an arbitrary stride pattern
        // is not confined to the [offset, offset + Length) window a contiguous slice would occupy.
        var aSrc = a is SparseTensor<T> sparseA ? sparseA.ToDense() : a;
        var bSrc = b is SparseTensor<T> sparseB ? sparseB.ToDense() : b;
        aSrc.EnsureMaterialized();
        bSrc.EnsureMaterialized();
        ReadOnlySpan<T> aSpan = aSrc._data.AsSpan();
        ReadOnlySpan<T> bSpan = bSrc._data.AsSpan();
        var rSpan = result._data.AsWritableSpan();
        int aOrigin = aSrc._storageOffset;
        int bOrigin = bSrc._storageOffset;

        int total = result.Length;
        if (total == 0) return;
        if (maxRank == 0) { rSpan[0] = ApplyScalar(op, aSpan[aOrigin], bSpan[bOrigin]); return; }

        // Broadcast stride per axis: the operand's OWN stride for that axis, or 0 where the axis is
        // stretched (extent 1) or padded in by right-alignment.
        //
        // Reading the stored stride rather than re-deriving a row-major one is the whole point. A
        // derived stride describes the layout the operand WOULD have if it were freshly allocated;
        // for a transposed or sliced view that is not the layout it actually has, so the walk would
        // read the right memory in the wrong order and return numbers that look entirely reasonable.
        Span<int> aBroadStride = stackalloc int[maxRank];
        Span<int> bBroadStride = stackalloc int[maxRank];
        for (int i = 0; i < maxRank; i++)
        {
            int j = i - aOff;
            aBroadStride[i] = (j < 0 || aSrc._shape[j] == 1) ? 0 : aSrc._strides[j];
            int k = i - bOff;
            bBroadStride[i] = (k < 0 || bSrc._shape[k] == 1) ? 0 : bSrc._strides[k];
        }

        // Coalesce trailing dims into one vectorizable inner block. The
        // innermost result dim has result-stride 1; extend the block leftward
        // while BOTH operands keep a uniform per-element stride across it —
        // i.e. each operand is either fully contiguous (stride == running
        // inner length) or constant (stride 0, a broadcast axis). This turns a
        // BatchNorm-style [N,C,H,W] (op) [1,C,1,1] from a per-element
        // delegate+coordinate loop into one contiguous SIMD run per (n,c),
        // and a same-trailing-shape residual add into a single SIMD sweep.
        int innerLen = broadcastShape[maxRank - 1];
        int aStride = aBroadStride[maxRank - 1];
        int bStride = bBroadStride[maxRank - 1];
        int outerRank = maxRank - 1;
        for (int d = maxRank - 2; d >= 0; d--)
        {
            // A dim continues the inner block only if stepping it advances by exactly one whole
            // block at the operand's own per-element stride. With a derived row-major stride that
            // is always innerLen; with a real stride it scales by it.
            int expectedA = aStride == 0 ? 0 : aStride * innerLen;
            int expectedB = bStride == 0 ? 0 : bStride * innerLen;
            if (aBroadStride[d] == expectedA && bBroadStride[d] == expectedB)
            {
                innerLen *= broadcastShape[d];
                outerRank = d;
            }
            else break;
        }
        int outer = total / innerLen;

        // Outer loop walks the (few) non-coalesced leading dims; the inner
        // block is applied with SIMD (float/double) or a tight scalar+enum
        // loop (other T) — never a per-element Func<T,T,T> delegate.
        //
        // A large result whose inner block is short -- a per-row scalar such as [B,S,H,D] / [B,S,H,1], which
        // coalesces to D-long runs -- spends its time in this loop, so the outer range runs in parallel chunks.
        // Each output block is written by exactly one chunk; there is no reduction, so the result is identical.
        if (outer > 1 && (long)total >= ParallelBroadcastMinElements)
        {
            int[] shapeCopy = broadcastShape, aStrides = aBroadStride.ToArray(), bStrides = bBroadStride.ToArray();
            int oRank = outerRank, inner = innerLen, aS = aStride, bS = bStride;
            int chunks = Math.Min(outer, Helpers.CpuParallelSettings.MaxDegreeOfParallelism * 4);
            Helpers.CpuParallelSettings.ParallelForOrSerial(0, chunks, total, c =>
            {
                int o0 = (int)((long)outer * c / chunks), o1 = (int)((long)outer * (c + 1) / chunks);
                ReadOnlySpan<T> pa = aSrc._data.AsSpan(), pb = bSrc._data.AsSpan();
                var pr = result._data.AsWritableSpan();
                Span<int> cd = stackalloc int[shapeCopy.Length];
                for (int o = o0; o < o1; o++)
                {
                    int rem = o;
                    for (int d = oRank - 1; d >= 0; d--) { cd[d] = rem % shapeCopy[d]; rem /= shapeCopy[d]; }
                    int ab = aOrigin, bb = bOrigin;
                    for (int d = 0; d < oRank; d++) { ab += cd[d] * aStrides[d]; bb += cd[d] * bStrides[d]; }
                    ApplyInner(op, pr, o * inner, pa, ab, aS, pb, bb, bS, inner);
                }
            });
            return;
        }

        Span<int> coord = stackalloc int[maxRank];
        for (int o = 0; o < outer; o++)
        {
            int remaining = o;
            for (int d = outerRank - 1; d >= 0; d--)
            {
                coord[d] = remaining % broadcastShape[d];
                remaining /= broadcastShape[d];
            }
            int aBase = aOrigin, bBase = bOrigin;
            for (int d = 0; d < outerRank; d++)
            {
                aBase += coord[d] * aBroadStride[d];
                bBase += coord[d] * bBroadStride[d];
            }
            ApplyInner(op, rSpan, o * innerLen, aSpan, aBase, aStride, bSpan, bBase, bStride, innerLen);
        }
    }

    // _numOps is a protected static field on TensorBase<T>, so this static
    // helper reads it directly — no need to thread it through as a parameter.
    private static T ApplyScalar(BroadcastOp op, T x, T y)
        => op switch
        {
            BroadcastOp.Add => _numOps.Add(x, y),
            BroadcastOp.Subtract => _numOps.Subtract(x, y),
            BroadcastOp.Multiply => _numOps.Multiply(x, y),
            BroadcastOp.Divide => _numOps.Divide(x, y),
            _ => _numOps.Multiply(x, y),
        };

    private static void ValidateInnerBounds(
        int resultLength, int rBase,
        int aLength, int aBase, int aStride,
        int bLength, int bBase, int bStride,
        int len)
    {
        static bool Fits(int spanLength, int start, int stride, int count)
        {
            long end = (long)start + (long)(count - 1) * stride;
            return start >= 0 && start < spanLength && end >= 0 && end < spanLength;
        }

        if (!Fits(resultLength, rBase, 1, len))
            throw new ArgumentOutOfRangeException(nameof(rBase), "Inner result block exceeds its span.");
        if (!Fits(aLength, aBase, aStride, len))
            throw new ArgumentOutOfRangeException(nameof(aBase), "Inner left-operand block exceeds its span.");
        if (!Fits(bLength, bBase, bStride, len))
            throw new ArgumentOutOfRangeException(nameof(bBase), "Inner right-operand block exceeds its span.");
    }

#if NET6_0_OR_GREATER
    // Reinterprets a Span<T> as Span<TTo> after a runtime typeof(T)==typeof(TTo)
    // check. Tensor<T> is not struct-constrained (so MemoryMarshal.Cast is
    // unavailable), but Unsafe.As + CreateSpan carry no constraint.
    private static Span<TTo> ReinterpretSpan<TTo>(Span<T> s)
        => System.Runtime.InteropServices.MemoryMarshal.CreateSpan(
            ref System.Runtime.CompilerServices.Unsafe.As<T, TTo>(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(s)),
            s.Length);

    private static ReadOnlySpan<TTo> ReinterpretReadOnlySpan<TTo>(ReadOnlySpan<T> s)
        => System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(
            ref System.Runtime.CompilerServices.Unsafe.As<T, TTo>(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(s)),
            s.Length);
#endif

    // Applies the op over a contiguous inner block. aStride / bStride are each
    // 1 (operand advances element-by-element) or 0 (operand is constant across
    // the block — a broadcast axis). Dispatches to typed SIMD for float/double.
    [MethodImpl(Hot)]
    private static void ApplyInner(
        BroadcastOp op,
        Span<T> r, int rBase, ReadOnlySpan<T> a, int aBase, int aStride,
        ReadOnlySpan<T> b, int bBase, int bStride, int len)
    {
        if (len <= 0) return;
        ValidateInnerBounds(r.Length, rBase, a.Length, aBase, aStride,
            b.Length, bBase, bStride, len);

#if NET6_0_OR_GREATER
        // Tensor<T> is not struct-constrained, so MemoryMarshal.Cast<T,float>
        // is illegal here. After the runtime typeof check T IS float/double, so
        // reinterpret the span via Unsafe.As + CreateSpan (no struct constraint).
        if (typeof(T) == typeof(float))
        {
            ApplyInnerFloat(op,
                ReinterpretSpan<float>(r), rBase,
                ReinterpretReadOnlySpan<float>(a), aBase, aStride,
                ReinterpretReadOnlySpan<float>(b), bBase, bStride, len);
            return;
        }
        if (typeof(T) == typeof(double))
        {
            ApplyInnerDouble(op,
                ReinterpretSpan<double>(r), rBase,
                ReinterpretReadOnlySpan<double>(a), aBase, aStride,
                ReinterpretReadOnlySpan<double>(b), bBase, bStride, len);
            return;
        }
#endif
        // net471 (and non-float/double T): tight scalar+enum loop. Still avoids
        // the per-element Func<T,T,T> delegate and benefits from the collapsed
        // inner block (coordinate math runs per-block, not per-element).
        //
        // The multiply by stride is what makes an already-strided operand — a transpose or a slice
        // arriving unmaterialized — read correctly. Treating stride as merely zero-or-not would
        // walk it one element at a time in storage order and return plausible, wrong numbers.
        for (int i = 0; i < len; i++)
            r[rBase + i] = ApplyScalar(op, a[aBase + i * aStride], b[bBase + i * bStride]);
    }

#if NET6_0_OR_GREATER
    /// <remarks>
    /// Pointer-based rather than span-based. The span form cost two bounds-checked <c>Slice</c>
    /// calls and a <c>CopyTo</c> per vector, which measured 5.2 ms against a 1.8 ms contiguous add
    /// of the same size — a gap that only mattered once implicit broadcasting made this the path
    /// every stretched operand takes.
    /// </remarks>
    [MethodImpl(Hot)]
    private static unsafe void ApplyInnerFloat(BroadcastOp op,
        Span<float> r, int rBase, ReadOnlySpan<float> a, int aBase, int aStride,
        ReadOnlySpan<float> b, int bBase, int bStride, int len)
    {
        int w = System.Numerics.Vector<float>.Count;
        int i = 0;
        fixed (float* rp = r, ap = a, bp = b)
        {
            float* pr = rp + rBase, pa = ap + aBase, pb = bp + bBase;
        if (aStride == 1 && bStride == 1)
        {
            for (; i + w <= len; i += w)
            {
                var va = System.Runtime.CompilerServices.Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(pa + i);
                var vb = System.Runtime.CompilerServices.Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(pb + i);
                System.Runtime.CompilerServices.Unsafe.WriteUnaligned(pr + i, VecFloat(op, va, vb));
            }
            for (; i < len; i++) pr[i] = ScalarFloat(op, pa[i], pb[i]);
        }
        else if (aStride == 1 && bStride == 0)
        {
            float bs = *pb;
            var vb = new System.Numerics.Vector<float>(bs);
            for (; i + w <= len; i += w)
            {
                var va = System.Runtime.CompilerServices.Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(pa + i);
                System.Runtime.CompilerServices.Unsafe.WriteUnaligned(pr + i, VecFloat(op, va, vb));
            }
            for (; i < len; i++) pr[i] = ScalarFloat(op, pa[i], bs);
        }
        else if (aStride == 0 && bStride == 1)
        {
            float as0 = *pa;
            var va = new System.Numerics.Vector<float>(as0);
            for (; i + w <= len; i += w)
            {
                var vb = System.Runtime.CompilerServices.Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(pb + i);
                System.Runtime.CompilerServices.Unsafe.WriteUnaligned(pr + i, VecFloat(op, va, vb));
            }
            for (; i < len; i++) pr[i] = ScalarFloat(op, as0, pb[i]);
        }
        else if (aStride == 0 && bStride == 0)
        {
            new Span<float>(pr, len).Fill(ScalarFloat(op, *pa, *pb));
        }
        else
        {
            // Both operands strided by something other than 0 or 1 — a transposed or sliced view
            // consumed where it lies rather than materialized. Scalar on purpose: vectorizing this
            // needs gather, and the branches above already cover every layout that broadcasting
            // itself produces, so this runs only for genuinely non-unit-stride inputs.
            for (; i < len; i++)
                pr[i] = ScalarFloat(op, pa[i * aStride], pb[i * bStride]);
        }
        }
    }

    [MethodImpl(Hot)]
    private static unsafe void ApplyInnerDouble(BroadcastOp op,
        Span<double> r, int rBase, ReadOnlySpan<double> a, int aBase, int aStride,
        ReadOnlySpan<double> b, int bBase, int bStride, int len)
    {
        int w = System.Numerics.Vector<double>.Count;
        int i = 0;
        fixed (double* rp = r, ap = a, bp = b)
        {
            double* pr = rp + rBase, pa = ap + aBase, pb = bp + bBase;
        if (aStride == 1 && bStride == 1)
        {
            for (; i + w <= len; i += w)
            {
                var va = System.Runtime.CompilerServices.Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(pa + i);
                var vb = System.Runtime.CompilerServices.Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(pb + i);
                System.Runtime.CompilerServices.Unsafe.WriteUnaligned(pr + i, VecDouble(op, va, vb));
            }
            for (; i < len; i++) pr[i] = ScalarDouble(op, pa[i], pb[i]);
        }
        else if (aStride == 1 && bStride == 0)
        {
            double bs = *pb;
            var vb = new System.Numerics.Vector<double>(bs);
            for (; i + w <= len; i += w)
            {
                var va = System.Runtime.CompilerServices.Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(pa + i);
                System.Runtime.CompilerServices.Unsafe.WriteUnaligned(pr + i, VecDouble(op, va, vb));
            }
            for (; i < len; i++) pr[i] = ScalarDouble(op, pa[i], bs);
        }
        else if (aStride == 0 && bStride == 1)
        {
            double as0 = *pa;
            var va = new System.Numerics.Vector<double>(as0);
            for (; i + w <= len; i += w)
            {
                var vb = System.Runtime.CompilerServices.Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(pb + i);
                System.Runtime.CompilerServices.Unsafe.WriteUnaligned(pr + i, VecDouble(op, va, vb));
            }
            for (; i < len; i++) pr[i] = ScalarDouble(op, as0, pb[i]);
        }
        else if (aStride == 0 && bStride == 0)
        {
            new Span<double>(pr, len).Fill(ScalarDouble(op, *pa, *pb));
        }
        else
        {
            // See ApplyInnerFloat: general strided walk for operands consumed unmaterialized.
            for (; i < len; i++)
                pr[i] = ScalarDouble(op, pa[i * aStride], pb[i * bStride]);
        }
        }
    }

    private static System.Numerics.Vector<float> VecFloat(BroadcastOp op,
        System.Numerics.Vector<float> x, System.Numerics.Vector<float> y)
        => op switch
        {
            BroadcastOp.Add => x + y,
            BroadcastOp.Subtract => x - y,
            BroadcastOp.Multiply => x * y,
            BroadcastOp.Divide => x / y,
            _ => x * y,
        };

    private static System.Numerics.Vector<double> VecDouble(BroadcastOp op,
        System.Numerics.Vector<double> x, System.Numerics.Vector<double> y)
        => op switch
        {
            BroadcastOp.Add => x + y,
            BroadcastOp.Subtract => x - y,
            BroadcastOp.Multiply => x * y,
            BroadcastOp.Divide => x / y,
            _ => x * y,
        };

    private static float ScalarFloat(BroadcastOp op, float x, float y)
        => op switch { BroadcastOp.Add => x + y, BroadcastOp.Subtract => x - y, BroadcastOp.Multiply => x * y, BroadcastOp.Divide => x / y, _ => x * y };

    private static double ScalarDouble(BroadcastOp op, double x, double y)
        => op switch { BroadcastOp.Add => x + y, BroadcastOp.Subtract => x - y, BroadcastOp.Multiply => x * y, BroadcastOp.Divide => x / y, _ => x * y };
#endif

    /// <summary>
    /// Calculates the arithmetic mean (average) of all values in the tensor.
    /// </summary>
    /// <returns>The mean value of all elements in the tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method calculates the average of all values in your tensor.</para>
    /// 
    /// <para>It works by:
    /// 1. Adding up all the values in the tensor
    /// 2. Dividing the sum by the total number of values</para>
    /// 
    /// <para>The mean is a common statistical measure that represents the "center" or "typical value" of your data.</para>
    /// 
    /// <para>For example, if your tensor contains temperature readings over time, the mean would give you
    /// the average temperature for the entire period.</para>
    /// </remarks>
    public T Mean()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        EnsureMaterialized();
        // Use vectorized Sum for SIMD acceleration (8-12x speedup with AVX2)
        T sum = _numOps.Sum(_data.AsSpan());

        return _numOps.Divide(sum, _numOps.FromDouble(_data.Length));
    }

    /// <summary>
    /// Extracts a 2D slice from a 2D tensor.
    /// </summary>
    /// <param name="startRow">The starting row index (inclusive).</param>
    /// <param name="startCol">The starting column index (inclusive).</param>
    /// <param name="endRow">The ending row index (exclusive).</param>
    /// <param name="endCol">The ending column index (exclusive).</param>
    /// <returns>A new tensor containing the specified slice.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the tensor is not 2D.</exception>
    /// <exception cref="ArgumentException">Thrown when slice parameters are invalid.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method works only on 2D tensors (matrices) and extracts a rectangular region.
    /// Think of it like selecting a range of cells in a spreadsheet. The parameters define the top-left corner
    /// (startRow, startCol) and the bottom-right corner (endRow-1, endCol-1) of the selection.
    /// Note that the end indices are exclusive, meaning they point to the position just after the last element you want.</para>
    /// </remarks>
    public Tensor<T> Slice(int startRow, int startCol, int endRow, int endCol)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        ThrowIfSparse();
        if (this.Rank != 2)
        {
            throw new InvalidOperationException("This Slice method is only applicable for 2D tensors.");
        }

        if (startRow < 0 || startCol < 0 || endRow > this._shape[0] || endCol > this._shape[1] || startRow >= endRow || startCol >= endCol)
        {
            throw new ArgumentException("Invalid slice parameters.");
        }

        int newRows = endRow - startRow;
        int newCols = endCol - startCol;
        int[] newShape = [newRows, newCols];

        Tensor<T> result = new Tensor<T>(newShape);

        // Use vectorized Copy operation per row when slicing full width, otherwise element-by-element
        int sourceCols = this._shape[1];
        if (startCol == 0 && endCol == sourceCols)
        {
            // Full width slice - use vectorized Copy per row (5-10x faster)
            var srcSpan = _data.AsSpan();
            var destSpan = result._data.AsWritableSpan();
            for (int i = 0; i < newRows; i++)
            {
                int sourceOffset = (startRow + i) * sourceCols;
                int destOffset = i * newCols;
                _numOps.Copy(srcSpan.Slice(sourceOffset, newCols), destSpan.Slice(destOffset, newCols));
            }
        }
        else
        {
            // Partial width slice - must copy element by element
            for (int i = 0; i < newRows; i++)
            {
                for (int j = 0; j < newCols; j++)
                {
                    result[i, j] = this[startRow + i, startCol + j];
                }
            }
        }

        return result;
    }

    /// <summary>
    /// Converts a 2D tensor to a Matrix object.
    /// </summary>
    /// <returns>A Matrix object containing the same data as the tensor.</returns>
    /// <exception cref="InvalidOperationException">
    /// Thrown when the tensor is not 2-dimensional.
    /// </exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method allows you to convert a 2D tensor to a Matrix object,
    /// which might have specialized methods for matrix operations.</para>
    /// 
    /// <para>A 2D tensor and a matrix are conceptually the same thing - a rectangular grid of numbers.
    /// This method simply changes the representation from one class to another, making it easier to
    /// use matrix-specific operations if needed.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public Matrix<T> ToMatrix()
    {
        if (Rank != 2)
        {
            throw new InvalidOperationException("Tensor must be 2-dimensional to convert to Matrix.");
        }

        var matrix = new Matrix<T>(Shape[0], Shape[1]);
        for (int i = 0; i < Shape[0]; i++)
        {
            for (int j = 0; j < Shape[1]; j++)
            {
                matrix[i, j] = this[i, j];
            }
        }

        return matrix;
    }

    /// <summary>
    /// Retrieves the value at a specific position in the flattened tensor.
    /// </summary>
    /// <param name="flatIndex">The index in the flattened (1D) representation of the tensor.</param>
    /// <returns>The value at the specified flat index.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method lets you access a value using a single index number,
    /// even if your tensor has multiple dimensions.</para>
    /// 
    /// <para>Think of it as if all the values in your tensor were laid out in a single line,
    /// and you're picking one value from that line using its position number.</para>
    /// 
    /// <para>For example, in a 2ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â3 tensor (2 rows, 3 columns), the flat indices would map like this:
    /// [0,0]=0, [0,1]=1, [0,2]=2, [1,0]=3, [1,1]=4, [1,2]=5</para>
    /// 
    /// <para>So if you want the value at row 1, column 0, you could use either the multi-dimensional
    /// access with [1,0] or the flat index access with 3.</para>
    /// </remarks>
    public T GetFlatIndexValue(int flatIndex)
    {
        return GetFlat(flatIndex);
    }

    /// <summary>
    /// Converts a flat index to multi-dimensional indices based on the tensor's shape.
    /// </summary>
    /// <param name="flatIndex">The flat (linear) index to convert.</param>
    /// <param name="indices">Array to store the resulting multi-dimensional indices.</param>
    /// <remarks>
    /// <para>This is a helper method used internally for tensor operations.</para>
    /// 
    /// <para><b>For Beginners:</b> In a multi-dimensional tensor, we need to convert between a single 
    /// number (flat index) and multiple coordinates (like row, column, etc.). This method takes a 
    /// single number and calculates what position it corresponds to in each dimension of the tensor.</para>
    /// 
    /// <para>For example, in a 3ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â4 tensor, the flat index 5 would correspond to position [1,1] 
    /// (second row, second column).</para>
    /// </remarks>
    [MethodImpl(Hot)]
    private void GetIndicesFromFlatIndex(int flatIndex, int[] indices)
    {
        for (int i = Rank - 1; i >= 0; i--)
        {
            indices[i] = flatIndex % Shape[i];
            flatIndex /= Shape[i];
        }
    }

    /// <summary>
    /// Sets the value at the specified flat index in the tensor.
    /// </summary>
    /// <param name="flatIndex">The flat (linear) index into the tensor's data.</param>
    /// <param name="value">The value to set.</param>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when the flat index is out of range.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> A tensor can have multiple dimensions (like a cube or hypercube), 
    /// but internally it's stored as a one-dimensional array. The flat index treats the tensor as this 
    /// one-dimensional array, allowing you to access any element with a single number regardless of 
    /// the tensor's actual shape. Think of it as numbering all cells in a spreadsheet from 0 to N-1 
    /// in row-by-row order.</para>
    /// </remarks>
    public void SetFlatIndex(int flatIndex, T value)
    {
        SetFlat(flatIndex, value);
    }

    /// <summary>
    /// Sets the value at a specific position in the flattened tensor.
    /// </summary>
    /// <param name="flatIndex">The index in the flattened (1D) representation of the tensor.</param>
    /// <param name="value">The value to set at the specified position.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method lets you change a value using a single index number,
    /// even if your tensor has multiple dimensions.</para>
    /// 
    /// <para>Think of it as if all the values in your tensor were laid out in a single line,
    /// and you're changing one value in that line using its position number.</para>
    /// 
    /// <para>For example, in a 2ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â3 tensor (2 rows, 3 columns), the flat indices would map like this:
    /// [0,0]=0, [0,1]=1, [0,2]=2, [1,0]=3, [1,1]=4, [1,2]=5</para>
    /// 
    /// <para>So if you want to change the value at row 1, column 0, you could use either the multi-dimensional
    /// access with [1,0] or the flat index access with 3.</para>
    /// </remarks>
    public void SetFlatIndexValue(int flatIndex, T value)
    {
        SetFlat(flatIndex, value);
    }

    /// <summary>
    /// Retrieves a row vector from the tensor at the specified row index.
    /// </summary>
    /// <param name="rowIndex">The index of the row to retrieve.</param>
    /// <returns>A vector containing the values from the specified row.</returns>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when the row index is outside the valid range.
    /// </exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method extracts a single row from your tensor.</para>
    /// 
    /// <para>In a 2D tensor (like a table or spreadsheet), this would extract an entire row of data
    /// (a horizontal line going from left to right).</para>
    /// 
    /// <para>For example, in a dataset where each row represents a sample or observation,
    /// this method would extract all features for a single sample.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public Vector<T> GetRow(int rowIndex)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        EnsureMaterialized();
        if (rowIndex < 0 || rowIndex >= Shape[0])
        {
            throw new ArgumentOutOfRangeException(nameof(rowIndex), "Row index is out of range.");
        }

        int rowLength = 1;
        for (int i = 1; i < Shape.Length; i++)
        {
            rowLength *= Shape[i];
        }

        Vector<T> row = new Vector<T>(rowLength);
        int startIndex = rowIndex * rowLength;

        for (int i = 0; i < rowLength; i++)
        {
            row[i] = _data[startIndex + i];
        }

        return row;
    }

    /// <summary>
    /// Extracts a 1D vector along a specified axis, with all other dimensions fixed.
    /// </summary>
    /// <param name="axis">The axis (dimension) along which to extract the vector.</param>
    /// <param name="fixedIndices">Indices for all dimensions except the extraction axis.
    /// Must contain exactly (Rank - 1) values, in order, skipping the axis dimension.</param>
    /// <returns>A Vector&lt;T&gt; containing the extracted slice.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This extracts a 1D "line" from a multi-dimensional tensor.
    /// You specify which dimension to "walk along" and fix all the other dimensions.
    ///
    /// For example, in a 3D tensor with shape [batch, features, dims]:
    /// <code>
    /// // Extract all dims for batch 0, feature 3:
    /// var slice = tensor.GetVectorAlongAxis(2, 0, 3);
    /// // Extract all features for batch 0, dim 5:
    /// var slice2 = tensor.GetVectorAlongAxis(1, 0, 5);
    /// </code>
    /// </para>
    /// <para><b>Performance:</b> When the extraction axis is the last (innermost) dimension,
    /// the data is contiguous in memory and this uses a fast bulk copy. For other axes,
    /// elements are gathered with strided access.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public Vector<T> GetVectorAlongAxis(int axis, params int[] fixedIndices)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (axis < 0 || axis >= Rank)
            throw new ArgumentOutOfRangeException(nameof(axis),
                $"Axis {axis} is out of range for tensor with {Rank} dimensions.");
        if (fixedIndices.Length != Rank - 1)
            throw new ArgumentException(
                $"Expected {Rank - 1} fixed indices for a rank-{Rank} tensor, but got {fixedIndices.Length}.",
                nameof(fixedIndices));

        int axisSize = Shape[axis];

        // Compute strides
        int[] strides = new int[Rank];
        strides[Rank - 1] = 1;
        for (int d = Rank - 2; d >= 0; d--)
            strides[d] = strides[d + 1] * Shape[d + 1];

        // Compute base flat index from fixed indices
        int baseIndex = 0;
        int fi = 0;
        for (int d = 0; d < Rank; d++)
        {
            if (d == axis) continue;
            int idx = fixedIndices[fi++];
            if (idx < 0 || idx >= Shape[d])
                throw new ArgumentOutOfRangeException(nameof(fixedIndices),
                    $"Index {idx} is out of range for dimension {d} with size {Shape[d]}.");
            baseIndex += idx * strides[d];
        }

        int axisStride = strides[axis];

        // Fast path: if axis is the last dimension, data is contiguous
        if (axis == Rank - 1)
        {
            return GetSlice(baseIndex, axisSize);
        }

        // General path: gather strided elements
        var result = new Vector<T>(axisSize);
        var srcSpan = _data.AsSpan();
        for (int i = 0; i < axisSize; i++)
        {
            result[i] = srcSpan[baseIndex + i * axisStride];
        }
        return result;
    }

    /// <summary>
    /// Sets a 1D vector along a specified axis, with all other dimensions fixed.
    /// </summary>
    /// <param name="values">The vector of values to write.</param>
    /// <param name="axis">The axis (dimension) along which to write the vector.</param>
    /// <param name="fixedIndices">Indices for all dimensions except the target axis.
    /// Must contain exactly (Rank - 1) values, in order, skipping the axis dimension.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the counterpart to GetVectorAlongAxis - it writes
    /// a 1D vector back into the tensor at the specified position.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public void SetVectorAlongAxis(Vector<T> values, int axis, params int[] fixedIndices)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (axis < 0 || axis >= Rank)
            throw new ArgumentOutOfRangeException(nameof(axis),
                $"Axis {axis} is out of range for tensor with {Rank} dimensions.");
        if (fixedIndices.Length != Rank - 1)
            throw new ArgumentException(
                $"Expected {Rank - 1} fixed indices for a rank-{Rank} tensor, but got {fixedIndices.Length}.",
                nameof(fixedIndices));

        int axisSize = Shape[axis];
        if (values.Length != axisSize)
            throw new ArgumentException(
                $"Vector length {values.Length} does not match axis size {axisSize}.",
                nameof(values));

        // Compute strides
        int[] strides = new int[Rank];
        strides[Rank - 1] = 1;
        for (int d = Rank - 2; d >= 0; d--)
            strides[d] = strides[d + 1] * Shape[d + 1];

        // Compute base flat index from fixed indices (with bounds validation)
        int baseIndex = 0;
        int fi = 0;
        for (int d = 0; d < Rank; d++)
        {
            if (d == axis) continue;
            int idx = fixedIndices[fi++];
            if (idx < 0 || idx >= Shape[d])
                throw new ArgumentOutOfRangeException(nameof(fixedIndices),
                    $"Index {idx} is out of range for dimension {d} with size {Shape[d]}.");
            baseIndex += idx * strides[d];
        }

        int axisStride = strides[axis];

        // Fast path: contiguous write for last dimension
        if (axis == Rank - 1)
        {
            SetSlice(baseIndex, values);
            return;
        }

        // General path: scatter strided elements
        var destSpan = _data.AsWritableSpan();
        var srcSpan = values.AsSpan();
        for (int i = 0; i < axisSize; i++)
        {
            destSpan[baseIndex + i * axisStride] = srcSpan[i];
        }
    }

    /// <summary>
    /// Creates a tensor with all elements initialized to the specified value.
    /// </summary>
    /// <param name="shape">The shape of the tensor to create.</param>
    /// <param name="value">The value to fill the tensor with.</param>
    /// <returns>A new tensor filled with the specified value.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a new tensor where every element has the same value.</para>
    ///
    /// <para>For example, CreateDefault([2, 3], 1.0) would create a 2ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â3 tensor filled with the value 1.0, like this:
    /// [[1.0, 1.0, 1.0],
    ///  [1.0, 1.0, 1.0]]</para>
    /// 
    /// <para>This is useful when you need a starting tensor with a specific value, such as zeros or ones.</para>
    /// </remarks>
    public static Tensor<T> CreateDefault(int[] shape, T value)
    {
        var tensor = new Tensor<T>(shape);
        // Use vectorized Fill operation for SIMD acceleration (5-15x faster with AVX2)
        _numOps.Fill(tensor._data.AsWritableSpan(), value);

        return tensor;
    }

    /// <summary>
    /// Creates a GPU-resident tensor from an existing GPU buffer.
    /// The tensor's authoritative data is on the GPU — the CPU-side data is a zero-alloc
    /// placeholder until downloaded via the backend's DownloadBuffer method.
    /// This replaces the legacy <c>GpuTensor&lt;T&gt;</c> type with unified Tensor.
    /// </summary>
    /// <param name="backend">The GPU backend that owns the buffer.</param>
    /// <param name="buffer">The existing GPU buffer containing the data.</param>
    /// <param name="shape">The shape of the tensor.</param>
    /// <param name="role">The GPU memory management role for allocation decisions.</param>
    /// <param name="ownsBuffer">If true, the tensor owns the buffer lifetime.</param>
    /// <returns>A GPU-resident Tensor with deferred CPU synchronization.</returns>
    /// <summary>True for the element types the GPU engine stores as raw int64 words (#1135).</summary>
    internal static bool IsRawInt64Element()
        => typeof(T) == typeof(long) || typeof(T) == typeof(ulong) || typeof(T) == typeof(short)
           || typeof(T) == typeof(ushort) || typeof(T) == typeof(sbyte) || typeof(T) == typeof(byte) || typeof(T) == typeof(uint);

    /// <summary>Widens elements to the raw int64 device layout (ulong keeps its bits).</summary>
    internal static long[] ToRawInt64(T[] values)
    {
        var result = new long[values.Length];
        if (typeof(T) == typeof(long)) Array.Copy((long[])(object)values, result, values.Length);
        else if (typeof(T) == typeof(ulong)) System.Buffer.BlockCopy((ulong[])(object)values, 0, result, 0, values.Length * sizeof(long));
        else if (typeof(T) == typeof(short)) { var s = (short[])(object)values; for (int i = 0; i < s.Length; i++) result[i] = s[i]; }
        else if (typeof(T) == typeof(ushort)) { var s = (ushort[])(object)values; for (int i = 0; i < s.Length; i++) result[i] = s[i]; }
        else if (typeof(T) == typeof(sbyte)) { var s = (sbyte[])(object)values; for (int i = 0; i < s.Length; i++) result[i] = s[i]; }
        else if (typeof(T) == typeof(byte)) { var s = (byte[])(object)values; for (int i = 0; i < s.Length; i++) result[i] = s[i]; }
        else if (typeof(T) == typeof(uint)) { var s = (uint[])(object)values; for (int i = 0; i < s.Length; i++) result[i] = s[i]; }
        else throw new NotSupportedException($"{typeof(T).Name} has no raw int64 device layout.");
        return result;
    }

    /// <summary>Narrows raw int64 values (unchecked) to the element type.</summary>
    internal static T[] FromRawInt64(long[] values)
    {
        if (typeof(T) == typeof(long)) return (T[])(object)values;
        if (typeof(T) == typeof(ulong))
        {
            var u = new ulong[values.Length];
            System.Buffer.BlockCopy(values, 0, u, 0, values.Length * sizeof(long));
            return (T[])(object)u;
        }
        unchecked
        {
            if (typeof(T) == typeof(short)) { var r = new short[values.Length]; for (int i = 0; i < r.Length; i++) r[i] = (short)values[i]; return (T[])(object)r; }
            if (typeof(T) == typeof(ushort)) { var r = new ushort[values.Length]; for (int i = 0; i < r.Length; i++) r[i] = (ushort)values[i]; return (T[])(object)r; }
            if (typeof(T) == typeof(sbyte)) { var r = new sbyte[values.Length]; for (int i = 0; i < r.Length; i++) r[i] = (sbyte)values[i]; return (T[])(object)r; }
            if (typeof(T) == typeof(byte)) { var r = new byte[values.Length]; for (int i = 0; i < r.Length; i++) r[i] = (byte)values[i]; return (T[])(object)r; }
            if (typeof(T) == typeof(uint)) { var r = new uint[values.Length]; for (int i = 0; i < r.Length; i++) r[i] = (uint)values[i]; return (T[])(object)r; }
        }
        throw new NotSupportedException($"{typeof(T).Name} has no raw int64 device layout.");
    }

    internal static Tensor<T> FromGpuBuffer(
        Engines.DirectGpu.IDirectGpuBackend backend,
        Engines.DirectGpu.IGpuBuffer buffer,
        int[] shape,
        Engines.Gpu.GpuTensorRole role = Engines.Gpu.GpuTensorRole.General,
        bool ownsBuffer = true,
        bool bufferContainsRawInt32 = false,
        bool bufferContainsRawInt64 = false)
    {
        if (bufferContainsRawInt32 && typeof(T) != typeof(int))
            throw new ArgumentException("Raw int32 GPU storage is only valid for Tensor<int>.", nameof(bufferContainsRawInt32));
        if (bufferContainsRawInt64 && !IsRawInt64Element())
            throw new ArgumentException(
                "Raw int64 GPU storage is only valid for long, ulong, short, ushort, sbyte, byte and uint tensors.",
                nameof(bufferContainsRawInt64));

        var tensor = new Tensor<T>(shape, backend.DeviceType);
        tensor._gpuBuffer = buffer;
        tensor._gpuBackend = backend;
        tensor._gpuBufferVersion = tensor.GpuCacheVersion;
        tensor._gpuRole = role;
        tensor._gpuBufferContainsRawInt32 = bufferContainsRawInt32;
        tensor._gpuBufferContainsRawInt64 = bufferContainsRawInt64;
        if (ownsBuffer)
        {
            tensor._storage.AttachGpuBufferOwner(buffer);
            // Inside a TensorScope an owned result is freed when the scope ends unless kept (#1432). A later read throws
            // the released-intermediate error instead of downloading a recycled buffer.
            if (Engines.TensorScope.Current is not null)
            {
                var scopedVector = tensor.DataVector;
                var scopedStorage = tensor._storage;
                Engines.TensorScope.Track(scopedVector, () =>
                {
                    Helpers.HostSync.Release(scopedVector, Engines.DirectGpuTensorEngine.ReleasedIntermediateMessage);
                    // After the work already queued on the backend (CUDA: stream-ordered), so the pool cannot hand the buffer to a
                    // later kernel while one that reads this result is still pending.
                    scopedStorage.DisposeGpuBufferOwner(owner =>
                    {
                        if (owner is Engines.DirectGpu.IGpuBuffer gpuBuffer && backend is Engines.DirectGpu.IQueuedBufferRelease queued)
                            queued.ReleaseAfterQueuedWork(gpuBuffer);
                        else
                            owner.Dispose();
                    });
                    tensor._gpuBuffer = null;
                });
            }
        }
        tensor._ownsGpuBuffer = false;

        if (!ownsBuffer) tensor.NoteBorrowedBuffer(lender: 0);

        // Register deferred GPU-to-CPU download keyed by the Vector (not the backing array,
        // which doesn't exist yet for GPU-resident tensors). VectorBase.AsSpan() calls
        // TryMaterialize(this) on first CPU access, which triggers this callback.
        // The callback reads _gpuBackend/_gpuBuffer from the tensor at materialization time
        // (not captured at creation) so it stays correct if the buffer is swapped later.
        var capturedBackend = backend;
        var capturedBuffer = buffer;
        var capturedVector = tensor._data;
        int capturedLength = tensor.Length;
        Action<object> materializeCallback = _ =>
        {
            var downloaded = capturedBackend.DownloadBuffer(capturedBuffer);
            if (bufferContainsRawInt64)
            {
                // Two raw words per element: the int64 value, narrowed (unchecked) to the element type.
                if (downloaded.Length < 2L * capturedLength)
                    throw new InvalidOperationException(
                        $"GPU buffer returned {downloaded.Length} words for a {capturedLength}-element int64 tensor.");
                var longs = new long[capturedLength];
                System.Buffer.BlockCopy(downloaded, 0, longs, 0, capturedLength * sizeof(long));
                capturedVector.MaterializeBacking(FromRawInt64(longs));
                return;
            }
            var floatData = downloaded;
            if (downloaded.Length != capturedLength)
            {
                if (downloaded.Length < capturedLength)
                    throw new InvalidOperationException(
                        $"GPU buffer returned {downloaded.Length} elements for a {capturedLength}-element tensor.");
                floatData = new float[capturedLength];
                Array.Copy(downloaded, floatData, capturedLength);
            }
            if (typeof(T) == typeof(float))
            {
                capturedVector.MaterializeBacking((T[])(object)floatData);
            }
            else if (typeof(T) == typeof(int) && bufferContainsRawInt32)
            {
                var typedArr = new int[floatData.Length];
                for (int i = 0; i < floatData.Length; i++)
                {
#if NET5_0_OR_GREATER
                    typedArr[i] = BitConverter.SingleToInt32Bits(floatData[i]);
#else
                    float value = floatData[i];
                    typedArr[i] = System.Runtime.CompilerServices.Unsafe.As<float, int>(ref value);
#endif
                }
                capturedVector.MaterializeBacking((T[])(object)typedArr);
            }
            else
            {
                var numOps = Helpers.MathHelper.GetNumericOperations<T>();
                var typedArr = new T[floatData.Length];
                for (int i = 0; i < floatData.Length; i++)
                    typedArr[i] = numOps.FromDouble(floatData[i]);
                capturedVector.MaterializeBacking(typedArr);
            }
        };
        tensor._gpuMaterializerCallback = materializeCallback;
        tensor._gpuMaterializerKey = tensor._data; // Vector as key — matches VectorBase.AsSpan() TryMaterialize(this)
        Helpers.HostSync.Register(tensor._data, materializeCallback);

        return tensor;
    }

    /// <summary>
    /// Gets the CPU data for this tensor, downloading from GPU if necessary.
    /// For GPU-resident tensors, this triggers synchronization and data download.
    /// For CPU-resident tensors, this returns the backing array directly.
    /// </summary>
    internal T[] GetCpuData()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (IsGpuResident)
        {
            Synchronize();
            // Trigger deferred materialization — this downloads from GPU
            _ = _data.AsSpan();
            IsDirty = false;
            return IsContiguous && _storageOffset == 0 && _storage.Length == Length
                ? _data.GetDataArray()
                : ReadFlattened().ToArray();
        }
        // For CPU tensors, respect view logic (sliced/transposed/offset tensors)
        if (IsContiguous && _storageOffset == 0)
            return _data.GetDataArray();
        return ReadFlattened().ToArray();
    }

    /// <summary>
    /// Performs element-wise multiplication of two tensors.
    /// </summary>
    /// <param name="a">The first tensor.</param>
    /// <param name="b">The second tensor.</param>
    /// <returns>A new tensor containing the element-wise product of the input tensors.</returns>
    /// <exception cref="ArgumentException">Thrown when tensors have different shapes.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Element-wise multiplication means that each element in the first tensor 
    /// is multiplied by the corresponding element in the second tensor at the same position. 
    /// For example, if you have two 2x2 tensors, the element at position [0,0] in the first tensor 
    /// will be multiplied by the element at position [0,0] in the second tensor, and so on.
    /// This is different from matrix multiplication which involves more complex operations.</para>
    /// </remarks>
    public static Tensor<T> ElementwiseMultiply(Tensor<T> a, Tensor<T> b)
    {
        a.EnsureMaterialized();
        b.EnsureMaterialized();
        // TensorValidator.ValidateShape(a, b._shape);

        Tensor<T> result = new Tensor<T>(a._shape);
        // Use vectorized Multiply operation for SIMD acceleration (5-15x faster with AVX2)
        _numOps.Multiply(a._data.AsSpan(), b._data.AsSpan(), result._data.AsWritableSpan());

        return result;
    }

    /// <summary>
    /// Performs element-wise multiplication with another tensor.
    /// </summary>
    /// <param name="other">The tensor to multiply with.</param>
    /// <returns>A new tensor containing the element-wise product.</returns>
    /// <exception cref="ArgumentException">Thrown when tensors have different dimensions.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method multiplies each element in this tensor with the corresponding element in the 
    /// other tensor. This is different from matrix multiplication!</para>
    /// 
    /// <para>For example, if tensor A is [[2, 3], [4, 5]] and tensor B is [[1, 2], [3, 4]], then A.ElementwiseMultiply(B) 
    /// would result in [[2, 6], [12, 20]].</para>
    /// 
    /// <para>Element-wise multiplication is sometimes called the Hadamard product and is often used in neural networks 
    /// for operations like applying masks or gates to feature maps.</para>
    /// 
    /// <para>Both tensors must have identical shapes for this operation.</para>
    /// </remarks>
    public Tensor<T> ElementwiseMultiply(Tensor<T> other)
    {
        return AiDotNetEngine.Current.TensorMultiply(this, other);
    }

    /// <summary>
    /// Applies a transformation function to each element of the tensor.
    /// </summary>
    /// <param name="transformer">A function that takes an element value and its index and returns a new value.</param>
    /// <returns>A new tensor containing the transformed values.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method lets you apply a custom function to every element in the tensor.
    /// The function receives both the element's value and its position (index).</para>
    /// 
    /// <para>For example, you could use this to square every element, add a constant to specific positions,
    /// or apply any other mathematical operation to the tensor's elements.</para>
    /// 
    /// <para>This creates a new tensor and doesn't modify the original tensor.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public Tensor<T> Transform(Func<T, int, T> transformer)
    {
        // View-safe: iterate logical elements via GetFlat
        var result = new Tensor<T>(_shape);
        for (int i = 0; i < Length; i++)
        {
            result.SetFlat(i, transformer(GetFlat(i), i));
        }

        return result;
    }

    /// <summary>
    /// Extracts a slice from the tensor at the specified batch index.
    /// </summary>
    /// <param name="batchIndex">The index of the batch to extract.</param>
    /// <returns>A new tensor containing the extracted slice.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> In machine learning, data is often organized in batches. A batch is simply a group of 
    /// similar items processed together for efficiency.</para>
    /// 
    /// <para>This method extracts a single item (slice) from a batch of data. For example, if you have a tensor with 
    /// shape [32, 784] representing 32 images with 784 features each, GetSlice(5) would return the 6th image (index 5)
    /// as a tensor with shape [784].</para>
    /// 
    /// <para>Think of it like taking one cookie (the slice) from a tray of cookies (the batch).</para>
    /// 
    /// <para>This method assumes the first dimension is the batch dimension.</para>
    /// </remarks>
    public Tensor<T> GetSlice(int batchIndex)
    {
        // O(1) view — delegates to stride-based Slice
        return Slice(batchIndex);
    }

    /// <summary>
    /// Gets a slice of the tensor along a specified dimension.
    /// </summary>
    /// <param name="index">The index along the dimension to slice.</param>
    /// <param name="dimension">The dimension to slice along (0-indexed).</param>
    /// <returns>A new tensor with the specified dimension removed.</returns>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when index or dimension is out of bounds.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method extracts a "slice" of data from a multi-dimensional tensor
    /// along any dimension you specify.</para>
    ///
    /// <para>For example, if you have a tensor with shape [batchSize, timeSteps, features] and want to
    /// get all the data for a specific time step (keeping the batch dimension), you would use
    /// GetSliceAlongDimension(timeStepIndex, 1).</para>
    ///
    /// <para>This is particularly useful for:
    /// <list type="bullet">
    /// <item><description>LSTM/RNN processing: iterating through time steps while keeping batch dimension</description></item>
    /// <item><description>Multi-head attention: extracting specific heads or positions</description></item>
    /// <item><description>Any operation that needs to extract along a non-batch dimension</description></item>
    /// </list>
    /// </para>
    /// </remarks>
    [MethodImpl(Hot)]
    public Tensor<T> GetSliceAlongDimension(int index, int dimension)
    {
        ThrowIfSparse();
        if (dimension < 0 || dimension >= Rank)
            throw new ArgumentOutOfRangeException(nameof(dimension), $"Dimension {dimension} is out of range for tensor with {Rank} dimensions.");
        if (index < 0 || index >= _shape[dimension])
            throw new ArgumentOutOfRangeException(nameof(index), $"Index {index} is out of range for dimension {dimension} with size {_shape[dimension]}.");

        // O(1) view: fix dimension at index (advance offset), drop that dimension from shape/strides.
        int newRank = Rank - 1;
        var newShape = new int[newRank];
        var newStrides = new int[newRank];
        for (int d = 0, nd = 0; d < Rank; d++)
        {
            if (d != dimension)
            {
                newShape[nd] = _shape[d];
                newStrides[nd] = _strides[d];
                nd++;
            }
        }

        int newOffset = _storageOffset + index * _strides[dimension];
        return FinalizeDifferentiableView(
            CreateStorageView(newShape, newStrides, newOffset),
            Engines.Compilation.LazyNodeType.Slice,
            "SliceAxis",
            Engines.Autodiff.BackwardFunctions<T>.SliceAxisBackward,
            new object[] { dimension, index });
    }

    /// <summary>
    /// Creates a tensor from a vector.
    /// </summary>
    /// <param name="vector">The source vector.</param>
    /// <returns>A new tensor with shape [vector.Length] containing the vector's data.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method converts a vector (a simple list of values) into a tensor.</para>
    /// 
    /// <para>A vector is a one-dimensional collection of values. This method wraps that collection
    /// in a tensor structure, which allows you to perform more complex operations on the data.</para>
    /// 
    /// <para>The resulting tensor will have a rank of 1 (one dimension) and its length will be
    /// the same as the original vector's length.</para>
    /// 
    /// <para>For example, if you have a vector of 10 temperature readings and want to apply
    /// tensor operations to it, you would first convert it to a tensor using this method.</para>
    /// </remarks>
    public static Tensor<T> FromVector(Vector<T> vector)
    {
        return new Tensor<T>([vector.Length], vector);
    }

    /// <summary>
    /// Creates a new tensor from a vector with an optional specified shape.
    /// </summary>
    /// <param name="vector">The source vector containing the tensor data.</param>
    /// <param name="shape">Optional shape for the resulting tensor. If not provided, creates a 1D tensor.</param>
    /// <returns>A new tensor with the data from the vector and the specified shape.</returns>
    /// <exception cref="ArgumentNullException">Thrown when the vector is null.</exception>
    /// <exception cref="ArgumentException">Thrown when the shape is invalid or incompatible with the vector's length.</exception>
    /// <remarks>
    /// <para>
    /// This method creates a tensor using the data from the provided vector. The elements are copied in row-major order,
    /// which means the rightmost indices vary the fastest. If a shape is provided, the method verifies that the total
    /// number of elements in the tensor (product of shape dimensions) matches the length of the vector.
    /// </para>
    /// <para><b>For Beginners:</b> This method converts a simple list of numbers (vector) into a
    /// multi-dimensional array (tensor). Think of it like transforming a long line of numbers into
    /// a grid, cube, or even higher-dimensional structure.
    /// </para>
    /// </remarks>
    [MethodImpl(Hot)]
    public static Tensor<T> FromVector(Vector<T> vector, int[]? shape = null)
    {
        if (vector == null)
        {
            throw new ArgumentNullException(nameof(vector), "Source vector cannot be null.");
        }

        // If no shape is provided, create a 1D tensor with the same length as the vector
        if (shape == null || shape.Length == 0)
        {
            return new Tensor<T>([vector.Length], vector);
        }

        // Calculate the total number of elements based on the shape
        int totalElements = 1;
        foreach (int dim in shape)
        {
            if (dim <= 0)
            {
                throw new ArgumentException($"Invalid dimension size {dim}. All dimensions must be positive.", nameof(shape));
            }

            // Check for potential integer overflow
            if (int.MaxValue / dim < totalElements)
            {
                throw new ArgumentException("The product of dimensions is too large and would cause an overflow.", nameof(shape));
            }

            totalElements *= dim;
        }

        // Verify that the vector has the correct number of elements
        if (totalElements != vector.Length)
        {
            throw new ArgumentException(
                $"Vector length ({vector.Length}) does not match the product of the specified dimensions ({totalElements}).",
                nameof(shape));
        }

        // Create a new tensor with the specified shape and data
        return new Tensor<T>(shape, vector);
    }

    /// <summary>
    /// Creates a tensor from a matrix.
    /// </summary>
    /// <param name="matrix">The source matrix.</param>
    /// <returns>A new tensor with shape [matrix.Rows, matrix.Columns] containing the matrix's data.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method converts a matrix (a 2D grid of values) into a tensor.</para>
    /// 
    /// <para>A matrix is a two-dimensional grid of values, like a spreadsheet with rows and columns.
    /// This method transforms that grid into a tensor structure, which can handle more dimensions
    /// and provides additional operations.</para>
    /// 
    /// <para>The resulting tensor will have a rank of 2 (two dimensions) with the first dimension
    /// being the number of rows and the second dimension being the number of columns from the original matrix.</para>
    /// 
    /// <para>For example, if you have a 3ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â4 matrix representing student test scores (3 students, 4 tests),
    /// this method would convert it to a tensor with the same structure but with the ability to perform
    /// more advanced operations on the data.</para>
    /// 
    /// <para>Internally, the matrix is converted to a row-major flattened vector before being stored
    /// in the tensor's internal data array. This matches Tensor's row-major storage order.</para>
    /// </remarks>
    public static Tensor<T> FromMatrix(Matrix<T> matrix)
    {
        // Use ToRowVector() for row-major order, consistent with Tensor's internal storage
        // and ToMatrix() method which also uses row-major element-wise copy.
        // ToColumnVector() would produce column-major data causing transposition.
        return FromRowMatrix(matrix);
    }

    /// <summary>
    /// Creates a tensor from a matrix using row-major order (standard C# memory layout).
    /// </summary>
    /// <param name="matrix">The matrix to convert.</param>
    /// <returns>A new tensor with the same values as the matrix in row-major order.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Row-major order means the matrix is stored row by row.
    /// For a 2x3 matrix [[1,2,3],[4,5,6]], the internal storage is [1,2,3,4,5,6].</para>
    /// <para>This is the standard layout for C# arrays and is consistent with Tensor's
    /// internal storage and the ToMatrix() method.</para>
    /// </remarks>
    public static Tensor<T> FromRowMatrix(Matrix<T> matrix)
    {
        return new Tensor<T>([matrix.Rows, matrix.Columns], matrix.ToRowVector());
    }

    /// <summary>
    /// Creates a tensor from a matrix using column-major order (Fortran/MATLAB layout).
    /// </summary>
    /// <param name="matrix">The matrix to convert.</param>
    /// <returns>A new tensor with the same values as the matrix in column-major order.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Column-major order means the matrix is stored column by column.
    /// For a 2x3 matrix [[1,2,3],[4,5,6]], the internal storage is [1,4,2,5,3,6].</para>
    /// <para><b>Warning:</b> This layout is different from Tensor's native row-major order.
    /// Using this method will result in a tensor where element access via indices will
    /// return values as if the matrix was transposed. Only use this if you specifically
    /// need column-major compatibility (e.g., interop with Fortran or MATLAB libraries).</para>
    /// </remarks>
    public static Tensor<T> FromColumnMatrix(Matrix<T> matrix)
    {
        return new Tensor<T>([matrix.Rows, matrix.Columns], matrix.ToColumnVector());
    }

    /// <summary>
    /// Creates a new tensor with a single scalar value.
    /// </summary>
    /// <param name="value">The scalar value to store in the tensor.</param>
    /// <returns>A new tensor containing only the specified scalar value.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a tensor with just one number in it.
    /// It's useful when you need to convert a single value into a tensor format.</para>
    /// 
    /// <para>The resulting tensor has a shape of [1], meaning it's a one-dimensional
    /// tensor with a single element. This is the simplest possible tensor.</para>
    /// </remarks>
    public static Tensor<T> FromScalar(T value)
    {
        // Create a new tensor with shape [1] (a single-element tensor)
        var tensor = new Tensor<T>([1]);

        // Set the first (and only) element to the provided value
        tensor[0] = value;

        return tensor;
    }

    /// <summary>
    /// Creates an empty tensor with no dimensions.
    /// </summary>
    /// <returns>An empty tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> An empty tensor is a tensor with no elements. It's like an empty array or list.
    /// This is different from a tensor filled with zeros, which would have a specific shape and contain zero values.
    /// Empty tensors are useful as placeholders or when you need to build a tensor incrementally.</para>
    /// </remarks>
    public static Tensor<T> Empty()
    {
        return new Tensor<T>([]);
    }

    /// <summary>
    /// Adds two tensors element-wise.
    /// </summary>
    /// <param name="left">The first tensor.</param>
    /// <param name="right">The second tensor.</param>
    /// <returns>A new tensor containing the sum of the two tensors.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This operator adds two tensors together by adding their corresponding elements.
    /// Both tensors must have exactly the same shape for this to work.
    /// 
    /// For example, if you have two 2ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â3 matrices:
    /// ```
    /// A = [[1, 2, 3],     B = [[5, 6, 7],
    ///      [4, 5, 6]]          [8, 9, 10]]
    /// ```
    /// 
    /// Then A + B would result in:
    /// ```
    /// [[1+5, 2+6, 3+7],    [[6, 8, 10],
    ///  [4+8, 5+9, 6+10]] =  [12, 14, 16]]
    /// ```
    /// </para>
    /// </remarks>
    public static Tensor<T> operator +(Tensor<T> left, Tensor<T> right)
    {
        return left.Add(right);
    }

    /// <summary>
    /// Multiplies two tensors.
    /// </summary>
    /// <param name="left">The first tensor.</param>
    /// <param name="right">The second tensor.</param>
    /// <returns>A new tensor containing the result of the multiplication.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Tensor multiplication follows specific rules from linear algebra.
    /// For 2D tensors (matrices), this performs matrix multiplication where:
    /// - The number of columns in the first tensor must equal the number of rows in the second tensor
    /// - The result will have dimensions [rows of first tensor, columns of second tensor]
    /// 
    /// For example, multiplying a 2ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â3 tensor by a 3ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â4 tensor results in a 2ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â4 tensor.
    /// This is different from element-wise multiplication, which would require both tensors to have the same shape.
    /// </para>
    /// </remarks>
    public static Tensor<T> operator *(Tensor<T> left, Tensor<T> right)
    {
        return left.Multiply(right);
    }

    /// <summary>
    /// Adds another tensor to this tensor element-wise.
    /// </summary>
    /// <param name="other">The tensor to add.</param>
    /// <returns>A new tensor containing the sum of this tensor and the other tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method adds two tensors together by adding their corresponding elements.
    /// Both tensors must have exactly the same shape for this to work.
    /// 
    /// For example, if you have two 2ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â3 matrices:
    /// ```
    /// A = [[1, 2, 3],     B = [[5, 6, 7],
    ///      [4, 5, 6]]          [8, 9, 10]]
    /// ```
    /// 
    /// Then A.Add(B) would result in:
    /// ```
    /// [[1+5, 2+6, 3+7],    [[6, 8, 10],
    ///  [4+8, 5+9, 6+10]] =  [12, 14, 16]]
    /// ```
    /// </para>
    /// </remarks>
    public Tensor<T> Add(Tensor<T> other)
    {
        return AiDotNetEngine.Current.TensorAdd(this, other);
    }

    /// <summary>
    /// Adds another tensor to this tensor in-place, modifying this tensor.
    /// </summary>
    /// <param name="other">The tensor to add.</param>
    /// <exception cref="ArgumentException">Thrown when tensors have different shapes.</exception>
    /// <remarks>
    /// <para><b>Performance:</b> Zero-allocation SIMD-accelerated addition.</para>
    /// </remarks>
    public void AddInPlace(Tensor<T> other)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (!ShapeEquals(_shape, other._shape))
            throw new ArgumentException("Tensors must have the same shape for addition.");

        EnsureMaterialized();
        other.EnsureMaterialized();
        _numOps.Add(_data.AsSpan(), other._data.AsSpan(), _data.AsWritableSpan());
    }

    /// <summary>
    /// Adds two tensors with broadcasting support, following NumPy/PyTorch broadcasting rules.
    /// </summary>
    /// <param name="other">The tensor to add. Can have different shape if broadcastable.</param>
    /// <returns>A new tensor containing the element-wise sum with broadcasting.</returns>
    /// <exception cref="ArgumentException">Thrown when shapes are not broadcastable.</exception>
    /// <remarks>
    /// <para>
    /// Broadcasting allows tensors of different shapes to be added together by automatically expanding
    /// dimensions of size 1 to match the other tensor. This follows NumPy/PyTorch broadcasting semantics.
    /// </para>
    /// <para><b>For Beginners:</b> Broadcasting lets you add tensors of different shapes.
    ///
    /// For example:
    /// - [4, 3, 2] + [2] broadcasts the [2] across all positions
    /// - [4, 3, 2] + [1, 3, 1] broadcasts along dimensions 0 and 2
    /// - [batch, channels, H, W] + [1, channels, 1, 1] adds per-channel bias
    ///
    /// The rule is: dimensions are compatible if they're equal or one of them is 1.
    /// </para>
    /// </remarks>
    public Tensor<T> BroadcastAdd(Tensor<T> other)
    {
        // Equal shapes are handled by the stride-aware span path at the bottom of
        // this method, NOT by delegating to Add(other).
        //
        // Add(other) dispatches to AiDotNetEngine.Current — the process-GLOBAL
        // engine — regardless of which engine the caller actually invoked. On a
        // GPU-auto-detect host AiDotNetEngine.Current is DirectGpuTensorEngine,
        // which computes elementwise arithmetic in single precision on consumer
        // GPUs. So CpuEngine.TensorAdd — whose generic fallback calls
        // this method — silently returned ~8 significant digits in a
        // Tensor<double> even though the caller held an explicit CpuEngine.
        // Delegating also recorded a spurious second "TensorAdd" tape entry for
        // one logical broadcast op, because the callee records too.
        //
        // BroadcastElementwise coalesces an equal-shape pair into a single
        // contiguous run and dispatches to typed SIMD (see ApplyInnerDouble), so
        // this keeps the vectorisation while staying engine-free. BroadcastMultiply
        // and BroadcastDivide already computed their equal-shape case locally;
        // Add and Subtract were the only two that leaked.

        // Fast path: [N,M] + [1,M] or [N,M] + [M] — common bias addition
        if (Rank == 2 && (other.Rank == 2 || other.Rank == 1))
        {
            int rows = _shape[0];
            int cols = _shape[1];
            int otherCols = other.Rank == 2 ? other._shape[1] : other._shape[0];
            bool isBiasAdd = cols == otherCols && (other.Rank == 1 || other._shape[0] == 1);
            if (isBiasAdd && IsContiguous && other.IsContiguous
                && _storageOffset == 0 && other._storageOffset == 0)
            {
                var biasResult = Helpers.AutoTensorCache.RentOrAllocate<T>(_shape);
                var aData = GetDataArray();
                using var bDataLease = other.LeaseArray();
                var bData = bDataLease.Array;
                using var rDataLease = biasResult.LeaseArray();
                var rData = rDataLease.Array;
                // Specialize for float to avoid interface dispatch in tight loop.
                // #319 SIMD: per-row bias-add was a scalar loop on the hot path
                // (TransformerBlock benchmark measured 711 µs/call at [197, 768]
                // before SIMD; ~10× faster after). Broadcast bf into Vector256
                // once per row, fuse with row's a-load, store to rf.
                if (typeof(T) == typeof(float))
                {
                    var af = (float[])(object)aData;
                    var bf = (float[])(object)bData;
                    var rf = (float[])(object)rData;
                    BiasAddRowsFloatSimd(af, bf, rf, rows, cols);
                }
                else
                {
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        for (int c = 0; c < cols; c++)
                            rData[off + c] = _numOps.Add(aData[off + c], bData[c]);
                    }
                }
                return biasResult;
            }
        }

        // Get broadcast shape
        int[] broadcastShape = GetBroadcastShape(this._shape, other._shape);
        // Pooled result — BroadcastElementwise writes every element (full
        // coverage), so dirty rented memory is safe, and this keeps the
        // broadcast result off the GC heap (matches the same-shape fast paths).
        var result = TensorAllocator.Rent<T>(broadcastShape);

        // Span-based stride broadcast — replaces the previous
        // foreach (var index in result.GetIndices()) + indexer-per-element
        // loop that dominated broadcast wall clock at >1ms per 1K elements.
        // This path materializes both operands contiguously and walks the
        // result span linearly, computing each source offset from stride
        // arithmetic (stride = 0 on broadcast dims). Use the span elementwise
        // Add from numOps when the two operand spans align exactly — otherwise
        // fall through to scalar per-element, but still avoiding the allocating
        // GetIndices iterator.
        BroadcastElementwise(this, other, result, broadcastShape, BroadcastOp.Add);
        return result;
    }

    /// <summary>
    /// Subtracts another tensor from this tensor with NumPy-style broadcasting.
    /// </summary>
    /// <param name="other">The tensor to subtract.</param>
    /// <returns>A new tensor containing the element-wise difference with broadcasting.</returns>
    /// <remarks>
    /// <para>
    /// Broadcasting allows tensors of different shapes to be subtracted by automatically
    /// expanding the smaller tensor. For example, [B,H,W,C] - [B,1,1,C] broadcasts the [B,1,1,C]
    /// tensor across the spatial dimensions.
    /// </para>
    /// <para>
    /// The rule is: dimensions are compatible if they're equal or one of them is 1.
    /// </para>
    /// </remarks>
    public Tensor<T> BroadcastSubtract(Tensor<T> other)
    {
        // Equal shapes fall through to the stride-aware span path below rather than
        // delegating to Subtract(other), which would dispatch to the process-GLOBAL
        // AiDotNetEngine.Current and compute in single precision on a GPU host.
        // See BroadcastAdd for the full rationale — this was the defect behind
        // TensorSubtract<double> returning float-precision differences.
        int[] broadcastShape = GetBroadcastShape(this._shape, other._shape);
        var result = TensorAllocator.Rent<T>(broadcastShape);
        BroadcastElementwise(this, other, result, broadcastShape, BroadcastOp.Subtract);
        return result;
    }

    /// <summary>
    /// Multiplies this tensor by another tensor with NumPy-style broadcasting.
    /// </summary>
    /// <param name="other">The tensor to multiply by.</param>
    /// <returns>A new tensor containing the element-wise product with broadcasting.</returns>
    /// <remarks>
    /// <para>
    /// Broadcasting allows tensors of different shapes to be multiplied together by automatically
    /// expanding the smaller tensor. For example, [B,H,W,C] * [B,1,1,C] broadcasts the [B,1,1,C]
    /// tensor across the spatial dimensions.
    /// </para>
    /// </remarks>
    public Tensor<T> BroadcastMultiply(Tensor<T> other)
    {
        // Equal shapes take the same stride-coalescing kernel (one SIMD run when both are contiguous). The former
        // scalar equal-shape loop read _data from 0, ignoring a view's storage offset.
        int[] broadcastShape = GetBroadcastShape(this._shape, other._shape);
        var result = TensorAllocator.Rent<T>(broadcastShape);
        BroadcastElementwise(this, other, result, broadcastShape, BroadcastOp.Multiply);
        return result;
    }

    /// <summary>
    /// Divides this tensor by another tensor with NumPy-style broadcasting.
    /// </summary>
    /// <param name="other">The tensor to divide by.</param>
    /// <returns>A new tensor containing the element-wise quotient with broadcasting.</returns>
    /// <remarks>
    /// <para>
    /// Broadcasting allows tensors of different shapes to be divided by automatically
    /// expanding the smaller tensor. For example, [B,H,W,C] / [B,1,1,C] broadcasts the [B,1,1,C]
    /// tensor across the spatial dimensions.
    /// </para>
    /// <para>
    /// The rule is: dimensions are compatible if they're equal or one of them is 1.
    /// </para>
    /// </remarks>
    public Tensor<T> BroadcastDivide(Tensor<T> other)
    {
        // Every shape, equal or broadcast, goes through the stride-coalescing kernel the other three ops use. The
        // previous body walked result.GetIndices() and read both operands through the rank-indexed indexer per
        // element, and its equal-shape branch read _data from 0 regardless of a view's storage offset.
        int[] broadcastShape = GetBroadcastShape(this._shape, other._shape);
        var result = TensorAllocator.Rent<T>(broadcastShape);
        BroadcastElementwise(this, other, result, broadcastShape, BroadcastOp.Divide);
        return result;
    }

    /// <summary>
    /// Multiplies this tensor by another tensor.
    /// </summary>
    /// <param name="other">The tensor to multiply by.</param>
    /// <returns>A new tensor containing the result of the multiplication.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Tensor multiplication follows specific rules from linear algebra.
    /// For 2D tensors (matrices), this performs matrix multiplication where:
    /// - The number of columns in the first tensor must equal the number of rows in the second tensor
    /// - The result will have dimensions [rows of first tensor, columns of second tensor]
    /// 
    /// For example, multiplying a 2ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â3 tensor by a 3ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â4 tensor results in a 2ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â4 tensor.
    /// This is different from element-wise multiplication, which would require both tensors to have the same shape.
    /// </para>
    /// </remarks>
    public Tensor<T> Multiply(Tensor<T> other)
    {
        // Route through engine for BLAS performance + gradient tape recording
        return AiDotNetEngine.Current.TensorMatMul(this, other);
    }


    [MethodImpl(Hot)]
    public virtual Tensor<T> Transpose()
    {
        ThrowIfSparse();
        if (_shape.Length <= 1)
        {
            // 0D/1D tensor: transpose is identity. Return view with same data.
            var identity = new int[Rank];
            for (int i = 0; i < identity.Length; i++)
                identity[i] = i;
            return Transpose(identity);
        }
        else if (_shape.Length == 2)
        {
            // 2D tensor: swap dimensions. O(1) view.
            return Transpose([1, 0]);
        }
        else
        {
            // N-dimensional tensor: reverse all dimensions. O(1) view.
            var permutation = new int[Rank];
            for (int i = 0; i < Rank; i++)
                permutation[i] = Rank - 1 - i;
            return Transpose(permutation);
        }
    }

    /// <summary>
    /// Swaps the last two dimensions of the tensor.
    /// </summary>
    /// <returns>A new tensor with the last two dimensions swapped.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is commonly used in batch matrix operations where
    /// you want to transpose the matrix part of a tensor while keeping batch dimensions intact.
    ///
    /// For example, for a tensor with shape [batch, rows, cols], this will produce
    /// a tensor with shape [batch, cols, rows].</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public Tensor<T> TransposeLast2D()
    {
        ThrowIfSparse();
        if (Rank < 2)
            throw new InvalidOperationException("Tensor must have at least 2 dimensions to transpose last 2D.");

        // Create permutation that swaps only the last two dimensions — zero LINQ
        var permutation = new int[Rank];
        for (int i = 0; i < Rank; i++)
            permutation[i] = i;
        permutation[Rank - 2] = Rank - 1;
        permutation[Rank - 1] = Rank - 2;

        return Transpose(permutation);
    }

    /// <summary>
    /// Creates a deep copy of this tensor.
    /// </summary>
    /// <returns>A new tensor with the same shape and values as this tensor.</returns>
    public new Tensor<T> Clone()
    {
        return (Tensor<T>)base.Clone();
    }

    /// <summary>
    /// Concatenates multiple tensors along the specified axis.
    /// </summary>
    /// <param name="tensors">The array of tensors to concatenate.</param>
    /// <param name="axis">The axis along which to concatenate the tensors.</param>
    /// <returns>A new tensor with the same rank as the input tensors.</returns>
    /// <exception cref="ArgumentException">Thrown when tensors have incompatible shapes or the axis is invalid.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Think of concatenation as joining multiple arrays together. For example, if you have two 
    /// tensors representing images (each with shape [3, 4, 4] for 3 color channels and 4x4 pixels), concatenating them along 
    /// axis 0 would give you a tensor with shape [6, 4, 4] - essentially stacking the images on top of each other.</para>
    /// 
    /// <para>The "axis" parameter determines which dimension to join along. Axis 0 is typically the batch dimension, 
    /// axis 1 might be rows, axis 2 might be columns, and so on.</para>
    /// 
    /// <para>All input tensors must have the same shape except along the concatenation axis.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public static Tensor<T> Concatenate(Tensor<T>[] tensors, int axis)
    {
        if (tensors == null || tensors.Length == 0)
            throw new ArgumentException("At least one tensor must be provided for concatenation.");

        // Snapshot every input's _shape into our own local int[] up front. The
        // _shape field reference is readonly per-tensor, but the array contents
        // are reachable from same-assembly code, and re-reading them across the
        // multi-step validation/copy below leaves room for an inconsistent view
        // if a sibling thread is mid-mutation (issue #291). Validating + sizing +
        // copying all against this local snapshot makes the function's behavior
        // a function of its inputs at entry, not of any mutable global state.
        int n = tensors.Length;
        var shapes = new int[n][];
        for (int i = 0; i < n; i++)
        {
            if (tensors[i] is null)
                throw new ArgumentException($"tensors[{i}] is null.", nameof(tensors));
            int[] src = tensors[i]._shape;
            var copy = new int[src.Length];
            Array.Copy(src, copy, src.Length);
            shapes[i] = copy;
        }

        int rank = shapes[0].Length;
        if (axis < 0 || axis >= rank)
            throw new ArgumentException(
                $"Invalid axis {axis} for tensor of rank {rank}. " +
                $"Axis must be in [0, {rank - 1}]. " +
                $"tensors[0].Shape = [{string.Join(", ", shapes[0])}].");

        // Validate that all tensors have the same shape except for the concatenation axis
        for (int i = 1; i < n; i++)
        {
            if (shapes[i].Length != rank)
                throw new ArgumentException(
                    $"All tensors must have the same rank. " +
                    $"tensors[0] has rank {rank} (shape [{string.Join(", ", shapes[0])}]), " +
                    $"tensors[{i}] has rank {shapes[i].Length} (shape [{string.Join(", ", shapes[i])}]).");

            for (int j = 0; j < rank; j++)
            {
                if (j != axis && shapes[i][j] != shapes[0][j])
                    throw new ArgumentException(
                        $"All tensors must have the same shape except along the concatenation axis. " +
                        $"Mismatch at axis {j}: tensors[0][{j}]={shapes[0][j]}, tensors[{i}][{j}]={shapes[i][j]}.");
            }
        }

        // Calculate the new shape from the snapshot
        int[] newShape = new int[rank];
        Array.Copy(shapes[0], newShape, rank);
        for (int i = 1; i < n; i++)
        {
            newShape[axis] += shapes[i][axis];
        }

        // Create the new tensor
        Tensor<T> result = new Tensor<T>(newShape);

        // Copy data from input tensors to the result tensor. Pass the
        // entry-snapshotted shape into CopyTensorSlice so the copy phase
        // is also driven by frozen metadata — without this, a sibling
        // thread mutating source._shape between validation and copy
        // could still throw or copy a wrong extent (issue #291).
        int offset = 0;
        for (int i = 0; i < n; i++)
        {
            CopyTensorSlice(tensors[i], shapes[i], result, axis, offset);
            offset += shapes[i][axis];
        }

        return result;
    }

    /// <summary>
    /// Copies a source tensor into a row-major destination at an offset along the concatenation axis.
    /// </summary>
    /// <param name="source">The tensor to copy data from.</param>
    /// <param name="sourceShape">An entry-snapshot of <paramref name="source"/>'s shape. Every extent below is read
    /// from this frozen array rather than <c>source._shape</c>, so a same-assembly shape mutation during the copy cannot
    /// make it read past the destination or skip elements (issue #291).</param>
    /// <param name="destination">The freshly allocated, contiguous concatenation result.</param>
    /// <param name="axis">The axis along which to copy the slice.</param>
    /// <param name="destinationOffset">The source's offset along <paramref name="axis"/> in the destination.</param>
    /// <remarks>
    /// <para>
    /// In row-major order the source occupies one contiguous run of <c>sourceShape[axis] * inner</c> elements for each
    /// combination of the axes before <paramref name="axis"/>, so the copy is one block copy per such combination. It
    /// used to walk every index tuple recursively and write each element through the indexer, which PerfView put at 7%
    /// of an AiDotNet FasterRCNN Detect (TENS0010).
    /// </para>
    /// <para><b>For Beginners:</b> joining tensors is copying whole rows of numbers at once, not one number at a time.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    private static void CopyTensorSlice(Tensor<T> source, int[] sourceShape, Tensor<T> destination, int axis, int destinationOffset)
    {
        int rank = sourceShape.Length;
        long outer = 1, inner = 1;
        for (int d = 0; d < axis; d++) outer *= sourceShape[d];
        for (int d = axis + 1; d < rank; d++) inner *= sourceShape[d];
        long block = sourceShape[axis] * inner;
        if (outer * block == 0) return;

        // A strided view is materialized once, without recording a view op: the concatenation is the recorded op. A
        // sparse tensor has no dense storage to copy (Contiguous rejects it), so it is densified first.
        Tensor<T> contiguous = source;
        if (source is SparseTensor<T> sparse)
        {
            contiguous = sparse.ToDense();
        }
        else if (!source.IsContiguous)
        {
            using (Engines.Autodiff.DifferentiableOps.SuppressTensorViewRecording())
                contiguous = source.Contiguous();
        }

        var from = contiguous.AsSpan();
        if (from.Length != outer * block)
            throw new InvalidOperationException(
                $"Concatenate input changed shape during the copy: expected {outer * block} elements, found {from.Length}.");

        var to = destination.AsWritableSpan();
        long destinationAxisExtent = destination._shape[axis];
        long destinationRow = destinationAxisExtent * inner;
        long destinationStart = destinationOffset * inner;
        for (long o = 0; o < outer; o++)
        {
            from.Slice((int)(o * block), (int)block).CopyTo(to.Slice((int)(o * destinationRow + destinationStart), (int)block));
        }
    }

    /// <summary>
    /// Sets a slice of the tensor's data from a vector.
    /// </summary>
    /// <param name="start">The starting index in the flattened data.</param>
    /// <param name="slice">The vector containing the data to set.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method replaces a portion of the tensor's data with values from a vector.
    /// It works directly with the flattened (one-dimensional) representation of the tensor.
    /// 
    /// Think of it like pasting a section of data into the tensor's internal storage.
    /// This is useful when you need to update a continuous segment of the tensor's data
    /// without worrying about its multi-dimensional structure.
    /// </para>
    /// </remarks>
    [MethodImpl(Hot)]
    public void SetSlice(int start, Vector<T> slice)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        ThrowIfSparse();
        EnsureMaterialized();
        for (int i = 0; i < slice.Length; i++)
        {
            _data[start + i] = slice[i];
        }
    }

    /// <summary>
    /// Sets a slice of the tensor at the specified index along the specified dimension.
    /// </summary>
    /// <param name="dimension">The dimension along which to set the slice.</param>
    /// <param name="index">The index along the specified dimension.</param>
    /// <param name="slice">The tensor slice to set.</param>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when the dimension or index is out of range.</exception>
    /// <exception cref="ArgumentException">Thrown when the slice shape doesn't match the expected shape.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is a more flexible version of the SetSlice method that lets you
    /// replace a slice along any dimension, not just the first one.
    /// 
    /// For example, with a 3D tensor of shape [4, 5, 6]:
    /// - SetSlice(0, 2, newSlice) would replace the slice at index 2 along dimension 0, requiring newSlice to have shape [5, 6]
    /// - SetSlice(1, 3, newSlice) would replace the slice at index 3 along dimension 1, requiring newSlice to have shape [4, 6]
    /// - SetSlice(2, 4, newSlice) would replace the slice at index 4 along dimension 2, requiring newSlice to have shape [4, 5]
    /// 
    /// Think of it like cutting through your data from different angles and replacing that slice with new data.
    /// </para>
    /// </remarks>
    [MethodImpl(Hot)]
    public void SetSlice(int dimension, int index, Tensor<T> slice)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        ThrowIfSparse();
        EnsureMaterialized();
        slice.EnsureMaterialized();
        if (dimension < 0 || dimension >= Rank)
            throw new ArgumentOutOfRangeException(nameof(dimension), "Dimension is out of range.");

        if (index < 0 || index >= Shape[dimension])
            throw new ArgumentOutOfRangeException(nameof(index), "Index is out of range for the specified dimension.");

        // Check if the slice shape matches the expected shape
        int[] expectedSliceShape = new int[Rank - 1];
        for (int i = 0, j = 0; i < Rank; i++)
        {
            if (i != dimension)
                expectedSliceShape[j++] = Shape[i];
        }

        // TensorValidator.ValidateShape(slice, expectedSliceShape);

        // Calculate strides for source tensor
        int[] strides = new int[Rank];
        strides[Rank - 1] = 1;
        for (int d = Rank - 2; d >= 0; d--)
            strides[d] = strides[d + 1] * Shape[d + 1];

        // Use recursive helper to copy elements
        // Get data as array, modify it, then copy back
        T[] destArray = _data.ToArray();
        int sliceIdx = 0;
        SetSliceRecursive(destArray, slice._data.ToArray(), _shape, expectedSliceShape, strides, dimension, index, 0, 0, ref sliceIdx);
        CopyFromArray(destArray);
    }

    [MethodImpl(Hot)]
    private void SetSliceRecursive(T[] dest, T[] source, int[] destShape, int[] sourceShape,
        int[] destStrides, int sliceDim, int sliceIdx, int currentDim, int destOffset, ref int sourceIdx)
    {
        if (currentDim == destShape.Length)
        {
            dest[destOffset] = source[sourceIdx++];
            return;
        }

        if (currentDim == sliceDim)
        {
            // Skip to the specific index in the slice dimension
            int newDestOffset = destOffset + sliceIdx * destStrides[currentDim];
            SetSliceRecursive(dest, source, destShape, sourceShape, destStrides, sliceDim, sliceIdx, currentDim + 1, newDestOffset, ref sourceIdx);
        }
        else
        {
            // Iterate through all indices in non-slice dimensions
            for (int i = 0; i < destShape[currentDim]; i++)
            {
                int newDestOffset = destOffset + i * destStrides[currentDim];
                SetSliceRecursive(dest, source, destShape, sourceShape, destStrides, sliceDim, sliceIdx, currentDim + 1, newDestOffset, ref sourceIdx);
            }
        }
    }

    /// <summary>
    /// Extracts a slice of the tensor along the specified axis.
    /// </summary>
    /// <param name="axis">The axis along which to slice.</param>
    /// <param name="start">The starting index of the slice.</param>
    /// <param name="end">The ending index of the slice (exclusive). If null, slices to the end of the axis.</param>
    /// <returns>A new tensor containing the specified slice.</returns>
    /// <exception cref="ArgumentException">Thrown when axis or indices are invalid.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method lets you take a "slice" or section of your tensor along any dimension.
    /// For example, if your tensor represents a stack of images (3D tensor), you could extract images 5 through 10
    /// by using axis=0, start=5, end=11. Or you could extract just the middle portion of each image by slicing
    /// along the height or width dimensions.</para>
    /// <para>This method creates a new tensor that is a subset of the original tensor along the specified axis.</para>
    /// </remarks>
    public Tensor<T> Slice(int axis, int start, int? end = null)
    {
        return CreateNarrowView(axis, start, end, recordAutodiff: true);
    }

    /// <summary>
    /// Creates the range view used by both the public tensor API and
    /// <c>IEngine.TensorNarrow</c>. The engine path records its own named tape
    /// entry, so it requests only the storage-safe raw view to avoid duplicate
    /// pooled gradient nodes.
    /// </summary>
    internal Tensor<T> CreateNarrowView(int axis, int start, int? end, bool recordAutodiff)
    {
        ThrowIfSparse();
        if (axis < 0 || axis >= Rank)
            throw new ArgumentException($"Invalid axis. Must be between 0 and {Rank - 1}.");

        int axisSize = _shape[axis];
        int actualEnd = end ?? axisSize;
        if (start < 0 || start >= axisSize || actualEnd <= start || actualEnd > axisSize)
            throw new ArgumentException("Invalid start or end index for slicing.");

        int sliceSize = actualEnd - start;

        // O(1) view: adjust offset by start * stride[axis], narrow shape on axis.
        // Copy shape/strides directly — avoids Clone() boxing overhead.
        var newShape = new int[Rank];
        var newStrides = new int[Rank];
        Array.Copy(_shape, newShape, Rank);
        Array.Copy(_strides, newStrides, Rank);
        newShape[axis] = sliceSize;
        int newOffset = _storageOffset + start * _strides[axis];

        var view = CreateStorageView(newShape, newStrides, newOffset);
        return recordAutodiff
            ? FinalizeDifferentiableView(
                view,
                Engines.Compilation.LazyNodeType.Slice,
                "Narrow",
                Engines.Autodiff.BackwardFunctions<T>.NarrowBackward,
                new object[] { axis, start, sliceSize })
            : view;
    }

    /// <summary>
    /// Computes the sum along the specified axis.
    /// </summary>
    /// <param name="axis">The axis along which to compute the sum.</param>
    /// <returns>A new tensor with the specified axis removed, containing sum values.</returns>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when the axis is invalid.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method adds up all values along a specific dimension of your tensor.
    /// For example, if you have a 2D tensor representing sales data for multiple products across multiple months,
    /// summing along axis 0 would give you the total sales for each product across all months,
    /// while summing along axis 1 would give you the total sales across all products for each month.</para>
    /// <para>The resulting tensor has one fewer dimension than the original tensor.</para>
    /// </remarks>
    public Tensor<T> SumOverAxis(int axis)
    {
        // Route through engine for SIMD + tape recording
        return AiDotNetEngine.Current.ReduceSum(this, new[] { axis }, keepDims: false);
    }

    /// <summary>Legacy SumOverAxis implementation for internal use.</summary>
    internal Tensor<T> SumOverAxisDirect(int axis)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        return ReduceOverAxis(axis, max: false);
    }

    /// <summary>
    /// Finds the maximum values along the specified axis.
    /// </summary>
    /// <param name="axis">The axis along which to find maximum values.</param>
    /// <returns>A new tensor with the specified axis removed, containing maximum values.</returns>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when the axis is invalid.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method finds the largest value along a specific dimension of your tensor.
    /// For example, if you have a 2D tensor representing test scores for multiple students across multiple subjects,
    /// finding the max along axis 0 would give you the highest score for each subject across all students,
    /// while finding the max along axis 1 would give you each student's highest score across all subjects.</para>
    /// <para>The resulting tensor has one fewer dimension than the original tensor.</para>
    /// </remarks>
    public Tensor<T> MaxOverAxis(int axis)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        return ReduceOverAxis(axis, max: true);
    }

    /// <summary>
    /// Computes the mean values along the specified axis.
    /// </summary>
    /// <param name="axis">The axis along which to compute the mean.</param>
    /// <returns>A new tensor with the specified axis removed, containing mean values.</returns>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when the axis is invalid.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method calculates the average value along a specific dimension of your tensor.
    /// For example, if you have a 2D tensor representing test scores for multiple students across multiple subjects,
    /// calculating the mean along axis 0 would give you the average score for each subject across all students,
    /// while calculating the mean along axis 1 would give you each student's average score across all subjects.</para>
    /// <para>The resulting tensor has one fewer dimension than the original tensor.</para>
    /// </remarks>
    public Tensor<T> MeanOverAxis(int axis)
    {
        // Route through engine for SIMD + tape recording
        return AiDotNetEngine.Current.ReduceMean(this, new[] { axis }, keepDims: false);
    }

    /// <summary>Legacy MeanOverAxis for internal use.</summary>
    internal Tensor<T> MeanOverAxisDirect(int axis)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        ThrowIfSparse();
        var result = ReduceOverAxis(axis, max: false);
        T divisor = _numOps.FromDouble(_shape[axis]);
        using var lease = result.LeaseWritable();
        var dst = lease.Span;
        for (int i = 0; i < dst.Length; i++)
            dst[i] = _numOps.Divide(dst[i], divisor);
        return result;
    }

    // Sum or max over one axis, the tensor read as [outer, axisSize, inner] in row-major order. The last axis (inner = 1)
    // reduces each contiguous run with the vectorized reduction; any other axis folds the axisSize slabs of `inner`
    // elements into the result row (#1211: the loops used to reduce contiguous runs whatever the axis).
    private Tensor<T> ReduceOverAxis(int axis, bool max)
    {
        EnsureMaterialized();
        if (axis < 0 || axis >= Rank)
            throw new ArgumentOutOfRangeException(nameof(axis));

        var newShape = _shape.ToList();
        newShape.RemoveAt(axis);
        var result = new Tensor<T>([.. newShape]);
        int axisSize = _shape[axis];
        int inner = 1;
        for (int d = axis + 1; d < Rank; d++)
            inner *= _shape[d];
        int outer = axisSize == 0 || inner == 0 ? 0 : Length / (axisSize * inner);
        if (axisSize == 0)
        {
            if (max && result.Length > 0)
                throw new InvalidOperationException("Cannot take the maximum over an empty axis.");
            return result; // zeros: the sum over an empty axis
        }

        ReadOnlySpan<T> src = TryGetContiguousSpan(out var contiguous) ? contiguous : ToArray();
        using var lease = result.LeaseWritable();
        var dst = lease.Span;
        if (inner == 1)
        {
            for (int o = 0; o < outer; o++)
            {
                var run = src.Slice(o * axisSize, axisSize);
                dst[o] = max ? _numOps.Max(run) : _numOps.Sum(run);
            }
            return result;
        }

        for (int o = 0; o < outer; o++)
        {
            var row = dst.Slice(o * inner, inner);
            int block = o * axisSize * inner;
            src.Slice(block, inner).CopyTo(row);
            for (int k = 1; k < axisSize; k++)
            {
                var slab = src.Slice(block + k * inner, inner);
                if (max)
                {
                    for (int j = 0; j < inner; j++)
                        if (_numOps.GreaterThan(slab[j], row[j]))
                            row[j] = slab[j];
                }
                else
                {
                    _numOps.Add(row, slab, row);
                }
            }
        }
        return result;
    }

    /// <summary>
    /// Creates a new instance of the tensor with the specified shape.
    /// </summary>
    /// <param name="shape">The shape of the new tensor.</param>
    /// <returns>A new tensor with the specified shape.</returns>
    protected override TensorBase<T> CreateInstance(int[] shape)
    {
        return new Tensor<T>(shape);
    }

    /// <summary>
    /// Element byte size for T. Used by <see cref="TensorBase{T}.TryGetGpuBuffer"/>
    /// when wrapping a GPU device pointer for cuBLAS / cuDNN / custom
    /// kernel callers — they need the byte count without an
    /// Unsafe.SizeOf round-trip on every call.
    /// </summary>
    internal override int ElementByteSize()
        => System.Runtime.CompilerServices.Unsafe.SizeOf<T>();

    /// <summary>
    /// Creates a new instance of the tensor with the specified data and shape.
    /// </summary>
    /// <param name="data">The data to populate the new tensor with.</param>
    /// <param name="shape">The shape of the new tensor.</param>
    /// <returns>A new tensor with the specified data and shape.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a new tensor with the given data and shape.
    /// It's useful when you want to create a tensor from existing data, such as when reshaping or
    /// performing operations that result in new tensors.</para>
    /// </remarks>
    protected override TensorBase<T> CreateInstance(T[] data, int[] shape)
    {
        if (data == null)
            throw new ArgumentNullException(nameof(data));
        if (shape == null)
            throw new ArgumentNullException(nameof(shape));

        int totalSize = shape.Aggregate(1, (acc, dim) => acc * dim);
        if (data.Length != totalSize)
            throw new ArgumentException("The number of elements in the data array does not match the specified shape.");

        return new Tensor<T>(shape, new Vector<T>(data));
    }

    /// <summary>
    /// Creates a new instance of the tensor with the specified shape and a different element type.
    /// </summary>
    /// <typeparam name="TResult">The type of elements in the new tensor.</typeparam>
    /// <param name="shape">The shape of the new tensor.</param>
    /// <returns>A new tensor with the specified shape and element type.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method is used when you need to create a new tensor with a different
    /// data type than the current tensor. This is common in operations that change the data type,
    /// such as converting a tensor of integers to a tensor of floating-point numbers.</para>
    /// </remarks>
    protected override TensorBase<TResult> CreateInstance<TResult>(params int[] shape)
    {
        if (shape == null)
            throw new ArgumentNullException(nameof(shape));

        return new Tensor<TResult>(shape);
    }

    // ================================================================
    // Device transfer methods (PyTorch-compatible API)
    // ================================================================

    /// <summary>
    /// Moves this tensor to the device specified by a DeviceInfo struct.
    /// Supports multi-GPU: <c>tensor.To(DeviceInfo.Cuda(1))</c> moves to the second CUDA GPU.
    /// Mutates this tensor in-place and returns it for fluent chaining.
    /// </summary>
    /// <param name="deviceInfo">The target device with index.</param>
    /// <returns>This tensor with device updated.</returns>
    public Tensor<T> To(DeviceInfo deviceInfo)
    {
        if (deviceInfo.Type == TensorDevice.CPU)
            return Cpu();

        // Place onto the SAME backend the active dispatcher executes on, so placement and execution can't
        // diverge (a tensor moved here is used by ops running on AiDotNetEngine.Current). Fall back to the
        // global per-device backend registry only when the current engine is not a GPU dispatcher.
        var dispatcher = Engines.AiDotNetEngine.Current.As<Engines.DirectGpuTensorEngine>();
        // Leased: the upload below runs on the dispatcher's backend, so a concurrent Dispose waits for it.
        using var __gpuOp = dispatcher?.EnterGpuOp() ?? default;
        Engines.DirectGpu.IDirectGpuBackend? backend = dispatcher?.PlacementBackend;
        backend ??= Engines.DirectGpu.DirectGpuEngine.CreateBackendForDevice(deviceInfo.Index);
        if (backend is null)
            throw new InvalidOperationException($"No GPU backend available at device index {deviceInfo.Index}.");

        // Validate against the backend that will hold the buffer: the global DirectGpu engine can be a different,
        // independently created backend from the dispatcher's placement backend.
        var actualType = backend.DeviceType;   // the backend's typed device, not a match on its name
        if (deviceInfo.Type != actualType && deviceInfo.Type != TensorDevice.CUDA)
            throw new NotSupportedException(
                $"Requested device type {deviceInfo.Type} but the placement backend is {actualType}. " +
                $"Use To(DeviceInfo.{actualType}({deviceInfo.Index})) instead.");

        var floatData = Engines.DirectGpu.DirectGpuEngine.ToFloatArray(ReadFlattened());
        // The float overload hands back the whole backing array of a memory that starts it, which outruns a
        // leading view (contiguous at offset 0 over longer storage): upload exactly this tensor's elements.
        if (floatData.Length != Length)
            floatData = floatData.AsSpan(0, Length).ToArray();
        _gpuBuffer = backend.AllocateBuffer(floatData);
        _gpuBackend = backend;
        // Both layout markers describe the buffer being ATTACHED, so state them rather than letting
        // whatever the previous buffer was carry over. ToFloatArray produces the ordinary
        // one-float-per-element encoding: neither an interleaved-vs-split-complex plane pair nor raw
        // int32 bits. See the note on the same pair in Gpu() below.
        _gpuBufferIsSplitComplex = false;
        _gpuBufferContainsRawInt32 = false;
        _gpuBufferContainsRawInt64 = false;
        _gpuDeviceIndex = deviceInfo.Index;
        _device = deviceInfo.Type;
        _gpuBufferVersion = GpuCacheVersion; // filled from the current host data, so in sync (see Gpu())
        Helpers.ResidentHostMirror.Attach(this);
        return this;
    }

    /// <summary>
    /// Moves this tensor to the device specified by a string like "cuda:0", "cpu", "opencl:1".
    /// </summary>
    public Tensor<T> To(string deviceString)
    {
        return To(DeviceInfo.Parse(deviceString));
    }

    public Tensor<T> To(TensorDevice device)
    {
        if (Device == device)
            return this;

        if (device == TensorDevice.CPU)
            return Cpu();

        // Use the default GPU backend but set the correct device type
        var result = Gpu();
        if (result._device != TensorDevice.CPU)
            result._device = device;
        return result;
    }

    /// <summary>
    /// Moves this tensor to the GPU. If a GPU engine is available, uploads the data and
    /// caches the GPU buffer. Equivalent to PyTorch's <c>tensor.cuda()</c>.
    /// </summary>
    /// <returns>This tensor with GPU buffer attached, or unchanged if no GPU available.</returns>
    public Tensor<T> Gpu()
    {
        if (IsGpuResident)
            return this;

        // Place onto the SAME backend the active dispatcher executes on, as To() does. Engine.DirectGpu is a
        // separate lazily-created DirectGpuEngine with its own backend (context + stream), so a buffer placed there
        // was not the buffer the dispatcher's kernels and fused optimizers read and wrote.
        var dispatcher = Engines.AiDotNetEngine.Current.As<Engines.DirectGpuTensorEngine>();
        // Leased: the upload below runs on the dispatcher's backend, so a concurrent Dispose waits for it.
        using var __gpuOp = dispatcher?.EnterGpuOp() ?? default;
        Engines.DirectGpu.IDirectGpuBackend? backend = dispatcher?.PlacementBackend;
        if (backend is null)
        {
            var directGpu = Engines.Engine.DirectGpu;
            if (directGpu is null || !directGpu.IsAvailable || directGpu.Backend is null)
                return this;
            backend = directGpu.Backend;
        }
        return PlaceOn(backend);
    }

    /// <summary>
    /// Uploads this tensor to <paramref name="backend"/> and binds it there as its resident device copy: the body of
    /// <see cref="Gpu()"/>, also used to rehome a tensor another backend held (CrossBackendTensors).
    /// </summary>
    internal Tensor<T> PlaceOn(Engines.DirectGpu.IDirectGpuBackend backend)
    {
        var floatData = Engines.DirectGpu.DirectGpuEngine.ToFloatArray(ReadFlattened());
        // The float overload hands back the whole backing array of a memory that starts it, which outruns a
        // leading view (contiguous at offset 0 over longer storage): upload exactly this tensor's elements.
        if (floatData.Length != Length)
            floatData = floatData.AsSpan(0, Length).ToArray();
        _gpuBuffer = backend.AllocateBuffer(floatData);
        _gpuBackend = backend;
        // Both layout markers describe the buffer being ATTACHED, so state them rather than letting
        // whatever the previous buffer was carry over. ToFloatArray above is the ordinary
        // one-float-per-element encoding, NOT raw int32 bits: for a Tensor<int> that came from
        // FromGpuBuffer(bufferContainsRawInt32: true) and has since been brought home, a marker left
        // set here would make GetOrAllocateInt32IndexBuffer hand this float buffer to a raw-int32
        // consumer unconverted, and index 3 would arrive as 0x40400000.
        _gpuBufferIsSplitComplex = false;
        _gpuBufferContainsRawInt32 = false;
        _gpuBufferContainsRawInt64 = false;
        // Tag the freshly-uploaded buffer with the CURRENT tensor version. The buffer was just filled from this
        // tensor's host data, so it IS in sync — but every version-gated resident-buffer consumer
        // (GetOrAllocateBuffer / GetWeightBufferPreferResident: `_gpuBufferVersion == GpuCacheVersion`) leaves
        // _gpuBufferVersion at its -1 sentinel and so immediately judges the buffer STALE, detaching it and
        // re-uploading a frozen host snapshot on the very next read. For a GPU-resident PARAMETER that is
        // catastrophic: the compiled forward then reads the frozen re-upload while the on-device fused optimizer
        // updates the (now orphaned) resident buffer in place → the model trains against frozen weights → the loss
        // goes completely flat (7.70→7.70 vs 7.70→1.31 non-resident on the same graph). This is the default GPU
        // path for the TimeSeries family (AIDOTNET_GPU_RESIDENT_PARAMS != 0), so it silently mistrained on GPU.
        _gpuBufferVersion = GpuCacheVersion;
        _device = backend.DeviceType;   // the backend's typed device, not a match on its name
        // The dispatcher's weight reads now take this buffer; a copy it cached earlier is dead weight. The engine that
        // owns the backend, not Current: a migration places from inside another engine's op, where reading Current
        // could run a deferred GPU detection, and that engine is the one whose cache holds the copy.
        if (Engines.DirectGpuTensorEngine.EngineOwning(backend) is { } owner)
            owner.DropPersistentCopy(this);
        // Device-owned from here on: a device-side write (MarkModified) arms a download into the host slice.
        Helpers.ResidentHostMirror.Attach(this);

        return this;
    }

    /// <summary>
    /// Releases this tensor's binding to the backend that owns its GPU buffer (CrossBackendTensors), so the next
    /// engine op places it on its own backend. <paramref name="readBack"/> first brings the owner's values home (a
    /// pending deferred download included). The binding is then detached - a whole-storage tensor's is its storage's,
    /// shared by every alias, a partial view's its own - and the buffer freed when this tensor owns it and
    /// <paramref name="free"/> (false while the owner is tearing down: its context reclaims the memory).
    /// </summary>
    /// <param name="downloadBound">Download the bound buffer even when the tensor is not marked GPU-resident: a
    /// host-backed tensor its owner updates in place on the device (a running statistic) holds its current value there
    /// with no pending download to say so.</param>
    internal void ReleaseForeignGpuBinding(bool readBack, bool free, bool downloadBound = false)
    {
        var owner = _gpuBackend;
        if (readBack)
        {
            // The owner's backend is the one whose buffer this reads: nothing inside is foreign to anything.
            using var ownerWork = Engines.DirectGpu.GpuOpGate.SuspendOpBackend();
            try
            {
                // A pending deferred download (an intermediate whose host copy has not been materialized yet) must land
                // before the buffer goes: Cpu() alone returns early for a tensor that is not marked GPU-resident.
                // A partial view's own copy that is older than its storage (the host, or the parent's device copy on
                // another backend, was written since) holds nothing the host lacks: the pending download below brings
                // the storage's CURRENT values home, and this superseded copy must not then be written over them.
                bool supersededView = !CoversWholeVector && !downloadBound && _gpuBufferVersion != GpuCacheVersion;
                if (GetBackingArrayForCacheLookupUnsafe() is { } array) Helpers.HostSync.TryMaterialize(array);
                Helpers.HostSync.TryMaterialize(DataVector);
                if (downloadBound && !IsGpuResident) DownloadBoundBufferIntoHost();
                if (!supersededView) Cpu();
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                throw new InvalidOperationException(
                    $"Could not read this tensor back from the {owner?.BackendName ?? "unknown"} backend that owns its GPU "
                    + "buffer, so it cannot be moved to the running operation's backend.", ex);
            }
        }
        var buffer = _gpuBuffer;
        bool owned = _ownsGpuBuffer;
        // Without a read-back the host is authoritative (an external input its caller writes): drop the pending
        // download so a later host read cannot materialize the abandoned device copy over it.
        if (!readBack && GetBackingArrayForCacheLookupUnsafe() is { } hostArray) Helpers.HostSync.Remove(hostArray);
        Helpers.ResidentHostMirror.Detach(this);
        _gpuBuffer = null;
        _gpuBackend = null;
        _gpuBufferVersion = -1;
        _ownsGpuBuffer = false;
        _gpuBufferIsSplitComplex = false;
        _gpuBufferContainsRawInt32 = false;
        _gpuBufferContainsRawInt64 = false;
        _device = TensorDevice.CPU;
        if (free && owned && buffer is { } disposable)
        {
            // The tensor has already left the buffer: a backend that cannot free it now (gone, or failing) costs that
            // allocation until its context goes, never the consumer's op.
            try { disposable.Dispose(); }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                System.Diagnostics.Trace.TraceWarning(
                    $"[AiDotNet] Freeing a migrated tensor's buffer on {owner?.BackendName ?? "its old backend"} failed: {ex.Message}");
            }
        }
    }

    /// <summary>
    /// Ensures this tensor's data is on the CPU. If the tensor has a pending deferred GPU download,
    /// materializes it now. Equivalent to PyTorch's <c>tensor.cpu()</c>.
    /// </summary>
    /// <returns>This tensor with CPU data synchronized.</returns>
    [MethodImpl(Hot)]
    /// <summary>
    /// Copies the bound device buffer's float values into the host storage. Nothing for a buffer whose words are raw
    /// int32 / int64: their own materializer decodes them (it ran as the pending download), and reading the words as
    /// floats would overwrite the decoded integers with numeric conversions of their bit patterns.
    /// </summary>
    private protected override void BringBoundBufferHome()
    {
        if (GetBackingArrayForCacheLookupUnsafe() is { } array) Helpers.HostSync.TryMaterialize(array);
        Helpers.HostSync.TryMaterialize(DataVector);
        DownloadBoundBufferIntoHost();
    }

    private void DownloadBoundBufferIntoHost()
    {
        if (_gpuBuffer is not { } buffer || _gpuBackend is not { } backend) return;
        if (_gpuBufferContainsRawInt32 || _gpuBufferContainsRawInt64) return;
        // A partial view taken of a placed tensor carries that tensor's buffer: the WHOLE storage in storage order,
        // not this view's elements. Decided by the provenance recorded when the buffer was lent, never by ownership
        // or length (a transposed view uploaded on its own is as long as the storage and is in LOGICAL order).
        if (!CoversWholeVector && _viewGpuBufferIsStorageOrder)
        {
            // Still the storage's binding: the download is the storage, and lands on all of it. No longer (the parent
            // moved to another backend, or came home, since the view was taken): the storage's current values were
            // brought to the host by its own pending download, and this superseded copy must not overwrite them.
            if (ReferenceEquals(_data._deviceState?.Buffer, buffer))
                Engines.DirectGpu.DirectGpuEngine.FromFloatArray<T>(backend.DownloadBuffer(buffer)).AsSpan()
                    .CopyTo(_data.AsWritableSpanUnmarked());
            return;
        }
        float[] floatData = backend.DownloadBuffer(buffer);
        var converted = Engines.DirectGpu.DirectGpuEngine.FromFloatArray<T>(floatData);
        if (IsContiguous)
        {
            var dst = AsWritableSpan();
            converted.AsSpan(0, Math.Min(converted.Length, dst.Length)).CopyTo(dst);
        }
        else
        {
            // Non-contiguous view: fall back to the element-wise setter,
            // which routes through the storage offset/stride correctly.
            int n = Math.Min(converted.Length, Length);
            for (int i = 0; i < n; i++) SetFlatIndexValue(i, converted[i]);
        }
    }

    public Tensor<T> Cpu()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (!IsGpuResident)
            return this;

        // Force realization of any pending lazy upstream (side-effect only;
        // the returned snapshot is intentionally discarded — for a GPU-resident
        // tensor it is a copy, so the actual download below targets the backing
        // storage directly).
        _ = ReadRealized();

        // If the backing array still has a deferred download pending, force it
        var backingArray = _data.GetBackingArrayUnsafe();
        if (backingArray is not null)
        {
            Helpers.HostSync.TryMaterialize(backingArray);
        }

        // Split-complex buffers have a physical [real plane][imaginary plane]
        // layout rather than one float per logical element. Their dedicated
        // materializer above has already reconstructed Complex<T> values, so the
        // generic float-to-T download below must not run a second time.
        if (_gpuBufferIsSplitComplex)
        {
            _gpuBufferIsSplitComplex = false;
            _gpuBufferContainsRawInt32 = false;
            _gpuBufferContainsRawInt64 = false;
            _device = TensorDevice.CPU;
            return this;
        }

        // If we have a GPU buffer but data was never materialized through the deferred
        // path (e.g., tensor was created via .Gpu()), download now.
        //
        // IMPORTANT: write into the BACKING storage, not the `arr` returned by
        // GetDataArray(). For a GPU-resident tensor GetDataArray() returns a
        // COPY (it routes through ToArray() — see GetDataArray's remarks), so
        // Array.Copy(converted, arr, ...) lands the download in a throwaway
        // buffer and `_data` is never updated. That silently dropped the result
        // of any in-place GPU write — notably the GPU-resident optimizer step,
        // which updates the weight's device buffer directly: the kernel ran and
        // the buffer changed, but Cpu()/host reads still saw the pre-step value.
        // AsWritableSpan() hands back the real backing span (offset/length
        // aware), matching the engine's own DownloadIntoTensor helper.
        if (_device != TensorDevice.CPU) DownloadBoundBufferIntoHost();

        // The host is authoritative again and the buffer above is no longer the source of truth, so
        // the markers that described its encoding must not survive into the next upload.
        _gpuBufferIsSplitComplex = false;
        _gpuBufferContainsRawInt32 = false;
        _gpuBufferContainsRawInt64 = false;
        _device = TensorDevice.CPU;
        return this;
    }
}
