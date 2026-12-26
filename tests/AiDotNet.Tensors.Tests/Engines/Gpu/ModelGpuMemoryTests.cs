// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DevicePrimitives;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Tests.Engines.DirectGpu;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Gpu;

public sealed class ModelGpuMemoryTests
{
    private static GpuExecutionOptions Options(double fraction) => new()
        { ForceGpu = true, MinGpuElements = 1, MaxMemoryUsage = fraction };

    [Fact]
    public void TensorAddHonorsTheSelectedModelEvenWithoutAnExplicitContext()
    {
        var state = new MockBackendState { GlobalMemoryBytes = 1024 };
        using var device = new DirectGpuEngine(MockDirectGpuBackend.Create(state));
        using var blocked = DirectGpuTensorEngine.CreateForModel(device, Options(0));
        using var allowed = DirectGpuTensorEngine.CreateForModel(device, Options(1));
        using var x = new Tensor<float>(Enumerable.Repeat(1f, 32).ToArray(), new[] { 32 });
        using var y = new Tensor<float>(Enumerable.Repeat(2f, 32).ToArray(), new[] { 32 });

        using var entered = AiDotNetEngine.UseInCurrentContext(allowed);
        using (AiDotNetEngine.UseInCurrentContext(blocked))
        {
            var error = Assert.Throws<OutOfMemoryException>(() => AiDotNetEngine.Current.TensorAdd(x, y));
            Assert.Contains("GPU model memory budget exceeded:", error.Message);
            Assert.Contains("requested=128 bytes", error.Message);
            Assert.Contains("budget=0 bytes", error.Message);
            Assert.Empty(state.AllocatedBuffers);
        }
        using var result = AiDotNetEngine.Current.TensorAdd(x, y);
        Assert.Equal(Enumerable.Repeat(3f, 32), result.ToArray());
        Assert.NotEmpty(state.AllocatedBuffers);
    }

    [Fact]
    public void EngineContextsAndRawAllocationsShareOneAllowanceUntilLastViewDisposal()
    {
        var backend = new LeaseBackend();
        using var device = new DirectGpuEngine(backend);
        using var engine = DirectGpuTensorEngine.CreateForModel(device, Options(.5));
        using var entered = AiDotNetEngine.UseInCurrentContext(engine);
        using var first = engine.BeginGpuContext()!;
        using var original = first.Empty<float>(new[] { 4 });
        using var view = original.Reshape(2, 2);
        original.Dispose();
        first.Dispose();
        Assert.Equal(16L, backend.Account.AllocatedBytes);
        using var second = engine.BeginGpuContext()!;
        var error = Assert.Throws<OutOfMemoryException>(() => second.Empty<float>(new[] { 1 }));
        Assert.Contains("allocated=16 bytes", error.Message);
        Assert.Contains("available=0 bytes", error.Message);
        Assert.Throws<OutOfMemoryException>(() => backend.AllocateBuffer(1));
        view.Dispose();
        Assert.Equal(0L, backend.Account.AllocatedBytes);
        using var next = second.Empty<float>(new[] { 4 });
        Assert.Equal(16L, backend.Account.AllocatedBytes);
    }

    [Fact]
    public void SharedDeviceKeepsLiveAndParkedMemorySeparateAcrossModels()
    {
        using var backend = new LeaseBackend();
        var a = ModelGpuMemory.Create(backend, .5)!;
        var b = ModelGpuMemory.Create(backend, .25)!;
        var account = backend.Account;
        using var original = a.Allocate(16, account, static acc => new LeaseBuffer(acc, 4));
        Assert.Equal(16L, a.AllocatedBytes);
        Assert.Equal(16L, account.ReservedBytes);
        Assert.Equal(16L, account.AllocatedBytes);

        // A second owner cannot invalidate or take credit for anyone else's live lease.
        Assert.Throws<InvalidOperationException>(() => b.Allocate(4, original, static buffer => buffer));
        Assert.Equal(16L, a.AllocatedBytes);
        Assert.Equal(16L, account.AllocatedBytes);
        Assert.Equal(0L, b.ReservedBytes);
        using var parked = original.Park();
        Assert.Equal(0L, a.AllocatedBytes);
        Assert.Equal(0L, account.AllocatedBytes);
        Assert.Equal(16L, account.ReservedBytes);

        // The pool offered a 16-byte block for a 4-byte logical request. Charge physical capacity.
        var error = Assert.Throws<OutOfMemoryException>(() =>
            b.Allocate(4, parked, static pool => pool.Rent()));
        Assert.Contains("requested=16 bytes", error.Message);
        Assert.Equal(0L, b.AllocatedBytes);
        Assert.Equal(0L, b.ReservedBytes);
        Assert.Equal(0L, account.AllocatedBytes);
        Assert.Equal(0L, account.ReservedBytes);

        using var replacement = a.Allocate(16, account, static acc => new LeaseBuffer(acc, 4));
        using var cached = replacement.Park();
        using var reused = a.Allocate(4, cached, static pool => pool.Rent());
        Assert.Equal(16L, a.AllocatedBytes);
        Assert.Equal(16L, account.AllocatedBytes);
        Assert.Equal(16L, account.ReservedBytes);
        reused.Dispose();
        Assert.Equal(0L, a.AllocatedBytes);
        Assert.Equal(0L, account.ReservedBytes);
    }

    [Fact]
    public void PoolSkipsUnaffordablePaddingAndRetainsTheBlockForAnotherModel()
    {
        using var backend = new LeaseBackend();
        using var pool = new GpuBufferPool<LeaseBuffer>(2, 64);
        var account = backend.Account;
        var limited = ModelGpuMemory.Create(backend, .875)!;
        var full = ModelGpuMemory.Create(backend, 1)!;
        using var original = new LeaseBuffer(account, 8);
        var parked = original.Park();
        pool.Return(parked);

        LeaseBuffer Rent(int size)
            => pool.TryRent(size, out var cell) ? cell! : new LeaseBuffer(account, size);

        // Seven and eight elements share a bucket. A 28-byte cap must still admit seven.
        using var exact = limited.Allocate(28, 7, Rent);
        Assert.NotSame(parked, exact);
        Assert.Equal(28L, limited.AllocatedBytes);
        Assert.Equal(60L, account.ReservedBytes);
        Assert.Equal(28L, account.AllocatedBytes);
        using var padded = full.Allocate(28, 7, Rent);
        Assert.Same(parked, padded);
        Assert.Equal(32L, full.AllocatedBytes);
        Assert.Equal(60L, account.ReservedBytes);
        Assert.Equal(60L, account.AllocatedBytes);
        padded.Dispose();
        exact.Dispose();
        Assert.Equal(0L, account.ReservedBytes);
    }

    [Fact]
    public void GateRestoresOuterModelAndPropagatesSwallowedBudgetFailures()
    {
        using var backend = new LeaseBackend();
        var outer = new GpuOpGate { ModelMemory = ModelGpuMemory.Create(backend, .5) };
        var inner = new GpuOpGate { ModelMemory = ModelGpuMemory.Create(backend, 0) };
        Assert.Throws<OutOfMemoryException>(() =>
        {
            using var held = outer.Enter(backend);
            using var buffer = backend.AllocateBuffer(4);
            Assert.Equal(16L, outer.ModelMemory!.AllocatedBytes);
            using (inner.Enter(backend))
            {
                try { using var unexpected = backend.AllocateBuffer(1); }
                catch (OutOfMemoryException) { /* Simulate a kernel that falls back to CPU. */ }
            }
            Assert.Same(outer.ModelMemory, ModelGpuMemory.For(backend));
        });
        Assert.Equal(0L, backend.Account.AllocatedBytes);
        Assert.Null(GpuOpGate.CurrentModelMemory);
        using var again = outer.Enter(backend);
        using var reused = backend.AllocateBuffer(4);
    }

    [Fact]
    public async Task PendingRequestIsExclusiveAndReleasesAfterFailureOrCrossThreadDisposal()
    {
        using var backend = new LeaseBackend();
        var memory = ModelGpuMemory.Create(backend, .5)!;
        var other = ModelGpuMemory.Create(backend, .5)!;
        using var admitted = new ManualResetEventSlim();
        using var resume = new ManualResetEventSlim();
        var pending = Task.Run(() => memory.Allocate(16, backend.Account, account =>
        {
            admitted.Set();
            if (!resume.Wait(TimeSpan.FromSeconds(10))) throw new TimeoutException();
            return new LeaseBuffer(account, 4);
        }));
        try
        {
            Assert.True(admitted.Wait(TimeSpan.FromSeconds(10)));
            var error = Assert.Throws<OutOfMemoryException>(() =>
                memory.Allocate(4, backend.Account, static account => new LeaseBuffer(account, 1)));
            Assert.Contains("reserved=16 bytes", error.Message);
            using var independent = other.Allocate(16, backend.Account, static account => new LeaseBuffer(account, 4));
            Assert.Equal(16L, other.AllocatedBytes);
        }
        finally { resume.Set(); }
        using var leased = await pending;
        Assert.Equal(16L, memory.AllocatedBytes);
        leased.Dispose();
        Assert.Equal(0L, memory.AllocatedBytes);
        Assert.Throws<InvalidOperationException>(() =>
            memory.Allocate<int, LeaseBuffer>(16, 0, static _ => throw new InvalidOperationException()));
        Assert.Equal(0L, memory.ReservedBytes);
        using var retry = memory.Allocate(16, backend.Account, static account => new LeaseBuffer(account, 4));
        Assert.Equal(16L, memory.AllocatedBytes);
    }

    [Fact]
    public void UnreachableResultsAreCollectedBeforeAModelRequestIsRefused()
    {
        using var backend = new LeaseBackend();
        var memory = ModelGpuMemory.Create(backend, .5)!;
        Abandon(memory, backend.Account);
        using var next = memory.Allocate(16, backend.Account, static account => new LeaseBuffer(account, 4));
        Assert.Equal(16L, memory.AllocatedBytes);
        // Memory that is still referenced is never reclaimed.
        Assert.Throws<OutOfMemoryException>(() =>
            memory.Allocate(4, backend.Account, static account => new LeaseBuffer(account, 1)));
        Assert.Equal(16L, memory.AllocatedBytes);
    }

    [Fact]
    public void UnreachableTensorsAreCollectedBeforeAContextRequestIsRefused()
    {
        using var backend = MockDirectGpuBackend.Create(new MockBackendState { GlobalMemoryBytes = 32 });
        using var context = GpuExecutionContext.Begin(backend, Options(.5));
        AbandonTensor(context);
        using var next = context.Empty<float>(new[] { 4 });
        Assert.Throws<OutOfMemoryException>(() => context.Empty<float>(new[] { 1 }));
        Assert.Equal(16L, context.GetMemoryStats().TotalAllocatedBytes);
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static void Abandon(ModelGpuMemory memory, DeviceMemoryAccount account)
        => memory.Allocate(16, account, static acc => new LeaseBuffer(acc, 4));

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static void AbandonTensor(GpuExecutionContext context) => context.Empty<float>(new[] { 4 });

    // The context's registry must not keep the memory of a tensor nothing references.
    [Fact]
    public void AnAbandonedContextTensorIsCollectedBeforeARawRequestOfItsModelIsRefused()
    {
        var backend = new LeaseBackend();
        using var device = new DirectGpuEngine(backend);
        using var engine = DirectGpuTensorEngine.CreateForModel(device, Options(.5));
        using var entered = AiDotNetEngine.UseInCurrentContext(engine);
        using var context = engine.BeginGpuContext()!;
        AbandonTensor(context);
        using (var raw = backend.AllocateBuffer(4)) Assert.Equal(16L, backend.Account.AllocatedBytes);

        using var kept = context.Empty<float>(new[] { 4 });
        Assert.Throws<OutOfMemoryException>(() => backend.AllocateBuffer(1));   // still referenced
        Assert.Equal(16L, context.GetMemoryStats().TotalAllocatedBytes);
    }

    [Fact]
    public void PaddingTheModelRefusesIsNotReservedInTheContextEither()
    {
        using var backend = new LeaseBackend();
        var registry = new GpuTensorRegistry(backend, Options(1));   // 32 bytes, as the model's
        var memory = ModelGpuMemory.Create(backend, 1)!;
        using var other = memory.Allocate(4, backend.Account, static account => new LeaseBuffer(account, 1));
        var reservation = registry.Reserve(20);
        using (memory.Begin(20))
        {
            Assert.False(ModelGpuMemory.TryReservePadding(12));
            Task.Run(() => registry.CancelReservation(registry.Reserve(8))).GetAwaiter().GetResult();   // fits both
        }
        registry.CancelReservation(reservation);
    }

    [Fact]
    public void PaddingStaysReservedWhileAnotherRequestOfTheModelAsksForTheSameRoom()
    {
        using var backend = new LeaseBackend();
        var memory = ModelGpuMemory.Create(backend, 1)!;   // 32 bytes
        bool otherAdmitted = true;
        using var padded = memory.Allocate(20, backend.Account, account =>
        {
            Assert.True(ModelGpuMemory.TryReservePadding(12));
            Assert.True(ModelGpuMemory.TryReservePadding(4));     // within what is reserved already
            Assert.False(ModelGpuMemory.TryReservePadding(16));   // and no more than there is
            // Another thread's request, between the choice of the larger block and its charge.
            otherAdmitted = Task.Run(() => memory.CanFit(4)).GetAwaiter().GetResult();
            return new LeaseBuffer(account, 8);
        });
        Assert.False(otherAdmitted);
        Assert.Equal((32L, 0L), (memory.AllocatedBytes, memory.ReservedBytes));
        padded.Dispose();

        // Padding that was not used after all goes back with the request.
        using var exact = memory.Allocate(20, backend.Account, static account =>
        {
            Assert.True(ModelGpuMemory.TryReservePadding(12));
            return new LeaseBuffer(account, 5);
        });
        Assert.Equal((20L, 0L), (memory.AllocatedBytes, memory.ReservedBytes));
        Assert.Throws<InvalidOperationException>(() => memory.Allocate<int, LeaseBuffer>(4, 0, static _ =>
        {
            Assert.True(ModelGpuMemory.TryReservePadding(4));
            throw new InvalidOperationException("The driver failed.");
        }));
        Assert.Equal((20L, 0L), (memory.AllocatedBytes, memory.ReservedBytes));
    }

    [Fact]
    public void MemoryRetainedByAViewStaysChargedUntilTheViewEnds()
    {
        using var backend = new LeaseBackend();
        var memory = ModelGpuMemory.Create(backend, 1)!;
        var owner = memory.Allocate(16, backend.Account, static account => new LeaseBuffer(account, 4));
        var uses = new DeviceMemoryUses();
        void End() { if (uses.End()) owner.Dispose(); }

        uses.Begin();   // a view
        uses.Begin();   // a queued device read
        End();          // the owner is released
        Assert.True(uses.Shared);
        End();
        Assert.Equal(16L, memory.AllocatedBytes);
        End();
        Assert.Equal(0L, memory.AllocatedBytes);
        Assert.Equal(0L, backend.Account.ReservedBytes);
    }

    [Fact]
    public void UnknownCapacityDoesNotInventALimitAndStillHonorsZero()
    {
        using var backend = MockDirectGpuBackend.Create(new MockBackendState { GlobalMemoryBytes = 0 });
        Assert.Null(ModelGpuMemory.Create(backend, .5));
        var gate = new GpuOpGate { ModelMemory = ModelGpuMemory.Create(backend, 0) };
        Assert.Throws<OutOfMemoryException>(() =>
        {
            using var op = gate.Enter(backend);
            using var unexpected = backend.AllocateBuffer(1);
        });
    }

    // Mimic the backend's scalar -> typed delegation and the real DeviceMemoryHold handoff.
    private sealed class LeaseBackend : DelegatingGpuBackend
    {
        internal readonly DeviceMemoryAccount Account = DeviceMemoryAccount.CreateDetachedForTests("model-test");
        internal LeaseBackend() : base(MockDirectGpuBackend.Create(new MockBackendState { GlobalMemoryBytes = 32 })) { }

        public override IGpuBuffer AllocateBuffer(int size)
        {
            if (ModelGpuMemory.For(this) is { } memory)
                return memory.Allocate((long)size * sizeof(float), (this, size),
                    static state => state.Item1.AllocateBuffer(state.Item2));
            return new LeaseBuffer(Account, size);
        }
    }

    private sealed class LeaseBuffer : IGpuBuffer, IModelGpuBuffer, IPoolableGpuBuffer
    {
        private DeviceMemoryHold _memory;
        private static int s_id;
        public IntPtr Handle { get; } = (IntPtr)Interlocked.Increment(ref s_id);
        public int Size { get; }
        public int Capacity => Size;
        public long SizeInBytes => (long)Size * sizeof(float);
        public GpuElementType ElementType => GpuElementType.Float32;

        private LeaseBuffer(int size) => Size = size;

        internal LeaseBuffer(DeviceMemoryAccount account, int size) : this(size)
            => _memory.OnAllocated(account, SizeInBytes);

        void IModelGpuBuffer.AttachModelCharge(ModelGpuMemory.Charge charge) => _memory.AttachModelCharge(charge);

        internal LeaseBuffer Park() => new(Size) { _memory = _memory.TransferToLease() };

        internal LeaseBuffer Rent()
        {
            _memory.OnRented();
            return this;
        }

        public void MarkRented(int size) => _memory.OnRented();
        public void Release() => Dispose();
        public void Dispose() => _memory.OnFreed();
        ~LeaseBuffer() => _memory.OnFreed();
    }
}
