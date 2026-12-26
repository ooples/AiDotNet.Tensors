using System;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Tests.Engines.DirectGpu;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Gpu;

public class GpuTensorRegistryTests
{
    [Theory]
    [InlineData(32, 32)]   // the pool's larger block fits, and is what the context is charged
    [InlineData(24, 20)]   // it does not: the request itself still succeeds
    public void ContextIsChargedTheBlockTheBackendAllocates(long budget, long charged)
    {
        var backend = new RoundingBackend(budget);
        using var context = GpuExecutionContext.Begin(backend, new GpuExecutionOptions { MaxMemoryUsage = 1 });
        using var tensor = context.Empty<float>(new[] { 5 });
        Assert.Equal(charged, context.GetMemoryStats().TotalAllocatedBytes);
        int left = (int)(budget - charged) / sizeof(float);
        Assert.Throws<OutOfMemoryException>(() => context.Empty<float>(new[] { left + 1 }));
        if (left == 0) return;
        using var rest = context.Empty<float>(new[] { left });
        Assert.Equal(budget, context.GetMemoryStats().TotalAllocatedBytes);
    }

    // Allocates blocks of 8 elements, as a pooled backend rounds up to its bucket, where the padding is granted.
    private sealed class RoundingBackend : DelegatingGpuBackend
    {
        internal RoundingBackend(long capacity)
            : base(MockDirectGpuBackend.Create(new MockBackendState { GlobalMemoryBytes = capacity })) { }

        public override IGpuBuffer AllocateBuffer(int size)
        {
            int block = (size + 7) / 8 * 8;
            return new Block(size, ModelGpuMemory.TryReservePadding((long)(block - size) * sizeof(float)) ? block : size);
        }

        private sealed class Block(int size, int capacity) : IGpuBuffer, IPoolableGpuBuffer
        {
            public int Size { get; } = size;
            public int Capacity { get; } = capacity;
            public long SizeInBytes => (long)Size * sizeof(float);
            public IntPtr Handle => (IntPtr)1;
            public GpuElementType ElementType => GpuElementType.Float32;
            public void MarkRented(int rented) { }
            public void Release() { }
            public void Dispose() { }
        }
    }

    [Fact]
    public void CapacityIsReservedBeforeAllocationAndReusedOnlyAfterTheLastView()
    {
        var state = new MockBackendState { GlobalMemoryBytes = 32 };
        using var context = GpuExecutionContext.Begin(MockDirectGpuBackend.Create(state),
            new GpuExecutionOptions { MaxMemoryUsage = 0.5 });
        using var source = new Tensor<float>(new float[] { 3 }, new[] { 1 });
        using var initial = context.Upload(new float[] { 1, 2, 3, 4 }, new[] { 4 });
        using var view = initial.Reshape(2, 2);
        initial.Dispose();
        context.Registry.Clear();
        var error = Assert.Throws<OutOfMemoryException>(() => context.Empty<float>(new[] { 1 }));
        Assert.Contains("allocated=16 bytes", error.Message);
        Assert.Contains("requested=4 bytes", error.Message);
        Assert.Contains("available=0 bytes", error.Message);
        Assert.Contains("budget=16 bytes", error.Message);
        Assert.Throws<OutOfMemoryException>(() => context.Zeros<float>(new[] { 1 }));
        Assert.Throws<OutOfMemoryException>(() => context.Upload(source));
        Assert.Throws<OutOfMemoryException>(() => context.Upload(new float[] { 4 }, new[] { 1 }));
        Assert.Single(state.AllocatedBuffers);
        Assert.Equal(new float[] { 1, 2, 3, 4 }, view.ToArray());
        view.Dispose();
        // Do not read statistics first: the reservation itself must observe the released owner.
        using var replacement = context.Zeros<float>(new[] { 4 });
        Assert.Equal(16L, context.GetMemoryStats().TotalAllocatedBytes);
        Assert.Equal(new float[4], replacement.ToArray());
    }

    [Theory]
    [InlineData(1000)]
    [InlineData(0)]
    public void ExplicitZeroIsEnforcedEvenWhenCapacityIsUnknown(long capacity)
    {
        var state = new MockBackendState { GlobalMemoryBytes = capacity };
        using var context = GpuExecutionContext.Begin(MockDirectGpuBackend.Create(state),
            new GpuExecutionOptions { MaxMemoryUsage = 0 });
        var error = Assert.Throws<OutOfMemoryException>(() => context.Empty<float>(new[] { 1 }));
        Assert.Contains("budget=0 bytes", error.Message);
        Assert.Empty(state.AllocatedBuffers);
    }

    [Fact]
    public void UnknownCapacityAllowsBestEffortAccounting()
    {
        var state = new MockBackendState { GlobalMemoryBytes = 0 };
        using var context = GpuExecutionContext.Begin(MockDirectGpuBackend.Create(state),
            new GpuExecutionOptions { MaxMemoryUsage = 0.5 });
        using var tensor = context.Empty<float>(new[] { 4 });
        Assert.Equal(16L, context.Registry.TotalAllocatedBytes);
        Assert.False(context.Registry.IsUnderMemoryPressure);
    }

    [Fact]
    public void FailedAllocationsReleaseReservationsAndOnlyDisposeTheirOwnBuffer()
    {
        var backend = DispatchProxy.Create<IDirectGpuBackend, AllocationDevice>();
        var device = (AllocationDevice)backend;
        using var context = GpuExecutionContext.Begin(backend, new GpuExecutionOptions { MaxMemoryUsage = 1 });
        Assert.Throws<ArgumentException>(() => context.Upload(new float[3], new[] { 4 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => context.Empty<float>(new[] { int.MaxValue, 2 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => context.Zeros<float>(new[] { -1 }));
        Assert.Equal(0, device.Attempts);

        device.Allocate = () => throw new InvalidOperationException("allocation failure");
        Assert.Throws<InvalidOperationException>(() => context.Empty<float>(new[] { 4 }));
        var padded = new MockGpuBuffer(new float[5]);
        device.Allocate = () => padded;
        var error = Assert.Throws<OutOfMemoryException>(() => context.Empty<float>(new[] { 4 }));
        Assert.Contains("requested=20 bytes", error.Message);
        Assert.Equal(1, padded.DisposeCount);
        Assert.Equal(0L, context.Registry.TotalAllocatedBytes);
        var exact = new MockGpuBuffer(new float[4]);
        device.Allocate = () => exact;
        using var tensor = context.Empty<float>(new[] { 4 });
        Assert.Equal(16L, context.Registry.TotalAllocatedBytes);
        Assert.Equal(0, exact.DisposeCount);
        context.Dispose();
        Assert.Equal(1, device.Synchronizations);
        Assert.Equal(0, exact.DisposeCount);
        tensor.Dispose();
        Assert.Equal(1, exact.DisposeCount);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task InFlightAllocationCannotBeOverbookedOrPublishedAfterDisposal(bool disposeDuringAllocation)
    {
        var backend = DispatchProxy.Create<IDirectGpuBackend, AllocationDevice>();
        var device = (AllocationDevice)backend;
        using var context = GpuExecutionContext.Begin(backend, new GpuExecutionOptions { MaxMemoryUsage = 1 });
        using var entered = new ManualResetEventSlim();
        using var finish = new ManualResetEventSlim();
        var buffer = new MockGpuBuffer(new float[4]);
        device.Allocate = () =>
        {
            entered.Set();
            if (!finish.Wait(TimeSpan.FromSeconds(20))) throw new TimeoutException();
            return buffer;
        };
        var pending = Task.Factory.StartNew(() => context.Empty<float>(new[] { 4 }),
            CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        try
        {
            Assert.True(entered.Wait(TimeSpan.FromSeconds(10)));
            var error = Assert.Throws<OutOfMemoryException>(() => context.Empty<float>(new[] { 1 }));
            Assert.Contains("reserved=16 bytes", error.Message);
            Assert.Equal(1, device.Attempts);
            if (disposeDuringAllocation) context.Dispose();
        }
        finally { finish.Set(); }
        if (disposeDuringAllocation)
        {
            await Assert.ThrowsAsync<ObjectDisposedException>(async () => { using var unexpected = await pending; });
        }
        else
        {
            using var owner = await pending;
            Assert.Equal(16L, context.Registry.TotalAllocatedBytes);
        }
        Assert.Equal(1, buffer.DisposeCount);
    }

    public class AllocationDevice : DispatchProxy
    {
        internal Func<MockGpuBuffer> Allocate = () => throw new InvalidOperationException();
        internal int Attempts;
        internal int Synchronizations;

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            switch (targetMethod?.Name)
            {
                case "get_GlobalMemoryBytes": return 16L;
                case "get_DeviceType": return TensorDevice.OpenCL;
                case "get_IsAvailable": return true;
                case "AllocateBuffer":
                    Interlocked.Increment(ref Attempts);
                    return Allocate();
                case "Synchronize":
                    Interlocked.Increment(ref Synchronizations);
                    return null;
                default: throw new NotSupportedException(targetMethod?.Name);
            }
        }
    }

    [Theory]
    [InlineData(0.5, 100, 500, 0.8, false)]
    [InlineData(0.5, 125, 500, 1.0, false)]
    [InlineData(0.5, 128, 500, 1.024, true)]
    [InlineData(0.8, 180, 800, 0.9, false)]
    [InlineData(0.0, 1, 0, double.PositiveInfinity, true)]
    public void PressureComparesBytesWithTheAllowanceOnce(double fraction, int count, long allowance,
        double usage, bool expectedPressure)
    {
        var backend = MockDirectGpuBackend.Create(new MockBackendState { GlobalMemoryBytes = 1000 });
        var options = new GpuExecutionOptions { MaxMemoryUsage = fraction };
        using var registry = new GpuTensorRegistry(backend, options);
        options.MaxMemoryUsage = 1.0;
        using var buffer = new MockGpuBuffer(new float[count]);
        using var registration = registry.RegisterBuffer(buffer, GpuTensorRole.Intermediate);
        Assert.Equal(allowance, registry.MaxMemoryBytes);
        Assert.Equal(4L * count, registry.TotalAllocatedBytes);
        Assert.Equal(usage, registry.MemoryUsage);
        Assert.Equal(expectedPressure, registry.IsUnderMemoryPressure);
        Assert.Equal(0L, registry.TryEvict(long.MaxValue));
        Assert.Equal(1, registry.TensorCount);
        Assert.Equal((1, 4L * count), registry.GetStatistics()[GpuTensorRole.Intermediate]);
        Assert.Equal(0, buffer.DisposeCount);
        registration.Dispose();
        Assert.Equal(0L, registry.TotalAllocatedBytes);
        Assert.Equal(0, registry.MemoryUsage);
        Assert.False(registry.IsUnderMemoryPressure);
        Assert.Equal(0, buffer.DisposeCount);
    }

    [Fact]
    public void ContextTracksTheLastViewAndNeverEvictsItsData()
    {
        var state = new MockBackendState { GlobalMemoryBytes = 1000 };
        using var context = GpuExecutionContext.Begin(MockDirectGpuBackend.Create(state));
        var values = new float[] { 1, 2, 3, 4 };
        using var tensor = context.Upload(values, new[] { 2, 2 }, GpuTensorRole.Activation);
        var buffer = Assert.Single(state.AllocatedBuffers);
        using var view = tensor.Reshape(4);
        tensor.Dispose();

        Assert.Equal(0L, context.Registry.TryEvict(16));
        Assert.False(context.Registry.TryRegister(view));
        Assert.Equal(0, buffer.DisposeCount);
        var stats = context.GetMemoryStats();
        Assert.Equal(16L, stats.TotalAllocatedBytes);
        Assert.Equal((1, 16L), stats.TensorsByRole[GpuTensorRole.Activation]);
        Assert.Equal(values, view.ToArray());

        view.Dispose();
        Assert.Equal(0L, context.Registry.TotalAllocatedBytes);
        Assert.Equal(0, context.Registry.TensorCount);
        Assert.Equal(1, buffer.DisposeCount);
    }

    [Fact]
    public void AllContextAllocationsFollowStorageLifetimeAndOutliveTheContext()
    {
        var state = new MockBackendState { GlobalMemoryBytes = long.MaxValue };
        using var context = GpuExecutionContext.Begin(MockDirectGpuBackend.Create(state),
            new GpuExecutionOptions { MaxMemoryUsage = 1 });
        Assert.Equal(long.MaxValue, context.Registry.MaxMemoryBytes);
        var values = new float[] { 2, 4 };
        using var cpu = new Tensor<float>(values, new[] { 2 });
        using var a = context.Upload(cpu);
        using var b = context.Empty<float>(new[] { 3 });
        using var c = context.Zeros<float>(new[] { 4 });
        Assert.Equal(36L, context.GetMemoryStats().TotalAllocatedBytes);
        b.Dispose();
        Assert.Equal(24L, context.Registry.TotalAllocatedBytes);
        c.Dispose();
        Assert.Equal(8L, context.Registry.TotalAllocatedBytes);

        context.Dispose();
        Assert.Throws<ObjectDisposedException>(() => context.GetMemoryStats());
        Assert.Throws<ObjectDisposedException>(() => context.Empty<float>(new[] { 1 }));
        Assert.Throws<ObjectDisposedException>(() => context.ShouldUseGpu(1));
        Assert.Equal(values, a.ToArray());
        a.Dispose();
        Assert.All(state.AllocatedBuffers, buffer => Assert.Equal(1, buffer.DisposeCount));
    }

    [Fact]
    public void ConcurrentRegistrationIsUniqueAndSnapshotsBalanceWhileClearing()
    {
        var backend = MockDirectGpuBackend.Create(new MockBackendState());
        using var registry = new GpuTensorRegistry(backend);
        var buffer = new MockGpuBuffer(new float[8]);
        using var tensor = Tensor<float>.FromGpuBuffer(backend, buffer, new[] { 8 });
        int registered = 0;
        Parallel.For(0, 64, _ =>
        {
            if (registry.TryRegister(tensor)) Interlocked.Increment(ref registered);
        });
        Assert.Equal(1, registered);
        Assert.Equal(32L, registry.TotalAllocatedBytes);
        tensor.Dispose();
        Assert.False(registry.TryRegister(tensor));
        Assert.Equal(0L, registry.TotalAllocatedBytes);
        Assert.Equal(1, buffer.DisposeCount);

        Parallel.For(0, 128, i =>
        {
            using var allocation = new MockGpuBuffer(new float[i + 1]);
            using var registration = registry.RegisterBuffer(allocation, GpuTensorRole.Intermediate);
            if (i % 5 == 0) registry.Clear();
            var snapshot = registry.Snapshot();
            Assert.Equal(snapshot.TotalAllocatedBytes, snapshot.TensorsByRole.Values.Sum(value => value.Bytes));
            Assert.Equal(snapshot.TensorCount, snapshot.TensorsByRole.Values.Sum(value => value.Count));
        });
        Assert.Equal(0, registry.TensorCount);
        Assert.Equal(0L, registry.TotalAllocatedBytes);
    }
}
