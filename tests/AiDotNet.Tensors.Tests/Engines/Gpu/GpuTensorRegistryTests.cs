using System;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Tests.Engines.DirectGpu;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Gpu;

public class GpuTensorRegistryTests
{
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
